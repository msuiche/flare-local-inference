/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Completed speculative forecasts and unified captured generation rounds.

use super::{policy::{Candidate, CurveCache, bits}, utility::{LaneValue, ValueRate, best_cohort}, *};

#[cfg(test)]
thread_local! {
    /// Raw speculative survival curve evaluations on this thread, for tests that bound planning work.
    pub(super) static CURVE_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Non-unit alpha `powf()` curve evaluations on this thread, for tests verifying `alpha == 1.0` bypass and batch-alpha caching.
    pub(super) static POWERED_CURVE_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const POPULATION_PRIOR_WEIGHT: f32 = 4.0;
const POPULATION_MAX_WEIGHT: f32 = 64.0;
const CALIBRATION_PRIOR_WEIGHT: f64 = 4.0;
const POPULATION_CALIBRATION_MAX_WEIGHT: f64 = 64.0;
const CALIBRATION_FACTOR_MAX: f64 = 4.0;
const REQUEST_CALIBRATION_PRIOR_WEIGHT: f64 = 2.0;
const REQUEST_CALIBRATION_MAX_WEIGHT: f64 = 32.0;
const REQUEST_CALIBRATION_HALF_LIFE: f64 = 128.0;
const REQUEST_CALIBRATION_ANCHOR_FLOOR: f64 = 0.05;
const SURPLUS_HISTORY_CAPACITY: usize = 256;
const SURPLUS_MIN_SAMPLES: usize = 4;
const SURPLUS_FACTOR_MAX: f64 = 2.0;

#[derive(Clone, Copy)]
struct DepthCalibration {
    realized: f64,
    predicted: f64,
    weight: f64,
    observed: bool,
}

impl DepthCalibration {
    fn new(prior: f64) -> Self {
        Self { realized: prior, predicted: prior, weight: CALIBRATION_PRIOR_WEIGHT, observed: false }
    }

    fn observe_weighted(&mut self, realized: f64, predicted: f64, sample_weight: f64) {
        debug_assert!(realized.is_finite() && (0.0..=1.0).contains(&realized));
        debug_assert!(predicted.is_finite() && (0.0..=1.0).contains(&predicted));
        debug_assert!(sample_weight.is_finite() && (0.0..=1.0).contains(&sample_weight));
        if sample_weight <= 1e-6 {
            return;
        }
        self.weight = (self.weight + sample_weight).min(POPULATION_CALIBRATION_MAX_WEIGHT);
        let alpha = sample_weight / self.weight;
        self.realized += alpha * (realized - self.realized);
        self.predicted += alpha * (predicted - self.predicted);
        self.observed = true;
    }

    fn factor(self) -> f64 {
        if self.predicted > 1e-6 {
            (self.realized / self.predicted).clamp(0.0, CALIBRATION_FACTOR_MAX)
        } else {
            1.0
        }
    }
}

/// Request-local aged per-step verification calibration shrunk toward the global prior.
#[derive(Clone, Copy)]
struct RequestCalibration {
    realized: f64,
    predicted: f64,
    weight: f64,
    observed_at: u32,
}

impl RequestCalibration {
    fn new(generated: u32) -> Self {
        Self { realized: 0.0, predicted: 0.0, weight: 0.0, observed_at: generated }
    }

    fn decay(generated: u32, observed_at: u32) -> f64 {
        (-f64::from(generated.saturating_sub(observed_at)) / REQUEST_CALIBRATION_HALF_LIFE).exp2()
    }

    fn weight_at(self, generated: u32) -> f64 {
        self.weight * Self::decay(generated, self.observed_at)
    }

    fn information_at(self, generated: u32) -> f64 {
        let base = if self.weight > 0.0 { self.weight } else { REQUEST_CALIBRATION_PRIOR_WEIGHT };
        base * Self::decay(generated, self.observed_at)
    }

    fn local_factor(self) -> Option<f64> {
        if self.weight == 0.0 {
            None
        } else if self.predicted > 1e-6 {
            Some((self.realized / self.predicted).clamp(0.0, CALIBRATION_FACTOR_MAX))
        } else {
            Some(1.0)
        }
    }

    fn observe(&mut self, realized: f64, predicted: f64, sample_weight: f64, generated: u32, prior_factor: f64) {
        debug_assert!(realized.is_finite() && (0.0..=1.0).contains(&realized));
        debug_assert!(predicted.is_finite() && (0.0..=1.0).contains(&predicted));
        debug_assert!(sample_weight.is_finite() && (0.0..=1.0).contains(&sample_weight));
        if sample_weight <= 1e-6 {
            return;
        }
        let aged = if self.weight == 0.0 {
            let anchor = predicted.max(REQUEST_CALIBRATION_ANCHOR_FLOOR);
            self.predicted = anchor;
            self.realized = (anchor * prior_factor).clamp(0.0, 1.0);
            REQUEST_CALIBRATION_PRIOR_WEIGHT * Self::decay(generated, self.observed_at)
        } else {
            self.weight_at(generated)
        };
        self.weight = (aged + sample_weight).min(REQUEST_CALIBRATION_MAX_WEIGHT);
        let alpha = sample_weight / self.weight;
        self.realized += alpha * (realized - self.realized);
        self.predicted += alpha * (predicted - self.predicted);
        self.observed_at = generated;
    }
}

/// Rolling windows of paired `(actual, pre-step forecast)` calibrated prefix curves
/// for estimating the GPU causal prefix allocator's cross-lane order-statistic surplus.
/// Depth-1 (`width = 2`) pairs are stored in a dedicated 256-entry ring so sustained
/// `W=2` rounds keep depth-1 surplus fresh without evicting deeper (`depth >= 2`) curves.
struct SurplusHistory {
    deep: Vec<(Vec<f32>, Vec<f32>)>,
    deep_next: usize,
    depth_one: Vec<(f32, f32)>,
    depth_one_next: usize,
    /// Per-`depth_cap` cached `SurplusTable`, sized from `token_capacity` and invalidated only on `push()`.
    cache: Vec<std::sync::OnceLock<Option<SurplusTable>>>,
}

impl SurplusHistory {
    fn new(token_capacity: usize) -> Self {
        let depths = token_capacity.max(1);
        Self {
            deep: Vec::with_capacity(SURPLUS_HISTORY_CAPACITY),
            deep_next: 0,
            depth_one: Vec::with_capacity(SURPLUS_HISTORY_CAPACITY),
            depth_one_next: 0,
            cache: (0..depths).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }

    fn push(&mut self, actual: Vec<f32>, forecast: Vec<f32>) {
        debug_assert_eq!(actual.len(), forecast.len());
        if let (Some(&a0), Some(&f0)) = (actual.first(), forecast.first()) {
            if self.depth_one.len() < SURPLUS_HISTORY_CAPACITY {
                self.depth_one.push((a0, f0));
            } else {
                self.depth_one[self.depth_one_next] = (a0, f0);
                self.depth_one_next = (self.depth_one_next + 1) % SURPLUS_HISTORY_CAPACITY;
            }
        }
        if actual.len() >= 2 {
            if self.deep.len() < SURPLUS_HISTORY_CAPACITY {
                self.deep.push((actual, forecast));
            } else {
                self.deep[self.deep_next] = (actual, forecast);
                self.deep_next = (self.deep_next + 1) % SURPLUS_HISTORY_CAPACITY;
            }
        }
        for cell in &mut self.cache {
            cell.take();
        }
    }

    fn table(&self, depth: usize) -> Option<&SurplusTable> {
        let max_idx = self.cache.len().checked_sub(1)?;
        let idx = depth.min(max_idx);
        self.cache[idx]
            .get_or_init(|| self.build_table(idx))
            .as_ref()
    }

    fn build_from_values(depth: usize, samples: usize, mut actual_vals: Vec<f64>, mut forecast_vals: Vec<f64>) -> SurplusTable {
        actual_vals.sort_unstable_by(|a, b| b.total_cmp(a));
        forecast_vals.sort_unstable_by(|a, b| b.total_cmp(a));
        let mut actual_prefix = Vec::with_capacity(actual_vals.len() + 1);
        let mut forecast_prefix = Vec::with_capacity(forecast_vals.len() + 1);
        actual_prefix.push(0.0);
        forecast_prefix.push(0.0);
        let (mut a_sum, mut f_sum) = (0.0, 0.0);
        for (a, f) in actual_vals.into_iter().zip(forecast_vals) {
            a_sum += a;
            f_sum += f;
            actual_prefix.push(a_sum);
            forecast_prefix.push(f_sum);
        }
        SurplusTable { depth, samples, actual_prefix, forecast_prefix }
    }

    fn build_depth_one(&self) -> Option<SurplusTable> {
        let samples = self.depth_one.len();
        if samples < SURPLUS_MIN_SAMPLES {
            return None;
        }
        let mut actual_vals = Vec::with_capacity(samples);
        let mut forecast_vals = Vec::with_capacity(samples);
        for &(a0, f0) in &self.depth_one {
            actual_vals.push(f64::from(a0).clamp(0.0, 1.0));
            forecast_vals.push(f64::from(f0).clamp(0.0, 1.0));
        }
        Some(Self::build_from_values(1, samples, actual_vals, forecast_vals))
    }

    fn build_table(&self, depth: usize) -> Option<SurplusTable> {
        if depth == 0 {
            return None;
        }
        if depth == 1 {
            return self.build_depth_one();
        }
        // Choose the deepest effective depth in 2..=depth with at least SURPLUS_MIN_SAMPLES
        // entries in `deep`, falling back conservatively to `depth_one` (eff_depth=1) only
        // when no deeper history exists yet, without extrapolating past observed depths.
        if self.deep.len() >= SURPLUS_MIN_SAMPLES {
            let mut counts = vec![0usize; depth];
            for (actual, _) in &self.deep {
                let capped = actual.len().min(depth);
                if capped >= 2 {
                    counts[capped - 1] += 1;
                }
            }
            let mut samples = 0usize;
            let mut eff_depth = 0usize;
            for d in (2..=depth).rev() {
                samples += counts[d - 1];
                if samples >= SURPLUS_MIN_SAMPLES {
                    eff_depth = d;
                    break;
                }
            }
            if eff_depth >= 2 {
                let mut actual_vals = Vec::with_capacity(samples * eff_depth);
                let mut forecast_vals = Vec::with_capacity(samples * eff_depth);
                for (actual, forecast) in &self.deep {
                    if actual.len() < eff_depth {
                        continue;
                    }
                    for d in 0..eff_depth {
                        actual_vals.push(f64::from(actual[d]).clamp(0.0, 1.0));
                        forecast_vals.push(f64::from(forecast[d]).clamp(0.0, 1.0));
                    }
                }
                return Some(Self::build_from_values(eff_depth, samples, actual_vals, forecast_vals));
            }
        }
        self.build_depth_one()
    }
}

pub(super) struct SurplusTable {
    depth: usize,
    samples: usize,
    actual_prefix: Vec<f64>,
    forecast_prefix: Vec<f64>,
}

impl SurplusTable {
    pub(super) fn factor(&self, lanes: usize, draft_budget: usize, alpha: f64) -> f64 {
        if lanes < 2 || draft_budget == 0 || draft_budget >= lanes * self.depth {
            return 1.0;
        }
        let quota = draft_budget as f64 / lanes as f64;
        let pos = (quota * self.samples as f64).clamp(0.0, (self.samples * self.depth) as f64);
        let actual = interp_prefix(&self.actual_prefix, pos);
        let forecast = interp_prefix(&self.forecast_prefix, pos);
        let actual_total = *self.actual_prefix.last().unwrap_or(&0.0);
        let forecast_total = *self.forecast_prefix.last().unwrap_or(&0.0);
        if forecast <= 1e-9 || actual_total <= 1e-9 || forecast_total <= 1e-9 {
            return 1.0;
        }
        // Normalized Lorenz concentration ratio over linear calibrated survival:
        // identically 1.0 at full quota, under pure mean shifts, and under pure
        // between-request heterogeneity. Dampen smoothly when alpha < 1.0 already
        // applies a concave boost to prefix survival.
        let raw_ratio = (actual * forecast_total) / (forecast * actual_total);
        let cohort_scale = (1.0 - 1.0 / lanes as f64) * alpha.min(1.0);
        (1.0 + cohort_scale * (raw_ratio - 1.0)).clamp(1.0, SURPLUS_FACTOR_MAX)
    }
}

fn interp_prefix(prefix: &[f64], pos: f64) -> f64 {
    let lo = (pos.floor() as usize).min(prefix.len() - 1);
    let hi = (lo + 1).min(prefix.len() - 1);
    let frac = pos - lo as f64;
    prefix[lo] + frac * (prefix[hi] - prefix[lo])
}

#[derive(Clone)]
struct Forecast {
    request: RequestHandle,
    prefixes: Vec<speculation::PrefixEstimate>,
    calibration: Vec<RequestCalibration>,
}

impl Forecast {
    fn new(request: RequestHandle, prior: &[f32], generated: u32) -> Self {
        Self {
            request,
            prefixes: prior.iter().map(|&p| speculation::PrefixEstimate::new(f64::from(p), generated)).collect(),
            calibration: vec![RequestCalibration::new(generated); prior.len()],
        }
    }

    fn prior_calibration_factor(&self, depth: usize, global: &[DepthCalibration]) -> f64 {
        if let Some(entry) = global.get(depth).filter(|entry| entry.observed) {
            return entry.factor();
        }
        // Unobserved deeper prefixes inherit the deepest verified step's calibration
        // rather than defaulting to unity, preventing upward drift when shallow shapes run.
        for prev in (0..depth).rev() {
            if let Some(factor) = self.calibration.get(prev).and_then(|entry| entry.local_factor()) {
                return factor;
            }
            if let Some(entry) = global.get(prev).filter(|entry| entry.observed) {
                return entry.factor();
            }
        }
        global.get(depth).map_or(1.0, |entry| entry.factor())
    }

    fn calibration_factor(&self, depth: usize, global: &[DepthCalibration]) -> f64 {
        if let Some(factor) = self.calibration.get(depth).and_then(|entry| entry.local_factor()) {
            return factor;
        }
        self.prior_calibration_factor(depth, global)
    }

    fn calibration_information(&self, depth: usize, generated: u32) -> f64 {
        self.calibration.get(depth).map_or(REQUEST_CALIBRATION_PRIOR_WEIGHT, |entry| entry.information_at(generated))
    }

    fn observe_calibration(&mut self, depth: usize, realized: f64, predicted: f64, sample_weight: f64, generated: u32, global: &[DepthCalibration]) {
        let prior = self.prior_calibration_factor(depth, global);
        if let Some(entry) = self.calibration.get_mut(depth) {
            entry.observe(realized, predicted, sample_weight, generated, prior);
        }
    }
}

pub(super) struct Forecasts {
    requests: [Option<Forecast>; REQUEST_LANES],
    pub(super) population: Vec<f32>,
    population_weight: Vec<f32>,
    calibration: Vec<DepthCalibration>,
    surplus: SurplusHistory,
}

impl Forecasts {
    #[cfg(test)]
    pub(super) fn has_request_forecast(&self, handle: RequestHandle) -> bool {
        self.requests[handle.slot as usize]
            .as_ref()
            .is_some_and(|forecast| forecast.request == handle)
    }

    pub(super) fn new(token_capacity: usize) -> Self {
        let depths = token_capacity - 1;
        let population: Vec<f32> = (0..depths)
            .map(|i| 0.5f32.powi(i as i32 + 1)).collect();
        let population_weight = vec![POPULATION_PRIOR_WEIGHT; depths];
        let calibration = vec![DepthCalibration::new(0.5); depths];
        Self {
            requests: std::array::from_fn(|_| None),
            population,
            population_weight,
            calibration,
            surplus: SurplusHistory::new(token_capacity),
        }
    }

    /// Moves the mean survival of the prefix at `depth` toward one observed value,
    /// warming up from `POPULATION_PRIOR_WEIGHT` to `POPULATION_MAX_WEIGHT`.
    pub(super) fn observe_population(&mut self, depth: usize, prefix: f32) {
        debug_assert!(prefix.is_finite() && (0.0..=1.0).contains(&prefix));
        let weight = (self.population_weight[depth] + 1.0).min(POPULATION_MAX_WEIGHT);
        self.population_weight[depth] = weight;
        self.population[depth] += (prefix - self.population[depth]) / weight;
    }

    /// Updates the host population prior along the conditional per-step chain rule from
    /// one lane's observed cumulative prefix survivals, keeping deeper unobserved prefixes
    /// proportional to observed shallower acceptance.
    pub(super) fn observe_population_row(&mut self, observed: &[(usize, f64)]) {
        if observed.is_empty() {
            return;
        }
        let len = self.population.len();
        let mut conditional = Vec::with_capacity(len);
        let mut prev_pop = 1.0f64;
        for &p in &self.population {
            let target = f64::from(p).clamp(0.0, prev_pop);
            conditional.push(if prev_pop > 1e-6 { (target / prev_pop).clamp(0.0, 1.0) } else { 0.0 });
            prev_pop = target;
        }
        let mut prev_realized = 1.0f64;
        for &(depth, realized) in observed {
            let sample_weight = prev_realized.clamp(0.0, 1.0);
            if sample_weight > 1e-6 {
                let cond = (realized / sample_weight).clamp(0.0, 1.0);
                let weight = (f64::from(self.population_weight[depth]) + sample_weight)
                    .min(f64::from(POPULATION_MAX_WEIGHT));
                self.population_weight[depth] = weight as f32;
                conditional[depth] += sample_weight * (cond - conditional[depth]) / weight;
            }
            prev_realized = realized.clamp(0.0, prev_realized);
        }
        let mut survival = 1.0f64;
        for (dst, cond) in self.population.iter_mut().zip(conditional) {
            survival *= cond.clamp(0.0, 1.0);
            *dst = survival as f32;
        }
    }

    /// Calibrates raw per-step GPU confidence against realized conditional survival at `depth`.
    #[cfg(test)]
    pub(super) fn observe_calibration(&mut self, depth: usize, realized: f64, predicted: f64) {
        self.observe_calibration_weighted(depth, realized, predicted, 1.0);
    }

    pub(super) fn observe_calibration_weighted(&mut self, depth: usize, realized: f64, predicted: f64, sample_weight: f64) {
        if let Some(entry) = self.calibration.get_mut(depth) {
            entry.observe_weighted(realized, predicted, sample_weight);
        }
    }

    #[cfg(test)]
    pub(super) fn calibration_factor(&self, depth: usize) -> f64 {
        if let Some(entry) = self.calibration.get(depth).filter(|entry| entry.observed) {
            return entry.factor();
        }
        for prev in (0..depth).rev() {
            if let Some(entry) = self.calibration.get(prev).filter(|entry| entry.observed) {
                return entry.factor();
            }
        }
        self.calibration.get(depth).map_or(1.0, |entry| entry.factor())
    }

    #[cfg(test)]
    pub(super) fn request_calibration_factor(&self, request: RequestHandle, depth: usize) -> f64 {
        self.requests[request.slot as usize]
            .as_ref()
            .filter(|forecast| forecast.request == request)
            .map_or_else(
                || self.calibration_factor(depth),
                |forecast| forecast.calibration_factor(depth, &self.calibration),
            )
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(super) fn request_prefix_mean(&self, request: RequestHandle, depth: usize) -> f64 {
        self.requests[request.slot as usize]
            .as_ref()
            .filter(|forecast| forecast.request == request)
            .map_or_else(
                || f64::from(self.population[depth]),
                |forecast| forecast.prefixes[depth].mean(),
            )
    }

    pub(super) fn observe_surplus(&mut self, actual: Vec<f32>, forecast: Vec<f32>) {
        self.surplus.push(actual, forecast);
    }

    pub(super) fn surplus_table(&self, depth: usize) -> Option<&SurplusTable> {
        self.surplus.table(depth)
    }

    #[cfg(test)]
    pub(super) fn surplus_deep_entries(&self) -> usize {
        self.surplus.deep.len()
    }

    #[cfg(test)]
    pub(super) fn surplus_depth_one_entries(&self) -> usize {
        self.surplus.depth_one.len()
    }
}

pub(super) struct HostPrefixRanking {
    probabilities: [Vec<f64>; REQUEST_LANES],
    ranks_by_slot: [Vec<usize>; REQUEST_LANES],
    slots_by_rank: Vec<usize>,
}

impl HostPrefixRanking {
    fn new() -> Self {
        Self {
            probabilities: std::array::from_fn(|_| Vec::new()),
            ranks_by_slot: std::array::from_fn(|_| Vec::new()),
            slots_by_rank: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for lane in &mut self.probabilities {
            lane.clear();
        }
        for lane in &mut self.ranks_by_slot {
            lane.clear();
        }
        self.slots_by_rank.clear();
    }

    pub(super) fn extend_cohort(&self, slot: usize, lengths: &mut [usize; REQUEST_LANES],
        frontier: &mut std::collections::BinaryHeap<usize>, draft_budget: usize) {
        lengths[slot] = 1;
        for &rank in &self.ranks_by_slot[slot] {
            frontier.push(rank);
            lengths[slot] += 1;
        }
        while frontier.len() > draft_budget {
            lengths[self.slots_by_rank[frontier.pop().unwrap()]] -= 1;
        }
    }
}

fn rank_prefixes(positions: &mut [(f64, usize, usize)]) {
    // Survival is nonincreasing with depth; ties keep predecessors before successors.
    positions.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
}

impl RequestScheduler {
    pub(super) fn pending_ceiling(&self, request: &LiveRequest) -> usize {
        // Completion reconciles the scheduled cursor with the remaining submissions.
        let pending = (request.scheduled_consumed - request.consumed_tokens) as usize;
        debug_assert_eq!(pending, self.pending_token_ceiling(request.handle));
        pending
    }

    pub(super) fn pending_token_ceiling(&self, handle: RequestHandle) -> usize {
        self.submissions
            .values()
            .filter_map(|submission| submission.as_text())
            .map(|submission| {
                submission
                    .lanes
                    .iter()
                    .filter(|lane| lane.request == handle)
                    .map(|lane| submission.lane_advance_ceiling(lane))
                    .sum::<usize>()
            })
            .sum()
    }

    pub(super) fn speculative_curve(&self, request: &LiveRequest, optimistic: bool) -> Vec<f64> {
        #[cfg(test)]
        CURVE_EVALUATIONS.set(CURVE_EVALUATIONS.get() + 1);
        if self.gpu_confidence() {
            let forecast = self.forecasts.requests[request.handle.slot as usize].as_ref()
                .filter(|forecast| forecast.request == request.handle)
                .cloned().unwrap_or_else(|| Forecast::new(request.handle, &self.forecasts.population, request.generated_tokens));
            let mut cumulative_factor = 1.0f64;
            let mut bound = 1.0f64;
            forecast.prefixes.iter().enumerate().map(|(depth, estimate)| {
                cumulative_factor *= forecast.calibration_factor(depth, &self.forecasts.calibration);
                let calibrated = estimate.mean() * cumulative_factor;
                let value = if optimistic {
                    let info = estimate.weight_at(request.generated_tokens)
                        .min(forecast.calibration_information(depth, request.generated_tokens));
                    calibrated + (20.0f64.ln() / (2.0 * info.max(1e-9))).sqrt()
                } else {
                    calibrated
                };
                bound = bound.min(value.clamp(0.0, 1.0));
                bound
            }).collect()
        } else {
            request.acceptance.curve(request.generated_tokens, optimistic)
        }
    }

    /// Whether the model reports per-depth confidence on the GPU rather than leaving it to host estimates.
    pub(super) fn gpu_confidence(&self) -> bool {
        self.capabilities.speculative_allocations.iter().any(|shape| shape.4 == crate::execution::PrefixAllocation::Gpu)
    }

    pub(super) fn gpu_prefix_allocation(&self, batch: usize, drafts: usize, width: usize, packed: usize) -> bool {
        self.capabilities.speculative_allocations.iter().any(|&(b, d, w, p, allocation)|
            (b, d, w, p) == (batch, drafts, width, packed) && allocation == crate::execution::PrefixAllocation::Gpu)
    }

    fn round_ceilings(&self, mask: u64, drafts: usize, width: usize) -> [usize; REQUEST_LANES] {
        std::array::from_fn(|slot| {
            if mask & (1 << slot) == 0 { 0 } else {
                self.speculative_tokens(self.slots[slot].request.as_ref().unwrap(), width.min(drafts + 1))
            }
        })
    }

    pub(super) fn round_lengths(&self, mask: u64, batch: usize, drafts: usize, width: usize, packed: usize) -> [usize; REQUEST_LANES] {
        self.round_lengths_optimistic(mask, batch, drafts, width, packed, false)
    }

    pub(super) fn round_lengths_optimistic(&self, mask: u64, batch: usize, drafts: usize, width: usize, packed: usize, optimistic: bool) -> [usize; REQUEST_LANES] {
        let ceilings = self.round_ceilings(mask, drafts, width);
        if self.gpu_prefix_allocation(batch, drafts, width, packed)
            || self.speculative_fixed_width.is_some() || ceilings.iter().sum::<usize>() <= packed {
            return ceilings;
        }
        let (values, _, _) = self.lane_values(self.window_remaining().unwrap_or(0));
        self.prefix_lengths_with_values(mask, batch, drafts, width, packed, true, &values, optimistic)
    }

    pub(super) fn estimated_round_lengths(&self, mask: u64, batch: usize, drafts: usize, width: usize, packed: usize, optimistic: bool) -> [usize; REQUEST_LANES] {
        let (values, _, _) = self.lane_values(self.window_remaining().unwrap_or(0));
        self.prefix_lengths_with_values(mask, batch, drafts, width, packed, false, &values, optimistic)
    }

    pub(super) fn prefix_lengths_with_values(&self, mask: u64, batch: usize, drafts: usize, width: usize, packed: usize,
        preserve_gpu_ceilings: bool, values: &[LaneValue; REQUEST_LANES], optimistic: bool) -> [usize; REQUEST_LANES] {
        let mut lengths = [0; REQUEST_LANES];
        let ceiling = self.round_ceilings(mask, drafts, width);
        let gpu = self.gpu_prefix_allocation(batch, drafts, width, packed);
        if (gpu && preserve_gpu_ceilings) || (!gpu && self.speculative_fixed_width.is_some())
            || ceiling.iter().sum::<usize>() <= packed { return ceiling; }
        for slot in bits(mask) { lengths[slot] = 1; }
        let remaining = packed.saturating_sub(mask.count_ones() as usize);
        if remaining == 0 { return lengths; }
        let alpha = self.policy.alpha_for_batch(batch);
        let probabilities: [Vec<f64>; REQUEST_LANES] = std::array::from_fn(|slot| {
            if mask & (1 << slot) == 0 { return Vec::new(); }
            let request = self.slots[slot].request.as_ref().unwrap();
            if gpu { self.speculative_curve(request, optimistic) }
            else {
                request.acceptance.curve(request.generated_tokens, optimistic)
                    .into_iter().map(|probability| {
                        let powered = if alpha == 1.0 { probability } else { probability.powf(alpha) };
                        powered * values[slot].output_token
                    }).collect()
            }
        });
        let mut positions = Vec::new();
        for slot in bits(mask) {
            for depth in 0..ceiling[slot].saturating_sub(1) {
                positions.push((probabilities[slot][depth], depth, slot));
            }
        }
        rank_prefixes(&mut positions);
        for (_, _, slot) in positions.into_iter().take(remaining) {
            lengths[slot] += 1;
        }
        lengths
    }

    fn fill_host_prefix_ranking(
        &self,
        out: &mut HostPrefixRanking,
        scores: &mut Vec<(f64, usize, usize)>,
        available: &[usize],
        batch: usize,
        drafts: usize,
        width: usize,
        values: &[LaneValue; REQUEST_LANES],
        optimistic: bool,
    ) {
        out.clear();
        scores.clear();
        let alpha = self.policy.alpha_for_batch(batch);
        for &slot in available {
            let request = self.slots[slot].request.as_ref().unwrap();
            let limit = self.speculative_tokens(request, width.min(drafts + 1));
            let curve = request.acceptance.curve(request.generated_tokens, optimistic);
            let probs = &mut out.probabilities[slot];
            if alpha == 1.0 {
                probs.extend_from_slice(&curve);
            } else {
                probs.extend(curve.into_iter().map(|probability| probability.powf(alpha)));
            }
            for position in 0..limit.saturating_sub(1) {
                scores.push((probs[position] * values[slot].output_token, position, slot));
            }
        }
        rank_prefixes(scores);
        for (rank, &(_, _, slot)) in scores.iter().enumerate() {
            out.ranks_by_slot[slot].push(rank);
            out.slots_by_rank.push(slot);
        }
    }

    #[cfg(test)]
    pub(super) fn host_prefix_ranking(&self, available: &[usize], batch: usize, drafts: usize, width: usize,
        values: &[LaneValue; REQUEST_LANES], optimistic: bool) -> HostPrefixRanking {
        let mut ranking = HostPrefixRanking::new();
        let mut scores = Vec::new();
        self.fill_host_prefix_ranking(
            &mut ranking,
            &mut scores,
            available,
            batch,
            drafts,
            width,
            values,
            optimistic,
        );
        ranking
    }

    pub(super) fn speculative_information(&self, request: &LiveRequest, depth: usize) -> f64 {
        self.forecasts.requests[request.handle.slot as usize].as_ref().filter(|forecast| forecast.request == request.handle)
            .map_or_else(|| request.acceptance.information(depth, request.generated_tokens),
                |forecast| {
                    let info = forecast.prefixes[depth].weight_at(request.generated_tokens);
                    if self.gpu_confidence() {
                        info.min(forecast.calibration_information(depth, request.generated_tokens))
                    } else {
                        info
                    }
                })
    }

    pub(super) fn expected_speculative_tokens(&self, request: &LiveRequest, batch: usize, width: usize) -> f64 {
        self.proposal_forecast_tokens(request, batch, width, false)
    }

    pub(super) fn proposal_forecast_tokens(&self, request: &LiveRequest, batch: usize, width: usize, optimistic: bool) -> f64 {
        if width <= 1 {
            return f64::from(width != 0);
        }
        forecast_tokens(&self.powered_curve(request, batch, optimistic), width)
    }

    /// Prefix survival raised to the adaptive verification exponent for `batch`.
    pub(super) fn powered_curve(&self, request: &LiveRequest, batch: usize, optimistic: bool) -> Vec<f64> {
        let curve = self.speculative_curve(request, optimistic);
        let alpha = self.policy.alpha_for_batch(batch);
        if alpha == 1.0 {
            return curve;
        }
        #[cfg(test)]
        POWERED_CURVE_EVALUATIONS.set(POWERED_CURVE_EVALUATIONS.get() + 1);
        curve.into_iter().map(|p| p.powf(alpha)).collect()
    }

    pub(super) fn active_spec_bin_for_mask(&self, mask: u64) -> usize {
        let max_pos = bits(mask)
            .filter_map(|slot| self.slots[slot].request.as_ref())
            .map(|r| r.scheduled_consumed)
            .max()
            .unwrap_or(0);
        cost::spec_context_bin_for_pos(max_pos)
    }

    pub(super) fn active_decode_spec_bin(&self) -> usize {
        let max_pos = self
            .slots
            .iter()
            .filter_map(|entry| entry.request.as_ref())
            .filter(|r| r.phase == RequestPhase::Decode)
            .map(|r| r.scheduled_consumed)
            .max()
            .unwrap_or(0);
        cost::spec_context_bin_for_pos(max_pos)
    }

    pub(super) fn speculative_duration(&self, request: &LiveRequest, batch: usize, width: usize) -> Option<u64> {
        let spec_bin = cost::spec_context_bin_for_pos(request.scheduled_consumed);
        if self.speculative_fixed_width.is_none() {
            // The full B x W graph is among the rounds this table minimizes over.
            return self.costs.packed_round_duration_for_bin(spec_bin, batch, width);
        }
        let length = self.speculative_tokens(request, width);
        self.costs.packed_round_shapes_for_bin(spec_bin).filter(|shape| shape.batch == batch && shape.width == width
            && shape.drafts + 1 >= length && shape.tokens >= length)
            .fold(None, |best, shape| cost::min_measured_duration(best, shape.nanos))
    }

    pub(super) fn observe_packed_forecasts(&mut self, step: &ScheduledStep,
        records: &[CompletionRecord], confidence: &[Vec<f32>],
        observed_realized: &[(usize, usize, f64)]) {
        // A model that does not report GPU confidence feeds the population from host estimates instead.
        let gpu_confidence = self.gpu_confidence();
        let mut round_cal = if gpu_confidence {
            vec![(0.0f64, 0.0f64, 0.0f64, 0usize); self.forecasts.calibration.len()]
        } else {
            Vec::new()
        };
        let mut cursor = 0usize;
        for (row, lane) in step.lanes.iter().enumerate() {
            while cursor < observed_realized.len() && observed_realized[cursor].0 < row {
                cursor += 1;
            }
            let row_start = cursor;
            while cursor < observed_realized.len() && observed_realized[cursor].0 == row {
                cursor += 1;
            }
            let row_realized = &observed_realized[row_start..cursor];
            let record = &records[lane.request.slot as usize];
            let Some(vector) = record.vector.as_ref() else { continue; };
            if !matches!(record.status, 1 | 2)
                || vector.emitted_count == 0
                || !self.request(lane.request).is_ok_and(|r| r.error_code.is_none())
            {
                continue;
            }
            let generated = (record.generated_tokens - vector.emitted_count) as u32;
            let mut forecast = self.forecasts.requests[lane.request.slot as usize].take()
                .filter(|forecast| forecast.request == lane.request)
                .unwrap_or_else(|| Forecast::new(lane.request, &self.forecasts.population, generated));
            let conf_limit = step.draft_tokens.min(confidence[row].len()).min(forecast.prefixes.len());
            let realized_limit = lane.tokens.saturating_sub(1).min(conf_limit);
            let observe_limit = if gpu_confidence { conf_limit } else { realized_limit };
            let cal_factors = if gpu_confidence && realized_limit >= 1 {
                let mut cumulative_factor = 1.0f64;
                (0..realized_limit)
                    .map(|depth| {
                        cumulative_factor *= forecast.calibration_factor(depth, &self.forecasts.calibration);
                        cumulative_factor
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let mut host_pred = if !cal_factors.is_empty() {
                let mut bound = 1.0f64;
                (0..realized_limit).map(|depth| {
                    let calibrated = forecast.prefixes[depth].mean() * cal_factors[depth];
                    bound = bound.min(calibrated.clamp(0.0, 1.0));
                    bound as f32
                }).collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let mut actual_cal = if !host_pred.is_empty() {
                Vec::with_capacity(realized_limit)
            } else {
                Vec::new()
            };
            let mut step_confidences = Vec::with_capacity(realized_limit);
            let mut prefix = 1.0f32;
            let mut actual_bound = 1.0f64;
            for depth in 0..observe_limit {
                let step_c = confidence[row][depth];
                prefix *= step_c;
                if depth < realized_limit {
                    step_confidences.push(step_c);
                    if !host_pred.is_empty() {
                        let calibrated = f64::from(prefix) * cal_factors[depth];
                        actual_bound = actual_bound.min(calibrated.clamp(0.0, 1.0));
                        actual_cal.push(actual_bound as f32);
                    }
                }
                forecast.prefixes[depth].observe(f64::from(prefix), generated);
                if gpu_confidence { self.forecasts.observe_population(depth, prefix); }
            }
            if !host_pred.is_empty() {
                self.forecasts.observe_surplus(actual_cal, std::mem::take(&mut host_pred));
            }
            if gpu_confidence {
                let mut prev_realized = 1.0f64;
                for &(_, depth, realized) in row_realized {
                    if let Some(&step_c) = step_confidences.get(depth) {
                        let sample_weight = prev_realized.clamp(0.0, 1.0);
                        if sample_weight > 1e-6 {
                            let cond_realized = (realized / sample_weight).clamp(0.0, 1.0);
                            let cond_pred = f64::from(step_c).clamp(0.0, 1.0);
                            forecast.observe_calibration(
                                depth, cond_realized, cond_pred, sample_weight, generated, &self.forecasts.calibration,
                            );
                            if let Some(acc) = round_cal.get_mut(depth) {
                                acc.0 += sample_weight * cond_realized;
                                acc.1 += sample_weight * cond_pred;
                                acc.2 += sample_weight;
                                acc.3 += 1;
                            }
                        }
                        prev_realized = realized;
                    }
                }
            }
            self.forecasts.requests[lane.request.slot as usize] = Some(forecast);
        }
        // Update the global calibration prior once per completed round using the round's
        // survival-weighted conditional realized and predicted probabilities across contributing
        // lanes, so a single correlated large-batch dip cannot overwrite the prior in one step.
        if gpu_confidence {
            for (depth, (sum_real, sum_pred, sum_w, count)) in round_cal.into_iter().enumerate() {
                if count > 0 && sum_w > 1e-6 {
                    let round_w = (sum_w / count as f64).clamp(0.0, 1.0);
                    self.forecasts.observe_calibration_weighted(
                        depth,
                        (sum_real / sum_w).clamp(0.0, 1.0),
                        (sum_pred / sum_w).clamp(0.0, 1.0),
                        round_w,
                    );
                }
            }
        }
    }
}

impl RequestScheduler {
    fn fixed_round_candidate(
        &self,
        shape: &cost::PackedRoundShape,
        prefixes: &[(usize, usize, f64)],
        values: &[LaneValue; REQUEST_LANES],
        age: f64,
        allowed_mask: u64,
        require_mask: u64,
    ) -> Option<Candidate> {
        let offers: Vec<_> = prefixes
            .iter()
            .filter_map(|&(slot, length, expected)| {
                ((allowed_mask & (1u64 << slot)) != 0 && length != 0 && length <= shape.tokens)
                    .then(|| (slot, length, values[slot].decode(expected, shape.nanos as f64 / 1e6)))
            })
            .collect();
        let &(_, first_length, _) = offers.first()?;
        if require_mask != 0
            && !offers
                .iter()
                .any(|&(slot, _, _)| (require_mask & (1u64 << slot)) != 0)
        {
            return None;
        }
        let scores: Vec<_> = offers.iter().map(|&(slot, _, value)| (slot, value)).collect();
        let best_required_cohort = |cap: usize| -> Option<u64> {
            if cap == 0 {
                return None;
            }
            let unconstrained = best_cohort::<REQUEST_LANES>(&scores, cap);
            if require_mask == 0 || (unconstrained & require_mask) != 0 {
                return Some(unconstrained);
            }
            let (best_req_slot, _) = scores
                .iter()
                .copied()
                .filter(|&(slot, _)| (require_mask & (1u64 << slot)) != 0)
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?;
            if cap == 1 {
                return Some(1u64 << best_req_slot);
            }
            let rest: Vec<_> = scores
                .iter()
                .copied()
                .filter(|&(slot, _)| slot != best_req_slot)
                .collect();
            Some((1u64 << best_req_slot) | best_cohort::<REQUEST_LANES>(&rest, cap - 1))
        };
        let unconstrained = best_required_cohort(shape.batch)?;
        let full_rows: usize = offers
            .iter()
            .filter(|&&(slot, _, _)| unconstrained & (1 << slot) != 0)
            .map(|offer| offer.1)
            .sum();
        let mask = if full_rows <= shape.tokens {
            unconstrained
        } else if offers.iter().all(|&(_, length, _)| length == first_length) {
            best_required_cohort(shape.batch.min(shape.tokens / first_length))?
        } else {
            let budget = shape.tokens.min(offers.iter().map(|offer| offer.1).sum());
            let mut lengths: Vec<_> = offers.iter().map(|offer| offer.1).collect();
            lengths.sort_unstable();
            let mut minimum_rows = vec![0];
            for length in lengths {
                minimum_rows.push(minimum_rows.last().unwrap() + length);
            }
            let maximum_lanes = minimum_rows.iter().take_while(|&&rows| rows <= budget).count() - 1;
            let count = shape.batch.min(maximum_lanes);
            // A row budget that already bounds cohort size needs no cardinality dimension.
            let cardinality = maximum_lanes > shape.batch;
            let stride = budget + 1;
            let layers = if cardinality { count + 1 } else { 1 };
            let req_dims = if require_mask != 0 { 2 } else { 1 };
            let layer_size = layers * stride;
            let mut states = vec![None; req_dims * layer_size];
            states[0] = Some((0.0, 0u64));
            let maximum_length = offers.iter().map(|offer| offer.1).max().unwrap();
            for (index, &(slot, length, value)) in offers.iter().enumerate() {
                let first = usize::from(cardinality);
                let last = if cardinality { count.min(index + 1) } else { 0 };
                let satisfies_req = require_mask != 0 && (require_mask & (1u64 << slot)) != 0;
                for lanes in (first..=last).rev() {
                    let previous = if cardinality { lanes - 1 } else { 0 };
                    let lower = length + if cardinality { minimum_rows[previous] } else { 0 };
                    let upper = budget.min(length + if cardinality { previous * maximum_length } else { budget });
                    for rows in (lower..=upper).rev() {
                        for prev_req in (0..req_dims).rev() {
                            let Some((before, mask)) =
                                states[prev_req * layer_size + previous * stride + rows - length]
                            else {
                                continue;
                            };
                            let next_req = usize::from(prev_req != 0 || satisfies_req);
                            let candidate = (before + value, mask | (1 << slot));
                            let destination =
                                &mut states[next_req * layer_size + lanes * stride + rows];
                            if destination.is_none_or(|old: (f64, u64)| candidate.0 > old.0
                                || candidate.0 == old.0 && (candidate.1.count_ones() > old.1.count_ones()
                                    || candidate.1.count_ones() == old.1.count_ones() && candidate.1 < old.1))
                            {
                                *destination = Some(candidate);
                            }
                        }
                    }
                }
            }
            let target_slice = if require_mask != 0 {
                &states[layer_size..]
            } else {
                &states[..layer_size]
            };
            target_slice
                .iter()
                .copied()
                .flatten()
                .max_by(|a, b| a.0.total_cmp(&b.0)
                    .then(a.1.count_ones().cmp(&b.1.count_ones()))
                    .then(b.1.cmp(&a.1)))?
                .1
        };
        if mask == 0 { return None; }
        debug_assert!(require_mask == 0 || (mask & require_mask) != 0);
        let value = offers.iter().filter(|&&(slot, _, _)| mask & (1 << slot) != 0)
            .map(|offer| offer.2).sum();
        let mut host_lengths = [0; REQUEST_LANES];
        for &(slot, length, _) in &offers {
            if mask & (1 << slot) != 0 { host_lengths[slot] = length; }
        }
        let rate = ValueRate::new(shape.nanos, value, age);
        Some(Candidate { host_lengths: Some(host_lengths), draft_tokens: shape.drafts, kind: GraphKind::Speculative,
            mask, batch: shape.batch, capacity: shape.width, packed_token_capacity: shape.tokens,
            prefill_capacity: 0, prefill_slot: None, work: 0, duration_ns: shape.nanos,
            rate, feedback: false, cold_seed_prefill: false })
    }
}

/// Reusable per-step scratch buffers for `packed_round_candidates_with_curves`, hoisted onto
/// `RequestScheduler` to eliminate per-step `HashMap` and `[Vec<usize>; 64]` heap allocations.
pub(super) struct ForecastScratchEntry {
    key: (u64, usize, usize),
    gains: Vec<f64>,
    slot_prices: Vec<f64>,
    ranks: [Vec<usize>; REQUEST_LANES],
}

impl ForecastScratchEntry {
    fn new() -> Self {
        Self {
            key: (0, 0, 0),
            gains: Vec::new(),
            slot_prices: Vec::new(),
            ranks: std::array::from_fn(|_| Vec::new()),
        }
    }

    fn reset(&mut self, key: (u64, usize, usize)) {
        self.key = key;
        self.gains.clear();
        self.slot_prices.clear();
        for lane in &mut self.ranks {
            lane.clear();
        }
    }
}

pub(super) struct RoundsScratch {
    available: Vec<usize>,
    order: Vec<(usize, f64)>,
    frontier: std::collections::BinaryHeap<usize>,
    scores: Vec<(f64, usize, usize)>,
    forecasts: Vec<ForecastScratchEntry>,
    forecasts_len: usize,
    fixed_prefixes: Vec<((u64, usize, usize), Vec<(usize, usize, f64)>)>,
    fixed_prefixes_len: usize,
    host_rankings: Vec<((u64, usize, usize), HostPrefixRanking)>,
    host_rankings_len: usize,
}

impl Default for RoundsScratch {
    fn default() -> Self {
        Self {
            available: Vec::with_capacity(REQUEST_LANES),
            order: Vec::with_capacity(REQUEST_LANES),
            frontier: std::collections::BinaryHeap::with_capacity(128),
            scores: Vec::with_capacity(128),
            forecasts: Vec::with_capacity(8),
            forecasts_len: 0,
            fixed_prefixes: Vec::with_capacity(4),
            fixed_prefixes_len: 0,
            host_rankings: Vec::with_capacity(4),
            host_rankings_len: 0,
        }
    }
}

#[cfg(test)]
impl RoundsScratch {
    pub(super) fn host_rankings_allocated(&self) -> usize {
        self.host_rankings.len()
    }
}

impl RequestScheduler {
    #[cfg(test)]
    pub(super) fn packed_round_candidates(&self, output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES], age: f64, optimistic: bool) {
        let mut curves = CurveCache::new(optimistic);
        self.packed_round_candidates_with_curves(output, values, age, optimistic, &mut curves);
    }

    /// Price packed speculative rounds while reusing per-lane raw and powered curves for the same `optimistic` mode.
    pub(super) fn packed_round_candidates_with_curves(&self, output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES], age: f64, optimistic: bool, curves: &mut CurveCache) {
        let mut scratch_guard = self.rounds_scratch.borrow_mut();
        let scratch = &mut *scratch_guard;
        scratch.available.clear();
        for (slot, entry) in self.slots.iter().enumerate() {
            if let Some(request) = entry.request.as_ref()
                && request.phase == RequestPhase::Decode
                && self.eligible(request)
            {
                scratch.available.push(slot);
            }
        }
        scratch.forecasts_len = 0;
        scratch.fixed_prefixes_len = 0;
        scratch.host_rankings_len = 0;
        if scratch.available.is_empty() {
            return;
        }
        let mut shallow_mask = 0u64;
        let mut deep_mask = 0u64;
        for &slot in &scratch.available {
            let pos = self.slots[slot].request.as_ref().unwrap().scheduled_consumed;
            if cost::spec_context_bin_for_pos(pos) == 0 {
                shallow_mask |= 1u64 << slot;
            } else {
                deep_mask |= 1u64 << slot;
            }
        }
        let all_mask = shallow_mask | deep_mask;
        let mixed_bins = shallow_mask != 0 && deep_mask != 0;
        for (shape, deep_nanos) in self.costs.packed_round_shapes_both_bins() {
            if shape.batch > self.limits.request_slots
                || !self.speculative_widths_for(shape.batch).contains(&shape.width) { continue; }
            let alpha = self.policy.alpha_for_batch(shape.batch);
            let alpha_bits = alpha.to_bits();
            let cache_key = (alpha_bits, shape.drafts, shape.width);
            if self.speculative_fixed_width.is_some()
                && !self.gpu_prefix_allocation(shape.batch, shape.drafts, shape.width, shape.tokens) {
                let prefix_idx = if let Some(pos) = scratch.fixed_prefixes[..scratch.fixed_prefixes_len]
                    .iter()
                    .position(|(k, _)| *k == cache_key)
                {
                    pos
                } else {
                    let pos = scratch.fixed_prefixes_len;
                    if pos == scratch.fixed_prefixes.len() {
                        scratch
                            .fixed_prefixes
                            .push((cache_key, Vec::with_capacity(scratch.available.len())));
                    } else {
                        scratch.fixed_prefixes[pos].0 = cache_key;
                        scratch.fixed_prefixes[pos].1.clear();
                    }
                    let buf = &mut scratch.fixed_prefixes[pos].1;
                    for &slot in &scratch.available {
                        let request = self.slots[slot].request.as_ref().unwrap();
                        let length = self.speculative_tokens(request, shape.width.min(shape.drafts + 1));
                        let expected = f64::from(length != 0) + request.acceptance.curve(
                            request.generated_tokens, false)[..length.saturating_sub(1)]
                            .iter().map(|&probability| {
                                if alpha == 1.0 { probability }
                                else { probability.powf(alpha) }
                            }).sum::<f64>();
                        buf.push((slot, length, expected));
                    }
                    scratch.fixed_prefixes_len += 1;
                    pos
                };
                if !mixed_bins {
                    let priced = cost::PackedRoundShape {
                        nanos: if deep_mask != 0 { deep_nanos } else { shape.nanos },
                        ..shape
                    };
                    if let Some(candidate) = self.fixed_round_candidate(
                        &priced,
                        &scratch.fixed_prefixes[prefix_idx].1,
                        values,
                        age,
                        all_mask,
                        0,
                    ) {
                        output.push(candidate);
                    }
                } else {
                    if let Some(candidate) = self.fixed_round_candidate(
                        &shape,
                        &scratch.fixed_prefixes[prefix_idx].1,
                        values,
                        age,
                        shallow_mask,
                        0,
                    ) {
                        output.push(candidate);
                    }
                    let deep_shape = cost::PackedRoundShape { nanos: deep_nanos, ..shape };
                    if let Some(candidate) = self.fixed_round_candidate(
                        &deep_shape,
                        &scratch.fixed_prefixes[prefix_idx].1,
                        values,
                        age,
                        all_mask,
                        deep_mask,
                    ) {
                        output.push(candidate);
                    }
                }
                continue;
            }
            // Speculative positions ranked by marginal forecast tokens; shapes with equal
            // alpha, draft, and width bounds share the ranking.
            let gpu_alloc = self.gpu_prefix_allocation(shape.batch, shape.drafts, shape.width, shape.tokens);
            let depth_cap = shape.drafts.min(shape.width.saturating_sub(1));
            let forecast_idx = if let Some(pos) = scratch.forecasts[..scratch.forecasts_len]
                .iter()
                .position(|entry| entry.key == cache_key)
            {
                pos
            } else {
                let pos = scratch.forecasts_len;
                if pos == scratch.forecasts.len() {
                    scratch.forecasts.push(ForecastScratchEntry::new());
                }
                let entry = &mut scratch.forecasts[pos];
                entry.reset(cache_key);
                scratch.scores.clear();
                for &slot in &scratch.available {
                    let request = self.slots[slot].request.as_ref().unwrap();
                    let limit = self.speculative_tokens(request, (shape.drafts + 1).min(shape.width));
                    if limit <= 1 {
                        continue;
                    }
                    let curve = curves.get_or_insert_with(slot, alpha, optimistic, || {
                        self.speculative_curve(request, optimistic)
                    });
                    let mut before = 1.0;
                    for position in 0..limit.saturating_sub(1) {
                        let total = forecast_tokens(curve, position + 2);
                        scratch.scores.push((total - before, position, slot));
                        before = total;
                    }
                }
                scratch.scores.sort_unstable_by(|a, b|
                    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                entry.gains.extend(scratch.scores.iter().map(|&(score, _, slot)|
                    score * values[slot].output_token));
                entry.slot_prices.extend(scratch.scores.iter().map(|&(_, _, slot)|
                    values[slot].output_token));
                for (rank, &(_, _, slot)) in scratch.scores.iter().enumerate() {
                    entry.ranks[slot].push(rank);
                }
                scratch.forecasts_len += 1;
                pos
            };
            let surplus_table = if self.gpu_confidence() {
                self.forecasts.surplus_table(depth_cap)
            } else {
                None
            };
            let host_ranking_idx = if gpu_alloc {
                None
            } else if let Some(pos) = scratch.host_rankings[..scratch.host_rankings_len]
                .iter()
                .position(|(k, _)| *k == cache_key)
            {
                Some(pos)
            } else {
                let pos = scratch.host_rankings_len;
                if pos == scratch.host_rankings.len() {
                    scratch
                        .host_rankings
                        .push((cache_key, HostPrefixRanking::new()));
                } else {
                    scratch.host_rankings[pos].0 = cache_key;
                }
                self.fill_host_prefix_ranking(
                    &mut scratch.host_rankings[pos].1,
                    &mut scratch.scores,
                    &scratch.available,
                    shape.batch,
                    shape.drafts,
                    shape.width,
                    values,
                    optimistic,
                );
                scratch.host_rankings_len += 1;
                Some(pos)
            };
            let forecast = &scratch.forecasts[forecast_idx];
            let (gains, slot_prices, ranks) = (&forecast.gains, &forecast.slot_prices, &forecast.ranks);
            let host_ranking = host_ranking_idx.map(|idx| &scratch.host_rankings[idx].1);
            let mut limits = [0; REQUEST_LANES];
            let mut draft_totals = [0.0; REQUEST_LANES];
            for &slot in &scratch.available {
                let request = self.slots[slot].request.as_ref().unwrap();
                draft_totals[slot] = ranks[slot]
                    .iter()
                    .take(shape.tokens - 1)
                    .map(|&rank| gains[rank])
                    .sum::<f64>();
                limits[slot] = self.speculative_tokens(request, (shape.drafts + 1).min(shape.width));
            }
            // When shallow (<64K) and deep (>=64K) decoders coexist, price purely-shallow
            // cohorts against bin 0 separately from deep-inclusive cohorts priced against bin 1
            // so `candidate.duration_ns` and `ValueRate` always match `active_spec_bin_for_mask`.
            let pass_specs: [(u64, u64, u64, usize); 2] = if mixed_bins {
                [
                    (shallow_mask, 0, shape.nanos, 0),
                    (all_mask, deep_mask, deep_nanos, 1),
                ]
            } else if deep_mask != 0 {
                [(all_mask, 0, deep_nanos, 1), (0, 0, 0, 0)]
            } else {
                [(all_mask, 0, shape.nanos, 0), (0, 0, 0, 0)]
            };
            let pass_count = if mixed_bins { 2 } else { 1 };
            for &(allowed_mask, require_deep_mask, nanos, expected_bin) in &pass_specs[..pass_count] {
                let mut base = [0.0; REQUEST_LANES];
                let mut full = [0.0; REQUEST_LANES];
                for &slot in &scratch.available {
                    if (allowed_mask & (1u64 << slot)) == 0 {
                        continue;
                    }
                    base[slot] = values[slot].decode(1.0, nanos as f64 / 1e6);
                    full[slot] = base[slot] + draft_totals[slot];
                }
                let mut best: Option<(u64, f64, Option<[usize; REQUEST_LANES]>)> = None;
                // Alternate bounded orderings expose long useful prefixes, delivery
                // fairness, and short tails. Every cohort is priced by its causal
                // prefix allocation and the full measured physical B/D/W/P round.
                for ordering in 0..3 {
                    scratch.order.clear();
                    scratch.order.extend(
                        scratch
                            .available
                            .iter()
                            .copied()
                            .filter(|&slot| (allowed_mask & (1u64 << slot)) != 0)
                            .map(|slot| {
                                (
                                    slot,
                                    match ordering {
                                        0 => full[slot],
                                        1 => base[slot],
                                        _ => full[slot] / limits[slot] as f64,
                                    },
                                )
                            }),
                    );
                    // Only the leading cohort-size entries of the total order are used.
                    let rank = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
                    let cohort = shape.batch.min(shape.tokens);
                    if cohort == 0 || scratch.order.is_empty() {
                        continue;
                    }
                    if require_deep_mask != 0 {
                        // Place the highest-ranked deep slot first so every prefix 1..=cohort
                        // runs in bin 1 (`active_spec_bin_for_mask(mask) == 1`) while still
                        // reproducing every unconstrained deep-inclusive prefix.
                        let Some(best_deep_idx) = scratch
                            .order
                            .iter()
                            .enumerate()
                            .filter(|&(_, &(slot, _))| (require_deep_mask & (1u64 << slot)) != 0)
                            .min_by(|(_, a), (_, b)| rank(a, b))
                            .map(|(idx, _)| idx)
                        else {
                            continue;
                        };
                        scratch.order.swap(0, best_deep_idx);
                        let rest_cohort = cohort - 1;
                        if rest_cohort == 0 {
                            scratch.order.truncate(1);
                        } else {
                            let rest = &mut scratch.order[1..];
                            if (1..rest.len()).contains(&rest_cohort) {
                                rest.select_nth_unstable_by(rest_cohort - 1, rank);
                                scratch.order.truncate(1 + rest_cohort);
                            }
                            scratch.order[1..].sort_unstable_by(rank);
                        }
                    } else {
                        if (1..scratch.order.len()).contains(&cohort) {
                            scratch.order.select_nth_unstable_by(cohort - 1, rank);
                            scratch.order.truncate(cohort);
                        }
                        scratch.order.sort_unstable_by(rank);
                    }
                    scratch.frontier.clear();
                    let mut host_lengths = [0; REQUEST_LANES];
                    // A lane's value changes only when its host prefix length does.
                    let mut lane_terms = [(0, 0.0); REQUEST_LANES];
                    let (mut mask, mut pending_value, mut draft_value, mut draft_cap, mut total_ceiling_drafts) =
                        (0u64, 0., 0., 0., 0usize);
                    for (count, &(slot, _)) in scratch.order.iter().take(cohort).enumerate() {
                        mask |= 1 << slot;
                        pending_value += base[slot];
                        let value = if let Some(ranking) = host_ranking {
                            ranking.extend_cohort(slot, &mut host_lengths, &mut scratch.frontier, shape.tokens - count - 1);
                            bits(mask).map(|slot| {
                                if lane_terms[slot].0 != host_lengths[slot] {
                                    let expected = 1.0 + ranking.probabilities[slot][..host_lengths[slot] - 1]
                                        .iter().sum::<f64>();
                                    lane_terms[slot] = (host_lengths[slot], values[slot].decode(expected, nanos as f64 / 1e6));
                                }
                                lane_terms[slot].1
                            }).sum()
                        } else {
                            // The heap retains the best P-count speculative positions.
                            // Its capacity decreases as pending rows enter; discarded
                            // positions cannot re-enter at a subsequent cohort size.
                            for &rank in &ranks[slot] {
                                scratch.frontier.push(rank);
                                draft_value += gains[rank];
                                draft_cap += slot_prices[rank];
                            }
                            total_ceiling_drafts += ranks[slot].len();
                            let lanes = count + 1;
                            let draft_budget = shape.tokens - lanes;
                            while scratch.frontier.len() > draft_budget {
                                let evicted = scratch.frontier.pop().unwrap();
                                draft_value -= gains[evicted];
                                draft_cap -= slot_prices[evicted];
                            }
                            let effective_draft = if lanes >= 2 && draft_budget > 0 && draft_budget < total_ceiling_drafts {
                                let surplus = surplus_table.as_ref().map_or(1.0, |t|
                                    t.factor(lanes, draft_budget, alpha));
                                (draft_value * surplus).min(draft_cap)
                            } else {
                                draft_value
                            };
                            pending_value + effective_draft
                        };
                        if best.is_none_or(|(old_mask, old_value, _)|
                            value > old_value || (value == old_value &&
                                (mask.count_ones(), std::cmp::Reverse(mask)) >
                                (old_mask.count_ones(), std::cmp::Reverse(old_mask)))) {
                            best = Some((mask, value, host_ranking.map(|_| host_lengths)));
                        }
                    }
                }
                if let Some((mask, value, host_lengths)) = best {
                    debug_assert_eq!(self.active_spec_bin_for_mask(mask), expected_bin);
                    let rate = ValueRate::new(nanos, value, age);
                    output.push(Candidate { host_lengths, draft_tokens: shape.drafts, kind: GraphKind::Speculative,
                        mask, batch: shape.batch, capacity: shape.width, packed_token_capacity: shape.tokens,
                        prefill_capacity: 0, prefill_slot: None, work: 0, duration_ns: nanos,
                        rate, feedback: false, cold_seed_prefill: false,
                        });
                }
            }
        }
    }
}

/// Expected tokens from a round of `width` positions with powered prefix survival.
pub(super) fn forecast_tokens(powered: &[f64], width: usize) -> f64 {
    f64::from(width != 0) + powered[..width.saturating_sub(1)].iter().sum::<f64>()
}
