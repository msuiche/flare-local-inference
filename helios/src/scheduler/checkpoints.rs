/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exact-prefix capture selection and request-local predicted work accounting.

use super::*;

pub(super) type SelectionCache = HashMap<(RequestHandle, bool), (CheckpointAccounting, bool, bool)>;

pub(super) struct PlanningScope<'a>(&'a std::cell::RefCell<Option<SelectionCache>>);

impl Drop for PlanningScope<'_> {
    fn drop(&mut self) {
        *self.0.borrow_mut() = None;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointAccounting {
    pub demand_epoch: u64,
    pub initial_prefill_ns: Option<u64>,
    pub productive_decode_ns: u64,
    pub extra_spent_ns: u64,
    baseline_interval: Option<(usize, usize)>,
    budgeted_anchor: Option<(usize, usize, usize)>,
    window_ends: Vec<usize>,
    reserved_ns: u64,
    fallback_spent_work: u64,
    cuts: Vec<Cut>,
}

impl CheckpointAccounting {
    pub(super) fn for_epoch(demand_epoch: u64, consumed: usize, prompt: usize) -> Self {
        Self {
            demand_epoch,
            baseline_interval: Some((consumed, prompt)),
            ..Self::default()
        }
    }
    pub(super) fn retain_window_ends(&mut self, ends: impl Iterator<Item = usize>) {
        self.window_ends.extend(ends);
        self.window_ends.sort_unstable();
        self.window_ends.dedup();
    }

    pub(super) fn clear_reservations(&mut self) {
        self.cuts.clear();
        self.reserved_ns = 0;
    }

    pub(super) fn reserve_copy(&mut self, cost: u64) {
        self.reserved_ns = self.reserved_ns.saturating_add(cost);
    }

    pub(super) fn refund_copy(&mut self, cost: u64) {
        self.reserved_ns = self.reserved_ns.saturating_sub(cost);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cut {
    endpoint: usize,
    role: RetentionRole,
    split_ns: u64,
    copy_ns: u64,
    fallback_split_work: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ArmedCapture {
    pub snapshot: SnapshotId,
    pub endpoint: u64,
    pub role: RetentionRole,
    pub copy_ns: u64,
    pub fence: Fence,
}

#[derive(Clone, Debug)]
pub(super) struct CapturePlan {
    handle: RequestHandle,
    accounting: CheckpointAccounting,
    anchor: usize,
    cut: Option<Cut>,
    quote: Option<cache_memory::SnapshotQuote>,
    reserve_guard: bool,
    wait_snapshots: usize,
    unknown: bool,
    budget: bool,
}

impl CapturePlan {
    pub(super) fn requires_feedback(&self) -> bool {
        self.cut.is_some() || self.reserve_guard
    }

    #[cfg(test)]
    pub(super) fn quote(&self) -> Option<&cache_memory::SnapshotQuote> {
        self.quote.as_ref()
    }

    #[cfg(test)]
    pub(super) fn wait_snapshots(&self) -> usize {
        self.wait_snapshots
    }
}

fn allowance(work: u64, fraction: f64) -> u64 {
    ((work as f64) * fraction).floor().min(u64::MAX as f64) as u64
}

fn anchor_split_affordable(budget_base: u64, split_ns: u64, spent_ns: u64, fraction: f64) -> bool {
    split_ns == 0 || spent_ns.saturating_add(split_ns) <= allowance(budget_base, fraction)
}

/// Capacity-token fallback work estimate for `[left, right)` when GPU prefill durations are
/// unmeasured: each chunk charges its padded graph capacity plus `min_cap` fixed launch overhead.
fn unmeasured_interval_work(
    catalog: &[PrefillCatalogCost],
    left: usize,
    right: usize,
) -> Option<u64> {
    let len = right.saturating_sub(left);
    if len == 0 {
        return Some(0);
    }
    let min_cap = catalog.first()?.capacity as u64;
    let max_cap = catalog.last()?.capacity;
    if max_cap == 0 {
        return None;
    }
    let full = (len / max_cap) as u64;
    let rem = len % max_cap;
    let mut total = full.checked_mul(min_cap.checked_add(max_cap as u64)?)?;
    if rem > 0 {
        let tail_cap = catalog
            .iter()
            .find(|entry| entry.capacity >= rem)
            .map_or(max_cap, |entry| entry.capacity) as u64;
        total = total.checked_add(min_cap.checked_add(tail_cap)?)?;
    }
    Some(total)
}

/// Conservative measured-duration lower bound for `[left, right)` when `interval_prefill_ns` is
/// unavailable because one or more required buckets are unmeasured. Returns `None` when no chunk
/// has a measured bucket at or below its padded capacity.
fn measured_interval_lower_bound_ns(
    catalog: &[PrefillCatalogCost],
    left: usize,
    right: usize,
) -> Option<u64> {
    let len = right.saturating_sub(left);
    if len == 0 {
        return Some(0);
    }
    let max_cap = catalog.last()?.capacity;
    if max_cap == 0 {
        return None;
    }
    let chunk_lower_bound = |size: usize, pos: u64| -> Option<u64> {
        let target_cap = catalog
            .iter()
            .find(|entry| entry.capacity >= size)
            .map_or(max_cap, |entry| entry.capacity);
        let entry_min_ns = |entry: &PrefillCatalogCost, fill: usize| -> Option<u64> {
            match (entry.non_terminal, entry.terminal) {
                (Some(a), Some(b)) => Some(a.predict(fill, pos).min(b.predict(fill, pos))),
                (Some(a), None) | (None, Some(a)) => Some(a.predict(fill, pos)),
                (None, None) => None,
            }
        };
        let lower_from_smaller = catalog
            .iter()
            .filter(|entry| entry.capacity <= target_cap)
            .filter_map(|entry| entry_min_ns(entry, size.min(entry.capacity)))
            .max();
        let upper_from_larger = catalog
            .iter()
            .filter(|entry| entry.capacity >= target_cap)
            .filter_map(|entry| entry_min_ns(entry, size))
            .min();
        match (lower_from_smaller, upper_from_larger) {
            (Some(lo), Some(hi)) => Some(lo.min(hi)),
            (Some(lo), None) => Some(lo),
            (None, _) => None,
        }
    };
    let full = len / max_cap;
    let rem = len % max_cap;
    let mut total = 0u64;
    let mut any_measured = false;
    if full > 0
        && let Some(ns) = chunk_lower_bound(max_cap, left as u64)
    {
        total = total.saturating_add(ns.saturating_mul(full as u64));
        any_measured = true;
    }
    if rem > 0
        && let Some(ns) = chunk_lower_bound(rem, left.saturating_add(full * max_cap) as u64)
    {
        total = total.saturating_add(ns);
        any_measured = true;
    }
    any_measured.then_some(total)
}

/// Returns whether `(used_work / avail_work) + (used_ns / avail_ns) <= 1` in exact integer
/// arithmetic, preventing concurrent double-spend across capacity-token and nanosecond budgets.
fn fallback_budget_fits(used_work: u64, avail_work: u64, used_ns: u64, avail_ns: u64) -> bool {
    if used_work > avail_work || used_ns > avail_ns {
        return false;
    }
    if used_work == 0 || used_ns == 0 {
        return true;
    }
    let lhs = u128::from(used_work) * u128::from(avail_ns);
    let rhs = u128::from(used_ns) * u128::from(avail_work);
    let cap = u128::from(avail_work) * u128::from(avail_ns);
    lhs.checked_add(rhs).is_some_and(|sum| sum <= cap)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillCatalogCost {
    pub(super) capacity: usize,
    pub(super) has_terminal: bool,
    pub(super) non_terminal: Option<cost::PrefillPredictor>,
    pub(super) terminal: Option<cost::PrefillPredictor>,
}

/// Whether `work` tokens for `nanos` cost less per token than `best`; a tie prefers more work.
fn cheaper(work: usize, nanos: u64, best: Option<(usize, u64)>) -> bool {
    best.is_none_or(|(old_work, old_ns)| {
        u128::from(nanos) * (old_work as u128) < u128::from(old_ns) * work as u128
            || (u128::from(nanos) * old_work as u128 == u128::from(old_ns) * work as u128
                && work > old_work)
    })
}

const MAX_RESIDUE_TABLE_UNIT: usize = 512;
const MIN_RESIDUE_TABLE_TAIL_UNITS: usize = 5;

#[derive(Clone, Copy)]
enum TailCacheHint {
    Auto,
    ForwardBand,
    SuffixLimit,
}

#[derive(Default)]
struct SuffixTailEntry {
    generation: u32,
    hits: u8,
    tail_start: usize,
    dp: Vec<[u64; 2]>,
}

/// Reusable interval prefill pricer scoped to one checkpoint selection or split evaluation.
/// Builds `PrefillCoverCatalog` once and memoizes tail DP tables across message boundaries
/// so multi-boundary selection avoids per-candidate allocations and O(M * tail_units) solves.
struct IntervalPrefillPricer<'a> {
    window_ends: &'a [usize],
    prefill_spans: &'a [std::ops::Range<usize>],
    catalog: &'a [PrefillCatalogCost],
    terminal_window: usize,
    has_terminal_catalog: bool,
    uniform: bool,
    max_catalog_cap: usize,
    max_terminal_cap: usize,
    constant_stride: Option<(usize, u64, bool)>,
    all_affine: bool,
    all_catalog_measured: bool,
    cover_catalog: Option<policy::PrefillCoverCatalog>,
    cover_tail_tokens: usize,
    dp_scratch: Vec<[u64; 2]>,
    const_tail_dp: Option<Vec<[u64; 2]>>,
    rem_tail_entries: Vec<SuffixTailEntry>,
    suffix_limit: usize,
    suffix_gen: u32,
    suffix_entries: Vec<SuffixTailEntry>,
    fwd_band_key: Option<(usize, bool)>,
    fwd_band: Vec<[u64; 2]>,
    cross_scratch: Vec<u64>,
}

impl<'a> IntervalPrefillPricer<'a> {
    fn new(
        window_ends: &'a [usize],
        prefill_spans: &'a [std::ops::Range<usize>],
        catalog: &'a [PrefillCatalogCost],
        terminal_window: usize,
    ) -> Self {
        let has_terminal_catalog = catalog.iter().any(|entry| entry.has_terminal);
        let uniform = terminal_window == 0 && !has_terminal_catalog;
        let cover_catalog = prefill_spans
            .is_empty()
            .then(|| policy::PrefillCoverCatalog::from_catalog_costs(catalog, terminal_window))
            .flatten();
        let cover_tail_tokens = cover_catalog
            .as_ref()
            .map_or(0, policy::PrefillCoverCatalog::tail_tokens);
        let max_catalog_cap = catalog.last().map_or(0, |entry| entry.capacity);
        // With every non-terminal cost known and full-chunk affine in `start_position`,
        // a full chunk of the per-token cheapest capacity dominates every partial fill
        // (since `theta_0 >= 0`), so consecutive full chunks before the next window end,
        // span start, terminal window, or capacity crossover collapse to O(1) arithmetic.
        let constant_stride = catalog
            .iter()
            .try_fold(None, |best, entry| {
                let nanos = entry.non_terminal?.full_chunk_affine().exact_constant_ns?;
                Some(if cheaper(entry.capacity, nanos, best.map(|(w, n, _)| (w, n))) {
                    Some((entry.capacity, nanos, entry.has_terminal))
                } else {
                    best
                })
            })
            .flatten();
        let all_affine = constant_stride.is_none()
            && !catalog.is_empty()
            && catalog.iter().all(|entry| entry.non_terminal.is_some());
        let all_catalog_measured = !catalog.is_empty()
            && catalog.iter().all(|entry| {
                entry.non_terminal.is_some() && (!entry.has_terminal || entry.terminal.is_some())
            });
        let max_terminal_cap = catalog
            .iter()
            .filter(|entry| entry.has_terminal)
            .map(|entry| entry.capacity)
            .max()
            .unwrap_or(0);
        Self {
            window_ends,
            prefill_spans,
            catalog,
            terminal_window,
            has_terminal_catalog,
            uniform,
            max_catalog_cap,
            max_terminal_cap,
            constant_stride,
            all_affine,
            all_catalog_measured,
            cover_catalog,
            cover_tail_tokens,
            dp_scratch: Vec::new(),
            const_tail_dp: None,
            rem_tail_entries: Vec::new(),
            suffix_limit: 0,
            suffix_gen: 0,
            suffix_entries: Vec::new(),
            fwd_band_key: None,
            fwd_band: Vec::new(),
            cross_scratch: Vec::new(),
        }
    }

    fn for_request(
        request: &'a LiveRequest,
        catalog: &'a [PrefillCatalogCost],
        terminal_window: usize,
    ) -> Self {
        Self::new(
            &request.checkpoints.window_ends,
            &request.prefill_spans,
            catalog,
            terminal_window,
        )
    }

    fn solve_tail_ns(
        &mut self,
        start: usize,
        limit: usize,
        cur_deferred: bool,
        hint: TailCacheHint,
    ) -> u64 {
        let cover = self.cover_catalog.as_ref().unwrap();
        let def_idx = usize::from(self.has_terminal_catalog && cur_deferred);
        let unit = cover.unit();
        let rem = limit - start;
        if cover.all_fill_constant() && cover.terminal_window() == 0 {
            let tail_units = cover.tail_units();
            let dp = self.const_tail_dp.get_or_insert_with(|| {
                let mut table = Vec::new();
                let units = cover.solve_dp_into(0, self.cover_tail_tokens, 0.0, &mut table);
                #[cfg(test)]
                {
                    tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                    tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + units);
                }
                let _ = units;
                table
            });
            return dp[tail_units - rem.div_ceil(unit)][def_idx];
        }
        let use_residue_table =
            unit <= MAX_RESIDUE_TABLE_UNIT && cover.tail_units() >= MIN_RESIDUE_TABLE_TAIL_UNITS;
        if cover.all_constant() && use_residue_table {
            let r = rem % unit;
            if self.rem_tail_entries.is_empty() {
                self.rem_tail_entries = (0..unit).map(|_| SuffixTailEntry::default()).collect();
            }
            let entry = &mut self.rem_tail_entries[r];
            if entry.hits == 0 {
                entry.hits = 1;
                let units = cover.solve_dp_into(0, rem, 0.0, &mut self.dp_scratch);
                #[cfg(test)]
                {
                    tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                    tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + units);
                }
                let _ = units;
                return self.dp_scratch[0][def_idx];
            }
            if entry.hits == 1 {
                entry.hits = 2;
                let end_r = if r == 0 {
                    self.cover_tail_tokens
                } else {
                    self.cover_tail_tokens - unit + r
                };
                entry.tail_start = end_r;
                let units = cover.solve_dp_into(0, end_r, 0.0, &mut entry.dp);
                #[cfg(test)]
                {
                    tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                    tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + units);
                }
                let _ = units;
            }
            let end_r = entry.tail_start;
            return entry.dp[(end_r - rem) / unit][def_idx];
        }
        match hint {
            TailCacheHint::ForwardBand if cover.supports_forward_band() => {
                let fwd_deferred = self.has_terminal_catalog && cur_deferred;
                if let Some(needed_u) = cover.forward_band_needed_u(start, limit) {
                    let key = (start, fwd_deferred);
                    if self.fwd_band_key != Some(key) {
                        self.fwd_band_key = Some(key);
                        self.fwd_band.clear();
                        #[cfg(test)]
                        tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                    }
                    let added = cover.extend_forward_dp(
                        start,
                        fwd_deferred,
                        needed_u,
                        &mut self.fwd_band,
                    );
                    #[cfg(test)]
                    tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + added);
                    let _ = added;
                }
                let (best, window_units) = cover.query_forward_band(
                    start,
                    limit,
                    fwd_deferred,
                    &self.fwd_band,
                    &mut self.cross_scratch,
                    &mut self.dp_scratch,
                );
                #[cfg(test)]
                tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + window_units);
                let _ = window_units;
                best
            }
            TailCacheHint::SuffixLimit if use_residue_table => {
                let r = rem % unit;
                if self.suffix_entries.is_empty() {
                    self.suffix_entries = (0..unit).map(|_| SuffixTailEntry::default()).collect();
                }
                if self.suffix_limit != limit || self.suffix_gen == 0 {
                    self.suffix_limit = limit;
                    self.suffix_gen = self.suffix_gen.wrapping_add(1);
                    if self.suffix_gen == 0 {
                        for entry in &mut self.suffix_entries {
                            entry.generation = 0;
                        }
                        self.suffix_gen = 1;
                    }
                }
                let entry = &mut self.suffix_entries[r];
                if entry.generation != self.suffix_gen {
                    entry.generation = self.suffix_gen;
                    entry.hits = 1;
                    let units = cover.solve_dp_into(start, limit, 0.0, &mut self.dp_scratch);
                    #[cfg(test)]
                    {
                        tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                        tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + units);
                    }
                    let _ = units;
                    return self.dp_scratch[0][def_idx];
                }
                if entry.hits == 1 {
                    entry.hits = 2;
                    let max_len = limit.min(self.cover_tail_tokens);
                    let max_k = max_len.saturating_sub(r) / unit;
                    let tail_start = limit - (max_k * unit + r);
                    entry.tail_start = tail_start;
                    let units = cover.solve_dp_into(tail_start, limit, 0.0, &mut entry.dp);
                    #[cfg(test)]
                    {
                        tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                        tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + units);
                    }
                    let _ = units;
                }
                entry.dp[(start - entry.tail_start) / unit][def_idx]
            }
            _ => {
                let units = cover.solve_dp_into(start, limit, 0.0, &mut self.dp_scratch);
                #[cfg(test)]
                {
                    tests::COVER_DP_SOLVES.set(tests::COVER_DP_SOLVES.get() + 1);
                    tests::COVER_DP_UNITS.set(tests::COVER_DP_UNITS.get() + units);
                }
                let _ = units;
                self.dp_scratch[0][def_idx]
            }
        }
    }

    fn interval_prefill_ns(&mut self, start: usize, end: usize) -> Option<u64> {
        self.interval_prefill_ns_with_hint(start, end, TailCacheHint::Auto)
    }

    fn interval_prefill_ns_with_hint(
        &mut self,
        mut start: usize,
        end: usize,
        hint: TailCacheHint,
    ) -> Option<u64> {
        let mut total = 0u64;
        let mut cur_deferred = false;
        while start < end {
            let limit = self
                .window_ends
                .iter()
                .copied()
                .filter(|&limit| start < limit)
                .min()
                .unwrap_or(end)
                .min(end);
            let step_remaining = limit.saturating_sub(start);
            let pricing_capacity = self
                .catalog
                .iter()
                .map(|entry| entry.capacity)
                .find(|&capacity| capacity >= step_remaining)
                .or_else(|| self.catalog.last().map(|entry| entry.capacity));
            let cover_ready = self.cover_catalog.is_some()
                && (self.all_catalog_measured
                    || pricing_capacity.is_some_and(|cap| {
                        self.catalog
                            .iter()
                            .filter(|entry| entry.capacity <= cap)
                            .all(|entry| {
                                entry.non_terminal.is_some()
                                    && (!entry.has_terminal || entry.terminal.is_some())
                            })
                    }));
            if cover_ready && step_remaining <= self.cover_tail_tokens {
                let tail_hint = if limit == end { hint } else { TailCacheHint::Auto };
                let cover_ns = self.solve_tail_ns(start, limit, cur_deferred, tail_hint);
                if cover_ns == u64::MAX {
                    return None;
                }
                total = total.checked_add(cover_ns)?;
                start = limit;
                cur_deferred = false;
                continue;
            }
            let cap_reaches_limit = |cap: usize| {
                let mut through = start.saturating_add(cap).min(limit);
                if let Some(span) = self
                    .prefill_spans
                    .iter()
                    .find(|span| span.start < through && through < span.end)
                {
                    through = span.start;
                }
                through >= limit && step_remaining <= cap
            };
            let terminal_only = self.has_terminal_catalog
                && if cur_deferred {
                    self.max_terminal_cap > 0 && cap_reaches_limit(self.max_terminal_cap)
                } else {
                    self.max_catalog_cap > 0
                        && cap_reaches_limit(self.max_catalog_cap)
                        && self
                            .catalog
                            .iter()
                            .find(|entry| entry.capacity >= step_remaining)
                            .is_some_and(|entry| entry.has_terminal)
                };
            if !terminal_only
                && (self.constant_stride.is_some() || self.all_affine)
                && !self
                    .prefill_spans
                    .iter()
                    .any(|span| span.start <= start && start < span.end)
            {
                let mut bound = self
                    .prefill_spans
                    .iter()
                    .map(|span| span.start)
                    .filter(|&span_start| start < span_start)
                    .fold(limit, usize::min);
                if cover_ready {
                    bound = bound.min(
                        limit.saturating_sub(
                            self.cover_tail_tokens.saturating_sub(self.max_catalog_cap),
                        ),
                    );
                }
                if self.has_terminal_catalog {
                    bound = bound.min(limit.saturating_sub(self.max_terminal_cap));
                }
                if !self.uniform {
                    // Stop before the window's terminal chunk and any penultimate chunk inside the
                    // SWA tail protection window so those chunks price with `terminal_ns`.
                    bound = bound.min(limit.saturating_sub(self.terminal_window + 1));
                }
                if let Some((capacity, nanos, stride_in_terminal)) = self.constant_stride {
                    if !self.has_terminal_catalog || !cur_deferred || stride_in_terminal {
                        let chunks = bound.saturating_sub(start) / capacity;
                        if chunks > 0 {
                            #[cfg(test)]
                            tests::STRIDE_RUNS.set(tests::STRIDE_RUNS.get() + 1);
                            total = total.checked_add(nanos.checked_mul(chunks as u64)?)?;
                            start += chunks * capacity;
                            if self.has_terminal_catalog && stride_in_terminal {
                                cur_deferred = true;
                            }
                            continue;
                        }
                    }
                } else if self.all_affine && start < bound {
                    let mut best: Option<(usize, u64, cost::FullChunkAffine, bool)> = None;
                    for entry in self.catalog {
                        if self.has_terminal_catalog && cur_deferred && !entry.has_terminal {
                            continue;
                        }
                        let pred = entry.non_terminal.unwrap();
                        let aff = pred.full_chunk_affine();
                        let nanos = pred.predict(entry.capacity, start as u64);
                        if cheaper(entry.capacity, nanos, best.map(|(w, n, _, _)| (w, n))) {
                            best = Some((entry.capacity, nanos, aff, entry.has_terminal));
                        }
                    }
                    if let Some((win_cap, _, win_aff, win_in_terminal)) = best {
                        let next_deferred =
                            self.has_terminal_catalog && (cur_deferred || win_in_terminal);
                        // Guard multi-chunk striding whenever this chunk transitions
                        // `cur_deferred` (matching `PrefillCoverCatalog::bulk_cover_with_tail_ns`):
                        // fall through to execute one chunk and update `cur_deferred` before
                        // computing crossover bounds under the post-transition eligible set.
                        if next_deferred == cur_deferred {
                            let win_inv_cap = 1.0 / win_cap as f64;
                            let win_intercept = win_aff.intercept_ns * win_inv_cap;
                            let win_slope = win_aff.slope_per_pos_ns * win_inv_cap;
                            let mut limit_pos = bound;
                            for entry in self.catalog {
                                if entry.capacity == win_cap
                                    || (self.has_terminal_catalog
                                        && cur_deferred
                                        && !entry.has_terminal)
                                {
                                    continue;
                                }
                                let other = entry.non_terminal.unwrap().full_chunk_affine();
                                let other_inv_cap = 1.0 / entry.capacity as f64;
                                let other_slope = other.slope_per_pos_ns * other_inv_cap;
                                if other_slope < win_slope {
                                    let diff_intercept =
                                        other.intercept_ns * other_inv_cap - win_intercept;
                                    let diff_slope = win_slope - other_slope;
                                    if diff_intercept <= 0.0 {
                                        limit_pos = start;
                                        break;
                                    }
                                    let cross = (diff_intercept / diff_slope).floor();
                                    if cross < limit_pos as f64 {
                                        limit_pos = cross.max(start as f64) as usize;
                                    }
                                }
                            }
                            let chunks = limit_pos.saturating_sub(start) / win_cap;
                            if chunks > 0 {
                                #[cfg(test)]
                                tests::STRIDE_RUNS.set(tests::STRIDE_RUNS.get() + 1);
                                let step_ns = if let Some(nanos) = win_aff.exact_constant_ns {
                                    nanos.checked_mul(chunks as u64)?
                                } else {
                                    let m = chunks as f64;
                                    let sum = m * win_aff.intercept_ns
                                        + win_aff.slope_per_pos_ns
                                            * (m * start as f64
                                                + win_cap as f64 * (m * (m - 1.0) * 0.5));
                                    if !sum.is_finite() || sum >= u64::MAX as f64 {
                                        return None;
                                    }
                                    sum.floor().max(m) as u64
                                };
                                total = total.checked_add(step_ns)?;
                                start += chunks * win_cap;
                                continue;
                            }
                        }
                    }
                }
            }
            let eligible_pricing_capacity = if self.has_terminal_catalog && cur_deferred {
                self.catalog
                    .iter()
                    .filter(|entry| entry.has_terminal)
                    .map(|entry| entry.capacity)
                    .find(|&capacity| capacity >= step_remaining)
                    .or((self.max_terminal_cap > 0).then_some(self.max_terminal_cap))
            } else {
                pricing_capacity
            };
            let mut best: Option<(usize, u64, bool)> = None;
            let mut max_work = 0usize;
            for entry in self.catalog {
                if self.has_terminal_catalog && cur_deferred && !entry.has_terminal {
                    continue;
                }
                let mut through = start.saturating_add(entry.capacity).min(limit);
                if let Some(span) = self
                    .prefill_spans
                    .iter()
                    .find(|span| span.start < through && through < span.end)
                {
                    through = span.start;
                }
                let work = through.saturating_sub(start);
                if work == 0 {
                    continue;
                }
                let is_terminal = entry.has_terminal
                    && (through >= limit
                        || (self.terminal_window > 0
                            && limit.saturating_sub(through) <= self.terminal_window));
                if terminal_only && !is_terminal {
                    continue;
                }
                let adds_work = work > max_work;
                max_work = max_work.max(work);
                let predictor = if is_terminal {
                    entry.terminal
                } else {
                    entry.non_terminal
                };
                // Only an unmeasured pricing capacity that adds work makes the price
                // unknown: the pricing capacity covers at least as much work, so the
                // skip loses no capacity that could cover more.
                let Some(predictor) = predictor else {
                    if !adds_work || Some(entry.capacity) != eligible_pricing_capacity {
                        continue;
                    }
                    return None;
                };
                let nanos = predictor.predict(work, start as u64);
                let next_deferred = if !self.has_terminal_catalog || is_terminal {
                    false
                } else if entry.has_terminal {
                    true
                } else {
                    cur_deferred
                };
                if cheaper(work, nanos, best.map(|(w, n, _)| (w, n))) {
                    best = Some((work, nanos, next_deferred));
                }
            }
            let (work, nanos, next_deferred) = best?;
            start += work;
            if start >= limit {
                cur_deferred = false;
            } else {
                cur_deferred = next_deferred;
            }
            total = total.checked_add(nanos)?;
        }
        Some(total)
    }

    fn split_overhead_ns(
        &mut self,
        left: usize,
        whole: u64,
        endpoint: usize,
        right: usize,
    ) -> Option<u64> {
        let before =
            self.interval_prefill_ns_with_hint(left, endpoint, TailCacheHint::ForwardBand)?;
        let after =
            self.interval_prefill_ns_with_hint(endpoint, right, TailCacheHint::SuffixLimit)?;
        Some(before.saturating_add(after).saturating_sub(whole))
    }

    fn anchor_split_ns(&mut self, start: usize, end: usize, anchor: usize) -> Option<(u64, u64)> {
        let whole = self.interval_prefill_ns(start, end)?;
        let before = self.interval_prefill_ns(start, anchor)?;
        let after = self.interval_prefill_ns(anchor, end)?;
        Some((whole, before.saturating_add(after).saturating_sub(whole)))
    }
}

impl LiveRequest {
    pub(super) fn checkpoint_anchor(&self) -> usize {
        self.message_boundaries
            .iter()
            .rev()
            .copied()
            .find(|&end| self.checkpoint_endpoint_eligible(end))
            .unwrap_or(self.prompt_tokens)
    }

    fn checkpoint_endpoint_eligible(&self, end: usize) -> bool {
        !self
            .prefill_spans
            .iter()
            .any(|span| span.start < end && end < span.end)
            && (end == self.prompt_tokens
                || self.checkpoints.window_ends.binary_search(&end).is_err())
    }
}

impl RequestScheduler {
    pub(super) fn checkpoint_planning_scope(&self) -> PlanningScope<'_> {
        *self.checkpoint_selections.borrow_mut() = Some(HashMap::new());
        PlanningScope(&self.checkpoint_selections)
    }
    pub(super) fn revoke_unused_anchor_guards(&mut self) -> bool {
        let handle = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| request.anchor_guard.is_some())
            .min_by_key(|request| {
                (
                    request.checkpoints.demand_epoch,
                    request.handle.slot,
                    request.handle.generation,
                )
            })
            .map(|request| request.handle);
        let Some(handle) = handle else {
            return false;
        };
        let guard = self
            .request_mut(handle)
            .unwrap()
            .anchor_guard
            .take()
            .unwrap();
        self.release_snapshot(guard);
        true
    }

    /// Each prefill capacity a request can use, with its measured non-terminal and terminal
    /// costs when known and nonzero. Selection reads the costs once instead of once per chunk of
    /// every interval.
    fn prefill_catalog_costs_for(&self, prompt_logprobs: bool) -> Vec<PrefillCatalogCost> {
        let catalog = if prompt_logprobs {
            &self.scored_prefill_catalog
        } else {
            &self.prefill_catalog
        };
        let kind = if prompt_logprobs {
            GraphKind::ScoredPrefill
        } else {
            GraphKind::Prefill
        };
        let has_terminal_catalog = !prompt_logprobs && !self.terminal_prefill_catalog.is_empty();
        catalog
            .iter()
            .map(|&capacity| {
                // Prefill dispatch retains measured costs after expiry; aging alone
                // does not make its predicted work unknown.
                let prefill = self.costs.prefill_predictor(kind, capacity);
                if !has_terminal_catalog {
                    return PrefillCatalogCost {
                        capacity,
                        has_terminal: false,
                        non_terminal: prefill,
                        terminal: prefill,
                    };
                }
                let has_terminal = self.terminal_prefill_catalog.binary_search(&capacity).is_ok();
                let terminal = if has_terminal {
                    self.costs
                        .prefill_predictor(GraphKind::TerminalPrefill, capacity)
                        .or(prefill)
                } else {
                    prefill
                };
                let non_terminal = prefill.or(terminal);
                PrefillCatalogCost {
                    capacity,
                    has_terminal,
                    non_terminal,
                    terminal,
                }
            })
            .collect()
    }

    fn prefill_catalog_costs(&self, request: &LiveRequest) -> Vec<PrefillCatalogCost> {
        self.prefill_catalog_costs_for(request.prompt_logprobs)
    }

    #[cfg(test)]
    fn interval_prefill_ns(
        request: &LiveRequest,
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
    ) -> Option<u64> {
        Self::interval_prefill_ns_for(
            &request.checkpoints.window_ends,
            &request.prefill_spans,
            catalog,
            terminal_window,
            start,
            end,
        )
    }

    fn interval_prefill_ns_for(
        window_ends: &[usize],
        prefill_spans: &[std::ops::Range<usize>],
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
    ) -> Option<u64> {
        IntervalPrefillPricer::new(window_ends, prefill_spans, catalog, terminal_window)
            .interval_prefill_ns(start, end)
    }

    /// Read-only estimate of GPU prefill nanoseconds saved by starting prefill at
    /// `candidate_start` instead of `resident_start` for a prompt of `prompt_tokens`
    /// with optional atomic `prefill_spans` and `conditioned_inputs`.
    ///
    /// Prices the difference between the viable remaining prefill plans
    /// `[resident_start, prompt_tokens)` and `[candidate_start, prompt_tokens)` using
    /// the scheduler's prepared graph catalog and retained `PrefillPredictor` models,
    /// including terminal/scored variants, sliding-window terminal tails, atomic spans,
    /// conditioned window boundaries, and partial fills, without creating a `LiveRequest`.
    ///
    /// Returns `None` when required prefill capacities are still unmeasured (cold) or
    /// when `candidate_start <= resident_start` or bounds are invalid, so callers can
    /// apply a cold fallback estimate. Returns `Some(0)` when both start positions
    /// price identically (for example, both fit in the same partial tail chunk).
    #[cfg(any(feature = "server", test))]
    pub(crate) fn estimate_prefill_delta_ns(
        &self,
        prompt_tokens: usize,
        resident_start: usize,
        candidate_start: usize,
        prompt_logprobs: bool,
        prefill_spans: &[std::ops::Range<usize>],
        conditioned_inputs: &[ConditionedInput],
    ) -> Option<u64> {
        if candidate_start <= resident_start || candidate_start > prompt_tokens {
            return None;
        }
        let catalog = self.prefill_catalog_costs_for(prompt_logprobs);
        let terminal_window = if prompt_logprobs {
            0
        } else {
            self.terminal_prefill_window()
        };
        let (from_resident, from_candidate) = if conditioned_inputs.is_empty() {
            let mut pricer =
                IntervalPrefillPricer::new(&[], prefill_spans, &catalog, terminal_window);
            let from_resident = pricer.interval_prefill_ns(resident_start, prompt_tokens)?;
            let from_candidate = if candidate_start == prompt_tokens {
                0
            } else {
                pricer.interval_prefill_ns(candidate_start, prompt_tokens)?
            };
            (from_resident, from_candidate)
        } else {
            let resident_windows =
                self.conditioned_window_ends(prompt_tokens, resident_start, conditioned_inputs);
            let from_resident = Self::interval_prefill_ns_for(
                &resident_windows,
                prefill_spans,
                &catalog,
                terminal_window,
                resident_start,
                prompt_tokens,
            )?;
            let from_candidate = if candidate_start == prompt_tokens {
                0
            } else {
                let candidate_windows = self.conditioned_window_ends(
                    prompt_tokens,
                    candidate_start,
                    conditioned_inputs,
                );
                Self::interval_prefill_ns_for(
                    &candidate_windows,
                    prefill_spans,
                    &catalog,
                    terminal_window,
                    candidate_start,
                    prompt_tokens,
                )?
            };
            (from_resident, from_candidate)
        };
        Some(from_resident.saturating_sub(from_candidate))
    }

    fn span_prefill_ns_from_catalog(
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: u64,
        end: u64,
    ) -> u64 {
        let span = end.saturating_sub(start) as usize;
        if span == 0 {
            return 0;
        }
        let measured = Self::interval_prefill_ns_for(
            &[],
            &[],
            catalog,
            terminal_window,
            start as usize,
            end as usize,
        )
        .unwrap_or(0);
        if measured > 0 {
            let min_cap = catalog.first().map_or(0, |entry| entry.capacity);
            if min_cap > 0 && span < min_cap {
                ((u128::from(measured).saturating_mul(span as u128)) / min_cap as u128).max(1)
                    as u64
            } else {
                measured
            }
        } else {
            end.saturating_sub(start)
                .saturating_mul(crate::cache::FALLBACK_NS_PER_TOKEN)
        }
    }

    /// Estimated prefill cost (ns) for the token span `[start, end)`, falling back
    /// to 8,000 tokens/s (125,000 ns/token) before prefill graphs are measured.
    pub(crate) fn checkpoint_span_prefill_ns(&self, start: u64, end: u64) -> u64 {
        if end <= start {
            return 0;
        }
        let catalog = self.prefill_catalog_costs_for(false);
        let terminal_window = self.terminal_prefill_window();
        Self::span_prefill_ns_from_catalog(&catalog, terminal_window, start, end)
    }

    pub(crate) fn checkpoint_cost(
        &self,
        snapshot: SnapshotId,
        start: u64,
        end: u64,
        host_restore_ns: Option<u64>,
    ) -> crate::cache::CheckpointCost {
        let snapshot_backing_pages = self
            .snapshot_pages
            .get(snapshot.0 as usize)
            .map_or(0, |range| range.len());
        crate::cache::CheckpointCost {
            prefill_ns: self.checkpoint_span_prefill_ns(start, end),
            snapshot_backing_pages,
            host_restore_ns,
        }
    }

    fn checkpoint_selection(&self, request: &LiveRequest) -> (CheckpointAccounting, bool, bool) {
        self.checkpoint_selection_cached(request, true)
    }

    fn checkpoint_selection_cached(
        &self,
        request: &LiveRequest,
        quote_storage: bool,
    ) -> (CheckpointAccounting, bool, bool) {
        if let Some(value) = self
            .checkpoint_selections
            .borrow()
            .as_ref()
            .and_then(|cache| cache.get(&(request.handle, quote_storage)))
        {
            return value.clone();
        }
        let selection = self.checkpoint_selection_uncached(request, quote_storage);
        if let Some(cache) = self.checkpoint_selections.borrow_mut().as_mut() {
            cache.insert((request.handle, quote_storage), selection.clone());
        }
        selection
    }

    fn anchor_split_ns(
        request: &LiveRequest,
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
        anchor: usize,
    ) -> Option<(u64, u64)> {
        IntervalPrefillPricer::for_request(request, catalog, terminal_window)
            .anchor_split_ns(start, end, anchor)
    }

    fn budget_interior_anchor(&self, request: &LiveRequest) -> bool {
        self.policy.checkpoint_extra_work_fraction == 0.0 || !request.preserve_message_anchor
    }

    pub(super) fn request_anchor_endpoint(&self, request: &LiveRequest) -> Option<usize> {
        if self.limits.snapshots == 0 {
            return None;
        }
        let raw_anchor = request.checkpoint_anchor();
        if raw_anchor >= request.prompt_tokens
            || request.prefix_tokens == raw_anchor as u64
            || (!self.budget_interior_anchor(request) && !request.defer_uneconomical_anchor)
        {
            return Some(raw_anchor);
        }
        if let Some((latched_raw, latched_prompt, chosen)) = request.checkpoints.budgeted_anchor
            && latched_raw == raw_anchor
            && latched_prompt == request.prompt_tokens
        {
            return Some(chosen);
        }
        if !self.budget_interior_anchor(request) {
            return Some(raw_anchor);
        }
        let baseline_start = request
            .checkpoints
            .baseline_interval
            .filter(|&(_, end)| end == request.prompt_tokens)
            .map_or(request.admission_reused_tokens as usize, |(start, _)| start);
        let price_start = if baseline_start < raw_anchor {
            baseline_start
        } else if baseline_start == request.prompt_tokens {
            let gpu_reused = request
                .admission_reused_tokens
                .saturating_sub(request.inbound_reused_tokens) as usize;
            if gpu_reused < raw_anchor {
                gpu_reused
            } else if request.inbound_reused_tokens == 0 {
                if request
                    .history
                    .key_at(raw_anchor as u64)
                    .and_then(|key| self.cache.ready_by_prefix(&key))
                    .is_some()
                {
                    return Some(raw_anchor);
                }
                if request
                    .prefix
                    .and_then(|id| self.cache.checkpoint(id).ok())
                    .is_some_and(|cp| cp.retention_rank().role == RetentionRole::Anchor)
                {
                    return Some(request.prompt_tokens);
                }
                0
            } else {
                return Some(raw_anchor);
            }
        } else {
            return Some(raw_anchor);
        };
        let catalog = self.prefill_catalog_costs(request);
        let terminal_window = if request.prompt_logprobs {
            0
        } else {
            self.terminal_prefill_window()
        };
        let fraction = self.policy.checkpoint_extra_work_fraction;
        let keep_raw = match Self::anchor_split_ns(
            request,
            &catalog,
            terminal_window,
            price_start,
            request.prompt_tokens,
            raw_anchor,
        ) {
            Some((whole, split_ns)) => anchor_split_affordable(
                request.checkpoints.initial_prefill_ns.unwrap_or(whole),
                split_ns,
                request.checkpoints.extra_spent_ns,
                fraction,
            ),
            None => fraction > 0.0,
        };
        if keep_raw {
            Some(raw_anchor)
        } else {
            Some(request.prompt_tokens)
        }
    }

    pub(super) fn is_request_anchor_endpoint(&self, request: &LiveRequest, endpoint: u64) -> bool {
        self.request_anchor_endpoint(request)
            .is_some_and(|anchor| endpoint == anchor as u64)
    }

    fn checkpoint_selection_uncached(
        &self,
        request: &LiveRequest,
        quote_storage: bool,
    ) -> (CheckpointAccounting, bool, bool) {
        #[cfg(test)]
        tests::SELECTIONS.set(tests::SELECTIONS.get() + 1);
        let mut accounting = request.checkpoints.clone();
        let start = Self::prefill_cursor(request);
        let is_forced_prompt_endpoint = |cut: &Cut| {
            request.capture_prompt_endpoint
                && cut.role == RetentionRole::Endpoint
                && cut.endpoint == request.prompt_tokens
                && cut.split_ns == 0
                && cut.copy_ns == 0
        };
        let has_latched_non_anchor = accounting.initial_prefill_ns.is_some()
            && accounting
                .cuts
                .iter()
                .any(|cut| cut.role != RetentionRole::Anchor && !is_forced_prompt_endpoint(cut));
        if has_latched_non_anchor
            || accounting.cuts.iter().any(|cut| {
                cut.role == RetentionRole::Anchor
                    && cut.endpoint > start
                    && (request.anchor_guard.is_some()
                        || accounting.extra_spent_ns > 0
                        || cut.split_ns > 0)
            })
        {
            if accounting.initial_prefill_ns.is_none()
                && let Some((baseline_start, baseline_end)) = accounting.baseline_interval
            {
                let catalog = self.prefill_catalog_costs(request);
                let terminal_window = if request.prompt_logprobs {
                    0
                } else {
                    self.terminal_prefill_window()
                };
                let mut pricer =
                    IntervalPrefillPricer::for_request(request, &catalog, terminal_window);
                accounting.initial_prefill_ns =
                    pricer.interval_prefill_ns(baseline_start, baseline_end);
            }
            return (accounting, false, false);
        }
        accounting.cuts.clear();
        accounting.reserved_ns = 0;
        if self.limits.snapshots == 0 {
            return (accounting, false, false);
        }
        let raw_anchor = request.checkpoint_anchor();
        let (baseline_start, baseline_end) = *accounting.baseline_interval.get_or_insert((
            request.admission_reused_tokens as usize,
            request.prompt_tokens,
        ));
        let catalog = self.prefill_catalog_costs(request);
        let terminal_window = if request.prompt_logprobs {
            0
        } else {
            self.terminal_prefill_window()
        };
        let mut pricer = IntervalPrefillPricer::for_request(request, &catalog, terminal_window);
        if accounting.initial_prefill_ns.is_none() {
            accounting.initial_prefill_ns =
                pricer.interval_prefill_ns(baseline_start, baseline_end);
        }
        let fraction = self.policy.checkpoint_extra_work_fraction;
        // Under a nonzero fraction, requests with `preserve_message_anchor` (set
        // for non-prefix-invariant reasoning prompts or observed ephemeral
        // trailing messages) retain `raw_anchor` without charging its split so
        // stripped tags or rewritten tails do not break multi-turn reuse.
        // Otherwise an interior message boundary is kept only when its predicted
        // split overhead fits the request's extra-work allowance (reducing to
        // exact zero split cost when `fraction == 0.0`). Unknown prefill costs
        // retain best-effort interior anchors under nonzero fractions and fall
        // back to the zero-split prompt end under zero fraction.
        let (anchor, anchor_split_ns) = if raw_anchor < request.prompt_tokens {
            if !self.budget_interior_anchor(request) {
                if request.defer_uneconomical_anchor && raw_anchor > start {
                    let target = if let Some((latched_raw, latched_prompt, chosen)) =
                        accounting.budgeted_anchor
                        && latched_raw == raw_anchor
                        && latched_prompt == request.prompt_tokens
                    {
                        chosen
                    } else {
                        // For an observed ephemeral-tail continuation (`defer_uneconomical_anchor`),
                        // defer cutting when splitting now costs strictly more than the full newly
                        // added prefix's marginal prefill duration (`baseline_whole - after`).
                        let decision = if baseline_start > 0 {
                            let copy_ns = self
                                .costs
                                .measured_duration(GraphKind::Snapshot, 1)
                                .unwrap_or(0);
                            let baseline_whole = if baseline_end == request.prompt_tokens {
                                accounting.initial_prefill_ns.or_else(|| {
                                    pricer
                                        .interval_prefill_ns(baseline_start, request.prompt_tokens)
                                })
                            } else {
                                pricer.interval_prefill_ns(baseline_start, request.prompt_tokens)
                            };
                            match (
                                baseline_whole,
                                pricer.interval_prefill_ns(start, request.prompt_tokens),
                                pricer.interval_prefill_ns(start, raw_anchor),
                                pricer.interval_prefill_ns(raw_anchor, request.prompt_tokens),
                            ) {
                                (Some(baseline_whole), Some(whole), Some(before), Some(after)) => {
                                    let split_ns =
                                        before.saturating_add(after).saturating_sub(whole);
                                    let marginal_saved_ns = baseline_whole.saturating_sub(after);
                                    let defer = split_ns > 0
                                        && marginal_saved_ns < split_ns.saturating_add(copy_ns);
                                    Some(if defer {
                                        request.prompt_tokens
                                    } else {
                                        raw_anchor
                                    })
                                }
                                _ => None,
                            }
                        } else {
                            Some(raw_anchor)
                        };
                        if let Some(target) = decision {
                            accounting.budgeted_anchor =
                                Some((raw_anchor, request.prompt_tokens, target));
                            target
                        } else {
                            accounting.budgeted_anchor = None;
                            raw_anchor
                        }
                    };
                    (target, 0)
                } else if request.defer_uneconomical_anchor
                    && request.prefix_tokens != raw_anchor as u64
                    && let Some((latched_raw, latched_prompt, chosen)) =
                        accounting.budgeted_anchor
                    && latched_raw == raw_anchor
                    && latched_prompt == request.prompt_tokens
                {
                    (chosen, 0)
                } else {
                    accounting.budgeted_anchor = None;
                    (raw_anchor, 0)
                }
            } else if raw_anchor > start {
                let (chosen, split_ns) = match pricer.anchor_split_ns(
                    start,
                    request.prompt_tokens,
                    raw_anchor,
                ) {
                    Some((whole, split_ns)) => {
                        let budget_base = accounting.initial_prefill_ns.unwrap_or(whole);
                        if anchor_split_affordable(
                            budget_base,
                            split_ns,
                            accounting.extra_spent_ns,
                            fraction,
                        ) {
                            (raw_anchor, split_ns)
                        } else {
                            (request.prompt_tokens, 0)
                        }
                    }
                    None if fraction > 0.0 => (raw_anchor, 0),
                    None => (request.prompt_tokens, 0),
                };
                accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, chosen));
                (chosen, split_ns)
            } else if request.prefix_tokens != raw_anchor as u64
                && let Some((latched_raw, latched_prompt, chosen)) = accounting.budgeted_anchor
                && latched_raw == raw_anchor
                && latched_prompt == request.prompt_tokens
            {
                (chosen, 0)
            } else {
                accounting.budgeted_anchor =
                    Some((raw_anchor, request.prompt_tokens, raw_anchor));
                (raw_anchor, 0)
            }
        } else {
            accounting.budgeted_anchor = None;
            (raw_anchor, 0)
        };
        if anchor > start {
            accounting.reserved_ns = accounting.reserved_ns.saturating_add(anchor_split_ns);
            accounting.cuts.push(Cut {
                endpoint: anchor,
                role: RetentionRole::Anchor,
                split_ns: anchor_split_ns,
                copy_ns: 0,
                fallback_split_work: 0,
            });
        }
        if request.capture_prompt_endpoint
            && start < request.prompt_tokens
            && anchor != request.prompt_tokens
        {
            accounting.cuts.push(Cut {
                endpoint: request.prompt_tokens,
                role: RetentionRole::Endpoint,
                split_ns: 0,
                copy_ns: 0,
                fallback_split_work: 0,
            });
        }
        if fraction == 0.0 {
            return (accounting, false, false);
        }
        let measured_copy_ns = self.costs.measured_duration(GraphKind::Snapshot, 1);
        let copy_ns = measured_copy_ns.unwrap_or(0);
        let fallback_available_work =
            unmeasured_interval_work(&catalog, baseline_start, baseline_end)
                .map(|work| allowance(work, fraction));
        let needs_fallback_ns = measured_copy_ns.is_some_and(|cost| cost > 0)
            || accounting.extra_spent_ns > 0
            || accounting.reserved_ns > 0;
        let fallback_available_ns = (accounting.initial_prefill_ns.is_none() && needs_fallback_ns)
            .then(|| measured_interval_lower_bound_ns(&catalog, baseline_start, baseline_end))
            .flatten()
            .map(|prefill| allowance(prefill, fraction));
        if accounting.initial_prefill_ns.is_none() && fallback_available_work.is_none() {
            return (accounting, true, false);
        }
        let mut unknown = false;
        let mut budget = false;
        let available = accounting
            .initial_prefill_ns
            .map(|prefill| allowance(prefill, fraction));
        let mut fallback_used_work = accounting.fallback_spent_work;
        let mut candidates: Vec<_> = request
            .message_boundaries
            .iter()
            .rev()
            .copied()
            .filter(|&end| start < end && end < raw_anchor && request.checkpoint_endpoint_eligible(end))
            .map(|end| (end, RetentionRole::Message))
            .collect();
        if start < request.prompt_tokens
            && request.prompt_tokens != anchor
            && !request.capture_prompt_endpoint
            && self.budget_interior_anchor(request)
        {
            candidates.push((request.prompt_tokens, RetentionRole::Endpoint));
        }
        // The interval between accepted cuts is shared by every candidate inside it.
        let mut between: Option<((usize, usize), Option<u64>)> = None;
        for (endpoint, role) in candidates {
            let left = accounting
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .filter(|&cut| cut < endpoint)
                .max()
                .unwrap_or(start);
            let right = accounting
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .filter(|&cut| endpoint < cut)
                .min()
                .unwrap_or(request.prompt_tokens);
            let measured_split = if available.is_some() {
                if endpoint == right {
                    Some(0)
                } else {
                    let whole = match between {
                        Some((interval, nanos)) if interval == (left, right) => nanos,
                        _ => {
                            let nanos = pricer.interval_prefill_ns(left, right);
                            between = Some(((left, right), nanos));
                            nanos
                        }
                    };
                    whole.and_then(|whole| pricer.split_overhead_ns(left, whole, endpoint, right))
                }
            } else {
                None
            };
            let (split_ns, fallback_split_work) = if let Some(avail) = available {
                let Some(split_ns) = measured_split else {
                    unknown = true;
                    continue;
                };
                let charge = split_ns.saturating_add(copy_ns);
                let new_ns = accounting
                    .extra_spent_ns
                    .saturating_add(accounting.reserved_ns)
                    .saturating_add(charge);
                let fits = if accounting.fallback_spent_work > 0
                    && let Some(avail_work) = fallback_available_work
                {
                    fallback_budget_fits(accounting.fallback_spent_work, avail_work, new_ns, avail)
                } else {
                    new_ns <= avail
                };
                if !fits {
                    budget = true;
                    continue;
                }
                (split_ns, 0)
            } else {
                // When prefill durations are unmeasured, budget splits by minimum padded
                // capacity-token work plus fixed launch overhead against the same fraction, and
                // budget any measured snapshot-copy nanoseconds against a conservative measured
                // prefill lower bound without double-spending across units.
                let Some(avail_work) = fallback_available_work else {
                    unknown = true;
                    continue;
                };
                let split_work = if endpoint == right {
                    Some(0)
                } else {
                    match (
                        unmeasured_interval_work(&catalog, left, right),
                        unmeasured_interval_work(&catalog, left, endpoint),
                        unmeasured_interval_work(&catalog, endpoint, right),
                    ) {
                        (Some(whole), Some(before), Some(after)) => {
                            Some(before.saturating_add(after).saturating_sub(whole))
                        }
                        _ => None,
                    }
                };
                let Some(split_work) = split_work else {
                    unknown = true;
                    continue;
                };
                let new_work = fallback_used_work.saturating_add(split_work);
                let new_ns = accounting
                    .extra_spent_ns
                    .saturating_add(accounting.reserved_ns)
                    .saturating_add(copy_ns);
                if new_ns > 0 {
                    let Some(avail_ns) = fallback_available_ns else {
                        unknown = true;
                        continue;
                    };
                    if !fallback_budget_fits(new_work, avail_work, new_ns, avail_ns) {
                        budget = true;
                        continue;
                    }
                } else if new_work > avail_work {
                    budget = true;
                    continue;
                }
                (0, split_work)
            };
            let charge = split_ns.saturating_add(copy_ns);
            let rank = RetentionRank {
                use_epoch: accounting.demand_epoch,
                role,
                consumed_tokens: endpoint as u64,
            };
            let rows = 1 + accounting
                .cuts
                .iter()
                .filter(|cut| cut.endpoint > start)
                .count()
                - usize::from(request.anchor_guard.is_some() && start < anchor);
            let protected_budget = (role == RetentionRole::Endpoint).then(|| {
                Self::span_prefill_ns_from_catalog(
                    &catalog,
                    terminal_window,
                    left as u64,
                    endpoint as u64,
                )
            });
            if quote_storage
                && self
                    .quote_snapshots_preserving_with_budget(
                        1,
                        rows,
                        0,
                        rank,
                        protected_budget,
                    )
                    .is_none()
            {
                continue;
            }
            fallback_used_work = fallback_used_work.saturating_add(fallback_split_work);
            accounting.reserved_ns = accounting.reserved_ns.saturating_add(charge);
            accounting.cuts.push(Cut {
                endpoint,
                role,
                split_ns,
                copy_ns,
                fallback_split_work,
            });
        }
        accounting.cuts.sort_unstable_by_key(|cut| cut.endpoint);
        (accounting, unknown, budget)
    }

    fn next_checkpoint_cut(
        &self,
        request: &LiveRequest,
        accounting: &CheckpointAccounting,
    ) -> Option<usize> {
        let start = Self::prefill_cursor(request);
        let rows = self.policy.prefill_merge_min_rows;
        let min_end = if rows > 0 && start as u64 == request.prefix_tokens {
            start.saturating_add(rows)
        } else {
            0
        };
        let kept = if self.policy.prefill_tail_merge && !request.preserve_message_anchor {
            None
        } else {
            request.message_boundaries.last().copied()
        };
        accounting
            .cuts
            .iter()
            .map(|cut| cut.endpoint)
            .find(|&end| {
                end > start && (end >= min_end || Some(end) == kept || end == request.prompt_tokens)
            })
    }

    pub(super) fn estimated_checkpoint_cut(&self, request: &LiveRequest) -> Option<usize> {
        let (accounting, _, _) = self.checkpoint_selection_cached(request, false);
        self.next_checkpoint_cut(request, &accounting)
    }

    pub(super) fn checkpoint_cut(&self, request: &LiveRequest) -> Option<usize> {
        let (accounting, _, _) = self.checkpoint_selection(request);
        self.next_checkpoint_cut(request, &accounting)
    }

    pub(super) fn plan_checkpoints(&self, step: &ScheduledStep) -> Vec<CapturePlan> {
        let mut plans = Vec::new();
        let non_terminal = self.is_non_terminal_prefill_step(
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.packed_token_capacity,
        );
        let multi_prefill = step
            .lanes
            .iter()
            .enumerate()
            .filter(|(row, _)| step.lane_kind(*row).is_prefill())
            .count()
            > 1;
        let mut pool: Option<cache_memory::SnapshotQuotePool<'_>> = None;
        for (row, lane) in step.lanes.iter().enumerate() {
            let request = self.request(lane.request).unwrap();
            let kind = step.lane_kind(row);
            if !kind.is_prefill() {
                continue;
            }
            let (accounting, unknown, budget) = self.checkpoint_selection(request);
            let anchor = accounting
                .cuts
                .iter()
                .find(|cut| cut.role == RetentionRole::Anchor)
                .map_or_else(|| request.checkpoint_anchor(), |cut| cut.endpoint);
            let end = lane.start_position as usize + lane.tokens;
            let deferred_after =
                (request.deferred_prefill || non_terminal) && kind != GraphKind::TerminalPrefill;
            let cut = accounting
                .cuts
                .iter()
                .find(|cut| cut.endpoint == end && !deferred_after)
                .copied();
            let reserve_guard = cut.is_some_and(|cut| cut.endpoint < anchor)
                && request.anchor_guard.is_none()
                && anchor > request.consumed_tokens as usize;
            let rank = RetentionRank {
                use_epoch: accounting.demand_epoch,
                role: cut.map_or(RetentionRole::Endpoint, |cut| cut.role),
                consumed_tokens: end as u64,
            };
            let rows = usize::from(cut.is_some()) + usize::from(reserve_guard);
            let planned_rows = accounting
                .cuts
                .len()
                .saturating_sub(usize::from(request.anchor_guard.is_some()))
                .max(rows);
            let protected_budget = cut
                .filter(|cut| cut.role == RetentionRole::Endpoint)
                .map(|cut| self.checkpoint_span_prefill_ns(request.prefix_tokens, cut.endpoint as u64));
            let wait_snapshots = pool.as_ref().map_or(1, |pool| {
                self.free_snapshots
                    .len()
                    .saturating_sub(pool.free_snapshot_count())
                    + 1
            });
            let needs_quote = !(cut.is_some_and(|cut| cut.role == RetentionRole::Anchor)
                && request.anchor_guard.is_some())
                && rows > 0;
            let quote = if needs_quote {
                if multi_prefill {
                    let pool = pool.get_or_insert_with(|| self.snapshot_quote_pool());
                    pool.quote_snapshots_preserving_with_budget(
                        rows,
                        planned_rows,
                        0,
                        rank,
                        protected_budget,
                    )
                } else {
                    self.quote_snapshots_preserving_with_budget(
                        rows,
                        planned_rows,
                        0,
                        rank,
                        protected_budget,
                    )
                }
            } else {
                None
            };
            if needs_quote
                && let Some(pool) = pool.as_mut()
            {
                // Mirror the exact reservation `commit_checkpoint_plans` performs for this
                // lane so subsequent lanes in a packed prefill step quote disjoint snapshots.
                let committed_quote = if cut.is_some_and(|cut| cut.role == RetentionRole::Anchor) {
                    if rows == 1 && planned_rows == 1 {
                        quote.clone()
                    } else {
                        pool.quote_snapshots(1, 0, rank)
                    }
                } else if quote.is_some() {
                    quote.clone()
                } else if reserve_guard && request.anchor_guard.is_none() {
                    let guard_rank = RetentionRank {
                        use_epoch: accounting.demand_epoch,
                        role: RetentionRole::Anchor,
                        consumed_tokens: anchor as u64,
                    };
                    pool.quote_snapshots(1, 0, guard_rank)
                } else {
                    None
                };
                if let Some(committed) = committed_quote {
                    pool.apply_quote(&committed);
                }
            }
            plans.push(CapturePlan {
                handle: lane.request,
                accounting,
                anchor,
                cut,
                quote,
                reserve_guard,
                wait_snapshots,
                unknown,
                budget,
            });
        }
        plans
    }

    pub(super) fn checkpoint_anchor_waiting(&self, plans: &[CapturePlan]) -> bool {
        !self.submissions.is_empty()
            && plans.iter().any(|plan| {
                plan.cut
                    .is_some_and(|cut| cut.role == RetentionRole::Anchor)
                    && self
                        .request(plan.handle)
                        .is_ok_and(|request| request.anchor_guard.is_none())
                    && plan.quote.is_none()
                    && self.pending_resources(self.decode_growth_pages(), plan.wait_snapshots)
            })
    }

    pub(super) fn promote_request_anchor(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        let Some(anchor) = self.request_anchor_endpoint(request) else {
            return Ok(());
        };
        let raw_anchor = request.checkpoint_anchor();
        if anchor != raw_anchor && request.consumed_tokens < raw_anchor as u64 {
            return Ok(());
        }
        let prompt_tokens = request.prompt_tokens;
        let preserve_boundary = request.preserve_message_anchor && anchor < prompt_tokens;
        let latch = (self.budget_interior_anchor(request)
            && raw_anchor < prompt_tokens
            && request.prefix_tokens != raw_anchor as u64
            && request.consumed_tokens >= prompt_tokens as u64)
            .then_some((raw_anchor, prompt_tokens, anchor));
        let epoch = request.checkpoints.demand_epoch;
        let key = request.history.key_at(anchor as u64);
        if let Some(target) = latch
            && request.checkpoints.budgeted_anchor != Some(target)
        {
            self.request_mut(handle)?.checkpoints.budgeted_anchor = Some(target);
        }
        if let Some(id) = key.and_then(|key| self.cache.ready_by_prefix(&key)) {
            let promoted = self.cache.checkpoint(id)?.retention_rank().role < RetentionRole::Anchor;
            self.cache.promote(id, RetentionRole::Anchor, epoch)?;
            if preserve_boundary {
                self.cache.preserve_boundary(id)?;
            }
            if promoted {
                self.reoffer_publication(id);
            }
        }
        Ok(())
    }

    pub(super) fn commit_checkpoint_plans(
        &mut self,
        plans: &[CapturePlan],
        fence: Fence,
    ) -> Result<()> {
        for plan in plans {
            let handle = plan.handle;
            let mut accounting = plan.accounting.clone();
            self.stats.checkpoint_skip_unknown_cost += u64::from(plan.unknown);
            self.stats.checkpoint_skip_work_budget += u64::from(plan.budget);
            let Some(cut) = plan.cut else {
                self.request_mut(handle)?.checkpoints = accounting;
                continue;
            };
            {
                accounting
                    .cuts
                    .retain(|candidate| candidate.endpoint != cut.endpoint);
                accounting.reserved_ns = accounting.reserved_ns.saturating_sub(cut.split_ns);
                accounting.extra_spent_ns = accounting.extra_spent_ns.saturating_add(cut.split_ns);
                accounting.fallback_spent_work = accounting
                    .fallback_spent_work
                    .saturating_add(cut.fallback_split_work);
                self.stats.checkpoint_extra_work_ns = self
                    .stats
                    .checkpoint_extra_work_ns
                    .saturating_add(cut.split_ns);
            }
            let mut destination = if cut.role == RetentionRole::Anchor {
                self.request_mut(handle)?.anchor_guard.take()
            } else {
                None
            };
            if destination.is_none() {
                let fresh_anchor = cut.role == RetentionRole::Anchor;
                let quote = if fresh_anchor {
                    let rank = RetentionRank {
                        use_epoch: accounting.demand_epoch,
                        role: cut.role,
                        consumed_tokens: cut.endpoint as u64,
                    };
                    self.quote_snapshots(1, 0, rank)
                } else {
                    plan.quote.clone()
                };
                if let Some(quote) = quote {
                    let rows = if fresh_anchor {
                        Some(self.apply_fresh_snapshot_quote(&quote)?)
                    } else {
                        self.apply_snapshot_quote(&quote)?
                    };
                    if let Some(mut rows) = rows {
                        if plan.reserve_guard {
                            let guard = rows.remove(0);
                            self.request_mut(handle)?.anchor_guard = Some(guard);
                        }
                        destination = rows.pop();
                    }
                }
            }
            if destination.is_none()
                && plan.reserve_guard
                && self.request(handle)?.anchor_guard.is_none()
            {
                let rank = RetentionRank {
                    use_epoch: accounting.demand_epoch,
                    role: RetentionRole::Anchor,
                    consumed_tokens: plan.anchor as u64,
                };
                if let Some(quote) = self.quote_snapshots(1, 0, rank) {
                    let rows = self.apply_fresh_snapshot_quote(&quote)?;
                    self.request_mut(handle)?.anchor_guard = rows.first().copied();
                }
            }
            if let Some(snapshot) = destination {
                let capture = ArmedCapture {
                    snapshot,
                    endpoint: cut.endpoint as u64,
                    role: cut.role,
                    copy_ns: cut.copy_ns,
                    fence,
                };
                self.request_mut(handle)?.checkpoint_capture = Some(capture);
            } else {
                accounting.reserved_ns = accounting.reserved_ns.saturating_sub(cut.copy_ns);
                self.stats.checkpoint_skip_storage += 1;
            }
            self.request_mut(handle)?.checkpoints = accounting;
        }
        Ok(())
    }

    pub(super) fn is_unconditional_checkpoint_copy(
        request: &LiveRequest,
        capture: ArmedCapture,
    ) -> bool {
        capture.role == RetentionRole::Anchor
            || (request.capture_prompt_endpoint
                && capture.role == RetentionRole::Endpoint
                && capture.endpoint == request.prompt_tokens as u64)
    }

    pub(super) fn checkpoint_copy_allowed(
        &self,
        handle: RequestHandle,
        capture: ArmedCapture,
    ) -> Result<bool> {
        let request = self.request(handle)?;
        if Self::is_unconditional_checkpoint_copy(request, capture) {
            return Ok(true);
        }
        let fraction = self.policy.checkpoint_extra_work_fraction;
        if fraction <= 0.0 {
            return Ok(false);
        }
        let accounting = &request.checkpoints;
        let measured_copy_ns = self.costs.measured_duration(GraphKind::Snapshot, 1);
        let unreserved_copy_ns = if capture.copy_ns == 0 {
            measured_copy_ns.unwrap_or(0)
        } else {
            0
        };
        let total_ns = accounting
            .extra_spent_ns
            .saturating_add(accounting.reserved_ns)
            .saturating_add(unreserved_copy_ns);
        let (baseline_start, baseline_end) = accounting
            .baseline_interval
            .unwrap_or((request.admission_reused_tokens as usize, request.prompt_tokens));
        let catalog = if accounting.initial_prefill_ns.is_none()
            || accounting.fallback_spent_work > 0
        {
            Some(self.prefill_catalog_costs(request))
        } else {
            None
        };
        let avail_work = catalog
            .as_deref()
            .and_then(|cat| unmeasured_interval_work(cat, baseline_start, baseline_end))
            .map(|work| allowance(work, fraction));
        let check_against = |prefill: u64| -> bool {
            let avail_ns = allowance(prefill, fraction);
            if accounting.fallback_spent_work > 0
                && let Some(work_cap) = avail_work
            {
                fallback_budget_fits(accounting.fallback_spent_work, work_cap, total_ns, avail_ns)
            } else {
                total_ns <= avail_ns
            }
        };
        if let Some(prefill) = accounting.initial_prefill_ns {
            if !check_against(prefill) {
                return Ok(false);
            }
        } else if let Some(cat) = catalog.as_deref() {
            let terminal_window = if request.prompt_logprobs {
                0
            } else {
                self.terminal_prefill_window()
            };
            let mut pricer = IntervalPrefillPricer::for_request(request, cat, terminal_window);
            if let Some(prefill) = pricer.interval_prefill_ns(baseline_start, baseline_end) {
                if !check_against(prefill) {
                    return Ok(false);
                }
            } else if measured_copy_ns.is_some_and(|cost| cost > 0) || total_ns > 0 {
                let Some(lower_bound_ns) =
                    measured_interval_lower_bound_ns(cat, baseline_start, baseline_end)
                else {
                    return Ok(false);
                };
                if !check_against(lower_bound_ns) {
                    return Ok(false);
                }
            }
        }
        if measured_copy_ns.is_none() && self.snapshot_discovery_in_flight() {
            return Ok(false);
        }
        Ok(true)
    }

    pub(super) fn credit_checkpoint_decode(
        &mut self,
        step: &ScheduledStep,
        useful: &[u64; REQUEST_LANES],
        generated: &[GeneratedToken],
        timing: crate::execution::ExecutionTiming,
    ) {
        let total: u128 = useful.iter().map(|&tokens| u128::from(tokens)).sum();
        if total == 0 {
            return;
        }
        let Some(gpu_ns) = timing
            .gpu_ns
            .into_iter()
            .flatten()
            .max()
            .filter(|&nanos| nanos > 0)
        else {
            return;
        };
        let work = gpu_ns.saturating_sub(timing.readiness_wait_ns());
        for (row, lane) in step.lanes.iter().enumerate() {
            if step.lane_kind(row).is_prefill() || useful[lane.request.slot as usize] == 0 {
                continue;
            }
            let output = generated
                .iter()
                .filter(|event| event.request == lane.request)
                .count();
            let credit = ((u128::from(work) * output as u128) / total) as u64;
            if let Ok(request) = self.request_mut(lane.request) {
                request.checkpoints.productive_decode_ns = request
                    .checkpoints
                    .productive_decode_ns
                    .saturating_add(credit);
            }
        }
    }

    fn snapshot_discovery_in_flight(&self) -> bool {
        self.snapshot_discovery.is_some_and(|handle| {
            self.request(handle)
                .is_ok_and(|request| request.phase != RequestPhase::Finishing)
        })
    }

    pub(super) fn allocate_terminal_capture(
        &mut self,
        handle: RequestHandle,
    ) -> Result<Option<SnapshotId>> {
        let request = self.request(handle)?;
        if self.limits.snapshots == 0 {
            return Ok(None);
        }
        if request.deferred_prefill {
            return Ok(None);
        }
        if !self.budget_interior_anchor(request)
            && self
                .request_anchor_endpoint(request)
                .is_some_and(|anchor| anchor < request.prompt_tokens)
            && request.consumed_tokens == request.prompt_tokens as u64
        {
            return Ok(None);
        }
        let (mut accounting, _, _) = self.checkpoint_selection(request);
        accounting.cuts.clear();
        accounting.reserved_ns = 0;
        let measured = self.costs.measured_duration(GraphKind::Snapshot, 1);
        let discovering = measured.is_none()
            && self.policy.checkpoint_extra_work_fraction > 0.0
            && !self.snapshot_discovery_in_flight();
        let cost = measured.or_else(|| discovering.then_some(0));
        let (Some(cost), Some(prefill)) = (cost, accounting.initial_prefill_ns) else {
            self.stats.checkpoint_skip_unknown_cost += 1;
            return Ok(None);
        };
        if accounting.extra_spent_ns.saturating_add(cost)
            > allowance(
                prefill.saturating_add(accounting.productive_decode_ns),
                self.policy.checkpoint_extra_work_fraction,
            )
        {
            self.stats.checkpoint_skip_work_budget += 1;
            return Ok(None);
        }
        let rank = RetentionRank {
            use_epoch: accounting.demand_epoch,
            role: RetentionRole::Endpoint,
            consumed_tokens: request.consumed_tokens,
        };
        let gain_ns = self.checkpoint_span_prefill_ns(request.prefix_tokens, request.consumed_tokens);
        let quote = self.quote_snapshots_with_budget(1, 0, rank, Some(gain_ns));
        let rows = match quote {
            Some(quote) => Some(self.apply_fresh_snapshot_quote(&quote)?),
            None => None,
        };
        let snapshot = rows.and_then(|rows| rows.first().copied());
        if snapshot.is_some() {
            if discovering {
                self.snapshot_discovery = Some(handle);
            }
            accounting.reserved_ns = cost;
            let request = self.request_mut(handle)?;
            request.checkpoint_copy_ns = cost;
            request.checkpoints = accounting;
        } else {
            self.stats.checkpoint_skip_storage += 1;
        }
        Ok(snapshot)
    }

    pub(super) fn commit_checkpoint_copies(&mut self, step: &ScheduledStep) -> Result<()> {
        for (row, lane) in step.lanes.iter().enumerate() {
            if step.lane_kind(row) != GraphKind::Snapshot {
                continue;
            }
            let request = self.request_mut(lane.request)?;
            let cost = std::mem::take(&mut request.checkpoint_copy_ns);
            request.checkpoints.reserved_ns = request.checkpoints.reserved_ns.saturating_sub(cost);
            request.checkpoints.extra_spent_ns =
                request.checkpoints.extra_spent_ns.saturating_add(cost);
            self.stats.checkpoint_extra_work_ns =
                self.stats.checkpoint_extra_work_ns.saturating_add(cost);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Uncached checkpoint selections on this thread.
        pub(super) static SELECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Runs of whole cheapest chunks the interval walk summed in O(1).
        pub(super) static STRIDE_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Tail cover DP builds executed by `IntervalPrefillPricer` (excluding cache hits).
        pub(super) static COVER_DP_SOLVES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Total DP grid units filled by `IntervalPrefillPricer`.
        pub(super) static COVER_DP_UNITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn measure(scheduler: &mut RequestScheduler, kind: GraphKind, tokens: usize, nanos: u64) {
        scheduler.costs.set_measured(
            &ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: 1,
                token_capacity: tokens,
                packed_token_capacity: 0,
                mixed: None,
                lanes: Vec::new(),
                requires_feedback: true,
            },
            nanos,
        );
    }

    fn observe_prefill_kind(
        scheduler: &mut RequestScheduler,
        kind: GraphKind,
        cap: usize,
        work: usize,
        pos: u64,
        ns: u64,
    ) {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        scheduler.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: RequestHandle {
                        slot: 0,
                        generation: 1,
                    },
                    start_position: pos,
                    tokens: work,
                }],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            },
        );
    }

    fn observe_prefill(
        scheduler: &mut RequestScheduler,
        cap: usize,
        work: usize,
        pos: u64,
        ns: u64,
    ) {
        observe_prefill_kind(scheduler, GraphKind::Prefill, cap, work, pos, ns);
    }

    fn scheduler_with_prefill_variant(kind: GraphKind, caps: &[usize]) -> RequestScheduler {
        let mut scheduler = super::super::tests::scheduler(2, 256, 8);
        let mut graphs = super::super::tests::duration_graphs(2);
        for &tokens in caps {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("{kind:?}-{tokens}"),
                kind,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: tokens,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.prefill_graphs(caps).unwrap();
        match kind {
            GraphKind::TerminalPrefill => scheduler.terminal_prefill_graphs(caps).unwrap(),
            GraphKind::ScoredPrefill => scheduler.scored_prefill_graphs(caps).unwrap(),
            other => panic!("unsupported prefill variant {other:?}"),
        }
        scheduler
    }

    fn linear_costs(scheduler: &mut RequestScheduler) {
        for capacity in scheduler.prefill_catalog.clone() {
            measure(
                scheduler,
                GraphKind::Prefill,
                capacity,
                capacity as u64 * 1000,
            );
        }
        measure(scheduler, GraphKind::Snapshot, 1, 1);
    }

    /// Reference walk that looks each step's cost up directly instead of from the
    /// once-per-selection catalog, used to check that both price a request identically.
    fn reference_interval_prefill_ns(
        scheduler: &RequestScheduler,
        request: &LiveRequest,
        mut start: usize,
        end: usize,
    ) -> Option<u64> {
        let catalog = if request.prompt_logprobs {
            &scheduler.scored_prefill_catalog
        } else {
            &scheduler.prefill_catalog
        };
        let mut total = 0u64;
        while start < end {
            let limit = request
                .checkpoints
                .window_ends
                .iter()
                .copied()
                .filter(|&limit| start < limit)
                .min()
                .unwrap_or(end)
                .min(end);
            let pricing_capacity = catalog
                .iter()
                .copied()
                .find(|&capacity| capacity >= limit - start)
                .or_else(|| catalog.last().copied());
            let mut best: Option<(usize, u64)> = None;
            let mut max_work = 0usize;
            for &capacity in catalog {
                let mut through = start.saturating_add(capacity).min(limit);
                if let Some(span) = request
                    .prefill_spans
                    .iter()
                    .find(|span| span.start < through && through < span.end)
                {
                    through = span.start;
                }
                let work = through.saturating_sub(start);
                if work == 0 {
                    continue;
                }
                let adds_work = work > max_work;
                max_work = max_work.max(work);
                let Some(nanos) = scheduler
                    .costs
                    .duration(request.prefill_kind(), 1, capacity)
                    .filter(|&nanos| nanos != 0)
                else {
                    if !adds_work || Some(capacity) != pricing_capacity {
                        continue;
                    }
                    return None;
                };
                if best.is_none_or(|(old_work, old_ns)| {
                    u128::from(nanos) * (old_work as u128) < u128::from(old_ns) * work as u128
                        || (u128::from(nanos) * old_work as u128
                            == u128::from(old_ns) * work as u128
                            && work > old_work)
                }) {
                    best = Some((work, nanos));
                }
            }
            let (work, nanos) = best?;
            start += work;
            total = total.checked_add(nanos)?;
        }
        Some(total)
    }

    /// Scored prefill and one mixed shape, which the shared duration fixture lacks.
    fn extra_graphs() -> Vec<crate::execution::GraphDescriptor> {
        let graph = |kind, batch, tokens, prefill| crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: format!("{kind:?}-{batch}-{tokens}-{prefill}"),
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: prefill,
            estimated_duration_ns: 5_000,
            input_bindings: vec![],
        };
        let mut graphs: Vec<_> = [128, 256, 512]
            .into_iter()
            .map(|tokens| graph(GraphKind::ScoredPrefill, 1, tokens, 0))
            .collect();
        graphs.push(graph(GraphKind::Mixed, 2, 1, 512));
        graphs
    }

    fn walk_scheduler(scored: bool) -> RequestScheduler {
        let template = super::super::tests::scheduler(2, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 16_384,
                pages: 1024,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        if scored {
            scheduler.scored_prefill_graphs(&[128, 256, 512]).unwrap();
        }
        scheduler
    }

    #[test]
    fn resolved_catalog_costs_walk_every_interval_as_the_lookups_did() {
        let profiles: [(&str, &[(usize, u64)]); 6] = [
            ("smallest cheapest", &[(128, 90_000), (256, 250_000), (512, 410_000)]),
            ("middle cheapest", &[(128, 120_000), (256, 200_000), (512, 450_000)]),
            ("ties take the largest", &[(128, 128_000), (256, 256_000), (512, 512_000)]),
            ("largest cheapest", &[(128, 200_000), (256, 300_000), (512, 400_000)]),
            ("one capacity unknown", &[(128, 90_000), (256, 0), (512, 410_000)]),
            ("sums overflow", &[(128, u64::MAX / 16), (256, u64::MAX / 8), (512, u64::MAX / 4)]),
        ];
        // A span longer than the 128 and 256 strides, two adjacent spans, and a window
        // ending at a span end. A span may be at most one chunk long.
        let spans = [1000..1500, 2500..2600, 2600..2700, 4000..4100];
        let windows = vec![1500, 3333, 5120];
        let prompt = 6000;
        let landmarks = [
            0, 999, 1000, 1001, 1500, 2500, 2600, 2700, 3333, 4000, 4100, 5120, prompt,
        ];
        let mut intervals: Vec<(usize, usize)> = (0..prompt)
            .step_by(97)
            .flat_map(|start| (start..=prompt).step_by(113).map(move |end| (start, end)))
            .collect();
        for &mark in &landmarks {
            for &other in &landmarks {
                intervals.push((mark.min(other), mark.max(other)));
            }
            for offset in [1, 63, 128, 511, 512, 513, 1500] {
                intervals.push((mark.saturating_sub(offset), mark));
                intervals.push((mark, (mark + offset).min(prompt)));
            }
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let a = (seed >> 33) as usize % (prompt + 1);
            let b = (seed >> 11) as usize % (prompt + 1);
            intervals.push((a.min(b), a.max(b)));
        }
        for scored in [false, true] {
            let kind = if scored {
                GraphKind::ScoredPrefill
            } else {
                GraphKind::Prefill
            };
            for (name, costs) in profiles {
                let mut scheduler = walk_scheduler(scored);
                for &(capacity, nanos) in costs {
                    measure(&mut scheduler, kind, capacity, nanos);
                }
                let mut spec = super::super::tests::spec(prompt, 1);
                spec.prompt_logprobs = scored;
                let handle = scheduler.admit(spec).unwrap();
                scheduler.set_prefill_spans(handle, &spans).unwrap();
                scheduler.request_mut(handle).unwrap().checkpoints.window_ends = windows.clone();
                let request = scheduler.request(handle).unwrap();
                assert_eq!(request.prefill_kind(), kind);
                let catalog = scheduler.prefill_catalog_costs(request);
                STRIDE_RUNS.set(0);
                let mut unknown = 0;
                for &(start, end) in &intervals {
                    let walked = RequestScheduler::interval_prefill_ns(
                        request,
                        &catalog,
                        0,
                        start,
                        end,
                    );
                    assert_eq!(
                        walked,
                        reference_interval_prefill_ns(&scheduler, request, start, end),
                        "{name}, scored {scored}: {start}..{end}"
                    );
                    unknown += usize::from(walked.is_none());
                }
                // The shortcut ran wherever every cost is known; unknown or overflowing
                // sums came back as None on both walks.
                let known = !costs.iter().any(|&(_, nanos)| nanos == 0);
                assert_eq!(STRIDE_RUNS.get() > 0, known, "{name}, scored {scored}");
                let expect_unknown = name == "one capacity unknown" || name == "sums overflow";
                if expect_unknown {
                    assert!(unknown > 100, "{name}, scored {scored}: {unknown} unknown");
                }
            }
        }
    }

    #[test]
    fn selections_over_long_agentic_prompts_look_costs_up_once_per_selection() {
        let template = super::super::tests::scheduler(4, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(4);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.mixed_graphs(&[(2, 1, 512)]).unwrap();
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        // Four long agentic conversations in prefill, each with a boundary every 150 tokens.
        let mut handles = Vec::new();
        for _ in 0..4 {
            let mut spec = super::super::tests::spec(150_000, 1);
            spec.message_boundaries = (150..150_000).step_by(150).collect();
            handles.push(scheduler.admit(spec).unwrap());
        }
        let catalog = scheduler.prefill_catalog.len();
        super::super::cost::ENTRY_LOOKUPS.set(0);
        let started = std::time::Instant::now();
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.checkpoint_cut(request));
        }
        let elapsed = started.elapsed();
        let lookups = super::super::cost::ENTRY_LOOKUPS.get();
        let started = std::time::Instant::now();
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.estimated_checkpoint_cut(request));
        }
        println!(
            "LONG_PROMPT_ESTIMATE requests=4 elapsed={:.2} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        println!(
            "LONG_PROMPT_SELECTION requests=4 boundaries=999 catalog={catalog} \
             lookups={lookups} elapsed={:.1} ms",
            elapsed.as_secs_f64() * 1e3
        );
        // Each selection resolves the catalog once; the snapshot cost adds one more.
        assert!(lookups <= handles.len() * (catalog + 4), "{lookups} cost lookups");
        // Service rates price every prefill capacity and the mixed shape from one selection,
        // with the work each capacity would take unchanged.
        let request = scheduler.request(handles[0]).unwrap();
        let cut = scheduler.estimated_checkpoint_cut(request);
        let capacities = scheduler.prefill_catalog.iter().copied().chain([512]);
        for capacity in capacities {
            assert_eq!(
                scheduler.prefill_work_through(request, capacity, cut),
                scheduler.prefill_work(request, capacity),
                "{capacity}"
            );
        }
        assert!(scheduler.prefill_work(request, 512) > 0);
        SELECTIONS.set(0);
        std::hint::black_box(scheduler.service_rates(request));
        assert_eq!(SELECTIONS.get(), 1);
    }

    #[test]
    fn non_constant_prefill_cost_model_preserves_stride_fast_path_on_long_agentic_prompts() {
        let template = super::super::tests::scheduler(4, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(4);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        // Seed non-constant fill + KV-context predictors via real prefill observations.
        let caps: Vec<usize> = scheduler.prefill_catalog.clone();
        for cap in caps {
            // Non-zero fixed overhead + fill slope + KV-context slope.
            let full_0 = 2_000_000 + cap as u64 * 25_000;
            let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 25_000;
            let full_64k = full_0 + cap as u64 * 8_000;
            observe_prefill(&mut scheduler, cap, cap, 0, full_0);
            observe_prefill(&mut scheduler, cap, (cap / 4).max(1), 0, quarter_0);
            observe_prefill(&mut scheduler, cap, cap, 65_536, full_64k);
            assert!(
                !scheduler
                    .costs
                    .prefill_predictor(GraphKind::Prefill, cap)
                    .unwrap()
                    .is_constant(),
                "expected non-constant predictor for cap={cap}"
            );
        }
        // Also measure Snapshot so checkpoint selection runs the full boundary loop.
        let mut snap_gpu = [None; 16];
        snap_gpu[0] = Some(1_000_000);
        scheduler.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Snapshot,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns: snap_gpu,
                wall_ns: 1_000_000,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            },
        );
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let mut spec = super::super::tests::spec(150_000, 1);
            spec.message_boundaries = (150..150_000).step_by(150).collect();
            handles.push(scheduler.admit(spec).unwrap());
        }
        let catalog_len = scheduler.prefill_catalog.len();
        super::super::cost::ENTRY_LOOKUPS.set(0);
        STRIDE_RUNS.set(0);
        COVER_DP_SOLVES.set(0);
        COVER_DP_UNITS.set(0);
        let started = std::time::Instant::now();
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.checkpoint_cut(request));
        }
        let elapsed = started.elapsed();
        let lookups = super::super::cost::ENTRY_LOOKUPS.get();
        let stride_runs = STRIDE_RUNS.get();
        let dp_solves = COVER_DP_SOLVES.get();
        let dp_units = COVER_DP_UNITS.get();
        println!(
            "NON_CONSTANT_LONG_PROMPT_SELECTION requests=4 boundaries=999 catalog={catalog_len} \
             lookups={lookups} stride_runs={stride_runs} dp_solves={dp_solves} \
             dp_units={dp_units} elapsed={:.2} ms",
            elapsed.as_secs_f64() * 1e3
        );
        assert!(lookups <= handles.len() * (catalog_len + 4), "{lookups} cost lookups");
        assert!(
            stride_runs >= handles.len() * 100,
            "expected affine O(1) stride fast path to engage across 999 boundaries, got {stride_runs}"
        );
        // Memoized forward-band + suffix-limit DP keeps DP unit work bounded independently
        // of M * tail_units (unmemoized at 64-token grid would exceed 2M DP units across
        // 4 requests * 2 * 999 calls).
        assert!(
            dp_solves <= handles.len() * 400,
            "expected memoized DP solves per selection well below 2*M, got {dp_solves}"
        );
        assert!(
            dp_units <= handles.len() * 25_000,
            "expected memoized DP units bounded well below M * tail_units, got {dp_units}"
        );

        let est_started = std::time::Instant::now();
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.estimated_checkpoint_cut(request));
        }
        println!(
            "NON_CONSTANT_LONG_PROMPT_ESTIMATE requests=4 elapsed={:.2} ms",
            est_started.elapsed().as_secs_f64() * 1e3
        );

        // Verify exact chunk-aligned anchor split remains zero-cost under positive context slope.
        let request = scheduler.request(handles[0]).unwrap();
        let catalog = scheduler.prefill_catalog_costs(request);
        let max_cap = *scheduler.prefill_catalog.last().unwrap();
        assert_eq!(
            RequestScheduler::anchor_split_ns(request, &catalog, 0, 0, max_cap * 10, max_cap * 4)
                .map(|(_, split)| split),
            Some(0)
        );

        // Partial terminal catalog omitting the smallest prefill capacity (so
        // `terminal_window == partial_caps[0]`) with non-constant `Prefill` and
        // `TerminalPrefill` predictors must retain the ForwardBand + SuffixLimit bounds.
        let mut partial_scheduler = RequestScheduler::new(
            [12; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut partial_graphs = super::super::tests::duration_graphs(4);
        partial_graphs.extend(extra_graphs());
        partial_scheduler
            .measured_graph_durations(&partial_graphs)
            .unwrap();
        let partial_caps: Vec<usize> = partial_scheduler.prefill_catalog.clone();
        assert!(partial_caps.len() >= 2);
        let term_caps: Vec<usize> = partial_caps[1..].to_vec();
        partial_scheduler
            .terminal_prefill_graphs(&term_caps)
            .unwrap();
        assert_eq!(partial_scheduler.terminal_prefill_window(), partial_caps[0]);
        for &cap in &partial_caps {
            let full_0 = 2_000_000 + cap as u64 * 25_000;
            let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 25_000;
            let full_64k = full_0 + cap as u64 * 8_000;
            observe_prefill(&mut partial_scheduler, cap, cap, 0, full_0);
            observe_prefill(
                &mut partial_scheduler,
                cap,
                (cap / 4).max(1),
                0,
                quarter_0,
            );
            observe_prefill(&mut partial_scheduler, cap, cap, 65_536, full_64k);
        }
        for &cap in &term_caps {
            let full_0 = 2_400_000 + cap as u64 * 26_000;
            let quarter_0 = 2_400_000 + (cap / 4).max(1) as u64 * 26_000;
            let full_64k = full_0 + cap as u64 * 8_500;
            observe_prefill_kind(
                &mut partial_scheduler,
                GraphKind::TerminalPrefill,
                cap,
                cap,
                0,
                full_0,
            );
            observe_prefill_kind(
                &mut partial_scheduler,
                GraphKind::TerminalPrefill,
                cap,
                (cap / 4).max(1),
                0,
                quarter_0,
            );
            observe_prefill_kind(
                &mut partial_scheduler,
                GraphKind::TerminalPrefill,
                cap,
                cap,
                65_536,
                full_64k,
            );
        }
        partial_scheduler.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Snapshot,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns: snap_gpu,
                wall_ns: 1_000_000,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            },
        );
        partial_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let partial_cover = policy::PrefillCoverCatalog::from_catalog_costs(
            &partial_scheduler.prefill_catalog_costs_for(false),
            partial_scheduler.terminal_prefill_window(),
        )
        .unwrap();
        assert!(partial_cover.supports_forward_band());
        let mut partial_handles = Vec::new();
        for _ in 0..4 {
            let mut spec = super::super::tests::spec(150_000, 1);
            spec.message_boundaries = (150..150_000).step_by(150).collect();
            partial_handles.push(partial_scheduler.admit(spec).unwrap());
        }
        super::super::cost::ENTRY_LOOKUPS.set(0);
        STRIDE_RUNS.set(0);
        COVER_DP_SOLVES.set(0);
        COVER_DP_UNITS.set(0);
        let started = std::time::Instant::now();
        for &handle in &partial_handles {
            let request = partial_scheduler.request(handle).unwrap();
            std::hint::black_box(partial_scheduler.checkpoint_cut(request));
        }
        let elapsed = started.elapsed();
        let partial_lookups = super::super::cost::ENTRY_LOOKUPS.get();
        let partial_strides = STRIDE_RUNS.get();
        let partial_dp_solves = COVER_DP_SOLVES.get();
        let partial_dp_units = COVER_DP_UNITS.get();
        println!(
            "NON_CONSTANT_PARTIAL_TERMINAL_SELECTION requests=4 boundaries=999 catalog={} \
             terminal_window={} lookups={partial_lookups} stride_runs={partial_strides} \
             dp_solves={partial_dp_solves} dp_units={partial_dp_units} elapsed={:.2} ms",
            partial_caps.len(),
            partial_scheduler.terminal_prefill_window(),
            elapsed.as_secs_f64() * 1e3
        );
        assert!(
            partial_lookups <= partial_handles.len() * (partial_caps.len() + term_caps.len() + 4),
            "{partial_lookups} cost lookups"
        );
        assert!(
            partial_strides >= partial_handles.len() * 100,
            "expected affine O(1) stride fast path on partial terminal catalog, got {partial_strides}"
        );
        assert!(
            partial_dp_solves <= partial_handles.len() * 400,
            "expected memoized DP solves on partial terminal catalog well below 2*M, got {partial_dp_solves}"
        );
        assert!(
            partial_dp_units <= partial_handles.len() * 25_000,
            "expected memoized DP units on partial terminal catalog bounded well below M * tail_units, got {partial_dp_units}"
        );
    }

    #[test]
    fn prefill_capacity_matches_submitted_work_without_snapshot_storage() {
        for (prompt_tokens, capacity, refresh) in [
            (200, 256, false),
            (300, 512, false),
            (1024, 512, false),
            (300, 256, true),
        ] {
            let mut scheduler = super::super::tests::scheduler(1, 128, 16);
            scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
            linear_costs(&mut scheduler);
            scheduler
                .configure_policy(PolicyConfig {
                    checkpoint_extra_work_fraction: 0.5,
                    ..Default::default()
                })
                .unwrap();
            let mut spec = super::super::tests::spec(prompt_tokens, 1);
            spec.message_boundaries = vec![100, prompt_tokens];
            let handle = scheduler.admit(spec).unwrap();
            let records = |sequence: i64, consumed: usize| {
                let output = consumed == prompt_tokens;
                let mut records = vec![CompletionRecord::default(); 4];
                records[handle.slot as usize] = CompletionRecord {
                    generation: handle.generation as i64,
                    submission_sequence: sequence,
                    consumed_tokens: consumed as i64,
                    generated_tokens: i64::from(output),
                    token_id: if output { 42 } else { -1 },
                    status: 1,
                    ..Default::default()
                };
                records
            };
            let init = scheduler.plan().unwrap();
            assert_eq!(init.kind, GraphKind::Init);
            scheduler.commit(&init, Fence(1)).unwrap();
            scheduler
                .complete(Fence(1), &records(1, 0), Default::default())
                .unwrap();
            let origin = if refresh {
                scheduler
                    .advance_to(scheduler.policy.estimate_ttl_ns)
                    .unwrap();
                measure(&mut scheduler, GraphKind::Snapshot, 1, 1);
                scheduler.refresh.credit_ns = refresh::CREDIT_CAP_NS;
                let plan = scheduler.plan().unwrap();
                assert_eq!(plan.token_capacity, capacity);
                assert!(matches!(plan.origin, PlanOrigin::RefreshStart(_)));
                plan.origin
            } else {
                PlanOrigin::Ordinary
            };
            let mut held = Vec::new();
            while let Some(snapshot) = scheduler.reserve_snapshot(0) {
                held.push(snapshot);
            }
            assert_eq!(held.len(), 16);
            assert_eq!(scheduler.free_snapshots.len(), 0);
            let request = scheduler.request(handle).unwrap();
            assert_eq!(scheduler.estimated_checkpoint_cut(request), Some(100));
            assert_eq!(scheduler.checkpoint_cut(request), Some(prompt_tokens));
            let plan = scheduler.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Prefill);
            assert_eq!(
                (plan.token_capacity, plan.lanes[0].tokens),
                (capacity, prompt_tokens.min(capacity))
            );
            assert_eq!(plan.estimated_duration_ns(), capacity as u64 * 1000);
            assert_eq!(plan.selected_cost.retained_ns, capacity as u64 * 1000);
            assert_eq!(plan.origin, origin);
        }
    }

    #[test]
    fn missing_cost_retries_original_uncached_interval_after_progress() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (cold, unknown, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert_eq!(cold.initial_prefill_ns, None);
        assert!(cold.cuts.iter().any(|cut| cut.endpoint == 512));
        assert!(cold.cuts.iter().any(|cut| cut.endpoint == 896));
        scheduler.request_mut(handle).unwrap().checkpoints = cold;
        scheduler.request_mut(handle).unwrap().consumed_tokens = 128;
        linear_costs(&mut scheduler);
        let (warm, unknown, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert_eq!(warm.initial_prefill_ns, Some(1_024_000));
        assert!(warm.cuts.len() > 1);
        assert!(warm.cuts.iter().all(|cut| cut.endpoint > 128));
    }

    #[test]
    fn unmeasured_prefill_or_snapshot_cost_budgets_extras_by_capacity_fallback() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        let handle = scheduler.admit(spec).unwrap();

        // With Prefill(512) unmeasured (`initial_prefill_ns == None`), capacity-token fallback
        // budgets splits against `checkpoint_extra_work_fraction` (default 5% of 1280 = 64):
        // 512 (split=0) fits, while 256 and 128 (split=128 > 64) are skipped by budget.
        linear_costs(&mut scheduler);
        measure(&mut scheduler, GraphKind::Prefill, 512, 0);
        let (fallback, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert!(budget);
        assert_eq!(fallback.initial_prefill_ns, None);
        assert_eq!(
            fallback.cuts.iter().map(|cut| cut.endpoint).collect::<Vec<_>>(),
            vec![512, 896, 1024]
        );

        // With prefill measured and Snapshot(1) unmeasured, extras use measured prefill splits
        // with copy_ns = 0 so cold-start snapshots can execute and measure Snapshot(1).
        linear_costs(&mut scheduler);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 0);
        let (unmeasured_snap, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert!(!budget);
        assert_eq!(unmeasured_snap.initial_prefill_ns, Some(1_024_000));
        assert_eq!(
            unmeasured_snap.cuts.iter().map(|cut| cut.endpoint).collect::<Vec<_>>(),
            vec![128, 256, 512, 896, 1024]
        );

        // Cold large-prompt system boundary (6062 in 6191 with catalog 256..4096) is retained
        // with zero unknown-cost skips before any prefill or snapshot graph is measured.
        let mut cold_large = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 16_384,
                prefill_chunk_size: 4096,
                pages: 1024,
                snapshots: 16,
                ..scheduler.limits
            },
            scheduler.capabilities.clone(),
        )
        .unwrap();
        cold_large
            .prefill_graphs(&[256, 512, 1024, 2048, 3072, 4096])
            .unwrap();
        let mut large_spec = super::super::tests::spec(6191, 3);
        large_spec.message_boundaries = vec![6062, 6188];
        let h_large = cold_large.admit(large_spec).unwrap();
        let (sel, unknown, _) =
            cold_large.checkpoint_selection(cold_large.request(h_large).unwrap());
        assert!(!unknown);
        assert!(sel.cuts.iter().any(|cut| cut.endpoint == 6062 && cut.role == RetentionRole::Message));
        let armed_sys = ArmedCapture {
            snapshot: SnapshotId(0),
            endpoint: 6062,
            role: RetentionRole::Message,
            copy_ns: 0,
            fence: Fence(1),
        };
        assert!(cold_large.checkpoint_copy_allowed(h_large, armed_sys).unwrap());
    }

    #[test]
    fn measured_prefill_and_snapshot_costs_keep_extras_available_after_idle() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        linear_costs(&mut scheduler);
        scheduler
            .advance_to(scheduler.policy.estimate_ttl_ns)
            .unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert!(!budget);
        assert_eq!(selected.initial_prefill_ns, Some(1_024_000));
        assert_eq!(
            selected
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .collect::<Vec<_>>(),
            [128, 256, 512, 896, 1024]
        );
    }

    #[test]
    fn joint_storage_selection_keeps_supplementaries_nearest_anchor() {
        for snapshots in [2, 3] {
            let mut scheduler = super::super::tests::scheduler(1, 128, snapshots);
            scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
            linear_costs(&mut scheduler);
            let mut spec = super::super::tests::spec(1024, 3);
            spec.message_boundaries = (128..1024).step_by(128).collect();
            let handle = scheduler.admit(spec).unwrap();
            let (selected, _, _) =
                scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
            let endpoints: Vec<_> = selected.cuts.iter().map(|cut| cut.endpoint).collect();
            assert_eq!(
                endpoints,
                if snapshots == 2 {
                    vec![768, 896]
                } else {
                    vec![640, 768, 896]
                }
            );
        }
    }

    #[test]
    fn decode_attribution_excludes_prefill_and_uses_mixed_useful_denominator() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        let prefill = scheduler.admit(super::super::tests::spec(128, 3)).unwrap();
        let decoder = scheduler.admit(super::super::tests::spec(128, 3)).unwrap();
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: 2,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: 128,
                prefill_row: Some(0),
                speculative: false,
            }),
            lanes: vec![
                ScheduledLane {
                    request: prefill,
                    start_position: 0,
                    tokens: 128,
                },
                ScheduledLane {
                    request: decoder,
                    start_position: 128,
                    tokens: 1,
                },
            ],
            requires_feedback: true,
        };
        let mut useful = [0; REQUEST_LANES];
        useful[prefill.slot as usize] = 128;
        useful[decoder.slot as usize] = 1;
        let generated = [
            GeneratedToken {
                request: prefill,
                token: 1,
                finished: false,
            },
            GeneratedToken {
                request: decoder,
                token: 1,
                finished: false,
            },
        ];
        scheduler.credit_checkpoint_decode(&step, &useful, &generated, Default::default());
        assert_eq!(
            scheduler
                .request(decoder)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            0
        );
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(1290);
        timing.gpu_ns[1] = Some(2580);
        scheduler.credit_checkpoint_decode(&step, &useful, &generated, timing);
        assert_eq!(
            scheduler
                .request(prefill)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            0
        );
        assert_eq!(
            scheduler
                .request(decoder)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            20
        );
        let mut readiness = crate::execution::ReadinessIntervals::default();
        readiness.len = 1;
        readiness.intervals[0] = [1500, 210];
        timing.readiness = Some(readiness);
        scheduler.credit_checkpoint_decode(&step, &useful, &generated, timing);
        assert_eq!(
            scheduler
                .request(decoder)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            30
        );
    }

    #[test]
    fn joint_split_ledger_prices_interacting_cuts_and_keeps_spent_work_on_stale_quote() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.5,
                ..Default::default()
            })
            .unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = (128..1024).step_by(128).collect();
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(selected.initial_prefill_ns, Some(400));
        // Anchor 896 adds 100 ns of split work (400 + 100 - 400 under DP), leaving 100 ns of the
        // 200 ns budget for optional cuts; 640 (split 90 + copy 1) exceeds the remaining budget
        // after 768 (split 10 + copy 1), while 768, 512, 256 (split 20), and 1024 fit with exact
        // telescoping total 134 ns <= 200 ns.
        assert_eq!(
            selected
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .collect::<Vec<_>>(),
            [256, 512, 768, 896, 1024]
        );
        assert_eq!(selected.reserved_ns, 134);
        assert_eq!(
            selected
                .cuts
                .iter()
                .find(|cut| cut.endpoint == 896)
                .unwrap()
                .split_ns,
            100
        );
        assert_eq!(
            selected
                .cuts
                .iter()
                .find(|cut| cut.endpoint == 256)
                .unwrap()
                .split_ns,
            20
        );
        scheduler.request_mut(handle).unwrap().phase = RequestPhase::Prefill;
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.lanes[0].tokens, 256);
        let _held = scheduler.reserve_snapshot(0).unwrap();
        scheduler.commit(&plan, Fence(1)).unwrap();
        let accounting = scheduler.request(handle).unwrap().checkpoint_accounting();
        assert_eq!(accounting.extra_spent_ns, 20);
        assert_eq!(accounting.reserved_ns, 113);
        assert!(
            scheduler
                .request(handle)
                .unwrap()
                .checkpoint_capture
                .is_none()
        );
        assert!(scheduler.request(handle).unwrap().anchor_guard.is_some());
    }

    #[test]
    fn restored_prefix_promotes_exact_anchor_outside_its_parent_chain_without_rewind() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&(0..1024).collect::<Vec<_>>(), &[]).unwrap();
        let mut ids = Vec::new();
        for consumed in [1024u64, 512] {
            let snapshot = scheduler.reserve_snapshot(0).unwrap();
            let pages = (0..consumed / 64)
                .map(|_| scheduler.free_pages.pop_first().unwrap())
                .collect();
            ids.push(
                scheduler
                    .cache
                    .publish(
                        &history,
                        &Publication {
                            parent: None,
                            consumed_tokens: consumed,
                            tail_pages: pages,
                            snapshot: StateSnapshot {
                                id: snapshot,
                                consumed_tokens: consumed,
                            },
                            ready_after: Fence(0),
                        },
                    )
                    .unwrap()
                    .id(),
            );
        }
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(ids[0]));
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Restore);
        scheduler.commit(&plan, Fence(1)).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().consumed_tokens, 1024);
        assert_eq!(
            scheduler
                .cache
                .checkpoint(ids[1])
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Anchor
        );
    }

    #[test]
    fn completed_conditioned_windows_preserve_anchor_eligibility_and_baseline_cuts() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut spec = super::super::tests::spec(768, 3);
        spec.message_boundaries = vec![256, 400, 512];
        let handle = scheduler.admit(spec).unwrap();
        scheduler
            .request_mut(handle)
            .unwrap()
            .checkpoints
            .retain_window_ends([256, 512, 768].into_iter());
        assert!(
            scheduler
                .request(handle)
                .unwrap()
                .conditioned_windows
                .is_empty()
        );
        assert_eq!(scheduler.request(handle).unwrap().checkpoint_anchor(), 400);
        let (accounting, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(accounting.initial_prefill_ns, Some(3000));
    }

    #[test]
    fn zero_fraction_never_reserves_or_charges_extra_copy_work() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        linear_costs(&mut scheduler);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(selected.cuts.len(), 1);
        assert_eq!(selected.cuts[0].role, RetentionRole::Anchor);
        assert!(
            scheduler
                .allocate_terminal_capture(handle)
                .unwrap()
                .is_none()
        );
        assert_eq!(scheduler.free_snapshot_count(), 16);
        assert_eq!(scheduler.stats().checkpoint_extra_work_ns, 0);
    }

    #[test]
    fn terminal_prefill_cut_pricing_accounts_for_extra_terminal_chunk_cost() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut graphs = super::super::tests::duration_graphs(1);
        for tokens in [256, 512] {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("terminal_prefill{tokens}"),
                kind: GraphKind::TerminalPrefill,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: tokens,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler.terminal_prefill_graphs(&[256, 512]).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 18_000);
        measure(&mut scheduler, GraphKind::Prefill, 256, 25_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 40_000);
        measure(&mut scheduler, GraphKind::TerminalPrefill, 256, 41_000);
        measure(&mut scheduler, GraphKind::TerminalPrefill, 512, 56_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 500);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.25,
                ..Default::default()
            })
            .unwrap();
        // 1024 tokens = 1 encoder-only Prefill(512) (40_000) + 1 TerminalPrefill(512) (56_000) = 96_000.
        // Cutting at 512 turns chunk 0 into TerminalPrefill(512) (+16_000 split cost) + 500 snapshot.
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![512, 1024];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(selected.initial_prefill_ns, Some(96_000));
        let cut = selected
            .cuts
            .iter()
            .find(|c| c.endpoint == 512)
            .expect("cut at 512 fits within 25% allowance (24_000)");
        assert_eq!(cut.split_ns, 16_000);
    }

    #[test]
    fn terminal_prefill_catalog_captures_extras_without_nonterminal_or_padded_costs() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let caps = [128usize, 256, 512];
        scheduler.prefill_graphs(&caps).unwrap();
        scheduler.terminal_prefill_graphs(&caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(1);
        let terminal: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Prefill && caps.contains(&g.token_capacity))
            .cloned()
            .map(|mut g| {
                g.kind = GraphKind::TerminalPrefill;
                g.name = format!("terminal-{}", g.token_capacity);
                g
            })
            .collect();
        graphs.extend(terminal);
        scheduler.graph_durations(&graphs).unwrap();
        // Only TerminalPrefill(128) and Snapshot(1) are measured; non-terminal Prefill
        // and larger padded capacities (256, 512) remain unmeasured (0 ns).
        measure(&mut scheduler, GraphKind::TerminalPrefill, 128, 100_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1_000);
        let mut spec = super::super::tests::spec(96, 3);
        spec.message_boundaries = vec![94];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown, "short terminal prefill must not report unknown_cost");
        assert!(!budget);
        assert_eq!(selected.initial_prefill_ns, Some(100_000));
        // Splitting 96 at 94 adds +100% (>5% budget), so anchor falls back to 96.
        let endpoints: Vec<_> = selected.cuts.iter().map(|cut| cut.endpoint).collect();
        assert_eq!(endpoints, vec![96]);
        scheduler.cancel(handle).unwrap();

        // With TerminalPrefill(64) = 50_000 and TerminalPrefill(128) = 100_000 measured
        // (leaving 256, 512 and all non-terminal Prefill unmeasured), aligned 64 in 128
        // has 0 split cost and captures both Anchor(64) and Endpoint(128) under default 0.05.
        let caps64 = [64usize, 128, 256, 512];
        let mut sched64 = super::super::tests::scheduler(1, 128, 16);
        sched64.prefill_graphs(&caps64).unwrap();
        sched64.terminal_prefill_graphs(&caps64).unwrap();
        let mut graphs64 = super::super::tests::duration_graphs(1);
        let term64: Vec<_> = graphs64
            .iter()
            .filter(|g| g.kind == GraphKind::Prefill && caps64.contains(&g.token_capacity))
            .cloned()
            .map(|mut g| {
                g.kind = GraphKind::TerminalPrefill;
                g.name = format!("terminal-{}", g.token_capacity);
                g
            })
            .collect();
        graphs64.extend(term64);
        sched64.graph_durations(&graphs64).unwrap();
        measure(&mut sched64, GraphKind::TerminalPrefill, 64, 50_000);
        measure(&mut sched64, GraphKind::TerminalPrefill, 128, 100_000);
        measure(&mut sched64, GraphKind::Snapshot, 1, 1_000);
        let mut spec64 = super::super::tests::spec(128, 3);
        spec64.message_boundaries = vec![64];
        let h64 = sched64.admit(spec64).unwrap();
        let (sel64, unk64, bud64) =
            sched64.checkpoint_selection(sched64.request(h64).unwrap());
        assert!(!unk64, "short terminal prefill must not report unknown_cost");
        assert!(!bud64);
        assert_eq!(sel64.initial_prefill_ns, Some(100_000));
        let ep64: Vec<_> = sel64.cuts.iter().map(|cut| cut.endpoint).collect();
        assert_eq!(ep64, vec![64, 128]);

        // Partial terminal catalog [256, 512] (window 128): only TerminalPrefill(512)
        // and Snapshot(1) are measured; unmeasured non-terminal Prefill(128) and
        // non-target TerminalPrefill(256) must not fail a 300-token interval.
        let mut partial = super::super::tests::scheduler(1, 128, 16);
        partial.prefill_graphs(&caps).unwrap();
        partial.terminal_prefill_graphs(&[256, 512]).unwrap();
        partial.graph_durations(&graphs).unwrap();
        measure(&mut partial, GraphKind::TerminalPrefill, 512, 150_000);
        measure(&mut partial, GraphKind::Snapshot, 1, 1_000);
        let partial_handle = partial.admit(super::super::tests::spec(300, 3)).unwrap();
        let (partial_selected, partial_unknown, partial_budget) =
            partial.checkpoint_selection(partial.request(partial_handle).unwrap());
        assert!(
            !partial_unknown,
            "partial terminal catalog must not fail on unmeasured non-target capacities"
        );
        assert!(!partial_budget);
        assert_eq!(partial_selected.initial_prefill_ns, Some(150_000));
    }

    fn publish_test_checkpoint(
        scheduler: &mut RequestScheduler,
        parent: Option<CheckpointId>,
        token_fill: u32,
        consumed_tokens: u64,
        role: RetentionRole,
    ) -> CheckpointId {
        let mut history = PrefixHistory::new([9; 32]);
        if let Some(parent_id) = parent {
            let parent_len = scheduler
                .cache
                .checkpoint(parent_id)
                .unwrap()
                .prefix()
                .consumed_tokens as usize;
            history.append(&vec![token_fill; parent_len], &[]).unwrap();
            let extra = consumed_tokens as usize - parent_len;
            history.append(&vec![token_fill + 1; extra], &[]).unwrap();
        } else {
            history
                .append(&vec![token_fill; consumed_tokens as usize], &[])
                .unwrap();
        }
        let parent_pages = parent.map_or(0, |id| {
            scheduler
                .cache
                .checkpoint(id)
                .unwrap()
                .prefix()
                .consumed_tokens as usize
                / scheduler.capabilities.page_tokens
        });
        let total_pages = consumed_tokens as usize / scheduler.capabilities.page_tokens;
        let tail_pages: Vec<_> = (0..(total_pages - parent_pages))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let snapshot = scheduler.reserve_snapshot(0).unwrap();
        let epoch = scheduler.cache.new_use_epoch().unwrap();
        let parent_tokens = parent.map_or(0, |id| {
            scheduler
                .cache
                .checkpoint(id)
                .unwrap()
                .prefix()
                .consumed_tokens
        });
        let cost = scheduler.checkpoint_cost(snapshot, parent_tokens, consumed_tokens, None);
        scheduler
            .cache
            .publish_with_retention_and_cost(
                &history,
                &Publication {
                    parent,
                    consumed_tokens,
                    tail_pages,
                    snapshot: StateSnapshot {
                        id: snapshot,
                        consumed_tokens,
                    },
                    ready_after: Fence(0),
                },
                role,
                epoch,
                true,
                cost,
            )
            .unwrap()
            .id()
    }

    #[test]
    fn short_terminal_endpoint_preserves_larger_resident_anchor_leaves_for_all_prompts() {
        for message_boundaries in [vec![512], vec![]] {
            let mut scheduler = super::super::tests::scheduler(2, 64, 2);
            scheduler.enable_evictions();
            linear_costs(&mut scheduler);
            let doc_a =
                publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
            let doc_b =
                publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
            assert_eq!(scheduler.free_snapshot_count(), 0);

            let mut spec = super::super::tests::spec(544, 64);
            spec.prompt[..512].fill(202);
            spec.prompt[512..].fill(203);
            spec.message_boundaries = message_boundaries;
            let handle = scheduler.admit(spec).unwrap();
            assert_eq!(scheduler.request(handle).unwrap().prefix, Some(doc_b));
            {
                let req = scheduler.request_mut(handle).unwrap();
                req.consumed_tokens = 544;
                req.checkpoints.initial_prefill_ns = Some(500_000);
            }

            let capture = scheduler.allocate_terminal_capture(handle).unwrap();
            assert!(
                capture.is_none(),
                "short terminal endpoint must not evict a larger protected anchor leaf"
            );
            assert_eq!(scheduler.stats().checkpoint_skip_storage, 1);
            assert!(scheduler.take_evictions().is_empty());
            assert!(scheduler.cache.checkpoint(doc_a).is_ok());
            assert!(scheduler.cache.checkpoint(doc_b).is_ok());
            scheduler.cancel(handle).unwrap();

            // Once doc_a ages enough that `512 / (1 + age) <= 32`, a newer request with the
            // same 32-token terminal delta reaps doc_a freely.
            for _ in 0..16 {
                scheduler.cache.new_use_epoch().unwrap();
            }
            let mut newer_spec = super::super::tests::spec(544, 64);
            newer_spec.prompt[..512].fill(202);
            newer_spec.prompt[512..].fill(204);
            let newer = scheduler.admit(newer_spec).unwrap();
            assert_eq!(scheduler.request(newer).unwrap().prefix, Some(doc_b));
            {
                let req = scheduler.request_mut(newer).unwrap();
                req.consumed_tokens = 544;
                req.checkpoints.initial_prefill_ns = Some(500_000);
            }
            let row = scheduler
                .allocate_terminal_capture(newer)
                .unwrap()
                .expect("aged anchor leaf must be reaped freely by a newer terminal endpoint");
            assert_eq!(scheduler.take_evictions().len(), 1);
            assert!(scheduler.cache.checkpoint(doc_a).is_err());
            assert!(scheduler.cache.checkpoint(doc_b).is_ok());
            scheduler.release_snapshot(row);
            scheduler.cancel(newer).unwrap();
        }
    }

    fn complete_test_step(
        scheduler: &mut RequestScheduler,
        step: &ScheduledPlan,
        fence: Fence,
        dur_ns: u64,
    ) {
        let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
        let mut produced_output = false;
        for (row, lane) in step.lanes.iter().enumerate() {
            let r = scheduler.request(lane.request).unwrap();
            let lane_kind = step.lane_kind(row);
            let end = lane.start_position + lane.tokens as u64;
            let emitted = match lane_kind {
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    usize::from(end == r.prompt_tokens as u64)
                }
                GraphKind::Decode | GraphKind::Resume => 1,
                GraphKind::Speculative => 3
                    .min(lane.tokens)
                    .min((r.max_new_tokens - r.generated_tokens) as usize),
                _ => 0,
            };
            if emitted > 0 {
                produced_output = true;
            }
            let consumed = if lane_kind == GraphKind::Speculative {
                r.consumed_tokens + emitted as u64
            } else if matches!(
                lane_kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
            ) {
                r.consumed_tokens
            } else {
                end
            };
            let generated = r.generated_tokens + emitted as u32;
            let mut record = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: consumed as i64,
                generated_tokens: generated as i64,
                token_id: if emitted > 0 { 42 } else { -1 },
                status: if emitted > 0 && generated == r.max_new_tokens {
                    2
                } else {
                    1
                },
                ..Default::default()
            };
            if step.kind == GraphKind::Speculative {
                let offered = lane.tokens.saturating_sub(1);
                let mut vector = crate::execution::TokenVector {
                    emitted_count: emitted as i64,
                    offered_drafts: offered as i64,
                    accepted_drafts: emitted.saturating_sub(1).min(offered) as i64,
                    verification_width: step.token_capacity as i64,
                    draft_cache_consumed: consumed as i64 - 1,
                    ..Default::default()
                };
                vector.tokens[..emitted].fill(42);
                record.vector = Some(vector);
            }
            records[lane.request.slot as usize] = record;
        }
        let mut timing = crate::execution::ExecutionTiming::default();
        if dur_ns > 0 {
            timing.gpu_ns[0] = Some(dur_ns);
        }
        scheduler.complete(fence, &records, timing).unwrap();
        if produced_output {
            for lane in &step.lanes {
                let _ = scheduler.published_output(lane.request, fence);
            }
        }
    }

    #[test]
    fn short_terminal_endpoint_evicts_older_non_root_endpoint_keeping_parent_anchor_intact() {
        let mut scheduler = super::super::tests::scheduler(2, 64, 3);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let doc_a = publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
        let reply_a = publish_test_checkpoint(
            &mut scheduler,
            Some(doc_a),
            101,
            640,
            RetentionRole::Endpoint,
        );
        // Match real completion recency refresh: terminal Endpoint and its direct parent Anchor
        // share the completion epoch so Endpoint ranks below Anchor at that epoch.
        let reply_epoch = scheduler
            .cache
            .checkpoint(reply_a)
            .unwrap()
            .retention_rank()
            .use_epoch;
        scheduler.cache.touch(doc_a, reply_epoch).unwrap();
        let doc_b = publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(544, 64);
        spec.prompt[..512].fill(202);
        spec.prompt[512..].fill(203);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(doc_b));
        {
            let req = scheduler.request_mut(handle).unwrap();
            // Marginal gain is 32 tokens, smaller than reply_a's 128-token delta; LRU among
            // non-root Endpoint leaves must still replace reply_a without touching doc_a.
            req.consumed_tokens = 544;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("older non-root endpoint leaf must remain LRU-evictable");
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
        assert_eq!(scheduler.take_evictions().len(), 1);
        assert!(scheduler.cache.checkpoint(reply_a).is_err());
        assert!(scheduler.cache.checkpoint(doc_a).is_ok());
        assert!(scheduler.cache.checkpoint(doc_b).is_ok());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn long_terminal_endpoint_evicts_smaller_older_anchor_leaf() {
        let mut scheduler = super::super::tests::scheduler(2, 64, 2);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let short_doc =
            publish_test_checkpoint(&mut scheduler, None, 101, 128, RetentionRole::Anchor);
        let active_doc =
            publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(512, 512);
        spec.prompt.fill(202);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(active_doc));
        {
            let req = scheduler.request_mut(handle).unwrap();
            // Marginal gain is 512 tokens >= short_doc's 128-token root anchor.
            req.consumed_tokens = 1024;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("terminal gain exceeding older anchor leaf must allow eviction");
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
        assert_eq!(scheduler.take_evictions().len(), 1);
        assert!(scheduler.cache.checkpoint(short_doc).is_err());
        assert!(scheduler.cache.checkpoint(active_doc).is_ok());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn multi_victim_terminal_capture_enforces_cumulative_protected_token_budget_atomically() {
        // Need 5 free pages for running decoder headroom; each anchor holds 3 pages (192 tokens),
        // so freeing enough pages requires evicting BOTH anchors (384 protected tokens total).
        let mut scheduler = super::super::tests::scheduler(3, 14, 3);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let anchor_0 =
            publish_test_checkpoint(&mut scheduler, None, 101, 192, RetentionRole::Anchor);
        let anchor_1 =
            publish_test_checkpoint(&mut scheduler, None, 202, 192, RetentionRole::Anchor);
        let active =
            publish_test_checkpoint(&mut scheduler, None, 303, 128, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);
        // 14 total pages - 3 - 3 - 2 = 6 free pages left.

        let mut growing = super::super::tests::spec(64, 400);
        growing.prompt.fill(404);
        growing.growable_output = true;
        let decoder = scheduler.admit(growing).unwrap();
        {
            let req = scheduler.request_mut(decoder).unwrap();
            req.phase = RequestPhase::Decode;
            // Needs 5 additional pages beyond its 2 reserved pages at decode_horizon=1.
            req.scheduled_consumed = 383;
        }
        assert_eq!(scheduler.decode_growth_pages(), 5);
        // Drain remaining free pages into the live request so 0 free pages remain before eviction.
        let mut spec = super::super::tests::spec(128, 256);
        spec.prompt.fill(303);
        spec.message_boundaries = vec![128];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(active));
        assert_eq!(scheduler.free_pages.len(), 0);

        // Epochs: anchor_0=1 (age 4 -> 192/5 = 38), anchor_1=2 (age 3 -> 192/4 = 48),
        // cumulative age-discounted protected cost = 86 tokens.
        // Gain = 64 tokens covers anchor_0 (38) but not both (86 > 64): must decline atomically.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 128 + 64;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }
        assert!(
            scheduler
                .allocate_terminal_capture(handle)
                .unwrap()
                .is_none()
        );
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 1);
        assert!(scheduler.take_evictions().is_empty());
        assert!(scheduler.cache.checkpoint(anchor_0).is_ok());
        assert!(scheduler.cache.checkpoint(anchor_1).is_ok());

        // Gain = 87 tokens: covers the cumulative age-discounted cost (192/5 + 192/4 = 86.4
        // tokens in prefill nanoseconds) and frees 6 >= 5 pages.
        scheduler.request_mut(handle).unwrap().consumed_tokens = 128 + 87;
        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("cumulative gain covering both anchors must succeed");
        assert_eq!(scheduler.take_evictions().len(), 2);
        assert!(scheduler.cache.checkpoint(anchor_0).is_err());
        assert!(scheduler.cache.checkpoint(anchor_1).is_err());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
        scheduler.cancel(decoder).unwrap();
    }

    #[test]
    fn compacted_root_endpoint_leaf_is_protected_by_its_full_token_span() {
        let mut scheduler = super::super::tests::scheduler(2, 64, 3);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let root_anchor =
            publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
        let child_endpoint = publish_test_checkpoint(
            &mut scheduler,
            Some(root_anchor),
            101,
            576,
            RetentionRole::Endpoint,
        );
        // Compact root_anchor into child_endpoint so child_endpoint becomes a root Endpoint leaf
        // owning all 576 tokens (9 pages).
        let retired = scheduler.cache.evict_checkpoint(root_anchor).unwrap();
        let update = scheduler.cache.advance_completed(scheduler.completed).unwrap();
        scheduler.apply_completion(update);
        assert_eq!(retired.heir, Some(child_endpoint));
        assert_eq!(
            scheduler.cache.checkpoint(child_endpoint).unwrap().parent(),
            None
        );

        let active_doc =
            publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        // Occupy the remaining free snapshot row with a pinned dummy checkpoint or reserve it.
        let held = scheduler.reserve_snapshot(0).unwrap();
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(512, 64);
        spec.prompt.fill(202);
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(active_doc));
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 512 + 64;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        assert!(
            scheduler
                .allocate_terminal_capture(handle)
                .unwrap()
                .is_none(),
            "short terminal endpoint must not evict a compacted root endpoint holding 576 tokens"
        );
        assert!(scheduler.cache.checkpoint(child_endpoint).is_ok());
        scheduler.release_snapshot(held);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn prompt_end_endpoint_respects_marginal_gain_and_decode_headroom() {
        // Part A: a 16-token prompt-end Endpoint past a 512-token Anchor must not evict
        // another resident 512-token Anchor leaf, while keeping the Anchor cut itself.
        let mut scheduler = super::super::tests::scheduler(2, 64, 2);
        linear_costs(&mut scheduler);
        let doc_a = publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
        let doc_b = publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(528, 16);
        spec.prompt.fill(303);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        let endpoints: Vec<_> = selected
            .cuts
            .iter()
            .map(|cut| (cut.endpoint, cut.role))
            .collect();
        assert_eq!(
            endpoints,
            vec![(512, RetentionRole::Anchor)],
            "16-token prompt-end endpoint must be skipped when only 512-token anchors can be evicted"
        );
        assert!(scheduler.cache.checkpoint(doc_a).is_ok());
        assert!(scheduler.cache.checkpoint(doc_b).is_ok());
        scheduler.cancel(handle).unwrap();

        // Part B: terminal capture preserves running decode headroom on aliased free rows.
        let mut s = super::super::tests::scheduler(2, 5, 1);
        s.share_snapshot_pages(&[4..5]).unwrap();
        let mut req_spec = super::super::tests::spec(64, 1);
        req_spec.message_boundaries = vec![32];
        let pending = s.admit(req_spec).unwrap();
        let mut growing = super::super::tests::spec(60, 400);
        growing.growable_output = true;
        let decoder = s.admit(growing).unwrap();
        {
            let req = s.request_mut(decoder).unwrap();
            req.phase = RequestPhase::Decode;
            req.scheduled_consumed = 127;
        }
        assert_eq!(s.decode_growth_pages(), 1);
        assert_eq!(s.available_snapshot(0), Some(SnapshotId(0)));
        assert!(s.available_snapshot(1).is_none());
        assert_eq!(s.allocate_terminal_capture(pending).unwrap(), None);
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        assert!(s.free_pages.contains(&PageId(4)));
        s.cancel(decoder).unwrap();
        let row = s.allocate_terminal_capture(pending).unwrap().unwrap();
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        s.release_snapshot(row);
        s.cancel(pending).unwrap();
    }

    #[test]
    fn uniform_prefill_catalog_skips_unmeasured_non_pricing_capacities() {
        // Natural-fit discovery leaves capacities below a full chunk unmeasured.
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1_000);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(
            !unknown,
            "uniform catalog must not fail on unmeasured non-pricing capacities"
        );
        assert_eq!(selected.initial_prefill_ns, Some(800_000));
    }

    #[test]
    fn span_shortened_chunk_prices_at_measured_capacities() {
        // The unmeasured 256 is skipped and the chunk is priced at 512.
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 200_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 200_000);
        let handle = scheduler.admit(super::super::tests::spec(700, 3)).unwrap();
        scheduler.set_prefill_spans(handle, &[200..600]).unwrap();
        let request = scheduler.request(handle).unwrap();
        let catalog = scheduler.prefill_catalog_costs(request);
        assert_eq!(
            RequestScheduler::interval_prefill_ns(request, &catalog, 0, 0, 700),
            Some(400_000)
        );
    }

    #[test]
    fn zero_snapshot_capacity_produces_no_cuts_and_never_splits_prefill() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 0);
        let mut spec = super::super::tests::spec(67, 2);
        spec.message_boundaries = vec![63];
        let handle = scheduler.admit(spec).unwrap();
        super::super::cost::ENTRY_LOOKUPS.set(0);
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(super::super::cost::ENTRY_LOOKUPS.get(), 0);
        assert!(!unknown);
        assert!(!budget);
        assert!(selected.cuts.is_empty());
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(handle).unwrap()),
            None
        );
        assert!(
            !scheduler.is_request_anchor_endpoint(scheduler.request(handle).unwrap(), 63),
            "zero snapshot capacity must disable anchor endpoint matching"
        );
        assert!(
            !scheduler.is_request_anchor_endpoint(scheduler.request(handle).unwrap(), 67),
            "zero snapshot capacity must disable fallback anchor endpoint matching"
        );

        let mut prefill_launches = 0usize;
        let mut snapshot_launches = 0usize;
        for step_idx in 1..=8u64 {
            let Some(plan) = scheduler.plan() else {
                break;
            };
            if plan.kind.is_prefill() {
                prefill_launches += 1;
                assert_eq!(plan.lanes[0].tokens, 67);
            } else if plan.kind == GraphKind::Snapshot {
                snapshot_launches += 1;
            }
            let fence = Fence(step_idx);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 1000);
            if scheduler.request(handle).unwrap().consumed_tokens >= 68 {
                break;
            }
        }
        assert_eq!(prefill_launches, 1);
        assert_eq!(snapshot_launches, 0);
        assert_eq!(scheduler.allocate_terminal_capture(handle).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 0);
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
    }

    #[test]
    fn zero_fraction_falls_back_to_prompt_end_when_interior_anchor_splits_prefill() {
        let template = super::super::tests::scheduler(1, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 16_384,
                pages: 8192,
                snapshots: 16,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let prefill_caps = [128usize, 1024, 4096, 10_240, 16_384];
        scheduler.prefill_graphs(&prefill_caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(1);
        for cap in [10_240usize, 16_384] {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("prefill{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 23_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 1024, 32_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 4096, 70_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 10_240, 165_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 16_384, 245_000_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 300_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        // Short prompt with interior message boundary 4 tokens before prompt end:
        // splitting at 63 would require two prefill128 launches, so fall back to 67.
        let mut short_spec = super::super::tests::spec(67, 2);
        short_spec.message_boundaries = vec![63];
        let short_handle = scheduler.admit(short_spec).unwrap();
        let (short_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(short_handle).unwrap());
        assert_eq!(short_sel.cuts.len(), 1);
        assert_eq!(short_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(short_sel.cuts[0].endpoint, 67);
        scheduler.cancel(short_handle).unwrap();

        // Long 124,610-token prompt with interior boundary 4 tokens before prompt end:
        // splitting at 124,606 would add a 9th launch (prefill128), so fall back to 124,610.
        let mut long_spec = super::super::tests::spec(124_610, 2);
        long_spec.message_boundaries = vec![124_606];
        let long_handle = scheduler.admit(long_spec).unwrap();
        let (long_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(long_handle).unwrap());
        assert_eq!(long_sel.cuts.len(), 1);
        assert_eq!(long_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(long_sel.cuts[0].endpoint, 124_610);
        scheduler.cancel(long_handle).unwrap();

        // Exact chunk-aligned interior boundary (7 * 16,384 = 114,688) has zero split cost
        // relative to 7 * prefill16384 + prefill10240, so the interior anchor is kept.
        let mut aligned_spec = super::super::tests::spec(124_610, 2);
        aligned_spec.message_boundaries = vec![114_688];
        let aligned_handle = scheduler.admit(aligned_spec).unwrap();
        let (aligned_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(aligned_handle).unwrap());
        assert_eq!(aligned_sel.cuts.len(), 1);
        assert_eq!(aligned_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(aligned_sel.cuts[0].endpoint, 114_688);
    }

    #[test]
    fn balanced_c16_short_prompts_skip_interior_anchor_tails_and_reach_full_batch() {
        let template = super::super::tests::scheduler(16, 128, 64);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 16,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 128,
                pages: 1024,
                snapshots: 64,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(16);
        let spec_dur_ns = |batch: usize| match batch {
            1 => 5_950_000,
            2 => 7_370_000,
            4 => 8_470_000,
            6 => 9_410_000,
            8 => 12_540_000,
            12 => 14_190_000,
            _ => 18_220_000,
        };
        for graph in &mut graphs {
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Prefill => 22_900_000,
                GraphKind::Decode => 5_500_000 + (graph.batch_capacity as u64) * 800_000,
                GraphKind::Speculative => spec_dur_ns(graph.batch_capacity),
                GraphKind::Snapshot => 300_000,
                GraphKind::Init => 50_000,
                _ => 500_000,
            };
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let mut handles = Vec::new();
        for i in 0..16usize {
            let prompt_len = 64 + i;
            let mut spec = super::super::tests::spec(prompt_len, 512);
            spec.prompt = (0..prompt_len).map(|t| (i * 1000 + t + 1) as u32).collect();
            spec.message_boundaries = vec![prompt_len - 4];
            handles.push(scheduler.admit(spec).unwrap());
        }

        let mut now_ns = 0u64;
        let mut prefill_launches = 0usize;
        let mut max_decode_batch = 0usize;
        let mut decode_steps = 0usize;
        let mut all_prefills_done_ns = 0u64;
        for step_idx in 1..=500u64 {
            scheduler.advance_to(now_ns).unwrap();
            let Some(plan) = scheduler.plan() else {
                break;
            };
            let dur_ns = match plan.kind {
                GraphKind::Prefill => {
                    prefill_launches += 1;
                    22_900_000
                }
                GraphKind::Speculative => {
                    decode_steps += 1;
                    max_decode_batch = max_decode_batch.max(plan.lanes.len());
                    spec_dur_ns(plan.batch_capacity)
                }
                GraphKind::Decode => {
                    decode_steps += 1;
                    max_decode_batch = max_decode_batch.max(plan.lanes.len());
                    5_500_000 + (plan.batch_capacity as u64) * 800_000
                }
                GraphKind::Snapshot => 300_000,
                GraphKind::Init => 50_000,
                _ => 500_000,
            };
            let fence = Fence(step_idx);
            scheduler.commit(&plan, fence).unwrap();
            now_ns += dur_ns;
            scheduler.advance_to(now_ns).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
            if prefill_launches == 16 && all_prefills_done_ns == 0 {
                all_prefills_done_ns = now_ns;
            }
            if max_decode_batch == 16 && decode_steps >= 4 {
                break;
            }
        }
        assert_eq!(
            prefill_launches, 16,
            "each of the 16 short prompts should complete prefill in one launch"
        );
        assert_eq!(
            max_decode_batch, 16,
            "balanced scheduler should converge all 16 prompts into a full B=16 decode batch (all_prefills_done_ms={:.1}, end_ms={:.1})",
            all_prefills_done_ns as f64 / 1e6,
            now_ns as f64 / 1e6,
        );
        assert!(
            all_prefills_done_ns <= 2_000_000_000,
            "16 single-launch short prefills should complete without anchor-tail starvation (took {:.1} ms)",
            all_prefills_done_ns as f64 / 1e6,
        );
    }

    #[test]
    fn zero_fraction_multi_chunk_fallback_captures_prompt_end_restores_and_promotes_on_reuse() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        let mut graphs = super::super::tests::duration_graphs(2);
        for graph in &mut graphs {
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Prefill => 20_000_000,
                GraphKind::Decode => 5_000_000,
                GraphKind::Speculative => 6_000_000,
                GraphKind::Snapshot => 300_000,
                GraphKind::Restore => 200_000,
                GraphKind::Init => 50_000,
                _ => 500_000,
            };
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        // Request 1: 1024-token prompt (two 512-token chunks) with an interior boundary at 200
        // inside the first chunk. Splitting at 200 would require 3 prefill launches instead of 2,
        // so chunk 1 must advance through 200 without splitting and chunk 2 must capture 1024.
        let prompt_tokens: Vec<u32> = (0..1024).map(|t| (t + 500) as u32).collect();
        let mut first_spec = super::super::tests::spec(1024, 16);
        first_spec.prompt = prompt_tokens.clone();
        first_spec.message_boundaries = vec![200];
        let first = scheduler.admit(first_spec).unwrap();

        let mut prefill_ranges = Vec::new();
        let mut snapshot_steps = 0usize;
        let mut fence_id = 0u64;
        while scheduler.request(first).unwrap().generated_tokens < 4 {
            let plan = scheduler.plan().expect("scheduler must make progress");
            if plan.kind.is_prefill() {
                prefill_ranges.push((
                    plan.lanes[0].start_position,
                    plan.lanes[0].start_position + plan.lanes[0].tokens as u64,
                ));
            } else if plan.kind == GraphKind::Snapshot {
                snapshot_steps += 1;
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 1_000_000);
        }
        assert_eq!(prefill_ranges, vec![(0, 512), (512, 1024)]);
        assert_eq!(snapshot_steps, 1);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        assert_eq!(scheduler.stats().checkpoint_endpoint_captures, 0);

        let req_history = scheduler.request(first).unwrap().history.clone();
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&req_history.key_at(200).unwrap())
                .is_none()
        );
        let fallback_id = scheduler
            .cache
            .ready_by_prefix(&req_history.key_at(1024).unwrap())
            .expect("multi-chunk fallback must publish prompt-end Anchor checkpoint");
        assert_eq!(
            scheduler
                .cache
                .checkpoint(fallback_id)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Anchor
        );
        scheduler.cancel(first).unwrap();

        // Request 2: repeat prompt with the same interior boundary (200) reuses the 1024-token
        // fallback via Restore and continues through Resume/Decode and Speculative rounds.
        let mut repeat_spec = super::super::tests::spec(1024, 16);
        repeat_spec.prompt = prompt_tokens.clone();
        repeat_spec.message_boundaries = vec![200];
        let repeat = scheduler.admit(repeat_spec).unwrap();
        assert_eq!(scheduler.request(repeat).unwrap().prefix, Some(fallback_id));
        assert_eq!(scheduler.request(repeat).unwrap().consumed_tokens, 1024);

        let mut saw_restore = false;
        let mut saw_speculative = false;
        while scheduler.request(repeat).unwrap().generated_tokens < 8 {
            let plan = scheduler.plan().expect("restored request must continue");
            if plan.kind == GraphKind::Restore {
                saw_restore = true;
            } else if plan.kind == GraphKind::Speculative {
                saw_speculative = true;
            }
            assert!(
                !plan.kind.is_prefill(),
                "full prompt-end fallback hit must not rerun prefill"
            );
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 1_000_000);
        }
        assert!(saw_restore);
        assert!(saw_speculative);
        scheduler.cancel(repeat).unwrap();

        // Also verify promote_request_anchor upgrades an Endpoint checkpoint at prompt end (1024)
        // to Anchor when reused under zero extra-work budget with a costly interior boundary (200).
        let endpoint_prompt: Vec<u32> = (0..1024).map(|t| (t + 9000) as u32).collect();
        let mut endpoint_history = PrefixHistory::new([9; 32]);
        endpoint_history.append(&endpoint_prompt, &[]).unwrap();
        let snap = scheduler.reserve_snapshot(0).unwrap();
        let pages = (0..16)
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let endpoint_id = scheduler
            .cache
            .publish_with_retention(
                &endpoint_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 1024,
                    tail_pages: pages,
                    snapshot: StateSnapshot {
                        id: snap,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mut promote_spec = super::super::tests::spec(1024, 8);
        promote_spec.prompt = endpoint_prompt;
        promote_spec.message_boundaries = vec![200];
        let promoted_handle = scheduler.admit(promote_spec).unwrap();
        let promoted_epoch = scheduler
            .request(promoted_handle)
            .unwrap()
            .checkpoints
            .demand_epoch;
        let restore_plan = scheduler.plan().unwrap();
        assert_eq!(restore_plan.kind, GraphKind::Restore);
        fence_id += 1;
        scheduler.commit(&restore_plan, Fence(fence_id)).unwrap();
        assert_eq!(
            scheduler
                .cache
                .checkpoint(endpoint_id)
                .unwrap()
                .retention_rank(),
            RetentionRank {
                use_epoch: promoted_epoch,
                role: RetentionRole::Anchor,
                consumed_tokens: 1024,
            }
        );
    }

    #[test]
    fn zero_fraction_aligned_interior_anchor_and_mixed_prefill_preserve_exact_contracts() {
        // Part A: chunk-aligned interior boundary (512 in a 1024-token prompt) captures 512 once
        // and does not add a second Anchor at 1024 on chunk 2 under upward GPU EWMA drift.
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut aligned_spec = super::super::tests::spec(1024, 4);
        aligned_spec.message_boundaries = vec![512];
        let aligned = scheduler.admit(aligned_spec).unwrap();
        let mut fence_id = 0u64;
        while scheduler.request(aligned).unwrap().generated_tokens < 2 {
            let plan = scheduler.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            let dur_ns = if plan.kind.is_prefill() { 515_000 } else { 1_000 };
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
        }
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 0);
        let aligned_history = scheduler.request(aligned).unwrap().history.clone();
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&aligned_history.key_at(512).unwrap())
                .is_some()
        );
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&aligned_history.key_at(1024).unwrap())
                .is_none()
        );
        scheduler.cancel(aligned).unwrap();

        // Part B: nonzero fraction budgets interior anchor splits against the extra-work
        // allowance. Splitting 1024 at 200 on [128, 256, 512] adds 128_000 ns (+12.5%): 0.05
        // (51_200 ns) falls back to 1024, while 0.15 (153_600 ns) keeps 200 and accounts for
        // its 128_000 ns split cost.
        let mut nonzero_scheduler = super::super::tests::scheduler(2, 128, 16);
        nonzero_scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        linear_costs(&mut nonzero_scheduler);
        nonzero_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let mut nonzero_spec = super::super::tests::spec(1024, 4);
        nonzero_spec.prompt.fill(77);
        nonzero_spec.message_boundaries = vec![200];
        let nonzero = nonzero_scheduler.admit(nonzero_spec.clone()).unwrap();
        let (over_budget_sel, _, _) =
            nonzero_scheduler.checkpoint_selection(nonzero_scheduler.request(nonzero).unwrap());
        assert_eq!(over_budget_sel.cuts.len(), 1);
        assert_eq!(over_budget_sel.cuts[0].endpoint, 1024);
        assert_eq!(over_budget_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(over_budget_sel.cuts[0].split_ns, 0);
        assert_eq!(over_budget_sel.reserved_ns, 0);
        nonzero_scheduler.cancel(nonzero).unwrap();

        nonzero_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.15,
                ..Default::default()
            })
            .unwrap();
        let in_budget = nonzero_scheduler.admit(nonzero_spec).unwrap();
        let (in_budget_sel, _, _) =
            nonzero_scheduler.checkpoint_selection(nonzero_scheduler.request(in_budget).unwrap());
        assert_eq!(in_budget_sel.cuts[0].endpoint, 200);
        assert_eq!(in_budget_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(in_budget_sel.cuts[0].split_ns, 128_000);
        assert_eq!(in_budget_sel.reserved_ns, 128_000 + 1);
        nonzero_scheduler.cancel(in_budget).unwrap();

        // Part C: zero fraction with an active decoder and Mixed prefill catalog preserves
        // the prompt-end fallback (1024) after crossing interior boundary 200.
        let mut mixed_scheduler = super::super::tests::scheduler(2, 128, 16);
        mixed_scheduler.mixed_graphs(&[(2, 1, 512)]).unwrap();
        let mut mixed_graphs = super::super::tests::duration_graphs(2);
        for g in &mut mixed_graphs {
            if g.estimated_duration_ns == 0 {
                g.estimated_duration_ns = 10_000;
            }
        }
        mixed_graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: "mixed_b2_p512".into(),
            kind: GraphKind::Mixed,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 512,
            estimated_duration_ns: 1_000,
            input_bindings: vec![],
        });
        mixed_scheduler
            .measured_graph_durations(&mixed_graphs)
            .unwrap();
        mixed_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut dec_spec = super::super::tests::spec(64, 32);
        dec_spec.prompt.fill(88);
        let decoder = mixed_scheduler.admit(dec_spec).unwrap();
        fence_id = 0;
        while mixed_scheduler.request(decoder).unwrap().phase != RequestPhase::Decode {
            let plan = mixed_scheduler.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed_scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed_scheduler, &plan, fence, 1_000);
        }
        let mut mixed_prompt_spec = super::super::tests::spec(1024, 4);
        mixed_prompt_spec.prompt = (0..1024).map(|t| (t + 3000) as u32).collect();
        mixed_prompt_spec.message_boundaries = vec![200];
        let mixed_req = mixed_scheduler.admit(mixed_prompt_spec).unwrap();
        let mut saw_mixed = false;
        while mixed_scheduler.request(mixed_req).unwrap().generated_tokens < 2 {
            let plan = mixed_scheduler.plan().unwrap();
            if plan.kind == GraphKind::Mixed {
                saw_mixed = true;
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed_scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed_scheduler, &plan, fence, 1_000);
        }
        assert!(saw_mixed);
        let mixed_history = mixed_scheduler.request(mixed_req).unwrap().history.clone();
        assert!(
            mixed_scheduler
                .cache
                .ready_by_prefix(&mixed_history.key_at(1024).unwrap())
                .is_some(),
            "mixed/partial prefill must preserve zero-budget prompt-end fallback capture"
        );
    }

    #[test]
    fn zero_fraction_ewma_drift_and_mixed_alignment_shift_never_duplicate_or_falsify_anchor() {
        // (a) Upward EWMA drift after selecting aligned interior Anchor (512 in 1024) must not
        // emit a second Anchor at 1024 on chunk 2.
        let mut upward = super::super::tests::scheduler(1, 128, 16);
        upward.prefill_graphs(&[512]).unwrap();
        let mut upward_graphs = super::super::tests::duration_graphs(1);
        upward_graphs.retain(|g| g.kind != GraphKind::Prefill || g.token_capacity == 512);
        upward.measured_graph_durations(&upward_graphs).unwrap();
        measure(&mut upward, GraphKind::Prefill, 512, 512_000);
        measure(&mut upward, GraphKind::Snapshot, 1, 1_000);
        upward
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut upward_spec = super::super::tests::spec(1024, 2);
        upward_spec.message_boundaries = vec![512];
        let upward_req = upward.admit(upward_spec).unwrap();
        let mut fence_id = 0u64;
        while upward.request(upward_req).unwrap().generated_tokens < 2 {
            let plan = upward.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            upward.commit(&plan, fence).unwrap();
            let dur_ns = if plan.kind.is_prefill() { 515_000 } else { 1_000 };
            complete_test_step(&mut upward, &plan, fence, dur_ns);
        }
        assert_eq!(upward.stats().checkpoint_anchor_captures, 1);
        assert_eq!(upward.stats().snapshot_publications, 1);
        let upward_history = upward.request(upward_req).unwrap().history.clone();
        assert!(
            upward
                .cache
                .ready_by_prefix(&upward_history.key_at(512).unwrap())
                .is_some()
        );
        assert!(
            upward
                .cache
                .ready_by_prefix(&upward_history.key_at(1024).unwrap())
                .is_none()
        );

        // (b) Downward EWMA drift relative to latched initial_prefill_ns must not falsely
        // classify a costly 3-launch split (0..200..1024 on [512]) as zero-cost.
        let mut downward = super::super::tests::scheduler(1, 128, 16);
        downward.prefill_graphs(&[512]).unwrap();
        let mut downward_graphs = super::super::tests::duration_graphs(1);
        downward_graphs.retain(|g| g.kind != GraphKind::Prefill || g.token_capacity == 512);
        downward.measured_graph_durations(&downward_graphs).unwrap();
        measure(&mut downward, GraphKind::Prefill, 512, 600_000);
        measure(&mut downward, GraphKind::Snapshot, 1, 1_000);
        downward
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut downward_spec = super::super::tests::spec(1024, 2);
        downward_spec.message_boundaries = vec![200];
        let downward_req = downward.admit(downward_spec.clone()).unwrap();
        let (latched, _, _) =
            downward.checkpoint_selection(downward.request(downward_req).unwrap());
        assert_eq!(latched.initial_prefill_ns, Some(1_200_000));
        downward.request_mut(downward_req).unwrap().checkpoints = latched;
        // Drop live Prefill(512) cost so 3 * 300_000 = 900_000 < old initial_prefill_ns (1_200_000),
        // while live whole (2 * 300_000 = 600_000) is still cheaper than splitting (900_000).
        measure(&mut downward, GraphKind::Prefill, 512, 300_000);
        let mut downward_prefills = Vec::new();
        fence_id = 0;
        while downward.request(downward_req).unwrap().generated_tokens < 2 {
            let plan = downward.plan().unwrap();
            if plan.kind.is_prefill() {
                downward_prefills.push((
                    plan.lanes[0].start_position,
                    plan.lanes[0].start_position + plan.lanes[0].tokens as u64,
                ));
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            downward.commit(&plan, fence).unwrap();
            complete_test_step(&mut downward, &plan, fence, 300_000);
        }
        assert_eq!(downward_prefills, vec![(0, 512), (512, 1024)]);
        assert_eq!(downward.stats().checkpoint_anchor_captures, 1);
        let downward_history = downward.request(downward_req).unwrap().history.clone();
        assert!(
            downward
                .cache
                .ready_by_prefix(&downward_history.key_at(200).unwrap())
                .is_none()
        );
        assert!(
            downward
                .cache
                .ready_by_prefix(&downward_history.key_at(1024).unwrap())
                .is_some()
        );

        // (c) Mixed(256) shifting chunk alignment so 256..768..1024 becomes zero-cost captures
        // 768 once and does not emit a second Anchor at 1024 when chunk 3 reaches start = 768.
        let mut mixed = super::super::tests::scheduler(2, 128, 16);
        mixed.prefill_graphs(&[128, 512]).unwrap();
        mixed.mixed_graphs(&[(2, 1, 256)]).unwrap();
        let mut mixed_graphs = super::super::tests::duration_graphs(2);
        mixed_graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        for g in &mut mixed_graphs {
            g.estimated_duration_ns = match (g.kind, g.token_capacity) {
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
        }
        mixed_graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: "mixed_b2_p256".into(),
            kind: GraphKind::Mixed,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 256,
            estimated_duration_ns: 210_000,
            input_bindings: vec![],
        });
        mixed.measured_graph_durations(&mixed_graphs).unwrap();
        mixed
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut dec_spec = super::super::tests::spec(64, 32);
        dec_spec.prompt.fill(55);
        let decoder = mixed.admit(dec_spec).unwrap();
        fence_id = 0;
        while mixed.request(decoder).unwrap().phase != RequestPhase::Decode {
            let plan = mixed.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed, &plan, fence, 0);
        }
        let anchor_before = mixed.stats().checkpoint_anchor_captures;
        let mut shift_spec = super::super::tests::spec(1024, 2);
        shift_spec.prompt = (0..1024).map(|t| (t + 5000) as u32).collect();
        shift_spec.message_boundaries = vec![768];
        let shift_req = mixed.admit(shift_spec).unwrap();
        let mut saw_mixed_256 = false;
        while mixed.request(shift_req).unwrap().generated_tokens < 2 {
            let plan = mixed.plan().unwrap();
            if plan.kind == GraphKind::Mixed {
                saw_mixed_256 = true;
            }
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed, &plan, fence, dur_ns);
            if saw_mixed_256 && mixed.request(decoder).is_ok() {
                let _ = mixed.cancel(decoder);
            }
        }
        assert!(saw_mixed_256);
        assert_eq!(mixed.stats().checkpoint_anchor_captures - anchor_before, 1);
        let shift_history = mixed.request(shift_req).unwrap().history.clone();
        let id_768 = mixed
            .cache
            .ready_by_prefix(&shift_history.key_at(768).unwrap())
            .expect("Mixed-aligned interior boundary 768 must be published once as Anchor");
        assert_eq!(
            mixed.cache.checkpoint(id_768).unwrap().retention_rank().role,
            RetentionRole::Anchor
        );
        assert!(
            mixed
                .cache
                .ready_by_prefix(&shift_history.key_at(1024).unwrap())
                .is_none(),
            "chunk 3 after Mixed-aligned 768 capture must not publish a second Anchor at 1024"
        );
    }

    #[test]
    fn zero_fraction_partial_prefix_hit_and_preemption_preserve_single_anchor_contract() {
        // (d) Partial prefix hit (baseline_start = 88, raw_anchor = 600, prompt = 1024) on
        // prefill_catalog = [128, 512] makes 88..600..1024 zero-cost (512 + 424 vs 936), so
        // only 600 is an anchor endpoint—never 1024—across selection, promote, and inbound.
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 512]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 150_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let prefix_88 =
            publish_test_checkpoint(&mut scheduler, None, 310, 88, RetentionRole::Endpoint);
        let mut partial_spec = super::super::tests::spec(1024, 2);
        partial_spec.prompt[..88].fill(310);
        for (idx, tok) in partial_spec.prompt[88..].iter_mut().enumerate() {
            *tok = (4000 + idx) as u32;
        }
        partial_spec.message_boundaries = vec![600];
        let partial_req = scheduler.admit(partial_spec.clone()).unwrap();
        assert_eq!(scheduler.request(partial_req).unwrap().prefix, Some(prefix_88));
        assert!(scheduler.is_request_anchor_endpoint(scheduler.request(partial_req).unwrap(), 600));
        assert!(
            !scheduler.is_request_anchor_endpoint(scheduler.request(partial_req).unwrap(), 1024),
            "partial prefix hit making 600 zero-cost must not also treat 1024 as an anchor"
        );
        // Publish a concurrent Endpoint at 1024 after admission and verify commit/promote does
        // not upgrade 1024 to Anchor while prefill captures 600 as Anchor.
        let history_1024 = scheduler.request(partial_req).unwrap().history.clone();
        let snap_1024 = scheduler.reserve_snapshot(0).unwrap();
        let pages_1024 = (0..(1024 / 64 - 88 / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let endpoint_1024 = scheduler
            .cache
            .publish_with_retention(
                &history_1024,
                &Publication {
                    parent: Some(prefix_88),
                    consumed_tokens: 1024,
                    tail_pages: pages_1024,
                    snapshot: StateSnapshot {
                        id: snap_1024,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mut fence_id = 0u64;
        while scheduler.request(partial_req).unwrap().generated_tokens < 2 {
            let plan = scheduler.plan().unwrap();
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
        }
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        assert_eq!(
            scheduler
                .cache
                .checkpoint(endpoint_1024)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Endpoint,
            "promote_request_anchor must keep 1024 at Endpoint when 600 is the zero-cost anchor"
        );
        let id_600 = scheduler
            .cache
            .ready_by_prefix(&history_1024.key_at(600).unwrap())
            .expect("partial prefix hit must publish 600 as Anchor");
        assert_eq!(
            scheduler.cache.checkpoint(id_600).unwrap().retention_rank().role,
            RetentionRole::Anchor
        );
        scheduler.cancel(partial_req).unwrap();

        // Also check Selene inbound restore at 1024 above resident 128 (raw_anchor = 640,
        // 128..640..1024 = 512 + 384 is zero-cost): inbound 1024 must stay Endpoint.
        let prefix_128 =
            publish_test_checkpoint(&mut scheduler, None, 510, 128, RetentionRole::Endpoint);
        let mut inbound_spec = super::super::tests::spec(1024, 2);
        inbound_spec.prompt[..128].fill(510);
        for (idx, tok) in inbound_spec.prompt[128..].iter_mut().enumerate() {
            *tok = (7000 + idx) as u32;
        }
        inbound_spec.message_boundaries = vec![640];
        let plan_in = scheduler.plan_admission(&inbound_spec).unwrap();
        assert_eq!(plan_in.lookup.checkpoint, Some(prefix_128));
        let key_in = plan_in.history.key_at(1024).unwrap();
        let admitted_in = scheduler
            .admit_planned(
                inbound_spec,
                plan_in,
                Some(InboundRequest {
                    key: key_in,
                    consumed_tokens: 1024,
                    pages: (1024 - 128) / 64,
                }),
            )
            .unwrap();
        assert!(admitted_in.ticket.is_some());
        assert!(scheduler.finish_inbound(key_in, true).unwrap().is_empty());
        let restored_in = scheduler.cache.ready_by_prefix(&key_in).unwrap();
        assert_eq!(
            scheduler
                .cache
                .checkpoint(restored_in)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Endpoint
        );
        scheduler.cancel(admitted_in.handle).unwrap();

        // (e) Preemption/readmission (clear_reservations) preserves the latched zero-budget
        // anchor decision in both fallback (200 -> 1024) and Mixed-aligned (768 -> 768) cases.
        let mut preempt_sched = super::super::tests::scheduler(2, 128, 16);
        preempt_sched.prefill_graphs(&[128, 512]).unwrap();
        preempt_sched.mixed_graphs(&[(2, 1, 256)]).unwrap();
        let mut preempt_graphs = super::super::tests::duration_graphs(2);
        preempt_graphs
            .retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        for g in &mut preempt_graphs {
            g.estimated_duration_ns = match (g.kind, g.token_capacity) {
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
        }
        preempt_graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: "mixed_b2_p256".into(),
            kind: GraphKind::Mixed,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 256,
            estimated_duration_ns: 210_000,
            input_bindings: vec![],
        });
        preempt_sched
            .measured_graph_durations(&preempt_graphs)
            .unwrap();
        preempt_sched
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        // Subcase (e1): fallback (200 -> 1024) latched on chunk 1 survives clear_reservations()
        // when readmitted onto an intermediate Endpoint checkpoint at 320 (> raw_anchor 200).
        let mut fb_spec = super::super::tests::spec(1024, 2);
        fb_spec.prompt[..320].fill(610);
        for (idx, tok) in fb_spec.prompt[320..].iter_mut().enumerate() {
            *tok = (8000 + idx) as u32;
        }
        fb_spec.message_boundaries = vec![200];
        let fb_first = preempt_sched.admit(fb_spec.clone()).unwrap();
        fence_id = 0;
        while preempt_sched.request(fb_first).unwrap().consumed_tokens < 512 {
            let plan = preempt_sched.plan().unwrap();
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, dur_ns);
        }
        assert!(preempt_sched.request(fb_first).unwrap().consumed_tokens >= 512);
        let saved_fb_accounting = preempt_sched.request(fb_first).unwrap().checkpoint_accounting();
        preempt_sched.cancel(fb_first).unwrap();
        let _mid_320 =
            publish_test_checkpoint(&mut preempt_sched, None, 610, 320, RetentionRole::Endpoint);
        let fb_plan = preempt_sched.plan_admission(&fb_spec).unwrap();
        let fb_readmitted = preempt_sched
            .admit_planned_with_checkpoint_accounting(
                fb_spec,
                fb_plan,
                None,
                Some(saved_fb_accounting),
            )
            .unwrap()
            .handle;
        assert_eq!(
            preempt_sched.request(fb_readmitted).unwrap().consumed_tokens,
            320
        );
        while preempt_sched.request(fb_readmitted).unwrap().generated_tokens < 2 {
            let plan = preempt_sched.plan().unwrap();
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, dur_ns);
        }
        let fb_history = preempt_sched
            .request(fb_readmitted)
            .unwrap()
            .history
            .clone();
        assert!(
            preempt_sched
                .cache
                .ready_by_prefix(&fb_history.key_at(1024).unwrap())
                .is_some(),
            "readmitted request must retain latched (200 -> 1024) fallback across clear_reservations"
        );
        preempt_sched.cancel(fb_readmitted).unwrap();

        // Subcase (e2): Mixed-aligned (768 -> 768) latched on chunk 2 survives clear_reservations()
        // when readmitted onto a child Endpoint checkpoint at 832 (> raw_anchor 768).
        let mut dec_spec = super::super::tests::spec(64, 32);
        dec_spec.prompt.fill(620);
        let dec = preempt_sched.admit(dec_spec).unwrap();
        while preempt_sched.request(dec).unwrap().phase != RequestPhase::Decode {
            let plan = preempt_sched.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, 0);
        }
        let mut mx_spec = super::super::tests::spec(1024, 2);
        for (idx, tok) in mx_spec.prompt.iter_mut().enumerate() {
            *tok = (9500 + idx) as u32;
        }
        mx_spec.message_boundaries = vec![768];
        let mx_first = preempt_sched.admit(mx_spec.clone()).unwrap();
        let mut cancelled_dec = false;
        while preempt_sched.request(mx_first).unwrap().prefix_tokens < 768 {
            let plan = preempt_sched.plan().unwrap();
            let was_mixed = plan.kind == GraphKind::Mixed;
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, dur_ns);
            if was_mixed && !cancelled_dec {
                preempt_sched.cancel(dec).unwrap();
                cancelled_dec = true;
            }
        }
        assert!(cancelled_dec);
        let anchors_after_768 = preempt_sched.stats().checkpoint_anchor_captures;
        let saved_mx_accounting = preempt_sched.request(mx_first).unwrap().checkpoint_accounting();
        let mx_history = preempt_sched.request(mx_first).unwrap().history.clone();
        let id_768 = preempt_sched
            .cache
            .ready_by_prefix(&mx_history.key_at(768).unwrap())
            .unwrap();
        preempt_sched.cancel(mx_first).unwrap();
        let snap_832 = preempt_sched.reserve_snapshot(0).unwrap();
        let page_832 = vec![preempt_sched.free_pages.pop_first().unwrap()];
        let _id_832 = preempt_sched
            .cache
            .publish_with_retention(
                &mx_history,
                &Publication {
                    parent: Some(id_768),
                    consumed_tokens: 832,
                    tail_pages: page_832,
                    snapshot: StateSnapshot {
                        id: snap_832,
                        consumed_tokens: 832,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mx_plan = preempt_sched.plan_admission(&mx_spec).unwrap();
        let mx_readmitted = preempt_sched
            .admit_planned_with_checkpoint_accounting(
                mx_spec,
                mx_plan,
                None,
                Some(saved_mx_accounting),
            )
            .unwrap()
            .handle;
        assert_eq!(
            preempt_sched.request(mx_readmitted).unwrap().consumed_tokens,
            832
        );
        while preempt_sched.request(mx_readmitted).unwrap().generated_tokens < 2 {
            let plan = preempt_sched.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, 150_000);
        }
        assert_eq!(
            preempt_sched.stats().checkpoint_anchor_captures,
            anchors_after_768,
            "readmitted request must retain latched (768 -> 768) decision without capturing 1024"
        );
        assert!(
            preempt_sched
                .cache
                .ready_by_prefix(&mx_history.key_at(1024).unwrap())
                .is_none()
        );
    }

    #[test]
    fn zero_fraction_skips_optional_candidate_pricing_and_work_budget_skip_counters() {
        let template = super::super::tests::scheduler(1, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                snapshots: 16,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(1);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(150_000, 1);
        spec.message_boundaries = (150..150_000).step_by(150).collect();
        let handle = scheduler.admit(spec).unwrap();
        STRIDE_RUNS.set(0);
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        let runs = STRIDE_RUNS.get();
        assert!(!unknown);
        assert!(!budget);
        assert_eq!(selected.cuts.len(), 1);
        assert_eq!(selected.cuts[0].endpoint, 150_000);
        assert!(
            runs <= 4,
            "zero-fraction selection must price only baseline + anchor split, not 999 optional cuts (got {runs} stride runs)"
        );

        // Advance one prefill chunk and commit to verify stats stay at zero work_budget skips.
        let init = scheduler.plan().unwrap();
        scheduler.commit(&init, Fence(1)).unwrap();
        complete_test_step(&mut scheduler, &init, Fence(1), 1_000);
        let chunk = scheduler.plan().unwrap();
        assert!(chunk.kind.is_prefill());
        scheduler.commit(&chunk, Fence(2)).unwrap();
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 0);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
    }

    #[test]
    fn zero_fraction_grown_prompt_readmission_does_not_split_at_stale_prompt_end() {
        // Reproduces real preemption/readmission where park() appends generated tokens to
        // prompt_tokens (1024 -> 1124) while message_boundaries ([200]) stays unchanged:
        // a latched (200, 1024, 1024) fallback must not split 512..1124 at obsolete 1024.
        let template = super::super::tests::scheduler(2, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                prefill_chunk_size: 1024,
                pages: 128,
                snapshots: 16,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        scheduler.prefill_graphs(&[128, 512, 1024]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.retain(|g| {
            g.kind != GraphKind::Prefill || [128, 512, 1024].contains(&g.token_capacity)
        });
        if !graphs
            .iter()
            .any(|g| g.kind == GraphKind::Prefill && g.token_capacity == 1024)
        {
            let mut g1024 = graphs
                .iter()
                .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 512)
                .cloned()
                .unwrap();
            g1024.name = "prefill-1024".to_string();
            g1024.token_capacity = 1024;
            graphs.push(g1024);
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 150_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Prefill, 1024, 500_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 10_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let base_prompt: Vec<u32> = (0..1024).map(|i| (8000 + i) as u32).collect();
        let mut initial_spec = super::super::tests::spec(1024, 128);
        initial_spec.prompt = base_prompt.clone();
        initial_spec.message_boundaries = vec![200];
        let handle = scheduler.admit(initial_spec).unwrap();
        let (initial_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            initial_sel.budgeted_anchor,
            Some((200, 1024, 1024)),
            "initial zero-budget selection should latch (raw_anchor=200, prompt=1024, chosen=1024)"
        );
        scheduler.cancel(handle).unwrap();

        // Resident prefix at 512 while 1024/1124 checkpoints are absent/evicted.
        let mut prefix_history = PrefixHistory::new([9; 32]);
        prefix_history.append(&base_prompt[..512], &[]).unwrap();
        let snap_512 = scheduler.reserve_snapshot(0).unwrap();
        let pages_512 = (0..(512 / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let prefix_512 = scheduler
            .cache
            .publish_with_retention(
                &prefix_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 512,
                    tail_pages: pages_512,
                    snapshot: StateSnapshot {
                        id: snap_512,
                        consumed_tokens: 512,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();

        // Simulate park() readmission after decoding 100 tokens: prompt_tokens grows 1024 -> 1124,
        // message_boundaries stays [200], and CheckpointAccounting carries the old latch across
        // clear_reservations().
        let mut grown_prompt = base_prompt.clone();
        let grown_spec_prompt_1024 = base_prompt;
        grown_prompt.extend((0..100).map(|i| (20_000 + i) as u32));
        let grown_prompt_copy = grown_prompt.clone();
        let mut grown_spec = super::super::tests::spec(1124, 28);
        grown_spec.prompt = grown_prompt;
        grown_spec.message_boundaries = vec![200];
        let plan = scheduler.plan_admission(&grown_spec).unwrap();
        assert_eq!(plan.lookup.checkpoint, Some(prefix_512));
        let readmitted = scheduler
            .admit_planned_with_checkpoint_accounting(
                grown_spec,
                plan,
                None,
                Some(initial_sel.clone()),
            )
            .unwrap()
            .handle;
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(readmitted).unwrap()),
            None,
            "grown post-decode prompt must not split 512..1124 at obsolete pre-preemption prompt end 1024"
        );

        let restore = scheduler.plan().unwrap();
        assert_eq!(restore.kind, GraphKind::Restore);
        scheduler.commit(&restore, Fence(1)).unwrap();
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(readmitted).unwrap()),
            None,
            "Restore commit must not fabricate a budgeted_anchor latch at 1124 before prefill completes"
        );
        complete_test_step(&mut scheduler, &restore, Fence(1), 10_000);

        let prefill = scheduler.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        assert_eq!(prefill.token_capacity, 1024);
        assert_eq!(
            prefill.lanes[0].tokens,
            1124 - 512,
            "512..1124 must finish in a single unsplit Prefill(1024) launch"
        );
        scheduler.commit(&prefill, Fence(2)).unwrap();
        assert!(
            scheduler.request(readmitted).unwrap().checkpoint_capture.is_none(),
            "grown-prompt readmission prefill must not arm a duplicate Anchor capture at mid-generation 1124"
        );
        complete_test_step(&mut scheduler, &prefill, Fence(2), 500_000);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 0);
        let grown_history = scheduler.request(readmitted).unwrap().history.clone();
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&grown_history.key_at(1124).unwrap())
                .is_none(),
            "mid-generation preemption point 1124 must not be published as an Anchor"
        );
        scheduler.cancel(readmitted).unwrap();

        // Also cover the normal case where the original fallback Anchor at 1024 is still resident
        // on readmission (prefix = 1024, prompt_tokens = 1124): Restore must refresh 1024 without
        // fabricating a duplicate Anchor at 1124 on the 1024..1124 prefill tail.
        let mut anchor_history = PrefixHistory::new([9; 32]);
        anchor_history.append(&grown_spec_prompt_1024, &[]).unwrap();
        let snap_1024 = scheduler.reserve_snapshot(0).unwrap();
        let pages_1024 = (0..((1024 - 512) / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let anchor_1024 = scheduler
            .cache
            .publish_with_retention(
                &anchor_history,
                &Publication {
                    parent: Some(prefix_512),
                    consumed_tokens: 1024,
                    tail_pages: pages_1024,
                    snapshot: StateSnapshot {
                        id: snap_1024,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(2),
                },
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();
        let mut grown_spec_1024 = super::super::tests::spec(1124, 28);
        grown_spec_1024.prompt = grown_prompt_copy;
        grown_spec_1024.message_boundaries = vec![200];
        let plan_1024 = scheduler.plan_admission(&grown_spec_1024).unwrap();
        assert_eq!(plan_1024.lookup.checkpoint, Some(anchor_1024));
        let readmitted_1024 = scheduler
            .admit_planned_with_checkpoint_accounting(
                grown_spec_1024,
                plan_1024,
                None,
                Some(initial_sel),
            )
            .unwrap()
            .handle;
        let restore2 = scheduler.plan().unwrap();
        assert_eq!(restore2.kind, GraphKind::Restore);
        scheduler.commit(&restore2, Fence(3)).unwrap();
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(readmitted_1024).unwrap()),
            None,
            "Restore on resident 1024 Anchor must not fabricate a 1124 cut on grown prompt"
        );
        complete_test_step(&mut scheduler, &restore2, Fence(3), 10_000);
        let tail_prefill = scheduler.plan().unwrap();
        assert_eq!(tail_prefill.kind, GraphKind::Prefill);
        assert_eq!(tail_prefill.lanes[0].tokens, 1124 - 1024);
        scheduler.commit(&tail_prefill, Fence(4)).unwrap();
        assert!(
            scheduler
                .request(readmitted_1024)
                .unwrap()
                .checkpoint_capture
                .is_none(),
            "1024..1124 tail prefill must not arm a duplicate Anchor capture at 1124"
        );
        complete_test_step(&mut scheduler, &tail_prefill, Fence(4), 150_000);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 0);
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&grown_history.key_at(1124).unwrap())
                .is_none()
        );
        scheduler.cancel(readmitted_1024).unwrap();
    }

    #[test]
    fn zero_fraction_full_prompt_cache_hit_refreshes_anchor_with_system_parent_and_latches() {
        // Covers two fixes for full-prompt GPU cache hits under fraction == 0.0:
        // 1. A cached 1024-token Anchor whose cache parent is a 128-token system-prompt
        //    checkpoint (where 128..640..1024 = 512 + 384 looks zero-cost while 640 is absent)
        //    still refreshes demand_epoch on 1024 instead of returning non-existent 640.
        // 2. promote_request_anchor latches budgeted_anchor on the first step so subsequent
        //    decode steps do zero catalog allocations / interval_prefill_ns calls (STRIDE_RUNS == 0).
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 512]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 150_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 10_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let prefix_128 =
            publish_test_checkpoint(&mut scheduler, None, 610, 128, RetentionRole::Endpoint);
        let mut prompt: Vec<u32> = vec![610; 128];
        prompt.extend((128..1024).map(|i| (30_000 + i) as u32));
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&prompt, &[]).unwrap();
        let snap_1024 = scheduler.reserve_snapshot(0).unwrap();
        let pages_1024 = (0..((1024 - 128) / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let anchor_1024 = scheduler
            .cache
            .publish_with_retention(
                &history,
                &Publication {
                    parent: Some(prefix_128),
                    consumed_tokens: 1024,
                    tail_pages: pages_1024,
                    snapshot: StateSnapshot {
                        id: snap_1024,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();

        let mut spec = super::super::tests::spec(1024, 4);
        spec.prompt = prompt;
        spec.message_boundaries = vec![640];
        let handle = scheduler.admit(spec).unwrap();
        let epoch = scheduler.request(handle).unwrap().checkpoints.demand_epoch;
        assert!(epoch > 1);
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(anchor_1024));
        assert_eq!(
            scheduler.request_anchor_endpoint(scheduler.request(handle).unwrap()),
            Some(1024),
            "cached Anchor at 1024 must stay the anchor even when its 128-token parent makes 128..640..1024 zero-cost"
        );

        let restore = scheduler.plan().unwrap();
        assert_eq!(restore.kind, GraphKind::Restore);
        scheduler.commit(&restore, Fence(1)).unwrap();
        assert_eq!(
            scheduler
                .cache
                .checkpoint(anchor_1024)
                .unwrap()
                .retention_rank(),
            RetentionRank {
                use_epoch: epoch,
                role: RetentionRole::Anchor,
                consumed_tokens: 1024,
            },
            "Restore commit must refresh demand_epoch on the resident 1024 fallback Anchor"
        );
        assert_eq!(
            scheduler
                .request(handle)
                .unwrap()
                .checkpoints
                .budgeted_anchor,
            Some((640, 1024, 1024)),
            "promote_request_anchor must latch budgeted_anchor on full-prompt cache hits"
        );
        complete_test_step(&mut scheduler, &restore, Fence(1), 10_000);

        // Subsequent Resume and Decode steps must hit the latch in O(1) without calling
        // interval_prefill_ns.
        STRIDE_RUNS.set(0);
        COVER_DP_SOLVES.set(0);
        let resume = scheduler.plan().unwrap();
        assert_eq!(resume.kind, GraphKind::Resume);
        scheduler.commit(&resume, Fence(2)).unwrap();
        complete_test_step(&mut scheduler, &resume, Fence(2), 10_000);
        let dec1 = scheduler.plan().unwrap();
        assert_eq!(dec1.kind, GraphKind::Decode);
        scheduler.commit(&dec1, Fence(3)).unwrap();
        assert_eq!(
            STRIDE_RUNS.get() + COVER_DP_SOLVES.get(),
            0,
            "latched full-prompt cache hit must not re-price prefill intervals on Resume/Decode steps"
        );
        complete_test_step(&mut scheduler, &dec1, Fence(3), 10_000);
        scheduler.cancel(handle).unwrap();

        // Also directly exercise the pricing-bypass latch on a full-prompt Endpoint cache hit
        // where raw_anchor = 512 (zero-cost from 0, absent from cache) keeps 1024 at Endpoint so
        // the early RetentionRole::Anchor shortcut does not apply: Restore prices once and latches
        // (512, 1024, 512), then subsequent Resume/Decode steps run with STRIDE_RUNS == 0.
        let ep_prompt: Vec<u32> = (0..1024).map(|i| (40_000 + i) as u32).collect();
        let mut ep_history = PrefixHistory::new([9; 32]);
        ep_history.append(&ep_prompt, &[]).unwrap();
        let snap_ep = scheduler.reserve_snapshot(0).unwrap();
        let pages_ep = (0..(1024 / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let endpoint_1024 = scheduler
            .cache
            .publish_with_retention(
                &ep_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 1024,
                    tail_pages: pages_ep,
                    snapshot: StateSnapshot {
                        id: snap_ep,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mut ep_spec = super::super::tests::spec(1024, 4);
        ep_spec.prompt = ep_prompt;
        ep_spec.message_boundaries = vec![512];
        let ep_handle = scheduler.admit(ep_spec).unwrap();
        assert_eq!(scheduler.request(ep_handle).unwrap().prefix, Some(endpoint_1024));
        STRIDE_RUNS.set(0);
        COVER_DP_SOLVES.set(0);
        let ep_restore = scheduler.plan().unwrap();
        assert_eq!(ep_restore.kind, GraphKind::Restore);
        scheduler.commit(&ep_restore, Fence(4)).unwrap();
        assert!(
            STRIDE_RUNS.get() + COVER_DP_SOLVES.get() > 0,
            "first Restore commit on full-prompt Endpoint hit should price once before latching"
        );
        assert_eq!(
            scheduler
                .cache
                .checkpoint(endpoint_1024)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Endpoint
        );
        assert_eq!(
            scheduler
                .request(ep_handle)
                .unwrap()
                .checkpoints
                .budgeted_anchor,
            Some((512, 1024, 512))
        );
        complete_test_step(&mut scheduler, &ep_restore, Fence(4), 10_000);

        STRIDE_RUNS.set(0);
        COVER_DP_SOLVES.set(0);
        let ep_resume = scheduler.plan().unwrap();
        assert_eq!(ep_resume.kind, GraphKind::Resume);
        scheduler.commit(&ep_resume, Fence(5)).unwrap();
        complete_test_step(&mut scheduler, &ep_resume, Fence(5), 10_000);
        let ep_dec = scheduler.plan().unwrap();
        assert_eq!(ep_dec.kind, GraphKind::Decode);
        scheduler.commit(&ep_dec, Fence(6)).unwrap();
        assert_eq!(
            STRIDE_RUNS.get() + COVER_DP_SOLVES.get(),
            0,
            "latched full-prompt Endpoint hit must bypass interval_prefill_ns on Resume/Decode steps"
        );
        scheduler.cancel(ep_handle).unwrap();
    }

    #[test]
    fn default_fraction_budgets_interior_anchor_splits_and_preserves_prefix_and_terminal_capture() {
        // SM120-like prefill catalog: fixed weight-read floor makes splitting a 453-token
        // turn at raw_anchor=450 add 18 ms (+62%), while splitting a 32K cold prompt at
        // raw_anchor=31_997 adds 18 ms (+4.0% <= 5%).
        let template = super::super::tests::scheduler(2, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 65_536,
                prefill_chunk_size: 16_384,
                pages: 4096,
                snapshots: 16,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let caps = [128usize, 512, 1024, 2048, 4096, 8192, 16_384];
        scheduler.prefill_graphs(&caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(4);
        graphs.retain(|g| g.kind != GraphKind::Prefill || caps.contains(&g.token_capacity));
        for cap in [16_384usize] {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("prefill{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 18_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 29_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 1024, 39_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 2048, 52_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 4096, 83_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 8192, 135_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 16_384, 225_000_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 4_500_000);
        // Default checkpoint_extra_work_fraction is 0.05.
        assert_eq!(scheduler.policy.checkpoint_extra_work_fraction, 0.05);

        // Case 1: 453-token turn with raw_anchor=450 (+18 ms > 1.45 ms) falls back to 453,
        // runs in a single prefill launch, captures 453 as Anchor, and still allows terminal capture.
        let mut short_spec = super::super::tests::spec(453, 8);
        short_spec.prompt = (1..=453u32).collect();
        short_spec.message_boundaries = vec![450];
        let short = scheduler.admit(short_spec.clone()).unwrap();
        let (short_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(short).unwrap());
        assert_eq!(short_sel.cuts.len(), 1);
        assert_eq!(short_sel.cuts[0].endpoint, 453);
        assert_eq!(short_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(short_sel.cuts[0].split_ns, 0);
        assert_eq!(short_sel.reserved_ns, 0);

        let mut fence_id = 0u64;
        let mut prefills = 0usize;
        while scheduler.request(short).unwrap().generated_tokens < 4 {
            let plan = scheduler.plan().unwrap();
            if plan.kind.is_prefill() {
                prefills += 1;
                assert_eq!(plan.lanes[0].tokens, 453);
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            let dur = match plan.kind {
                GraphKind::Prefill => 29_000_000,
                GraphKind::Snapshot => 4_500_000,
                GraphKind::Decode => 30_000_000,
                _ => 50_000,
            };
            complete_test_step(&mut scheduler, &plan, fence, dur);
        }
        assert_eq!(prefills, 1);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        let short_hist = scheduler.request(short).unwrap().history.clone();
        assert!(scheduler.cache.ready_by_prefix(&short_hist.key_at(450).unwrap()).is_none());
        assert!(scheduler.cache.ready_by_prefix(&short_hist.key_at(453).unwrap()).is_some());
        // Productive decode (3 steps * 30 ms = 90 ms; total allowance = 0.05 * 119 ms = 5.95 ms >= 4.5 ms)
        // funds terminal capture cleanly under default 0.05.
        let terminal_row = scheduler.allocate_terminal_capture(short).unwrap();
        assert!(terminal_row.is_some(), "terminal capture must remain funded under default 0.05");
        scheduler.release_snapshot(terminal_row.unwrap());
        scheduler.cancel(short).unwrap();

        // Turn 2 matching Turn 1's 453-token prompt hits Anchor(453) and latches O(1).
        let turn2 = scheduler.admit(short_spec).unwrap();
        assert_eq!(scheduler.request(turn2).unwrap().admission_reused_tokens, 453);
        let restore = scheduler.plan().unwrap();
        assert_eq!(restore.kind, GraphKind::Restore);
        fence_id += 1;
        scheduler.commit(&restore, Fence(fence_id)).unwrap();
        assert_eq!(
            scheduler.request(turn2).unwrap().checkpoints.budgeted_anchor,
            Some((450, 453, 453))
        );
        complete_test_step(&mut scheduler, &restore, Fence(fence_id), 200_000);
        STRIDE_RUNS.set(0);
        COVER_DP_SOLVES.set(0);
        let resume = scheduler.plan().unwrap();
        assert_eq!(resume.kind, GraphKind::Resume);
        fence_id += 1;
        scheduler.commit(&resume, Fence(fence_id)).unwrap();
        assert_eq!(STRIDE_RUNS.get() + COVER_DP_SOLVES.get(), 0);
        scheduler.cancel(turn2).unwrap();

        // Case 2: 6,144-token prompt (4096 + 2048 = 135 ms) with aligned shared system prefix at
        // 4,096 and unaligned raw_anchor=6,141: 6,141 (+18 ms > 6.75 ms) falls back to 6,144,
        // while aligned earlier message boundary 4,096 (0 split + 4.5 ms copy <= 6.75 ms) is still
        // captured as Message.
        let mut med_spec = super::super::tests::spec(6144, 4);
        med_spec.prompt = (10_000..16_144u32).collect();
        med_spec.message_boundaries = vec![4096, 6141];
        let med = scheduler.admit(med_spec).unwrap();
        let (med_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(med).unwrap());
        let med_cuts: Vec<_> = med_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            med_cuts,
            vec![(4096, RetentionRole::Message), (6144, RetentionRole::Anchor)],
            "earlier aligned system-prompt cut must survive interior anchor fallback"
        );
        scheduler.cancel(med).unwrap();

        // Case 3: 32,000-token cold prompt (2 * 16,384 = 450 ms, 5% = 22.5 ms) with
        // raw_anchor=31,997 (+18 ms <= 22.5 ms): retains 31,997 as Anchor and accounts its
        // 18 ms split in reserved_ns so total extra work stays within 5%.
        let mut long_spec = super::super::tests::spec(32_000, 4);
        long_spec.prompt = (20_000..52_000u32).collect();
        long_spec.message_boundaries = vec![16_384, 31_997];
        let long = scheduler.admit(long_spec).unwrap();
        let (long_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(long).unwrap());
        assert_eq!(long_sel.initial_prefill_ns, Some(450_000_000));
        let anchor_cut = long_sel
            .cuts
            .iter()
            .find(|c| c.role == RetentionRole::Anchor)
            .unwrap();
        assert_eq!(anchor_cut.endpoint, 31_997);
        assert_eq!(anchor_cut.split_ns, 18_000_000);
        // 16_384 adds 0 split + 4.5 ms copy => 18 ms + 4.5 ms = 22.5 ms == exact 5% budget!
        let endpoints: Vec<_> = long_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            endpoints,
            vec![(16_384, RetentionRole::Message), (31_997, RetentionRole::Anchor)]
        );
        assert_eq!(long_sel.reserved_ns, 22_500_000);
        scheduler.cancel(long).unwrap();
    }

    #[test]
    fn default_fraction_anchor_guard_revocation_preserves_charged_anchor_split() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.5,
                ..Default::default()
            })
            .unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1);
        // Boundaries [768, 896]: anchor 896 has DP split_ns=100 (400 + 100 - 400), message 768
        // has DP split_ns=10 (310 + 100 - 400) + copy=1, prompt end 1024 is excluded by setting
        // fraction so only 896+768 fit (allowance=111 -> 0.279).
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.279,
                ..Default::default()
            })
            .unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![768, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            sel.cuts.iter().map(|c| (c.endpoint, c.role, c.split_ns)).collect::<Vec<_>>(),
            vec![(768, RetentionRole::Message, 10), (896, RetentionRole::Anchor, 100)]
        );
        assert_eq!(sel.reserved_ns, 111);

        // Execute through 768 (which commits Message(768), spends split=10 + copy=1, and reserves
        // anchor_guard).
        let mut fence_id = 0u64;
        while scheduler.request(handle).unwrap().prefix_tokens < 768 {
            let plan = scheduler.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 200);
        }
        assert!(scheduler.request(handle).unwrap().anchor_guard.is_some());
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 11);
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.reserved_ns, 100);

        // Revoke the anchor guard under memory pressure: the remaining Anchor(896) must keep its
        // charged split_ns=100 rather than re-pricing 768..1024 as 90 ns.
        assert!(scheduler.revoke_unused_anchor_guards());
        assert!(scheduler.request(handle).unwrap().anchor_guard.is_none());
        let (after_revoke, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            after_revoke.cuts.iter().map(|c| (c.endpoint, c.role, c.split_ns)).collect::<Vec<_>>(),
            vec![(896, RetentionRole::Anchor, 100)]
        );
        assert_eq!(after_revoke.reserved_ns, 100);

        // Finish prefill through 896: total extra_spent_ns = 11 (at 768) + 100 (split at 896).
        let prefill_896 = scheduler.plan().unwrap();
        assert_eq!(prefill_896.kind, GraphKind::Prefill);
        assert_eq!(prefill_896.lanes[0].tokens, 128);
        fence_id += 1;
        scheduler.commit(&prefill_896, Fence(fence_id)).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 111);
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.reserved_ns, 0);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn default_fraction_c16_short_prompts_skip_interior_anchor_tails_and_reach_full_batch() {
        let template = super::super::tests::scheduler(16, 128, 32);
        let mut scheduler = RequestScheduler::new(
            [12; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 16,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 1024,
                pages: 1024,
                snapshots: 32,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        scheduler.prefill_graphs(&[128, 512, 1024]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(16);
        graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512, 1024].contains(&g.token_capacity));
        for graph in &mut graphs {
            graph.estimated_duration_ns = match (graph.kind, graph.token_capacity) {
                (GraphKind::Prefill, 128) => 18_000_000,
                (GraphKind::Prefill, 512) => 29_000_000,
                (GraphKind::Prefill, 1024) => 39_000_000,
                (GraphKind::Decode, _) => 5_500_000 + (graph.batch_capacity as u64) * 800_000,
                (GraphKind::Speculative, _) => 6_000_000 + (graph.batch_capacity as u64) * 700_000,
                (GraphKind::Snapshot, _) => 300_000,
                (GraphKind::Init, _) => 50_000,
                _ => 500_000,
            };
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();
        assert_eq!(scheduler.policy.checkpoint_extra_work_fraction, 0.05);

        let mut handles = Vec::new();
        for i in 0..16usize {
            let prompt_len = 450 + i;
            let mut spec = super::super::tests::spec(prompt_len, 256);
            spec.prompt = (0..prompt_len).map(|t| (i * 1000 + t + 1) as u32).collect();
            spec.message_boundaries = vec![prompt_len - 3];
            handles.push(scheduler.admit(spec).unwrap());
        }

        let mut now_ns = 0u64;
        let mut prefill_launches = 0usize;
        let mut max_decode_batch = 0usize;
        let mut decode_steps = 0usize;
        for step_idx in 1..=500u64 {
            scheduler.advance_to(now_ns).unwrap();
            let Some(plan) = scheduler.plan() else {
                break;
            };
            let dur_ns = plan.estimated_duration_ns();
            if plan.kind.is_prefill() {
                prefill_launches += 1;
            } else if matches!(plan.kind, GraphKind::Decode | GraphKind::Speculative) {
                decode_steps += 1;
                max_decode_batch = max_decode_batch.max(plan.lanes.len());
            }
            let fence = Fence(step_idx);
            scheduler.commit(&plan, fence).unwrap();
            now_ns += dur_ns;
            scheduler.advance_to(now_ns).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
            if max_decode_batch == 16 && decode_steps >= 4 {
                break;
            }
        }
        assert_eq!(
            prefill_launches, 16,
            "default 0.05 fraction must complete 16 short prompts in 16 single-launch prefills"
        );
        assert_eq!(max_decode_batch, 16);
        assert!(
            scheduler.allocate_terminal_capture(handles[0]).unwrap().is_some(),
            "terminal capture must stay available under default 0.05"
        );
    }

    #[test]
    fn anchor_only_multi_chunk_prefill_preserves_split_cost_and_budget() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        // Keep 256 + 128 (195 ns) strictly cheaper than padded 512 (200 ns) so cheapest-cover
        // prefill genuinely splits 0..896 as 512 -> 256 -> 128 while Anchor(896) still consumes
        // 75 of the 76 ns budget and blocks Endpoint(1024)'s 5 ns copy.
        for (tokens, nanos) in [(128, 80), (256, 115), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.19,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![896];
        let handle = scheduler.admit(spec).unwrap();

        let whole_ns = 400u64;
        let budget = allowance(whole_ns, 0.19);
        assert_eq!(budget, 76);

        let (initial_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            initial_sel
                .cuts
                .iter()
                .map(|c| (c.endpoint, c.role, c.split_ns))
                .collect::<Vec<_>>(),
            vec![(896, RetentionRole::Anchor, 75)]
        );
        assert_eq!(initial_sel.reserved_ns, 75);
        assert_eq!(initial_sel.extra_spent_ns, 0);

        let mut fence_id = 0u64;
        let mut actual_prefill_ns = 0u64;
        let mut actual_optional_copy_ns = 0u64;
        let mut snapshot_endpoints = Vec::new();
        let mut checked_intermediate_768 = false;

        for _ in 0..32 {
            let req = scheduler.request(handle).unwrap();
            if req.consumed_tokens == 768 && req.phase == RequestPhase::Prefill {
                assert!(req.anchor_guard.is_none());
                assert_eq!(req.checkpoints.extra_spent_ns, 0);
                let (mid_sel, _, _) = scheduler.checkpoint_selection(req);
                assert_eq!(
                    mid_sel
                        .cuts
                        .iter()
                        .map(|c| (c.endpoint, c.role, c.split_ns))
                        .collect::<Vec<_>>(),
                    vec![(896, RetentionRole::Anchor, 75)],
                    "intermediate chunk 512..768 must preserve Anchor(896) split_ns=75 without admitting Endpoint(1024)"
                );
                assert_eq!(mid_sel.reserved_ns, 75);
                checked_intermediate_768 = true;
            }
            let plan = scheduler.plan().unwrap();
            if matches!(plan.kind, GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume) {
                break;
            }
            let dur = match (plan.kind, plan.token_capacity) {
                (GraphKind::Prefill, 128) => {
                    actual_prefill_ns += 80;
                    80
                }
                (GraphKind::Prefill, 256) => {
                    actual_prefill_ns += 115;
                    115
                }
                (GraphKind::Prefill, 512) => {
                    actual_prefill_ns += 200;
                    200
                }
                (GraphKind::Snapshot, 1) => {
                    let ep = scheduler.request(handle).unwrap().consumed_tokens as usize;
                    snapshot_endpoints.push(ep);
                    if ep != 896 {
                        actual_optional_copy_ns += 5;
                    }
                    5
                }
                _ => 1,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur);
        }

        assert!(
            checked_intermediate_768,
            "multi-chunk prefill must visit intermediate cursor 768 before Anchor(896)"
        );
        assert_eq!(
            snapshot_endpoints,
            vec![896],
            "Endpoint(1024) must not be erroneously admitted when Anchor(896) already consumes 75 of 76 ns"
        );
        let actual_extra_ns = actual_prefill_ns.saturating_sub(whole_ns) + actual_optional_copy_ns;
        let final_req = scheduler.request(handle).unwrap();
        assert_eq!(actual_extra_ns, 75);
        assert_eq!(
            final_req.checkpoints.extra_spent_ns, actual_extra_ns,
            "recorded extra_spent_ns must equal actual extra GPU work"
        );
        assert!(
            actual_extra_ns <= budget,
            "actual extra GPU work {actual_extra_ns} must stay within allowance {budget}"
        );
        assert_eq!(final_req.checkpoints.reserved_ns, 0);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn zero_split_interior_anchor_retained_when_extra_spent_exceeds_available() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 50);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.5,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![256, 512];
        let handle = scheduler.admit(spec).unwrap();

        // Advance through Message(256), spending split_ns=20 + copy_ns=50 = 70 ns.
        let mut fence_id = 0u64;
        while scheduler.request(handle).unwrap().prefix_tokens < 256 {
            let plan = scheduler.plan().unwrap();
            let dur = match (plan.kind, plan.token_capacity) {
                (GraphKind::Prefill, 128) => 100,
                (GraphKind::Prefill, 256) => 110,
                (GraphKind::Prefill, 512) => 200,
                (GraphKind::Snapshot, 1) => 50,
                _ => 1,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur);
        }
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 70);

        // Lower fraction so available (allowance(400, 0.05) = 20) < extra_spent_ns (70), and clear
        // reservations/guard so checkpoint_selection_uncached re-evaluates raw_anchor=512.
        // From start=256 to 1024, whole=256+512=310 and 256..512 + 512..1024 = 110+200 = 310 (split_ns == 0).
        scheduler.policy.checkpoint_extra_work_fraction = 0.05;
        let req_mut = scheduler.request_mut(handle).unwrap();
        req_mut.anchor_guard = None;
        req_mut.checkpoints.clear_reservations();

        let (sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            sel.cuts
                .iter()
                .map(|c| (c.endpoint, c.role, c.split_ns))
                .collect::<Vec<_>>(),
            vec![(512, RetentionRole::Anchor, 0)],
            "zero-cost interior anchor must be retained even when extra_spent_ns > available"
        );
        assert_eq!(sel.reserved_ns, 0);
        assert_eq!(sel.budgeted_anchor, Some((512, 1024, 512)));
        assert_eq!(
            scheduler.request_anchor_endpoint(scheduler.request(handle).unwrap()),
            Some(512)
        );
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn request_anchor_endpoint_matches_selection_with_spent_budget_and_no_latch() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.30,
                ..Default::default()
            })
            .unwrap();

        // Prompt 0..1024 with interior boundary 896:
        // whole = 200 + 200 = 400 ns (allowance at 0.30 = 120 ns),
        // DP split_ns = (200 + 200) + 100 - 400 = 100 ns.
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![896];
        let handle = scheduler.admit(spec).unwrap();

        // (a) extra_spent_ns = 21 pushes 21 + 100 = 121 > 120 without a matching latch:
        // both request_anchor_endpoint and checkpoint_selection must fall back to 1024.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(400);
            req.checkpoints.extra_spent_ns = 21;
            req.checkpoints.budgeted_anchor = None;
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(1024));

        // (b) Stale latch (mismatched prompt length) with extra_spent_ns > 0 must also agree.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.budgeted_anchor = Some((896, 960, 896));
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(1024));

        // (c) Smaller initial_prefill_ns = 300 (allowance = 90 < 110) with zero extra_spent_ns:
        // both sites must use initial_prefill_ns rather than whole = 400 and fall back to 1024.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(300);
            req.checkpoints.extra_spent_ns = 0;
            req.checkpoints.budgeted_anchor = None;
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(1024));

        // (d) Fitting spent budget (10 + 110 = 120 <= 120) without a latch retains 896 on both.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(400);
            req.checkpoints.extra_spent_ns = 10;
            req.checkpoints.budgeted_anchor = None;
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 896);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(896));
        scheduler.cancel(handle).unwrap();

        // (e) Zero-split interior boundary (512 in 1024, split_ns == 0) remains retained even
        // when extra_spent_ns exceeds allowance and no budgeted_anchor latch exists.
        let mut zero_split_spec = super::super::tests::spec(1024, 3);
        zero_split_spec.message_boundaries = vec![512];
        let zero_handle = scheduler.admit(zero_split_spec).unwrap();
        {
            let req = scheduler.request_mut(zero_handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(400);
            req.checkpoints.extra_spent_ns = 1_000;
            req.checkpoints.budgeted_anchor = None;
        }
        let zero_req = scheduler.request(zero_handle).unwrap();
        let (zero_sel, _, _) = scheduler.checkpoint_selection(zero_req);
        assert_eq!(zero_sel.cuts[0].endpoint, 512);
        assert_eq!(scheduler.request_anchor_endpoint(zero_req), Some(512));
        scheduler.cancel(zero_handle).unwrap();
    }

    #[test]
    fn preserved_message_anchor_retains_interior_boundary_and_respects_zero_fraction() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();

        // Prompt 0..1024 with interior boundary 896:
        // whole = 200 + 200 = 400 ns (allowance at 0.05 = 20 ns),
        // split_ns = (200 + 110 + 100) + 100 - 400 = 110 ns > 20 ns.
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![896];
        spec.preserve_message_anchor = true;
        let handle = scheduler.admit(spec).unwrap();

        // Nonzero fraction retains raw_anchor without charging split_ns or setting budgeted_anchor,
        // and omits the prompt-end Endpoint capture at prompt_tokens (unreusable stripped suffix).
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts.len(), 1);
        assert_eq!(sel.cuts[0].endpoint, 896);
        assert_eq!(sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(sel.cuts[0].split_ns, 0);
        assert_eq!(sel.reserved_ns, 0);
        assert_eq!(sel.budgeted_anchor, None);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(896));

        // Even after reaching raw_anchor, no prompt-end Endpoint cut is emitted and terminal
        // capture at consumed_tokens == prompt_tokens is skipped (while post-decode EOS still captures).
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 896;
            req.scheduled_consumed = 896;
        }
        let (sel_after_anchor, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(sel_after_anchor.cuts.is_empty());
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 1024;
            req.scheduled_consumed = 1024;
        }
        assert_eq!(scheduler.allocate_terminal_capture(handle).unwrap(), None);
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 1026;
            req.scheduled_consumed = 1026;
        }
        assert!(scheduler.allocate_terminal_capture(handle).unwrap().is_some());
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 0;
            req.scheduled_consumed = 0;
            req.checkpoints.cuts.clear();
            req.checkpoints.reserved_ns = 0;
            req.checkpoints.extra_spent_ns = 0;
        }

        // Even with a stale fallback latch and exhausted extra_spent_ns, both paths agree on 896
        // and checkpoint_selection clears budgeted_anchor.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.extra_spent_ns = 1_000;
            req.checkpoints.budgeted_anchor = Some((896, 1024, 1024));
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 896);
        assert_eq!(sel.cuts[0].split_ns, 0);
        assert_eq!(sel.budgeted_anchor, None);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(896));

        scheduler.cancel(handle).unwrap();

        // Zero fraction strictly enforces zero-split fallback even when preserve_message_anchor is true.
        let mut zero_scheduler = super::super::tests::scheduler(2, 128, 16);
        zero_scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut zero_scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut zero_scheduler, GraphKind::Snapshot, 1, 5);
        zero_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut zero_spec = super::super::tests::spec(1024, 3);
        zero_spec.message_boundaries = vec![896];
        zero_spec.preserve_message_anchor = true;
        let zero_handle = zero_scheduler.admit(zero_spec).unwrap();
        let zero_req = zero_scheduler.request(zero_handle).unwrap();
        let (sel, _, _) = zero_scheduler.checkpoint_selection(zero_req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(zero_scheduler.request_anchor_endpoint(zero_req), Some(1024));
        zero_scheduler.cancel(zero_handle).unwrap();

        // Non-preserved interior anchors that fit the extra-work budget still retain Endpoint at prompt_tokens.
        let mut non_pres_spec = super::super::tests::spec(1024, 3);
        non_pres_spec.message_boundaries = vec![512];
        non_pres_spec.preserve_message_anchor = false;
        let non_pres_handle = scheduler.admit(non_pres_spec).unwrap();
        let non_pres_req = scheduler.request(non_pres_handle).unwrap();
        let (sel_np, _, _) = scheduler.checkpoint_selection(non_pres_req);
        assert_eq!(sel_np.cuts.len(), 2);
        assert_eq!(
            (sel_np.cuts[0].endpoint, sel_np.cuts[0].role),
            (512, RetentionRole::Anchor)
        );
        assert_eq!(
            (sel_np.cuts[1].endpoint, sel_np.cuts[1].role),
            (1024, RetentionRole::Endpoint)
        );
        scheduler.cancel(non_pres_handle).unwrap();
    }

    #[test]
    fn non_preserved_continuation_with_reused_prefix_still_budgets_interior_anchor() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();

        // Publish a reusable 512-token prefix checkpoint so Turn 2 enters with admission_reused_tokens == 512.
        let prefix_tokens: Vec<u32> = (0..512).map(|i| (i % 100) as u32 + 1).collect();
        let mut turn1_spec = super::super::tests::spec(512, 3);
        turn1_spec.prompt = prefix_tokens.clone();
        let turn1 = scheduler.admit(turn1_spec).unwrap();
        let mut fence = 1u64;
        while scheduler.request(turn1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50);
            fence += 1;
        }
        scheduler.cancel(turn1).unwrap();

        // Turn 2 extends the cached 512-token prefix to 1024 tokens with interior boundary 896.
        // Uncached interval 512..1024: whole = 200 ns (allowance at 0.05 = 10 ns),
        // split_ns = (110 + 100) + 100 - 200 = 110 ns > 10 ns.
        let mut turn2_prompt = prefix_tokens;
        turn2_prompt.extend((512..1024).map(|i| (i % 100) as u32 + 1));

        let mut non_preserved = super::super::tests::spec(1024, 3);
        non_preserved.prompt = turn2_prompt.clone();
        non_preserved.message_boundaries = vec![896];
        non_preserved.preserve_message_anchor = false;
        let h_non = scheduler.admit(non_preserved).unwrap();
        let req_non = scheduler.request(h_non).unwrap();
        assert_eq!(req_non.admission_reused_tokens, 512);
        let (sel_non, _, _) = scheduler.checkpoint_selection(req_non);
        assert_eq!(sel_non.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req_non), Some(1024));
        scheduler.cancel(h_non).unwrap();

        let mut preserved = super::super::tests::spec(1024, 3);
        preserved.prompt = turn2_prompt;
        preserved.message_boundaries = vec![896];
        preserved.preserve_message_anchor = true;
        let h_pres = scheduler.admit(preserved).unwrap();
        let req_pres = scheduler.request(h_pres).unwrap();
        assert_eq!(req_pres.admission_reused_tokens, 512);
        let (sel_pres, _, _) = scheduler.checkpoint_selection(req_pres);
        assert_eq!(sel_pres.cuts[0].endpoint, 896);
        assert_eq!(sel_pres.cuts[0].split_ns, 0);
        assert_eq!(scheduler.request_anchor_endpoint(req_pres), Some(896));
        scheduler.cancel(h_pres).unwrap();
    }

    #[test]
    fn defer_uneconomical_anchor_defers_small_cached_delta_and_cuts_past_breakeven() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 80_000_000), (256, 115_000_000), (512, 180_000_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 2_000_000);

        let prefix_tokens: Vec<u32> = (0..512).map(|i| (i % 100) as u32 + 1).collect();
        let mut turn1 = super::super::tests::spec(512, 3);
        turn1.prompt = prefix_tokens.clone();
        let h1 = scheduler.admit(turn1).unwrap();
        let mut fence = 1u64;
        while scheduler.request(h1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), if step.kind.is_prefill() { 180_000_000 } else { 2_000_000 });
            fence += 1;
        }
        scheduler.cancel(h1).unwrap();

        // Small cached delta (100 tokens, interior anchor at 592): whole = 80 ms, before = 80 ms,
        // after = 80 ms => split_ns = 80 ms > marginal_saved (0 ms), so deferral latches prompt end.
        let mut small_prompt = prefix_tokens.clone();
        small_prompt.extend((512..612).map(|i| (i % 100) as u32 + 1));
        let mut small = super::super::tests::spec(612, 3);
        small.prompt = small_prompt;
        small.message_boundaries = vec![592];
        small.preserve_message_anchor = true;
        let h_small = scheduler.admit(small).unwrap();
        scheduler.set_defer_uneconomical_anchor(h_small).unwrap();
        let (sel_small, _, _) = scheduler.checkpoint_selection(scheduler.request(h_small).unwrap());
        assert_eq!(sel_small.cuts[0].endpoint, 612);
        assert_eq!(sel_small.budgeted_anchor, Some((592, 612, 612)));
        scheduler.cancel(h_small).unwrap();

        // Large cached delta (400 tokens, interior anchor at 892): whole = 180 ms, before = 180 ms,
        // after = 80 ms => marginal_saved (100 ms) >= split_ns + copy_ns (82 ms), so it cuts at 892.
        let mut large_prompt = prefix_tokens;
        large_prompt.extend((512..912).map(|i| (i % 100) as u32 + 1));
        let mut large = super::super::tests::spec(912, 3);
        large.prompt = large_prompt;
        large.message_boundaries = vec![892];
        large.preserve_message_anchor = true;
        let h_large = scheduler.admit(large).unwrap();
        scheduler.set_defer_uneconomical_anchor(h_large).unwrap();
        let (sel_large, _, _) = scheduler.checkpoint_selection(scheduler.request(h_large).unwrap());
        assert_eq!(sel_large.cuts[0].endpoint, 892);
        assert_eq!(sel_large.budgeted_anchor, Some((892, 912, 892)));
        scheduler.cancel(h_large).unwrap();
    }

    #[test]
    fn defer_uneconomical_anchor_retains_deferred_prompt_end_across_multi_chunk_prefill() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 80_000_000), (256, 115_000_000), (512, 180_000_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 2_000_000);

        let prefix_tokens: Vec<u32> = (0..512).map(|i| (i % 100) as u32 + 1).collect();
        let mut turn1 = super::super::tests::spec(512, 3);
        turn1.prompt = prefix_tokens.clone();
        let h1 = scheduler.admit(turn1).unwrap();
        let mut fence = 1u64;
        while scheduler.request(h1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(
                &mut scheduler,
                &step,
                Fence(fence),
                if step.kind.is_prefill() { 180_000_000 } else { 2_000_000 },
            );
            fence += 1;
        }
        scheduler.cancel(h1).unwrap();

        // Cached continuation with raw_anchor=600, prompt_tokens=1150:
        // whole = 260 ms, before = 80 ms, after = 260 ms => split_ns = 80 ms, marginal = 0 ms,
        // so chunk 0 defers the anchor to 1150 and advances past 600 to 1024.
        let mut prompt = prefix_tokens;
        prompt.extend((512..1150).map(|i| (i % 100) as u32 + 1));
        let mut spec = super::super::tests::spec(1150, 3);
        spec.prompt = prompt;
        spec.message_boundaries = vec![600];
        spec.preserve_message_anchor = true;
        let h2 = scheduler.admit(spec).unwrap();
        scheduler.set_defer_uneconomical_anchor(h2).unwrap();

        let (sel0, _, _) = scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
        assert_eq!(sel0.budgeted_anchor, Some((600, 1150, 1150)));
        assert_eq!(sel0.cuts[0].endpoint, 1150);
        assert_eq!(sel0.cuts[0].role, RetentionRole::Anchor);

        let mut saw_post_anchor_chunk = false;
        let mut published_prompt_end = false;
        while scheduler.request(h2).unwrap().phase != RequestPhase::Decode {
            let consumed_before = scheduler.request(h2).unwrap().consumed_tokens;
            if consumed_before > 600 && consumed_before < 1150 {
                saw_post_anchor_chunk = true;
                let (sel1, _, _) = scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
                assert_eq!(
                    sel1.budgeted_anchor,
                    Some((600, 1150, 1150)),
                    "chunk after raw_anchor must preserve deferred anchor latch"
                );
                assert!(
                    sel1.cuts
                        .iter()
                        .any(|cut| cut.endpoint == 1150 && cut.role == RetentionRole::Anchor),
                    "chunk after raw_anchor must emit deferred prompt-end Anchor cut"
                );
                assert_eq!(
                    scheduler.request_anchor_endpoint(scheduler.request(h2).unwrap()),
                    Some(1150)
                );
            }
            let step = scheduler.plan().unwrap();
            let dur = match (step.kind, step.lanes[0].tokens) {
                (GraphKind::Snapshot, _) => 2_000_000,
                (_, 1..=128) => 80_000_000,
                (_, 129..=256) => 115_000_000,
                _ => 180_000_000,
            };
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), dur);
            if scheduler.request(h2).unwrap().prefix_tokens == 1150 {
                published_prompt_end = true;
            }
            fence += 1;
        }
        assert!(saw_post_anchor_chunk, "expected multi-chunk prefill crossing raw_anchor=600");
        assert!(
            published_prompt_end,
            "deferred prompt-end Anchor checkpoint must be published at 1150"
        );
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn defer_uneconomical_anchor_keeps_large_durable_anchor_across_multi_chunk_prefill() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 80_000_000), (256, 115_000_000), (512, 180_000_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 2_000_000);

        let prefix_tokens: Vec<u32> = (0..512).map(|i| (i % 100) as u32 + 1).collect();
        let mut turn1 = super::super::tests::spec(512, 3);
        turn1.prompt = prefix_tokens.clone();
        let h1 = scheduler.admit(turn1).unwrap();
        let mut fence = 1u64;
        while scheduler.request(h1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(
                &mut scheduler,
                &step,
                Fence(fence),
                if step.kind.is_prefill() { 180_000_000 } else { 2_000_000 },
            );
            fence += 1;
        }
        scheduler.cancel(h1).unwrap();

        // Cached continuation with raw_anchor=1100 (588 new durable tokens), prompt_tokens=1150:
        // chunk 0 (start=512) has whole=260 ms, before=260 ms, after=80 ms => marginal_saved=180 ms
        // >= split+copy (82 ms), so it must cut at 1100 even after advancing to start=1024.
        let mut prompt = prefix_tokens;
        prompt.extend((512..1150).map(|i| (i % 100) as u32 + 1));
        let mut spec = super::super::tests::spec(1150, 3);
        spec.prompt = prompt;
        spec.message_boundaries = vec![1100];
        spec.preserve_message_anchor = true;
        let h2 = scheduler.admit(spec).unwrap();
        scheduler.set_defer_uneconomical_anchor(h2).unwrap();

        let (sel0, _, _) = scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
        assert_eq!(sel0.budgeted_anchor, Some((1100, 1150, 1100)));
        assert_eq!(sel0.cuts[0].endpoint, 1100);
        assert_eq!(sel0.cuts[0].role, RetentionRole::Anchor);

        let mut saw_straddling_chunk = false;
        let mut published_durable_anchor = false;
        while scheduler.request(h2).unwrap().phase != RequestPhase::Decode {
            let consumed_before = scheduler.request(h2).unwrap().consumed_tokens;
            if consumed_before == 1024 {
                saw_straddling_chunk = true;
                let (sel1, _, _) = scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
                assert_eq!(sel1.budgeted_anchor, Some((1100, 1150, 1100)));
                assert!(sel1
                    .cuts
                    .iter()
                    .any(|cut| cut.endpoint == 1100 && cut.role == RetentionRole::Anchor));

                // Even without a prior latch (e.g., if costs first became known on chunk 1),
                // baseline-relative marginal_saved_ns keeps the durable anchor at 1100.
                let saved_latch = scheduler.request(h2).unwrap().checkpoints.budgeted_anchor;
                scheduler.request_mut(h2).unwrap().checkpoints.budgeted_anchor = None;
                let (sel_unlatched, _, _) =
                    scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
                assert_eq!(sel_unlatched.budgeted_anchor, Some((1100, 1150, 1100)));
                assert!(sel_unlatched
                    .cuts
                    .iter()
                    .any(|cut| cut.endpoint == 1100 && cut.role == RetentionRole::Anchor));
                scheduler.request_mut(h2).unwrap().checkpoints.budgeted_anchor = saved_latch;
            }
            let step = scheduler.plan().unwrap();
            let dur = match (step.kind, step.lanes[0].tokens) {
                (GraphKind::Snapshot, _) => 2_000_000,
                (_, 1..=128) => 80_000_000,
                (_, 129..=256) => 115_000_000,
                _ => 180_000_000,
            };
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), dur);
            if scheduler.request(h2).unwrap().prefix_tokens == 1100 {
                published_durable_anchor = true;
            }
            fence += 1;
        }
        assert!(saw_straddling_chunk, "expected chunk starting at 1024 straddling raw_anchor=1100");
        assert!(
            published_durable_anchor,
            "durable Anchor checkpoint must be published at 1100, not deferred to 1150"
        );
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn cold_start_fallback_budgets_measured_snapshot_copies_and_persists_spent_work() {
        let base = super::super::tests::scheduler(1, 1024, 32);
        let mut scheduler = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                max_sequence_tokens: 16_384,
                prefill_chunk_size: 512,
                pages: 1024,
                snapshots: 32,
                ..base.limits
            },
            base.capabilities,
        )
        .unwrap();
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        scheduler.prefill_graphs(&[256, 512]).unwrap();
        // Prefill(512) measured at 180 ms, Prefill(256) unmeasured, Snapshot(1) measured at 20 ms.
        measure(&mut scheduler, GraphKind::Prefill, 256, 0);
        measure(&mut scheduler, GraphKind::Prefill, 512, 180_000_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 20_000_000);

        // prompt_tokens = 8320 (16 * 512 + 128) keeps initial_prefill_ns = None while 14
        // chunk-aligned Message boundaries have split_work = 0. Lower bound = 16 * 180 ms = 2880 ms
        // => 5% allowance = 144 ms => at most 7 measured 20 ms copies (140 ms).
        let mut spec = super::super::tests::spec(8320, 3);
        let mut boundaries: Vec<usize> = (1..=14).map(|i| i * 512).collect();
        boundaries.push(7680);
        spec.message_boundaries = boundaries;
        spec.preserve_message_anchor = false;
        let handle = scheduler.admit(spec).unwrap();

        let (sel, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(sel.initial_prefill_ns, None);
        assert!(!unknown);
        assert!(budget);
        let message_cuts = sel
            .cuts
            .iter()
            .filter(|cut| cut.role == RetentionRole::Message)
            .count();
        assert!(
            message_cuts <= 7,
            "measured 20 ms Snapshot(1) copies must be bounded by 5% of 2880 ms lower bound (got {message_cuts})"
        );
        assert_eq!(message_cuts, 7);

        // checkpoint_copy_allowed must enforce the same lower-bound allowance when
        // initial_prefill_ns is None.
        let msg_capture = ArmedCapture {
            snapshot: SnapshotId(0),
            endpoint: 512,
            role: RetentionRole::Message,
            copy_ns: 20_000_000,
            fence: Fence(1),
        };
        let req = scheduler.request_mut(handle).unwrap();
        req.checkpoints.extra_spent_ns = 120_000_000;
        req.checkpoints.reserved_ns = 20_000_000;
        assert!(scheduler.checkpoint_copy_allowed(handle, msg_capture).unwrap());
        scheduler.request_mut(handle).unwrap().checkpoints.extra_spent_ns = 140_000_000;
        assert!(!scheduler.checkpoint_copy_allowed(handle, msg_capture).unwrap());

        // With an unmeasured-at-plan capture (copy_ns = 0) and Snapshot(1) now measured at 20 ms,
        // checkpoint_copy_allowed counts the unreserved 20 ms cost against the allowance.
        let unmeasured_capture = ArmedCapture {
            copy_ns: 0,
            ..msg_capture
        };
        let req = scheduler.request_mut(handle).unwrap();
        req.checkpoints.extra_spent_ns = 140_000_000;
        req.checkpoints.reserved_ns = 0;
        assert!(!scheduler.checkpoint_copy_allowed(handle, unmeasured_capture).unwrap());

        // With no measured prefill buckets at all, measured Snapshot(1) copies cannot be bounded
        // and are skipped as unknown.
        measure(&mut scheduler, GraphKind::Prefill, 512, 0);
        let req = scheduler.request_mut(handle).unwrap();
        req.checkpoints.extra_spent_ns = 0;
        req.checkpoints.reserved_ns = 0;
        req.checkpoints.clear_reservations();
        let (no_prefill_sel, no_prefill_unknown, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(no_prefill_unknown);
        assert!(
            !no_prefill_sel
                .cuts
                .iter()
                .any(|cut| cut.role == RetentionRole::Message)
        );
        assert!(!scheduler.checkpoint_copy_allowed(handle, msg_capture).unwrap());

        // Persisted fallback_spent_work survives clear_reservations() so guard revocation or
        // preemption cannot re-grant the capacity-token split budget.
        measure(&mut scheduler, GraphKind::Snapshot, 1, 0);
        let req = scheduler.request_mut(handle).unwrap();
        req.checkpoints.fallback_spent_work = 640; // full 5% of 12800 capacity-token work
        req.checkpoints.clear_reservations();
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.fallback_spent_work, 640);
        assert!(!fallback_budget_fits(640, 640, 1, 144_000_000));
        assert!(fallback_budget_fits(640, 640, 0, 144_000_000));

        // Add a non-aligned boundary (256) with split_work > 0: rejected after clear_reservations().
        scheduler
            .request_mut(handle)
            .unwrap()
            .message_boundaries
            .insert(0, 256);
        let (post_clear_sel, _, post_clear_budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(post_clear_budget);
        assert!(
            !post_clear_sel.cuts.iter().any(|cut| cut.endpoint == 256),
            "persisted fallback_spent_work must block further nonzero-split cuts after clear_reservations"
        );
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn allocate_terminal_capture_allows_deferred_prompt_end_anchor_fallback() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 80_000_000), (256, 115_000_000), (512, 180_000_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 2_000_000);

        let prefix_tokens: Vec<u32> = (0..512).map(|i| (i % 100) as u32 + 1).collect();
        let mut turn1 = super::super::tests::spec(512, 3);
        turn1.prompt = prefix_tokens.clone();
        let h1 = scheduler.admit(turn1).unwrap();
        let mut fence = 1u64;
        while scheduler.request(h1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(
                &mut scheduler,
                &step,
                Fence(fence),
                if step.kind.is_prefill() { 180_000_000 } else { 2_000_000 },
            );
            fence += 1;
        }
        scheduler.cancel(h1).unwrap();

        let mut prompt = prefix_tokens;
        prompt.extend((512..612).map(|i| (i % 100) as u32 + 1));
        let mut spec = super::super::tests::spec(612, 3);
        spec.prompt = prompt;
        spec.message_boundaries = vec![592];
        spec.preserve_message_anchor = true;
        let h2 = scheduler.admit(spec).unwrap();
        scheduler.set_defer_uneconomical_anchor(h2).unwrap();
        let req = scheduler.request_mut(h2).unwrap();
        req.checkpoints.budgeted_anchor = Some((592, 612, 612));
        req.checkpoints.initial_prefill_ns = Some(80_000_000);
        req.consumed_tokens = 612;
        assert_eq!(
            scheduler.request_anchor_endpoint(scheduler.request(h2).unwrap()),
            Some(612)
        );
        let snap = scheduler.allocate_terminal_capture(h2).unwrap();
        assert!(
            snap.is_some(),
            "deferred prompt-end anchor must not suppress 0-decode terminal capture fallback"
        );
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn mixed_measurement_selection_skips_unmeasured_subinterval_instead_of_zero_split() {
        let base = super::super::tests::scheduler(1, 1024, 16);
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                max_sequence_tokens: 16_384,
                prefill_chunk_size: 512,
                pages: 1024,
                snapshots: 16,
                ..base.limits
            },
            base.capabilities,
        )
        .unwrap();
        scheduler.graph_durations(&super::super::tests::duration_graphs(1)).unwrap();
        scheduler.prefill_graphs(&[256, 512]).unwrap();
        // Measure Prefill(512) and Snapshot(1), leaving Prefill(256) unmeasured.
        measure(&mut scheduler, GraphKind::Prefill, 256, 0);
        measure(&mut scheduler, GraphKind::Prefill, 512, 180_000_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 2_000_000);

        let mut spec = super::super::tests::spec(8192, 3);
        // 7680 is the chunk-aligned anchor (split_ns=0); 128 is an extra candidate whose
        // sub-interval [0, 128) prices against unmeasured Prefill(256).
        spec.message_boundaries = vec![128, 7680];
        spec.preserve_message_anchor = false;
        let handle = scheduler.admit(spec).unwrap();

        let (sel, unknown, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(sel.initial_prefill_ns, Some(16 * 180_000_000));
        assert!(
            unknown,
            "unmeasured sub-interval under a measured baseline must be reported unknown"
        );
        assert!(
            !sel.cuts.iter().any(|cut| cut.endpoint == 128),
            "unmeasured sub-interval must not be admitted with split_ns=0 under measured baseline"
        );
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn checkpoint_copy_allowed_enforces_ns_allowance_and_single_discovery_while_snapshot_unmeasured()
    {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        linear_costs(&mut scheduler);
        clear_snapshot_costs(&mut scheduler);
        assert_eq!(scheduler.costs.measured_duration(GraphKind::Snapshot, 1), None);

        let mut spec1 = super::super::tests::spec(1024, 3);
        spec1.message_boundaries = vec![512];
        let h1 = scheduler.admit(spec1).unwrap();
        let mut spec2 = super::super::tests::spec(1024, 3);
        spec2.message_boundaries = vec![512];
        let h2 = scheduler.admit(spec2).unwrap();

        let msg_capture = ArmedCapture {
            snapshot: SnapshotId(0),
            endpoint: 512,
            role: RetentionRole::Message,
            copy_ns: 0,
            fence: Fence(1),
        };
        let anchor_capture = ArmedCapture {
            role: RetentionRole::Anchor,
            ..msg_capture
        };

        // Even while Snapshot(1) is unmeasured, an exceeded ns work allowance denies Message copy.
        let req1 = scheduler.request_mut(h1).unwrap();
        req1.checkpoints.initial_prefill_ns = Some(1_000_000);
        req1.checkpoints.extra_spent_ns = 100_000; // > 5% of 1_000_000
        assert!(!scheduler.checkpoint_copy_allowed(h1, msg_capture).unwrap());
        assert!(scheduler.checkpoint_copy_allowed(h1, anchor_capture).unwrap());

        // Within allowance, at most one unmeasured non-anchor discovery copy may be in flight.
        scheduler.request_mut(h1).unwrap().checkpoints.extra_spent_ns = 0;
        assert!(scheduler.checkpoint_copy_allowed(h1, msg_capture).unwrap());
        scheduler.snapshot_discovery = Some(h1);
        assert!(!scheduler.checkpoint_copy_allowed(h2, msg_capture).unwrap());
        assert!(scheduler.checkpoint_copy_allowed(h2, anchor_capture).unwrap());
        scheduler.snapshot_discovery = None;
        assert!(scheduler.checkpoint_copy_allowed(h2, msg_capture).unwrap());

        scheduler.cancel(h1).unwrap();
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn prefill_tail_merge_depends_solely_on_preserve_message_anchor() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 4);
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                prefill_tail_merge: true,
                ..PolicyConfig::default()
            })
            .unwrap();

        // With `preserve_message_anchor = false`, a tiny 64-token tail past message boundary
        // 960 merges into the 1024-token chunk (`prefill_work = 1024`).
        let mut mergeable = super::super::tests::spec(1024, 3);
        mergeable.message_boundaries = vec![960];
        mergeable.preserve_message_anchor = false;
        let h_merge = scheduler.admit(mergeable).unwrap();
        let req_merge = scheduler.request(h_merge).unwrap();
        assert_eq!(scheduler.prefill_work_from(req_merge, 0, 1024, Some(960)), 1024);
        scheduler.cancel(h_merge).unwrap();

        // With `preserve_message_anchor = true`, the interior message anchor at 960 is
        // never merged across (`prefill_work = 960`).
        let mut preserved = super::super::tests::spec(1024, 3);
        preserved.message_boundaries = vec![960];
        preserved.preserve_message_anchor = true;
        let h_pres = scheduler.admit(preserved).unwrap();
        let req_pres = scheduler.request(h_pres).unwrap();
        assert_eq!(scheduler.prefill_work_from(req_pres, 0, 1024, Some(960)), 960);
        scheduler.cancel(h_pres).unwrap();
    }

    #[test]
    fn measured_snapshot_cost_retains_terminal_captures_after_long_decode_or_idle() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 4);
        linear_costs(&mut scheduler);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 100_000);

        // Advance past estimate_ttl_ns (e.g. >30 s decode or inter-turn pause).
        let ttl = scheduler.policy.estimate_ttl_ns;
        scheduler.advance_to(ttl).unwrap();
        assert_eq!(
            scheduler.costs.measured_duration(GraphKind::Snapshot, 1),
            Some(100_000)
        );

        // Work-budget check still enforces retained cost (allowance = 51_200 < 100_000).
        let h_small = scheduler.admit(super::super::tests::spec(1024, 3)).unwrap();
        scheduler.request_mut(h_small).unwrap().consumed_tokens = 1027;
        assert_eq!(scheduler.allocate_terminal_capture(h_small).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 1);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);

        // Requests fitting the retained-cost budget allocate terminal captures without
        // unknown_cost skips even after TTL expiry.
        let h_long = scheduler.admit(super::super::tests::spec(512, 16)).unwrap();
        {
            let req = scheduler.request_mut(h_long).unwrap();
            req.consumed_tokens = 528;
            req.checkpoints.productive_decode_ns = 35_000_000_000;
        }
        let row = scheduler
            .allocate_terminal_capture(h_long)
            .unwrap()
            .expect("retained snapshot cost must allow terminal capture after long decode");
        assert_eq!(scheduler.request(h_long).unwrap().checkpoint_copy_ns, 100_000);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        scheduler.release_snapshot(row);
        scheduler.cancel(h_small).unwrap();
        scheduler.cancel(h_long).unwrap();
    }

    fn clear_snapshot_costs(scheduler: &mut RequestScheduler) {
        for batch in scheduler.costs.batches(GraphKind::Snapshot).to_vec() {
            scheduler.costs.set_measured(
                &ScheduledStep {
                    draft_tokens: 0,
                    kind: GraphKind::Snapshot,
                    batch_capacity: batch,
                    token_capacity: 1,
                    packed_token_capacity: 0,
                    mixed: None,
                    lanes: vec![],
                    requires_feedback: false,
                },
                0,
            );
        }
    }

    #[test]
    fn unmeasured_snapshot_cost_allows_one_inflight_terminal_discovery_and_recovers_on_cancel() {
        let mut scheduler = super::super::tests::scheduler(3, 128, 3);
        linear_costs(&mut scheduler);
        // Simulate a warm restart whose restored anchor covers the prompt while no
        // Snapshot has been observed yet (`nanos == 0`).
        clear_snapshot_costs(&mut scheduler);
        assert_eq!(scheduler.costs.measured_duration(GraphKind::Snapshot, 1), None);

        let anchor = publish_test_checkpoint(&mut scheduler, None, 7, 512, RetentionRole::Anchor);
        let mut spec = super::super::tests::spec(512, 16);
        spec.prompt.fill(7);
        spec.message_boundaries = vec![512];
        let h1 = scheduler.admit(spec.clone()).unwrap();
        let h2 = scheduler.admit(spec).unwrap();
        for h in [h1, h2] {
            let req = scheduler.request_mut(h).unwrap();
            assert_eq!(req.prefix, Some(anchor));
            req.consumed_tokens = 528;
            req.checkpoints.productive_decode_ns = 10_000_000;
        }

        // Storage refusal must not claim the single in-flight discovery slot.
        let held1 = scheduler.reserve_snapshot(0).unwrap();
        let held2 = scheduler.reserve_snapshot(0).unwrap();
        assert_eq!(scheduler.allocate_terminal_capture(h1).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 1);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        scheduler.release_snapshot(held1);
        scheduler.release_snapshot(held2);

        // First eligible terminal capture claims discovery; concurrent second skips.
        let row1 = scheduler
            .allocate_terminal_capture(h1)
            .unwrap()
            .expect("first unmeasured terminal capture must run cold discovery");
        assert_eq!(scheduler.request(h1).unwrap().checkpoint_copy_ns, 0);
        assert_eq!(scheduler.allocate_terminal_capture(h2).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 1);

        // Cancelling the in-flight discovery request immediately frees discovery for h2.
        scheduler.release_snapshot(row1);
        scheduler.cancel(h1).unwrap();
        let row2 = scheduler
            .allocate_terminal_capture(h2)
            .unwrap()
            .expect("cancelling discovery request must immediately release discovery slot");
        scheduler.release_snapshot(row2);
        scheduler.cancel(h2).unwrap();

        // Zero extra-work fraction must never discover unmeasured snapshot cost.
        let mut zero = super::super::tests::scheduler(1, 128, 4);
        zero.configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.0,
            ..Default::default()
        })
        .unwrap();
        linear_costs(&mut zero);
        clear_snapshot_costs(&mut zero);
        let h_zero = zero.admit(super::super::tests::spec(512, 16)).unwrap();
        {
            let req = zero.request_mut(h_zero).unwrap();
            req.consumed_tokens = 528;
            req.checkpoints.productive_decode_ns = 10_000_000;
        }
        assert_eq!(zero.allocate_terminal_capture(h_zero).unwrap(), None);
        assert_eq!(zero.stats().checkpoint_skip_unknown_cost, 1);
        zero.cancel(h_zero).unwrap();
    }

    #[test]
    fn terminal_snapshot_discovery_end_to_end_plan_commit_complete_unblocks_subsequent_captures() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 8);
        linear_costs(&mut scheduler);
        // Simulate a warm restart: Anchor checkpoint is already resident, Snapshot is unmeasured.
        clear_snapshot_costs(&mut scheduler);
        assert_eq!(scheduler.costs.measured_duration(GraphKind::Snapshot, 1), None);

        let anchor = publish_test_checkpoint(&mut scheduler, None, 11, 512, RetentionRole::Anchor);
        let mut spec = super::super::tests::spec(512, 2);
        spec.prompt.fill(11);
        spec.message_boundaries = vec![512];
        let h1 = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(h1).unwrap().prefix, Some(anchor));

        // Drive h1 end-to-end through Restore -> Resume -> Decode -> terminal Snapshot -> Finish.
        let mut saw_snapshot = false;
        let mut fence = 1u64;
        for _ in 0..16 {
            if scheduler.request(h1).unwrap().phase == RequestPhase::Finishing {
                break;
            }
            let step = scheduler.plan().expect("scheduler must produce a step");
            if step.kind == GraphKind::Snapshot {
                saw_snapshot = true;
            }
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 25_000);
            fence += 1;
        }
        assert!(
            saw_snapshot,
            "warm-restart request hitting cached anchor must execute terminal discovery Snapshot"
        );
        assert_eq!(
            scheduler.costs.measured_duration(GraphKind::Snapshot, 1),
            Some(25_000)
        );
        assert_eq!(scheduler.stats().checkpoint_endpoint_captures, 1);
        assert!(scheduler.finish(h1).unwrap().is_some());

        // Subsequent request with multiple messages now sees measured Snapshot cost and
        // enables prefill Message extras without any manual measure(...) call.
        let mut follow_spec = super::super::tests::spec(1024, 3);
        follow_spec.message_boundaries = vec![128, 256, 512, 896];
        let h2 = scheduler.admit(follow_spec).unwrap();
        let (selected, unknown, _) =
            scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
        assert!(!unknown);
        assert!(
            selected.cuts.len() > 1,
            "observed Snapshot cost must immediately unblock prefill extras"
        );
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn admission_prefill_delta_estimator_prices_remaining_plans_read_only() {
        let mut scheduler = super::super::tests::scheduler(2, 256, 8);
        let caps = scheduler.prefill_catalog.clone();
        assert!(!caps.is_empty());
        // Clear startup fixture measurements to verify cold (unmeasured) behavior returns None.
        for &cap in &caps {
            measure(&mut scheduler, GraphKind::Prefill, cap, 0);
        }
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(1024, 0, 512, false, &[], &[]),
            None
        );

        let min_cap = caps[0];
        let max_cap = *caps.last().unwrap();
        for &cap in &caps {
            measure(
                &mut scheduler,
                GraphKind::Prefill,
                cap,
                2_000_000 + cap as u64 * 10_000,
            );
        }

        // Invalid or empty delta returns None without mutating scheduler state.
        for (resident, candidate) in [(512, 512), (600, 512), (0, 1025)] {
            assert_eq!(
                scheduler.estimate_prefill_delta_ns(1024, resident, candidate, false, &[], &[]),
                None
            );
        }
        assert_eq!(scheduler.stats().active_requests, 0);

        // Same-chunk partial tail: both [0, min_cap) and [min_cap / 2, min_cap) fit in one
        // min_cap constant-cost chunk -> exact Some(0) savings (not None).
        if min_cap >= 4 {
            assert_eq!(
                scheduler.estimate_prefill_delta_ns(min_cap, 0, min_cap / 2, false, &[], &[]),
                Some(0)
            );
        }

        // Full-prompt hit saves the full remaining prefill plan from resident_start.
        let full_prompt = max_cap * 3;
        let one_chunk_cost = 2_000_000 + max_cap as u64 * 10_000;
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(full_prompt, 0, full_prompt, false, &[], &[]),
            Some(3 * one_chunk_cost)
        );
        // Partial hit saves the difference between [0, 3*max_cap) and [max_cap, 3*max_cap).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(full_prompt, 0, max_cap, false, &[], &[]),
            Some(one_chunk_cost)
        );

        // Atomic span forces a split before the span when starting from 0, but not when
        // starting right at the span start.
        if max_cap >= 128 {
            let span_start = max_cap / 2;
            let span_end = max_cap + max_cap / 4;
            let prompt = max_cap * 2;
            let with_span = scheduler
                .estimate_prefill_delta_ns(
                    prompt,
                    0,
                    span_start,
                    false,
                    &[span_start..span_end],
                    &[],
                )
                .unwrap();
            let without_span = scheduler
                .estimate_prefill_delta_ns(prompt, 0, span_start, false, &[], &[])
                .unwrap();
            assert!(
                with_span >= without_span,
                "crossing an atomic span cannot make starting at span_start save less ({with_span} < {without_span})"
            );
        }

        // Context-depth slope: restoring a deeper prefix saves strictly more than an equal-width
        // prefix at depth 0 when PrefillPredictor has positive theta[2].
        for &cap in &caps {
            let full_0 = 2_000_000 + cap as u64 * 20_000;
            let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 20_000;
            let full_64k = full_0 + cap as u64 * 10_000;
            observe_prefill(&mut scheduler, cap, cap, 0, full_0);
            observe_prefill(&mut scheduler, cap, (cap / 4).max(1), 0, quarter_0);
            observe_prefill(&mut scheduler, cap, cap, 65_536, full_64k);
        }
        let shallow_delta = scheduler
            .estimate_prefill_delta_ns(max_cap * 4, 0, max_cap, false, &[], &[])
            .unwrap();
        let deep_delta = scheduler
            .estimate_prefill_delta_ns(
                65_536 + max_cap * 4,
                65_536,
                65_536 + max_cap,
                false,
                &[],
                &[],
            )
            .unwrap();
        assert!(
            deep_delta > shallow_delta,
            "deep context delta ({deep_delta} ns) must exceed shallow delta ({shallow_delta} ns)"
        );
        assert_eq!(scheduler.stats().active_requests, 0);
    }

    #[test]
    fn admission_prefill_delta_estimator_prices_terminal_and_scored_variants() {
        let caps = [128usize, 256, 512];
        let max_cap = *caps.last().unwrap();
        let mut scheduler = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &caps);
        for &cap in &caps {
            measure(&mut scheduler, GraphKind::Prefill, cap, 10_000_000);
            measure(&mut scheduler, GraphKind::TerminalPrefill, cap, 25_000_000);
        }
        // Full-prompt hit avoids the terminal prefill (25 ms), whereas stopping at max_cap
        // still runs the terminal prefill (25 ms) and only saves the non-terminal chunk (10 ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap * 2, false, &[], &[]),
            Some(35_000_000)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap, false, &[], &[]),
            Some(10_000_000)
        );

        // Scored prefill uses ScoredPrefill catalog independently.
        let mut scored = scheduler_with_prefill_variant(GraphKind::ScoredPrefill, &caps);
        assert_eq!(
            scored.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap, true, &[], &[]),
            None
        );
        for &cap in &caps {
            measure(&mut scored, GraphKind::ScoredPrefill, cap, 15_000_000);
        }
        assert_eq!(
            scored.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap, true, &[], &[]),
            Some(15_000_000)
        );
    }

    #[test]
    fn admission_prefill_delta_estimator_honors_conditioned_window_ends() {
        let mut scheduler = super::super::tests::scheduler(2, 256, 8);
        scheduler.capabilities.vision.features_per_request = 100;
        scheduler.prefill_graphs(&[512]).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 512, 10_000_000);

        // Two images whose combined features (60 + 60 = 120) exceed features_per_request (100),
        // even though the entire 400-token prompt fits in a single 512-token prefill graph.
        let images = [
            ConditionedInput {
                token_span: 50..120,
                feature_range: 0..60,
                patches: 240,
            },
            ConditionedInput {
                token_span: 200..270,
                feature_range: 60..120,
                patches: 240,
            },
        ];
        assert_eq!(scheduler.conditioned_window_ends(400, 0, &images), vec![200, 400]);
        assert_eq!(scheduler.conditioned_window_ends(400, 40, &images), vec![200, 400]);
        assert_eq!(scheduler.conditioned_window_ends(400, 150, &images), vec![400]);

        // Restoring past the first image eliminates the forced split before token 200:
        // [0, 400) requires 2 chunks (20 ms), while [150, 400) fits in 1 chunk (10 ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 150, false, &[], &[]),
            Some(0)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 150, false, &[], &images),
            Some(10_000_000)
        );
        // Restoring before the first image still hits the split at token 200 -> 0 ns saved.
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 40, false, &[], &images),
            Some(0)
        );
        // Full-prompt hit avoids both conditioned windows (20 ms, not 10 ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 400, false, &[], &images),
            Some(20_000_000)
        );
    }

    #[test]
    fn admission_prefill_delta_estimator_prices_intermediate_conditioned_window_as_terminal() {
        let mut scheduler = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &[512]);
        scheduler.capabilities.vision.features_per_request = 100;
        measure(&mut scheduler, GraphKind::Prefill, 512, 10_000_000);
        measure(&mut scheduler, GraphKind::TerminalPrefill, 512, 50_000_000);

        let images = [
            ConditionedInput {
                token_span: 50..120,
                feature_range: 0..60,
                patches: 240,
            },
            ConditionedInput {
                token_span: 200..270,
                feature_range: 60..120,
                patches: 240,
            },
        ];
        assert_eq!(scheduler.conditioned_window_ends(400, 0, &images), vec![200, 400]);
        assert_eq!(scheduler.conditioned_window_ends(400, 150, &images), vec![400]);

        // Dispatch runs TerminalPrefill (50 ms) at the end of EVERY conditioned window
        // (both token 200 and token 400). Restoring past the first image removes a 50 ms
        // terminal chunk, not a 10 ms non-terminal chunk.
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 150, false, &[], &images),
            Some(50_000_000)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 40, false, &[], &images),
            Some(0)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 400, false, &[], &images),
            Some(100_000_000)
        );

        // Multi-chunk intermediate window: the stride fast path must stop strictly before
        // the intermediate window end (1024) so the final chunk [512, 1024) prices as
        // TerminalPrefill (50 ms) rather than non-terminal Prefill (10 ms).
        let multi_chunk_images = [
            ConditionedInput {
                token_span: 50..120,
                feature_range: 0..60,
                patches: 240,
            },
            ConditionedInput {
                token_span: 1024..1094,
                feature_range: 60..120,
                patches: 240,
            },
        ];
        assert_eq!(
            scheduler.conditioned_window_ends(1400, 0, &multi_chunk_images),
            vec![1024, 1400]
        );
        // [0, 1400) = Prefill(0..512 = 10ms) + TerminalPrefill(512..1024 = 50ms)
        //           + TerminalPrefill(1024..1400 = 50ms) = 110ms.
        // [1024, 1400) = TerminalPrefill(1024..1400 = 50ms).
        // Delta = 60ms (not 20ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(1400, 0, 1024, false, &[], &multi_chunk_images),
            Some(60_000_000)
        );
    }

    #[test]
    fn unconsumed_checkpoint_capture_refunds_reserved_copy_ns_on_complete() {
        let mut scheduler = crate::scheduler::tests::scheduler(2, 64, 16);
        let mut spec = crate::scheduler::tests::spec(128, 16);
        spec.message_boundaries = vec![64];
        let handle = scheduler.admit(spec).unwrap();
        let init = scheduler.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        scheduler.commit(&init, Fence(1)).unwrap();
        let mut init_records = vec![CompletionRecord::default(); 2];
        init_records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 1,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        scheduler.complete(Fence(1), &init_records, Default::default()).unwrap();

        let prefill = scheduler.plan().unwrap();
        assert!(prefill.kind.is_prefill());
        scheduler.commit(&prefill, Fence(2)).unwrap();

        // Arm a checkpoint capture with an explicit copy_ns reservation and an endpoint that
        // will not match the completed prefill (simulating an unconsumed capture dropped at
        // completion time, e.g. on partial/errored or conditioned-window completion).
        let free_before = scheduler.free_snapshots.len();
        let snapshot = scheduler.free_snapshots.pop_first().unwrap();
        let copy_ns = 7_500_000;
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.reserved_ns = copy_ns;
            req.checkpoint_capture = Some(ArmedCapture {
                snapshot,
                endpoint: 9999,
                role: RetentionRole::Message,
                copy_ns,
                fence: Fence(2),
            });
        }
        let lane = &prefill.lanes[0];
        let mut prefill_records = vec![CompletionRecord::default(); 2];
        prefill_records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 2,
            consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        scheduler.complete(Fence(2), &prefill_records, Default::default()).unwrap();

        let req = scheduler.request(handle).unwrap();
        assert!(req.checkpoint_capture.is_none());
        assert_eq!(
            req.checkpoints.reserved_ns, 0,
            "dropping an unconsumed checkpoint_capture must refund its reserved copy_ns"
        );
        assert_eq!(scheduler.free_snapshots.len(), free_before);
    }

    fn anchor_chain_fixture(
        seed: u32,
        preserve_root: bool,
    ) -> (RequestScheduler, CheckpointId, CheckpointId) {
        let mut scheduler = super::super::tests::scheduler(2, 128, 2);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);

        let root_anchor =
            publish_test_checkpoint(&mut scheduler, None, seed, 512, RetentionRole::Anchor);
        if preserve_root {
            scheduler.cache.preserve_boundary(root_anchor).unwrap();
        }
        let child_anchor = publish_test_checkpoint(
            &mut scheduler,
            Some(root_anchor),
            seed,
            640,
            RetentionRole::Anchor,
        );
        assert_eq!(scheduler.free_snapshot_count(), 0);
        (scheduler, root_anchor, child_anchor)
    }

    fn drive_request_to_finish(
        scheduler: &mut RequestScheduler,
        handle: RequestHandle,
        fence: &mut u64,
    ) -> (Option<CheckpointId>, usize) {
        let mut snapshot_steps = 0usize;
        for _ in 0..256 {
            if scheduler.request(handle).unwrap().phase == RequestPhase::Finishing {
                break;
            }
            let step = scheduler.plan().expect("scheduler must produce a step");
            snapshot_steps += usize::from(step.kind == GraphKind::Snapshot);
            let f = Fence(*fence);
            *fence += 1;
            scheduler.commit(&step, f).unwrap();
            complete_test_step(scheduler, &step, f, 0);
        }
        assert_eq!(scheduler.request(handle).unwrap().phase, RequestPhase::Finishing);
        (scheduler.finish(handle).unwrap(), snapshot_steps)
    }

    #[test]
    fn open_reasoning_tool_loop_preserves_user_anchor_across_compaction_and_multi_turn_reuse() {
        let open_think: Vec<u32> = (9000..9016).collect();
        let key_for = |tokens: &[u32]| {
            let mut hist = PrefixHistory::new([9; 32]);
            hist.append(tokens, &[]).unwrap();
            hist.key_at(tokens.len() as u64).unwrap()
        };
        let extend_tool = |sched: &mut RequestScheduler,
                           prev_term: CheckpointId,
                           prev_prompt: &[u32],
                           tool_tokens: usize,
                           max_new_tokens: u32,
                           tool_base: u32,
                           boundaries: &mut Vec<usize>,
                           preserve: bool,
                           fence: &mut u64|
         -> (Vec<u32>, CheckpointId, CheckpointId) {
            let prev_len = sched.cache.checkpoint(prev_term).unwrap().prefix().consumed_tokens as usize;
            let mut prompt = prev_prompt.to_vec();
            prompt.extend(std::iter::repeat_n(42u32, prev_len - prev_prompt.len()));
            prompt.extend((0..tool_tokens as u32).map(|i| tool_base + i));
            let anchor_len = prompt.len();
            prompt.extend_from_slice(&open_think);
            boundaries.push(anchor_len);

            let mut spec = super::super::tests::spec(prompt.len(), max_new_tokens);
            spec.prompt = prompt.clone();
            spec.message_boundaries = boundaries.clone();
            spec.preserve_message_anchor = preserve;
            let handle = sched.admit(spec).unwrap();
            assert_eq!(sched.request(handle).unwrap().admission_reused_tokens, prev_len as u64);
            let (term, _) = drive_request_to_finish(sched, handle, fence);
            let term = term.expect("tool step must publish terminal checkpoint");
            let anchor_id = sched
                .cache
                .ready_by_prefix(&key_for(&prompt[..anchor_len]))
                .expect("tool step must publish tool-loop anchor");
            (prompt, anchor_id, term)
        };

        // 1. Real organic `publish_boundary` pressure probe (`snapshots = 3`, zero manual
        //    `cache.preserve_boundary()`): Turn 1 + Tool 1.1 fills all 3 snapshots
        //    (`A_1 -> A_1_tool -> prompt_end/term_b1`, 0 free), Tool 1.2 drives prompt-end and
        //    terminal Endpoint captures under 0 free snapshots, and `<think>`-stripped Turn 2 on
        //    that same scheduler asserts `admission_reused_tokens == 512` (vs `0` when
        //    `preserve_message_anchor = false`).
        for preserve in [false, true] {
            let mut sched = super::super::tests::scheduler(2, 256, 3);
            sched.enable_evictions();
            linear_costs(&mut sched);
            let mut fence = 1u64;
            let stripped: Vec<u32> = (1..=512).collect();
            let mut user_prompt = stripped.clone();
            user_prompt.extend_from_slice(&open_think);
            let turn_tokens = if preserve { 2 } else { 1 };
            let mut user_spec = super::super::tests::spec(user_prompt.len(), turn_tokens);
            user_spec.prompt = user_prompt.clone();
            user_spec.message_boundaries = vec![512];
            user_spec.preserve_message_anchor = preserve;
            let user_h = sched.admit(user_spec).unwrap();
            let (term_a, _) = drive_request_to_finish(&mut sched, user_h, &mut fence);
            let term_a = term_a.expect("turn 1 must publish terminal checkpoint");
            let user_anchor = sched
                .cache
                .ready_by_prefix(&key_for(&stripped))
                .expect("turn 1 must publish interior pre-<think> anchor");
            assert_eq!(sched.cache.checkpoint(user_anchor).unwrap().preserves_boundary(), preserve);

            let mut boundaries = vec![512];
            let (p1, tool1_anchor, term_b1) = extend_tool(
                &mut sched, term_a, &user_prompt, 256, turn_tokens, 20_000, &mut boundaries, preserve, &mut fence,
            );
            assert_eq!(sched.free_snapshot_count(), 0);
            assert_eq!(sched.cache.single_child(user_anchor), Some(tool1_anchor));

            // Follow-up hits term_b1 (32 uncached prompt + 16 decode = 48 < age-discounted anchor
            // costs) under 0 free snapshots, exercising both prompt-end and terminal Endpoint captures.
            let term_b1_len = sched.cache.checkpoint(term_b1).unwrap().prefix().consumed_tokens as usize;
            let mut follow_prompt = p1.clone();
            follow_prompt.extend(std::iter::repeat_n(42u32, term_b1_len - p1.len()));
            follow_prompt.extend(22_000..22_032);
            let mut follow_spec = super::super::tests::spec(follow_prompt.len(), 16);
            follow_spec.prompt = follow_prompt;
            follow_spec.message_boundaries = boundaries;
            follow_spec.preserve_message_anchor = preserve;
            let skips_before = sched.stats().checkpoint_skip_storage;
            let follow_h = sched.admit(follow_spec).unwrap();
            assert_eq!(sched.request(follow_h).unwrap().prefix, Some(term_b1));
            let (follow_term, follow_snaps) = drive_request_to_finish(&mut sched, follow_h, &mut fence);
            if preserve {
                assert_eq!(follow_snaps, 0);
                assert_eq!(follow_term, Some(term_b1));
                assert_eq!(sched.stats().checkpoint_skip_storage, skips_before + 1);
                assert!(sched.cache.checkpoint(user_anchor).is_ok());
            } else {
                assert!(follow_snaps >= 1);
                assert_ne!(follow_term, Some(term_b1));
                assert!(sched.cache.checkpoint(user_anchor).is_err());
            }

            // `<think>`-stripped Turn 2 on this exact same scheduler hits A_1 (512) iff preserved.
            let mut turn2_prompt = stripped;
            turn2_prompt.extend(30_000..30_256);
            turn2_prompt.extend_from_slice(&open_think);
            let mut turn2_spec = super::super::tests::spec(turn2_prompt.len(), 16);
            turn2_spec.prompt = turn2_prompt;
            turn2_spec.message_boundaries = vec![768];
            turn2_spec.preserve_message_anchor = preserve;
            let turn2_h = sched.admit(turn2_spec).unwrap();
            assert_eq!(
                sched.request(turn2_h).unwrap().admission_reused_tokens,
                if preserve { 512 } else { 0 },
                "turn 2 reuse after zero-free-snapshot compaction probe (preserve={preserve})"
            );
        }

        // 2. Multi-turn Turns 1..=4 reuse across short (< page_tokens=64), medium, and long
        //    uncached turn deltas on a real open-reasoning scheduler (6 snapshots forces
        //    eviction/compaction across 16 turn checkpoints while keeping room for a 32-token
        //    incremental user anchor alongside the prior turn's 96-token reused tool branch
        //    under GDSF).
        let mut scheduler = super::super::tests::scheduler(2, 256, 6);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let mut fence = 1u64;
        let mut stripped_history: Vec<u32> = (1..=512).collect();
        let mut prev_anchor_tokens = 0u64;
        for (idx, delta) in [32usize, 256, 512, 128].into_iter().enumerate() {
            let turn = (idx + 1) as u32;
            let user_anchor_len = stripped_history.len();
            let mut user_prompt = stripped_history.clone();
            user_prompt.extend_from_slice(&open_think);
            let mut user_spec = super::super::tests::spec(user_prompt.len(), 16);
            user_spec.prompt = user_prompt.clone();
            user_spec.message_boundaries = vec![user_anchor_len];
            user_spec.preserve_message_anchor = true;

            let user_handle = scheduler.admit(user_spec).unwrap();
            assert_eq!(
                scheduler.request(user_handle).unwrap().admission_reused_tokens,
                prev_anchor_tokens,
                "turn {turn} must reuse prior turn's pre-<think> user anchor without misses"
            );
            let (terminal_a, _) = drive_request_to_finish(&mut scheduler, user_handle, &mut fence);
            let terminal_a = terminal_a.expect("user turn must publish terminal checkpoint");
            let user_anchor_id = scheduler
                .cache
                .ready_by_prefix(&key_for(&stripped_history))
                .expect("user turn must publish interior pre-<think> anchor");
            assert!(scheduler.cache.checkpoint(user_anchor_id).unwrap().preserves_boundary());

            let mut boundaries = vec![user_anchor_len];
            let (_, tool_anchor_id, terminal_b) = extend_tool(
                &mut scheduler,
                terminal_a,
                &user_prompt,
                64,
                24,
                20_000 + turn * 1000,
                &mut boundaries,
                true,
                &mut fence,
            );
            let child = scheduler.cache.single_child(user_anchor_id);
            assert!(
                child == Some(tool_anchor_id)
                    || (child == Some(terminal_a)
                        && scheduler.cache.single_child(terminal_a) == Some(tool_anchor_id)),
                "turn {turn}: expected user_anchor -> [terminal_a ->] tool_anchor, got {child:?}"
            );
            assert!(scheduler.cache.checkpoint(terminal_b).is_ok());
            assert!(scheduler.cache.checkpoint(user_anchor_id).is_ok());

            prev_anchor_tokens = user_anchor_len as u64;
            let next_base = 30_000 + turn * 1000;
            stripped_history.extend((0..delta as u32).map(|i| next_base + i));
        }
    }

    #[test]
    fn non_reasoning_anchor_chain_still_compacts_at_cost_zero() {
        let (mut scheduler, root_anchor, child_anchor) = anchor_chain_fixture(101, false);
        assert!(!scheduler.cache.checkpoint(root_anchor).unwrap().preserves_boundary());

        let mut spec = super::super::tests::spec(640, 64);
        spec.prompt[..512].fill(101);
        spec.prompt[512..].fill(102);
        spec.message_boundaries = vec![512, 640];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(child_anchor));
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 640 + 32;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("normal non-reasoning Anchor -> Anchor must still compact at cost 0");
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
        assert!(scheduler.cache.checkpoint(root_anchor).is_err());
        assert!(scheduler.cache.checkpoint(child_anchor).is_ok());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn preserved_boundary_propagates_across_promotion_inbound_restore_and_preemption() {
        let rank_after = |sched: &RequestScheduler, id: CheckpointId| RetentionRank {
            use_epoch: sched.cache.checkpoint(id).unwrap().retention_rank().use_epoch + 1,
            role: RetentionRole::Endpoint,
            consumed_tokens: 704,
        };
        let assert_compaction =
            |sched: &mut RequestScheduler, parent: CheckpointId, seed: u32, preserved: bool| {
                let rank = rank_after(sched, parent);
                let child =
                    publish_test_checkpoint(sched, Some(parent), seed, 640, RetentionRole::Anchor);
                sched.cache.pin(child).unwrap();
                let (budget, expected) = if preserved { (64, None) } else { (0, Some((parent, 0))) };
                assert_eq!(
                    sched
                        .cache
                        .eviction_candidate_within_budget(Some(rank), true, Some(budget)),
                    expected
                );
                sched.cache.unpin(child).unwrap();
            };
        let admit_inbound = |sched: &mut RequestScheduler,
                             prompt_len: usize,
                             seed: u32,
                             tail: u32,
                             boundaries: Vec<usize>,
                             preserve: bool|
         -> (RequestHandle, PrefixKey) {
            let mut spec = super::super::tests::spec(prompt_len, 16);
            spec.prompt[..512].fill(seed);
            spec.prompt[512..].fill(tail);
            spec.message_boundaries = boundaries;
            spec.preserve_message_anchor = preserve;
            let plan = sched.plan_admission(&spec).unwrap();
            let key = plan.history.key_at(512).unwrap();
            let admitted = sched
                .admit_planned(
                    spec,
                    plan,
                    Some(InboundRequest {
                        key,
                        consumed_tokens: 512,
                        pages: 8,
                    }),
                )
                .unwrap();
            (admitted.handle, key)
        };

        // 1a & 1b. `plan() -> commit()` promotion of Message (`promoted == true`) and
        //          already-Anchor (`promoted == false`) checkpoints propagates `preserve_boundary`.
        for (initial_role, seed) in [(RetentionRole::Message, 77u32), (RetentionRole::Anchor, 79u32)] {
            let mut sched = super::super::tests::scheduler(2, 128, 6);
            sched.enable_evictions();
            linear_costs(&mut sched);
            let mut fence = 1u64;
            let existing = publish_test_checkpoint(&mut sched, None, seed, 512, initial_role);
            assert!(!sched.cache.checkpoint(existing).unwrap().preserves_boundary());

            let mut spec = super::super::tests::spec(528, 8);
            spec.prompt[..512].fill(seed);
            spec.prompt[512..].fill(seed + 1);
            spec.message_boundaries = vec![512];
            spec.preserve_message_anchor = true;
            let handle = sched.admit(spec).unwrap();
            let (term, _) = drive_request_to_finish(&mut sched, handle, &mut fence);
            if let Some(term) = term {
                sched.cache.evict_checkpoint(term).unwrap();
            }
            let rank = rank_after(&sched, existing);
            while let Some((ep, 0)) =
                sched.cache.eviction_candidate_within_budget(Some(rank), true, Some(0))
            {
                assert_ne!(ep, existing);
                sched.cache.evict_checkpoint(ep).unwrap();
            }
            assert_eq!(sched.cache.checkpoint(existing).unwrap().retention_rank().role, RetentionRole::Anchor);
            assert!(sched.cache.checkpoint(existing).unwrap().preserves_boundary());
            assert_compaction(&mut sched, existing, seed, true);
        }

        // 2a. Multi-waiter inbound OR-merge (`false | true -> true`) + compaction survival.
        let mut inb_sched = super::super::tests::scheduler(4, 128, 6);
        inb_sched.enable_evictions();
        linear_costs(&mut inb_sched);
        let (a1, inbound_key) = admit_inbound(&mut inb_sched, 528, 88, 89, vec![512], false);
        let (a2, _) = admit_inbound(&mut inb_sched, 528, 88, 90, vec![512], true);
        assert!(inb_sched.finish_inbound(inbound_key, true).unwrap().is_empty());
        let restored_id = inb_sched.cache.ready_by_prefix(&inbound_key).unwrap();
        assert!(inb_sched.cache.checkpoint(restored_id).unwrap().preserves_boundary());
        inb_sched.cancel(a1).unwrap();
        inb_sched.cancel(a2).unwrap();
        assert_compaction(&mut inb_sched, restored_id, 88, true);

        // 2b. Multi-waiter non-conflation: Endpoint(preserve=true) + Anchor(preserve=false).
        let mut nc_sched = super::super::tests::scheduler(4, 128, 6);
        nc_sched.enable_evictions();
        linear_costs(&mut nc_sched);
        let (nc1, nc_key) = admit_inbound(&mut nc_sched, 528, 91, 92, vec![], true);
        let (nc2, _) = admit_inbound(&mut nc_sched, 528, 91, 93, vec![512], false);
        assert!(nc_sched.finish_inbound(nc_key, true).unwrap().is_empty());
        let nc_id = nc_sched.cache.ready_by_prefix(&nc_key).unwrap();
        assert_eq!(nc_sched.cache.checkpoint(nc_id).unwrap().retention_rank().role, RetentionRole::Anchor);
        assert!(!nc_sched.cache.checkpoint(nc_id).unwrap().preserves_boundary());
        nc_sched.cancel(nc1).unwrap();
        nc_sched.cancel(nc2).unwrap();

        // 2c. `finish_inbound` `PublishResult::Existing` branch marks `preserve_boundary`.
        let mut ex_sched = super::super::tests::scheduler(2, 128, 6);
        ex_sched.enable_evictions();
        linear_costs(&mut ex_sched);
        let (ex_h, ex_key) = admit_inbound(&mut ex_sched, 528, 94, 95, vec![512], true);
        let pre_existing = publish_test_checkpoint(&mut ex_sched, None, 94, 512, RetentionRole::Anchor);
        assert!(!ex_sched.cache.checkpoint(pre_existing).unwrap().preserves_boundary());
        assert!(ex_sched.finish_inbound(ex_key, true).unwrap().is_empty());
        assert!(ex_sched.cache.checkpoint(pre_existing).unwrap().preserves_boundary());
        ex_sched.cancel(ex_h).unwrap();
        assert_compaction(&mut ex_sched, pre_existing, 94, true);

        // 3. `preempt_newest()` short terminal capture refuses cost-0 compaction while mandatory
        //    eviction still reclaims `user_anchor` cleanly.
        let (mut preempt_sched, user_anchor, tool_anchor) = anchor_chain_fixture(55, true);
        let mut grow_spec = super::super::tests::spec(640, 256);
        grow_spec.prompt[..512].fill(55);
        grow_spec.prompt[512..].fill(56);
        grow_spec.message_boundaries = vec![512, 640];
        grow_spec.growable_output = true;
        grow_spec.preserve_message_anchor = true;
        let h = preempt_sched.admit(grow_spec).unwrap();
        assert_eq!(preempt_sched.request(h).unwrap().prefix, Some(tool_anchor));
        {
            let req = preempt_sched.request_mut(h).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 640 + 32;
            req.scheduled_consumed = 640 + 32;
        }
        preempt_sched.preempt_newest().unwrap();
        assert_eq!(preempt_sched.stats().preemptions, 1);
        assert!(preempt_sched.request(h).unwrap().terminal_snapshot.is_none());
        assert_eq!(preempt_sched.stats().checkpoint_skip_storage, 1);
        assert!(preempt_sched.cache.checkpoint(user_anchor).is_ok());
        preempt_sched.cancel(h).unwrap();
        preempt_sched.cache.pin(tool_anchor).unwrap();
        let report = preempt_sched.evict(EvictionTarget { pages: 0, snapshots: 1 });
        assert_eq!(report.retired.len(), 1);
        assert_eq!(report.retired[0].checkpoint, user_anchor);
        assert_eq!(report.retired[0].heir, Some(tool_anchor));
        preempt_sched.cache.unpin(tool_anchor).unwrap();

        // 4a & 4b. Negative guards: prompt-end Anchor (`consumed_tokens == prompt_tokens`) via
        //          `publish_boundary` (`pre_publish = false`) and `promote_request_anchor`
        //          (`pre_publish = true`) must keep `!preserves_boundary()` and compact at cost 0.
        for (seed, pre_publish_msg) in [(96u32, false), (97u32, true)] {
            let mut sched = super::super::tests::scheduler(2, 128, 6);
            sched.enable_evictions();
            linear_costs(&mut sched);
            let mut fence = 1u64;
            let pre_id = pre_publish_msg
                .then(|| publish_test_checkpoint(&mut sched, None, seed, 512, RetentionRole::Message));
            let mut spec = super::super::tests::spec(512, 8);
            spec.prompt.fill(seed);
            spec.message_boundaries = vec![512];
            spec.preserve_message_anchor = true;
            let plan = sched.plan_admission(&spec).unwrap();
            let key = plan.history.key_at(512).unwrap();
            let h = sched.admit_planned(spec, plan, None).unwrap().handle;
            let (term, _) = drive_request_to_finish(&mut sched, h, &mut fence);
            let id = pre_id.unwrap_or_else(|| sched.cache.ready_by_prefix(&key).unwrap());
            if let Some(term) = term.filter(|&t| t != id) {
                sched.cache.evict_checkpoint(term).unwrap();
            }
            assert_eq!(sched.cache.checkpoint(id).unwrap().retention_rank().role, RetentionRole::Anchor);
            assert!(!sched.cache.checkpoint(id).unwrap().preserves_boundary());
            assert_compaction(&mut sched, id, seed, false);
        }

        // 4c. Negative guard: prompt-end Anchor (`consumed_tokens == prompt_tokens`) via
        //     `finish_inbound` must keep `!preserves_boundary()` and compact at cost 0.
        let mut pe_inb_sched = super::super::tests::scheduler(2, 128, 6);
        pe_inb_sched.enable_evictions();
        linear_costs(&mut pe_inb_sched);
        let (pe_inb_h, pe_inb_key) = admit_inbound(&mut pe_inb_sched, 512, 98, 98, vec![512], true);
        assert!(pe_inb_sched.finish_inbound(pe_inb_key, true).unwrap().is_empty());
        let pe_inb_id = pe_inb_sched.cache.ready_by_prefix(&pe_inb_key).unwrap();
        assert_eq!(pe_inb_sched.cache.checkpoint(pe_inb_id).unwrap().retention_rank().role, RetentionRole::Anchor);
        assert!(!pe_inb_sched.cache.checkpoint(pe_inb_id).unwrap().preserves_boundary());
        pe_inb_sched.cancel(pe_inb_h).unwrap();
        assert_compaction(&mut pe_inb_sched, pe_inb_id, 98, false);

        // 4d. Negative guard: earlier interior `RetentionRole::Message` boundary (`256` in
        //     `message_boundaries = [256, 512]`, `prompt.len() = 528`) via `publish_boundary`
        //     must keep `!preserves_boundary()` and compact at cost 0 into its child Anchor `512`.
        let mut msg_sched = super::super::tests::scheduler(2, 128, 6);
        msg_sched.enable_evictions();
        linear_costs(&mut msg_sched);
        let mut msg_fence = 1u64;
        let mut msg_spec = super::super::tests::spec(528, 8);
        msg_spec.prompt[..512].fill(99);
        msg_spec.prompt[512..].fill(100);
        msg_spec.message_boundaries = vec![256, 512];
        msg_spec.preserve_message_anchor = true;
        let msg_plan = msg_sched.plan_admission(&msg_spec).unwrap();
        let msg_key_256 = msg_plan.history.key_at(256).unwrap();
        let anc_key_512 = msg_plan.history.key_at(512).unwrap();
        let msg_h = msg_sched.admit_planned(msg_spec, msg_plan, None).unwrap().handle;
        let (msg_term, _) = drive_request_to_finish(&mut msg_sched, msg_h, &mut msg_fence);
        if let Some(term) = msg_term {
            msg_sched.cache.evict_checkpoint(term).unwrap();
        }
        let msg_id_256 = msg_sched.cache.ready_by_prefix(&msg_key_256).unwrap();
        let anc_id_512 = msg_sched.cache.ready_by_prefix(&anc_key_512).unwrap();
        assert_eq!(msg_sched.cache.checkpoint(msg_id_256).unwrap().retention_rank().role, RetentionRole::Message);
        assert!(!msg_sched.cache.checkpoint(msg_id_256).unwrap().preserves_boundary());
        assert!(msg_sched.cache.checkpoint(anc_id_512).unwrap().preserves_boundary());
        let msg_rank = rank_after(&msg_sched, msg_id_256);
        while let Some((ep, 0)) =
            msg_sched.cache.eviction_candidate_within_budget(Some(msg_rank), true, Some(0))
        {
            if ep == msg_id_256 {
                break;
            }
            msg_sched.cache.evict_checkpoint(ep).unwrap();
        }
        msg_sched.cache.pin(anc_id_512).unwrap();
        assert_eq!(
            msg_sched.cache.eviction_candidate_within_budget(Some(msg_rank), true, Some(0)),
            Some((msg_id_256, 0))
        );
        msg_sched.cache.unpin(anc_id_512).unwrap();
    }

    #[test]
    fn interval_prefill_dp_rejects_unbudgeted_interior_split_under_zero_extra_fraction() {
        // Case 1: fixed-overhead catalog where unsplit DP runs one 512 launch (250 ms) while
        // greedy per-token chunking would predict 256 + 128 + 128 = 262 ms, falsely pricing
        // split_ns = 0 for an anchor at 256 under fraction = 0.0.
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [
            (128, 68_000_000),
            (256, 126_000_000),
            (512, 250_000_000),
        ] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 500_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(411, 4);
        spec.message_boundaries = vec![256];
        let handle = scheduler.admit(spec).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(
            sel.cuts.iter().all(|c| c.endpoint != 256),
            "fraction = 0.0 must reject interior anchor split at 256 (256+256 = 252 ms > 250 ms): {sel:?}"
        );
        let init = scheduler.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        scheduler.commit(&init, Fence(1)).unwrap();
        complete_test_step(&mut scheduler, &init, Fence(1), 100_000);
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Prefill);
        assert_eq!(plan.token_capacity, 512);
        assert_eq!(plan.lanes[0].tokens, 411);
        scheduler.commit(&plan, Fence(2)).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 0);
        scheduler.cancel(handle).unwrap();

        // Case 2: 0..896 with [(128, 100), (256, 110), (512, 200)] runs 512 + 512 = 400 ns
        // under DP (vs 512 + 256 + 128 = 410 ns greedy). Splitting at 768 costs 310 + 100 = 410 ns
        // (split_ns = 10 > 0) and must be rejected under fraction = 0.0, and
        // estimate_prefill_delta_ns(896, 0, 768) must reflect DP (400 - 100 = 300 ns).
        let mut sched2 = super::super::tests::scheduler(1, 128, 16);
        sched2.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut sched2, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut sched2, GraphKind::Snapshot, 1, 1);
        sched2
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut spec2 = super::super::tests::spec(896, 4);
        spec2.message_boundaries = vec![768];
        let h2 = sched2.admit(spec2).unwrap();
        let (sel2, _, _) = sched2.checkpoint_selection(sched2.request(h2).unwrap());
        assert!(
            sel2.cuts.iter().all(|c| c.endpoint != 768),
            "fraction = 0.0 must reject interior anchor split at 768 (410 ns > 400 ns): {sel2:?}"
        );
        assert_eq!(
            sched2.estimate_prefill_delta_ns(896, 0, 768, false, &[], &[]),
            Some(300)
        );
        sched2.cancel(h2).unwrap();
    }

    #[test]
    fn interval_prefill_fallback_preserves_deferred_state_on_partial_terminal_catalog() {
        // Subcase A: `all_affine` with a partial terminal catalog (`prefill = [256, 512]`,
        // `terminal = [512]`) where 512 is cheaper per token at pos=0 but crosses over to 256
        // before pos=512 (`chunks == 0`), forcing the fallback loop at start=0. Taking non-terminal
        // 512 must set `cur_deferred = true` so subsequent steps cannot select non-terminal 256.
        let mut sched = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &[512]);
        sched.prefill_graphs(&[256, 512]).unwrap();
        sched
            .advance_to(sched.now_ns + sched.policy.estimate_ttl_ns + 1)
            .unwrap();
        // 256: flat 100 ns/tok (25_600 ns at all depths).
        observe_prefill(&mut sched, 256, 256, 0, 25_600);
        observe_prefill(&mut sched, 256, 64, 0, 6_400);
        observe_prefill(&mut sched, 256, 256, 4096, 25_600);
        // 512: cheaper at pos=0 (46_080 ns = 90 ns/tok), steeper depth slope (20 ns/pos) so it
        // crosses 256 around pos=256 (< 512), making `all_affine` yield `chunks == 0` at start=0.
        observe_prefill(&mut sched, 512, 512, 0, 46_080);
        observe_prefill(&mut sched, 512, 128, 0, 11_520);
        observe_prefill(&mut sched, 512, 512, 4096, 46_080 + 81_920);
        measure(&mut sched, GraphKind::TerminalPrefill, 512, 60_000);

        let catalog = sched.prefill_catalog_costs_for(false);
        let cover = policy::PrefillCoverCatalog::from_catalog_costs(&catalog, 0).unwrap();
        let end = 4096usize;
        let got = RequestScheduler::interval_prefill_ns_for(&[], &[], &catalog, 0, 0, end)
            .expect("affine partial terminal catalog must price");
        // Starting with 512 at pos=0 sets `cur_deferred = true`, forcing every remaining chunk
        // to use 512 (ending with terminal 512) rather than crossing over to non-terminal 256.
        let deferred_from_512 =
            catalog[1].non_terminal.unwrap().predict(512, 0) + cover.solve_dp(512, end, 0.0)[0][1];
        let illegal_with_256 =
            catalog[1].non_terminal.unwrap().predict(512, 0) + cover.solve_dp(512, end, 0.0)[0][0];
        assert!(
            deferred_from_512 > illegal_with_256 + 10_000,
            "test setup must separate legal deferred-512 cost ({deferred_from_512}) from illegal 256 crossover ({illegal_with_256})"
        );
        assert!(
            got.abs_diff(deferred_from_512) <= 8,
            "fallback loop must propagate cur_deferred=true after 512 (got={got}, expected={deferred_from_512}, illegal={illegal_with_256})"
        );

        // Subcase B: `prefill_spans` disables `cover_ready`. Partial terminal catalog
        // `prefill = [128, 256, 512]`, `terminal = [256]` (`max_terminal_cap = 256 < 512`).
        // `constant_stride` picks 256 (cheapest per token, `has_terminal = true`) through 1024
        // and sets `cur_deferred = true`. The fallback loop over 1024..1280 (spanning 1024..1088)
        // must skip 128 and 512 (`!has_terminal`) and price 256 terminally.
        let mut sched_span =
            scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &[128, 256, 512]);
        sched_span.terminal_prefill_graphs(&[256]).unwrap();
        measure(&mut sched_span, GraphKind::Prefill, 128, 30_000);
        measure(&mut sched_span, GraphKind::Prefill, 256, 40_000);
        measure(&mut sched_span, GraphKind::Prefill, 512, 90_000);
        measure(&mut sched_span, GraphKind::TerminalPrefill, 256, 75_000);

        let span_catalog = sched_span.prefill_catalog_costs_for(false);
        let spans = [1024..1088];
        let got_span = RequestScheduler::interval_prefill_ns_for(
            &[],
            &spans,
            &span_catalog,
            0,
            0,
            1280,
        )
        .expect("span fallback must price deferred terminal tail");
        assert_eq!(
            got_span,
            4 * 40_000 + 75_000,
            "deferred span fallback must skip non-terminal 128/512 and run terminal 256"
        );
    }

    #[test]
    fn interval_prefill_pricer_memoized_regimes_match_uncached_dp() {
        let caps = [128usize, 256, 512];
        let endpoints: Vec<usize> = [
            1, 63, 64, 127, 128, 129, 150, 255, 256, 300, 384, 511, 512, 513, 640, 768, 900, 1024,
            1025, 1400, 1535, 1536, 1537, 1700, 2048, 2300, 2560, 3071, 3072, 3073, 3500, 4096,
            4500, 4850,
        ]
        .into_iter()
        .collect();
        let prompt = 5000usize;

        let check_catalog = |label: &str, catalog: &[PrefillCatalogCost], terminal_window: usize| {
            let mut pricer = IntervalPrefillPricer::new(&[], &[], catalog, terminal_window);
            // Reverse endpoint sweep mirrors checkpoint_selection_uncached, alternating
            // ForwardBand (before) and SuffixLimit (after) queries on the same pricer.
            for &right in &[prompt, 3500usize, 2048usize] {
                let whole_cached = pricer.interval_prefill_ns(0, right);
                let whole_uncached = RequestScheduler::interval_prefill_ns_for(
                    &[],
                    &[],
                    catalog,
                    terminal_window,
                    0,
                    right,
                );
                assert_eq!(whole_cached, whole_uncached, "{label} whole 0..{right}");
                let whole = whole_cached.unwrap();
                for &ep in endpoints.iter().rev().filter(|&&ep| ep < right) {
                    let before_cached = pricer
                        .interval_prefill_ns_with_hint(0, ep, TailCacheHint::ForwardBand)
                        .unwrap();
                    let before_uncached = RequestScheduler::interval_prefill_ns_for(
                        &[],
                        &[],
                        catalog,
                        terminal_window,
                        0,
                        ep,
                    )
                    .unwrap();
                    assert_eq!(
                        before_cached, before_uncached,
                        "{label} before 0..{ep} (right={right})"
                    );
                    let after_cached = pricer
                        .interval_prefill_ns_with_hint(ep, right, TailCacheHint::SuffixLimit)
                        .unwrap();
                    let after_uncached = RequestScheduler::interval_prefill_ns_for(
                        &[],
                        &[],
                        catalog,
                        terminal_window,
                        ep,
                        right,
                    )
                    .unwrap();
                    assert_eq!(
                        after_cached, after_uncached,
                        "{label} after {ep}..{right}"
                    );
                    let split = pricer.split_overhead_ns(0, whole, ep, right).unwrap();
                    assert_eq!(
                        split,
                        before_uncached
                            .saturating_add(after_uncached)
                            .saturating_sub(whole),
                        "{label} split 0..{ep}..{right}"
                    );
                }
            }
        };

        // Regime 1: all_fill_constant, no terminal catalog.
        let mut s1 = super::super::tests::scheduler(1, 128, 16);
        s1.prefill_graphs(&caps).unwrap();
        for (c, ns) in [(128, 120_000), (256, 180_000), (512, 310_000)] {
            measure(&mut s1, GraphKind::Prefill, c, ns);
        }
        check_catalog("all_fill_constant", &s1.prefill_catalog_costs_for(false), 0);

        // Regime 2: all_constant with fill slope (`theta[1] > 0, theta[2] == 0`), both
        // without and with SWA terminal_window.
        let mut s2 = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &caps);
        s2.advance_to(s2.now_ns + s2.policy.estimate_ttl_ns + 1).unwrap();
        for &c in &caps {
            observe_prefill(&mut s2, c, c, 0, 50_000 + c as u64 * 1_000);
            observe_prefill(&mut s2, c, c / 4, 0, 50_000 + (c / 4) as u64 * 1_000);
            measure(&mut s2, GraphKind::TerminalPrefill, c, 90_000 + c as u64 * 1_100);
        }
        let cat2 = s2.prefill_catalog_costs_for(false);
        check_catalog("all_constant_fill_terminal_win0", &cat2, 0);
        check_catalog("all_constant_fill_terminal_win256", &cat2, 256);

        // Regime 3a: position-dependent (`theta[2] > 0`), no terminal catalog.
        let mut s3a = super::super::tests::scheduler(1, 128, 16);
        s3a.prefill_graphs(&caps).unwrap();
        for &c in &caps {
            let full_0 = 2_000_000 + c as u64 * 25_000;
            let quarter_0 = 2_000_000 + (c / 4) as u64 * 25_000;
            let full_64k = full_0 + c as u64 * 8_000;
            observe_prefill(&mut s3a, c, c, 0, full_0);
            observe_prefill(&mut s3a, c, c / 4, 0, quarter_0);
            observe_prefill(&mut s3a, c, c, 65_536, full_64k);
        }
        check_catalog("pos_dep_no_terminal", &s3a.prefill_catalog_costs_for(false), 0);

        // Regime 3b: position-dependent (`theta[2] > 0`), full terminal catalog
        // (`all_in_terminal == true`), with terminal_window == 0, 256 (ForwardBand), and
        // 512 (equal to max_capacity, unmemoized fallback).
        let mut s3b = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &caps);
        s3b.advance_to(s3b.now_ns + s3b.policy.estimate_ttl_ns + 1).unwrap();
        for &c in &caps {
            let full_0 = 2_000_000 + c as u64 * 25_000;
            let quarter_0 = 2_000_000 + (c / 4) as u64 * 25_000;
            let full_64k = full_0 + c as u64 * 8_000;
            observe_prefill(&mut s3b, c, c, 0, full_0);
            observe_prefill(&mut s3b, c, c / 4, 0, quarter_0);
            observe_prefill(&mut s3b, c, c, 65_536, full_64k);
            observe_prefill_kind(
                &mut s3b,
                GraphKind::TerminalPrefill,
                c,
                c,
                0,
                full_0 + 400_000,
            );
            observe_prefill_kind(
                &mut s3b,
                GraphKind::TerminalPrefill,
                c,
                c / 4,
                0,
                quarter_0 + 400_000,
            );
            observe_prefill_kind(
                &mut s3b,
                GraphKind::TerminalPrefill,
                c,
                c,
                65_536,
                full_64k + 450_000,
            );
        }
        let cat3b = s3b.prefill_catalog_costs_for(false);
        assert!(
            policy::PrefillCoverCatalog::from_catalog_costs(&cat3b, 0)
                .unwrap()
                .supports_forward_band()
        );
        assert!(
            policy::PrefillCoverCatalog::from_catalog_costs(&cat3b, 256)
                .unwrap()
                .supports_forward_band()
        );
        assert!(
            !policy::PrefillCoverCatalog::from_catalog_costs(&cat3b, 512)
                .unwrap()
                .supports_forward_band()
        );
        check_catalog("pos_dep_full_terminal_win0", &cat3b, 0);
        check_catalog("pos_dep_full_terminal_win256", &cat3b, 256);
        check_catalog("pos_dep_full_terminal_win512", &cat3b, 512);

        // Regime 3c: position-dependent (`theta[2] > 0`), partial terminal catalog (`[256, 512]`),
        // testing ForwardBand (`terminal_window = 128` and `256`) and unmemoized fallback (`0`).
        let mut s3c = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &caps);
        s3c.terminal_prefill_graphs(&[256, 512]).unwrap();
        assert_eq!(s3c.terminal_prefill_window(), 128);
        s3c.advance_to(s3c.now_ns + s3c.policy.estimate_ttl_ns + 1).unwrap();
        for &c in &caps {
            let full_0 = 2_000_000 + c as u64 * 25_000;
            let quarter_0 = 2_000_000 + (c / 4) as u64 * 25_000;
            let full_64k = full_0 + c as u64 * 8_000;
            observe_prefill(&mut s3c, c, c, 0, full_0);
            observe_prefill(&mut s3c, c, c / 4, 0, quarter_0);
            observe_prefill(&mut s3c, c, c, 65_536, full_64k);
        }
        for &c in &[256usize, 512] {
            let full_0 = 2_600_000 + c as u64 * 26_000;
            let quarter_0 = 2_600_000 + (c / 4) as u64 * 26_000;
            let full_64k = full_0 + c as u64 * 9_000;
            observe_prefill_kind(&mut s3c, GraphKind::TerminalPrefill, c, c, 0, full_0);
            observe_prefill_kind(
                &mut s3c,
                GraphKind::TerminalPrefill,
                c,
                c / 4,
                0,
                quarter_0,
            );
            observe_prefill_kind(&mut s3c, GraphKind::TerminalPrefill, c, c, 65_536, full_64k);
        }
        let cat3c = s3c.prefill_catalog_costs_for(false);
        assert!(
            policy::PrefillCoverCatalog::from_catalog_costs(&cat3c, 128)
                .unwrap()
                .supports_forward_band()
        );
        assert!(
            policy::PrefillCoverCatalog::from_catalog_costs(&cat3c, 256)
                .unwrap()
                .supports_forward_band()
        );
        assert!(
            !policy::PrefillCoverCatalog::from_catalog_costs(&cat3c, 0)
                .unwrap()
                .supports_forward_band()
        );
        check_catalog("pos_dep_partial_terminal_win128", &cat3c, 128);
        check_catalog("pos_dep_partial_terminal_win256", &cat3c, 256);
        check_catalog("pos_dep_partial_terminal_win0", &cat3c, 0);

        // Regime 3d: partial terminal catalog with multiple non-terminal shapes (`[128, 256, 384]`
        // non-terminal, `[512]` terminal, `terminal_window = 384`) so non-terminal launches cross
        // directly from `pos < end - max_capacity` into `window_dp`.
        let caps4 = [128usize, 256, 384, 512];
        let mut s3d = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &caps4);
        s3d.terminal_prefill_graphs(&[512]).unwrap();
        assert_eq!(s3d.terminal_prefill_window(), 384);
        s3d.advance_to(s3d.now_ns + s3d.policy.estimate_ttl_ns + 1).unwrap();
        for &c in &caps4 {
            let full_0 = 2_000_000 + c as u64 * 25_000;
            let quarter_0 = 2_000_000 + (c / 4) as u64 * 25_000;
            let full_64k = full_0 + c as u64 * 8_000;
            observe_prefill(&mut s3d, c, c, 0, full_0);
            observe_prefill(&mut s3d, c, c / 4, 0, quarter_0);
            observe_prefill(&mut s3d, c, c, 65_536, full_64k);
        }
        observe_prefill_kind(&mut s3d, GraphKind::TerminalPrefill, 512, 512, 0, 15_500_000);
        observe_prefill_kind(&mut s3d, GraphKind::TerminalPrefill, 512, 128, 0, 5_800_000);
        observe_prefill_kind(
            &mut s3d,
            GraphKind::TerminalPrefill,
            512,
            512,
            65_536,
            20_000_000,
        );
        let cat3d = s3d.prefill_catalog_costs_for(false);
        let cover3d = policy::PrefillCoverCatalog::from_catalog_costs(&cat3d, 384).unwrap();
        assert!(cover3d.supports_forward_band());
        check_catalog("pos_dep_partial_terminal_win384", &cat3d, 384);

        // Direct ForwardBand vs solve_dp parity across both `start_deferred` states and every
        // region boundary (including missing predictors on a subset of shapes).
        let mut cat3c_missing = cat3c.clone();
        cat3c_missing[1].non_terminal = None;
        for (label, cat, win) in [
            ("direct_full_win256", &cat3b, 256usize),
            ("direct_partial_win128", &cat3c, 128),
            ("direct_partial_win256", &cat3c, 256),
            ("direct_partial_win384", &cat3d, 384),
            ("direct_partial_missing_pred", &cat3c_missing, 128),
        ] {
            let cover = policy::PrefillCoverCatalog::from_catalog_costs(cat, win).unwrap();
            assert!(cover.supports_forward_band(), "{label}");
            for start in [0usize, 150, 1024] {
                for start_deferred in [false, true] {
                    let mut fwd = Vec::new();
                    let mut cross = Vec::new();
                    let mut win_dp = Vec::new();
                    for rem in [
                        1usize, 63, 64, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512,
                        513, 639, 640, 641, 768, 895, 896, 897, 1024, 1153, 1536, 1791, 2048,
                    ] {
                        let end = start + rem;
                        if let Some(needed_u) = cover.forward_band_needed_u(start, end) {
                            cover.extend_forward_dp(start, start_deferred, needed_u, &mut fwd);
                        }
                        let (got, _) = cover.query_forward_band(
                            start,
                            end,
                            start_deferred,
                            &fwd,
                            &mut cross,
                            &mut win_dp,
                        );
                        let expected = cover.solve_dp(start, end, 0.0)[0]
                            [usize::from(start_deferred)];
                        assert_eq!(
                            got, expected,
                            "{label} start={start} end={end} start_deferred={start_deferred}"
                        );
                    }
                }
            }
        }

        // Regime 4: large-`unit` single-capacity catalog (`[16384]`, `unit = 16384`,
        // `tail_units = 3`) skips residue-table allocation while preserving exact parity.
        let mut s4 = RequestScheduler::new(
            [13; 32],
            SchedulerLimits {
                max_sequence_tokens: 65_536,
                prefill_chunk_size: 16_384,
                pages: 4_096,
                ..super::super::tests::scheduler(1, 128, 16).limits
            },
            super::super::tests::scheduler(1, 128, 16).capabilities,
        )
        .unwrap();
        s4.prefill_graphs(&[16_384]).unwrap();
        observe_prefill(&mut s4, 16_384, 16_384, 0, 50_000_000);
        observe_prefill(&mut s4, 16_384, 4_096, 0, 20_000_000);
        let cat4 = s4.prefill_catalog_costs_for(false);
        let mut pricer4 = IntervalPrefillPricer::new(&[], &[], &cat4, 0);
        for &ep in &[1usize, 150, 16_383, 16_384, 16_385, 32_768, 49_000] {
            assert_eq!(
                pricer4.interval_prefill_ns_with_hint(0, ep, TailCacheHint::ForwardBand),
                RequestScheduler::interval_prefill_ns_for(&[], &[], &cat4, 0, 0, ep),
                "large_unit before 0..{ep}"
            );
            assert_eq!(
                pricer4.interval_prefill_ns_with_hint(ep, 49_152, TailCacheHint::SuffixLimit),
                RequestScheduler::interval_prefill_ns_for(&[], &[], &cat4, 0, ep, 49_152),
                "large_unit after {ep}..49152"
            );
        }
        assert!(pricer4.rem_tail_entries.is_empty());
        assert!(pricer4.suffix_entries.is_empty());
    }

    #[test]
    fn interval_prefill_all_affine_respects_cur_deferred_transition_guard() {
        // Partial terminal catalog (`prefill = [256, 512]`, `terminal = [512]`,
        // `terminal_prefill_window = 256`) with `all_affine = true` where `512` is cheaper at
        // `pos = 0` (`90 ns/tok`) and would cross flat non-terminal `256` (`100 ns/tok`) at
        // `pos = 1024` (after chunk 1). Because chunk 1 transitions `cur_deferred: false -> true`,
        // `all_affine` must stop before striding across the transition, let chunk 1 update
        // `cur_deferred = true`, and then stride `[512, bound)` in one run without letting
        // now-ineligible non-terminal `256` clip `limit_pos`.
        let mut sched = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &[512]);
        sched.prefill_graphs(&[256, 512]).unwrap();
        assert_eq!(sched.terminal_prefill_window(), 256);
        sched
            .advance_to(sched.now_ns + sched.policy.estimate_ttl_ns + 1)
            .unwrap();
        // 256 (non-terminal): flat 100 ns/tok (25_600 ns at all depths).
        observe_prefill(&mut sched, 256, 256, 0, 25_600);
        observe_prefill(&mut sched, 256, 64, 0, 6_400);
        observe_prefill(&mut sched, 256, 256, 4096, 25_600);
        // 512 (terminal): 90 ns/tok at pos=0 (46_080 ns), slope 5 ns/pos -> crosses 256 at pos=1024.
        observe_prefill(&mut sched, 512, 512, 0, 46_080);
        observe_prefill(&mut sched, 512, 128, 0, 11_520);
        observe_prefill(&mut sched, 512, 512, 4096, 46_080 + 20_480);
        measure(&mut sched, GraphKind::TerminalPrefill, 512, 60_000);

        let catalog = sched.prefill_catalog_costs_for(false);
        let window = sched.terminal_prefill_window();
        let cover = policy::PrefillCoverCatalog::from_catalog_costs(&catalog, window).unwrap();
        let end = 10_240usize;
        STRIDE_RUNS.set(0);
        let got = RequestScheduler::interval_prefill_ns_for(&[], &[], &catalog, window, 0, end)
            .expect("all_affine partial terminal catalog must price");
        let strides = STRIDE_RUNS.get();
        assert_eq!(
            strides, 1,
            "transition guard should step chunk 0 once and stride [512, bound) in a single run"
        );
        let expected_dp =
            catalog[1].non_terminal.unwrap().predict(512, 0) + cover.solve_dp(512, end, 0.0)[0][1];
        let illegal_with_256 =
            catalog[1].non_terminal.unwrap().predict(512, 0) + cover.solve_dp(512, end, 0.0)[0][0];
        assert!(
            expected_dp > illegal_with_256 + 10_000,
            "test must separate deferred-512 ({expected_dp}) from illegal 256 ({illegal_with_256})"
        );
        assert!(
            got.abs_diff(expected_dp) <= 16,
            "all_affine transition guard must match exact deferred DP (got={got}, expected={expected_dp}, illegal={illegal_with_256})"
        );
    }

    #[test]
    fn forced_prompt_endpoint_does_not_latch_cold_multi_chunk_message_budgeting() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        spec.preserve_message_anchor = true;
        let handle = scheduler.admit(spec).unwrap();
        scheduler.require_prompt_endpoint_checkpoint(handle).unwrap();

        // Under zero extra-work fraction, checkpoint_copy_allowed permits only the forced
        // prompt-end Endpoint (not arbitrary Message captures).
        let mut zero_frac = super::super::tests::scheduler(1, 128, 16);
        zero_frac.prefill_graphs(&[128, 256, 512]).unwrap();
        zero_frac
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut zero_spec = super::super::tests::spec(1024, 3);
        zero_spec.message_boundaries = vec![128, 256, 512, 896];
        zero_spec.preserve_message_anchor = true;
        let h_zero = zero_frac.admit(zero_spec).unwrap();
        zero_frac.require_prompt_endpoint_checkpoint(h_zero).unwrap();
        let forced_capture = ArmedCapture {
            snapshot: SnapshotId(0),
            endpoint: 1024,
            role: RetentionRole::Endpoint,
            copy_ns: 0,
            fence: Fence(1),
        };
        assert!(zero_frac.checkpoint_copy_allowed(h_zero, forced_capture).unwrap());
        let non_endpoint_capture = ArmedCapture {
            endpoint: 512,
            role: RetentionRole::Message,
            ..forced_capture
        };
        assert!(!zero_frac
            .checkpoint_copy_allowed(h_zero, non_endpoint_capture)
            .unwrap());
        let non_endpoint_role_at_prompt_end = ArmedCapture {
            role: RetentionRole::Message,
            ..forced_capture
        };
        assert!(!zero_frac
            .checkpoint_copy_allowed(h_zero, non_endpoint_role_at_prompt_end)
            .unwrap());

        // Chunk 0 with exhausted snapshot storage: forced prompt-end Endpoint is selected alongside
        // the preserved interior Anchor, while Message cuts are excluded by storage feasibility.
        linear_costs(&mut scheduler);
        let mut held = Vec::new();
        while let Some(snap) = scheduler.reserve_snapshot(0) {
            held.push(snap);
        }
        let (cold_sel, cold_unknown, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!cold_unknown);
        assert_eq!(
            cold_sel
                .cuts
                .iter()
                .map(|cut| (cut.endpoint, cut.role))
                .collect::<Vec<_>>(),
            vec![(896, RetentionRole::Anchor), (1024, RetentionRole::Endpoint)]
        );
        for snap in held {
            scheduler.release_snapshot(snap);
        }

        // Persist chunk 0 accounting (matching commit_checkpoint_plans) before chunk 1+ progress.
        scheduler.request_mut(handle).unwrap().checkpoints = cold_sel;
        scheduler.request_mut(handle).unwrap().consumed_tokens = 256;

        // Once snapshot storage is free on chunk 1+, selection must re-evaluate and budget
        // remaining earlier Message cuts (512) rather than latching on the forced prompt endpoint.
        linear_costs(&mut scheduler);
        let (warm_sel, warm_unknown, warm_budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!warm_unknown);
        assert!(!warm_budget);
        assert_eq!(
            warm_sel
                .cuts
                .iter()
                .map(|cut| (cut.endpoint, cut.role))
                .collect::<Vec<_>>(),
            vec![
                (512, RetentionRole::Message),
                (896, RetentionRole::Anchor),
                (1024, RetentionRole::Endpoint),
            ]
        );
    }
}
