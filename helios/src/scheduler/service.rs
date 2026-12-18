/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Completion-timed service accounting for prepared graph submissions.

use super::{utility::ServicePrice, *};
use crate::execution::ExecutionTiming;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ServiceAccounting {
    pub tokens: Option<ServicePrice>,
    pub deliveries: Option<ServicePrice>,
    pub prefill_rate: Option<f64>,
    pending_delivery: Option<DeliveryObservation>,
}

#[derive(Clone, Copy, Debug)]
struct DeliveryObservation {
    fence: Fence,
    before: ServicePrice,
    duration_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DeliveryReference {
    /// Expected excluded wait per served round under the batch-feasible reference: `(K - b) * T / b`.
    pub excluded_wait_ms: f64,
    /// Fraction of wall time served under the batch-feasible reference: `b / K`.
    pub served_share: f64,
}

#[derive(Clone, Copy)]
pub(super) struct ServiceParticipant {
    pub(super) handle: RequestHandle,
    pub(super) token_rate: Option<f64>,
    pub(super) delivery_rate: Option<f64>,
}

impl ServiceAccounting {
    pub fn clear_pending_delivery(&mut self) {
        self.pending_delivery = None;
    }

    pub fn arm_pending_delivery(
        &mut self,
        fence: Fence,
        duration_ms: f64,
        delivery_rate: Option<f64>,
    ) {
        if let (Some(price), Some(_)) = (self.deliveries, delivery_rate) {
            self.pending_delivery = Some(DeliveryObservation {
                fence,
                before: price,
                duration_ms,
            });
        } else if self.deliveries.is_none() {
            self.pending_delivery = Some(DeliveryObservation {
                fence,
                before: ServicePrice::initial(1.0),
                duration_ms,
            });
        }
    }

    pub fn observe_interval(
        &mut self,
        duration_ms: f64,
        delivered_work: f64,
        token_rate: Option<f64>,
        delivered_delivery_ms: f64,
        delivery_rate: Option<f64>,
        adaptation_ms: f64,
    ) {
        if let (Some(price), Some(rate)) = (&mut self.tokens, token_rate) {
            price.observe(duration_ms, delivered_work, rate, adaptation_ms);
        }
        if let (Some(price), Some(_)) = (&mut self.deliveries, delivery_rate) {
            price.observe(duration_ms, delivered_delivery_ms, 1.0, adaptation_ms);
        }
    }

    pub fn publish(&mut self, fence: Fence, adaptation_ms: f64) {
        if let Some(observation) = self.pending_delivery.take() {
            debug_assert_eq!(observation.fence, fence);
            let mut price = observation.before;
            price.observe(
                observation.duration_ms,
                observation.duration_ms,
                1.0,
                adaptation_ms,
            );
            self.deliveries = Some(price);
        }
    }
}

impl RequestScheduler {
    pub(super) fn delivery_references(
        &self,
        rates: &[Option<f64>; REQUEST_LANES],
    ) -> [Option<DeliveryReference>; REQUEST_LANES] {
        self.delivery_references_and_decode_batch(rates).0
    }

    /// Computes batch-feasible delivery references for all delivery-eligible slots
    /// together with the incumbent decode cohort's fastest round work-time
    /// `b_served * T_dec` (in stream-ms, or `0.0` when no measured decoder is active).
    pub(super) fn delivery_references_and_decode_batch(
        &self,
        rates: &[Option<f64>; REQUEST_LANES],
    ) -> ([Option<DeliveryReference>; REQUEST_LANES], f64) {
        let count = rates.iter().flatten().count() as f64;
        let mut references = rates.map(|r| {
            r.map(|r| DeliveryReference {
                excluded_wait_ms: (count - 1.0).max(0.0) / r,
                served_share: (1.0 / count).min(1.0),
            })
        });
        let mut best_decode = (f64::INFINITY, 0.0f64, 0u64);
        let family = |r: &LiveRequest| match r.phase {
            RequestPhase::Decode if self.speculative_widths.is_empty() => Some(GraphKind::Decode),
            RequestPhase::Decode => Some(GraphKind::Speculative),
            RequestPhase::Resume => Some(GraphKind::Resume),
            RequestPhase::Snapshot if policy::terminal_cleanup(r) => Some(GraphKind::Snapshot),
            _ => None,
        };
        for kind in [
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Resume,
            GraphKind::Snapshot,
        ] {
            let mask = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(slot, entry)| {
                    entry
                        .request
                        .as_ref()
                        .filter(|r| rates[slot].is_some() && family(r) == Some(kind))
                        .map(|_| 1u64 << slot)
                })
                .fold(0, |a, b| a | b);
            let streams = mask.count_ones() as usize;
            if streams == 0 {
                continue;
            }
            let mut best = [(f64::INFINITY, 0.0f64); REQUEST_LANES];
            let update_slot = |best: &mut [(f64, f64); REQUEST_LANES],
                               slot: usize,
                               nanos: u64,
                               served: usize| {
                if nanos == 0 || served == 0 {
                    return;
                }
                let served = served as f64;
                let cost = nanos as f64 / 1e6 / served;
                if cost < best[slot].0 || (cost == best[slot].0 && served > best[slot].1) {
                    best[slot] = (cost, served);
                }
            };
            let mut consider_decode = |nanos: u64, served: usize| {
                if !matches!(kind, GraphKind::Decode | GraphKind::Speculative)
                    || nanos == 0
                    || served == 0
                {
                    return;
                }
                let served = served as f64;
                let cost = nanos as f64 / 1e6 / served;
                if cost < best_decode.0 || (cost == best_decode.0 && served > best_decode.1) {
                    best_decode = (cost, served, nanos);
                }
            };
            let consider = |best: &mut [(f64, f64); REQUEST_LANES],
                            nanos: u64,
                            batch: usize,
                            eligible: u64| {
                let served = batch.min(eligible.count_ones() as usize);
                if nanos == 0 || served == 0 {
                    return;
                }
                for slot in policy::bits(eligible) {
                    update_slot(best, slot, nanos, served);
                }
            };
            if matches!(kind, GraphKind::Speculative) {
                let spec_bin = self.active_spec_bin_for_mask(mask);
                if self.speculative_fixed_width.is_some() {
                    let mut eligible_lanes = [(0usize, 0usize); REQUEST_LANES];
                    let mut sorted_lengths = [0usize; REQUEST_LANES];
                    for shape in self.costs.packed_round_shapes_for_bin(spec_bin) {
                        if shape.nanos == 0 {
                            continue;
                        }
                        let ns = shape.nanos;
                        let mut n = 0usize;
                        let mut total_tokens = 0usize;
                        for slot in policy::bits(mask) {
                            let length = self.speculative_tokens(
                                self.slots[slot].request.as_ref().unwrap(),
                                shape.width,
                            );
                            if shape.drafts + 1 >= length && shape.tokens >= length {
                                eligible_lanes[n] = (slot, length);
                                sorted_lengths[n] = length;
                                total_tokens += length;
                                n += 1;
                            }
                        }
                        if n == 0 {
                            continue;
                        }
                        if total_tokens <= shape.tokens {
                            let served = shape.batch.min(n);
                            consider_decode(ns, served);
                            for &(slot, _) in &eligible_lanes[..n] {
                                update_slot(&mut best, slot, ns, served);
                            }
                        } else {
                            let lengths = &mut sorted_lengths[..n];
                            lengths.sort_unstable();
                            let (mut max_served, mut used) = (0usize, 0usize);
                            for &length in lengths.iter() {
                                if max_served < shape.batch && used + length <= shape.tokens {
                                    used += length;
                                    max_served += 1;
                                } else {
                                    break;
                                }
                            }
                            consider_decode(ns, max_served);
                            for &(slot, lane_len) in &eligible_lanes[..n] {
                                let (mut served, mut used, mut skipped_self) =
                                    (1usize, lane_len, false);
                                for &length in lengths.iter() {
                                    if !skipped_self && length == lane_len {
                                        skipped_self = true;
                                        continue;
                                    }
                                    if served < shape.batch && used + length <= shape.tokens {
                                        used += length;
                                        served += 1;
                                    } else {
                                        break;
                                    }
                                }
                                update_slot(&mut best, slot, ns, served);
                            }
                        }
                    }
                } else {
                    for &(batch, ref widths) in &self.speculative_catalog {
                        for &width in widths {
                            if let Some(ns) =
                                self.costs.packed_round_duration_for_bin(spec_bin, batch, width)
                            {
                                consider(&mut best, ns, batch, mask);
                                consider_decode(ns, batch.min(streams));
                            }
                        }
                    }
                }
            } else {
                for &batch in self.costs.batches(kind) {
                    if let Some(ns) = self.costs.duration(kind, batch, 1) {
                        consider(&mut best, ns, batch, mask);
                        consider_decode(ns, batch.min(streams));
                    }
                }
            }
            if matches!(kind, GraphKind::Decode | GraphKind::Speculative) {
                for &(batch, width, prefill) in &self.mixed_catalog {
                    if let Some(ns) = self
                        .costs
                        .mixed_duration(batch, width, prefill, 0, 0)
                        .filter(|ns| *ns > 0)
                    {
                        consider(&mut best, ns, batch, mask);
                    }
                }
            }
            for (slot, reference) in references.iter_mut().enumerate() {
                let (per_delivery_ms, served) = best[slot];
                if mask & (1 << slot) != 0 && per_delivery_ms.is_finite() {
                    *reference = Some(DeliveryReference {
                        excluded_wait_ms: (count - served).max(0.0) * per_delivery_ms,
                        served_share: (served / count).min(1.0),
                    });
                }
            }
        }
        let incumbent_decode_batch_ms = if best_decode.0.is_finite() {
            best_decode.1 * (best_decode.2 as f64 / 1e6)
        } else {
            0.0
        };
        (references, incumbent_decode_batch_ms)
    }

    /// Individually feasible service rates, in tokens and deliveries per millisecond.
    /// Unknown or expired graph times contribute no normalization evidence.
    pub(super) fn service_rates(&self, request: &LiveRequest) -> (Option<f64>, Option<f64>) {
        let mut token_rate = 0.0f64;
        let mut delivery_rate = 0.0f64;
        let prefill = request.consumed_tokens < request.prompt_tokens as u64;
        // A prefill stops at the same estimated cut whatever capacity is tried, so it is
        // selected once here rather than once per capacity and mixed shape.
        let cut = if prefill {
            self.estimated_checkpoint_cut(request)
        } else {
            None
        };
        let mut consider = |kind, batch, capacity, tokens: f64, delivery: bool| {
            let ns = if kind == GraphKind::Speculative {
                self.speculative_duration(request, batch, capacity)
            } else { self.costs.duration(kind, batch, capacity) };
            if let Some(ns) = ns.filter(|n| *n > 0)
            {
                let per_ms = 1e6 / ns as f64;
                token_rate = token_rate.max(tokens * per_ms);
                if delivery {
                    delivery_rate = delivery_rate.max(per_ms);
                }
            }
        };
        if policy::terminal_cleanup(request) {
            for &batch in self.costs.batches(GraphKind::Snapshot) {
                consider(GraphKind::Snapshot, batch, 1, 0.0, true);
            }
        } else if prefill {
            let start = request.consumed_tokens as usize;
            let catalog = if request.prompt_logprobs {
                &self.scored_prefill_catalog
            } else {
                &self.prefill_catalog
            };
            let terminal_only = if self.has_active_age_priced_stream() {
                self.prefill_must_complete_terminally_from(request, start, cut)
            } else {
                self.prefill_requires_terminal_completion_from(request, start, cut)
            };
            // Padding dominance offers the planner only the smallest capacity for a given
            // kind and prefill work, so only the smallest measured capacity may set the
            // normalizer. A larger graph can predict a much shorter time for the same small
            // fill than the graph the planner runs. The catalog is ascending and work does not
            // decrease with capacity, so the last counted work per kind identifies repeats.
            let mut counted_work = [0usize; 3];
            for &capacity in catalog {
                let work = self.prefill_work_from(request, start, capacity, cut);
                if work == 0 {
                    continue;
                }
                let first_output = request.prefill_emits_token(start + work);
                let kind = self.resolve_prefill_kind_from(request, start, capacity, work, cut);
                if terminal_only && kind == GraphKind::Prefill {
                    continue;
                }
                let counted = &mut counted_work[match kind {
                    GraphKind::Prefill => 0,
                    GraphKind::TerminalPrefill => 1,
                    GraphKind::ScoredPrefill => 2,
                    _ => unreachable!("resolve_prefill_kind_from returns a prefill kind"),
                }];
                if *counted == work {
                    continue;
                }
                if let Some(ns) = self
                    .costs
                    .prefill_duration(kind, capacity, work, request.consumed_tokens)
                    .filter(|n| *n > 0)
                {
                    *counted = work;
                    let per_ms = 1e6 / ns as f64;
                    token_rate = token_rate.max((work as f64 + f64::from(first_output)) * per_ms);
                }
            }
        } else {
            let mut curve: Option<(u64, Vec<f64>)> = None;
            if request.generated_tokens == 0 {
                for &batch in self.costs.batches(GraphKind::Resume) {
                    consider(GraphKind::Resume, batch, 1, 1.0, true);
                }
            } else if request.generated_tokens < request.max_new_tokens {
                if self.speculative_widths.is_empty() {
                    for &batch in self.costs.batches(GraphKind::Decode) {
                        consider(GraphKind::Decode, batch, 1, 1.0, true);
                    }
                } else {
                    for &(batch, ref widths) in &self.speculative_catalog {
                        let alpha_bits = self.policy.alpha_for_batch(batch).to_bits();
                        for &width in widths {
                            let tokens = self.speculative_tokens(request, width);
                            if tokens > 0 {
                                if curve.as_ref().is_none_or(|(bits, _)| *bits != alpha_bits) {
                                    curve = Some((alpha_bits, self.powered_curve(request, batch, false)));
                                }
                                consider(
                                    GraphKind::Speculative,
                                    batch,
                                    width,
                                    super::rounds::forecast_tokens(&curve.as_ref().unwrap().1, tokens),
                                    true,
                                );
                            }
                        }
                    }
                }
            }
        }
        if !policy::terminal_cleanup(request) {
            if prefill {
                let start = request.consumed_tokens as usize;
                if !self.mixed_prefill_catalog.is_empty()
                    && !request.prompt_logprobs
                    && !request.deferred_prefill
                    && !self.prefill_requires_terminal_completion_from(request, start, cut)
                {
                    // Mixed shapes follow the same rule. For a request alone, padding dominance
                    // removes a shape when another with no more rows, no wider decode, and no
                    // larger prompt capacity does the same prefill work, so a shape counts only if
                    // no such measured shape was counted. `mixed_prefill_catalog` ascends in prompt
                    // capacity, then rows, then decode width: shapes with equal work are adjacent
                    // and each follows every shape that can dominate it. `narrowest[rows]` is the
                    // narrowest decode width counted with that many rows for the current work.
                    let mut narrowest = [usize::MAX; REQUEST_LANES + 1];
                    let mut counted_work = 0;
                    for &(capacity, batch, width) in &self.mixed_prefill_catalog {
                        let work = self.prefill_work_from(request, start, capacity, cut);
                        if work == 0 {
                            continue;
                        }
                        if work != counted_work {
                            counted_work = work;
                            narrowest = [usize::MAX; REQUEST_LANES + 1];
                        }
                        if narrowest[..=batch].iter().any(|&counted| counted <= width) {
                            continue;
                        }
                        let Some(predictor) = self
                            .costs
                            .mixed_entry(batch, width, capacity)
                            .flatten()
                        else {
                            continue;
                        };
                        let ns = predictor.predict(work, request.consumed_tokens);
                        if ns > 0 {
                            narrowest[batch] = width;
                            let per_ms = 1e6 / ns as f64;
                            let first = request.prefill_emits_token(start + work);
                            token_rate = token_rate.max((work as f64 + f64::from(first)) * per_ms);
                        }
                    }
                }
            } else if request.generated_tokens > 0
                && request.generated_tokens < request.max_new_tokens
            {
                let mut mixed_curve: Option<(u64, Vec<f64>)> = None;
                for &(batch, width, capacity) in &self.mixed_catalog {
                    let Some(predictor) = self
                        .costs
                        .mixed_entry(batch, width, capacity)
                        .flatten()
                    else {
                        continue;
                    };
                    let ns = predictor.predict(0, 0);
                    let tokens = self.speculative_tokens(request, width);
                    if tokens > 0 && ns > 0 {
                        let per_ms = 1e6 / ns as f64;
                        let expected = if self.speculative_widths.is_empty() {
                            1.0
                        } else {
                            let alpha_bits = self.policy.alpha_for_batch(batch).to_bits();
                            if mixed_curve.as_ref().is_none_or(|(bits, _)| *bits != alpha_bits) {
                                mixed_curve =
                                    Some((alpha_bits, self.powered_curve(request, batch, false)));
                            }
                            super::rounds::forecast_tokens(&mixed_curve.as_ref().unwrap().1, tokens)
                        };
                        token_rate = token_rate.max(expected * per_ms);
                        delivery_rate = delivery_rate.max(per_ms);
                    }
                }
            }
        }
        (
            (token_rate > 0.0).then_some(token_rate),
            (delivery_rate > 0.0).then_some(delivery_rate),
        )
    }

    pub(super) fn projected_service(&self, request: &LiveRequest) -> ServiceAccounting {
        let mut service = request.accounting.service;
        for submission in self.submissions.values() {
            let Some(participant) = submission.participants[request.handle.slot as usize]
                .filter(|p| p.handle == request.handle)
            else {
                continue;
            };
            let dt = submission.estimated_duration_ns as f64 / 1e6;
            if dt <= 0.0 {
                continue;
            }
            let (tokens, delivery) = match &submission.payload {
                SubmissionPayload::Text(sub) => {
                    let lane = sub
                        .step
                        .lanes
                        .iter()
                        .find(|l| l.request == request.handle);
                    match (sub.step.kind, lane) {
                        (
                            GraphKind::Prefill
                            | GraphKind::TerminalPrefill
                            | GraphKind::ScoredPrefill,
                            Some(l),
                        ) => (l.tokens as f64, 0.0),
                        (GraphKind::Decode | GraphKind::Speculative, Some(_)) => {
                            (sub.expected_tokens[request.handle.slot as usize], dt)
                        }
                        _ => (0.0, 0.0),
                    }
                }
                SubmissionPayload::Diffusion(_) => (0.0, 0.0),
            };
            service.observe_interval(
                dt,
                tokens,
                participant.token_rate,
                delivery,
                participant.delivery_rate,
                self.policy.adaptation_ms,
            );
        }
        service
    }

    /// Shared service-price adaptation time constant across all active slots.
    /// Diffusion-only cores and omni cores with no active text requests use
    /// `diff.policy.adaptation_ms` so diffusion bursts do not collapse to
    /// round-robin under text's 100 ms timescale; when text requests are active
    /// on an omni core, all contenders integrate GPU-time share on
    /// `self.policy.adaptation_ms`.
    pub(super) fn service_adaptation_ms(&self) -> f64 {
        let has_live_text = self.text_enabled && self.slots.iter().any(|slot| slot.request.is_some());
        if has_live_text {
            self.policy.adaptation_ms
        } else {
            self.diffusion
                .as_ref()
                .map_or(self.policy.adaptation_ms, |diff| diff.policy.adaptation_ms)
        }
    }

    pub(super) fn projected_diffusion_service(
        &self,
        request: &diffusion::LiveDiffusionRequest,
    ) -> ServiceAccounting {
        let mut service = request.service;
        if self.diffusion.is_none() {
            return service;
        }
        let adaptation_ms = self.service_adaptation_ms();
        for submission in self.submissions.values() {
            let Some(participant) = submission.participants[request.handle.slot as usize]
                .filter(|p| p.handle == request.handle)
            else {
                continue;
            };
            let dt = submission.estimated_duration_ns as f64 / 1e6;
            if dt <= 0.0 {
                continue;
            }
            let (work, delivery) = match &submission.payload {
                SubmissionPayload::Diffusion(sub) => {
                    let work = sub
                        .solo_work_ms
                        .iter()
                        .find(|(h, _)| *h == request.handle)
                        .map_or(0.0, |&(_, solo)| if solo > 0.0 { solo } else { dt });
                    let delivery = if sub.step.kind == GraphKind::DiffusionDenoise && work > 0.0 {
                        dt
                    } else {
                        0.0
                    };
                    (work, delivery)
                }
                SubmissionPayload::Text(_) => (0.0, 0.0),
            };
            service.observe_interval(
                dt,
                work,
                participant.token_rate,
                delivery,
                participant.delivery_rate,
                adaptation_ms,
            );
        }
        service
    }

    pub(super) fn service_participants(&mut self) -> [Option<ServiceParticipant>; REQUEST_LANES] {
        let mut participants = [None; REQUEST_LANES];
        let mut text_delivery_rates = [None; REQUEST_LANES];
        let mut count = 0usize;
        for (slot, entry) in self.slots.iter().enumerate() {
            if let Some(request) = entry
                .request
                .as_ref()
                .filter(|r| !matches!(r.phase, RequestPhase::Inbound | RequestPhase::Finishing))
            {
                count += 1;
                let (token_rate, delivery_rate) = self.service_rates(request);
                text_delivery_rates[slot] = delivery_rate;
                participants[slot] = Some(ServiceParticipant {
                    handle: request.handle,
                    token_rate,
                    delivery_rate,
                });
            } else if let Some(req) = entry.diffusion.as_ref() {
                count += 1;
                let delivery_rate = (req.phase == diffusion::DiffusionPhase::Denoise).then_some(1.0);
                participants[slot] = Some(ServiceParticipant {
                    handle: req.handle,
                    token_rate: Some(1.0),
                    delivery_rate,
                });
            }
        }
        let references = self.delivery_references(&text_delivery_rates);
        for (slot, participant) in participants
            .iter()
            .enumerate()
            .filter_map(|(s, p)| p.map(|p| (s, p)))
        {
            if let Some(request) = self.slots[slot]
                .request
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            {
                let prefill = request.consumed_tokens < request.prompt_tokens as u64;
                let service = &mut request.accounting.service;
                if let Some(rate) = participant.token_rate {
                    let price = service
                        .tokens
                        .get_or_insert_with(|| ServicePrice::initial(rate / count as f64));
                    if prefill {
                        if let Some(previous) = service.prefill_rate {
                            price.rebase(previous, rate);
                        }
                        service.prefill_rate = Some(rate);
                    } else if let Some(previous) = service.prefill_rate.take() {
                        price.rebase_upward(previous, rate);
                    }
                } else if !prefill {
                    service.prefill_rate = None;
                }
                if let Some(reference) = references[slot] {
                    service
                        .deliveries
                        .get_or_insert_with(|| ServicePrice::initial(reference.served_share));
                }
            }
        }
        participants
    }

    pub(super) fn observe_service(
        &mut self,
        fence: Fence,
        participants: &[Option<ServiceParticipant>; REQUEST_LANES],
        useful_tokens: &[u64; REQUEST_LANES],
        timing: ExecutionTiming,
    ) {
        for slot in &mut self.slots {
            if let Some(request) = slot.request.as_mut() {
                request.accounting.service.clear_pending_delivery();
            }
            if let Some(req) = slot.diffusion.as_mut() {
                req.pending_publication_fence = None;
                req.service.clear_pending_delivery();
            }
        }
        let Some(ns) = cost::observed_duration_ns(timing) else {
            return;
        };
        let duration_ms = ns as f64 / 1e6;
        let adaptation_ms = self.service_adaptation_ms();
        for participant in participants.iter().flatten() {
            let slot_idx = participant.handle.slot as usize;
            if let Some(request) = self.slots[slot_idx]
                .request
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            {
                let output = request.accounting.pending_publication_fence == Some(fence)
                    && useful_tokens[slot_idx] > 0;
                let service = &mut request.accounting.service;
                if output {
                    service.arm_pending_delivery(fence, duration_ms, participant.delivery_rate);
                }
                service.observe_interval(
                    duration_ms,
                    useful_tokens[slot_idx] as f64,
                    participant.token_rate,
                    0.0,
                    participant.delivery_rate,
                    adaptation_ms,
                );
            } else if let Some(req) = self.slots[slot_idx]
                .diffusion
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            {
                req.service.observe_interval(
                    duration_ms,
                    0.0,
                    participant.token_rate,
                    0.0,
                    participant.delivery_rate,
                    adaptation_ms,
                );
            }
        }
    }

    pub(super) fn observe_diffusion_service(
        &mut self,
        fence: Fence,
        participants: &[Option<ServiceParticipant>; REQUEST_LANES],
        solo_work_ms: &[(RequestHandle, f64)],
        timing: ExecutionTiming,
    ) {
        for slot in &mut self.slots {
            if let Some(request) = slot.request.as_mut() {
                request.accounting.service.clear_pending_delivery();
            }
        }
        let Some(ns) = cost::observed_duration_ns(timing) else {
            return;
        };
        let duration_ms = ns as f64 / 1e6;
        let adaptation_ms = self.service_adaptation_ms();
        for participant in participants.iter().flatten() {
            let slot_idx = participant.handle.slot as usize;
            if let Some(req) = self.slots[slot_idx]
                .diffusion
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            {
                let delivered = solo_work_ms
                    .iter()
                    .find(|(h, _)| *h == participant.handle)
                    .map_or(0.0, |&(_, work)| if work > 0.0 { work } else { duration_ms });
                let produced_output = req.pending_publication_fence == Some(fence);
                if produced_output {
                    req.service.arm_pending_delivery(
                        fence,
                        duration_ms,
                        participant.delivery_rate,
                    );
                }
                req.service.observe_interval(
                    duration_ms,
                    delivered,
                    participant.token_rate,
                    0.0,
                    participant.delivery_rate,
                    adaptation_ms,
                );
            } else if let Some(request) = self.slots[slot_idx]
                .request
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            {
                request.accounting.service.observe_interval(
                    duration_ms,
                    0.0,
                    participant.token_rate,
                    0.0,
                    participant.delivery_rate,
                    adaptation_ms,
                );
            }
        }
    }
}
