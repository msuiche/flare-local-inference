/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cost-bounded acquisition of request-local speculative yield observations.

use super::{policy::{Candidate, CurveCache, bits}, utility::LaneValue, *};

impl RequestScheduler {
    #[cfg(test)]
    pub(super) fn optimistic_tokens(&self, request: &LiveRequest, batch: usize, width: usize) -> f64 {
        self.proposal_forecast_tokens(request, batch, width, true)
    }

    pub(super) fn acceptance_probe(&self, ordinary: Candidate,
        values: &[LaneValue; REQUEST_LANES], age_price: f64) -> Option<Candidate> {
        let mut candidates = Vec::new();
        let mut curves = CurveCache::new(true);
        self.packed_round_candidates_with_curves(&mut candidates, values, age_price, true, &mut curves);
        self.mixed_candidates_with_curves(&mut candidates, values, age_price, true, None, &mut curves);
        let count = self.prune_padding(&mut candidates);
        // Round lengths depend only on the candidate, so each is estimated once.
        let widths = |candidate: Candidate, optimistic: bool| -> [usize; REQUEST_LANES] {
            let speculative = matches!(candidate.kind, GraphKind::Speculative | GraphKind::Mixed);
            let estimated = (speculative && candidate.host_lengths.is_none() && candidate.packed_token_capacity != 0)
                .then(|| self.prefix_lengths_with_values(candidate.mask, candidate.batch, candidate.draft_tokens,
                    candidate.capacity, candidate.packed_token_capacity, false, values, optimistic));
            std::array::from_fn(|slot| {
                if candidate.mask & (1 << slot) == 0 || candidate.prefill_slot == Some(slot) || !speculative {
                    1
                } else if let Some(lengths) = candidate.host_lengths {
                    usize::from(lengths[slot])
                } else if let Some(lengths) = estimated {
                    lengths[slot]
                } else {
                    self.speculative_tokens(self.slots[slot].request.as_ref().unwrap(), candidate.capacity)
                }
            })
        };
        let ordinary_widths = widths(ordinary, false);
        let eligible_probe = |candidate: Candidate, widths: &[usize; REQUEST_LANES]| {
            bits(candidate.mask).any(|slot| {
                let request = self.slots[slot].request.as_ref().unwrap();
                let width = widths[slot];
                width > ordinary_widths[slot]
                    && request.max_new_tokens - request.generated_tokens > width as u32
                    && self.limits.max_sequence_tokens - request.scheduled_consumed as usize > width
            })
        };
        let ucb = candidates[..count].iter().copied()
            .filter(|candidate| {
                candidate.rate.duration_ns != 0
                    && candidate.rate.compare(ordinary.rate).is_gt()
            })
            .map(|candidate| (candidate, widths(candidate, true)))
            .filter(|(candidate, widths)| eligible_probe(*candidate, widths))
            .max_by(|(a, a_widths), (b, b_widths)| {
                let gain = |candidate: &Candidate| (candidate.rate.score - ordinary.rate.score) / candidate.rate.duration_ns as f64;
                let information = |candidate: &Candidate, widths: &[usize; REQUEST_LANES]| bits(candidate.mask).flat_map(|slot| {
                    (ordinary_widths[slot] - 1..widths[slot] - 1)
                        .map(move |depth| self.speculative_information(self.slots[slot].request.as_ref().unwrap(), depth))
                }).fold(f64::INFINITY, f64::min);
                gain(a).total_cmp(&gain(b))
                    .then_with(|| information(b, b_widths).total_cmp(&information(a, a_widths)))
                    .then(b.rate.duration_ns.cmp(&a.rate.duration_ns))
                    .then(b.batch.cmp(&a.batch)).then(b.capacity.cmp(&a.capacity)).then(b.mask.cmp(&a.mask))
            }).map(|(candidate, _)| candidate);
        if ucb.is_some() || ordinary.kind != GraphKind::Speculative || ordinary.draft_tokens != 0 {
            return ucb;
        }
        // Width-one ordinary rounds produce zero draft observations, so stale high-information
        // failure history can keep UCB below ordinary.rate for hundreds of tokens. Once the
        // funded acceptance budget is ready, allow the highest-optimistic-value-rate measured
        // speculative width (> 1) for the same cohort to probe draft survival without exceeding
        // the 1% acceptance budget.
        candidates[..count].iter().copied()
            .filter(|candidate| {
                candidate.kind == GraphKind::Speculative
                    && candidate.draft_tokens > 0
                    && candidate.capacity > 1
                    && candidate.rate.duration_ns != 0
                    && candidate.mask == ordinary.mask
            })
            .map(|candidate| (candidate, widths(candidate, true)))
            .filter(|(candidate, widths)| eligible_probe(*candidate, widths))
            .max_by(|(a, _), (b, _)| {
                a.rate
                    .compare(b.rate)
                    .then(a.capacity.cmp(&b.capacity))
                    .then(a.packed_token_capacity.cmp(&b.packed_token_capacity))
                    .then(b.batch.cmp(&a.batch))
            })
            .map(|(candidate, _)| candidate)
    }
}
