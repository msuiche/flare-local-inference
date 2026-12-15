/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Fence, ScheduledStep, cost};
use crate::{Result, execution::ExecutionTiming};

pub(super) const CREDIT_CAP_NS: f64 = 5_000_000.0;
const INCOME_RATE: f64 = 0.002 / 0.998;
const ACCEPTANCE_INCOME_RATE: f64 = 0.01 / 0.99;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PlanOrigin<K = cost::Key> {
    #[default]
    Ordinary,
    Discovery,
    RefreshStart(K),
    /// Funded acceptance probe carrying the displaced ordinary candidate's measured duration (ns).
    AcceptanceStart(u64),
}

impl<K: Copy> PlanOrigin<K> {
    pub fn is_probe(self) -> bool {
        !matches!(self, Self::Ordinary | Self::Discovery)
    }

    pub fn is_acceptance(self) -> bool {
        matches!(self, Self::AcceptanceStart(_))
    }
}

#[derive(Default)]
pub(super) struct RefreshState {
    pub credit_ns: f64,
    pub acceptance_credit_ns: f64,
    active: bool,
}

impl RefreshState {
    #[cfg(test)]
    pub(super) fn active(&self) -> bool { self.active }

    pub fn ready(&self) -> bool {
        !self.active && self.credit_ns >= CREDIT_CAP_NS
    }

    pub fn acceptance_ready(&self) -> bool {
        !self.active && self.acceptance_credit_ns >= CREDIT_CAP_NS
    }

    pub fn validate<K: Copy>(&self, origin: PlanOrigin<K>) -> Result<()> {
        match origin {
            PlanOrigin::RefreshStart(_) if !self.ready() => Err("refresh requires full credit and no active episode".into()),
            PlanOrigin::AcceptanceStart(_) if !self.acceptance_ready() => Err("acceptance learning requires full credit and no active episode".into()),
            _ => Ok(()),
        }
    }

    pub fn commit_origin<K: Copy>(&mut self, origin: PlanOrigin<K>) {
        if origin.is_probe() { self.active = true; }
    }

    pub fn commit(&mut self, origin: PlanOrigin, _fence: Fence, _step: &ScheduledStep) {
        self.commit_origin(origin);
    }

    pub fn validate_completion<K: Copy>(&self, origin: PlanOrigin<K>, timing: ExecutionTiming) -> Result<()> {
        self.validate_completion_for(origin, timing, false)
    }

    /// When `allow_queued_gpu` is true (pipelined `Speculative` probes), accept
    /// `timing.queued == true` provided per-frame CUDA event timing (`gpu_ns > 0`) is present;
    /// reject queued wall-only intervals that lack isolated GPU event measurements.
    pub fn validate_completion_for<K: Copy>(
        &self,
        origin: PlanOrigin<K>,
        timing: ExecutionTiming,
        allow_queued_gpu: bool,
    ) -> Result<()> {
        let has_gpu_timing = cost::observed_duration_ns(timing).is_some();
        let queued_disallowed = timing.queued && !(allow_queued_gpu && has_gpu_timing);
        if origin.is_probe() && (queued_disallowed || (!has_gpu_timing && timing.wall_ns == 0)) {
            return Err("probe completion requires an isolated measured interval".into());
        }
        Ok(())
    }

    pub fn complete<K: Copy>(&mut self, origin: PlanOrigin<K>, timing: ExecutionTiming) {
        match origin {
            PlanOrigin::Ordinary => {
                if let Some(duration) = cost::observed_duration_ns(timing) {
                    self.credit_ns = CREDIT_CAP_NS.min(self.credit_ns + INCOME_RATE * duration as f64);
                    self.acceptance_credit_ns = CREDIT_CAP_NS.min(self.acceptance_credit_ns + ACCEPTANCE_INCOME_RATE * duration as f64);
                }
            }
            PlanOrigin::Discovery => {}
            PlanOrigin::AcceptanceStart(baseline_ns) => {
                let duration = cost::observed_duration_ns(timing).unwrap_or(timing.wall_ns);
                // Charge incremental probe overhead beyond the displaced ordinary choice,
                // floored at min(duration, CREDIT_CAP_NS) so a noisy baseline never makes probes free.
                let floor = duration.min(CREDIT_CAP_NS as u64);
                let charge = duration.saturating_sub(baseline_ns).max(floor);
                self.acceptance_credit_ns -= charge as f64;
                self.active = false;
            }
            PlanOrigin::RefreshStart(_) => {
                let duration = cost::observed_duration_ns(timing).unwrap_or(timing.wall_ns);
                self.credit_ns -= duration as f64;
                self.active = false;
            }
        }
    }

    pub fn abort(&mut self) {
        self.active = false;
        self.credit_ns = self.credit_ns.min(0.0);
        self.acceptance_credit_ns = self.acceptance_credit_ns.min(0.0);
    }
}
