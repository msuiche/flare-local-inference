/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Sampling-parameter clamps observed while preparing requests, and the counters
//! that report them.

use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, Ordering},
};

/// A sampling parameter that a request sets and the loaded core bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::server) enum SamplingParameter {
    Temperature,
    TopP,
    TopK,
    MinP,
    RepetitionPenalty,
    PresencePenalty,
    FrequencyPenalty,
}

impl SamplingParameter {
    pub(in crate::server) const ALL: [Self; 7] = [
        Self::Temperature,
        Self::TopP,
        Self::TopK,
        Self::MinP,
        Self::RepetitionPenalty,
        Self::PresencePenalty,
        Self::FrequencyPenalty,
    ];

    /// Request field name, which is also the Prometheus `parameter` label value.
    pub(in crate::server) const fn name(self) -> &'static str {
        match self {
            Self::Temperature => "temperature",
            Self::TopP => "top_p",
            Self::TopK => "top_k",
            Self::MinP => "min_p",
            Self::RepetitionPenalty => "repetition_penalty",
            Self::PresencePenalty => "presence_penalty",
            Self::FrequencyPenalty => "frequency_penalty",
        }
    }
}

/// Sampling parameters whose explicit finite values were clamped to the loaded core's
/// declared bound while resolving one request. Every choice of a request shares them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::server) struct SamplingClamps(u8);

impl SamplingClamps {
    pub(in crate::server) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(in crate::server) fn insert(&mut self, parameter: SamplingParameter) {
        self.0 |= 1 << parameter as u8;
    }

    fn contains(self, parameter: SamplingParameter) -> bool {
        self.0 & (1 << parameter as u8) != 0
    }
}

/// Per-server counts of requests whose sampling values were clamped, by parameter.
#[derive(Debug, Default)]
pub struct SamplingClampCounts([AtomicU64; SamplingParameter::ALL.len()]);

impl SamplingClampCounts {
    /// Counts each clamped parameter of one request once.
    pub fn record(&self, clamps: SamplingClamps) {
        for (parameter, counter) in SamplingParameter::ALL.into_iter().zip(&self.0) {
            if clamps.contains(parameter) {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Appends the `flare_sampling_parameter_clamped_total` series to a Prometheus
    /// exposition.
    pub(in crate::server) fn render(&self, text: &mut String) {
        text.push_str(
            "# HELP flare_sampling_parameter_clamped_total Requests whose explicit finite sampling value was clamped to the loaded core's declared bound, by parameter.\n# TYPE flare_sampling_parameter_clamped_total counter\n",
        );
        for (parameter, counter) in SamplingParameter::ALL.into_iter().zip(&self.0) {
            let _ = writeln!(
                text,
                "flare_sampling_parameter_clamped_total{{parameter=\"{}\"}} {}",
                parameter.name(),
                counter.load(Ordering::Relaxed)
            );
        }
    }

    #[cfg(test)]
    pub(super) fn count(&self, parameter: SamplingParameter) -> u64 {
        self.0[parameter as usize].load(Ordering::Relaxed)
    }
}
