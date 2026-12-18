/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity graph execution over two pinned transport frames.

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
pub(crate) mod host_wait;
pub(crate) mod kv_migration;
mod manifest;
pub(crate) use manifest::{checked_output_readback_bytes, valid_packed_prefill_geometry};
mod parallel;
mod rank_stream;
mod ranks;
mod readiness;
pub use readiness::{MAX_READINESS_INTERVALS, ReadinessIntervals};
pub mod rendezvous;
#[cfg(feature = "roce")]
pub mod roce;
pub mod roce_proxy;
pub mod roce_fabric;
mod sleep;
pub use sleep::{
    CacheResetReport, IdleSleepLevel, SleepController, SleepLevel, SleepOutcome, SleepStatus,
    WakeOutcome, parse_sleep_on_idle,
};
mod threaded;
mod watchdog;
pub use rank_stream::RankStream;
pub use ranks::RankPeers;
mod transport;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub(crate) use transport::host_wait;
pub(crate) use transport::validate_speculative_survival;
mod worker;
pub use parallel::{TensorParallelExecutor, serve_rank, serve_rank_with_sleep};
pub(crate) use ranks::RankExecutor;
pub use transport::{
    BufferReadback, CompletionRecord, EncodedVideoOutput, ExecutionTiming, FrameCompletion,
    GraphExecutor, PromptLogprobs, TokenLogprobs, TokenVector, Upload,
};
pub use worker::{ExecutionWorker, OwnedUpload};

#[cfg(test)]
mod tests;

pub use manifest::{
    ABI_VERSION, AsyncTransferHealth, BufferDescriptor, CollectiveHandle, CollectiveTransport,
    Dtype, ExecutionManifest, GraphDescriptor, TuningGraphDescriptor, TunedBinding, GraphKind,
    OutputReadback, PersistentWorkerControl, PersistentWorkerDescriptor, PersistentWorkerReader,
    PersistentWorkerSnapshot, PrefixAllocation, InputBinding, LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS,
    DEFAULT_COMPLETION_TOKEN_CAPACITY, COMPLETION_METADATA_FIELDS,
    resolve_completion_token_capacity, MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS, PROMPT_FIELDS,
    REQUEST_LANES, SamplingMode, SharedHostKvBacking, VideoOutputBinding, WorkerState,
};
