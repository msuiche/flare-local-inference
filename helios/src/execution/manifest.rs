/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::{HashMap, HashSet};

use crate::{BufferSpan, Error, ExecutionError, GraphBundle, Result};

pub const ABI_VERSION: u32 = 6;
pub const COMPLETION_METADATA_FIELDS: usize = 16;
pub const DEFAULT_COMPLETION_TOKEN_CAPACITY: usize = 8;

pub fn resolve_completion_token_capacity(value: u32) -> usize {
    if value == 0 { DEFAULT_COMPLETION_TOKEN_CAPACITY } else { value as usize }
}
pub const REQUEST_LANES: usize = 64;
pub const MAX_TOP_LOGPROBS: usize = 20;
pub const MAX_LOGPROB_TOKEN_IDS: usize = 128;
// Each token/logprob pair occupies two int32 words, starting with the chosen token.
pub const LOGPROB_PAIR_FIELDS: usize = 2;
pub const LOGPROB_FIELDS: usize = LOGPROB_PAIR_FIELDS * (1 + MAX_LOGPROB_TOKEN_IDS);
pub const PROMPT_FIELDS: usize = 3 + 2 * MAX_TOP_LOGPROBS;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dtype {
    Bool,
    Uint8,
    Float8E4m3fn,
    Int32,
    Int64,
    Float32,
    Float16,
    Bfloat16,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::Uint8 | Self::Float8E4m3fn => 1,
            Self::Float16 | Self::Bfloat16 => 2,
            Self::Int32 | Self::Float32 => 4,
            Self::Int64 => 8,
        }
    }
}

impl TryFrom<&str> for Dtype {
    type Error = crate::Error;
    fn try_from(value: &str) -> Result<Self> {
        match value {
            "bool" => Ok(Self::Bool),
            "uint8" => Ok(Self::Uint8),
            "float8_e4m3fn" => Ok(Self::Float8E4m3fn),
            "int32" => Ok(Self::Int32),
            "int64" => Ok(Self::Int64),
            "float32" => Ok(Self::Float32),
            "float16" => Ok(Self::Float16),
            "bfloat16" => Ok(Self::Bfloat16),
            _ => Err(Error::execution(
                ExecutionError::Manifest,
                format!("unsupported buffer dtype {value:?}"),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GraphKind {
    Init,
    Restore,
    Snapshot,
    Prefill,
    TerminalPrefill,
    ScoredPrefill,
    Decode,
    Speculative,
    Mixed,
    Resume,
    Vision,
    DiffusionEncode,
    DiffusionDenoise,
    DiffusionDecode,
    AudioEncode,
}

impl GraphKind {
    pub fn is_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::TerminalPrefill | Self::ScoredPrefill)
    }

    pub fn is_diffusion(self) -> bool {
        matches!(
            self,
            Self::DiffusionEncode | Self::DiffusionDenoise | Self::DiffusionDecode
        )
    }

    pub fn pipelines(self) -> bool {
        matches!(
            self,
            Self::Decode | Self::Speculative | Self::Prefill | Self::DiffusionDenoise
        )
    }

    /// True for state-lifecycle micro-graphs (`Init`, `Restore`, `Resume`, `Snapshot`)
    /// that require completion feedback (`blocks_following = true`) but may chain behind
    /// a single non-blocking text pipelining frame when operating on disjoint request slots.
    pub fn chains_on_disjoint_slots(self) -> bool {
        matches!(self, Self::Init | Self::Restore | Self::Resume | Self::Snapshot)
    }

    pub fn samples(self) -> bool {
        self.is_text_forward()
    }

    pub(crate) fn is_text_forward(self) -> bool {
        matches!(
            self,
            Self::Prefill
                | Self::TerminalPrefill
                | Self::ScoredPrefill
                | Self::Resume
                | Self::Decode
                | Self::Speculative
                | Self::Mixed
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplingMode {
    General,
}

impl TryFrom<&str> for SamplingMode {
    type Error = crate::Error;

    fn try_from(value: &str) -> Result<Self> {
        match value {
            "general" => Ok(Self::General),
            _ => Err(Error::execution(
                ExecutionError::Manifest,
                format!("unsupported graph sampling mode {value:?}"),
            )),
        }
    }
}

impl TryFrom<&str> for GraphKind {
    type Error = crate::Error;
    fn try_from(value: &str) -> Result<Self> {
        match value {
            "init" => Ok(Self::Init),
            "restore" => Ok(Self::Restore),
            "snapshot" => Ok(Self::Snapshot),
            "prefill" => Ok(Self::Prefill),
            "terminal_prefill" => Ok(Self::TerminalPrefill),
            "scored_prefill" => Ok(Self::ScoredPrefill),
            "decode" => Ok(Self::Decode),
            "speculative" => Ok(Self::Speculative),
            "mixed" => Ok(Self::Mixed),
            "resume" => Ok(Self::Resume),
            "vision" => Ok(Self::Vision),
            "diffusion_encode" => Ok(Self::DiffusionEncode),
            "diffusion_denoise" => Ok(Self::DiffusionDenoise),
            "diffusion_decode" => Ok(Self::DiffusionDecode),
            "audio_encode" => Ok(Self::AudioEncode),
            _ => Err(Error::execution(
                ExecutionError::Manifest,
                format!("unsupported graph kind {value:?}"),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixAllocation {
    Host,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct BufferDescriptor {
    pub name: String,
    pub address: usize,
    pub nbytes: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct InputBinding {
    pub buffer_name: String,
    pub host_offset: usize,
    pub nbytes: usize,
}

/// Device-to-host readback binding for one registered output buffer on a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputReadback {
    pub buffer_name: String,
    pub rank_zero_only: bool,
}

/// Device-resident NV12 video output encoded directly on rank 0 via NVENC instead of
/// copying uncompressed frames through pinned host `output_readback` storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoOutputBinding {
    pub graph_index: usize,
    pub buffer_name: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
}

/// Compute checked byte extent for an output buffer covering `batch_capacity` items.
pub(crate) fn checked_output_readback_bytes(
    per_item_bytes: usize,
    batch_capacity: usize,
) -> Option<usize> {
    per_item_bytes
        .checked_mul(batch_capacity)
        .filter(|&bytes| bytes > 0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(any(feature = "frontend", feature = "runtime-core"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(deny_unknown_fields))]
pub struct TunedBinding {
    pub buffer: String,
    pub tuning_graph: String,
}

#[derive(Clone, Debug)]
pub struct TuningGraphDescriptor {
    pub name: String,
    pub handle: usize,
    pub outputs: Vec<String>,
    pub status_buffer: String,
}

#[derive(Clone, Debug)]
pub struct GraphDescriptor {
    /// Confidence prefixes produced per request in the completion frame.
    pub confidence_width: usize,
    /// Proposal depth of a complete speculative round.
    pub draft_tokens: usize,
    pub name: String,
    pub kind: GraphKind,
    pub sampling_mode: SamplingMode,
    pub handle: usize,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    /// Physical target-token rows; explicit for every speculative operation.
    pub packed_token_capacity: usize,
    /// Prompt capacity for a mixed graph; zero for every other operation.
    pub prefill_capacity: usize,
    /// Zero denotes an indeterminate duration.
    pub estimated_duration_ns: u64,
    pub input_bindings: Vec<InputBinding>,
    pub tuned_bindings: Vec<TunedBinding>,
    /// Registered device buffers read back to the host after this graph completes.
    pub output_bindings: Vec<OutputReadback>,
    /// True when this graph publishes grammar proposals and awaits `ExecutionManifest.grammar_delivery`.
    pub grammar_delivery: bool,
}

impl GraphDescriptor {
    /// Whether this graph may overlap with adjacent frames in the two-slot transport queue.
    /// Any graph declaring `output_bindings` drains before and after execution so
    /// single-buffered device output storage cannot be overwritten before readback completes.
    pub fn can_pipeline(&self) -> bool {
        self.kind.pipelines() && self.output_bindings.is_empty()
    }

    /// Output readbacks copied on every rank. Non-zero ranks skip the others.
    pub fn all_rank_output_bindings(&self) -> impl Iterator<Item = &OutputReadback> {
        self.output_bindings
            .iter()
            .filter(|binding| !binding.rank_zero_only)
    }

    /// Maximum logit rows masked or sampled by one launch of this graph.
    pub fn sampling_rows(&self) -> usize {
        match self.kind {
            GraphKind::Speculative => self.packed_tokens(),
            GraphKind::Mixed => self.batch_capacity.saturating_mul(self.token_capacity),
            GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Resume => self.batch_capacity,
            _ => 0,
        }
    }

    pub fn packed_tokens(&self) -> usize {
        if self.packed_token_capacity != 0 {
            return self.packed_token_capacity;
        }
        if self.kind == GraphKind::Mixed {
            self.prefill_capacity.saturating_add(
                self.batch_capacity
                    .saturating_sub(1)
                    .saturating_mul(self.token_capacity),
            )
        } else {
            self.batch_capacity.saturating_mul(self.token_capacity)
        }
    }
}

/// Runtime interface for a rank's cross-host collective transport.
pub trait CollectiveTransport: Send + Sync {
    /// Fast, data-race-free check safe while a GPU frame is still running
    /// (checks CPU proxy failure state without reading GPU-written control words).
    fn check_running(&self) -> crate::Result<()>;
    /// Full post-frame check after the frame transfer event completes.
    fn health(&self) -> crate::Result<()>;
    /// True when a legacy 32-bit sequence transport has reached its between-frame rollover
    /// threshold.
    fn needs_rollover(&self) -> bool {
        false
    }
    /// Device address and byte length of the collective counters buffer zeroed during rollover.
    fn counters_region(&self) -> Option<(u64, usize)> {
        None
    }
    /// Stop the proxy worker and drain all in-flight RDMA writes and relay mailboxes.
    fn pause_and_drain(&self) -> crate::Result<()> {
        Ok(())
    }
    /// Zero host control and flag regions, reset sequence tracking, and restart the proxy worker.
    fn reset_and_resume(&self) -> crate::Result<()> {
        Ok(())
    }
}

/// Shared handle to a rank's cross-host collective transport.
#[derive(Clone)]
pub struct CollectiveHandle(pub std::sync::Arc<dyn CollectiveTransport>);

impl CollectiveHandle {
    pub fn new(transport: std::sync::Arc<dyn CollectiveTransport>) -> Self {
        Self(transport)
    }
}

impl std::ops::Deref for CollectiveHandle {
    type Target = dyn CollectiveTransport;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl std::fmt::Debug for CollectiveHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CollectiveHandle")
    }
}

/// Per-rank health check for prepared `AsyncTransfer` channels: any latched fatal transfer fault
/// or unexpected channel stop invalidates startup tuning, graph submission, and frame completions.
#[derive(Clone)]
pub struct AsyncTransferHealth {
    check: std::sync::Arc<dyn Fn(bool) -> crate::Result<()> + Send + Sync>,
}

impl AsyncTransferHealth {
    /// Construct a health check whose closure receives `allow_paused`: `false` during awake
    /// serving (requiring `Running`), `true` during sleep or sleep/wake transitions (allowing
    /// `Idle` / `Draining` while still failing on fatal faults, `Stopped`, or `FailedDrain`).
    pub fn with_pause_mode(
        check: std::sync::Arc<dyn Fn(bool) -> crate::Result<()> + Send + Sync>,
    ) -> Self {
        Self { check }
    }

    /// Construct a health check that runs the same predicate in awake and paused modes.
    pub fn new(check: std::sync::Arc<dyn Fn() -> crate::Result<()> + Send + Sync>) -> Self {
        Self {
            check: std::sync::Arc::new(move |_allow_paused| check()),
        }
    }

    pub fn check(&self) -> crate::Result<()> {
        (self.check)(false)
    }

    pub fn check_allowing_paused(&self) -> crate::Result<()> {
        (self.check)(true)
    }
}

impl std::fmt::Debug for AsyncTransferHealth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AsyncTransferHealth")
    }
}

/// Lifecycle state of a persistent worker graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    serde(rename_all = "snake_case")
)]
pub enum WorkerState {
    /// Worker resources are bound and ready; the worker graph has not been launched.
    Idle,
    /// Worker graph was launched once on `worker_stream` and is active.
    Running,
    /// Stop flag was signaled and `worker_stream` is draining.
    Draining,
    /// Worker either never launched or observed `stop_flag == 1` and drained cleanly.
    Stopped,
    /// `worker_stream` failed to drain; GPU resources must remain retained until process exit.
    FailedDrain,
}

impl WorkerState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Draining => "draining",
            Self::Stopped => "stopped",
            Self::FailedDrain => "failed_drain",
        }
    }

    pub const fn is_active(self) -> bool {
        matches!(self, Self::Running)
    }

    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Idle => 0,
            Self::Running => 1,
            Self::Draining => 2,
            Self::Stopped => 3,
            Self::FailedDrain => 4,
        }
    }

    pub const fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Idle,
            1 => Self::Running,
            2 => Self::Draining,
            3 => Self::Stopped,
            _ => Self::FailedDrain,
        }
    }
}

/// Lock-free telemetry snapshot from a prepared persistent worker graph.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct PersistentWorkerSnapshot {
    pub name: String,
    pub worker_sm_count: u32,
    pub state: WorkerState,
    pub counters: Vec<u64>,
}

/// Read-only handle for sampling persistent worker telemetry from metrics, HTTP, or TUI threads.
#[derive(Clone)]
pub struct PersistentWorkerReader {
    snapshot: std::sync::Arc<dyn Fn() -> PersistentWorkerSnapshot + Send + Sync>,
}

impl PersistentWorkerReader {
    pub fn new(
        snapshot: std::sync::Arc<dyn Fn() -> PersistentWorkerSnapshot + Send + Sync>,
    ) -> Self {
        Self { snapshot }
    }

    pub fn snapshot(&self) -> PersistentWorkerSnapshot {
        (self.snapshot)()
    }
}

impl std::fmt::Debug for PersistentWorkerReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PersistentWorkerReader")
    }
}

/// Lifecycle hooks shared between a manifest and its owning `NativeResources` for launching,
/// draining, and reading mapped-host counters from a prepared persistent worker graph.
#[derive(Clone)]
pub struct PersistentWorkerControl {
    start: std::sync::Arc<dyn Fn() -> Result<()> + Send + Sync>,
    stop: std::sync::Arc<dyn Fn() -> Result<()> + Send + Sync>,
    metrics: std::sync::Arc<dyn Fn() -> Option<Vec<u64>> + Send + Sync>,
    snapshot: std::sync::Arc<dyn Fn() -> PersistentWorkerSnapshot + Send + Sync>,
}

impl PersistentWorkerControl {
    pub fn new(
        start: std::sync::Arc<dyn Fn() -> Result<()> + Send + Sync>,
        stop: std::sync::Arc<dyn Fn() -> Result<()> + Send + Sync>,
        metrics: std::sync::Arc<dyn Fn() -> Option<Vec<u64>> + Send + Sync>,
        snapshot: std::sync::Arc<dyn Fn() -> PersistentWorkerSnapshot + Send + Sync>,
    ) -> Self {
        Self {
            start,
            stop,
            metrics,
            snapshot,
        }
    }

    pub fn start(&self) -> Result<()> {
        (self.start)()
    }

    pub fn stop(&self) -> Result<()> {
        (self.stop)()
    }

    pub fn metrics(&self) -> Option<Vec<u64>> {
        (self.metrics)()
    }

    pub fn snapshot(&self) -> PersistentWorkerSnapshot {
        (self.snapshot)()
    }

    pub fn reader(&self) -> PersistentWorkerReader {
        PersistentWorkerReader::new(std::sync::Arc::clone(&self.snapshot))
    }
}

impl std::fmt::Debug for PersistentWorkerControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PersistentWorkerControl")
    }
}

/// Prepared persistent worker graph bound to a partitioned CUDA green context.
#[derive(Clone, Debug)]
pub struct PersistentWorkerDescriptor {
    /// Positive SM count requested for the worker green context partition.
    pub worker_sm_count: u32,
    /// Dedicated worker graph name, disjoint from serving and startup tuning graphs.
    pub graph: String,
    /// Instantiated CUgraphExec handle for the worker graph.
    pub handle: usize,
    /// Mapped-host allocation name holding the 32-bit atomic stop flag.
    pub stop_flag_allocation: String,
    /// 4-byte aligned byte offset of the stop flag inside `stop_flag_allocation`.
    pub stop_flag_offset: usize,
    /// Resolved host-visible address of the 32-bit stop flag.
    pub stop_flag_address: usize,
    /// Optional mapped-host allocation name holding `metrics_count` 64-bit counters.
    pub metrics_allocation: Option<String>,
    /// 8-byte aligned byte offset of the counter array inside `metrics_allocation`.
    pub metrics_offset: usize,
    /// Resolved host-visible address of the 64-bit counter array, or 0 when absent.
    pub metrics_address: usize,
    /// Number of 64-bit counters at `metrics_address`, or 0 when absent.
    pub metrics_count: usize,
    /// Shared lifecycle controller bound by `NativeResources`.
    pub control: Option<PersistentWorkerControl>,
}

impl PersistentWorkerDescriptor {
    pub fn snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        self.control.as_ref().map(PersistentWorkerControl::snapshot)
    }

    pub fn reader(&self) -> Option<PersistentWorkerReader> {
        self.control.as_ref().map(PersistentWorkerControl::reader)
    }
}

/// Cross-rank shared physical host-VMM backing metadata for replicated KV planes.
///
/// Rank 0 maps shared host ranges read-write and executes device-to-host demotion copies.
/// Peer local ranks map the same physical host handles read-only (`PROT_READ`) and elide
/// redundant device-to-host copies whose destination lies inside a shared host byte range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedHostKvBacking {
    pub is_writer_rank: bool,
    /// Parallel to `ExecutionManifest::cache.planes`: sorted, non-overlapping byte offset
    /// ranges within each KV plane backed by a single physical host handle shared across ranks.
    pub shared_byte_ranges: Vec<Vec<std::ops::Range<u64>>>,
}

impl SharedHostKvBacking {
    /// Return the non-overlapping writable sub-ranges `(sub_offset, sub_len)` of
    /// `[offset, offset + len)` on `plane_index` after subtracting every read-only shared
    /// host byte interval. Guarantees peer ranks never issue a partial or straddling write
    /// into a `PROT_READ` shared host-VMM mapping.
    pub fn writable_subranges(
        &self,
        plane_index: usize,
        offset: u64,
        len: u64,
    ) -> Result<Vec<(u64, u64)>> {
        let Some(ro_ranges) = self.shared_byte_ranges.get(plane_index) else {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "shared host KV plane index out of range",
            ));
        };
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            Error::execution(ExecutionError::Manifest, "KV destination range overflow")
        })?;
        if self.is_writer_rank {
            return Ok(vec![(offset, len)]);
        }
        let mut intervals = vec![offset..end];
        for ro in ro_ranges {
            if ro.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(intervals.len());
            for iv in intervals {
                if ro.end <= iv.start || ro.start >= iv.end {
                    next.push(iv);
                } else {
                    if ro.start > iv.start {
                        next.push(iv.start..ro.start);
                    }
                    if ro.end < iv.end {
                        next.push(ro.end..iv.end);
                    }
                }
            }
            intervals = next;
            if intervals.is_empty() {
                break;
            }
        }
        Ok(intervals
            .into_iter()
            .filter(|iv| iv.end > iv.start)
            .map(|iv| (iv.start, iv.end - iv.start))
            .collect())
    }
}

#[derive(Clone, Debug)]
pub struct ExecutionManifest {
    pub engram: Option<crate::engram::Binding>,
    /// Optional asynchronous mid-graph grammar delivery binding for this rank.
    pub grammar_delivery: Option<crate::grammar_delivery::Binding>,
    /// Present when this rank's graphs launch collectives over a transport between hosts.
    pub collectives: Option<CollectiveHandle>,
    /// Present when this rank owns `AsyncTransfer` channels whose fatal faults invalidate
    /// startup tuning, graph submission, and frame completions.
    pub async_transfers: Option<AsyncTransferHealth>,
    /// This rank's prefix checkpoint storage, present after cache allocation.
    pub cache: Option<flare_selene::CacheGeometry>,
    /// Cross-rank shared physical host-VMM backing metadata for replicated KV planes.
    pub shared_host_kv: Option<SharedHostKvBacking>,
    /// Shared Copy Engine gate coordinating single-host PCIe multi-rank peer-copy graphs
    /// against concurrent host offload and asynchronous KV page migration copies.
    pub copy_gate: Option<std::sync::Arc<crate::offload::CopyEngineGate>>,
    /// Host prefix store resources shared by every rank, present when configured.
    pub offload: Option<crate::offload::Binding>,
    pub abi_version: u32,
    pub completion_token_capacity: usize,
    pub context: usize,
    pub device: i32,
    pub max_active: usize,
    pub input_frame_bytes: usize,
    /// Number of asynchronous transfer channels declared by this rank's execution contract.
    pub async_transfer_channels: usize,
    /// Signed rank module owned by the CUDA context for the executor's lifetime.
    pub queued_upload_module: Option<usize>,
    pub buffers: Vec<BufferDescriptor>,
    pub graphs: Vec<GraphDescriptor>,
    /// True for each graph index whose reconstructed CUDA graph contains at least
    /// one `Node::Copy` endpoint in peer memory (`Memory::Peer`). Empty when not
    /// populated (e.g. non-core manifests); absent entries default to `false`.
    pub peer_copy_graphs: Vec<bool>,
    pub tuning_graphs: Vec<TuningGraphDescriptor>,
    /// Optional dedicated persistent worker graphs launched once after startup tuning.
    pub persistent_workers: Vec<PersistentWorkerDescriptor>,
    /// Device-resident `VIDEO_NV12_U8` outputs encoded directly on rank 0 via NVENC.
    pub video_outputs: Vec<VideoOutputBinding>,
    /// Non-diffusion graph indices whose `output_bindings` include an `AUDIO_PCM_F32`
    /// buffer and therefore encode per-step `output_samples` in `CompletionRecord` word 7.
    pub audio_output_graphs: Vec<usize>,
}

/// Shared geometry check for Contract 3 packed multi-request prefill (`Prefill` / `TerminalPrefill`,
/// `batch >= 2`). Enforces `2 <= batch <= max_batch`, `1 <= width <= packed`, 64-aligned `packed`
/// within `[max(64, batch), min(batch * width, i32::MAX)]`, and optional `packed <= max_chunk`.
pub(crate) fn valid_packed_prefill_geometry(
    batch: usize,
    width: usize,
    packed: usize,
    max_batch: usize,
    max_chunk: Option<usize>,
) -> bool {
    (2..=max_batch).contains(&batch)
        && width > 0
        && width <= packed
        && packed >= batch
        && packed <= batch.saturating_mul(width)
        && packed >= 64
        && packed.is_multiple_of(64)
        && packed <= i32::MAX as usize
        && max_chunk.is_none_or(|chunk| packed <= chunk)
}

impl ExecutionManifest {
    /// Whether `(graph_index, buffer_name)` is a device-resident NVENC video output
    /// that bypasses pinned-host `output_readback` staging.
    pub fn is_video_output(&self, graph_index: usize, buffer_name: &str) -> bool {
        self.video_outputs
            .iter()
            .any(|v| v.graph_index == graph_index && v.buffer_name == buffer_name)
    }

    /// Whether `graph_index` is a non-diffusion graph declaring a standalone `AUDIO_PCM_F32`
    /// output (not co-emitted with `VIDEO_NV12_U8`) whose `CompletionRecord` word 7 carries
    /// `output_samples`.
    pub fn allows_audio_output_samples(&self, graph_index: usize) -> bool {
        self.audio_output_graphs.contains(&graph_index)
    }

    /// Populate `audio_output_graphs` from non-diffusion graphs declaring a standalone
    /// `AUDIO_PCM_F32` output in `contract` (excluding co-emitted `VIDEO_NV12_U8` graphs)
    /// that is present in execution `output_bindings`.
    pub fn bind_audio_outputs(&mut self, contract: &crate::model::PreparedContract) {
        self.audio_output_graphs = self
            .graphs
            .iter()
            .enumerate()
            .filter_map(|(graph_index, descriptor)| {
                if descriptor.kind.is_diffusion() || descriptor.output_bindings.is_empty() {
                    return None;
                }
                let semantics = contract.graph(&descriptor.name).ok()?;
                let audio = semantics.standalone_ar_audio_output()?;
                descriptor
                    .output_bindings
                    .iter()
                    .any(|binding| binding.buffer_name == audio.buffer)
                    .then_some(graph_index)
            })
            .collect();
    }

    /// Populate `video_outputs` from `VIDEO_NV12_U8` output ports declared in `contract`.
    pub fn bind_video_outputs(&mut self, contract: &crate::model::PreparedContract) -> Result<()> {
        let mut video_outputs = Vec::new();
        for (graph_index, descriptor) in self.graphs.iter().enumerate() {
            let Ok(semantics) = contract.graph(&descriptor.name) else {
                continue;
            };
            for output in &semantics.outputs {
                if output.kind != crate::model::contract::OutputKind::VideoNv12U8 {
                    continue;
                }
                let readback = descriptor
                    .output_bindings
                    .iter()
                    .find(|binding| binding.buffer_name == output.buffer)
                    .ok_or_else(|| {
                        Error::execution(
                            ExecutionError::Manifest,
                            format!(
                                "VIDEO_NV12_U8 output {:?} in graph {} is missing from execution output_bindings",
                                output.buffer, descriptor.name
                            ),
                        )
                    })?;
                if !readback.rank_zero_only {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "VIDEO_NV12_U8 output {:?} in graph {} must declare rank_zero_only = true",
                            output.buffer, descriptor.name
                        ),
                    ));
                }
                if descriptor.batch_capacity != 1 {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "VIDEO_NV12_U8 output {:?} in graph {} requires batch_capacity == 1, got {}",
                            output.buffer, descriptor.name, descriptor.batch_capacity
                        ),
                    ));
                }
                let buffer = self.buffer(&output.buffer)?;
                output.kind.validate_buffer_layout(
                    descriptor.batch_capacity,
                    buffer.dtype,
                    &buffer.shape,
                    buffer.nbytes,
                    output.rate_hz,
                )?;
                let (width, height, frames) = output
                    .kind
                    .video_nv12_dimensions(&buffer.shape)
                    .ok_or_else(|| {
                        Error::execution(
                            ExecutionError::Manifest,
                            "VIDEO_NV12_U8 output buffer has invalid NV12 geometry",
                        )
                    })?;
                video_outputs.push(VideoOutputBinding {
                    graph_index,
                    buffer_name: output.buffer.clone(),
                    width,
                    height,
                    frames,
                    fps: output.rate_hz,
                });
            }
        }
        self.video_outputs = video_outputs;
        Ok(())
    }

    /// Verify that every `AsyncTransfer` channel owned by this rank remains healthy and running.
    pub fn check_async_transfers(&self) -> Result<()> {
        if let Some(health) = &self.async_transfers {
            health.check()?;
        }
        Ok(())
    }

    fn validate_grammar_delivery(&self) -> Result<()> {
        let Some(binding) = &self.grammar_delivery else {
            if self.graphs.iter().any(|graph| graph.grammar_delivery) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "graph declares grammar_delivery without ExecutionManifest.grammar_delivery",
                ));
            }
            return Ok(());
        };
        let desc = binding.controller.descriptor();
        desc.validate(self.request_capacity(), self.completion_token_capacity)?;
        if binding.event == 0 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery binding requires a live CUDA readiness event handle",
            ));
        }
        let mailbox = self.buffer(&desc.mailbox_buffer)?;
        let required_mailbox = crate::grammar_delivery::mailbox_bytes(
            self.request_capacity(),
            desc.commit_token_capacity,
        )
        .ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                "grammar proposal mailbox size overflow",
            )
        })?;
        if mailbox.dtype != Dtype::Int64 || mailbox.nbytes < required_mailbox {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar proposal mailbox buffer must be int64 covering request capacity",
            ));
        }
        let rmi = self.buffer(&desc.row_mask_index_buffer)?;
        if rmi.dtype != Dtype::Int32
            || rmi.shape != [desc.max_packed_rows]
            || rmi.nbytes < desc.row_mask_index_bytes().unwrap()
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar row_mask_index buffer must be int32[max_packed_rows]",
            ));
        }
        let masks = self.buffer(&desc.masks_buffer)?;
        if masks.dtype != Dtype::Int32
            || masks.shape != [desc.max_packed_rows, desc.mask_words]
            || masks.nbytes < desc.masks_bytes().unwrap()
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar masks buffer must be int32[max_packed_rows, mask_words]",
            ));
        }
        if let Some(interval) = desc.readiness_interval {
            let readiness = self.buffer("readiness_timestamps")?;
            let total_intervals = readiness.shape[1] / 3;
            if interval >= total_intervals {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "grammar delivery readiness_interval exceeds readiness_timestamps width",
                ));
            }
            if let Some(engram) = &self.engram
                && (interval != engram.events.len() || total_intervals != engram.events.len() + 1)
            {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "grammar delivery readiness_interval must follow all engram readiness intervals without overlap",
                ));
            }
        }
        for graph in &self.graphs {
            if graph.grammar_delivery {
                if !graph.kind.is_text_forward() {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "only text-forward graphs may declare grammar_delivery",
                    ));
                }
                if graph.sampling_rows() > desc.max_packed_rows {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "graph {:?} sampling rows ({}) exceed grammar delivery max_packed_rows ({})",
                            graph.name,
                            graph.sampling_rows(),
                            desc.max_packed_rows
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_persistent_workers(&self) -> Result<()> {
        if self.persistent_workers.len() > 1 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "at most one persistent worker is supported per rank",
            ));
        }
        let Some(worker) = self.persistent_workers.first() else {
            return Ok(());
        };
        if worker.worker_sm_count == 0 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "persistent worker requires a positive worker_sm_count",
            ));
        }
        if worker.graph.is_empty()
            || self.graphs.iter().any(|g| g.name == worker.graph)
            || self.tuning_graphs.iter().any(|g| g.name == worker.graph)
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "persistent worker graph name must be nonempty and distinct from serving and tuning graphs",
            ));
        }
        if worker.stop_flag_allocation.is_empty()
            || worker.stop_flag_offset % 4 != 0
            || worker.stop_flag_address == 0
            || worker.stop_flag_address % 4 != 0
            || worker.stop_flag_address.checked_add(4).is_none()
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "persistent worker stop flag must have a nonzero 4-byte aligned address",
            ));
        }
        match (worker.metrics_allocation.as_deref(), worker.metrics_count) {
            (None, 0) => {
                if worker.metrics_offset != 0 || worker.metrics_address != 0 {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "persistent worker metrics offset and address must be zero when metrics are absent",
                    ));
                }
            }
            (Some(_), 0) => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "persistent worker metrics reference requires a positive metrics_count",
                ));
            }
            (None, _) => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "persistent worker metrics_count requires a metrics reference",
                ));
            }
            (Some(alloc), count) => {
                let bytes = count.checked_mul(8).ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Manifest,
                        "persistent worker metrics size overflow",
                    )
                })?;
                if alloc.is_empty()
                    || worker.metrics_offset % 8 != 0
                    || worker.metrics_address == 0
                    || worker.metrics_address % 8 != 0
                    || worker.metrics_address.checked_add(bytes).is_none()
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "persistent worker metrics must have a nonzero 8-byte aligned address",
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_tuning(&self) -> Result<()> {
        let host_inputs: HashSet<_> = self.graphs.iter().flat_map(|graph|
            graph.input_bindings.iter().map(|binding| binding.buffer_name.as_str())).collect();
        let graph_outputs: HashSet<_> = self
            .graphs
            .iter()
            .flat_map(|graph| {
                graph
                    .output_bindings
                    .iter()
                    .map(|binding| binding.buffer_name.as_str())
            })
            .collect();
        let mut names: HashSet<&str> = self.graphs.iter().map(|graph| graph.name.as_str()).collect();
        let mut producers = HashMap::new();
        let mut statuses = HashSet::new();
        for graph in &self.tuning_graphs {
            if graph.name.is_empty() || !names.insert(&graph.name) || graph.outputs.is_empty() {
                return Err("tuning graphs require unique names and persistent outputs".into());
            }
            let status = self.buffer(&graph.status_buffer)?;
            if status.dtype != Dtype::Int32 || status.shape != [1] || status.strides != [1]
                || !statuses.insert(graph.status_buffer.as_str()) {
                return Err("tuning status requires a unique int32[1] buffer".into());
            }
            for output in &graph.outputs {
                self.buffer(output)?;
                if producers.insert(output.as_str(), graph.name.as_str()).is_some() {
                    return Err("tuning outputs require exactly one producer".into());
                }
            }
        }
        for name in producers.keys().chain(statuses.iter()) {
            if host_inputs.contains(name)
                || graph_outputs.contains(name)
                || matches!(*name, "completion_records" | "completion_logprobs" | "prompt_logprobs" | "proposal_confidence" | "completion_speculative_survival" | "readiness_timestamps")
            {
                return Err("tuning storage cannot overlap request transport storage".into());
            }
        }
        if statuses.iter().any(|name| producers.contains_key(name)) {
            return Err("tuning status cannot also be a tuning output".into());
        }
        for graph in &self.graphs {
            let mut bindings = HashSet::new();
            for binding in &graph.tuned_bindings {
                if !bindings.insert(&binding.buffer)
                    || producers.get(binding.buffer.as_str()) != Some(&binding.tuning_graph.as_str()) {
                    return Err("tuned bindings must name their exact persistent output producer".into());
                }
            }
        }
        Ok(())
    }

    pub(crate) fn referenced_tuning_graphs(&self) -> Vec<usize> {
        let referenced: HashSet<_> = self.graphs.iter().flat_map(|graph|
            graph.tuned_bindings.iter().map(|binding| binding.tuning_graph.as_str())).collect();
        self.tuning_graphs.iter().enumerate().filter_map(|(index, graph)|
            referenced.contains(graph.name.as_str()).then_some(index)).collect()
    }

    pub fn completion_fields(&self) -> usize {
        COMPLETION_METADATA_FIELDS + self.completion_token_capacity
    }

    pub fn request_capacity(&self) -> usize {
        self.max_active.next_power_of_two()
    }

    pub fn completion_bytes(&self) -> usize {
        self.request_capacity() * self.completion_fields() * 8
    }

    pub fn max_top_logprobs(&self) -> Result<usize> {
        let output = self
            .buffers
            .iter()
            .find(|b| b.name == "completion_logprobs");
        let flags = self.buffers.iter().find(|b| b.name == "logprob_requested");
        let ids = self.buffers.iter().find(|b| b.name == "logprob_token_ids");
        let counts = self
            .buffers
            .iter()
            .find(|b| b.name == "logprob_token_id_counts");
        if (ids.is_some() || counts.is_some()) && output.is_some() {
            if !ids.is_some_and(|b| {
                b.dtype == Dtype::Int32
                    && b.shape == [self.request_capacity(), MAX_LOGPROB_TOKEN_IDS]
            }) || !counts
                .is_some_and(|b| b.dtype == Dtype::Int32 && b.shape == [self.request_capacity()])
                || !output.is_some_and(|b| b.shape.last() == Some(&LOGPROB_FIELDS))
            {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "generation logprobs require complete logprob_token_ids and logprob_token_id_counts inputs and widened output storage",
                ));
            }
        }
        match (output, flags) {
            (None, None) if ids.is_none() && counts.is_none() => Ok(0),
            (Some(output), Some(flags)) => {
                let fields = output.shape.last().copied().unwrap_or(0);
                let expected = [2, self.request_capacity(), self.completion_token_capacity, fields];
                if fields < LOGPROB_PAIR_FIELDS * 2
                    || fields
                        > if ids.is_some() {
                            LOGPROB_FIELDS
                        } else {
                            2 * (1 + MAX_TOP_LOGPROBS)
                        }
                    || fields % LOGPROB_PAIR_FIELDS != 0
                    || output.dtype != Dtype::Int32
                    || output.shape != expected
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "completion_logprobs: expected Int32 shape {expected:?} with \
                             even last extent {}..={LOGPROB_FIELDS}; got {:?} shape {:?}",
                            LOGPROB_PAIR_FIELDS * 2,
                            output.dtype,
                            output.shape,
                        ),
                    ));
                }
                if flags.dtype != Dtype::Int32 || flags.shape != [self.request_capacity()] {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "logprob_requested: expected Int32 shape {:?}; got {:?} shape {:?}",
                            [self.request_capacity()],
                            flags.dtype,
                            flags.shape,
                        ),
                    ));
                }
                Ok((fields / LOGPROB_PAIR_FIELDS - 1).min(MAX_TOP_LOGPROBS))
            }
            _ => Err(Error::execution(
                ExecutionError::Manifest,
                format!(
                    "generation logprobs missing buffer {}",
                    if output.is_none() {
                        "completion_logprobs"
                    } else {
                        "logprob_requested"
                    }
                ),
            )),
        }
    }

    pub fn logprob_token_id_capacity(&self) -> usize {
        self.buffers
            .iter()
            .find(|b| b.name == "logprob_token_ids")
            .map_or(0, |b| b.shape[1])
    }

    pub fn prompt_logprob_capacity(&self) -> Result<usize> {
        let targets = self.buffers.iter().find(|b| b.name == "prompt_target_tokens");
        let output = self.buffers.iter().find(|b| b.name == "prompt_logprobs");
        let scored = || self.graphs.iter().filter(|g| g.kind == GraphKind::ScoredPrefill);
        match (targets, output, scored().next().is_none()) {
            (None, None, true) => Ok(0),
            (Some(targets), Some(output), false) => {
                let capacity = targets.shape.first().copied().unwrap_or(0);
                if capacity == 0 || targets.shape != [capacity] || targets.dtype != Dtype::Int32
                    || output.shape != [2, capacity, PROMPT_FIELDS] || output.dtype != Dtype::Int32
                    || scored().any(|g| g.token_capacity > capacity)
                    || self.max_top_logprobs()? != MAX_TOP_LOGPROBS {
                    return Err("invalid prompt logprob buffer layout".into());
                }
                Ok(capacity)
            }
            _ => Err("prompt logprobs require scored graphs, targets, and output storage together".into()),
        }
    }

    pub fn buffer(&self, name: &str) -> Result<&BufferDescriptor> {
        self.buffers
            .iter()
            .find(|buffer| buffer.name == name)
            .ok_or_else(|| {
                Error::execution(ExecutionError::Manifest, format!("unknown buffer {name:?}"))
            })
    }

    /// Maximum total pinned-host readback bytes across any graph for outputs this rank
    /// copies to host memory. Device-resident NVENC `video_outputs` bypass host readback.
    pub fn max_output_readback_bytes(&self, rank_zero: bool) -> Result<usize> {
        let mut max_bytes = 0usize;
        for (graph_index, graph) in self.graphs.iter().enumerate() {
            let mut graph_bytes = 0usize;
            for binding in &graph.output_bindings {
                if !rank_zero && binding.rank_zero_only {
                    continue;
                }
                let buffer = self.buffer(&binding.buffer_name)?;
                if graph.batch_capacity == 0
                    || buffer.nbytes == 0
                    || !buffer.nbytes.is_multiple_of(graph.batch_capacity)
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "output binding {:?} in {} requires positive byte extent divisible by batch_capacity",
                            binding.buffer_name, graph.name
                        ),
                    ));
                }
                if self.is_video_output(graph_index, &binding.buffer_name) {
                    continue;
                }
                graph_bytes = graph_bytes.checked_add(buffer.nbytes).ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Manifest,
                        format!("output readback byte size overflow in {}", graph.name),
                    )
                })?;
            }
            max_bytes = max_bytes.max(graph_bytes);
        }
        Ok(max_bytes)
    }

    fn validate_video_outputs(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for video in &self.video_outputs {
            let graph = self.graphs.get(video.graph_index).ok_or_else(|| {
                Error::execution(
                    ExecutionError::Manifest,
                    format!("video output references unknown graph index {}", video.graph_index),
                )
            })?;
            if !seen.insert((video.graph_index, video.buffer_name.as_str())) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "duplicate video output {:?} on graph {}",
                        video.buffer_name, graph.name
                    ),
                ));
            }
            let readback = graph
                .output_bindings
                .iter()
                .find(|binding| binding.buffer_name == video.buffer_name)
                .ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "video output {:?} in graph {} is missing from output_bindings",
                            video.buffer_name, graph.name
                        ),
                    )
                })?;
            if !readback.rank_zero_only {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "video output {:?} in graph {} must declare rank_zero_only = true",
                        video.buffer_name, graph.name
                    ),
                ));
            }
            if graph.batch_capacity != 1 {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "video output {:?} in graph {} requires batch_capacity == 1, got {}",
                        video.buffer_name, graph.name, graph.batch_capacity
                    ),
                ));
            }
            let buffer = self.buffer(&video.buffer_name)?;
            crate::model::contract::OutputKind::VideoNv12U8.validate_buffer_layout(
                graph.batch_capacity,
                buffer.dtype,
                &buffer.shape,
                buffer.nbytes,
                video.fps,
            )?;
            let expected = crate::model::contract::OutputKind::VideoNv12U8
                .video_nv12_dimensions(&buffer.shape);
            if expected != Some((video.width, video.height, video.frames)) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "video output {:?} dimensions do not match buffer shape {:?}",
                        video.buffer_name, buffer.shape
                    ),
                ));
            }
        }
        Ok(())
    }

    fn validate_audio_output_graphs(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for &graph_index in &self.audio_output_graphs {
            let graph = self.graphs.get(graph_index).ok_or_else(|| {
                Error::execution(
                    ExecutionError::Manifest,
                    format!("audio output references unknown graph index {graph_index}"),
                )
            })?;
            if !seen.insert(graph_index) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!("duplicate audio output graph {}", graph.name),
                ));
            }
            if graph.kind.is_diffusion() || graph.output_bindings.is_empty() {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "audio output graph {} must be non-diffusion with at least one output binding",
                        graph.name
                    ),
                ));
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.completion_token_capacity == 0 || self.completion_token_capacity > u32::MAX as usize
            || self.completion_token_capacity.checked_add(COMPLETION_METADATA_FIELDS)
                .and_then(|n| n.checked_mul(8 * REQUEST_LANES * 2)).is_none() {
            return Err("invalid completion token capacity".into());
        }
        if !(1..=REQUEST_LANES).contains(&self.max_active) {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "max_active must be 1 through 64",
            ));
        }
        if self.input_frame_bytes == 0
            || !self.input_frame_bytes.is_multiple_of(8)
            || self.input_frame_bytes > isize::MAX as usize
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "input_frame_bytes must be a positive, addressable multiple of eight",
            ));
        }
        GraphBundle {
            context: self.context,
            device: self.device,
            graph_execs: self
                .graphs
                .iter()
                .map(|graph| graph.handle)
                .chain(self.tuning_graphs.iter().map(|graph| graph.handle))
                .chain(self.persistent_workers.iter().map(|worker| worker.handle))
                .collect(),
            buffers: self
                .buffers
                .iter()
                .map(|buffer| BufferSpan {
                    address: buffer.address,
                    nbytes: buffer.nbytes,
                })
                .collect(),
        }
        .validate()?;
        self.validate_persistent_workers()?;
        let mut names = HashSet::new();
        for buffer in &self.buffers {
            if buffer.name.is_empty() || !names.insert(&buffer.name) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "buffer names must be nonempty and unique",
                ));
            }
            if buffer.shape.is_empty()
                || buffer.shape.contains(&0)
                || buffer.strides.len() != buffer.shape.len()
            {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!("invalid shape/strides for {}", buffer.name),
                ));
            }
            let mut stride = 1usize;
            for (extent, actual) in buffer.shape.iter().zip(&buffer.strides).rev() {
                if *actual != stride {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!("buffer {} must be contiguous row-major", buffer.name),
                    ));
                }
                stride = stride.checked_mul(*extent).ok_or_else(|| {
                    Error::execution(ExecutionError::Manifest, "buffer shape overflow")
                })?;
            }
            if stride.checked_mul(buffer.dtype.size()) != Some(buffer.nbytes)
                || buffer.address % buffer.dtype.size() != 0
            {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "buffer {} byte extent or alignment does not match dtype/shape",
                        buffer.name
                    ),
                ));
            }
        }
        let mut spans: Vec<_> = self
            .buffers
            .iter()
            .map(|buffer| (buffer.address, buffer.address + buffer.nbytes))
            .collect();
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "registered device buffer spans overlap",
            ));
        }
        for (name, dtype, shape) in [
            ("frame_index", Dtype::Int32, vec![1]),
            ("submission_sequence", Dtype::Int64, vec![1]),
            (
                "completion_records",
                Dtype::Int64,
                vec![2, self.request_capacity(), self.completion_fields()],
            ),
        ] {
            let buffer = self.buffer(name)?;
            if buffer.dtype != dtype || buffer.shape != shape {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!("invalid required buffer layout: {name}"),
                ));
            }
        }
        let logprobs = self.max_top_logprobs()? != 0;
        self.prompt_logprob_capacity()?;
        if let Some(buffer) = self.buffers.iter().find(|buffer| buffer.name == "completion_speculative_survival") {
            if buffer.dtype != Dtype::Float32
                || buffer.shape != [2, self.request_capacity(), self.completion_token_capacity - 1] {
                return Err("completion_speculative_survival requires two float32 frames of completion_token_capacity minus one prefixes per request slot".into());
            }
        }
        if let Some(buffer) = self.buffers.iter().find(|buffer| buffer.name == "proposal_confidence") {
            if buffer.dtype != Dtype::Float32 || buffer.shape.len() != 3
                || buffer.shape[0] != 2 || buffer.shape[1] != self.request_capacity()
                || !(1..self.completion_token_capacity).contains(&buffer.shape[2]) {
                return Err("proposal confidence requires [2, request_capacity, draft_capacity] float32 frames indexed by submission row (sized to max_active.next_power_of_two()) and draft depth 1..=completion_token_capacity - 1".into());
            }
        }
        if let Some(buffer) = self.buffers.iter().find(|buffer| buffer.name == "readiness_timestamps") {
            if buffer.dtype != Dtype::Int64 || buffer.shape.len() != 2 || buffer.shape[0] != 2
                || buffer.shape[1] == 0 || buffer.shape[1] % 3 != 0
                || buffer.shape[1] / 3 > super::MAX_READINESS_INTERVALS
                || buffer.strides != [buffer.shape[1], 1] {
                return Err("readiness timestamps require two contiguous int64 frames of three timestamps per interval".into());
            }
        }
        self.validate_tuning()?;
        self.validate_grammar_delivery()?;
        if !self.peer_copy_graphs.is_empty() && self.peer_copy_graphs.len() != self.graphs.len() {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "peer_copy_graphs length must match graphs when populated",
            ));
        }
        let mut names = HashSet::new();
        let mut host_spans = HashMap::<&str, (usize, usize)>::new();
        let all_outputs: HashSet<&str> = self
            .graphs
            .iter()
            .flat_map(|graph| {
                graph
                    .output_bindings
                    .iter()
                    .map(|binding| binding.buffer_name.as_str())
            })
            .collect();
        for graph in &self.graphs {
            if graph.kind == GraphKind::DiffusionDecode && graph.output_bindings.is_empty() {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "diffusion decode graph {} requires at least one output binding",
                        graph.name
                    ),
                ));
            }
            let mut graph_outputs = HashSet::new();
            for binding in &graph.output_bindings {
                if binding.buffer_name.is_empty()
                    || !graph_outputs.insert(binding.buffer_name.as_str())
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!("empty or duplicate output binding in {}", graph.name),
                    ));
                }
                if matches!(
                    binding.buffer_name.as_str(),
                    "frame_index"
                        | "submission_sequence"
                        | "completion_records"
                        | "completion_logprobs"
                        | "prompt_logprobs"
                        | "proposal_confidence"
                        | "completion_speculative_survival"
                        | "readiness_timestamps"
                ) {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "output binding cannot alias reserved buffer {:?}",
                            binding.buffer_name
                        ),
                    ));
                }
                let out_buf = self.buffer(&binding.buffer_name)?;
                if graph.batch_capacity == 0
                    || out_buf.nbytes == 0
                    || out_buf.shape.first() != Some(&graph.batch_capacity)
                    || !out_buf.nbytes.is_multiple_of(graph.batch_capacity)
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "output binding {:?} in {} must match leading batch_capacity {} with positive evenly divisible byte extent",
                            binding.buffer_name, graph.name, graph.batch_capacity
                        ),
                    ));
                }
            }
            if graph.kind == GraphKind::Speculative {
                if graph.packed_token_capacity < graph.batch_capacity
                    || graph.packed_token_capacity
                        > graph.batch_capacity.saturating_mul(graph.token_capacity)
                    || graph.draft_tokens > self.completion_token_capacity - 1
                    || (graph.token_capacity == 1 && graph.draft_tokens != 0)
                {
                    return Err("speculative B/D/W/P geometry is invalid".into());
                }
            } else if matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                && graph.batch_capacity >= 2
            {
                if graph.draft_tokens != 0
                    || !valid_packed_prefill_geometry(
                        graph.batch_capacity,
                        graph.token_capacity,
                        graph.packed_token_capacity,
                        self.request_capacity(),
                        None,
                    )
                {
                    return Err("packed prefill B/W/P geometry is invalid".into());
                }
            } else if graph.packed_token_capacity != 0 || graph.draft_tokens != 0 {
                return Err(
                    "draft depth and target rows require a speculative or packed prefill operation"
                        .into(),
                );
            }
            if graph.confidence_width > 0 {
                let confidence = self.buffer("proposal_confidence")?;
                if graph.kind != GraphKind::Speculative
                    || graph.confidence_width != graph.draft_tokens
                    || confidence.dtype != Dtype::Float32
                    || confidence.shape.len() != 3
                    || confidence.shape[0] != 2
                    || confidence.shape[1] != self.request_capacity()
                    || confidence.shape[2] < graph.confidence_width
                    || confidence.shape[2] > self.completion_token_capacity - 1 {
                    return Err("confidence output requires a speculative graph whose confidence_width equals draft_tokens and [2, request_capacity, draft_capacity] float32 submission-row frames covering confidence_width within draft depth 1..=completion_token_capacity - 1".into());
                }
            }
            if graph.name.is_empty() || !names.insert(&graph.name) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "graph names must be nonempty and unique",
                ));
            }
            let valid = match graph.kind {
                GraphKind::Mixed => {
                    (2..=self.request_capacity()).contains(&graph.batch_capacity)
                        && (1..=self.completion_token_capacity).contains(&graph.token_capacity)
                        && graph.prefill_capacity >= 64
                        && graph.prefill_capacity.is_multiple_of(64)
                        && graph.packed_tokens() <= i32::MAX as usize
                        && graph
                            .prefill_capacity
                            .checked_add((graph.batch_capacity - 1) * graph.token_capacity)
                            .is_some()
                }
                GraphKind::Speculative => {
                    (1..=self.request_capacity()).contains(&graph.batch_capacity)
                        && (1..=self.completion_token_capacity).contains(&graph.token_capacity)
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    if graph.batch_capacity == 1 {
                        [1, 16].contains(&graph.token_capacity)
                            || (graph.token_capacity >= 64
                                && graph.token_capacity.is_multiple_of(64))
                    } else {
                        // `batch_capacity >= 2` packed prefill geometry was validated above.
                        graph.batch_capacity >= 2
                    }
                }
                GraphKind::ScoredPrefill => {
                    graph.batch_capacity == 1
                        && ([1, 16].contains(&graph.token_capacity)
                            || (graph.token_capacity >= 64
                                && graph.token_capacity.is_multiple_of(64)))
                }
                GraphKind::Vision => graph.batch_capacity == 1 && graph.token_capacity > 0,
                GraphKind::AudioEncode => graph.batch_capacity == 1 && graph.token_capacity == 1,
                GraphKind::DiffusionEncode
                | GraphKind::DiffusionDenoise
                | GraphKind::DiffusionDecode => {
                    (1..=self.request_capacity()).contains(&graph.batch_capacity)
                        && graph.token_capacity > 0
                        && graph.batch_capacity.checked_mul(graph.token_capacity).is_some()
                }
                _ => {
                    (1..=self.request_capacity()).contains(&graph.batch_capacity)
                        && graph.token_capacity == 1
                }
            };
            if !valid || (graph.kind != GraphKind::Mixed && graph.prefill_capacity != 0) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!("unsupported graph capacities: {}", graph.name),
                ));
            }
            let mut bound = HashSet::new();
            for binding in &graph.input_bindings {
                if !bound.insert(binding.buffer_name.as_str())
                    || all_outputs.contains(binding.buffer_name.as_str())
                    || ["completion_records", "completion_logprobs", "prompt_logprobs", "readiness_timestamps",
                        "completion_speculative_survival"].contains(&binding.buffer_name.as_str())
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!("duplicate or output-only input binding in {}", graph.name),
                    ));
                }
                let buffer = self.buffer(&binding.buffer_name)?;
                let end = binding
                    .host_offset
                    .checked_add(binding.nbytes)
                    .ok_or_else(|| {
                        Error::execution(ExecutionError::Manifest, "host input span overflow")
                    })?;
                if binding.nbytes != buffer.nbytes
                    || binding.host_offset % buffer.dtype.size() != 0
                    || end > self.input_frame_bytes
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!("invalid host input binding: {}", binding.buffer_name),
                    ));
                }
                let span = (binding.host_offset, end);
                if let Some(previous) = host_spans.insert(&binding.buffer_name, span) {
                    if previous != span {
                        return Err(Error::execution(
                            ExecutionError::Manifest,
                            "one buffer has different host offsets across graphs",
                        ));
                    }
                }
            }
            if bound.contains("prompt_target_tokens") != (graph.kind == GraphKind::ScoredPrefill) {
                return Err("only scored prefill graphs bind prompt targets".into());
            }
            if logprobs && graph.kind.samples() {
                if !bound.contains("logprob_requested") {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "sampling graphs require the generation logprob reporting flag",
                    ));
                }
                if self.logprob_token_id_capacity() != 0
                    && (!bound.contains("logprob_token_ids")
                        || !bound.contains("logprob_token_id_counts"))
                {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "sampling graphs require explicit logprob token ID inputs",
                    ));
                }
            }
            if !bound.contains("frame_index") || !bound.contains("submission_sequence") {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!("graph {} lacks reserved input bindings", graph.name),
                ));
            }
            if graph.kind == GraphKind::Mixed {
                let row = self.buffer("prefill_row")?;
                if row.dtype != Dtype::Int32 || row.shape != [1] || !bound.contains("prefill_row") {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "mixed graphs require an int32[1] prefill_row input",
                    ));
                }
            }
        }
        let mut spans: Vec<_> = host_spans.values().copied().collect();
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "different input buffers overlap in host frame",
            ));
        }
        self.validate_video_outputs()?;
        self.validate_audio_output_graphs()?;
        if self.max_output_readback_bytes(true)? > isize::MAX as usize {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "output readback extent exceeds addressable memory",
            ));
        }
        Ok(())
    }
}
