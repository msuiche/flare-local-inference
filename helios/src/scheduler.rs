/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded live-request resources and scheduling with CUDA-fenced retirement.

mod cost;
mod checkpoints;
pub use checkpoints::CheckpointAccounting;
pub mod diffusion;
pub use diffusion::{
    DiffusionCatalog, DiffusionCompletionEvent, DiffusionCostKey, DiffusionGraphEntry,
    DiffusionLane, DiffusionOutputKind, DiffusionPhase, DiffusionPlan, DiffusionPolicyConfig,
    DiffusionRequestSpec, DiffusionResolution, DiffusionScheduler, DiffusionStep,
};
mod learning;
mod policy;
mod refresh;
mod service;
mod sharing;
mod utility;
pub use utility::ValueRate;
#[cfg(feature = "server")]
pub(crate) use cost::observed_duration_ns;
#[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
pub use cost::RetainedGraphCost;
pub use policy::{PolicyConfig, RequestAccounting, TtftOrder};
type PlanOrigin = refresh::PlanOrigin<cost::Key>;
pub use sharing::{EvictedCheckpoint, NextAdmission};
pub mod speculation;
mod rounds;
#[cfg(test)]
mod valuation;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use crate::cache::{
    CheckpointId, CompletionUpdate, ConditioningEvent, EvictionReport, EvictionTarget, Fence,
    Lookup, PageId, PrefixCheckpointCache, PrefixHistory, PrefixKey, Publication, PublishResult,
    ReclaimStep, Reclaimable, SnapshotId, StateSnapshot, RetentionRole, RetentionRank,
};
use crate::execution::{CompletionRecord, GraphKind, REQUEST_LANES};
use flare_selene::{InboundTicket, PublishedCheckpoint};
use crate::{Result, Shutdown};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RequestHandle {
    pub slot: u32,
    pub generation: u64,
}

pub use flare_selene::StateSlotId;

/// Reserved inter-tier KV page migration batch for one idle pinned checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvPageMigrationPlan {
    pub checkpoint: CheckpointId,
    /// `(source_page, destination_page)` pairs to copy across all KV planes.
    pub pairs: Vec<(PageId, PageId)>,
    /// Highest model-stream fence that wrote or read the checkpoint before migration began.
    pub required_fence: Fence,
}

/// Coalesced multi-checkpoint demotion or promotion batch sharing one GPU copy submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvPageMigrationBatch {
    pub plans: Vec<KvPageMigrationPlan>,
    /// Flat concatenation of all `plans[*].pairs` with mutually disjoint sources and destinations.
    pub pairs: Vec<(PageId, PageId)>,
    /// Highest model-stream fence across every checkpoint in `plans`.
    pub required_fence: Fence,
}

/// Copy direction of an inter-tier KV page migration batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvMigrationDirection {
    /// Device VRAM pages move into host VMM.
    Demote,
    /// Host VMM pages move into device VRAM.
    Promote,
}

/// Low-watermark ratio (10% free device pages) triggering proactive background demotion.
const PROACTIVE_DEMOTION_LOW_WATERMARK_DEN: usize = 10;
/// Target free headroom ratio (20% free device pages) for proactive background demotion.
const PROACTIVE_DEMOTION_TARGET_DEN: usize = 5;
/// Maximum pages scheduled per proactive background demotion ticket.
pub const PROACTIVE_DEMOTION_MAX_PAGES: usize = 256;

/// Minimum expected decode tokens before promoting host VMM prefix pages back into device
/// VRAM. Very short replies (e.g. `max_new_tokens == 1`) and `prompt_logprobs` requests attend
/// directly to host VMM pages rather than paying bulk PCIe promotion bandwidth for a single step.
pub const MIN_PROMOTE_DECODE_TOKENS: u32 = 8;

/// Read-only device VRAM residency summary for a validated candidate admission plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceAdmissionDemand {
    pub hit_checkpoint: Option<CheckpointId>,
    /// Private/reserved pages admission will allocate beyond the matched prefix (including
    /// inbound host-store restore pages when creating a new restore ticket).
    pub tail_pages: usize,
    /// Free device pages that prefix promotion must leave for this request's own writable
    /// pages. Equals `tail_pages` while host pages are writable. When writable allocations are
    /// restricted to device VRAM, it covers the full requested generation, because promoted
    /// prefix pages count against that range and would otherwise end a growable request's
    /// generation early even though the prefix could stay in host memory.
    pub reserve_pages: usize,
    /// Unpinned host VMM pages along `hit_checkpoint`'s ancestor chain eligible for promotion.
    pub promotable_host_pages: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SchedulerLimits {
    pub max_active: usize,
    /// Physical request slots and buffer strides fixed by graph capture.
    pub request_slots: usize,
    pub max_sequence_tokens: usize,
    pub prefill_chunk_size: usize,
    pub pages: u32,
    /// Prefix-cache rows, separate from the fixed execution partition.
    pub snapshots: u32,
}

impl SchedulerLimits {
    pub fn request_capacity(&self) -> usize {
        self.request_slots
    }

    pub(crate) fn validate_prefill(&self) -> Result<()> {
        if self.prefill_chunk_size < 64
            || !self.prefill_chunk_size.is_multiple_of(64)
            || self.prefill_chunk_size > self.max_sequence_tokens
        {
            return Err(crate::Error::execution(
                crate::ExecutionError::Manifest,
                "prefill_chunk_size must be divisible by 64 and within 64..=context",
            ));
        }
        Ok(())
    }
}

/// Maximum stranded final-step tail length (tokens) that triggers penultimate chunk balancing.
const PREFILL_TAIL_BALANCE_MAX_TAIL: usize = 4096;
/// Minimum `prefill_chunk_size` for tail balancing so small chunk sizes (<= 8192) stay untouched.
const PREFILL_TAIL_BALANCE_MIN_CHUNK: usize = 12_288;

/// Required token capacities for a validated, 64-aligned prefill chunk limit.
/// Prepared prefill token capacities: starting at 256, doubling to a step of at least 512 tokens
/// and a quarter of the chunk, then growing by that step, then the chunk size itself. Matches
/// `ignition.components.capacity.prefill_capacities`.
pub fn prefill_capacities(chunk_size: usize) -> impl Iterator<Item = usize> {
    let step = 512.max(chunk_size / 4 / 512 * 512);
    std::iter::successors(Some(256usize), |capacity| capacity.checked_mul(2))
        .take_while(move |capacity| *capacity < chunk_size.min(step))
        .chain(
            std::iter::successors(Some(step), move |capacity| capacity.checked_add(step))
                .take_while(move |capacity| *capacity < chunk_size),
        )
        .chain(std::iter::once(chunk_size))
}

type GraphGeometry = (GraphKind, usize, usize, usize, usize, usize);

#[derive(Clone, Debug)]
pub struct SchedulerCapabilities {
    pub completion_token_capacity: usize,
    pub vocabulary: usize,
    /// Logical history tokens per appendable page, including compressed or sharded storage.
    /// Recurrent state and sliding windows occupy separately reserved continuation rows.
    pub page_tokens: usize,
    pub vision: crate::model::VisionCapabilities,
    pub draft_pages_per_request: usize,
    /// Host completion inputs keyed by kind, batch, draft depth, width, packed rows and prefill rows.
    /// Graphs requiring these values drain before another generation round.
    pub completion_inputs: Vec<(GraphGeometry, Vec<String>)>,
    /// Graph geometries `(kind, batch, drafts, width, packed, prefill)` delivering
    /// conditional grammar bitmasks asynchronously mid-graph.
    pub async_grammar_graphs: Vec<GraphGeometry>,
    pub speculative_allocations: Vec<(usize, usize, usize, usize, crate::execution::PrefixAllocation)>,
    /// Execution state rows each active request holds; None, the widest speculative graph's width.
    pub state_rows_per_request: Option<usize>,
    /// Core-declared FP32 forward parameters validated and hashed into every admission plan.
    pub core_parameters: Vec<crate::model::contract::CoreParameter>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub cache_lookups: u64,
    pub cache_hits: u64,
    /// Prompt tokens of admitted requests offered to GPU prefix lookups.
    pub cache_lookup_tokens: u64,
    pub reused_tokens: u64,
    pub snapshot_publications: u64,
    pub snapshot_evictions: u64,
    pub message_checkpoints: u64,
    pub prompt_checkpoints: u64,
    pub active_requests: usize,
    pub free_slots: usize,
    pub retiring_slots: usize,
    pub free_pages: usize,
    /// Free KV pages backed by device VRAM (`page_id < device_pages`).
    pub free_device_pages: usize,
    /// Free KV pages backed by host VMM (`page_id >= device_pages`).
    pub free_host_pages: usize,
    /// Idle checkpoint KV pages migrated from device VRAM to host VMM.
    pub device_pages_demoted: u64,
    /// Prefix-hit checkpoint KV pages promoted from host VMM back into device VRAM.
    pub device_pages_promoted: u64,
    pub free_snapshots: usize,
    pub snapshot_capacity: usize,
    pub snapshot_backing_pages: usize,
    pub cached_checkpoints: usize,
    pub cached_pages: usize,
    /// Cached checkpoint pages whose checkpoint has at least one active pin.
    pub cached_pages_pinned: usize,
    /// Distinct KV pages currently held by active requests (private pages,
    /// active inbound restore destination pages, and deduplicated shared prefix
    /// pages; excludes `reserved_kv_pages`).
    pub request_kv_pages: usize,
    /// KV pages reserved for active requests' upcoming prefill, decode, and
    /// draft writes (not yet held by a request and not in `cached_pages`).
    pub reserved_kv_pages: usize,
    pub host_lookups: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    /// Requests waiting in `Inbound` for a host restore; they count as active.
    pub inbound_waiting: usize,
    /// Growable requests finished early to free KV pages and requeued by the runtime.
    pub preemptions: u64,
    pub checkpoint_anchor_captures: u64,
    pub checkpoint_message_captures: u64,
    pub checkpoint_endpoint_captures: u64,
    pub checkpoint_skip_unknown_cost: u64,
    pub checkpoint_skip_work_budget: u64,
    pub checkpoint_skip_storage: u64,
    pub checkpoint_extra_work_ns: u64,
    pub checkpoint_anchor_guards: usize,
}

impl SchedulerStats {
    /// Cached checkpoint pages whose checkpoint currently has zero pins.
    pub fn cached_pages_idle(&self) -> usize {
        self.cached_pages.saturating_sub(self.cached_pages_pinned)
    }
}

#[derive(Clone)]
pub struct RequestSpec {
    pub prompt: Vec<u32>,
    pub message_boundaries: Vec<usize>,
    pub conditioning: Vec<ConditioningEvent>,
    pub max_new_tokens: u32,
    pub grammar_constrained: bool,
    pub prompt_logprobs: bool,
    /// Reserve pages for the prompt and one page of output, then grow them while the
    /// request decodes. When pages run out the scheduler may preempt such a request:
    /// it finishes through its terminal checkpoint and the runtime readmits its history.
    pub growable_output: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction` instead of budgeting its split
    /// (also guards against merging across the interior message anchor when
    /// `prefill_tail_merge` is enabled).
    pub preserve_message_anchor: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestPhase {
    Initialize,
    /// Waiting for a host-restored checkpoint; never selected by `plan`.
    Inbound,
    Restore,
    Vision,
    AudioEncode,
    Prefill,
    Resume,
    Decode,
    Snapshot,
    Finishing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundaryKind {
    Message,
    Prompt,
    ConditionedWindow,
}
#[derive(Clone, Copy, Debug)]
struct BoundaryCapture {
    kind: BoundaryKind,
    snapshot: SnapshotId,
    consumed_tokens: u64,
    resume: RequestPhase,
    role: RetentionRole,
}

#[derive(Clone, Debug)]
#[cfg(any(feature = "server", test))]
pub(crate) struct ConditionedInput {
    pub token_span: std::ops::Range<usize>,
    pub feature_range: std::ops::Range<usize>,
    pub patches: usize,
}

#[derive(Clone, Debug)]
struct ConditionedWindow {
    #[cfg(any(feature = "server", test))]
    inputs: std::ops::Range<usize>,
    #[cfg(any(feature = "server", test))]
    token_start: usize,
    prefill_end: usize,
    #[cfg(any(feature = "server", test))]
    features: Vec<std::ops::Range<usize>>,
    patches: VecDeque<usize>,
}

pub struct LiveRequest {
    pub image_slot: Option<usize>,
    pub audio_slot: Option<usize>,
    audio_encode_pending: bool,
    conditioned_features: Option<Vec<std::ops::Range<usize>>>,
    conditioned_inputs_ready: bool,
    conditioned_windows: VecDeque<ConditionedWindow>,
    window_snapshot: Option<SnapshotId>,
    window_snapshot_ready: bool,
    window_restore: bool,
    epoch: u64,
    acceptance: speculation::AcceptanceProfile,
    accounting: RequestAccounting,
    pub handle: RequestHandle,
    pub state_slot: StateSlotId,
    pub terminal_snapshot: Option<SnapshotId>,
    pub phase: RequestPhase,
    pub consumed_tokens: u64,
    pub generated_tokens: u32,
    pub prompt_tokens: usize,
    pub grammar_constrained: bool,
    /// True when this constrained request uses asynchronous mid-graph grammar delivery
    /// rather than synchronous host-uploaded masks.
    pub async_grammar: bool,
    pub preserve_message_anchor: bool,
    pub defer_uneconomical_anchor: bool,
    pub capture_prompt_endpoint: bool,
    pub error_code: Option<i64>,
    prompt_logprobs: bool,
    execution_limit: u64,
    history: PrefixHistory,
    tokens: Vec<u32>,
    prefix: Option<CheckpointId>,
    prefix_tokens: u64,
    admission_reused_tokens: u64,
    inbound_reused_tokens: u64,
    message_boundaries: Vec<usize>,
    checkpoints: CheckpointAccounting,
    anchor_guard: Option<SnapshotId>,
    checkpoint_capture: Option<checkpoints::ArmedCapture>,
    checkpoint_copy_ns: u64,
    message_snapshot: Option<SnapshotId>,
    prompt_snapshot: Option<SnapshotId>,
    boundary_capture: Option<BoundaryCapture>,
    prefix_snapshot: Option<SnapshotId>,
    shared_pages: Vec<PageId>,
    private_pages: Vec<PageId>,
    reserved_pages: Vec<PageId>,
    max_new_tokens: u32,
    scheduled_consumed: u64,
    /// True after a non-terminal prefill chunk skips trailing continuation layers
    /// on a core with `GraphKind::TerminalPrefill`, until `TerminalPrefill` completes.
    deferred_prefill: bool,
    last_use: Fence,
    pending: usize,
    terminal_snapshot_ready: bool,
    vision_patches: VecDeque<usize>,
    prefill_spans: Vec<std::ops::Range<usize>>,
    growable_output: bool,
    /// Finishing to free its pages; the runtime readmits its history instead of completing it.
    preempted: bool,
    admission_order: u64,
    core_parameters: crate::model::CoreParameters,
}

impl LiveRequest {
    pub fn core_parameters(&self) -> &crate::model::CoreParameters {
        &self.core_parameters
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    pub fn deferred_prefill(&self) -> bool {
        self.deferred_prefill
    }

    pub fn checkpoint_accounting(&self) -> CheckpointAccounting {
        self.checkpoints.clone()
    }

    fn prefill_kind(&self) -> GraphKind {
        if self.prompt_logprobs { GraphKind::ScoredPrefill } else { GraphKind::Prefill }
    }

    fn prefill_emits_token(&self, end: usize) -> bool {
        end == self.prompt_tokens && self.max_new_tokens > 0
    }

    pub(crate) fn feature_index(&self, canonical: i32) -> Result<i64> {
        if canonical < 0 {
            return Ok(i64::from(canonical));
        }
        let Some(ranges) = &self.conditioned_features else {
            return Ok(i64::from(canonical));
        };
        let mut destination = 0usize;
        for range in ranges {
            if range.contains(&(canonical as usize)) {
                return i64::try_from(destination + canonical as usize - range.start)
                    .map_err(|_| "image feature index exceeds integer range".into());
            }
            destination += range.len();
        }
        Err("prefill references an image feature omitted from execution".into())
    }

    pub fn accounting(&self) -> &RequestAccounting {
        &self.accounting
    }

    pub fn acceptance(&self) -> &speculation::AcceptanceProfile {
        &self.acceptance
    }

    pub fn prefix(&self) -> Option<CheckpointId> {
        self.prefix
    }
    pub fn prefix_snapshot(&self) -> Option<SnapshotId> {
        if self.window_restore {
            self.window_snapshot
        } else {
            self.prefix_snapshot
        }
    }
    #[cfg(feature = "server")]
    pub(crate) fn conditioned_input_end(&self) -> usize {
        self.conditioned_windows
            .front()
            .map_or(usize::MAX, |window| window.inputs.end)
    }
    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_window_ready(&self) -> bool {
        self.window_snapshot_ready
    }
    fn following_conditioned_window(&self) -> Option<&ConditionedWindow> {
        let window = self.conditioned_windows.front()?;
        (self.vision_patches.is_empty() && self.consumed_tokens as usize == window.prefill_end)
            .then(|| self.conditioned_windows.get(1))
            .flatten()
    }
    fn prefill_limit(&self) -> usize {
        if let Some(window) = self.following_conditioned_window() {
            return window.prefill_end;
        }
        self.conditioned_windows
            .front()
            .map_or(self.prompt_tokens, |window| window.prefill_end)
    }
    fn prompt_phase(&self) -> RequestPhase {
        if !self.vision_patches.is_empty() {
            RequestPhase::Vision
        } else if self.audio_encode_pending {
            RequestPhase::AudioEncode
        } else if self.consumed_tokens == self.prompt_tokens as u64 {
            RequestPhase::Resume
        } else {
            RequestPhase::Prefill
        }
    }
    pub fn reused_prompt_tokens(&self) -> u64 {
        self.admission_reused_tokens
    }
    pub(super) fn initial_prefill_tokens(&self) -> usize {
        self.prompt_tokens
            .saturating_sub(self.admission_reused_tokens as usize)
            .max(1)
    }
    pub fn snapshot_destination(&self) -> SnapshotId {
        self.boundary_capture
            .map(|c| c.snapshot)
            .or(self.terminal_snapshot)
            .expect("scheduled snapshot owns a destination")
    }
    pub fn snapshot_consumed(&self) -> u64 {
        self.boundary_capture
            .map_or(self.consumed_tokens, |c| c.consumed_tokens)
    }
    pub fn last_use(&self) -> Fence {
        self.last_use
    }
    pub fn preempted(&self) -> bool {
        self.preempted
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn pages(&self) -> impl Iterator<Item = PageId> + '_ {
        self.shared_pages.iter().chain(&self.private_pages).copied()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledLane {
    pub request: RequestHandle,
    /// Upper bound on the committed start, not a queued GPU position.
    pub start_position: u64,
    pub tokens: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedStep {
    pub prefill_capacity: usize,
    /// Index in the active lane list; absent when only decode rows are populated.
    pub prefill_row: Option<usize>,
    pub speculative: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledStep {
    pub draft_tokens: usize,
    pub kind: GraphKind,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub mixed: Option<MixedStep>,
    pub lanes: Vec<ScheduledLane>,
    /// Completion feedback must be processed before another action is submitted.
    pub requires_feedback: bool,
}

impl ScheduledStep {
    fn lane_advance_ceiling(&self, lane: &ScheduledLane) -> usize {
        if self.kind == GraphKind::Speculative {
            lane.tokens.min(self.packed_token_capacity)
        } else {
            lane.tokens
        }
    }

    pub fn validate_mixed(&self) -> Result<()> {
        if self.kind == GraphKind::Speculative {
            if self.draft_tokens == usize::MAX || self.token_capacity == 0
                || (self.token_capacity == 1 && self.draft_tokens != 0)
                || self.packed_token_capacity < self.batch_capacity
                || !(1..=REQUEST_LANES).contains(&self.batch_capacity)
                || self.lanes.is_empty() || self.lanes.len() > self.batch_capacity
                || self.lanes.iter().any(|lane| !(1..=self.token_capacity.min(self.draft_tokens + 1)).contains(&lane.tokens))
                || self.lanes.iter().enumerate().any(|(i, lane)| self.lanes[..i].iter().any(|other| other.request.slot == lane.request.slot)) {
                return Err("speculative lanes exceed their captured geometry".into());
            }
        } else if self.draft_tokens != 0 {
            return Err("proposal depth belongs only to speculative steps".into());
        }
        if matches!(self.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && self.batch_capacity >= 2
        {
            if !crate::execution::valid_packed_prefill_geometry(
                self.batch_capacity,
                self.token_capacity,
                self.packed_token_capacity,
                REQUEST_LANES,
                None,
            ) || self.lanes.is_empty()
                || self.lanes.len() > self.batch_capacity
                || self
                    .lanes
                    .iter()
                    .any(|lane| lane.tokens == 0 || lane.tokens > self.token_capacity)
                || self
                    .lanes
                    .iter()
                    .try_fold(0usize, |sum, lane| sum.checked_add(lane.tokens))
                    .is_none_or(|sum| sum > self.packed_token_capacity)
                || self.lanes.iter().enumerate().any(|(i, lane)| {
                    self.lanes[..i]
                        .iter()
                        .any(|other| other.request.slot == lane.request.slot)
                })
            {
                return Err("packed prefill lanes exceed their captured geometry".into());
            }
        } else if self.packed_token_capacity != 0
            && (self.kind != GraphKind::Speculative
                || self.packed_token_capacity < self.batch_capacity
                || self.packed_token_capacity
                    > self.batch_capacity.saturating_mul(self.token_capacity))
        {
            return Err("speculative physical token capacity is invalid".into());
        }
        match &self.mixed {
            None if self.kind != GraphKind::Mixed => Ok(()),
            Some(m)
                if self.kind == GraphKind::Mixed
                    && (2..=REQUEST_LANES).contains(&self.batch_capacity)
                    && !self.lanes.is_empty()
                    && self.lanes.len() <= self.batch_capacity
                    && m.prefill_capacity >= 64
                    && m.prefill_capacity.is_multiple_of(64)
                    && m.prefill_row.is_none_or(|row| row < self.lanes.len())
                    && self.token_capacity > 0
                    && (m.speculative || self.token_capacity == 1)
                    && self.lanes.iter().enumerate().all(|(row, lane)| {
                        lane.tokens > 0
                            && lane.tokens
                                <= if m.prefill_row == Some(row) {
                                    m.prefill_capacity
                                } else {
                                    self.token_capacity
                                }
                    }) =>
            {
                Ok(())
            }
            _ => Err("mixed step roles do not match its graph or lane capacities".into()),
        }
    }

    pub fn prefill_capacity(&self) -> usize {
        self.mixed.as_ref().map_or(0, |m| m.prefill_capacity)
    }

    fn geometry(&self) -> GraphGeometry {
        (
            self.kind,
            self.batch_capacity,
            self.draft_tokens,
            self.token_capacity,
            self.packed_token_capacity,
            self.prefill_capacity(),
        )
    }

    pub fn lane_kind(&self, row: usize) -> GraphKind {
        match &self.mixed {
            Some(m) if m.prefill_row == Some(row) => GraphKind::Prefill,
            Some(m) if m.speculative => GraphKind::Speculative,
            Some(_) => GraphKind::Decode,
            None => self.kind,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CostFreshness {
    #[default]
    Unknown,
    Fresh,
    Stale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimingOrigin {
    #[default]
    Discovery,
    Ordinary,
    Refresh,
    Acceptance,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SubmittedTiming {
    pub retained_ns: u64,
    pub observed_at_ns: Option<u64>,
    pub freshness: CostFreshness,
    pub origin: TimingOrigin,
    pub credit_ns: f64,
    pub commit_ns: u64,
    pub selected_at_ns: u64,
    pub refresh_episode: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct SelectedCost {
    retained_ns: u64,
    observed_at_ns: Option<u64>,
    freshness: CostFreshness,
    selected_at_ns: u64,
}

/// An immutable selection with frozen estimates. Commit rechecks request state,
/// feedback barriers, and refresh eligibility without rerunning selection.
#[derive(Clone, Debug)]
pub struct ScheduledPlan {
    owner: Arc<()>,
    step: ScheduledStep,
    epochs: Vec<u64>,
    estimated_duration_ns: u64,
    pub rate: ValueRate,
    selection_value_rate: f64,
    selection_log_scale: f64,
    origin: PlanOrigin,
    selected_cost: SelectedCost,
    checkpoint_plans: Vec<checkpoints::CapturePlan>,
    cold_seed_prefill: bool,
}

impl ScheduledPlan {
    pub fn estimated_duration_ns(&self) -> u64 {
        self.estimated_duration_ns
    }
    /// Selection value rate that won scheduling arbitration (pre-tail-balance when
    /// `prefill_tail_balance` resizes a penultimate prefill step).
    pub fn value_rate(&self) -> ValueRate {
        self.rate
    }
    /// Scalar selection value rate that won scheduling arbitration (pre-tail-balance when
    /// `prefill_tail_balance` resizes a penultimate prefill step).
    pub fn selection_value_rate(&self) -> f64 {
        self.selection_value_rate
    }
    pub fn selection_log_scale(&self) -> f64 {
        self.selection_log_scale
    }
}

/// Selected execution step from either modality on a unified scheduler.
#[derive(Clone, Debug)]
pub enum UnifiedPlan {
    Text(ScheduledPlan),
    Diffusion(DiffusionPlan),
}

struct TextSubmission {
    step: ScheduledStep,
    expected_tokens: [f64; REQUEST_LANES],
    origin: PlanOrigin,
    timing: SubmittedTiming,
    cold_seed_prefill: bool,
}

enum SubmissionPayload {
    Text(TextSubmission),
    Diffusion(diffusion::DiffusionSubmission),
}

struct Submission {
    payload: SubmissionPayload,
    expected_finish_ns: u64,
    estimated_duration_ns: u64,
    blocks_following: bool,
    participants: [Option<service::ServiceParticipant>; REQUEST_LANES],
}

impl Submission {
    fn as_text(&self) -> Option<&TextSubmission> {
        match &self.payload {
            SubmissionPayload::Text(sub) => Some(sub),
            SubmissionPayload::Diffusion(_) => None,
        }
    }

    fn as_diffusion(&self) -> Option<&diffusion::DiffusionSubmission> {
        match &self.payload {
            SubmissionPayload::Text(_) => None,
            SubmissionPayload::Diffusion(sub) => Some(sub),
        }
    }

    fn is_diffusion(&self) -> bool {
        matches!(self.payload, SubmissionPayload::Diffusion(_))
    }

    #[cfg(test)]
    fn text_step(&self) -> &ScheduledStep {
        &self.as_text().expect("expected text submission").step
    }
}

impl std::ops::Deref for TextSubmission {
    type Target = ScheduledStep;
    fn deref(&self) -> &Self::Target {
        &self.step
    }
}

impl std::ops::Deref for ScheduledPlan {
    type Target = ScheduledStep;

    fn deref(&self) -> &Self::Target {
        &self.step
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedToken {
    pub request: RequestHandle,
    pub token: u32,
    pub finished: bool,
}

struct RetiredRequest {
    image_slot: Option<usize>,
    audio_slot: Option<usize>,
    pages: Vec<PageId>,
    snapshots: [Option<SnapshotId>; 5],
    slot: usize,
    through: Fence,
}
struct Slot {
    generation: u64,
    request: Option<LiveRequest>,
    diffusion: Option<diffusion::LiveDiffusionRequest>,
    retiring: bool,
    retiring_diffusion: Option<diffusion::RetiringDiffusionSlot>,
}

impl Slot {
    fn new() -> Self {
        Self {
            generation: 0,
            request: None,
            diffusion: None,
            retiring: false,
            retiring_diffusion: None,
        }
    }

    fn has_live_request(&self) -> bool {
        self.request.is_some() || self.diffusion.is_some()
    }

    fn has_retiring(&self) -> bool {
        self.retiring || self.retiring_diffusion.is_some()
    }

    fn is_occupied(&self) -> bool {
        self.has_live_request() || self.has_retiring()
    }
}

/// A validated request with its prefix history and GPU cache lookup, before any
/// reservation. The worker consults the host store between `plan_admission` and
/// `admit_planned`.
#[derive(Clone)]
pub struct AdmissionPlan {
    history: PrefixHistory,
    lookup: Lookup,
    core_parameters: crate::model::CoreParameters,
}

impl AdmissionPlan {
    pub fn history(&self) -> &PrefixHistory {
        &self.history
    }
    /// Consumed count of the GPU checkpoint the lookup matched; zero on a miss.
    pub fn resident_tokens(&self) -> u64 {
        self.lookup.consumed_tokens
    }
}

/// A host record chain the worker chose to restore above the plan's GPU hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InboundRequest {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    /// Complete pages at `consumed_tokens` minus complete pages at the plan's
    /// resident count.
    pub pages: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admitted {
    pub handle: RequestHandle,
    /// Destination ids of the restore this admission started; `None` when the
    /// request joined a restore already in flight or needs none.
    pub ticket: Option<InboundTicket>,
}

/// Scheduler-owned destination of one host-to-GPU restore. Its pages, snapshot,
/// and pin on the GPU ancestor outlive the requests waiting for it.
struct Ticket {
    parent: Option<CheckpointId>,
    pages: Vec<PageId>,
    snapshot: SnapshotId,
    history: PrefixHistory,
    waiters: Vec<(RequestHandle, bool)>,
    demand_epoch: u64,
    role: RetentionRole,
    preserve_boundary: bool,
}

pub struct RequestScheduler {
    plan_owner: Arc<()>,
    limits: SchedulerLimits,
    capabilities: SchedulerCapabilities,
    identity: [u8; 32],
    cache: PrefixCheckpointCache,
    slots: Vec<Slot>,
    text_enabled: bool,
    diffusion: Option<diffusion::DiffusionState>,
    free_pages: BTreeSet<PageId>,
    /// Physical page boundary separating device VRAM pages (`0..device_pages`) from
    /// host VMM pages (`device_pages..limits.pages`).
    device_pages: u32,
    /// Incremental count of pages in `free_pages` with `page.0 < device_pages`, kept in sync
    /// on every `free_pages` mutation so `stats()` and `free_device_page_count()` stay O(1).
    free_device_pages: usize,
    /// True when host-tier KV pages (`page_id >= device_pages`) are backed by cross-rank shared
    /// physical host memory mapped read-only (`PROT_READ`) on peer local ranks. When enabled,
    /// every writable allocation (active prefill/decode pages, decode growth refills, conditioned
    /// re-reservations, and Selene inbound restore tickets) is strictly restricted to
    /// `0..device_pages`; host-tier pages are written exclusively by rank-0 demotion copies.
    shared_host_kv: bool,
    free_image_slots: BTreeSet<usize>,
    free_audio_slots: BTreeSet<usize>,
    free_snapshots: BTreeSet<SnapshotId>,
    snapshot_pages: Vec<std::ops::Range<u32>>,
    page_snapshot_refs: Vec<u32>,
    freeable_prefix_scratch: std::cell::RefCell<Vec<i32>>,
    projection_scratch: std::cell::RefCell<cache_memory::ProjectionScratch>,
    rounds_scratch: std::cell::RefCell<rounds::RoundsScratch>,
    visited_checkpoints_scratch: std::cell::RefCell<std::collections::HashSet<CheckpointId>>,
    /// Incremented whenever active requests or live inbound tickets change their
    /// checkpoint prefix set, keeping `active_request_kv_pages` O(1) across decode steps.
    prefix_topology_epoch: u64,
    cached_shared_pages: std::cell::Cell<(u64, usize)>,
    retired: Vec<RetiredRequest>,
    submissions: BTreeMap<Fence, Submission>,
    completed: Fence,
    submitted: Fence,
    now_ns: u64,
    policy: PolicyConfig,
    candidates: std::cell::RefCell<Vec<policy::Candidate>>,
    checkpoint_selections: std::cell::RefCell<Option<checkpoints::SelectionCache>>,
    stats: SchedulerStats,
    speculative_widths: Vec<usize>,
    speculative_fixed_width: Option<usize>,
    speculative_catalog: Vec<(usize, Vec<usize>)>,
    prefill_catalog: Vec<usize>,
    terminal_prefill_catalog: Vec<usize>,
    terminal_prefill_window: usize,
    scored_prefill_catalog: Vec<usize>,
    packed_prefill_catalog: Vec<(GraphKind, usize, usize, usize)>,
    mixed_catalog: Vec<(usize, usize, usize)>,
    /// `mixed_catalog` as (prompt capacity, physical rows, decode width), ascending. Prefill
    /// normalizers read it in this order to apply padding dominance across shapes.
    mixed_prefill_catalog: Vec<(usize, usize, usize)>,
    forecasts: rounds::Forecasts,
    costs: cost::ActionCosts,
    snapshot_discovery: Option<RequestHandle>,
    refresh: refresh::RefreshState,
    tickets: HashMap<PrefixKey, Ticket>,
    track_publications: bool,
    publications: Vec<CheckpointId>,
    offered_publications: BTreeSet<CheckpointId>,
    pending_reoffers: BTreeSet<CheckpointId>,
    /// Completion refreshes in retirement order, including repeated keys.
    /// The worker drains them on each host-store service pass.
    reused: Vec<PrefixKey>,
    track_evictions: bool,
    evictions: Vec<EvictedCheckpoint>,
    evictions_lost: bool,
    /// Offered ancestors compacted into each surviving live checkpoint, kept
    /// until the checkpoint leaves the cache so unready or deferred heirs carry
    /// compaction lineage to host stores on later publication.
    compacted_ancestors: HashMap<CheckpointId, Vec<PrefixKey>>,
    /// Latched when cache eviction cannot reclaim requested pages or snapshots
    /// while at least one checkpoint is pinned, signaling outbound offload
    /// writeback to promote to the urgent gate cadence until checkpoints unpin.
    pinned_eviction_pressure: bool,
    admissions: u64,
    /// Rounds left before the TTFT guard forces the overdue request again.
    ttft_interleave: u32,
    /// `TtftOrder::Shortest`: the next guarded round belongs to the oldest overdue request.
    ttft_owe_oldest: bool,
}

fn validate_state_slot_extent(limits: &SchedulerLimits, rows: usize) -> Result<()> {
    let extent = limits.max_active.checked_mul(rows)
        .and_then(|live| live.checked_add(1))
        .and_then(|live| live.checked_add(limits.snapshots as usize));
    if rows == 0 || extent.is_none_or(|extent| extent - 1 > u32::MAX as usize) {
        return Err("execution and snapshot state rows exceed state-slot identifiers".into());
    }
    Ok(())
}

impl RequestScheduler {
    pub fn new(
        identity: [u8; 32],
        limits: SchedulerLimits,
        capabilities: SchedulerCapabilities,
    ) -> Result<Self> {
        limits.validate_prefill()?;
        capabilities.vision.validate()?;
        crate::model::contract::validate_core_parameter_declarations(&capabilities.core_parameters)?;
        if capabilities.completion_token_capacity == 0
            || capabilities.draft_pages_per_request > limits.pages as usize
            || capabilities.vocabulary == 0
            || capabilities.vocabulary > i32::MAX as usize
        {
            return Err("invalid model scheduling capabilities".into());
        }

        if !(1..=REQUEST_LANES).contains(&limits.request_slots)
            || limits.max_active > limits.request_slots
            || !(1..=REQUEST_LANES).contains(&limits.max_active)
            || limits.max_sequence_tokens == 0
            || limits.pages == 0
            || limits.max_sequence_tokens > i64::MAX as usize
        {
            return Err("invalid live request capacities".into());
        }
        validate_state_slot_extent(&limits, capabilities.state_rows_per_request.unwrap_or(1))?;
        let cache = PrefixCheckpointCache::new(
            identity,
            limits.pages,
            limits.snapshots,
            capabilities.page_tokens,
        )?;
        let forecasts = rounds::Forecasts::new(capabilities.completion_token_capacity);
        Ok(Self {
            plan_owner: Arc::new(()),
            limits,
            free_image_slots: (0..capabilities.vision.feature_slots).collect(),
            free_audio_slots: BTreeSet::new(),
            capabilities,
            identity,
            cache,
            slots: (0..limits.max_active).map(|_| Slot::new()).collect(),
            text_enabled: true,
            diffusion: None,
            free_pages: (0..limits.pages).map(PageId).collect(),
            device_pages: limits.pages,
            free_device_pages: limits.pages as usize,
            shared_host_kv: false,
            free_snapshots: (0..limits.snapshots).map(SnapshotId).collect(),
            snapshot_pages: Vec::new(),
            page_snapshot_refs: vec![0; limits.pages as usize],
            freeable_prefix_scratch: std::cell::RefCell::new(Vec::new()),
            projection_scratch: std::cell::RefCell::new(
                cache_memory::ProjectionScratch::default(),
            ),
            rounds_scratch: std::cell::RefCell::new(rounds::RoundsScratch::default()),
            visited_checkpoints_scratch: std::cell::RefCell::new(
                std::collections::HashSet::with_capacity(limits.request_slots),
            ),
            prefix_topology_epoch: 0,
            cached_shared_pages: std::cell::Cell::new((u64::MAX, 0)),
            retired: Vec::new(),
            submissions: BTreeMap::new(),
            completed: Fence(0),
            submitted: Fence(0),
            now_ns: 0,
            policy: PolicyConfig::default(),
            candidates: policy::scratch(),
            checkpoint_selections: Default::default(),
            stats: SchedulerStats::default(),
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_catalog: Default::default(),
            prefill_catalog: prefill_capacities(limits.prefill_chunk_size).collect(),
            terminal_prefill_catalog: Vec::new(),
            terminal_prefill_window: 0,
            scored_prefill_catalog: Vec::new(),
            packed_prefill_catalog: Vec::new(),
            mixed_catalog: Vec::new(),
            mixed_prefill_catalog: Vec::new(),
            forecasts,
            costs: cost::ActionCosts::default(),
            snapshot_discovery: None,
            refresh: refresh::RefreshState::default(),
            tickets: HashMap::new(),
            track_publications: false,
            publications: Vec::new(),
            offered_publications: BTreeSet::new(),
            pending_reoffers: BTreeSet::new(),
            reused: Vec::new(),
            track_evictions: false,
            evictions: Vec::new(),
            evictions_lost: false,
            compacted_ancestors: HashMap::new(),
            pinned_eviction_pressure: false,
            admissions: 0,
            ttft_interleave: 0,
            ttft_owe_oldest: false,
        })
    }

    pub fn execution_width(&self) -> usize {
        self.speculative_catalog
            .iter()
            .flat_map(|(_, widths)| widths)
            .copied()
            .chain(self.mixed_catalog.iter().map(|(_, width, _)| *width))
            .max()
            .unwrap_or(1)
    }

    /// Execution state rows each active request holds, from its first state slot on.
    pub fn execution_rows(&self) -> usize {
        self.capabilities
            .state_rows_per_request
            .unwrap_or_else(|| self.execution_width())
    }

    pub fn prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if catalog.last() != Some(&self.limits.prefill_chunk_size)
            || catalog.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
            || catalog.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(
                "prefill graphs must be distinct aligned capacities covering the chunk size".into(),
            );
        }
        self.prefill_catalog = catalog;
        self.recompute_terminal_prefill_window();
        Ok(())
    }

    pub fn scored_prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("scored prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if !catalog.is_empty() && (catalog.last() != Some(&self.limits.prefill_chunk_size)
            || catalog.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
            || catalog.windows(2).any(|p| p[0] == p[1])) {
            return Err("scored prefill capacities must cover the chunk size".into());
        }
        self.scored_prefill_catalog = catalog;
        Ok(())
    }

    pub fn terminal_prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("terminal prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if catalog.iter().any(|n| {
            *n == 0 || !n.is_multiple_of(64) || *n > self.limits.prefill_chunk_size
        }) || catalog.windows(2).any(|p| p[0] == p[1])
        {
            return Err(
                "terminal prefill capacities must be distinct aligned capacities within the chunk size"
                    .into(),
            );
        }
        self.terminal_prefill_catalog = catalog;
        self.recompute_terminal_prefill_window();
        Ok(())
    }

    pub fn packed_prefill_graphs(
        &mut self,
        shapes: &[(GraphKind, usize, usize, usize)],
    ) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("packed prefill graphs must be selected before admission".into());
        }
        let mut catalog = shapes.to_vec();
        catalog.sort_unstable_by_key(|&(kind, batch, width, packed)| {
            (kind as u8, batch, width, packed)
        });
        if catalog.iter().any(|&(kind, batch, width, packed)| {
            !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                || !crate::execution::valid_packed_prefill_geometry(
                    batch,
                    width,
                    packed,
                    self.limits.request_slots,
                    Some(self.limits.prefill_chunk_size),
                )
        }) || catalog.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(
                "packed prefill shapes must be distinct aligned multi-request capacities within the chunk size"
                    .into(),
            );
        }
        self.packed_prefill_catalog = catalog;
        Ok(())
    }

    fn recompute_terminal_prefill_window(&mut self) {
        self.terminal_prefill_window = if self.terminal_prefill_catalog.is_empty() {
            0
        } else {
            self.prefill_catalog
                .iter()
                .copied()
                .filter(|capacity| self.terminal_prefill_catalog.binary_search(capacity).is_err())
                .max()
                .unwrap_or(0)
        };
    }

    pub(super) fn is_non_terminal_prefill(&self, kind: GraphKind, capacity: usize) -> bool {
        kind == GraphKind::Prefill && self.terminal_prefill_catalog.binary_search(&capacity).is_ok()
    }

    pub(super) fn is_non_terminal_prefill_step(
        &self,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        packed: usize,
    ) -> bool {
        if batch <= 1 {
            self.is_non_terminal_prefill(kind, capacity)
        } else {
            kind == GraphKind::Prefill
                && self
                    .packed_prefill_catalog
                    .binary_search_by_key(
                        &(GraphKind::TerminalPrefill as u8, batch, capacity, packed),
                        |&(k, b, w, p)| (k as u8, b, w, p),
                    )
                    .is_ok()
        }
    }

    pub(super) fn terminal_prefill_window(&self) -> usize {
        self.terminal_prefill_window
    }

    pub(super) fn prefill_cursor(request: &LiveRequest) -> usize {
        request.scheduled_consumed.max(request.consumed_tokens) as usize
    }

    pub(super) fn resolve_prefill_kind(
        &self,
        request: &LiveRequest,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
    ) -> GraphKind {
        self.resolve_prefill_kind_from(request, Self::prefill_cursor(request), capacity, work, cut)
    }

    pub(super) fn resolve_prefill_kind_from(
        &self,
        request: &LiveRequest,
        start: usize,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
    ) -> GraphKind {
        if request.prompt_logprobs {
            return GraphKind::ScoredPrefill;
        }
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let end = start.saturating_add(work);
        let window = self.terminal_prefill_window();
        let needs_terminal =
            end >= next_stop || (window > 0 && next_stop.saturating_sub(end) <= window);
        if self.terminal_prefill_catalog.binary_search(&capacity).is_err() {
            return if request.deferred_prefill {
                GraphKind::TerminalPrefill
            } else {
                GraphKind::Prefill
            };
        }
        if needs_terminal {
            GraphKind::TerminalPrefill
        } else {
            GraphKind::Prefill
        }
    }

    pub(super) fn prefill_requires_terminal_completion(
        &self,
        request: &LiveRequest,
        cut: Option<usize>,
    ) -> bool {
        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)
    }

    pub(super) fn prefill_requires_terminal_completion_from(
        &self,
        request: &LiveRequest,
        start: usize,
        cut: Option<usize>,
    ) -> bool {
        if request.prompt_logprobs || self.terminal_prefill_catalog.is_empty() {
            return false;
        }
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let remaining = next_stop.saturating_sub(start);
        if remaining == 0 {
            return false;
        }
        if request.deferred_prefill {
            let Some(&max_terminal) = self.terminal_prefill_catalog.last() else {
                return false;
            };
            return self.prefill_work_from(request, start, max_terminal, cut) >= remaining;
        }
        let Some(&max_capacity) = self.prefill_catalog.last() else {
            return false;
        };
        if self.prefill_work_from(request, start, max_capacity, cut) < remaining {
            return false;
        }
        let Some(&smallest_fit) = self.prefill_catalog.iter().find(|&&cap| cap >= remaining) else {
            return false;
        };
        self.terminal_prefill_catalog
            .binary_search(&smallest_fit)
            .is_ok()
    }

    /// Whether no legal non-terminal `Prefill` capacity can advance `request` from `start`.
    /// Terminal-capable `Prefill` shapes absent from `terminal_prefill_catalog` remain legal
    /// when `!request.deferred_prefill`, alongside terminal-catalog chunks that stop before
    /// the tail-protection window and `next_stop`.
    pub(super) fn prefill_must_complete_terminally_from(
        &self,
        request: &LiveRequest,
        start: usize,
        cut: Option<usize>,
    ) -> bool {
        if !self.prefill_requires_terminal_completion_from(request, start, cut) {
            return false;
        }
        let catalog = if request.deferred_prefill {
            &self.terminal_prefill_catalog
        } else {
            &self.prefill_catalog
        };
        let limit = if request.deferred_prefill {
            0
        } else {
            self.terminal_prefill_window
        };
        for &capacity in catalog {
            let work = self.prefill_work_from(request, start, capacity, cut);
            if work == 0 {
                continue;
            }
            if self.resolve_prefill_kind_from(request, start, capacity, work, cut)
                == GraphKind::Prefill
            {
                return false;
            }
            if capacity >= limit {
                return true;
            }
        }
        true
    }

    pub(super) fn has_active_age_priced_stream(&self) -> bool {
        self.slots.iter().filter_map(|s| s.request.as_ref()).any(|r| {
            if policy::terminal_cleanup(r) {
                self.policy.terminal_age_price > 0.0
            } else {
                self.policy.decode_age_price > 0.0
                    && matches!(r.phase, RequestPhase::Decode | RequestPhase::Resume)
            }
        })
    }

    pub(super) fn prefill_requires_terminal_completion_for_age(
        &self,
        request: &LiveRequest,
        cut: Option<usize>,
        age_price: f64,
    ) -> bool {
        if age_price > 0.0 {
            self.prefill_must_complete_terminally_from(
                request,
                Self::prefill_cursor(request),
                cut,
            )
        } else {
            self.prefill_requires_terminal_completion(request, cut)
        }
    }

    pub fn snapshot_slot(&self, snapshot: SnapshotId) -> StateSlotId {
        StateSlotId((1 + self.limits.max_active * self.execution_rows()) as u32 + snapshot.0)
    }

    /// Each shape supplies (physical rows, decode width, prompt capacity).
    pub fn mixed_graphs(&mut self, shapes: &[(usize, usize, usize)]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("mixed graphs must be selected before admission".into());
        }
        let mut catalog = shapes.to_vec();
        catalog.sort_unstable();
        if catalog.windows(2).any(|s| s[0] == s[1])
            || catalog.iter().any(|&(batch, width, prefill)| {
                !(2..=self.limits.request_slots).contains(&batch)
                    || prefill == 0
                    || !prefill.is_multiple_of(64)
                    || prefill > self.limits.prefill_chunk_size
                    || prefill.saturating_add(batch.saturating_sub(1).saturating_mul(width))
                        > i32::MAX as usize
                    || if self.speculative_widths.is_empty() {
                        width != 1
                    } else {
                        !self.speculative_widths.contains(&width)
                            || self.speculative_fixed_width.is_some_and(|w| w != width && width != 1)
                    }
            })
        {
            return Err("mixed graph shape is duplicated or outside runtime limits".into());
        }
        if let Some(fixed) = self.speculative_fixed_width {
            catalog.retain(|&(batch, width, _)| width == fixed
                || !shapes.iter().any(|&(b, w, _)| b == batch && w == fixed));
        }
        self.mixed_prefill_catalog =
            catalog.iter().map(|&(batch, width, prefill)| (prefill, batch, width)).collect();
        self.mixed_prefill_catalog.sort_unstable();
        self.mixed_catalog = catalog;
        Ok(())
    }

    pub fn enable_speculation(&mut self, widths: &[usize]) -> Result<()> {
        speculation::validate_widths(widths)?;
        if widths.iter().any(|&width| width > self.capabilities.completion_token_capacity) {
            return Err("speculative widths exceed completion capacity".into());
        }
        if self.slots.iter().any(Slot::has_live_request)
            || self.submitted != Fence(0)
            || !self.mixed_catalog.is_empty()
        {
            return Err("speculation must be configured before mixed graphs and admission".into());
        }
        validate_state_slot_extent(&self.limits, self.capabilities.state_rows_per_request
            .unwrap_or_else(|| widths.last().copied().unwrap_or(1)))?;
        self.speculative_widths = widths.to_vec();
        self.refresh_speculative_catalog();
        Ok(())
    }
    pub fn fixed_speculative_width(&mut self, width: Option<usize>) -> Result<()> {
        if self.submitted != Fence(0)
            || !self.mixed_catalog.is_empty()
            || self.slots.iter().any(Slot::has_live_request)
            || width.is_some_and(|w| !self.speculative_widths.contains(&w))
        {
            return Err(
                "fixed speculative width must be prepared and configured before admission".into(),
            );
        }
        self.speculative_fixed_width = width;
        self.refresh_speculative_catalog();
        Ok(())
    }
    pub(super) fn speculative_widths_for(&self, batch: usize) -> &[usize] {
        self.speculative_catalog
            .binary_search_by_key(&batch, |&(b, _)| b)
            .map_or(&[], |index| self.speculative_catalog[index].1.as_slice())
    }
    fn refresh_speculative_catalog(&mut self) {
        self.speculative_catalog = speculation::graph_catalog(
            self.costs.batches(GraphKind::Speculative),
            &self.speculative_widths,
            self.speculative_fixed_width,
            self.limits.request_slots,
        );
    }
    /// Restricts scheduling to graph shapes present in the loaded execution manifest.
    pub fn speculative_graphs(&mut self, shapes: &[(usize, usize)]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("speculative graphs must be selected before admission".into());
        }
        let mut catalog: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &(batch, width) in shapes {
            if !(1..=self.limits.request_slots).contains(&batch)
                || !self.speculative_widths.contains(&width)
                || self
                    .speculative_fixed_width
                    .is_some_and(|fixed| fixed != width && width != 1)
            {
                return Err("loaded speculative shape is outside runtime limits".into());
            }
            let widths = catalog.entry(batch).or_default();
            if widths.contains(&width) {
                return Err("duplicate speculative graph shape".into());
            }
            widths.push(width);
        }
        for widths in catalog.values_mut() {
            widths.sort_unstable();
            if let Some(fixed) = self.speculative_fixed_width.filter(|fixed| widths.contains(fixed)) {
                widths.retain(|w| *w == fixed);
            }
        }
        if !self.speculative_widths.is_empty() && catalog.is_empty() {
            return Err("missing speculative graph for a runtime batch capacity".into());
        }
        self.speculative_catalog = catalog.into_iter().collect();
        Ok(())
    }

    pub fn graph_durations(&mut self, graphs: &[crate::execution::GraphDescriptor]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("graph durations must be configured before admission".into());
        }
        self.costs = cost::ActionCosts::prepared(graphs, self.capabilities.completion_token_capacity)?;
        self.costs
            .advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        // Each graph contributes at most one candidate per request slot.
        self.candidates = std::cell::RefCell::new(Vec::with_capacity(self.costs.len() * REQUEST_LANES));
        if !self.speculative_widths.is_empty() && self.speculative_catalog.is_empty() {
            self.refresh_speculative_catalog();
        }
        Ok(())
    }

    #[cfg(all(feature = "server", feature = "runtime-core", target_os = "linux"))]
    pub(crate) fn graph_cost_revision(&self) -> u64 {
        self.costs.cost_revision()
    }

    #[cfg(all(feature = "server", feature = "runtime-core", target_os = "linux"))]
    pub(crate) fn retained_graph_costs(&self) -> Vec<RetainedGraphCost> {
        self.costs.retained_durations()
    }

    #[cfg(all(feature = "server", feature = "runtime-core", target_os = "linux"))]
    pub(crate) fn restore_graph_costs(&mut self, records: &[RetainedGraphCost]) -> Result<usize> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("scheduler costs must be restored before admission".into());
        }
        self.costs.restore_durations(records)
    }

    pub fn estimated_duration_ns(&self, step: &ScheduledStep) -> Option<u64> {
        self.costs.get(step)
    }

    pub fn observe_execution(
        &mut self,
        step: &ScheduledStep,
        timing: crate::execution::ExecutionTiming,
    ) {
        self.costs.observe(step, timing);
    }

    pub fn submitted_timing(&self, fence: Fence) -> Result<SubmittedTiming> {
        self.submissions
            .get(&fence)
            .and_then(|submission| submission.as_text())
            .map(|submission| submission.timing)
            .ok_or_else(|| "unknown scheduled submission".into())
    }

    pub fn acceptance_credit_ns(&self) -> f64 {
        self.refresh.acceptance_credit_ns
    }

    pub fn refresh_credit_ns(&self) -> f64 {
        self.refresh.credit_ns
    }

    /// Verifies that no scheduled execution remains in flight when entering idle.
    pub fn assert_idle(&self) -> Result<()> {
        if !self.submissions.is_empty() {
            return Err("idle requires no submitted execution".into());
        }
        Ok(())
    }

    /// Evict every unpinned ready GPU prefix-cache checkpoint, reclaim storage whose last-use
    /// fence has already completed, and queue eviction notices for any attached host store.
    pub fn reset_prefix_cache(&mut self) -> Result<crate::execution::CacheResetReport> {
        let report = self.cache.evict_all_unpinned();
        self.record_evictions(&report);
        self.stats.snapshot_evictions += report.retired.len() as u64;
        let update = self.cache.advance_completed(self.completed)?;
        self.apply_completion(update);
        let stats = self.cache.stats();
        Ok(crate::execution::CacheResetReport {
            evicted_checkpoints: report.retired.len(),
            evicted_pages: report.pages_scheduled,
            evicted_snapshots: report.snapshots_scheduled,
            remaining_checkpoints: stats.published_checkpoints + stats.pending_checkpoints,
        })
    }

    /// True when the GPU prefix cache owns zero active or retiring pages and snapshots.
    pub fn prefix_cache_empty(&self) -> bool {
        self.cache.is_empty()
    }

    fn state_can_follow_inflight(&self, plan: &ScheduledPlan) -> bool {
        if self.submissions.is_empty() {
            return true;
        }
        let slots = plan.lanes.iter().fold(0u64, |mask, lane| {
            mask | (1u64 << lane.request.slot)
        });
        self.submissions.values().all(|sub| {
            !sub.blocks_following
                && sub.as_text().is_some_and(|step| {
                    matches!(
                        step.kind,
                        GraphKind::Decode | GraphKind::Speculative | GraphKind::Prefill
                    ) && step.lanes.iter().all(|lane| slots & (1u64 << lane.request.slot) == 0)
                })
        })
    }

    fn prefill_step_requires_feedback(&self, plan: &ScheduledPlan) -> bool {
        // A queued decode projects delivery at its expected finish. Wait for actual
        // service before committing a prefill, then reprice every stream after the chunk.
        if self.has_active_age_priced_stream() {
            return true;
        }
        if plan
            .checkpoint_plans
            .iter()
            .any(checkpoints::CapturePlan::requires_feedback)
        {
            return true;
        }
        plan.lanes.iter().any(|lane| {
            let Ok(request) = self.request(lane.request) else {
                return true;
            };
            let end = lane.start_position.saturating_add(lane.tokens as u64);
            request.prompt_logprobs
                || request.checkpoint_capture.is_some()
                || end >= request.prompt_tokens as u64
                || end >= request.prefill_limit() as u64
        })
    }

    fn has_completion_inputs(&self, geometry: GraphGeometry) -> bool {
        self.capabilities
            .completion_inputs
            .iter()
            .any(|(key, inputs)| *key == geometry && !inputs.is_empty())
    }

    pub fn plan_requires_feedback(&self, plan: &ScheduledPlan) -> bool {
        let geometry = plan.geometry();
        let kind_requires_feedback = match plan.kind {
            GraphKind::Prefill => self.prefill_step_requires_feedback(plan),
            kind => !kind.pipelines(),
        };
        let key = cost::Key::from_step(plan);
        // Already-measured ordinary pipelining steps (`Decode`, `Speculative`, non-feedback
        // `Prefill`) refresh expired TTL estimates asynchronously from CUDA event timing
        // (`timing.gpu_ns`, which isolates GPU replay duration even when `timing.queued` is
        // true) without stalling 2-frame pipelining. Warm already-measured `Speculative`
        // `RefreshStart` and `AcceptanceStart` probes likewise stay 2-frame pipelined while
        // `refresh.active` gates duplicate probes; cold unmeasured `Discovery` probes drain
        // the pipeline (`requires_feedback = true`) so an unmeasured shape executes alone
        // without overlapping a live in-flight collective graph on `resources.model`.
        let step_duration = self.costs.duration_for_step(plan, key);
        let pipeline_spec_probe = plan.kind == GraphKind::Speculative
            && !matches!(plan.origin, PlanOrigin::Discovery)
            && step_duration.is_some_and(|ns| ns > 0);
        let cost_requires_feedback = if pipeline_spec_probe {
            false
        } else {
            match plan.origin {
                PlanOrigin::Ordinary if !kind_requires_feedback => {
                    step_duration.is_none_or(|ns| ns == 0)
                }
                _ => !self.costs.is_fresh_for_step(plan, key),
            }
        };
        let probe_requires_feedback = plan.origin.is_probe() && !pipeline_spec_probe;
        plan.requires_feedback
            || kind_requires_feedback
            || self.has_completion_inputs(geometry)
            || plan.lanes.iter().any(|lane| {
                self.request(lane.request)
                    .is_ok_and(|request| self.requires_sync_grammar(request, geometry))
            })
            || cost_requires_feedback
            || probe_requires_feedback
    }

    pub(super) fn requires_sync_grammar(&self, request: &LiveRequest, geometry: GraphGeometry) -> bool {
        request.grammar_constrained
            && !(request.async_grammar
                && self.capabilities.async_grammar_graphs.contains(&geometry))
    }

    pub(super) fn has_async_grammar_graph(
        &self,
        request: &LiveRequest,
        kind: GraphKind,
        min_width: usize,
    ) -> bool {
        request.grammar_constrained
            && request.async_grammar
            && self
                .capabilities
                .async_grammar_graphs
                .iter()
                .any(|&(gkind, _, _, w, ..)| {
                    w >= min_width
                        && match kind {
                            GraphKind::Speculative => {
                                matches!(gkind, GraphKind::Speculative | GraphKind::Mixed)
                            }
                            GraphKind::Prefill => {
                                matches!(gkind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                            }
                            other => gkind == other,
                        }
                })
    }

    pub(super) fn mixed_allows_request(
        &self,
        request: &LiveRequest,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> bool {
        !request.async_grammar
            || (request.grammar_constrained
                && self
                    .capabilities
                    .async_grammar_graphs
                    .iter()
                    .any(|&(kind, b, _, w, _, p)| {
                        kind == GraphKind::Mixed && b == batch && w == width && p == prefill
                    }))
    }

    /// Whether the execution queue must drain before submitting `plan`.
    ///
    /// While an age-priced stream is active, every prefill chunk drains the queue and
    /// blocks following work so the scheduler reprices streams using observed service.
    /// Otherwise a `Prefill` or `TerminalPrefill` requiring feedback may follow a
    /// non-blocking `Prefill` unless a lane needs prompt logprobs or has an armed capture.
    /// `Init`, `Restore`, `Resume`, and `Snapshot` with fresh costs may follow one
    /// non-blocking `Decode`, `Speculative`, or `Prefill` on disjoint request slots.
    /// Both exceptions block following work until completion and exclude probes,
    /// completion inputs, and synchronous grammar constraints on the incoming lanes.
    pub fn plan_requires_empty_queue(&self, plan: &ScheduledPlan) -> bool {
        if !self.plan_requires_feedback(plan) {
            return false;
        }
        let can_chain = match plan.kind {
            GraphKind::TerminalPrefill | GraphKind::Prefill => {
                !self.has_active_age_priced_stream()
                    && self.submissions.values().all(|sub| {
                        sub.as_text()
                            .is_some_and(|step| step.kind == GraphKind::Prefill && !sub.blocks_following)
                    })
            }
            kind if kind.chains_on_disjoint_slots() => self.state_can_follow_inflight(plan),
            _ => false,
        };
        let geometry = plan.geometry();
        let key = cost::Key::from_step(plan);
        !can_chain
            || self.has_completion_inputs(geometry)
            || plan.lanes.iter().any(|lane| {
                self.request(lane.request).map_or(true, |request| {
                    self.requires_sync_grammar(request, geometry)
                        || (plan.kind.is_prefill()
                            && (request.prompt_logprobs || request.checkpoint_capture.is_some()))
                })
            })
            // Lazy prefill prewarming keeps stale prefill costs from forcing a drain.
            || (!plan.kind.is_prefill() && !self.costs.is_fresh_for_step(plan, key))
            || plan.origin.is_probe()
    }

    fn selected_cost(&self, key: cost::Key) -> SelectedCost {
        self.selected_cost_for_spec_bin(key, 0)
    }

    fn selected_cost_for_spec_bin(&self, key: cost::Key, spec_bin: usize) -> SelectedCost {
        let (retained_ns, observed_at_ns, fresh) = self
            .costs
            .observation_for_spec_bin(key, spec_bin)
            .unwrap_or((0, None, false));
        SelectedCost { retained_ns, observed_at_ns, selected_at_ns: self.now_ns,
            freshness: if retained_ns == 0 { CostFreshness::Unknown }
                else if fresh { CostFreshness::Fresh } else { CostFreshness::Stale } }
    }

    fn refresh_ready(&self) -> bool {
        self.refresh.ready()
    }

    pub fn submitted_step(&self, fence: Fence) -> Result<&ScheduledStep> {
        self.submissions
            .get(&fence)
            .and_then(|submission| submission.as_text())
            .map(|submission| &submission.step)
            .ok_or_else(|| "unknown scheduled submission".into())
    }
    pub fn cache(&self) -> &PrefixCheckpointCache {
        &self.cache
    }
    fn bump_prefix_topology(&mut self) {
        self.prefix_topology_epoch = self.prefix_topology_epoch.wrapping_add(1);
    }

    fn compute_active_shared_pages(&self) -> usize {
        let mut first_prefix: Option<(CheckpointId, Option<usize>)> = None;
        let mut multi_prefix = false;
        for slot in &self.slots {
            let Some(request) = slot.request.as_ref() else {
                continue;
            };
            let Some(prefix) = request.prefix else {
                continue;
            };
            match first_prefix {
                None => first_prefix = Some((prefix, Some(request.shared_pages.len()))),
                Some((first_id, _)) if first_id != prefix => multi_prefix = true,
                Some(_) => {}
            }
        }
        for ticket in self.tickets.values() {
            if ticket.waiters.is_empty() {
                continue;
            }
            if let Some(parent) = ticket.parent {
                match first_prefix {
                    None => first_prefix = Some((parent, None)),
                    Some((first_id, _)) if first_id != parent => multi_prefix = true,
                    Some(_) => {}
                }
            }
        }
        match first_prefix {
            None => 0,
            Some((_, Some(shared_len))) if !multi_prefix => shared_len,
            Some(_) => {
                let mut visited = self.visited_checkpoints_scratch.borrow_mut();
                visited.clear();
                let mut total = 0usize;
                let mut add_chain = |mut cur: CheckpointId| {
                    while visited.insert(cur) {
                        let Ok(node) = self.cache.checkpoint(cur) else {
                            debug_assert!(false, "active prefix checkpoint {cur:?} missing from cache");
                            break;
                        };
                        total += node.tail_pages().len();
                        match node.parent() {
                            Some(parent) => cur = parent,
                            None => break,
                        }
                    }
                };
                for slot in &self.slots {
                    if let Some(prefix) = slot.request.as_ref().and_then(|req| req.prefix) {
                        add_chain(prefix);
                    }
                }
                for ticket in self.tickets.values() {
                    if !ticket.waiters.is_empty()
                        && let Some(parent) = ticket.parent
                    {
                        add_chain(parent);
                    }
                }
                total
            }
        }
    }

    fn active_request_kv_pages(&self) -> (usize, usize) {
        let mut held_exclusive = 0usize;
        let mut reserved_pages = 0usize;
        for slot in &self.slots {
            if let Some(request) = slot.request.as_ref() {
                held_exclusive += request.private_pages.len();
                reserved_pages += request.reserved_pages.len();
            }
        }
        for ticket in self.tickets.values() {
            if !ticket.waiters.is_empty() {
                held_exclusive += ticket.pages.len();
            }
        }
        let (cached_epoch, cached_shared) = self.cached_shared_pages.get();
        let shared_distinct = if cached_epoch == self.prefix_topology_epoch {
            cached_shared
        } else {
            let computed = self.compute_active_shared_pages();
            self.cached_shared_pages
                .set((self.prefix_topology_epoch, computed));
            computed
        };
        let request_kv_pages = held_exclusive + shared_distinct;
        #[cfg(debug_assertions)]
        {
            let mut exact_shared = std::collections::HashSet::new();
            let mut exact_held = std::collections::HashSet::new();
            let mut exact_reserved = std::collections::HashSet::new();
            for slot in &self.slots {
                if let Some(request) = slot.request.as_ref() {
                    exact_shared.extend(request.shared_pages.iter().copied());
                    exact_held.extend(request.shared_pages.iter().copied());
                    exact_held.extend(request.private_pages.iter().copied());
                    exact_reserved.extend(request.reserved_pages.iter().copied());
                }
            }
            for ticket in self.tickets.values() {
                if !ticket.waiters.is_empty() {
                    exact_held.extend(ticket.pages.iter().copied());
                    if let Some(parent) = ticket.parent {
                        for page in self.cache.page_chain(parent).unwrap() {
                            exact_shared.insert(page);
                            exact_held.insert(page);
                        }
                    }
                }
            }
            debug_assert_eq!(shared_distinct, exact_shared.len());
            debug_assert_eq!(request_kv_pages, exact_held.len());
            debug_assert_eq!(reserved_pages, exact_reserved.len());
            debug_assert!(exact_held.is_disjoint(&exact_reserved));
            debug_assert!(request_kv_pages + reserved_pages <= self.limits.pages as usize);
        }
        (request_kv_pages, reserved_pages)
    }

    pub fn stats(&self) -> SchedulerStats {
        let cache = self.cache.stats();
        let free_device_pages = self.free_device_page_count();
        debug_assert!(free_device_pages <= self.free_pages.len());
        let (request_kv_pages, reserved_kv_pages) = self.active_request_kv_pages();
        SchedulerStats {
            active_requests: self
                .slots
                .iter()
                .filter(|slot| slot.has_live_request())
                .count(),
            free_slots: self.free_slot_count(),
            retiring_slots: self.slots.iter().filter(|slot| slot.has_retiring()).count(),
            free_pages: self.free_pages.len(),
            free_device_pages,
            free_host_pages: self.free_pages.len().saturating_sub(free_device_pages),
            free_snapshots: self.free_snapshots.len(),
            checkpoint_anchor_guards: self.slots.iter().filter_map(|slot| slot.request.as_ref()).filter(|request| request.anchor_guard.is_some()).count(),
            snapshot_capacity: self.limits.snapshots as usize,
            cached_checkpoints: cache.published_checkpoints,
            cached_pages: cache.cached_pages,
            cached_pages_pinned: cache.pinned_cached_pages,
            request_kv_pages,
            reserved_kv_pages,
            inbound_waiting: if self.tickets.is_empty() {
                0
            } else {
                self.slots
                    .iter()
                    .filter(|slot| {
                        slot.request
                            .as_ref()
                            .is_some_and(|request| request.phase == RequestPhase::Inbound)
                    })
                    .count()
            },
            ..self.stats
        }
    }
    pub fn completed(&self) -> Fence {
        self.completed
    }
    pub fn submitted(&self) -> Fence {
        self.submitted
    }
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }
    /// Number of currently admitted requests occupying scheduler slots.
    pub fn active_request_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.has_live_request())
            .count()
    }
    /// Sets the device VRAM page boundary (`0..device_pages` in device VRAM;
    /// `device_pages..pages` in host-backed CUDA VMM). Active requests allocate lowest page IDs
    /// first via `BTreeSet::pop_first`, so device VRAM pages are consumed first and host VMM
    /// pages absorb overflow and parked snapshot aliases.
    pub fn set_device_pages(&mut self, device_pages: u32) {
        self.device_pages = device_pages.min(self.limits.pages);
        self.free_device_pages = if self.device_pages >= self.limits.pages {
            self.free_pages.len()
        } else {
            self.free_pages.range(..PageId(self.device_pages)).count()
        };
    }
    pub fn device_page_capacity(&self) -> u32 {
        self.device_pages
    }
    pub fn free_device_page_count(&self) -> usize {
        if self.device_pages >= self.limits.pages {
            self.free_pages.len()
        } else {
            self.free_device_pages
        }
    }
    pub(super) fn insert_free_page(&mut self, page: PageId) -> bool {
        let inserted = self.free_pages.insert(page);
        if inserted && page.0 < self.device_pages {
            self.free_device_pages += 1;
        }
        inserted
    }
    pub(super) fn extend_free_pages(&mut self, pages: impl IntoIterator<Item = PageId>) {
        for page in pages {
            self.insert_free_page(page);
        }
    }
    pub(super) fn remove_free_page(&mut self, page: PageId) -> bool {
        let removed = self.free_pages.remove(&page);
        if removed && page.0 < self.device_pages {
            self.free_device_pages -= 1;
        }
        removed
    }
    /// Enables or disables single-writer shared host-VMM mode, restricting all writable page
    /// allocations to `0..device_pages` so peer ranks never execute GPU writes into `PROT_READ`
    /// shared physical host-VMM mappings.
    pub fn set_shared_host_kv(&mut self, enabled: bool) {
        self.shared_host_kv = enabled;
    }

    pub fn has_shared_host_kv(&self) -> bool {
        self.shared_host_kv && self.device_pages < self.limits.pages
    }

    /// Upper bound (exclusive) on page IDs eligible for writable request/inbound allocation.
    pub(super) fn writable_page_limit(&self) -> usize {
        if self.has_shared_host_kv() {
            self.device_pages as usize
        } else {
            self.limits.pages as usize
        }
    }

    /// Free pages eligible for writable allocation (`0..device_pages` under shared host-VMM).
    pub fn free_writable_page_count(&self) -> usize {
        if self.has_shared_host_kv() {
            self.free_device_page_count()
        } else {
            self.free_pages.len()
        }
    }

    pub(super) fn pop_free_page(&mut self) -> Option<PageId> {
        let page = self.free_pages.pop_first()?;
        if page.0 < self.device_pages {
            self.free_device_pages -= 1;
        }
        Some(page)
    }

    /// Pops the lowest-ID free page eligible for GPU writes. Under shared host-VMM, strictly
    /// refuses to hand out host-tier pages (`page_id >= device_pages`) which are mapped
    /// read-only on peer ranks.
    pub(super) fn pop_free_writable_page(&mut self) -> Option<PageId> {
        if self.has_shared_host_kv() {
            let page = *self.free_pages.first()?;
            if page.0 >= self.device_pages {
                return None;
            }
            self.remove_free_page(page);
            Some(page)
        } else {
            self.pop_free_page()
        }
    }

    /// Returns true when `ancestor` is `leaf` itself or any parent in `leaf`'s prefix chain.
    pub fn checkpoint_has_ancestor(&self, leaf: CheckpointId, ancestor: CheckpointId) -> bool {
        let mut cur = Some(leaf);
        while let Some(id) = cur {
            if id == ancestor {
                return true;
            }
            cur = self.cache.checkpoint(id).ok().and_then(|cp| cp.parent());
        }
        false
    }
    fn release_unaliased_destinations(&mut self, pairs: &[(PageId, PageId)]) {
        for &(_, dst) in pairs {
            if self.page_snapshot_refs[dst.0 as usize] == 0 {
                self.insert_free_page(dst);
            }
        }
    }
    /// Read-only feasibility check matching `admit_planned_with_checkpoint_accounting` so
    /// inter-tier KV migration never mutates device VRAM for an admission that will fail
    /// validation or capacity checks.
    pub fn can_admit_planned(
        &self,
        spec: &RequestSpec,
        plan: &AdmissionPlan,
        inbound: Option<&InboundRequest>,
    ) -> bool {
        let page_tokens = self.capabilities.page_tokens as u64;
        if let Some(inbound) = inbound {
            let consumed = inbound.consumed_tokens;
            if inbound.key.consumed_tokens != consumed
                || consumed <= plan.lookup.consumed_tokens
                || plan.history.key_at(consumed) != Some(inbound.key)
                || inbound.pages as u64
                    != consumed / page_tokens - plan.lookup.consumed_tokens / page_tokens
            {
                return false;
            }
        }
        if self.free_slot().is_err() {
            return false;
        }
        let consumed = inbound.map_or(plan.lookup.consumed_tokens, |i| i.consumed_tokens);
        let creating = inbound.is_some_and(|i| !self.tickets.contains_key(&i.key));
        let reserved_count = self.admission_pages(
            spec.prompt.len(),
            spec.max_new_tokens,
            spec.growable_output,
            consumed,
        );
        if reserved_count + (consumed / page_tokens) as usize > self.limits.pages as usize {
            return false;
        }
        if spec.growable_output && self.has_starved_request() {
            return false;
        }
        let (ticket_pages, ticket_snapshots) = match inbound {
            Some(inbound) if creating => (inbound.pages, 1),
            _ => (0, 0),
        };
        let needed_pages = reserved_count + ticket_pages;
        if needed_pages > self.writable_page_limit() {
            return false;
        }
        let snapshot_ok = ticket_snapshots == 0 || self.available_snapshot(needed_pages).is_some();
        if self.free_writable_page_count() >= needed_pages && snapshot_ok {
            return true;
        }
        if self.pending_resources(needed_pages, ticket_snapshots) {
            return false;
        }
        let pinned = if inbound.is_none() || creating {
            plan.lookup.checkpoint
        } else {
            None
        };
        self.reclaim_fits(pinned, needed_pages, ticket_snapshots)
    }
    /// Computes a validated admission plan's device VRAM page demand without re-hashing
    /// `PrefixHistory` or mutating scheduler state.
    ///
    /// Returns `None` on single-tier pools or when the planned admission cannot currently
    /// succeed. Safe while active requests and GPU submissions are in flight because
    /// inter-tier copies run asynchronously on a gated copy stream over pinned, quiescent
    /// source checkpoints and disjoint destination pages.
    pub fn device_admission_demand_for_plan(
        &self,
        spec: &RequestSpec,
        plan: &AdmissionPlan,
        inbound: Option<&InboundRequest>,
    ) -> Option<DeviceAdmissionDemand> {
        if self.device_pages >= self.limits.pages
            || !self.can_admit_planned(spec, plan, inbound)
        {
            return None;
        }
        let consumed = inbound.map_or(plan.lookup.consumed_tokens, |i| i.consumed_tokens);
        let creating = inbound.is_some_and(|i| !self.tickets.contains_key(&i.key));
        let inbound_pages = if creating {
            inbound.map_or(0, |i| i.pages)
        } else {
            0
        };
        let tail_pages = self
            .admission_pages(
                spec.prompt.len(),
                spec.max_new_tokens,
                spec.growable_output,
                consumed,
            )
            .saturating_add(inbound_pages);
        let reserve_pages = if self.has_shared_host_kv() {
            self.admission_pages(spec.prompt.len(), spec.max_new_tokens, false, consumed)
                .saturating_add(inbound_pages)
                .max(tail_pages)
        } else {
            tail_pages
        };
        let promotable_host_pages = if !spec.prompt_logprobs
            && spec.max_new_tokens >= MIN_PROMOTE_DECODE_TOKENS
        {
            plan.lookup
                .checkpoint
                .map(|leaf| self.cache.promotable_host_page_count(leaf, self.device_pages))
                .unwrap_or(0)
        } else {
            0
        };
        Some(DeviceAdmissionDemand {
            hit_checkpoint: plan.lookup.checkpoint,
            tail_pages,
            reserve_pages,
            promotable_host_pages,
        })
    }
    /// Reserves up to `max_pages` unaliased host VMM destination slots and pins the lowest-priority
    /// idle checkpoint holding device VRAM pages so the executor can copy its KV planes out of VRAM.
    pub fn begin_device_demotion(&mut self, max_pages: usize) -> Result<Option<KvPageMigrationPlan>> {
        self.begin_device_demotion_excluding(max_pages, None)
    }
    /// Same as [`Self::begin_device_demotion`], excluding `exclude_leaf` and its ancestors so an
    /// imminent prefix-hit admission does not evict its own hot device VRAM pages.
    pub fn begin_device_demotion_excluding(
        &mut self,
        max_pages: usize,
        exclude_leaf: Option<CheckpointId>,
    ) -> Result<Option<KvPageMigrationPlan>> {
        if max_pages == 0
            || self.device_pages >= self.limits.pages
            || !self.has_unaliased_free_host_page()
        {
            return Ok(None);
        }
        let Some(checkpoint) = self
            .cache
            .demotable_device_checkpoint_excluding(self.device_pages, exclude_leaf)
        else {
            return Ok(None);
        };
        let sources: Vec<PageId> = self
            .cache
            .checkpoint(checkpoint)?
            .tail_pages()
            .iter()
            .copied()
            .filter(|p| p.0 < self.device_pages)
            .take(max_pages)
            .collect();
        if sources.is_empty() {
            return Ok(None);
        }
        let destinations: Vec<PageId> = self
            .free_pages
            .range(PageId(self.device_pages)..)
            .copied()
            .filter(|p| self.page_snapshot_refs[p.0 as usize] == 0)
            .take(sources.len())
            .collect();
        if destinations.is_empty() {
            return Ok(None);
        }
        let required_fence = self.cache.checkpoint(checkpoint)?.last_write_fence();
        self.cache.pin(checkpoint)?;
        let count = destinations.len();
        for &dst in &destinations {
            self.remove_free_page(dst);
        }
        let pairs = sources
            .into_iter()
            .take(count)
            .zip(destinations)
            .collect();
        Ok(Some(KvPageMigrationPlan {
            checkpoint,
            pairs,
            required_fence,
        }))
    }
    /// Completes a device-VRAM-to-host-VMM checkpoint page migration after GPU copy completion,
    /// updating the checkpoint's page table and returning its freed device pages to `free_pages`.
    pub fn commit_device_demotion(&mut self, plan: KvPageMigrationPlan) -> Result<usize> {
        let moved = self.commit_kv_migration_plan(plan)?;
        self.stats.device_pages_demoted =
            self.stats.device_pages_demoted.saturating_add(moved as u64);
        Ok(moved)
    }
    /// Reserves up to `max_pages` unaliased device VRAM destination slots and pins every idle
    /// checkpoint in `leaf`'s ancestor chain that holds host VMM pages, coalescing their pages
    /// into one copy batch so the executor can promote a prefix back into VRAM before a
    /// prefix-hit request runs.
    ///
    /// Checkpoints are visited root to leaf, so when the budget is short the shallowest shared
    /// ancestors become device-resident first. Within one checkpoint the most recent host pages
    /// are taken first.
    pub fn begin_device_promotion(
        &mut self,
        leaf: CheckpointId,
        max_pages: usize,
    ) -> Result<Option<KvPageMigrationBatch>> {
        if max_pages == 0 || self.device_pages >= self.limits.pages {
            return Ok(None);
        }
        let candidates = self.cache.promotable_host_checkpoints(leaf, self.device_pages);
        if candidates.is_empty() {
            return Ok(None);
        }
        let destinations: Vec<PageId> = self
            .free_pages
            .range(..PageId(self.device_pages))
            .copied()
            .filter(|p| self.page_snapshot_refs[p.0 as usize] == 0)
            .take(max_pages)
            .collect();
        self.reserve_kv_migration_batch(candidates, destinations, KvMigrationDirection::Promote)
    }
    /// Completes an asynchronous promotion batch after GPU copy completion, committing every
    /// quiescent plan while releasing destination pages cleanly for any plan concurrently
    /// pinned or read while the copy was in flight.
    pub fn commit_device_promotion_lenient(
        &mut self,
        batch: KvPageMigrationBatch,
    ) -> Result<usize> {
        self.commit_kv_migration_batch_lenient(batch, KvMigrationDirection::Promote)
    }
    /// Returns the number of cold device VRAM pages to proactively demote to host VMM in the
    /// background when free device headroom dips below the 10% low watermark.
    /// True when this scheduler manages a two-tier (device VRAM + host VMM) KV pool.
    pub fn has_host_kv_tier(&self) -> bool {
        self.device_pages < self.limits.pages
    }

    pub fn proactive_demotion_pages(&self) -> usize {
        if self.device_pages >= self.limits.pages || self.device_pages == 0 {
            return 0;
        }
        let device_cap = self.device_pages as usize;
        let low_watermark = (device_cap / PROACTIVE_DEMOTION_LOW_WATERMARK_DEN).max(1);
        if self.free_device_pages >= low_watermark {
            return 0;
        }
        let target_free = (device_cap / PROACTIVE_DEMOTION_TARGET_DEN).max(low_watermark);
        target_free
            .saturating_sub(self.free_device_pages)
            .min(PROACTIVE_DEMOTION_MAX_PAGES)
    }
    /// Rolls back a planned inter-tier migration on copy error. Destination pages are returned
    /// to `free_pages` only when the caller confirms the GPU stream drained cleanly.
    pub fn abort_kv_migration(&mut self, plan: KvPageMigrationPlan, drained: bool) -> Result<()> {
        self.cache.unpin(plan.checkpoint)?;
        self.pinned_eviction_pressure = false;
        if drained {
            self.release_unaliased_destinations(&plan.pairs);
        }
        Ok(())
    }
    fn commit_kv_migration_plan(&mut self, plan: KvPageMigrationPlan) -> Result<usize> {
        let moved = plan.pairs.len();
        self.cache.unpin(plan.checkpoint)?;
        self.pinned_eviction_pressure = false;
        if let Err(error) = self.cache.remap_tail_pages(plan.checkpoint, &plan.pairs) {
            self.release_unaliased_destinations(&plan.pairs);
            return Err(error);
        }
        for &(old, _) in &plan.pairs {
            debug_assert_eq!(self.page_snapshot_refs[old.0 as usize], 0);
            self.insert_free_page(old);
        }
        Ok(moved)
    }
    /// Whether some free host-VMM page that no snapshot aliases can receive a demoted page.
    fn has_unaliased_free_host_page(&self) -> bool {
        self.free_pages
            .range(PageId(self.device_pages)..)
            .any(|p| self.page_snapshot_refs[p.0 as usize] == 0)
    }
    /// Coalesces up to `max_pages` device-VRAM pages across one or more cold idle checkpoints
    /// (excluding `exclude_leaf` and its ancestors) into a single GPU copy batch. Without an
    /// unaliased free host page it returns before ranking the prefix tree.
    pub fn begin_device_demotion_batch_excluding(
        &mut self,
        max_pages: usize,
        exclude_leaf: Option<CheckpointId>,
    ) -> Result<Option<KvPageMigrationBatch>> {
        if max_pages == 0
            || self.device_pages >= self.limits.pages
            || !self.has_unaliased_free_host_page()
        {
            return Ok(None);
        }
        let candidates = self
            .cache
            .demotable_device_checkpoints_excluding(self.device_pages, exclude_leaf);
        if candidates.is_empty() {
            return Ok(None);
        }
        let destinations: Vec<PageId> = self
            .free_pages
            .range(PageId(self.device_pages)..)
            .copied()
            .filter(|p| self.page_snapshot_refs[p.0 as usize] == 0)
            .take(max_pages)
            .collect();
        self.reserve_kv_migration_batch(candidates, destinations, KvMigrationDirection::Demote)
    }
    /// Pins each checkpoint in `candidates` (in order) that holds source-tier pages and pairs
    /// its source pages with `destinations` until they run out, removing every assigned
    /// destination from `free_pages`. On a pin failure every prior reservation is rolled back.
    fn reserve_kv_migration_batch(
        &mut self,
        candidates: Vec<CheckpointId>,
        destinations: Vec<PageId>,
        direction: KvMigrationDirection,
    ) -> Result<Option<KvPageMigrationBatch>> {
        if destinations.is_empty() {
            return Ok(None);
        }
        let device_pages = self.device_pages;
        let mut dst_iter = destinations.into_iter();
        let mut remaining = dst_iter.len();
        let mut plans: Vec<KvPageMigrationPlan> = Vec::new();
        let mut all_pairs = Vec::new();
        for checkpoint in candidates {
            if remaining == 0 {
                break;
            }
            let tail = self.cache.checkpoint(checkpoint)?.tail_pages();
            let sources: Vec<PageId> = match direction {
                KvMigrationDirection::Demote => tail
                    .iter()
                    .copied()
                    .filter(|p| p.0 < device_pages)
                    .take(remaining)
                    .collect(),
                KvMigrationDirection::Promote => tail
                    .iter()
                    .rev()
                    .copied()
                    .filter(|p| p.0 >= device_pages)
                    .take(remaining)
                    .collect(),
            };
            if sources.is_empty() {
                continue;
            }
            if let Err(error) = self.cache.pin(checkpoint) {
                for prior in &plans {
                    let _ = self.cache.unpin(prior.checkpoint);
                    self.release_unaliased_destinations(&prior.pairs);
                }
                return Err(error);
            }
            let required_fence = self.cache.checkpoint(checkpoint)?.last_write_fence();
            let mut pairs = Vec::with_capacity(sources.len());
            for src in sources {
                let dst = dst_iter.next().expect("remaining bounded by dst_iter length");
                self.remove_free_page(dst);
                pairs.push((src, dst));
                all_pairs.push((src, dst));
                remaining -= 1;
            }
            plans.push(KvPageMigrationPlan {
                checkpoint,
                pairs,
                required_fence,
            });
        }
        if plans.is_empty() {
            return Ok(None);
        }
        let required_fence = plans
            .iter()
            .map(|p| p.required_fence)
            .max()
            .unwrap_or(Fence(0));
        Ok(Some(KvPageMigrationBatch {
            plans,
            pairs: all_pairs,
            required_fence,
        }))
    }
    /// Completes an asynchronous demotion batch after GPU copy completion, committing every
    /// quiescent plan while releasing destination pages cleanly for any plan concurrently
    /// pinned or read while the background copy was in flight.
    pub fn commit_device_demotion_batch_lenient(
        &mut self,
        batch: KvPageMigrationBatch,
    ) -> Result<usize> {
        self.commit_kv_migration_batch_lenient(batch, KvMigrationDirection::Demote)
    }
    /// Unpins every checkpoint in `batch` before remapping, so ancestor-descendant pairs
    /// migrated together both return to zero pins before `remap_tail_pages`, then remaps each
    /// quiescent plan and releases the destinations of plans that a reader pinned or used
    /// while the copy was in flight. Moved pages are counted under `direction`.
    ///
    /// Like [`Self::unpin_checkpoint`], releasing the migration pins clears the pinned
    /// eviction-pressure latch, so a shortfall recorded while this migration held its pins
    /// does not mark a later migration's pins as urgent.
    fn commit_kv_migration_batch_lenient(
        &mut self,
        batch: KvPageMigrationBatch,
        direction: KvMigrationDirection,
    ) -> Result<usize> {
        for (index, plan) in batch.plans.iter().enumerate() {
            if let Err(error) = self.cache.unpin(plan.checkpoint) {
                for rest in &batch.plans[index + 1..] {
                    let _ = self.cache.unpin(rest.checkpoint);
                }
                for p in &batch.plans {
                    self.release_unaliased_destinations(&p.pairs);
                }
                return Err(error);
            }
        }
        self.pinned_eviction_pressure = false;
        let mut total_moved = 0usize;
        for (index, plan) in batch.plans.iter().enumerate() {
            let cp = self.cache.checkpoint(plan.checkpoint)?;
            if !cp.ready() || cp.pin_count() > 0 || cp.last_use_fence() > self.cache.completed() {
                self.release_unaliased_destinations(&plan.pairs);
                continue;
            }
            if let Err(error) = self.cache.remap_tail_pages(plan.checkpoint, &plan.pairs) {
                for unremapped in &batch.plans[index..] {
                    self.release_unaliased_destinations(&unremapped.pairs);
                }
                self.count_migrated_pages(direction, total_moved);
                return Err(error);
            }
            for &(old, _) in &plan.pairs {
                debug_assert_eq!(self.page_snapshot_refs[old.0 as usize], 0);
                self.insert_free_page(old);
            }
            total_moved += plan.pairs.len();
        }
        self.count_migrated_pages(direction, total_moved);
        Ok(total_moved)
    }
    fn count_migrated_pages(&mut self, direction: KvMigrationDirection, moved: usize) {
        let counter = match direction {
            KvMigrationDirection::Demote => &mut self.stats.device_pages_demoted,
            KvMigrationDirection::Promote => &mut self.stats.device_pages_promoted,
        };
        *counter = counter.saturating_add(moved as u64);
    }
    /// Rolls back a coalesced demotion or promotion batch on copy error.
    pub fn abort_kv_migration_batch(
        &mut self,
        batch: KvPageMigrationBatch,
        drained: bool,
    ) -> Result<()> {
        let mut first_err = None;
        for plan in batch.plans {
            if let Err(error) = self.abort_kv_migration(plan, drained) {
                first_err.get_or_insert(error);
            }
        }
        match first_err {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
    pub fn free_snapshot_count(&self) -> usize {
        self.free_snapshots.len()
    }

    pub fn snapshot_capacity(&self) -> usize {
        self.limits.snapshots as usize
    }

    /// Require a GPU checkpoint capture at the request's prompt end even when
    /// `checkpoint_extra_work_fraction` is zero, snapshot copy duration is not
    /// yet measured, or an interior message anchor is preserved.
    pub fn require_prompt_endpoint_checkpoint(&mut self, handle: RequestHandle) -> Result<()> {
        self.request_mut(handle)?.capture_prompt_endpoint = true;
        Ok(())
    }

    /// Marks an observed ephemeral-tail anchor as deferrable on cached continuations when
    /// splitting costs strictly more than the newly added prefix's marginal prefill duration.
    pub fn set_defer_uneconomical_anchor(&mut self, handle: RequestHandle) -> Result<()> {
        self.request_mut(handle)?.defer_uneconomical_anchor = true;
        Ok(())
    }

    /// Number of submitted frames awaiting completion across all modalities.
    pub fn outstanding_frames(&self) -> usize {
        self.submissions.len()
    }

    /// Whether `plan` performs terminal retirement (`Snapshot` for a finishing request).
    pub fn is_terminal_snapshot(&self, plan: &ScheduledPlan) -> bool {
        plan.kind == GraphKind::Snapshot
            && plan
                .lanes
                .iter()
                .any(|lane| self.request(lane.request).is_ok_and(policy::terminal_cleanup))
    }

    fn slot_available(&self, idx: usize, slot: &Slot) -> bool {
        idx < self.limits.max_active
            && !slot.is_occupied()
            && slot.generation < i64::MAX as u64
            && self
                .diffusion
                .as_ref()
                .is_none_or(|diff| diff.rgb_buf_owner.is_none_or(|owner| owner.slot != idx))
    }

    /// Slots a new request can take: empty, not retiring, not holding the RGB readback buffer, with a generation left.
    pub fn free_slot_count(&self) -> usize {
        self.slots
            .iter()
            .enumerate()
            .filter(|&(idx, slot)| self.slot_available(idx, slot))
            .count()
    }
    /// Whether requests, transfers, or retirement fences may release admission resources.
    pub(crate) fn resources_in_flight(&self) -> bool {
        self.slots.iter().any(Slot::is_occupied)
            || !self.submissions.is_empty()
            || self
                .diffusion
                .as_ref()
                .is_some_and(|diff| diff.rgb_buf_owner.is_some())
            || !self.cache.pending_retirement().is_empty()
            || !self.retired.is_empty()
            || !self.tickets.is_empty()
            || self.cache.has_pins()
    }
    /// Whether an inbound restore ticket for `key` is already in flight.
    pub(crate) fn has_inbound_ticket(&self, key: &PrefixKey) -> bool {
        self.tickets.contains_key(key)
    }
    pub fn has_available_slot(&self) -> bool {
        self.active_request_count() < self.limits.max_active
            && self
                .slots
                .iter()
                .enumerate()
                .any(|(idx, slot)| self.slot_available(idx, slot))
    }
    pub fn has_available_image_slot(&self) -> bool {
        !self.free_image_slots.is_empty()
    }

    pub fn set_audio_input_slots(&mut self, slots: usize) {
        self.free_audio_slots = (0..slots).collect();
    }

    pub fn has_available_audio_slot(&self) -> bool {
        !self.free_audio_slots.is_empty()
    }

    pub fn free_audio_slot_count(&self) -> usize {
        self.free_audio_slots.len()
    }
    pub fn request(&self, handle: RequestHandle) -> Result<&LiveRequest> {
        self.slots
            .get(handle.slot as usize)
            .and_then(|slot| slot.request.as_ref())
            .filter(|request| request.handle == handle)
            .ok_or_else(|| "stale or retired request handle".into())
    }
    fn request_mut(&mut self, handle: RequestHandle) -> Result<&mut LiveRequest> {
        let request = self
            .slots
            .get_mut(handle.slot as usize)
            .and_then(|slot| slot.request.as_mut())
            .filter(|request| request.handle == handle)
            .ok_or("stale or retired request handle")?;
        request.epoch = request
            .epoch
            .checked_add(1)
            .ok_or("request epoch exhausted")?;
        Ok(request)
    }

    fn ensure_resources(&mut self, pages: usize, snapshots: usize) -> Result<()> {
        // Eviction cannot raise free writable pages above the writable range, so an oversized
        // demand fails before evicting any checkpoint.
        if pages > self.writable_page_limit() {
            return Err(crate::Error::admission(
                crate::AdmissionError::Capacity,
                "request resources exceed the writable KV page range",
            ));
        }
        let mut prefix_state: Option<bool> = None;
        let mut reclaimable_checked = false;
        loop {
            let need_pages = pages.saturating_sub(self.free_writable_page_count());
            let missing_snapshots = snapshots.saturating_sub(self.free_snapshots.len());
            let snapshot_unavailable = snapshots > 0 && self.available_snapshot(pages).is_none();
            let backing_conflict = snapshot_unavailable && !self.free_snapshots.is_empty();
            let need_snapshots = missing_snapshots.max(usize::from(snapshot_unavailable));
            if need_pages == 0 && need_snapshots == 0 {
                return Ok(());
            }
            if self.revoke_unused_anchor_guards() {
                prefix_state = None;
                continue;
            }
            // Defer admission while enough backing is already fenced for reclamation.
            if self.pending_resources(pages, snapshots) {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "request resources are awaiting GPU retirement",
                ));
            }
            // Pinned checkpoints, including a prefix this request already pinned, keep their
            // writable pages and snapshot ids. A demand that every reclaimable writable page
            // and snapshot id cannot meet fails before evicting any checkpoint.
            if !reclaimable_checked {
                reclaimable_checked = true;
                if !self.reclaim_fits(None, pages, snapshots) {
                    if self.cache.has_pins() {
                        self.pinned_eviction_pressure = true;
                    }
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Capacity,
                        "request resources exceed reclaimable writable KV pages and snapshots",
                    ));
                }
            }
            let evicted = self.evict_for_pressure_cached(
                need_pages,
                need_snapshots,
                need_pages > 0 || backing_conflict,
                &mut prefix_state,
            );
            self.stats.snapshot_evictions += evicted.retired.len() as u64;
            let update = self.cache.advance_completed(self.completed)?;
            if !update.published.is_empty() {
                prefix_state = None;
            }
            self.apply_completion(update);
            if evicted.retired.is_empty() {
                if self.cache.has_pins() {
                    self.pinned_eviction_pressure = true;
                }
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "live request resources are exhausted or awaiting GPU retirement",
                ));
            }
        }
    }

    fn draft_pages(&self) -> usize {
        if !self.speculative_widths.is_empty() {
            self.capabilities.draft_pages_per_request
        } else {
            0
        }
    }

    /// Pages beyond its private ones that `request` needs to commit work ending at `through`.
    fn pages_through(&self, request: &LiveRequest, through: u64) -> usize {
        (through.min(request.execution_limit) as usize)
            .div_ceil(self.capabilities.page_tokens)
            .saturating_sub(request.prefix_tokens as usize / self.capabilities.page_tokens)
            .saturating_add(self.draft_pages())
            .saturating_sub(request.private_pages.len())
    }

    /// Tokens a decoding request may consume before its next completion: two rounds
    /// at the widest verification, as two submissions may be in flight.
    fn decode_horizon(&self) -> u64 {
        2 * self.speculative_widths.last().copied().unwrap_or(1) as u64
    }

    /// Whether a request's reservation covers its next decode rounds; reservations of
    /// requests that are not growable always cover their whole output.
    pub(super) fn fits_next_rounds(&self, request: &LiveRequest) -> bool {
        !request.growable_output
            || self.pages_through(request, request.scheduled_consumed + self.decode_horizon())
                <= request.reserved_pages.len()
    }

    fn has_starved_request(&self) -> bool {
        self.slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .any(|request| {
                request.phase == RequestPhase::Decode
                    && !request.preempted
                    && !self.fits_next_rounds(request)
            })
    }

    /// Grows each decoding growable reservation a page beyond its next rounds, evicting
    /// unpinned prefix pages when the free list is short. If a request still cannot run,
    /// the newest growable decoder without work in flight is preempted.
    fn refill_reservations(&mut self) -> Result<()> {
        let ahead = self.decode_horizon() + self.capabilities.page_tokens as u64;
        let mut starved = false;
        for slot in 0..self.slots.len() {
            let want = match self.slots[slot].request.as_ref() {
                Some(request)
                    if request.growable_output
                        && !request.preempted
                        && request.phase == RequestPhase::Decode =>
                {
                    self.pages_through(request, request.scheduled_consumed + ahead)
                        .saturating_sub(request.reserved_pages.len())
                }
                _ => continue,
            };
            if want == 0 {
                continue;
            }
            let mut prefix_state: Option<bool> = None;
            while self.free_writable_page_count() < want {
                if self.revoke_unused_anchor_guards() {
                    prefix_state = None;
                    continue;
                }
                if self.pending_page_count() >= want {
                    break;
                }
                let evicted = self.evict_for_pressure_cached(
                    want - self.free_writable_page_count(),
                    0,
                    true,
                    &mut prefix_state,
                );
                self.stats.snapshot_evictions += evicted.retired.len() as u64;
                let update = self.cache.advance_completed(self.completed)?;
                if !update.published.is_empty() {
                    prefix_state = None;
                }
                self.apply_completion(update);
                if evicted.retired.is_empty() {
                    if self.cache.has_pins() {
                        self.pinned_eviction_pressure = true;
                    }
                    break;
                }
            }
            let take = want.min(self.free_writable_page_count());
            // Reserved pages are taken from the back, so new pages go behind the remaining ones.
            let mut pages: Vec<_> = (0..take)
                .map(|_| self.pop_free_writable_page().unwrap())
                .rev()
                .collect();
            let request = self.slots[slot].request.as_mut().unwrap();
            pages.append(&mut request.reserved_pages);
            request.reserved_pages = pages;
            let request = self.slots[slot].request.as_ref().unwrap();
            if self.fits_next_rounds(request) {
                continue;
            }
            let held = request.shared_pages.len()
                + request.private_pages.len()
                + request.reserved_pages.len();
            let writable_limit = self.writable_page_limit();
            let writable_held = request
                .shared_pages
                .iter()
                .filter(|p| (p.0 as usize) < writable_limit)
                .count()
                + request.private_pages.len()
                + request.reserved_pages.len();
            let missing = self
                .pages_through(request, request.scheduled_consumed + self.decode_horizon())
                - request.reserved_pages.len();
            if held + missing <= self.limits.pages as usize
                && writable_held + missing <= writable_limit
            {
                if self.pending_page_count() < missing {
                    starved = true;
                }
            } else if request.pending == 0 {
                // No other request's pages would let it continue: finish it at this length.
                let handle = request.handle;
                self.finish_early(handle, false)?;
            }
        }
        if starved {
            self.preempt_newest()?;
        }
        Ok(())
    }

    /// Finishes the newest growable decoder without work in flight through its terminal
    /// checkpoint, when backing allows one, so its pages return to the cache or the free
    /// list. The runtime readmits the request's history instead of completing it.
    fn preempt_newest(&mut self) -> Result<()> {
        let victim = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| {
                request.growable_output
                    && !request.preempted
                    && request.phase == RequestPhase::Decode
                    && request.pending == 0
            })
            .max_by_key(|request| request.admission_order)
            .map(|request| request.handle);
        let Some(handle) = victim else {
            return Ok(());
        };
        self.stats.preemptions += 1;
        self.finish_early(handle, true)
    }

    /// Ends a decoding request before its output limit. As a finished request does, it
    /// returns its unused reservation and retains its state in a terminal checkpoint when
    /// KV backing allows; a preempted request is readmitted by the runtime.
    fn finish_early(&mut self, handle: RequestHandle, preempted: bool) -> Result<()> {
        let now_ns = self.now_ns;
        let request = self.request_mut(handle)?;
        request.preempted = preempted;
        request.phase = RequestPhase::Finishing;
        if request.consumed_tokens <= request.prefix_tokens
            || request.error_code.is_some()
            || request.deferred_prefill
        {
            return Ok(());
        }
        let prefix_tokens = request.prefix_tokens;
        let consumed_tokens = request.consumed_tokens;
        let rank = RetentionRank {
            use_epoch: request.checkpoints.demand_epoch,
            role: RetentionRole::Endpoint,
            consumed_tokens,
        };
        let unused = std::mem::take(&mut request.reserved_pages);
        self.extend_free_pages(unused);
        let gain_ns = self.checkpoint_span_prefill_ns(prefix_tokens, consumed_tokens);
        if let Some(snapshot) = self.retain_snapshot(rank, Some(gain_ns))? {
            let request = self.request_mut(handle)?;
            request.terminal_snapshot = Some(snapshot);
            request.phase = RequestPhase::Snapshot;
            request.accounting.terminal_since_ns.get_or_insert(now_ns);
        } else {
            self.stats.checkpoint_skip_storage += 1;
        }
        Ok(())
    }

    /// Tokens a request may consume, including the widest speculative verification.
    fn execution_limit(&self, prompt_tokens: usize, max_new_tokens: u32) -> usize {
        let extra = self.speculative_widths.last().copied().unwrap_or(1) - 1;
        (prompt_tokens + max_new_tokens as usize)
            .saturating_add(extra)
            .min(self.limits.max_sequence_tokens)
    }

    /// Pages a request reserves at admission when the destination already holds
    /// `consumed_tokens`: a growable request reserves its prompt and one page of
    /// output, and decoding grows it.
    fn admission_pages(
        &self,
        prompt_tokens: usize,
        max_new_tokens: u32,
        growable: bool,
        consumed_tokens: u64,
    ) -> usize {
        let page_tokens = self.capabilities.page_tokens;
        let execution_limit = self.execution_limit(prompt_tokens, max_new_tokens);
        let limit = if growable {
            execution_limit.min(prompt_tokens + page_tokens)
        } else {
            execution_limit
        };
        limit.div_ceil(page_tokens) - (consumed_tokens / page_tokens as u64) as usize
            + self.draft_pages()
    }

    /// Admits a request with no inbound host restore. Rejects cores that
    /// declare `core_parameters`.
    pub fn admit(&mut self, spec: RequestSpec) -> Result<RequestHandle> {
        let plan = self.plan_admission(&spec)?;
        Ok(self.admit_planned(spec, plan, None)?.handle)
    }

    /// Validates the request, builds its prefix history, and looks up the GPU
    /// cache without reserving anything. Rejects cores that declare core parameters.
    pub fn plan_admission(&mut self, spec: &RequestSpec) -> Result<AdmissionPlan> {
        self.plan_admission_with_core_parameters(spec, &Default::default())
    }

    /// Validates the request and its resolved core parameters against the
    /// scheduler's declared core parameters, builds its salted prefix history,
    /// and looks up the GPU cache without reserving anything.
    pub fn plan_admission_with_core_parameters(
        &mut self,
        spec: &RequestSpec,
        core_parameters: &crate::model::CoreParameters,
    ) -> Result<AdmissionPlan> {
        self.plan_admission_with_core_parameters_and_salt(spec, core_parameters, None)
    }

    /// Like [`Self::plan_admission_with_core_parameters`], isolating prefix-cache
    /// identity under an optional request-provided `cache_salt`.
    pub fn plan_admission_with_core_parameters_and_salt(
        &mut self,
        spec: &RequestSpec,
        core_parameters: &crate::model::CoreParameters,
        cache_salt: Option<&str>,
    ) -> Result<AdmissionPlan> {
        if !self.text_enabled {
            return Err(crate::Error::admission(
                crate::AdmissionError::Feature,
                "text generation is not enabled on this scheduler",
            ));
        }
        let parameters = &self.capabilities.core_parameters;
        if spec.prompt.is_empty()
            || spec.message_boundaries.first() == Some(&0)
            || spec.message_boundaries.last().is_some_and(|n| *n > spec.prompt.len())
            || spec.message_boundaries.windows(2).any(|pair| pair[0] >= pair[1])
            || (spec.max_new_tokens == 0 && !spec.prompt_logprobs)
            || spec
                .prompt
                .len()
                .checked_add(spec.max_new_tokens as usize)
                .is_none_or(|count| count > self.limits.max_sequence_tokens)
            || crate::model::contract::validate_resolved_core_parameters(
                parameters,
                core_parameters,
            )
            .is_err()
        {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "request requires a nonempty prompt, positive output limit, bounded total tokens, and resolved core parameters",
            ));
        }
        self.free_slot()?;
        let parameter_values = parameters.iter().map(|parameter| {
            (
                parameter.name.as_str(),
                core_parameters[parameter.name.as_str()],
            )
        });
        let mut history =
            PrefixHistory::with_core_parameters_and_salt(self.identity, parameter_values, cache_salt);
        history.append(&spec.prompt, &spec.conditioning)?;
        if spec.prompt_logprobs && self.scored_prefill_catalog.is_empty() {
            return Err(crate::Error::admission(crate::AdmissionError::Invalid,
                "prompt logprobs are not available in this model core"));
        }
        let lookup = if spec.prompt_logprobs {
            Lookup::default()
        } else { self.cache.lookup(&history)? };
        Ok(AdmissionPlan {
            history,
            lookup,
            core_parameters: core_parameters.clone(),
        })
    }

    /// Recheck GPU residency in place without cloning the queued history or core parameters.
    #[cfg(any(feature = "server", test))]
    pub(crate) fn refresh_admission_plan_in_place(&mut self, plan: &mut AdmissionPlan) -> Result<()> {
        plan.lookup = self.cache.lookup(&plan.history)?;
        Ok(())
    }

    fn free_slot(&self) -> Result<usize> {
        self.slots
            .iter()
            .enumerate()
            .find(|&(idx, slot)| self.slot_available(idx, slot))
            .map(|(idx, _)| idx)
            .ok_or_else(|| {
                crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "all request slots are active, retired, or generation-exhausted",
                )
            })
    }

    /// Reserves resources and creates the request described by `plan`.
    ///
    /// Without `inbound` the plan's GPU lookup becomes the request's prefix. With
    /// `inbound` at consumed count `c`, the request reserves as if it had hit a
    /// GPU prefix of depth `c`, starts in `Inbound`, and waits for the restore of
    /// `inbound.key`. A new restore takes `inbound.pages` page ids and one
    /// snapshot from the free lists, pins the plan's GPU checkpoint until
    /// `finish_inbound`, and is returned as the ticket for the worker to fill; a
    /// restore already in flight gains this request as a waiter and `ticket` is
    /// `None`. A failure leaves no reservation, ticket, or request behind.
    pub fn admit_planned(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
    ) -> Result<Admitted> {
        self.admit_planned_with_checkpoint_accounting(spec, plan, inbound, None)
    }

    pub fn admit_planned_with_checkpoint_accounting(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
        accounting: Option<CheckpointAccounting>,
    ) -> Result<Admitted> {
        if !self.text_enabled {
            return Err(crate::Error::admission(
                crate::AdmissionError::Feature,
                "text generation is not enabled on this scheduler",
            ));
        }
        let AdmissionPlan {
            history,
            lookup,
            core_parameters,
        } = plan;
        // Lookups count once per admitted request, not per attempt of a waiting one.
        let (hit, reused) = (lookup.checkpoint.is_some(), lookup.consumed_tokens);
        let looked_up = if spec.prompt_logprobs { 0 } else { spec.prompt.len() as u64 };
        let page_tokens = self.capabilities.page_tokens as u64;
        if let Some(inbound) = &inbound {
            let consumed = inbound.consumed_tokens;
            if inbound.key.consumed_tokens != consumed
                || consumed <= lookup.consumed_tokens
                || history.key_at(consumed) != Some(inbound.key)
                || inbound.pages as u64
                    != consumed / page_tokens - lookup.consumed_tokens / page_tokens
            {
                return Err(
                    "inbound checkpoint does not extend the admission plan's prefix history".into(),
                );
            }
        }
        let slot = self.free_slot()?;
        let consumed = inbound
            .as_ref()
            .map_or(lookup.consumed_tokens, |inbound| inbound.consumed_tokens);
        let creating = inbound
            .as_ref()
            .is_some_and(|inbound| !self.tickets.contains_key(&inbound.key));
        // The request pins its own prefix; a new ticket pins the ancestor instead.
        let pinned = if inbound.is_none() || creating {
            lookup.checkpoint
        } else {
            None
        };
        if let Some(id) = pinned {
            self.cache.pin(id)?;
        }
        let execution_limit = self.execution_limit(spec.prompt.len(), spec.max_new_tokens);
        let reserved_count = self.admission_pages(
            spec.prompt.len(),
            spec.max_new_tokens,
            spec.growable_output,
            consumed,
        );
        if reserved_count + (consumed / page_tokens) as usize > self.limits.pages as usize
            || reserved_count > self.writable_page_limit()
        {
            if let Some(id) = pinned {
                self.cache.unpin(id)?;
            }
            return Err(crate::Error::admission(
                crate::AdmissionError::Context,
                "request needs more writable KV pages than this server holds",
            ));
        }
        let (ticket_pages, ticket_snapshots) = match &inbound {
            Some(inbound) if creating => (inbound.pages, 1),
            _ => (0, 0),
        };
        let execution_rows = self.execution_rows();
        let starving = spec.growable_output && self.has_starved_request();
        if let Err(error) = if starving {
            Err(crate::Error::admission(
                crate::AdmissionError::Capacity,
                "running requests are waiting for KV pages",
            ))
        } else {
            self.ensure_resources(reserved_count + ticket_pages, ticket_snapshots)
        } {
            if let Some(id) = pinned {
                self.cache.unpin(id)?;
                // A short prefix can pin more shared KV storage than it saves.
                // When no other work can release storage, try a cold reservation.
                if inbound.is_none()
                    && matches!(error, crate::Error::Admission(crate::AdmissionError::Capacity(_)))
                    && !self.resources_in_flight()
                {
                    let cold = AdmissionPlan { history, lookup: Lookup::default(), core_parameters };
                    return self.admit_planned_with_checkpoint_accounting(spec, cold, None, accounting);
                }
            }
            return Err(error);
        }
        let generation = self.slots[slot].generation + 1;
        let handle = RequestHandle {
            slot: slot as u32,
            generation,
        };
        let fresh_admission = accounting.is_none();
        let mut ticket = None;
        if let Some(inbound) = &inbound {
            if creating {
                let snapshot = self
                    .reserve_snapshot(reserved_count + ticket_pages)
                    .unwrap();
                let pages: Vec<_> = (0..inbound.pages)
                    .map(|_| self.pop_free_writable_page().unwrap())
                    .collect();
                self.tickets.insert(
                    inbound.key,
                    Ticket {
                        parent: lookup.checkpoint,
                        pages: pages.clone(),
                        snapshot,
                        history: history.clone(),
                        waiters: vec![(handle, fresh_admission)],
                        demand_epoch: 0,
                        role: RetentionRole::Endpoint,
                        preserve_boundary: false,
                    },
                );
                ticket = Some(InboundTicket {
                    key: inbound.key,
                    pages,
                    slot: self.snapshot_slot(snapshot),
                });
            } else {
                self.tickets
                    .get_mut(&inbound.key)
                    .unwrap()
                    .waiters
                    .push((handle, fresh_admission));
            }
        }
        let mut reserved_pages: Vec<_> = (0..reserved_count)
            .map(|_| self.pop_free_writable_page().unwrap())
            .collect();
        reserved_pages.reverse();
        let (phase, prefix, prefix_snapshot, shared_pages) = if inbound.is_some() {
            (RequestPhase::Inbound, None, None, Vec::new())
        } else if lookup.checkpoint.is_some() {
            (
                RequestPhase::Restore,
                lookup.checkpoint,
                lookup.snapshot,
                lookup.pages,
            )
        } else {
            (RequestPhase::Initialize, None, None, Vec::new())
        };
        let mut checkpoints = match accounting {
            Some(accounting) => accounting,
            None => CheckpointAccounting::for_epoch(self.cache.new_use_epoch()?, consumed as usize, spec.prompt.len()),
        };
        checkpoints.clear_reservations();
        let demand_epoch = checkpoints.demand_epoch;
        if let Some(id) = lookup.checkpoint {
            if fresh_admission {
                self.cache.touch_hit(id, demand_epoch)?;
            } else {
                self.cache.touch(id, demand_epoch)?;
            }
        }
        let message_boundaries = spec.message_boundaries;
        self.slots[slot].generation = generation;
        self.slots[slot].request = Some(LiveRequest {
            image_slot: None,
            audio_slot: None,
            audio_encode_pending: false,
            conditioned_features: None,
            conditioned_inputs_ready: true,
            conditioned_windows: VecDeque::new(),
            window_snapshot: None,
            window_snapshot_ready: false,
            window_restore: false,
            epoch: 0,
            acceptance: if self.gpu_confidence() {
                speculation::AcceptanceProfile::new(self.capabilities.completion_token_capacity)
            } else {
                speculation::AcceptanceProfile::seeded(
                    self.capabilities.completion_token_capacity, &self.forecasts.population)
            },
            accounting: self.accounting(),
            handle,
            state_slot: StateSlotId((1 + slot * execution_rows) as u32),
            terminal_snapshot: None,
            phase,
            consumed_tokens: consumed,
            generated_tokens: 0,
            prompt_tokens: spec.prompt.len(),
            grammar_constrained: spec.grammar_constrained,
            async_grammar: false,
            preserve_message_anchor: spec.preserve_message_anchor,
            defer_uneconomical_anchor: false,
            capture_prompt_endpoint: false,
            prompt_logprobs: spec.prompt_logprobs,
            execution_limit: execution_limit as u64,
            error_code: None,
            history,
            tokens: spec.prompt,
            prefix,
            prefix_tokens: consumed,
            admission_reused_tokens: consumed,
            inbound_reused_tokens: consumed - lookup.consumed_tokens,
            message_boundaries,
            checkpoints,
            anchor_guard: None,
            checkpoint_capture: None,
            checkpoint_copy_ns: 0,
            message_snapshot: None,
            prompt_snapshot: None,
            boundary_capture: None,
            prefix_snapshot,
            shared_pages,
            private_pages: Vec::new(),
            reserved_pages,
            max_new_tokens: spec.max_new_tokens,
            scheduled_consumed: consumed,
            deferred_prefill: false,
            last_use: Fence(0),
            pending: 0,
            terminal_snapshot_ready: false,
            vision_patches: VecDeque::new(),
            prefill_spans: Vec::new(),
            growable_output: spec.growable_output,
            preempted: false,
            admission_order: self.admissions,
            core_parameters,
        });
        self.admissions += 1;
        if let Some(inbound) = &inbound {
            let request = self.request(handle)?;
            let role = if self.is_request_anchor_endpoint(request, inbound.consumed_tokens) {
                RetentionRole::Anchor
            } else if request
                .message_boundaries
                .binary_search(&(inbound.consumed_tokens as usize))
                .is_ok()
            {
                RetentionRole::Message
            } else {
                RetentionRole::Endpoint
            };
            let preserve_boundary = role == RetentionRole::Anchor
                && request.preserve_message_anchor
                && (inbound.consumed_tokens as usize) < request.prompt_tokens;
            let ticket = self.tickets.get_mut(&inbound.key).unwrap();
            ticket.demand_epoch = ticket.demand_epoch.max(demand_epoch);
            ticket.role = ticket.role.max(role);
            ticket.preserve_boundary |= preserve_boundary;
        }
        self.stats.cache_lookups += u64::from(!spec.prompt_logprobs);
        self.stats.cache_lookup_tokens += looked_up;
        self.stats.cache_hits += u64::from(hit);
        self.stats.reused_tokens += reused;
        if inbound.is_none()
            && let Some(id) = lookup.checkpoint
        {
            self.record_publication(id);
        }
        if prefix.is_some() || inbound.is_some() {
            self.bump_prefix_topology();
        }
        Ok(Admitted { handle, ticket })
    }

    /// Completes the restore for `key`.
    ///
    /// On success the ticket's pages and snapshot become a GPU checkpoint under
    /// the ticket's ancestor, ready at the completed fence, or return to the free
    /// lists when the cache already holds that key; every waiter is pinned to the
    /// resulting checkpoint and proceeds through `Restore` as a GPU prefix hit,
    /// and the returned list is empty. On failure the ticket's resources return
    /// to the free lists and every waiter is retired immediately, as a cancelled
    /// request that never executed; the returned handles identify them so the
    /// caller can admit them again.
    pub fn finish_inbound(&mut self, key: PrefixKey, success: bool) -> Result<Vec<RequestHandle>> {
        let ticket = self
            .tickets
            .remove(&key)
            .ok_or("no inbound restore is in flight for the supplied prefix key")?;
        self.bump_prefix_topology();
        if !success {
            return self.fail_ticket(ticket);
        }
        let proposal = Publication {
            parent: ticket.parent,
            consumed_tokens: key.consumed_tokens,
            tail_pages: ticket.pages.clone(),
            snapshot: StateSnapshot {
                id: ticket.snapshot,
                consumed_tokens: key.consumed_tokens,
            },
            ready_after: self.completed,
        };
        let parent_tokens = ticket
            .parent
            .and_then(|parent| self.cache.checkpoint(parent).ok())
            .map_or(0, |parent| parent.prefix().consumed_tokens);
        let cost = self.checkpoint_cost(ticket.snapshot, parent_tokens, key.consumed_tokens, None);
        let has_fresh_waiter = ticket.waiters.iter().any(|&(_, fresh)| fresh);
        let result = match self.cache.publish_with_retention_and_cost(
            &ticket.history,
            &proposal,
            ticket.role,
            ticket.demand_epoch,
            has_fresh_waiter,
            cost,
        ) {
            Ok(result) => result,
            Err(error) => {
                self.fail_ticket(ticket)?;
                return Err(error);
            }
        };
        let (id, ready) = match result {
            PublishResult::Created { id, ready } => (id, ready),
            PublishResult::Existing { id, ready } => {
                self.extend_free_pages(ticket.pages.iter().copied());
                self.release_snapshot(ticket.snapshot);
                (id, ready)
            }
        };
        if ticket.preserve_boundary {
            self.cache.preserve_boundary(id)?;
        }
        if let Some(parent) = ticket.parent {
            self.cache.unpin(parent)?;
        }
        if !ready {
            // The checkpoint becomes ready at a later fence; the waiters are
            // re-admitted rather than left waiting without a ticket.
            for &(handle, _) in &ticket.waiters {
                self.retire(handle, false)?;
            }
            return Ok(ticket.waiters.into_iter().map(|(handle, _)| handle).collect());
        }
        if matches!(result, PublishResult::Created { .. }) {
            self.stats.snapshot_publications += 1;
            if has_fresh_waiter {
                self.cache.touch_hit(id, ticket.demand_epoch)?;
            } else {
                self.cache.touch(id, ticket.demand_epoch)?;
            }
        }
        self.record_publication(id);
        let snapshot = self.cache.checkpoint(id)?.snapshot();
        let shared_pages = self.cache.page_chain(id)?;
        for (handle, _) in ticket.waiters {
            self.request(handle)?;
            self.cache.pin(id)?;
            let request = self.request_mut(handle)?;
            request.prefix = Some(id);
            request.prefix_tokens = key.consumed_tokens;
            request.prefix_snapshot = Some(snapshot);
            request.shared_pages = shared_pages.clone();
            request.phase = RequestPhase::Restore;
            let reused = request.inbound_reused_tokens;
            self.stats.host_hits += 1;
            self.stats.host_reused_tokens += reused;
        }
        Ok(Vec::new())
    }

    fn fail_ticket(&mut self, ticket: Ticket) -> Result<Vec<RequestHandle>> {
        self.bump_prefix_topology();
        self.extend_free_pages(ticket.pages);
        self.release_snapshot(ticket.snapshot);
        if let Some(parent) = ticket.parent {
            self.cache.unpin(parent)?;
        }
        for &(handle, _) in &ticket.waiters {
            self.retire(handle, false)?;
        }
        Ok(ticket.waiters.into_iter().map(|(handle, _)| handle).collect())
    }

    /// Queue GPU-ready checkpoint notifications for an attached host store.
    pub fn enable_publications(&mut self) {
        self.track_publications = true;
    }

    /// Whether any GPU-ready checkpoint publication is queued for the host store.
    #[cfg(feature = "server")]
    pub(crate) fn has_pending_publications(&self) -> bool {
        !self.publications.is_empty()
    }

    /// Whether any inbound host-store fetch ticket is currently active.
    #[cfg(feature = "server")]
    pub(crate) fn has_inbound_waiting(&self) -> bool {
        !self.tickets.is_empty()
    }

    /// GPU-ready checkpoints offered since the previous call, each once and
    /// omitting retired checkpoints. Deferred checkpoints are offered on reuse.
    pub fn take_publications(&mut self) -> Vec<PublishedCheckpoint> {
        std::mem::take(&mut self.publications)
            .into_iter()
            .filter_map(|id| self.publication(id))
            .collect()
    }

    /// Takes all completion refreshes since the previous drain, in retirement order.
    pub fn take_reused(&mut self) -> Vec<PrefixKey> {
        std::mem::take(&mut self.reused)
    }

    pub(crate) fn publication(&self, id: CheckpointId) -> Option<PublishedCheckpoint> {
        let checkpoint = self.cache.checkpoint(id).ok()?;
        let ancestors =
            self.offered_ancestors(checkpoint.parent(), checkpoint.prefix().consumed_tokens)?;
        let parent = ancestors.first().copied();
        let page_tokens = self.capabilities.page_tokens as u64;
        Some(PublishedCheckpoint {
            capture_role: match checkpoint.retention_rank().role {
                RetentionRole::Endpoint => flare_selene::CaptureRole::Endpoint,
                RetentionRole::Message => flare_selene::CaptureRole::Message,
                RetentionRole::Anchor => flare_selene::CaptureRole::Anchor,
            },
            id,
            key: checkpoint.prefix(),
            ancestors,
            bucket: checkpoint.bucket(),
            chain_pages: self.cache.page_chain(id).ok()?,
            tail_pages: (checkpoint.prefix().consumed_tokens / page_tokens
                - parent.map_or(0, |key| key.consumed_tokens / page_tokens))
                as usize,
            slot: self.snapshot_slot(checkpoint.snapshot()),
            prefill_saved_ns: 0,
        })
    }

    fn offered_ancestors(
        &self,
        mut ancestor: Option<CheckpointId>,
        mut below: u64,
    ) -> Option<Vec<PrefixKey>> {
        let mut ancestors = Vec::new();
        while let Some(ancestor_id) = ancestor {
            let node = match self.cache.checkpoint(ancestor_id) {
                Ok(node) => node,
                // Keep a publication that the nearest readable ancestor already permits.
                Err(_) if !ancestors.is_empty() => break,
                Err(_) => return None,
            };
            let key = node.prefix();
            if self.offered_publications.contains(&ancestor_id) && key.consumed_tokens < below {
                below = key.consumed_tokens;
                ancestors.push(key);
                if ancestors.len() == flare_selene::MAX_PUBLISHED_ANCESTORS {
                    break;
                }
            }
            ancestor = node.parent();
        }
        Some(ancestors)
    }

    pub(crate) fn reoffer_publication(&mut self, id: CheckpointId) {
        if !self.publications.contains(&id) {
            if self.offered_publications.remove(&id) {
                self.pending_reoffers.insert(id);
            }
            self.record_publication(id);
        }
    }

    pub(crate) fn submitted_reoffer(&mut self, id: CheckpointId, retry: bool) -> bool {
        if retry {
            self.pending_reoffers.contains(&id)
        } else {
            self.pending_reoffers.remove(&id)
        }
    }

    fn record_publication(&mut self, id: CheckpointId) {
        if !self.track_publications || !self.offered_publications.insert(id) {
            return;
        }
        // Bound queued notifications when the store delays draining them.
        if self.publications.len() >= 2 * self.limits.snapshots as usize {
            self.publications
                .retain(|id| self.cache.checkpoint(*id).is_ok());
        }
        self.publications.push(id);
    }

    fn apply_completion(&mut self, update: CompletionUpdate) {
        self.stats.snapshot_publications += update.published.len() as u64;
        // Boundary and terminal captures publish already ready, so deferral is decided there.
        for id in update.published {
            self.record_publication(id);
        }
        self.extend_free_pages(update.reusable.pages);
        for snapshot in update.reusable.snapshots {
            self.release_snapshot(snapshot);
        }
    }

    /// Pins a GPU-ready checkpoint for the worker's copy-out; eviction and
    /// compaction skip it until `unpin_checkpoint`.
    pub fn pin_checkpoint(&mut self, id: CheckpointId) -> Result<()> {
        self.cache.pin(id)
    }

    pub fn unpin_checkpoint(&mut self, id: CheckpointId) -> Result<()> {
        self.cache.unpin(id)?;
        self.pinned_eviction_pressure = false;
        Ok(())
    }

    /// Record or clear the host-store restore latency for a resident GPU checkpoint
    /// so VRAM eviction prices already-offloaded checkpoints by restore cost.
    pub fn mark_checkpoint_host_resident(&mut self, id: CheckpointId, restore_ns: Option<u64>) {
        self.cache.set_host_restore_ns(id, restore_ns);
    }

    /// Clear all host-resident restore latency hints after host-store eviction or expiry.
    pub fn clear_host_restore_hints(&mut self) {
        self.cache.clear_host_restore_hints();
    }

    pub(crate) fn has_pinned_checkpoints(&self) -> bool {
        self.cache.has_pins()
    }

    pub(crate) fn has_pinned_eviction_pressure(&self) -> bool {
        self.cache.has_pins() && (self.pinned_eviction_pressure || self.has_starved_request())
    }

    pub fn record_host_lookup(&mut self) {
        self.stats.host_lookups += 1;
    }

    /// Keep model-declared bidirectional spans inside one prefill submission.
    pub fn set_prefill_spans(
        &mut self,
        handle: RequestHandle,
        spans: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let capacity = self.limits.prefill_chunk_size;
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || !request.prefill_spans.is_empty()
            || spans.windows(2).any(|p| p[0].end > p[1].start)
            || spans.iter().any(|s| {
                s.start >= s.end
                    || s.end > request.prompt_tokens
                    || s.end - s.start > capacity
                    || (s.start < request.consumed_tokens as usize
                        && (request.consumed_tokens as usize) < s.end)

            })
        {
            return Err("invalid atomic prefill spans or prefix boundary".into());
        }
        request.prefill_spans.extend_from_slice(spans);
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_inputs_ready(
        &mut self,
        handle: RequestHandle,
        ready: bool,
    ) -> Result<()> {
        let request = self.request_mut(handle)?;
        request.conditioned_inputs_ready = ready;
        request.epoch += 1;
        Ok(())
    }

    /// Maps immutable prompt feature indices into the compact execution arena.
    #[cfg(test)]
    pub(crate) fn set_conditioned_features(
        &mut self,
        handle: RequestHandle,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || request.conditioned_features.is_some()
            || ranges.iter().any(|range| range.is_empty())
            || ranges.windows(2).any(|pair| pair[0].end > pair[1].start)
        {
            return Err("invalid conditioned feature execution ranges".into());
        }
        request.conditioned_features = Some(ranges.to_vec());
        Ok(())
    }

    /// Partitions ordered `(index, input)` pairs into contiguous `inputs` index ranges
    /// whose total feature count fits within `capacity`, paired with each window's
    /// `prefill_end` (`next_window.token_span.start`, or `prompt_tokens` for the last).
    #[cfg(any(feature = "server", test))]
    fn partition_conditioned_windows<'a>(
        inputs: impl IntoIterator<Item = (usize, &'a ConditionedInput)>,
        capacity: usize,
        prompt_tokens: usize,
    ) -> Vec<(std::ops::Range<usize>, usize)> {
        if capacity == 0 {
            return Vec::new();
        }
        let mut windows: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut features = 0usize;
        for (index, input) in inputs {
            if windows.is_empty() || features + input.feature_range.len() > capacity {
                if let Some(previous) = windows.last_mut() {
                    previous.1 = input.token_span.start;
                }
                windows.push((index..index, prompt_tokens));
                features = 0;
            }
            windows.last_mut().unwrap().0.end = index + 1;
            features += input.feature_range.len();
        }
        windows
    }

    /// Prefill window boundaries enforced by `set_conditioned_inputs` for a prompt of
    /// `prompt_tokens` starting at `consumed` tokens.
    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_window_ends(
        &self,
        prompt_tokens: usize,
        consumed: usize,
        inputs: &[ConditionedInput],
    ) -> Vec<usize> {
        let mut ends: Vec<usize> = Self::partition_conditioned_windows(
            inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| input.token_span.end > consumed),
            self.capabilities.vision.features_per_request,
            prompt_tokens,
        )
        .into_iter()
        .map(|(_, prefill_end)| prefill_end)
        .collect();
        ends.sort_unstable();
        ends.dedup();
        ends
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn set_conditioned_inputs(
        &mut self,
        handle: RequestHandle,
        inputs: &[ConditionedInput],
    ) -> Result<()> {
        let maximum = self
            .capabilities
            .vision
            .patch_capacities
            .last()
            .copied()
            .unwrap_or(0);
        let capacity = self.capabilities.vision.features_per_request;
        let merge = self.capabilities.vision.patches_per_feature;
        let request = self.request(handle)?;
        if request.last_use != Fence(0)
            || request.conditioned_features.is_some()
            || inputs.windows(2).any(|pair| {
                pair[0].token_span.end > pair[1].token_span.start
                    || pair[0].feature_range.end > pair[1].feature_range.start
            })
            || inputs.iter().any(|input| {
                input.token_span.is_empty()
                    || input.token_span.end > request.prompt_tokens
                    || input.token_span.end <= request.consumed_tokens as usize
                    || input.feature_range.is_empty()
                    || input.feature_range.len() > capacity
                    || input.patches == 0
                    || input.patches > maximum
                    || merge == 0
                    || input.patches % merge != 0
                    || input.feature_range.len() != input.patches / merge
            })
        {
            return Err("conditioned inputs violate prompt or prepared vision geometry".into());
        }
        let windows: VecDeque<ConditionedWindow> = Self::partition_conditioned_windows(
            inputs.iter().enumerate(),
            capacity,
            request.prompt_tokens,
        )
        .into_iter()
        .map(|(range, prefill_end)| ConditionedWindow {
            token_start: inputs[range.start].token_span.start,
            prefill_end,
            features: inputs[range.clone()]
                .iter()
                .map(|input| input.feature_range.clone())
                .collect(),
            patches: inputs[range.clone()]
                .iter()
                .map(|input| input.patches)
                .collect(),
            inputs: range,
        })
        .collect();
        if windows.iter().any(|window| request.prefill_spans.iter().any(|span| {
            (span.start < window.token_start && window.token_start < span.end)
                || (span.start < window.prefill_end && window.prefill_end < span.end)
        })) {
            return Err("conditioned input windows cannot split atomic prefill spans".into());
        }
        if handle
            .generation
            .checked_add(windows.len().saturating_sub(1) as u64)
            .is_none_or(|generation| generation > i64::MAX as u64)
        {
            return Err("request generation cannot cover its conditioned input windows".into());
        }
        if let Some(window) = windows.front() {
            self.set_vision_images(handle, &window.patches.iter().copied().collect::<Vec<_>>())?;
        }
        if windows.len() > 1 {
            // Unsubmitted page reservations may be rebound around the snapshot's backing pages.
            let pages = std::mem::take(&mut self.request_mut(handle)?.reserved_pages);
            let count = pages.len();
            self.extend_free_pages(pages);
            let resources = self.ensure_resources(count, 1);
            let snapshot = if resources.is_ok() {
                self.reserve_snapshot(count)
            } else {
                None
            };
            let mut reserved: Vec<_> = (0..count)
                .map(|_| self.pop_free_writable_page().unwrap())
                .collect();
            reserved.reverse();
            self.request_mut(handle)?.reserved_pages = reserved;
            if let Err(error) = resources {
                let cache = self.cache.stats();
                let mut prefix = self.request(handle)?.prefix;
                let mut own_checkpoints = 0;
                let mut exclusive_prefix = true;
                while let Some(id) = prefix {
                    let checkpoint = self.cache.checkpoint(id)?;
                    exclusive_prefix &= checkpoint.pin_count() == 1;
                    own_checkpoints += 1;
                    prefix = checkpoint.parent();
                }
                let quiescent = exclusive_prefix
                    && cache.published_checkpoints == own_checkpoints
                    && cache.pending_checkpoints == 0
                    && cache.retired_pages == 0
                    && cache.retired_snapshots == 0
                    && self.slots.iter().filter(|slot| slot.request.is_some()).count() == 1
                    && self.tickets.is_empty()
                    && self.submissions.is_empty()
                    && self.retired.is_empty();
                if quiescent {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Context,
                        "request pages and a conditioned input checkpoint exceed prepared storage",
                    ));
                }
                return Err(error);
            }
            self.request_mut(handle)?.window_snapshot =
                Some(snapshot.ok_or("conditioned input window lacks reserved snapshot storage")?);
        }
        let request = self.request_mut(handle)?;
        request.conditioned_features = Some(
            windows
                .front()
                .map_or_else(Vec::new, |window| window.features.clone()),
        );
        request.conditioned_inputs_ready = inputs.is_empty();
        request.checkpoints.retain_window_ends(windows.iter().map(|window| window.prefill_end));
        request.conditioned_windows = windows;
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn resume_conditioned_window(
        &mut self,
        handle: RequestHandle,
    ) -> Result<RequestHandle> {
        let request = self.request(handle)?;
        if !request.window_snapshot_ready
            || request.window_snapshot.is_none()
            || request.pending != 0
            || request.last_use > self.completed
            || request.generated_tokens != 0
            || request.conditioned_windows.len() < 2
            || request.boundary_capture.is_some()
        {
            return Err("conditioned window restore requires a completed private checkpoint before generation".into());
        }
        let generation = handle
            .generation
            .checked_add(1)
            .filter(|generation| *generation <= i64::MAX as u64)
            .ok_or("request generation exhausted")?;
        self.slots[handle.slot as usize].generation = generation;
        let next_handle = RequestHandle {
            slot: handle.slot,
            generation,
        };
        let request = self.request_mut(handle)?;
        request.handle = next_handle;
        request.conditioned_windows.pop_front();
        let window = request.conditioned_windows.front().unwrap();
        request.conditioned_features = Some(window.features.clone());
        request.vision_patches = window.patches.clone();
        request.conditioned_inputs_ready = false;
        request.window_snapshot_ready = false;
        request.window_restore = true;
        request.phase = RequestPhase::Restore;
        Ok(next_handle)
    }

    pub fn set_vision_images(&mut self, handle: RequestHandle, patches: &[usize]) -> Result<()> {
        let vision = &self.capabilities.vision;
        let maximum = *vision
            .patch_capacities
            .last()
            .ok_or("vision is unsupported")?;
        let maximum_features = vision.features_per_request;
        let merge = vision.patches_per_feature;
        if patches.iter().try_fold(0usize, |total, count| total.checked_add(count / merge))
            .is_none_or(|total| total > maximum_features)
        {
            return Err("images exceed prepared feature storage".into());
        }
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || !request.vision_patches.is_empty()
            || request.image_slot.is_some()
            || patches.is_empty()
            || patches
                .iter()
                .any(|count| *count == 0 || *count > maximum || *count % merge != 0)
        {
            return Err("vision images must be assigned once before request initialization".into());
        }
        let slot = self.free_image_slots.pop_first().ok_or_else(|| crate::Error::admission(
            crate::AdmissionError::Capacity, "image feature slots are occupied or awaiting GPU retirement"))?;
        let request = self.request_mut(handle)?;
        request.image_slot = Some(slot);
        request.vision_patches.extend(patches.iter().copied());
        Ok(())
    }

    pub fn assign_audio_input(&mut self, handle: RequestHandle) -> Result<usize> {
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || request.audio_encode_pending
            || request.audio_slot.is_some()
        {
            return Err("audio reference must be assigned once before request initialization".into());
        }
        let slot = self.free_audio_slots.pop_first().ok_or_else(|| {
            crate::Error::admission(
                crate::AdmissionError::Capacity,
                "audio feature slots are occupied or awaiting GPU retirement",
            )
        })?;
        let request = self.request_mut(handle)?;
        request.audio_slot = Some(slot);
        request.audio_encode_pending = true;
        Ok(slot)
    }

    /// Rebalance a full-chunk solo non-terminal `Prefill` plan when it would strand a tiny
    /// `< 4096`-token final tail (e.g. 128K `131072 = 6*18432 + 20480` splitting `20480` into
    /// `12288 + 8192` instead of `18432 + 2048`).
    ///
    /// Preserves KV-page alignment (`capabilities.page_tokens`), atomic `prefill_spans`,
    /// checkpoint cuts, packed/mixed prefill, and `C > 1` age-priced interactive scheduling.
    fn maybe_balance_prefill_tail(&self, plan: ScheduledPlan) -> ScheduledPlan {
        if !self.policy.prefill_tail_balance
            || plan.step.kind != GraphKind::Prefill
            || plan.step.batch_capacity != 1
            || plan.step.mixed.is_some()
            || plan.step.packed_token_capacity != 0
            || plan.step.lanes.len() != 1
            || plan.origin.is_probe()
            || plan
                .checkpoint_plans
                .iter()
                .any(checkpoints::CapturePlan::requires_feedback)
            || self.has_active_age_priced_stream()
        {
            return plan;
        }
        let chunk_size = self.limits.prefill_chunk_size;
        if chunk_size < PREFILL_TAIL_BALANCE_MIN_CHUNK {
            return plan;
        }
        let lane = &plan.step.lanes[0];
        if lane.tokens != chunk_size || plan.step.token_capacity != chunk_size {
            return plan;
        }
        let Ok(request) = self.request(lane.request) else {
            return plan;
        };
        if request.prompt_logprobs || request.checkpoint_capture.is_some() {
            return plan;
        }
        let start = lane.start_position as usize;
        let cut = self.checkpoint_cut(request);
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let remaining = next_stop.saturating_sub(start);
        let tail_threshold = PREFILL_TAIL_BALANCE_MAX_TAIL.min(chunk_size / 4);
        if remaining <= chunk_size || remaining >= chunk_size.saturating_add(tail_threshold) {
            return plan;
        }
        let page_align = self.capabilities.page_tokens.max(1);
        let half = remaining.div_ceil(2);
        let aligned_target = half.div_ceil(page_align).saturating_mul(page_align);
        let max_final_cap = self
            .terminal_prefill_catalog
            .last()
            .copied()
            .unwrap_or(chunk_size);
        let preserve_skip_suffix = self.is_non_terminal_prefill(GraphKind::Prefill, chunk_size);
        let chosen = self.prefill_catalog.iter().copied().find_map(|cap| {
            if cap < aligned_target || cap >= chunk_size || !cap.is_multiple_of(page_align) {
                return None;
            }
            if preserve_skip_suffix && !self.is_non_terminal_prefill(GraphKind::Prefill, cap) {
                return None;
            }
            let tail = remaining - cap;
            if tail <= self.terminal_prefill_window() || tail > max_final_cap {
                return None;
            }
            let end = start.saturating_add(cap);
            if request
                .prefill_spans
                .iter()
                .any(|s| s.start < end && end < s.end)
            {
                return None;
            }
            if self.resolve_prefill_kind_from(request, start, cap, cap, cut) != GraphKind::Prefill {
                return None;
            }
            let duration_ns = self
                .costs
                .prefill_duration(GraphKind::Prefill, cap, cap, start as u64)?;
            if duration_ns == 0 && plan.estimated_duration_ns > 0 {
                return None;
            }
            Some((cap, duration_ns))
        });
        let Some((balanced_cap, duration_ns)) = chosen else {
            return plan;
        };
        let mut balanced = plan.clone();
        balanced.step.token_capacity = balanced_cap;
        balanced.step.lanes[0].tokens = balanced_cap;
        let key = cost::Key::from_step(&balanced.step);
        balanced.selected_cost = self.selected_cost(key);
        // Keep `balanced.rate` and `balanced.selection_value_rate` as the pre-balance
        // arbitration score while updating `estimated_duration_ns` for the resized step.
        balanced.estimated_duration_ns = duration_ns;
        balanced.origin = if duration_ns == 0 {
            PlanOrigin::Discovery
        } else {
            PlanOrigin::Ordinary
        };
        balanced.cold_seed_prefill = false;
        balanced.checkpoint_plans = self.plan_checkpoints(&balanced.step);
        balanced.step.requires_feedback = self.plan_requires_feedback(&balanced);
        if balanced.step.validate_mixed().is_err()
            || (self.plan_requires_empty_queue(&balanced) && !self.submissions.is_empty())
            || !self.submission_window_available(balanced.estimated_duration_ns)
        {
            return plan;
        }
        balanced
    }

    /// Plans one autoregressive text operation without submitting GPU work or reserving new pages.
    pub fn plan(&self) -> Option<ScheduledPlan> {
        if !self.text_enabled || self.submissions.values().any(Submission::is_diffusion) {
            return None;
        }
        self.select_plan()
            .map(|plan| self.maybe_balance_prefill_tail(plan))
    }

    /// Plans the highest-value-rate next operation across all enabled modalities
    /// (autoregressive text and iterative diffusion) on the shared slot pool,
    /// submission window, and GPU-time service currency.
    pub fn plan_unified(&self) -> Option<UnifiedPlan> {
        if self.submissions.len() >= 2
            || self.submissions.values().any(|sub| sub.blocks_following)
        {
            return None;
        }
        let has_text_active = self.text_enabled
            && self.slots.iter().any(|slot| {
                slot.request
                    .as_ref()
                    .is_some_and(|req| self.request_kind(req).is_some())
            });
        let live_diff_slots = if self.diffusion.is_some() {
            self.live_diffusion_slots()
        } else {
            Vec::new()
        };
        let has_diff_active = !live_diff_slots.is_empty();

        match (has_text_active, has_diff_active) {
            (false, false) => None,
            (true, false) => self.plan().map(UnifiedPlan::Text),
            (false, true) => {
                if self.submissions.values().any(|sub| !sub.is_diffusion()) {
                    return None;
                }
                self.plan_diffusion_at(self.now_ns)
                    .map(UnifiedPlan::Diffusion)
            }
            (true, true) => self.plan_omni(&live_diff_slots),
        }
    }

    fn plan_omni(&self, live_diff_slots: &[usize]) -> Option<UnifiedPlan> {
        let _checkpoint_selections = self.checkpoint_planning_scope();
        let queue_empty = self.submissions.is_empty();
        let text_in_flight = self.submissions.values().any(|sub| sub.as_text().is_some());
        let diff_in_flight = self.submissions.values().any(Submission::is_diffusion);
        if text_in_flight && self.window_remaining().is_none() {
            return None;
        }
        let window_ns = self
            .submissions
            .values()
            .map(|sub| sub.expected_finish_ns)
            .max()
            .unwrap_or(self.now_ns)
            .saturating_sub(self.now_ns);

        let (mut text_values, mut text_age, text_scale) = self.lane_values(window_ns);
        let (mut diff_values, mut diff_age, diff_scale, diff_bonuses) =
            self.compute_diffusion_lane_values(live_diff_slots, self.now_ns, window_ns);

        let common_scale = text_scale.max(diff_scale);
        let text_rescale = (text_scale - common_scale).exp();
        let diff_rescale = (diff_scale - common_scale).exp();
        if text_rescale != 1.0 {
            for value in &mut text_values {
                value.rescale(text_rescale);
            }
            text_age *= text_rescale;
        }
        if diff_rescale != 1.0 {
            for value in &mut diff_values {
                value.rescale(diff_rescale);
            }
            diff_age *= diff_rescale;
        }
        let combined_age = text_age + diff_age;

        let text_plan = self.select_plan_with_values(&text_values, combined_age, common_scale, true);
        let allow_empty_queue_diff = queue_empty || text_in_flight;
        let diff_plan = self.select_diffusion_plan_with_values(
            live_diff_slots,
            &diff_values,
            combined_age,
            common_scale,
            &diff_bonuses,
            self.now_ns,
            allow_empty_queue_diff,
            true,
        );

        let winner = match (text_plan, diff_plan) {
            (None, None) => return None,
            (Some(text), None) => UnifiedPlan::Text(text),
            (None, Some(diff)) => UnifiedPlan::Diffusion(diff),
            (Some(text), Some(diff)) => self.arbitrate_unified(text, diff),
        };
        let winner = match winner {
            UnifiedPlan::Text(plan) => UnifiedPlan::Text(self.maybe_balance_prefill_tail(plan)),
            other => other,
        };

        if queue_empty {
            return Some(winner);
        }

        // One non-barrier frame is in flight. Pipeline only when the winning
        // candidate belongs to the same in-flight modality and does not require
        // an empty queue; otherwise return None so the in-flight frame drains
        // and the winning modality launches on the next poll.
        match &winner {
            UnifiedPlan::Text(plan) => {
                if !text_in_flight
                    || self.plan_requires_empty_queue(plan)
                    || !self.submission_window_available(plan.estimated_duration_ns)
                {
                    return None;
                }
            }
            UnifiedPlan::Diffusion(plan) => {
                let next_fence = self.submitted.0.checked_add(1)?;
                let parity_busy = self
                    .diffusion
                    .as_ref()
                    .is_some_and(|d| d.frame_owner[(next_fence as usize) % 2].is_some());
                if !diff_in_flight
                    || plan.step.requires_empty_queue
                    || plan.is_probe()
                    || parity_busy
                {
                    return None;
                }
            }
        }
        Some(winner)
    }

    fn arbitrate_unified(&self, text: ScheduledPlan, diffusion: DiffusionPlan) -> UnifiedPlan {
        let text_disc = text.rate.duration_ns == 0;
        let diff_disc = diffusion.rate.duration_ns == 0;
        if text_disc != diff_disc {
            return if text_disc {
                UnifiedPlan::Text(text)
            } else {
                UnifiedPlan::Diffusion(diffusion)
            };
        }
        if text_disc && diff_disc {
            return if text.rate.compare(diffusion.rate).is_ge() {
                UnifiedPlan::Text(text)
            } else {
                UnifiedPlan::Diffusion(diffusion)
            };
        }

        let text_probe = text.origin.is_probe();
        let diff_probe = diffusion.is_probe();
        if text_probe != diff_probe {
            return if text_probe {
                UnifiedPlan::Text(text)
            } else {
                UnifiedPlan::Diffusion(diffusion)
            };
        }

        let diff_terminal = diffusion.step.kind == GraphKind::DiffusionDecode
            && self
                .diffusion
                .as_ref()
                .is_some_and(|d| d.policy.terminal_decode_priority);
        let text_terminal = self.is_terminal_snapshot(&text);
        if diff_terminal && !text_terminal {
            return UnifiedPlan::Diffusion(diffusion);
        }

        let diff_score = diffusion.rate.score;
        let text_score = text.rate.score;
        let delta = text_score - diff_score;
        let tol = 1e-12 * text_score.abs().max(diff_score.abs()).max(1.0);
        if delta.abs() > tol {
            return if text_score > diff_score {
                UnifiedPlan::Text(text)
            } else {
                UnifiedPlan::Diffusion(diffusion)
            };
        }

        let text_min_order = text
            .lanes
            .iter()
            .filter_map(|lane| self.request(lane.request).ok().map(|r| r.admission_order))
            .min()
            .unwrap_or(u64::MAX);
        let diff_min_order = diffusion
            .step
            .lanes
            .iter()
            .filter_map(|lane| {
                self.slots
                    .get(lane.slot)
                    .and_then(|slot| slot.diffusion.as_ref())
                    .map(|req| req.admission_order)
            })
            .min()
            .unwrap_or(u64::MAX);
        if text_min_order <= diff_min_order {
            UnifiedPlan::Text(text)
        } else {
            UnifiedPlan::Diffusion(diffusion)
        }
    }

    fn speculative_tokens(&self, request: &LiveRequest, width: usize) -> usize {
        let context = self.limits.max_sequence_tokens - request.scheduled_consumed as usize;
        let output = (request.max_new_tokens - request.generated_tokens) as usize;
        let output = output.saturating_sub(self.pending_ceiling(request));
        let proposal = if request.grammar_constrained
            && !self.has_async_grammar_graph(request, GraphKind::Speculative, width)
        {
            1
        } else {
            width
        };
        width.min(context).min(output).min(proposal)
    }

    /// Records resource use before enqueueing the matching GPU operation.
    /// A CUDA submission failure requires stream drain before retirement can advance.
    pub fn commit(&mut self, plan: &ScheduledPlan, fence: Fence) -> Result<()> {
        if !Arc::ptr_eq(&plan.owner, &self.plan_owner) {
            return Err("execution plan belongs to another scheduler".into());
        }
        let step = &plan.step;
        step.validate_mixed()?;
        if fence <= self.submitted || fence.0 > i64::MAX as u64 {
            return Err("submission fences must increase within int64 range".into());
        }
        let key = cost::Key::from_step(step);
        let origin = match plan.origin {
            PlanOrigin::Ordinary if self.costs.duration_for_step(step, key).unwrap_or(0) == 0 => {
                PlanOrigin::Discovery
            }
            origin => origin,
        };
        self.refresh.validate(origin)?;
        if origin.is_acceptance()
            && (self.speculative_fixed_width.is_some() || step.token_capacity <= 1
                || !matches!(step.kind, GraphKind::Speculative | GraphKind::Mixed)) {
            return Err("acceptance learning requires an adaptive speculative choice".into());
        }
        if let PlanOrigin::RefreshStart(target) = origin {
            if self.costs.duration_for_step(step, target).is_none_or(|duration| duration == 0)
                || self.costs.is_fresh_for_step(step, target)
            {
                return Err("refresh target must have a stale measured cost".into());
            }
            if target != key {
                return Err("refresh must execute its physical target".into());
            }
        }
        let feedback = self.plan_requires_feedback(plan);
        let requires_empty_queue = self.plan_requires_empty_queue(plan);
        if self.submissions.len() >= 2
            || (requires_empty_queue && !self.submissions.is_empty())
            || self
                .submissions
                .values()
                .any(|sub| sub.blocks_following || sub.is_diffusion())
        {
            return Err("submission window or feedback barrier is full".into());
        }
        if !self.submission_window_available(plan.estimated_duration_ns) {
            return Err("in-flight execution requires completion feedback".into());
        }
        for (lane, epoch) in step.lanes.iter().zip(&plan.epochs) {
            if self.request(lane.request)?.epoch != *epoch {
                return Err("execution plan has stale request state".into());
            }
        }
        if step.lanes.len() > step.batch_capacity {
            return Err("scheduled step exceeds batch capacity".into());
        }
        let mut needed = Vec::new();
        for lane in &step.lanes {
            let request = self.request(lane.request)?;
            let through = lane
                .start_position
                .checked_add(lane.tokens as u64)
                .ok_or("consumed token overflow")?;
            if through > self.limits.max_sequence_tokens as u64 {
                return Err("scheduled request exceeds sequence capacity".into());
            }
            let pages = self.pages_through(request, through);
            if pages > request.reserved_pages.len() {
                return Err("scheduled step exceeds the request's reserved page budget".into());
            }
            let next_consumed_ceiling = lane.start_position
                .checked_add(step.lane_advance_ceiling(lane) as u64)
                .ok_or("consumed token overflow")?;
            needed.push((lane.request, pages, next_consumed_ceiling));
        }
        let expected_lengths = (step.kind == GraphKind::Speculative && self.gpu_prefix_allocation(step.batch_capacity,
            step.draft_tokens, step.token_capacity, step.packed_token_capacity)).then(|| {
            let mask = step.lanes.iter().fold(0, |mask, lane| mask | 1 << lane.request.slot);
            self.estimated_round_lengths(mask, step.batch_capacity, step.draft_tokens, step.token_capacity, step.packed_token_capacity, false)
        });
        let expected_tokens = std::array::from_fn(|slot| step.lanes.iter().enumerate()
            .find(|(_, lane)| lane.request.slot as usize == slot).map_or(0.0, |(row, lane)| {
                if step.lane_kind(row) == GraphKind::Speculative {
                    self.expected_speculative_tokens(
                        self.request(lane.request).unwrap(),
                        step.batch_capacity,
                        expected_lengths.as_ref().map_or(lane.tokens, |lengths| lengths[slot]),
                    )
                } else if matches!(step.lane_kind(row), GraphKind::Decode | GraphKind::Resume) { 1.0 }
                else if step.lane_kind(row).is_prefill() { lane.tokens as f64 } else { 0.0 }
            }));
        let participants = self.service_participants();
        let submitted_timing = SubmittedTiming {
            retained_ns: plan.selected_cost.retained_ns,
            observed_at_ns: plan.selected_cost.observed_at_ns,
            freshness: plan.selected_cost.freshness,
            origin: match origin {
                PlanOrigin::Ordinary => TimingOrigin::Ordinary,
                PlanOrigin::Discovery => TimingOrigin::Discovery,
                PlanOrigin::AcceptanceStart(_) => TimingOrigin::Acceptance,
                _ => TimingOrigin::Refresh,
            },
            credit_ns: if origin.is_acceptance() { self.refresh.acceptance_credit_ns } else { self.refresh.credit_ns }, commit_ns: self.now_ns,
            selected_at_ns: plan.selected_cost.selected_at_ns,
            refresh_episode: match origin {
                PlanOrigin::RefreshStart(_) | PlanOrigin::AcceptanceStart(_) => Some(fence.0),
                _ => None,
            },
        };
        for lane in &step.lanes { self.promote_request_anchor(lane.request)?; }
        self.commit_checkpoint_plans(&plan.checkpoint_plans, fence)?;
        self.commit_checkpoint_copies(step)?;
        let non_terminal_prefill = self.is_non_terminal_prefill_step(
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.packed_token_capacity,
        );
        for (handle, pages, next_consumed_ceiling) in needed {
            let request = self.request_mut(handle)?;
            let allocated: Vec<_> = (0..pages)
                .map(|_| request.reserved_pages.pop().unwrap())
                .collect();
            request.private_pages.extend(allocated);
            request.scheduled_consumed = next_consumed_ceiling;
            if non_terminal_prefill {
                request.deferred_prefill = true;
            }
            request.last_use = fence;
            request.pending += 1;
            if let Some(prefix) = request.prefix {
                self.cache.mark_used(prefix, fence)?;
            }
        }
        self.note_ttft_round(step);
        self.submitted = fence;
        self.refresh.commit(origin, fence, step);
        self.costs.record_attempt(key);
        if let PlanOrigin::RefreshStart(target) = origin {
            self.costs.record_attempt(target);
        }
        let cold_seed_prefill = plan.cold_seed_prefill;
        let expected_finish_ns = self
            .now_ns
            .saturating_add(self.window_remaining().unwrap_or(0))
            .saturating_add(plan.estimated_duration_ns);
        self.submissions.insert(
            fence,
            Submission {
                payload: SubmissionPayload::Text(TextSubmission {
                    step: ScheduledStep { requires_feedback: feedback, ..step.clone() },
                    expected_tokens,
                    origin,
                    timing: submitted_timing,
                    cold_seed_prefill,
                }),
                expected_finish_ns,
                estimated_duration_ns: plan.estimated_duration_ns,
                blocks_following: feedback,
                participants,
            },
        );
        Ok(())
    }

    pub fn complete(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
    ) -> Result<Vec<GeneratedToken>> {
        self.complete_with_survival(fence, records, timing, None)
    }

    pub fn complete_with_survival(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        survival: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        if self
            .submissions
            .get(&fence)
            .and_then(Submission::as_text)
            .is_some_and(|s| {
                s.kind == GraphKind::Speculative
                    && s.draft_tokens > 0
                    && self.gpu_prefix_allocation(
                        s.batch_capacity,
                        s.draft_tokens,
                        s.token_capacity,
                        s.packed_token_capacity,
                    )
            })
        {
            return Err("speculative round completion requires its terminal confidence sidecar".into());
        }
        self.complete_inner(fence, records, timing, survival, None)
    }

    pub fn complete_packed_round(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        confidence: &[Vec<f32>],
    ) -> Result<Vec<GeneratedToken>> {
        self.complete_packed_round_with_survival(fence, records, timing, confidence, None)
    }

    pub fn complete_packed_round_with_survival(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        confidence: &[Vec<f32>],
        survival: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        let step = self
            .submissions
            .get(&fence)
            .and_then(Submission::as_text)
            .ok_or("speculative round completion has no submission")?
            .step
            .clone();
        if step.kind != GraphKind::Speculative || step.packed_token_capacity == 0 || confidence.len() < step.batch_capacity
            || confidence.iter().any(|row| row.len() != self.capabilities.completion_token_capacity - 1)
            || step.lanes.iter().enumerate().any(|(row, _)| confidence[row][..step.draft_tokens]
                .iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))) {
            return Err("invalid speculative round confidence sidecar".into());
        }
        self.complete_inner(fence, records, timing, survival, Some(confidence))
    }

    fn complete_inner(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        survival: Option<&[Vec<f32>]>,
        confidence: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        if records.len() < self.limits.request_capacity() || records.len() > REQUEST_LANES {
            return Err("completion does not cover the prepared request capacity".into());
        }
        if let Some(survival) = survival {
            crate::execution::validate_speculative_survival(survival, records)?;
        }
        if self.submissions.first_key_value().map(|(next, _)| *next) != Some(fence) {
            return Err("completion fence must match the oldest submitted step".into());
        }
        let step = self
            .submissions
            .get(&fence)
            .and_then(Submission::as_text)
            .ok_or("completion fence belongs to a diffusion submission")?;
        if records.iter().enumerate().any(|(slot, record)| {
            record.status != 0
                && !step
                    .lanes
                    .iter()
                    .any(|lane| lane.request.slot as usize == slot)
        }) {
            return Err(
                "completion contains an active physical slot outside the submitted lanes".into(),
            );
        }
        // Packed speculative graphs with narrowed target widths execute and report
        // `effective_width = min(token_capacity, draft_tokens + 1)` while preserving the logical
        // `token_capacity` graph signature.
        let valid_spec_width = |vw: i64| -> bool {
            vw == step.token_capacity as i64
                || (step.packed_token_capacity != 0
                    && vw == step.token_capacity.min(step.draft_tokens.saturating_add(1)) as i64)
        };
        // Validate every live lane before committing any completion state.
        if step.kind == GraphKind::Speculative && step.packed_token_capacity != 0 {
            let mut physical = 0usize;
            for lane in &step.lanes {
                let record = &records[lane.request.slot as usize];
                record.validate_vector()?;
                let vector = record.vector.as_ref().ok_or("speculative round completion requires a token vector")?;
                if record.status != 0 && record.status != 3 {
                    let offered = usize::try_from(vector.offered_drafts)
                        .map_err(|_| "negative speculative prefix offer")?;
                    if offered >= lane.tokens || !valid_spec_width(vector.verification_width) {
                        return Err("speculative round completion exceeds its frozen lane ceiling".into());
                    }
                    if record.status == 2 && vector.emitted_count == 0 {
                        if offered != 0 {
                            return Err("finished speculative no-op cannot offer draft positions".into());
                        }
                    } else {
                        physical = physical.checked_add(offered + 1).ok_or("speculative row count overflow")?;
                    }
                }
            }
            if physical > step.packed_token_capacity {
                return Err("speculative round completion exceeds its physical row budget".into());
            }
        }
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            records[lane.request.slot as usize].validate_vector()?;
            let Ok(request) = self.request(lane.request) else {
                continue;
            };
            if matches!(
                kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
                    | GraphKind::AudioEncode
            ) {
                let record = &records[lane.request.slot as usize];
                if !(1..=3).contains(&record.status)
                    || record.generation != lane.request.generation as i64
                    || record.submission_sequence != fence.0 as i64
                    || (record.status != 3
                        && (record.consumed_tokens != request.consumed_tokens as i64
                            || record.generated_tokens != request.generated_tokens as i64
                            || record.token_id != -1
                            || record.vector.as_ref().is_some_and(|v| v.emitted_count != 0)))
                {
                    return Err(
                        "state-transfer completion is inactive or has mismatched generation, sequence or counters".into(),
                    );
                }
                continue;
            }
            let record = &records[lane.request.slot as usize];
            if let Some(survival) = survival {
                let observed = if matches!(kind, GraphKind::Speculative) && record.status != 3 {
                    let vector = record.vector.as_ref().ok_or("speculative survival requires a completion vector")?;
                    let offered = vector.offered_drafts as usize;
                    if vector.emitted_count > vector.accepted_drafts { offered }
                    else { vector.accepted_drafts as usize }
                } else { 0 };
                if survival[lane.request.slot as usize].iter().enumerate()
                    .any(|(depth, p)| (*p != -1.0) != (depth < observed)) {
                    return Err("speculative survival does not match the observed logical prefix".into());
                }
            }
            let emitted = record.generated_tokens - request.generated_tokens as i64;
            let width = if matches!(kind, GraphKind::Speculative) {
                step.token_capacity as i64
            } else {
                1
            };
            if let Some(vector) = record.vector.as_ref() {
                if (matches!(kind, GraphKind::Speculative)
                    && !valid_spec_width(vector.verification_width))
                    || (request.error_code.is_none()
                        && (vector.emitted_count != emitted
                            || (matches!(kind, GraphKind::Speculative)
                                && record.consumed_tokens - request.consumed_tokens as i64
                                    != emitted)))
                {
                    return Err("token vector does not match committed request progress".into());
                }
            } else if matches!(kind, GraphKind::Speculative) {
                return Err("speculative completion requires a token vector".into());
            }
            if record.generation != lane.request.generation as i64
                || record.submission_sequence != fence.0 as i64
                || !(1..=3).contains(&record.status)
                || record.consumed_tokens < request.consumed_tokens as i64
                || record.consumed_tokens as u64 > lane.start_position + lane.tokens as u64
                || record.generated_tokens < request.generated_tokens as i64
                || (request.error_code.is_none()
                    && (record.generated_tokens > request.generated_tokens as i64 + width
                        || (kind == GraphKind::Decode
                            && record.status != 3
                            && record.consumed_tokens - request.consumed_tokens as i64 != emitted)
                        || (matches!(kind, GraphKind::Decode | GraphKind::Speculative)
                            && (record.consumed_tokens - request.consumed_tokens as i64
                                > lane.tokens as i64
                                || record.generated_tokens - request.generated_tokens as i64
                                    > lane.tokens as i64))))
                || record.generated_tokens > request.max_new_tokens as i64
                || (record.status == 1
                    && !matches!(kind, GraphKind::Speculative)
                    && record.consumed_tokens as u64 != lane.start_position + lane.tokens as u64)
                || (record.status == 1
                    && request.error_code.is_none()
                    && matches!(
                        kind,
                        GraphKind::Decode
                            | GraphKind::Speculative
                            | GraphKind::Resume
                    )
                    && record.generated_tokens == request.generated_tokens as i64)
                || (record.status == 1
                    && request.error_code.is_none()
                    && matches!(
                        request.phase,
                        RequestPhase::Finishing | RequestPhase::Snapshot
                    ))
                || (record.generated_tokens > request.generated_tokens as i64
                    && u32::try_from(record.token_id).is_err())
            {
                return Err(
                    "completion counters, generation or token do not match the live request".into(),
                );
            }
        }
        let allow_queued_spec_probe = step.step.kind == GraphKind::Speculative;
        self.refresh
            .validate_completion_for(step.origin, timing, allow_queued_spec_probe)?;
        let removed = self.submissions.remove(&fence).unwrap();
        let participants = removed.participants;
        let SubmissionPayload::Text(submission) = removed.payload else {
            unreachable!("validated text submission");
        };
        self.refresh.complete(submission.origin, timing);
        self.observe_execution(&submission.step, timing);
        if submission.cold_seed_prefill
            && !self.costs.has_measured_prefill_peer(submission.step.kind)
        {
            self.costs.arm_cold_seed_backoff(submission.step.kind);
        }
        let step = submission.step;
        let now_ns = self.now_ns;
        // One population update per round: this path for host estimates, `observe_packed_forecasts` for GPU confidence.
        let gpu_confidence = self.gpu_confidence();
        let host_population = !gpu_confidence;
        let collect_calibration = confidence.is_some() && gpu_confidence;
        let mut population = Vec::new();
        let mut calibration = Vec::new();
        let mut useful_tokens = [0u64; REQUEST_LANES];
        let mut generated = Vec::new();
        let mut boundaries = Vec::new();
        let mut captures = Vec::new();
        let mut window_snapshots = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            let record = &records[lane.request.slot as usize];
            if matches!(
                kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
                    | GraphKind::AudioEncode
            ) {
                let Ok(request) = self.request_mut(lane.request) else {
                    continue;
                };
                let was_terminal_cleanup =
                    kind == GraphKind::Snapshot && policy::terminal_cleanup(request);
                request.pending -= 1;
                if record.status == 3 || request.error_code.is_some() {
                    if record.status == 3 {
                        request.error_code.get_or_insert(record.error_code);
                    }
                    request.terminal_snapshot_ready = false;
                    request.phase = RequestPhase::Finishing;
                    if self.snapshot_discovery == Some(lane.request) {
                        self.snapshot_discovery = None;
                    }
                } else if kind == GraphKind::Snapshot {
                    let is_boundary = request.boundary_capture.is_some();
                    if is_boundary {
                        boundaries.push(lane.request);
                    } else {
                        request.terminal_snapshot_ready = true;
                        request.phase = RequestPhase::Finishing;
                        self.stats.checkpoint_endpoint_captures += 1;
                    }
                    if self.snapshot_discovery == Some(lane.request) {
                        self.snapshot_discovery = None;
                    }
                } else {
                    if kind == GraphKind::Vision {
                        request.vision_patches.pop_front();
                    }
                    if kind == GraphKind::AudioEncode {
                        request.audio_encode_pending = false;
                    }
                    if kind == GraphKind::Restore && request.window_restore {
                        request.window_restore = false;
                        if request.conditioned_windows.len() == 1 {
                            window_snapshots.extend(request.window_snapshot.take());
                        }
                    }
                    request.phase = request.prompt_phase();
                }
                if was_terminal_cleanup {
                    self.costs.clear_cold_seed_backoff();
                }
                continue;
            }
            let (finished, prefill, output, preserve_first_output_wait) =
                match self.request(lane.request) {
                    Ok(request) => {
                        let errored = record.status == 3 || request.error_code.is_some();
                        let finished = errored
                            || ((record.status >= 2
                                || record.generated_tokens == request.max_new_tokens as i64)
                                && record.consumed_tokens >= request.prompt_tokens as i64);
                        let prefill = if !errored && kind.is_prefill() {
                            record.consumed_tokens as u64 - request.consumed_tokens
                        } else {
                            0
                        };
                        let output = if !errored {
                            (record.generated_tokens - request.generated_tokens as i64) as u32
                        } else {
                            0
                        };
                        let preserve = self.preserves_first_output_wait(
                            kind, request, record, finished, prefill, output,
                        );
                        (finished, prefill, output, preserve)
                    }
                    Err(_) => continue,
                };
            let request = self.request_mut(lane.request).unwrap();
            request.pending -= 1;
            if record.status == 3 {
                request.error_code.get_or_insert(record.error_code);
            }
            if matches!(kind, GraphKind::Speculative) && request.error_code.is_none() {
                let vector = record.vector.as_ref().unwrap();
                let offered = vector.offered_drafts as usize;
                let survival = survival.map(|rows| rows[lane.request.slot as usize].as_slice());
                request.acceptance.observe(
                    record.generated_tokens as u32,
                    offered,
                    vector.accepted_drafts as usize,
                    vector.emitted_count > vector.accepted_drafts,
                    survival,
                );
                // The population and GPU confidence calibration learn from the exact
                // offered, determined prefix outcomes that update the request's profile.
                if host_population || collect_calibration {
                    let mut row_population = Vec::new();
                    for (depth, realized) in speculation::observed_prefixes(
                        offered,
                        vector.accepted_drafts as usize,
                        vector.emitted_count > vector.accepted_drafts,
                        survival,
                    ) {
                        if host_population {
                            row_population.push((depth, realized));
                        }
                        if collect_calibration {
                            calibration.push((row, depth, realized));
                        }
                    }
                    if !row_population.is_empty() {
                        population.push(row_population);
                    }
                }
            }
            if request.error_code.is_none() {
                request
                    .accounting
                    .credit(prefill, output, now_ns, preserve_first_output_wait);
                useful_tokens[lane.request.slot as usize] = prefill + u64::from(output);
                if kind == GraphKind::TerminalPrefill {
                    request.deferred_prefill = false;
                }
                request.consumed_tokens = record.consumed_tokens as u64;
                if record.generated_tokens > request.generated_tokens as i64 {
                    request.accounting.pending_publication_fence = Some(fence);
                    let count = (record.generated_tokens - request.generated_tokens as i64) as usize;
                    for index in 0..count {
                        let token = record
                            .vector
                            .as_ref()
                            .map_or(record.token_id, |v| v.tokens[index])
                            as u32;
                        request.history.append(&[token], &[])?;
                        request.tokens.push(token);
                        request.generated_tokens += 1;
                        generated.push(GeneratedToken {
                            request: lane.request,
                            token,
                            finished: finished && index + 1 == count,
                        });
                    }
                }
            }
            request.phase = if finished {
                if request.consumed_tokens > request.prefix_tokens
                    && request.error_code.is_none()
                    && !request.deferred_prefill
                {
                    RequestPhase::Snapshot
                } else {
                    RequestPhase::Finishing
                }
            } else if request.consumed_tokens < request.prompt_tokens as u64 {
                RequestPhase::Prefill
            } else if request.generated_tokens == 0 {
                RequestPhase::Resume
            } else {
                RequestPhase::Decode
            };
            if request.phase == RequestPhase::Snapshot {
                request.accounting.terminal_since_ns.get_or_insert(now_ns);
            }
            if kind.is_prefill() && request.error_code.is_none() {
                let endpoint = request.consumed_tokens;
                if !finished
                    && request.conditioned_windows.len() > 1
                    && request.vision_patches.is_empty()
                    && request.conditioned_windows.front().is_some_and(|window| endpoint as usize == window.prefill_end)
                {
                    captures.push((
                        lane.request,
                        Some(BoundaryKind::ConditionedWindow),
                        endpoint,
                        RequestPhase::Restore,
                    ));
                    continue;
                }
                if !finished && request.consumed_tokens < request.prompt_tokens as u64 {
                    request.phase = request.prompt_phase();
                }
                if !request.deferred_prefill
                    && let Some(capture) = request.checkpoint_capture
                    && capture.fence == fence
                    && capture.endpoint == endpoint
                {
                    let kind = if endpoint == request.prompt_tokens as u64 { BoundaryKind::Prompt } else { BoundaryKind::Message };
                    captures.push((lane.request, Some(kind), endpoint, request.phase));
                }
            }
            if request.phase == RequestPhase::Snapshot
                && request.pending == 0
                && request.terminal_snapshot.is_none()
                && captures.last().is_none_or(|c| c.0 != lane.request)
            {
                captures.push((lane.request, None, request.consumed_tokens, RequestPhase::Finishing));
            }
            if request.pending == 0 {
                request.scheduled_consumed = request.consumed_tokens;
            }
        }
        for row_population in population {
            self.forecasts.observe_population_row(&row_population);
        }
        if let Some(confidence) = confidence {
            self.observe_packed_forecasts(&step, records, confidence, &calibration);
        }
        for lane in &step.lanes {
            let pending = self.pending_token_ceiling(lane.request) as u64;
            if let Ok(request) = self.request_mut(lane.request) {
                request.scheduled_consumed = request.consumed_tokens.saturating_add(pending);
            }
        }
        self.advance_retirement(fence)?;
        for snapshot in window_snapshots {
            self.release_snapshot(snapshot);
        }
        for handle in boundaries {
            self.publish_boundary(handle)?;
        }
        self.credit_checkpoint_decode(&step, &useful_tokens, &generated, timing);
        for (handle, kind, endpoint, resume) in captures {
            if matches!(resume, RequestPhase::Snapshot | RequestPhase::Finishing) {
                let request = self.request_mut(handle)?;
                if request.pending == 0 {
                    let unused = std::mem::take(&mut request.reserved_pages);
                    self.extend_free_pages(unused);
                }
            }
            let armed = if matches!(kind, Some(BoundaryKind::ConditionedWindow)) { None }
                else { self.request_mut(handle)?.checkpoint_capture.take() };
            let snapshot = if matches!(kind, Some(BoundaryKind::ConditionedWindow)) {
                self.request(handle)?.window_snapshot
            } else if let Some(capture) = armed {
                if self.checkpoint_copy_allowed(handle, capture)? {
                    let is_unconditional = Self::is_unconditional_checkpoint_copy(
                        self.request(handle)?,
                        capture,
                    );
                    let measured_copy_ns = self.costs.measured_duration(GraphKind::Snapshot, 1);
                    if !is_unconditional && measured_copy_ns.is_none() {
                        self.snapshot_discovery = Some(handle);
                    }
                    let copy_ns = if !is_unconditional && capture.copy_ns == 0 {
                        measured_copy_ns.unwrap_or(0)
                    } else {
                        capture.copy_ns
                    };
                    let request = self.request_mut(handle)?;
                    if copy_ns > capture.copy_ns {
                        request.checkpoints.reserve_copy(copy_ns - capture.copy_ns);
                    }
                    request.checkpoint_copy_ns = copy_ns;
                    Some(capture.snapshot)
                } else {
                    self.request_mut(handle)?.checkpoints.refund_copy(capture.copy_ns);
                    self.release_snapshot(capture.snapshot);
                    None
                }
            } else if kind.is_none() { self.allocate_terminal_capture(handle)? } else { None };
            let request = self.request_mut(handle)?;
            if let Some(snapshot) = snapshot {
                if let Some(kind) = kind {
                    match kind {
                        BoundaryKind::Message => request.message_snapshot = Some(snapshot),
                        BoundaryKind::Prompt => request.prompt_snapshot = Some(snapshot),
                        BoundaryKind::ConditionedWindow => {}
                    }
                    request.boundary_capture = Some(BoundaryCapture {
                        kind,
                        snapshot,
                        consumed_tokens: endpoint,
                        resume,
                        role: armed.map_or(RetentionRole::Endpoint, |capture| capture.role),
                    });
                } else {
                    request.terminal_snapshot = Some(snapshot);
                }
                request.phase = RequestPhase::Snapshot;
                // A capture whose resume retires the request starts terminal retirement; mid-request
                // boundary captures resume generation and must leave the start time at EOS.
                if matches!(resume, RequestPhase::Snapshot | RequestPhase::Finishing) {
                    request.accounting.terminal_since_ns.get_or_insert(now_ns);
                }
            } else if request.phase == RequestPhase::Snapshot {
                request.phase = RequestPhase::Finishing;
            }
        }
        for lane in &step.lanes {
            let release = self.request_mut(lane.request).ok().and_then(|request| {
                let capture = request.checkpoint_capture?;
                if capture.fence > fence {
                    return None;
                }
                request.checkpoint_capture = None;
                request.checkpoints.refund_copy(capture.copy_ns);
                Some(capture)
            });
            if let Some(capture) = release { self.release_snapshot(capture.snapshot); }
        }
        self.observe_service(fence, &participants, &useful_tokens, timing);
        self.refill_reservations()?;
        Ok(generated)
    }

    fn publish_boundary(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        let capture = request.boundary_capture.ok_or("missing boundary capture")?;
        if matches!(capture.kind, BoundaryKind::ConditionedWindow) {
            let request = self.request_mut(handle)?;
            request.boundary_capture = None;
            request.window_snapshot_ready = true;
            request.phase = RequestPhase::Restore;
            return Ok(());
        }
        let pages = capture.consumed_tokens as usize / self.capabilities.page_tokens
            - request.prefix_tokens as usize / self.capabilities.page_tokens;
        let proposal = Publication {
            parent: request.prefix,
            consumed_tokens: capture.consumed_tokens,
            tail_pages: request.private_pages[..pages].to_vec(),
            snapshot: StateSnapshot {
                id: capture.snapshot,
                consumed_tokens: capture.consumed_tokens,
            },
            ready_after: request.last_use,
        };
        let history = request.history.clone();
        let cost = self.checkpoint_cost(
            capture.snapshot,
            request.prefix_tokens,
            capture.consumed_tokens,
            None,
        );
        let preserve_boundary = capture.role == RetentionRole::Anchor
            && request.preserve_message_anchor
            && capture.consumed_tokens < request.prompt_tokens as u64;
        let result = self.cache.publish_with_retention_and_cost(
            &history,
            &proposal,
            capture.role,
            request.checkpoints.demand_epoch,
            true,
            cost,
        )?;
        if preserve_boundary {
            self.cache.preserve_boundary(result.id())?;
        }
        if let PublishResult::Created { id, ready } = result {
            if !ready {
                return Err("completed boundary copy was not GPU-ready".into());
            }
            self.record_publication(id);
            self.cache.pin(id)?;
            if let Some(parent) = self.request(handle)?.prefix {
                self.cache.unpin(parent)?;
            }
            let request = self.request_mut(handle)?;
            request
                .shared_pages
                .extend(request.private_pages.drain(..pages));
            request.prefix = Some(id);
            request.prefix_tokens = capture.consumed_tokens;
            request.prefix_snapshot = Some(capture.snapshot);
            self.stats.snapshot_publications += 1;
            self.bump_prefix_topology();
        } else {
            if let PublishResult::Existing { id, ready: true } = result {
                self.reoffer_publication(id);
            }
            self.release_snapshot(capture.snapshot);
            if let PublishResult::Existing { id, ready: true } = result
                && matches!(capture.resume, RequestPhase::Snapshot | RequestPhase::Finishing)
            {
                self.cache.pin(id)?;
                if let Some(parent) = self.request(handle)?.prefix { self.cache.unpin(parent)?; }
                let snapshot = self.cache.checkpoint(id)?.snapshot();
                let shared_pages = self.cache.page_chain(id)?;
                let request = self.request_mut(handle)?;
                request.prefix = Some(id);
                request.prefix_tokens = capture.consumed_tokens;
                request.prefix_snapshot = Some(snapshot);
                request.shared_pages = shared_pages;
                self.bump_prefix_topology();
            }
        }
        match capture.role {
            RetentionRole::Anchor => self.stats.checkpoint_anchor_captures += 1,
            RetentionRole::Message => self.stats.checkpoint_message_captures += 1,
            RetentionRole::Endpoint => self.stats.checkpoint_endpoint_captures += 1,
        }
        match capture.kind {
            BoundaryKind::Message => self.stats.message_checkpoints += 1,
            BoundaryKind::Prompt => self.stats.prompt_checkpoints += 1,
            BoundaryKind::ConditionedWindow => unreachable!(),
        }
        let request = self.request_mut(handle)?;
        match capture.kind {
            BoundaryKind::Message => request.message_snapshot = None,
            BoundaryKind::Prompt => request.prompt_snapshot = None,
            BoundaryKind::ConditionedWindow => unreachable!(),
        }
        request.boundary_capture = None;
        request.phase = if capture.resume == RequestPhase::Snapshot {
            RequestPhase::Finishing
        } else {
            capture.resume
        };
        Ok(())
    }

    pub(super) fn advance_retirement(&mut self, fence: Fence) -> Result<()> {
        let update = self.cache.advance_completed(fence)?;
        self.apply_completion(update);
        self.completed = fence;
        let mut waiting = Vec::new();
        for retired in std::mem::take(&mut self.retired) {
            if retired.through <= fence {
                if let Some(slot) = retired.image_slot {
                    self.free_image_slots.insert(slot);
                }
                if let Some(slot) = retired.audio_slot {
                    self.free_audio_slots.insert(slot);
                }
                self.extend_free_pages(retired.pages);
                for snapshot in retired.snapshots.into_iter().flatten() {
                    self.release_snapshot(snapshot);
                }
                self.slots[retired.slot].retiring = false;
            } else {
                waiting.push(retired);
            }
        }
        self.retired = waiting;
        self.reclaim_retired_diffusion_slots(fence);
        Ok(())
    }

    fn reclaim_retired_diffusion_slots(&mut self, fence: Fence) {
        let rgb_owner_slot = self
            .diffusion
            .as_ref()
            .and_then(|diff| diff.rgb_buf_owner.map(|owner| owner.slot));
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if let Some(ret) = &slot.retiring_diffusion
                && ret.through <= fence
                && rgb_owner_slot != Some(index)
            {
                if let Some(image_slot) = slot
                    .retiring_diffusion
                    .take()
                    .and_then(|retired| retired.image_slot)
                {
                    self.free_image_slots.insert(image_slot);
                }
            }
        }
    }

    fn ensure_grammar_mode_mutable(
        &self,
        handle: RequestHandle,
        allow_inbound: bool,
        message: &'static str,
    ) -> Result<()> {
        let request = self.request(handle)?;
        let phase_blocked = request.phase == RequestPhase::Finishing
            || (!allow_inbound && request.phase == RequestPhase::Inbound)
            || (request.phase == RequestPhase::Snapshot && request.boundary_capture.is_none());
        if request.pending != 0 || phase_blocked {
            return Err(message.into());
        }
        Ok(())
    }

    /// Toggles device-side grammar enforcement for an active request with no pending GPU work.
    pub fn set_grammar_constrained(
        &mut self,
        handle: RequestHandle,
        constrained: bool,
    ) -> Result<()> {
        self.ensure_grammar_mode_mutable(
            handle,
            false,
            "grammar constraint mode requires a live request with no pending GPU work",
        )?;
        self.request_mut(handle)?.grammar_constrained = constrained;
        Ok(())
    }

    /// Selects whether a grammar-constrained request uses asynchronous mid-graph delivery.
    pub fn set_grammar_async(
        &mut self,
        handle: RequestHandle,
        async_enabled: bool,
    ) -> Result<()> {
        self.ensure_grammar_mode_mutable(
            handle,
            true,
            "grammar delivery mode requires a live request with no pending GPU work",
        )?;
        self.request_mut(handle)?.async_grammar = async_enabled;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_async_grammar_graphs_for_test(&mut self, graphs: Vec<GraphGeometry>) {
        self.capabilities.async_grammar_graphs = graphs;
    }

    #[cfg(test)]
    pub(crate) fn requires_sync_grammar_for_test(
        &self,
        handle: RequestHandle,
        geometry: GraphGeometry,
    ) -> Result<bool> {
        Ok(self.requires_sync_grammar(self.request(handle)?, geometry))
    }

    /// Transitions a live request with no pending GPU work to terminal checkpoint publication
    /// so the runtime can park and readmit it without discarding KV or recurrent state.
    pub fn finish_for_park(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending != 0 || request.phase == RequestPhase::Inbound {
            return Err(
                "finishing for park requires a live request with no pending GPU work".into(),
            );
        }
        if let Some(capture) = request.boundary_capture
            && matches!(capture.kind, BoundaryKind::ConditionedWindow)
        {
            return Err("cannot park during a conditioned-window boundary capture".into());
        }
        let now_ns = self.now_ns;
        let phase = request.phase;
        let has_boundary = request.boundary_capture.is_some();
        let has_terminal = request.terminal_snapshot.is_some();
        match phase {
            RequestPhase::Finishing => Ok(()),
            RequestPhase::Snapshot if has_boundary => {
                let request = self.request_mut(handle)?;
                request.boundary_capture.as_mut().unwrap().resume = RequestPhase::Finishing;
                request.accounting.terminal_since_ns.get_or_insert(now_ns);
                Ok(())
            }
            RequestPhase::Snapshot if has_terminal => Ok(()),
            _ => self.finish_early(handle, false),
        }
    }

    /// Cancels scheduling immediately; resources remain reserved through last GPU use.
    pub fn cancel(&mut self, handle: RequestHandle) -> Result<()> {
        self.retire(handle, false).map(|_| ())
    }

    /// Publishes an immutable terminal snapshot after all writes have completed.
    pub fn finish(&mut self, handle: RequestHandle) -> Result<Option<CheckpointId>> {
        let request = self.request(handle)?;
        if request.phase != RequestPhase::Finishing || request.last_use > self.completed {
            return Err("terminal checkpoint publication requires a finished request and completed GPU writes".into());
        }
        self.retire(handle, true)
    }

    /// Releases live ownership after the executor confirms both streams drained.
    /// Unconfirmed shutdown leaves every live resource and pending fence intact.
    /// Inbound tickets are dropped with their resources; the host store has
    /// drained its transfers before this point.
    pub fn release_after_shutdown(&mut self, shutdown: &Shutdown) -> Result<()> {
        if !shutdown.drained {
            return Err("cannot release request resources before confirmed CUDA drain".into());
        }
        for ticket in std::mem::take(&mut self.tickets).into_values() {
            self.fail_ticket(ticket)?;
        }
        let handles: Vec<_> = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref().map(|request| request.handle))
            .collect();
        for handle in handles {
            self.cancel(handle)?;
        }
        if let Some(diff) = &mut self.diffusion {
            diff.frame_owner = [None; 2];
            diff.rgb_buf_owner = None;
        }
        for slot in &mut self.slots {
            if let Some(image_slot) = slot.diffusion.take().and_then(|req| req.image_slot) {
                self.free_image_slots.insert(image_slot);
            }
            if let Some(image_slot) = slot
                .retiring_diffusion
                .take()
                .and_then(|ret| ret.image_slot)
            {
                self.free_image_slots.insert(image_slot);
            }
        }
        self.submissions.clear();
        self.refresh.abort();
        self.advance_retirement(self.submitted)
    }

    fn retire(&mut self, handle: RequestHandle, publish: bool) -> Result<Option<CheckpointId>> {
        if self.snapshot_discovery == Some(handle) {
            self.snapshot_discovery = None;
        }
        if self.request(handle)?.phase == RequestPhase::Inbound {
            for ticket in self.tickets.values_mut() {
                ticket.waiters.retain(|(waiter, _)| *waiter != handle);
            }
        }
        let request = self.request(handle)?;
        let publication = (publish && request.terminal_snapshot_ready).then(|| Publication {
            parent: request.prefix,
            consumed_tokens: request.consumed_tokens,
            tail_pages: request.private_pages[..(request.consumed_tokens as usize
                / self.capabilities.page_tokens
                - request.prefix_tokens as usize / self.capabilities.page_tokens)]
                .to_vec(),
            snapshot: StateSnapshot {
                id: request
                    .terminal_snapshot
                    .expect("completed terminal snapshot owns a destination"),
                consumed_tokens: request.consumed_tokens,
            },
            ready_after: request.last_use,
        });
        let refresh_recency = !request.preempted
            && request.error_code.is_none()
            && (publish || request.consumed_tokens > request.admission_reused_tokens
                || request.generated_tokens > 0);
        let prefix = request.prefix;
        let prefix_tokens = request.prefix_tokens;
        let consumed_tokens = request.consumed_tokens;
        let result = match &publication {
            Some(proposal) => {
                let history = request.history.clone();
                let cost = self.checkpoint_cost(
                    proposal.snapshot.id,
                    prefix_tokens,
                    consumed_tokens,
                    None,
                );
                Some(self.cache.publish_with_retention_and_cost(
                    &history,
                    proposal,
                    RetentionRole::Endpoint,
                    request.checkpoints.demand_epoch,
                    true,
                    cost,
                )?)
            }
            None => None,
        };
        // Completed work is conversation activity, including a client stop after progress.
        // Preemption and cancellation before inference must not advance cache recency.
        if refresh_recency && let Some(id) = result.map(PublishResult::id).or(prefix) {
            let epoch = self.cache.new_use_epoch()?;
            self.cache.touch(id, epoch)?;
            // Duplicate publication can retain a different parent than the request's prefix.
            let parent = if result.is_some() {
                self.cache.checkpoint(id)?.parent()
            } else {
                None
            };
            if let Some(parent) = parent {
                self.cache.touch(parent, epoch)?;
            }
            if self.track_publications {
                if let Some(parent) = parent {
                    self.reused.push(self.cache.checkpoint(parent)?.prefix());
                }
                self.reused.push(self.cache.checkpoint(id)?.prefix());
            }
        }
        let mut request = self.slots[handle.slot as usize].request.take().unwrap();
        if request.prefix.is_some() || request.phase == RequestPhase::Inbound {
            self.bump_prefix_topology();
        }
        if let Some(guard) = request.anchor_guard.take() { self.release_snapshot(guard); }
        let mut snapshot = request.terminal_snapshot;
        if matches!(result, Some(PublishResult::Created { .. })) {
            if let Some(PublishResult::Created { ready: true, .. }) = result {
                self.stats.snapshot_publications += 1;
            }
            request
                .private_pages
                .drain(..publication.as_ref().unwrap().tail_pages.len());
            snapshot = None;
        }
        if let Some(prefix) = request.prefix {
            if !publish || request.error_code.is_some() {
                self.record_publication(prefix);
            }
            self.cache.unpin(prefix)?;
        }
        if request.preempted
            && let Some(
                PublishResult::Created { id, ready: true }
                | PublishResult::Existing { id, ready: true },
            ) = result
        {
            self.record_publication(id);
        }
        self.slots[handle.slot as usize].retiring = true;
        request.private_pages.extend(request.reserved_pages);
        self.retired.push(RetiredRequest {
            image_slot: request.image_slot,
            audio_slot: request.audio_slot,
            pages: request.private_pages,
            snapshots: [
                snapshot,
                request.message_snapshot,
                request.prompt_snapshot,
                request.window_snapshot,
                request.checkpoint_capture.map(|capture| capture.snapshot),
            ],
            slot: handle.slot as usize,
            through: request.last_use,
        });
        self.advance_retirement(self.completed)?;
        self.refill_reservations()?;
        Ok(result.map(PublishResult::id).or(request.prefix))
    }
}

mod cache_memory;

#[cfg(test)]
mod boundary_tests;
#[cfg(test)]
mod checkpoint_lifecycle_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod policy_tests;

#[cfg(test)]
mod vision_window_tests;

#[cfg(test)]
mod kv_migration_lifecycle_tests;
#[cfg(test)]
mod lifecycle_tests;
#[cfg(test)]
mod reclaimed_masking_lifecycle_tests;

#[cfg(test)]
mod speculative_lifecycle_tests;

#[cfg(test)]
mod tail_balance_tests {
    use super::*;
    use crate::execution::{ExecutionTiming, GraphDescriptor};
    use crate::model::VisionCapabilities;

    fn make_ds41_scheduler(
        prefill_caps: &[usize],
        terminal_caps: &[usize],
        chunk_size: usize,
        max_seq: usize,
    ) -> RequestScheduler {
        let pages = (max_seq / 128 + 64) as u32;
        let limits = SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: max_seq,
            prefill_chunk_size: chunk_size,
            pages,
            snapshots: 16,
        };
        let caps = SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 129_280,
            page_tokens: 128,
            vision: VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: Vec::new(),
            async_grammar_graphs: Vec::new(),
            speculative_allocations: Vec::new(),
            state_rows_per_request: None,
            core_parameters: Vec::new(),
        };
        let mut sched = RequestScheduler::new([0x41; 32], limits, caps).unwrap();
        sched.prefill_graphs(prefill_caps).unwrap();
        if !terminal_caps.is_empty() {
            sched.terminal_prefill_graphs(terminal_caps).unwrap();
        }
        let mk_graph = |name: String, kind: GraphKind, token_capacity: usize, ns: u64| GraphDescriptor {
            confidence_width: 0,
            draft_tokens: 0,
            name,
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 0,
            batch_capacity: 1,
            token_capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: ns,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
            grammar_delivery: false,
        };
        let mut graphs = vec![
            mk_graph("init_b1".into(), GraphKind::Init, 1, 100_000),
            mk_graph("decode_b1".into(), GraphKind::Decode, 1, 5_000_000),
            mk_graph("resume_b1".into(), GraphKind::Resume, 1, 500_000),
            mk_graph("snapshot_b1".into(), GraphKind::Snapshot, 1, 500_000),
        ];
        for &cap in prefill_caps {
            graphs.push(mk_graph(
                format!("prefill_{cap}"),
                GraphKind::Prefill,
                cap,
                5_000_000 + (cap as u64) * 5_000,
            ));
        }
        for &cap in terminal_caps {
            graphs.push(mk_graph(
                format!("terminal_prefill_{cap}"),
                GraphKind::TerminalPrefill,
                cap,
                10_000_000 + (cap as u64) * 6_000,
            ));
        }
        sched.measured_graph_durations(&graphs).unwrap();
        sched
    }

    fn run_all_prefill_chunks(
        sched: &mut RequestScheduler,
        handle: RequestHandle,
        prompt_len: usize,
    ) -> Vec<(GraphKind, usize, usize, u64)> {
        let mut fence = 1u64;
        let mut chunks = Vec::new();
        loop {
            let plan = sched.plan().expect("expected schedulable step");
            let kind = plan.kind;
            let cap = plan.token_capacity;
            let lane = plan.lanes[0].clone();
            sched.commit(&plan, Fence(fence)).unwrap();
            let dur = plan.estimated_duration_ns().max(100_000);
            let mut timing = ExecutionTiming::default();
            timing.gpu_ns[0] = Some(dur);
            let mut records = vec![CompletionRecord::default(); 8];
            match kind {
                GraphKind::Init => {
                    records[handle.slot as usize] = CompletionRecord {
                        generation: handle.generation as i64,
                        submission_sequence: fence as i64,
                        status: 1,
                        token_id: -1,
                        ..Default::default()
                    };
                    sched.complete(Fence(fence), &records, timing).unwrap();
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    chunks.push((kind, cap, lane.tokens, lane.start_position));
                    let new_consumed = lane.start_position + lane.tokens as u64;
                    let is_done = new_consumed as usize >= prompt_len;
                    records[handle.slot as usize] = CompletionRecord {
                        generation: handle.generation as i64,
                        submission_sequence: fence as i64,
                        status: 1,
                        consumed_tokens: new_consumed as i64,
                        generated_tokens: i64::from(is_done),
                        token_id: if is_done { 42 } else { -1 },
                        ..Default::default()
                    };
                    sched.complete(Fence(fence), &records, timing).unwrap();
                    if is_done {
                        break;
                    }
                }
                other => panic!("unexpected graph kind during prefill: {other:?}"),
            }
            fence += 1;
        }
        chunks
    }

    #[test]
    fn balances_128k_ds41_penultimate_chunk_to_12288_plus_8192_page_aligned() {
        let ds41_caps = [
            128, 256, 512, 768, 1536, 2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360,
            18432,
        ];
        let ds41_term = [2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360, 18432];
        let mut sched = make_ds41_scheduler(&ds41_caps, &ds41_term, 18_432, 131_072 + 128);
        assert_eq!(sched.terminal_prefill_window(), 1536);
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: true,
                ..PolicyConfig::default()
            })
            .unwrap();

        let prompt_len = 131_072usize; // 6 * 18432 + 20480
        let handle = sched
            .admit(RequestSpec {
                prompt: vec![7; prompt_len],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let chunks = run_all_prefill_chunks(&mut sched, handle, prompt_len);
        assert_eq!(chunks.len(), 8);
        for &(kind, cap, work, start) in &chunks[..6] {
            assert_eq!((kind, cap, work), (GraphKind::Prefill, 18_432, 18_432));
            assert_eq!(start % 128, 0);
        }
        // Penultimate chunk: 20480 balanced -> 12288 (0 padding, 128-aligned, non-terminal)
        assert_eq!(chunks[6], (GraphKind::Prefill, 12_288, 12_288, 110_592));
        assert_eq!((chunks[6].3 as usize + chunks[6].2) % 128, 0);
        // Final chunk: 8192 in 8448 TerminalPrefill bucket
        assert_eq!(chunks[7], (GraphKind::TerminalPrefill, 8_448, 8_192, 122_880));
        let total: usize = chunks.iter().map(|c| c.2).sum();
        assert_eq!(total, prompt_len);
    }

    #[test]
    fn disabling_tail_balance_restores_unbalanced_18432_plus_2048_split() {
        let ds41_caps = [
            128, 256, 512, 768, 1536, 2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360,
            18432,
        ];
        let ds41_term = [2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360, 18432];
        let mut sched = make_ds41_scheduler(&ds41_caps, &ds41_term, 18_432, 131_072 + 128);
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: false,
                ..PolicyConfig::default()
            })
            .unwrap();

        let prompt_len = 131_072usize;
        let handle = sched
            .admit(RequestSpec {
                prompt: vec![7; prompt_len],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let chunks = run_all_prefill_chunks(&mut sched, handle, prompt_len);
        assert_eq!(chunks.len(), 8);
        assert_eq!(chunks[6].2, 18_432);
        assert_eq!(chunks[7].2, 2_048);
    }

    #[test]
    fn non_tiny_tail_at_or_above_4096_is_not_rebalanced() {
        let ds41_caps = [
            128, 256, 512, 768, 1536, 2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360,
            18432,
        ];
        let ds41_term = [2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360, 18432];
        let mut sched = make_ds41_scheduler(&ds41_caps, &ds41_term, 18_432, 32_768);
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: true,
                ..PolicyConfig::default()
            })
            .unwrap();

        // remaining = 18432 + 4096 = 22528 -> tail == 4096 (not < 4096), keep 18432 + 4096
        let prompt_len = 18_432 + 4_096;
        let handle = sched
            .admit(RequestSpec {
                prompt: vec![9; prompt_len],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let chunks = run_all_prefill_chunks(&mut sched, handle, prompt_len);
        assert_eq!(chunks[0], (GraphKind::Prefill, 18_432, 18_432, 0));
        let total: usize = chunks.iter().map(|c| c.2).sum();
        assert_eq!(total, prompt_len);
    }

    #[test]
    fn dense_prefill_capacities_18432_splits_20480_evenly_into_10240_plus_10240() {
        let caps = [
            256usize, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432,
        ];
        let mut sched = make_ds41_scheduler(&caps, &[], 18_432, 32_768);
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: true,
                ..PolicyConfig::default()
            })
            .unwrap();

        let prompt_len = 20_480usize;
        let handle = sched
            .admit(RequestSpec {
                prompt: vec![3; prompt_len],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let chunks = run_all_prefill_chunks(&mut sched, handle, prompt_len);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], (GraphKind::Prefill, 10_240, 10_240, 0));
        assert_eq!(chunks[1], (GraphKind::Prefill, 10_240, 10_240, 10_240));
    }

    #[test]
    fn respects_atomic_prefill_spans_and_does_not_split_span() {
        let ds41_caps = [
            128, 256, 512, 768, 1536, 2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360,
            18432,
        ];
        let ds41_term = [2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360, 18432];
        let mut sched = make_ds41_scheduler(&ds41_caps, &ds41_term, 18_432, 32_768);
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: true,
                ..PolicyConfig::default()
            })
            .unwrap();

        let prompt_len = 20_480usize;
        let handle = sched
            .admit(RequestSpec {
                prompt: vec![5; prompt_len],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        // Span covering 12288 and 15360 forces fallback to 18432 instead of splitting the span.
        sched.set_prefill_spans(handle, &[12_000..16_000]).unwrap();
        let chunks = run_all_prefill_chunks(&mut sched, handle, prompt_len);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].2, 18_432);
        assert_eq!(chunks[1].2, 2_048);
    }

    #[test]
    fn pipelined_spec_probes_and_snapshot_chaining() {
        // Verify RefreshState::validate_completion_for accepts queued GPU timing for pipelined
        // Speculative probes while still rejecting queued wall-only timing.
        let refresh = refresh::RefreshState::default();
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(6_000_000);
        let queued_gpu = ExecutionTiming {
            gpu_ns,
            wall_ns: 12_000_000,
            queued: true,
            ..Default::default()
        };
        let queued_wall_only = ExecutionTiming {
            wall_ns: 12_000_000,
            queued: true,
            ..Default::default()
        };
        assert!(
            refresh
                .validate_completion_for(
                    PlanOrigin::RefreshStart(cost::Key {
                        drafts: 5,
                        kind: GraphKind::Speculative,
                        batch: 16,
                        tokens: 6,
                        prefill: 0,
                        packed: 64,
                    }),
                    queued_gpu,
                    true,
                )
                .is_ok()
        );
        assert!(
            refresh
                .validate_completion_for(PlanOrigin::AcceptanceStart(5_000_000), queued_gpu, true)
                .is_ok()
        );
        assert!(
            refresh
                .validate_completion_for(
                    PlanOrigin::AcceptanceStart(5_000_000),
                    queued_wall_only,
                    true,
                )
                .is_err()
        );
        assert!(
            refresh
                .validate_completion_for(PlanOrigin::AcceptanceStart(5_000_000), queued_gpu, false)
                .is_err()
        );

        // Verify slot-disjoint Snapshot chains behind an in-flight Decode frame, while
        // slot-overlapping Snapshot still requires an empty queue.
        let mut sched = make_ds41_scheduler(&[64, 128], &[], 128, 2048);
        let req_a = sched
            .admit(RequestSpec {
                prompt: vec![1; 64],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let req_b = sched
            .admit(RequestSpec {
                prompt: vec![2; 64],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let mut seq = 1u64;
        for h in [req_a, req_b] {
            for _ in 0..4 {
                if sched.request(h).unwrap().phase == RequestPhase::Decode {
                    break;
                }
                let p = sched.plan().unwrap();
                let f = Fence(seq);
                seq += 1;
                sched.commit(&p, f).unwrap();
                let mut recs = vec![CompletionRecord::default(); 64];
                for lane in &p.lanes {
                    let live = sched.request(lane.request).unwrap();
                    let state_transfer = matches!(
                        p.kind,
                        GraphKind::Init | GraphKind::Snapshot | GraphKind::Restore
                    );
                    let next_consumed = if state_transfer {
                        live.consumed_tokens
                    } else {
                        live.consumed_tokens + lane.tokens as u64
                    };
                    let next_gen = if p.kind == GraphKind::Prefill
                        && next_consumed >= live.prompt_tokens as u64
                    {
                        1
                    } else {
                        live.generated_tokens
                    };
                    recs[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f.0 as i64,
                        status: 1,
                        consumed_tokens: next_consumed as i64,
                        generated_tokens: next_gen as i64,
                        token_id: if state_transfer { -1 } else { 42 },
                        error_code: 0,
                        vector: None,
                        ..CompletionRecord::default()
                    };
                }
                sched
                    .complete(
                        f,
                        &recs,
                        ExecutionTiming {
                            gpu_ns,
                            wall_ns: 1_000_000,
                            ..Default::default()
                        },
                    )
                    .unwrap();
            }
        }
        let dec_a = ScheduledPlan {
            owner: Arc::clone(&sched.plan_owner),
            step: ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Decode,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: req_a,
                    start_position: sched.request(req_a).unwrap().consumed_tokens,
                    tokens: 1,
                }],
                requires_feedback: false,
            },
            epochs: vec![sched.request(req_a).unwrap().epoch],
            checkpoint_plans: Vec::new(),
            estimated_duration_ns: 1_000_000,
            rate: ValueRate::new(1_000_000, 0.0, 0.0),
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            origin: PlanOrigin::Ordinary,
            selected_cost: SelectedCost::default(),
            cold_seed_prefill: false,
        };
        let f_dec = Fence(seq);
        sched.commit(&dec_a, f_dec).unwrap();

        let snap_b = ScheduledPlan {
            owner: Arc::clone(&sched.plan_owner),
            step: ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Snapshot,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: req_b,
                    start_position: sched.request(req_b).unwrap().consumed_tokens,
                    tokens: 0,
                }],
                requires_feedback: true,
            },
            epochs: vec![sched.request(req_b).unwrap().epoch],
            checkpoint_plans: Vec::new(),
            estimated_duration_ns: 500_000,
            rate: ValueRate::new(500_000, 0.0, 0.0),
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            origin: PlanOrigin::Ordinary,
            selected_cost: SelectedCost::default(),
            cold_seed_prefill: false,
        };
        assert!(sched.plan_requires_feedback(&snap_b));
        assert!(
            !sched.plan_requires_empty_queue(&snap_b),
            "slot-disjoint Snapshot may chain behind an in-flight Decode"
        );

        let snap_a = ScheduledPlan {
            owner: Arc::clone(&sched.plan_owner),
            step: ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Snapshot,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: req_a,
                    start_position: sched.request(req_a).unwrap().consumed_tokens,
                    tokens: 0,
                }],
                requires_feedback: true,
            },
            epochs: vec![sched.request(req_a).unwrap().epoch],
            checkpoint_plans: Vec::new(),
            estimated_duration_ns: 500_000,
            rate: ValueRate::new(500_000, 0.0, 0.0),
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            origin: PlanOrigin::Ordinary,
            selected_cost: SelectedCost::default(),
            cold_seed_prefill: false,
        };
        assert!(
            sched.plan_requires_empty_queue(&snap_a),
            "slot-overlapping Snapshot must require an empty queue"
        );
    }

    #[test]
    fn tail_balance_never_replaces_measured_chunk_with_unmeasured_candidate() {
        let caps = [
            256usize, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432,
        ];
        let mut sched = make_ds41_scheduler(&caps, &[], 18_432, 32_768);
        // Leave every intermediate balanced capacity unmeasured (0 ns), measuring only 18432 & 2048.
        sched.costs = cost::ActionCosts::prepared(
            &caps
                .iter()
                .map(|&c| GraphDescriptor {
                    name: format!("p{c}"),
                    kind: GraphKind::Prefill,
                    sampling_mode: crate::execution::SamplingMode::General,
                    confidence_width: 0,
                    draft_tokens: 0,
                    handle: c,
                    batch_capacity: 1,
                    token_capacity: c,
                    packed_token_capacity: 0,
                    prefill_capacity: 0,
                    estimated_duration_ns: 0,
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                    output_bindings: Vec::new(),
                    grammar_delivery: false,
                })
                .chain([
                    GraphDescriptor {
                        name: "init".into(),
                        kind: GraphKind::Init,
                        sampling_mode: crate::execution::SamplingMode::General,
                        confidence_width: 0,
                        draft_tokens: 0,
                        handle: 1,
                        batch_capacity: 1,
                        token_capacity: 1,
                        packed_token_capacity: 0,
                        prefill_capacity: 0,
                        estimated_duration_ns: 0,
                        input_bindings: vec![],
                        tuned_bindings: vec![],
                        output_bindings: Vec::new(),
                        grammar_delivery: false,
                    },
                    GraphDescriptor {
                        name: "decode".into(),
                        kind: GraphKind::Decode,
                        sampling_mode: crate::execution::SamplingMode::General,
                        confidence_width: 0,
                        draft_tokens: 0,
                        handle: 2,
                        batch_capacity: 1,
                        token_capacity: 1,
                        packed_token_capacity: 0,
                        prefill_capacity: 0,
                        estimated_duration_ns: 0,
                        input_bindings: vec![],
                        tuned_bindings: vec![],
                        output_bindings: Vec::new(),
                        grammar_delivery: false,
                    },
                ])
                .collect::<Vec<_>>(),
            1,
        )
        .unwrap();
        let make_step = |kind, cap| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        sched.costs.set_measured(&make_step(GraphKind::Init, 1), 100_000);
        sched.costs.set_measured(&make_step(GraphKind::Decode, 1), 100_000);
        sched.costs.set_measured(&make_step(GraphKind::Prefill, 18_432), 18_000_000);
        sched.costs.set_measured(&make_step(GraphKind::Prefill, 2_048), 4_000_000);
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: true,
                ..PolicyConfig::default()
            })
            .unwrap();
        let handle = sched
            .admit(RequestSpec {
                prompt: vec![3; 20_480],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let init_plan = sched.plan().unwrap();
        assert_eq!(init_plan.kind, GraphKind::Init);
        sched.commit(&init_plan, Fence(1)).unwrap();
        let mut recs = vec![CompletionRecord::default(); 64];
        recs[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 1,
            status: 1,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            ..CompletionRecord::default()
        };
        sched.complete(Fence(1), &recs, ExecutionTiming::default()).unwrap();

        let next = sched.plan().unwrap();
        assert_eq!(next.kind, GraphKind::Prefill);
        assert_eq!(next.token_capacity, 18_432, "must not replace measured 18432 chunk with unmeasured candidate");
        assert_eq!(next.origin, PlanOrigin::Ordinary);
        assert!(next.estimated_duration_ns > 0);
    }

    #[test]
    fn partial_terminal_catalog_preserves_catalog_derived_window_above_128() {
        // Normative TERMINAL_PREFILL contract: tail-protection window is the largest non-terminal
        // PREFILL capacity without a hardcoded cap, and deferred_prefill clears only on
        // TerminalPrefill.
        let mut sched = make_ds41_scheduler(&[128, 256, 512, 1024], &[1024], 1024, 4096);
        assert_eq!(sched.terminal_prefill_window(), 512);
        let h_short = sched
            .admit(RequestSpec {
                prompt: vec![7; 768],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        sched.slots[h_short.slot as usize]
            .request
            .as_mut()
            .unwrap()
            .deferred_prefill = true;
        let req_short = sched.request(h_short).unwrap();
        assert_eq!(
            sched.resolve_prefill_kind_from(req_short, 0, 256, 256, None),
            GraphKind::TerminalPrefill,
            "non-terminal capacity 256 must be excluded while deferred_prefill is set"
        );
        assert_eq!(
            sched.resolve_prefill_kind_from(req_short, 0, 512, 512, None),
            GraphKind::TerminalPrefill,
            "non-terminal capacity 512 must be excluded while deferred_prefill is set"
        );
        assert!(sched.prefill_requires_terminal_completion_from(req_short, 0, None));
        assert!(sched.prefill_must_complete_terminally_from(req_short, 0, None));

        // Tail protection for a 1280-token prompt: 1024 leaves 256 <= 512, requiring TerminalPrefill.
        let h_tail = sched
            .admit(RequestSpec {
                prompt: vec![9; 1280],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let req_tail = sched.request(h_tail).unwrap();
        assert_eq!(
            sched.resolve_prefill_kind_from(req_tail, 0, 1024, 1024, None),
            GraphKind::TerminalPrefill,
            "chunk leaving 256 <= 512 must use TerminalPrefill to preserve tail protection"
        );
    }

    #[test]
    fn plan_omni_applies_opt_in_prefill_tail_balance_for_text_winner() {
        let caps = [
            256usize, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432,
        ];
        let catalog = diffusion::DiffusionCatalog {
            max_active: 8,
            state_rows: 8,
            state_rows_per_request: 1,
            resolutions: vec![diffusion::DiffusionResolution {
                width: 512,
                height: 512,
                output_kind: diffusion::DiffusionOutputKind::Image { channels: 3 },
                patch_tokens: 1024,
            }],
            output_buffers: vec!["image".into()],
            audio_outputs: vec![None],
            image_variant_count: 1,
            min_steps: 1,
            max_steps: 16,
            default_steps: 4,
            default_resolution: 0,
            default_video_resolution: None,
            encode_graphs: vec![diffusion::DiffusionGraphEntry {
                graph_index: 100,
                kind: GraphKind::DiffusionEncode,
                profile: 512,
                batch_capacity: 1,
                token_capacity: 512,
                output_width: 0,
                output_height: 0,
                has_output_bindings: false,
            }],
            denoise_graphs: vec![diffusion::DiffusionGraphEntry {
                graph_index: 101,
                kind: GraphKind::DiffusionDenoise,
                profile: 1024,
                batch_capacity: 1,
                token_capacity: 1024,
                output_width: 0,
                output_height: 0,
                has_output_bindings: false,
            }],
            decode_graphs: vec![diffusion::DiffusionGraphEntry {
                graph_index: 102,
                kind: GraphKind::DiffusionDecode,
                profile: 0,
                batch_capacity: 1,
                token_capacity: 1024,
                output_width: 512,
                output_height: 512,
                has_output_bindings: true,
            }],
            supports_vision: false,
            vision: VisionCapabilities::disabled(),
            vision_graphs: Vec::new(),
        };
        let mut diff_policy = diffusion::DiffusionPolicyConfig::throughput();
        diff_policy.job_value = 1.0;
        let mut sched = make_ds41_scheduler(&caps, &[], 18_432, 32_768)
            .with_diffusion(catalog.clone(), diff_policy)
            .unwrap();
        sched
            .configure_policy(PolicyConfig {
                prefill_tail_balance: true,
                ..PolicyConfig::default()
            })
            .unwrap();
        // Give slow diffusion costs so text prefill wins `arbitrate_unified` inside `plan_omni`.
        sched.set_measured_diffusion_cost(catalog.encode_graphs[0].cost_key(), 10_000_000_000);
        sched.set_measured_diffusion_cost(catalog.denoise_graphs[0].cost_key(), 10_000_000_000);
        sched.set_measured_diffusion_cost(catalog.decode_graphs[0].cost_key(), 10_000_000_000);

        let text_handle = sched
            .admit(RequestSpec {
                prompt: vec![3; 20_480],
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        // Complete Init for the text request first.
        let init_plan = sched.plan().unwrap();
        assert_eq!(init_plan.kind, GraphKind::Init);
        sched.commit(&init_plan, Fence(1)).unwrap();
        let mut recs = vec![CompletionRecord::default(); 8];
        recs[text_handle.slot as usize] = CompletionRecord {
            generation: text_handle.generation as i64,
            submission_sequence: 1,
            status: 1,
            token_id: -1,
            ..CompletionRecord::default()
        };
        sched
            .complete(Fence(1), &recs, ExecutionTiming::default())
            .unwrap();
        // Admit a concurrent diffusion request so `plan_unified` routes through `plan_omni`.
        let _diff_handle = sched
            .admit_diffusion(diffusion::DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 4,
                vision_patches: Vec::new(),
            })
            .unwrap();
        let UnifiedPlan::Text(plan) = sched.plan_unified().expect("omni must schedule text") else {
            panic!("expected text prefill to win omni arbitration");
        };
        assert_eq!(
            (
                plan.step.kind,
                plan.step.token_capacity,
                plan.step.lanes[0].tokens,
            ),
            (GraphKind::Prefill, 10_240, 10_240),
            "plan_omni must apply opt-in prefill_tail_balance identically to plan()"
        );
    }
}
