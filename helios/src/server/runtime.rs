/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    collections::{HashMap, HashSet, VecDeque, hash_map::Entry},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};

use tokio::sync::{mpsc as async_mpsc, oneshot};

#[cfg(all(feature = "runtime-core", target_os = "linux"))]
mod cost_cache;

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    cache::ConditioningEvent,
    execution::{ExecutionManifest, GraphKind, RankExecutor, SamplingMode},
    model::{ModelConfig, SamplingParameters},
    scheduler::{
        RequestHandle, RequestPhase, RequestScheduler, RequestSpec, ScheduledPlan, ScheduledStep,
    },
    server::metrics::FinishReason,
};

#[derive(Clone)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Sorted token counts of exact rendered message prefixes.
    pub message_boundaries: Vec<usize>,
    pub data: crate::model::PromptData,
    pub conditioned_inputs: Vec<crate::frontend::images::PreparedImageInput>,
    pub conditioning: Vec<ConditioningEvent>,
    pub sampling: SamplingParameters,
    pub core_parameters: crate::model::CoreParameters,
    pub max_new_tokens: u32,
    pub reasoning_cut: Option<ReasoningCut>,
    pub stop_sequences: Vec<Vec<u32>>,
    pub stop_strings: Vec<String>,
    pub grammar: Option<crate::grammar::RequestGrammar>,
    /// Lazy O(1) TMLv0 frame-protocol guard for unconstrained TMLv0 requests.
    pub(crate) tml_guard: Option<crate::output::tml::TmlFrameGuard>,
    /// Generate through end-of-sequence tokens until the output limit, as vLLM's `ignore_eos`.
    pub ignore_eos: bool,
    /// Optional namespace key isolating prefix-cache reuse between requests, as vLLM's `cache_salt`.
    pub cache_salt: Option<String>,
    pub logprobs: bool,
    pub logprob_token_ids: Vec<u32>,
    pub prompt_logprobs: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction`.
    pub preserve_message_anchor: bool,
    /// Defer splitting an observed ephemeral-tail anchor on cached continuations when the
    /// split overhead exceeds the newly added prefix's marginal prefill duration.
    pub defer_uneconomical_anchor: bool,
}

#[derive(Clone)]
pub struct ReasoningCut {
    /// Forced token sequence emitted when reasoning is still open at the cap
    /// (the contract's close token, optionally followed by silent text-frame
    /// opener control tokens such as TMLv0 `<|message_model|><|content_text|>`).
    pub close: Vec<u32>,
    /// Output tokens available after the budget pass.
    pub after: u32,
    pub output: Option<crate::output::OutputConfig>,
}

const SPEECH_CACHE_SALT_PREFIX: &str = "flare-speech-v1:";
const RAW_CACHE_SALT_ESCAPE_PREFIX: &str = "flare-raw-v1:";

fn fanout_prompt_hash(incoming: &Incoming) -> u64 {
    use std::hash::{Hash, Hasher};
    let prompt = &incoming.prompt;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    prompt.tokens.hash(&mut hasher);
    prompt.conditioning.len().hash(&mut hasher);
    for event in &prompt.conditioning {
        event.position.hash(&mut hasher);
        event.identity.hash(&mut hasher);
    }
    prompt.core_parameters.len().hash(&mut hasher);
    for (name, value) in &prompt.core_parameters {
        name.hash(&mut hasher);
        let bits = if *value == 0.0 {
            0.0f32.to_bits()
        } else {
            value.to_bits()
        };
        bits.hash(&mut hasher);
    }
    incoming.effective_cache_salt().hash(&mut hasher);
    hasher.finish()
}

impl Prompt {
    pub(crate) fn cache_salt(&self) -> Option<&str> {
        self.cache_salt.as_deref().filter(|s| !s.is_empty())
    }

    /// Precomputes an owned, namespace-separated cache salt when speech
    /// conditioning fields are set or when a raw caller `cache_salt` collides
    /// with a reserved namespace prefix. Returns `None` for ordinary non-speech
    /// prompts so `Incoming::effective_cache_salt` borrows `self.cache_salt`
    /// without allocating.
    pub(crate) fn derive_cache_salt(&self) -> Option<String> {
        if self.data.language_index.is_none() && self.data.audio_reference.is_none() {
            return self
                .cache_salt()
                .filter(|salt| {
                    salt.starts_with(SPEECH_CACHE_SALT_PREFIX)
                        || salt.starts_with(RAW_CACHE_SALT_ESCAPE_PREFIX)
                })
                .map(|salt| format!("{RAW_CACHE_SALT_ESCAPE_PREFIX}{salt}"));
        }
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(b"flare.speech.prefix.v1\0");
        match self.cache_salt() {
            Some(salt) => {
                hasher.update([1u8]);
                hasher.update((salt.len() as u64).to_le_bytes());
                hasher.update(salt.as_bytes());
            }
            None => hasher.update([0u8]),
        }
        match self.data.language_index {
            Some(lang) => {
                hasher.update([1u8]);
                hasher.update(lang.to_le_bytes());
            }
            None => hasher.update([0u8]),
        }
        match &self.data.audio_reference {
            Some(audio) => {
                hasher.update([1u8]);
                hasher.update(audio.sample_rate.to_le_bytes());
                hasher.update([audio.channels]);
                hasher.update((audio.samples_per_channel as u64).to_le_bytes());
                hasher.update((audio.planar.len() as u64).to_le_bytes());
                let mut chunk = [0u8; 4096];
                for samples in audio.planar.chunks(chunk.len() / 4) {
                    let mut offset = 0usize;
                    for &sample in samples {
                        let bits = if sample == 0.0 {
                            0.0f32.to_bits()
                        } else if sample.is_nan() {
                            f32::NAN.to_bits()
                        } else {
                            sample.to_bits()
                        };
                        chunk[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
                        offset += 4;
                    }
                    hasher.update(&chunk[..offset]);
                }
            }
            None => hasher.update([0u8]),
        }
        let digest = hasher.finalize();
        let mut out = String::with_capacity(SPEECH_CACHE_SALT_PREFIX.len() + 64);
        out.push_str(SPEECH_CACHE_SALT_PREFIX);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{byte:02x}");
        }
        Some(out)
    }

    #[cfg(test)]
    pub(crate) fn effective_cache_salt(&self) -> Option<std::borrow::Cow<'_, str>> {
        match self.derive_cache_salt() {
            Some(derived) => Some(std::borrow::Cow::Owned(derived)),
            None => self.cache_salt().map(std::borrow::Cow::Borrowed),
        }
    }

    fn output_event_capacity(
        &self,
        minimum: usize,
        observed: bool,
        audio_output: bool,
    ) -> Result<usize> {
        // Each generated token produces at most one presentation event and one
        // optional observation. A reasoning cut's forced tokens are part of `after`.
        // Prompt-score chunks cover disjoint, nonempty ranges of the original prompt.
        // Autoregressive audio cores can additionally emit one `AudioChunk` per
        // audio-producing step (including terminal prefill / resume and every
        // generated token step).
        let tokens = u64::from(self.max_new_tokens)
            + u64::from(self.reasoning_cut.as_ref().map_or(0, |cut| cut.after));
        let token_count = usize::try_from(tokens).ok();
        let audio_events = if audio_output {
            token_count
                .and_then(|t| t.checked_add(self.tokens.len()))
                .and_then(|t| t.checked_add(1))
        } else {
            Some(0)
        };
        let events = token_count
            .and_then(|tokens| tokens.checked_mul(if observed { 2 } else { 1 }))
            .and_then(|events| audio_events.and_then(|audio| events.checked_add(audio)))
            .and_then(|events| {
                events.checked_add(if self.prompt_logprobs { self.tokens.len() } else { 0 })
            })
            // Text-stop flush, terminal completion, and the first failure.
            .and_then(|events| events.checked_add(3))
            .map(|events| events.max(minimum))
            .filter(|events| *events <= tokio::sync::Semaphore::MAX_PERMITS)
            .ok_or_else(|| {
                Error::admission(AdmissionError::Invalid, "output event budget is too large")
            })?;
        Ok(events)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestTimings {
    pub first_step_ns: Option<u64>,
    pub first_token_ns: Option<u64>,
    pub last_token_ns: Option<u64>,
    pub offered_drafts: u64,
    pub accepted_drafts: u64,
}

#[derive(Clone, Debug)]
pub enum GenerationEvent {
    Token(u32),
    LogprobToken(crate::execution::TokenLogprobs),
    Protocol(Vec<crate::output::Piece>),
    AudioChunk {
        sample_rate: u32,
        channels: u8,
        planar: Vec<f32>,
    },
    PromptLogprobs { start: usize, tokens: Vec<u32>, values: Vec<Option<crate::execution::PromptLogprobs>> },
    ObservedToken {
        token: u32,
        timestamp_ns: Option<u64>,
    },
    Finished {
        prompt_tokens: usize,
        generated_tokens: u32,
        reused_prompt_tokens: u64,
        reason: &'static str,
        termination: crate::output::Termination,
        stop_sequence: Option<String>,
    },
    AdmissionRejected(Error),
    Error(Error),
}

const OUTCOME_PENDING: u8 = 0;
const OUTCOME_GENERATED: u8 = 1;
const OUTCOME_READER_DROPPED: u8 = 2;
const OUTCOME_COMPLETED: u8 = 3;
const OUTCOME_CANCELLED: u8 = 4;
const OUTCOME_FAILED: u8 = 5;

struct StagedCompletion {
    arrival_ns: u64,
    record: super::metrics::RequestRecord,
    completed: super::metrics::CompletedRequest,
}

struct DeliveryState {
    outcome: AtomicU8,
    completion: OnceLock<(RequestTimings, FinishReason)>,
    /// Completion histogram payload staged until the single CAS transition that
    /// increments `metrics.completed`, and dropped on failure or cancellation.
    staged: Mutex<Option<StagedCompletion>>,
}

/// Atomic outcome state shared between the model worker (`Incoming`) and the
/// response consumer (`Generation`). Each request increments at most one of
/// `completed`, `cancelled`, or `failed` without decrementing counters.
#[derive(Clone)]
struct RequestOutcome {
    state: Arc<DeliveryState>,
    metrics: Arc<super::metrics::Metrics>,
    /// When true, normal worker completion parks in `OUTCOME_GENERATED` until
    /// the response consumer confirms output processing succeeded, rejects
    /// output as failed, or drops the reader.
    defer_completion: bool,
}

impl RequestOutcome {
    fn new(metrics: Arc<super::metrics::Metrics>, defer_completion: bool) -> Self {
        Self {
            state: Arc::new(DeliveryState {
                outcome: AtomicU8::new(OUTCOME_PENDING),
                completion: OnceLock::new(),
                staged: Mutex::new(None),
            }),
            metrics,
            defer_completion,
        }
    }

    fn transition(
        &self,
        next: impl Fn(u8) -> Option<(u8, Option<FinishReason>)>,
    ) -> Option<u8> {
        let mut current = self.state.outcome.load(Ordering::Acquire);
        while let Some((target, reason)) = next(current) {
            match self.state.outcome.compare_exchange_weak(
                current,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if let Some(reason) = reason {
                        self.metrics.finish_request(reason);
                    }
                    return Some(target);
                }
                Err(actual) => current = actual,
            }
        }
        None
    }

    fn flush_staged(&self) {
        if !self.defer_completion {
            return;
        }
        if let Some(staged) = self
            .state
            .staged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            self.metrics
                .request_completed(staged.arrival_ns, &staged.record, staged.completed);
        }
    }

    fn drop_staged(&self) {
        if !self.defer_completion {
            return;
        }
        self.state
            .staged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }

    #[cfg(test)]
    fn record_generated(&self, reason: FinishReason) {
        self.record_generated_with(reason, None);
    }

    fn record_generated_with(&self, reason: FinishReason, mut completion: Option<StagedCompletion>) {
        if self.defer_completion {
            *self
                .state
                .staged
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = completion.take();
        }
        match self.transition(|current| match current {
            OUTCOME_PENDING if self.defer_completion => Some((OUTCOME_GENERATED, None)),
            OUTCOME_READER_DROPPED if self.defer_completion => {
                Some((OUTCOME_CANCELLED, Some(FinishReason::Abort)))
            }
            OUTCOME_PENDING | OUTCOME_READER_DROPPED => Some((OUTCOME_COMPLETED, Some(reason))),
            _ => None,
        }) {
            Some(OUTCOME_COMPLETED) => {
                if let Some(staged) = completion {
                    self.metrics.request_completed(
                        staged.arrival_ns,
                        &staged.record,
                        staged.completed,
                    );
                }
            }
            Some(OUTCOME_GENERATED) => {}
            _ => {
                if self.defer_completion {
                    self.drop_staged();
                }
            }
        }
    }

    fn record_completed(&self, reason: FinishReason) {
        if self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_GENERATED => Some((OUTCOME_COMPLETED, Some(reason))),
            _ => None,
        }) == Some(OUTCOME_COMPLETED)
        {
            self.flush_staged();
        }
    }

    fn record_cancelled(&self) {
        if self
            .transition(|current| match current {
                OUTCOME_PENDING | OUTCOME_READER_DROPPED => {
                    Some((OUTCOME_CANCELLED, Some(FinishReason::Abort)))
                }
                _ => None,
            })
            .is_some()
        {
            self.drop_staged();
        }
    }

    fn record_failed(&self) {
        if self
            .transition(|current| match current {
                OUTCOME_PENDING | OUTCOME_GENERATED | OUTCOME_READER_DROPPED => {
                    Some((OUTCOME_FAILED, Some(FinishReason::Error)))
                }
                _ => None,
            })
            .is_some()
        {
            self.drop_staged();
        }
    }

    fn on_reader_drop(&self) {
        if self.transition(|current| match current {
            OUTCOME_PENDING => Some((OUTCOME_READER_DROPPED, None)),
            // Deferred consumers confirm validated delivery explicitly;
            // dropping in `OUTCOME_GENERATED` means the response was
            // aborted or disconnected before validation.
            OUTCOME_GENERATED => Some((OUTCOME_CANCELLED, Some(FinishReason::Abort))),
            _ => None,
        }) == Some(OUTCOME_CANCELLED)
        {
            self.drop_staged();
        }
    }
}

pub struct Generation {
    pub events: async_mpsc::Receiver<GenerationEvent>,
    // Finished responses still consume host admission capacity until their reader
    // releases them. GPU request slots and cache pages have a separate lifetime.
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    admission: oneshot::Receiver<Result<()>>,
    admission_resolved: bool,
    /// Completes before stop matching or decoding can hide the first token,
    /// carrying the request's finalized reused prompt token count.
    first_token: Option<oneshot::Receiver<Result<u64>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    pub(super) enqueue_ns: Option<u64>,
}

/// A buffered group starts consuming output after one choice is admitted;
/// other choices may still be waiting for model capacity.
pub(super) async fn await_admission(generations: &mut [Generation]) -> Result<()> {
    use std::{future::Future, pin::Pin, task::Poll};
    std::future::poll_fn(|cx| {
        let mut admitted = generations.is_empty();
        for generation in generations.iter_mut() {
            if let Some(error) = generation
                .failure
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                return Poll::Ready(Err(error));
            }
            if !generation.admission_resolved {
                match Pin::new(&mut generation.admission).poll(cx) {
                    Poll::Ready(Ok(Ok(()))) => {
                        generation.admission_resolved = true;
                        admitted = true;
                    }
                    Poll::Ready(Ok(Err(error))) => {
                        generation.admission_resolved = true;
                        return Poll::Ready(Err(error));
                    }
                    Poll::Ready(Err(_)) => {
                        generation.admission_resolved = true;
                        return Poll::Ready(Err(generation.failure()));
                    }
                    Poll::Pending => {}
                }
            }
        }
        if admitted {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

impl Generation {
    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Scoring consumers validate the native output without a protocol encoder.
    pub(super) fn complete_output(&self) {
        let &(_, reason) = self
            .outcome
            .state
            .completion
            .get()
            .expect("validated worker completion");
        self.outcome.record_completed(reason);
    }

    pub(super) fn complete_response(&self, termination: crate::output::Termination, tool_calls: bool) {
        let reason = if tool_calls {
            FinishReason::ToolCalls
        } else {
            termination.into()
        };
        self.outcome.record_completed(reason);
    }

    pub(super) fn fail_output(&self) {
        // Record failure before signalling cancellation so the worker cannot
        // classify the aborted request as cancelled.
        self.outcome.record_failed();
        self.cancel();
    }

    /// Polls worker admission without consuming output events and without
    /// re-polling a resolved oneshot receiver.
    pub(super) fn poll_admitted(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<bool> {
        use std::{future::Future, pin::Pin, task::Poll};
        if self.admission_resolved {
            return Poll::Ready(false);
        }
        match Pin::new(&mut self.admission).poll(cx) {
            Poll::Ready(result) => {
                self.admission_resolved = true;
                Poll::Ready(matches!(result, Ok(Ok(()))))
            }
            Poll::Pending => Poll::Pending,
        }
    }

    pub(super) async fn wait_for_first_token_with_admission<F>(
        &mut self,
        mut on_admitted: F,
    ) -> Result<u64>
    where
        F: FnMut(),
    {
        use std::{future::Future, pin::Pin, task::Poll};
        let mut receiver = self.first_token.take();
        std::future::poll_fn(|cx| {
            if matches!(self.poll_admitted(cx), Poll::Ready(true)) {
                on_admitted();
            }
            match receiver.as_mut() {
                Some(rx) => match Pin::new(rx).poll(cx) {
                    Poll::Ready(result) => {
                        receiver = None;
                        if matches!(self.poll_admitted(cx), Poll::Ready(true)) {
                            on_admitted();
                        }
                        Poll::Ready(result.unwrap_or_else(|_| Err(self.failure())))
                    }
                    Poll::Pending => Poll::Pending,
                },
                None => Poll::Ready(Ok(0)),
            }
        })
        .await
    }

    pub(super) fn has_pending_first_token(&self) -> bool {
        self.first_token.is_some()
    }

    pub(super) fn request_timings(&self) -> RequestTimings {
        self.outcome
            .state
            .completion
            .get()
            .map(|c| c.0)
            .unwrap_or_default()
    }

    pub(super) fn take_reused_prompt_tokens(&mut self) -> Option<u64> {
        let receiver = self.first_token.as_mut()?;
        match receiver.try_recv() {
            Ok(Ok(reused)) => {
                self.first_token = None;
                Some(reused)
            }
            Ok(Err(_)) | Err(oneshot::error::TryRecvError::Closed) => {
                self.first_token = None;
                None
            }
            Err(oneshot::error::TryRecvError::Empty) => None,
        }
    }

    pub fn failure(&self) -> Error {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "model worker closed without a terminal completion",
                )
            })
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        self.outcome.on_reader_drop();
        self.cancel();
    }
}

struct Incoming {
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    arrival_ns: u64,
    publications: std::cell::Cell<u64>,
    prompt: Prompt,
    /// Precomputed speech or namespace-escaped prefix-cache salt derived off the
    /// worker thread in `enqueue_many`. `None` falls back to `prompt.cache_salt()`.
    derived_cache_salt: Option<String>,
    events: async_mpsc::Sender<GenerationEvent>,
    admission: Mutex<Option<oneshot::Sender<Result<()>>>>,
    first_token: std::cell::Cell<Option<oneshot::Sender<Result<u64>>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    metrics: Arc<super::metrics::Metrics>,
    observation: Option<bool>,
    // The worker owns these counters across requeues. Publish only the final snapshot.
    timings: std::cell::Cell<RequestTimings>,
    /// Values for the completion histograms; preserved when a preempted request is parked.
    record: super::metrics::RequestRecord,
    /// Consult the host prefix store at admission; cleared after a failed restore.
    host_lookup: bool,
    /// Admitted once already, so the admission counter is not advanced again.
    readmitted: bool,
    prompt_score_end: usize,
    prompt_scored: usize,
    /// Retry admission only after the relevant progress event occurs.
    blocked: Option<AdmissionBlock>,
    /// Pool lookup started on arrival. A ticket that will never be answered is
    /// replaced when next selected for admission; pending tickets survive until
    /// prefill submission.
    /// Cancellation drops the ticket with the `Incoming`.
    pool_lookup: Option<flare_selene::pool::LookupTicket>,
    /// Start of the pending ticket's admission grace period; reset on replacement.
    pool_lookup_started: Option<std::time::Instant>,
    /// Bounds stale-ticket refreshes after GPU prefix eviction to one per admission episode.
    pool_lookup_reissued: bool,
    /// Replaced on readmission and counted once when this request ends.
    host_lookup_outcome: Option<crate::offload::LookupOutcome>,
    pool_plan: Option<crate::scheduler::AdmissionPlan>,
    restore_wait: RestoreWait,
    /// Single-step vocabulary bitmask requested by `prompt.tml_guard` after a
    /// multi-token header/protocol violation. Consumed on the next generated token
    /// so the request immediately returns to unconstrained pipelined decoding.
    one_shot_mask: Option<Vec<i32>>,
    /// Non-empty when this request is the prefill leader for an intra-batch
    /// shared-prompt fan-out group. Cleared once its prompt-end state is ready.
    fanout_leader: Option<u64>,
}

/// Reason an [`Incoming`] request is parked until admission can make progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdmissionBlock {
    /// Waiting on scheduler GPU capacity; wakes when resource counts or completed fence advance.
    Capacity((crate::cache::Fence, usize, usize, usize, usize, usize)),
    /// Waiting on a host-store inbound restore slot; wakes only on `StoreEvent::Fetched`,
    /// restore-wait deadline expiry, or pool-lookup completion.
    StoreInbound,
    /// Waiting for an intra-batch shared-prompt leader to finish prompt preparation
    /// and publish its prompt-end checkpoint before admitting into `Restore`.
    GroupLeader(u64),
    /// Waiting on an asynchronous two-tier VMM KV migration ticket; wakes when the copy event completes.
    KvMigration,
}

impl AdmissionBlock {
    fn is_blocked(self, resources: (crate::cache::Fence, usize, usize, usize, usize, usize)) -> bool {
        match self {
            Self::Capacity(saved) => saved == resources,
            Self::StoreInbound | Self::GroupLeader(_) | Self::KvMigration => true,
        }
    }

    fn is_resource_pressure(self) -> bool {
        matches!(self, Self::Capacity(_) | Self::StoreInbound | Self::KvMigration)
    }
}

enum AsyncKvMigrationStep {
    Proceed { moved: bool },
    Deferred { moved: bool },
}

enum InFlightKvMigration {
    Demotion {
        batch: crate::scheduler::KvPageMigrationBatch,
        priority: crate::offload::OffloadPriority,
    },
    Promotion {
        batch: crate::scheduler::KvPageMigrationBatch,
        hit_leaf: crate::cache::CheckpointId,
    },
}

enum HostAdmission {
    Admitted(RequestHandle, Option<crate::offload::LookupOutcome>),
    DeferredStoreInbound,
}

/// Capacity waiting is charged once per admission episode. Expiry wakes a blocked request
/// once; a failed recompute admission still waits for resources instead of polling lookups.
#[derive(Default)]
struct RestoreWait {
    started: Option<std::time::Instant>,
    retry_at: Option<std::time::Instant>,
}

impl RestoreWait {
    fn defer(&mut self, transfer_seconds: f64, prefill_saved_seconds: f64) -> bool {
        let now = std::time::Instant::now();
        let started = *self.started.get_or_insert(now);
        let waited = now.duration_since(started).as_secs_f64();
        let budget = 0.5 * prefill_saved_seconds - transfer_seconds;
        self.retry_at = None;
        if flare_selene::worth_restore(transfer_seconds + waited, prefill_saved_seconds)
            && let Ok(remaining) = std::time::Duration::try_from_secs_f64(budget - waited)
        {
            self.retry_at = now.checked_add(remaining);
        }
        self.retry_at.is_some()
    }
}

/// Source class for row-only host restores so slow remote or NVMe claims cannot
/// raise the admission floor for fast local DRAM hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RowRestoreSource {
    pooled: bool,
    tier: flare_selene::Tier,
}

fn row_restore_source(hit: &flare_selene::HostHit) -> RowRestoreSource {
    RowRestoreSource {
        pooled: hit.pooled,
        tier: hit.tier,
    }
}

#[derive(Default)]
struct RowRestoreBucket {
    in_flight: usize,
    samples: [f64; 3],
    count: usize,
    next: usize,
    last_median: Option<(f64, std::time::Instant)>,
}

/// Observed end-to-end setup and transfer latency for row-only host restores
/// (`pages == 0`), tracked per source tier and separately from bulk page transfer
/// bandwidth so tiny row-only fetches neither distort bulk bandwidth medians nor
/// let slow remote/NVMe claims raise the admission floor for fast local DRAM hits.
#[derive(Default)]
struct RowRestoreLatency {
    in_flight: HashMap<crate::cache::PrefixKey, (RowRestoreSource, std::time::Instant)>,
    buckets: HashMap<RowRestoreSource, RowRestoreBucket>,
}

impl RowRestoreLatency {
    const RECOVERY_SECONDS: f64 = 10.0;

    fn start(&mut self, key: crate::cache::PrefixKey, source: RowRestoreSource) {
        let now = std::time::Instant::now();
        if let Some((previous, _)) = self.in_flight.insert(key, (source, now))
            && let Some(bucket) = self.buckets.get_mut(&previous)
        {
            bucket.in_flight = bucket.in_flight.saturating_sub(1);
        }
        let bucket = self.buckets.entry(source).or_default();
        bucket.in_flight += 1;
    }

    fn finish(&mut self, key: &crate::cache::PrefixKey, ok: bool) {
        let Some((source, started)) = self.in_flight.remove(key) else {
            return;
        };
        if let Some(bucket) = self.buckets.get_mut(&source) {
            bucket.in_flight = bucket.in_flight.saturating_sub(1);
        }
        if !ok {
            return;
        }
        self.observe(source, started.elapsed().as_secs_f64());
    }

    fn observe(&mut self, source: RowRestoreSource, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let bucket = self.buckets.entry(source).or_default();
        bucket.samples[bucket.next] = seconds;
        bucket.next = (bucket.next + 1) % bucket.samples.len();
        bucket.count = (bucket.count + 1).min(bucket.samples.len());
        let mut ordered = bucket.samples;
        ordered[..bucket.count].sort_by(f64::total_cmp);
        // Lower median on even sample counts (symmetric with Rate's upper median for
        // throughput) so a single slow spike clears on the first fast recovery probe.
        bucket.last_median = Some((ordered[(bucket.count - 1) / 2], std::time::Instant::now()));
    }

    fn estimate_seconds(&self, source: RowRestoreSource) -> f64 {
        let Some(bucket) = self.buckets.get(&source) else {
            return 0.0;
        };
        let Some((median, last)) = bucket.last_median else {
            return 0.0;
        };
        if bucket.in_flight > 0 {
            return median;
        }
        median * 0.5f64.powf(last.elapsed().as_secs_f64() / Self::RECOVERY_SECONDS)
    }
}
impl Drop for Incoming {
    fn drop(&mut self) {
        if let Some(outcome) = self.host_lookup_outcome {
            self.metrics.host_lookup_outcome(outcome);
        }
    }
}

impl Incoming {
    fn record_submission(&self, at_ns: u64) {
        let mut timings = self.timings.get();
        if timings.first_step_ns.is_none() {
            timings.first_step_ns = Some(at_ns);
            self.timings.set(timings);
        }
    }

    fn clear_pre_token_submission(&self) {
        let mut timings = self.timings.get();
        if timings.first_token_ns.is_none() {
            timings.first_step_ns = None;
            self.timings.set(timings);
        }
    }

    fn record_generated(&self, at_ns: u64) {
        let mut timings = self.timings.get();
        timings.first_token_ns.get_or_insert(at_ns);
        timings.last_token_ns = Some(at_ns);
        self.timings.set(timings);
    }

    fn record_drafts(&self, offered: u64, accepted: u64) {
        let mut timings = self.timings.get();
        timings.offered_drafts = timings.offered_drafts.saturating_add(offered);
        timings.accepted_drafts = timings.accepted_drafts.saturating_add(accepted);
        self.timings.set(timings);
    }

    fn effective_cache_salt(&self) -> Option<&str> {
        self.derived_cache_salt
            .as_deref()
            .or_else(|| self.prompt.cache_salt())
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn is_group_follower(&self) -> bool {
        matches!(self.blocked, Some(AdmissionBlock::GroupLeader(_)))
    }

    fn spec(&self) -> RequestSpec {
        RequestSpec {
            message_boundaries: self.prompt.message_boundaries.clone(),
            prompt: self.prompt.tokens.clone(),
            conditioning: self.prompt.conditioning.clone(),
            max_new_tokens: self.prompt.max_new_tokens,
            grammar_constrained: self.one_shot_mask.is_some() || self.prompt.grammar.is_some(),
            prompt_logprobs: self.prompt_scored < self.prompt_score_end,
            growable_output: true,
            preserve_message_anchor: self.prompt.preserve_message_anchor,
        }
    }

    fn clear_pool_lookup(&mut self) {
        self.pool_lookup = None;
        self.pool_lookup_started = None;
        self.pool_lookup_reissued = false;
        self.pool_plan = None;
    }

    fn poll_pool_lookup(&mut self) {
        if self.pool_lookup_started.is_some()
            && self.pool_lookup.as_ref().is_some_and(|ticket| {
                !matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            })
        {
            self.pool_lookup_started = None;
            if !self.is_group_follower() {
                self.blocked = None;
            }
        }
    }

    fn poll_restore_wait(&mut self, now: std::time::Instant) {
        if self.restore_wait.retry_at.is_some_and(|deadline| now >= deadline) {
            self.restore_wait.retry_at = None;
            if !self.is_group_follower() {
                self.blocked = None;
            }
        }
    }

    fn awaits_pool(&self, now: std::time::Instant) -> bool {
        self.pool_lookup.as_ref().is_some_and(|ticket| {
            matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
                && self
                    .pool_lookup_started
                    .is_some_and(|started| now.saturating_duration_since(started) < ticket.grace())
        })
    }

    fn prompt_score_range(&self, start: usize, tokens: usize) -> std::ops::Range<usize> {
        let first = (if start == 0 { 0 } else { start + 1 }).max(self.prompt_scored);
        first..(start + tokens + 1).min(self.prompt_score_end)
    }

    fn finish_cancelled(&self, carried: Carried) {
        let _ = self
            .outcome
            .state
            .completion
            .set((self.timings.get(), FinishReason::Abort));
        self.outcome.record_cancelled();
        self.emit(GenerationEvent::Finished {
            prompt_tokens: carried.prompt_tokens.unwrap_or(self.prompt.tokens.len()),
            generated_tokens: carried.generated_tokens,
            reused_prompt_tokens: carried.reused_prompt_tokens.unwrap_or(0),
            reason: "stop",
            termination: crate::output::Termination::Cancelled,
            stop_sequence: None,
        });
    }

    fn notify_admission(&self, result: Result<()>) {
        if let Some(sender) = self
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = sender.send(result);
        }
    }
    fn fail(&self, error: Error) {
        self.finish_error(error, GenerationEvent::Error);
    }
    fn reject_admission(&self, error: Error) {
        self.finish_error(error, GenerationEvent::AdmissionRejected);
    }
    fn record_cancelled(&self) {
        self.outcome.record_cancelled();
    }
    #[cfg(test)]
    fn emit_finished(&self, event: GenerationEvent) {
        self.emit_finished_inner(event, None);
    }
    fn emit_finished_with(
        &mut self,
        event: GenerationEvent,
        completed: super::metrics::CompletedRequest,
    ) {
        let staged = StagedCompletion {
            arrival_ns: self.arrival_ns,
            record: std::mem::take(&mut self.record),
            completed,
        };
        self.emit_finished_inner(event, Some(staged));
    }
    fn emit_finished_inner(
        &self,
        event: GenerationEvent,
        staged: Option<StagedCompletion>,
    ) {
        if self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            return;
        }
        let GenerationEvent::Finished { termination, .. } = &event else {
            unreachable!("only a terminal completion can finish a generation");
        };
        let reason = FinishReason::from(*termination);
        match self.events.try_reserve() {
            Ok(permit) => {
                // Record worker completion after reserving the channel slot so
                // an event-budget overflow fails instead of marking completed,
                // and before sending so the consumer observes the settled state.
                let _ = self
                    .outcome
                    .state
                    .completion
                    .set((self.timings.get(), reason));
                self.outcome.record_generated_with(reason, staged);
                permit.send(event);
            }
            Err(async_mpsc::error::TrySendError::Closed(())) => {
                self.cancelled.store(true, Ordering::Release);
                // Settles `READER_DROPPED -> CANCELLED` when `defer_completion` is true
                // and preserves `READER_DROPPED -> COMPLETED` for direct `generate`/`generate_many` callers.
                self.outcome.record_generated_with(reason, staged);
            }
            Err(async_mpsc::error::TrySendError::Full(())) => {
                self.event_budget_exceeded();
            }
        }
    }
    fn event_budget_exceeded(&self) {
        // Admission budgets the complete response, so a full queue is a
        // producer invariant violation, not a slow or disconnected reader.
        self.fail(Error::execution(
            ExecutionError::Completion,
            "generation exceeded its output event budget",
        ));
        self.cancelled.store(true, Ordering::Release);
    }
    fn finish_error(&self, error: Error, event: fn(Error) -> GenerationEvent) {
        let mut failure = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if failure.is_some() {
            return;
        }
        *failure = Some(error.clone());
        self.outcome.record_failed();
        self.notify_admission(Err(error.clone()));
        if let Some(sender) = self.first_token.take() {
            let _ = sender.send(Err(error.clone()));
        }
        let _ = self.events.try_send(event(error));
    }
    #[cfg(test)]
    fn emit_token(&self, token: u32) {
        self.emit(GenerationEvent::Token(token));
    }
    fn observe_token(&self, token: u32, reused_prompt_tokens: u64) {
        let _ = self.observe_token_with(token, || Ok(reused_prompt_tokens));
    }
    fn observe_token_with(
        &self,
        token: u32,
        reused_prompt_tokens: impl FnOnce() -> Result<u64>,
    ) -> Result<()> {
        if let Some(sender) = self.first_token.take() {
            let _ = sender.send(Ok(reused_prompt_tokens()?));
        }
        if let Some(timestamps) = self.observation {
            let timestamp_ns = timestamps.then(super::observation::monotonic_ns);
            self.emit(GenerationEvent::ObservedToken {
                token,
                timestamp_ns,
            });
        }
        Ok(())
    }
    fn emit(&self, event: GenerationEvent) {
        let publishes = matches!(
            &event,
            GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_) | GenerationEvent::Protocol(_)
        );
        match self.events.try_send(event) {
            Ok(()) if publishes => {
                self.publications
                    .set(self.publications.get().saturating_add(1));
            }
            Ok(()) => {}
            Err(async_mpsc::error::TrySendError::Closed(_)) => {
                self.cancelled.store(true, Ordering::Release);
            }
            Err(async_mpsc::error::TrySendError::Full(_)) => {
                self.event_budget_exceeded();
            }
        }
    }
}

struct OneShotPark {
    exact_len: usize,
    emitted: u32,
    remaining: u32,
}

fn sampling_graphs_bind_grammar_enabled(config: &ModelConfig) -> bool {
    use crate::model::contract::{GraphOperation, ValueSource};

    let mut saw_sampling = false;
    for graph in &config.contract.graphs {
        if matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
                | GraphOperation::Resume
        ) {
            saw_sampling = true;
            if !graph
                .inputs
                .iter()
                .any(|binding| binding.source == ValueSource::GrammarEnabled)
            {
                return false;
            }
        }
    }
    saw_sampling
}

struct Active<'a> {
    request: RequestHandle,
    incoming: Incoming,
    last_token: Option<u32>,
    next_image: usize,
    selected_images: Vec<crate::frontend::images::PreparedImageInput>,
    prepared_image: Option<crate::frontend::images::ProcessedImages>,
    stops: super::stops::TokenStops,
    text_stops: Option<super::stops::TextStops<'a>>,
    carried: Carried,
    checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    // The client decoder runs on another thread; the worker needs reasoning state at the cut.
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
    pending_one_shot_park: Option<OneShotPark>,
    /// True when this slot's `RequestGrammar` is owned by the asynchronous `flare-grammar` worker.
    async_grammar: bool,
}

/// Output accounting retained across admissions.
#[derive(Clone, Copy, Default)]
struct Carried {
    prompt_tokens: Option<usize>,
    reused_prompt_tokens: Option<u64>,
    generated_tokens: u32,
    /// The request's own sampling seed, from which each continuation's seed derives.
    seed: Option<u64>,
    /// Most recent output publication time carried across preemption/readmission so
    /// readmitted streams do not inherit stale pre-generation arrival age.
    last_output_ns: Option<u64>,
}

/// The sampling seed of a preempted request's continuation after `generated` tokens.
/// Readmission restarts the device's random streams, so the continuation draws from
/// a stream that depends on the seed and the preemption point instead of repeating
/// the first one; the same preemption point gives the same continuation.
fn continuation_seed(seed: u64, generated: u32) -> u64 {
    // SplitMix64 over the seed and the generated-token count.
    let mut value = seed ^ u64::from(generated).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Drops trailing generated tokens (at indices `>= prompt_tokens`) that form an
/// incomplete multi-byte UTF-8 suffix (`Utf8Error::error_len().is_none()`).
/// Valid characters—including a legitimately generated literal U+FFFD—are preserved.
fn trim_incomplete_utf8_tail(
    frontend: &crate::frontend::Frontend,
    tokens: &mut Vec<u32>,
    prompt_tokens: usize,
) {
    if tokens.len() <= prompt_tokens {
        return;
    }
    // A UTF-8 character is at most 4 bytes, so an incomplete suffix spans at most 3 bytes.
    let window_start = tokens.len().saturating_sub(8).max(prompt_tokens);
    let mut raw = Vec::new();
    let mut token_ends = Vec::with_capacity(tokens.len() - window_start);
    for &token in &tokens[window_start..] {
        let Ok(bytes) = frontend.token_bytes(token) else {
            return;
        };
        raw.extend_from_slice(bytes);
        token_ends.push(raw.len());
    }
    let mut pos = 0;
    let mut incomplete_start = None;
    while pos < raw.len() {
        match std::str::from_utf8(&raw[pos..]) {
            Ok(_) => break,
            Err(error) => {
                pos += error.valid_up_to();
                match error.error_len() {
                    Some(len) => pos += len,
                    None => {
                        incomplete_start = Some(pos);
                        break;
                    }
                }
            }
        }
    }
    if let Some(start) = incomplete_start
        && let Some(offset) = token_ends.iter().position(|&end| end > start)
    {
        tokens.truncate(window_start + offset);
    }
}

/// Output state retained across readmission, including non-preemptive continuations.
struct Parked<'a> {
    parked: Option<super::metrics::GaugeGuard<'a>>,
    last_token: Option<u32>,
    stops: super::stops::TokenStops,
    text_stops: Option<super::stops::TextStops<'a>>,
    carried: Carried,
    checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
}

impl Active<'_> {
    fn close_reasoning(
        &mut self,
        close: u32,
        eos: &[u32],
        reused_prompt_tokens: u64,
    ) -> Result<bool> {
        if let Some(grammar) = &mut self.incoming.prompt.grammar {
            grammar.advance(close).map_err(|error| {
                Error::from(ExecutionError::Completion(Failure::caused_by(
                    format!("thinking_token_budget grammar advancement failed: {error}"),
                    error,
                )))
            })?;
        }
        if let Some(guard) = &mut self.incoming.prompt.tml_guard {
            guard.advance_injected(close);
        }
        self.incoming.observe_token(close, reused_prompt_tokens);
        self.last_token = Some(close);
        self.carried.generated_tokens += 1;
        self.incoming.record.forced_tokens += 1;
        self.emit_output(close, eos, None)
    }

    fn emit_output(
        &mut self,
        token: u32,
        eos: &[u32],
        logprob: Option<crate::execution::TokenLogprobs>,
    ) -> Result<bool> {
        if let Some(stops) = &mut self.text_stops {
            let silent = eos.contains(&token);
            let (pieces, matched) = if let Some(value) = logprob {
                stops.push_logprob(token, value, silent)?
            } else {
                if silent {
                    return Ok(false);
                }
                stops.push(token)?
            };
            if !pieces.is_empty() {
                self.incoming.emit(GenerationEvent::Protocol(pieces));
            }
            Ok(matched)
        } else {
            if self.incoming.prompt.logprobs {
                self.held_logprobs.push_back(logprob);
            }
            let (visible, matched) = self.stops.push(token);
            for token in visible {
                let value = self.held_logprobs.pop_front().flatten();
                self.incoming.emit(match value {
                    Some(value) => GenerationEvent::LogprobToken(value),
                    None => GenerationEvent::Token(token),
                });
            }
            Ok(matched)
        }
    }
}

/// Result of transitioning the runtime into GPU VMM sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SleepReport {
    pub level: u8,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
    pub evicted_checkpoints: usize,
    pub evicted_pages: usize,
}

/// Result of waking the runtime from GPU VMM sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WakeReport {
    pub restored_bytes: u64,
}

enum AdminCommand {
    CacheReset(mpsc::SyncSender<Result<crate::execution::CacheResetReport>>),
    Sleep {
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
        reply: mpsc::SyncSender<Result<SleepReport>>,
    },
    Wake(mpsc::SyncSender<Result<WakeReport>>),
}

enum WorkerMessage {
    Text(Vec<Incoming>),
    Diffusion(Vec<super::diffusion_runtime::IncomingDiffusion>),
}

#[cfg(test)]
impl WorkerMessage {
    fn into_text(self) -> Vec<Incoming> {
        match self {
            Self::Text(group) => group,
            Self::Diffusion(_) => panic!("expected text worker message"),
        }
    }
}

struct OmniDiffusion {
    catalog: Arc<crate::scheduler::DiffusionCatalog>,
    inputs: super::diffusion_runtime::DiffusionInputs,
    waiting: VecDeque<super::diffusion_runtime::IncomingDiffusion>,
    active: Vec<Option<super::diffusion_runtime::ActiveDiffusion>>,
}

/// Graph execution surface used by the unified model worker thread.
pub(crate) trait RuntimeExecutor: 'static {
    fn manifest(&self) -> &ExecutionManifest;
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    fn next_fence(&self) -> Result<crate::cache::Fence>;
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[crate::execution::Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<crate::cache::Fence>>;
    fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>>;
    fn park(&self) -> bool;
    fn outstanding(&self) -> usize;
    fn has_copy_gate(&self) -> bool;
    fn is_multi_host(&self) -> bool {
        false
    }
    fn set_offload_background_urgent(&self, urgent: bool);
    fn supports_kv_page_migration(&self) -> bool {
        false
    }
    /// Called only when `supports_kv_page_migration` is true.
    fn start_kv_migration(
        &mut self,
        _pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        _priority: crate::offload::OffloadPriority,
        _required_fence: crate::cache::Fence,
    ) -> Result<crate::execution::kv_migration::KvMigrationStart> {
        Err(crate::Error::execution(
            crate::ExecutionError::State,
            "executor does not support KV page migration",
        ))
    }
    fn poll_kv_migration(
        &mut self,
    ) -> Result<Option<crate::execution::kv_migration::KvMigrationOutcome>> {
        Ok(None)
    }
    fn synchronize_idle(&self) -> Result<()> {
        Ok(())
    }
    fn validate_peers_sleep(&mut self, _level: crate::execution::SleepLevel) -> Result<()> {
        Ok(())
    }
    fn sleep_peers(
        &mut self,
        _level: crate::execution::SleepLevel,
        _timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        Ok(None)
    }
    fn downgrade_peers(
        &mut self,
        _timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        Ok(None)
    }
    fn wake_peers(
        &mut self,
        _current_level: crate::execution::SleepLevel,
        _timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::WakeOutcome>> {
        Ok(None)
    }
    fn close(&mut self) -> Shutdown;
}

impl RuntimeExecutor for RankExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        RankExecutor::manifest(self)
    }
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        RankExecutor::can_submit_step(self, graph, requires_empty_queue, blocks_following)
    }
    fn next_fence(&self) -> Result<crate::cache::Fence> {
        RankExecutor::next_fence(self)
    }
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[crate::execution::Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<crate::cache::Fence>> {
        RankExecutor::submit_step(self, graph, uploads, requires_empty_queue, blocks_following)
    }
    fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
        RankExecutor::poll(self)
    }
    fn park(&self) -> bool {
        RankExecutor::park(self)
    }
    fn outstanding(&self) -> usize {
        RankExecutor::outstanding(self)
    }
    fn has_copy_gate(&self) -> bool {
        RankExecutor::has_copy_gate(self)
    }
    fn is_multi_host(&self) -> bool {
        RankExecutor::is_multi_host(self)
    }
    fn set_offload_background_urgent(&self, urgent: bool) {
        RankExecutor::set_offload_background_urgent(self, urgent)
    }
    fn supports_kv_page_migration(&self) -> bool {
        RankExecutor::supports_kv_page_migration(self)
    }
    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: crate::offload::OffloadPriority,
        required_fence: crate::cache::Fence,
    ) -> Result<crate::execution::kv_migration::KvMigrationStart> {
        RankExecutor::start_kv_migration(self, pairs, priority, required_fence)
    }
    fn poll_kv_migration(
        &mut self,
    ) -> Result<Option<crate::execution::kv_migration::KvMigrationOutcome>> {
        RankExecutor::poll_kv_migration(self)
    }
    fn synchronize_idle(&self) -> Result<()> {
        RankExecutor::synchronize_idle(self)
    }
    fn validate_peers_sleep(&mut self, level: crate::execution::SleepLevel) -> Result<()> {
        RankExecutor::validate_peers_sleep(self, level)
    }
    fn sleep_peers(
        &mut self,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        RankExecutor::sleep_peers(self, level, timeout)
    }
    fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        RankExecutor::downgrade_peers(self, timeout)
    }
    fn wake_peers(
        &mut self,
        current_level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::WakeOutcome>> {
        RankExecutor::wake_peers(self, current_level, timeout)
    }
    fn close(&mut self) -> Shutdown {
        RankExecutor::close(self)
    }
}

pub struct ModelRuntime {
    sender: mpsc::SyncSender<WorkerMessage>,
    admin_tx: mpsc::SyncSender<AdminCommand>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    config: Arc<ModelConfig>,
    diffusion_catalog: Option<Arc<crate::scheduler::DiffusionCatalog>>,
    event_capacity: usize,
    capacity: Arc<tokio::sync::Semaphore>,
    thread: Mutex<Option<JoinHandle<Shutdown>>>,
    shutdown: Mutex<Option<Shutdown>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    metrics: Arc<super::metrics::Metrics>,
    input_store: Option<flare_selene::input::InputStore>,
    sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
    sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
    sleep_transitioning: Arc<AtomicBool>,
}

/// Collect unique local Engram metric stores across rank 0 and in-process peer ranks.
///
/// Replicated tables share one `engram::Shared` (and one `Stats`) across every participating
/// rank, so deduplicating by pointer identity avoids double-counting while rank-partitioned
/// tables contribute every local rank's independent store. Multi-process peers own separate
/// stores in their own processes, so `RankPeers::Processes` reports only the local rank.
fn collect_engram_stats(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> Vec<Arc<crate::engram::Stats>> {
    let mut stats: Vec<Arc<crate::engram::Stats>> = Vec::new();
    let mut push_unique = |binding: &crate::engram::Binding| {
        let store = binding.shared.stats();
        if !stats.iter().any(|existing| Arc::ptr_eq(existing, &store)) {
            stats.push(store);
        }
    };
    if let Some(binding) = &manifest.engram {
        push_unique(binding);
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(binding) = &peer.engram {
                push_unique(binding);
            }
        }
    }
    stats
}

fn collect_async_transfer_health(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> Vec<crate::execution::AsyncTransferHealth> {
    let mut checks = Vec::new();
    if let Some(health) = &manifest.async_transfers {
        checks.push(health.clone());
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(health) = &peer.async_transfers {
                checks.push(health.clone());
            }
        }
    }
    checks
}

pub(super) fn apply_sleep_undrained_shutdown(
    shutdown: &mut Shutdown,
    controller: Option<&Arc<dyn crate::execution::SleepController>>,
) {
    if controller.is_some_and(|c| c.has_undrained_work()) {
        shutdown.drained = false;
    }
}

pub(super) fn check_async_transfers_health(metrics: &super::metrics::Metrics) -> Result<()> {
    for health in &metrics.async_transfer_health {
        health.check()?;
    }
    #[cfg(feature = "runtime-core")]
    if let Some(channels) = metrics.async_transfers.get() {
        for channel in channels {
            crate::async_transfer::validate_channel_health(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
    }
    Ok(())
}

/// While the runtime is in VMM sleep or a sleep/wake transition, `AsyncTransfer` channels may
/// intentionally be `Draining` or `Idle`. Still fail health immediately if any channel latched
/// a fatal fault or entered `Stopped` / `FailedDrain`.
pub(super) fn check_async_transfers_fatal_only(metrics: &super::metrics::Metrics) -> Result<()> {
    for health in &metrics.async_transfer_health {
        health.check_allowing_paused()?;
    }
    #[cfg(feature = "runtime-core")]
    if let Some(channels) = metrics.async_transfers.get() {
        for channel in channels {
            crate::async_transfer::validate_channel_health_paused(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
    }
    Ok(())
}

struct SleepTransitionGuard<'a>(Option<&'a AtomicBool>);

impl<'a> SleepTransitionGuard<'a> {
    fn new(flag: Option<&'a AtomicBool>) -> Self {
        if let Some(flag) = flag {
            flag.store(true, Ordering::Release);
        }
        Self(flag)
    }
}

impl Drop for SleepTransitionGuard<'_> {
    fn drop(&mut self) {
        if let Some(flag) = self.0 {
            flag.store(false, Ordering::Release);
        }
    }
}

fn validate_rank_process_offload(
    peers: Option<&crate::execution::RankPeers>,
    offload: Option<&crate::offload::Binding>,
) -> Result<()> {
    if let Some(crate::execution::RankPeers::Processes(streams)) = peers
        && offload.is_some_and(|binding| !binding.supports_rank_processes(streams.len()))
    {
        return Err(Error::execution(
            ExecutionError::Manifest,
            "the host prefix store requires every rank in one process",
        ));
    }
    Ok(())
}

impl ModelRuntime {
    /// # Safety
    /// The caller retains every prepared graph/context/allocation until close
    /// confirms drain, and grants this runtime exclusive graph mutation access.
    /// Startup errors do not confirm drain; retain owners conservatively on error,
    /// or use `start_retaining_drain` to inspect explicit startup drain status.
    pub unsafe fn start(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
    ) -> Result<Self> {
        unsafe {
            Self::start_retaining_drain(
                manifest,
                config,
                queue_capacity,
                event_capacity,
                frontend,
                peers,
                policy,
                crate::scheduler::DiffusionPolicyConfig::default(),
                true,
            )
        }
        .map_err(|failure| failure.message)
    }

    /// # Safety
    /// Prepared resources remain exclusive and retained until confirmed drain,
    /// including when startup returns a failure with `drained` set to false.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn start_retaining_drain(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        log_to_stderr: bool,
    ) -> std::result::Result<Self, super::StartFailure> {
        unsafe {
            Self::start_with_graph_cost_cache(
                manifest,
                config,
                queue_capacity,
                event_capacity,
                frontend,
                peers,
                policy,
                diffusion_policy,
                log_to_stderr,
                None,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn start_with_graph_cost_cache(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        log_to_stderr: bool,
        graph_cost_cache: Option<super::GraphCostCacheLocation>,
    ) -> std::result::Result<Self, super::StartFailure> {
        #[cfg(all(feature = "runtime-core", target_os = "linux"))]
        let graph_cost_cache = match &peers {
            None => graph_cost_cache.map(|location| (location, vec![manifest.device])),
            Some(crate::execution::RankPeers::Threads(ranks)) => {
                let devices: Vec<i32> = std::iter::once(manifest.device)
                    .chain(ranks.iter().map(|r| r.device))
                    .collect();
                graph_cost_cache.map(|location| (location, devices))
            }
            Some(crate::execution::RankPeers::Processes(_)) => None,
        };
        #[cfg(not(all(feature = "runtime-core", target_os = "linux")))]
        let graph_cost_cache: Option<(super::GraphCostCacheLocation, Vec<i32>)> = {
            let _ = graph_cost_cache;
            None
        };
        let engram = collect_engram_stats(&manifest, peers.as_ref());
        let async_transfer_health = collect_async_transfer_health(&manifest, peers.as_ref());
        let persistent_worker = manifest
            .persistent_workers
            .first()
            .and_then(crate::execution::PersistentWorkerDescriptor::reader);
        let input_store = manifest
            .offload
            .as_ref()
            .and_then(|binding| binding.inputs());
        Self::start_with_runtime_executor(
            manifest,
            config,
            queue_capacity,
            event_capacity,
            frontend,
            policy,
            diffusion_policy,
            engram,
            async_transfer_health,
            persistent_worker,
            input_store,
            log_to_stderr,
            graph_cost_cache,
            move |manifest, worker_metrics| {
                validate_rank_process_offload(peers.as_ref(), manifest.offload.as_ref())?;
                // Open the host prefix store before RankExecutor::new starts any
                // persistent worker graph: GPU codec initialization calls
                // cuModuleLoadData, which can deadlock in the CUDA driver while
                // a persistent worker kernel is resident.
                let store = manifest
                    .offload
                    .as_ref()
                    .and_then(|binding| {
                        let copy_gate = binding.copy_gate();
                        let gpu_codecs = binding.gpu_codecs();
                        binding
                            .take()
                            .map(|(prepared, gpu_cubins)| (prepared, gpu_cubins, copy_gate, gpu_codecs))
                    })
                    .map(|(prepared, gpu_cubins, copy_gate, gpu_codecs)| {
                        if let Some(rank) = prepared.geometry.first() {
                            worker_metrics.codec_placement(rank.placement);
                        }
                        if let Some(warning) = prepared.intake_warning() {
                            if log_to_stderr {
                                eprintln!("warning: {warning}");
                            }
                        }
                        crate::offload::open_with_shared_gpu_codecs(
                            prepared,
                            gpu_cubins,
                            copy_gate,
                            gpu_codecs,
                        )
                    })
                    .transpose()?;
                // SAFETY: start's caller retains all prepared resources through
                // confirmed drain. This thread exclusively owns the executor;
                // construction binds both streams to the manifest's context.
                let executor = match unsafe { RankExecutor::new(manifest, peers) } {
                    Ok(executor) => executor,
                    Err(error) => {
                        let mut shutdown = Shutdown {
                            drained: true,
                            error: Some(error.clone()),
                        };
                        close_store(store, &mut shutdown);
                        return Err(error);
                    }
                };
                Ok((executor, store))
            },
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_with_executor<E, F>(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: RuntimeExecutor,
        F: FnOnce(ExecutionManifest) -> Result<E> + Send + 'static,
    {
        Self::start_with_runtime_executor(
            manifest,
            config,
            queue_capacity,
            event_capacity,
            frontend,
            policy,
            diffusion_policy,
            Vec::new(),
            Vec::new(),
            None,
            None,
            false,
            None,
            move |manifest, _| Ok((make_executor(manifest)?, None)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_with_runtime_executor<E, F>(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        engram: Vec<Arc<crate::engram::Stats>>,
        async_transfer_health: Vec<crate::execution::AsyncTransferHealth>,
        persistent_worker: Option<crate::execution::PersistentWorkerReader>,
        input_store: Option<flare_selene::input::InputStore>,
        log_to_stderr: bool,
        graph_cost_cache: Option<(super::GraphCostCacheLocation, Vec<i32>)>,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: RuntimeExecutor,
        F: FnOnce(
                ExecutionManifest,
                &super::metrics::Metrics,
            ) -> Result<(E, Option<Box<dyn flare_selene::HostStore>>)>
            + Send
            + 'static,
    {
        #[cfg(not(all(feature = "runtime-core", target_os = "linux")))]
        let _ = (log_to_stderr, graph_cost_cache);
        crate::model::catalog::validate(&config, &manifest)?;
        super::observation::initialize_clock();
        if queue_capacity == 0 || queue_capacity > 1024 || !(2..=4096).contains(&event_capacity) {
            return Err("invalid native request/event queue capacity".into());
        }
        let diffusion_catalog = if config.contract.is_omni() {
            let catalog = crate::scheduler::DiffusionCatalog::from_contract(
                &manifest,
                &config.contract,
            )?
            .with_max_active(config.limits.max_active)?;
            diffusion_policy.validate()?;
            Some(Arc::new(catalog))
        } else {
            None
        };
        let worker_diffusion_catalog = diffusion_catalog.clone();
        let capacity = Arc::new(tokio::sync::Semaphore::new(
            queue_capacity + config.limits.max_active,
        ));
        let worker_input_store = input_store.clone();
        let config = Arc::new(config);
        let (sender, receiver) = mpsc::sync_channel(queue_capacity);
        let (admin_tx, admin_rx) = mpsc::sync_channel(4);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
            Arc::new(Mutex::new(None));
        let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
        let sleep_transitioning = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker_health = healthy.clone();
        let worker_config = config.clone();
        let worker_sleep_controller = sleep_controller.clone();
        let worker_sleep_state = sleep_state.clone();
        let worker_sleep_transitioning = sleep_transitioning.clone();
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_finished = finished.clone();
        let mut metrics = super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        )
        .with_device_pages(config.device_pages.unwrap_or(config.limits.pages))
        .with_speculation(&config, &manifest.graphs);
        metrics.engram = engram;
        metrics.async_transfer_health = async_transfer_health;
        metrics.persistent_worker = persistent_worker;
        metrics.copy_gate = manifest
            .copy_gate
            .clone()
            .or_else(|| manifest.offload.as_ref().and_then(|b| b.copy_gate()));
        let metrics = Arc::new(metrics);
        metrics.scheduler_trace.configure(&manifest.graphs);
        let worker_metrics = metrics.clone();
        let thread = thread::Builder::new()
            .name("flare-model".into())
            .spawn(move || {
                let (mut executor, store) = match make_executor(manifest, &worker_metrics) {
                    Ok(pair) => pair,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.clone()));
                        return Shutdown {
                            drained: true,
                            error: Some(error),
                        };
                    }
                };
                let mut scheduler = match crate::model::scheduler_capabilities_with_manifest(
                    &worker_config,
                    executor.manifest(),
                )
                .and_then(|capabilities| {
                    let mut scheduler = RequestScheduler::new(
                        worker_config.identity,
                        worker_config.limits,
                        capabilities,
                    )?;
                    if let Some(device_pages) = worker_config.device_pages {
                        scheduler.set_device_pages(device_pages);
                    }
                    let audio_slots = worker_config
                        .contract
                        .audio_input
                        .effective_feature_slots(worker_config.limits.max_active);
                    if audio_slots > 0 {
                        scheduler.set_audio_input_slots(audio_slots);
                    }
                    if executor.manifest().shared_host_kv.is_some() {
                        scheduler.set_shared_host_kv(true);
                    }
                    if let Some(catalog) = &worker_diffusion_catalog {
                        scheduler.with_diffusion((**catalog).clone(), diffusion_policy)
                    } else {
                        Ok(scheduler)
                    }
                }) {
                    Ok(scheduler) => scheduler,
                    Err(error) => {
                        let mut shutdown = executor.close();
                        close_store(store, &mut shutdown);
                        shutdown.error.get_or_insert(error.clone());
                        let _ = ready_tx.send(Err(error));
                        return shutdown;
                    }
                };
                if let Err(error) = scheduler
                    .graph_durations(&executor.manifest().graphs)
                    .and_then(|()| scheduler.configure_policy(policy))
                    .and_then(|()| match &executor.manifest().cache {
                        Some(cache) if !cache.snapshot_pages.is_empty() => {
                            scheduler.share_snapshot_pages(&cache.snapshot_pages)
                        }
                        _ => Ok(()),
                    })
                    .and_then(|()| scheduler.enable_speculation(&worker_config.speculative_widths))
                    .and_then(|()| {
                        scheduler.fixed_speculative_width(worker_config.speculative_fixed_width)
                    })
                    .and_then(|()| {
                        scheduler.mixed_graphs(
                            &executor
                                .manifest()
                                .graphs
                                .iter()
                                .filter(|g| g.kind == GraphKind::Mixed)
                                .map(|g| (g.batch_capacity, g.token_capacity, g.prefill_capacity))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .and_then(|()| {
                        let mut scored = Vec::new();
                        let mut terminal = Vec::new();
                        let mut prefill = Vec::new();
                        let mut packed = Vec::new();
                        for graph in &executor.manifest().graphs {
                            match (graph.kind, graph.batch_capacity) {
                                (GraphKind::ScoredPrefill, 1) => scored.push(graph.token_capacity),
                                (GraphKind::TerminalPrefill, 1) => {
                                    terminal.push(graph.token_capacity)
                                }
                                (GraphKind::Prefill, 1) => prefill.push(graph.token_capacity),
                                (GraphKind::Prefill | GraphKind::TerminalPrefill, 2..) => packed
                                    .push((
                                        graph.kind,
                                        graph.batch_capacity,
                                        graph.token_capacity,
                                        graph.packed_token_capacity,
                                    )),
                                _ => {}
                            }
                        }
                        scheduler.scored_prefill_graphs(&scored)?;
                        scheduler.terminal_prefill_graphs(&terminal)?;
                        scheduler.prefill_graphs(&prefill)?;
                        scheduler.packed_prefill_graphs(&packed)
                    })
                    .and_then(|()| {
                        scheduler.speculative_graphs(
                            &executor
                                .manifest()
                                .graphs
                                .iter()
                                .filter(|graph| matches!(graph.kind, GraphKind::Speculative))
                                .map(|graph| (graph.batch_capacity, graph.token_capacity))
                                .collect::<std::collections::BTreeSet<_>>()
                                .into_iter()
                                .collect::<Vec<_>>(),
                        )
                    })
                {
                    let mut shutdown = executor.close();
                    close_store(store, &mut shutdown);
                    shutdown.error.get_or_insert(error.clone());
                    let _ = ready_tx.send(Err(error));
                    return shutdown;
                }
                let omni_diffusion = if let Some(catalog) = worker_diffusion_catalog {
                    let inputs = match super::diffusion_runtime::DiffusionInputs::new(
                        &worker_config,
                        executor.manifest(),
                    ) {
                        Ok(inputs) => inputs,
                        Err(error) => {
                            let mut shutdown = executor.close();
                            close_store(store, &mut shutdown);
                            shutdown.error.get_or_insert(error.clone());
                            let _ = ready_tx.send(Err(error));
                            return shutdown;
                        }
                    };
                    let slots = catalog.state_rows;
                    let mut active = Vec::with_capacity(slots);
                    active.resize_with(slots, || None);
                    Some(OmniDiffusion {
                        catalog,
                        inputs,
                        waiting: VecDeque::new(),
                        active,
                    })
                } else {
                    None
                };
                #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                let graph_cost_cache = graph_cost_cache.and_then(|((root, core), rank_devices)| {
                    match cost_cache::Cache::new(
                        root,
                        core,
                        &rank_devices,
                        &worker_config,
                        executor.manifest(),
                    ) {
                        Ok(cache) => {
                            let restored = match cache.load(&mut scheduler) {
                                Ok(n) => {
                                    if n > 0 && log_to_stderr {
                                        eprintln!("Scheduler graph costs restored: {n}");
                                    }
                                    n
                                }
                                Err(error) => {
                                    if log_to_stderr {
                                        eprintln!(
                                            "warning: scheduler graph cost cache: {error}"
                                        );
                                    }
                                    0
                                }
                            };
                            Some((cache, restored))
                        }
                        Err(error) => {
                            if log_to_stderr {
                                eprintln!("warning: scheduler graph cost cache: {error}");
                            }
                            None
                        }
                    }
                });
                let mut worker = Worker::new(
                    &worker_config,
                    &frontend,
                    &worker_stop,
                    &worker_metrics,
                    scheduler,
                    receiver,
                    admin_rx,
                    worker_sleep_controller,
                    worker_sleep_state,
                    queue_capacity,
                );
                worker.omni = omni_diffusion;
                #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                if let Some((cache, _restored)) = graph_cost_cache {
                    worker.attach_cost_cache(cache);
                }
                worker.attach_store(store);
                worker.attach_health(&worker_health);
                worker.attach_sleep_transitioning(&worker_sleep_transitioning);
                if worker.config.contract.vision.enabled() {
                    worker.image_preparation = Some(ImagePreparation::new(worker_input_store));
                }
                // Narrow affinity only after RankExecutor, host offload (including the
                // shared KV-codec and disk threads), and image preparation have started
                // so background workers keep the full process cpuset.
                flare_eos::prefer_high_capacity_cpus();
                worker.update_metrics();
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(()));
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&mut executor)
                }));
                worker_health.store(false, Ordering::Release);
                let error = match run {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error),
                    Err(_) => Some(Error::execution(
                        ExecutionError::Worker,
                        "native model worker panicked",
                    )),
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::execution(ExecutionError::Closed, "model runtime stopped")
                });
                worker.fail_all(&final_error);
                let mut shutdown = executor.close();
                apply_sleep_undrained_shutdown(
                    &mut shutdown,
                    worker
                        .sleep_controller
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref(),
                );
                worker.close_store(&mut shutdown);
                if shutdown.drained {
                    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                    if error.is_none()
                        && shutdown.error.is_none()
                        && let Some(cache) = worker.take_cost_cache()
                        && let Err(error) = cache.save(&worker.scheduler)
                        && log_to_stderr
                    {
                        eprintln!("warning: scheduler graph cost cache: {error}");
                    }
                    let _ = worker.scheduler.release_after_shutdown(&shutdown);
                    worker.update_metrics();
                }
                worker_metrics.pending.store(0, Ordering::Relaxed);
                if shutdown.error.is_none() {
                    shutdown.error = error;
                }
                *worker_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                worker_finished.1.notify_all();
                shutdown
            })
            .map_err(|error| {
                Error::Execution(ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start native model thread: {error}"),
                    error,
                )))
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender,
                admin_tx,
                stop,
                healthy,
                config,
                diffusion_catalog,
                event_capacity,
                input_store,
                capacity,
                thread: Mutex::new(Some(thread)),
                shutdown: Mutex::new(None),
                finished,
                metrics,
                sleep_controller,
                sleep_state,
                sleep_transitioning,
            }),
            result => {
                let shutdown = thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "model thread panicked before readiness",
                    )),
                });
                let message = match result {
                    Ok(Err(error)) => error,
                    Err(disconnected) => super::readiness_failure(
                        "model worker exited before readiness",
                        disconnected,
                        shutdown.error,
                    ),
                    Ok(Ok(())) => unreachable!("ready success handled above"),
                };
                Err(super::StartFailure {
                    message,
                    drained: shutdown.drained,
                })
            }
        }
    }

    pub fn supports_diffusion(&self) -> bool {
        self.diffusion_catalog.is_some()
    }

    pub fn diffusion_catalog(&self) -> Option<&crate::scheduler::DiffusionCatalog> {
        self.diffusion_catalog.as_deref()
    }

    pub fn generate_diffusion(
        &self,
        requests: Vec<super::diffusion_runtime::DiffusionRequest>,
    ) -> Result<Vec<super::diffusion_runtime::DiffusionGeneration>> {
        let Some(catalog) = self.diffusion_catalog.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image generation is not supported by this model core",
            ));
        };
        if requests.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "diffusion request group must be nonempty",
            ));
        }
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.sleep_or_transitioning() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        super::diffusion_runtime::validate_diffusion_requests(catalog, &self.config, &requests)?;

        let mut permits = Vec::with_capacity(requests.len());
        for _ in 0..requests.len() {
            let permit = self.capacity.clone().try_acquire_owned().map_err(|_| {
                Error::admission(
                    AdmissionError::Capacity,
                    "native generation capacity is full",
                )
            })?;
            permits.push(Arc::new(permit));
        }

        let (incoming, generations) = super::diffusion_runtime::build_diffusion_generations(
            requests,
            permits,
            self.event_capacity,
        );
        self.sender
            .try_send(WorkerMessage::Diffusion(incoming))
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => {
                    Error::admission(AdmissionError::Capacity, "native request queue is full")
                }
                mpsc::TrySendError::Disconnected(_) => Error::admission(
                    AdmissionError::Unavailable,
                    "native model worker disconnected",
                ),
            })?;
        Ok(generations)
    }

    pub(super) fn input_store(&self) -> Option<&flare_selene::input::InputStore> {
        self.input_store.as_ref()
    }

    pub(super) fn sleep_or_transitioning(&self) -> bool {
        self.sleep_status().is_sleeping || self.sleep_transitioning.load(Ordering::Acquire)
    }

    pub fn healthy(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return false;
        }
        if self.sleep_or_transitioning() {
            return check_async_transfers_fatal_only(&self.metrics).is_ok();
        }
        check_async_transfers_health(&self.metrics).is_ok()
    }
    pub(super) fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    pub(super) fn metrics(&self) -> &super::metrics::Metrics {
        &self.metrics
    }
    pub(super) fn metrics_handle(&self) -> Arc<super::metrics::Metrics> {
        self.metrics.clone()
    }
    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.metrics.persistent_worker_snapshot()
    }
    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        if !channels.is_empty() {
            let _ = self.metrics.async_transfers.set(channels);
        }
    }
    /// Attach a VMM sleep/wake controller owned by the model loader.
    pub fn attach_sleep_controller(&self, controller: Arc<dyn crate::execution::SleepController>) {
        *self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(controller);
    }
    /// Current VMM sleep state sampled without blocking the model worker loop.
    pub fn sleep_status(&self) -> crate::execution::SleepStatus {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Whether a VMM sleep controller is attached to this runtime.
    pub fn has_sleep_controller(&self) -> bool {
        self.sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
    /// Preferred sleep level for this runtime's hardware topology (`Level2` on integrated GPUs,
    /// `Level1` on discrete GPUs).
    pub fn default_sleep_level(&self) -> crate::execution::SleepLevel {
        self.sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(crate::execution::SleepLevel::Level1, |c| {
                c.default_sleep_level()
            })
    }
    /// Pre-validate sleep feasibility before pausing HTTP admission.
    pub fn validate_sleep(&self, level: crate::execution::SleepLevel) -> Result<()> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "VMM GPU sleep is not configured for this runtime",
                )
            })?;
        let current = self.sleep_status();
        if current.is_sleeping
            && current.level == Some(2)
            && level == crate::execution::SleepLevel::Level1
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "server is already sleeping at level 2; wake before sleeping at level 1",
            ));
        }
        controller.validate(level)
    }
    fn admin_request<T>(
        &self,
        build: impl FnOnce(mpsc::SyncSender<Result<T>>) -> AdminCommand,
    ) -> Result<T> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx.send(build(reply_tx)).map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native model worker disconnected",
            )
        })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native model worker exited before completing admin command",
            )
        })?
    }
    /// Evict all unpinned GPU prefix-cache checkpoints and notify any attached host store.
    pub fn reset_cache(&self) -> Result<crate::execution::CacheResetReport> {
        self.admin_request(AdminCommand::CacheReset)
    }
    /// Drain native execution and Selene transfers, evict GPU KV, and release VMM physical backing.
    pub fn sleep(
        &self,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        self.admin_request(|reply| AdminCommand::Sleep {
            level,
            timeout,
            reply,
        })
    }
    /// Re-create VMM physical backing, restore weights and multi-VA cache aliases, and resume workers.
    pub fn wake_up(&self) -> Result<WakeReport> {
        self.admin_request(AdminCommand::Wake)
    }
    pub fn wait(&self, timeout: std::time::Duration) -> bool {
        let finished = self.finished.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .finished
            .1
            .wait_timeout_while(finished, timeout, |finished| !*finished);
        self.healthy()
    }
    pub fn generate(&self, prompt: Prompt) -> Result<Generation> {
        self.enqueue(prompt, None)
    }

    #[cfg(test)]
    pub(super) fn generate_observed(&self, prompt: Prompt, timestamps: bool) -> Result<Generation> {
        self.enqueue(prompt, Some(timestamps))
    }

    fn enqueue(&self, prompt: Prompt, observation: Option<bool>) -> Result<Generation> {
        self.enqueue_many(vec![prompt], observation, false)
            .map(|mut group| group.remove(0))
    }

    pub fn generate_many(&self, prompts: Vec<Prompt>) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, None, false)
    }

    pub(super) fn generate_for_output(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
    ) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, observation, true)
    }

    fn enqueue_many(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
        defer_completion: bool,
    ) -> Result<Vec<Generation>> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.sleep_status().is_sleeping || self.sleep_transitioning.load(Ordering::Acquire) {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        let count = u32::try_from(prompts.len())
            .ok()
            .filter(|n| *n > 0)
            .ok_or("generation group must be nonempty and bounded")?;
        let capacity = Arc::new(
            self.capacity
                .clone()
                .try_acquire_many_owned(count)
                .map_err(|_| {
                    self.metrics
                        .admission_rejected(super::metrics::AdmissionLimit::GenerationCapacity);
                    Error::admission(
                        AdmissionError::Capacity,
                        "native generation capacity is full",
                    )
                })?,
        );
        let mut incoming_group = Vec::with_capacity(prompts.len());
        let mut generations = Vec::with_capacity(prompts.len());
        let has_audio_output = self
            .config
            .contract
            .graphs
            .iter()
            .any(crate::model::contract::GraphContract::has_standalone_ar_audio_output);
        for prompt in prompts {
            prompt
                .sampling
                .validate()
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;
            super::stops::TokenStops::new(
                prompt.stop_sequences.clone(),
                self.config.contract.vocabulary,
            )?;
            super::stops::validate_strings(
                &prompt.stop_strings,
                !prompt.stop_sequences.is_empty(),
            )?;
            crate::model::admission::validate_prompt(&self.config, &prompt)
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;
            // Tokio allocates queue blocks as events arrive, not at this capacity.
            let event_capacity = prompt.output_event_capacity(
                self.event_capacity,
                observation.is_some(),
                has_audio_output,
            )?;
            let (events, receiver) = async_mpsc::channel(event_capacity);
            let (admission, admitted) = oneshot::channel();
            let (first_token, first_token_ready) = oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let failure = Arc::new(Mutex::new(None));
            let outcome = RequestOutcome::new(self.metrics.clone(), defer_completion);
            let derived_cache_salt = prompt.derive_cache_salt();
            let incoming = Incoming {
                _capacity: Some(capacity.clone()),
                arrival_ns: super::observation::monotonic_ns(),
                publications: Default::default(),
                prompt_score_end: if prompt.prompt_logprobs { prompt.tokens.len() } else { 0 },
                prompt_scored: 0,
                prompt,
                derived_cache_salt,
                events,
                admission: Mutex::new(Some(admission)),
                first_token: std::cell::Cell::new(Some(first_token)),
                cancelled: cancelled.clone(),
                failure: failure.clone(),
                outcome: outcome.clone(),
                metrics: self.metrics.clone(),
                observation,
                timings: Default::default(),
                record: Default::default(),
                host_lookup: true,
                readmitted: false,
                blocked: None,
                pool_lookup: None,
                pool_lookup_started: None,
                pool_lookup_reissued: false,
                host_lookup_outcome: None,
                pool_plan: None,
                restore_wait: RestoreWait::default(),
                one_shot_mask: None,
                fanout_leader: None,
            };
            let enqueue_ns = observation
                .filter(|timestamps| *timestamps)
                .map(|_| super::observation::monotonic_ns());
            incoming_group.push(incoming);
            generations.push(Generation {
                events: receiver,
                _capacity: Some(capacity.clone()),
                admission: admitted,
                admission_resolved: false,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns,
            });
        }
        self.sender
            .try_send(WorkerMessage::Text(incoming_group))
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => {
                    self.metrics
                        .admission_rejected(super::metrics::AdmissionLimit::RequestQueue);
                    Error::admission(AdmissionError::Capacity, "native request queue is full")
                }
                mpsc::TrySendError::Disconnected(_) => Error::admission(
                    AdmissionError::Unavailable,
                    "native model worker disconnected",
                ),
            })?;
        Ok(generations)
    }
    pub fn close(&self) -> Shutdown {
        // Join serialization precedes the cached result lock; request callbacks never use either.
        let mut thread = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        self.stop.store(true, Ordering::Release);
        let shutdown = thread
            .take()
            .map(|thread| {
                thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "model thread panicked outside its drain boundary",
                    )),
                })
            })
            .unwrap_or(Shutdown {
                drained: false,
                error: Some(Error::execution(
                    ExecutionError::Closed,
                    "missing model worker shutdown state",
                )),
            });
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}
impl Drop for ModelRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

pub(super) type ImagePreparationJob = (
    RequestHandle,
    crate::frontend::images::PreparedImageInput,
    Arc<AtomicBool>,
);
pub(super) type ImagePreparationResult = (
    RequestHandle,
    Result<Option<crate::frontend::images::ProcessedImages>>,
);

pub(super) struct ImagePreparation {
    sender: Option<mpsc::SyncSender<ImagePreparationJob>>,
    receiver: Option<mpsc::Receiver<ImagePreparationResult>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ImagePreparation {
    pub(super) fn new(store: Option<flare_selene::input::InputStore>) -> Self {
        let (sender, jobs) = mpsc::sync_channel::<ImagePreparationJob>(1);
        let (results, receiver) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let thread = thread::spawn(move || {
            while let Ok((handle, image, cancelled)) = jobs.recv() {
                if worker_stop.load(Ordering::Acquire) {
                    break;
                }
                let prepared = if cancelled.load(Ordering::Acquire) {
                    Ok(None)
                } else {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        image.materialize_cached(store.as_ref()).map(Some)
                    })) {
                        Ok(result) => result,
                        Err(_) => Err(Error::execution(
                            ExecutionError::Worker,
                            "image preparation panicked",
                        )),
                    }
                };
                if results.send((handle, prepared)).is_err() {
                    break;
                }
            }
        });
        Self {
            sender: Some(sender),
            receiver: Some(receiver),
            stop,
            thread: Some(thread),
        }
    }

    pub(super) fn try_send(
        &self,
        job: ImagePreparationJob,
    ) -> std::result::Result<(), mpsc::TrySendError<ImagePreparationJob>> {
        self.sender.as_ref().unwrap().try_send(job)
    }

    pub(super) fn try_recv(
        &self,
    ) -> std::result::Result<ImagePreparationResult, mpsc::TryRecvError> {
        self.receiver.as_ref().unwrap().try_recv()
    }
}

impl Drop for ImagePreparation {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.sender.take();
        self.receiver.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyoutResources {
    completed: crate::cache::Fence,
    active_requests: usize,
    free_slots: usize,
    retiring_slots: usize,
    free_pages: usize,
    free_device_pages: usize,
    free_host_pages: usize,
    free_snapshots: usize,
    snapshot_backing_pages: usize,
    cached_checkpoints: usize,
    cached_pages: usize,
    inbound_waiting: usize,
    checkpoint_anchor_guards: usize,
    exports: usize,
    next: Option<(usize, u32, bool)>,
}

impl CopyoutResources {
    fn capture(
        scheduler: &RequestScheduler,
        exports: usize,
        parked: &VecDeque<(Incoming, Parked<'_>)>,
        pending: &VecDeque<Incoming>,
    ) -> Self {
        // Project only copy-out-relevant resource fields so observational gauges
        // (such as cached_pages_pinned, request_kv_pages, reserved_kv_pages, or
        // future telemetry fields) never spuriously re-trigger deferred_copyouts.
        let stats = scheduler.stats();
        Self {
            completed: scheduler.completed(),
            active_requests: stats.active_requests,
            free_slots: stats.free_slots,
            retiring_slots: stats.retiring_slots,
            free_pages: stats.free_pages,
            free_device_pages: stats.free_device_pages,
            free_host_pages: stats.free_host_pages,
            free_snapshots: stats.free_snapshots,
            snapshot_backing_pages: stats.snapshot_backing_pages,
            cached_checkpoints: stats.cached_checkpoints,
            cached_pages: stats.cached_pages,
            inbound_waiting: stats.inbound_waiting,
            checkpoint_anchor_guards: stats.checkpoint_anchor_guards,
            exports,
            next: next_admission(scheduler, parked, pending)
                .map(|next| (next.prompt_tokens, next.max_new_tokens, next.growable)),
        }
    }
}

struct Worker<'a> {
    config: &'a ModelConfig,
    frontend: &'a crate::frontend::Frontend,
    stop: &'a AtomicBool,
    metrics: &'a super::metrics::Metrics,
    receiver: mpsc::Receiver<WorkerMessage>,
    admin_rx: mpsc::Receiver<AdminCommand>,
    sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
    sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
    worker_health: Option<&'a AtomicBool>,
    sleep_transitioning: Option<&'a AtomicBool>,
    draining_for_sleep: bool,
    scheduler: RequestScheduler,
    omni: Option<OmniDiffusion>,
    admit_diffusion_next: bool,
    pending: VecDeque<Incoming>,
    /// Preempted requests, readmitted before new ones.
    parked: VecDeque<(Incoming, Parked<'a>)>,
    active: Vec<Option<Active<'a>>>,
    admissions: Vec<Option<crate::model::Admission>>,
    inputs: Option<crate::model::Inputs>,
    audio_outputs: Vec<crate::model::AudioOutputVariant>,
    queue_capacity: usize,
    store: Option<Box<dyn flare_selene::HostStore>>,
    store_pooled: bool,
    store_in_flight: bool,
    deferred_stores: Vec<(crate::cache::CheckpointId, flare_selene::StoreReason)>,
    queue_retry_seq: HashMap<crate::cache::CheckpointId, u64>,
    next_queue_retry_seq: u64,
    store_progress: u64,
    yield_capture_priority: bool,
    host_eviction_epoch: u64,
    deferred_copyouts: Vec<crate::cache::CheckpointId>,
    copyout_resources: Option<CopyoutResources>,
    /// The checkpoint each served export pins, until its `ExportEnded`: the only
    /// place an export's pin is released.
    exports: HashMap<flare_selene::ExportId, crate::cache::CheckpointId>,
    /// Cold fallback prefill tokens per second used only when the scheduler's
    /// prepared prefill graph timings are not yet measured.
    prefill_rate: f64,
    /// Separate latency tracker for row-only host restores (`pages == 0`).
    row_restore_latency: RowRestoreLatency,
    image_preparation: Option<ImagePreparation>,
    preparing_image: Option<RequestHandle>,
    image_preparation_cursor: usize,
    can_toggle_grammar_in_place: bool,
    grammar_delivery: Option<Arc<crate::grammar_delivery::Controller>>,
    async_grammar_covers_standard: bool,
    async_grammar_covers_scored: bool,
    store_outbound_in_flight: usize,
    offload_background_urgent: bool,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    graph_cost_cache: Option<cost_cache::Cache>,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    last_saved_cost_revision: u64,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    idle_since: Option<std::time::Instant>,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    cost_cache_retry_after: Option<std::time::Instant>,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    cost_cache_backoff: std::time::Duration,
    next_fanout_group: u64,
    kv_migration: Option<InFlightKvMigration>,
    /// Set when a proactive demotion attempt found no batch to start (every device checkpoint
    /// pinned, in use, or excluded, or no unaliased free host page). Pins, completed fences,
    /// free pages, and published checkpoints change only through worker-loop progress, admin
    /// commands, or sleep transitions, which clear it; while it stays set, the spin-wait on
    /// in-flight frames skips rescanning the prefix tree.
    proactive_demotion_exhausted: bool,
}

fn async_grammar_coverage(manifest: &ExecutionManifest) -> (bool, bool) {
    if manifest.grammar_delivery.is_none() {
        return (false, false);
    }
    let has_paired_terminal_prefill = |prefill: &crate::execution::GraphDescriptor| {
        manifest.graphs.iter().any(|g| {
            g.kind == GraphKind::TerminalPrefill
                && g.batch_capacity == prefill.batch_capacity
                && g.token_capacity == prefill.token_capacity
                && g.packed_token_capacity == prefill.packed_token_capacity
        })
    };
    let has_async_decode = manifest.graphs.iter().any(|g| {
        matches!(g.kind, GraphKind::Decode | GraphKind::Speculative) && g.grammar_delivery
    });
    let standard = has_async_decode
        && manifest
            .graphs
            .iter()
            .filter(|g| {
                matches!(
                    g.kind,
                    GraphKind::TerminalPrefill
                        | GraphKind::Resume
                        | GraphKind::Decode
                        | GraphKind::Speculative
                ) || (g.kind == GraphKind::Prefill && !has_paired_terminal_prefill(g))
            })
            .all(|g| g.grammar_delivery);
    let scored = standard
        && manifest
            .graphs
            .iter()
            .filter(|g| g.kind == GraphKind::ScoredPrefill)
            .all(|g| g.grammar_delivery);
    (standard, scored)
}

fn reclaim_async_grammar(
    controller: Option<&Arc<crate::grammar_delivery::Controller>>,
    slot: usize,
    generation: u64,
) -> Result<crate::grammar::RequestGrammar> {
    let controller = controller.ok_or_else(|| {
        Error::execution(
            ExecutionError::State,
            "async grammar controller missing during slot reclamation",
        )
    })?;
    let Some((evaluator, err)) = controller.take_slot(slot, generation)? else {
        return Err(Error::execution(
            ExecutionError::State,
            "async grammar evaluator missing during slot reclamation",
        ));
    };
    if let Some(error) = err {
        return Err(error);
    }
    let mut grammar = evaluator
        .into_any()
        .downcast::<crate::grammar::RequestGrammar>()
        .map_err(|_| {
            Error::execution(
                ExecutionError::State,
                "async grammar evaluator had unexpected type during reclamation",
            )
        })?;
    grammar.sync_mask()?;
    Ok(*grammar)
}

fn close_store(store: Option<Box<dyn flare_selene::HostStore>>, shutdown: &mut Shutdown) {
    let Some(store) = store else {
        return;
    };
    // Retain registered slabs if either drain fails, including an unwind
    // inside the store's close operation.
    let mut store = std::mem::ManuallyDrop::new(store);
    if !shutdown.drained {
        return;
    }
    shutdown.drained = false;
    match store.close() {
        Ok(()) => {
            shutdown.drained = true;
            drop(std::mem::ManuallyDrop::into_inner(store));
        }
        Err(error) => {
            shutdown.error.get_or_insert(error.into());
        }
    }
}

impl<'a> Worker<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: &'a ModelConfig,
        frontend: &'a crate::frontend::Frontend,
        stop: &'a AtomicBool,
        metrics: &'a super::metrics::Metrics,
        scheduler: RequestScheduler,
        receiver: mpsc::Receiver<WorkerMessage>,
        admin_rx: mpsc::Receiver<AdminCommand>,
        sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
        sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
        queue_capacity: usize,
    ) -> Self {
        Self {
            config,
            frontend,
            stop,
            metrics,
            scheduler,
            omni: None,
            admit_diffusion_next: false,
            receiver,
            admin_rx,
            sleep_controller,
            sleep_state,
            worker_health: None,
            sleep_transitioning: None,
            draining_for_sleep: false,
            queue_capacity,
            store: None,
            store_pooled: false,
            store_in_flight: false,
            deferred_stores: Vec::new(),
            queue_retry_seq: HashMap::new(),
            next_queue_retry_seq: 0,
            store_progress: 0,
            yield_capture_priority: false,
            host_eviction_epoch: 0,
            deferred_copyouts: Vec::new(),
            copyout_resources: None,
            exports: HashMap::new(),
            pending: VecDeque::with_capacity(queue_capacity),
            parked: VecDeque::new(),
            active: (0..config.limits.max_active).map(|_| None).collect(),
            admissions: (0..config.limits.max_active).map(|_| None).collect(),
            inputs: None,
            audio_outputs: Vec::new(),
            prefill_rate: flare_selene::INITIAL_PREFILL_RATE,
            row_restore_latency: RowRestoreLatency::default(),
            image_preparation: None,
            preparing_image: None,
            image_preparation_cursor: 0,
            can_toggle_grammar_in_place: config.speculative_widths.is_empty()
                || sampling_graphs_bind_grammar_enabled(config),
            grammar_delivery: None,
            async_grammar_covers_standard: false,
            async_grammar_covers_scored: false,
            store_outbound_in_flight: 0,
            offload_background_urgent: false,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            graph_cost_cache: None,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            last_saved_cost_revision: 0,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            idle_since: None,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            cost_cache_retry_after: None,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            cost_cache_backoff: std::time::Duration::from_secs(10),
            next_fanout_group: 0,
            kv_migration: None,
            proactive_demotion_exhausted: false,
        }
    }

    fn update_metrics(&self) {
        let stats = self.scheduler.stats();
        let pending = self.pending.len() + self.omni.as_ref().map_or(0, |o| o.waiting.len());
        self.metrics.scheduler(stats);
        self.metrics.pending.store(pending as u64, Ordering::Relaxed);
    }

    fn update_offload_gate_urgency<E: RuntimeExecutor>(&mut self, executor: &E) {
        // Without a host store or migration in flight nothing can sustain urgency, but a latched
        // urgent gate still has to be released below.
        if !executor.has_copy_gate()
            || (self.store.is_none()
                && self.kv_migration.is_none()
                && !self.offload_background_urgent)
        {
            return;
        }
        let bg_kv_mig_active = matches!(
            self.kv_migration,
            Some(InFlightKvMigration::Demotion {
                priority: crate::offload::OffloadPriority::Background,
                ..
            })
        );
        let outbound_active =
            self.store_outbound_in_flight > 0 || !self.exports.is_empty() || bg_kv_mig_active;
        let store_backpressure = self.deferred_stores.iter().any(|(_, reason)| {
            matches!(
                reason,
                flare_selene::StoreReason::Queue | flare_selene::StoreReason::Slabs
            )
        });
        let trigger = !self.exports.is_empty()
            || store_backpressure
            || !self.deferred_copyouts.is_empty()
            || self.scheduler.has_pinned_eviction_pressure()
            || self.pending.iter().any(|r| {
                r.blocked.is_some_and(AdmissionBlock::is_resource_pressure)
            })
            || self.parked.iter().any(|(r, _)| {
                r.blocked.is_some_and(AdmissionBlock::is_resource_pressure)
            });
        let sustain = self.offload_background_urgent && self.store_outbound_in_flight > 0;
        let urgent =
            outbound_active && self.scheduler.has_pinned_checkpoints() && (trigger || sustain);
        if urgent != self.offload_background_urgent {
            self.offload_background_urgent = urgent;
            executor.set_offload_background_urgent(urgent);
        }
    }

    fn check_async_transfers(&self) -> Result<()> {
        check_async_transfers_health(self.metrics)
    }

    fn attach_health(&mut self, healthy: &'a AtomicBool) {
        self.worker_health = Some(healthy);
    }

    fn attach_sleep_transitioning(&mut self, transitioning: &'a AtomicBool) {
        self.sleep_transitioning = Some(transitioning);
    }

    fn sleeping_level(&self) -> Option<crate::execution::SleepLevel> {
        let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
        if !status.is_sleeping {
            return None;
        }
        status
            .level
            .and_then(|level| crate::execution::SleepLevel::from_u8(level).ok())
    }

    fn set_sleep_status(&self, status: crate::execution::SleepStatus) {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    fn run<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<()> {
        // Input construction stays inside the worker's unwind and drain boundary.
        self.inputs = Some(crate::model::Inputs::new(self.config, executor.manifest())?);
        self.audio_outputs = crate::model::CoreCapabilities::from_contract(
            &self.config.contract,
            executor.manifest(),
        )?
        .audio_outputs;
        self.grammar_delivery = executor
            .manifest()
            .grammar_delivery
            .as_ref()
            .map(|binding| Arc::clone(&binding.controller));
        let (covers_standard, covers_scored) = async_grammar_coverage(executor.manifest());
        self.async_grammar_covers_standard = covers_standard;
        self.async_grammar_covers_scored = covers_scored;
        while !self.stop.load(Ordering::Acquire) {
            if self.sleeping_level().is_some() {
                self.proactive_demotion_exhausted = false;
                if self.sleep_step(executor)?.is_break() {
                    return Ok(());
                }
                continue;
            }
            self.check_async_transfers()?;
            if self.poll_admin_command(executor)? {
                self.proactive_demotion_exhausted = false;
                continue;
            }
            let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
                return Ok(());
            };
            while let Some(completion) = executor.poll()? {
                if self.scheduler.is_diffusion_submission(completion.fence) {
                    self.complete_diffusion(completion)?;
                } else {
                    let kind = executor.manifest().graphs[completion.graph_index].kind;
                    self.complete(kind, completion)?;
                }
                progress = true;
            }
            progress |= self.poll_kv_migration(executor)?;
            progress |= self.publish()?;
            let defer_store = self.store.is_some() && !self.store_needs_pre_plan();
            if self.store.is_some() && !defer_store {
                progress |= self.service_store()?;
            }
            progress |= self.admit_waiting(Some(executor))?;
            if progress {
                self.proactive_demotion_exhausted = false;
            }
            progress |= self.maybe_start_proactive_demotion(executor)?;
            let (step, planned) = self.plan_unified()?;
            progress |= planned;
            // Planning can evict host-resident checkpoints, freeing host destination pages.
            let mut changed_after_demotion_attempt = planned;
            if progress {
                self.update_offload_gate_urgency(executor);
            }
            if let Some(step) = step {
                let submitted = match step {
                    crate::scheduler::UnifiedPlan::Text(text_plan) => {
                        self.submit(executor, &text_plan)?
                    }
                    crate::scheduler::UnifiedPlan::Diffusion(diff_plan) => {
                        self.submit_diffusion(executor, &diff_plan)?
                    }
                };
                progress |= submitted;
                changed_after_demotion_attempt |= submitted;
            }
            if changed_after_demotion_attempt {
                self.proactive_demotion_exhausted = false;
            }
            if defer_store {
                progress |= self.service_store()?;
            }
            if progress {
                self.update_metrics();
            }
            self.metrics.scheduler_trace.details(|| {
                use super::metrics::scheduler::{RequestDetail, SchedulerDetail};
                SchedulerDetail {
                    at_ns: super::observation::monotonic_ns(),
                    outstanding: executor.outstanding(),
                    requests: std::array::from_fn(|slot| {
                        let active = self.active.get(slot)?.as_ref()?;
                        let live = self.scheduler.request(active.request).ok()?;
                        let accounting = live.accounting();
                        Some(RequestDetail {
                            handle: live.handle,
                            phase: live.phase,
                            consumed: live.consumed_tokens,
                            prompt: live.prompt_tokens,
                            generated: live.generated_tokens,
                            last_progress_ns: accounting.last_progress_ns,
                            last_output_ns: accounting.last_output_ns,
                            published_deliveries: accounting.published_deliveries,
                        })
                    }),
                }
            });
            if progress {
                #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                {
                    self.idle_since = None;
                }
            } else {
                if executor.outstanding() > 0 || self.kv_migration.is_some() {
                    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                    {
                        self.idle_since = None;
                    }
                    if executor.outstanding() > 0 {
                        // A park already yielded to the kernel or hardware wait; only fall back to
                        // cooperative spin-yield when the executor did not park.
                        if !executor.park() {
                            std::hint::spin_loop();
                            thread::yield_now();
                        }
                    } else {
                        // Only a KV migration is in flight; its worker sleeps on a blocking-sync
                        // event, so back off briefly instead of spinning a core on its poll.
                        thread::sleep(std::time::Duration::from_micros(50));
                    }
                } else {
                    self.scheduler.assert_idle()?;
                    let wait = self.idle_wait();
                    match self.receiver.recv_timeout(wait) {
                        Ok(message) => {
                            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                            {
                                self.idle_since = None;
                            }
                            self.enqueue_message(message);
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                            self.maybe_flush_cost_cache_idle();
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                }
            }
        }
        Ok(())
    }

    fn flush_store_evictions(&mut self) {
        let Some(store) = self.store.as_mut() else {
            let _ = self.scheduler.take_evictions();
            let _ = self.scheduler.take_evictions_lost();
            return;
        };
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
    }

    fn poll_admin_command<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let command = match self.admin_rx.try_recv() {
            Ok(command) => command,
            Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => {
                return Ok(false);
            }
        };
        self.handle_admin_command(executor, command)?;
        Ok(true)
    }

    fn handle_admin_command<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        command: AdminCommand,
    ) -> Result<()> {
        match command {
            AdminCommand::CacheReset(reply) => {
                if self.sleeping_level().is_some() {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                    return Ok(());
                }
                let result = self.scheduler.reset_prefix_cache();
                self.flush_store_evictions();
                self.update_metrics();
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::Sleep {
                level,
                timeout,
                reply,
            } => {
                let result = self.handle_sleep(executor, level, timeout);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                // Clear worker health BEFORE sending a fatal reply so HTTP handlers never
                // observe stale healthy=true and re-enable admission during unwind.
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
            AdminCommand::Wake(reply) => {
                let result = self.handle_wake(executor);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
        }
    }

    fn handle_sleep<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        let result = self.handle_sleep_inner(executor, level, timeout);
        if self.sleeping_level().is_none() {
            self.draining_for_sleep = false;
        }
        result
    }

    fn handle_sleep_inner<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "VMM GPU sleep is not configured for this runtime",
                )
            })?;
        if executor.is_multi_host() && executor.manifest().async_transfers.is_some() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "GPU sleep for cores declaring Execution.async_transfers is unsupported on multi-host distributed clusters because wake-time startup tuning replay is not yet coordinated across hosts",
            ));
        }
        if let Some(current) = self.sleeping_level() {
            if current == level {
                let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(SleepReport {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                    evicted_checkpoints: 0,
                    evicted_pages: 0,
                });
            }
            if current == crate::execution::SleepLevel::Level2
                && level == crate::execution::SleepLevel::Level1
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "server is already sleeping at level 2; wake before sleeping at level 1",
                ));
            }
            // Level 1 -> Level 2 downgrade while already sleeping.
            controller.validate(level)?;
            executor.validate_peers_sleep(level)?;
            let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
            // Run local downgrade first: rank 0 prepares all tuning slices before mutating, so a
            // recoverable host OOM leaves rank 0 and every peer untouched at level 1.
            let local = controller.sleep(level)?;
            let peer = match executor.downgrade_peers(timeout) {
                Ok(peer) => peer,
                Err(err) => {
                    // Rank 0 already dropped its level-1 host backups; fail closed rather than
                    // leaving rank 0 at level 2 while peers stay at level 1.
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "multi-rank level-1 -> level-2 downgrade failed on peers after rank 0 committed: {err}"
                        ),
                    ));
                }
            };
            let reclaimed_bytes = local
                .reclaimed_bytes
                .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
            let kept_mapped_bytes = local
                .kept_mapped_bytes
                .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
            let host_backup_bytes = local
                .host_backup_bytes
                .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
            self.set_sleep_status(crate::execution::SleepStatus {
                is_sleeping: true,
                level: Some(level.as_u8()),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
            });
            return Ok(SleepReport {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
                evicted_checkpoints: 0,
                evicted_pages: 0,
            });
        }
        controller.validate(level)?;
        let started = std::time::Instant::now();
        // Drain any remaining requests or in-flight GPU frames before touching VMM mappings.
        while !self.pending.is_empty()
            || !self.parked.is_empty()
            || self.active.iter().any(Option::is_some)
            || self.omni.as_ref().is_some_and(|omni| {
                !omni.waiting.is_empty() || omni.active.iter().any(Option::is_some)
            })
            || self.scheduler.diffusion_active_count() > 0
            || self.scheduler.diffusion_retiring_count() > 0
            || executor.outstanding() > 0
            || self.kv_migration.is_some()
        {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            }
            if started.elapsed() >= timeout {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "timed out waiting for active requests to drain before sleep",
                ));
            }
            let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            };
            while let Some(completion) = executor.poll()? {
                if self.scheduler.is_diffusion_submission(completion.fence) {
                    self.complete_diffusion(completion)?;
                } else {
                    let kind = executor.manifest().graphs[completion.graph_index].kind;
                    self.complete(kind, completion)?;
                }
                progress = true;
            }
            progress |= self.poll_kv_migration(executor)?;
            progress |= self.publish()?;
            progress |= self.service_store()?;
            // Skip tier migration while draining requests right before unmapping the KV cache.
            progress |= self.admit_waiting::<E>(None)?;
            let (step, planned) = self.plan_unified()?;
            progress |= planned;
            if let Some(step) = step {
                let submitted = match step {
                    crate::scheduler::UnifiedPlan::Text(text_plan) => {
                        self.submit(executor, &text_plan)?
                    }
                    crate::scheduler::UnifiedPlan::Diffusion(diff_plan) => {
                        self.submit_diffusion(executor, &diff_plan)?
                    }
                };
                progress |= submitted;
            }
            if !progress {
                if executor.outstanding() > 0 {
                    if !executor.park() {
                        std::hint::spin_loop();
                    }
                    thread::yield_now();
                } else {
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
        // Validate peer ranks once idle BEFORE draining Selene / evicting GPU KV cache or
        // unmapping any memory.
        executor.validate_peers_sleep(level)?;
        // Drain any in-flight Selene host prefix-cache copy-outs, restores, and exports while
        // refusing new export pins so GPU KV cache can be evicted completely without UAF.
        if self.store.is_some() {
            self.draining_for_sleep = true;
            // Discard pending/deferred outbound publications before draining so in-flight
            // completions never trigger new outbound store submissions during sleep drain.
            let _ = self.scheduler.take_publications();
            self.deferred_stores.clear();
            self.queue_retry_seq.clear();
            self.deferred_copyouts.clear();
            self.yield_capture_priority = false;
            loop {
                let _ = self.service_store()?;
                let stats = self.store.as_ref().unwrap().stats();
                if stats.outbound_in_flight == 0
                    && stats.inbound_in_flight == 0
                    && self.exports.is_empty()
                {
                    break;
                }
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                }
                if started.elapsed() >= timeout {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "timed out waiting for host prefix-cache transfers to drain before sleep",
                    ));
                }
                thread::sleep(std::time::Duration::from_millis(1));
            }
            self.deferred_stores.clear();
            self.queue_retry_seq.clear();
            self.deferred_copyouts.clear();
            self.yield_capture_priority = false;
        }
        let reset = self.scheduler.reset_prefix_cache()?;
        self.flush_store_evictions();
        self.metrics.scheduler(self.scheduler.stats());
        if reset.remaining_checkpoints != 0 || !self.scheduler.prefix_cache_empty() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "cannot sleep while {} GPU prefix-cache checkpoints remain pinned",
                    reset.remaining_checkpoints
                ),
            ));
        }
        self.scheduler.assert_idle()?;
        executor.synchronize_idle()?;
        let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
        let peer = executor.sleep_peers(level, timeout)?;
        let local = match controller.sleep(level) {
            Ok(local) => local,
            Err(err) => {
                // If peers slept and rank 0 rejected with a recoverable admission/OOM rollback,
                // wake peers back up so the cluster returns cleanly to awake.
                if peer.is_some()
                    && matches!(err, Error::Admission(_))
                    && let Err(wake_err) =
                        executor.wake_peers(level, std::time::Duration::from_secs(600))
                {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "sleep rollback failed to wake already-sleeping peers after rank 0 rejected ({err}): {wake_err}"
                        ),
                    ));
                }
                return Err(err);
            }
        };
        let reclaimed_bytes = local
            .reclaimed_bytes
            .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
        let kept_mapped_bytes = local
            .kept_mapped_bytes
            .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
        let host_backup_bytes = local
            .host_backup_bytes
            .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
        self.set_sleep_status(crate::execution::SleepStatus {
            is_sleeping: true,
            level: Some(level.as_u8()),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        });
        Ok(SleepReport {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            evicted_checkpoints: reset.evicted_checkpoints,
            evicted_pages: reset.evicted_pages,
        })
    }

    fn handle_wake<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<WakeReport> {
        let Some(current_level) = self.sleeping_level() else {
            self.draining_for_sleep = false;
            return Ok(WakeReport { restored_bytes: 0 });
        };
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "VMM GPU sleep controller missing during wake",
                )
            })?;
        let wake_timeout = std::time::Duration::from_secs(600);
        let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
        let peer = executor.wake_peers(current_level, wake_timeout)?;
        let local = match controller.wake() {
            Ok(local) => local,
            Err(err) => {
                // If peers woke and rank 0 hit a recoverable CUDA OOM rollback, return peers to
                // sleep so the cluster stays consistently sleeping and retryable.
                if peer.is_some()
                    && matches!(err, Error::Admission(_))
                    && let Err(resleep_err) = executor.sleep_peers(current_level, wake_timeout)
                {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "wake rollback failed to re-sleep already-awake peers after rank 0 rejected ({err}): {resleep_err}"
                        ),
                    ));
                }
                return Err(err);
            }
        };
        let restored_bytes = local
            .restored_bytes
            .saturating_add(peer.map_or(0, |p| p.restored_bytes));
        self.draining_for_sleep = false;
        self.set_sleep_status(crate::execution::SleepStatus::default());
        Ok(WakeReport { restored_bytes })
    }

    fn sleep_step<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<std::ops::ControlFlow<()>> {
        self.poll_sleep_channels(|worker, command| worker.handle_admin_command(executor, command))
    }

    fn poll_sleep_channels(
        &mut self,
        handle_admin: impl FnOnce(&mut Self, AdminCommand) -> Result<()>,
    ) -> Result<std::ops::ControlFlow<()>> {
        // Reject any stray requests queued concurrently while sleeping.
        loop {
            match self.receiver.try_recv() {
                Ok(WorkerMessage::Text(group)) => {
                    let err = Error::admission(AdmissionError::Unavailable, "server is sleeping");
                    for incoming in group {
                        incoming.reject_admission(err.clone());
                    }
                }
                Ok(WorkerMessage::Diffusion(group)) => {
                    let err = Error::admission(AdmissionError::Unavailable, "server is sleeping");
                    for incoming in group {
                        if !incoming.is_cancelled() {
                            incoming.fail(err.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        if self.store.is_some() {
            let _ = self.service_store()?;
        }
        match self
            .admin_rx
            .recv_timeout(std::time::Duration::from_millis(10))
        {
            Ok(command) => {
                handle_admin(self, command)?;
                Ok(std::ops::ControlFlow::Continue(()))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(std::ops::ControlFlow::Continue(())),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(std::ops::ControlFlow::Break(())),
        }
    }

    fn idle_wait(&self) -> std::time::Duration {
        if self
            .store
            .as_ref()
            .is_some_and(|store| store.stats().inbound_in_flight > 0)
            || self.preparing_image.is_some()
            || self.scheduler.stats().inbound_waiting > 0
            || self.omni.as_ref().is_some_and(|omni| !omni.waiting.is_empty())
            || self.scheduler.diffusion_active_count() > 0
            || self.scheduler.diffusion_retiring_count() > 0
        {
            return std::time::Duration::from_micros(50);
        }
        let now = std::time::Instant::now();
        if self
            .pending
            .iter()
            .any(|incoming| incoming.awaits_pool(now))
            || self
                .parked
                .iter()
                .any(|(incoming, _)| incoming.awaits_pool(now))
        {
            std::time::Duration::from_micros(100)
        } else {
            std::time::Duration::from_millis(2)
        }
    }

    fn attach_store(&mut self, store: Option<Box<dyn flare_selene::HostStore>>) {
        self.store_pooled = store.as_ref().is_some_and(|store| store.pooled());
        self.store_in_flight = false;
        if store.is_some() {
            self.scheduler.enable_publications();
            self.scheduler.enable_evictions();
        }
        self.store = store;
    }

    fn enqueue_message(&mut self, message: WorkerMessage) {
        match message {
            WorkerMessage::Text(requests) => self.enqueue(requests),
            WorkerMessage::Diffusion(batch) => {
                if let Some(omni) = self.omni.as_mut() {
                    for item in batch {
                        if item.is_cancelled() {
                            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                        } else {
                            omni.waiting.push_back(item);
                        }
                    }
                } else {
                    let error = Error::admission(
                        AdmissionError::Feature,
                        "image generation is not supported by this model core",
                    );
                    for item in batch {
                        if !item.is_cancelled() {
                            item.fail(error.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }

    /// True iff `service_store()` may pin/unpin checkpoints or wake an inbound request before
    /// `plan()`/`submit()`. When false, `service_store()` can safely run immediately after
    /// `submit()` overlapped behind GPU execution with identical scheduler semantics.
    fn store_needs_pre_plan(&self) -> bool {
        self.store.is_some()
            && (self.store_pooled
                || self.store_in_flight
                || !self.exports.is_empty()
                || !self.deferred_stores.is_empty()
                || !self.deferred_copyouts.is_empty()
                || self.scheduler.has_pending_publications()
                || self.scheduler.has_inbound_waiting())
    }

    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    fn attach_cost_cache(&mut self, cache: cost_cache::Cache) {
        self.graph_cost_cache = Some(cache);
        self.last_saved_cost_revision = self.scheduler.graph_cost_revision();
        self.cost_cache_retry_after = None;
        self.cost_cache_backoff = std::time::Duration::from_secs(10);
    }

    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    fn take_cost_cache(&mut self) -> Option<cost_cache::Cache> {
        self.graph_cost_cache.take()
    }

    /// Atomically persist newly measured graph durations once the server has been
    /// completely idle for 2 seconds, with exponential backoff on `save()` errors so idle
    /// polling never busy-loops at 500 Hz.
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    fn maybe_flush_cost_cache_idle(&mut self) {
        const IDLE_FLUSH_GRACE: std::time::Duration = std::time::Duration::from_secs(2);
        const INITIAL_BACKOFF: std::time::Duration = std::time::Duration::from_secs(10);
        const MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(300);
        let Some(cache) = self.graph_cost_cache.as_ref() else {
            return;
        };
        if !self.pending.is_empty()
            || !self.parked.is_empty()
            || self.active.iter().any(Option::is_some)
            || self.omni.as_ref().is_some_and(|omni| {
                !omni.waiting.is_empty() || omni.active.iter().any(Option::is_some)
            })
            || self.scheduler.diffusion_active_count() > 0
            || self.scheduler.diffusion_retiring_count() > 0
        {
            self.idle_since = None;
            return;
        }
        let revision = self.scheduler.graph_cost_revision();
        if revision == self.last_saved_cost_revision {
            return;
        }
        let now = std::time::Instant::now();
        if self.cost_cache_retry_after.is_some_and(|retry| now < retry) {
            return;
        }
        let since = *self.idle_since.get_or_insert(now);
        if now.saturating_duration_since(since) < IDLE_FLUSH_GRACE {
            return;
        }
        match cache.save(&self.scheduler) {
            Ok(_) => {
                self.last_saved_cost_revision = revision;
                self.idle_since = None;
                self.cost_cache_retry_after = None;
                self.cost_cache_backoff = INITIAL_BACKOFF;
            }
            Err(_) => {
                let backoff = self.cost_cache_backoff.max(INITIAL_BACKOFF);
                self.cost_cache_retry_after = Some(now + backoff);
                self.cost_cache_backoff = (backoff * 2).min(MAX_BACKOFF);
                self.idle_since = None;
            }
        }
    }

    /// Queue arriving requests, grouping intra-batch shared-prompt siblings behind
    /// their first live request when the scheduler has snapshot capacity, and
    /// starting pool lookups for eligible entries.
    fn enqueue(&mut self, mut requests: Vec<Incoming>) {
        self.group_fanout_batch(&mut requests);
        self.begin_pool_lookups(&mut requests);
        self.pending.extend(requests);
    }

    /// Groups identical multi-token prompts arriving in the same batch so one leader
    /// runs prompt prefill (and publishes its prompt-end checkpoint) before
    /// siblings admit and restore directly into `Restore -> Resume`.
    fn group_fanout_batch(&mut self, requests: &mut [Incoming]) {
        if requests.len() < 2 || self.scheduler.snapshot_capacity() == 0 {
            return;
        }
        let mut leaders: std::collections::HashMap<u64, Vec<(usize, Option<u64>)>> =
            std::collections::HashMap::with_capacity(requests.len());
        for i in 0..requests.len() {
            // A 1-token prompt has no multi-token prefix to amortize over Snapshot + Restore.
            if requests[i].is_cancelled() || requests[i].prompt.tokens.len() < 2 {
                continue;
            }
            let hash = fanout_prompt_hash(&requests[i]);
            let bucket = leaders.entry(hash).or_default();
            if !requests[i].prompt.prompt_logprobs
                && let Some(entry) = bucket.iter_mut().find(|(leader_idx, _)| {
                    let leader = &requests[*leader_idx];
                    leader.prompt.tokens == requests[i].prompt.tokens
                        && leader.prompt.conditioning == requests[i].prompt.conditioning
                        && leader.prompt.core_parameters == requests[i].prompt.core_parameters
                        && leader.effective_cache_salt() == requests[i].effective_cache_salt()
                        && leader.prompt.data.language_index
                            == requests[i].prompt.data.language_index
                        && leader.prompt.data.audio_reference.as_ref().map(|a| {
                            (a.sample_rate, a.channels, a.samples_per_channel, a.planar.len())
                        }) == requests[i].prompt.data.audio_reference.as_ref().map(|a| {
                            (a.sample_rate, a.channels, a.samples_per_channel, a.planar.len())
                        })
                })
            {
                let group = *entry.1.get_or_insert_with(|| {
                    self.next_fanout_group += 1;
                    self.next_fanout_group
                });
                requests[entry.0].fanout_leader = Some(group);
                requests[i].blocked = Some(AdmissionBlock::GroupLeader(group));
                continue;
            }
            bucket.push((i, None));
        }
    }

    /// Releases intra-batch fan-out followers once their leader has finished
    /// prompt preparation and any prompt-end snapshot (or left the pipeline via
    /// cancellation, rejection, or error).
    fn reconcile_fanout_groups(&mut self) {
        if !self.pending.iter().any(Incoming::is_group_follower)
            && !self
                .active
                .iter()
                .flatten()
                .any(|active| active.incoming.fanout_leader.is_some())
        {
            return;
        }
        let mut live_leaders = std::collections::HashSet::new();
        for incoming in &self.pending {
            if let Some(group) = incoming.fanout_leader
                && !incoming.is_cancelled()
            {
                live_leaders.insert(group);
            }
        }
        for (incoming, _) in &self.parked {
            if let Some(group) = incoming.fanout_leader
                && !incoming.is_cancelled()
            {
                live_leaders.insert(group);
            }
        }
        for active in self.active.iter_mut().flatten() {
            let Some(group) = active.incoming.fanout_leader else {
                continue;
            };
            let still_preparing = !active.incoming.is_cancelled()
                && self.scheduler.request(active.request).is_ok_and(|live| {
                    live.error_code.is_none()
                        && live.phase != RequestPhase::Finishing
                        && (live.consumed_tokens < live.prompt_tokens as u64
                            || matches!(live.phase, RequestPhase::Inbound | RequestPhase::Snapshot))
                });
            if still_preparing {
                live_leaders.insert(group);
            } else {
                active.incoming.fanout_leader = None;
            }
        }
        for incoming in &mut self.pending {
            if let Some(AdmissionBlock::GroupLeader(group)) = incoming.blocked
                && (incoming.is_cancelled() || !live_leaders.contains(&group))
            {
                incoming.blocked = None;
            }
        }
    }

    /// Starts a pool lookup for each request that will consult the store. Nothing
    /// is built unless the store shares prefixes.
    fn begin_pool_lookups(&mut self, requests: &mut [Incoming]) {
        let Some(store) = self.store.as_mut().filter(|store| store.pooled()) else {
            return;
        };
        for incoming in requests {
            if incoming.is_group_follower() {
                continue;
            }
            begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
        }
    }

    fn close_store(&mut self, shutdown: &mut Shutdown) {
        close_store(self.store.take(), shutdown);
    }

    fn clear_active_slot(&mut self, slot: usize) -> Option<Active<'a>> {
        let removed = clear_active_entry(
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
            slot,
        )?;
        if removed.async_grammar
            && let Some(controller) = &self.grammar_delivery
        {
            controller.unregister_slot(slot, removed.request.generation);
        }
        Some(removed)
    }

    fn complete_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        loop {
            let Some(worker) = self.image_preparation.as_ref() else {
                break;
            };
            let result = match worker.receiver.as_ref().unwrap().try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err("image preparation worker disconnected".into());
                }
            };
            let (handle, prepared) = result;
            let slot = handle.slot as usize;
            if let Some(active) = self
                .active
                .get_mut(slot)
                .and_then(Option::as_mut)
                .filter(|active| active.request == handle)
            {
                match prepared {
                    Ok(Some(images)) => {
                        active.prepared_image = Some(images);
                        self.scheduler.conditioned_inputs_ready(handle, true)?;
                    }
                    Ok(None) => {
                        self.preparing_image = None;
                    }
                    Err(error) => {
                        self.preparing_image = None;
                        self.scheduler.cancel(handle)?;
                        let active = self.clear_active_slot(slot).unwrap();
                        active.incoming.fail(error);
                    }
                }
            } else if let Some(active_diff) = self
                .omni
                .as_mut()
                .and_then(|omni| omni.active.get_mut(slot))
                .and_then(Option::as_mut)
                .filter(|active| active.handle == handle)
            {
                match prepared {
                    Ok(Some(images)) => {
                        active_diff.prepared_image = Some(images);
                        self.scheduler
                            .diffusion_conditioned_inputs_ready(handle, true)?;
                    }
                    Ok(None) => {
                        self.preparing_image = None;
                    }
                    Err(error) => {
                        self.preparing_image = None;
                        let _ = self.scheduler.cancel_diffusion(handle);
                        let removed = self.omni.as_mut().unwrap().active[slot].take().unwrap();
                        removed.incoming.fail(error);
                        self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                if self.preparing_image == Some(handle) {
                    self.preparing_image = None;
                }
                continue;
            }
            progress = true;
        }
        Ok(progress)
    }

    fn drain_and_reap(&mut self) -> Result<std::ops::ControlFlow<(), bool>> {
        let now_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(now_ns)?;
        let mut progress = self.complete_image_preparation()?;
        self.pending.retain(|request| {
            let cancelled = request.cancelled.load(Ordering::Acquire);
            if cancelled {
                request.record_cancelled();
                progress = true;
            }
            !cancelled
        });
        let queue_limit = if self.omni.is_some() {
            self.queue_capacity + self.config.limits.max_active
        } else {
            self.queue_capacity
        };
        while self.pending.len() + self.omni.as_ref().map_or(0, |o| o.waiting.len()) < queue_limit {
            match self.receiver.try_recv() {
                Ok(message) => {
                    self.enqueue_message(message);
                    progress = true;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        self.parked.retain(|(incoming, parked)| {
            let cancelled = incoming.cancelled.load(Ordering::Acquire);
            if cancelled {
                incoming.finish_cancelled(parked.carried);
                progress = true;
            }
            !cancelled
        });
        for slot in 0..self.active.len() {
            if self.active[slot]
                .as_ref()
                .is_some_and(|a| a.incoming.cancelled.load(Ordering::Acquire))
            {
                let active = self.clear_active_slot(slot).unwrap();
                let live = self.scheduler.request(active.request)?;
                let generated = active
                    .pending_one_shot_park
                    .as_ref()
                    .map_or(live.generated_tokens, |park| park.emitted);
                active.incoming.finish_cancelled(Carried {
                    prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(live.prompt_tokens)),
                    generated_tokens: active.carried.generated_tokens + generated,
                    reused_prompt_tokens: Some(
                        active
                            .carried
                            .reused_prompt_tokens
                            .unwrap_or(live.reused_prompt_tokens()),
                    ),
                    ..active.carried
                });
                self.scheduler.cancel(active.request)?;
                progress = true;
            }
        }
        if let Some(omni) = self.omni.as_mut() {
            progress |= super::diffusion_runtime::reap_cancelled_diffusion(
                &mut self.scheduler,
                &mut omni.waiting,
                &mut omni.active,
                self.metrics,
                Some(&mut self.preparing_image),
            );
        }
        Ok(std::ops::ControlFlow::Continue(progress))
    }

    fn clear_kv_migration_blocks(&mut self) {
        for incoming in &mut self.pending {
            if matches!(incoming.blocked, Some(AdmissionBlock::KvMigration)) {
                incoming.blocked = None;
            }
        }
        for (incoming, _) in &mut self.parked {
            if matches!(incoming.blocked, Some(AdmissionBlock::KvMigration)) {
                incoming.blocked = None;
            }
        }
    }

    /// Non-blockingly poll completion of an in-flight asynchronous KV page migration and
    /// commit or abort its pinned checkpoints without draining the model execution stream.
    fn poll_kv_migration<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        if self.kv_migration.is_none() {
            return Ok(false);
        }
        let outcome = match executor.poll_kv_migration() {
            Ok(Some(outcome)) => outcome,
            Ok(None) => return Ok(false),
            Err(error) => {
                if let Some(in_flight) = self.kv_migration.take() {
                    self.clear_kv_migration_blocks();
                    let (InFlightKvMigration::Demotion { batch, .. }
                    | InFlightKvMigration::Promotion { batch, .. }) = in_flight;
                    let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                }
                return Err(error);
            }
        };
        let in_flight = self.kv_migration.take().unwrap();
        self.clear_kv_migration_blocks();
        match outcome.result {
            Ok(()) => {
                match in_flight {
                    InFlightKvMigration::Demotion { batch, .. } => {
                        let _ = self.scheduler.commit_device_demotion_batch_lenient(batch)?;
                    }
                    InFlightKvMigration::Promotion { batch, .. } => {
                        let _ = self.scheduler.commit_device_promotion_lenient(batch)?;
                    }
                }
                Ok(true)
            }
            Err(error) => {
                let (InFlightKvMigration::Demotion { batch, .. }
                | InFlightKvMigration::Promotion { batch, .. }) = in_flight;
                let _ = self
                    .scheduler
                    .abort_kv_migration_batch(batch, outcome.drained);
                Err(error)
            }
        }
    }

    /// Start a proactive low-watermark background demotion when free device VRAM dips below
    /// 10% on a two-tier host-VMM pool while no other migration is in flight. After an attempt
    /// finds no batch, later calls return without scanning until `run` observes progress.
    fn maybe_start_proactive_demotion<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<bool> {
        if self.kv_migration.is_some()
            || self.proactive_demotion_exhausted
            || self.draining_for_sleep
            || !executor.supports_kv_page_migration()
            || (executor.is_multi_host() && executor.outstanding() > 0)
        {
            return Ok(false);
        }
        let need = self.scheduler.proactive_demotion_pages();
        if need == 0 {
            return Ok(false);
        }
        let Some(batch) = self.scheduler.begin_device_demotion_batch_excluding(need, None)? else {
            self.proactive_demotion_exhausted = true;
            return Ok(false);
        };
        match executor.start_kv_migration(
            &batch.pairs,
            crate::offload::OffloadPriority::Background,
            batch.required_fence,
        ) {
            Ok(crate::execution::kv_migration::KvMigrationStart::Pending) => {
                self.kv_migration = Some(InFlightKvMigration::Demotion {
                    batch,
                    priority: crate::offload::OffloadPriority::Background,
                });
                Ok(true)
            }
            Ok(crate::execution::kv_migration::KvMigrationStart::Completed) => {
                let _ = self.scheduler.commit_device_demotion_batch_lenient(batch)?;
                Ok(true)
            }
            Err(error) => {
                // `start_kv_migration` may have dispatched to a peer or local worker before
                // returning an error; keep destination pages withheld until drain is confirmed.
                let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                Err(error)
            }
        }
    }

    /// Drive non-blocking urgent demotion and prefix-hit promotion for a feasible candidate
    /// admission without draining active decode frames.
    fn prepare_async_kv_migration_for_admission<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        spec: &RequestSpec,
        incoming: &Incoming,
    ) -> Result<AsyncKvMigrationStep> {
        const PROMOTE_BATCH_PAGES: usize = 256;
        let mut moved_any = false;
        loop {
            let Ok(plan) = self
                .scheduler
                .plan_admission_with_core_parameters_and_salt(
                    spec,
                    &incoming.prompt.core_parameters,
                    incoming.effective_cache_salt(),
                )
            else {
                return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
            };
            // Peek candidate Selene inbound restore so `inbound.pages` is budgeted into
            // `demote_need` before `admit_with_host_store` allocates writable pages.
            let inbound_probe = if incoming.host_lookup
                && !spec.prompt_logprobs
                && plan.resident_tokens() < plan.history().token_count()
                && let Some(store) = self.store.as_mut()
            {
                peek_inbound_for_migration(
                    &self.scheduler,
                    store.as_mut(),
                    spec,
                    &plan,
                    incoming,
                    self.prefill_rate,
                    &self.row_restore_latency,
                )
            } else {
                None
            };
            let Some(demand) = self
                .scheduler
                .device_admission_demand_for_plan(spec, &plan, inbound_probe.as_ref())
            else {
                return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
            };
            // Promotion fills only device pages beyond the request's writable reserve, so
            // demotion makes room for the reserve and the promotable prefix together.
            let device_capacity = self.scheduler.device_page_capacity() as usize;
            let promote_goal = demand
                .promotable_host_pages
                .min(device_capacity.saturating_sub(demand.reserve_pages));
            let target_device = if promote_goal == 0 {
                demand.tail_pages
            } else {
                demand.reserve_pages.saturating_add(promote_goal)
            }
            .min(device_capacity);
            let demote_need = target_device.saturating_sub(self.scheduler.free_device_page_count());
            let promote_possible = promote_goal > 0
                && demand.hit_checkpoint.is_some()
                && self.scheduler.free_device_page_count() > demand.reserve_pages;

            if let Some(in_flight) = &self.kv_migration {
                let wait_for_inflight = match in_flight {
                    InFlightKvMigration::Demotion { .. } => demote_need > 0,
                    InFlightKvMigration::Promotion { batch, hit_leaf } => {
                        // Promotion plans lie on one ancestor chain ordered root first, so a
                        // checkpoint descends from some plan exactly when it descends from
                        // the first.
                        debug_assert!(batch.plans.windows(2).all(|pair| {
                            self.scheduler
                                .checkpoint_has_ancestor(pair[1].checkpoint, pair[0].checkpoint)
                        }));
                        demote_need > 0
                            || demand.hit_checkpoint.is_some_and(|leaf| {
                                leaf == *hit_leaf
                                    || batch.plans.first().is_some_and(|root| {
                                        self.scheduler
                                            .checkpoint_has_ancestor(leaf, root.checkpoint)
                                    })
                            })
                    }
                };
                return Ok(if wait_for_inflight {
                    AsyncKvMigrationStep::Deferred { moved: moved_any }
                } else {
                    AsyncKvMigrationStep::Proceed { moved: moved_any }
                });
            }

            if demote_need > 0
                && let Some(batch) = self
                    .scheduler
                    .begin_device_demotion_batch_excluding(demote_need, demand.hit_checkpoint)?
            {
                match executor.start_kv_migration(
                    &batch.pairs,
                    crate::offload::OffloadPriority::Urgent,
                    batch.required_fence,
                ) {
                    Ok(crate::execution::kv_migration::KvMigrationStart::Pending) => {
                        self.kv_migration = Some(InFlightKvMigration::Demotion {
                            batch,
                            priority: crate::offload::OffloadPriority::Urgent,
                        });
                        return Ok(AsyncKvMigrationStep::Deferred { moved: true });
                    }
                    Ok(crate::execution::kv_migration::KvMigrationStart::Completed) => {
                        let _ = self.scheduler.commit_device_demotion_batch_lenient(batch)?;
                        moved_any = true;
                        continue;
                    }
                    Err(error) => {
                        let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                        return Err(error);
                    }
                }
            }

            if promote_possible && let Some(hit_leaf) = demand.hit_checkpoint {
                let budget = self
                    .scheduler
                    .free_device_page_count()
                    .saturating_sub(demand.reserve_pages)
                    .min(promote_goal)
                    .min(PROMOTE_BATCH_PAGES);
                if budget > 0
                    && let Some(batch) = self.scheduler.begin_device_promotion(hit_leaf, budget)?
                {
                    match executor.start_kv_migration(
                        &batch.pairs,
                        crate::offload::OffloadPriority::Urgent,
                        batch.required_fence,
                    ) {
                        Ok(crate::execution::kv_migration::KvMigrationStart::Pending) => {
                            self.kv_migration =
                                Some(InFlightKvMigration::Promotion { batch, hit_leaf });
                            return Ok(AsyncKvMigrationStep::Deferred { moved: true });
                        }
                        Ok(crate::execution::kv_migration::KvMigrationStart::Completed) => {
                            let moved = self.scheduler.commit_device_promotion_lenient(batch)?;
                            if moved == 0 {
                                return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
                            }
                            moved_any = true;
                            continue;
                        }
                        Err(error) => {
                            let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                            return Err(error);
                        }
                    }
                }
            }

            return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
        }
    }

    fn admit_waiting<E: RuntimeExecutor>(&mut self, mut executor: Option<&mut E>) -> Result<bool> {
        let mut progress = false;
        if self.omni.is_none() {
            loop {
                let (admitted, step_progress) =
                    self.try_admit_one_text(executor.as_deref_mut())?;
                progress |= step_progress;
                if !admitted {
                    break;
                }
            }
        } else {
            loop {
                let prefer_diffusion = self.admit_diffusion_next;
                let (first_admitted, first_progress) = if prefer_diffusion {
                    let ok = self.try_admit_one_diffusion()?;
                    (ok, ok)
                } else {
                    self.try_admit_one_text(executor.as_deref_mut())?
                };
                progress |= first_progress;
                if first_admitted {
                    self.admit_diffusion_next = !prefer_diffusion;
                    continue;
                }
                let (second_admitted, second_progress) = if prefer_diffusion {
                    self.try_admit_one_text(executor.as_deref_mut())?
                } else {
                    let ok = self.try_admit_one_diffusion()?;
                    (ok, ok)
                };
                progress |= second_progress;
                if second_admitted {
                    self.admit_diffusion_next = prefer_diffusion;
                    continue;
                }
                break;
            }
        }
        progress |= self.start_image_preparation()?;
        Ok(progress)
    }

    fn try_admit_one_diffusion(&mut self) -> Result<bool> {
        let Some(omni) = self.omni.as_mut() else {
            return Ok(false);
        };
        let now_ns = super::observation::monotonic_ns();
        super::diffusion_runtime::admit_one_diffusion(
            &mut self.scheduler,
            &mut omni.waiting,
            &mut omni.active,
            self.metrics,
            now_ns,
        )
    }

    #[cfg(test)]
    fn admit(&mut self) -> Result<std::ops::ControlFlow<(), bool>> {
        let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
            return Ok(std::ops::ControlFlow::Break(()));
        };
        progress |= self.admit_waiting::<RankExecutor>(None)?;
        Ok(std::ops::ControlFlow::Continue(progress))
    }

    fn try_admit_one_text<E: RuntimeExecutor>(
        &mut self,
        mut executor: Option<&mut E>,
    ) -> Result<(bool, bool)> {
        self.reconcile_fanout_groups();
        let mut progress = false;
        while self.scheduler.has_available_slot() {
            self.reconcile_fanout_groups();
            let now = std::time::Instant::now();
            for incoming in self.pending.iter_mut().chain(self.parked.iter_mut().map(|(incoming, _)| incoming)) {
                if incoming.is_group_follower() {
                    continue;
                }
                if incoming.pool_plan.is_none()
                    && let Some(store) = self.store.as_mut().filter(|store| store.pooled())
                {
                    begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
                }
                incoming.poll_pool_lookup();
                incoming.poll_restore_wait(now);
            }
            // Full scheduler stats would scan every cached checkpoint on each pass.
            let resources = (
                self.scheduler.completed(),
                self.scheduler.free_page_count(),
                self.scheduler.free_writable_page_count(),
                self.scheduler.free_snapshot_count(),
                self.scheduler.free_slot_count(),
                self.scheduler.free_audio_slot_count(),
            );
            let now = std::time::Instant::now();
            let eligible = |incoming: &Incoming| {
                !incoming
                    .blocked
                    .is_some_and(|block| block.is_blocked(resources))
                    && !incoming.awaits_pool(now)
            };
            let parked = self
                .parked
                .iter()
                .position(|(incoming, _)| eligible(incoming));
            let (mut incoming, parked, position) = match parked {
                Some(index) => {
                    let (incoming, parked) = self.parked.remove(index).unwrap();
                    (incoming, Some(parked), index)
                }
                None => {
                    let Some(index) = self.pending.iter().position(eligible) else {
                        break;
                    };
                    (self.pending.remove(index).unwrap(), None, index)
                }
            };
            if incoming.cancelled.load(Ordering::Acquire) {
                if let Some(parked) = &parked {
                    incoming.finish_cancelled(parked.carried);
                } else {
                    incoming.record_cancelled();
                }
                continue;
            }
            if incoming.prompt.logprobs && self.config.max_top_logprobs == 0 {
                incoming.reject_admission("logprobs are not available in this model core".into());
                continue;
            }
            if incoming.prompt.data.audio_reference.is_some()
                && !self.scheduler.has_available_audio_slot()
            {
                incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                match parked {
                    Some(parked) => self.parked.insert(position, (incoming, parked)),
                    None => self.pending.insert(position, incoming),
                }
                continue;
            }
            let mut plan_refreshed = if let Some(store) =
                self.store.as_mut().filter(|store| store.pooled())
            {
                begin_pool_lookup(&mut self.scheduler, store.as_mut(), &mut incoming)
            } else {
                false
            };
            if incoming.awaits_pool(std::time::Instant::now()) {
                match parked {
                    Some(parked) => self.parked.insert(position, (incoming, parked)),
                    None => self.pending.insert(position, incoming),
                }
                continue;
            }
            let pending_pool_answer = incoming.pool_lookup.as_ref().is_some_and(|ticket| {
                matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            });
            let checkpoint_accounting = parked.as_ref().map(|parked| parked.checkpoint_accounting.clone());
            let async_grammar_available = if incoming.prompt.prompt_logprobs {
                self.async_grammar_covers_scored
            } else {
                self.async_grammar_covers_standard
            };
            let use_async_grammar = async_grammar_available
                && incoming.prompt.grammar.is_some()
                && incoming.one_shot_mask.is_none();
            let spec = incoming.spec();
            let grammar_mask_active = incoming.prompt.grammar.is_some() && !use_async_grammar;
            self.scheduler
                .advance_to(super::observation::monotonic_ns())?;
            let mut moved_any = false;
            if let Some(exec) = executor
                .as_deref_mut()
                .filter(|e| {
                    e.supports_kv_page_migration()
                        && (!e.is_multi_host() || e.outstanding() == 0)
                })
                && self.scheduler.has_host_kv_tier()
            {
                match self.prepare_async_kv_migration_for_admission(
                    exec,
                    &spec,
                    &incoming,
                )? {
                    AsyncKvMigrationStep::Proceed { moved } => {
                        moved_any |= moved;
                        if moved {
                            // Synchronous migration (e.g. multi-host Parallel promotion) may have
                            // replaced checkpoint page IDs and freed the prior host pages; force
                            // `admit_with_host_store` to refresh any cached `incoming.pool_plan`.
                            plan_refreshed = false;
                        }
                    }
                    AsyncKvMigrationStep::Deferred { moved } => {
                        progress |= moved;
                        incoming.blocked = Some(AdmissionBlock::KvMigration);
                        match parked {
                            Some(parked) => self.parked.insert(position, (incoming, parked)),
                            None => self.pending.insert(position, incoming),
                        }
                        continue;
                    }
                }
            }
            let effective_cache_salt = incoming
                .derived_cache_salt
                .as_deref()
                .or_else(|| incoming.prompt.cache_salt());
            let admission = if let Some(store) =
                self.store.as_mut().filter(|_| incoming.host_lookup && !spec.prompt_logprobs)
            {
                admit_with_host_store(
                    &mut self.scheduler,
                    store.as_mut(),
                    HostAdmissionProbe {
                        spec,
                        prefill_spans: &incoming.prompt.data.spans,
                        conditioned_images: &incoming.prompt.conditioned_inputs,
                        core_parameters: &incoming.prompt.core_parameters,
                        cache_salt: effective_cache_salt,
                        pool_lookup: incoming.pool_lookup.as_ref(),
                        queued_plan: incoming.pool_plan.as_ref(),
                        plan_refreshed,
                        accounting: checkpoint_accounting,
                    },
                    self.prefill_rate,
                    &mut self.row_restore_latency,
                    self.metrics,
                    &mut incoming.restore_wait,
                )
            } else {
                admit_with_checkpoint_accounting(
                    &mut self.scheduler,
                    spec,
                    &incoming.prompt.core_parameters,
                    effective_cache_salt,
                    checkpoint_accounting,
                )
                .map(|handle| HostAdmission::Admitted(handle, None))
            };
            progress |= moved_any;
            let handle = match admission {
                Ok(HostAdmission::Admitted(handle, outcome)) => {
                    if outcome.is_some() {
                        incoming.host_lookup_outcome = outcome;
                    }
                    handle
                }
                Ok(HostAdmission::DeferredStoreInbound) => {
                    incoming.blocked = Some(AdmissionBlock::StoreInbound);
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                    continue;
                }
                // Pages are short: wait for running requests to finish or yield theirs.
                Err(Error::Admission(AdmissionError::Capacity(_))) => {
                    incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                    continue;
                }
                Err(error) => {
                    incoming.reject_admission(error);
                    continue;
                }
            };
            incoming.blocked = None;
            if self.scheduler.request(handle)?.phase == RequestPhase::Inbound {
                self.store_in_flight = true;
            }
            if incoming.fanout_leader.is_some() {
                self.scheduler.require_prompt_endpoint_checkpoint(handle)?;
            }
            if incoming.prompt.defer_uneconomical_anchor {
                self.scheduler.set_defer_uneconomical_anchor(handle)?;
            }
            self.scheduler.set_arrival(
                handle,
                incoming.arrival_ns,
                parked.as_ref().and_then(|parked| parked.carried.last_output_ns),
            )?;
            let slot = handle.slot as usize;
            if let Err(error) = self
                .scheduler
                .set_prefill_spans(handle, &incoming.prompt.data.spans)
            {
                self.scheduler.cancel(handle)?;
                incoming.fail(error);
                continue;
            }
            if incoming.prompt.data.audio_reference.is_some() {
                if let Err(error) = self.scheduler.assign_audio_input(handle) {
                    self.scheduler.cancel(handle)?;
                    if matches!(error, Error::Admission(AdmissionError::Capacity(_))) {
                        incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                        match parked {
                            Some(parked) => self.parked.insert(position, (incoming, parked)),
                            None => self.pending.insert(position, incoming),
                        }
                    } else {
                        incoming.fail(error);
                    }
                    continue;
                }
            }
            let consumed = self.scheduler.request(handle)?.consumed_tokens as usize;
            for image in incoming
                .prompt
                .conditioned_inputs
                .iter()
                .filter(|image| image.token_span.end <= consumed)
            {
                image.release_decoded();
            }
            let selected_images: Vec<_> = incoming
                .prompt
                .conditioned_inputs
                .iter()
                .filter(|input| input.token_span.end > consumed)
                .cloned()
                .collect();
            let inputs = conditioned_inputs_from_images(&selected_images);
            if let Err(error) = self.scheduler.set_conditioned_inputs(handle, &inputs) {
                self.scheduler.cancel(handle)?;
                if matches!(error, Error::Admission(AdmissionError::Capacity(_))) {
                    incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                } else {
                    incoming.fail(error);
                }
                continue;
            }
            let initial_prompt_tokens = parked
                .as_ref()
                .and_then(|parked| parked.carried.prompt_tokens)
                .unwrap_or(incoming.prompt.tokens.len());
            let request_admission = match crate::model::Admission::from_continuation_with_mask(
                self.config,
                handle,
                &incoming.prompt,
                initial_prompt_tokens,
                incoming.prompt.ignore_eos,
                grammar_mask_active,
                incoming.one_shot_mask.clone(),
            ) {
                Ok(admission) => admission,
                Err(error) => {
                    self.scheduler.cancel(handle)?;
                    incoming.fail(error);
                    progress = true;
                    continue;
                }
            };
            let parked = match parked {
                Some(parked) => parked,
                None => {
                    let stops = match super::stops::TokenStops::new(
                        incoming.prompt.stop_sequences.clone(),
                        self.config.contract.vocabulary,
                    ) {
                        Ok(stops) => stops,
                        Err(error) => {
                            self.scheduler.cancel(handle)?;
                            incoming.fail(error);
                            progress = true;
                            continue;
                        }
                    };
                    let text_stops = if incoming.prompt.stop_strings.is_empty() {
                        None
                    } else {
                        match super::stops::TextStops::new(
                            self.frontend,
                            incoming.prompt.stop_strings.clone(),
                        ) {
                            Ok(mut stops) => {
                                if incoming.prompt.logprobs {
                                    stops.track(self.frontend);
                                }
                                Some(stops)
                            }
                            Err(error) => {
                                self.scheduler.cancel(handle)?;
                                incoming.fail(error);
                                progress = true;
                                continue;
                            }
                        }
                    };
                    Parked {
                        parked: None,
                        stops,
                        text_stops,
                        last_token: None,
                        carried: Carried::default(),
                        checkpoint_accounting: Default::default(),
                        reasoning: incoming.prompt.reasoning_cut.as_mut().map(|cut| {
                            super::output::Decoder::new(
                                self.frontend,
                                &self.config.eos_token_ids,
                                cut.output.take(),
                            )
                        }),
                        held_logprobs: VecDeque::new(),
                    }
                }
            };
            self.admissions[slot] = Some(request_admission);
            if let Err(error) = self.scheduler.set_grammar_async(handle, use_async_grammar) {
                self.admissions[slot] = None;
                self.scheduler.cancel(handle)?;
                incoming.fail(error);
                progress = true;
                continue;
            }
            if use_async_grammar
                && let Some(controller) = &self.grammar_delivery
                && let Some(grammar) = incoming.prompt.grammar.take()
            {
                if let Err(error) =
                    controller.register_slot(slot, handle.generation, Box::new(grammar))
                {
                    self.admissions[slot] = None;
                    self.scheduler.cancel(handle)?;
                    incoming.fail(error);
                    progress = true;
                    continue;
                }
            }
            if !incoming.readmitted {
                self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
                incoming.record.max_tokens = incoming.prompt.max_new_tokens
                    .saturating_add(incoming.prompt.reasoning_cut.as_ref().map_or(0, |cut| cut.after));
            }
            if !pending_pool_answer {
                incoming.clear_pool_lookup();
            }
            incoming.restore_wait = RestoreWait::default();
            incoming.notify_admission(Ok(()));
            self.active[slot] = Some(Active {
                request: handle,
                stops: parked.stops,
                text_stops: parked.text_stops,
                incoming,
                last_token: parked.last_token,
                next_image: 0,
                selected_images,
                prepared_image: None,
                carried: parked.carried,
                checkpoint_accounting: self.scheduler.request(handle)?.checkpoint_accounting(),
                held_logprobs: parked.held_logprobs,
                reasoning: parked.reasoning,
                pending_one_shot_park: None,
                async_grammar: use_async_grammar,
            });
            return Ok((true, true));
        }
        Ok((false, progress))
    }

    fn start_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        if self.preparing_image.is_none() {
            if let Some(preparation) = &self.image_preparation {
                let total_slots = self
                    .active
                    .len()
                    .max(self.omni.as_ref().map_or(0, |o| o.active.len()));
                if total_slots == 0 {
                    return Ok(false);
                }
                for offset in 0..total_slots {
                    let slot = (self.image_preparation_cursor + offset) % total_slots;
                    let candidate = if let Some(active) =
                        self.active.get(slot).and_then(Option::as_ref)
                    {
                        if self.scheduler.request(active.request)?.phase == RequestPhase::Inbound {
                            None
                        } else if active.next_image
                            >= self
                                .scheduler
                                .request(active.request)?
                                .conditioned_input_end()
                        {
                            None
                        } else {
                            active.selected_images.get(active.next_image).map(|image| {
                                (
                                    active.request,
                                    image.clone(),
                                    active.incoming.cancelled.clone(),
                                )
                            })
                        }
                    } else if let Some(active_diff) = self
                        .omni
                        .as_ref()
                        .and_then(|omni| omni.active.get(slot))
                        .and_then(Option::as_ref)
                    {
                        if !self.scheduler.diffusion_awaits_vision(active_diff.handle)
                            || active_diff.prepared_image.is_some()
                        {
                            None
                        } else {
                            active_diff
                                .incoming
                                .request
                                .vision_images
                                .get(active_diff.next_image)
                                .map(|image| {
                                    (
                                        active_diff.handle,
                                        image.clone(),
                                        active_diff.incoming.cancelled_handle(),
                                    )
                                })
                        }
                    } else {
                        None
                    };
                    let Some(job) = candidate else {
                        continue;
                    };
                    let handle = job.0;
                    match preparation.sender.as_ref().unwrap().try_send(job) {
                        Ok(()) => {
                            self.preparing_image = Some(handle);
                            self.image_preparation_cursor = (slot + 1) % total_slots;
                            progress = true;
                            break;
                        }
                        Err(mpsc::TrySendError::Full(_)) => break,
                        Err(mpsc::TrySendError::Disconnected(_)) => {
                            return Err("image preparation worker disconnected".into());
                        }
                    }
                }
            }
        }
        Ok(progress)
    }

    fn complete_diffusion(&mut self, completion: crate::execution::FrameCompletion) -> Result<()> {
        self.check_async_transfers()?;
        let now_ns = super::observation::monotonic_ns();
        let omni = self
            .omni
            .as_mut()
            .ok_or("diffusion completion received without omni diffusion state")?;
        super::diffusion_runtime::apply_diffusion_completion(
            &mut self.scheduler,
            &mut omni.active,
            self.metrics,
            completion,
            now_ns,
        )
    }

    fn complete(
        &mut self,
        kind: GraphKind,
        mut completion: crate::execution::FrameCompletion,
    ) -> Result<()> {
        // Reject completions if an async weight-transfer channel faulted during or before replay
        // so outputs computed over stale or invalidated VRAM weights are never published.
        self.check_async_transfers()?;
        let completed_at_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(completed_at_ns)?;
        let measured_step = self.scheduler.submitted_step(completion.fence)?.clone();
        let selection = self.scheduler.submitted_timing(completion.fence)?;
        if measured_step.kind != kind {
            return Err("completion graph kind differs from submitted step".into());
        }
        for (row, lane) in measured_step.lanes.iter().enumerate() {
            let record = &completion.records[lane.request.slot as usize];
            if record.status != 0 {
                crate::model::validate_completion(
                    self.config,
                    self.inputs
                        .as_ref()
                        .unwrap()
                        .completion_contract(&measured_step)?,
                    measured_step.lane_kind(row),
                    record,
                )?;
            }
        }
        // Validate completion word 7 and AUDIO_PCM_F32 readback presence/bounds
        // before committing scheduler state so a malformed completion never
        // leaves the scheduler half-committed.
        let audio_variant = self
            .audio_outputs
            .iter()
            .find(|v| v.graph_index == completion.graph_index)
            .cloned();
        let mut pending_audio_chunks: Vec<(usize, RequestHandle, usize, usize)> = Vec::new();
        if let Some(ref variant) = audio_variant {
            let mut active_audio_mask = 0u64;
            let channels = variant.channels as usize;
            let max_samples = variant.max_samples_per_step;
            let lane_elems = channels
                .checked_mul(max_samples)
                .ok_or("audio output geometry overflow")?;
            let readback = completion
                .outputs
                .iter()
                .find(|r| r.buffer_name == variant.buffer);
            for (row, lane) in measured_step.lanes.iter().enumerate() {
                let slot = lane.request.slot as usize;
                let record = &completion.records[slot];
                if !matches!(record.status, 1 | 2) {
                    continue;
                }
                debug_assert!(slot < crate::execution::REQUEST_LANES);
                active_audio_mask |= 1u64 << slot;
                let count = record.validate_audio_output_samples(max_samples)?;
                if count == 0 {
                    continue;
                }
                let rb = readback.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!(
                            "missing AUDIO_PCM_F32 readback buffer {:?}",
                            variant.buffer
                        ),
                    )
                })?;
                let lane_base = row
                    .checked_mul(lane_elems)
                    .ok_or("audio output lane offset overflow")?;
                let count_bytes = count
                    .checked_mul(4)
                    .ok_or("audio output byte count overflow")?;
                for ch in 0..channels {
                    let ch_base = ch
                        .checked_mul(max_samples)
                        .and_then(|offset| lane_base.checked_add(offset))
                        .and_then(|elems| elems.checked_mul(4))
                        .ok_or("audio output channel offset overflow")?;
                    let ch_end = ch_base
                        .checked_add(count_bytes)
                        .ok_or("audio output channel end overflow")?;
                    if ch_end > rb.bytes.len() {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "AUDIO_PCM_F32 readback shorter than declared geometry",
                        ));
                    }
                }
                pending_audio_chunks.push((slot, lane.request, row, count));
            }
            debug_assert!(completion.records.len() <= crate::execution::REQUEST_LANES);
            for (slot, record) in completion.records.iter().enumerate() {
                let is_active_audio = (active_audio_mask & (1u64 << slot)) != 0;
                if !is_active_audio && record.reserved != 0 {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "inactive or error completion record reserved field must be zero",
                    ));
                }
            }
        } else if completion.records.iter().any(|record| record.reserved != 0) {
            return Err(Error::execution(
                ExecutionError::Completion,
                "non-audio completion record reserved field must be zero",
            ));
        }
        let mut prefill = 0;
        let mut accepted = 0;
        let mut draft_rounds = 0;
        let mut verification_drafts = 0;
        let mut verification_rounds = 0;
        if matches!(
            kind,
            GraphKind::Prefill
                | GraphKind::TerminalPrefill
                | GraphKind::ScoredPrefill
                | GraphKind::Decode
                | GraphKind::Speculative
                | GraphKind::Mixed
        ) {
            let step = self.scheduler.submitted_step(completion.fence)?;
            for (row, lane) in step.lanes.iter().enumerate() {
                let kind = step.lane_kind(row);
                let Ok(live) = self.scheduler.request(lane.request) else {
                    continue;
                };
                let record = &completion.records[lane.request.slot as usize];
                if !matches!(record.status, 1 | 2) {
                    continue;
                }
                if kind.is_prefill() {
                    prefill += (record.consumed_tokens.max(0) as u64)
                        .saturating_sub(live.consumed_tokens)
                        .min(lane.tokens as u64);
                } else if record.generated_tokens > live.generated_tokens as i64 {
                    verification_rounds += 1;
                    if let Some(vector) = record.vector.as_ref() {
                        let offered =
                            (vector.offered_drafts as usize).min(lane.tokens.saturating_sub(1));
                        verification_drafts += offered as u64;
                        if offered > 0 {
                            let accepted_drafts =
                                (vector.accepted_drafts as usize).min(offered) as u64;
                            accepted += accepted_drafts;
                            draft_rounds += 1;
                            if let Some(active) = self.active(lane.request) {
                                active.incoming.record_drafts(offered as u64, accepted_drafts);
                            }
                        }
                    }
                }
            }
        }
        let generated = if let Some(confidence) = completion.proposal_confidence.as_ref() {
            self.scheduler.complete_packed_round_with_survival(
                completion.fence, &completion.records, completion.timing,
                &confidence[..measured_step.batch_capacity],
                completion.speculative_survival.as_ref().map(|rows| rows.as_slice()),
            )?
        } else {
            self.scheduler.complete_with_survival(
                completion.fence, &completion.records, completion.timing,
                completion.speculative_survival.as_ref().map(|rows| rows.as_slice()),
            )?
        };
        if let Some(audio_variant) = audio_variant
            && !pending_audio_chunks.is_empty()
        {
            let rb = completion
                .outputs
                .iter()
                .find(|r| r.buffer_name == audio_variant.buffer)
                .expect("validated AUDIO_PCM_F32 readback buffer");
            let channels = audio_variant.channels as usize;
            let max_samples = audio_variant.max_samples_per_step;
            let lane_elems = channels * max_samples;
            for (slot, request, row, count) in pending_audio_chunks {
                let lane_base = row * lane_elems;
                let mut planar = Vec::with_capacity(channels * count);
                for ch in 0..channels {
                    let ch_base = (lane_base + ch * max_samples) * 4;
                    let ch_end = ch_base + count * 4;
                    for chunk in rb.bytes[ch_base..ch_end].chunks_exact(4) {
                        planar.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                }
                if let Some(active) = self
                    .active
                    .get_mut(slot)
                    .and_then(Option::as_mut)
                    .filter(|a| a.request == request)
                {
                    active.incoming.emit(GenerationEvent::AudioChunk {
                        sample_rate: audio_variant.sample_rate,
                        channels: audio_variant.channels,
                        planar,
                    });
                }
            }
        }
        self.metrics
            .progress(prefill, generated.len(), accepted, draft_rounds,
                verification_drafts, verification_rounds);
        if kind.samples() {
            self.metrics.model_step(prefill + generated.len() as u64);
        }
        self.metrics.replay_completed(completed_at_ns, completion.timing, prefill);
        if prefill > 0 && self.store.is_some() {
            self.observe_prefill_rate(&measured_step, prefill, completion.timing);
        }
        self.metrics.scheduler_trace.completed(
            super::observation::monotonic_ns(),
            completion.fence,
            completion.graph_index,
            &measured_step,
            completion.timing,
            selection,
            if matches!(selection.origin, crate::scheduler::TimingOrigin::Acceptance) {
                self.scheduler.acceptance_credit_ns()
            } else { self.scheduler.refresh_credit_ns() },
        );
        if kind == GraphKind::Speculative {
            self.metrics.speculative_completed(
                measured_step.batch_capacity, measured_step.token_capacity,
                measured_step.draft_tokens,
                completion.timing.gpu_ns.into_iter().flatten().max().unwrap_or(0),
                &completion.records,
            );
        }
        if kind == GraphKind::ScoredPrefill {
            let lane = &measured_step.lanes[0];
            let slot = lane.request.slot as usize;
            if completion.records[slot].status != 3
                && let Some(request) = self.active[slot].as_mut().filter(|r| r.request == lane.request)
            {
                let prompt = &request.incoming.prompt;
                let range = request.incoming.prompt_score_range(lane.start_position as usize, lane.tokens);
                let (first, end) = (range.start, range.end);
                let payload = completion.prompt_logprobs.as_ref().ok_or("scored prefill lacks results")?;
                let values = (first..end).map(|position| {
                    if position == 0 || prompt.data.is_image_position(position) {
                        return Ok(None);
                    }
                    let value = payload.get(position - lane.start_position as usize - 1)
                        .and_then(Option::as_ref).ok_or("scored prefill omitted a prompt token")?;
                    if value.value.token != prompt.tokens[position] || value.rank as usize > self.config.contract.vocabulary
                        || value.value.top.iter().any(|(t, _)| *t as usize >= self.config.contract.vocabulary) {
                        return Err(crate::Error::from("scored prefill returned an invalid token or rank"));
                    }
                    Ok(Some(value.clone()))
                }).collect::<Result<Vec<_>>>()?;
                if first < end {
                    request.incoming.prompt_scored = end;
                    request.incoming.emit(GenerationEvent::PromptLogprobs {
                        start: first, tokens: prompt.tokens[first..end].to_vec(), values,
                    });
                }
            }
        }
        let mut burst_counts = [0u32; crate::execution::REQUEST_LANES];
        for token in &generated {
            burst_counts[token.request.slot as usize] += 1;
        }
        enum GuardAction {
            Inject(u32),
            Mask(Option<Vec<i32>>),
        }
        struct GuardTransition {
            slot: usize,
            handle: RequestHandle,
            exact_len: usize,
            emitted: u32,
            remaining: u32,
            action: GuardAction,
        }
        let burst_geometry = |live: &crate::scheduler::LiveRequest,
                              slot: usize,
                              kept_in_burst: usize,
                              max_new_tokens: u32| {
            let skipped = burst_counts[slot].saturating_sub(kept_in_burst as u32);
            let emitted = live.generated_tokens.saturating_sub(skipped);
            let remaining = max_new_tokens.saturating_sub(emitted);
            let exact_len = live.prompt_tokens + emitted as usize;
            (skipped, emitted, remaining, exact_len)
        };
        let finish_guard = |request: &mut Active<'_>,
                            prompt_tokens: usize,
                            emitted: u32,
                            reused: u64,
                            default_reason: &'static str,
                            default_termination: crate::output::Termination| {
            let user_stop = if let Some(stops) = &mut request.text_stops {
                match stops.finish(None) {
                    Ok((pieces, matched)) => {
                        if !pieces.is_empty() {
                            request.incoming.emit(GenerationEvent::Protocol(pieces));
                        }
                        matched
                    }
                    Err(error) => {
                        request.incoming.fail(error);
                        return;
                    }
                }
            } else {
                false
            };
            for held in request.stops.finish() {
                request.incoming.emit(
                    match request.held_logprobs.pop_front().flatten() {
                        Some(value) => GenerationEvent::LogprobToken(value),
                        None => GenerationEvent::Token(held),
                    },
                );
            }
            let (reason, termination) = if user_stop {
                ("stop", crate::output::Termination::UserStop)
            } else {
                (default_reason, default_termination)
            };
            let prompt_tokens = request.carried.prompt_tokens.unwrap_or(prompt_tokens);
            let generated_tokens = request.carried.generated_tokens + emitted;
            let reused_prompt_tokens = request.carried.reused_prompt_tokens.unwrap_or(reused);
            request.incoming.emit_finished_with(
                GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens,
                    reused_prompt_tokens,
                    reason,
                    termination,
                    stop_sequence: request
                        .text_stops
                        .as_ref()
                        .and_then(|s| s.matched().map(str::to_owned)),
                },
                super::metrics::CompletedRequest {
                    prompt_tokens,
                    reused_prompt_tokens,
                    generated_tokens,
                },
            );
        };
        let mut stopped = Vec::new();
        let mut checkpoint_parks: Vec<(usize, RequestHandle, OneShotPark)> = Vec::new();
        let mut guard_transitions: Vec<GuardTransition> = Vec::new();
        let can_toggle_in_place = self.can_toggle_grammar_in_place;
        let mut positions = [0usize; crate::execution::REQUEST_LANES];
        let mut async_committed_gen = [0u64; crate::execution::REQUEST_LANES];
        let mut async_committed_tokens: [crate::grammar_delivery::CommittedTokens;
            crate::execution::REQUEST_LANES] =
            std::array::from_fn(|_| crate::grammar_delivery::CommittedTokens::default());
        let mut async_committed_mask = 0u64;
        for token in generated {
            let slot = token.request.slot as usize;
            let position = positions[slot];
            positions[slot] += 1;
            if stopped.contains(&token.request)
                || checkpoint_parks.iter().any(|(_, h, _)| *h == token.request)
                || guard_transitions.iter().any(|t| t.handle == token.request)
            {
                continue;
            }
            if let Some(request) = self.active[slot]
                .as_mut()
                .filter(|a| a.request == token.request)
            {
                if request.pending_one_shot_park.is_some() {
                    continue;
                }
                if request.async_grammar {
                    let bit = 1u64 << slot;
                    if async_committed_mask & bit == 0
                        || async_committed_gen[slot] != token.request.generation
                    {
                        async_committed_mask |= bit;
                        async_committed_gen[slot] = token.request.generation;
                        async_committed_tokens[slot].clear();
                    }
                    async_committed_tokens[slot].push(token.token);
                }
                let was_one_shot_mask = request.incoming.one_shot_mask.take().is_some();
                if let Some(decision) = request
                    .incoming
                    .prompt
                    .tml_guard
                    .as_mut()
                    .map(|guard| guard.check(token.token))
                {
                    match decision {
                        crate::output::tml::TmlGuardDecision::Allow => {}
                        crate::output::tml::TmlGuardDecision::InjectToken(injected) => {
                            let live = self.scheduler.request(token.request)?;
                            let (_, emitted, remaining, exact_len) = burst_geometry(
                                live,
                                slot,
                                position,
                                request.incoming.prompt.max_new_tokens,
                            );
                            let (prompt_tokens, reused) =
                                (live.prompt_tokens, live.reused_prompt_tokens());
                            let budget_after = if remaining == 1 {
                                request
                                    .incoming
                                    .prompt
                                    .reasoning_cut
                                    .as_ref()
                                    .map_or(0, |cut| cut.after)
                            } else {
                                0
                            };
                            let next_remaining =
                                remaining.saturating_sub(1).saturating_add(budget_after);
                            if remaining > 0
                                && next_remaining > 0
                                && exact_len + 1 < self.config.limits.max_sequence_tokens
                            {
                                if let Some(guard) = &mut request.incoming.prompt.tml_guard {
                                    guard.advance_injected(injected);
                                }
                                if position == 0 {
                                    request.incoming.record.tokens_committed(completed_at_ns);
                                }
                                request.incoming.observe_token(
                                    injected,
                                    request.carried.reused_prompt_tokens.unwrap_or(reused),
                                );
                                request.last_token = Some(injected);
                                if let Some(reasoning) = &mut request.reasoning {
                                    if let Err(error) = reasoning.push(injected) {
                                        request.incoming.fail(error);
                                        stopped.push(token.request);
                                        continue;
                                    }
                                }
                                let before = request.incoming.publications.get();
                                let stop = match request.emit_output(
                                    injected,
                                    &self.config.eos_token_ids,
                                    None,
                                ) {
                                    Ok(matched) => matched,
                                    Err(error) => {
                                        request.incoming.fail(error);
                                        stopped.push(token.request);
                                        continue;
                                    }
                                };
                                request.incoming.record_generated(completed_at_ns);
                                if request.incoming.publications.get() != before {
                                    self.scheduler
                                        .advance_to(super::observation::monotonic_ns())?;
                                    self.scheduler
                                        .published_output(token.request, completion.fence)?;
                                }
                                if stop {
                                    let prompt_tokens = request
                                        .carried
                                        .prompt_tokens
                                        .unwrap_or(prompt_tokens);
                                    let generated_tokens =
                                        request.carried.generated_tokens + emitted + 1;
                                    let reused_prompt_tokens = request
                                        .carried
                                        .reused_prompt_tokens
                                        .unwrap_or(reused);
                                    request.incoming.emit_finished_with(
                                        GenerationEvent::Finished {
                                            prompt_tokens,
                                            generated_tokens,
                                            reused_prompt_tokens,
                                            reason: "stop",
                                            termination: crate::output::Termination::UserStop,
                                            stop_sequence: request
                                                .text_stops
                                                .as_ref()
                                                .and_then(|s| s.matched().map(str::to_owned)),
                                        },
                                        super::metrics::CompletedRequest {
                                            prompt_tokens,
                                            reused_prompt_tokens,
                                            generated_tokens,
                                        },
                                    );
                                    stopped.push(token.request);
                                } else {
                                    if budget_after > 0 {
                                        request.incoming.prompt.reasoning_cut = None;
                                        request.reasoning = None;
                                    }
                                    guard_transitions.push(GuardTransition {
                                        slot,
                                        handle: token.request,
                                        exact_len,
                                        emitted: emitted + 1,
                                        remaining: next_remaining,
                                        action: GuardAction::Inject(injected),
                                    });
                                }
                            } else {
                                finish_guard(
                                    request,
                                    prompt_tokens,
                                    emitted,
                                    reused,
                                    "length",
                                    crate::output::Termination::OutputLimit,
                                );
                                stopped.push(token.request);
                            }
                            continue;
                        }
                        crate::output::tml::TmlGuardDecision::MaskSingleStep(mask) => {
                            let live = self.scheduler.request(token.request)?;
                            let (_, emitted, remaining, exact_len) = burst_geometry(
                                live,
                                slot,
                                position,
                                request.incoming.prompt.max_new_tokens,
                            );
                            let (prompt_tokens, reused) =
                                (live.prompt_tokens, live.reused_prompt_tokens());
                            if remaining > 0 && exact_len < self.config.limits.max_sequence_tokens {
                                guard_transitions.push(GuardTransition {
                                    slot,
                                    handle: token.request,
                                    exact_len,
                                    emitted,
                                    remaining,
                                    action: GuardAction::Mask(Some(mask)),
                                });
                            } else {
                                finish_guard(
                                    request,
                                    prompt_tokens,
                                    emitted,
                                    reused,
                                    "length",
                                    crate::output::Termination::OutputLimit,
                                );
                                stopped.push(token.request);
                            }
                            continue;
                        }
                        crate::output::tml::TmlGuardDecision::Terminate => {
                            let live = self.scheduler.request(token.request)?;
                            let (_, emitted, _, _) = burst_geometry(
                                live,
                                slot,
                                position,
                                request.incoming.prompt.max_new_tokens,
                            );
                            let (prompt_tokens, reused) =
                                (live.prompt_tokens, live.reused_prompt_tokens());
                            finish_guard(
                                request,
                                prompt_tokens,
                                emitted,
                                reused,
                                "stop",
                                crate::output::Termination::ProtocolStop,
                            );
                            stopped.push(token.request);
                            continue;
                        }
                    }
                }
                // A step that commits several tokens for one request, such as a
                // speculative round, adds one inter-token interval.
                if position == 0 {
                    request.incoming.record.tokens_committed(completed_at_ns);
                }
                request.incoming.observe_token_with(token.token, || {
                    Ok(match request.carried.reused_prompt_tokens {
                        Some(reused) => reused,
                        None => self.scheduler.request(token.request)?.reused_prompt_tokens(),
                    })
                })?;
                request.last_token = Some(token.token);
                if let Some(reasoning) = &mut request.reasoning {
                    if let Err(error) = reasoning.push(token.token) {
                        // The budget tracker surfaces errors the client decoder would also report.
                        request.incoming.fail(error);
                        stopped.push(token.request);
                        continue;
                    }
                }
                if let Some(grammar) = &mut request.incoming.prompt.grammar {
                    if let Err(error) = grammar.advance(token.token) {
                        request.incoming.fail(
                            ExecutionError::Completion(Failure::caused_by(
                                format!("grammar advancement failed: {error}"),
                                error,
                            ))
                            .into(),
                        );
                        stopped.push(token.request);
                        continue;
                    }
                    self.admissions[slot]
                        .as_mut()
                        .unwrap()
                        .grammar_updated(grammar.mask());
                }
                let before = request.incoming.publications.get();
                let terminating_eos = !request.incoming.prompt.ignore_eos
                    && self.config.eos_token_ids.contains(&token.token);
                let logprob = if request.incoming.prompt.logprobs && !terminating_eos {
                    match completion.logprobs.as_mut().and_then(|v| v[slot][position].take()) {
                        Some(value) if value.token == token.token
                            && value.top.iter().all(|(id, _)| (*id as usize) < self.config.contract.vocabulary) => Some(value),
                        _ => {
                            request.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "generated token is missing its raw logprob record",
                            ));
                            stopped.push(token.request);
                            continue;
                        }
                    }
                } else {
                    None
                };
                let stop = match request.emit_output(token.token, &self.config.eos_token_ids, logprob) {
                    Ok(matched) => matched,
                    Err(error) => {
                        request.incoming.fail(error);
                        stopped.push(token.request);
                        continue;
                    }
                };
                // Only count a token after reasoning, grammar, logprob, and output checks accept it.
                request.incoming.record_generated(completed_at_ns);
                if request.incoming.publications.get() != before {
                    self.scheduler
                        .advance_to(super::observation::monotonic_ns())?;
                    self.scheduler
                        .published_output(token.request, completion.fence)?;
                }
                if !stop && was_one_shot_mask && !terminating_eos {
                    let live = self.scheduler.request(token.request)?;
                    let (skipped, emitted, remaining, exact_len) = burst_geometry(
                        live,
                        slot,
                        positions[slot],
                        request.incoming.prompt.max_new_tokens,
                    );
                    let skip_clear = live.error_code.is_some()
                        || live.preempted()
                        || matches!(live.phase, RequestPhase::Finishing);
                    if !skip_clear
                        && remaining > 0
                        && exact_len < self.config.limits.max_sequence_tokens
                    {
                        let can_toggle_live = skipped == 0
                            && live.pending() == 0
                            && can_toggle_in_place
                            && !matches!(live.phase, RequestPhase::Inbound | RequestPhase::Finishing)
                            && !(live.phase == RequestPhase::Snapshot
                                && live.terminal_snapshot.is_some());
                        if can_toggle_live {
                            self.scheduler
                                .set_grammar_constrained(token.request, false)?;
                            self.admissions[slot]
                                .as_mut()
                                .unwrap()
                                .set_grammar(crate::model::AdmissionGrammar::Disabled);
                        } else if skipped == 0 && live.pending() == 0 && !live.deferred_prefill() {
                            checkpoint_parks.push((
                                slot,
                                token.request,
                                OneShotPark {
                                    exact_len,
                                    emitted,
                                    remaining,
                                },
                            ));
                        } else {
                            guard_transitions.push(GuardTransition {
                                slot,
                                handle: token.request,
                                exact_len,
                                emitted,
                                remaining,
                                action: GuardAction::Mask(None),
                            });
                        }
                    }
                }
                if stop {
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let prompt_tokens =
                        request.carried.prompt_tokens.unwrap_or(live.prompt_tokens);
                    let generated_tokens = request.carried.generated_tokens
                        + live.generated_tokens.saturating_sub(skipped);
                    let reused_prompt_tokens = request
                        .carried
                        .reused_prompt_tokens
                        .unwrap_or(live.reused_prompt_tokens());
                    request.incoming.emit_finished_with(
                        GenerationEvent::Finished {
                            prompt_tokens,
                            generated_tokens,
                            reused_prompt_tokens,
                            reason: "stop",
                            termination: crate::output::Termination::UserStop,
                            stop_sequence: request
                                .text_stops
                                .as_ref()
                                .and_then(|s| s.matched().map(str::to_owned)),
                        },
                        super::metrics::CompletedRequest {
                            prompt_tokens,
                            reused_prompt_tokens,
                            generated_tokens,
                        },
                    );
                    stopped.push(token.request);
                }
            }
        }
        if let Some(controller) = &self.grammar_delivery {
            let mut mask = async_committed_mask;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let generation = async_committed_gen[slot];
                if !stopped
                    .iter()
                    .any(|h| h.slot as usize == slot && h.generation == generation)
                {
                    let tokens = std::mem::take(&mut async_committed_tokens[slot]);
                    let _ =
                        controller.confirm_committed(slot, generation, completion.fence.0, tokens);
                }
            }
        }
        self.retire(&stopped)?;
        for (slot, handle, park) in checkpoint_parks {
            self.scheduler.finish_for_park(handle)?;
            self.active[slot].as_mut().unwrap().pending_one_shot_park = Some(park);
        }
        for transition in guard_transitions {
            let mut tokens =
                self.scheduler.request(transition.handle)?.tokens()[..transition.exact_len]
                    .to_vec();
            let one_shot_mask = match transition.action {
                GuardAction::Inject(token) => {
                    tokens.push(token);
                    None
                }
                GuardAction::Mask(mask) => mask,
            };
            self.park_with_tokens_and_mask(
                transition.slot,
                tokens,
                transition.emitted,
                transition.remaining,
                false,
                one_shot_mask,
            )?;
        }
        Ok(())
    }

    fn publish(&mut self) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let mut progress = false;
        for slot in 0..self.active.len() {
            if let Some(active) = &mut self.active[slot] {
                if self
                    .scheduler
                    .request(active.request)?
                    .conditioned_window_ready()
                {
                    let old_handle = active.request;
                    let next_handle = self.scheduler.resume_conditioned_window(old_handle)?;
                    active.request = next_handle;
                    self.admissions[slot]
                        .as_mut()
                        .ok_or("conditioned window lacks admission")?
                        .handle = next_handle;
                    if active.async_grammar {
                        let rekey_result = match &self.grammar_delivery {
                            Some(controller) => controller.rekey_slot(
                                slot,
                                old_handle.generation,
                                next_handle.generation,
                            ),
                            None => Err(Error::execution(
                                ExecutionError::State,
                                "async grammar controller missing during conditioned-window resume",
                            )),
                        };
                        if let Err(error) = rekey_result {
                            active.async_grammar = false;
                            active.incoming.fail(error);
                            self.scheduler.cancel(next_handle)?;
                            self.clear_active_slot(slot);
                            progress = true;
                            continue;
                        }
                    }
                    progress = true;
                }
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                    && let Some(park) = request.pending_one_shot_park.take()
                {
                    if let Some(error) = live.error_code {
                        let handle = request.request;
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                        self.scheduler.finish(handle)?;
                        self.clear_active_slot(slot);
                    } else {
                        let tokens = live.tokens()[..park.exact_len].to_vec();
                        self.park_with_tokens(
                            slot,
                            tokens,
                            park.emitted,
                            park.remaining,
                            true,
                        )?;
                    }
                    progress = true;
                    continue;
                }
            }
            if self.park_if_preempted(slot)? {
                progress = true;
                continue;
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                {
                    let (generated, prompt_tokens, reused) = (
                        live.generated_tokens,
                        live.prompt_tokens,
                        live.reused_prompt_tokens(),
                    );
                    if let Some(error) = live.error_code {
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                    } else {
                        let mut budget_stop = false;
                        if request.incoming.prompt.reasoning_cut.is_some()
                            && generated == request.incoming.prompt.max_new_tokens
                            && !request.incoming.cancelled.load(Ordering::Acquire)
                            && (request.incoming.prompt.ignore_eos
                                || !request.last_token.is_some_and(|token| {
                                    self.config.eos_token_ids.contains(&token)
                                }))
                        {
                            let cut = request.incoming.prompt.reasoning_cut.take().unwrap();
                            if request.async_grammar {
                                request.async_grammar = false;
                                match reclaim_async_grammar(
                                    self.grammar_delivery.as_ref(),
                                    slot,
                                    request.request.generation,
                                ) {
                                    Ok(grammar) => {
                                        request.incoming.prompt.grammar = Some(grammar);
                                    }
                                    Err(error) => {
                                        let handle = request.request;
                                        request.incoming.fail(error);
                                        self.scheduler.cancel(handle)?;
                                        self.clear_active_slot(slot);
                                        progress = true;
                                        continue;
                                    }
                                }
                            }
                            if let Some(grammar) = &mut request.incoming.prompt.grammar {
                                if let Err(error) = grammar.sync_mask() {
                                    let handle = request.request;
                                    request.incoming.fail(
                                        ExecutionError::Completion(Failure::caused_by(
                                            format!(
                                                "thinking_token_budget grammar advancement failed: {error}"
                                            ),
                                            error,
                                        ))
                                        .into(),
                                    );
                                    self.scheduler.cancel(handle)?;
                                    self.clear_active_slot(slot);
                                    progress = true;
                                    continue;
                                }
                            }
                            let close_allowed = !cut.close.is_empty()
                                && request.incoming.prompt.grammar.as_ref().is_none_or(
                                    |grammar| cut.close.len() == 1 && grammar.allows(cut.close[0]),
                                );
                            let forced =
                                request.reasoning.take().unwrap().reasoning_open() && close_allowed;
                            let publications_before = request.incoming.publications.get();
                            let mut injected = Vec::new();
                            let mut abandon = false;
                            if forced {
                                let reused_prompt_tokens =
                                    request.carried.reused_prompt_tokens.unwrap_or(reused);
                                for token in cut.close {
                                    match request.close_reasoning(
                                        token,
                                        &self.config.eos_token_ids,
                                        reused_prompt_tokens,
                                    )
                                    {
                                        Ok(stopped) => {
                                            injected.push(token);
                                            if stopped {
                                                budget_stop = true;
                                                break;
                                            }
                                        }
                                        Err(error) => {
                                            request.incoming.fail(error);
                                            abandon = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if forced && !abandon {
                                if request.incoming.publications.get() != publications_before {
                                    let published_ns = super::observation::monotonic_ns();
                                    self.scheduler.advance_to(published_ns)?;
                                    request.carried.last_output_ns = Some(
                                        request
                                            .carried
                                            .last_output_ns
                                            .map_or(published_ns, |prev| prev.max(published_ns)),
                                    );
                                }
                                self.metrics
                                    .reasoning_budget_cuts
                                    .fetch_add(1, Ordering::Relaxed);
                                self.metrics.progress(0, injected.len(), 0, 0, 0, 0);
                                if !injected.is_empty() {
                                    request.incoming.record_generated(
                                        super::observation::monotonic_ns(),
                                    );
                                }
                            }
                            if !abandon && request.incoming.cancelled.load(Ordering::Acquire) {
                                continue;
                            }
                            if abandon {
                                let handle = request.request;
                                self.scheduler.cancel(handle)?;
                                self.clear_active_slot(slot);
                                progress = true;
                                continue;
                            }
                            let remaining = cut.after.saturating_sub(injected.len() as u32);
                            if remaining > 0 && !budget_stop {
                                let appended: &[u32] = if forced { &injected } else { &[] };
                                self.park(slot, appended, remaining)?;
                                progress = true;
                                continue;
                            }
                        }
                        let user_stop = if let Some(stops) = &mut request.text_stops {
                            let eos = request
                                .last_token
                                .filter(|token| !request.incoming.prompt.ignore_eos && self.config.eos_token_ids.contains(token));
                            match stops.finish(eos) {
                                Ok((pieces, matched)) => {
                                    if !pieces.is_empty() {
                                        request.incoming.emit(GenerationEvent::Protocol(pieces));
                                    }
                                    matched
                                }
                                Err(error) => {
                                    let handle = request.request;
                                    request.incoming.fail(error);
                                    self.scheduler.cancel(handle)?;
                                    self.clear_active_slot(slot);
                                    progress = true;
                                    continue;
                                }
                            }
                        } else {
                            false
                        } || budget_stop;
                        let prompt_tokens =
                            request.carried.prompt_tokens.unwrap_or(prompt_tokens);
                        let generated_tokens = request.carried.generated_tokens + generated;
                        let reused_prompt_tokens =
                            request.carried.reused_prompt_tokens.unwrap_or(reused);
                        let eos = !request.incoming.prompt.ignore_eos
                            && request
                                .last_token
                                .is_some_and(|token| self.config.eos_token_ids.contains(&token));
                        let reason = if user_stop || eos { "stop" } else { "length" };
                        for token in request.stops.finish() {
                            request
                                .incoming
                                .emit(match request.held_logprobs.pop_front().flatten() {
                                    Some(value) => GenerationEvent::LogprobToken(value),
                                    None => GenerationEvent::Token(token),
                                });
                        }
                        request.incoming.emit_finished_with(
                            GenerationEvent::Finished {
                                prompt_tokens,
                                generated_tokens,
                                reused_prompt_tokens,
                                reason,
                                stop_sequence: request
                                    .text_stops
                                    .as_ref()
                                    .and_then(|s| s.matched().map(str::to_owned)),
                                termination: if user_stop {
                                    crate::output::Termination::UserStop
                                } else if reason == "stop" {
                                    crate::output::Termination::Eos
                                } else {
                                    crate::output::Termination::OutputLimit
                                },
                            },
                            super::metrics::CompletedRequest {
                                prompt_tokens,
                                reused_prompt_tokens,
                                generated_tokens,
                            },
                        );
                        if user_stop {
                            let handle = request.request;
                            self.scheduler.cancel(handle)?;
                            self.clear_active_slot(slot);
                            progress = true;
                            continue;
                        }
                    }
                    let handle = request.request;
                    self.scheduler.finish(handle)?;
                    self.clear_active_slot(slot);
                    progress = true;
                }
            }
        }
        Ok(progress)
    }

    /// Parks a preempted request once its terminal checkpoint is published: its history
    /// becomes the prompt, its output limit drops by what it generated, and its output
    /// state and counters carry over to the next admission.
    fn park_if_preempted(&mut self, slot: usize) -> Result<bool> {
        let Some(active) = self.active[slot].as_ref() else {
            return Ok(false);
        };
        if active.pending_one_shot_park.is_some() {
            return Ok(false);
        }
        let handle = active.request;
        let live = self.scheduler.request(handle)?;
        if !live.preempted()
            || live.phase != RequestPhase::Finishing
            || live.error_code.is_some()
            || live.last_use() > self.scheduler.completed()
        {
            return Ok(false);
        }
        let active = self.active[slot].as_mut().unwrap();
        let remaining = active.incoming.prompt.max_new_tokens - live.generated_tokens;
        active.incoming.record.preemptions += 1;
        self.park(slot, &[], remaining)?;
        Ok(true)
    }

    fn park(&mut self, slot: usize, appended: &[u32], remaining: u32) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let mut tokens = live.tokens().to_vec();
        if !appended.is_empty() {
            trim_incomplete_utf8_tail(&self.frontend, &mut tokens, live.prompt_tokens);
        }
        tokens.extend_from_slice(appended);
        let generated = live.generated_tokens;
        self.park_with_tokens(slot, tokens, generated, remaining, true)
    }

    fn park_with_tokens(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
    ) -> Result<()> {
        self.park_with_tokens_and_mask(slot, tokens, generated, remaining, publish_terminal, None)
    }

    fn park_with_tokens_and_mask(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        one_shot_mask: Option<Vec<i32>>,
    ) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let (prompt_tokens, reused) = (live.prompt_tokens, live.reused_prompt_tokens());
        let checkpoint_accounting = live.checkpoint_accounting();
        let live_last_output_ns = live.accounting().last_output_ns;
        let preempted = live.preempted();
        if publish_terminal {
            self.scheduler.finish(handle)?;
        } else {
            self.scheduler.cancel(handle)?;
        }
        let mut reclaimed_grammar: Option<crate::grammar::RequestGrammar> = None;
        if let Some(active) = self.active[slot].as_mut()
            && active.async_grammar
        {
            active.async_grammar = false;
            match reclaim_async_grammar(
                self.grammar_delivery.as_ref(),
                slot,
                handle.generation,
            ) {
                Ok(grammar) => reclaimed_grammar = Some(grammar),
                Err(error) => {
                    let active = self.clear_active_slot(slot).unwrap();
                    active.incoming.fail(error);
                    return Ok(());
                }
            }
        }
        let active = self.clear_active_slot(slot).unwrap();
        let last_output_ns = live_last_output_ns
            .into_iter()
            .chain(active.carried.last_output_ns)
            .max();
        let mut incoming = active.incoming;
        if let Some(grammar) = reclaimed_grammar {
            incoming.prompt.grammar = Some(grammar);
        }
        crate::model::prompt_metadata(&mut incoming.prompt.data)
            .extend_text(incoming.prompt.tokens.len(), tokens.len())?;
        incoming.prompt.tokens = tokens;
        incoming.prompt.max_new_tokens = remaining;
        incoming.one_shot_mask = one_shot_mask;
        incoming.readmitted = true;
        // A request parked before committing any token has not started output
        // yet, so its wait through the park and readmission is queue time.
        if incoming.record.times.first_token_ns.is_none() {
            incoming.record.times.first_scheduled_ns = None;
        }
        incoming.blocked = None;
        incoming.fanout_leader = None;
        incoming.clear_pool_lookup();
        incoming.restore_wait = RestoreWait::default();
        self.begin_pool_lookups(std::slice::from_mut(&mut incoming));
        let seed = active.carried.seed.unwrap_or(incoming.prompt.sampling.seed);
        let generated_tokens = active.carried.generated_tokens + generated;
        incoming.prompt.sampling.seed = continuation_seed(seed, generated_tokens);
        // A KV-page preemption marks the parked request in the swapped subset.
        let parked = Parked {
            parked: Some(self.metrics.park_request(preempted)),
            checkpoint_accounting,
            last_token: active.last_token,
            stops: active.stops,
            text_stops: active.text_stops,
            held_logprobs: active.held_logprobs,
            reasoning: active.reasoning,
            carried: Carried {
                prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(prompt_tokens)),
                reused_prompt_tokens: Some(active.carried.reused_prompt_tokens.unwrap_or(reused)),
                generated_tokens,
                seed: Some(seed),
                last_output_ns,
            },
        };
        self.parked.push_back((incoming, parked));
        Ok(())
    }

    fn retire(&mut self, stopped: &[RequestHandle]) -> Result<()> {
        if let Some(controller) = &self.grammar_delivery {
            for &handle in stopped {
                let slot = handle.slot as usize;
                if self
                    .active
                    .get(slot)
                    .and_then(Option::as_ref)
                    .is_some_and(|a| a.request == handle && a.async_grammar)
                {
                    controller.unregister_slot(slot, handle.generation);
                }
            }
        }
        cancel_stopped(
            stopped,
            &mut self.scheduler,
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
        )
    }

    #[cfg(test)]
    fn plan(&mut self) -> Result<(Option<ScheduledPlan>, bool)> {
        if self.retry_late_pool_answers()? {
            return Ok((None, true));
        }
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        Ok((self.scheduler.plan(), false))
    }

    fn plan_unified(&mut self) -> Result<(Option<crate::scheduler::UnifiedPlan>, bool)> {
        if self.retry_late_pool_answers()? {
            return Ok((None, true));
        }
        let now_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(now_ns)?;
        Ok((self.scheduler.plan_unified(), false))
    }

    fn submit_diffusion<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        plan: &crate::scheduler::DiffusionPlan,
    ) -> Result<bool> {
        self.check_async_transfers()?;
        let now_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(now_ns)?;
        let omni = self
            .omni
            .as_mut()
            .ok_or("omni diffusion submission requires an omni runtime")?;
        if !executor.can_submit_step(
            plan.step.graph_index,
            plan.step.requires_empty_queue,
            plan.step.blocks_following,
        ) {
            return Ok(false);
        }
        let fence = executor.next_fence()?;
        super::diffusion_runtime::submit_diffusion_plan(
            &mut self.scheduler,
            plan,
            fence,
            self.config,
            &omni.catalog,
            &mut omni.active,
            &mut self.preparing_image,
            self.inputs.as_mut(),
            &mut omni.inputs,
            self.metrics,
            |graph, uploads, requires_empty_queue, blocks_following| {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            },
        )?;
        Ok(true)
    }

    fn reserve_and_pack(&mut self, step: &ScheduledPlan, fence: crate::cache::Fence) -> Result<()> {
        self.scheduler.commit(step, fence)?;
        let inputs = self
            .inputs
            .as_mut()
            .expect("worker inputs initialized before submission");
        if step.kind == GraphKind::Vision {
            let request = self.active[step.lanes[0].request.slot as usize]
                .as_mut()
                .ok_or("missing active vision request")?;
            inputs.pack_vision(
                step,
                self.config,
                request.request,
                self.scheduler.request(request.request)?.image_slot
                    .ok_or("vision request lacks an image feature slot")?,
                request
                    .prepared_image
                    .as_ref()
                    .ok_or("missing selected vision inputs")?,
                0,
                usize::try_from(
                    self.scheduler.request(request.request)?.feature_index(
                        i32::try_from(
                            request.selected_images[request.next_image]
                                .feature_range
                                .start,
                        )
                        .map_err(|_| "conditioned feature index exceeds integer range")?,
                    )?,
                )
                .map_err(|_| "conditioned feature destination is negative")?,
            )?;
            request.prepared_image = None;
            request.next_image += 1;
            self.preparing_image = None;
            self.scheduler
                .conditioned_inputs_ready(request.request, false)?;
        } else if step.kind == GraphKind::AudioEncode {
            let slot = step.lanes[0].request.slot as usize;
            let request = self.active[slot]
                .as_ref()
                .ok_or("missing active audio_encode request")?;
            let audio_slot = self
                .scheduler
                .request(request.request)?
                .audio_slot
                .ok_or("audio_encode request lacks an audio feature slot")?;
            let audio = request
                .incoming
                .prompt
                .data
                .audio_reference
                .as_ref()
                .ok_or("audio_encode request lacks reference audio")?;
            inputs.pack_audio_encode(self.config, request.request, audio_slot, audio)?;
        } else {
            crate::model::pack_inputs(
                inputs,
                self.config,
                &self.scheduler,
                step,
                &self.admissions,
            )?;
        }
        // Stamp after packing so the instant marks a step whose inputs were accepted,
        // including requests driven through reserve_and_pack directly. A failed pack
        // leaves first_scheduled_ns unset.
        let scheduled_ns = super::observation::monotonic_ns();
        for lane in &step.lanes {
            if let Some(active) = self.active[lane.request.slot as usize]
                .as_mut()
                .filter(|a| a.request == lane.request)
            {
                active
                    .incoming
                    .record
                    .times
                    .first_scheduled_ns
                    .get_or_insert(scheduled_ns);
            }
        }
        Ok(())
    }

    fn submit<E: RuntimeExecutor>(&mut self, executor: &mut E, step: &ScheduledPlan) -> Result<bool> {
        self.check_async_transfers()?;
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let graph = crate::model::catalog::select_shape_with_drafts(
            self.config,
            executor.manifest(),
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.prefill_capacity(),
            step.packed_token_capacity,
            step.draft_tokens,
            SamplingMode::General,
        )?;
        let empty_queue = self.scheduler.plan_requires_empty_queue(step);
        let feedback = self.scheduler.plan_requires_feedback(step);
        if !executor.can_submit_step(graph, empty_queue, feedback)
            || !self
                .scheduler
                .submission_window_available(step.estimated_duration_ns())
        {
            return Ok(false);
        }
        validate_sampling_admissions(step, &self.admissions)?;
        let fence = executor.next_fence()?;
        self.reserve_and_pack(step, fence)?;
        debug_assert_eq!(
            self.scheduler
                .submitted_step(fence)
                .ok()
                .map(|submitted| submitted.requires_feedback),
            Some(feedback),
        );
        let mut flags = [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];
        let mut counts = [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];
        let mut selections = Vec::new();
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &self.active[slot] {
                let start = slot * size_of::<i32>();
                let end = start + size_of::<i32>();
                if active.incoming.prompt.logprobs {
                    flags[start..end].copy_from_slice(&1i32.to_ne_bytes());
                }
                let ids = &active.incoming.prompt.logprob_token_ids;
                counts[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                if !ids.is_empty() {
                    selections.push((
                        slot,
                        ids.iter()
                            .flat_map(|id| id.to_ne_bytes())
                            .collect::<Vec<_>>(),
                    ));
                }
            }
        }
        let mut uploads = crate::model::Inputs::uploads(
            self.inputs
                .as_ref()
                .expect("worker inputs initialized before submission"),
        );
        if self.config.max_top_logprobs != 0 {
            uploads.push(crate::execution::Upload {
                buffer: "logprob_requested",
                offset: 0,
                bytes: &flags[..self.config.limits.request_capacity() * size_of::<i32>()],
            });
        }
        if self.config.logprob_token_id_capacity != 0 {
            uploads.push(crate::execution::Upload {
                buffer: "logprob_token_id_counts",
                offset: 0,
                bytes: &counts[..self.config.limits.request_capacity() * size_of::<i32>()],
            });
            for (slot, bytes) in &selections {
                uploads.push(crate::execution::Upload {
                    buffer: "logprob_token_ids",
                    offset: slot * crate::execution::MAX_LOGPROB_TOKEN_IDS * size_of::<i32>(),
                    bytes,
                });
            }
        }
        let submitted_ns = super::observation::monotonic_ns();
        let staged_grammar_hint = if let Some(controller) = &self.grammar_delivery
            && executor.manifest().graphs[graph].grammar_delivery
        {
            let constrained_rows: usize = step
                .lanes
                .iter()
                .enumerate()
                .filter(|(_, lane)| {
                    self.active
                        .get(lane.request.slot as usize)
                        .and_then(Option::as_ref)
                        .is_some_and(|a| a.request == lane.request && a.async_grammar)
                })
                .map(|(row, lane)| async_grammar_lane_rows(step.lane_kind(row), lane.tokens))
                .sum();
            controller.stage_step_hint(fence.0, constrained_rows);
            true
        } else {
            false
        };
        let submitted = executor.submit_step(
            graph,
            &uploads,
            empty_queue,
            feedback,
        );
        if staged_grammar_hint
            && !matches!(submitted, Ok(Some(returned)) if returned == fence)
            && let Some(controller) = &self.grammar_delivery
        {
            controller.clear_step_hint(fence.0);
        }
        if submitted? != Some(fence) {
            return Err("executor refused a reserved scheduler submission".into());
        }
        observe_submission(self.metrics, &self.scheduler, step, executor.outstanding())?;
        if step.kind.is_text_forward()
            || matches!(step.kind, GraphKind::Vision | GraphKind::AudioEncode)
        {
            for lane in &step.lanes {
                if let Some(active) = self.active(lane.request) {
                    active.incoming.record_submission(submitted_ns);
                }
            }
        }
        self.metrics
            .scheduler_trace
            .submitted(submitted_ns, graph, step, feedback);
        Ok(true)
    }

    /// Copy newly ready checkpoints out and apply finished host transfers.
    /// Re-admit the waiters of a failed restore without the host store.
    fn service_store(&mut self) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let Some(store) = self.store.as_mut() else {
            return Ok(false);
        };
        use flare_selene::{PublishedCheckpoint, StoreEvent, StoreOutcome, StoreReason};
        let mut events = Vec::new();
        store.poll(&mut events)?;
        let poll_stats = store.stats();
        let host_evictions = poll_stats
            .dropped
            .iter()
            .copied()
            .sum::<u64>()
            .saturating_add(poll_stats.expired.iter().copied().sum::<u64>());
        if host_evictions != self.host_eviction_epoch {
            self.host_eviction_epoch = host_evictions;
            self.scheduler.clear_host_restore_hints();
        }
        let estimate_restore_ns = |bytes: u64| -> u64 {
            let rate_bps = if poll_stats.active_inbound_rate.is_finite()
                && poll_stats.active_inbound_rate > 0.0
            {
                poll_stats.active_inbound_rate
            } else if poll_stats.slots_total > poll_stats.intake_slots {
                flare_selene::INITIAL_MEMORY_RATE
            } else {
                flare_selene::INITIAL_STAGED_DISK_RATE
            };
            let transfer_ns = ((bytes as f64 / rate_bps) * 1e9).round() as u64;
            2_000_000u64.saturating_add(transfer_ns)
        };
        let mut progress = !events.is_empty();
        let mut requeued = Vec::new();
        let mut released = false;
        let mut fetched = false;
        for event in events {
            match event {
                StoreEvent::Stored {
                    checkpoint, result, ..
                } => {
                    match &result {
                        Ok(bytes) => {
                            self.scheduler.mark_checkpoint_host_resident(
                                checkpoint,
                                Some(estimate_restore_ns(*bytes)),
                            );
                        }
                        Err(error) => {
                            eprintln!(
                                "HOST_CACHE_STORE_ERROR checkpoint={} error={error}",
                                checkpoint.value()
                            );
                        }
                    }
                    self.metrics.host_retry_abandoned[5]
                        .fetch_add(u64::from(result.is_err()), Ordering::Relaxed);
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                }
                StoreEvent::Deferred { checkpoint, reason } => {
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                    if let Some((_, existing)) = self
                        .deferred_stores
                        .iter_mut()
                        .find(|(id, _)| *id == checkpoint)
                    {
                        *existing = reason;
                    } else {
                        self.deferred_stores.push((checkpoint, reason));
                    }
                }
                StoreEvent::Fetched { key, result } => {
                    self.row_restore_latency.finish(&key, result.is_ok());
                    requeued.extend(self.scheduler.finish_inbound(key, result.is_ok())?);
                    if let Ok(bytes) = result
                        && let Some(id) = self.scheduler.cache().ready_by_prefix(&key)
                    {
                        self.scheduler
                            .mark_checkpoint_host_resident(id, Some(estimate_restore_ns(bytes)));
                    }
                    // A ticket without waiters can become an evictable checkpoint without
                    // changing free counts. Its completion must still wake admissions.
                    released = true;
                    fetched = true;
                }
                StoreEvent::ExportRequested {
                    export,
                    key,
                    begin_tokens,
                    want_row,
                    ..
                } => {
                    let is_sleeping = self
                        .sleep_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_sleeping;
                    if self.draining_for_sleep || is_sleeping {
                        store.export_refused(export, flare_selene::ExportRefusal::Busy);
                    } else {
                        let next = next_admission(&self.scheduler, &self.parked, &self.pending);
                        serve_export(
                            &mut self.scheduler,
                            store.as_mut(),
                            &mut self.exports,
                            next,
                            export,
                            (key, begin_tokens, want_row),
                        )?;
                    }
                }
                StoreEvent::ExportEnded { export } => {
                    // A second end for the same export finds nothing: one unpin.
                    if let Some(id) = self.exports.remove(&export) {
                        self.scheduler.unpin_checkpoint(id)?;
                        released = true;
                    }
                }
            }
        }
        // Eviction notices precede the next `store`, so a pool never learns of a
        // replacement before the removal it replaces.
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
        for key in self.scheduler.take_reused() {
            store.reused(key);
        }
        if released || fetched {
            for incoming in self
                .pending
                .iter_mut()
                .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
            {
                let clear = match incoming.blocked {
                    Some(AdmissionBlock::Capacity(_)) => released,
                    Some(AdmissionBlock::StoreInbound) => fetched,
                    Some(AdmissionBlock::GroupLeader(_) | AdmissionBlock::KvMigration) | None => false,
                };
                if clear {
                    incoming.blocked = None;
                }
            }
        }
        struct PendingStore {
            publication: PublishedCheckpoint,
            prior_retry: Option<StoreReason>,
            fresh: bool,
        }
        struct Pending {
            list: Vec<PendingStore>,
            at: HashMap<crate::cache::CheckpointId, usize>,
        }
        impl Pending {
            fn new() -> Self {
                Self {
                    list: Vec::new(),
                    at: HashMap::new(),
                }
            }

            fn claim(
                &mut self,
                publication: PublishedCheckpoint,
                prior_retry: Option<StoreReason>,
                fresh: bool,
            ) {
                match self.at.entry(publication.id) {
                    Entry::Vacant(entry) => {
                        entry.insert(self.list.len());
                        self.list.push(PendingStore {
                            publication,
                            prior_retry,
                            fresh,
                        });
                    }
                    Entry::Occupied(entry) => {
                        let pending = &mut self.list[*entry.get()];
                        pending.publication = publication;
                        pending.fresh |= fresh;
                        if prior_retry.is_some() {
                            pending.prior_retry = prior_retry;
                        }
                    }
                }
            }
        }

        let store_stats = store.stats();
        let current_progress = store_stats.progress;
        self.store_outbound_in_flight = store_stats.outbound_in_flight;
        let retry = current_progress != self.store_progress;
        self.store_progress = current_progress;
        if self.draining_for_sleep {
            let _ = self.scheduler.take_publications();
            self.metrics.store(store.stats());
            for handle in requeued {
                self.requeue(handle, false);
            }
            return Ok(progress);
        }
        let mut pending = Pending::new();
        for publication in self.scheduler.take_publications() {
            pending.claim(publication, None, true);
        }
        // Track ancestors that remain deferred without reconsideration in this pass
        // (when `retry == false` or `retry_copyouts == false`), plus ancestors deferred
        // during the submission loop below, so a reoffered child never submits ahead
        // of its deferred parent.
        let mut blocked_ancestors: HashMap<flare_selene::PrefixKey, Option<StoreReason>> =
            HashMap::new();
        let mut waiting = Vec::new();
        let mut seen_waiting = HashSet::new();
        for (id, reason) in self.deferred_stores.drain(..) {
            if let Some(&idx) = pending.at.get(&id) {
                pending.list[idx].prior_retry = Some(reason);
                continue;
            }
            if let Some(publication) = self.scheduler.publication(id) {
                // Rolling back a streamed write releases its pin, budget, and queue slot,
                // not disk space. Hold Budget and Queue retries until backoff expires.
                if retry
                    && !(matches!(reason, StoreReason::Budget | StoreReason::Queue)
                        && store_stats.disk_write_backoff)
                {
                    pending.claim(publication, Some(reason), false);
                } else {
                    blocked_ancestors.insert(publication.key, Some(reason));
                    if seen_waiting.insert(id) {
                        waiting.push((id, reason));
                    }
                }
            } else {
                self.metrics
                    .host_retry_abandoned[reason as usize]
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let resources = CopyoutResources::capture(
            &self.scheduler,
            self.exports.len(),
            &self.parked,
            &self.pending,
        );
        let retry_copyouts = retry || progress || self.copyout_resources != Some(resources);
        self.copyout_resources = Some(resources);
        let deferred_copyouts = std::mem::take(&mut self.deferred_copyouts);
        let prev_deferred_copyouts: HashSet<crate::cache::CheckpointId> =
            deferred_copyouts.iter().copied().collect();
        let mut seen_copyouts = HashSet::new();
        for id in deferred_copyouts {
            if !pending.at.contains_key(&id)
                && !seen_waiting.contains(&id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                if retry_copyouts {
                    pending.claim(publication, None, false);
                } else {
                    blocked_ancestors.insert(publication.key, None);
                    if seen_copyouts.insert(id) {
                        self.deferred_copyouts.push(id);
                    }
                }
            }
        }
        // Enforce parent-before-child topological order across the entire pass
        // regardless of promotion state (for example, if a deferred child was
        // reoffered in `take_publications()` ahead of its deferred ancestors),
        // preserving arrival order among unrelated entries.
        let mut key_to_idx: HashMap<flare_selene::PrefixKey, usize> =
            HashMap::with_capacity(pending.list.len());
        if pending.list.len() > 1 {
            for (i, p) in pending.list.iter().enumerate() {
                key_to_idx.entry(p.publication.key).or_insert(i);
            }
            fn visit_ancestors(
                idx: usize,
                list: &[PendingStore],
                key_to_idx: &HashMap<flare_selene::PrefixKey, usize>,
                visited: &mut [bool],
                order: &mut Vec<usize>,
            ) {
                if visited[idx] {
                    return;
                }
                visited[idx] = true;
                // `ancestors` is nearest-first (strictly decreasing consumed_tokens);
                // reverse order visits rootmost pending ancestors first.
                for anc_key in list[idx].publication.ancestors.iter().rev() {
                    if let Some(&anc_idx) = key_to_idx.get(anc_key) {
                        if anc_idx != idx {
                            visit_ancestors(anc_idx, list, key_to_idx, visited, order);
                        }
                    }
                }
                order.push(idx);
            }
            let mut visited = vec![false; pending.list.len()];
            let mut order = Vec::with_capacity(pending.list.len());
            for i in 0..pending.list.len() {
                visit_ancestors(i, &pending.list, &key_to_idx, &mut visited, &mut order);
            }
            if order.iter().enumerate().any(|(pos, &idx)| pos != idx) {
                let mut slots: Vec<Option<PendingStore>> =
                    pending.list.into_iter().map(Some).collect();
                pending.list = order
                    .into_iter()
                    .map(|idx| slots[idx].take().unwrap())
                    .collect();
                key_to_idx.clear();
                for (i, p) in pending.list.iter().enumerate() {
                    key_to_idx.entry(p.publication.key).or_insert(i);
                }
            }
        }

        // Give one scarce record slot to the deepest resident Queue retry, resolving
        // to its rootmost pending ancestor (O(ancestors) via `key_to_idx`) so moving
        // that rootmost node to index 0 preserves the full topological order of the
        // pass. Break equal-depth ties by first Queue-deferral sequence number (true
        // FIFO across passes and reoffers). After a promoted copy queues, at least
        // one unpromoted copy must queue before another retry can jump the line.
        // Reordering takes no checkpoint pin.
        let mut promoted = None;
        if retry && !self.yield_capture_priority && pending.list.len() > 1 {
            let resolve_root_ancestor = |mut idx: usize| {
                loop {
                    let current = &pending.list[idx].publication;
                    let parent = current
                        .ancestors
                        .iter()
                        .rev()
                        .find_map(|k| key_to_idx.get(k).copied().filter(|&j| j != idx));
                    match parent {
                        Some(p) => idx = p,
                        None => return idx,
                    }
                }
            };
            let best = pending
                .list
                .iter()
                .enumerate()
                .filter(|(_, p)| p.prior_retry == Some(StoreReason::Queue))
                .filter_map(|(i, p)| {
                    let target = resolve_root_ancestor(i);
                    let candidate = &pending.list[target];
                    let slabs_blocked = !candidate.fresh
                        && candidate.prior_retry == Some(StoreReason::Slabs)
                        && !store.can_retry_slabs(&candidate.publication);
                    if slabs_blocked {
                        return None;
                    }
                    let seq = self
                        .queue_retry_seq
                        .get(&p.publication.id)
                        .copied()
                        .unwrap_or(u64::MAX);
                    Some((
                        target,
                        p.publication.key.consumed_tokens,
                        std::cmp::Reverse(seq),
                        std::cmp::Reverse(i),
                    ))
                })
                .max_by_key(|&(_, tokens, rev_seq, rev_i)| (tokens, rev_seq, rev_i))
                .map(|(target, _, _, _)| target);
            if let Some(i) = best.filter(|&i| i != 0) {
                pending.list[..=i].rotate_right(1);
                promoted = Some(pending.list[0].publication.id);
            }
        }

        for PendingStore {
            mut publication,
            prior_retry,
            fresh,
        } in pending.list
        {
            if let Some(anc_block) = publication
                .ancestors
                .iter()
                .find_map(|k| blocked_ancestors.get(k).copied())
            {
                blocked_ancestors.insert(publication.key, anc_block);
                match anc_block {
                    Some(anc_reason) => {
                        let reason = prior_retry.unwrap_or(anc_reason);
                        if seen_waiting.insert(publication.id) {
                            waiting.push((publication.id, reason));
                        }
                    }
                    None => {
                        if seen_copyouts.insert(publication.id) {
                            self.deferred_copyouts.push(publication.id);
                        }
                    }
                }
                continue;
            }
            if !fresh
                && prior_retry == Some(StoreReason::Slabs)
                && !store.can_retry_slabs(&publication)
            {
                blocked_ancestors.insert(publication.key, Some(StoreReason::Slabs));
                if seen_waiting.insert(publication.id) {
                    waiting.push((publication.id, StoreReason::Slabs));
                }
                continue;
            }
            let next = next_admission(&self.scheduler, &self.parked, &self.pending);
            if !self.scheduler.export_fits(publication.id, next) {
                blocked_ancestors.insert(publication.key, None);
                if !prev_deferred_copyouts.contains(&publication.id) {
                    self.metrics
                        .copyout_headroom_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    progress = true;
                }
                if seen_copyouts.insert(publication.id) {
                    self.deferred_copyouts.push(publication.id);
                }
                continue;
            }
            let c = publication.key.consumed_tokens;
            publication.prefill_saved_ns = estimated_prefill_saved_ns(
                &self.scheduler,
                c as usize,
                0,
                c,
                false,
                &[],
                &[],
                self.prefill_rate,
            );
            for evicted in self.scheduler.compacted_ancestors(publication.id) {
                store.compacted(evicted, publication.key);
            }
            self.scheduler.pin_checkpoint(publication.id)?;
            let outcome = store.store(&publication);
            if self.scheduler.submitted_reoffer(
                publication.id,
                matches!(outcome, Ok(StoreOutcome::Retry(_))),
            ) {
                self.metrics
                    .host_reoffer_calls
                    .fetch_add(1, Ordering::Relaxed);
                if matches!(outcome, Ok(StoreOutcome::Present)) {
                    self.metrics
                        .host_reoffer_present
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            if !matches!(outcome, Ok(StoreOutcome::Queued)) {
                self.scheduler.unpin_checkpoint(publication.id)?;
            }
            if let Err(error) = &outcome {
                eprintln!(
                    "HOST_CACHE_STORE_SUBMIT_ERROR checkpoint={} error={error}",
                    publication.id.value()
                );
            }
            if let Ok(outcome) = outcome {
                self.metrics.host_store_outcome(outcome);
                match outcome {
                    StoreOutcome::Queued => {
                        // Arm the yield latch when the promoted line-jumper queues;
                        // any subsequent unpromoted queue clears it (including an
                        // ordinary publication previously bumped into deferred_stores)
                        // so the latch can never stick true.
                        self.yield_capture_priority = promoted == Some(publication.id);
                        self.store_outbound_in_flight += 1;
                        progress = true;
                    }
                    StoreOutcome::Present => {
                        if self
                            .scheduler
                            .cache()
                            .checkpoint(publication.id)
                            .ok()
                            .and_then(|cp| cp.host_restore_ns())
                            .is_none()
                        {
                            let est_bytes = if poll_stats.memory_records > 0 {
                                poll_stats.memory_bytes / poll_stats.memory_records as u64
                            } else if poll_stats.disk_records > 0 {
                                poll_stats.disk_bytes / poll_stats.disk_records as u64
                            } else {
                                0
                            };
                            self.scheduler.mark_checkpoint_host_resident(
                                publication.id,
                                Some(estimate_restore_ns(est_bytes)),
                            );
                        }
                        progress = true;
                    }
                    StoreOutcome::Oversize | StoreOutcome::Unprofitable => {
                        progress = true;
                    }
                    StoreOutcome::Retry(reason) => {
                        blocked_ancestors.insert(publication.key, Some(reason));
                        if prior_retry != Some(reason) {
                            progress = true;
                        }
                        if seen_waiting.insert(publication.id) {
                            waiting.push((publication.id, reason));
                        }
                        continue;
                    }
                }
                if outcome == StoreOutcome::Oversize {
                    self.metrics.host_retry_abandoned[4].fetch_add(1, Ordering::Relaxed);
                } else if outcome != StoreOutcome::Unprofitable && prior_retry.is_some() {
                    self.metrics
                        .host_retry_success
                        .fetch_add(1, Ordering::Relaxed);
                }
            } else {
                progress = true;
                self.metrics.host_retry_abandoned[5].fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut active_queue_retries = HashSet::new();
        for &(id, reason) in &waiting {
            if reason == StoreReason::Queue {
                active_queue_retries.insert(id);
                self.queue_retry_seq.entry(id).or_insert_with(|| {
                    self.next_queue_retry_seq = self.next_queue_retry_seq.wrapping_add(1);
                    self.next_queue_retry_seq
                });
            }
        }
        self.queue_retry_seq
            .retain(|id, _| active_queue_retries.contains(id) || seen_copyouts.contains(id));
        self.deferred_stores = waiting;
        // Store gauges change without events, so they are refreshed every pass.
        let stats = store.stats();
        self.store_in_flight = stats.inbound_in_flight > 0 || stats.outbound_in_flight > 0;
        self.metrics.store(stats);
        for handle in requeued {
            self.requeue(handle, false);
        }
        Ok(progress)
    }

    /// Reuse the ordinary admission path when an answer beats the first prefill.
    fn retry_late_pool_answers(&mut self) -> Result<bool> {
        use flare_selene::pool::LookupState;
        let mut progress = false;
        for slot in 0..self.active.len() {
            let Some(active) = self.active[slot].as_mut() else {
                continue;
            };
            let Some(ticket) = active.incoming.pool_lookup.as_ref() else {
                continue;
            };
            let live = self.scheduler.request(active.request)?;
            let eligible = matches!(
                live.phase,
                RequestPhase::Initialize | RequestPhase::Restore | RequestPhase::Prefill
            ) && live.consumed_tokens == live.reused_prompt_tokens()
                && live.generated_tokens == 0
                && !(live.phase == RequestPhase::Prefill
                    && live.last_use() > self.scheduler.completed())
                && active.incoming.prompt.conditioned_inputs.is_empty();
            let state = ticket.state();
            if !eligible || matches!(state, LookupState::None) {
                active.incoming.clear_pool_lookup();
                continue;
            }
            let LookupState::Ready(answer) = state else {
                continue;
            };
            if !answer
                .candidates
                .iter()
                .any(|candidate| candidate.plan.key.consumed_tokens > live.reused_prompt_tokens())
            {
                active.incoming.clear_pool_lookup();
                continue;
            }
            // Initialization or restoration may still own the slot.
            if live.last_use() > self.scheduler.completed() {
                continue;
            }
            let handle = active.request;
            active.checkpoint_accounting = live.checkpoint_accounting();
            self.scheduler.cancel(handle)?;
            self.requeue(handle, true);
            progress = true;
        }
        Ok(progress)
    }

    fn active(&self, handle: RequestHandle) -> Option<&Active<'_>> {
        self.active
            .get(handle.slot as usize)
            .and_then(Option::as_ref)
            .filter(|active| active.request == handle)
    }

    /// Return a retired request to the front of the queue for another admission.
    fn requeue(&mut self, handle: RequestHandle, host_lookup: bool) {
        if self.active(handle).is_none() {
            return;
        }
        let slot = handle.slot as usize;
        let mut reclaimed_grammar: Option<crate::grammar::RequestGrammar> = None;
        if let Some(active) = self.active[slot].as_mut()
            && active.async_grammar
        {
            active.async_grammar = false;
            match reclaim_async_grammar(
                self.grammar_delivery.as_ref(),
                slot,
                handle.generation,
            ) {
                Ok(grammar) => reclaimed_grammar = Some(grammar),
                Err(error) => {
                    let active = self.clear_active_slot(slot).unwrap();
                    active.incoming.fail(error);
                    return;
                }
            }
        }
        let active = self.clear_active_slot(slot).unwrap();
        let mut incoming = active.incoming;
        if let Some(grammar) = reclaimed_grammar {
            incoming.prompt.grammar = Some(grammar);
        }
        incoming.host_lookup = host_lookup;
        if !host_lookup {
            incoming.clear_pool_lookup();
        }
        incoming.clear_pre_token_submission();
        incoming.readmitted = true;
        // A request requeued before committing any token has not started output
        // yet, so its wait through the park and readmission is queue time. Once
        // a token has been committed, preserve the original first_scheduled_ns.
        if incoming.record.times.first_token_ns.is_none() {
            incoming.record.times.first_scheduled_ns = None;
        }
        self.parked.push_front((
            incoming,
            Parked {
                parked: Some(self.metrics.park_request(false)),
                checkpoint_accounting: active.checkpoint_accounting,
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                carried: active.carried,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
            },
        ));
    }

    fn observe_prefill_rate(
        &mut self,
        step: &ScheduledStep,
        tokens: u64,
        timing: crate::execution::ExecutionTiming,
    ) {
        let capacity = step.token_capacity as u64;
        if !step.kind.is_prefill()
            || step.lanes.len() != 1
            || capacity == 0
            || (step.lanes[0].tokens as u64).saturating_mul(2) < capacity
        {
            return;
        }
        let Some(duration_ns) = crate::scheduler::observed_duration_ns(timing)
            .or((timing.wall_ns > 0).then_some(timing.wall_ns))
        else {
            return;
        };
        let seconds = duration_ns as f64 * 1e-9;
        if tokens > 0 && seconds > 0.0 {
            self.prefill_rate = 0.8 * self.prefill_rate + 0.2 * (tokens as f64 / seconds);
        }
    }

    fn fail_all(&mut self, error: &Error) {
        for request in self.active.iter().flatten() {
            request.incoming.fail(error.clone());
        }
        for (request, parked) in &mut self.parked {
            parked.parked = None;
            request.fail(error.clone());
        }
        for request in &self.pending {
            request.fail(error.clone());
        }
        if let Some(omni) = self.omni.as_mut() {
            super::diffusion_runtime::fail_diffusion_queues(
                &mut omni.waiting,
                &mut omni.active,
                self.metrics,
                error,
            );
        }
        while let Ok(message) = self.receiver.try_recv() {
            match message {
                WorkerMessage::Text(group) => {
                    for request in group {
                        request.fail(error.clone());
                    }
                }
                WorkerMessage::Diffusion(batch) => {
                    for item in batch {
                        if !item.is_cancelled() {
                            item.fail(error.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }
}

/// The request admission would take next, as the export headroom check sees it:
/// the first eligible one, parked before pending, as the admission loop picks.
fn next_admission(
    scheduler: &RequestScheduler,
    parked: &VecDeque<(Incoming, Parked<'_>)>,
    pending: &VecDeque<Incoming>,
) -> Option<crate::scheduler::NextAdmission> {
    let resources = (
        scheduler.completed(),
        scheduler.free_page_count(),
        scheduler.free_writable_page_count(),
        scheduler.free_snapshot_count(),
        scheduler.free_slot_count(),
        scheduler.free_audio_slot_count(),
    );
    parked
        .iter()
        .map(|(incoming, _)| incoming)
        .chain(pending)
        .find(|incoming| {
            !incoming
                .blocked
                .is_some_and(|block| block.is_blocked(resources))
        })
        .map(|incoming| crate::scheduler::NextAdmission {
            prompt_tokens: incoming.prompt.tokens.len(),
            max_new_tokens: incoming.prompt.max_new_tokens,
            growable: true,
        })
}

/// Answers one export request in the iteration it arrived: validate, check
/// headroom, pin, then describe the chain to the store. Nothing is pinned after
/// a refusal, and the pin is recorded before the store hears of the export.
fn serve_export(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    exports: &mut HashMap<flare_selene::ExportId, crate::cache::CheckpointId>,
    next: Option<crate::scheduler::NextAdmission>,
    export: flare_selene::ExportId,
    (key, begin_tokens, want_row): (crate::cache::PrefixKey, u64, bool),
) -> Result<()> {
    use flare_selene::ExportRefusal;
    let refuse = |store: &mut dyn flare_selene::HostStore, reason| {
        store.export_refused(export, reason);
        Ok(())
    };
    if exports.contains_key(&export) {
        return refuse(store, ExportRefusal::Busy);
    }
    let id = match scheduler.checkpoint_by_key(&key) {
        Ok(id) => id,
        Err(reason) => return refuse(store, reason),
    };
    let Some(chain) = scheduler.export_chain(id, begin_tokens, want_row) else {
        return refuse(store, ExportRefusal::ChainGap);
    };
    if !scheduler.export_fits(id, next) {
        return refuse(store, ExportRefusal::NoHeadroom);
    }
    scheduler.pin_checkpoint(id)?;
    exports.insert(export, id);
    if store.export_pinned(export, chain).is_err() {
        // The store will not serve it and sends no end: release the pin here.
        exports.remove(&export);
        scheduler.unpin_checkpoint(id)?;
    }
    Ok(())
}

fn issue_pool_lookup(incoming: &mut Incoming, store: &mut dyn flare_selene::HostStore) {
    // Drop any previous ticket before requesting a replacement so a full lookup
    // registry releases its slot before admitting the replacement lookup.
    drop(incoming.pool_lookup.take());
    let plan = incoming.pool_plan.as_ref().unwrap();
    incoming.pool_lookup = store.begin_lookup(plan.history(), plan.resident_tokens());
    incoming.pool_lookup_started = incoming.pool_lookup.as_ref().and_then(|ticket| {
        matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            .then(std::time::Instant::now)
    });
}

fn begin_pool_lookup(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    incoming: &mut Incoming,
) -> bool {
    if !incoming.host_lookup || incoming.prompt_scored < incoming.prompt_score_end {
        return false;
    }
    let retry = incoming.pool_lookup.as_ref().is_some_and(|ticket| {
        matches!(ticket.state(), flare_selene::pool::LookupState::None)
    });
    if incoming.pool_plan.is_some() && !retry {
        let Some(ticket_resident) = incoming
            .pool_lookup
            .as_ref()
            .map(flare_selene::pool::LookupTicket::resident)
        else {
            // Arrived as a full GPU hit (or dropped a twice-shrunk ticket): refresh the
            // queued plan and issue a pool lookup if the GPU prefix was evicted while
            // waiting, unless a replacement lookup was already spent.
            if incoming.pool_lookup_reissued {
                return false;
            }
            let needs_lookup = {
                let plan = incoming.pool_plan.as_mut().unwrap();
                if scheduler.refresh_admission_plan_in_place(plan).is_err() {
                    return false;
                }
                plan.resident_tokens() < plan.history().token_count()
            };
            if needs_lookup {
                issue_pool_lookup(incoming, store);
            }
            return true;
        };
        if ticket_resident == 0 {
            return false;
        }
        let plan = incoming.pool_plan.as_mut().unwrap();
        if scheduler.refresh_admission_plan_in_place(plan).is_err() {
            return false;
        }
        if ticket_resident > plan.resident_tokens() {
            if !incoming.pool_lookup_reissued {
                incoming.pool_lookup_reissued = true;
                issue_pool_lookup(incoming, store);
            } else {
                drop(incoming.pool_lookup.take());
                incoming.pool_lookup_started = None;
            }
        }
        return true;
    }
    if let Some(plan) = incoming.pool_plan.as_mut() {
        if scheduler.refresh_admission_plan_in_place(plan).is_err() {
            return false;
        }
    } else {
        let cache_salt = incoming.effective_cache_salt();
        let Ok(plan) = scheduler.plan_admission_with_core_parameters_and_salt(
            &incoming.spec(),
            &incoming.prompt.core_parameters,
            cache_salt,
        ) else {
            return false;
        };
        incoming.pool_plan = Some(plan);
    }
    if incoming.pool_plan.as_ref().unwrap().resident_tokens() < incoming.prompt.tokens.len() as u64
    {
        issue_pool_lookup(incoming, store);
    }
    true
}

fn admit_with_checkpoint_accounting(
    scheduler: &mut RequestScheduler,
    spec: RequestSpec,
    core_parameters: &crate::model::CoreParameters,
    cache_salt: Option<&str>,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
) -> Result<RequestHandle> {
    let plan = scheduler.plan_admission_with_core_parameters_and_salt(
        &spec,
        core_parameters,
        cache_salt,
    )?;
    Ok(scheduler
        .admit_planned_with_checkpoint_accounting(spec, plan, None, accounting)?
        .handle)
}

/// Estimated GPU prefill nanoseconds saved by starting at `candidate_tokens` instead of
/// `resident_tokens`. Uses the scheduler's read-only graph-timing model when measured,
/// falling back to `gained / fallback_prefill_rate` only while prefill costs are cold.
#[allow(clippy::too_many_arguments)]
fn estimated_prefill_saved_ns(
    scheduler: &RequestScheduler,
    prompt_len: usize,
    resident_tokens: u64,
    candidate_tokens: u64,
    prompt_logprobs: bool,
    prefill_spans: &[std::ops::Range<usize>],
    conditioned_inputs: &[crate::scheduler::ConditionedInput],
    fallback_prefill_rate: f64,
) -> u64 {
    scheduler
        .estimate_prefill_delta_ns(
            prompt_len,
            resident_tokens as usize,
            candidate_tokens as usize,
            prompt_logprobs,
            prefill_spans,
            conditioned_inputs,
        )
        .unwrap_or_else(|| {
            let gained = candidate_tokens.saturating_sub(resident_tokens);
            ((gained as f64 / fallback_prefill_rate.max(1.0)) * 1e9) as u64
        })
}

/// Estimated GPU prefill seconds saved by starting at `candidate_tokens` instead of
/// `resident_tokens`.
fn estimated_prefill_saved_seconds(
    scheduler: &RequestScheduler,
    spec: &RequestSpec,
    prefill_spans: &[std::ops::Range<usize>],
    conditioned_inputs: &[crate::scheduler::ConditionedInput],
    resident_tokens: u64,
    candidate_tokens: u64,
    fallback_prefill_rate: f64,
) -> f64 {
    estimated_prefill_saved_ns(
        scheduler,
        spec.prompt.len(),
        resident_tokens,
        candidate_tokens,
        spec.prompt_logprobs,
        prefill_spans,
        conditioned_inputs,
        fallback_prefill_rate,
    ) as f64
        * 1e-9
}

fn conditioned_inputs_from_images(
    images: &[crate::frontend::images::PreparedImageInput],
) -> Vec<crate::scheduler::ConditionedInput> {
    images
        .iter()
        .map(crate::frontend::images::PreparedImageInput::conditioned_input)
        .collect()
}

struct HostAdmissionProbe<'a> {
    spec: RequestSpec,
    prefill_spans: &'a [std::ops::Range<usize>],
    conditioned_images: &'a [crate::frontend::images::PreparedImageInput],
    core_parameters: &'a crate::model::CoreParameters,
    cache_salt: Option<&'a str>,
    pool_lookup: Option<&'a flare_selene::pool::LookupTicket>,
    queued_plan: Option<&'a crate::scheduler::AdmissionPlan>,
    plan_refreshed: bool,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
}

/// Read-only probe returning the first worth-restore `InboundRequest` for `plan`, so
/// two-tier VMM migration budgets `inbound.pages` into `demote_need` before admission.
fn peek_inbound_for_migration(
    scheduler: &RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    spec: &RequestSpec,
    plan: &crate::scheduler::AdmissionPlan,
    incoming: &Incoming,
    prefill_rate: f64,
    row_restore_latency: &RowRestoreLatency,
) -> Option<crate::scheduler::InboundRequest> {
    let conditioned_inputs =
        conditioned_inputs_from_images(&incoming.prompt.conditioned_inputs);
    let mut before = u64::MAX;
    while let Some(hit) = store.lookup_for(
        incoming.pool_lookup.as_ref(),
        plan.history(),
        plan.resident_tokens(),
        before,
    ) {
        let prefill_saved_seconds = estimated_prefill_saved_seconds(
            scheduler,
            spec,
            &incoming.prompt.data.spans,
            &conditioned_inputs,
            plan.resident_tokens(),
            hit.consumed_tokens,
            prefill_rate,
        );
        let source = row_restore_source(&hit);
        let transfer_seconds = if hit.pages == 0 {
            hit.estimated_seconds
                .max(row_restore_latency.estimate_seconds(source))
        } else {
            hit.estimated_seconds
        };
        if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
            return Some(crate::scheduler::InboundRequest {
                key: hit.key,
                consumed_tokens: hit.consumed_tokens,
                pages: hit.pages,
            });
        }
        before = hit.consumed_tokens;
    }
    None
}

/// Plan the admission, look the history up in the host store above the GPU
/// checkpoint, and start a restore when the transfer beats recomputation.
fn admit_with_host_store(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    probe: HostAdmissionProbe<'_>,
    prefill_rate: f64,
    row_restore_latency: &mut RowRestoreLatency,
    metrics: &super::metrics::Metrics,
    restore_wait: &mut RestoreWait,
) -> Result<HostAdmission> {
    let HostAdmissionProbe {
        spec,
        prefill_spans,
        conditioned_images,
        core_parameters,
        cache_salt,
        pool_lookup,
        queued_plan,
        plan_refreshed,
        accounting,
    } = probe;
    let plan = match (queued_plan, plan_refreshed) {
        (Some(plan), true) => plan.clone(),
        (Some(plan), false) => {
            let mut plan = plan.clone();
            scheduler.refresh_admission_plan_in_place(&mut plan)?;
            plan
        }
        (None, _) => scheduler.plan_admission_with_core_parameters_and_salt(
            &spec,
            core_parameters,
            cache_salt,
        )?,
    };
    let reused = (plan.resident_tokens() != 0)
        .then(|| plan.history().key_at(plan.resident_tokens()))
        .flatten();
    let result = (|| {
        use crate::offload::LookupOutcome;
        if plan.resident_tokens() == plan.history().token_count() {
            return Ok(HostAdmission::Admitted(
                scheduler.admit_planned_with_checkpoint_accounting(
                    spec,
                    plan,
                    None,
                    accounting.clone(),
                )?
                .handle,
                None,
            ));
        }
        let conditioned_inputs = conditioned_inputs_from_images(conditioned_images);
        let mut outcome = LookupOutcome::NoMatch;
        let mut before = u64::MAX;
        let mut cost_samples = Vec::new();
        let selected = loop {
            let Some(hit) =
                store.lookup_for(pool_lookup, plan.history(), plan.resident_tokens(), before)
            else {
                break None;
            };
            let missing_tokens = hit.consumed_tokens.saturating_sub(plan.resident_tokens());
            let prefill_saved_seconds = estimated_prefill_saved_seconds(
                scheduler,
                &spec,
                prefill_spans,
                &conditioned_inputs,
                plan.resident_tokens(),
                hit.consumed_tokens,
                prefill_rate,
            );
            let source = row_restore_source(&hit);
            let transfer_seconds = if hit.pages == 0 {
                hit.estimated_seconds
                    .max(row_restore_latency.estimate_seconds(source))
            } else {
                hit.estimated_seconds
            };
            cost_samples.push((missing_tokens, transfer_seconds, prefill_saved_seconds));
            if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
                break Some((hit, source, transfer_seconds, prefill_saved_seconds));
            }
            // A slow pooled row-only source can be ranked ahead of an affordable local copy
            // at the same endpoint. Check the local store before shrinking `before` past it.
            if hit.pooled
                && hit.pages == 0
                && let Some(local_hit) =
                    store.lookup(plan.history(), plan.resident_tokens(), before)
                && !local_hit.pooled
                && local_hit.consumed_tokens == hit.consumed_tokens
            {
                let local_source = row_restore_source(&local_hit);
                let local_transfer_seconds = if local_hit.pages == 0 {
                    local_hit
                        .estimated_seconds
                        .max(row_restore_latency.estimate_seconds(local_source))
                } else {
                    local_hit.estimated_seconds
                };
                cost_samples.push((
                    missing_tokens,
                    local_transfer_seconds,
                    prefill_saved_seconds,
                ));
                if flare_selene::worth_restore(local_transfer_seconds, prefill_saved_seconds) {
                    break Some((
                        local_hit,
                        local_source,
                        local_transfer_seconds,
                        prefill_saved_seconds,
                    ));
                }
            }
            outcome = LookupOutcome::CostRejected;
            before = hit.consumed_tokens;
        };
        let record_cost_samples = |samples: &[(u64, f64, f64)]| {
            for &(missing, transfer, saved) in samples {
                metrics.host_lookup_cost(missing, transfer, saved);
            }
        };
        let Some((hit, source, transfer_seconds, prefill_saved_seconds)) = selected else {
            let handle = scheduler.admit_planned_with_checkpoint_accounting(
                spec,
                plan,
                None,
                accounting.clone(),
            )?
            .handle;
            // Lookups and cost histograms count once per admitted request, not per waiting probe.
            record_cost_samples(&cost_samples);
            scheduler.record_host_lookup();
            return Ok(HostAdmission::Admitted(handle, Some(outcome)));
        };
        if !scheduler.has_inbound_ticket(&hit.key) && !store.can_fetch(&hit) {
            if store.inbound_in_flight() > 0
                && restore_wait.defer(transfer_seconds, prefill_saved_seconds)
            {
                return Ok(HostAdmission::DeferredStoreInbound);
            }
            restore_wait.retry_at = None;
            let handle = scheduler.admit_planned_with_checkpoint_accounting(
                spec,
                plan,
                None,
                accounting.clone(),
            )?
            .handle;
            record_cost_samples(&cost_samples);
            scheduler.record_host_lookup();
            return Ok(HostAdmission::Admitted(
                handle,
                Some(LookupOutcome::EnqueueRejected),
            ));
        }
        let inbound = crate::scheduler::InboundRequest {
            key: hit.key,
            consumed_tokens: hit.consumed_tokens,
            pages: hit.pages,
        };
        let admitted = match scheduler.admit_planned_with_checkpoint_accounting(
            spec.clone(),
            plan,
            Some(inbound),
            accounting.clone(),
        ) {
            Ok(admitted) => admitted,
            Err(Error::Admission(AdmissionError::Capacity(failure))) => {
                // Resource holders may release snapshot backing without another admission.
                // Bound that wait by the same restore advantage used for fetch gating.
                if scheduler.resources_in_flight()
                    && restore_wait.defer(transfer_seconds, prefill_saved_seconds)
                {
                    return Err(Error::Admission(AdmissionError::Capacity(failure)));
                }
                restore_wait.retry_at = None;
                let handle = admit_with_checkpoint_accounting(
                    scheduler,
                    spec,
                    core_parameters,
                    cache_salt,
                    accounting.clone(),
                )?;
                record_cost_samples(&cost_samples);
                scheduler.record_host_lookup();
                return Ok(HostAdmission::Admitted(
                    handle,
                    Some(LookupOutcome::CapacityRejected),
                ));
            }
            Err(error) => return Err(error),
        };
        record_cost_samples(&cost_samples);
        scheduler.record_host_lookup();
        let Some(ticket) = admitted.ticket else {
            return Ok(HostAdmission::Admitted(
                admitted.handle,
                Some(LookupOutcome::Admitted),
            ));
        };
        let key = ticket.key;
        let row_only = hit.pages == 0;
        let admitted_accounting = scheduler.request(admitted.handle)?.checkpoint_accounting();
        if row_only {
            row_restore_latency.start(key, source);
        }
        if store.fetch(hit, ticket).is_err() {
            if row_only {
                row_restore_latency.finish(&key, false);
            }
            // No event follows a rejected fetch; this request is the ticket's only
            // waiter, so retire it and admit the request again without the store.
            scheduler.finish_inbound(key, false)?;
            return admit_with_checkpoint_accounting(
                scheduler,
                spec,
                core_parameters,
                cache_salt,
                Some(admitted_accounting),
            )
            .map(|handle| HostAdmission::Admitted(handle, Some(LookupOutcome::EnqueueRejected)));
        }
        Ok(HostAdmission::Admitted(
            admitted.handle,
            Some(LookupOutcome::Admitted),
        ))
    })();
    if matches!(result, Ok(HostAdmission::Admitted(..))) && let Some(key) = reused {
        store.reused(key);
    }
    result
}

fn clear_active_entry<'a>(
    active: &mut [Option<Active<'a>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
    slot: usize,
) -> Option<Active<'a>> {
    admissions[slot] = None;
    let removed = active[slot].take()?;
    // When the worker already delivered `prepared_image`, no reply remains in flight to
    // clear `preparing_image`, so releasing the slot must release the global preparation slot.
    // When `prepared_image` is `None`, any in-flight worker reply clears `preparing_image`
    // once drained by `complete_image_preparation`.
    if removed.prepared_image.is_some() {
        *preparing_image = None;
    }
    Some(removed)
}

fn cancel_stopped(
    stopped: &[RequestHandle],
    scheduler: &mut RequestScheduler,
    active: &mut [Option<Active<'_>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
) -> Result<()> {
    for (index, &handle) in stopped.iter().enumerate() {
        // Several tokens from one completion can encounter the same poisoned grammar.
        if stopped[..index].contains(&handle) {
            continue;
        }
        scheduler.cancel(handle)?;
        clear_active_entry(active, admissions, preparing_image, handle.slot as usize);
    }
    Ok(())
}

fn validate_sampling_admissions(
    step: &ScheduledStep,
    admissions: &[Option<crate::model::Admission>],
) -> Result<()> {
    if !step.kind.samples() {
        return Ok(());
    }
    if step.lanes.is_empty() {
        return Err("sampling submission has no request lanes".into());
    }
    for lane in &step.lanes {
        admissions
            .get(lane.request.slot as usize)
            .and_then(Option::as_ref)
            .filter(|admission| admission.handle == lane.request)
            .ok_or("sampling submission lacks its matching admission")?;
    }
    Ok(())
}

/// Number of target logit rows evaluated by asynchronous mid-graph grammar delivery for one lane.
fn async_grammar_lane_rows(kind: GraphKind, lane_tokens: usize) -> usize {
    if kind.is_prefill() || kind == GraphKind::Resume {
        1
    } else {
        lane_tokens.max(1)
    }
}

fn observe_submission(
    metrics: &super::metrics::Metrics,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    outstanding: usize,
) -> Result<()> {
    metrics.launched(step.kind);
    let (mut constrained, mut unconstrained) = (false, false);
    for lane in &step.lanes {
        if scheduler.request(lane.request)?.grammar_constrained {
            constrained = true;
        } else {
            unconstrained = true;
        }
    }
    if constrained {
        metrics.constrained_submission(
            outstanding,
            matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) && unconstrained,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Admission, PromptData};
    use crate::scheduler::SchedulerCapabilities;

    #[test]
    fn general_sampler_handles_mixed_positive_temperatures_with_matching_epochs() {
        use crate::scheduler::ScheduledLane;

        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|slot| {
            Some(Admission {
                handle: RequestHandle {
                    slot: slot as u32,
                    generation: 17 + slot as u64,
                },
                sampling: SamplingParameters {
                    temperature: if slot == 0 { 1. } else { 0.5 },
                    top_k: 1,
                    ..Default::default()
                },
                core_parameters: Default::default(),
                max_new_tokens: 16,
                prompt: vec![7],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: crate::model::AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            })
        });
        let lane = |slot: usize| ScheduledLane {
            request: RequestHandle {
                slot: slot as u32,
                generation: 17 + slot as u64,
            },
            start_position: 64,
            tokens: 1,
        };
        for kind in [
            GraphKind::Prefill,
            GraphKind::Decode,
            GraphKind::Resume,
            GraphKind::Speculative,
        ] {
            let mut step = ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
                kind,
                batch_capacity: 4,
                token_capacity: 1,
                mixed: None,
                lanes: vec![lane(3), lane(1)],
                requires_feedback: true,
            };
            validate_sampling_admissions(&step, &admissions).unwrap();
            let before = step.clone();
            step.lanes.push(lane(0));
            validate_sampling_admissions(&step, &admissions).unwrap();
            step.lanes.remove(2);
            assert_eq!(step, before);
            step.lanes.reverse();
            validate_sampling_admissions(&step, &admissions).unwrap();
            step.lanes[0].request.generation += 1;
            assert!(matches!(
                validate_sampling_admissions(&step, &admissions).unwrap_err(),
                Error::Execution(ExecutionError::State(_))
            ));
        }
        let mut step = ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
            kind: GraphKind::Decode,
            batch_capacity: 1,
            token_capacity: 1,
            mixed: None,
            lanes: vec![lane(0)],
            requires_feedback: false,
        };
        validate_sampling_admissions(&step, &admissions).unwrap();
        admissions[0] = None;
        assert!(validate_sampling_admissions(&step, &admissions).is_err());
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Vision,
        ] {
            step.kind = kind;
            validate_sampling_admissions(&step, &admissions).unwrap();
        }
    }

    #[test]
    fn grammar_metrics_count_submitted_lanes_and_ignore_unconstrained_pipeline_depth() {
        use crate::{cache::Fence, execution::CompletionRecord, scheduler::SchedulerLimits};

        fn submit(
            scheduler: &mut RequestScheduler,
            metrics: &super::super::metrics::Metrics,
            sequence: u64,
            outstanding: usize,
            kind: GraphKind,
        ) -> ScheduledPlan {
            let step = scheduler.phase_plan(kind, None);
            let fence = Fence(sequence * 2);
            scheduler.commit(&step, fence).unwrap();
            observe_submission(metrics, scheduler, &step, outstanding).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            for lane in &step.lanes {
                let live = scheduler.request(lane.request).unwrap();
                let samples = matches!(step.kind, GraphKind::Prefill | GraphKind::Decode);
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: live.generated_tokens as i64 + i64::from(samples),
                    token_id: if samples { 17 } else { -1 },
                    status: 1,
                    ..CompletionRecord::default()
                };
            }
            scheduler
                .complete(fence, &records, Default::default())
                .unwrap();
            if step.kind.is_prefill() {
                let capture = scheduler.phase_plan(GraphKind::Snapshot, None);
                assert_eq!(capture.kind, GraphKind::Snapshot);
                let copy_fence = Fence(fence.0 + 1);
                scheduler.commit(&capture, copy_fence).unwrap();
                let mut copies = vec![CompletionRecord::default(); 4];
                for lane in &capture.lanes {
                    let live = scheduler.request(lane.request).unwrap();
                    copies[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: copy_fence.0 as i64,
                        consumed_tokens: live.consumed_tokens as i64,
                        generated_tokens: live.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                scheduler
                    .complete(copy_fence, &copies, Default::default())
                    .unwrap();
            }
            step
        }

        let metrics = super::super::metrics::Metrics::new(0, 0, 0, 16);
        let mut scheduler = RequestScheduler::new(
            [5; 32],
            SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 4,
                snapshots: 40,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                vocabulary: 248320,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                    patch_features: 0,
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&crate::scheduler::tests::duration_graphs(4))
            .unwrap();
        let spec = |token, grammar_constrained| RequestSpec {
            message_boundaries: vec![],
            prompt: vec![token],
            conditioning: vec![],
            max_new_tokens: 20,
            grammar_constrained,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let constrained = scheduler.admit(spec(7, true)).unwrap();
        assert_eq!(
            submit(&mut scheduler, &metrics, 1, 1, GraphKind::Init).kind,
            GraphKind::Init
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 2, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        let only_constrained = submit(&mut scheduler, &metrics, 3, 1, GraphKind::Decode);
        assert_eq!(only_constrained.kind, GraphKind::Decode);
        assert_eq!(only_constrained.lanes.len(), 1);
        assert!(
            metrics
                .render()
                .contains("flare_mixed_grammar_decode_steps_total 0\n")
        );

        for token in [8, 9] {
            scheduler.admit(spec(token, false)).unwrap();
        }
        assert_eq!(
            submit(&mut scheduler, &metrics, 4, 1, GraphKind::Init).kind,
            GraphKind::Init
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 5, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 6, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        let mixed = submit(&mut scheduler, &metrics, 7, 1, GraphKind::Decode);
        assert_eq!(mixed.kind, GraphKind::Decode);
        assert_eq!(mixed.lanes.len(), 3);
        assert!(
            metrics
                .render()
                .contains("flare_mixed_grammar_decode_steps_total 1\n")
        );
        scheduler.cancel(constrained).unwrap();
        let unconstrained = submit(&mut scheduler, &metrics, 8, 2, GraphKind::Decode);
        assert_eq!(unconstrained.kind, GraphKind::Decode);
        assert_eq!(unconstrained.lanes.len(), 2);
        assert!(!unconstrained.requires_feedback);
        let text = metrics.render();
        assert!(text.contains("flare_mixed_grammar_decode_steps_total 1\n"));
        assert!(text.contains("flare_constrained_max_inflight 1\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"decode\"} 3\n"));
    }

    fn stream(capacity: usize) -> (Incoming, Generation) {
        let (events, receiver) = async_mpsc::channel(capacity);
        let (admission, admitted) = oneshot::channel();
        let (first_token, first_token_ready) = oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
        let outcome = RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            arrival_ns: super::super::observation::monotonic_ns(),
            publications: Default::default(),
            prompt: Prompt {
                tokens: vec![7],
                message_boundaries: vec![],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                conditioned_inputs: vec![],
                conditioning: vec![],
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 10,
                reasoning_cut: None,
                stop_sequences: vec![],
                stop_strings: vec![],
                logprobs: false,
                logprob_token_ids: vec![],
                prompt_logprobs: false,
                ignore_eos: false,
                cache_salt: None,
                grammar: None,
                tml_guard: None,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
            },
            derived_cache_salt: None,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            timings: Default::default(),
            record: Default::default(),
            host_lookup: true,
            readmitted: false,
            prompt_score_end: 0,
            prompt_scored: 0,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: RestoreWait::default(),
            one_shot_mask: None,
            fanout_leader: None,
        };
        (
            incoming,
            Generation {
                events: receiver,
                _capacity: None,
                admission: admitted,
                admission_resolved: false,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns: None,
            },
        )
    }

    #[test]
    fn response_event_budget_covers_observation_scores_and_reasoning_continuation() {
        let (mut incoming, _generation) = stream(2);
        let prompt = &mut incoming.prompt;
        prompt.max_new_tokens = 1_000_000;
        assert_eq!(prompt.output_event_capacity(128, false, false).unwrap(), 1_000_003);
        assert_eq!(prompt.output_event_capacity(128, true, false).unwrap(), 2_000_003);
        assert_eq!(prompt.output_event_capacity(128, false, true).unwrap(), 2_000_005);
        prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![8],
            after: 20,
            output: None,
        });
        prompt.prompt_logprobs = true;
        assert_eq!(prompt.output_event_capacity(128, true, false).unwrap(), 2_000_044);
        prompt.max_new_tokens = 0;
        prompt.reasoning_cut = None;
        assert_eq!(prompt.output_event_capacity(128, false, false).unwrap(), 128);
        assert!(prompt.output_event_capacity(usize::MAX, true, false).is_err());
    }

    #[test]
    fn readmission_omits_published_scores_and_preserves_the_original_prompt_end() {
        let (mut incoming, _generation) = stream(2);
        incoming.prompt_score_end = 8193;
        assert_eq!(incoming.prompt_score_range(0, 4096), 0..4097);
        incoming.prompt_scored = 4097;
        incoming.readmitted = true;
        assert!(incoming.prompt_score_range(0, 4096).is_empty());
        assert_eq!(incoming.prompt_score_range(4096, 4096), 4097..8193);
        incoming.prompt_scored = 8193;
        assert!(incoming.prompt_score_range(8192, 4096).is_empty());
    }

    #[test]
    fn only_successful_output_events_count_as_publication() {
        let (mut incoming, mut generation) = stream(2);
        incoming.observation = Some(false);
        incoming.observe_token(7, 0);
        assert_eq!(incoming.publications.get(), 0);
        incoming.emit_token(7);
        assert_eq!(incoming.publications.get(), 1);
        incoming.emit_token(8);
        assert_eq!(incoming.publications.get(), 1);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken { .. })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(7))
        ));
    }

    #[tokio::test]
    async fn admission_waits_for_one_choice_and_preserves_later_failures() {
        let (first, first_generation) = stream(2);
        let (second, second_generation) = stream(2);
        let mut generations = [first_generation, second_generation];
        let mut admission = Box::pin(await_admission(&mut generations));
        assert!(futures_util::poll!(&mut admission).is_pending());
        first.notify_admission(Ok(()));
        admission.await.unwrap();
        second.reject_admission(Error::admission(AdmissionError::Capacity, "full"));
        assert!(matches!(
            generations[1].events.recv().await,
            Some(GenerationEvent::AdmissionRejected(Error::Admission(
                AdmissionError::Capacity(_)
            )))
        ));
        first.fail(Error::execution(ExecutionError::Worker, "stopped"));
        assert!(matches!(
            generations[0].events.recv().await,
            Some(GenerationEvent::Error(Error::Execution(
                ExecutionError::Worker(_)
            )))
        ));
    }

    #[tokio::test]
    async fn admission_reports_rejection_and_worker_disconnect_before_output() {
        let (incoming, generation) = stream(2);
        incoming.reject_admission(Error::admission(AdmissionError::Context, "too long"));
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Admission(AdmissionError::Context(_)))
        ));
        let (incoming, generation) = stream(2);
        drop(incoming);
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Execution(ExecutionError::Worker(_)))
        ));
        let (incoming, generation) = stream(2);
        incoming.notify_admission(Ok(()));
        incoming.fail(Error::execution(ExecutionError::Worker, "stopped"));
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Execution(ExecutionError::Worker(_)))
        ));
        await_admission(&mut []).await.unwrap();
    }

    fn retirement_scheduler() -> RequestScheduler {
        let mut scheduler = RequestScheduler::new(
            [3; 32],
            crate::scheduler::SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 4,
                snapshots: 40,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                vocabulary: 6,
                page_tokens: 64,
                vision: crate::model::testing::metadata().vision,

                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&crate::scheduler::tests::duration_graphs(2))
            .unwrap();
        scheduler
    }

    #[test]
    fn continuation_seeds_depend_on_the_seed_and_the_preemption_point() {
        assert_eq!(continuation_seed(7, 100), continuation_seed(7, 100));
        assert_ne!(continuation_seed(7, 100), continuation_seed(7, 101));
        assert_ne!(continuation_seed(7, 100), continuation_seed(8, 100));
        assert_ne!(continuation_seed(7, 100), 7);
    }

    fn retirement_spec(grammar_constrained: bool) -> RequestSpec {
        RequestSpec {
            message_boundaries: vec![],
            prompt: vec![0],
            conditioning: vec![],
            max_new_tokens: 10,
            grammar_constrained,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        }
    }

    #[test]
    fn poisoned_grammar_vector_retires_once_and_preserves_other_request() {
        use crate::{
            cache::Fence,
            execution::{CompletionRecord, TokenVector},
        };

        let vocab: tokenizers::models::bpe::Vocab = ["a", "b", "c", "d", "x"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_owned(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
            .unwrap();
        let compiler = crate::grammar::GrammarCompiler::new(&tokenizer, 6, &[5], &[]).unwrap();
        let mut grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
        grammar.advance(0).unwrap();

        let mut scheduler = retirement_scheduler();
        scheduler.enable_speculation(&[1, 4]).unwrap();
        scheduler.fixed_speculative_width(Some(4)).unwrap();
        let failed = scheduler.admit(retirement_spec(false)).unwrap();
        for (sequence, expected) in [
            (1, GraphKind::Init),
            (2, GraphKind::Prefill),
            (3, GraphKind::Snapshot),
        ] {
            let step = scheduler.plan().unwrap();
            assert_eq!(step.kind, expected);
            scheduler.commit(&step, Fence(sequence)).unwrap();
            let sampled = expected != GraphKind::Init;
            let mut records = vec![CompletionRecord::default(); 4];
            records[failed.slot as usize] = CompletionRecord {
                generation: failed.generation as i64,
                submission_sequence: sequence as i64,
                consumed_tokens: i64::from(sampled),
                generated_tokens: i64::from(sampled),
                token_id: if expected == GraphKind::Prefill {
                    0
                } else {
                    -1
                },
                status: 1,
                ..Default::default()
            };
            scheduler
                .complete(Fence(sequence), &records, Default::default())
                .unwrap();
        }
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.kind, step.token_capacity),
            (GraphKind::Speculative, 4)
        );
        scheduler.commit(&step, Fence(4)).unwrap();
        let other = scheduler.admit(retirement_spec(false)).unwrap();
        let other_pages = scheduler
            .request(other)
            .unwrap()
            .pages()
            .collect::<Vec<_>>();
        let mut records = vec![CompletionRecord::default(); 4];
        records[failed.slot as usize] = CompletionRecord {
            generation: failed.generation as i64,
            submission_sequence: 4,
            consumed_tokens: 4,
            generated_tokens: 4,
            token_id: 2,
            status: 1,
            vector: Some(TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                draft_cache_consumed: 3,
                verification_width: 4,
                tokens: vec![4, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                ..Default::default()
            }),
            ..Default::default()
        };
        let generated = scheduler
            .complete(Fence(4), &records, Default::default())
            .unwrap();
        assert_eq!(
            generated
                .iter()
                .map(|token| token.token)
                .collect::<Vec<_>>(),
            [4, 1, 2]
        );
        let (mut incoming, mut generation) = stream(16);
        incoming.observation = Some(false);
        incoming.prompt.grammar = Some(grammar);
        let failure_metrics = incoming.metrics.clone();
        let (other_incoming, mut other_generation) = stream(16);
        let make_active = |handle, incoming| Active {
            request: handle,
            incoming,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            stops: super::super::stops::TokenStops::new(vec![], 6).unwrap(),
            text_stops: None,
            held_logprobs: VecDeque::new(),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            pending_one_shot_park: None,
            async_grammar: false,
        };
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        active[failed.slot as usize] = Some(make_active(failed, incoming));
        active[other.slot as usize] = Some(make_active(other, other_incoming));
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        for handle in [failed, other] {
            admissions[handle.slot as usize] = Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 10,
                prompt: vec![0],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: crate::model::AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
        }
        let mut stopped = Vec::new();
        for token in generated {
            let request = active[token.request.slot as usize].as_mut().unwrap();
            request.incoming.observe_token(token.token, 0);
            let error = request
                .incoming
                .prompt
                .grammar
                .as_mut()
                .unwrap()
                .advance(token.token)
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "token 4 is forbidden by the grammar mask"
            );
            request.incoming.fail(
                ExecutionError::Completion(Failure::caused_by(
                    format!("grammar advancement failed: {error}"),
                    error,
                ))
                .into(),
            );
            stopped.push(token.request);
        }
        assert_eq!(stopped, [failed; 3]);
        assert_eq!(failure_metrics.failed.load(Ordering::Relaxed), 1);
        let mut preparing_image = Some(failed);
        active[failed.slot as usize].as_mut().unwrap().prepared_image =
            Some(crate::frontend::images::ProcessedImages::default());
        cancel_stopped(
            &stopped,
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut preparing_image,
        )
        .unwrap();
        assert_eq!(preparing_image, None);
        assert!(scheduler.request(failed).is_err());
        assert!(active[failed.slot as usize].is_none());
        assert!(admissions[failed.slot as usize].is_none());
        assert_eq!(scheduler.stats().active_requests, 1);
        assert_eq!(
            scheduler
                .request(other)
                .unwrap()
                .pages()
                .collect::<Vec<_>>(),
            other_pages
        );
        assert_eq!(scheduler.request(other).unwrap().generated_tokens, 0);
        assert_eq!(active[other.slot as usize].as_ref().unwrap().request, other);
        assert_eq!(
            admissions[other.slot as usize].as_ref().unwrap().handle,
            other
        );
        assert_eq!(scheduler.plan().unwrap().lanes[0].request, other);
        assert!(matches!(
            other_generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        let mut observed = Vec::new();
        let mut errors = 0;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns: None,
                } => observed.push(token),
                GenerationEvent::Error(Error::Execution(ExecutionError::Completion(_))) => {
                    errors += 1
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(observed, [4, 1, 2]);
        assert_eq!(errors, 1);
    }

    #[test]
    fn duplicate_retirement_keeps_resources_until_pending_fence_completes() {
        use crate::{cache::Fence, execution::CompletionRecord};

        let mut scheduler = retirement_scheduler();
        let handle = scheduler.admit(retirement_spec(false)).unwrap();
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(1)).unwrap();
        let free_pages = scheduler.free_page_count();
        let free_snapshots = scheduler.free_snapshot_count();
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        cancel_stopped(
            &[handle, handle],
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut None,
        )
        .unwrap();
        assert_eq!(scheduler.stats().retiring_slots, 1);
        assert_eq!(scheduler.free_page_count(), free_pages);
        assert_eq!(scheduler.free_snapshot_count(), free_snapshots);
        let mut records = vec![CompletionRecord::default(); 4];
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        assert!(
            scheduler
                .complete(Fence(1), &records, Default::default())
                .unwrap()
                .is_empty()
        );
        assert_eq!(scheduler.stats().retiring_slots, 0);
        assert_eq!(scheduler.free_page_count(), 4);
        assert_eq!(scheduler.free_snapshot_count(), 40);
        let reused = scheduler.admit(retirement_spec(false)).unwrap();
        assert_eq!(reused.slot, handle.slot);
        assert!(reused.generation > handle.generation);
    }

    #[test]
    fn retirement_deduplication_preserves_generation_and_first_occurrence_order() {
        let mut scheduler = retirement_scheduler();
        let first = scheduler.admit(retirement_spec(false)).unwrap();
        let second = scheduler.admit(retirement_spec(false)).unwrap();
        let different_epoch = RequestHandle {
            generation: first.generation + 1,
            ..first
        };
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        let error = cancel_stopped(
            &[first, first, different_epoch, second],
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut None,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Execution(ExecutionError::State(_))));
        assert!(scheduler.request(first).is_err());
        assert!(scheduler.request(second).is_ok());
    }

    #[test]
    fn worker_string_stop_keeps_raw_final_token_and_suppresses_subtoken_suffix() {
        let frontend = super::super::stops::string_tests::frontend();
        let (mut incoming, mut generation) = stream(16);
        incoming.observation = Some(false);
        incoming.prompt.stop_strings = vec!["END".into()];
        let mut request = Active {
            request: RequestHandle {
                slot: 0,
                generation: 1,
            },
            incoming,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            stops: super::super::stops::TokenStops::new(vec![], 248320).unwrap(),
            held_logprobs: VecDeque::new(),
            text_stops: Some(
                super::super::stops::TextStops::new(&frontend, vec!["END".into()]).unwrap(),
            ),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            pending_one_shot_park: None,
            async_grammar: false,
        };
        request.incoming.observe_token(0, 0);
        assert!(!request.emit_output(0, &[248046], None).unwrap());
        request.incoming.observe_token(1, 0);
        assert!(request.emit_output(1, &[248046], None).unwrap());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 0,
                timestamp_ns: None
            })
        ));
        assert!(
            matches!(generation.events.try_recv(), Ok(GenerationEvent::Protocol(pieces)) if pieces == vec![crate::output::Piece::Token(0),crate::output::Piece::Text("before".into())])
        );
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 1,
                timestamp_ns: None
            })
        ));
        assert!(generation.events.try_recv().is_err());
        assert_eq!(
            request.text_stops.as_mut().unwrap().finish(None).unwrap(),
            (vec![], true)
        );
    }

    #[test]
    fn an_undersized_event_budget_cancels_and_preserves_the_first_failure() {
        let (incoming, mut generation) = stream(2);
        incoming.emit_token(11);
        incoming.emit_token(12);
        assert!(!incoming.cancelled.load(Ordering::Acquire));
        incoming.emit_token(13);
        incoming.emit_token(14);
        incoming.fail("a later shutdown error".into());
        assert!(incoming.cancelled.load(Ordering::Acquire));
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(
            generation.failure().to_string(),
            "generation exceeded its output event budget"
        );
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(11))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(12))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
    }

    #[test]
    fn observations_keep_raw_stop_and_eos_ids_without_changing_visible_tokens() {
        let (mut incoming, mut generation) = stream(16);
        incoming.observe_token(9, 0);
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        incoming.observation = Some(false);
        let mut stops =
            super::super::stops::TokenStops::new(vec![vec![10, 248046]], 248320).unwrap();
        for token in [9, 10, 248046] {
            incoming.observe_token(token, 0);
            let (visible, _) = stops.push(token);
            for value in visible {
                incoming.emit_token(value);
            }
        }
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 9,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(9))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 10,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 248046,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        assert!(!incoming.cancelled.load(Ordering::Acquire));
    }

    #[test]
    fn deferred_completion_histograms_follow_request_outcome_transitions() {
        let finished_event = || GenerationEvent::Finished {
            prompt_tokens: 12,
            generated_tokens: 4,
            reused_prompt_tokens: 0,
            reason: "length",
            stop_sequence: None,
            termination: crate::output::Termination::OutputLimit,
        };
        let completed_req = || super::super::metrics::CompletedRequest {
            prompt_tokens: 12,
            reused_prompt_tokens: 0,
            generated_tokens: 4,
        };
        let make_deferred = |budget: usize| {
            let (mut incoming, mut generation) = stream(budget);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), true);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.record.max_tokens = 4;
            (incoming, generation)
        };

        // 1. Output validation failure after emit_finished_with must not record histograms.
        let (mut incoming, generation) = make_deferred(4);
        incoming.emit_finished_with(finished_event(), completed_req());
        generation.fail_output();
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_failed_total 1\n"));
        assert!(text.contains("\nflare_requests_completed_total 0\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 0\n"));

        // 2. Dropping generation after emit_finished_with cancels without recording histograms.
        let (mut incoming, generation) = make_deferred(4);
        incoming.emit_finished_with(finished_event(), completed_req());
        drop(generation);
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_cancelled_total 1\n"));
        assert!(text.contains("\nflare_requests_completed_total 0\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 0\n"));

        // 3. Terminal event-budget overflow fails without recording histograms.
        let (mut incoming, _generation) = make_deferred(1);
        incoming.emit_token(1);
        incoming.emit_finished_with(finished_event(), completed_req());
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_failed_total 1\n"));
        assert!(text.contains("\nflare_requests_completed_total 0\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 0\n"));

        // 4. Confirmed complete_output() flushes both completed counter and histograms once.
        let (mut incoming, generation) = make_deferred(4);
        incoming.emit_finished_with(finished_event(), completed_req());
        assert!(incoming.metrics.render().contains("\nflare_request_prompt_tokens_count 0\n"));
        generation.complete_output();
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_completed_total 1\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 1\n"));
    }

    #[test]
    fn observation_timestamps_are_monotonic_and_count_toward_the_event_budget() {
        let (mut incoming, mut generation) = stream(2);
        incoming.observation = Some(true);
        let start = super::super::observation::monotonic_ns();
        incoming.observe_token(248044, 0);
        incoming.observe_token(17, 0);
        incoming.observe_token(18, 0);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        let mut previous = start;
        for expected in [248044, 17] {
            let GenerationEvent::ObservedToken {
                token,
                timestamp_ns: Some(timestamp),
            } = generation.events.try_recv().unwrap()
            else {
                panic!("missing raw observation")
            };
            assert_eq!(token, expected);
            assert!(timestamp >= previous);
            previous = timestamp;
        }
        assert!(matches!(
            generation.failure(),
            Error::Execution(ExecutionError::Completion(_))
        ));
    }

    #[test]
    fn outcome_terminal_budget_overflow_and_deferred_drop_orderings() {
        let finished_event = || GenerationEvent::Finished {
            prompt_tokens: 1,
            generated_tokens: 2,
            reused_prompt_tokens: 0,
            reason: "stop",
            stop_sequence: None,
            termination: crate::output::Termination::Eos,
        };

        // Event-budget overflow during token emission or terminal `Finished`
        // emission must record `failed` (never `completed` or `cancelled`) for
        // both direct (`defer_completion = false`) and deferred (`true`) streams.
        for defer_completion in [false, true] {
            // Overflow on the terminal `Finished` event itself.
            let (mut incoming, mut generation) = stream(2);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), defer_completion);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.emit_token(1);
            incoming.emit_token(2);
            incoming.emit_finished(finished_event());
            assert!(incoming.cancelled.load(Ordering::Acquire));
            incoming.record_cancelled();
            assert_eq!(
                generation.failure().to_string(),
                "generation exceeded its output event budget"
            );
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);
            // Draining buffered tokens and dropping `generation` must not double-count.
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(1))));
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(2))));
            assert!(generation.events.try_recv().is_err());
            drop(generation);
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);

            let finished = incoming.metrics.finished.each_ref().map(|n| n.load(Ordering::Relaxed));
            assert_eq!(finished[FinishReason::Error as usize], 1);
            assert_eq!(finished.iter().sum::<u64>(), 1);

            // Overflow on a trailing stop token just before `emit_finished` must
            // suppress the terminal `Finished` event even if space later opens.
            let (mut incoming, mut generation) = stream(1);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), defer_completion);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.emit_token(1);
            incoming.emit_token(2);
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(1))));
            incoming.emit_finished(finished_event());
            assert!(generation.events.try_recv().is_err());
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);
        }

        // Deferred reader drop without output validation settles as `cancelled`
        // regardless of whether the drop precedes or follows worker completion.
        for drop_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if drop_first {
                outcome.on_reader_drop();
                outcome.record_generated(FinishReason::Stop);
            } else {
                outcome.record_generated(FinishReason::Stop);
                outcome.on_reader_drop();
            }
            assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);
        }

        // Direct callers (`defer_completion = false`) still count worker
        // completion as `completed` even if the reader dropped concurrently.
        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
        let outcome = RequestOutcome::new(metrics.clone(), false);
        outcome.on_reader_drop();
        outcome.record_generated(FinishReason::Stop);
        assert_eq!(metrics.completed.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);

        // Output failure settles as `failed` whether it runs before or after worker
        // completion, and blocks any subsequent worker cancellation or completion.
        for generated_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if generated_first {
                outcome.record_generated(FinishReason::Stop);
            }
            outcome.record_failed();
            outcome.record_generated(FinishReason::Stop);
            outcome.record_cancelled();
            outcome.record_completed(FinishReason::Stop);
            outcome.on_reader_drop();
            assert_eq!(metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn outcome_concurrent_worker_and_consumer_transitions_record_exactly_one_metric() {
        use std::sync::Barrier;

        #[derive(Clone, Copy)]
        enum WorkerOp {
            Generated,
            Cancelled,
            Failed,
        }
        #[derive(Clone, Copy)]
        enum ConsumerOp {
            Complete,
            Fail,
            Drop,
        }

        let worker_ops = [WorkerOp::Generated, WorkerOp::Cancelled, WorkerOp::Failed];
        let consumer_ops = [ConsumerOp::Complete, ConsumerOp::Fail, ConsumerOp::Drop];

        for defer_completion in [false, true] {
            for &w_op in &worker_ops {
                for &c_op in &consumer_ops {
                    for _ in 0..128 {
                        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
                        let outcome = RequestOutcome::new(metrics.clone(), defer_completion);
                        let barrier = Barrier::new(2);
                        std::thread::scope(|scope| {
                            let worker_outcome = outcome.clone();
                            let b1 = &barrier;
                            scope.spawn(move || {
                                b1.wait();
                                match w_op {
                                    WorkerOp::Generated => {
                                        worker_outcome.record_generated(FinishReason::Stop)
                                    }
                                    WorkerOp::Cancelled => worker_outcome.record_cancelled(),
                                    WorkerOp::Failed => worker_outcome.record_failed(),
                                }
                            });
                            let consumer_outcome = outcome.clone();
                            let b2 = &barrier;
                            scope.spawn(move || {
                                b2.wait();
                                match c_op {
                                    ConsumerOp::Complete => {
                                        consumer_outcome.record_completed(FinishReason::Stop)
                                    }
                                    ConsumerOp::Fail => consumer_outcome.record_failed(),
                                    ConsumerOp::Drop => consumer_outcome.on_reader_drop(),
                                }
                            });
                        });
                        let counts = (
                            metrics.completed.load(Ordering::Relaxed),
                            metrics.cancelled.load(Ordering::Relaxed),
                            metrics.failed.load(Ordering::Relaxed),
                        );
                        assert_eq!(
                            counts.0 + counts.1 + counts.2,
                            1,
                            "expected exactly one counter increment for defer={defer_completion}, counts={counts:?}"
                        );
                        let finished = metrics.finished.each_ref().map(|n| n.load(Ordering::Relaxed));
                        assert_eq!(finished.iter().sum::<u64>(), 1);
                        assert_eq!(finished[FinishReason::Stop as usize], counts.0);
                        assert_eq!(finished[FinishReason::Abort as usize], counts.1);
                        assert_eq!(finished[FinishReason::Error as usize], counts.2);
                        if defer_completion {
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Drop)) {
                                assert_eq!(counts, (0, 1, 0));
                            }
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Fail)) {
                                assert_eq!(counts, (0, 0, 1));
                            }
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Complete)) {
                                assert_eq!(counts, (1, 0, 0));
                            }
                        } else if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Drop)) {
                            assert_eq!(counts, (1, 0, 0));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn disconnected_output_cancels_without_reporting_an_execution_failure() {
        let (incoming, generation) = stream(2);
        let failure = generation.failure.clone();
        drop(generation);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        incoming.emit_token(11);
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 0);
        assert!(failure.lock().unwrap().is_none());
    }

    #[test]
    fn resource_rejection_is_distinct_from_execution_failure_and_retains_first_error() {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            crate::scheduler::SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 1,
                snapshots: 2,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                vocabulary: 248320,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                    patch_features: 0,
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        let spec = || RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7],
            conditioning: vec![],
            max_new_tokens: 10,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let active = scheduler.admit(spec()).unwrap();
        let rejected = scheduler.admit(spec()).unwrap_err();
        let (incoming, mut generation) = stream(2);
        incoming.reject_admission(rejected.clone());
        incoming.fail("later runtime error".into());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::AdmissionRejected(message)) if matches!(message, Error::Admission(AdmissionError::Capacity(_))) && message.to_string() == rejected.to_string()
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        assert!(matches!(
            generation.failure(),
            Error::Admission(AdmissionError::Capacity(_))
        ));
        assert_eq!(generation.failure().to_string(), rejected.to_string());
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(scheduler.stats().active_requests, 1);
        assert_eq!(scheduler.free_page_count(), 0);
        assert_eq!(scheduler.free_snapshot_count(), 2);

        let (execution, mut generation) = stream(2);
        execution.fail(rejected.clone());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Error(message)) if matches!(message, Error::Admission(AdmissionError::Capacity(_))) && message.to_string() == rejected.to_string()
        ));
        scheduler.cancel(active).unwrap();
        assert_eq!(scheduler.free_page_count(), 1);
        assert_eq!(scheduler.free_snapshot_count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn rank_process_offload_gate_accepts_joined_pool_only_and_rejects_single_process() {
        use flare_selene::{
            offload::{self, Binding as SeleneBinding, PrefixCacheOffload, PrepareInputs, Startup},
            pool::{Budget, PoolBuilder, PoolOffer, PoolOptions, pool_peer, pool_rank_zero},
            testing::{IdentityRegistrar, geometry},
        };
        use std::{
            net::{TcpListener, TcpStream},
            sync::Arc,
        };

        let make_stream = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (
                crate::execution::RankStream::Tcp(server),
                crate::execution::RankStream::Tcp(client),
            )
        };

        // 1. None offload is always allowed with RankPeers::Processes.
        let (s0, _c0) = make_stream();
        let peers_one = crate::execution::RankPeers::Processes(vec![s0]);
        assert!(validate_rank_process_offload(Some(&peers_one), None).is_ok());

        // 2. Single-process memory store is rejected with RankPeers::Processes,
        //    and allowed when peers is None.
        let geo = geometry(64, &[("kv", 4096)], 4096);
        let mem_layout = flare_selene::Layout::new(std::slice::from_ref(&geo)).unwrap();
        let mem_prep = offload::prepare_with_inputs(
            &PrefixCacheOffload {
                memory_bytes: Some(mem_layout.page_record_bytes * 4),
                compression: offload::KvCompression::Cpu,
                ..Default::default()
            },
            [5; 32],
            vec![geo.clone()],
            vec![(0, 0)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: None,
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        let mem_shared = mem_prep.into_shared().unwrap();
        let mem_binding = crate::offload::Binding::new(
            SeleneBinding::new(mem_shared, 0),
            Vec::new(),
            None,
            crate::offload::GpuCodecSleepHandle::default(),
        );
        assert!(validate_rank_process_offload(None, Some(&mem_binding)).is_ok());
        let err = validate_rank_process_offload(Some(&peers_one), Some(&mem_binding))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("the host prefix store requires every rank in one process"),
            "{err}"
        );

        // 3. Multi-host pool-only binding: rejected before join_rank_zero,
        //    accepted for exact peer count after join_rank_zero, rejected for mismatched count.
        let mut manager = selene_manager::testing::Manager::new();
        manager.run();
        let pool_opts = PoolOptions {
            address: manager.address(),
            ca: None,
        };
        let fp = flare_selene::geometry::fingerprint(std::slice::from_ref(&geo));
        let offer0 = PoolOffer {
            enabled: true,
            identity: [6; 32],
            layout: fp,
            codec_profile: None,
            rank: 0,
            world: 2,
            gpu_uuid: [1; 16],
        };
        let offer1 = PoolOffer {
            enabled: true,
            identity: [6; 32],
            layout: fp,
            codec_profile: None,
            rank: 1,
            world: 2,
            gpu_uuid: [2; 16],
        };
        let records = vec![offer0.encode(), offer1.encode()];
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let peer_records = records.clone();
        let peer_peers_handle = std::thread::spawn(move || {
            pool_peer(offer1, &peer_records, || {
                Ok(vec![rx.recv().unwrap(), Vec::new()])
            })
            .unwrap()
            .unwrap()
        });
        let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
        let zero_peers = pool_rank_zero(offer0, &records, &[(addr, addr)], |mut offers| {
            tx.send(offers.remove(1)).unwrap();
            Ok(())
        })
        .unwrap()
        .unwrap();
        let peer_peers = peer_peers_handle.join().unwrap();

        let peer_pool_opts = pool_opts.clone();
        let peer_geo = geo.clone();
        let peer_handle = std::thread::spawn(move || {
            let (mut pool, _) = PoolBuilder {
                options: &peer_pool_opts,
                identity: [6; 32],
                geometry: std::slice::from_ref(&peer_geo),
                gpu_uuids: vec![[2; 16]],
                registration_context: 1,
                budget: Budget {
                    host: Ok(u64::MAX),
                    devices: vec![(u64::MAX, false)],
                },
                peers: Some(peer_peers),
                disk: false,
            }
            .start(Arc::new(IdentityRegistrar))
            .unwrap();
            pool.close().unwrap();
        });

        struct NoCopies;
        impl offload::CopierFactory for NoCopies {
            fn mapped(
                &self,
                _: &[(usize, i32)],
                _: Vec<flare_selene::CacheGeometry>,
                _: &flare_selene::slab::SlabPool,
            ) -> flare_selene::Result<flare_selene::SharedCopier> {
                panic!("no mapped copier expected")
            }
            fn unmapped(
                &self,
                _: &[(usize, i32)],
                _: Vec<flare_selene::CacheGeometry>,
            ) -> flare_selene::Result<Box<dyn flare_selene::PageCopier>> {
                panic!("no unmapped copier expected")
            }
        }

        let mut startup = Startup::default();
        startup
            .start_pool(
                PoolBuilder {
                    options: &pool_opts,
                    identity: [6; 32],
                    geometry: std::slice::from_ref(&geo),
                    gpu_uuids: vec![[1; 16]],
                    registration_context: 0,
                    budget: Budget {
                        host: Ok(u64::MAX),
                        devices: vec![(u64::MAX, false)],
                    },
                    peers: Some(zero_peers),
                    disk: false,
                },
                Arc::new(IdentityRegistrar),
                Ok,
            )
            .unwrap();
        let prep = offload::prepare_with_inputs(
            &PrefixCacheOffload {
                memory_bytes: Some(0),
                pool: Some(pool_opts),
                ..Default::default()
            },
            [6; 32],
            vec![geo],
            vec![(0, 0)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: Some((0, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        startup.attach(prep, &NoCopies).unwrap();
        let pool_binding = crate::offload::Binding::new(
            startup.binding(0).unwrap(),
            Vec::new(),
            None,
            crate::offload::GpuCodecSleepHandle::default(),
        );

        // Before join_rank_zero: rejected with the single-process error.
        let pre_join_err = validate_rank_process_offload(Some(&peers_one), Some(&pool_binding))
            .unwrap_err()
            .to_string();
        assert!(
            pre_join_err.contains("the host prefix store requires every rank in one process"),
            "{pre_join_err}"
        );

        // Join rank zero with 1 peer agreeing no disk store.
        let summary = offload::sharded::join_rank_zero(startup.shared(), &[(addr, addr)], |_| {
            Ok(vec![Vec::new(), vec![0]])
        })
        .unwrap();
        assert_eq!(summary.as_deref(), Some("pool only, restores only"));

        // After join_rank_zero: accepted for 1 peer, rejected for 2 peers.
        assert!(validate_rank_process_offload(Some(&peers_one), Some(&pool_binding)).is_ok());
        let (s1, _c1) = make_stream();
        let (s2, _c2) = make_stream();
        let peers_two = crate::execution::RankPeers::Processes(vec![s1, s2]);
        let mismatch_err = validate_rank_process_offload(Some(&peers_two), Some(&pool_binding))
            .unwrap_err()
            .to_string();
        assert!(
            mismatch_err.contains("the host prefix store requires every rank in one process"),
            "{mismatch_err}"
        );

        peer_handle.join().unwrap();
    }

    #[test]
    fn collect_engram_stats_deduplicates_shared_and_aggregates_partitioned_local_ranks() {
        use crate::engram::{Binding, Index, Plane, Planes, Shared, Table};
        use crate::execution::{ExecutionManifest, RankPeers};

        let empty_manifest = |device: i32, engram: Option<Binding>| ExecutionManifest {
            engram,
            grammar_delivery: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            abi_version: 1,
            completion_token_capacity: 64,
            context: device as usize + 1,
            device,
            max_active: 1,
            input_frame_bytes: 0,
            buffers: Vec::new(),
            graphs: Vec::new(),
            async_transfer_channels: 0,
            queued_upload_module: None,
            peer_copy_graphs: Vec::new(), video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            persistent_workers: Vec::new(),
        };

        let make_shared = |partition: Option<usize>, ranks: usize| {
            Shared::layout_fixture(
                Index {
                    tables: vec![Table {
                        layer: 1,
                        planes: Planes::two(
                            Plane::single(partition.unwrap_or(0), 0, 2560, 256),
                            Plane::single(partition.unwrap_or(0), 2560, 80, 8),
                        ),
                        partition,
                        heads: 8,
                        per_rank: false,
                        weights: "w".into(),
                        scales: Some("s".into()),
                        hashes: "h".into(),
                        event: "ready".into(),
                        request: Some("req".into()),
                        prefetch: Some(("prefetch".into(), 64)),
                    }],
                },
                ranks,
            )
        };

        // 1. No Engram binding -> empty Vec and zero flare_engram_ metrics rendered.
        let none_stats = collect_engram_stats(&empty_manifest(0, None), None);
        assert!(none_stats.is_empty());
        let mut metrics = super::super::metrics::Metrics::new(16, 16, 0, 64);
        metrics.engram = none_stats;
        assert!(!metrics.render().contains("flare_engram_"));

        // 2. Single rank -> 1 store.
        let single = make_shared(None, 1);
        let single_stats = collect_engram_stats(
            &empty_manifest(
                0,
                Some(Binding {
                    shared: single.clone(),
                    rank: 0,
                    events: vec![1],
                }),
            ),
            None,
        );
        assert_eq!(single_stats.len(), 1);
        assert!(Arc::ptr_eq(&single_stats[0], &single.stats()));

        // 3. Replicated/shared 4-rank in-process TP -> deduplicated to 1 (no double-counting).
        let shared4 = make_shared(None, 4);
        shared4.stats().record_for_test(12, 8192, 0, 0);
        let shared_manifests: Vec<_> = (0..4)
            .map(|r| {
                empty_manifest(
                    r as i32,
                    Some(Binding {
                        shared: shared4.clone(),
                        rank: r,
                        events: vec![r + 1],
                    }),
                )
            })
            .collect();
        let peers_shared = RankPeers::Threads(shared_manifests[1..].to_vec());
        let dedup_stats = collect_engram_stats(&shared_manifests[0], Some(&peers_shared));
        assert_eq!(dedup_stats.len(), 1);
        metrics.engram = dedup_stats;
        let rendered_shared = metrics.render();
        assert!(rendered_shared.contains("flare_engram_gathers_total 12\n"));
        assert!(rendered_shared.contains("flare_engram_row_cache_bytes 8192\n"));

        // 4. Rank-partitioned 4-rank in-process TP -> all 4 distinct rank stores collected & summed.
        let partitioned: Vec<_> = (0..4)
            .map(|r| {
                let s = make_shared(Some(r), 1);
                s.stats().record_for_test(
                    (r as u64 + 1) * 5,
                    4096,
                    (r as u64 + 1) * 100,
                    u64::from(r == 3),
                );
                s
            })
            .collect();
        let part_manifests: Vec<_> = partitioned
            .iter()
            .enumerate()
            .map(|(r, shared)| {
                empty_manifest(
                    r as i32,
                    Some(Binding {
                        shared: shared.clone(),
                        rank: 0,
                        events: vec![r + 1],
                    }),
                )
            })
            .collect();
        let peers_part = RankPeers::Threads(part_manifests[1..].to_vec());
        let part_stats = collect_engram_stats(&part_manifests[0], Some(&peers_part));
        assert_eq!(part_stats.len(), 4);
        for (got, expected) in part_stats.iter().zip(&partitioned) {
            assert!(Arc::ptr_eq(got, &expected.stats()));
        }
        metrics.engram = part_stats;
        let rendered_part = metrics.render();
        assert!(rendered_part.contains("flare_engram_gathers_total 50\n"));
        assert!(rendered_part.contains("flare_engram_row_cache_bytes 16384\n"));
        assert!(rendered_part.contains("flare_engram_prefetch_rows_loaded_total 1000\n"));
        assert!(rendered_part.contains("flare_engram_prefetch_errors_total 1\n"));

        // 5. Partial sharing (2 delivery groups across 4 ranks) -> deduplicated to 2 stores.
        let group_a = make_shared(Some(0), 2);
        let group_b = make_shared(Some(1), 2);
        let mixed_manifests = vec![
            empty_manifest(
                0,
                Some(Binding {
                    shared: group_a.clone(),
                    rank: 0,
                    events: vec![1],
                }),
            ),
            empty_manifest(
                1,
                Some(Binding {
                    shared: group_a.clone(),
                    rank: 1,
                    events: vec![2],
                }),
            ),
            empty_manifest(
                2,
                Some(Binding {
                    shared: group_b.clone(),
                    rank: 0,
                    events: vec![3],
                }),
            ),
            empty_manifest(
                3,
                Some(Binding {
                    shared: group_b.clone(),
                    rank: 1,
                    events: vec![4],
                }),
            ),
        ];
        let peers_mixed = RankPeers::Threads(mixed_manifests[1..].to_vec());
        let mixed_stats = collect_engram_stats(&mixed_manifests[0], Some(&peers_mixed));
        assert_eq!(mixed_stats.len(), 2);
        assert!(Arc::ptr_eq(&mixed_stats[0], &group_a.stats()));
        assert!(Arc::ptr_eq(&mixed_stats[1], &group_b.stats()));

        // 6. Multi-process peers -> only rank 0's local store is in-process.
        let (peer_stream, _client) = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = std::net::TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (crate::execution::RankStream::Tcp(server), client)
        };
        let peers_proc = RankPeers::Processes(vec![peer_stream]);
        let proc_stats = collect_engram_stats(&part_manifests[0], Some(&peers_proc));
        assert_eq!(proc_stats.len(), 1);
        assert!(Arc::ptr_eq(&proc_stats[0], &partitioned[0].stats()));
    }

    #[test]
    fn async_transfer_health_rejects_fatal_fault_or_non_running_channel() {
        use crate::async_transfer::{ChannelState, ErrorCode, validate_channel_health};

        assert!(validate_channel_health("experts", 0, ChannelState::Running, None).is_ok());

        let io_err = validate_channel_health(
            "experts",
            1,
            ChannelState::Running,
            Some(ErrorCode::IoFailure),
        )
        .expect_err("fatal IoFailure must fail step health check");
        assert!(io_err.to_string().contains("IoFailure"));

        let cuda_err = validate_channel_health(
            "experts",
            0,
            ChannelState::Draining,
            Some(ErrorCode::CudaFailure),
        )
        .expect_err("fatal CudaFailure must fail step health check");
        assert!(cuda_err.to_string().contains("CudaFailure"));

        let stopped_err =
            validate_channel_health("experts", 2, ChannelState::Stopped, None)
                .expect_err("unexpectedly stopped channel must fail step health check");
        assert!(stopped_err.to_string().contains("Stopped"));
    }

    #[test]
    fn async_grammar_lane_rows_counts_resume_and_prefill_as_one_target_row() {
        assert_eq!(async_grammar_lane_rows(GraphKind::Resume, 0), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::Prefill, 256), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::TerminalPrefill, 4096), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::ScoredPrefill, 64), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::Decode, 1), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::Speculative, 6), 6);
    }
}

#[cfg(test)]
#[path = "runtime/phase_tests.rs"]
mod phase_tests;

#[cfg(all(test, feature = "runtime-core"))]
mod prompt_tests;
