/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    DispatchRing, ExecutionManifest, Fence, FrameCompletion, Peer, Reply, Result, Shutdown,
    ThreadedCoordinator, ThreadedRankEngine, Upload, VecDeque, WatchdogState,
    finish_startup_handshake, invalid, mpsc, run_peer_thread, thread,
};
use crate::execution::{
    BufferDescriptor, BufferReadback, CompletionRecord, Dtype, ExecutionTiming, GraphKind,
    OutputReadback, ReadinessIntervals,
};
use crate::execution::kv_migration::{KvMigrationOutcome, KvMigrationStart};
use crate::offload::OffloadPriority;
use crate::{Error, ExecutionError};
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const TEST_TIMEOUT: Duration = Duration::from_secs(5);

struct TimedBarrier {
    parties: usize,
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}

impl TimedBarrier {
    fn new(parties: usize) -> Self {
        Self {
            parties,
            state: Mutex::new((0, 0)),
            cv: Condvar::new(),
        }
    }

    fn wait(&self, timeout: Duration) {
        let mut guard = self.state.lock().unwrap();
        let generation = guard.1;
        guard.0 += 1;
        if guard.0 == self.parties {
            guard.0 = 0;
            guard.1 += 1;
            self.cv.notify_all();
            return;
        }
        let deadline = Instant::now() + timeout;
        while guard.1 == generation {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .unwrap_or(Duration::ZERO);
            if remaining.is_zero() {
                drop(guard);
                panic!(
                    "timed out waiting for {parties}-rank collective barrier; peer commit must precede local submit",
                    parties = self.parties
                );
            }
            let (next, _) = self.cv.wait_timeout(guard, remaining).unwrap();
            guard = next;
        }
    }
}

fn test_manifest() -> ExecutionManifest {
    let mut manifest = super::super::tests::manifest();
    manifest.graphs[0].name = "decode_b4_t1".to_string();
    manifest.graphs[0].kind = GraphKind::Decode;
    let mut spec = manifest.graphs[0].clone();
    spec.name = "spec_b4_t2".to_string();
    spec.kind = GraphKind::Speculative;
    spec.token_capacity = 2;
    spec.draft_tokens = 1;
    let mut terminal = manifest.graphs[0].clone();
    terminal.name = "terminal_prefill".to_string();
    terminal.kind = GraphKind::TerminalPrefill;
    manifest.graphs.push(spec);
    manifest.graphs.push(terminal);
    manifest
}

fn active_record(token_id: i64, consumed_tokens: i64) -> CompletionRecord {
    CompletionRecord {
        generation: 1,
        submission_sequence: 1,
        consumed_tokens,
        generated_tokens: 1,
        token_id,
        status: 1,
        error_code: 0,
        reserved: 0,
        vector: None,
    }
}

fn make_completion(
    fence: Fence,
    graph_index: usize,
    gpu_ns: u64,
    token_id: i64,
    consumed_tokens: i64,
    readiness: Option<ReadinessIntervals>,
) -> FrameCompletion {
    let mut timing = ExecutionTiming::default();
    timing.gpu_ns[0] = Some(gpu_ns);
    timing.readiness = readiness;
    FrameCompletion {
        fence,
        graph_index,
        timing,
        records: [active_record(token_id, consumed_tokens)].into(),
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(), video_outputs: Vec::new(),
    }
}

fn readiness_with(pairs: &[[u64; 2]]) -> ReadinessIntervals {
    let mut r = ReadinessIntervals {
        len: pairs.len(),
        ..ReadinessIntervals::default()
    };
    for (dst, src) in r.intervals.iter_mut().zip(pairs.iter()) {
        *dst = *src;
    }
    r
}

struct EngineTrace {
    submitted: Mutex<Vec<Fence>>,
    migrated: Mutex<Vec<Vec<(crate::cache::PageId, crate::cache::PageId)>>>,
    poll_completions_sent: AtomicUsize,
    closed: AtomicBool,
    abandoned: Mutex<Option<String>>,
}

impl EngineTrace {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            submitted: Mutex::new(Vec::new()),
            migrated: Mutex::new(Vec::new()),
            poll_completions_sent: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            abandoned: Mutex::new(None),
        })
    }
}

type ValidateHook = Box<dyn FnMut(usize, usize, Fence, bool) -> Result<Option<Fence>> + Send>;
type SubmitHook = Box<dyn FnMut(usize, Fence, usize, bool) -> Result<Option<Fence>> + Send>;
type CompletionHook = Box<dyn FnMut(Fence, usize) -> Result<FrameCompletion> + Send>;
type CloseHook = Box<dyn FnMut() -> Shutdown + Send>;
type MigrateHook = Box<dyn FnMut(&[(crate::cache::PageId, crate::cache::PageId)]) -> Result<()> + Send>;

struct FakeRankEngine {
    manifest: ExecutionManifest,
    next_fence: u64,
    in_flight: VecDeque<(Fence, usize, bool)>,
    closed: bool,
    release_up_to: Arc<AtomicU64>,
    validate_calls: usize,
    on_validate: Option<ValidateHook>,
    on_submit: Option<SubmitHook>,
    on_complete: Option<CompletionHook>,
    on_close: Option<CloseHook>,
    on_migrate: Option<MigrateHook>,
    async_migrate_gate: Option<Arc<AtomicBool>>,
    pending_async_migrate: Option<Vec<(crate::cache::PageId, crate::cache::PageId)>>,
    /// Copy error and drained flag reported when a gated asynchronous migration finishes.
    async_migrate_failure: Option<(Error, bool)>,
    /// Poll error reported instead of an outcome when a gated asynchronous migration finishes,
    /// as when the migration worker disconnects.
    async_migrate_poll_error: Option<Error>,
    extra_poll_results: VecDeque<Result<FrameCompletion>>,
    trace: Arc<EngineTrace>,
}

impl FakeRankEngine {
    fn new(manifest: ExecutionManifest, release_up_to: Arc<AtomicU64>) -> (Self, Arc<EngineTrace>) {
        let trace = EngineTrace::new();
        let engine = Self {
            manifest,
            next_fence: 1,
            in_flight: VecDeque::new(),
            closed: false,
            release_up_to,
            validate_calls: 0,
            on_validate: None,
            on_submit: None,
            on_complete: None,
            on_close: None,
            on_migrate: None,
            async_migrate_gate: None,
            pending_async_migrate: None,
            async_migrate_failure: None,
            async_migrate_poll_error: None,
            extra_poll_results: VecDeque::new(),
            trace: Arc::clone(&trace),
        };
        (engine, trace)
    }

    fn default_can_submit(&self, grammar: bool) -> bool {
        if self.closed {
            return false;
        }
        if self.in_flight.len() >= 2 {
            return false;
        }
        if grammar && !self.in_flight.is_empty() {
            return false;
        }
        if self
            .in_flight
            .iter()
            .any(|&(_, graph, g)| g || !self.manifest.graphs[graph].can_pipeline())
        {
            return false;
        }
        true
    }
}

impl ThreadedRankEngine for FakeRankEngine {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn outstanding(&self) -> usize {
        self.in_flight.len()
    }

    fn can_submit(&self, grammar: bool) -> bool {
        self.default_can_submit(grammar)
    }

    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        let Some(descriptor) = self.manifest.graphs.get(graph) else {
            return false;
        };
        let (requires_empty_queue, blocks_following) =
            super::protocol::effective_step_barriers(
                descriptor,
                requires_empty_queue,
                blocks_following,
            );
        let pending_matches_predecessor = super::protocol::pending_matches_predecessor(
            descriptor.kind,
            self.in_flight
                .iter()
                .map(|&(_, g, is_barrier)| (is_barrier, self.manifest.graphs[g].kind)),
        );
        let must_be_empty = super::protocol::step_requires_empty_queue(
            descriptor.kind,
            requires_empty_queue,
            blocks_following,
            pending_matches_predecessor,
        );
        self.default_can_submit(must_be_empty)
    }

    fn next_fence(&self) -> Result<Fence> {
        if self.closed {
            return Err(Error::execution(
                ExecutionError::Closed,
                "fake rank engine is closed",
            ));
        }
        Ok(Fence(self.next_fence))
    }

    fn validate_submission(
        &mut self,
        graph: usize,
        _uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let fence = self.next_fence()?;
        self.validate_calls += 1;
        let call_index = self.validate_calls;
        if let Some(hook) = self.on_validate.as_mut() {
            return hook(call_index, graph, fence, grammar);
        }
        let barrier = grammar || !self.manifest.graphs[graph].can_pipeline();
        if !self.default_can_submit(barrier) {
            return Ok(None);
        }
        Ok(Some(fence))
    }

    fn validate_submission_step(
        &mut self,
        graph: usize,
        _uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let fence = self.next_fence()?;
        self.validate_calls += 1;
        let call_index = self.validate_calls;
        if let Some(hook) = self.on_validate.as_mut() {
            return hook(call_index, graph, fence, requires_empty_queue || blocks_following);
        }
        if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
            return Ok(None);
        }
        Ok(Some(fence))
    }

    fn submit(
        &mut self,
        graph: usize,
        _uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        self.submit_step(graph, _uploads, grammar, grammar)
    }

    fn submit_step(
        &mut self,
        graph: usize,
        _uploads: &[Upload<'_>],
        _requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let fence = self.next_fence()?;
        let blocks_following = blocks_following || !self.manifest.graphs[graph].can_pipeline();
        if let Some(hook) = self.on_submit.as_mut() {
            let outcome = hook(graph, fence, self.in_flight.len(), blocks_following)?;
            let Some(submitted) = outcome else {
                return Ok(None);
            };
            self.next_fence += 1;
            self.in_flight.push_back((submitted, graph, blocks_following));
            self.trace.submitted.lock().unwrap().push(submitted);
            return Ok(Some(submitted));
        }
        self.next_fence += 1;
        self.in_flight.push_back((fence, graph, blocks_following));
        self.trace.submitted.lock().unwrap().push(fence);
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if self.closed {
            return Err(Error::execution(
                ExecutionError::Closed,
                "fake rank engine is closed",
            ));
        }
        if let Some(result) = self.extra_poll_results.pop_front() {
            return result.map(Some);
        }
        let Some(&(fence, graph, _)) = self.in_flight.front() else {
            return Ok(None);
        };
        if fence.0 > self.release_up_to.load(Ordering::Acquire) {
            return Ok(None);
        }
        self.in_flight.pop_front();
        self.trace
            .poll_completions_sent
            .fetch_add(1, Ordering::AcqRel);
        if let Some(hook) = self.on_complete.as_mut() {
            return hook(fence, graph).map(Some);
        }
        Ok(Some(make_completion(fence, graph, 100, 42, 1, None)))
    }

    fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
        Ok(())
    }

    fn finish_startup(&mut self) -> Result<()> {
        Ok(())
    }

    fn migrate_kv_pages(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
    ) -> Result<()> {
        if let Some(hook) = self.on_migrate.as_mut() {
            hook(pairs)?;
        }
        self.trace.migrated.lock().unwrap().push(pairs.to_vec());
        Ok(())
    }

    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        _priority: OffloadPriority,
        _required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        if let Some(hook) = self.on_migrate.as_mut() {
            hook(pairs)?;
        }
        if self.async_migrate_gate.is_some() {
            self.pending_async_migrate = Some(pairs.to_vec());
            return Ok(KvMigrationStart::Pending);
        }
        self.trace.migrated.lock().unwrap().push(pairs.to_vec());
        Ok(KvMigrationStart::Completed)
    }

    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        if let Some(gate) = &self.async_migrate_gate
            && self.pending_async_migrate.is_some()
            && gate.load(Ordering::Acquire)
        {
            let pairs = self.pending_async_migrate.take().unwrap();
            if let Some(error) = self.async_migrate_poll_error.take() {
                return Err(error);
            }
            if let Some((error, drained)) = self.async_migrate_failure.take() {
                return Ok(Some(KvMigrationOutcome::err(error, drained)));
            }
            self.trace.migrated.lock().unwrap().push(pairs);
            return Ok(Some(KvMigrationOutcome::ok()));
        }
        Ok(None)
    }

    fn migration_in_flight(&self) -> bool {
        self.pending_async_migrate.is_some()
    }

    fn close(&mut self) -> Shutdown {
        self.closed = true;
        self.trace.closed.store(true, Ordering::Release);
        if let Some(hook) = self.on_close.as_mut() {
            return hook();
        }
        Shutdown {
            drained: true,
            error: None,
        }
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        self.closed = true;
        *self.trace.abandoned.lock().unwrap() = Some(error.to_string());
        Shutdown {
            drained: false,
            error: Some(error),
        }
    }
}

fn spawn_coordinator(
    local: FakeRankEngine,
    peer_engines: Vec<FakeRankEngine>,
    timeout: Duration,
) -> ThreadedCoordinator<FakeRankEngine> {
    let ring = Arc::new(DispatchRing::new(
        local.manifest.input_frame_bytes.max(64),
        16,
    ));
    let watchdog_state = Arc::new(WatchdogState::new());
    let mut peers = Vec::with_capacity(peer_engines.len());
    for (index, engine) in peer_engines.into_iter().enumerate() {
        let (sender, commands) = mpsc::channel();
        let (replies, receiver) = mpsc::channel();
        let peer_ring = Arc::clone(&ring);
        let peer_watchdog = Arc::clone(&watchdog_state);
        let thread = thread::spawn(move || {
            run_peer_thread(
                index,
                || Ok(engine),
                commands,
                replies,
                peer_ring,
                peer_watchdog,
                timeout,
            )
        });
        let init_reply = receiver
            .recv_timeout(TEST_TIMEOUT)
            .expect("peer failed to report Initialized");
        assert!(matches!(init_reply, Ok(Reply::Initialized)));
        peers.push(Peer {
            sender,
            receiver,
            thread: Some(thread),
        });
    }
    finish_startup_handshake(&peers, || Ok(())).expect("startup handshake failed");
    ThreadedCoordinator {
        local,
        peers,
        ring,
        watchdog_state,
        watchdog: None,
        started: true,
        next_epoch: 1,
        pending: VecDeque::with_capacity(2),
        migration: None,
        poison: None,
        shutdown: None,
        timeout,
    }
}

fn poll_until(
    coord: &mut ThreadedCoordinator<FakeRankEngine>,
    deadline: Duration,
) -> Result<FrameCompletion> {
    let started = Instant::now();
    loop {
        if let Some(completion) = coord.poll()? {
            return Ok(completion);
        }
        assert!(
            started.elapsed() < deadline,
            "timed out waiting for coordinator poll result"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn assert_err_contains<T: std::fmt::Debug>(result: Result<T>, needle: &str) {
    let err = result.expect_err("expected error");
    assert!(
        err.to_string().contains(needle),
        "expected error containing {needle:?}, got: {err}"
    );
}

#[test]
fn happy_path_pipelined_submit_poll_close_and_closed_poll_guard() {
    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let collective = Arc::new(TimedBarrier::new(3));

    let (mut local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (mut peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));

    // Synchronize all 3 ranks inside submit() to prove Commit is published before local submit.
    for engine in [&mut local, &mut peer1, &mut peer2] {
        let barrier = Arc::clone(&collective);
        engine.on_submit = Some(Box::new(move |_graph, fence, _pending, _grammar| {
            barrier.wait(TEST_TIMEOUT);
            Ok(Some(fence))
        }));
    }
    local.on_complete = Some(Box::new(|fence, graph| {
        Ok(make_completion(
            fence,
            graph,
            100,
            42,
            1,
            Some(readiness_with(&[[50, 20]])),
        ))
    }));
    peer1.on_complete = Some(Box::new(|fence, graph| {
        Ok(make_completion(
            fence,
            graph,
            120,
            42,
            1,
            Some(readiness_with(&[[40, 25]])),
        ))
    }));
    peer2.on_complete = Some(Box::new(|fence, graph| {
        Ok(make_completion(
            fence,
            graph,
            150,
            42,
            1,
            Some(readiness_with(&[[45, 15]])),
        ))
    }));

    let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);

    // Submit 2 pipelined decode frames before releasing either.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    assert_eq!(coord.outstanding(), 1);
    assert!(
        !coord.can_submit(true),
        "grammar step must wait for idle pipeline"
    );
    assert_eq!(coord.submit(0, &[], true).unwrap(), None);
    assert_eq!(
        coord.submit(2, &[], false).unwrap(),
        None,
        "non-pipelining TerminalPrefill must return backpressure None while decode is in flight"
    );
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
    assert_eq!(coord.outstanding(), 2);
    assert!(!coord.can_submit(false));
    assert_eq!(coord.submit(0, &[], false).unwrap(), None);

    // Release fence 1 and verify merged rank timings + readiness intervals.
    release.store(1, Ordering::Release);
    let c1 = poll_until(&mut coord, TEST_TIMEOUT).unwrap();
    assert_eq!(c1.fence, Fence(1));
    assert!(!c1.timing.queued);
    assert_eq!(c1.timing.gpu_ns[0], Some(100));
    assert_eq!(c1.timing.gpu_ns[1], Some(120));
    assert_eq!(c1.timing.gpu_ns[2], Some(150));
    let merged_readiness = c1.timing.readiness.unwrap();
    assert_eq!(merged_readiness.len, 1);
    assert_eq!(merged_readiness.intervals[0], [40, 15]);
    assert_eq!(coord.outstanding(), 1);

    // Release fence 2, let close() drain it cleanly.
    release.store(2, Ordering::Release);
    let shutdown = coord.close();
    assert!(shutdown.drained);
    assert!(shutdown.error.is_none());
    assert_eq!(coord.outstanding(), 0);
    assert!(local_trace.closed.load(Ordering::Acquire));
    assert!(local_trace.abandoned.lock().unwrap().is_none());
    assert!(peer1_trace.closed.load(Ordering::Acquire));
    assert!(peer2_trace.closed.load(Ordering::Acquire));

    // Regression: poll() after a clean close() must return "rank executor is closed"
    // without falsely poisoning the executor.
    assert!(coord.poison.is_none());
    let closed_poll = coord.poll();
    assert!(
        coord.poison.is_none(),
        "poll() on a cleanly closed coordinator must not set poison"
    );
    assert_err_contains(closed_poll, "rank executor is closed");
    assert_err_contains(coord.next_fence(), "rank executor is closed");
    assert_err_contains(coord.submit(0, &[], false), "rank executor is closed");
    assert!(!coord.can_submit(false));
    let second_close = coord.close();
    assert!(second_close.drained);
    assert!(second_close.error.is_none());
}

#[test]
fn agreement_rejection_after_pop_completed_front_single_frame_poisons_and_abandons_on_close() {
    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(1));
    let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (mut peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));

    // Rank 2 disagrees on consumed_tokens for fence 1.
    peer2.on_complete = Some(Box::new(|fence, graph| {
        Ok(make_completion(fence, graph, 100, 42, 99, None))
    }));

    let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));

    let err = poll_until(&mut coord, TEST_TIMEOUT).expect_err("expected agreement rejection");
    assert!(
        err.to_string().contains("rank 2:"),
        "expected rank 2 agreement error, got: {err}"
    );
    // pop_completed_front already popped the only frame before agree() rejected it.
    assert_eq!(coord.outstanding(), 0);
    assert!(!coord.can_submit(false));
    assert!(!coord.can_submit(true));
    assert_err_contains(coord.poll(), "rank 2:");
    assert_err_contains(coord.next_fence(), "rank 2:");
    assert_err_contains(coord.submit(0, &[], false), "rank 2:");

    // Even with pending empty, close() must see poison, drain peers, and abandon local.
    let shutdown = coord.close();
    assert!(!shutdown.drained);
    assert!(
        shutdown
            .error
            .as_ref()
            .is_some_and(|e| e.to_string().contains("rank 2:")),
        "expected agreement error in shutdown, got: {shutdown:?}"
    );
    assert!(!local_trace.closed.load(Ordering::Acquire));
    assert!(local_trace.abandoned.lock().unwrap().is_some());
    assert!(peer1_trace.closed.load(Ordering::Acquire));
    assert!(peer2_trace.closed.load(Ordering::Acquire));
    assert!(coord.peers.iter().all(|p| p.thread.is_none()));

    // Idempotent close returns the same abandoned Shutdown.
    let again = coord.close();
    assert!(!again.drained);
    assert_eq!(
        again.error.as_ref().map(ToString::to_string),
        shutdown.error.as_ref().map(ToString::to_string)
    );
}

#[test]
fn speculative_agreement_rejection_after_pop_completed_front_poisons_and_abandons() {
    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(1));
    let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));

    // Same generation/consumed/status so base agree() passes, but differing token_id so
    // agree_speculative() rejects on graph index 1 (GraphKind::Speculative).
    peer1.on_complete = Some(Box::new(|fence, graph| {
        Ok(make_completion(fence, graph, 100, 999, 1, None))
    }));

    let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
    assert_eq!(coord.submit(1, &[], false).unwrap(), Some(Fence(1)));

    let err = poll_until(&mut coord, TEST_TIMEOUT).expect_err("expected speculative rejection");
    assert!(
        err.to_string()
            .contains("speculative rank completion prefixes or committed state differ"),
        "unexpected error: {err}"
    );
    assert_eq!(coord.outstanding(), 0);
    assert_err_contains(
        coord.poll(),
        "speculative rank completion prefixes or committed state differ",
    );

    let shutdown = coord.close();
    assert!(!shutdown.drained);
    assert!(shutdown.error.as_ref().is_some_and(|e| {
        e.to_string()
            .contains("speculative rank completion prefixes or committed state differ")
    }));
    assert!(local_trace.abandoned.lock().unwrap().is_some());
    assert!(peer1_trace.closed.load(Ordering::Acquire));
}

#[test]
fn timing_merge_rejection_after_pop_completed_front_single_and_pipelined_frames() {
    let manifest = test_manifest();

    // Case A: single frame, readiness presence mismatch (Some vs None).
    {
        let release = Arc::new(AtomicU64::new(1));
        let (mut local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_complete = Some(Box::new(|fence, graph| {
            Ok(make_completion(
                fence,
                graph,
                100,
                42,
                1,
                Some(readiness_with(&[[20, 10]])),
            ))
        }));

        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_err_contains(
            poll_until(&mut coord, TEST_TIMEOUT),
            "rank readiness timestamp bindings differ",
        );
        assert_eq!(coord.outstanding(), 0);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(shutdown.error.as_ref().is_some_and(|e| {
            e.to_string()
                .contains("rank readiness timestamp bindings differ")
        }));
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.closed.load(Ordering::Acquire));
    }

    // Case B: two pipelined frames; frame 1 fails readiness interval count merge while
    // frame 2 remains in flight. Poison must block publishing frame 2, and close() must
    // still drain frame 2 on surviving peers before abandoning local.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (mut local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_complete = Some(Box::new(|fence, graph| {
            Ok(make_completion(
                fence,
                graph,
                100,
                42,
                1,
                Some(readiness_with(&[[30, 10], [40, 20]])),
            ))
        }));
        peer1.on_complete = Some(Box::new(|fence, graph| {
            let r = if fence == Fence(1) {
                Some(readiness_with(&[[30, 10]]))
            } else {
                Some(readiness_with(&[[30, 10], [40, 20]]))
            };
            Ok(make_completion(fence, graph, 100, 42, 1, r))
        }));

        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        assert_eq!(coord.outstanding(), 2);

        release.store(1, Ordering::Release);
        assert_err_contains(
            poll_until(&mut coord, TEST_TIMEOUT),
            "rank readiness interval counts differ",
        );
        // Frame 1 was popped before merge_rank failed; frame 2 remains pending.
        assert_eq!(coord.outstanding(), 1);

        // Even once frame 2 becomes ready, poll() must keep returning frame 1's poison error
        // and never publish frame 2 to the scheduler.
        release.store(2, Ordering::Release);
        assert_err_contains(coord.poll(), "rank readiness interval counts differ");
        assert_eq!(coord.outstanding(), 1);

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(shutdown.error.as_ref().is_some_and(|e| {
            e.to_string()
                .contains("rank readiness interval counts differ")
        }));
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.closed.load(Ordering::Acquire));
        assert_eq!(
            peer1_trace.poll_completions_sent.load(Ordering::Acquire),
            2,
            "peer must drain committed frame 2 during poisoned teardown before closing"
        );
    }
}

#[test]
fn close_draining_pending_frame_that_fails_agreement_abandons_and_joins_peers() {
    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(1));
    let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    peer1.on_complete = Some(Box::new(|fence, graph| {
        Ok(make_completion(fence, graph, 100, 42, 77, None))
    }));

    let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));

    // Caller skips poll() and calls close() directly while frame 1 is pending.
    let shutdown = coord.close();
    assert!(!shutdown.drained);
    assert!(
        shutdown
            .error
            .as_ref()
            .is_some_and(|e| e.to_string().contains("rank 1:")),
        "unexpected shutdown: {shutdown:?}"
    );
    assert!(local_trace.abandoned.lock().unwrap().is_some());
    assert!(peer1_trace.closed.load(Ordering::Acquire));
    assert_err_contains(coord.poll(), "rank 1:");
    assert_err_contains(coord.next_fence(), "rank 1:");
}

#[test]
fn poll_ranks_rejects_local_and_peer_protocol_errors_and_poisons() {
    let manifest = test_manifest();

    // Local completion with wrong fence -> record_local_completion rejects and poisons.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (mut local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_complete = Some(Box::new(|_fence, graph| {
            Ok(make_completion(Fence(99), graph, 100, 42, 1, None))
        }));
        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_err_contains(
            poll_until(&mut coord, TEST_TIMEOUT),
            "unexpected rank-zero completion fence",
        );
        assert_eq!(coord.outstanding(), 1);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.closed.load(Ordering::Acquire));
    }

    // Duplicate rank-zero completion while peer has not completed yet -> rejects and poisons.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (mut local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local
            .extra_poll_results
            .push_back(Ok(make_completion(Fence(1), 0, 100, 42, 1, None)));
        local
            .extra_poll_results
            .push_back(Ok(make_completion(Fence(1), 0, 100, 999, 1, None)));
        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert!(coord.poll().unwrap().is_none());
        assert_err_contains(coord.poll(), "duplicate rank-zero completion");
        assert_eq!(
            coord.pending[0].completions[0].as_ref().unwrap().records[0].token_id,
            42,
            "rejected duplicate rank-zero completion must not overwrite stored payload"
        );
        release.store(1, Ordering::Release);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.closed.load(Ordering::Acquire));
    }

    // Peer completion with wrong graph -> record_peer_completion rejects and poisons.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_complete = Some(Box::new(|fence, _graph| {
            Ok(make_completion(fence, 1, 100, 42, 1, None))
        }));
        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_err_contains(
            poll_until(&mut coord, TEST_TIMEOUT),
            "rank completion order or identity differs",
        );
        assert_eq!(coord.outstanding(), 1);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.closed.load(Ordering::Acquire));
    }
}

#[test]
fn poll_ranks_rejects_peer_error_unexpected_reply_disconnect_and_deadline_expiry() {
    let manifest = test_manifest();

    // Peer poll returns Err(custom) -> peer thread sends Err and abandons -> coordinator poisons.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_complete = Some(Box::new(|_fence, _graph| {
            Err(invalid("injected peer poll failure"))
        }));
        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_err_contains(
            poll_until(&mut coord, TEST_TIMEOUT),
            "injected peer poll failure",
        );
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("injected peer poll failure"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.abandoned.lock().unwrap().is_some());
    }

    // Unexpected reply from peer during poll_ranks -> poisons with "unexpected rank thread reply".
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let ring = Arc::new(DispatchRing::new(64, 16));
        let watchdog_state = Arc::new(WatchdogState::new());
        let (cmd_tx, _cmd_rx) = mpsc::channel();
        let (rep_tx, rep_rx) = mpsc::channel();
        rep_tx.send(Ok(Reply::Initialized)).unwrap();
        let thread = thread::spawn(move || {
            drop(rep_tx);
            Shutdown {
                drained: true,
                error: None,
            }
        });
        let mut coord = ThreadedCoordinator {
            local,
            peers: vec![Peer {
                sender: cmd_tx,
                receiver: rep_rx,
                thread: Some(thread),
            }],
            ring,
            watchdog_state,
            watchdog: None,
            started: true,
            next_epoch: 1,
            pending: VecDeque::new(),
            migration: None,
            poison: None,
            shutdown: None,
            timeout: TEST_TIMEOUT,
        };
        assert_err_contains(coord.poll(), "unexpected rank thread reply");
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
    }

    // Disconnected peer channel -> poisons with "rank thread disconnected".
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let ring = Arc::new(DispatchRing::new(64, 16));
        let watchdog_state = Arc::new(WatchdogState::new());
        let (cmd_tx, _cmd_rx) = mpsc::channel();
        let (rep_tx, rep_rx) = mpsc::channel();
        drop(rep_tx);
        let thread = thread::spawn(|| Shutdown {
            drained: true,
            error: None,
        });
        let mut coord = ThreadedCoordinator {
            local,
            peers: vec![Peer {
                sender: cmd_tx,
                receiver: rep_rx,
                thread: Some(thread),
            }],
            ring,
            watchdog_state,
            watchdog: None,
            started: true,
            next_epoch: 1,
            pending: VecDeque::new(),
            migration: None,
            poison: None,
            shutdown: None,
            timeout: TEST_TIMEOUT,
        };
        assert_err_contains(coord.poll(), "rank thread disconnected");
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
    }

    // Completion deadline expiry in poll_ranks without peer timeout race.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        coord.timeout = Duration::from_millis(20);
        if let Some(past) = Instant::now().checked_sub(Duration::from_millis(50)) {
            coord.pending[0].dispatched = past;
        } else {
            thread::sleep(Duration::from_millis(30));
        }
        let err = coord
            .poll()
            .expect_err("expected completion deadline error");
        let msg = err.to_string();
        assert!(msg.contains("tensor-parallel graph completion deadline expired:"));
        assert!(msg.contains("graph=decode_b4_t1"));
        assert!(msg.contains("fence=1"));
        assert!(msg.contains("ranks_pending=[0, 1]"));

        // Restore close timeout and release fence 1 so the still-healthy peer drains cleanly.
        coord.timeout = TEST_TIMEOUT;
        release.store(1, Ordering::Release);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.closed.load(Ordering::Acquire));
    }

    // Peer-side completion deadline expiry inside rank_loop surfaces through poll() and abandons both ranks.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        // 250ms gives generous headroom for Commit handoff while staying well under TEST_TIMEOUT.
        let mut coord = spawn_coordinator(local, vec![peer1], Duration::from_millis(250));
        coord.timeout = TEST_TIMEOUT;
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_err_contains(
            poll_until(&mut coord, TEST_TIMEOUT),
            "rank graph completion deadline expired",
        );
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.abandoned.lock().unwrap().is_some());
    }
}

#[test]
fn submit_rejects_local_validation_without_poison_and_poisons_on_peer_validation_or_exit() {
    let manifest = test_manifest();

    // Local pre-dispatch validation error and coordinate_step Cancel must NOT poison.
    {
        let release = Arc::new(AtomicU64::new(10));
        let (mut local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_validate = Some(Box::new(|call, _graph, fence, _grammar| match call {
            // 1st call: pre-dispatch validate_submission fails -> rejected without poison.
            1 => Err(invalid("bad upload argument")),
            // 2nd call passes pre-dispatch; 3rd call (inside coordinate_step) returns Ok(None) -> Cancel.
            2 => Ok(Some(fence)),
            3 => Ok(None),
            _ => Ok(Some(fence)),
        }));

        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        assert_err_contains(coord.submit(0, &[], false), "bad upload argument");
        assert!(
            coord.poison.is_none(),
            "local pre-dispatch validation failure must not poison coordinator"
        );
        assert_eq!(coord.submit(0, &[], false).unwrap(), None);
        assert!(
            coord.poison.is_none(),
            "cancelled step must not poison coordinator"
        );
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let c1 = poll_until(&mut coord, TEST_TIMEOUT).unwrap();
        assert_eq!(c1.fence, Fence(1));
        let shutdown = coord.close();
        assert!(shutdown.drained);
        assert!(local_trace.closed.load(Ordering::Acquire));
        assert!(peer1_trace.closed.load(Ordering::Acquire));
    }

    // Peer validation failure on pipelined step 2 while step 1 is in flight:
    // peer sends Err, marks peer_exited, drains step 1, abandons; coordinator poisons
    // with the peer's exact error, and surviving peer 2 drains step 1 and closes cleanly.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_validate = Some(Box::new(|call, _graph, fence, _grammar| {
            if call == 2 {
                Err(invalid("peer 1 step-2 validation failed"))
            } else {
                Ok(Some(fence))
            }
        }));

        let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));

        // Release fence 1 so peer 1 can drain it after failing step-2 validation.
        release.store(1, Ordering::Release);
        assert_err_contains(
            coord.submit(0, &[], false),
            "peer 1 step-2 validation failed",
        );
        assert_err_contains(coord.poll(), "peer 1 step-2 validation failed");
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("peer 1 step-2 validation failed"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.abandoned.lock().unwrap().is_some());
        assert_eq!(peer1_trace.poll_completions_sent.load(Ordering::Acquire), 1);
        assert!(peer2_trace.closed.load(Ordering::Acquire));
        assert_eq!(peer2_trace.poll_completions_sent.load(Ordering::Acquire), 1);
    }
}

#[test]
fn close_peers_preserves_drain_error_and_handles_peer_panic_and_drop_teardown() {
    let manifest = test_manifest();

    // Case A: peer executor.close() inside drain_rank returns drained=false with an explicit error.
    // drain_rank and close() must preserve that underlying error rather than replacing it with
    // the generic fallback string.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_close = Some(Box::new(|| Shutdown {
            drained: false,
            error: Some(invalid("cuda stream sync failed on rank 1")),
        }));

        let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cuda stream sync failed on rank 1")),
            "expected preserved drain error, got: {shutdown:?}"
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer1_trace.abandoned.lock().unwrap().is_some());
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }

    // Case B: peer executor.close() returns drained=false with error=None -> fallback message.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (local, _local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, _peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_close = Some(Box::new(|| Shutdown {
            drained: false,
            error: None,
        }));

        let mut coord = spawn_coordinator(local, vec![peer1], TEST_TIMEOUT);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("rank streams did not drain")),
            "expected fallback drain error, got: {shutdown:?}"
        );
    }

    // Case C: peer panics inside rank_loop -> catch_unwind surfaces panic error,
    // and dropping the coordinator without explicit close() still runs poisoned teardown.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_complete = Some(Box::new(|_fence, _graph| {
            panic!("simulated rank 1 thread panic");
        }));

        {
            let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
            assert_err_contains(
                poll_until(&mut coord, TEST_TIMEOUT),
                "rank execution thread panicked",
            );
            // Let Drop run close() automatically.
        }
        assert!(
            local_trace
                .abandoned
                .lock()
                .unwrap()
                .as_deref()
                .is_some_and(|msg| msg.contains("rank execution thread panicked"))
        );
        assert!(peer1_trace.abandoned.lock().unwrap().is_some());
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }
}

#[test]
fn close_peers_preserves_shutdown_error_after_drained_reply_and_submit_catches_idle_peer_exit() {
    let manifest = test_manifest();

    // Case A: peer sends Reply::Drained, then thread returns Shutdown { drained: false, error: Some(...) }.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let ring = Arc::new(DispatchRing::new(64, 16));
        let watchdog_state = Arc::new(WatchdogState::new());
        let (cmd_tx, _cmd_rx) = mpsc::channel();
        let (rep_tx, rep_rx) = mpsc::channel();
        let peer_ring = Arc::clone(&ring);
        let thread = thread::spawn(move || {
            let _ = peer_ring.wait_next(1);
            let _ = rep_tx.send(Ok(Reply::Drained));
            Shutdown {
                drained: false,
                error: Some(invalid("post-drain peer close failed")),
            }
        });
        let mut coord = ThreadedCoordinator {
            local,
            peers: vec![Peer {
                sender: cmd_tx,
                receiver: rep_rx,
                thread: Some(thread),
            }],
            ring,
            watchdog_state,
            watchdog: None,
            started: true,
            next_epoch: 1,
            pending: VecDeque::new(),
            migration: None,
            poison: None,
            shutdown: None,
            timeout: TEST_TIMEOUT,
        };
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("post-drain peer close failed")),
            "expected preserved close_peers shutdown error, got: {shutdown:?}"
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
    }

    // Case B: peer sends Reply::Drained, then thread returns Shutdown { drained: false, error: None } -> fallback.
    {
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let ring = Arc::new(DispatchRing::new(64, 16));
        let watchdog_state = Arc::new(WatchdogState::new());
        let (cmd_tx, _cmd_rx) = mpsc::channel();
        let (rep_tx, rep_rx) = mpsc::channel();
        let peer_ring = Arc::clone(&ring);
        let thread = thread::spawn(move || {
            let _ = peer_ring.wait_next(1);
            let _ = rep_tx.send(Ok(Reply::Drained));
            Shutdown {
                drained: false,
                error: None,
            }
        });
        let mut coord = ThreadedCoordinator {
            local,
            peers: vec![Peer {
                sender: cmd_tx,
                receiver: rep_rx,
                thread: Some(thread),
            }],
            ring,
            watchdog_state,
            watchdog: None,
            started: true,
            next_epoch: 1,
            pending: VecDeque::new(),
            migration: None,
            poison: None,
            shutdown: None,
            timeout: TEST_TIMEOUT,
        };
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("rank thread did not confirm drain")),
            "expected fallback close_peers drain error, got: {shutdown:?}"
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
    }

    // Case C: peer exits with error between frames -> submit() catches ring.peer_exited(),
    // surfaces peer error, poisons, and close() drains surviving peers cleanly.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let ring = Arc::new(DispatchRing::new(64, 16));
        let watchdog_state = Arc::new(WatchdogState::new());

        // Peer 1 exits asynchronously with an error after startup.
        let (p1_cmd_tx, _p1_cmd_rx) = mpsc::channel();
        let (p1_rep_tx, p1_rep_rx) = mpsc::channel();
        let p1_ring = Arc::clone(&ring);
        let p1_exited = Arc::new(AtomicBool::new(false));
        let p1_exited_flag = Arc::clone(&p1_exited);
        let p1_thread = thread::spawn(move || {
            let _ = p1_rep_tx.send(Err(invalid("idle peer 1 crashed")));
            p1_ring.mark_peer_exited();
            p1_exited_flag.store(true, Ordering::Release);
            Shutdown {
                drained: false,
                error: Some(invalid("idle peer 1 crashed")),
            }
        });

        // Peer 2 is a live rank_loop thread.
        let (p2_cmd_tx, p2_cmd_rx) = mpsc::channel();
        let (p2_rep_tx, p2_rep_rx) = mpsc::channel();
        let p2_ring = Arc::clone(&ring);
        let p2_wd = Arc::clone(&watchdog_state);
        let p2_thread = thread::spawn(move || {
            run_peer_thread(
                1,
                || Ok(peer2),
                p2_cmd_rx,
                p2_rep_tx,
                p2_ring,
                p2_wd,
                TEST_TIMEOUT,
            )
        });
        assert!(matches!(
            p2_rep_rx.recv_timeout(TEST_TIMEOUT).unwrap(),
            Ok(Reply::Initialized)
        ));
        p2_cmd_tx.send(super::Command::FinishStartup).unwrap();
        assert!(matches!(
            p2_rep_rx.recv_timeout(TEST_TIMEOUT).unwrap(),
            Ok(Reply::Started(Ok(())))
        ));

        let wait_start = Instant::now();
        while !p1_exited.load(Ordering::Acquire) {
            assert!(
                wait_start.elapsed() < TEST_TIMEOUT,
                "timed out waiting for idle peer 1 exit signal"
            );
            thread::sleep(Duration::from_millis(1));
        }

        let mut coord = ThreadedCoordinator {
            local,
            peers: vec![
                Peer {
                    sender: p1_cmd_tx,
                    receiver: p1_rep_rx,
                    thread: Some(p1_thread),
                },
                Peer {
                    sender: p2_cmd_tx,
                    receiver: p2_rep_rx,
                    thread: Some(p2_thread),
                },
            ],
            ring,
            watchdog_state,
            watchdog: None,
            started: true,
            next_epoch: 1,
            pending: VecDeque::new(),
            migration: None,
            poison: None,
            shutdown: None,
            timeout: TEST_TIMEOUT,
        };
        assert_err_contains(coord.submit(0, &[], false), "idle peer 1 crashed");
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("idle peer 1 crashed"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }
}

#[test]
fn threaded_coordinator_submit_step_chains_tail_chunks_behind_prefill_only() {
    let mut manifest = test_manifest();
    let mut prefill = manifest.graphs[0].clone();
    prefill.name = "prefill".to_string();
    prefill.kind = GraphKind::Prefill;
    manifest.graphs.push(prefill); // index 3 = Prefill, index 2 = TerminalPrefill, index 0 = Decode

    let release = Arc::new(AtomicU64::new(0));
    let collective = Arc::new(TimedBarrier::new(2));
    let make_engine = || {
        let mut engine = FakeRankEngine::new(manifest.clone(), Arc::clone(&release)).0;
        let barrier = Arc::clone(&collective);
        engine.on_submit = Some(Box::new(move |_graph, fence, _pending, _grammar| {
            barrier.wait(TEST_TIMEOUT);
            Ok(Some(fence))
        }));
        engine
    };

    let mut coord = spawn_coordinator(make_engine(), vec![make_engine()], TEST_TIMEOUT);

    // Non-feedback Prefill (graph 3) followed by chained TerminalPrefill (graph 2).
    assert_eq!(coord.submit_step(3, &[], false, false).unwrap(), Some(Fence(1)));
    assert_eq!(coord.outstanding(), 1);
    assert!(coord.can_submit(false));
    assert_eq!(
        coord.submit_step(2, &[], false, true).unwrap(),
        Some(Fence(2)),
        "TerminalPrefill must chain behind non-feedback Prefill when requires_empty_queue=false"
    );
    assert_eq!(coord.outstanding(), 2);
    assert!(!coord.can_submit(false));

    // Completing fence 1 leaves TerminalPrefill (fence 2, blocks_following=true) in flight:
    // nothing may submit until fence 2 finishes.
    release.store(1, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(1));
    assert!(!coord.can_submit(false));
    assert_eq!(coord.submit_step(3, &[], false, false).unwrap(), None);

    release.store(2, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(2));

    // Non-feedback Prefill (graph 3) followed by chained sampling Prefill tail (graph 3, blocks_following=true).
    assert_eq!(coord.submit_step(3, &[], false, false).unwrap(), Some(Fence(3)));
    assert_eq!(
        coord.submit_step(3, &[], false, true).unwrap(),
        Some(Fence(4)),
        "sampling Prefill tail must chain behind non-feedback Prefill"
    );
    release.store(3, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(3));
    assert!(!coord.can_submit(false));
    assert_eq!(coord.submit_step(3, &[], false, false).unwrap(), None);
    release.store(4, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(4));

    // Neither TerminalPrefill (graph 2) nor sampling Prefill (graph 3, blocks_following=true)
    // may chain behind Decode (graph 0), even when requires_empty_queue=false.
    assert_eq!(coord.submit_step(0, &[], false, false).unwrap(), Some(Fence(5)));
    assert_eq!(coord.submit_step(2, &[], false, true).unwrap(), None);
    assert_eq!(coord.submit_step(3, &[], false, true).unwrap(), None);
    release.store(5, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(5));
    assert!(coord.close().drained);
}

#[test]
fn copy_engine_gate_poisons_on_post_commit_local_submit_failure_and_undrained_close() {
    use crate::offload::{CopyEngineGate, OffloadPriority, PeerGraphLeases};
    use std::sync::atomic::AtomicBool;

    let manifest = test_manifest();
    let gate = Arc::new(CopyEngineGate::new());
    let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![true, true, true]);

    let release = Arc::new(AtomicU64::new(0));
    let peer_committed = Arc::new(TimedBarrier::new(2));
    let peer_hold = Arc::new(TimedBarrier::new(2));

    let mut local = FakeRankEngine::new(manifest.clone(), Arc::clone(&release)).0;
    let pc_local = Arc::clone(&peer_committed);
    local.on_submit = Some(Box::new(move |_graph, _fence, _pending, _grammar| {
        // Wait until peer rank 1 has observed ring.commit(epoch) and entered its submit hook,
        // proving the peer-copy graph is live on rank 1 before local_submit fails.
        pc_local.wait(TEST_TIMEOUT);
        Err(invalid("simulated post-commit local_submit failure"))
    }));

    let mut peer = FakeRankEngine::new(manifest.clone(), Arc::clone(&release)).0;
    let pc_peer = Arc::clone(&peer_committed);
    let ph_peer = Arc::clone(&peer_hold);
    peer.on_submit = Some(Box::new(move |_graph, fence, _pending, _grammar| {
        pc_peer.wait(TEST_TIMEOUT);
        // Stay active on peer rank 1 while rank 0 unwinds local_submit failure.
        ph_peer.wait(TEST_TIMEOUT);
        Ok(Some(fence))
    }));

    let mut coord = spawn_coordinator(local, vec![peer], TEST_TIMEOUT);

    // Spawn an offload worker that blocks at CopyEngineGate once rank 0 enters submit_step.
    let g_off = Arc::clone(&gate);
    let offload_entered = Arc::new(AtomicBool::new(false));
    let off_flag = Arc::clone(&offload_entered);
    let start_offload = Arc::new(TimedBarrier::new(2));
    let so_worker = Arc::clone(&start_offload);
    let offload_worker = std::thread::spawn(move || {
        so_worker.wait(TEST_TIMEOUT);
        match g_off.enter_offload_batch(OffloadPriority::Urgent) {
            Ok(_lease) => {
                off_flag.store(true, Ordering::Release);
                Ok(())
            }
            Err(err) => Err(err),
        }
    });

    // Acquire a baseline peer-copy lease on fence 1 first so offload blocks deterministically
    // before the post-commit failure on fence 2.
    let g_seed = leases.enter(0).unwrap();
    leases.track(Some(Fence(1)), g_seed);
    start_offload.wait(TEST_TIMEOUT);
    gate.wait_offload_waiting(1, TEST_TIMEOUT);
    // Release fence 1 only after fence 2 enters submit_step, or let fence 2 hold the lease.
    let err = leases
        .with_submit_lease(
            0,
            &mut coord,
            |coord| coord.submit_step(0, &[], false, false),
            |coord| coord.is_poisoned(),
        )
        .expect_err("post-commit local_submit failure must return Err");
    assert!(
        err.to_string().contains("post-commit local_submit failure"),
        "unexpected error: {err}"
    );
    assert!(
        gate.is_poisoned(),
        "CopyEngineGate must be terminally poisoned before PeerGraphGuard drops on post-commit error"
    );

    // Waiting offload thread must abort with poisoned error while peer rank 1 is STILL
    // inside its committed submit hook (before peer_hold releases!).
    let offload_err = offload_worker
        .join()
        .unwrap()
        .expect_err("waiting offload must fail with poisoned error while peer rank 1 is live");
    assert!(
        offload_err.to_string().contains("CopyEngineGate poisoned"),
        "unexpected offload error: {offload_err}"
    );
    assert!(
        !offload_entered.load(Ordering::Acquire),
        "offload batch entered Copy Engine while committed peer rank 1 was live"
    );

    // Let peer rank 1 finish its committed submit hook, then close() (which returns !drained)
    // and verify finish_shutdown keeps the gate poisoned.
    peer_hold.wait(TEST_TIMEOUT);
    release.store(1, Ordering::Release);
    let shutdown = coord.close();
    assert!(!shutdown.drained);
    leases.finish_shutdown(&shutdown);
    assert!(gate.is_poisoned());
    assert!(gate.enter_offload_batch(OffloadPriority::Background).is_err());
}

#[test]
fn undrained_coordinator_close_poisons_copy_engine_gate_instead_of_clearing() {
    use crate::offload::{CopyEngineGate, OffloadPriority, PeerGraphLeases};

    let manifest = test_manifest();
    let gate = Arc::new(CopyEngineGate::new());
    let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![true, true, true]);

    let release = Arc::new(AtomicU64::new(0));
    let mut local = FakeRankEngine::new(manifest.clone(), Arc::clone(&release)).0;
    local.on_close = Some(Box::new(|| Shutdown {
        drained: false,
        error: Some(invalid("simulated local close drain failure")),
    }));
    let peer = FakeRankEngine::new(manifest.clone(), Arc::clone(&release)).0;

    let mut coord = spawn_coordinator(local, vec![peer], TEST_TIMEOUT);
    let fence = leases
        .with_submit_lease(
            0,
            &mut coord,
            |coord| coord.submit_step(0, &[], false, false),
            |coord| coord.is_poisoned(),
        )
        .unwrap()
        .expect("step submitted");
    assert_eq!(fence, Fence(1));

    let g_off = Arc::clone(&gate);
    let worker = std::thread::spawn(move || g_off.enter_offload_batch(OffloadPriority::Urgent).err());
    gate.wait_offload_waiting(1, TEST_TIMEOUT);

    release.store(1, Ordering::Release);
    let shutdown = coord.close();
    assert!(!shutdown.drained, "close must report undrained shutdown");
    leases.finish_shutdown(&shutdown);

    let err = worker
        .join()
        .unwrap()
        .expect("waiting offload must fail with poisoned error on undrained close");
    assert!(
        err.to_string().contains("CopyEngineGate poisoned"),
        "unexpected offload error: {err}"
    );
    assert!(gate.is_poisoned());
}

#[test]
fn threaded_coordinator_migrate_kv_pages_runs_across_all_ranks_and_propagates_errors() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let (local, local_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (peer1, peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (peer2, peer2_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));

    let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
    let batch1 = vec![(PageId(0), PageId(16)), (PageId(1), PageId(17))];
    let batch2 = vec![(PageId(16), PageId(2))];
    coord.migrate_kv_pages(&batch1).unwrap();
    coord.migrate_kv_pages(&batch2).unwrap();
    for trace in [&local_trace, &peer1_trace, &peer2_trace] {
        assert_eq!(*trace.migrated.lock().unwrap(), vec![batch1.clone(), batch2.clone()]);
    }

    // KV migration runs concurrently while a graph frame is in flight without draining model.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    assert_eq!(coord.outstanding(), 1);
    coord.migrate_kv_pages(&batch1).unwrap();
    assert_eq!(coord.outstanding(), 1);
    release.store(1, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(1));
    assert!(coord.close().drained);

    // Peer migration failure poisons coordinator and surfaces the peer error cleanly.
    let (local_err, _) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    let (mut failing_peer, _) = FakeRankEngine::new(manifest, Arc::clone(&release));
    failing_peer.on_migrate = Some(Box::new(|_| Err(invalid("peer rank 1 VMM copy failed"))));
    let mut err_coord = spawn_coordinator(local_err, vec![failing_peer], TEST_TIMEOUT);
    let err_coord_res = err_coord.migrate_kv_pages(&batch1);
    assert_err_contains(err_coord_res, "peer rank 1 VMM copy failed");
    assert!(!err_coord.close().drained);
}

#[test]
fn threaded_coordinator_close_reports_drained_async_migration_error() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let copied = Arc::new(AtomicBool::new(false));
    let make_engine = || {
        let (mut engine, _) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        engine.async_migrate_gate = Some(Arc::clone(&copied));
        engine
    };
    let mut local = make_engine();
    local.async_migrate_failure = Some((invalid("rank 0 host copy failed"), true));
    let peer = make_engine();
    let mut coord = spawn_coordinator(local, vec![peer], TEST_TIMEOUT);
    let batch = vec![(PageId(0), PageId(16))];
    assert_eq!(
        coord
            .start_kv_migration(&batch, OffloadPriority::Background, Fence(0))
            .unwrap(),
        KvMigrationStart::Pending
    );
    copied.store(true, Ordering::Release);

    // Close polls the in-flight migration to completion: the drained failure does not poison,
    // so every rank still closes cleanly, but the copy error must reach the caller.
    let shutdown = coord.close();
    assert!(shutdown.drained, "a drained copy failure must not abandon ranks");
    let error = shutdown
        .error
        .expect("close must report the drained KV migration error");
    assert!(
        error.to_string().contains("rank 0 host copy failed"),
        "unexpected shutdown error: {error}"
    );
    assert!(!coord.is_poisoned());
}

#[test]
fn threaded_coordinator_undrained_peer_migration_failure_exits_peer_and_poisons() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let copied = Arc::new(AtomicBool::new(false));
    let make_engine = || {
        let (mut engine, trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        engine.async_migrate_gate = Some(Arc::clone(&copied));
        (engine, trace)
    };
    let (local, _) = make_engine();
    let (mut peer, peer_trace) = make_engine();
    peer.async_migrate_failure = Some((invalid("peer copy stream did not drain"), false));
    let mut coord = spawn_coordinator(local, vec![peer], TEST_TIMEOUT);

    // A frame stays in flight on every rank while the migration fails, so the failing peer
    // has marked itself exited but is still draining when rank zero observes the failure.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    let batch = vec![(PageId(0), PageId(16))];
    assert_eq!(
        coord
            .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
            .unwrap(),
        KvMigrationStart::Pending
    );
    copied.store(true, Ordering::Release);

    let started = Instant::now();
    let error = loop {
        match coord.poll_kv_migration() {
            Ok(None) => {}
            Ok(Some(outcome)) => {
                assert!(!outcome.drained);
                break outcome.result.unwrap_err();
            }
            Err(error) => break error,
        }
        assert!(started.elapsed() < TEST_TIMEOUT, "undrained migration was not reported");
        thread::yield_now();
    };
    assert!(
        error.to_string().contains("peer copy stream did not drain"),
        "the peer's copy error must survive its exit: {error}"
    );
    assert!(coord.is_poisoned(), "an undrained peer copy failure must poison rank zero");
    assert!(coord.next_fence().is_err());
    release.store(1, Ordering::Release);

    // The failing peer drains its submitted frame and exits instead of serving further steps.
    let started = Instant::now();
    while !coord.ring.peer_exited() {
        assert!(
            started.elapsed() < TEST_TIMEOUT,
            "peer kept serving after an undrained KV migration failure"
        );
        thread::yield_now();
    }
    assert!(!coord.close().drained);
    assert_eq!(peer_trace.poll_completions_sent.load(Ordering::Acquire), 1);
}

#[test]
fn threaded_coordinator_peer_migration_worker_disconnect_drains_peer_frames_and_poisons() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let copied = Arc::new(AtomicBool::new(false));
    let make_engine = || {
        let (mut engine, trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        engine.async_migrate_gate = Some(Arc::clone(&copied));
        (engine, trace)
    };
    let (local, _) = make_engine();
    let (mut peer, peer_trace) = make_engine();
    peer.async_migrate_poll_error = Some(invalid("peer migration worker disconnected"));
    let mut coord = spawn_coordinator(local, vec![peer], TEST_TIMEOUT);

    // The frame stays in flight until rank zero has observed the failure.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    let batch = vec![(PageId(0), PageId(16))];
    assert_eq!(
        coord
            .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
            .unwrap(),
        KvMigrationStart::Pending
    );
    copied.store(true, Ordering::Release);

    let started = Instant::now();
    loop {
        match coord.poll_kv_migration() {
            Ok(None) => {}
            Ok(Some(outcome)) => {
                assert!(!outcome.drained);
                assert!(outcome.result.is_err());
                break;
            }
            Err(_) => break,
        }
        assert!(started.elapsed() < TEST_TIMEOUT, "worker disconnect was not reported");
        thread::yield_now();
    }
    assert!(coord.is_poisoned(), "a peer migration worker disconnect must poison rank zero");

    // The peer drains its submitted frame before exiting rather than abandoning it.
    release.store(1, Ordering::Release);
    let started = Instant::now();
    while !coord.ring.peer_exited() {
        assert!(
            started.elapsed() < TEST_TIMEOUT,
            "peer kept serving after its migration worker disconnected"
        );
        thread::yield_now();
    }
    assert!(!coord.close().drained);
    assert_eq!(peer_trace.poll_completions_sent.load(Ordering::Acquire), 1);
}

#[test]
fn threaded_coordinator_migration_deadline_with_missing_peer_reply_poisons_and_drains_peers() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let local_copied = Arc::new(AtomicBool::new(true));
    let peer_copied = Arc::new(AtomicBool::new(false));
    let (mut local, _) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    local.async_migrate_gate = Some(local_copied);
    let (mut peer, peer_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
    peer.async_migrate_gate = Some(Arc::clone(&peer_copied));
    let mut coord = spawn_coordinator(local, vec![peer], Duration::from_millis(200));
    let batch = vec![(PageId(0), PageId(16))];
    assert_eq!(
        coord
            .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
            .unwrap(),
        KvMigrationStart::Pending
    );

    // The peer's copy never finishes, so its reply is missing while no peer has exited.
    let started = Instant::now();
    let error = loop {
        match coord.poll_kv_migration() {
            Ok(None) => {}
            Ok(Some(_)) => panic!("migration completed without the peer reply"),
            Err(error) => break error,
        }
        assert!(started.elapsed() < TEST_TIMEOUT, "migration deadline did not expire");
        thread::sleep(Duration::from_millis(1));
    };
    assert!(
        error.to_string().contains("rank KV migration response deadline expired"),
        "unexpected error: {error}"
    );
    assert!(!coord.ring.peer_exited());
    assert!(coord.is_poisoned());
    assert!(coord.next_fence().is_err());

    // Teardown drains the peer, which replies and closes once its copy finishes.
    peer_copied.store(true, Ordering::Release);
    assert!(!coord.close().drained);
    let started = Instant::now();
    while !peer_trace.closed.load(Ordering::Acquire) {
        assert!(started.elapsed() < TEST_TIMEOUT, "peer did not close after its copy");
        thread::yield_now();
    }
    assert!(peer_trace.abandoned.lock().unwrap().is_none());
}

#[test]
fn threaded_coordinator_migrate_kv_pages_dispatches_peers_before_local_copy() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let migration_barrier = Arc::new(TimedBarrier::new(3));
    let make_engine = || {
        let (mut engine, trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let barrier = Arc::clone(&migration_barrier);
        engine.on_migrate = Some(Box::new(move |_| {
            barrier.wait(TEST_TIMEOUT);
            Ok(())
        }));
        (engine, trace)
    };
    let (local, local_trace) = make_engine();
    let (peer1, peer1_trace) = make_engine();
    let (peer2, peer2_trace) = make_engine();

    let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
    let batch = vec![(PageId(0), PageId(16)), (PageId(1), PageId(17))];
    // Passes only if publish_migration dispatches both peers before rank 0 runs local.migrate_kv_pages.
    coord.migrate_kv_pages(&batch).unwrap();
    for trace in [&local_trace, &peer1_trace, &peer2_trace] {
        assert_eq!(*trace.migrated.lock().unwrap(), vec![batch.clone()]);
    }
    assert!(coord.close().drained);
}

fn readback_manifest() -> ExecutionManifest {
    let mut manifest = test_manifest();
    manifest.buffers.push(BufferDescriptor {
        name: "image".into(),
        address: 0x10_0000,
        nbytes: 4 * 2 * 2 * 3,
        dtype: Dtype::Uint8,
        shape: vec![4, 2, 2, 3],
        strides: vec![2 * 2 * 3, 2 * 3, 3, 1],
    });
    manifest.buffers.push(BufferDescriptor {
        name: "sidecar".into(),
        address: 0x20_0000,
        nbytes: 4 * 2 * 4,
        dtype: Dtype::Float32,
        shape: vec![4, 2],
        strides: vec![2, 1],
    });
    let mut decode = manifest.graphs[0].clone();
    decode.name = "diffusion_decode".into();
    decode.kind = GraphKind::DiffusionDecode;
    decode.handle += 0x100;
    decode.output_bindings = vec![
        OutputReadback {
            buffer_name: "image".into(),
            rank_zero_only: false,
        },
        OutputReadback {
            buffer_name: "sidecar".into(),
            rank_zero_only: true,
        },
    ];
    manifest.graphs.push(decode);
    manifest
}

#[test]
fn threaded_coordinator_publishes_rank_zero_outputs_after_peer_output_agreement() {
    let manifest = readback_manifest();
    let readback_graph = manifest.graphs.len() - 1;
    let image = (0..48u8).map(|value| value.wrapping_mul(5)).collect::<Vec<_>>();
    let sidecar = [0.25f32; 8]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let readback = |name: &str, dtype: Dtype, shape: &[usize], bytes: &[u8]| BufferReadback {
        buffer_name: name.into(),
        dtype,
        shape: shape.to_vec(),
        bytes: bytes.to_vec(),
    };
    let rank_zero_outputs = || {
        vec![
            readback("image", Dtype::Uint8, &[4, 2, 2, 3], &image),
            readback("sidecar", Dtype::Float32, &[4, 2], &sidecar),
        ]
    };
    let peer_outputs = || vec![readback("image", Dtype::Uint8, &[4, 2, 2, 3], &image)];
    let with_outputs = |outputs: Vec<BufferReadback>| {
        move |fence: Fence, graph: usize| -> Result<FrameCompletion> {
            Ok(FrameCompletion {
                outputs: outputs.clone(),
                ..make_completion(fence, graph, 100, 42, 1, None)
            })
        }
    };

    // Every rank returns its copy of the all-rank image, and rank zero also returns the
    // binding that peers skip. The published completion keeps rank zero's copies.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (mut local, _local_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, _peer1_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, _peer2_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_complete = Some(Box::new(with_outputs(rank_zero_outputs())));
        peer1.on_complete = Some(Box::new(with_outputs(peer_outputs())));
        peer2.on_complete = Some(Box::new(with_outputs(peer_outputs())));

        let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
        assert_eq!(
            coord.submit(readback_graph, &[], false).unwrap(),
            Some(Fence(1))
        );
        let completion = poll_until(&mut coord, TEST_TIMEOUT).unwrap();
        assert_eq!(completion.fence, Fence(1));
        assert_eq!(completion.graph_index, readback_graph);
        assert_eq!(completion.outputs, rank_zero_outputs());
        assert!(completion.timing.gpu_ns[..3].iter().all(Option::is_some));
        let shutdown = coord.close();
        assert!(shutdown.drained && shutdown.error.is_none(), "{shutdown:?}");
    }

    // A peer whose copy differs fails the frame before publication and poisons every rank.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (mut local, local_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, _peer1_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, _peer2_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_complete = Some(Box::new(with_outputs(rank_zero_outputs())));
        peer1.on_complete = Some(Box::new(with_outputs(peer_outputs())));
        let mut divergent = image.clone();
        divergent[17] ^= 0x80;
        peer2.on_complete = Some(Box::new(with_outputs(vec![readback(
            "image",
            Dtype::Uint8,
            &[4, 2, 2, 3],
            &divergent,
        )])));

        let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
        assert_eq!(
            coord.submit(readback_graph, &[], false).unwrap(),
            Some(Fence(1))
        );
        let err = poll_until(&mut coord, TEST_TIMEOUT)
            .expect_err("expected output readback agreement rejection");
        assert!(
            err.to_string().contains(
                "rank 2: output readback \"image\" differs between rank zero and the peer"
            ),
            "{err}"
        );
        // pop_completed_front removed the frame before agreement rejected it.
        assert_eq!(coord.outstanding(), 0);
        assert!(!coord.can_submit(false));
        assert_err_contains(coord.poll(), "differs between rank zero and the peer");
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(!local_trace.closed.load(Ordering::Acquire));
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(coord.peers.iter().all(|peer| peer.thread.is_none()));
    }

    // A peer that returns no copy of an all-rank binding fails the same way.
    {
        let release = Arc::new(AtomicU64::new(1));
        let (mut local, _local_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, _peer1_trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, _peer2_trace) =
            FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        local.on_complete = Some(Box::new(with_outputs(rank_zero_outputs())));
        peer2.on_complete = Some(Box::new(with_outputs(peer_outputs())));

        let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
        assert_eq!(
            coord.submit(readback_graph, &[], false).unwrap(),
            Some(Fence(1))
        );
        let err = poll_until(&mut coord, TEST_TIMEOUT)
            .expect_err("expected missing peer output rejection");
        assert!(
            err.to_string().contains(
                "rank 1: peer output readback count differs from the graph bindings"
            ),
            "{err}"
        );
        assert!(!coord.close().drained);
    }
}

#[test]
fn disjoint_init_chains_behind_decode_and_commits_peers_before_rank_zero_launch() {
    let mut manifest = test_manifest();
    let mut init_graph = manifest.graphs[0].clone();
    init_graph.name = "init".into();
    init_graph.kind = crate::execution::GraphKind::Init;
    let init_idx = manifest.graphs.len();
    manifest.graphs.push(init_graph);

    let release = Arc::new(AtomicU64::new(0));
    let commit_barrier = Arc::new(TimedBarrier::new(3));
    let make_engine = || {
        let (mut engine, trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        let barrier = Arc::clone(&commit_barrier);
        engine.on_submit = Some(Box::new(move |graph, fence, in_flight, blocks| {
            if graph == init_idx {
                assert_eq!(in_flight, 1, "Init must chain behind in-flight Decode");
                assert!(blocks, "Init must retain trailing blocks_following barrier");
                barrier.wait(TEST_TIMEOUT);
            }
            Ok(Some(fence))
        }));
        (engine, trace)
    };
    let (local, local_trace) = make_engine();
    let (peer1, peer1_trace) = make_engine();
    let (peer2, peer2_trace) = make_engine();

    let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
    // Frame 1: non-blocking Decode.
    assert_eq!(
        coord.submit_step(0, &[], false, false).unwrap(),
        Some(Fence(1))
    );
    // Frame 2: disjoint-slot Init chains directly behind Decode; passes only if both peers
    // receive Commit and enter on_submit before rank 0 launches local Init.
    assert!(coord.can_submit_step(init_idx, false, true));
    assert_eq!(
        coord.submit_step(init_idx, &[], false, true).unwrap(),
        Some(Fence(2))
    );
    assert!(!coord.can_submit_step(0, false, false));

    release.store(2, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(1));
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(2));
    for trace in [&local_trace, &peer1_trace, &peer2_trace] {
        assert_eq!(*trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
    }
    assert!(coord.close().drained);
}

#[test]
fn threaded_coordinator_async_kv_migration_overlaps_pipelined_frames_across_ranks() {
    use crate::cache::PageId;

    let manifest = test_manifest();
    let release = Arc::new(AtomicU64::new(0));
    let mig_done = Arc::new(AtomicBool::new(false));
    let start_barrier = Arc::new(TimedBarrier::new(3));
    let make_engine = || {
        let (mut engine, trace) = FakeRankEngine::new(manifest.clone(), Arc::clone(&release));
        engine.async_migrate_gate = Some(Arc::clone(&mig_done));
        let barrier = Arc::clone(&start_barrier);
        engine.on_migrate = Some(Box::new(move |_| {
            barrier.wait(TEST_TIMEOUT);
            Ok(())
        }));
        (engine, trace)
    };
    let (local, local_trace) = make_engine();
    let (peer1, peer1_trace) = make_engine();
    let (peer2, peer2_trace) = make_engine();

    let mut coord = spawn_coordinator(local, vec![peer1, peer2], TEST_TIMEOUT);
    let batch = vec![(PageId(0), PageId(16)), (PageId(1), PageId(17))];

    // 1. Start an active decode frame BEFORE starting async KV migration.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    assert_eq!(coord.outstanding(), 1);

    // 2. Start non-blocking async KV migration across all 3 ranks (barrier proves peer dispatch
    //    precedes rank 0 start) while Fence(1) remains in flight.
    assert_eq!(
        coord
            .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
            .unwrap(),
        KvMigrationStart::Pending
    );
    assert!(coord.migration_in_flight());
    assert!(coord.poll_kv_migration().unwrap().is_none());

    // Overlapping second migration must reject cleanly without poisoning.
    assert_err_contains(
        coord.start_kv_migration(&batch, OffloadPriority::Background, Fence(0)),
        "already in flight",
    );

    // 3. Submit a second pipelined frame and complete BOTH frames while migration is still pending.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
    assert_eq!(coord.outstanding(), 2);
    release.store(2, Ordering::Release);
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(1));
    assert_eq!(poll_until(&mut coord, TEST_TIMEOUT).unwrap().fence, Fence(2));
    assert_eq!(coord.outstanding(), 0);
    assert!(coord.migration_in_flight());

    // 4. Signal copy completion across all 3 ranks and verify poll_kv_migration completes cleanly.
    mig_done.store(true, Ordering::Release);
    let started = Instant::now();
    loop {
        if let Some(outcome) = coord.poll_kv_migration().unwrap() {
            assert!(outcome.result.is_ok());
            assert!(outcome.drained);
            break;
        }
        assert!(started.elapsed() < TEST_TIMEOUT, "async KV migration did not finish");
        thread::yield_now();
    }
    assert!(!coord.migration_in_flight());
    for trace in [&local_trace, &peer1_trace, &peer2_trace] {
        assert_eq!(*trace.migrated.lock().unwrap(), vec![batch.clone()]);
    }
    assert!(coord.close().drained);
}
