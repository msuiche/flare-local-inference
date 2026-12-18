/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    ExecutionManifest, Fence, FrameCompletion, Result, VecDeque, invalid, mpsc, protocol::*,
};
use crate::execution::{
    BufferDescriptor, BufferReadback, CompletionRecord, Dtype, ExecutionTiming, GraphKind,
    OutputReadback, VideoOutputBinding, EncodedVideoOutput,
};
use std::collections::{BTreeSet, HashSet};

fn manifest() -> ExecutionManifest {
    let mut manifest = super::super::tests::manifest();
    manifest.graphs[0].kind = GraphKind::Decode;
    let mut prefill = manifest.graphs[0].clone();
    prefill.name = "prefill".into();
    prefill.kind = GraphKind::Prefill;
    let mut terminal = manifest.graphs[0].clone();
    terminal.name = "terminal_prefill".into();
    terminal.kind = GraphKind::TerminalPrefill;
    let mut denoise = manifest.graphs[0].clone();
    denoise.name = "diffusion_denoise".into();
    denoise.kind = GraphKind::DiffusionDenoise;
    let mut denoise_readback = manifest.graphs[0].clone();
    denoise_readback.name = "diffusion_denoise_readback".into();
    denoise_readback.kind = GraphKind::DiffusionDenoise;
    denoise_readback.output_bindings = vec![OutputReadback {
        buffer_name: "output_preview".into(),
        rank_zero_only: true,
    }];
    manifest.buffers.push(BufferDescriptor {
        name: "output_preview".into(),
        address: 0x40_0000,
        nbytes: denoise_readback.batch_capacity * 16,
        dtype: Dtype::Uint8,
        shape: vec![denoise_readback.batch_capacity, 16],
        strides: vec![16, 1],
    });
    let mut init = manifest.graphs[0].clone();
    init.name = "init".into();
    init.kind = GraphKind::Init;
    manifest.graphs.push(prefill);
    manifest.graphs.push(terminal);
    manifest.graphs.push(denoise);
    manifest.graphs.push(denoise_readback);
    manifest.graphs.push(init);
    manifest
}

fn completion(fence: u64, graph: usize) -> FrameCompletion {
    FrameCompletion {
        fence: Fence(fence),
        graph_index: graph,
        timing: ExecutionTiming::default(),
        records: [CompletionRecord::default(); 0].into(),
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(), video_outputs: Vec::new(),
    }
}

struct Pending {
    fence: Fence,
    graph: usize,
    blocks_following: bool,
    committed: bool,
    ready: Vec<bool>,
    completions: Vec<Option<FrameCompletion>>,
}

impl PendingFrame for Pending {
    fn fence(&self) -> Fence {
        self.fence
    }
    fn graph(&self) -> usize {
        self.graph
    }
    fn blocks_following(&self) -> bool {
        self.blocks_following
    }
    fn committed(&self) -> bool {
        self.committed
    }
    fn ready(&self) -> &[bool] {
        &self.ready
    }
    fn ready_mut(&mut self) -> &mut [bool] {
        &mut self.ready
    }
    fn completions(&self) -> &[Option<FrameCompletion>] {
        &self.completions
    }
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>] {
        &mut self.completions
    }
}

fn frame(fence: u64, graph: usize, blocks_following: bool) -> Pending {
    Pending {
        fence: Fence(fence),
        graph,
        blocks_following,
        committed: false,
        ready: vec![false; 2],
        completions: vec![None, None, None],
    }
}

struct State {
    submitted: usize,
    completed: usize,
    pending: VecDeque<Pending>,
}

impl State {
    fn fork(&self) -> Self {
        Self {
            submitted: self.submitted,
            completed: self.completed,
            pending: self
                .pending
                .iter()
                .map(|pending| Pending {
                    fence: pending.fence,
                    graph: pending.graph,
                    blocks_following: pending.blocks_following,
                    committed: pending.committed,
                    ready: pending.ready.clone(),
                    completions: pending
                        .completions
                        .iter()
                        .map(|value| {
                            value
                                .as_ref()
                                .map(|value| completion(value.fence.0, value.graph_index))
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    fn projection(&self) -> [usize; 15] {
        let mut result = [0; 15];
        result[..3].copy_from_slice(&[self.submitted, self.completed, self.pending.len()]);
        for (index, pending) in self.pending.iter().enumerate() {
            let start = 3 + index * 6;
            let ready = pending
                .ready
                .iter()
                .enumerate()
                .fold(0, |mask, (rank, value)| {
                    mask | (usize::from(*value) << rank)
                });
            let done = pending
                .completions
                .iter()
                .enumerate()
                .fold(0, |mask, (rank, value)| {
                    mask | (usize::from(value.is_some()) << rank)
                });
            result[start..start + 6].copy_from_slice(&[
                pending.fence.0 as usize,
                pending.graph,
                usize::from(pending.blocks_following),
                ready,
                usize::from(pending.committed),
                done,
            ]);
        }
        result
    }
}

#[test]
fn rank_coordinator_matches_model_edges() {
    let manifest = manifest();
    let mut work = vec![State {
        submitted: 0,
        completed: 0,
        pending: VecDeque::new(),
    }];
    let mut states = HashSet::new();
    let mut edges = BTreeSet::new();
    while let Some(state) = work.pop() {
        let before = state.projection();
        if !states.insert(before) {
            continue;
        }
        let mut edge = |after: State, action| {
            edges.insert((before, action, after.projection()));
            work.push(after);
        };
        if state.pending.len() == 1
            && state.pending[0].committed
            && !state.pending[0].blocks_following
        {
            match state.pending[0].graph {
                0 => {
                    assert!(
                        !can_submit_pending_step(&state.pending, 1, false, true, &manifest),
                        "Decode must not chain a blocking Prefill or TerminalPrefill step"
                    );
                    assert!(
                        !can_submit_pending_step(&state.pending, 2, false, true, &manifest),
                        "Decode must not chain a blocking Prefill or TerminalPrefill step"
                    );
                    assert!(
                        !can_submit_pending_step(&state.pending, 3, false, true, &manifest),
                        "Decode must not chain a blocking DiffusionDenoise step"
                    );
                    assert!(
                        !can_submit_pending_step(&state.pending, 4, false, false, &manifest),
                        "Decode must not chain an output_bindings graph"
                    );
                }
                1 => {
                    assert!(
                        !can_submit_pending_step(&state.pending, 3, false, true, &manifest),
                        "Prefill must not chain a blocking DiffusionDenoise step"
                    );
                    assert!(
                        !can_submit_pending_step(&state.pending, 4, false, false, &manifest),
                        "Prefill must not chain an output_bindings graph"
                    );
                }
                3 => {
                    assert!(
                        !can_submit_pending_step(&state.pending, 1, false, true, &manifest),
                        "DiffusionDenoise must not chain a blocking Prefill step"
                    );
                    assert!(
                        !can_submit_pending_step(&state.pending, 2, false, true, &manifest),
                        "DiffusionDenoise must not chain a TerminalPrefill step"
                    );
                    assert!(
                        !can_submit_pending_step(&state.pending, 4, false, false, &manifest),
                        "DiffusionDenoise must not chain an output_bindings graph"
                    );
                }
                _ => {}
            }
        }
        for graph in 0..6 {
            for (requires_empty_queue, blocks_following) in
                [(false, false), (false, true), (true, true)]
            {
                if state.submitted < 2
                    && can_submit_pending_step(
                        &state.pending,
                        graph,
                        requires_empty_queue,
                        blocks_following,
                        &manifest,
                    )
                {
                    let barrier = blocks_following || !manifest.graphs[graph].can_pipeline();
                    let mut after = state.fork();
                    after.submitted += 1;
                    after
                        .pending
                        .push_back(frame(after.submitted as u64, graph, barrier));
                    edge(after, [1, graph, usize::from(barrier)]);
                }
            }
        }
        for (index, pending) in state.pending.iter().enumerate() {
            let fence = pending.fence;
            for peer in 0..2 {
                let mut after = state.fork();
                match record_ready(&mut after.pending, peer, fence, pending.graph) {
                    Ok(()) => edge(after, [2, fence.0 as usize, peer]),
                    Err(_) => {
                        assert_eq!(after.projection(), before);
                        edge(after, [6, 0, 0]);
                    }
                }
            }
            if !pending.committed {
                let all_ready = pending.ready.iter().all(|ready| *ready);
                assert_eq!(
                    ready_to_commit(pending),
                    all_ready,
                    "commit must wait for every peer readiness"
                );
                if ready_to_commit(pending) {
                    let mut after = state.fork();
                    // The marker follows successful peer dispatch and local submission in poll_ranks.
                    after.pending[index].committed = true;
                    edge(after, [3, fence.0 as usize, 0]);
                }
            }
            if pending.committed {
                for rank in 0..3 {
                    let mut after = state.fork();
                    let value = completion(fence.0, pending.graph);
                    let result = if rank == 0 {
                        record_local_completion(&mut after.pending, value)
                    } else {
                        record_peer_completion(&mut after.pending, rank - 1, value)
                    };
                    match result {
                        Ok(()) => edge(after, [4, fence.0 as usize, rank]),
                        Err(_) => {
                            assert_eq!(after.projection(), before);
                            edge(after, [6, 0, 0]);
                        }
                    }
                }
            }
            let mut rejected = state.fork();
            assert!(
                record_ready(&mut rejected.pending, 0, fence, (pending.graph + 1) % 5).is_err()
            );
            assert_eq!(rejected.projection(), before);
            edge(rejected, [6, 0, 0]);
        }
        let mut rejected = state.fork();
        assert!(record_ready(&mut rejected.pending, 0, Fence(3), 0).is_err());
        assert_eq!(rejected.projection(), before);
        edge(rejected, [6, 0, 0]);
        let mut after = state.fork();
        let complete = state
            .pending
            .front()
            .is_some_and(|pending| pending.completions.iter().all(Option::is_some));
        let popped = pop_completed_front(&mut after.pending);
        assert_eq!(
            popped.is_some(),
            complete,
            "publish must wait for every rank completion at the queue front"
        );
        if popped.is_some() {
            after.completed += 1;
            edge(after, [5, 0, 0]);
        } else {
            assert_eq!(after.projection(), before);
            edge(after, [6, 0, 0]);
        }
    }
    assert!(states.iter().any(|state| state[0] == 2 && state[1] == 2));
    assert!(
        states
            .iter()
            .any(|state| state[2] == 2 && state[4] == 1 && state[5] == 0 && state[10] == 1 && state[11] == 1),
        "model exploration must cover chained sampling Prefill tail"
    );
    assert!(
        states
            .iter()
            .any(|state| state[2] == 2 && state[4] == 1 && state[5] == 0 && state[10] == 2 && state[11] == 1),
        "model exploration must cover chained TerminalPrefill tail"
    );
    assert!(
        states
            .iter()
            .any(|state| state[2] == 2 && state[4] == 3 && state[5] == 0 && state[10] == 3 && state[11] == 1),
        "model exploration must cover chained trailing-barrier DiffusionDenoise tail"
    );
    assert!(
        states
            .iter()
            .any(|state| state[2] == 1 && state[4] == 4 && state[5] == 1),
        "model exploration must cover exclusive output_bindings DiffusionDenoise frame"
    );
    println!("RANK_COUNTS states={} edges={}", states.len(), edges.len());
    for (before, action, after) in edges {
        println!("RANK_EDGE [{before:?}, {action:?}, {after:?}]");
    }
}

fn error(result: Result<()>, expected: &str) {
    // The expectation is also the panic message when a guard accepts.
    assert_eq!(result.expect_err(expected).to_string(), expected);
}

#[test]
fn rank_coordinator_matches_model_completion_identity() {
    let mut pending = VecDeque::from([frame(1, 0, false), frame(2, 1, false)]);
    for value in &mut pending {
        value.committed = true;
    }
    error(
        record_ready(&mut pending, 0, Fence(3), 0),
        "unexpected rank readiness fence",
    );
    error(
        record_ready(&mut pending, 0, Fence(1), 1),
        "rank readiness identity or state differs",
    );
    error(
        record_local_completion(&mut pending, completion(3, 0)),
        "unexpected rank-zero completion fence",
    );
    error(
        record_peer_completion(&mut pending, 0, completion(2, 1)),
        "rank completion order or identity differs",
    );
    error(
        record_peer_completion(&mut pending, 0, completion(1, 1)),
        "rank completion order or identity differs",
    );
    record_local_completion(&mut pending, completion(2, 1)).unwrap();
    assert!(pending[0].completions[0].is_none());
    assert!(
        pop_completed_front(&mut pending).is_none(),
        "later completion cannot publish ahead of the queue front"
    );
    let mut uncommitted = VecDeque::from([frame(1, 0, false)]);
    error(
        record_local_completion(&mut uncommitted, completion(1, 0)),
        "rank-zero completion identity or state differs",
    );
    assert!(uncommitted[0].completions[0].is_none());

    record_local_completion(&mut pending, completion(1, 0)).unwrap();
    error(
        record_local_completion(&mut pending, completion(1, 1)),
        "rank-zero completion identity or state differs",
    );
    error(
        record_local_completion(&mut pending, completion(1, 0)),
        "duplicate rank-zero completion",
    );
    assert_eq!(pending[0].completions[0].as_ref().unwrap().graph_index, 0);
    record_peer_completion(&mut pending, 0, completion(1, 0)).unwrap();
    error(
        record_peer_completion(&mut pending, 0, completion(1, 0)),
        "rank completion order or identity differs",
    );
    record_peer_completion(&mut pending, 0, completion(2, 1)).unwrap();
    error(
        record_peer_completion(&mut pending, 0, completion(2, 1)),
        "unexpected rank completion",
    );
    record_peer_completion(&mut pending, 1, completion(1, 0)).unwrap();
    let removed = pop_completed_front(&mut pending).unwrap();
    assert_eq!(removed.fence, Fence(1));
    assert!(
        super::super::parallel::agree(
            removed.completions[0].as_ref().unwrap(),
            removed.completions[1].as_ref().unwrap()
        )
        .is_ok(),
        "rejected duplicate rank-zero completion must not overwrite stored payload"
    );
    assert!(
        super::super::parallel::agree(&completion(1, 0), &completion(1, 1)).is_err(),
        "mismatched rank completions must fail agreement"
    );
    assert_eq!(pending.len(), 1);
}

#[test]
fn rank_coordinator_matches_model_pending_window() {
    let mut manifest = manifest();
    let mut pending = VecDeque::new();
    assert!(can_submit_pending(&pending, true, &manifest));
    pending.push_back(frame(1, 0, false));
    assert!(!can_submit_pending(&pending, false, &manifest));
    pending[0].ready = vec![true, false];
    assert!(
        !ready_to_commit(&pending[0]),
        "commit must wait for every peer readiness"
    );
    record_ready(&mut pending, 1, Fence(1), 0).unwrap();
    error(
        record_ready(&mut pending, 1, Fence(1), 0),
        "rank readiness identity or state differs",
    );
    assert!(ready_to_commit(&pending[0]));
    error(
        record_peer_completion(&mut pending, 0, completion(1, 0)),
        "rank completion order or identity differs",
    );
    pending[0].committed = true;
    assert!(!ready_to_commit(&pending[0]));
    assert!(can_submit_pending(&pending, false, &manifest));
    assert!(!can_submit_pending(&pending, true, &manifest));
    assert!(
        !can_submit_pending_step(&pending, 1, false, true, &manifest),
        "Decode must not chain a blocking Prefill or TerminalPrefill step"
    );
    assert!(
        !can_submit_pending_step(&pending, 2, false, true, &manifest),
        "Decode must not chain a blocking Prefill or TerminalPrefill step"
    );
    manifest.graphs[0].kind = GraphKind::Prefill;
    assert!(can_submit_pending(&pending, false, &manifest));
    assert!(can_submit_pending_step(&pending, 1, false, true, &manifest));
    assert!(can_submit_pending_step(&pending, 2, false, true, &manifest));
    assert!(!can_submit_pending_step(&pending, 1, true, true, &manifest));
    pending[0].blocks_following = true;
    assert!(!can_submit_pending(&pending, false, &manifest));
    assert!(!can_submit_pending_step(&pending, 1, false, true, &manifest));
    pending[0].blocks_following = false;
    manifest.graphs[0].kind = GraphKind::TerminalPrefill;
    assert!(!can_submit_pending(&pending, false, &manifest));
    manifest.graphs[0].kind = GraphKind::Speculative;
    assert!(can_submit_pending(&pending, false, &manifest));
    assert!(!can_submit_pending_step(&pending, 1, false, true, &manifest));
    pending[0].blocks_following = true;
    assert!(!can_submit_pending(&pending, false, &manifest));
    pending[0].blocks_following = false;
    pending.push_back(frame(2, 1, false));
    pending[1].committed = true;
    for rank in 0..3 {
        pending[0].completions[rank] = Some(completion(1, 0));
    }
    assert!(
        !can_submit_pending(&pending, false, &manifest),
        "completed frames retain their window slots until popped"
    );
    pending[0].completions[2] = None;
    assert!(
        pop_completed_front(&mut pending).is_none(),
        "publish must wait for every rank completion at the queue front"
    );
    pending[0].completions[2] = Some(completion(1, 0));
    pop_completed_front(&mut pending).unwrap();
    assert!(can_submit_pending(&pending, false, &manifest));

    // A committed frame whose graph declares output_bindings (graph 4) blocks following
    // submissions even if the frame flag were false, because !descriptor.can_pipeline().
    pending.clear();
    let mut readback_frame = frame(3, 4, false);
    readback_frame.committed = true;
    pending.push_back(readback_frame);
    assert!(
        !can_submit_pending(&pending, false, &manifest),
        "graph with output_bindings must not pipeline"
    );
}

#[test]
fn rank_coordinator_matches_model_partial_dispatch() {
    for failed_peer in 0..=3 {
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..3 {
            let (sender, commands) = mpsc::channel::<(Fence, usize)>();
            senders.push(sender);
            receivers.push(Some(commands));
        }
        if failed_peer < 3 {
            drop(receivers[failed_peer].take());
        }
        let result = dispatch_commit(&mut senders, |sender| {
            sender
                .send((Fence(7), 1))
                .map_err(|_| invalid("rank disconnected"))
        });
        if failed_peer < 3 {
            assert!(
                result.is_err(),
                "partial commit dispatch must report disconnected peer"
            );
            error(result, "rank disconnected");
        } else {
            result.unwrap();
        }
        for (index, receiver) in receivers.iter().enumerate() {
            if let Some(receiver) = receiver {
                if index < failed_peer {
                    assert!(
                        matches!(receiver.try_recv(), Ok((Fence(7), 1))),
                        "commit dispatch lost an accepted peer"
                    );
                }
                assert!(
                    matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty)),
                    "commit dispatch continued beyond the failed peer or sent twice"
                );
            }
        }
    }
}

#[test]
fn rank_coordinator_matches_model_commit_before_blocking_local_collective() {
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };
    use std::thread;
    use std::time::Duration;

    const PEERS: usize = 3;
    let collective = Arc::new(Barrier::new(PEERS + 1));
    let sent = Arc::new(AtomicUsize::new(0));
    let peers_entered = Arc::new(AtomicUsize::new(0));
    let mut senders = Vec::with_capacity(PEERS);
    let mut workers = Vec::with_capacity(PEERS);

    for _ in 0..PEERS {
        let (sender, receiver) = mpsc::channel::<(Fence, usize)>();
        senders.push(sender);
        let barrier = collective.clone();
        let entered = peers_entered.clone();
        workers.push(thread::spawn(move || {
            let Ok(message) = receiver.recv_timeout(Duration::from_secs(5)) else {
                return;
            };
            assert_eq!(message, (Fence(7), 1));
            entered.fetch_add(1, Ordering::Release);
            barrier.wait();
        }));
    }

    let sent_send = sent.clone();
    let sent_local = sent.clone();
    let barrier_local = collective.clone();
    commit_and_launch(
        &mut senders,
        |sender| {
            sender
                .send((Fence(7), 1))
                .map_err(|_| invalid("rank disconnected"))?;
            sent_send.fetch_add(1, Ordering::Release);
            Ok(())
        },
        || {
            assert_eq!(
                sent_local.load(Ordering::Acquire),
                PEERS,
                "parallel commit must be dispatched to every peer before local CUDA submission"
            );
            barrier_local.wait();
            Ok(())
        },
    )
    .unwrap();

    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(peers_entered.load(Ordering::Acquire), PEERS);

    // Peer send failure must prevent local CUDA launch.
    let (s0, r0) = mpsc::channel::<(Fence, usize)>();
    let (s1, r1) = mpsc::channel::<(Fence, usize)>();
    drop(r1);
    let mut failing_senders = vec![s0, s1];
    let mut local_called = false;
    let err = commit_and_launch(
        &mut failing_senders,
        |sender| {
            sender
                .send((Fence(8), 0))
                .map_err(|_| invalid("rank disconnected"))
        },
        || {
            local_called = true;
            Ok(())
        },
    );
    error(err, "rank disconnected");
    assert!(
        !local_called,
        "local submission must not run after peer commit dispatch fails"
    );
    assert_eq!(r0.try_recv().unwrap(), (Fence(8), 0));
    drop(failing_senders);
}

#[test]
fn completion_deadline_error_reports_graph_and_rank_progress() {
    use std::time::Duration;

    let mut manifest = manifest();
    manifest.graphs[0].name = "decode_b4_t1".to_string();
    manifest.graphs[0].kind = GraphKind::Decode;
    manifest.graphs[0].batch_capacity = 4;
    manifest.graphs[0].token_capacity = 1;
    manifest.graphs[0].packed_token_capacity = 4;

    let mut committed = frame(42, 0, true);
    committed.committed = true;
    committed.completions[0] = Some(completion(42, 0));
    committed.completions[2] = Some(completion(42, 0));
    let message =
        format_completion_deadline_error(&committed, &manifest, Duration::from_millis(120_005), 2);
    assert!(message.starts_with("tensor-parallel graph completion deadline expired:"));
    assert!(message.contains("graph=decode_b4_t1 (index=0, kind=Decode, batch=4, tokens=1, packed=4)"));
    assert!(message.contains("fence=42 barrier=true committed=true pending=2 elapsed_ms=120005"));
    assert!(message.contains("ranks_done=[0, 2] ranks_pending=[1]"));
    assert!(!message.contains("peers_ready="));

    let mut uncommitted = frame(9, 0, false);
    uncommitted.ready = vec![true, false];
    let message =
        format_completion_deadline_error(&uncommitted, &manifest, Duration::from_secs(121), 1);
    assert!(message.contains("committed=false pending=1 elapsed_ms=121000"));
    assert!(message.contains("ranks_done=[] ranks_pending=[0, 1, 2]"));
    assert!(message.contains("peers_ready=[1] peers_not_ready=[2]"));

    let unknown = frame(7, 99, false);
    let message =
        format_completion_deadline_error(&unknown, &manifest, Duration::from_secs(120), 1);
    assert!(message.contains("graph=<unknown> (index=99)"));
}

#[test]
fn diffusion_denoise_trailing_barrier_chains_only_behind_non_barrier_denoise() {
    let mut manifest = manifest();
    manifest.graphs[0].kind = GraphKind::DiffusionEncode;
    manifest.graphs[1].kind = GraphKind::DiffusionDenoise;
    manifest.graphs[2].kind = GraphKind::DiffusionDecode;
    let mut prefill = manifest.graphs[1].clone();
    prefill.name = "prefill_extra".into();
    prefill.kind = GraphKind::Prefill;
    let prefill_index = manifest.graphs.len();
    manifest.graphs.push(prefill);

    // Non-barrier denoise pending: another non-barrier denoise AND trailing-barrier denoise may chain.
    let mut pending = VecDeque::new();
    let mut denoise_frame = frame(1, 1, false);
    denoise_frame.committed = true;
    pending.push_back(denoise_frame);

    assert!(can_submit_pending_step(&pending, 1, false, false, &manifest));
    assert!(can_submit_pending_step(&pending, 1, false, true, &manifest));
    // Encode and Decode always require an empty queue.
    assert!(!can_submit_pending_step(&pending, 0, false, false, &manifest));
    assert!(!can_submit_pending_step(&pending, 2, false, false, &manifest));
    // Prefill trailing-barrier must not chain behind DiffusionDenoise.
    assert!(!can_submit_pending_step(&pending, prefill_index, false, true, &manifest));

    // Trailing-barrier denoise pending blocks everything (including non-barrier denoise).
    pending[0].blocks_following = true;
    assert!(!can_submit_pending_step(&pending, 1, false, false, &manifest));
    assert!(!can_submit_pending_step(&pending, 1, false, true, &manifest));
    assert!(!can_submit_pending_step(&pending, 2, false, false, &manifest));

    // Non-barrier Prefill pending must not allow trailing-barrier DiffusionDenoise to chain.
    pending[0].blocks_following = false;
    pending[0].graph = prefill_index;
    assert!(!can_submit_pending_step(&pending, 1, false, true, &manifest));

    // Empty queue allows Encode, Denoise, and Decode.
    pending.clear();
    assert!(can_submit_pending_step(&pending, 0, false, false, &manifest));
    assert!(can_submit_pending_step(&pending, 1, false, true, &manifest));
    assert!(can_submit_pending_step(&pending, 2, false, false, &manifest));
}

#[test]
fn single_flag_step_barriers_maps_grammar_non_pipelining_and_oob_graphs() {
    let manifest = manifest();
    // Pipelining graphs (Decode=0, Prefill=1, DiffusionDenoise=3) follow grammar directly.
    for graph in [0, 1, 3] {
        assert_eq!(single_flag_step_barriers(&manifest, graph, false), (false, false));
        assert_eq!(single_flag_step_barriers(&manifest, graph, true), (true, true));
    }
    // Non-pipelining graphs (TerminalPrefill=2, output_bindings=4) and out-of-range indices
    // require an empty queue even when grammar is false.
    for graph in [2, 4, 99] {
        assert_eq!(single_flag_step_barriers(&manifest, graph, false), (true, false));
        assert_eq!(single_flag_step_barriers(&manifest, graph, true), (true, true));
    }
}

#[test]
fn rank_outputs_agree_only_when_every_all_rank_copy_is_identical() {
    let mut base = manifest();
    base.graphs[0].output_bindings = vec![
        OutputReadback {
            buffer_name: "rgb".into(),
            rank_zero_only: false,
        },
        OutputReadback {
            buffer_name: "sidecar".into(),
            rank_zero_only: true,
        },
        OutputReadback {
            buffer_name: "audio".into(),
            rank_zero_only: false,
        },
    ];
    let readback = |name: &str, dtype: Dtype, shape: &[usize], bytes: &[u8]| BufferReadback {
        buffer_name: name.into(),
        dtype,
        shape: shape.to_vec(),
        bytes: bytes.to_vec(),
    };
    let image = (0..8u8).collect::<Vec<_>>();
    let audio = [1.5f32; 2].iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
    let root = FrameCompletion {
        outputs: vec![
            readback("rgb", Dtype::Uint8, &[1, 2, 2, 2], &image),
            readback("sidecar", Dtype::Float32, &[1, 2], &[0; 8]),
            readback("audio", Dtype::Float32, &[1, 2], &audio),
        ],
        ..completion(1, 0)
    };
    let peer_copies = |outputs: Vec<BufferReadback>| FrameCompletion {
        outputs,
        ..completion(1, 0)
    };
    let rgb = || readback("rgb", Dtype::Uint8, &[1, 2, 2, 2], &image);
    let sound = || readback("audio", Dtype::Float32, &[1, 2], &audio);

    // A peer reports one copy per all-rank binding and no copy of the rank-zero-only binding.
    agree_outputs(&root, &peer_copies(vec![rgb(), sound()]), &base).unwrap();

    // Rank zero keeps its own copy of a binding that peers skip.
    let mut rank_zero_only = base.clone();
    for binding in &mut rank_zero_only.graphs[0].output_bindings {
        binding.rank_zero_only = true;
    }
    agree_outputs(&root, &peer_copies(Vec::new()), &rank_zero_only).unwrap();
    error(
        agree_outputs(&root, &peer_copies(vec![rgb()]), &rank_zero_only),
        "peer output readback count differs from the graph bindings",
    );

    let differs = "output readback \"rgb\" differs between rank zero and the peer";
    let mut changed_image = image.clone();
    *changed_image.last_mut().unwrap() ^= 1;
    error(
        agree_outputs(
            &root,
            &peer_copies(vec![
                readback("rgb", Dtype::Uint8, &[1, 2, 2, 2], &changed_image),
                sound(),
            ]),
            &base,
        ),
        differs,
    );
    error(
        agree_outputs(
            &root,
            &peer_copies(vec![
                readback("rgb", Dtype::Uint8, &[1, 2, 2, 2], &image[..7]),
                sound(),
            ]),
            &base,
        ),
        differs,
    );
    error(
        agree_outputs(
            &root,
            &peer_copies(vec![
                readback("rgb", Dtype::Int32, &[1, 2, 2, 2], &image),
                sound(),
            ]),
            &base,
        ),
        differs,
    );
    error(
        agree_outputs(
            &root,
            &peer_copies(vec![
                readback("rgb", Dtype::Uint8, &[1, 4, 2], &image),
                sound(),
            ]),
            &base,
        ),
        differs,
    );

    // A missing, extra, reordered, or rank-zero-only peer copy fails closed.
    error(
        agree_outputs(&root, &peer_copies(vec![rgb()]), &base),
        "peer output readback count differs from the graph bindings",
    );
    error(
        agree_outputs(&root, &peer_copies(vec![rgb(), sound(), sound()]), &base),
        "peer output readback count differs from the graph bindings",
    );
    error(
        agree_outputs(
            &root,
            &peer_copies(vec![
                readback("sidecar", Dtype::Float32, &[1, 2], &[0; 8]),
                rgb(),
                sound(),
            ]),
            &base,
        ),
        "peer output readback count differs from the graph bindings",
    );
    error(
        agree_outputs(&root, &peer_copies(vec![sound(), rgb()]), &base),
        "output readback \"rgb\" differs between rank zero and the peer",
    );

    // Rank zero's own copies must follow the declared bindings.
    let incomplete = FrameCompletion {
        outputs: root.outputs[..2].to_vec(),
        ..completion(1, 0)
    };
    error(
        agree_outputs(&incomplete, &peer_copies(vec![rgb(), sound()]), &base),
        "rank-zero output readbacks differ from the graph bindings",
    );
    let reordered = FrameCompletion {
        outputs: vec![
            readback("audio", Dtype::Float32, &[1, 2], &audio),
            readback("sidecar", Dtype::Float32, &[1, 2], &[0; 8]),
            readback("rgb", Dtype::Uint8, &[1, 2, 2, 2], &image),
        ],
        ..completion(1, 0)
    };
    error(
        agree_outputs(&reordered, &peer_copies(vec![rgb(), sound()]), &base),
        "rank-zero output readbacks differ from the graph bindings",
    );
}


#[test]
fn rank_output_digests_agree_only_when_length_and_blake2b_match() {
    let mut base = manifest();
    base.graphs[0].output_bindings = vec![
        OutputReadback {
            buffer_name: "rgb".into(),
            rank_zero_only: false,
        },
        OutputReadback {
            buffer_name: "sidecar".into(),
            rank_zero_only: true,
        },
        OutputReadback {
            buffer_name: "audio".into(),
            rank_zero_only: false,
        },
    ];
    let readback = |name: &str, bytes: &[u8]| BufferReadback {
        buffer_name: name.into(),
        dtype: Dtype::Uint8,
        shape: vec![1, bytes.len()],
        bytes: bytes.to_vec(),
    };
    let image = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
    let audio = vec![1u8, 2, 3, 4];
    let root = FrameCompletion {
        outputs: vec![
            readback("rgb", &image),
            readback("sidecar", &[0; 8]),
            readback("audio", &audio),
        ],
        ..completion(1, 0)
    };
    let expected = root_output_digests(&root, &base).unwrap();
    assert_eq!(expected.len(), 2);
    agree_output_digests(&expected, &expected).unwrap();

    // Differing digest fails closed.
    let mut flipped = expected.clone();
    flipped[0].digest[0] ^= 1;
    error(
        agree_output_digests(&expected, &flipped),
        "output readback \"rgb\" differs between rank zero and the peer",
    );

    // Differing byte count fails closed.
    let mut resized = expected.clone();
    resized[1].nbytes += 1;
    error(
        agree_output_digests(&expected, &resized),
        "output readback \"audio\" differs between rank zero and the peer",
    );

    // Missing peer digest fails closed.
    error(
        agree_output_digests(&expected, &expected[..1]),
        "peer output readback count differs from the graph bindings",
    );

    // Rank zero mismatch fails closed.
    let bad_root = FrameCompletion {
        outputs: root.outputs[..2].to_vec(),
        ..completion(1, 0)
    };
    error(
        root_output_digests(&bad_root, &base).map(|_| ()),
        "rank-zero output readbacks differ from the graph bindings",
    );
}

#[test]
fn rank_outputs_agree_for_nvenc_video_only_video_audio_and_video_before_all_rank() {
    let video_result = |name: &str| EncodedVideoOutput {
        buffer_name: name.into(),
        result: Ok(tinymp4::EncodedH264Clip {
            width: 640,
            height: 360,
            fps: 24,
            sps: vec![0x67, 0x64],
            pps: vec![0x68, 0xee],
            frames: vec![],
        }),
    };
    let readback = |name: &str, bytes: &[u8]| BufferReadback {
        buffer_name: name.into(),
        dtype: Dtype::Float32,
        shape: vec![1, 2, bytes.len() / 8],
        bytes: bytes.to_vec(),
    };
    let audio_bytes = vec![1u8, 2, 3, 4, 5, 6, 7, 8];

    // 1. Video-only decode graph: rank 0 emits video_outputs and empty host outputs; peer emits empty.
    let mut video_only = manifest();
    video_only.graphs[0].output_bindings = vec![OutputReadback {
        buffer_name: "video_nv12".into(),
        rank_zero_only: true,
    }];
    video_only.video_outputs = vec![VideoOutputBinding {
        graph_index: 0,
        buffer_name: "video_nv12".into(),
        width: 640,
        height: 360,
        frames: 24,
        fps: 24,
    }];
    let root_video_only = FrameCompletion {
        outputs: Vec::new(),
        video_outputs: vec![video_result("video_nv12")],
        ..completion(1, 0)
    };
    let peer_empty = completion(1, 0);
    agree_outputs(&root_video_only, &peer_empty, &video_only).unwrap();
    let digests = root_output_digests(&root_video_only, &video_only).unwrap();
    assert!(digests.is_empty());
    agree_output_digests(&digests, &[]).unwrap();

    // Missing video_outputs on rank 0 or unexpected peer video_outputs must fail closed.
    let root_missing_video = completion(1, 0);
    error(
        agree_outputs(&root_missing_video, &peer_empty, &video_only),
        "rank-zero video outputs differ from the graph bindings",
    );
    error(
        root_output_digests(&root_missing_video, &video_only).map(|_| ()),
        "rank-zero video outputs differ from the graph bindings",
    );
    let peer_with_video = FrameCompletion {
        video_outputs: vec![video_result("video_nv12")],
        ..completion(1, 0)
    };
    error(
        agree_outputs(&root_video_only, &peer_with_video, &video_only),
        "peer reported video outputs for a rank-zero-only binding",
    );

    // 2. Video + co-emitted rank-zero-only audio: rank 0 has [audio] in outputs and [video_nv12] in video_outputs.
    let mut video_plus_audio = video_only.clone();
    video_plus_audio.graphs[0].output_bindings.push(OutputReadback {
        buffer_name: "audio_pcm".into(),
        rank_zero_only: true,
    });
    let root_va = FrameCompletion {
        outputs: vec![readback("audio_pcm", &audio_bytes)],
        video_outputs: vec![video_result("video_nv12")],
        ..completion(1, 0)
    };
    agree_outputs(&root_va, &peer_empty, &video_plus_audio).unwrap();
    assert!(root_output_digests(&root_va, &video_plus_audio).unwrap().is_empty());

    // 3. Video declared BEFORE an all-rank host binding: zip must align the all-rank binding without shifting.
    let mut video_before_all_rank = video_only.clone();
    video_before_all_rank.graphs[0].output_bindings.push(OutputReadback {
        buffer_name: "audio_pcm".into(),
        rank_zero_only: false,
    });
    let peer_audio = FrameCompletion {
        outputs: vec![readback("audio_pcm", &audio_bytes)],
        ..completion(1, 0)
    };
    agree_outputs(&root_va, &peer_audio, &video_before_all_rank).unwrap();
    let expected_digests = root_output_digests(&root_va, &video_before_all_rank).unwrap();
    assert_eq!(expected_digests.len(), 1);
    assert_eq!(expected_digests[0].buffer_name, "audio_pcm");
    assert_eq!(expected_digests[0].nbytes, audio_bytes.len());
    agree_output_digests(&expected_digests, &expected_digests).unwrap();

    let mut wrong_audio = audio_bytes.clone();
    wrong_audio[0] ^= 0xff;
    let peer_wrong_audio = FrameCompletion {
        outputs: vec![readback("audio_pcm", &wrong_audio)],
        ..completion(1, 0)
    };
    error(
        agree_outputs(&root_va, &peer_wrong_audio, &video_before_all_rank),
        "output readback \"audio_pcm\" differs between rank zero and the peer",
    );
}

#[test]
fn state_lifecycle_micrographs_chain_behind_nonblocking_text_only_when_empty_queue_cleared() {
    let mut manifest = manifest();
    for kind in [
        GraphKind::Init,
        GraphKind::Restore,
        GraphKind::Resume,
        GraphKind::Snapshot,
    ] {
        manifest.graphs[5].kind = kind;
        for pred_kind in [GraphKind::Decode, GraphKind::Speculative, GraphKind::Prefill] {
            manifest.graphs[0].kind = pred_kind;
            let mut pending = VecDeque::new();
            let mut f = frame(1, 0, false);
            f.committed = true;
            pending.push_back(f);
            assert!(
                can_submit_pending_step(&pending, 5, false, true, &manifest),
                "{kind:?} must chain behind non-blocking {pred_kind:?} when requires_empty_queue=false"
            );
            assert!(
                !can_submit_pending_step(&pending, 5, true, true, &manifest),
                "{kind:?} must require empty queue when requires_empty_queue=true"
            );
            pending[0].blocks_following = true;
            assert!(
                !can_submit_pending_step(&pending, 5, false, true, &manifest),
                "{kind:?} must not chain behind a blocking predecessor"
            );
        }
        // DiffusionDenoise (graph 3) must not chain text state-lifecycle micro-graphs.
        let mut pending = VecDeque::new();
        let mut diff = frame(1, 3, false);
        diff.committed = true;
        pending.push_back(diff);
        assert!(!can_submit_pending_step(&pending, 5, false, true, &manifest));

        // Legacy single-flag submit still requires an empty queue for state-lifecycle graphs.
        assert_eq!(single_flag_step_barriers(&manifest, 5, false), (true, false));

        // Once committed, a state-lifecycle frame blocks any subsequent frame until completion.
        let mut lifecycle_pending = VecDeque::new();
        let mut lf = frame(2, 5, true);
        lf.committed = true;
        lifecycle_pending.push_back(lf);
        manifest.graphs[0].kind = GraphKind::Decode;
        assert!(!can_submit_pending_step(&lifecycle_pending, 0, false, false, &manifest));
    }
}
