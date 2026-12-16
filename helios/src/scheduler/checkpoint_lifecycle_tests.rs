/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

struct Observation {
    origin: u64,
    owners: [u64; 3],
    uses: [u64; 3],
    published: Vec<(CheckpointId, u64)>,
}

impl Observation {
    fn project(&mut self, scheduler: &RequestScheduler) -> [u64; 16] {
        let mut result = [0; 16];
        result[0] = scheduler.submitted.0 - self.origin;
        result[1] = scheduler.completed.0 - self.origin;
        for slot in &scheduler.slots {
            if let Some(request) = &slot.request {
                result[2] |= 1 << request.handle.slot;
                if request.deferred_prefill {
                    result[3] |= 1 << request.handle.slot;
                }
                if let Some(prefix) = request.prefix {
                    for id in scheduler.cache.chain(prefix).unwrap() {
                        if !self.published.iter().any(|(known, _)| *known == id) {
                            self.published.push((id, request.handle.slot as u64 + 1));
                        }
                    }
                }
                let armed = request.checkpoint_capture.map(|capture| capture.snapshot);
                let copying = request.boundary_capture.map(|capture| capture.snapshot);
                let terminal = request.terminal_snapshot;
                for (snapshot, phase) in request
                    .anchor_guard
                    .map(|id| (id, 1))
                    .into_iter()
                    .chain(armed.map(|id| (id, 2)))
                    .chain(copying.map(|id| (id, if request.pending > 0 { 3 } else { 2 })))
                    .chain(terminal.map(|id| (id, if request.pending > 0 { 3 } else { 2 })))
                {
                    let row = snapshot.0 as usize;
                    self.owners[row] = request.handle.slot as u64 + 1;
                    let fence = if phase == 1 {
                        0
                    } else {
                        request.last_use.0 - self.origin
                    };
                    if phase != 1 {
                        self.uses[row] = self.uses[row].max(fence);
                    }
                    result[4 + row * 4..8 + row * 4].copy_from_slice(&[
                        phase,
                        self.owners[row],
                        fence,
                        self.uses[row],
                    ]);
                }
            }
        }
        for (id, owner) in &self.published {
            if let Ok(checkpoint) = scheduler.cache.checkpoint(*id) {
                let row = checkpoint.snapshot().0 as usize;
                result[4 + row * 4..8 + row * 4].copy_from_slice(&[
                    4,
                    *owner,
                    self.uses[row],
                    self.uses[row],
                ]);
            }
        }
        for retirement in &scheduler.retired {
            for snapshot in retirement.snapshots.into_iter().flatten() {
                let row = snapshot.0 as usize;
                result[4 + row * 4..8 + row * 4].copy_from_slice(&[
                    5,
                    self.owners[row],
                    retirement.through.0 - self.origin,
                    self.uses[row],
                ]);
            }
        }
        for retirement in scheduler.cache.pending_retirement() {
            let row = retirement.snapshot.0 as usize;
            result[4 + row * 4..8 + row * 4].copy_from_slice(&[
                5,
                self.owners[row],
                retirement.retire_after.0 - self.origin,
                self.uses[row],
            ]);
        }
        for row in 0..3 {
            result[7 + row * 4] = self.uses[row];
            if self.uses[row] > result[1] {
                assert!(
                    matches!(result[4 + row * 4], 2 | 3 | 5),
                    "outstanding checkpoint use lost destination ownership"
                );
                assert!(!scheduler.free_snapshots.contains(&SnapshotId(row as u32)));
            }
            let owner = result[5 + row * 4];
            if owner != 0 && (result[3] & (1 << (owner - 1))) != 0 {
                let phase = result[4 + row * 4];
                assert_ne!(phase, 3, "deferred prefill must not start checkpoint copy");
                if phase == 2 {
                    assert!(
                        result[6 + row * 4] > result[1],
                        "deferred prefill must not retain a completed or unsubmitted capture"
                    );
                }
            }
        }
        result
    }
}

fn complete_records(
    scheduler: &RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); 2];
    for (row, lane) in plan.lanes.iter().enumerate() {
        let request = scheduler.request(lane.request).unwrap();
        let consumed = if plan.lane_kind(row).is_prefill() {
            lane.start_position + lane.tokens as u64
        } else {
            request.consumed_tokens
        };
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            status: 1,
            consumed_tokens: consumed as i64,
            generated_tokens: request.generated_tokens as i64,
            token_id: -1,
            ..Default::default()
        };
    }
    records
}

fn edge(before: [u64; 16], action: [u64; 3], after: [u64; 16]) {
    println!(
        "CHECKPOINT_RESERVATION_EDGE {}",
        format_args!("[{before:?},{action:?},{after:?}]")
    );
}

#[test]
fn checkpoint_reservations_match_lifecycle_model() {
    for cancellation in 0..5 {
        let mut scheduler = tests::scheduler(2, 64, 3);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 1.0,
                ..Default::default()
            })
            .unwrap();
        let handles = [0, 1].map(|slot| {
            let mut spec = tests::spec(64, 16);
            spec.prompt[0] += slot;
            spec.message_boundaries = vec![32];
            scheduler.admit(spec).unwrap()
        });
        let init = scheduler.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        scheduler.commit(&init, Fence(1)).unwrap();
        let records = complete_records(&scheduler, &init, Fence(1));
        scheduler
            .complete(Fence(1), &records, Default::default())
            .unwrap();
        let mut observation = Observation {
            origin: 1,
            owners: [0; 3],
            uses: [0; 3],
            published: vec![],
        };
        let mut before = observation.project(&scheduler);
        let produce = scheduler.plan().unwrap();
        assert!(produce.kind.is_prefill());
        assert_eq!(produce.lanes.len(), 1);
        let handle = produce.lanes[0].request;
        assert!(handles.contains(&handle));
        scheduler.commit(&produce, Fence(2)).unwrap();
        let snapshot = scheduler
            .request(handle)
            .unwrap()
            .checkpoint_capture
            .unwrap()
            .snapshot;
        assert!(!scheduler.revoke_unused_anchor_guards());
        assert!(!scheduler.free_snapshots.contains(&snapshot));
        let request = handle.slot as u64 + 1;
        let row = snapshot.0 as u64 + 1;
        let mut after = observation.project(&scheduler);
        edge(before, [13, request, row], after);
        before = after;
        if cancellation == 0 {
            let records = complete_records(&scheduler, &produce, Fence(2));
            scheduler.cancel(handle).unwrap();
            after = observation.project(&scheduler);
            edge(before, [15, request, 0], after);
            scheduler
                .complete(Fence(2), &records, Default::default())
                .unwrap();
            edge(after, [16, 0, 0], observation.project(&scheduler));
            assert!(scheduler.free_snapshots.contains(&snapshot));
            continue;
        }
        let records = complete_records(&scheduler, &produce, Fence(2));
        scheduler
            .complete(Fence(2), &records, Default::default())
            .unwrap();
        after = observation.project(&scheduler);
        edge(before, [5, 0, 0], after);
        before = after;
        if cancellation == 1 {
            scheduler.cancel(handle).unwrap();
            edge(before, [15, request, 0], observation.project(&scheduler));
            continue;
        }
        let copy = scheduler.plan().unwrap();
        assert_eq!(copy.kind, GraphKind::Snapshot);
        scheduler.commit(&copy, Fence(3)).unwrap();
        after = observation.project(&scheduler);
        edge(before, [4, request, row], after);
        before = after;
        if cancellation == 2 {
            let records = complete_records(&scheduler, &copy, Fence(3));
            scheduler.cancel(handle).unwrap();
            after = observation.project(&scheduler);
            edge(before, [15, request, 0], after);
            scheduler
                .complete(Fence(3), &records, Default::default())
                .unwrap();
            edge(after, [16, 0, 0], observation.project(&scheduler));
            assert!(scheduler.free_snapshots.contains(&snapshot));
            continue;
        }
        let records = complete_records(&scheduler, &copy, Fence(3));
        scheduler
            .complete(Fence(3), &records, Default::default())
            .unwrap();
        after = observation.project(&scheduler);
        edge(before, [14, request, row], after);
        before = after;
        if cancellation == 3 {
            scheduler.cancel(handle).unwrap();
            edge(before, [15, request, 0], observation.project(&scheduler));
        }
        assert!(
            scheduler
                .cache
                .checkpoint(observation.published[0].0)
                .is_ok()
        );
    }
}

#[test]
fn unused_anchor_guards_revoke_oldest_first_without_cancelling_requests() {
    let mut scheduler = tests::scheduler(2, 64, 3);
    scheduler
        .share_snapshot_pages(&[40..44, 42..46, 48..52])
        .unwrap();
    let first = scheduler.admit(tests::spec(64, 16)).unwrap();
    let second = scheduler.admit(tests::spec(64, 16)).unwrap();
    let mut observation = Observation {
        origin: 0,
        owners: [0; 3],
        uses: [0; 3],
        published: vec![],
    };
    let mut before = observation.project(&scheduler);
    let one = scheduler.reserve_snapshot(0).unwrap();
    scheduler.request_mut(first).unwrap().anchor_guard = Some(one);
    let mut after = observation.project(&scheduler);
    edge(before, [1, first.slot as u64 + 1, one.0 as u64 + 1], after);
    before = after;
    let two = scheduler.reserve_snapshot(0).unwrap();
    scheduler.request_mut(second).unwrap().anchor_guard = Some(two);
    after = observation.project(&scheduler);
    edge(before, [1, second.slot as u64 + 1, two.0 as u64 + 1], after);
    before = after;
    assert!(scheduler.revoke_unused_anchor_guards());
    after = observation.project(&scheduler);
    edge(before, [17, first.slot as u64 + 1, one.0 as u64 + 1], after);
    assert!(scheduler.request(first).unwrap().anchor_guard.is_none());
    assert_eq!(scheduler.request(second).unwrap().anchor_guard, Some(two));
    assert!(scheduler.free_snapshots.contains(&one));
    assert!(!scheduler.free_snapshots.contains(&two));
    before = after;
    assert!(scheduler.revoke_unused_anchor_guards());
    edge(
        before,
        [17, second.slot as u64 + 1, two.0 as u64 + 1],
        observation.project(&scheduler),
    );
    assert!(scheduler.request(second).unwrap().anchor_guard.is_none());
    assert!(scheduler.free_snapshots.contains(&two));
    assert_eq!(scheduler.stats().snapshot_backing_pages, 0);
    assert!(!scheduler.revoke_unused_anchor_guards());
}

#[test]
fn budgeted_anchor_multi_chunk_fallback_reservations_match_lifecycle_model() {
    for cancellation in 0..5 {
        let mut scheduler = tests::scheduler(2, 64, 3);
        let mut graphs = tests::duration_graphs(2);
        for graph in &mut graphs {
            graph.estimated_duration_ns = 1_000;
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut spec = tests::spec(1024, 16);
        spec.message_boundaries = vec![200];
        let handle = scheduler.admit(spec).unwrap();

        let init = scheduler.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        scheduler.commit(&init, Fence(1)).unwrap();
        let records = complete_records(&scheduler, &init, Fence(1));
        scheduler
            .complete(Fence(1), &records, Default::default())
            .unwrap();

        // Chunk 1 (0..512) crosses interior boundary 200 without splitting or reserving a snapshot.
        let first_chunk = scheduler.plan().unwrap();
        assert!(first_chunk.kind.is_prefill());
        assert_eq!(first_chunk.lanes[0].tokens, 512);
        scheduler.commit(&first_chunk, Fence(2)).unwrap();
        assert!(
            scheduler
                .request(handle)
                .unwrap()
                .checkpoint_capture
                .is_none()
        );
        let records = complete_records(&scheduler, &first_chunk, Fence(2));
        scheduler
            .complete(Fence(2), &records, Default::default())
            .unwrap();

        let mut observation = Observation {
            origin: 2,
            owners: [0; 3],
            uses: [0; 3],
            published: vec![],
        };
        let mut before = observation.project(&scheduler);

        // Chunk 2 (512..1024) must retain the prompt-end fallback Anchor and arm its capture.
        let second_chunk = scheduler.plan().unwrap();
        assert!(second_chunk.kind.is_prefill());
        assert_eq!(second_chunk.lanes[0].tokens, 512);
        scheduler.commit(&second_chunk, Fence(3)).unwrap();
        let capture = scheduler
            .request(handle)
            .unwrap()
            .checkpoint_capture
            .expect("multi-chunk prefill must retain budgeted-anchor prompt-end fallback");
        assert_eq!(capture.role, RetentionRole::Anchor);
        assert_eq!(capture.endpoint, 1024);
        let snapshot = capture.snapshot;
        let request = handle.slot as u64 + 1;
        let row = snapshot.0 as u64 + 1;
        let mut after = observation.project(&scheduler);
        edge(before, [13, request, row], after);
        before = after;

        if cancellation == 0 {
            let records = complete_records(&scheduler, &second_chunk, Fence(3));
            scheduler.cancel(handle).unwrap();
            after = observation.project(&scheduler);
            edge(before, [15, request, 0], after);
            scheduler
                .complete(Fence(3), &records, Default::default())
                .unwrap();
            edge(after, [16, 0, 0], observation.project(&scheduler));
            assert!(scheduler.free_snapshots.contains(&snapshot));
            continue;
        }
        let records = complete_records(&scheduler, &second_chunk, Fence(3));
        scheduler
            .complete(Fence(3), &records, Default::default())
            .unwrap();
        after = observation.project(&scheduler);
        edge(before, [5, 0, 0], after);
        before = after;
        if cancellation == 1 {
            scheduler.cancel(handle).unwrap();
            edge(before, [15, request, 0], observation.project(&scheduler));
            continue;
        }
        let copy = scheduler.plan().unwrap();
        assert_eq!(copy.kind, GraphKind::Snapshot);
        scheduler.commit(&copy, Fence(4)).unwrap();
        after = observation.project(&scheduler);
        edge(before, [4, request, row], after);
        before = after;
        if cancellation == 2 {
            let records = complete_records(&scheduler, &copy, Fence(4));
            scheduler.cancel(handle).unwrap();
            after = observation.project(&scheduler);
            edge(before, [15, request, 0], after);
            scheduler
                .complete(Fence(4), &records, Default::default())
                .unwrap();
            edge(after, [16, 0, 0], observation.project(&scheduler));
            assert!(scheduler.free_snapshots.contains(&snapshot));
            continue;
        }
        let records = complete_records(&scheduler, &copy, Fence(4));
        scheduler
            .complete(Fence(4), &records, Default::default())
            .unwrap();
        after = observation.project(&scheduler);
        edge(before, [14, request, row], after);
        before = after;
        if cancellation == 3 {
            scheduler.cancel(handle).unwrap();
            edge(before, [15, request, 0], observation.project(&scheduler));
        }
        assert_eq!(
            scheduler
                .cache
                .checkpoint(observation.published[0].0)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Anchor
        );
    }
}

#[test]
fn budgeted_anchor_interior_drift_and_mixed_shift_match_lifecycle_model() {
    // 1. Aligned interior boundary (512 in 1024) with upward GPU EWMA drift on chunk 1
    // arms and publishes 512 once and leaves chunk 2 free of duplicate Anchor capture.
    let mut scheduler = tests::scheduler(2, 64, 3);
    scheduler.prefill_graphs(&[512]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    graphs.retain(|g| g.kind != GraphKind::Prefill || g.token_capacity == 512);
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Prefill {
            512_000
        } else {
            1_000
        };
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler
        .configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.0,
            ..Default::default()
        })
        .unwrap();
    let mut spec = tests::spec(1024, 16);
    spec.message_boundaries = vec![512];
    let handle = scheduler.admit(spec).unwrap();

    let init = scheduler.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    scheduler.commit(&init, Fence(1)).unwrap();
    let records = complete_records(&scheduler, &init, Fence(1));
    scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();

    let mut observation = Observation {
        origin: 1,
        owners: [0; 3],
        uses: [0; 3],
        published: vec![],
    };
    let mut before = observation.project(&scheduler);

    let first_chunk = scheduler.plan().unwrap();
    assert!(first_chunk.kind.is_prefill());
    assert_eq!(first_chunk.lanes[0].tokens, 512);
    scheduler.commit(&first_chunk, Fence(2)).unwrap();
    let capture = scheduler
        .request(handle)
        .unwrap()
        .checkpoint_capture
        .expect("aligned budgeted-anchor interior boundary must arm Anchor capture");
    assert_eq!(capture.role, RetentionRole::Anchor);
    assert_eq!(capture.endpoint, 512);
    let request = handle.slot as u64 + 1;
    let row = capture.snapshot.0 as u64 + 1;
    let mut after = observation.project(&scheduler);
    edge(before, [13, request, row], after);
    before = after;

    let records = complete_records(&scheduler, &first_chunk, Fence(2));
    let mut drift_timing = crate::execution::ExecutionTiming::default();
    drift_timing.gpu_ns[0] = Some(515_000);
    scheduler.complete(Fence(2), &records, drift_timing).unwrap();
    after = observation.project(&scheduler);
    edge(before, [5, 0, 0], after);
    before = after;

    let copy = scheduler.plan().unwrap();
    assert_eq!(copy.kind, GraphKind::Snapshot);
    scheduler.commit(&copy, Fence(3)).unwrap();
    after = observation.project(&scheduler);
    edge(before, [4, request, row], after);
    before = after;

    let records = complete_records(&scheduler, &copy, Fence(3));
    scheduler
        .complete(Fence(3), &records, Default::default())
        .unwrap();
    after = observation.project(&scheduler);
    edge(before, [14, request, row], after);

    let finish_step = |sched: &mut RequestScheduler,
                       plan: &ScheduledPlan,
                       fence: Fence,
                       timing: crate::execution::ExecutionTiming| {
        let mut records = vec![CompletionRecord::default(); 2];
        let mut produced = false;
        for (row, lane) in plan.lanes.iter().enumerate() {
            let req = sched.request(lane.request).unwrap();
            let kind = plan.lane_kind(row);
            let end = lane.start_position + lane.tokens as u64;
            let emitted = match kind {
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    u32::from(end == req.prompt_tokens as u64)
                }
                GraphKind::Decode | GraphKind::Resume => 1,
                _ => 0,
            };
            produced |= emitted > 0;
            let consumed = if matches!(
                kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
            ) {
                req.consumed_tokens
            } else {
                end
            };
            let generated = req.generated_tokens + emitted;
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                status: if emitted > 0 && generated == req.max_new_tokens {
                    2
                } else {
                    1
                },
                consumed_tokens: consumed as i64,
                generated_tokens: generated as i64,
                token_id: if emitted > 0 { 42 } else { -1 },
                ..Default::default()
            };
        }
        sched.complete(fence, &records, timing).unwrap();
        if produced {
            for lane in &plan.lanes {
                let _ = sched.published_output(lane.request, fence);
            }
        }
    };

    let second_chunk = scheduler.plan().unwrap();
    assert!(second_chunk.kind.is_prefill());
    assert_eq!(second_chunk.lanes[0].tokens, 512);
    scheduler.commit(&second_chunk, Fence(4)).unwrap();
    assert!(
        scheduler.request(handle).unwrap().checkpoint_capture.is_none(),
        "upward EWMA drift after interior Anchor capture must not arm a second Anchor"
    );
    finish_step(&mut scheduler, &second_chunk, Fence(4), drift_timing);
    assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);

    // 2. Mixed(256) shifting alignment so 256..768..1024 becomes zero-cost arms and publishes
    // 768 once and leaves chunk 3 (768..1024) free of duplicate Anchor capture.
    let mut mixed_scheduler = tests::scheduler(2, 64, 3);
    mixed_scheduler.prefill_graphs(&[128, 512]).unwrap();
    mixed_scheduler.mixed_graphs(&[(2, 1, 256)]).unwrap();
    let mut mixed_graphs = tests::duration_graphs(2);
    mixed_graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
    for graph in &mut mixed_graphs {
        graph.estimated_duration_ns = match (graph.kind, graph.token_capacity) {
            (GraphKind::Prefill, 128) => 150_000,
            (GraphKind::Prefill, 512) => 400_000,
            (GraphKind::Decode, _) => 200_000,
            _ => 10_000,
        };
    }
    mixed_graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        packed_token_capacity: 0,
        name: "mixed_b2_p256".into(),
        kind: GraphKind::Mixed,
        sampling_mode: crate::execution::SamplingMode::General,
        handle: 1,
        batch_capacity: 2,
        token_capacity: 1,
        prefill_capacity: 256,
        estimated_duration_ns: 210_000,
        input_bindings: vec![],
    });
    mixed_scheduler
        .measured_graph_durations(&mixed_graphs)
        .unwrap();
    mixed_scheduler
        .configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.0,
            ..Default::default()
        })
        .unwrap();
    let mut dec_spec = tests::spec(64, 32);
    dec_spec.prompt.fill(91);
    let decoder = mixed_scheduler.admit(dec_spec).unwrap();
    let mut fence_id = 0u64;
    while mixed_scheduler.request(decoder).unwrap().phase != RequestPhase::Decode {
        let step = mixed_scheduler.plan().unwrap();
        fence_id += 1;
        mixed_scheduler.commit(&step, Fence(fence_id)).unwrap();
        finish_step(&mut mixed_scheduler, &step, Fence(fence_id), Default::default());
    }
    let anchors_before = mixed_scheduler.stats().checkpoint_anchor_captures;
    let mut shift_spec = tests::spec(1024, 16);
    shift_spec.message_boundaries = vec![768];
    let shift_handle = mixed_scheduler.admit(shift_spec).unwrap();
    while mixed_scheduler.request(shift_handle).unwrap().consumed_tokens < 256 {
        let step = mixed_scheduler.plan().unwrap();
        fence_id += 1;
        mixed_scheduler.commit(&step, Fence(fence_id)).unwrap();
        finish_step(&mut mixed_scheduler, &step, Fence(fence_id), Default::default());
    }
    assert_eq!(
        mixed_scheduler.request(shift_handle).unwrap().consumed_tokens,
        256
    );
    let dec_id = mixed_scheduler
        .cache
        .ready_by_prefix(&mixed_scheduler.request(decoder).unwrap().history.key_at(64).unwrap())
        .unwrap();
    let dec_owner = decoder.slot as u64 + 1;
    mixed_scheduler.cancel(decoder).unwrap();
    let mut mixed_obs = Observation {
        origin: fence_id,
        owners: [0; 3],
        uses: [0; 3],
        published: vec![(dec_id, dec_owner)],
    };
    let mut m_before = mixed_obs.project(&mixed_scheduler);

    let chunk_768 = mixed_scheduler.plan().unwrap();
    assert!(chunk_768.kind.is_prefill());
    assert_eq!(chunk_768.lanes[0].tokens, 512);
    fence_id += 1;
    mixed_scheduler.commit(&chunk_768, Fence(fence_id)).unwrap();
    let shift_cap = mixed_scheduler
        .request(shift_handle)
        .unwrap()
        .checkpoint_capture
        .expect("Mixed-aligned 256..768..1024 must arm Anchor capture at 768");
    assert_eq!(shift_cap.role, RetentionRole::Anchor);
    assert_eq!(shift_cap.endpoint, 768);
    let shift_req = shift_handle.slot as u64 + 1;
    let shift_row = shift_cap.snapshot.0 as u64 + 1;
    let mut m_after = mixed_obs.project(&mixed_scheduler);
    edge(m_before, [13, shift_req, shift_row], m_after);
    m_before = m_after;

    let records = complete_records(&mixed_scheduler, &chunk_768, Fence(fence_id));
    mixed_scheduler
        .complete(Fence(fence_id), &records, Default::default())
        .unwrap();
    m_after = mixed_obs.project(&mixed_scheduler);
    edge(m_before, [5, 0, 0], m_after);
    m_before = m_after;

    let copy_768 = mixed_scheduler.plan().unwrap();
    assert_eq!(copy_768.kind, GraphKind::Snapshot);
    fence_id += 1;
    mixed_scheduler.commit(&copy_768, Fence(fence_id)).unwrap();
    m_after = mixed_obs.project(&mixed_scheduler);
    edge(m_before, [4, shift_req, shift_row], m_after);
    m_before = m_after;

    let records = complete_records(&mixed_scheduler, &copy_768, Fence(fence_id));
    mixed_scheduler
        .complete(Fence(fence_id), &records, Default::default())
        .unwrap();
    m_after = mixed_obs.project(&mixed_scheduler);
    edge(m_before, [14, shift_req, shift_row], m_after);

    let chunk_1024 = mixed_scheduler.plan().unwrap();
    assert!(chunk_1024.lane_kind(0).is_prefill());
    assert_eq!(chunk_1024.lanes[0].tokens, 256);
    fence_id += 1;
    mixed_scheduler
        .commit(&chunk_1024, Fence(fence_id))
        .unwrap();
    assert!(
        mixed_scheduler
            .request(shift_handle)
            .unwrap()
            .checkpoint_capture
            .is_none(),
        "chunk 3 after Mixed-aligned 768 Anchor must not arm a duplicate Anchor at 1024"
    );
    finish_step(&mut mixed_scheduler, &chunk_1024, Fence(fence_id), Default::default());
    assert_eq!(
        mixed_scheduler.stats().checkpoint_anchor_captures - anchors_before,
        1
    );
}

#[test]
fn terminal_reservations_match_lifecycle_model() {
    #[derive(Clone, Copy)]
    enum Case {
        SpareFreeRow,
        ProtectedAnchorRefused,
        AgedAnchorReaped,
        LargeGainEvictsAnchor,
        NonRootEndpointEvicted,
        EarlyFinish,
        EarlyFinishProtectedAnchorRefused,
        Preempt,
        PreemptProtectedAnchorRefused,
    }

    for case in [
        Case::SpareFreeRow,
        Case::ProtectedAnchorRefused,
        Case::AgedAnchorReaped,
        Case::LargeGainEvictsAnchor,
        Case::NonRootEndpointEvicted,
        Case::EarlyFinish,
        Case::EarlyFinishProtectedAnchorRefused,
        Case::Preempt,
        Case::PreemptProtectedAnchorRefused,
    ] {
        let mut s = tests::scheduler(2, 64, 3);
        s.enable_evictions();
        let mut observation = Observation {
            origin: 0,
            owners: [0; 3],
            uses: [0; 3],
            published: vec![],
        };

        let publish_row = |s: &mut RequestScheduler,
                           obs: &mut Observation,
                           parent: Option<CheckpointId>,
                           fill: u32,
                           tokens: u64,
                           role: RetentionRole| {
            let mut history = PrefixHistory::new([9; 32]);
            if let Some(parent_id) = parent {
                let parent_len = s.cache.checkpoint(parent_id).unwrap().prefix().consumed_tokens
                    as usize;
                history.append(&vec![fill; parent_len], &[]).unwrap();
                history
                    .append(&vec![fill + 1; tokens as usize - parent_len], &[])
                    .unwrap();
            } else {
                history.append(&vec![fill; tokens as usize], &[]).unwrap();
            }
            let parent_pages = parent.map_or(0, |id| {
                s.cache.checkpoint(id).unwrap().prefix().consumed_tokens as usize / 64
            });
            let pages: Vec<_> = (0..(tokens as usize / 64 - parent_pages))
                .map(|_| s.pop_free_page().unwrap())
                .collect();
            let snapshot = s.reserve_snapshot(0).unwrap();
            let epoch = s.cache.new_use_epoch().unwrap();
            let parent_tokens = parent.map_or(0, |id| {
                s.cache.checkpoint(id).unwrap().prefix().consumed_tokens
            });
            let cost = s.checkpoint_cost(snapshot, parent_tokens, tokens, None);
            let id = s
                .cache
                .publish_with_retention_and_cost(
                    &history,
                    &Publication {
                        parent,
                        consumed_tokens: tokens,
                        tail_pages: pages,
                        snapshot: StateSnapshot {
                            id: snapshot,
                            consumed_tokens: tokens,
                        },
                        ready_after: Fence(0),
                    },
                    role,
                    epoch,
                    true,
                    cost,
                )
                .unwrap()
                .id();
            obs.published.push((id, 2));
            id
        };

        let active_anchor = match case {
            Case::SpareFreeRow => {
                publish_row(&mut s, &mut observation, None, 100, 128, RetentionRole::Anchor);
                publish_row(&mut s, &mut observation, None, 200, 128, RetentionRole::Anchor)
            }
            Case::NonRootEndpointEvicted => {
                let doc =
                    publish_row(&mut s, &mut observation, None, 100, 128, RetentionRole::Anchor);
                let reply = publish_row(
                    &mut s,
                    &mut observation,
                    Some(doc),
                    100,
                    192,
                    RetentionRole::Endpoint,
                );
                let reply_epoch = s
                    .cache
                    .checkpoint(reply)
                    .unwrap()
                    .retention_rank()
                    .use_epoch;
                s.cache.touch(doc, reply_epoch).unwrap();
                publish_row(&mut s, &mut observation, None, 200, 128, RetentionRole::Anchor)
            }
            Case::ProtectedAnchorRefused
            | Case::AgedAnchorReaped
            | Case::LargeGainEvictsAnchor
            | Case::EarlyFinish
            | Case::EarlyFinishProtectedAnchorRefused
            | Case::Preempt
            | Case::PreemptProtectedAnchorRefused => {
                publish_row(&mut s, &mut observation, None, 100, 128, RetentionRole::Anchor);
                publish_row(&mut s, &mut observation, None, 150, 128, RetentionRole::Anchor);
                publish_row(&mut s, &mut observation, None, 200, 128, RetentionRole::Anchor)
            }
        };

        if matches!(case, Case::AgedAnchorReaped) {
            for _ in 0..8 {
                s.cache.new_use_epoch().unwrap();
            }
        }

        let mut spec = tests::spec(128, 128);
        spec.prompt.fill(200);
        spec.message_boundaries = vec![128];
        spec.growable_output = matches!(
            case,
            Case::EarlyFinish
                | Case::EarlyFinishProtectedAnchorRefused
                | Case::Preempt
                | Case::PreemptProtectedAnchorRefused
        );
        let h = s.admit(spec).unwrap();
        assert_eq!(s.request(h).unwrap().prefix, Some(active_anchor));
        s.request_mut(h).unwrap().checkpoints.productive_decode_ns = 500_000;
        let before = observation.project(&s);
        let row = match case {
            Case::SpareFreeRow
            | Case::ProtectedAnchorRefused
            | Case::AgedAnchorReaped
            | Case::NonRootEndpointEvicted => {
                // Row 0 is 128 tokens: at age 3, cost = 128/4 = 32 > 16 (refused);
                // after aging 8 epochs (age 11), cost = 128/12 = 10 <= 16 (reaped).
                s.request_mut(h).unwrap().consumed_tokens = 128 + 16;
                let row = s.allocate_terminal_capture(h).unwrap();
                s.request_mut(h).unwrap().terminal_snapshot = row;
                row
            }
            Case::LargeGainEvictsAnchor => {
                s.request_mut(h).unwrap().consumed_tokens = 128 + 64;
                let row = s.allocate_terminal_capture(h).unwrap();
                s.request_mut(h).unwrap().terminal_snapshot = row;
                row
            }
            Case::EarlyFinish
            | Case::EarlyFinishProtectedAnchorRefused
            | Case::Preempt
            | Case::PreemptProtectedAnchorRefused => {
                let gain = if matches!(
                    case,
                    Case::EarlyFinishProtectedAnchorRefused | Case::PreemptProtectedAnchorRefused
                ) {
                    16
                } else {
                    32
                };
                let req = s.request_mut(h).unwrap();
                req.phase = RequestPhase::Decode;
                req.consumed_tokens = 128 + gain;
                req.scheduled_consumed = 128 + gain;
                let prompt_page = req.reserved_pages.pop().unwrap();
                req.private_pages.push(prompt_page);
                if matches!(case, Case::Preempt | Case::PreemptProtectedAnchorRefused) {
                    s.preempt_newest().unwrap();
                } else {
                    s.finish_early(h, false).unwrap();
                }
                s.request(h).unwrap().terminal_snapshot
            }
        };

        let expect_skip = matches!(
            case,
            Case::ProtectedAnchorRefused
                | Case::EarlyFinishProtectedAnchorRefused
                | Case::PreemptProtectedAnchorRefused
        );
        let expect_evict = !matches!(case, Case::SpareFreeRow) && !expect_skip;
        assert_eq!(
            row.is_none(),
            expect_skip,
            "short terminal endpoint must not evict a larger protected anchor leaf"
        );
        assert_eq!(s.stats().checkpoint_skip_storage, u64::from(expect_skip));
        assert_eq!(s.take_evictions().len(), usize::from(expect_evict));

        let after = observation.project(&s);
        if let Some(id) = row {
            assert!(!s.free_snapshots.contains(&id));
            let start = 4 + 4 * id.0 as usize;
            assert_eq!(after[start], 2, "reserved row must project as Armed");
            assert_eq!(after[start + 1], h.slot as u64 + 1);
        }
        edge(
            before,
            [
                if expect_evict { 19 } else { 18 },
                h.slot as u64 + 1,
                row.map_or(0, |id| id.0 as u64 + 1),
            ],
            after,
        );
    }
}

#[test]
fn deferred_prefill_reservations_match_lifecycle_model() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let mut s = tests::scheduler(2, 64, 3);
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    s.terminal_prefill_graphs(&[512]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    for &capacity in &[64usize, 128, 256, 512] {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("prefill-{capacity}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 100 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: (capacity as u64 / 64 + 1) * 1_000_000,
            input_bindings: vec![],
        });
    }
    graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "terminal-prefill-512".into(),
        kind: GraphKind::TerminalPrefill,
        sampling_mode: SamplingMode::General,
        draft_tokens: 0,
        handle: 612,
        batch_capacity: 1,
        token_capacity: 512,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        estimated_duration_ns: 12_000_000,
        input_bindings: vec![],
    });
    for g in &mut graphs {
        if g.kind == GraphKind::Snapshot {
            g.estimated_duration_ns = 10_000_000;
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.costs = tests::measured_costs(&graphs);

    let handle = s
        .admit(RequestSpec {
            prompt: vec![3; 1024],
            message_boundaries: vec![768, 1024],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    s.commit(&init, Fence(1)).unwrap();
    let records = complete_records(&s, &init, Fence(1));
    s.complete(Fence(1), &records, Default::default()).unwrap();

    let mut observation = Observation {
        origin: 1,
        owners: [0; 3],
        uses: [0; 3],
        published: vec![],
    };
    let req_id = handle.slot as u64 + 1;
    let mut before = observation.project(&s);

    // Chunk 0: non-terminal Prefill(512) sets deferred_prefill without arming any capture.
    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.token_capacity, first.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    s.commit(&first, Fence(2)).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    assert!(s.request(handle).unwrap().checkpoint_capture.is_none());
    let mut after = observation.project(&s);
    edge(before, [20, req_id, 0], after);
    before = after;

    let records = complete_records(&s, &first, Fence(2));
    s.complete(Fence(2), &records, Default::default()).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    after = observation.project(&s);
    edge(before, [5, 0, 0], after);
    before = after;

    // Make Snapshot cheap so both terminal capture and the 768 boundary cut fit the work budget.
    for g in &mut graphs {
        if g.kind == GraphKind::Snapshot {
            g.estimated_duration_ns = 100_000;
        }
    }
    s.costs = tests::measured_costs(&graphs);

    // Terminal capture allocation while deferred_prefill is set must still be refused even when
    // Snapshot is cheap and spare snapshot rows are free.
    assert!(
        s.allocate_terminal_capture(handle).unwrap().is_none(),
        "deferred prefill must refuse terminal capture"
    );
    after = observation.project(&s);
    edge(before, [18, req_id, 0], after);
    before = after;

    // Because deferred_prefill is set, the 256-token cut at 768 must run TerminalPrefill(512),
    // arming the boundary capture and clearing deferred_prefill upon completion before Snapshot.
    let second = s.plan().unwrap();
    assert_eq!(
        (second.kind, second.token_capacity, second.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 512, 256),
        "deferred prefill must schedule TerminalPrefill before capturing a boundary checkpoint"
    );
    s.commit(&second, Fence(3)).unwrap();
    let snapshot = s
        .request(handle)
        .unwrap()
        .checkpoint_capture
        .unwrap()
        .snapshot;
    let row = snapshot.0 as u64 + 1;
    after = observation.project(&s);
    edge(before, [21, req_id, row], after);
    before = after;

    let records = complete_records(&s, &second, Fence(3));
    s.complete(Fence(3), &records, Default::default()).unwrap();
    assert!(!s.request(handle).unwrap().deferred_prefill);
    assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Snapshot);
    after = observation.project(&s);
    edge(before, [22, req_id, 0], after);
    before = after;

    let copy = s.plan().unwrap();
    assert_eq!(copy.kind, GraphKind::Snapshot);
    s.commit(&copy, Fence(4)).unwrap();
    after = observation.project(&s);
    edge(before, [4, req_id, row], after);
    before = after;

    let records = complete_records(&s, &copy, Fence(4));
    s.complete(Fence(4), &records, Default::default()).unwrap();
    after = observation.project(&s);
    edge(before, [14, req_id, row], after);
    assert!(s.cache.checkpoint(observation.published[0].0).is_ok());
}

#[test]
fn chained_deferred_prefill_tail_reservations_match_lifecycle_model() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let mut s = tests::scheduler(2, 64, 3);
    s.prefill_graphs(&[512]).unwrap();
    s.terminal_prefill_graphs(&[512]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "prefill-512".into(),
        kind: GraphKind::Prefill,
        sampling_mode: SamplingMode::General,
        draft_tokens: 0,
        handle: 611,
        batch_capacity: 1,
        token_capacity: 512,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        estimated_duration_ns: 9_000_000,
        input_bindings: vec![],
    });
    graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "terminal-prefill-512".into(),
        kind: GraphKind::TerminalPrefill,
        sampling_mode: SamplingMode::General,
        draft_tokens: 0,
        handle: 612,
        batch_capacity: 1,
        token_capacity: 512,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        estimated_duration_ns: 12_000_000,
        input_bindings: vec![],
    });
    for g in &mut graphs {
        if g.kind == GraphKind::Snapshot {
            g.estimated_duration_ns = 100_000;
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.costs = tests::measured_costs(&graphs);

    let handle = s
        .admit(RequestSpec {
            prompt: vec![7; 768],
            message_boundaries: vec![768],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    s.commit(&init, Fence(1)).unwrap();
    let records = complete_records(&s, &init, Fence(1));
    s.complete(Fence(1), &records, Default::default()).unwrap();

    let mut observation = Observation {
        origin: 1,
        owners: [0; 3],
        uses: [0; 3],
        published: vec![],
    };
    let req_id = handle.slot as u64 + 1;
    let mut before = observation.project(&s);

    // Chunk 0: non-terminal Prefill(512) sets deferred_prefill (Fence(2)).
    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.token_capacity, first.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    s.commit(&first, Fence(2)).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    let mut after = observation.project(&s);
    edge(before, [20, req_id, 0], after);
    before = after;

    // Chunk 1: TerminalPrefill(512, 256 tokens) chains behind in-flight Chunk 0, arming the
    // prompt checkpoint capture at Fence(3) while Fence(2) is still in flight.
    let second = s
        .plan()
        .expect("TerminalPrefill tail must chain behind non-feedback Prefill");
    assert_eq!(
        (second.kind, second.token_capacity, second.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 512, 256)
    );
    assert!(s.plan_requires_feedback(&second));
    assert!(!s.plan_requires_empty_queue(&second));
    s.commit(&second, Fence(3)).unwrap();
    let capture = s
        .request(handle)
        .unwrap()
        .checkpoint_capture
        .expect("chained TerminalPrefill must arm boundary capture");
    assert_eq!(capture.fence, Fence(3));
    let snapshot = capture.snapshot;
    let row = snapshot.0 as u64 + 1;
    after = observation.project(&s);
    edge(before, [21, req_id, row], after);
    before = after;

    // Completing Chunk 0 (Fence(2)) must NOT discard or free Fence(3)'s armed capture.
    let records = complete_records(&s, &first, Fence(2));
    s.complete(Fence(2), &records, Default::default()).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    assert_eq!(
        s.request(handle).unwrap().checkpoint_capture.map(|c| (c.snapshot, c.fence)),
        Some((snapshot, Fence(3))),
        "armed checkpoint capture must survive predecessor completion"
    );
    assert!(!s.free_snapshots.contains(&snapshot));
    after = observation.project(&s);
    edge(before, [5, 0, 0], after);
    before = after;

    // Completing Chunk 1 (Fence(3)) clears deferred_prefill and enters Snapshot.
    let records = complete_records(&s, &second, Fence(3));
    s.complete(Fence(3), &records, Default::default()).unwrap();
    assert!(!s.request(handle).unwrap().deferred_prefill);
    assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Snapshot);
    after = observation.project(&s);
    edge(before, [22, req_id, 0], after);
    before = after;

    let copy = s.plan().unwrap();
    assert_eq!(copy.kind, GraphKind::Snapshot);
    s.commit(&copy, Fence(4)).unwrap();
    after = observation.project(&s);
    edge(before, [4, req_id, row], after);
    before = after;

    let records = complete_records(&s, &copy, Fence(4));
    s.complete(Fence(4), &records, Default::default()).unwrap();
    after = observation.project(&s);
    edge(before, [14, req_id, row], after);
    assert!(s.cache.checkpoint(observation.published[0].0).is_ok());
}
