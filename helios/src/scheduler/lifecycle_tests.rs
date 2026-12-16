/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::HashSet;

type Projection = [u64; 18];
type Action = [u64; 3];

const MAX_SUBMISSIONS: u64 = 4;
const MAX_DEPTH: usize = 12;

struct Fixture {
    scheduler: RequestScheduler,
    fence_origin: u64,
    last_plan: Option<ScheduledPlan>,
}

fn request_spec(slot: usize, generation: u64) -> RequestSpec {
    let mut spec = tests::spec(63, 32);
    spec.prompt[0] = 100 + slot as u32 + generation as u32 * 10;
    spec
}

fn completion_records(scheduler: &RequestScheduler, fence: Fence) -> Vec<CompletionRecord> {
    let submission = scheduler.submissions[&fence].text_step();
    let mut records = vec![CompletionRecord::default(); 2];
    for (row, lane) in submission.lanes.iter().enumerate() {
        let Ok(request) = scheduler.request(lane.request) else {
            continue;
        };
        let kind = submission.lane_kind(row);
        let transfer = matches!(
            kind,
            GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
        );
        assert!(!matches!(
            kind,
            GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision
        ));
        let consumed = if transfer {
            request.consumed_tokens
        } else {
            lane.start_position + lane.tokens as u64
        };
        let emits = !transfer && (!kind.is_prefill() || consumed >= request.prompt_tokens as u64);
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            status: 1,
            consumed_tokens: consumed as i64,
            generated_tokens: i64::from(request.generated_tokens) + i64::from(emits),
            token_id: if emits { 99 } else { -1 },
            ..Default::default()
        };
    }
    records
}

impl Fixture {
    fn new_packed_prefill() -> Self {
        use crate::execution::{GraphDescriptor, SamplingMode};

        let mut scheduler = tests::scheduler(2, 64, 16);
        scheduler.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        scheduler
            .terminal_prefill_graphs(&[64, 128, 256, 512])
            .unwrap();
        scheduler
            .packed_prefill_graphs(&[
                (GraphKind::Prefill, 2, 256, 512),
                (GraphKind::TerminalPrefill, 2, 256, 512),
            ])
            .unwrap();
        let mut graphs = tests::duration_graphs(2);
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
            for cap in [64usize, 128, 256, 512] {
                if !graphs.iter().any(|g| {
                    g.kind == kind
                        && g.batch_capacity == 1
                        && g.token_capacity == cap
                        && g.packed_token_capacity == 0
                }) {
                    graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                        name: format!("{kind:?}-1-{cap}"),
                        kind,
                        sampling_mode: SamplingMode::General,
                        handle: 1,
                        batch_capacity: 1,
                        token_capacity: cap,
                        prefill_capacity: 0,
                        packed_token_capacity: 0,
                        draft_tokens: 0,
                        confidence_width: 0,
                        estimated_duration_ns: 0,
                        input_bindings: vec![],
                        tuned_bindings: vec![],
                    });
                }
            }
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("{kind:?}-2-256-512"),
                kind,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 2,
                token_capacity: 256,
                prefill_capacity: 0,
                packed_token_capacity: 512,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
            for cap in [64usize, 128, 256, 512] {
                let solo = ScheduledStep {
                    draft_tokens: 0,
                    kind,
                    batch_capacity: 1,
                    token_capacity: cap,
                    packed_token_capacity: 0,
                    mixed: None,
                    lanes: vec![],
                    requires_feedback: kind == GraphKind::TerminalPrefill,
                };
                scheduler
                    .costs
                    .set_measured(&solo, (cap as u64 / 64) * 5_000_000);
            }
            let packed = ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: 2,
                token_capacity: 256,
                packed_token_capacity: 512,
                mixed: None,
                lanes: vec![],
                requires_feedback: kind == GraphKind::TerminalPrefill,
            };
            // Non-terminal packed Prefill skips LM head / sampling and is faster than TerminalPrefill.
            let packed_ns = if kind == GraphKind::Prefill {
                20_000_000
            } else {
                25_000_000
            };
            scheduler.costs.set_measured(&packed, packed_ns);
        }
        // 768-token prompts exceed the 512-token single-chunk solo limit so step 1 uses
        // pipelined non-terminal packed Prefill (barrier = 0) and subsequent steps exercise
        // feedback-exclusive packed TerminalPrefill (barrier = 1).
        for slot in 0..2 {
            let mut spec = tests::spec(768, 32);
            spec.prompt[0] = 200 + slot as u32;
            assert_eq!(scheduler.admit(spec).unwrap().slot as usize, slot);
        }
        for _ in 0..8 {
            if scheduler
                .slots
                .iter()
                .all(|slot| slot.request.as_ref().unwrap().phase == RequestPhase::Prefill)
            {
                let fence_origin = scheduler.submitted.0;
                assert_eq!(scheduler.completed.0, fence_origin);
                return Self {
                    scheduler,
                    fence_origin,
                    last_plan: None,
                };
            }
            let plan = scheduler
                .plan()
                .expect("packed-prefill warmup must complete Init");
            let fence = Fence(scheduler.submitted.0 + 1);
            scheduler.commit(&plan, fence).unwrap();
            let records = completion_records(&scheduler, fence);
            scheduler
                .complete(fence, &records, Default::default())
                .unwrap();
        }
        panic!("packed-prefill warmup did not reach two prefill requests");
    }

    fn new() -> Self {
        let mut scheduler = tests::scheduler(2, 64, 16);
        for slot in 0..2 {
            assert_eq!(
                scheduler.admit(request_spec(slot, 1)).unwrap().slot as usize,
                slot
            );
        }
        for _ in 0..16 {
            if scheduler
                .slots
                .iter()
                .all(|slot| slot.request.as_ref().unwrap().phase == RequestPhase::Decode)
            {
                let fence_origin = scheduler.submitted.0;
                assert_eq!(scheduler.completed.0, fence_origin);
                return Self {
                    scheduler,
                    fence_origin,
                    last_plan: None,
                };
            }
            let plan = scheduler
                .plan()
                .expect("warmup must reach decode through real scheduler plans");
            let fence = Fence(scheduler.submitted.0 + 1);
            scheduler.commit(&plan, fence).unwrap();
            let records = completion_records(&scheduler, fence);
            scheduler
                .complete(fence, &records, Default::default())
                .unwrap();
        }
        panic!("scheduler warmup did not reach two decode requests");
    }

    fn logical_fence(&self, fence: Fence) -> u64 {
        fence.0.saturating_sub(self.fence_origin)
    }

    fn projection(&self) -> Projection {
        let s = &self.scheduler;
        let mut result = [0; 18];
        result[0] = self.logical_fence(s.submitted);
        result[1] = self.logical_fence(s.completed);
        for (index, slot) in s.slots.iter().enumerate() {
            result[2 + index] = if slot.request.is_some() {
                1
            } else if slot.retiring {
                2
            } else {
                0
            };
            result[4 + index] = slot.generation;
            result[6 + index] = slot
                .request
                .as_ref()
                .map(|request| request.last_use)
                .or_else(|| {
                    s.retired
                        .iter()
                        .find(|retired| retired.slot == index)
                        .map(|retired| retired.through)
                })
                .map_or(0, |fence| self.logical_fence(fence));
            result[14 + index] = u64::from(
                slot.request
                    .as_ref()
                    .is_some_and(|request| request.grammar_constrained),
            );
        }
        for (index, (fence, submission)) in s.submissions.iter().enumerate() {
            let step = submission.text_step();
            assert!(index < 2);
            result[8 + index] = self.logical_fence(*fence);
            result[10 + index] = step
                .lanes
                .iter()
                .fold(0, |mask, lane| mask | (1 << lane.request.slot));
            result[12 + index] = u64::from(submission.blocks_following);
            result[16 + index] = u64::from(matches!(
                step.kind,
                GraphKind::Prefill | GraphKind::TerminalPrefill
            ));
        }
        result
    }

    fn state_key(&self) -> String {
        let s = &self.scheduler;
        let live = s
            .slots
            .iter()
            .map(|slot| {
                slot.request.as_ref().map(|request| {
                    (
                        request.handle,
                        request.phase,
                        request.epoch,
                        request.consumed_tokens,
                        request.generated_tokens,
                        request.scheduled_consumed,
                        request.pending,
                        request.grammar_constrained,
                        (
                            request.private_pages.clone(),
                            request.reserved_pages.clone(),
                            request.terminal_snapshot,
                            request.prompt_snapshot,
                            request.anchor_guard,
                            request.checkpoint_capture,
                            request.checkpoint_copy_ns,
                            request.checkpoint_accounting(),
                            request.prefix,
                            request.admission_order,
                        ),
                    )
                })
            })
            .collect::<Vec<_>>();
        let submitted = s
            .submissions
            .iter()
            .map(|(fence, submission)| (*fence, submission.text_step()))
            .collect::<Vec<_>>();
        let retired = s
            .retired
            .iter()
            .map(|retired| {
                (
                    retired.slot,
                    retired.through,
                    &retired.pages,
                    retired.snapshots,
                )
            })
            .collect::<Vec<_>>();
        format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
            self.projection(),
            live,
            submitted,
            retired,
            s.stats(),
            s.free_pages,
            s.free_snapshots
        )
    }

    fn assert_ownership(&self) {
        let s = &self.scheduler;
        for (fence, submission) in &s.submissions {
            for lane in &submission.text_step().lanes {
                let slot = &s.slots[lane.request.slot as usize];
                assert_eq!(
                    slot.generation, lane.request.generation,
                    "queued request generation was reused before completion"
                );
                assert!(
                    slot.request
                        .as_ref()
                        .is_some_and(|request| request.handle == lane.request)
                        || s.retired.iter().any(|retired| {
                            retired.slot == lane.request.slot as usize && retired.through >= *fence
                        }),
                    "queued request lost ownership before completion"
                );
            }
        }
        let mut pages = s.free_pages.iter().copied().collect::<HashSet<_>>();
        let mut snapshots = s.free_snapshots.iter().copied().collect::<HashSet<_>>();
        for (index, slot) in s.slots.iter().enumerate() {
            assert!(!(slot.retiring && slot.request.is_some()));
            assert_eq!(
                slot.retiring,
                s.retired.iter().any(|retired| retired.slot == index)
            );
            if let Some(request) = &slot.request {
                assert_eq!(request.handle.generation, slot.generation);
                assert_eq!(
                    request.pending,
                    s.submissions
                        .values()
                        .filter(|submission| submission
                            .text_step()
                            .lanes
                            .iter()
                            .any(|lane| lane.request == request.handle))
                        .count()
                );
                for page in request.private_pages.iter().chain(&request.reserved_pages) {
                    assert!(
                        pages.insert(*page),
                        "live private page aliases free or owned storage"
                    );
                }
                for snapshot in [
                    request.anchor_guard,
                    request.terminal_snapshot,
                    request.message_snapshot,
                    request.prompt_snapshot,
                    request.window_snapshot,
                    request.checkpoint_capture.map(|capture| capture.snapshot),
                ]
                .into_iter()
                .flatten()
                {
                    assert!(
                        snapshots.insert(snapshot),
                        "live snapshot aliases free or owned storage"
                    );
                }
            }
        }
        for retired in &s.retired {
            assert!(
                retired.through > s.completed,
                "completed retirement still reserves a slot"
            );
            for page in &retired.pages {
                assert!(
                    pages.insert(*page),
                    "retired page became reusable before its fence"
                );
            }
            for snapshot in retired.snapshots.into_iter().flatten() {
                assert!(
                    snapshots.insert(snapshot),
                    "retired snapshot became reusable before its fence"
                );
            }
        }
    }

    fn actions(&self) -> Vec<Action> {
        let s = &self.scheduler;
        let mut actions = vec![[5, 0, 0]];
        if let Some(slot) = s
            .slots
            .iter()
            .position(|slot| slot.request.is_none() && !slot.retiring)
            && s.slots[slot].generation < 2
        {
            actions.push([1, slot as u64, 0]);
        }
        if self.projection()[0] < MAX_SUBMISSIONS
            && let Some(plan) = s.plan()
        {
            actions.push([
                2,
                plan.lanes
                    .iter()
                    .fold(0, |mask, lane| mask | (1 << lane.request.slot)),
                u64::from(s.plan_requires_feedback(&plan))
                    + 2 * u64::from(matches!(
                        plan.kind,
                        GraphKind::Prefill | GraphKind::TerminalPrefill
                    )),
            ]);
        }
        if !s.submissions.is_empty() {
            actions.push([3, 0, 0]);
        }
        for (index, slot) in s.slots.iter().enumerate() {
            if let Some(request) = &slot.request {
                actions.push([4, index as u64, 0]);
                if index == 0 {
                    if request.pending == 0
                        && request.phase == RequestPhase::Decode
                        && request.terminal_snapshot.is_none()
                    {
                        actions.push([8, 0, 0]);
                    }
                    if request.pending == 0
                        && request.phase == RequestPhase::Decode
                        && (!request.grammar_constrained || s.completed.0 > self.fence_origin)
                    {
                        actions.push([9, 0, 0]);
                    }
                }
            }
        }
        if s.slots
            .iter()
            .any(|slot| slot.request.is_some() || slot.retiring)
            || !s.submissions.is_empty()
        {
            actions.push([6, 0, 0]);
        }
        actions
    }

    fn apply(&mut self, action: Action) {
        let before = self.state_key();
        let s = &mut self.scheduler;
        match action[0] {
            1 => {
                let slot = action[1] as usize;
                let handle = s
                    .admit(request_spec(slot, s.slots[slot].generation + 1))
                    .unwrap();
                assert_eq!(handle.slot as usize, slot);
            }
            2 => {
                let plan = s.plan().unwrap();
                assert_eq!(
                    action[1],
                    plan.lanes
                        .iter()
                        .fold(0, |mask, lane| mask | (1 << lane.request.slot))
                );
                assert_eq!(
                    action[2],
                    u64::from(s.plan_requires_feedback(&plan))
                        + 2 * u64::from(matches!(
                            plan.kind,
                            GraphKind::Prefill | GraphKind::TerminalPrefill
                        ))
                );
                s.commit(&plan, Fence(s.submitted.0 + 1)).unwrap();
                self.last_plan = Some(plan);
            }
            3 => {
                let fence = *s.submissions.first_key_value().unwrap().0;
                let records = completion_records(s, fence);
                let protected = s
                    .retired
                    .iter()
                    .filter(|retired| retired.through > fence)
                    .map(|retired| {
                        (
                            retired.slot,
                            retired.through,
                            retired.pages.clone(),
                            retired.snapshots,
                        )
                    })
                    .collect::<Vec<_>>();
                s.complete(fence, &records, Default::default()).unwrap();
                for (slot, through, pages, snapshots) in protected {
                    let retired = s
                        .retired
                        .iter()
                        .find(|retired| retired.slot == slot)
                        .expect(
                            "first completion released a slot still referenced by a later frame",
                        );
                    assert_eq!(
                        (retired.through, &retired.pages, retired.snapshots),
                        (through, &pages, snapshots)
                    );
                    assert!(
                        pages.iter().all(|page| !s.free_pages.contains(page)),
                        "first completion released pages referenced by a later frame"
                    );
                    assert!(
                        snapshots
                            .into_iter()
                            .flatten()
                            .all(|snapshot| !s.free_snapshots.contains(&snapshot)),
                        "first completion released snapshots referenced by a later frame"
                    );
                }
            }
            4 => {
                let slot = action[1] as usize;
                let request = s.slots[slot].request.as_ref().unwrap();
                let handle = request.handle;
                let through = request.last_use;
                let pages = request
                    .private_pages
                    .iter()
                    .chain(&request.reserved_pages)
                    .copied()
                    .collect::<Vec<_>>();
                let snapshots = [
                    request.terminal_snapshot,
                    request.message_snapshot,
                    request.prompt_snapshot,
                    request.window_snapshot,
                    request.checkpoint_capture.map(|capture| capture.snapshot),
                ];
                s.cancel(handle).unwrap();
                if through > s.completed {
                    let retired = s
                        .retired
                        .iter()
                        .find(|retired| retired.slot == slot)
                        .expect("cancel released a slot referenced by queued work");
                    assert_eq!(
                        retired.through, through,
                        "cancel shortened the last-use fence"
                    );
                    assert_eq!(retired.pages, pages, "cancel lost private page ownership");
                    assert_eq!(
                        retired.snapshots, snapshots,
                        "cancel lost snapshot ownership"
                    );
                    assert!(
                        pages.iter().all(|page| !s.free_pages.contains(page)),
                        "cancel released pages referenced by queued work"
                    );
                    assert!(
                        snapshots
                            .into_iter()
                            .flatten()
                            .all(|snapshot| !s.free_snapshots.contains(&snapshot)),
                        "cancel released snapshots referenced by queued work"
                    );
                }
            }
            5 => {
                assert!(
                    s.release_after_shutdown(&Shutdown {
                        drained: false,
                        error: Some("uncertain stream drain".into())
                    })
                    .is_err(),
                    "unconfirmed drain accepted resource release"
                );
                assert_eq!(
                    self.state_key(),
                    before,
                    "unconfirmed drain released ownership"
                );
            }
            6 => {
                let mut pages = Vec::new();
                let mut snapshots = Vec::new();
                for request in s.slots.iter().filter_map(|slot| slot.request.as_ref()) {
                    pages.extend(
                        request
                            .private_pages
                            .iter()
                            .chain(&request.reserved_pages)
                            .copied(),
                    );
                    snapshots.extend(
                        [
                            request.terminal_snapshot,
                            request.message_snapshot,
                            request.prompt_snapshot,
                            request.window_snapshot,
                            request.checkpoint_capture.map(|capture| capture.snapshot),
                            request.anchor_guard,
                        ]
                        .into_iter()
                        .flatten(),
                    );
                }
                for retired in &s.retired {
                    pages.extend(retired.pages.iter().copied());
                    snapshots.extend(retired.snapshots.into_iter().flatten());
                }
                s.release_after_shutdown(&Shutdown {
                    drained: true,
                    error: Some("executor failure after drain".into()),
                })
                .unwrap();
                assert!(
                    pages.iter().all(|page| s.free_pages.contains(page)),
                    "confirmed drain lost private pages"
                );
                assert!(
                    snapshots
                        .iter()
                        .all(|snapshot| s.free_snapshots.contains(snapshot)),
                    "confirmed drain lost private snapshots"
                );
            }
            8 => {
                let slot = action[1] as usize;
                let handle = s.slots[slot].request.as_ref().unwrap().handle;
                s.finish_for_park(handle).unwrap();
                assert!(matches!(
                    s.request(handle).unwrap().phase,
                    RequestPhase::Snapshot | RequestPhase::Finishing
                ));
            }
            9 => {
                let slot = action[1] as usize;
                let handle = s.slots[slot].request.as_ref().unwrap().handle;
                let target = !s.request(handle).unwrap().grammar_constrained;
                s.set_grammar_constrained(handle, target).unwrap();
                assert_eq!(s.request(handle).unwrap().grammar_constrained, target);
            }
            _ => unreachable!(),
        }
        self.assert_ownership();
    }
}

#[derive(Default, Debug)]
struct Coverage {
    two_pending: bool,
    cancel_two_pending: bool,
    first_completion_retains_slot: bool,
    stale_handle: bool,
    stale_plan: bool,
    reused_generation_plan: bool,
    stale_completion: bool,
    partially_valid_completion: bool,
    duplicate_completion: bool,
    out_of_order: bool,
    uncertain_drain: bool,
    feedback_barrier: bool,
    full_window_rejection: bool,
    feedback_rejection: bool,
    finished_for_park: bool,
    toggled_grammar: bool,
    toggled_grammar_off: bool,
    grammar_feedback_barrier: bool,
    rejected_toggle_pending: bool,
    rejected_finish_pending: bool,
}

fn check_rejections(fixture: &mut Fixture, coverage: &mut Coverage) {
    let before = fixture.state_key();
    let s = &mut fixture.scheduler;
    if let Some(plan) = &fixture.last_plan {
        let full = s.submissions.len() == 2;
        let feedback = s
            .submissions
            .values()
            .any(|submission| submission.blocks_following);
        if full || feedback {
            let error = s
                .commit(plan, Fence(s.submitted.0 + 1))
                .expect_err("commit accepted work beyond the window or feedback barrier");
            assert_eq!(
                error.to_string(),
                "submission window or feedback barrier is full",
                "commit bypassed the submission window or feedback barrier"
            );
            coverage.full_window_rejection |= full;
            coverage.feedback_rejection |= feedback;
        }
    }
    if s.submissions.len() == 2 {
        coverage.two_pending = true;
        let fence = *s.submissions.last_key_value().unwrap().0;
        let records = completion_records(s, fence);
        assert!(
            s.complete(fence, &records, Default::default()).is_err(),
            "out-of-order completion accepted"
        );
        coverage.out_of_order = true;
    }
    if let Some((fence, _)) = s.submissions.first_key_value() {
        let fence = *fence;
        let mut records = completion_records(s, fence);
        coverage.partially_valid_completion |=
            records.iter().filter(|record| record.status != 0).count() > 1;
        if let Some(record) = records.iter_mut().rfind(|record| record.status != 0) {
            record.generation += 1;
            assert!(
                s.complete(fence, &records, Default::default()).is_err(),
                "stale generation completion accepted"
            );
            coverage.stale_completion = true;
        }
    }
    if s.completed.0 > fixture.fence_origin {
        assert!(
            s.complete(
                s.completed,
                &[CompletionRecord::default(), CompletionRecord::default()],
                Default::default()
            )
            .is_err(),
            "duplicate completion accepted"
        );
        coverage.duplicate_completion = true;
    }
    let stale_handles = s
        .slots
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.generation > 1)
        .map(|(index, slot)| RequestHandle {
            slot: index as u32,
            generation: slot.generation - 1,
        })
        .collect::<Vec<_>>();
    for stale in stale_handles {
        assert!(
            s.request(stale).is_err(),
            "reused slot accepted an old request handle"
        );
        assert!(
            s.cancel(stale).is_err(),
            "old request handle cancelled a reused slot"
        );
        coverage.stale_handle = true;
    }
    let live_slots = s
        .slots
        .iter()
        .filter_map(|slot| {
            slot.request.as_ref().map(|request| {
                (
                    request.handle,
                    request.pending,
                    request.grammar_constrained,
                    request.phase,
                )
            })
        })
        .collect::<Vec<_>>();
    for (handle, pending, grammar_constrained, phase) in live_slots {
        if pending > 0 {
            assert!(
                s.set_grammar_constrained(handle, !grammar_constrained)
                    .is_err(),
                "set_grammar_constrained accepted a request with pending GPU work"
            );
            assert!(
                s.finish_for_park(handle).is_err(),
                "finish_for_park accepted a request with pending GPU work"
            );
            coverage.rejected_toggle_pending = true;
            coverage.rejected_finish_pending = true;
        }
        if phase == RequestPhase::Finishing {
            assert!(
                s.set_grammar_constrained(handle, !grammar_constrained)
                    .is_err(),
                "set_grammar_constrained accepted a finishing request"
            );
        }
    }
    assert_eq!(
        fixture.state_key(),
        before,
        "rejected completion mutated scheduler state"
    );
}

#[test]
fn scheduler_matches_lifecycle_model() {
    let mut pending = VecDeque::from([Vec::<Action>::new()]);
    let mut visited = HashSet::new();
    let mut edges = BTreeSet::new();
    let mut coverage = Coverage::default();
    let mut reused = Fixture::new();
    let stale_plan = reused.scheduler.plan().unwrap();
    let handle = stale_plan.lanes[0].request;
    reused.apply([4, u64::from(handle.slot), 0]);
    reused.apply([1, u64::from(handle.slot), 0]);
    let replacement = reused.scheduler.slots[handle.slot as usize]
        .request
        .as_ref()
        .unwrap()
        .handle;
    assert!(replacement.generation > handle.generation);
    let before = reused.state_key();
    assert!(
        reused
            .scheduler
            .commit(&stale_plan, Fence(reused.scheduler.submitted.0 + 1))
            .is_err(),
        "old generation execution plan accepted after slot reuse"
    );
    assert_eq!(
        reused.state_key(),
        before,
        "stale plan changed a reused slot"
    );
    coverage.reused_generation_plan = true;
    while let Some(path) = pending.pop_front() {
        let mut fixture = Fixture::new();
        for action in &path {
            fixture.apply(*action);
        }
        if !visited.insert(fixture.state_key()) {
            continue;
        }
        fixture.assert_ownership();
        check_rejections(&mut fixture, &mut coverage);
        if path.len() == MAX_DEPTH {
            continue;
        }
        let before = fixture.projection();
        for action in fixture.actions() {
            let mut candidate = Fixture::new();
            for previous in &path {
                candidate.apply(*previous);
            }
            let stale_plan = (action[0] == 4)
                .then(|| candidate.scheduler.plan())
                .flatten()
                .filter(|plan| {
                    plan.lanes
                        .iter()
                        .any(|lane| u64::from(lane.request.slot) == action[1])
                });
            if action[0] == 4 && candidate.scheduler.submissions.len() == 2 {
                coverage.cancel_two_pending = true;
            }
            candidate.apply(action);
            let after = candidate.projection();
            if let Some(plan) = stale_plan {
                let state = candidate.state_key();
                let fence = Fence(candidate.scheduler.submitted.0 + 1);
                assert!(
                    candidate.scheduler.commit(&plan, fence).is_err(),
                    "cancelled request plan accepted"
                );
                assert_eq!(candidate.state_key(), state);
                coverage.stale_plan = true;
            }
            if action[0] == 3 && before[2..4].contains(&2) && after[2..4].contains(&2) {
                coverage.first_completion_retains_slot = true;
            }
            coverage.uncertain_drain |= action[0] == 5 && before[8] != 0;
            coverage.feedback_barrier |= action[0] == 2 && (action[2] & 1) == 1;
            coverage.finished_for_park |= action[0] == 8;
            coverage.toggled_grammar |= action[0] == 9 && before[14 + action[1] as usize] == 0 && after[14 + action[1] as usize] == 1;
            coverage.toggled_grammar_off |= action[0] == 9 && before[14 + action[1] as usize] == 1 && after[14 + action[1] as usize] == 0;
            coverage.grammar_feedback_barrier |= action[0] == 2
                && (action[2] & 1) == 1
                && ((action[1] & 1 != 0 && before[14] == 1)
                    || (action[1] & 2 != 0 && before[15] == 1));
            edges.insert((before, action, after));
            let mut successor = path.clone();
            successor.push(action);
            pending.push_back(successor);
        }
    }
    assert!(
        coverage.two_pending
            && coverage.cancel_two_pending
            && coverage.first_completion_retains_slot,
        "missing deferred-retirement coverage: {coverage:?}"
    );
    assert!(
        coverage.stale_handle
            && coverage.stale_plan
            && coverage.reused_generation_plan
            && coverage.stale_completion
            && coverage.partially_valid_completion
            && coverage.duplicate_completion
            && coverage.out_of_order,
        "missing rejection coverage: {coverage:?}"
    );
    assert!(
        coverage.uncertain_drain
            && coverage.feedback_barrier
            && coverage.full_window_rejection
            && coverage.feedback_rejection,
        "missing drain or barrier coverage: {coverage:?}"
    );
    assert!(
        coverage.finished_for_park
            && coverage.toggled_grammar
            && coverage.toggled_grammar_off
            && coverage.grammar_feedback_barrier
            && coverage.rejected_toggle_pending
            && coverage.rejected_finish_pending,
        "missing grammar-toggle or park lifecycle coverage: {coverage:?}"
    );
    for (before, action, after) in &edges {
        println!("LIFECYCLE_EDGE [{before:?}, {action:?}, {after:?}]");
    }
    println!(
        "LIFECYCLE_COVERAGE states={} edges={} depth={MAX_DEPTH} {coverage:?}",
        visited.len(),
        edges.len()
    );
}

#[test]
fn packed_prefill_scheduler_matches_lifecycle_model() {
    const PACKED_MAX_DEPTH: usize = 7;
    let mut pending = VecDeque::from([Vec::<Action>::new()]);
    let mut visited = HashSet::new();
    let mut edges = BTreeSet::new();
    let mut coverage = Coverage::default();
    let mut packed_non_terminal = false;
    let mut packed_terminal = false;
    let mut chained_prefill_tail = false;
    let mut cancel_during_packed = false;
    let mut stale_packed_plan = false;

    while let Some(path) = pending.pop_front() {
        let mut fixture = Fixture::new_packed_prefill();
        for action in &path {
            fixture.apply(*action);
        }
        if !visited.insert(fixture.state_key()) {
            continue;
        }
        fixture.assert_ownership();
        check_rejections(&mut fixture, &mut coverage);
        if path.len() == PACKED_MAX_DEPTH {
            continue;
        }
        let before = fixture.projection();
        for action in fixture.actions() {
            let mut candidate = Fixture::new_packed_prefill();
            for previous in &path {
                candidate.apply(*previous);
            }
            let planned = (action[0] == 2 || action[0] == 4)
                .then(|| candidate.scheduler.plan())
                .flatten();
            if action[0] == 2
                && let Some(plan) = &planned
                && plan.batch_capacity >= 2
                && plan.lanes.len() >= 2
            {
                if plan.kind == GraphKind::Prefill && (action[2] & 1) == 0 {
                    packed_non_terminal = true;
                } else if plan.kind == GraphKind::TerminalPrefill && (action[2] & 1) == 1 {
                    packed_terminal = true;
                }
            }
            if action[0] == 2 && (action[2] & 1) == 1 && (action[2] >> 1) == 1 && before[8] != 0 {
                chained_prefill_tail = true;
            }
            if action[0] == 4
                && candidate.scheduler.submissions.values().any(|sub| {
                    let step = sub.text_step();
                    step.kind.is_prefill()
                        && step.batch_capacity >= 2
                        && step
                            .lanes
                            .iter()
                            .any(|lane| u64::from(lane.request.slot) == action[1])
                })
            {
                cancel_during_packed = true;
            }
            let stale_plan = (action[0] == 4)
                .then_some(planned)
                .flatten()
                .filter(|plan| {
                    plan.lanes
                        .iter()
                        .any(|lane| u64::from(lane.request.slot) == action[1])
                });
            candidate.apply(action);
            let after = candidate.projection();
            if let Some(plan) = stale_plan {
                let state = candidate.state_key();
                let fence = Fence(candidate.scheduler.submitted.0 + 1);
                assert!(
                    candidate.scheduler.commit(&plan, fence).is_err(),
                    "cancelled packed-prefill request plan accepted"
                );
                assert_eq!(candidate.state_key(), state);
                if plan.kind.is_prefill() && plan.batch_capacity >= 2 {
                    stale_packed_plan = true;
                }
            }
            edges.insert((before, action, after));
            let mut successor = path.clone();
            successor.push(action);
            pending.push_back(successor);
        }
    }
    assert!(
        packed_non_terminal
            && packed_terminal
            && chained_prefill_tail
            && cancel_during_packed
            && stale_packed_plan,
        "missing packed-prefill lifecycle coverage: non_terminal={packed_non_terminal} terminal={packed_terminal} chained_prefill_tail={chained_prefill_tail} cancel_during_packed={cancel_during_packed} stale_packed_plan={stale_packed_plan}"
    );
    for (before, action, after) in &edges {
        println!("LIFECYCLE_EDGE [{before:?}, {action:?}, {after:?}]");
    }
    println!(
        "PACKED_PREFILL_LIFECYCLE_COVERAGE states={} edges={} depth={PACKED_MAX_DEPTH}",
        visited.len(),
        edges.len()
    );
}

#[test]
fn prefill_tail_chaining_requires_prefill_predecessor() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let mut scheduler = tests::scheduler(2, 64, 8);
    scheduler.policy.decode_age_price = 0.0;
    scheduler.policy.terminal_age_price = 0.0;
    scheduler.prefill_graphs(&[64, 512]).unwrap();
    scheduler.terminal_prefill_graphs(&[64, 512]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    for cap in [64usize, 512] {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("terminal-prefill-1-{cap}"),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            handle: 900 + cap,
            batch_capacity: 1,
            token_capacity: cap,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 5_000_000,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    for (kind, batch, cap) in [
        (GraphKind::Decode, 1, 1),
        (GraphKind::Prefill, 1, 64),
        (GraphKind::TerminalPrefill, 1, 64),
    ] {
        let step = ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: kind == GraphKind::TerminalPrefill,
        };
        scheduler.costs.set_measured(&step, 5_000_000);
    }

    let prefill_handle = scheduler.admit(tests::spec(64, 32)).unwrap();
    let init = scheduler.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    let init_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&init, init_fence).unwrap();
    let init_records = completion_records(&scheduler, init_fence);
    scheduler
        .complete(init_fence, &init_records, Default::default())
        .unwrap();

    let tail_plan = scheduler.plan().unwrap();
    assert_eq!(tail_plan.kind, GraphKind::TerminalPrefill);
    assert!(scheduler.plan_requires_feedback(&tail_plan));

    // Hold slot 0 temporarily so slot 1 can warm up into Decode without altering slot 0's epoch.
    scheduler.slots[prefill_handle.slot as usize]
        .request
        .as_mut()
        .unwrap()
        .window_snapshot_ready = true;
    let decode_handle = scheduler.admit(tests::spec(16, 32)).unwrap();
    for _ in 0..8 {
        if scheduler.request(decode_handle).unwrap().phase == RequestPhase::Decode {
            break;
        }
        let step = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&step, fence).unwrap();
        let records = completion_records(&scheduler, fence);
        scheduler
            .complete(fence, &records, Default::default())
            .unwrap();
    }
    assert_eq!(
        scheduler.request(decode_handle).unwrap().phase,
        RequestPhase::Decode
    );
    let decode_plan = scheduler.plan().unwrap();
    assert_eq!(decode_plan.kind, GraphKind::Decode);
    assert!(!scheduler.plan_requires_feedback(&decode_plan));
    scheduler.slots[prefill_handle.slot as usize]
        .request
        .as_mut()
        .unwrap()
        .window_snapshot_ready = false;

    let decode_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&decode_plan, decode_fence).unwrap();
    assert!(
        scheduler.plan_requires_empty_queue(&tail_plan),
        "prefill tail must require empty queue behind in-flight Decode"
    );
    assert!(
        scheduler
            .commit(&tail_plan, Fence(scheduler.submitted.0 + 1))
            .is_err(),
        "prefill tail must not commit behind in-flight Decode"
    );
}
