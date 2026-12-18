/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

pub(super) fn measured_costs(graphs: &[crate::execution::GraphDescriptor]) -> cost::ActionCosts {
    let mut costs = cost::ActionCosts::prepared(graphs, 16).unwrap();
    for graph in graphs {
        costs.observe(
            &ScheduledStep { draft_tokens: graph.draft_tokens, packed_token_capacity: graph.packed_token_capacity,
                kind: graph.kind,
                batch_capacity: graph.batch_capacity,
                token_capacity: graph.token_capacity,
                mixed: (graph.kind == GraphKind::Mixed).then_some(MixedStep {
                    prefill_capacity: graph.prefill_capacity,
                    prefill_row: None,
                    speculative: true,
                }),
                lanes: vec![],
                requires_feedback: false,
            },
            crate::execution::ExecutionTiming {
                gpu_ns: [
                    Some(graph.estimated_duration_ns),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                ..Default::default()
            },
        );
    }
    costs
}

impl RequestScheduler {
    pub(crate) fn measured_graph_durations(
        &mut self,
        graphs: &[crate::execution::GraphDescriptor],
    ) -> Result<()> {
        self.graph_durations(graphs)?;
        self.costs = measured_costs(graphs);
        self.costs
            .advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        Ok(())
    }
}

#[test]
fn admission_and_completion_cover_configured_concurrency() {
    for active in [1, 3, 5, 9, 33, 64] {
        let mut scheduler = scheduler(active, 512, 128);
        let handles = (0..active)
            .map(|_| scheduler.admit(spec(65, 32)).unwrap())
            .collect::<Vec<_>>();
        assert!(scheduler.admit(spec(65, 32)).is_err());
        let step = scheduler.plan().unwrap();
        assert_eq!(step.kind, GraphKind::Init);
        assert_eq!(step.lanes.len(), active);
        let expected_batch = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64]
            .into_iter()
            .find(|&batch| batch >= active)
            .unwrap();
        assert_eq!(step.batch_capacity, expected_batch);
        scheduler.commit(&step, Fence(1)).unwrap();
        let mut records = vec![CompletionRecord::default(); active.next_power_of_two()];
        for handle in &handles {
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: 1,
                status: 1,
                token_id: -1,
                ..Default::default()
            };
        }
        assert!(
            scheduler
                .complete(Fence(1), &records[..active - 1], Default::default())
                .is_err()
        );
        scheduler
            .complete(Fence(1), &records, Default::default())
            .unwrap();
        for handle in handles {
            assert_eq!(
                scheduler.request(handle).unwrap().phase,
                RequestPhase::Prefill
            );
        }
    }
}

#[test]
fn verification_catalog_covers_all_prepared_concurrencies_through_64() {
    let batches = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64];
    let catalog = speculation::graph_catalog(&batches, &[1, 2, 3, 4], None, 64);
    assert_eq!(catalog.len(), batches.len());
    assert!(catalog.iter().all(|(_, widths)| widths == &[1, 2, 3, 4]));
    let fixed = speculation::graph_catalog(&batches, &[1, 2, 3, 4], Some(4), 64);
    assert_eq!(fixed.len(), batches.len());
    assert!(fixed.iter().all(|(_, widths)| widths == &[4]));
}

#[test]
fn tiered_online_kv_allocates_device_pages_before_spilling_into_host() {
    let mut s = scheduler(4, 16, 4);
    s.set_device_pages(6);
    assert_eq!(s.device_page_capacity(), 6);
    let initial = s.stats();
    assert_eq!(initial.free_pages, 16);
    assert_eq!(initial.free_device_pages, 6);
    assert_eq!(initial.free_host_pages, 10);

    // First request reserves 4 pages (193 + 1 tokens at 64 tok/page): all come from VRAM [0..6).
    let h1 = s.admit(spec(193, 1)).unwrap();
    let after_h1 = s.stats();
    assert_eq!(after_h1.free_device_pages, 2);
    assert_eq!(after_h1.free_host_pages, 10);
    assert!(
        s.request(h1)
            .unwrap()
            .pages()
            .chain(s.request(h1).unwrap().reserved_pages.iter().copied())
            .all(|p| p.0 < 6)
    );

    // Second request reserves 5 pages (257 + 1 tokens): takes remaining 2 device + 3 host VMM.
    let mut spec2 = spec(257, 1);
    spec2.prompt[0] = 999;
    let h2 = s.admit(spec2).unwrap();
    let after_h2 = s.stats();
    assert_eq!(after_h2.free_device_pages, 0);
    assert_eq!(after_h2.free_host_pages, 7);

    // Cancelling the first request returns its 4 device pages; the next request takes device first.
    s.cancel(h1).unwrap();
    let after_cancel = s.stats();
    assert_eq!(after_cancel.free_device_pages, 4);
    assert_eq!(after_cancel.free_host_pages, 7);

    let mut spec3 = spec(193, 1);
    spec3.prompt[0] = 888;
    let h3 = s.admit(spec3).unwrap();
    let after_h3 = s.stats();
    assert_eq!(after_h3.free_device_pages, 0);
    assert_eq!(after_h3.free_host_pages, 7);
    assert!(
        s.request(h3)
            .unwrap()
            .pages()
            .chain(s.request(h3).unwrap().reserved_pages.iter().copied())
            .all(|p| p.0 < 6)
    );
    s.cancel(h2).unwrap();
    s.cancel(h3).unwrap();
    let drained = s.stats();
    assert_eq!(drained.free_device_pages, 6);
    assert_eq!(drained.free_host_pages, 10);
}

#[test]
fn idle_checkpoint_device_demotion_frees_device_vram_and_preserves_prefix_lookup() {
    let mut s = scheduler(4, 16, 4);
    s.set_device_pages(6);
    // Alias snapshot slot 0 onto highest host VMM pages 14..16 so demotion must skip them.
    s.share_snapshot_pages(&[14..16, 12..14, 10..12, 8..10]).unwrap();

    // Admit a 192-token request (3 full pages at 64 tok/page), run init + prefill + snapshot
    // to publish a ready checkpoint occupying device VRAM pages [0, 1, 2].
    let h1 = s.admit(spec(192, 1)).unwrap();
    init(&mut s, 1);
    let prefill = s.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    s.commit(&prefill, Fence(2)).unwrap();
    let generated = s
        .complete(
            Fence(2),
            &records(h1, 2, 192, 1, 42, 1),
            Default::default(),
        )
        .unwrap();
    for token in generated {
        s.published_output(token.request, Fence(2)).unwrap();
    }
    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    s.commit(&snap, Fence(3)).unwrap();
    s.complete(
        Fence(3),
        &state_records(&s, &snap, 3),
        Default::default(),
    )
    .unwrap();
    assert!(s.finish(h1).unwrap().is_some());

    // Checkpoint is ready, unpinned, and holds device VRAM pages [0, 1, 2].
    assert_eq!(s.stats().free_device_pages, 3);
    assert!(s.cache().demotable_device_checkpoint_excluding(6, None).is_some());

    // Abort path with drained=true restores destination pages and unpins cleanly.
    let aborted = s.begin_device_demotion(2).unwrap().unwrap();
    assert_eq!(aborted.pairs.len(), 2);
    assert!(aborted.pairs.iter().all(|&(src, dst)| src.0 < 6 && dst.0 >= 6 && dst.0 < 14));
    s.abort_kv_migration(aborted, true).unwrap();
    assert_eq!(s.stats().free_device_pages, 3);
    assert_eq!(s.stats().device_pages_demoted, 0);

    // Demote all 3 device VRAM pages in 2-page + 1-page batches.
    let mut total_moved = 0usize;
    while let Some(plan) = s.begin_device_demotion(2).unwrap() {
        assert!(plan.pairs.iter().all(|&(src, dst)| src.0 < 6 && dst.0 >= 6));
        total_moved += s.commit_device_demotion(plan).unwrap();
    }
    assert_eq!(total_moved, 3);
    assert!(s.cache().demotable_device_checkpoint_excluding(6, None).is_none());
    assert_eq!(s.stats().free_device_pages, 6);
    assert_eq!(s.stats().device_pages_demoted, 3);

    // A new unrelated request now gets 100% device VRAM pages [0..3), while the original prefix
    // still hits the demoted checkpoint in host VMM.
    let mut other = spec(192, 1);
    other.prompt[0] = 777;
    let h2 = s.admit(other).unwrap();
    assert!(
        s.request(h2)
            .unwrap()
            .pages()
            .chain(s.request(h2).unwrap().reserved_pages.iter().copied())
            .all(|p| p.0 < 6)
    );
    s.cancel(h2).unwrap();

    // Prefix lookup on the original prompt still hits all 192 tokens on the remapped host pages.
    let h3 = s.admit(spec(193, 1)).unwrap();
    let req3 = s.request(h3).unwrap();
    assert_eq!(req3.prefix_tokens, 192);
    let prefix_pages: Vec<PageId> = req3.pages().take(3).collect();
    assert!(prefix_pages.iter().all(|p| p.0 >= 6));
    s.cancel(h3).unwrap();
}

#[test]
fn promote_on_hit_restores_host_checkpoint_to_device_and_excludes_hit_from_demotion() {
    let mut s = scheduler(4, 16, 4);
    s.set_device_pages(6);

    // Publish session A (256 tokens = 4 pages, all in device VRAM [0..4)).
    let a = s.admit(spec(256, 1)).unwrap();
    init(&mut s, 1);
    let prefill = s.plan().unwrap();
    s.commit(&prefill, Fence(2)).unwrap();
    for token in s
        .complete(Fence(2), &records(a, 2, 256, 1, 42, 1), Default::default())
        .unwrap()
    {
        s.published_output(token.request, Fence(2)).unwrap();
    }
    let snap = s.plan().unwrap();
    s.commit(&snap, Fence(3)).unwrap();
    s.complete(Fence(3), &state_records(&s, &snap, 3), Default::default())
        .unwrap();
    let cp_a = s.finish(a).unwrap().unwrap();
    assert_eq!(s.stats().free_device_pages, 2);

    // Returning turn of session A sees itself as the hit checkpoint and is excluded from demotion.
    let turn2_a = spec(260, 16);
    let plan_hot = s.plan_admission(&turn2_a).unwrap();
    let demand_hot = s
        .device_admission_demand_for_plan(&turn2_a, &plan_hot, None)
        .unwrap();
    assert_eq!(demand_hot.hit_checkpoint, Some(cp_a));
    assert_eq!(demand_hot.promotable_host_pages, 0);
    assert!(
        s.begin_device_demotion_excluding(4, demand_hot.hit_checkpoint)
            .unwrap()
            .is_none()
    );

    // Demote session A out of device VRAM, then publish session B (256 tokens = 4 pages) into VRAM.
    while let Some(plan) = s.begin_device_demotion(4).unwrap() {
        s.commit_device_demotion(plan).unwrap();
    }
    assert_eq!(s.stats().free_device_pages, 6);
    assert_eq!(s.stats().device_pages_demoted, 4);

    let mut prompt_b = spec(256, 1);
    prompt_b.prompt[0] = 999;
    let b = s.admit(prompt_b).unwrap();
    init(&mut s, 4);
    let prefill_b = s.plan().unwrap();
    s.commit(&prefill_b, Fence(5)).unwrap();
    for token in s
        .complete(Fence(5), &records(b, 5, 256, 1, 77, 1), Default::default())
        .unwrap()
    {
        s.published_output(token.request, Fence(5)).unwrap();
    }
    let snap_b = s.plan().unwrap();
    s.commit(&snap_b, Fence(6)).unwrap();
    s.complete(Fence(6), &state_records(&s, &snap_b, 6), Default::default())
        .unwrap();
    let cp_b = s.finish(b).unwrap().unwrap();
    assert_ne!(cp_a, cp_b);
    assert_eq!(s.stats().free_device_pages, 2);

    // A 1-token short reply on session A skips bulk host->device promotion.
    let turn2_short = spec(260, 1);
    let plan_short = s.plan_admission(&turn2_short).unwrap();
    let demand_short = s
        .device_admission_demand_for_plan(&turn2_short, &plan_short, None)
        .unwrap();
    assert_eq!(demand_short.hit_checkpoint, Some(cp_a));
    assert_eq!(demand_short.promotable_host_pages, 0);

    // A decode-bound returning turn (max_new_tokens >= MIN_PROMOTE_DECODE_TOKENS) requests promotion
    // of all 4 host pages plus 1 tail page (`260` + 16 = 276 tokens -> 5 pages total; 4 cached + 1 tail).
    let mut plan = s.plan_admission(&turn2_a).unwrap();
    let demand = s
        .device_admission_demand_for_plan(&turn2_a, &plan, None)
        .unwrap();
    assert_eq!(demand.hit_checkpoint, Some(cp_a));
    assert_eq!(demand.tail_pages, 1);
    assert_eq!(demand.promotable_host_pages, 4);

    // Demoting to meet demand excludes cp_a and moves cp_b out of VRAM, freeing 3 more device pages
    // (2 free + 3 demoted = 5 needed for 4 promoted + 1 tail).
    let target = (demand.tail_pages + demand.promotable_host_pages)
        .min(s.device_page_capacity() as usize);
    while s.free_device_page_count() < target {
        let need = target - s.free_device_page_count();
        let migration = s
            .begin_device_demotion_excluding(need, demand.hit_checkpoint)
            .unwrap()
            .unwrap();
        assert_eq!(migration.checkpoint, cp_b);
        s.commit_device_demotion(migration).unwrap();
    }
    assert_eq!(s.free_device_page_count(), 5);

    // Promote cp_a back into VRAM while keeping `demand.tail_pages` (1) device page free for the tail.
    let mut budget = s.free_device_page_count() - demand.tail_pages;
    while budget > 0 {
        let migration = s.begin_device_promotion(cp_a, budget.min(2)).unwrap().unwrap();
        assert_eq!(migration.plans.len(), 1);
        assert_eq!(migration.plans[0].checkpoint, cp_a);
        assert!(migration.pairs.iter().all(|&(src, dst)| src.0 >= 6 && dst.0 < 6));
        budget -= s.commit_device_promotion_lenient(migration).unwrap();
    }
    assert_eq!(s.stats().device_pages_promoted, 4);
    assert_eq!(s.free_device_page_count(), 1);

    // Refreshing the admission plan picks up the newly promoted device pages before admit_planned.
    s.refresh_admission_plan_in_place(&mut plan).unwrap();
    let h_turn2 = s.admit_planned(turn2_a, plan, None).unwrap().handle;
    let req = s.request(h_turn2).unwrap();
    assert_eq!(req.prefix_tokens, 256);
    assert!(
        req.pages()
            .chain(req.reserved_pages.iter().copied())
            .all(|p| p.0 < 6)
    );
    s.cancel(h_turn2).unwrap();
}

#[test]
fn coalesced_demotion_batch_moves_multiple_checkpoints_including_parent_and_child() {
    let mut s = scheduler(4, 16, 4);
    s.set_device_pages(8);

    let publish = |s: &mut RequestScheduler, request: RequestSpec, fence_base: u64| -> CheckpointId {
        let prompt_len = request.prompt.len() as i64;
        let h = s.admit(request).unwrap();
        let init = s.plan().unwrap();
        assert!(matches!(init.kind, GraphKind::Init | GraphKind::Restore));
        s.commit(&init, Fence(fence_base)).unwrap();
        s.complete(
            Fence(fence_base),
            &state_records(s, &init, fence_base),
            Default::default(),
        )
        .unwrap();
        let prefill = s.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        s.commit(&prefill, Fence(fence_base + 1)).unwrap();
        for out in s
            .complete(
                Fence(fence_base + 1),
                &records(h, fence_base + 1, prompt_len, 1, 42, 1),
                Default::default(),
            )
            .unwrap()
        {
            s.published_output(out.request, Fence(fence_base + 1)).unwrap();
        }
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        s.commit(&snap, Fence(fence_base + 2)).unwrap();
        s.complete(
            Fence(fence_base + 2),
            &state_records(s, &snap, fence_base + 2),
            Default::default(),
        )
        .unwrap();
        s.finish(h).unwrap().unwrap()
    };

    let cp_root = publish(&mut s, spec(64, 1), 1);
    let cp_child = publish(&mut s, spec(128, 1), 4);
    let mut other = spec(128, 1);
    other.prompt[0] = 999;
    let cp_other = publish(&mut s, other, 7);
    assert_eq!(s.stats().free_device_pages, 4);

    // Abort with drained=true restores all reserved destinations and releases pins.
    let aborted = s
        .begin_device_demotion_batch_excluding(4, None)
        .unwrap()
        .unwrap();
    assert_eq!(aborted.plans.len(), 3);
    assert_eq!(aborted.pairs.len(), 4);
    s.abort_kv_migration_batch(aborted, true).unwrap();
    assert_eq!(s.stats().free_device_pages, 4);
    assert_eq!(s.free_page_count(), 12);

    // One coalesced batch demotes un-reused cp_other first, then reuse-protected cp_child before
    // its parent cp_root, committing all three checkpoints cleanly in one batch.
    let batch = s
        .begin_device_demotion_batch_excluding(4, None)
        .unwrap()
        .unwrap();
    assert_eq!(batch.plans.len(), 3);
    assert_eq!(batch.pairs.len(), 4);
    let plan_cps: Vec<CheckpointId> = batch.plans.iter().map(|p| p.checkpoint).collect();
    assert_eq!(plan_cps, vec![cp_other, cp_child, cp_root]);
    assert!(batch.pairs.iter().all(|&(src, dst)| src.0 < 8 && dst.0 >= 8));

    let moved = s.commit_device_demotion_batch_lenient(batch).unwrap();
    assert_eq!(moved, 4);
    assert_eq!(s.stats().free_device_pages, 8);
    assert_eq!(s.stats().device_pages_demoted, 4);
    assert!(s.cache().demotable_device_checkpoint_excluding(8, None).is_none());
}

#[test]
fn commit_migration_restores_destination_pages_when_remap_fails() {
    let mut s = scheduler(4, 16, 4);
    s.set_device_pages(6);

    let h = s.admit(spec(128, 1)).unwrap();
    let init = s.plan().unwrap();
    s.commit(&init, Fence(1)).unwrap();
    s.complete(Fence(1), &state_records(&s, &init, 1), Default::default())
        .unwrap();
    let prefill = s.plan().unwrap();
    s.commit(&prefill, Fence(2)).unwrap();
    for out in s
        .complete(Fence(2), &records(h, 2, 128, 1, 42, 1), Default::default())
        .unwrap()
    {
        s.published_output(out.request, Fence(2)).unwrap();
    }
    let snap = s.plan().unwrap();
    s.commit(&snap, Fence(3)).unwrap();
    s.complete(Fence(3), &state_records(&s, &snap, 3), Default::default())
        .unwrap();
    let cp = s.finish(h).unwrap().unwrap();
    assert_eq!(s.free_page_count(), 14);

    // Extra pin forces remap_tail_pages to reject the demotion commit; destination pages must return.
    let demote = s.begin_device_demotion(2).unwrap().unwrap();
    assert_eq!(s.free_page_count(), 12);
    s.cache.pin(cp).unwrap();
    assert!(s.commit_device_demotion(demote).is_err());
    assert_eq!(s.free_page_count(), 14);
    assert_eq!(s.stats().device_pages_demoted, 0);
    s.cache.unpin(cp).unwrap();

    // Demote cleanly, then verify that a promotion skipped because a reader pinned the
    // checkpoint mid-copy returns its destination pages.
    let demote_ok = s.begin_device_demotion(2).unwrap().unwrap();
    assert_eq!(s.commit_device_demotion(demote_ok).unwrap(), 2);
    assert_eq!(s.free_page_count(), 14);
    assert_eq!(s.free_device_page_count(), 6);

    let promote = s.begin_device_promotion(cp, 2).unwrap().unwrap();
    assert_eq!(s.free_page_count(), 12);
    assert_eq!(s.free_device_page_count(), 4);
    s.cache.pin(cp).unwrap();
    assert_eq!(s.commit_device_promotion_lenient(promote).unwrap(), 0);
    assert_eq!(s.free_page_count(), 14);
    assert_eq!(s.free_device_page_count(), 6);
    assert_eq!(s.stats().device_pages_promoted, 0);
    s.cache.unpin(cp).unwrap();
}

#[test]
fn shared_system_prompt_root_demotes_after_unshared_cold_leaf() {
    let mut s = scheduler(4, 24, 6);
    s.set_device_pages(12);
    let mut fence = 1u64;
    let mut publish_req = |s: &mut RequestScheduler, req_spec: RequestSpec| -> CheckpointId {
        let h = s.admit(req_spec).unwrap();
        let p0 = s.plan().unwrap();
        s.commit(&p0, Fence(fence)).unwrap();
        s.complete(Fence(fence), &state_records(s, &p0, fence), Default::default())
            .unwrap();
        fence += 1;
        let prefill = s.plan().unwrap();
        s.commit(&prefill, Fence(fence)).unwrap();
        let consumed = s.request(h).unwrap().prompt_tokens as i64;
        for token in s
            .complete(
                Fence(fence),
                &records(h, fence, consumed, 1, 11, 1),
                Default::default(),
            )
            .unwrap()
        {
            s.published_output(token.request, Fence(fence)).unwrap();
        }
        fence += 1;
        let snap = s.plan().unwrap();
        s.commit(&snap, Fence(fence)).unwrap();
        s.complete(
            Fence(fence),
            &state_records(s, &snap, fence),
            Default::default(),
        )
        .unwrap();
        fence += 1;
        s.finish(h).unwrap().unwrap()
    };

    // Epoch 1: publish shared system-prompt root R (128 tokens = 2 pages).
    let root = publish_req(&mut s, spec(128, 1));

    // Epoch 2: publish unrelated cold leaf L (128 tokens = 2 pages, newer than R).
    let mut cold_spec = spec(128, 1);
    cold_spec.prompt[0] = 555;
    let cold_leaf = publish_req(&mut s, cold_spec);

    // Epoch 3 & 4: two child sessions branch off R (giving R child_count == 2 and recent subtree
    // demand, even though touch_hit on the children never directly refreshes R's own epoch).
    let mut child1_spec = spec(192, 1);
    child1_spec.prompt[130] = 1001;
    let child1 = publish_req(&mut s, child1_spec);
    let mut child2_spec = spec(192, 1);
    child2_spec.prompt[130] = 2002;
    let child2 = publish_req(&mut s, child2_spec);

    // Demote first candidate: must pick unshared cold_leaf, NOT the older shared system prompt root.
    let first = s.begin_device_demotion(2).unwrap().unwrap();
    assert_eq!(first.checkpoint, cold_leaf);
    s.commit_device_demotion(first).unwrap();

    // Next demotions must demote the child leaves before demoting their shared ancestor root.
    let second = s.begin_device_demotion(2).unwrap().unwrap();
    let second_cp = second.checkpoint;
    assert!(second_cp == child1 || second_cp == child2);
    s.commit_device_demotion(second).unwrap();
    let third = s.begin_device_demotion(2).unwrap().unwrap();
    assert!(third.checkpoint == child1 || third.checkpoint == child2);
    assert_ne!(third.checkpoint, second_cp);
    s.commit_device_demotion(third).unwrap();

    // Only after all leaves are demoted does the shared system-prompt root demote.
    let fourth = s.begin_device_demotion(2).unwrap().unwrap();
    assert_eq!(fourth.checkpoint, root);
    s.commit_device_demotion(fourth).unwrap();
}

pub(super) fn scheduler(active: usize, pages: u32, snapshots: u32) -> RequestScheduler {
    scheduler_with_geometry(active, pages, snapshots, 64, 4)
}

fn scheduler_with_geometry(active: usize, pages: u32, snapshots: u32, page_tokens: usize, image_slots: usize) -> RequestScheduler {
    let mut scheduler = RequestScheduler::new(
        [9; 32],
        SchedulerLimits {
            request_slots: active.next_power_of_two(),
            max_active: active,
            max_sequence_tokens: 2048,
            prefill_chunk_size: 512,
            pages,
            snapshots,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 248320,
            page_tokens,
            vision: crate::model::VisionCapabilities {
                feature_slots: image_slots,
                features_per_request: 16384,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![256, 1024, 4096, 16384],
                patch_features: 0,
            },
            draft_pages_per_request: 1,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&duration_graphs(active))
        .unwrap();
    scheduler
}
pub(crate) fn duration_graphs(active: usize) -> Vec<crate::execution::GraphDescriptor> {
    duration_graphs_for_batches(active, &[1, 2, 4, 6, 8, 12, 16, 24, 32, 64])
}

pub(super) const STANDARD_PREFILL_CAPACITIES: &[usize] = &[64, 128, 256, 512];

pub(super) fn permissive_checkpoint_costs(
    scheduler: &mut RequestScheduler,
    active: usize,
    prefill_capacities: Option<&[usize]>,
) {
    if let Some(capacities) = prefill_capacities {
        scheduler.prefill_graphs(capacities).unwrap();
    }
    let mut graphs = duration_graphs(active);
    for g in &mut graphs {
        if g.kind == GraphKind::Prefill {
            g.estimated_duration_ns = 100_000 + g.token_capacity as u64;
        }
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler
        .configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 1.0,
            ..Default::default()
        })
        .unwrap();
}

fn duration_graphs_for_batches(active: usize, batches: &[usize]) -> Vec<crate::execution::GraphDescriptor> {
    let mut graphs = Vec::new();
    for &batch in batches
        .iter()
        .filter(|&&b| b <= active.next_power_of_two())
    {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
            GraphKind::Speculative,
        ] {
            for tokens in 1..=if kind == GraphKind::Speculative { 8 } else { 1 } {
                graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: 0,
                    draft_tokens: if kind == GraphKind::Speculative { tokens - 1 } else { 0 },
                    packed_token_capacity: if kind == GraphKind::Speculative { batch * tokens } else { 0 },
                    name: format!("{kind:?}-{batch}-{tokens}"),
                    kind,
                    sampling_mode: crate::execution::SamplingMode::General,
                    handle: 1,
                    batch_capacity: batch,
                    token_capacity: tokens,
                    prefill_capacity: 0,
                    estimated_duration_ns: 1000,
                    input_bindings: vec![],
                });
            }
        }
    }
    for (kind, capacities) in [
        (GraphKind::Prefill, (64..=8192).step_by(64).collect()),
        (GraphKind::Vision, vec![8, 16, 256, 1024, 4096, 16384]),
    ] {
        for tokens in capacities {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: 0, draft_tokens: 0, packed_token_capacity: 0,
                name: format!("{kind:?}-{tokens}"),
                kind,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: tokens,
                prefill_capacity: 0,
                estimated_duration_ns: 1000,
                input_bindings: vec![],
            });
        }
    }
    graphs
        .iter_mut()
        .filter(|g| g.kind == GraphKind::Snapshot)
        .for_each(|g| g.estimated_duration_ns = 1);
    graphs
        .iter_mut()
        .filter(|g| g.kind == GraphKind::Speculative)
        .for_each(|g| g.estimated_duration_ns = 1_000_000);
    graphs
}

pub(super) fn spec(tokens: usize, max_new: u32) -> RequestSpec {
    RequestSpec {
        message_boundaries: vec![],
        prompt: (0..tokens as u32).collect(),
        conditioning: vec![],
        max_new_tokens: max_new,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    }
}
pub(super) fn records(
    handle: RequestHandle,
    fence: u64,
    consumed: i64,
    generated: i64,
    token: i64,
    status: i64,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: fence as i64,
        consumed_tokens: consumed,
        generated_tokens: generated,
        token_id: token,
        status,
        error_code: 0,
        reserved: 0,
        vector: None,
    };
    records
}

#[test]
fn waiting_prefills_do_not_simulate_checkpoint_storage() {
    let mut scheduler = scheduler(4, 128, 16);
    scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
    let mut graphs = duration_graphs(4);
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind.is_prefill() { 4000 + graph.token_capacity as u64 * 1000 } else { 1 };
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.5,
        ..Default::default()
    }).unwrap();
    for slot in 0..4 {
        let mut request = spec(1024, 1);
        request.prompt[0] += slot + 100;
        request.message_boundaries = vec![100, 900];
        scheduler.admit(request).unwrap();
    }
    let mut first_cuts = 0;
    for sequence in 1..=64 {
        cache_memory::STORAGE_SIMULATIONS.set(0);
        let plan = scheduler.plan().unwrap();
        let simulations = cache_memory::STORAGE_SIMULATIONS.get();
        // Two optional-cut quotes and one capture quote each simulate at most twice.
        assert!(simulations <= 6, "{simulations} storage simulations in one plan");
        let mut completions = state_records(&scheduler, &plan, sequence);
        for (row, lane) in plan.lanes.iter().enumerate() {
            if !plan.lane_kind(row).is_prefill() {
                continue;
            }
            let request = scheduler.request(lane.request).unwrap();
            let cut = scheduler.checkpoint_cut(request).unwrap_or(request.prompt_tokens);
            let end = lane.start_position as usize + lane.tokens;
            assert_eq!(end, cut.min(lane.start_position as usize + plan.token_capacity));
            assert_eq!(plan.token_capacity, *scheduler.prefill_catalog.iter().find(|&&c| c >= lane.tokens).unwrap());
            first_cuts += usize::from(end == 100);
            let output = end == request.prompt_tokens;
            completions[lane.request.slot as usize] = records(
                lane.request, sequence, end as i64, i64::from(output),
                if output { 42 } else { -1 }, 1,
            )[lane.request.slot as usize].clone();
        }
        scheduler.advance_to(scheduler.now_ns + plan.estimated_duration_ns).unwrap();
        scheduler.commit(&plan, Fence(sequence)).unwrap();
        let generated = scheduler.complete(Fence(sequence), &completions, Default::default()).unwrap();
        for token in generated {
            scheduler.published_output(token.request, Fence(sequence)).unwrap();
        }
        if scheduler.slots.iter().filter_map(|slot| slot.request.as_ref()).all(|r| r.consumed_tokens >= 1024) {
            break;
        }
    }
    assert_eq!(first_cuts, 4);
    assert!(scheduler.slots.iter().filter_map(|slot| slot.request.as_ref()).all(|r| r.consumed_tokens >= 1024));
}

pub(super) fn init(scheduler: &mut RequestScheduler, fence: u64) {
    let step = scheduler.plan().unwrap();
    assert!(matches!(step.kind, GraphKind::Init | GraphKind::Restore));
    scheduler.commit(&step, Fence(fence)).unwrap();
    let completions = state_records(scheduler, &step, fence);
    scheduler
        .complete(Fence(fence), &completions, Default::default())
        .unwrap();
}

#[test]
fn vision_image_count_is_bounded_by_shared_feature_storage() {
    let mut scheduler = scheduler(1, 8, 2);
    scheduler.capabilities.vision.features_per_request = 5 * 64;
    let handle = scheduler.admit(spec(65, 2)).unwrap();
    assert!(scheduler.set_vision_images(handle, &[256; 6]).is_err());
    scheduler.set_vision_images(handle, &[256; 5]).unwrap();
    init(&mut scheduler, 1);
    for fence in 2..7 {
        let step = scheduler.plan().unwrap();
        assert_eq!((step.kind, step.token_capacity), (GraphKind::Vision, 256));
        scheduler.commit(&step, Fence(fence)).unwrap();
        scheduler.complete(Fence(fence), &records(handle, fence, 0, 0, -1, 1), Default::default()).unwrap();
    }
    assert_eq!(scheduler.plan().unwrap().kind, GraphKind::Prefill);
    scheduler.cancel(handle).unwrap();
    assert!(scheduler.has_available_image_slot());
}

#[test]
fn vision_images_run_after_admission_before_prefill_and_cancel_waits_for_copy() {
    let mut scheduler = scheduler(1, 8, 2);
    let handle = scheduler.admit(spec(65, 2)).unwrap();
    scheduler.set_vision_images(handle, &[256, 1152]).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!((step.kind, step.token_capacity), (GraphKind::Vision, 256));
    scheduler.commit(&step, Fence(2)).unwrap();
    assert!(scheduler.plan().is_none());
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 0, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!((step.kind, step.token_capacity), (GraphKind::Vision, 4096));
    scheduler.commit(&step, Fence(3)).unwrap();
    scheduler
        .complete(
            Fence(3),
            &records(handle, 3, 0, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    assert_eq!(scheduler.plan().unwrap().kind, GraphKind::Prefill);
    scheduler.cancel(handle).unwrap();
    let handle = scheduler.admit(spec(64, 1)).unwrap();
    scheduler.set_vision_images(handle, &[256]).unwrap();
    init(&mut scheduler, 4);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(5)).unwrap();
    scheduler.cancel(handle).unwrap();
    assert!(scheduler.admit(spec(64, 1)).is_err());
    scheduler
        .complete(
            Fence(5),
            &records(handle, 5, 0, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    assert!(scheduler.admit(spec(64, 1)).is_ok());
}

fn freeze(scheduler: &mut RequestScheduler, handle: RequestHandle, fence: u64) {
    assert!(scheduler.finish(handle).is_err());
    let step = scheduler.phase_plan(GraphKind::Snapshot, Some(handle));
    assert_eq!(step.kind, GraphKind::Snapshot);
    scheduler.commit(&step, Fence(fence)).unwrap();
    assert!(scheduler.finish(handle).is_err());
    let completions = state_records(scheduler, &step, fence);
    scheduler
        .complete(Fence(fence), &completions, Default::default())
        .unwrap();
}

pub(super) fn state_records(
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    fence: u64,
) -> Vec<CompletionRecord> {
    let mut output = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        let request = scheduler.request(lane.request).unwrap();
        let slot = lane.request.slot as usize;
        output[slot] = records(
            lane.request,
            fence,
            request.consumed_tokens as i64,
            request.generated_tokens as i64,
            -1,
            1,
        )[slot].clone();
    }
    output
}

#[test]
fn inactive_state_completion_never_initializes_or_publishes_a_checkpoint() {
    let mut scheduler = scheduler(1, 8, 2);
    let handle = scheduler.admit(spec(64, 1)).unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    assert!(
        scheduler
            .complete(
                Fence(1),
                &vec![CompletionRecord::default(); 4],
                Default::default()
            )
            .is_err()
    );
    assert_eq!(
        scheduler.request(handle).unwrap().phase,
        RequestPhase::Initialize
    );
    let mut corrupt = state_records(&scheduler, &step, 1);
    corrupt[handle.slot as usize].consumed_tokens = 64;
    assert!(
        scheduler
            .complete(Fence(1), &corrupt, Default::default())
            .is_err()
    );
    let mut corrupt = state_records(&scheduler, &step, 1);
    corrupt[handle.slot as usize].token_id = 7;
    assert!(
        scheduler
            .complete(Fence(1), &corrupt, Default::default())
            .is_err()
    );
    scheduler
        .complete(
            Fence(1),
            &state_records(&scheduler, &step, 1),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(3)).unwrap();
    assert!(
        scheduler
            .complete(
                Fence(3),
                &vec![CompletionRecord::default(); 4],
                Default::default()
            )
            .is_err()
    );
    assert!(!scheduler.request(handle).unwrap().terminal_snapshot_ready);
    assert!(scheduler.finish(handle).is_err());
    scheduler
        .complete(
            Fence(3),
            &state_records(&scheduler, &step, 3),
            Default::default(),
        )
        .unwrap();
    assert!(scheduler.finish(handle).unwrap().is_some());
}

#[test]
fn prefill_buckets_mask_capacity_and_allocate_only_live_pages() {
    let mut scheduler = scheduler(1, 32, 2);
    let handle = scheduler.admit(spec(529, 3)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.token_capacity, step.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    scheduler.commit(&step, Fence(2)).unwrap();
    assert_eq!(scheduler.free_page_count(), 23);
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 512, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!((step.token_capacity, step.lanes[0].tokens), (256, 17));
    scheduler.commit(&step, Fence(3)).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().pages().count(), 9);
    scheduler
        .complete(
            Fence(3),
            &records(handle, 3, 529, 1, 77, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 4);
    assert_eq!(
        scheduler.request(handle).unwrap().phase,
        RequestPhase::Decode
    );
}

#[test]
fn prefill_uses_only_declared_capacities() {
    for (capacities, expected) in [(vec![128, 512], 512), (vec![128, 384, 512], 384)] {
        let mut scheduler = scheduler(1, 32, 2);
        scheduler.prefill_graphs(&capacities).unwrap();
        scheduler.admit(spec(300, 3)).unwrap();
        init(&mut scheduler, 1);
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.kind, step.token_capacity, step.lanes[0].tokens),
            (GraphKind::Prefill, expected, 300)
        );
    }
    for capacities in [
        vec![],
        vec![128],
        vec![128, 513],
        vec![128, 128, 512],
        vec![0, 512],
    ] {
        assert!(scheduler(1, 32, 2).prefill_graphs(&capacities).is_err());
    }
}

#[test]
fn configured_prefill_chunks_and_tails_preserve_alignment_and_live_page_extents() {
    for (chunk_size, tail, tail_capacity) in
        [(4096, 17, 256), (3072, 2050, 2560), (8192, 513, 1024)]
    {
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                request_slots: 1,
                max_active: 1,
                max_sequence_tokens: 32768,
                prefill_chunk_size: chunk_size,
                pages: 512,
                snapshots: 2,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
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
            speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&duration_graphs(1))
            .unwrap();
        let handle = scheduler.admit(spec(chunk_size + tail, 3)).unwrap();
        init(&mut scheduler, 1);
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.token_capacity, step.lanes[0].tokens),
            (chunk_size, chunk_size)
        );
        assert_eq!(step.lanes[0].start_position, 0);
        scheduler.commit(&step, Fence(2)).unwrap();
        assert_eq!(
            scheduler.request(handle).unwrap().pages().count(),
            chunk_size / 64
        );
        scheduler
            .complete(
                Fence(2),
                &records(handle, 2, chunk_size as i64, 0, -1, 1),
                Default::default(),
            )
            .unwrap();
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.token_capacity, step.lanes[0].tokens),
            (tail_capacity, tail)
        );
        assert_eq!(step.lanes[0].start_position, chunk_size as u64);
        scheduler.commit(&step, Fence(3)).unwrap();
        assert_eq!(
            scheduler.request(handle).unwrap().pages().count(),
            (chunk_size + tail).div_ceil(64)
        );
        scheduler
            .complete(
                Fence(3),
                &records(handle, 3, (chunk_size + tail) as i64, 1, 77, 1),
                Default::default(),
            )
            .unwrap();
        retain_prompt(&mut scheduler, 5);
        assert_eq!(
            scheduler.request(handle).unwrap().phase,
            RequestPhase::Decode
        );
    }
}

#[test]
fn invalid_prefill_limits_reject_before_request_resources_are_created() {
    for chunk_size in [0, 1, 16, 63, 65, 4095, 4160, usize::MAX] {
        let result = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                request_slots: 1,
                max_active: 1,
                max_sequence_tokens: 4096,
                prefill_chunk_size: chunk_size,
                pages: 64,
                snapshots: 2,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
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
            speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        );
        assert!(matches!(
            result.err().unwrap(),
            crate::Error::Execution(crate::ExecutionError::Manifest(_))
        ));
    }
}

#[test]
fn cancellation_delays_slot_page_and_snapshot_reuse_until_gpu_fence() {
    let mut scheduler = scheduler(1, 2, 2);
    let handle = scheduler.admit(spec(64, 3)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    let destination = scheduler.request(handle).unwrap().checkpoint_capture.unwrap().snapshot;
    scheduler.cancel(handle).unwrap();
    assert_eq!(scheduler.free_page_count(), 0);
    assert_eq!(scheduler.free_snapshot_count(), 1);
    assert!(!scheduler.free_snapshots.contains(&destination));
    assert!(scheduler.admit(spec(64, 3)).is_err());
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 10, 1),
            Default::default(),
        )
        .unwrap();
    assert_eq!(
        (scheduler.free_page_count(), scheduler.free_snapshot_count()),
        (2, 2)
    );
    assert!(scheduler.free_snapshots.contains(&destination));
    let reused = scheduler.admit(spec(64, 3)).unwrap();
    assert_eq!(reused.slot, handle.slot);
    assert!(reused.generation > handle.generation);
    assert!(scheduler.cancel(handle).is_err());
}

#[test]
fn cancellation_waits_for_both_submissions_and_reused_slot_rejects_old_epoch() {
    let mut scheduler = scheduler(1, 4, 2);
    let old = scheduler.admit(spec(4, 8)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(Fence(2), &records(old, 2, 4, 1, 77, 1), Default::default())
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    for fence in [4, 5] {
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(fence)).unwrap();
    }
    scheduler.cancel(old).unwrap();
    assert_eq!(
        (
            scheduler.stats().active_requests,
            scheduler.stats().retiring_slots
        ),
        (0, 1)
    );
    scheduler
        .complete(Fence(4), &records(old, 4, 5, 2, 78, 1), Default::default())
        .unwrap();
    assert_eq!(scheduler.stats().free_slots, 0);
    assert_eq!(scheduler.free_snapshot_count(), 1);
    assert!(scheduler.admit(spec(4, 8)).is_err());
    scheduler
        .complete(Fence(5), &records(old, 5, 6, 3, 79, 1), Default::default())
        .unwrap();
    assert_eq!(
        (
            scheduler.stats().free_slots,
            scheduler.free_page_count(),
            scheduler.free_snapshot_count()
        ),
        (1, 4, 1)
    );
    let reused = scheduler.admit(spec(4, 8)).unwrap();
    assert_eq!(reused.slot, old.slot);
    assert!(reused.generation > old.generation);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(6)).unwrap();
    assert!(
        scheduler
            .complete(Fence(6), &records(old, 6, 0, 0, -1, 1), Default::default())
            .is_err()
    );
    assert_eq!(
        scheduler.request(reused).unwrap().phase,
        RequestPhase::Restore
    );
    scheduler
        .complete(
            Fence(6),
            &records(reused, 6, 4, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    scheduler.cancel(reused).unwrap();
}

#[test]
fn terminal_snapshot_reclaims_unused_output_reservations_after_gpu_completion() {
    let mut scheduler = scheduler(1, 16, 1);
    scheduler.share_snapshot_pages(&[8..16]).unwrap();
    let handle = scheduler.admit(spec(64, 64 * 15)).unwrap();
    assert_eq!(scheduler.free_page_count(), 0);
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    assert_eq!(
        scheduler.request(handle).unwrap().private_pages,
        [PageId(0)]
    );
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    assert_eq!(
        scheduler.request(handle).unwrap().phase,
        RequestPhase::Snapshot
    );
    assert_eq!(scheduler.stats().snapshot_backing_pages, 8);
    freeze(&mut scheduler, handle, 3);
    scheduler.finish(handle).unwrap().unwrap();
    scheduler.ensure_resources(16, 0).unwrap();
    assert_eq!(free(&scheduler), (16, 1));
}

#[test]
fn snapshot_pressure_waits_for_cancelled_restore_before_reusing_storage() {
    let mut scheduler = scheduler(2, 4, 2);
    scheduler.share_snapshot_pages(&[2..4, 2..4]).unwrap();
    let unrelated = || {
        let mut request = spec(65, 1);
        request.prompt[0] = 999;
        request
    };
    let seed = scheduler.admit(spec(64, 1)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(seed, 2, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, seed, 3);
    let checkpoint = scheduler.finish(seed).unwrap().unwrap();
    let restored = scheduler.admit(spec(64, 1)).unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Restore);
    scheduler.commit(&step, Fence(4)).unwrap();
    assert!(scheduler.admit(unrelated()).is_err());
    assert_eq!(
        scheduler
            .cache()
            .checkpoint(checkpoint)
            .unwrap()
            .pin_count(),
        1
    );
    scheduler.cancel(restored).unwrap();
    assert!(scheduler.admit(unrelated()).is_err());
    assert_eq!(scheduler.stats().snapshot_evictions, 1);
    assert!(scheduler.cache().checkpoint(checkpoint).is_err());
    assert_eq!(scheduler.free_snapshot_count(), 1);
    scheduler
        .complete(
            Fence(4),
            &records(restored, 4, 64, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    assert_eq!(
        (
            scheduler.stats().free_slots,
            scheduler.free_page_count(),
            scheduler.free_snapshot_count()
        ),
        (2, 4, 2)
    );
    let fresh = scheduler.admit(unrelated()).unwrap();
    assert_eq!(
        scheduler.request(fresh).unwrap().phase,
        RequestPhase::Initialize
    );
    scheduler.cancel(fresh).unwrap();
}

#[test]
fn terminal_checkpoint_full_prompt_hit_restores_and_resumes_without_prefill() {
    let mut scheduler = scheduler(2, 8, 4);
    let handle = scheduler.admit(spec(64, 1)).unwrap();
    init(&mut scheduler, 1);
    let prefill = scheduler.plan().unwrap();
    scheduler.commit(&prefill, Fence(2)).unwrap();
    assert_eq!(scheduler.stats().snapshot_publications, 0);
    assert!(scheduler.finish(handle).is_err());
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 99, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, handle, 3);
    let checkpoint = scheduler.finish(handle).unwrap().unwrap();
    assert_eq!(scheduler.stats().snapshot_publications, 1);
    assert_eq!(
        scheduler
            .cache()
            .checkpoint(checkpoint)
            .unwrap()
            .pin_count(),
        0
    );
    let first = scheduler.admit(spec(64, 2)).unwrap();
    let second = scheduler.admit(spec(64, 2)).unwrap();
    let stats = scheduler.stats();
    assert_eq!(
        (stats.cache_lookups, stats.cache_hits, stats.reused_tokens),
        (3, 2, 128)
    );
    // Three admitted 64-token prompts were looked up, whether or not they hit.
    assert_eq!(stats.cache_lookup_tokens, 192);
    assert_eq!(
        (
            stats.active_requests,
            stats.free_slots,
            stats.cached_checkpoints
        ),
        (2, 0, 1)
    );
    assert_eq!(
        scheduler
            .cache()
            .checkpoint(checkpoint)
            .unwrap()
            .pin_count(),
        2
    );
    assert_eq!(
        scheduler
            .request(first)
            .unwrap()
            .pages()
            .collect::<Vec<_>>(),
        scheduler
            .request(second)
            .unwrap()
            .pages()
            .collect::<Vec<_>>()
    );
    init(&mut scheduler, 4);
    let resume = scheduler.plan().unwrap();
    assert_eq!(resume.kind, GraphKind::Resume);
    assert_eq!(resume.batch_capacity, 2);
    scheduler.cancel(first).unwrap();
    scheduler.cancel(second).unwrap();
    assert_eq!(
        scheduler
            .cache()
            .checkpoint(checkpoint)
            .unwrap()
            .pin_count(),
        0
    );
}

#[test]
fn appended_conversation_outlives_snapshot_capacity_without_losing_prefix_pages() {
    let mut scheduler = scheduler(1, 32, 3);
    for turn in 1..=12 {
        let tokens = turn * 64;
        let handle = scheduler.admit(spec(tokens, 1)).unwrap_or_else(|error| {
            panic!(
                "turn {turn} failed admission: {error}; {:?}",
                scheduler.stats()
            )
        });
        assert_eq!(
            scheduler.request(handle).unwrap().consumed_tokens,
            (tokens - 64) as u64
        );
        let fence = (turn as u64 - 1) * 3 + 1;
        init(&mut scheduler, fence);
        let step = scheduler.plan().unwrap();
        assert_eq!(step.kind, GraphKind::Prefill);
        assert_eq!(step.lanes[0].tokens, 64);
        scheduler.commit(&step, Fence(fence + 1)).unwrap();
        scheduler
            .complete(
                Fence(fence + 1),
                &records(handle, fence + 1, tokens as i64, 1, 77, 2),
                Default::default(),
            )
            .unwrap();
        freeze(&mut scheduler, handle, fence + 2);
        let checkpoint = scheduler.finish(handle).unwrap().unwrap();
        let pages = scheduler.cache().page_chain(checkpoint).unwrap();
        assert_eq!(pages.len(), turn);
        assert_eq!(pages.iter().copied().collect::<BTreeSet<_>>().len(), turn);
        assert_eq!(scheduler.stats().cached_pages, turn);
        assert_eq!(scheduler.free_page_count(), 32 - turn);
    }
    scheduler.ensure_resources(32, 3).unwrap();
    assert_eq!(scheduler.free_page_count(), 32);
    assert_eq!(scheduler.free_snapshot_count(), 3);
}

#[test]
fn branching_requests_own_distinct_tail_pages_and_terminal_snapshots() {
    let mut scheduler = scheduler(2, 8, 5);
    let seed = scheduler.admit(spec(64, 1)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(seed, 2, 64, 1, 77, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, seed, 3);
    scheduler.finish(seed).unwrap();
    let first = scheduler.admit(spec(65, 4)).unwrap();
    let second = scheduler.admit(spec(65, 4)).unwrap();
    init(&mut scheduler, 4);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(5)).unwrap();
    scheduler
        .complete(
            Fence(5),
            &records(first, 5, 65, 1, 88, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 6);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Prefill);
    assert_eq!(step.lanes[0].request, second);
    scheduler.commit(&step, Fence(7)).unwrap();
    scheduler
        .complete(
            Fence(7),
            &records(second, 7, 65, 1, 90, 1),
            Default::default(),
        )
        .unwrap();
    let first = scheduler.request(first).unwrap();
    let second = scheduler.request(second).unwrap();
    assert_eq!(first.shared_pages, second.shared_pages);
    assert_ne!(first.private_pages, second.private_pages);
    assert!(first.terminal_snapshot.is_none() && second.terminal_snapshot.is_none());
}

#[test]
fn host_uploaded_decode_waits_for_its_previous_sample() {
    let mut scheduler = scheduler(1, 8, 2);
    scheduler.capabilities.completion_inputs = vec![((GraphKind::Decode, 1, 0, 1, 0, 0), vec!["token_ids".into()])];
    let handle = scheduler.admit(spec(63, 3)).unwrap();
    init(&mut scheduler, 1);
    let prefill = scheduler.plan().unwrap();
    scheduler.commit(&prefill, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 63, 1, 88, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 3);

    let first = scheduler.plan().unwrap();
    assert_eq!(first.kind, GraphKind::Decode);
    scheduler.commit(&first, Fence(4)).unwrap();
    assert!(scheduler.plan().is_none());
    assert_eq!(scheduler.request(handle).unwrap().tokens()[63], 88);

    scheduler
        .complete(
            Fence(4),
            &records(handle, 4, 64, 2, 89, 1),
            Default::default(),
        )
        .unwrap();
    let second = scheduler.plan().unwrap();
    assert_eq!(second.kind, GraphKind::Decode);
    assert_eq!(second.lanes[0].start_position, 64);
    assert_eq!(scheduler.request(handle).unwrap().tokens()[64], 89);
    scheduler.commit(&second, Fence(5)).unwrap();
    assert!(scheduler.plan().is_none());
    scheduler
        .complete(
            Fence(5),
            &records(handle, 5, 65, 3, 90, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, handle, 6);
    scheduler.finish(handle).unwrap();
}

#[test]
fn decode_allows_two_steps_and_duplicate_finished_record_emits_once() {
    let mut scheduler = scheduler(1, 8, 2);
    let handle = scheduler.admit(spec(63, 3)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 63, 1, 88, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    for fence in [4, 5] {
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(fence)).unwrap();
    }
    assert!(scheduler.plan().is_none());
    let generated = scheduler
        .complete(
            Fence(4),
            &records(handle, 4, 64, 2, 89, 2),
            Default::default(),
        )
        .unwrap();
    assert_eq!(generated.len(), 1);
    assert!(scheduler.finish(handle).is_err());
    let generated = scheduler
        .complete(
            Fence(5),
            &records(handle, 5, 64, 2, 89, 2),
            Default::default(),
        )
        .unwrap();
    assert!(generated.is_empty());
    assert_eq!(scheduler.request(handle).unwrap().tokens().len(), 65);
    freeze(&mut scheduler, handle, 6);
    scheduler.finish(handle).unwrap();
}

#[test]
fn grammar_barrier_and_bad_completion_do_not_advance_request_state() {
    let mut scheduler = scheduler(1, 8, 2);
    let mut request = spec(65, 3);
    request.grammar_constrained = true;
    let handle = scheduler.admit(request).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    let bad = records(handle, 2, 66, 1, 88, 1);
    assert!(
        scheduler
            .complete(Fence(2), &bad, Default::default())
            .is_err()
    );
    assert_eq!(scheduler.request(handle).unwrap().consumed_tokens, 0);
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 65, 1, 88, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(4)).unwrap();
    assert!(scheduler.plan().is_none());
    scheduler
        .complete(
            Fence(4),
            &records(handle, 4, 66, 2, 89, 1),
            Default::default(),
        )
        .unwrap();
}

#[test]
fn resource_exhaustion_rolls_back_admission_and_page_reservation() {
    let mut scheduler = scheduler(2, 1, 2);
    assert!(scheduler.admit(spec(65, 3)).is_err());
    assert_eq!(scheduler.free_page_count(), 1);
    assert_eq!(scheduler.free_snapshot_count(), 2);
    let handle = scheduler.admit(spec(60, 3)).unwrap();
    assert!(scheduler.admit(spec(10, 3)).is_err());
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    assert_eq!(scheduler.free_page_count(), 0);
    assert_eq!(scheduler.request(handle).unwrap().last_use(), Fence(2));
    scheduler.cancel(handle).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 60, 1, 8, 1),
            Default::default(),
        )
        .unwrap();
    assert_eq!(scheduler.free_snapshot_count(), 2);
}

#[test]
fn uncertain_drain_keeps_ownership_and_confirmed_failure_reclaims_submissions() {
    let mut scheduler = scheduler(1, 8, 2);
    let handle = scheduler.admit(spec(64, 3)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    assert!(
        scheduler
            .release_after_shutdown(&Shutdown {
                drained: false,
                error: Some("device error".into())
            })
            .is_err()
    );
    assert!(scheduler.request(handle).is_ok());
    assert_eq!(scheduler.free_page_count(), 6);
    scheduler
        .release_after_shutdown(&Shutdown {
            drained: true,
            error: Some("graph failed".into()),
        })
        .unwrap();
    assert!(scheduler.request(handle).is_err());
    assert_eq!(
        (scheduler.free_page_count(), scheduler.free_snapshot_count()),
        (8, 2)
    );
    assert!(scheduler.admit(spec(64, 3)).is_ok());
}

#[test]
fn concurrent_identical_terminal_publications_release_duplicate_resources() {
    let mut scheduler = scheduler(2, 8, 4);
    let first = scheduler.admit(spec(64, 1)).unwrap();
    let second = scheduler.admit(spec(64, 1)).unwrap();
    init(&mut scheduler, 1);
    let mut checkpoint = None;
    let mut completion_epoch = 0;
    for (handle, fence) in [(first, 2), (second, 4)] {
        let step = scheduler.plan().unwrap();
        assert_eq!(step.lanes[0].request, handle);
        scheduler.commit(&step, Fence(fence)).unwrap();
        scheduler
            .complete(
                Fence(fence),
                &records(handle, fence, 64, 1, 88, 2),
                Default::default(),
            )
            .unwrap();
        freeze(&mut scheduler, handle, fence + 1);
        let result = scheduler.finish(handle).unwrap();
        let epoch = scheduler.cache().checkpoint(result.unwrap()).unwrap().retention_rank().use_epoch;
        assert!(epoch > completion_epoch);
        completion_epoch = epoch;
        if checkpoint.is_none() {
            checkpoint = result;
        } else {
            assert_eq!(checkpoint, result);
        }
    }
    assert_eq!(
        (scheduler.free_page_count(), scheduler.free_snapshot_count()),
        (7, 3)
    );
    assert_eq!(scheduler.stats().snapshot_publications, 1);
    let mut unrelated = spec(64, 1);
    unrelated.prompt[0] = 999;
    scheduler.ensure_resources(8, 1).unwrap();
    assert_eq!(scheduler.stats().snapshot_evictions, 1);
    assert_eq!(scheduler.stats().cached_checkpoints, 0);
    scheduler.admit(unrelated).unwrap();
}

#[test]
fn snapshot_pressure_reclaims_untouched_ancestors_of_a_reused_prefix() {
    capture_under_reused_chain_pressure(0);
}

#[test]
fn page_pressure_reclaims_untouched_ancestors_of_a_reused_prefix() {
    capture_under_reused_chain_pressure(16);
}

fn capture_under_reused_chain_pressure(alias_pages: u32) {
    let rows = if alias_pages == 0 { 9 } else { 10 };
    let mut scheduler = scheduler(2, 64.max(32 + rows * alias_pages), rows);
    scheduler.enable_publications();
    scheduler.enable_evictions();
    scheduler
        .share_snapshot_pages(
            &(0..rows)
                .map(|row| 32 + row * alias_pages..32 + (row + 1) * alias_pages)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let long_history = history(512);
    let mut chain = Vec::new();
    for index in 0..8 {
        let epoch = scheduler.cache.new_use_epoch().unwrap();
        let snapshot = scheduler.reserve_snapshot(0).unwrap();
        let page = scheduler.free_pages.pop_first().unwrap();
        let consumed = (index + 1) * 64;
        let id = scheduler
            .cache
            .publish_with_retention(
                &long_history,
                &Publication {
                    parent: chain.last().copied(),
                    consumed_tokens: consumed,
                    tail_pages: vec![page],
                    snapshot: StateSnapshot {
                        id: snapshot,
                        consumed_tokens: consumed,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Anchor,
                epoch,
            )
            .unwrap()
            .id();
        scheduler.record_publication(id);
        chain.push(id);
    }
    let tip = *chain.last().unwrap();
    let pages = scheduler.cache.page_chain(tip).unwrap();
    let mut pending_spec = spec(64, 1);
    pending_spec.prompt.fill(999);
    let pending = scheduler.admit(pending_spec).unwrap();
    let mut other_history = PrefixHistory::new([9; 32]);
    other_history.append(&[888; 64], &[]).unwrap();
    let epoch = scheduler.cache.new_use_epoch().unwrap();
    let snapshot = scheduler.reserve_snapshot(0).unwrap();
    let page = scheduler.free_pages.pop_first().unwrap();
    let other = scheduler
        .cache
        .publish_with_retention(
            &other_history,
            &Publication {
                parent: None,
                consumed_tokens: 64,
                tail_pages: vec![page],
                snapshot: StateSnapshot {
                    id: snapshot,
                    consumed_tokens: 64,
                },
                ready_after: Fence(0),
            },
            RetentionRole::Endpoint,
            epoch,
        )
        .unwrap()
        .id();
    let hot = scheduler.admit(spec(512, 1536)).unwrap();
    assert_eq!(scheduler.request(hot).unwrap().prefix, Some(tip));
    // The remaining free row aliases live output pages when rows share KV backing.
    assert_eq!(
        scheduler.free_snapshot_count(),
        usize::from(alias_pages != 0)
    );
    assert!(scheduler.available_snapshot(0).is_none());
    let capture = scheduler.allocate_terminal_capture(pending).unwrap();
    assert!(
        capture.is_some(),
        "older interior rows must fund the pending capture"
    );
    assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
    assert!(scheduler.cache.checkpoint(chain[0]).is_err());
    assert!(scheduler.cache.checkpoint(other).is_ok());
    assert_eq!(scheduler.cache.page_chain(tip).unwrap(), pages);
    assert_eq!(
        scheduler.cache.lookup(&long_history).unwrap().checkpoint,
        Some(tip)
    );
    assert_eq!(
        scheduler.cache.lookup(&other_history).unwrap().checkpoint,
        Some(other)
    );
    let evictions = scheduler.take_evictions();
    assert_eq!(evictions.len(), 1);
    let heir = evictions[0].heir.as_ref().unwrap();
    assert_eq!(heir.parent(), None);
    assert_eq!(heir.chain_pages, pages[..2]);
    scheduler.release_snapshot(capture.unwrap());
    scheduler.cancel(pending).unwrap();
    scheduler.cancel(hot).unwrap();
}

#[test]
fn completion_refreshes_terminal_and_prompt_recency_after_other_requests_finish() {
    let mut scheduler = scheduler(2, 8, 4);
    let long = scheduler.admit(spec(64, 2)).unwrap();
    let mut other = spec(64, 1);
    other.prompt[0] = 999;
    let short = scheduler.admit(other).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].request),
        (GraphKind::Prefill, long)
    );
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(long, 2, 64, 1, 88, 1),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].request),
        (GraphKind::Prefill, short)
    );
    scheduler.commit(&step, Fence(3)).unwrap();
    scheduler
        .complete(
            Fence(3),
            &records(short, 3, 64, 1, 89, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, short, 4);
    let short_checkpoint = scheduler.finish(short).unwrap().unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].request),
        (GraphKind::Snapshot, long)
    );
    scheduler.commit(&step, Fence(5)).unwrap();
    scheduler
        .complete(
            Fence(5),
            &state_records(&scheduler, &step, 5),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].request),
        (GraphKind::Decode, long)
    );
    scheduler.commit(&step, Fence(6)).unwrap();
    scheduler
        .complete(
            Fence(6),
            &records(long, 6, 65, 2, 90, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, long, 7);
    let prompt = scheduler.request(long).unwrap().prefix.unwrap();
    let prompt_epoch = scheduler
        .cache()
        .checkpoint(prompt)
        .unwrap()
        .retention_rank()
        .use_epoch;
    let long_checkpoint = scheduler.finish(long).unwrap().unwrap();
    let pages = scheduler.cache().page_chain(long_checkpoint).unwrap();
    let completed_epoch = scheduler
        .cache()
        .checkpoint(long_checkpoint)
        .unwrap()
        .retention_rank()
        .use_epoch;
    assert!(completed_epoch > prompt_epoch);
    assert_eq!(
        scheduler
            .cache()
            .checkpoint(prompt)
            .unwrap()
            .retention_rank()
            .use_epoch,
        completed_epoch
    );
    // `long_checkpoint` is a 1-token terminal delta beyond `prompt` (0 tail pages), so
    // GDSF evicts the 1-token delta before destroying `short_checkpoint` (64 tokens),
    // while `prompt` (refreshed at completion) outlives `short_checkpoint`.
    assert_eq!(
        scheduler.cache().eviction_candidate(None, false),
        Some(long_checkpoint)
    );
    assert!(
        scheduler
            .cache()
            .checkpoint(long_checkpoint)
            .unwrap()
            .retention_rank()
            > scheduler
                .cache()
                .checkpoint(short_checkpoint)
                .unwrap()
                .retention_rank()
    );
    let evicted = scheduler.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(evicted.retired[0].checkpoint, long_checkpoint);
    let evicted_next = scheduler.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(evicted_next.retired[0].checkpoint, short_checkpoint);
    assert_eq!(
        scheduler.cache().lookup(&history(64)).unwrap().checkpoint,
        Some(prompt)
    );
    assert_eq!(
        scheduler.cache().page_chain(prompt).unwrap(),
        pages
    );
}

#[test]
fn cancellation_before_inference_and_preemption_preserve_checkpoint_demand_recency() {
    for preempted in [false, true] {
        let mut scheduler = host_scheduler(1, 8, 4);
        let handle = scheduler.admit(spec(64, 4)).unwrap();
        init(&mut scheduler, 1);
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(2)).unwrap();
        scheduler
            .complete(
                Fence(2),
                &records(handle, 2, 64, 1, 88, 1),
                Default::default(),
            )
            .unwrap();
        retain_prompt(&mut scheduler, 3);
        let id = scheduler.request(handle).unwrap().prefix.unwrap();
        let rank;
        if preempted {
            rank = scheduler.cache().checkpoint(id).unwrap().retention_rank();
            scheduler.finish_early(handle, true).unwrap();
            scheduler.finish(handle).unwrap();
        } else {
            scheduler.cancel(handle).unwrap();
            // The setup request stopped after prefill; isolate the idle cancellation below.
            let key = scheduler.cache().checkpoint(id).unwrap().prefix();
            assert_eq!(scheduler.take_reused(), [key]);
            let handle = scheduler.admit(spec(64, 4)).unwrap();
            rank = scheduler.cache().checkpoint(id).unwrap().retention_rank();
            scheduler.cancel(handle).unwrap();
        }
        assert!(scheduler.take_reused().is_empty());
        assert_eq!(
            scheduler.cache().checkpoint(id).unwrap().retention_rank(),
            rank
        );
    }
}

#[test]
fn completion_and_client_stop_refresh_the_retained_prefix_only_without_execution_errors() {
    for (failed, cancelled) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut scheduler = host_scheduler(1, 8, 4);
        let handle = scheduler.admit(spec(64, 4)).unwrap();
        init(&mut scheduler, 1);
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(2)).unwrap();
        scheduler
            .complete(
                Fence(2),
                &records(handle, 2, 64, 1, 88, 1),
                Default::default(),
            )
            .unwrap();
        retain_prompt(&mut scheduler, 3);
        let id = scheduler.request(handle).unwrap().prefix.unwrap();
        let epoch = scheduler
            .cache()
            .checkpoint(id)
            .unwrap()
            .retention_rank()
            .use_epoch;
        if failed {
            scheduler.request_mut(handle).unwrap().error_code = Some(1);
        }
        // Finishing at the retained endpoint needs no additional snapshot.
        if cancelled {
            scheduler.cancel(handle).unwrap();
        } else {
            scheduler.finish_early(handle, false).unwrap();
            assert!(
                scheduler
                    .request(handle)
                    .unwrap()
                    .terminal_snapshot
                    .is_none()
            );
            assert_eq!(scheduler.finish(handle).unwrap(), Some(id));
        }
        let completed_epoch = scheduler
            .cache()
            .checkpoint(id)
            .unwrap()
            .retention_rank()
            .use_epoch;
        assert_eq!(completed_epoch > epoch, !failed);
        let prefix_key = scheduler.cache().checkpoint(id).unwrap().prefix();
        assert_eq!(scheduler.take_reused(), if failed { vec![] } else { vec![prefix_key] });
    }
}

#[test]
fn completion_reused_notices_refresh_parent_and_terminal_without_earlier_ancestors() {
    let mut scheduler = host_scheduler(2, 16, 6);
    let grandparent = seed_checkpoint(&mut scheduler, 1);
    let grandparent_key = scheduler.cache().checkpoint(grandparent).unwrap().prefix();
    assert_eq!(scheduler.take_reused(), [grandparent_key]);

    let long = scheduler.admit(spec(128, 2)).unwrap();
    assert_eq!(scheduler.request(long).unwrap().prefix(), Some(grandparent));
    init(&mut scheduler, 4);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Prefill);
    scheduler.commit(&step, Fence(5)).unwrap();
    scheduler.complete(Fence(5), &records(long, 5, 128, 1, 91, 1), Default::default()).unwrap();
    retain_prompt(&mut scheduler, 6);
    let parent = scheduler.request(long).unwrap().prefix().unwrap();
    let parent_key = scheduler.cache().checkpoint(parent).unwrap().prefix();
    assert!(scheduler.take_reused().is_empty());

    let mut other = spec(64, 2);
    other.prompt.fill(7);
    let short = scheduler.admit(other).unwrap();
    init(&mut scheduler, 7);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(8)).unwrap();
    scheduler.complete(Fence(8), &records(short, 8, 64, 1, 92, 1), Default::default()).unwrap();
    retain_prompt(&mut scheduler, 9);
    let short_parent = scheduler.request(short).unwrap().prefix().unwrap();
    let short_parent_key = scheduler.cache().checkpoint(short_parent).unwrap().prefix();

    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Decode);
    scheduler.commit(&step, Fence(10)).unwrap();
    let mut completions = records(long, 10, 129, 2, 94, 2);
    completions[short.slot as usize] = CompletionRecord {
        generation: short.generation as i64, submission_sequence: 10,
        consumed_tokens: 65, generated_tokens: 2, token_id: 93, status: 2,
        error_code: 0, reserved: 0, vector: None,
    };
    scheduler.complete(Fence(10), &completions, Default::default()).unwrap();
    freeze(&mut scheduler, short, 11);
    let short_terminal = scheduler.finish(short).unwrap().unwrap();
    let short_key = scheduler.cache().checkpoint(short_terminal).unwrap().prefix();
    freeze(&mut scheduler, long, 12);
    let terminal = scheduler.finish(long).unwrap().unwrap();
    let terminal_key = scheduler.cache().checkpoint(terminal).unwrap().prefix();
    assert_eq!(scheduler.take_reused(), [short_parent_key, short_key, parent_key, terminal_key]);
    assert!(scheduler.take_reused().is_empty());

    // Reach the same terminal through a different prompt boundary. The retained
    // terminal's parent, not this request's prompt, must receive the refresh.
    let branch = scheduler.admit(spec(127, 3)).unwrap();
    assert_eq!(scheduler.request(branch).unwrap().prefix(), Some(grandparent));
    init(&mut scheduler, 13);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(14)).unwrap();
    scheduler.complete(Fence(14), &records(branch, 14, 127, 1, 127, 1), Default::default()).unwrap();
    retain_prompt(&mut scheduler, 15);
    assert_ne!(scheduler.request(branch).unwrap().prefix(), Some(parent));
    for (fence, consumed, generated, token, status) in [(16, 128, 2, 91, 1), (17, 129, 3, 94, 2)] {
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(fence)).unwrap();
        scheduler.complete(Fence(fence), &records(branch, fence, consumed, generated, token, status), Default::default()).unwrap();
    }
    freeze(&mut scheduler, branch, 18);
    assert_eq!(scheduler.finish(branch).unwrap(), Some(terminal));
    assert_eq!(scheduler.take_reused(), [parent_key, terminal_key]);
}

#[test]
fn completion_refreshes_preserve_retirement_order_until_drained() {
    // A page-aligned prompt still needs a snapshot to become a checkpoint.
    // Stop after inference progress, without assuming there is a prefix to retain.
    let mut page_only = host_scheduler(1, 8, 0);
    let handle = page_only.admit(spec(64, 2)).unwrap();
    init(&mut page_only, 1);
    let step = page_only.plan().unwrap();
    page_only.commit(&step, Fence(2)).unwrap();
    page_only
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 90, 1),
            Default::default(),
        )
        .unwrap();
    assert!(page_only.request(handle).unwrap().prefix().is_none());
    page_only.cancel(handle).unwrap();
    assert!(page_only.take_reused().is_empty());

    // Accumulate one delivery batch. Reclaim GPU storage between requests so
    // five distinct keys can be refreshed with only two snapshot rows.
    let mut scheduler = host_scheduler(1, 8, 2);
    let mut expected = Vec::with_capacity(6);
    for fill in [10u32, 11, 12, 13, 14, 13] {
        let mut request = spec(64, 2);
        request.prompt.fill(fill);
        let handle = scheduler.admit(request).unwrap();
        let base = scheduler.submitted.0 + 1;
        init(&mut scheduler, base);
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(base + 1)).unwrap();
        scheduler
            .complete(
                Fence(base + 1),
                &records(handle, base + 1, 64, 1, 80 + i64::from(fill), 1),
                Default::default(),
            )
            .unwrap();
        retain_prompt(&mut scheduler, base + 2);
        let id = scheduler.request(handle).unwrap().prefix().unwrap();
        expected.push(scheduler.cache().checkpoint(id).unwrap().prefix());
        scheduler.cancel(handle).unwrap();
        scheduler.ensure_resources(8, 2).unwrap();
    }
    assert_eq!(expected[3], expected[5]);
    assert_eq!(scheduler.take_reused(), expected);
    assert!(scheduler.take_reused().is_empty());
}

#[test]
fn failed_terminal_snapshot_never_publishes_uninitialized_storage() {
    let mut scheduler = scheduler(1, 8, 2);
    let handle = scheduler.admit(spec(64, 1)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Snapshot);
    scheduler.commit(&step, Fence(4)).unwrap();
    let mut error = records(handle, 4, 64, 1, -1, 3);
    error[handle.slot as usize].error_code = 6;
    scheduler
        .complete(Fence(4), &error, Default::default())
        .unwrap();
    assert_eq!(scheduler.request(handle).unwrap().error_code, Some(6));
    assert_eq!(scheduler.finish(handle).unwrap(), None);
    assert_eq!(
        (scheduler.free_page_count(), scheduler.free_snapshot_count()),
        (8, 2)
    );
}

fn speculative_scheduler(prompt: usize, budget: u32) -> (RequestScheduler, RequestHandle) {
    let mut s = scheduler(1, 64, 4);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let mut graphs = duration_graphs(1);
    graphs
        .iter_mut()
        .filter(|g| g.kind == GraphKind::Speculative && g.token_capacity == 8)
        .for_each(|g| g.estimated_duration_ns = 1);
    s.measured_graph_durations(&graphs).unwrap();
    let h = s.admit(spec(prompt, budget)).unwrap();
    init(&mut s, 1);
    let step = s.plan().unwrap();
    s.commit(&step, Fence(2)).unwrap();
    s.complete(
        Fence(2),
        &records(h, 2, prompt as i64, 1, 900, 1),
        Default::default(),
    )
    .unwrap();
    retain_prompt(&mut s, 3);
    (s, h)
}
fn retain_prompt(s: &mut RequestScheduler, fence: u64) {
    let step = s.phase_plan(GraphKind::Snapshot, None);
    assert_eq!(step.kind, GraphKind::Snapshot);
    assert!(
        step.lanes
            .iter()
            .all(|l| s.request(l.request).unwrap().boundary_capture.is_some())
    );
    let pages = step
        .lanes
        .iter()
        .map(|l| s.request(l.request).unwrap().pages().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let reuse = step
        .lanes
        .iter()
        .map(|l| s.request(l.request).unwrap().reused_prompt_tokens())
        .collect::<Vec<_>>();
    s.commit(&step, Fence(fence)).unwrap();
    s.complete(
        Fence(fence),
        &state_records(s, &step, fence),
        Default::default(),
    )
    .unwrap();
    for (i, l) in step.lanes.iter().enumerate() {
        assert_eq!(
            s.request(l.request).unwrap().pages().collect::<Vec<_>>(),
            pages[i]
        );
        assert_eq!(
            s.request(l.request).unwrap().reused_prompt_tokens(),
            reuse[i]
        );
    }
}

fn vector_records(
    h: RequestHandle,
    fence: u64,
    consumed: i64,
    generated: i64,
    tokens: &[i64],
    width: i64,
    status: i64,
) -> Vec<CompletionRecord> {
    let mut row = records(
        h,
        fence,
        consumed,
        generated,
        tokens.last().copied().unwrap_or(-1),
        status,
    );
    let mut v = crate::execution::TokenVector {
        emitted_count: tokens.len() as i64,
        offered_drafts: if tokens.is_empty() { 0 } else { width - 1 },
        accepted_drafts: (tokens.len() as i64).min(width - 1),
        draft_cache_consumed: consumed - 1,
        verification_width: width,
        ..Default::default()
    };
    v.tokens[..tokens.len()].copy_from_slice(tokens);
    row[h.slot as usize].vector = Some(v);
    row
}
#[test]
fn speculative_every_committed_prefix_updates_counts_and_tokens_once() {
    for count in 1..=8 {
        let (mut s, h) = speculative_scheduler(65, 32);
        let step = s.plan().unwrap();
        assert_eq!(step.kind, GraphKind::Speculative);
        assert_eq!(step.token_capacity, 8);
        s.commit(&step, Fence(4)).unwrap();
        let ids = (10..10 + count as i64).collect::<Vec<_>>();
        let events = s
            .complete(
                Fence(4),
                &vector_records(h, 4, 65 + count as i64, 1 + count as i64, &ids, 8, 1),
                Default::default(),
            )
            .unwrap();
        assert_eq!(
            events.iter().map(|t| t.token).collect::<Vec<_>>(),
            ids.iter().map(|t| *t as u32).collect::<Vec<_>>()
        );
        assert_eq!(s.request(h).unwrap().consumed_tokens, 65 + count as u64);
        assert_eq!(s.request(h).unwrap().generated_tokens, 1 + count as u32);
        assert_eq!(s.request(h).unwrap().scheduled_consumed, 65 + count as u64);
    }
}

#[test]
fn speculative_rounds_allow_lookahead_and_use_actual_counts() {
    let (mut s, h) = speculative_scheduler(65, 32);
    let first = s.plan().unwrap();
    assert!(!first.requires_feedback);
    s.commit(&first, Fence(4)).unwrap();
    assert!(s.plan().is_some());
    assert!(s.commit(&first, Fence(5)).is_err());
    s.complete(
        Fence(4),
        &vector_records(h, 4, 67, 3, &[10, 11], 8, 1),
        Default::default(),
    )
    .unwrap();
    let mut graphs = duration_graphs(1);
    graphs
        .iter_mut()
        .filter(|g| g.kind == GraphKind::Speculative && g.token_capacity == 1)
        .for_each(|g| g.estimated_duration_ns = 1);
    s.costs = measured_costs(&graphs);
    let second = s.plan().unwrap();
    assert_eq!(second.token_capacity, 1);
    assert_eq!(second.lanes[0].start_position, 67);
    s.commit(&second, Fence(5)).unwrap();
    s.complete(
        Fence(5),
        &vector_records(h, 5, 68, 4, &[12], 1, 1),
        Default::default(),
    )
    .unwrap();
    assert_eq!(s.request(h).unwrap().scheduled_consumed, 68);
    assert_eq!(s.request(h).unwrap().tokens().last(), Some(&12));
}
#[test]
fn speculative_output_limit_masks_rows_without_queueing_terminal_work() {
    let (mut s, h) = speculative_scheduler(60, 2);
    let mut graphs = duration_graphs(1);
    graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 8);
    s.costs = measured_costs(&graphs);
    let first = s.plan().unwrap();
    assert_eq!(first.token_capacity, 8);
    assert_eq!(first.lanes[0].tokens, 1);
    s.commit(&first, Fence(4)).unwrap();
    assert_eq!(s.request(h).unwrap().pages().count(), 2);
    assert!(s.plan().is_none());
    let out = s
        .complete(
            Fence(4),
            &bounded_vector_records(h, 4, 61, 2, &[7], 8, 2, first.lanes[0].tokens),
            Default::default(),
        )
        .unwrap();
    assert_eq!(out.len(), 1);
    assert!(out[0].finished);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
    freeze(&mut s, h, 5);
    s.finish(h).unwrap();
    assert_eq!(
        (
            s.stats().free_pages,
            s.stats().free_snapshots,
            s.stats().free_slots
        ),
        (64, 2, 1)
    );
}
#[test]
fn speculative_bad_vector_is_transactional_and_cancel_waits_for_round_fence() {
    let (mut s, h) = speculative_scheduler(65, 32);
    let first = s.plan().unwrap();
    s.commit(&first, Fence(4)).unwrap();
    let bad = vector_records(h, 4, 68, 3, &[10, 11], 8, 1);
    assert!(s.complete(Fence(4), &bad, Default::default()).is_err());
    assert_eq!(s.request(h).unwrap().generated_tokens, 1);
    s.cancel(h).unwrap();
    assert!(s.admit(spec(3, 2)).is_err());
    s.complete(
        Fence(4),
        &vector_records(h, 4, 67, 3, &[10, 11], 8, 1),
        Default::default(),
    )
    .unwrap();
    let next = s.admit(spec(3, 2)).unwrap();
    assert_eq!(next.slot, h.slot);
    assert_eq!(next.generation, h.generation + 1);
}
#[test]
fn fixed_graph_masks_grammar_to_one_token_and_keeps_feedback_barrier() {
    for grammar in [false, true] {
        let (mut s, h) = speculative_scheduler(65, 32);
        let mut graphs = duration_graphs(1);
        graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 8);
        s.costs = measured_costs(&graphs);
        s.speculative_fixed_width = Some(8);
        s.request_mut(h).unwrap().grammar_constrained = grammar;
        let step = s.plan().unwrap();
        assert_eq!(step.token_capacity, 8);
        assert_eq!(step.lanes[0].tokens, if grammar { 1 } else { 8 });
        assert_eq!(step.requires_feedback, grammar);
        s.commit(&step, Fence(4)).unwrap();
        assert_eq!(s.plan().is_some(), !grammar);
        s.complete(
            Fence(4),
            &bounded_vector_records(h, 4, 66, 2, &[10], 8, 1, step.lanes[0].tokens),
            Default::default(),
        )
        .unwrap();
        assert!(s.plan().is_some());
    }
}
#[test]
fn async_grammar_unlocks_full_speculative_width_and_two_frame_pipelining() {
    let mut s = scheduler(2, 64, 4);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let mut graphs = duration_graphs(2);
    graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 8);
    s.costs = measured_costs(&graphs);
    s.speculative_fixed_width = Some(8);
    s.capabilities.async_grammar_graphs = vec![
        (GraphKind::Speculative, 1, 7, 8, 8, 0),
        (GraphKind::Speculative, 2, 7, 8, 16, 0),
    ];
    let h1 = s.admit(spec(65, 32)).unwrap();
    let h2 = s.admit(spec(65, 32)).unwrap();
    s.request_mut(h1).unwrap().grammar_constrained = true;
    s.request_mut(h1).unwrap().async_grammar = true;
    // Warm up both h1 and h2 through init, prefill, and prompt snapshot so both are in decode.
    while s.request(h1).unwrap().phase != RequestPhase::Decode
        || s.request(h2).unwrap().phase != RequestPhase::Decode
    {
        let p = s.plan().unwrap();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&p, fence).unwrap();
        let mut recs = vec![CompletionRecord::default(); 2];
        for lane in &p.lanes {
            let r = match p.kind {
                GraphKind::Init => records(lane.request, fence.0, 0, 0, -1, 1),
                GraphKind::Prefill => records(lane.request, fence.0, 65, 1, 42, 1),
                GraphKind::Snapshot => records(lane.request, fence.0, 65, 1, -1, 1),
                other => unreachable!("unexpected warmup graph {other:?}"),
            };
            let slot = lane.request.slot as usize;
            recs[slot] = r[slot].clone();
        }
        s.complete(fence, &recs, Default::default()).unwrap();
    }

    // First speculative round batches both async-grammar h1 and unconstrained h2 at full width 8,
    // with NO feedback barrier and NO empty-queue barrier.
    let step1 = s.plan().unwrap();
    assert_eq!(step1.kind, GraphKind::Speculative);
    assert_eq!(step1.lanes.len(), 2);
    assert_eq!(step1.token_capacity, 8);
    assert!(!step1.requires_feedback);
    assert!(!s.plan_requires_empty_queue(&step1));
    for lane in &step1.lanes {
        assert_eq!(lane.tokens, 8);
    }
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&step1, f1).unwrap();

    // Second speculative round pipelines immediately while f1 is still in flight!
    let step2 = s.plan().expect("async grammar must allow 2-frame pipelining");
    assert_eq!(step2.kind, GraphKind::Speculative);
    assert_eq!(step2.lanes.len(), 2);
    assert!(!step2.requires_feedback);
    let f2 = Fence(s.submitted.0 + 1);
    s.commit(&step2, f2).unwrap();
    assert_eq!(s.submissions.len(), 2);

    // Complete both pipelined frames cleanly (prefill emitted 1 token; each round emits 5).
    for (fence, ctx, generated) in [(f1, 70, 6), (f2, 75, 11)] {
        let mut recs = vec![CompletionRecord::default(); 2];
        let s1 = h1.slot as usize;
        let s2 = h2.slot as usize;
        recs[s1] =
            bounded_vector_records(h1, fence.0, ctx, generated, &[10, 11, 12, 13, 14], 8, 1, 8)[s1]
                .clone();
        recs[s2] =
            bounded_vector_records(h2, fence.0, ctx, generated, &[20, 21, 22, 23, 24], 8, 1, 8)[s2]
                .clone();
        s.complete(fence, &recs, Default::default()).unwrap();
    }

    // Disabling async_grammar (e.g., one-shot close mask) restores sync width-1 + feedback barrier.
    s.set_grammar_async(h1, false).unwrap();
    let sync_step = s.plan().unwrap();
    assert!(sync_step.requires_feedback);
    assert!(s.plan_requires_empty_queue(&sync_step));
    let h1_lane = sync_step.lanes.iter().find(|l| l.request == h1).unwrap();
    assert_eq!(h1_lane.tokens, 1);
}
#[test]
fn speculative_width_catalog_is_validated() {
    use super::speculation::validate_widths;
    for bad in [vec![2], vec![0, 1], vec![1, 1], vec![1, 4, 2]] {
        assert!(validate_widths(&bad).is_err());
    }
}

#[test]
fn draft_boundary_page_remains_private_across_published_prefix_branches() {
    let mut scheduler = scheduler(2, 16, 4);
    scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let seed = scheduler.admit(spec(64, 1)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    let initial = scheduler.request(seed).unwrap().pages().collect::<Vec<_>>();
    assert_eq!(initial.len(), 2);
    scheduler
        .complete(
            Fence(2),
            &records(seed, 2, 64, 1, 77, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, seed, 3);
    scheduler.finish(seed).unwrap();
    assert_eq!(scheduler.stats().cached_pages, 1);
    assert_eq!(scheduler.free_page_count(), 15);
    let first = scheduler.admit(spec(64, 4)).unwrap();
    let second = scheduler.admit(spec(64, 4)).unwrap();
    init(&mut scheduler, 4);
    let a = scheduler
        .request(first)
        .unwrap()
        .pages()
        .collect::<Vec<_>>();
    let b = scheduler
        .request(second)
        .unwrap()
        .pages()
        .collect::<Vec<_>>();
    assert_eq!(a.len(), 2);
    assert_eq!(b.len(), 2);
    assert_eq!(a[0], initial[0]);
    assert_eq!(b[0], initial[0]);
    assert_ne!(a[1], b[1]);
    assert_ne!(a[1], a[0]);
    assert_ne!(b[1], b[0]);
    scheduler.cancel(first).unwrap();
    scheduler.cancel(second).unwrap();
    assert_eq!(scheduler.free_page_count(), 15);
}

#[test]
fn fixed_width_respects_output_limit_at_context_boundary() {
    let mut scheduler = scheduler(1, 16, 4);
    scheduler.limits.max_sequence_tokens = 128;
    scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let h = scheduler.admit(spec(125, 3)).unwrap();
    init(&mut scheduler, 1);
    let prefill = scheduler.plan().unwrap();
    scheduler.commit(&prefill, Fence(2)).unwrap();
    scheduler
        .complete(Fence(2), &records(h, 2, 125, 1, 9, 1), Default::default())
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    let first = scheduler.plan().unwrap();
    assert_eq!(first.token_capacity, 8);
    assert_eq!(first.lanes[0].tokens, 2);
    scheduler.commit(&first, Fence(4)).unwrap();
    assert_eq!(scheduler.request(h).unwrap().pages().count(), 3);
    assert!(scheduler.plan().is_none());
    scheduler
        .complete(
            Fence(4),
            &bounded_vector_records(h, 4, 127, 3, &[10, 11], 8, 2, first.lanes[0].tokens),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, h, 5);
    scheduler.finish(h).unwrap();
    assert_eq!(scheduler.free_page_count(), 15);
}

#[test]
fn execution_plan_survives_unrelated_arrival_and_cost_observation() {
    let mut s = scheduler(2, 64, 8);
    let first = s.admit(spec(65, 8)).unwrap();
    let plan = s.plan().unwrap();
    let second = s.admit(spec(129, 8)).unwrap();
    assert_eq!(s.plan().unwrap().lanes.len(), 2);
    s.observe_execution(
        &plan,
        crate::execution::ExecutionTiming {
            readiness: None,
            grammar_wait_ns: None,
            gpu_ns: [
                Some(20),
                Some(30),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            wall_ns: 50,
            queued: false,
        },
    );
    s.commit(&plan, Fence(1)).unwrap();
    assert_eq!(s.request(first).unwrap().pending, 1);
    assert_eq!(s.request(second).unwrap().pending, 0);
    let completion = state_records(&s, &plan, 1);
    s.complete(Fence(1), &completion, Default::default())
        .unwrap();
    assert_eq!(s.request(first).unwrap().phase, RequestPhase::Prefill);
    assert_eq!(s.request(second).unwrap().phase, RequestPhase::Initialize);
}

#[test]
fn execution_plan_rejects_owner_epoch_replay_and_reused_generation() {
    let mut s = scheduler(1, 64, 8);
    let first = s.admit(spec(65, 8)).unwrap();
    let plan = s.plan().unwrap();
    let mut other = scheduler(1, 64, 8);
    other.admit(spec(65, 8)).unwrap();
    let before = other.stats();
    assert!(other.commit(&plan, Fence(1)).is_err());
    assert_eq!(other.stats(), before);
    s.set_vision_images(first, &[256]).unwrap();
    let before = s.stats();
    assert!(s.commit(&plan, Fence(1)).is_err());
    assert_eq!(s.stats(), before);
    let revised = s.plan().unwrap();
    s.commit(&revised, Fence(1)).unwrap();
    assert!(s.commit(&revised, Fence(2)).is_err());
    let completion = state_records(&s, &revised, 1);
    s.complete(Fence(1), &completion, Default::default())
        .unwrap();
    assert!(s.commit(&revised, Fence(2)).is_err());
    s.cancel(first).unwrap();
    let second = s.admit(spec(65, 8)).unwrap();
    assert_ne!(first.generation, second.generation);
    assert!(s.commit(&plan, Fence(2)).is_err());
    assert_eq!(s.request(second).unwrap().pending, 0);
}

#[test]
fn loaded_catalog_cannot_change_under_a_plan() {
    let mut s = scheduler(1, 64, 8);
    s.admit(spec(65, 8)).unwrap();
    let plan = s.plan().unwrap();
    assert!(s.prefill_graphs(&[64, 128, 512]).is_err());
    assert!(s.enable_speculation(&[1, 2]).is_err());
    s.commit(&plan, Fence(1)).unwrap();
}

#[test]
fn acceptance_keeps_request_and_censored_prefixes_separate() {
    use speculation::AcceptanceProfile;
    let mut a = AcceptanceProfile::default();
    let b = AcceptanceProfile::default();
    a.observe(2, 5, 2, false, None);
    let p0 = a.prefix_probability(0).unwrap();
    let p1 = a.prefix_probability(1).unwrap();
    let p2 = a.prefix_probability(2).unwrap();
    assert!(p0 > 0.5);
    assert!(p1 > 0.25);
    // Censored depth 2 keeps its 0.5 conditional prior, so S_2 = S_1 * 0.5.
    assert!((p2 - p1 * 0.5).abs() < 1e-12);
    a.observe(2, 5, 2, true, None);
    let p1_after = a.prefix_probability(1).unwrap();
    let p2_after = a.prefix_probability(2).unwrap();
    let p3_after = a.prefix_probability(3).unwrap();
    // Rejected depth 2 lowers conditional step 2 below 0.5; unobserved depth 3 stays S_2 * 0.5.
    assert!(p2_after < p1_after * 0.5);
    assert!((p3_after - p2_after * 0.5).abs() < 1e-12);
    assert_eq!(b.prefix_probability(0), Some(0.5));
    assert_eq!(b.expected_tokens(0), 0.0);
    assert_eq!(b.expected_tokens(3), 1.75);
}

#[test]
fn offered_prefix_cannot_exceed_the_reserved_logical_lane() {
    for remaining in [1, 2] {
        let (mut s, h) = speculative_scheduler(65, remaining + 1);
        let mut graphs = duration_graphs(1);
        graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 8);
        s.costs = measured_costs(&graphs);
        let plan = s.plan().unwrap();
        assert_eq!(plan.token_capacity, 8);
        assert_eq!(plan.lanes[0].tokens, remaining as usize);
        s.commit(&plan, Fence(4)).unwrap();
        let tokens = vec![10; remaining as usize];
        let mut completion = vector_records(
            h,
            4,
            65 + remaining as i64,
            1 + remaining as i64,
            &tokens,
            8,
            2,
        );
        completion[0].vector.as_mut().unwrap().accepted_drafts = remaining as i64;
        assert!(s.complete(Fence(4), &completion, Default::default()).is_err());
        assert_eq!(s.request(h).unwrap().acceptance().rounds(), 0);
        let vector = completion[0].vector.as_mut().unwrap();
        vector.offered_drafts = remaining as i64 - 1;
        vector.accepted_drafts = remaining as i64 - 1;
        s.complete(Fence(4), &completion, Default::default())
            .unwrap();
        let profile = s.request(h).unwrap().acceptance();
        if remaining == 1 {
            assert_eq!(profile.rounds(), 0);
            assert_eq!(profile.prefix_probability(0), Some(0.5));
        } else {
            let p0 = profile.prefix_probability(0).unwrap();
            let p1 = profile.prefix_probability(1).unwrap();
            assert!(p0 > 0.5);
            // Unoffered depth 1 retains its 0.5 conditional prior relative to depth 0.
            assert!((p1 - p0 * 0.5).abs() < 1e-12);
        }
    }
}

#[test]
fn completion_learns_only_proven_acceptance_and_is_transactional() {
    for (accepted, status) in [(1, 2), (0, 2), (0, 1)] {
        let (mut s, h) = speculative_scheduler(65, 8);
        let plan = s.plan().unwrap();
        s.commit(&plan, Fence(4)).unwrap();
        let mut completion = bounded_vector_records(h, 4, 66, 2, &[10], 8, status, plan.lanes[0].tokens);
        completion[0].vector.as_mut().unwrap().accepted_drafts = accepted;
        let mut invalid = completion.clone();
        invalid[0].generation += 1;
        assert!(s.complete(Fence(4), &invalid, Default::default()).is_err());
        assert_eq!(s.request(h).unwrap().acceptance().rounds(), 0);
        s.complete(Fence(4), &completion, Default::default())
            .unwrap();
        let profile = s.request(h).unwrap().acceptance();
        assert_eq!(profile.rounds(), 1);
        if accepted == 1 {
            let p0 = profile.prefix_probability(0).unwrap();
            let p1 = profile.prefix_probability(1).unwrap();
            assert!(p0 > 0.5);
            // Censored depth 1 retains its 0.5 conditional prior relative to depth 0.
            assert!((p1 - p0 * 0.5).abs() < 1e-12);
        } else {
            assert!(profile.prefix_probability(0).unwrap() < 0.5);
            assert!(profile.prefix_probability(1).unwrap() < 0.25);
        }
    }
}

#[test]
fn graph_duration_median_excludes_host_delay_and_queue_wait() {
    use crate::execution::ExecutionTiming;
    let mut s = scheduler(2, 64, 8);
    let graphs = duration_graphs(2);
    s.admit(spec(65, 8)).unwrap();
    assert!(s.measured_graph_durations(&graphs).is_err());
    let plan = s.plan().unwrap();
    assert_eq!(s.estimated_duration_ns(&plan), Some(1000));
    for queued in [false, true] {
        s.observe_execution(
            &plan,
            ExecutionTiming {
                readiness: None,
                grammar_wait_ns: None,
                gpu_ns: [
                    Some(1100),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(1800),
                ],
                wall_ns: 100_000,
                queued,
            },
        );
    }
    assert_eq!(s.estimated_duration_ns(&plan), Some(1800));
    let mut same_graph = (*plan).clone();
    same_graph.lanes[0].start_position = 32769;
    same_graph.lanes[0].tokens = 1;
    assert_eq!(s.estimated_duration_ns(&same_graph), Some(1800));
    same_graph.batch_capacity = 2;
    assert_eq!(s.estimated_duration_ns(&same_graph), Some(1000));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            readiness: None,
            grammar_wait_ns: None,
            gpu_ns: [None; 16],
            wall_ns: 999_999,
            queued: false,
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(1800));
}

#[test]
fn readiness_correction_changes_shape_cost_without_changing_service_time() {
    use crate::execution::{ExecutionTiming, ReadinessIntervals};
    let mut costs = cost::ActionCosts::prepared(&duration_graphs(1), 16).unwrap();
    let step = ScheduledStep { draft_tokens: 0, kind: GraphKind::Decode, batch_capacity: 1, token_capacity: 1,
        packed_token_capacity: 0, mixed: None, lanes: vec![], requires_feedback: false };
    let timestamps = [1000u64, 3000, 3100].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<_>>();
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(10_000);
    gpu_ns[1] = Some(9_000);
    let mut timing = ExecutionTiming { gpu_ns, readiness: Some(ReadinessIntervals::decode(&timestamps).unwrap()),
        grammar_wait_ns: None, wall_ns: 12_000, queued: false };
    costs.observe(&step, timing);
    assert_eq!(costs.get(&step), Some(8_000));
    assert_eq!(cost::observed_duration_ns(timing), Some(12_000));
    timing.queued = true;
    timing.wall_ns = 100_000;
    costs.observe(&step, timing);
    assert_eq!(costs.get(&step), Some(8_000));
    assert_eq!(cost::observed_duration_ns(timing), Some(10_000));
    assert_eq!(timing.gpu_ns[0], Some(10_000));
}

#[test]
fn graph_duration_configuration_accepts_indeterminate_and_rejects_duplicates_atomically() {
    let mut s = scheduler(1, 64, 8);
    let mut graphs = duration_graphs(1);
    graphs[0].estimated_duration_ns = 0;
    s.graph_durations(&graphs).unwrap();
    graphs.push(graphs[0].clone());
    assert!(s.graph_durations(&graphs).is_err());
    s.admit(spec(65, 8)).unwrap();
    assert_eq!(s.estimated_duration_ns(&s.plan().unwrap()), Some(0));
}

#[test]
fn bad_intermediate_vector_token_does_not_partially_commit() {
    let (mut s, h) = speculative_scheduler(65, 32);
    let step = s.plan().unwrap();
    s.commit(&step, Fence(4)).unwrap();
    let mut bad = vector_records(h, 4, 67, 3, &[10, 11], 8, 1);
    bad[0].vector.as_mut().unwrap().tokens[0] = -2;
    assert!(s.complete(Fence(4), &bad, Default::default()).is_err());
    assert_eq!(s.request(h).unwrap().consumed_tokens, 65);
    assert_eq!(s.request(h).unwrap().generated_tokens, 1);
    assert_eq!(s.request(h).unwrap().tokens().len(), 66);
    s.complete(
        Fence(4),
        &vector_records(h, 4, 67, 3, &[10, 11], 8, 1),
        Default::default(),
    )
    .unwrap();
}

#[test]
fn fixed_and_adaptive_widths_are_independent_of_batch_capacity() {
    for active in [1, 2, 3, 4] {
        let mut s = scheduler(active, 64, 8);
        let widths = (1..=8).collect::<Vec<_>>();
        s.enable_speculation(&widths).unwrap();
        s.fixed_speculative_width(Some(7)).unwrap();
        let handles = (0..active)
            .map(|_| s.admit(spec(65, 32)).unwrap())
            .collect::<Vec<_>>();
        init(&mut s, 1);
        for (index, h) in handles.iter().enumerate() {
            let step = s.plan().unwrap();
            assert_eq!(step.kind, GraphKind::Prefill);
            let fence = 2 + 2 * index as u64;
            s.commit(&step, Fence(fence)).unwrap();
            s.complete(
                Fence(fence),
                &records(*h, fence, 65, 1, 9, 1),
                Default::default(),
            )
            .unwrap();
            retain_prompt(&mut s, fence + 1);
        }
        let step = s.plan().unwrap();
        let batch = active.next_power_of_two();
        let width = 7;
        assert_eq!((step.batch_capacity, step.token_capacity), (batch, width));
        assert!(!step.requires_feedback);
        s.speculative_fixed_width = None;
        s.refresh_speculative_catalog();
        for width in 1..=8 {
            let mut graphs = duration_graphs(active);
            graphs
                .iter_mut()
                .filter(|g| g.kind == GraphKind::Speculative && g.token_capacity == width)
                .for_each(|g| g.estimated_duration_ns = 1);
            s.costs = measured_costs(&graphs);
            assert_eq!(s.plan().unwrap().token_capacity, width);
        }
    }
}

#[test]
fn declared_model_capabilities_drive_state_slots_and_vision_buckets() {
    let capabilities = SchedulerCapabilities {
            completion_token_capacity: 16,        vocabulary: 32,
        page_tokens: 64,
        vision: crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 16,
            max_images: 2,
            patches_per_feature: 2,
            patch_capacities: vec![8, 32],
            patch_features: 0,
        },
        draft_pages_per_request: 1,
        completion_inputs: vec![],
        async_grammar_graphs: vec![],
            speculative_allocations: vec![],
        state_rows_per_request: None,
        core_parameters: vec![],
    };
    let limits = SchedulerLimits {
        request_slots: 1,
        max_active: 1,
        max_sequence_tokens: 2048,
        prefill_chunk_size: 512,
        pages: 8,
        snapshots: 2,
    };
    let mut s = RequestScheduler::new([1; 32], limits, capabilities.clone()).unwrap();
    s.measured_graph_durations(&duration_graphs(1)).unwrap();
    s.enable_speculation(&[1, 2]).unwrap();
    let handle = s
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 4],
            conditioning: vec![],
            max_new_tokens: 8,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    assert_eq!(s.request(handle).unwrap().state_slot, StateSlotId(1));
    assert!(s.set_vision_images(handle, &[16, 16, 4]).is_err());
    assert!(s.set_vision_images(handle, &[3]).is_err());
    s.set_vision_images(handle, &[4]).unwrap();
    init(&mut s, 1);
    let step = s.plan().unwrap();
    assert_eq!((step.kind, step.token_capacity), (GraphKind::Vision, 8));
    s.commit(&step, Fence(2)).unwrap();
    s.complete(
        Fence(2),
        &records(handle, 2, 0, 0, -1, 1),
        Default::default(),
    )
    .unwrap();
    let step = s.plan().unwrap();
    s.commit(&step, Fence(3)).unwrap();
    s.complete(
        Fence(3),
        &records(handle, 3, 4, 1, 7, 1),
        Default::default(),
    )
    .unwrap();
    retain_prompt(&mut s, 4);
    for bad in [
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 0,
            ..capabilities.clone()
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            draft_pages_per_request: 9,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            ..capabilities.clone()
        },
        SchedulerCapabilities {
            core_parameters: vec![
                crate::model::contract::CoreParameter {
                    name: "gain".into(),
                    default_value: 0.5,
                    range: None,
                },
                crate::model::contract::CoreParameter {
                    name: "gain".into(),
                    default_value: 0.5,
                    range: None,
                },
            ],
            ..capabilities
        },
    ] {
        assert!(RequestScheduler::new([1; 32], limits, bad).is_err());
    }
}

#[test]
fn scheduler_uses_only_loaded_verification_shapes() {
    for active in [1, 2, 3, 4] {
        let mut s = scheduler(active, 64, 8);
        s.enable_speculation(&[1, 2, 3, 4]).unwrap();
        let shapes: Vec<_> = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (4, 1)]
            .into_iter()
            .filter(|(batch, _)| *batch <= active.next_power_of_two())
            .collect();
        s.speculative_graphs(&shapes).unwrap();
        let handles = (0..active)
            .map(|_| s.admit(spec(65, 32)).unwrap())
            .collect::<Vec<_>>();
        init(&mut s, 1);
        for (index, h) in handles.iter().enumerate() {
            let step = s.plan().unwrap();
            let fence = 2 + 2 * index as u64;
            s.commit(&step, Fence(fence)).unwrap();
            s.complete(
                Fence(fence),
                &records(*h, fence, 65, 1, 9, 1),
                Default::default(),
            )
            .unwrap();
            retain_prompt(&mut s, fence + 1);
        }
        let step = s.plan().unwrap();
        assert!(shapes.contains(&(step.batch_capacity, step.token_capacity)));
        assert_eq!(step.kind, GraphKind::Speculative);
        s.commit(&step, Fence(12)).unwrap();
        let mut complete = vec![CompletionRecord::default(); 4];
        for h in &handles {
            complete[h.slot as usize] =
                vector_records(*h, 12, 66, 2, &[10], step.token_capacity as i64, 1)
                    [h.slot as usize].clone();
        }
        s.complete(Fence(12), &complete, Default::default())
            .unwrap();
        for h in handles.iter().skip(1) {
            s.cancel(*h).unwrap();
        }
        let step = s.plan().unwrap();
        assert!(shapes.contains(&(step.batch_capacity, step.token_capacity)));
        assert_eq!(s.request(handles[0]).unwrap().consumed_tokens, 66);
    }
}

#[test]
fn prefill_capacities_step_after_doubling_and_end_at_the_chunk() {
    let capacities = |chunk| super::prefill_capacities(chunk).collect::<Vec<_>>();
    assert_eq!(capacities(64), [64]);
    assert_eq!(capacities(1000), [256, 512, 1000]);
    assert_eq!(capacities(4096), [256, 512, 1024, 2048, 3072, 4096]);
    assert_eq!(capacities(8192), [256, 512, 1024, 2048, 4096, 6144, 8192]);
}

fn history(tokens: usize) -> PrefixHistory {
    let mut history = PrefixHistory::new([9; 32]);
    history
        .append(&(0..tokens as u32).collect::<Vec<_>>(), &[])
        .unwrap();
    history
}
fn free(scheduler: &RequestScheduler) -> (usize, usize) {
    (scheduler.free_page_count(), scheduler.free_snapshot_count())
}
fn host_scheduler(active: usize, pages: u32, snapshots: u32) -> RequestScheduler {
    let mut scheduler = scheduler(active, pages, snapshots);
    scheduler.enable_publications();
    scheduler
}
fn inbound(scheduler: &mut RequestScheduler, spec: RequestSpec, consumed: u64) -> Admitted {
    let plan = scheduler.plan_admission(&spec).unwrap();
    let key = plan.history().key_at(consumed).unwrap();
    let pages = (consumed / 64 - plan.resident_tokens() / 64) as usize;
    scheduler
        .admit_planned(
            spec,
            plan,
            Some(InboundRequest {
                key,
                consumed_tokens: consumed,
                pages,
            }),
        )
        .unwrap()
}
/// Publishes a 64-token prompt as a terminal checkpoint through the ordinary path.
fn seed_checkpoint(scheduler: &mut RequestScheduler, fence: u64) -> CheckpointId {
    let seed = scheduler.admit(spec(64, 1)).unwrap();
    init(scheduler, fence);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(fence + 1)).unwrap();
    scheduler
        .complete(
            Fence(fence + 1),
            &records(seed, fence + 1, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    freeze(scheduler, seed, fence + 2);
    scheduler.finish(seed).unwrap().unwrap()
}

#[test]
fn disabled_publication_tracking_keeps_gpu_reuse_without_allocating_a_notification_queue() {
    let mut scheduler = scheduler(1, 4, 2);
    for round in 0..32 {
        let checkpoint = seed_checkpoint(&mut scheduler, round * 3 + 1);
        assert_eq!(scheduler.stats().snapshot_publications, round + 1);
        assert_eq!(scheduler.publications.capacity(), 0);
        assert_eq!(scheduler.reused.capacity(), 0);
        assert!(scheduler.take_publications().is_empty());
        assert!(scheduler.take_reused().is_empty());
        let hit = scheduler.admit(spec(64, 2)).unwrap();
        let request = scheduler.request(hit).unwrap();
        assert_eq!(request.phase, RequestPhase::Restore);
        assert_eq!(request.prefix(), Some(checkpoint));
        assert_eq!(request.reused_prompt_tokens(), 64);
        scheduler.cancel(hit).unwrap();
        scheduler.ensure_resources(4, 2).unwrap();
        assert_eq!(free(&scheduler), (4, 2));
        assert_eq!(scheduler.stats().snapshot_evictions, round + 1);
    }
    let stats = scheduler.stats();
    assert_eq!((stats.cache_hits, stats.reused_tokens), (32, 32 * 64));
    assert_eq!(
        (
            stats.host_lookups,
            stats.host_hits,
            stats.host_reused_tokens
        ),
        (0, 0, 0)
    );
    assert!(scheduler.tickets.is_empty());
    assert_eq!(scheduler.tickets.capacity(), 0);
}

#[test]
fn inbound_request_waits_unscheduled_then_restores_like_a_gpu_prefix_hit() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let admitted = inbound(&mut scheduler, spec(65, 2), 64);
    let handle = admitted.handle;
    let ticket = admitted.ticket.unwrap();
    let key = history(65).key_at(64).unwrap();
    assert_eq!(ticket.key, key);
    assert_eq!(ticket.pages.len(), 1);
    assert_eq!(ticket.slot, scheduler.snapshot_slot(SnapshotId(0)));
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Inbound);
    assert_eq!(request.consumed_tokens, 64);
    assert_eq!(request.reused_prompt_tokens(), 64);
    assert!(request.prefix().is_none());
    assert!(request.prefix_snapshot().is_none());
    assert_eq!(request.pages().count(), 0);
    assert!(scheduler.plan().is_none());
    let stats = scheduler.stats();
    assert_eq!(
        (
            stats.active_requests,
            stats.inbound_waiting,
            stats.free_slots
        ),
        (1, 1, 1)
    );
    assert_eq!(
        (stats.cache_lookups, stats.cache_hits, stats.reused_tokens),
        (1, 0, 0)
    );
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (0, 0));
    // The ticket holds one page and one snapshot; the request holds one reserved
    // page; checkpoint retention reserves no destination yet.
    assert_eq!(free(&scheduler), (6, 3));
    assert!(scheduler.take_publications().is_empty());

    assert!(scheduler.finish_inbound(key, true).unwrap().is_empty());
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Restore);
    let restored = request.prefix().unwrap();
    assert_eq!(
        request
            .prefix_snapshot()
            .map(|s| scheduler.snapshot_slot(s)),
        Some(ticket.slot)
    );
    assert_eq!(request.pages().collect::<Vec<_>>(), ticket.pages);
    assert_eq!(request.consumed_tokens, 64);
    assert_eq!(request.reused_prompt_tokens(), 64);
    let checkpoint = scheduler.cache().checkpoint(restored).unwrap();
    assert_eq!(checkpoint.prefix(), key);
    assert!(checkpoint.ready());
    assert_eq!(checkpoint.tail_pages(), &ticket.pages[..]);
    assert_eq!(checkpoint.pin_count(), 1);
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (1, 64));
    assert_eq!(
        (
            stats.inbound_waiting,
            stats.snapshot_publications,
            stats.cached_checkpoints
        ),
        (0, 1, 1)
    );
    assert_eq!(free(&scheduler), (6, 3));
    assert_eq!(
        scheduler.take_publications(),
        vec![PublishedCheckpoint {
            capture_role: flare_selene::CaptureRole::Endpoint,
            id: restored,
            key,
            ancestors: Vec::new(),
            bucket: key.digest,
            chain_pages: ticket.pages.clone(),
            tail_pages: 1,
            slot: ticket.slot,
            prefill_saved_ns: 0,
        }]
    );
    assert!(scheduler.take_publications().is_empty());

    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (
            step.kind,
            step.lanes[0].start_position,
            step.lanes[0].tokens
        ),
        (GraphKind::Prefill, 64, 1)
    );
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 65, 1, 77, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    assert_eq!(
        scheduler.request(handle).unwrap().phase,
        RequestPhase::Decode
    );
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Decode);
    scheduler.commit(&step, Fence(4)).unwrap();
    scheduler
        .complete(
            Fence(4),
            &records(handle, 4, 66, 2, 78, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, handle, 5);
    let terminal = scheduler.finish(handle).unwrap().unwrap();
    let published = scheduler.take_publications();
    assert_eq!(published.len(), 1);
    let prompt = &published[0];
    assert_eq!(prompt.key, history(65).key_at(65).unwrap());
    assert_eq!(prompt.parent(), Some(key));
    assert_eq!(prompt.bucket, key.digest);
    assert_eq!(prompt.chain_pages, ticket.pages);
    assert_eq!(prompt.tail_pages, 0);
    assert_eq!(prompt.slot, scheduler.snapshot_slot(SnapshotId(1)));
    let end = scheduler.cache().checkpoint(terminal).unwrap();
    assert!(end.ready());
    assert_eq!(end.prefix().consumed_tokens, 66);
    assert_eq!(end.parent(), Some(prompt.id));
    // Three checkpoints own one page and three snapshots; evicting them frees every id.
    assert_eq!(free(&scheduler), (7, 1));
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
    assert!(scheduler.take_publications().is_empty());
}

#[test]
fn inbound_full_prompt_hit_resumes_without_prefill() {
    let mut scheduler = host_scheduler(1, 4, 2);
    let admitted = inbound(&mut scheduler, spec(64, 2), 64);
    let handle = admitted.handle;
    let ticket = admitted.ticket.unwrap();
    assert!(scheduler.request(handle).unwrap().prompt_snapshot.is_none());
    assert_eq!(free(&scheduler), (2, 1));
    scheduler.finish_inbound(ticket.key, true).unwrap();
    let restored = scheduler.request(handle).unwrap().prefix().unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].start_position),
        (GraphKind::Resume, 64)
    );
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, 64, 1, 77, 1),
            Default::default(),
        )
        .unwrap();
    assert_eq!(
        scheduler.request(handle).unwrap().phase,
        RequestPhase::Decode
    );
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Decode);
    scheduler.commit(&step, Fence(3)).unwrap();
    let mut timing = crate::execution::ExecutionTiming::default();
    timing.gpu_ns[0] = Some(1000);
    scheduler
        .complete(
            Fence(3),
            &records(handle, 3, 65, 2, 78, 2),
            timing,
        )
        .unwrap();
    assert_eq!(scheduler.request(handle).unwrap().checkpoints.productive_decode_ns, 1000);
    freeze(&mut scheduler, handle, 4);
    let terminal = scheduler.finish(handle).unwrap().unwrap();
    assert!(scheduler.cache().checkpoint(terminal).unwrap().ready());
    assert_eq!(
        scheduler
            .take_publications()
            .iter()
            .map(|p| (p.id, p.parent(), p.tail_pages, p.chain_pages.clone()))
            .collect::<Vec<_>>(),
        [(restored, None, 1, ticket.pages.clone())]
    );
    assert_eq!(free(&scheduler), (3, 0));
    scheduler.ensure_resources(4, 2).unwrap();
    assert_eq!(free(&scheduler), (4, 2));
}

#[test]
fn inbound_restore_above_a_resident_checkpoint_pins_the_ancestor_until_completion() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let ancestor = seed_checkpoint(&mut scheduler, 1);
    let ancestor_pages = scheduler.cache().page_chain(ancestor).unwrap();
    let ancestor_key = history(64).key_at(64).unwrap();
    let notices = scheduler.take_publications();
    assert_eq!(notices.len(), 1);
    assert_eq!((notices[0].id, notices[0].key, notices[0].parent(), notices[0].tail_pages),
        (ancestor, ancestor_key, None, 1));
    assert_eq!(notices[0].chain_pages, ancestor_pages);
    assert_eq!(free(&scheduler), (7, 3));
    let request = spec(130, 2);
    let plan = scheduler.plan_admission(&request).unwrap();
    assert_eq!(plan.resident_tokens(), 64);
    let key = plan.history().key_at(128).unwrap();
    let admitted = scheduler
        .admit_planned(
            request,
            plan,
            Some(InboundRequest {
                key,
                consumed_tokens: 128,
                pages: 1,
            }),
        )
        .unwrap();
    let handle = admitted.handle;
    let ticket = admitted.ticket.unwrap();
    assert_eq!(ticket.pages.len(), 1);
    let stats = scheduler.stats();
    assert_eq!(
        (stats.cache_lookups, stats.cache_hits, stats.reused_tokens),
        (2, 1, 64)
    );
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (0, 0));
    // Ticket: one page and one snapshot. Request: one page beyond the two
    // complete pages. Checkpoint retention has no reserved destination.
    assert_eq!(free(&scheduler), (5, 2));
    assert_eq!(
        scheduler.cache().checkpoint(ancestor).unwrap().pin_count(),
        1
    );
    assert!(scheduler.ensure_resources(8, 4).is_err());
    assert!(scheduler.cache().checkpoint(ancestor).is_ok());
    assert_eq!(scheduler.stats().snapshot_evictions, 0);
    assert_eq!(free(&scheduler), (5, 2));

    scheduler.finish_inbound(key, true).unwrap();
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (1, 64));
    let request = scheduler.request(handle).unwrap();
    let restored = request.prefix().unwrap();
    let mut chain = ancestor_pages.clone();
    chain.extend(&ticket.pages);
    assert_eq!(request.pages().collect::<Vec<_>>(), chain);
    assert_eq!(request.consumed_tokens, 128);
    assert_eq!(request.reused_prompt_tokens(), 128);
    assert_eq!(request.phase, RequestPhase::Restore);
    let checkpoint = scheduler.cache().checkpoint(restored).unwrap();
    assert_eq!(checkpoint.parent(), Some(ancestor));
    assert_eq!(checkpoint.tail_pages(), &ticket.pages[..]);
    assert_eq!(checkpoint.pin_count(), 1);
    // The ticket's pin is released; the waiter's pin on the child reaches the ancestor.
    assert_eq!(
        scheduler.cache().checkpoint(ancestor).unwrap().pin_count(),
        1
    );
    assert_eq!(
        scheduler.take_publications(),
        vec![PublishedCheckpoint {
            capture_role: flare_selene::CaptureRole::Endpoint,
            id: restored,
            key,
            ancestors: vec![ancestor_key],
            bucket: key.digest,
            chain_pages: chain.clone(),
            tail_pages: 1,
            slot: ticket.slot,
            prefill_saved_ns: 0,
        }]
    );
    init(&mut scheduler, 4);
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (
            step.kind,
            step.lanes[0].start_position,
            step.lanes[0].tokens
        ),
        (GraphKind::Prefill, 128, 2)
    );
    scheduler.commit(&step, Fence(5)).unwrap();
    scheduler
        .complete(
            Fence(5),
            &records(handle, 5, 130, 1, 77, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 6);
    let published = scheduler.take_publications();
    assert_eq!(published.len(), 1);
    assert_eq!(
        (
            published[0].key,
            published[0].parent(),
            published[0].bucket,
            published[0].tail_pages,
            &published[0].chain_pages
        ),
        (
            history(130).key_at(130).unwrap(),
            Some(key),
            key.digest,
            0,
            &chain
        )
    );
    scheduler.cancel(handle).unwrap();
    assert_eq!(
        scheduler.cache().checkpoint(ancestor).unwrap().pin_count(),
        0
    );
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
}

#[test]
fn finish_inbound_attaches_to_an_existing_checkpoint_and_frees_the_ticket() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let cold = scheduler.admit(spec(64, 1)).unwrap();
    let admitted = inbound(&mut scheduler, spec(64, 2), 64);
    let ticket = admitted.ticket.unwrap();
    // The cold request prefills the same prefix and publishes it first; the
    // inbound request never appears in a step.
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.lanes.len(), 1);
    assert_eq!(step.lanes[0].request, cold);
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(cold, 2, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, cold, 3);
    let existing = scheduler.finish(cold).unwrap().unwrap();
    assert_eq!(
        scheduler.cache().checkpoint(existing).unwrap().prefix(),
        ticket.key
    );
    let notices = scheduler.take_publications();
    assert_eq!(notices.len(), 1);
    assert_eq!((notices[0].id, notices[0].key), (existing, ticket.key));
    let before = free(&scheduler);
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    assert_eq!(free(&scheduler), (before.0 + 1, before.1 + 1));
    let request = scheduler.request(admitted.handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Restore);
    assert_eq!(request.prefix(), Some(existing));
    assert_eq!(
        request.prefix_snapshot(),
        Some(scheduler.cache().checkpoint(existing).unwrap().snapshot())
    );
    assert_eq!(
        request.pages().collect::<Vec<_>>(),
        scheduler.cache().page_chain(existing).unwrap()
    );
    assert_eq!(
        scheduler.cache().checkpoint(existing).unwrap().pin_count(),
        1
    );
    assert_eq!(scheduler.stats().cached_checkpoints, 1);
    assert!(scheduler.take_publications().is_empty());
    assert!(scheduler.finish_inbound(ticket.key, true).is_err());
    init(&mut scheduler, 4);
    assert_eq!(scheduler.plan().unwrap().kind, GraphKind::Resume);
    scheduler.cancel(admitted.handle).unwrap();
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
}

#[test]
fn inbound_alias_backing_survives_cancellation_until_transfer_completion() {
    for success in [false, true] {
        let mut scheduler = host_scheduler(2, 16, 2);
        scheduler.share_snapshot_pages(&[8..12, 10..14]).unwrap();
        let first = inbound(&mut scheduler, spec(65, 2), 64);
        let ticket = first.ticket.unwrap();
        let second = inbound(&mut scheduler, spec(66, 2), 64);
        assert!(second.ticket.is_none());
        assert_eq!(free(&scheduler), (9, 1));
        scheduler.cancel(first.handle).unwrap();
        scheduler.cancel(second.handle).unwrap();
        assert_eq!(free(&scheduler), (11, 1));
        assert_eq!(scheduler.stats().snapshot_backing_pages, 4);
        scheduler.finish_inbound(ticket.key, success).unwrap();
        let stats = scheduler.stats();
        assert_eq!((stats.host_hits, stats.host_reused_tokens), (0, 0));
        if success {
            assert_eq!(scheduler.stats().snapshot_backing_pages, 4);
            scheduler.ensure_resources(16, 0).unwrap();
        }
        assert_eq!(free(&scheduler), (16, 2));
        assert_eq!(scheduler.stats().snapshot_backing_pages, 0);
    }
}

#[test]
fn failed_inbound_frees_the_ticket_and_returns_waiters_for_readmission() {
    let mut scheduler = host_scheduler(2, 8, 6);
    let first = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = first.ticket.unwrap();
    let second = inbound(&mut scheduler, spec(66, 2), 64);
    assert!(second.ticket.is_none());
    assert_eq!(scheduler.stats().inbound_waiting, 2);
    assert_eq!(scheduler.stats().free_slots, 0);
    // Ticket: one page and one snapshot. Each waiter holds one page.
    assert_eq!(free(&scheduler), (5, 5));
    let returned = scheduler.finish_inbound(ticket.key, false).unwrap();
    assert_eq!(returned, [first.handle, second.handle]);
    assert!(scheduler.request(first.handle).is_err());
    assert!(scheduler.request(second.handle).is_err());
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (0, 0));
    assert_eq!(
        (
            stats.active_requests,
            stats.inbound_waiting,
            stats.free_slots,
            stats.retiring_slots,
            stats.cached_checkpoints
        ),
        (0, 0, 2, 0, 0)
    );
    assert_eq!(free(&scheduler), (8, 6));
    assert!(scheduler.finish_inbound(ticket.key, false).is_err());
    assert!(scheduler.take_publications().is_empty());
    let again = scheduler.admit(spec(65, 2)).unwrap();
    assert_eq!(
        scheduler.request(again).unwrap().phase,
        RequestPhase::Initialize
    );
}

#[test]
fn inbound_waiters_count_only_the_tokens_above_their_admission_prefix() {
    let mut scheduler = host_scheduler(2, 16, 6);
    let first = inbound(&mut scheduler, spec(129, 2), 128);
    let ticket = first.ticket.unwrap();
    seed_checkpoint(&mut scheduler, 1);
    let second = inbound(&mut scheduler, spec(130, 2), 128);
    assert!(second.ticket.is_none());
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (0, 0));
    scheduler.finish_inbound(ticket.key, true).unwrap();
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (2, 192));
    for handle in [first.handle, second.handle] {
        assert_eq!(scheduler.request(handle).unwrap().phase, RequestPhase::Restore);
    }
}

#[test]
fn waiters_sharing_one_ticket_restore_together_and_both_complete() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let first = inbound(&mut scheduler, spec(65, 1), 64);
    let ticket = first.ticket.unwrap();
    let second = inbound(&mut scheduler, spec(66, 1), 64);
    assert!(second.ticket.is_none());
    let stats = scheduler.stats();
    assert_eq!(
        (
            stats.host_hits,
            stats.host_reused_tokens,
            stats.inbound_waiting
        ),
        (0, 0, 2)
    );
    assert_eq!(free(&scheduler), (5, 3));
    assert!(scheduler.plan().is_none());
    scheduler.finish_inbound(ticket.key, true).unwrap();
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (2, 128));
    assert!(scheduler.finish_inbound(ticket.key, true).is_err());
    let stats = scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (2, 128));
    let restored = scheduler.request(first.handle).unwrap().prefix().unwrap();
    assert_eq!(
        scheduler.request(second.handle).unwrap().prefix(),
        Some(restored)
    );
    assert_eq!(
        scheduler.cache().checkpoint(restored).unwrap().pin_count(),
        2
    );
    for handle in [first.handle, second.handle] {
        let request = scheduler.request(handle).unwrap();
        assert_eq!(request.phase, RequestPhase::Restore);
        assert_eq!(request.pages().collect::<Vec<_>>(), ticket.pages);
        assert_eq!(request.consumed_tokens, 64);
    }
    init(&mut scheduler, 1);
    let step = scheduler.phase_plan(GraphKind::Prefill, Some(first.handle));
    assert_eq!(
        (step.kind, step.lanes[0].request),
        (GraphKind::Prefill, first.handle)
    );
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(first.handle, 2, 65, 1, 77, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, first.handle, 3);
    let first_terminal = scheduler.finish(first.handle).unwrap().unwrap();
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].request, step.lanes[0].tokens),
        (GraphKind::Prefill, second.handle, 2)
    );
    scheduler.commit(&step, Fence(4)).unwrap();
    scheduler
        .complete(
            Fence(4),
            &records(second.handle, 4, 66, 1, 78, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, second.handle, 5);
    let second_terminal = scheduler.finish(second.handle).unwrap().unwrap();
    assert_ne!(first_terminal, second_terminal);
    for terminal in [first_terminal, second_terminal] {
        assert_eq!(
            scheduler.cache().checkpoint(terminal).unwrap().parent(),
            Some(restored)
        );
    }
    assert_eq!(
        scheduler.cache().checkpoint(restored).unwrap().pin_count(),
        0
    );
    assert_eq!(
        scheduler
            .take_publications()
            .iter()
            .map(|p| (p.id, p.parent()))
            .collect::<Vec<_>>(),
        [(restored, None),
            (first_terminal, Some(ticket.key)),
            (second_terminal, Some(ticket.key))]
    );
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
}

#[test]
fn cancelled_inbound_waiter_leaves_ticket_resources_until_finish_inbound() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let admitted = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = admitted.ticket.unwrap();
    let demand_epoch = scheduler.request(admitted.handle).unwrap().checkpoint_accounting().demand_epoch;
    scheduler.cancel(admitted.handle).unwrap();
    assert!(scheduler.request(admitted.handle).is_err());
    let stats = scheduler.stats();
    assert_eq!(
        (
            stats.active_requests,
            stats.inbound_waiting,
            stats.free_slots,
            stats.retiring_slots
        ),
        (0, 0, 2, 0)
    );
    assert_eq!(free(&scheduler), (7, 3));
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    let published = scheduler.take_publications();
    assert_eq!(published.len(), 1);
    let restored = published[0].id;
    assert_eq!(scheduler.cache().checkpoint(restored).unwrap().retention_rank(),
        RetentionRank { use_epoch: demand_epoch, role: RetentionRole::Endpoint, consumed_tokens: 64 });
    assert_eq!(published[0].chain_pages, ticket.pages);
    assert_eq!(
        scheduler.cache().checkpoint(restored).unwrap().pin_count(),
        0
    );
    assert_eq!(free(&scheduler), (7, 3));
    let hit = scheduler.admit(spec(65, 2)).unwrap();
    let request = scheduler.request(hit).unwrap();
    assert_eq!(request.prefix(), Some(restored));
    assert_eq!(request.phase, RequestPhase::Restore);
    assert_eq!(request.pages().collect::<Vec<_>>(), ticket.pages);
    scheduler.cancel(hit).unwrap();
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));

    let admitted = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = admitted.ticket.unwrap();
    scheduler.cancel(admitted.handle).unwrap();
    assert_eq!(free(&scheduler), (7, 3));
    assert!(
        scheduler
            .finish_inbound(ticket.key, false)
            .unwrap()
            .is_empty()
    );
    assert_eq!(free(&scheduler), (8, 4));
    assert_eq!(scheduler.stats().cached_checkpoints, 0);
}

fn publish_distinct_prompt(
    scheduler: &mut RequestScheduler,
    offset: u32,
    fence: u64,
) -> CheckpointId {
    let mut request = spec(64, 1);
    request.prompt = (offset..offset + 64).collect();
    let handle = scheduler.admit(request).unwrap();
    init(scheduler, fence);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(fence + 1)).unwrap();
    scheduler
        .complete(
            Fence(fence + 1),
            &records(handle, fence + 1, 64, 1, 88, 2),
            Default::default(),
        )
        .unwrap();
    freeze(scheduler, handle, fence + 2);
    scheduler.finish(handle).unwrap().unwrap()
}

#[test]
fn finish_inbound_fresh_admission_protects_restored_checkpoint_over_cold_scan() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let admitted = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = admitted.ticket.unwrap();
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    let restored = scheduler.request(admitted.handle).unwrap().prefix().unwrap();
    // Cancel before inference so `retire` unpins `restored` without refreshing recency.
    scheduler.cancel(admitted.handle).unwrap();

    // A newer un-reused cold scan finishes at a higher epoch but remains probationary.
    let scan = publish_distinct_prompt(&mut scheduler, 1000, 1);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, scan);
    assert!(scheduler.cache().checkpoint(restored).is_ok());
}

#[test]
fn finish_inbound_preempted_and_cancelled_tickets_remain_probationary() {
    // 1. All waiters cancelled before transfer completion -> plain touch (probationary).
    let mut scheduler = host_scheduler(2, 8, 4);
    let admitted = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = admitted.ticket.unwrap();
    scheduler.cancel(admitted.handle).unwrap();
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    let restored = scheduler.take_publications()[0].id;
    let scan = publish_distinct_prompt(&mut scheduler, 1000, 1);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, restored);
    assert!(scheduler.cache().checkpoint(scan).is_ok());

    // 2. Preempted re-admission carrying prior CheckpointAccounting -> plain touch (probationary).
    let mut scheduler = host_scheduler(2, 8, 4);
    let prior = scheduler.admit(spec(65, 2)).unwrap();
    let accounting = scheduler
        .request(prior)
        .unwrap()
        .checkpoint_accounting()
        .clone();
    scheduler.cancel(prior).unwrap();
    let request = spec(65, 2);
    let plan = scheduler.plan_admission(&request).unwrap();
    let key = plan.history().key_at(64).unwrap();
    let readmitted = scheduler
        .admit_planned_with_checkpoint_accounting(
            request,
            plan,
            Some(InboundRequest {
                key,
                consumed_tokens: 64,
                pages: 1,
            }),
            Some(accounting),
        )
        .unwrap();
    let ticket = readmitted.ticket.unwrap();
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    let restored = scheduler
        .request(readmitted.handle)
        .unwrap()
        .prefix()
        .unwrap();
    scheduler.cancel(readmitted.handle).unwrap();
    let scan = publish_distinct_prompt(&mut scheduler, 2000, 1);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, restored);
    assert!(scheduler.cache().checkpoint(scan).is_ok());
}

#[test]
fn finish_inbound_cancelling_fresh_waiter_leaves_preempted_waiter_probationary() {
    let mut scheduler = host_scheduler(3, 8, 4);
    let prior = scheduler.admit(spec(65, 2)).unwrap();
    let accounting = scheduler
        .request(prior)
        .unwrap()
        .checkpoint_accounting()
        .clone();
    scheduler.cancel(prior).unwrap();

    let fresh = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = fresh.ticket.unwrap();

    let request = spec(65, 2);
    let plan = scheduler.plan_admission(&request).unwrap();
    let key = plan.history().key_at(64).unwrap();
    assert_eq!(key, ticket.key);
    let preempted = scheduler
        .admit_planned_with_checkpoint_accounting(
            request,
            plan,
            Some(InboundRequest {
                key,
                consumed_tokens: 64,
                pages: 1,
            }),
            Some(accounting),
        )
        .unwrap();
    assert!(preempted.ticket.is_none());

    // Cancel the fresh waiter before transfer completion; only the preempted waiter remains.
    scheduler.cancel(fresh.handle).unwrap();
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    let restored = scheduler
        .request(preempted.handle)
        .unwrap()
        .prefix()
        .unwrap();
    scheduler.cancel(preempted.handle).unwrap();

    let scan = publish_distinct_prompt(&mut scheduler, 3000, 1);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, restored);
    assert!(scheduler.cache().checkpoint(scan).is_ok());
}

#[test]
fn finish_inbound_existing_checkpoint_requires_live_fresh_waiter_for_promotion() {
    // 1. Waiterless restore matching an existing probationary checkpoint refreshes recency only.
    let mut scheduler = host_scheduler(2, 8, 4);
    let waiterless = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = waiterless.ticket.unwrap();
    scheduler.cancel(waiterless.handle).unwrap();
    let existing = publish_distinct_prompt(&mut scheduler, 0, 1);
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    assert_eq!(scheduler.stats().cached_checkpoints, 1);
    let scan = publish_distinct_prompt(&mut scheduler, 4000, 10);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, existing);
    assert!(scheduler.cache().checkpoint(scan).is_ok());

    // 2. Preempted-only restore matching an existing probationary checkpoint refreshes recency only.
    let mut scheduler = host_scheduler(2, 8, 4);
    let prior = scheduler.admit(spec(65, 2)).unwrap();
    let accounting = scheduler
        .request(prior)
        .unwrap()
        .checkpoint_accounting()
        .clone();
    scheduler.cancel(prior).unwrap();
    let request = spec(65, 2);
    let plan = scheduler.plan_admission(&request).unwrap();
    let key = plan.history().key_at(64).unwrap();
    let preempted = scheduler
        .admit_planned_with_checkpoint_accounting(
            request,
            plan,
            Some(InboundRequest {
                key,
                consumed_tokens: 64,
                pages: 1,
            }),
            Some(accounting),
        )
        .unwrap();
    let ticket = preempted.ticket.unwrap();
    let existing = publish_distinct_prompt(&mut scheduler, 0, 1);
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        scheduler.request(preempted.handle).unwrap().prefix(),
        Some(existing)
    );
    scheduler.cancel(preempted.handle).unwrap();
    let scan = publish_distinct_prompt(&mut scheduler, 5000, 10);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, existing);
    assert!(scheduler.cache().checkpoint(scan).is_ok());

    // 3. Live fresh waiter matching an existing probationary checkpoint promotes it.
    let mut scheduler = host_scheduler(2, 8, 4);
    let fresh = inbound(&mut scheduler, spec(65, 2), 64);
    let ticket = fresh.ticket.unwrap();
    let existing = publish_distinct_prompt(&mut scheduler, 0, 1);
    assert!(
        scheduler
            .finish_inbound(ticket.key, true)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        scheduler.request(fresh.handle).unwrap().prefix(),
        Some(existing)
    );
    scheduler.cancel(fresh.handle).unwrap();
    let scan = publish_distinct_prompt(&mut scheduler, 6000, 10);
    let evicted = scheduler.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evicted.retired[0].checkpoint, scan);
    assert!(scheduler.cache().checkpoint(existing).is_ok());
}

#[test]
fn invalid_inbound_requests_reserve_nothing_and_planned_admission_matches_admit() {
    let mut scheduler = host_scheduler(1, 8, 4);
    let request = spec(65, 2);
    let key = history(65).key_at(64).unwrap();
    let root = history(65).key_at(0).unwrap();
    for inbound in [
        InboundRequest {
            key,
            consumed_tokens: 65,
            pages: 1,
        },
        InboundRequest {
            key: PrefixKey {
                consumed_tokens: 64,
                digest: [0; 16],
            },
            consumed_tokens: 64,
            pages: 1,
        },
        InboundRequest {
            key,
            consumed_tokens: 64,
            pages: 2,
        },
        InboundRequest {
            key: root,
            consumed_tokens: 0,
            pages: 0,
        },
    ] {
        let plan = scheduler.plan_admission(&request).unwrap();
        assert!(
            scheduler
                .admit_planned(request.clone(), plan, Some(inbound))
                .is_err()
        );
        assert_eq!(free(&scheduler), (8, 4));
        assert_eq!(scheduler.stats().active_requests, 0);
    }
    assert_eq!(scheduler.stats().host_hits, 0);
    let plan = scheduler.plan_admission(&request).unwrap();
    assert_eq!(plan.resident_tokens(), 0);
    // Lookups count once per admitted request; the failed attempts above count none.
    assert_eq!(scheduler.stats().cache_lookups, 0);
    assert_eq!(scheduler.stats().cache_lookup_tokens, 0);
    let admitted = scheduler
        .admit_planned(request.clone(), plan, None)
        .unwrap();
    assert!(admitted.ticket.is_none());
    assert_eq!(scheduler.stats().cache_lookups, 1);
    assert_eq!(
        scheduler.stats().cache_lookup_tokens,
        request.prompt.len() as u64
    );
    let live = scheduler.request(admitted.handle).unwrap();
    assert_eq!(live.phase, RequestPhase::Initialize);
    assert_eq!(live.consumed_tokens, 0);
    assert!(scheduler.plan_admission(&request).is_err());
    scheduler.cancel(admitted.handle).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
}

#[test]
fn prefix_cache_reset_counts_only_evicted_checkpoints_across_resets() {
    let mut scheduler = scheduler(1, 8, 4);
    let pinned = seed_checkpoint(&mut scheduler, 1);
    scheduler.pin_checkpoint(pinned).unwrap();
    publish_distinct_prompt(&mut scheduler, 100, 4);
    publish_distinct_prompt(&mut scheduler, 200, 7);

    let report = scheduler.reset_prefix_cache().unwrap();
    assert_eq!(report.evicted_checkpoints, 2);
    assert_eq!(report.remaining_checkpoints, 1);
    assert_eq!(scheduler.stats().snapshot_evictions, 2);

    scheduler.reset_prefix_cache().unwrap();
    assert_eq!(scheduler.stats().snapshot_evictions, 2);
    scheduler.unpin_checkpoint(pinned).unwrap();
    scheduler.reset_prefix_cache().unwrap();
    assert_eq!(scheduler.stats().snapshot_evictions, 3);
}

#[test]
fn pinned_checkpoints_survive_eviction_pressure_until_unpinned() {
    let mut scheduler = host_scheduler(1, 4, 2);
    let checkpoint = seed_checkpoint(&mut scheduler, 1);
    assert_eq!(free(&scheduler), (3, 1));
    assert!(scheduler.unpin_checkpoint(checkpoint).is_err());
    scheduler.pin_checkpoint(checkpoint).unwrap();
    assert_eq!(
        scheduler
            .cache()
            .checkpoint(checkpoint)
            .unwrap()
            .pin_count(),
        1
    );
    let mut request = spec(193, 1);
    request.prompt.fill(9);
    assert!(scheduler.admit(request.clone()).is_err());
    assert!(scheduler.ensure_resources(4, 2).is_err());
    assert!(scheduler.cache().checkpoint(checkpoint).is_ok());
    assert_eq!(scheduler.stats().snapshot_evictions, 0);
    scheduler.unpin_checkpoint(checkpoint).unwrap();
    scheduler.ensure_resources(4, 2).unwrap();
    assert!(scheduler.cache().checkpoint(checkpoint).is_err());
    assert_eq!(free(&scheduler), (4, 2));
    assert!(scheduler.pin_checkpoint(checkpoint).is_err());
    let admitted = scheduler.admit(request).unwrap();
    scheduler.cancel(admitted).unwrap();
    // A checkpoint retired before its publication is taken is omitted.
    assert!(scheduler.take_publications().is_empty());
    scheduler.record_host_lookup();
    scheduler.record_host_lookup();
    assert_eq!(scheduler.stats().host_lookups, 2);
}

fn prefill_to_publication_boundary(tokens: usize, boundary: usize) -> (RequestScheduler, RequestHandle) {
    let mut scheduler = host_scheduler(1, 8, 4);
    permissive_checkpoint_costs(&mut scheduler, 1, Some(STANDARD_PREFILL_CAPACITIES));
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![boundary],
            ..spec(tokens, 2)
        })
        .unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!((step.kind, step.lanes[0].tokens), (GraphKind::Prefill, boundary));
    scheduler.commit(&step, Fence(2)).unwrap();
    scheduler
        .complete(
            Fence(2),
            &records(handle, 2, boundary as i64, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    (scheduler, handle)
}

#[test]
fn take_publications_reports_boundaries_and_defers_terminals() {
    let (mut scheduler, handle) = prefill_to_publication_boundary(130, 64);
    let history = history(130);
    assert!(scheduler.take_publications().is_empty());
    let first_page = scheduler
        .request(handle)
        .unwrap()
        .pages()
        .collect::<Vec<_>>();
    assert_eq!(first_page.len(), 1);
    retain_prompt(&mut scheduler, 3);
    let system = scheduler.request(handle).unwrap().prefix().unwrap();
    assert_eq!(
        scheduler.take_publications(),
        vec![PublishedCheckpoint {
            capture_role: flare_selene::CaptureRole::Anchor,
            id: system,
            key: history.key_at(64).unwrap(),
            ancestors: Vec::new(),
            bucket: history.key_at(64).unwrap().digest,
            chain_pages: first_page.clone(),
            tail_pages: 1,
            slot: scheduler.snapshot_slot(scheduler.cache().checkpoint(system).unwrap().snapshot()),
            prefill_saved_ns: 0,
        }]
    );
    let step = scheduler.plan().unwrap();
    assert_eq!(
        (
            step.kind,
            step.lanes[0].start_position,
            step.lanes[0].tokens
        ),
        (GraphKind::Prefill, 64, 66)
    );
    scheduler.commit(&step, Fence(4)).unwrap();
    scheduler
        .complete(
            Fence(4),
            &records(handle, 4, 130, 1, 77, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 5);
    let prompt = scheduler.request(handle).unwrap().prefix().unwrap();
    let pages = scheduler
        .request(handle)
        .unwrap()
        .pages()
        .collect::<Vec<_>>();
    assert_eq!(pages.len(), 3);
    assert_eq!(pages[0], first_page[0]);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Decode);
    scheduler.commit(&step, Fence(6)).unwrap();
    scheduler
        .complete(
            Fence(6),
            &records(handle, 6, 131, 2, 78, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, handle, 7);
    let terminal = scheduler.finish(handle).unwrap().unwrap();
    let published = scheduler.take_publications();
    assert_eq!(
        published,
        vec![PublishedCheckpoint {
            capture_role: flare_selene::CaptureRole::Endpoint,
            id: prompt,
            key: history.key_at(130).unwrap(),
            ancestors: vec![history.key_at(64).unwrap()],
            bucket: history.key_at(128).unwrap().digest,
            chain_pages: pages[..2].to_vec(),
            tail_pages: 1,
            slot: scheduler.snapshot_slot(scheduler.cache().checkpoint(prompt).unwrap().snapshot()),
            prefill_saved_ns: 0,
        }]
    );
    let terminal = scheduler.cache().checkpoint(terminal).unwrap();
    assert!(terminal.ready());
    assert_eq!(terminal.prefix().consumed_tokens, 131);
    assert!(terminal.tail_pages().is_empty());
    assert!(scheduler.take_publications().is_empty());
    assert_eq!(free(&scheduler), (6, 1));
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
}

#[test]
fn a_publication_lists_a_same_page_prompt_end_ahead_of_its_anchor() {
    // The Anchor at 70 tokens, the prompt-end Endpoint at 100 and the terminal at 101
    // all lie on one page. A host tier that holds only the prompt-end, or only the
    // Anchor, links under what it holds.
    let (mut scheduler, handle) = prefill_to_publication_boundary(100, 70);
    let history = history(100);
    retain_prompt(&mut scheduler, 3);
    let anchor = history.key_at(70).unwrap();
    let published = scheduler.take_publications();
    assert_eq!(published.len(), 1);
    assert_eq!(published[0].key, anchor);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(4)).unwrap();
    scheduler
        .complete(
            Fence(4),
            &records(handle, 4, 100, 1, 77, 1),
            Default::default(),
        )
        .unwrap();
    retain_prompt(&mut scheduler, 5);
    let prompt_end = history.key_at(100).unwrap();
    let published = scheduler.take_publications();
    assert_eq!(published.len(), 1);
    assert_eq!(published[0].key, prompt_end);
    assert_eq!(published[0].ancestors, [anchor]);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Decode);
    scheduler.commit(&step, Fence(6)).unwrap();
    scheduler
        .complete(
            Fence(6),
            &records(handle, 6, 101, 2, 78, 2),
            Default::default(),
        )
        .unwrap();
    freeze(&mut scheduler, handle, 7);
    let terminal = scheduler.finish(handle).unwrap().unwrap();
    let publication = scheduler.publication(terminal).unwrap();
    assert_eq!(publication.key.consumed_tokens, 101);
    assert_eq!(publication.parent(), Some(prompt_end));
    // The prompt-end shares its parent's page and is still listed, before the Anchor.
    assert_eq!(publication.ancestors, [prompt_end, anchor]);
    assert_eq!(publication.tail_pages, 0);
}

#[test]
fn shutdown_release_drops_inbound_tickets_and_their_ancestor_pins() {
    let mut scheduler = host_scheduler(2, 8, 4);
    let ancestor = seed_checkpoint(&mut scheduler, 1);
    let admitted = inbound(&mut scheduler, spec(130, 2), 128);
    let ticket = admitted.ticket.unwrap();
    assert_eq!(free(&scheduler), (5, 2));
    assert_eq!(
        scheduler.cache().checkpoint(ancestor).unwrap().pin_count(),
        1
    );
    scheduler
        .release_after_shutdown(&Shutdown {
            drained: true,
            error: None,
        })
        .unwrap();
    assert!(scheduler.request(admitted.handle).is_err());
    assert!(scheduler.finish_inbound(ticket.key, true).is_err());
    assert_eq!(
        scheduler.cache().checkpoint(ancestor).unwrap().pin_count(),
        0
    );
    assert_eq!(free(&scheduler), (7, 3));
    scheduler.ensure_resources(8, 4).unwrap();
    assert_eq!(free(&scheduler), (8, 4));
}

/// Plans, commits, and completes one step: state transfers complete as copies, and every
/// other lane consumes its tokens and samples one more.
fn sample_round(scheduler: &mut RequestScheduler, fence: u64) -> ScheduledStep {
    let plan = scheduler.plan().unwrap();
    let step = plan.step.clone();
    scheduler.commit(&plan, Fence(fence)).unwrap();
    if matches!(
        step.kind,
        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
    ) {
        let completions = state_records(scheduler, &step, fence);
        scheduler
            .complete(Fence(fence), &completions, Default::default())
            .unwrap();
        return step;
    }
    let mut output = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        let request = scheduler.request(lane.request).unwrap();
        output[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
            generated_tokens: request.generated_tokens as i64 + 1,
            token_id: 100,
            status: 1,
            ..Default::default()
        };
    }
    scheduler
        .complete(Fence(fence), &output, Default::default())
        .unwrap();
    step
}

fn growable(tokens: usize, max_new: u32) -> RequestSpec {
    RequestSpec {
        growable_output: true,
        ..spec(tokens, max_new)
    }
}

#[test]
fn growable_requests_reserve_a_page_of_output_and_grow_while_decoding() {
    let mut scheduler = scheduler(2, 4, 4);
    let handle = scheduler.admit(growable(60, 400)).unwrap();
    // The prompt and one page of output, not the eight pages its output limit spans.
    assert_eq!(scheduler.free_page_count(), 2);
    init(&mut scheduler, 1);
    let mut fence = 2;
    while scheduler.request(handle).unwrap().consumed_tokens < 70 {
        sample_round(&mut scheduler, fence);
        fence += 1;
    }
    // Two rounds and a page ahead of its position, the request took a third page.
    assert_eq!(scheduler.free_page_count(), 1);
    // A request without an output limit waits for pages instead of reserving them.
    assert!(scheduler.admit(growable(60, 400)).is_err());
    assert_eq!(scheduler.stats().preemptions, 0);
}

#[test]
fn starved_growable_request_preempts_the_newest_and_resumes_from_its_checkpoint() {
    let mut scheduler = scheduler(2, 6, 4);
    scheduler.enable_publications();
    let older = scheduler.admit(growable(60, 400)).unwrap();
    let newer = scheduler.admit(growable(60, 400)).unwrap();
    assert_eq!(scheduler.free_page_count(), 2);
    let mut fence = 1;
    while !scheduler.request(newer).unwrap().preempted() {
        sample_round(&mut scheduler, fence);
        fence += 1;
        assert!(fence < 1000, "no request ran out of pages");
    }
    // The pool cannot hold both histories; the newest growable request yields its pages.
    assert!(!scheduler.request(older).unwrap().preempted());
    let request = scheduler.request(newer).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(scheduler.stats().preemptions, 1);
    let tokens = request.tokens().to_vec();
    let remaining = 400 - request.generated_tokens;
    freeze(&mut scheduler, newer, fence);
    scheduler.take_publications();
    let checkpoint = scheduler.finish(newer).unwrap().unwrap();
    assert_eq!(
        scheduler
            .take_publications()
            .iter()
            .map(|p| p.id)
            .collect::<Vec<_>>(),
        [checkpoint]
    );
    scheduler.cancel(older).unwrap();
    // Readmitting the history restores the published checkpoint instead of recomputing it.
    let resumed = scheduler
        .admit(RequestSpec {
            prompt: tokens,
            growable_output: true,
            ..spec(1, remaining)
        })
        .unwrap();
    let request = scheduler.request(resumed).unwrap();
    assert_eq!(request.phase, RequestPhase::Restore);
    assert_eq!(request.prefix(), Some(checkpoint));
}

#[test]
fn growable_request_longer_than_the_pool_finishes_instead_of_yielding() {
    let mut scheduler = scheduler(1, 4, 4);
    let handle = scheduler.admit(growable(60, 400)).unwrap();
    let mut fence = 1;
    while scheduler.request(handle).unwrap().phase != RequestPhase::Finishing {
        sample_round(&mut scheduler, fence);
        fence += 1;
        assert!(fence < 1000, "the request never finished");
    }
    // Four pages hold 256 positions; it ends there, not through repeated preemption.
    let request = scheduler.request(handle).unwrap();
    assert!(!request.preempted() && request.consumed_tokens + 2 > 4 * 64);
    assert_eq!(scheduler.stats().preemptions, 0);
    scheduler.finish(handle).unwrap();
    // Admission rejects a prompt that the whole pool cannot hold instead of queueing it.
    let error = scheduler.admit(growable(4 * 64, 10)).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Admission(crate::AdmissionError::Context(_))
    ));
}

#[test]
fn growable_request_with_shared_prefix_longer_than_pool_finishes_instead_of_preempting() {
    let mut scheduler = scheduler(2, 4, 4);
    // First populate a 2-page (128-token) prefix checkpoint in the 4-page pool.
    let seed_spec = spec(128, 1);
    let seed_prompt = seed_spec.prompt.clone();
    let seed = scheduler.admit(seed_spec).unwrap();
    let mut fence = 1;
    while scheduler.request(seed).unwrap().phase != RequestPhase::Finishing {
        sample_round(&mut scheduler, fence);
        fence += 1;
        assert!(fence < 100);
    }
    let checkpoint = scheduler.finish(seed).unwrap().unwrap();

    // Admit a growable request reusing those 2 shared pages, plus a short prompt extension.
    let mut prompt = seed_prompt;
    prompt.extend(std::iter::repeat_n(9u32, 12));
    let handle = scheduler
        .admit(RequestSpec {
            prompt,
            growable_output: true,
            ..spec(1, 400)
        })
        .unwrap();
    assert_eq!(scheduler.request(handle).unwrap().prefix(), Some(checkpoint));
    assert_eq!(scheduler.request(handle).unwrap().shared_pages.len(), 2);

    // Decode until hitting the 4-page (256-token) pool limit. Because shared_pages count toward
    // held pages, refill_reservations must finish the request early instead of preempting it.
    while scheduler.request(handle).unwrap().phase != RequestPhase::Finishing {
        sample_round(&mut scheduler, fence);
        fence += 1;
        assert!(fence < 1000, "the request never finished");
        assert!(
            !scheduler.request(handle).unwrap().preempted(),
            "a request at the physical KV pool limit must finish early rather than preempt"
        );
    }
    let request = scheduler.request(handle).unwrap();
    assert!(!request.preempted());
    assert!(request.consumed_tokens + 2 > 4 * 64);
    assert_eq!(scheduler.stats().preemptions, 0);
}

#[test]
fn requests_that_cannot_grow_keep_their_reservation_and_are_never_preempted() {
    let mut scheduler = scheduler(2, 8, 4);
    let reserved = scheduler.admit(spec(60, 190)).unwrap();
    assert_eq!(scheduler.free_page_count(), 8 - 4);
    let grower = scheduler.admit(growable(60, 400)).unwrap();
    assert_eq!(scheduler.free_page_count(), 2);
    let mut fence = 1;
    while !scheduler.request(grower).unwrap().preempted() {
        sample_round(&mut scheduler, fence);
        fence += 1;
        assert!(fence < 1000, "the growable request never ran out of pages");
    }
    assert!(!scheduler.request(reserved).unwrap().preempted());
    assert_eq!(scheduler.stats().preemptions, 1);
}

#[test]
fn image_slots_are_independent_and_retire_after_the_last_gpu_use() {
    for page_tokens in [64, 128, 256] {
        let mut scheduler = scheduler_with_geometry(4, 64, 8, page_tokens, 1);
        let text = scheduler.admit(spec(8, 2)).unwrap();
        let image = scheduler.admit(spec(8, 2)).unwrap();
        scheduler.set_vision_images(image, &[256]).unwrap();
        assert_eq!(image.slot, 1);
        assert_eq!(scheduler.request(image).unwrap().image_slot, Some(0));
        assert_eq!(scheduler.request(text).unwrap().image_slot, None);
        let waiting = scheduler.admit(spec(8, 2)).unwrap();
        assert!(matches!(scheduler.set_vision_images(waiting, &[256]),
                         Err(crate::Error::Admission(crate::AdmissionError::Capacity(_)))));
        init(&mut scheduler, 1);
        scheduler.cancel(text).unwrap();
        scheduler.cancel(waiting).unwrap();
        let step = scheduler.plan().unwrap();
        assert_eq!(step.kind, GraphKind::Vision);
        scheduler.commit(&step, Fence(2)).unwrap();
        scheduler.cancel(image).unwrap();
        assert!(!scheduler.has_available_image_slot());
        scheduler.complete(Fence(2), &records(image, 2, 0, 0, -1, 1), Default::default()).unwrap();
        assert!(scheduler.has_available_image_slot());
        let replacement = scheduler.admit(spec(8, 2)).unwrap();
        scheduler.set_vision_images(replacement, &[256]).unwrap();
        assert_eq!(scheduler.request(replacement).unwrap().image_slot, Some(0));
        assert!(scheduler.set_vision_images(replacement, &[256]).is_err());
        scheduler.cancel(replacement).unwrap();
        assert!(scheduler.has_available_image_slot());
    }
}

#[test]
fn conditioned_feature_ranges_compact_without_changing_canonical_indices() {
    let mut scheduler = scheduler(1, 8, 2);
    let handle = scheduler.admit(spec(65, 2)).unwrap();
    scheduler
        .set_conditioned_features(handle, &[128..192, 256..320])
        .unwrap();
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.feature_index(-1).unwrap(), -1);
    assert_eq!(request.feature_index(128).unwrap(), 0);
    assert_eq!(request.feature_index(191).unwrap(), 63);
    assert_eq!(request.feature_index(256).unwrap(), 64);
    assert_eq!(request.feature_index(319).unwrap(), 127);
    assert!(request.feature_index(127).is_err());
    assert!(request.feature_index(192).is_err());
    assert!(
        scheduler
            .set_conditioned_features(handle, &[0..64])
            .is_err()
    );
}

#[test]
fn image_preparation_wait_does_not_block_unrelated_prefill() {
    let mut scheduler = scheduler(2, 16, 4);
    let image = scheduler.admit(spec(65, 2)).unwrap();
    scheduler.set_vision_images(image, &[256]).unwrap();
    scheduler.conditioned_inputs_ready(image, false).unwrap();
    let text = scheduler.admit(spec(66, 2)).unwrap();
    init(&mut scheduler, 1);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Prefill);
    assert!(step.lanes.iter().all(|lane| lane.request == text));
    scheduler.cancel(text).unwrap();
    assert!(scheduler.plan().is_none());
    scheduler.conditioned_inputs_ready(image, true).unwrap();
    assert_eq!(scheduler.plan().unwrap().kind, GraphKind::Vision);
}

#[test]
fn scored_requests_bypass_prefix_lookup_and_keep_their_own_prefill_catalog() {
    let mut scheduler = scheduler(4, 128, 16);
    let mut scored = spec(700, 0);
    scored.prompt_logprobs = true;
    assert!(scheduler.admit(scored.clone()).is_err());
    scheduler.scored_prefill_graphs(&[128, 512]).unwrap();
    let mut graphs = duration_graphs(4);
    let scored_graphs: Vec<_> = graphs.iter().filter(|g| g.kind == GraphKind::Prefill
        && [128, 512].contains(&g.token_capacity)).cloned().map(|mut graph| {
            graph.kind = GraphKind::ScoredPrefill;
            graph.name = format!("scored-{}", graph.name);
            graph
        }).collect();
    graphs.extend(scored_graphs);
    scheduler.measured_graph_durations(&graphs).unwrap();
    let before = scheduler.stats().cache_lookups;
    let handle = scheduler.admit(scored).unwrap();
    assert_eq!(scheduler.stats().cache_lookups, before);
    assert_eq!(scheduler.request(handle).unwrap().reused_prompt_tokens(), 0);
    init(&mut scheduler, 1);
    let mut fence = 2;
    let mut consumed = 0;
    while consumed < 700 {
        let step = scheduler.plan().unwrap();
        assert_eq!(step.kind, GraphKind::ScoredPrefill);
        assert!([128, 512].contains(&step.token_capacity));
        consumed += step.lanes[0].tokens;
        scheduler.commit(&step, Fence(fence)).unwrap();
        scheduler.complete(Fence(fence), &records(handle, fence, consumed as i64, 0, -1,
            if consumed == 700 { 2 } else { 1 }), Default::default()).unwrap();
        fence += 1;
    }
    assert_eq!(scheduler.request(handle).unwrap().generated_tokens, 0);
    assert_eq!(scheduler.request(handle).unwrap().phase, RequestPhase::Snapshot);
    let snapshot = scheduler.plan().unwrap();
    scheduler.commit(&snapshot, Fence(fence)).unwrap();
    let done = state_records(&scheduler, &snapshot, fence);
    scheduler.complete(Fence(fence), &done, Default::default()).unwrap();
    scheduler.finish(handle).unwrap();
    assert!(scheduler.stats().snapshot_publications > 0);
    let mut again = spec(700, 1);
    again.prompt_logprobs = true;
    let scored = scheduler.plan_admission(&again).unwrap();
    assert!(scored.lookup.checkpoint.is_none());
    again.prompt_logprobs = false;
    let ordinary = scheduler.plan_admission(&again).unwrap();
    assert!(ordinary.lookup.checkpoint.is_some());
}

fn bounded_vector_records(h: RequestHandle, fence: u64, consumed: i64, generated: i64,
    tokens: &[i64], width: i64, status: i64, limit: usize) -> Vec<CompletionRecord> {
    let mut rows = vector_records(h, fence, consumed, generated, tokens, width, status);
    let vector = rows[h.slot as usize].vector.as_mut().unwrap();
    vector.offered_drafts = vector.offered_drafts.min(limit.saturating_sub(1) as i64);
    vector.accepted_drafts = vector.accepted_drafts.min(vector.offered_drafts);
    rows
}

#[test]
fn core_capacity_bounds_catalog_and_request_profiles() {
    for capacity in [8, 13, 16, 32, 257] {
        let fixture = scheduler(1, 32, 4);
        let mut capabilities = fixture.capabilities.clone();
        capabilities.completion_token_capacity = capacity;
        let mut scheduler = RequestScheduler::new([0; 32], fixture.limits.clone(), capabilities).unwrap();
        scheduler.enable_speculation(&[1, capacity]).unwrap();
        assert!(scheduler.enable_speculation(&[1, capacity + 1]).is_err());
        assert_eq!(scheduler.forecasts.population.len(), capacity - 1);
        let handle = scheduler.admit(spec(1, 32)).unwrap();
        let request = scheduler.request(handle).unwrap();
        assert_eq!(request.acceptance.curve(0, false).len(), capacity - 1);
        let powered = scheduler.powered_curve(request, 1, false);
        assert_eq!(powered.len(), capacity - 1);
        assert_eq!(scheduler.expected_speculative_tokens(request, 1, capacity),
            1.0 + powered.iter().sum::<f64>());
    }
}

#[test]
fn state_slot_extent_uses_storage_geometry_independently_of_completion_capacity() {
    let fixture = scheduler(1, 32, 4);
    let mut capabilities = fixture.capabilities.clone();
    capabilities.completion_token_capacity = 32;
    for rows in [0, usize::MAX, u32::MAX as usize] {
        capabilities.state_rows_per_request = Some(rows);
        assert!(RequestScheduler::new([0; 32], fixture.limits.clone(), capabilities.clone()).is_err());
    }
    capabilities.state_rows_per_request = Some(1024);
    let scheduler = RequestScheduler::new([0; 32], fixture.limits.clone(), capabilities).unwrap();
    assert_eq!(scheduler.execution_rows(), 1024);
    assert_eq!(scheduler.snapshot_slot(SnapshotId(3)).0, 1028);
}

#[test]
fn scheduler_enumerates_arbitrary_prepared_batch_capacities_and_preserves_legacy_cores() {
    let plan_for = |batches: &[usize], speculative: bool, concurrency: usize| {
        let mut s = scheduler(32, 512, 64);
        let graphs = duration_graphs_for_batches(32, batches);
        s.measured_graph_durations(&graphs).unwrap();
        if speculative {
            s.enable_speculation(&[1, 8]).unwrap();
            let shapes: Vec<_> = batches
                .iter()
                .copied()
                .filter(|&b| b <= 32)
                .flat_map(|b| [(b, 1), (b, 8)])
                .collect();
            s.speculative_graphs(&shapes).unwrap();
        }
        for &batch in batches.iter().filter(|&&b| b <= 32) {
            let ns = 6_000_000 + batch as u64 * 100_000;
            s.costs.set_measured(&ScheduledStep {
                kind: GraphKind::Decode,
                batch_capacity: batch,
                token_capacity: 1,
                draft_tokens: 0,
                packed_token_capacity: 0,
                lanes: vec![],
                mixed: None,
                requires_feedback: false,
            }, ns);
            if speculative {
                for width in [1usize, 8] {
                    s.costs.set_measured(&ScheduledStep {
                        kind: GraphKind::Speculative,
                        batch_capacity: batch,
                        token_capacity: width,
                        draft_tokens: width - 1,
                        packed_token_capacity: batch * width,
                        lanes: vec![],
                        mixed: None,
                        requires_feedback: false,
                    }, ns + (width as u64 - 1) * 100_000);
                }
            }
        }
        let handles: Vec<_> = (0..concurrency).map(|_| s.admit(spec(64, 32)).unwrap()).collect();
        for h in &handles {
            let r = s.request_mut(*h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
        }
        s.plan().unwrap()
    };

    // 1) Core with intermediate batch buckets (6, 12, 24) selects B=6 for C=5, B=12 for C=10,
    //    and B=24 for C=20 across both ordinary decode and speculative rounds.
    let intermediate = [1, 2, 4, 6, 8, 12, 16, 24, 32];
    for (concurrency, expected_batch) in [(5usize, 6usize), (10, 12), (20, 24)] {
        for speculative in [false, true] {
            let step = plan_for(&intermediate, speculative, concurrency);
            assert_eq!(
                step.kind,
                if speculative { GraphKind::Speculative } else { GraphKind::Decode }
            );
            assert_eq!(step.batch_capacity, expected_batch);
            assert_eq!(step.lanes.len(), concurrency);
        }
    }

    // 2) Legacy power-of-two core (1, 2, 4, 8, 16, 32) schedules C=5 -> B=8, C=10 -> B=16,
    //    C=20 -> B=32 across both ordinary decode and speculative rounds.
    let power_of_two = [1, 2, 4, 8, 16, 32];
    for (concurrency, expected_legacy_batch) in [(5usize, 8usize), (10, 16), (20, 32)] {
        for speculative in [false, true] {
            let step = plan_for(&power_of_two, speculative, concurrency);
            assert_eq!(
                step.kind,
                if speculative { GraphKind::Speculative } else { GraphKind::Decode }
            );
            assert_eq!(step.batch_capacity, expected_legacy_batch);
            assert_eq!(step.lanes.len(), concurrency);
        }
    }

    // 3) Arbitrary non-power-of-two prepared catalog (e.g., 1, 3, 7, 11) is enumerated
    //    directly from the core's graph metadata without hardcoded bucket lists.
    let custom = [1, 3, 7, 11];
    for (concurrency, expected_custom_batch) in [(2usize, 3usize), (5, 7), (9, 11)] {
        for speculative in [false, true] {
            let step = plan_for(&custom, speculative, concurrency);
            assert_eq!(
                step.kind,
                if speculative { GraphKind::Speculative } else { GraphKind::Decode }
            );
            assert_eq!(step.batch_capacity, expected_custom_batch);
            assert_eq!(step.lanes.len(), concurrency);
        }
    }
}

#[test]
fn set_grammar_constrained_and_checkpoint_park_guards_reject_invalid_states_atomically() {
    let mut s = scheduler(2, 64, 16);
    let h = s.admit(spec(64, 16)).unwrap();

    // Init -> Prefill -> boundary Snapshot.
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    s.commit(&init, Fence(1)).unwrap();
    s.complete(Fence(1), &records(h, 1, 0, 0, -1, 1), Default::default())
        .unwrap();

    let prefill = s.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    s.commit(&prefill, Fence(2)).unwrap();
    // Rejects toggling while GPU work is pending without mutating scheduler state.
    assert!(s.set_grammar_constrained(h, true).is_err());
    assert!(!s.request(h).unwrap().grammar_constrained);
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Prefill);
    assert!(s.finish_for_park(h).is_err());

    s.complete(Fence(2), &records(h, 2, 64, 1, 7, 1), Default::default())
        .unwrap();
    // Mid-request prompt boundary Snapshot allows set_grammar_constrained when pending == 0.
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Snapshot);
    assert!(s.request(h).unwrap().boundary_capture.is_some());
    s.set_grammar_constrained(h, true).unwrap();
    assert!(s.request(h).unwrap().grammar_constrained);

    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    s.commit(&snap, Fence(3)).unwrap();
    s.complete(Fence(3), &records(h, 3, 64, 1, -1, 1), Default::default())
        .unwrap();
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Decode);

    // Toggling grammar_constrained changes feedback requirements so stale plans are rejected.
    let stale_plan = s.plan().unwrap();
    assert_eq!(stale_plan.kind, GraphKind::Decode);
    assert!(stale_plan.requires_feedback);
    s.set_grammar_constrained(h, false).unwrap();
    assert!(!s.request(h).unwrap().grammar_constrained);
    assert!(s.commit(&stale_plan, Fence(4)).is_err());

    // Commit a non-feedback decode frame and complete it -> finish_for_park arms a terminal Snapshot.
    let decode = s.plan().unwrap();
    assert_eq!(decode.kind, GraphKind::Decode);
    assert!(!decode.requires_feedback);
    s.commit(&decode, Fence(4)).unwrap();
    assert_eq!(s.request(h).unwrap().pending(), 1);
    assert!(s.finish_for_park(h).is_err());

    s.complete(Fence(4), &records(h, 4, 65, 2, 8, 1), Default::default())
        .unwrap();
    assert_eq!(s.request(h).unwrap().pending(), 0);
    s.finish_for_park(h).unwrap();
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Snapshot);
    assert!(s.request(h).unwrap().terminal_snapshot.is_some());
    // Terminal Snapshot rejects set_grammar_constrained without mutating flag.
    assert!(s.set_grammar_constrained(h, true).is_err());
    assert!(!s.request(h).unwrap().grammar_constrained);

    let term_snap = s.plan().unwrap();
    assert_eq!(term_snap.kind, GraphKind::Snapshot);
    s.commit(&term_snap, Fence(5)).unwrap();
    s.complete(Fence(5), &records(h, 5, 65, 2, -1, 1), Default::default())
        .unwrap();
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);
    assert!(s.finish(h).unwrap().is_some());
}

#[test]
fn sampling_prefill_tail_chunk_chains_behind_non_feedback_prefill_and_blocks_following() {
    let mut s = scheduler(2, 64, 8);
    // 600-token prompt splits into two GraphKind::Prefill chunks (max chunk 512):
    // chunk 0 (512 tokens, non-feedback) + chunk 1 (88 tokens, sampling tail with feedback).
    let h = s.admit(spec(600, 8)).unwrap();
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    s.commit(&init, Fence(1)).unwrap();
    s.complete(Fence(1), &records(h, 1, 0, 0, -1, 1), Default::default())
        .unwrap();

    // Chunk 0: non-feedback Prefill (tokens 0..512).
    let chunk0 = s.plan().unwrap();
    assert_eq!(chunk0.kind, GraphKind::Prefill);
    assert_eq!(chunk0.lanes[0].tokens, 512);
    assert!(!chunk0.requires_feedback);
    assert!(!s.plan_requires_empty_queue(&chunk0));
    s.commit(&chunk0, Fence(2)).unwrap();

    // Chunk 1: sampling GraphKind::Prefill tail (tokens 512..600) must chain directly behind chunk 0
    // (no empty-queue drain bubble), while still setting requires_feedback = true so nothing follows.
    let chunk1 = s
        .plan()
        .expect("sampling Prefill tail chunk must chain behind non-feedback Prefill");
    assert_eq!(chunk1.kind, GraphKind::Prefill);
    assert_eq!(chunk1.lanes[0].start_position, 512);
    assert_eq!(chunk1.lanes[0].tokens, 88);
    assert!(chunk1.requires_feedback);
    assert!(s.plan_requires_feedback(&chunk1));
    assert!(!s.plan_requires_empty_queue(&chunk1));
    s.commit(&chunk1, Fence(3)).unwrap();
    assert_eq!(s.submissions.len(), 2);
    // Chunk 1 armed the prompt-end anchor checkpoint capture at Fence(3).
    let armed = s
        .request(h)
        .unwrap()
        .checkpoint_capture
        .expect("chained sampling prefill tail must arm prompt checkpoint capture");
    assert_eq!(armed.fence, Fence(3));
    assert!(!s.free_snapshots.contains(&armed.snapshot));
    // Nothing may queue behind the sampling tail chunk until it completes.
    assert!(s.plan().is_none());

    // Completing chunk 0 leaves chunk 1 (requires_feedback = true) in flight -> still blocks,
    // AND must preserve chunk 1's armed checkpoint capture without releasing its snapshot.
    s.complete(Fence(2), &records(h, 2, 512, 0, -1, 1), Default::default())
        .unwrap();
    assert!(s.plan().is_none());
    let preserved = s
        .request(h)
        .unwrap()
        .checkpoint_capture
        .expect("completing predecessor chunk must not drop chained tail's armed capture");
    assert_eq!(preserved.snapshot, armed.snapshot);
    assert_eq!(preserved.fence, Fence(3));
    assert!(!s.free_snapshots.contains(&armed.snapshot));

    // Completing chunk 1 consumes the armed capture and enters Snapshot.
    s.complete(Fence(3), &records(h, 3, 600, 1, 7, 1), Default::default())
        .unwrap();
    assert_eq!(
        s.request(h).unwrap().phase,
        RequestPhase::Snapshot,
        "chained sampling prefill tail must enter Snapshot to publish its prompt checkpoint"
    );
    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    s.commit(&snap, Fence(4)).unwrap();
    s.complete(Fence(4), &records(h, 4, 600, 1, -1, 1), Default::default())
        .unwrap();
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Decode);
    assert!(
        s.request(h).unwrap().prefix.is_some(),
        "prompt checkpoint must publish into the prefix cache after chained tail Snapshot"
    );

    // Grammar-constrained sampling Prefill tail must still require an empty queue.
    let mut s_gram = scheduler(2, 64, 8);
    let mut gspec = spec(600, 8);
    gspec.grammar_constrained = true;
    let hg = s_gram.admit(gspec).unwrap();
    let init_g = s_gram.plan().unwrap();
    s_gram.commit(&init_g, Fence(1)).unwrap();
    s_gram
        .complete(Fence(1), &records(hg, 1, 0, 0, -1, 1), Default::default())
        .unwrap();
    let c0_g = s_gram.plan().unwrap();
    assert!(s_gram.plan_requires_empty_queue(&c0_g));
}

#[test]
fn reset_prefix_cache_reclaims_tiered_device_and_host_pages_consistently() {
    let mut s = scheduler(2, 16, 8);
    s.set_device_pages(4);

    let publish = |s: &mut RequestScheduler, request: RequestSpec, fence_base: u64| {
        let prompt_len = request.prompt.len() as i64;
        let h = s.admit(request).unwrap();
        let init = s.plan().unwrap();
        s.commit(&init, Fence(fence_base)).unwrap();
        s.complete(
            Fence(fence_base),
            &state_records(s, &init, fence_base),
            Default::default(),
        )
        .unwrap();
        let pf = s.plan().unwrap();
        s.commit(&pf, Fence(fence_base + 1)).unwrap();
        for out in s
            .complete(
                Fence(fence_base + 1),
                &records(h, fence_base + 1, prompt_len, 1, 42, 1),
                Default::default(),
            )
            .unwrap()
        {
            s.published_output(out.request, Fence(fence_base + 1))
                .unwrap();
        }
        let snap = s.plan().unwrap();
        s.commit(&snap, Fence(fence_base + 2)).unwrap();
        s.complete(
            Fence(fence_base + 2),
            &state_records(s, &snap, fence_base + 2),
            Default::default(),
        )
        .unwrap();
        s.finish(h).unwrap().unwrap()
    };

    // Publish one checkpoint on device pages, demote it to host, and publish a second on device.
    publish(&mut s, spec(64, 1), 1);
    let demote = s
        .begin_device_demotion(1)
        .unwrap()
        .expect("checkpoint should demote to host tier");
    assert_eq!(s.commit_device_demotion(demote).unwrap(), 1);

    let mut sp2 = spec(64, 1);
    sp2.prompt = vec![99; 64];
    publish(&mut s, sp2, 10);

    assert_eq!(s.free_device_page_count(), 3);
    assert_eq!(s.stats().free_device_pages, 3);
    assert_eq!(s.stats().free_host_pages, 11);

    let report = s.reset_prefix_cache().unwrap();
    assert_eq!(report.evicted_checkpoints, 2);
    assert_eq!(report.remaining_checkpoints, 0);
    assert!(s.prefix_cache_empty());
    assert_eq!(s.free_device_page_count(), 4);
    assert_eq!(s.stats().free_device_pages, 4);
    assert_eq!(s.stats().free_host_pages, 12);
    assert_eq!(s.stats().free_pages, 16);
}

#[test]
fn request_kv_pages_and_pinned_idle_split_track_prefix_sharing_and_non_request_pins() {
    let mut s = scheduler(4, 32, 8);

    let publish = |s: &mut RequestScheduler, request: RequestSpec, fence_base: u64| {
        let prompt_len = request.prompt.len() as i64;
        let h = s.admit(request).unwrap();
        let init = s.plan().unwrap();
        s.commit(&init, Fence(fence_base)).unwrap();
        s.complete(
            Fence(fence_base),
            &state_records(s, &init, fence_base),
            Default::default(),
        )
        .unwrap();
        let pf = s.plan().unwrap();
        s.commit(&pf, Fence(fence_base + 1)).unwrap();
        for out in s
            .complete(
                Fence(fence_base + 1),
                &records(h, fence_base + 1, prompt_len, 1, 42, 1),
                Default::default(),
            )
            .unwrap()
        {
            s.published_output(out.request, Fence(fence_base + 1))
                .unwrap();
        }
        let snap = s.plan().unwrap();
        s.commit(&snap, Fence(fence_base + 2)).unwrap();
        s.complete(
            Fence(fence_base + 2),
            &state_records(s, &snap, fence_base + 2),
            Default::default(),
        )
        .unwrap();
        s.finish(h).unwrap().unwrap()
    };

    // 1. Publish root checkpoint cp1 (2 pages = 128 tokens) and child checkpoint cp2 (+1 page = 192 tokens).
    let mut sp_root = spec(128, 1);
    sp_root.prompt = (0..128u32).collect();
    let cp1 = publish(&mut s, sp_root.clone(), 1);

    let mut sp_child = spec(192, 1);
    sp_child.prompt = (0..192u32).collect();
    let _cp2 = publish(&mut s, sp_child.clone(), 10);

    // Idle with cached checkpoints: request_kv_pages and reserved_kv_pages MUST be 0.
    let st = s.stats();
    assert_eq!(st.active_requests, 0);
    assert_eq!(st.cached_pages, 3);
    assert_eq!(st.cached_pages_pinned, 0);
    assert_eq!(st.cached_pages_idle(), 3);
    assert_eq!(st.request_kv_pages, 0);
    assert_eq!(st.reserved_kv_pages, 0);

    // 2. Non-request pin (e.g. host copy-out) pins cp1 in cache, while active usage stays 0.
    s.pin_checkpoint(cp1).unwrap();
    let st = s.stats();
    assert_eq!(st.cached_pages_pinned, 2);
    assert_eq!(st.cached_pages_idle(), 1);
    assert_eq!(st.request_kv_pages, 0);
    assert_eq!(st.reserved_kv_pages, 0);
    s.unpin_checkpoint(cp1).unwrap();
    assert_eq!(s.stats().cached_pages_pinned, 0);

    // 3. Admit request A hitting cp1 (2 shared pages) + reserved suffix/output pages.
    let mut sp_a = spec(192, 1);
    sp_a.prompt = (0..128u32).chain(1000..1064u32).collect();
    let h_a = s.admit(sp_a).unwrap();
    let priv_a = s.request(h_a).unwrap().private_pages.len();
    let res_a = s.request(h_a).unwrap().reserved_pages.len();
    assert!(res_a > 0);
    let st = s.stats();
    assert_eq!(st.active_requests, 1);
    assert_eq!(st.cached_pages_pinned, 2);
    assert_eq!(st.cached_pages_idle(), 1);
    assert_eq!(st.request_kv_pages, 2 + priv_a);
    assert_eq!(st.reserved_kv_pages, res_a);

    // 4. Admit request B hitting the EXACT SAME cp1 (fast-path shared-prefix dedup!).
    let mut sp_b = spec(192, 1);
    sp_b.prompt = (0..128u32).chain(2000..2064u32).collect();
    let h_b = s.admit(sp_b).unwrap();
    let priv_b = s.request(h_b).unwrap().private_pages.len();
    let res_b = s.request(h_b).unwrap().reserved_pages.len();
    let st = s.stats();
    assert_eq!(st.active_requests, 2);
    assert_eq!(st.cached_pages_pinned, 2);
    assert_eq!(st.cached_pages_idle(), 1);
    // Shared cp1 pages (2) counted ONCE across both A and B; reserved tracked separately.
    assert_eq!(st.request_kv_pages, 2 + priv_a + priv_b);
    assert_eq!(st.reserved_kv_pages, res_a + res_b);

    // 5. Admit request C hitting descendant cp2 (3 pages, sharing cp1 ancestor with A and B -> multi_prefix walk!).
    let mut sp_c = spec(256, 1);
    sp_c.prompt = (0..192u32).chain(3000..3064u32).collect();
    let h_c = s.admit(sp_c).unwrap();
    let priv_c = s.request(h_c).unwrap().private_pages.len();
    let res_c = s.request(h_c).unwrap().reserved_pages.len();
    let st = s.stats();
    assert_eq!(st.active_requests, 3);
    assert_eq!(st.cached_pages_pinned, 3);
    assert_eq!(st.cached_pages_idle(), 0);
    // Union of cp1 (2) and cp2 (cp1 + 1) is 3 distinct shared pages!
    assert_eq!(st.request_kv_pages, 3 + priv_a + priv_b + priv_c);
    assert_eq!(st.reserved_kv_pages, res_a + res_b + res_c);

    // 6. Cancel C: cp2 tail page becomes idle, cp1 stays pinned by A & B.
    s.cancel(h_c).unwrap();
    let st = s.stats();
    assert_eq!(st.active_requests, 2);
    assert_eq!(st.cached_pages_pinned, 2);
    assert_eq!(st.cached_pages_idle(), 1);
    assert_eq!(st.request_kv_pages, 2 + priv_a + priv_b);
    assert_eq!(st.reserved_kv_pages, res_a + res_b);

    // 7. Cancel A and B: active usage returns cleanly to 0 while cached checkpoints stay idle.
    s.cancel(h_a).unwrap();
    s.cancel(h_b).unwrap();
    let st = s.stats();
    assert_eq!(st.active_requests, 0);
    assert_eq!(st.cached_pages, 3);
    assert_eq!(st.cached_pages_pinned, 0);
    assert_eq!(st.cached_pages_idle(), 3);
    assert_eq!(st.request_kv_pages, 0);
    assert_eq!(st.reserved_kv_pages, 0);
}

#[test]
fn request_kv_pages_tracks_inbound_restore_tickets_existing_adoption_and_cancellation() {
    // Part A: Shared inbound restore ticket with a GPU ancestor shared by an active GPU request.
    let mut s = host_scheduler(4, 16, 8);
    let mut sp_root = spec(64, 1);
    sp_root.prompt = (0..64u32).collect();
    let h_seed = s.admit(sp_root).unwrap();
    init(&mut s, 1);
    let seed_step = s.plan().unwrap();
    s.commit(&seed_step, Fence(2)).unwrap();
    s.complete(
        Fence(2),
        &records(h_seed, 2, 64, 1, 88, 2),
        Default::default(),
    )
    .unwrap();
    freeze(&mut s, h_seed, 3);
    let cp_root = s.finish(h_seed).unwrap().unwrap();

    // Active GPU request A pinned to cp_root (1 shared page) with reserved suffix pages.
    let mut sp_a = spec(128, 1);
    sp_a.prompt = (0..64u32).chain(500..564u32).collect();
    let h_a = s.admit(sp_a).unwrap();
    let priv_a = s.request(h_a).unwrap().private_pages.len();
    let res_a = s.request(h_a).unwrap().reserved_pages.len();
    assert_eq!(s.stats().request_kv_pages, 1 + priv_a);
    assert_eq!(s.stats().reserved_kv_pages, res_a);

    // Admit two inbound waiters sharing one 2-page restore ticket whose GPU parent is cp_root (1 page) + 1 tail page.
    let mut sp_in1 = spec(129, 1);
    sp_in1.prompt = (0..128u32).chain(std::iter::once(900)).collect();
    let in1 = inbound(&mut s, sp_in1, 128);
    let ticket = in1.ticket.unwrap();
    assert_eq!(ticket.pages.len(), 1);
    assert_eq!(s.cache().checkpoint(cp_root).unwrap().pin_count(), 2);
    let priv_in1 = s.request(in1.handle).unwrap().private_pages.len();
    let res_in1 = s.request(in1.handle).unwrap().reserved_pages.len();

    let mut sp_in2 = spec(129, 1);
    sp_in2.prompt = (0..128u32).chain(std::iter::once(901)).collect();
    let in2 = inbound(&mut s, sp_in2, 128);
    assert!(in2.ticket.is_none());
    let priv_in2 = s.request(in2.handle).unwrap().private_pages.len();
    let res_in2 = s.request(in2.handle).unwrap().reserved_pages.len();

    // cp_root (1) deduplicated between GPU request A and inbound ticket parent; ticket tail (1) counted once across both waiters.
    let st_during = s.stats();
    assert_eq!(st_during.active_requests, 3);
    assert_eq!(st_during.inbound_waiting, 2);
    assert_eq!(
        st_during.request_kv_pages,
        1 + 1 + priv_a + priv_in1 + priv_in2
    );
    assert_eq!(st_during.reserved_kv_pages, res_a + res_in1 + res_in2);

    // Completing inbound restore (PublishResult::Created) keeps both held and reserved counts continuous.
    assert!(s.finish_inbound(ticket.key, true).unwrap().is_empty());
    let st_after = s.stats();
    assert_eq!(st_after.inbound_waiting, 0);
    assert_eq!(st_after.request_kv_pages, st_during.request_kv_pages);
    assert_eq!(st_after.reserved_kv_pages, st_during.reserved_kv_pages);

    s.cancel(h_a).unwrap();
    s.cancel(in1.handle).unwrap();
    s.cancel(in2.handle).unwrap();
    assert_eq!(s.stats().active_requests, 0);
    assert_eq!(s.stats().request_kv_pages, 0);
    assert_eq!(s.stats().reserved_kv_pages, 0);

    // Part B: Cancelling all waiters on an inbound ticket drops held and reserved counts to 0 while parent remains pinned until finish_inbound.
    let mut sp_orphan = spec(129, 1);
    sp_orphan.prompt = (0..64u32).chain(700..765u32).collect();
    let orphan = inbound(&mut s, sp_orphan, 128);
    let orphan_ticket = orphan.ticket.unwrap();
    assert_eq!(s.cache().checkpoint(cp_root).unwrap().pin_count(), 1);
    assert_eq!(s.stats().request_kv_pages, 2);
    assert!(s.stats().reserved_kv_pages > 0);
    s.cancel(orphan.handle).unwrap();
    let st_orphan = s.stats();
    assert_eq!(st_orphan.active_requests, 0);
    assert_eq!(st_orphan.request_kv_pages, 0);
    assert_eq!(st_orphan.reserved_kv_pages, 0);
    assert_eq!(st_orphan.cached_pages_pinned, 1);
    assert!(s.finish_inbound(orphan_ticket.key, false).unwrap().is_empty());
    assert_eq!(s.stats().cached_pages_pinned, 0);

    // Part C: Inbound restore hitting PublishResult::Existing { ready: true } stays continuous.
    let mut s2 = host_scheduler(2, 8, 4);
    let cold = s2.admit(spec(64, 1)).unwrap();
    let admitted = inbound(&mut s2, spec(64, 2), 64);
    let ticket2 = admitted.ticket.unwrap();
    init(&mut s2, 1);
    let step = s2.plan().unwrap();
    s2.commit(&step, Fence(2)).unwrap();
    s2.complete(
        Fence(2),
        &records(cold, 2, 64, 1, 88, 2),
        Default::default(),
    )
    .unwrap();
    freeze(&mut s2, cold, 3);
    let _existing = s2.finish(cold).unwrap().unwrap();
    // Before finish_inbound: admitted holds 1 ticket page + reserved_pages (cold is finished).
    let before_existing_held = s2.stats().request_kv_pages;
    let before_existing_res = s2.stats().reserved_kv_pages;
    assert_eq!(before_existing_held, 1);
    assert!(before_existing_res > 0);
    assert!(s2.finish_inbound(ticket2.key, true).unwrap().is_empty());
    // After finish_inbound (Existing): admitted now references existing 1-page checkpoint + same reserved_pages.
    assert_eq!(s2.stats().request_kv_pages, before_existing_held);
    assert_eq!(s2.stats().reserved_kv_pages, before_existing_res);
    s2.cancel(admitted.handle).unwrap();
    assert_eq!(s2.stats().request_kv_pages, 0);
    assert_eq!(s2.stats().reserved_kv_pages, 0);

    // Part D: Mid-request Created boundary publication keeps request_kv_pages and reserved_kv_pages
    // continuous while cached_pages_pinned rises; cancelling behind an outstanding GPU fence drops
    // both to 0 immediately even while retiring_slots == 1.
    let (mut s3, h3) = prefill_to_publication_boundary(130, 64);
    let before_boundary = s3.stats();
    assert_eq!(before_boundary.cached_pages_pinned, 0);
    assert!(before_boundary.request_kv_pages > 0);
    retain_prompt(&mut s3, 3);
    let after_boundary = s3.stats();
    assert_eq!(after_boundary.cached_pages_pinned, 1);
    assert_eq!(after_boundary.request_kv_pages, before_boundary.request_kv_pages);
    assert_eq!(after_boundary.reserved_kv_pages, before_boundary.reserved_kv_pages);
    let step3 = s3.plan().unwrap();
    s3.commit(&step3, Fence(4)).unwrap();
    s3.cancel(h3).unwrap();
    let retiring = s3.stats();
    assert_eq!(retiring.active_requests, 0);
    assert_eq!(retiring.retiring_slots, 1);
    assert_eq!(retiring.request_kv_pages, 0);
    assert_eq!(retiring.reserved_kv_pages, 0);

    // Part E: Coalesced inbound restore failure retires all waiters and returns both counts to 0.
    let mut s4 = host_scheduler(2, 8, 4);
    let f1 = inbound(&mut s4, spec(65, 1), 64);
    let fail_ticket = f1.ticket.unwrap();
    let f2 = inbound(&mut s4, spec(66, 1), 64);
    assert!(f2.ticket.is_none());
    assert_eq!(s4.stats().request_kv_pages, 1);
    assert!(s4.stats().reserved_kv_pages >= 2);
    let returned = s4.finish_inbound(fail_ticket.key, false).unwrap();
    assert_eq!(returned.len(), 2);
    assert_eq!(s4.stats().active_requests, 0);
    assert_eq!(s4.stats().request_kv_pages, 0);
    assert_eq!(s4.stats().reserved_kv_pages, 0);
}

#[test]
fn pipelined_errored_prefill_drains_without_resurrection() {
    let make_scheduler = || {
        let mut s = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 256,
                snapshots: 8,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        let graphs = duration_graphs(2);
        s.measured_graph_durations(&graphs).unwrap();
        s
    };

    // Case 1: Two pipelined Prefill chunks in flight (`pending == 2`); Frame 1 fails with
    // status == 3 and error_code == 7, then pipelined Frame 2 drains with status 1, 2, or 3.
    for (frame2_status, frame2_generated, frame2_token, frame2_err) in [
        (1, 0, -1, 0),
        (2, 1, 99, 0),
        (3, 0, -1, 42),
    ] {
        let mut s = make_scheduler();
        let h = s.admit(spec(2560, 8)).unwrap();
        let init_plan = s.plan().unwrap();
        assert_eq!(init_plan.kind, GraphKind::Init);
        s.commit(&init_plan, Fence(1)).unwrap();
        s.complete(Fence(1), &records(h, 1, 0, 0, -1, 1), Default::default())
            .unwrap();

        let chunk0 = s.plan().unwrap();
        assert_eq!(chunk0.kind, GraphKind::Prefill);
        assert_eq!(chunk0.lanes[0].start_position, 0);
        assert!(!s.plan_requires_feedback(&chunk0));
        s.commit(&chunk0, Fence(2)).unwrap();

        let chunk1 = s
            .plan()
            .expect("non-terminal Prefill chunk 0 must pipeline chunk 1");
        assert_eq!(chunk1.kind, GraphKind::Prefill);
        let chunk1_end = (chunk1.lanes[0].start_position + chunk1.lanes[0].tokens as u64) as i64;
        s.commit(&chunk1, Fence(3)).unwrap();
        assert_eq!(s.request(h).unwrap().pending, 2);

        // Frame 1 (chunk 0) errors with error_code == 7.
        let mut err_rec = records(h, 2, 0, 0, -1, 3);
        err_rec[h.slot as usize].error_code = 7;
        let out_err = s.complete(Fence(2), &err_rec, Default::default()).unwrap();
        assert!(out_err.is_empty());
        assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);
        assert_eq!(s.request(h).unwrap().error_code, Some(7));
        assert_eq!(s.request(h).unwrap().pending, 1);

        // Frame 2 (pipelined chunk 1) drains cleanly without resurrecting or overwriting error_code.
        let consumed = if frame2_status == 3 { 0 } else { chunk1_end };
        let mut rec2 = records(
            h,
            3,
            consumed,
            frame2_generated,
            frame2_token,
            frame2_status,
        );
        rec2[h.slot as usize].error_code = frame2_err;
        let out2 = s.complete(Fence(3), &rec2, Default::default()).unwrap();
        assert!(
            out2.is_empty(),
            "errored request must not emit tokens on frame2_status={frame2_status}"
        );
        let req = s.request(h).unwrap();
        assert_eq!(
            req.phase,
            RequestPhase::Finishing,
            "pipelined chunk completion (status={frame2_status}) must not resurrect errored request"
        );
        assert_eq!(req.error_code, Some(7));
        assert_eq!(req.consumed_tokens, 0);
        assert_eq!(req.generated_tokens, 0);
        assert_eq!(req.pending, 0);
        assert_eq!(s.finish(h).unwrap(), None);
        s.assert_idle().unwrap();
    }

    // Case 2: Request already in error state (`error_code == Some(7)`, `phase == Finishing`,
    // `deferred_prefill == true`) while an in-flight Prefill drains with non-error status
    // (1 or 2) must stay in Finishing, preserve error_code/deferred_prefill, and emit no tokens.
    // (Simulates an already-latched error directly rather than assuming `Init` pipelines on `main`.)
    for (chunk0_status, chunk0_generated, chunk0_token) in [(1, 0, -1), (2, 1, 99)] {
        let mut s = make_scheduler();
        let h = s.admit(spec(2560, 8)).unwrap();
        let init_plan = s.plan().unwrap();
        s.commit(&init_plan, Fence(1)).unwrap();
        s.complete(Fence(1), &records(h, 1, 0, 0, -1, 1), Default::default())
            .unwrap();

        let chunk0 = s.plan().unwrap();
        assert_eq!(chunk0.kind, GraphKind::Prefill);
        let chunk_len = chunk0.lanes[0].tokens as i64;
        s.commit(&chunk0, Fence(2)).unwrap();
        {
            let req = s.request_mut(h).unwrap();
            req.error_code = Some(7);
            req.phase = RequestPhase::Finishing;
            req.deferred_prefill = true;
        }

        let chunk0_rec = records(
            h,
            2,
            chunk_len,
            chunk0_generated,
            chunk0_token,
            chunk0_status,
        );
        let out = s
            .complete(Fence(2), &chunk0_rec, Default::default())
            .unwrap();
        assert!(out.is_empty());
        let req = s.request(h).unwrap();
        assert_eq!(req.phase, RequestPhase::Finishing);
        assert_eq!(req.error_code, Some(7));
        assert!(req.deferred_prefill);
        assert_eq!(req.consumed_tokens, 0);
        assert_eq!(req.generated_tokens, 0);
        assert_eq!(req.pending, 0);
        assert_eq!(s.finish(h).unwrap(), None);
        s.assert_idle().unwrap();
    }
}

#[test]
fn async_migration_demand_proactive_watermark_and_lenient_commit_operate_under_active_load() {
    let mut s = scheduler(4, 32, 6);
    s.set_device_pages(10);

    // Publish session A (256 tokens = 4 pages) and demote it to host VMM.
    let a = s.admit(spec(256, 1)).unwrap();
    init(&mut s, 1);
    let prefill_a = s.plan().unwrap();
    s.commit(&prefill_a, Fence(2)).unwrap();
    for out in s
        .complete(Fence(2), &records(a, 2, 256, 1, 42, 1), Default::default())
        .unwrap()
    {
        s.published_output(out.request, Fence(2)).unwrap();
    }
    let snap_a = s.plan().unwrap();
    s.commit(&snap_a, Fence(3)).unwrap();
    s.complete(Fence(3), &state_records(&s, &snap_a, 3), Default::default())
        .unwrap();
    let cp_a = s.finish(a).unwrap().unwrap();

    let demote_a = s.begin_device_demotion(4).unwrap().unwrap();
    assert_eq!(demote_a.required_fence, Fence(3));
    assert_eq!(s.commit_device_demotion(demote_a).unwrap(), 4);
    assert_eq!(s.free_device_page_count(), 10);

    // Publish two unrelated cold sessions B and C occupying 9 device pages (free_device = 1,
    // right at 10% watermark -> no proactive trigger yet).
    let mut prompt_b = spec(256, 1);
    prompt_b.prompt[0] = 500;
    let b = s.admit(prompt_b).unwrap();
    init(&mut s, 4);
    let prefill_b = s.plan().unwrap();
    s.commit(&prefill_b, Fence(5)).unwrap();
    for out in s
        .complete(Fence(5), &records(b, 5, 256, 1, 51, 1), Default::default())
        .unwrap()
    {
        s.published_output(out.request, Fence(5)).unwrap();
    }
    let snap_b = s.plan().unwrap();
    s.commit(&snap_b, Fence(6)).unwrap();
    s.complete(Fence(6), &state_records(&s, &snap_b, 6), Default::default())
        .unwrap();
    let cp_b = s.finish(b).unwrap().unwrap();

    let mut prompt_c = spec(320, 1);
    prompt_c.prompt[0] = 600;
    let c = s.admit(prompt_c).unwrap();
    init(&mut s, 7);
    let prefill_c = s.plan().unwrap();
    s.commit(&prefill_c, Fence(8)).unwrap();
    for out in s
        .complete(Fence(8), &records(c, 8, 320, 1, 61, 1), Default::default())
        .unwrap()
    {
        s.published_output(out.request, Fence(8)).unwrap();
    }
    let snap_c = s.plan().unwrap();
    s.commit(&snap_c, Fence(9)).unwrap();
    s.complete(Fence(9), &state_records(&s, &snap_c, 9), Default::default())
        .unwrap();
    let cp_c = s.finish(c).unwrap().unwrap();
    assert_eq!(s.free_device_page_count(), 1);
    assert_eq!(s.proactive_demotion_pages(), 0);

    // Admit an unrelated active request D consuming the last free device page AND leave a GPU
    // submission in flight!
    let mut prompt_d = spec(64, 16);
    prompt_d.prompt[0] = 700;
    let d = s.admit(prompt_d).unwrap();
    let init_d = s.plan().unwrap();
    s.commit(&init_d, Fence(10)).unwrap();
    assert_eq!(s.active_request_count(), 1);
    assert_eq!(s.outstanding_frames(), 1);
    assert_eq!(s.free_device_page_count(), 0);
    // Below 10% watermark (0 < 1) -> proactive demotion requests 2 pages (20% target).
    assert_eq!(s.proactive_demotion_pages(), 2);

    // Even with active request D + in-flight submission Fence(10), returning turn on session A
    // still computes non-None device admission demand!
    let turn2_a = spec(260, 16);
    let plan_a = s.plan_admission(&turn2_a).unwrap();
    let demand_a = s
        .device_admission_demand_for_plan(&turn2_a, &plan_a, None)
        .expect("two-tier admission demand must stay active under continuous load");
    assert_eq!(demand_a.hit_checkpoint, Some(cp_a));
    assert_eq!(demand_a.promotable_host_pages, 4);

    // Begin coalesced demotion covering cp_b and cp_c; concurrently pin cp_b while copy is in
    // flight to prove commit_device_demotion_batch_lenient commits cp_c and releases cp_b's
    // destination pages with zero leak and zero error.
    let batch = s
        .begin_device_demotion_batch_excluding(6, Some(cp_a))
        .unwrap()
        .unwrap();
    assert!(batch.plans.iter().any(|p| p.checkpoint == cp_b));
    assert!(batch.plans.iter().any(|p| p.checkpoint == cp_c));
    let free_before = s.free_page_count();
    s.cache.pin(cp_b).unwrap();
    let moved = s.commit_device_demotion_batch_lenient(batch).unwrap();
    assert_eq!(moved, 2, "only unpinned cp_c pages in the batch should commit");
    assert_eq!(
        s.free_page_count(),
        free_before + 6,
        "skipped cp_b destinations and committed cp_c old device pages must all return"
    );
    s.cache.unpin(cp_b).unwrap();

    // Clean up in-flight submission and request D.
    s.complete(Fence(10), &state_records(&s, &init_d, 10), Default::default())
        .unwrap();
    s.cancel(d).unwrap();
}


#[test]
fn shared_host_kv_restricts_writable_allocations_to_device_pages_and_budgets_inbound() {
    // 12 total pages: 0..4 device VRAM, 4..12 shared read-only peer host-VMM.
    let mut s = scheduler(4, 12, 6);
    s.set_device_pages(4);
    s.set_shared_host_kv(true);
    assert!(s.has_shared_host_kv());
    assert_eq!(s.free_writable_page_count(), 4);

    // Admit 2 active requests (`spec(64, 1)` reserves 2 pages each = 4 pages), consuming all
    // 4 writable device pages (0..4).
    let mut active = Vec::new();
    for idx in 0..2u32 {
        let mut req = spec(64, 1);
        req.prompt[0] = 900 + idx;
        let h = s.admit(req).unwrap();
        let live = s.request(h).unwrap();
        assert!(
            live.reserved_pages.iter().all(|p| p.0 < 4),
            "shared host-VMM must only assign writable device pages (< 4)"
        );
        active.push(h);
    }
    assert_eq!(s.free_device_page_count(), 0);
    assert_eq!(s.free_writable_page_count(), 0);
    assert_eq!(s.free_page_count(), 8);

    // Even with 8 free host pages (4..12), a 3rd request requiring writable pages MUST be
    // rejected rather than overflowing into PROT_READ peer host-VMM pages!
    let mut overflow = spec(64, 1);
    overflow.prompt[0] = 999;
    let plan = s.plan_admission(&overflow).unwrap();
    assert!(!s.can_admit_planned(&overflow, &plan, None));
    assert!(s.admit(overflow).is_err());

    // Cancel 1 active request to free 2 device pages; inbound restore requesting >2 writable
    // pages must NOT fit even though 8 host pages are free, while inbound requesting 1 ticket
    // page + 1 tail page (2 writable total) fits and budgets both into
    // `device_admission_demand_for_plan`.
    s.cancel(active.pop().unwrap()).unwrap();
    assert_eq!(s.free_writable_page_count(), 2);

    let mut inbound_spec = spec(192, 1);
    inbound_spec.prompt[0] = 888;
    let inbound_plan = s.plan_admission(&inbound_spec).unwrap();
    let key_2p = inbound_plan.history.key_at(128).unwrap();
    let inbound_2p = InboundRequest {
        key: key_2p,
        consumed_tokens: 128,
        pages: 2,
    };
    // 2 ticket pages + 1 tail page = 3 > 2 writable device pages -> cannot admit!
    assert!(!s.can_admit_planned(&inbound_spec, &inbound_plan, Some(&inbound_2p)));

    let key_1p = inbound_plan.history.key_at(64).unwrap();
    let inbound_1p = InboundRequest {
        key: key_1p,
        consumed_tokens: 64,
        pages: 1,
    };
    // 1 ticket page + 2 tail pages = 3 > 2 -> cannot admit; shrink prompt to 128 tokens (1 ticket + 1 tail = 2).
    assert!(!s.can_admit_planned(&inbound_spec, &inbound_plan, Some(&inbound_1p)));
    let mut inbound_spec_2 = spec(127, 1);
    inbound_spec_2.prompt[0] = 889;
    let inbound_plan_2 = s.plan_admission(&inbound_spec_2).unwrap();
    let key_fit = inbound_plan_2.history.key_at(64).unwrap();
    let inbound_fit = InboundRequest {
        key: key_fit,
        consumed_tokens: 64,
        pages: 1,
    };
    assert!(s.can_admit_planned(&inbound_spec_2, &inbound_plan_2, Some(&inbound_fit)));
    let demand = s
        .device_admission_demand_for_plan(&inbound_spec_2, &inbound_plan_2, Some(&inbound_fit))
        .expect("feasible inbound admission must report device page demand including inbound pages");
    assert_eq!(demand.tail_pages, 2);

    let admitted = s
        .admit_planned(inbound_spec_2, inbound_plan_2, Some(inbound_fit))
        .unwrap();
    let ticket = admitted.ticket.expect("expected inbound ticket");
    assert!(
        ticket.pages.iter().all(|p| p.0 < 4),
        "inbound restore ticket pages must stay strictly inside writable device VRAM (< 4)"
    );
    let live = s.request(admitted.handle).unwrap();
    assert!(
        live.reserved_pages.iter().all(|p| p.0 < 4),
        "inbound request reserved pages must stay strictly inside writable device VRAM (< 4)"
    );
    s.cancel(admitted.handle).unwrap();
    for h in active {
        s.cancel(h).unwrap();
    }
}

#[test]
fn shared_host_kv_rejects_oversized_cold_request_with_terminal_context_error() {
    let mut s = scheduler(2, 8, 4);
    s.set_device_pages(4);
    s.set_shared_host_kv(true);
    // 5 pages needed (page_tokens=64 -> 260 tokens > 4 writable device pages, <= 8 total pages).
    let oversized = spec(260, 1);
    let err = s.admit(oversized).unwrap_err();
    assert!(
        matches!(err, crate::Error::Admission(crate::AdmissionError::Context(_))),
        "expected terminal Context rejection for oversized cold request, got {err:?}"
    );
    assert_eq!(s.active_request_count(), 0);
}

/// Publishes `request` as a ready idle checkpoint through Init, Prefill, and Snapshot frames
/// at fences `fence_base..fence_base + 3`.
fn publish_idle_checkpoint(
    s: &mut RequestScheduler,
    request: RequestSpec,
    fence_base: u64,
) -> CheckpointId {
    let prompt_len = request.prompt.len() as i64;
    let h = s.admit(request).unwrap();
    let init = s.plan().unwrap();
    s.commit(&init, Fence(fence_base)).unwrap();
    s.complete(Fence(fence_base), &state_records(s, &init, fence_base), Default::default())
        .unwrap();
    let prefill = s.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    s.commit(&prefill, Fence(fence_base + 1)).unwrap();
    for out in s
        .complete(
            Fence(fence_base + 1),
            &records(h, fence_base + 1, prompt_len, 1, 42, 1),
            Default::default(),
        )
        .unwrap()
    {
        s.published_output(out.request, Fence(fence_base + 1)).unwrap();
    }
    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    s.commit(&snap, Fence(fence_base + 2)).unwrap();
    s.complete(
        Fence(fence_base + 2),
        &state_records(s, &snap, fence_base + 2),
        Default::default(),
    )
    .unwrap();
    s.finish(h).unwrap().unwrap()
}

#[test]
fn shared_host_kv_oversized_inbound_admission_fails_without_evicting_checkpoints() {
    // 16 total pages: 0..4 writable device VRAM, 4..16 shared read-only host VMM.
    let mut s = scheduler(4, 16, 6);
    s.set_device_pages(4);
    s.set_shared_host_kv(true);

    // One cold checkpoint in the host tier and one in device VRAM.
    let cp_host = publish_idle_checkpoint(&mut s, spec(64, 1), 1);
    let demote = s.begin_device_demotion(1).unwrap().unwrap();
    assert_eq!(s.commit_device_demotion(demote).unwrap(), 1);
    let mut device_prompt = spec(64, 1);
    device_prompt.prompt = vec![77; 64];
    let cp_device = publish_idle_checkpoint(&mut s, device_prompt, 4);
    assert_eq!(s.free_writable_page_count(), 3);

    // An inbound restore whose request pages fit the writable range on their own, but whose
    // request pages plus ticket pages exceed it.
    let mut inbound_spec = spec(300, 1);
    inbound_spec.prompt = vec![55; 300];
    let plan = s.plan_admission(&inbound_spec).unwrap();
    assert_eq!(plan.resident_tokens(), 0);
    let inbound = InboundRequest {
        key: plan.history.key_at(128).unwrap(),
        consumed_tokens: 128,
        pages: 2,
    };
    let reserved = s.admission_pages(300, 1, false, 128);
    assert!(reserved <= s.writable_page_limit());
    assert!(reserved + inbound.pages > s.writable_page_limit());
    assert!(!s.can_admit_planned(&inbound_spec, &plan, Some(&inbound)));

    let evictions_before = s.stats().snapshot_evictions;
    let err = s.admit_planned(inbound_spec, plan, Some(inbound)).unwrap_err();
    assert!(
        matches!(err, crate::Error::Admission(crate::AdmissionError::Capacity(_))),
        "oversized inbound admission must fail with Capacity, got {err:?}"
    );
    assert_eq!(s.stats().snapshot_evictions, evictions_before);
    assert!(s.cache().checkpoint(cp_host).is_ok());
    assert!(s.cache().checkpoint(cp_device).is_ok());
    assert_eq!(s.free_writable_page_count(), 3);
    assert_eq!(s.active_request_count(), 0);
}

#[test]
fn promotion_coalesces_host_resident_ancestor_chain_shallowest_first() {
    let mut s = scheduler(4, 16, 4);
    s.set_device_pages(8);
    let cp_root = publish_idle_checkpoint(&mut s, spec(64, 1), 1);
    let cp_mid = publish_idle_checkpoint(&mut s, spec(128, 1), 4);
    let cp_leaf = publish_idle_checkpoint(&mut s, spec(192, 1), 7);

    let demote = s.begin_device_demotion_batch_excluding(8, None).unwrap().unwrap();
    assert_eq!(s.commit_device_demotion_batch_lenient(demote).unwrap(), 3);
    for cp in [cp_root, cp_mid, cp_leaf] {
        assert!(s.cache().checkpoint(cp).unwrap().tail_pages().iter().all(|p| p.0 >= 8));
    }

    // A one-page budget promotes only the shallowest ancestor.
    let short = s.begin_device_promotion(cp_leaf, 1).unwrap().unwrap();
    let short_cps: Vec<CheckpointId> = short.plans.iter().map(|p| p.checkpoint).collect();
    assert_eq!(short_cps, vec![cp_root]);
    s.abort_kv_migration_batch(short, true).unwrap();

    // A sufficient budget moves the whole chain in one batch, root first.
    let batch = s.begin_device_promotion(cp_leaf, 8).unwrap().unwrap();
    let plan_cps: Vec<CheckpointId> = batch.plans.iter().map(|p| p.checkpoint).collect();
    assert_eq!(plan_cps, vec![cp_root, cp_mid, cp_leaf]);
    assert_eq!(batch.pairs.len(), 3);
    assert!(batch.pairs.iter().all(|&(src, dst)| src.0 >= 8 && dst.0 < 8));
    assert_eq!(s.commit_device_promotion_lenient(batch).unwrap(), 3);
    assert_eq!(s.stats().device_pages_promoted, 3);
    for cp in [cp_root, cp_mid, cp_leaf] {
        let node = s.cache().checkpoint(cp).unwrap();
        assert_eq!(node.pin_count(), 0);
        assert!(node.tail_pages().iter().all(|p| p.0 < 8));
    }
    assert!(s.begin_device_promotion(cp_leaf, 8).unwrap().is_none());
}

#[test]
fn shared_host_kv_export_fits_ignores_free_read_only_host_pages() {
    // 12 total pages: 0..4 writable device VRAM, 4..12 shared read-only host VMM.
    let mut s = scheduler(4, 12, 6);
    s.set_device_pages(4);
    s.set_shared_host_kv(true);
    let cp = publish_idle_checkpoint(&mut s, spec(64, 1), 1);
    let mut growing = spec(60, 400);
    growing.prompt = vec![66; 60];
    growing.growable_output = true;
    let decoder = s.admit(growing).unwrap();
    {
        let req = s.request_mut(decoder).unwrap();
        req.phase = RequestPhase::Decode;
        req.scheduled_consumed = 255;
    }
    let growth = s.decode_growth_pages();
    assert!(growth > s.free_writable_page_count());
    assert!(growth <= s.free_page_count());

    // Free host-tier pages cannot serve decode growth, so pinning `cp` for an export does not
    // leave room for the running decoder.
    assert!(!s.export_fits(cp, None));
    s.cancel(decoder).unwrap();
}

#[test]
fn shared_host_kv_pinned_prefix_shortfall_fails_without_evicting_unrelated_checkpoints() {
    // 16 total pages: 0..4 writable device VRAM, 4..16 shared read-only host VMM.
    let mut s = scheduler(4, 16, 6);
    s.set_device_pages(4);
    s.set_shared_host_kv(true);
    let prefix = publish_idle_checkpoint(&mut s, spec(64, 1), 1);
    let mut unrelated_prompt = spec(64, 1);
    unrelated_prompt.prompt = vec![77; 64];
    let unrelated = publish_idle_checkpoint(&mut s, unrelated_prompt, 4);
    assert_eq!(s.free_writable_page_count(), 2);

    // The request reuses `prefix` and needs 4 more writable pages: within the writable range,
    // but its own pinned prefix page leaves only 3 reclaimable writable pages.
    let request = spec(65, 192);
    assert_eq!(s.admission_pages(65, 192, false, 64), s.writable_page_limit());
    let evictions_before = s.stats().snapshot_evictions;
    let error = s.admit(request).unwrap_err();
    assert!(
        matches!(error, crate::Error::Admission(_)),
        "unexpected admission error: {error:?}"
    );
    assert_eq!(s.stats().snapshot_evictions, evictions_before);
    assert!(s.cache().checkpoint(prefix).is_ok());
    assert!(s.cache().checkpoint(unrelated).is_ok());
    assert_eq!(s.free_writable_page_count(), 2);
    assert_eq!(s.active_request_count(), 0);
}

#[test]
fn snapshot_shortfall_after_reclaim_fails_without_evicting_checkpoints() {
    // Snapshot 0 aliases pages 6..8 and snapshot 1 aliases pages 4..6.
    let mut s = scheduler(4, 8, 2);
    s.share_snapshot_pages(&[6..8, 4..6]).unwrap();
    let pinned = publish_idle_checkpoint(&mut s, spec(64, 1), 1);
    let mut unrelated_prompt = spec(64, 1);
    unrelated_prompt.prompt = vec![77; 64];
    let unrelated = publish_idle_checkpoint(&mut s, unrelated_prompt, 4);
    assert_eq!(free(&s), (2, 0));
    s.cache.pin(pinned).unwrap();

    // Evicting `unrelated` frees five pages and snapshot 1, but reserving snapshot 1 takes
    // back two of those pages, so five pages and one snapshot never fit together.
    assert!(s.reclaim_fits(None, 5, 0));
    let evictions_before = s.stats().snapshot_evictions;
    let error = s.ensure_resources(5, 1).unwrap_err();
    assert!(
        matches!(error, crate::Error::Admission(crate::AdmissionError::Capacity(_))),
        "unexpected admission error: {error:?}"
    );
    assert_eq!(s.stats().snapshot_evictions, evictions_before);
    assert!(s.cache().checkpoint(unrelated).is_ok());
    assert_eq!(free(&s), (2, 0));
    s.cache.unpin(pinned).unwrap();
}

#[test]
fn completed_migration_clears_pinned_eviction_pressure_for_later_migrations() {
    let mut s = scheduler(4, 16, 6);
    s.set_device_pages(4);
    publish_idle_checkpoint(&mut s, spec(64, 1), 1);
    let mut second_prompt = spec(64, 1);
    second_prompt.prompt = vec![77; 64];
    publish_idle_checkpoint(&mut s, second_prompt, 4);

    // A shortfall while the first demotion holds its pin latches pinned eviction pressure.
    let batch = s.begin_device_demotion_batch_excluding(1, None).unwrap().unwrap();
    assert!(s.ensure_resources(15, 0).is_err());
    assert!(s.has_pinned_eviction_pressure());
    assert_eq!(s.commit_device_demotion_batch_lenient(batch).unwrap(), 1);

    // The next demotion pins a checkpoint again, but no eviction shortfall has occurred since.
    let batch = s.begin_device_demotion_batch_excluding(1, None).unwrap().unwrap();
    assert!(s.has_pinned_checkpoints());
    assert!(!s.has_pinned_eviction_pressure());
    s.abort_kv_migration_batch(batch, true).unwrap();
}
