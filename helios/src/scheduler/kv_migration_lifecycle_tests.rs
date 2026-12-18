/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::{BTreeSet, VecDeque};

type Projection = [u64; 11];
type Action = [u64; 3];

const PAGES: u32 = 5;
const DEVICE_PAGES: u32 = 2;
const ALIASED_PAGE: PageId = PageId(4);
const MAX_DEPTH: usize = 16;

struct Fixture {
    scheduler: RequestScheduler,
    cp: CheckpointId,
    fence_origin: u64,
    reader_pin: bool,
    in_flight: Option<(u64, KvPageMigrationPlan)>,
    leaked: BTreeSet<PageId>,
}

impl Fixture {
    fn new() -> Self {
        let mut s = tests::scheduler(2, PAGES, 2);
        s.set_device_pages(DEVICE_PAGES);
        // Alias snapshot slots onto host page 4 so migration must skip page 4.
        s.share_snapshot_pages(&[4..5, 4..5]).unwrap();

        let h = s.admit(tests::spec(64, 1)).unwrap();
        let init = s.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        s.commit(&init, Fence(1)).unwrap();
        s.complete(
            Fence(1),
            &tests::state_records(&s, &init, 1),
            Default::default(),
        )
        .unwrap();
        let prefill = s.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        s.commit(&prefill, Fence(2)).unwrap();
        for out in s
            .complete(
                Fence(2),
                &tests::records(h, 2, 64, 1, 42, 1),
                Default::default(),
            )
            .unwrap()
        {
            s.published_output(out.request, Fence(2)).unwrap();
        }
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        s.commit(&snap, Fence(3)).unwrap();
        s.complete(
            Fence(3),
            &tests::state_records(&s, &snap, 3),
            Default::default(),
        )
        .unwrap();
        let cp = s.finish(h).unwrap().unwrap();
        assert_eq!(s.cache.checkpoint(cp).unwrap().tail_pages(), &[PageId(0)]);
        assert_eq!(s.page_snapshot_refs[ALIASED_PAGE.0 as usize], 1);
        let fence_origin = s.completed().0;
        Self {
            scheduler: s,
            cp,
            fence_origin,
            reader_pin: false,
            in_flight: None,
            leaked: BTreeSet::new(),
        }
    }

    fn logical_fence(&self, fence: Fence) -> u64 {
        fence.0.saturating_sub(self.fence_origin)
    }

    fn cp_page(&self) -> PageId {
        let tail = self.scheduler.cache.checkpoint(self.cp).unwrap().tail_pages();
        assert_eq!(tail.len(), 1);
        tail[0]
    }

    fn mask(pages: impl IntoIterator<Item = PageId>) -> u64 {
        pages.into_iter().map(|p| 1u64 << p.0).sum()
    }

    fn projection(&self) -> Projection {
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let (mig_dir, mig_src, mig_dst) = match &self.in_flight {
            Some((dir, plan)) => {
                assert_eq!(plan.pairs.len(), 1);
                (*dir, plan.pairs[0].0.0 as u64, plan.pairs[0].1.0 as u64)
            }
            None => (0, 0, 0),
        };
        [
            self.logical_fence(self.scheduler.cache.completed()),
            self.logical_fence(cp.last_use_fence()),
            self.cp_page().0 as u64,
            cp.pin_count(),
            u64::from(self.reader_pin),
            mig_dir,
            mig_src,
            mig_dst,
            Self::mask(self.scheduler.free_pages.iter().copied()),
            Self::mask(self.leaked.iter().copied()),
            0,
        ]
    }

    fn assert_invariants_and_rejections(&self) {
        assert_eq!(
            self.scheduler.free_device_page_count(),
            self.scheduler
                .free_pages
                .range(..PageId(self.scheduler.device_page_capacity()))
                .count(),
            "incremental free_device_pages counter drifted from free_pages"
        );
        let cp_page = self.cp_page();
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let done = self.scheduler.cache.completed();
        let last_use = cp.last_use_fence();
        let free: BTreeSet<PageId> = self.scheduler.free_pages.iter().copied().collect();
        let reserved: BTreeSet<PageId> = self
            .in_flight
            .iter()
            .flat_map(|(_, plan)| plan.pairs.iter().map(|&(_, dst)| dst))
            .collect();

        // Partition check: every physical page belongs to exactly one owner set
        // (checkpoint, snapshot-aliased page 4, free_pages, reserved migration dst, or leaked).
        assert!(!free.contains(&ALIASED_PAGE), "snapshot-aliased page returned to free_pages");
        assert!(!free.contains(&cp_page), "checkpoint page also in free_pages");
        assert!(!reserved.contains(&cp_page), "checkpoint page also reserved");
        assert!(!self.leaked.contains(&cp_page), "checkpoint page also leaked");
        assert!(free.is_disjoint(&reserved), "reserved destination still in free_pages");
        assert!(free.is_disjoint(&self.leaked), "leaked destination returned to free_pages");
        assert!(reserved.is_disjoint(&self.leaked), "reserved destination overlaps leaked");
        let mut union = BTreeSet::new();
        union.insert(cp_page);
        union.insert(ALIASED_PAGE);
        union.extend(&free);
        union.extend(&reserved);
        union.extend(&self.leaked);
        let expected_all: BTreeSet<PageId> = (0..PAGES).map(PageId).collect();
        assert_eq!(union, expected_all, "page conservation violated");

        // Snapshot-aliased page 4 must never hold migrated checkpoint data or be leaked.
        assert_eq!(self.scheduler.page_snapshot_refs[ALIASED_PAGE.0 as usize], 1);
        assert_ne!(cp_page, ALIASED_PAGE, "checkpoint remapped onto aliased page");
        assert!(!reserved.contains(&ALIASED_PAGE), "aliased page reserved as migration destination");
        assert!(!self.leaked.contains(&ALIASED_PAGE), "aliased page leaked");

        // Check direct cache.remap_tail_pages rejections transactionally.
        let mut cloned_cache = self.scheduler.cache.clone();
        assert!(cloned_cache.remap_tail_pages(self.cp, &[(cp_page, cp_page)]).is_err());
        assert!(cloned_cache.remap_tail_pages(self.cp, &[(cp_page, PageId(PAGES))]).is_err());
        if cp.pin_count() > 0 || last_use > done {
            if let Some(&dst) = free.iter().find(|&&p| p != ALIASED_PAGE) {
                assert!(
                    cloned_cache.remap_tail_pages(self.cp, &[(cp_page, dst)]).is_err(),
                    "remap_tail_pages accepted pinned or non-quiescent checkpoint"
                );
            }
        }
        assert_eq!(
            cloned_cache.checkpoint(self.cp).unwrap().tail_pages(),
            cp.tail_pages(),
            "rejected remap_tail_pages mutated checkpoint"
        );

        // Verify begin_device_demotion/promotion never return a plan when pinned, active, or
        // when only the snapshot-aliased host page remains free.
        let mut probe_demote = Self::replay_probe(self);
        if cp.pin_count() > 0
            || last_use > done
            || cp_page.0 >= DEVICE_PAGES
            || !free.iter().any(|&p| p.0 >= DEVICE_PAGES && p != ALIASED_PAGE)
        {
            assert!(
                probe_demote.scheduler.begin_device_demotion(1).unwrap().is_none(),
                "begin_device_demotion illegally offered a plan (aliased/pinned/non-quiescent)"
            );
        }
        let mut probe_promote = Self::replay_probe(self);
        if cp.pin_count() > 0
            || last_use > done
            || cp_page.0 < DEVICE_PAGES
            || !free.iter().any(|&p| p.0 < DEVICE_PAGES && p != ALIASED_PAGE)
        {
            assert!(
                probe_promote.scheduler.begin_device_promotion(self.cp, 1).unwrap().is_none(),
                "begin_device_promotion illegally offered a plan"
            );
        }
    }

    fn replay_probe(other: &Self) -> Self {
        let mut probe = Self::new();
        probe.scheduler.cache = other.scheduler.cache.clone();
        probe.scheduler.free_pages = other.scheduler.free_pages.clone();
        probe.scheduler.free_device_pages = other.scheduler.free_device_pages;
        probe.scheduler.page_snapshot_refs = other.scheduler.page_snapshot_refs.clone();
        probe.reader_pin = other.reader_pin;
        probe.in_flight = other.in_flight.clone();
        probe.leaked = other.leaked.clone();
        probe
    }

    fn actions(&self) -> Vec<Action> {
        let mut out = Vec::new();
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let done = self.logical_fence(self.scheduler.cache.completed());
        let last_use = self.logical_fence(cp.last_use_fence());
        assert_eq!(
            self.scheduler.free_device_page_count(),
            self.scheduler
                .free_pages
                .range(..PageId(self.scheduler.device_page_capacity()))
                .count(),
            "incremental free_device_pages counter drifted from free_pages"
        );
        let cp_page = self.cp_page();
        let has_host_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 >= DEVICE_PAGES && p != ALIASED_PAGE);
        let has_device_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 < DEVICE_PAGES && p != ALIASED_PAGE);

        match &self.in_flight {
            None => {
                if cp.pin_count() == 0 && last_use <= done {
                    if cp_page.0 < DEVICE_PAGES && has_host_free {
                        out.push([1, 0, 0]);
                    }
                    if cp_page.0 >= DEVICE_PAGES && has_device_free {
                        out.push([3, 0, 0]);
                    }
                }
            }
            Some((1, _)) => {
                out.push([2, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            Some((2, _)) => {
                out.push([4, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            _ => unreachable!(),
        }
        if !self.reader_pin {
            out.push([7, 0, 0]);
        }
        if self.reader_pin {
            for fence in (last_use + 1)..=2 {
                out.push([8, 0, fence]);
            }
            out.push([9, 0, 0]);
        }
        for fence in (done + 1)..=2 {
            out.push([10, 0, fence]);
        }
        out
    }

    fn apply(&mut self, action: Action) {
        match action[0] {
            1 => {
                let plan = self
                    .scheduler
                    .begin_device_demotion(1)
                    .unwrap()
                    .expect("expected demotion plan");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_ne!(plan.pairs[0].1, ALIASED_PAGE);
                self.in_flight = Some((1, plan));
            }
            2 => {
                let (dir, plan) = self.in_flight.take().unwrap();
                assert_eq!(dir, 1);
                let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
                let quiescent = !self.reader_pin
                    && self.logical_fence(cp.last_use_fence())
                        <= self.logical_fence(self.scheduler.cache.completed());
                let batch = KvPageMigrationBatch {
                    pairs: plan.pairs.clone(),
                    required_fence: plan.required_fence,
                    plans: vec![plan],
                };
                let moved = self
                    .scheduler
                    .commit_device_demotion_batch_lenient(batch)
                    .unwrap();
                assert_eq!(moved, usize::from(quiescent));
            }
            3 => {
                let batch = self
                    .scheduler
                    .begin_device_promotion(self.cp, 1)
                    .unwrap()
                    .expect("expected promotion plan");
                assert_eq!(batch.plans.len(), 1);
                assert_eq!(batch.pairs, batch.plans[0].pairs);
                let plan = batch.plans.into_iter().next().unwrap();
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_ne!(plan.pairs[0].1, ALIASED_PAGE);
                self.in_flight = Some((2, plan));
            }
            4 => {
                let (dir, plan) = self.in_flight.take().unwrap();
                assert_eq!(dir, 2);
                let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
                let quiescent = !self.reader_pin
                    && self.logical_fence(cp.last_use_fence())
                        <= self.logical_fence(self.scheduler.cache.completed());
                let batch = KvPageMigrationBatch {
                    pairs: plan.pairs.clone(),
                    required_fence: plan.required_fence,
                    plans: vec![plan],
                };
                let moved = self
                    .scheduler
                    .commit_device_promotion_lenient(batch)
                    .unwrap();
                assert_eq!(moved, usize::from(quiescent));
            }
            5 => {
                let (_, plan) = self.in_flight.take().unwrap();
                let dst = plan.pairs[0].1;
                self.scheduler.abort_kv_migration(plan, true).unwrap();
                assert!(
                    self.scheduler.free_pages.contains(&dst),
                    "confirmed-drain abort must return destination page to free_pages"
                );
            }
            6 => {
                let (_, plan) = self.in_flight.take().unwrap();
                let dst = plan.pairs[0].1;
                self.scheduler.abort_kv_migration(plan, false).unwrap();
                assert!(
                    !self.scheduler.free_pages.contains(&dst),
                    "unconfirmed-drain abort must not return destination page to free_pages"
                );
                self.leaked.insert(dst);
            }
            7 => {
                assert!(!self.reader_pin);
                self.scheduler.cache.pin(self.cp).unwrap();
                self.reader_pin = true;
            }
            8 => {
                assert!(self.reader_pin);
                self.scheduler
                    .cache
                    .mark_used(self.cp, Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            9 => {
                assert!(self.reader_pin);
                self.scheduler.cache.unpin(self.cp).unwrap();
                self.reader_pin = false;
            }
            10 => {
                let _ = self
                    .scheduler
                    .cache
                    .advance_completed(Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            _ => unreachable!(),
        }
    }
}

fn replay(path: &[Action]) -> Fixture {
    let mut fixture = Fixture::new();
    for &action in path {
        fixture.apply(action);
    }
    fixture
}

#[test]
fn kv_migration_matches_model() {
    let initial = Fixture::new();
    let mut queue = VecDeque::from([Vec::<Action>::new()]);
    let mut visited = BTreeSet::from([initial.projection()]);
    let mut edges = BTreeSet::new();
    let mut demotions = 0usize;
    let mut promotions = 0usize;
    let mut drained_aborts = 0usize;
    let mut unconfirmed_aborts = 0usize;
    let mut aliased_exhaustion_states = 0usize;

    while let Some(path) = queue.pop_front() {
        let fixture = replay(&path);
        fixture.assert_invariants_and_rejections();
        let before = fixture.projection();
        edges.insert((before, [11, 0, 0], before));
        if fixture.in_flight.is_none()
            && fixture.cp_page().0 < DEVICE_PAGES
            && !fixture
                .scheduler
                .free_pages
                .iter()
                .any(|&p| p.0 >= DEVICE_PAGES && p != ALIASED_PAGE)
        {
            aliased_exhaustion_states += 1;
        }
        if path.len() == MAX_DEPTH {
            continue;
        }
        for action in fixture.actions() {
            let mut next = replay(&path);
            next.apply(action);
            next.assert_invariants_and_rejections();
            let after = next.projection();
            match action[0] {
                2 => demotions += 1,
                4 => promotions += 1,
                5 => drained_aborts += 1,
                6 => unconfirmed_aborts += 1,
                _ => {}
            }
            edges.insert((before, action, after));
            if visited.insert(after) {
                let mut extended = path.clone();
                extended.push(action);
                queue.push_back(extended);
            }
        }
    }

    assert!(demotions > 0, "no demotion commits observed");
    assert!(promotions > 0, "no promotion commits observed");
    assert!(drained_aborts > 0, "no drained aborts observed");
    assert!(unconfirmed_aborts > 0, "no unconfirmed-drain aborts observed");
    assert!(
        aliased_exhaustion_states > 0,
        "never reached state where only aliased host page remained free"
    );

    for (before, action, after) in &edges {
        println!(
            "KV_MIGRATION_EDGE [{:?},{:?},{:?}]",
            before.as_slice(),
            action.as_slice(),
            after.as_slice()
        );
    }
    println!(
        "KV_MIGRATION_COVERAGE states={} edges={} demotions={} promotions={} drained_aborts={} unconfirmed_aborts={} aliased_exhaustion_states={}",
        visited.len(),
        edges.len(),
        demotions,
        promotions,
        drained_aborts,
        unconfirmed_aborts,
        aliased_exhaustion_states
    );
}
