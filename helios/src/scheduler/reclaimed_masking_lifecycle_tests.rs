/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::{BTreeSet, VecDeque};

type Projection = [u64; 10];
type Action = [u64; 3];

const PAGES: u32 = 3;
const DEVICE_PAGES: u32 = 2;
const PAGE_TOKENS: usize = 64;
const PARTIAL_TOKENS: usize = 13;
const NONE_PAGE: u64 = 3;
const MAX_DEPTH: usize = 12;
const FP8_NAN_BYTE: u8 = 0xFF;
const FP8_FINITE_BYTE: u8 = 0x38; // 1.0 in FP8 E4M3FN

enum ActiveMigration {
    Demote(KvPageMigrationPlan),
    Promote(KvPageMigrationPlan),
}

fn decode_fp8_e4m3fn(byte: u8) -> f32 {
    if (byte & 0x7F) == 0x7F {
        return f32::NAN;
    }
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// Masked FP8 paged-V reduction modeling the read-side contract:
/// positions outside `[0, valid_tokens)` replace the V operand with `0.0` before
/// `p * v` accumulation, so `0xFF` (`-NaN`) junk bytes retained in unwritten tails
/// of reclaimed pages never enter `0.0 * NaN`.
fn masked_fp8_page_read(page_bytes: &[u8; PAGE_TOKENS], valid_tokens: usize) -> f32 {
    assert!(valid_tokens > 0 && valid_tokens <= PAGE_TOKENS);
    let p = 1.0f32 / (valid_tokens as f32);
    let mut acc = 0.0f32;
    for (slot, &raw) in page_bytes.iter().enumerate() {
        let in_bounds = slot < valid_tokens;
        let prob = if in_bounds { p } else { 0.0 };
        let val = if in_bounds {
            decode_fp8_e4m3fn(raw)
        } else {
            0.0 // read-side V operand replaced with 0.0 before P*V
        };
        acc += prob * val;
    }
    acc
}

/// Unmasked FP8 paged-V reduction that multiplies out-of-range decoded values by
/// `0.0` without first zero-predicating the V operand (`0.0 * NaN = NaN`).
fn unmasked_fp8_page_read(page_bytes: &[u8; PAGE_TOKENS], valid_tokens: usize) -> f32 {
    assert!(valid_tokens > 0 && valid_tokens <= PAGE_TOKENS);
    let p = 1.0f32 / (valid_tokens as f32);
    page_bytes
        .iter()
        .enumerate()
        .map(|(slot, &raw)| {
            let prob = if slot < valid_tokens { p } else { 0.0 };
            prob * decode_fp8_e4m3fn(raw)
        })
        .sum()
}

struct Fixture {
    scheduler: RequestScheduler,
    cp: CheckpointId,
    next_fence: u64,
    /// Simulated per-page FP8 E4M3FN V-plane bytes; released snapshot-aliased pages
    /// retain `0xFF` junk bytes in place without zeroing.
    v_planes: [[u8; PAGE_TOKENS]; PAGES as usize],
    junk_mask: u64,
    active_req: Option<(RequestHandle, PageId, u64)>,
    req_read_extent: u64,
    restore_page: Option<PageId>,
    migration: Option<ActiveMigration>,
}

impl Fixture {
    fn new() -> Self {
        let mut s = tests::scheduler(2, PAGES, 4);
        s.set_device_pages(DEVICE_PAGES);
        // Snapshot 0 aliases onto device page 1; snapshot 1 aliases onto host page 2;
        // snapshots 2 and 3 alias no pages (0..0), backing quiescent complete-page
        // checkpoint `cp` on page 0 plus one spare unaliased snapshot slot so request
        // admission never evicts `cp`.
        s.share_snapshot_pages(&[1..2, 2..3, 0..0, 0..0]).unwrap();

        let h = s.admit(tests::spec(PAGE_TOKENS, 1)).unwrap();
        let init = s.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        s.commit(&init, Fence(1)).unwrap();
        s.complete(
            Fence(1),
            &tests::state_records(&s, &init, 1)[..2],
            Default::default(),
        )
        .unwrap();
        let prefill = s.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        s.commit(&prefill, Fence(2)).unwrap();
        for out in s
            .complete(
                Fence(2),
                &tests::records(h, 2, PAGE_TOKENS as i64, 1, 42, 1)[..2],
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
            &tests::state_records(&s, &snap, 3)[..2],
            Default::default(),
        )
        .unwrap();
        let cp = s.finish(h).unwrap().unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        s.reserve_snapshot_id(SnapshotId(1));
        assert_eq!(s.cache.checkpoint(cp).unwrap().tail_pages(), &[PageId(0)]);
        assert_eq!(s.page_snapshot_refs[0], 0);
        assert_eq!(s.page_snapshot_refs[1], 1);
        assert_eq!(s.page_snapshot_refs[2], 1);
        assert!(
            s.free_pages.is_empty(),
            "snapshot-aliased page must be removed from free_pages"
        );

        let mut v_planes = [[0u8; PAGE_TOKENS]; PAGES as usize];
        v_planes[0].fill(FP8_FINITE_BYTE);

        Self {
            scheduler: s,
            cp,
            next_fence: 4,
            v_planes,
            junk_mask: 0,
            active_req: None,
            req_read_extent: 0,
            restore_page: None,
            migration: None,
        }
    }

    fn cp_page(&self) -> PageId {
        let tail = self.scheduler.cache.checkpoint(self.cp).unwrap().tail_pages();
        assert_eq!(tail.len(), 1);
        tail[0]
    }

    fn mask(pages: impl IntoIterator<Item = PageId>) -> u64 {
        pages.into_iter().map(|p| 1u64 << p.0).sum()
    }

    fn aliased_mask(&self) -> u64 {
        self.scheduler
            .page_snapshot_refs
            .iter()
            .enumerate()
            .filter_map(|(p, &refs)| (refs > 0).then_some(1u64 << p))
            .sum()
    }

    fn projection(&self) -> Projection {
        let (req_page, req_valid) = match self.active_req {
            Some((_, p, valid)) => (p.0 as u64, valid),
            None => (NONE_PAGE, 0),
        };
        let restore_page = self.restore_page.map_or(NONE_PAGE, |p| p.0 as u64);
        let (mig_dir, mig_dst) = match &self.migration {
            Some(ActiveMigration::Demote(plan)) => {
                assert_eq!(plan.pairs.len(), 1);
                (1, plan.pairs[0].1.0 as u64)
            }
            Some(ActiveMigration::Promote(plan)) => {
                assert_eq!(plan.pairs.len(), 1);
                (2, plan.pairs[0].1.0 as u64)
            }
            None => (0, NONE_PAGE),
        };
        [
            self.cp_page().0 as u64,
            self.aliased_mask(),
            Self::mask(self.scheduler.free_pages.iter().copied()),
            self.junk_mask,
            req_page,
            req_valid,
            self.req_read_extent,
            restore_page,
            mig_dir,
            mig_dst,
        ]
    }

    fn token_count(valid: u64) -> usize {
        match valid {
            1 => PARTIAL_TOKENS,
            2 => PAGE_TOKENS,
            _ => unreachable!("valid count must be 1 (partial) or 2 (full)"),
        }
    }

    fn assert_masked_vs_unmasked_page(
        buf: &[u8; PAGE_TOKENS],
        valid_tokens: usize,
        has_junk: bool,
        label: &str,
    ) {
        assert!(
            buf[..valid_tokens].iter().all(|&b| b == FP8_FINITE_BYTE),
            "{label}: valid prefix [0..{valid_tokens}) must contain finite FP8 bytes"
        );
        let out = masked_fp8_page_read(buf, valid_tokens);
        assert!(out.is_finite(), "{label}: masked read must stay finite");
        assert_eq!(
            out.to_bits(),
            1.0f32.to_bits(),
            "{label}: masked read must match exact finite reference 1.0f32"
        );
        if has_junk && valid_tokens < PAGE_TOKENS {
            assert!(
                buf[valid_tokens..].iter().any(|&b| b == FP8_NAN_BYTE),
                "{label}: partial junk page tail [{valid_tokens}..{PAGE_TOKENS}) must retain 0xFF FP8 NaN bytes"
            );
            let unmasked = unmasked_fp8_page_read(buf, valid_tokens);
            assert!(
                unmasked.is_nan(),
                "{label}: unmasked 0.0 * decode_fp8_e4m3fn over the same dirty buffer must produce NaN"
            );
        }
    }

    fn assert_invariants(&self) {
        let cp_page = self.cp_page();
        assert_eq!(self.scheduler.page_snapshot_refs[cp_page.0 as usize], 0);
        assert_eq!(
            (self.junk_mask >> cp_page.0) & 1,
            0,
            "complete-page checkpoint {cp_page:?} must carry no residual junk bit"
        );
        for &p in &self.scheduler.free_pages {
            assert_eq!(
                self.scheduler.page_snapshot_refs[p.0 as usize], 0,
                "snapshot-aliased page must be removed from free_pages"
            );
        }

        // Complete-page checkpoint reads must remain bit-exact and NaN-free.
        Self::assert_masked_vs_unmasked_page(
            &self.v_planes[cp_page.0 as usize],
            PAGE_TOKENS,
            false,
            "checkpoint",
        );

        if let Some((_, req_page, req_valid)) = self.active_req {
            assert_eq!(self.scheduler.page_snapshot_refs[req_page.0 as usize], 0);
            assert!(
                self.req_read_extent <= req_valid,
                "observed read extent {} exceeded valid count {}",
                self.req_read_extent,
                req_valid,
            );
            let req_tokens = Self::token_count(req_valid);
            let has_junk = ((self.junk_mask >> req_page.0) & 1) == 1;
            if req_tokens == PAGE_TOKENS {
                assert!(
                    !has_junk,
                    "full-page active request {req_page:?} must clear its junk bit"
                );
            }
            Self::assert_masked_vs_unmasked_page(
                &self.v_planes[req_page.0 as usize],
                req_tokens,
                has_junk,
                "active request",
            );
        } else {
            assert_eq!(self.req_read_extent, 0);
        }
    }

    fn actions(&self) -> Vec<Action> {
        let mut out = Vec::new();
        // 1: ReleaseSnapshot(p) — returns aliased page directly to free_pages with 0xFF junk in place
        for p in [1u64, 2] {
            if self.scheduler.page_snapshot_refs[p as usize] > 0 {
                out.push([1, p, 0]);
            }
        }
        // 2: ReserveSnapshot(p)
        for p in [1u64, 2] {
            if self.scheduler.free_pages.contains(&PageId(p as u32)) {
                out.push([2, p, 0]);
            }
        }
        // 3: CommitReuse(p, valid) — partial (1) and full (2) allocations without zeroing
        if self.active_req.is_none()
            && let Some(&first_free) = self.scheduler.free_pages.first()
        {
            out.push([3, first_free.0 as u64, 1]);
            out.push([3, first_free.0 as u64, 2]);
        }
        // 4: MaskedRead(readExtent)
        if let Some((_, _, req_valid)) = self.active_req {
            for r in 1..=req_valid {
                out.push([4, r, 0]);
            }
        }
        // 5: FinishRequest
        if self.active_req.is_some() {
            out.push([5, 0, 0]);
        }
        // 6/7/8: HostStore::fetch restore without pre-zeroing (direct free-page reservation)
        match self.restore_page {
            None => {
                for &p in &self.scheduler.free_pages {
                    out.push([6, p.0 as u64, 0]);
                }
            }
            Some(_) => {
                out.push([7, 1, 0]); // FinishHostRestore(partial)
                out.push([7, 2, 0]); // FinishHostRestore(full)
                out.push([8, 0, 0]); // AbortHostRestore
            }
        }
        // 9..14: Two-tier complete-page KV migration without pre-zeroing
        match &self.migration {
            None => {
                if self.cp_page().0 < DEVICE_PAGES {
                    if self.scheduler.free_pages.contains(&PageId(2)) {
                        out.push([9, 2, 0]); // BeginDemote(2)
                    }
                } else if let Some(&dst) = self
                    .scheduler
                    .free_pages
                    .range(..PageId(DEVICE_PAGES))
                    .next()
                {
                    out.push([12, dst.0 as u64, 0]); // BeginPromote(dst)
                }
            }
            Some(ActiveMigration::Demote(_)) => {
                out.push([10, 0, 0]); // CommitDemote
                out.push([11, 0, 0]); // AbortDemote
            }
            Some(ActiveMigration::Promote(_)) => {
                out.push([13, 0, 0]); // CommitPromote
                out.push([14, 0, 0]); // AbortPromote
            }
        }
        out
    }

    fn apply(&mut self, action: Action) {
        match action[0] {
            1 => {
                let p = action[1] as u32;
                let snap = SnapshotId(p - 1);
                // Releasing the snapshot leaves non-FP8 0xFF row bytes in place — no zeroing.
                self.v_planes[p as usize].fill(FP8_NAN_BYTE);
                self.junk_mask |= 1u64 << p;
                self.scheduler.release_snapshot(snap);
                assert!(
                    self.scheduler.free_pages.contains(&PageId(p)),
                    "released snapshot-aliased page must return directly to free_pages"
                );
            }
            2 => {
                let p = action[1] as u32;
                let snap = SnapshotId(p - 1);
                self.scheduler.reserve_snapshot_id(snap);
            }
            3 => {
                let expected_page = PageId(action[1] as u32);
                let valid = action[2];
                let tokens = Self::token_count(valid);
                // Keep `execution_limit = prompt_tokens + max_new_tokens <= PAGE_TOKENS` so
                // admission reserves exactly 1 page: partial (`13 + 1 = 14 <= 64`), full
                // (`63 + 1 = 64 <= 64`, covering all 64 token slots once the generated token lands).
                let prompt_tokens = if valid == 2 {
                    PAGE_TOKENS - 1
                } else {
                    PARTIAL_TOKENS
                };
                let mut spec = tests::spec(prompt_tokens, 1);
                // Distinct tokens so admission allocates a fresh private page from `free_pages`
                // rather than matching checkpoint `cp`'s cached prompt `(0..64)`.
                spec.prompt = (1000..1000 + prompt_tokens as u32).collect();
                let handle = self.scheduler.admit(spec).unwrap();
                let init_fence = self.next_fence;
                self.next_fence += 1;
                let init_step = self.scheduler.plan().unwrap();
                assert_eq!(init_step.kind, GraphKind::Init);
                self.scheduler.commit(&init_step, Fence(init_fence)).unwrap();
                self.scheduler
                    .complete(
                        Fence(init_fence),
                        &tests::state_records(&self.scheduler, &init_step, init_fence)[..2],
                        Default::default(),
                    )
                    .unwrap();
                let plan = self.scheduler.plan().unwrap();
                assert_eq!(plan.kind, GraphKind::Prefill);
                let prefill_fence = self.next_fence;
                self.next_fence += 1;
                self.scheduler.commit(&plan, Fence(prefill_fence)).unwrap();
                let req_pages: Vec<PageId> = self
                    .scheduler
                    .request(handle)
                    .unwrap()
                    .private_pages
                    .clone();
                assert_eq!(req_pages, vec![expected_page]);
                // Model GPU KV write writing ONLY `[0..tokens)` while leaving `[tokens..PAGE_TOKENS)`
                // untouched (retaining `0xFF` junk if reclaimed from a snapshot).
                self.v_planes[expected_page.0 as usize][..tokens].fill(FP8_FINITE_BYTE);
                if valid == 2 {
                    self.junk_mask &= !(1u64 << expected_page.0);
                }
                for out in self
                    .scheduler
                    .complete(
                        Fence(prefill_fence),
                        &tests::records(handle, prefill_fence, prompt_tokens as i64, 1, 7, 1)[..2],
                        Default::default(),
                    )
                    .unwrap()
                {
                    self.scheduler
                        .published_output(out.request, Fence(prefill_fence))
                        .unwrap();
                }
                self.active_req = Some((handle, expected_page, valid));
                self.req_read_extent = 0;
            }
            4 => {
                let read_extent = action[1];
                let (_, req_page, req_valid) = self.active_req.unwrap();
                assert!(read_extent >= 1 && read_extent <= req_valid);
                let read_tokens = Self::token_count(read_extent);
                let has_junk = ((self.junk_mask >> req_page.0) & 1) == 1;
                Self::assert_masked_vs_unmasked_page(
                    &self.v_planes[req_page.0 as usize],
                    read_tokens,
                    has_junk,
                    "masked read",
                );
                self.req_read_extent = read_extent;
            }
            5 => {
                let (handle, page, _) = self.active_req.take().unwrap();
                self.req_read_extent = 0;
                self.scheduler.cancel(handle).unwrap();
                assert!(self.scheduler.free_pages.contains(&page));
            }
            6 => {
                let p = PageId(action[1] as u32);
                assert!(self.scheduler.remove_free_page(p));
                self.restore_page = Some(p);
            }
            7 => {
                let valid = action[1];
                let tokens = Self::token_count(valid);
                let p = self.restore_page.take().unwrap();
                // HostStore::fetch writes `[0..tokens)` directly onto `p` without pre-zeroing.
                self.v_planes[p.0 as usize][..tokens].fill(FP8_FINITE_BYTE);
                if valid == 2 {
                    self.junk_mask &= !(1u64 << p.0);
                }
                let has_junk = ((self.junk_mask >> p.0) & 1) == 1;
                Self::assert_masked_vs_unmasked_page(
                    &self.v_planes[p.0 as usize],
                    tokens,
                    has_junk,
                    "host restore",
                );
                assert!(self.scheduler.insert_free_page(p));
            }
            8 => {
                let p = self.restore_page.take().unwrap();
                assert!(self.scheduler.insert_free_page(p));
            }
            9 => {
                let dst = PageId(action[1] as u32);
                let plan = self
                    .scheduler
                    .begin_device_demotion(1)
                    .unwrap()
                    .expect("expected demotion plan");
                assert_eq!(plan.pairs, vec![(self.cp_page(), dst)]);
                self.migration = Some(ActiveMigration::Demote(plan));
            }
            10 => {
                let ActiveMigration::Demote(plan) = self.migration.take().unwrap() else {
                    panic!("expected demotion plan");
                };
                let (src, dst) = plan.pairs[0];
                // Complete-page migration (`KvMigrationWorker` on local and threaded executors,
                // `GraphExecutor::migrate_kv_pages` on multi-host parallel executors) overwrites
                // all `plane.unit_bytes` on `dst` without pre-zeroing, clearing `dst`'s junk bit.
                self.v_planes[dst.0 as usize] = self.v_planes[src.0 as usize];
                self.junk_mask &= !(1u64 << dst.0);
                assert_eq!(self.scheduler.commit_device_demotion(plan).unwrap(), 1);
            }
            11 => {
                let ActiveMigration::Demote(plan) = self.migration.take().unwrap() else {
                    panic!("expected demotion plan");
                };
                self.scheduler.abort_kv_migration(plan, true).unwrap();
            }
            12 => {
                let dst = PageId(action[1] as u32);
                let batch = self
                    .scheduler
                    .begin_device_promotion(self.cp, 1)
                    .unwrap()
                    .expect("expected promotion plan");
                assert_eq!(batch.plans.len(), 1);
                let plan = batch.plans.into_iter().next().unwrap();
                assert_eq!(plan.pairs, vec![(self.cp_page(), dst)]);
                self.migration = Some(ActiveMigration::Promote(plan));
            }
            13 => {
                let ActiveMigration::Promote(plan) = self.migration.take().unwrap() else {
                    panic!("expected promotion plan");
                };
                let (src, dst) = plan.pairs[0];
                // Complete-page migration (`KvMigrationWorker` on local and threaded executors,
                // `GraphExecutor::migrate_kv_pages` on multi-host parallel executors) overwrites
                // all `plane.unit_bytes` on `dst` without pre-zeroing, clearing `dst`'s junk bit.
                self.v_planes[dst.0 as usize] = self.v_planes[src.0 as usize];
                self.junk_mask &= !(1u64 << dst.0);
                // `cp` is quiescent and unpinned by readers, so lenient commit moves its page.
                let batch = KvPageMigrationBatch {
                    pairs: plan.pairs.clone(),
                    required_fence: plan.required_fence,
                    plans: vec![plan],
                };
                assert_eq!(
                    self.scheduler
                        .commit_device_promotion_lenient(batch)
                        .unwrap(),
                    1
                );
            }
            14 => {
                let ActiveMigration::Promote(plan) = self.migration.take().unwrap() else {
                    panic!("expected promotion plan");
                };
                self.scheduler.abort_kv_migration(plan, true).unwrap();
            }
            other => panic!("unexpected action {other}"),
        }
        self.assert_invariants();
    }
}

fn replay(path: &[Action]) -> Fixture {
    let mut fixture = Fixture::new();
    fixture.assert_invariants();
    for &action in path {
        fixture.apply(action);
    }
    fixture
}

#[test]
fn reclaimed_page_masking_matches_model() {
    let initial = Fixture::new();
    let start = initial.projection();
    let mut seen = BTreeSet::from([start]);
    let mut edges = BTreeSet::new();
    let mut queue = VecDeque::from([Vec::<Action>::new()]);
    let mut saw_partial_junk_reuse = false;
    let mut saw_partial_junk_masked_read = false;
    let mut saw_partial_junk_restore = false;
    let mut saw_junk_demote = false;
    let mut saw_junk_promote = false;

    while let Some(path) = queue.pop_front() {
        let fixture = replay(&path);
        let before = fixture.projection();
        edges.insert((before, [15, 0, 0], before));
        for action in fixture.actions() {
            let mut next = replay(&path);
            next.apply(action);
            let after = next.projection();
            // Confirm reclaimed junk pages are actively reused without pre-zeroing:
            // projection layout: [0]=cpPage, [1]=aliasedMask, [2]=freeMask, [3]=junkMask,
            // [4]=reqPage, [5]=reqValid, [6]=reqReadExtent, [7]=restorePage, [8]=migDir, [9]=migDst.
            if action[0] == 3 && action[2] == 1 && ((before[3] >> action[1]) & 1) == 1 {
                saw_partial_junk_reuse = true;
                assert_eq!((after[3] >> action[1]) & 1, 1);
            }
            if action[0] == 4 && before[5] == 1 && ((before[3] >> before[4]) & 1) == 1 {
                saw_partial_junk_masked_read = true;
                assert_eq!(after[6], 1);
            }
            if action[0] == 7 && action[1] == 1 && ((before[3] >> before[7]) & 1) == 1 {
                saw_partial_junk_restore = true;
                assert_eq!((after[3] >> before[7]) & 1, 1);
            }
            if action[0] == 10 && ((before[3] >> before[9]) & 1) == 1 {
                saw_junk_demote = true;
                assert_eq!((after[3] >> before[9]) & 1, 0);
            }
            if action[0] == 13 && ((before[3] >> before[9]) & 1) == 1 {
                saw_junk_promote = true;
                assert_eq!((after[3] >> before[9]) & 1, 0);
            }
            edges.insert((before, action, after));
            if seen.insert(after) && path.len() + 1 < MAX_DEPTH {
                let mut child = path.clone();
                child.push(action);
                queue.push_back(child);
            }
        }
    }

    assert!(
        saw_partial_junk_reuse,
        "BFS must cover partial reuse of 0xFF reclaimed page"
    );
    assert!(
        saw_partial_junk_masked_read,
        "BFS must cover masked read of partial 0xFF reclaimed page"
    );
    assert!(
        saw_partial_junk_restore,
        "BFS must cover partial host restore of 0xFF reclaimed page"
    );
    assert!(
        saw_junk_demote,
        "BFS must cover D2H demotion onto 0xFF reclaimed host page"
    );
    assert!(
        saw_junk_promote,
        "BFS must cover H2D promotion onto 0xFF reclaimed device page"
    );
    assert!(
        edges.len() >= 100,
        "unexpectedly small state graph: {}",
        edges.len()
    );

    for (before, action, after) in &edges {
        println!(
            "RECLAIMED_PAGE_MASKING_EDGE [{:?},{:?},{:?}]",
            before.as_slice(),
            action.as_slice(),
            after.as_slice(),
        );
    }
    println!(
        "RECLAIMED_PAGE_MASKING_COVERAGE states={} edges={}",
        seen.len(),
        edges.len(),
    );
}
