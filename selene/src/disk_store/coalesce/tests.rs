/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    collections::{HashSet, VecDeque},
    fs,
    net::TcpListener,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant, UNIX_EPOCH},
};

use super::*;
use crate::{
    CacheGeometry, History, HostStore, INITIAL_STAGED_DISK_RATE, InboundTicket, Layout, PrefixKey,
    StateSlotId, StoreEvent,
    copier::{self, Direction, PageCopier, SharedCopier},
    disk::DiskThread,
    disk_store::{
        DiskStore, DiskTransport, FetchSegment, RECORDS_IN_FLIGHT, Staged,
        tests::{
            FINGERPRINT, IDENTITY, PAGE_RECORD, PAGE_TOKENS, ROW_RECORD, corrupt, geometry,
            header, history, pages, scanned, settled, write_record,
        },
    },
    record,
    shard::{Link, Peer, Sharded, serve},
    slab::{SlabPool, WINDOW_PAGES},
    testing::{SimulatedGpu, TestHistory as PrefixHistory, geometry as rank, test_directory},
    worth_fetching,
};
#[cfg(feature = "codec")]
use crate::{
    StoreOutcome,
    testing::{Ids, checkpoint, poll_until},
};

/// Wraps a `PageCopier` so tests can hold `Direction::In` replies, delay them,
/// or inject per-job submission/reply failures without affecting siblings.
struct GatedCopier {
    inner: SharedCopier,
    layout: Layout,
    hold_in: Arc<Mutex<bool>>,
    held_in: Arc<Mutex<VecDeque<copier::Reply>>>,
    released_jobs: Arc<Mutex<HashSet<JobId>>>,
    fail_job: Arc<Mutex<Option<JobId>>>,
    reply_error: Arc<Mutex<Option<(JobId, Error)>>>,
}

struct GatedCopierHandles {
    copier: SharedCopier,
    hold_in: Arc<Mutex<bool>>,
    held_in: Arc<Mutex<VecDeque<copier::Reply>>>,
    released_jobs: Arc<Mutex<HashSet<JobId>>>,
    fail_job: Arc<Mutex<Option<JobId>>>,
    reply_error: Arc<Mutex<Option<(JobId, Error)>>>,
}

impl GatedCopier {
    fn wrap(inner: SharedCopier, layout: Layout, hold_in: bool) -> GatedCopierHandles {
        let hold = Arc::new(Mutex::new(hold_in));
        let held = Arc::new(Mutex::new(VecDeque::new()));
        let released = Arc::new(Mutex::new(HashSet::new()));
        let fail = Arc::new(Mutex::new(None));
        let reply_err = Arc::new(Mutex::new(None));
        let copier = Arc::new(Mutex::new(Self {
            inner,
            layout,
            hold_in: hold.clone(),
            held_in: held.clone(),
            released_jobs: released.clone(),
            fail_job: fail.clone(),
            reply_error: reply_err.clone(),
        }));
        GatedCopierHandles {
            copier,
            hold_in: hold,
            held_in: held,
            released_jobs: released,
            fail_job: fail,
            reply_error: reply_err,
        }
    }
}

impl PageCopier for GatedCopier {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        lock(&self.inner).decode_counters()
    }

    fn codec_profile(&self) -> Option<[u8; 32]> {
        lock(&self.inner).codec_profile()
    }

    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        lock(&self.inner).codec_receive_profiles()
    }

    #[cfg(feature = "codec")]
    fn async_host_codec(&self) -> Option<crate::codec_copy::HostEncoder> {
        lock(&self.inner).async_host_codec()
    }

    fn submit(&mut self, job: copier::Job) -> Result<()> {
        if job.direction == Direction::In && *self.fail_job.lock().unwrap() == Some(job.id) {
            return Err(invalid("injected private transfer failure"));
        }
        lock(&self.inner).submit(job)
    }

    fn poll(&mut self, replies: &mut Vec<copier::Reply>) {
        let mut incoming = Vec::new();
        lock(&self.inner).poll(&mut incoming);
        let hold = *self.hold_in.lock().unwrap();
        let mut held = self.held_in.lock().unwrap();
        let released = self.released_jobs.lock().unwrap();
        let mut injected = self.reply_error.lock().unwrap();
        for mut reply in incoming {
            if reply.direction == Direction::In
                && injected.as_ref().is_some_and(|(id, _)| *id == reply.id)
            {
                let (_, err) = injected.take().unwrap();
                reply.result = Err(err);
            }
            if hold && reply.direction == Direction::In && !released.contains(&reply.id) {
                held.push_back(reply);
            } else {
                replies.push(reply);
            }
        }
        if !hold {
            while let Some(reply) = held.pop_front() {
                replies.push(reply);
            }
        } else if !released.is_empty() {
            let mut remaining = VecDeque::with_capacity(held.len());
            while let Some(reply) = held.pop_front() {
                if released.contains(&reply.id) {
                    replies.push(reply);
                } else {
                    remaining.push_back(reply);
                }
            }
            *held = remaining;
        }
    }

    fn in_flight(&self) -> usize {
        lock(&self.inner).in_flight() + self.held_in.lock().unwrap().len()
    }

    fn close(&mut self) -> Result<()> {
        *self.hold_in.lock().unwrap() = false;
        self.held_in.lock().unwrap().clear();
        lock(&self.inner).close()
    }
}

/// Wraps a `PageCopier` and delays each completed `Direction::In` reply by a
/// fixed duration to simulate decode and H2D upload latency without blocking
/// the polling loop.
struct DelayedCopier {
    inner: SharedCopier,
    layout: Layout,
    delay: Duration,
    pending: VecDeque<(Instant, copier::Reply)>,
}

impl DelayedCopier {
    fn wrap(inner: SharedCopier, layout: Layout, delay: Duration) -> SharedCopier {
        Arc::new(Mutex::new(Self {
            inner,
            layout,
            delay,
            pending: VecDeque::new(),
        }))
    }
}

impl PageCopier for DelayedCopier {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        lock(&self.inner).decode_counters()
    }

    fn codec_profile(&self) -> Option<[u8; 32]> {
        lock(&self.inner).codec_profile()
    }

    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        lock(&self.inner).codec_receive_profiles()
    }

    #[cfg(feature = "codec")]
    fn async_host_codec(&self) -> Option<crate::codec_copy::HostEncoder> {
        lock(&self.inner).async_host_codec()
    }

    fn submit(&mut self, job: copier::Job) -> Result<()> {
        lock(&self.inner).submit(job)
    }

    fn poll(&mut self, replies: &mut Vec<copier::Reply>) {
        let mut incoming = Vec::new();
        lock(&self.inner).poll(&mut incoming);
        let now = Instant::now();
        for reply in incoming {
            if reply.direction == Direction::In && !self.delay.is_zero() {
                self.pending.push_back((now + self.delay, reply));
            } else {
                replies.push(reply);
            }
        }
        while self
            .pending
            .front()
            .is_some_and(|(ready_at, _)| now >= *ready_at)
        {
            replies.push(self.pending.pop_front().unwrap().1);
        }
    }

    fn in_flight(&self) -> usize {
        lock(&self.inner).in_flight() + self.pending.len()
    }

    fn close(&mut self) -> Result<()> {
        self.pending.clear();
        lock(&self.inner).close()
    }
}

/// Test copier that accepts any `Direction::In` job without decoding payload
/// bytes, so synthetic large v4 headers can be held in flight at full credit.
struct NoopInCopier {
    layout: Layout,
    replies: Vec<copier::Reply>,
}

impl NoopInCopier {
    fn shared(layout: Layout) -> SharedCopier {
        Arc::new(Mutex::new(Self {
            layout,
            replies: Vec::new(),
        }))
    }
}

impl PageCopier for NoopInCopier {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn submit(&mut self, job: copier::Job) -> Result<()> {
        let bytes = job.pages.len() as u64 * self.layout.page_record_bytes
            + u64::from(job.row.is_some()) * self.layout.row_record_bytes;
        self.replies.push(copier::Reply {
            id: job.id,
            window: job.window,
            direction: job.direction,
            result: Ok(()),
            bytes,
            elapsed: Duration::from_micros(1),
            active_elapsed: None,
        });
        Ok(())
    }

    fn poll(&mut self, replies: &mut Vec<copier::Reply>) {
        replies.append(&mut self.replies);
    }

    fn in_flight(&self) -> usize {
        self.replies.len()
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

type ChildBranch = (PrefixHistory, Header, Vec<Vec<u8>>, Vec<u8>);

struct AncestorBranchFixture {
    parent_header: Header,
    parent_pages: Vec<Vec<u8>>,
    children: Vec<ChildBranch>,
}

/// Write a record file for any single- or multi-rank geometry with deterministic
/// page and row bytes; returns the raw page records and row bytes.
fn write_record_for_layout(
    directory: &Path,
    header: &mut Header,
    seed: u8,
) -> (Vec<Vec<u8>>, Vec<u8>) {
    let page_bytes = header.stored_page_bytes() as usize;
    let row_bytes = header.stored_row_bytes() as usize;
    let tail = header.tail_pages as usize;
    let pages: Vec<Vec<u8>> = (0..tail)
        .map(|p| {
            (0..page_bytes)
                .map(|i| (i * 3 + (i >> 12) + p + seed as usize) as u8)
                .collect()
        })
        .collect();
    let row: Vec<u8> = (0..row_bytes)
        .map(|i| (i + (i >> 12) + seed as usize) as u8)
        .collect();
    header.row_checksum = record::checksum(&row);
    let mut file = vec![0u8; header.length_with_row() as usize];
    file[..record::HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
    for (index, page) in pages.iter().enumerate() {
        let sum = record::checksum(page).to_le_bytes();
        let sum_at = header.checksum_segment() as usize + index * 8;
        file[sum_at..sum_at + 8].copy_from_slice(&sum);
        let base = header.page_segment as usize + index * page_bytes;
        file[base..base + page.len()].copy_from_slice(page);
    }
    let row_base = header.row_segment as usize;
    file[row_base..row_base + row.len()].copy_from_slice(&row);
    fs::write(directory.join(record::file_name(&header.key)), file).unwrap();
    (pages, row)
}

/// Write one multi-window parent record and `branch_count` distinct child
/// records under it so each child shares the parent's full page chain.
fn write_shared_ancestor_tree(
    directory: &Path,
    geometry: &[CacheGeometry],
    parent_pages_count: usize,
    child_pages_count: usize,
    branch_count: usize,
) -> AncestorBranchFixture {
    let parent_tokens = parent_pages_count as u64 * PAGE_TOKENS;
    let base_history = history(parent_tokens);
    let mut parent_header = header(geometry, &base_history, parent_tokens, None);
    let (parent_pages, _) = write_record_for_layout(directory, &mut parent_header, 11);
    let mut children = Vec::with_capacity(branch_count);
    for branch in 0..branch_count {
        let mut child_history = base_history.clone();
        let extra_tokens: Vec<u32> = (0..(child_pages_count as u32 * PAGE_TOKENS as u32 + 5))
            .map(|i| i.wrapping_mul(17) ^ (branch as u32 + 1).wrapping_mul(0x9e37_79b9))
            .collect();
        child_history.append(&extra_tokens, &[]).unwrap();
        let child_consumed = child_history.token_count();
        let mut child_header = header(
            geometry,
            &child_history,
            child_consumed,
            Some(parent_tokens),
        );
        let (child_pages, child_row) =
            write_record_for_layout(directory, &mut child_header, 30 + branch as u8);
        children.push((child_history, child_header, child_pages, child_row));
    }
    AncestorBranchFixture {
        parent_header,
        parent_pages,
        children,
    }
}

fn poll_all_fetches(
    store: &mut DiskStore,
    expected: usize,
    deadline: Instant,
) -> Vec<StoreEvent> {
    let mut events = Vec::new();
    while events.len() < expected {
        assert!(
            Instant::now() < deadline,
            "received {} of {expected} fetch events: {events:?}",
            events.len()
        );
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(events.len(), expected);
    events
}

fn connected_pair() -> (std::net::TcpStream, std::net::TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    (client, listener.accept().unwrap().0)
}

fn make_synthetic_packed_header(
    ranks: usize,
    tail_pages: usize,
    stored_unit_bytes: u64,
) -> (Vec<CacheGeometry>, Header) {
    use crate::shared::wire::{
        PackedOffer, PackedUnit,
        packed_unit::{Kind, Representation},
    };
    let geometry: Vec<CacheGeometry> = (0..ranks)
        .map(|_| rank(PAGE_TOKENS, &[("k", 4096), ("v", 4096)], 4096))
        .collect();
    let tokens = tail_pages as u64 * PAGE_TOKENS;
    let hist = history(tokens);
    let base = Header::new(
        &geometry,
        IDENTITY,
        FINGERPRINT,
        hist.key_at(tokens).unwrap(),
        None,
        hist.bucket_at(tokens).unwrap(),
        tail_pages as u32,
        UNIX_EPOCH + Duration::from_secs(1_700_000_000),
    )
    .unwrap();
    let mut units = Vec::with_capacity((tail_pages + 1) * ranks);
    for p in 0..tail_pages {
        for (rank_idx, rank_sizes) in base.ranks.iter().enumerate() {
            units.push(PackedUnit {
                kind: Kind::Page as i32,
                logical_index: p as u64,
                stored_rank: rank_idx as u32,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: rank_sizes.page_record_bytes(),
                stored_length: stored_unit_bytes,
                replicas: Vec::new(),
                stored_crc: (p as u32).wrapping_mul(31) ^ rank_idx as u32,
                original_crc: (p as u32).wrapping_mul(17) ^ rank_idx as u32,
                raw_xxh3: 0,
            });
        }
    }
    for (rank_idx, rank_sizes) in base.ranks.iter().enumerate() {
        units.push(PackedUnit {
            kind: Kind::Row as i32,
            logical_index: 0,
            stored_rank: rank_idx as u32,
            representation: Representation::Packet as i32,
            profile: vec![0x42; 32],
            original_length: rank_sizes.row_record_bytes(),
            stored_length: stored_unit_bytes,
            replicas: Vec::new(),
            stored_crc: 0x99 + rank_idx as u32,
            original_crc: 0xaa + rank_idx as u32,
            raw_xxh3: 0,
        });
    }
    let packed_header = base
        .with_packed(PackedOffer {
            first_page: 0,
            units,
        })
        .unwrap();
    (geometry, packed_header)
}

#[test]
fn header_identity_caches_digest_and_matches_header_equality() {
    fn hash_of(id: &HeaderIdentity) -> u64 {
        let mut hasher = DefaultHasher::new();
        id.hash(&mut hasher);
        hasher.finish()
    }

    let geometry = geometry();
    let hist = history(2 * PAGE_TOKENS);
    let raw_a = header(&geometry, &hist, 2 * PAGE_TOKENS, None);
    let raw_b = raw_a.clone();
    let id_a = HeaderIdentity::new(Arc::new(raw_a.clone()));
    let id_b = HeaderIdentity::new(Arc::new(raw_b));
    let id_a_clone = id_a.clone();
    assert_eq!(id_a, id_b);
    assert_eq!(id_a, id_a_clone);
    assert_eq!(hash_of(&id_a), hash_of(&id_b));
    assert_eq!(hash_of(&id_a), hash_of(&id_a_clone));

    let mut raw_diff = raw_a.clone();
    raw_diff.created += 1;
    let id_diff = HeaderIdentity::new(Arc::new(raw_diff));
    assert_ne!(id_a, id_diff);
    assert_ne!(hash_of(&id_a), hash_of(&id_diff));

    let (_, packed_a) = make_synthetic_packed_header(2, 8, 64);
    let packed_b = packed_a.clone();
    let (_, packed_diff) = make_synthetic_packed_header(2, 8, 128);
    let id_pa = HeaderIdentity::new(Arc::new(packed_a));
    let id_pb = HeaderIdentity::new(Arc::new(packed_b));
    let id_pdiff = HeaderIdentity::new(Arc::new(packed_diff));
    assert_eq!(id_pa, id_pb);
    assert_eq!(hash_of(&id_pa), hash_of(&id_pb));
    assert_ne!(id_pa, id_pdiff);
    assert_ne!(hash_of(&id_pa), hash_of(&id_pdiff));
}

#[test]
fn poll_at_full_window_credit_with_large_packed_header_avoids_demand_rebuild_and_rehashing() {
    let Some(directory) = test_directory("disk-store", "coalesce-packed-poll-cpu") else {
        return;
    };
    let cases = [(1usize, 512usize), (8, 512), (8, 1024)];
    for (ranks, num_pages) in cases {
        let (geom, packed_header) = make_synthetic_packed_header(ranks, num_pages, 64);
        let packed_layout = packed_header.packed.as_ref().unwrap();
        assert_eq!(packed_layout.offer().units.len(), (num_pages + 1) * ranks);

        let path = directory.join(format!("tp{ranks}-p{num_pages}.ckpt"));
        let mut bytes = packed_header.packed_metadata().unwrap();
        bytes.resize(
            (packed_header.page_segment + packed_layout.physical_bytes()) as usize,
            0x3c,
        );
        fs::write(&path, &bytes).unwrap();

        let layout = Layout::new(&geom).unwrap();
        for fetches in [1usize, RECORDS_IN_FLIGHT] {
            let pool = SlabPool::new(layout.page_record_bytes, 1, 1).unwrap();
            let inner = NoopInCopier::shared(layout.clone());
            let gates = GatedCopier::wrap(inner, layout.clone(), true);
            let mut staged = Staged::new(
                Some(pool),
                gates.copier,
                DiskThread::start("packed-poll-cpu").unwrap(),
            );
            for i in 0..fetches {
                let seg = FetchSegment {
                    path: path.clone(),
                    header: packed_header.clone(),
                    first_page: 0,
                    pages: num_pages as u32,
                    row: true,
                };
                let base = (i as u32 + 1) * 4096;
                let ticket = InboundTicket {
                    key: packed_header.key,
                    pages: pages(base..base + num_pages as u32),
                    slot: StateSlotId(i as u32 + 1),
                };
                staged.fetch(JobId(i as u64 + 1), vec![seg], &ticket).unwrap();
            }

            // Wait until every active fetch has filled both window credits (2/2)
            // and both disk reads have completed into the gated copier queue.
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut events = Vec::new();
            while gates.held_in.lock().unwrap().len() < fetches * WINDOWS_IN_FLIGHT {
                assert!(Instant::now() < deadline);
                staged.poll(&mut events).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(events.is_empty());

            // Measure 1,000 poll() ticks at full 2/2 window credit: demand must
            // never rebuild and HeaderIdentity must never re-hash packed::Layout.
            let builds_before = staged.demand_builds();
            let mut samples_ns = Vec::with_capacity(1000);
            for _ in 0..1000 {
                let t0 = Instant::now();
                staged.poll(&mut events).unwrap();
                samples_ns.push(t0.elapsed().as_nanos() as u64);
            }
            assert!(events.is_empty());
            assert_eq!(
                staged.demand_builds(),
                builds_before,
                "tp{ranks} p{num_pages} fetches={fetches}: full-credit poll must not rebuild demand"
            );
            samples_ns.sort_unstable();
            let mean_us = (samples_ns.iter().sum::<u64>() as f64) / (samples_ns.len() as f64 * 1000.0);
            let p99_us = samples_ns[(samples_ns.len() * 99) / 100] as f64 / 1000.0;
            eprintln!(
                "packed_poll_bench tp={ranks} pages={num_pages} units={} fetches={fetches}: mean={mean_us:.3} us p99={p99_us:.3} us",
                packed_layout.offer().units.len()
            );
            // Generous guard even for debug builds; release builds stay well under 2 us.
            assert!(
                mean_us < 200.0,
                "tp{ranks} p{num_pages} fetches={fetches}: full-credit poll stalled at {mean_us:.3} us"
            );

            // Release one upload from fetch 1 so start_new_windows builds demand and
            // hashes WindowKeys across all fetches; cached HeaderIdentity keeps
            // this pass fast even on 8,200 PackedUnits.
            let one_reply = gates.held_in.lock().unwrap().pop_front().unwrap();
            staged.apply_device_transfer(one_reply);
            let t_credit = Instant::now();
            staged.poll(&mut events).unwrap();
            let credit_us = t_credit.elapsed().as_secs_f64() * 1e6;
            assert!(
                staged.demand_builds() > builds_before,
                "expected demand build when a fetch regained window credit"
            );
            eprintln!(
                "packed_demand_pass tp={ranks} pages={num_pages} fetches={fetches}: {credit_us:.3} us"
            );

            *gates.hold_in.lock().unwrap() = false;
            while events.len() < fetches {
                assert!(Instant::now() < deadline);
                staged.poll(&mut events).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(settled(&staged));
            staged.close().unwrap();
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn aligned_windows_align_to_window_boundaries_for_device_coalescing() {
    let from_zero = plan_windows([(0u32, 130usize, false)], true);
    let from_ten = plan_windows([(10u32, 120usize, false)], true);
    let summarize = |plans: &[WindowPlan]| -> Vec<_> {
        plans
            .iter()
            .map(|p| (p.segment, p.index, p.first, p.count, p.offset, p.row))
            .collect()
    };
    assert_eq!(
        summarize(&from_zero),
        [
            (0, 0, 0, 64, 0, false),
            (0, 1, 64, 64, 64, false),
            (0, 2, 128, 2, 128, false),
        ]
    );
    assert_eq!(
        summarize(&from_ten),
        [
            (0, 0, 10, 54, 0, false),
            (0, 1, 64, 64, 54, false),
            (0, 2, 128, 2, 118, false),
        ]
    );
    assert_eq!(
        (from_zero[1].first, from_zero[1].count, from_zero[1].row),
        (from_ten[1].first, from_ten[1].count, from_ten[1].row)
    );
    assert_eq!(
        (from_zero[2].first, from_zero[2].count, from_zero[2].row),
        (from_ten[2].first, from_ten[2].count, from_ten[2].row)
    );
    assert_eq!(
        summarize(&plan_windows(
            [(5, 3, false), (0, 0, false), (10, 120, true)],
            true,
        )),
        [
            (0, 0, 5, 3, 0, false),
            (2, 1, 10, 54, 3, false),
            (2, 2, 64, 64, 57, false),
            (2, 3, 128, 2, 121, true),
        ]
    );
    assert_eq!(
        summarize(&plan_windows([(0, 0, true)], true)),
        [(0, 0, 0, 0, 0, true)]
    );
    assert_eq!(
        summarize(&plan_windows([(64, 64, true)], true)),
        [(0, 0, 64, 64, 0, true)]
    );
    assert!(plan_windows([], true).is_empty());
    assert!(plan_windows([(0, 0, false)], true).is_empty());
}

#[test]
fn raw_fetch_rejects_incompatible_destinations_before_open() {
    let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 4096); 2];
    let layout = Layout::new(&geometry).unwrap();
    let mut root = header(&geometry, &history(128), 128, None);
    let replication = record::Replication {
        pages: true,
        row: true,
    };
    root.set_replication(replication).unwrap();
    let ticket = InboundTicket {
        key: root.key,
        pages: pages(0..2),
        slot: StateSlotId(1),
    };
    let mut empty = root.clone();
    empty.ranks.clear();
    let mut wide = root.clone();
    for rank in &mut wide.ranks {
        rank.planes[0] *= 2;
    }
    wide.set_replication(replication).unwrap();
    let mut long_row = root.clone();
    for rank in &mut long_row.ranks {
        rank.row_bytes *= 3;
    }
    let bytes = layout.page_record_bytes;
    for (bad, slot_bytes, reason) in [
        (empty, bytes, "raw fetch geometry"),
        (wide, bytes, "raw fetch geometry"),
        (long_row, bytes, "raw fetch geometry"),
        (root.clone(), bytes / 2, "slot sizes"),
    ] {
        let pool = SlabPool::new(slot_bytes, 4, 4).unwrap();
        let (copier, _) = SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut staged = Staged::new(
            Some(pool.clone()),
            copier,
            DiskThread::start("reject-raw").unwrap(),
        );
        let segment = |header, row| FetchSegment {
            path: record::file_name(&root.key).into(),
            header,
            first_page: u32::from(row),
            pages: 1,
            row,
        };
        let plan = vec![segment(root.clone(), false), segment(bad, true)];
        let err = staged.fetch(JobId(1), plan, &ticket).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
        assert_eq!(staged.disk_opens(), 0);
        assert_eq!(pool.free_slots(), 4);
        assert!(settled(&staged));
        staged.close().unwrap();
    }
}

#[test]
fn replicated_restores_prefetch_four_suffixes_in_fragmented_intake() {
    // Each suffix has 61 pages and a row of nine page shares. Compare the
    // physical occupancy before polling, so disk speed cannot affect the count.
    for (pages, row, slots_per_window, queued) in [
        (true, true, 19, 4),
        (true, false, 25, 3),
        (false, true, 64, 1),
        (false, false, 70, 1),
    ] {
        check_intake(record::Replication { pages, row }, slots_per_window, queued);
    }
}

fn check_intake(replication: record::Replication, slots_per_window: usize, queued: usize) {
    let Some(directory) = test_directory("disk-store", "replica-intake") else {
        return;
    };
    const RANKS: usize = 4;
    const SKIP: usize = 3;
    const REQUESTS: usize = 4;
    const ROW_BLOCKS: usize = 9;
    let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], ROW_BLOCKS as u64 * 4096); RANKS];
    let layout = Layout::new(&geometry).unwrap();
    let mut inputs = Vec::new();
    for seed in 1..=REQUESTS {
        let mut h = PrefixHistory::new(IDENTITY);
        h.append(
            &vec![seed as u32; WINDOW_PAGES * PAGE_TOKENS as usize + 1],
            &[],
        )
        .unwrap();
        let mut root = header(&geometry, &h, h.token_count(), None);
        root.set_replication(replication).unwrap();
        let (stored, row) = write_record_for_layout(&directory, &mut root, seed as u8);
        inputs.push((h, stored, row));
    }
    let guard = record::DirectoryLock::acquire(&directory).unwrap();
    let records = record::scan(
        &guard,
        &IDENTITY,
        &FINGERPRINT,
        PAGE_TOKENS,
        &record::rank_sizes(&geometry),
    )
    .unwrap();
    // Alternate occupied and free slots so crossing a slot boundary cannot
    // rely on the next allocation being physically adjacent.
    let budget = 76;
    let pool = SlabPool::new(layout.page_record_bytes, 2 * budget, budget).unwrap();
    let slots = pool.allocate(2 * budget).unwrap();
    pool.release(slots.iter().step_by(2).copied());
    let (inner, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let gates = GatedCopier::wrap(inner, layout, true);
    let mut store = DiskStore::new(
        guard,
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            gates.copier,
            DiskThread::start("replica-intake").unwrap(),
        )),
    )
    .unwrap();
    for (i, (h, _, _)) in inputs.iter().enumerate() {
        let hit = store
            .lookup(h, SKIP as u64 * PAGE_TOKENS, u64::MAX)
            .unwrap();
        let base = (i * WINDOW_PAGES) as u32;
        let ticket = InboundTicket {
            key: hit.key,
            pages: pages(base + SKIP as u32..base + WINDOW_PAGES as u32),
            slot: StateSlotId(i as u32 + 1),
        };
        store.fetch(hit, ticket).unwrap();
    }
    let reads = store.transport_mut().staged().unwrap().disk_window_reads();
    let used = budget - pool.free_slots();
    eprintln!("raw restore {replication:?}: {reads} windows, {used}/{budget} staging slots");
    assert_eq!((reads, used), (queued as u64, queued * slots_per_window));
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut events = Vec::new();
    while gates.held_in.lock().unwrap().len() < queued {
        assert!(Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        assert!(events.is_empty(), "{events:?}");
        std::thread::yield_now();
    }
    assert_eq!(pool.free_slots(), budget - used);
    assert!(store.index().nodes().all(|node| node.pinned()));
    *gates.hold_in.lock().unwrap() = false;
    let (_, pages, row) = &inputs[0];
    let payload = ((pages.len() - SKIP) * pages[0].len() + row.len()) as u64;
    for event in poll_all_fetches(&mut store, REQUESTS, deadline) {
        assert!(matches!(event, StoreEvent::Fetched { result: Ok(n), .. } if n == payload));
    }
    assert_eq!(pool.free_slots(), budget);
    assert!(store.index().nodes().all(|node| !node.pinned()));
    assert!(settled(store.transport_mut().staged().unwrap()));
    let check = |actual: &[u8], stored: &[u8], replicated: bool| {
        let copies = if replicated { RANKS } else { 1 };
        assert_eq!(actual.len(), stored.len() * copies);
        assert!(actual.chunks_exact(stored.len()).all(|part| part == stored));
    };
    for (i, (_, stored, row)) in inputs.iter().enumerate() {
        for (p, expected) in stored.iter().enumerate().skip(SKIP) {
            let id = (i * WINDOW_PAGES + p) as u32;
            check(&gpu.pages.lock().unwrap()[&id], expected, replication.pages);
        }
        let slot = i as u32 + 1;
        check(&gpu.rows.lock().unwrap()[&slot], row, replication.row);
    }
    pool.release(slots.into_iter().skip(1).step_by(2));
    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn concurrent_burst_coalesces_shared_ancestor_opens_and_window_reads() {
    let Some(directory) = test_directory("disk-store", "coalesce-burst") else {
        return;
    };
    const PARENT_PAGES: usize = 3 * WINDOW_PAGES + 5;
    const CHILD_PAGES: usize = 3;
    const BRANCHES: usize = 6;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture =
        write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, BRANCHES);
    let mut records = vec![scanned(&directory, fixture.parent_header.clone(), 0, true)];
    for (i, (_, child_header, _, _)) in fixture.children.iter().enumerate() {
        records.push(scanned(&directory, child_header.clone(), i as u64 + 1, true));
    }
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (copier, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            copier,
            DiskThread::start("coalesce-burst").unwrap(),
        )),
    )
    .unwrap();

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let mut tickets = Vec::with_capacity(BRANCHES);
    for (branch, (child_history, child_header, _, _)) in fixture.children.iter().enumerate() {
        let hit = store.lookup(child_history, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, child_header.key);
        assert_eq!(hit.pages, total_pages as usize);
        let base = (branch as u32 + 1) * 1000;
        let ticket = InboundTicket {
            key: child_header.key,
            pages: pages(base..base + total_pages),
            slot: StateSlotId(branch as u32 + 1),
        };
        store.fetch(hit, ticket.clone()).unwrap();
        tickets.push(ticket);
    }

    let events = poll_all_fetches(&mut store, BRANCHES, Instant::now() + Duration::from_secs(30));
    let expected_bytes = (PARENT_PAGES + CHILD_PAGES) as u64 * PAGE_RECORD + ROW_RECORD;
    for event in &events {
        match event {
            StoreEvent::Fetched {
                result: Ok(bytes), ..
            } => assert_eq!(*bytes, expected_bytes),
            other => panic!("unexpected fetch event: {other:?}"),
        }
    }

    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(staged.disk_opens(), 1 + BRANCHES as u64);
    assert_eq!(staged.disk_window_reads(), 4 + BRANCHES as u64);
    assert_eq!(staged.coalesced_windows(), 4 * (BRANCHES as u64 - 1));
    assert_eq!(pool.free_slots(), pool.slot_count());
    assert!(store.index().nodes().all(|node| !node.pinned()));

    let gpu_pages = gpu.pages.lock().unwrap();
    let gpu_rows = gpu.rows.lock().unwrap();
    for (branch, (_, _, child_pages, child_row)) in fixture.children.iter().enumerate() {
        let ticket = &tickets[branch];
        for (index, expected) in fixture.parent_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[index].0], expected);
        }
        for (index, expected) in child_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[PARENT_PAGES + index].0], expected);
        }
        assert_eq!(&gpu_rows[&ticket.slot.0], child_row);
    }

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn staggered_arrival_attaches_out_of_order_to_in_flight_windows() {
    let Some(directory) = test_directory("disk-store", "coalesce-staggered") else {
        return;
    };
    const PARENT_PAGES: usize = 4 * WINDOW_PAGES;
    const CHILD_PAGES: usize = 4;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture = write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, 2);
    let records = vec![
        scanned(&directory, fixture.parent_header.clone(), 0, true),
        scanned(&directory, fixture.children[0].1.clone(), 1, true),
        scanned(&directory, fixture.children[1].1.clone(), 2, true),
    ];
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (inner, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let gates = GatedCopier::wrap(inner, layout.clone(), true);
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            gates.copier,
            DiskThread::start("coalesce-staggered").unwrap(),
        )),
    )
    .unwrap();

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let hit_a = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
    let ticket_a = InboundTicket {
        key: hit_a.key,
        pages: pages(1000..1000 + total_pages),
        slot: StateSlotId(1),
    };
    store.fetch(hit_a, ticket_a.clone()).unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut events = Vec::new();
    while gates.held_in.lock().unwrap().len() < 2 {
        assert!(Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    {
        let w0 = gates.held_in.lock().unwrap().pop_front().unwrap();
        assert_eq!(w0.window, 0);
        store
            .transport_mut()
            .staged_mut()
            .unwrap()
            .apply_device_transfer(w0);
    }
    while gates.held_in.lock().unwrap().len() < 2 {
        assert!(Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty());

    let hit_b = store.lookup(&fixture.children[1].0, 0, u64::MAX).unwrap();
    let ticket_b = InboundTicket {
        key: hit_b.key,
        pages: pages(2000..2000 + total_pages),
        slot: StateSlotId(2),
    };
    store.fetch(hit_b, ticket_b.clone()).unwrap();
    assert_eq!(
        store.transport_mut().staged().unwrap().coalesced_windows(),
        2
    );

    *gates.hold_in.lock().unwrap() = false;
    let done = poll_all_fetches(&mut store, 2, deadline);
    assert!(
        done.iter()
            .all(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
    );

    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(staged.disk_opens(), 3);
    assert!(staged.coalesced_windows() >= 2);
    assert_eq!(staged.disk_window_reads() + staged.coalesced_windows(), 10);
    assert_eq!(pool.free_slots(), pool.slot_count());

    let gpu_pages = gpu.pages.lock().unwrap();
    let gpu_rows = gpu.rows.lock().unwrap();
    for (ticket, (_, _, child_pages, child_row)) in [
        (&ticket_a, &fixture.children[0]),
        (&ticket_b, &fixture.children[1]),
    ] {
        for (index, expected) in fixture.parent_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[index].0], expected);
        }
        for (index, expected) in child_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[PARENT_PAGES + index].0], expected);
        }
        assert_eq!(&gpu_rows[&ticket.slot.0], child_row);
    }

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn different_skip_pages_coalesce_aligned_windows_to_exact_gpu_pages() {
    let Some(directory) = test_directory("disk-store", "coalesce-skip-pages") else {
        return;
    };
    const PARENT_PAGES: usize = 3 * WINDOW_PAGES + 7;
    const CHILD_PAGES: usize = 5;
    const SKIP_PAGES: usize = 10;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture = write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, 2);
    let records = vec![
        scanned(&directory, fixture.parent_header.clone(), 0, true),
        scanned(&directory, fixture.children[0].1.clone(), 1, true),
        scanned(&directory, fixture.children[1].1.clone(), 2, true),
    ];
    let intake = crate::offload::intake_slots(&layout, 2);
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (inner, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let gates = GatedCopier::wrap(inner, layout.clone(), true);
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            gates.copier,
            DiskThread::start("coalesce-skip").unwrap(),
        )),
    )
    .unwrap();

    let hit_a = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
    let hit_b = store
        .lookup(
            &fixture.children[1].0,
            SKIP_PAGES as u64 * PAGE_TOKENS,
            u64::MAX,
        )
        .unwrap();
    assert_eq!(hit_a.chain.skip_pages, 0);
    assert_eq!(hit_b.chain.skip_pages, SKIP_PAGES);
    assert_eq!(hit_a.pages, PARENT_PAGES + CHILD_PAGES);
    assert_eq!(hit_b.pages, PARENT_PAGES - SKIP_PAGES + CHILD_PAGES);

    let ticket_a = InboundTicket {
        key: hit_a.key,
        pages: pages(1000..1000 + hit_a.pages as u32),
        slot: StateSlotId(1),
    };
    let ticket_b = InboundTicket {
        key: hit_b.key,
        pages: pages(2000..2000 + hit_b.pages as u32),
        slot: StateSlotId(2),
    };
    store.fetch(hit_a, ticket_a.clone()).unwrap();
    store.fetch(hit_b, ticket_b.clone()).unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut events = Vec::new();
    while gates.held_in.lock().unwrap().len() < 2 {
        assert!(Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    *gates.hold_in.lock().unwrap() = false;
    let done = poll_all_fetches(&mut store, 2, deadline);
    assert!(
        done.iter()
            .all(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
    );

    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(staged.disk_opens(), 3);
    assert_eq!(staged.coalesced_windows(), 3);
    assert_eq!(staged.disk_window_reads(), 7);
    assert_eq!(pool.free_slots(), pool.slot_count());

    let gpu_pages = gpu.pages.lock().unwrap();
    let gpu_rows = gpu.rows.lock().unwrap();
    for (index, expected) in fixture.parent_pages.iter().enumerate() {
        assert_eq!(&gpu_pages[&ticket_a.pages[index].0], expected);
    }
    for (index, expected) in fixture.children[0].2.iter().enumerate() {
        assert_eq!(
            &gpu_pages[&ticket_a.pages[PARENT_PAGES + index].0],
            expected
        );
    }
    assert_eq!(&gpu_rows[&ticket_a.slot.0], &fixture.children[0].3);

    for (index, expected) in fixture.parent_pages[SKIP_PAGES..].iter().enumerate() {
        assert_eq!(&gpu_pages[&ticket_b.pages[index].0], expected);
    }
    for (index, expected) in fixture.children[1].2.iter().enumerate() {
        assert_eq!(
            &gpu_pages[&ticket_b.pages[PARENT_PAGES - SKIP_PAGES + index].0],
            expected
        );
    }
    assert_eq!(&gpu_rows[&ticket_b.slot.0], &fixture.children[1].3);

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn private_failure_isolation_preserves_sibling_sharing_ancestor() {
    for inject_transfer_failure in [false, true] {
        let Some(directory) = test_directory(
            "disk-store",
            &format!("coalesce-private-fail-{inject_transfer_failure}"),
        ) else {
            return;
        };
        const PARENT_PAGES: usize = 2 * WINDOW_PAGES + 4;
        const CHILD_PAGES: usize = 3;
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let fixture =
            write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, 2);
        if !inject_transfer_failure {
            let bad_child_path = directory.join(record::file_name(&fixture.children[0].1.key));
            corrupt(&bad_child_path, fixture.children[0].1.page_segment + 64);
        }
        let records = vec![
            scanned(&directory, fixture.parent_header.clone(), 0, true),
            scanned(&directory, fixture.children[0].1.clone(), 1, true),
            scanned(&directory, fixture.children[1].1.clone(), 2, true),
        ];
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
        let (inner, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
        let gates = GatedCopier::wrap(inner, layout.clone(), false);
        if inject_transfer_failure {
            *gates.fail_job.lock().unwrap() = Some(JobId(1));
        }
        let mut store = DiskStore::new(
            record::DirectoryLock::acquire(&directory).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            records,
            Box::new(Staged::new(
                Some(pool.clone()),
                gates.copier,
                DiskThread::start("coalesce-private-fail").unwrap(),
            )),
        )
        .unwrap();

        let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
        let hit_bad = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
        let hit_good = store.lookup(&fixture.children[1].0, 0, u64::MAX).unwrap();
        let ticket_bad = InboundTicket {
            key: hit_bad.key,
            pages: pages(1000..1000 + total_pages),
            slot: StateSlotId(1),
        };
        let ticket_good = InboundTicket {
            key: hit_good.key,
            pages: pages(2000..2000 + total_pages),
            slot: StateSlotId(2),
        };
        store.fetch(hit_bad, ticket_bad).unwrap();
        store.fetch(hit_good, ticket_good.clone()).unwrap();

        let events = poll_all_fetches(&mut store, 2, Instant::now() + Duration::from_secs(30));
        let mut saw_bad = false;
        let mut saw_good = false;
        for event in events {
            match event {
                StoreEvent::Fetched { key, result } if key == fixture.children[0].1.key => {
                    let error = result.unwrap_err();
                    assert_eq!(error.is_record_read(), !inject_transfer_failure);
                    saw_bad = true;
                }
                StoreEvent::Fetched { key, result } if key == fixture.children[1].1.key => {
                    let expected_bytes =
                        (PARENT_PAGES + CHILD_PAGES) as u64 * PAGE_RECORD + ROW_RECORD;
                    assert_eq!(result.unwrap(), expected_bytes);
                    saw_good = true;
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(saw_bad && saw_good);

        let staged = store.transport_mut().staged().unwrap();
        assert!(settled(staged));
        assert!(staged.coalesced_windows() >= 1);
        assert_eq!(pool.free_slots(), pool.slot_count());
        assert!(store.index().nodes().all(|node| !node.pinned()));

        let gpu_pages = gpu.pages.lock().unwrap();
        let gpu_rows = gpu.rows.lock().unwrap();
        for (index, expected) in fixture.parent_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket_good.pages[index].0], expected);
        }
        for (index, expected) in fixture.children[1].2.iter().enumerate() {
            assert_eq!(
                &gpu_pages[&ticket_good.pages[PARENT_PAGES + index].0],
                expected
            );
        }
        assert_eq!(&gpu_rows[&ticket_good.slot.0], &fixture.children[1].3);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn shared_ancestor_failure_propagates_to_all_followers_without_leaks() {
    for corrupt_header in [false, true] {
        let Some(directory) = test_directory(
            "disk-store",
            &format!("coalesce-shared-fail-{corrupt_header}"),
        ) else {
            return;
        };
        const PARENT_PAGES: usize = 2 * WINDOW_PAGES + 4;
        const CHILD_PAGES: usize = 3;
        const BRANCHES: usize = 4;
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let fixture =
            write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, BRANCHES);
        let parent_path = directory.join(record::file_name(&fixture.parent_header.key));
        if corrupt_header {
            corrupt(&parent_path, 0);
        } else {
            corrupt(&parent_path, fixture.parent_header.page_segment + 128);
        }
        let mut records = vec![scanned(&directory, fixture.parent_header.clone(), 0, true)];
        for (i, (_, child_header, _, _)) in fixture.children.iter().enumerate() {
            records.push(scanned(&directory, child_header.clone(), i as u64 + 1, true));
        }
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
        let (copier, _) = SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = DiskStore::new(
            record::DirectoryLock::acquire(&directory).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            records,
            Box::new(Staged::new(
                Some(pool.clone()),
                copier,
                DiskThread::start("coalesce-shared-fail").unwrap(),
            )),
        )
        .unwrap();

        let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
        for (branch, (child_history, child_header, _, _)) in fixture.children.iter().enumerate() {
            let hit = store.lookup(child_history, 0, u64::MAX).unwrap();
            let base = (branch as u32 + 1) * 1000;
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: child_header.key,
                        pages: pages(base..base + total_pages),
                        slot: StateSlotId(branch as u32 + 1),
                    },
                )
                .unwrap();
        }

        let events =
            poll_all_fetches(&mut store, BRANCHES, Instant::now() + Duration::from_secs(30));
        for event in events {
            match event {
                StoreEvent::Fetched {
                    result: Err(error), ..
                } => {
                    assert!(
                        error.is_record_read(),
                        "corrupt_header={corrupt_header}: expected record_read error, got {error}"
                    );
                }
                other => panic!("corrupt_header={corrupt_header}: unexpected event {other:?}"),
            }
        }

        let staged = store.transport_mut().staged().unwrap();
        assert!(settled(staged));
        assert_eq!(staged.disk_opens(), 1);
        assert_eq!(pool.free_slots(), pool.slot_count());
        assert!(store.index().nodes().all(|node| !node.pinned()));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn staged_close_drains_active_coalesced_fetches_cleanly() {
    let Some(directory) = test_directory("disk-store", "coalesce-close-drain") else {
        return;
    };
    const PARENT_PAGES: usize = 3 * WINDOW_PAGES;
    const CHILD_PAGES: usize = 4;
    const BRANCHES: usize = 4;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture =
        write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, BRANCHES);
    let mut records = vec![scanned(&directory, fixture.parent_header.clone(), 0, true)];
    for (i, (_, child_header, _, _)) in fixture.children.iter().enumerate() {
        records.push(scanned(&directory, child_header.clone(), i as u64 + 1, true));
    }
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (copier, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            copier,
            DiskThread::start("coalesce-close-drain").unwrap(),
        )),
    )
    .unwrap();

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let mut tickets = Vec::with_capacity(BRANCHES);
    for (branch, (child_history, child_header, _, _)) in fixture.children.iter().enumerate() {
        let hit = store.lookup(child_history, 0, u64::MAX).unwrap();
        let base = (branch as u32 + 1) * 1000;
        let ticket = InboundTicket {
            key: child_header.key,
            pages: pages(base..base + total_pages),
            slot: StateSlotId(branch as u32 + 1),
        };
        store.fetch(hit, ticket.clone()).unwrap();
        tickets.push(ticket);
    }

    store.close().unwrap();
    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(pool.free_slots(), pool.slot_count());
    assert!(store.index().nodes().all(|node| !node.pinned()));
    assert_eq!(store.stats().fetched, BRANCHES as u64);

    let gpu_pages = gpu.pages.lock().unwrap();
    let gpu_rows = gpu.rows.lock().unwrap();
    for (branch, (_, _, child_pages, child_row)) in fixture.children.iter().enumerate() {
        let ticket = &tickets[branch];
        for (index, expected) in fixture.parent_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[index].0], expected);
        }
        for (index, expected) in child_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[PARENT_PAGES + index].0], expected);
        }
        assert_eq!(&gpu_rows[&ticket.slot.0], child_row);
    }

    drop(gpu_pages);
    drop(gpu_rows);
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn misaligned_follower_attaching_to_shared_partial_tail_and_row_matches_private_restore() {
    let Some(directory) = test_directory("disk-store", "coalesce-misaligned-follower") else {
        return;
    };
    const PARENT_PAGES: usize = WINDOW_PAGES + 7;
    const LEAF_PAGES: usize = 19;
    const SKIP_PAGES: usize = 13;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture = write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, LEAF_PAGES, 1);
    let (ref leaf_history, ref leaf_header, ref leaf_pages, ref leaf_row) = fixture.children[0];
    let records = vec![
        scanned(&directory, fixture.parent_header.clone(), 0, true),
        scanned(&directory, leaf_header.clone(), 1, true),
    ];

    let private_dir = directory.join("private-lock");
    fs::create_dir_all(&private_dir).unwrap();
    let intake = crate::offload::intake_slots(&layout, 2);
    let private_pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (private_copier, private_gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let mut private_store = DiskStore::new(
        record::DirectoryLock::acquire(&private_dir).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry.clone(),
        records.clone(),
        Box::new(Staged::new(
            Some(private_pool),
            private_copier,
            DiskThread::start("private-baseline").unwrap(),
        )),
    )
    .unwrap();
    let hit_private = private_store
        .lookup(leaf_history, SKIP_PAGES as u64 * PAGE_TOKENS, u64::MAX)
        .unwrap();
    assert_eq!(hit_private.chain.skip_pages, SKIP_PAGES);
    assert_eq!(hit_private.pages, PARENT_PAGES - SKIP_PAGES + LEAF_PAGES);
    let ticket_private = InboundTicket {
        key: hit_private.key,
        pages: pages(3000..3000 + hit_private.pages as u32),
        slot: StateSlotId(5),
    };
    private_store
        .fetch(hit_private, ticket_private.clone())
        .unwrap();
    let private_done = poll_all_fetches(
        &mut private_store,
        1,
        Instant::now() + Duration::from_secs(30),
    );
    assert!(matches!(
        private_done.as_slice(),
        [StoreEvent::Fetched { result: Ok(_), .. }]
    ));
    assert_eq!(
        private_store
            .transport_mut()
            .staged()
            .unwrap()
            .coalesced_windows(),
        0
    );

    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (inner, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let gates = GatedCopier::wrap(inner, layout, true);
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            gates.copier,
            DiskThread::start("coalesce-misaligned-follower").unwrap(),
        )),
    )
    .unwrap();

    let hit_a = store.lookup(leaf_history, 0, u64::MAX).unwrap();
    let ticket_a = InboundTicket {
        key: hit_a.key,
        pages: pages(1000..1000 + (PARENT_PAGES + LEAF_PAGES) as u32),
        slot: StateSlotId(1),
    };
    store.fetch(hit_a, ticket_a.clone()).unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut events = Vec::new();
    while gates.held_in.lock().unwrap().len() < 2 {
        assert!(Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    {
        let w0 = gates.held_in.lock().unwrap().pop_front().unwrap();
        assert_eq!(w0.window, 0);
        store
            .transport_mut()
            .staged_mut()
            .unwrap()
            .apply_device_transfer(w0);
    }
    while gates.held_in.lock().unwrap().len() < 2 {
        assert!(Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty());

    let hit_b = store
        .lookup(leaf_history, SKIP_PAGES as u64 * PAGE_TOKENS, u64::MAX)
        .unwrap();
    assert_eq!(hit_b.chain.skip_pages, SKIP_PAGES);
    let ticket_b = InboundTicket {
        key: hit_b.key,
        pages: pages(2000..2000 + hit_b.pages as u32),
        slot: StateSlotId(2),
    };
    store.fetch(hit_b, ticket_b.clone()).unwrap();
    assert_eq!(
        store.transport_mut().staged().unwrap().coalesced_windows(),
        2
    );

    *gates.hold_in.lock().unwrap() = false;
    let done = poll_all_fetches(&mut store, 2, deadline);
    assert!(
        done.iter()
            .all(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
    );

    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(staged.disk_opens(), 3);
    assert_eq!(staged.disk_window_reads(), 4);
    assert_eq!(staged.coalesced_windows(), 2);
    assert_eq!(pool.free_slots(), pool.slot_count());

    let gpu_pages = gpu.pages.lock().unwrap();
    let gpu_rows = gpu.rows.lock().unwrap();
    let baseline_pages = private_gpu.pages.lock().unwrap();
    let baseline_rows = private_gpu.rows.lock().unwrap();

    assert_eq!(ticket_b.pages.len(), ticket_private.pages.len());
    for (coalesced_id, private_id) in ticket_b.pages.iter().zip(&ticket_private.pages) {
        assert_eq!(&gpu_pages[&coalesced_id.0], &baseline_pages[&private_id.0]);
    }
    assert_eq!(
        &gpu_rows[&ticket_b.slot.0],
        &baseline_rows[&ticket_private.slot.0]
    );
    for (index, expected) in fixture.parent_pages[SKIP_PAGES..]
        .iter()
        .chain(leaf_pages.iter())
        .enumerate()
    {
        assert_eq!(&gpu_pages[&ticket_b.pages[index].0], expected);
    }
    assert_eq!(&gpu_rows[&ticket_b.slot.0], leaf_row);

    for (index, expected) in fixture
        .parent_pages
        .iter()
        .chain(leaf_pages.iter())
        .enumerate()
    {
        assert_eq!(&gpu_pages[&ticket_a.pages[index].0], expected);
    }
    assert_eq!(&gpu_rows[&ticket_a.slot.0], leaf_row);

    drop(gpu_pages);
    drop(gpu_rows);
    drop(baseline_pages);
    drop(baseline_rows);
    private_store.close().unwrap();
    store.close().unwrap();
    drop(private_store);
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn coalesced_restores_keep_inbound_rate_end_to_end_and_bytes_in_logical() {
    let Some(directory) = test_directory("disk-store", "coalesce-inbound-rate") else {
        return;
    };
    const PAGES: usize = 2 * WINDOW_PAGES;
    const CONCURRENT: usize = RECORDS_IN_FLIGHT;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let full = history(PAGES as u64 * PAGE_TOKENS);
    let mut record_header = header(&geometry, &full, PAGES as u64 * PAGE_TOKENS, None);
    write_record(&directory, &mut record_header, 21);
    let scanned_records = vec![scanned(&directory, record_header.clone(), 0, true)];
    let expected_logical_bytes = PAGES as u64 * PAGE_RECORD + ROW_RECORD;

    // Single restore with a 60 ms upload delay: inbound_rate reflects end-to-end
    // wall time (including upload), not disk-read-only time.
    let single_delay = Duration::from_millis(60);
    let single_stats = {
        let lock_dir = directory.join("single-lock");
        fs::create_dir_all(&lock_dir).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
        let (inner, _) = SimulatedGpu::shared_mapped(&geometry).unwrap();
        let copier = DelayedCopier::wrap(inner, layout.clone(), single_delay);
        let mut store = DiskStore::new(
            record::DirectoryLock::acquire(&lock_dir).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry.clone(),
            scanned_records.clone(),
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start("rate-single").unwrap(),
            )),
        )
        .unwrap();
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        let t0 = Instant::now();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: record_header.key,
                    pages: pages(100..100 + PAGES as u32),
                    slot: StateSlotId(1),
                },
            )
            .unwrap();
        let events = poll_all_fetches(&mut store, 1, Instant::now() + Duration::from_secs(30));
        let wall = t0.elapsed();
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Fetched { result: Ok(b), .. }] if *b == expected_logical_bytes
        ));
        let stats = store.stats();
        let max_rate = expected_logical_bytes as f64 / single_delay.as_secs_f64();
        let min_rate = expected_logical_bytes as f64 / (wall.as_secs_f64() * 1.5);
        assert!(
            stats.inbound_rate <= max_rate * 1.15 && stats.inbound_rate >= min_rate,
            "single end-to-end inbound_rate={} outside [{min_rate}, {max_rate}] (wall={wall:?})",
            stats.inbound_rate
        );
        store.close().unwrap();
        stats
    };
    assert_eq!(single_stats.fetched, 1);
    assert_eq!(single_stats.progress, 1);
    assert_eq!(single_stats.bytes_in, expected_logical_bytes);

    // Coalesced simultaneous and staggered late-follower bursts:
    // late followers riding already-staged windows finish in ~1 ms after arrival
    // and must NOT inflate inbound_rate above the leader's end-to-end throughput.
    for staggered in [false, true] {
        let lock_dir = directory.join(format!("coalesced-lock-{staggered}"));
        fs::create_dir_all(&lock_dir).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
        let (inner, _) = SimulatedGpu::shared_mapped(&geometry).unwrap();
        let gates = GatedCopier::wrap(inner, layout.clone(), true);
        let mut store = DiskStore::new(
            record::DirectoryLock::acquire(&lock_dir).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry.clone(),
            scanned_records.clone(),
            Box::new(Staged::new(
                Some(pool),
                gates.copier,
                DiskThread::start("rate-coalesced").unwrap(),
            )),
        )
        .unwrap();

        let deadline = Instant::now() + Duration::from_secs(30);
        let hold_duration = Duration::from_millis(80);
        let leader_started = Instant::now();
        let initial = if staggered { 1 } else { CONCURRENT };
        for i in 0..initial {
            let hit = store.lookup(&full, 0, u64::MAX).unwrap();
            let base = (i as u32 + 1) * 1000;
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: record_header.key,
                        pages: pages(base..base + PAGES as u32),
                        slot: StateSlotId(i as u32 + 1),
                    },
                )
                .unwrap();
        }

        let mut events = Vec::new();
        while gates.held_in.lock().unwrap().len() < initial * 2 {
            assert!(Instant::now() < deadline);
            store.poll(&mut events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        // Hold the leader's windows in staging for 80 ms before releasing (and
        // before staggered followers arrive to attach to the already-Read windows).
        let remaining = hold_duration.saturating_sub(leader_started.elapsed());
        if !remaining.is_zero() {
            std::thread::sleep(remaining);
        }
        if staggered {
            for i in 1..CONCURRENT {
                let hit = store.lookup(&full, 0, u64::MAX).unwrap();
                let base = (i as u32 + 1) * 1000;
                store
                    .fetch(
                        hit,
                        InboundTicket {
                            key: record_header.key,
                            pages: pages(base..base + PAGES as u32),
                            slot: StateSlotId(i as u32 + 1),
                        },
                    )
                    .unwrap();
            }
        }
        *gates.hold_in.lock().unwrap() = false;

        let done = poll_all_fetches(&mut store, CONCURRENT, deadline);
        assert_eq!(done.len(), CONCURRENT);

        let staged = store.transport_mut().staged().unwrap();
        assert!(settled(staged));
        assert_eq!(staged.disk_window_reads(), 2);
        assert_eq!(staged.coalesced_windows(), 2 * (CONCURRENT as u64 - 1));

        let stats = store.stats();
        assert_eq!(stats.fetched, CONCURRENT as u64);
        assert_eq!(stats.progress, CONCURRENT as u64);
        assert_eq!(stats.bytes_in, CONCURRENT as u64 * expected_logical_bytes);
        // If followers had observed their ~1 ms completion time, inbound_rate
        // would jump >10x above `expected_logical_bytes / hold_duration`.
        let ceiling_bps = (expected_logical_bytes as f64 / hold_duration.as_secs_f64()) * 1.25;
        assert!(
            stats.inbound_rate <= ceiling_bps,
            "staggered={staggered}: coalesced followers inflated inbound_rate={} above leader ceiling {ceiling_bps}",
            stats.inbound_rate
        );
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert!(
            hit.estimated_seconds >= hold_duration.as_secs_f64() * 0.8,
            "staggered={staggered}: estimated_seconds={} dropped below leader wall time",
            hit.estimated_seconds
        );

        store.close().unwrap();
    }

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn overlapping_shared_stream_tracks_slowdown_and_recovers_without_drift() {
    let Some(directory) = test_directory("disk-store", "rate-overlapping-stream") else {
        return;
    };
    const PARENT_PAGES: usize = 2 * WINDOW_PAGES;
    const CHILD_PAGES: usize = 2;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture = write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, 4);
    let mut records = vec![scanned(&directory, fixture.parent_header.clone(), 0, true)];
    for (i, (_, child_header, _, _)) in fixture.children.iter().enumerate() {
        records.push(scanned(&directory, child_header.clone(), i as u64 + 1, true));
    }

    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, intake * 2, intake * 2).unwrap();
    let (inner, _) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let gates = GatedCopier::wrap(inner, layout.clone(), true);
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            gates.copier,
            DiskThread::start("rate-overlapping-stream").unwrap(),
        )),
    )
    .unwrap();

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let logical_bytes = layout.record_bytes(total_pages as u64);
    let deadline = Instant::now() + Duration::from_secs(30);
    let submit_branch = |store: &mut DiskStore, branch: usize, slot_id: u32| -> PrefixKey {
        let (child_history, child_header, _, _) = &fixture.children[branch];
        let hit = store.lookup(child_history, 0, u64::MAX).unwrap();
        let base = slot_id * 1000;
        store
            .fetch(
                hit,
                InboundTicket {
                    key: child_header.key,
                    pages: pages(base..base + total_pages),
                    slot: StateSlotId(slot_id),
                },
            )
            .unwrap();
        child_header.key
    };
    let poll_for_key = |store: &mut DiskStore, expected_key: PrefixKey| {
        let mut events = Vec::new();
        loop {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for fetch {expected_key:?}"
            );
            store.poll(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    StoreEvent::Fetched {
                        key,
                        result: Ok(bytes),
                    } if key == expected_key => {
                        assert_eq!(bytes, logical_bytes);
                        return;
                    }
                    other => panic!("unexpected event waiting for {expected_key:?}: {other:?}"),
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let wait_held_for_job = |store: &mut DiskStore, job: JobId, count: usize| {
        let mut events = Vec::new();
        while gates
            .held_in
            .lock()
            .unwrap()
            .iter()
            .filter(|reply| reply.id == job)
            .count()
            < count
        {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {count} held uploads on {job:?}"
            );
            store.poll(&mut events).unwrap();
            assert!(events.is_empty());
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let wait_until = |started: Instant, hold: Duration| {
        let remaining = hold.saturating_sub(started.elapsed());
        if !remaining.is_zero() {
            std::thread::sleep(remaining);
        }
    };

    // 1. Establish a slow (~26 MB/s) baseline with Req 1 (!rode_preexisting),
    //    overlapping Req 2 (rode_preexisting = true) before Req 1 completes.
    let slow_hold = Duration::from_millis(80);
    let req1_started = Instant::now();
    let key1 = submit_branch(&mut store, 0, 1);
    assert!(!store.inbound[&JobId(1)].rode_preexisting);
    wait_held_for_job(&mut store, JobId(1), 2);
    wait_until(req1_started, slow_hold);

    let req2_started = Instant::now();
    let key2 = submit_branch(&mut store, 1, 2);
    assert!(store.inbound[&JobId(2)].rode_preexisting);
    gates.released_jobs.lock().unwrap().insert(JobId(1));
    poll_for_key(&mut store, key1);

    let slow_ceiling = (logical_bytes as f64 / slow_hold.as_secs_f64()) * 1.25;
    assert!(
        store.stats().inbound_rate <= slow_ceiling,
        "baseline inbound_rate={} exceeded slow ceiling {slow_ceiling}",
        store.stats().inbound_rate
    );

    // 2. Daisy-chain Req 3 while Req 2 is still in flight, then age inbound_rate
    //    until Rate::get() decays to the 3.0 GB/s seed. Completing slow follower
    //    Req 2 (rode_preexisting = true) must observe downward and pull
    //    inbound_rate back to actual slow throughput instead of drifting at seed.
    wait_held_for_job(&mut store, JobId(2), 2);
    let req3_started = Instant::now();
    let key3 = submit_branch(&mut store, 2, 3);
    assert!(store.inbound[&JobId(3)].rode_preexisting);
    store.inbound_rate.age(Duration::from_secs(300));
    assert_eq!(store.stats().inbound_rate, INITIAL_STAGED_DISK_RATE);

    wait_until(req2_started, slow_hold);
    gates.released_jobs.lock().unwrap().insert(JobId(2));
    poll_for_key(&mut store, key2);
    assert!(
        store.stats().inbound_rate <= slow_ceiling,
        "slow overlapping follower failed to stop drift to seed: inbound_rate={}",
        store.stats().inbound_rate
    );

    // 3. Mid-stream slowdown during the unbroken overlapping stream: Req 3 and
    //    Req 4 (both rode_preexisting = true) slow down to >= slower_hold, pushing
    //    the 3-sample median down so worth_fetching rejects against a 100 ms prefill.
    //    Windows uses a wider hold so an unheld branch read stays strictly faster
    //    than the 2x recovered rate on network-attached block storage.
    let slower_hold = if cfg!(windows) {
        Duration::from_millis(800)
    } else {
        Duration::from_millis(200)
    };
    wait_until(req3_started, slower_hold);
    let req4_started = Instant::now();
    let key4 = submit_branch(&mut store, 3, 4);
    assert!(store.inbound[&JobId(4)].rode_preexisting);
    gates.released_jobs.lock().unwrap().insert(JobId(3));
    poll_for_key(&mut store, key3);

    wait_until(req4_started, slower_hold);
    let key5 = submit_branch(&mut store, 0, 5);
    assert!(store.inbound[&JobId(5)].rode_preexisting);
    gates.released_jobs.lock().unwrap().insert(JobId(4));
    poll_for_key(&mut store, key4);

    let slower_ceiling = (logical_bytes as f64 / slower_hold.as_secs_f64()) * 1.25;
    let slow_rate = store.stats().inbound_rate;
    assert!(
        slow_rate <= slower_ceiling,
        "mid-stream slowdown in overlapping stream did not lower inbound_rate={slow_rate} below {slower_ceiling}"
    );
    let priced = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
    assert!(
        priced.estimated_seconds >= 0.18,
        "estimated_seconds={} missed mid-stream slowdown",
        priced.estimated_seconds
    );
    let prefill_tps_for_100ms = (total_pages as u64 * PAGE_TOKENS) as f64 / 0.100;
    assert!(
        !worth_fetching(&priced, prefill_tps_for_100ms),
        "worth_fetching should reject {:.1} ms restore against 100 ms prefill",
        priced.estimated_seconds * 1e3
    );

    // 4. While Req 5 holds the shared ancestor windows staged, a fast coalesced
    //    follower (Req 6) must NOT inflate inbound_rate above slow_rate.
    wait_held_for_job(&mut store, JobId(5), 2);
    let key6 = submit_branch(&mut store, 1, 6);
    assert!(store.inbound[&JobId(6)].rode_preexisting);
    gates.released_jobs.lock().unwrap().insert(JobId(6));
    poll_for_key(&mut store, key6);
    assert!(
        store.stats().inbound_rate <= slow_rate * 1.05,
        "fast coalesced follower inflated inbound_rate={} above slow baseline {slow_rate}",
        store.stats().inbound_rate
    );

    // 5. Slow-to-fast upward recovery during overlapping traffic: after 10 s of
    //    age while Req 5 remains in flight, fast overlapping follower Req 7
    //    (rode_preexisting = true) skips inbound_rate.started() and skips upward
    //    observe(), preserving the 2x recovery rather than pinning Rate at 1x or
    //    jumping directly to the fast follower's rate.
    store.inbound_rate.age(Duration::from_secs(10));
    let key7 = submit_branch(&mut store, 2, 7);
    assert!(store.inbound[&JobId(7)].rode_preexisting);
    gates.released_jobs.lock().unwrap().insert(JobId(7));
    poll_for_key(&mut store, key7);
    let recovered = store.stats().inbound_rate;
    assert!(
        recovered >= slow_rate * 1.8 && recovered <= slow_rate * 2.5,
        "expected ~2x recovery around {}, got {recovered}",
        slow_rate * 2.0
    );

    gates.released_jobs.lock().unwrap().insert(JobId(5));
    poll_for_key(&mut store, key5);

    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert!(staged.coalesced_windows() > 0);
    assert_eq!(pool.free_slots(), pool.slot_count());
    assert!(store.index().nodes().all(|node| !node.pinned()));
    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn leader_private_failure_with_slow_follower_updates_inbound_rate_and_rejects() {
    let Some(directory) = test_directory("disk-store", "rate-leader-private-failure") else {
        return;
    };
    const PARENT_PAGES: usize = 2 * WINDOW_PAGES;
    const CHILD_PAGES: usize = 2;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let fixture = write_shared_ancestor_tree(&directory, &geometry, PARENT_PAGES, CHILD_PAGES, 2);
    // Corrupt only the leader's private child so the shared ancestor stays healthy
    // while the leader fails with a record_read error and the follower succeeds.
    let bad_child_path = directory.join(record::file_name(&fixture.children[0].1.key));
    corrupt(&bad_child_path, fixture.children[0].1.page_segment + 64);
    let records = vec![
        scanned(&directory, fixture.parent_header.clone(), 0, true),
        scanned(&directory, fixture.children[0].1.clone(), 1, true),
        scanned(&directory, fixture.children[1].1.clone(), 2, true),
    ];

    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, intake * 2, intake * 2).unwrap();
    let (inner, _) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    let slow_hold = Duration::from_millis(150);
    let gates = GatedCopier::wrap(inner, layout.clone(), true);
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            gates.copier,
            DiskThread::start("rate-leader-private-fail").unwrap(),
        )),
    )
    .unwrap();
    assert_eq!(store.stats().inbound_rate, INITIAL_STAGED_DISK_RATE);

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let logical_bytes = layout.record_bytes(total_pages as u64);
    let hit_leader = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
    let hit_follower = store.lookup(&fixture.children[1].0, 0, u64::MAX).unwrap();
    let started = Instant::now();
    store
        .fetch(
            hit_leader,
            InboundTicket {
                key: fixture.children[0].1.key,
                pages: pages(1000..1000 + total_pages),
                slot: StateSlotId(1),
            },
        )
        .unwrap();
    store
        .fetch(
            hit_follower,
            InboundTicket {
                key: fixture.children[1].1.key,
                pages: pages(2000..2000 + total_pages),
                slot: StateSlotId(2),
            },
        )
        .unwrap();
    assert!(!store.inbound[&JobId(1)].rode_preexisting);
    assert!(store.inbound[&JobId(2)].rode_preexisting);

    // Let leader read its corrupt private child and fail, while holding the
    // follower's uploads for 150 ms so the follower finishes slowly.
    gates.released_jobs.lock().unwrap().insert(JobId(1));
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut events = Vec::new();
    let mut saw_leader_err = false;
    while !saw_leader_err {
        assert!(Instant::now() < deadline, "timed out waiting for leader failure");
        store.poll(&mut events).unwrap();
        for event in events.drain(..) {
            match event {
                StoreEvent::Fetched {
                    key,
                    result: Err(error),
                } if key == fixture.children[0].1.key => {
                    assert!(error.is_record_read());
                    saw_leader_err = true;
                }
                other => panic!("unexpected event waiting for leader failure: {other:?}"),
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    let remaining = slow_hold.saturating_sub(started.elapsed());
    if !remaining.is_zero() {
        std::thread::sleep(remaining);
    }
    gates.released_jobs.lock().unwrap().insert(JobId(2));
    let follower_events = poll_all_fetches(&mut store, 1, deadline);
    assert!(matches!(
        follower_events.as_slice(),
        [StoreEvent::Fetched { key, result: Ok(bytes) }]
            if *key == fixture.children[1].1.key && *bytes == logical_bytes
    ));

    let stats = store.stats();
    assert_eq!(stats.fetch_failed, 1);
    assert_eq!(stats.fetched, 1);
    let ceiling_bps = (logical_bytes as f64 / slow_hold.as_secs_f64()) * 1.25;
    assert!(
        stats.inbound_rate <= ceiling_bps && stats.inbound_rate < INITIAL_STAGED_DISK_RATE,
        "slow follower after leader failure failed to lower inbound_rate={} below {ceiling_bps}",
        stats.inbound_rate
    );
    let priced = store.lookup(&fixture.children[1].0, 0, u64::MAX).unwrap();
    assert!(
        priced.estimated_seconds >= 0.14,
        "estimated_seconds={} missed slow follower after leader failure",
        priced.estimated_seconds
    );
    let prefill_tps_for_100ms = (total_pages as u64 * PAGE_TOKENS) as f64 / 0.100;
    assert!(
        !worth_fetching(&priced, prefill_tps_for_100ms),
        "worth_fetching must reject {:.1} ms restore after leader failure",
        priced.estimated_seconds * 1e3
    );

    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(pool.free_slots(), pool.slot_count());
    assert!(store.index().nodes().all(|node| !node.pinned()));
    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "codec")]
#[test]
fn packed_restore_inbound_rate_includes_decode_delay_and_worth_fetching_rejects() {
    use crate::shared::codec::Plan;
    use crate::testing::{CodecCopier, GpuMemory};
    let Some(directory) = test_directory("disk-store", "packed-inbound-rate-pricing") else {
        return;
    };
    // 128 pages x 256 KiB + 4 KiB row = 33.56 MB raw (compressible to < 1 MB),
    // with a 150 ms decode/upload delay -> ~200 MB/s effective end-to-end rate.
    const PAGES: usize = 2 * WINDOW_PAGES;
    const PLANE_BYTES: u64 = 128 * 1024;
    let geom = vec![rank(PAGE_TOKENS, &[("k", PLANE_BYTES), ("v", PLANE_BYTES)], 4096)];
    let layout = Layout::new(&geom).unwrap();
    let profile = [0xD1; 32];
    let page_plan = Arc::new(Plan::new(layout.page_record_bytes as usize, &[]).unwrap());
    let row_plan = Arc::new(Plan::new(layout.row_record_bytes as usize, &[]).unwrap());

    let write_gpu = GpuMemory::default();
    for p in 0..PAGES {
        let data: Vec<u8> = (0..layout.page_record_bytes as usize)
            .map(|j| ((j / 64 + p) % 5) as u8)
            .collect();
        write_gpu.pages.lock().unwrap().insert(p as u32, data);
    }
    write_gpu
        .rows
        .lock()
        .unwrap()
        .insert(0, vec![0x33; layout.row_record_bytes as usize]);

    let mut ids = Ids::new();
    let tokens = PAGES as u64 * PAGE_TOKENS;
    let hist = history(tokens);
    let cp = checkpoint(
        &mut ids,
        &hist,
        tokens,
        None,
        pages(0..PAGES as u32),
        PAGES,
        StateSlotId(0),
    );

    {
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 4, 0).unwrap();
        let copier = CodecCopier::new(
            layout.clone(),
            profile,
            page_plan.clone(),
            row_plan.clone(),
            write_gpu,
        )
        .with_receive(vec![profile])
        .shared();
        let mut writer = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geom.clone(),
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start("packed-rate-write").unwrap(),
            )),
        )
        .unwrap();
        assert_eq!(writer.store(&cp).unwrap(), StoreOutcome::Queued);
        assert!(matches!(
            &poll_until(&mut writer, Instant::now() + Duration::from_secs(30), |e| {
                matches!(e, StoreEvent::Stored { .. })
            })[..],
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        assert!(writer.record(&cp.key).unwrap().header.packed.is_some());
        writer.close().unwrap();
    }

    let guard = crate::testing::directory_lock(&directory).unwrap();
    let scanned_records = record::scan(
        &guard,
        &IDENTITY,
        &FINGERPRINT,
        PAGE_TOKENS,
        &record::rank_sizes(&geom),
    )
    .unwrap();
    assert_eq!(scanned_records.len(), 1);
    assert!(scanned_records[0].header.packed.is_some());

    let pool = SlabPool::new(layout.page_record_bytes, 1, 1).unwrap();
    let read_gpu = GpuMemory::default();
    let inner = CodecCopier::new(
        layout.clone(),
        profile,
        page_plan,
        row_plan,
        read_gpu,
    )
    .with_receive(vec![profile])
    .shared();
    let decode_delay = Duration::from_millis(150);
    let copier = DelayedCopier::wrap(inner, layout.clone(), decode_delay);
    let mut store = DiskStore::new(
        guard,
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        scanned_records,
        Box::new(Staged::new(
            Some(pool),
            copier,
            DiskThread::start("packed-rate-read").unwrap(),
        )),
    )
    .unwrap();

    let hit = store.lookup(&hist, 0, u64::MAX).unwrap();
    let logical_bytes = hit.bytes;
    assert_eq!(logical_bytes, layout.record_bytes(PAGES as u64));
    let started = Instant::now();
    store
        .fetch(
            hit,
            InboundTicket {
                key: cp.key,
                pages: pages(1000..1000 + PAGES as u32),
                slot: StateSlotId(1),
            },
        )
        .unwrap();
    let events = poll_all_fetches(&mut store, 1, Instant::now() + Duration::from_secs(30));
    let wall = started.elapsed();
    assert!(wall >= decode_delay, "wall {wall:?} < decode delay");
    assert!(matches!(
        events.as_slice(),
        [StoreEvent::Fetched { result: Ok(compressed), .. }] if *compressed > 0 && *compressed < logical_bytes
    ));

    let stats = store.stats();
    let effective_bps = logical_bytes as f64 / wall.as_secs_f64();
    assert!(
        stats.inbound_rate <= (logical_bytes as f64 / decode_delay.as_secs_f64()) * 1.15
            && stats.inbound_rate >= effective_bps * 0.7,
        "v4 packed inbound_rate={} diverged from end-to-end effective rate {effective_bps}",
        stats.inbound_rate
    );

    let priced = store.lookup(&hist, 0, u64::MAX).unwrap();
    assert!(
        priced.estimated_seconds >= 0.14 && priced.estimated_seconds <= wall.as_secs_f64() * 1.25,
        "priced estimated_seconds={} did not match wall time {wall:?}",
        priced.estimated_seconds
    );
    // Against a 100 ms prefill (worth_fetching threshold = 50 ms), a >=150 ms
    // restore must be rejected.
    let prefill_tps_for_100ms = tokens as f64 / 0.100;
    assert!(
        !worth_fetching(&priced, prefill_tps_for_100ms),
        "worth_fetching must reject a {:.1} ms restore against a 100 ms prefill",
        priced.estimated_seconds * 1e3
    );

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn sharded_inbound_rate_reflects_end_to_end_multi_rank_wall_time() {
    let Some(base_dir) = test_directory("disk-store", "sharded-inbound-rate") else {
        return;
    };
    let dir0 = base_dir.join("rank0");
    let dir1 = base_dir.join("rank1");
    fs::create_dir_all(&dir0).unwrap();
    fs::create_dir_all(&dir1).unwrap();

    const PAGES: usize = 2 * WINDOW_PAGES; // 128 pages = 2.1 MB per rank
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let hist = history(PAGES as u64 * PAGE_TOKENS);
    let mut header0 = header(&geom, &hist, PAGES as u64 * PAGE_TOKENS, None);
    let (pages0, row0) = write_record(&dir0, &mut header0, 7);
    let fp1 = [0x51; 16];
    let mut header1 = Header::new(
        &geom,
        IDENTITY,
        fp1,
        header0.key,
        header0.parent,
        header0.bucket,
        header0.tail_pages,
        UNIX_EPOCH + Duration::from_secs(1_700_000_000),
    )
    .unwrap();
    let (pages1, row1) = write_record(&dir1, &mut header1, 19);

    let intake = crate::offload::intake_slots(&layout, 1);
    let (sock0, sock1) = connected_pair();
    let peer_delay = Duration::from_millis(80);
    let (peer_inner, peer_gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let peer_copier = DelayedCopier::wrap(peer_inner, layout.clone(), peer_delay);
    let peer_pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let peer_lock = record::DirectoryLock::acquire(&dir1).unwrap();
    let peer_geom = geom.clone();
    let peer_dir = dir1.clone();
    let peer_thread = std::thread::spawn(move || {
        let peer = Peer {
            staged: Staged::new(
                Some(peer_pool),
                peer_copier,
                DiskThread::start("sharded-rate-peer").unwrap(),
            ),
            directory: peer_dir,
            fingerprint: fp1,
            geometry: peer_geom,
            link: Link::new(sock1).unwrap(),
            _lock: peer_lock,
        };
        serve(peer)
    });

    let pool0 = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (copier0, gpu0) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let local = Staged::new(
        Some(pool0.clone()),
        copier0,
        DiskThread::start("sharded-rate-rank0").unwrap(),
    );
    let sharded = Sharded::new(local, vec![Link::new(sock0).unwrap()]).unwrap();
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&dir0).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        vec![scanned(&dir0, header0.clone(), 0, true)],
        Box::new(sharded),
    )
    .unwrap();

    let hit = store.lookup(&hist, 0, u64::MAX).unwrap();
    let logical_bytes = hit.bytes;
    let ticket = InboundTicket {
        key: header0.key,
        pages: pages(100..100 + PAGES as u32),
        slot: StateSlotId(1),
    };
    let started = Instant::now();
    store.fetch(hit, ticket.clone()).unwrap();
    let events = poll_all_fetches(&mut store, 1, Instant::now() + Duration::from_secs(30));
    let wall = started.elapsed();
    assert!(matches!(
        events.as_slice(),
        [StoreEvent::Fetched { result: Ok(b), .. }] if *b == logical_bytes
    ));
    assert!(wall >= peer_delay, "wall {wall:?} < peer delay {peer_delay:?}");

    let stats = store.stats();
    let max_bps = (logical_bytes as f64 / peer_delay.as_secs_f64()) * 1.15;
    let min_bps = (logical_bytes as f64 / wall.as_secs_f64()) * 0.7;
    assert!(
        stats.inbound_rate <= max_bps && stats.inbound_rate >= min_bps,
        "Sharded inbound_rate={} missed multi-rank wall time (expected [{min_bps}, {max_bps}], wall={wall:?})",
        stats.inbound_rate
    );
    let priced = store.lookup(&hist, 0, u64::MAX).unwrap();
    assert!(
        priced.estimated_seconds >= 0.075,
        "Sharded estimated_seconds={} ignored slow peer",
        priced.estimated_seconds
    );
    let prefill_tps_for_100ms = (PAGES as u64 * PAGE_TOKENS) as f64 / 0.100;
    assert!(!worth_fetching(&priced, prefill_tps_for_100ms));

    {
        let p0 = gpu0.pages.lock().unwrap();
        let r0 = gpu0.rows.lock().unwrap();
        let p1 = peer_gpu.pages.lock().unwrap();
        let r1 = peer_gpu.rows.lock().unwrap();
        for (i, expected) in pages0.iter().enumerate() {
            assert_eq!(&p0[&ticket.pages[i].0], expected);
        }
        assert_eq!(&r0[&ticket.slot.0], &row0);
        for (i, expected) in pages1.iter().enumerate() {
            assert_eq!(&p1[&ticket.pages[i].0], expected);
        }
        assert_eq!(&r1[&ticket.slot.0], &row1);
    }

    store.close().unwrap();
    peer_thread.join().unwrap().unwrap();
    assert_eq!(pool0.free_slots(), pool0.slot_count());
    drop(store);
    fs::remove_dir_all(base_dir).unwrap();
}

#[test]
fn sharded_concurrent_fetches_coalesce_across_rank_zero_and_peer() {
    /// Records `Direction::In` host slab addresses seen concurrently so the test
    /// can prove Peer rank 1 shared live staging slots across concurrent fetches
    /// while driving the unmodified production `shard::serve` loop.
    struct CoalesceProbeCopier {
        inner: SharedCopier,
        layout: Layout,
        delay: Duration,
        in_flight_addrs: HashMap<(JobId, u32), usize>,
        pending: VecDeque<(Instant, copier::Reply)>,
        active_first_addrs: HashMap<usize, usize>,
        concurrent_shared_uploads: Arc<Mutex<usize>>,
    }

    impl PageCopier for CoalesceProbeCopier {
        fn layout(&self) -> &Layout {
            &self.layout
        }

        fn submit(&mut self, job: copier::Job) -> Result<()> {
            let key = (job.id, job.window);
            let first_addr = (job.direction == Direction::In && job.pages.len() == WINDOW_PAGES)
                .then(|| job.pages[0].1);
            let inner_res = lock(&self.inner).submit(job);
            if inner_res.is_ok()
                && let Some(addr) = first_addr
            {
                self.in_flight_addrs.insert(key, addr);
                let count = self.active_first_addrs.entry(addr).or_insert(0);
                if *count > 0 {
                    *self.concurrent_shared_uploads.lock().unwrap() += 1;
                }
                *count += 1;
            }
            inner_res
        }

        fn poll(&mut self, replies: &mut Vec<copier::Reply>) {
            let mut incoming = Vec::new();
            lock(&self.inner).poll(&mut incoming);
            let now = Instant::now();
            for reply in incoming {
                if reply.direction == Direction::In {
                    self.pending.push_back((now + self.delay, reply));
                } else {
                    replies.push(reply);
                }
            }
            while self
                .pending
                .front()
                .is_some_and(|(ready_at, _)| now >= *ready_at)
            {
                let (_, reply) = self.pending.pop_front().unwrap();
                if let Some(addr) = self.in_flight_addrs.remove(&(reply.id, reply.window))
                    && let Some(count) = self.active_first_addrs.get_mut(&addr)
                {
                    *count = count.saturating_sub(1);
                }
                replies.push(reply);
            }
        }

        fn in_flight(&self) -> usize {
            lock(&self.inner).in_flight() + self.pending.len()
        }

        fn close(&mut self) -> Result<()> {
            self.pending.clear();
            self.in_flight_addrs.clear();
            self.active_first_addrs.clear();
            lock(&self.inner).close()
        }
    }

    let Some(base_dir) = test_directory("disk-store", "sharded-coalesce") else {
        return;
    };
    let dir0 = base_dir.join("rank0");
    let dir1 = base_dir.join("rank1");
    fs::create_dir_all(&dir0).unwrap();
    fs::create_dir_all(&dir1).unwrap();

    const PARENT_PAGES: usize = 3 * WINDOW_PAGES;
    const CHILD_PAGES: usize = 2;
    const BRANCHES: usize = 4;
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let fixture0 = write_shared_ancestor_tree(&dir0, &geom, PARENT_PAGES, CHILD_PAGES, BRANCHES);

    let fp1 = [0x77; 16];
    let mut parent1 = Header::new(
        &geom,
        IDENTITY,
        fp1,
        fixture0.parent_header.key,
        fixture0.parent_header.parent,
        fixture0.parent_header.bucket,
        fixture0.parent_header.tail_pages,
        UNIX_EPOCH + Duration::from_secs(1_700_000_000),
    )
    .unwrap();
    let (parent_pages1, _) = write_record(&dir1, &mut parent1, 91);
    let mut children1 = Vec::with_capacity(BRANCHES);
    for (branch, (_, child0, _, _)) in fixture0.children.iter().enumerate() {
        let mut child1 = Header::new(
            &geom,
            IDENTITY,
            fp1,
            child0.key,
            child0.parent,
            child0.bucket,
            child0.tail_pages,
            UNIX_EPOCH + Duration::from_secs(1_700_000_000),
        )
        .unwrap();
        let (cp1, cr1) = write_record(&dir1, &mut child1, 110 + branch as u8);
        children1.push((cp1, cr1));
    }

    let intake = crate::offload::intake_slots(&layout, 1);
    let (sock0, sock1) = connected_pair();
    let (peer_inner, peer_gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let peer_shared_uploads = Arc::new(Mutex::new(0usize));
    let peer_copier: SharedCopier = Arc::new(Mutex::new(CoalesceProbeCopier {
        inner: peer_inner,
        layout: layout.clone(),
        delay: Duration::from_millis(25),
        in_flight_addrs: HashMap::new(),
        pending: VecDeque::new(),
        active_first_addrs: HashMap::new(),
        concurrent_shared_uploads: Arc::clone(&peer_shared_uploads),
    }));
    let peer_pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let peer_pool_check = peer_pool.clone();
    let peer_lock = record::DirectoryLock::acquire(&dir1).unwrap();
    let peer_geom = geom.clone();
    let peer_dir = dir1.clone();
    let peer_thread = std::thread::spawn(move || {
        let peer = Peer {
            staged: Staged::new(
                Some(peer_pool),
                peer_copier,
                DiskThread::start("sharded-coalesce-peer").unwrap(),
            ),
            directory: peer_dir,
            fingerprint: fp1,
            geometry: peer_geom,
            link: Link::new(sock1).unwrap(),
            _lock: peer_lock,
        };
        serve(peer)
    });

    let mut records0 = vec![scanned(&dir0, fixture0.parent_header.clone(), 0, true)];
    for (i, (_, child_header, _, _)) in fixture0.children.iter().enumerate() {
        records0.push(scanned(&dir0, child_header.clone(), i as u64 + 1, true));
    }
    let pool0 = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (inner0, gpu0) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let copier0 = DelayedCopier::wrap(inner0, layout.clone(), Duration::from_millis(25));
    let local = Staged::new(
        Some(pool0.clone()),
        copier0,
        DiskThread::start("sharded-coalesce-rank0").unwrap(),
    );
    let sharded = Sharded::new(local, vec![Link::new(sock0).unwrap()]).unwrap();
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&dir0).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        records0,
        Box::new(sharded),
    )
    .unwrap();

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let expected_bytes = total_pages as u64 * PAGE_RECORD + ROW_RECORD;
    let mut tickets = Vec::with_capacity(BRANCHES);
    for (branch, (child_history, child_header, _, _)) in fixture0.children.iter().enumerate() {
        let hit = store.lookup(child_history, 0, u64::MAX).unwrap();
        let base = (branch as u32 + 1) * 1000;
        let ticket = InboundTicket {
            key: child_header.key,
            pages: pages(base..base + total_pages),
            slot: StateSlotId(branch as u32 + 1),
        };
        store.fetch(hit, ticket.clone()).unwrap();
        tickets.push(ticket);
    }

    let events = poll_all_fetches(&mut store, BRANCHES, Instant::now() + Duration::from_secs(30));
    for event in &events {
        assert!(
            matches!(event, StoreEvent::Fetched { result: Ok(b), .. } if *b == expected_bytes),
            "unexpected sharded fetch event: {event:?}"
        );
    }

    let staged0 = store.transport_mut().staged().unwrap();
    assert!(settled(staged0));
    assert_eq!(staged0.disk_opens(), 1 + BRANCHES as u64);
    assert_eq!(staged0.disk_window_reads(), 3 + BRANCHES as u64);
    assert_eq!(staged0.coalesced_windows(), 3 * (BRANCHES as u64 - 1));
    assert!(
        *peer_shared_uploads.lock().unwrap() > 0,
        "peer rank 1 did not reuse live staging slots across concurrent fetches"
    );

    let stats = store.stats();
    assert_eq!(stats.fetched, BRANCHES as u64);
    assert_eq!(stats.bytes_in, BRANCHES as u64 * expected_bytes);
    assert_eq!(pool0.free_slots(), pool0.slot_count());

    {
        let p0 = gpu0.pages.lock().unwrap();
        let r0 = gpu0.rows.lock().unwrap();
        let p1 = peer_gpu.pages.lock().unwrap();
        let r1 = peer_gpu.rows.lock().unwrap();
        for (branch, (_, _, cp0, cr0)) in fixture0.children.iter().enumerate() {
            let ticket = &tickets[branch];
            for (i, expected) in fixture0.parent_pages.iter().enumerate() {
                assert_eq!(&p0[&ticket.pages[i].0], expected);
            }
            for (i, expected) in cp0.iter().enumerate() {
                assert_eq!(&p0[&ticket.pages[PARENT_PAGES + i].0], expected);
            }
            assert_eq!(&r0[&ticket.slot.0], cr0);

            let (cp1, cr1) = &children1[branch];
            for (i, expected) in parent_pages1.iter().enumerate() {
                assert_eq!(&p1[&ticket.pages[i].0], expected);
            }
            for (i, expected) in cp1.iter().enumerate() {
                assert_eq!(&p1[&ticket.pages[PARENT_PAGES + i].0], expected);
            }
            assert_eq!(&r1[&ticket.slot.0], cr1);
        }
    }

    store.close().unwrap();
    peer_thread.join().unwrap().unwrap();
    assert_eq!(peer_pool_check.free_slots(), peer_pool_check.slot_count());
    drop(store);
    fs::remove_dir_all(base_dir).unwrap();
}

#[test]
fn tight_pool_waits_for_shared_ancestor_instead_of_starting_private_tail() {
    // Test both `row_slots = 1` (130-slot pool: 2 * (64 + 1), 2 free slots with
    // W0 + W1 active, 2-slot private tails) and `row_slots = 8` (144-slot pool:
    // 2 * (64 + 8), 16 free slots with W0 + W1 active, 12-slot private tails).
    for (row_bytes, child_pages) in [(ROW_RECORD, 1usize), (8 * PAGE_RECORD, 4usize)] {
        let Some(directory) = test_directory(
            "disk-store",
            &format!("coalesce-tight-pool-r{row_bytes}"),
        ) else {
            return;
        };
        const PARENT_PAGES: usize = 3 * WINDOW_PAGES; // W0, W1, W2 (64 pages each)
        let geom = vec![rank(PAGE_TOKENS, &[("k", 8192), ("v", 8192)], row_bytes)];
        let layout = Layout::new(&geom).unwrap();
        let fixture =
            write_shared_ancestor_tree(&directory, &geom, PARENT_PAGES, child_pages, 2);
        let records = vec![
            scanned(&directory, fixture.parent_header.clone(), 0, true),
            scanned(&directory, fixture.children[0].1.clone(), 1, true),
            scanned(&directory, fixture.children[1].1.clone(), 2, true),
        ];

        let intake = crate::offload::intake_slots(&layout, 1);
        assert_eq!(intake, 2 * (WINDOW_PAGES + layout.row_slots()));
        let free_with_two_ancestors = intake - 2 * WINDOW_PAGES;
        let child_slots = layout.record_slots(child_pages, true);
        assert!(
            child_slots <= free_with_two_ancestors,
            "private child ({child_slots}) must fit in leftover slots ({free_with_two_ancestors}) to exercise shared-window holdback"
        );

        let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
        let (inner, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
        let gates = GatedCopier::wrap(inner, layout.clone(), true);
        let mut store = DiskStore::new(
            record::DirectoryLock::acquire(&directory).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geom,
            records,
            Box::new(Staged::new(
                Some(pool.clone()),
                gates.copier,
                DiskThread::start("coalesce-tight-pool").unwrap(),
            )),
        )
        .unwrap();

        let total_pages = (PARENT_PAGES + child_pages) as u32;
        let hit_a = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
        let hit_b = store.lookup(&fixture.children[1].0, 0, u64::MAX).unwrap();
        let ticket_a = InboundTicket {
            key: hit_a.key,
            pages: pages(1000..1000 + total_pages),
            slot: StateSlotId(1),
        };
        let ticket_b = InboundTicket {
            key: hit_b.key,
            pages: pages(2000..2000 + total_pages),
            slot: StateSlotId(2),
        };
        store.fetch(hit_a, ticket_a.clone()).unwrap();
        store.fetch(hit_b, ticket_b.clone()).unwrap();

        // Wait until both jobs have submitted uploads for W0 and W1 (4 replies held).
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut events = Vec::new();
        while gates.held_in.lock().unwrap().len() < 4 {
            assert!(Instant::now() < deadline);
            store.poll(&mut events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(pool.free_slots(), free_with_two_ancestors);

        // Inject upload skew on W0: release Job 1's W0 upload while Job 2 still
        // pins W0. Job 1 regains 1 window credit with `free_with_two_ancestors`
        // slots free (enough for its private tail C1), yet MUST wait for shared
        // ancestor W2 instead of starting private C1.
        {
            let mut held = gates.held_in.lock().unwrap();
            let pos = held
                .iter()
                .position(|r| r.id == JobId(1) && r.window == 0)
                .expect("job 1 W0 upload");
            let w0_job1 = held.remove(pos).unwrap();
            drop(held);
            store
                .transport_mut()
                .staged_mut()
                .unwrap()
                .apply_device_transfer(w0_job1);
        }
        store.poll(&mut events).unwrap();
        assert!(events.is_empty());
        {
            let staged = store.transport_mut().staged().unwrap();
            assert_eq!(
                staged.disk_opens(),
                1,
                "row_bytes={row_bytes}: Job 1 must not open its private child while waiting for shared W2"
            );
            assert_eq!(staged.disk_window_reads(), 2);
            assert_eq!(pool.free_slots(), free_with_two_ancestors);
        }

        // Release Job 2's W0 upload so W0 sweeps and both jobs coalesce on W2.
        {
            let mut held = gates.held_in.lock().unwrap();
            let pos = held
                .iter()
                .position(|r| r.id == JobId(2) && r.window == 0)
                .expect("job 2 W0 upload");
            let w0_job2 = held.remove(pos).unwrap();
            drop(held);
            store
                .transport_mut()
                .staged_mut()
                .unwrap()
                .apply_device_transfer(w0_job2);
        }
        *gates.hold_in.lock().unwrap() = false;
        let done = poll_all_fetches(&mut store, 2, deadline);
        assert!(
            done.iter()
                .all(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
        );

        let staged = store.transport_mut().staged().unwrap();
        assert!(settled(staged));
        assert_eq!(staged.disk_opens(), 3);
        assert_eq!(staged.disk_window_reads(), 5);
        assert_eq!(staged.coalesced_windows(), 3);
        assert_eq!(pool.free_slots(), pool.slot_count());

        let gpu_pages = gpu.pages.lock().unwrap();
        let gpu_rows = gpu.rows.lock().unwrap();
        for (ticket, (_, _, expected_child_pages, expected_child_row)) in [
            (&ticket_a, &fixture.children[0]),
            (&ticket_b, &fixture.children[1]),
        ] {
            for (index, expected) in fixture.parent_pages.iter().enumerate() {
                assert_eq!(&gpu_pages[&ticket.pages[index].0], expected);
            }
            for (index, expected) in expected_child_pages.iter().enumerate() {
                assert_eq!(
                    &gpu_pages[&ticket.pages[PARENT_PAGES + index].0],
                    expected
                );
            }
            assert_eq!(&gpu_rows[&ticket.slot.0], expected_child_row);
        }

        drop(gpu_pages);
        drop(gpu_rows);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn tight_pool_wait_never_deadlocks_without_releasable_staged_slots() {
    let Some(directory) = test_directory("disk-store", "coalesce-tight-deadlock-free") else {
        return;
    };
    const PARENT_PAGES: usize = WINDOW_PAGES; // 64 slots
    const CHILD_PAGES: usize = 1; // 2 slots (1 page + 1 row)
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let fixture = write_shared_ancestor_tree(&directory, &geom, PARENT_PAGES, CHILD_PAGES, 2);
    let records = vec![
        scanned(&directory, fixture.parent_header.clone(), 0, true),
        scanned(&directory, fixture.children[0].1.clone(), 1, true),
        scanned(&directory, fixture.children[1].1.clone(), 2, true),
    ];

    let intake = crate::offload::intake_slots(&layout, 1); // 130 slots
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    // Simulate an external pool consumer holding 120 slots so only 10 remain free,
    // while Staged itself holds 0 in-flight staging slots (`reachable_free == 10 < 64`).
    let external_hold = pool.allocate(intake - 10).unwrap();
    assert_eq!(pool.free_slots(), 10);

    let (copier, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            copier,
            DiskThread::start("coalesce-deadlock-free").unwrap(),
        )),
    )
    .unwrap();

    let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
    let hit_a = store.lookup(&fixture.children[0].0, 0, u64::MAX).unwrap();
    let hit_b = store.lookup(&fixture.children[1].0, 0, u64::MAX).unwrap();
    let ticket_a = InboundTicket {
        key: hit_a.key,
        pages: pages(1000..1000 + total_pages),
        slot: StateSlotId(1),
    };
    let ticket_b = InboundTicket {
        key: hit_b.key,
        pages: pages(2000..2000 + total_pages),
        slot: StateSlotId(2),
    };
    store.fetch(hit_a, ticket_a.clone()).unwrap();
    store.fetch(hit_b, ticket_b.clone()).unwrap();

    // Because `staged_slots + outbound_slots == 0`, the shared 64-slot ancestor cannot
    // fit even after all staged work drains; both fetches must make progress on
    // their 2-slot private children instead of deadlocking forever.
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut events = Vec::new();
    while store.transport_mut().staged().unwrap().disk_window_reads() < 2 {
        assert!(Instant::now() < deadline, "private tails stalled unexpectedly");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty());

    // Release the external slots; both fetches then coalesce on the 64-page ancestor.
    pool.release(external_hold);
    let done = poll_all_fetches(&mut store, 2, deadline);
    assert!(
        done.iter()
            .all(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
    );
    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(staged.disk_opens(), 3);
    assert_eq!(staged.disk_window_reads(), 3);
    assert_eq!(staged.coalesced_windows(), 1);
    assert_eq!(pool.free_slots(), pool.slot_count());

    let gpu_pages = gpu.pages.lock().unwrap();
    let gpu_rows = gpu.rows.lock().unwrap();
    for (ticket, (_, _, expected_child_pages, expected_child_row)) in [
        (&ticket_a, &fixture.children[0]),
        (&ticket_b, &fixture.children[1]),
    ] {
        for (index, expected) in fixture.parent_pages.iter().enumerate() {
            assert_eq!(&gpu_pages[&ticket.pages[index].0], expected);
        }
        for (index, expected) in expected_child_pages.iter().enumerate() {
            assert_eq!(
                &gpu_pages[&ticket.pages[PARENT_PAGES + index].0],
                expected
            );
        }
        assert_eq!(&gpu_rows[&ticket.slot.0], expected_child_row);
    }

    drop(gpu_pages);
    drop(gpu_rows);
    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();

    // Case 2: concurrent outbound device store competing for slots on a tight
    // 2 * (64 + row_slots) pool alongside two shared-ancestor fetches must
    // drain without deadlock and still coalesce the shared ancestor.
    let Some(out_dir) = test_directory("disk-store", "coalesce-tight-with-outbound") else {
        return;
    };
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let fixture = write_shared_ancestor_tree(&out_dir, &geom, 2 * WINDOW_PAGES, 1, 2);
    let records = vec![
        scanned(&out_dir, fixture.parent_header.clone(), 0, true),
        scanned(&out_dir, fixture.children[0].1.clone(), 1, true),
        scanned(&out_dir, fixture.children[1].1.clone(), 2, true),
    ];
    let intake = crate::offload::intake_slots(&layout, 1); // 130 slots
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (copier, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    for p in 0..WINDOW_PAGES as u32 {
        gpu.pages
            .lock()
            .unwrap()
            .insert(9000 + p, vec![0x7e; PAGE_RECORD as usize]);
    }
    gpu.rows
        .lock()
        .unwrap()
        .insert(90, vec![0x6c; ROW_RECORD as usize]);

    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&out_dir).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        records,
        Box::new(Staged::new(
            Some(pool.clone()),
            copier,
            DiskThread::start("coalesce-tight-outbound").unwrap(),
        )),
    )
    .unwrap();

    // Submit a 64-page + row outbound store (65 slots) alongside two fetches
    // sharing a 2-window (128-page) ancestor + 1-page private tails.
    let mut out_hist = history(WINDOW_PAGES as u64 * PAGE_TOKENS);
    out_hist.append(&[0xdead_beef, 0xcafe_babe], &[]).unwrap();
    let out_cp = crate::testing::checkpoint(
        &mut crate::testing::Ids::new(),
        &out_hist,
        out_hist.token_count(),
        None,
        pages(9000..9000 + WINDOW_PAGES as u32),
        WINDOW_PAGES,
        StateSlotId(90),
    );
    assert_eq!(store.store(&out_cp).unwrap(), crate::StoreOutcome::Queued);
    for (i, (child_hist, child_hdr, _, _)) in fixture.children.iter().enumerate() {
        let hit = store.lookup(child_hist, 0, u64::MAX).unwrap();
        let total = (2 * WINDOW_PAGES + 1) as u32;
        let base = (i as u32 + 1) * 1000;
        store
            .fetch(
                hit,
                InboundTicket {
                    key: child_hdr.key,
                    pages: pages(base..base + total),
                    slot: StateSlotId(i as u32 + 1),
                },
            )
            .unwrap();
    }

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut all_events = Vec::new();
    while all_events.len() < 3 {
        assert!(Instant::now() < deadline, "tight pool with outbound stalled: {all_events:?}");
        store.poll(&mut all_events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        all_events
            .iter()
            .filter(|e| matches!(e, StoreEvent::Stored { result: Ok(_), .. }))
            .count(),
        1
    );
    assert_eq!(
        all_events
            .iter()
            .filter(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
            .count(),
        2
    );
    let staged = store.transport_mut().staged().unwrap();
    assert!(settled(staged));
    assert_eq!(staged.coalesced_windows(), 2);
    assert_eq!(pool.free_slots(), pool.slot_count());

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(out_dir).unwrap();
}

#[cfg(feature = "codec")]
#[test]
fn concurrent_packed_fetches_coalesce_opens_and_read_packed_windows() {
    use crate::shared::{codec::Plan, packed::Checksum};
    use crate::testing::{CodecCopier, GpuMemory};
    let Some(directory) = test_directory("disk-store", "coalesce-packed-v4") else {
        return;
    };
    const PARENT_PAGES: usize = 2 * WINDOW_PAGES + 5;
    const CHILD_PAGES: usize = 3;
    const BRANCHES: usize = 4;
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let profile = [0xCC; 32];
    let page_plan = Arc::new(Plan::new(layout.page_record_bytes as usize, &[]).unwrap());
    let row_plan = Arc::new(Plan::new(layout.row_record_bytes as usize, &[]).unwrap());

    let write_gpu = GpuMemory::default();
    let parent_pages_expected: Vec<Vec<u8>> = (0..PARENT_PAGES)
        .map(|p| {
            (0..layout.page_record_bytes as usize)
                .map(|j| ((j / 32 + p) % 7) as u8)
                .collect()
        })
        .collect();
    for (i, bytes) in parent_pages_expected.iter().enumerate() {
        write_gpu
            .pages
            .lock()
            .unwrap()
            .insert(i as u32, bytes.clone());
    }
    write_gpu
        .rows
        .lock()
        .unwrap()
        .insert(0, vec![0x51; layout.row_record_bytes as usize]);

    let mut ids = Ids::new();
    let parent_tokens = PARENT_PAGES as u64 * PAGE_TOKENS;
    let base_history = history(parent_tokens);
    let parent_cp = checkpoint(
        &mut ids,
        &base_history,
        parent_tokens,
        None,
        pages(0..PARENT_PAGES as u32),
        PARENT_PAGES,
        StateSlotId(0),
    );

    let mut branches = Vec::with_capacity(BRANCHES);
    for branch in 0..BRANCHES {
        let mut branch_history = base_history.clone();
        let extra_tokens: Vec<u32> = (0..(CHILD_PAGES as u32 * PAGE_TOKENS as u32 + 5))
            .map(|i| i.wrapping_mul(23) ^ (branch as u32 + 1).wrapping_mul(0x85eb_ca6b))
            .collect();
        branch_history.append(&extra_tokens, &[]).unwrap();
        let consumed = branch_history.token_count();
        let base_id = 500 + (branch as u32) * 10;
        let child_pages_expected: Vec<Vec<u8>> = (0..CHILD_PAGES)
            .map(|p| {
                (0..layout.page_record_bytes as usize)
                    .map(|j| ((j / 16 + p + branch * 3) % 6) as u8)
                    .collect()
            })
            .collect();
        for (i, bytes) in child_pages_expected.iter().enumerate() {
            write_gpu
                .pages
                .lock()
                .unwrap()
                .insert(base_id + i as u32, bytes.clone());
        }
        let child_row_expected: Vec<u8> = (0..layout.row_record_bytes as usize)
            .map(|j| ((j / 16 + branch + 1) % 5) as u8)
            .collect();
        let slot_id = StateSlotId(10 + branch as u32);
        write_gpu
            .rows
            .lock()
            .unwrap()
            .insert(slot_id.0, child_row_expected.clone());
        let mut chain_ids = pages(0..PARENT_PAGES as u32);
        chain_ids.extend(pages(base_id..base_id + CHILD_PAGES as u32));
        let cp = checkpoint(
            &mut ids,
            &branch_history,
            consumed,
            Some(parent_tokens),
            chain_ids,
            CHILD_PAGES,
            slot_id,
        );
        branches.push((branch_history, cp, child_pages_expected, child_row_expected));
    }

    {
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 4, 0).unwrap();
        let copier = CodecCopier::new(
            layout.clone(),
            profile,
            page_plan.clone(),
            row_plan.clone(),
            write_gpu,
        )
        .with_receive(vec![profile])
        .shared();
        let mut writer = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry.clone(),
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start("coalesce-packed-write").unwrap(),
            )),
        )
        .unwrap();
        assert_eq!(writer.store(&parent_cp).unwrap(), StoreOutcome::Queued);
        assert!(matches!(
            &poll_until(&mut writer, Instant::now() + Duration::from_secs(30), |e| {
                matches!(e, StoreEvent::Stored { .. })
            })[..],
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        assert!(writer.record(&parent_cp.key).unwrap().header.packed.is_some());
        for (_, cp, _, _) in &branches {
            assert_eq!(writer.store(cp).unwrap(), StoreOutcome::Queued);
            assert!(matches!(
                &poll_until(&mut writer, Instant::now() + Duration::from_secs(30), |e| {
                    matches!(e, StoreEvent::Stored { .. })
                })[..],
                [StoreEvent::Stored { result: Ok(_), .. }]
            ));
            assert!(writer.record(&cp.key).unwrap().header.packed.is_some());
        }
        writer.close().unwrap();
    }

    {
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let scanned_records = record::scan(
            &guard,
            &IDENTITY,
            &FINGERPRINT,
            PAGE_TOKENS,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        assert_eq!(scanned_records.len(), 1 + BRANCHES);
        assert!(scanned_records.iter().all(|r| r.header.packed.is_some()));

        let pool = SlabPool::new(layout.page_record_bytes, 1, 1).unwrap();
        let read_gpu = GpuMemory::default();
        let inner = CodecCopier::new(
            layout.clone(),
            profile,
            page_plan.clone(),
            row_plan.clone(),
            read_gpu.clone(),
        )
        .with_receive(vec![profile])
        .shared();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry.clone(),
            scanned_records,
            Box::new(Staged::new(
                Some(pool.clone()),
                inner,
                DiskThread::start("coalesce-packed-read").unwrap(),
            )),
        )
        .unwrap();

        let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
        let mut tickets = Vec::with_capacity(BRANCHES);
        for (branch, (branch_history, cp, _, _)) in branches.iter().enumerate() {
            let hit = store.lookup(branch_history, 0, u64::MAX).unwrap();
            assert_eq!(hit.key, cp.key);
            assert_eq!(hit.pages, total_pages as usize);
            let base = (branch as u32 + 1) * 1000;
            let ticket = InboundTicket {
                key: cp.key,
                pages: pages(base..base + total_pages),
                slot: StateSlotId(branch as u32 + 1),
            };
            store.fetch(hit, ticket.clone()).unwrap();
            tickets.push(ticket);
        }

        let events =
            poll_all_fetches(&mut store, BRANCHES, Instant::now() + Duration::from_secs(30));
        for event in &events {
            assert!(
                matches!(event, StoreEvent::Fetched { result: Ok(bytes), .. } if *bytes > 0),
                "unexpected fetch event: {event:?}"
            );
        }

        let staged = store.transport_mut().staged().unwrap();
        assert!(settled(staged));
        assert_eq!(staged.disk_opens(), 1 + BRANCHES as u64);
        assert_eq!(staged.disk_window_reads(), 3 + BRANCHES as u64);
        assert_eq!(staged.coalesced_windows(), 3 * (BRANCHES as u64 - 1));
        assert_eq!(pool.free_slots(), pool.slot_count());
        assert!(store.index().nodes().all(|node| !node.pinned()));

        let gpu_pages = read_gpu.pages.lock().unwrap();
        let gpu_rows = read_gpu.rows.lock().unwrap();
        for (branch, (_, _, child_pages_expected, child_row_expected)) in
            branches.iter().enumerate()
        {
            let ticket = &tickets[branch];
            for (index, expected) in parent_pages_expected.iter().enumerate() {
                assert_eq!(&gpu_pages[&ticket.pages[index].0], expected);
            }
            for (index, expected) in child_pages_expected.iter().enumerate() {
                assert_eq!(
                    &gpu_pages[&ticket.pages[PARENT_PAGES + index].0],
                    expected
                );
            }
            assert_eq!(&gpu_rows[&ticket.slot.0], child_row_expected);
        }
        drop(gpu_pages);
        drop(gpu_rows);
        store.close().unwrap();
    }

    {
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let scanned_records = record::scan(
            &guard,
            &IDENTITY,
            &FINGERPRINT,
            PAGE_TOKENS,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 1, 1).unwrap();
        let read_gpu = GpuMemory::default();
        let inner = CodecCopier::new(
            layout.clone(),
            profile,
            page_plan,
            row_plan,
            read_gpu,
        )
        .with_receive(vec![profile])
        .shared();
        let gates = GatedCopier::wrap(inner, layout, false);
        *gates.reply_error.lock().unwrap() =
            Some((JobId(1), Error::carrying(Checksum::Stored)));
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            scanned_records,
            Box::new(Staged::new(
                Some(pool.clone()),
                gates.copier,
                DiskThread::start("coalesce-packed-corrupt").unwrap(),
            )),
        )
        .unwrap();

        let total_pages = (PARENT_PAGES + CHILD_PAGES) as u32;
        for (branch, (branch_history, cp, _, _)) in branches[..2].iter().enumerate() {
            let hit = store.lookup(branch_history, 0, u64::MAX).unwrap();
            let base = (branch as u32 + 1) * 1000;
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: cp.key,
                        pages: pages(base..base + total_pages),
                        slot: StateSlotId(branch as u32 + 1),
                    },
                )
                .unwrap();
        }

        let events = poll_all_fetches(&mut store, 2, Instant::now() + Duration::from_secs(30));
        for event in events {
            match event {
                StoreEvent::Fetched {
                    key,
                    result: Err(error),
                } => {
                    assert!(error.is_record_read());
                    assert!(!store.index().node(&key).unwrap().row);
                }
                other => panic!("expected record_read error, got {other:?}"),
            }
        }
        let staged = store.transport_mut().staged().unwrap();
        assert!(settled(staged));
        assert_eq!(pool.free_slots(), pool.slot_count());
        assert!(store.index().nodes().all(|node| !node.pinned()));
        store.close().unwrap();
    }

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn copier_queue_backpressure_counts_as_excluded_wait_during_concurrent_burst() {
    use std::sync::{Arc, Mutex};

    struct BackpressuredActiveCopier {
        inner: SharedCopier,
        layout: Layout,
        blocked: bool,
        in_flight: Vec<copier::Job>,
        active_elapsed: Duration,
    }

    impl PageCopier for BackpressuredActiveCopier {
        fn layout(&self) -> &Layout {
            &self.layout
        }
        fn submit(&mut self, job: copier::Job) -> crate::Result<()> {
            if self.in_flight.len() >= copier::QUEUE_DEPTH {
                return Err(crate::Error::from("copier queue full"));
            }
            self.in_flight.push(job);
            Ok(())
        }
        fn poll(&mut self, out: &mut Vec<copier::Reply>) {
            if self.blocked {
                return;
            }
            let mut inner = self.inner.lock().unwrap();
            for job in self.in_flight.drain(..) {
                inner.submit(job).unwrap();
            }
            let mut replies = Vec::new();
            inner.poll(&mut replies);
            for mut reply in replies {
                reply.active_elapsed = Some(self.active_elapsed);
                out.push(reply);
            }
        }
        fn in_flight(&self) -> usize {
            self.in_flight.len()
        }
        fn close(&mut self) -> crate::Result<()> {
            self.inner.lock().unwrap().close()
        }
    }

    let Some(directory) = test_directory("disk-store", "coalesce-copier-backpressure") else {
        return;
    };
    const OUTBOUND_RECORDS: usize = 7; // 7 * 2 = 14 outbound jobs occupy 14 of QUEUE_DEPTH (16)
    const OUTBOUND_PAGES: usize = WINDOW_PAGES + 1;
    // Two single-page segments per inbound record exercise two upload windows per record
    // while keeping direct-I/O read volume small enough for slow direct-I/O storage.
    const INBOUND_WINDOWS_PER_RECORD: usize = 2;
    const INBOUND_PAGES: usize = 2;
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let mut records = Vec::new();
    let mut scanned_records = Vec::new();
    for idx in 0..RECORDS_IN_FLIGHT {
        let mut h = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..(INBOUND_PAGES as u64 * PAGE_TOKENS) as u32)
            .map(|t| t + (idx as u32 + 1) * 1_000_000)
            .collect();
        h.append(&tokens, &[]).unwrap();
        let mut root = header(&geom, &h, PAGE_TOKENS, None);
        write_record(&directory, &mut root, (idx as u8) + 1);
        scanned_records.push(scanned(&directory, root, 0, true));
        let mut child = header(
            &geom,
            &h,
            INBOUND_PAGES as u64 * PAGE_TOKENS,
            Some(PAGE_TOKENS),
        );
        write_record(&directory, &mut child, (idx as u8) + 0x21);
        scanned_records.push(scanned(&directory, child.clone(), 1, true));
        records.push((h, child));
    }

    let intake = crate::offload::intake_slots(&layout, RECORDS_IN_FLIGHT + OUTBOUND_RECORDS)
        .max((RECORDS_IN_FLIGHT + OUTBOUND_RECORDS) * (2 * WINDOW_PAGES + layout.row_slots()));
    let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
    let (inner, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut ids = crate::testing::Ids::new();
    let mut outbound_checkpoints = Vec::new();
    for idx in 0..OUTBOUND_RECORDS {
        let mut h = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..(OUTBOUND_PAGES as u64 * PAGE_TOKENS) as u32)
            .map(|t| t + (idx as u32 + 100) * 1_000_000)
            .collect();
        h.append(&tokens, &[]).unwrap();
        let page_base = 50_000 + (idx as u32) * 1_000;
        let slot_id = 500 + idx as u32;
        for p in 0..OUTBOUND_PAGES as u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(page_base + p, vec![(idx as u8).wrapping_add(0x40); PAGE_RECORD as usize]);
        }
        gpu.rows
            .lock()
            .unwrap()
            .insert(slot_id, vec![(idx as u8).wrapping_add(0x80); ROW_RECORD as usize]);
        outbound_checkpoints.push(crate::testing::checkpoint(
            &mut ids,
            &h,
            h.token_count(),
            None,
            pages(page_base..page_base + OUTBOUND_PAGES as u32),
            OUTBOUND_PAGES,
            StateSlotId(slot_id),
        ));
    }

    let copier = Arc::new(Mutex::new(BackpressuredActiveCopier {
        inner,
        layout: layout.clone(),
        blocked: true,
        in_flight: Vec::new(),
        active_elapsed: Duration::from_micros(200),
    }));
    let mut store = DiskStore::new(
        record::DirectoryLock::acquire(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        scanned_records,
        Box::new(Staged::new(
            Some(pool),
            copier.clone(),
            DiskThread::start("burst-backpressure").unwrap(),
        )),
    )
    .unwrap();

    // First occupy 14 of copier::QUEUE_DEPTH (16) slots with concurrent outbound writes so
    // only 2 inbound upload jobs can submit while the remaining >=6 inbound records hit
    // `!resources.transfer_space()` with `upload_submitted == false` after disk reads finish.
    for cp in &outbound_checkpoints {
        assert_eq!(store.store(cp).unwrap(), crate::StoreOutcome::Queued);
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut events = Vec::new();
    let expected_outbound_jobs = OUTBOUND_RECORDS * 2;
    while copier
        .lock()
        .unwrap()
        .in_flight
        .iter()
        .filter(|job| job.direction == Direction::Out)
        .count()
        < expected_outbound_jobs
    {
        assert!(Instant::now() < deadline, "outbound copier jobs never filled queue");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }

    // Wait until every outbound `Create` and any initial parent-row thinning finishes so
    // the inbound disk-read phase starts against an idle disk thread.
    while !store.transport_mut().staged().unwrap().resources.disk.is_idle() {
        assert!(Instant::now() < deadline, "disk thread never settled before inbound burst");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }

    let fetch_started = Instant::now();
    for (idx, (h, hdr)) in records.iter().enumerate() {
        let hit = store.lookup(h, 0, u64::MAX).unwrap();
        let base = (idx as u32 + 1) * 1000;
        store
            .fetch(
                hit,
                InboundTicket {
                    key: hdr.key,
                    pages: pages(base..base + INBOUND_PAGES as u32),
                    slot: StateSlotId(idx as u32 + 1),
                },
            )
            .unwrap();
    }

    // Pump until copier hits QUEUE_DEPTH (14 outbound + 2 inbound) and remaining >=6 inbound
    // records sit in SharedWindowPhase::Read waiting on `!resources.transfer_space()`.
    while copier.lock().unwrap().in_flight.len() < copier::QUEUE_DEPTH {
        assert!(Instant::now() < deadline, "copier queue never saturated");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    {
        let guard = copier.lock().unwrap();
        let out_jobs = guard
            .in_flight
            .iter()
            .filter(|job| job.direction == Direction::Out)
            .count();
        let in_jobs: Vec<JobId> = guard
            .in_flight
            .iter()
            .filter(|job| job.direction == Direction::In)
            .map(|job| job.id)
            .collect();
        let distinct_in_records: HashSet<JobId> = in_jobs.iter().copied().collect();
        assert_eq!(out_jobs, expected_outbound_jobs);
        assert_eq!(in_jobs.len(), copier::QUEUE_DEPTH - expected_outbound_jobs);
        assert!(
            distinct_in_records.len() <= 2,
            "at least 6 of {RECORDS_IN_FLIGHT} inbound records must remain completely unsubmitted during backpressure, got {} submitted records",
            distinct_in_records.len()
        );
    }
    // Wait until every inbound window finishes reading into `SharedWindowPhase::Read`
    // and its segment file settles before starting the backpressure hold so slow disks
    // cannot leave trailing records reading past the hold window or queue their `Close`
    // behind outbound writes after the copier unblocks.
    let expected_inbound_windows = RECORDS_IN_FLIGHT * INBOUND_WINDOWS_PER_RECORD;
    while {
        let staged = store.transport_mut().staged().unwrap();
        let ready_windows = staged
            .device
            .shared_windows
            .values()
            .filter(|win| win.phase == SharedWindowPhase::Read)
            .count();
        let segments_settled = staged
            .device
            .shared_segments
            .values()
            .all(SharedSegment::disk_settled);
        ready_windows < expected_inbound_windows || !segments_settled
    } {
        assert!(
            Instant::now() < deadline,
            "inbound windows never finished disk reads before backpressure hold"
        );
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    let read_elapsed = fetch_started.elapsed();
    assert!(
        store
            .transport_mut()
            .staged()
            .unwrap()
            .device
            .device_inbound
            .values()
            .all(|record| {
                record.active.len() == INBOUND_WINDOWS_PER_RECORD
                    && record.active.iter().all(|active| active.copier_wait_started)
            }),
        "every ready inbound window must start copier_wait while the copier queue is saturated"
    );

    // Hold for at least 180 ms and 5x the observed disk-read time so excluded copier-queue
    // backpressure dominates real disk latency on slow storage volumes.
    let hold = Duration::from_millis(180).max(read_elapsed * 5);
    let prefill_saved = hold.as_secs_f64() * 1.1;
    let hold_end = Instant::now() + hold;
    while Instant::now() < hold_end {
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    copier.lock().unwrap().blocked = false;

    let complete_deadline = Instant::now() + Duration::from_secs(30);
    let mut stored_ok = 0usize;
    let mut fetched_ok = 0usize;
    while stored_ok < OUTBOUND_RECORDS || fetched_ok < RECORDS_IN_FLIGHT {
        assert!(
            Instant::now() < complete_deadline,
            "timed out waiting for burst completion (stored_ok={stored_ok}/{OUTBOUND_RECORDS}, fetched_ok={fetched_ok}/{RECORDS_IN_FLIGHT})"
        );
        events.clear();
        store.poll(&mut events).unwrap();
        for event in &events {
            match event {
                StoreEvent::Stored { result: Ok(_), .. } => stored_ok += 1,
                StoreEvent::Fetched { result: Ok(_), .. } => fetched_ok += 1,
                other => panic!("unexpected burst event: {other:?}"),
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(stored_ok, OUTBOUND_RECORDS);
    assert_eq!(fetched_ok, RECORDS_IN_FLIGHT);

    let stats = store.stats();
    let sample_hit = store.lookup(&records[0].0, 0, u64::MAX).unwrap();
    let wall_seconds = sample_hit.bytes as f64 / stats.inbound_rate.max(1.0);
    let min_wall_seconds = hold.as_secs_f64() * 0.75;
    assert!(
        wall_seconds >= min_wall_seconds,
        "expected wall-clock inbound_rate to reflect >={:.0} ms backpressure, got {wall_seconds:.4}s (inbound_rate={})",
        min_wall_seconds * 1_000.0,
        stats.inbound_rate
    );
    assert!(
        !crate::worth_restore(wall_seconds, prefill_saved),
        "wall-clock inbound estimate must exceed worth_restore threshold during backpressure: wall={wall_seconds:.4}s, prefill_saved={prefill_saved:.4}s"
    );
    assert!(
        crate::worth_restore(sample_hit.estimated_seconds, prefill_saved),
        "backpressured concurrent burst must keep active restore estimate affordable: estimated={:.4}s (prefill_saved={prefill_saved:.4}s, active_rate={}, wall_rate={})",
        sample_hit.estimated_seconds,
        stats.active_inbound_rate,
        stats.inbound_rate
    );
    assert!(
        stats.active_inbound_rate > stats.inbound_rate * 3.0,
        "active_inbound_rate ({}) should exclude copier-queue backpressure relative to wall inbound_rate ({})",
        stats.active_inbound_rate,
        stats.inbound_rate
    );

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}
