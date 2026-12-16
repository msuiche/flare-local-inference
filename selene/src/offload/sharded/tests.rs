/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    CacheGeometry, CheckpointId, History, HostStore, InboundTicket, PageId, PublishedCheckpoint,
    StateSlotId, StoreEvent, StoreOutcome,
    offload::{self, CopierFactory, PrefixCacheOffload, Preparation},
    testing::{GpuMemory, IdentityRegistrar, SimulatedGpu, TestHistory, geometry},
};
use std::sync::{Arc, Mutex, mpsc};

#[test]
fn service_shutdown_does_not_join_a_thread_that_has_not_finished() {
    let (release, blocked) = mpsc::channel();
    let (finished, outcome) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        blocked.recv().unwrap();
        let _ = finished.send(Ok(()));
        Ok(())
    });
    let service = Service {
        thread: Some(thread),
        finished: Some(outcome),
        pool: None,
        summary: String::new(),
    };
    let (closed, result) = mpsc::channel();
    let shutdown = std::thread::spawn(move || {
        closed
            .send(service.join_timeout(Duration::from_millis(10)))
            .unwrap();
    });
    let result = result.recv_timeout(Duration::from_secs(1));
    release.send(()).unwrap();
    shutdown.join().unwrap();
    assert!(result.unwrap().unwrap_err().to_string().contains("in time"));
}

#[derive(Default)]
struct Copiers(Mutex<std::collections::HashMap<usize, GpuMemory>>);
impl CopierFactory for Copiers {
    fn mapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        pool: &crate::slab::SlabPool,
    ) -> Result<crate::SharedCopier> {
        assert_eq!(
            pool.intake_slots(),
            offload::intake_slots(&crate::Layout::new(&geometry)?, 8)
        );
        assert_eq!(pool.slot_count(), pool.intake_slots());
        let (copier, memory) = SimulatedGpu::shared_mapped(&geometry)?;
        let rank = contexts[0].0;
        for page in 1..=2 {
            memory
                .pages
                .lock()
                .unwrap()
                .insert(page, vec![rank as u8 + page as u8; 4096]);
        }
        memory
            .rows
            .lock()
            .unwrap()
            .insert(1, vec![rank as u8 + 10; 3 * 4096]);
        self.0.lock().unwrap().insert(rank, memory);
        Ok(copier)
    }
    fn unmapped(
        &self,
        _: &[(usize, i32)],
        _: Vec<CacheGeometry>,
    ) -> Result<Box<dyn crate::PageCopier>> {
        panic!("this test has no manager pool")
    }
}

fn completed(store: &mut dyn HostStore) -> StoreEvent {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        if !events.is_empty() {
            assert_eq!(events.len(), 1);
            return events.remove(0);
        }
        assert!(Instant::now() < deadline, "record transfer stalled");
        std::thread::yield_now();
    }
}

#[test]
fn sharded_export_and_restore_use_each_ranks_real_record_file() {
    let directory = crate::testing::test_directory("sharded", "real-records").unwrap();
    let factory = Arc::new(Copiers::default());
    let local = geometry(64, &[("kv", 4096)], 3 * 4096);
    let prepare = |rank| {
        let options = PrefixCacheOffload {
            memory_bytes: Some(0),
            disk: Some(directory.join(format!("rank-{rank}"))),
            disk_limit: Some(1 << 20),
            ..Default::default()
        };
        let preparation = offload::prepare_with_inputs(
            &options,
            [3; 32],
            vec![local.clone()],
            vec![(rank, 0)],
            offload::PrepareInputs {
                max_active: 8,
                input_staging: 0,
                shard: Some((rank, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        let Preparation::Store(_) = &preparation else {
            panic!("no disk store");
        };
        (
            preparation.into_shared().unwrap(),
            prepared_directory(&options, rank, &local),
        )
    };
    let (zero, zero_directory) = prepare(0);
    let (peer, peer_directory) = prepare(1);
    let zero_binding = offload::Binding::new(zero.clone(), 0);
    assert!(!zero_binding.sharded());
    assert!(!zero_binding.supports_rank_processes(1));
    let (offer_tx, offer_rx) = mpsc::channel();
    let (reply_tx, reply_rx) = mpsc::channel();
    let peer_factory = factory.clone();
    let service = std::thread::spawn(move || {
        join_peer(Some(&peer), 1, peer_factory.as_ref(), |record| {
            reply_tx.send(record.to_vec()).unwrap();
            let offer = offer_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok(vec![offer, record.to_vec()])
        })
        .unwrap()
        .unwrap()
    });
    let address = "127.0.0.1:1".parse().unwrap();
    join_rank_zero(Some(&zero), &[(address, address)], |mut offers| {
        offer_tx.send(offers.remove(1)).unwrap();
        Ok(vec![
            vec![],
            reply_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        ])
    })
    .unwrap();
    let service = service.join().unwrap();
    assert!(zero_binding.sharded());
    assert!(zero_binding.supports_rank_processes(1));
    assert!(!zero_binding.supports_rank_processes(0));
    assert!(!zero_binding.supports_rank_processes(2));
    let mut store = offload::open(zero.take().unwrap(), factory.as_ref()).unwrap();
    let intake = offload::intake_slots(&crate::Layout::new(&[local]).unwrap(), 8);
    let stats = store.stats();
    assert_eq!(stats.slots_used, 0);
    assert_eq!(stats.slots_total, intake);
    assert_eq!(stats.intake_slots, intake);
    let mut history = TestHistory::new([3; 32]);
    history.append(&[7; 129], &[]).unwrap();
    let key = history.key_at(128).unwrap();
    let checkpoint = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: CheckpointId::new(1),
        key,
        ancestors: Vec::new(),
        bucket: key.digest,
        chain_pages: vec![PageId(1), PageId(2)],
        tail_pages: 2,
        slot: StateSlotId(1),
        prefill_saved_ns: 0,
    };
    assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    assert!(matches!(
        completed(store.as_mut()),
        StoreEvent::Stored { result: Ok(_), .. }
    ));
    for directory in [&zero_directory, &peer_directory] {
        assert!(directory.join(record::file_name(&key)).is_file());
    }
    let hit = store.lookup(&history, 0, u64::MAX).unwrap();
    store
        .fetch(
            hit,
            InboundTicket {
                key,
                pages: vec![PageId(3), PageId(4)],
                slot: StateSlotId(2),
            },
        )
        .unwrap();
    assert!(matches!(
        completed(store.as_mut()),
        StoreEvent::Fetched { result: Ok(_), .. }
    ));
    let memories = factory.0.lock().unwrap();
    for rank in [0, 1] {
        let memory = &memories[&rank];
        let pages = memory.pages.lock().unwrap();
        assert_eq!(pages[&3], vec![rank as u8 + 1; 4096]);
        assert_eq!(pages[&4], vec![rank as u8 + 2; 4096]);
        assert_eq!(
            memory.rows.lock().unwrap()[&2],
            vec![rank as u8 + 10; 3 * 4096]
        );
    }
    store.close().unwrap();
    drop(store);
    service.join().unwrap();
    drop(zero);
    std::fs::remove_dir_all(directory).unwrap();
}

fn prepared_directory(
    options: &PrefixCacheOffload,
    rank: usize,
    local: &CacheGeometry,
) -> std::path::PathBuf {
    options.disk.as_ref().unwrap().join(record::directory_name(
        &[3; 32],
        &crate::geometry::shard_fingerprint(local, rank, 2),
    ))
}

#[cfg(feature = "codec")]
#[test]
fn sharded_join_rejects_mismatched_compression_modes() {
    let directory = crate::testing::test_directory("sharded", "compression-mismatch").unwrap();
    let factory = Arc::new(Copiers::default());
    let mut local_cpu = geometry(64, &[("kv", 4096)], 3 * 4096);
    local_cpu.placement = offload::KvCompression::Cpu;
    for plane in local_cpu.planes.iter().chain([&local_cpu.row]) {
        local_cpu.codec_fields.push(crate::geometry::CodecField {
            buffer: plane.name.clone(),
            offset: 0,
            length: plane.unit_bytes,
            encoding: 0,
        });
    }
    let local_off = geometry(64, &[("kv", 4096)], 3 * 4096);
    let prepare = |rank: usize, geo: CacheGeometry, compression: offload::KvCompression| {
        let options = PrefixCacheOffload {
            compression,
            memory_bytes: Some(0),
            disk: Some(directory.join(format!("rank-{rank}"))),
            disk_limit: Some(1 << 20),
            ..Default::default()
        };
        offload::prepare_with_inputs(
            &options,
            [3; 32],
            vec![geo],
            vec![(rank, 0)],
            offload::PrepareInputs {
                max_active: 8,
                input_staging: 0,
                shard: Some((rank, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap()
        .into_shared()
        .unwrap()
    };
    let zero = prepare(0, local_off, offload::KvCompression::Off);
    let peer = prepare(1, local_cpu, offload::KvCompression::Cpu);
    let (offer_tx, offer_rx) = mpsc::channel();
    let (reply_tx, reply_rx) = mpsc::channel();
    let peer_factory = factory.clone();
    let service = std::thread::spawn(move || {
        join_peer(Some(&peer), 1, peer_factory.as_ref(), |record| {
            reply_tx.send(record.to_vec()).unwrap();
            let offer = offer_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok(vec![offer, record.to_vec()])
        })
    });
    let address = "127.0.0.1:1".parse().unwrap();
    let zero_err = join_rank_zero(Some(&zero), &[(address, address)], |mut offers| {
        offer_tx.send(offers.remove(1)).unwrap();
        Ok(vec![
            vec![],
            reply_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        ])
    })
    .unwrap_err();
    let peer_err = service.join().unwrap().err().expect("peer must reject compression mismatch");
    assert!(
        zero_err.to_string().contains("compression"),
        "unexpected rank-0 error: {zero_err}"
    );
    assert!(
        peer_err.to_string().contains("compression"),
        "unexpected peer error: {peer_err}"
    );
    drop(zero);
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "codec")]
#[test]
fn sharded_compressed_v4_store_fetch_truncate_and_restart_agree() {
    use crate::copier::PageCopier;

    #[derive(Default)]
    struct CodecCopiers {
        memories: Mutex<HashMap<usize, GpuMemory>>,
        profile: Option<[u8; 32]>,
    }
    impl CopierFactory for CodecCopiers {
        fn codec_receive_profiles(&self, geometry: &[CacheGeometry]) -> Vec<[u8; 32]> {
            vec![
                self.profile
                    .unwrap_or_else(|| geometry[0].checked_codec_profile().unwrap()),
            ]
        }

        fn mapped(
            &self,
            contexts: &[(usize, i32)],
            geometry: Vec<CacheGeometry>,
            _pool: &crate::slab::SlabPool,
        ) -> Result<crate::SharedCopier> {
            let ([page_plan, row_plan], profile) =
                crate::shared::codec_layout::plans_and_profile(
                    &geometry[0],
                    crate::shared::codec_layout::REVISION_CPU,
                )
                .unwrap();
            let layout = crate::Layout::new(&geometry)?;
            let rank = contexts[0].0;
            let gpu = GpuMemory::default();
            // Give rank 0 highly compressible zeros and rank 1 patterned data so both
            // compress as v4 packets with DIFFERENT physical file sizes and row offsets.
            for page in 1..=2u32 {
                let data: Vec<u8> = if rank == 0 {
                    vec![page as u8; 4096]
                } else {
                    (0..4096usize)
                        .map(|i| ((i / 7 + page as usize * 13) % 19) as u8)
                        .collect()
                };
                gpu.pages.lock().unwrap().insert(page, data);
            }
            let row_data: Vec<u8> = if rank == 0 {
                vec![7u8; 3 * 4096]
            } else {
                (0..3 * 4096usize).map(|i| ((i / 5) % 23) as u8).collect()
            };
            gpu.rows.lock().unwrap().insert(1, row_data);
            self.memories.lock().unwrap().insert(rank, gpu.clone());
            Ok(crate::testing::CodecCopier::new(
                layout,
                self.profile.unwrap_or(profile),
                Arc::new(page_plan),
                Arc::new(row_plan),
                gpu,
            )
            .shared())
        }
        fn unmapped(
            &self,
            _: &[(usize, i32)],
            _: Vec<CacheGeometry>,
        ) -> Result<Box<dyn PageCopier>> {
            panic!("no manager pool")
        }
    }

    let directory = crate::testing::test_directory("sharded", "v4-compressed").unwrap();
    let mut local = geometry(64, &[("kv", 4096)], 3 * 4096);
    local.placement = offload::KvCompression::Cpu;
    for plane in local.planes.iter().chain([&local.row]) {
        local.codec_fields.push(crate::geometry::CodecField {
            buffer: plane.name.clone(),
            offset: 0,
            length: plane.unit_bytes,
            encoding: 0,
        });
    }
    let prepare = |rank: usize, local: &CacheGeometry, reader: &CodecCopiers| {
        let options = PrefixCacheOffload {
            compression: offload::KvCompression::Cpu,
            memory_bytes: Some(0),
            disk: Some(directory.join(format!("rank-{rank}"))),
            disk_limit: Some(1 << 20),
            ..Default::default()
        };
        let prep = offload::prepare_with_inputs(
            &options,
            [3; 32],
            vec![local.clone()],
            vec![(rank, 0)],
            offload::PrepareInputs {
                max_active: 8,
                input_staging: 0,
                shard: Some((rank, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        let mut startup = offload::Startup::default();
        startup.attach(prep, reader).unwrap();
        (
            startup.shared.unwrap(),
            prepared_directory(&options, rank, local),
        )
    };
    let join_pair = |zero: &Shared, peer: Arc<Shared>, factory: Arc<CodecCopiers>| {
        let (offer_tx, offer_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        let service = std::thread::spawn(move || {
            join_peer(Some(&peer), 1, factory.as_ref(), |record| {
                reply_tx.send(record.to_vec()).unwrap();
                let offer = offer_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                Ok(vec![offer, record.to_vec()])
            })
            .unwrap()
            .unwrap()
        });
        let address = "127.0.0.1:1".parse().unwrap();
        join_rank_zero(Some(zero), &[(address, address)], |mut offers| {
            offer_tx.send(offers.remove(1)).unwrap();
            Ok(vec![
                vec![],
                reply_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            ])
        })
        .unwrap();
        service.join().unwrap()
    };

    let factory = Arc::new(CodecCopiers::default());
    let (zero, zero_dir) = prepare(0, &local, &factory);
    let (peer, peer_dir) = prepare(1, &local, &factory);
    let service = join_pair(&zero, peer, factory.clone());
    let mut store = offload::open(zero.take().unwrap(), factory.as_ref()).unwrap();

    let mut history = TestHistory::new([3; 32]);
    history.append(&[9; 129], &[]).unwrap();
    let key = history.key_at(128).unwrap();
    let checkpoint = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: CheckpointId::new(1),
        key,
        ancestors: Vec::new(),
        bucket: key.digest,
        chain_pages: vec![PageId(1), PageId(2)],
        tail_pages: 2,
        slot: StateSlotId(1),
        prefill_saved_ns: 0,
    };
    assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    assert!(matches!(
        completed(store.as_mut()),
        StoreEvent::Stored { result: Ok(_), .. }
    ));

    // Verify both ranks wrote v4 packed files with distinct physical lengths.
    let zero_path = zero_dir.join(record::file_name(&key));
    let peer_path = peer_dir.join(record::file_name(&key));
    let zero_meta = record::Header::read_metadata(&mut std::fs::File::open(&zero_path).unwrap()).unwrap();
    let peer_meta = record::Header::read_metadata(&mut std::fs::File::open(&peer_path).unwrap()).unwrap();
    let zero_hdr = record::Header::decode(&zero_meta).unwrap();
    let peer_hdr = record::Header::decode(&peer_meta).unwrap();
    assert!(zero_hdr.packed.is_some() && peer_hdr.packed.is_some());
    assert_ne!(
        zero_hdr.row_segment, peer_hdr.row_segment,
        "test requires distinct per-rank compressed offsets"
    );

    // Fetch restores each rank's v4 file byte-identically.
    let hit = store.lookup(&history, 0, u64::MAX).unwrap();
    store
        .fetch(
            hit,
            InboundTicket {
                key,
                pages: vec![PageId(3), PageId(4)],
                slot: StateSlotId(2),
            },
        )
        .unwrap();
    assert!(matches!(
        completed(store.as_mut()),
        StoreEvent::Fetched { result: Ok(_), .. }
    ));
    {
        let memories = factory.memories.lock().unwrap();
        for rank in [0, 1] {
            let mem = &memories[&rank];
            let pages = mem.pages.lock().unwrap();
            let rows = mem.rows.lock().unwrap();
            assert_eq!(pages[&3], pages[&1]);
            assert_eq!(pages[&4], pages[&2]);
            assert_eq!(rows[&2], rows[&1]);
        }
    }
    store.close().unwrap();
    drop(store);
    service.join().unwrap();

    // Restart both ranks and verify startup agreement retains the differing-length v4 files.
    let factory2 = Arc::new(CodecCopiers::default());
    let (zero2, _) = prepare(0, &local, &factory2);
    let (peer2, _) = prepare(1, &local, &factory2);
    let service2 = join_pair(&zero2, peer2, factory2.clone());
    let mut store2 = offload::open(zero2.take().unwrap(), factory2.as_ref()).unwrap();
    let hit2 = store2
        .lookup(&history, 0, u64::MAX)
        .expect("restarted sharded store must retain agreed v4 record");
    store2
        .fetch(
            hit2,
            InboundTicket {
                key,
                pages: vec![PageId(5), PageId(6)],
                slot: StateSlotId(3),
            },
        )
        .unwrap();
    assert!(matches!(
        completed(store2.as_mut()),
        StoreEvent::Fetched { result: Ok(_), .. }
    ));
    {
        let memories = factory2.memories.lock().unwrap();
        for rank in [0, 1] {
            let mem = &memories[&rank];
            let pages = mem.pages.lock().unwrap();
            let rows = mem.rows.lock().unwrap();
            assert_eq!(pages[&5], pages[&1]);
            assert_eq!(pages[&6], pages[&2]);
            assert_eq!(rows[&3], rows[&1]);
        }
    }
    store2.close().unwrap();
    drop(store2);
    service2.join().unwrap();

    // Changing the page transform preserves the disk namespace but changes the decoder
    // profile. First the peer, then rank zero cannot read its own previous capture.
    let mut shuffled = local.clone();
    shuffled.codec_fields[0].encoding = 2; // Bfloat16
    for zero_geometry in [&local, &shuffled] {
        let (zero, _) = prepare(0, zero_geometry, &factory);
        let (peer, _) = prepare(1, &shuffled, &factory);
        let service = join_pair(&zero, peer, factory.clone());
        let mut store = offload::open(zero.take().unwrap(), factory.as_ref()).unwrap();
        assert!(store.lookup(&history, 0, u64::MAX).is_none());
        assert_eq!(store.stats().disk_bytes, 0);
        assert!(!zero_path.exists());
        assert!(!peer_path.exists());
        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
        assert!(matches!(
            completed(store.as_mut()),
            StoreEvent::Stored { result: Ok(_), .. }
        ));
        store.close().unwrap();
        drop(store);
        service.join().unwrap();
    }

    // Both files contain CPU packets. The geometry also advertises the other revision,
    // but a copier restricted to that revision cannot restore the CPU packets.
    let narrow = CodecCopiers {
        profile: Some(
            crate::shared::codec_layout::profile(
                &shuffled,
                crate::shared::codec_layout::REVISION_GPU,
            )
            .unwrap(),
        ),
        ..Default::default()
    };
    let (zero, _) = prepare(0, &shuffled, &factory);
    let (peer, _) = prepare(1, &shuffled, &factory);
    let service = join_pair(&zero, peer, factory.clone());
    let error = offload::open(zero.take().unwrap(), &narrow)
        .err()
        .expect("a different copier at open must not prune an agreed file locally");
    assert!(error.to_string().contains("cannot read agreed checkpoint"));
    service.join().unwrap();
    assert!(zero_path.is_file() && peer_path.is_file());

    let (zero, _) = prepare(0, &shuffled, &narrow);
    let (peer, _) = prepare(1, &shuffled, &factory);
    let peer_budget = peer.lock().as_ref().unwrap().disk_budget.clone();
    let service = join_pair(&zero, peer, factory);
    let mut store = offload::open(zero.take().unwrap(), &narrow).unwrap();
    assert!(store.lookup(&history, 0, u64::MAX).is_none());
    assert_eq!(store.stats().disk_bytes, 0);
    assert!(!zero_path.exists() && !peer_path.exists());
    assert!(peer_budget.reserve_checkpoint(peer_budget.checkpoint_limit()));
    store.close().unwrap();
    drop(store);
    service.join().unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "codec")]
#[test]
fn sharded_recovery_keeps_truncated_parents_and_prunes_unreadable_branches() {
    use crate::shared::{
        codec::Plan,
        wire::{PackedOffer, PackedUnit, packed_unit::Kind},
    };
    use std::io::Write;

    let root = crate::testing::test_directory("sharded", "mixed-branches").unwrap();
    let local = geometry(64, &[("kv", 4096)], 4096);
    let options = PrefixCacheOffload {
        compression: offload::KvCompression::Cpu,
        disk: Some(root.clone()),
        disk_limit: Some(1 << 20),
        ..Default::default()
    };
    let dir = prepared_directory(&options, 0, &local);
    std::fs::create_dir_all(&dir).unwrap();
    let key = |tokens, branch| PrefixKey {
        consumed_tokens: tokens,
        digest: [branch; 16],
    };
    let (bad, good) = (key(64, 1), key(64, 2));
    let (orphan, child) = (key(128, 1), key(128, 2));
    let plan = Plan::new(4096, &[]).unwrap();
    let mut packet = vec![0; plan.max_packet()];
    let (unit, length) = plan
        .encode_capture(
            PackedUnit::default(),
            &[1; 32],
            &[7; 4096],
            &mut packet,
            None,
        )
        .unwrap();
    let path = |key| dir.join(record::file_name(&key));
    for (key, parent) in [
        (bad, None),
        (good, None),
        (orphan, Some(bad)),
        (child, Some(good)),
    ] {
        let first_page = u64::from(parent.is_some());
        let mut page = unit.clone();
        page.logical_index = first_page;
        let mut row = unit.clone();
        row.kind = Kind::Row as i32;
        // The same unsupported row profile matters only for the untruncated parent.
        if parent.is_none() {
            row.profile = vec![2; 32];
        }
        let header = record::Header::new(
            std::slice::from_ref(&local),
            [3; 32],
            crate::geometry::shard_fingerprint(&local, 0, 2),
            key,
            parent,
            key.digest,
            1,
            std::time::SystemTime::UNIX_EPOCH,
        )
        .unwrap()
        .with_packed(PackedOffer {
            first_page,
            units: vec![page, row],
        })
        .unwrap();
        let mut file = std::fs::File::create(path(key)).unwrap();
        file.write_all(&header.packed_metadata().unwrap()).unwrap();
        file.write_all(&packet[..length]).unwrap();
        if key != good {
            file.write_all(&packet[..length]).unwrap();
        }
    }
    let Preparation::Store(mut prepared) = offload::prepare_with_inputs(
        &options,
        [3; 32],
        vec![local],
        vec![(0, 0)],
        offload::PrepareInputs {
            max_active: 1,
            input_staging: 0,
            shard: Some((0, 2)),
            integrated: false,
            max_sequence_pages: None,
        },
        &IdentityRegistrar,
    )
    .unwrap() else {
        panic!("no disk store");
    };
    // The peer can read both profiles, including the row this rank has truncated.
    let mut peer = decode_summary(&summary(&prepared.scanned).unwrap()[5..]).unwrap();
    peer.get_mut(&good).unwrap().row = true;
    let readable = readable_records(&mut prepared.scanned, || vec![[1; 32]]);
    let (agreed, _) = agree_with_packed(readable, &[peer]).unwrap();
    retain(&mut prepared, &agreed).unwrap();
    let kept: Vec<_> = prepared
        .scanned
        .iter()
        .map(|r| (r.header.key, r.row))
        .collect();
    assert_eq!(kept, [(good, false), (child, true)]);
    assert!(path(good).is_file() && path(child).is_file());
    assert!(!path(bad).exists() && !path(orphan).exists());
    let used = path(good).metadata().unwrap().len() + path(child).metadata().unwrap().len();
    assert!(prepared.disk_budget.reserve_checkpoint((1 << 20) - used));
    assert!(!prepared.disk_budget.reserve_checkpoint(1));
    drop(prepared);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn sharded_pool_with_compression_prepares_at_startup_while_memory_stays_rejected() {
    let local = geometry(64, &[("kv", 4096)], 3 * 4096);
    for compression in [offload::KvCompression::Cpu, offload::KvCompression::Gpu] {
        let options = PrefixCacheOffload {
            compression,
            pool: Some(crate::pool::PoolOptions {
                address: "127.0.0.1:9200".to_owned(),
                ca: None,
            }),
            ..Default::default()
        };
        assert!(options.validate_topology(true).is_ok());
        let prepared = offload::prepare_with_inputs(
            &options,
            [1; 32],
            vec![local.clone()],
            vec![(0, 0)],
            offload::PrepareInputs {
                max_active: 4,
                input_staging: 0,
                shard: Some((0, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .expect("sharded --rank + --prefix-cache-pool + compression must prepare");
        assert!(matches!(prepared, offload::Preparation::Store(_)));

        let with_memory = PrefixCacheOffload {
            memory_bytes: Some(16 << 20),
            ..options
        };
        let err = with_memory
            .validate_topology(true)
            .expect_err("multi-host memory tier must still be rejected");
        assert!(
            err.to_string().contains("--prefix-cache-memory 0"),
            "unexpected error: {err}"
        );
    }
}
