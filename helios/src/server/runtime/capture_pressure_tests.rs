/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use flare_selene::{
    JobId, Layout, PublishedCheckpoint,
    disk::{DiskThread, Faults},
    disk_store::{
        DiskStore, DiskTransport, FetchSegment, RECORDS_IN_FLIGHT, Staged, TransportEvent,
    },
    record::Header,
    slab::SlabPool,
    testing,
};
use std::{
    cell::RefCell,
    path::PathBuf,
    rc::Rc,
    time::{Duration, Instant},
};

// Delay only delivery of real disk write completions. Reads, writes, queue admission,
// checkpoint pins and inbound tickets use their ordinary implementations.
#[derive(Default)]
struct Acks {
    submitted: Vec<(crate::cache::CheckpointId, JobId)>,
    held: Vec<TransportEvent>,
    release: Option<JobId>,
    drain: bool,
}
struct Paced(Staged, Rc<RefCell<Acks>>);
impl DiskTransport for Paced {
    fn store(
        &mut self,
        id: JobId,
        header: Header,
        tmp: PathBuf,
        path: PathBuf,
        p: &PublishedCheckpoint,
        detect: bool,
    ) -> flare_selene::Result<()> {
        self.0.store(id, header, tmp, path, p, detect)?;
        self.1.borrow_mut().submitted.push((p.id, id));
        Ok(())
    }
    fn fetch(
        &mut self,
        id: JobId,
        plan: Vec<FetchSegment>,
        ticket: &flare_selene::InboundTicket,
    ) -> flare_selene::Result<()> {
        self.0.fetch(id, plan, ticket)
    }
    fn truncate(&mut self, id: JobId, path: PathBuf, length: u64) -> flare_selene::Result<()> {
        self.0.truncate(id, path, length)
    }
    fn unlink(&mut self, id: JobId, path: PathBuf) -> flare_selene::Result<()> {
        self.0.unlink(id, path)
    }
    fn poll(&mut self, out: &mut Vec<TransportEvent>) -> flare_selene::Result<()> {
        let mut a = self.1.borrow_mut();
        self.0.poll(&mut a.held)?;
        let release = a.release.take();
        let drain = a.drain;
        for event in a.held.extract_if(.., |e| match e {
            TransportEvent::Stored { id, .. } => drain || Some(*id) == release,
            TransportEvent::StoreInvalidated { id, .. } => drain || Some(*id) == release,
            _ => true,
        }) {
            out.push(event);
        }
        Ok(())
    }
    fn close(&mut self) -> flare_selene::Result<()> {
        self.1.borrow_mut().drain = true;
        self.0.close()
    }
    fn staged(&self) -> Option<&Staged> {
        Some(&self.0)
    }
    fn staged_mut(&mut self) -> Option<&mut Staged> {
        Some(&mut self.0)
    }
}

fn pump(worker: &mut Worker<'_>, done: impl Fn(&Worker<'_>) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(worker) {
        assert!(
            Instant::now() < deadline,
            "disk capture/restore did not settle"
        );
        worker.service_store().unwrap();
        std::thread::yield_now();
    }
}

fn attach_capture_store(
    worker: &mut Worker<'_>,
    dir: &std::path::Path,
    faults: Faults,
    warm_slots: usize,
) -> (Rc<RefCell<Acks>>, testing::GpuMemory, Layout) {
    // Use measured graph timings of ten seconds per graph so every
    // publication's saved-prefill estimate dwarfs any measured transfer time:
    // the disk queue, not the spill cost gate, binds on every host. One
    // millisecond timings leave the gate's verdict host-dependent because the
    // restore phase's wall-clocked inbound rate sample can price a one-page
    // record out of profitability.
    let mut graphs = crate::model::testing::manifest(worker.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = 10_000_000_000;
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    let geom = vec![testing::geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geom).unwrap();
    let slots = flare_selene::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, slots + warm_slots, slots).unwrap();
    let (copier, memory) = testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    let warm = (warm_slots > 0).then(|| {
        let transfers = testing::SimulatedGpu::shared_with(&geom, memory.clone()).unwrap();
        flare_selene::memory::MemoryStore::new_flat(worker.config.identity, pool.clone(), transfers)
            .unwrap()
    });
    let disk = DiskThread::start_with_faults("pressure-records", faults).unwrap();
    let acks = Rc::new(RefCell::new(Acks::default()));
    let store = DiskStore::new(
        testing::directory_lock(dir).unwrap(),
        worker.config.identity,
        flare_selene::geometry::fingerprint(&geom),
        1 << 26,
        geom,
        vec![],
        Box::new(Paced(Staged::new(Some(pool), copier, disk), acks.clone())),
    )
    .unwrap();
    worker.attach_store(Some(match warm {
        Some(warm) => Box::new(flare_selene::composite::CompositeStore::new(warm, store).unwrap()),
        None => Box::new(store),
    }));
    (acks, memory, layout)
}

fn streamed_enospc(warm_records: usize) {
    let Some(dir) = testing::test_directory("disk", &format!("enospc-{warm_records}")) else {
        return;
    };
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 128;
    fixture.config.limits.max_sequence_tokens = 2048;
    fixture.config.prepared_sequence_tokens = 2048;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let full = dir.join("full");
    std::fs::write(&full, []).unwrap();
    let warm_slots = 2 * warm_records;
    let (acks, _, _) = attach_capture_store(
        &mut worker,
        &dir,
        Faults {
            disk_full: Some(full.clone()),
            ..Default::default()
        },
        warm_slots,
    );
    // Fill warm storage with one-page records plus their rows. Hold all spill
    // completions so the streamed write reports the first space error.
    for i in 0..warm_records {
        unpinned_checkpoint(&mut worker, i as u32, 64);
    }
    pump(&mut worker, |_| acks.borrow().held.len() == warm_records);
    let streamed = unpinned_checkpoint(&mut worker, 42, (warm_slots + 1) * 64);
    assert!(worker.service_store().unwrap());
    assert_eq!(pins(&worker, streamed), 1);
    let job = acks.borrow().submitted[0].1;
    pump(&mut worker, |_| {
        acks.borrow().held.iter().any(|e| {
            matches!(e, TransportEvent::Stored { id, result: Err(err), .. } if *id == job && err.no_space())
        })
    });
    acks.borrow_mut().release = Some(job);
    assert!(worker.service_store().unwrap());
    assert_eq!(pins(&worker, streamed), 0, "ENOSPC immediately repinned the export");
    assert_eq!(worker.deferred_stores, [(streamed, flare_selene::StoreReason::Budget)]);
    assert_eq!(acks.borrow().submitted.len(), 1);
    let stats = worker.store.as_ref().unwrap().stats();
    assert_eq!(stats.disk_reserved_records, warm_records);
    assert_eq!(stats.outbound_in_flight, warm_records);
    assert_eq!(stats.disk_records, 0);

    // No further publications: expiry alone must wake the unpinned waiter.
    std::fs::remove_file(full).unwrap();
    acks.borrow_mut().drain = true;
    pump(&mut worker, |w| {
        let stats = w.store.as_ref().unwrap().stats();
        stats.disk_records == warm_records + 1 && stats.outbound_in_flight == 0
    });
    assert_eq!(acks.borrow().submitted.len(), 2);
    assert_eq!(pins(&worker, streamed), 0);
    assert!(worker.deferred_stores.is_empty());
    assert_eq!(worker.store.as_ref().unwrap().stats().disk_reserved_bytes, 0);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn streamed_enospc_with_saturated_dram_spills_releases_the_pin_until_recovery() {
    streamed_enospc(8);
}

#[test]
fn disk_only_enospc_releases_the_pin_until_recovery() {
    streamed_enospc(0);
}

#[test]
fn disk_only_enospc_backlog_above_in_flight_holds_queue_waiters_until_recovery() {
    let Some(dir) = testing::test_directory("disk", "enospc-queue-backlog") else {
        return;
    };
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 128;
    fixture.config.limits.snapshots = 64;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let full = dir.join("full");
    std::fs::write(&full, []).unwrap();
    let (acks, _, _) = attach_capture_store(
        &mut worker,
        &dir,
        Faults {
            disk_full: Some(full.clone()),
            ..Default::default()
        },
        0,
    );
    let total = RECORDS_IN_FLIGHT + 2;
    let checkpoints: Vec<_> = (0..total)
        .map(|i| unpinned_checkpoint(&mut worker, 100 + i as u32, 64))
        .collect();
    assert!(worker.service_store().unwrap());
    assert_eq!(acks.borrow().submitted.len(), RECORDS_IN_FLIGHT);
    for &cp in &checkpoints[..RECORDS_IN_FLIGHT] {
        assert_eq!(pins(&worker, cp), 1);
    }
    for &cp in &checkpoints[RECORDS_IN_FLIGHT..] {
        assert_eq!(pins(&worker, cp), 0);
        assert!(worker.deferred_stores.contains(&(cp, flare_selene::StoreReason::Queue)));
    }
    let (first_cp, first_job) = acks.borrow().submitted[0];
    pump(&mut worker, |_| {
        acks.borrow().held.iter().any(|e| {
            matches!(e, TransportEvent::Stored { id, result: Err(err), .. } if *id == first_job && err.no_space())
        })
    });
    acks.borrow_mut().release = Some(first_job);
    assert!(worker.service_store().unwrap());
    assert!(worker.store.as_ref().unwrap().stats().disk_write_backoff);
    assert_eq!(pins(&worker, first_cp), 0);
    assert!(worker.deferred_stores.contains(&(first_cp, flare_selene::StoreReason::Budget)));
    for &cp in &checkpoints[RECORDS_IN_FLIGHT..] {
        assert_eq!(
            pins(&worker, cp),
            0,
            "Queue waiter must remain unpinned while disk_write_backoff is active"
        );
        assert!(worker.deferred_stores.contains(&(cp, flare_selene::StoreReason::Queue)));
    }
    assert_eq!(
        acks.borrow().submitted.len(),
        RECORDS_IN_FLIGHT,
        "Queue waiters must not submit new disk writes during ENOSPC backoff"
    );

    // Recover space and verify all queued and budget-deferred records complete cleanly.
    std::fs::remove_file(full).unwrap();
    acks.borrow_mut().drain = true;
    pump(&mut worker, |w| {
        let stats = w.store.as_ref().unwrap().stats();
        stats.disk_records == total && stats.outbound_in_flight == 0
    });
    assert!(worker.deferred_stores.is_empty());
    assert!(checkpoints.iter().all(|&cp| pins(&worker, cp) == 0));
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reoffered_inflight_streamed_enospc_overwrites_stale_reason_and_respects_backoff() {
    let Some(dir) = testing::test_directory("disk", "enospc-reoffer-inflight") else {
        return;
    };
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 128;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let full = dir.join("full");
    std::fs::write(&full, []).unwrap();
    let (acks, _, _) = attach_capture_store(
        &mut worker,
        &dir,
        Faults {
            disk_full: Some(full.clone()),
            ..Default::default()
        },
        0,
    );
    let streamed = unpinned_checkpoint(&mut worker, 200, 64);
    assert!(worker.service_store().unwrap());
    assert_eq!(pins(&worker, streamed), 1);
    let job = acks.borrow().submitted[0].1;

    // Exercise the real scheduler reoffer path while the streamed write is still in flight,
    // which records (streamed, StoreReason::Inflight) in deferred_stores.
    worker.scheduler.reoffer_publication(streamed);
    worker.service_store().unwrap();
    assert_eq!(
        worker.deferred_stores,
        [(streamed, flare_selene::StoreReason::Inflight)],
        "reoffer while streamed write is in flight must defer with StoreReason::Inflight"
    );

    pump(&mut worker, |_| {
        acks.borrow().held.iter().any(|e| {
            matches!(e, TransportEvent::Stored { id, result: Err(err), .. } if *id == job && err.no_space())
        })
    });
    acks.borrow_mut().release = Some(job);
    assert!(worker.service_store().unwrap());
    assert!(worker.store.as_ref().unwrap().stats().disk_write_backoff);
    assert_eq!(
        worker.deferred_stores,
        [(streamed, flare_selene::StoreReason::Budget)],
        "StoreEvent::Deferred must overwrite stale StoreReason::Inflight with Budget"
    );
    assert_eq!(
        pins(&worker, streamed),
        0,
        "reoffered checkpoint must stay unpinned during ENOSPC backoff"
    );
    assert_eq!(
        acks.borrow().submitted.len(),
        1,
        "reoffered checkpoint must not resubmit during ENOSPC backoff"
    );

    // Even a fresh publication and another scheduler reoffer arriving during active
    // disk_write_backoff must defer with Budget without pinning GPU pages or submitting I/O.
    let fresh = unpinned_checkpoint(&mut worker, 201, 64);
    worker.scheduler.reoffer_publication(streamed);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, fresh), 0);
    assert_eq!(pins(&worker, streamed), 0);
    assert_eq!(
        acks.borrow().submitted.len(),
        1,
        "fresh and reoffered streamed captures must not bypass ENOSPC backoff"
    );
    assert!(
        worker
            .deferred_stores
            .contains(&(fresh, flare_selene::StoreReason::Budget))
    );

    std::fs::remove_file(full).unwrap();
    acks.borrow_mut().drain = true;
    pump(&mut worker, |w| {
        let stats = w.store.as_ref().unwrap().stats();
        stats.disk_records == 2 && stats.outbound_in_flight == 0
    });
    assert!(worker.deferred_stores.is_empty());
    assert_eq!(pins(&worker, streamed), 0);
    assert_eq!(pins(&worker, fresh), 0);
    assert_eq!(acks.borrow().submitted.len(), 3);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn contested_disk_record_slots_recover_a_deep_prefix_without_pinning_waiters() {
    let Some(dir) = testing::test_directory("disk", "capture-pressure") else {
        return;
    };
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 128;
    fixture.config.limits.snapshots = 64;
    fixture.config.limits.max_sequence_tokens = 256;
    fixture.config.prepared_sequence_tokens = 256;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let fault = dir.join("fail-directory-sync");
    let (acks, memory, layout) = attach_capture_store(
        &mut worker,
        &dir,
        Faults {
            fail_dir_sync: Some(fault.clone()),
            ..Default::default()
        },
        0,
    );
    let fillers: Vec<_> = (0..RECORDS_IN_FLIGHT)
        .map(|i| unpinned_checkpoint(&mut worker, 10 + i as u32, 64))
        .collect();
    let short = unpinned_checkpoint(&mut worker, 2, 64);
    let long = unpinned_checkpoint(&mut worker, 1, 192);
    let publication = worker.scheduler.publication(long).unwrap();
    for (i, p) in publication.chain_pages.iter().enumerate() {
        memory
            .pages
            .lock()
            .unwrap()
            .insert(p.0, vec![31 + i as u8; layout.page_record_bytes as usize]);
    }
    worker.service_store().unwrap();
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        RECORDS_IN_FLIGHT
    );
    assert!(fillers.iter().all(|&id| pins(&worker, id) == 1));
    assert_eq!((pins(&worker, short), pins(&worker, long)), (0, 0));
    assert_eq!(
        worker.deferred_stores,
        [
            (short, flare_selene::StoreReason::Queue),
            (long, flare_selene::StoreReason::Queue)
        ]
    );
    let release = |worker: &mut Worker<'_>, index: usize| {
        let job = acks.borrow().submitted[index].1;
        pump(worker, |_| {
            acks.borrow()
                .held
                .iter()
                .any(|e| matches!(e, TransportEvent::Stored {id, result: Ok(_), ..} if *id == job))
        });
        acks.borrow_mut().release = Some(job);
    };
    release(&mut worker, 0);
    let fresh = unpinned_checkpoint(&mut worker, 20, 64);
    worker.service_store().unwrap();
    let first = acks.borrow().submitted[RECORDS_IN_FLIGHT].0;
    release(&mut worker, 1);
    let fresh2 = unpinned_checkpoint(&mut worker, 21, 64);
    worker.service_store().unwrap();
    let second = acks.borrow().submitted[RECORDS_IN_FLIGHT + 1].0;
    assert_eq!(second, fresh2, "fresh publication lost the ordinary slot");
    release(&mut worker, RECORDS_IN_FLIGHT);
    let _fresh3 = unpinned_checkpoint(&mut worker, 22, 64);
    worker.service_store().unwrap();
    let third = acks.borrow().submitted[RECORDS_IN_FLIGHT + 2].0;
    assert_eq!(
        third, short,
        "re-armed promotion should pick the oldest equal-depth retry (true FIFO across passes)"
    );
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        RECORDS_IN_FLIGHT
    );
    // Force a real eviction of every checkpoint not held by an outstanding copy.
    assert_eq!(
        worker
            .scheduler
            .reset_prefix_cache()
            .unwrap()
            .remaining_checkpoints,
        RECORDS_IN_FLIGHT
    );
    for p in &publication.chain_pages {
        memory.pages.lock().unwrap().remove(&p.0);
    }
    let (incoming, generation) = fixture.incoming(vec![1; 193], 1);
    worker.pending.push_back(incoming);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active.iter().flatten().next().unwrap().request;
    if worker.scheduler.request(handle).unwrap().phase == RequestPhase::Inbound {
        pump(&mut worker, |w| {
            w.scheduler.request(handle).unwrap().phase == RequestPhase::Restore
        });
    }
    let live = worker.scheduler.request(handle).unwrap();
    eprintln!(
        "record_slots={} first_was_long={} first_was_fresh={} second_was_fresh={} reused_tokens={}",
        RECORDS_IN_FLIGHT,
        first == long,
        first == fresh,
        second == fresh2,
        live.reused_prompt_tokens()
    );
    assert_eq!(first, long);
    assert_eq!(live.reused_prompt_tokens(), 192);
    assert_eq!(live.phase, RequestPhase::Restore);
    let pages = live.pages().take(3).collect::<Vec<_>>();
    assert_eq!(pages.len(), 3);
    for (i, p) in pages.iter().enumerate() {
        assert_eq!(memory.pages.lock().unwrap()[&p.0], vec![31 + i as u8; 4096]);
    }
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        RECORDS_IN_FLIGHT
    );
    generation.cancel();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    acks.borrow_mut().drain = true;
    pump(&mut worker, |w| {
        w.store.as_ref().unwrap().stats().outbound_in_flight == 0
    });
    // Force a real record publication failure, not a scripted StoreOutcome.
    // Hold completions so the failed publication's completion cannot reach the
    // scheduler before its copy pin is observed; the directory-sync fault only
    // fires asynchronously in the disk thread at publish finalization.
    acks.borrow_mut().drain = false;
    std::fs::write(&fault, []).unwrap();
    let aborted = unpinned_checkpoint(&mut worker, 23, 64);
    worker.service_store().unwrap();
    let abort_job = acks
        .borrow()
        .submitted
        .iter()
        .find(|(id, _)| *id == aborted)
        .map(|(_, job)| *job)
        .expect("abort publication did not queue");
    assert_eq!(pins(&worker, aborted), 1);
    // The injected failure materializes at publish finalization and is reported
    // as StoreInvalidated (the post-rename failure removes the destination):
    // wait for that completion to land in the held set, then deliver exactly it
    // and require the one copy pin to be released once.
    pump(&mut worker, |_| {
        acks.borrow()
            .held
            .iter()
            .any(|e| matches!(e, TransportEvent::StoreInvalidated { id, .. } if *id == abort_job))
    });
    acks.borrow_mut().release = Some(abort_job);
    pump(&mut worker, |w| pins(w, aborted) == 0);
    assert_eq!(
        fixture.metrics.host_retry_abandoned[5].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        worker
            .scheduler
            .reset_prefix_cache()
            .unwrap()
            .remaining_checkpoints,
        0
    );
    std::fs::remove_file(&fault).unwrap();
    let closing: Vec<_> = (0..=RECORDS_IN_FLIGHT)
        .map(|i| unpinned_checkpoint(&mut worker, 40 + i as u32, 64))
        .collect();
    worker.service_store().unwrap();
    assert!(
        closing[..RECORDS_IN_FLIGHT]
            .iter()
            .all(|&id| pins(&worker, id) == 1)
    );
    let waiter = closing[RECORDS_IN_FLIGHT];
    assert_eq!(pins(&worker, waiter), 0);
    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    worker.close_store(&mut shutdown);
    assert!(shutdown.drained && shutdown.error.is_none() && worker.store.is_none());
    assert_eq!(pins(&worker, waiter), 0);
    let pins_after_close: u64 = closing.iter().map(|&id| pins(&worker, id)).sum();
    eprintln!(
        "abort_pins=0 shutdown_waiter_pins=0 closing_copy_pins_before={} closing_copy_pins_after={} drained={}",
        RECORDS_IN_FLIGHT, pins_after_close, shutdown.drained
    );
    // close_store drains DiskStore without mutating scheduler pins, verifying clean
    // drain with an unpinned waiter still resident.
    assert_eq!(pins_after_close, RECORDS_IN_FLIGHT as u64);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}
