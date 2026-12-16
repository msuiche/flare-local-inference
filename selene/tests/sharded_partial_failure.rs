/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fault-injection integration tests across separate OS rank processes for sharded-store partial
//! failure: when one rank fails a store, rank zero unlinks the other ranks' written record files
//! before reporting the failure to its caller.

use std::{
    collections::VecDeque,
    fs,
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc::{Receiver, RecvTimeoutError, channel},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

use flare_selene::{
    CacheGeometry, CaptureRole, CheckpointId, Direction, Error, History, HostStore, InboundTicket,
    Job, Layout, PageCopier, PageId, PrefixKey, PublishedCheckpoint, Reply, Result, SharedCopier,
    StateSlotId, StoreEvent, StoreOutcome, StoreReason,
    disk::{DiskThread, Faults},
    disk_store::{DiskStore, Staged},
    geometry::shard_fingerprint,
    offload::{
        self, CopierFactory, PrefixCacheOffload, Preparation, PrepareInputs,
        sharded::{join_peer, join_rank_zero},
    },
    record::{self, Header},
    shard::{Link, Peer, Sharded, serve},
    testing::{GpuMemory, IdentityRegistrar, SimulatedGpu, TestHistory, geometry, test_directory},
};

const WORLD: usize = 3;
const IDENTITY: [u8; 32] = [5; 32];
const PAGE_TOKENS: u64 = 64;
const PAGE_BYTES: u64 = 4096;
const ROW_BYTES: u64 = 3 * 4096;
const TAIL_PAGES: usize = 2;

const ENV_ROLE: &str = "FLARE_SHARDED_FAULT_ROLE";
const ENV_RANK: &str = "FLARE_SHARDED_FAULT_RANK";
const ENV_MODE: &str = "FLARE_SHARDED_FAULT_MODE";
const ENV_ROOT: &str = "FLARE_SHARDED_FAULT_ROOT";
const ENV_RENDEZVOUS: &str = "FLARE_SHARDED_FAULT_RENDEZVOUS";

/// Sentinel prefix separating child protocol lines from libtest output (including single-threaded
/// libtest formatting where `test rank_worker_process ... ` has no trailing newline).
const PROTOCOL_PREFIX: &str = "@@FLARE_SHARDED@@ ";

/// Wire tag for `const UNLINK: u8 = 7` frames in `selene/src/shard.rs`.
const SHARD_UNLINK_TAG: u8 = 7;

const MODE_NORMAL: u8 = 0;
const MODE_HOLD: u8 = 1;
const MODE_RELEASE_OK: u8 = 2;
const MODE_RELEASE_FAIL: u8 = 3;

fn local_geometry() -> CacheGeometry {
    geometry(PAGE_TOKENS, &[("kv", PAGE_BYTES)], ROW_BYTES)
}

fn page_fill_byte(rank: usize, page: u32) -> u8 {
    ((rank as u8 + 1) * 16).wrapping_add(page as u8)
}

fn row_fill_byte(rank: usize) -> u8 {
    ((rank as u8 + 1) * 16).wrapping_add(10)
}

fn history_for(seed: u32) -> TestHistory {
    let mut history = TestHistory::new(IDENTITY);
    let tokens: Vec<u32> = (0..129).map(|i| seed * 1000 + i).collect();
    history.append(&tokens, &[]).unwrap();
    history
}

fn key_for(seed: u32) -> PrefixKey {
    history_for(seed).key_at(128).unwrap()
}

fn checkpoint_for(id: u64, seed: u32) -> PublishedCheckpoint {
    let key = key_for(seed);
    PublishedCheckpoint {
        capture_role: CaptureRole::Endpoint,
        id: CheckpointId::new(id),
        key,
        ancestors: Vec::new(),
        bucket: key.digest,
        chain_pages: vec![PageId(1), PageId(2)],
        tail_pages: TAIL_PAGES,
        slot: StateSlotId(1),
        prefill_saved_ns: 0,
    }
}

fn expected_record_bytes(seed: u32) -> u64 {
    let key = key_for(seed);
    let header = Header::new(
        &[local_geometry()],
        IDENTITY,
        [0; 16],
        key,
        None,
        key.digest,
        TAIL_PAGES as u32,
        SystemTime::now(),
    )
    .unwrap();
    header.length_with_row()
}

fn record_directory(root: &Path, rank: usize) -> PathBuf {
    root.join(format!("rank-{rank}"))
        .join(record::directory_name(
            &IDENTITY,
            &shard_fingerprint(&local_geometry(), rank, WORLD),
        ))
}

fn disk_full_flag(root: &Path, rank: usize) -> PathBuf {
    root.join(format!("disk-full-rank-{rank}"))
}

fn fail_dir_sync_flag(root: &Path, rank: usize) -> PathBuf {
    root.join(format!("fail-dir-sync-rank-{rank}"))
}

fn say(line: &str) {
    println!("\n{PROTOCOL_PREFIX}{line}");
    let _ = std::io::stdout().flush();
}

/// Gate that can pause one `UNLINK` frame arriving on a peer's shard link before it reaches
/// `shard::serve`, proving rank zero waits for peer cleanup completion before reporting failure.
#[derive(Default)]
struct UnlinkGate {
    arm_next: AtomicBool,
    released: Mutex<bool>,
    changed: Condvar,
}

impl UnlinkGate {
    fn arm(&self) {
        *self.released.lock().unwrap() = false;
        self.arm_next.store(true, Ordering::Release);
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.changed.notify_all();
    }

    fn maybe_hold(&self) {
        if self.arm_next.swap(false, Ordering::AcqRel) {
            say("unlink-held");
            let mut released = self.released.lock().unwrap();
            while !*released {
                released = self.changed.wait(released).unwrap();
            }
        }
    }
}

/// Wraps a peer's TCP connection in a loopback frame relay that can pause an `UNLINK` frame when
/// `gate` is armed while forwarding all other frames immediately.
fn wrap_with_unlink_gate(remote: TcpStream, gate: Arc<UnlinkGate>) -> TcpStream {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let local_addr = listener.local_addr().unwrap();
    let mut to_peer = TcpStream::connect(local_addr).unwrap();
    let (peer_end, _) = listener.accept().unwrap();
    let _ = remote.set_nodelay(true);
    let _ = to_peer.set_nodelay(true);

    let mut from_peer = to_peer.try_clone().unwrap();
    let mut to_rank0 = remote.try_clone().unwrap();
    thread::spawn(move || {
        let _ = std::io::copy(&mut from_peer, &mut to_rank0);
        let _ = to_rank0.shutdown(std::net::Shutdown::Both);
    });

    let mut from_rank0 = remote;
    thread::spawn(move || {
        let mut header = [0u8; 5];
        while from_rank0.read_exact(&mut header).is_ok() {
            let tag = header[0];
            let len = u32::from_le_bytes(header[1..5].try_into().unwrap()) as usize;
            let mut payload = vec![0u8; len];
            if from_rank0.read_exact(&mut payload).is_err() {
                break;
            }
            if tag == SHARD_UNLINK_TAG {
                gate.maybe_hold();
            }
            if to_peer.write_all(&header).is_err() || to_peer.write_all(&payload).is_err() {
                break;
            }
        }
        let _ = to_peer.shutdown(std::net::Shutdown::Both);
    });

    peer_end
}

/// Wraps [`SimulatedGpu`] so the test harness can hold an outbound GPU-to-host copy until the
/// other ranks have committed their record files on disk, then release it as either success
/// (to trigger a downstream disk fault) or copy failure.
struct ControlledCopier {
    inner: SharedCopier,
    layout: Layout,
    rank: usize,
    mode: Arc<AtomicU8>,
    held: Vec<Reply>,
}

impl PageCopier for ControlledCopier {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn submit(&mut self, job: Job) -> Result<()> {
        let is_out = job.direction == Direction::Out;
        let mut inner = self.inner.lock().unwrap();
        inner.submit(job)?;
        if is_out && self.mode.load(Ordering::Acquire) == MODE_HOLD {
            // Only one checkpoint store is in flight at a time in this harness, and SimulatedGpu
            // completes synchronously inside submit.
            inner.poll(&mut self.held);
            assert!(
                !self.held.is_empty(),
                "expected synchronous SimulatedGpu reply to hold on rank {}",
                self.rank
            );
            say("copy-held");
        }
        Ok(())
    }

    fn poll(&mut self, replies: &mut Vec<Reply>) {
        if !self.held.is_empty() {
            match self.mode.load(Ordering::Acquire) {
                MODE_RELEASE_OK => {
                    self.mode.store(MODE_NORMAL, Ordering::Release);
                    replies.append(&mut self.held);
                }
                MODE_RELEASE_FAIL => {
                    self.mode.store(MODE_NORMAL, Ordering::Release);
                    for mut reply in self.held.drain(..) {
                        reply.result = Err(Error::new(format!(
                            "injected copy failure on rank {}",
                            self.rank
                        )));
                        replies.push(reply);
                    }
                }
                _ => return,
            }
        }
        self.inner.lock().unwrap().poll(replies);
    }

    fn in_flight(&self) -> usize {
        self.inner.lock().unwrap().in_flight() + self.held.len()
    }

    fn close(&mut self) -> Result<()> {
        self.inner.lock().unwrap().close()
    }
}

struct RankCopierFactory {
    rank: usize,
    mode: Arc<AtomicU8>,
    memory: Mutex<Option<GpuMemory>>,
}

impl RankCopierFactory {
    fn new(rank: usize, mode: Arc<AtomicU8>) -> Self {
        Self {
            rank,
            mode,
            memory: Mutex::new(None),
        }
    }

    fn build(&self, geometry: Vec<CacheGeometry>) -> Result<SharedCopier> {
        let layout = Layout::new(&geometry)?;
        let (inner, memory) = SimulatedGpu::shared_mapped(&geometry)?;
        for page in 1..=2u32 {
            memory.pages.lock().unwrap().insert(
                page,
                vec![page_fill_byte(self.rank, page); PAGE_BYTES as usize],
            );
        }
        memory
            .rows
            .lock()
            .unwrap()
            .insert(1, vec![row_fill_byte(self.rank); ROW_BYTES as usize]);
        *self.memory.lock().unwrap() = Some(memory);
        Ok(Arc::new(Mutex::new(ControlledCopier {
            inner,
            layout,
            rank: self.rank,
            mode: self.mode.clone(),
            held: Vec::new(),
        })))
    }

    fn verify_restored(&self) -> bool {
        let guard = self.memory.lock().unwrap();
        let Some(memory) = guard.as_ref() else {
            return false;
        };
        let pages = memory.pages.lock().unwrap();
        let rows = memory.rows.lock().unwrap();
        pages
            .get(&3)
            .is_some_and(|p| *p == vec![page_fill_byte(self.rank, 1); PAGE_BYTES as usize])
            && pages
                .get(&4)
                .is_some_and(|p| *p == vec![page_fill_byte(self.rank, 2); PAGE_BYTES as usize])
            && rows
                .get(&2)
                .is_some_and(|r| *r == vec![row_fill_byte(self.rank); ROW_BYTES as usize])
    }
}

impl CopierFactory for RankCopierFactory {
    fn mapped(
        &self,
        _contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        _pool: &flare_selene::slab::SlabPool,
    ) -> Result<SharedCopier> {
        self.build(geometry)
    }

    fn unmapped(
        &self,
        _contexts: &[(usize, i32)],
        _geometry: Vec<CacheGeometry>,
    ) -> Result<Box<dyn PageCopier>> {
        panic!("sharded disk test has no manager pool")
    }
}

fn spawn_command_reader(
    mode: Arc<AtomicU8>,
    unlink_gate: Option<Arc<UnlinkGate>>,
) -> Receiver<String> {
    let (tx, rx) = channel();
    thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(|l| l.ok()) {
            match line.as_str() {
                "arm-hold" => {
                    mode.store(MODE_HOLD, Ordering::Release);
                    say("mode-ok");
                }
                "release-ok" => {
                    mode.store(MODE_RELEASE_OK, Ordering::Release);
                }
                "release-fail" => {
                    mode.store(MODE_RELEASE_FAIL, Ordering::Release);
                }
                "arm-hold-unlink" => {
                    unlink_gate
                        .as_ref()
                        .expect("unlink gate unavailable on this rank")
                        .arm();
                    say("unlink-armed");
                }
                "release-unlink" => {
                    unlink_gate
                        .as_ref()
                        .expect("unlink gate unavailable on this rank")
                        .release();
                }
                _ => {
                    if tx.send(line).is_err() {
                        return;
                    }
                }
            }
        }
        if let Some(gate) = unlink_gate {
            gate.release();
        }
        let _ = tx.send("quit".into());
    });
    rx
}

fn write_frame(stream: &mut TcpStream, bytes: &[u8]) -> Result<()> {
    let len = bytes.len() as u32;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(bytes))
        .map_err(|e| Error::new(format!("write rendezvous frame: {e}")))
}

fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len = [0u8; 4];
    stream
        .read_exact(&mut len)
        .map_err(|e| Error::new(format!("read rendezvous length: {e}")))?;
    let mut buf = vec![0u8; u32::from_le_bytes(len) as usize];
    stream
        .read_exact(&mut buf)
        .map_err(|e| Error::new(format!("read rendezvous payload: {e}")))?;
    Ok(buf)
}

fn prepare_shared(root: &Path, rank: usize) -> Arc<offload::Shared> {
    let options = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(root.join(format!("rank-{rank}"))),
        disk_limit: Some(1 << 20),
        ..Default::default()
    };
    let preparation = offload::prepare_with_inputs(
        &options,
        IDENTITY,
        vec![local_geometry()],
        vec![(rank, 0)],
        PrepareInputs {
            max_active: 8,
            input_staging: 0,
            shard: Some((rank, WORLD)),
            integrated: false,
            max_sequence_pages: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    match &preparation {
        Preparation::Store(_) => {}
        Preparation::None(reason) => panic!("rank {rank} did not prepare a disk store: {reason}"),
    }
    preparation.into_shared().unwrap()
}

fn prepare_rank(root: &Path, rank: usize) -> offload::Prepared {
    prepare_shared(root, rank).take().unwrap()
}

fn accept_peers(listener: &TcpListener) -> Vec<(TcpStream, SocketAddr, SocketAddr)> {
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut slots: Vec<Option<(TcpStream, SocketAddr, SocketAddr)>> =
        (1..WORLD).map(|_| None).collect();
    while slots.iter().any(Option::is_none) {
        assert!(Instant::now() < deadline, "timed out accepting peer ranks");
        match listener.accept() {
            Ok((mut stream, remote)) => {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                let local = stream.local_addr().unwrap();
                let mut rank_bytes = [0u8; 4];
                stream.read_exact(&mut rank_bytes).unwrap();
                stream.set_read_timeout(None).unwrap();
                let rank = u32::from_le_bytes(rank_bytes) as usize;
                assert!((1..WORLD).contains(&rank), "unexpected peer rank {rank}");
                assert!(slots[rank - 1].is_none(), "duplicate peer rank {rank}");
                slots[rank - 1] = Some((stream, remote, local));
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(error) => panic!("accept peer failed: {error}"),
        }
    }
    slots.into_iter().map(Option::unwrap).collect()
}

fn poll_next_event(store: &mut dyn HostStore, queue: &mut VecDeque<StoreEvent>) -> StoreEvent {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(event) = queue.pop_front() {
            return event;
        }
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        queue.extend(events);
        if let Some(event) = queue.pop_front() {
            return event;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for store event"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn run_rank_zero(mode_name: &str, root: &Path) {
    let mode = Arc::new(AtomicU8::new(MODE_NORMAL));
    let factory = RankCopierFactory::new(0, mode.clone());
    let commands = spawn_command_reader(mode, None);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    say(&format!("rendezvous {port}"));

    let mut peers = accept_peers(&listener);
    let mut store: Box<dyn HostStore> = match mode_name {
        "offload" => {
            let shared = prepare_shared(root, 0);
            let addresses: Vec<(SocketAddr, SocketAddr)> = peers
                .iter()
                .map(|(_, remote, local)| (*remote, *local))
                .collect();
            join_rank_zero(Some(&shared), &addresses, |offers| {
                let mut replies = vec![Vec::new(); WORLD];
                for (index, (stream, _, _)) in peers.iter_mut().enumerate() {
                    replies[index + 1] = read_frame(stream)?;
                }
                for (index, (stream, _, _)) in peers.iter_mut().enumerate() {
                    write_frame(stream, &offers[index + 1])?;
                    for reply in &replies[1..] {
                        write_frame(stream, reply)?;
                    }
                }
                Ok(replies)
            })
            .unwrap();
            drop(peers);
            offload::open(shared.take().unwrap(), &factory).unwrap()
        }
        "disk_fault" => {
            let mut prepared = prepare_rank(root, 0);
            let transfers = factory.build(prepared.geometry.clone()).unwrap();
            let disk = DiskThread::start_with_faults(
                "flare-offload-disk",
                Faults {
                    disk_full: Some(disk_full_flag(root, 0)),
                    fail_dir_sync: Some(fail_dir_sync_flag(root, 0)),
                    ..Faults::default()
                },
            )
            .unwrap();
            let links: Vec<Link> = peers
                .into_iter()
                .map(|(stream, _, _)| Link::new(stream).unwrap())
                .collect();
            let transport = Sharded::new(
                Staged::new(prepared.memory_pool.take(), transfers, disk),
                links,
            )
            .unwrap();
            let store = DiskStore::new(
                prepared.directory_lock.take().unwrap(),
                prepared.identity,
                prepared.fingerprint,
                prepared.resolved.disk_limit,
                prepared.geometry,
                prepared.scanned,
                Box::new(transport),
            )
            .unwrap();
            Box::new(store)
        }
        other => panic!("unknown test mode {other}"),
    };

    let all_dirs: Vec<PathBuf> = (0..WORLD)
        .map(|rank| record_directory(root, rank))
        .collect();
    let mut pending_events = VecDeque::new();
    say("ready");
    for line in commands {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["wait-backoff"] => {
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut events = Vec::new();
                while store.stats().disk_write_backoff {
                    assert!(
                        Instant::now() < deadline,
                        "disk_write_backoff did not clear within 5s"
                    );
                    store.poll(&mut events).unwrap();
                    pending_events.extend(events.drain(..));
                    if store.stats().disk_write_backoff {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                say("backoff-cleared");
            }
            ["store", id, seed] => {
                let id: u64 = id.parse().unwrap();
                let seed: u32 = seed.parse().unwrap();
                let checkpoint = checkpoint_for(id, seed);
                assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
                match poll_next_event(store.as_mut(), &mut pending_events) {
                    StoreEvent::Stored {
                        checkpoint: reported_id,
                        result: Ok(bytes),
                        ..
                    } => {
                        assert_eq!(reported_id, CheckpointId::new(id));
                        say(&format!("stored ok {id} {bytes}"));
                    }
                    StoreEvent::Stored {
                        checkpoint: reported_id,
                        result: Err(error),
                        ..
                    } => {
                        assert_eq!(reported_id, CheckpointId::new(id));
                        // Scan every rank directory synchronously before reporting failure to the
                        // parent harness, eliminating any cross-pipe timing window.
                        assert_no_record_or_temp_files(&all_dirs);
                        say(&format!("stored err {id} {error}"));
                    }
                    StoreEvent::Deferred {
                        checkpoint: reported_id,
                        reason,
                    } => {
                        assert_eq!(reported_id, CheckpointId::new(id));
                        assert_no_record_or_temp_files(&all_dirs);
                        let tag = match reason {
                            StoreReason::Budget => "budget",
                            other => panic!("unexpected deferred reason {other:?}"),
                        };
                        say(&format!("stored deferred {id} {tag}"));
                    }
                    other => panic!("unexpected store event: {other:?}"),
                }
            }
            ["lookup", seed] => {
                let seed: u32 = seed.parse().unwrap();
                let history = history_for(seed);
                if store.lookup(&history, 0, u64::MAX).is_some() {
                    say("lookup hit");
                } else {
                    say("lookup miss");
                }
            }
            ["fetch", seed] => {
                let seed: u32 = seed.parse().unwrap();
                let history = history_for(seed);
                let key = key_for(seed);
                let hit = store
                    .lookup(&history, 0, u64::MAX)
                    .expect("expected stored record for fetch");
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
                match poll_next_event(store.as_mut(), &mut pending_events) {
                    StoreEvent::Fetched {
                        result: Ok(bytes), ..
                    } => say(&format!("fetched ok {bytes}")),
                    StoreEvent::Fetched {
                        result: Err(error), ..
                    } => say(&format!("fetched err {error}")),
                    other => panic!("unexpected fetch event: {other:?}"),
                }
            }
            ["verify"] => {
                say(if factory.verify_restored() {
                    "verify ok"
                } else {
                    "verify bad"
                });
            }
            ["quit"] => break,
            _ => panic!("unknown rank0 command: {line:?}"),
        }
    }

    match store.close() {
        Ok(()) => say("closed ok"),
        Err(error) => say(&format!("closed err {error}")),
    }
}

fn run_peer(mode_name: &str, rank: usize, root: &Path, rendezvous: &str) {
    let mode = Arc::new(AtomicU8::new(MODE_NORMAL));
    let factory = RankCopierFactory::new(rank, mode.clone());
    let unlink_gate = (mode_name == "disk_fault").then(|| Arc::new(UnlinkGate::default()));
    let commands = spawn_command_reader(mode, unlink_gate.clone());

    let mut stream = TcpStream::connect(rendezvous).unwrap();
    stream.write_all(&(rank as u32).to_le_bytes()).unwrap();

    enum PeerHandle {
        Service(Box<flare_selene::offload::sharded::Service>),
        Thread(thread::JoinHandle<Result<()>>),
    }

    let handle = match mode_name {
        "offload" => {
            let shared = prepare_shared(root, rank);
            let service = join_peer(Some(&shared), rank, &factory, |record| {
                write_frame(&mut stream, record)?;
                let mut records = Vec::with_capacity(WORLD);
                for _ in 0..WORLD {
                    records.push(read_frame(&mut stream)?);
                }
                Ok(records)
            })
            .unwrap()
            .unwrap();
            drop(stream);
            PeerHandle::Service(Box::new(service))
        }
        "disk_fault" => {
            let mut prepared = prepare_rank(root, rank);
            let transfers = factory.build(prepared.geometry.clone()).unwrap();
            let disk = DiskThread::start_with_faults(
                "flare-offload-disk",
                Faults {
                    disk_full: Some(disk_full_flag(root, rank)),
                    fail_dir_sync: Some(fail_dir_sync_flag(root, rank)),
                    ..Faults::default()
                },
            )
            .unwrap();
            let link_stream = wrap_with_unlink_gate(stream, unlink_gate.unwrap());
            let peer = Peer {
                staged: Staged::new(prepared.memory_pool.take(), transfers, disk),
                directory: prepared.resolved.directory.clone().unwrap(),
                fingerprint: prepared.fingerprint,
                geometry: prepared.geometry,
                link: Link::new(link_stream).unwrap(),
                _lock: prepared.directory_lock.take().unwrap(),
            };
            let thread = thread::spawn(move || serve(peer));
            PeerHandle::Thread(thread)
        }
        other => panic!("unknown test mode {other}"),
    };

    say("ready");
    for line in commands {
        match line.as_str() {
            "verify" => {
                say(if factory.verify_restored() {
                    "verify ok"
                } else {
                    "verify bad"
                });
            }
            "quit" => break,
            other => panic!("unknown peer command: {other:?}"),
        }
    }

    let outcome = match handle {
        PeerHandle::Service(service) => service.join(),
        PeerHandle::Thread(thread) => thread.join().unwrap(),
    };
    match outcome {
        Ok(()) => say("closed ok"),
        Err(error) => say(&format!("closed err {error}")),
    }
}

/// Entry point executed inside each spawned OS rank process.
#[test]
fn rank_worker_process() {
    let Ok(role) = std::env::var(ENV_ROLE) else {
        return;
    };
    let mode = std::env::var(ENV_MODE).expect("missing test mode");
    let root = PathBuf::from(std::env::var(ENV_ROOT).expect("missing root directory"));
    match role.as_str() {
        "rank0" => run_rank_zero(&mode, &root),
        "peer" => {
            let rank: usize = std::env::var(ENV_RANK)
                .expect("missing peer rank")
                .parse()
                .unwrap();
            let rendezvous = std::env::var(ENV_RENDEZVOUS).expect("missing rendezvous address");
            run_peer(&mode, rank, &root, &rendezvous);
        }
        other => panic!("unknown worker role {other}"),
    }
}

struct RankProcess {
    name: String,
    child: Child,
    input: ChildStdin,
    lines: Receiver<String>,
}

impl RankProcess {
    fn spawn(name: String, envs: &[(&str, &str)]) -> Self {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "rank_worker_process", "--nocapture"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        for (key, value) in envs {
            command.env(key, value);
        }
        let mut child = command.spawn().expect("spawn rank worker process");
        let input = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(|l| l.ok()) {
                if let Some((_, payload)) = line.split_once(PROTOCOL_PREFIX)
                    && tx.send(payload.to_owned()).is_err()
                {
                    return;
                }
            }
        });
        Self {
            name,
            child,
            input,
            lines,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.input, "{line}").unwrap();
        self.input.flush().unwrap();
    }

    fn expect(&mut self, prefix: &str, timeout: Duration) -> String {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) if line.starts_with(prefix) => return line,
                Ok(line) => seen.push(line),
                Err(RecvTimeoutError::Timeout) => {
                    panic!(
                        "{} did not print `{prefix}` within {timeout:?} (saw {seen:?})",
                        self.name
                    );
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!(
                        "{} exited before printing `{prefix}` (saw {seen:?})",
                        self.name
                    );
                }
            }
        }
    }

    fn assert_no_output(&mut self, prefix: &str, wait: Duration) {
        let deadline = Instant::now() + wait;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            match self.lines.recv_timeout(left) {
                Ok(line) if line.starts_with(prefix) => {
                    panic!("{} unexpectedly printed `{line}` before release", self.name);
                }
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => return,
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("{} exited unexpectedly", self.name);
                }
            }
        }
    }

    fn wait_success(&mut self) {
        let status = self.child.wait().unwrap();
        assert!(status.success(), "{} exited with {status}", self.name);
    }
}

impl Drop for RankProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct RootGuard(PathBuf);

impl Drop for RootGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ShardedCluster {
    rank0: RankProcess,
    peers: Vec<RankProcess>,
    dirs: Vec<PathBuf>,
    root: RootGuard,
}

impl ShardedCluster {
    fn start(mode: &str, name: &str) -> Option<Self> {
        let root = RootGuard(test_directory("sharded", name)?);
        let root_str = root.0.to_str().unwrap().to_owned();
        let mut rank0 = RankProcess::spawn(
            "rank 0".into(),
            &[(ENV_ROLE, "rank0"), (ENV_MODE, mode), (ENV_ROOT, &root_str)],
        );
        let line = rank0.expect("rendezvous ", Duration::from_secs(20));
        let port = &line["rendezvous ".len()..];
        let rendezvous = format!("127.0.0.1:{port}");
        let mut peers = Vec::with_capacity(WORLD - 1);
        for rank in 1..WORLD {
            let rank_str = rank.to_string();
            peers.push(RankProcess::spawn(
                format!("rank {rank}"),
                &[
                    (ENV_ROLE, "peer"),
                    (ENV_MODE, mode),
                    (ENV_RANK, &rank_str),
                    (ENV_ROOT, &root_str),
                    (ENV_RENDEZVOUS, &rendezvous),
                ],
            ));
        }
        rank0.expect("ready", Duration::from_secs(20));
        for peer in &mut peers {
            peer.expect("ready", Duration::from_secs(20));
        }
        let dirs = (0..WORLD)
            .map(|rank| record_directory(&root.0, rank))
            .collect();
        Some(Self {
            rank0,
            peers,
            dirs,
            root,
        })
    }

    fn rank_mut(&mut self, rank: usize) -> &mut RankProcess {
        if rank == 0 {
            &mut self.rank0
        } else {
            &mut self.peers[rank - 1]
        }
    }

    fn shutdown(mut self) {
        self.rank0.send("quit");
        for peer in &mut self.peers {
            peer.send("quit");
        }
        self.rank0.expect("closed ok", Duration::from_secs(20));
        for peer in &mut self.peers {
            peer.expect("closed ok", Duration::from_secs(20));
        }
        self.rank0.wait_success();
        for peer in &mut self.peers {
            peer.wait_success();
        }
    }
}

fn wait_for_record_file(path: &Path, expected_bytes: u64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if let Ok(meta) = fs::metadata(path)
            && meta.is_file()
            && meta.len() == expected_bytes
        {
            return;
        }
        thread::sleep(Duration::from_millis(2));
    }
    panic!(
        "timed out waiting for record file {} ({expected_bytes} bytes)",
        path.display()
    );
}

fn assert_no_record_or_temp_files(dirs: &[PathBuf]) {
    for dir in dirs {
        let leftover: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .filter_map(|entry| {
                let name = entry.ok()?.file_name().into_string().ok()?;
                (name.ends_with(".ckpt") || name.ends_with(".tmp")).then_some(name)
            })
            .collect();
        assert!(
            leftover.is_empty(),
            "leftover record or temporary files in {}: {leftover:?}",
            dir.display()
        );
    }
}

fn assert_healthy_store_and_fetch(cluster: &mut ShardedCluster, id: u64, seed: u32) {
    let file = record::file_name(&key_for(seed));
    let expected_bytes = expected_record_bytes(seed);
    cluster.rank0.send(&format!("store {id} {seed}"));
    cluster
        .rank0
        .expect(&format!("stored ok {id} "), Duration::from_secs(20));
    for dir in &cluster.dirs {
        let path = dir.join(&file);
        assert!(path.is_file(), "missing committed file {}", path.display());
        assert_eq!(fs::metadata(&path).unwrap().len(), expected_bytes);
    }
    cluster.rank0.send(&format!("fetch {seed}"));
    cluster.rank0.expect("fetched ok ", Duration::from_secs(20));
    for rank in 0..WORLD {
        cluster.rank_mut(rank).send("verify");
        cluster
            .rank_mut(rank)
            .expect("verify ok", Duration::from_secs(20));
    }
}

#[test]
fn partial_store_failure_unlinks_other_ranks_files_across_rank_processes() {
    let Some(mut cluster) = ShardedCluster::start("offload", "partial-failure-offload") else {
        return;
    };

    // Case 1: peer rank 2 fails its store while rank 0 and peer rank 1 write real record files.
    // Rank 0 must unlink both its own file and rank 1's file before reporting the failure.
    let seed1 = 11;
    let file1 = record::file_name(&key_for(seed1));
    let expected1 = expected_record_bytes(seed1);
    cluster.rank_mut(2).send("arm-hold");
    cluster
        .rank_mut(2)
        .expect("mode-ok", Duration::from_secs(10));
    cluster.rank0.send(&format!("store 1 {seed1}"));
    cluster
        .rank_mut(2)
        .expect("copy-held", Duration::from_secs(20));

    wait_for_record_file(&cluster.dirs[0].join(&file1), expected1);
    wait_for_record_file(&cluster.dirs[1].join(&file1), expected1);
    assert!(!cluster.dirs[2].join(&file1).exists());
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    cluster.rank_mut(2).send("release-fail");
    let reported = cluster
        .rank0
        .expect("stored err 1 ", Duration::from_secs(20));
    assert!(reported.contains("rank 2:"), "{reported}");
    assert!(
        reported.contains("injected copy failure on rank 2"),
        "{reported}"
    );
    assert_no_record_or_temp_files(&cluster.dirs);
    cluster.rank0.send(&format!("lookup {seed1}"));
    cluster.rank0.expect("lookup miss", Duration::from_secs(10));

    // Case 2: rank 0 fails its store while peer rank 1 and peer rank 2 write real record files.
    // Rank 0 must send UNLINK to both peers and wait for them before reporting the failure.
    let seed2 = 22;
    let file2 = record::file_name(&key_for(seed2));
    let expected2 = expected_record_bytes(seed2);
    cluster.rank0.send("arm-hold");
    cluster.rank0.expect("mode-ok", Duration::from_secs(10));
    cluster.rank0.send(&format!("store 2 {seed2}"));
    cluster.rank0.expect("copy-held", Duration::from_secs(20));

    wait_for_record_file(&cluster.dirs[1].join(&file2), expected2);
    wait_for_record_file(&cluster.dirs[2].join(&file2), expected2);
    assert!(!cluster.dirs[0].join(&file2).exists());
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    cluster.rank0.send("release-fail");
    let reported = cluster
        .rank0
        .expect("stored err 2 ", Duration::from_secs(20));
    assert!(reported.contains("rank 0:"), "{reported}");
    assert!(
        reported.contains("injected copy failure on rank 0"),
        "{reported}"
    );
    assert_no_record_or_temp_files(&cluster.dirs);
    cluster.rank0.send(&format!("lookup {seed2}"));
    cluster.rank0.expect("lookup miss", Duration::from_secs(10));

    // Case 3: subsequent healthy store and restore succeed across all three rank processes.
    assert_healthy_store_and_fetch(&mut cluster, 3, 33);
    cluster.shutdown();
}

#[test]
fn disk_fault_partial_store_unlinks_other_ranks_files_across_rank_processes() {
    let Some(mut cluster) = ShardedCluster::start("disk_fault", "partial-failure-disk-faults")
    else {
        return;
    };

    // Case 1: peer rank 2 hits ENOSPC in DiskThread while rank 0 and peer rank 1 commit files.
    // Holding peer rank 1's cleanup UNLINK deterministically proves rank 0 waits for peer cleanup
    // before reporting Deferred with StoreReason::Budget.
    let seed1 = 41;
    let file1 = record::file_name(&key_for(seed1));
    let expected1 = expected_record_bytes(seed1);
    let enospc_flag = disk_full_flag(&cluster.root.0, 2);
    fs::write(&enospc_flag, b"full").unwrap();
    cluster.rank_mut(1).send("arm-hold-unlink");
    cluster
        .rank_mut(1)
        .expect("unlink-armed", Duration::from_secs(10));
    cluster.rank_mut(2).send("arm-hold");
    cluster
        .rank_mut(2)
        .expect("mode-ok", Duration::from_secs(10));
    cluster.rank0.send(&format!("store 1 {seed1}"));
    cluster
        .rank_mut(2)
        .expect("copy-held", Duration::from_secs(20));

    wait_for_record_file(&cluster.dirs[0].join(&file1), expected1);
    wait_for_record_file(&cluster.dirs[1].join(&file1), expected1);
    assert!(!cluster.dirs[2].join(&file1).exists());
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    cluster.rank_mut(2).send("release-ok");
    cluster
        .rank_mut(1)
        .expect("unlink-held", Duration::from_secs(20));
    assert!(
        cluster.dirs[1].join(&file1).is_file(),
        "peer rank 1 file vanished before its UNLINK was released"
    );
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    cluster.rank_mut(1).send("release-unlink");
    cluster
        .rank0
        .expect("stored deferred 1 budget", Duration::from_secs(20));
    assert_no_record_or_temp_files(&cluster.dirs);
    cluster.rank0.send(&format!("lookup {seed1}"));
    cluster.rank0.expect("lookup miss", Duration::from_secs(10));
    fs::remove_file(&enospc_flag).unwrap();
    cluster.rank0.send("wait-backoff");
    cluster.rank0.expect("backoff-cleared", Duration::from_secs(10));

    // Case 2: peer rank 1 hits a post-rename directory-sync failure reported as a store error
    // while rank 0 and peer rank 2 commit files. Rank 0 must unlink rank 0's and rank 2's files.
    let seed2 = 42;
    let file2 = record::file_name(&key_for(seed2));
    let expected2 = expected_record_bytes(seed2);
    let sync_flag = fail_dir_sync_flag(&cluster.root.0, 1);
    fs::write(&sync_flag, b"fail").unwrap();
    cluster.rank_mut(1).send("arm-hold");
    cluster
        .rank_mut(1)
        .expect("mode-ok", Duration::from_secs(10));
    cluster.rank0.send(&format!("store 2 {seed2}"));
    cluster
        .rank_mut(1)
        .expect("copy-held", Duration::from_secs(20));

    wait_for_record_file(&cluster.dirs[0].join(&file2), expected2);
    wait_for_record_file(&cluster.dirs[2].join(&file2), expected2);
    assert!(!cluster.dirs[1].join(&file2).exists());
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    cluster.rank_mut(1).send("release-ok");
    let reported = cluster
        .rank0
        .expect("stored err 2 ", Duration::from_secs(20));
    assert!(reported.contains("rank 1:"), "{reported}");
    assert!(
        reported.contains("injected directory sync failure"),
        "{reported}"
    );
    assert_no_record_or_temp_files(&cluster.dirs);
    cluster.rank0.send(&format!("lookup {seed2}"));
    cluster.rank0.expect("lookup miss", Duration::from_secs(10));
    fs::remove_file(&sync_flag).unwrap();

    // Case 3: rank 0 hits ENOSPC in DiskThread while peer rank 1 and peer rank 2 commit files.
    // Holding both peers' cleanup UNLINK frames proves rank 0 waits for both peers to unlink
    // on disk before reporting Deferred with StoreReason::Budget.
    let seed3 = 43;
    let file3 = record::file_name(&key_for(seed3));
    let expected3 = expected_record_bytes(seed3);
    let rank0_enospc = disk_full_flag(&cluster.root.0, 0);
    fs::write(&rank0_enospc, b"full").unwrap();
    for rank in [1, 2] {
        cluster.rank_mut(rank).send("arm-hold-unlink");
        cluster
            .rank_mut(rank)
            .expect("unlink-armed", Duration::from_secs(10));
    }
    cluster.rank0.send("arm-hold");
    cluster.rank0.expect("mode-ok", Duration::from_secs(10));
    cluster.rank0.send(&format!("store 3 {seed3}"));
    cluster.rank0.expect("copy-held", Duration::from_secs(20));

    wait_for_record_file(&cluster.dirs[1].join(&file3), expected3);
    wait_for_record_file(&cluster.dirs[2].join(&file3), expected3);
    assert!(!cluster.dirs[0].join(&file3).exists());
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    cluster.rank0.send("release-ok");
    for rank in [1, 2] {
        cluster
            .rank_mut(rank)
            .expect("unlink-held", Duration::from_secs(20));
        assert!(
            cluster.dirs[rank].join(&file3).is_file(),
            "peer rank {rank} file vanished before its UNLINK was released"
        );
    }
    cluster
        .rank0
        .assert_no_output("stored ", Duration::from_millis(50));

    for rank in [1, 2] {
        cluster.rank_mut(rank).send("release-unlink");
    }
    cluster
        .rank0
        .expect("stored deferred 3 budget", Duration::from_secs(20));
    assert_no_record_or_temp_files(&cluster.dirs);
    cluster.rank0.send(&format!("lookup {seed3}"));
    cluster.rank0.expect("lookup miss", Duration::from_secs(10));
    fs::remove_file(&rank0_enospc).unwrap();
    cluster.rank0.send("wait-backoff");
    cluster.rank0.expect("backoff-cleared", Duration::from_secs(10));

    // Case 4: once disk faults are cleared, storing and restoring works cleanly across all ranks.
    assert_healthy_store_and_fetch(&mut cluster, 4, 44);
    cluster.shutdown();
}
