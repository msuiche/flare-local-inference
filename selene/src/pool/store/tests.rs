/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::sync::{Arc, Condvar, Mutex};

use super::*;
use crate::{
    CheckpointId, Layout, PageId, Retirement, Retiring, StateSlotId,
    levels::Ranking,
    pool::{
        Answer,
        shared::{FetchFailure, PutRefusal, PutSource},
    },
    testing::{TestHistory, geometry},
};

const PT: u64 = 16;

fn layout() -> Layout {
    Layout::new(&[geometry(PT, &[("k", 4096)], 4096)]).unwrap()
}

fn history() -> TestHistory {
    let mut history = TestHistory::new([7; 32]);
    history
        .append(&(0..2000).collect::<Vec<u32>>(), &[])
        .unwrap();
    history
}

fn identity() -> Identity {
    Identity {
        model: [7; 32],
        layout: [1; 16],
    }
}

// ---- fakes ----

#[derive(Default)]
struct LocalState {
    hit: Option<HostHit>,
    fetches: Vec<(HostHit, InboundTicket)>,
    events: Vec<StoreEvent>,
    reject_fetch: bool,
    fetch_busy: bool,
    pinned: Vec<(Tier, PrefixKey)>,
    refuse_pin: Option<ExportRefusal>,
    announced: bool,
    /// What the last local tier offers for a move, coldest first.
    retiring: Vec<Retiring>,
    ancestors: Vec<Retiring>,
    /// How each offered record's move ended, in order.
    retired: Vec<(PrefixKey, Retirement)>,
    spill: Option<bool>,
    /// Keys the local tiers were asked to copy, and the answer given.
    stored: Vec<PrefixKey>,
    store_outcome: Option<StoreOutcome>,
    copies_in_flight: usize,
    /// Records a shutdown drain finds resident and never sees retire.
    drain_records: Option<usize>,
    /// Opt-in decrement of `drain_records` inside `retired` for end-to-end drain tests.
    decrement_drain_on_retire: bool,
    /// Retained clean L1 records that stay in `memory_records` without blocking drain.
    clean_records: usize,
    /// Offered slices passed to `retired`, in order.
    retired_offered: Vec<(PrefixKey, Retirement, Vec<PrefixKey>)>,
    /// Pool spill policies pushed through `set_pool_spill_policy`.
    policy_updates: Vec<Option<crate::PoolSpillPolicy>>,
    /// GPU evictions forwarded from `PooledStore::evicted`.
    evicted: Vec<(PrefixKey, Option<PrefixKey>)>,
    /// Count of `evictions_lost` notices forwarded to the local store.
    evictions_lost: usize,
}

#[derive(Clone, Default)]
struct FakeLocal(Arc<Mutex<LocalState>>);

impl HostStore for FakeLocal {
    fn lookup(&mut self, _: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        self.0
            .lock()
            .unwrap()
            .hit
            .clone()
            .filter(|hit| hit.resident_tokens == resident && hit.consumed_tokens < before)
    }
    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        let mut state = self.0.lock().unwrap();
        state.stored.push(checkpoint.key);
        Ok(state.store_outcome.unwrap_or(StoreOutcome::Queued))
    }

    fn can_fetch(&self, _: &HostHit) -> bool {
        !self.0.lock().unwrap().fetch_busy
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        let mut state = self.0.lock().unwrap();
        if state.reject_fetch {
            return Err("rejected".into());
        }
        state.fetches.push((hit, ticket));
        Ok(())
    }
    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        events.append(&mut self.0.lock().unwrap().events);
        Ok(())
    }
    fn stats(&self) -> StoreStats {
        let state = self.0.lock().unwrap();
        StoreStats {
            outbound_in_flight: state.copies_in_flight,
            memory_records: state.drain_records.unwrap_or(0) + state.clean_records,
            ..StoreStats::default()
        }
    }
    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        self.0
            .lock()
            .unwrap()
            .evicted
            .push((key, heir.map(|h| h.key)));
    }
    fn evictions_lost(&mut self) {
        self.0.lock().unwrap().evictions_lost += 1;
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

impl crate::store::TierStore for FakeLocal {
    fn begin_pool_drain(&mut self) -> Option<(usize, u64)> {
        self.0
            .lock()
            .unwrap()
            .drain_records
            .map(|records| (records, 0))
    }
    fn pending_pool_drain(&self) -> usize {
        self.0.lock().unwrap().drain_records.unwrap_or(0)
    }
    fn announce_to(&mut self, _: Announcer) {
        self.0.lock().unwrap().announced = true;
    }
    fn pin_export(
        &mut self,
        tier: Tier,
        key: PrefixKey,
        _: u64,
        _: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        let mut state = self.0.lock().unwrap();
        state.pinned.push((tier, key));
        match state.refuse_pin {
            Some(reason) => Err(reason),
            None => Ok(Box::new(NoPin(key))),
        }
    }
    fn set_spill(&mut self, enabled: bool) {
        self.0.lock().unwrap().spill = Some(enabled);
    }
    fn set_pool_spill_policy(&mut self, policy: Option<crate::PoolSpillPolicy>) {
        self.0.lock().unwrap().policy_updates.push(policy);
    }
    fn retirement_predecessor(&self, key: PrefixKey, _candidates: bool) -> Option<Retiring> {
        self.0
            .lock()
            .unwrap()
            .ancestors
            .iter()
            .find(|r| r.key == key)
            .cloned()
    }
    fn take_retiring(&mut self) -> Vec<Retiring> {
        std::mem::take(&mut self.0.lock().unwrap().retiring)
    }
    fn retired(&mut self, key: PrefixKey, _: Tier, how: Retirement, offered: &[Retiring]) {
        let mut state = self.0.lock().unwrap();
        state.retired.push((key, how));
        let keys = offered.iter().map(|r| r.key).collect();
        state.retired_offered.push((key, how, keys));
        if state.decrement_drain_on_retire
            && let Some(left) = &mut state.drain_records
        {
            *left = left.saturating_sub(1);
        }
    }
}

struct NoPin(PrefixKey);
impl HostPin for NoPin {
    fn chain(&self) -> &crate::pool::HostChain {
        // The chain a put asks the pin for: a single record of 10 pages.
        static CHAIN: std::sync::OnceLock<crate::pool::HostChain> = std::sync::OnceLock::new();
        CHAIN.get_or_init(|| crate::pool::HostChain {
            records: vec![crate::pool::HostRecord {
                key: self.0,
                first_page: 0,
                pages: 10,
                row: true,
            }],
            total_pages: 10,
            row: true,
        })
    }
    fn read(
        &mut self,
        _: &crate::pool::HostWindow,
        _: &mut [u8],
    ) -> Result<crate::pool::Checksums> {
        unreachable!()
    }
}

#[derive(Default)]
struct PoolState {
    host_pinned: Vec<ExportId>,
    refused: Vec<(ExportId, ExportRefusal)>,
    answer: Option<Arc<Answer>>,
    residents: Vec<u64>,
    fetches: Vec<PoolFetch>,
    reject: bool,
    events: Vec<PoolEvent>,
    saved: Vec<IndexEntry>,
    evicted: Vec<(PrefixKey, Tier, Option<IndexEntry>)>,
    lost: usize,
    ready: bool,
    /// Puts accepted, by id; the test ends them with a [`PoolEvent::Put`].
    puts: Vec<(u64, PutRequest)>,
    /// Refuse every put as a pool whose command queue is full does.
    put_error: bool,
    /// Complete every accepted put immediately with `Stored` for drain-loop tests.
    auto_complete_puts: bool,
    /// Number of times `PoolPort::wait_events` was invoked.
    wait_calls: usize,
    /// Optional condvar signaled when a delayed background thread pushes events.
    event_ready: Option<Arc<Condvar>>,
    /// Optional channel notified with each submitted put id for async test drivers.
    put_tx: Option<std::sync::mpsc::Sender<u64>>,
}

#[derive(Clone)]
struct FakePool(Arc<Mutex<PoolState>>, Announcer);

impl PoolPort for FakePool {
    fn begin_lookup(&self, _history: &dyn History, resident: u64) -> LookupTicket {
        let mut state = self.0.lock().unwrap();
        state.residents.push(resident);
        match state.answer.clone() {
            Some(answer) => LookupTicket::watched_at(LookupState::Ready(answer), resident, || {}),
            None => LookupTicket::watched_at(LookupState::Pending, resident, || {}),
        }
    }
    fn fetch(&mut self, fetch: PoolFetch) -> Result<u64> {
        let mut state = self.0.lock().unwrap();
        if state.reject {
            return Err("the pool is not ready".into());
        }
        state.fetches.push(fetch);
        Ok(state.fetches.len() as u64)
    }
    fn poll(&mut self, events: &mut Vec<PoolEvent>) -> Result<()> {
        events.append(&mut self.0.lock().unwrap().events);
        Ok(())
    }
    fn saved(&self, entry: IndexEntry) {
        self.0.lock().unwrap().saved.push(entry);
    }
    fn evicted(&self, key: PrefixKey, tier: Tier, heir: Option<IndexEntry>) {
        self.0.lock().unwrap().evicted.push((key, tier, heir));
    }
    fn evictions_lost(&self) {
        self.0.lock().unwrap().lost += 1;
    }
    fn put(&mut self, request: PutRequest) -> Result<u64> {
        let mut state = self.0.lock().unwrap();
        if !state.ready {
            return Err("the fake pool takes no puts".into());
        }
        if state.put_error {
            return Err("the pool's command queue is full".into());
        }
        let id = state.puts.len() as u64 + 1;
        state.puts.push((id, request));
        if state.auto_complete_puts {
            state.events.push(PoolEvent::Put {
                id,
                outcome: stored(),
            });
            if let Some(cv) = &state.event_ready {
                cv.notify_all();
            }
        }
        if let Some(tx) = &state.put_tx {
            let _ = tx.send(id);
        }
        Ok(id)
    }
    fn cancel_put(&mut self, _: u64) {}
    fn announcer(&self) -> Announcer {
        self.1.clone()
    }
    fn host_pinned(&mut self, export: ExportId, _: Box<dyn HostPin>) {
        self.0.lock().unwrap().host_pinned.push(export);
    }
    fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal) {
        self.0.lock().unwrap().refused.push((export, reason));
    }
    fn ready(&self) -> bool {
        self.0.lock().unwrap().ready
    }
    fn wait_events(&self, timeout: Duration) -> bool {
        let mut state = self.0.lock().unwrap();
        state.wait_calls += 1;
        if let Some(cv) = state.event_ready.clone() {
            if !state.events.is_empty() || timeout.is_zero() {
                return !state.events.is_empty();
            }
            let (guard, _) = cv
                .wait_timeout_while(state, timeout, |s| s.events.is_empty())
                .unwrap();
            return !guard.events.is_empty();
        }
        if state.events.is_empty() && !timeout.is_zero() {
            drop(state);
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
            return false;
        }
        !state.events.is_empty()
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct Rig {
    store: PooledStore<FakeLocal, FakePool>,
    local: FakeLocal,
    pool: Arc<Mutex<PoolState>>,
    history: TestHistory,
}

fn rig() -> Rig {
    rig_with(Ranking::for_test(
        &[
            (Level::NeighbourGpu, 10.0),
            (Level::HostDram, 10.0),
            (Level::HostNvme, 100.0),
            (Level::RemoteNvme, 200.0),
        ],
    ))
}

fn rig_with(ranking: Ranking) -> Rig {
    let local = FakeLocal::default();
    let pool = Arc::new(Mutex::new(PoolState::default()));
    let mut rig = Rig {
        store: PooledStore::new(
            local.clone(),
            FakePool(
                pool.clone(),
                Announcer::new(Arc::new(tokio::sync::Notify::new())),
            ),
            identity(),
            &layout(),
        ),
        local,
        pool,
        history: history(),
    };
    rig.store.active_rates = ranking.clone();
    rig.store.rates = ranking;
    rig
}

impl Rig {
    fn key(&self, tokens: u64) -> PrefixKey {
        self.history.key_at(tokens).unwrap()
    }

    /// A candidate whose records end at `ends`, the first starting at page `first_start`.
    fn candidate(
        &self,
        level: Level,
        source: u8,
        begin: u64,
        first_start: u64,
        ends: &[u64],
        _us: u32,
    ) -> PoolCandidate {
        let mut previous = first_start;
        let nodes: Vec<plan::ChainNode> = ends
            .iter()
            .map(|end| {
                let page = end / PT;
                let node = plan::ChainNode {
                    key: self.key(*end),
                    tail_pages: (page - previous) as usize,
                };
                previous = page;
                node
            })
            .collect();
        PoolCandidate {
            plan: plan::Candidate {
                level,
                source: SourceId(u64::from(source)),
                key: nodes.last().unwrap().key,
                begin_tokens: begin,
                skip_pages: (begin / PT - first_start) as usize,
                nodes,
            },
            source: SourceRef {
                instance: vec![source],
                session_incarnation: 1,
            },
            tier: if level == Level::HostNvme {
                Tier::Nvme
            } else {
                Tier::Dram
            },
        }
    }

    fn answer(&self, candidates: Vec<PoolCandidate>) {
        self.pool.lock().unwrap().answer = Some(Arc::new(Answer { candidates }));
    }

    fn local_hit(&self, end: u64, tier: Tier) {
        let key = self.key(end);
        self.local.0.lock().unwrap().hit = Some(HostHit {
            key,
            consumed_tokens: end,
            resident_tokens: 0,
            pages: (end / PT) as usize,
            bytes: 0,
            tier,
            pooled: false,
            estimated_seconds: 0.001,
            chain: Match {
                key,
                consumed_tokens: end,
                resident_tokens: 0,
                nodes: vec![key],
                skip_pages: 0,
                pages: (end / PT) as usize,
            },
        });
    }

    fn lookup(&mut self) -> Option<HostHit> {
        let ticket = PoolPort::begin_lookup(&self.store.pool, &self.history, 0);
        let history = self.history.clone();
        self.store.lookup_for(Some(&ticket), &history, 0, u64::MAX)
    }

    fn ticket(&self, hit: &HostHit) -> InboundTicket {
        InboundTicket {
            key: hit.key,
            pages: (0..hit.pages as u32).map(PageId).collect(),
            slot: StateSlotId(3),
        }
    }

    fn poll(&mut self) -> Vec<StoreEvent> {
        let mut events = Vec::new();
        self.store.poll(&mut events).unwrap();
        events
    }
}

fn fetched(events: &[StoreEvent]) -> Vec<(PrefixKey, bool)> {
    events
        .iter()
        .filter_map(|e| match e {
            StoreEvent::Fetched { key, result } => Some((*key, result.is_ok())),
            _ => None,
        })
        .collect()
}

fn failure(source: (SourceRef, Tier), no_headroom: bool) -> FetchFailure {
    FetchFailure {
        error: "claim refused".into(),
        source: Some(source),
        no_headroom,
    }
}

// ---- single-source restores ----

#[test]
fn only_successful_pool_restores_refine_the_level_bandwidth() {
    for success in [false, true] {
        let mut rig = rig();
        rig.answer(vec![rig.candidate(Level::HostDram, 1, 0, 0, &[800], 0)]);
        let hit = rig.lookup().unwrap();
        let ticket = rig.ticket(&hit);
        let before = rig.store.rates.clone();
        rig.store.fetch(hit, ticket).unwrap();
        assert_eq!(rig.store.rates, before);
        rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
            id: 1,
            result: if success {
                Ok(4096)
            } else {
                Err(failure(
                    (
                        SourceRef {
                            instance: vec![1],
                            session_incarnation: 1,
                        },
                        Tier::Dram,
                    ),
                    false,
                ))
            },
            excluded_wait: Duration::ZERO,
        });
        assert_eq!(fetched(&rig.poll()), [(rig.key(800), success)]);
        assert_eq!(rig.store.rates != before, success);
    }
}

#[test]
fn a_longer_pool_copy_is_the_only_source_even_when_a_local_prefix_is_closer() {
    let mut rig = rig();
    rig.local_hit(800, Tier::Dram);
    rig.answer(vec![rig.candidate(
        Level::RemoteNvme,
        2,
        0,
        0,
        &[640, 1600],
        0,
    )]);
    let hit = rig.lookup().unwrap();
    assert_eq!((hit.key, hit.pages), (rig.key(1600), 100));
    let ticket = rig.ticket(&hit);
    rig.store.fetch(hit, ticket.clone()).unwrap();
    assert!(rig.local.0.lock().unwrap().fetches.is_empty());
    let state = rig.pool.lock().unwrap();
    let fetch = &state.fetches[0];
    assert_eq!(fetch.part.pages, ticket.pages);
    assert_eq!(fetch.part.slot, Some(ticket.slot));
    assert!(fetch.part.part.row);
}

#[test]
fn a_longer_local_copy_wins_over_a_closer_pool_copy() {
    let mut rig = rig();
    rig.local_hit(1600, Tier::Nvme);
    rig.answer(vec![rig.candidate(Level::HostDram, 2, 0, 0, &[800], 0)]);
    let hit = rig.lookup().unwrap();
    let ticket = rig.ticket(&hit);
    rig.store.fetch(hit, ticket).unwrap();
    assert_eq!(rig.local.0.lock().unwrap().fetches.len(), 1);
    assert!(rig.pool.lock().unwrap().fetches.is_empty());
}

#[test]
fn a_failed_pool_source_is_not_replanned_and_reports_once_after_drain() {
    let mut rig = rig();
    rig.answer(vec![
        rig.candidate(Level::HostDram, 1, 0, 0, &[1600], 0),
        rig.candidate(Level::HostNvme, 2, 0, 0, &[1600], 0),
    ]);
    let hit = rig.lookup().unwrap();
    let ticket = rig.ticket(&hit);
    rig.store.fetch(hit, ticket).unwrap();
    rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
        id: 1,
        result: Err(failure(
            (
                SourceRef {
                    instance: vec![1],
                    session_incarnation: 1,
                },
                Tier::Dram,
            ),
            false,
        )),
        excluded_wait: Duration::ZERO,
    });
    assert_eq!(fetched(&rig.poll()), [(rig.key(1600), false)]);
    assert!(rig.poll().is_empty());
    assert_eq!(rig.pool.lock().unwrap().fetches.len(), 1);
}

#[test]
fn polling_expires_headroom_exclusions_without_a_lookup() {
    let mut rig = rig();
    let expired = (SourceRef { instance: vec![1], session_incarnation: 1 }, Tier::Dram);
    let active = (SourceRef { instance: vec![2], session_incarnation: 2 }, Tier::Gpu);
    rig.store.skip.insert(expired.clone(), Instant::now() - SKIP);
    rig.store.skip.insert(active.clone(), Instant::now() + SKIP);
    rig.poll();
    assert!(!rig.store.skip.contains_key(&expired));
    assert!(rig.store.skip.contains_key(&active));
}

#[test]
fn a_source_without_headroom_is_skipped_on_the_next_lookup() {
    let mut rig = rig();
    let candidate = rig.candidate(Level::HostDram, 1, 0, 0, &[1600], 0);
    let source = (candidate.source.clone(), candidate.tier);
    rig.answer(vec![candidate]);
    let hit = rig.lookup().unwrap();
    let ticket = rig.ticket(&hit);
    rig.store.fetch(hit, ticket).unwrap();
    rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
        id: 1,
        result: Err(failure(source, true)),
        excluded_wait: Duration::ZERO,
    });
    assert_eq!(fetched(&rig.poll()), [(rig.key(1600), false)]);
    assert!(rig.lookup().is_none());
}

#[test]
fn inbound_counts_follow_a_pool_restore_through_local_fallback() {
    use crate::{memory::MemoryStore, slab::SlabPool, testing::SimulatedGpu};

    let rig = rig();
    let (copier, _) = SimulatedGpu::shared_mapped(&[geometry(PT, &[("k", 4096)], 4096)]).unwrap();
    let slots = SlabPool::new(4096, 8, 0).unwrap();
    let memory = MemoryStore::new(identity().model, slots, copier).unwrap();
    let mut store = PooledStore::new(memory, rig.store.pool.clone(), identity(), &layout());
    let mut checkpoint = rig.publication(PT);
    checkpoint.bucket = rig.history.bucket_at(PT).unwrap();
    assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();

    // Prefer a neighbouring GPU over the local DRAM copy of the same endpoint.
    let mut candidate = rig.candidate(Level::NeighbourGpu, 1, 0, 0, &[PT], 0);
    candidate.tier = Tier::Gpu;
    let refused = (candidate.source.clone(), candidate.tier);
    rig.answer(vec![candidate]);
    let lookup = store.begin_lookup(&rig.history, 0);
    let hit = store
        .lookup_for(lookup.as_ref(), &rig.history, 0, u64::MAX)
        .unwrap();
    assert!(hit.pooled);
    let ticket = rig.ticket(&hit);
    store.fetch(hit, ticket).unwrap();
    let counts = |s: &dyn HostStore| (s.stats().inbound_in_flight, s.inbound_in_flight());
    let pooled = counts(&store);

    rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
        id: 1,
        result: Err(failure(refused, true)),
        excluded_wait: Duration::ZERO,
    });
    store.poll(&mut events).unwrap();
    assert!(fetched(&events).is_empty());
    let local = counts(&store);
    store.poll(&mut events).unwrap();
    assert_eq!(fetched(&events), [(checkpoint.key, true)]);
    assert_eq!([pooled, local, counts(&store)], [(1, 1), (1, 1), (0, 0)]);
    store.close().unwrap();
}

#[test]
fn a_failed_pool_restore_falls_back_to_the_local_copy_of_the_same_endpoint() {
    let mut rig = rig();
    rig.local_hit(1600, Tier::Nvme);
    let candidate = rig.candidate(Level::HostDram, 1, 0, 0, &[1600], 0);
    let refused = (candidate.source.clone(), candidate.tier);
    rig.answer(vec![candidate]);
    let hit = rig.lookup().unwrap();
    assert_eq!(hit.key, rig.key(1600));
    let ticket = rig.ticket(&hit);
    rig.store.fetch(hit, ticket).unwrap();
    assert!(rig.local.0.lock().unwrap().fetches.is_empty());
    rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
        id: 1,
        result: Err(failure(refused, false)),
        excluded_wait: Duration::ZERO,
    });
    assert!(
        fetched(&rig.poll()).is_empty(),
        "the failure is not reported"
    );
    assert_eq!(
        rig.local.0.lock().unwrap().fetches.len(),
        1,
        "the local copy is fetched"
    );
    rig.local
        .0
        .lock()
        .unwrap()
        .events
        .push(StoreEvent::Fetched {
            key: rig.key(1600),
            result: Ok(1),
        });
    assert_eq!(fetched(&rig.poll()), [(rig.key(1600), true)]);
}

#[test]
fn without_an_answer_the_local_lookup_is_used() {
    let mut rig = rig();
    rig.local_hit(800, Tier::Nvme);
    let history = rig.history.clone();
    assert_eq!(
        rig.store
            .lookup_for(None, &history, 0, u64::MAX)
            .unwrap()
            .key,
        rig.key(800)
    );
    let pending = LookupTicket::watched(LookupState::Pending, || {});
    assert_eq!(
        rig.store
            .lookup_for(Some(&pending), &history, 0, u64::MAX)
            .unwrap()
            .key,
        rig.key(800)
    );
    // And no pool restore is started when the answer holds nothing usable.
    rig.answer(Vec::new());
    assert_eq!(rig.lookup().unwrap().key, rig.key(800));
}

// ---- failure ----

#[test]
fn a_pool_that_refuses_the_fetch_leaves_no_event_behind() {
    let mut rig = rig();
    rig.answer(vec![rig.candidate(Level::HostDram, 1, 0, 0, &[800], 0)]);
    let hit = rig.lookup().unwrap();
    let ticket = rig.ticket(&hit);
    rig.pool.lock().unwrap().reject = true;
    assert!(rig.store.fetch(hit, ticket).is_err());
    assert!(rig.poll().is_empty());
}

// ---- announcements and events ----

#[test]
fn gpu_publications_are_announced_and_their_evictions_reported() {
    let mut rig = rig();
    let key = rig.key(160);
    let checkpoint = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: CheckpointId::new(42),
        key,
        ancestors: vec![rig.key(64)],
        bucket: [4; 16],
        chain_pages: (0..10).map(PageId).collect(),
        tail_pages: 6,
        slot: StateSlotId(1),
        prefill_saved_ns: 0,
    };
    assert_eq!(rig.store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    assert_eq!(rig.copies(), [checkpoint.key]);
    let saved = rig.pool.lock().unwrap().saved.clone();
    assert_eq!(saved.len(), 1);
    assert_eq!((saved[0].tier, saved[0].tail_pages), (Tier::Gpu, 6));
    assert_eq!(saved[0].parent, Some(rig.key(64)));
    let mut heir = checkpoint.clone();
    heir.id = CheckpointId::new(43);
    rig.store.evicted(key, Some(&heir));
    rig.store.evicted(key, None);
    rig.store.evictions_lost();
    let state = rig.pool.lock().unwrap();
    assert_eq!(state.evicted.len(), 2);
    assert_eq!(state.evicted[0].2.as_ref().map(|h| h.key), Some(heir.key));
    assert_eq!(state.lost, 1);
}

#[test]
fn queued_lookups_forward_resident_tokens_and_export_events_reach_the_worker() {
    let mut rig = rig();
    rig.local_hit(800, Tier::Dram);
    let history = rig.history.clone();
    let ticket = rig.store.begin_lookup(&history, 128).unwrap();
    assert_eq!(ticket.resident(), 128);
    let resident = rig.pool.lock().unwrap().residents[0];
    assert_eq!(resident, 128);
    let export = ExportId(5);
    rig.pool
        .lock()
        .unwrap()
        .events
        .push(PoolEvent::Export(super::super::shared::ExportRequest {
            export,
            key: rig.key(800),
            begin_tokens: 0,
            want_row: true,
            deadline: Instant::now(),
            reserved_bytes: 1,
            tier: Tier::Gpu,
        }));
    rig.pool
        .lock()
        .unwrap()
        .events
        .push(PoolEvent::ExportEnded { export });
    let events = rig.poll();
    assert!(matches!(events[0], StoreEvent::ExportRequested { export: e, .. } if e == export));
    assert!(matches!(events[1], StoreEvent::ExportEnded { export: e } if e == export));
}

#[test]
fn host_tier_exports_are_pinned_by_the_store_and_never_reach_the_worker() {
    let mut rig = rig();
    assert!(
        rig.local.0.lock().unwrap().announced,
        "the store announces its tiers"
    );
    let key = rig.key(800);
    let request = |export: u64, tier: Tier| {
        PoolEvent::Export(super::super::shared::ExportRequest {
            export: ExportId(export),
            tier,
            key,
            begin_tokens: 0,
            want_row: true,
            deadline: Instant::now(),
            reserved_bytes: 0,
        })
    };
    let events = vec![request(1, Tier::Dram), request(2, Tier::Nvme)];
    rig.pool.lock().unwrap().events.extend(events);
    assert!(rig.poll().is_empty());
    {
        let state = rig.pool.lock().unwrap();
        assert_eq!(state.host_pinned, [ExportId(1), ExportId(2)]);
    }
    assert_eq!(rig.local.0.lock().unwrap().pinned[1].0, Tier::Nvme);
    rig.local.0.lock().unwrap().refuse_pin = Some(ExportRefusal::NotFound);
    let refused = request(3, Tier::Dram);
    rig.pool.lock().unwrap().events.push(refused);
    assert!(rig.poll().is_empty());
    assert_eq!(
        rig.pool.lock().unwrap().refused,
        [(ExportId(3), ExportRefusal::NotFound)]
    );
}

#[test]
fn a_candidate_that_disagrees_with_the_history_is_dropped_and_the_others_kept() {
    let mut rig = rig();
    let mut forged = rig.candidate(Level::HostDram, 1, 0, 0, &[1200], 0);
    forged.plan.nodes[0].key.digest[0] ^= 1;
    forged.plan.key.digest[0] ^= 1;
    let good = rig.candidate(Level::HostNvme, 2, 0, 0, &[800], 0);
    rig.answer(vec![forged, good]);
    let hit = rig.lookup().unwrap();
    assert_eq!(hit.key, rig.key(800));
}

#[test]
fn a_candidate_starting_after_the_resident_prefix_never_stitches_to_a_local_prefix() {
    let mut rig = rig();
    // Nothing local and nothing resident: a candidate that begins at 800 leaves a hole.
    rig.answer(vec![rig.candidate(Level::HostNvme, 2, 800, 0, &[1600], 0)]);
    assert!(rig.lookup().is_none());
    // The local prefix is usable; the pool source still leaves a hole.
    rig.local_hit(800, Tier::Dram);
    let hit = rig.lookup().unwrap();
    assert_eq!(hit.key, rig.key(800));
}

// ---- the eviction cascade ----

impl Rig {
    fn retiring(&self, page: u64) -> Retiring {
        Retiring {
            descendant_row: false,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            ancestor_keys: Vec::new(),
            tier: Tier::Nvme,
            key: self.key(page * PT),
            parent: (page > 1).then(|| self.key((page - 1) * PT)),
            bucket: [page as u8; 16],
            tail_pages: 1,
            row: true,
        }
    }

    fn offer(&self, records: &[Retiring]) {
        self.local
            .0
            .lock()
            .unwrap()
            .retiring
            .extend(records.iter().cloned());
    }

    fn ready(&self, ready: bool) {
        let mut pool = self.pool.lock().unwrap();
        pool.ready = ready;
        pool.events.push(PoolEvent::Status(if ready {
            crate::pool::shared::PoolStatus::Ready
        } else {
            crate::pool::shared::PoolStatus::Local
        }));
    }

    /// The ids of the puts started and not yet answered, with their keys.
    fn started(&self) -> Vec<(u64, PrefixKey)> {
        self.pool
            .lock()
            .unwrap()
            .puts
            .iter()
            .map(|(id, request)| (*id, request.key))
            .collect()
    }

    fn end(&self, id: u64, outcome: PutOutcome) {
        self.pool
            .lock()
            .unwrap()
            .events
            .push(PoolEvent::Put { id, outcome });
    }

    fn retired(&self) -> Vec<(PrefixKey, Retirement)> {
        std::mem::take(&mut self.local.0.lock().unwrap().retired)
    }
}

#[test]
fn a_retiring_record_is_put_and_released_only_when_the_manager_commits_it() {
    let mut rig = rig();
    rig.ready(true);
    let record = rig.retiring(5);
    rig.offer(std::slice::from_ref(&record));
    rig.poll();
    assert_eq!(rig.local.0.lock().unwrap().spill, Some(true));
    // The put describes the record and its pinned chain.
    {
        let state = rig.pool.lock().unwrap();
        let [(_, request)] = &state.puts[..] else {
            panic!("one put expected");
        };
        assert_eq!(
            (request.key, request.parent, request.bucket),
            (record.key, record.parent, record.bucket)
        );
        assert_eq!(
            (request.chain_pages, request.tail_pages, request.row),
            (10, 1, true)
        );
        assert!(matches!(request.source, PutSource::Host(_)));
    }
    assert_eq!(
        rig.local.0.lock().unwrap().pinned,
        [(Tier::Nvme, record.key)]
    );
    // Until the manager answers, the source keeps the record.
    rig.poll();
    assert!(rig.retired().is_empty());
    let (id, _) = rig.started()[0];
    rig.end(id, stored());
    rig.poll();
    assert_eq!(rig.retired(), [(record.key, Retirement::Moved)]);
}

fn stored() -> PutOutcome {
    PutOutcome::Stored {
        bytes: 1,
        pages: 0,
        linked: None,
    }
}

#[test]
fn a_page_only_local_root_is_sent_with_its_deeper_row() {
    let mut rig = rig();
    rig.ready(true);
    let mut root = rig.retiring(1);
    root.tier = Tier::Dram;
    root.row = false;
    let mut tip = root.clone();
    tip.key = rig.key(root.key.consumed_tokens + 1);
    tip.parent = Some(root.key);
    tip.ancestor_keys = vec![root.key];
    tip.row = true;
    tip.tail_pages = 0;
    rig.local.0.lock().unwrap().ancestors = vec![root.clone(), tip.clone()];
    rig.offer(&[tip.clone()]);
    rig.poll();
    let started = rig.started();
    assert_eq!(started.len(), 1);
    assert_eq!(started[0].1, tip.key);
    assert_eq!(rig.pool.lock().unwrap().puts[0].1.ancestor_keys, [root.key]);
    rig.end(started[0].0, stored());
    rig.poll();
    assert_eq!(rig.retired(), [(tip.key, Retirement::Moved)]);
}

#[test]
fn a_dram_leaf_retires_through_its_local_root_carrying_every_offered_ancestor() {
    let mut rig = rig();
    rig.ready(true);
    // The local root was published under two ancestors the local tier does not hold.
    let b = rig.key(3 * PT + 1);
    let a = rig.key(2 * PT);
    let mut root = rig.retiring(4);
    root.tier = Tier::Dram;
    root.parent = None;
    root.ancestor_keys = vec![b, a];
    let mut tip = rig.retiring(5);
    tip.tier = Tier::Dram;
    tip.parent = Some(root.key);
    let nearer = rig.key(5 * PT - 1);
    let next = rig.key(5 * PT - 2);
    tip.ancestor_keys = vec![nearer, next, root.key, b, a];
    rig.local.0.lock().unwrap().ancestors = vec![root.clone(), tip.clone()];
    rig.offer(std::slice::from_ref(&tip));
    rig.poll();
    // The root goes first, and both ancestors travel as its candidates, nearest first.
    assert_eq!(rig.started().len(), 1);
    assert_eq!(rig.started()[0].1, root.key);
    assert_eq!(rig.pool.lock().unwrap().puts[0].1.ancestor_keys, [b, a]);
    rig.end(
        rig.started()[0].0,
        PutOutcome::Stored {
            bytes: 1,
            pages: 3,
            linked: Some(a),
        },
    );
    rig.poll();
    assert_eq!(rig.started()[1].1, tip.key);
    assert_eq!(rig.pool.lock().unwrap().puts[1].1.parent, Some(root.key));
    rig.end(
        rig.started()[1].0,
        PutOutcome::Stored {
            bytes: 1,
            pages: 1,
            linked: Some(next),
        },
    );
    rig.poll();
    assert_eq!(rig.retired(), [(tip.key, Retirement::Moved)]);
    assert_eq!(rig.store.stats().deeper_link_records[1], 2);
    assert_eq!(rig.store.stats().deeper_link_pages[1], 4);
}

#[test]
fn a_local_root_outside_the_leafs_candidate_list_still_retires_first() {
    let mut rig = rig();
    rig.ready(true);
    rig.history.append(&vec![1; 4200], &[]).unwrap();
    let limit = crate::shared::MAX_CHAIN_NODES as usize;
    let keys: Vec<_> = (0..limit + 2).map(|i| rig.key(32 + i as u64)).collect();
    let template = rig.retiring(2);
    let mut path = Vec::new();
    for (i, key) in keys.iter().copied().enumerate() {
        let mut record = template.clone();
        record.tier = Tier::Dram;
        record.key = key;
        record.parent = path.last().map(|parent: &Retiring| parent.key);
        record.tail_pages = (key.consumed_tokens / PT
            - record.parent.map_or(0, |p| p.consumed_tokens / PT)) as usize;
        if i == 0 {
            record.ancestor_keys.push(rig.key(16));
        }
        path.push(record);
    }
    let leaf = path.last_mut().unwrap();
    leaf.ancestor_keys = keys[1..keys.len() - 1].iter().rev().copied().collect();
    rig.offer(std::slice::from_ref(leaf));
    rig.local.0.lock().unwrap().ancestors = path;
    rig.poll();
    assert_eq!(rig.started()[0].1, keys[0]);
    assert_eq!(rig.pool.lock().unwrap().puts[0].1.ancestor_keys, [rig.key(16)]);
}

#[test]
fn pool_puts_count_roots_and_deeper_offered_links() {
    let mut rig = rig();
    rig.ready(true);
    let b = rig.key(3 * PT + 1);
    let a = rig.key(2 * PT);
    // (candidate ancestors, the record the manager linked under, pages it carried).
    let cases: [(Vec<PrefixKey>, Option<PrefixKey>, u64); 6] = [
        (vec![], None, 9),
        (vec![b, a], None, 8),
        (vec![b, a], Some(a), 3),
        (vec![b, a], Some(b), 2),
        (vec![b, a], Some(a), 4),
        (vec![b, a], Some(rig.key(PT)), 5),
    ];
    for (n, (hints, linked, pages)) in cases.into_iter().enumerate() {
        let mut record = rig.retiring(6 + n as u64);
        record.parent = None;
        record.ancestor_keys = hints;
        rig.offer(&[record]);
        rig.poll();
        rig.end(
            rig.started()[n].0,
            PutOutcome::Stored {
                bytes: 1,
                pages,
                linked,
            },
        );
        rig.poll();
    }
    rig.offer(&[rig.retiring(1)]);
    rig.poll();
    rig.end(rig.started().last().unwrap().0, PutOutcome::Present);
    rig.poll();
    let stats = rig.store.stats();
    assert_eq!(stats.root_records[1], [1, 1]);
    assert_eq!(stats.deeper_link_records[1], 2);
    assert_eq!(stats.root_pages[1], [9, 8]);
    assert_eq!(stats.deeper_link_pages[1], 7);
    assert_eq!(stats.root_records[0], [0, 0]);
    assert_eq!(stats.deeper_link_records[0], 0);
}

#[test]
fn losing_the_descendant_row_before_retirement_keeps_the_source() {
    let mut rig = rig();
    rig.ready(true);
    let mut path: Vec<_> = (1..=3).map(|n| rig.retiring(n)).collect();
    let keys: Vec<_> = path.iter().map(|node| node.key).collect();
    for (i, node) in path.iter_mut().enumerate() {
        node.tier = Tier::Dram;
        node.ancestor_keys = keys[..i].iter().rev().copied().collect();
        node.child_paths = u32::from(i < 2);
        node.descendant_row = i < 2;
    }
    rig.local.0.lock().unwrap().ancestors = path.clone();
    rig.offer(&path[2..]);
    for (i, key) in keys.iter().enumerate() {
        rig.poll();
        let (id, offered) = rig.started()[i];
        assert_eq!(offered, *key);
        if i == 1 {
            let pool = rig.pool.lock().unwrap();
            assert!(pool.puts[i].1.row && pool.puts[i].1.descendant_row);
        }
        if i == 2 {
            let mut local = rig.local.0.lock().unwrap();
            local.ancestors[1].descendant_row = false;
            local.ancestors[2].row = false;
        }
        rig.end(id, stored());
    }
    rig.poll();
    assert_eq!(rig.retired(), [(keys[2], Retirement::Failed)]);
}

#[test]
fn a_permanent_middle_refusal_retries_only_the_leaf() {
    for present in [false, true] {
        let mut rig = rig();
        rig.ready(true);
        let mut path: Vec<_> = (1..=3).map(|n| rig.retiring(n)).collect();
        let keys: Vec<_> = path.iter().map(|r| r.key).collect();
        for (i, node) in path.iter_mut().enumerate() {
            node.tier = Tier::Dram;
            node.ancestor_keys = keys[..i].iter().rev().copied().collect();
            node.child_paths = u32::from(i < 2);
        }
        rig.local.0.lock().unwrap().ancestors = path.clone();
        let now = Instant::now();
        rig.store.cascade.now = Some(now);
        rig.offer(&path[2..]);
        rig.poll();
        assert_eq!(rig.started()[0].1, keys[0]);
        rig.end(rig.started()[0].0, stored());
        rig.poll();
        assert_eq!(rig.started()[1].1, keys[1]);
        rig.end(rig.started()[1].0, PutOutcome::Refused(PutRefusal::Invalid));
        rig.poll();
        assert_eq!(rig.started()[2].1, keys[2]);
        assert_eq!(
            rig.pool.lock().unwrap().puts[2].1.ancestor_keys,
            [keys[1], keys[0]]
        );
        let (result, expected) = if present {
            (PutOutcome::Present, Retirement::MovedLeaf)
        } else {
            (PutOutcome::Refused(PutRefusal::Invalid), Retirement::Dropped)
        };
        rig.end(rig.started()[2].0, result);
        rig.poll();
        assert_eq!(rig.retired(), [(keys[2], expected)]);
        assert_eq!(rig.store.stats().dropped[6], u64::from(!present));
    }
}

#[test]
fn a_temporary_ancestor_refusal_retries_once_then_offers_the_leaf() {
    for (reason, index) in [(PutRefusal::Budget, 3), (PutRefusal::Inflight, 4)] {
        for exhausted in [false, true] {
            let mut rig = rig();
            rig.ready(true);
            let mut path: Vec<_> = (1..=3).map(|n| rig.retiring(n)).collect();
            let keys: Vec<_> = path.iter().map(|r| r.key).collect();
            for (i, node) in path.iter_mut().enumerate() {
                node.tier = Tier::Dram;
                node.ancestor_keys = keys[..i].iter().rev().copied().collect();
                node.child_paths = u32::from(i < 2);
            }
            rig.local.0.lock().unwrap().ancestors = path.clone();
            let now = Instant::now();
            rig.store.cascade.now = Some(now);
            rig.offer(&path[2..]);
            rig.poll();
            assert_eq!(rig.started()[0].1, keys[0]);
            rig.end(rig.started()[0].0, PutOutcome::Present);
            rig.poll();
            assert_eq!(rig.started()[1].1, keys[1]);
            rig.end(rig.started()[1].0, PutOutcome::Refused(reason));
            rig.poll();
            assert!(
                rig.retired().is_empty(),
                "the retry must keep the selected leaf"
            );
            assert_eq!(rig.started().len(), 2);
            assert_eq!(rig.store.stats().refusal_drops[index], 0);
            rig.store.cascade.now = Some(now + Duration::from_millis(50));
            rig.poll();
            assert_eq!(rig.started()[2].1, keys[1]);
            let outcome = if exhausted {
                PutOutcome::Refused(reason)
            } else {
                PutOutcome::Present
            };
            rig.end(rig.started()[2].0, outcome);
            rig.poll();
            rig.store.cascade.now = Some(now + Duration::from_millis(100));
            rig.poll();
            assert_eq!(rig.started()[3].1, keys[2]);
            assert_eq!(
                rig.pool.lock().unwrap().puts[3].1.ancestor_keys,
                [keys[1], keys[0]]
            );
            rig.end(rig.started()[3].0, PutOutcome::Present);
            rig.poll();
            let how = if exhausted {
                Retirement::MovedLeaf
            } else {
                Retirement::Moved
            };
            assert_eq!(rig.retired(), [(keys[2], how)]);
            assert_eq!(rig.started().len(), 4);
            assert_eq!(rig.store.stats().refusal_drops[index], u64::from(exhausted));
            assert_eq!(rig.store.stats().dropped[6], 0);
        }
    }
}

#[test]
fn a_page_only_retirement_is_put_without_its_row() {
    let mut rig = rig();
    rig.ready(true);
    let mut record = rig.retiring(3);
    record.row = false;
    rig.offer(std::slice::from_ref(&record));
    rig.poll();
    {
        let state = rig.pool.lock().unwrap();
        let [(_, request)] = &state.puts[..] else {
            panic!("one page-only put expected");
        };
        assert!(!request.row);
        assert_eq!(request.capture_role, crate::CaptureRole::Endpoint);
    }
    rig.end(rig.started()[0].0, stored());
    rig.poll();
    assert_eq!(rig.retired(), [(record.key, Retirement::Moved)]);
}

#[test]
fn a_record_the_manager_already_holds_is_released_without_another_copy() {
    let mut rig = rig();
    rig.ready(true);
    let record = rig.retiring(3);
    rig.offer(std::slice::from_ref(&record));
    rig.poll();
    let (id, _) = rig.started()[0];
    rig.end(id, PutOutcome::Present);
    rig.poll();
    assert_eq!(rig.retired(), [(record.key, Retirement::Moved)]);
}

#[test]
fn invalid_or_oversize_put_is_discarded() {
    for refusal in [PutRefusal::Oversize, PutRefusal::Invalid] {
        let mut rig = rig();
        rig.ready(true);
        let record = rig.retiring(4);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        rig.end(rig.started()[0].0, PutOutcome::Refused(refusal));
        rig.poll();
        assert_eq!(
            rig.retired(),
            [(record.key, Retirement::Dropped)],
            "{refusal:?}"
        );
    }
}

#[test]
fn a_budget_or_inflight_refusal_waits_for_backoff_despite_progress() {
    for refusal in [PutRefusal::Budget, PutRefusal::Inflight] {
        let mut rig = rig();
        let now = Instant::now();
        rig.store.cascade.now = Some(now);
        rig.ready(true);
        let record = rig.retiring(4);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        rig.end(rig.started()[0].0, PutOutcome::Refused(refusal));
        rig.poll();
        assert!(rig.retired().is_empty(), "{refusal:?}");
        assert_eq!(rig.started().len(), 1);

        rig.ready(true);
        rig.poll();
        assert_eq!(rig.started().len(), 1, "{refusal:?}");
        rig.store.cascade.now = Some(now + Duration::from_millis(49));
        rig.poll();
        assert_eq!(rig.started().len(), 1, "{refusal:?}");
        rig.store.cascade.now = Some(now + Duration::from_millis(50));
        rig.poll();
        assert_eq!(rig.started().len(), 2);
        rig.end(rig.started()[1].0, PutOutcome::Refused(refusal));
        rig.poll();
        assert_eq!(
            rig.retired(),
            [(record.key, Retirement::Dropped)],
            "{refusal:?}"
        );
    }
}

#[test]
fn refusal_discards_count_the_source_tier() {
    for (index, tier) in [Tier::Dram, Tier::Nvme].into_iter().enumerate() {
        for (reason, refusal) in [
            PutRefusal::Invalid,
            PutRefusal::Unlinked,
            PutRefusal::Oversize,
            PutRefusal::Budget,
            PutRefusal::Inflight,
        ]
        .into_iter()
        .enumerate()
        {
            let mut rig = rig();
            let now = Instant::now();
            rig.store.cascade.now = Some(now);
            rig.ready(true);
            let mut record = rig.retiring(4);
            record.tier = tier;
            rig.offer(std::slice::from_ref(&record));
            rig.poll();
            assert!(rig.store.stats().dropped.iter().all(|count| *count == 0));
            rig.end(rig.started()[0].0, PutOutcome::Refused(refusal));
            rig.poll();
            if matches!(refusal, PutRefusal::Budget | PutRefusal::Inflight) {
                assert!(rig.store.stats().dropped.iter().all(|count| *count == 0));
                rig.store.cascade.now = Some(now + Duration::from_millis(50));
                rig.poll();
                rig.end(rig.started()[1].0, PutOutcome::Refused(refusal));
                rig.poll();
            }
            assert_eq!(rig.retired(), [(record.key, Retirement::Dropped)]);
            let stats = rig.store.stats();
            assert_eq!(stats.refusal_drops[reason], 1);
            assert_eq!(stats.dropped[6 + index], 1, "{tier:?} {refusal:?}");
            assert_eq!(stats.dropped.iter().sum::<u64>(), 1);
            rig.poll();
            assert_eq!(rig.store.stats().dropped, stats.dropped);
        }
    }
}

#[test]
fn refusals_keep_records_local_and_retry_only_after_progress() {
    for refusal in [PutRefusal::Queue, PutRefusal::NotReady] {
        let mut rig = rig();
        rig.ready(true);
        let record = rig.retiring(4);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        let (id, _) = rig.started()[0];
        rig.end(id, PutOutcome::Refused(refusal));
        rig.poll();
        assert_eq!(rig.retired(), [(record.key, Retirement::Failed)]);
        rig.poll();
        assert_eq!(rig.started().len(), 1);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        assert_eq!(
            rig.started().len(),
            1,
            "unchanged pressure must not resubmit"
        );
        // Held through the backoff, not failed.
        assert!(rig.retired().is_empty());
        rig.ready(true);
        rig.poll();
        assert_eq!(rig.started().len(), 2);
    }
}

#[test]
fn repeated_failures_keep_the_record_local() {
    for failure in [
        PutOutcome::Failed("the session was lost".into()),
        PutOutcome::Cancelled,
        PutOutcome::Refused(PutRefusal::Io),
    ] {
        let mut rig = rig();
        rig.ready(true);
        let record = rig.retiring(6);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        rig.end(rig.started()[0].0, failure);
        rig.poll();
        assert_eq!(rig.retired(), [(record.key, Retirement::Failed)]);
        // A manager event permits another selection.
        rig.ready(true);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        let started = rig.started();
        assert_eq!(started.len(), 2);
        rig.end(started[1].0, PutOutcome::Failed("again".into()));
        rig.poll();
        assert_eq!(rig.retired(), [(record.key, Retirement::Failed)]);
    }
    // Success and later failure preserve the same retention rule.
    let mut rig = rig();
    rig.ready(true);
    let record = rig.retiring(6);
    rig.offer(std::slice::from_ref(&record));
    rig.poll();
    rig.end(rig.started()[0].0, PutOutcome::Cancelled);
    rig.poll();
    rig.ready(true);
    rig.offer(std::slice::from_ref(&record));
    rig.poll();
    rig.end(rig.started()[1].0, PutOutcome::Present);
    rig.poll();
    rig.offer(std::slice::from_ref(&record));
    rig.poll();
    rig.end(rig.started()[2].0, PutOutcome::Cancelled);
    rig.poll();
    assert_eq!(
        rig.retired(),
        [
            (record.key, Retirement::Failed),
            (record.key, Retirement::Moved),
            (record.key, Retirement::Failed)
        ]
    );
}

#[test]
fn a_source_that_cannot_be_pinned_counts_as_a_failed_write() {
    let mut rig = rig();
    rig.ready(true);
    rig.local.0.lock().unwrap().refuse_pin = Some(ExportRefusal::ChainGap);
    let record = rig.retiring(2);
    for expected in [Retirement::Failed, Retirement::Failed] {
        rig.ready(true);
        rig.offer(std::slice::from_ref(&record));
        rig.poll();
        assert_eq!(rig.retired(), [(record.key, expected)]);
    }
    assert!(rig.started().is_empty());
}

#[test]
fn a_shutdown_drain_ends_when_the_pool_cannot_accept_records() {
    let mut rig = rig();
    // The fake pool is not ready, so the resident record can never retire.
    rig.local.0.lock().unwrap().drain_records = Some(1);
    rig.store.drain_on_shutdown = Duration::from_secs(10);
    let started = Instant::now();
    rig.store.close().unwrap();
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn an_unavailable_manager_releases_selection_and_the_tier_stops_spilling() {
    let mut rig = rig();
    // Not ready: selection is released without removing local records.
    let records: Vec<_> = (1..=3).map(|n| rig.retiring(n)).collect();
    rig.offer(&records);
    rig.poll();
    assert_eq!(rig.local.0.lock().unwrap().spill, Some(false));
    assert!(rig.started().is_empty());
    assert_eq!(
        rig.retired(),
        records
            .iter()
            .map(|r| (r.key, Retirement::Failed))
            .collect::<Vec<_>>()
    );
    // A pool whose command queue refuses the put does the same.
    rig.ready(true);
    rig.pool.lock().unwrap().put_error = true;
    rig.offer(&records[..1]);
    rig.poll();
    assert_eq!(rig.retired(), [(records[0].key, Retirement::Failed)]);
    assert_eq!(rig.local.0.lock().unwrap().spill, Some(false));
    // Manager loss releases waiting selections, while active moves remain held.
    rig.pool.lock().unwrap().put_error = false;
    rig.ready(true);
    let many: Vec<_> = (1..=10).map(|n| rig.retiring(n)).collect();
    rig.offer(&many);
    rig.poll();
    assert_eq!(rig.started().len(), 4);
    rig.ready(false);
    rig.poll();
    assert_eq!(rig.retired().len(), 6);
    assert_eq!(rig.store.cascade.in_progress(), 4);
    rig.end(rig.started()[0].0, PutOutcome::Cancelled);
    rig.poll();
    assert_eq!(rig.retired(), [(many[0].key, Retirement::Failed)]);
    assert_eq!(rig.store.cascade.in_progress(), 3);
}

#[test]
fn a_failure_during_a_burst_drops_only_the_failed_record() {
    let mut rig = rig();
    rig.ready(true);
    let records: Vec<_> = (1..=8).map(|n| rig.retiring(n)).collect();
    rig.offer(&records);
    rig.poll();
    assert_eq!(rig.started().len(), 4);
    rig.end(rig.started()[0].0, PutOutcome::Failed("lost".into()));
    rig.poll();
    assert_eq!(rig.retired(), [(records[0].key, Retirement::Failed)]);
    assert_eq!(rig.store.cascade.in_progress(), 7);
    // The backoff ends on the next manager event and the queue resumes.
    rig.ready(true);
    rig.poll();
    assert_eq!(rig.started().len(), 5);
}

#[test]
fn a_full_queue_stops_selection_and_keeps_every_record_local() {
    use super::super::cascade::{MOVES_MAX, PENDING_MAX};
    let mut rig = rig();
    rig.ready(true);
    let total = MOVES_MAX + PENDING_MAX + 3;
    let records: Vec<_> = (1..=total as u64).map(|n| rig.retiring(n)).collect();
    rig.offer(&records);
    rig.poll();
    assert_eq!(
        rig.started()
            .iter()
            .map(|(_, key)| *key)
            .collect::<Vec<_>>(),
        records[..MOVES_MAX]
            .iter()
            .map(|r| r.key)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        rig.retired(),
        records[MOVES_MAX + PENDING_MAX..]
            .iter()
            .map(|r| (r.key, Retirement::Failed))
            .collect::<Vec<_>>()
    );
    assert_eq!(rig.store.cascade.in_progress(), MOVES_MAX + PENDING_MAX);
    // As moves end, the waiting records start in order.
    let first = rig.started()[0];
    rig.end(first.0, stored());
    rig.poll();
    assert_eq!(rig.started().len(), MOVES_MAX + 1);
    assert_eq!(rig.started()[MOVES_MAX].1, records[MOVES_MAX].key);
}

#[test]
fn puts_the_cascade_did_not_start_are_left_for_their_owner() {
    let mut rig = rig();
    rig.ready(true);
    rig.end(900, PutOutcome::Present);
    rig.poll();
    let puts = rig.store.take_puts();
    assert!(matches!(puts.as_slice(), [(900, PutOutcome::Present)]));
    assert!(rig.retired().is_empty());
}

// ---- selective write-through at publication ----

impl Rig {
    fn publication(&self, end: u64) -> PublishedCheckpoint {
        let pages = (end / PT) as usize;
        PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: CheckpointId::new(5),
            key: self.key(end),
            ancestors: Vec::new(),
            bucket: [3; 16],
            chain_pages: (0..pages as u32).map(PageId).collect(),
            tail_pages: pages,
            slot: StateSlotId(1),
            prefill_saved_ns: 0,
        }
    }

    fn copies(&self) -> Vec<PrefixKey> {
        self.local.0.lock().unwrap().stored.clone()
    }

    fn announced_on_gpu(&self) -> usize {
        self.pool
            .lock()
            .unwrap()
            .saved
            .iter()
            .filter(|entry| entry.tier == Tier::Gpu)
            .count()
    }
}

#[test]
fn a_publication_is_announced_and_copied_to_the_first_host_tier() {
    let mut rig = rig();
    let checkpoint = rig.publication(800);
    assert_eq!(rig.store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    assert_eq!(rig.copies(), [checkpoint.key]);
    assert_eq!(rig.announced_on_gpu(), 1, "announced once");
}

#[test]
fn publication_copies_row_only_records_even_when_recompute_is_cheaper() {
    let mut rig = rig();
    let parent = rig.publication(800);
    let mut child = rig.publication(800);
    child.key = rig.key(807);
    child.ancestors.push(parent.key);
    child.tail_pages = 0;
    assert_eq!(rig.store.store(&child).unwrap(), StoreOutcome::Queued);
    assert_eq!(rig.copies(), [child.key]);
    assert_eq!(rig.store.stats().store_skipped, 0);
}

#[test]
fn a_pool_hint_never_substitutes_for_a_committed_local_copy() {
    let mut rig = rig();
    rig.answer(vec![rig.candidate(Level::HostDram, 2, 0, 0, &[800], 0)]);
    rig.lookup();
    let checkpoint = rig.publication(800);
    assert_eq!(rig.store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    assert_eq!(rig.copies(), [checkpoint.key]);
}

#[test]
fn a_full_copy_queue_tells_the_worker_to_retry_and_the_tiers_answers_pass_through() {
    let mut rig = rig();
    let checkpoint = rig.publication(800);
    rig.local.0.lock().unwrap().copies_in_flight = 16;
    assert_eq!(
        rig.store.store(&checkpoint).unwrap(),
        StoreOutcome::Retry(StoreReason::Queue)
    );
    assert!(rig.copies().is_empty());
    rig.local.0.lock().unwrap().copies_in_flight = 0;
    for inner in [
        StoreOutcome::Retry(StoreReason::Queue),
        StoreOutcome::Retry(StoreReason::Slabs),
        StoreOutcome::Retry(StoreReason::Inflight),
        StoreOutcome::Retry(StoreReason::Budget),
        StoreOutcome::Present,
        StoreOutcome::Oversize,
        StoreOutcome::Queued,
    ] {
        rig.local.0.lock().unwrap().store_outcome = Some(inner);
        assert_eq!(rig.store.store(&checkpoint).unwrap(), inner);
    }
}

#[test]
fn lookup_for_ignores_stale_ticket_when_gpu_residency_shrank_and_keeps_covering_tickets() {
    let mut rig = rig();
    rig.local_hit(512, Tier::Nvme);
    rig.answer(vec![rig.candidate(Level::HostDram, 1, 0, 0, &[800], 0)]);
    let history = rig.history.clone();

    // Ticket requested at resident=128 covers resident=128 and deeper resident=256.
    let ticket = rig.store.begin_lookup(&history, 128).unwrap();
    assert_eq!(ticket.resident(), 128);
    let exact = rig
        .store
        .lookup_for(Some(&ticket), &history, 128, u64::MAX)
        .unwrap();
    assert_eq!(exact.key, rig.key(800));
    let deeper = rig
        .store
        .lookup_for(Some(&ticket), &history, 256, u64::MAX)
        .unwrap();
    assert_eq!(deeper.key, rig.key(800));

    // When GPU residency shrinks below ticket.resident(), lookup_for ignores the stale
    // pool answer (returning None when local has no match, and falling back to local
    // when local has a match).
    assert!(rig
        .store
        .lookup_for(Some(&ticket), &history, 64, u64::MAX)
        .is_none());
    let shrank = rig
        .store
        .lookup_for(Some(&ticket), &history, 0, u64::MAX)
        .unwrap();
    assert_eq!(shrank.key, rig.key(512));
    assert_eq!(shrank.tier, Tier::Nvme);
}

#[test]
fn local_fallback_after_unfetched_pool_hit_fetches_only_from_local() {
    let mut rig = rig();
    rig.local_hit(800, Tier::Nvme);
    rig.answer(vec![rig.candidate(Level::HostDram, 1, 0, 0, &[800], 0)]);
    let history = rig.history.clone();

    // First lookup selects the pool candidate and caches a pool plan for (key(800), 0),
    // but the caller leaves it unfetched (e.g. deferred or rejected on admission cost).
    let ticket = rig.store.begin_lookup(&history, 0).unwrap();
    let pool_hit = rig
        .store
        .lookup_for(Some(&ticket), &history, 0, u64::MAX)
        .unwrap();
    assert_eq!(pool_hit.key, rig.key(800));
    assert_eq!(pool_hit.tier, Tier::Dram);

    // Second lookup for the same endpoint and resident count falls back to local
    // (stale ticket or no ticket); fetch() must use ONLY the local store and never
    // execute the earlier cached pool plan.
    let stale = LookupTicket::watched_at(
        LookupState::Ready(Arc::new(Answer {
            candidates: vec![rig.candidate(Level::HostDram, 1, 0, 0, &[800], 0)],
        })),
        128,
        || {},
    );
    let local_hit = rig
        .store
        .lookup_for(Some(&stale), &history, 0, u64::MAX)
        .unwrap();
    assert_eq!(local_hit.key, rig.key(800));
    assert_eq!(local_hit.tier, Tier::Nvme);
    let inbound = rig.ticket(&local_hit);
    rig.store.fetch(local_hit, inbound).unwrap();
    assert_eq!(rig.local.0.lock().unwrap().fetches.len(), 1);
    assert!(
        rig.pool.lock().unwrap().fetches.is_empty(),
        "local fallback must not execute an earlier unfetched pool plan"
    );

    // Also verify direct `HostStore::lookup` leaves an earlier unfetched pool plan intact
    // while fetching the local hit bypasses that cached pool plan.
    let pool_hit2 = rig
        .store
        .lookup_for(Some(&ticket), &history, 0, u64::MAX)
        .unwrap();
    assert_eq!(pool_hit2.tier, Tier::Dram);
    assert!(pool_hit2.pooled);
    let direct_local = rig.store.lookup(&history, 0, u64::MAX).unwrap();
    assert_eq!(direct_local.key, rig.key(800));
    assert_eq!(direct_local.tier, Tier::Nvme);
    assert!(!direct_local.pooled);
    let inbound2 = rig.ticket(&direct_local);
    rig.store.fetch(direct_local, inbound2).unwrap();
    assert_eq!(rig.local.0.lock().unwrap().fetches.len(), 2);
    assert!(
        rig.pool.lock().unwrap().fetches.is_empty(),
        "direct lookup local hit must not execute an earlier unfetched pool plan"
    );
    let pool_inbound = rig.ticket(&pool_hit2);
    rig.store.fetch(pool_hit2, pool_inbound).unwrap();
    assert_eq!(
        rig.pool.lock().unwrap().fetches.len(),
        1,
        "intervening local lookup and fetch must leave the earlier pooled plan usable"
    );
}

#[test]
fn stats_reports_per_level_pool_inbound_rates() {
    assert_eq!(
        Ranking::default().rates(),
        [
            crate::store::INITIAL_MEMORY_RATE,
            crate::store::INITIAL_MEMORY_RATE,
            crate::store::INITIAL_STAGED_DISK_RATE,
            400.0 * 1024.0 * 1024.0,
        ]
    );
    let mut rig = rig();
    let initial = rig
        .store
        .stats()
        .pool_inbound_rates
        .expect("pooled store must populate pool_inbound_rates");
    assert_eq!(initial, rig.store.rates.rates());
    rig.store
        .rates
        .observe(Level::HostNvme, 2_000_000_000, Duration::from_secs(1));
    rig.store
        .rates
        .observe(Level::RemoteNvme, 800_000_000, Duration::from_secs(1));
    let updated = rig.store.stats().pool_inbound_rates.unwrap();
    assert_eq!(updated[0], initial[0]);
    assert_eq!(updated[1], initial[1]);
    assert!((updated[2] - 2_000_000_000.0).abs() < 1.0);
    assert!((updated[3] - 800_000_000.0).abs() < 1.0);
}

#[test]
fn shutdown_drain_finishes_promptly_when_only_persisted_clean_l1_records_remain() {
    let mut rig = rig();
    rig.ready(true);
    {
        let mut local = rig.local.0.lock().unwrap();
        // 12 clean persisted L1 records stay in `memory_records`, while 0 need drain.
        local.clean_records = 12;
        local.drain_records = Some(0);
    }
    assert_eq!(rig.store.stats().memory_records, 12);
    rig.store.drain_on_shutdown = Duration::from_secs(10);
    let started = Instant::now();
    rig.store.close().unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "clean L1 records must not stall shutdown drain"
    );
    assert!(
        rig.pool.lock().unwrap().puts.is_empty(),
        "already-persisted clean L1 records must not trigger redundant puts on shutdown"
    );
}

#[test]
fn cascade_passes_full_offered_dram_chain_to_retired() {
    let mut rig = rig();
    rig.ready(true);
    let mut path: Vec<_> = (1..=3).map(|n| rig.retiring(n)).collect();
    let keys: Vec<_> = path.iter().map(|node| node.key).collect();
    for (i, node) in path.iter_mut().enumerate() {
        node.tier = Tier::Dram;
        node.parent = (i > 0).then(|| keys[i - 1]);
        node.ancestor_keys = keys[..i].iter().rev().copied().collect();
        node.child_paths = u32::from(i < 2);
        node.descendant_row = i < 2;
    }
    rig.local.0.lock().unwrap().ancestors = path.clone();
    rig.offer(&path[2..]);
    for (i, key) in keys.iter().enumerate() {
        rig.poll();
        let (id, offered) = rig.started()[i];
        assert_eq!(offered, *key);
        rig.end(id, stored());
    }
    rig.poll();
    assert_eq!(
        rig.local.0.lock().unwrap().retired_offered,
        vec![(keys[2], Retirement::Moved, keys)]
    );
}

#[test]
fn lookup_for_sets_pooled_flag_from_selected_source() {
    let mut rig = rig();
    // Same key exists in BOTH local DRAM and the pool lookup ticket: planner prefers local DRAM,
    // so `hit.pooled` must be `false` even though the ticket contains a candidate for the same key.
    rig.local_hit(800, Tier::Dram);
    rig.answer(vec![rig.candidate(Level::HostDram, 1, 0, 0, &[800], 0)]);
    let local_dram_hit = rig.lookup().unwrap();
    assert_eq!(local_dram_hit.key, rig.key(800));
    assert_eq!(local_dram_hit.tier, Tier::Dram);
    assert!(
        !local_dram_hit.pooled,
        "local DRAM selection must set hit.pooled = false even when the pool ticket has the same key"
    );

    // When local holds only NVMe and the pool holds HostDram for the same key, planner chooses
    // the pool candidate and sets `hit.pooled = true` with the candidate's tier.
    rig.local_hit(800, Tier::Nvme);
    let pool_dram_hit = rig.lookup().unwrap();
    assert_eq!(pool_dram_hit.key, rig.key(800));
    assert_eq!(pool_dram_hit.tier, Tier::Dram);
    assert!(pool_dram_hit.pooled);

    // When only a HostNvme pool candidate is available, `hit.pooled = true` and `hit.tier = Tier::Nvme`.
    rig.local.0.lock().unwrap().hit = None;
    rig.answer(vec![rig.candidate(Level::HostNvme, 2, 0, 0, &[800], 0)]);
    let pool_nvme_hit = rig.lookup().unwrap();
    assert_eq!(pool_nvme_hit.key, rig.key(800));
    assert_eq!(pool_nvme_hit.tier, Tier::Nvme);
    assert!(pool_nvme_hit.pooled);
}

#[test]
fn poll_suppresses_small_rate_recovery_policy_updates_until_threshold() {
    let mut rig = rig_with(Ranking::default());
    // Constructor pushes the initial policy once.
    assert_eq!(rig.local.0.lock().unwrap().policy_updates.len(), 1);
    // Steady polls with unchanged rate push nothing.
    rig.poll();
    rig.poll();
    assert_eq!(rig.local.0.lock().unwrap().policy_updates.len(), 1);

    // Observe a slow HostNvme restore well below seed -> triggers a material (>5%) policy update.
    rig.store
        .active_rates
        .observe(Level::HostNvme, 100 * 1024 * 1024, Duration::from_secs(1));
    rig.poll();
    assert_eq!(rig.local.0.lock().unwrap().policy_updates.len(), 2);

    // Immediate polls while exponential recovery ticks smoothly forward (<5% change) must NOT push.
    for _ in 0..10 {
        rig.poll();
    }
    assert_eq!(rig.local.0.lock().unwrap().policy_updates.len(), 2);

    // A material recovery (>= 5% rate change) pushes an updated policy once.
    rig.store
        .active_rates
        .observe(Level::HostNvme, 200 * 1024 * 1024, Duration::from_secs(1));
    rig.poll();
    assert_eq!(rig.local.0.lock().unwrap().policy_updates.len(), 3);
}

#[test]
fn pool_admission_and_spill_use_active_rates_while_stats_keep_wall_rates() {
    let mut rig = rig_with(Ranking::default());
    rig.answer(vec![rig.candidate(Level::HostNvme, 1, 0, 0, &[800], 0)]);
    let hit = rig.lookup().unwrap();
    let bytes = hit.bytes;
    let ticket = rig.ticket(&hit);
    rig.store.fetch(hit, ticket).unwrap();

    // Backdate fetch start so wall elapsed is ~200 ms while 199 ms is excluded copier wait.
    rig.store
        .restores
        .get_mut(&rig.key(800))
        .unwrap()
        .started = Instant::now() - Duration::from_millis(200);
    rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
        id: 1,
        result: Ok(bytes),
        excluded_wait: Duration::from_millis(199),
    });
    assert_eq!(fetched(&rig.poll()), [(rig.key(800), true)]);

    // Wall-clock `rates` and `stats().pool_inbound_rates` reflect the 200 ms contention.
    let wall_nvme = rig.store.stats().pool_inbound_rates.unwrap()[2];
    let expected_wall_ceiling = (bytes as f64 / 0.150) * 1.1;
    assert!(
        wall_nvme <= expected_wall_ceiling,
        "wall pool_inbound_rates[HostNvme] ({wall_nvme}) lost wall-clock wait"
    );

    // Online lookup pricing and write-side `pool_spill_policy` both use `active_rates`
    // (~1 ms active -> >> wall rate) so copier-gate contention does not trigger false refusals.
    let active_nvme = rig.store.active_rates.rates()[2];
    assert!(
        active_nvme > wall_nvme * 20.0,
        "active HostNvme rate ({active_nvme}) should stay well above contended wall rate ({wall_nvme})"
    );
    rig.answer(vec![rig.candidate(Level::HostNvme, 1, 0, 0, &[800], 0)]);
    let contended_hit = rig.lookup().unwrap();
    assert!(
        crate::worth_restore(contended_hit.estimated_seconds, 0.100),
        "PooledStore::lookup must price with active_rates: estimated={}s (active_nvme={}, wall_nvme={})",
        contended_hit.estimated_seconds,
        active_nvme,
        wall_nvme
    );
    let policy = rig
        .local
        .0
        .lock()
        .unwrap()
        .policy_updates
        .last()
        .cloned()
        .flatten()
        .expect("expected active pool spill policy");
    assert!(
        policy.level == Level::HostNvme
            && (policy.rate_bytes_per_sec - active_nvme).abs() <= active_nvme * 0.01,
        "pool_spill_policy ({policy:?}) should track active_rates ({active_nvme}), not wall ({wall_nvme})"
    );

    // Genuinely slow pool transfers (zero excluded_wait) still degrade active_rates and reject.
    for fetch_id in 2..=4u64 {
        rig.answer(vec![rig.candidate(Level::HostNvme, 1, 0, 0, &[800], 0)]);
        let h = rig.lookup().unwrap();
        let t = rig.ticket(&h);
        rig.store.fetch(h, t).unwrap();
        rig.store
            .restores
            .get_mut(&rig.key(800))
            .unwrap()
            .started = Instant::now() - Duration::from_millis(200);
        rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
            id: fetch_id,
            result: Ok(bytes),
            excluded_wait: Duration::ZERO,
        });
        assert_eq!(fetched(&rig.poll()), [(rig.key(800), true)]);
    }
    rig.answer(vec![rig.candidate(Level::HostNvme, 1, 0, 0, &[800], 0)]);
    let slow_hit = rig.lookup().unwrap();
    assert!(
        !crate::worth_restore(slow_hit.estimated_seconds, 0.100),
        "genuine slow pool transfer must still fail worth_restore: estimated={}s",
        slow_hit.estimated_seconds
    );
}

#[test]
fn pooled_store_forwards_gpu_evictions_and_loss_to_inner_store() {
    let mut rig = rig();
    let evicted = rig.key(32);
    let heir = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: crate::testing::Ids::new().next(),
        key: rig.key(64),
        ancestors: vec![rig.key(16)],
        bucket: [0; 16],
        chain_pages: vec![PageId(0), PageId(1), PageId(2), PageId(3)],
        tail_pages: 2,
        slot: StateSlotId(1),
        prefill_saved_ns: 0,
    };
    rig.store.evicted(evicted, Some(&heir));
    rig.store.evictions_lost();
    let state = rig.local.0.lock().unwrap();
    assert_eq!(state.evicted, vec![(evicted, Some(heir.key))]);
    assert_eq!(state.evictions_lost, 1);
}

#[test]
fn shutdown_drain_advances_without_sleeping_when_puts_complete() {
    let mut rig = rig();
    rig.ready(true);
    rig.pool.lock().unwrap().auto_complete_puts = true;
    let total = 20u64;
    let retiring: Vec<_> = (1..=total)
        .map(|n| {
            let mut r = rig.retiring(n);
            r.tier = Tier::Dram;
            r
        })
        .collect();
    {
        let mut local = rig.local.0.lock().unwrap();
        local.drain_records = Some(total as usize);
        local.decrement_drain_on_retire = true;
        local.retiring = retiring;
    }
    rig.store.drain_on_shutdown = Duration::from_secs(10);
    let started = Instant::now();
    rig.store.close().unwrap();
    let elapsed = started.elapsed();
    let pool = rig.pool.lock().unwrap();
    assert_eq!(pool.puts.len(), total as usize);
    assert!(
        pool.wait_calls <= 1,
        "ready put completions must advance immediately without sleeping between rounds (wait_calls={})",
        pool.wait_calls
    );
    assert!(
        elapsed < Duration::from_millis(200),
        "pipelined shutdown drain with ready puts took unexpectedly long: {elapsed:?}"
    );
}

#[test]
fn shutdown_drain_parks_in_wait_events_and_wakes_on_delayed_put() {
    let mut rig = rig();
    rig.ready(true);
    let cv = Arc::new(Condvar::new());
    let (put_tx, put_rx) = std::sync::mpsc::channel();
    {
        let mut pool = rig.pool.lock().unwrap();
        pool.event_ready = Some(Arc::clone(&cv));
        pool.put_tx = Some(put_tx);
    }
    let total = 6u64;
    let retiring: Vec<_> = (1..=total)
        .map(|n| {
            let mut r = rig.retiring(n);
            r.tier = Tier::Dram;
            r
        })
        .collect();
    {
        let mut local = rig.local.0.lock().unwrap();
        local.drain_records = Some(total as usize);
        local.decrement_drain_on_retire = true;
        local.retiring = retiring;
    }
    let pool_bg = Arc::clone(&rig.pool);
    let cv_bg = Arc::clone(&cv);
    let responder = std::thread::spawn(move || {
        for _ in 0..total {
            let id = put_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            std::thread::sleep(Duration::from_millis(5));
            pool_bg.lock().unwrap().events.push(PoolEvent::Put {
                id,
                outcome: stored(),
            });
            cv_bg.notify_all();
        }
    });
    rig.store.drain_on_shutdown = Duration::from_secs(10);
    let started = Instant::now();
    rig.store.close().unwrap();
    let elapsed = started.elapsed();
    responder.join().unwrap();
    let pool = rig.pool.lock().unwrap();
    assert_eq!(pool.puts.len(), total as usize);
    assert!(
        pool.wait_calls >= 1 && pool.wait_calls <= total as usize + 2,
        "delayed puts should block in wait_events without busy-spinning (wait_calls={})",
        pool.wait_calls
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "delayed put wakeups should finish promptly (elapsed={elapsed:?})"
    );
}

#[test]
fn can_fetch_delegates_local_hits_and_allows_planned_pool_hits() {
    let mut rig = rig();
    rig.ready(true);
    rig.local_hit(3 * PT, Tier::Nvme);
    let local_hit = rig.lookup().unwrap();
    assert!(!local_hit.pooled);
    rig.local.0.lock().unwrap().fetch_busy = true;
    assert!(!rig.store.can_fetch(&local_hit));
    rig.local.0.lock().unwrap().fetch_busy = false;
    assert!(rig.store.can_fetch(&local_hit));

    // A planned remote pool hit remains fetchable even when local disk slots are full.
    rig.local.0.lock().unwrap().hit = None;
    rig.answer(vec![rig.candidate(Level::NeighbourGpu, 2, 0, 0, &[5 * PT], 10)]);
    let pool_hit = rig.lookup().unwrap();
    assert!(pool_hit.pooled);
    rig.local.0.lock().unwrap().fetch_busy = true;
    assert!(rig.store.can_fetch(&pool_hit));
}
