/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A host store attached to a pool.
//!
//! [`PooledStore`] wraps the local host store and a [`PoolClient`]. Local
//! behaviour is the wrapped store's. On top of it: GPU holdings are announced
//! and their evictions reported, pool lookups run while a request queues, a
//! restore may take its pages from the pool, and exports reach the model
//! worker through `poll`.
//!
//! A restore uses one source. A failed pool copy may use this host's own copy
//! of the same endpoint, after the pool's writes have drained.

use crate::shared::Tier;
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use crate::{
    Error, ExportChain, ExportId, ExportRefusal, History, HostHit, HostStore, InboundTicket,
    PrefixKey, PublishedCheckpoint, Result, StoreEvent, StoreOutcome, StoreReason, StoreStats,
    index::Match,
    levels::{Level, Ranking},
    plan::{self, Identity, Plan, Request, SourceId},
};

use super::{
    announce::{Announcer, IndexEntry},
    cascade::Cascade,
    client::PoolClient,
    exporter::HostPin,
    lookup::{LookupState, LookupTicket},
    shared::{FetchPart, PoolEvent, PoolFetch, PutOutcome, PutRequest},
    types::{PoolCandidate, SourceRef},
};

/// What the store uses of the pool client. [`PoolClient`] is the implementation;
/// tests of the store's planning and sequencing substitute a recording one.
pub trait PoolPort {
    fn begin_lookup(&self, history: &dyn History, resident: u64) -> LookupTicket;
    fn fetch(&mut self, fetch: PoolFetch) -> Result<u64>;
    fn poll(&mut self, events: &mut Vec<PoolEvent>) -> Result<()>;
    fn saved(&self, entry: IndexEntry);
    fn evicted(&self, key: PrefixKey, tier: Tier, heir: Option<IndexEntry>);
    fn evictions_lost(&self);
    fn put(&mut self, request: PutRequest) -> Result<u64>;
    fn cancel_put(&mut self, id: u64);
    fn announcer(&self) -> Announcer;
    fn host_pinned(&mut self, export: ExportId, pin: Box<dyn HostPin>);
    fn export_pinned(&mut self, export: ExportId, chain: ExportChain);
    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal);
    /// Whether a put can be accepted now: the session is open and the manager ready.
    fn ready(&self) -> bool;
    /// Block up to `timeout` until at least one pool event is ready.
    /// Default fallback sleeps up to 1ms for test doubles without a condvar.
    fn wait_events(&self, timeout: Duration) -> bool {
        if !timeout.is_zero() {
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
        }
        false
    }
    /// True when the manager is on another host (`CopyMode::DataChannel`), so
    /// pool NVMe spills are priced at `Level::RemoteNvme` rather than `Level::HostNvme`.
    fn remote_manager(&self) -> bool {
        false
    }
    fn close(&mut self) -> Result<()>;
}

impl PoolPort for PoolClient {
    fn begin_lookup(&self, history: &dyn History, resident: u64) -> LookupTicket {
        PoolClient::begin_lookup(self, history, resident)
    }
    fn fetch(&mut self, fetch: PoolFetch) -> Result<u64> {
        PoolClient::fetch(self, fetch)
    }
    fn poll(&mut self, events: &mut Vec<PoolEvent>) -> Result<()> {
        PoolClient::poll(self, events)
    }
    fn saved(&self, entry: IndexEntry) {
        PoolClient::saved(self, entry)
    }
    fn evicted(&self, key: PrefixKey, tier: Tier, heir: Option<IndexEntry>) {
        PoolClient::evicted(self, key, tier, heir)
    }
    fn evictions_lost(&self) {
        PoolClient::evictions_lost(self)
    }
    fn put(&mut self, request: PutRequest) -> Result<u64> {
        PoolClient::put(self, request)
    }
    fn cancel_put(&mut self, id: u64) {
        PoolClient::cancel_put(self, id)
    }
    fn announcer(&self) -> Announcer {
        PoolClient::announcer(self)
    }
    fn host_pinned(&mut self, export: ExportId, pin: Box<dyn HostPin>) {
        PoolClient::host_pinned(self, export, pin)
    }
    fn export_pinned(&mut self, export: ExportId, chain: ExportChain) {
        PoolClient::export_pinned(self, export, chain)
    }
    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal) {
        PoolClient::export_refused(self, export, reason)
    }
    fn ready(&self) -> bool {
        PoolClient::status(self) == super::shared::PoolStatus::Ready
    }
    fn wait_events(&self, timeout: Duration) -> bool {
        PoolClient::wait_events(self, timeout)
    }
    fn remote_manager(&self) -> bool {
        self.registered_regions()
            .iter()
            .any(|region| region.name == "data-staging")
    }
    fn close(&mut self) -> Result<()> {
        PoolClient::close(self)
    }
}

/// The planner's name for this instance's own tiers.
const LOCAL: SourceId = SourceId(0);
/// A source that lacked headroom is not tried again for this long.
const SKIP: Duration = Duration::from_secs(1);
/// Plans remembered between a lookup and its fetch.
const PLANS: usize = 256;
/// Copies out of the GPU in flight beyond which a publication is declined.
const COPY_QUEUE: usize = 16;
struct Planned {
    plan: Plan,
    local: Option<HostHit>,
    candidate: PoolCandidate,
}
struct Restore {
    tier: Tier,
    ticket: InboundTicket,
    local: Option<HostHit>,
    id: Option<u64>,
    level: Level,
    bytes: u64,
    started: Instant,
}

pub struct PooledStore<S: crate::store::TierStore, P: PoolPort = PoolClient> {
    inner: S,
    pool: P,
    identity: Identity,
    page_tokens: u64,
    page_record_bytes: u64,
    row_record_bytes: u64,
    plans: HashMap<(PrefixKey, u64), Planned>,
    restores: HashMap<PrefixKey, Restore>,
    /// Local fallbacks stay in `restores` to reject duplicates, but `inner` counts them.
    pool_inbound_in_flight: usize,
    rates: Ranking,
    active_rates: Ranking,
    skip: HashMap<(SourceRef, Tier), Instant>,
    inner_events: Vec<StoreEvent>,
    pool_events: Vec<PoolEvent>,
    /// How the puts started through this store ended, until collected.
    puts: Vec<(u64, PutOutcome)>,
    /// Moves of the last local tier's records to the manager.
    cascade: Cascade,
    pub(crate) drain_on_shutdown: Duration,
    collect_cascade_puts: bool,
    /// Restores that were wholly from the pool, which the local tiers did not count.
    pool_fetched: [u64; 3],
    /// Restores that failed in the pool part.
    pool_fetch_failed: u64,
    pub(super) decode: Option<crate::codec_copy::DecodeCounters>,
    /// Bytes the pool parts copied into the device.
    pool_bytes_in: u64,
    /// Last pool spill policy pushed to `self.inner`.
    last_pool_spill_policy: crate::store::PoolSpillPolicy,
}

#[cfg(any(test, feature = "test-support"))]
impl<S: crate::store::TierStore> PooledStore<S, PoolClient> {
    /// Attach `inner` to the pool named by `config`. Starts the pool client's
    /// thread; the store is usable at once and shares nothing until the
    /// session is ready. `copier` is a page copier dedicated to the pool.
    pub fn connect(
        inner: S,
        config: super::client::PoolConfig,
        copier: crate::SharedCopier,
        registrar: std::sync::Arc<dyn crate::HostRegistrar + Send + Sync>,
    ) -> Result<Self> {
        let layout = copier.lock().unwrap().layout().clone();
        let identity = Identity {
            model: config.scope.model_identity,
            layout: config.scope.layout_fingerprint,
        };
        let pool = PoolClient::start(
            config,
            None,
            copier,
            registrar,
            super::Roots::System,
            super::STARTUP_WAIT,
        )?;
        let store = Self::new(inner, pool, identity, &layout);
        Ok(store)
    }
}

fn pool_spill_policy_for(remote_manager: bool, rates: &Ranking) -> crate::store::PoolSpillPolicy {
    let level = if remote_manager {
        Level::RemoteNvme
    } else {
        Level::HostNvme
    };
    let levels = rates.rates();
    let rate_bytes_per_sec = match level {
        Level::HostNvme => levels[2],
        Level::RemoteNvme => levels[3],
        _ => levels[2],
    };
    crate::store::PoolSpillPolicy {
        level,
        rate_bytes_per_sec,
    }
}

impl<S: crate::store::TierStore, P: PoolPort> PooledStore<S, P> {
    pub fn new(mut inner: S, pool: P, identity: Identity, layout: &crate::Layout) -> Self {
        inner.announce_to(pool.announcer());
        let rates = Ranking::default();
        let active_rates = Ranking::default();
        let initial_policy = pool_spill_policy_for(pool.remote_manager(), &active_rates);
        let mut store = Self {
            inner,
            pool,
            identity,
            page_tokens: layout.page_tokens,
            page_record_bytes: layout.page_record_bytes,
            row_record_bytes: layout.row_record_bytes,
            plans: HashMap::new(),
            restores: HashMap::new(),
            pool_inbound_in_flight: 0,
            rates,
            active_rates,
            skip: HashMap::new(),
            inner_events: Vec::new(),
            pool_events: Vec::new(),
            puts: Vec::new(),
            cascade: Cascade::new(layout),
            drain_on_shutdown: Duration::ZERO,
            collect_cascade_puts: false,
            pool_fetched: [0; 3],
            pool_fetch_failed: 0,
            decode: None,
            pool_bytes_in: 0,
            last_pool_spill_policy: initial_policy,
        };
        store.inner.set_pool_spill_policy(Some(initial_policy));
        store
    }

    fn pool_spill_policy(&self) -> crate::store::PoolSpillPolicy {
        pool_spill_policy_for(self.pool.remote_manager(), &self.active_rates)
    }

    fn sync_pool_spill_policy(&mut self) {
        let policy = self.pool_spill_policy();
        if policy.materially_differs_from(&self.last_pool_spill_policy) {
            self.last_pool_spill_policy = policy;
            self.inner.set_pool_spill_policy(Some(policy));
        }
    }

    /// The puts that ended since the last call.
    #[cfg(any(test, feature = "test-support"))]
    pub fn take_puts(&mut self) -> Vec<(u64, PutOutcome)> {
        std::mem::take(&mut self.puts)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn pool(&self) -> &P {
        &self.pool
    }

    // ---- publication -----------------------------------------------------------

    /// Queue a copy into the first host tier, bounded by the copy queue.
    fn copy_out(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        if self.inner.stats().outbound_in_flight >= COPY_QUEUE {
            return Ok(StoreOutcome::Retry(StoreReason::Queue));
        }
        self.inner.store(checkpoint)
    }

    // ---- lookup ---------------------------------------------------------------

    /// The local hit as a planner candidate.
    fn local_candidate(&self, hit: &HostHit) -> Option<plan::Candidate> {
        let pt = self.page_tokens;
        let mut nodes = Vec::with_capacity(hit.chain.nodes.len());
        let mut previous: Option<u64> = None;
        for (index, key) in hit.chain.nodes.iter().enumerate() {
            let end = key.consumed_tokens / pt;
            let tail = match previous {
                None => hit.chain.skip_pages as u64 + end.checked_sub(hit.resident_tokens / pt)?,
                Some(before) => end.checked_sub(before)?,
            };
            nodes.push(plan::ChainNode {
                key: *key,
                tail_pages: tail as usize,
            });
            previous = Some(end);
            let _ = index;
        }
        Some(plan::Candidate {
            level: match hit.tier {
                Tier::Gpu => return None,
                Tier::Dram => Level::HostDram,
                Tier::Nvme => Level::HostNvme,
            },
            source: LOCAL,
            key: hit.key,
            begin_tokens: hit.resident_tokens,
            skip_pages: hit.chain.skip_pages,
            nodes,
        })
    }

    fn usable(&self, now: Instant, candidate: &PoolCandidate) -> bool {
        self.skip
            .get(&(candidate.source.clone(), candidate.tier))
            .is_none_or(|until| now >= *until)
    }

    // ---- restores ---------------------------------------------------------------

    fn fetch_local(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        self.inner.fetch(hit, ticket)
    }

    fn fail(&mut self, key: PrefixKey, error: Error, events: &mut Vec<StoreEvent>) {
        events.push(StoreEvent::Fetched {
            key,
            result: Err(error),
        });
    }
}

impl<S: crate::store::TierStore, P: PoolPort> PooledStore<S, P> {
    fn drain_memory(&mut self) {
        let timeout = std::mem::take(&mut self.drain_on_shutdown);
        if timeout.is_zero() {
            return;
        }
        let Some((records, bytes)) = self.inner.begin_pool_drain() else {
            return;
        };
        eprintln!("prefix cache shutdown drain: records={records} bytes={bytes}");
        let started = Instant::now();
        self.collect_cascade_puts = true;
        let before = self.inner.stats();
        let mut moved = 0;
        let mut events = Vec::new();
        let mut skipped = 0;
        let mut failed = 0;
        let mut stats = before;
        let mut stopped = "done";
        let mut next_progress = started + crate::store::DRAIN_PROGRESS_INTERVAL;
        // Drain only records that still require pool handover; already-persisted
        // clean L1 copies stay resident without stalling shutdown drain.
        while self.inner.pending_pool_drain() != 0
            || stats.outbound_in_flight != 0
            || self.cascade.in_progress() != 0
        {
            if started.elapsed() >= timeout {
                stopped = "deadline";
                break;
            }
            // A pool that cannot accept puts retires nothing, so waiting would last the whole drain time.
            if !self.pool.ready() {
                stopped = "pool_unavailable";
                break;
            }
            let progress = stats.progress;
            let result = self.poll(&mut events);
            for event in events.drain(..) {
                match event {
                    StoreEvent::Deferred { .. } => skipped += 1,
                    StoreEvent::ExportRequested { export, .. } => {
                        self.pool.export_refused(export, ExportRefusal::Busy);
                    }
                    _ => {}
                }
            }
            let mut completed_puts = 0usize;
            for (_, outcome) in self.puts.drain(..) {
                completed_puts += 1;
                match outcome {
                    PutOutcome::Stored { .. } => moved += 1,
                    PutOutcome::Present => skipped += 1,
                    _ => failed += 1,
                }
            }
            stats = self.inner.stats();
            let made_progress = completed_puts > 0 || stats.progress != progress;
            if result.is_err() {
                failed += 1;
                stopped = "poll_failed";
                break;
            }
            let now = Instant::now();
            if now >= next_progress {
                let left = self.inner.pending_pool_drain();
                eprintln!(
                    "prefix cache shutdown drain: progress moved={moved}/{records} skipped={skipped} failed={failed} left={left} elapsed={:?}",
                    now.saturating_duration_since(started),
                );
                next_progress = now + crate::store::DRAIN_PROGRESS_INTERVAL;
            }
            if !made_progress
                && (self.inner.pending_pool_drain() != 0
                    || stats.outbound_in_flight != 0
                    || self.cascade.in_progress() != 0)
            {
                let Some(wait) = timeout.checked_sub(started.elapsed()) else {
                    stopped = "deadline";
                    break;
                };
                let wait = wait.min(crate::store::DRAIN_WAIT_CAP);
                if stats.outbound_in_flight == 0
                    && stats.inbound_in_flight == 0
                    && self.cascade.has_active_puts()
                {
                    self.pool.wait_events(wait);
                } else {
                    std::thread::sleep(wait.min(Duration::from_millis(1)));
                }
            }
        }
        self.collect_cascade_puts = false;
        let left = self.inner.pending_pool_drain();
        skipped += stats.expired[0] - before.expired[0] + stats.dropped[0] - before.dropped[0];
        failed += stats.store_failed - before.store_failed;
        eprintln!(
            "prefix cache shutdown drain: moved={moved} skipped={skipped} failed={failed} left={left} stopped={stopped}"
        );
    }

    fn pool_finished(
        &mut self,
        id: u64,
        result: std::result::Result<u64, super::shared::FetchFailure>,
        excluded_wait: Duration,
        events: &mut Vec<StoreEvent>,
    ) {
        let Some(key) = self
            .restores
            .iter()
            .find(|(_, r)| r.id == Some(id))
            .map(|(key, _)| *key)
        else {
            return;
        };
        let mut restore = self.restores.remove(&key).expect("found");
        self.pool_inbound_in_flight -= 1;
        match result {
            Ok(bytes) => {
                if !restore.ticket.pages.is_empty() {
                    let elapsed = restore.started.elapsed();
                    self.rates.observe(restore.level, restore.bytes, elapsed);
                    self.active_rates.observe(
                        restore.level,
                        restore.bytes,
                        elapsed.saturating_sub(excluded_wait),
                    );
                }
                self.pool_fetched[restore.tier as usize] += 1;
                self.pool_bytes_in += bytes;
                events.push(StoreEvent::Fetched {
                    key,
                    result: Ok(bytes),
                });
            }
            Err(failure) => {
                self.pool_fetch_failed += 1;
                if failure.no_headroom
                    && let Some(source) = failure.source
                {
                    self.skip.insert(source, Instant::now() + SKIP);
                }
                if let Some(hit) = restore.local.take().filter(|hit| hit.key == key)
                    && self.fetch_local(hit, restore.ticket.clone()).is_ok()
                {
                    restore.id = None;
                    self.restores.insert(key, restore);
                    return;
                }
                self.fail(key, failure.error, events);
            }
        }
    }
}

impl<S: crate::store::TierStore, P: PoolPort> HostStore for PooledStore<S, P> {
    fn reused(&mut self, key: PrefixKey) {
        self.inner.reused(key);
    }

    fn pooled(&self) -> bool {
        true
    }
    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        self.lookup_for(None, history, resident, before)
    }

    fn lookup_for(
        &mut self,
        ticket: Option<&LookupTicket>,
        history: &dyn History,
        resident: u64,
        before: u64,
    ) -> Option<HostHit> {
        let local = self.inner.lookup(history, resident, before);
        let Some(ticket) = ticket else {
            return local;
        };
        if ticket.resident() > resident {
            return local;
        }
        let LookupState::Ready(answer) = ticket.state() else {
            return local;
        };
        let now = Instant::now();
        let pool: Vec<_> = answer
            .candidates
            .iter()
            .filter(|c| self.usable(now, c))
            .cloned()
            .collect();
        let mut candidates: Vec<_> = pool.iter().map(|c| c.plan.clone()).collect();
        candidates.extend(local.as_ref().and_then(|hit| self.local_candidate(hit)));
        let Some(plan) = plan::plan(
            &Request {
                history,
                identity: &self.identity,
                page_tokens: self.page_tokens,
                resident,
                before,
            },
            &candidates,
        ) else {
            return None;
        };
        if plan.part.source == LOCAL {
            return local;
        }
        plan.validate(history, self.page_tokens).ok()?;
        let candidate = pool
            .into_iter()
            .find(|c| c.plan.source == plan.part.source && c.plan.key == plan.endpoint())?;
        let bytes = plan.pages() as u64 * self.page_record_bytes + self.row_record_bytes;
        let estimated_seconds = self.active_rates.part_seconds(plan.part.level, bytes);
        if self.active_rates.is_degraded(plan.part.level)
            && let Some(local_hit) = local.as_ref()
            && local_hit.consumed_tokens == plan.endpoint().consumed_tokens
            && local_hit.estimated_seconds < estimated_seconds
        {
            return local;
        }
        let hit = HostHit {
            key: plan.endpoint(),
            consumed_tokens: plan.endpoint().consumed_tokens,
            resident_tokens: resident,
            pages: plan.pages(),
            bytes,
            tier: candidate.tier,
            pooled: true,
            estimated_seconds,
            chain: Match {
                key: plan.endpoint(),
                consumed_tokens: plan.endpoint().consumed_tokens,
                resident_tokens: resident,
                nodes: plan.part.chain.clone(),
                skip_pages: plan.part.first_page,
                pages: plan.pages(),
            },
        };
        if self.plans.len() >= PLANS {
            self.plans.clear();
        }
        self.plans.insert(
            (hit.key, resident),
            Planned {
                plan,
                local,
                candidate,
            },
        );
        Some(hit)
    }

    fn begin_lookup(&mut self, history: &dyn History, resident: u64) -> Option<LookupTicket> {
        Some(self.pool.begin_lookup(history, resident))
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        if self.restores.contains_key(&hit.key) {
            return Err(Error::new("a restore for this prefix key is already in flight"));
        }
        let Some(planned) = hit
            .pooled
            .then(|| self.plans.remove(&(hit.key, hit.resident_tokens)))
            .flatten()
        else {
            return self.fetch_local(hit, ticket);
        };
        self.plans.retain(|(key, _), _| *key != hit.key);
        if ticket.key != hit.key || ticket.pages.len() != planned.plan.pages() {
            return Err(Error::new("the ticket does not match the planned restore"));
        }
        let level = planned.plan.part.level;
        let bytes = hit.bytes;
        let started = Instant::now();
        let tier = planned.candidate.tier;
        let id = self.pool.fetch(PoolFetch {
            id: 0,
            page_tokens: self.page_tokens,
            part: FetchPart {
                candidate: planned.candidate,
                part: planned.plan.part,
                pages: ticket.pages.clone(),
                slot: Some(ticket.slot),
            },
        })?;
        if !ticket.pages.is_empty() {
            self.rates.started(level);
            self.active_rates.started(level);
        }
        self.pool_inbound_in_flight += 1;
        self.restores.insert(
            hit.key,
            Restore {
                tier,
                ticket,
                local: planned.local,
                id: Some(id),
                level,
                bytes,
                started,
            },
        );
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        let now = Instant::now();
        self.skip.retain(|_, until| *until > now);
        self.sync_pool_spill_policy();
        let mut inner_events = std::mem::take(&mut self.inner_events);
        let inner = self.inner.poll(&mut inner_events);
        for event in inner_events.drain(..) {
            if let StoreEvent::Fetched { key, .. } = &event {
                if self.restores.get(key).is_some_and(|r| r.id.is_none()) {
                    self.restores.remove(key);
                }
            }
            events.push(event);
        }
        self.inner_events = inner_events;
        let mut pool_events = std::mem::take(&mut self.pool_events);
        let pool = self.pool.poll(&mut pool_events);
        if !pool_events.is_empty() {
            self.cascade.progress();
        }
        for event in pool_events.drain(..) {
            match event {
                PoolEvent::Export(request) if request.tier == Tier::Gpu => {
                    events.push(StoreEvent::ExportRequested {
                        export: request.export,
                        key: request.key,
                        begin_tokens: request.begin_tokens,
                        want_row: request.want_row,
                        reserved_bytes: request.reserved_bytes,
                    })
                }
                PoolEvent::Export(request) => match self.inner.pin_export(
                    request.tier,
                    request.key,
                    request.begin_tokens,
                    request.want_row,
                ) {
                    Ok(pin) => self.pool.host_pinned(request.export, pin),
                    Err(reason) => self.pool.export_refused(request.export, reason),
                },
                PoolEvent::ExportEnded { export } => {
                    events.push(StoreEvent::ExportEnded { export })
                }
                PoolEvent::Fetched {
                    id,
                    result,
                    excluded_wait,
                } => self.pool_finished(id, result, excluded_wait, events),
                PoolEvent::Put { id, outcome } => {
                    if !self.cascade.ended(&mut self.inner, id, &outcome) || self.collect_cascade_puts {
                        self.puts.push((id, outcome));
                    }
                }
                PoolEvent::Status(_) => {}
            }
        }
        self.pool_events = pool_events;
        self.sync_pool_spill_policy();
        self.cascade.pump(&mut self.inner, &mut self.pool);
        inner.and(pool)
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        // Announce the GPU holding before starting its host copy.
        PoolPort::saved(
            &self.pool,
            IndexEntry {
                key: checkpoint.key,
                parent: checkpoint.parent(),
                bucket: checkpoint.bucket,
                tail_pages: checkpoint.tail_pages as u32,
                row: true,
                tier: Tier::Gpu,
                bytes: checkpoint.tail_pages as u64 * self.page_record_bytes
                    + self.row_record_bytes,
                packed: false,
                required_profiles: Vec::new(),
            },
        );
        self.copy_out(checkpoint)
    }

    fn can_retry_slabs(&self, checkpoint: &PublishedCheckpoint) -> bool {
        self.inner.can_retry_slabs(checkpoint)
    }

    fn can_fetch(&self, hit: &HostHit) -> bool {
        if hit.pooled && self.plans.contains_key(&(hit.key, hit.resident_tokens)) {
            true
        } else {
            self.inner.can_fetch(hit)
        }
    }

    fn inbound_in_flight(&self) -> usize {
        self.inner.inbound_in_flight() + self.pool_inbound_in_flight
    }

    fn stats(&self) -> StoreStats {
        let mut stats = self.inner.stats();
        if let Some(counters) = &self.decode {
            let pool = *counters.lock().unwrap();
            stats.decode.original_bytes += pool.original_bytes;
            stats.decode.stored_bytes += pool.stored_bytes;
            stats.decode.transform_ns += pool.transform_ns;
            stats.decode.failed_windows += pool.failed_windows;
            stats.decode.stored_failures += pool.stored_failures;
            stats.decode.original_failures += pool.original_failures;
        }
        stats.inbound_in_flight += self.pool_inbound_in_flight;
        stats.fetched += self.pool_fetched.iter().sum::<u64>();
        for (count, pool) in stats.restores_by_tier.iter_mut().zip(self.pool_fetched) {
            *count += pool;
        }
        stats.refusal_drops = self.cascade.refusal_drops;
        stats.retirement_paths = self.cascade.paths;
        stats.retirement_latency_buckets = self.cascade.latency_buckets;
        stats.retirement_max_depth = self.cascade.max_depth;
        stats.retirement_ns = self.cascade.latency_ns;
        stats.retirement_max_ns = self.cascade.max_latency_ns;
        stats.deeper_link_records[1] += self.cascade.deeper_link_records;
        stats.deeper_link_pages[1] += self.cascade.deeper_link_pages;
        for reason in 0..crate::RootReason::COUNT {
            stats.root_records[1][reason] += self.cascade.root_records[reason];
            stats.root_pages[1][reason] += self.cascade.root_pages[reason];
        }
        stats.fetch_failed += self.pool_fetch_failed;
        stats.bytes_in += self.pool_bytes_in;
        for (index, count) in self.cascade.dropped.iter().enumerate() {
            stats.dropped[6 + index] += count;
        }
        stats.pool_inbound_rates = Some(self.rates.rates());
        stats
    }

    fn close(&mut self) -> Result<()> {
        self.inner.drain_on_shutdown();
        self.drain_memory();
        let pool = PoolPort::close(&mut self.pool);
        let inner = self.inner.close();
        pool.and(inner)
    }

    fn export_pinned(&mut self, export: ExportId, chain: ExportChain) -> Result<()> {
        PoolPort::export_pinned(&mut self.pool, export, chain);
        Ok(())
    }

    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal) {
        PoolPort::export_refused(&mut self.pool, export, reason);
    }

    fn evictions_lost(&mut self) {
        self.inner.evictions_lost();
        PoolPort::evictions_lost(&self.pool);
    }

    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        self.inner.compacted(evicted, heir);
    }

    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        self.inner.evicted(key, heir);
        PoolPort::evicted(
            &self.pool,
            key,
            Tier::Gpu,
            heir.map(|heir| IndexEntry {
                key: heir.key,
                parent: heir.parent(),
                bucket: heir.bucket,
                tail_pages: heir.tail_pages as u32,
                row: true,
                tier: Tier::Gpu,
                bytes: heir.tail_pages as u64 * self.page_record_bytes + self.row_record_bytes,
                packed: false,
                required_profiles: Vec::new(),
            }),
        );
    }
}

#[cfg(test)]
mod tests;
