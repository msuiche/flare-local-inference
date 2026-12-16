/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared segment handles and staging windows for concurrent device fetches.
//!
//! Concurrent [`Staged::fetch`](super::Staged) jobs reading the same immutable
//! record file share one open file handle and coalesce
//! [`WINDOW_PAGES`](super::WINDOW_PAGES)-aligned raw staging windows and v4
//! packed `ReadPacked` buffers until every attached follower's asynchronous GPU
//! upload finishes.

use std::{
    collections::{HashMap, HashSet, VecDeque, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    path::Path,
    sync::Arc,
};

use crate::{Error, InboundTicket, JobId, Layout, PageId, Result, StateSlotId};

use super::{
    Buffers, FetchSegment, Owner, Resources, TransportEvent, WINDOWS_IN_FLIGHT, WindowPlan,
    copier::{self, Direction},
    disk::{self, Operation},
    invalid, is_packed_content_error, lock, plan_windows,
    record::Header,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct SharedSegmentId(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SharedWindowId(u64);

/// Reference-counted record header wrapper with a precomputed deterministic
/// hash and pointer-equality fast path.
#[derive(Clone, Debug)]
pub(super) struct HeaderIdentity {
    header: Arc<Header>,
    hash: u64,
}

impl HeaderIdentity {
    pub(super) fn new(header: Arc<Header>) -> Self {
        let mut hasher = DefaultHasher::new();
        header.hash(&mut hasher);
        Self {
            header,
            hash: hasher.finish(),
        }
    }

    pub(super) fn header(&self) -> &Header {
        &self.header
    }
}

impl PartialEq for HeaderIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && (Arc::ptr_eq(&self.header, &other.header) || *self.header == *other.header)
    }
}

impl Eq for HeaderIdentity {}

impl Hash for HeaderIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SegmentKey {
    path: Arc<Path>,
    expected: HeaderIdentity,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct WindowKey {
    segment: SegmentKey,
    first: u32,
    count: usize,
    row: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SharedFileState {
    /// No `disk::Job::Open` has been submitted yet.
    Unopened,
    /// `disk::Job::Open` is in flight; pipelined reads may already be submitted.
    Opening,
    /// `disk::Job::Open` succeeded and the record file stays open on the disk thread.
    Opened,
    /// `disk::Job::Close` is in flight; no new followers or reads may attach.
    Closing,
    /// Closed cleanly, or `Open` failed before creating a disk-thread reader entry.
    Closed,
}

/// A record file opened once and shared across concurrent device fetches whose
/// path and expected header match exactly.
struct SharedSegment {
    disk: Option<JobId>,
    key: SegmentKey,
    state: SharedFileState,
    /// Submitted disk jobs (`Open`, `ReadPages`, `ReadRow`, `ReadPacked`, `Close`) awaiting replies.
    disk_outstanding: usize,
    next_disk_window: u32,
    pending_page_reads: HashMap<u32, SharedWindowId>,
    pending_packed_reads: HashMap<u32, SharedWindowId>,
    /// `disk::Job::ReadRow` carries no window id; replies arrive in FIFO order on `disk`.
    pending_row_reads: VecDeque<SharedWindowId>,
    open_error: Option<Error>,
    users: HashSet<JobId>,
}

impl SharedSegment {
    fn reusable(&self) -> bool {
        self.open_error.is_none()
            && matches!(
                self.state,
                SharedFileState::Unopened | SharedFileState::Opening | SharedFileState::Opened
            )
    }

    fn disk_settled(&self) -> bool {
        self.state == SharedFileState::Unopened
            || (self.state == SharedFileState::Closed && self.disk_outstanding == 0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SharedWindowPhase {
    Reading,
    Read,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct WindowFollower {
    record: JobId,
    plan_index: usize,
}

impl WindowFollower {
    fn matches(self, record: JobId, plan_index: usize) -> bool {
        self.record == record && self.plan_index == plan_index
    }
}

/// One staged read window shared across concurrent device fetches.
///
/// Its `SlabPool` slots or v4 `packed_buf` remain retained until every
/// in-flight disk read and every attached follower's GPU upload have completed
/// (`followers.is_empty() && disk_referenced == 0 && upload_referenced == 0`).
struct SharedWindow {
    segment: SharedSegmentId,
    key: WindowKey,
    buffers: Buffers,
    packed_buf: Option<Arc<Vec<u8>>>,
    phase: SharedWindowPhase,
    error: Option<Error>,
    pages_submitted: bool,
    row_submitted: bool,
    #[cfg(any(test, feature = "test-support"))]
    disk_read_counted: bool,
    /// In-flight `ReadPages`, `ReadRow`, or `ReadPacked` jobs populating this window.
    disk_referenced: usize,
    /// In-flight `copier::Job` uploads reading from `buffers` or `packed_buf`.
    upload_referenced: usize,
    /// Bytes read from disk for this window, credited to each follower.
    read_bytes: u64,
    followers: Vec<WindowFollower>,
}

#[derive(Clone, Copy, Debug)]
struct DeviceActiveWindow {
    plan_index: usize,
    shared: SharedWindowId,
    copier_wait_started: bool,
    upload_submitted: bool,
    upload_done: bool,
}

struct DeviceSegmentRef {
    segment: SegmentKey,
    /// `None` for zero-window segments that contribute neither pages nor a row.
    shared: Option<SharedSegmentId>,
}

/// One device fetch (`Staged::fetch`) executing aligned windows out of order
/// over shared open segments and shared staging windows.
struct DeviceInbound {
    segments: Vec<DeviceSegmentRef>,
    pages: Vec<PageId>,
    slot: StateSlotId,
    plans: Vec<WindowPlan>,
    started: Vec<bool>,
    active: Vec<DeviceActiveWindow>,
    done: usize,
    bytes: u64,
    copier_wait: copier::CopierWaitTracker,
    error: Option<Error>,
}

impl DeviceInbound {
    fn new(
        segments: Vec<DeviceSegmentRef>,
        pages: Vec<PageId>,
        slot: StateSlotId,
        plans: Vec<WindowPlan>,
    ) -> Self {
        let started = vec![false; plans.len()];
        Self {
            segments,
            pages,
            slot,
            plans,
            started,
            active: Vec::with_capacity(WINDOWS_IN_FLIGHT),
            done: 0,
            bytes: 0,
            copier_wait: copier::CopierWaitTracker::default(),
            error: None,
        }
    }

    fn window_key(&self, plan_index: usize) -> WindowKey {
        let plan = self.plans[plan_index];
        WindowKey {
            segment: self.segments[plan.segment].segment.clone(),
            first: plan.first,
            count: plan.count,
            row: plan.row,
        }
    }

    fn has_unstarted_packed(&self) -> bool {
        self.plans.iter().enumerate().any(|(idx, plan)| {
            !self.started[idx]
                && self.segments[plan.segment]
                    .segment
                    .expected
                    .header()
                    .packed
                    .is_some()
        })
    }

    fn fail(&mut self, error: Error) {
        self.error.get_or_insert(error);
    }
}

/// Price and address a raw device window from the same mapped layout.
/// The row starts on a slot boundary even after a partial group of pages.
struct RawWindow {
    page_bytes: usize,
    per_slot: usize,
    page_slots: usize,
    row_slots: usize,
}

impl RawWindow {
    fn new(layout: &Layout, header: &Header, plan: WindowPlan) -> Self {
        let replication = header.replication();
        let (page_bytes, per_slot) = if replication.pages {
            let share = layout.page_share(0);
            (share, (layout.page_record_bytes / share) as usize)
        } else {
            (layout.page_record_bytes, 1)
        };
        let row_slots = if !plan.row {
            0
        } else if replication.row {
            layout.row_share(0).div_ceil(layout.page_record_bytes) as usize
        } else {
            layout.row_slots()
        };
        Self {
            page_bytes: page_bytes as usize,
            per_slot,
            page_slots: plan.count.div_ceil(per_slot),
            row_slots,
        }
    }

    fn slots(&self) -> usize {
        self.page_slots + self.row_slots
    }
}

fn allocate_raw(resources: &mut Resources, header: &Header, plan: WindowPlan) -> Option<Buffers> {
    if !header.replicated() {
        return resources.allocate(plan.count, plan.row);
    }
    let pool = resources.pool.as_ref()?;
    let raw = RawWindow::new(lock(&resources.transfers).layout(), header, plan);
    let mut slots = pool.allocate(raw.slots())?;
    let row = plan.row.then(|| slots.split_off(raw.page_slots));
    let pages = (0..plan.count)
        .map(|i| pool.slot_address(slots[i / raw.per_slot]) + (i % raw.per_slot) * raw.page_bytes)
        .collect();
    Some(Buffers {
        pages,
        row: row.as_ref().map(|slots| pool.addresses(slots)),
        slots: Some((slots, row)),
    })
}

/// Coalescing state machine for concurrent device fetches on [`Staged`](super::Staged).
pub(super) struct DeviceCoalescer {
    device_inbound: HashMap<JobId, DeviceInbound>,
    shared_segments: HashMap<SharedSegmentId, SharedSegment>,
    shared_windows: HashMap<SharedWindowId, SharedWindow>,
    window_index: HashMap<WindowKey, SharedWindowId>,
    next_shared_segment: u64,
    next_shared_window: u64,
    #[cfg(test)]
    demand_builds: u64,
}

impl DeviceCoalescer {
    pub(super) fn new() -> Self {
        Self {
            device_inbound: HashMap::new(),
            shared_segments: HashMap::new(),
            shared_windows: HashMap::new(),
            window_index: HashMap::new(),
            next_shared_segment: 1,
            next_shared_window: 1,
            #[cfg(test)]
            demand_builds: 0,
        }
    }

    pub(super) fn contains(&self, id: JobId) -> bool {
        self.device_inbound.contains_key(&id)
    }

    pub(super) fn in_flight(&self) -> usize {
        self.device_inbound.len()
    }

    pub(super) fn busy(&self) -> bool {
        !self.device_inbound.is_empty()
            || !self.shared_segments.is_empty()
            || !self.shared_windows.is_empty()
    }

    pub(super) fn leaked_shared(&self) -> usize {
        self.shared_segments.len() + self.shared_windows.len()
    }

    #[cfg(test)]
    pub(super) fn settled(&self) -> bool {
        self.device_inbound.is_empty()
            && self.shared_segments.is_empty()
            && self.shared_windows.is_empty()
            && self.window_index.is_empty()
    }

    #[cfg(test)]
    pub(super) fn demand_builds(&self) -> u64 {
        self.demand_builds
    }

    pub(super) fn forget_referenced_packed(&mut self) {
        for win in self.shared_windows.values_mut() {
            if win.upload_referenced > 0 {
                std::mem::forget(win.packed_buf.take());
            }
        }
    }

    fn staged_slots(&self) -> usize {
        self.shared_windows
            .values()
            .map(|win| win.buffers.slot_count())
            .sum()
    }

    fn next_shared_segment_id(&mut self) -> SharedSegmentId {
        let id = SharedSegmentId(self.next_shared_segment);
        self.next_shared_segment += 1;
        id
    }

    fn next_shared_window_id(&mut self) -> SharedWindowId {
        let id = SharedWindowId(self.next_shared_window);
        self.next_shared_window += 1;
        id
    }

    fn acquire_shared_segment(
        &mut self,
        user: JobId,
        key: SegmentKey,
    ) -> (SharedSegmentId, SegmentKey) {
        let existing = self
            .shared_segments
            .iter()
            .filter(|(_, seg)| seg.reusable() && seg.key == key)
            .min_by_key(|&(&id, _)| id)
            .map(|(&id, seg)| (id, seg.key.clone()));
        if let Some((seg_id, shared_key)) = existing {
            self.shared_segments
                .get_mut(&seg_id)
                .unwrap()
                .users
                .insert(user);
            return (seg_id, shared_key);
        }
        let seg_id = self.next_shared_segment_id();
        let mut users = HashSet::new();
        users.insert(user);
        self.shared_segments.insert(
            seg_id,
            SharedSegment {
                disk: None,
                key: key.clone(),
                state: SharedFileState::Unopened,
                disk_outstanding: 0,
                next_disk_window: 0,
                pending_page_reads: HashMap::new(),
                pending_packed_reads: HashMap::new(),
                pending_row_reads: VecDeque::new(),
                open_error: None,
                users,
            },
        );
        (seg_id, key)
    }

    pub(super) fn start_fetch(
        &mut self,
        id: JobId,
        plan: Vec<FetchSegment>,
        ticket: &InboundTicket,
    ) -> Result<()> {
        let pages: usize = plan.iter().map(|segment| segment.pages as usize).sum();
        if pages != ticket.pages.len() {
            return Err(invalid(format!(
                "fetch plan covers {pages} pages; the ticket reserved {}",
                ticket.pages.len()
            )));
        }
        let rows = plan.iter().filter(|segment| segment.row).count();
        if rows != 1 || !plan.last().is_some_and(|segment| segment.row) {
            return Err(invalid(
                "fetch plan must take the row from its last record only",
            ));
        }
        let plans = plan_windows(
            plan.iter()
                .map(|segment| (segment.first_page, segment.pages as usize, segment.row)),
            true,
        );
        let mut segments = Vec::with_capacity(plan.len());
        for (index, segment) in plan.into_iter().enumerate() {
            let key = SegmentKey {
                path: Arc::from(segment.path),
                expected: HeaderIdentity::new(Arc::new(segment.header)),
            };
            let has_windows = plans.iter().any(|window| window.segment == index);
            let (shared, segment) = if has_windows {
                let (seg_id, shared_key) = self.acquire_shared_segment(id, key);
                (Some(seg_id), shared_key)
            } else {
                (None, key)
            };
            segments.push(DeviceSegmentRef { segment, shared });
        }
        self.device_inbound.insert(
            id,
            DeviceInbound::new(segments, ticket.pages.clone(), ticket.slot, plans),
        );
        Ok(())
    }

    fn unindex_window(
        window_index: &mut HashMap<WindowKey, SharedWindowId>,
        key: &WindowKey,
        id: SharedWindowId,
    ) {
        if window_index.get(key) == Some(&id) {
            window_index.remove(key);
        }
    }

    fn fail_segment_users(&mut self, seg_id: SharedSegmentId, error: &Error) {
        let users: Vec<JobId> = self
            .shared_segments
            .get(&seg_id)
            .map(|seg| seg.users.iter().copied().collect())
            .unwrap_or_default();
        for user in users {
            if let Some(record) = self.device_inbound.get_mut(&user) {
                record.fail(error.clone());
            }
        }
        let mut window_followers = Vec::new();
        for (&win_id, win) in &mut self.shared_windows {
            if win.segment == seg_id && win.phase == SharedWindowPhase::Reading {
                win.phase = SharedWindowPhase::Failed;
                win.error.get_or_insert_with(|| error.clone());
                Self::unindex_window(&mut self.window_index, &win.key, win_id);
                window_followers.extend(win.followers.iter().map(|f| f.record));
            }
        }
        for record_id in window_followers {
            if let Some(record) = self.device_inbound.get_mut(&record_id) {
                record.fail(error.clone());
            }
        }
    }

    fn fail_window(&mut self, win_id: SharedWindowId, error: Error) {
        let Some(win) = self.shared_windows.get_mut(&win_id) else {
            return;
        };
        win.phase = SharedWindowPhase::Failed;
        Self::unindex_window(&mut self.window_index, &win.key, win_id);
        let err = win.error.get_or_insert(error).clone();
        let followers: Vec<JobId> = win.followers.iter().map(|f| f.record).collect();
        for record_id in followers {
            if let Some(record) = self.device_inbound.get_mut(&record_id) {
                record.fail(err.clone());
            }
        }
    }

    pub(super) fn apply_disk(&mut self, seg_id: SharedSegmentId, reply: disk::Reply) {
        let target_window = {
            let Some(seg) = self.shared_segments.get_mut(&seg_id) else {
                return;
            };
            seg.disk_outstanding = seg.disk_outstanding.saturating_sub(1);
            match reply.operation {
                Operation::Open => match reply.result {
                    Ok(()) => {
                        seg.state = SharedFileState::Opened;
                        return;
                    }
                    Err(error) => {
                        let err = error.with_record_read();
                        seg.state = SharedFileState::Closed;
                        let err = seg.open_error.get_or_insert(err).clone();
                        self.fail_segment_users(seg_id, &err);
                        return;
                    }
                },
                Operation::ReadPages => seg.pending_page_reads.remove(&reply.window),
                Operation::ReadPacked => seg.pending_packed_reads.remove(&reply.window),
                Operation::ReadRow => seg.pending_row_reads.pop_front(),
                Operation::Close => {
                    seg.state = SharedFileState::Closed;
                    return;
                }
                _ => return,
            }
        };
        let Some(win_id) = target_window else {
            return;
        };
        let failed = {
            let Some(win) = self.shared_windows.get_mut(&win_id) else {
                return;
            };
            win.disk_referenced = win.disk_referenced.saturating_sub(1);
            if reply.operation == Operation::ReadPacked {
                win.packed_buf = reply.payload;
            }
            match reply.result {
                Ok(()) => {
                    win.read_bytes += reply.bytes;
                    if win.phase == SharedWindowPhase::Reading
                        && win.pages_submitted
                        && win.row_submitted
                        && win.disk_referenced == 0
                    {
                        win.phase = SharedWindowPhase::Read;
                    }
                    None
                }
                Err(error) => Some(error.with_record_read()),
            }
        };
        if let Some(err) = failed {
            self.fail_window(win_id, err);
        }
    }

    pub(super) fn apply_transfer(&mut self, reply: copier::Reply) {
        let Some(record) = self.device_inbound.get_mut(&reply.id) else {
            return;
        };
        let Some(active) = record
            .active
            .iter_mut()
            .find(|active| active.plan_index as u32 == reply.window)
        else {
            return;
        };
        active.upload_done = true;
        record
            .copier_wait
            .on_reply(reply.result.is_ok(), reply.active_elapsed);
        let shared_id = active.shared;
        let mut packed_has_buf = false;
        if let Some(win) = self.shared_windows.get_mut(&shared_id) {
            win.upload_referenced = win.upload_referenced.saturating_sub(1);
            packed_has_buf = win.packed_buf.is_some();
        }
        if let Err(error) = reply.result {
            if packed_has_buf && is_packed_content_error(&error) {
                let err = error.with_record_read();
                record.fail(err.clone());
                self.fail_window(shared_id, err);
            } else {
                record.fail(error);
            }
        }
    }

    fn find_reusable_window(&self, key: &WindowKey) -> Option<(SharedWindowId, SharedWindowPhase)> {
        let &win_id = self.window_index.get(key)?;
        let win = self.shared_windows.get(&win_id)?;
        let reusable = match win.phase {
            SharedWindowPhase::Read => true,
            SharedWindowPhase::Reading => {
                self.shared_segments.get(&win.segment).is_some_and(|seg| {
                    seg.open_error.is_none()
                        && matches!(
                            seg.state,
                            SharedFileState::Opening | SharedFileState::Opened
                        )
                })
            }
            SharedWindowPhase::Failed => false,
        };
        reusable.then_some((win_id, win.phase))
    }

    fn find_best_existing_window_for(&self, id: JobId) -> Option<(usize, SharedWindowId)> {
        let record = self.device_inbound.get(&id)?;
        let mut best: Option<(bool, usize, SharedWindowId)> = None;
        for plan_index in 0..record.plans.len() {
            if record.started[plan_index] {
                continue;
            }
            let key = record.window_key(plan_index);
            if let Some((win_id, phase)) = self.find_reusable_window(&key) {
                let candidate = (phase != SharedWindowPhase::Read, plan_index, win_id);
                if best.is_none_or(|current| candidate < current) {
                    best = Some(candidate);
                }
            }
        }
        best.map(|(_, plan_index, win_id)| (plan_index, win_id))
    }

    fn has_window_credit(&self, id: JobId) -> bool {
        self.device_inbound
            .get(&id)
            .is_some_and(|record| record.error.is_none() && record.active.len() < WINDOWS_IN_FLIGHT)
    }

    fn attach_existing_window(
        &mut self,
        id: JobId,
        plan_index: usize,
        win_id: SharedWindowId,
        #[allow(unused_variables)] resources: &mut Resources,
    ) {
        if let Some(win) = self.shared_windows.get_mut(&win_id) {
            win.followers.push(WindowFollower {
                record: id,
                plan_index,
            });
        }
        if let Some(record) = self.device_inbound.get_mut(&id) {
            record.started[plan_index] = true;
            record.active.push(DeviceActiveWindow {
                plan_index,
                shared: win_id,
                copier_wait_started: false,
                upload_submitted: false,
                upload_done: false,
            });
        }
        #[cfg(any(test, feature = "test-support"))]
        {
            resources.coalesced_windows += 1;
        }
    }

    fn attach_pending(
        &mut self,
        id: JobId,
        demand: Option<&mut HashMap<WindowKey, usize>>,
        resources: &mut Resources,
    ) -> bool {
        if !self.has_window_credit(id) {
            return false;
        }
        let Some((plan_index, win_id)) = self.find_best_existing_window_for(id) else {
            return false;
        };
        if let Some(demand_map) = demand {
            let key = self.device_inbound[&id].window_key(plan_index);
            if let Some(count) = demand_map.get_mut(&key) {
                *count = count.saturating_sub(1);
            }
        }
        self.attach_existing_window(id, plan_index, win_id, resources);
        true
    }

    /// Build a per-window demand table across healthy fetches so new-window
    /// selection prefers shared ancestor windows in linear time.
    fn build_pending_demand(&mut self) -> HashMap<WindowKey, usize> {
        #[cfg(test)]
        {
            self.demand_builds += 1;
        }
        let mut demand = HashMap::new();
        if self.device_inbound.len() <= 1 {
            return demand;
        }
        for record in self.device_inbound.values() {
            if record.error.is_some() {
                continue;
            }
            let mut seen_in_record: HashSet<(usize, u32, usize, bool)> = HashSet::new();
            for (idx, plan) in record.plans.iter().enumerate() {
                if record.started[idx] {
                    continue;
                }
                if !seen_in_record.insert((plan.segment, plan.first, plan.count, plan.row)) {
                    continue;
                }
                *demand.entry(record.window_key(idx)).or_insert(0) += 1;
            }
        }
        demand
    }

    /// Choose the next unstarted window for `id`, preferring windows also
    /// pending in sibling concurrent fetches so they stay synchronized on
    /// shared ancestors before fanning out to private segments.
    ///
    /// When a higher-demand shared window does not fit in currently free slots
    /// but fits once in-flight staged windows drain (`needed <= free +
    /// self.staged_slots() + outbound_slots`), wait instead of spending window
    /// credit and leftover slots on a lower-demand window.
    fn pick_next_pending_plan(
        &self,
        id: JobId,
        demand: &HashMap<WindowKey, usize>,
        resources: &Resources,
        outbound_slots: usize,
    ) -> Option<usize> {
        let record = self.device_inbound.get(&id)?;
        resources.pool.as_ref()?;
        let free = resources.free_slots();
        let reachable_free =
            free.saturating_add(self.staged_slots().saturating_add(outbound_slots));
        let transfers = lock(&resources.transfers);
        let layout = transfers.layout();
        let mut max_reachable_shared_demand = 0usize;
        let mut best_fit: Option<(usize, usize)> = None;
        for (plan_index, plan) in record.plans.iter().enumerate() {
            if record.started[plan_index] {
                continue;
            }
            let header = record.segments[plan.segment].segment.expected.header();
            let needed = if header.packed.is_some() {
                0
            } else {
                RawWindow::new(layout, header, *plan).slots()
            };
            let peer_demand = demand
                .get(&record.window_key(plan_index))
                .map_or(0, |total| total.saturating_sub(1));
            if peer_demand > 0 && needed <= reachable_free {
                max_reachable_shared_demand = max_reachable_shared_demand.max(peer_demand);
            }
            if needed <= free && best_fit.is_none_or(|(best_demand, _)| peer_demand > best_demand) {
                best_fit = Some((peer_demand, plan_index));
            }
        }
        match best_fit {
            Some((best_demand, plan_index)) if best_demand >= max_reachable_shared_demand => {
                Some(plan_index)
            }
            _ => None,
        }
    }

    fn reap_completed_uploads(&mut self, ids: &[JobId]) {
        for &id in ids {
            let Some(record) = self.device_inbound.get_mut(&id) else {
                continue;
            };
            if record.error.is_some() {
                continue;
            }
            let mut index = 0;
            while index < record.active.len() {
                if record.active[index].upload_done {
                    let active = record.active.remove(index);
                    if let Some(win) = self.shared_windows.get_mut(&active.shared) {
                        record.bytes += win.read_bytes;
                        win.followers.retain(|f| !f.matches(id, active.plan_index));
                    }
                    record.done += 1;
                } else {
                    index += 1;
                }
            }
        }
    }

    fn detach_unwinding_windows(&mut self, ids: &[JobId]) {
        for &id in ids {
            let Some(record) = self.device_inbound.get_mut(&id) else {
                continue;
            };
            if record.error.is_none() {
                continue;
            }
            let mut index = 0;
            while index < record.active.len() {
                let active = record.active[index];
                let upload_busy = active.upload_submitted && !active.upload_done;
                let can_detach = !upload_busy
                    && self.shared_windows.get(&active.shared).is_none_or(|win| {
                        win.followers.iter().any(|f| f.record != id) || win.disk_referenced == 0
                    });
                if can_detach {
                    let active = record.active.remove(index);
                    if let Some(win) = self.shared_windows.get_mut(&active.shared) {
                        win.followers.retain(|f| !f.matches(id, active.plan_index));
                    }
                } else {
                    index += 1;
                }
            }
        }
    }

    fn attach_existing_windows(&mut self, ids: &[JobId], resources: &mut Resources) {
        for &id in ids {
            while self.attach_pending(id, None, resources) {}
        }
    }

    fn sweep_shared_windows(&mut self, resources: &mut Resources) {
        let dead: Vec<SharedWindowId> = self
            .shared_windows
            .iter()
            .filter(|(_, win)| {
                win.followers.is_empty()
                    && win.disk_referenced == 0
                    && win.upload_referenced == 0
            })
            .map(|(&id, _)| id)
            .collect();
        for win_id in dead {
            if let Some(mut win) = self.shared_windows.remove(&win_id) {
                Self::unindex_window(&mut self.window_index, &win.key, win_id);
                resources.release(&mut win.buffers);
            }
        }
    }

    fn start_new_windows(
        &mut self,
        ids: &[JobId],
        resources: &mut Resources,
        owners: &mut HashMap<JobId, Owner>,
        outbound_slots: usize,
    ) {
        let mut demand = None;
        for &id in ids {
            while self.has_window_credit(id) {
                if self.attach_pending(id, demand.as_mut(), resources) {
                    continue;
                }
                if resources.free_slots() == 0 && !self.device_inbound[&id].has_unstarted_packed() {
                    break;
                }
                if demand.is_none() {
                    demand = Some(self.build_pending_demand());
                }
                let Some(plan_index) = self.pick_next_pending_plan(
                    id,
                    demand.as_ref().unwrap(),
                    resources,
                    outbound_slots,
                ) else {
                    break;
                };
                if !self.open_and_allocate_window(
                    id,
                    plan_index,
                    demand.as_mut(),
                    resources,
                    owners,
                ) {
                    break;
                }
            }
        }
    }

    fn open_and_allocate_window(
        &mut self,
        id: JobId,
        plan_index: usize,
        demand: Option<&mut HashMap<WindowKey, usize>>,
        resources: &mut Resources,
        owners: &mut HashMap<JobId, Owner>,
    ) -> bool {
        let (plan, seg_id, key) = {
            let record = &self.device_inbound[&id];
            let plan = record.plans[plan_index];
            let seg_ref = &record.segments[plan.segment];
            (plan, seg_ref.shared.unwrap(), record.window_key(plan_index))
        };
        let seg_state = self.shared_segments[&seg_id].state;
        debug_assert!(matches!(
            seg_state,
            SharedFileState::Unopened | SharedFileState::Opening | SharedFileState::Opened
        ));
        if seg_state == SharedFileState::Unopened {
            if !resources.disk_space() {
                return false;
            }
            let disk = resources.disk_id();
            let job = disk::Job::Open {
                id: disk,
                path: key.segment.path.as_ref().to_path_buf(),
                expected: key.segment.expected.header().clone(),
            };
            match resources.submit_disk(job) {
                Ok(()) => {
                    owners.insert(disk, Owner::SharedSegment(seg_id));
                    let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                    seg.disk = Some(disk);
                    seg.state = SharedFileState::Opening;
                    seg.disk_outstanding += 1;
                    #[cfg(any(test, feature = "test-support"))]
                    {
                        resources.disk_opens += 1;
                    }
                }
                Err(error) => {
                    let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                    seg.state = SharedFileState::Closed;
                    let err = seg.open_error.get_or_insert(error).clone();
                    self.fail_segment_users(seg_id, &err);
                    return false;
                }
            }
        }
        let packed = key.segment.expected.header().packed.is_some();
        let buffers = if packed {
            Buffers {
                pages: Vec::new(),
                row: None,
                slots: None,
            }
        } else {
            let Some(buffers) = allocate_raw(resources, key.segment.expected.header(), plan) else {
                return false;
            };
            buffers
        };
        let win_id = self.next_shared_window_id();
        if let Some(demand_map) = demand
            && let Some(count) = demand_map.get_mut(&key)
        {
            *count = count.saturating_sub(1);
        }
        self.window_index.insert(key.clone(), win_id);
        self.shared_windows.insert(
            win_id,
            SharedWindow {
                segment: seg_id,
                key,
                buffers,
                packed_buf: None,
                phase: SharedWindowPhase::Reading,
                error: None,
                pages_submitted: !packed && plan.count == 0,
                row_submitted: !packed && !plan.row,
                #[cfg(any(test, feature = "test-support"))]
                disk_read_counted: false,
                disk_referenced: 0,
                upload_referenced: 0,
                read_bytes: 0,
                followers: vec![WindowFollower {
                    record: id,
                    plan_index,
                }],
            },
        );
        let record = self.device_inbound.get_mut(&id).unwrap();
        record.started[plan_index] = true;
        record.active.push(DeviceActiveWindow {
            plan_index,
            shared: win_id,
            copier_wait_started: false,
            upload_submitted: false,
            upload_done: false,
        });
        true
    }

    fn next_disk_token(&mut self, seg_id: SharedSegmentId) -> u32 {
        let seg = self.shared_segments.get_mut(&seg_id).unwrap();
        let token = seg.next_disk_window;
        seg.next_disk_window = seg.next_disk_window.wrapping_add(1);
        token
    }

    fn submit_packed_read(
        &mut self,
        win_id: SharedWindowId,
        seg_id: SharedSegmentId,
        disk: JobId,
        resources: &mut Resources,
    ) {
        if !resources.disk_space() {
            return;
        }
        let (offset, length) = {
            let win = &self.shared_windows[&win_id];
            let expected = win.key.segment.expected.header();
            let layout = expected.packed.as_ref().unwrap();
            let start_rel = if win.key.count == 0 && win.key.row {
                layout.page_offset(layout.page_count())
            } else {
                layout.page_offset(win.key.first as usize)
            };
            let end_rel = if win.key.row {
                layout.physical_bytes()
            } else {
                layout.page_offset(win.key.first as usize + win.key.count)
            };
            let offset = expected.page_segment + start_rel;
            let Ok(length) = usize::try_from(end_rel - start_rel) else {
                self.fail_window(win_id, invalid("packed window length overflow"));
                return;
            };
            (offset, length)
        };
        let token = self.next_disk_token(seg_id);
        let job = disk::Job::ReadPacked {
            id: disk,
            window: token,
            offset,
            length,
        };
        match resources.submit_disk(job) {
            Ok(()) => {
                let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                seg.pending_packed_reads.insert(token, win_id);
                seg.disk_outstanding += 1;
                let win = self.shared_windows.get_mut(&win_id).unwrap();
                win.pages_submitted = true;
                win.row_submitted = true;
                win.disk_referenced += 1;
                #[cfg(any(test, feature = "test-support"))]
                if !win.disk_read_counted {
                    win.disk_read_counted = true;
                    resources.disk_window_reads += 1;
                }
            }
            Err(error) => self.fail_window(win_id, error),
        }
    }

    fn submit_raw_reads(
        &mut self,
        win_id: SharedWindowId,
        seg_id: SharedSegmentId,
        disk: JobId,
        resources: &mut Resources,
    ) {
        let (pages_needed, row_needed, first, page_buffers, row_buffers) = {
            let win = &self.shared_windows[&win_id];
            (
                !win.pages_submitted,
                !win.row_submitted,
                win.key.first,
                (!win.pages_submitted).then(|| win.buffers.pages.clone()),
                (!win.row_submitted).then(|| win.buffers.row.clone()).flatten(),
            )
        };
        if pages_needed {
            if !resources.disk_space() {
                return;
            }
            let token = self.next_disk_token(seg_id);
            let job = disk::Job::ReadPages {
                id: disk,
                window: token,
                first,
                buffers: page_buffers.unwrap(),
                expand_replicas: false,
            };
            match resources.submit_disk(job) {
                Ok(()) => {
                    let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                    seg.pending_page_reads.insert(token, win_id);
                    seg.disk_outstanding += 1;
                    let win = self.shared_windows.get_mut(&win_id).unwrap();
                    win.pages_submitted = true;
                    win.disk_referenced += 1;
                    #[cfg(any(test, feature = "test-support"))]
                    if !win.disk_read_counted {
                        win.disk_read_counted = true;
                        resources.disk_window_reads += 1;
                    }
                }
                Err(error) => {
                    self.fail_window(win_id, error);
                    return;
                }
            }
        }
        if row_needed {
            if !resources.disk_space() {
                return;
            }
            let job = disk::Job::ReadRow {
                id: disk,
                buffers: row_buffers.unwrap(),
                expand_replicas: false,
            };
            match resources.submit_disk(job) {
                Ok(()) => {
                    let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                    seg.pending_row_reads.push_back(win_id);
                    seg.disk_outstanding += 1;
                    let win = self.shared_windows.get_mut(&win_id).unwrap();
                    win.row_submitted = true;
                    win.disk_referenced += 1;
                    #[cfg(any(test, feature = "test-support"))]
                    if !win.disk_read_counted {
                        win.disk_read_counted = true;
                        resources.disk_window_reads += 1;
                    }
                }
                Err(error) => self.fail_window(win_id, error),
            }
        }
    }

    fn submit_pending_reads(&mut self, resources: &mut Resources) {
        let mut win_ids: Vec<SharedWindowId> = self.shared_windows.keys().copied().collect();
        win_ids.sort_unstable();
        for win_id in win_ids {
            let Some((seg_id, packed, needs_submit)) =
                self.shared_windows.get(&win_id).and_then(|win| {
                    let has_healthy_follower = win.phase == SharedWindowPhase::Reading
                        && win.followers.iter().any(|f| {
                            self.device_inbound
                                .get(&f.record)
                                .is_some_and(|record| record.error.is_none())
                        });
                    has_healthy_follower.then(|| {
                        let packed = win.key.segment.expected.header().packed.is_some();
                        let needs_submit = !win.pages_submitted || !win.row_submitted;
                        (win.segment, packed, needs_submit)
                    })
                })
            else {
                continue;
            };
            if !needs_submit {
                continue;
            }
            let Some(disk) = self
                .shared_segments
                .get(&seg_id)
                .filter(|seg| {
                    seg.open_error.is_none()
                        && matches!(seg.state, SharedFileState::Opening | SharedFileState::Opened)
                })
                .and_then(|seg| seg.disk)
            else {
                continue;
            };
            if packed {
                self.submit_packed_read(win_id, seg_id, disk, resources);
            } else {
                self.submit_raw_reads(win_id, seg_id, disk, resources);
            }
        }
    }

    fn build_upload_job(&self, id: JobId, active: DeviceActiveWindow) -> Result<copier::Job> {
        let record = &self.device_inbound[&id];
        let plan = record.plans[active.plan_index];
        let win = &self.shared_windows[&active.shared];
        if let Some(layout) = &win.key.segment.expected.header().packed {
            let buf = win
                .packed_buf
                .as_ref()
                .ok_or_else(|| invalid("packed window missing disk payload"))?;
            let units = layout
                .units(plan.first as usize, plan.count, plan.row)
                .ok_or_else(|| invalid("packed window out of layout range"))?;
            let base = buf.as_ptr() as usize;
            let mut cursor = 0usize;
            let mut packets = Vec::with_capacity(units.len());
            for unit in units {
                let len = usize::try_from(unit.stored_length)
                    .map_err(|_| invalid("packed unit length overflow"))?;
                if cursor + len > buf.len() {
                    return Err(invalid("packed disk payload truncated"));
                }
                packets.push(crate::codec_copy::PinnedPacket {
                    unit: unit.clone(),
                    spans: vec![(base + cursor, len)],
                });
                cursor += len;
            }
            let first_logical = layout.offer().first_page + plan.first as u64;
            return Ok(copier::Job {
                codec: Some(crate::codec_copy::Window::restore_pinned(
                    first_logical,
                    packets,
                )),
                replication: Default::default(),
                id,
                window: plan.index,
                direction: Direction::In,
                pages: record.pages[plan.offset..plan.offset + plan.count]
                    .iter()
                    .copied()
                    .map(|p| (p, 0))
                    .collect(),
                row: plan.row.then_some((record.slot, vec![0])),
            });
        }
        let mut replication = win.key.segment.expected.header().replication();
        replication.row &= win.buffers.row.is_some();
        Ok(copier::Job {
            codec: None,
            replication,
            id,
            window: plan.index,
            direction: Direction::In,
            pages: record.pages[plan.offset..plan.offset + plan.count]
                .iter()
                .copied()
                .zip(win.buffers.pages.iter().copied())
                .collect(),
            row: win.buffers.row.clone().map(|addrs| (record.slot, addrs)),
        })
    }

    fn submit_pending_uploads(&mut self, ids: &[JobId], resources: &mut Resources) {
        for &id in ids {
            let active_len = match self.device_inbound.get(&id) {
                Some(record) if record.error.is_none() => record.active.len(),
                _ => continue,
            };
            for index in 0..active_len {
                let active = self.device_inbound[&id].active[index];
                if active.upload_submitted {
                    continue;
                }
                let ready = self
                    .shared_windows
                    .get(&active.shared)
                    .is_some_and(|win| win.phase == SharedWindowPhase::Read);
                if !ready {
                    continue;
                }
                if !active.copier_wait_started {
                    let record = self.device_inbound.get_mut(&id).unwrap();
                    record.active[index].copier_wait_started = true;
                    record.copier_wait.on_submit();
                }
                if !resources.transfer_space() {
                    continue;
                }
                match self
                    .build_upload_job(id, active)
                    .and_then(|job| resources.submit_transfer(job))
                {
                    Ok(()) => {
                        let record = self.device_inbound.get_mut(&id).unwrap();
                        record.active[index].upload_submitted = true;
                        self.shared_windows
                            .get_mut(&active.shared)
                            .unwrap()
                            .upload_referenced += 1;
                    }
                    Err(error) => {
                        self.device_inbound.get_mut(&id).unwrap().fail(error);
                        break;
                    }
                }
            }
        }
    }

    fn segment_needs_disk_reads(&self, seg_id: SharedSegmentId) -> bool {
        let Some(seg) = self.shared_segments.get(&seg_id) else {
            return false;
        };
        if seg.disk_outstanding > 0 {
            return true;
        }
        if self.shared_windows.values().any(|win| {
            win.segment == seg_id
                && (win.disk_referenced > 0
                    || (win.phase == SharedWindowPhase::Reading
                        && win.followers.iter().any(|f| {
                            self.device_inbound
                                .get(&f.record)
                                .is_some_and(|record| record.error.is_none())
                        })))
        }) {
            return true;
        }
        seg.users.iter().any(|user_id| {
            self.device_inbound.get(user_id).is_some_and(|record| {
                record.error.is_none()
                    && record.plans.iter().enumerate().any(|(plan_index, plan)| {
                        !record.started[plan_index]
                            && record.segments[plan.segment].shared == Some(seg_id)
                    })
            })
        })
    }

    fn close_idle_segments(&mut self, resources: &mut Resources) {
        let mut seg_ids: Vec<SharedSegmentId> = self.shared_segments.keys().copied().collect();
        seg_ids.sort_unstable();
        for seg_id in seg_ids {
            let should_close = self
                .shared_segments
                .get(&seg_id)
                .is_some_and(|seg| seg.state == SharedFileState::Opened)
                && !self.segment_needs_disk_reads(seg_id);
            if should_close && resources.disk_space() {
                let disk = self.shared_segments[&seg_id].disk.unwrap();
                match resources.submit_disk(disk::Job::Close { id: disk }) {
                    Ok(()) => {
                        let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                        seg.state = SharedFileState::Closing;
                        seg.disk_outstanding += 1;
                    }
                    Err(_) => {
                        let seg = self.shared_segments.get_mut(&seg_id).unwrap();
                        seg.state = SharedFileState::Closed;
                    }
                }
            }
        }
    }

    fn remove_shared_segment(
        &mut self,
        seg_id: SharedSegmentId,
        owners: &mut HashMap<JobId, Owner>,
    ) {
        if let Some(seg) = self.shared_segments.remove(&seg_id)
            && let Some(disk) = seg.disk
        {
            owners.remove(&disk);
        }
    }

    /// Complete finished or fully unwound device fetches. The last user of a
    /// shared segment waits for its close to settle before emitting `Fetched`
    /// so no disk I/O outlives the caller's index pin on that file.
    fn complete_finished_fetches(
        &mut self,
        ids: &[JobId],
        owners: &mut HashMap<JobId, Owner>,
        events: &mut Vec<TransportEvent>,
    ) {
        for &id in ids {
            let outcome = {
                let Some(record) = self.device_inbound.get(&id) else {
                    continue;
                };
                let windows_done = if record.error.is_some() {
                    record.active.is_empty()
                } else {
                    record.done == record.plans.len() && record.active.is_empty()
                };
                if !windows_done {
                    continue;
                }
                let segments_ready = record
                    .segments
                    .iter()
                    .filter_map(|seg_ref| seg_ref.shared)
                    .all(|seg_id| {
                        self.shared_segments.get(&seg_id).is_none_or(|seg| {
                            seg.users.iter().any(|&other| other != id) || seg.disk_settled()
                        })
                    });
                if !segments_ready {
                    continue;
                }
                match &record.error {
                    Some(error) => Err(error.clone()),
                    None => Ok(record.bytes),
                }
            };
            let record = self.device_inbound.remove(&id).unwrap();
            for seg_id in record.segments.iter().filter_map(|seg_ref| seg_ref.shared) {
                let remove = match self.shared_segments.get_mut(&seg_id) {
                    Some(seg) => {
                        seg.users.remove(&id);
                        seg.users.is_empty() && seg.disk_settled()
                    }
                    None => false,
                };
                if remove {
                    self.remove_shared_segment(seg_id, owners);
                }
            }
            let excluded_wait = if outcome.is_ok() {
                record.copier_wait.excluded_wait()
            } else {
                std::time::Duration::ZERO
            };
            events.push(TransportEvent::Fetched {
                id,
                result: outcome,
                excluded_wait,
            });
        }

        let empty_segments: Vec<SharedSegmentId> = self
            .shared_segments
            .iter()
            .filter(|(_, seg)| seg.users.is_empty() && seg.disk_settled())
            .map(|(&seg_id, _)| seg_id)
            .collect();
        for seg_id in empty_segments {
            self.remove_shared_segment(seg_id, owners);
        }
    }

    pub(super) fn pump(
        &mut self,
        resources: &mut Resources,
        owners: &mut HashMap<JobId, Owner>,
        events: &mut Vec<TransportEvent>,
        outbound_slots: usize,
    ) {
        if !self.busy() {
            return;
        }
        let mut ids: Vec<JobId> = self.device_inbound.keys().copied().collect();
        ids.sort_unstable();

        self.reap_completed_uploads(&ids);
        self.detach_unwinding_windows(&ids);
        self.attach_existing_windows(&ids, resources);
        self.sweep_shared_windows(resources);
        self.start_new_windows(&ids, resources, owners, outbound_slots);
        self.submit_pending_reads(resources);
        self.submit_pending_uploads(&ids, resources);
        self.detach_unwinding_windows(&ids);
        self.sweep_shared_windows(resources);
        self.close_idle_segments(resources);
        self.complete_finished_fetches(&ids, owners, events);
    }
}

#[cfg(test)]
mod tests;
