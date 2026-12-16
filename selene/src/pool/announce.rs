/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The announcement index: what this instance holds, in every tier, and the
//! ordered notices that tell the manager about changes.
//!
//! One mutex covers holdings and the unsent queue. A snapshot takes one cut and
//! discards earlier queued notices. A full queue requests another snapshot.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

use tokio::sync::Notify;

use crate::PrefixKey;

use crate::shared::Tier;

/// Unsent notices kept before the queue is dropped in favour of a snapshot.
pub const QUEUE_BOUND: usize = 1 << 16;
/// Announced entries kept when the manager has not stated a bound.
pub const DEFAULT_MAX_ENTRIES: usize = 4_000_000;

/// One (key, tier) holding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    pub bucket: [u8; 16],
    /// Pages the record owns, not the whole chain.
    pub tail_pages: u32,
    /// The record carries the state row, so it can end a restore.
    pub row: bool,
    pub tier: Tier,
    pub bytes: u64,
    pub packed: bool,
    pub required_profiles: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Notice {
    Saved(IndexEntry),
    Spilled {
        to: IndexEntry,
        from_tier: Tier,
    },
    Evicted {
        key: PrefixKey,
        tier: Tier,
        heir: Option<IndexEntry>,
    },
}

/// A cut of the announced holdings.
#[derive(Debug)]
pub struct Snapshot {
    pub entries: Vec<IndexEntry>,
}

struct State {
    entries: HashMap<(PrefixKey, Tier), IndexEntry>,
    /// Notices are queued only while a session is open.
    active: bool,
    queue: VecDeque<Notice>,
    overflowed: bool,
    max_entries: usize,
}

impl State {
    fn upsert(&mut self, entry: &IndexEntry) -> bool {
        let slot = (entry.key, entry.tier);
        match self.entries.get(&slot) {
            Some(_) => {
                self.entries.insert(slot, entry.clone());
                true
            }
            None if self.entries.len() >= self.max_entries => false,
            None => {
                self.entries.insert(slot, entry.clone());
                true
            }
        }
    }

    fn remove(&mut self, key: PrefixKey, tier: Tier) -> bool {
        self.entries.remove(&(key, tier)).is_some()
    }

    fn push(&mut self, notice: Notice) {
        if !self.active {
            return;
        }
        if self.queue.len() >= QUEUE_BOUND {
            self.queue.clear();
            self.overflowed = true;
            return;
        }
        self.queue.push_back(notice);
    }
}

/// A handle to the announcement index; cloneable and usable from any thread.
#[derive(Clone)]
pub struct Announcer {
    state: Arc<Mutex<State>>,
    pub(crate) wake: Arc<Notify>,
}

impl Announcer {
    pub(crate) fn new(wake: Arc<Notify>) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                entries: HashMap::new(),
                active: false,
                queue: VecDeque::new(),
                overflowed: false,
                max_entries: DEFAULT_MAX_ENTRIES,
            })),
            wake,
        }
    }

    /// A holding appeared. Never blocks and never fails the caller.
    pub fn saved(&self, entry: IndexEntry) {
        let mut state = self.state.lock().unwrap();
        if state.upsert(&entry) {
            state.push(Notice::Saved(entry));
        }
        drop(state);
        self.wake.notify_one();
    }

    /// A holding moved down the cascade: `from` is removed before `to` is added
    /// so an at-capacity index admits `to` in the freed slot without overflowing.
    pub fn spilled(&self, to: IndexEntry, from: Tier) {
        let mut state = self.state.lock().unwrap();
        let key = to.key;
        let removed = state.remove(key, from);
        let added = state.upsert(&to);
        if added {
            state.push(Notice::Spilled {
                to,
                from_tier: from,
            });
        } else if removed {
            state.push(Notice::Evicted {
                key,
                tier: from,
                heir: None,
            });
        }
        drop(state);
        self.wake.notify_one();
    }

    /// A holding was removed. `heir` is the single child that took over its
    /// pages when compaction removed the node as an endpoint.
    pub fn evicted(&self, key: PrefixKey, tier: Tier, heir: Option<IndexEntry>) {
        let mut state = self.state.lock().unwrap();
        let removed = state.remove(key, tier);
        let updated = heir.as_ref().is_some_and(|heir| state.upsert(heir));
        if removed || updated {
            state.push(Notice::Evicted { key, tier, heir });
        }
        drop(state);
        self.wake.notify_one();
    }

    /// Every GPU holding is forgotten and the manager's view is replaced by a
    /// new snapshot. For when eviction notices were lost: holdings that were
    /// announced and have since left the GPU cannot be told apart, so none is
    /// kept; those still resident are announced again when they are published
    /// again.
    pub fn forget_gpu(&self) {
        let mut state = self.state.lock().unwrap();
        state.entries.retain(|(_, tier), _| *tier != Tier::Gpu);
        if state.active {
            state.queue.clear();
            state.overflowed = true;
        }
        drop(state);
        self.wake.notify_one();
    }

    /// Entries announced beyond `max` are held back: they are hints only.
    ///
    /// When `max` shrinks below the hints already collected, excess hints are
    /// dropped farthest tier first and deepest prefix first so surviving
    /// same-tier prefix chains keep their ancestors.
    pub(crate) fn set_max_entries(&self, max: usize) {
        let mut state = self.state.lock().unwrap();
        state.max_entries = max;
        let excess = state.entries.len().saturating_sub(max);
        if excess == 0 {
            return;
        }
        if max == 0 {
            state.entries.clear();
        } else {
            let mut slots: Vec<_> = state.entries.keys().copied().collect();
            let (victims, _, _) = slots.select_nth_unstable_by_key(excess, |&(key, tier)| {
                (std::cmp::Reverse(tier), std::cmp::Reverse(key))
            });
            for slot in victims {
                state.entries.remove(slot);
            }
        }
        let wake = state.active;
        if wake {
            state.queue.clear();
            state.overflowed = true;
        }
        drop(state);
        if wake {
            self.wake.notify_one();
        }
    }

    /// A session opened: take its initial holdings.
    pub(crate) fn begin_session(&self) -> Snapshot {
        let mut state = self.state.lock().unwrap();
        state.active = true;
        state.queue.clear();
        state.overflowed = false;
        Snapshot {
            entries: state.entries.values().cloned().collect(),
        }
    }

    pub(crate) fn end_session(&self) {
        let mut state = self.state.lock().unwrap();
        state.active = false;
        state.queue.clear();
        state.overflowed = false;
    }

    /// Take the holdings and discard notices already represented by this cut.
    pub(crate) fn snapshot(&self) -> Snapshot {
        let mut state = self.state.lock().unwrap();
        state.queue.clear();
        state.overflowed = false;
        Snapshot {
            entries: state.entries.values().cloned().collect(),
        }
    }

    /// The unsent queue overflowed since the last snapshot.
    pub(crate) fn overflowed(&self) -> bool {
        self.state.lock().unwrap().overflowed
    }

    /// Up to `max` unsent notices.
    pub(crate) fn take_batch(&self, max: usize) -> Option<Vec<Notice>> {
        let mut state = self.state.lock().unwrap();
        if state.queue.is_empty() || max == 0 {
            return None;
        }
        let count = max.min(state.queue.len());
        Some(state.queue.drain(..count).collect())
    }

    pub fn len(&self) -> usize {
        self.state.lock().unwrap().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u64) -> PrefixKey {
        PrefixKey {
            consumed_tokens: n * 64,
            digest: [n as u8; 16],
        }
    }

    fn entry(n: u64, tier: Tier, _generation: u64) -> IndexEntry {
        IndexEntry {
            key: key(n),
            parent: None,
            bucket: [0; 16],
            tail_pages: 1,
            row: true,
            tier,
            bytes: 4096,
            packed: false,
            required_profiles: Vec::new(),
        }
    }

    fn announcer() -> Announcer {
        Announcer::new(Arc::new(Notify::new()))
    }

    fn drain(announcer: &Announcer) -> Vec<Notice> {
        announcer.take_batch(usize::MAX).unwrap()
    }

    #[test]
    fn the_snapshot_holds_every_tier_and_a_spill_never_leaves_neither() {
        let a = announcer();
        a.begin_session();
        a.saved(entry(1, Tier::Gpu, 5));
        a.saved(entry(1, Tier::Dram, 2));
        a.spilled(entry(1, Tier::Nvme, 3), Tier::Dram);
        let snapshot = a.snapshot();
        let mut tiers: Vec<_> = snapshot.entries.iter().map(|e| e.tier).collect();
        tiers.sort();
        assert_eq!(tiers, [Tier::Gpu, Tier::Nvme]);
    }

    #[test]
    fn a_compaction_heir_replaces_the_child_entry_in_one_notice() {
        let a = announcer();
        a.begin_session();
        a.saved(entry(1, Tier::Gpu, 1));
        a.saved(entry(2, Tier::Gpu, 2));
        let mut heir = entry(2, Tier::Gpu, 2);
        heir.tail_pages = 2;
        a.evicted(key(1), Tier::Gpu, Some(heir.clone()));
        let snapshot = a.snapshot();
        assert_eq!(snapshot.entries, [heir]);
    }

    #[test]
    fn a_full_queue_is_dropped_for_a_snapshot_that_loses_and_repeats_nothing() {
        let a = announcer();
        a.begin_session();
        for n in 0..QUEUE_BOUND as u64 {
            a.saved(entry(n, Tier::Gpu, 1));
        }
        assert!(!a.overflowed());
        a.saved(entry(QUEUE_BOUND as u64, Tier::Gpu, 1));
        assert!(a.overflowed());
        assert!(a.take_batch(10).is_none());
        let snapshot = a.snapshot();
        assert!(!a.overflowed());
        assert_eq!(snapshot.entries.len(), QUEUE_BOUND + 1);
        // The overflowing save is in the snapshot; later saves remain queued.
        a.saved(entry(u64::MAX / 128, Tier::Gpu, 1));
        let notices = drain(&a);
        assert_eq!(notices.len(), 1);
    }

    #[test]
    fn gpu_holdings_whose_notices_were_dropped_converge_in_the_snapshot() {
        let a = announcer();
        a.begin_session();
        for n in 0..QUEUE_BOUND as u64 + 5 {
            a.saved(entry(n, Tier::Gpu, 1));
        }
        a.evicted(key(3), Tier::Gpu, None);
        let snapshot = a.snapshot();
        assert!(snapshot.entries.iter().all(|e| e.key != key(3)));
        assert_eq!(snapshot.entries.len(), QUEUE_BOUND + 4);
    }

    #[test]
    fn forgetting_the_gpu_tier_keeps_host_holdings_and_asks_for_a_snapshot() {
        let a = announcer();
        a.begin_session();
        a.saved(entry(1, Tier::Gpu, 1));
        a.saved(entry(1, Tier::Dram, 1));
        a.saved(entry(2, Tier::Gpu, 2));
        a.forget_gpu();
        assert!(a.overflowed());
        let snapshot = a.snapshot();
        assert_eq!(snapshot.entries.len(), 1);
        assert_eq!(snapshot.entries[0].tier, Tier::Dram);
        assert!(a.take_batch(10).is_none());
    }

    #[test]
    fn entries_beyond_the_bound_are_held_back() {
        let a = announcer();
        a.set_max_entries(2);
        a.begin_session();
        a.saved(entry(1, Tier::Gpu, 1));
        a.saved(entry(2, Tier::Gpu, 1));
        a.saved(entry(3, Tier::Gpu, 1));
        assert_eq!(a.len(), 2);
        assert_eq!(drain(&a).len(), 2);
    }

    fn chain_entry(n: u64, parent: Option<u64>, tier: Tier) -> IndexEntry {
        let mut item = entry(n, tier, 1);
        item.parent = parent.map(key);
        item
    }

    fn sorted_slots(snapshot: &Snapshot) -> Vec<(PrefixKey, Tier)> {
        let mut slots: Vec<_> = snapshot.entries.iter().map(|e| (e.key, e.tier)).collect();
        slots.sort_by_key(|&(key, tier)| (tier, key));
        slots
    }

    #[test]
    fn a_smaller_session_limit_bounds_existing_holdings_and_resyncs() {
        let a = announcer();
        a.saved(chain_entry(1, None, Tier::Gpu));
        a.saved(chain_entry(1, None, Tier::Dram));
        a.saved(chain_entry(2, Some(1), Tier::Dram));
        a.saved(chain_entry(3, Some(2), Tier::Dram));
        a.saved(chain_entry(1, None, Tier::Nvme));
        assert_eq!(a.begin_session().entries.len(), 5);
        a.end_session();

        // Drops farthest tier (Nvme) first, then deepest Dram descendant (key 3).
        a.set_max_entries(3);
        let snapshot = a.begin_session();
        let expected_three = vec![
            (key(1), Tier::Gpu),
            (key(1), Tier::Dram),
            (key(2), Tier::Dram),
        ];
        assert_eq!(sorted_slots(&snapshot), expected_three);
        assert_eq!(sorted_slots(&a.snapshot()), expected_three);
        a.end_session();

        // Further shrink drops Dram child (key 2) before its ancestor (key 1).
        a.set_max_entries(2);
        assert_eq!(
            sorted_slots(&a.begin_session()),
            vec![(key(1), Tier::Gpu), (key(1), Tier::Dram)]
        );
        a.end_session();

        // Shrinking to 1 retains the closest tier (Gpu) and allows replacement after eviction.
        a.set_max_entries(1);
        let snapshot = a.begin_session();
        assert_eq!(sorted_slots(&snapshot), vec![(key(1), Tier::Gpu)]);
        assert_eq!(sorted_slots(&a.snapshot()), vec![(key(1), Tier::Gpu)]);

        a.evicted(key(1), Tier::Gpu, None);
        let replacement = chain_entry(4, None, Tier::Dram);
        a.saved(replacement.clone());
        assert_eq!(a.snapshot().entries, [replacement]);
        a.end_session();

        // Shrinking to 0 clears all hints without panicking and holds back new saves.
        a.set_max_entries(0);
        assert!(a.begin_session().entries.is_empty());
        a.saved(chain_entry(5, None, Tier::Gpu));
        assert!(a.is_empty());
    }

    #[test]
    fn shrinking_max_entries_during_an_active_session_requests_a_snapshot() {
        let a = announcer();
        a.begin_session();
        a.saved(chain_entry(1, None, Tier::Dram));
        a.saved(chain_entry(2, Some(1), Tier::Dram));
        a.saved(chain_entry(1, None, Tier::Nvme));
        assert!(!a.overflowed());

        // Non-shrinking update leaves queued notices untouched.
        a.set_max_entries(3);
        assert!(!a.overflowed());

        // Mid-session shrink trims excess entries and signals a snapshot resync.
        a.set_max_entries(1);
        assert!(a.overflowed());
        assert!(a.take_batch(10).is_none());
        let snapshot = a.snapshot();
        assert!(!a.overflowed());
        assert_eq!(sorted_slots(&snapshot), vec![(key(1), Tier::Dram)]);
    }

    #[test]
    fn a_mutation_racing_the_cut_lands_exactly_once() {
        let a = announcer();
        a.begin_session();
        a.saved(entry(1, Tier::Gpu, 1));
        let before = a.snapshot();
        a.saved(entry(2, Tier::Gpu, 1));
        a.evicted(key(1), Tier::Gpu, None);
        let notices = drain(&a);
        assert_eq!(notices.len(), 2);
        // The entry was in the snapshot and its eviction arrives after it.
        assert_eq!(before.entries.len(), 1);
    }
}
