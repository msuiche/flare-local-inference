/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity, two-choice four-way row storage for immutable embedding tables.

use super::reader::prefetch_read;
use crate::Result;

const WAYS: usize = 4;
const PINNED: u64 = 1 << 63;
const CLOCK_MASK: u64 = !PINNED;

#[derive(Clone, Copy)]
struct Entry {
    id: i64,
    accessed: u64,
}

/// One four-way set aligned to a 64-byte cache line so every way shares a single line.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct EntrySet([Entry; WAYS]);

const _: () = assert!(size_of::<EntrySet>() == 64 && align_of::<EntrySet>() == 64);

pub(super) struct RowCache {
    entries: Vec<EntrySet>,
    payload: Vec<u8>,
    row_bytes: usize,
    clock: u64,
    frequency: Frequency,
}

/// Bounded approximate usage counts, including requests that miss the row cache.
struct Frequency {
    counters: Vec<u8>,
    samples: usize,
}

#[inline]
fn row_hash(id: i64) -> u64 {
    twox_hash::XxHash3_64::oneshot(&id.to_le_bytes())
}

impl Frequency {
    #[inline]
    fn indices_from_hash(&self, hash: u64) -> [usize; 4] {
        let width = self.counters.len() / 4;
        std::array::from_fn(|i| {
            i * width + (hash.rotate_right(i as u32 * 16) as usize & (width - 1))
        })
    }

    #[inline]
    fn estimate_hash(&self, hash: u64) -> u8 {
        self.indices_from_hash(hash)
            .map(|i| self.counters[i])
            .into_iter()
            .min()
            .unwrap()
    }

    #[inline]
    fn estimate(&self, id: i64) -> u8 {
        self.estimate_hash(row_hash(id))
    }

    #[inline]
    fn observe_hash(&mut self, hash: u64) {
        self.samples += 1;
        if self.samples >= self.counters.len() * 10 {
            for value in &mut self.counters {
                *value /= 2;
            }
            self.samples = 0;
        }
        for index in self.indices_from_hash(hash) {
            self.counters[index] = self.counters[index].saturating_add(1);
        }
    }

    #[cfg(test)]
    fn observe(&mut self, id: i64) {
        self.observe_hash(row_hash(id));
    }
}

pub(super) struct Insertion {
    pub added: bool,
    pub evicted: bool,
}

impl RowCache {
    pub(super) fn check_budget(budget: usize, rows: usize, row_bytes: usize) -> Result<(usize, usize)> {
        let history_bytes = (budget / 64).clamp(16, 1 << 20).next_power_of_two();
        let payload_budget = budget
            .checked_sub(history_bytes)
            .ok_or("embedding row cache budget cannot hold usage counters")?;
        let set_bytes = row_bytes
            .checked_add(size_of::<Entry>())
            .and_then(|n| n.checked_mul(WAYS))
            .ok_or("embedding row cache size overflow")?;
        let sets = (payload_budget / set_bytes).min(rows.div_ceil(WAYS));
        if sets == 0 {
            return Err("embedding row cache budget cannot hold one four-row set".into());
        }
        Ok((history_bytes, sets * WAYS))
    }

    pub fn new(budget: usize, rows: usize, row_bytes: usize) -> Result<Self> {
        let (history_bytes, capacity) = Self::check_budget(budget, rows, row_bytes)?;
        let sets = capacity / WAYS;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(sets)
            .map_err(|e| format!("embedding row cache index: {e}"))?;
        entries.resize(
            sets,
            EntrySet(
                [Entry {
                    id: -1,
                    accessed: 0,
                }; WAYS],
            ),
        );
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(capacity * row_bytes)
            .map_err(|e| format!("embedding row cache payload: {e}"))?;
        payload.resize(capacity * row_bytes, 0);
        // Commit every host page at startup so live gathers avoid first-touch page faults
        // and immediate allocations are reflected in host memory before cache sizing.
        for page in payload.chunks_mut(4096) {
            unsafe { page.as_mut_ptr().write_volatile(0) };
        }
        let mut counters = Vec::new();
        counters
            .try_reserve_exact(history_bytes)
            .map_err(|e| format!("embedding row cache usage counters: {e}"))?;
        counters.resize(history_bytes, 0);
        for page in counters.chunks_mut(4096) {
            unsafe { page.as_mut_ptr().write_volatile(0) };
        }
        Ok(Self {
            entries,
            payload,
            row_bytes,
            clock: 0,
            frequency: Frequency {
                counters,
                samples: 0,
            },
        })
    }

    pub fn capacity(&self) -> usize {
        self.entries.len() * WAYS
    }

    pub fn bytes(&self) -> usize {
        self.entries.capacity() * size_of::<EntrySet>()
            + self.payload.capacity()
            + self.frequency.counters.capacity()
    }

    #[inline]
    fn entry(&self, slot: usize) -> Entry {
        self.entries[slot / WAYS].0[slot % WAYS]
    }

    #[inline]
    fn entry_mut(&mut self, slot: usize) -> &mut Entry {
        &mut self.entries[slot / WAYS].0[slot % WAYS]
    }

    #[cfg(test)]
    fn all_entries(&self) -> impl Iterator<Item = Entry> + '_ {
        self.entries.iter().flat_map(|set| set.0)
    }

    /// Primary and optional distinct secondary set indices for `hash`.
    /// When the cache holds only one set, the secondary index is `None`.
    #[inline]
    fn candidate_set_indices_from_hash(&self, hash: u64) -> (usize, Option<usize>) {
        let sets = self.entries.len();
        let primary_set = ((u128::from(hash) * sets as u128) >> 64) as usize;
        let secondary_set = (sets > 1).then(|| {
            // Primary selection consumes the high bits of `hash`, so derive the secondary
            // step from the low 32 bits to keep the two candidate sets independent.
            let step_hash = u64::from(hash as u32);
            let step = (((u128::from(step_hash) * (sets - 1) as u128) >> 32) as usize) + 1;
            let sum = primary_set + step;
            if sum >= sets { sum - sets } else { sum }
        });
        (primary_set, secondary_set)
    }

    /// Primary and optional distinct secondary four-way candidate slot ranges for `hash`.
    /// When the cache holds only one set, `secondary` is `None`.
    #[inline]
    fn candidate_sets_from_hash(
        &self,
        hash: u64,
    ) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
        let (primary_set, secondary_set) = self.candidate_set_indices_from_hash(hash);
        let primary_start = primary_set * WAYS;
        let secondary = secondary_set.map(|set| {
            let start = set * WAYS;
            start..start + WAYS
        });
        (primary_start..primary_start + WAYS, secondary)
    }

    #[cfg(test)]
    fn candidate_sets(&self, id: i64) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
        self.candidate_sets_from_hash(row_hash(id))
    }

    #[inline]
    fn find_slot_with_hash(&self, id: i64, hash: u64) -> Option<usize> {
        let (primary, secondary) = self.candidate_set_indices_from_hash(hash);
        if let Some(way) = self.entries[primary].0.iter().position(|e| e.id == id) {
            return Some(primary * WAYS + way);
        }
        secondary.and_then(|set| {
            self.entries[set]
                .0
                .iter()
                .position(|e| e.id == id)
                .map(|way| set * WAYS + way)
        })
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1) & CLOCK_MASK;
        self.clock
    }

    fn is_pinned(&self, entry: Entry) -> bool {
        entry.id >= 0
            && (entry.accessed & PINNED) != 0
            && self.clock.saturating_sub(entry.accessed & CLOCK_MASK) < self.capacity() as u64
    }

    #[inline]
    pub(super) fn hash(id: i64) -> u64 {
        row_hash(id)
    }

    #[inline]
    pub(super) fn prefetch_sets(&self, hash: u64) {
        let (primary, secondary) = self.candidate_set_indices_from_hash(hash);
        prefetch_read(std::ptr::from_ref(&self.entries[primary]).cast::<u8>());
        if let Some(secondary) = secondary {
            prefetch_read(std::ptr::from_ref(&self.entries[secondary]).cast::<u8>());
        }
    }

    #[inline]
    pub(super) fn prefetch_lookup(&self, hash: u64) {
        self.prefetch_sets(hash);
        for index in self.frequency.indices_from_hash(hash) {
            prefetch_read(std::ptr::from_ref(&self.frequency.counters[index]));
        }
    }

    #[inline]
    pub(super) fn get_hashed(&mut self, id: i64, hash: u64) -> Option<&[u8]> {
        self.frequency.observe_hash(hash);
        let slot = self.find_slot_with_hash(id, hash)?;
        let now = self.tick();
        // Consuming a row clears any advisory pin so normal frequency/recency rules manage it.
        self.entry_mut(slot).accessed = now;
        Some(&self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes])
    }

    #[cfg(test)]
    pub fn get(&mut self, id: i64) -> Option<&[u8]> {
        self.get_hashed(id, row_hash(id))
    }

    /// Protect an already-resident row against eviction until consumed or one cache turnover passes.
    pub fn pin_if_present(&mut self, id: i64) -> bool {
        let hash = row_hash(id);
        let Some(slot) = self.find_slot_with_hash(id, hash) else {
            return false;
        };
        let now = self.tick();
        self.entry_mut(slot).accessed = now | PINNED;
        true
    }

    #[inline]
    pub(super) fn insert_hashed(
        &mut self,
        id: i64,
        hash: u64,
        weights: &[u8],
        scales: &[u8],
    ) -> Insertion {
        debug_assert!(id >= 0);
        debug_assert_eq!(weights.len() + scales.len(), self.row_bytes);
        let now = self.tick();
        let Some(slot) = self.admit(id, hash, now) else {
            return Insertion {
                added: false,
                evicted: false,
            };
        };
        let previous = self.entry(slot).id;
        *self.entry_mut(slot) = Entry { id, accessed: now };
        self.fill(slot, weights, scales);
        Insertion {
            added: previous == -1,
            evicted: previous >= 0 && previous != id,
        }
    }

    #[cfg(test)]
    pub fn insert(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
        self.insert_hashed(id, row_hash(id), weights, scales)
    }

    /// Admit an advisory-prefetched row without requiring prior frequency, pinning it until
    /// consumed or aged out. Declines admission if every way in both candidate sets is already
    /// pinned.
    pub fn insert_advisory(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
        debug_assert!(id >= 0);
        debug_assert_eq!(weights.len() + scales.len(), self.row_bytes);
        let hash = row_hash(id);
        let slot = self.victim(id, hash);
        let previous = self.entry(slot);
        if previous.id >= 0 && previous.id != id && self.is_pinned(previous) {
            return Insertion {
                added: false,
                evicted: false,
            };
        }
        let now = self.tick();
        *self.entry_mut(slot) = Entry {
            id,
            accessed: now | PINNED,
        };
        self.fill(slot, weights, scales);
        Insertion {
            added: previous.id == -1,
            evicted: previous.id >= 0 && previous.id != id,
        }
    }

    fn victim(&self, id: i64, hash: u64) -> usize {
        let (primary, secondary) = self.candidate_sets_from_hash(hash);
        // 1. Update in place if already resident in either candidate set.
        if let Some(slot) = primary.clone().find(|&slot| self.entry(slot).id == id) {
            return slot;
        }
        if let Some(ref sec) = secondary
            && let Some(slot) = sec.clone().find(|&slot| self.entry(slot).id == id)
        {
            return slot;
        }
        // 2. Power-of-two-choices placement: pick an empty way in the less-occupied
        //    candidate set (breaking ties toward primary to maximize first-probe hits).
        let mut free_primary = None;
        let mut occ_primary = 0usize;
        for slot in primary.clone() {
            if self.entry(slot).id < 0 {
                free_primary.get_or_insert(slot);
            } else {
                occ_primary += 1;
            }
        }
        let mut free_secondary = None;
        let mut occ_secondary = usize::MAX;
        if let Some(ref sec) = secondary {
            occ_secondary = 0;
            for slot in sec.clone() {
                if self.entry(slot).id < 0 {
                    free_secondary.get_or_insert(slot);
                } else {
                    occ_secondary += 1;
                }
            }
        }
        match (free_primary, free_secondary) {
            (Some(s1), Some(s2)) => return if occ_secondary < occ_primary { s2 } else { s1 },
            (Some(s1), None) => return s1,
            (None, Some(s2)) => return s2,
            (None, None) => {}
        }
        // 3. Both candidate sets are full: pick the lowest (pinned, frequency, clock) victim.
        let key_of = |slot: usize| {
            let entry = self.entry(slot);
            (
                self.is_pinned(entry),
                self.frequency.estimate(entry.id),
                entry.accessed & CLOCK_MASK,
            )
        };
        let mut best_slot = primary.start;
        let mut best_key = key_of(best_slot);
        for slot in (primary.start + 1)..primary.end {
            let key = key_of(slot);
            if key < best_key {
                best_key = key;
                best_slot = slot;
            }
        }
        if let Some(sec) = secondary {
            for slot in sec {
                let key = key_of(slot);
                if key < best_key {
                    best_key = key;
                    best_slot = slot;
                }
            }
        }
        best_slot
    }

    fn admit(&self, id: i64, hash: u64, accessed: u64) -> Option<usize> {
        let slot = self.victim(id, hash);
        let previous = self.entry(slot);
        if previous.id < 0 || previous.id == id {
            return Some(slot);
        }
        (!self.is_pinned(previous)
            && (self.frequency.estimate_hash(hash), accessed)
                >= (
                    self.frequency.estimate(previous.id),
                    previous.accessed & CLOCK_MASK,
                ))
            .then_some(slot)
    }

    #[inline]
    fn fill(&mut self, slot: usize, weights: &[u8], scales: &[u8]) {
        let row = &mut self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        row[..weights.len()].copy_from_slice(weights);
        row[weights.len()..].copy_from_slice(scales);
    }

    #[cfg(test)]
    pub(super) fn truncate_payload_for_test(&mut self) {
        self.payload.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collisions_evict_the_least_recent_row_and_keep_both_planes() {
        let mut cache = RowCache::new(16 + 4 * (size_of::<Entry>() + 3), 100, 3).unwrap();
        for id in 0..4 {
            let result = cache.insert(id, &[id as u8, 17], &[42]);
            assert!(result.added && !result.evicted);
        }
        // Admission compares usage before recency. Give the incoming row the
        // same frequency as an untouched resident to exercise the recency tie.
        assert!(cache.get(4).is_none());
        assert_eq!(cache.get(0), Some(&[0, 17, 42][..]));
        let result = cache.insert(4, &[4, 18], &[43]);
        assert!(!result.added && result.evicted);
        assert!(cache.get(1).is_none());
        assert_eq!(cache.get(0), Some(&[0, 17, 42][..]));
        assert_eq!(cache.get(4), Some(&[4, 18, 43][..]));
        let result = cache.insert(4, &[9, 19], &[44]);
        assert!(!result.added && !result.evicted);
        assert_eq!(cache.get(4), Some(&[9, 19, 44][..]));
    }

    #[test]
    fn payload_and_index_stay_within_the_budget() {
        for budget in [1024, 4096, 65536] {
            let cache = RowCache::new(budget, 100000, 90).unwrap();
            assert!(cache.bytes() <= budget);
            assert_eq!(cache.capacity() % WAYS, 0);
            assert!(cache.bytes() >= cache.capacity() * 106);
        }
        assert!(RowCache::new(423, 100, 90).is_err());
    }

    #[test]
    fn frequently_used_rows_survive_scans_and_repeated_misses_gain_admission() {
        // Four resident rows compete for one set, with enough history counters
        // to distinguish a scan from repeated use despite hash approximation.
        let mut cache = RowCache::new(16384, 1000, 2048).unwrap();
        let payload = [0; 2048];
        assert_eq!(cache.capacity(), 4);
        for id in 0..4 {
            cache.get(id);
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..20 {
            for id in 0..4 {
                assert!(cache.get(id).is_some());
            }
        }
        for id in 4..12 {
            assert!(cache.get(id).is_none());
            assert!(!cache.insert(id, &payload, &[]).evicted);
        }
        for id in 0..4 {
            assert!(cache.get(id).is_some());
        }
        for _ in 0..100 {
            if cache.get(12).is_some() {
                break;
            }
            cache.insert(12, &payload, &[]);
        }
        assert!(cache.get(12).is_some());
    }

    #[test]
    fn usage_counts_age_as_requests_shift() {
        let mut frequency = Frequency {
            counters: vec![0; 1024],
            samples: 0,
        };
        for _ in 0..100 {
            frequency.observe(7);
        }
        let before = frequency.estimate(7);
        for _ in 0..frequency.counters.len() * 20 {
            frequency.observe(99);
        }
        assert!(frequency.estimate(7) < before);
    }

    #[test]
    fn advisory_insert_admits_into_full_cache_pins_until_consumed_and_ages_out() {
        let mut cache = RowCache::new(16384, 1000, 2048).unwrap();
        let payload = [7u8; 2048];
        let warm_payload = [42u8; 2048];
        assert_eq!(cache.capacity(), 4);
        // Fill all four ways with hot entries so normal frequency admission rejects cold rows.
        for id in 0..4 {
            cache.get(id);
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..10 {
            for id in 0..4 {
                assert!(cache.get(id).is_some());
            }
        }
        // Advisory insert admits row 100 despite zero prior frequency and protects it from
        // immediate non-advisory eviction.
        let ins = cache.insert_advisory(100, &warm_payload, &[]);
        assert!(ins.evicted);
        assert!(cache.pin_if_present(100));
        // Consuming row 100 returns its exact bytes and clears the pin.
        assert_eq!(cache.get(100), Some(&warm_payload[..]));
        // An unconsumed advisory pin ages out once one full cache turnover of ticks passes.
        // Row 101 evicts row 100 (whose pin cleared on get above), while hot row 1 stays resident.
        let ins101 = cache.insert_advisory(101, &warm_payload, &[]);
        assert!(ins101.evicted);
        assert!(cache.get(100).is_none());
        for _ in 0..cache.capacity() {
            assert!(cache.get(1).is_some());
        }
        let slot = cache.find_slot_with_hash(101, row_hash(101)).unwrap();
        assert!(!cache.is_pinned(cache.entry(slot)));
    }

    #[test]
    fn advisory_insert_does_not_evict_unconsumed_pinned_rows_when_both_candidate_sets_are_full() {
        // Use a multi-set cache (capacity >= WAYS * 8) so pins do not age out during setup.
        let mut cache = RowCache::new(131072, 2000, 2048).unwrap();
        assert!(cache.capacity() >= WAYS * 8);
        let target: i64 = 7;
        let (primary, secondary) = cache.candidate_sets(target);
        let secondary = secondary.expect("multi-set cache must have a distinct secondary set");
        assert_ne!(primary, secondary);

        // Collect 2 * WAYS rows sharing the exact same candidate set pair as `target`.
        let same_pair: Vec<i64> = (100i64..10000)
            .filter(|&id| {
                let (p, s) = cache.candidate_sets(id);
                let s = s.unwrap();
                (p == primary && s == secondary) || (p == secondary && s == primary)
            })
            .take(WAYS * 2)
            .collect();
        assert_eq!(same_pair.len(), WAYS * 2);

        let payloads: Vec<[u8; 2048]> = (0..WAYS * 2).map(|i| [(i + 1) as u8; 2048]).collect();
        for (&id, payload) in same_pair.iter().zip(&payloads) {
            let ins = cache.insert_advisory(id, payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        assert!(primary.clone().all(|s| cache.is_pinned(cache.entry(s))));
        assert!(secondary.clone().all(|s| cache.is_pinned(cache.entry(s))));

        // All 8 ways across both candidate sets are pinned: advisory and regular inserts decline.
        let target_payload = [0xAAu8; 2048];
        let overflow = cache.insert_advisory(target, &target_payload, &[]);
        assert!(!overflow.added && !overflow.evicted);
        let blocked = cache.insert(target, &target_payload, &[]);
        assert!(!blocked.added && !blocked.evicted);

        // Find a pinned row sitting in `secondary`, consume it to clear its pin, and verify
        // `target` is admitted while the other 7 pinned rows remain protected.
        let (consumed_idx, &consumed_id) = same_pair
            .iter()
            .enumerate()
            .find(|&(_, &id)| {
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                secondary.contains(&slot)
            })
            .expect("secondary set must hold pinned rows");
        assert_eq!(cache.get(consumed_id), Some(&payloads[consumed_idx][..]));
        for &id in &same_pair {
            if id != consumed_id {
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                assert!(cache.is_pinned(cache.entry(slot)));
            }
        }
        cache.get(target);
        let admitted = cache.insert(target, &target_payload, &[]);
        assert!(admitted.evicted);
        assert_eq!(cache.get(target), Some(&target_payload[..]));
    }

    #[test]
    fn single_set_cache_degrades_cleanly_without_secondary_set() {
        // Capacity == WAYS (1 set): secondary must be None across lookups, eviction, and pinning.
        let mut cache = RowCache::new(16384, 16, 2048).unwrap();
        assert_eq!(cache.capacity(), WAYS);
        let (primary, secondary) = cache.candidate_sets(42);
        assert_eq!(primary, 0..WAYS);
        assert!(secondary.is_none());

        for id in 0..WAYS as i64 {
            let payload = [(id + 1) as u8; 2048];
            let ins = cache.insert(id, &payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        // Warm every resident row (freq >= 2) so an unseen cold row is refused admission
        // (deterministic for the XxHash3_64 Frequency sketch).
        for _ in 0..2 {
            for id in 0..WAYS as i64 {
                assert_eq!(cache.get(id), Some(&[(id + 1) as u8; 2048][..]));
            }
        }
        let cold_refused = cache.insert(11, &[0x11u8; 2048], &[]);
        assert!(!cold_refused.added && !cold_refused.evicted);
        // Observe row 11 enough times to exceed all resident rows, then admit via eviction.
        for _ in 0..4 {
            assert_eq!(cache.get(11), None);
        }
        let evicted = cache.insert(11, &[0x11u8; 2048], &[]);
        assert!(!evicted.added && evicted.evicted);
        assert_eq!(cache.get(11), Some(&[0x11u8; 2048][..]));

        // Pin all 4 ways via advisory inserts (small clock delta < capacity so all 4 stay pinned
        // when checked immediately before aging, using a fresh 1-set cache).
        let mut pin_cache = RowCache::new(16384, 16, 2048).unwrap();
        for id in 0..WAYS as i64 {
            let ins = pin_cache.insert_advisory(id, &[(id + 1) as u8; 2048], &[]);
            assert!(ins.added && !ins.evicted);
        }
        // All 4 ways are pinned (clock == 4, oldest entry at tick 1 -> delta 3 < capacity 4):
        assert!(pin_cache.all_entries().all(|e| pin_cache.is_pinned(e)));
        let declined_adv = pin_cache.insert_advisory(99, &[0x99u8; 2048], &[]);
        assert!(!declined_adv.added && !declined_adv.evicted);
        // A regular insert advances clock to 5 (delta 4 == capacity), aging out the oldest pin.
        let aged_evict = pin_cache.insert(99, &[0x99u8; 2048], &[]);
        assert!(!aged_evict.added && aged_evict.evicted);
        assert_eq!(pin_cache.get(99), Some(&[0x99u8; 2048][..]));
    }

    #[test]
    fn two_set_cache_uses_distinct_secondary_set_and_evicts_across_both() {
        // Capacity == 2 * WAYS (sets == 2): exercises the distinct-secondary-set path where
        // `sets - 1 == 1`.
        let mut cache = RowCache::new(32768, WAYS * 2, 2048).unwrap();
        assert_eq!(cache.capacity(), WAYS * 2);
        for id in 0i64..64 {
            let (p, s) = cache.candidate_sets(id);
            let s = s.expect("two-set cache must have a secondary set");
            assert_ne!(p, s);
            assert!(
                (p == (0..WAYS) && s == (WAYS..WAYS * 2))
                    || (p == (WAYS..WAYS * 2) && s == (0..WAYS))
            );
        }

        // Fill all 8 ways with pinned advisory rows without any eviction or duplicates.
        let payloads: Vec<[u8; 2048]> = (0..WAYS * 2).map(|i| [(i + 10) as u8; 2048]).collect();
        for (i, payload) in payloads.iter().enumerate() {
            let ins = cache.insert_advisory(i as i64, payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        assert!(cache.all_entries().all(|e| cache.is_pinned(e)));
        let unique: std::collections::HashSet<i64> = cache.all_entries().map(|e| e.id).collect();
        assert_eq!(unique.len(), WAYS * 2);

        // insert_advisory checks is_pinned() before calling tick(): with clock == 8 and pins at
        // ticks 1..=8 (delta <= 7 < capacity 8), all 8 ways across both sets are pinned and
        // advisory admission declines without advancing the clock.
        let blocked_adv = cache.insert_advisory(100, &[0xAAu8; 2048], &[]);
        assert!(!blocked_adv.added && !blocked_adv.evicted);

        // Verify secondary-set lookup, re-pinning, and consume-to-unpin (row 0 landed in its
        // primary set since both sets started empty, so sec_id != 0).
        let sec_id = (0..WAYS * 2)
            .map(|i| i as i64)
            .find(|&id| {
                let (p, _) = cache.candidate_sets(id);
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                !p.contains(&slot)
            })
            .expect("filling 8 rows across 2 sets places rows in both sets under XxHash3_64");
        assert_ne!(sec_id, 0);
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert!(cache.pin_if_present(sec_id));
        let sec_slot = cache.find_slot_with_hash(sec_id, row_hash(sec_id)).unwrap();
        assert!(cache.is_pinned(cache.entry(sec_slot)));
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert!(!cache.is_pinned(cache.entry(sec_slot)));

        // Advancing clock to 12 via those hits plus insert() ages out the oldest unconsumed pin
        // (row 0, tick 1, freq 0), so row 100 evicts row 0 while hotter sec_id survives.
        for _ in 0..3 {
            assert_eq!(cache.get(100), None);
        }
        let admitted = cache.insert(100, &[0xAAu8; 2048], &[]);
        assert!(!admitted.added && admitted.evicted);
        assert_eq!(cache.get(0), None);
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert_eq!(cache.get(100), Some(&[0xAAu8; 2048][..]));
        let unique_after: std::collections::HashSet<i64> =
            cache.all_entries().map(|e| e.id).collect();
        assert_eq!(unique_after.len(), WAYS * 2);
    }

    #[test]
    fn two_choice_sets_balance_load_without_duplicates_and_preserve_high_reread_hit_rate() {
        // Sized to hold exactly 4,096 slots (1,024 four-way sets) with row_bytes = 64;
        // RowCache::new reserves history_bytes = (budget / 64).clamp(16, 1<<20).next_power_of_two().
        let row_bytes = 64;
        let sets = 1024;
        let capacity = sets * WAYS;
        let payload_bytes = capacity * (size_of::<Entry>() + row_bytes);
        let budget = 8192 + payload_bytes;
        let mut cache = RowCache::new(budget, capacity * 4, row_bytes).unwrap();
        let cap = cache.capacity();
        assert_eq!(cap, capacity);

        // #269-shaped 75% load working set: A (25%), A', B (75%), B', A''.
        let n_a = (cap * 75) / 400;
        let n_b = (cap * 75 * 3) / 400;
        let mut payload = [0u8; 64];
        let mut access = |cache: &mut RowCache, id: i64| -> bool {
            if let Some(bytes) = cache.get(id) {
                assert_eq!(bytes[0], (id & 0xFF) as u8);
                assert_eq!(bytes[63], ((id >> 8) & 0xFF) as u8);
                return true;
            }
            payload[0] = (id & 0xFF) as u8;
            payload[63] = ((id >> 8) & 0xFF) as u8;
            cache.insert(id, &payload, &[]);
            false
        };

        for id in 0..n_a as i64 {
            access(&mut cache, id);
        }
        for id in 0..n_a as i64 {
            access(&mut cache, id);
        }
        for id in n_a as i64..(n_a + n_b) as i64 {
            access(&mut cache, id);
        }

        let mut b2_hits = 0usize;
        for id in n_a as i64..(n_a + n_b) as i64 {
            if access(&mut cache, id) {
                b2_hits += 1;
            }
        }
        let mut a3_hits = 0usize;
        for id in 0..n_a as i64 {
            if access(&mut cache, id) {
                a3_hits += 1;
            }
        }

        let b2_rate = b2_hits as f64 / n_b as f64;
        let a3_rate = a3_hits as f64 / n_a as f64;
        // Thresholds are deterministic for XxHash3_64 (~98.4%+ vs ~84% for single-set 4-way).
        assert!(
            b2_rate >= 0.98,
            "expected >=98.0% B re-read hit rate at 75% load, got {:.2}%",
            b2_rate * 100.0
        );
        assert!(
            a3_rate >= 0.98,
            "expected >=98.0% A re-read hit rate at 75% load, got {:.2}%",
            a3_rate * 100.0
        );

        // Verify zero duplicate row IDs across the entire cache and update-in-place works
        // even when a row lives in its secondary candidate set.
        let mut seen = std::collections::HashSet::new();
        let mut in_secondary = None;
        for (slot, entry) in cache.all_entries().enumerate() {
            if entry.id >= 0 {
                assert!(seen.insert(entry.id), "duplicate resident row {}", entry.id);
                let (p, _) = cache.candidate_sets(entry.id);
                if !(p.start..p.end).contains(&slot) {
                    in_secondary.get_or_insert(entry.id);
                }
            }
        }
        let sec_id = in_secondary.expect("some rows must reside in their secondary set");
        assert!(cache.pin_if_present(sec_id));
        let sec_slot = cache.find_slot_with_hash(sec_id, row_hash(sec_id)).unwrap();
        assert!(cache.is_pinned(cache.entry(sec_slot)));
        let updated = [0x5Au8; 64];
        let ins = cache.insert(sec_id, &updated, &[]);
        assert!(!ins.added && !ins.evicted);
        assert_eq!(cache.get(sec_id), Some(&updated[..]));
        // Still zero duplicates after in-place update of a secondary-set entry.
        let occurrences = cache.all_entries().filter(|e| e.id == sec_id).count();
        assert_eq!(occurrences, 1);
    }

    fn cache_with_sets(sets: usize, row_bytes: usize) -> RowCache {
        let set_bytes = (row_bytes + size_of::<Entry>()) * WAYS;
        let cache = RowCache::new(sets * set_bytes + 4096, sets * WAYS, row_bytes).unwrap();
        assert_eq!(cache.capacity(), sets * WAYS);
        cache
    }

    #[test]
    fn lemire_candidate_sets_stay_distinct_and_cover_every_set() {
        for sets in [2usize, 3, 7, 17, 1024] {
            let cache = cache_with_sets(sets, 8);
            assert_eq!(
                cache.entries.as_ptr() as usize % 64,
                0,
                "each four-way EntrySet must be 64-byte cache-line aligned"
            );
            for hash in [0, 1, u64::MAX, 1 << 32, (1 << 32) - 1] {
                let (primary, secondary) = cache.candidate_sets_from_hash(hash);
                assert_eq!(primary.end - primary.start, WAYS);
                assert_eq!(primary.start % WAYS, 0);
                assert!(primary.end <= cache.capacity());
                let secondary = secondary.expect("multi-set cache must have a secondary set");
                assert_eq!(secondary.end - secondary.start, WAYS);
                assert_eq!(secondary.start % WAYS, 0);
                assert!(secondary.end <= cache.capacity());
                assert_ne!(primary.start, secondary.start);
            }
            let mut primary_covered = vec![false; sets];
            let mut secondary_covered = vec![false; sets];
            for id in 0..(sets * 64) as i64 {
                let (primary, secondary) = cache.candidate_sets_from_hash(row_hash(id));
                let primary_set = primary.start / WAYS;
                let secondary = secondary.expect("multi-set cache must have a secondary set");
                let secondary_set = secondary.start / WAYS;
                assert!(primary_set < sets && secondary_set < sets);
                assert_ne!(primary_set, secondary_set);
                primary_covered[primary_set] = true;
                secondary_covered[secondary_set] = true;
            }
            assert!(
                primary_covered.iter().all(|covered| *covered),
                "primary sets missing coverage for {sets}"
            );
            assert!(
                secondary_covered.iter().all(|covered| *covered),
                "secondary sets missing coverage for {sets}"
            );
        }
    }

    #[test]
    fn hashed_get_and_insert_match_hash_recomputing_variants() {
        let row_bytes = 32;
        let mut direct = cache_with_sets(17, row_bytes);
        let mut hashed = cache_with_sets(17, row_bytes);
        let weights_len = 24;
        let scales_len = row_bytes - weights_len;
        for id in 0..48i64 {
            let weights: Vec<u8> = (0..weights_len)
                .map(|index| (id as u8).wrapping_add((index * 7) as u8))
                .collect();
            let scales: Vec<u8> = (0..scales_len)
                .map(|index| (id as u8).wrapping_add((index * 11 + 3) as u8))
                .collect();
            let expected = direct.insert(id, &weights, &scales);
            let actual = hashed.insert_hashed(id, RowCache::hash(id), &weights, &scales);
            assert_eq!(actual.added, expected.added);
            assert_eq!(actual.evicted, expected.evicted);
        }
        for id in (0..64i64).chain([0, 7, 7, 24, 40]) {
            assert_eq!(direct.get(id), hashed.get_hashed(id, RowCache::hash(id)));
        }
        for id in [0i64, 3, 49, 60, 70, 100, 3] {
            let weights = vec![id as u8 ^ 0x5A; weights_len];
            let scales = vec![id as u8 ^ 0xA5; scales_len];
            let expected = direct.insert(id, &weights, &scales);
            let actual = hashed.insert_hashed(id, RowCache::hash(id), &weights, &scales);
            assert_eq!(actual.added, expected.added);
            assert_eq!(actual.evicted, expected.evicted);
        }
        assert_eq!(direct.clock, hashed.clock);
        assert_eq!(direct.frequency.samples, hashed.frequency.samples);
        assert_eq!(direct.frequency.counters, hashed.frequency.counters);
        assert_eq!(direct.payload, hashed.payload);
        let direct_entries: Vec<_> = direct
            .all_entries()
            .map(|entry| (entry.id, entry.accessed))
            .collect();
        let hashed_entries: Vec<_> = hashed
            .all_entries()
            .map(|entry| (entry.id, entry.accessed))
            .collect();
        assert_eq!(direct_entries, hashed_entries);
    }

    #[test]
    fn lemire_indexing_preserves_hot_set_retention_and_eviction_balance_under_pressure() {
        // 1,024 four-way sets = 4,096 slots; warm a 1,024-row hot working set, then stream
        // 4,096 cold one-hit rows through the cache to force sustained eviction pressure.
        let sets = 1024usize;
        let row_bytes = 64usize;
        let set_bytes = (row_bytes + size_of::<Entry>()) * WAYS;
        let mut cache = RowCache::new(sets * set_bytes + 8192, sets * WAYS, row_bytes).unwrap();
        assert_eq!(cache.capacity(), sets * WAYS);
        let payload = [0x3Cu8; 64];
        let hot_rows = 1024i64;
        for id in 0..hot_rows {
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..6 {
            for id in 0..hot_rows {
                assert!(cache.get(id).is_some());
            }
        }
        let mut evictions = 0usize;
        for id in 10_000i64..14_096i64 {
            assert!(cache.get(id).is_none());
            let ins = cache.insert(id, &payload, &[]);
            evictions += usize::from(ins.evicted);
        }
        assert!(evictions > 0, "oversubscribed stream must exercise eviction");
        // Hot rows should survive the cold scan at >= 98% retention with zero duplicates.
        let hot_hits = (0..hot_rows).filter(|&id| cache.get(id).is_some()).count();
        let retention = hot_hits as f64 / hot_rows as f64;
        assert!(
            retention >= 0.98,
            "expected >=98% hot-set retention under cold scan pressure, got {:.2}%",
            retention * 100.0
        );
        let mut seen = std::collections::HashSet::new();
        for entry in cache.all_entries() {
            if entry.id >= 0 {
                assert!(seen.insert(entry.id), "duplicate resident row {}", entry.id);
            }
        }
    }
}
