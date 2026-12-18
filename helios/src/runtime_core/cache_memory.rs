/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed virtual aliases let immutable continuation rows borrow KV storage.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
};

use super::{
    NativeResources, Storage,
    driver::{AllocationProperties, Location},
    format::{Core, Memory, invalid},
};
use crate::Result;
use flare_selene::CacheGeometry;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ChunkTier {
    #[default]
    Device,
    Host,
}

#[derive(Clone, Debug)]
struct Chunk {
    plane: usize,
    offset: u64,
    bytes: u64,
    row_offset: u64,
    row_bytes: u64,
    tier: ChunkTier,
}

impl Chunk {
    fn record_conflicts(
        &self,
        geometry: &CacheGeometry,
        execution: u64,
        aliases: &mut [Range<u32>],
    ) {
        if self.row_bytes == 0 {
            return;
        }
        let row = geometry.row.unit_bytes;
        let unit = geometry.planes[self.plane].unit_bytes;
        let plane_bytes = geometry.page_capacity * unit;
        let end = self.row_offset + self.row_bytes;
        for id in
            (self.row_offset / row).max(execution)..end.div_ceil(row).min(geometry.row_capacity)
        {
            let first = self.offset + (id * row).saturating_sub(self.row_offset);
            let last = (self.offset + ((id + 1) * row).min(end) - self.row_offset).min(plane_bytes);
            if first < last {
                let range = &mut aliases[(id - execution) as usize];
                range.start = range.start.min((first / unit) as u32);
                range.end = range.end.max(last.div_ceil(unit) as u32);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Layout {
    alignment: u64,
    fixed_bytes: u64,
    sentinel_granules: u64,
    chunks: Vec<Chunk>,
    pub aliases: Vec<Range<u32>>,
}

/// Physical bytes saved by aliasing full granules inside null continuation row zero onto one page.
pub(super) fn sentinel_saved_bytes(row_bytes: u64, alignment: u64) -> u64 {
    (row_bytes / alignment).saturating_sub(1) * alignment
}

pub(super) fn alias_plane(
    unit: u64,
    largest: u64,
    largest_count: u64,
    row: u64,
    page: u64,
    alignment: u64,
) -> bool {
    // A tiny plane can exclude hundreds of pages for one mapping granule. Borrow
    // from planes whose granules span at most a row's page cost, including the densest.
    // When a single row already spans at least two mapping-granule bands of the densest
    // planes, a half-width plane (largest == 2 * unit) aligns every granule boundary to
    // an even densest-plane granule boundary; midpoint-ordered placement pairs it with
    // the enclosing densest-plane band without widening any row's conflict span.
    unit == largest
        || alignment.div_ceil(unit) <= row.div_ceil(page)
        || (largest == unit.saturating_mul(2)
            && row.div_ceil(largest_count.saturating_mul(alignment).max(1)) >= 2)
}

pub(super) fn eligible_planes(geometry: &CacheGeometry, row_alignment: u64) -> Vec<bool> {
    let largest = geometry.planes.iter().map(|p| p.unit_bytes).max().unwrap();
    let largest_count = geometry
        .planes
        .iter()
        .filter(|p| p.unit_bytes == largest)
        .count() as u64;
    let row_bytes = geometry.row.unit_bytes;
    let page_bytes = geometry.page_bytes();
    geometry
        .planes
        .iter()
        .map(|p| alias_plane(p.unit_bytes, largest, largest_count, row_bytes, page_bytes, row_alignment))
        .collect()
}

#[cfg(test)]
pub(super) fn union_aliases(layouts: &[Layout], snapshots: usize) -> Vec<Range<u32>> {
    let mut union = vec![u32::MAX..0; snapshots];
    for layout in layouts {
        for (u, range) in union.iter_mut().zip(&layout.aliases) {
            if !range.is_empty() {
                u.start = u.start.min(range.start);
                u.end = u.end.max(range.end);
            }
        }
    }
    for u in &mut union {
        if *u == (u32::MAX..0) {
            *u = 0..0;
        }
    }
    union
}

impl Layout {
    /// Fixed continuation-row physical segments: `(mapping_count, chunk_bytes, tail_bytes)`.
    /// When `sentinel_granules > 1`, null row zero's leading granules alias one `alignment`-sized
    /// physical chunk across `mapping_count` offsets and `tail_bytes` backs the remainder;
    /// otherwise one chunk covers `fixed_bytes` with `tail_bytes == 0`.
    fn fixed_segments(&self) -> (u64, u64, u64) {
        let count = self.sentinel_granules.max(1);
        let granule = if count > 1 {
            self.alignment
        } else {
            self.fixed_bytes
        };
        (count, granule, self.fixed_bytes - granule * count)
    }

    /// Backing handles and per-device address mappings created by this layout.
    pub(super) fn handle_charge(&self, row_readers: u64, plane_readers: &[u64]) -> Result<u64> {
        let (count, granule, tail) = self.fixed_segments();
        let mut fixed_charge = if granule > 0 {
            1u64.checked_add(
                count
                    .checked_mul(row_readers)
                    .ok_or_else(|| invalid("mapping handle count overflow"))?,
            )
            .ok_or_else(|| invalid("mapping handle count overflow"))?
        } else {
            0
        };
        if tail > 0 {
            fixed_charge = fixed_charge
                .checked_add(1)
                .and_then(|n| n.checked_add(row_readers))
                .ok_or_else(|| invalid("mapping handle count overflow"))?;
        }
        self.chunks
            .iter()
            .try_fold(fixed_charge, |total, chunk| {
                total
                    .checked_add(1)
                    .and_then(|n| n.checked_add(plane_readers[chunk.plane]))
                    .and_then(|n| n.checked_add(if chunk.row_bytes == 0 { 0 } else { row_readers }))
                    .ok_or_else(|| invalid("mapping handle count overflow"))
            })
    }

    #[cfg(test)]
    pub(super) fn row_conflicts(&self, geometry: &CacheGeometry, row: u64) -> BTreeSet<u64> {
        let start = row * geometry.row.unit_bytes;
        let end = start + geometry.row.unit_bytes;
        let mut pages = BTreeSet::new();
        for chunk in &self.chunks {
            let low = start.max(chunk.row_offset);
            let high = end.min(chunk.row_offset + chunk.row_bytes);
            if low < high {
                let unit = geometry.planes[chunk.plane].unit_bytes;
                pages.extend(
                    (chunk.offset + low - chunk.row_offset) / unit
                        ..(chunk.offset + high - chunk.row_offset)
                            .div_ceil(unit)
                            .min(geometry.page_capacity),
                );
            }
        }
        pages
    }

    #[cfg(test)]
    pub(super) fn verify_physical_invariants(&self, geometry: &CacheGeometry, execution: u64) {
        let (count, granule, tail) = self.fixed_segments();
        assert_eq!(count * granule + tail, self.fixed_bytes);
        if execution > 0 && geometry.row.unit_bytes / self.alignment > 1 {
            assert_eq!(
                self.sentinel_granules,
                geometry.row.unit_bytes / self.alignment
            );
            assert_eq!(granule, self.alignment);
        } else {
            assert_eq!(self.sentinel_granules, 0);
            assert_eq!(tail, 0);
        }
        for (plane, p) in geometry.planes.iter().enumerate() {
            let mut pieces: Vec<_> = self.chunks.iter().filter(|c| c.plane == plane).collect();
            pieces.sort_by_key(|c| c.offset);
            let mut end = 0;
            for piece in pieces {
                assert_eq!(piece.offset, end, "plane {plane} gap/overlap");
                assert_eq!(piece.bytes % self.alignment, 0);
                assert_eq!(piece.row_offset % self.alignment, 0);
                assert!(piece.row_bytes == 0 || piece.row_bytes == piece.bytes);
                end += piece.bytes;
            }
            assert_eq!(
                end,
                (geometry.page_capacity * p.unit_bytes).div_ceil(self.alignment) * self.alignment,
                "plane {plane} total coverage"
            );
        }
        let mut mapped: Vec<_> = self.chunks.iter().filter(|c| c.row_bytes != 0).collect();
        mapped.sort_by_key(|c| c.row_offset);
        let mut cursor = self.fixed_bytes;
        for chunk in mapped {
            assert_eq!(chunk.row_offset, cursor);
            cursor += chunk.row_bytes;
        }
        assert_eq!(
            cursor.max(self.fixed_bytes),
            (geometry.row_capacity * geometry.row.unit_bytes).div_ceil(self.alignment)
                * self.alignment
        );
        for (snapshot, range) in self.aliases.iter().enumerate() {
            let touched = self.row_conflicts(geometry, execution + snapshot as u64);
            if touched.is_empty() {
                assert_eq!(range, &(0..0));
            } else {
                assert!((range.start as u64) <= *touched.first().unwrap());
                assert!((range.end as u64) > *touched.last().unwrap());
            }
        }
    }

    pub fn new(
        geometry: &CacheGeometry,
        execution: u64,
        alignments: &[u64],
        row_alignment: u64,
    ) -> Result<Self> {
        let mut layout = Self::unmerged(geometry, execution, alignments, row_alignment)?;
        layout.pack_rows(geometry)?;
        Ok(layout)
    }

    fn unmerged(
        geometry: &CacheGeometry,
        execution: u64,
        alignments: &[u64],
        row_alignment: u64,
    ) -> Result<Self> {
        if alignments.len() != geometry.planes.len()
            || alignments
                .iter()
                .any(|&alignment| alignment != row_alignment)
        {
            return Err(invalid(
                "cache aliases require matching CUDA allocation granularity",
            ));
        }
        // Interleave short page runs so a snapshot borrows approximately its
        // own byte cost in logical pages. Requests allocate low page IDs first.
        let group = if geometry.row_capacity == execution {
            geometry.page_capacity
        } else {
            (geometry.row.unit_bytes / geometry.page_bytes() / 8).clamp(1, 32)
        };
        Self::grouped(geometry, execution, row_alignment, group)
    }

    fn grouped(
        geometry: &CacheGeometry,
        execution: u64,
        row_alignment: u64,
        group: u64,
    ) -> Result<Self> {
        let row_bytes = geometry.row.unit_bytes;
        let fixed_bytes = (execution * row_bytes).div_ceil(row_alignment) * row_alignment;
        let row_end = (geometry.row_capacity * row_bytes).div_ceil(row_alignment) * row_alignment;
        let snapshots = geometry.row_capacity - execution;
        let mut aliases = vec![u32::MAX..0; snapshots as usize];
        let mut cursor = fixed_bytes;
        let mut chunks = Vec::new();
        let eligible = eligible_planes(geometry, row_alignment);
        let mut remaining_prefix: Vec<u64> = geometry
            .planes
            .iter()
            .map(|p| {
                (geometry.page_capacity * p.unit_bytes).div_ceil(row_alignment) * row_alignment
            })
            .collect();
        // Order eligible backing chunks by descending logical-page interval midpoint so
        // wider granules sit centered within the matching page band of denser planes
        // rather than extending a row's enclosing conflict range across adjacent bands.
        struct PlannedChunk {
            midpoint: u64,
            page_end: u64,
            unit_bytes: u64,
            plane: usize,
            offset: u64,
            bytes: u64,
        }
        let mut planned = Vec::new();
        for (plane, p) in geometry.planes.iter().enumerate() {
            if !eligible[plane] {
                continue;
            }
            let plane_aligned = remaining_prefix[plane];
            for group_id in 0..geometry.page_capacity.div_ceil(group) {
                let first = group_id * group;
                let last = (first + group).min(geometry.page_capacity);
                let offset = first * p.unit_bytes / row_alignment * row_alignment;
                let end = if last == geometry.page_capacity {
                    plane_aligned
                } else {
                    last * p.unit_bytes / row_alignment * row_alignment
                };
                if end == offset {
                    continue;
                }
                let page_start = offset / p.unit_bytes;
                let page_end = end.div_ceil(p.unit_bytes).min(geometry.page_capacity);
                planned.push(PlannedChunk {
                    midpoint: page_start.saturating_add(page_end),
                    page_end,
                    unit_bytes: p.unit_bytes,
                    plane,
                    offset,
                    bytes: end - offset,
                });
            }
        }
        // Within each plane, chunks partition [0, plane_aligned) contiguously and both
        // midpoint and page_end are monotone in offset, so sorting visits each eligible
        // plane in strictly descending offset order.
        planned.sort_unstable_by_key(|c| {
            (
                std::cmp::Reverse(c.midpoint),
                std::cmp::Reverse(c.page_end),
                std::cmp::Reverse(c.unit_bytes),
                c.plane,
                std::cmp::Reverse(c.offset),
            )
        });
        for item in planned {
            if cursor == row_end {
                break;
            }
            debug_assert_eq!(remaining_prefix[item.plane], item.offset + item.bytes);
            let mapped = item.bytes.min(row_end - cursor);
            let chunk = Chunk {
                plane: item.plane,
                offset: item.offset,
                bytes: mapped,
                row_offset: cursor,
                row_bytes: mapped,
                tier: ChunkTier::Device,
            };
            chunk.record_conflicts(geometry, execution, &mut aliases);
            chunks.push(chunk);
            cursor += mapped;
            remaining_prefix[item.plane] = item.offset;
            if mapped < item.bytes {
                // NVIDIA Linux driver 615.71.10 rejects partial-handle cuMemMap aliases on
                // Blackwell VMM allocations when a trailing unaliased tail shares the handle.
                // Keep the unaliased plane tail as an independent physical handle.
                chunks.push(Chunk {
                    plane: item.plane,
                    offset: item.offset + mapped,
                    bytes: item.bytes - mapped,
                    row_offset: cursor,
                    row_bytes: 0,
                    tier: ChunkTier::Device,
                });
                break;
            }
        }
        for (plane, bytes) in remaining_prefix.into_iter().enumerate() {
            if bytes > 0 {
                chunks.push(Chunk {
                    plane,
                    offset: 0,
                    bytes,
                    row_offset: cursor,
                    row_bytes: 0,
                    tier: ChunkTier::Device,
                });
            }
        }
        if cursor < row_end {
            return Err(invalid("KV backing cannot cover continuation aliases"));
        }
        for range in &mut aliases {
            if *range == (u32::MAX..0) {
                *range = 0..0;
            } else if range.start >= range.end {
                return Err(invalid("continuation alias lacks a KV conflict range"));
            }
        }
        let sentinel_granules = if execution > 0 && row_bytes / row_alignment > 1 {
            row_bytes / row_alignment
        } else {
            0
        };
        Ok(Self {
            alignment: row_alignment,
            fixed_bytes,
            sentinel_granules,
            chunks,
            aliases,
        })
    }

    /// Permute equal page spans, then merge adjacent backing inside one row.
    /// Neither operation changes any row's conflicting KV pages. Chunks crossing
    /// a row boundary retain their row span and are never moved or merged.
    fn pack_rows(&mut self, geometry: &CacheGeometry) -> Result<()> {
        let row_bytes = geometry.row.unit_bytes;
        let contained_row = |chunk: &Chunk| {
            if chunk.row_bytes == 0 || chunk.row_bytes != chunk.bytes {
                return None;
            }
            let row = chunk.row_offset / row_bytes;
            let end = chunk.row_offset.checked_add(chunk.bytes)?;
            ((end - 1) / row_bytes == row).then_some(row)
        };
        let mut spans: BTreeMap<(u64, u64, u64), Vec<usize>> = BTreeMap::new();
        for (index, chunk) in self.chunks.iter().enumerate() {
            spans
                .entry((
                    geometry.planes[chunk.plane].unit_bytes,
                    chunk.offset,
                    chunk.bytes,
                ))
                .or_default()
                .push(index);
        }
        let mut spans: Vec<_> = spans.into_values().collect();
        spans.retain(|indices| {
            indices
                .iter()
                .any(|&i| contained_row(&self.chunks[i]).is_some())
        });
        spans.sort_by_key(|indices| {
            indices
                .iter()
                .filter_map(|&i| {
                    (self.chunks[i].row_bytes != 0).then_some(self.chunks[i].row_offset)
                })
                .min()
                .unwrap()
        });
        let mut previous: HashMap<(u64, usize), u64> = HashMap::new();
        for indices in spans {
            let mut available: BTreeSet<_> =
                indices.iter().map(|&i| self.chunks[i].plane).collect();
            let mut assignments = vec![None; indices.len()];
            // Favor the plane already present at the adjacent page span in this
            // row. Every candidate has identical byte and logical-page geometry.
            for (assignment, &index) in assignments.iter_mut().zip(&indices) {
                let chunk = &self.chunks[index];
                let Some(row) = contained_row(chunk) else {
                    continue;
                };
                if let Some(plane) = available.iter().copied().find(|&plane| {
                    previous.get(&(row, plane)).copied() == chunk.offset.checked_add(chunk.bytes)
                }) {
                    *assignment = Some(plane);
                    available.remove(&plane);
                }
            }
            let mut remaining = available.into_iter();
            for (&index, assignment) in indices.iter().zip(assignments) {
                let chunk = &mut self.chunks[index];
                chunk.plane = assignment.unwrap_or_else(|| remaining.next().unwrap());
                if let Some(row) = contained_row(chunk) {
                    previous.insert((row, chunk.plane), chunk.offset);
                }
            }
        }

        let mut rows: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (index, chunk) in self.chunks.iter().enumerate() {
            if let Some(row) = contained_row(chunk) {
                rows.entry(row).or_default().push(index);
            }
        }
        let mut retained = vec![true; self.chunks.len()];
        let mut replacements: HashMap<usize, Vec<Chunk>> = HashMap::new();
        for mut indices in rows.into_values() {
            indices.sort_by_key(|&i| self.chunks[i].row_offset);
            // Only move chunks within an uninterrupted interval of this row.
            let mut start = 0;
            while start < indices.len() {
                let mut end = start + 1;
                while end < indices.len() {
                    let previous = &self.chunks[indices[end - 1]];
                    if previous.row_offset.checked_add(previous.row_bytes)
                        != Some(self.chunks[indices[end]].row_offset)
                    {
                        break;
                    }
                    end += 1;
                }
                let interval = &indices[start..end];
                let mut chunks: Vec<_> = interval.iter().map(|&i| self.chunks[i].clone()).collect();
                chunks.sort_by_key(|c| (c.plane, c.offset));
                let mut merged: Vec<Chunk> = Vec::new();
                for chunk in chunks {
                    if let Some(last) = merged.last_mut().filter(|last| {
                        last.plane == chunk.plane
                            && last.offset.checked_add(last.bytes) == Some(chunk.offset)
                    }) {
                        last.bytes = last.bytes.checked_add(chunk.bytes).ok_or_else(|| {
                            invalid("merged cache backing overflows address space")
                        })?;
                        last.row_bytes = last.bytes;
                    } else {
                        merged.push(chunk);
                    }
                }
                let mut cursor = self.chunks[interval[0]].row_offset;
                for chunk in &mut merged {
                    chunk.row_offset = cursor;
                    cursor = cursor.checked_add(chunk.row_bytes).ok_or_else(|| {
                        invalid("merged continuation mapping overflows address space")
                    })?;
                }
                for &index in interval {
                    retained[index] = false;
                }
                replacements.insert(interval[0], merged);
                start = end;
            }
        }
        let chunks = std::mem::take(&mut self.chunks);
        for (index, chunk) in chunks.into_iter().enumerate() {
            if let Some(merged) = replacements.remove(&index) {
                self.chunks.extend(merged);
            } else if retained[index] {
                self.chunks.push(chunk);
            }
        }
        Ok(())
    }

    /// Use only pages already eligible for a live snapshot prefix. Group the
    /// longest contiguous run available in one plane into one physical handle.
    fn pack_prefixes(&self, geometry: &CacheGeometry, execution: u64) -> Option<Self> {
        let row_bytes = geometry.row.unit_bytes;
        let mut cursor = self.fixed_bytes;
        let mut row_end = cursor;
        let mut remaining = vec![0; geometry.planes.len()];
        let mut borrowed = vec![false; remaining.len()];
        for chunk in &self.chunks {
            remaining[chunk.plane] = remaining[chunk.plane].max(chunk.offset + chunk.bytes);
            borrowed[chunk.plane] |= chunk.row_bytes > 0;
            row_end += chunk.row_bytes;
        }
        let mut chunks = Vec::new();
        let mut aliases = vec![u32::MAX..0; self.aliases.len()];
        while cursor < row_end {
            let row = cursor / row_bytes - execution;
            let floor = u64::from(self.aliases[row as usize].start);
            let (length, _, std::cmp::Reverse(plane)) = geometry
                .planes
                .iter()
                .enumerate()
                .filter(|(plane, _)| borrowed[*plane])
                .filter_map(|(plane, p)| {
                    let low = (floor * p.unit_bytes).div_ceil(self.alignment) * self.alignment;
                    let length = remaining[plane].saturating_sub(low).min(row_end - cursor);
                    (length > 0).then_some((
                        length,
                        remaining[plane].div_ceil(p.unit_bytes),
                        std::cmp::Reverse(plane),
                    ))
                })
                .max()?;
            remaining[plane] -= length;
            let offset = remaining[plane];
            let end = cursor + length;
            let chunk = Chunk {
                plane,
                offset,
                bytes: length,
                row_offset: cursor,
                row_bytes: length,
                tier: ChunkTier::Device,
            };
            chunk.record_conflicts(geometry, execution, &mut aliases);
            chunks.push(chunk);
            cursor = end;
        }
        // A compacted row can extend toward higher page IDs, where an earlier
        // snapshot already excludes those pages. Every old row still works
        // with the same occupied low KV prefix, including after other rows are freed.
        let mut covered = u32::MAX..0;
        for (planned, compact) in self.aliases.iter().zip(&mut aliases) {
            if planned.is_empty() {
                if !Range::is_empty(compact) {
                    return None;
                }
                *compact = 0..0;
                continue;
            }
            if !covered.is_empty() && (planned.end < covered.start || planned.start > covered.end) {
                return None;
            }
            covered.start = covered.start.min(planned.start);
            covered.end = covered.end.max(planned.end);
            if Range::is_empty(compact) || compact.start < planned.start || compact.end > covered.end {
                return None;
            }
        }
        for (plane, bytes) in remaining.into_iter().enumerate() {
            if bytes > 0 {
                chunks.push(Chunk {
                    plane,
                    offset: 0,
                    bytes,
                    row_offset: row_end,
                    row_bytes: 0,
                    tier: ChunkTier::Device,
                });
            }
        }
        Some(Self {
            alignment: self.alignment,
            fixed_bytes: self.fixed_bytes,
            sentinel_granules: self.sentinel_granules,
            chunks,
            aliases,
        })
    }

    /// Assigns physical chunks past the granule-aligned boundary for `device_pages` on each
    /// unpinned KV plane to host-backed CUDA VMM while keeping `[0, device_pages)` and every
    /// plane marked `pin_in_device` strictly in device memory (VRAM). Any chunk straddling an
    /// unpinned plane's tier boundary is split at the granule boundary so each `cuMemCreate`
    /// handle belongs to one physical memory location.
    #[cfg(test)]
    pub(super) fn split_host_tier(
        &mut self,
        geometry: &CacheGeometry,
        device_pages: u64,
    ) -> Result<()> {
        let unpinned = vec![false; geometry.planes.len()];
        self.split_host_tier_with_pins(geometry, device_pages, &unpinned)
    }

    pub(super) fn split_host_tier_with_pins(
        &mut self,
        geometry: &CacheGeometry,
        device_pages: u64,
        pinned_planes: &[bool],
    ) -> Result<()> {
        if pinned_planes.len() != geometry.planes.len() {
            return Err(invalid("pinned plane mask length must match KV plane count"));
        }
        let clamped_pages = device_pages.min(geometry.page_capacity);
        let device_ends: Vec<u64> = geometry
            .planes
            .iter()
            .zip(pinned_planes)
            .map(|(plane, &pinned)| {
                let pages = if pinned {
                    geometry.page_capacity
                } else {
                    clamped_pages
                };
                pages
                    .checked_mul(plane.unit_bytes)
                    .and_then(|bytes| bytes.div_ceil(self.alignment).checked_mul(self.alignment))
                    .ok_or_else(|| invalid("tiered cache boundary overflows address space"))
            })
            .collect::<Result<_>>()?;
        let mut split = Vec::with_capacity(self.chunks.len());
        for chunk in std::mem::take(&mut self.chunks) {
            let device_end = device_ends[chunk.plane];
            let chunk_end = chunk
                .offset
                .checked_add(chunk.bytes)
                .ok_or_else(|| invalid("cache chunk overflows address space"))?;
            if chunk_end <= device_end {
                split.push(Chunk {
                    tier: ChunkTier::Device,
                    ..chunk
                });
            } else if chunk.offset >= device_end {
                split.push(Chunk {
                    tier: ChunkTier::Host,
                    ..chunk
                });
            } else {
                let low_bytes = device_end - chunk.offset;
                let high_bytes = chunk.bytes - low_bytes;
                let (low_row_bytes, high_row_offset, high_row_bytes) = if chunk.row_bytes != 0 {
                    debug_assert_eq!(chunk.row_bytes, chunk.bytes);
                    (low_bytes, chunk.row_offset + low_bytes, high_bytes)
                } else {
                    (0, chunk.row_offset, 0)
                };
                split.push(Chunk {
                    plane: chunk.plane,
                    offset: chunk.offset,
                    bytes: low_bytes,
                    row_offset: chunk.row_offset,
                    row_bytes: low_row_bytes,
                    tier: ChunkTier::Device,
                });
                split.push(Chunk {
                    plane: chunk.plane,
                    offset: device_end,
                    bytes: high_bytes,
                    row_offset: high_row_offset,
                    row_bytes: high_row_bytes,
                    tier: ChunkTier::Host,
                });
            }
        }
        self.chunks = split;
        Ok(())
    }

    /// Physical bytes backed by `(device_vram, host_vmm)` across fixed execution rows and KV chunks.
    pub(super) fn tier_bytes(&self) -> (u64, u64) {
        let (_, granule, tail) = self.fixed_segments();
        let mut device = granule + tail;
        let mut host = 0u64;
        for chunk in &self.chunks {
            match chunk.tier {
                ChunkTier::Device => device += chunk.bytes,
                ChunkTier::Host => host += chunk.bytes,
            }
        }
        (device, host)
    }
}

// Linux UVM uses one NVIDIA Resource Manager (RM) client for external GPU
// mappings. Its automatic handle range (RS_UNIQUE_HANDLE_RANGE) contains
// 524,288 entries shared by VMM handles and other driver objects.
pub(super) const RM_HANDLE_RANGE: u64 = 1 << 19;

pub(super) fn local_handle_limit(os: &str, clustered: bool) -> Option<u64> {
    (os == "linux" && !clustered).then_some(RM_HANDLE_RANGE)
}

/// Per-plane device-pinning flags aligned with `geometry.planes` (sorted by allocation name).
pub(super) fn pinned_kv_planes(core: &Core, geometry: &CacheGeometry) -> Result<Vec<bool>> {
    geometry
        .planes
        .iter()
        .map(|plane| {
            core.allocations
                .iter()
                .find(|a| a.name == plane.name)
                .and_then(|a| a.sizing.as_ref())
                .map(|s| s.pin_in_device)
                .ok_or_else(|| invalid("KV plane lacks runtime sizing metadata"))
        })
        .collect()
}

pub(super) fn compact_cache_layouts(
    ranks: &[NativeResources],
    geometry: &[CacheGeometry],
    layouts: &mut [Layout],
    execution: u64,
    limit: Option<u64>,
    device_pages: Option<u64>,
    pinned_planes: &[Vec<bool>],
) -> Result<(u64, u64)> {
    let rank_readers: Vec<_> = ranks
        .iter()
        .map(|rank| {
            let fixed: Vec<_> = rank
                .allocations
                .values()
                .map(|a| (a.address, a.mappings.len() as u64))
                .collect();
            (&rank.peer_readers, fixed)
        })
        .collect();
    compact_cache_layouts_with_readers(
        &rank_readers,
        geometry,
        layouts,
        execution,
        limit,
        device_pages,
        pinned_planes,
    )
}

fn compact_cache_layouts_with_readers(
    ranks: &[(&HashMap<u64, Vec<(usize, i32)>>, Vec<(u64, u64)>)],
    geometry: &[CacheGeometry],
    layouts: &mut [Layout],
    execution: u64,
    limit: Option<u64>,
    device_pages: Option<u64>,
    pinned_planes: &[Vec<bool>],
) -> Result<(u64, u64)> {
    if pinned_planes.len() != geometry.len() {
        return Err(invalid("pinned plane table must match rank geometry count"));
    }
    // Multi-host agreement carries page and row capacities, not per-host VMM
    // charges. Its scheduler contract requires the same snapshot conflicts.
    let Some(limit) = limit else {
        if let Some(dp) = device_pages {
            for ((layout, g), pins) in layouts.iter_mut().zip(geometry).zip(pinned_planes) {
                if dp < g.page_capacity {
                    layout.split_host_tier_with_pins(g, dp, pins)?;
                }
            }
        }
        return Ok((0, 0));
    };
    let mut before = 0u64;
    let mut counts = Vec::with_capacity(ranks.len());
    let mut split_reserve = 0u64;
    let mut fixed_total = 0u64;
    for (((peer_readers, fixed_allocs), g), (layout, pins)) in
        ranks.iter().zip(geometry).zip(layouts.iter().zip(pinned_planes))
    {
        if pins.len() != g.planes.len() {
            return Err(invalid("pinned plane mask length must match KV plane count"));
        }
        let readers = |address| peer_readers.get(&address).map_or(1, |r| r.len() as u64);
        let row = readers(g.row.address);
        let planes: Vec<_> = g.planes.iter().map(|p| readers(p.address)).collect();
        let fixed: u64 = fixed_allocs
            .iter()
            .map(|&(address, mappings)| mappings * (1 + readers(address)))
            .sum();
        let cache = layout.handle_charge(row, &planes)?;
        fixed_total = fixed_total
            .checked_add(fixed)
            .ok_or_else(|| invalid("mapping handle count overflow"))?;
        before = before
            .checked_add(fixed)
            .and_then(|n| n.checked_add(cache))
            .ok_or_else(|| invalid("mapping handle count overflow"))?;
        if device_pages.is_some_and(|dp| dp < g.page_capacity) {
            for (&plane_readers, &pinned) in planes.iter().zip(pins.iter()) {
                if pinned {
                    continue;
                }
                split_reserve = split_reserve
                    .checked_add(1)
                    .and_then(|n| n.checked_add(plane_readers))
                    .and_then(|n| n.checked_add(row))
                    .ok_or_else(|| invalid("mapping handle count overflow"))?;
            }
        }
        counts.push((row, planes, cache));
    }
    let effective_limit = limit.checked_sub(split_reserve).ok_or_else(|| {
        invalid(format!(
            "two-tier KV split overhead ({split_reserve} handles) exceeds local handle limit ({limit})"
        ))
    })?;
    let after = plan_mapping_handles(
        geometry,
        layouts,
        execution,
        before,
        counts.clone(),
        effective_limit,
    )?;
    if let Some(dp) = device_pages {
        let mut split_any = false;
        for ((layout, g), pins) in layouts.iter_mut().zip(geometry).zip(pinned_planes) {
            if dp < g.page_capacity {
                layout.split_host_tier_with_pins(g, dp, pins)?;
                split_any = true;
            }
        }
        if split_any {
            let mut final_total = fixed_total;
            for ((layout, (row, planes, _)), _) in layouts.iter().zip(&counts).zip(geometry) {
                let charge = layout.handle_charge(*row, planes)?;
                final_total = final_total
                    .checked_add(charge)
                    .ok_or_else(|| invalid("mapping handle count overflow"))?;
            }
            if final_total >= limit {
                let shortfall = final_total - limit + 1;
                return Err(invalid(format!(
                    "estimated two-tier VMM mapping handles ({final_total}) exceed local handle limit ({limit}) by {shortfall}"
                )));
            }
            return Ok((before, final_total));
        }
    }
    Ok((before, after))
}

pub(super) fn plan_mapping_handles(
    geometry: &[CacheGeometry],
    layouts: &mut [Layout],
    execution: u64,
    mut total: u64,
    mut counts: Vec<(u64, Vec<u64>, u64)>,
    limit: u64,
) -> Result<u64> {
    // Preserve individual alias ranges when the normal plan fits, then
    // preserve all occupied low-page prefixes where longer runs suffice.
    // Only explore larger page groups if that plan still exhausts the range.
    if total < limit {
        return Ok(total);
    }
    for ((layout, g), (row, planes, charge)) in
        layouts.iter_mut().zip(geometry).zip(&mut counts)
    {
        if let Some(candidate) = layout.pack_prefixes(g, execution) {
            let cost = candidate.handle_charge(*row, planes)?;
            if cost < *charge {
                total -= *charge - cost;
                *charge = cost;
                *layout = candidate;
                if total < limit {
                    return Ok(total);
                }
            }
        }
    }

    // Prefix packing alone still exceeds the local handle limit. Search uniformly across
    // ranks for the smallest granule multiple that fits under `limit` so identical ranks
    // stay symmetric and a near-miss does not double conflict spans by jumping 2x.
    let cache_sum: u64 = counts.iter().map(|(_, _, charge)| *charge).sum();
    let fixed = total.saturating_sub(cache_sum);
    if fixed >= limit {
        let shortfall = total - limit + 1;
        return Err(invalid(format!(
            "KV and snapshot mappings require {total} handles (fixed allocations alone need {fixed}), \
             {shortfall} over the {limit}-handle driver limit; reduce the KV cache or snapshot budget"
        )));
    }
    let mut best_rank_layouts: Vec<(u64, Layout)> = counts
        .iter()
        .zip(layouts.iter())
        .map(|((_, _, charge), orig)| (*charge, orig.clone()))
        .collect();
    let mut evaluate = |granules: u64| -> Result<(u64, Vec<Layout>, bool)> {
        let mut candidate_total = fixed;
        let mut candidate_layouts = Vec::with_capacity(layouts.len());
        let mut all_whole = true;
        let mut cached: Option<(usize, u64, Layout)> = None;
        for (rank, ((orig, g), (row, planes, charge))) in
            layouts.iter().zip(geometry).zip(&counts).enumerate()
        {
            let densest = g.planes.iter().map(|p| p.unit_bytes).max().unwrap();
            let group = granules
                .saturating_mul(orig.alignment)
                .div_ceil(densest)
                .min(g.page_capacity);
            all_whole &= group == g.page_capacity;
            let candidate = if let Some((prev_rank, prev_alignment, prev_layout)) = &cached
                && geometry[*prev_rank] == *g
                && *prev_alignment == orig.alignment
            {
                prev_layout.clone()
            } else {
                let mut built = Layout::grouped(g, execution, orig.alignment, group)?;
                built.pack_rows(g)?;
                cached = Some((rank, orig.alignment, built.clone()));
                built
            };
            let cost = candidate.handle_charge(*row, planes)?;
            if cost < best_rank_layouts[rank].0 {
                best_rank_layouts[rank] = (cost, candidate.clone());
            }
            let (chosen_cost, chosen_layout) = if cost < *charge {
                (cost, candidate)
            } else {
                (*charge, orig.clone())
            };
            candidate_total = candidate_total
                .checked_add(chosen_cost)
                .ok_or_else(|| invalid("mapping handle count overflow"))?;
            candidate_layouts.push(chosen_layout);
        }
        Ok((candidate_total, candidate_layouts, all_whole))
    };

    let max_granules = layouts
        .iter()
        .zip(geometry)
        .map(|(orig, g)| {
            if g.page_capacity == 0 {
                1u64
            } else {
                let densest = g.planes.iter().map(|p| p.unit_bytes).max().unwrap() as u128;
                let needed = (g.page_capacity - 1) as u128 * densest + 1;
                needed
                    .div_ceil(orig.alignment as u128)
                    .clamp(1, u64::MAX as u128) as u64
            }
        })
        .max()
        .unwrap_or(1);

    let mut lo = 0u64;
    let mut hi = 1u64;
    let mut best_total = total;
    let mut winning: Option<(u64, Vec<Layout>)> = None;
    loop {
        let (candidate_total, candidate_layouts, all_whole) = evaluate(hi)?;
        best_total = best_total.min(candidate_total);
        if candidate_total < limit {
            winning = Some((candidate_total, candidate_layouts));
            break;
        }
        if all_whole {
            break;
        }
        lo = hi;
        hi = hi.saturating_mul(2);
    }

    let Some((mut winning_total, mut winning_layouts)) = winning else {
        // `Layout::grouped` followed by `pack_rows` is non-monotonic in `granules`, so a
        // non-power-of-two width (or per-rank best widths on asymmetric ranks) can fit under
        // `limit` even when every uniform power of two exceeds it.
        let mut fallback: Option<(u64, Vec<Layout>)> = None;
        for g in 3..=max_granules.min(hi) {
            if g.is_power_of_two() {
                continue;
            }
            let (candidate_total, candidate_layouts, _) = evaluate(g)?;
            best_total = best_total.min(candidate_total);
            if candidate_total < limit {
                fallback = Some((candidate_total, candidate_layouts));
                break;
            }
        }
        if let Some((fallback_total, fallback_layouts)) = fallback {
            layouts.clone_from_slice(&fallback_layouts);
            return Ok(fallback_total);
        }
        let mut per_rank_total = fixed;
        for (cost, _) in &best_rank_layouts {
            per_rank_total = per_rank_total
                .checked_add(*cost)
                .ok_or_else(|| invalid("mapping handle count overflow"))?;
        }
        best_total = best_total.min(per_rank_total);
        if per_rank_total < limit {
            for (slot, (_, layout)) in layouts.iter_mut().zip(best_rank_layouts) {
                *slot = layout;
            }
            return Ok(per_rank_total);
        }
        let shortfall = best_total - limit + 1;
        return Err(invalid(format!(
            "estimated VMM mapping handles ({best_total}) exceed local handle limit ({limit}) by {shortfall} after compaction"
        )));
    };

    // `Layout::grouped` followed by `pack_rows` is not strictly monotone in `granules`
    // because changing group width can change cross-band alignment and split counts.
    // Because `winning` is only replaced when `candidate_total < limit`, the binary search
    // safely finds a feasible `granules <= hi` without assuming strict monotonicity.
    let mut left = lo.saturating_add(1);
    let mut right = hi.saturating_sub(1);
    while left <= right {
        let mid = left + (right - left) / 2;
        let (candidate_total, candidate_layouts, _) = evaluate(mid)?;
        if candidate_total < limit {
            winning_total = candidate_total;
            winning_layouts = candidate_layouts;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    layouts.clone_from_slice(&winning_layouts);
    Ok(winning_total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(row_bytes: u64, units: &[u64], pages: u64, rows: u64) -> CacheGeometry {
        CacheGeometry {
            page_tokens: 64,
            page_capacity: pages,
            row_capacity: rows,
            row: flare_selene::Plane {
                name: "rows".into(),
                address: 0,
                unit_bytes: row_bytes,
            },
            planes: units
                .iter()
                .enumerate()
                .map(|(i, &unit)| flare_selene::Plane {
                    name: format!("plane-{i}"),
                    address: 0,
                    unit_bytes: unit,
                })
                .collect(),
            placement: Default::default(),
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
        }
    }

    #[test]
    fn row_packing_preserves_every_byte_and_exact_conflicts() {
        let alignment = 2 << 20;
        for (row, units, pages, rows, execution) in [
            (7 * alignment / 2, vec![alignment / 8; 8], 128, 7, 3),
            (
                35_450_112,
                [vec![73728; 24], vec![16896; 24]].concat(),
                2234,
                117,
                5,
            ),
            (
                35_450_112,
                [vec![73728; 24], vec![16896; 24]].concat(),
                3072,
                158,
                5,
            ),
            (81_464_576, vec![135168, 8448].repeat(12), 3844, 41, 9),
            (
                122_932_224,
                vec![65536, 65536, 4096].repeat(13),
                9056,
                41,
                9,
            ),
        ] {
            let geometry = geometry(row, &units, pages, rows);
            let alignments = vec![alignment; units.len()];
            let before = Layout::unmerged(&geometry, execution, &alignments, alignment).unwrap();
            let packed = Layout::new(&geometry, execution, &alignments, alignment).unwrap();
            assert_eq!(before.fixed_bytes, packed.fixed_bytes);
            assert_eq!(before.aliases, packed.aliases);
            assert!(packed.chunks.len() <= before.chunks.len());
            for row in 0..rows {
                assert_eq!(
                    before.row_conflicts(&geometry, row),
                    packed.row_conflicts(&geometry, row),
                    "row {row}"
                );
            }
            for (plane, &unit) in units.iter().enumerate() {
                let mut pieces: Vec<_> =
                    packed.chunks.iter().filter(|c| c.plane == plane).collect();
                pieces.sort_by_key(|c| c.offset);
                let mut end = 0;
                for piece in pieces {
                    assert_eq!(piece.offset, end);
                    assert_eq!(piece.bytes % alignment, 0);
                    assert_eq!(piece.row_offset % alignment, 0);
                    end += piece.bytes;
                }
                assert_eq!(end, (pages * unit).div_ceil(alignment) * alignment);
            }
            let mut aliases: Vec<_> = packed.chunks.iter().filter(|c| c.row_bytes != 0).collect();
            aliases.sort_by_key(|c| c.row_offset);
            let mut end = packed.fixed_bytes;
            for alias in aliases {
                assert_eq!(alias.row_offset, end);
                assert!(alias.row_bytes <= alias.bytes);
                end += alias.row_bytes;
            }
            assert_eq!(
                end.max(packed.fixed_bytes),
                (rows * row).div_ceil(alignment) * alignment
            );
            let readers: Vec<_> = (0..units.len()).map(|i| [1, 8, 16][i % 3]).collect();
            assert!(
                packed.handle_charge(1, &readers).unwrap()
                    <= before.handle_charge(1, &readers).unwrap()
            );
        }
    }

    #[test]
    fn packing_preserves_partial_row_boundaries_across_small_layouts() {
        let alignment = 65536;
        for row_units in [1, 2, 3, 5, 7, 9, 17] {
            for execution in [1, 3] {
                for snapshots in 1..=12 {
                    let geometry = geometry(
                        row_units * alignment / 2,
                        &[8192; 8],
                        128,
                        execution + snapshots,
                    );
                    let before =
                        Layout::unmerged(&geometry, execution, &[alignment; 8], alignment).unwrap();
                    let packed =
                        Layout::new(&geometry, execution, &[alignment; 8], alignment).unwrap();
                    assert_eq!(before.aliases, packed.aliases);
                    assert!(packed.chunks.len() <= before.chunks.len());
                    for row in 0..geometry.row_capacity {
                        assert_eq!(
                            before.row_conflicts(&geometry, row),
                            packed.row_conflicts(&geometry, row)
                        );
                    }
                    for plane in 0..8 {
                        let mut pieces: Vec<_> =
                            packed.chunks.iter().filter(|c| c.plane == plane).collect();
                        pieces.sort_by_key(|c| c.offset);
                        let mut end = 0;
                        for piece in pieces {
                            assert_eq!(piece.offset, end);
                            end += piece.bytes;
                        }
                        assert_eq!(end, 128 * 8192);
                    }
                }
            }
        }
    }

    #[test]
    fn tp16_cache_fits_mapping_resources_without_losing_kv_or_snapshots() {
        let units = [vec![73728; 24], vec![16896; 24]].concat();
        let alignment = 2 << 20;
        for (readers, pages, rows) in [(16, 2234, 117), (8, 3072, 158)] {
            let geometry = geometry(35_450_112, &units, pages, rows);
            let access = [vec![readers; 24], vec![1; 24]].concat();
            let before = Layout::unmerged(&geometry, 5, &[alignment; 48], alignment).unwrap();
            let packed = Layout::new(&geometry, 5, &[alignment; 48], alignment).unwrap();
            // Fixed allocations and their imports contribute 4,694 handles in
            // this TP16 fixture. UVM's shared RM client has 524,288 handle slots.
            let before_handles = 4694 + 16 * before.handle_charge(1, &access).unwrap();
            let packed_handles = 4694 + 16 * packed.handle_charge(1, &access).unwrap();
            assert!(
                packed_handles < 524288,
                "{readers} readers: {packed_handles}"
            );
            if readers == 16 {
                assert!(before_handles > 524288);
            }
            assert!(packed.chunks.len() < before.chunks.len());
            assert_eq!(packed.aliases.len() as u64, rows - 5);
            assert_eq!(
                packed.chunks.iter().map(|c| c.bytes).sum::<u64>(),
                before.chunks.iter().map(|c| c.bytes).sum::<u64>()
            );
        }
    }

    #[test]
    fn full_size_dcp16_cache_preserves_each_admissible_kv_prefix() {
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let a = 2 << 20;
        for (pages, snapshots, fixed, expected) in
            [(2304, 116, 20320, 494848), (3103, 157, 3528, 647816)]
        {
            let g = geometry(35_122_432, &units, pages, snapshots + 2);
            let old = Layout::new(&g, 2, &[a; 48], a).unwrap();
            assert_eq!(
                fixed + 16 * old.handle_charge(1, &readers).unwrap(),
                expected
            );
            if expected < RM_HANDLE_RANGE {
                continue;
            }
            let candidate = old.pack_prefixes(&g, 2).unwrap();
            assert_eq!(
                fixed + 16 * candidate.handle_charge(1, &readers).unwrap(),
                518504
            );
            assert_eq!(candidate.aliases.len(), snapshots as usize);
            assert_eq!(candidate.fixed_bytes, old.fixed_bytes);
            let mut old_prefix = BTreeSet::new();
            let mut new_prefix = BTreeSet::new();
            for (index, (before, after)) in old.aliases.iter().zip(&candidate.aliases).enumerate() {
                let touched = candidate.row_conflicts(&g, index as u64 + 2);
                assert_eq!(touched.first().copied(), Some(after.start as u64));
                assert_eq!(touched.last().copied(), Some((after.end - 1) as u64));
                assert!(after.start >= before.start);
                old_prefix.extend(before.clone());
                new_prefix.extend(after.clone());
                assert!(new_prefix.is_subset(&old_prefix));
            }
            for (plane, unit) in units.iter().enumerate() {
                let mut pieces: Vec<_> = candidate
                    .chunks
                    .iter()
                    .filter(|c| c.plane == plane)
                    .collect();
                pieces.sort_by_key(|c| c.offset);
                let mut offset = 0;
                for chunk in pieces {
                    assert_eq!(chunk.offset, offset);
                    assert_eq!(chunk.bytes % a, 0);
                    assert!(chunk.row_bytes == 0 || chunk.row_bytes == chunk.bytes);
                    offset += chunk.bytes;
                }
                assert_eq!(offset, (pages * unit).div_ceil(a) * a);
            }
            let mut cursor = candidate.fixed_bytes;
            for chunk in candidate.chunks.iter().filter(|c| c.row_bytes != 0) {
                assert_eq!(chunk.row_offset, cursor);
                cursor += chunk.bytes;
            }
            assert_eq!(cursor, (g.row_capacity * g.row.unit_bytes).div_ceil(a) * a);
        }
    }

    #[test]
    fn a_two_granule_plane_can_lend_one_complete_granule() {
        let a = 2 << 20;
        let g = geometry(a, &[2 * a], 1, 2);
        for layout in [
            Layout::unmerged(&g, 1, &[a], a).unwrap(),
            Layout::new(&g, 1, &[a], a).unwrap(),
        ] {
            assert_eq!(layout.chunks.len(), 2);
            let mut pieces: Vec<_> = layout
                .chunks
                .iter()
                .map(|c| (c.offset, c.bytes, c.row_bytes))
                .collect();
            pieces.sort_unstable();
            assert_eq!(pieces, [(0, a, a), (a, a, 0)]);
            assert_eq!(layout.row_conflicts(&g, 1), BTreeSet::from([0]));
        }
    }

    #[test]
    fn larger_peer_dense_cache_searches_page_groups_before_allocating() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let geometries: Vec<_> = (0..16)
            .map(|_| geometry(35_122_432, &units, 4096, 208))
            .collect();
        let mut layouts: Vec<_> = geometries
            .iter()
            .map(|g| Layout::new(g, 2, &[a; 48], a).unwrap())
            .collect();
        let prior = layouts[0].handle_charge(1, &readers).unwrap();
        let prefix = layouts[0].pack_prefixes(&geometries[0], 2).unwrap();
        let prefix_handles = 3528 + 16 * prefix.handle_charge(1, &readers).unwrap();
        assert!(prefix_handles >= RM_HANDLE_RANGE);
        let original = 3528 + 16 * prior;
        let counts = vec![(1, readers.clone(), prior); 16];
        let after = plan_mapping_handles(
            &geometries,
            &mut layouts,
            2,
            original,
            counts,
            RM_HANDLE_RANGE,
        )
        .unwrap();
        assert!(after < RM_HANDLE_RANGE);
        let recomputed: u64 = 3528
            + layouts
                .iter()
                .map(|l| l.handle_charge(1, &readers).unwrap())
                .sum::<u64>();
        assert_eq!(after, recomputed);
        for (g, layout) in geometries.iter().zip(layouts) {
            assert_eq!(layout.aliases.len(), 206);
            assert!(
                layout
                    .chunks
                    .iter()
                    .all(|c| c.row_bytes == 0 || c.row_bytes == c.bytes)
            );
            for (row, range) in layout.aliases.iter().enumerate() {
                let touched = layout.row_conflicts(g, row as u64 + 2);
                assert_eq!(touched.first().copied(), Some(range.start as u64));
                assert_eq!(touched.last().copied(), Some((range.end - 1) as u64));
            }
            let total: u64 = units.iter().map(|u| (4096 * u).div_ceil(a) * a).sum();
            assert_eq!(layout.chunks.iter().map(|c| c.bytes).sum::<u64>(), total);
        }
    }

    #[test]
    fn plan_mapping_handles_selects_prefix_packing_and_stops_when_under_limit() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let geometries: Vec<_> = (0..16)
            .map(|_| geometry(35_122_432, &units, 3103, 159))
            .collect();
        let mut layouts: Vec<_> = geometries
            .iter()
            .map(|g| Layout::new(g, 2, &[a; 48], a).unwrap())
            .collect();
        let canonical_charge = layouts[0].handle_charge(1, &readers).unwrap();
        let original = 3528 + 16 * canonical_charge;
        assert!(original >= RM_HANDLE_RANGE);
        let counts = vec![(1, readers.clone(), canonical_charge); 16];
        let after = plan_mapping_handles(
            &geometries,
            &mut layouts,
            2,
            original,
            counts,
            RM_HANDLE_RANGE,
        )
        .unwrap();
        assert!(after < RM_HANDLE_RANGE);
        let recomputed: u64 = 3528
            + layouts
                .iter()
                .map(|l| l.handle_charge(1, &readers).unwrap())
                .sum::<u64>();
        assert_eq!(after, recomputed);
        // Every compacted rank uses prefix packing (strictly fewer handles than canonical).
        assert!(layouts[0].handle_charge(1, &readers).unwrap() < canonical_charge);
    }

    #[test]
    fn plan_mapping_handles_rejects_over_limit_layout_with_shortfall() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let g = geometry(35_122_432, &units, 3103, 159);
        let mut layouts = vec![Layout::new(&g, 2, &[a; 48], a).unwrap()];
        let charge = layouts[0].handle_charge(1, &readers).unwrap();
        let tight_limit = 64;
        let error = plan_mapping_handles(
            std::slice::from_ref(&g),
            &mut layouts,
            2,
            charge,
            vec![(1, readers, charge)],
            tight_limit,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("exceed local handle limit (64) by "), "{error}");
    }

    #[test]
    fn compact_cache_layouts_counts_peer_readers_and_honors_cluster_gate() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let mut geometries: Vec<_> = (0..16)
            .map(|_| geometry(35_122_432, &units, 3103, 159))
            .collect();
        let mut peer_readers = HashMap::new();
        let sixteen: Vec<(usize, i32)> = (0..16).map(|r| (r, r as i32)).collect();
        for g in &mut geometries {
            for (idx, plane) in g.planes.iter_mut().enumerate() {
                plane.address = 0x1000 + (idx as u64) * 0x100;
                if idx < 24 {
                    peer_readers.insert(plane.address, sixteen.clone());
                }
            }
        }
        let rank_specs: Vec<_> = (0..16).map(|_| (&peer_readers, vec![(0x9000u64, 110u64)])).collect();
        let make = || {
            geometries
                .iter()
                .map(|g| Layout::new(g, 2, &[a; 48], a).unwrap())
                .collect::<Vec<_>>()
        };
        let mut clustered = make();
        let unpinned: Vec<Vec<bool>> = geometries.iter().map(|g| vec![false; g.planes.len()]).collect();
        assert_eq!(
            compact_cache_layouts_with_readers(
                &rank_specs,
                &geometries,
                &mut clustered,
                2,
                local_handle_limit("linux", true),
                None,
                &unpinned,
            )
            .unwrap(),
            (0, 0)
        );
        let mut local = make();
        let (before, after) = compact_cache_layouts_with_readers(
            &rank_specs,
            &geometries,
            &mut local,
            2,
            local_handle_limit("linux", false),
            None,
            &unpinned,
        )
        .unwrap();
        assert!(before >= RM_HANDLE_RANGE);
        assert!(after < RM_HANDLE_RANGE);
        assert_ne!(local[0].aliases, clustered[0].aliases);
    }

    #[test]
    fn per_host_charges_cannot_change_cluster_or_non_linux_snapshot_ranges() {
        assert_eq!(local_handle_limit("linux", false), Some(RM_HANDLE_RANGE));
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let g = geometry(35_122_432, &units, 3103, 159);
        let make = || Layout::new(&g, 2, &[2 << 20; 48], 2 << 20).unwrap();
        let canonical = make().aliases;
        for (os, cluster) in [("linux", true), ("windows", false), ("windows", true)] {
            let limit = local_handle_limit(os, cluster);
            assert_eq!(limit, None);
            let mut layouts = [make()];
            let unpinned = vec![vec![false; g.planes.len()]];
            assert_eq!(
                compact_cache_layouts(&[], std::slice::from_ref(&g), &mut layouts, 2, limit, None, &unpinned)
                    .unwrap(),
                (0, 0)
            );
            assert_eq!(layouts[0].aliases, canonical);
        }
    }

    #[test]
    fn alignment_padding_can_back_complete_snapshots_without_kv_aliases() {
        for snapshots in [0, 1, 7, 8, 16, 32] {
            let geometry = geometry(64 << 10, &[64 << 10, 4 << 10], 1024, 9 + snapshots);
            let layout = Layout::new(&geometry, 9, &[2 << 20; 2], 2 << 20).unwrap();
            assert_eq!(layout.aliases.len(), snapshots as usize);
            for (row, range) in layout.aliases.iter().enumerate() {
                assert_eq!(range.is_empty(), row < 23);
            }
        }
    }

    #[test]
    fn plane_granule_padding_backs_snapshots_without_kv_conflicts() {
        let alignment = 2 << 20;
        let geometry = geometry(256 << 10, &[64 << 10, 4 << 10], 1000, 8 + 16);
        let layout = Layout::new(&geometry, 8, &[alignment; 2], alignment).unwrap();
        assert_eq!(layout.aliases.len(), 16);
        let mut unconflicted = 0usize;
        for (snapshot, range) in layout.aliases.iter().enumerate() {
            let pages = layout.row_conflicts(&geometry, 8 + snapshot as u64);
            if pages.is_empty() {
                assert_eq!(range, &(0..0));
                unconflicted += 1;
            } else {
                assert!(range.start <= range.end && range.end <= 1000);
                assert!((range.start as u64) <= *pages.first().unwrap());
                assert!((range.end as u64) > *pages.last().unwrap());
            }
        }
        assert!(unconflicted > 0);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_aliases_preserve_rows_while_unowned_pages_are_rewritten() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
        };
        let driver = Driver::load().unwrap();
        for equal_planes in [false, true] {
            unsafe {
                driver.check("cuInit", (driver.init)(0)).unwrap();
                let mut device = 0;
                driver
                    .check("cuDeviceGet", (driver.device)(&mut device, 0))
                    .unwrap();
                let mut architecture = [0; 2];
                for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                    driver
                        .check(
                            "cuDeviceGetAttribute",
                            (driver.device_attribute)(value, attribute, device),
                        )
                        .unwrap();
                }
                let mut core = Core {
                    resources: Default::default(),
                    events: vec![],
                    architecture,
                    modules: vec![],
                    functions: vec![],
                    graphs: vec![],
                    reservations: vec![],
                    execution: None,
                    context: Context::default(),
                    allocations: vec![],
                    strided_initializers: vec![],
                    external_extents: vec![],
                };
                let mut owner = NativeResources::initialize(&core, 0).unwrap();
                let properties = AllocationProperties {
                    kind: 1,
                    handles: 0,
                    location: Location { kind: 1, device },
                    windows: std::ptr::null_mut(),
                    flags: [0; 8],
                };
                let mut alignment = 0;
                driver
                    .check(
                        "cuMemGetAllocationGranularity",
                        (driver.granularity)(&mut alignment, &properties, 0),
                    )
                    .unwrap();
                let alignment = alignment as u64;
                let units = if equal_planes {
                    vec![alignment / 8; 8]
                } else {
                    vec![alignment / 8, alignment / 4, alignment / 64]
                };
                let rows = 8u64;
                let mut geometry = geometry(
                    if equal_planes {
                        7 * alignment / 2
                    } else {
                        3 * alignment / 2
                    },
                    &units,
                    128,
                    rows,
                );
                for plane in std::iter::once(&mut geometry.row).chain(&mut geometry.planes) {
                    let units = if plane.name == "rows" { rows } else { 128 };
                    let bytes = (units * plane.unit_bytes).div_ceil(alignment) * alignment;
                    driver
                        .check(
                            "cuMemAddressReserve",
                            (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                        )
                        .unwrap();
                    owner.reservations.push((plane.address, bytes as usize));
                    core.allocations.push(Allocation {
                        name: plane.name.clone(),
                        nbytes: bytes as usize,
                        alignment: alignment as usize,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: Some(plane.address),
                        memory: Memory::Device,
                        sizing: None,
                    });
                }
                let alignments = vec![alignment; geometry.planes.len()];
                let layout = Layout::new(&geometry, 3, &alignments, alignment).unwrap();
                if equal_planes {
                    assert!(
                        layout.chunks.len()
                            < Layout::unmerged(&geometry, 3, &alignments, alignment)
                                .unwrap()
                                .chunks
                                .len()
                    );
                }
                owner
                    .allocate_shared_cache(&core, &geometry, &layout)
                    .unwrap();
                // Row 0 is the null sentinel row (aliased onto one zero granule when spanning
                // multiple granules); verify rows 1..rows retain distinct backing and row 0 stays zero.
                let mut expected: Vec<Vec<u8>> = (0..rows)
                    .map(|row| {
                        (0..geometry.row.unit_bytes as usize)
                            .map(|i| {
                                ((i ^ (i >> 8) ^ (i >> 16) ^ (i >> 24)) as u8)
                                    .wrapping_add((row as u8).wrapping_mul(31))
                            })
                            .collect()
                    })
                    .collect();
                expected[0] = vec![0u8; geometry.row.unit_bytes as usize];
                for (row, bytes) in expected.iter().enumerate().skip(1) {
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                geometry.row.address + row as u64 * geometry.row.unit_bytes,
                                bytes.as_ptr().cast(),
                                bytes.len(),
                            ),
                        )
                        .unwrap();
                }
                // Release snapshots one at a time, overwriting every page outside the remaining exclusions.
                for released in 0..=(rows as usize - 3) {
                    for page in 0..geometry.page_capacity {
                        if layout.aliases[released..]
                            .iter()
                            .any(|r| r.contains(&(page as u32)))
                        {
                            continue;
                        }
                        for plane in &geometry.planes {
                            driver
                                .check(
                                    "cuMemsetD8_v2",
                                    (driver.zero)(
                                        plane.address + page * plane.unit_bytes,
                                        0xA5,
                                        plane.unit_bytes as usize,
                                    ),
                                )
                                .unwrap();
                        }
                    }
                    driver
                        .check("cuCtxSynchronize", (driver.context_sync)())
                        .unwrap();
                    for row in (0..3).chain(3 + released as u64..rows) {
                        let mut contents = vec![0; geometry.row.unit_bytes as usize];
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    contents.as_mut_ptr().cast(),
                                    geometry.row.address + row * geometry.row.unit_bytes,
                                    contents.len(),
                                ),
                            )
                            .unwrap();
                        assert!(
                            contents == expected[row as usize],
                            "released {released}, row {row}"
                        );
                    }
                }
                if equal_planes {
                    // Verify on hardware that row 0's leading granules share one physical page
                    // while row 0's partial tail [sentinel_bytes, row_bytes) is uniquely backed
                    // and isolated from both the aliased granule and row 1.
                    assert_eq!(layout.sentinel_granules, 3);
                    let sentinel_bytes = layout.sentinel_granules * alignment;
                    let tail_len = (geometry.row.unit_bytes - sentinel_bytes) as usize;
                    assert!(tail_len > 0);
                    let probe = vec![0x5Au8; 4096];
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                geometry.row.address,
                                probe.as_ptr().cast(),
                                probe.len(),
                            ),
                        )
                        .unwrap();
                    driver
                        .check("cuCtxSynchronize", (driver.context_sync)())
                        .unwrap();
                    for granule in 1..layout.sentinel_granules {
                        let mut seen = vec![0u8; probe.len()];
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    seen.as_mut_ptr().cast(),
                                    geometry.row.address + granule * alignment,
                                    seen.len(),
                                ),
                            )
                            .unwrap();
                        assert_eq!(seen, probe, "granule {granule} did not alias granule 0");
                    }
                    let mut tail_seen = vec![0xFFu8; tail_len];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                tail_seen.as_mut_ptr().cast(),
                                geometry.row.address + sentinel_bytes,
                                tail_len,
                            ),
                        )
                        .unwrap();
                    assert!(
                        tail_seen.iter().all(|&b| b == 0),
                        "row 0 partial tail was modified by writing aliased granule 0"
                    );
                    let tail_probe = vec![0x3Cu8; tail_len.min(4096)];
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                geometry.row.address + sentinel_bytes,
                                tail_probe.as_ptr().cast(),
                                tail_probe.len(),
                            ),
                        )
                        .unwrap();
                    driver
                        .check("cuCtxSynchronize", (driver.context_sync)())
                        .unwrap();
                    let mut g0_seen = vec![0u8; probe.len()];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                g0_seen.as_mut_ptr().cast(),
                                geometry.row.address,
                                g0_seen.len(),
                            ),
                        )
                        .unwrap();
                    assert_eq!(
                        g0_seen, probe,
                        "writing row 0 partial tail corrupted aliased granule 0"
                    );
                    let mut row1_seen = vec![0u8; geometry.row.unit_bytes as usize];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                row1_seen.as_mut_ptr().cast(),
                                geometry.row.address + geometry.row.unit_bytes,
                                row1_seen.len(),
                            ),
                        )
                        .unwrap();
                    assert_eq!(
                        row1_seen, expected[1],
                        "row 0 writes corrupted row 1 inside the shared boundary granule"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_sentinel_row_with_exact_granule_stride_maps_without_tail() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
        };
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let mut architecture = [0; 2];
            for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            let mut core = Core {
                resources: Default::default(),
                events: vec![],
                architecture,
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: None,
                context: Context::default(),
                allocations: vec![],
                strided_initializers: vec![],
                external_extents: vec![],
            };
            let mut owner = NativeResources::initialize(&core, 0).unwrap();
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location { kind: 1, device },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let mut alignment = 0;
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut alignment, &properties, 0),
                )
                .unwrap();
            let alignment = alignment as u64;
            // execution == 1 with row_bytes == 2 * alignment exercises the tail == 0 path:
            // fixed_bytes == sentinel_bytes == 2 * alignment, snapshots start right after row 0.
            let mut geometry = geometry(2 * alignment, &vec![alignment / 8; 4], 64, 3);
            for plane in std::iter::once(&mut geometry.row).chain(&mut geometry.planes) {
                let units = if plane.name == "rows" { 3 } else { 64 };
                let bytes = (units * plane.unit_bytes).div_ceil(alignment) * alignment;
                driver
                    .check(
                        "cuMemAddressReserve",
                        (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                    )
                    .unwrap();
                owner.reservations.push((plane.address, bytes as usize));
                core.allocations.push(Allocation {
                    name: plane.name.clone(),
                    nbytes: bytes as usize,
                    alignment: alignment as usize,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(plane.address),
                    memory: Memory::Device,
                    sizing: None,
                });
            }
            let alignments = vec![alignment; geometry.planes.len()];
            let layout = Layout::new(&geometry, 1, &alignments, alignment).unwrap();
            assert_eq!(layout.fixed_segments(), (2, alignment, 0));
            layout.verify_physical_invariants(&geometry, 1);
            owner
                .allocate_shared_cache(&core, &geometry, &layout)
                .unwrap();

            let mut row0 = vec![0xFFu8; geometry.row.unit_bytes as usize];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(row0.as_mut_ptr().cast(), geometry.row.address, row0.len()),
                )
                .unwrap();
            assert!(row0.iter().all(|&b| b == 0));

            let row1 = vec![0x7Bu8; geometry.row.unit_bytes as usize];
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(
                        geometry.row.address + geometry.row.unit_bytes,
                        row1.as_ptr().cast(),
                        row1.len(),
                    ),
                )
                .unwrap();
            let probe = vec![0xA3u8; 4096];
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(geometry.row.address, probe.as_ptr().cast(), probe.len()),
                )
                .unwrap();
            driver
                .check("cuCtxSynchronize", (driver.context_sync)())
                .unwrap();
            let mut g1_seen = vec![0u8; probe.len()];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(
                        g1_seen.as_mut_ptr().cast(),
                        geometry.row.address + alignment,
                        g1_seen.len(),
                    ),
                )
                .unwrap();
            assert_eq!(g1_seen, probe);
            let mut row1_seen = vec![0u8; row1.len()];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(
                        row1_seen.as_mut_ptr().cast(),
                        geometry.row.address + geometry.row.unit_bytes,
                        row1_seen.len(),
                    ),
                )
                .unwrap();
            assert_eq!(row1_seen, row1);
        }
    }

    #[test]
    fn unaligned_rows_and_multiplane_pages_have_complete_conflict_ranges() {
        for (row_bytes, units, pages, alignment) in [
            (81_464_576, vec![135_168, 8_448].repeat(12), 3844, 65536),
            (81_464_576, vec![135_168, 8_448].repeat(12), 3844, 2097152),
            (
                122_932_224,
                vec![65_536, 65_536, 4_096].repeat(13),
                9056,
                2097152,
            ),
        ] {
            let planes: Vec<_> = units
                .iter()
                .enumerate()
                .map(|(i, &unit)| flare_selene::Plane {
                    name: format!("plane-{i}"),
                    address: 0,
                    unit_bytes: unit,
                })
                .collect();
            let geometry = CacheGeometry {
                page_tokens: 64,
                page_capacity: pages,
                row_capacity: 41,
                row: flare_selene::Plane {
                    name: "rows".into(),
                    address: 0,
                    unit_bytes: row_bytes,
                },
                planes,
                placement: Default::default(),
                codec_fields: Vec::new(),
                snapshot_pages: Vec::new(),
            };
            let layout =
                Layout::new(&geometry, 9, &vec![alignment; units.len()], alignment).unwrap();
            assert_eq!(layout.aliases.len(), 32);
            let physical = layout.fixed_bytes + layout.chunks.iter().map(|c| c.bytes).sum::<u64>();
            let expected = layout.fixed_bytes
                + units
                    .iter()
                    .map(|u| (u * pages).div_ceil(alignment) * alignment)
                    .sum::<u64>();
            assert_eq!(physical, expected);
            for (plane, &unit) in units.iter().enumerate() {
                let mut pieces: Vec<_> =
                    layout.chunks.iter().filter(|c| c.plane == plane).collect();
                pieces.sort_by_key(|c| c.offset);
                let mut end = 0;
                for chunk in pieces {
                    assert_eq!(chunk.offset, end);
                    end += chunk.bytes;
                }
                assert_eq!(end, (unit * pages).div_ceil(alignment) * alignment);
            }
            for (snapshot, range) in layout.aliases.iter().enumerate() {
                let start = (snapshot as u64 + 9) * row_bytes;
                let end = start + row_bytes;
                for chunk in &layout.chunks {
                    let lo = start.max(chunk.row_offset);
                    let hi = end.min(chunk.row_offset + chunk.row_bytes);
                    if lo >= hi {
                        continue;
                    }
                    let unit = units[chunk.plane];
                    let first = (chunk.offset + lo - chunk.row_offset) / unit;
                    let last = (chunk.offset + hi - chunk.row_offset)
                        .div_ceil(unit)
                        .min(pages);
                    assert!(range.start as u64 <= first && range.end as u64 >= last);
                }
                // Interleaving prevents one row from excluding whole per-layer page pools.
                assert!(
                    (range.end - range.start) as u64
                        <= 2 * row_bytes.div_ceil(geometry.page_bytes()) + 16
                );
            }
        }
    }

    #[test]
    fn pure_attention_and_heterogeneous_rank_unions_prevent_physical_aliasing_overlap() {
        let alignment = 2 << 20;
        // Pure-attention geometry: 64 equal K/V planes of 64 KiB, small 256 KiB continuation row.
        let pure_units = vec![65_536; 64];
        let pure_geo = geometry(262_144, &pure_units, 4_096, 65 + 512);
        let pure_layout = Layout::new(&pure_geo, 65, &vec![alignment; 64], alignment).unwrap();
        pure_layout.verify_physical_invariants(&pure_geo, 65);
        assert!(
            pure_layout
                .aliases
                .iter()
                .all(|range| range.end - range.start <= 4)
        );

        // Heterogeneous TP2 rank union: rank 0 has 1x36864 + 3x18432 + 4 small planes,
        // rank 1 reverses plane ordering; union must cover every physical page conflict on both ranks.
        let r0_units = [4_352, 18_432, 4_352, 18_432, 8_704, 36_864, 4_352, 18_432];
        let r1_units = [18_432, 4_352, 36_864, 8_704, 18_432, 4_352, 18_432, 4_352];
        let pages = 20_000u64;
        let execution = 65u64;
        let snapshots = 500u64;
        let g0 = geometry(3_043_840, &r0_units, pages, execution + snapshots);
        let g1 = geometry(3_043_840, &r1_units, pages, execution + snapshots);
        let l0 = Layout::new(&g0, execution, &vec![alignment; 8], alignment).unwrap();
        let l1 = Layout::new(&g1, execution, &vec![alignment; 8], alignment).unwrap();
        l0.verify_physical_invariants(&g0, execution);
        l1.verify_physical_invariants(&g1, execution);
        let check_union = |geos: &[CacheGeometry; 2], layouts: &[Layout; 2], max_span: u32| {
            let union = union_aliases(layouts, snapshots as usize);
            for (snapshot, range) in union.iter().enumerate() {
                assert!(
                    range.end - range.start <= max_span,
                    "snapshot {snapshot}: {range:?} > {max_span}"
                );
                for (geo, layout) in geos.iter().zip(layouts) {
                    let touched = layout.row_conflicts(geo, execution + snapshot as u64);
                    for page in touched {
                        assert!(
                            range.contains(&(page as u32)),
                            "live KV page {page} outside TP union {range:?} aliases active snapshot {snapshot}"
                        );
                    }
                }
            }
        };
        let geos = [g0, g1];
        let mut layouts = [l0, l1];
        check_union(&geos, &layouts, 172);
        // Also verify physical invariants and rank-union coverage after handle compaction.
        let plane_readers = vec![2u64; 8];
        let c0 = layouts[0].handle_charge(1, &plane_readers).unwrap();
        let c1 = layouts[1].handle_charge(1, &plane_readers).unwrap();
        let before = c0 + c1;
        let tight = before / 2;
        let after = plan_mapping_handles(
            &geos,
            &mut layouts,
            execution,
            before,
            vec![(1, plane_readers.clone(), c0), (1, plane_readers, c1)],
            tight,
        )
        .unwrap();
        assert!(after < tight);
        layouts[0].verify_physical_invariants(&geos[0], execution);
        layouts[1].verify_physical_invariants(&geos[1], execution);
        check_union(&geos, &layouts, u32::MAX);
    }

    #[test]
    fn plan_mapping_handles_finds_non_power_of_two_granule_width_when_all_powers_of_two_exceed_limit() {
        let alignment = 2 << 20;
        let pages = 13u64;
        let execution = 3u64;
        let snapshots = 1u64;
        let units = [3 * alignment / 4, alignment / 2];
        let plane_readers = vec![4u64, 1];
        let row_bytes = 3 * alignment / 2;
        let row_readers = 1u64;
        let g = geometry(row_bytes, &units, pages, execution + snapshots);
        let densest = units[0];

        // Confirm the non-monotonic counterexample: every power-of-two granule width
        // (1, 2, 4, 8, 16) charges >= 15 handles/rank (>= 60 across 4 ranks), whereas
        // granules = 7 (10-page group) charges 14 handles/rank (56 < 60).
        for pow2 in [1u64, 2, 4, 8, 16] {
            let group = (pow2 * alignment).div_ceil(densest).min(pages);
            let mut built = Layout::grouped(&g, execution, alignment, group).unwrap();
            built.pack_rows(&g).unwrap();
            let charge = built.handle_charge(row_readers, &plane_readers).unwrap();
            assert!(
                charge >= 15,
                "power-of-two granules {pow2} (group {group}) unexpectedly fit: {charge} < 15"
            );
        }
        let group7 = (7 * alignment).div_ceil(densest).min(pages);
        assert_eq!(group7, 10);
        let mut expected = Layout::grouped(&g, execution, alignment, group7).unwrap();
        expected.pack_rows(&g).unwrap();
        assert_eq!(
            expected.handle_charge(row_readers, &plane_readers).unwrap(),
            14
        );

        let geos = vec![g.clone(); 4];
        let initial = Layout::new(&g, execution, &[alignment; 2], alignment).unwrap();
        let initial_charge = initial.handle_charge(row_readers, &plane_readers).unwrap();
        let mut layouts = vec![initial; 4];
        let counts = vec![(row_readers, plane_readers.clone(), initial_charge); 4];
        let before = initial_charge * 4;
        let limit = 60u64;

        let after =
            plan_mapping_handles(&geos, &mut layouts, execution, before, counts, limit).unwrap();
        assert_eq!(after, 56);
        for (geo, layout) in geos.iter().zip(&layouts) {
            assert_eq!(
                layout.handle_charge(row_readers, &plane_readers).unwrap(),
                14
            );
            assert_eq!(layout.aliases, expected.aliases);
            layout.verify_physical_invariants(geo, execution);
        }
    }

    #[test]
    fn sentinel_row_aliases_full_granules_onto_one_page() {
        let align = 2 << 20;
        let row_bytes = 82_143_488;
        assert_eq!(sentinel_saved_bytes(row_bytes, align), 38 * align);
        assert_eq!(sentinel_saved_bytes(align, align), 0);
        assert_eq!(sentinel_saved_bytes(align - 4096, align), 0);
        let g = geometry(row_bytes, &[3_276_800, 204_800], 256, 4);
        let layout = Layout::new(&g, 2, &[align, align], align).unwrap();
        assert_eq!(layout.sentinel_granules, 39);
        assert_eq!(layout.fixed_bytes, 158 << 20);
        assert_eq!(layout.fixed_segments(), (39, align, 80 << 20));
        layout.verify_physical_invariants(&g, 2);
        // Handle charge accounts for the 39 aliased sentinel mappings + 1 shared handle +
        // 1 handle and 1 mapping for the non-sentinel tail (Row 0 tail + Row 1).
        let base_chunks: u64 = layout
            .chunks
            .iter()
            .map(|c| 2 + u64::from(c.row_bytes != 0))
            .sum();
        assert_eq!(
            layout.handle_charge(1, &[1, 1]).unwrap(),
            (1 + 39) + 2 + base_chunks
        );

        // Exact-granule single execution row: fixed_bytes == sentinel_bytes, tail == 0.
        let exact_geo = geometry(2 * align, &[align / 2, align / 4], 64, 3);
        let exact_layout = Layout::new(&exact_geo, 1, &[align, align], align).unwrap();
        assert_eq!(exact_layout.fixed_segments(), (2, align, 0));
        exact_layout.verify_physical_invariants(&exact_geo, 1);
        let exact_chunks: u64 = exact_layout
            .chunks
            .iter()
            .map(|c| 2 + u64::from(c.row_bytes != 0))
            .sum();
        assert_eq!(
            exact_layout.handle_charge(1, &[1, 1]).unwrap(),
            (1 + 2) + exact_chunks
        );

        // Zero execution rows: fixed_bytes == 0 must leave sentinel_granules == 0.
        let zero_exec = Layout::new(&exact_geo, 0, &[align, align], align).unwrap();
        assert_eq!(zero_exec.fixed_segments(), (1, 0, 0));
        zero_exec.verify_physical_invariants(&exact_geo, 0);
        let zero_chunks: u64 = zero_exec
            .chunks
            .iter()
            .map(|c| 2 + u64::from(c.row_bytes != 0))
            .sum();
        assert_eq!(zero_exec.handle_charge(1, &[1, 1]).unwrap(), zero_chunks);
    }

    #[test]
    fn physical_plan_preserves_multi_va_aliases_and_physical_byte_count() {
        let align = 2 << 20;
        let row_bytes = 6 << 20;
        let geo = geometry(row_bytes, &[1 << 20, 1 << 20], 16, 4);
        let layout = Layout::new(&geo, 2, &[align, align], align).unwrap();
        let plane_nbytes: Vec<(String, usize)> = geo
            .planes
            .iter()
            .map(|p| (p.name.clone(), (p.unit_bytes * geo.page_capacity) as usize))
            .collect();
        let plan = layout.physical_plan(&geo, &plane_nbytes, None);
        // Sentinel granule maps multiple VAs onto one physical chunk without double-counting physical bytes.
        let (count, granule, tail) = layout.fixed_segments();
        assert!(count > 1 && granule > 0);
        assert_eq!(plan.chunks[0].bytes, granule);
        assert_eq!(plan.chunks[0].tier, ChunkTier::Device);
        assert_eq!(plan.chunks[0].mappings.len(), count as usize);
        for (idx, (name, addr, len)) in plan.chunks[0].mappings.iter().enumerate() {
            assert_eq!(name, &geo.row.name);
            assert_eq!(*addr, geo.row.address + idx as u64 * granule);
            assert_eq!(*len, granule);
        }
        // Aliased KV+row chunks map both the plane VA and row VA onto the same physical chunk.
        let aliased: Vec<_> = plan
            .chunks
            .iter()
            .filter(|c| {
                c.mappings.iter().any(|(n, _, _)| n == &geo.planes[0].name)
                    && c.mappings.len() == 2
            })
            .collect();
        assert!(!aliased.is_empty());
        for chunk in aliased {
            assert_eq!(chunk.mappings[0].0, geo.planes[0].name);
            assert_eq!(chunk.mappings[1].0, geo.row.name);
            assert!(chunk.mappings[1].2 <= chunk.bytes);
        }
        // Physical total matches granule + tail + sum(chunk.bytes), strictly less than mapped VA total.
        let physical_total: u64 = plan.chunks.iter().map(|c| c.bytes).sum();
        let mapped_va_total: u64 = plan
            .chunks
            .iter()
            .flat_map(|c| c.mappings.iter())
            .map(|(_, _, len)| *len)
            .sum();
        assert_eq!(
            physical_total,
            granule + tail + layout.chunks.iter().map(|c| c.bytes).sum::<u64>()
        );
        assert!(mapped_va_total > physical_total);
        assert_eq!(
            plan.allocation_names,
            vec![
                geo.row.name.clone(),
                geo.planes[0].name.clone(),
                geo.planes[1].name.clone(),
            ]
        );
        assert!(plan.chunks.iter().all(|c| c.tier == ChunkTier::Device));
        assert_eq!(plan.host_location, None);
    }

    #[test]
    fn physical_plan_preserves_device_and_host_chunk_tiers_and_location() {
        let align = 2 << 20;
        let geo = geometry(6 << 20, &[1 << 20, 1 << 20], 16, 4);
        let mut layout = Layout::new(&geo, 2, &[align, align], align).unwrap();
        layout.split_host_tier(&geo, 6).unwrap();
        let plane_nbytes: Vec<(String, usize)> = geo
            .planes
            .iter()
            .map(|p| (p.name.clone(), (p.unit_bytes * geo.page_capacity) as usize))
            .collect();
        let host_loc = Location { kind: 3, device: 1 };
        let plan = layout.physical_plan(&geo, &plane_nbytes, Some(host_loc));
        assert_eq!(plan.host_location, Some(host_loc));
        let (expected_device, expected_host) = layout.tier_bytes();
        let plan_device: u64 = plan
            .chunks
            .iter()
            .filter(|c| c.tier == ChunkTier::Device)
            .map(|c| c.bytes)
            .sum();
        let plan_host: u64 = plan
            .chunks
            .iter()
            .filter(|c| c.tier == ChunkTier::Host)
            .map(|c| c.bytes)
            .sum();
        assert_eq!(plan_device, expected_device);
        assert_eq!(plan_host, expected_host);
        assert!(plan_host > 0);
    }

    #[test]
    fn split_host_tier_preserves_invariants_and_assigns_pages_by_tier() {
        let align = 2u64 << 20;
        for (equal_planes, device_pages) in [
            (true, 32u64),
            (true, 17u64),
            (false, 32u64),
            (false, 13u64),
            (false, 0u64),
            (false, 128u64),
        ] {
            let units = if equal_planes {
                vec![align / 8; 8]
            } else {
                vec![align / 8, align / 4, align / 64]
            };
            let g = geometry(3 * align / 2, &units, 128, 8);
            let mut layout = Layout::new(&g, 3, &vec![align; units.len()], align).unwrap();
            let before_aliases = layout.aliases.clone();
            let (before_device, before_host) = layout.tier_bytes();
            assert_eq!(before_host, 0);

            layout.split_host_tier(&g, device_pages).unwrap();
            layout.verify_physical_invariants(&g, 3);
            assert_eq!(layout.aliases, before_aliases);

            let (after_device, after_host) = layout.tier_bytes();
            assert_eq!(after_device + after_host, before_device);
            for chunk in &layout.chunks {
                let unit = g.planes[chunk.plane].unit_bytes;
                let device_end = (device_pages.min(g.page_capacity) * unit).div_ceil(align) * align;
                match chunk.tier {
                    ChunkTier::Device => assert!(chunk.offset + chunk.bytes <= device_end),
                    ChunkTier::Host => assert!(chunk.offset >= device_end),
                }
            }
            if device_pages > 0 && device_pages < 128 {
                assert!(after_host > 0, "expected host VMM chunks for split {device_pages}");
            } else if device_pages >= 128 {
                assert_eq!(after_host, 0);
            }
        }
    }

    #[test]
    fn split_host_tier_with_pins_keeps_pinned_plane_in_device_and_spills_unpinned() {
        let align = 2u64 << 20;
        // Plane 0: small pinned plane (128 KiB/page). Plane 1: large unpinned plane (2 MiB/page).
        let units = [128u64 << 10, 2u64 << 20];
        let g = geometry(4u64 << 20, &units, 128, 8);
        let mut layout = Layout::new(&g, 3, &[align, align], align).unwrap();
        let (before_dev, before_host) = layout.tier_bytes();
        assert_eq!(before_host, 0);

        let pins = [true, false];
        layout.split_host_tier_with_pins(&g, 16, &pins).unwrap();
        layout.verify_physical_invariants(&g, 3);

        let (after_dev, after_host) = layout.tier_bytes();
        assert_eq!(after_dev + after_host, before_dev);
        assert!(after_host > 0);
        for chunk in &layout.chunks {
            if chunk.plane == 0 {
                assert_eq!(
                    chunk.tier,
                    ChunkTier::Device,
                    "pinned plane 0 chunk at offset {} must remain Device",
                    chunk.offset
                );
            } else {
                let device_end = (16 * units[1]).div_ceil(align) * align;
                match chunk.tier {
                    ChunkTier::Device => assert!(chunk.offset + chunk.bytes <= device_end),
                    ChunkTier::Host => assert!(chunk.offset >= device_end),
                }
            }
        }
        let plane_nbytes: Vec<(String, usize)> = g
            .planes
            .iter()
            .map(|p| (p.name.clone(), (g.page_capacity * p.unit_bytes) as usize))
            .collect();
        let host_loc = Location { kind: 3, device: 0 };
        let plan = layout.physical_plan(&g, &plane_nbytes, Some(host_loc));
        let pinned_host_chunks = plan
            .chunks
            .iter()
            .filter(|c| c.tier == ChunkTier::Host && c.mappings.iter().any(|m| m.0 == "plane-0"))
            .count();
        assert_eq!(pinned_host_chunks, 0);
        let spilled_host_chunks = plan
            .chunks
            .iter()
            .filter(|c| c.tier == ChunkTier::Host && c.mappings.iter().any(|m| m.0 == "plane-1"))
            .count();
        assert!(spilled_host_chunks > 0);

        // Mismatched pin mask length fails cleanly.
        assert!(layout.split_host_tier_with_pins(&g, 16, &[true]).is_err());
    }

    #[test]
    fn compact_cache_layouts_accounts_for_tier_split_handle_delta() {
        let align = 2u64 << 20;
        let units = vec![align / 8; 8];
        let g = geometry(3 * align / 2, &units, 128, 8);
        let base = Layout::new(&g, 3, &vec![align; units.len()], align).unwrap();
        let peer_readers: HashMap<u64, Vec<(usize, i32)>> = HashMap::new();
        let rank = (&peer_readers, Vec::new());
        let pre_split_charge = base.handle_charge(1, &vec![1; units.len()]).unwrap();
        // 1. A limit barely above pre_split_charge cannot fit the post-split tier handles
        //    and must be rejected explicitly rather than silently exceeding RM_HANDLE_RANGE.
        let unpinned = vec![vec![false; g.planes.len()]];
        let mut too_tight = vec![base.clone()];
        let err = compact_cache_layouts_with_readers(
            &[rank.clone()],
            std::slice::from_ref(&g),
            &mut too_tight,
            3,
            Some(pre_split_charge + 1),
            Some(17),
            &unpinned,
        )
        .expect_err("post-split handle charge exceeding limit must fail explicitly");
        assert!(err.to_string().contains("exceed local handle limit"));

        // 2. When a larger layout has room to compact, setting the limit below the uncompacted
        //    post-split charge triggers compaction and succeeds under the limit.
        let g_big = geometry(3 * align / 2, &units, 512, 64);
        let base_big = Layout::new(&g_big, 3, &vec![align; units.len()], align).unwrap();
        let mut uncompacted_split = base_big.clone();
        uncompacted_split.split_host_tier(&g_big, 129).unwrap();
        let uncompacted_split_charge = uncompacted_split
            .handle_charge(1, &vec![1; units.len()])
            .unwrap();
        let pre_split_big = base_big.handle_charge(1, &vec![1; units.len()]).unwrap();
        assert!(uncompacted_split_charge > pre_split_big);
        let target_limit = uncompacted_split_charge;
        let unpinned_big = vec![vec![false; g_big.planes.len()]];
        let mut layouts = vec![base_big];
        let (_, final_charge) = compact_cache_layouts_with_readers(
            &[rank.clone()],
            std::slice::from_ref(&g_big),
            &mut layouts,
            3,
            Some(target_limit),
            Some(129),
            &unpinned_big,
        )
        .unwrap();
        assert!(final_charge < target_limit, "{final_charge} >= {target_limit}");
        assert!(layouts[0].chunks.iter().any(|c| c.tier == ChunkTier::Host));
        layouts[0].verify_physical_invariants(&g_big, 3);

        // Mismatched per-rank pinned plane table length must fail closed.
        let mut bad_layouts = vec![base];
        let mismatch = compact_cache_layouts_with_readers(
            &[rank],
            std::slice::from_ref(&g),
            &mut bad_layouts,
            3,
            Some(target_limit),
            Some(17),
            &[],
        )
        .expect_err("mismatched pinned_planes length must fail closed");
        assert!(mismatch.to_string().contains("pinned plane table must match rank geometry count"));
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_tiered_vmm_cache_maps_aliases_and_promotes_pages() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
        };
        let driver = Driver::load().unwrap();
        for equal_planes in [false, true] {
            unsafe {
                driver.check("cuInit", (driver.init)(0)).unwrap();
                let mut device = 0;
                driver
                    .check("cuDeviceGet", (driver.device)(&mut device, 0))
                    .unwrap();
                let Some((_host_props, host_granularity)) =
                    super::super::host::host_vmm_properties(&driver, device).unwrap()
                else {
                    eprintln!("skipping: device {device} does not report host VMM support");
                    return;
                };
                let mut architecture = [0; 2];
                for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                    driver
                        .check(
                            "cuDeviceGetAttribute",
                            (driver.device_attribute)(value, attribute, device),
                        )
                        .unwrap();
                }
                let mut core = Core {
                    resources: Default::default(),
                    events: vec![],
                    architecture,
                    modules: vec![],
                    functions: vec![],
                    graphs: vec![],
                    reservations: vec![],
                    execution: None,
                    context: Context::default(),
                    allocations: vec![],
                    strided_initializers: vec![],
                    external_extents: vec![],
                };
                let mut owner = NativeResources::initialize(&core, 0).unwrap();
                let properties = AllocationProperties {
                    kind: 1,
                    handles: 0,
                    location: Location { kind: 1, device },
                    windows: std::ptr::null_mut(),
                    flags: [0; 8],
                };
                let mut device_granularity = 0;
                driver
                    .check(
                        "cuMemGetAllocationGranularity",
                        (driver.granularity)(&mut device_granularity, &properties, 0),
                    )
                    .unwrap();
                let mut alignment = device_granularity as u64;
                let host_granularity = host_granularity as u64;
                if !alignment.is_multiple_of(host_granularity) {
                    let mut a = alignment;
                    let mut b = host_granularity;
                    while b != 0 {
                        let t = a % b;
                        a = b;
                        b = t;
                    }
                    alignment = (alignment / a) * host_granularity;
                }
                let units = if equal_planes {
                    vec![alignment / 8; 8]
                } else {
                    vec![alignment / 8, alignment / 4, alignment / 64]
                };
                let rows = 8u64;
                let execution = 3u64;
                let total_pages = 128u64;
                let device_pages = 32u64;
                let mut g = geometry(
                    if equal_planes {
                        7 * alignment / 2
                    } else {
                        3 * alignment / 2
                    },
                    &units,
                    total_pages,
                    rows,
                );
                for plane in std::iter::once(&mut g.row).chain(&mut g.planes) {
                    let count = if plane.name == "rows" {
                        rows
                    } else {
                        total_pages
                    };
                    let bytes = (count * plane.unit_bytes).div_ceil(alignment) * alignment;
                    driver
                        .check(
                            "cuMemAddressReserve",
                            (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                        )
                        .unwrap();
                    owner.reservations.push((plane.address, bytes as usize));
                    core.allocations.push(Allocation {
                        name: plane.name.clone(),
                        nbytes: bytes as usize,
                        alignment: alignment as usize,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: Some(plane.address),
                        memory: Memory::Device,
                        sizing: None,
                    });
                }
                let alignments = vec![alignment; g.planes.len()];
                let mut layout = Layout::new(&g, execution, &alignments, alignment).unwrap();
                layout.split_host_tier(&g, device_pages).unwrap();
                layout.verify_physical_invariants(&g, execution);
                let (device_bytes, host_bytes) = layout.tier_bytes();
                assert!(host_bytes > 0);

                // Verify at least one parked snapshot row aliases onto a Host chunk.
                assert!(
                    layout
                        .chunks
                        .iter()
                        .any(|c| c.tier == ChunkTier::Host && c.row_bytes > 0),
                    "expected parked snapshot rows to alias onto Host backing"
                );

                owner.allocate_shared_cache(&core, &g, &layout).unwrap();

                // Populate execution and parked snapshot rows.
                let mut expected_rows: Vec<Vec<u8>> = (0..rows)
                    .map(|row| {
                        (0..g.row.unit_bytes as usize)
                            .map(|i| {
                                ((i ^ (i >> 8) ^ (i >> 16)) as u8)
                                    .wrapping_add((row as u8).wrapping_mul(37))
                            })
                            .collect()
                    })
                    .collect();
                expected_rows[0] = vec![0u8; g.row.unit_bytes as usize];
                for (row, bytes) in expected_rows.iter().enumerate().skip(1) {
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                g.row.address + row as u64 * g.row.unit_bytes,
                                bytes.as_ptr().cast(),
                                bytes.len(),
                            ),
                        )
                        .unwrap();
                }

                // Choose unaliased cold Host pages for promote source and demote destination.
                let cold_unaliased: Vec<u64> = (device_pages..total_pages)
                    .filter(|&p| !layout.aliases.iter().any(|r| r.contains(&(p as u32))))
                    .collect();
                assert!(
                    cold_unaliased.len() >= 16,
                    "need >= 16 unaliased Host pages, got {}",
                    cold_unaliased.len()
                );
                let promote_src = &cold_unaliased[0..8];
                let demote_dst = &cold_unaliased[8..16];
                let demote_src: Vec<u64> = (0..8).collect();
                let promote_dst: Vec<u64> = (8..16).collect();
                let untouched_hot: Vec<u64> = (16..24).collect();

                let fill_pattern = |plane_idx: usize, page: u64, len: usize| -> Vec<u8> {
                    (0..len)
                        .map(|i| {
                            ((i ^ (i >> 7)) as u8)
                                .wrapping_add((page as u8).wrapping_mul(17))
                                .wrapping_add((plane_idx as u8).wrapping_mul(53))
                        })
                        .collect()
                };

                // Upload initial distinct patterns to hot and cold pages.
                for (pidx, plane) in g.planes.iter().enumerate() {
                    for &page in demote_src
                        .iter()
                        .chain(untouched_hot.iter())
                        .chain(promote_src.iter())
                    {
                        let data = fill_pattern(pidx, page, plane.unit_bytes as usize);
                        driver
                            .check(
                                "cuMemcpyHtoD_v2",
                                (driver.upload)(
                                    plane.address + page * plane.unit_bytes,
                                    data.as_ptr().cast(),
                                    data.len(),
                                ),
                            )
                            .unwrap();
                    }
                }
                driver
                    .check("cuCtxSynchronize", (driver.context_sync)())
                    .unwrap();

                // Simultaneously promote cold Host pages into Device and demote hot Device pages
                // into Host via cuMemcpyBatchAsync_v2 on a single CUDA stream.
                let stream = crate::cuda::Stream::open(owner.context as usize, device).unwrap();
                let mut dsts = Vec::new();
                let mut srcs = Vec::new();
                let mut sizes = Vec::new();
                for plane in &g.planes {
                    let sz = plane.unit_bytes as usize;
                    for (&dst_p, &src_p) in promote_dst.iter().zip(promote_src.iter()) {
                        dsts.push(plane.address + dst_p * plane.unit_bytes);
                        srcs.push(plane.address + src_p * plane.unit_bytes);
                        sizes.push(sz);
                    }
                    for (&dst_p, &src_p) in demote_dst.iter().zip(demote_src.iter()) {
                        dsts.push(plane.address + dst_p * plane.unit_bytes);
                        srcs.push(plane.address + src_p * plane.unit_bytes);
                        sizes.push(sz);
                    }
                }
                // Issue in <=16 MiB batches matching Helios copy_batch limits.
                let mut start = 0;
                while start < sizes.len() {
                    let mut end = start;
                    let mut chunk_bytes = 0usize;
                    while end < sizes.len() && chunk_bytes + sizes[end] <= (16 << 20) {
                        chunk_bytes += sizes[end];
                        end += 1;
                    }
                    stream
                        .copy_batch(&dsts[start..end], &srcs[start..end], &sizes[start..end])
                        .unwrap();
                    start = end;
                }
                driver
                    .check("cuCtxSynchronize", (driver.context_sync)())
                    .unwrap();

                // Verify promoted Device pages, demoted Host pages, and untouched hot pages.
                for (pidx, plane) in g.planes.iter().enumerate() {
                    let sz = plane.unit_bytes as usize;
                    let mut buf = vec![0u8; sz];
                    for (&dst_p, &src_p) in promote_dst.iter().zip(promote_src.iter()) {
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    buf.as_mut_ptr().cast(),
                                    plane.address + dst_p * plane.unit_bytes,
                                    sz,
                                ),
                            )
                            .unwrap();
                        assert_eq!(
                            buf,
                            fill_pattern(pidx, src_p, sz),
                            "promoted plane {pidx} page {src_p}->{dst_p}"
                        );
                    }
                    for (&dst_p, &src_p) in demote_dst.iter().zip(demote_src.iter()) {
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    buf.as_mut_ptr().cast(),
                                    plane.address + dst_p * plane.unit_bytes,
                                    sz,
                                ),
                            )
                            .unwrap();
                        assert_eq!(
                            buf,
                            fill_pattern(pidx, src_p, sz),
                            "demoted plane {pidx} page {src_p}->{dst_p}"
                        );
                    }
                    for &page in &untouched_hot {
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    buf.as_mut_ptr().cast(),
                                    plane.address + page * plane.unit_bytes,
                                    sz,
                                ),
                            )
                            .unwrap();
                        assert_eq!(
                            buf,
                            fill_pattern(pidx, page, sz),
                            "untouched hot plane {pidx} page {page}"
                        );
                    }
                }

                // Verify sentinel row 0, execution rows 1..execution, and Host-aliased
                // parked snapshot rows 3..rows remain byte-exact.
                for (row, expected) in expected_rows.iter().enumerate() {
                    let mut buf = vec![0u8; g.row.unit_bytes as usize];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                buf.as_mut_ptr().cast(),
                                g.row.address + row as u64 * g.row.unit_bytes,
                                buf.len(),
                            ),
                        )
                        .unwrap();
                    assert_eq!(&buf, expected, "row {row} corrupted (equal_planes={equal_planes})");
                }

                // Measure unidirectional Host -> Device promotion bandwidth via copy_batch.
                let mut p_dsts = Vec::new();
                let mut p_srcs = Vec::new();
                let mut p_sizes = Vec::new();
                for plane in &g.planes {
                    let sz = plane.unit_bytes as usize;
                    for (&dst_p, &src_p) in promote_dst.iter().zip(promote_src.iter()) {
                        p_dsts.push(plane.address + dst_p * plane.unit_bytes);
                        p_srcs.push(plane.address + src_p * plane.unit_bytes);
                        p_sizes.push(sz);
                    }
                }
                let iter_bytes: usize = p_sizes.iter().sum();
                let iters = 32usize;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let mut s = 0;
                    while s < p_sizes.len() {
                        let mut e = s;
                        let mut cb = 0usize;
                        while e < p_sizes.len() && cb + p_sizes[e] <= (16 << 20) {
                            cb += p_sizes[e];
                            e += 1;
                        }
                        stream
                            .copy_batch(&p_dsts[s..e], &p_srcs[s..e], &p_sizes[s..e])
                            .unwrap();
                        s = e;
                    }
                }
                driver
                    .check("cuCtxSynchronize", (driver.context_sync)())
                    .unwrap();
                let elapsed = t0.elapsed();
                let total_bytes = (iter_bytes * iters) as f64;
                let gbps = total_bytes / elapsed.as_secs_f64() / 1e9;
                eprintln!(
                    "SM{}{} equal_planes={equal_planes}: device={} MiB host_numa={} MiB promote_batch={:.1} GB/s ({:.2} ms for {:.1} MiB)",
                    architecture[0],
                    architecture[1],
                    device_bytes >> 20,
                    host_bytes >> 20,
                    gbps,
                    elapsed.as_secs_f64() * 1e3,
                    total_bytes / (1024.0 * 1024.0),
                );
            }
        }
    }

    /// Drives `KvMigrationWorker` over a two-tier VMM cache: one gated batch promotes host pages
    /// and demotes device pages concurrently, and a peer-rank batch skips its writes into
    /// shared host ranges while still promoting.
    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_kv_migration_worker_copies_tiered_vmm_pages_and_elides_peer_shared_host_writes() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
        };
        use crate::cache::PageId;
        use crate::execution::{
            SharedHostKvBacking,
            kv_migration::{
                KV_MIGRATION_QUANTUM_BYTES, KvMigrationStart, KvMigrationWorker,
                expand_kv_migration_quanta,
            },
        };
        use crate::offload::{CopyEngineGate, OffloadPriority};

        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let Some((_host_props, host_granularity)) =
                super::super::host::host_vmm_properties(&driver, device).unwrap()
            else {
                eprintln!("skipping: device {device} does not report host VMM support");
                return;
            };
            let mut architecture = [0; 2];
            for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            let mut core = Core {
                resources: Default::default(),
                events: vec![],
                architecture,
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: None,
                context: Context::default(),
                allocations: vec![],
                strided_initializers: vec![],
                external_extents: vec![],
            };
            let mut owner = NativeResources::initialize(&core, 0).unwrap();
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location { kind: 1, device },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let mut device_granularity = 0;
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut device_granularity, &properties, 0),
                )
                .unwrap();
            let host_granularity = host_granularity as u64;
            let mut alignment = device_granularity as u64;
            if !alignment.is_multiple_of(host_granularity) {
                let (mut a, mut b) = (alignment, host_granularity);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                alignment = (alignment / a) * host_granularity;
            }
            // Unequal plane units: a 64-page batch spans several 8 MiB quanta.
            let units = [alignment / 8, alignment / 4, alignment / 64];
            let rows = 8u64;
            let total_pages = 192u64;
            let device_pages = 64u64;
            let mut g = geometry(3 * alignment / 2, &units, total_pages, rows);
            for plane in std::iter::once(&mut g.row).chain(&mut g.planes) {
                let count = if plane.name == "rows" { rows } else { total_pages };
                let bytes = (count * plane.unit_bytes).div_ceil(alignment) * alignment;
                driver
                    .check(
                        "cuMemAddressReserve",
                        (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                    )
                    .unwrap();
                owner.reservations.push((plane.address, bytes as usize));
                core.allocations.push(Allocation {
                    name: plane.name.clone(),
                    nbytes: bytes as usize,
                    alignment: alignment as usize,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(plane.address),
                    memory: Memory::Device,
                    sizing: None,
                });
            }
            let alignments = vec![alignment; g.planes.len()];
            let mut layout = Layout::new(&g, 3, &alignments, alignment).unwrap();
            layout.split_host_tier(&g, device_pages).unwrap();
            owner.allocate_shared_cache(&core, &g, &layout).unwrap();
            let cold: Vec<u64> = (device_pages..total_pages)
                .filter(|&p| !layout.aliases.iter().any(|r| r.contains(&(p as u32))))
                .collect();
            assert!(cold.len() >= 96, "need 96 unaliased host pages, got {}", cold.len());

            let pattern = |plane: usize, page: u64, salt: u8, len: usize| -> Vec<u8> {
                (0..len)
                    .map(|i| {
                        ((i ^ (i >> 9)) as u8)
                            .wrapping_add((page as u8).wrapping_mul(29))
                            .wrapping_add((plane as u8).wrapping_mul(71))
                            .wrapping_add(salt)
                    })
                    .collect()
            };
            let write = |plane: &flare_selene::Plane, page: u64, data: &[u8]| {
                driver
                    .check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(
                            plane.address + page * plane.unit_bytes,
                            data.as_ptr().cast(),
                            data.len(),
                        ),
                    )
                    .unwrap();
            };
            let read = |plane: &flare_selene::Plane, page: u64| -> Vec<u8> {
                let mut buf = vec![0u8; plane.unit_bytes as usize];
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(
                            buf.as_mut_ptr().cast(),
                            plane.address + page * plane.unit_bytes,
                            buf.len(),
                        ),
                    )
                    .unwrap();
                buf
            };
            let run = |worker: &mut KvMigrationWorker,
                       shared: Option<&SharedHostKvBacking>,
                       pairs: &[(PageId, PageId)],
                       priority: OffloadPriority|
             -> usize {
                let quanta =
                    expand_kv_migration_quanta(&g, shared, pairs, KV_MIGRATION_QUANTUM_BYTES)
                        .unwrap();
                let count = quanta.len();
                assert_eq!(worker.start(quanta, priority).unwrap(), KvMigrationStart::Pending);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                let outcome = loop {
                    if let Some(outcome) = worker.poll().unwrap() {
                        break outcome;
                    }
                    assert!(std::time::Instant::now() < deadline, "KV migration timed out");
                    std::thread::yield_now();
                };
                outcome.result.unwrap();
                assert!(outcome.drained);
                assert!(!worker.in_flight());
                count
            };

            let gate = std::sync::Arc::new(CopyEngineGate::new());
            let mut worker =
                KvMigrationWorker::spawn(owner.context as usize, device, Some(gate)).unwrap();

            // Writer rank: promote 32 host pages and demote 32 device pages in one batch.
            let promote_src = &cold[0..32];
            let demote_dst = &cold[32..64];
            let promote_dst: Vec<u64> = (0..32).collect();
            let demote_src: Vec<u64> = (32..64).collect();
            for (index, plane) in g.planes.iter().enumerate() {
                for &page in promote_src.iter().chain(&demote_src) {
                    write(plane, page, &pattern(index, page, 0, plane.unit_bytes as usize));
                }
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
            let pairs: Vec<(PageId, PageId)> = promote_src
                .iter()
                .zip(&promote_dst)
                .chain(demote_src.iter().zip(demote_dst))
                .map(|(&src, &dst)| (PageId(src as u32), PageId(dst as u32)))
                .collect();
            let quanta = run(&mut worker, None, &pairs, OffloadPriority::Urgent);
            assert!(quanta >= 2, "expected several 8 MiB quanta, got {quanta}");
            for (index, plane) in g.planes.iter().enumerate() {
                for &(src, dst) in &pairs {
                    let (src, dst) = (u64::from(src.0), u64::from(dst.0));
                    assert_eq!(
                        read(plane, dst),
                        pattern(index, src, 0, plane.unit_bytes as usize),
                        "plane {index} page {src} -> {dst}"
                    );
                }
            }

            // Peer rank sharing every host page read-only: demotion bytes into shared host
            // ranges are skipped while promotion still copies into device pages.
            let peer = SharedHostKvBacking {
                is_writer_rank: false,
                shared_byte_ranges: g
                    .planes
                    .iter()
                    .map(|plane| {
                        vec![device_pages * plane.unit_bytes..total_pages * plane.unit_bytes]
                    })
                    .collect(),
            };
            let promote_src = &cold[64..80];
            let promote_dst: Vec<u64> = (32..48).collect();
            let demote_src: Vec<u64> = (48..64).collect();
            let demote_dst = &cold[80..96];
            for (index, plane) in g.planes.iter().enumerate() {
                for &page in promote_src.iter().chain(&demote_src) {
                    write(plane, page, &pattern(index, page, 1, plane.unit_bytes as usize));
                }
                for &page in demote_dst {
                    write(plane, page, &pattern(index, page, 2, plane.unit_bytes as usize));
                }
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
            let promotions: Vec<(PageId, PageId)> = promote_src
                .iter()
                .zip(&promote_dst)
                .map(|(&src, &dst)| (PageId(src as u32), PageId(dst as u32)))
                .collect();
            let demotions: Vec<(PageId, PageId)> = demote_src
                .iter()
                .zip(demote_dst)
                .map(|(&src, &dst)| (PageId(src as u32), PageId(dst as u32)))
                .collect();
            let mixed: Vec<_> = promotions.iter().chain(&demotions).copied().collect();
            let peer_bytes: usize =
                expand_kv_migration_quanta(&g, Some(&peer), &mixed, KV_MIGRATION_QUANTUM_BYTES)
                    .unwrap()
                    .iter()
                    .map(|quantum| quantum.bytes)
                    .sum();
            let page_bytes: u64 = g.planes.iter().map(|plane| plane.unit_bytes).sum();
            assert_eq!(peer_bytes as u64, promotions.len() as u64 * page_bytes);
            run(&mut worker, Some(&peer), &mixed, OffloadPriority::Background);
            for (index, plane) in g.planes.iter().enumerate() {
                for &(src, dst) in &promotions {
                    let (src, dst) = (u64::from(src.0), u64::from(dst.0));
                    assert_eq!(
                        read(plane, dst),
                        pattern(index, src, 1, plane.unit_bytes as usize),
                        "peer promotion plane {index} page {src} -> {dst}"
                    );
                }
                for &(_, dst) in &demotions {
                    let dst = u64::from(dst.0);
                    assert_eq!(
                        read(plane, dst),
                        pattern(index, dst, 2, plane.unit_bytes as usize),
                        "peer demotion wrote shared host plane {index} page {dst}"
                    );
                }
            }

            // A batch whose every byte is elided completes without reaching the worker.
            assert!(
                expand_kv_migration_quanta(&g, Some(&peer), &demotions, KV_MIGRATION_QUANTUM_BYTES)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                worker.start(Vec::new(), OffloadPriority::Background).unwrap(),
                KvMigrationStart::Completed
            );
            worker.close().unwrap();
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_tiered_vmm_cache_pins_selected_plane_in_device_and_migrates_pages() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
            wire::{Capacity, Sizing},
        };
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let Some((_, host_granularity)) =
                super::super::host::host_vmm_properties(&driver, device).unwrap()
            else {
                eprintln!("skipping: device {device} does not report host VMM support");
                return;
            };
            let mut architecture = [0; 2];
            for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            let mut core = Core {
                resources: Default::default(),
                events: vec![],
                architecture,
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: None,
                context: Context::default(),
                allocations: vec![],
                strided_initializers: vec![],
                external_extents: vec![],
            };
            let mut owner = NativeResources::initialize(&core, 0).unwrap();
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location { kind: 1, device },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let mut device_granularity = 0;
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut device_granularity, &properties, 0),
                )
                .unwrap();
            let mut alignment = device_granularity as u64;
            let host_granularity = host_granularity as u64;
            if !alignment.is_multiple_of(host_granularity) {
                let mut a = alignment;
                let mut b = host_granularity;
                while b != 0 {
                    let t = a % b;
                    a = b;
                    b = t;
                }
                alignment = (alignment / a) * host_granularity;
            }
            // Plane 0 (index plane): pinned in device VRAM across all 128 pages.
            // Planes 1 & 2 (latent KV): spillable to host VMM past device_pages=32.
            let units = vec![alignment / 64, alignment / 8, alignment / 4];
            let rows = 8u64;
            let execution = 3u64;
            let total_pages = 128u64;
            let device_pages = 32u64;
            let mut g = geometry(3 * alignment / 2, &units, total_pages, rows);
            let pinned_flags = [true, false, false];
            for (idx, plane) in std::iter::once(&mut g.row)
                .chain(&mut g.planes)
                .enumerate()
            {
                let is_row = idx == 0;
                let count = if is_row { rows } else { total_pages };
                let bytes = (count * plane.unit_bytes).div_ceil(alignment) * alignment;
                driver
                    .check(
                        "cuMemAddressReserve",
                        (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                    )
                    .unwrap();
                owner.reservations.push((plane.address, bytes as usize));
                core.allocations.push(Allocation {
                    name: plane.name.clone(),
                    nbytes: bytes as usize,
                    alignment: alignment as usize,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(plane.address),
                    memory: Memory::Device,
                    sizing: Some(Sizing {
                        capacity: if is_row {
                            Capacity::StateRows as i32
                        } else {
                            Capacity::KvPages as i32
                        },
                        unit_bytes: plane.unit_bytes,
                        minimum: 0,
                        maximum: count,
                        pin_in_device: !is_row && pinned_flags[idx - 1],
                    }),
                });
            }

            let pins = pinned_kv_planes(&core, &g).unwrap();
            assert_eq!(pins, vec![true, false, false]);
            let alignments = vec![alignment; g.planes.len()];
            let mut layout = Layout::new(&g, execution, &alignments, alignment).unwrap();
            layout
                .split_host_tier_with_pins(&g, device_pages, &pins)
                .unwrap();
            layout.verify_physical_invariants(&g, execution);

            // Plane 0 must have zero Host-tier chunks; planes 1..2 must spill to Host.
            assert!(
                layout
                    .chunks
                    .iter()
                    .filter(|c| c.tier == ChunkTier::Host)
                    .all(|c| c.plane != 0),
                "pinned KV plane 0 must never be mapped to ChunkTier::Host"
            );
            assert!(
                layout
                    .chunks
                    .iter()
                    .any(|c| c.tier == ChunkTier::Host && c.row_bytes > 0),
                "expected parked snapshot rows to alias onto Host-backed spillable chunks"
            );
            let (device_bytes, host_bytes) = layout.tier_bytes();
            assert!(host_bytes > 0);

            owner.allocate_shared_cache(&core, &g, &layout).unwrap();

            // Populate execution + parked snapshot rows and hot/cold pages across all 3 planes.
            let mut expected_rows: Vec<Vec<u8>> = (0..rows)
                .map(|row| {
                    (0..g.row.unit_bytes as usize)
                        .map(|i| {
                            ((i ^ (i >> 8) ^ (i >> 16)) as u8)
                                .wrapping_add((row as u8).wrapping_mul(41))
                        })
                        .collect()
                })
                .collect();
            expected_rows[0] = vec![0u8; g.row.unit_bytes as usize];
            for (row, bytes) in expected_rows.iter().enumerate().skip(1) {
                driver
                    .check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(
                            g.row.address + row as u64 * g.row.unit_bytes,
                            bytes.as_ptr().cast(),
                            bytes.len(),
                        ),
                    )
                    .unwrap();
            }

            let cold_unaliased: Vec<u64> = (device_pages..total_pages)
                .filter(|&p| !layout.aliases.iter().any(|r| r.contains(&(p as u32))))
                .collect();
            assert!(cold_unaliased.len() >= 16);
            let promote_src = &cold_unaliased[0..8];
            let demote_dst = &cold_unaliased[8..16];
            let demote_src: Vec<u64> = (0..8).collect();
            let promote_dst: Vec<u64> = (8..16).collect();
            let untouched_hot: Vec<u64> = (16..24).collect();

            let fill_pattern = |plane_idx: usize, page: u64, len: usize| -> Vec<u8> {
                (0..len)
                    .map(|i| {
                        ((i ^ (i >> 7)) as u8)
                            .wrapping_add((page as u8).wrapping_mul(23))
                            .wrapping_add((plane_idx as u8).wrapping_mul(59))
                    })
                    .collect()
            };

            for (pidx, plane) in g.planes.iter().enumerate() {
                for &page in demote_src
                    .iter()
                    .chain(untouched_hot.iter())
                    .chain(promote_src.iter())
                {
                    let data = fill_pattern(pidx, page, plane.unit_bytes as usize);
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                plane.address + page * plane.unit_bytes,
                                data.as_ptr().cast(),
                                data.len(),
                            ),
                        )
                        .unwrap();
                }
            }
            driver
                .check("cuCtxSynchronize", (driver.context_sync)())
                .unwrap();

            // Migrate pages across all 3 planes simultaneously (D2D VRAM on pinned plane 0 +
            // H2D/D2H on spillable planes 1 & 2).
            let stream = crate::cuda::Stream::open(owner.context as usize, device).unwrap();
            let mut dsts = Vec::new();
            let mut srcs = Vec::new();
            let mut sizes = Vec::new();
            for plane in &g.planes {
                let sz = plane.unit_bytes as usize;
                for (&dst_p, &src_p) in promote_dst.iter().zip(promote_src.iter()) {
                    dsts.push(plane.address + dst_p * plane.unit_bytes);
                    srcs.push(plane.address + src_p * plane.unit_bytes);
                    sizes.push(sz);
                }
                for (&dst_p, &src_p) in demote_dst.iter().zip(demote_src.iter()) {
                    dsts.push(plane.address + dst_p * plane.unit_bytes);
                    srcs.push(plane.address + src_p * plane.unit_bytes);
                    sizes.push(sz);
                }
            }
            stream.copy_batch(&dsts, &srcs, &sizes).unwrap();
            driver
                .check("cuCtxSynchronize", (driver.context_sync)())
                .unwrap();

            // Verify bit-exact parity across pinned plane 0, spillable planes 1..2, and all rows.
            for (pidx, plane) in g.planes.iter().enumerate() {
                let sz = plane.unit_bytes as usize;
                let mut buf = vec![0u8; sz];
                for (&dst_p, &src_p) in promote_dst.iter().zip(promote_src.iter()) {
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                buf.as_mut_ptr().cast(),
                                plane.address + dst_p * plane.unit_bytes,
                                sz,
                            ),
                        )
                        .unwrap();
                    assert_eq!(buf, fill_pattern(pidx, src_p, sz));
                }
                for (&dst_p, &src_p) in demote_dst.iter().zip(demote_src.iter()) {
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                buf.as_mut_ptr().cast(),
                                plane.address + dst_p * plane.unit_bytes,
                                sz,
                            ),
                        )
                        .unwrap();
                    assert_eq!(buf, fill_pattern(pidx, src_p, sz));
                }
                for &page in &untouched_hot {
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                buf.as_mut_ptr().cast(),
                                plane.address + page * plane.unit_bytes,
                                sz,
                            ),
                        )
                        .unwrap();
                    assert_eq!(buf, fill_pattern(pidx, page, sz));
                }
            }
            for (row, expected) in expected_rows.iter().enumerate() {
                let mut buf = vec![0u8; g.row.unit_bytes as usize];
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(
                            buf.as_mut_ptr().cast(),
                            g.row.address + row as u64 * g.row.unit_bytes,
                            buf.len(),
                        ),
                    )
                    .unwrap();
                assert_eq!(&buf, expected, "row {row} corrupted on pinned mixed-tier cache");
            }
            eprintln!(
                "SM{}{} mixed_pinned_vmm: device={} MiB host_numa={} MiB (plane0 pinned 100% Device, planes1..2 tiered)",
                architecture[0],
                architecture[1],
                device_bytes >> 20,
                host_bytes >> 20,
            );
        }
    }

    #[test]
    fn state_rows_only_plan_preserves_sentinel_aliasing_and_physical_bytes() {
        let align = 2u64 << 20;
        let row_bytes = 4u64 << 20;
        let rows = 5u64;
        let base = 0x1_0000_0000u64;
        let plan = state_rows_only_plan("state_rows", base, align, row_bytes, rows);
        assert_eq!(plan.allocation_names, vec!["state_rows".to_string()]);
        assert_eq!(plan.host_location, None);
        assert_eq!(plan.chunks.len(), 2);
        // Row 0 (4 MiB) aliases 2 x 2 MiB VA ranges onto one 2 MiB physical chunk.
        assert_eq!(plan.chunks[0].bytes, align);
        assert_eq!(plan.chunks[0].tier, ChunkTier::Device);
        assert_eq!(
            plan.chunks[0].mappings,
            vec![
                ("state_rows".into(), base, align),
                ("state_rows".into(), base + align, align),
            ]
        );
        // Live rows 1..5 occupy 16 MiB contiguous tail (total physical = 18 MiB vs 20 MiB virtual).
        assert_eq!(plan.chunks[1].bytes, 16u64 << 20);
        assert_eq!(
            plan.chunks[1].mappings,
            vec![("state_rows".into(), base + 2 * align, 16u64 << 20)]
        );
        assert_eq!(
            plan.zero_ranges,
            vec![(base, align as usize), (base + 2 * align, (16u64 << 20) as usize)]
        );

        // When row_bytes <= alignment, no sentinel aliasing occurs (single contiguous chunk).
        let unaliased = state_rows_only_plan("state_rows", base, align, align / 2, 5);
        assert_eq!(unaliased.chunks.len(), 1);
        assert_eq!(unaliased.chunks[0].bytes, 3 * align);
        assert_eq!(
            unaliased.chunks[0].mappings,
            vec![("state_rows".into(), base, 3 * align)]
        );
        assert_eq!(unaliased.zero_ranges, vec![(base, (3 * align) as usize)]);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_state_rows_only_preserves_sentinel_aliasing_across_sleep_and_wake() {
        use std::collections::HashSet;
        use std::sync::{Arc, Mutex};
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
            protobuf::wire::Sizing,
            sleep::{ModelSleepController, RankVmmState},
        };
        use crate::execution::{SleepController as _, SleepLevel};

        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let mut architecture = [0; 2];
            for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location { kind: 1, device },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let mut device_granularity = 0;
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut device_granularity, &properties, 0),
                )
                .unwrap();
            let align = device_granularity as u64;
            let row_bytes = 2 * align;
            let rows = 5u64;
            let virtual_bytes = rows * row_bytes;
            let expected_physical_bytes = virtual_bytes - align;

            let mut core = Core {
                resources: Default::default(),
                events: vec![],
                architecture,
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: None,
                context: Context::default(),
                allocations: vec![],
                strided_initializers: vec![],
                external_extents: vec![],
            };
            let mut owner = NativeResources::initialize(&core, 0).unwrap();
            let mut va = 0u64;
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut va, virtual_bytes as usize, align as usize, 0, 0),
                )
                .unwrap();
            owner.reservations.push((va, virtual_bytes as usize));
            core.allocations.push(Allocation {
                name: "state_rows".into(),
                nbytes: virtual_bytes as usize,
                alignment: align as usize,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(va),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity: 0,
                    unit_bytes: row_bytes,
                    ..Default::default()
                }),
            });
            owner.allocate_state_rows_only(&core, rows).unwrap();
            assert!(owner.shared_cache_plan.is_some());

            let empty = HashSet::new();
            let vmm = Arc::new(Mutex::new(RankVmmState::from_rank(
                &owner,
                false,
                &empty,
                &empty,
                &empty,
                Vec::new(),
                None,
            )));
            let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);

            // Verify sentinel aliasing (row 0 granules share one physical granule) and distinct live rows.
            let check_aliasing = |pattern_sentinel: u8, pattern_live: u8| {
                let s_src = vec![pattern_sentinel; 4096];
                let l_src = vec![pattern_live; 4096];
                driver
                    .check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(va, s_src.as_ptr().cast(), s_src.len()),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(va + row_bytes, l_src.as_ptr().cast(), l_src.len()),
                    )
                    .unwrap();
                let mut alias_read = vec![0u8; 4096];
                let mut live_read = vec![0u8; 4096];
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(alias_read.as_mut_ptr().cast(), va + align, alias_read.len()),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(
                            live_read.as_mut_ptr().cast(),
                            va + row_bytes,
                            live_read.len(),
                        ),
                    )
                    .unwrap();
                assert_eq!(alias_read, s_src, "sentinel row granules must remain aliased");
                assert_eq!(live_read, l_src, "live row 1 must not alias sentinel row 0");
            };
            check_aliasing(0x5a, 0xa5);

            // Sleep must reclaim the exact physical bytes (excluding saved sentinel alias bytes).
            let slept = controller.sleep(SleepLevel::Level1).unwrap();
            assert_eq!(slept.reclaimed_bytes, expected_physical_bytes);
            // Wake must restore the exact physical bytes (preserving sentinel aliasing) and zero rows.
            let woke = controller.wake().unwrap();
            assert_eq!(woke.restored_bytes, expected_physical_bytes);

            let mut after_wake = vec![0xffu8; 4096];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(
                        after_wake.as_mut_ptr().cast(),
                        va + row_bytes,
                        after_wake.len(),
                    ),
                )
                .unwrap();
            assert!(
                after_wake.iter().all(|&b| b == 0),
                "woken STATE_ROWS allocation must be zeroed"
            );
            check_aliasing(0x3c, 0xc3);

            drop(controller);
            drop(vmm);
            drop(owner);
        }
    }

    #[test]
    fn multi_rank_shared_cache_plan_shares_unaliased_replicated_host_chunks_and_protects_peers() {
        let align = 2u64 << 20;
        let device_pages = 16u64;
        let total_pages = 48u64;
        let execution = 2u64;
        let row_unit = 2u64 << 20;
        // 4 local TP ranks with 2 KV planes: replicated `mla` and sharded `gqa`.
        let make_geom = |rank: u64| CacheGeometry {
            page_tokens: 128,
            page_capacity: total_pages,
            row_capacity: 4, // 2 execution rows + 2 snapshot rows
            row: flare_selene::geometry::Plane {
                name: "state".into(),
                address: (0x100 + rank * 0x10) << 28,
                unit_bytes: row_unit,
            },
            planes: vec![
                flare_selene::geometry::Plane {
                    name: "gqa".into(),
                    address: (0x200 + rank * 0x10) << 28,
                    unit_bytes: 1 << 20,
                },
                flare_selene::geometry::Plane {
                    name: "mla".into(),
                    address: (0x300 + rank * 0x10) << 28,
                    unit_bytes: 1 << 20,
                },
            ],
            snapshot_pages: Vec::new(),
            codec_fields: Vec::new(),
            placement: Default::default(),
        };
        let geometries: Vec<_> = (0..4).map(make_geom).collect();
        let mut layouts: Vec<_> = geometries
            .iter()
            .map(|g| {
                let mut l = Layout::new(g, execution, &[align, align], align).unwrap();
                l.split_host_tier(g, device_pages).unwrap();
                l
            })
            .collect();
        let plane_nbytes: Vec<Vec<(String, usize)>> = geometries
            .iter()
            .map(|g| {
                g.planes
                    .iter()
                    .map(|p| (p.name.clone(), (total_pages * p.unit_bytes) as usize))
                    .collect()
            })
            .collect();
        let host_locs = vec![Some(Location { kind: 2, device: 0 }); 4];
        let mut replicated = std::collections::HashSet::new();
        replicated.insert("mla".to_owned());

        let plans = plan_multi_rank_shared_caches(
            &layouts,
            &geometries,
            &plane_nbytes,
            &host_locs,
            &replicated,
        );
        assert_eq!(plans.len(), 4);

        // Rank 0 owns shared groups as read-write; ranks 1..3 map identical group IDs read-only.
        let r0_shared: Vec<(usize, u64)> = plans[0]
            .chunks
            .iter()
            .filter_map(|c| {
                c.shared_host_group.map(|g| {
                    assert!(!c.read_only, "rank 0 must map shared host chunks read-write");
                    assert_eq!(c.tier, ChunkTier::Host);
                    assert_eq!(c.mappings.len(), 1, "shared chunks must not alias STATE_ROWS");
                    assert_eq!(c.mappings[0].0, "mla");
                    (g, c.bytes)
                })
            })
            .collect();
        assert!(!r0_shared.is_empty(), "expected unaliased replicated host chunks");

        for rank in 1..4 {
            let peer_shared: Vec<(usize, u64)> = plans[rank]
                .chunks
                .iter()
                .filter_map(|c| {
                    c.shared_host_group.map(|g| {
                        assert!(c.read_only, "peer rank must map shared host chunks PROT_READ");
                        assert_eq!(c.tier, ChunkTier::Host);
                        assert_eq!(c.mappings.len(), 1);
                        assert_eq!(c.mappings[0].0, "mla");
                        // Peer zero_ranges must never overlap read-only shared host VAs.
                        let va_start = c.mappings[0].1;
                        let va_end = va_start + c.mappings[0].2;
                        for &(z_addr, z_len) in &plans[rank].zero_ranges {
                            let z_end = z_addr + z_len as u64;
                            assert!(
                                z_end <= va_start || z_addr >= va_end,
                                "peer zero_range overlaps PROT_READ shared host VA"
                            );
                        }
                        assert_eq!(
                            plans[rank]
                                .shared_host_mappings(&c.mappings[0].0)
                                .get(&(va_start, c.mappings[0].2)),
                            Some(&true)
                        );
                        (g, c.bytes)
                    })
                })
                .collect();
            assert_eq!(peer_shared, r0_shared);

            // Sharded `gqa` chunks must never be shared or read-only.
            for c in &plans[rank].chunks {
                if c.mappings.iter().any(|(name, _, _)| name == "gqa") {
                    assert!(c.shared_host_group.is_none());
                    assert!(!c.read_only);
                }
            }
            // SharedHostKvBacking metadata marks peer as non-writer and elides `mla` host writes.
            let backing = plans[rank].shared_host_kv.as_ref().unwrap();
            assert!(!backing.is_writer_rank);
            assert!(backing.shared_byte_ranges[0].is_empty()); // gqa
            assert!(!backing.shared_byte_ranges[1].is_empty()); // mla
        }
        assert!(plans[0].shared_host_kv.as_ref().unwrap().is_writer_rank);

        // Snapshot-aliased chunks (`mappings.len() == 2`) stay per-rank writable on all ranks.
        for plan in &plans {
            for c in &plan.chunks {
                if c.mappings.len() > 1 {
                    assert!(c.shared_host_group.is_none());
                    assert!(!c.read_only);
                }
            }
        }

        // Asymmetric peer layout fails closed without sharing mismatched chunks.
        layouts[3].chunks.retain(|c| c.tier != ChunkTier::Host);
        let asymmetric = plan_multi_rank_shared_caches(
            &layouts,
            &geometries,
            &plane_nbytes,
            &host_locs,
            &replicated,
        );
        assert!(
            asymmetric
                .iter()
                .all(|p| p.chunks.iter().all(|c| c.shared_host_group.is_none() && !c.read_only))
        );
    }
}

/// One physical VMM allocation and every virtual address alias that maps it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PhysicalChunkPlan {
    pub(super) bytes: u64,
    pub(super) tier: ChunkTier,
    pub(super) mappings: Vec<(String, u64, u64)>,
    /// Shared cross-rank physical host-VMM group identifier when one `CU_MEM_LOCATION_TYPE_HOST`
    /// allocation created on local rank 0 backs matching replicated KV chunks across local ranks.
    pub(super) shared_host_group: Option<usize>,
    /// True on peer ranks (`rank > 0`) for cross-rank shared host chunks, which map `PROT_READ`
    /// so only rank 0 writes host-tier KV bytes during demotion.
    pub(super) read_only: bool,
}

/// Complete replay plan for re-backing shared KV and continuation-row cache storage on VMM wake.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SharedCachePlan {
    pub(super) chunks: Vec<PhysicalChunkPlan>,
    pub(super) allocation_names: Vec<String>,
    pub(super) zero_ranges: Vec<(u64, usize)>,
    pub(super) host_location: Option<Location>,
    /// Per-plane shared host-VMM metadata exposed to `ExecutionManifest` for peer D2H elision.
    pub(super) shared_host_kv: Option<crate::execution::SharedHostKvBacking>,
}

impl SharedCachePlan {
    /// Index the mappings of allocation `name` that cross-rank shared physical host-VMM chunks
    /// back, keyed by `(address, bytes)`. The value is true for a peer rank's read-only mapping
    /// and false for the rank-0 writer mapping; absent mappings are rank-private. One pass over
    /// the chunks lets callers classify every mapping of the allocation in constant time.
    pub(super) fn shared_host_mappings(&self, name: &str) -> HashMap<(u64, u64), bool> {
        let mut index = HashMap::new();
        for chunk in &self.chunks {
            if chunk.shared_host_group.is_none() && !chunk.read_only {
                continue;
            }
            for (mapped_name, address, bytes) in &chunk.mappings {
                if mapped_name == name {
                    *index.entry((*address, *bytes)).or_insert(false) |= chunk.read_only;
                }
            }
        }
        index
    }
}

/// Subtract sorted or unsorted excluded byte intervals `[ex_start, ex_end)` from a writable
/// zero-initialization range `[start, start + len)`.
fn subtract_zero_range(
    start: u64,
    len: usize,
    excluded: &[Range<u64>],
) -> Vec<(u64, usize)> {
    let mut intervals = vec![start..start.saturating_add(len as u64)];
    for ex in excluded {
        if ex.is_empty() {
            continue;
        }
        let mut next = Vec::with_capacity(intervals.len());
        for iv in intervals {
            if ex.end <= iv.start || ex.start >= iv.end {
                next.push(iv);
            } else {
                if ex.start > iv.start {
                    next.push(iv.start..ex.start);
                }
                if ex.end < iv.end {
                    next.push(ex.end..iv.end);
                }
            }
        }
        intervals = next;
    }
    intervals
        .into_iter()
        .filter(|iv| iv.end > iv.start)
        .map(|iv| (iv.start, (iv.end - iv.start) as usize))
        .collect()
}

/// Compute exact physical host-VMM bytes across `ranks` local ranks for the given per-rank
/// `geometries` and `layouts`, charging `1x` only for unaliased replicated host chunks whose
/// `(plane_name, offset, bytes)` match across every provided rank and charging per-rank for
/// non-replicated, snapshot-aliased, or boundary-mismatched fallback host chunks.
pub(super) fn planned_physical_host_bytes(
    geometries: &[CacheGeometry],
    layouts: &[Layout],
    replicated_allocs: &std::collections::HashSet<String>,
    ranks: u64,
) -> Result<u64> {
    let ranks = ranks.max(1);
    if geometries.is_empty() || geometries.len() != layouts.len() {
        return Ok(0);
    }
    if ranks == 1 || replicated_allocs.is_empty() {
        let mut total = 0u64;
        if geometries.len() as u64 == ranks {
            for layout in layouts {
                let (_, host) = layout.tier_bytes();
                total = total
                    .checked_add(host)
                    .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
            }
        } else {
            let peak = layouts.iter().map(|l| l.tier_bytes().1).max().unwrap_or(0);
            total = peak
                .checked_mul(ranks)
                .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
        }
        return Ok(total);
    }

    let mut peer_sets: Vec<std::collections::HashSet<(String, u64, u64)>> =
        Vec::with_capacity(geometries.len());
    for (g, layout) in geometries.iter().zip(layouts.iter()) {
        let mut set = std::collections::HashSet::new();
        for chunk in &layout.chunks {
            if chunk.tier == ChunkTier::Host && chunk.row_bytes == 0 {
                let plane_name = &g.planes[chunk.plane].name;
                if replicated_allocs.contains(plane_name) {
                    set.insert((plane_name.clone(), chunk.offset, chunk.bytes));
                }
            }
        }
        peer_sets.push(set);
    }

    let mut shared_keys = std::collections::HashSet::new();
    let mut shared_once = 0u64;
    for chunk in &layouts[0].chunks {
        if chunk.tier != ChunkTier::Host || chunk.row_bytes != 0 {
            continue;
        }
        let plane_name = &geometries[0].planes[chunk.plane].name;
        if !replicated_allocs.contains(plane_name) {
            continue;
        }
        let key = (plane_name.clone(), chunk.offset, chunk.bytes);
        if peer_sets[1..].iter().all(|s| s.contains(&key)) && shared_keys.insert(key) {
            shared_once = shared_once
                .checked_add(chunk.bytes)
                .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
        }
    }

    let mut total = shared_once;
    if geometries.len() as u64 == ranks {
        for (g, layout) in geometries.iter().zip(layouts.iter()) {
            for chunk in &layout.chunks {
                if chunk.tier != ChunkTier::Host {
                    continue;
                }
                let key = (g.planes[chunk.plane].name.clone(), chunk.offset, chunk.bytes);
                if chunk.row_bytes == 0 && shared_keys.contains(&key) {
                    continue;
                }
                total = total
                    .checked_add(chunk.bytes)
                    .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
            }
        }
    } else {
        let mut peak_private = 0u64;
        for (g, layout) in geometries.iter().zip(layouts.iter()) {
            let mut private = 0u64;
            for chunk in &layout.chunks {
                if chunk.tier != ChunkTier::Host {
                    continue;
                }
                let key = (g.planes[chunk.plane].name.clone(), chunk.offset, chunk.bytes);
                if chunk.row_bytes == 0 && shared_keys.contains(&key) {
                    continue;
                }
                private = private
                    .checked_add(chunk.bytes)
                    .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
            }
            peak_private = peak_private.max(private);
        }
        total = total
            .checked_add(
                peak_private
                    .checked_mul(ranks)
                    .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?,
            )
            .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
    }
    Ok(total)
}

/// Build per-rank `SharedCachePlan`s across local TP ranks, linking symmetric unaliased
/// `ChunkTier::Host` chunks on replicated KV planes onto one shared physical host handle
/// allocated by rank 0 (`PROT_READWRITE` on rank 0, `PROT_READ` on peers).
pub(super) fn plan_multi_rank_shared_caches(
    layouts: &[Layout],
    geometries: &[CacheGeometry],
    plane_nbytes_per_rank: &[Vec<(String, usize)>],
    host_locations: &[Option<Location>],
    replicated_allocs: &std::collections::HashSet<String>,
) -> Vec<SharedCachePlan> {
    let mut plans: Vec<SharedCachePlan> = layouts
        .iter()
        .zip(geometries.iter())
        .zip(plane_nbytes_per_rank.iter())
        .zip(host_locations.iter())
        .map(|(((layout, geometry), plane_nbytes), &host_location)| {
            layout.physical_plan(geometry, plane_nbytes, host_location)
        })
        .collect();
    if layouts.len() <= 1 || replicated_allocs.is_empty() {
        return plans;
    }

    // Build lookup for peer ranks: `(plane_name, offset, bytes)` -> chunk index in `plans[rank].chunks`.
    let rank_count = layouts.len();
    let mut peer_maps: Vec<HashMap<(String, u64, u64), usize>> = Vec::with_capacity(rank_count);
    for (rank_idx, (layout, geometry)) in layouts.iter().zip(geometries.iter()).enumerate() {
        let mut map = HashMap::new();
        // Fixed row chunks precede `layout.chunks` in `plans[rank_idx].chunks`.
        let fixed_count = plans[rank_idx].chunks.len() - layout.chunks.len();
        for (i, chunk) in layout.chunks.iter().enumerate() {
            if chunk.tier == ChunkTier::Host && chunk.row_bytes == 0 {
                let plane_name = geometry.planes[chunk.plane].name.clone();
                if replicated_allocs.contains(&plane_name) {
                    map.insert((plane_name, chunk.offset, chunk.bytes), fixed_count + i);
                }
            }
        }
        peer_maps.push(map);
    }

    let fixed_count_r0 = plans[0].chunks.len() - layouts[0].chunks.len();
    let mut next_group = 0usize;
    let mut shared_ranges_per_rank: Vec<Vec<Vec<Range<u64>>>> = geometries
        .iter()
        .map(|g| vec![Vec::new(); g.planes.len()])
        .collect();
    let mut excluded_va_per_rank: Vec<Vec<Range<u64>>> = vec![Vec::new(); rank_count];

    for (i, chunk) in layouts[0].chunks.iter().enumerate() {
        if chunk.tier != ChunkTier::Host || chunk.row_bytes != 0 {
            continue;
        }
        let plane_name = &geometries[0].planes[chunk.plane].name;
        if !replicated_allocs.contains(plane_name) {
            continue;
        }
        let key = (plane_name.clone(), chunk.offset, chunk.bytes);
        // Verify every local rank has an identical unaliased host chunk on this plane.
        let mut matched_indices = Vec::with_capacity(rank_count);
        matched_indices.push(fixed_count_r0 + i);
        let mut all_match = true;
        for peer_rank in 1..rank_count {
            let Some(&peer_chunk_idx) = peer_maps[peer_rank].get(&key) else {
                all_match = false;
                break;
            };
            // Double-check the peer chunk maps strictly one KV plane VA with matching length.
            let peer_plan_chunk = &plans[peer_rank].chunks[peer_chunk_idx];
            if peer_plan_chunk.tier != ChunkTier::Host
                || peer_plan_chunk.bytes != chunk.bytes
                || peer_plan_chunk.mappings.len() != 1
            {
                all_match = false;
                break;
            }
            matched_indices.push(peer_chunk_idx);
        }
        if !all_match {
            continue;
        }
        let group_id = next_group;
        next_group += 1;
        for (rank_idx, chunk_idx) in matched_indices.into_iter().enumerate() {
            let plan_chunk = &mut plans[rank_idx].chunks[chunk_idx];
            plan_chunk.shared_host_group = Some(group_id);
            plan_chunk.read_only = rank_idx > 0;
            let mapped_va = plan_chunk.mappings[0].1;
            let mapped_len = plan_chunk.mappings[0].2;
            if rank_idx > 0 {
                excluded_va_per_rank[rank_idx].push(mapped_va..mapped_va.saturating_add(mapped_len));
            }
            if let Some(plane_idx) = geometries[rank_idx]
                .planes
                .iter()
                .position(|p| p.name == *plane_name)
            {
                shared_ranges_per_rank[rank_idx][plane_idx]
                    .push(chunk.offset..chunk.offset.saturating_add(chunk.bytes));
            }
        }
    }

    if next_group == 0 {
        return plans;
    }

    for rank_idx in 0..rank_count {
        for ranges in &mut shared_ranges_per_rank[rank_idx] {
            ranges.sort_unstable_by_key(|r| r.start);
            // Coalesce adjacent byte ranges so lookup is compact.
            let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
            for r in ranges.drain(..) {
                if let Some(last) = merged.last_mut()
                    && last.end == r.start
                {
                    last.end = r.end;
                } else {
                    merged.push(r);
                }
            }
            *ranges = merged;
        }
        if rank_idx > 0 && !excluded_va_per_rank[rank_idx].is_empty() {
            let excluded = &excluded_va_per_rank[rank_idx];
            let updated_zeros: Vec<(u64, usize)> = plans[rank_idx]
                .zero_ranges
                .iter()
                .flat_map(|&(addr, len)| subtract_zero_range(addr, len, excluded))
                .collect();
            plans[rank_idx].zero_ranges = updated_zeros;
        }
        plans[rank_idx].shared_host_kv = Some(crate::execution::SharedHostKvBacking {
            is_writer_rank: rank_idx == 0,
            shared_byte_ranges: std::mem::take(&mut shared_ranges_per_rank[rank_idx]),
        });
    }
    plans
}

impl Layout {
    /// Materialize the exact sequence of physical chunks, multi-VA aliases, and zero ranges
    /// corresponding to `allocate_shared_cache`.
    pub(super) fn physical_plan(
        &self,
        geometry: &CacheGeometry,
        plane_nbytes: &[(String, usize)],
        host_location: Option<Location>,
    ) -> SharedCachePlan {
        let mut chunks = Vec::new();
        let mut zero_ranges = Vec::new();
        let (count, granule, tail) = self.fixed_segments();
        if granule > 0 {
            let mappings = (0..count)
                .map(|i| {
                    (
                        geometry.row.name.clone(),
                        geometry.row.address + i * granule,
                        granule,
                    )
                })
                .collect();
            chunks.push(PhysicalChunkPlan {
                bytes: granule,
                tier: ChunkTier::Device,
                mappings,
                shared_host_group: None,
                read_only: false,
            });
            zero_ranges.push((geometry.row.address, granule as usize));
        }
        if tail > 0 {
            let tail_offset = count * granule;
            chunks.push(PhysicalChunkPlan {
                bytes: tail,
                tier: ChunkTier::Device,
                mappings: vec![(
                    geometry.row.name.clone(),
                    geometry.row.address + tail_offset,
                    tail,
                )],
                shared_host_group: None,
                read_only: false,
            });
            zero_ranges.push((geometry.row.address + tail_offset, tail as usize));
        }
        for chunk in &self.chunks {
            let plane = &geometry.planes[chunk.plane];
            let mut mappings = vec![(
                plane.name.clone(),
                plane.address + chunk.offset,
                chunk.bytes,
            )];
            if chunk.row_bytes != 0 {
                mappings.push((
                    geometry.row.name.clone(),
                    geometry.row.address + chunk.row_offset,
                    chunk.row_bytes,
                ));
            }
            chunks.push(PhysicalChunkPlan {
                bytes: chunk.bytes,
                tier: chunk.tier,
                mappings,
                shared_host_group: None,
                read_only: false,
            });
        }
        for plane in &geometry.planes {
            let bytes = plane_nbytes
                .iter()
                .find(|(name, _)| *name == plane.name)
                .map(|(_, bytes)| *bytes)
                .unwrap_or(0);
            if bytes > 0 {
                zero_ranges.push((plane.address, bytes));
            }
        }
        let allocation_names = std::iter::once(geometry.row.name.clone())
            .chain(geometry.planes.iter().map(|plane| plane.name.clone()))
            .collect();
        SharedCachePlan {
            chunks,
            allocation_names,
            zero_ranges,
            host_location,
            shared_host_kv: None,
        }
    }
}

/// Build the VMM physical chunk, sentinel-alias, and zeroing plan for a zero-KV
/// `Capacity::STATE_ROWS` allocation.
pub(super) fn state_rows_only_plan(
    allocation_name: &str,
    row_address: u64,
    row_alignment: u64,
    row_bytes: u64,
    rows: u64,
) -> SharedCachePlan {
    let fixed_bytes = (rows * row_bytes).div_ceil(row_alignment) * row_alignment;
    let sentinel_granules = if rows > 0 && row_bytes / row_alignment > 1 {
        row_bytes / row_alignment
    } else {
        0
    };
    let count = sentinel_granules.max(1);
    let granule = if count > 1 {
        row_alignment
    } else {
        fixed_bytes
    };
    let tail = fixed_bytes - granule * count;
    let mut chunks = Vec::new();
    let mut zero_ranges = Vec::new();
    if granule > 0 {
        let mappings = (0..count)
            .map(|i| (allocation_name.to_owned(), row_address + i * granule, granule))
            .collect();
        chunks.push(PhysicalChunkPlan {
            bytes: granule,
            tier: ChunkTier::Device,
            mappings,
            shared_host_group: None,
            read_only: false,
        });
        zero_ranges.push((row_address, granule as usize));
    }
    if tail > 0 {
        let tail_offset = count * granule;
        chunks.push(PhysicalChunkPlan {
            bytes: tail,
            tier: ChunkTier::Device,
            mappings: vec![(allocation_name.to_owned(), row_address + tail_offset, tail)],
            shared_host_group: None,
            read_only: false,
        });
        zero_ranges.push((row_address + tail_offset, tail as usize));
    }
    SharedCachePlan {
        chunks,
        allocation_names: vec![allocation_name.to_owned()],
        zero_ranges,
        host_location: None,
        shared_host_kv: None,
    }
}

impl NativeResources {
    /// Allocate and zero only the `Capacity::STATE_ROWS` allocation for zero-KV models.
    pub(super) unsafe fn allocate_state_rows_only(
        &mut self,
        core: &Core,
        rows: u64,
    ) -> Result<()> {
        let allocation = core
            .allocations
            .iter()
            .find(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 0))
            .ok_or_else(|| invalid("rank lacks a continuation-row allocation"))?;
        let sizing = allocation.sizing.as_ref().unwrap();
        let row_address = allocation
            .address
            .ok_or_else(|| invalid("continuation-row allocation lacks an address"))?;
        let plan = state_rows_only_plan(
            &allocation.name,
            row_address,
            allocation.alignment as u64,
            sizing.unit_bytes,
            rows,
        );
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.allocations.insert(
                allocation.name.clone(),
                Storage {
                    base: 0,
                    address: row_address,
                    nbytes: allocation.nbytes,
                    memory: Memory::Device,
                    fixed: true,
                    mappings: Vec::new(),
                },
            );
            let device_properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location {
                    kind: 1,
                    device: self.device,
                },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            for chunk in &plan.chunks {
                let borrowed: Vec<(&str, u64, u64)> = chunk
                    .mappings
                    .iter()
                    .map(|(name, address, length)| (name.as_str(), *address, *length))
                    .collect();
                self.map_cache_chunk(chunk.bytes, &device_properties, &borrowed)?;
            }
            self.grant_storage_access(&allocation.name)?;
            for &(address, bytes) in &plan.zero_ranges {
                self.driver
                    .check("cuMemsetD8_v2", (self.driver.zero)(address, 0, bytes))?;
            }
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.shared_cache_plan = Some(plan);
        }
        Ok(())
    }

    pub(super) unsafe fn allocate_shared_cache(
        &mut self,
        core: &Core,
        geometry: &CacheGeometry,
        layout: &Layout,
    ) -> Result<()> {
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            let mut plane_nbytes = Vec::with_capacity(geometry.planes.len());
            for plane in std::iter::once(&geometry.row).chain(&geometry.planes) {
                let allocation = core
                    .allocations
                    .iter()
                    .find(|a| a.name == plane.name)
                    .unwrap();
                if plane.name != geometry.row.name {
                    plane_nbytes.push((plane.name.clone(), allocation.nbytes));
                }
                self.allocations.insert(
                    plane.name.clone(),
                    Storage {
                        base: 0,
                        address: plane.address,
                        nbytes: allocation.nbytes,
                        memory: Memory::Device,
                        fixed: true,
                        mappings: Vec::new(),
                    },
                );
            }
            let device_properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location {
                    kind: 1,
                    device: self.device,
                },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let host_properties = if layout.chunks.iter().any(|c| c.tier == ChunkTier::Host) {
                let (properties, host_granularity) =
                    super::host::host_vmm_properties(&self.driver, self.device)?.ok_or_else(
                        || invalid("host-tiered KV cache requires host-backed CUDA VMM"),
                    )?;
                let host_granularity = host_granularity as u64;
                if layout.alignment == 0 || layout.alignment % host_granularity != 0 {
                    return Err(invalid(format!(
                        "cache alignment {:#x} is not a multiple of host VMM granularity {host_granularity:#x}",
                        layout.alignment
                    )));
                }
                Some(properties)
            } else {
                None
            };
            let plan = layout.physical_plan(
                geometry,
                &plane_nbytes,
                host_properties.as_ref().map(|p| p.location),
            );
            for chunk in &plan.chunks {
                let borrowed: Vec<(&str, u64, u64)> = chunk
                    .mappings
                    .iter()
                    .map(|(name, address, length)| (name.as_str(), *address, *length))
                    .collect();
                let properties = match chunk.tier {
                    ChunkTier::Device => &device_properties,
                    ChunkTier::Host => host_properties.as_ref().unwrap(),
                };
                self.map_cache_chunk(chunk.bytes, properties, &borrowed)?;
            }
            for name in &plan.allocation_names {
                self.grant_storage_access(name)?;
            }
            // Zero each physical byte once, before any graph or transfer can read an alias.
            for &(address, bytes) in &plan.zero_ranges {
                self.driver
                    .check("cuMemsetD8_v2", (self.driver.zero)(address, 0, bytes))?;
            }
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.shared_cache_plan = Some(plan);
        }
        Ok(())
    }

    /// Allocate shared KV and continuation-row cache backing across all local TP ranks,
    /// backing symmetric unaliased host-VMM chunks on replicated KV planes with one physical
    /// `CU_MEM_LOCATION_TYPE_HOST` handle created on rank 0 (`PROT_READWRITE` on rank 0,
    /// `PROT_READ` on peer ranks).
    pub(super) unsafe fn allocate_shared_caches_across_ranks(
        ranks: &mut [NativeResources],
        cores: &[Core],
        geometries: &[CacheGeometry],
        layouts: &[Layout],
        replicated_allocs: &std::collections::HashSet<String>,
        phase: &crate::startup::Phase,
    ) -> Result<()> {
        if ranks.len() <= 1 || replicated_allocs.is_empty() {
            for (((rank, core), geometry), layout) in ranks
                .iter_mut()
                .zip(cores.iter())
                .zip(geometries.iter())
                .zip(layouts.iter())
            {
                phase.check_cancelled()?;
                unsafe {
                    rank.allocate_shared_cache(core, geometry, layout)?;
                }
            }
            return Ok(());
        }
        unsafe {
            let mut plane_nbytes_per_rank = Vec::with_capacity(ranks.len());
            let mut host_props_per_rank = Vec::with_capacity(ranks.len());
            for (((rank, core), geometry), layout) in ranks
                .iter_mut()
                .zip(cores.iter())
                .zip(geometries.iter())
                .zip(layouts.iter())
            {
                rank.driver
                    .check("cuCtxSetCurrent", (rank.driver.context_set)(rank.context))?;
                let mut plane_nbytes = Vec::with_capacity(geometry.planes.len());
                for plane in std::iter::once(&geometry.row).chain(&geometry.planes) {
                    let allocation = core
                        .allocations
                        .iter()
                        .find(|a| a.name == plane.name)
                        .unwrap();
                    if plane.name != geometry.row.name {
                        plane_nbytes.push((plane.name.clone(), allocation.nbytes));
                    }
                    rank.allocations.insert(
                        plane.name.clone(),
                        Storage {
                            base: 0,
                            address: plane.address,
                            nbytes: allocation.nbytes,
                            memory: Memory::Device,
                            fixed: true,
                            mappings: Vec::new(),
                        },
                    );
                }
                let host_properties = if layout.chunks.iter().any(|c| c.tier == ChunkTier::Host) {
                    let (properties, host_granularity) =
                        super::host::host_vmm_properties(&rank.driver, rank.device)?.ok_or_else(
                            || invalid("host-tiered KV cache requires host-backed CUDA VMM"),
                        )?;
                    let host_granularity = host_granularity as u64;
                    if layout.alignment == 0 || layout.alignment % host_granularity != 0 {
                        return Err(invalid(format!(
                            "cache alignment {:#x} is not a multiple of host VMM granularity {host_granularity:#x}",
                            layout.alignment
                        )));
                    }
                    Some(properties)
                } else {
                    None
                };
                plane_nbytes_per_rank.push(plane_nbytes);
                host_props_per_rank.push(host_properties);
            }
            let host_locations: Vec<Option<Location>> = host_props_per_rank
                .iter()
                .map(|props| props.as_ref().map(|p| p.location))
                .collect();
            let plans = plan_multi_rank_shared_caches(
                layouts,
                geometries,
                &plane_nbytes_per_rank,
                &host_locations,
                replicated_allocs,
            );

            // 1. Allocate each cross-rank shared physical host handle once on rank 0 and map it
            // into every local rank's VA reservation before releasing the process-wide handle.
            let mut shared_groups: BTreeMap<usize, (u64, Vec<(usize, String, u64, u64)>)> =
                BTreeMap::new();
            for (rank_idx, plan) in plans.iter().enumerate() {
                for chunk in &plan.chunks {
                    if let Some(group_id) = chunk.shared_host_group {
                        let entry = shared_groups
                            .entry(group_id)
                            .or_insert_with(|| (chunk.bytes, Vec::new()));
                        for (name, addr, len) in &chunk.mappings {
                            entry.1.push((rank_idx, name.clone(), *addr, *len));
                        }
                    }
                }
            }
            if !shared_groups.is_empty() {
                let rank0_host_props = host_props_per_rank[0]
                    .as_ref()
                    .ok_or_else(|| invalid("shared host KV backing requires host VMM on rank 0"))?;
                for (_group_id, (bytes, targets)) in shared_groups {
                    phase.check_cancelled()?;
                    ranks[0].driver.check(
                        "cuCtxSetCurrent",
                        (ranks[0].driver.context_set)(ranks[0].context),
                    )?;
                    let mut physical = 0u64;
                    ranks[0].driver.check(
                        "cuMemCreate(shared_host_kv)",
                        (ranks[0].driver.physical_create)(
                            &mut physical,
                            bytes as usize,
                            rank0_host_props,
                            0,
                        ),
                    )?;
                    let map_res = (|| -> Result<()> {
                        for (rank_idx, name, address, length) in targets {
                            let rank = &mut ranks[rank_idx];
                            rank.driver.check(
                                "cuCtxSetCurrent",
                                (rank.driver.context_set)(rank.context),
                            )?;
                            rank.driver.check(
                                "cuMemMap(shared_host_kv)",
                                (rank.driver.map)(address, length as usize, 0, physical, 0),
                            )?;
                            rank.allocations
                                .get_mut(&name)
                                .unwrap()
                                .mappings
                                .push((address, length as usize));
                        }
                        Ok(())
                    })();
                    let release_res = ranks[0].driver.check(
                        "cuMemRelease(shared_host_kv)",
                        (ranks[0].driver.physical_release)(physical),
                    );
                    map_res?;
                    release_res?;
                }
            }

            // 2. Allocate all remaining per-rank chunks (device VRAM + non-shared host chunks),
            // store `shared_cache_plan` so `grant_storage_access` applies `PROT_READ` to peer
            // shared host ranges and `PROT_READWRITE` everywhere else, then zero writable ranges.
            for ((rank, host_props), plan) in ranks
                .iter_mut()
                .zip(host_props_per_rank.iter())
                .zip(plans.into_iter())
            {
                phase.check_cancelled()?;
                rank.driver
                    .check("cuCtxSetCurrent", (rank.driver.context_set)(rank.context))?;
                let device_properties = AllocationProperties {
                    kind: 1,
                    handles: 0,
                    location: Location {
                        kind: 1,
                        device: rank.device,
                    },
                    windows: std::ptr::null_mut(),
                    flags: [0; 8],
                };
                for chunk in &plan.chunks {
                    if chunk.shared_host_group.is_some() {
                        continue;
                    }
                    let borrowed: Vec<(&str, u64, u64)> = chunk
                        .mappings
                        .iter()
                        .map(|(name, address, length)| (name.as_str(), *address, *length))
                        .collect();
                    let properties = match chunk.tier {
                        ChunkTier::Device => &device_properties,
                        ChunkTier::Host => host_props.as_ref().unwrap(),
                    };
                    rank.map_cache_chunk(chunk.bytes, properties, &borrowed)?;
                }
                let allocation_names = plan.allocation_names.clone();
                let zero_ranges = plan.zero_ranges.clone();
                rank.shared_cache_plan = Some(plan);
                for name in &allocation_names {
                    rank.grant_storage_access(name)?;
                }
                for &(address, bytes) in &zero_ranges {
                    rank.driver
                        .check("cuMemsetD8_v2", (rank.driver.zero)(address, 0, bytes))?;
                }
                rank.driver
                    .check("cuCtxSynchronize", (rank.driver.context_sync)())?;
            }
        }
        Ok(())
    }

    unsafe fn map_cache_chunk(
        &mut self,
        bytes: u64,
        properties: &AllocationProperties,
        mappings: &[(&str, u64, u64)],
    ) -> Result<()> {
        let mut physical = 0;
        unsafe {
            self.driver.check(
                "cuMemCreate",
                (self.driver.physical_create)(&mut physical, bytes as usize, properties, 0),
            )?;
            let result = (|| {
                for &(name, address, length) in mappings {
                    self.driver.check(
                        "cuMemMap",
                        (self.driver.map)(address, length as usize, 0, physical, 0),
                    )?;
                    self.allocations
                        .get_mut(name)
                        .unwrap()
                        .mappings
                        .push((address, length as usize));
                }
                Ok(())
            })();
            (self.driver.physical_release)(physical);
            result
        }
    }
}
