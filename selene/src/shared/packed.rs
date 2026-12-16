/*
 * SPDX-License-Identifier: Apache-2.0
 */

//! Physical layout of v4 records. The packet payload is opaque to Selene.

use super::{
    record::RankSizes,
    wire::packed_unit::{Kind, Representation},
    wire::{CodecCaps, PackedOffer, PackedUnit, RankPlanes},
};
use crate::{Result, geometry::invalid};
use prost::Message;

/// Header version byte for v4 packed records (raw records use `record::VERSION = 3`).
pub const REVISION: u32 = 4;
pub const MAX_DIRECTORY: usize = 2 * 1024 * 1024;
pub const MAX_UNITS: usize = 16384;
pub const MAX_RANKS: usize = 64;

/// Whether a record tail with `pages`, optional `row`, and `ranks` fits within `MAX_UNITS`.
pub(crate) fn fits_units(pages: usize, row: bool, ranks: usize) -> bool {
    pages
        .saturating_add(usize::from(row))
        .saturating_mul(ranks)
        <= MAX_UNITS
}

pub fn raw_reader() -> CodecCaps {
    CodecCaps {
        envelope_revision: REVISION,
        receive_profiles: Vec::new(),
    }
}

pub fn canonical_caps(caps: Option<&CodecCaps>) -> Result<Option<CodecCaps>> {
    let Some(caps) = caps else { return Ok(None) };
    if caps.receive_profiles.len() > 64 || caps.receive_profiles.iter().any(|p| p.len() != 32) {
        return Err(invalid("invalid codec profile set"));
    }
    let mut profiles = caps.receive_profiles.clone();
    profiles.sort_unstable();
    profiles.dedup();
    Ok(Some(CodecCaps {
        envelope_revision: caps.envelope_revision,
        receive_profiles: profiles,
    }))
}

pub fn permits<'a>(
    caps: Option<&CodecCaps>,
    profiles: impl IntoIterator<Item = &'a Vec<u8>>,
) -> bool {
    caps.is_some_and(|c| {
        c.envelope_revision == REVISION
            && !c.receive_profiles.is_empty()
            && profiles.into_iter().all(|p| c.receive_profiles.contains(p))
    })
}

pub fn permits_offer(caps: Option<&CodecCaps>, offer: &PackedOffer) -> bool {
    permits(caps, offer.units.iter().filter(|u| u.representation != Representation::Literal as i32).map(|u| &u.profile))
}

pub fn permits_holding(caps: Option<&CodecCaps>, packed: bool, profiles: &[Vec<u8>]) -> bool {
    (!packed && profiles.is_empty()) || permits(caps, profiles)
}

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

pub fn crc32_chunks(chunks: &[&[u8]]) -> u32 {
    let mut hash = crc32fast::Hasher::new();
    for chunk in chunks {
        hash.update(chunk);
    }
    hash.finalize()
}

/// Directory on disk, protected as one length-delimited blob.
#[derive(Clone, PartialEq, Message)]
pub(crate) struct Directory {
    #[prost(message, repeated, tag = "1")]
    pub ranks: Vec<RankPlanes>,
    #[prost(message, optional, tag = "2")]
    pub offer: Option<PackedOffer>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub(crate) offer: PackedOffer,
    // Offset of each unit, and one end sentinel. Relative to the payload.
    offsets: Vec<u64>,
    // Index of the first unit of each page, then the first row unit.
    pages: Vec<usize>,
}

impl Eq for Layout {}

impl std::hash::Hash for Layout {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Exhaustive destructures keep Hash aligned with PartialEq whenever
        // fields are added to Layout, PackedOffer, or PackedUnit.
        let Self {
            offer: PackedOffer { first_page, units },
            offsets,
            pages,
        } = self;
        first_page.hash(state);
        units.len().hash(state);
        for PackedUnit {
            kind,
            logical_index,
            stored_rank,
            representation,
            profile,
            original_length,
            stored_length,
            replicas,
            stored_crc,
            original_crc,
            raw_xxh3,
        } in units
        {
            kind.hash(state);
            logical_index.hash(state);
            stored_rank.hash(state);
            representation.hash(state);
            profile.hash(state);
            original_length.hash(state);
            stored_length.hash(state);
            replicas.hash(state);
            stored_crc.hash(state);
            original_crc.hash(state);
            raw_xxh3.hash(state);
        }
        offsets.hash(state);
        pages.hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub first: u32,
    pub pages: u32,
    pub row: bool,
    pub offset: u64,
    pub length: u64,
}

impl Layout {
    /// Windows contain whole pages. The row is one independent grant, even above the target size.
    pub fn windows(&self, skip: u32, row: bool, max: u64) -> Vec<Span> {
        let mut windows = Vec::new();
        let mut i = skip as usize;
        while i < self.page_count() {
            let mut end = i + 1;
            let offset = self.page_offset(i);
            while end < self.page_count()
                && end - i < 64
                && self.page_offset(end + 1) - offset <= max
            {
                end += 1
            }
            windows.push(Span {
                first: i as u32,
                pages: (end - i) as u32,
                row: false,
                offset,
                length: self.page_offset(end) - offset,
            });
            i = end;
        }
        if row && self.row_bytes() != 0 {
            windows.push(Span {
                first: self.page_count() as u32,
                pages: 0,
                row: true,
                offset: self.page_offset(self.page_count()),
                length: self.row_bytes(),
            });
        }
        windows
    }

    pub fn new(offer: PackedOffer, ranks: &[RankSizes], first: u64, tail: u32) -> Result<Self> {
        if ranks.is_empty()
            || ranks.len() > MAX_RANKS
            || offer.first_page != first
            || offer.units.is_empty()
            || offer.units.len() > MAX_UNITS
            || tail as usize > offer.units.len()
            || offer.encoded_len() > MAX_DIRECTORY
        {
            return Err(invalid(
                "packed directory exceeds bounds or has the wrong first page",
            ));
        }
        // Geometry from disk is untrusted. Check the padding before using the raw size accessors.
        use crate::geometry::padded_bytes;
        for rank in ranks {
            if rank.planes.is_empty()
                || rank.planes.contains(&0)
                || rank.row_bytes == 0
                || padded_bytes(rank.row_bytes).is_none()
                || rank
                    .planes
                    .iter()
                    .try_fold(0u64, |n, &p| n.checked_add(padded_bytes(p)?))
                    .is_none()
            {
                return Err(invalid("packed geometry exceeds address space"));
            }
        }
        let end = first
            .checked_add(tail.into())
            .ok_or_else(|| invalid("packed page overflow"))?;
        let mut offsets = vec![0u64];
        let mut pages = Vec::new();
        let mut i = 0;
        for (kind, index) in (first..end).map(|p| (Kind::Page, p)).chain(std::iter::once((Kind::Row, 0))) {
            pages.push(i);
            if kind == Kind::Row && i == offer.units.len() {
                break;
            }
            let mut seen = 0u64;
            let mut previous = None;
            while let Some(unit) = offer
                .units
                .get(i)
                .filter(|u| u.kind == kind as i32 && u.logical_index == index)
            {
                if previous.is_some_and(|p| p >= unit.stored_rank)
                    || unit.stored_length == 0
                    || unit.stored_length > unit.original_length
                    || unit.replicas.len() >= ranks.len()
                {
                    return Err(invalid("invalid packed unit order or size"));
                }
                previous = Some(unit.stored_rank);
                match Representation::try_from(unit.representation) {
                    Ok(Representation::Literal) if unit.profile.is_empty()
                        && unit.original_length == unit.stored_length
                        && unit.stored_crc == 0
                        && unit.original_crc == 0 => {}
                    Ok(Representation::Packet) if unit.profile.len() == 32 && unit.raw_xxh3 == 0 => {}
                    _ => return Err(invalid("unknown unit representation or checksum domain")),
                }
                let mut last = None;
                for rank in std::iter::once(&unit.stored_rank)
                    .chain(&unit.replicas)
                    .copied()
                {
                    let geometry = ranks
                        .get(rank as usize)
                        .ok_or_else(|| invalid("packed unit rank"))?;
                    let length = if kind == Kind::Page {
                        geometry.page_record_bytes()
                    } else {
                        geometry.row_record_bytes()
                    };
                    if last.is_some_and(|r| r >= rank)
                        || seen & (1u64 << rank) != 0
                        || length != unit.original_length
                    {
                        return Err(invalid("packed unit geometry or replica"));
                    }
                    last = Some(rank);
                    seen |= 1u64 << rank;
                }
                let next = offsets
                    .last()
                    .unwrap()
                    .checked_add(unit.stored_length)
                    .ok_or_else(|| invalid("packed length overflow"))?;
                offsets.push(next);
                i += 1;
            }
            if seen.count_ones() as usize != ranks.len() {
                return Err(invalid("incomplete packed rank coverage"));
            }
        }
        if i != offer.units.len() {
            return Err(invalid("unexpected trailing packed units"));
        }
        Ok(Self {
            offer,
            offsets,
            pages,
        })
    }

    pub fn offer(&self) -> &PackedOffer {
        &self.offer
    }

    pub fn into_offer(self) -> PackedOffer {
        self.offer
    }
    pub fn physical_bytes(&self) -> u64 {
        *self.offsets.last().unwrap()
    }
    pub fn page_offset(&self, local: usize) -> u64 {
        self.offsets[self.pages[local]]
    }
    pub fn page_count(&self) -> usize {
        self.pages.len() - 1
    }
    pub fn row_bytes(&self) -> u64 {
        self.physical_bytes() - self.page_offset(self.page_count())
    }
    pub fn units(&self, first: usize, pages: usize, row: bool) -> Option<&[PackedUnit]> {
        let tail = self.page_count();
        let first = if pages == 0 && row { tail } else { first };
        let end = first.checked_add(pages)?;
        if end > tail || (row && end != tail) {
            return None;
        }
        let stop = if row {
            self.offer.units.len()
        } else {
            self.pages[end]
        };
        self.offer.units.get(self.pages[first]..stop)
    }

    fn packet_profiles(&self, row: bool) -> impl Iterator<Item = &Vec<u8>> {
        self.units(0, self.page_count(), row)
            .unwrap()
            .iter()
            .filter(|u| u.representation == Representation::Packet as i32)
            .map(|u| &u.profile)
    }

    /// A truncated file still lists its row in the directory, but only surviving units
    /// need decoders. Even an all-literal v4 record requires a packed reader.
    pub(crate) fn permits(&self, caps: &CodecCaps, row: bool) -> bool {
        permits(Some(caps), self.packet_profiles(row))
    }

    pub fn required_profiles(&self, row: bool) -> Vec<Vec<u8>> {
        let mut profiles: Vec<_> = self.packet_profiles(row).cloned().collect();
        profiles.sort_unstable();
        profiles.dedup();
        profiles
    }
}

/// Shard-wide packed format summary merged across every rank holding a record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShardPacked {
    /// True when at least one rank stores the record as a v4 packed file.
    pub packed: bool,
    /// Sorted, deduplicated 32-byte codec profiles used by page units on any rank.
    pub page_profiles: Vec<[u8; 32]>,
    /// Sorted, deduplicated 32-byte codec profiles used by row units on any rank.
    pub row_profiles: Vec<[u8; 32]>,
}

impl ShardPacked {
    pub fn from_header(header: &super::record::Header) -> Self {
        let Some(layout) = header.packed.as_deref() else {
            return Self::default();
        };
        let collect = |units: &[PackedUnit]| {
            let mut out: Vec<[u8; 32]> = units
                .iter()
                .filter(|u| u.representation == Representation::Packet as i32)
                .filter_map(|u| u.profile.as_slice().try_into().ok())
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        };
        let page_profiles = layout
            .units(0, layout.page_count(), false)
            .map(collect)
            .unwrap_or_default();
        let row_profiles = layout
            .units(layout.page_count(), 0, true)
            .map(collect)
            .unwrap_or_default();
        Self {
            packed: true,
            page_profiles,
            row_profiles,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        if !other.packed {
            return;
        }
        self.packed = true;
        self.page_profiles.extend_from_slice(&other.page_profiles);
        self.page_profiles.sort_unstable();
        self.page_profiles.dedup();
        self.row_profiles.extend_from_slice(&other.row_profiles);
        self.row_profiles.sort_unstable();
        self.row_profiles.dedup();
    }

    pub fn required_profiles(&self, row: bool) -> Vec<Vec<u8>> {
        if !self.packed {
            return Vec::new();
        }
        let mut profiles: Vec<[u8; 32]> = self.page_profiles.clone();
        if row {
            profiles.extend_from_slice(&self.row_profiles);
            profiles.sort_unstable();
            profiles.dedup();
        }
        profiles.into_iter().map(|p| p.to_vec()).collect()
    }
}

/// Authenticate the presented grant against the pinned selection before consuming it.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_window(
    expected: &[PackedUnit],
    manifest: &super::wire::PackedWindow,
    bytes: &[u8],
) -> Result<()> {
    if expected != manifest.units {
        return Err(invalid("packed window differs from the pinned selection"));
    }
    verify_units(expected, bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checksum {
    Stored,
    Original,
}

impl std::fmt::Display for Checksum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Stored => "stored codec checksum mismatch",
            Self::Original => "original codec checksum mismatch",
        })
    }
}

impl std::error::Error for Checksum {}

// Check before handing the bytes to a decoder, including on shared-memory reads.
pub fn verify_units(units: &[PackedUnit], bytes: &[u8]) -> Result<()> {
    let mut rest = bytes;
    for unit in units {
        let n = usize::try_from(unit.stored_length).map_err(|_| invalid("packed unit length"))?;
        let (data, tail) = rest
            .split_at_checked(n)
            .ok_or_else(|| invalid("short packed window"))?;
        let valid = match Representation::try_from(unit.representation) {
            Ok(Representation::Literal) => super::record::checksum(data) == unit.raw_xxh3,
            Ok(Representation::Packet) => crc32(data) == unit.stored_crc,
            _ => false,
        };
        if !valid {
            return Err(crate::Error::carrying(Checksum::Stored));
        }
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(invalid("extra packed window bytes"));
    }
    Ok(())
}

/// Select the rank's units while retaining their offsets in the shared extent.
pub fn leg_units(
    window: &super::wire::PackedWindow,
    rank: Option<u32>,
) -> impl Iterator<Item = (u64, &PackedUnit)> {
    window
        .units
        .iter()
        .scan(0u64, |offset, u| {
            let at = *offset;
            *offset = at.checked_add(u.stored_length)?;
            Some((at, u))
        })
        .filter(move |(_, u)| rank.is_none_or(|r| r == u.stored_rank || u.replicas.contains(&r)))
}

/// Select only the units owned by `rank` (`stored_rank == rank`) with their offsets in
/// the shared window extent. Write paths use this instead of [`leg_units`] so a replica
/// rank never writes over an owner's bytes.
pub fn owner_leg_units(
    window: &super::wire::PackedWindow,
    rank: Option<u32>,
) -> impl Iterator<Item = (u64, &PackedUnit)> {
    window
        .units
        .iter()
        .scan(0u64, |offset, u| {
            let at = *offset;
            *offset = at.checked_add(u.stored_length)?;
            Some((at, u))
        })
        .filter(move |(_, u)| rank.is_none_or(|r| r == u.stored_rank))
}

/// Checked total byte length of the units read by `rank` (owned or replicated) in `window`.
pub fn leg_bytes(window: &super::wire::PackedWindow, rank: Option<u32>) -> Result<u64> {
    let mut cursor = 0u64;
    let mut selected = 0u64;
    for u in &window.units {
        cursor = cursor
            .checked_add(u.stored_length)
            .ok_or_else(|| invalid("packed window length overflow"))?;
        if rank.is_none_or(|r| r == u.stored_rank || u.replicas.contains(&r)) {
            selected = selected
                .checked_add(u.stored_length)
                .ok_or_else(|| invalid("packed rank leg length overflow"))?;
        }
    }
    Ok(selected)
}

/// Checked total byte length of the units owned by `rank` (`stored_rank == rank`) in `window`.
pub fn owner_leg_bytes(window: &super::wire::PackedWindow, rank: Option<u32>) -> Result<u64> {
    let mut cursor = 0u64;
    let mut owned = 0u64;
    for u in &window.units {
        cursor = cursor
            .checked_add(u.stored_length)
            .ok_or_else(|| invalid("packed window length overflow"))?;
        if rank.is_none_or(|r| r == u.stored_rank) {
            owned = owned
                .checked_add(u.stored_length)
                .ok_or_else(|| invalid("packed rank leg length overflow"))?;
        }
    }
    Ok(owned)
}

/// Scatter `rank`'s contiguous packed bytes from `src` into its disjoint owned unit extents
/// within the shared window `[base..base + window_len)`.
///
/// # Safety
/// - `base` must point to a single live backing allocation or mapping covering at least
///   `window_len` bytes so pointer arithmetic `base.add(at)` stays in bounds.
/// - `src` must not overlap `base..base + window_len`.
/// - Every byte in `base..base + window_len` owned by `rank` must be valid for writes, with
///   no concurrent reader/writer and no live Rust reference (`&` or `&mut`) aliasing those bytes.
pub unsafe fn scatter_leg_disjoint(
    window: &super::wire::PackedWindow,
    rank: u32,
    base: *mut u8,
    window_len: usize,
    src: &[u8],
) -> Result<()> {
    let mut total = 0u64;
    let mut owned = 0u64;
    for u in &window.units {
        let at = total;
        total = total
            .checked_add(u.stored_length)
            .ok_or_else(|| invalid("packed window length overflow"))?;
        if u.stored_rank == rank {
            let at_usize =
                usize::try_from(at).map_err(|_| invalid("packed unit offset overflow"))?;
            let len_usize = usize::try_from(u.stored_length)
                .map_err(|_| invalid("packed unit length overflow"))?;
            let end_usize = at_usize
                .checked_add(len_usize)
                .ok_or_else(|| invalid("packed unit end overflow"))?;
            if end_usize > window_len {
                return Err(invalid("packed unit exceeds shared window bounds"));
            }
            owned = owned
                .checked_add(u.stored_length)
                .ok_or_else(|| invalid("packed rank leg length overflow"))?;
        }
    }
    if usize::try_from(total).ok().is_none_or(|t| t > window_len) {
        return Err(invalid("packed window exceeds destination buffer"));
    }
    if owned != src.len() as u64 {
        return Err(invalid("packed rank payload length disagrees with window manifest"));
    }
    let mut at = 0usize;
    let mut cursor = 0usize;
    for u in &window.units {
        let len = u.stored_length as usize;
        if u.stored_rank == rank && len > 0 {
            // SAFETY: pass 1 verified `at + len <= window_len` and `owned == src.len()`,
            // and caller guarantees `src` is disjoint from `base..base + window_len` and
            // exclusive write access to `rank`'s owned byte extents.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(cursor), base.add(at), len);
            }
            cursor += len;
        }
        at += len;
    }
    Ok(())
}

/// Build a single-rank literal [`PackedOffer`] from persisted page and row XXH3 checksums.
pub fn literal_offer(
    first_page: u64,
    page_bytes: u64,
    row_bytes: u64,
    page_checksums: &[u64],
    row_checksum: Option<u64>,
) -> PackedOffer {
    let mut units = Vec::with_capacity(page_checksums.len() + usize::from(row_checksum.is_some()));
    for (i, &sum) in page_checksums.iter().enumerate() {
        units.push(PackedUnit {
            kind: Kind::Page as i32,
            logical_index: first_page + i as u64,
            stored_rank: 0,
            representation: Representation::Literal as i32,
            profile: Vec::new(),
            original_length: page_bytes,
            stored_length: page_bytes,
            replicas: Vec::new(),
            stored_crc: 0,
            original_crc: 0,
            raw_xxh3: sum,
        });
    }
    if let Some(row_sum) = row_checksum {
        units.push(PackedUnit {
            kind: Kind::Row as i32,
            logical_index: 0,
            stored_rank: 0,
            representation: Representation::Literal as i32,
            profile: Vec::new(),
            original_length: row_bytes,
            stored_length: row_bytes,
            replicas: Vec::new(),
            stored_crc: 0,
            original_crc: 0,
            raw_xxh3: row_sum,
        });
    }
    PackedOffer { first_page, units }
}

/// Merge per-rank single-rank [`PackedOffer`]s (ranks `0..ranks.len()`, each using local
/// `stored_rank == 0`) into one canonical world-wide [`PackedOffer`] validated by
/// [`Layout::new`].
pub fn merge_rank_offers(
    offers: &[&PackedOffer],
    ranks: &[RankSizes],
    first_page: u64,
    tail_pages: u32,
    row: bool,
) -> Result<PackedOffer> {
    if offers.len() != ranks.len() || ranks.is_empty() || ranks.len() > MAX_RANKS {
        return Err(invalid("rank offer count disagrees with world size"));
    }
    let expected_units = usize::try_from(tail_pages)
        .ok()
        .and_then(|p| p.checked_add(usize::from(row)))
        .ok_or_else(|| invalid("packed unit count overflow"))?;
    let total_units = expected_units
        .checked_mul(ranks.len())
        .ok_or_else(|| invalid("merged packed unit count overflow"))?;
    if !fits_units(tail_pages as usize, row, ranks.len()) || total_units > MAX_UNITS {
        return Err(invalid("merged packed offer exceeds MAX_UNITS"));
    }
    let end = first_page
        .checked_add(u64::from(tail_pages))
        .ok_or_else(|| invalid("packed page range overflow"))?;
    let mut encoded_budget = PackedOffer {
        first_page,
        units: Vec::new(),
    }
    .encoded_len();
    for (rank, offer) in offers.iter().enumerate() {
        if offer.first_page != first_page || offer.units.len() != expected_units {
            return Err(invalid(format!(
                "rank {rank} packed offer disagrees on page range or row presence"
            )));
        }
        // Check cumulative encoded directory budget (including `stored_rank` varint overhead
        // added when tagging peer rank units) before per-rank cloning or world allocation.
        let rank_tag_overhead = if rank == 0 {
            0
        } else {
            prost::encoding::uint32::encoded_len(3, &(rank as u32))
                .checked_mul(expected_units)
                .ok_or_else(|| invalid("merged packed offer size overflow"))?
        };
        let offer_bytes = offer
            .encoded_len()
            .checked_add(rank_tag_overhead)
            .ok_or_else(|| invalid("merged packed offer size overflow"))?;
        encoded_budget = encoded_budget
            .checked_add(offer_bytes)
            .ok_or_else(|| invalid("merged packed offer size overflow"))?;
        if encoded_budget > MAX_DIRECTORY {
            return Err(invalid("merged packed offer exceeds MAX_DIRECTORY"));
        }
    }
    for (rank, offer) in offers.iter().enumerate() {
        // Validate each single-rank offer against its own geometry after world bounds pass.
        let layout = Layout::new((*offer).clone(), &ranks[rank..rank + 1], first_page, tail_pages)?;
        if row != (layout.row_bytes() != 0) {
            return Err(invalid(format!(
                "rank {rank} packed offer disagrees on row presence"
            )));
        }
    }
    let mut units = Vec::with_capacity(total_units);
    for (pos, (kind, index)) in (first_page..end)
        .map(|p| (Kind::Page, p))
        .chain(row.then_some((Kind::Row, 0)))
        .enumerate()
    {
        for (rank, offer) in offers.iter().enumerate() {
            let mut unit = offer.units[pos].clone();
            if unit.kind != kind as i32
                || unit.logical_index != index
                || unit.stored_rank != 0
                || !unit.replicas.is_empty()
            {
                return Err(invalid(format!(
                    "rank {rank} packed unit is not canonical single-rank order"
                )));
            }
            unit.stored_rank = rank as u32;
            units.push(unit);
        }
    }
    let merged = PackedOffer { first_page, units };
    if merged.encoded_len() > MAX_DIRECTORY {
        return Err(invalid("merged packed offer exceeds MAX_DIRECTORY"));
    }
    let layout = Layout::new(merged, ranks, first_page, tail_pages)?;
    if row != (layout.row_bytes() != 0) {
        return Err(invalid("merged packed offer disagrees on row presence"));
    }
    Ok(layout.into_offer())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::wire::PackedWindow;

    fn unit(rank: u32, data: &[u8], replicas: Vec<u32>) -> PackedUnit {
        PackedUnit {
            stored_rank: rank,
            replicas,
            representation: 1,
            profile: vec![4; 32],
            original_length: 4096,
            stored_length: data.len() as u64,
            stored_crc: crc32(data),
            original_crc: 7,
            ..Default::default()
        }
    }

    #[test]
    fn replica_legs_read_the_owner_bytes() {
        let a = unit(0, b"aaa", vec![2]);
        let b = unit(1, b"bb", vec![]);
        let window = PackedWindow { units: vec![a, b] };
        let ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 1
            };
            3
        ];
        let offer = PackedOffer {
            first_page: 0,
            units: window.units.clone(),
        };
        Layout::new(offer, &ranks, 0, 1).unwrap();
        for (rank, expected) in [
            (None, vec![(0, 3), (3, 2)]),
            (Some(1), vec![(3, 2)]),
            (Some(2), vec![(0, 3)]),
            (Some(0), vec![(0, 3)]),
        ] {
            let spans: Vec<_> = leg_units(&window, rank)
                .map(|(at, u)| (at, u.stored_length))
                .collect();
            assert_eq!(spans, expected);
        }
    }

    #[test]
    fn packed_receive_checks_selection_length_and_stored_crc() {
        let expected = vec![unit(0, b"abc", vec![])];
        let window = PackedWindow {
            units: expected.clone(),
        };
        let mut mutated = window.clone();
        mutated.units[0].original_crc ^= 1;
        assert!(verify_window(&expected, &mutated, b"abc").is_err());
        assert!(verify_window(&expected, &window, b"abd").is_err());
        assert!(verify_window(&expected, &window, b"ab").is_err());
        assert!(verify_window(&expected, &window, b"abcd").is_err());
        verify_window(&expected, &window, b"abc").unwrap();
    }

    #[test]
    fn a_raw_only_receiver_or_missing_ack_cannot_receive_a_packet() {
        let literal = PackedOffer {
            units: vec![PackedUnit::default()],
            ..Default::default()
        };
        assert!(!permits_offer(Some(&raw_reader()), &literal));
        let need = vec![vec![9; 32]];
        assert!(!permits(None, &need));
        assert!(!permits(Some(&raw_reader()), &need));
        let mut caps = CodecCaps {
            envelope_revision: 4,
            receive_profiles: vec![vec![9; 32], vec![5; 32], vec![9; 32]],
        };
        let negotiated_caps = canonical_caps(Some(&caps)).unwrap().unwrap();
        assert_eq!(
            negotiated_caps.receive_profiles,
            vec![vec![5; 32], vec![9; 32]]
        );
        assert!(permits(Some(&negotiated_caps), &need));
        assert!(permits_offer(Some(&negotiated_caps), &literal));
        caps.receive_profiles[1].pop();
        assert!(canonical_caps(Some(&caps)).is_err());
    }

    #[test]
    fn fits_units_enforces_max_units_boundary() {
        // TP4: 4,095 pages + 1 row = 4,096 * 4 = 16,384 (fits); 4,096 pages + 1 row = 16,388 (exceeds).
        assert!(fits_units(4095, true, 4));
        assert!(!fits_units(4096, true, 4));
        assert!(fits_units(4096, false, 4));
        assert!(!fits_units(4097, false, 4));
        assert!(!fits_units(usize::MAX, true, 4));
    }

    #[test]
    fn owner_leg_and_scatter_disjoint_place_each_rank_into_its_units() {
        let mut p0_r0 = unit(0, b"aaa", vec![2]);
        p0_r0.logical_index = 0;
        let mut p0_r1 = unit(1, b"bb", vec![]);
        p0_r1.logical_index = 0;
        let mut p1_r0 = unit(0, b"cccc", vec![]);
        p1_r0.logical_index = 1;
        let mut p1_r1 = unit(1, b"d", vec![]);
        p1_r1.logical_index = 1;
        let window = PackedWindow {
            units: vec![p0_r0, p0_r1, p1_r0, p1_r1],
        };
        assert_eq!(owner_leg_bytes(&window, Some(0)).unwrap(), 7);
        assert_eq!(owner_leg_bytes(&window, Some(1)).unwrap(), 3);
        // Replica rank 2 owns 0 bytes on writes even though leg_units includes its replica on reads.
        assert_eq!(owner_leg_bytes(&window, Some(2)).unwrap(), 0);
        let mut dst = vec![0u8; 10];
        unsafe {
            scatter_leg_disjoint(&window, 0, dst.as_mut_ptr(), dst.len(), b"aaacccc").unwrap();
            scatter_leg_disjoint(&window, 1, dst.as_mut_ptr(), dst.len(), b"bbd").unwrap();
            scatter_leg_disjoint(&window, 2, dst.as_mut_ptr(), dst.len(), b"").unwrap();
        }
        assert_eq!(&dst, b"aaabbccccd");
        assert!(unsafe {
            scatter_leg_disjoint(&window, 0, dst.as_mut_ptr(), dst.len(), b"short")
        }
        .is_err());
        assert!(unsafe {
            scatter_leg_disjoint(&window, 0, dst.as_mut_ptr(), 4, b"aaacccc")
        }
        .is_err());
    }

    #[test]
    fn merge_rank_offers_interleaves_ranks_including_mixed_packet_and_literal() {
        let ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            };
            2
        ];
        let mut r0_p2 = unit(0, b"r0p2", vec![]);
        r0_p2.kind = Kind::Page as i32;
        r0_p2.logical_index = 2;
        let mut r0_row = unit(0, b"r0row", vec![]);
        r0_row.kind = Kind::Row as i32;
        r0_row.logical_index = 0;

        let r1_p2_bytes = vec![0x77u8; 4096];
        let r1_p2 = PackedUnit {
            kind: Kind::Page as i32,
            logical_index: 2,
            stored_rank: 0,
            representation: Representation::Literal as i32,
            profile: Vec::new(),
            original_length: 4096,
            stored_length: 4096,
            replicas: Vec::new(),
            stored_crc: 0,
            original_crc: 0,
            raw_xxh3: super::super::record::checksum(&r1_p2_bytes),
        };
        let mut r1_row = unit(0, b"r1row", vec![]);
        r1_row.kind = Kind::Row as i32;
        r1_row.logical_index = 0;

        let offer0 = PackedOffer {
            first_page: 2,
            units: vec![r0_p2, r0_row],
        };
        let offer1 = PackedOffer {
            first_page: 2,
            units: vec![r1_p2, r1_row],
        };
        let merged = merge_rank_offers(&[&offer0, &offer1], &ranks, 2, 1, true)
            .expect("valid world-wide merge");
        assert_eq!(merged.first_page, 2);
        assert_eq!(merged.units.len(), 4);
        assert_eq!(
            merged
                .units
                .iter()
                .map(|u| (u.kind, u.logical_index, u.stored_rank))
                .collect::<Vec<_>>(),
            vec![
                (Kind::Page as i32, 2, 0),
                (Kind::Page as i32, 2, 1),
                (Kind::Row as i32, 0, 0),
                (Kind::Row as i32, 0, 1),
            ]
        );
        // Wrong world size or row mismatch fails closed.
        assert!(merge_rank_offers(&[&offer0], &ranks, 2, 1, true).is_err());
        assert!(merge_rank_offers(&[&offer0, &offer1], &ranks, 2, 1, false).is_err());
    }

    #[test]
    fn leg_bytes_includes_replicas_while_owner_leg_bytes_excludes_them() {
        let u0 = unit(0, b"12345", vec![1]);
        let u1 = unit(1, b"abc", vec![]);
        let w = PackedWindow {
            units: vec![u0, u1],
        };
        assert_eq!(owner_leg_bytes(&w, Some(0)).unwrap(), 5);
        assert_eq!(owner_leg_bytes(&w, Some(1)).unwrap(), 3);
        assert_eq!(owner_leg_bytes(&w, None).unwrap(), 8);
        assert_eq!(leg_bytes(&w, Some(0)).unwrap(), 5);
        assert_eq!(leg_bytes(&w, Some(1)).unwrap(), 8);
        assert_eq!(leg_bytes(&w, None).unwrap(), 8);
    }

    #[test]
    fn merge_rank_offers_rejects_oversize_world_before_allocation() {
        let ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            };
            8
        ];
        // 8 ranks * 2,049 units = 16,392 > MAX_UNITS (16,384).
        let per_rank = 2049usize;
        let units: Vec<PackedUnit> = (0..per_rank)
            .map(|p| unit(p as u32, b"p", vec![]))
            .collect();
        let offers: Vec<PackedOffer> = (0..8)
            .map(|_| PackedOffer {
                first_page: 0,
                units: units.clone(),
            })
            .collect();
        let offer_refs: Vec<&PackedOffer> = offers.iter().collect();
        let err = merge_rank_offers(&offer_refs, &ranks, 0, per_rank as u32, false)
            .expect_err("world exceeding MAX_UNITS must be rejected");
        assert!(
            err.to_string().contains("MAX_UNITS"),
            "unexpected error: {err}"
        );
    }
}
