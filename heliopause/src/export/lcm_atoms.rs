/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Content-addressed LCM atom extraction and unified multi-deployment assembly.
//!
//! During capture, declared weight views with optional 1D, 2D, or 3D partition
//! geometry are streamed into content-addressed single-tensor companion blobs
//! keyed by the SHA-256 of their exact dense bytes. During multi-deployment
//! assembly, atoms are checked for cross-deployment divergence, packed into
//! bounded group companions per sharing bucket, and bound directly onto signed
//! `Initializer` and `StridedInitializer` records without emitting derivations.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use helios_core::{
    core::{
        PayloadId,
        container::{self, COMPANION_TENSOR, Container, PAYLOAD_FORMAT, Slice, Source, Writer},
        conversion::{self, Form},
        export::{
            self as payload_export, Destination, PayloadSource, PublishDeployment, PublishPayload,
            PublishRank, PublishRequest, PublishResource,
        },
        protection::{self, Selection},
        reader::{self, Metadata},
        schema::{self, Catalog, RankPayloadUse, wire as pwire},
    },
    runtime_core::{Publisher, compatible_for_combine, resolve_preparation, wire as runtime},
};
use ring::{
    digest::{Context as Sha256Context, SHA256},
    signature::KeyPair,
};
use serde::{Deserialize, Serialize};

use super::{
    ExportResult as Result, invalid,
    weight_payload::{self, PartitionSpec, WeightAllocationInput, WeightViewInput},
};

/// Maximum target byte size for one packed companion group within a bucket.
pub(crate) const PACKED_GROUP_TARGET_BYTES: u64 = 512 << 20;

/// Maximum host slab buffer used when streaming strided atom bytes from storage.
const ATOM_STREAM_SLAB_BYTES: usize = 8 << 20;

/// Schema version for per-rank sidecar atom manifests written alongside child cores.
const ATOM_MANIFEST_VERSION: u32 = 1;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Logical sharing bucket declared for one extracted atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LcmBucket {
    Shared,
    Shard(u32),
    Opaque,
}

/// One content-addressed atom extracted from a declared weight view during capture.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct LcmAtomRecord {
    pub view_name: String,
    pub view_group: String,
    pub storage: String,
    pub bucket: LcmBucket,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lcm_shards: Option<u32>,
    pub allocation: String,
    pub destination_offset: u64,
    pub outer_rows: u64,
    pub outer_stride_bytes: u64,
    pub inner_count: u64,
    pub inner_stride_bytes: u64,
    pub atom_row_bytes: u64,
    pub payload_id_hex: String,
    pub nbytes: u64,
}

/// Per-rank sidecar manifest written next to a child core during LCM preparation.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct LcmAtomManifest {
    pub version: u32,
    pub rank: u32,
    pub atoms: Vec<LcmAtomRecord>,
}

/// One declared view (and optional shard index) whose extracted SHA-256 digests
/// or partition schemas disagree across deployments or ranks.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct DivergenceReport {
    pub view_name: String,
    pub shard_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordinal: Option<usize>,
    pub distinct_hashes: Vec<(String, String)>,
}

/// Summary report returned by [`assemble_lcm_deployments`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct LcmAssembleReport {
    pub form: String,
    pub destination: String,
    pub deployments: usize,
    pub payloads: usize,
    pub total_bytes: u64,
    pub shared_bytes: u64,
    pub shard_bytes: u64,
    pub per_tp_bytes: u64,
    pub divergences: Vec<DivergenceReport>,
}

/// Inputs for assembling independently prepared LCM directory cores into one
/// signed multi-deployment directory core.
pub(crate) struct LcmAssembleRequest<'a> {
    pub sources: &'a [PathBuf],
    pub output: &'a Path,
    pub publishers: &'a [Publisher],
    pub accepted: &'a str,
    pub target_accepted: &'a str,
    pub key: &'a ring::signature::Ed25519KeyPair,
    pub fail_on_divergence: bool,
}

/// Whether an atom maps to a single contiguous 1D `Initializer` rather than a
/// `StridedInitializer`.
pub(crate) fn atom_is_contiguous(atom: &LcmAtomRecord) -> bool {
    (atom.outer_rows == 1 && atom.inner_count == 1)
        || (atom.inner_count == 1 && atom.outer_stride_bytes == atom.atom_row_bytes)
}

/// Role assigned to an atom's `PayloadUse` from its declared storage class.
pub(crate) fn atom_payload_role(atom: &LcmAtomRecord) -> pwire::PayloadRole {
    if atom.storage == "tuned" {
        pwire::PayloadRole::TunedWeights
    } else {
        pwire::PayloadRole::Weights
    }
}

/// Emitted rank initializer entry corresponding to one `LcmAtomRecord`.
pub(crate) enum AtomInitBinding {
    Plain(pwire::Initializer),
    Strided(pwire::StridedInitializer),
}

/// Build the `Initializer` or `StridedInitializer` binding one atom to
/// `(payload_id, slice_offset)`.
pub(crate) fn atom_initializer_binding(
    atom: &LcmAtomRecord,
    payload_id: PayloadId,
    slice_offset: u64,
) -> Result<AtomInitBinding> {
    let role = atom_payload_role(atom);
    let source = pwire::PayloadUse {
        slice: Some(pwire::PayloadSlice {
            payload_id: payload_id.as_bytes().to_vec(),
            offset: slice_offset,
            nbytes: atom.nbytes,
        }),
        role: role as i32,
    };
    if atom_is_contiguous(atom) {
        return Ok(AtomInitBinding::Plain(pwire::Initializer {
            allocation: atom.allocation.clone(),
            destination_offset: atom.destination_offset,
            source: Some(source),
        }));
    }
    let record_stride = atom
        .inner_count
        .checked_mul(atom.atom_row_bytes)
        .ok_or_else(|| invalid("LCM atom record stride overflow"))?;
    let (inner_count, inner_source_stride, inner_destination_stride) = if atom.inner_count <= 1 {
        (0, 0, 0)
    } else {
        (atom.inner_count, atom.atom_row_bytes, atom.inner_stride_bytes)
    };
    Ok(AtomInitBinding::Strided(pwire::StridedInitializer {
        source: Some(source),
        record_stride,
        record_count: atom.outer_rows,
        fields: vec![pwire::StridedField {
            allocation: atom.allocation.clone(),
            destination_offset: atom.destination_offset,
            destination_stride: atom.outer_stride_bytes,
            source_offset: 0,
            nbytes: atom.atom_row_bytes,
            inner_count,
            inner_source_stride,
            inner_destination_stride,
        }],
    }))
}

/// Path to the per-rank LCM atom manifest sidecar inside a child core directory.
pub(crate) fn rank_manifest_path(directory: &Path, rank: u32) -> PathBuf {
    directory.join(format!("lcm-atoms-rank-{rank}.json"))
}

/// Write one rank's LCM atom manifest sidecar into a staged child directory.
pub(crate) fn write_rank_manifest(
    directory: &Path,
    rank: u32,
    atoms: &[LcmAtomRecord],
) -> Result<()> {
    let manifest = LcmAtomManifest {
        version: ATOM_MANIFEST_VERSION,
        rank,
        atoms: atoms.to_vec(),
    };
    let path = rank_manifest_path(directory, rank);
    let mut output = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?,
    );
    serde_json::to_writer(&mut output, &manifest)?;
    output.flush()?;
    output.get_ref().sync_all()?;
    Ok(())
}

/// Read an optional per-rank LCM atom manifest sidecar from a child directory.
pub(crate) fn read_rank_manifest(directory: &Path, rank: u32) -> Result<Option<LcmAtomManifest>> {
    let path = rank_manifest_path(directory, rank);
    if !path.is_file() {
        return Ok(None);
    }
    let manifest: LcmAtomManifest = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
    if manifest.version != ATOM_MANIFEST_VERSION {
        return Err(invalid(format!(
            "unsupported LCM atom manifest version {} in {}",
            manifest.version,
            path.display()
        )));
    }
    if manifest.rank != rank {
        return Err(invalid(format!(
            "LCM atom manifest {} declares rank {}, expected {rank}",
            path.display(),
            manifest.rank
        )));
    }
    Ok(Some(manifest))
}

/// Path to one content-addressed LCM atom companion blob inside `atom_dir`.
pub(crate) fn atom_blob_path(atom_dir: &Path, id: PayloadId) -> PathBuf {
    atom_dir
        .join("blobs")
        .join(format!("{}.safetensors", id.to_hex()))
}

fn open_atom_slice(
    path: &Path,
    expected_nbytes: u64,
) -> Result<helios_core::core::container::Slice> {
    let container = Container::open(path).map_err(|error| {
        invalid(format!(
            "open LCM atom companion {}: {error}",
            path.display()
        ))
    })?;
    if container.format() != PAYLOAD_FORMAT {
        return Err(invalid(format!(
            "LCM atom companion {} has invalid container format",
            path.display()
        )));
    }
    let slice = container.tensor(COMPANION_TENSOR)?;
    if slice.len() != expected_nbytes {
        return Err(invalid(format!(
            "LCM atom companion {} length {} differs from declared length {expected_nbytes}",
            path.display(),
            slice.len()
        )));
    }
    Ok(slice)
}

/// Verify that `path` is a valid single-tensor `flare.payload` companion whose
/// `COMPANION_TENSOR` slice has length `expected_nbytes`, without re-hashing the
/// payload bytes. Used for coordinator-owned atoms already published inside this
/// run's private `lcm_atom_dir`.
pub(crate) fn verify_atom_blob_header(path: &Path, expected_nbytes: u64) -> Result<()> {
    let _ = open_atom_slice(path, expected_nbytes)?;
    Ok(())
}

/// Verify that `path` is a valid single-tensor `flare.payload` companion whose
/// `COMPANION_TENSOR` bytes have length `expected_nbytes` and SHA-256 `expected_id`.
pub(crate) fn verify_atom_blob(
    path: &Path,
    expected_id: PayloadId,
    expected_nbytes: u64,
) -> Result<()> {
    let slice = open_atom_slice(path, expected_nbytes)?;
    let actual_id = slice.digest()?;
    if actual_id != expected_id {
        return Err(invalid(format!(
            "LCM atom companion {} digest {actual_id} differs from expected {expected_id}",
            path.display()
        )));
    }
    Ok(())
}

/// Verify a received temporary LCM atom companion at `partial` and publish it
/// atomically under `atom_dir/blobs/<id>.safetensors`.
pub(crate) fn install_atom_blob(
    atom_dir: &Path,
    id: PayloadId,
    expected_nbytes: u64,
    partial: &Path,
) -> Result<()> {
    verify_atom_blob(partial, id, expected_nbytes)?;
    let blobs_dir = atom_dir.join("blobs");
    fs::create_dir_all(&blobs_dir)?;
    let target = atom_blob_path(atom_dir, id);
    match fs::hard_link(partial, &target) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            verify_atom_blob_header(&target, expected_nbytes)
        }
        Err(err) => Err(err.into()),
    }
}

/// Validate a stored atom companion from `atom_dir/blobs/<sha256>.safetensors`
/// and return a lazy path-backed [`PayloadSource`] without retaining an open
/// file descriptor.
pub(crate) fn atom_blob_source(
    atom_dir: &Path,
    id: PayloadId,
    expected_nbytes: u64,
) -> Result<PayloadSource> {
    let path = atom_blob_path(atom_dir, id);
    let offset = open_atom_slice(&path, expected_nbytes)?.offset();
    Ok(PayloadSource::from_path(path, offset, expected_nbytes))
}

/// Ensure raw `slice` bytes with verified `id` are stored as a single-tensor
/// `flare.payload` companion under `atom_dir/blobs/<sha256>.safetensors`, and
/// return a lazy `PayloadSource::Path` referencing it so sibling child exports
/// hardlink the wrapped companion instead of duplicating raw extent segments.
pub(crate) fn store_slice_as_atom_blob(
    atom_dir: &Path,
    slice: &helios_core::core::container::Slice,
    id: PayloadId,
) -> Result<PayloadSource> {
    let nbytes = slice.len();
    let blobs_dir = atom_dir.join("blobs");
    fs::create_dir_all(&blobs_dir)?;
    let target = blobs_dir.join(format!("{}.safetensors", id.to_hex()));
    if target.exists() {
        return atom_blob_source(atom_dir, id, nbytes);
    }

    let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temp_path = blobs_dir.join(format!(
        ".tmp-extent-{}-{seq}.safetensors",
        std::process::id()
    ));
    let write_result = (|| -> Result<()> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        let mut buffered = BufWriter::with_capacity(4 << 20, file);
        {
            let mut writer = Writer::new(&mut buffered, PAYLOAD_FORMAT)?;
            writer.add(COMPANION_TENSOR, nbytes, Source::Slice(slice.clone()))?;
            writer.finish()?;
        }
        let file = buffered.into_inner().map_err(|err| err.into_error())?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    match fs::hard_link(&temp_path, &target) {
        Ok(()) => {
            let _ = fs::remove_file(&temp_path);
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&temp_path);
        }
        Err(_) => {
            if let Err(rename_err) = fs::rename(&temp_path, &target) {
                let _ = fs::remove_file(&temp_path);
                return Err(rename_err.into());
            }
        }
    }
    atom_blob_source(atom_dir, id, nbytes)
}

/// Stream multi-piece file spans directly into a single-tensor `flare.payload`
/// companion under `atom_dir/blobs/<sha256>.safetensors` without creating a raw
/// intermediate copy, returning a lazy `PayloadSource::Path` that sibling
/// child exports reuse via hardlink.
pub(crate) fn store_pieces_as_atom_blob(
    atom_dir: &Path,
    pieces: &[super::FileSource],
    expected_id: PayloadId,
    nbytes: u64,
) -> Result<PayloadSource> {
    use std::io::{Read, Seek};

    let blobs_dir = atom_dir.join("blobs");
    fs::create_dir_all(&blobs_dir)?;
    let target = blobs_dir.join(format!("{}.safetensors", expected_id.to_hex()));
    if target.exists() {
        return atom_blob_source(atom_dir, expected_id, nbytes);
    }

    let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temp_path = blobs_dir.join(format!(
        ".tmp-pieces-{}-{seq}.safetensors",
        std::process::id()
    ));
    let write_result = (|| -> Result<PayloadId> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        let mut buffered = BufWriter::with_capacity(4 << 20, file);
        let mut hasher = Sha256Context::new(&SHA256);
        let mut piece_idx = 0usize;
        let mut current_file: Option<File> = None;
        let mut piece_rem = 0u64;
        let mut stream_error: Option<Box<dyn std::error::Error + Send + Sync>> = None;
        let finish = {
            let mut writer = Writer::new(&mut buffered, PAYLOAD_FORMAT)?;
            let reader_fn = |_: u64, buf: &mut [u8]| -> helios_core::Result<()> {
                let mut read_all = |target: &mut [u8]| -> Result<()> {
                    let mut filled = 0usize;
                    while filled < target.len() {
                        if piece_rem == 0 {
                            current_file = None;
                            if piece_idx >= pieces.len() {
                                return Err(invalid("payload pieces ended before declared length"));
                            }
                            let piece = &pieces[piece_idx];
                            piece_idx += 1;
                            if piece.nbytes == 0 {
                                continue;
                            }
                            let mut f = File::open(&piece.path)?;
                            f.seek(std::io::SeekFrom::Start(piece.offset))?;
                            current_file = Some(f);
                            piece_rem = piece.nbytes;
                        }
                        let take = ((target.len() - filled) as u64).min(piece_rem) as usize;
                        current_file
                            .as_mut()
                            .expect("active piece file")
                            .read_exact(&mut target[filled..filled + take])?;
                        hasher.update(&target[filled..filled + take]);
                        piece_rem -= take as u64;
                        filled += take;
                    }
                    Ok(())
                };
                if let Err(err) = read_all(buf) {
                    let msg = err.to_string();
                    stream_error = Some(err);
                    return Err(msg.into());
                }
                Ok(())
            };
            writer.add(COMPANION_TENSOR, nbytes, Source::Reader(Box::new(reader_fn)))?;
            writer.finish()
        };
        if let Some(err) = stream_error {
            return Err(err);
        }
        finish?;
        let file = buffered.into_inner().map_err(|err| err.into_error())?;
        file.sync_all()?;
        Ok(PayloadId::from_digest(hasher.finish()))
    })();

    let actual_id = match write_result {
        Ok(id) => id,
        Err(err) => {
            let _ = fs::remove_file(&temp_path);
            return Err(err);
        }
    };
    if actual_id != expected_id {
        let _ = fs::remove_file(&temp_path);
        return Err(invalid(format!(
            "multi-piece payload digest {actual_id} changed during wrapping (expected {expected_id})"
        )));
    }

    match fs::hard_link(&temp_path, &target) {
        Ok(()) => {
            let _ = fs::remove_file(&temp_path);
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&temp_path);
        }
        Err(_) => {
            if let Err(rename_err) = fs::rename(&temp_path, &target) {
                let _ = fs::remove_file(&temp_path);
                return Err(rename_err.into());
            }
        }
    }
    atom_blob_source(atom_dir, expected_id, nbytes)
}

/// Claimed intervals per allocation used to preserve deterministic first-view
/// ownership when extracting LCM atoms.
struct AllocationClaimMap {
    ranges: BTreeMap<String, BTreeMap<u64, u64>>,
}

impl AllocationClaimMap {
    fn new() -> Self {
        Self {
            ranges: BTreeMap::new(),
        }
    }

    fn claim(&mut self, allocation: &str, start: u64, end: u64) -> Vec<(u64, u64)> {
        if start >= end {
            return Vec::new();
        }
        let claimed = self.ranges.entry(allocation.to_string()).or_default();
        let mut pieces = Vec::new();
        let mut cursor = start;
        let mut merged_start = start;
        let mut merged_end = end;
        let mut to_remove = Vec::new();

        if let Some((&prev_start, &prev_end)) = claimed.range(..=start).next_back()
            && prev_end >= start
        {
            merged_start = prev_start;
            merged_end = merged_end.max(prev_end);
            to_remove.push(prev_start);
            cursor = cursor.max(prev_end);
        }
        for (&taken_start, &taken_end) in claimed.range(start..) {
            if taken_start > end {
                break;
            }
            if taken_start > cursor {
                pieces.push((cursor, taken_start.min(end)));
            }
            cursor = cursor.max(taken_end);
            merged_end = merged_end.max(taken_end);
            to_remove.push(taken_start);
        }
        if cursor < end {
            pieces.push((cursor, end));
        }
        for key in to_remove {
            claimed.remove(&key);
        }
        claimed.insert(merged_start, merged_end);
        pieces
    }
}

/// Batched sequential byte reader over one 1D, 2D, or 3D strided view region.
///
/// Reads are coalesced into bounded slab transfers up to `ATOM_STREAM_SLAB_BYTES`
/// while never issuing reads beyond the region's outer envelope.
struct StridedAtomStream<'a, R> {
    allocation: &'a str,
    base_offset: u64,
    outer_rows: u64,
    outer_stride: u64,
    inner_count: u64,
    inner_stride: u64,
    atom_row_bytes: u64,
    atom_end: u64,
    cur_o: u64,
    cur_i: u64,
    cur_byte: u64,
    slab: Vec<u8>,
    slab_start: u64,
    slab_len: usize,
    read_range: &'a mut R,
}

impl<'a, R> StridedAtomStream<'a, R>
where
    R: FnMut(&str, u64, &mut [u8]) -> Result<()>,
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        allocation: &'a str,
        base_offset: u64,
        outer_rows: u64,
        outer_stride: u64,
        inner_count: u64,
        inner_stride: u64,
        atom_row_bytes: u64,
        read_range: &'a mut R,
    ) -> Result<Self> {
        if outer_rows == 0 || inner_count == 0 || atom_row_bytes == 0 {
            return Err(invalid(
                "LCM atom stream requires positive outer_rows, inner_count, and atom_row_bytes",
            ));
        }
        let eff_inner_stride = if inner_count <= 1 { 0 } else { inner_stride };
        if inner_count > 1 && eff_inner_stride < atom_row_bytes {
            return Err(invalid(
                "LCM atom stream inner_stride must be at least atom_row_bytes",
            ));
        }
        let inner_span = (inner_count - 1)
            .checked_mul(eff_inner_stride)
            .and_then(|n| n.checked_add(atom_row_bytes))
            .ok_or_else(|| invalid("LCM atom inner span overflow"))?;
        if outer_rows > 1 && outer_stride < inner_span {
            return Err(invalid(
                "LCM atom stream outer_stride must be at least inner span",
            ));
        }
        let outer_span = (outer_rows - 1)
            .checked_mul(outer_stride)
            .and_then(|n| n.checked_add(inner_span))
            .ok_or_else(|| invalid("LCM atom outer span overflow"))?;
        let atom_end = base_offset
            .checked_add(outer_span)
            .ok_or_else(|| invalid("LCM atom extent overflow"))?;
        Ok(Self {
            allocation,
            base_offset,
            outer_rows,
            outer_stride,
            inner_count,
            inner_stride: eff_inner_stride,
            atom_row_bytes,
            atom_end,
            cur_o: 0,
            cur_i: 0,
            cur_byte: 0,
            slab: Vec::new(),
            slab_start: 0,
            slab_len: 0,
            read_range,
        })
    }

    fn fill(&mut self, output: &mut [u8]) -> Result<()> {
        let mut written = 0usize;
        while written < output.len() {
            if self.cur_o >= self.outer_rows {
                return Err(invalid("LCM atom stream read past end of geometry"));
            }
            let outer_base = self.base_offset + self.cur_o * self.outer_stride;
            let run_base = outer_base + self.cur_i * self.inner_stride;
            let src_off = run_base + self.cur_byte;
            let avail_in_run = self.atom_row_bytes - self.cur_byte;
            let take = avail_in_run.min((output.len() - written) as u64) as usize;

            let slab_end = self.slab_start + self.slab_len as u64;
            if self.slab_len == 0 || src_off < self.slab_start || src_off + take as u64 > slab_end {
                let slab_cap = ATOM_STREAM_SLAB_BYTES as u64;
                let window_end = if self.outer_stride <= slab_cap {
                    self.atom_end
                } else if self.inner_count > 1 && self.inner_stride <= slab_cap {
                    outer_base
                        + (self.inner_count - 1) * self.inner_stride
                        + self.atom_row_bytes
                } else {
                    run_base + self.atom_row_bytes
                };
                let fetch_len = (window_end - src_off).min(slab_cap).max(take as u64) as usize;
                self.slab.resize(fetch_len, 0);
                (self.read_range)(self.allocation, src_off, &mut self.slab[..fetch_len])?;
                self.slab_start = src_off;
                self.slab_len = fetch_len;
            }
            let local = (src_off - self.slab_start) as usize;
            output[written..written + take].copy_from_slice(&self.slab[local..local + take]);
            written += take;
            self.cur_byte += take as u64;
            if self.cur_byte == self.atom_row_bytes {
                self.cur_byte = 0;
                self.cur_i += 1;
                if self.cur_i == self.inner_count {
                    self.cur_i = 0;
                    self.cur_o += 1;
                }
            }
        }
        Ok(())
    }
}

/// Stream one atom's dense bytes into a single-tensor `flare.payload` companion,
/// computing its SHA-256 digest on the fly and atomically placing it at
/// `blobs_dir/<sha256>.safetensors`.
#[allow(clippy::too_many_arguments)]
fn stream_and_store_atom<R>(
    blobs_dir: &Path,
    allocation: &str,
    base_offset: u64,
    outer_rows: u64,
    outer_stride: u64,
    inner_count: u64,
    inner_stride: u64,
    atom_row_bytes: u64,
    nbytes: u64,
    read_range: &mut R,
) -> Result<PayloadId>
where
    R: FnMut(&str, u64, &mut [u8]) -> Result<()>,
{
    let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temp_path = blobs_dir.join(format!(
        ".tmp-atom-{}-{seq}.safetensors",
        std::process::id()
    ));

    let write_outcome = (|| -> Result<PayloadId> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        let mut buffered = BufWriter::with_capacity(4 << 20, file);
        let mut stream = StridedAtomStream::new(
            allocation,
            base_offset,
            outer_rows,
            outer_stride,
            inner_count,
            inner_stride,
            atom_row_bytes,
            read_range,
        )?;
        let mut hasher = Sha256Context::new(&SHA256);
        let mut stream_error: Option<Box<dyn std::error::Error + Send + Sync>> = None;
        let finish = {
            let mut writer = Writer::new(&mut buffered, PAYLOAD_FORMAT)?;
            let reader_fn = |_: u64, buf: &mut [u8]| -> helios_core::Result<()> {
                if let Err(err) = stream.fill(buf) {
                    let message = err.to_string();
                    stream_error = Some(err);
                    return Err(message.into());
                }
                hasher.update(buf);
                Ok(())
            };
            writer.add(COMPANION_TENSOR, nbytes, Source::Reader(Box::new(reader_fn)))?;
            writer.finish()
        };
        if let Some(err) = stream_error {
            return Err(err);
        }
        finish?;
        let file = buffered.into_inner().map_err(|err| err.into_error())?;
        file.sync_all()?;
        drop(file);
        Ok(PayloadId::from_digest(hasher.finish()))
    })();

    let id = match write_outcome {
        Ok(id) => id,
        Err(err) => {
            let _ = fs::remove_file(&temp_path);
            return Err(err);
        }
    };

    let target = blobs_dir.join(format!("{}.safetensors", id.to_hex()));
    if target.exists() {
        let _ = fs::remove_file(&temp_path);
        let existing = Container::open(&target)?;
        let len = existing.tensor(COMPANION_TENSOR)?.len();
        if len != nbytes {
            return Err(invalid(format!(
                "existing LCM atom companion {} has length {len}, expected {nbytes}",
                target.display()
            )));
        }
        return Ok(id);
    }

    match fs::hard_link(&temp_path, &target) {
        Ok(()) => {
            let _ = fs::remove_file(&temp_path);
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&temp_path);
            let existing = Container::open(&target)?;
            let len = existing.tensor(COMPANION_TENSOR)?.len();
            if len != nbytes {
                return Err(invalid(format!(
                    "existing LCM atom companion {} has length {len}, expected {nbytes}",
                    target.display()
                )));
            }
        }
        Err(_) => {
            if let Err(rename_err) = fs::rename(&temp_path, &target) {
                let _ = fs::remove_file(&temp_path);
                return Err(rename_err.into());
            }
        }
    }
    Ok(id)
}

/// Extract content-addressed LCM atoms from all non-alias retained views in
/// `views`, storing companions under `atom_dir/blobs/<sha256>.safetensors`.
pub(crate) fn extract_atoms<R>(
    atom_dir: &Path,
    views: &[WeightViewInput],
    allocations: &[WeightAllocationInput],
    retained: &BTreeSet<&str>,
    read_range: &mut R,
) -> Result<Vec<LcmAtomRecord>>
where
    R: FnMut(&str, u64, &mut [u8]) -> Result<()>,
{
    let blobs_dir = atom_dir.join("blobs");
    fs::create_dir_all(&blobs_dir)?;

    let find_allocation = |view: &WeightViewInput| -> Result<&WeightAllocationInput> {
        let runs = weight_payload::occupied_runs(view)?;
        let max_end = runs.iter().map(|&(_, end)| end).max().unwrap_or(0);
        let abs_end = view
            .address
            .checked_add(max_end)
            .ok_or_else(|| invalid("weight view address overflow"))?;
        allocations
            .iter()
            .find(|a| {
                a.address <= view.address && abs_end <= a.address.saturating_add(a.nbytes)
            })
            .ok_or_else(|| {
                invalid(format!(
                    "weight view {:?} lies outside declared allocations",
                    view.name
                ))
            })
    };

    let mut order: Vec<(usize, &WeightAllocationInput)> = Vec::new();
    for (idx, view) in views.iter().enumerate() {
        if view.alias_of.is_some() {
            continue;
        }
        let alloc = find_allocation(view)?;
        if retained.contains(alloc.name.as_str()) {
            order.push((idx, alloc));
        }
    }
    order.sort_by(|&(left, _), &(right, _)| views[left].name.cmp(&views[right].name));

    let mut claimed = AllocationClaimMap::new();
    let mut records = Vec::new();

    for (idx, allocation) in order {
        let view = &views[idx];
        let alloc_rel_offset = view.address - allocation.address;
        let runs = weight_payload::occupied_runs(view)?;
        if let Some(partition) = &view.partition {
            weight_payload::validate_partition_spec(&view.name, partition, &runs)?;
        }
        let storage = view.storage.as_str().to_string();

        match &view.partition {
            Some(PartitionSpec::Partitioned { lcm_shards, parts }) => {
                // Partitioned views own their declared byte spans without partial slicing.
                for &(rel_start, rel_end) in &runs {
                    let abs_start = alloc_rel_offset
                        .checked_add(rel_start)
                        .ok_or_else(|| invalid("weight view offset overflow"))?;
                    let abs_end = alloc_rel_offset
                        .checked_add(rel_end)
                        .ok_or_else(|| invalid("weight view offset overflow"))?;
                    let pieces = claimed.claim(&allocation.name, abs_start, abs_end);
                    let claimed_bytes: u64 = pieces.iter().map(|&(s, e)| e - s).sum();
                    if claimed_bytes != abs_end - abs_start {
                        return Err(invalid(format!(
                            "partitioned weight view {:?} overlaps an earlier weight view",
                            view.name
                        )));
                    }
                }
                for part in parts {
                    let destination_offset = alloc_rel_offset
                        .checked_add(part.byte_offset)
                        .ok_or_else(|| invalid("partition part offset overflow"))?;
                    let nbytes = part
                        .outer_rows
                        .checked_mul(part.inner_count)
                        .and_then(|n| n.checked_mul(part.atom_row_bytes))
                        .ok_or_else(|| invalid("partition part byte count overflow"))?;
                    let inner_stride_bytes = if part.inner_count <= 1 {
                        0
                    } else {
                        part.inner_stride_bytes
                    };
                    let id = stream_and_store_atom(
                        &blobs_dir,
                        &allocation.name,
                        destination_offset,
                        part.outer_rows,
                        part.outer_stride_bytes,
                        part.inner_count,
                        inner_stride_bytes,
                        part.atom_row_bytes,
                        nbytes,
                        read_range,
                    )?;
                    records.push(LcmAtomRecord {
                        view_name: view.name.clone(),
                        view_group: view.group.clone(),
                        storage: storage.clone(),
                        bucket: LcmBucket::Shard(part.shard_index),
                        lcm_shards: Some(*lcm_shards),
                        allocation: allocation.name.clone(),
                        destination_offset,
                        outer_rows: part.outer_rows,
                        outer_stride_bytes: part.outer_stride_bytes,
                        inner_count: part.inner_count,
                        inner_stride_bytes,
                        atom_row_bytes: part.atom_row_bytes,
                        payload_id_hex: id.to_hex(),
                        nbytes,
                    });
                }
            }
            Some(PartitionSpec::Opaque) | Some(PartitionSpec::Replicated) | None => {
                let bucket = if matches!(view.partition, Some(PartitionSpec::Opaque)) {
                    LcmBucket::Opaque
                } else {
                    LcmBucket::Shared
                };
                let mut unclaimed_pieces = Vec::new();
                for &(rel_start, rel_end) in &runs {
                    let abs_start = alloc_rel_offset
                        .checked_add(rel_start)
                        .ok_or_else(|| invalid("weight view offset overflow"))?;
                    let abs_end = alloc_rel_offset
                        .checked_add(rel_end)
                        .ok_or_else(|| invalid("weight view offset overflow"))?;
                    unclaimed_pieces.extend(claimed.claim(&allocation.name, abs_start, abs_end));
                }
                let multi_run = unclaimed_pieces.len() > 1;
                for (run_idx, (piece_start, piece_end)) in unclaimed_pieces.into_iter().enumerate() {
                    let nbytes = piece_end - piece_start;
                    if nbytes == 0 {
                        continue;
                    }
                    let id = stream_and_store_atom(
                        &blobs_dir,
                        &allocation.name,
                        piece_start,
                        1,
                        nbytes,
                        1,
                        0,
                        nbytes,
                        nbytes,
                        read_range,
                    )?;
                    let view_name = if multi_run {
                        format!("{}#run-{run_idx}", view.name)
                    } else {
                        view.name.clone()
                    };
                    records.push(LcmAtomRecord {
                        view_name,
                        view_group: view.group.clone(),
                        storage: storage.clone(),
                        bucket,
                        lcm_shards: None,
                        allocation: allocation.name.clone(),
                        destination_offset: piece_start,
                        outer_rows: 1,
                        outer_stride_bytes: nbytes,
                        inner_count: 1,
                        inner_stride_bytes: 0,
                        atom_row_bytes: nbytes,
                        payload_id_hex: id.to_hex(),
                        nbytes,
                    });
                }
            }
        }
    }

    Ok(records)
}

// ---------------------------------------------------------------------------
// Unified LCM multi-deployment assembly
// ---------------------------------------------------------------------------

struct SourceDeployment {
    body: pwire::DeploymentBody,
    ranks: Vec<pwire::RankBody>,
    authorized: protection::AuthorizedCore,
    atom_manifests: Vec<Vec<LcmAtomRecord>>,
}

struct OpenedSource {
    metadata: Metadata,
    core: pwire::CoreBody,
    catalog: Catalog,
    locations: BTreeMap<PayloadId, pwire::PayloadLocation>,
    deployments: Vec<SourceDeployment>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BucketClass {
    Shared,
    Shard(u32),
    PerTpShared { tp: u32 },
    PerTp { tp: u32, rank: u32 },
}

impl BucketClass {
    fn prefix(self) -> String {
        match self {
            BucketClass::Shared => "weights/shared".to_string(),
            BucketClass::Shard(shard) => format!("weights/shard-{shard:02}"),
            BucketClass::PerTpShared { tp } => format!("weights/tp{tp}/shared"),
            BucketClass::PerTp { tp, rank } => format!("weights/tp{tp}/rank-{rank}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ViewBucketSchema {
    Shared,
    Partitioned(Option<u32>),
    Opaque,
}

impl ViewBucketSchema {
    fn from_atom(atom: &LcmAtomRecord) -> Self {
        match atom.bucket {
            LcmBucket::Shared => Self::Shared,
            LcmBucket::Shard(_) => Self::Partitioned(atom.lcm_shards),
            LcmBucket::Opaque => Self::Opaque,
        }
    }

    fn label(self) -> String {
        match self {
            Self::Shared => "schema:replicated".to_string(),
            Self::Partitioned(Some(shards)) => format!("schema:partitioned({shards})"),
            Self::Partitioned(None) => "schema:partitioned".to_string(),
            Self::Opaque => "schema:opaque".to_string(),
        }
    }
}

struct AtomUsageSummary {
    tp_ranks: BTreeSet<(u32, u32)>,
    non_diverged_shared_deployments: BTreeSet<String>,
    non_diverged_shard_deployments: BTreeMap<u32, BTreeSet<String>>,
    non_diverged_shard_tp_ranks: BTreeMap<u32, BTreeSet<(u32, u32)>>,
    sort_key: (String, String, String),
    nbytes: u64,
    source_index: usize,
    location: pwire::PayloadLocation,
}

struct PackedGroup {
    id: PayloadId,
    nbytes: u64,
    relative: String,
    source: PayloadSource,
}

struct NonAtomCandidate {
    priority: (u8, usize, String),
    relative: String,
    source_index: usize,
    location: pwire::PayloadLocation,
    nbytes: u64,
}

struct SliceReader {
    slice: Slice,
    offset: u64,
    remaining: u64,
}

impl Read for SliceReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let count = output.len().min(self.remaining as usize);
        self.slice
            .read_at(self.offset, &mut output[..count])
            .map_err(io::Error::other)?;
        self.offset += count as u64;
        self.remaining -= count as u64;
        Ok(count)
    }
}

fn payload_id_from_bytes(bytes: &[u8]) -> Result<PayloadId> {
    let raw: [u8; 32] = bytes
        .try_into()
        .map_err(|_| invalid("payload id must be 32 bytes"))?;
    Ok(PayloadId::from_bytes(raw))
}

fn open_source_slice(
    metadata: &Metadata,
    location: &pwire::PayloadLocation,
    expected_nbytes: u64,
) -> Result<Slice> {
    let slice = if location.file.is_empty() {
        metadata.primary().tensor(&location.tensor)?
    } else {
        let root = metadata
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let (_, file) = container::open_relative(root, &location.file)?;
        let companion = Container::open_pinned(file)?;
        if companion.format() != PAYLOAD_FORMAT {
            return Err(invalid("invalid payload companion format"));
        }
        companion.tensor(&location.tensor)?
    };
    if slice.len() != expected_nbytes {
        return Err(invalid(format!(
            "payload tensor length {} differs from signed descriptor length {expected_nbytes}",
            slice.len()
        )));
    }
    Ok(slice)
}

fn resolve_source_payload(
    metadata: &Metadata,
    location: &pwire::PayloadLocation,
    expected_nbytes: u64,
) -> Result<PayloadSource> {
    if location.file.is_empty() {
        let slice = metadata.primary().tensor(&location.tensor)?;
        if slice.len() != expected_nbytes {
            return Err(invalid(format!(
                "payload tensor length {} differs from signed descriptor length {expected_nbytes}",
                slice.len()
            )));
        }
        return Ok(slice.into());
    }
    let root = metadata
        .path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (resolved_path, file) = container::open_relative(root, &location.file)?;
    let offset = {
        let companion = Container::open_pinned(file)?;
        if companion.format() != PAYLOAD_FORMAT {
            return Err(invalid("invalid payload companion format"));
        }
        let slice = companion.tensor(&location.tensor)?;
        if slice.len() != expected_nbytes {
            return Err(invalid(format!(
                "payload tensor length {} differs from signed descriptor length {expected_nbytes}",
                slice.len()
            )));
        }
        slice.offset()
    };
    Ok(PayloadSource::from_path(
        resolved_path,
        offset,
        expected_nbytes,
    ))
}

fn engram_semantics_compatible(
    canonical: Option<&pwire::Engram>,
    source: Option<&pwire::Engram>,
) -> Result<()> {
    let (Some(canonical), Some(source)) = (canonical, source) else {
        return if canonical.is_none() && source.is_none() {
            Ok(())
        } else {
            Err(invalid("source deployments disagree on engram semantics"))
        };
    };
    if canonical.token_map != source.token_map
        || canonical.pad_token_id != source.pad_token_id
        || canonical.compressed_vocabulary != source.compressed_vocabulary
        || canonical.tables.len() != source.tables.len()
    {
        return Err(invalid("source deployments disagree on engram semantics"));
    }
    for (canonical, source) in canonical.tables.iter().zip(&source.tables) {
        let (Some(canonical_hash), Some(source_hash)) = (&canonical.hash, &source.hash) else {
            return Err(invalid("source deployments disagree on engram semantics"));
        };
        if canonical.layer != source.layer
            || canonical.rows != source.rows
            || canonical.embedding_width != source.embedding_width
            || canonical.scale_block != source.scale_block
            || canonical.encoding != source.encoding
            || canonical.global_scale != source.global_scale
            || canonical_hash.method != source_hash.method
            || canonical_hash.orders != source_hash.orders
            || canonical_hash.multipliers != source_hash.multipliers
            || canonical_hash.primes != source_hash.primes
        {
            return Err(invalid("source deployments disagree on engram semantics"));
        }
        if canonical.shards.is_empty() && source.shards.is_empty() && canonical != source {
            return Err(invalid(
                "source deployments disagree on shared engram planes",
            ));
        }
    }
    Ok(())
}

#[allow(deprecated)]
fn deployment_preparation_compatible(
    a: &pwire::DeploymentBody,
    b: &pwire::DeploymentBody,
) -> Result<bool> {
    let a = resolve_preparation(a.preparation.as_ref(), a.rebuild.as_ref())?;
    let b = resolve_preparation(b.preparation.as_ref(), b.rebuild.as_ref())?;
    Ok(compatible_for_combine(a.as_deref(), b.as_deref()))
}

fn format_divergence_entries(per_dep_rank: &BTreeMap<(String, u32), String>) -> Vec<(String, String)> {
    let mut by_dep: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for ((dep_id, _), value) in per_dep_rank {
        by_dep
            .entry(dep_id.as_str())
            .or_default()
            .insert(value.as_str());
    }
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for ((dep_id, rank), value) in per_dep_rank {
        let label = if by_dep[dep_id.as_str()].len() >= 2 {
            format!("{dep_id}:rank-{rank}")
        } else {
            dep_id.clone()
        };
        pairs.insert((label, value.clone()));
    }
    pairs.into_iter().collect()
}

fn non_atom_path_priority(relative: &str) -> (u8, usize, String) {
    let tier = if relative.starts_with("weights/shared/") {
        0
    } else if relative.starts_with("weights/shard-") {
        1
    } else if relative.starts_with("weights/")
        && !relative.starts_with("weights/tp")
        && !relative.starts_with("weights/tuned/")
        && !relative.starts_with("weights/atoms/")
    {
        2
    } else if relative.starts_with("weights/tp") {
        3
    } else if relative.starts_with("deployments/") {
        4
    } else {
        5
    };
    (tier, relative.len(), relative.to_string())
}

fn normalized_companion_relative(
    location: &pwire::PayloadLocation,
    id: PayloadId,
) -> String {
    let candidate = container::normalized_payload_companion(&location.file, &location.tensor, id);
    if candidate != "model.safetensors"
        && schema::location_path(&candidate).is_ok()
        && container::validate_relative_path(&candidate).is_ok()
    {
        candidate
    } else {
        format!("weights/assembled/{}.safetensors", id.to_hex())
    }
}

fn engram_payload_uses(engram: &pwire::Engram) -> Result<Vec<(PayloadId, pwire::PayloadRole)>> {
    let mut uses = Vec::new();
    for table in &engram.tables {
        let has_scales = schema::engram_encoding_has_scales(table.encoding)?;
        let mut push_use = |use_: Option<&pwire::PayloadUse>| -> Result<()> {
            if let Some(use_) = use_
                && let Some(slice) = &use_.slice
            {
                let id = payload_id_from_bytes(&slice.payload_id)?;
                let role = schema::role_of(use_)?;
                uses.push((id, role));
            }
            Ok(())
        };
        if table.shards.is_empty() {
            push_use(table.weights.as_ref())?;
            if has_scales {
                push_use(table.scales.as_ref())?;
            }
        } else {
            for shard in &table.shards {
                push_use(shard.weights.as_ref())?;
                if has_scales {
                    push_use(shard.scales.as_ref())?;
                }
            }
        }
    }
    Ok(uses)
}

fn validate_atom_record(
    atom: &LcmAtomRecord,
    catalog: &Catalog,
    locations: &BTreeMap<PayloadId, pwire::PayloadLocation>,
) -> Result<PayloadId> {
    let id = PayloadId::parse(&atom.payload_id_hex)?;
    if atom.outer_rows == 0 || atom.inner_count == 0 || atom.atom_row_bytes == 0 {
        return Err(invalid(format!(
            "LCM atom {:?} has zero dimension or row size",
            atom.view_name
        )));
    }
    let expected = atom
        .outer_rows
        .checked_mul(atom.inner_count)
        .and_then(|n| n.checked_mul(atom.atom_row_bytes))
        .ok_or_else(|| invalid(format!("LCM atom {:?} byte length overflow", atom.view_name)))?;
    if expected != atom.nbytes {
        return Err(invalid(format!(
            "LCM atom {:?} nbytes {} differs from geometry product {expected}",
            atom.view_name, atom.nbytes
        )));
    }
    if !locations.contains_key(&id) {
        return Err(invalid(format!(
            "LCM atom {:?} payload {id} has no location in its source core",
            atom.view_name
        )));
    }
    let signed_len = catalog.length(id.as_bytes())?;
    if signed_len != atom.nbytes {
        return Err(invalid(format!(
            "LCM atom {:?} length {} differs from signed descriptor length {signed_len}",
            atom.view_name, atom.nbytes
        )));
    }
    Ok(id)
}

fn write_packed_group(
    staging_groups: &Path,
    group_ordinal: usize,
    atoms: &[(PayloadId, usize, pwire::PayloadLocation, u64)],
    sources: &[OpenedSource],
    relative: String,
) -> Result<(PackedGroup, Vec<(PayloadId, u64, u64)>)> {
    let total_bytes: u64 = atoms.iter().try_fold(0u64, |sum, (_, _, _, len)| {
        sum.checked_add(*len)
            .ok_or_else(|| invalid("packed LCM group length overflow"))
    })?;
    if total_bytes == 0 {
        return Err(invalid("packed LCM group cannot be empty"));
    }

    let path = staging_groups.join(format!("packed-group-{group_ordinal:06}.safetensors"));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let mut buffered = BufWriter::with_capacity(4 << 20, file);

    let mut placements = Vec::with_capacity(atoms.len());
    let mut cursor = 0u64;
    for (id, _, _, len) in atoms {
        placements.push((*id, cursor, *len));
        cursor += *len;
    }

    let mut group_hasher = Sha256Context::new(&SHA256);
    let mut atom_idx = 0usize;
    let mut atom_offset = 0u64;
    let mut current_slice: Option<Slice> = None;
    let mut current_atom_hasher: Option<Sha256Context> = None;

    {
        let mut writer = Writer::new(&mut buffered, PAYLOAD_FORMAT)?;
        let reader_fn = |_: u64, buf: &mut [u8]| -> helios_core::Result<()> {
            let mut filled = 0usize;
            while filled < buf.len() {
                let Some((expected_id, source_index, location, atom_len)) = atoms.get(atom_idx)
                else {
                    return Err("packed LCM group stream exceeded planned atom length".into());
                };
                let (expected_id, source_index, atom_len) =
                    (*expected_id, *source_index, *atom_len);
                if current_slice.is_none() {
                    let slice =
                        open_source_slice(&sources[source_index].metadata, location, atom_len)
                            .map_err(|err| helios_core::Error::from(err.to_string()))?;
                    current_slice = Some(slice);
                    current_atom_hasher = Some(Sha256Context::new(&SHA256));
                }
                let remaining = atom_len - atom_offset;
                let count = remaining.min((buf.len() - filled) as u64) as usize;
                current_slice
                    .as_ref()
                    .expect("slice initialized")
                    .read_at(atom_offset, &mut buf[filled..filled + count])?;
                current_atom_hasher
                    .as_mut()
                    .expect("atom hasher initialized")
                    .update(&buf[filled..filled + count]);
                group_hasher.update(&buf[filled..filled + count]);
                filled += count;
                atom_offset += count as u64;
                if atom_offset == atom_len {
                    let actual_id = PayloadId::from_digest(
                        current_atom_hasher
                            .take()
                            .expect("atom hasher initialized")
                            .finish(),
                    );
                    if actual_id != expected_id {
                        return Err(format!(
                            "source atom payload {expected_id} failed SHA-256 verification (got {actual_id})"
                        )
                        .into());
                    }
                    current_slice = None;
                    atom_offset = 0;
                    atom_idx += 1;
                }
            }
            Ok(())
        };
        writer.add(
            COMPANION_TENSOR,
            total_bytes,
            Source::Reader(Box::new(reader_fn)),
        )?;
        writer.finish()?;
    }

    if atom_idx != atoms.len() || atom_offset != 0 {
        return Err(invalid("packed LCM group did not consume all planned atoms"));
    }
    let file = buffered.into_inner().map_err(|err| err.into_error())?;
    file.sync_all()?;
    drop(file);

    let group_id = PayloadId::from_digest(group_hasher.finish());
    let offset = {
        let container = Container::open(&path)?;
        if container.format() != PAYLOAD_FORMAT {
            return Err(invalid("packed LCM group companion has invalid format"));
        }
        let slice = container.tensor(COMPANION_TENSOR)?;
        if slice.len() != total_bytes {
            return Err(invalid("packed LCM group companion length mismatch"));
        }
        slice.offset()
    };
    Ok((
        PackedGroup {
            id: group_id,
            nbytes: total_bytes,
            relative,
            source: PayloadSource::from_path(path, offset, total_bytes),
        },
        placements,
    ))
}

fn rewrite_rank_body(
    rank: &pwire::RankBody,
    atoms: &[LcmAtomRecord],
    atom_placement: &BTreeMap<PayloadId, (PayloadId, u64, u64)>,
) -> Result<pwire::RankBody> {
    let mut body = rank.clone();
    if atoms.is_empty() {
        return Ok(body);
    }
    body.prepared_weights = None;
    body.compressed_prepared_weights = None;

    // Build per-atom matchers so every sidecar record binds 1-to-1 against an
    // authenticated initializer or strided initializer in `rank`.
    let mut expected_plain: Vec<(pwire::Initializer, pwire::Initializer, bool)> = Vec::new();
    let mut expected_strided: Vec<(pwire::StridedInitializer, pwire::StridedInitializer, bool)> =
        Vec::new();
    for atom in atoms {
        let atom_id = PayloadId::parse(&atom.payload_id_hex)?;
        let &(group_id, offset_in_group, placed_nbytes) =
            atom_placement.get(&atom_id).ok_or_else(|| {
                invalid(format!(
                    "LCM atom {:?} ({atom_id}) is missing from packed group table",
                    atom.view_name
                ))
            })?;
        if placed_nbytes != atom.nbytes {
            return Err(invalid(format!(
                "LCM atom {:?} packed length {placed_nbytes} differs from declared length {}",
                atom.view_name, atom.nbytes
            )));
        }
        match (
            atom_initializer_binding(atom, atom_id, 0)?,
            atom_initializer_binding(atom, group_id, offset_in_group)?,
        ) {
            (AtomInitBinding::Plain(old_init), AtomInitBinding::Plain(new_init)) => {
                expected_plain.push((old_init, new_init, false));
            }
            (AtomInitBinding::Strided(old_strided), AtomInitBinding::Strided(new_strided)) => {
                expected_strided.push((old_strided, new_strided, false));
            }
            _ => unreachable!("atom contiguity depends only on atom geometry"),
        }
    }

    let mut rewritten_plain = Vec::with_capacity(body.initializers.len());
    for init in body.initializers {
        if let Some((_, replacement, matched)) = expected_plain
            .iter_mut()
            .find(|(expected, _, matched)| !*matched && *expected == init)
        {
            *matched = true;
            rewritten_plain.push(replacement.clone());
        } else {
            rewritten_plain.push(init);
        }
    }

    let mut rewritten_strided = Vec::with_capacity(body.strided_initializers.len());
    for strided in body.strided_initializers {
        if let Some((_, replacement, matched)) = expected_strided
            .iter_mut()
            .find(|(expected, _, matched)| !*matched && *expected == strided)
        {
            *matched = true;
            rewritten_strided.push(replacement.clone());
        } else {
            rewritten_strided.push(strided);
        }
    }

    if expected_plain.iter().any(|(_, _, matched)| !*matched)
        || expected_strided.iter().any(|(_, _, matched)| !*matched)
    {
        return Err(invalid(format!(
            "LCM atom manifest for deployment {:?} rank {} disagrees with signed rank initializers",
            rank.deployment_id, rank.rank
        )));
    }

    rewritten_plain.sort_by(|left, right| {
        left.allocation
            .cmp(&right.allocation)
            .then_with(|| left.destination_offset.cmp(&right.destination_offset))
    });
    payload_export::coalesce_initializers(&mut rewritten_plain)?;
    body.initializers = rewritten_plain;
    body.strided_initializers = rewritten_strided;
    Ok(body)
}

fn collect_rank_non_exec_payloads(
    body: &pwire::RankBody,
) -> Result<BTreeMap<PayloadId, pwire::PayloadRole>> {
    let mut roles: BTreeMap<PayloadId, pwire::PayloadRole> = BTreeMap::new();
    body.try_visit_payload_uses(|use_| -> Result<()> {
        match use_ {
            RankPayloadUse::Initializer(_, Some(u))
            | RankPayloadUse::StridedInitializer(_, Some(u))
            | RankPayloadUse::ModuleGlobal(_, Some(u))
            | RankPayloadUse::ExternalExtentDirectory(_, Some(u))
            | RankPayloadUse::ExternalExtentSegment(_, u) => {
                let slice = u
                    .slice
                    .as_ref()
                    .ok_or_else(|| invalid("payload consumer has no source slice"))?;
                let id = payload_id_from_bytes(&slice.payload_id)?;
                let role = schema::role_of(u)?;
                roles.entry(id).or_insert(role);
            }
            RankPayloadUse::Initializer(_, None)
            | RankPayloadUse::StridedInitializer(_, None)
            | RankPayloadUse::ModuleGlobal(_, None)
            | RankPayloadUse::ExternalExtentDirectory(_, None) => {
                return Err(invalid("payload consumer has no source slice"));
            }
            RankPayloadUse::ExecutableResource(..) => {}
        }
        Ok(())
    })?;
    Ok(roles)
}

fn unique_fallback_path(
    used_paths: &mut BTreeSet<String>,
    reserved_group_paths: &BTreeSet<String>,
    preferred: &str,
    deployment_id: &str,
    rank_label: &str,
) -> String {
    if !reserved_group_paths.contains(preferred) && used_paths.insert(preferred.to_string()) {
        return preferred.to_string();
    }
    let stem = preferred.trim_start_matches("weights/");
    for index in 0u32.. {
        let candidate = format!("weights/scoped/{deployment_id}/{rank_label}/{index}-{stem}");
        if !reserved_group_paths.contains(&candidate) && used_paths.insert(candidate.clone()) {
            return candidate;
        }
    }
    unreachable!("unbounded scoped path search")
}

fn unique_dedup_placeholder(
    used_paths: &mut BTreeSet<String>,
    reserved_group_paths: &BTreeSet<String>,
    dep_idx: usize,
    rank_label: &str,
    seq: &mut u64,
) -> String {
    loop {
        let current = *seq;
        *seq += 1;
        let candidate = format!("weights/dedup/d{dep_idx}-{rank_label}-{current}.safetensors");
        if !reserved_group_paths.contains(&candidate) && used_paths.insert(candidate.clone()) {
            return candidate;
        }
    }
}

/// Assemble independently prepared directory cores into one signed
/// multi-deployment directory core by packing shared and shard LCM atoms into
/// `<= 512 MiB` group companions without emitting `flare.derivations`.
pub(crate) fn assemble_lcm_deployments(
    request: &LcmAssembleRequest<'_>,
) -> Result<LcmAssembleReport> {
    assemble_lcm_deployments_excluding(request, &[])
}

pub(crate) fn assemble_lcm_deployments_excluding(
    request: &LcmAssembleRequest<'_>,
    exclude_deployments: &[(usize, String)],
) -> Result<LcmAssembleReport> {
    assemble_lcm_deployments_with_options(request, PACKED_GROUP_TARGET_BYTES, exclude_deployments)
}

fn assemble_lcm_deployments_with_target(
    request: &LcmAssembleRequest<'_>,
    packed_group_target_bytes: u64,
) -> Result<LcmAssembleReport> {
    assemble_lcm_deployments_with_options(request, packed_group_target_bytes, &[])
}

fn assemble_lcm_deployments_with_options(
    request: &LcmAssembleRequest<'_>,
    packed_group_target_bytes: u64,
    exclude_deployments: &[(usize, String)],
) -> Result<LcmAssembleReport> {
    if packed_group_target_bytes == 0 {
        return Err(invalid("packed group target bytes must be positive"));
    }
    if request.sources.is_empty() {
        return Err(invalid(
            "LCM deployment assembly requires at least one source core",
        ));
    }
    if request.output.exists() {
        return Err(invalid(format!(
            "destination exists: {}",
            request.output.display()
        )));
    }

    let mut matched_exclusions: BTreeSet<(usize, String)> = BTreeSet::new();
    let mut sources = Vec::with_capacity(request.sources.len());
    for (source_idx, source_path) in request.sources.iter().enumerate() {
        if conversion::form(source_path)? != Some(Form::Directory) {
            return Err(invalid(format!(
                "LCM assembly source {} must be a directory core",
                source_path.display()
            )));
        }
        let source_dir = if source_path.is_dir() {
            source_path.as_path()
        } else {
            source_path.parent().unwrap_or(Path::new("."))
        };
        let metadata = Metadata::open(source_path)?;
        let envelope = protection::envelope(&metadata.envelope)?;
        if envelope.deployments.is_empty() {
            return Err(invalid("source core has no prepared deployment"));
        }
        let mut locations = BTreeMap::new();
        for loc in &metadata.locations.locations {
            let id = payload_id_from_bytes(&loc.payload_id)?;
            locations.insert(id, loc.clone());
        }
        let mut core: Option<pwire::CoreBody> = None;
        let mut catalog = Catalog::new();
        let mut deployments = Vec::with_capacity(envelope.deployments.len());
        let single_deployment = envelope.deployments.len() == 1;
        for dep_idx in 0..envelope.deployments.len() {
            let verified = protection::verify_metadata(
                &metadata,
                request.publishers,
                Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )?;
            if core.is_none() {
                core = Some(verified.core().clone());
                catalog.insert_all(&verified.core().payloads)?;
            }
            let body = verified
                .deployment()
                .cloned()
                .ok_or_else(|| invalid("source core has no prepared deployment"))?;
            if exclude_deployments
                .iter()
                .any(|(idx, id)| *idx == source_idx && id == &body.deployment_id)
            {
                matched_exclusions.insert((source_idx, body.deployment_id));
                continue;
            }
            catalog.insert_all(&body.payloads)?;
            let mut ranks = verified.ranks().to_vec();
            ranks.sort_by_key(|rank| rank.rank);
            for rank in &ranks {
                catalog.insert_all(&rank.payloads)?;
            }
            let mut atom_manifests = Vec::with_capacity(ranks.len());
            for rank in &ranks {
                let atoms = if single_deployment {
                    read_rank_manifest(source_dir, rank.rank)?
                        .map(|manifest| manifest.atoms)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                for atom in &atoms {
                    validate_atom_record(atom, &catalog, &locations)?;
                }
                atom_manifests.push(atoms);
            }
            let authorized = verified.authorize(request.accepted)?;
            deployments.push(SourceDeployment {
                body,
                ranks,
                authorized,
                atom_manifests,
            });
        }
        sources.push(OpenedSource {
            metadata,
            core: core.ok_or_else(|| invalid("source core has no body"))?,
            catalog,
            locations,
            deployments,
        });
    }

    for (src_idx, dep_id) in exclude_deployments {
        if !matched_exclusions.contains(&(*src_idx, dep_id.clone())) {
            return Err(invalid(format!(
                "excluded deployment ({src_idx}, {dep_id:?}) was not found in source cores"
            )));
        }
    }

    // Order deployments canonically and verify cross-deployment compatibility.
    struct DeploymentEntry {
        source_idx: usize,
        dep_idx: usize,
        tp: u32,
        has_external_extents: bool,
        has_async_transfers: bool,
        has_device_pool: bool,
        deployment_id: String,
    }
    let mut deployment_ids = BTreeSet::new();
    let mut entries: Vec<DeploymentEntry> = Vec::new();
    for (source_idx, source) in sources.iter().enumerate() {
        for (dep_idx, deployment) in source.deployments.iter().enumerate() {
            if !deployment_ids.insert(deployment.body.deployment_id.clone()) {
                return Err(invalid(format!(
                    "source cores repeat deployment id {:?}",
                    deployment.body.deployment_id
                )));
            }
            let tp = schema::effective_tensor_parallel(&deployment.body)
                .ok_or_else(|| invalid("source deployment has no tensor-parallel size"))?;
            let has_device_pool = deployment.ranks.iter().any(|r| {
                r.allocations.iter().any(|a| {
                    a.sizing
                        .as_ref()
                        .is_some_and(|s| s.capacity == runtime::Capacity::DevicePool as i32)
                })
            });
            let has_async_transfers = deployment.ranks.iter().any(|r| {
                r.execution
                    .as_ref()
                    .is_some_and(|e| !e.async_transfers.is_empty())
            });
            let has_external_extents = deployment.ranks.iter().any(|r| {
                !r.external_extents.is_empty()
                    || r.execution
                        .as_ref()
                        .is_some_and(|e| e.async_transfers.iter().any(|c| !c.extents.is_empty()))
            });
            entries.push(DeploymentEntry {
                source_idx,
                dep_idx,
                tp,
                has_external_extents,
                has_async_transfers,
                has_device_pool,
                deployment_id: deployment.body.deployment_id.clone(),
            });
        }
    }
    if entries.is_empty() {
        return Err(invalid(
            "LCM deployment assembly has no remaining deployments after exclusions",
        ));
    }
    entries.sort_by(|left, right| {
        (
            left.tp,
            left.has_external_extents,
            left.has_async_transfers,
            left.has_device_pool,
            left.deployment_id.as_str(),
        )
            .cmp(&(
                right.tp,
                right.has_external_extents,
                right.has_async_transfers,
                right.has_device_pool,
                right.deployment_id.as_str(),
            ))
    });

    let canonical_source = &sources[entries[0].source_idx];
    let canonical_deployment = &canonical_source.deployments[entries[0].dep_idx];
    for source in &sources {
        if source.core.model_identity != canonical_source.core.model_identity
            || source.core.hardware_identity != canonical_source.core.hardware_identity
            || source.core.publisher != canonical_source.core.publisher
            || source.core.frontend != canonical_source.core.frontend
            || source.core.sampling_defaults != canonical_source.core.sampling_defaults
            || source.core.assets != canonical_source.core.assets
        {
            return Err(invalid(
                "source cores do not describe the same prepared model",
            ));
        }
        for deployment in &source.deployments {
            if !deployment_preparation_compatible(&deployment.body, &canonical_deployment.body)? {
                return Err(invalid(
                    "source deployments disagree on checkpoint or preparation semantics",
                ));
            }
            engram_semantics_compatible(
                canonical_deployment.body.engram.as_ref(),
                deployment.body.engram.as_ref(),
            )?;
        }
    }

    // Automatic schema and content divergence detection across all atom records.
    // Within one (deployment, rank), multiple atoms sharing (view_name, shard_index)
    // are paired by destination_offset ordinal so split projections under one view
    // compare against their matching counterpart rather than against each other.
    let mut view_schemas: BTreeMap<String, BTreeMap<(String, u32), BTreeSet<ViewBucketSchema>>> =
        BTreeMap::new();
    for entry in &entries {
        let deployment = &sources[entry.source_idx].deployments[entry.dep_idx];
        let dep_id = &deployment.body.deployment_id;
        for (rank, atoms) in deployment.ranks.iter().zip(&deployment.atom_manifests) {
            for atom in atoms {
                view_schemas
                    .entry(atom.view_name.clone())
                    .or_default()
                    .entry((dep_id.clone(), rank.rank))
                    .or_default()
                    .insert(ViewBucketSchema::from_atom(atom));
            }
        }
    }

    let mut schema_diverged_views: BTreeSet<String> = BTreeSet::new();
    let mut divergences: Vec<DivergenceReport> = Vec::new();
    for (view_name, per_dep_rank) in &view_schemas {
        let distinct_schemas: BTreeSet<ViewBucketSchema> = per_dep_rank
            .values()
            .flat_map(|schemas| schemas.iter().copied())
            .collect();
        if distinct_schemas.len() >= 2 {
            schema_diverged_views.insert(view_name.clone());
            let formatted: BTreeMap<(String, u32), String> = per_dep_rank
                .iter()
                .map(|(dep_rank, schemas)| {
                    let labels: Vec<String> = schemas.iter().map(|s| s.label()).collect();
                    (dep_rank.clone(), labels.join("+"))
                })
                .collect();
            divergences.push(DivergenceReport {
                view_name: view_name.clone(),
                shard_index: None,
                ordinal: None,
                distinct_hashes: format_divergence_entries(&formatted),
            });
        }
    }

    type DivKey = (String, Option<u32>, usize);
    let mut observations: BTreeMap<DivKey, BTreeMap<(String, u32), String>> = BTreeMap::new();
    let mut max_ordinals: BTreeMap<(String, Option<u32>), usize> = BTreeMap::new();
    let mut record_ordinals: BTreeMap<(usize, usize, usize, usize), DivKey> = BTreeMap::new();

    for entry in &entries {
        let deployment = &sources[entry.source_idx].deployments[entry.dep_idx];
        let dep_id = deployment.body.deployment_id.clone();
        for (rank_pos, (rank, atoms)) in deployment
            .ranks
            .iter()
            .zip(&deployment.atom_manifests)
            .enumerate()
        {
            let mut per_key_indices: BTreeMap<(String, Option<u32>), Vec<(u64, usize)>> =
                BTreeMap::new();
            for (atom_pos, atom) in atoms.iter().enumerate() {
                if schema_diverged_views.contains(&atom.view_name) {
                    continue;
                }
                let shard_opt = match atom.bucket {
                    LcmBucket::Shared => None,
                    LcmBucket::Shard(m) => Some(m),
                    LcmBucket::Opaque => continue,
                };
                per_key_indices
                    .entry((atom.view_name.clone(), shard_opt))
                    .or_default()
                    .push((atom.destination_offset, atom_pos));
            }
            for ((view_name, shard_opt), mut offsets) in per_key_indices {
                offsets.sort_unstable();
                let last_ordinal = offsets.len().saturating_sub(1);
                let max_entry = max_ordinals
                    .entry((view_name.clone(), shard_opt))
                    .or_insert(0);
                *max_entry = (*max_entry).max(last_ordinal);
                for (ordinal, (_, atom_pos)) in offsets.into_iter().enumerate() {
                    let key = (view_name.clone(), shard_opt, ordinal);
                    let hex = atoms[atom_pos].payload_id_hex.clone();
                    observations
                        .entry(key.clone())
                        .or_default()
                        .insert((dep_id.clone(), rank.rank), hex);
                    record_ordinals.insert(
                        (entry.source_idx, entry.dep_idx, rank_pos, atom_pos),
                        key,
                    );
                }
            }
        }
    }

    let mut diverged_keys: BTreeSet<DivKey> = BTreeSet::new();
    for (key, per_dep_rank) in &observations {
        let distinct_values: BTreeSet<&str> = per_dep_rank.values().map(String::as_str).collect();
        if distinct_values.len() >= 2 {
            diverged_keys.insert(key.clone());
            let truncated: BTreeMap<(String, u32), String> = per_dep_rank
                .iter()
                .map(|(dep_rank, hex)| (dep_rank.clone(), hex[..16.min(hex.len())].to_string()))
                .collect();
            let multi_ordinal = max_ordinals
                .get(&(key.0.clone(), key.1))
                .copied()
                .unwrap_or(0)
                > 0;
            divergences.push(DivergenceReport {
                view_name: key.0.clone(),
                shard_index: key.1,
                ordinal: (key.2 > 0 || multi_ordinal).then_some(key.2),
                distinct_hashes: format_divergence_entries(&truncated),
            });
        }
    }

    if request.fail_on_divergence && !divergences.is_empty() {
        let preview: Vec<String> = divergences
            .iter()
            .take(8)
            .map(|report| {
                let hashes: Vec<String> = report
                    .distinct_hashes
                    .iter()
                    .map(|(dep, hash)| format!("{dep}={hash}"))
                    .collect();
                let ord_suffix = report
                    .ordinal
                    .map(|ord| format!("#{ord}"))
                    .unwrap_or_default();
                match report.shard_index {
                    Some(shard) => format!(
                        "{}[shard-{shard:02}]{ord_suffix} ({})",
                        report.view_name,
                        hashes.join(", ")
                    ),
                    None => format!(
                        "{}{ord_suffix} ({})",
                        report.view_name,
                        hashes.join(", ")
                    ),
                }
            })
            .collect();
        return Err(invalid(format!(
            "LCM weight divergence detected across {} view(s): {}",
            divergences.len(),
            preview.join("; ")
        )));
    }

    // Summarize every unique atom PayloadId across all deployments and classify into buckets.
    // Non-diverged Shared and Shard usages are tracked independently of any unrelated diverged
    // view that happens to produce identical bytes (such as all-zero tensors).
    let total_deployments = entries.len();
    let mut atom_usages: BTreeMap<PayloadId, AtomUsageSummary> = BTreeMap::new();
    for entry in &entries {
        let source = &sources[entry.source_idx];
        let deployment = &source.deployments[entry.dep_idx];
        let dep_id = &deployment.body.deployment_id;
        for (rank_pos, (rank, atoms)) in deployment
            .ranks
            .iter()
            .zip(&deployment.atom_manifests)
            .enumerate()
        {
            for (atom_pos, atom) in atoms.iter().enumerate() {
                let id = PayloadId::parse(&atom.payload_id_hex)?;
                let is_diverged = schema_diverged_views.contains(&atom.view_name)
                    || record_ordinals
                        .get(&(entry.source_idx, entry.dep_idx, rank_pos, atom_pos))
                        .is_some_and(|key| diverged_keys.contains(key));
                let sort_key = (
                    atom.view_group.clone(),
                    atom.view_name.clone(),
                    atom.payload_id_hex.clone(),
                );
                let location = source.locations[&id].clone();
                let summary = match atom_usages.entry(id) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(AtomUsageSummary {
                            tp_ranks: BTreeSet::new(),
                            non_diverged_shared_deployments: BTreeSet::new(),
                            non_diverged_shard_deployments: BTreeMap::new(),
                            non_diverged_shard_tp_ranks: BTreeMap::new(),
                            sort_key,
                            nbytes: atom.nbytes,
                            source_index: entry.source_idx,
                            location,
                        })
                    }
                    std::collections::btree_map::Entry::Occupied(slot) => {
                        let summary = slot.into_mut();
                        if summary.nbytes != atom.nbytes {
                            return Err(invalid(format!(
                                "conflicting byte lengths for atom payload {id}"
                            )));
                        }
                        if sort_key < summary.sort_key {
                            summary.sort_key = sort_key;
                        }
                        summary
                    }
                };
                summary.tp_ranks.insert((entry.tp, rank.rank));
                if !is_diverged {
                    match atom.bucket {
                        LcmBucket::Shared => {
                            summary
                                .non_diverged_shared_deployments
                                .insert(dep_id.clone());
                        }
                        LcmBucket::Shard(shard) => {
                            summary
                                .non_diverged_shard_deployments
                                .entry(shard)
                                .or_default()
                                .insert(dep_id.clone());
                            summary
                                .non_diverged_shard_tp_ranks
                                .entry(shard)
                                .or_default()
                                .insert((entry.tp, rank.rank));
                        }
                        LcmBucket::Opaque => {}
                    }
                }
            }
        }
    }

    let mut bucket_atoms: BTreeMap<BucketClass, Vec<(PayloadId, AtomUsageSummary)>> =
        BTreeMap::new();
    for (id, summary) in atom_usages {
        let has_shared = !summary.non_diverged_shared_deployments.is_empty()
            && (summary.non_diverged_shared_deployments.len() >= 2
                || summary.non_diverged_shared_deployments.len() == total_deployments);
        let qualifying_shards: Vec<u32> = summary
            .non_diverged_shard_deployments
            .iter()
            .filter(|(_, deps)| deps.len() >= 2 || deps.len() == total_deployments)
            .map(|(&shard, _)| shard)
            .collect();
        let class = if has_shared {
            BucketClass::Shared
        } else if !qualifying_shards.is_empty() {
            if qualifying_shards.len() == 1 {
                let shard = qualifying_shards[0];
                let shard_ranks = &summary.non_diverged_shard_tp_ranks[&shard];
                if summary.tp_ranks.is_subset(shard_ranks) {
                    BucketClass::Shard(shard)
                } else {
                    BucketClass::Shared
                }
            } else {
                BucketClass::Shared
            }
        } else {
            let distinct_tps: BTreeSet<u32> =
                summary.tp_ranks.iter().map(|&(tp, _)| tp).collect();
            if distinct_tps.len() >= 2 {
                BucketClass::Shared
            } else if summary.tp_ranks.len() >= 2 {
                let &(tp, _) = summary
                    .tp_ranks
                    .iter()
                    .next()
                    .expect("atom has at least one consumer");
                BucketClass::PerTpShared { tp }
            } else {
                let &(tp, rank) = summary
                    .tp_ranks
                    .iter()
                    .next()
                    .expect("atom has at least one consumer");
                BucketClass::PerTp { tp, rank }
            }
        };
        bucket_atoms.entry(class).or_default().push((id, summary));
    }

    let output_parent = request
        .output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(output_parent)?;
    let staging_root = tempfile::Builder::new()
        .prefix(".flare-lcm-assemble-")
        .tempdir_in(output_parent)?;
    let staging_groups = staging_root.path().join("groups");
    let staging_resources = staging_root.path().join("resources");
    let staging_core = staging_root.path().join("core");
    fs::create_dir_all(&staging_groups)?;
    fs::create_dir_all(&staging_resources)?;
    fs::create_dir_all(&staging_core)?;

    // Pack each bucket into <= 512 MiB companion groups.
    let mut packed_groups: BTreeMap<PayloadId, PackedGroup> = BTreeMap::new();
    let mut reserved_group_paths: BTreeSet<String> = BTreeSet::new();
    let mut atom_placement: BTreeMap<PayloadId, (PayloadId, u64, u64)> = BTreeMap::new();
    let mut group_ordinal = 0usize;

    for (bucket_class, mut atoms) in bucket_atoms {
        atoms.sort_by(|(_, left), (_, right)| left.sort_key.cmp(&right.sort_key));
        let prefix = bucket_class.prefix();
        let mut batch: Vec<(PayloadId, usize, pwire::PayloadLocation, u64)> = Vec::new();
        let mut batch_bytes = 0u64;
        let mut bucket_group_idx = 0usize;

        let mut flush_batch = |batch: &mut Vec<(PayloadId, usize, pwire::PayloadLocation, u64)>,
                               batch_bytes: &mut u64,
                               bucket_group_idx: &mut usize|
         -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            let relative = format!("{prefix}/group-{:03}.safetensors", *bucket_group_idx);
            *bucket_group_idx += 1;
            let (group, placements) = write_packed_group(
                &staging_groups,
                group_ordinal,
                batch,
                &sources,
                relative.clone(),
            )?;
            group_ordinal += 1;
            let group_id = group.id;
            for (atom_id, offset_in_group, nbytes) in placements {
                atom_placement.insert(atom_id, (group_id, offset_in_group, nbytes));
            }
            if let std::collections::btree_map::Entry::Vacant(slot) = packed_groups.entry(group_id)
            {
                reserved_group_paths.insert(relative);
                slot.insert(group);
            }
            batch.clear();
            *batch_bytes = 0;
            Ok(())
        };

        for (id, summary) in atoms {
            if !batch.is_empty()
                && batch_bytes.saturating_add(summary.nbytes) > packed_group_target_bytes
            {
                flush_batch(&mut batch, &mut batch_bytes, &mut bucket_group_idx)?;
            }
            batch.push((id, summary.source_index, summary.location, summary.nbytes));
            batch_bytes = batch_bytes.saturating_add(summary.nbytes);
        }
        flush_batch(&mut batch, &mut batch_bytes, &mut bucket_group_idx)?;
    }

    // Rewrite every RankBody, validate via schema::validate_rank, and collect
    // best preferred paths for preserved non-atom companion payloads.
    let mut rewritten_deployments: Vec<(usize, usize, Vec<pwire::RankBody>)> =
        Vec::with_capacity(entries.len());
    let mut non_atom_candidates: BTreeMap<PayloadId, NonAtomCandidate> = BTreeMap::new();
    let mut core_catalog = Catalog::new();
    core_catalog.insert_all(&canonical_source.core.payloads)?;

    for entry in &entries {
        let source_idx = entry.source_idx;
        let dep_idx = entry.dep_idx;
        let source = &sources[source_idx];
        let deployment = &source.deployments[dep_idx];
        let ranks_count =
            u32::try_from(deployment.ranks.len()).map_err(|_| invalid("too many ranks"))?;
        let mut rewritten_ranks = Vec::with_capacity(deployment.ranks.len());
        let mut check_catalog = core_catalog.clone();
        let mut check_resource_ids = BTreeSet::new();

        for (rank, atoms) in deployment.ranks.iter().zip(&deployment.atom_manifests) {
            let mut body = rewrite_rank_body(rank, atoms, &atom_placement)?;

            // Rebuild RankBody.payloads accurately from all referenced PayloadIds.
            let mut rank_payload_ids: BTreeSet<PayloadId> = BTreeSet::new();
            body.try_visit_payload_uses(|use_| -> Result<()> {
                if let Some(slice) = use_.slice() {
                    rank_payload_ids.insert(payload_id_from_bytes(&slice.payload_id)?);
                }
                Ok(())
            })?;
            body.payloads.clear();
            for id in &rank_payload_ids {
                let nbytes = if let Some(group) = packed_groups.get(id) {
                    group.nbytes
                } else {
                    source.catalog.length(id.as_bytes())?
                };
                body.payloads.push(pwire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes,
                });
            }
            schema::validate_rank(&body, ranks_count, &mut check_catalog, &mut check_resource_ids)?;

            // Collect non-atom companion candidates with preferred shorter/shared paths.
            for id in collect_rank_non_exec_payloads(&body)?.into_keys() {
                if packed_groups.contains_key(&id) {
                    continue;
                }
                let location = source.locations.get(&id).ok_or_else(|| {
                    invalid(format!(
                        "preserved payload {id} has no location in its source core"
                    ))
                })?;
                let nbytes = source.catalog.length(id.as_bytes())?;
                let relative = normalized_companion_relative(location, id);
                let candidate = NonAtomCandidate {
                    priority: non_atom_path_priority(&relative),
                    relative,
                    source_index: source_idx,
                    location: location.clone(),
                    nbytes,
                };
                match non_atom_candidates.entry(id) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(candidate);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        if slot.get().nbytes != nbytes {
                            return Err(invalid(format!(
                                "conflicting byte lengths for preserved payload {id}"
                            )));
                        }
                        if candidate.priority < slot.get().priority {
                            slot.insert(candidate);
                        }
                    }
                }
            }
            rewritten_ranks.push(body);
        }

        if let Some(engram) = &deployment.body.engram {
            for (id, _) in engram_payload_uses(engram)? {
                if packed_groups.contains_key(&id) {
                    continue;
                }
                let location = source.locations.get(&id).ok_or_else(|| {
                    invalid(format!(
                        "engram payload {id} has no location in its source core"
                    ))
                })?;
                let nbytes = source.catalog.length(id.as_bytes())?;
                let relative = normalized_companion_relative(location, id);
                let candidate = NonAtomCandidate {
                    priority: non_atom_path_priority(&relative),
                    relative,
                    source_index: source_idx,
                    location: location.clone(),
                    nbytes,
                };
                match non_atom_candidates.entry(id) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(candidate);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        if slot.get().nbytes != nbytes {
                            return Err(invalid(format!(
                                "conflicting byte lengths for engram payload {id}"
                            )));
                        }
                        if candidate.priority < slot.get().priority {
                            slot.insert(candidate);
                        }
                    }
                }
            }
        }
        rewritten_deployments.push((source_idx, dep_idx, rewritten_ranks));
    }

    // Resolve each deduplicated non-atom companion lazily so assembly keeps O(1) open FDs.
    let mut non_atom_sources: BTreeMap<PayloadId, (PayloadSource, String)> = BTreeMap::new();
    for (id, candidate) in non_atom_candidates {
        let payload_source = resolve_source_payload(
            &sources[candidate.source_index].metadata,
            &candidate.location,
            candidate.nbytes,
        )?;
        non_atom_sources.insert(id, (payload_source, candidate.relative));
    }

    // Build CoreBody frontend PublishPayloads, deduplicating colliding primary tensor names.
    let mut core_payloads = Vec::with_capacity(canonical_source.core.payloads.len());
    let mut used_primary_tensors: BTreeSet<String> = BTreeSet::new();
    let mut seen_core_ids: BTreeSet<PayloadId> = BTreeSet::new();
    let mut asset_tensor_names: BTreeMap<PayloadId, String> = BTreeMap::new();
    for asset in &canonical_source.core.assets {
        if let Some(slice) = asset.payload.as_ref().and_then(|u| u.slice.as_ref()) {
            let id = payload_id_from_bytes(&slice.payload_id)?;
            asset_tensor_names
                .entry(id)
                .or_insert_with(|| format!("frontend.{}", asset.name.replace('_', "-")));
        }
    }
    for (index, descriptor) in canonical_source.core.payloads.iter().enumerate() {
        let id = payload_id_from_bytes(&descriptor.id)?;
        if !seen_core_ids.insert(id) {
            continue;
        }
        let location = canonical_source
            .locations
            .get(&id)
            .ok_or_else(|| invalid(format!("core payload {id} has no location")))?;
        let payload_source =
            resolve_source_payload(&canonical_source.metadata, location, descriptor.nbytes)?;
        let preferred_tensor = if location.file.is_empty()
            && !location.tensor.is_empty()
            && !reader::is_reserved_primary_tensor(&location.tensor)
            && location.tensor.starts_with("frontend.")
        {
            location.tensor.clone()
        } else if let Some(name) = asset_tensor_names.get(&id) {
            name.clone()
        } else {
            format!("frontend.payload-{index}")
        };
        let mut tensor = preferred_tensor.clone();
        let mut suffix = 0u32;
        while reader::is_reserved_primary_tensor(&tensor)
            || !used_primary_tensors.insert(tensor.clone())
        {
            suffix += 1;
            tensor = format!("{preferred_tensor}-{suffix}");
        }
        core_payloads.push(PublishPayload {
            role: pwire::PayloadRole::Frontend,
            relative: String::new(),
            source: payload_source,
            id,
            tensor: Some(tensor),
        });
    }

    // Assemble PublishDeployments in canonical traversal order, assigning
    // canonical paths on first occurrence of each PayloadId and unique
    // placeholder paths on duplicate occurrences across ranks/deployments.
    let mut canonical_assigned: BTreeSet<PayloadId> = BTreeSet::new();
    let mut used_paths: BTreeSet<String> = BTreeSet::from(["model.safetensors".to_string()]);
    let mut dedup_seq = 0u64;
    let mut publish_deployments = Vec::with_capacity(rewritten_deployments.len());

    for (out_dep_idx, (source_idx, dep_idx, rewritten_ranks)) in
        rewritten_deployments.into_iter().enumerate()
    {
        let source = &sources[source_idx];
        let deployment = &source.deployments[dep_idx];
        let dep_id = deployment.body.deployment_id.clone();
        let mut dep_rank_payload_ids: BTreeSet<PayloadId> = BTreeSet::new();
        let mut publish_ranks = Vec::with_capacity(rewritten_ranks.len());

        for (orig_rank, mut body) in deployment.ranks.iter().zip(rewritten_ranks) {
            let rank_label = format!("rank-{}", body.rank);
            let non_exec = collect_rank_non_exec_payloads(&body)?;
            let mut rank_payloads = Vec::with_capacity(non_exec.len());
            for (id, role) in non_exec {
                dep_rank_payload_ids.insert(id);
                let (payload_source, canonical_relative, is_group) =
                    if let Some(group) = packed_groups.get(&id) {
                        (group.source.clone(), group.relative.as_str(), true)
                    } else {
                        let (payload_source, rel) = non_atom_sources.get(&id).ok_or_else(|| {
                            invalid(format!("missing source payload for {id}"))
                        })?;
                        (payload_source.clone(), rel.as_str(), false)
                    };
                let relative = if canonical_assigned.insert(id) {
                    if is_group {
                        used_paths.insert(canonical_relative.to_string());
                        canonical_relative.to_string()
                    } else {
                        unique_fallback_path(
                            &mut used_paths,
                            &reserved_group_paths,
                            canonical_relative,
                            &dep_id,
                            &rank_label,
                        )
                    }
                } else {
                    unique_dedup_placeholder(
                        &mut used_paths,
                        &reserved_group_paths,
                        out_dep_idx,
                        &rank_label,
                        &mut dedup_seq,
                    )
                };
                rank_payloads.push(PublishPayload {
                    role,
                    relative,
                    source: payload_source,
                    id,
                    tensor: None,
                });
            }

            // Decode authenticated executable resources to plaintext for recompression
            // and signing by `payload_export::publish`.
            let mut publish_resources = Vec::with_capacity(orig_rank.resources.len());
            for (res_pos, resource) in orig_rank.resources.iter().enumerate() {
                let stored = resource
                    .stored
                    .as_ref()
                    .ok_or_else(|| invalid("executable resource has no stored payload"))?;
                let res_id = payload_id_from_bytes(&stored.payload_id)?;
                let res_loc = source.locations.get(&res_id).ok_or_else(|| {
                    invalid(format!("executable payload {res_id} has no location"))
                })?;
                let res_nbytes = source.catalog.length(res_id.as_bytes())?;
                let res_slice = open_source_slice(&source.metadata, res_loc, res_nbytes)?;
                let mut reader = SliceReader {
                    slice: res_slice,
                    offset: stored.offset,
                    remaining: stored.nbytes,
                };
                let plaintext_path = staging_resources.join(format!(
                    "dep-{out_dep_idx}-rank-{}-res-{res_pos}.bin",
                    orig_rank.rank
                ));
                let mut output = File::create(&plaintext_path)?;
                deployment
                    .authorized
                    .write_plaintext(resource, &mut reader, &mut output)?;
                output.sync_all()?;
                publish_resources.push(PublishResource {
                    kind: pwire::ExecutableKind::try_from(resource.kind)
                        .map_err(|_| invalid("unknown executable kind"))?,
                    path: plaintext_path,
                    nbytes: resource.decoded_nbytes,
                });
            }

            body.resources.clear();
            body.payloads.clear();
            publish_ranks.push(PublishRank {
                body,
                payloads: rank_payloads,
                resources: publish_resources,
            });
        }

        let mut dep_payloads = Vec::new();
        if let Some(engram) = &deployment.body.engram {
            let mut seen_dep_ids: BTreeSet<PayloadId> = BTreeSet::new();
            for (id, role) in engram_payload_uses(engram)? {
                if dep_rank_payload_ids.contains(&id) || !seen_dep_ids.insert(id) {
                    continue;
                }
                let (payload_source, canonical_relative, is_group) =
                    if let Some(group) = packed_groups.get(&id) {
                        (group.source.clone(), group.relative.as_str(), true)
                    } else {
                        let (payload_source, rel) = non_atom_sources
                            .get(&id)
                            .ok_or_else(|| invalid(format!("missing engram payload {id}")))?;
                        (payload_source.clone(), rel.as_str(), false)
                    };
                let relative = if canonical_assigned.insert(id) {
                    if is_group {
                        used_paths.insert(canonical_relative.to_string());
                        canonical_relative.to_string()
                    } else {
                        unique_fallback_path(
                            &mut used_paths,
                            &reserved_group_paths,
                            canonical_relative,
                            &dep_id,
                            "shared",
                        )
                    }
                } else {
                    unique_dedup_placeholder(
                        &mut used_paths,
                        &reserved_group_paths,
                        out_dep_idx,
                        "shared",
                        &mut dedup_seq,
                    )
                };
                dep_payloads.push(PublishPayload {
                    role,
                    relative,
                    source: payload_source,
                    id,
                    tensor: None,
                });
            }
        }

        publish_deployments.push(PublishDeployment {
            body: deployment.body.clone(),
            ranks: publish_ranks,
            payloads: dep_payloads,
        });
    }

    let mut core_id = [0u8; 32];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut core_id)
        .map_err(|_| invalid("core identity generation failed"))?;
    let public_key: [u8; 32] = request
        .key
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| invalid("invalid signing key"))?;

    let mut core_body = canonical_source.core.clone();
    core_body.payloads.clear();
    core_body.deployments.clear();

    let publish_request = PublishRequest {
        core: core_body,
        payloads: core_payloads,
        deployments: publish_deployments,
        core_id,
        public_key,
        accepted: request.target_accepted.to_string(),
        no_weights: false,
    };

    let published = payload_export::publish(
        &publish_request,
        request.key,
        Destination::Directory(&staging_core),
    )?;
    payload_export::publish_staged_directory(&staging_core, request.output)?;

    let mut total_bytes = 0u64;
    let mut shared_bytes = 0u64;
    let mut shard_bytes = 0u64;
    let mut per_tp_bytes = 0u64;
    for payload in &published.payloads {
        total_bytes = total_bytes.saturating_add(payload.nbytes);
        if payload.relative.starts_with("weights/shared/") {
            shared_bytes = shared_bytes.saturating_add(payload.nbytes);
        } else if payload.relative.starts_with("weights/shard-") {
            shard_bytes = shard_bytes.saturating_add(payload.nbytes);
        } else if payload.relative.starts_with("weights/tp")
            || payload.relative.starts_with("weights/tuned/")
        {
            per_tp_bytes = per_tp_bytes.saturating_add(payload.nbytes);
        }
    }

    Ok(LcmAssembleReport {
        form: "directory".to_string(),
        destination: request.output.display().to_string(),
        deployments: entries.len(),
        payloads: published.payloads.len(),
        total_bytes,
        shared_bytes,
        shard_bytes,
        per_tp_bytes,
        divergences,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{
        protection::Publisher as ExportPublisher,
        weight_payload::{
            PartitionPart, PartitionSpec, StorageClass, WeightAllocationInput,
            WeightPayloadRequest, WeightViewInput, extract,
        },
    };

    fn make_view(
        name: &str,
        group: &str,
        address: u64,
        nbytes: u64,
        partition: Option<PartitionSpec>,
    ) -> WeightViewInput {
        WeightViewInput {
            name: name.into(),
            group: group.into(),
            storage: StorageClass::Stable,
            alias_of: None,
            sources: vec![],
            packing: "uint8".into(),
            packing_parameters: None,
            statistics_domain: String::new(),
            partition,
            element_bytes: 1,
            shape: vec![nbytes],
            stride: vec![1],
            address,
        }
    }

    #[test]
    fn partition_spec_deserialization_and_bounds_validation() {
        let rep: PartitionSpec = serde_json::from_str(r#"{"kind": "replicated"}"#).unwrap();
        assert_eq!(rep, PartitionSpec::Replicated);

        let opaque: PartitionSpec = serde_json::from_str(r#"{"kind": "opaque"}"#).unwrap();
        assert_eq!(opaque, PartitionSpec::Opaque);

        // 2D column-sharded partition (4 rows x 64 bytes, 2 shards of 32 bytes each).
        let col_2d: PartitionSpec = serde_json::from_str(
            r#"{
                "kind": "partitioned",
                "lcm_shards": 2,
                "parts": [
                    {
                        "shard_index": 0,
                        "byte_offset": 0,
                        "outer_rows": 4,
                        "outer_stride_bytes": 64,
                        "atom_row_bytes": 32
                    },
                    {
                        "shard_index": 1,
                        "byte_offset": 32,
                        "outer_rows": 4,
                        "outer_stride_bytes": 64,
                        "atom_row_bytes": 32
                    }
                ]
            }"#,
        )
        .unwrap();
        let PartitionSpec::Partitioned { parts, .. } = &col_2d else {
            panic!("expected partitioned spec");
        };
        assert_eq!(parts[0].inner_count, 1);
        assert_eq!(parts[0].inner_stride_bytes, 0);

        let alloc = WeightAllocationInput {
            name: "weights".into(),
            address: 0x1000,
            nbytes: 1024,
        };
        extract(&WeightPayloadRequest {
            version: 1,
            allocations: vec![alloc.clone()],
            zero_ranges: vec![],
            views: vec![make_view("w.col2d", "layer-0", 0x1000, 256, Some(col_2d))],
        })
        .unwrap();

        // 3D interleaved partition (2 outer groups x 3 inner blocks x 2 shards x 16 bytes).
        let interleaved_3d: PartitionSpec = serde_json::from_str(
            r#"{
                "kind": "partitioned",
                "lcm_shards": 2,
                "parts": [
                    {
                        "shard_index": 0,
                        "byte_offset": 0,
                        "outer_rows": 2,
                        "outer_stride_bytes": 96,
                        "atom_row_bytes": 16,
                        "inner_count": 3,
                        "inner_stride_bytes": 32
                    },
                    {
                        "shard_index": 1,
                        "byte_offset": 16,
                        "outer_rows": 2,
                        "outer_stride_bytes": 96,
                        "atom_row_bytes": 16,
                        "inner_count": 3,
                        "inner_stride_bytes": 32
                    }
                ]
            }"#,
        )
        .unwrap();
        extract(&WeightPayloadRequest {
            version: 1,
            allocations: vec![alloc.clone()],
            zero_ranges: vec![],
            views: vec![make_view(
                "w.interleaved3d",
                "layer-0",
                0x1000,
                192,
                Some(interleaved_3d),
            )],
        })
        .unwrap();

        // Reject shard_index >= lcm_shards.
        let bad_shard = PartitionSpec::Partitioned {
            lcm_shards: 2,
            parts: vec![PartitionPart {
                shard_index: 2,
                byte_offset: 0,
                outer_rows: 1,
                outer_stride_bytes: 16,
                atom_row_bytes: 16,
                inner_count: 1,
                inner_stride_bytes: 0,
            }],
        };
        assert!(
            extract(&WeightPayloadRequest {
                version: 1,
                allocations: vec![alloc.clone()],
                zero_ranges: vec![],
                views: vec![make_view("w.bad_shard", "g", 0x1000, 64, Some(bad_shard))],
            })
            .is_err()
        );

        // Reject nonzero inner_stride_bytes when inner_count == 1.
        let bad_inner_stride = PartitionSpec::Partitioned {
            lcm_shards: 2,
            parts: vec![PartitionPart {
                shard_index: 0,
                byte_offset: 0,
                outer_rows: 2,
                outer_stride_bytes: 32,
                atom_row_bytes: 16,
                inner_count: 1,
                inner_stride_bytes: 16,
            }],
        };
        assert!(
            extract(&WeightPayloadRequest {
                version: 1,
                allocations: vec![alloc.clone()],
                zero_ranges: vec![],
                views: vec![make_view(
                    "w.bad_inner_stride",
                    "g",
                    0x1000,
                    64,
                    Some(bad_inner_stride),
                )],
            })
            .is_err()
        );

        // Reject outer_stride_bytes < inner_span.
        let bad_outer_stride = PartitionSpec::Partitioned {
            lcm_shards: 2,
            parts: vec![PartitionPart {
                shard_index: 0,
                byte_offset: 0,
                outer_rows: 2,
                outer_stride_bytes: 40,
                atom_row_bytes: 16,
                inner_count: 2,
                inner_stride_bytes: 32,
            }],
        };
        assert!(
            extract(&WeightPayloadRequest {
                version: 1,
                allocations: vec![alloc.clone()],
                zero_ranges: vec![],
                views: vec![make_view(
                    "w.bad_outer_stride",
                    "g",
                    0x1000,
                    128,
                    Some(bad_outer_stride),
                )],
            })
            .is_err()
        );

        // Reject part extending beyond the view's occupied bytes.
        let out_of_bounds = PartitionSpec::Partitioned {
            lcm_shards: 2,
            parts: vec![PartitionPart {
                shard_index: 0,
                byte_offset: 48,
                outer_rows: 1,
                outer_stride_bytes: 32,
                atom_row_bytes: 32,
                inner_count: 1,
                inner_stride_bytes: 0,
            }],
        };
        assert!(
            extract(&WeightPayloadRequest {
                version: 1,
                allocations: vec![alloc.clone()],
                zero_ranges: vec![],
                views: vec![make_view("w.oob", "g", 0x1000, 64, Some(out_of_bounds))],
            })
            .is_err()
        );

        // Reject overlapping partition parts within one view.
        let overlapping = PartitionSpec::Partitioned {
            lcm_shards: 2,
            parts: vec![
                PartitionPart {
                    shard_index: 0,
                    byte_offset: 0,
                    outer_rows: 1,
                    outer_stride_bytes: 32,
                    atom_row_bytes: 32,
                    inner_count: 1,
                    inner_stride_bytes: 0,
                },
                PartitionPart {
                    shard_index: 1,
                    byte_offset: 16,
                    outer_rows: 1,
                    outer_stride_bytes: 32,
                    atom_row_bytes: 32,
                    inner_count: 1,
                    inner_stride_bytes: 0,
                },
            ],
        };
        assert!(
            extract(&WeightPayloadRequest {
                version: 1,
                allocations: vec![alloc],
                zero_ranges: vec![],
                views: vec![make_view("w.overlap", "g", 0x1000, 64, Some(overlapping))],
            })
            .is_err()
        );
    }

    fn publish_synthetic_lcm_core(
        dir: &Path,
        atom_dir: &Path,
        publisher: &ExportPublisher,
        deployment_id: &str,
        rank_buffers: &[Vec<u8>],
        rank_atoms: &[Vec<LcmAtomRecord>],
        state_bytes: &[u8],
    ) {
        publish_synthetic_lcm_core_with_cluster(
            dir,
            atom_dir,
            publisher,
            deployment_id,
            rank_buffers,
            rank_atoms,
            state_bytes,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_synthetic_lcm_core_with_cluster(
        dir: &Path,
        atom_dir: &Path,
        publisher: &ExportPublisher,
        deployment_id: &str,
        rank_buffers: &[Vec<u8>],
        rank_atoms: &[Vec<LcmAtomRecord>],
        state_bytes: &[u8],
        cluster: Option<runtime::Cluster>,
    ) {
        let graph_path = dir.parent().unwrap().join(format!("{deployment_id}-graph.bin"));
        fs::write(&graph_path, b"synthetic-graph-bytes").unwrap();
        let state_path = dir.parent().unwrap().join(format!("{deployment_id}-state.bin"));
        fs::write(&state_path, state_bytes).unwrap();
        let state_id = PayloadId::of(state_bytes);

        let runtime_contract = runtime::ServingContract {
            model_id: "t/model".into(),
            identity: "t/model".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(runtime::ModelContract {
                vocabulary: 8,
                graphs: vec![runtime::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut publish_ranks = Vec::with_capacity(rank_buffers.len());
        let mut seen_ids: BTreeSet<PayloadId> = BTreeSet::new();
        for (rank_idx, (buf, atoms)) in rank_buffers.iter().zip(rank_atoms).enumerate() {
            let mut initializers = vec![pwire::Initializer {
                allocation: "state".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: state_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: state_bytes.len() as u64,
                    }),
                    role: pwire::PayloadRole::InitialState as i32,
                }),
            }];
            let mut strided_initializers = Vec::new();
            let mut payloads = vec![PublishPayload {
                role: pwire::PayloadRole::InitialState,
                relative: format!(
                    "deployments/{deployment_id}/rank-{rank_idx}/initial-state.safetensors"
                ),
                source: payload_export::pin_file(&state_path, state_bytes.len() as u64)
                    .unwrap()
                    .into(),
                id: state_id,
                tensor: None,
            }];
            let mut rank_seen = BTreeSet::new();
            for atom in atoms {
                let id = PayloadId::parse(&atom.payload_id_hex).unwrap();
                if rank_seen.insert(id) {
                    let source = atom_blob_source(atom_dir, id, atom.nbytes).unwrap();
                    let relative = if seen_ids.insert(id) {
                        format!("weights/atoms/rank-{rank_idx}/{}.safetensors", id.to_hex())
                    } else {
                        format!(
                            "weights/atoms/dedup-rank-{rank_idx}/{}.safetensors",
                            id.to_hex()
                        )
                    };
                    payloads.push(PublishPayload {
                        role: atom_payload_role(atom),
                        relative,
                        source,
                        id,
                        tensor: None,
                    });
                }
                match atom_initializer_binding(atom, id, 0).unwrap() {
                    AtomInitBinding::Plain(init) => initializers.push(init),
                    AtomInitBinding::Strided(strided) => strided_initializers.push(strided),
                }
            }
            let body = pwire::RankBody {
                rank: rank_idx as u32,
                deployment_id: deployment_id.into(),
                context: Some(Default::default()),
                allocations: vec![
                    pwire::Allocation {
                        name: "weights".into(),
                        nbytes: buf.len() as u64,
                        alignment: 256,
                        ..Default::default()
                    },
                    pwire::Allocation {
                        name: "state".into(),
                        nbytes: state_bytes.len() as u64,
                        alignment: 256,
                        ..Default::default()
                    },
                ],
                initializers,
                strided_initializers,
                graphs: vec![pwire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                ..Default::default()
            };
            publish_ranks.push(PublishRank {
                body,
                payloads,
                resources: vec![PublishResource {
                    kind: pwire::ExecutableKind::Graph,
                    path: graph_path.clone(),
                    nbytes: 21,
                }],
            });
        }

        fs::create_dir_all(dir).unwrap();
        let request = PublishRequest {
            core: pwire::CoreBody {
                model_identity: "t/model".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(runtime::FrontendSettings::default()),
                sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                publisher: Some(pwire::PublisherMetadata {
                    namespace: "t".into(),
                    official_source: "https://huggingface.co/t/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: pwire::DeploymentBody {
                    deployment_id: deployment_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: rank_buffers.len() as u32,
                    contract: Some(runtime_contract),
                    cluster,
                    ..Default::default()
                },
                ranks: publish_ranks,
                payloads: vec![],
            }],
            core_id: [if rank_buffers.len() == 1 { 11 } else { 22 }; 32],
            public_key: publisher.public_key().try_into().unwrap(),
            accepted: "t".into(),
            no_weights: false,
        };
        payload_export::publish(
            &request,
            publisher.signing_key(),
            Destination::Directory(dir),
        )
        .unwrap();
        for (rank_idx, atoms) in rank_atoms.iter().enumerate() {
            write_rank_manifest(dir, rank_idx as u32, atoms).unwrap();
        }
    }

    fn reconstruct_allocation(
        metadata: &Metadata,
        catalog: &Catalog,
        rank: &pwire::RankBody,
        allocation_name: &str,
        expected_len: usize,
    ) -> Vec<u8> {
        let mut out = vec![0u8; expected_len];
        let mut locations = BTreeMap::new();
        for loc in &metadata.locations.locations {
            locations.insert(loc.payload_id.clone(), loc);
        }
        let open_slice = |payload_id: &[u8]| -> Slice {
            let loc = locations[payload_id];
            let len = catalog.length(payload_id).unwrap();
            open_source_slice(metadata, loc, len).unwrap()
        };
        for init in &rank.initializers {
            if init.allocation != allocation_name {
                continue;
            }
            let s = init.source.as_ref().unwrap().slice.as_ref().unwrap();
            let payload = open_slice(&s.payload_id);
            let dst = init.destination_offset as usize;
            payload
                .read_at(s.offset, &mut out[dst..dst + s.nbytes as usize])
                .unwrap();
        }
        for strided in &rank.strided_initializers {
            let s = strided.source.as_ref().unwrap().slice.as_ref().unwrap();
            let payload = open_slice(&s.payload_id);
            for field in &strided.fields {
                if field.allocation != allocation_name {
                    continue;
                }
                let (ic, inner_src, inner_dst) = schema::normalize_strided_inner(
                    field.nbytes,
                    field.inner_count,
                    field.inner_source_stride,
                    field.inner_destination_stride,
                )
                .unwrap();
                for o in 0..strided.record_count {
                    for i in 0..ic {
                        let src = s.offset
                            + o * strided.record_stride
                            + field.source_offset
                            + i * inner_src;
                        let dst = (field.destination_offset
                            + o * field.destination_stride
                            + i * inner_dst) as usize;
                        payload
                            .read_at(src, &mut out[dst..dst + field.nbytes as usize])
                            .unwrap();
                    }
                }
            }
        }
        out
    }

    #[test]
    fn assemble_lcm_deployments_tp1_tp2_packing_divergence_and_reconstruction() {
        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let publisher = ExportPublisher::from_seed(
            &[9u8; 32],
            "t".into(),
            "https://huggingface.co/t/model".into(),
            false,
            None,
        )
        .unwrap();
        let pub_info = Publisher {
            name: "t".into(),
            namespace: "t".into(),
            public_key: publisher.public_key().try_into().unwrap(),
            development: false,
        };

        // Shared replicated bytes (64B), 2D column-sharded matrix (4 rows x 2 shards x 16B = 128B),
        // 3D interleaved tensor (2 outer x 3 inner x 2 shards x 8B = 96B),
        // and one intentionally diverged replicated tensor (32B).
        let replicated: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
        let col_shard0: Vec<u8> = (0..64u8).map(|i| 0x40u8.wrapping_add(i)).collect();
        let col_shard1: Vec<u8> = (0..64u8).map(|i| 0x80u8.wrapping_add(i)).collect();
        let inter_shard0: Vec<u8> = (0..48u8).map(|i| 0x10u8.wrapping_add(i)).collect();
        let inter_shard1: Vec<u8> = (0..48u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
        let diverged_tp1 = vec![0xD1u8; 32];
        let diverged_tp2 = vec![0xD2u8; 32];

        // TP1 single-rank layout: [replicated: 64][col2d interleaved: 128][3d interleaved: 96][diverged: 32] = 320B.
        let mut tp1_buf = vec![0u8; 320];
        tp1_buf[0..64].copy_from_slice(&replicated);
        for row in 0..4 {
            let base = 64 + row * 32;
            tp1_buf[base..base + 16].copy_from_slice(&col_shard0[row * 16..(row + 1) * 16]);
            tp1_buf[base + 16..base + 32].copy_from_slice(&col_shard1[row * 16..(row + 1) * 16]);
        }
        for o in 0..2 {
            for i in 0..3 {
                let base = 192 + o * 48 + i * 16;
                let s_off = (o * 3 + i) * 8;
                tp1_buf[base..base + 8].copy_from_slice(&inter_shard0[s_off..s_off + 8]);
                tp1_buf[base + 8..base + 16].copy_from_slice(&inter_shard1[s_off..s_off + 8]);
            }
        }
        tp1_buf[288..320].copy_from_slice(&diverged_tp1);

        let tp1_views = vec![
            make_view("norm.weight", "layer-0", 0x1000, 64, Some(PartitionSpec::Replicated)),
            make_view(
                "proj.col2d",
                "layer-0",
                0x1040,
                128,
                Some(PartitionSpec::Partitioned {
                    lcm_shards: 2,
                    parts: vec![
                        PartitionPart {
                            shard_index: 0,
                            byte_offset: 0,
                            outer_rows: 4,
                            outer_stride_bytes: 32,
                            atom_row_bytes: 16,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        },
                        PartitionPart {
                            shard_index: 1,
                            byte_offset: 16,
                            outer_rows: 4,
                            outer_stride_bytes: 32,
                            atom_row_bytes: 16,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        },
                    ],
                }),
            ),
            make_view(
                "proj.inter3d",
                "layer-0",
                0x10C0,
                96,
                Some(PartitionSpec::Partitioned {
                    lcm_shards: 2,
                    parts: vec![
                        PartitionPart {
                            shard_index: 0,
                            byte_offset: 0,
                            outer_rows: 2,
                            outer_stride_bytes: 48,
                            atom_row_bytes: 8,
                            inner_count: 3,
                            inner_stride_bytes: 16,
                        },
                        PartitionPart {
                            shard_index: 1,
                            byte_offset: 8,
                            outer_rows: 2,
                            outer_stride_bytes: 48,
                            atom_row_bytes: 8,
                            inner_count: 3,
                            inner_stride_bytes: 16,
                        },
                    ],
                }),
            ),
            make_view("diverged.weight", "layer-1", 0x1120, 32, Some(PartitionSpec::Replicated)),
        ];
        let tp1_alloc = vec![WeightAllocationInput {
            name: "weights".into(),
            address: 0x1000,
            nbytes: tp1_buf.len() as u64,
        }];
        let retained = BTreeSet::from(["weights"]);
        let tp1_atoms = extract_atoms(&atom_dir, &tp1_views, &tp1_alloc, &retained, &mut |_, off, dst| {
            dst.copy_from_slice(&tp1_buf[off as usize..off as usize + dst.len()]);
            Ok(())
        })
        .unwrap();

        // TP2 rank 0 holds shard 0 contiguously; rank 1 holds shard 1 contiguously.
        // Layout per rank: [replicated: 64][col_shard: 64][inter_shard: 48][diverged: 32] = 208B.
        let mut tp2_r0 = vec![0u8; 208];
        tp2_r0[0..64].copy_from_slice(&replicated);
        tp2_r0[64..128].copy_from_slice(&col_shard0);
        tp2_r0[128..176].copy_from_slice(&inter_shard0);
        tp2_r0[176..208].copy_from_slice(&diverged_tp2);

        let mut tp2_r1 = vec![0u8; 208];
        tp2_r1[0..64].copy_from_slice(&replicated);
        tp2_r1[64..128].copy_from_slice(&col_shard1);
        tp2_r1[128..176].copy_from_slice(&inter_shard1);
        tp2_r1[176..208].copy_from_slice(&diverged_tp2);

        let tp2_rank_views = |shard: u32| {
            vec![
                make_view("norm.weight", "layer-0", 0x2000, 64, Some(PartitionSpec::Replicated)),
                make_view(
                    "proj.col2d",
                    "layer-0",
                    0x2040,
                    64,
                    Some(PartitionSpec::Partitioned {
                        lcm_shards: 2,
                        parts: vec![PartitionPart {
                            shard_index: shard,
                            byte_offset: 0,
                            outer_rows: 4,
                            outer_stride_bytes: 16,
                            atom_row_bytes: 16,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        }],
                    }),
                ),
                make_view(
                    "proj.inter3d",
                    "layer-0",
                    0x2080,
                    48,
                    Some(PartitionSpec::Partitioned {
                        lcm_shards: 2,
                        parts: vec![PartitionPart {
                            shard_index: shard,
                            byte_offset: 0,
                            outer_rows: 2,
                            outer_stride_bytes: 24,
                            atom_row_bytes: 8,
                            inner_count: 3,
                            inner_stride_bytes: 8,
                        }],
                    }),
                ),
                make_view("diverged.weight", "layer-1", 0x20B0, 32, Some(PartitionSpec::Replicated)),
            ]
        };
        let tp2_alloc = vec![WeightAllocationInput {
            name: "weights".into(),
            address: 0x2000,
            nbytes: 208,
        }];
        let tp2_atoms_r0 =
            extract_atoms(&atom_dir, &tp2_rank_views(0), &tp2_alloc, &retained, &mut |_, off, dst| {
                dst.copy_from_slice(&tp2_r0[off as usize..off as usize + dst.len()]);
                Ok(())
            })
            .unwrap();
        let tp2_atoms_r1 =
            extract_atoms(&atom_dir, &tp2_rank_views(1), &tp2_alloc, &retained, &mut |_, off, dst| {
                dst.copy_from_slice(&tp2_r1[off as usize..off as usize + dst.len()]);
                Ok(())
            })
            .unwrap();

        let tp1_dir = scratch.path().join("child-tp1");
        let tp2_dir = scratch.path().join("child-tp2");
        publish_synthetic_lcm_core(
            &tp1_dir,
            &atom_dir,
            &publisher,
            "sm120-tp1",
            &[tp1_buf.clone()],
            &[tp1_atoms],
            b"tp1-initial-state",
        );
        publish_synthetic_lcm_core(
            &tp2_dir,
            &atom_dir,
            &publisher,
            "sm120-tp2",
            &[tp2_r0.clone(), tp2_r1.clone()],
            &[tp2_atoms_r0, tp2_atoms_r1],
            b"tp2-initial-state",
        );

        // 1. fail_on_divergence=true rejects the diverged view explicitly.
        let strict_out = scratch.path().join("strict-out");
        let err = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[tp1_dir.clone(), tp2_dir.clone()],
            output: &strict_out,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("diverged.weight"), "{err}");
        assert!(!strict_out.exists());

        // 2. fail_on_divergence=false routes diverged atoms per-TP and packs shared/shard buckets.
        let assembled_out = scratch.path().join("assembled-out");
        let report = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[tp1_dir.clone(), tp2_dir.clone()],
            output: &assembled_out,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: false,
        })
        .unwrap();

        assert_eq!(report.form, "directory");
        assert_eq!(report.deployments, 2);
        assert_eq!(report.shared_bytes, 64);
        assert_eq!(report.shard_bytes, (64 + 48) * 2);
        assert_eq!(report.per_tp_bytes, 32 * 2);
        assert_eq!(report.divergences.len(), 1);
        assert_eq!(report.divergences[0].view_name, "diverged.weight");
        assert_eq!(report.divergences[0].shard_index, None);
        assert_eq!(report.divergences[0].distinct_hashes.len(), 2);

        // Sidecars must never be published into the assembled core.
        assert!(!rank_manifest_path(&assembled_out, 0).exists());
        assert!(!rank_manifest_path(&assembled_out, 1).exists());

        // Verify metadata, absence of derivations, bucket locations, and schema validity.
        let metadata = Metadata::open(&assembled_out).unwrap();

        let loc_files: BTreeSet<&str> = metadata
            .locations
            .locations
            .iter()
            .map(|l| l.file.as_str())
            .collect();
        assert!(loc_files.iter().any(|f| f.starts_with("weights/shared/")));
        assert!(loc_files.iter().any(|f| f.starts_with("weights/shard-00/")));
        assert!(loc_files.iter().any(|f| f.starts_with("weights/shard-01/")));
        assert!(loc_files.iter().any(|f| f.starts_with("weights/tp1/rank-0/")));
        assert!(loc_files.iter().any(|f| f.starts_with("weights/tp2/shared/")));
        assert!(!loc_files.iter().any(|f| f.starts_with("weights/tp2/rank-0/")));

        let mut global_resource_ids = BTreeSet::new();
        for dep_idx in 0..2 {
            let verified = protection::verify_metadata(
                &metadata,
                std::slice::from_ref(&pub_info),
                Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )
            .unwrap();
            let dep = verified.deployment().unwrap();
            let mut dep_catalog = Catalog::new();
            dep_catalog.insert_all(&verified.core().payloads).unwrap();
            dep_catalog.insert_all(&dep.payloads).unwrap();
            for rank in verified.ranks() {
                schema::validate_rank(
                    rank,
                    dep.tensor_parallel,
                    &mut dep_catalog,
                    &mut global_resource_ids,
                )
                .unwrap();
                assert!(rank.prepared_weights.is_none());
                assert!(rank.compressed_prepared_weights.is_none());
            }
            if dep.tensor_parallel == 1 {
                let actual = reconstruct_allocation(
                    &metadata,
                    verified.catalog(),
                    &verified.ranks()[0],
                    "weights",
                    tp1_buf.len(),
                );
                assert_eq!(actual, tp1_buf);
            } else {
                let actual_r0 = reconstruct_allocation(
                    &metadata,
                    verified.catalog(),
                    &verified.ranks()[0],
                    "weights",
                    tp2_r0.len(),
                );
                let actual_r1 = reconstruct_allocation(
                    &metadata,
                    verified.catalog(),
                    &verified.ranks()[1],
                    "weights",
                    tp2_r1.len(),
                );
                assert_eq!(actual_r0, tp2_r0);
                assert_eq!(actual_r1, tp2_r1);
            }
        }
    }

    fn test_publisher() -> (ExportPublisher, Publisher) {
        let publisher = ExportPublisher::from_seed(
            &[9u8; 32],
            "t".into(),
            "https://huggingface.co/t/model".into(),
            false,
            None,
        )
        .unwrap();
        let pub_info = Publisher {
            name: "t".into(),
            namespace: "t".into(),
            public_key: publisher.public_key().try_into().unwrap(),
            development: false,
        };
        (publisher, pub_info)
    }

    #[test]
    fn four_deployment_lcm_shards_4_matrix_per_tp_shared_and_reversed_order_determinism() {
        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let (publisher, pub_info) = test_publisher();

        // Shared replicated (64B), 2D row-sharded (4 shards x 32B = 128B),
        // 2D col-sharded (4 rows x 4 shards x 8B = 128B),
        // 3D interleaved (2 outer x 3 inner x 4 shards x 4B = 96B),
        // within-TP shared Opaque (32B), per-rank private Opaque (24B),
        // and TP4-resident-only views (replicated 16B + sharded 16B/rank).
        let replicated: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(5).wrapping_add(3)).collect();
        let row_shards: Vec<Vec<u8>> = (0..4u8)
            .map(|s| (0..32u8).map(|i| 0x10 * (s + 1) + i).collect())
            .collect();
        let col_shards: Vec<Vec<u8>> = (0..4u8)
            .map(|s| (0..32u8).map(|i| 0x50 + s * 32 + i).collect())
            .collect();
        let inter_shards: Vec<Vec<u8>> = (0..4u8)
            .map(|s| (0..24u8).map(|i| 0xA0 + s * 24 + i).collect())
            .collect();
        let opaque_tp1 = vec![0xB1u8; 32];
        let opaque_tp2_shared = vec![0xB2u8; 32];
        let opaque_tp4_shared = vec![0xB4u8; 32];
        let tp4_private: Vec<Vec<u8>> = (0..4u8).map(|r| vec![0xC0 + r; 24]).collect();
        let tp2_private: Vec<Vec<u8>> = (0..2u8).map(|r| vec![0xD0 + r; 24]).collect();
        let tp1_private = vec![0xE0u8; 24];
        let res_only_rep = vec![0xF1u8; 16];
        let res_only_shards: Vec<Vec<u8>> = (0..4u8).map(|r| vec![0xF4 + r; 16]).collect();

        // Build rank buffers + views for TP = 1, 2, 4.
        let build_rank = |tp: u32, rank: u32, resident_only: bool| -> (Vec<u8>, Vec<WeightViewInput>) {
            let shards_per_rank = 4 / tp;
            let start_shard = (rank * shards_per_rank) as usize;
            let end_shard = start_shard + shards_per_rank as usize;
            let base_addr = 0x10000u64 + (tp as u64) * 0x4000;
            let mut buf = Vec::new();
            let mut views = Vec::new();

            // 1. Replicated (64B)
            let off_rep = buf.len() as u64;
            buf.extend_from_slice(&replicated);
            views.push(make_view(
                "norm.weight",
                "layer-0",
                base_addr + off_rep,
                64,
                Some(PartitionSpec::Replicated),
            ));

            // 2. 2D row-sharded (shards_per_rank * 32B)
            let off_row = buf.len() as u64;
            let mut row_parts = Vec::new();
            for (local_i, shard) in (start_shard..end_shard).enumerate() {
                buf.extend_from_slice(&row_shards[shard]);
                row_parts.push(PartitionPart {
                    shard_index: shard as u32,
                    byte_offset: (local_i as u64) * 32,
                    outer_rows: 1,
                    outer_stride_bytes: 32,
                    atom_row_bytes: 32,
                    inner_count: 1,
                    inner_stride_bytes: 0,
                });
            }
            views.push(make_view(
                "proj.row2d",
                "layer-0",
                base_addr + off_row,
                (shards_per_rank as u64) * 32,
                Some(PartitionSpec::Partitioned {
                    lcm_shards: 4,
                    parts: row_parts,
                }),
            ));

            // 3. 2D col-sharded (4 rows x shards_per_rank x 8B)
            let off_col = buf.len() as u64;
            let row_stride = (shards_per_rank as u64) * 8;
            for row in 0..4usize {
                for shard in start_shard..end_shard {
                    buf.extend_from_slice(&col_shards[shard][row * 8..(row + 1) * 8]);
                }
            }
            let col_parts: Vec<PartitionPart> = (start_shard..end_shard)
                .enumerate()
                .map(|(local_i, shard)| PartitionPart {
                    shard_index: shard as u32,
                    byte_offset: (local_i as u64) * 8,
                    outer_rows: 4,
                    outer_stride_bytes: row_stride,
                    atom_row_bytes: 8,
                    inner_count: 1,
                    inner_stride_bytes: 0,
                })
                .collect();
            views.push(make_view(
                "proj.col2d",
                "layer-0",
                base_addr + off_col,
                4 * row_stride,
                Some(PartitionSpec::Partitioned {
                    lcm_shards: 4,
                    parts: col_parts,
                }),
            ));

            // 4. 3D interleaved (2 outer x 3 inner x shards_per_rank x 4B)
            let off_3d = buf.len() as u64;
            let inner_stride = (shards_per_rank as u64) * 4;
            let outer_stride = 3 * inner_stride;
            for o in 0..2usize {
                for i in 0..3usize {
                    let s_off = (o * 3 + i) * 4;
                    for shard in start_shard..end_shard {
                        buf.extend_from_slice(&inter_shards[shard][s_off..s_off + 4]);
                    }
                }
            }
            let inter_parts: Vec<PartitionPart> = (start_shard..end_shard)
                .enumerate()
                .map(|(local_i, shard)| PartitionPart {
                    shard_index: shard as u32,
                    byte_offset: (local_i as u64) * 4,
                    outer_rows: 2,
                    outer_stride_bytes: outer_stride,
                    atom_row_bytes: 4,
                    inner_count: 3,
                    inner_stride_bytes: inner_stride,
                })
                .collect();
            views.push(make_view(
                "proj.inter3d",
                "layer-1",
                base_addr + off_3d,
                2 * outer_stride,
                Some(PartitionSpec::Partitioned {
                    lcm_shards: 4,
                    parts: inter_parts,
                }),
            ));

            // 5. Within-TP shared Opaque (identical across ranks of one TP size, distinct across TP sizes).
            let off_op_shared = buf.len() as u64;
            let op_bytes = match tp {
                1 => &opaque_tp1,
                2 => &opaque_tp2_shared,
                _ => &opaque_tp4_shared,
            };
            buf.extend_from_slice(op_bytes);
            views.push(make_view(
                "tp.opaque_shared",
                "layer-1",
                base_addr + off_op_shared,
                32,
                Some(PartitionSpec::Opaque),
            ));

            // 6. Per-rank private Opaque (distinct per rank).
            let off_op_priv = buf.len() as u64;
            let priv_bytes = match tp {
                1 => &tp1_private,
                2 => &tp2_private[rank as usize],
                _ => &tp4_private[rank as usize],
            };
            buf.extend_from_slice(priv_bytes);
            views.push(make_view(
                "tp.opaque_private",
                "layer-1",
                base_addr + off_op_priv,
                24,
                Some(PartitionSpec::Opaque),
            ));

            // 7. TP4-resident-only views (absent in offload deployments).
            if resident_only {
                let off_r_rep = buf.len() as u64;
                buf.extend_from_slice(&res_only_rep);
                views.push(make_view(
                    "resident.only_rep",
                    "layer-2",
                    base_addr + off_r_rep,
                    16,
                    Some(PartitionSpec::Replicated),
                ));
                let off_r_sh = buf.len() as u64;
                buf.extend_from_slice(&res_only_shards[rank as usize]);
                views.push(make_view(
                    "resident.only_shard",
                    "layer-2",
                    base_addr + off_r_sh,
                    16,
                    Some(PartitionSpec::Partitioned {
                        lcm_shards: 4,
                        parts: vec![PartitionPart {
                            shard_index: rank,
                            byte_offset: 0,
                            outer_rows: 1,
                            outer_stride_bytes: 16,
                            atom_row_bytes: 16,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        }],
                    }),
                ));
            }
            (buf, views)
        };

        let publish_dep = |name: &str, dep_id: &str, tp: u32, resident_only: bool| -> (PathBuf, Vec<Vec<u8>>) {
            let mut rank_bufs = Vec::new();
            let mut rank_atoms = Vec::new();
            let retained = BTreeSet::from(["weights"]);
            let base_addr = 0x10000u64 + (tp as u64) * 0x4000;
            for r in 0..tp {
                let (buf, views) = build_rank(tp, r, resident_only);
                let alloc = vec![WeightAllocationInput {
                    name: "weights".into(),
                    address: base_addr,
                    nbytes: buf.len() as u64,
                }];
                let atoms = extract_atoms(&atom_dir, &views, &alloc, &retained, &mut |_, off, dst| {
                    dst.copy_from_slice(&buf[off as usize..off as usize + dst.len()]);
                    Ok(())
                })
                .unwrap();
                rank_bufs.push(buf);
                rank_atoms.push(atoms);
            }
            let dir = scratch.path().join(name);
            publish_synthetic_lcm_core(
                &dir,
                &atom_dir,
                &publisher,
                dep_id,
                &rank_bufs,
                &rank_atoms,
                format!("state-{dep_id}").as_bytes(),
            );
            (dir, rank_bufs)
        };

        let (tp1_dir, tp1_bufs) = publish_dep("c-tp1", "sm120-tp1-offload", 1, false);
        let (tp2_dir, tp2_bufs) = publish_dep("c-tp2", "sm120-tp2-offload", 2, false);
        let (tp4_res_dir, tp4_res_bufs) = publish_dep("c-tp4-res", "sm120-tp4-resident", 4, true);
        let (tp4_off_dir, tp4_off_bufs) = publish_dep("c-tp4-off", "sm120-tp4-offload", 4, false);

        // Assemble in forward and reversed source orders under fail_on_divergence=true!
        // Consistent Opaque views must be permitted under fail_on_divergence=true.
        let out_fwd = scratch.path().join("assembled-fwd");
        let out_rev = scratch.path().join("assembled-rev");
        let report_fwd = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[
                tp1_dir.clone(),
                tp2_dir.clone(),
                tp4_res_dir.clone(),
                tp4_off_dir.clone(),
            ],
            output: &out_fwd,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap();
        let report_rev = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[tp4_off_dir, tp4_res_dir, tp2_dir, tp1_dir],
            output: &out_rev,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap();

        assert_eq!(report_fwd.deployments, 4);
        assert!(report_fwd.divergences.is_empty());
        assert_eq!(report_fwd.shared_bytes, report_rev.shared_bytes);
        assert_eq!(report_fwd.shard_bytes, report_rev.shard_bytes);
        assert_eq!(report_fwd.per_tp_bytes, report_rev.per_tp_bytes);
        assert_eq!(report_fwd.total_bytes, report_rev.total_bytes);

        let meta_fwd = Metadata::open(&out_fwd).unwrap();
        let meta_rev = Metadata::open(&out_rev).unwrap();

        // Determinism: LocationSet and every companion file byte content must be identical regardless of input order!
        assert_eq!(meta_fwd.locations, meta_rev.locations);
        for loc in &meta_fwd.locations.locations {
            if !loc.file.is_empty() {
                assert_eq!(
                    fs::read(out_fwd.join(&loc.file)).unwrap(),
                    fs::read(out_rev.join(&loc.file)).unwrap(),
                    "companion {} differed across reversed input order",
                    loc.file
                );
            }
        }

        // Verify bucket placement: shared, shard-00..03, tp2/shared, tp4/shared, tp4/rank-0..3.
        let loc_files: BTreeSet<&str> = meta_fwd
            .locations
            .locations
            .iter()
            .map(|l| l.file.as_str())
            .collect();
        assert!(loc_files.iter().any(|f| f.starts_with("weights/shared/")));
        for shard in 0..4 {
            assert!(
                loc_files
                    .iter()
                    .any(|f| f.starts_with(&format!("weights/shard-{shard:02}/"))),
                "missing shard-{shard:02} in {loc_files:?}"
            );
        }
        assert!(loc_files.iter().any(|f| f.starts_with("weights/tp2/shared/")));
        assert!(loc_files.iter().any(|f| f.starts_with("weights/tp4/shared/")));
        for r in 0..4 {
            assert!(
                loc_files
                    .iter()
                    .any(|f| f.starts_with(&format!("weights/tp4/rank-{r}/")))
            );
        }
        // Confirm within-TP shared opaque bytes (opaque_tp2_shared and opaque_tp4_shared)
        // live in weights/tp{W}/shared/ and NOT in weights/tp{W}/rank-0/.
        let tp4_shared_bytes = fs::read(
            out_fwd.join(
                loc_files
                    .iter()
                    .find(|f| f.starts_with("weights/tp4/shared/"))
                    .unwrap(),
            ),
        )
        .unwrap();
        assert!(
            tp4_shared_bytes
                .windows(opaque_tp4_shared.len())
                .any(|w| w == opaque_tp4_shared.as_slice()),
            "opaque_tp4_shared missing from weights/tp4/shared/"
        );
        assert!(
            tp4_shared_bytes
                .windows(res_only_rep.len())
                .any(|w| w == res_only_rep.as_slice()),
            "resident-only replicated bytes missing from weights/tp4/shared/"
        );
        let tp4_r0_bytes = fs::read(
            out_fwd.join(
                loc_files
                    .iter()
                    .find(|f| f.starts_with("weights/tp4/rank-0/"))
                    .unwrap(),
            ),
        )
        .unwrap();
        assert!(
            !tp4_r0_bytes
                .windows(opaque_tp4_shared.len())
                .any(|w| w == opaque_tp4_shared.as_slice()),
            "opaque_tp4_shared polluted weights/tp4/rank-0/"
        );

        // Verify byte-exact reconstruction of EVERY rank of EVERY deployment!
        let expected_by_dep: BTreeMap<&str, &Vec<Vec<u8>>> = BTreeMap::from([
            ("sm120-tp1-offload", &tp1_bufs),
            ("sm120-tp2-offload", &tp2_bufs),
            ("sm120-tp4-resident", &tp4_res_bufs),
            ("sm120-tp4-offload", &tp4_off_bufs),
        ]);
        for dep_idx in 0..4 {
            let v_fwd = protection::verify_metadata(
                &meta_fwd,
                std::slice::from_ref(&pub_info),
                Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )
            .unwrap();
            let v_rev = protection::verify_metadata(
                &meta_rev,
                std::slice::from_ref(&pub_info),
                Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )
            .unwrap();
            assert_eq!(v_fwd.deployment(), v_rev.deployment());
            assert_eq!(v_fwd.ranks(), v_rev.ranks());
            let dep_id = v_fwd.deployment().unwrap().deployment_id.as_str();
            let expected_ranks = expected_by_dep[dep_id];
            assert_eq!(v_fwd.ranks().len(), expected_ranks.len());
            for (r, expected_buf) in expected_ranks.iter().enumerate() {
                let actual = reconstruct_allocation(
                    &meta_fwd,
                    v_fwd.catalog(),
                    &v_fwd.ranks()[r],
                    "weights",
                    expected_buf.len(),
                );
                assert_eq!(&actual, expected_buf, "mismatch in {dep_id} rank {r}");
            }
        }
    }

    #[test]
    fn divergence_detection_covers_identical_tp_intra_rank_shard_schema_mismatch_and_zero_non_tainting()
    {
        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let (publisher, pub_info) = test_publisher();
        let retained = BTreeSet::from(["weights"]);

        let make_core = |name: &str, dep_id: &str, ranks: &[(Vec<u8>, Vec<WeightViewInput>)]| -> PathBuf {
            let mut bufs = Vec::new();
            let mut all_atoms = Vec::new();
            for (buf, views) in ranks {
                let alloc = vec![WeightAllocationInput {
                    name: "weights".into(),
                    address: 0x1000,
                    nbytes: buf.len() as u64,
                }];
                let atoms = extract_atoms(&atom_dir, views, &alloc, &retained, &mut |_, off, dst| {
                    dst.copy_from_slice(&buf[off as usize..off as usize + dst.len()]);
                    Ok(())
                })
                .unwrap();
                bufs.push(buf.clone());
                all_atoms.push(atoms);
            }
            let dir = scratch.path().join(name);
            publish_synthetic_lcm_core(
                &dir,
                &atom_dir,
                &publisher,
                dep_id,
                &bufs,
                &all_atoms,
                format!("st-{name}").as_bytes(),
            );
            dir
        };

        // 1. Identical-TP divergence (tp4-resident vs tp4-offload).
        let res_a = make_core(
            "idtp-res",
            "sm120-tp2-resident",
            &[
                (vec![0x11; 32], vec![make_view("w.same_tp", "g", 0x1000, 32, Some(PartitionSpec::Replicated))]),
                (vec![0x11; 32], vec![make_view("w.same_tp", "g", 0x1000, 32, Some(PartitionSpec::Replicated))]),
            ],
        );
        let off_a = make_core(
            "idtp-off",
            "sm120-tp2-offload",
            &[
                (vec![0x22; 32], vec![make_view("w.same_tp", "g", 0x1000, 32, Some(PartitionSpec::Replicated))]),
                (vec![0x22; 32], vec![make_view("w.same_tp", "g", 0x1000, 32, Some(PartitionSpec::Replicated))]),
            ],
        );
        let err = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[res_a, off_a],
            output: &scratch.path().join("out-idtp"),
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("w.same_tp"), "{err}");

        // 2. Intra-deployment rank divergence (tp2 r0 vs r1) includes rank disambiguation.
        let intra = make_core(
            "intra-tp2",
            "sm120-tp2",
            &[
                (vec![0x31; 32], vec![make_view("w.intra", "g", 0x1000, 32, Some(PartitionSpec::Replicated))]),
                (vec![0x32; 32], vec![make_view("w.intra", "g", 0x1000, 32, Some(PartitionSpec::Replicated))]),
            ],
        );
        let err = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[intra],
            output: &scratch.path().join("out-intra"),
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("w.intra"), "{err}");
        assert!(err.contains("sm120-tp2:rank-0"), "{err}");
        assert!(err.contains("sm120-tp2:rank-1"), "{err}");

        // 3. Shard divergence (shard-00 differs between TP1 and TP2).
        let sh_tp1 = make_core(
            "sh-tp1",
            "sm120-tp1",
            &[(
                [vec![0x41; 16], vec![0x42; 16]].concat(),
                vec![make_view(
                    "w.sharded",
                    "g",
                    0x1000,
                    32,
                    Some(PartitionSpec::Partitioned {
                        lcm_shards: 2,
                        parts: vec![
                            PartitionPart {
                                shard_index: 0,
                                byte_offset: 0,
                                outer_rows: 1,
                                outer_stride_bytes: 16,
                                atom_row_bytes: 16,
                                inner_count: 1,
                                inner_stride_bytes: 0,
                            },
                            PartitionPart {
                                shard_index: 1,
                                byte_offset: 16,
                                outer_rows: 1,
                                outer_stride_bytes: 16,
                                atom_row_bytes: 16,
                                inner_count: 1,
                                inner_stride_bytes: 0,
                            },
                        ],
                    }),
                )],
            )],
        );
        let sh_tp2 = make_core(
            "sh-tp2",
            "sm120-tp2",
            &[
                (
                    vec![0x99; 16],
                    vec![make_view(
                        "w.sharded",
                        "g",
                        0x1000,
                        16,
                        Some(PartitionSpec::Partitioned {
                            lcm_shards: 2,
                            parts: vec![PartitionPart {
                                shard_index: 0,
                                byte_offset: 0,
                                outer_rows: 1,
                                outer_stride_bytes: 16,
                                atom_row_bytes: 16,
                                inner_count: 1,
                                inner_stride_bytes: 0,
                            }],
                        }),
                    )],
                ),
                (
                    vec![0x42; 16],
                    vec![make_view(
                        "w.sharded",
                        "g",
                        0x1000,
                        16,
                        Some(PartitionSpec::Partitioned {
                            lcm_shards: 2,
                            parts: vec![PartitionPart {
                                shard_index: 1,
                                byte_offset: 0,
                                outer_rows: 1,
                                outer_stride_bytes: 16,
                                atom_row_bytes: 16,
                                inner_count: 1,
                                inner_stride_bytes: 0,
                            }],
                        }),
                    )],
                ),
            ],
        );
        let err = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[sh_tp1, sh_tp2],
            output: &scratch.path().join("out-shard-div"),
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("w.sharded[shard-00]"), "{err}");

        // 4. Cross-bucket schema mismatches: Replicated vs Opaque, Replicated vs Partitioned,
        // and differing lcm_shards (2 vs 4).
        let sch_rep = make_core(
            "sch-rep",
            "sm120-tp1-rep",
            &[(vec![0x55; 32], vec![make_view("w.schema", "g", 0x1000, 32, Some(PartitionSpec::Replicated))])],
        );
        let sch_op = make_core(
            "sch-op",
            "sm120-tp1-op",
            &[(vec![0x55; 32], vec![make_view("w.schema", "g", 0x1000, 32, Some(PartitionSpec::Opaque))])],
        );
        let sch_part2 = make_core(
            "sch-p2",
            "sm120-tp1-p2",
            &[(
                vec![0x55; 32],
                vec![make_view(
                    "w.schema",
                    "g",
                    0x1000,
                    32,
                    Some(PartitionSpec::Partitioned {
                        lcm_shards: 2,
                        parts: vec![PartitionPart {
                            shard_index: 0,
                            byte_offset: 0,
                            outer_rows: 1,
                            outer_stride_bytes: 32,
                            atom_row_bytes: 32,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        }],
                    }),
                )],
            )],
        );
        let sch_part4 = make_core(
            "sch-p4",
            "sm120-tp1-p4",
            &[(
                vec![0x55; 32],
                vec![make_view(
                    "w.schema",
                    "g",
                    0x1000,
                    32,
                    Some(PartitionSpec::Partitioned {
                        lcm_shards: 4,
                        parts: vec![PartitionPart {
                            shard_index: 0,
                            byte_offset: 0,
                            outer_rows: 1,
                            outer_stride_bytes: 32,
                            atom_row_bytes: 32,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        }],
                    }),
                )],
            )],
        );
        for (label, pair) in [
            ("rep-vs-opaque", vec![sch_rep.clone(), sch_op]),
            ("rep-vs-part", vec![sch_rep, sch_part2.clone()]),
            ("shards-2-vs-4", vec![sch_part2, sch_part4]),
        ] {
            let err = assemble_lcm_deployments(&LcmAssembleRequest {
                sources: &pair,
                output: &scratch.path().join(format!("out-{label}")),
                publishers: std::slice::from_ref(&pub_info),
                accepted: "t",
                target_accepted: "t",
                key: publisher.signing_key(),
                fail_on_divergence: true,
            })
            .unwrap_err()
            .to_string();
            assert!(err.contains("w.schema") && err.contains("schema:"), "{label}: {err}");
        }

        // 5. Identical all-zero tensor in a non-diverged Shared view is NOT tainted
        // when an unrelated diverged view happens to also be all-zero on TP1.
        let zeros = vec![0u8; 32];
        let nonzero = vec![0x77u8; 32];
        let zero_tp1 = make_core(
            "z-tp1",
            "sm120-tp1",
            &[(
                [zeros.clone(), zeros.clone()].concat(),
                vec![
                    make_view("clean.zero_bias", "g", 0x1000, 32, Some(PartitionSpec::Replicated)),
                    make_view("diverged.other", "g", 0x1020, 32, Some(PartitionSpec::Replicated)),
                ],
            )],
        );
        let zero_tp2 = make_core(
            "z-tp2",
            "sm120-tp2",
            &[
                (
                    [zeros.clone(), nonzero.clone()].concat(),
                    vec![
                        make_view("clean.zero_bias", "g", 0x1000, 32, Some(PartitionSpec::Replicated)),
                        make_view("diverged.other", "g", 0x1020, 32, Some(PartitionSpec::Replicated)),
                    ],
                ),
                (
                    [zeros.clone(), nonzero.clone()].concat(),
                    vec![
                        make_view("clean.zero_bias", "g", 0x1000, 32, Some(PartitionSpec::Replicated)),
                        make_view("diverged.other", "g", 0x1020, 32, Some(PartitionSpec::Replicated)),
                    ],
                ),
            ],
        );
        let out_zero = scratch.path().join("out-zero-nontaint");
        let report = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[zero_tp1, zero_tp2],
            output: &out_zero,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: false,
        })
        .unwrap();
        // `zeros` (32B) MUST stay in weights/shared/, NOT tainted into PerTp!
        assert_eq!(report.shared_bytes, 32);
        assert_eq!(report.per_tp_bytes, 32);
        let meta = Metadata::open(&out_zero).unwrap();
        let files: BTreeSet<&str> = meta.locations.locations.iter().map(|l| l.file.as_str()).collect();
        assert!(files.iter().any(|f| f.starts_with("weights/shared/")));
        assert!(files.iter().any(|f| f.starts_with("weights/tp2/shared/")));
        assert!(!files.iter().any(|f| f.starts_with("weights/tp1/")));
    }

    #[test]
    fn compatibility_engram_overlap_frontend_dedup_non_lcm_prepared_weights_and_adversarial_packing()
    {
        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let (publisher, pub_info) = test_publisher();

        // 1. StridedAtomStream::new guards zero outer_rows, inner_count, and atom_row_bytes cleanly.
        let mut noop = |_: &str, _: u64, _: &mut [u8]| -> Result<()> { Ok(()) };
        assert!(StridedAtomStream::new("w", 0, 0, 16, 1, 0, 16, &mut noop).is_err());
        assert!(StridedAtomStream::new("w", 0, 1, 16, 0, 0, 16, &mut noop).is_err());
        assert!(StridedAtomStream::new("w", 0, 1, 16, 1, 0, 0, &mut noop).is_err());
        assert!(StridedAtomStream::new("w", 0, 1, 16, 2, 8, 16, &mut noop).is_err());

        // 2. Odd byte counts (1B, 3B, 7B), 0D scalar (2B), single-deployment Shard(0..1),
        //    and parameterized bucket-boundary packing (`target = 10` bytes, splitting groups
        //    while keeping oversized single atoms intact).
        let mut odd_buf = vec![0u8; 1 + 3 + 7 + 2 + 12 + 12];
        for (i, b) in odd_buf.iter_mut().enumerate() {
            *b = (0x21 + i) as u8;
        }
        let mut scalar_view = make_view("v.scalar", "g0", 0x1000 + 11, 2, Some(PartitionSpec::Replicated));
        scalar_view.element_bytes = 2;
        scalar_view.shape = vec![];
        scalar_view.stride = vec![];
        let odd_views = vec![
            make_view("v.b1", "g0", 0x1000, 1, Some(PartitionSpec::Replicated)),
            make_view("v.b3", "g0", 0x1001, 3, Some(PartitionSpec::Replicated)),
            make_view("v.b7", "g0", 0x1004, 7, Some(PartitionSpec::Replicated)),
            scalar_view,
            make_view(
                "v.sh",
                "g1",
                0x1000 + 13,
                24,
                Some(PartitionSpec::Partitioned {
                    lcm_shards: 2,
                    parts: vec![
                        PartitionPart {
                            shard_index: 0,
                            byte_offset: 0,
                            outer_rows: 1,
                            outer_stride_bytes: 12,
                            atom_row_bytes: 12,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        },
                        PartitionPart {
                            shard_index: 1,
                            byte_offset: 12,
                            outer_rows: 1,
                            outer_stride_bytes: 12,
                            atom_row_bytes: 12,
                            inner_count: 1,
                            inner_stride_bytes: 0,
                        },
                    ],
                }),
            ),
        ];
        let retained = BTreeSet::from(["weights"]);
        let odd_atoms = extract_atoms(
            &atom_dir,
            &odd_views,
            &[WeightAllocationInput {
                name: "weights".into(),
                address: 0x1000,
                nbytes: odd_buf.len() as u64,
            }],
            &retained,
            &mut |_, off, dst| {
                dst.copy_from_slice(&odd_buf[off as usize..off as usize + dst.len()]);
                Ok(())
            },
        )
        .unwrap();
        let odd_child = scratch.path().join("odd-child");
        publish_synthetic_lcm_core(
            &odd_child,
            &atom_dir,
            &publisher,
            "sm120-tp1-odd",
            &[odd_buf.clone()],
            &[odd_atoms],
            b"st-odd",
        );
        let odd_out = scratch.path().join("odd-assembled");
        let odd_report = assemble_lcm_deployments_with_target(
            &LcmAssembleRequest {
                sources: &[odd_child],
                output: &odd_out,
                publishers: std::slice::from_ref(&pub_info),
                accepted: "t",
                target_accepted: "t",
                key: publisher.signing_key(),
                fail_on_divergence: true,
            },
            10, // Forces shared bucket (1+3+7+2 = 13B) to split into >= 2 groups while oversized 12B shard atoms stay intact.
        )
        .unwrap();
        assert_eq!(odd_report.shared_bytes, 13);
        assert_eq!(odd_report.shard_bytes, 24);
        let odd_meta = Metadata::open(&odd_out).unwrap();
        let shared_groups: Vec<&str> = odd_meta
            .locations
            .locations
            .iter()
            .map(|l| l.file.as_str())
            .filter(|f| f.starts_with("weights/shared/"))
            .collect();
        assert!(shared_groups.len() >= 2, "expected >=2 packed groups in shared bucket, got {shared_groups:?}");
        assert!(
            odd_meta
                .locations
                .locations
                .iter()
                .any(|l| l.file.starts_with("weights/shard-00/"))
        );
        assert!(
            odd_meta
                .locations
                .locations
                .iter()
                .any(|l| l.file.starts_with("weights/shard-01/"))
        );
        let verified_odd = protection::verify_metadata(
            &odd_meta,
            std::slice::from_ref(&pub_info),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(
            reconstruct_allocation(
                &odd_meta,
                verified_odd.catalog(),
                &verified_odd.ranks()[0],
                "weights",
                odd_buf.len(),
            ),
            odd_buf
        );

        // 3. Preparation compatibility, Engram compatibility, Engram/packed-group PayloadId overlap,
        //    colliding frontend.<name> asset deduplication, and non-LCM prepared_weights preservation.
        let graph_path = scratch.path().join("g.bin");
        fs::write(&graph_path, b"synthetic-graph-bytes").unwrap();
        let asset_a = b"asset-alpha".to_vec();
        let asset_b = b"asset-beta!".to_vec();
        let asset_a_path = scratch.path().join("asset_a.bin");
        let asset_b_path = scratch.path().join("asset_b.bin");
        fs::write(&asset_a_path, &asset_a).unwrap();
        fs::write(&asset_b_path, &asset_b).unwrap();
        let asset_a_id = PayloadId::of(&asset_a);
        let asset_b_id = PayloadId::of(&asset_b);

        // Shared 32-byte payload used as BOTH a single-atom LCM group in dep 0 AND an Engram table plane in dep 1!
        let engram_bytes = vec![0x6Au8; 32];
        let engram_id = PayloadId::of(&engram_bytes);
        let engram_path = scratch.path().join("engram.bin");
        fs::write(&engram_path, &engram_bytes).unwrap();
        let dep1_weight = vec![0x7Bu8; 32];
        let dep1_weight_id = PayloadId::of(&dep1_weight);
        let dep1_weight_path = scratch.path().join("dep1_w.bin");
        fs::write(&dep1_weight_path, &dep1_weight).unwrap();

        let mk_engram = |rows: u64, width: u32| pwire::Engram {
            token_map: vec![0, 1],
            pad_token_id: 0,
            compressed_vocabulary: 2,
            tables: vec![pwire::EngramTable {
                layer: 0,
                rows,
                embedding_width: width,
                scale_block: 0,
                encoding: pwire::engram_table::Encoding::Bf16 as i32,
                global_scale: 0.0,
                weight_buffer: "engram_w".into(),
                hash_buffer: "engram_h".into(),
                ready_event: "engram_e".into(),
                hash: Some(pwire::EngramHash {
                    method: pwire::engram_hash::Method::XorModulo as i32,
                    orders: vec![2],
                    multipliers: vec![3, 5],
                    primes: vec![rows],
                    offsets: vec![0],
                }),
                weights: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: engram_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: engram_bytes.len() as u64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                scales: None,
                shards: vec![],
                ..Default::default()
            }],
        };

        let mk_prep = |rev: &str| runtime::PreparationManifest {
            version: helios_core::runtime_core::PREPARATION_MANIFEST_VERSION,
            recipe: "test-recipe".into(),
            checkpoint_repository: "t/model".into(),
            checkpoint_revision: rev.into(),
            ..Default::default()
        };

        let mk_special_core = |name: &str,
                               dep_id: &str,
                               prep_rev: &str,
                               engram: Option<pwire::Engram>,
                               with_lcm_atom: bool,
                               with_prepared_weights: bool|
         -> PathBuf {
            let dir = scratch.path().join(name);
            fs::create_dir_all(&dir).unwrap();
            let (weight_id, weight_path, atoms) = if with_lcm_atom {
                let atoms = extract_atoms(
                    &atom_dir,
                    &[make_view("engram.alias_atom", "g", 0x1000, 32, Some(PartitionSpec::Opaque))],
                    &[WeightAllocationInput {
                        name: "weights".into(),
                        address: 0x1000,
                        nbytes: 32,
                    }],
                    &retained,
                    &mut |_, off, dst| {
                        dst.copy_from_slice(&engram_bytes[off as usize..off as usize + dst.len()]);
                        Ok(())
                    },
                )
                .unwrap();
                (engram_id, engram_path.clone(), atoms)
            } else {
                (dep1_weight_id, dep1_weight_path.clone(), Vec::new())
            };

            let mut rank_payloads = vec![PublishPayload {
                role: pwire::PayloadRole::Weights,
                relative: format!("weights/{name}-w.safetensors"),
                source: if with_lcm_atom {
                    atom_blob_source(&atom_dir, weight_id, 32).unwrap()
                } else {
                    PayloadSource::from_file(&weight_path, 32)
                },
                id: weight_id,
                tensor: None,
            }];
            let dep_payloads = if engram.is_some() && weight_id != engram_id {
                vec![PublishPayload {
                    role: pwire::PayloadRole::Weights,
                    relative: "weights/engram-0-weights.safetensors".into(),
                    source: PayloadSource::from_file(&engram_path, 32),
                    id: engram_id,
                    tensor: None,
                }]
            } else {
                vec![]
            };
            let _ = &mut rank_payloads;
            let prepared_weights = with_prepared_weights.then(|| pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![pwire::PreparedWeightView {
                    name: "legacy.w".into(),
                    group: "g".into(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 32,
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![32],
                    stride: vec![1],
                    ..Default::default()
                }],
                ..Default::default()
            });
            let rank = pwire::RankBody {
                rank: 0,
                deployment_id: dep_id.into(),
                context: Some(Default::default()),
                allocations: vec![pwire::Allocation {
                    name: "weights".into(),
                    nbytes: 32,
                    alignment: 256,
                    ..Default::default()
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "weights".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: weight_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 32,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                }],
                graphs: vec![pwire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                prepared_weights,
                ..Default::default()
            };
            let runtime_contract = runtime::ServingContract {
                model_id: "t/model".into(),
                identity: "t/model".into(),
                max_sequence_tokens: 8,
                prefill_chunk_size: 1,
                pages: 1,
                state_rows: 1,
                page_tokens: 1,
                model_contract: Some(runtime::ModelContract {
                    vocabulary: 8,
                    graphs: vec![runtime::GraphContract {
                        graph: "decode".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            };
            let req = PublishRequest {
                core: pwire::CoreBody {
                    model_identity: "t/model".into(),
                    hardware_identity: "sm120".into(),
                    frontend: Some(runtime::FrontendSettings::default()),
                    sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                    publisher: Some(pwire::PublisherMetadata {
                        namespace: "t".into(),
                        official_source: "https://huggingface.co/t/model".into(),
                        ..Default::default()
                    }),
                    assets: vec![
                        pwire::FrontendAsset {
                            name: "foo_bar".into(),
                            payload: Some(pwire::PayloadUse {
                                slice: Some(pwire::PayloadSlice {
                                    payload_id: asset_a_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: asset_a.len() as u64,
                                }),
                                role: pwire::PayloadRole::Frontend as i32,
                            }),
                            sha256: asset_a_id.as_bytes().to_vec(),
                        },
                        pwire::FrontendAsset {
                            name: "foo-bar".into(),
                            payload: Some(pwire::PayloadUse {
                                slice: Some(pwire::PayloadSlice {
                                    payload_id: asset_b_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: asset_b.len() as u64,
                                }),
                                role: pwire::PayloadRole::Frontend as i32,
                            }),
                            sha256: asset_b_id.as_bytes().to_vec(),
                        },
                    ],
                    ..Default::default()
                },
                payloads: vec![
                    PublishPayload {
                        role: pwire::PayloadRole::Frontend,
                        relative: String::new(),
                        source: PayloadSource::from_file(&asset_a_path, asset_a.len() as u64),
                        id: asset_a_id,
                        tensor: Some("frontend.foo-bar".into()),
                    },
                    PublishPayload {
                        role: pwire::PayloadRole::Frontend,
                        relative: String::new(),
                        source: PayloadSource::from_file(&asset_b_path, asset_b.len() as u64),
                        id: asset_b_id,
                        tensor: Some("frontend.foo-bar-alt".into()),
                    },
                ],
                deployments: vec![PublishDeployment {
                    body: pwire::DeploymentBody {
                        deployment_id: dep_id.into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 1,
                        contract: Some(runtime_contract),
                        engram,
                        preparation: Some(mk_prep(prep_rev)),
                        ..Default::default()
                    },
                    ranks: vec![PublishRank {
                        body: rank,
                        payloads: rank_payloads,
                        resources: vec![PublishResource {
                            kind: pwire::ExecutableKind::Graph,
                            path: graph_path.clone(),
                            nbytes: 21,
                        }],
                    }],
                    payloads: dep_payloads,
                }],
                core_id: [if with_lcm_atom { 31 } else { 32 }; 32],
                public_key: publisher.public_key().try_into().unwrap(),
                accepted: "t".into(),
                no_weights: false,
            };
            payload_export::publish(&req, publisher.signing_key(), Destination::Directory(&dir))
                .unwrap();
            if with_lcm_atom {
                write_rank_manifest(&dir, 0, &atoms).unwrap();
            }
            dir
        };

        let dep_lcm = mk_special_core(
            "sp-lcm",
            "sm120-tp1-a",
            "rev-1",
            Some(mk_engram(4, 4)),
            true,
            false,
        );
        let dep_non_lcm = mk_special_core(
            "sp-non-lcm",
            "sm120-tp1-b",
            "rev-1",
            Some(mk_engram(4, 4)),
            false,
            true,
        );
        let dep_bad_prep = mk_special_core(
            "sp-bad-prep",
            "sm120-tp1-c",
            "rev-2",
            Some(mk_engram(4, 4)),
            false,
            false,
        );
        let dep_bad_engram = mk_special_core(
            "sp-bad-engram",
            "sm120-tp1-d",
            "rev-1",
            Some(mk_engram(8, 2)),
            false,
            false,
        );

        // Mismatched preparation manifest is rejected.
        let prep_err = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[dep_lcm.clone(), dep_bad_prep],
            output: &scratch.path().join("out-bad-prep"),
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap_err()
        .to_string();
        assert!(prep_err.contains("preparation semantics"), "{prep_err}");

        // Mismatched Engram semantics is rejected.
        let eng_err = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[dep_lcm.clone(), dep_bad_engram],
            output: &scratch.path().join("out-bad-engram"),
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap_err()
        .to_string();
        assert!(eng_err.contains("engram semantics"), "{eng_err}");

        // Compatible assembly succeeds with:
        // - Engram plane colliding with single-atom packed group PayloadId resolved cleanly,
        // - colliding frontend.<name> assets deduplicated without conflict,
        // - non-LCM deployment preserving prepared_weights / compressed_prepared_weights!
        let ok_out = scratch.path().join("out-special-ok");
        assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[dep_lcm, dep_non_lcm],
            output: &ok_out,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap();

        let ok_meta = Metadata::open(&ok_out).unwrap();
        let v_non_lcm = protection::verify_metadata(
            &ok_meta,
            std::slice::from_ref(&pub_info),
            Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(v_non_lcm.deployment().unwrap().deployment_id, "sm120-tp1-b");
        assert!(
            v_non_lcm.ranks()[0].prepared_weights.is_some()
                || v_non_lcm.ranks()[0].compressed_prepared_weights.is_some(),
            "non-LCM rank lost prepared_weights metadata"
        );
        let required = reader::required_payloads(&v_non_lcm).unwrap();
        ok_meta
            .payloads(v_non_lcm.catalog(), required.iter().map(Vec::as_slice))
            .unwrap()
            .verify()
            .unwrap();
    }

    #[test]
    #[ignore = "invoked with FLARE_LCM_CUDA_TEST_SPEC on assigned CUDA GPUs"]
    fn verify_unified_lcm_core_loads_and_replays_on_cuda() {
        use helios_core::{
            ReplayWorker,
            runtime_core::{NativeResources, Publisher as RuntimePublisher},
        };
        use std::time::Duration;

        #[derive(Deserialize)]
        struct ExpectedSlice {
            name: String,
            allocation: String,
            offset: usize,
            path: PathBuf,
        }
        #[derive(Deserialize)]
        struct RankSpec {
            rank: u32,
            device: i32,
            expected_slices: Vec<ExpectedSlice>,
            expected_output_allocation: String,
            expected_output_offset: usize,
            expected_output_path: PathBuf,
        }
        #[derive(Deserialize)]
        struct DeploymentSpec {
            deployment_index: usize,
            deployment_id: String,
            ranks: Vec<RankSpec>,
        }
        #[derive(Deserialize)]
        struct TestSpec {
            core: PathBuf,
            namespace: String,
            public_key: Vec<u8>,
            development: bool,
            deployments: Vec<DeploymentSpec>,
        }

        let spec_path = std::env::var("FLARE_LCM_CUDA_TEST_SPEC")
            .expect("FLARE_LCM_CUDA_TEST_SPEC must point to the CUDA test spec JSON");
        let spec: TestSpec =
            serde_json::from_slice(&fs::read(&spec_path).expect("read CUDA test spec")).unwrap();
        let publisher = RuntimePublisher {
            name: spec.namespace.clone(),
            namespace: spec.namespace.clone(),
            public_key: spec
                .public_key
                .as_slice()
                .try_into()
                .expect("32-byte Ed25519 public key"),
            development: spec.development,
        };

        for dep in &spec.deployments {
            for rank in &dep.ranks {
                let owner = unsafe {
                    NativeResources::load_selected(
                        &spec.core,
                        std::slice::from_ref(&publisher),
                        Selection::Deployment {
                            deployment: dep.deployment_index,
                            rank: Some(rank.rank),
                        },
                        &spec.namespace,
                        true,
                        rank.device,
                    )
                }
                .unwrap_or_else(|err| {
                    panic!(
                        "NativeResources::load_selected failed for {} rank {} on device {}: {err}",
                        dep.deployment_id, rank.rank, rank.device
                    )
                });

                // 1. Verify byte-exact device allocation reconstruction after cuMemcpyHtoDAsync_v2
                //    and 2D/3D cuMemcpy2DAsync_v2 scatter on live GPU memory.
                let mut downloaded: BTreeMap<String, Vec<u8>> = BTreeMap::new();
                for slice_spec in &rank.expected_slices {
                    let alloc = match downloaded.get(&slice_spec.allocation) {
                        Some(bytes) => bytes,
                        None => {
                            let bytes = owner.download(&slice_spec.allocation).unwrap_or_else(|err| {
                                panic!(
                                    "download allocation {} failed for {} rank {}: {err}",
                                    slice_spec.allocation, dep.deployment_id, rank.rank
                                )
                            });
                            downloaded
                                .entry(slice_spec.allocation.clone())
                                .or_insert(bytes)
                        }
                    };
                    let expected = fs::read(&slice_spec.path).unwrap();
                    let actual = &alloc[slice_spec.offset..slice_spec.offset + expected.len()];
                    assert_eq!(
                        actual,
                        expected.as_slice(),
                        "GPU weight slice {} mismatch for {} rank {}",
                        slice_spec.name,
                        dep.deployment_id,
                        rank.rank
                    );
                }

                // 2. Replay the captured CUDA graph through Helios ReplayWorker and verify bit-exact output.
                let worker = unsafe { ReplayWorker::new(owner.graph_bundle(), 1) }.unwrap();
                let ticket = worker.submit(0, 1).unwrap();
                let completion = worker
                    .poll(Duration::from_secs(30))
                    .unwrap()
                    .expect("CUDA graph replay timed out");
                assert_eq!(completion.ticket, ticket);
                if let Some(err) = completion.error {
                    panic!(
                        "CUDA graph replay error for {} rank {}: {err}",
                        dep.deployment_id, rank.rank
                    );
                }
                let shutdown = worker.close();
                assert!(shutdown.drained, "ReplayWorker did not drain cleanly");
                if let Some(err) = shutdown.error {
                    panic!(
                        "ReplayWorker close error for {} rank {}: {err}",
                        dep.deployment_id, rank.rank
                    );
                }

                let actual_alloc = owner.download(&rank.expected_output_allocation).unwrap();
                let expected_out = fs::read(&rank.expected_output_path).unwrap();
                let slice = &actual_alloc
                    [rank.expected_output_offset..rank.expected_output_offset + expected_out.len()];
                assert_eq!(
                    slice,
                    expected_out.as_slice(),
                    "replayed CUDA graph output mismatch for {} rank {}",
                    dep.deployment_id,
                    rank.rank
                );
                drop(owner);
            }
        }
    }

    #[test]
    fn cross_tp_canonical_engram_shards_deduplicate_across_tp1_tp2_tp4() {
        use crate::export::FileSource;

        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let (publisher, pub_info) = test_publisher();

        // Prepare 4 canonical Engram shards (rows 0..4, 4..8, 8..12, 12..16; FP8 256B weights + 8B scales).
        let rows_per_shard = 4u64;
        let weight_bytes = rows_per_shard * 256;
        let scale_bytes = rows_per_shard * 8;
        let mut shard_w_ids = Vec::new();
        let mut shard_s_ids = Vec::new();
        for pos in 0..4u8 {
            let w: Vec<u8> = (0..weight_bytes as usize)
                .map(|i| pos.wrapping_mul(37).wrapping_add((i % 251) as u8))
                .collect();
            let s: Vec<u8> = (0..scale_bytes as usize)
                .map(|i| pos.wrapping_mul(53).wrapping_add((i % 199) as u8))
                .collect();
            let w_id = PayloadId::of(&w);
            let s_id = PayloadId::of(&s);
            let w_raw = scratch.path().join(format!("shard-{pos}-w.bin"));
            let s_raw = scratch.path().join(format!("shard-{pos}-s.bin"));
            fs::write(&w_raw, &w).unwrap();
            fs::write(&s_raw, &s).unwrap();
            store_pieces_as_atom_blob(
                &atom_dir,
                &[FileSource {
                    path: w_raw,
                    offset: 0,
                    nbytes: weight_bytes,
                }],
                w_id,
                weight_bytes,
            )
            .unwrap();
            store_pieces_as_atom_blob(
                &atom_dir,
                &[FileSource {
                    path: s_raw,
                    offset: 0,
                    nbytes: scale_bytes,
                }],
                s_id,
                scale_bytes,
            )
            .unwrap();
            shard_w_ids.push(w_id);
            shard_s_ids.push(s_id);
        }

        let shared_weight = vec![0x42u8; 32];
        let shared_weight_id = PayloadId::of(&shared_weight);
        let shared_raw = scratch.path().join("shared-w.bin");
        fs::write(&shared_raw, &shared_weight).unwrap();
        store_pieces_as_atom_blob(
            &atom_dir,
            &[FileSource {
                path: shared_raw,
                offset: 0,
                nbytes: 32,
            }],
            shared_weight_id,
            32,
        )
        .unwrap();

        let graph_path = scratch.path().join("graph.bin");
        fs::write(&graph_path, b"synthetic-graph-bytes").unwrap();

        let publish_tp = |dep_id: &str, world: u32, shard_ranks: [u32; 4]| -> PathBuf {
            let dir = scratch.path().join(dep_id);
            fs::create_dir_all(&dir).unwrap();
            let mut dep_payloads = Vec::new();
            let mut shards = Vec::new();
            for (pos, rank) in shard_ranks.into_iter().enumerate() {
                let w_id = shard_w_ids[pos];
                let s_id = shard_s_ids[pos];
                dep_payloads.push(PublishPayload {
                    role: pwire::PayloadRole::Weights,
                    relative: format!("weights/shard-{pos:02}/engram-0-weights.safetensors"),
                    source: atom_blob_source(&atom_dir, w_id, weight_bytes).unwrap(),
                    id: w_id,
                    tensor: None,
                });
                dep_payloads.push(PublishPayload {
                    role: pwire::PayloadRole::Weights,
                    relative: format!("weights/shard-{pos:02}/engram-0-scales.safetensors"),
                    source: atom_blob_source(&atom_dir, s_id, scale_bytes).unwrap(),
                    id: s_id,
                    tensor: None,
                });
                shards.push(pwire::EngramTableShard {
                    rank,
                    first_row: pos as u64 * rows_per_shard,
                    rows: rows_per_shard,
                    weights: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: w_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: weight_bytes,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                    scales: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: s_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: scale_bytes,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                });
            }
            let engram = pwire::Engram {
                token_map: vec![0, 1, 2, 3],
                pad_token_id: 0,
                compressed_vocabulary: 4,
                tables: vec![pwire::EngramTable {
                    layer: 1,
                    rows: rows_per_shard * 4,
                    embedding_width: 256,
                    scale_block: 32,
                    encoding: pwire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                    weights: None,
                    scales: None,
                    hash: Some(pwire::EngramHash {
                        method: pwire::engram_hash::Method::XorModulo as i32,
                        orders: (2..=4u32).flat_map(|n| [n; 8]).collect(),
                        multipliers: vec![1, 3, 5, 7],
                        primes: vec![2; 24],
                        offsets: vec![0; 24],
                    }),
                    weight_buffer: "engram_1_weights".into(),
                    scale_buffer: "engram_1_scales".into(),
                    hash_buffer: "engram_1_hashes".into(),
                    ready_event: "engram_1_ready".into(),
                    request_buffer: "engram_1_requests".into(),
                    shards,
                    ..Default::default()
                }],
            };

            let ranks: Vec<PublishRank> = (0..world)
                .map(|rank| PublishRank {
                    body: pwire::RankBody {
                        rank,
                        deployment_id: dep_id.into(),
                        context: Some(Default::default()),
                        allocations: vec![pwire::Allocation {
                            name: "weights".into(),
                            nbytes: 32,
                            alignment: 256,
                            ..Default::default()
                        }],
                        initializers: vec![pwire::Initializer {
                            allocation: "weights".into(),
                            destination_offset: 0,
                            source: Some(pwire::PayloadUse {
                                slice: Some(pwire::PayloadSlice {
                                    payload_id: shared_weight_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: 32,
                                }),
                                role: pwire::PayloadRole::Weights as i32,
                            }),
                        }],
                        graphs: vec![pwire::Graph {
                            name: "decode".into(),
                            resource: 0,
                            node_count: 1,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                    payloads: vec![PublishPayload {
                        role: pwire::PayloadRole::Weights,
                        relative: format!("weights/shared/{dep_id}-r{rank}.safetensors"),
                        source: atom_blob_source(&atom_dir, shared_weight_id, 32).unwrap(),
                        id: shared_weight_id,
                        tensor: None,
                    }],
                    resources: vec![PublishResource {
                        kind: pwire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 21,
                    }],
                })
                .collect();

            let req = PublishRequest {
                core: pwire::CoreBody {
                    model_identity: "t/engram-lcm".into(),
                    hardware_identity: "sm120".into(),
                    frontend: Some(runtime::FrontendSettings::default()),
                    sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                    publisher: Some(pwire::PublisherMetadata {
                        namespace: "t".into(),
                        official_source: "https://huggingface.co/t/engram-lcm".into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                payloads: vec![],
                deployments: vec![PublishDeployment {
                    body: pwire::DeploymentBody {
                        deployment_id: dep_id.into(),
                        architecture: vec![12, 0],
                        tensor_parallel: world,
                        engram: Some(engram),
                        contract: Some(runtime::ServingContract {
                            model_id: "t/engram-lcm".into(),
                            identity: "t/engram-lcm".into(),
                            max_sequence_tokens: 8,
                            prefill_chunk_size: 1,
                            pages: 1,
                            state_rows: 1,
                            page_tokens: 1,
                            model_contract: Some(runtime::ModelContract {
                                vocabulary: 8,
                                graphs: vec![runtime::GraphContract {
                                    graph: "decode".into(),
                                    ..Default::default()
                                }],
                                ..Default::default()
                            }),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                    ranks,
                    payloads: dep_payloads,
                }],
                public_key: publisher.public_key().try_into().unwrap(),
                core_id: [dep_id.as_bytes()[dep_id.len() - 1]; 32],
                accepted: "t".into(),
                no_weights: false,
            };
            payload_export::publish(&req, publisher.signing_key(), Destination::Directory(&dir))
                .unwrap();
            dir
        };

        let tp1_dir = publish_tp("sm120-tp1", 1, [0, 0, 0, 0]);
        let tp2_dir = publish_tp("sm120-tp2", 2, [0, 0, 1, 1]);
        let tp4_dir = publish_tp("sm120-tp4", 4, [0, 1, 2, 3]);

        let out = scratch.path().join("unified-engram");
        let report = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[tp1_dir, tp2_dir, tp4_dir],
            output: &out,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap();
        assert_eq!(report.deployments, 3);

        // Verify all 8 canonical Engram planes are stored once under weights/shard-00..03/
        // with zero duplicates under deployments/.
        let meta = Metadata::open(&out).unwrap();
        let engram_files: BTreeSet<String> = meta
            .locations
            .locations
            .iter()
            .filter(|loc| loc.file.contains("engram-0-"))
            .map(|loc| loc.file.clone())
            .collect();
        let expected_files: BTreeSet<String> = (0..4)
            .flat_map(|pos| {
                [
                    format!("weights/shard-{pos:02}/engram-0-weights.safetensors"),
                    format!("weights/shard-{pos:02}/engram-0-scales.safetensors"),
                ]
            })
            .collect();
        assert_eq!(engram_files, expected_files);
        assert_eq!(
            meta.locations
                .locations
                .iter()
                .filter(|loc| loc.file.contains("engram"))
                .count(),
            8
        );
        assert!(
            !meta
                .locations
                .locations
                .iter()
                .any(|loc| loc.file.starts_with("deployments/") && loc.file.contains("engram"))
        );

        // Verify each deployment authenticates and every rank's closure references exact canonical shard bytes.
        for (dep_idx, (expected_world, expected_ranks)) in [
            (1u32, [0u32, 0, 0, 0]),
            (2u32, [0u32, 0, 1, 1]),
            (4u32, [0u32, 1, 2, 3]),
        ]
        .into_iter()
        .enumerate()
        {
            for rank in 0..expected_world {
                let verified = protection::verify_metadata(
                    &meta,
                    std::slice::from_ref(&pub_info),
                    Selection::Deployment {
                        deployment: dep_idx,
                        rank: Some(rank),
                    },
                )
                .unwrap();
                let engram = verified.deployment().unwrap().engram.clone().unwrap();
                verified.authorize("t").unwrap();
                let shards = &engram.tables[0].shards;
                assert_eq!(
                    shards.iter().map(|s| s.rank).collect::<Vec<_>>(),
                    expected_ranks
                );
                let expected_positions: Vec<usize> = expected_ranks
                    .iter()
                    .enumerate()
                    .filter_map(|(pos, &r)| (r == rank).then_some(pos))
                    .collect();
                for pos in expected_positions {
                    let w_slice = shards[pos].weights.as_ref().unwrap().slice.as_ref().unwrap();
                    let s_slice = shards[pos].scales.as_ref().unwrap().slice.as_ref().unwrap();
                    assert_eq!(
                        w_slice.payload_id.as_slice(),
                        shard_w_ids[pos].as_bytes().as_slice()
                    );
                    assert_eq!(
                        s_slice.payload_id.as_slice(),
                        shard_s_ids[pos].as_bytes().as_slice()
                    );
                }
            }
        }
    }

    #[test]
    fn assemble_lcm_deployments_excluding_filters_selected_and_validates_errors() {
        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let (publisher, pub_info) = test_publisher();

        let shared_buf = vec![0x11u8; 64];
        let views = vec![make_view(
            "shared.weight",
            "layer-0",
            0x1000,
            64,
            Some(PartitionSpec::Replicated),
        )];
        let alloc = vec![WeightAllocationInput {
            name: "weights".into(),
            address: 0x1000,
            nbytes: shared_buf.len() as u64,
        }];
        let retained = BTreeSet::from(["weights"]);
        let atoms = extract_atoms(&atom_dir, &views, &alloc, &retained, &mut |_, off, dst| {
            dst.copy_from_slice(&shared_buf[off as usize..off as usize + dst.len()]);
            Ok(())
        })
        .unwrap();

        let tp1_dir = scratch.path().join("child-tp1");
        let tp2_dir = scratch.path().join("child-tp2");
        publish_synthetic_lcm_core(
            &tp1_dir,
            &atom_dir,
            &publisher,
            "sm120-tp1",
            &[shared_buf.clone()],
            &[atoms.clone()],
            b"tp1-state",
        );
        publish_synthetic_lcm_core(
            &tp2_dir,
            &atom_dir,
            &publisher,
            "sm120-tp2",
            &[shared_buf.clone(), shared_buf.clone()],
            &[atoms.clone(), atoms],
            b"tp2-state",
        );

        let sources = [tp1_dir, tp2_dir];

        // Excluding source 1's TP2 deployment leaves only source 0's TP1 deployment.
        let filtered_out = scratch.path().join("filtered-out");
        let report = assemble_lcm_deployments_excluding(
            &LcmAssembleRequest {
                sources: &sources,
                output: &filtered_out,
                publishers: std::slice::from_ref(&pub_info),
                accepted: "t",
                target_accepted: "t",
                key: publisher.signing_key(),
                fail_on_divergence: true,
            },
            &[(1, "sm120-tp2".to_owned())],
        )
        .unwrap();
        assert_eq!(report.deployments, 1);

        // Unmatched exclusion fails explicitly without writing output.
        let unmatched_out = scratch.path().join("unmatched-out");
        let err = assemble_lcm_deployments_excluding(
            &LcmAssembleRequest {
                sources: &sources,
                output: &unmatched_out,
                publishers: std::slice::from_ref(&pub_info),
                accepted: "t",
                target_accepted: "t",
                key: publisher.signing_key(),
                fail_on_divergence: true,
            },
            &[(0, "missing-dep".to_owned())],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("was not found in source cores"), "{err}");
        assert!(!unmatched_out.exists());

        // Excluding every deployment fails explicitly without writing output.
        let empty_out = scratch.path().join("empty-out");
        let err = assemble_lcm_deployments_excluding(
            &LcmAssembleRequest {
                sources: &sources,
                output: &empty_out,
                publishers: std::slice::from_ref(&pub_info),
                accepted: "t",
                target_accepted: "t",
                key: publisher.signing_key(),
                fail_on_divergence: true,
            },
            &[(0, "sm120-tp1".to_owned()), (1, "sm120-tp2".to_owned())],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("no remaining deployments after exclusions"), "{err}");
        assert!(!empty_out.exists());
    }

    #[test]
    fn multi_host_tp3_tp4_cluster_assembly_preserves_cluster_worlds_and_shares_lcm_shards() {
        let scratch = tempfile::tempdir().unwrap();
        let atom_dir = scratch.path().join("atoms");
        let tp3_dir = scratch.path().join("tp3");
        let tp4_dir = scratch.path().join("tp4");
        let out_dir = scratch.path().join("unified");

        let (publisher, pub_info) = test_publisher();
        let shared_w: Vec<u8> = (0u32..512).map(|i| (i.wrapping_mul(13) & 0xff) as u8).collect();
        let shards: Vec<Vec<u8>> = (0..12u32)
            .map(|s| {
                (0u32..256)
                    .map(|i| ((s * 31 + i * 7) & 0xff) as u8)
                    .collect()
            })
            .collect();

        let build_ranks = |world: u32| -> (Vec<Vec<u8>>, Vec<Vec<LcmAtomRecord>>) {
            let per_rank = 12 / world;
            let mut bufs = Vec::new();
            let mut rank_atoms = Vec::new();
            for r in 0..world {
                let mut buf = shared_w.clone();
                let mut parts = Vec::new();
                for c in 0..per_rank {
                    let shard_idx = r * per_rank + c;
                    buf.extend_from_slice(&shards[shard_idx as usize]);
                    parts.push(PartitionPart {
                        shard_index: shard_idx,
                        byte_offset: (c as u64) * 256,
                        outer_rows: 1,
                        outer_stride_bytes: 256,
                        inner_count: 1,
                        inner_stride_bytes: 0,
                        atom_row_bytes: 256,
                    });
                }
                let alloc = WeightAllocationInput {
                    name: "weights".into(),
                    address: 0x1000,
                    nbytes: buf.len() as u64,
                };
                let views = vec![
                    make_view(
                        "norm.weight",
                        "shared",
                        0x1000,
                        shared_w.len() as u64,
                        Some(PartitionSpec::Replicated),
                    ),
                    make_view(
                        "proj.weight",
                        "layer-0",
                        0x1000 + shared_w.len() as u64,
                        (per_rank as u64) * 256,
                        Some(PartitionSpec::Partitioned {
                            lcm_shards: 12,
                            parts,
                        }),
                    ),
                ];
                let retained = BTreeSet::from(["weights"]);
                let records = extract_atoms(
                    &atom_dir,
                    &views,
                    &[alloc],
                    &retained,
                    &mut |_alloc, off, out| {
                        let start = off as usize;
                        out.copy_from_slice(&buf[start..start + out.len()]);
                        Ok(())
                    },
                )
                .unwrap();
                bufs.push(buf);
                rank_atoms.push(records);
            }
            (bufs, rank_atoms)
        };

        let (tp3_bufs, tp3_atoms) = build_ranks(3);
        let (tp4_bufs, tp4_atoms) = build_ranks(4);

        publish_synthetic_lcm_core_with_cluster(
            &tp3_dir,
            &atom_dir,
            &publisher,
            "sm120-tp3-cluster",
            &tp3_bufs,
            &tp3_atoms,
            b"tp3-state",
            Some(runtime::Cluster {
                world: 3,
                export_id: "exp-tp3".into(),
            }),
        );
        publish_synthetic_lcm_core_with_cluster(
            &tp4_dir,
            &atom_dir,
            &publisher,
            "sm120-tp4-cluster",
            &tp4_bufs,
            &tp4_atoms,
            b"tp4-state",
            Some(runtime::Cluster {
                world: 4,
                export_id: "exp-tp4".into(),
            }),
        );

        let report = assemble_lcm_deployments(&LcmAssembleRequest {
            sources: &[tp3_dir, tp4_dir],
            output: &out_dir,
            publishers: std::slice::from_ref(&pub_info),
            accepted: "t",
            target_accepted: "t",
            key: publisher.signing_key(),
            fail_on_divergence: true,
        })
        .unwrap();

        assert_eq!(report.deployments, 2);
        assert!(report.divergences.is_empty());
        assert_eq!(report.shared_bytes, shared_w.len() as u64);
        assert_eq!(report.shard_bytes, 12 * 256);
        assert_eq!(report.per_tp_bytes, 0);

        let metadata = Metadata::open(&out_dir).unwrap();
        let mut seen = BTreeMap::new();
        for dep_idx in 0..2 {
            let verified = protection::verify_metadata(
                &metadata,
                std::slice::from_ref(&pub_info),
                Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )
            .unwrap();
            let dep = verified.deployment().unwrap();
            let cluster = dep.cluster.as_ref().expect("cluster metadata preserved");
            seen.insert(
                dep.deployment_id.clone(),
                (dep.tensor_parallel, cluster.world, cluster.export_id.clone(), verified.ranks().len()),
            );
        }
        assert_eq!(
            seen.get("sm120-tp3-cluster"),
            Some(&(3, 3, "exp-tp3".to_string(), 3))
        );
        assert_eq!(
            seen.get("sm120-tp4-cluster"),
            Some(&(4, 4, "exp-tp4".to_string(), 4))
        );
    }
}
