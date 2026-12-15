/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable payload model cache: content-addressed objects, published directory
//! entries, process-owned leases, and crash-safe reclamation.
//!
//! ```text
//! blobs/<payload-sha256>.safetensors            payload-format companions
//! blobs/legacy/<container-sha256>.safetensors   legacy immutable containers
//! models/<model-key>/<entry-id>/...             published directory entries
//! refs/<model-key>                              mutable selection of one entry
//! sources/<selector-sha256>                    acquisition selectors to entries
//! staging/{trees,incoming,wrapped}/<txn>        unpublished work
//! locks/{publication,models,entries,blobs,staging}/...  stable lock inodes
//! ```
//!
//! A published entry is a complete directory canonical form whose companions are
//! hardlinks to immutable objects, so entries share one copy of each payload.
//! Leases are process-owned file locks released by the kernel on process death.
//! Reachability follows published entries and live staging trees, never a ref.
//!
//! Lock order is publication, then object, then model or entry: publishers and
//! object holders take `publication` shared, and collection takes it exclusive,
//! so a reachability snapshot cannot race an install or a staging link.

use prost::Message as _;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ring::digest::{Context as DigestContext, SHA256};

use super::{PayloadId, invalid, progress, protection, reader, schema::{self, wire}};

#[cfg(test)]
type HardLinkHook = Box<dyn Fn(&Path, &Path) -> io::Result<()>>;

#[cfg(test)]
thread_local! {
    static PAYLOAD_OPENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HARDLINK_HOOK: std::cell::RefCell<Option<HardLinkHook>> =
        const { std::cell::RefCell::new(None) };
}
use crate::Result;
use crate::core::container::{
    COMPANION_TENSOR, Container, PAYLOAD_FORMAT, PreverifiedInode, Slice, Source, Writer,
    companion_prefix, link_companion_verified, link_companion_wrapper,
    open_relative, validate_relative_path, verify_companion, write_companion,
};

const MAX_NAME: usize = 128;

/// Top-level directories owned by a [`Root`] cache layout.
pub const ROOT_DIRECTORIES: &[&str] = &[
    "blobs", "models", "refs", "sources", "origins", "staging", "locks",
];

static TRANSACTION: AtomicU64 = AtomicU64::new(0);

/// Lossless, filesystem-safe cache namespace for a model identity.
///
/// `_` is escaped first, then every byte outside `[A-Za-z0-9.-]` becomes `_XX`,
/// so distinct identities (including `a/b`, `a_2Fb`, and `a%2Fb`) never collide.
/// The encoded form fits the name limit the cache validator enforces.
pub fn model_key(identity: &str) -> Result<String> {
    if identity.is_empty() {
        return Err("model identity is empty".into());
    }
    if identity == "." || identity == ".." {
        return Err("model identity is not a usable cache name".into());
    }
    let mut key = String::with_capacity(identity.len());
    for byte in identity.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'.' || byte == b'-' {
            key.push(byte as char);
        } else {
            key.push('_');
            key.push(
                char::from_digit(u32::from(byte >> 4), 16)
                    .unwrap()
                    .to_ascii_uppercase(),
            );
            key.push(
                char::from_digit(u32::from(byte & 0xf), 16)
                    .unwrap()
                    .to_ascii_uppercase(),
            );
        }
    }
    validate_name(&key, "model key")?;
    Ok(key)
}

/// Summary for a legacy container entry, read from its unverified metadata document.
fn legacy_summary(root: &Root, entry: &Entry) -> Result<EntrySummary> {
    let value = crate::runtime_core::unverified_metadata(
        &root.primary(entry)?,
        crate::runtime_core::InspectionOptions::default(),
        None,
    )?;
    let model = value.get("model").cloned().unwrap_or_default();
    let model_identity = model
        .get("identity")
        .and_then(|value| value.as_str())
        .or_else(|| model.get("model_id").and_then(|value| value.as_str()))
        .unwrap_or("")
        .to_owned();
    let hardware_identity = value
        .get("core")
        .and_then(|core| core.get("architecture"))
        .map(|value| value.to_string())
        .unwrap_or_default();
    let ranks = value
        .get("ranks")
        .and_then(|ranks| ranks.as_array())
        .map_or(0, |ranks| ranks.len()) as u32;
    let cache = value.get("cache").cloned().unwrap_or_default();
    Ok(EntrySummary {
        form: "legacy",
        format_version: value["core"]["format_version"]
            .as_u64()
            .and_then(|version| u32::try_from(version).ok())
            .ok_or("invalid legacy model index version")?,
        model_identity,
        hardware_identity,
        deployments: vec![DeploymentSummary {
            id: "legacy".into(),
            tensor_parallel: ranks,
            ready: true,
            pages: cache.get("pages").and_then(|value| value.as_u64()),
            state_rows: cache.get("state_rows").and_then(|value| value.as_u64()),
            max_sequence_tokens: model
                .get("max_sequence_tokens")
                .and_then(|value| value.as_u64()),
            prefill_chunk_size: model
                .get("prefill_chunk_size")
                .and_then(|value| value.as_u64()),
        }],
        logical_bytes: 0,
        payloads: 0,
    })
}

/// Decode a cache model key back to its model identity.
///
/// The encoding is reversible (`_XX` per escaped byte); a key that does not round-trip through
/// [`model_key`] is rejected, so display never invents an identity.
pub fn model_identity(key: &str) -> Result<String> {
    let bytes = key.as_bytes();
    // Decode to bytes, not chars: `model_key` escapes UTF-8 bytes, so a multi-byte
    // identity must be reassembled before it is interpreted as text.
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'_' {
            let hex = |value: u8| -> Option<u8> {
                match value {
                    b'0'..=b'9' => Some(value - b'0'),
                    b'A'..=b'F' => Some(value - b'A' + 10),
                    _ => None,
                }
            };
            let (Some(high), Some(low)) = (
                bytes.get(index + 1).copied().and_then(hex),
                bytes.get(index + 2).copied().and_then(hex),
            ) else {
                return Err(format!("cache key {key:?} is not a model key").into());
            };
            decoded.push(high << 4 | low);
            index += 3;
        } else {
            decoded.push(byte);
            index += 1;
        }
    }
    let identity = String::from_utf8(decoded)
        .map_err(|_| crate::Error::from(format!("cache key {key:?} is not a model key")))?;
    if model_key(&identity)? != key {
        return Err(format!("cache key {key:?} is not a model key").into());
    }
    Ok(identity)
}

/// An immutable payload object retained in the object store.
///
/// The shared object lock keeps the store entry reachable until the handle is
/// dropped, so collection cannot unlink a blob between installation and the
/// staging link that makes it part of an entry.
#[derive(Clone)]
pub struct PayloadObject {
    id: PayloadId,
    path: PathBuf,
    slice: Slice,
    _guard: Arc<Lock>,
}

impl PayloadObject {
    pub fn id(&self) -> PayloadId {
        self.id
    }

    pub fn length(&self) -> u64 {
        self.slice.len()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Pinned handle to the object file, valid while this object lives.
    pub fn file(&self) -> &Arc<File> {
        self.slice.file()
    }

    /// Payload bytes as a pinned slice; callers bound their own reads.
    pub fn slice(&self) -> &Slice {
        &self.slice
    }
}

/// The configured cache root.
/// Filename prefix reserved for metadata-only temporary files (verification markers and rank
/// sentinels) atomically renamed inside published entries or leased staging trees.
///
/// `Root::collect` skips `NotFound` errors exclusively for files bearing this prefix so concurrent
/// metadata updates never abort garbage collection while payload blobs and companion hardlinks
/// retain strict reachability error propagation.
pub const METADATA_TEMP_PREFIX: &str = ".flare-meta-tmp-";

#[derive(Clone)]
pub struct Root {
    root: PathBuf,
}

fn located_payload_ids(metadata: &reader::Metadata) -> BTreeSet<Vec<u8>> {
    metadata
        .locations
        .locations
        .iter()
        .map(|location| location.payload_id.clone())
        .collect()
}

fn core_asset_payloads(verified: &protection::VerifiedCore) -> BTreeSet<Vec<u8>> {
    verified
        .core()
        .assets
        .iter()
        .filter_map(|asset| asset.payload.as_ref())
        .filter_map(|use_| use_.slice.as_ref())
        .map(|slice| slice.payload_id.clone())
        .collect()
}

/// Choose one deterministic, unique companion path for a payload location.
///
/// Directory cores normally place one payload per companion. A size-sharded
/// container may place several payload tensors in one file; those locations keep
/// the container directory and name but gain a tensor-derived leaf. Packed
/// locations use their packed tensor mapping. Collisions append the payload
/// identity, so different payloads never target one entry path.
fn companion_name(
    file: &str,
    tensor: &str,
    identity: PayloadId,
    used: &mut BTreeSet<String>,
) -> Result<String> {
    let primary = "model.safetensors";
    let candidate = crate::core::container::normalized_payload_companion(file, tensor, identity);
    if candidate != primary
        && crate::core::container::validate_relative_path(&candidate).is_ok()
        && !crate::core::container::path_conflicts(&candidate, used)
    {
        used.insert(candidate.clone());
        return Ok(candidate);
    }
    let (parent, name) = match candidate.rsplit_once('/') {
        Some((parent, name)) => (parent, name),
        None => ("", candidate.as_str()),
    };
    let stem = name.strip_suffix(".safetensors").unwrap_or(name);
    let fallback = if parent.is_empty() {
        format!("{stem}-{}.safetensors", identity.to_hex())
    } else {
        format!("{parent}/{stem}-{}.safetensors", identity.to_hex())
    };
    if fallback != primary
        && crate::core::container::validate_relative_path(&fallback).is_ok()
        && !crate::core::container::path_conflicts(&fallback, used)
    {
        used.insert(fallback.clone());
        return Ok(fallback);
    }
    let fallback = format!("companions/{}", identity.file_name());
    if !crate::core::container::path_conflicts(&fallback, used) {
        used.insert(fallback.clone());
        return Ok(fallback);
    }
    Err(format!("cannot assign a unique companion path to payload {identity}").into())
}

impl Root {
}

/// Process-owned staging directory pinning cached blobs across an acquisition plan.
///
/// One exclusive staging lock keeps every hardlinked blob reachable to [`Root::collect`]
/// without holding per-blob lock or data file descriptors open during network transfer.
struct PlanPins {
    directory: PathBuf,
    _transaction: Transaction,
}

impl PlanPins {
    fn new(root: &Root) -> Result<Self> {
        let transaction = Transaction::begin(root)?;
        let directory = transaction.staging_file("trees")?;
        fs::create_dir_all(&directory).map_err(failure)?;
        Ok(Self {
            directory,
            _transaction: transaction,
        })
    }

    fn pin(&self, id: PayloadId, blob: &Path) -> Result<PathBuf> {
        let destination = self.directory.join(id.file_name());
        match fs::hard_link(blob, &destination) {
            Ok(()) => Ok(destination),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(destination),
            Err(error) => Err(failure(error)),
        }
    }
}

impl Drop for PlanPins {
    fn drop(&mut self) {
        if let Ok(items) = read_dir(&self.directory) {
            for item in items {
                let _ = remove_file(&item);
            }
        }
        let _ = remove_tree(&self.directory);
    }
}

/// Resolved acquisition work for one authenticated core selection.
///
/// The plan owns the verified source, one staging pin lease over reused cached
/// objects, the selected catalog, and the minimal remote payload locations.
/// Fields are private so callers cannot present a plan built from different
/// metadata.
/// One remote companion file required by an acquisition plan, with its optional
/// external Hugging Face repository locator from unsigned `flare.locations`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RemoteFile {
    /// Relative companion path within the target repository and core layout.
    pub relative: String,
    /// Optional `(repository, commit_sha)` when the payload location names an
    /// external repository hint. An empty `repository` string names the core's
    /// own repository at `commit_sha`.
    pub external_repository: Option<(String, String)>,
}

pub struct AcquisitionPlan<'a> {
    source: CoreSource<'a>,
    required: BTreeMap<Vec<u8>, (PayloadId, u64)>,
    catalog: schema::Catalog,
    available: BTreeMap<PayloadId, PathBuf>,
    remote: BTreeMap<Vec<u8>, (String, String)>,
    remote_external: BTreeMap<Vec<u8>, (String, String)>,
    progress: Option<progress::AcquisitionProgress>,
    pins: Option<PlanPins>,
    adopt_companions: CompanionAdoption,
}

enum CompanionAdoption {
    Copy,
    All,
    OwnedFiles(HashSet<(u64, u64)>),
}

impl CompanionAdoption {
    fn allows(&self, slice: &Slice) -> bool {
        match self {
            Self::Copy => false,
            Self::All => cfg!(target_os = "linux"),
            Self::OwnedFiles(files) => super::container::file_identity(slice.file())
                .is_some_and(|identity| files.contains(&identity)),
        }
    }
}

impl AcquisitionPlan<'_> {
    /// On Linux, adopt canonical companion wrapper files from the source directory by
    /// hardlinking instead of copying when installing into the cache.
    ///
    /// Callers must own the synced source companion files and must not modify
    /// them after installation because adopted files become immutable cache
    /// objects. Non-canonical wrappers and cross-filesystem sources fall back
    /// to copying automatically.
    pub fn adopt_companions(mut self) -> Self {
        self.adopt_companions = CompanionAdoption::All;
        self
    }

    /// Adopt only companions backed by these completed, synced files. The caller
    /// owns the files and keeps them immutable for the lifetime of the plan.
    pub fn adopt_companions_from(mut self, files: impl IntoIterator<Item = PathBuf>) -> Self {
        self.adopt_companions = CompanionAdoption::OwnedFiles(
            files
                .into_iter()
                .filter_map(|path| {
                    let metadata = fs::symlink_metadata(&path).ok()?;
                    if !metadata.is_file() {
                        return None;
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        Some((metadata.dev(), metadata.ino()))
                    }
                    #[cfg(windows)]
                    {
                        use std::os::windows::fs::OpenOptionsExt;
                        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
                        let file = OpenOptions::new()
                            .read(true)
                            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                            .open(path)
                            .ok()?;
                        super::container::file_identity(&file)
                    }
                    #[cfg(not(any(unix, windows)))]
                    None
                })
                .collect(),
        );
        self
    }

    /// Minimal non-primary files that must be fetched before installation.
    pub fn remote_files(&self) -> Vec<String> {
        let files: BTreeSet<String> = self
            .remote
            .values()
            .filter(|(file, _)| !file.is_empty())
            .map(|(file, _)| file.clone())
            .collect();
        files.into_iter().collect()
    }

    /// Minimal non-primary files that must be fetched before installation,
    /// retaining any unsigned external repository hint for each companion file.
    pub fn remote_specs(&self) -> Vec<RemoteFile> {
        let mut specs = BTreeSet::new();
        for (id, (file, _)) in &self.remote {
            if file.is_empty() {
                continue;
            }
            specs.insert(RemoteFile {
                relative: file.clone(),
                external_repository: self.remote_external.get(id).cloned(),
            });
        }
        specs.into_iter().collect()
    }

    /// Rebind the plan to a transport copy whose primary and relative companion
    /// layout were relocated. The signed envelope and unsigned locations must
    /// match exactly before the plan can be installed.
    pub fn relocate_source(&mut self, primary: &Path) -> Result<()> {
        let relocated = reader::Metadata::open(primary)?;
        if relocated.envelope != self.source.metadata.envelope
            || relocated.locations != self.source.metadata.locations
        {
            return Err("relocated transport metadata differs from the planned core".into());
        }
        // Equal signed locations do not by themselves prove embedded frontend
        // asset bytes. Verify each distinct embedded payload against its whole
        // authenticated identity; asset uses may address a subrange, but the
        // payload digest always covers the complete stored tensor.
        let mut checked: BTreeSet<Vec<u8>> = BTreeSet::new();
        for verified in &self.source.verified {
            for asset in &verified.core().assets {
                let Some(slice) = asset.payload.as_ref().and_then(|use_| use_.slice.as_ref()) else {
                    continue;
                };
                if !checked.insert(slice.payload_id.clone()) {
                    continue;
                }
                let Some(location) = relocated
                    .locations
                    .locations
                    .iter()
                    .find(|location| location.payload_id == slice.payload_id)
                else {
                    continue;
                };
                if !location.file.is_empty() {
                    continue;
                }
                let length = verified.catalog().length(&slice.payload_id)?;
                let tensor = relocated.primary().tensor(&location.tensor)?;
                if tensor.len() != length {
                    return Err("relocated embedded asset has the wrong payload length".into());
                }
                let digest = tensor.digest_with(self.progress.as_ref())?;
                if let Some(progress) = &self.progress {
                    progress.record_local_source_bytes(tensor.len());
                }
                if digest
                    != PayloadId::from_bytes(
                        slice
                            .payload_id
                            .as_slice()
                            .try_into()
                            .map_err(|_| "embedded asset identity is not 32 bytes".to_string())?,
                    )
                {
                    return Err("relocated embedded asset bytes differ from their signed identity".into());
                }
            }
        }
        self.source.metadata = relocated;
        Ok(())
    }
}

impl Root {
    /// Resolve cache and remote acquisition work without opening any located source bytes.
    pub fn plan_acquisition<'a>(
        &self,
        source: CoreSource<'a>,
    ) -> Result<AcquisitionPlan<'a>> {
        self.plan_acquisition_with(source, None)
    }

    /// Resolve acquisition work with a shared progress handle. The handle can
    /// begin before Hub transport fetch and remains observable through install.
    pub fn plan_acquisition_with<'a>(
        &self,
        source: CoreSource<'a>,
        progress: Option<&progress::AcquisitionProgress>,
    ) -> Result<AcquisitionPlan<'a>> {
        let progress = progress.cloned();
        let ext_hints: BTreeMap<u32, (String, String)> = source
            .metadata
            .locations
            .external_repositories
            .iter()
            .map(|hint| (hint.id, (hint.repository.clone(), hint.commit_sha.clone())))
            .collect();
        let placed_external: BTreeMap<Vec<u8>, (String, String)> = source
            .metadata
            .locations
            .locations
            .iter()
            .filter_map(|location| {
                (location.external_repository_id != 0).then(|| {
                    ext_hints
                        .get(&location.external_repository_id)
                        .map(|hint| (location.payload_id.clone(), hint.clone()))
                })?
            })
            .collect();
        let placed: BTreeMap<Vec<u8>, (String, String)> = source
            .metadata
            .locations
            .locations
            .iter()
            .map(|location| {
                (
                    location.payload_id.clone(),
                    (location.file.clone(), location.tensor.clone()),
                )
            })
            .collect();
        let mut required: BTreeMap<Vec<u8>, (PayloadId, u64)> = BTreeMap::new();
        for verified in &source.verified {
            if !verified.is_executable() {
                return Err("installation requires a selected prepared deployment".into());
            }
            for id in reader::required_payloads(verified)? {
                let identity = PayloadId::from_bytes(
                    id.as_slice()
                        .try_into()
                        .map_err(|_| "payload identity is not 32 bytes".to_string())?,
                );
                let length = verified.catalog().length(&id)?;
                match required.entry(id) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert((identity, length));
                    }
                    std::collections::btree_map::Entry::Occupied(slot)
                        if slot.get().1 != length =>
                    {
                        return Err("selections disagree about a payload length".into());
                    }
                    std::collections::btree_map::Entry::Occupied(_) => {}
                }
            }
        }
        let mut catalog = schema::Catalog::new();
        for verified in &source.verified {
            for id in verified.catalog().ids() {
                let length = verified.catalog().length(id)?;
                catalog.insert(&wire::PayloadDescriptor {
                    id: id.to_vec(),
                    nbytes: length,
                })?;
            }
        }
        let publication = Lock::shared(self.publication_lock())?;
        let mut available_blobs: BTreeMap<PayloadId, PathBuf> = BTreeMap::new();
        for (id, &(identity, length)) in &required {
            let _ = id;
            if let Some(path) = self.cached_blob_path(identity, length)? {
                if let Some(progress) = &progress {
                    progress.record_local_source_bytes(length);
                }
                available_blobs.insert(identity, path);
            }
        }
        let mut remote: BTreeMap<Vec<u8>, (String, String)> = BTreeMap::new();
        for (id, &(identity, _)) in &required {
            if available_blobs.contains_key(&identity) {
                continue;
            }
            let Some(location) = placed.get(id.as_slice()) else {
                return Err(format!(
                    "payload {identity} is neither cached nor located by a selected deployment"
                )
                .into());
            };
            remote.insert(id.clone(), location.clone());
        }
        let mut available = BTreeMap::new();
        let pins = if available_blobs.is_empty() {
            None
        } else {
            let pins = PlanPins::new(self)?;
            for (identity, path) in available_blobs {
                let pinned = pins.pin(identity, &path)?;
                available.insert(identity, pinned);
            }
            Some(pins)
        };
        drop(publication);
        let remote_external: BTreeMap<Vec<u8>, (String, String)> = remote
            .keys()
            .filter_map(|id| placed_external.get(id).map(|hint| (id.clone(), hint.clone())))
            .collect();
        Ok(AcquisitionPlan {
            source,
            required,
            catalog,
            available,
            remote,
            remote_external,
            progress,
            pins,
            adopt_companions: CompanionAdoption::Copy,
        })
    }

    /// Install one resolved acquisition plan. No cached payload's source file is
    /// opened; remote and local locations are read only when installation needs
    /// their bytes. Cached objects retain their leases through entry publication.
    pub fn install_planned(
        &self,
        plan: AcquisitionPlan<'_>,
        model_key: &str,
        entry: &str,
    ) -> Result<Entry> {
        let staging = self.stage(model_key, entry)?;
        self.install_planned_into(plan, staging)
    }

    /// Install one plan into a caller-reserved staging tree. This is the shared
    /// publication boundary for Hub naming: the reservation from `stage_named`
    /// is retained through commit, so no caller-chosen entry string can race.
    pub fn install_planned_named(
        &self,
        plan: AcquisitionPlan<'_>,
        staging: Staging,
    ) -> Result<Entry> {
        if staging.root.path() != self.path() {
            return Err("staging tree belongs to another cache".into());
        }
        self.install_planned_into(plan, staging)
    }

    fn install_planned_into(
        &self,
        plan: AcquisitionPlan<'_>,
        staging: Staging,
    ) -> Result<Entry> {
        let AcquisitionPlan {
            source,
            required,
            catalog,
            available,
            remote,
            remote_external: _,
            progress,
            pins: _pins,
            adopt_companions,
        } = plan;
        let placed: BTreeMap<Vec<u8>, (String, String)> = source
            .metadata
            .locations
            .locations
            .iter()
            .map(|location| {
                (
                    location.payload_id.clone(),
                    (location.file.clone(), location.tensor.clone()),
                )
            })
            .collect();
        let mut present: BTreeSet<Vec<u8>> = BTreeSet::new();
        let mut locations = Vec::new();
        let mut used = BTreeSet::from(["model.safetensors".to_owned()]);
        for (identity, pinned_path) in available {
            let id = identity.as_bytes().to_vec();
            let (file, tensor) = placed.get(&id).cloned().unwrap_or_else(|| {
                (
                    format!("companions/{}", identity.file_name()),
                    COMPANION_TENSOR.to_string(),
                )
            });
            if file.is_empty() && source.asset_payloads.contains(&id) {
                present.insert(id.clone());
                locations.push(wire::PayloadLocation {
                    payload_id: id,
                    file,
                    tensor,
                    external_repository_id: 0,
                });
                continue;
            }
            let companion = companion_name(&file, &tensor, identity, &mut used)?;
            staging.link_path(&pinned_path, identity, &companion)?;
            present.insert(id.clone());
            locations.push(wire::PayloadLocation {
                payload_id: id,
                file: companion,
                tensor: COMPANION_TENSOR.to_string(),
                external_repository_id: 0,
            });
        }
        let remote_ids: BTreeSet<Vec<u8>> = remote.keys().cloned().collect();
        if !remote_ids.is_empty() {
            struct RemoteEntry {
                id: Vec<u8>,
                identity: PayloadId,
                file: String,
                tensor: String,
                embedded: bool,
                companion: Option<String>,
            }
            let mut by_file: BTreeMap<String, Vec<RemoteEntry>> = BTreeMap::new();
            let mut parent_dirs: BTreeSet<PathBuf> = BTreeSet::new();
            for id in remote_ids {
                if present.contains(&id) {
                    continue;
                }
                let identity = PayloadId::from_bytes(
                    id.as_slice()
                        .try_into()
                        .map_err(|_| "payload identity is not 32 bytes".to_string())?,
                );
                let (file, tensor) = placed.get(&id).cloned().unwrap_or_else(|| {
                    (
                        format!("companions/{}", identity.file_name()),
                        COMPANION_TENSOR.to_string(),
                    )
                });
                let embedded = file.is_empty() && source.asset_payloads.contains(&id);
                let companion = if embedded {
                    None
                } else {
                    let name = companion_name(&file, &tensor, identity, &mut used)?;
                    if let Some(parent) = staging.directory().join(&name).parent() {
                        parent_dirs.insert(parent.to_path_buf());
                    }
                    Some(name)
                };
                let group_key = placed
                    .get(&id)
                    .map(|(file, _)| file.clone())
                    .unwrap_or_default();
                by_file.entry(group_key).or_default().push(RemoteEntry {
                    id,
                    identity,
                    file,
                    tensor,
                    embedded,
                    companion,
                });
            }
            for parent in parent_dirs {
                fs::create_dir_all(parent).map_err(failure)?;
            }
            let groups: Vec<Vec<RemoteEntry>> = by_file.into_values().collect();
            let worker_count = groups
                .len()
                .min(install_worker_limit_for_host(crate::os::total_host_memory()))
                .max(1);
            if worker_count == 1 {
                for group in &groups {
                    let payloads = source
                        .metadata
                        .payloads(&catalog, group.iter().map(|entry| entry.id.as_slice()))?;
                    for entry in group {
                        let slice = payloads.get(&entry.id)?.clone();
                        let adopt = !entry.embedded && adopt_companions.allows(&slice);
                        let object = self.install_remote_slice(
                            entry.identity,
                            slice,
                            &entry.file,
                            adopt,
                            progress.as_ref(),
                        )?;
                        if let Some(companion) = &entry.companion {
                            staging.link_shared(&object, companion)?;
                        }
                    }
                }
            } else {
                let next = std::sync::atomic::AtomicUsize::new(0);
                let failed = std::sync::atomic::AtomicBool::new(false);
                let first_error: std::sync::Mutex<Option<crate::Error>> =
                    std::sync::Mutex::new(None);
                let staging_ref = &staging;
                let source_ref = &source;
                let catalog_ref = &catalog;
                let groups_ref = &groups;
                let progress_ref = &progress;
                let adoption = &adopt_companions;
                std::thread::scope(|scope| {
                    for _ in 0..worker_count {
                        let next = &next;
                        let failed = &failed;
                        let first_error = &first_error;
                        scope.spawn(move || loop {
                            if failed.load(Ordering::Acquire) {
                                return;
                            }
                            if progress_ref
                                .as_ref()
                                .is_some_and(progress::AcquisitionProgress::is_cancelled)
                            {
                                failed.store(true, Ordering::Release);
                                let mut slot = first_error
                                    .lock()
                                    .unwrap_or_else(|error| error.into_inner());
                                if slot.is_none() {
                                    *slot = Some(
                                        "model acquisition cancelled; partial transport content is retained"
                                            .into(),
                                    );
                                }
                                return;
                            }
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(group) = groups_ref.get(index) else {
                                return;
                            };
                            let step = (|| -> Result<()> {
                                let payloads = source_ref.metadata.payloads(
                                    catalog_ref,
                                    group.iter().map(|entry| entry.id.as_slice()),
                                )?;
                                for entry in group {
                                    if failed.load(Ordering::Acquire) {
                                        return Ok(());
                                    }
                                    let slice = payloads.get(&entry.id)?.clone();
                                    let adopt = !entry.embedded && adoption.allows(&slice);
                                    let object = self.install_remote_slice(
                                        entry.identity,
                                        slice,
                                        &entry.file,
                                        adopt,
                                        progress_ref.as_ref(),
                                    )?;
                                    if let Some(companion) = &entry.companion {
                                        staging_ref.link_shared(&object, companion)?;
                                    }
                                }
                                Ok(())
                            })();
                            if let Err(error) = step {
                                failed.store(true, Ordering::Release);
                                let mut slot = first_error
                                    .lock()
                                    .unwrap_or_else(|error| error.into_inner());
                                if slot.is_none() {
                                    *slot = Some(error);
                                }
                                return;
                            }
                        });
                    }
                });
                if let Some(error) = first_error
                    .into_inner()
                    .unwrap_or_else(|error| error.into_inner())
                {
                    return Err(error);
                }
            }
            for group in groups {
                for entry in group {
                    present.insert(entry.id.clone());
                    if entry.embedded {
                        locations.push(wire::PayloadLocation {
                            payload_id: entry.id,
                            file: entry.file,
                            tensor: entry.tensor,
                            external_repository_id: 0,
                        });
                    } else {
                        let companion = entry.companion.expect("non-embedded entry has companion");
                        locations.push(wire::PayloadLocation {
                            payload_id: entry.id,
                            file: companion,
                            tensor: COMPANION_TENSOR.to_string(),
                            external_repository_id: 0,
                        });
                    }
                }
            }
        }
        for id in required.keys() {
            if !present.contains(id) {
                return Err(format!("ready closure lacks payload {}", required.get(id).unwrap().0).into());
            }
        }
        write_primary(&staging, &source, locations, progress.as_ref())?;
        staging.commit()
    }

    /// Atomically rename an already-linked temporary companion `temp` over `staged_path` under the
    /// shared publication lock, cleaning up `temp` if locking or renaming fails.
    fn publish_linked_temp(&self, temp: &Path, staged_path: &Path) -> Result<()> {
        let _publication = match Lock::shared(self.publication_lock()) {
            Ok(lock) => lock,
            Err(err) => {
                let _ = remove_file(temp);
                return Err(err);
            }
        };
        if let Err(err) = fs::rename(temp, staged_path) {
            let _ = remove_file(temp);
            return Err(failure(err));
        }
        // POSIX `rename` is a no-op when both paths hardlink the same inode; remove any
        // leftover temporary link while still holding the shared publication lock.
        if temp != staged_path && fs::symlink_metadata(temp).is_ok() {
            let _ = remove_file(temp);
        }
        Ok(())
    }

    /// Remove a rejected temporary companion link under the shared publication lock.
    fn discard_linked_temp(&self, temp: &Path) -> Result<()> {
        let _publication = match Lock::shared(self.publication_lock()) {
            Ok(lock) => lock,
            Err(err) => {
                let _ = remove_file(temp);
                return Err(err);
            }
        };
        let _ = remove_file(temp);
        Ok(())
    }

    /// Open or create the cache directory structure under `root`.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        for directory in [
            "blobs",
            "blobs/legacy",
            "models",
            "refs",
            "sources",
            "origins",
            "staging/incoming",
            "staging/wrapped",
            "staging/trees",
            "locks/models",
            "locks/entries",
            "locks/blobs",
            "locks/staging",
        ] {
            fs::create_dir_all(root.join(directory)).map_err(failure)?;
        }
        Ok(Self { root })
    }

    pub fn path(&self) -> &Path {
        &self.root
    }

    /// Inspect a cached blob's container framing and payload length without holding
    /// its data descriptor or per-blob lock open. Callers must hold `publication`
    /// shared so collection cannot remove the blob before it is pinned.
    pub(crate) fn cached_blob_path(
        &self,
        id: PayloadId,
        expected_length: u64,
    ) -> Result<Option<PathBuf>> {
        #[cfg(test)]
        PAYLOAD_OPENS.with(|count| count.set(count.get() + 1));
        let path = self.root.join("blobs").join(id.file_name());
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => return Ok(None),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(failure(error)),
        }
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) if is_fd_exhaustion(&error) => return Err(failure(error)),
            Err(_) => return Ok(None),
        };
        let Ok(container) = Container::open_pinned(Arc::new(file)) else {
            return Ok(None);
        };
        let Ok(slice) = container.tensor(COMPANION_TENSOR) else {
            return Ok(None);
        };
        if slice.len() != expected_length {
            return Ok(None);
        }
        Ok(Some(path))
    }

    /// Published object for one payload identity, retained by its handle lock.
    pub fn payload(&self, id: PayloadId) -> Result<Option<PayloadObject>> {
        #[cfg(test)]
        PAYLOAD_OPENS.with(|count| count.set(count.get() + 1));
        let path = self.root.join("blobs").join(id.file_name());
        let guard = Lock::shared(self.lock_path("blobs", &id.to_hex()))?;
        if !path.exists() {
            return Ok(None);
        }
        let slice = Container::open(&path)?.tensor(COMPANION_TENSOR)?;
        Ok(Some(PayloadObject {
            id,
            path,
            slice,
            _guard: Arc::new(guard),
        }))
    }

    /// Legacy immutable container keyed by its own complete-file digest.
    pub fn legacy_container(&self, id: PayloadId) -> Result<Option<PayloadObject>> {
        let path = self.root.join("blobs/legacy").join(id.file_name());
        let guard = Lock::shared(self.lock_path("blobs", &id.to_hex()))?;
        if !path.exists() {
            return Ok(None);
        }
        let file = Arc::new(File::open(&path).map_err(failure)?);
        let length = file.metadata().map_err(failure)?.len();
        Ok(Some(PayloadObject {
            id,
            path,
            slice: Slice::new(file, 0, length)?,
            _guard: Arc::new(guard),
        }))
    }

    /// Return an installed payload object after verifying its length and SHA-256
    /// digest on disk, without re-reading or re-hashing a caller-provided stream.
    /// Used when the caller already computed `declared` and `length` in a prior
    /// pass (such as `--no-weights` export) and wants to validate the cached blob
    /// without transferring the source bytes a second time.
    pub fn verified_payload(
        &self,
        declared: PayloadId,
        length: u64,
    ) -> Result<Option<PayloadObject>> {
        let Some(object) = self.payload(declared)? else {
            return Ok(None);
        };
        validate_hit(&object, declared, length, None)?;
        Ok(Some(object))
    }

    /// Stream an unknown-length payload directly into its deterministic companion
    /// wrapper in a single pass, computing its SHA-256 and byte length as bytes
    /// arrive.
    ///
    /// Returns `Ok(None)` when the closure writes zero bytes. On a cache hit, the
    /// temporary file is discarded and the installed blob is verified and returned.
    /// On a cache miss, the exact 4,096-byte safetensors companion header is
    /// written at offset 0 and the already-hashed, synced wrapper is hardlinked
    /// directly into `blobs/` without re-reading the source or re-hashing the file.
    pub fn capture_streaming_payload<F>(
        &self,
        write_body: F,
    ) -> Result<Option<(PayloadObject, u64)>>
    where
        F: FnOnce(&mut StreamingPayloadWriter) -> Result<()>,
    {
        use std::io::{Seek, SeekFrom, Write as _};

        let transaction = Transaction::begin(self)?;
        let staged = transaction.staging_file("wrapped")?;
        let staged_result = (|| -> Result<Option<(Option<PayloadObject>, PayloadId, u64)>> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staged)
                .map_err(failure)?;
            let placeholder = [0u8; crate::core::container::ALIGNMENT as usize];
            file.write_all(&placeholder).map_err(failure)?;
            let mut writer = StreamingPayloadWriter {
                output: io::BufWriter::with_capacity(crate::core::container::IO_CHUNK, file),
                digest: DigestContext::new(&SHA256),
                length: 0,
            };
            write_body(&mut writer)?;
            writer.output.flush().map_err(failure)?;
            let mut file = writer
                .output
                .into_inner()
                .map_err(|error| failure(error.into_error()))?;
            let length = writer.length;
            if length == 0 {
                drop(file);
                let _ = fs::remove_file(&staged);
                return Ok(None);
            }
            let id = PayloadId::from_digest(writer.digest.finish());
            if let Some(existing) = self.payload(id)? {
                drop(file);
                let _ = fs::remove_file(&staged);
                validate_hit(&existing, id, length, None)?;
                return Ok(Some((Some(existing), id, length)));
            }
            let prefix = crate::core::container::companion_prefix(length)?;
            if prefix.len() as u64 != crate::core::container::ALIGNMENT {
                return Err(format!(
                    "companion prefix length {} differs from alignment {}",
                    prefix.len(),
                    crate::core::container::ALIGNMENT
                )
                .into());
            }
            file.seek(SeekFrom::Start(0)).map_err(failure)?;
            file.write_all(&prefix).map_err(failure)?;
            file.sync_all().map_err(failure)?;
            drop(file);
            Ok(Some((None, id, length)))
        })();
        let Some((existing, id, length)) = (match staged_result {
            Ok(value) => value,
            Err(error) => {
                let _ = fs::remove_file(&staged);
                return Err(error);
            }
        }) else {
            return Ok(None);
        };
        if let Some(object) = existing {
            return Ok(Some((object, length)));
        }
        let object = self.publish_verified_payload(&transaction, &staged, id, length)?;
        Ok(Some((object, length)))
    }

    /// Ensure one payload object exists under a declared identity.
    ///
    /// A verified hit checks the installed payload digest and stream-checks the
    /// supplied source without writing. A miss writes the payload once and then
    /// its deterministic wrapper, hashing both as they are written.
    pub fn insert_payload(
        &self,
        declared: PayloadId,
        length: u64,
        source: impl Read,
    ) -> Result<PayloadObject> {
        if let Some(object) = self.payload(declared)? {
            validate_hit(&object, declared, length, None)?;
            verify_stream(declared, length, source)?;
            return Ok(object);
        }
        let (transaction, staged, actual) = self.stage_payload(length, source)?;
        if actual != declared {
            let _ = fs::remove_file(&staged);
            return Err(format!(
                "payload digest {actual} does not match its declared identity {declared}"
            )
            .into());
        }
        self.publish_verified_payload(&transaction, &staged, declared, length)
    }

    /// Stream one payload whose identity is computed from its bytes.
    pub fn capture_payload(&self, length: u64, source: impl Read) -> Result<PayloadObject> {
        let (transaction, staged, id) = self.stage_payload(length, source)?;
        if let Some(object) = self.payload(id)? {
            let _ = fs::remove_file(&staged);
            validate_hit(&object, id, length, None)?;
            return Ok(object);
        }
        self.publish_verified_payload(&transaction, &staged, id, length)
    }

    /// Store a legacy immutable container verbatim under its container digest.
    pub fn insert_legacy_container(
        &self,
        declared: PayloadId,
        source: impl Read,
    ) -> Result<PayloadObject> {
        let transaction = Transaction::begin(self)?;
        let staged = transaction.staging_file("incoming")?;
        let (actual, written) = match write_stream(&staged, source) {
            Ok(result) => result,
            Err(error) => {
                let _ = fs::remove_file(&staged);
                return Err(error);
            }
        };
        if written == 0 || actual != declared {
            let _ = fs::remove_file(&staged);
            return Err(format!(
                "legacy container does not match its declared identity {declared}"
            )
            .into());
        }
        let _publication = Lock::shared(self.publication_lock())?;
        let destination = self.root.join("blobs/legacy").join(declared.file_name());
        self.install_legacy(&staged, &destination, declared)?;
        syncdir(&self.root.join("blobs/legacy"))?;
        let guard = Lock::shared(self.lock_path("blobs", &declared.to_hex()))?;
        let file = Arc::new(File::open(&destination).map_err(failure)?);
        drop(transaction);
        Ok(PayloadObject {
            id: declared,
            path: destination,
            slice: Slice::new(file, 0, written)?,
            _guard: Arc::new(guard),
        })
    }

    /// Import a legacy core (primary plus companions) as a managed cache entry.
    ///
    /// Every file is stored verbatim under the container-digest namespace and
    /// hardlinked into the entry at its own relative name, so the legacy loader
    /// reads the same layout from the cache. The returned entry is leased.
    /// Import a legacy container tree without changing the model's selected entry.
    pub fn import_legacy_staged(
        &self,
        source: &Path,
        model_key: &str,
        entry: &str,
    ) -> Result<Entry> {
        let staging = self.stage(model_key, entry)?;
        self.import_legacy_into(source, staging)
    }

    /// Import a legacy container tree into a caller-reserved staging tree.
    /// Reserved names and model identity come from `stage_named`; the default
    /// ref is never published here.
    pub fn import_legacy_named(&self, source: &Path, staging: Staging) -> Result<Entry> {
        if staging.root.path() != self.path() {
            return Err("staging tree belongs to another cache".into());
        }
        self.import_legacy_into(source, staging)
    }

    fn import_legacy_into(&self, source: &Path, mut staging: Staging) -> Result<Entry> {
        let directory = source.parent().unwrap_or(Path::new("."));
        let primary_name = source
            .file_name()
            .ok_or_else(|| "legacy core has no file name".to_string())?
            .to_string_lossy()
            .into_owned();
        let mut files = vec![primary_name.clone()];
        files.extend(crate::runtime_core::core_companions(source)?);
        files.sort();
        files.dedup();
        for name in &files {
            let path = directory.join(name);
            // Hash the file by streaming without evicting the page cache yet so the
            // immediate copy reads warm pages, then release the source handle afterward.
            let digest = hash_file(&path, false)?;
            let file = File::open(&path).map_err(failure)?;
            let inserted = self.insert_legacy_container(digest, &file);
            crate::os::release_page_cache(&file);
            let object = inserted?;
            // The primary is stored under the canonical name; signed bytes are unchanged and
            // companions keep their digest basenames.
            let placed = if name == &primary_name {
                "model.safetensors"
            } else {
                name.as_str()
            };
            staging.link(&object, placed)?;
        }
        staging.commit()
    }

    /// Import and select one legacy container tree.
    pub fn import_legacy(&self, source: &Path, model_key: &str, entry: &str) -> Result<Entry> {
        let entry = self.import_legacy_staged(source, model_key, entry)?;
        self.publish_entry(&entry)?;
        Ok(entry)
    }

    /// Store an existing payload slice, verifying the declared identity when given.
    ///
    /// Hashing and copying both stream through the pinned slice, so memory stays
    /// bounded for model-sized payloads. Installation reuses the publication
    /// transaction, which holds the publication lock that collection respects.
    pub fn store_slice(&self, declared: Option<PayloadId>, slice: &Slice) -> Result<PayloadObject> {
        let id = slice.digest()?;
        if let Some(expected) = declared
            && expected != id
        {
            return Err(format!(
                "payload digest {id} does not match its declared identity {expected}"
            )
            .into());
        }
        if let Some(object) = self.cached_slice(id, slice.len())? {
            return Ok(object);
        }
        let transaction = Transaction::begin(self)?;
        let staged = transaction.staging_file("wrapped")?;
        let result = (|| {
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staged)
                .map_err(failure)?;
            write_companion(&mut output, slice)?;
            output.sync_all().map_err(failure)?;
            drop(output);
            self.publish_payload(&transaction, &staged, id, slice.len())
        })();
        if result.is_err() {
            let _ = remove_file(&staged);
        }
        result
    }

    /// Install one planned payload slice into the object store, adopting a
    /// canonical companion file by hardlink when enabled and falling back to
    /// copying otherwise.
    fn install_remote_slice(
        &self,
        identity: PayloadId,
        slice: Slice,
        label: &str,
        adopt: bool,
        progress: Option<&progress::AcquisitionProgress>,
    ) -> Result<PayloadObject> {
        if adopt
            && let Some(object) =
                self.adopt_companion_with(identity, &slice, label, progress, make_immutable)?
        {
            if let Some(progress) = progress {
                progress.record_local_source_bytes(slice.len());
            }
            return Ok(object);
        }
        self.insert_payload(
            identity,
            slice.len(),
            ProgressReader {
                inner: SliceReader { slice, offset: 0 },
                progress: progress.cloned(),
            },
        )
    }

    /// Adopt the complete, durable companion wrapper file that holds `slice` as
    /// a payload object without copying it.
    ///
    /// The opened file is linked into staging only when it is byte-for-byte
    /// the wrapper `store_slice` would write. The linked file is sealed and
    /// verified against `declared` before publishing. `None` asks the caller to
    /// copy when the wrapper cannot be linked or sealing is denied. The
    /// caller must have synced the file under `slice` and must not modify it
    /// afterwards: it becomes the object. `label` names the payload in errors.
    pub fn adopt_companion(
        &self,
        declared: PayloadId,
        slice: &Slice,
        label: &str,
    ) -> Result<Option<PayloadObject>> {
        self.adopt_companion_with(declared, slice, label, None, make_immutable)
    }

    fn adopt_companion_with(
        &self,
        declared: PayloadId,
        slice: &Slice,
        label: &str,
        progress: Option<&progress::AcquisitionProgress>,
        seal: impl FnOnce(&Path) -> io::Result<()>,
    ) -> Result<Option<PayloadObject>> {
        let transaction = Transaction::begin(self)?;
        let staged = transaction.staging_file("wrapped")?;
        let Some(linked) = link_companion_wrapper(slice, &staged)? else {
            return Ok(None);
        };
        // A shared download directory can permit hardlinks while denying
        // permission to seal the source file.
        if let Err(error) = seal(&staged) {
            drop(linked);
            if error.kind() != io::ErrorKind::PermissionDenied {
                let _ = remove_file(&staged);
                return Err(failure(error));
            }
            remove_file(&staged).map_err(failure)?;
            return Ok(None);
        }
        let verified = verify_companion(&linked, declared, label, progress);
        drop(linked);
        if let Err(error) = verified {
            let _ = remove_file(&staged);
            return Err(error);
        }
        self.publish_verified_payload(&transaction, &staged, declared, slice.len())
            .map(Some)
    }

    /// Adopt a canonical companion wrapper from an exclusively-locked staging tree into `blobs/`.
    ///
    /// Unlike `adopt_companion`, the caller owns the staging tree exclusively. When
    /// `preverified_inode` matches the linked staged inode, `link_companion_verified` skips a
    /// redundant second SHA-256 pass on the newly installed blob, while `AlreadyExists` races
    /// always verify the existing installed blob outside the publication lock. Hardlink refusals
    /// return `Ok(None)` so publication falls back to keeping the staged file.
    fn adopt_staged_companion(
        &self,
        declared: PayloadId,
        slice: &Slice,
        label: &str,
        preverified: Option<PreverifiedInode>,
    ) -> Result<Option<PayloadObject>> {
        // Only Linux adopts the staged inode into blobs/ via `link_companion_verified`;
        // non-Linux platforms return the ordinary fallback without requiring a writable handle
        // for `FlushFileBuffers` / `sync_all`.
        #[cfg(target_os = "linux")]
        slice.file().sync_all().map_err(failure)?;
        let transaction = Transaction::begin(self)?;
        let staged = transaction.staging_file("wrapped")?;
        if !link_companion_verified(slice, declared, &staged, label, preverified)? {
            return Ok(None);
        }
        let destination = self.root.join("blobs").join(declared.file_name());
        make_immutable(&staged).map_err(failure)?;
        let (guard, installed_slice, verify_existing) = {
            let _publication = Lock::shared(self.publication_lock())?;
            match hard_link_file(&staged, &destination) {
                Ok(()) => {
                    remove_file(&staged).map_err(failure)?;
                    syncdir(&self.root.join("blobs"))?;
                    let guard = Lock::shared(self.lock_path("blobs", &declared.to_hex()))?;
                    let installed = Container::open(&destination)?;
                    let (installed_slice, installed_len) = canonical_companion_slice(&installed)?;
                    if installed_len != slice.len() {
                        return Err(format!(
                            "installed object {declared} holds {installed_len} bytes, expected {}",
                            slice.len()
                        )
                        .into());
                    }
                    (guard, installed_slice, false)
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    // Acquire the blob lock in strict `publication -> blob` order, validate the
                    // canonical wrapper header, then drop `_publication` before hashing so large
                    // blob verification never stalls concurrent publication/GC locks.
                    let guard = Lock::shared(self.lock_path("blobs", &declared.to_hex()))?;
                    let file = match File::open(&destination) {
                        Ok(file) => file,
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {
                            let _ = remove_file(&staged);
                            return Ok(None);
                        }
                        Err(err) => {
                            let _ = remove_file(&staged);
                            return Err(failure(err));
                        }
                    };
                    let existing = match Container::open_pinned(Arc::new(file))
                        .and_then(|c| canonical_companion_slice(&c))
                    {
                        Ok((existing, existing_len)) if existing_len == slice.len() => existing,
                        Ok(_) | Err(_) => {
                            let _ = remove_file(&staged);
                            return Ok(None);
                        }
                    };
                    (guard, existing, true)
                }
                Err(error) => {
                    let _ = remove_file(&staged);
                    if !is_hardlink_refusal(&error) {
                        warn_keeping_staged(
                            &format!("could not link payload {declared} into blobs/ ({error})"),
                            label,
                        );
                    }
                    return Ok(None);
                }
            }
        };
        if verify_existing {
            if verify_slice(&installed_slice, declared, None).is_err() {
                let _ = remove_file(&staged);
                return Ok(None);
            }
            let _ = make_immutable(&destination);
            remove_file(&staged).map_err(failure)?;
            syncdir(&self.root.join("blobs"))?;
        }
        Ok(Some(PayloadObject {
            id: declared,
            path: destination,
            slice: installed_slice,
            _guard: Arc::new(guard),
        }))
    }

    /// Deduplicate canonical single-payload companion files inside a verified staged tree
    /// through `blobs/` via hardlinks, returning the number of deduplicated companions.
    ///
    /// Lock order strictly follows `publication -> blob` and every `PayloadObject` handle is
    /// dropped as soon as its link is placed inside `staging` (whose exclusive staging lock pins
    /// all linked inodes against `Root::collect()`), keeping file-descriptor usage O(1).
    ///
    /// Legacy cores, non-canonical or multi-payload companions, missing sibling-rank files, and
    /// filesystems that refuse hardlinks fall back cleanly without failing publication. Lock or
    /// open I/O errors propagate directly rather than being misclassified as corrupt blobs. If an
    /// existing file in `blobs/` is corrupt, it is never linked; the staged file is re-verified
    /// against `declared` and kept so warm-corruption rebuilds recover while corrupt staged data
    /// always fails closed.
    #[cfg(test)]
    pub fn deduplicate_staged_payloads(&self, staging: &Staging) -> Result<usize> {
        self.deduplicate_staged_payloads_verified(staging, &VerifiedStagedPayloads::new())
    }

    /// Deduplicate canonical single-payload companion files in a verified staged tree,
    /// skipping the redundant second SHA-256 pass on newly adopted staged inodes whose exact
    /// `(PayloadId, inode, offset, len)` range is already proven by `verified`. Existing `blobs/`
    /// files and concurrent race winners are always hashed before reuse.
    pub fn deduplicate_staged_payloads_verified(
        &self,
        staging: &Staging,
        verified: &VerifiedStagedPayloads,
    ) -> Result<usize> {
        if staging.root.path() != self.path() {
            return Err("staging tree belongs to another cache".into());
        }
        let primary = staging.directory().join("model.safetensors");
        if !primary.is_file() {
            return Ok(0);
        }
        if reader::declared_format(&primary)?.as_deref() != Some(PAYLOAD_FORMAT) {
            return Ok(0);
        }
        let metadata = reader::Metadata::open(&primary)?;
        let mut deduplicated = 0usize;
        for (relative, raw_id) in unique_staged_companions(&metadata) {
            let Ok(id_bytes) = <[u8; 32]>::try_from(raw_id) else {
                continue;
            };
            let declared = PayloadId::from_bytes(id_bytes);
            if validate_relative_path(relative).is_err() {
                continue;
            }
            let staged_path = staging.directory().join(relative);
            if !fs::symlink_metadata(&staged_path).is_ok_and(|m| m.is_file()) {
                continue;
            }
            let staged_inode = inode(&staged_path);
            let Ok(container) = Container::open(&staged_path) else {
                continue;
            };
            let Ok((slice, length)) = canonical_companion_slice(&container) else {
                continue;
            };

            if staged_temp_path(&staged_path, "dedup").is_err() {
                continue;
            }
            let make_temp =
                || staged_temp_path(&staged_path, "dedup").expect("validated staged path");

            enum ExistingState {
                AlreadyShared,
                LinkedTemp(PathBuf),
                LinkRefused,
                Absent,
                InvalidBlob(String),
            }

            // Strictly obey lock order: publication (shared) -> blob (shared). Link to a unique
            // temp name inside the live staging tree, then release both locks before hashing.
            let state = {
                let _publication = Lock::shared(self.publication_lock())?;
                let _blob = Lock::shared(self.lock_path("blobs", &declared.to_hex()))?;
                let blob_path = self.root.join("blobs").join(declared.file_name());
                match fs::symlink_metadata(&blob_path) {
                    Err(err) if err.kind() == io::ErrorKind::NotFound => ExistingState::Absent,
                    Err(err) => return Err(failure(err)),
                    Ok(meta) if !meta.is_file() => ExistingState::InvalidBlob(format!(
                        "object {declared} is not a regular file"
                    )),
                    Ok(_) => {
                        if staged_inode.is_some() && staged_inode == inode(&blob_path) {
                            ExistingState::AlreadyShared
                        } else {
                            match File::open(&blob_path) {
                                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                                    ExistingState::Absent
                                }
                                Err(err) => return Err(failure(err)),
                                Ok(file) => match Container::open_pinned(Arc::new(file))
                                    .and_then(|c| canonical_companion_slice(&c))
                                {
                                    Ok((_, existing_len)) if existing_len != length => {
                                        ExistingState::InvalidBlob(format!(
                                            "object {declared} holds {existing_len} bytes, expected {length}"
                                        ))
                                    }
                                    Ok(_) => {
                                        let temp = make_temp();
                                        match hard_link_file(&blob_path, &temp) {
                                            Ok(()) => ExistingState::LinkedTemp(temp),
                                            Err(err) => {
                                                if !is_hardlink_refusal(&err) {
                                                    warn_keeping_staged(
                                                        &format!(
                                                            "could not hardlink cached blob {declared} ({err})"
                                                        ),
                                                        relative,
                                                    );
                                                }
                                                ExistingState::LinkRefused
                                            }
                                        }
                                    }
                                    Err(err) => ExistingState::InvalidBlob(err.to_string()),
                                },
                            }
                        }
                    }
                }
            };

            match state {
                ExistingState::AlreadyShared => {
                    if verified
                        .matches_immutable_file(declared, slice.file(), slice.offset(), length)
                        .is_none()
                    {
                        // Verify the pinned inode outside the cache locks so an already-linked
                        // companion without same-transaction immutable verification evidence (for
                        // example via `Staging::link` or another deployment) with corrupted bytes
                        // fails closed instead of being counted as verified reuse.
                        verify_slice(&slice, declared, None)?;
                        crate::os::release_page_cache(slice.file());
                    }
                    deduplicated += 1;
                }
                ExistingState::LinkRefused => {
                    // Filesystem refused hardlinks; keep the already-verified staged file.
                }
                ExistingState::LinkedTemp(temp) => {
                    // Verify the linked blob outside cache locks and release its page cache.
                    let verified_temp = verify_linked_temp(&temp, declared, length);
                    match verified_temp {
                        Ok(()) => {
                            drop(slice);
                            self.publish_linked_temp(&temp, &staged_path)?;
                            deduplicated += 1;
                        }
                        Err(err) => {
                            self.discard_linked_temp(&temp)?;
                            warn_keeping_staged(
                                &format!("cached blob {declared} failed verification ({err})"),
                                relative,
                            );
                            // Fail closed if the staged file itself is also corrupt.
                            verify_slice(&slice, declared, None)?;
                        }
                    }
                }
                ExistingState::InvalidBlob(reason) => {
                    warn_keeping_staged(
                        &format!("cached blob {declared} is unusable ({reason})"),
                        relative,
                    );
                    // Fail closed if the staged file itself is also corrupt.
                    verify_slice(&slice, declared, None)?;
                }
                ExistingState::Absent => {
                    let preverified = staged_inode
                        .and_then(|ino| verified.lookup(declared, ino, slice.offset(), length));
                    let adopted =
                        self.adopt_staged_companion(declared, &slice, relative, preverified)?;
                    let Some(object) = adopted else {
                        // Hardlink was refused or non-canonical; keep the verified staged file.
                        continue;
                    };
                    let object_inode = inode(object.path());
                    drop(object);
                    if staged_inode.is_some() && staged_inode == object_inode {
                        drop(slice);
                        deduplicated += 1;
                        continue;
                    }
                    // Another writer won the race into blobs/ with a different inode. Link under
                    // publication -> blob order, then verify if the inode changed before renaming.
                    let race_link = {
                        let _publication = Lock::shared(self.publication_lock())?;
                        let _blob = Lock::shared(self.lock_path("blobs", &declared.to_hex()))?;
                        let blob_path = self.root.join("blobs").join(declared.file_name());
                        match File::open(&blob_path) {
                            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                            Err(err) => return Err(failure(err)),
                            Ok(file) => match Container::open_pinned(Arc::new(file))
                                .and_then(|c| canonical_companion_slice(&c))
                            {
                                Ok((_, winner_len)) if winner_len == length => {
                                    let same_verified_inode = object_inode.is_some()
                                        && inode(&blob_path) == object_inode;
                                    let temp = make_temp();
                                    match hard_link_file(&blob_path, &temp) {
                                        Ok(()) => Some((temp, same_verified_inode)),
                                        Err(err) => {
                                            if !is_hardlink_refusal(&err) {
                                                warn_keeping_staged(
                                                    &format!(
                                                        "could not hardlink blob {declared} ({err})"
                                                    ),
                                                    relative,
                                                );
                                            }
                                            None
                                        }
                                    }
                                }
                                Ok(_) | Err(_) => None,
                            },
                        }
                    };
                    if let Some((temp, same_verified_inode)) = race_link {
                        let ok = same_verified_inode
                            || verify_linked_temp(&temp, declared, length).is_ok();
                        if ok {
                            drop(slice);
                            // Hold the shared publication lock across temp rename/unlink so
                            // concurrent `Root::collect()` cannot fail with `NotFound`.
                            self.publish_linked_temp(&temp, &staged_path)?;
                            deduplicated += 1;
                        } else {
                            self.discard_linked_temp(&temp)?;
                            verify_slice(&slice, declared, None)?;
                        }
                    }
                }
            }
        }
        Ok(deduplicated)
    }

    /// Pre-stage already-cached canonical companions from `blobs/` (or `blobs/legacy/` for
    /// digest-named legacy containers) into an exclusively-locked [`Staging`] tree before
    /// fetching missing companions over the network.
    ///
    /// Reads `staging/model.safetensors`, which the caller has already written and authenticated.
    /// For each whole-file companion named in `eligible_files` (entry-relative path to expected
    /// complete file length in bytes) whose verified blob exists on disk:
    ///
    /// 1. Under strict `publication (shared) -> blob (shared)` lock order, validates regular-file
    ///    metadata without following symlinks, checks the exact file length and canonical wrapper
    ///    framing, and hardlinks the blob to a unique temporary file inside `staging`. Because
    ///    `staging` holds its exclusive staging lock, [`Root::collect`] preserves the linked inode
    ///    once the publication and blob locks drop.
    /// 2. Outside all cache locks, verifies the linked temporary file's full SHA-256 digest
    ///    against the declared identity and releases its page cache.
    /// 3. Under `publication (shared)`, atomically renames the verified temporary file into its
    ///    canonical entry-relative destination inside `staging`, avoiding partial-write visibility
    ///    and concurrent collection races.
    ///
    /// Absent, truncated, partial, non-regular, non-canonical, or corrupted blobs in `blobs/`,
    /// as well as hardlink-refusing filesystems, are skipped cleanly with any rejected temporary
    /// link removed so the caller can fetch clean bytes from the sender. Genuine cache lock or
    /// staging-root I/O errors propagate directly.
    ///
    /// Returns the entry-relative companion paths materialized into `staging` from cache along
    /// with crate-sealed immutable inode verification evidence for those companions so subsequent
    /// verification and staged deduplication in the same transaction skip redundant SHA-256 passes.
    pub fn prestage_cached_companions(
        &self,
        staging: &Staging,
        eligible_files: &BTreeMap<String, u64>,
    ) -> Result<PrestagedCompanions> {
        if staging.root.path() != self.path() {
            return Err("staging tree belongs to another cache".into());
        }
        let mut prestaged = PrestagedCompanions::default();
        if eligible_files.is_empty() {
            return Ok(prestaged);
        }
        let primary = staging.directory().join("model.safetensors");
        if !primary.is_file() {
            return Ok(prestaged);
        }
        if reader::declared_format(&primary)?.as_deref() == Some(PAYLOAD_FORMAT) {
            let metadata = reader::Metadata::open(&primary)?;
            for (relative, raw_id) in unique_staged_companions(&metadata) {
                let Some(&expected_file_size) = eligible_files.get(relative) else {
                    continue;
                };
                if validate_relative_path(relative).is_err() {
                    continue;
                }
                let Ok(id_bytes) = <[u8; 32]>::try_from(raw_id) else {
                    continue;
                };
                let declared = PayloadId::from_bytes(id_bytes);
                let staged_path = staging.directory().join(relative);
                if fs::symlink_metadata(&staged_path).is_ok() {
                    continue;
                }
                if self.prestage_one_blob(
                    PrestageBlobKind::Payload,
                    declared,
                    expected_file_size,
                    relative,
                    &staged_path,
                    &mut prestaged.verified,
                )? {
                    prestaged.files.insert(relative.to_owned());
                }
            }
            return Ok(prestaged);
        }
        for (relative, &expected_file_size) in eligible_files {
            if validate_relative_path(relative).is_err() {
                continue;
            }
            let Some(file_name) = Path::new(relative).file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(stem) = file_name.strip_suffix(".safetensors") else {
                continue;
            };
            let Ok(declared) = PayloadId::parse(stem) else {
                continue;
            };
            let staged_path = staging.directory().join(relative);
            if fs::symlink_metadata(&staged_path).is_ok() {
                continue;
            }
            if self.prestage_one_blob(
                PrestageBlobKind::Legacy,
                declared,
                expected_file_size,
                relative,
                &staged_path,
                &mut prestaged.verified,
            )? {
                prestaged.files.insert(relative.to_owned());
            }
        }
        Ok(prestaged)
    }

    fn prestage_one_blob(
        &self,
        kind: PrestageBlobKind,
        declared: PayloadId,
        expected_file_size: u64,
        relative: &str,
        staged_path: &Path,
        verified: &mut VerifiedStagedPayloads,
    ) -> Result<bool> {
        let (subdir, label) = match kind {
            PrestageBlobKind::Payload => ("blobs", "cached blob"),
            PrestageBlobKind::Legacy => ("blobs/legacy", "cached legacy blob"),
        };
        let linked = {
            let _publication = Lock::shared(self.publication_lock())?;
            let _blob = Lock::shared(self.lock_path("blobs", &declared.to_hex()))?;
            let blob_path = self.root.join(subdir).join(declared.file_name());
            match fs::symlink_metadata(&blob_path) {
                Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                Err(err) => return Err(failure(err)),
                Ok(meta) if !meta.file_type().is_file() => {
                    warn_skipping_prestage(
                        &format!("{label} {declared} is not a regular file"),
                        relative,
                    );
                    None
                }
                Ok(meta) if meta.len() != expected_file_size => {
                    warn_skipping_prestage(
                        &format!(
                            "{label} {declared} has length {}, expected {expected_file_size}",
                            meta.len()
                        ),
                        relative,
                    );
                    None
                }
                Ok(_) => match open_regular_nofollow(&blob_path) {
                    Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                    Err(err) if is_symlink_loop(&err) => {
                        warn_skipping_prestage(
                            &format!("{label} {declared} is a symlink"),
                            relative,
                        );
                        None
                    }
                    Err(err) => return Err(failure(err)),
                    Ok(file) => {
                        let meta = file.metadata().map_err(failure)?;
                        if !meta.file_type().is_file() || meta.len() != expected_file_size {
                            warn_skipping_prestage(
                                &format!("{label} {declared} changed or is not a regular file"),
                                relative,
                            );
                            None
                        } else {
                            let payload_len = match kind {
                                PrestageBlobKind::Payload => {
                                    match Container::open_pinned(Arc::new(file))
                                        .and_then(|c| canonical_companion_slice(&c))
                                    {
                                        Ok((_, payload_len)) => Some(payload_len),
                                        Err(err) => {
                                            warn_skipping_prestage(
                                                &format!(
                                                    "{label} {declared} is unreadable ({err})"
                                                ),
                                                relative,
                                            );
                                            None
                                        }
                                    }
                                }
                                PrestageBlobKind::Legacy => {
                                    drop(file);
                                    Some(expected_file_size)
                                }
                            };
                            if let Some(payload_len) = payload_len {
                                if let Some(parent) = staged_path.parent() {
                                    fs::create_dir_all(parent).map_err(failure)?;
                                }
                                let temp = staged_temp_path(staged_path, "prestage")?;
                                match hard_link_file(&blob_path, &temp) {
                                    Ok(()) => Some((temp, payload_len)),
                                    Err(err) => {
                                        if !is_hardlink_refusal(&err) {
                                            warn_skipping_prestage(
                                                &format!(
                                                    "could not hardlink {label} {declared} ({err})"
                                                ),
                                                relative,
                                            );
                                        }
                                        None
                                    }
                                }
                            } else {
                                None
                            }
                        }
                    }
                },
            }
        };
        let Some((temp, payload_len)) = linked else {
            return Ok(false);
        };
        match kind {
            PrestageBlobKind::Payload => {
                match verify_linked_temp_with_evidence(&temp, declared, payload_len) {
                    Ok(snap) => {
                        self.publish_linked_temp(&temp, staged_path)?;
                        #[cfg(unix)]
                        if let Some((dev, ino, offset, len, file_len, mtime_sec, mtime_nsec)) = snap
                        {
                            use std::os::unix::fs::MetadataExt;
                            if let Ok(published) = fs::symlink_metadata(staged_path)
                                && published.is_file()
                                && (published.mode() & 0o222) == 0
                                && published.dev() == dev
                                && published.ino() == ino
                                && published.len() == file_len
                                && published.mtime() == mtime_sec
                                && published.mtime_nsec() == mtime_nsec
                            {
                                verified.record(
                                    declared,
                                    dev,
                                    ino,
                                    offset,
                                    len,
                                    file_len,
                                    mtime_sec,
                                    mtime_nsec,
                                    published.ctime(),
                                    published.ctime_nsec(),
                                );
                            }
                        }
                        #[cfg(not(unix))]
                        let _ = (snap, verified);
                        Ok(true)
                    }
                    Err(err) => {
                        self.discard_linked_temp(&temp)?;
                        warn_skipping_prestage(
                            &format!("{label} {declared} failed verification ({err})"),
                            relative,
                        );
                        Ok(false)
                    }
                }
            }
            PrestageBlobKind::Legacy => match hash_file(&temp, true) {
                Ok(actual) if actual == declared => {
                    self.publish_linked_temp(&temp, staged_path)?;
                    Ok(true)
                }
                Ok(actual) => {
                    self.discard_linked_temp(&temp)?;
                    warn_skipping_prestage(
                        &format!("{label} {declared} hashed to {actual}"),
                        relative,
                    );
                    Ok(false)
                }
                Err(err) => {
                    self.discard_linked_temp(&temp)?;
                    warn_skipping_prestage(
                        &format!("{label} {declared} failed verification ({err})"),
                        relative,
                    );
                    Ok(false)
                }
            },
        }
    }

    /// A cached object for `id`, verified, when one is already installed.
    fn cached_slice(&self, id: PayloadId, length: u64) -> Result<Option<PayloadObject>> {
        let Some(object) = self.payload(id)? else {
            return Ok(None);
        };
        if object.length() != length {
            return Err(format!("cached object {id} has a different length").into());
        }
        verify_slice(object.slice(), id, None)?;
        Ok(Some(object))
    }


    /// Reserve a staging tree under a collision-free entry id derived from `candidate`.
    ///
    /// The naming policy belongs to the caller (for example `gb202-tp1-<UTC>` or
    /// `gb202-tp2-<UTC>` for one entry holding several deployments). Reservations are decided
    /// under the model coordination lock and keep the entry's exclusive lock until the returned
    /// staging tree is committed or dropped, so a published name and a live reservation are both
    /// excluded without retrying any payload work. Collisions use `-2`, `-3`, ... suffixes.
    pub fn stage_named(&self, model: &str, candidate: &str) -> Result<Staging> {
        validate_name(model, "model key")?;
        validate_name(candidate, "entry id")?;
        let _publication = Lock::shared(self.publication_lock())?;
        let _coordination = Lock::exclusive(self.lock_path("models", model))?;
        let directory = self.root.join("models").join(model);
        // Pruning orders same-minute versions by ordinal. Filling a gap left by
        // removal would make this install look older than a published version.
        let mut first_suffix = 1;
        if let Some(base) = super::naming::parse_version(candidate)
            && base.ordinal == 1
            && directory.try_exists().map_err(failure)?
        {
            for entry in fs::read_dir(&directory).map_err(failure)? {
                let name = entry.map_err(failure)?.file_name();
                if let Some(version) = name.to_str().and_then(super::naming::parse_version)
                    && version.build == base.build
                    && version.timestamp == base.timestamp
                {
                    first_suffix = first_suffix.max(version.ordinal.saturating_add(1));
                }
            }
        }
        for suffix in first_suffix..=9999u32 {
            let id = if suffix == 1 {
                candidate.to_owned()
            } else {
                format!("{candidate}-{suffix}")
            };
            validate_name(&id, "entry id")?;
            if fs::symlink_metadata(directory.join(&id)).is_ok() {
                continue;
            }
            let Some(reservation) = Lock::try_exclusive(self.entry_lock(model, &id))? else {
                continue;
            };
            let mut staging = self.stage(model, &id)?;
            staging.reservation = Some(reservation);
            return Ok(staging);
        }
        Err("could not reserve a cache entry name".into())
    }

    /// Start one staging transaction for a published entry.
    pub fn stage(&self, model: &str, entry: &str) -> Result<Staging> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        for _ in 0..64 {
            let transaction = Transaction::begin(self)?;
            let directory = transaction.staging_file("trees")?;
            match fs::create_dir(&directory) {
                Ok(()) => {
                    return Ok(Staging {
                        root: self.clone(),
                        _transaction: transaction,
                        model: model.to_owned(),
                        entry: entry.to_owned(),
                        directory,
                        copied: false,
                        published: false,
                        reservation: None,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(failure(err)),
            }
        }
        Err("could not allocate a unique staging directory".into())
    }

    /// Merge payload identities authenticated by the selected deployments only.
    fn merged_catalog(
        verified: &[protection::VerifiedCore],
        ids: impl IntoIterator<Item = Vec<u8>>,
    ) -> Result<crate::core::schema::Catalog> {
        let mut catalog = crate::core::schema::Catalog::new();
        let mut seen: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        for id in ids {
            let mut length = None;
            for core in verified {
                if let Ok(known) = core.catalog().length(&id) {
                    match length {
                        Some(existing) if existing != known => {
                            return Err(
                                "selected deployments disagree about a payload length".into()
                            );
                        }
                        _ => length = Some(known),
                    }
                }
            }
            let Some(length) = length else {
                return Err(format!(
                    "payload {} is not authorized by any selected deployment",
                    PayloadId::from_bytes(
                        id.as_slice()
                            .try_into()
                            .map_err(|_| "payload identity is not 32 bytes".to_string())?
                    )
                )
                .into());
            };
            if seen.insert(id.clone(), length).is_none() {
                catalog.insert(&wire::PayloadDescriptor { id, nbytes: length })?;
            }
        }
        Ok(catalog)
    }

    /// Validate a source-complete closure from signed descriptors alone.
    ///
    /// Every required payload must be located in the source core.
    pub fn validate_ready_closure(
        metadata: &reader::Metadata,
        verified: &[protection::VerifiedCore],
    ) -> Result<()> {
        let located = located_payload_ids(metadata);
        for core in verified {
            for id in reader::required_payloads(core)? {
                if !located.contains(&id) {
                    return Err(invalid("required payload is not located in source core"));
                }
            }
        }
        Ok(())
    }

    /// Verify that an existing entry holds the requested ready closure.
    ///
    /// Every selected payload is checked against its signed length and digest.
    pub fn verify_ready(&self, entry: &Entry, source: &CoreSource<'_>) -> Result<()> {
        self.verify_ready_with(entry, source, None)
    }

    /// Verify an existing entry, recording each hashed payload as verification
    /// progress for the acquisition that requested it.
    pub fn verify_ready_with(
        &self,
        entry: &Entry,
        source: &CoreSource<'_>,
        progress: Option<&progress::AcquisitionProgress>,
    ) -> Result<()> {
        self.visit_ready_payloads(entry, source, false, true, progress)
    }

    /// Check a published entry's signed envelope, payload locations, and lengths.
    /// Immutable cached payload bytes are reused without hashing them again.
    pub fn check_ready(&self, entry: &Entry, source: &CoreSource<'_>) -> Result<()> {
        self.visit_ready_payloads(entry, source, false, false, None)
    }

    /// Check a published entry whose primary was already opened into `source`,
    /// reusing its opened metadata without reading the primary manifest again.
    pub fn check_ready_installed(&self, entry: &Entry, source: &CoreSource<'_>) -> Result<()> {
        let expected = entry.directory().join("model.safetensors");
        if source.metadata.path != expected {
            return self.visit_ready_payloads(entry, source, false, false, None);
        }
        self.visit_ready_payloads(entry, source, true, false, None)
    }

    /// Validate (and optionally hash) every required payload in `entry` across a
    /// bounded worker set so ready checks scale independently of the process
    /// open-file limit.
    fn visit_ready_payloads(
        &self,
        entry: &Entry,
        source: &CoreSource<'_>,
        reuse_source_metadata: bool,
        verify: bool,
        progress: Option<&progress::AcquisitionProgress>,
    ) -> Result<()> {
        let opened;
        let installed = if reuse_source_metadata {
            &source.metadata
        } else {
            // The entry must be the same signed core. Its physical locations may
            // be normalized, but its signed envelope may not change.
            opened = reader::Metadata::open(entry.directory())?;
            if opened.envelope != source.metadata.envelope {
                return Err("cached entry signed envelope differs from its source".into());
            }
            &opened
        };
        let envelope = protection::envelope(&installed.envelope)?;
        for (sha256, stored_nbytes) in protection::external_body_refs(&envelope)? {
            let tensor_name = reader::external_body_tensor(&sha256);
            let slice = installed.primary().tensor(&tensor_name)?;
            if slice.len() != stored_nbytes {
                return Err(format!(
                    "cached entry external body {tensor_name} has {} bytes, expected {stored_nbytes}",
                    slice.len()
                )
                .into());
            }
            if verify {
                verify_slice(&slice, PayloadId::from_bytes(sha256), progress)?;
            }
        }
        let mut required: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        for verified in &source.verified {
            for id in reader::required_payloads(verified)? {
                let length = verified.catalog().length(&id)?;
                match required.entry(id.clone()) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(length);
                    }
                    std::collections::btree_map::Entry::Occupied(slot)
                        if *slot.get() != length =>
                    {
                        return Err("selected deployments disagree about a payload length".into());
                    }
                    std::collections::btree_map::Entry::Occupied(_) => {}
                }
            }
        }
        let locations: BTreeMap<&[u8], &wire::PayloadLocation> = installed
            .locations
            .locations
            .iter()
            .map(|location| (location.payload_id.as_slice(), location))
            .collect();
        // Resolve installed locations and group by file so each worker opens one
        // companion at a time and closes it before moving to the next.
        let mut by_file: BTreeMap<&str, Vec<(PayloadId, &str, u64)>> = BTreeMap::new();
        for (id, length) in &required {
            let identity = PayloadId::from_bytes(
                id.as_slice()
                    .try_into()
                    .map_err(|_| "payload identity is not 32 bytes".to_string())?,
            );
            let location = locations
                .get(id.as_slice())
                .ok_or_else(|| invalid("selected deployment is missing a payload location"))?;
            by_file
                .entry(location.file.as_str())
                .or_default()
                .push((identity, location.tensor.as_str(), *length));
        }
        if let Some(primary_payloads) = by_file.remove("") {
            for (identity, tensor, length) in primary_payloads {
                let slice = installed.primary().tensor(tensor)?;
                if slice.len() != length {
                    return Err(format!(
                        "cached entry payload {identity} has {} bytes, expected {length}",
                        slice.len()
                    )
                    .into());
                }
                if verify {
                    verify_slice(&slice, identity, progress)?;
                }
            }
        }
        let external: Vec<(&str, Vec<(PayloadId, &str, u64)>)> = by_file.into_iter().collect();
        if external.is_empty() {
            return Ok(());
        }
        let root = installed
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let check_companion = |file: &str, payloads: &[(PayloadId, &str, u64)]| -> Result<()> {
            let (_, pinned) = open_relative(root, file)?;
            let container = Container::open_pinned(pinned)?;
            if container.format() != PAYLOAD_FORMAT {
                return Err(invalid("invalid payload companion format"));
            }
            for &(identity, tensor, length) in payloads {
                let slice = container.tensor(tensor)?;
                if slice.len() != length {
                    return Err(format!(
                        "cached entry payload {identity} has {} bytes, expected {length}",
                        slice.len()
                    )
                    .into());
                }
                if verify {
                    verify_slice(&slice, identity, progress)?;
                }
            }
            Ok(())
        };
        const MAX_READY_WORKERS: usize = 8;
        let workers = std::thread::available_parallelism()
            .map_or(1, |count| count.get())
            .min(MAX_READY_WORKERS)
            .min(external.len());
        if workers <= 1 {
            for (file, payloads) in &external {
                check_companion(file, payloads)?;
            }
            return Ok(());
        }
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let first_error: std::sync::Mutex<Option<(usize, crate::Error)>> =
            std::sync::Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let cursor = &cursor;
                let failed = &failed;
                let first_error = &first_error;
                let external = &external;
                scope.spawn(move || loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some((file, payloads)) = external.get(index) else {
                        break;
                    };
                    if let Err(error) = check_companion(file, payloads) {
                        failed.store(true, Ordering::Relaxed);
                        let mut slot = first_error.lock().expect("ready check error mutex");
                        if slot.as_ref().is_none_or(|(prev, _)| index < *prev) {
                            *slot = Some((index, error));
                        }
                        break;
                    }
                });
            }
        });
        if let Some((_, error)) = first_error.into_inner().expect("ready check error mutex") {
            return Err(error);
        }
        Ok(())
    }

    /// Select an already leased entry; callers retain the lease through loading.
    pub fn publish_entry(&self, entry: &Entry) -> Result<()> {
        self.publish(&entry.model, &entry.id)
    }

    /// Atomically select one published entry for a model.
    pub fn publish(&self, model: &str, entry: &str) -> Result<()> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        let _publication = Lock::shared(self.publication_lock())?;
        let _coordination = Lock::shared(self.lock_path("models", model))?;
        if !self.root.join("models").join(model).join(entry).is_dir() {
            return Err(format!("model entry {model}/{entry} is not published").into());
        }
        self.write_ref(model, entry)
    }

    /// Resolve the model's selected entry, leasing it before the ref is released.
    pub fn resolve(&self, model: &str) -> Result<Option<Entry>> {
        validate_name(model, "model key")?;
        let coordination = Lock::shared(self.lock_path("models", model))?;
        let Some(entry) = self.ref_entry(model)? else {
            return Ok(None);
        };
        let entry = self.entry(model, &entry)?;
        drop(coordination);
        Ok(Some(entry))
    }


    /// Lease one published entry without blocking on exclusive locks.
    pub(crate) fn try_entry(&self, model: &str, entry: &str) -> Result<Option<Entry>> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        let Some(lease) = Lock::try_shared(self.entry_lock(model, entry))? else {
            return Ok(None);
        };
        let directory = self.root.join("models").join(model).join(entry);
        if !directory.is_dir() {
            return Ok(None);
        }
        Ok(Some(Entry {
            model: model.to_owned(),
            id: entry.to_owned(),
            directory,
            _lease: lease,
        }))
    }

    /// Lease one published entry without consulting the ref.
    pub fn entry(&self, model: &str, entry: &str) -> Result<Entry> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        let lease = Lock::shared(self.entry_lock(model, entry))?;
        let directory = self.root.join("models").join(model).join(entry);
        if !directory.is_dir() {
            return Err(format!("model entry {model}/{entry} is not published").into());
        }
        Ok(Entry {
            model: model.to_owned(),
            id: entry.to_owned(),
            directory,
            _lease: lease,
        })
    }

    pub fn ref_entry(&self, model: &str) -> Result<Option<String>> {
        validate_name(model, "model key")?;
        match fs::read_to_string(self.root.join("refs").join(model)) {
            Ok(text) => {
                let entry = text.trim_end_matches('\n').to_owned();
                validate_name(&entry, "entry id")?;
                Ok(Some(entry))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(failure(error)),
        }
    }

    /// Remember an acquisition selector after its entry is ready. Source refs
    /// are lookup hints, not owners: eviction may leave a ref to an absent entry.
    pub fn publish_source_ref(
        &self,
        selector: &str,
        revision: &str,
        entry: &Entry,
        expected_envelope: [u8; 32],
    ) -> Result<()> {
        let directory = self.root.join("sources");
        let destination = directory.join(PayloadId::of(selector.as_bytes()).to_string());
        self.write_source_ref(&destination, selector, revision, entry, expected_envelope)
    }

    /// Retain the acquisition origin of an immutable version independently of moving selectors.
    pub fn publish_entry_source(
        &self,
        selector: &str,
        revision: &str,
        entry: &Entry,
        expected_envelope: [u8; 32],
    ) -> Result<()> {
        self.write_source_ref(
            &self.origin_path(entry.model(), entry.id()),
            selector,
            revision,
            entry,
            expected_envelope,
        )
    }

    fn origin_path(&self, model: &str, entry: &str) -> PathBuf {
        self.root
            .join("origins")
            .join(PayloadId::of(format!("{model}/{entry}").as_bytes()).to_string())
    }

    fn write_source_ref(
        &self,
        destination: &Path,
        selector: &str,
        revision: &str,
        entry: &Entry,
        expected_envelope: [u8; 32],
    ) -> Result<()> {
        let local = self.entry(entry.model(), entry.id())?;
        if local.directory() != entry.directory() {
            return Err("source reference entry belongs to another cache".into());
        }
        let directory = destination
            .parent()
            .ok_or("source reference has no parent")?;
        let bytes = serde_json::to_vec(&SourceRefRecord::Versioned {
            version: 2,
            selector: selector.to_owned(),
            revision: revision.to_owned(),
            model: entry.model().to_owned(),
            entry: entry.id().to_owned(),
            envelope_sha256: PayloadId::from_bytes(expected_envelope).to_hex(),
        })
        .map_err(|error| error.to_string())?;
        if fs::read(destination).ok().as_deref() == Some(bytes.as_slice()) {
            return Ok(());
        }
        let temporary = directory.join(format!(".ref-{}", token()));
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .map_err(failure)?;
            io::Write::write_all(&mut file, &bytes).map_err(failure)?;
            file.sync_all().map_err(failure)?;
            drop(file);
            fs::rename(&temporary, destination).map_err(failure)?;
            syncdir(&directory)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temporary);
        }
        result
    }

    /// Read the remembered revision and entry for a selector without leasing or requiring the
    /// entry to still exist. Offline acquisition needs the resolved commit even after eviction.
    pub fn read_source_ref(&self, selector: &str) -> Result<Option<SourceRef>> {
        let path = self
            .root
            .join("sources")
            .join(PayloadId::of(selector.as_bytes()).to_string());
        let reference = Self::read_source_file(&path)?;
        if reference
            .as_ref()
            .is_some_and(|reference| reference.selector() != selector)
        {
            return Err("cache source reference selector does not match".into());
        }
        Ok(reference)
    }

    pub fn entry_source(&self, entry: &Entry) -> Result<Option<SourceRef>> {
        let reference = Self::read_source_file(&self.origin_path(entry.model(), entry.id()))?;
        if reference.as_ref().is_some_and(|reference| {
            reference.model() != entry.model() || reference.entry() != entry.id()
        }) {
            return Err("cache origin names a different model version".into());
        }
        Ok(reference)
    }

    /// List every valid source reference stored in this cache root.
    pub fn source_refs(&self) -> Result<Vec<SourceRef>> {
        let mut references = Vec::new();
        for path in read_dir(&self.root.join("sources"))? {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if PayloadId::parse(name).is_err() {
                continue;
            }
            if let Ok(Some(reference)) = Self::read_source_file(&path)
                && PayloadId::of(reference.selector().as_bytes()).to_string() == name
            {
                references.push(reference);
            }
        }
        Ok(references)
    }

    /// Acquisition references retained by caches without a per-version origin record.
    pub fn entry_source_refs(&self, entry: &Entry) -> Result<Vec<SourceRef>> {
        let mut references = Vec::new();
        for path in read_dir(&self.root.join("sources"))? {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if PayloadId::parse(name).is_err() {
                continue;
            }
            if let Some(reference) = Self::read_source_file(&path)? {
                if PayloadId::of(reference.selector().as_bytes()).to_string() != name {
                    return Err("cache source reference selector does not match".into());
                }
                if reference.model() == entry.model() && reference.entry() == entry.id() {
                    references.push(reference);
                }
            }
        }
        Ok(references)
    }

    fn read_source_file(path: &Path) -> Result<Option<SourceRef>> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(failure(error)),
        };
        let record: SourceRefRecord =
            serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        let (stored, revision, model, id, expected_envelope) = match record {
            SourceRefRecord::Legacy((stored, revision, model, id)) => {
                (stored, revision, model, id, None)
            }
            SourceRefRecord::Versioned {
                version,
                selector: stored,
                revision,
                model,
                entry: id,
                envelope_sha256,
            } => {
                if version != 2 {
                    return Err(
                        format!("unsupported cache source reference version {version}").into(),
                    );
                }
                let digest = PayloadId::parse(&envelope_sha256)?;
                (stored, revision, model, id, Some(*digest.as_bytes()))
            }
        };
        validate_name(&model, "model key")?;
        validate_name(&id, "entry id")?;
        Ok(Some(SourceRef {
            selector: stored,
            revision,
            model,
            entry: id,
            expected_envelope,
        }))
    }

    /// Resolve and lease a previously acquired entry without consulting its source.
    ///
    /// The returned `SourceRef` is the exact record used to lease the entry, so callers that
    /// validate an expected core identity do not reread a separately updated selector.
    pub fn resolve_source_ref_record(&self, selector: &str) -> Result<Option<(SourceRef, Entry)>> {
        let Some(reference) = self.read_source_ref(selector)? else {
            return Ok(None);
        };
        let _coordination = Lock::shared(self.lock_path("models", &reference.model))?;
        if !self
            .root
            .join("models")
            .join(&reference.model)
            .join(&reference.entry)
            .try_exists()
            .map_err(failure)?
        {
            return Ok(None);
        }
        self.entry(&reference.model, &reference.entry)
            .map(|entry| Some((reference, entry)))
    }

    /// Resolve the revision and lease of a previously acquired entry.
    pub fn resolve_source_ref(&self, selector: &str) -> Result<Option<(String, Entry)>> {
        self.resolve_source_ref_record(selector).map(|selected| {
            selected.map(|(reference, entry)| (reference.revision().to_owned(), entry))
        })
    }

    /// Return leased published entries under `model_key` whose primary `model.safetensors`
    /// carries the signed envelope digest `expected_envelope`, ordered with the model's selected
    /// default first.
    ///
    /// Each candidate acquires a non-blocking shared entry lease via `try_entry` before reading
    /// its header so concurrent eviction, collection, and uncommitted staging reservations cannot
    /// race or deadlock the scan. Unreadable entries and mismatched envelopes are skipped cleanly.
    pub fn entries_matching_envelope(
        &self,
        model_key: &str,
        expected_envelope: [u8; 32],
    ) -> Result<Vec<Entry>> {
        validate_name(model_key, "model key")?;
        if expected_envelope == [0u8; 32] {
            return Ok(Vec::new());
        }
        let directory = self.root.join("models").join(model_key);
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(failure(error)),
        };
        let mut versions = Vec::new();
        for entry in entries {
            let path = entry.map_err(failure)?.path();
            if let Some(name) = path.file_name().and_then(|name| name.to_str())
                && validate_name(name, "entry id").is_ok()
            {
                versions.push(name.to_owned());
            }
        }
        versions.sort();
        if versions.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(default) = self.ref_entry(model_key).ok().flatten()
            && let Some(pos) = versions.iter().position(|v| v == &default)
            && pos > 0
        {
            let selected = versions.remove(pos);
            versions.insert(0, selected);
        }
        let mut matched = Vec::new();
        for version in versions {
            let Some(entry) = self.try_entry(model_key, &version)? else {
                continue;
            };
            let primary = entry.directory().join("model.safetensors");
            if !fs::symlink_metadata(&primary).is_ok_and(|m| m.file_type().is_file()) {
                continue;
            }
            let envelope_matches = match reader::declared_format(&primary) {
                Ok(Some(format)) if format == PAYLOAD_FORMAT => {
                    reader::Metadata::open(&primary)
                        .ok()
                        .is_some_and(|meta| protection::sha256(&meta.envelope) == expected_envelope)
                }
                Ok(Some(format)) if format == "flare" || format == "flare-snapshot" => {
                    crate::runtime_core::legacy_envelope_digest(&primary)
                        .ok()
                        .is_some_and(|digest| digest == expected_envelope)
                }
                _ => false,
            };
            if envelope_matches {
                matched.push(entry);
            }
        }
        Ok(matched)
    }

    /// Read an entry's manifest summary without authenticating it. Listing reports these facts as
    /// unverified; `cache inspect` runs the shared verified inspection path instead.
    pub fn summarize_entry(&self, entry: &Entry) -> Result<EntrySummary> {
        match crate::core::reader::Metadata::open(entry.directory()) {
            Ok(metadata) => self.payload_summary(entry, &metadata),
            Err(_) => legacy_summary(self, entry),
        }
    }

    fn payload_summary(
        &self,
        entry: &Entry,
        metadata: &crate::core::reader::Metadata,
    ) -> Result<EntrySummary> {
        let envelope = crate::core::protection::envelope(&metadata.envelope)?;
        let core =
            crate::core::schema::wire::CoreBody::decode(envelope.core_body.as_slice())
                .map_err(|error| {
                    crate::error::Error::from(format!("invalid core body: {error}"))
                })?;
        // Only payloads this entry actually locates count toward its logical bytes. Cataloged
        // descriptors without a location belong to other closures.
        let located: BTreeSet<&[u8]> = metadata
            .locations
            .locations
            .iter()
            .filter(|location| {
                if location.file.is_empty() {
                    metadata.primary().tensor(&location.tensor).is_ok()
                } else {
                    fs::symlink_metadata(entry.directory().join(&location.file))
                        .is_ok_and(|metadata| metadata.is_file())
                }
            })
            .map(|location| location.payload_id.as_slice())
            .collect();
        let mut lengths: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        let mut add = |id: &[u8], nbytes: u64| {
            if located.contains(id) {
                lengths.entry(id.to_vec()).or_insert(nbytes);
            }
        };
        for payload in &core.payloads {
            add(&payload.id, payload.nbytes);
        }
        let ready_ids: BTreeSet<&str> = metadata
            .locations
            .available_deployments
            .iter()
            .map(String::as_str)
            .collect();
        let mut deployments = Vec::new();
        let body_store = metadata.body_store();
        for signed in &envelope.deployments {
            let raw = protection::read_deployment_body(signed, Some(body_store.as_ref()))?;
            let body = crate::core::schema::wire::DeploymentBody::decode(raw.as_ref())
                .map_err(|error| {
                    crate::error::Error::from(format!("invalid deployment body: {error}"))
                })?;
            for payload in &body.payloads {
                add(&payload.id, payload.nbytes);
            }
            for rank in &envelope.ranks {
                if rank.deployment == signed.index {
                    if let Ok(raw_rank) =
                        protection::read_rank_body(rank, Some(body_store.as_ref()))
                        && let Ok(rank_body) =
                            crate::core::schema::wire::RankBody::decode(raw_rank.as_ref())
                    {
                        // Rank payloads carry exported weights, graphs, and state.
                        for payload in &rank_body.payloads {
                            add(&payload.id, payload.nbytes);
                        }
                    }
                }
            }
            let tensor_parallel = schema::effective_tensor_parallel(&body)
                .ok_or_else(|| invalid("deployment has no ranks"))?;
            let contract = body.contract;
            let deployment_id = body.deployment_id.clone();
            let ready = ready_ids.is_empty() || ready_ids.contains(deployment_id.as_str());
            deployments.push(DeploymentSummary {
                id: deployment_id,
                tensor_parallel,
                ready,
                pages: contract.as_ref().map(|contract| contract.pages),
                state_rows: contract.as_ref().map(|contract| contract.state_rows),
                max_sequence_tokens: contract
                    .as_ref()
                    .map(|contract| contract.max_sequence_tokens),
                prefill_chunk_size: contract
                    .as_ref()
                    .map(|contract| contract.prefill_chunk_size),
            });
        }
        deployments.sort_by(|left, right| left.id.cmp(&right.id));
        Ok(EntrySummary {
            form: "payload",
            format_version: core.format_version,
            model_identity: core.model_identity,
            hardware_identity: core.hardware_identity,
            deployments,
            logical_bytes: lengths.values().copied().sum(),
            payloads: lengths.len(),
        })
    }

    /// The core primary of one entry: `model.safetensors` when present, otherwise the unique
    /// top-level container whose envelope parses as a signed core. Ambiguity is an error.
    pub fn primary(&self, entry: &Entry) -> Result<PathBuf> {
        let preferred = entry.directory().join("model.safetensors");
        if preferred.is_file() {
            return Ok(preferred);
        }
        let mut found: Option<PathBuf> = None;
        for candidate in read_dir(entry.directory())? {
            if candidate.extension().and_then(|value| value.to_str()) != Some("safetensors")
                || !candidate.is_file()
            {
                continue;
            }
            if crate::runtime_core::CoreClaim::read(&candidate).is_err() {
                continue;
            }
            if found.is_some() {
                return Err(format!(
                    "cache entry {}/{} has several core-like primaries",
                    entry.model(),
                    entry.id()
                )
                .into());
            }
            found = Some(candidate);
        }
        found.ok_or_else(|| {
            format!(
                "cache entry {}/{} has no primary",
                entry.model(),
                entry.id()
            )
            .into()
        })
    }

    /// Lease the published entry that contains `path`, when it lies inside this cache.
    ///
    /// Containment is checked on canonical paths and on validated name components, so a symlink
    /// or `..` component cannot escape `models/<model>/<entry>`. The entry lock is acquired before
    /// any caller reads through the path.
    pub fn entry_for_path(&self, path: &Path) -> Result<Option<Entry>> {
        let root = self.root.canonicalize().map_err(failure)?;
        let candidate = match path.canonicalize() {
            Ok(candidate) => candidate,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(failure(error)),
        };
        let Ok(relative) = candidate.strip_prefix(&root) else {
            return Ok(None);
        };
        let components: Vec<&std::ffi::OsStr> = relative.iter().collect();
        if components.first().and_then(|value| value.to_str()) != Some("models")
            || components.len() < 3
        {
            return Ok(None);
        }
        let model = components[1]
            .to_str()
            .ok_or("cache path model is not UTF-8")?;
        let entry = components[2]
            .to_str()
            .ok_or("cache path entry is not UTF-8")?;
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        let directory = self.root.join("models").join(model).join(entry);
        // Lock first, then re-check under the lock: a concurrent removal either wins before the
        // lock (we report None) or is blocked by the shared lease we return.
        let lease = Lock::shared(self.entry_lock(model, entry))?;
        if !directory.is_dir() {
            return Ok(None);
        }
        Ok(Some(Entry {
            model: model.to_owned(),
            id: entry.to_owned(),
            directory,
            _lease: lease,
        }))
    }

    /// Whether another process or handle currently leases one entry. Reporting only; the
    /// exclusive attempt is released immediately.
    pub fn is_leased(&self, model: &str, entry: &str) -> Result<bool> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        Ok(Lock::try_exclusive(self.entry_lock(model, entry))?.is_none())
    }

    /// Model keys this cache holds entries for, in sorted order.
    pub fn models(&self) -> Result<Vec<String>> {
        let mut models = Vec::new();
        for path in read_dir(&self.root.join("models"))? {
            if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                validate_name(name, "model key")?;
                if self
                    .model_directory_entries(&path)?
                    .is_some_and(|entries| !entries.is_empty())
                {
                    models.push(name.to_owned());
                }
            }
        }
        models.sort();
        Ok(models)
    }

    fn model_directory_entries(&self, model_directory: &Path) -> Result<Option<Vec<PathBuf>>> {
        match fs::symlink_metadata(model_directory) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => return Ok(None),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(failure(error)),
        }
        let entries = match fs::read_dir(model_directory) {
            Ok(entries) => entries,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(failure(error)),
        };
        let mut paths = Vec::new();
        for entry in entries {
            paths.push(entry.map_err(failure)?.path());
        }
        paths.sort();
        Ok(Some(paths))
    }

    /// Entry ids published for one model, in sorted order.
    pub fn versions(&self, model: &str) -> Result<Vec<String>> {
        validate_name(model, "model key")?;
        let directory = self.root.join("models").join(model);
        let entries = match fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(failure(error)),
        };
        let mut versions = Vec::new();
        for entry in entries {
            let path = entry.map_err(failure)?.path();
            if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                validate_name(name, "entry id")?;
                versions.push(name.to_owned());
            }
        }
        versions.sort();
        Ok(versions)
    }

    /// Clear a model's selected entry.
    pub fn clear_default(&self, model: &str) -> Result<()> {
        validate_name(model, "model key")?;
        let _publication = Lock::shared(self.publication_lock())?;
        let _coordination = Lock::exclusive(self.lock_path("models", model))?;
        match fs::remove_file(self.root.join("refs").join(model)) {
            Ok(()) => syncdir(&self.root.join("refs")),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(failure(error)),
        }
    }

    /// Remove one entry, refusing a lease holder and refusing to change the default unless the
    /// caller asked to clear it.
    pub fn remove(&self, model: &str, entry: &str, clear_default: bool) -> Result<()> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        let _publication = Lock::shared(self.publication_lock())?;
        let _coordination = Lock::exclusive(self.lock_path("models", model))?;
        let directory = self.root.join("models").join(model).join(entry);
        if !directory.is_dir() {
            return Err(format!("model entry {model}/{entry} is not published").into());
        }
        let selected = self.ref_entry(model)?.as_deref() == Some(entry);
        if selected && !clear_default {
            return Err(format!(
                "model entry {model}/{entry} is the selected default; select another entry or pass --clear-default"
            )
            .into());
        }
        let _lease = Lock::try_exclusive(self.entry_lock(model, entry))?
            .ok_or_else(|| format!("model entry {model}/{entry} is leased"))?;
        // Clear the default before deleting the entry: a failure must leave the
        // entry intact rather than a ref naming a directory that no longer exists.
        if selected {
            match fs::remove_file(self.root.join("refs").join(model)) {
                Ok(()) => syncdir(&self.root.join("refs"))?,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(failure(error)),
            }
        }
        remove_tree(&directory)?;
        self.remove_origin(model, entry)?;
        let model_directory = self.root.join("models").join(model);
        syncdir(&model_directory)?;
        self.remove_empty_model_dir(&model_directory)?;
        Ok(())
    }

    fn remove_origin(&self, model: &str, entry: &str) -> Result<()> {
        match fs::remove_file(self.origin_path(model, entry)) {
            Ok(()) => syncdir(&self.root.join("origins")),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(failure(error)),
        }
    }

    fn remove_empty_model_dir(&self, model_directory: &Path) -> Result<bool> {
        match fs::remove_dir(model_directory) {
            Ok(()) => {
                syncdir(&self.root.join("models"))?;
                Ok(true)
            }
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound
                        | io::ErrorKind::NotADirectory
                        | io::ErrorKind::DirectoryNotEmpty
                ) =>
            {
                Ok(false)
            }
            Err(error) => Err(failure(error)),
        }
    }

    /// Export a committed entry to a standalone directory, hardlinking objects
    /// where the filesystem allows and copying explicitly otherwise.
    ///
    /// The tree is assembled in a hidden sibling and renamed into place, so a
    /// failure never exposes a partial export or replaces existing output. The
    /// caller keeps the entry lease for the duration.
    pub fn export_entry(&self, entry: &Entry, destination: &Path) -> Result<()> {
        if fs::symlink_metadata(destination).is_ok() {
            return Err(format!(
                "export destination {} already exists",
                destination.display()
            )
            .into());
        }
        let parent = parent_of(destination);
        let name = destination
            .file_name()
            .ok_or_else(|| "export destination has no file name".to_string())?
            .to_string_lossy()
            .into_owned();
        fs::create_dir_all(parent).map_err(failure)?;
        let staging = parent.join(format!(".{name}.flare-{}", token()));
        let result = (|| {
            export_tree(&entry.directory, &staging)?;
            synchronize(&staging)?;
            seal(&staging)?;
            rename_noreplace(&staging, destination).map_err(failure)?;
            syncdir(parent)
        })();
        if result.is_err() {
            let _ = remove_tree(&staging);
        }
        result
    }

    /// Remove one published entry. Fails while any lease is held.
    pub fn evict(&self, model: &str, entry: &str) -> Result<()> {
        validate_name(model, "model key")?;
        validate_name(entry, "entry id")?;
        let _publication = Lock::shared(self.publication_lock())?;
        let _coordination = Lock::exclusive(self.lock_path("models", model))?;
        let _lease = Lock::try_exclusive(self.entry_lock(model, entry))?
            .ok_or_else(|| format!("model entry {model}/{entry} is leased"))?;
        let directory = self.root.join("models").join(model).join(entry);
        if directory.is_dir() {
            remove_tree(&directory)?;
            syncdir(&self.root.join("models").join(model))?;
        }
        self.remove_origin(model, entry)?;
        if self.ref_entry(model)?.as_deref() == Some(entry) {
            match fs::remove_file(self.root.join("refs").join(model)) {
                Ok(()) => syncdir(&self.root.join("refs"))?,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(failure(error)),
            }
        }
        self.remove_empty_model_dir(&self.root.join("models").join(model))?;
        Ok(())
    }

    /// Remove published entries that are strictly older than a readable entry of
    /// the same `(model, build)`, preserving each model's selected default,
    /// leased entries, and entries whose names do not follow the timestamped
    /// build naming scheme.
    pub fn prune_versions(&self) -> Result<Pruned> {
        let mut pruned = Pruned::default();
        for model in self.models()? {
            let _publication = Lock::shared(self.publication_lock())?;
            let _coordination = Lock::exclusive(self.lock_path("models", &model))?;
            let selected = self.ref_entry(&model)?;
            let versions = self.versions(&model)?;
            let mut by_build: BTreeMap<&str, Vec<(&str, (&str, u32))>> = BTreeMap::new();
            for version in &versions {
                let directory = self.root.join("models").join(&model).join(version);
                if !directory.is_dir() {
                    continue;
                }
                match super::naming::parse_version(version) {
                    Some(parsed) => {
                        by_build
                            .entry(parsed.build)
                            .or_default()
                            .push((version.as_str(), parsed.order()));
                    }
                    None => {
                        pruned.preserved_unrecognized.push(PrunedVersion {
                            model_key: model.clone(),
                            version: version.clone(),
                        });
                    }
                }
            }
            let mut removed_any = false;
            for entries in by_build.values_mut() {
                if entries.len() < 2 {
                    continue;
                }
                // Check newest candidates first so an unreadable newer entry cannot
                // displace the newest readable version of this build.
                entries.sort_by(|left, right| right.1.cmp(&left.1));
                let mut anchor = None;
                for (index, (version, _)) in entries[..entries.len() - 1].iter().enumerate() {
                    if self.is_readable_entry(&model, version)? {
                        anchor = Some(index);
                        break;
                    }
                }
                let Some(anchor) = anchor else {
                    continue;
                };
                for &(version, _) in &entries[anchor + 1..] {
                    if selected.as_deref() == Some(version) {
                        pruned.preserved_default.push(PrunedVersion {
                            model_key: model.clone(),
                            version: version.to_owned(),
                        });
                        continue;
                    }
                    let Some(_lease) = Lock::try_exclusive(self.entry_lock(&model, version))?
                    else {
                        pruned.preserved_leased.push(PrunedVersion {
                            model_key: model.clone(),
                            version: version.to_owned(),
                        });
                        continue;
                    };
                    let directory = self.root.join("models").join(&model).join(version);
                    if !directory.is_dir() {
                        continue;
                    }
                    remove_tree(&directory)?;
                    self.remove_origin(&model, version)?;
                    removed_any = true;
                    pruned.removed.push(PrunedVersion {
                        model_key: model.clone(),
                        version: version.to_owned(),
                    });
                }
            }
            if removed_any {
                let model_directory = self.root.join("models").join(&model);
                syncdir(&model_directory)?;
                self.remove_empty_model_dir(&model_directory)?;
            }
        }
        pruned.sort();
        Ok(pruned)
    }

    fn is_readable_entry(&self, model: &str, entry: &str) -> Result<bool> {
        let directory = self.root.join("models").join(model).join(entry);
        if !directory.is_dir() {
            return Ok(false);
        }
        let lease = Lock::shared(self.entry_lock(model, entry))?;
        let leased = Entry {
            model: model.to_owned(),
            id: entry.to_owned(),
            directory,
            _lease: lease,
        };
        Ok(self.summarize_entry(&leased).is_ok())
    }

    /// Reclaim abandoned staging work and objects no published entry or live
    /// staging tree references, under exclusive publication coordination.
    pub fn collect(&self) -> Result<Collected> {
        let _publication = Lock::exclusive(self.publication_lock())?;
        let mut collected = Collected::default();
        let mut live = HashSet::new();
        for model in read_dir(&self.root.join("models"))? {
            let Some(entries) = self.model_directory_entries(&model)? else {
                continue;
            };
            if entries.is_empty() {
                if self.remove_empty_model_dir(&model)? {
                    collected.empty_models += 1;
                }
                continue;
            }
            for entry in entries {
                collect_inodes(&entry, &mut live)?;
            }
        }
        for tree in read_dir(&self.root.join("staging/trees"))? {
            // A staging transaction that carries a Hugging Face transport cache is a
            // resumable download partial. It is preserved here and reclaimed only by
            // `flare models gc --downloads`, which also checks the transport locks.
            if is_legacy_hub_transport(&tree) {
                collect_inodes(&tree, &mut live)?;
                collected.preserved_transport += 1;
                continue;
            }
            let Some(token) = tree.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let Some(_lease) = Lock::try_exclusive(self.lock_path("staging", token))? else {
                collect_inodes(&tree, &mut live)?;
                continue;
            };
            remove_tree(&tree)?;
            collected.staging += 1;
        }
        let orbit_cores = self.root.join("staging/orbit/cores");
        if orbit_cores.is_dir() {
            for item in read_dir(&orbit_cores)? {
                let Some(name) = item.file_name().and_then(|name| name.to_str()) else {
                    continue;
                };
                if name.starts_with('.') {
                    continue;
                }
                let Some(_lease) = Lock::try_exclusive(orbit_cores.join(".locks").join(name))?
                else {
                    collect_inodes(&item, &mut live)?;
                    continue;
                };
                if item.is_dir() {
                    remove_tree(&item)?;
                } else {
                    remove_file(&item).map_err(failure)?;
                }
                collected.staging += 1;
            }
        }
        for (directory, legacy) in [("blobs", false), ("blobs/legacy", true)] {
            let path = self.root.join(directory);
            for item in read_dir(&path)? {
                let Some(name) = item.file_name().and_then(|name| name.to_str()) else {
                    continue;
                };
                let Ok(id) = PayloadId::parse(name.trim_end_matches(".safetensors")) else {
                    continue;
                };
                let Some(_holding) = Lock::try_exclusive(self.lock_path("blobs", &id.to_hex()))?
                else {
                    continue;
                };
                let identity = inode(&item)
                    .ok_or_else(|| format!("cannot identify cached object {}", item.display()))?;
                if live.contains(&identity) {
                    continue;
                }
                remove_file(&item).map_err(failure)?;
                collected.objects += 1;
                collected.legacy += usize::from(legacy);
            }
            syncdir(&path)?;
        }
        let orbit_blobs = self.root.join("staging/orbit/blobs");
        if orbit_blobs.is_dir() {
            for item in read_dir(&orbit_blobs)? {
                let Some(identity) = inode(&item) else {
                    continue;
                };
                if live.contains(&identity) {
                    continue;
                }
                if item.is_file() {
                    remove_file(&item).map_err(failure)?;
                    collected.objects += 1;
                }
            }
            syncdir(&orbit_blobs)?;
        }
        for directory in ["staging/incoming", "staging/wrapped"] {
            for item in read_dir(&self.root.join(directory))? {
                let Some(token) = item.file_name().and_then(|name| name.to_str()) else {
                    continue;
                };
                let Some(_lease) = Lock::try_exclusive(self.lock_path("staging", token))? else {
                    continue;
                };
                if item.is_file() {
                    remove_file(&item).map_err(failure)?;
                }
            }
        }
        Ok(collected)
    }

    /// Write one companion wrapper, hashing the payload as it streams once.
    fn stage_payload(
        &self,
        length: u64,
        source: impl Read,
    ) -> Result<(Transaction, PathBuf, PayloadId)> {
        let transaction = Transaction::begin(self)?;
        let staged = transaction.staging_file("wrapped")?;
        let result = (|| {
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staged)
                .map_err(failure)?;
            // Everything runs synchronously in this call, so a caller-thread
            // reader needs only shared cells, not Send or a mutex.
            let digest = std::rc::Rc::new(std::cell::RefCell::new(DigestContext::new(&SHA256)));
            let hasher = std::rc::Rc::clone(&digest);
            let source = std::rc::Rc::new(std::cell::RefCell::new(Some(source)));
            let handle = std::rc::Rc::clone(&source);
            let mut cursor = 0u64;
            let reader = move |offset: u64, buffer: &mut [u8]| -> Result<()> {
                if offset != cursor {
                    return Err("payload source must be read sequentially".into());
                }
                let mut guard = handle.borrow_mut();
                let reader = guard
                    .as_mut()
                    .ok_or_else(|| "payload source is closed".to_string())?;
                reader.read_exact(buffer).map_err(failure)?;
                cursor += buffer.len() as u64;
                hasher.borrow_mut().update(buffer);
                Ok(())
            };
            let mut writer = Writer::new(&mut output, PAYLOAD_FORMAT)?;
            writer.add(COMPANION_TENSOR, length, Source::Reader(Box::new(reader)))?;
            writer.finish()?;
            let mut guard = source.borrow_mut();
            if let Some(reader) = guard.as_mut() {
                let mut extra = [0u8; 1];
                if reader.read(&mut extra).map_err(failure)? != 0 {
                    return Err(format!("source carries bytes beyond the declared {length}").into());
                }
            }
            drop(guard);
            output.sync_all().map_err(failure)?;
            drop(output);
            let context = std::rc::Rc::try_unwrap(digest)
                .map_err(|_| "payload digest remains shared".to_string())?
                .into_inner();
            Ok((
                transaction,
                staged.clone(),
                PayloadId::from_digest(context.finish()),
            ))
        })();
        match result {
            Ok(value) => Ok(value),
            Err(error) => {
                let _ = fs::remove_file(&staged);
                Err(error)
            }
        }
    }

    fn publish_payload(
        &self,
        transaction: &Transaction,
        staged: &Path,
        id: PayloadId,
        length: u64,
    ) -> Result<PayloadObject> {
        self.publish_payload_inner(transaction, staged, id, length, true)
    }

    /// Publish a payload freshly written, hashed, and synced by `stage_payload`.
    ///
    /// When `install_payload` hardlinks the newly created immutable inode into
    /// place under the shared publication lock, its exact bytes were already
    /// hashed during staging, so re-reading the entire blob is skipped. A race
    /// against an existing blob still verifies the existing object inside
    /// `install_payload`.
    pub(crate) fn publish_verified_payload(
        &self,
        transaction: &Transaction,
        staged: &Path,
        id: PayloadId,
        length: u64,
    ) -> Result<PayloadObject> {
        self.publish_payload_inner(transaction, staged, id, length, false)
    }

    fn publish_payload_inner(
        &self,
        _transaction: &Transaction,
        staged: &Path,
        id: PayloadId,
        length: u64,
        verify_newly_installed: bool,
    ) -> Result<PayloadObject> {
        let _publication = Lock::shared(self.publication_lock())?;
        let result = (|| {
            let destination = self.root.join("blobs").join(id.file_name());
            let newly_installed = self.install_payload(staged, &destination, id, length)?;
            syncdir(&self.root.join("blobs"))?;
            let guard = Lock::shared(self.lock_path("blobs", &id.to_hex()))?;
            let slice = Container::open(&destination)?.tensor(COMPANION_TENSOR)?;
            if slice.len() != length {
                return Err(format!(
                    "installed object {id} holds {} bytes, expected {length}",
                    slice.len()
                )
                .into());
            }
            if verify_newly_installed && newly_installed {
                verify_slice(&slice, id, None)?;
            }
            Ok(PayloadObject {
                id,
                path: destination,
                slice,
                _guard: Arc::new(guard),
            })
        })();
        if result.is_err() {
            let _ = remove_file(staged);
        }
        result
    }

    /// Install one verified wrapper object without ever replacing existing bytes.
    /// Returns `true` when `staged` was hardlinked into place as the new object,
    /// or `false` when an existing verified object was already present.
    fn install_payload(
        &self,
        staged: &Path,
        destination: &Path,
        id: PayloadId,
        length: u64,
    ) -> Result<bool> {
        make_immutable(staged).map_err(failure)?;
        match fs::hard_link(staged, destination) {
            Ok(()) => {
                remove_file(staged).map_err(failure)?;
                Ok(true)
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let slice = Container::open(destination)?.tensor(COMPANION_TENSOR)?;
                if slice.len() != length {
                    return Err(format!(
                        "object {id} holds {} bytes, expected {length}",
                        slice.len()
                    )
                    .into());
                }
                verify_slice(&slice, id, None)?;
                make_immutable(destination).map_err(failure)?;
                remove_file(staged).map_err(failure)?;
                Ok(false)
            }
            Err(error) => Err(failure(error)),
        }
    }

    /// Install one legacy container after hashing its complete bytes.
    fn install_legacy(&self, staged: &Path, destination: &Path, id: PayloadId) -> Result<()> {
        make_immutable(staged).map_err(failure)?;
        match fs::hard_link(staged, destination) {
            Ok(()) => {
                remove_file(staged).map_err(failure)?;
                Ok(())
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                verify_file(destination, id)?;
                make_immutable(destination).map_err(failure)?;
                remove_file(staged).map_err(failure)
            }
            Err(error) => Err(failure(error)),
        }
    }

    /// Install one selected deployment's ready closure as a directory cache entry.
    ///
    /// Absent payloads are hashed against their signed identities while entering
    /// the object store. Cached immutable payloads are reused after length checks.
    /// The entry primary is rebuilt from pinned metadata tensors with locations
    /// rewritten to the entry-relative companions. The returned entry stays leased
    /// until the caller drops it, so the ref switch and a subsequent load cannot race
    /// eviction.
    pub fn install_core_staged(
        &self,
        source: CoreSource<'_>,
        model_key: &str,
        entry: &str,
    ) -> Result<Entry> {
        let plan = self.plan_acquisition(source)?;
        self.install_planned(plan, model_key, entry)
    }

    /// Install and select one ready closure.
    pub fn install_core(
        &self,
        source: CoreSource<'_>,
        model_key: &str,
        entry: &str,
    ) -> Result<Entry> {
        let entry = self.install_core_staged(source, model_key, entry)?;
        self.publish_entry(&entry)?;
        Ok(entry)
    }

    fn write_ref(&self, model: &str, entry: &str) -> Result<()> {
        let directory = self.root.join("refs");
        let expected = format!("{entry}\n");
        let target = directory.join(model);
        if fs::read_to_string(&target).ok().as_deref() == Some(expected.as_str()) {
            return Ok(());
        }
        let temporary = directory.join(format!(".ref-{}", token()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(failure)?;
        io::Write::write_all(&mut file, expected.as_bytes()).map_err(failure)?;
        file.sync_all().map_err(failure)?;
        drop(file);
        fs::rename(&temporary, target).map_err(failure)?;
        syncdir(&directory)
    }

    fn entry_lock(&self, model: &str, entry: &str) -> PathBuf {
        self.lock_path("entries", &format!("{model}--{entry}"))
    }

    fn publication_lock(&self) -> PathBuf {
        self.root.join("locks/publication.lock")
    }

    fn lock_path(&self, kind: &str, key: &str) -> PathBuf {
        self.root
            .join("locks")
            .join(kind)
            .join(format!("{key}.lock"))
    }
}

/// One transaction's stable lock and working-file namespace.
pub(crate) struct Transaction {
    root: PathBuf,
    token: String,
    _lease: Lock,
}

impl Transaction {
    pub(crate) fn begin(root: &Root) -> Result<Self> {
        let token = token();
        let lease = Lock::exclusive(root.lock_path("staging", &token))?;
        Ok(Self {
            root: root.path().to_owned(),
            token,
            _lease: lease,
        })
    }

    pub(crate) fn staging_file(&self, directory: &str) -> Result<PathBuf> {
        let path = self.root.join("staging").join(directory).join(&self.token);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(failure)?;
        }
        Ok(path)
    }
}

/// Counts payload bytes at actual reader boundaries for one acquisition.
struct ProgressReader<R> {
    inner: R,
    progress: Option<progress::AcquisitionProgress>,
}

impl<R: Read> Read for ProgressReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.inner.read(buffer)?;
        if let Some(progress) = &self.progress {
            progress.record_local_source_bytes(count as u64);
            progress.record_verification_bytes(count as u64);
        }
        Ok(count)
    }
}

/// Incremental writer passed to [`Root::capture_streaming_payload`].
pub struct StreamingPayloadWriter {
    output: io::BufWriter<File>,
    digest: DigestContext,
    length: u64,
}

impl StreamingPayloadWriter {
    pub fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        use std::io::Write as _;
        if bytes.is_empty() {
            return Ok(());
        }
        self.length = self
            .length
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| "streaming payload length overflow".to_string())?;
        self.digest.update(bytes);
        self.output.write_all(bytes).map_err(failure)
    }

    pub fn length(&self) -> u64 {
        self.length
    }
}

/// Streams one verified payload slice into the object store.
struct SliceReader {
    slice: Slice,
    offset: u64,
}

impl Read for SliceReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let remaining = self.slice.len().saturating_sub(self.offset);
        let count = (output.len() as u64).min(remaining) as usize;
        if count == 0 {
            return Ok(0);
        }
        self.slice
            .read_at(self.offset, &mut output[..count])
            .map_err(|error| io::Error::other(error.to_string()))?;
        self.offset += count as u64;
        Ok(count)
    }
}

/// An authenticated core and the primary it was read from.
///
/// The pair is produced by verification itself: the metadata primary is read
/// first and the envelope bytes from that same file are what get verified, so a
/// caller cannot present one core's signatures with another core's bytes.
pub struct CoreSource<'a> {
    verified: Vec<protection::VerifiedCore>,
    metadata: reader::Metadata,
    deployments: Vec<String>,
    union_ids: Vec<Vec<u8>>,
    asset_payloads: BTreeSet<Vec<u8>>,
    _source: std::marker::PhantomData<&'a ()>,
}

/// Return every payload identity a selected closure needs and verify each is
/// located in `metadata`.
pub fn selected_payload_closure(
    metadata: &reader::Metadata,
    verified: &[protection::VerifiedCore],
) -> Result<BTreeSet<Vec<u8>>> {
    let mut needed: BTreeSet<Vec<u8>> = BTreeSet::new();
    for core in verified {
        needed.extend(reader::required_payloads(core)?);
    }
    let located = located_payload_ids(metadata);
    for id in &needed {
        if !located.contains(id) {
            return Err(invalid("required payload is not located in source core"));
        }
    }
    let _ = Root::merged_catalog(verified, needed.iter().cloned())?;
    Ok(needed)
}

impl<'a> CoreSource<'a> {
    pub fn open(
        path: &Path,
        publishers: &[crate::runtime_core::Publisher],
        selection: protection::Selection,
    ) -> Result<Self> {
        let metadata = reader::Metadata::open(path)?;
        let verified = protection::verify_metadata(&metadata, publishers, selection)?;
        if !verified.is_executable() {
            return Err("installation requires a selected prepared deployment".into());
        }
        let deployments = verified
            .deployment()
            .map(|deployment| vec![deployment.deployment_id.clone()])
            .unwrap_or_default();
        let asset_payloads = core_asset_payloads(&verified);
        Ok(Self {
            verified: vec![verified],
            metadata,
            deployments,
            union_ids: Vec::new(),
            asset_payloads,
            _source: std::marker::PhantomData,
        })
    }

    /// Pair an already verified core with the primary it was read from.
    pub fn new(metadata: reader::Metadata, verified: protection::VerifiedCore) -> Result<Self> {
        if !verified.matches_envelope(&metadata.envelope) {
            return Err("verified core does not match this primary".into());
        }
        if !verified.is_executable() {
            return Err("installation requires a selected prepared deployment".into());
        }
        let deployments = verified
            .deployment()
            .map(|deployment| vec![deployment.deployment_id.clone()])
            .unwrap_or_default();
        let asset_payloads = core_asset_payloads(&verified);
        Ok(Self {
            verified: vec![verified],
            metadata,
            deployments,
            union_ids: Vec::new(),
            asset_payloads,
            _source: std::marker::PhantomData,
        })
    }

    /// Pair already-verified deployments with the primary they were read from.
    pub fn from_verified(
        metadata: reader::Metadata,
        verified: Vec<protection::VerifiedCore>,
    ) -> Result<Self> {
        if verified.is_empty() {
            return Err("installation requires at least one selected deployment".into());
        }
        let envelope_digest = protection::sha256(&metadata.envelope);
        let mut deployments = Vec::with_capacity(verified.len());
        let mut asset_payloads = BTreeSet::new();
        let mut union_ids = Vec::new();
        let mut seen_union = BTreeSet::new();
        let track_union = verified.len() > 1;
        for core in &verified {
            if core.envelope_digest() != envelope_digest {
                return Err("verified core does not match this primary".into());
            }
            if !core.is_executable() {
                return Err("installation requires a selected prepared deployment".into());
            }
            let deployment = core
                .deployment()
                .ok_or_else(|| "selection has no authenticated deployment".to_string())?;
            if !deployments.contains(&deployment.deployment_id) {
                deployments.push(deployment.deployment_id.clone());
            }
            asset_payloads.extend(core_asset_payloads(core));
            if track_union {
                for id in reader::required_payloads(core)? {
                    if seen_union.insert(id.clone()) {
                        union_ids.push(id);
                    }
                }
            }
        }
        Ok(Self {
            verified,
            metadata,
            deployments,
            union_ids,
            asset_payloads,
            _source: std::marker::PhantomData,
        })
    }

    /// Verify every requested deployment from this primary and union their closures.
    pub fn union(
        mut self,
        publishers: &[crate::runtime_core::Publisher],
        selections: &[protection::Selection],
    ) -> Result<Self> {
        if selections.is_empty() {
            return Err("installation requires at least one selected deployment".into());
        }
        let mut previous = std::mem::take(&mut self.verified);
        self.verified = Vec::with_capacity(selections.len());
        self.deployments.clear();
        self.asset_payloads.clear();
        self.union_ids.clear();
        let mut seen_union = BTreeSet::new();
        for selection in selections {
            let reused = match previous
                .iter()
                .position(|core| core.selection() == *selection)
            {
                Some(index)
                    if protection::publisher_authorized(publishers, previous[index].publisher())? =>
                {
                    Some(previous.swap_remove(index))
                }
                _ => None,
            };
            let verified = match reused {
                Some(verified) => verified,
                None => protection::verify_metadata(&self.metadata, publishers, *selection)?,
            };
            let deployment = verified
                .deployment()
                .ok_or_else(|| "selection has no authenticated deployment".to_string())?;
            if !self.deployments.contains(&deployment.deployment_id) {
                self.deployments.push(deployment.deployment_id.clone());
            }
            self.asset_payloads.extend(core_asset_payloads(&verified));
            for id in reader::required_payloads(&verified)? {
                if seen_union.insert(id.clone()) {
                    self.union_ids.push(id);
                }
            }
            self.verified.push(verified);
        }
        Ok(self)
    }

    pub fn verified(&self) -> &[protection::VerifiedCore] {
        &self.verified
    }

    pub fn metadata(&self) -> &reader::Metadata {
        &self.metadata
    }
}

/// Write the entry primary from bounded metadata and authenticated asset uses.
///
/// Only the signed envelope, the rewritten locations, and payload tensors that
/// authenticated assets reference are copied. Untrusted tensor names in the
/// source header grant nothing: any other `frontend.*` entry is ignored, and
/// asset bytes keep their signed lengths. The primary streams into its staged
/// file, so no payload-sized buffer is ever formed.
const INSTALL_WORKERS: usize = 8;
const LOW_RAM_INSTALL_WORKERS: usize = 4;
const LOW_RAM_THRESHOLD_BYTES: u64 = 16 << 30;

fn install_worker_limit_for_host(total_host_ram: Option<u64>) -> usize {
    match total_host_ram {
        Some(bytes) if bytes > 0 && bytes < LOW_RAM_THRESHOLD_BYTES => LOW_RAM_INSTALL_WORKERS,
        _ => INSTALL_WORKERS,
    }
}

fn write_primary(
    staging: &Staging,
    source: &CoreSource<'_>,
    locations: Vec<wire::PayloadLocation>,
    progress: Option<&progress::AcquisitionProgress>,
) -> Result<()> {
    use prost::Message;
    let metadata = &source.metadata;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(staging.directory().join("model.safetensors"))
        .map_err(failure)?;
    let mut writer = Writer::new(&mut file, crate::core::container::PAYLOAD_FORMAT)?;
    let manifest = metadata.primary().tensor(reader::MANIFEST)?;
    writer.add(reader::MANIFEST, manifest.len(), Source::Slice(manifest))?;
    let envelope = protection::envelope(&metadata.envelope)?;
    for (sha256, stored_nbytes) in protection::external_body_refs(&envelope)? {
        let name = reader::external_body_tensor(&sha256);
        let tensor = metadata.primary().tensor(&name)?;
        if tensor.len() != stored_nbytes {
            return Err(format!(
                "external metadata body {name} has {} bytes, expected {stored_nbytes}",
                tensor.len()
            )
            .into());
        }
        let declared = PayloadId::from_bytes(sha256);
        if tensor.digest_with(progress)? != declared {
            return Err(format!(
                "external metadata body {name} bytes differ from their SHA-256 digest"
            )
            .into());
        }
        writer.add(&name, stored_nbytes, Source::Slice(tensor))?;
    }
    let encoded = wire::LocationSet {
        version: metadata.locations.version,
        locations,
        available_deployments: source.deployments.clone(),
        external_repositories: Vec::new(),
    }
    .encode_to_vec();
    writer.add(
        reader::LOCATIONS,
        encoded.len() as u64,
        Source::Bytes(encoded),
    )?;
    let placed: BTreeMap<Vec<u8>, &wire::PayloadLocation> = metadata
        .locations
        .locations
        .iter()
        .map(|location| (location.payload_id.clone(), location))
        .collect();
    let mut embedded = BTreeSet::new();
    let mut assets: Vec<&wire::PayloadUse> = Vec::new();
    for verified in &source.verified {
        assets.extend(
            verified
                .core()
                .assets
                .iter()
                .filter_map(|asset| asset.payload.as_ref()),
        );
    }
    for asset in assets {
        let Some(slice) = asset.slice.as_ref() else {
            continue;
        };
        let Some(location) = placed.get(&slice.payload_id) else {
            continue;
        };
        if !location.file.is_empty() || !embedded.insert(location.tensor.clone()) {
            continue;
        }
        let tensor = metadata.primary().tensor(&location.tensor)?;
        let declared = PayloadId::from_bytes(
            slice
                .payload_id
                .as_slice()
                .try_into()
                .map_err(|_| "embedded asset identity is not 32 bytes".to_string())?,
        );
        let digest = tensor.digest_with(progress)?;
        if let Some(progress) = progress {
            progress.record_local_source_bytes(tensor.len());
        }
        if digest != declared {
            return Err("embedded asset bytes differ from their signed identity".into());
        }
        let length = tensor.len();
        let slice = tensor.clone();
        let mut cursor = 0u64;
        let reader_progress = progress.cloned();
        let reader = move |offset: u64, buffer: &mut [u8]| -> Result<()> {
            if offset != cursor {
                return Err("embedded asset copy must read sequentially".into());
            }
            slice.read_at(cursor, buffer)?;
            if let Some(progress) = &reader_progress {
                progress.record_local_source_bytes(buffer.len() as u64);
            }
            cursor += buffer.len() as u64;
            Ok(())
        };
        writer.add(
            &location.tensor,
            length,
            Source::Reader(Box::new(reader)),
        )?;
    }
    writer.finish()?;
    file.sync_all().map_err(failure)?;
    Ok(())
}

fn unique_nonce(seq: u64) -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::time::{SystemTime, UNIX_EPOCH};

    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u32(std::process::id());
    hasher.write_u64(seq);
    hasher.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
    );
    hasher.finish()
}

fn token() -> String {
    let seq = TRANSACTION.fetch_add(1, Ordering::Relaxed);
    format!("{}-{:016x}-{seq:x}", std::process::id(), unique_nonce(seq))
}

/// One staged entry tree that is not yet published.
pub struct Staging {
    root: Root,
    _transaction: Transaction,
    model: String,
    entry: String,
    directory: PathBuf,
    copied: bool,
    published: bool,
    /// Exclusive entry-name reservation held until this tree is committed or dropped.
    reservation: Option<Lock>,
}

impl Staging {
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// The entry id this staging transaction will publish.
    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// Link one published object into the staged tree.
    pub fn link(&mut self, object: &PayloadObject, relative: &str) -> Result<()> {
        self.link_shared(object, relative)
    }

    fn link_shared(&self, object: &PayloadObject, relative: &str) -> Result<()> {
        self.link_path(object.path(), object.id(), relative)
    }

    fn link_path(&self, source: &Path, id: PayloadId, relative: &str) -> Result<()> {
        validate_relative_path(relative)?;
        let _publication = Lock::shared(self.root.publication_lock())?;
        let destination = self.directory.join(relative);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(failure)?;
        }
        match fs::hard_link(source, &destination) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::CrossesDevices => Err(format!(
                "object {id} cannot be hardlinked from another filesystem"
            )
            .into()),
            Err(error) => Err(failure(error)),
        }
    }

    /// Copy one published object into the staged tree for a standalone export.
    pub fn copy(&mut self, object: &PayloadObject, relative: &str) -> Result<()> {
        validate_relative_path(relative)?;
        let _publication = Lock::shared(self.root.publication_lock())?;
        let destination = self.directory.join(relative);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(failure)?;
        }
        copy_file(object.path(), &destination).map_err(failure)?;
        self.copied = true;
        Ok(())
    }

    /// Write one small file such as the entry primary.
    pub fn write(&mut self, relative: &str, bytes: &[u8]) -> Result<()> {
        validate_relative_path(relative)?;
        let destination = self.directory.join(relative);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(failure)?;
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&destination)
            .map_err(failure)?;
        io::Write::write_all(&mut file, bytes).map_err(failure)?;
        file.sync_all().map_err(failure)
    }

    /// Stage one file into this uncommitted tree using a unique temporary file and an atomic
    /// rename coordinated with [`Root::collect`].
    ///
    /// `write` receives a unique temporary path inside the target parent directory and writes and
    /// syncs its contents without holding the cache publication lock. On success the temporary
    /// file is atomically renamed to `relative` under the shared publication lock so concurrent
    /// collection cannot observe a disappearing temporary file and no partial write becomes
    /// visible at `relative`. On failure the temporary file is removed under the shared
    /// publication lock.
    pub fn write_atomic(
        &self,
        relative: &str,
        write: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<PathBuf> {
        validate_relative_path(relative)?;
        let destination = self.directory.join(relative);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(failure)?;
        }
        let temp = staged_temp_path(&destination, "stage")?;
        if let Err(err) = write(&temp) {
            let _ = self.root.discard_linked_temp(&temp);
            return Err(err);
        }
        self.root.publish_linked_temp(&temp, &destination)?;
        Ok(destination)
    }

    /// Publish this complete tree as a cache entry and return its lease.
    pub fn commit(mut self) -> Result<Entry> {
        if self.copied {
            return Err("copied payloads belong to a standalone export".into());
        }
        let _publication = Lock::shared(self.root.publication_lock())?;
        synchronize(&self.directory)?;
        seal(&self.directory)?;
        let _coordination = Lock::exclusive(self.root.lock_path("models", &self.model))?;
        let models = self.root.path().join("models").join(&self.model);
        fs::create_dir_all(&models).map_err(failure)?;
        let destination = models.join(&self.entry);
        match fs::symlink_metadata(&destination) {
            Ok(_) => {
                return Err(
                    format!("model entry {}/{} already exists", self.model, self.entry).into(),
                );
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(failure(error)),
        }
        fs::rename(&self.directory, &destination).map_err(failure)?;
        syncdir(&models)?;
        syncdir(&self.root.path().join("models"))?;
        syncdir(&self.root.path().join("staging/trees"))?;
        // A named reservation already holds this entry's lock exclusively on one descriptor;
        // downgrading that same descriptor avoids acquiring a second shared lock on a new
        // descriptor while the exclusive lock is held, which would deadlock.
        let lease = match self.reservation.take() {
            Some(reservation) => reservation.downgrade()?,
            None => Lock::shared(self.root.entry_lock(&self.model, &self.entry))?,
        };
        let (model, id) = (self.model.clone(), self.entry.clone());
        self.published = true;
        Ok(Entry {
            model,
            id,
            directory: destination,
            _lease: lease,
        })
    }

    /// Publish this tree outside the cache as a standalone export artifact.
    ///
    /// A cross-filesystem destination is assembled in a hidden sibling directory
    /// and renamed into place, so a failed or interrupted export never exposes a
    /// partial tree and never replaces an existing output.
    pub fn commit_standalone(mut self, destination: &Path) -> Result<()> {
        synchronize(&self.directory)?;
        if fs::symlink_metadata(destination).is_ok() {
            return Err(format!(
                "export destination {} already exists",
                destination.display()
            )
            .into());
        }
        let parent = parent_of(destination);
        let name = destination
            .file_name()
            .ok_or_else(|| "export destination has no file name".to_string())?
            .to_string_lossy()
            .into_owned();
        let staging = parent.join(format!(".{name}.flare-{}", token()));
        fs::create_dir_all(parent).map_err(failure)?;
        if let Err(error) = copy_tree(&self.directory, &staging) {
            let _ = remove_tree(&staging);
            return Err(error);
        }
        if let Err(error) = synchronize(&staging) {
            let _ = remove_tree(&staging);
            return Err(error);
        }
        if let Err(error) = rename_noreplace(&staging, destination) {
            let _ = remove_tree(&staging);
            return Err(failure(error));
        }
        syncdir(parent)?;
        let _ = remove_tree(&self.directory);
        self.published = true;
        Ok(())
    }

    /// Discard the staged tree.
    pub fn abort(mut self) {
        if let Ok(_publication) = Lock::shared(self.root.publication_lock()) {
            let _ = remove_tree(&self.directory);
        }
        self.published = true;
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.published
            && let Ok(_publication) = Lock::shared(self.root.publication_lock())
        {
            let _ = remove_tree(&self.directory);
        }
    }
}

/// One published entry held open by a lease.
pub struct Entry {
    model: String,
    id: String,
    directory: PathBuf,
    _lease: Lock,
}

impl Entry {
    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Pinned handle to one entry-relative file.
    pub fn open(&self, relative: &str) -> Result<Arc<File>> {
        Ok(open_relative(&self.directory, relative)?.1)
    }

    /// One payload held by this entry, parsed from the exact opened handle.
    pub fn payload(&self, relative: &str) -> Result<Slice> {
        let (_, file) = open_relative(&self.directory, relative)?;
        Container::open_pinned(file)?.tensor(COMPANION_TENSOR)
    }
}

/// A remembered acquisition selector: the resolved revision, the entry it produced,
/// and the signed envelope identity authenticated when the source was acquired.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRef {
    selector: String,
    revision: String,
    model: String,
    entry: String,
    expected_envelope: Option<[u8; 32]>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum SourceRefRecord {
    Legacy((String, String, String, String)),
    Versioned {
        version: u32,
        selector: String,
        revision: String,
        model: String,
        entry: String,
        envelope_sha256: String,
    },
}

impl SourceRef {
    pub fn selector(&self) -> &str {
        &self.selector
    }
    pub fn revision(&self) -> &str {
        &self.revision
    }
    pub fn model(&self) -> &str {
        &self.model
    }
    pub fn entry(&self) -> &str {
        &self.entry
    }
    pub fn expected_envelope(&self) -> Option<[u8; 32]> {
        self.expected_envelope
    }
}

/// Manifest facts a cache listing reports without authenticating the entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntrySummary {
    pub form: &'static str,
    pub format_version: u32,
    pub model_identity: String,
    pub hardware_identity: String,
    pub deployments: Vec<DeploymentSummary>,
    pub logical_bytes: u64,
    pub payloads: usize,
}

/// Crate-sealed verification evidence for immutable staged companion payload slices.
///
/// Populated exclusively inside `flare-helios` by `VerifiedCore::verify_stored_data_with_evidence`
/// after sealing single-link companion files read-only and hashing their bytes. Passing this
/// evidence to [`Root::deduplicate_staged_payloads_verified`] lets cold adoption skip a redundant
/// second SHA-256 pass only when the linked inode remains read-only, single-link before `linkat`,
/// and unchanged in `(dev, ino, mtime, mtime_nsec, length, header)`.
#[derive(Clone, Copy)]
enum PrestageBlobKind {
    Payload,
    Legacy,
}

/// Result of pre-staging verified companions from the shared blob store into a [`Staging`] tree.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrestagedCompanions {
    /// Entry-relative companion paths hardlinked and verified into the staging tree.
    pub files: BTreeSet<String>,
    /// Crate-sealed inode evidence for immutable pre-staged companions in this transaction.
    pub verified: VerifiedStagedPayloads,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifiedStagedPayloads {
    #[cfg(unix)]
    verified: BTreeMap<(PayloadId, (u64, u64), u64, u64), (u64, i64, i64, i64, i64)>,
}

impl VerifiedStagedPayloads {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        #[cfg(unix)]
        {
            self.verified.is_empty()
        }
        #[cfg(not(unix))]
        {
            true
        }
    }

    pub fn len(&self) -> usize {
        #[cfg(unix)]
        {
            self.verified.len()
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        id: PayloadId,
        dev: u64,
        ino: u64,
        offset: u64,
        len: u64,
        file_len: u64,
        mtime_sec: i64,
        mtime_nsec: i64,
        ctime_sec: i64,
        ctime_nsec: i64,
    ) {
        self.verified.insert(
            (id, (dev, ino), offset, len),
            (file_len, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec),
        );
    }

    #[cfg(unix)]
    pub(crate) fn lookup(
        &self,
        id: PayloadId,
        inode: (u64, u64),
        offset: u64,
        len: u64,
    ) -> Option<PreverifiedInode> {
        self.verified.get(&(id, inode, offset, len)).map(
            |&(_file_len, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec)| PreverifiedInode {
                dev: inode.0,
                ino: inode.1,
                mtime_sec,
                mtime_nsec,
                ctime_sec,
                ctime_nsec,
            },
        )
    }

    #[cfg(not(unix))]
    pub(crate) fn lookup(
        &self,
        _id: PayloadId,
        _inode: (u64, u64),
        _offset: u64,
        _len: u64,
    ) -> Option<PreverifiedInode> {
        None
    }

    /// Return the matching [`PreverifiedInode`] when `file` is still a read-only regular file
    /// whose `(dev, ino, file_len, mtime, mtime_nsec, ctime, ctime_nsec)` matches previously
    /// recorded same-transaction verification evidence for `(id, offset, len)`.
    #[cfg(unix)]
    pub(crate) fn matches_immutable_file(
        &self,
        id: PayloadId,
        file: &File,
        offset: u64,
        len: u64,
    ) -> Option<PreverifiedInode> {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || (meta.mode() & 0o222) != 0 {
            return None;
        }
        let inode = (meta.dev(), meta.ino());
        let &(file_len, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec) =
            self.verified.get(&(id, inode, offset, len))?;
        if meta.len() != file_len
            || meta.mtime() != mtime_sec
            || meta.mtime_nsec() != mtime_nsec
            || meta.ctime() != ctime_sec
            || meta.ctime_nsec() != ctime_nsec
        {
            return None;
        }
        Some(PreverifiedInode {
            dev: inode.0,
            ino: inode.1,
            mtime_sec,
            mtime_nsec,
            ctime_sec,
            ctime_nsec,
        })
    }

    #[cfg(not(unix))]
    pub(crate) fn matches_immutable_file(
        &self,
        _id: PayloadId,
        _file: &File,
        _offset: u64,
        _len: u64,
    ) -> Option<PreverifiedInode> {
        None
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeploymentSummary {
    pub id: String,
    pub tensor_parallel: u32,
    /// Ready means this entry holds the deployment's located closure; catalog-only deployments
    /// are metadata that cannot be served from this entry.
    pub ready: bool,
    pub pages: Option<u64>,
    pub state_rows: Option<u64>,
    pub max_sequence_tokens: Option<u64>,
    pub prefill_chunk_size: Option<u64>,
}

/// Reclamation results for one `collect` pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Collected {
    pub staging: usize,
    pub objects: usize,
    pub legacy: usize,
    /// Empty model directories removed after their last entry disappeared.
    pub empty_models: usize,
    /// Unlocked staging trees holding a resumable Hugging Face transport cache.
    pub preserved_transport: usize,
}

/// One cache entry reported by [`Root::prune_versions`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PrunedVersion {
    pub model_key: String,
    pub version: String,
}

/// Results for one [`Root::prune_versions`] pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pruned {
    /// Superseded versions removed from the cache.
    pub removed: Vec<PrunedVersion>,
    /// Superseded versions kept because they are selected as a model's default.
    pub preserved_default: Vec<PrunedVersion>,
    /// Superseded versions kept because another process holds a lease on them.
    pub preserved_leased: Vec<PrunedVersion>,
    /// Versions kept because their names do not match the timestamped build scheme.
    pub preserved_unrecognized: Vec<PrunedVersion>,
}

impl Pruned {
    fn sort(&mut self) {
        self.removed.sort();
        self.preserved_default.sort();
        self.preserved_leased.sort();
        self.preserved_unrecognized.sort();
    }
}

/// Process-owned file lock; dropping it releases the lock immediately.
#[allow(dead_code)]
struct Lock(File);

#[cfg(unix)]
impl Drop for Lock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // A concurrent `fork()` can briefly inherit this open file description before `execve`
        // closes it via `O_CLOEXEC`. Unlock explicitly so releasing the guard frees the `flock`
        // immediately instead of keeping it held until the child reaches `execve`.
        let _ = unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

impl Lock {
    fn shared(path: impl AsRef<Path>) -> Result<Self> {
        let file = open_lock(path.as_ref())?;
        lock(&file, false, true).map_err(failure)?;
        Ok(Self(file))
    }

    fn exclusive(path: impl AsRef<Path>) -> Result<Self> {
        let file = open_lock(path.as_ref())?;
        lock(&file, true, true).map_err(failure)?;
        Ok(Self(file))
    }

    /// Convert this lock to shared on the same open file description.
    fn downgrade(self) -> Result<Self> {
        lock(&self.0, false, true).map_err(failure)?;
        // `LockFileEx` adds the shared lock beside the exclusive one instead of converting
        // it; the first unlock of a range holding both releases the exclusive lock.
        #[cfg(windows)]
        unlock(&self.0).map_err(failure)?;
        Ok(self)
    }


    fn try_shared(path: impl AsRef<Path>) -> Result<Option<Self>> {
        let file = open_lock(path.as_ref())?;
        match lock(&file, false, false) {
            Ok(()) => Ok(Some(Self(file))),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(failure(error)),
        }
    }

    fn try_exclusive(path: impl AsRef<Path>) -> Result<Option<Self>> {
        let file = open_lock(path.as_ref())?;
        match lock(&file, true, false) {
            Ok(()) => Ok(Some(Self(file))),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(failure(error)),
        }
    }
}

fn open_lock(path: &Path) -> Result<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(failure)?;
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(failure)
}

#[cfg(unix)]
fn lock(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let mut mode = if exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    if !blocking {
        mode |= libc::LOCK_NB;
    }
    if unsafe { libc::flock(file.as_raw_fd(), mode) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(windows)]
fn lock(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_LOCK_VIOLATION, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let handle = file.as_raw_handle() as HANDLE;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let mut flags = 0u32;
    if exclusive {
        flags |= LOCKFILE_EXCLUSIVE_LOCK;
    }
    if !blocking {
        flags |= LOCKFILE_FAIL_IMMEDIATELY;
    }
    if unsafe { LockFileEx(handle, flags, 0, u32::MAX, u32::MAX, &mut overlapped) } == 0 {
        let error = io::Error::last_os_error();
        // A conflicting holder refuses LOCKFILE_FAIL_IMMEDIATELY with ERROR_LOCK_VIOLATION;
        // report it as `WouldBlock`, as `flock` reports `LOCK_NB` conflicts.
        if !blocking && error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        return Err(error);
    }
    Ok(())
}

/// Release one lock that `lock` placed over the whole file.
#[cfg(windows)]
fn unlock(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    if unsafe { UnlockFileEx(file.as_raw_handle() as HANDLE, 0, u32::MAX, u32::MAX, &mut overlapped) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Stream a source into a staged file, returning its digest and length.
fn write_stream(path: &Path, mut source: impl Read) -> Result<(PayloadId, u64)> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(failure)?;
    let mut context = DigestContext::new(&SHA256);
    let mut buffer = vec![0; 1 << 20];
    let mut written = 0u64;
    loop {
        let count = match source.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(failure(error)),
        };
        context.update(&buffer[..count]);
        io::Write::write_all(&mut file, &buffer[..count]).map_err(failure)?;
        written += count as u64;
    }
    file.sync_all().map_err(failure)?;
    crate::os::release_page_cache(&file);
    drop(file);
    if written == 0 {
        let _ = fs::remove_file(path);
        return Err("empty payload".into());
    }
    Ok((PayloadId::from_digest(context.finish()), written))
}

/// Validate a cache hit against the caller's declared identity and length.
///
/// Hashing reports verification bytes as it reads, so a large cached payload is
/// visible while it is being checked rather than only after it completes.
fn validate_hit(
    object: &PayloadObject,
    declared: PayloadId,
    length: u64,
    progress: Option<&progress::AcquisitionProgress>,
) -> Result<()> {
    if object.length() != length {
        return Err(format!(
            "object {declared} holds {} bytes, expected {length}",
            object.length()
        )
        .into());
    }
    verify_slice(object.slice(), declared, progress)
}

/// Hash a complete file and compare it with a declared container identity.
fn verify_file(path: &Path, declared: PayloadId) -> Result<()> {
    if hash_file(path, true)? != declared {
        return Err(format!("container {declared} does not match its stored bytes").into());
    }
    Ok(())
}

/// Hash the installed payload bytes and compare them with their identity.
fn verify_slice(
    slice: &Slice,
    declared: PayloadId,
    progress: Option<&progress::AcquisitionProgress>,
) -> Result<()> {
    let mut context = DigestContext::new(&SHA256);
    let mut buffer = vec![0; 1 << 20];
    let mut offset = 0u64;
    while offset < slice.len() {
        let count = (slice.len() - offset).min(buffer.len() as u64) as usize;
        slice.read_at(offset, &mut buffer[..count])?;
        context.update(&buffer[..count]);
        if let Some(progress) = progress {
            progress.record_verification_bytes(count as u64);
        }
        offset += count as u64;
    }
    if PayloadId::from_digest(context.finish()) != declared {
        return Err(format!("installed object {declared} does not match its payload bytes").into());
    }
    Ok(())
}

fn hard_link_file(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(test)]
    {
        if let Some(result) = HARDLINK_HOOK.with(|slot| {
            slot.borrow().as_ref().map(|hook| hook(src, dst))
        }) {
            return result;
        }
    }
    fs::hard_link(src, dst)
}

#[cfg(test)]
fn with_hardlink_hook<T>(
    hook: impl Fn(&Path, &Path) -> io::Result<()> + 'static,
    f: impl FnOnce() -> T,
) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            HARDLINK_HOOK.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }
    HARDLINK_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(hook));
    });
    let _reset = Reset;
    f()
}

fn warn_keeping_staged(reason: &str, relative: &str) {
    eprintln!("warning: {reason}; keeping verified staged copy for {relative}");
}

fn warn_skipping_prestage(reason: &str, relative: &str) {
    eprintln!("warning: {reason}; fetching clean copy for {relative}");
}

fn open_regular_nofollow(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    options.open(path)
}

fn is_symlink_loop(error: &io::Error) -> bool {
    #[cfg(unix)]
    if error.raw_os_error() == Some(libc::ELOOP) {
        return true;
    }
    let _ = error;
    false
}

/// True when `error` indicates the filesystem refused hardlink creation (cross-device, unsupported
/// filesystem, link-count limit, or permission denial on a link-incapable mount).
fn is_hardlink_refusal(error: &io::Error) -> bool {
    if matches!(
        error.kind(),
        io::ErrorKind::CrossesDevices
            | io::ErrorKind::Unsupported
            | io::ErrorKind::PermissionDenied
            | io::ErrorKind::TooManyLinks
    ) {
        return true;
    }
    #[cfg(unix)]
    if let Some(code) = error.raw_os_error() {
        return matches!(
            code,
            libc::EXDEV | libc::EPERM | libc::EACCES | libc::EMLINK | libc::EOPNOTSUPP | libc::ENOSYS
        );
    }
    false
}

/// Validate that `container` uses the exact canonical single-payload companion wrapper layout
/// (`PAYLOAD_FORMAT`, single `[COMPANION_TENSOR]`, canonical prefix offset, exact file length).
fn canonical_companion_slice(container: &Container) -> Result<(Slice, u64)> {
    if container.format() != PAYLOAD_FORMAT {
        return Err("companion container does not use payload format".into());
    }
    let mut names = container.payload_names();
    if names.next() != Some(COMPANION_TENSOR) || names.next().is_some() {
        return Err("companion container must hold only the canonical payload tensor".into());
    }
    let slice = container.tensor(COMPANION_TENSOR)?;
    let length = slice.len();
    let prefix = companion_prefix(length)?;
    if slice.offset() != prefix.len() as u64 {
        return Err("companion payload offset is non-canonical".into());
    }
    let meta = slice.file().metadata().map_err(failure)?;
    let expected_total = (prefix.len() as u64)
        .checked_add(length)
        .ok_or("companion file length overflow")?;
    if meta.len() != expected_total {
        return Err(format!(
            "companion file length {} differs from canonical total {expected_total}",
            meta.len()
        )
        .into());
    }
    Ok((slice, length))
}

#[cfg(unix)]
type LinkedTempSnapshot = Option<(u64, u64, u64, u64, u64, i64, i64)>;
#[cfg(not(unix))]
type LinkedTempSnapshot = Option<()>;

fn verify_linked_temp(temp: &Path, declared: PayloadId, length: u64) -> Result<()> {
    verify_linked_temp_with_evidence(temp, declared, length).map(|_| ())
}

fn verify_linked_temp_with_evidence(
    temp: &Path,
    declared: PayloadId,
    length: u64,
) -> Result<LinkedTempSnapshot> {
    let container = Container::open(temp)?;
    let (temp_slice, temp_len) = canonical_companion_slice(&container)?;
    if temp_len != length {
        return Err(format!(
            "linked object {declared} holds {temp_len} bytes, expected {length}"
        )
        .into());
    }
    #[cfg(unix)]
    let pre = {
        use std::os::unix::fs::MetadataExt;
        temp_slice.file().metadata().ok().and_then(|meta| {
            (meta.is_file() && (meta.mode() & 0o222) == 0).then_some((
                meta.dev(),
                meta.ino(),
                meta.len(),
                meta.mtime(),
                meta.mtime_nsec(),
                meta.ctime(),
                meta.ctime_nsec(),
            ))
        })
    };
    let result = verify_slice(&temp_slice, declared, None);
    crate::os::release_page_cache_range(
        temp_slice.file(),
        temp_slice.offset(),
        temp_slice.len(),
    );
    result?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let snap = pre.and_then(|pre| {
            let post = temp_slice.file().metadata().ok()?;
            (post.is_file()
                && (post.mode() & 0o222) == 0
                && (
                    post.dev(),
                    post.ino(),
                    post.len(),
                    post.mtime(),
                    post.mtime_nsec(),
                    post.ctime(),
                    post.ctime_nsec(),
                ) == pre)
                .then_some((
                    post.dev(),
                    post.ino(),
                    temp_slice.offset(),
                    temp_slice.len(),
                    post.len(),
                    post.mtime(),
                    post.mtime_nsec(),
                ))
        });
        Ok(snap)
    }
    #[cfg(not(unix))]
    {
        Ok(None)
    }
}

/// Hash a supplied source and compare it with an installed object's identity.
fn verify_stream(declared: PayloadId, length: u64, mut source: impl Read) -> Result<()> {
    let mut context = DigestContext::new(&SHA256);
    let mut buffer = vec![0; 1 << 20];
    let mut read = 0u64;
    loop {
        let count = match source.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(failure(error)),
        };
        read += count as u64;
        if read > length {
            return Err(format!("supplied payload is longer than {length} bytes").into());
        }
        context.update(&buffer[..count]);
    }
    if read != length || PayloadId::from_digest(context.finish()) != declared {
        return Err(format!("supplied payload does not match object {declared}").into());
    }
    Ok(())
}

/// Hash one file by streaming it, optionally releasing its page cache afterward.
fn hash_file(path: &Path, release: bool) -> Result<PayloadId> {
    let mut file = File::open(path).map_err(failure)?;
    let mut context = DigestContext::new(&SHA256);
    let mut buffer = vec![0; 1 << 20];
    let read = loop {
        let count = match file.read(&mut buffer) {
            Ok(0) => break Ok(()),
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => break Err(failure(error)),
        };
        context.update(&buffer[..count]);
    };
    if release || read.is_err() {
        crate::os::release_page_cache(&file);
    }
    read?;
    Ok(PayloadId::from_digest(context.finish()))
}

fn validate_name(name: &str, what: &str) -> Result<()> {
    if name.is_empty() || name.len() > MAX_NAME {
        return Err(format!("{what} must be 1 to {MAX_NAME} bytes").into());
    }
    let invalid = name == "."
        || name == ".."
        || name.bytes().any(|byte| {
            !(byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'+'))
        });
    if invalid {
        return Err(format!("{what} {name:?} contains unsupported characters").into());
    }
    Ok(())
}

/// One legacy Hugging Face transport cache tree, identified by a top-level
/// repository folder with its own blob directory. Flare previously created these
/// directly in `--cache-dir` and under `staging/trees`; the shared transport root
/// has a `version` marker and no repository folders at its top level.
pub fn is_legacy_hub_transport(path: &Path) -> bool {
    let Ok(entries) = fs::read_dir(path) else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let repository = ["models--", "datasets--", "spaces--"]
            .iter()
            .any(|prefix| name.starts_with(prefix));
        if file_type.is_dir() && repository && entry.path().join("blobs").is_dir() {
            return true;
        }
    }
    false
}

fn read_dir(path: &Path) -> Result<Vec<PathBuf>> {
    let mut items = Vec::new();
    for entry in fs::read_dir(path).map_err(failure)? {
        items.push(entry.map_err(failure)?.path());
    }
    items.sort();
    Ok(items)
}

/// Return unique single-tensor `COMPANION_TENSOR` companion files referenced by `metadata` with
/// their raw `payload_id` byte slices. Repeated references remain eligible only when they declare
/// the same payload identity and tensor; conflicting references are excluded.
fn unique_staged_companions(metadata: &reader::Metadata) -> Vec<(&str, &[u8])> {
    let mut by_file: BTreeMap<&str, Option<(&[u8], &str)>> = BTreeMap::new();
    for location in &metadata.locations.locations {
        if location.file.is_empty() {
            continue;
        }
        let candidate = (location.payload_id.as_slice(), location.tensor.as_str());
        by_file
            .entry(location.file.as_str())
            .and_modify(|slot| {
                if *slot != Some(candidate) {
                    *slot = None;
                }
            })
            .or_insert(Some(candidate));
    }
    let mut out = Vec::new();
    for (relative, slot) in by_file {
        let Some((raw_id, tensor)) = slot else {
            continue;
        };
        if tensor != COMPANION_TENSOR {
            continue;
        }
        out.push((relative, raw_id));
    }
    out
}

fn staged_temp_path(staged_path: &Path, tag: &str) -> Result<PathBuf> {
    let parent = staged_path
        .parent()
        .ok_or_else(|| "staged companion has no parent directory".to_string())?;
    let file_name = staged_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "staged companion has invalid filename".to_string())?;
    let seq = TRANSACTION.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!(
        ".{file_name}.{tag}.{}.{:016x}.{seq}.tmp",
        std::process::id(),
        unique_nonce(seq),
    )))
}

/// Record the identity of every file in one tree for reachability checks.
fn collect_inodes(path: &Path, live: &mut HashSet<(u64, u64)>) -> Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error)
            if error.kind() == io::ErrorKind::NotFound
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with(METADATA_TEMP_PREFIX)) =>
        {
            return Ok(());
        }
        Err(error) => return Err(failure(error)),
    };
    if metadata.is_dir() {
        for item in read_dir(path)? {
            collect_inodes(&item, live)?;
        }
        return Ok(());
    }
    live.extend(inode(path));
    Ok(())
}

#[cfg(unix)]
fn inode(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path)
        .ok()
        .map(|metadata| (metadata.dev(), metadata.ino()))
}

/// Windows volume serial and file index identify one immutable object.
///
/// Reclamation refuses to guess: without an identity the sweep fails rather than
/// treating published objects as unreachable. Untested on Windows in this build.
#[cfg(windows)]
fn inode(path: &Path) -> Option<(u64, u64)> {
    super::container::file_identity(&File::open(path).ok()?)
}

/// Publication parent: an empty parent means the current directory.
fn parent_of(destination: &Path) -> &Path {
    destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Rename without ever replacing an existing destination.
#[cfg(target_os = "linux")]
pub(crate) fn rename_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let from = CString::new(from.as_os_str().as_bytes()).map_err(io::Error::other)?;
    let to = CString::new(to.as_os_str().as_bytes()).map_err(io::Error::other)?;
    let status = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            1u32, // RENAME_NOREPLACE
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn rename_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    if to.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "destination exists",
        ));
    }
    fs::rename(from, to)
}

/// Remove one link to a file that may already be sealed read-only.
#[cfg(not(windows))]
pub fn remove_file(path: &Path) -> io::Result<()> {
    fs::remove_file(path)
}

/// Remove one link to a file that may already be sealed read-only.
///
/// `DeleteFileW` refuses read-only files, and the attribute belongs to the file
/// rather than the link, so clearing it would also unseal every other hard link
/// to the same object. A POSIX-semantics disposition that ignores the attribute
/// removes only this link.
#[cfg(windows)]
pub fn remove_file(path: &Path) -> io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_DISPOSITION_FLAG_DELETE, FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE,
        FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO_EX,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        FileDispositionInfoEx, SetFileInformationByHandle,
    };
    if !fs::symlink_metadata(path)?.permissions().readonly() {
        match fs::remove_file(path) {
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {}
            result => return result,
        }
    }
    let file = OpenOptions::new()
        .access_mode(DELETE)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let disposition = FILE_DISPOSITION_INFO_EX {
        Flags: FILE_DISPOSITION_FLAG_DELETE
            | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS
            | FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE,
    };
    let set = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle().cast(),
            FileDispositionInfoEx,
            (&raw const disposition).cast(),
            std::mem::size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
        )
    };
    if set == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn remove_tree(path: &Path) -> Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(failure(error)),
    }
}

/// Recreate one entry tree: directories, hardlinked files, explicit copies off-device.
fn export_tree(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination).map_err(failure)?;
    for item in read_dir(source)? {
        let name = item
            .file_name()
            .ok_or_else(|| "cache entry contains an unnamed path".to_string())?
            .to_owned();
        let target = destination.join(&name);
        let kind = fs::symlink_metadata(&item).map_err(failure)?.file_type();
        if kind.is_symlink() {
            return Err(format!("cache entry contains a symlink: {}", item.display()).into());
        }
        if kind.is_dir() {
            export_tree(&item, &target)?;
        } else if kind.is_file() {
            match fs::hard_link(&item, &target) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::CrossesDevices => {
                    copy_file(&item, &target).map_err(failure)?;
                }
                Err(error) => return Err(failure(error)),
            }
        } else {
            return Err(format!("cache entry is not a regular file: {}", item.display()).into());
        }
    }
    Ok(())
}

fn copy_tree(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination).map_err(failure)?;
    for item in read_dir(source)? {
        let name = item
            .file_name()
            .ok_or_else(|| "cache entry contains an unnamed path".to_string())?
            .to_owned();
        let target = destination.join(name);
        let kind = fs::symlink_metadata(&item).map_err(failure)?.file_type();
        if kind.is_symlink() {
            return Err(format!("export tree contains a symlink: {}", item.display()).into());
        }
        if kind.is_dir() {
            copy_tree(&item, &target)?;
        } else if kind.is_file() {
            copy_file(&item, &target).map_err(failure)?;
        } else {
            return Err(format!("export tree is not a regular file: {}", item.display()).into());
        }
    }
    Ok(())
}

fn make_immutable(path: &Path) -> io::Result<()> {
    let mut permissions = fs::metadata(path)?.permissions();
    // A staging tree can hardlink a read-only payload owned by another user.
    // Linking and reading it do not grant permission to change its inode mode.
    if permissions.readonly() {
        return Ok(());
    }
    permissions.set_readonly(true);
    fs::set_permissions(path, permissions)
}

/// Copy one file to a new destination with the source's permissions, and flush the copy.
#[cfg(not(windows))]
pub(crate) fn copy_file(source: &Path, destination: &Path) -> io::Result<()> {
    fs::copy(source, destination)?;
    let output = File::open(destination)?;
    output.sync_all()?;
    crate::os::release_page_cache(&output);
    if let Ok(input) = File::open(source) {
        crate::os::release_page_cache(&input);
    }
    Ok(())
}

/// Copy one file to a new destination with the source's permissions, and flush the copy.
///
/// Windows cannot flush a read-only file, and `fs::copy` carries a sealed
/// source's read-only attribute, so the copy is written and flushed through a
/// writable handle before the source's permissions are applied.
#[cfg(windows)]
pub(crate) fn copy_file(source: &Path, destination: &Path) -> io::Result<()> {
    let mut input = File::open(source)?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    io::copy(&mut input, &mut output)?;
    output.sync_all()?;
    drop(output);
    fs::set_permissions(destination, input.metadata()?.permissions())
}

pub(crate) fn synchronize(directory: &Path) -> Result<()> {
    for item in read_dir(directory)? {
        let metadata = fs::symlink_metadata(&item).map_err(failure)?;
        let kind = metadata.file_type();
        if kind.is_symlink() {
            return Err(format!("staged entry contains a symlink: {}", item.display()).into());
        }
        if kind.is_dir() {
            synchronize(&item)?;
        } else if kind.is_file() {
            // Windows cannot flush a read-only file. Every file is flushed before it is
            // sealed: payloads by `stage_payload` and `write_stream`, copies by `copy_file`.
            #[cfg(windows)]
            if metadata.permissions().readonly() {
                continue;
            }
            super::container::sync_file(&item).map_err(failure)?;
        } else {
            return Err(format!("staged entry is not a regular file: {}", item.display()).into());
        }
    }
    syncdir(directory)
}

/// Make every regular file in a published entry read-only before publication.
fn seal(directory: &Path) -> Result<()> {
    for item in read_dir(directory)? {
        let metadata = fs::symlink_metadata(&item).map_err(failure)?;
        if metadata.is_dir() {
            seal(&item)?;
        } else if metadata.is_file() {
            make_immutable(&item).map_err(failure)?;
        } else {
            return Err(format!("staged entry is not a regular file: {}", item.display()).into());
        }
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn syncdir(path: &Path) -> Result<()> {
    File::open(path)
        .map_err(failure)?
        .sync_all()
        .map_err(failure)
}

#[cfg(not(unix))]
pub(crate) fn syncdir(path: &Path) -> Result<()> {
    let _ = path;
    Ok(())
}

fn is_fd_exhaustion(error: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(error.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

fn failure(error: io::Error) -> crate::Error {
    error.to_string().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::container::{normalized_payload_companion, path_conflicts};
    use std::sync::Barrier;
    use std::sync::mpsc;
    use std::time::Duration;

    struct Temporary(PathBuf);

    impl Temporary {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("helios-core-cache-{}", token()));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }

        fn root(&self) -> Root {
            Root::open(&self.0).unwrap()
        }
    }

    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn install(root: &Root, bytes: &[u8]) -> PayloadObject {
        root.insert_payload(PayloadId::of(bytes), bytes.len() as u64, bytes)
            .unwrap()
    }

    fn objects(root: &Root) -> usize {
        read_dir(&root.path().join("blobs"))
            .unwrap()
            .into_iter()
            .filter(|path| path.is_file())
            .count()
    }

    fn staged(root: &Root) -> usize {
        ["staging/incoming", "staging/wrapped"]
            .into_iter()
            .map(|directory| read_dir(&root.path().join(directory)).unwrap().len())
            .sum()
    }

    #[cfg(unix)]
    fn inode_of(path: &Path) -> u64 {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).unwrap().ino()
    }

    #[test]
    fn installed_payloads_are_content_addressed_and_idempotent() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"layer zero weights".repeat(9);
        let first = install(&root, &bytes);
        assert_eq!(first.length(), bytes.len() as u64);
        assert_eq!(first.slice().len(), bytes.len() as u64);
        let second = install(&root, &bytes);
        assert_eq!(first.path(), second.path());
        assert_eq!(objects(&root), 1);
        assert!(root.payload(PayloadId::of(&bytes)).unwrap().is_some());
        assert!(root.payload(PayloadId::of(b"absent")).unwrap().is_none());
    }

    #[test]
    fn cache_hit_verifies_without_staging_writes() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"unchanged layer bytes".repeat(16);
        let first = install(&root, &bytes);
        let first_path = first.path().to_path_buf();
        #[cfg(unix)]
        let inode = inode_of(first.path());
        let length = fs::metadata(first.path()).unwrap().len();
        drop(first);

        let hit = install(&root, &bytes);
        assert_eq!(hit.path(), first_path);
        #[cfg(unix)]
        assert_eq!(inode_of(hit.path()), inode);
        assert_eq!(fs::metadata(hit.path()).unwrap().len(), length);
        assert_eq!(objects(&root), 1);
        assert_eq!(staged(&root), 0);

        // A hit still rejects a source that disagrees with the installed bytes.
        assert!(
            root.insert_payload(
                PayloadId::of(&bytes),
                bytes.len() as u64,
                b"wrong bytes".as_slice()
            )
            .is_err()
        );
        assert_eq!(staged(&root), 0);
    }

    #[test]
    fn unknown_model_has_no_versions() {
        let temporary = Temporary::new();
        let root = temporary.root();
        assert!(root.versions("missing").unwrap().is_empty());
        assert!(root.versions("../invalid").is_err());
        fs::write(root.path().join("models").join("broken"), b"not a directory").unwrap();
        assert!(root.versions("broken").is_err());
    }

    #[test]
    fn models_ignores_empty_and_non_directory_entries() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let models = root.path().join("models");
        fs::create_dir(models.join("empty")).unwrap();
        fs::write(models.join("file"), b"not a directory").unwrap();
        assert!(root.model_directory_entries(&models.join("missing")).unwrap().is_none());
        root.evict("file", "v1").unwrap();
        assert!(root.models().unwrap().is_empty());
        assert!(models.join("file").is_file());
    }

    #[test]
    fn collect_skips_non_directory_entries_under_models() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let entry = root.stage("kept", "version").unwrap().commit().unwrap();
        drop(entry);
        let models = root.path().join("models");
        fs::create_dir(models.join("ghost")).unwrap();
        fs::write(models.join("file"), b"not a directory").unwrap();
        let collected = root.collect().unwrap();
        assert_eq!(collected.empty_models, 1);
        assert!(!models.join("ghost").exists());
        assert!(models.join("file").is_file());
        assert_eq!(root.models().unwrap(), vec!["kept".to_string()]);
    }

    #[test]
    fn removing_last_entry_removes_empty_model_directory() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let first = root.stage("model", "first").unwrap().commit().unwrap();
        let second = root.stage("model", "second").unwrap().commit().unwrap();
        drop(first);
        drop(second);
        root.remove("model", "first", false).unwrap();
        assert_eq!(root.models().unwrap(), vec!["model".to_string()]);
        root.remove("model", "second", false).unwrap();
        assert!(root.models().unwrap().is_empty());
        assert!(!root.path().join("models").join("model").exists());
    }

    #[test]
    fn evicting_last_entry_removes_empty_model_directory() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let entry = root.stage("model", "only").unwrap().commit().unwrap();
        drop(entry);
        root.evict("model", "only").unwrap();
        assert!(root.models().unwrap().is_empty());
        assert!(!root.path().join("models").join("model").exists());
    }

    #[test]
    fn collect_removes_empty_model_directories() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let entry = root.stage("kept", "version").unwrap().commit().unwrap();
        drop(entry);
        let ghost = root.path().join("models").join("ghost");
        fs::create_dir_all(&ghost).unwrap();
        assert_eq!(root.models().unwrap(), vec!["kept".to_string()]);
        let collected = root.collect().unwrap();
        assert_eq!(collected.empty_models, 1);
        assert!(!ghost.exists());
        assert!(root.path().join("models").join("kept").join("version").is_dir());
    }

    #[test]
    fn legacy_summary_reports_the_model_index_version() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for (name, version) in [("legacy-custom", 4), ("legacy-cluster-custom", 5)] {
            let primary = fixtures.join(name).join("model.safetensors");
            let entry = root.import_legacy(&primary, name, "entry").unwrap();
            let summary = root.summarize_entry(&entry).unwrap();
            assert_eq!(summary.format_version, version, "{name}");
        }
    }

    #[test]
    fn entry_origins_survive_selector_updates_and_are_removed_with_versions() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let first = root.stage("model", "first").unwrap().commit().unwrap();
        let second = root.stage("model", "second").unwrap().commit().unwrap();
        for (entry, revision, digest) in [
            (&first, "commit-1", [1; 32]),
            (&second, "commit-2", [2; 32]),
        ] {
            root.publish_source_ref("repository/branch", revision, entry, digest)
                .unwrap();
            root.publish_entry_source("repository/branch", revision, entry, digest)
                .unwrap();
        }
        assert_eq!(
            root.read_source_ref("repository/branch")
                .unwrap()
                .unwrap()
                .entry(),
            "second"
        );
        let origin = root.entry_source(&first).unwrap().unwrap();
        assert_eq!(origin.revision(), "commit-1");
        assert_eq!(origin.expected_envelope(), Some([1; 32]));
        assert!(root.entry_source_refs(&first).unwrap().is_empty());
        assert_eq!(root.entry_source_refs(&second).unwrap().len(), 1);
        fs::copy(
            root.origin_path("model", "first"),
            root.origin_path("model", "second"),
        )
        .unwrap();
        assert!(root.entry_source(&second).is_err());
        drop(first);
        root.evict("model", "first").unwrap();
        assert!(!root.origin_path("model", "first").exists());
    }

    #[test]
    fn source_refs_lease_entries_and_reject_invalid_targets() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let entry = root.stage("model", "entry").unwrap().commit().unwrap();
        let selector = "repository/revision/filename";
        root.publish_source_ref(selector, "commit", &entry, [7; 32]).unwrap();
        drop(entry);
        let (revision, leased) = root.resolve_source_ref(selector).unwrap().unwrap();
        assert_eq!(revision, "commit");
        assert_eq!(
            root.read_source_ref(selector)
                .unwrap()
                .unwrap()
                .expected_envelope(),
            Some([7; 32])
        );
        assert!(root.evict("model", "entry").is_err());
        drop(leased);
        root.evict("model", "entry").unwrap();
        assert!(root.resolve_source_ref(selector).unwrap().is_none());
        let path = root
            .path()
            .join("sources")
            .join(PayloadId::of(selector.as_bytes()).to_string());
        fs::write(
            &path,
            serde_json::to_vec(&(selector, "commit", "../escape", "entry")).unwrap(),
        )
        .unwrap();
        assert!(root.resolve_source_ref(selector).is_err());
        fs::write(
            &path,
            serde_json::to_vec(&("different", "commit", "model", "entry")).unwrap(),
        )
        .unwrap();
        assert!(root.resolve_source_ref(selector).is_err());
    }

    #[test]
    fn same_length_corrupt_object_is_rejected() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"payload that will be corrupted".to_vec();
        let object = install(&root, &bytes);
        let path = object.path().to_owned();
        drop(object);

        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&path, permissions).unwrap();
        let mut wrapper = fs::read(&path).unwrap();
        let last = wrapper.len() - 1;
        wrapper[last] ^= 0xff;
        fs::write(&path, &wrapper).unwrap();

        assert!(root.payload(PayloadId::of(&bytes)).unwrap().is_some());
        assert!(
            verify_slice(
                &root
                    .payload(PayloadId::of(&bytes))
                    .unwrap()
                    .unwrap()
                    .slice(),
                PayloadId::of(&bytes),
                None,
            )
            .is_err()
        );
        assert!(
            root.insert_payload(PayloadId::of(&bytes), bytes.len() as u64, bytes.as_slice())
                .is_err()
        );
    }

    #[test]
    fn insert_rejects_missing_or_mismatched_bytes() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"declared payload";
        assert!(
            root.insert_payload(PayloadId::of(bytes), bytes.len() as u64 + 1, &bytes[..])
                .is_err()
        );
        assert!(
            root.insert_payload(PayloadId::of(b"other"), bytes.len() as u64, &bytes[..])
                .is_err()
        );
        assert!(
            root.capture_payload(bytes.len() as u64 + 2, &bytes[..])
                .is_err()
        );
        assert_eq!(objects(&root), 0);
        assert_eq!(staged(&root), 0);
        assert_eq!(root.collect().unwrap(), Collected::default());
    }

    #[test]
    fn concurrent_installs_converge_on_one_object() {
        let temporary = Temporary::new();
        let root = Arc::new(temporary.root());
        let bytes = b"shared expert weights".repeat(64);
        let barrier = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let root = Arc::clone(&root);
                let barrier = Arc::clone(&barrier);
                let bytes = bytes.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    install(&root, &bytes).id()
                })
            })
            .collect();
        let ids: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert!(ids.iter().all(|id| *id == ids[0]));
        assert_eq!(objects(&root), 1);
        assert_eq!(staged(&root), 0);
    }

    #[test]
    fn object_handles_block_collection_with_barriers() {
        let temporary = Temporary::new();
        let root = Arc::new(temporary.root());
        let bytes = b"object held across collection".repeat(8);
        let object = install(&root, &bytes);
        assert_eq!(root.collect().unwrap().objects, 0);

        let (send, receive) = mpsc::channel();
        let collector = {
            let root = Arc::clone(&root);
            std::thread::spawn(move || {
                send.send(root.collect().unwrap()).unwrap();
            })
        };
        // The held object guard excludes the sweep for this object.
        let _ = receive.recv_timeout(Duration::from_millis(200));
        drop(object);
        collector.join().unwrap();
        assert!(!root.payload(PayloadId::of(&bytes)).unwrap().is_none());
        assert_eq!(root.collect().unwrap().objects, 1);
    }

    #[test]
    fn publication_coordination_excludes_collection() {
        let temporary = Temporary::new();
        let root = Arc::new(temporary.root());
        let bytes = b"publication coordination".repeat(4);
        let object = install(&root, &bytes);
        drop(object);

        let held = Lock::shared(root.publication_lock()).unwrap();
        let (send, receive) = mpsc::channel();
        let collector = {
            let root = Arc::clone(&root);
            std::thread::spawn(move || {
                send.send(root.collect().unwrap()).unwrap();
            })
        };
        assert!(receive.recv_timeout(Duration::from_millis(200)).is_err());
        drop(held);
        assert_eq!(
            receive
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .objects,
            1
        );
        collector.join().unwrap();
    }

    #[test]
    fn entry_lease_is_held_before_existence_check() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"entry race payload");
        let mut staging = root.stage("model-h", "only").unwrap();
        staging.link(&object, "weights/layer.safetensors").unwrap();
        staging.commit().unwrap();

        let entry = root.entry("model-h", "only").unwrap();
        // A leased entry cannot be evicted, so the checked directory cannot vanish.
        assert!(root.evict("model-h", "only").is_err());
        assert!(entry.payload("weights/layer.safetensors").is_ok());
        drop(entry);
        root.evict("model-h", "only").unwrap();
        assert!(root.entry("model-h", "only").is_err());
    }

    #[test]
    fn eviction_waits_for_collection_coordination() {
        let temporary = Temporary::new();
        let root = Arc::new(temporary.root());
        let object = install(&root, b"eviction coordination");
        drop(object);
        let mut staging = root.stage("model-i", "kept").unwrap();
        staging.write("model.safetensors", b"primary").unwrap();
        staging.commit().unwrap();
        root.publish("model-i", "kept").unwrap();
        drop(root.resolve("model-i").unwrap());
        let expected = PayloadId::of(b"eviction coordination");

        let held = Lock::exclusive(root.publication_lock()).unwrap();
        let (send, receive) = mpsc::channel();
        let evictor = {
            let root = Arc::clone(&root);
            std::thread::spawn(move || {
                send.send(root.evict("model-i", "kept").is_ok()).unwrap();
            })
        };
        assert!(receive.recv_timeout(Duration::from_millis(200)).is_err());
        drop(held);
        assert!(receive.recv_timeout(Duration::from_secs(5)).unwrap());
        evictor.join().unwrap();
        assert_eq!(root.collect().unwrap().objects, 1);
        assert!(root.payload(expected).unwrap().is_none());
    }

    #[test]
    fn standalone_export_preserves_existing_output_and_leaves_nothing_partial() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"standalone export payload");
        let occupied = temporary.0.join("occupied");
        fs::create_dir_all(&occupied).unwrap();
        fs::write(occupied.join("keep"), b"keep").unwrap();

        let mut staging = root.stage("model-j", "export").unwrap();
        staging.copy(&object, "weights/layer.safetensors").unwrap();
        assert!(staging.commit_standalone(&occupied).is_err());
        assert_eq!(fs::read(occupied.join("keep")).unwrap(), b"keep");

        let mut staging = root.stage("model-j", "export").unwrap();
        staging.copy(&object, "weights/layer.safetensors").unwrap();
        let destination = temporary.0.join("fresh");
        staging.commit_standalone(&destination).unwrap();
        assert!(destination.join("weights/layer.safetensors").is_file());
        let leftovers: Vec<_> = read_dir(&temporary.0)
            .unwrap()
            .into_iter()
            .filter(|path| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(".fresh"))
            })
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn aborted_staging_is_collectable_and_live_staging_is_not() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let mut aborting = root.stage("model-k", "aborted").unwrap();
        aborting.write("model.safetensors", b"primary").unwrap();
        let aborted = aborting.directory().to_owned();
        aborting.abort();
        assert!(!aborted.exists());

        let mut live = root.stage("model-k", "live").unwrap();
        live.write("model.safetensors", b"primary").unwrap();
        let live_directory = live.directory().to_owned();
        let collected = root.collect().unwrap();
        assert_eq!(collected.staging, 0);
        assert!(live_directory.is_dir());
        live.abort();
        assert!(!live_directory.exists());
    }

    #[test]
    #[cfg(unix)]
    fn commit_seals_every_regular_file_including_the_primary() {
        use std::os::unix::fs::MetadataExt;

        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"sealed payload");
        let mut staging = root.stage("model-l", "sealed").unwrap();
        staging.write("model.safetensors", b"primary").unwrap();
        staging.link(&object, "weights/layer.safetensors").unwrap();
        let before = fs::metadata(object.path()).unwrap();
        let entry = staging.commit().unwrap();
        let after = fs::metadata(object.path()).unwrap();
        assert_eq!((before.ctime(), before.ctime_nsec()), (after.ctime(), after.ctime_nsec()));
        for relative in ["model.safetensors", "weights/layer.safetensors"] {
            let metadata = fs::metadata(entry.directory().join(relative)).unwrap();
            assert!(metadata.permissions().readonly(), "{relative} is writable");
        }
    }

    #[test]
    #[cfg(unix)]
    fn commit_rejects_symlinked_staging_entries() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let mut staging = root.stage("model-m", "linked").unwrap();
        staging.write("model.safetensors", b"primary").unwrap();
        std::os::unix::fs::symlink(
            "model.safetensors",
            staging.directory().join("weights.safetensors"),
        )
        .unwrap();
        assert!(staging.commit().is_err());
        assert!(read_dir(&root.path().join("models")).unwrap().is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn published_entries_hardlink_one_object() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"embedding table".repeat(5);
        let object = install(&root, &bytes);
        for entry in ["tp1", "tp2"] {
            let mut staging = root.stage("model-a", entry).unwrap();
            staging.write("model.safetensors", b"primary").unwrap();
            staging
                .link(&object, "weights/embedding.safetensors")
                .unwrap();
            let published = staging.commit().unwrap();
            assert_eq!(published.id(), entry);
            assert_eq!(
                published
                    .payload("weights/embedding.safetensors")
                    .unwrap()
                    .len(),
                bytes.len() as u64
            );
        }
        let first = root.entry("model-a", "tp1").unwrap();
        let second = root.entry("model-a", "tp2").unwrap();
        let first_path = first.directory().join("weights/embedding.safetensors");
        let second_path = second.directory().join("weights/embedding.safetensors");
        assert_eq!(inode_of(&first_path), inode_of(&second_path));
        assert_eq!(inode_of(&first_path), inode_of(object.path()));
    }

    #[test]
    fn publication_refuses_copied_trees_but_supports_standalone_export() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"copied payload");

        let mut staging = root.stage("model-b", "copied").unwrap();
        staging.copy(&object, "weights/copied.safetensors").unwrap();
        assert!(staging.commit().is_err());
        assert!(read_dir(&root.path().join("models")).unwrap().is_empty());

        let standalone = temporary.0.join("export");
        let mut staging = root.stage("model-b", "export").unwrap();
        staging.copy(&object, "weights/copied.safetensors").unwrap();
        staging.commit_standalone(&standalone).unwrap();
        let copied = standalone.join("weights/copied.safetensors");
        assert_eq!(
            Container::open(&copied)
                .unwrap()
                .tensor(COMPANION_TENSOR)
                .unwrap()
                .len(),
            object.length()
        );
        assert!(read_dir(&root.path().join("models")).unwrap().is_empty());

        {
            let mut staging = root.stage("model-b", "abandoned").unwrap();
            staging.write("model.safetensors", b"primary").unwrap();
        }
        assert!(
            read_dir(&root.path().join("staging/trees"))
                .unwrap()
                .is_empty()
        );
        assert!(read_dir(&root.path().join("models")).unwrap().is_empty());
    }

    #[test]
    fn leases_block_eviction_and_protect_objects() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"leased weights");
        for entry in ["kept", "other"] {
            let mut staging = root.stage("model-c", entry).unwrap();
            staging.link(&object, "weights/layer.safetensors").unwrap();
            staging.commit().unwrap();
        }
        root.publish("model-c", "kept").unwrap();
        let leased = root.resolve("model-c").unwrap().unwrap();
        assert_eq!(leased.id(), "kept");
        assert!(root.evict("model-c", "kept").is_err());
        assert_eq!(root.collect().unwrap().objects, 0);
        assert!(object.path().exists());

        drop(leased);
        root.evict("model-c", "kept").unwrap();
        root.evict("model-c", "other").unwrap();
        // The object handle itself keeps the blob reachable until it is dropped.
        assert_eq!(root.collect().unwrap().objects, 0);
        let path = object.path().to_owned();
        drop(object);
        assert_eq!(root.collect().unwrap().objects, 1);
        assert!(!path.exists());
        assert!(root.resolve("model-c").unwrap().is_none());
    }

    #[test]
    fn ref_switch_keeps_old_entry_loadable() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let first = install(&root, b"first selection");
        let second = install(&root, b"second selection");

        let mut staging = root.stage("model-d", "one").unwrap();
        staging.link(&first, "weights/layer.safetensors").unwrap();
        staging.commit().unwrap();
        root.publish("model-d", "one").unwrap();
        let held = root.resolve("model-d").unwrap().unwrap();

        let mut staging = root.stage("model-d", "two").unwrap();
        staging.link(&second, "weights/layer.safetensors").unwrap();
        staging.commit().unwrap();
        root.publish("model-d", "two").unwrap();

        assert_eq!(root.resolve("model-d").unwrap().unwrap().id(), "two");
        assert_eq!(
            held.payload("weights/layer.safetensors").unwrap().len(),
            b"first selection".len() as u64
        );
        assert!(root.evict("model-d", "one").is_err());
        drop(held);
        root.evict("model-d", "one").unwrap();
        assert_eq!(root.ref_entry("model-d").unwrap().as_deref(), Some("two"));
        assert!(first.path().exists());
    }

    #[test]
    fn corrupt_or_missing_objects_fail_resolution() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"payload to damage");
        let mut staging = root.stage("model-e", "only").unwrap();
        staging.link(&object, "weights/layer.safetensors").unwrap();
        let entry = staging.commit().unwrap();
        assert!(entry.payload("weights/layer.safetensors").is_ok());

        let path = entry.directory().join("weights/layer.safetensors");
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&path, permissions).unwrap();
        let length = fs::metadata(&path).unwrap().len();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(length - 1)
            .unwrap();
        assert!(entry.payload("weights/layer.safetensors").is_err());

        fs::remove_file(&path).unwrap();
        assert!(entry.payload("weights/layer.safetensors").is_err());
        assert!(entry.open("weights/missing.safetensors").is_err());
        assert!(entry.open("../escape").is_err());
        assert!(entry.open("/absolute").is_err());
    }

    #[test]
    #[cfg(unix)]
    fn symlinked_companions_are_rejected() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"symlink target");
        let mut staging = root.stage("model-f", "links").unwrap();
        staging.link(&object, "weights/real.safetensors").unwrap();
        let entry = staging.commit().unwrap();

        // Immutable entries resolve only real files: every symlink component,
        // internal or escaping, is rejected rather than followed.
        let alias = entry.directory().join("weights/alias.safetensors");
        std::os::unix::fs::symlink("real.safetensors", &alias).unwrap();
        assert!(entry.payload("weights/alias.safetensors").is_err());
        assert!(entry.open("weights/alias.safetensors").is_err());

        let escape = entry.directory().join("weights/escape.safetensors");
        std::os::unix::fs::symlink("/etc/hostname", &escape).unwrap();
        assert!(entry.payload("weights/escape.safetensors").is_err());

        let linked = entry.directory().join("weights/linked.safetensors");
        fs::hard_link(entry.directory().join("weights/real.safetensors"), &linked).unwrap();
        assert_eq!(
            entry.payload("weights/linked.safetensors").unwrap().len(),
            object.length()
        );
    }

    #[test]
    fn collect_reclaims_abandoned_staging_and_unreferenced_objects() {
        let temporary = Temporary::new();
        let root = temporary.root();

        let mut live = root.stage("model-g", "live").unwrap();
        live.write("model.safetensors", b"primary").unwrap();
        let live_directory = live.directory().to_owned();
        let staged_object = install(&root, b"linked into live staging");
        live.link(&staged_object, "weights/staged.safetensors")
            .unwrap();

        let abandoned = root.path().join("staging/trees/abandoned-writer");
        fs::create_dir_all(&abandoned).unwrap();
        fs::write(abandoned.join("model.safetensors"), b"partial").unwrap();
        let orphan = install(&root, b"never referenced");
        let retained = install(&root, b"referenced payload");
        let mut staging = root.stage("model-g", "kept").unwrap();
        staging
            .link(&retained, "weights/layer.safetensors")
            .unwrap();
        staging.commit().unwrap();

        // Reachability comes from published entries and the live staging tree.
        drop((staged_object, retained, orphan));
        let collected = root.collect().unwrap();
        assert_eq!(collected.staging, 1);
        assert!(live_directory.is_dir());
        assert!(!abandoned.exists());
        assert_eq!(collected.objects, 1);
        assert!(
            root.payload(PayloadId::of(b"linked into live staging"))
                .unwrap()
                .is_some()
        );
        assert!(
            root.payload(PayloadId::of(b"referenced payload"))
                .unwrap()
                .is_some()
        );
        assert!(
            root.payload(PayloadId::of(b"never referenced"))
                .unwrap()
                .is_none()
        );

        live.abort();
        assert!(!live_directory.exists());
        assert_eq!(root.collect().unwrap().objects, 1);
        assert!(
            root.payload(PayloadId::of(b"linked into live staging"))
                .unwrap()
                .is_none()
        );
        assert!(
            root.payload(PayloadId::of(b"referenced payload"))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn collect_preserves_legacy_hub_transport_staging() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let transport = root.path().join("staging/trees/transfer-writer");
        let blobs = transport.join("models--org--name/blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join("sha256_3Aabc"), b"complete").unwrap();
        fs::write(blobs.join("sha256_3Aabc.part"), b"partial").unwrap();
        let export = root.path().join("staging/trees/export-writer");
        fs::create_dir_all(&export).unwrap();
        fs::write(export.join("model.safetensors"), b"partial").unwrap();

        let collected = root.collect().unwrap();
        assert_eq!(collected.preserved_transport, 1);
        assert_eq!(collected.staging, 1);
        assert!(transport.is_dir());
        assert!(!export.exists());
    }

    #[test]
    fn collect_keeps_objects_linked_from_preserved_transport() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"linked from preserved transport");
        let tree = root.path().join("staging/trees/transfer-writer");
        let blobs = tree.join("models--org--name/blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::hard_link(
            object.path(),
            blobs.join("sha256_3A0123456789abcdef"),
        )
        .unwrap();
        drop(object);

        let collected = root.collect().unwrap();
        assert_eq!(collected.preserved_transport, 1);
        assert_eq!(collected.objects, 0);
        assert!(tree.is_dir());
        assert!(
            root.payload(PayloadId::of(b"linked from preserved transport"))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn capture_hit_rejects_corruption_and_length_changes() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"captured payload".repeat(8);
        let object = root
            .capture_payload(bytes.len() as u64, bytes.as_slice())
            .unwrap();
        assert_eq!(object.id(), PayloadId::of(&bytes));
        let path = object.path().to_owned();
        drop(object);

        // A repeated capture returns the verified object.
        let again = root
            .capture_payload(bytes.len() as u64, bytes.as_slice())
            .unwrap();
        assert_eq!(again.id(), PayloadId::of(&bytes));
        drop(again);

        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&path, permissions).unwrap();
        let mut wrapper = fs::read(&path).unwrap();
        let last = wrapper.len() - 1;
        wrapper[last] ^= 0xff;
        fs::write(&path, &wrapper).unwrap();
        assert!(
            root.capture_payload(bytes.len() as u64, bytes.as_slice())
                .is_err()
        );
        assert!(
            root.insert_payload(PayloadId::of(&bytes), bytes.len() as u64, bytes.as_slice())
                .is_err()
        );
    }

    #[test]
    fn repeated_legacy_insertion_detects_corruption() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let container = b"legacy container bytes".repeat(4);
        let digest = PayloadId::of(&container);
        let first = root
            .insert_legacy_container(digest, container.as_slice())
            .unwrap();
        let path = first.path().to_owned();
        drop(first);
        root.insert_legacy_container(digest, container.as_slice())
            .unwrap();

        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&path, permissions).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] ^= 0xff;
        fs::write(&path, &bytes).unwrap();

        assert!(
            root.insert_legacy_container(digest, container.as_slice())
                .is_err()
        );
        assert!(root.legacy_container(digest).unwrap().is_some());
    }

    #[test]
    fn concurrent_inserts_return_while_first_handle_is_retained() {
        let temporary = Temporary::new();
        let root = Arc::new(temporary.root());
        let bytes = b"retained handle payload".repeat(16);
        let barrier = Arc::new(Barrier::new(2));
        let first = {
            let root = Arc::clone(&root);
            let barrier = Arc::clone(&barrier);
            let bytes = bytes.clone();
            std::thread::spawn(move || {
                barrier.wait();
                install(&root, &bytes)
            })
        };
        let second = std::thread::spawn({
            let root = Arc::clone(&root);
            let barrier = Arc::clone(&barrier);
            let bytes = bytes.clone();
            move || {
                barrier.wait();
                install(&root, &bytes)
            }
        });
        let first = first.join().unwrap();
        let second = second.join().unwrap();
        assert_eq!(first.id(), second.id());
        assert_eq!(first.path(), second.path());
        assert_eq!(objects(&root), 1);
        assert_eq!(staged(&root), 0);
        // Both handles stay live and both still read their payload.
        assert_eq!(first.length(), bytes.len() as u64);
        assert_eq!(second.length(), bytes.len() as u64);
    }

    #[test]
    fn source_longer_than_declared_length_is_rejected() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes = b"exact payload";
        assert!(
            root.insert_payload(PayloadId::of(bytes), bytes.len() as u64 - 1, &bytes[..])
                .is_err()
        );
        assert!(
            root.capture_payload(bytes.len() as u64 - 1, &bytes[..])
                .is_err()
        );
        assert_eq!(objects(&root), 0);
        assert_eq!(staged(&root), 0);
    }

    #[test]
    fn exported_entries_never_replace_existing_output() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"exported payload");
        let mut staging = root.stage("model-n", "only").unwrap();
        staging.link(&object, "weights/layer.safetensors").unwrap();
        let entry = staging.commit().unwrap();

        let existing = temporary.0.join("existing");
        fs::create_dir_all(&existing).unwrap();
        fs::write(existing.join("keep"), b"keep").unwrap();
        assert!(root.export_entry(&entry, &existing).is_err());
        assert_eq!(fs::read(existing.join("keep")).unwrap(), b"keep");

        // An empty directory created concurrently is not replaced either.
        let empty = temporary.0.join("empty");
        fs::create_dir_all(&empty).unwrap();
        assert!(root.export_entry(&entry, &empty).is_err());
        assert!(empty.is_dir());

        // A single-component relative destination with an empty parent works.
        let previous = std::env::current_dir().unwrap();
        std::env::set_current_dir(&temporary.0).unwrap();
        let result = root.export_entry(&entry, Path::new("standalone"));
        std::env::set_current_dir(&previous).unwrap();
        result.unwrap();
        assert!(
            temporary
                .0
                .join("standalone/weights/layer.safetensors")
                .is_file()
        );
    }

    #[test]
    fn model_keys_are_lossless_and_publishable_through_the_store() {
        assert_eq!(model_key("org/model").unwrap(), "org_2Fmodel");
        assert_eq!(model_key("org_2Fmodel").unwrap(), "org_5F2Fmodel");
        assert_eq!(model_key("org%2Fmodel").unwrap(), "org_252Fmodel");
        assert_eq!(model_key("qwen3.8-flash").unwrap(), "qwen3.8-flash");
        assert_ne!(model_key("a/b").unwrap(), model_key("a--b").unwrap());
        assert_ne!(model_key("a/b").unwrap(), model_key("a_2Fb").unwrap());
        assert!(model_key("").is_err());
        assert!(model_key(".").is_err());
        assert!(model_key("..").is_err());
        assert!(model_key(&"x".repeat(200)).is_err());

        // Real publication through the store, not just string formatting.
        let temporary = Temporary::new();
        let root = temporary.root();
        let object = install(&root, b"namespaced payload");
        for identity in ["org/model", "org%2Fmodel", "org_2Fmodel"] {
            let key = model_key(identity).unwrap();
            let mut staging = root.stage(&key, "entry").unwrap();
            staging.link(&object, "weights/layer.safetensors").unwrap();
            let entry = staging.commit().unwrap();
            root.publish_entry(&entry).unwrap();
            assert_eq!(
                root.resolve(&key).unwrap().unwrap().id(),
                "entry",
                "identity {identity}"
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn store_slice_streams_multi_block_payloads_and_holds_its_guard() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes: Vec<u8> = (0..3 * 1024 * 1024 + 123)
            .map(|i| (i % 251) as u8)
            .collect();
        let raw = temporary.0.join("slice.bin");
        fs::write(&raw, &bytes).unwrap();
        let slice = Slice::new(Arc::new(File::open(&raw).unwrap()), 0, bytes.len() as u64).unwrap();

        let object = root.store_slice(None, &slice).unwrap();
        assert_eq!(object.id(), PayloadId::of(&bytes));
        assert_eq!(object.length(), bytes.len() as u64);
        assert!(root.payload(object.id()).unwrap().is_some());
        assert!(
            root.store_slice(Some(PayloadId::of(b"other")), &slice)
                .is_err()
        );
        // A reused slice returns the same verified object without a new write.
        let again = root.store_slice(None, &slice).unwrap();
        assert_eq!(again.path(), object.path());

        // The object guard keeps collection away while the handle is held.
        let held = root.collect().unwrap();
        assert_eq!(held.objects, 0);
        drop(object);
        drop(again);
        assert_eq!(root.collect().unwrap().objects, 1);
    }

    #[test]
    #[cfg(any(target_os = "linux", windows))]
    fn adopt_companion_links_canonical_wrappers_and_declines_others() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let bytes: Vec<u8> = (0..2 * 1024 * 1024 + 77).map(|i| (i % 241) as u8).collect();
        let raw = temporary.0.join("slice.bin");
        fs::write(&raw, &bytes).unwrap();
        let slice = Slice::new(Arc::new(File::open(&raw).unwrap()), 0, bytes.len() as u64).unwrap();
        let id = PayloadId::of(&bytes);
        let adopt = |declared: PayloadId, path: &Path| {
            let slice = Container::open(path).unwrap().tensor(COMPANION_TENSOR).unwrap();
            root.adopt_companion(declared, &slice, "test")
        };
        let staging_is_empty = || {
            fs::read_dir(root.root.join("staging").join("wrapped"))
                .unwrap()
                .count()
                == 0
        };

        // A framing that is not the canonical wrapper is left to store_slice.
        let framed = temporary.0.join("framed.safetensors");
        let mut writer = Writer::new(File::create(&framed).unwrap(), PAYLOAD_FORMAT).unwrap();
        writer.add(COMPANION_TENSOR, bytes.len() as u64, Source::Slice(slice.clone())).unwrap();
        writer.add("extra.tail", 3, Source::Bytes(vec![1, 2, 3])).unwrap();
        writer.finish().unwrap();
        assert!(adopt(id, &framed).unwrap().is_none());

        // Same length as the canonical wrapper, but its header padding differs.
        let padded = temporary.0.join("padded.safetensors");
        write_companion(&mut File::create(&padded).unwrap(), &slice).unwrap();
        let mut wrapper = fs::read(&padded).unwrap();
        let header_end = 8 + u64::from_le_bytes(wrapper[..8].try_into().unwrap()) as usize;
        assert_eq!(wrapper[header_end - 1], b' ');
        wrapper[header_end - 1] = b'\n';
        fs::write(&padded, &wrapper).unwrap();
        assert!(adopt(id, &padded).unwrap().is_none());
        assert!(staging_is_empty());

        let received = temporary.0.join("received.safetensors");
        write_companion(&mut File::create(&received).unwrap(), &slice).unwrap();
        assert!(adopt(PayloadId::of(b"other"), &received).is_err());
        assert!(root.payload(id).unwrap().is_none());
        assert!(staging_is_empty());

        // The canonical wrapper becomes the object itself: no copy is written.
        #[cfg(unix)]
        let object = {
            let (object, bytes_read) = super::super::container::count_payload_reads(
                std::slice::from_ref(&received),
                || adopt(id, &received),
            );
            assert_eq!(bytes_read, bytes.len() as u64);
            object.unwrap().unwrap()
        };
        #[cfg(not(unix))]
        let object = adopt(id, &received).unwrap().unwrap();
        assert_eq!(object.id(), id);
        assert_eq!(object.length(), bytes.len() as u64);
        assert_eq!(inode(object.path()).unwrap(), inode(&received).unwrap());
        remove_file(&received).unwrap();
        let mut copy = vec![0; bytes.len()];
        object.slice().read_at(0, &mut copy).unwrap();
        assert_eq!(copy, bytes);

        // A second arrival of a cached identity returns the cached object.
        let again_path = temporary.0.join("again.safetensors");
        write_companion(&mut File::create(&again_path).unwrap(), &slice).unwrap();
        let again = adopt(id, &again_path).unwrap().unwrap();
        assert_eq!(again.path(), object.path());
        assert!(staging_is_empty());

        let other_cache = Temporary::new();
        let framed_slice = Container::open(&framed).unwrap().tensor(COMPANION_TENSOR).unwrap();
        let copied = other_cache
            .root()
            .install_remote_slice(id, framed_slice, "test", true, None)
            .unwrap();
        assert_ne!(inode(copied.path()).unwrap(), inode(&framed).unwrap());
    }

    #[test]
    #[cfg(any(target_os = "linux", windows))]
    fn acquisition_only_adopts_owned_companions() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("source");
        let owned = "weights/owned.safetensors";
        let foreign = "weights/foreign.safetensors";
        let owned_id = PayloadId::of(b"abcdefgh");
        let foreign_id = PayloadId::of(b"ijklmnop");
        let publisher = publish_fixture(
            &directory,
            &[("owned", b"abcdefgh"), ("foreign", b"ijklmnop")],
            &[(owned_id, 0), (foreign_id, 8)],
        );
        let source = CoreSource::open(
            &directory,
            &[publisher],
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let plan = root
            .plan_acquisition(source)
            .unwrap()
            .adopt_companions_from([directory.join(owned)]);
        root.install_planned(plan, "fixture", "entry").unwrap();
        let owned_source = directory.join(owned);
        let foreign_source = directory.join(foreign);
        let installed_owned = root.payload(owned_id).unwrap().unwrap();
        let installed_foreign = root.payload(foreign_id).unwrap().unwrap();
        assert_eq!(
            inode(&owned_source).unwrap(),
            inode(installed_owned.path()).unwrap()
        );
        assert_ne!(
            inode(&foreign_source).unwrap(),
            inode(installed_foreign.path()).unwrap()
        );
        assert!(owned_source.metadata().unwrap().permissions().readonly());
        assert!(!foreign_source.metadata().unwrap().permissions().readonly());
    }

    #[test]
    #[cfg(any(target_os = "linux", windows))]
    fn adoption_only_falls_back_on_seal_permission_denied() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let source = temporary.0.join("source.safetensors");
        let bytes = b"original wrapper content";
        let id = PayloadId::of(bytes);
        let mut writer = Writer::new(File::create(&source).unwrap(), PAYLOAD_FORMAT).unwrap();
        writer
            .add(
                COMPANION_TENSOR,
                bytes.len() as u64,
                Source::Bytes(bytes.to_vec()),
            )
            .unwrap();
        writer.finish().unwrap();
        let payload = Container::open(&source)
            .unwrap()
            .tensor(COMPANION_TENSOR)
            .unwrap();
        let error = |kind| {
            move |path: &Path| {
                assert_eq!(inode(&source).unwrap(), inode(path).unwrap());
                Err(io::Error::from(kind))
            }
        };
        // Denied seals leave the caller's source writable for the copy path.
        assert!(
            root.adopt_companion_with(
                id,
                &payload,
                "test",
                None,
                error(io::ErrorKind::PermissionDenied)
            )
            .unwrap()
            .is_none()
        );
        assert!(!payload.file().metadata().unwrap().permissions().readonly());
        let error = root
            .adopt_companion_with(id, &payload, "test", None, |_| {
                Err(io::Error::other("seal I/O error"))
            })
            .err()
            .unwrap();
        assert!(error.to_string().contains("seal I/O error"));
        assert!(root.payload(id).unwrap().is_none());
        assert_eq!(
            fs::read_dir(root.path().join("staging/wrapped"))
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    #[cfg(unix)]
    fn legacy_import_streams_large_companions_and_publishes_once() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let source = temporary.0.join("legacy");
        fs::create_dir_all(&source).unwrap();
        let companion: Vec<u8> = (0..2 * 1024 * 1024 + 7).map(|i| (i % 239) as u8).collect();
        let companion_name = "a".repeat(64) + ".safetensors";
        fs::write(source.join(&companion_name), &companion).unwrap();
        // A legacy snapshot primary whose layout names the companion: the importer reads the
        // layout, not a fabricated sidecar index.
        let layout = format!(
            "{{\"version\":1,\"files\":{{\"\":[[{}, \"{companion_name}\"]]}}}}",
            companion.len()
        );
        let header = format!(
            "{{\"__metadata__\":{{\"format\":\"flare-snapshot\"}},\
             \"flare.payload\":{{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}},\
             \"flare.metadata\":{{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}},\
             \"flare.layout\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[4,{}]}}}}",
            layout.len(),
            4 + layout.len()
        );
        let mut header = header.into_bytes();
        // The legacy envelope reader requires the header to end on a 4 KiB boundary.
        while (8 + header.len()) % 4096 != 0 {
            header.push(b' ');
        }
        let mut primary = (header.len() as u64).to_le_bytes().to_vec();
        primary.extend_from_slice(&header);
        primary.extend_from_slice(&[0u8; 4]);
        primary.extend_from_slice(layout.as_bytes());
        fs::write(source.join("model.safetensors"), &primary).unwrap();

        let entry = root
            .import_legacy(&source.join("model.safetensors"), "legacy-model", "entry")
            .unwrap();
        assert_eq!(
            entry
                .open(&companion_name)
                .unwrap()
                .metadata()
                .unwrap()
                .len(),
            companion.len() as u64
        );
        assert_eq!(
            fs::read(entry.directory().join("model.safetensors")).unwrap(),
            primary
        );
        assert_eq!(root.resolve("legacy-model").unwrap().unwrap().id(), "entry");
        drop(entry);
        // Both files are content-addressed legacy objects and stay referenced.
        let collected = root.collect().unwrap();
        assert_eq!(collected.objects, 0);
    }

    #[test]
    fn legacy_containers_use_the_container_digest_namespace() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let container = b"legacy primary bytes".to_vec();
        let digest = PayloadId::of(&container);
        let object = root
            .insert_legacy_container(digest, &container[..])
            .unwrap();
        assert_eq!(
            object.path(),
            root.path().join("blobs/legacy").join(digest.file_name())
        );
        assert_eq!(object.length(), container.len() as u64);
        assert!(root.payload(digest).unwrap().is_none());
        assert_eq!(
            root.legacy_container(digest).unwrap().unwrap().length(),
            container.len() as u64
        );
        assert!(
            root.insert_legacy_container(PayloadId::of(b"different"), &container[..])
                .is_err()
        );
        drop(object);
        let collected = root.collect().unwrap();
        assert_eq!(collected.objects, 1);
        assert_eq!(collected.legacy, 1);
    }

    #[test]
    fn names_and_entry_paths_reject_escapes() {
        let temporary = Temporary::new();
        let root = temporary.root();
        assert!(root.stage("../model", "entry").is_err());
        assert!(root.stage("model", "../entry").is_err());
        assert!(
            root.stage("model", "entry")
                .unwrap()
                .write("../x", b"y")
                .is_err()
        );
        assert!(root.publish("missing", "entry").is_err());
        assert!(root.resolve("unpublished").unwrap().is_none());
        assert!(root.entry("unpublished", "entry").is_err());
    }

    fn publish_fixture(
        directory: &std::path::Path,
        payloads: &[(&str, &[u8])],
        initializers: &[(PayloadId, u64)],
    ) -> crate::runtime_core::Publisher {
        use crate::core::export::{
            self, Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };
        use crate::core::schema::{wire as pwire, FORMAT_VERSION};
        use crate::runtime_core::wire as runtime;
        use crate::runtime_core::Publisher;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        fs::create_dir_all(directory).unwrap();
        let graph = directory.join("graph.bin");
        fs::write(&graph, b"graph-bytes").unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key: key.public_key().as_ref().try_into().unwrap(),
            development: false,
        };
        let mut published = Vec::new();
        for (name, bytes) in payloads {
            let path = directory.join(format!("payload-{name}"));
            fs::write(&path, bytes).unwrap();
            published.push(PublishPayload {
                role: pwire::PayloadRole::Weights,
                relative: format!("weights/{name}.safetensors"),
                source: export::pin_file(&path, bytes.len() as u64).unwrap().into(),
                id: PayloadId::of(bytes),
                tensor: None,
            });
        }
        let rank = PublishRank {
            body: pwire::RankBody {
                rank: 0,
                deployment_id: "sm120-tp1".into(),
                context: Some(runtime::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "weights".into(),
                    nbytes: 32,
                    alignment: 4096,
                    address: Some(0x1000_0000),
                    memory: runtime::Memory::Device as i32,
                    ..Default::default()
                }],
                initializers: initializers
                    .iter()
                    .map(|(id, offset)| pwire::Initializer {
                        allocation: "weights".into(),
                        destination_offset: *offset,
                        source: Some(pwire::PayloadUse {
                            slice: Some(pwire::PayloadSlice {
                                payload_id: id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: 8,
                            }),
                            role: pwire::PayloadRole::Weights as i32,
                        }),
                    })
                    .collect(),
                graphs: vec![pwire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                ..Default::default()
            },
            payloads: published,
            resources: vec![PublishResource {
                kind: pwire::ExecutableKind::Graph,
                path: graph,
                nbytes: 11,
            }],
        };
        let request = PublishRequest {
            core: pwire::CoreBody {
                format_version: FORMAT_VERSION,
                core_id: vec![3; 32],
                model_identity: "fixture".into(),
                hardware_identity: "sm120".into(),
                publisher: Some(pwire::PublisherMetadata {
                    namespace: publisher.namespace.clone(),
                    official_source: "https://huggingface.co/example/model".into(),
                    ..Default::default()
                }),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: pwire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(Default::default()),
                    ..Default::default()
                },
                ranks: vec![rank],
                payloads: vec![],
            }],
            core_id: [3; 32],
            public_key: publisher.public_key,
            accepted: publisher.namespace.clone(),
            no_weights: false,
        };
        export::publish(&request, &key, Destination::Directory(directory)).unwrap();
        publisher
    }

    /// Replace a sealed entry file with `temporary`. Windows refuses to replace a
    /// read-only file, so the seal is lifted first; callers close their handles to it.
    fn replace_sealed(temporary: &Path, path: &Path) {
        #[cfg(windows)]
        {
            let mut permissions = fs::metadata(path).unwrap().permissions();
            permissions.set_readonly(false);
            fs::set_permissions(path, permissions).unwrap();
        }
        fs::rename(temporary, path).unwrap();
    }

    fn rewrite_primary(
        directory: &std::path::Path,
        locations: Vec<wire::PayloadLocation>,
        derivations: Option<wire::DerivationSet>,
        drop: &[PayloadId],
    ) {
        use prost::Message;
        let metadata = reader::Metadata::open(directory).unwrap();
        let manifest = metadata.primary().tensor(reader::MANIFEST).unwrap();
        let path = directory.join("model.safetensors");
        let temporary = directory.join("primary.rebuilt");
        let mut output = File::create(&temporary).unwrap();
        let mut writer =
            crate::core::container::Writer::new(&mut output, crate::core::container::PAYLOAD_FORMAT)
                .unwrap();
        writer
            .add(
                reader::MANIFEST,
                manifest.len(),
                crate::core::container::Source::Slice(manifest),
            )
            .unwrap();
        let replaced: BTreeSet<Vec<u8>> = locations
            .iter()
            .map(|location| location.payload_id.clone())
            .collect();
        let dropped: BTreeSet<Vec<u8>> = drop
            .iter()
            .map(|id| id.as_bytes().to_vec())
            .collect();
        let mut preserved: Vec<wire::PayloadLocation> = metadata
            .locations
            .locations
            .iter()
            .filter(|location| {
                !replaced.contains(&location.payload_id)
                    && !dropped.contains(&location.payload_id)
            })
            .cloned()
            .collect();
        preserved.extend(locations);
        let set = wire::LocationSet {
            version: metadata.locations.version,
            locations: preserved,
            available_deployments: metadata.locations.available_deployments.clone(),
            external_repositories: metadata.locations.external_repositories.clone(),
        };
        let bytes = Message::encode_to_vec(&set);
        writer
            .add(
                reader::LOCATIONS,
                bytes.len() as u64,
                crate::core::container::Source::Bytes(bytes),
            )
            .unwrap();
        if let Some(derivations) = derivations {
            let bytes = Message::encode_to_vec(&derivations);
            writer
                .add(
                    reader::LEGACY_DERIVATIONS,
                    bytes.len() as u64,
                    crate::core::container::Source::Bytes(bytes),
                )
                .unwrap();
        }
        for name in metadata.primary().tensor_names() {
            if name == reader::MANIFEST
                || name == reader::LOCATIONS
                || name == reader::LEGACY_DERIVATIONS
                || name.starts_with(crate::core::container::ALIGNMENT_PREFIX)
            {
                continue;
            }
            let tensor = metadata.primary().tensor(name).unwrap();
            writer
                .add(name, tensor.len(), crate::core::container::Source::Slice(tensor))
                .unwrap();
        }
        writer.finish().unwrap();
        output.sync_all().unwrap();
        std::mem::drop(output);
        std::mem::drop(metadata);
        replace_sealed(&temporary, &path);
    }


    fn rewrite_primary_tensors(
        directory: &std::path::Path,
        locations: Vec<wire::PayloadLocation>,
        tensors: &[(&str, &[u8])],
    ) {
        use prost::Message;
        let metadata = reader::Metadata::open(directory).unwrap();
        let manifest = metadata.primary().tensor(reader::MANIFEST).unwrap();
        let replaced: BTreeSet<Vec<u8>> = locations
            .iter()
            .map(|location| location.payload_id.clone())
            .collect();
        let mut preserved: Vec<wire::PayloadLocation> = metadata
            .locations
            .locations
            .iter()
            .filter(|location| !replaced.contains(&location.payload_id))
            .cloned()
            .collect();
        preserved.extend(locations);
        let path = directory.join("model.safetensors");
        let temporary = directory.join("primary.packed");
        let mut output = File::create(&temporary).unwrap();
        let mut writer =
            crate::core::container::Writer::new(&mut output, crate::core::container::PAYLOAD_FORMAT)
                .unwrap();
        writer
            .add(
                reader::MANIFEST,
                manifest.len(),
                crate::core::container::Source::Slice(manifest),
            )
            .unwrap();
        let set = wire::LocationSet {
            version: metadata.locations.version,
            locations: preserved,
            available_deployments: metadata.locations.available_deployments.clone(),
            external_repositories: metadata.locations.external_repositories.clone(),
        };
        let bytes = Message::encode_to_vec(&set);
        writer
            .add(
                reader::LOCATIONS,
                bytes.len() as u64,
                crate::core::container::Source::Bytes(bytes),
            )
            .unwrap();
        for (name, bytes) in tensors {
            writer
                .add(
                    name,
                    bytes.len() as u64,
                    crate::core::container::Source::Bytes(bytes.to_vec()),
                )
                .unwrap();
        }
        writer.finish().unwrap();
        output.sync_all().unwrap();
        std::mem::drop(output);
        std::mem::drop(metadata);
        replace_sealed(&temporary, &path);
    }


    fn publish_two_deployment_fixture(
        directory: &std::path::Path,
        canonical: &[u8],
        derived: &[u8],
    ) -> crate::runtime_core::Publisher {
        use crate::core::export::{
            self, Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };
        use crate::core::schema::{wire as pwire, FORMAT_VERSION};
        use crate::runtime_core::wire as runtime;
        use crate::runtime_core::Publisher;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        fs::create_dir_all(directory).unwrap();
        let graph = directory.join("graph.bin");
        fs::write(&graph, b"graph-bytes").unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key: key.public_key().as_ref().try_into().unwrap(),
            development: false,
        };
        let canonical_path = directory.join("payload-canonical");
        fs::write(&canonical_path, canonical).unwrap();
        let derived_path = directory.join("payload-derived");
        fs::write(&derived_path, derived).unwrap();
        let payload = |relative: &str, path: &std::path::Path, bytes: &[u8]| PublishPayload {
            role: pwire::PayloadRole::Weights,
            relative: relative.into(),
            source: export::pin_file(path, bytes.len() as u64).unwrap().into(),
            id: PayloadId::of(bytes),
            tensor: None,
        };
        let rank = |rank: u32, deployment: &str, target: PayloadId, nbytes: u64, payloads: Vec<PublishPayload>| {
            PublishRank {
                body: pwire::RankBody {
                    rank,
                    deployment_id: deployment.into(),
                    context: Some(runtime::Context::default()),
                    allocations: vec![pwire::Allocation {
                        name: "weights".into(),
                        nbytes: 32,
                        alignment: 4096,
                        address: Some(0x1000_0000),
                        memory: runtime::Memory::Device as i32,
                        ..Default::default()
                    }],
                    initializers: vec![pwire::Initializer {
                        allocation: "weights".into(),
                        destination_offset: 0,
                        source: Some(pwire::PayloadUse {
                            slice: Some(pwire::PayloadSlice {
                                payload_id: target.as_bytes().to_vec(),
                                offset: 0,
                                nbytes,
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
                payloads,
                resources: vec![PublishResource {
                    kind: pwire::ExecutableKind::Graph,
                    path: graph.clone(),
                    nbytes: 11,
                }],
            }
        };
        let canonical_id = PayloadId::of(canonical);
        let derived_id = PayloadId::of(derived);
        let asset_bytes = b"PREassetbytesSUF";
        let asset_offset = 0u64;
        let asset_nbytes = asset_bytes.len() as u64;
        let asset_path = directory.join("payload-asset");
        fs::write(&asset_path, asset_bytes).unwrap();
        let asset_id = PayloadId::of(asset_bytes);
        let asset_payload = PublishPayload {
            role: pwire::PayloadRole::Frontend,
            relative: String::new(),
            source: export::pin_file(&asset_path, asset_bytes.len() as u64)
                .unwrap()
                .into(),
            id: asset_id,
            tensor: Some("frontend.tokenizer".into()),
        };
        let fourth: Vec<u8> = canonical
            .chunks(4)
            .rev()
            .flat_map(|chunk| chunk.iter().copied())
            .collect();
        let fourth_path = directory.join("payload-fourth");
        fs::write(&fourth_path, &fourth).unwrap();
        let fourth_id = PayloadId::of(&fourth);
        let request = PublishRequest {
            core: pwire::CoreBody {
                format_version: FORMAT_VERSION,
                core_id: vec![9; 32],
                model_identity: "two-deployment".into(),
                hardware_identity: "sm120".into(),
                publisher: Some(pwire::PublisherMetadata {
                    namespace: publisher.namespace.clone(),
                    official_source: "https://huggingface.co/example/model".into(),
                    ..Default::default()
                }),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                payloads: vec![],
                assets: vec![pwire::FrontendAsset {
                    name: "tokenizer".into(),
                    payload: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: asset_id.as_bytes().to_vec(),
                            offset: asset_offset,
                            nbytes: asset_nbytes,
                        }),
                        role: pwire::PayloadRole::Frontend as i32,
                    }),
                    sha256: protection::sha256(asset_bytes).to_vec(),
                }],
                deployments: vec![],
            },
            payloads: vec![asset_payload],
            deployments: vec![
                PublishDeployment {
                    body: pwire::DeploymentBody {
                        deployment_id: "sm120-tp1".into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 1,
                        contract: Some(Default::default()),
                        ..Default::default()
                    },
                    ranks: vec![rank(
                        0,
                        "sm120-tp1",
                        canonical_id,
                        canonical.len() as u64,
                        vec![payload(
                            "weights/canonical.safetensors",
                            &canonical_path,
                            canonical,
                        )],
                    )],
                    payloads: vec![],
                },
                PublishDeployment {
                    body: pwire::DeploymentBody {
                        deployment_id: "sm120-tp2".into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 0, // Implicit size from the two rank commitments.
                        contract: Some(Default::default()),
                        ..Default::default()
                    },
                    ranks: vec![
                        rank(
                            0,
                            "sm120-tp2",
                            derived_id,
                            derived.len() as u64,
                            vec![payload(
                                "weights/derived.safetensors",
                                &derived_path,
                                derived,
                            )],
                        ),
                        rank(
                            1,
                            "sm120-tp2",
                            derived_id,
                            derived.len() as u64,
                            vec![payload(
                                "weights/derived-rank1.safetensors",
                                &derived_path,
                                derived,
                            )],
                        ),
                    ],
                    payloads: vec![],
                },
                PublishDeployment {
                    body: pwire::DeploymentBody {
                        deployment_id: "sm120-tp4".into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 4,
                        contract: Some(Default::default()),
                        ..Default::default()
                    },
                    ranks: (0..4)
                        .map(|rank_index| {
                            rank(
                                rank_index,
                                "sm120-tp4",
                                fourth_id,
                                fourth.len() as u64,
                                if rank_index == 0 {
                                    vec![payload(
                                        "weights/fourth.safetensors",
                                        &fourth_path,
                                        &fourth,
                                    )]
                                } else {
                                    vec![payload(
                                        &format!("weights/fourth-rank{rank_index}.safetensors"),
                                        &fourth_path,
                                        &fourth,
                                    )]
                                },
                            )
                        })
                        .collect(),
                    payloads: vec![],
                },
            ],
            core_id: [9; 32],
            public_key: publisher.public_key,
            accepted: publisher.namespace.clone(),
            no_weights: false,
        };
        export::publish(&request, &key, Destination::Directory(directory)).unwrap();
        publisher
    }

    #[test]
    fn summary_resolves_implicit_tensor_parallel_from_rank_count() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("source");
        let publisher = publish_two_deployment_fixture(&directory, b"AAAABBBB", b"CCCCDDDD");
        let source = CoreSource::open(
            &directory,
            &[publisher],
            protection::Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        let entry = root
            .install_core(source, "two-deployment", "entry")
            .unwrap();
        let summary = root.summarize_entry(&entry).unwrap();
        let ready = summary.deployments.iter().find(|d| d.ready).unwrap();
        assert_eq!(ready.id, "sm120-tp2");
        assert_eq!(ready.tensor_parallel, 2);
    }

    #[test]
    fn companion_names_avoid_primary_ancestor() {
        use crate::core::container::{self, Writer};
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("primary-ancestor");
        let bytes = b"PPPPpppp";
        let id = PayloadId::of(bytes);
        let publisher = publish_fixture(&directory, &[("target", bytes)], &[(id, 0)]);
        let source = directory.join("model.safetensors.safetensors");
        let mut output = File::create(&source).unwrap();
        let mut writer = Writer::new(&mut output, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add("leaf", bytes.len() as u64, container::Source::Bytes(bytes.to_vec()))
            .unwrap();
        writer.finish().unwrap();
        output.sync_all().unwrap();
        rewrite_primary(
            &directory,
            vec![wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: "model.safetensors.safetensors".into(),
                tensor: "leaf".into(),
                external_repository_id: 0,
            }],
            None,
            &[],
        );
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let core = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let entry = root.install_core(core, "primary-ancestor", "entry").unwrap();
        let installed = reader::Metadata::open(entry.directory()).unwrap();
        let location = installed
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == id.as_bytes().to_vec())
            .unwrap();
        assert!(location.file.starts_with("companions/"), "{}", location.file);
        let slice = entry.payload(&location.file).unwrap();
        let mut stored = vec![0; slice.len() as usize];
        slice.read_at(0, &mut stored).unwrap();
        assert_eq!(&stored, bytes);
    }

    #[test]
    #[allow(deprecated)]
    fn located_core_with_legacy_derivations_tensor_installs_and_unlocated_fails_cleanly() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("legacy-derivations-core");
        let source_bytes = b"SSSSSSSS";
        let target_bytes = b"TTTTTTTT";
        let source_id = PayloadId::of(source_bytes);
        let target_id = PayloadId::of(target_bytes);
        let publisher = publish_fixture(
            &directory,
            &[("source", source_bytes), ("target", target_bytes)],
            &[(source_id, 0), (target_id, 8)],
        );
        let derivations = wire::DerivationSet {
            version: schema::FORMAT_VERSION,
            derivations: vec![wire::Derivation {
                target_payload_id: target_id.as_bytes().to_vec(),
                operations: vec![wire::DerivationOperation {
                    operation: Some(wire::derivation_operation::Operation::Copy(
                        wire::DerivationCopy {
                            source_payload_id: source_id.as_bytes().to_vec(),
                            source_offset: 0,
                            destination_offset: 0,
                            contiguous_bytes: target_bytes.len() as u64,
                            extents: vec![],
                            source_strides: vec![],
                            destination_strides: vec![],
                        },
                    )),
                }],
            }],
        };

        // 1. Located legacy core carrying an actual `flare.derivations` tensor opens and installs cleanly.
        rewrite_primary(&directory, vec![], Some(derivations.clone()), &[]);
        let with_deriv = reader::Metadata::open(&directory).unwrap();
        assert!(
            with_deriv
                .primary()
                .tensor(reader::LEGACY_DERIVATIONS)
                .is_ok(),
            "test fixture must carry a real flare.derivations tensor"
        );
        let selection = protection::Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        let core =
            CoreSource::open(&directory, std::slice::from_ref(&publisher), selection).unwrap();
        let entry = root.install_core(core, "legacy-located", "entry").unwrap();
        let installed = reader::Metadata::open(entry.directory()).unwrap();
        let target_loc = installed
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == target_id.as_bytes())
            .unwrap();
        let slice = entry.payload(&target_loc.file).unwrap();
        let mut stored = vec![0u8; target_bytes.len()];
        slice.read_at(0, &mut stored).unwrap();
        assert_eq!(stored, target_bytes);

        // 2. Unlocated derivation-only core fails acquisition cleanly with zero partial cache state.
        let unlocated_root_dir = temporary.0.join("fresh-cache-unlocated");
        let fresh_root = Root::open(&unlocated_root_dir).unwrap();
        rewrite_primary(&directory, vec![], Some(derivations), &[target_id]);
        let unlocated_meta = reader::Metadata::open(&directory).unwrap();
        assert!(
            unlocated_meta
                .primary()
                .tensor(reader::LEGACY_DERIVATIONS)
                .is_ok()
        );
        let core_unlocated =
            CoreSource::open(&directory, std::slice::from_ref(&publisher), selection).unwrap();
        let closure_err = selected_payload_closure(
            core_unlocated.metadata(),
            core_unlocated.verified(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            closure_err.contains("not located in source core"),
            "unexpected closure error: {closure_err}"
        );
        let plan_err = fresh_root
            .plan_acquisition(core_unlocated)
            .err()
            .expect("unlocated derivation-only core must fail acquisition")
            .to_string();
        assert!(
            plan_err.contains("neither cached nor located"),
            "unexpected acquisition error: {plan_err}"
        );
        for subdir in [
            "models",
            "refs",
            "blobs/legacy",
            "staging/incoming",
            "staging/wrapped",
            "staging/trees",
        ] {
            assert!(
                fs::read_dir(unlocated_root_dir.join(subdir))
                    .unwrap()
                    .next()
                    .is_none(),
                "failed acquisition must leave {subdir}/ empty"
            );
        }
        assert!(
            fs::read_dir(unlocated_root_dir.join("blobs"))
                .unwrap()
                .filter_map(|e| e.ok())
                .all(|e| e.file_name() == "legacy"),
            "failed acquisition must leave no payload blobs in blobs/"
        );
    }

    #[test]
    fn companion_names_avoid_file_directory_ancestor() {
        use crate::core::container::{self, Writer};
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("ancestor");
        let first = b"11111111";
        let second = b"22222222";
        let first_id = PayloadId::of(first);
        let second_id = PayloadId::of(second);
        let publisher = publish_fixture(
            &directory,
            &[("first", first), ("second", second)],
            &[(first_id, 0), (second_id, 8)],
        );
        let first_file = directory.join("weights/container.safetensors");
        fs::create_dir_all(first_file.parent().unwrap()).unwrap();
        let mut output = File::create(&first_file).unwrap();
        let mut writer = Writer::new(&mut output, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add("part", first.len() as u64, container::Source::Bytes(first.to_vec()))
            .unwrap();
        writer.finish().unwrap();
        output.sync_all().unwrap();
        let second_file = directory.join("weights/container/part.safetensors.safetensors");
        fs::create_dir_all(second_file.parent().unwrap()).unwrap();
        let mut output = File::create(&second_file).unwrap();
        let mut writer = Writer::new(&mut output, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add("leaf", second.len() as u64, container::Source::Bytes(second.to_vec()))
            .unwrap();
        writer.finish().unwrap();
        output.sync_all().unwrap();
        rewrite_primary(
            &directory,
            vec![
                wire::PayloadLocation {
                    payload_id: first_id.as_bytes().to_vec(),
                    file: "weights/container.safetensors".into(),
                    tensor: "part".into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: second_id.as_bytes().to_vec(),
                    file: "weights/container/part.safetensors.safetensors".into(),
                    tensor: "leaf".into(),
                    external_repository_id: 0,
                },
            ],
            None,
            &[],
        );
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let core = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let entry = root.install_core(core, "ancestor", "entry").unwrap();
        let installed = reader::Metadata::open(entry.directory()).unwrap();
        for (id, bytes) in [(first_id, first), (second_id, second)] {
            let location = installed
                .locations
                .locations
                .iter()
                .find(|location| location.payload_id == id.as_bytes().to_vec())
                .unwrap();
            let slice = entry.payload(&location.file).unwrap();
            let mut stored = vec![0; slice.len() as usize];
            slice.read_at(0, &mut stored).unwrap();
            assert_eq!(&stored, bytes);
        }
    }




    #[test]
    fn unrelated_cached_payload_is_not_verified_by_selected_plan() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("cone-scope");
        let canonical: Vec<u8> = (0..16).collect();
        let mut derived = canonical[8..16].to_vec();
        derived.extend_from_slice(&canonical[..8]);
        let publisher = publish_two_deployment_fixture(&directory, &canonical, &derived);
        let unrelated = b"unrelated-cached-payload";
        let unrelated_id = PayloadId::of(unrelated);
        root.insert_payload(unrelated_id, unrelated.len() as u64, unrelated.as_slice())
            .unwrap();
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let core = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let progress = progress::AcquisitionProgress::new();
        let _plan = root
            .plan_acquisition_with(core, Some(&progress))
            .unwrap();
        assert_eq!(progress.snapshot().verification_bytes, 0);
    }
    #[test]
    fn relocation_rejects_changed_embedded_asset_bytes() {
        use crate::core::container::{self, Writer};
        use prost::Message;
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("relocate-asset");
        let canonical: Vec<u8> = (0..16).collect();
        let mut derived = canonical[8..16].to_vec();
        derived.extend_from_slice(&canonical[..8]);
        let publisher = publish_two_deployment_fixture(&directory, &canonical, &derived);
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let core = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let progress = progress::AcquisitionProgress::new();
        let mut plan = root
            .plan_acquisition_with(core, Some(&progress))
            .unwrap();
        let transport = temporary.0.join("transport");
        fs::create_dir_all(&transport).unwrap();
        let metadata = reader::Metadata::open(&directory).unwrap();
        let asset_len = metadata
            .primary()
            .tensor("frontend.tokenizer")
            .unwrap()
            .len();
        let mut output = File::create(transport.join("model.safetensors")).unwrap();
        let mut writer = Writer::new(&mut output, container::PAYLOAD_FORMAT).unwrap();
        let manifest = metadata.primary().tensor(reader::MANIFEST).unwrap();
        writer
            .add(reader::MANIFEST, manifest.len(), container::Source::Slice(manifest))
            .unwrap();
        let locations = Message::encode_to_vec(&metadata.locations);
        writer
            .add(reader::LOCATIONS, locations.len() as u64, container::Source::Bytes(locations))
            .unwrap();
        for name in metadata.primary().tensor_names() {
            if name == reader::MANIFEST
                || name == reader::LOCATIONS
                || name == reader::LEGACY_DERIVATIONS
                || name.starts_with(container::ALIGNMENT_PREFIX)
            {
                continue;
            }
            let tensor = metadata.primary().tensor(name).unwrap();
            if name == "frontend.tokenizer" {
                let mut bytes = vec![0; tensor.len() as usize];
                tensor.read_at(0, &mut bytes).unwrap();
                bytes.reverse();
                writer
                    .add(name, bytes.len() as u64, container::Source::Bytes(bytes))
                    .unwrap();
            } else {
                writer
                    .add(name, tensor.len(), container::Source::Slice(tensor))
                    .unwrap();
            }
        }
        writer.finish().unwrap();
        output.sync_all().unwrap();
        plan.relocate_source(&directory.join("model.safetensors"))
            .expect("embedded asset payload should relocate as a whole payload");
        let error = plan
            .relocate_source(&transport.join("model.safetensors"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("embedded asset"), "{error}");
        assert_eq!(progress.snapshot().verification_bytes, 2 * asset_len);
    }

    fn core_source<'a>(
        directory: &std::path::Path,
        publisher: &'a crate::runtime_core::Publisher,
    ) -> CoreSource<'a> {
        CoreSource::open(
            directory,
            std::slice::from_ref(publisher),
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap()
    }

    #[test]
    fn path_conflicts_find_descendants_before_punctuation_siblings() {
        let used = BTreeSet::from([
            "a-b.safetensors".to_owned(),
            "a/child.safetensors".to_owned(),
        ]);
        assert!(path_conflicts("a", &used));
        let used = BTreeSet::from([
            "a.safetensors-x".to_owned(),
            "a.safetensors/child.safetensors".to_owned(),
        ]);
        assert!(path_conflicts("a.safetensors", &used));
    }

    #[test]
    fn arbitrary_packed_tensors_normalize_to_friendly_companions() {
        let identity = PayloadId::of(b"arbitrary packed payload");
        assert_eq!(
            normalized_payload_companion("", "part0", identity),
            "packed/part0.safetensors"
        );
        assert_eq!(
            normalized_payload_companion("", "weights.part0", identity),
            "weights/part0.safetensors"
        );
        assert_eq!(
            normalized_payload_companion("", "../unsafe name", identity),
            "packed/_unsafe_name.safetensors"
        );
    }

    #[test]
    fn check_ready_reuses_payload_bytes_while_explicit_verification_hashes_them() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("check-ready-payload");
        let target = b"TTTTtttt";
        let target_id = PayloadId::of(target);
        let publisher = publish_fixture(&directory, &[("target", target)], &[(target_id, 0)]);
        let source = core_source(&directory, &publisher);
        let entry = root
            .install_core(core_source(&directory, &publisher), "check-ready-model", "entry")
            .unwrap();
        root.check_ready(&entry, &source).unwrap();

        let object = root.payload(target_id).unwrap().unwrap();
        let path = object.path();
        let mut permissions = fs::metadata(path).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(path, permissions).unwrap();
        let mut wrapper = fs::read(path).unwrap();
        let last = wrapper.len() - 1;
        wrapper[last] ^= 0xff;
        fs::write(path, wrapper).unwrap();

        root.check_ready(&entry, &source).unwrap();
        assert!(root.verify_ready(&entry, &source).is_err());

        fs::remove_file(path).unwrap();
        let location = reader::Metadata::open(entry.directory())
            .unwrap()
            .locations
            .locations
            .into_iter()
            .find(|location| location.payload_id == target_id.as_bytes().to_vec())
            .unwrap();
        fs::remove_file(entry.directory().join(location.file)).unwrap();
        assert!(root.check_ready(&entry, &source).is_err());
    }

    #[test]
    fn verify_ready_hashes_embedded_primary_payloads() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let first = temporary.0.join("verify-embedded");
        let canonical = b"CCCCcccc";
        let mut derived = canonical[4..].to_vec();
        derived.extend_from_slice(&canonical[..4]);
        let publisher = publish_two_deployment_fixture(&first, canonical, &derived);
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let entry = root
            .install_core(
                CoreSource::open(&first, std::slice::from_ref(&publisher), selection).unwrap(),
                "verify-embedded-model",
                "entry",
            )
            .unwrap();
        let source = CoreSource::open(&first, std::slice::from_ref(&publisher), selection)
            .unwrap();
        root.verify_ready(&entry, &source).unwrap();

        let locations = reader::Metadata::open(entry.directory())
            .unwrap()
            .locations
            .locations;
        rewrite_primary_tensors(
            entry.directory(),
            locations,
            &[("frontend.tokenizer", b"corrupt")],
        );
        let error = root.verify_ready(&entry, &source).unwrap_err().to_string();
        assert!(
            error.contains("payload") || error.contains("digest"),
            "embedded primary corruption was not detected: {error}"
        );
    }

    #[test]
    fn verify_ready_with_reports_hashed_payload_bytes() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("verify-progress");
        let target = b"TTTTtttt";
        let target_id = PayloadId::of(target);
        let publisher = publish_fixture(&directory, &[("target", target)], &[(target_id, 0)]);
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let entry = root
            .install_core(
                CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
                    .unwrap(),
                "verify-progress-model",
                "entry",
            )
            .unwrap();
        let source = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let progress = progress::AcquisitionProgress::new();
        root.verify_ready_with(&entry, &source, Some(&progress)).unwrap();
        let once = progress.snapshot().verification_bytes;
        assert!(once >= target.len() as u64, "{once}");
        root.verify_ready_with(&entry, &source, Some(&progress)).unwrap();
        assert_eq!(progress.snapshot().verification_bytes, 2 * once);
    }

    #[test]
    fn cached_payload_reuse_does_not_hash_on_planning_or_install() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("planned-hit-progress");
        let canonical = b"CCCCcccc";
        let canonical_id = PayloadId::of(canonical);
        let publisher = publish_fixture(
            &directory,
            &[("canonical", canonical)],
            &[(canonical_id, 0)],
        );
        let core = core_source(&directory, &publisher);
        let graph = core.verified()[0].ranks()[0].resources[0]
            .stored
            .as_ref()
            .unwrap();
        let graph_id = PayloadId::from_bytes(graph.payload_id.as_slice().try_into().unwrap());
        let graph_payload = core
            .metadata()
            .payloads(core.verified()[0].catalog(), [graph.payload_id.as_slice()])
            .unwrap();
        let graph_slice = graph_payload.get(&graph.payload_id).unwrap().clone();
        let graph_len = graph_slice.len();
        root.insert_payload(canonical_id, canonical.len() as u64, canonical.as_slice())
            .unwrap();
        root.insert_payload(
            graph_id,
            graph_len,
            SliceReader { slice: graph_slice, offset: 0 },
        )
        .unwrap();
        let progress = progress::AcquisitionProgress::new();
        let plan = root
            .plan_acquisition_with(
                core_source(&directory, &publisher),
                Some(&progress),
            )
            .unwrap();
        let reused = canonical.len() as u64 + graph_len;
        assert_eq!(progress.snapshot().local_source_bytes, reused);
        assert_eq!(progress.snapshot().verification_bytes, 0);
        let _entry = root.install_planned(plan, "planned-hit", "entry").unwrap();
        assert_eq!(
            progress.snapshot().verification_bytes,
            0,
            "installation must reuse immutable cached payloads without hashing"
        );
        let slice = root.payload(canonical_id).unwrap().unwrap().slice().clone();
        let digest_progress = progress::AcquisitionProgress::new();
        assert_eq!(slice.digest_with(Some(&digest_progress)).unwrap(), canonical_id);
        assert_eq!(
            digest_progress.snapshot().verification_bytes,
            canonical.len() as u64
        );
    }

    #[test]
    fn verify_ready_uses_the_installed_external_tensor_locator() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("verify-external-tensor");
        let target = b"TTTTtttt";
        let target_id = PayloadId::of(target);
        let publisher = publish_fixture(&directory, &[("target", target)], &[(target_id, 0)]);
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let entry = root
            .install_core(
                CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
                    .unwrap(),
                "verify-external-tensor-model",
                "entry",
            )
            .unwrap();
        let source = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        root.verify_ready(&entry, &source).unwrap();

        let mut locations = reader::Metadata::open(entry.directory())
            .unwrap()
            .locations
            .locations;
        let location = locations
            .iter_mut()
            .find(|location| location.payload_id == target_id.as_bytes().to_vec())
            .unwrap();
        location.tensor = "other".into();
        rewrite_primary(entry.directory(), vec![location.clone()], None, &[]);
        let error = root.verify_ready(&entry, &source).unwrap_err().to_string();
        assert!(
            error.contains("tensor") || error.contains("other"),
            "the tampered installed tensor locator was not followed: {error}"
        );
    }

    #[test]
    fn verify_ready_rejects_a_different_signed_envelope() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let first = temporary.0.join("verify-envelope-first");
        let second = temporary.0.join("verify-envelope-second");
        let canonical = b"EEEEeeee";
        let mut derived = canonical[4..].to_vec();
        derived.extend_from_slice(&canonical[..4]);
        let publisher = publish_two_deployment_fixture(&first, canonical, &derived);
        let other_publisher = publish_two_deployment_fixture(&second, canonical, &derived);
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let entry = root
            .install_core(
                CoreSource::open(&first, std::slice::from_ref(&publisher), selection).unwrap(),
                "verify-envelope-model",
                "entry",
            )
            .unwrap();
        let source = CoreSource::open(&first, std::slice::from_ref(&publisher), selection)
            .unwrap();
        root.verify_ready(&entry, &source).unwrap();

        let primary = entry.directory().join("model.safetensors");
        fs::remove_file(&primary).unwrap();
        fs::copy(second.join("model.safetensors"), &primary).unwrap();
        let error = root.verify_ready(&entry, &source).unwrap_err().to_string();
        assert!(
            error.contains("envelope") || error.contains("signed"),
            "different signed envelope was not rejected: {error}"
        );
        let _ = other_publisher;
    }

    #[test]
    fn acquisition_plan_pins_blobs_without_per_blob_locks_and_survives_collect() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("pin-lease");
        let data: Vec<(String, Vec<u8>)> = (0..4u8)
            .map(|index| (format!("layer-{index:02}"), vec![index ^ 0x5a; 8]))
            .collect();
        let refs: Vec<(&str, &[u8])> = data
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        let initializers: Vec<(PayloadId, u64)> = data
            .iter()
            .enumerate()
            .map(|(index, (_, bytes))| (PayloadId::of(bytes), (index * 8) as u64))
            .collect();
        let publisher = publish_fixture(&directory, &refs, &initializers);
        for (id, _) in &initializers {
            let (_, bytes) = data
                .iter()
                .find(|(_, bytes)| PayloadId::of(bytes) == *id)
                .unwrap();
            root.insert_payload(*id, bytes.len() as u64, bytes.as_slice())
                .unwrap();
        }
        let plan = root
            .plan_acquisition(
                core_source(&directory, &publisher),
            )
            .unwrap();
        assert!(
            plan.remote_files()
                .iter()
                .all(|file| !file.starts_with("weights/")),
            "{:?}",
            plan.remote_files()
        );
        // Cached payloads stay pinned through a single staging transaction without
        // holding per-blob lock descriptors open during remote transfer.
        for (id, _) in &initializers {
            let lock = Lock::try_exclusive(root.lock_path("blobs", &id.to_hex())).unwrap();
            assert!(
                lock.is_some(),
                "plan must not hold per-blob lock descriptor for {id}"
            );
        }
        // Collection runs concurrently without blocking and preserves every pinned blob.
        let collected = root.collect().unwrap();
        assert_eq!(collected.objects, 0);
        for (id, _) in &initializers {
            assert!(root.path().join("blobs").join(id.file_name()).is_file());
        }

        let entry = root.install_planned(plan, "pin-lease", "v1").unwrap();
        let source = core_source(&directory, &publisher);
        root.check_ready(&entry, &source).unwrap();
        root.verify_ready(&entry, &source).unwrap();
        for (name, bytes) in &data {
            let slice = entry
                .payload(&format!("weights/{name}.safetensors"))
                .unwrap();
            let mut stored = vec![0; slice.len() as usize];
            slice.read_at(0, &mut stored).unwrap();
            assert_eq!(&stored, bytes);
        }

        // Dropping an uninstalled plan removes its pin tree so unreferenced blobs reclaim.
        let abandoned = root
            .plan_acquisition(
                core_source(&directory, &publisher),
            )
            .unwrap();
        drop(abandoned);
        drop(entry);
        root.remove("pin-lease", "v1", true).unwrap();
        let reclaimed = root.collect().unwrap();
        assert!(reclaimed.objects >= initializers.len());
    }

    #[test]
    fn arbitrary_packed_tensors_install_with_friendly_companions() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("arbitrary-packed");
        let first = b"11111111";
        let second = b"22222222";
        let first_id = PayloadId::of(first);
        let second_id = PayloadId::of(second);
        let publisher = publish_fixture(
            &directory,
            &[("first", first), ("second", second)],
            &[(first_id, 0), (second_id, 8)],
        );
        rewrite_primary_tensors(
            &directory,
            vec![
                wire::PayloadLocation {
                    payload_id: first_id.as_bytes().to_vec(),
                    file: String::new(),
                    tensor: "part0".into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: second_id.as_bytes().to_vec(),
                    file: String::new(),
                    tensor: "part1".into(),
                    external_repository_id: 0,
                },
            ],
            &[("part0", first), ("part1", second)],
        );
        let selection = protection::Selection::Deployment { deployment: 0, rank: None };
        let core = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let entry = root
            .install_core(core, "arbitrary-packed", "entry")
            .unwrap();
        for (relative, bytes) in [
            ("packed/part0.safetensors", first),
            ("packed/part1.safetensors", second),
        ] {
            let slice = entry.payload(relative).unwrap();
            let mut stored = vec![0; slice.len() as usize];
            slice.read_at(0, &mut stored).unwrap();
            assert_eq!(&stored, bytes);
        }
    }
    #[test]
    fn sharded_container_payloads_get_distinct_companions() {
        use crate::core::container::{self, Writer};
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("sharded");
        let first = b"AAAAaaaa";
        let second = b"BBBBbbbb";
        let first_id = PayloadId::of(first);
        let second_id = PayloadId::of(second);
        let publisher = publish_fixture(
            &directory,
            &[("first", first), ("second", second)],
            &[(first_id, 0), (second_id, 8)],
        );
        let shared = directory.join("weights/container.safetensors");
        fs::create_dir_all(shared.parent().unwrap()).unwrap();
        let mut output = File::create(&shared).unwrap();
        let mut writer = Writer::new(&mut output, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add("part0", first.len() as u64, container::Source::Bytes(first.to_vec()))
            .unwrap();
        writer
            .add("part1", second.len() as u64, container::Source::Bytes(second.to_vec()))
            .unwrap();
        writer.finish().unwrap();
        output.sync_all().unwrap();
        rewrite_primary(
            &directory,
            vec![
                wire::PayloadLocation {
                    payload_id: first_id.as_bytes().to_vec(),
                    file: "weights/container.safetensors".into(),
                    tensor: "part0".into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: second_id.as_bytes().to_vec(),
                    file: "weights/container.safetensors".into(),
                    tensor: "part1".into(),
                    external_repository_id: 0,
                },
            ],
            None,
            &[],
        );
        let selection = protection::Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        let core = CoreSource::open(
            &directory,
            std::slice::from_ref(&publisher),
            selection,
        )
        .unwrap();
        let entry = root.install_core(core, "sharded", "entry").unwrap();
        for (relative, bytes) in [
            ("weights/container/part0.safetensors", first),
            ("weights/container/part1.safetensors", second),
        ] {
            let slice = entry.payload(relative).unwrap();
            let mut stored = vec![0; slice.len() as usize];
            slice.read_at(0, &mut stored).unwrap();
            assert_eq!(&stored, bytes);
        }
    }

    fn install_version(
        root: &Root,
        scratch: &Path,
        model: &str,
        version: &str,
        payload: &[u8],
        select: bool,
    ) -> PayloadId {
        let id = PayloadId::of(payload);
        let dir = scratch.join(format!("src-{model}-{version}"));
        let publisher = publish_fixture(&dir, &[("weights", payload)], &[(id, 0)]);
        let source = core_source(&dir, &publisher);
        if select {
            root.install_core(source, model, version).unwrap();
        } else {
            root.install_core_staged(source, model, version).unwrap();
        }
        id
    }

    #[test]
    fn prune_versions_keeps_latest_per_build_and_reclaims_only_unshared_objects() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let model = model_key("owner/example").unwrap();

        let shared = b"shared-weight-payload-bytes";
        let old_tp1_a = b"old-tp1-a-unique-payload";
        let old_tp1_b = b"old-tp1-b-unique-payload";
        let old_tp4 = b"old-tp4-unique-payload";
        let custom_payload = b"custom-unique-payload";

        let id_old_tp1_a = install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000",
            old_tp1_a,
            false,
        );
        let id_old_tp1_b = install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000-2",
            old_tp1_b,
            false,
        );
        let id_shared = install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000-10",
            shared,
            true,
        );
        let id_old_tp4 = install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp4-202611271000",
            old_tp4,
            false,
        );
        install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp4-202611280900",
            shared,
            false,
        );
        install_version(
            &root,
            &temporary.0,
            &model,
            "gb10-tp1-202611200000",
            shared,
            false,
        );
        let id_custom = install_version(
            &root,
            &temporary.0,
            &model,
            "custom-version",
            custom_payload,
            false,
        );

        let old_entry = root.entry(&model, "gb202-tp1-202611281000").unwrap();
        let kept_entry = root.entry(&model, "gb202-tp1-202611281000-10").unwrap();
        root.publish_entry_source("sel-old", "commit-old", &old_entry, [1u8; 32])
            .unwrap();
        root.publish_entry_source("sel-kept", "commit-kept", &kept_entry, [2u8; 32])
            .unwrap();
        let old_origin = root.origin_path(&model, "gb202-tp1-202611281000");
        assert!(old_origin.is_file());
        drop(old_entry);
        drop(kept_entry);

        let pruned = root.prune_versions().unwrap();
        assert_eq!(
            pruned.removed,
            vec![
                PrunedVersion {
                    model_key: model.clone(),
                    version: "gb202-tp1-202611281000".into(),
                },
                PrunedVersion {
                    model_key: model.clone(),
                    version: "gb202-tp1-202611281000-2".into(),
                },
                PrunedVersion {
                    model_key: model.clone(),
                    version: "gb202-tp4-202611271000".into(),
                },
            ]
        );
        assert!(pruned.preserved_default.is_empty());
        assert!(pruned.preserved_leased.is_empty());
        assert_eq!(
            pruned.preserved_unrecognized,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "custom-version".into(),
            }]
        );
        assert!(!old_origin.exists(), "pruned entry origin must be removed");
        let kept_entry = root.entry(&model, "gb202-tp1-202611281000-10").unwrap();
        assert!(root.entry_source(&kept_entry).unwrap().is_some());
        drop(kept_entry);

        assert_eq!(
            root.versions(&model).unwrap(),
            vec![
                "custom-version".to_string(),
                "gb10-tp1-202611200000".to_string(),
                "gb202-tp1-202611281000-10".to_string(),
                "gb202-tp4-202611280900".to_string(),
            ]
        );

        let collected = root.collect().unwrap();
        assert_eq!(collected.objects, 3);
        assert!(root.payload(id_old_tp1_a).unwrap().is_none());
        assert!(root.payload(id_old_tp1_b).unwrap().is_none());
        assert!(root.payload(id_old_tp4).unwrap().is_none());
        assert!(root.payload(id_shared).unwrap().is_some());
        assert!(root.payload(id_custom).unwrap().is_some());
    }

    #[test]
    fn prune_versions_keeps_the_latest_same_minute_install_after_removal() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let model = "fixture";
        let candidate = "gb202-tp1-202611281000";
        let install = |name: &str, weights: &[u8]| {
            let directory = temporary.0.join(name);
            let id = PayloadId::of(weights);
            let publisher = publish_fixture(&directory, &[("weights", weights)], &[(id, 0)]);
            let staging = root.stage_named(model, candidate).unwrap();
            let plan = root
                .plan_acquisition(core_source(&directory, &publisher))
                .unwrap();
            let entry = root.install_planned_named(plan, staging).unwrap();
            entry.id().to_owned()
        };

        let first = install("first", b"weights1");
        install("second", b"weights2");
        root.remove(model, &first, false).unwrap();
        let latest = install("third", b"weights3");

        root.prune_versions().unwrap();
        root.collect().unwrap();
        assert_eq!(root.versions(model).unwrap(), [latest]);
        assert!(root.payload(PayloadId::of(b"weights3")).unwrap().is_some());
        assert!(root.payload(PayloadId::of(b"weights2")).unwrap().is_none());
    }

    #[test]
    fn prune_versions_preserves_selected_default_and_leased_entries() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let model = model_key("owner/pinned").unwrap();

        install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611270900",
            b"oldest-bytes",
            false,
        );
        install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000",
            b"selected-default-bytes",
            true,
        );
        let id_leased = install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000-2",
            b"leased-bytes",
            false,
        );
        install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000-10",
            b"newest-bytes",
            false,
        );

        let lease = root.entry(&model, "gb202-tp1-202611281000-2").unwrap();
        let first = root.prune_versions().unwrap();
        assert_eq!(
            first.removed,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "gb202-tp1-202611270900".into(),
            }]
        );
        assert_eq!(
            first.preserved_default,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "gb202-tp1-202611281000".into(),
            }]
        );
        assert_eq!(
            first.preserved_leased,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "gb202-tp1-202611281000-2".into(),
            }]
        );
        assert_eq!(
            root.ref_entry(&model).unwrap().as_deref(),
            Some("gb202-tp1-202611281000")
        );

        drop(lease);
        let second = root.prune_versions().unwrap();
        assert_eq!(
            second.removed,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "gb202-tp1-202611281000-2".into(),
            }]
        );
        assert_eq!(
            second.preserved_default,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "gb202-tp1-202611281000".into(),
            }]
        );
        assert!(second.preserved_leased.is_empty());
        assert_eq!(root.collect().unwrap().objects, 2);
        assert!(root.payload(id_leased).unwrap().is_none());
    }

    #[test]
    fn prune_versions_never_lets_unreadable_entries_displace_a_readable_anchor() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let model = model_key("owner/corrupt").unwrap();

        install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611271000",
            b"old-readable",
            false,
        );
        install_version(
            &root,
            &temporary.0,
            &model,
            "gb202-tp1-202611281000",
            b"newest-readable",
            false,
        );
        for broken in [
            "gb202-tp1-202611291000",
            "gb10-tp1-202611271000",
            "gb10-tp1-202611281000",
        ] {
            let mut staging = root.stage(&model, broken).unwrap();
            staging.write("model.safetensors", b"not a valid core").unwrap();
            drop(staging.commit().unwrap());
        }

        let pruned = root.prune_versions().unwrap();
        assert_eq!(
            pruned.removed,
            vec![PrunedVersion {
                model_key: model.clone(),
                version: "gb202-tp1-202611271000".into(),
            }]
        );
        assert_eq!(
            root.versions(&model).unwrap(),
            vec![
                "gb10-tp1-202611271000".to_string(),
                "gb10-tp1-202611281000".to_string(),
                "gb202-tp1-202611281000".to_string(),
                "gb202-tp1-202611291000".to_string(),
            ]
        );
        assert_eq!(
            root.ref_entry(&model).unwrap(),
            None,
            "pruning without a default ref must not create one"
        );
    }

    #[test]
    fn install_worker_limit_caps_low_ram_hosts() {
        assert_eq!(install_worker_limit_for_host(Some(8 << 30)), 4);
        assert_eq!(install_worker_limit_for_host(Some(15 << 30)), 4);
        assert_eq!(install_worker_limit_for_host(Some(16 << 30)), 8);
        assert_eq!(install_worker_limit_for_host(Some(128 << 30)), 8);
        assert_eq!(install_worker_limit_for_host(None), 8);
    }

    #[test]
    fn acquisition_plan_exposes_external_repository_hints_and_install_clears_them() {
        use prost::Message;
        let temporary = Temporary::new();
        let root = temporary.root();
        let directory = temporary.0.join("external-hint");
        let bytes = b"external-weight-payload-bytes";
        let id = PayloadId::of(bytes);
        let publisher = publish_fixture(&directory, &[("target", bytes)], &[(id, 0)]);

        let sha = "abcdef0123456789abcdef0123456789abcdef01";
        let metadata = reader::Metadata::open(&directory).unwrap();
        let mut locations = metadata.locations.clone();
        locations.external_repositories.push(wire::ExternalRepositoryHint {
            id: 1,
            repository: "example-org/example-weights".into(),
            commit_sha: sha.into(),
        });
        let target_loc = locations
            .locations
            .iter_mut()
            .find(|loc| loc.payload_id == id.as_bytes().as_slice())
            .unwrap();
        target_loc.external_repository_id = 1;
        let expected_relative = target_loc.file.clone();

        let path = directory.join("model.safetensors");
        let temp_primary = directory.join("primary.ext");
        let mut out = File::create(&temp_primary).unwrap();
        let mut writer =
            crate::core::container::Writer::new(&mut out, crate::core::container::PAYLOAD_FORMAT)
                .unwrap();
        for name in metadata.primary().tensor_names() {
            if name == reader::LOCATIONS
                || name.starts_with(crate::core::container::ALIGNMENT_PREFIX)
            {
                continue;
            }
            let tensor = metadata.primary().tensor(name).unwrap();
            writer
                .add(
                    name,
                    tensor.len(),
                    crate::core::container::Source::Slice(tensor),
                )
                .unwrap();
        }
        let encoded = locations.encode_to_vec();
        writer
            .add(
                reader::LOCATIONS,
                encoded.len() as u64,
                crate::core::container::Source::Bytes(encoded),
            )
            .unwrap();
        writer.finish().unwrap();
        out.sync_all().unwrap();
        drop(out);
        drop(metadata);
        replace_sealed(&temp_primary, &path);

        let selection = protection::Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        let core = CoreSource::open(&directory, std::slice::from_ref(&publisher), selection)
            .unwrap();
        let plan = root
            .plan_acquisition(core)
            .unwrap();
        let spec = plan
            .remote_specs()
            .into_iter()
            .find(|s| s.relative == expected_relative)
            .expect("external payload must appear in remote_specs");
        assert_eq!(
            spec.external_repository,
            Some(("example-org/example-weights".into(), sha.into()))
        );

        let entry = root.install_planned(plan, "ext-model", "entry").unwrap();
        let installed = reader::Metadata::open(entry.directory()).unwrap();
        assert!(installed.locations.external_repositories.is_empty());
        assert!(
            installed
                .locations
                .locations
                .iter()
                .all(|loc| loc.external_repository_id == 0)
        );
    }

    struct DedupFixtureSpec<'a> {
        key_seed: u8,
        core_id_byte: u8,
        model_id: &'a str,
        identity: &'a str,
        weight_rel: &'a str,
        weight_byte: u8,
        weight_len: usize,
    }

    fn publish_dedup_fixture(
        work_dir: &Path,
        out_dir: &Path,
        spec: &DedupFixtureSpec<'_>,
    ) -> (PayloadId, [u8; 32]) {
        let DedupFixtureSpec {
            key_seed,
            core_id_byte,
            model_id,
            identity,
            weight_rel,
            weight_byte,
            weight_len,
        } = *spec;
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource, publish,
        };

        fs::create_dir_all(work_dir).unwrap();
        fs::create_dir_all(out_dir).unwrap();
        let key = ring::signature::Ed25519KeyPair::from_seed_unchecked(&[key_seed; 32]).unwrap();
        let public_key: [u8; 32] = ring::signature::KeyPair::public_key(&key)
            .as_ref()
            .try_into()
            .unwrap();
        let weights = vec![weight_byte; weight_len];
        let weight_id = PayloadId::of(&weights);
        let raw_w = work_dir.join("w.bin");
        fs::write(&raw_w, &weights).unwrap();
        let raw_g = work_dir.join("g.bin");
        fs::write(&raw_g, b"graph-bytes").unwrap();
        let request = PublishRequest {
            core: wire::CoreBody {
                model_identity: model_id.into(),
                hardware_identity: "sm120".into(),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "local-development".into(),
                    official_source: "local-development".into(),
                    development: true,
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(crate::runtime_core::wire::ServingContract {
                        model_id: model_id.into(),
                        identity: identity.into(),
                        max_sequence_tokens: 8,
                        prefill_chunk_size: 1,
                        pages: 1,
                        state_rows: 1,
                        page_tokens: 1,
                        model_contract: Some(crate::runtime_core::wire::ModelContract {
                            vocabulary: 8,
                            graphs: vec![crate::runtime_core::wire::GraphContract {
                                graph: "decode".into(),
                                ..Default::default()
                            }],
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: "sm120-tp1".into(),
                        context: Some(Default::default()),
                        allocations: vec![wire::Allocation {
                            name: "device-0".into(),
                            nbytes: weights.len() as u64,
                            alignment: 4096,
                            ..Default::default()
                        }],
                        initializers: vec![wire::Initializer {
                            allocation: "device-0".into(),
                            destination_offset: 0,
                            source: Some(wire::PayloadUse {
                                slice: Some(wire::PayloadSlice {
                                    payload_id: weight_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: weights.len() as u64,
                                }),
                                role: wire::PayloadRole::Weights as i32,
                            }),
                        }],
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            resource: 0,
                            node_count: 1,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                    payloads: vec![PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: weight_rel.into(),
                        source: Slice::new(
                            Arc::new(File::open(&raw_w).unwrap()),
                            0,
                            weights.len() as u64,
                        )
                        .unwrap()
                        .into(),
                        id: weight_id,
                        tensor: None,
                    }],
                    resources: vec![PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: raw_g.clone(),
                        nbytes: 11,
                    }],
                }],
                payloads: vec![],
            }],
            core_id: [core_id_byte; 32],
            public_key,
            accepted: "local-development".into(),
            no_weights: false,
        };
        publish(&request, &key, Destination::Directory(out_dir)).unwrap();
        (weight_id, public_key)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn deduplicate_staged_payloads_adopts_reuses_collects_and_handles_faults() {
        use std::os::unix::fs::MetadataExt;

        let temporary = Temporary::new();
        let root = temporary.root();
        let core_dir = temporary.0.join("src-core");
        let (weight_id, _public_key) = publish_dedup_fixture(
            &temporary.0,
            &core_dir,
            &DedupFixtureSpec {
                key_seed: 31,
                core_id_byte: 7,
                model_id: "owner/dedup-test",
                identity: "dedup-test-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x5A,
                weight_len: 4096,
            },
        );
        let copy_into_staging =
            |staging: &Staging| copy_tree(&core_dir, staging.directory()).unwrap();

        // 1. Cold blobs/: adopts companion into blobs/ and shares inode (nlink == 2).
        let staging_1 = root.stage_named("owner_2Fdedup-test", "v1").unwrap();
        copy_into_staging(&staging_1);
        let before_meta =
            fs::metadata(staging_1.directory().join("weights/tp1/rank-0.safetensors")).unwrap();
        assert_eq!(before_meta.nlink(), 1);
        assert!(root.deduplicate_staged_payloads(&staging_1).unwrap() >= 1);
        // Running collect() while staging_1 is still uncommitted must preserve the adopted blob.
        assert_eq!(root.collect().unwrap().objects, 0);
        let entry_1 = staging_1.commit().unwrap();
        // Running collect() after commit must preserve the committed entry's live blob.
        assert_eq!(root.collect().unwrap().objects, 0);
        let blob_path = root.path().join("blobs").join(weight_id.file_name());
        let blob_meta = fs::metadata(&blob_path).unwrap();
        let e1_meta =
            fs::metadata(entry_1.directory().join("weights/tp1/rank-0.safetensors")).unwrap();
        assert_eq!(e1_meta.nlink(), 2);
        assert_eq!((e1_meta.dev(), e1_meta.ino()), (blob_meta.dev(), blob_meta.ino()));

        // 2. Warm blobs/: replaces exclusive staged copy with hardlink to existing blob (nlink == 3).
        let staging_2 = root.stage_named("owner_2Fdedup-test", "v2").unwrap();
        copy_into_staging(&staging_2);
        assert!(root.deduplicate_staged_payloads(&staging_2).unwrap() >= 1);
        let entry_2 = staging_2.commit().unwrap();
        let e2_meta =
            fs::metadata(entry_2.directory().join("weights/tp1/rank-0.safetensors")).unwrap();
        assert_eq!(e2_meta.nlink(), 3);
        assert_eq!((e2_meta.dev(), e2_meta.ino()), (blob_meta.dev(), blob_meta.ino()));

        // 3. Hardlink-refusing filesystems (including EACCES/EOPNOTSUPP/ENOSYS) and ENOSPC fall
        // back cleanly without aborting publication.
        for (idx, raw_err) in [
            libc::EXDEV,
            libc::EPERM,
            libc::EACCES,
            libc::EMLINK,
            libc::EOPNOTSUPP,
            libc::ENOSYS,
            libc::ENOSPC,
        ]
        .into_iter()
        .enumerate()
        {
            let staging_fb = root
                .stage_named("owner_2Fdedup-test", &format!("v-fb-{idx}"))
                .unwrap();
            copy_into_staging(&staging_fb);
            let count = with_hardlink_hook(
                move |_, _| Err(io::Error::from_raw_os_error(raw_err)),
                || root.deduplicate_staged_payloads(&staging_fb),
            )
            .unwrap();
            assert_eq!(count, 0);
            let entry_fb = staging_fb.commit().unwrap();
            assert_eq!(
                fs::read(entry_fb.directory().join("weights/tp1/rank-0.safetensors")).unwrap(),
                fs::read(core_dir.join("weights/tp1/rank-0.safetensors")).unwrap()
            );
        }

        // 4. Corrupt blob in blobs/ + clean staged file: never link corrupt bytes; preserve clean.
        let mut blob_bytes = fs::read(&blob_path).unwrap();
        let last = blob_bytes.len() - 1;
        blob_bytes[last] ^= 0xFF;
        remove_file(&blob_path).unwrap();
        fs::write(&blob_path, &blob_bytes).unwrap();
        let corrupt_meta = fs::metadata(&blob_path).unwrap();
        let staging_3 = root.stage_named("owner_2Fdedup-test", "v3").unwrap();
        copy_into_staging(&staging_3);
        root.deduplicate_staged_payloads(&staging_3).unwrap();
        let entry_3 = staging_3.commit().unwrap();
        let e3_path = entry_3.directory().join("weights/tp1/rank-0.safetensors");
        let e3_meta = fs::metadata(&e3_path).unwrap();
        assert_ne!(
            (e3_meta.dev(), e3_meta.ino()),
            (corrupt_meta.dev(), corrupt_meta.ino()),
            "must never hardlink a corrupt blob"
        );
        assert_eq!(
            fs::read(&e3_path).unwrap(),
            fs::read(core_dir.join("weights/tp1/rank-0.safetensors")).unwrap(),
            "recovery entry must retain the clean verified bytes"
        );

        // 5. Corrupt blob in blobs/ + corrupt staged file must still fail closed.
        let staging_4 = root.stage_named("owner_2Fdedup-test", "v4").unwrap();
        copy_into_staging(&staging_4);
        let bad_staged = staging_4.directory().join("weights/tp1/rank-0.safetensors");
        let mut bad_bytes = fs::read(&bad_staged).unwrap();
        let bad_last = bad_bytes.len() - 1;
        bad_bytes[bad_last] ^= 0xFF;
        fs::write(&bad_staged, &bad_bytes).unwrap();
        assert!(
            root.deduplicate_staged_payloads(&staging_4).is_err(),
            "corrupted staged companion must fail closed even when blobs/ is also corrupt"
        );
        staging_4.abort();

        // 5b. Cold-blob hardlink refusals (including EACCES/EOPNOTSUPP/ENOSYS) and ENOSPC also
        // fall back cleanly.
        remove_file(&blob_path).unwrap();
        for (idx, raw_err) in [
            libc::EXDEV,
            libc::EPERM,
            libc::EACCES,
            libc::EMLINK,
            libc::EOPNOTSUPP,
            libc::ENOSYS,
            libc::ENOSPC,
        ]
        .into_iter()
        .enumerate()
        {
            let staging_cold_fb = root
                .stage_named("owner_2Fdedup-test", &format!("v-cold-fb-{idx}"))
                .unwrap();
            copy_into_staging(&staging_cold_fb);
            let count = with_hardlink_hook(
                move |_, _| Err(io::Error::from_raw_os_error(raw_err)),
                || root.deduplicate_staged_payloads(&staging_cold_fb),
            )
            .unwrap();
            assert_eq!(count, 0);
            let entry_cold_fb = staging_cold_fb.commit().unwrap();
            assert_eq!(
                fs::read(
                    entry_cold_fb
                        .directory()
                        .join("weights/tp1/rank-0.safetensors")
                )
                .unwrap(),
                fs::read(core_dir.join("weights/tp1/rank-0.safetensors")).unwrap()
            );
        }

        // 6. Corrupt staged file when blobs/ is absent must fail closed.
        let _ = remove_file(&blob_path);
        let staging_5 = root.stage_named("owner_2Fdedup-test", "v5").unwrap();
        copy_into_staging(&staging_5);
        let bad_staged_5 = staging_5.directory().join("weights/tp1/rank-0.safetensors");
        fs::write(&bad_staged_5, &bad_bytes).unwrap();
        assert!(
            root.deduplicate_staged_payloads(&staging_5).is_err(),
            "corrupted staged companion must fail closed when blobs/ is absent"
        );
        staging_5.abort();

        // 7. Blob lock errors must propagate directly instead of being misclassified as InvalidBlob
        // or silently returning Ok(0), both when the blob is absent and when it exists.
        let lock_path = root.lock_path("blobs", &weight_id.to_hex());
        let _ = fs::remove_file(&lock_path);
        fs::create_dir_all(&lock_path).unwrap();
        let staging_lock_absent = root
            .stage_named("owner_2Fdedup-test", "v-lock-absent")
            .unwrap();
        copy_into_staging(&staging_lock_absent);
        assert!(
            root.deduplicate_staged_payloads(&staging_lock_absent)
                .is_err(),
            "blob lock failure with absent blob must propagate instead of falling back as InvalidBlob"
        );
        staging_lock_absent.abort();
        fs::remove_dir(&lock_path).unwrap();

        // Re-populate blob cleanly, then obstruct its lock path again.
        let staging_repop = root
            .stage_named("owner_2Fdedup-test", "v-repop")
            .unwrap();
        copy_into_staging(&staging_repop);
        assert!(root.deduplicate_staged_payloads(&staging_repop).unwrap() >= 1);
        let _entry_repop = staging_repop.commit().unwrap();
        let _ = fs::remove_file(&lock_path);
        fs::create_dir_all(&lock_path).unwrap();
        let staging_lock_present = root
            .stage_named("owner_2Fdedup-test", "v-lock-present")
            .unwrap();
        copy_into_staging(&staging_lock_present);
        assert!(
            root.deduplicate_staged_payloads(&staging_lock_present)
                .is_err(),
            "blob lock failure with existing blob must propagate instead of falling back as InvalidBlob"
        );
        staging_lock_present.abort();
        fs::remove_dir(&lock_path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn deduplicate_staged_payloads_races_safely_with_concurrent_collect() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::atomic::AtomicBool;

        let temporary = Temporary::new();
        let root = temporary.root();
        let core_dir = temporary.0.join("src-core");
        publish_dedup_fixture(
            &temporary.0,
            &core_dir,
            &DedupFixtureSpec {
                key_seed: 32,
                core_id_byte: 8,
                model_id: "owner/dedup-gc",
                identity: "dedup-gc-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x6B,
                weight_len: 4096,
            },
        );

        let done = AtomicBool::new(false);
        let root_path = root.path().to_path_buf();
        std::thread::scope(|scope| {
            let gc = scope.spawn(|| {
                let gc_root = Root::open(&root_path).unwrap();
                while !done.load(Ordering::Relaxed) {
                    gc_root.collect().unwrap();
                }
            });
            let mut entries = Vec::new();
            for i in 0..8 {
                let staging = root
                    .stage_named("owner_2Fdedup-gc", &format!("v{i}"))
                    .unwrap();
                copy_tree(&core_dir, staging.directory()).unwrap();
                root.deduplicate_staged_payloads(&staging).unwrap();
                entries.push(staging.commit().unwrap());
            }
            done.store(true, Ordering::Relaxed);
            gc.join().unwrap();
            let first = fs::metadata(
                entries[0]
                    .directory()
                    .join("weights/tp1/rank-0.safetensors"),
            )
            .unwrap();
            assert!(first.nlink() >= 2);
            for entry in &entries[1..] {
                let meta =
                    fs::metadata(entry.directory().join("weights/tp1/rank-0.safetensors")).unwrap();
                assert_eq!((meta.dev(), meta.ino()), (first.dev(), first.ino()));
            }
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn deduplicate_staged_payloads_verified_skips_second_hash_on_cold_adoption_only() {
        use std::os::unix::fs::MetadataExt;

        let temporary = Temporary::new();
        let root = temporary.root();
        let key = ring::signature::Ed25519KeyPair::from_seed_unchecked(&[33u8; 32]).unwrap();
        let public_key: [u8; 32] = ring::signature::KeyPair::public_key(&key)
            .as_ref()
            .try_into()
            .unwrap();

        let make_core = |dir: &Path, weight_byte: u8| -> (PayloadId, PathBuf, u64) {
            let out = dir.join("out");
            let (weight_id, _) = publish_dedup_fixture(
                dir,
                &out,
                &DedupFixtureSpec {
                    key_seed: 33,
                    core_id_byte: weight_byte,
                    model_id: "owner/dedup-skip",
                    identity: "dedup-skip-sm120",
                    weight_rel: "weights/w.safetensors",
                    weight_byte,
                    weight_len: 8192,
                },
            );
            (weight_id, out, 8192)
        };

        let publisher = crate::runtime_core::Publisher {
            name: "dedup-skip".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let verify_staging = |dir: &Path| -> VerifiedStagedPayloads {
            let verified = crate::runtime_core::VerifiedCore::open(
                &dir.join("model.safetensors"),
                std::slice::from_ref(&publisher),
                None,
            )
            .unwrap();
            verified.verify_stored_data_with_evidence(None).unwrap()
        };

        // 1. Cold adoption WITH genuine VerifiedCore evidence skips the second payload hash.
        let (id_a, src_a, len_a) = make_core(&temporary.0.join("src-a"), 0x41);
        let staging_a = root.stage_named("owner_2Fdedup-skip", "v1").unwrap();
        copy_tree(&src_a, staging_a.directory()).unwrap();
        let staged_w_a = staging_a.directory().join("weights/w.safetensors");
        let evidence_a = verify_staging(staging_a.directory());
        let (dedup_a, reads_a) = crate::core::container::count_payload_reads(
            std::slice::from_ref(&staged_w_a),
            || root.deduplicate_staged_payloads_verified(&staging_a, &evidence_a).unwrap(),
        );
        assert!(dedup_a >= 1);
        assert_eq!(
            reads_a, 0,
            "cold adoption of genuinely pre-verified immutable inode must skip second payload hash"
        );
        let entry_a = staging_a.commit().unwrap();
        assert_eq!(
            fs::metadata(entry_a.directory().join("weights/w.safetensors"))
                .unwrap()
                .ino(),
            fs::metadata(root.path().join("blobs").join(id_a.file_name()))
                .unwrap()
                .ino()
        );

        // 2. Cold adoption WITHOUT verification evidence MUST still hash the payload bytes.
        let (id_b, src_b, len_b) = make_core(&temporary.0.join("src-b"), 0x42);
        let staging_b = root.stage_named("owner_2Fdedup-skip", "v2").unwrap();
        copy_tree(&src_b, staging_b.directory()).unwrap();
        let staged_w_b = staging_b.directory().join("weights/w.safetensors");
        let (dedup_b, reads_b) = crate::core::container::count_payload_reads(
            std::slice::from_ref(&staged_w_b),
            || root.deduplicate_staged_payloads(&staging_b).unwrap(),
        );
        assert!(dedup_b >= 1);
        assert_eq!(
            reads_b, len_b,
            "unverified cold adoption must hash the full payload bytes"
        );
        let _entry_b = staging_b.commit().unwrap();
        assert!(root.path().join("blobs").join(id_b.file_name()).is_file());

        // 3. Warm reuse (existing blobs/ file with a different inode) MUST still hash blobs/ even
        // when genuine VerifiedStagedPayloads is provided for the staged inode.
        let staging_a2 = root.stage_named("owner_2Fdedup-skip", "v3").unwrap();
        copy_tree(&src_a, staging_a2.directory()).unwrap();
        let evidence_a2 = verify_staging(staging_a2.directory());
        let blob_a = root.path().join("blobs").join(id_a.file_name());
        let (dedup_a2, reads_blob_a) = crate::core::container::count_payload_reads(
            std::slice::from_ref(&blob_a),
            || root.deduplicate_staged_payloads_verified(&staging_a2, &evidence_a2).unwrap(),
        );
        assert!(dedup_a2 >= 1);
        assert_eq!(
            reads_blob_a, len_a,
            "warm reuse of an existing blobs/ file must still hash the existing blob"
        );
        let _entry_a2 = staging_a2.commit().unwrap();

        // 4. Mutating a pre-verified file in place AND restoring BOTH the original mtime AND
        // read-only 0o444 permissions (same dev, ino, length, mtime, mode, nlink; only ctime
        // advances) MUST fall back to hashing and fail closed rather than publishing to blobs/.
        let (id_c, src_c, _len_c) = make_core(&temporary.0.join("src-c"), 0x43);
        let staging_c = root.stage_named("owner_2Fdedup-skip", "v4").unwrap();
        copy_tree(&src_c, staging_c.directory()).unwrap();
        let evidence_c = verify_staging(staging_c.directory());
        let staged_w_c = staging_c.directory().join("weights/w.safetensors");
        use std::os::unix::fs::PermissionsExt;
        let orig_mtime = fs::metadata(&staged_w_c).unwrap().modified().unwrap();
        // Ensure ctime advances past the coarse kernel clock tick.
        std::thread::sleep(std::time::Duration::from_millis(15));
        fs::set_permissions(&staged_w_c, fs::Permissions::from_mode(0o644)).unwrap();
        let mut raw_c = fs::read(&staged_w_c).unwrap();
        let last = raw_c.len() - 1;
        raw_c[last] ^= 0xFF;
        fs::write(&staged_w_c, &raw_c).unwrap();
        let f_c = OpenOptions::new().write(true).open(&staged_w_c).unwrap();
        f_c.set_modified(orig_mtime).unwrap();
        drop(f_c);
        fs::set_permissions(&staged_w_c, fs::Permissions::from_mode(0o444)).unwrap();
        assert!(
            root.deduplicate_staged_payloads_verified(&staging_c, &evidence_c)
                .is_err(),
            "in-place mutation with restored mtime and 0o444 mode must fail closed via ctime check"
        );
        assert!(
            !root.path().join("blobs").join(id_c.file_name()).exists(),
            "corrupted mutated payload must not be installed in blobs/"
        );
        staging_c.abort();
    }

    #[cfg(unix)]
    #[test]
    fn deduplicate_staged_payloads_temp_rename_never_breaks_concurrent_collect() {
        use std::sync::atomic::AtomicBool;

        let temporary = Temporary::new();
        let root = temporary.root();
        let core_dir = temporary.0.join("src-core");
        publish_dedup_fixture(
            &temporary.0,
            &core_dir,
            &DedupFixtureSpec {
                key_seed: 34,
                core_id_byte: 0x61,
                model_id: "owner/dedup-gc-rename",
                identity: "dedup-gc-rename-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x7D,
                weight_len: 4096,
            },
        );

        // Pre-populate blobs/ so every iteration exercises the LinkedTemp rename path.
        let seed = root.stage_named("owner_2Fdedup-gc-rename", "seed").unwrap();
        copy_tree(&core_dir, seed.directory()).unwrap();
        assert!(root.deduplicate_staged_payloads(&seed).unwrap() >= 1);
        let _seed_entry = seed.commit().unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let gc_stop = Arc::clone(&stop);
        let gc_path = root.path().to_path_buf();
        let gc_thread = std::thread::spawn(move || {
            let gc_root = Root::open(&gc_path).unwrap();
            let mut runs = 0usize;
            while !gc_stop.load(Ordering::Acquire) {
                gc_root
                    .collect()
                    .expect("concurrent collect() must never fail with NotFound during temp rename");
                runs += 1;
            }
            runs
        });

        let mut entries = Vec::new();
        for i in 0..24 {
            let staging = root
                .stage_named("owner_2Fdedup-gc-rename", &format!("v{i}"))
                .unwrap();
            copy_tree(&core_dir, staging.directory()).unwrap();
            assert!(root.deduplicate_staged_payloads(&staging).unwrap() >= 1);
            entries.push(staging.commit().unwrap());
        }
        drop(entries);
        stop.store(true, Ordering::Release);
        assert!(gc_thread.join().unwrap() > 0);
    }

    #[cfg(unix)]
    #[test]
    fn deduplicate_staged_payloads_rejects_corrupt_already_shared_same_inode() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let temporary = Temporary::new();
        let root = temporary.root();
        let core_dir = temporary.0.join("src-core");
        let (weight_id, _) = publish_dedup_fixture(
            &temporary.0,
            &core_dir,
            &DedupFixtureSpec {
                key_seed: 35,
                core_id_byte: 0x62,
                model_id: "owner/dedup-shared-corrupt",
                identity: "dedup-shared-corrupt-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x8E,
                weight_len: 4096,
            },
        );
        // Install blob once cleanly into blobs/.
        let seed = root
            .stage_named("owner_2Fdedup-shared-corrupt", "seed")
            .unwrap();
        copy_tree(&core_dir, seed.directory()).unwrap();
        assert!(root.deduplicate_staged_payloads(&seed).unwrap() >= 1);
        let _seed_entry = seed.commit().unwrap();

        // Construct a staging tree whose companion shares the exact same (dev, ino) as blobs/<id>.
        let staging = root
            .stage_named("owner_2Fdedup-shared-corrupt", "v2")
            .unwrap();
        copy_tree(&core_dir, staging.directory()).unwrap();
        let staged_weight = staging.directory().join("weights/tp1/rank-0.safetensors");
        let blob_path = root.path().join("blobs").join(weight_id.file_name());
        fs::remove_file(&staged_weight).unwrap();
        fs::hard_link(&blob_path, &staged_weight).unwrap();
        assert_eq!(
            (
                fs::metadata(&staged_weight).unwrap().dev(),
                fs::metadata(&staged_weight).unwrap().ino()
            ),
            (
                fs::metadata(&blob_path).unwrap().dev(),
                fs::metadata(&blob_path).unwrap().ino()
            )
        );

        // Corrupt a byte inside the verified tensor payload in-place (preserving dev and ino).
        let container = Container::open(&blob_path).unwrap();
        let tensor_offset = container.tensor(COMPANION_TENSOR).unwrap().offset() as usize;
        drop(container);
        fs::set_permissions(&blob_path, fs::Permissions::from_mode(0o644)).unwrap();
        let mut bytes = fs::read(&blob_path).unwrap();
        bytes[tensor_offset] ^= 0xFF;
        fs::write(&blob_path, &bytes).unwrap();
        fs::set_permissions(&blob_path, fs::Permissions::from_mode(0o444)).unwrap();

        let err1 = root
            .deduplicate_staged_payloads(&staging)
            .expect_err("same-inode already-shared blob with corrupted bytes must fail closed")
            .to_string();
        assert!(
            err1.contains("does not match its payload bytes"),
            "unexpected AlreadyShared error: {err1}"
        );
        let err2 = root
            .deduplicate_staged_payloads_verified(&staging, &VerifiedStagedPayloads::new())
            .expect_err("verified dedup must also reject corrupt same-inode already-shared blob")
            .to_string();
        assert!(
            err2.contains("does not match its payload bytes"),
            "unexpected verified AlreadyShared error: {err2}"
        );
    }

    #[test]
    fn deduplicate_staged_payloads_cold_fallback_handles_writable_tree() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let core_dir = temporary.0.join("src-core");
        publish_dedup_fixture(
            &temporary.0,
            &core_dir,
            &DedupFixtureSpec {
                key_seed: 36,
                core_id_byte: 0x63,
                model_id: "owner/dedup-cold-fallback",
                identity: "dedup-cold-fallback-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x9F,
                weight_len: 4096,
            },
        );
        let staging = root
            .stage_named("owner_2Fdedup-cold-fallback", "v1")
            .unwrap();
        copy_tree(&core_dir, staging.directory()).unwrap();
        let deduped = root
            .deduplicate_staged_payloads(&staging)
            .expect("cold dedup must succeed or fall back cleanly on every platform");
        #[cfg(target_os = "linux")]
        assert!(deduped >= 1);
        #[cfg(not(target_os = "linux"))]
        assert_eq!(deduped, 0);
        let entry = staging.commit().unwrap();
        assert!(
            entry
                .directory()
                .join("weights/tp1/rank-0.safetensors")
                .is_file()
        );
    }

    #[test]
    fn prestage_cached_companions_reuses_blobs_survives_corruption_and_handles_concurrent_collect() {
        #[cfg(unix)]
        use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
        use std::sync::atomic::AtomicBool;

        let temporary = Temporary::new();
        let root = temporary.root();
        let core_a = temporary.0.join("core-a");
        let (weight_id, _) = publish_dedup_fixture(
            &temporary.0,
            &core_a,
            &DedupFixtureSpec {
                key_seed: 41,
                core_id_byte: 0x71,
                model_id: "owner/prestage-test",
                identity: "prestage-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x3C,
                weight_len: 8192,
            },
        );
        // Core B has a distinct signed envelope (different core_id) but identical weight payload.
        let core_b = temporary.0.join("core-b");
        let (weight_id_b, _) = publish_dedup_fixture(
            &temporary.0,
            &core_b,
            &DedupFixtureSpec {
                key_seed: 41,
                core_id_byte: 0x72,
                model_id: "owner/prestage-test",
                identity: "prestage-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x3C,
                weight_len: 8192,
            },
        );
        assert_eq!(weight_id, weight_id_b);

        // Seed blobs/ by publishing core A.
        let seed_staging = root
            .stage_named("owner_2Fprestage-test", "seed-a")
            .unwrap();
        copy_tree(&core_a, seed_staging.directory()).unwrap();
        assert!(root.deduplicate_staged_payloads(&seed_staging).unwrap() >= 1);
        let seed_entry = seed_staging.commit().unwrap();
        let blob_path = root.path().join("blobs").join(weight_id.file_name());
        let blob_meta = fs::metadata(&blob_path).unwrap();
        let weight_size = blob_meta.len();
        let eligible = BTreeMap::from([(
            "weights/tp1/rank-0.safetensors".to_owned(),
            weight_size,
        )]);

        // 1. Pre-stage core B's primary only: prestage_cached_companions must hardlink the weight
        // blob directly from blobs/ with zero copy and matching (dev, ino).
        let staging_b = root.stage_named("owner_2Fprestage-test", "v-b").unwrap();
        staging_b
            .write_atomic("model.safetensors", |tmp| {
                fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                Ok(())
            })
            .unwrap();
        let prestaged = root
            .prestage_cached_companions(&staging_b, &eligible)
            .unwrap();
        assert!(prestaged.files.contains("weights/tp1/rank-0.safetensors"));
        let staged_weight = staging_b.directory().join("weights/tp1/rank-0.safetensors");
        let staged_meta = fs::metadata(&staged_weight).unwrap();
        assert_eq!(staged_meta.len(), blob_meta.len());
        #[cfg(unix)]
        {
            assert!(!prestaged.verified.is_empty());
            assert_eq!(
                (staged_meta.dev(), staged_meta.ino()),
                (blob_meta.dev(), blob_meta.ino())
            );
            assert!(staged_meta.nlink() >= 3);
        }
        let entry_b = staging_b.commit().unwrap();

        // 2. entries_matching_envelope resolves core A and core B strictly by envelope digest,
        // placing the selected default first.
        let meta_a =
            reader::Metadata::open(&seed_entry.directory().join("model.safetensors")).unwrap();
        let env_a = protection::sha256(&meta_a.envelope);
        let meta_b =
            reader::Metadata::open(&entry_b.directory().join("model.safetensors")).unwrap();
        let env_b = protection::sha256(&meta_b.envelope);
        assert_ne!(env_a, env_b);
        let matched_a = root
            .entries_matching_envelope("owner_2Fprestage-test", env_a)
            .unwrap();
        assert_eq!(matched_a.len(), 1);
        assert_eq!(matched_a[0].id(), seed_entry.id());
        let matched_b = root
            .entries_matching_envelope("owner_2Fprestage-test", env_b)
            .unwrap();
        assert_eq!(matched_b.len(), 1);
        assert_eq!(matched_b[0].id(), entry_b.id());
        drop(matched_a);
        drop(matched_b);
        drop(entry_b);
        drop(seed_entry);

        // 3. Hardlink refusal falls back cleanly without error or leftover temp files.
        #[cfg(unix)]
        for (idx, raw_err) in [
            libc::EXDEV,
            libc::EPERM,
            libc::EACCES,
            libc::EMLINK,
            libc::EOPNOTSUPP,
            libc::ENOSYS,
            libc::ENOSPC,
        ]
        .into_iter()
        .enumerate()
        {
            let staging_fb = root
                .stage_named("owner_2Fprestage-test", &format!("fb-{idx}"))
                .unwrap();
            staging_fb
                .write_atomic("model.safetensors", |tmp| {
                    fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                    Ok(())
                })
                .unwrap();
            let got = with_hardlink_hook(
                move |_, _| Err(io::Error::from_raw_os_error(raw_err)),
                || root.prestage_cached_companions(&staging_fb, &eligible),
            )
            .unwrap();
            assert!(got.files.is_empty());
            assert!(
                !staging_fb
                    .directory()
                    .join("weights/tp1/rank-0.safetensors")
                    .exists()
            );
            staging_fb.abort();
        }

        // 4. Corrupt same-length blob in blobs/ is rejected and skipped cleanly (no temp leaked).
        let orig_blob = fs::read(&blob_path).unwrap();
        let mut corrupt_blob = orig_blob.clone();
        let last = corrupt_blob.len() - 1;
        corrupt_blob[last] ^= 0xFF;
        remove_file(&blob_path).unwrap();
        fs::write(&blob_path, &corrupt_blob).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&blob_path, fs::Permissions::from_mode(0o444)).unwrap();

        let staging_corrupt = root
            .stage_named("owner_2Fprestage-test", "v-corrupt")
            .unwrap();
        staging_corrupt
            .write_atomic("model.safetensors", |tmp| {
                fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                Ok(())
            })
            .unwrap();
        let got_corrupt = root
            .prestage_cached_companions(&staging_corrupt, &eligible)
            .unwrap();
        assert!(
            got_corrupt.files.is_empty(),
            "corrupt blob must never be prestaged"
        );
        let weights_dir = staging_corrupt.directory().join("weights/tp1");
        if weights_dir.is_dir() {
            assert_eq!(
                fs::read_dir(&weights_dir).unwrap().count(),
                0,
                "rejected prestage temp file must be removed"
            );
        }
        staging_corrupt.abort();

        // 5. Partial / truncated blob in blobs/ is skipped cleanly.
        remove_file(&blob_path).unwrap();
        fs::write(&blob_path, &orig_blob[..orig_blob.len() / 2]).unwrap();
        let staging_partial = root
            .stage_named("owner_2Fprestage-test", "v-partial")
            .unwrap();
        staging_partial
            .write_atomic("model.safetensors", |tmp| {
                fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                Ok(())
            })
            .unwrap();
        assert!(
            root.prestage_cached_companions(&staging_partial, &eligible)
                .unwrap()
                .files
                .is_empty(),
            "partial blob must be skipped cleanly"
        );
        staging_partial.abort();

        // 6. Symlink in blobs/ is rejected cleanly (never followed).
        #[cfg(unix)]
        {
            let outside = temporary.0.join("outside-blob.safetensors");
            fs::write(&outside, &orig_blob).unwrap();
            remove_file(&blob_path).unwrap();
            symlink(&outside, &blob_path).unwrap();
            let staging_sym = root
                .stage_named("owner_2Fprestage-test", "v-symlink")
                .unwrap();
            staging_sym
                .write_atomic("model.safetensors", |tmp| {
                    fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                    Ok(())
                })
                .unwrap();
            assert!(
                root.prestage_cached_companions(&staging_sym, &eligible)
                    .unwrap()
                    .files
                    .is_empty(),
                "symlink in blobs/ must never be followed or prestaged"
            );
            staging_sym.abort();
        }

        // Restore valid blob and publish a live entry referencing its inode so Root::collect()
        // considers the blob reachable, then verify lock-error propagation.
        remove_file(&blob_path).unwrap();
        let live_seed = root
            .stage_named("owner_2Fprestage-test", "live-seed")
            .unwrap();
        copy_tree(&core_a, live_seed.directory()).unwrap();
        assert!(root.deduplicate_staged_payloads(&live_seed).unwrap() >= 1);
        let _live_seed_entry = live_seed.commit().unwrap();

        let lock_path = root.lock_path("blobs", &weight_id.to_hex());
        let _ = fs::remove_file(&lock_path);
        fs::create_dir_all(&lock_path).unwrap();
        let staging_lock_err = root
            .stage_named("owner_2Fprestage-test", "v-lock-err")
            .unwrap();
        staging_lock_err
            .write_atomic("model.safetensors", |tmp| {
                fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                Ok(())
            })
            .unwrap();
        assert!(
            root.prestage_cached_companions(&staging_lock_err, &eligible)
                .is_err(),
            "blob lock I/O error must propagate directly"
        );
        staging_lock_err.abort();
        fs::remove_dir(&lock_path).unwrap();

        // 7. Concurrent prestage + write_atomic + abort + Root::collect() must never fail with
        // NotFound or lose live blobs.
        let stop = Arc::new(AtomicBool::new(false));
        let gc_stop = Arc::clone(&stop);
        let gc_path = root.path().to_path_buf();
        let gc_thread = std::thread::spawn(move || {
            let gc_root = Root::open(&gc_path).unwrap();
            let mut runs = 0usize;
            while !gc_stop.load(Ordering::Acquire) {
                gc_root
                    .collect()
                    .expect("concurrent collect must never fail during prestage/write_atomic");
                runs += 1;
            }
            runs
        });
        for i in 0..20usize {
            let staging = root
                .stage_named("owner_2Fprestage-test", &format!("conc-{i}"))
                .unwrap();
            staging
                .write_atomic("model.safetensors", |tmp| {
                    fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                    Ok(())
                })
                .unwrap();
            let got = root
                .prestage_cached_companions(&staging, &eligible)
                .unwrap();
            assert!(got.files.contains("weights/tp1/rank-0.safetensors"));
            if i % 3 == 0 {
                // Exercise write_atomic error cleanup + staging.abort under concurrent GC.
                let err = staging.write_atomic("weights/fail.safetensors", |tmp| {
                    fs::write(tmp, b"partial-uncommitted").map_err(failure)?;
                    Err("injected write failure".into())
                });
                assert!(err.is_err());
                assert!(!staging.directory().join("weights/fail.safetensors").exists());
                staging.abort();
            } else {
                let _committed = staging.commit().unwrap();
            }
        }
        stop.store(true, Ordering::Release);
        assert!(gc_thread.join().unwrap() > 0);
    }

    #[test]
    fn prestage_cached_companions_handles_legacy_digest_blobs_and_rejects_corrupt_legacy_blob() {
        #[cfg(unix)]
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let temporary = Temporary::new();
        let root = temporary.root();
        let legacy_bytes = b"legacy container bytes for prestage check".repeat(128);
        let legacy_id = PayloadId::of(&legacy_bytes);
        let blob_name = legacy_id.file_name();
        let legacy_blob_path = root.path().join("blobs/legacy").join(&blob_name);
        fs::write(&legacy_blob_path, &legacy_bytes).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&legacy_blob_path, fs::Permissions::from_mode(0o444)).unwrap();

        let staging = root.stage_named("legacy-model", "v1").unwrap();
        staging
            .write_atomic("model.safetensors", |tmp| {
                // Non-payload primary triggers the legacy digest-named prestage path.
                fs::write(tmp, b"legacy-primary").map_err(failure)?;
                Ok(())
            })
            .unwrap();
        let eligible = BTreeMap::from([(blob_name.clone(), legacy_bytes.len() as u64)]);
        let prestaged = root
            .prestage_cached_companions(&staging, &eligible)
            .unwrap();
        assert!(prestaged.files.contains(&blob_name));
        let staged_meta = fs::metadata(staging.directory().join(&blob_name)).unwrap();
        let blob_meta = fs::metadata(&legacy_blob_path).unwrap();
        assert_eq!(staged_meta.len(), blob_meta.len());
        #[cfg(unix)]
        assert_eq!(
            (staged_meta.dev(), staged_meta.ino()),
            (blob_meta.dev(), blob_meta.ino())
        );
        staging.abort();

        // Corrupt legacy blob in blobs/legacy/ must be rejected and skipped cleanly.
        let mut corrupt = legacy_bytes.clone();
        corrupt[0] ^= 0xFF;
        remove_file(&legacy_blob_path).unwrap();
        fs::write(&legacy_blob_path, &corrupt).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&legacy_blob_path, fs::Permissions::from_mode(0o444)).unwrap();

        let staging_bad = root.stage_named("legacy-model", "v2").unwrap();
        staging_bad
            .write_atomic("model.safetensors", |tmp| {
                fs::write(tmp, b"legacy-primary").map_err(failure)?;
                Ok(())
            })
            .unwrap();
        let got = root
            .prestage_cached_companions(&staging_bad, &eligible)
            .unwrap();
        assert!(
            got.files.is_empty(),
            "corrupt legacy blob must not be prestaged"
        );
        assert!(!staging_bad.directory().join(&blob_name).exists());
        staging_bad.abort();
    }

    #[test]
    fn entries_matching_envelope_handles_legacy_zero_and_default_ordering() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/legacy-custom");
        let expected_envelope =
            crate::runtime_core::legacy_envelope_digest(&fixture.join("model.safetensors"))
                .unwrap();
        assert_ne!(expected_envelope, [0u8; 32]);

        // Import two legacy entries with no sources/ records at all.
        let entry1 = root
            .import_legacy(&fixture.join("model.safetensors"), "legacy-env-model", "v1")
            .unwrap();
        let entry2 = root
            .import_legacy(&fixture.join("model.safetensors"), "legacy-env-model", "v2")
            .unwrap();

        // Corrupt unrelated record in sources/ must NOT break entries_matching_envelope.
        let corrupt_source = root
            .path()
            .join("sources")
            .join(PayloadId::of(b"unrelated-corrupt-selector").to_string());
        fs::write(&corrupt_source, b"{not-valid-json").unwrap();

        // Zero-envelope guard returns empty cleanly.
        assert!(
            root.entries_matching_envelope("legacy-env-model", [0u8; 32])
                .unwrap()
                .is_empty()
        );
        // Mismatched envelope returns empty cleanly.
        let mut wrong_env = expected_envelope;
        wrong_env[0] ^= 0xFF;
        assert!(
            root.entries_matching_envelope("legacy-env-model", wrong_env)
                .unwrap()
                .is_empty()
        );

        // Select v2 as default and verify default-first ordering across both legacy entries.
        root.publish_entry(&entry2).unwrap();
        let matched = root
            .entries_matching_envelope("legacy-env-model", expected_envelope)
            .unwrap();
        assert_eq!(matched.len(), 2);
        assert_eq!(matched[0].id(), entry2.id());
        assert_eq!(matched[1].id(), entry1.id());
        drop(matched);

        // Malformed sibling directory under models/<model-key>/ and corrupt refs/<model-key>
        // must be skipped cleanly without failing entries_matching_envelope.
        fs::create_dir_all(root.path().join("models/legacy-env-model/.malformed sibling")).unwrap();
        fs::write(root.path().join("refs/legacy-env-model"), b"").unwrap();
        let resilient = root
            .entries_matching_envelope("legacy-env-model", expected_envelope)
            .unwrap();
        assert_eq!(resilient.len(), 2);
        drop(resilient);
        drop(entry2);
        drop(entry1);
    }

    #[test]
    fn prestage_single_pass_evidence_carries_forward_and_fails_closed_on_tamper() {
        let temporary = Temporary::new();
        let root = temporary.root();
        let core_a = temporary.0.join("sp-core-a");
        let (weight_id, pub_key) = publish_dedup_fixture(
            &temporary.0,
            &core_a,
            &DedupFixtureSpec {
                key_seed: 47,
                core_id_byte: 0x81,
                model_id: "owner/single-pass-test",
                identity: "single-pass-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x5A,
                weight_len: 8192,
            },
        );
        let core_b = temporary.0.join("sp-core-b");
        let (weight_id_b, _) = publish_dedup_fixture(
            &temporary.0,
            &core_b,
            &DedupFixtureSpec {
                key_seed: 47,
                core_id_byte: 0x82,
                model_id: "owner/single-pass-test",
                identity: "single-pass-sm120",
                weight_rel: "weights/tp1/rank-0.safetensors",
                weight_byte: 0x5A,
                weight_len: 8192,
            },
        );
        assert_eq!(weight_id, weight_id_b);
        let publisher = crate::runtime_core::Publisher {
            name: "single-pass".into(),
            namespace: "local-development".into(),
            public_key: pub_key,
            development: true,
        };

        // Seed blobs/ by publishing core A.
        let seed_staging = root
            .stage_named("owner_2Fsingle-pass-test", "seed")
            .unwrap();
        copy_tree(&core_a, seed_staging.directory()).unwrap();
        assert!(root.deduplicate_staged_payloads(&seed_staging).unwrap() >= 1);
        let _seed_entry = seed_staging.commit().unwrap();
        let blob_path = root.path().join("blobs").join(weight_id.file_name());
        let weight_size = fs::metadata(&blob_path).unwrap().len();
        let eligible = BTreeMap::from([(
            "weights/tp1/rank-0.safetensors".to_owned(),
            weight_size,
        )]);

        // Stage core B primary and pre-stage companion from blobs/.
        let staging_b = root.stage_named("owner_2Fsingle-pass-test", "v-b").unwrap();
        staging_b
            .write_atomic("model.safetensors", |tmp| {
                fs::copy(core_b.join("model.safetensors"), tmp).map_err(failure)?;
                Ok(())
            })
            .unwrap();
        let prestaged = root
            .prestage_cached_companions(&staging_b, &eligible)
            .unwrap();
        assert!(prestaged.files.contains("weights/tp1/rank-0.safetensors"));

        // Materialize any remaining non-prestaged companions (e.g., executables) just like
        // receive_rank_into_staging transfers uncached companions after pre-staging.
        for entry in fs::read_dir(&core_b).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            if name == "model.safetensors" || name == "weights" {
                continue;
            }
            let src_path = entry.path();
            let dst_path = staging_b.directory().join(&name);
            if src_path.is_dir() {
                copy_tree(&src_path, &dst_path).unwrap();
            } else if src_path.is_file() {
                fs::copy(&src_path, &dst_path).unwrap();
            }
        }

        let verified = crate::runtime_core::VerifiedCore::open_tensor_parallel(
            &staging_b.directory().join("model.safetensors"),
            std::slice::from_ref(&publisher),
            1,
            Some(0),
        )
        .unwrap();

        let staged_weight = staging_b.directory().join("weights/tp1/rank-0.safetensors");
        let file = File::open(&staged_weight).unwrap();
        let container = Container::open(&staged_weight).unwrap();
        let (slice, length) = canonical_companion_slice(&container).unwrap();

        // Without preverified evidence, nlink >= 2 pre-staged companions emit no evidence
        // (even though newly staged nlink == 1 companions like executables do).
        let without_pre = verified.verify_stored_data_with_evidence(None).unwrap();
        assert!(
            without_pre
                .matches_immutable_file(weight_id, &file, slice.offset(), length)
                .is_none(),
            "without prestage evidence, nlink >= 2 companion must not have evidence"
        );

        // With preverified evidence from prestage_cached_companions, Pass 2 skips re-hashing
        // and carries immutable evidence forward to Pass 3 deduplication.
        let with_pre = verified
            .verify_stored_data_with_preverified(None, &prestaged.verified)
            .unwrap();
        #[cfg(unix)]
        {
            assert!(
                !prestaged.verified.is_empty(),
                "prestage must emit immutable inode evidence on Unix"
            );
            assert_eq!(
                with_pre.len(),
                without_pre.len() + prestaged.verified.len(),
                "verify_stored_data_with_preverified must carry immutable prestage evidence forward alongside nlink == 1 companions"
            );
            // Making the companion writable invalidates immutable evidence so it is never trusted.
            use std::os::unix::fs::PermissionsExt;
            assert!(
                with_pre
                    .matches_immutable_file(weight_id, &file, slice.offset(), length)
                    .is_some()
            );
            fs::set_permissions(&staged_weight, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(
                with_pre
                    .matches_immutable_file(weight_id, &file, slice.offset(), length)
                    .is_none(),
                "writable inode must never match immutable preverified evidence"
            );
            // Even if a record had the exact writable inode's ctime, writable mode bits must be rejected.
            let mut writable_rec = VerifiedStagedPayloads::new();
            let wmeta = file.metadata().unwrap();
            use std::os::unix::fs::MetadataExt;
            writable_rec.record(
                weight_id,
                wmeta.dev(),
                wmeta.ino(),
                slice.offset(),
                length,
                wmeta.len(),
                wmeta.mtime(),
                wmeta.mtime_nsec(),
                wmeta.ctime(),
                wmeta.ctime_nsec(),
            );
            assert!(
                writable_rec
                    .matches_immutable_file(weight_id, &file, slice.offset(), length)
                    .is_none(),
                "matches_immutable_file must reject writable files even when timestamps match"
            );
            // Restore read-only before deduplication; ctime changed so matches_immutable_file
            // stays None (fail-closed) and dedup still succeeds by hashing the valid bytes.
            fs::set_permissions(&staged_weight, fs::Permissions::from_mode(0o444)).unwrap();
            assert!(
                with_pre
                    .matches_immutable_file(weight_id, &file, slice.offset(), length)
                    .is_none(),
                "chmod ctime bump must invalidate stale immutable evidence"
            );
        }
        assert!(
            root.deduplicate_staged_payloads_verified(&staging_b, &with_pre)
                .unwrap()
                >= 1
        );
        let _entry_b = staging_b.commit().unwrap();
    }

    #[test]
    fn stage_allocates_unique_non_reused_directories_and_tokens() {
        let temporary = Temporary::new();
        let root = temporary.root();

        let t1 = token();
        let t2 = token();
        assert_ne!(t1, t2);
        // Non-PID entropy segment (16 hex chars) is included between pid and seq.
        assert_eq!(t1.split('-').count(), 3, "unexpected token format: {t1}");

        let s1 = root.stage_named("unique-model", "v1").unwrap();
        let s2 = root.stage_named("unique-model", "v2").unwrap();
        assert_ne!(s1.directory(), s2.directory());
        assert_eq!(fs::read_dir(s1.directory()).unwrap().count(), 0);
        assert_eq!(fs::read_dir(s2.directory()).unwrap().count(), 0);

        let p1 = staged_temp_path(&s1.directory().join("model.safetensors"), "stage").unwrap();
        let p2 = staged_temp_path(&s1.directory().join("model.safetensors"), "stage").unwrap();
        assert_ne!(p1, p2);
        s1.abort();
        s2.abort();
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    fn scratch() -> (std::path::PathBuf, Root) {
        let path = std::env::temp_dir().join(format!("helios-cache-select-{}", token()));
        let _ = fs::remove_dir_all(&path);
        let root = Root::open(&path).unwrap();
        (path, root)
    }

    fn publish_dir(root: &Root, model: &str, entry: &str) {
        fs::create_dir_all(root.path().join("models").join(model).join(entry)).unwrap();
    }

    #[test]
    fn selection_and_removal_respect_the_default() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        publish_dir(&root, "model", "v2");
        root.publish("model", "v1").unwrap();
        assert_eq!(root.ref_entry("model").unwrap().as_deref(), Some("v1"));
        assert!(root.remove("model", "v1", false).is_err());
        root.publish("model", "v2").unwrap();
        root.remove("model", "v1", false).unwrap();
        assert!(root.remove("model", "v2", false).is_err());
        root.remove("model", "v2", true).unwrap();
        assert_eq!(root.ref_entry("model").unwrap(), None);
        assert!(root.versions("model").unwrap().is_empty());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    #[cfg(unix)]
    fn failed_default_clear_keeps_the_selected_entry() {
        use std::os::unix::fs::PermissionsExt;

        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        root.publish("model", "v1").unwrap();
        let entry_dir = root.path().join("models/model/v1");
        let refs = root.path().join("refs");
        let restore = fs::metadata(&refs).unwrap().permissions();
        fs::set_permissions(&refs, fs::Permissions::from_mode(0o555)).unwrap();

        // The ref cannot be cleared, so nothing may be deleted.
        let error = root.remove("model", "v1", true).unwrap_err();
        assert!(!error.to_string().is_empty());
        assert!(entry_dir.is_dir(), "entry vanished before its default cleared");
        assert_eq!(root.ref_entry("model").unwrap().as_deref(), Some("v1"));

        fs::set_permissions(&refs, restore).unwrap();
        root.remove("model", "v1", true).unwrap();
        assert!(!entry_dir.exists());
        assert_eq!(root.ref_entry("model").unwrap(), None);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn leased_selected_entry_keeps_its_default() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        root.publish("model", "v1").unwrap();
        let entry = root.entry("model", "v1").unwrap();
        let error = root.remove("model", "v1", true).unwrap_err();
        assert!(error.to_string().contains("leased"), "{error}");
        assert_eq!(root.ref_entry("model").unwrap().as_deref(), Some("v1"));
        assert!(root.path().join("models/model/v1").is_dir());
        drop(entry);
        root.remove("model", "v1", true).unwrap();
        assert_eq!(root.ref_entry("model").unwrap(), None);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn leases_block_removal_and_are_reported() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        let entry = root.entry("model", "v1").unwrap();
        assert!(root.is_leased("model", "v1").unwrap());
        assert!(root.remove("model", "v1", true).is_err());
        drop(entry);
        assert!(!root.is_leased("model", "v1").unwrap());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn source_refs_report_resolved_metadata_without_leasing_or_existence() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        {
            let entry = root.entry("model", "v1").unwrap();
            root.publish_source_ref("repo@gb202-tp1-202610170923", "commit-1", &entry, [9; 32])
                .unwrap();
        }
        let reference = root
            .read_source_ref("repo@gb202-tp1-202610170923")
            .unwrap()
            .unwrap();
        assert_eq!(reference.revision(), "commit-1");
        assert_eq!(reference.model(), "model");
        assert_eq!(reference.entry(), "v1");
        assert_eq!(reference.expected_envelope(), Some([9; 32]));
        // The resolved commit stays readable after the entry is evicted, and reading it leases
        // nothing.
        fs::remove_dir_all(root.path().join("models/model/v1")).unwrap();
        let evicted = root.read_source_ref("repo@gb202-tp2-202610170923").unwrap();
        assert!(evicted.is_none());
        let still = root
            .read_source_ref("repo@gb202-tp1-202610170923")
            .unwrap()
            .unwrap();
        assert_eq!(still.revision(), "commit-1");
        assert!(
            root.resolve_source_ref("repo@gb202-tp1-202610170923")
                .unwrap()
                .is_none()
        );
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn source_refs_read_legacy_records_as_unbound_and_validate_versioned_digests() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "entry");
        let entry = root.entry("model", "entry").unwrap();
        let selector = "repository/revision/filename";
        let path = path
            .join("sources")
            .join(PayloadId::of(selector.as_bytes()).to_string());
        fs::write(
            &path,
            serde_json::to_vec(&(selector, "commit", "model", "entry")).unwrap(),
        )
        .unwrap();
        let legacy = root.read_source_ref(selector).unwrap().unwrap();
        assert_eq!(legacy.expected_envelope(), None);

        root.publish_source_ref(selector, "commit", &entry, [3; 32])
            .unwrap();
        let bound = root.read_source_ref(selector).unwrap().unwrap();
        assert_eq!(bound.expected_envelope(), Some([3; 32]));
        let record: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(record["version"], 2);
        assert_eq!(
            record["envelope_sha256"],
            PayloadId::from_bytes([3; 32]).to_hex()
        );

        let mut unsupported = record.clone();
        unsupported["version"] = serde_json::json!(3);
        fs::write(&path, serde_json::to_vec(&unsupported).unwrap()).unwrap();
        assert!(root.read_source_ref(selector).is_err());

        let mut malformed = record;
        malformed["envelope_sha256"] = serde_json::json!("not-a-digest");
        fs::write(&path, serde_json::to_vec(&malformed).unwrap()).unwrap();
        assert!(root.read_source_ref(selector).is_err());
        drop(entry);
        let _ = fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn capture_payload_accepts_a_caller_thread_reader() {
        // An Rc-backed reader is not Send: streaming hashes on the caller's thread.
        let directory = std::env::temp_dir().join(format!("flare-cache-rc-reader-{}", token()));
        let _ = fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let root = Root::open(&directory).unwrap();
        let bytes: Vec<u8> = (0..65536u32).map(|value| value as u8).collect();
        let expected = PayloadId::of(&bytes);
        let shared = std::rc::Rc::new(bytes);
        let reader_state = std::rc::Rc::clone(&shared);
        struct RcReader(std::rc::Rc<Vec<u8>>, usize);
        impl std::io::Read for RcReader {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                let remaining = self.0.len() - self.1;
                let count = remaining.min(output.len());
                output[..count].copy_from_slice(&self.0[self.1..self.1 + count]);
                self.1 += count;
                Ok(count)
            }
        }
        let object = root
            .capture_payload(reader_state.len() as u64, RcReader(reader_state, 0))
            .unwrap();
        assert_eq!(object.id(), expected);
        assert_eq!(object.length(), shared.len() as u64);
        let _ = std::fs::remove_dir_all(&directory);
        drop(shared);
    }

    #[test]
    fn named_staging_reserves_ids_and_commits_without_deadlock() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "candidate");
        let first = root.stage_named("model", "candidate").unwrap();
        assert_eq!(first.entry, "candidate-2");
        // A simultaneous reservation must choose a different id while the first is live.
        let second = root.stage_named("model", "candidate").unwrap();
        assert_eq!(second.entry, "candidate-3");
        // Committing must hand the held exclusive reservation to the entry as a shared lease on
        // the same descriptor; a fresh descriptor would block forever.
        let first = first.commit().unwrap();
        assert_eq!(first.id(), "candidate-2");
        assert!(root.is_leased("model", "candidate-2").unwrap());
        let second = second.commit().unwrap();
        assert_eq!(second.id(), "candidate-3");
        drop(first);
        drop(second);
        assert!(!root.is_leased("model", "candidate-2").unwrap());
        root.remove("model", "candidate-3", false).unwrap();
        assert_eq!(
            root.versions("model").unwrap(),
            vec!["candidate".to_string(), "candidate-2".to_string()]
        );
        // An aborted reservation releases its name.
        let aborted = root.stage_named("model", "candidate").unwrap();
        assert_eq!(aborted.entry, "candidate-3");
        aborted.abort();
        let reused = root.stage_named("model", "candidate").unwrap();
        assert_eq!(reused.entry, "candidate-3");
        drop(reused);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn model_keys_decode_back_to_their_identity() {
        for identity in [
            "owner/model",
            "model",
            "a/b@C",
            // A literal escape-looking identity must not decode as an escape.
            "a_2Fb",
            "a_5F2Fb",
            "a--b",
            // Non-ASCII identities survive because bytes are reassembled as UTF-8.
            "模型/阶段",
            "mødel/naïve-ä",
            "emoji/🚀-flash",
        ] {
            let key = model_key(identity).unwrap();
            assert!(
                key.is_ascii(),
                "escaped key must stay filesystem-safe: {key:?}"
            );
            assert_eq!(
                model_identity(&key).unwrap(),
                identity,
                "roundtrip {identity:?}"
            );
        }
        // Malformed escapes, undecodable bytes, and non-canonical keys are rejected.
        assert!(model_identity("owner_model").is_err());
        assert!(model_identity("_2").is_err());
        assert!(model_identity("_4").is_err());
        assert!(model_identity("_ZZ").is_err());
        assert!(
            model_identity("_ff").is_err(),
            "lowercase escape is not canonical"
        );
        assert!(
            model_identity("_80").is_err(),
            "invalid UTF-8 byte is rejected"
        );
        assert!(
            model_identity("_C3").is_err(),
            "truncated UTF-8 sequence is rejected"
        );
    }

    fn copy_tree(source: &Path, target: &Path) {
        fs::create_dir_all(target).unwrap();
        for entry in fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let destination = target.join(entry.file_name());
            if entry.metadata().unwrap().is_dir() {
                copy_tree(&entry.path(), &destination);
            } else {
                fs::copy(entry.path(), destination).unwrap();
            }
        }
    }

    #[test]
    fn summary_counts_rank_payloads_and_marks_deployments_ready() {
        use crate::core::export::{
            self, Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };
        use crate::core::schema::wire as pwire;
        use crate::core::{PayloadId, schema};
        use ring::signature::KeyPair;

        let (path, root) = scratch();
        let work = path.join("work");
        fs::create_dir_all(&work).unwrap();
        let weight = b"rank scoped weight bytes".to_vec();
        let cubin = b"fake cubin".to_vec();
        let graph = b"fake graph".to_vec();
        let weight_path = work.join("w.prepared");
        fs::write(&weight_path, &weight).unwrap();
        let cubin_path = work.join("k.plain");
        fs::write(&cubin_path, &cubin).unwrap();
        let graph_path = work.join("g.plain");
        fs::write(&graph_path, &graph).unwrap();
        let id = PayloadId::of(&weight);
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = ring::signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let rank = pwire::RankBody {
            rank: 0,
            deployment_id: "gb202-tp1".into(),
            context: Some(crate::runtime_core::wire::Context::default()),
            allocations: vec![pwire::Allocation {
                name: "device-0".into(),
                nbytes: weight.len() as u64,
                alignment: 256,
                address: Some(0x1000),
                memory: 0,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![pwire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: weight.len() as u64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            modules: vec![pwire::Module {
                name: "kernel".into(),
                cubin: 0,
                globals: vec![],
            }],
            functions: vec![pwire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            graphs: vec![pwire::Graph {
                name: "decode".into(),
                flags: 0,
                resource: 1,
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            ..Default::default()
        };
        let request = PublishRequest {
            core: pwire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: [9; 32].to_vec(),
                model_identity: "owner/model".into(),
                hardware_identity: "gb202".into(),
                publisher: Some(pwire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/model".into(),
                    development: false,
                    license_name: "Example".into(),
                    license_link: String::new(),
                    ranks: 0,
                }),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: pwire::DeploymentBody {
                    deployment_id: "gb202-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(crate::runtime_core::wire::ServingContract {
                        model_contract: Some(crate::runtime_core::wire::ModelContract::default()),
                        pages: 8,
                        state_rows: 2,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                payloads: vec![],
                ranks: vec![PublishRank {
                    body: rank,
                    payloads: vec![PublishPayload {
                        role: pwire::PayloadRole::Weights,
                        relative: "weights/rank-0/weight.safetensors".into(),
                        source: export::pin_file(&weight_path, weight.len() as u64)
                            .unwrap()
                            .into(),
                        id,
                        tensor: None,
                    }],
                    resources: vec![
                        PublishResource {
                            kind: pwire::ExecutableKind::Cubin,
                            path: cubin_path,
                            nbytes: cubin.len() as u64,
                        },
                        PublishResource {
                            kind: pwire::ExecutableKind::Graph,
                            path: graph_path,
                            nbytes: graph.len() as u64,
                        },
                    ],
                }],
            }],
            core_id: [9; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        let published = work.join("core");
        fs::create_dir_all(&published).unwrap();
        export::publish(&request, &key, Destination::Directory(&published)).unwrap();
        let key = model_key("owner/model").unwrap();
        let staging = root.stage_named(&key, "gb202-tp1-202610170923").unwrap();
        copy_tree(&published, staging.directory());
        let entry = staging.commit().unwrap();
        let summary = root.summarize_entry(&entry).unwrap();
        assert_eq!(summary.form, "payload");
        assert_eq!(summary.model_identity, "owner/model");
        assert_eq!(summary.deployments.len(), 1);
        assert!(summary.deployments[0].ready);
        assert_eq!(summary.deployments[0].pages, Some(8));
        // Rank payloads (weight + graph) and the deployment payload count toward logical bytes.
        assert!(summary.payloads >= 2, "payloads: {}", summary.payloads);
        assert!(summary.logical_bytes >= weight.len() as u64);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn removing_a_missing_entry_is_an_error_and_keeps_the_default() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        root.publish("model", "v1").unwrap();
        assert!(root.remove("model", "absent", false).is_err());
        assert!(root.remove("model", "absent", true).is_err());
        assert_eq!(root.ref_entry("model").unwrap().as_deref(), Some("v1"));
        assert_eq!(root.versions("model").unwrap(), vec!["v1".to_string()]);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn collection_never_evicts_published_entries() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        root.publish("model", "v1").unwrap();
        let collected = root.collect().unwrap();
        assert_eq!(collected.objects, 0);
        assert!(root.path().join("models/model/v1").is_dir());
        assert!(root.entry("model", "v1").is_ok());
        assert_eq!(root.ref_entry("model").unwrap().as_deref(), Some("v1"));
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn entry_for_path_leases_only_contained_entries() {
        let (path, root) = scratch();
        publish_dir(&root, "model", "v1");
        fs::write(root.path().join("models/model/v1/model.safetensors"), b"x").unwrap();
        let primary = root.path().join("models/model/v1/model.safetensors");
        let entry = root.entry_for_path(&primary).unwrap().unwrap();
        assert_eq!(entry.id(), "v1");
        drop(entry);
        assert!(
            root.entry_for_path(&root.path().join("models/model"))
                .unwrap()
                .is_none()
        );
        let outside = path.join("outside.safetensors");
        fs::write(&outside, b"x").unwrap();
        assert!(root.entry_for_path(&outside).unwrap().is_none());
        assert!(
            root.entry_for_path(
                &root
                    .path()
                    .join("models/../models/model/v1/model.safetensors")
            )
            .unwrap()
            .is_some()
        );
        // A symlink inside an entry cannot alias a path outside the managed tree.
        #[cfg(unix)]
        let outside_dir = path.join("elsewhere");
        #[cfg(unix)]
        {
            fs::create_dir_all(&outside_dir).unwrap();
            fs::write(outside_dir.join("model.safetensors"), b"x").unwrap();
            std::os::unix::fs::symlink(&outside_dir, root.path().join("models/model/v1/link"))
                .unwrap();
            assert!(
                root.entry_for_path(&root.path().join("models/model/v1/link/model.safetensors"))
                    .unwrap()
                    .is_none()
            );
        }
        // The lease taken through the path blocks removal until it is dropped.
        let leased = root.entry_for_path(&primary).unwrap().unwrap();
        assert!(
            root.remove("model", "v1", true).is_err(),
            "leased entry must not be removable"
        );
        drop(leased);
        root.remove("model", "v1", true).unwrap();
        assert!(root.entry_for_path(&primary).unwrap().is_none());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn legacy_import_normalizes_a_custom_primary_basename() {
        let (path, root) = scratch();
        let source = path.join("source");
        fs::create_dir_all(&source).unwrap();
        let companion: Vec<u8> = vec![0x5a; 4096];
        let companion_name = "b".repeat(64) + ".safetensors";
        fs::write(source.join(&companion_name), &companion).unwrap();
        let layout = format!(
            "{{\"version\":1,\"files\":{{\"\":[[{}, \"{companion_name}\"]]}}}}",
            companion.len()
        );
        let header = format!(
            "{{\"__metadata__\":{{\"format\":\"flare-snapshot\"}},\"flare.payload\":{{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}},\"flare.metadata\":{{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}},\"flare.layout\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[4,{}]}}}}",
            layout.len(),
            4 + layout.len()
        );
        let mut bytes = header.into_bytes();
        while (8 + bytes.len()) % 4096 != 0 {
            bytes.push(b' ');
        }
        let mut primary = (bytes.len() as u64).to_le_bytes().to_vec();
        primary.extend_from_slice(&bytes);
        primary.extend_from_slice(&[0u8; 4]);
        primary.extend_from_slice(layout.as_bytes());
        let custom = source.join("custom-name.safetensors");
        fs::write(&custom, &primary).unwrap();
        let entry = root
            .import_legacy(&custom, "legacy-model", "entry")
            .unwrap();
        assert!(entry.directory().join("model.safetensors").is_file());
        assert!(!entry.directory().join("custom-name.safetensors").exists());
        assert!(entry.directory().join(&companion_name).is_file());
        assert_eq!(fs::read(custom).unwrap(), primary, "source stays intact");
        assert_eq!(
            root.primary(&entry).unwrap(),
            entry.directory().join("model.safetensors")
        );
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn signed_legacy_custom_primary_imports_and_summarizes() {
        let (path, root) = scratch();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/legacy-custom");
        let source = path.join("source");
        fs::create_dir_all(&source).unwrap();
        for entry in fs::read_dir(&fixture).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            let name = if name == "model.safetensors" {
                "custom-name.safetensors".into()
            } else {
                name
            };
            fs::copy(entry.path(), source.join(name)).unwrap();
        }
        let entry = root
            .import_legacy(
                &source.join("custom-name.safetensors"),
                "legacy-model",
                "entry",
            )
            .unwrap();
        assert!(entry.directory().join("model.safetensors").is_file());
        assert!(!entry.directory().join("custom-name.safetensors").exists());
        assert_eq!(
            root.primary(&entry).unwrap(),
            entry.directory().join("model.safetensors")
        );
        let summary = root.summarize_entry(&entry).unwrap();
        assert_eq!(summary.form, "legacy");
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn primary_falls_back_to_one_unique_signed_container_and_rejects_ambiguity() {
        let (path, root) = scratch();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/legacy-custom/model.safetensors");
        let bytes = fs::read(&fixture).unwrap();
        let staging = root.stage_named("model", "custom").unwrap();
        fs::write(staging.directory().join("custom-name.safetensors"), &bytes).unwrap();
        let entry = staging.commit().unwrap();
        assert_eq!(
            root.primary(&entry).unwrap(),
            entry.directory().join("custom-name.safetensors")
        );
        // A second signed container makes discovery ambiguous rather than picking one.
        fs::write(entry.directory().join("other.safetensors"), &bytes).unwrap();
        assert!(root.primary(&entry).is_err(), "ambiguous primaries must be rejected");
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn capture_streaming_payload_handles_miss_hit_empty_corruption_and_error() {
        let (path, root) = scratch();

        // Zero-length stream produces no blob and leaves no staging files.
        let empty = root.capture_streaming_payload(|_| Ok(())).unwrap();
        assert!(empty.is_none());

        // Cold miss writes once, computes SHA-256, backfills the 4,096-byte header, and publishes.
        let body: Vec<u8> = (0usize..(131_072 + 17))
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        let expected_id = PayloadId::of(&body);
        let (first, first_len) = root
            .capture_streaming_payload(|writer| {
                for chunk in body.chunks(4096) {
                    writer.write_all(chunk)?;
                }
                Ok(())
            })
            .unwrap()
            .expect("non-empty payload must publish");
        assert_eq!(first.id(), expected_id);
        assert_eq!(first_len, body.len() as u64);
        assert_eq!(first.length(), body.len() as u64);
        let mut stored = vec![0u8; body.len()];
        first.slice().read_at(0, &mut stored).unwrap();
        assert_eq!(stored, body);
        #[cfg(unix)]
        let first_inode = {
            use std::os::unix::fs::MetadataExt;
            fs::metadata(first.path()).unwrap().ino()
        };

        // verified_payload returns the installed object on exact match, None on miss, and errors on mismatch.
        assert!(root
            .verified_payload(PayloadId::of(b"absent"), 6)
            .unwrap()
            .is_none());
        let verified = root
            .verified_payload(expected_id, body.len() as u64)
            .unwrap()
            .expect("installed blob must verify");
        assert_eq!(verified.id(), expected_id);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::metadata(verified.path()).unwrap().ino(), first_inode);
        }
        assert!(root
            .verified_payload(expected_id, body.len() as u64 - 1)
            .is_err());

        // Warm hit returns the existing immutable inode without replacing it.
        let (second, second_len) = root
            .capture_streaming_payload(|writer| writer.write_all(&body))
            .unwrap()
            .expect("hit must return existing object");
        assert_eq!(second.id(), expected_id);
        assert_eq!(second_len, body.len() as u64);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::metadata(second.path()).unwrap().ino(), first_inode);
        }

        // Callback error cleans up the temporary file and does not publish.
        let err = match root.capture_streaming_payload(|writer| {
            writer.write_all(b"partial")?;
            Err("simulated capture failure".into())
        }) {
            Err(error) => error,
            Ok(_) => panic!("expected callback failure"),
        };
        assert!(err.to_string().contains("simulated capture failure"));
        assert!(root
            .payload(PayloadId::of(b"partial"))
            .unwrap()
            .is_none());

        // Corrupted installed blob is rejected by both verified_payload and capture_streaming_payload.
        let blob_path = first.path().to_path_buf();
        drop((first, verified, second));
        let mut perms = fs::metadata(&blob_path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        fs::set_permissions(&blob_path, perms).unwrap();
        let mut raw = fs::read(&blob_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&blob_path, &raw).unwrap();
        assert!(root
            .verified_payload(expected_id, body.len() as u64)
            .is_err());
        assert!(root
            .capture_streaming_payload(|writer| writer.write_all(&body))
            .is_err());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn collect_reclaims_unleased_orbit_staging_and_preserves_leased() {
        let path = std::env::temp_dir().join(format!(
            "flare-cache-orbit-staging-gc-{}",
            TRANSACTION.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        let root = Root::open(&path).unwrap();
        let orbit_cores = path.join("staging/orbit/cores");
        let orbit_blobs = path.join("staging/orbit/blobs");
        fs::create_dir_all(orbit_cores.join("abandoned-1")).unwrap();
        fs::create_dir_all(orbit_cores.join("active-2")).unwrap();
        fs::create_dir_all(&orbit_blobs).unwrap();

        let abandoned_file = orbit_cores.join("abandoned-1/data.safetensors");
        let active_file = orbit_cores.join("active-2/data.safetensors");
        fs::write(&abandoned_file, b"abandoned payload").unwrap();
        fs::write(&active_file, b"active payload").unwrap();
        let abandoned_blob = orbit_blobs.join("abandoned.safetensors");
        let active_blob = orbit_blobs.join("active.safetensors");
        fs::hard_link(&abandoned_file, &abandoned_blob).unwrap();
        fs::hard_link(&active_file, &active_blob).unwrap();

        let _active_lock = Lock::shared(orbit_cores.join(".locks/active-2")).unwrap();
        let collected = root.collect().unwrap();
        assert_eq!(collected.staging, 1);
        assert_eq!(collected.objects, 1);
        assert!(!orbit_cores.join("abandoned-1").exists());
        assert!(!abandoned_blob.exists());
        assert!(orbit_cores.join("active-2").is_dir());
        assert!(active_blob.is_file());

        drop(_active_lock);
        let collected = root.collect().unwrap();
        assert_eq!(collected.staging, 1);
        assert_eq!(collected.objects, 1);
        assert!(!orbit_cores.join("active-2").exists());
        assert!(!active_blob.exists());
        let _ = fs::remove_dir_all(path);
    }

    #[cfg(unix)]
    #[test]
    fn lock_drop_releases_flock_even_with_duplicate_descriptor() {
        let path = std::env::temp_dir().join(format!(
            "flare-cache-lock-drop-{}",
            TRANSACTION.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        let lock_file = path.join("entry.lock");
        let lock = Lock::exclusive(&lock_file).unwrap();
        // Simulate a concurrent `fork()` inheriting the open file description before `execve`.
        let inherited = lock.0.try_clone().unwrap();
        assert!(Lock::try_exclusive(&lock_file).unwrap().is_none());
        drop(lock);
        let reacquired = Lock::try_exclusive(&lock_file).unwrap();
        assert!(
            reacquired.is_some(),
            "dropping Lock must unlock the open file description even while an inherited descriptor remains open"
        );
        drop(reacquired);
        drop(inherited);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn try_entry_skips_missing_and_exclusively_locked_entries() {
        let path = std::env::temp_dir().join(format!(
            "flare-cache-try-entry-{}",
            TRANSACTION.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        let root = Root::open(&path).unwrap();
        assert!(root.try_entry("model-a", "v1").unwrap().is_none());

        publish_dir(&root, "model-a", "v1");
        let leased = root.try_entry("model-a", "v1").unwrap();
        assert!(leased.is_some());
        drop(leased);

        let exclusive = Lock::exclusive(root.entry_lock("model-a", "v1")).unwrap();
        assert!(
            root.try_entry("model-a", "v1").unwrap().is_none(),
            "try_entry must return Ok(None) without blocking while an exclusive lock is held"
        );
        drop(exclusive);

        assert!(root.try_entry("model-a", "v1").unwrap().is_some());
        let _ = fs::remove_dir_all(path);
    }
}
