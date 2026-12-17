/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Keyless conversion between the packed file and directory canonical forms.
//!
//! Conversion copies signed metadata, frontend assets, preserved legacy
//! primary tensors, and payload bytes exactly; only the unsigned
//! `flare.locations` tensor is re-encoded. It checks body commitments,
//! validates the descriptor closure and hashes every located payload against
//! its signed identity. Signatures and compressed executables are preserved
//! byte-for-byte but are not authenticated here: publisher trust belongs to
//! `protection::verify`, which callers run before or after conversion.

#[cfg(any(unix, test))]
use std::fs::File;
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    sync::Arc,
};

use prost::Message;

#[cfg(feature = "frontend")]
mod edit;
#[cfg(feature = "frontend")]
pub use edit::{EditRequest, edit};

use super::{
    PayloadId,
    container::{self, COMPANION_TENSOR, Reporting, Source, Writer},
    invalid, protection,
    reader::{self, Metadata},
    schema::{self, Catalog, wire},
};
use crate::{Result, runtime_core::wire as runtime, startup::StartupProgress};

/// Container form of a payload-format core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Packed,
    Directory,
}

/// Classifies a payload-format core without choosing a deployment.
///
/// Returns `None` for a core that is not in the payload format, so callers
/// can dispatch legacy conversion instead of treating it as corrupt.
pub fn form(source: &Path) -> Result<Option<Form>> {
    let path = if source.is_dir() {
        source.join("model.safetensors")
    } else {
        source.to_path_buf()
    };
    let container = match container::Container::open(&path) {
        Ok(container) => container,
        Err(_) => return Ok(None),
    };
    if container.format() != container::PAYLOAD_FORMAT {
        return Ok(None);
    }
    // Directory form is selected by the argument or by any external payload
    // location. A packed primary keeps every payload inside itself. This lets
    // callers pass either the core directory or its model.safetensors.
    let metadata = Metadata::open(source)?;
    Ok(Some(if directory_form(source, &metadata) {
        Form::Directory
    } else {
        Form::Packed
    }))
}

fn directory_form(source: &Path, metadata: &Metadata) -> bool {
    source.is_dir()
        || metadata
            .locations
            .locations
            .iter()
            .any(|location| !location.file.is_empty())
}

/// Rewrites a directory core as one packed container.
pub fn pack(source: &Path, output: &Path) -> Result<()> {
    pack_selected(source, output, None)
}

/// Choose a unique canonical companion path.
fn unique_companion_path(
    file: &str,
    tensor: &str,
    identity: PayloadId,
    used: &mut BTreeSet<String>,
) -> Result<String> {
    let candidate = crate::core::container::normalized_payload_companion(file, tensor, identity);
    if candidate != "model.safetensors"
        && container::validate_relative_path(&candidate).is_ok()
        && !container::path_conflicts(&candidate, used)
    {
        used.insert(candidate.clone());
        return Ok(candidate);
    }
    let fallback = format!("packed/{}.safetensors", identity.to_hex());
    if !container::path_conflicts(&fallback, used) {
        used.insert(fallback.clone());
        return Ok(fallback);
    }
    Err(invalid(format!(
        "cannot assign a unique companion path to payload {identity}"
    )))
}

fn packed_tensor_for(
    file: &str,
    tensor: &str,
    identity: PayloadId,
    used_paths: &mut BTreeSet<String>,
    reserved: &BTreeSet<String>,
) -> Result<String> {
    let relative = crate::core::container::normalized_payload_companion(file, tensor, identity);
    let candidate = container::packed_tensor_name(&relative).ok();
    let candidate = candidate.filter(|name| {
        !reserved.contains(name)
            && !name.starts_with("flare.")
            && !name.starts_with("frontend.")
    });
    if let Some(candidate) = candidate {
        if !used_paths.contains(&candidate) {
            return Ok(candidate);
        }
    }
    for suffix in 0u32.. {
        let fallback = if suffix == 0 {
            format!("packed.{}", identity.to_hex())
        } else {
            format!("packed.{}.{suffix}", identity.to_hex())
        };
        if !reserved.contains(&fallback) && !used_paths.contains(&fallback) {
            return Ok(fallback);
        }
    }
    unreachable!("unbounded packed tensor suffix search")
}

/// Packs only the closure of the selected deployments.
///
/// `selected` is `None` for every advertised deployment, or deployment indexes
/// for a ready cache entry holding a subset. Unselected payloads may be absent;
/// signed bodies and locations for them are preserved when present.
pub fn pack_selected(source: &Path, output: &Path, selected: Option<&[usize]>) -> Result<()> {
    pack_with(source, output, selected, &StartupProgress::silent())
}

/// Packs the selected deployments, reporting verification, writing, and publication phases.
pub fn pack_with(
    source: &Path,
    output: &Path,
    selected: Option<&[usize]>,
    progress: &StartupProgress,
) -> Result<()> {
    let phase = progress.phase("Verify core", None);
    let verified = Verified::open(source, selected)?;
    if !directory_form(source, &verified.metadata) {
        return Err(invalid("core is already in packed form"));
    }
    let payloads = verified.payload_files()?;
    // No signature is authenticated here; conversion validates structure, commitment
    // digests, and payload closure. Authentication belongs to `protection::verify`, which
    // the loader runs, and the next phase hashes the stored payload bytes once.
    phase.finish("metadata and commitments");
    verify_stored_data(&payloads, progress)?;

    let mut locations = Vec::with_capacity(verified.locations.locations.len());
    let mut packed = Vec::new();
    let mut names = BTreeSet::new();
    let reserved: BTreeSet<String> = verified
        .metadata
        .primary()
        .tensor_names()
        .map(str::to_owned)
        .collect();
    for location in &verified.locations.locations {
        if location.file.is_empty() {
            let mut embedded = location.clone();
            embedded.external_repository_id = 0;
            locations.push(embedded);
            continue;
        }
        let identity = PayloadId::from_bytes(
            location
                .payload_id
                .as_slice()
                .try_into()
                .map_err(|_| invalid("payload id must be 32 bytes"))?,
        );
        let name =
            packed_tensor_for(&location.file, &location.tensor, identity, &mut names, &reserved)?;
        if !names.insert(name.clone()) {
            return Err(invalid("two companions map to one packed tensor name"));
        }
        packed.push((name.clone(), location.payload_id.clone()));
        locations.push(wire::PayloadLocation {
            payload_id: location.payload_id.clone(),
            file: String::new(),
            tensor: name,
            external_repository_id: 0,
        });
    }
    let rewritten = wire::LocationSet {
        version: schema::FORMAT_VERSION,
        locations,
        available_deployments: verified.locations.available_deployments.clone(),
        external_repositories: vec![],
    };
    schema::validate_locations(&rewritten)?;

    if output.exists() {
        return Err(invalid(format!("destination exists: {}", output.display())));
    }
    let staging = unique_staging(output, "pack")?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staging)
        .map_err(|e| invalid(format!("create packed core: {e}")))?;
    let guard = TempFile::new(&staging);
    let locations = rewritten.encode_to_vec();
    let primary: Vec<&str> = verified
        .metadata
        .primary()
        .tensor_names()
        .filter(|name| *name != reader::LOCATIONS && !name.starts_with(container::ALIGNMENT_PREFIX))
        .collect();
    // The phase counts every byte the writer emits, and the expected total is
    // the same measure: the container planner sizes the header length field,
    // the padded header, and the alignment padding it inserts, plus the tensor
    // payloads themselves.
    let mut tensors: Vec<(String, u64, Source)> = Vec::new();
    for name in primary {
        let slice = verified.metadata.primary().tensor(name)?;
        tensors.push((name.to_owned(), slice.len(), Source::Slice(slice)));
    }
    tensors.push((
        reader::LOCATIONS.to_owned(),
        locations.len() as u64,
        Source::Bytes(locations),
    ));
    for (name, id) in packed {
        let slice = payloads.get(&id)?.clone();
        tensors.push((name, slice.len(), Source::Slice(slice)));
    }
    let names: Vec<(String, u64)> = tensors
        .iter()
        .map(|(name, len, _)| (name.clone(), *len))
        .collect();
    let total = container::written_size(verified.metadata.primary().format(), &names)?;
    let phase = progress.phase("Write packed core", Some(total));
    let written = Cell::new(0u64);
    let mut writer = Writer::new(
        Reporting::new(file, |bytes| {
            written.set(written.get() + bytes);
            phase.advance_bytes(bytes);
        }),
        verified.metadata.primary().format(),
    )?;
    for (name, len, source) in tensors {
        writer.add(&name, len, source)?;
    }
    writer.finish()?;
    phase.finish(format!("{} bytes written", written.get()));
    let phase = progress.phase("Publish packed core", None);
    publish_staged_file(&staging, output)?;
    guard.keep();
    phase.finish(output.display().to_string());
    Ok(())
}

fn add_bytes(total: u64, bytes: u64) -> Result<u64> {
    total
        .checked_add(bytes)
        .ok_or_else(|| invalid("core byte count overflow"))
}

/// Hashes every stored payload as one phase whose detail counts the bytes read.
fn verify_stored_data(payloads: &reader::PayloadFiles, progress: &StartupProgress) -> Result<()> {
    let total = payloads
        .iter()
        .try_fold(0u64, |total, (_, slice)| add_bytes(total, slice.len()))?;
    let phase = progress.phase("Verify stored data", Some(total));
    payloads.verify_with_progress(&|bytes| {
        phase.advance_bytes(bytes);
        phase.check_cancelled()
    })?;
    phase.finish(format!("{total} source bytes verified"));
    Ok(())
}

/// Rewrites a packed core as a directory with deterministic companions.
pub fn unpack(source: &Path, output: &Path) -> Result<()> {
    unpack_selected(source, output, None)
}

/// Unpacks only the closure of the selected deployments.
pub fn unpack_selected(source: &Path, output: &Path, selected: Option<&[usize]>) -> Result<()> {
    unpack_with(source, output, selected, &StartupProgress::silent())
}

/// Unpacks the selected deployments, reporting verification, writing, and publication phases.
pub fn unpack_with(
    source: &Path,
    output: &Path,
    selected: Option<&[usize]>,
    progress: &StartupProgress,
) -> Result<()> {
    let phase = progress.phase("Verify core", None);
    let verified = Verified::open(source, selected)?;
    if directory_form(source, &verified.metadata) {
        return Err(invalid("core is already in directory form"));
    }
    let payloads = verified.payload_files()?;
    // No signature is authenticated here; conversion validates structure, commitment
    // digests, and payload closure. Authentication belongs to `protection::verify`, which
    // the loader runs, and the next phase hashes the stored payload bytes once.
    phase.finish("metadata and commitments");
    verify_stored_data(&payloads, progress)?;

    let mut locations = Vec::with_capacity(verified.locations.locations.len());
    let mut companions = Vec::new();
    let mut paths = BTreeSet::from(["model.safetensors".to_owned()]);
    for location in &verified.locations.locations {
        if location.file.is_empty() && primary_payload(&location.tensor) {
            let mut embedded = location.clone();
            embedded.external_repository_id = 0;
            locations.push(embedded);
            continue;
        }
        let identity = PayloadId::from_bytes(
            location
                .payload_id
                .as_slice()
                .try_into()
                .map_err(|_| invalid("payload id must be 32 bytes"))?,
        );
        let relative = unique_companion_path(
            &location.file,
            &location.tensor,
            identity,
            &mut paths,
        )?;
        companions.push((
            location.tensor.clone(),
            relative.clone(),
            payloads.get(&location.payload_id)?.clone(),
        ));
        locations.push(wire::PayloadLocation {
            payload_id: location.payload_id.clone(),
            file: relative,
            tensor: COMPANION_TENSOR.into(),
            external_repository_id: 0,
        });
    }
    let rewritten = wire::LocationSet {
        version: schema::FORMAT_VERSION,
        locations,
        available_deployments: verified.locations.available_deployments.clone(),
        external_repositories: vec![],
    };
    schema::validate_locations(&rewritten)?;

    if output.exists() {
        return Err(invalid(format!("destination exists: {}", output.display())));
    }
    let staging = unique_staging(output, "unpack")?;
    fs::create_dir(&staging).map_err(|e| invalid(format!("create core staging: {e}")))?;
    let result = (|| {
        let locations = rewritten.encode_to_vec();
        let primary_names: Vec<&str> = verified
            .metadata
            .primary()
            .tensor_names()
            .filter(|name| *name != reader::LOCATIONS && primary_payload(name))
            .collect();
        let mut primary_tensors: Vec<(String, u64, Source)> = primary_names
            .iter()
            .map(|name| {
                let slice = verified.metadata.primary().tensor(name)?;
                Ok(((*name).to_owned(), slice.len(), Source::Slice(slice)))
            })
            .collect::<Result<_>>()?;
        primary_tensors.push((
            reader::LOCATIONS.to_owned(),
            locations.len() as u64,
            Source::Bytes(locations),
        ));
        // The phase counts every byte written to disk, and the expected total is
        // the same measure: each companion stores a padded one-tensor container,
        // and the primary stores its tensors and the locations in one container.
        let mut total = 0u64;
        for (_, _, slice) in &companions {
            total = add_bytes(total, container::companion_written_size(slice.len())?)?;
        }
        let primary_layout: Vec<(String, u64)> = primary_tensors
            .iter()
            .map(|(name, len, _)| (name.clone(), *len))
            .collect();
        total = add_bytes(
            total,
            container::written_size(verified.metadata.primary().format(), &primary_layout)?,
        )?;
        let phase = progress.phase("Write core companions", Some(total));
        let written = Cell::new(0u64);
        for (_tensor, relative, slice) in &companions {
            container::write_payload_companion_with(&staging, relative, slice, &mut |bytes| {
                written.set(written.get() + bytes);
                phase.advance_bytes(bytes);
            })?;
        }
        let primary = staging.join("model.safetensors");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&primary)
            .map_err(|e| invalid(format!("create core primary: {e}")))?;
        let mut writer = Writer::new(
            Reporting::new(file, |bytes| {
                written.set(written.get() + bytes);
                phase.advance_bytes(bytes);
            }),
            verified.metadata.primary().format(),
        )?;
        for (name, len, source) in primary_tensors {
            writer.add(&name, len, source)?;
        }
        writer.finish()?;
        phase.finish(format!("{} bytes written", written.get()));
        let phase = progress.phase("Publish core directory", None);
        container::sync_file(&primary)
            .map_err(|e| invalid(format!("sync core primary: {e}")))?;
        // Companion entries must be durable before the directory becomes visible,
        // and an existing destination is never replaced.
        crate::core::cache::synchronize(&staging)?;
        crate::core::cache::rename_noreplace(&staging, output).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                invalid(format!("destination exists: {}", output.display()))
            } else {
                invalid(format!("publish core directory: {e}"))
            }
        })?;
        sync_parent(output)?;
        phase.finish(output.display().to_string());
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

fn primary_payload(tensor: &str) -> bool {
    tensor.starts_with("flare.") || tensor.starts_with("frontend.")
}

struct Verified {
    metadata: Metadata,
    catalog: Catalog,
    locations: wire::LocationSet,
    ranks: Vec<wire::RankBody>,
}

impl Verified {
    fn open(source: &Path, selected: Option<&[usize]>) -> Result<Self> {
        let wanted = |index: usize| selected.is_none_or(|values| values.contains(&index));
        let metadata = Metadata::open(source)?;
        let envelope = protection::envelope(&metadata.envelope)?;
        let core = wire::CoreBody::decode(envelope.core_body.as_slice())
            .map_err(|e| invalid(format!("invalid core body: {e}")))?;
        let mut catalog = schema::validate_core(&core)?;

        if let Some(values) = selected {
            for index in values {
                if *index >= core.deployments.len() {
                    return Err(invalid("selected deployment is outside the core"));
                }
            }
        }
        let body_store = metadata.body_store();
        let mut scope = Catalog::new();
        scope.insert_all(&core.payloads)?;
        let mut deployments: BTreeMap<u32, wire::DeploymentBody> = BTreeMap::new();
        for signed in &envelope.deployments {
            let commitment = core
                .deployments
                .get(signed.index as usize)
                .ok_or_else(|| invalid("deployment body index is out of range"))?;
            let raw = protection::read_deployment_body(signed, Some(body_store.as_ref()))?;
            let body = wire::DeploymentBody::decode(raw.as_ref())
                .map_err(|e| invalid(format!("invalid deployment body: {e}")))?;
            if body.deployment_id != commitment.deployment_id {
                return Err(invalid("deployment body disagrees with its commitment"));
            }
            if protection::sha256(&raw).as_slice() != commitment.body_digest {
                return Err(invalid("deployment body differs from its commitment"));
            }
            schema::validate_deployment(&core, &body, &mut catalog)?;
            if wanted(signed.index as usize) {
                scope.insert_all(&body.payloads)?;
            }
            if deployments.insert(signed.index, body).is_some() {
                return Err(invalid("duplicate deployment body"));
            }
        }
        if deployments.len() != core.deployments.len() {
            return Err(invalid("core is missing a deployment body"));
        }

        // Rank bodies are commitment-checked and contribute payload descriptors;
        // full execution validation belongs to the native loader.
        let mut covered: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        let mut selected_ranks: Vec<wire::RankBody> = Vec::new();
        let mut selected_rank_nbytes = 0u64;
        let mut consumers: BTreeSet<Vec<u8>> = BTreeSet::new();
        for asset in &core.assets {
            if let Some(use_) = &asset.payload
                && let Some(slice) = &use_.slice
            {
                consumers.insert(slice.payload_id.clone());
            }
        }
        for (index, deployment) in &deployments {
            if wanted(*index as usize)
                && let Some(engram) = &deployment.engram
            {
                for id in engram_payload_ids(engram) {
                    consumers.insert(id);
                }
            }
        }
        for signed in &envelope.ranks {
            let deployment = deployments
                .get(&signed.deployment)
                .ok_or_else(|| invalid("rank body names an absent deployment"))?;
            let raw = protection::read_rank_body(signed, Some(body_store.as_ref()))?;
            let body = wire::RankBody::decode(raw.as_ref())
                .map_err(|e| invalid(format!("invalid rank body: {e}")))?;
            if body.deployment_id != deployment.deployment_id || body.rank != signed.rank {
                return Err(invalid(
                    "rank body identity differs from its envelope record",
                ));
            }
            let rank_count = if deployment.tensor_parallel == 0 {
                deployment.ranks.len() as u32
            } else {
                deployment.tensor_parallel
            };
            if body.rank >= rank_count {
                return Err(invalid("rank id is outside its deployment"));
            }
            let commitment = deployment
                .ranks
                .iter()
                .find(|commitment| commitment.rank == signed.rank)
                .ok_or_else(|| invalid("rank body has no signed commitment"))?;
            if protection::sha256(&raw).as_slice() != commitment.body_digest {
                return Err(invalid("rank body differs from its commitment"));
            }
            if !covered
                .entry(signed.deployment)
                .or_default()
                .insert(signed.rank)
            {
                return Err(invalid("duplicate rank body"));
            }
            catalog.insert_all(&body.payloads)?;
            if wanted(signed.deployment as usize) {
                let rank_nbytes =
                    super::prepared_weights::reconstructed_rank_nbytes(&body, raw.len())?;
                selected_rank_nbytes = selected_rank_nbytes
                    .checked_add(rank_nbytes)
                    .ok_or_else(|| invalid("selected rank metadata length overflow"))?;
                if selected_rank_nbytes > schema::MAX_SELECTED_RANK_METADATA {
                    return Err(invalid("selected reconstructed rank metadata exceeds its limit"));
                }
                selected_ranks.push(body.clone());
                scope.insert_all(&body.payloads)?;
                rank_consumers(&body, &mut consumers);
            }
        }
        for (index, deployment) in &deployments {
            if !wanted(*index as usize) {
                continue;
            }
            let covered = covered.get(index).cloned().unwrap_or_default();
            if covered.len() != deployment.ranks.len()
                || deployment
                    .ranks
                    .iter()
                    .any(|commitment| !covered.contains(&commitment.rank))
            {
                return Err(invalid("deployment is missing a rank body"));
            }
        }

        let needed = consumers;
        let located: BTreeSet<Vec<u8>> = metadata
            .locations
            .locations
            .iter()
            .map(|location| location.payload_id.clone())
            .collect();
        for id in &needed {
            if !located.contains(id) {
                return Err(invalid("signed payload has no location"));
            }
        }
        let retained_locations: Vec<wire::PayloadLocation> = metadata
            .locations
            .locations
            .iter()
            .filter(|location| needed.contains(&location.payload_id))
            .cloned()
            .collect();
        let external_repositories = if selected.is_some() {
            let referenced: BTreeSet<u32> = retained_locations
                .iter()
                .filter_map(|location| {
                    (location.external_repository_id != 0)
                        .then_some(location.external_repository_id)
                })
                .collect();
            metadata
                .locations
                .external_repositories
                .iter()
                .filter(|hint| referenced.contains(&hint.id))
                .cloned()
                .collect()
        } else {
            metadata.locations.external_repositories.clone()
        };
        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: retained_locations,
            available_deployments: if selected.is_some() {
                deployments
                    .iter()
                    .filter(|(index, _)| wanted(**index as usize))
                    .map(|(_, body)| body.deployment_id.clone())
                    .collect()
            } else {
                metadata.locations.available_deployments.clone()
            },
            external_repositories,
        };
        Ok(Self {
            metadata,
            catalog,
            locations,
            ranks: selected_ranks,
        })
    }

    /// Opens every located payload without hashing its bytes; `PayloadFiles::verify`
    /// hashes them against their signed identities.
    fn payload_files(&self) -> Result<reader::PayloadFiles> {
        let ids: Vec<&[u8]> = self
            .locations
            .locations
            .iter()
            .map(|location| location.payload_id.as_slice())
            .collect();
        self.metadata.payloads(&self.catalog, ids)
    }
}

fn rank_consumers(body: &wire::RankBody, out: &mut BTreeSet<Vec<u8>>) {
    body.visit_payload_uses(|use_| {
        if let Some(slice) = use_.slice() {
            out.insert(slice.payload_id.clone());
        }
    });
}

/// One prepared owner's bytes, as a contiguous payload range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerSource {
    pub payload: PayloadId,
    pub offset: u64,
    pub nbytes: u64,
}

/// One bounded initializer mapping of a prepared owner's allocation bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerSegment {
    pub owner_offset: u64,
    pub payload: PayloadId,
    pub offset: u64,
    pub nbytes: u64,
}

/// One prepared weight view of a rank, with the declared packing and sources
/// needed to decide whether another deployment may share its bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedOwner {
    pub name: String,
    pub group: String,
    pub allocation: String,
    pub allocation_offset: u64,
    pub nbytes: u64,
    pub element_bytes: u32,
    pub shape: Vec<u64>,
    pub stride: Vec<u64>,
    pub packing: Option<wire::PackingParameters>,
    /// Declared statistic domain of any quantization the owner carries.
    pub statistics_domain: String,
    pub padding: Vec<wire::WeightPadding>,
    pub sources: Vec<wire::WeightSource>,
    pub source: Option<OwnerSource>,
    /// Sorted allocation-to-payload mappings for owners split across initializers.
    pub segments: Vec<OwnerSegment>,
}

/// Owners and payload slices of one rank of one prepared deployment.
#[derive(Clone)]
pub struct PreparedRank {
    pub rank: u32,
    pub owners: Vec<PreparedOwner>,
    pub payloads: BTreeMap<PayloadId, container::Slice>,
}

/// Reads and verifies one authenticated deployment's prepared weight owners and payload slices.
pub fn prepared_ranks(
    source: &Path,
    authenticated: &protection::VerifiedCore,
) -> Result<Vec<PreparedRank>> {
    let protection::Selection::Deployment {
        deployment,
        rank: None,
    } = authenticated.selection()
    else {
        return Err(invalid(
            "prepared weight owners require an authenticated complete deployment",
        ));
    };
    let verified = Verified::open(source, Some(&[deployment]))?;
    if !authenticated.matches_envelope(&verified.metadata.envelope) {
        return Err(invalid(
            "prepared weight source differs from its authenticated metadata",
        ));
    }
    let files = verified.payload_files()?;
    files.verify()?;
    prepared_rank_owners(authenticated.ranks(), files)
}

fn prepared_rank_owners(bodies: &[wire::RankBody], files: reader::PayloadFiles) -> Result<Vec<PreparedRank>> {
    let mut payloads = BTreeMap::new();
    for (id, slice) in files.iter() {
        payloads.insert(
            PayloadId::from_bytes(
                id.try_into()
                    .map_err(|_| invalid("payload id must be 32 bytes"))?,
            ),
            slice.clone(),
        );
    }
    let mut ranks = Vec::with_capacity(bodies.len());
    for body in bodies {
        let mut mappings: BTreeMap<String, Vec<(u64, u64, PayloadId, u64)>> = BTreeMap::new();
        for initializer in &body.initializers {
            let Some(slice) = initializer.source.as_ref().and_then(|use_| use_.slice.as_ref()) else {
                continue;
            };
            let Ok(payload) = slice.payload_id.as_slice().try_into().map(PayloadId::from_bytes) else {
                continue;
            };
            let Some(end) = initializer.destination_offset.checked_add(slice.nbytes) else {
                continue;
            };
            mappings
                .entry(initializer.allocation.clone())
                .or_default()
                .push((
                    initializer.destination_offset,
                    end,
                    payload,
                    slice.offset,
                ));
        }
        for entries in mappings.values_mut() {
            entries.sort_by_key(|entry| entry.0);
        }
        let mut owners = Vec::new();
        if let Some(catalog) = super::prepared_weights::catalog(body)? {
            for view in &catalog.views {
                let allocation = body
                    .allocations
                    .get(view.allocation as usize)
                    .map(|allocation| allocation.name.as_str())
                    .unwrap_or_default();
                let segments = mapped_owner_segments(view, mappings.get(allocation).map(Vec::as_slice));
                owners.push(PreparedOwner {
                    name: view.name.clone(),
                    group: view.group.clone(),
                    allocation: body
                        .allocations
                        .get(view.allocation as usize)
                        .map(|allocation| allocation.name.clone())
                        .unwrap_or_default(),
                    allocation_offset: view.offset,
                    nbytes: view.nbytes,
                    element_bytes: view.element_bytes,
                    shape: view.shape.clone(),
                    stride: view.stride.clone(),
                    packing: view.packing.clone(),
                    statistics_domain: view.statistics_domain.clone(),
                    padding: view.padding.clone(),
                    sources: view.sources.clone(),
                    source: owner_source(&segments, view.nbytes),
                    segments,
                });
            }
        }
        ranks.push(PreparedRank {
            rank: body.rank,
            owners,
            payloads: payloads.clone(),
        });
    }
    Ok(ranks)
}

fn owner_source(segments: &[OwnerSegment], nbytes: u64) -> Option<OwnerSource> {
    match segments {
        [segment] if segment.owner_offset == 0 && segment.nbytes == nbytes => Some(OwnerSource {
            payload: segment.payload,
            offset: segment.offset,
            nbytes,
        }),
        _ => None,
    }
}

fn mapped_owner_segments(
    view: &wire::PreparedWeightView,
    entries: Option<&[(u64, u64, PayloadId, u64)]>,
) -> Vec<OwnerSegment> {
    let Some(entries) = entries else {
        return Vec::new();
    };
    let Some(view_end) = view.offset.checked_add(view.nbytes) else {
        return Vec::new();
    };
    let start = entries.partition_point(|entry| entry.1 <= view.offset);
    let mut segments = Vec::new();
    for (destination, end, payload, source_offset) in &entries[start..] {
        if *destination >= view_end {
            break;
        }
        let overlap_start = (*destination).max(view.offset);
        let overlap_end = (*end).min(view_end);
        if overlap_start >= overlap_end {
            continue;
        }
        let Some(owner_offset) = overlap_start.checked_sub(view.offset) else {
            return Vec::new();
        };
        let Some(offset) = source_offset.checked_add(overlap_start - *destination) else {
            return Vec::new();
        };
        let Some(nbytes) = overlap_end.checked_sub(overlap_start) else {
            return Vec::new();
        };
        segments.push(OwnerSegment {
            owner_offset,
            payload: *payload,
            offset,
            nbytes,
        });
    }
    for pair in segments.windows(2) {
        if pair[0].owner_offset.checked_add(pair[0].nbytes).is_none_or(|end| end > pair[1].owner_offset) {
            return Vec::new();
        }
    }
    segments
}

struct TempDirectory(PathBuf);

impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn staging_token() -> Result<String> {
    use ring::rand::SecureRandom;
    let mut bytes = [0u8; 8];
    ring::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| invalid("generate staging token"))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn unique_staging(destination: &Path, tag: &str) -> Result<PathBuf> {
    let parent = destination.parent().unwrap_or(Path::new("."));
    let name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("destination requires a filename"))?;
    Ok(parent.join(format!(
        ".{name}.{tag}-{}-{}",
        std::process::id(),
        staging_token()?
    )))
}

struct TempFile {
    path: PathBuf,
    keep: bool,
}

impl TempFile {
    fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            keep: false,
        }
    }
    fn keep(mut self) {
        self.keep = true;
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(unix)]
fn sync_parent(path: &Path) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    File::open(parent)
        .and_then(|file| file.sync_all())
        .map_err(|e| invalid(format!("sync core directory: {e}")))?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent(_path: &Path) -> Result<()> {
    Ok(())
}

fn publish_staged_file(staging: &Path, destination: &Path) -> Result<()> {
    let result = container::sync_file(staging)
        .map_err(|e| invalid(format!("sync packed core: {e}")))
        .and_then(|()| {
            fs::hard_link(staging, destination)
                .map_err(|e| invalid(format!("publish packed core: {e}")))
        })
        .and_then(|()| sync_parent(destination));
    let _ = fs::remove_file(staging);
    result
}

/// Inputs for producing one signed core containing several prepared TP
/// deployments. The canonical deployment is chosen internally as the lowest
/// exported tensor-parallel size, never from caller order.
/// Publisher identity written into a promoted or combined core. The model
/// license describes the checkpoint, not the publisher, so promotion carries
/// it over from the source core instead of accepting one here.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct TargetPublisher {
    pub namespace: String,
    pub official_source: String,
    pub development: bool,
}

pub struct CombineRequest<'a> {
    pub sources: &'a [PathBuf],
    pub output: &'a Path,
    pub publishers: &'a [crate::runtime_core::Publisher],
    /// Accepted publisher namespace of the source cores.
    pub accepted: &'a str,
    /// Acceptance string and namespace of the produced core.
    pub target_accepted: &'a str,
    /// Optional rewritten publisher identity for cross-namespace promotion.
    pub target_publisher: Option<&'a TargetPublisher>,
    pub key: &'a ring::signature::Ed25519KeyPair,
}

/// Re-signs one payload core under a fresh core identity.
///
/// Source publisher acceptance and target publisher identity are separate.
/// Compressed executable companions are preserved verbatim without
/// recompression while authenticating every `chunk_sha256` commitment and
/// verifying single-frame zstd decodability and `decoded_nbytes`.
pub fn promote(
    source: &Path,
    output: &Path,
    publishers: &[crate::runtime_core::Publisher],
    accepted: &str,
    target_accepted: &str,
    target_publisher: Option<&TargetPublisher>,
    key: &ring::signature::Ed25519KeyPair,
) -> Result<crate::core::export::Published> {
    promote_with(
        source,
        output,
        publishers,
        accepted,
        target_accepted,
        target_publisher,
        key,
        &StartupProgress::silent(),
    )
}

/// Re-signs a payload core under a fresh identity, reporting source
/// verification, payload installation/verification, and publication phases to
/// `progress`.
#[allow(clippy::too_many_arguments)]
pub fn promote_with(
    source: &Path,
    output: &Path,
    publishers: &[crate::runtime_core::Publisher],
    accepted: &str,
    target_accepted: &str,
    target_publisher: Option<&TargetPublisher>,
    key: &ring::signature::Ed25519KeyPair,
    progress: &StartupProgress,
) -> Result<crate::core::export::Published> {
    let sources = [source.to_path_buf()];
    combine_with(
        &CombineRequest {
            sources: &sources,
            output,
            publishers,
            accepted,
            target_accepted,
            target_publisher,
            key,
        },
        progress,
    )
}

struct CombineDeployment {
    body: wire::DeploymentBody,
    ranks: Vec<wire::RankBody>,
}

/// Compare the semantic identity of independently exported Engram catalogs.
///
/// Hash offsets and physical plane/shard placements depend on the selected
/// tensor-parallel layout. Shared tables must remain byte-identical; when
/// either deployment uses partitioned planes, their semantic table identity
/// must match while each deployment retains its own physical layout.
fn engram_semantics_compatible(
    canonical: Option<&wire::Engram>,
    source: Option<&wire::Engram>,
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

/// Compares the preparation semantics of two deployments, supporting both
/// `PreparationManifest` and deprecated `RebuildManifest` cores, including
/// cross-version combination between a legacy core and a newly exported core.
#[allow(deprecated)]
fn deployment_preparation_compatible(
    a: &wire::DeploymentBody,
    b: &wire::DeploymentBody,
) -> Result<bool> {
    let a = crate::runtime_core::resolve_preparation(a.preparation.as_ref(), a.rebuild.as_ref())?;
    let b = crate::runtime_core::resolve_preparation(b.preparation.as_ref(), b.rebuild.as_ref())?;
    Ok(crate::runtime_core::compatible_for_combine(
        a.as_deref(),
        b.as_deref(),
    ))
}

#[cfg(test)]
#[allow(deprecated)]
fn rebuild_compatible(
    a: &Option<runtime::RebuildManifest>,
    b: &Option<runtime::RebuildManifest>,
) -> bool {
    let a = a
        .as_ref()
        .map(crate::runtime_core::from_legacy_rebuild_manifest);
    let b = b
        .as_ref()
        .map(crate::runtime_core::from_legacy_rebuild_manifest);
    crate::runtime_core::compatible_for_combine(a.as_ref(), b.as_ref())
}

/// Combines independently prepared cores into one signed directory core by
/// deduplicating shared companion payloads by `PayloadId` SHA-256 without
/// synthesizing derivations.
pub fn combine(request: &CombineRequest<'_>) -> Result<crate::core::export::Published> {
    assemble_deployments_with(request, &StartupProgress::silent())
}

/// Combines or promotes one or more payload cores under a fresh identity,
/// reporting source verification, payload installation/verification, and
/// publication phases to `progress` without synthesizing derivations.
pub fn combine_with(
    request: &CombineRequest<'_>,
    progress: &StartupProgress,
) -> Result<crate::core::export::Published> {
    assemble_deployments_with(request, progress)
}

fn engram_payload_ids(engram: &wire::Engram) -> Vec<Vec<u8>> {
    let mut ids = Vec::new();
    for table in &engram.tables {
        for plane in [&table.weights, &table.scales] {
            if let Some(use_) = plane
                && let Some(slice) = &use_.slice
            {
                ids.push(slice.payload_id.clone());
            }
        }
        for shard in &table.shards {
            for plane in [&shard.weights, &shard.scales] {
                if let Some(use_) = plane
                    && let Some(slice) = &use_.slice
                {
                    ids.push(slice.payload_id.clone());
                }
            }
        }
    }
    ids
}

fn normalized_relative(file: &str, tensor: &str, identity: PayloadId) -> Option<String> {
    let valid = |relative: &str| {
        schema::location_path(relative).is_ok()
            && container::validate_relative_path(relative).is_ok()
    };
    let relative = container::normalized_payload_companion(file, tensor, identity);
    if valid(&relative) {
        return Some(relative);
    }
    let fallback = container::normalized_payload_companion(
        "",
        &format!("packed.{}", identity.to_hex()),
        identity,
    );
    valid(&fallback).then_some(fallback)
}

struct AssembledSource {
    metadata: Metadata,
    core: wire::CoreBody,
    deployments: Vec<CombineDeployment>,
}

enum CompanionSource {
    /// Standalone single-tensor `flare.payload` companion file that can be hardlinked or copied.
    DirectFile(PathBuf),
    /// Slice inside a packed primary or multi-tensor companion that must be wrapped as a companion.
    Slice(container::Slice),
}

struct CompanionCandidate {
    priority: u8,
    order: usize,
    preferred_relative: String,
    deployment_id: String,
    rank: Option<u32>,
    source_index: usize,
    location: wire::PayloadLocation,
}

struct ExecutableCheck {
    offset: u64,
    stored_nbytes: u64,
    decoded_nbytes: u64,
    chunk_sha256: Vec<Vec<u8>>,
}

struct PlannedCompanion {
    id: PayloadId,
    nbytes: u64,
    target_relative: String,
    source: CompanionSource,
    executables: Vec<ExecutableCheck>,
}

enum CompanionWork {
    Install(PlannedCompanion),
    VerifyOnly {
        id: PayloadId,
        nbytes: u64,
        source: CompanionSource,
    },
}

impl CompanionWork {
    fn nbytes(&self) -> u64 {
        match self {
            Self::Install(item) => item.nbytes,
            Self::VerifyOnly { nbytes, .. } => *nbytes,
        }
    }
}

fn payload_id_from_bytes(bytes: &[u8]) -> Result<PayloadId> {
    let raw: [u8; 32] = bytes
        .try_into()
        .map_err(|_| invalid("payload id must be 32 bytes"))?;
    Ok(PayloadId::from_bytes(raw))
}

fn companion_path_priority(relative: &str) -> u8 {
    if relative.starts_with("weights/shared/")
        || relative.starts_with("weights/shard-")
        || relative.starts_with("weights/canonical/")
    {
        0
    } else if relative.starts_with("weights/") && !relative.starts_with("weights/tp") {
        1
    } else if relative.starts_with("weights/") {
        2
    } else {
        3
    }
}

fn unique_companion_relative(
    used: &mut BTreeSet<String>,
    preferred: String,
    deployment: &str,
    rank: Option<u32>,
    id: PayloadId,
) -> Result<String> {
    let valid = |candidate: &str, used: &BTreeSet<String>| {
        candidate != "model.safetensors"
            && schema::location_path(candidate).is_ok()
            && container::validate_relative_path(candidate).is_ok()
            && !container::path_conflicts(candidate, used)
    };
    if valid(&preferred, used) {
        used.insert(preferred.clone());
        return Ok(preferred);
    }
    let stem = preferred.trim_start_matches("weights/");
    for index in 0..1024u32 {
        let scoped = match rank {
            Some(rank) => format!("weights/assembled/{deployment}/rank-{rank}/{index}-{stem}"),
            None => format!("weights/assembled/{deployment}/shared/{index}-{stem}"),
        };
        if valid(&scoped, used) {
            used.insert(scoped.clone());
            return Ok(scoped);
        }
    }
    let fallback = format!("weights/assembled/{id}.safetensors");
    if valid(&fallback, used) {
        used.insert(fallback.clone());
        return Ok(fallback);
    }
    Err(invalid(format!(
        "cannot assign a unique companion path to payload {id}"
    )))
}

fn open_source_companion_or_slice(
    metadata: &Metadata,
    location: &wire::PayloadLocation,
    expected_nbytes: u64,
    source_index: usize,
    opened_companions: &mut BTreeMap<(usize, String), (PathBuf, Arc<container::Container>)>,
) -> Result<(CompanionSource, Option<(u64, u64)>)> {
    if location.file.is_empty() {
        let slice = metadata.primary().tensor(&location.tensor)?;
        if slice.len() != expected_nbytes {
            return Err(invalid(
                "payload tensor length differs from its signed descriptor",
            ));
        }
        return Ok((CompanionSource::Slice(slice), None));
    }
    let key = (source_index, location.file.clone());
    let (resolved, companion) = match opened_companions.entry(key) {
        std::collections::btree_map::Entry::Occupied(entry) => {
            let (path, container) = entry.get();
            (path.clone(), Arc::clone(container))
        }
        std::collections::btree_map::Entry::Vacant(slot) => {
            let root = metadata
                .path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let (resolved, file) = container::open_relative(root, &location.file).map_err(|error| {
                if location.external_repository_id != 0 {
                    invalid(format!(
                        "external payload companion {} (repository hint {}) is not materialized locally: {error}",
                        location.file, location.external_repository_id
                    ))
                } else {
                    error
                }
            })?;
            let companion = Arc::new(container::Container::open_pinned(file)?);
            if companion.format() != container::PAYLOAD_FORMAT {
                return Err(invalid("invalid payload companion format"));
            }
            slot.insert((resolved.clone(), Arc::clone(&companion)));
            (resolved, companion)
        }
    };
    let slice = companion.tensor(&location.tensor)?;
    if slice.len() != expected_nbytes {
        return Err(invalid(
            "payload tensor length differs from its signed descriptor",
        ));
    }
    let standalone = location.tensor == COMPANION_TENSOR
        && companion.tensor_names().all(|name| {
            name == COMPANION_TENSOR || name.starts_with(container::ALIGNMENT_PREFIX)
        });
    if standalone {
        let identity = container::file_identity(companion.file());
        Ok((CompanionSource::DirectFile(resolved), identity))
    } else {
        Ok((CompanionSource::Slice(slice), None))
    }
}

struct SliceReader<'a> {
    slice: &'a container::Slice,
    offset: u64,
    remaining: u64,
}

impl std::io::Read for SliceReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 || output.is_empty() {
            return Ok(0);
        }
        let count = usize::try_from(self.remaining.min(output.len() as u64)).unwrap_or(output.len());
        self.slice
            .read_at(self.offset, &mut output[..count])
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        self.offset += count as u64;
        self.remaining -= count as u64;
        Ok(count)
    }
}

fn verify_executable_slice(slice: &container::Slice, check: &ExecutableCheck) -> Result<()> {
    let end = check
        .offset
        .checked_add(check.stored_nbytes)
        .ok_or_else(|| invalid("executable slice overflow"))?;
    if end > slice.len() {
        return Err(invalid("executable slice exceeds its payload length"));
    }
    let source = SliceReader {
        slice,
        offset: check.offset,
        remaining: check.stored_nbytes,
    };
    let mut reader = protection::open_compressed_reader(
        source,
        check.stored_nbytes,
        check.decoded_nbytes,
        &check.chunk_sha256,
    )?;
    let decoded = std::io::copy(&mut reader, &mut std::io::sink())
        .map_err(|error| invalid(format!("verify executable resource: {error}")))?;
    if decoded != check.decoded_nbytes {
        return Err(invalid("executable decoded length is inconsistent"));
    }
    Ok(())
}

fn verify_executable_bytes(bytes: &[u8], check: &ExecutableCheck) -> Result<()> {
    let start = usize::try_from(check.offset)
        .map_err(|_| invalid("executable slice offset exceeds host address space"))?;
    let len = usize::try_from(check.stored_nbytes)
        .map_err(|_| invalid("executable slice length exceeds host address space"))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("executable slice overflow"))?;
    let stored = bytes
        .get(start..end)
        .ok_or_else(|| invalid("executable slice exceeds its payload length"))?;
    let mut reader = protection::open_compressed_reader(
        std::io::Cursor::new(stored),
        check.stored_nbytes,
        check.decoded_nbytes,
        &check.chunk_sha256,
    )?;
    let decoded = std::io::copy(&mut reader, &mut std::io::sink())
        .map_err(|error| invalid(format!("verify executable resource: {error}")))?;
    if decoded != check.decoded_nbytes {
        return Err(invalid("executable decoded length is inconsistent"));
    }
    Ok(())
}

fn read_source_slice(
    metadata: &Metadata,
    location: &wire::PayloadLocation,
    expected_nbytes: u64,
) -> Result<Vec<u8>> {
    let slice = if location.file.is_empty() {
        metadata.primary().tensor(&location.tensor)?
    } else {
        let root = metadata
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let (_, file) = container::open_relative(root, &location.file).map_err(|error| {
            if location.external_repository_id != 0 {
                invalid(format!(
                    "external payload companion {} (repository hint {}) is not materialized locally: {error}",
                    location.file, location.external_repository_id
                ))
            } else {
                error
            }
        })?;
        let companion = container::Container::open_pinned(file)?;
        if companion.format() != container::PAYLOAD_FORMAT {
            return Err(invalid("invalid payload companion format"));
        }
        companion.tensor(&location.tensor)?
    };
    if slice.len() != expected_nbytes {
        return Err(invalid(
            "payload tensor length differs from its signed descriptor",
        ));
    }
    let mut bytes = Vec::with_capacity(schema::size(expected_nbytes)?);
    slice.copy_to(&mut bytes)?;
    if bytes.len() as u64 != expected_nbytes {
        return Err(invalid("payload length disagrees with its source slice"));
    }
    Ok(bytes)
}

fn install_one_companion(staging: &Path, item: &PlannedCompanion) -> Result<()> {
    let destination = staging.join(&item.target_relative);
    let (digest, verified_slice) = match &item.source {
        CompanionSource::DirectFile(source_path) => {
            if fs::hard_link(source_path, &destination).is_ok() {
                let container = container::Container::open(&destination)?;
                if container.format() != container::PAYLOAD_FORMAT {
                    return Err(invalid("invalid payload companion format"));
                }
                let staged_slice = container.tensor(COMPANION_TENSOR)?;
                if staged_slice.len() != item.nbytes {
                    return Err(invalid(
                        "payload tensor length differs from its signed descriptor",
                    ));
                }
                let digest = staged_slice.digest()?;
                (digest, staged_slice)
            } else {
                // Cross-filesystem copy: stream-copy and SHA-256 hash in one pass
                // without re-reading the destination after sync.
                let container = container::Container::open(source_path)?;
                if container.format() != container::PAYLOAD_FORMAT {
                    return Err(invalid("invalid payload companion format"));
                }
                let source_slice = container.tensor(COMPANION_TENSOR)?;
                if source_slice.len() != item.nbytes {
                    return Err(invalid(
                        "payload tensor length differs from its signed descriptor",
                    ));
                }
                let digest = container::write_payload_companion_and_digest(
                    staging,
                    &item.target_relative,
                    &source_slice,
                )?;
                (digest, source_slice)
            }
        }
        CompanionSource::Slice(slice) => {
            if slice.len() != item.nbytes {
                return Err(invalid(
                    "payload tensor length differs from its signed descriptor",
                ));
            }
            let digest = container::write_payload_companion_and_digest(
                staging,
                &item.target_relative,
                slice,
            )?;
            (digest, slice.clone())
        }
    };
    if digest != item.id {
        return Err(invalid(format!(
            "payload {} content does not match its signed identity",
            item.id
        )));
    }
    for check in &item.executables {
        verify_executable_slice(&verified_slice, check)?;
    }
    Ok(())
}

fn verify_one_extra_occurrence(
    id: PayloadId,
    nbytes: u64,
    source: &CompanionSource,
) -> Result<()> {
    let slice = match source {
        CompanionSource::DirectFile(path) => {
            let container = container::Container::open(path)?;
            if container.format() != container::PAYLOAD_FORMAT {
                return Err(invalid("invalid payload companion format"));
            }
            container.tensor(COMPANION_TENSOR)?
        }
        CompanionSource::Slice(slice) => slice.clone(),
    };
    if slice.len() != nbytes {
        return Err(invalid(
            "payload tensor length differs from its signed descriptor",
        ));
    }
    if slice.digest()? != id {
        return Err(invalid(format!(
            "payload content does not match its signed identity ({id})"
        )));
    }
    Ok(())
}

fn run_one_companion_work(staging: &Path, item: &CompanionWork) -> Result<()> {
    match item {
        CompanionWork::Install(planned) => install_one_companion(staging, planned),
        CompanionWork::VerifyOnly { id, nbytes, source } => {
            verify_one_extra_occurrence(*id, *nbytes, source)
        }
    }
}

fn install_and_verify_companions(
    staging: &Path,
    items: &[CompanionWork],
    progress: &StartupProgress,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let total_bytes: u64 = items.iter().map(CompanionWork::nbytes).sum();
    let phase = progress.phase("Install and verify payloads", Some(total_bytes));
    for item in items {
        if let CompanionWork::Install(planned) = item
            && let Some(parent) = staging.join(&planned.target_relative).parent()
        {
            fs::create_dir_all(parent)
                .map_err(|e| invalid(format!("create payload directory: {e}")))?;
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(8)
        .min(items.len());
    if workers <= 1 {
        for item in items {
            run_one_companion_work(staging, item)?;
            phase.advance(item.nbytes());
        }
        phase.finish(format!("{total_bytes} bytes verified"));
        return Ok(());
    }
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let cursor = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Mutex<Vec<Option<Result<()>>>> =
        Mutex::new((0..items.len()).map(|_| None).collect());
    let mut spawn_error = None;
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let worker = std::thread::Builder::new().spawn_scoped(scope, || {
                loop {
                    if failed.load(Ordering::Acquire) {
                        break;
                    }
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    let outcome = run_one_companion_work(staging, item);
                    if outcome.is_ok() {
                        phase.advance(item.nbytes());
                    } else {
                        failed.store(true, Ordering::Release);
                    }
                    results.lock().expect("companion install mutex")[index] = Some(outcome);
                }
            });
            if let Err(error) = worker {
                failed.store(true, Ordering::Release);
                spawn_error = Some(error);
                break;
            }
        }
    });
    if let Some(error) = spawn_error {
        return Err(invalid(format!("spawn companion installer: {error}")));
    }
    let mut first_error = None;
    for outcome in results.into_inner().expect("companion install mutex") {
        if let Some(Err(err)) = outcome
            && first_error.is_none()
        {
            first_error = Some(err);
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    phase.finish(format!("{total_bytes} bytes verified"));
    Ok(())
}

/// Assembles independently prepared deployments into one signed directory core
/// by deduplicating shared companion payloads directly by `PayloadId` SHA-256.
///
/// Validates cross-deployment compatibility invariants and re-signs
/// `CoreBody`, `DeploymentBody`, and `RankBody` records under a fresh core
/// identity without running derivation planning, weight inversion, local
/// synthesis, executable recompression, or emitting `flare.derivations`. Each
/// unique companion payload is linked or copied once, every distinct source
/// occurrence's SHA-256 digest is verified in parallel, and every executable
/// resource's `chunk_sha256` commitments and zstd frame decodability are
/// authenticated before publication.
pub fn assemble_deployments(
    request: &CombineRequest<'_>,
) -> Result<crate::core::export::Published> {
    assemble_deployments_with(request, &StartupProgress::silent())
}

/// Assembles or promotes one or more prepared cores into a single signed
/// directory core without synthesizing derivations, reporting progress phases.
pub fn assemble_deployments_with(
    request: &CombineRequest<'_>,
    progress: &StartupProgress,
) -> Result<crate::core::export::Published> {
    use crate::core::export::{Published, PublishedPayload};
    use ring::signature::KeyPair;

    if request.sources.is_empty() {
        return Err(invalid(
            "assemble_deployments requires at least one prepared core",
        ));
    }
    if request.output.exists() {
        return Err(invalid(format!(
            "destination exists: {}",
            request.output.display()
        )));
    }

    let verify_label = if request.sources.len() == 1 {
        "Verify source core"
    } else {
        "Verify source cores"
    };
    let verify_phase = progress.phase(verify_label, None);

    let mut sources = Vec::with_capacity(request.sources.len());
    for path in request.sources {
        let metadata = Metadata::open(path)?;
        let envelope = protection::envelope(&metadata.envelope)?;
        if envelope.deployments.is_empty() {
            return Err(invalid("source core has no prepared deployment"));
        }
        let mut deployments = Vec::with_capacity(envelope.deployments.len());
        let mut core: Option<wire::CoreBody> = None;
        for deployment in 0..envelope.deployments.len() {
            let verified = protection::verify_metadata(
                &metadata,
                request.publishers,
                protection::Selection::Deployment {
                    deployment,
                    rank: None,
                },
            )?;
            if core.is_none() {
                core = Some(verified.core().clone());
            }
            let body = verified
                .deployment()
                .cloned()
                .ok_or_else(|| invalid("source core has no prepared deployment"))?;
            let mut ranks = verified.ranks().to_vec();
            ranks.sort_by_key(|rank| rank.rank);
            verified.authorize(request.accepted)?;
            deployments.push(CombineDeployment { body, ranks });
        }
        sources.push(AssembledSource {
            metadata,
            core: core.ok_or_else(|| invalid("source core has no body"))?,
            deployments,
        });
    }

    let mut deployment_ids = BTreeSet::new();
    let mut entries: Vec<(usize, usize, u32, bool, bool, bool)> = Vec::new();
    for (source_index, source) in sources.iter().enumerate() {
        for (deployment_index, deployment) in source.deployments.iter().enumerate() {
            if !deployment_ids.insert(deployment.body.deployment_id.clone()) {
                return Err(invalid("source cores repeat one deployment id"));
            }
            let tp = schema::effective_tensor_parallel(&deployment.body)
                .ok_or_else(|| invalid("deployment has no ranks"))?;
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
            entries.push((
                source_index,
                deployment_index,
                tp,
                has_external_extents,
                has_async_transfers,
                has_device_pool,
            ));
        }
    }
    entries.sort_by_key(
        |(source, deployment, tp, has_extents, has_async, has_pool)| {
            (*tp, *has_extents, *has_async, *has_pool, *source, *deployment)
        },
    );
    let (canonical_source_index, canonical_deployment_index, canonical_tp, _, _, _) = entries[0];
    if canonical_tp == 0 {
        return Err(invalid("source deployment has no tensor-parallel size"));
    }
    let canonical_source = &sources[canonical_source_index];
    let canonical_deployment = &canonical_source.deployments[canonical_deployment_index];

    for source in &sources {
        if source.core.model_identity != canonical_source.core.model_identity
            || source.core.hardware_identity != canonical_source.core.hardware_identity
            || source.core.frontend != canonical_source.core.frontend
            || source.core.sampling_defaults != canonical_source.core.sampling_defaults
            || source.core.publisher != canonical_source.core.publisher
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
    verify_phase.finish(format!("{} deployments", entries.len()));

    // Index locations per source in O(metadata log metadata).
    let mut source_locations: Vec<BTreeMap<PayloadId, &wire::PayloadLocation>> =
        Vec::with_capacity(sources.len());
    for source in &sources {
        let mut by_id = BTreeMap::new();
        for location in &source.metadata.locations.locations {
            let id = payload_id_from_bytes(&location.payload_id)?;
            by_id.insert(id, location);
        }
        source_locations.push(by_id);
    }

    // Merge CoreBody.payloads across all sources, deduplicating identical (id, nbytes)
    // and rejecting conflicting lengths for any digest across the entire core.
    let mut global_catalog = Catalog::new();
    let mut core_catalog = Catalog::new();
    let mut merged_core_payloads: Vec<wire::PayloadDescriptor> = Vec::new();
    let mut core_payload_owner: BTreeMap<PayloadId, usize> = BTreeMap::new();
    let source_order = std::iter::once(canonical_source_index)
        .chain((0..sources.len()).filter(|&index| index != canonical_source_index));
    for source_index in source_order {
        for descriptor in &sources[source_index].core.payloads {
            global_catalog.insert(descriptor)?;
            core_catalog.insert(descriptor)?;
            let id = payload_id_from_bytes(&descriptor.id)?;
            if let std::collections::btree_map::Entry::Vacant(slot) = core_payload_owner.entry(id) {
                slot.insert(source_index);
                merged_core_payloads.push(descriptor.clone());
            }
        }
    }
    for &(source_index, deployment_index, _, _, _, _) in &entries {
        let deployment = &sources[source_index].deployments[deployment_index];
        global_catalog.insert_all(&deployment.body.payloads)?;
        for rank in &deployment.ranks {
            global_catalog.insert_all(&rank.payloads)?;
        }
    }

    let mut asset_tensor_names: BTreeMap<PayloadId, String> = BTreeMap::new();
    for asset in &canonical_source.core.assets {
        if let Some(slice) = asset.payload.as_ref().and_then(|u| u.slice.as_ref()) {
            let id = payload_id_from_bytes(&slice.payload_id)?;
            asset_tensor_names
                .entry(id)
                .or_insert_with(|| format!("frontend.{}", asset.name.replace('_', "-")));
        }
    }

    let mut primary_tensors: Vec<(String, Vec<u8>)> = Vec::new();
    let mut used_primary_tensors: BTreeSet<String> = BTreeSet::new();
    let mut located_primary: BTreeSet<PayloadId> = BTreeSet::new();
    let mut primary_locations: Vec<wire::PayloadLocation> = Vec::new();
    let mut published_map: BTreeMap<PayloadId, PublishedPayload> = BTreeMap::new();
    let mut companion_candidates: BTreeMap<PayloadId, CompanionCandidate> = BTreeMap::new();
    let mut companion_roles: BTreeMap<PayloadId, i32> = BTreeMap::new();
    let mut companion_order = 0usize;

    for (index, descriptor) in merged_core_payloads.iter().enumerate() {
        let id = payload_id_from_bytes(&descriptor.id)?;
        let owner = core_payload_owner[&id];
        let (loc_source_index, location) = source_locations[owner]
            .get(&id)
            .map(|&loc| (owner, loc))
            .or_else(|| {
                source_locations
                    .iter()
                    .enumerate()
                    .find_map(|(src_idx, map)| map.get(&id).map(|&loc| (src_idx, loc)))
            })
            .ok_or_else(|| {
                invalid(format!(
                    "core payload {id} has no location in its source core"
                ))
            })?;
        let embed_in_primary = asset_tensor_names.contains_key(&id)
            || (location.file.is_empty() && primary_payload(&location.tensor));
        if embed_in_primary {
            let bytes = read_source_slice(
                &sources[loc_source_index].metadata,
                location,
                descriptor.nbytes,
            )?;
            if PayloadId::of(&bytes) != id {
                return Err(invalid(format!(
                    "payload {id} content does not match its signed identity"
                )));
            }
            let preferred_tensor = if location.file.is_empty()
                && !location.tensor.is_empty()
                && !reader::is_reserved_primary_tensor(&location.tensor)
                && primary_payload(&location.tensor)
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
            primary_tensors.push((tensor.clone(), bytes));
            primary_locations.push(wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: String::new(),
                tensor: tensor.clone(),
                external_repository_id: 0,
            });
            located_primary.insert(id);
            published_map.insert(
                id,
                PublishedPayload {
                    id,
                    nbytes: descriptor.nbytes,
                    role: wire::PayloadRole::Frontend as i32,
                    relative: String::new(),
                    tensor: Some(tensor),
                },
            );
        } else {
            let preferred = normalized_relative(&location.file, &location.tensor, id)
                .unwrap_or_else(|| format!("weights/assembled/{id}.safetensors"));
            let candidate = CompanionCandidate {
                priority: companion_path_priority(&preferred),
                order: companion_order,
                preferred_relative: preferred,
                deployment_id: canonical_deployment.body.deployment_id.clone(),
                rank: None,
                source_index: loc_source_index,
                location: location.clone(),
            };
            companion_order += 1;
            companion_candidates.entry(id).or_insert(candidate);
        }
    }

    let mut next_resource_id = 1u64;
    let mut resource_ids = BTreeSet::new();
    let mut encoded_deployments: Vec<(u32, Vec<u8>)> = Vec::with_capacity(entries.len());
    let mut encoded_ranks: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    let mut core_deployment_commitments: Vec<wire::DeploymentCommitment> =
        Vec::with_capacity(entries.len());
    let mut available_deployments: Vec<String> = Vec::with_capacity(entries.len());

    let mut extra_occurrences: BTreeMap<(usize, PayloadId), wire::PayloadLocation> = BTreeMap::new();
    let mut executables_by_payload: BTreeMap<PayloadId, Vec<ExecutableCheck>> = BTreeMap::new();
    let mut record_companion = |source_index: usize,
                                id: PayloadId,
                                role: Option<i32>,
                                deployment_id: &str,
                                rank: Option<u32>,
                                required: bool|
     -> Result<()> {
        if located_primary.contains(&id) {
            return Ok(());
        }
        if let Some(role) = role {
            companion_roles.entry(id).or_insert(role);
        }
        let Some(&location) = source_locations[source_index].get(&id) else {
            if required {
                return Err(invalid(format!(
                    "payload {id} has no location in its source core"
                )));
            }
            return Ok(());
        };
        let preferred = normalized_relative(&location.file, &location.tensor, id)
            .unwrap_or_else(|| format!("weights/assembled/{id}.safetensors"));
        let candidate = CompanionCandidate {
            priority: companion_path_priority(&preferred),
            order: companion_order,
            preferred_relative: preferred,
            deployment_id: deployment_id.to_owned(),
            rank,
            source_index,
            location: location.clone(),
        };
        companion_order += 1;
        match companion_candidates.entry(id) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(candidate);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                if (candidate.priority, candidate.order) < (slot.get().priority, slot.get().order)
                {
                    let prev = slot.insert(candidate);
                    extra_occurrences.remove(&(slot.get().source_index, id));
                    if prev.source_index != slot.get().source_index {
                        extra_occurrences
                            .entry((prev.source_index, id))
                            .or_insert(prev.location);
                    }
                } else if candidate.source_index != slot.get().source_index {
                    extra_occurrences
                        .entry((candidate.source_index, id))
                        .or_insert_with(|| candidate.location.clone());
                }
            }
        }
        Ok(())
    };

    for (output_deployment_index, &(source_index, deployment_index, _, _, _, _)) in
        entries.iter().enumerate()
    {
        let source = &sources[source_index];
        let deployment = &source.deployments[deployment_index];
        let mut dep_body = deployment.body.clone();
        let deployment_id = dep_body.deployment_id.clone();
        dep_body.ranks.clear();
        let ranks_count =
            u32::try_from(deployment.ranks.len()).map_err(|_| invalid("too many ranks"))?;
        let mut dep_catalog = core_catalog.clone();
        dep_catalog.insert_all(&dep_body.payloads)?;

        for rank in &deployment.ranks {
            let mut rank_body = rank.clone();
            // Assign core-wide unique executable resource ids without recompressing frames.
            for resource in &mut rank_body.resources {
                resource.resource_id = next_resource_id;
                next_resource_id = next_resource_id
                    .checked_add(1)
                    .ok_or_else(|| invalid("executable resource id overflow"))?;
            }
            let mut rank_catalog = dep_catalog.clone();
            schema::validate_rank(&rank_body, ranks_count, &mut rank_catalog, &mut resource_ids)?;
            rank_body.try_visit_payload_uses(|use_| -> Result<()> {
                match use_ {
                    schema::RankPayloadUse::Initializer(_, Some(u))
                    | schema::RankPayloadUse::StridedInitializer(_, Some(u))
                    | schema::RankPayloadUse::ModuleGlobal(_, Some(u))
                    | schema::RankPayloadUse::ExternalExtentDirectory(_, Some(u))
                    | schema::RankPayloadUse::ExternalExtentSegment(_, u) => {
                        let slice = u
                            .slice
                            .as_ref()
                            .ok_or_else(|| invalid("payload consumer has no source slice"))?;
                        let id = payload_id_from_bytes(&slice.payload_id)?;
                        record_companion(
                            source_index,
                            id,
                            Some(u.role),
                            &deployment_id,
                            Some(rank_body.rank),
                            true,
                        )?;
                    }
                    schema::RankPayloadUse::ExecutableResource(resource, Some(slice)) => {
                        let role = match wire::ExecutableKind::try_from(resource.kind) {
                            Ok(wire::ExecutableKind::Cubin) => wire::PayloadRole::Kernels as i32,
                            Ok(wire::ExecutableKind::Graph) => wire::PayloadRole::Graphs as i32,
                            _ => return Err(invalid("executable resource has no kind")),
                        };
                        let id = payload_id_from_bytes(&slice.payload_id)?;
                        executables_by_payload.entry(id).or_default().push(ExecutableCheck {
                            offset: slice.offset,
                            stored_nbytes: slice.nbytes,
                            decoded_nbytes: resource.decoded_nbytes,
                            chunk_sha256: resource.chunk_sha256.clone(),
                        });
                        record_companion(
                            source_index,
                            id,
                            Some(role),
                            &deployment_id,
                            Some(rank_body.rank),
                            true,
                        )?;
                    }
                    schema::RankPayloadUse::Initializer(_, None)
                    | schema::RankPayloadUse::StridedInitializer(_, None)
                    | schema::RankPayloadUse::ModuleGlobal(_, None)
                    | schema::RankPayloadUse::ExternalExtentDirectory(_, None)
                    | schema::RankPayloadUse::ExecutableResource(_, None) => {
                        return Err(invalid("payload consumer has no source slice"));
                    }
                }
                Ok(())
            })?;
            for desc in &rank_body.payloads {
                let id = payload_id_from_bytes(&desc.id)?;
                record_companion(
                    source_index,
                    id,
                    None,
                    &deployment_id,
                    Some(rank_body.rank),
                    false,
                )?;
            }
            let encoded_rank = wire::RankBody::encode_to_vec(&rank_body);
            dep_body.ranks.push(wire::RankCommitment {
                rank: rank_body.rank,
                body_digest: protection::sha256(&encoded_rank).to_vec(),
            });
            encoded_ranks.push((output_deployment_index as u32, rank_body.rank, encoded_rank));
        }

        if let Some(engram) = &dep_body.engram {
            for table in &engram.tables {
                let has_scales = schema::engram_encoding_has_scales(table.encoding)?;
                let mut add_engram_use = |use_: Option<&wire::PayloadUse>| -> Result<()> {
                    if let Some(use_) = use_
                        && let Some(slice) = &use_.slice
                    {
                        let id = payload_id_from_bytes(&slice.payload_id)?;
                        record_companion(
                            source_index,
                            id,
                            Some(use_.role),
                            &deployment_id,
                            None,
                            true,
                        )?;
                    }
                    Ok(())
                };
                if table.shards.is_empty() {
                    add_engram_use(table.weights.as_ref())?;
                    if has_scales {
                        add_engram_use(table.scales.as_ref())?;
                    }
                } else {
                    for shard in &table.shards {
                        add_engram_use(shard.weights.as_ref())?;
                        if has_scales {
                            add_engram_use(shard.scales.as_ref())?;
                        }
                    }
                }
            }
        }
        for desc in &dep_body.payloads {
            let id = payload_id_from_bytes(&desc.id)?;
            record_companion(source_index, id, None, &deployment_id, None, false)?;
        }

        schema::validate_deployment(&canonical_source.core, &dep_body, &mut dep_catalog)?;
        let encoded_dep = wire::DeploymentBody::encode_to_vec(&dep_body);
        core_deployment_commitments.push(wire::DeploymentCommitment {
            deployment_id: deployment_id.clone(),
            body_digest: protection::sha256(&encoded_dep).to_vec(),
        });
        available_deployments.push(deployment_id);
        encoded_deployments.push((output_deployment_index as u32, encoded_dep));
    }

    let mut ordered_candidates: Vec<(PayloadId, CompanionCandidate)> =
        companion_candidates.into_iter().collect();
    ordered_candidates.sort_by(|(left_id, left), (right_id, right)| {
        (left.order, left_id).cmp(&(right.order, right_id))
    });

    let mut used_paths = BTreeSet::from(["model.safetensors".to_owned()]);
    let mut companion_work = Vec::with_capacity(ordered_candidates.len() + extra_occurrences.len());
    let mut verified_direct_identities: BTreeSet<(PayloadId, (u64, u64))> = BTreeSet::new();
    let mut opened_companions: BTreeMap<(usize, String), (PathBuf, Arc<container::Container>)> =
        BTreeMap::new();
    let mut locations = primary_locations;
    for (id, candidate) in ordered_candidates {
        let nbytes = global_catalog.length(id.as_bytes())?;
        let role = companion_roles
            .get(&id)
            .copied()
            .unwrap_or(wire::PayloadRole::Weights as i32);
        let (source, identity) = open_source_companion_or_slice(
            &sources[candidate.source_index].metadata,
            &candidate.location,
            nbytes,
            candidate.source_index,
            &mut opened_companions,
        )?;
        if let Some(identity) = identity {
            verified_direct_identities.insert((id, identity));
        }
        let target_relative = unique_companion_relative(
            &mut used_paths,
            candidate.preferred_relative,
            &candidate.deployment_id,
            candidate.rank,
            id,
        )?;
        locations.push(wire::PayloadLocation {
            payload_id: id.as_bytes().to_vec(),
            file: target_relative.clone(),
            tensor: COMPANION_TENSOR.into(),
            external_repository_id: 0,
        });
        published_map.insert(
            id,
            PublishedPayload {
                id,
                nbytes,
                role,
                relative: target_relative.clone(),
                tensor: None,
            },
        );
        let executables = executables_by_payload.remove(&id).unwrap_or_default();
        companion_work.push(CompanionWork::Install(PlannedCompanion {
            id,
            nbytes,
            target_relative,
            source,
            executables,
        }));
    }
    for ((source_index, id), location) in extra_occurrences {
        let nbytes = global_catalog.length(id.as_bytes())?;
        let (source, identity) = open_source_companion_or_slice(
            &sources[source_index].metadata,
            &location,
            nbytes,
            source_index,
            &mut opened_companions,
        )?;
        // Skip re-hashing an extra occurrence when it points at the exact same
        // immutable standalone companion inode already queued for this payload id.
        if let Some(identity) = identity
            && !verified_direct_identities.insert((id, identity))
        {
            continue;
        }
        companion_work.push(CompanionWork::VerifyOnly { id, nbytes, source });
    }
    drop(opened_companions);
    if !executables_by_payload.is_empty() {
        let primary_by_tensor: BTreeMap<&str, &[u8]> = primary_tensors
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        for (id, checks) in executables_by_payload {
            let loc = locations
                .iter()
                .find(|loc| loc.file.is_empty() && loc.payload_id == id.as_bytes())
                .ok_or_else(|| invalid(format!("executable payload {id} has no primary location")))?;
            let bytes = primary_by_tensor
                .get(loc.tensor.as_str())
                .ok_or_else(|| invalid(format!("executable payload {id} primary tensor missing")))?;
            for check in &checks {
                verify_executable_bytes(bytes, check)?;
            }
        }
    }

    let mut core = canonical_source.core.clone();
    core.format_version = schema::FORMAT_VERSION;
    let mut core_id = [0u8; 32];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut core_id)
        .map_err(|_| invalid("generate core identity"))?;
    core.core_id = core_id.to_vec();
    core.payloads = merged_core_payloads;
    core.deployments = core_deployment_commitments;
    if let Some(target) = request.target_publisher {
        let recorded = canonical_source.core.publisher.as_ref();
        core.publisher = Some(wire::PublisherMetadata {
            namespace: target.namespace.clone(),
            official_source: target.official_source.clone(),
            development: target.development,
            license_name: recorded.map_or_else(String::new, |p| p.license_name.clone()),
            license_link: recorded.map_or_else(String::new, |p| p.license_link.clone()),
            ranks: 0,
        });
    }
    schema::validate_core(&core)?;

    let public_key: [u8; 32] = request
        .key
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| invalid("invalid signing key"))?;
    let mut builder =
        protection::EnvelopeBuilder::new(wire::CoreBody::encode_to_vec(&core), public_key, core_id)?;
    for (index, body) in encoded_deployments {
        builder.deployment(index, body)?;
    }
    for (deployment, rank, body) in encoded_ranks {
        builder.rank(deployment, rank, body)?;
    }
    let signed = builder.sign_envelope(request.key)?;

    let publisher = crate::runtime_core::Publisher {
        name: core
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default(),
        namespace: core
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default(),
        public_key,
        development: core.publisher.as_ref().is_some_and(|p| p.development),
    };
    for deployment in 0..entries.len() {
        let verified = protection::verify_with_bodies(
            &signed.manifest,
            signed.body_store(),
            std::slice::from_ref(&publisher),
            protection::Selection::Deployment {
                deployment,
                rank: None,
            },
        )?;
        verified.authorize(request.target_accepted)?;
    }

    let location_set = wire::LocationSet {
        version: schema::FORMAT_VERSION,
        locations,
        available_deployments,
        external_repositories: vec![],
    };
    schema::validate_locations(&location_set)?;
    let encoded_locations = location_set.encode_to_vec();

    if let Some(parent) = request
        .output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|e| invalid(format!("create assemble parent directory: {e}")))?;
    }
    let staging = unique_staging(request.output, "assembled")?;
    fs::create_dir(&staging).map_err(|e| invalid(format!("create assemble staging: {e}")))?;
    let result = (|| {
        install_and_verify_companions(&staging, &companion_work, progress)?;
        let publish_phase = progress.phase("Publish core", None);
        let primary = staging.join("model.safetensors");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&primary)
            .map_err(|e| invalid(format!("create assembled primary: {e}")))?;
        let mut writer = Writer::new(file, container::PAYLOAD_FORMAT)?;
        writer.add(
            reader::MANIFEST,
            signed.manifest.len() as u64,
            Source::Bytes(signed.manifest.clone()),
        )?;
        writer.add(
            reader::LOCATIONS,
            encoded_locations.len() as u64,
            Source::Bytes(encoded_locations),
        )?;
        for (sha256, bytes) in &signed.external_bodies {
            let name = reader::external_body_tensor(sha256);
            writer.add(&name, bytes.len() as u64, Source::Bytes(bytes.clone()))?;
        }
        for (name, bytes) in primary_tensors {
            writer.add(&name, bytes.len() as u64, Source::Bytes(bytes))?;
        }
        writer.finish()?;
        container::sync_file(&primary)
            .map_err(|e| invalid(format!("sync assembled primary: {e}")))?;
        // Release verification handles before publishing the directory tree.
        drop(Verified::open(&staging, None)?);
        crate::core::cache::synchronize(&staging)?;
        crate::core::cache::rename_noreplace(&staging, request.output).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                invalid(format!("destination exists: {}", request.output.display()))
            } else {
                invalid(format!("publish assembled core: {e}"))
            }
        })?;
        sync_parent(request.output)?;
        let mut payloads: Vec<PublishedPayload> = published_map.into_values().collect();
        payloads.sort_by(|left, right| left.id.cmp(&right.id));
        publish_phase.finish(format!("{} payloads", payloads.len()));
        Ok(Published {
            manifest: signed.manifest,
            payloads,
            directory: request.output.to_path_buf(),
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

/// Inputs for rewriting unsigned payload locations into external repository hints
/// without modifying signed metadata or signatures.
pub struct RelocateLocationsRequest<'a> {
    pub source: &'a Path,
    pub output: &'a Path,
    pub external_repositories: Vec<wire::ExternalRepositoryHint>,
    /// Maps each relocated payload identity to `(external_repository_id, remote_relative_path)`.
    pub relocated: BTreeMap<PayloadId, (u32, String)>,
}

/// Keylessly rewrites unsigned `flare.locations` in a directory core so selected
/// companion payloads resolve through external repository hints.
///
/// Primary tensors other than `flare.locations` are copied verbatim, preserving
/// signed bodies, signatures, `flare.metadata`, and `flare.derivations` byte-for-byte.
/// Relocated companion files are omitted from `output`; non-relocated local companion
/// files are hardlinked (with copy fallback across filesystems).
pub fn relocate_locations(request: &RelocateLocationsRequest<'_>) -> Result<()> {
    if request.output.exists() {
        return Err(invalid(format!(
            "destination exists: {}",
            request.output.display()
        )));
    }
    let verified = Verified::open(request.source, None)?;
    if !directory_form(request.source, &verified.metadata) {
        return Err(invalid(
            "relocate_locations applies only to directory cores, not packed cores",
        ));
    }

    let mut incoming_hints: BTreeMap<u32, wire::ExternalRepositoryHint> = BTreeMap::new();
    for hint in &request.external_repositories {
        schema::validate_external_repository_hint(hint)?;
        if incoming_hints.insert(hint.id, hint.clone()).is_some() {
            return Err(invalid("duplicate external repository hint id"));
        }
    }

    let mut source_by_id: BTreeMap<PayloadId, &wire::PayloadLocation> = BTreeMap::new();
    for location in &verified.metadata.locations.locations {
        let id = payload_id_from_bytes(&location.payload_id)?;
        source_by_id.insert(id, location);
    }

    let mut relocated_paths: BTreeMap<&str, PayloadId> = BTreeMap::new();
    for (payload_id, (hint_id, remote_path)) in &request.relocated {
        let Some(existing) = source_by_id.get(payload_id) else {
            return Err(invalid(format!(
                "relocated payload {payload_id} is not present in source location set"
            )));
        };
        if existing.file.is_empty() {
            return Err(invalid(format!(
                "cannot relocate primary-embedded payload {payload_id}"
            )));
        }
        if *hint_id == 0 {
            return Err(invalid(format!(
                "relocated payload {payload_id} requires a nonzero external repository hint id"
            )));
        }
        if remote_path.is_empty() {
            return Err(invalid(format!(
                "relocated payload {payload_id} requires a nonempty remote relative path"
            )));
        }
        schema::location_path(remote_path)?;
        if let Some(other) = relocated_paths.insert(remote_path.as_str(), *payload_id) {
            return Err(invalid(format!(
                "relocated payload {payload_id} remote path {remote_path:?} collides with relocated payload {other}"
            )));
        }
    }

    let mut rewritten_locations =
        Vec::with_capacity(verified.metadata.locations.locations.len());
    let mut non_relocated_repo_ids: BTreeSet<u32> = BTreeSet::new();
    let mut referenced_repo_ids: BTreeSet<u32> = BTreeSet::new();
    let mut retained_files: BTreeMap<&str, bool> = BTreeMap::new();

    for location in &verified.metadata.locations.locations {
        let id = payload_id_from_bytes(&location.payload_id)?;
        if let Some((hint_id, remote_path)) = request.relocated.get(&id) {
            referenced_repo_ids.insert(*hint_id);
            rewritten_locations.push(wire::PayloadLocation {
                payload_id: location.payload_id.clone(),
                file: remote_path.clone(),
                tensor: location.tensor.clone(),
                external_repository_id: *hint_id,
            });
        } else {
            if location.external_repository_id != 0 {
                non_relocated_repo_ids.insert(location.external_repository_id);
                referenced_repo_ids.insert(location.external_repository_id);
            }
            if !location.file.is_empty() {
                let entry = retained_files.entry(location.file.as_str()).or_insert(false);
                if location.external_repository_id == 0 {
                    *entry = true;
                }
            }
            rewritten_locations.push(location.clone());
        }
    }

    for (remote_path, payload_id) in &relocated_paths {
        if retained_files.contains_key(*remote_path) {
            return Err(invalid(format!(
                "relocated payload {payload_id} remote path {remote_path:?} collides with a retained companion path"
            )));
        }
    }

    let mut merged_hints = incoming_hints;
    for existing_hint in &verified.metadata.locations.external_repositories {
        if !non_relocated_repo_ids.contains(&existing_hint.id) {
            continue;
        }
        match merged_hints.get(&existing_hint.id) {
            Some(incoming) if incoming != existing_hint => {
                return Err(invalid(format!(
                    "external repository hint id {} collides with an existing hint",
                    existing_hint.id
                )));
            }
            Some(_) => {}
            None => {
                merged_hints.insert(existing_hint.id, existing_hint.clone());
            }
        }
    }

    let external_repositories: Vec<wire::ExternalRepositoryHint> = merged_hints
        .into_iter()
        .filter(|(id, _)| referenced_repo_ids.contains(id))
        .map(|(_, hint)| hint)
        .collect();

    let rewritten = wire::LocationSet {
        version: schema::FORMAT_VERSION,
        locations: rewritten_locations,
        available_deployments: verified.metadata.locations.available_deployments.clone(),
        external_repositories,
    };
    schema::validate_locations(&rewritten)?;
    let encoded_locations = rewritten.encode_to_vec();

    let source_root = verified
        .metadata
        .path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));

    // Resolve and validate every non-relocated local companion before staging.
    let mut files_to_link: Vec<(&str, PathBuf)> = Vec::with_capacity(retained_files.len());
    for (relative, required_local) in retained_files {
        if required_local || source_root.join(relative).symlink_metadata().is_ok() {
            let (resolved, _file) = container::open_relative(source_root, relative)?;
            files_to_link.push((relative, resolved));
        }
    }

    if let Some(parent) = request
        .output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|e| invalid(format!("create relocate parent directory: {e}")))?;
    }
    let staging = unique_staging(request.output, "relocate")?;
    fs::create_dir(&staging).map_err(|e| invalid(format!("create relocate staging: {e}")))?;
    let result = (|| {
        for (relative, source_path) in &files_to_link {
            let destination = staging.join(relative);
            if let Some(parent) = destination.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| invalid(format!("create payload directory: {e}")))?;
            }
            if fs::hard_link(source_path, &destination).is_err() {
                crate::core::cache::copy_file(source_path, &destination)
                    .map_err(|e| invalid(format!("copy payload companion: {e}")))?;
            }
        }
        let primary = staging.join("model.safetensors");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&primary)
            .map_err(|e| invalid(format!("create relocated primary: {e}")))?;
        let mut writer = Writer::new(file, verified.metadata.primary().format())?;
        for name in verified.metadata.primary().tensor_names() {
            if name == reader::LOCATIONS || name.starts_with(container::ALIGNMENT_PREFIX) {
                continue;
            }
            let slice = verified.metadata.primary().tensor(name)?;
            writer.add(name, slice.len(), Source::Slice(slice))?;
        }
        writer.add(
            reader::LOCATIONS,
            encoded_locations.len() as u64,
            Source::Bytes(encoded_locations),
        )?;
        writer.finish()?;
        container::sync_file(&primary)
            .map_err(|e| invalid(format!("sync relocated primary: {e}")))?;
        // Release verification handles before publishing the directory tree.
        drop(Verified::open(&staging, None)?);
        crate::core::cache::synchronize(&staging)?;
        crate::core::cache::rename_noreplace(&staging, request.output).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                invalid(format!("destination exists: {}", request.output.display()))
            } else {
                invalid(format!("publish relocated core: {e}"))
            }
        })?;
        sync_parent(request.output)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}


#[cfg(test)]
mod tests {
    use std::io::Write as _;
    #[cfg(feature = "frontend")]
    mod edit_tests;
    use super::super::PayloadId;
    use super::*;
    use crate::core::container::{Container, Slice, write_companion};
    use crate::core::protection::{self as protect, Selection};
    use crate::runtime_core::Publisher;
    use crate::runtime_core::wire as runtime;
    use ring::{rand::SystemRandom, signature, signature::KeyPair};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "flare-conversion-{}-{}-{tag}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct Fixture {
        directory: PathBuf,
        envelope: Vec<u8>,
        publishers: Vec<Publisher>,
        payload: Vec<u8>,
        stored: Vec<u8>,
    }

    fn authenticated_prepared_ranks(
        source: &Path,
        deployment: usize,
        publishers: &[Publisher],
    ) -> Result<Vec<PreparedRank>> {
        let metadata = Metadata::open(source)?;
        let verified = protection::verify(
            &metadata.envelope,
            publishers,
            protection::Selection::Deployment { deployment, rank: None },
        )?;
        prepared_ranks(source, &verified)
    }

    fn descriptor(id: PayloadId, bytes: &[u8]) -> wire::PayloadDescriptor {
        wire::PayloadDescriptor {
            id: id.as_bytes().to_vec(),
            nbytes: bytes.len() as u64,
        }
    }

    fn slice(id: PayloadId, nbytes: u64) -> wire::PayloadSlice {
        wire::PayloadSlice {
            payload_id: id.as_bytes().to_vec(),
            offset: 0,
            nbytes,
        }
    }

    fn use_of(id: PayloadId, nbytes: u64, role: wire::PayloadRole) -> wire::PayloadUse {
        wire::PayloadUse {
            slice: Some(slice(id, nbytes)),
            role: role as i32,
        }
    }

    fn write_companion_file(dir: &Path, relative: &str, bytes: &[u8]) {
        let path = dir.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let raw = path.with_extension("bin");
        fs::write(&raw, bytes).unwrap();
        let file = std::sync::Arc::new(File::open(&raw).unwrap());
        let payload = Slice::new(file, 0, bytes.len() as u64).unwrap();
        let mut output = File::create(&path).unwrap();
        write_companion(&mut output, &payload).unwrap();
        output.sync_all().unwrap();
    }

    fn fixture(scratch: &Scratch) -> Fixture {
        fixture_with(scratch, b"stable-weight-bytes", 19, 64)
    }

    fn fixture_with(scratch: &Scratch, payload: &[u8], owner_len: u64, locality: u64) -> Fixture {
        fixture_with_encoding(scratch, payload, owner_len, locality, true)
    }

    fn fixture_with_encoding(
        scratch: &Scratch,
        payload: &[u8],
        owner_len: u64,
        locality: u64,
        compressed_catalog: bool,
    ) -> Fixture {
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let core_id = [5u8; 32];

        let payload = payload.to_vec();
        let weights = PayloadId::of(&payload);
        let frontend = b"tokenizer-json".to_vec();
        let frontend_id = PayloadId::of(&frontend);
        let derived_len = ((owner_len as usize) / 2).max(1).min(payload.len());
        let derived = payload[..derived_len].to_vec();
        let derived_id = PayloadId::of(&derived);

        let graph_plaintext = b"graph-node-bytes".to_vec();
        let (stored, compressed) = protect::compress(&graph_plaintext).unwrap();
        let graph_id = PayloadId::of(&stored);

        let mut rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(runtime::Context::default()),
            allocations: vec![wire::Allocation {
                name: "weights".into(),
                nbytes: 4096,
                alignment: 4096,
                address: Some(0x1000_0000),
                memory: runtime::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![wire::Initializer {
                allocation: "weights".into(),
                destination_offset: 0,
                source: Some(use_of(weights, owner_len, wire::PayloadRole::Weights)),
            }],
            payloads: vec![descriptor(graph_id, &stored)],
            prepared_weights: Some(wire::PreparedWeightCatalog {
                version: 1,
                views: vec![wire::PreparedWeightView {
                    name: "layer-000".into(),
                    group: "layer".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![owner_len],
                    stride: vec![1],
                    layout_type: "packed".into(),
                    allocation: 0,
                    offset: 0,
                    nbytes: owner_len,
                    packing: Some(wire::PackingParameters {
                        format: "uint8".into(),
                        locality_tile: locality,
                        ..Default::default()
                    }),
                    sources: vec![wire::WeightSource {
                pieces: vec![],
                        piece_encoding: String::new(),
                        tensor: "weight".into(),
                        ranges: vec![wire::TensorRange {
                            begin: 0,
                            end: owner_len,
                        }],
                        concatenation_axis: 0,
                    }],
                    padding: vec![],
                    statistics_domain: "tensor".into(),
                }],
                unavailable: vec![],
            }),
            resources: vec![wire::ExecutableResource {
                resource_id: 77,
                kind: wire::ExecutableKind::Graph as i32,
                stored: Some(slice(graph_id, stored.len() as u64)),
                decoded_nbytes: graph_plaintext.len() as u64,
                chunk_nbytes: protect::CHUNK as u32,
                chunk_sha256: compressed.chunk_sha256,
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                flags: 0,
                resource: 0,
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            ..Default::default()
        };
        if compressed_catalog {
            let catalog_bytes = rank.prepared_weights.take().unwrap().encode_to_vec();
            rank.compressed_prepared_weights = Some(wire::CompressedPreparedWeightCatalog {
                zstd: protect::compress(&catalog_bytes).unwrap().0,
                decoded_nbytes: catalog_bytes.len() as u64,
            });
        }
        let rank_bytes = rank.encode_to_vec();
        let deployment = wire::DeploymentBody {
            deployment_id: "sm120-tp1".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(Default::default()),
            payloads: vec![
                descriptor(weights, &payload),
                descriptor(derived_id, &derived),
            ],
            ranks: vec![wire::RankCommitment {
                rank: 0,
                body_digest: protect::sha256(&rank_bytes).to_vec(),
            }],
            ..Default::default()
        };
        let deployment_bytes = deployment.encode_to_vec();
        let core = wire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: core_id.to_vec(),
            model_identity: "fixture".into(),
            hardware_identity: "sm120".into(),
            publisher: Some(wire::PublisherMetadata {
                namespace: "example".into(),
                official_source: "https://huggingface.co/example/model".into(),
                development: false,
                license_name: "Example".into(),
                ..Default::default()
            }),
            frontend: Some(Default::default()),
            sampling_defaults: Some(Default::default()),
            payloads: vec![descriptor(frontend_id, &frontend)],
            assets: Vec::new(),
            deployments: vec![wire::DeploymentCommitment {
                deployment_id: "sm120-tp1".into(),
                body_digest: protect::sha256(&deployment_bytes).to_vec(),
            }],
        };
        let mut builder =
            protect::EnvelopeBuilder::new(core.encode_to_vec(), public_key, core_id).unwrap();
        builder.deployment(0, deployment_bytes).unwrap();
        builder.rank(0, 0, rank_bytes).unwrap();
        let envelope = builder.sign(&key).unwrap();
        let verified = protect::verify(
            &envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert!(verified.is_executable());

        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![
                wire::PayloadLocation {
                    payload_id: weights.as_bytes().to_vec(),
                    file: "weights/layer-000.safetensors".into(),
                    tensor: COMPANION_TENSOR.into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: graph_id.as_bytes().to_vec(),
                    file: "deployments/sm120-tp1/rank-0/graphs.safetensors".into(),
                    tensor: COMPANION_TENSOR.into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: frontend_id.as_bytes().to_vec(),
                    file: String::new(),
                    tensor: "frontend.tokenizer".into(),
                    external_repository_id: 0,
                },
            ],
            available_deployments: vec!["sm120-tp1".into()],
            external_repositories: vec![],
        };

        let directory = scratch.join("directory");
        fs::create_dir_all(&directory).unwrap();
        write_companion_file(&directory, "weights/layer-000.safetensors", &payload);
        write_companion_file(
            &directory,
            "deployments/sm120-tp1/rank-0/graphs.safetensors",
            &stored,
        );
        let mut primary = Writer::new(
            File::create(directory.join("model.safetensors")).unwrap(),
            container::PAYLOAD_FORMAT,
        )
        .unwrap();
        primary
            .add(
                reader::MANIFEST,
                envelope.len() as u64,
                Source::Bytes(envelope.clone()),
            )
            .unwrap();
        let locations = locations.encode_to_vec();
        primary
            .add(
                reader::LOCATIONS,
                locations.len() as u64,
                Source::Bytes(locations),
            )
            .unwrap();
        primary
            .add(
                "frontend.tokenizer",
                frontend.len() as u64,
                Source::Bytes(frontend),
            )
            .unwrap();
        primary.finish().unwrap();
        let _ = derived;
        Fixture {
            directory,
            envelope,
            publishers: vec![publisher],
            payload,
            stored,
        }
    }

    fn tensor_bytes(container: &Container, name: &str) -> Vec<u8> {
        let slice = container.tensor(name).unwrap();
        let mut bytes = vec![0u8; slice.len() as usize];
        slice.read_at(0, &mut bytes).unwrap();
        bytes
    }

    /// The stored bytes conversion hashes: the located payloads of the
    /// selected closure, wherever they are stored.
    fn verified_bytes(verified: &Verified) -> u64 {
        verified
            .locations
            .locations
            .iter()
            .map(|location| {
                if location.file.is_empty() {
                    verified
                        .metadata
                        .primary()
                        .tensor(&location.tensor)
                        .unwrap()
                        .len()
                } else {
                    let path = verified
                        .metadata
                        .path
                        .parent()
                        .unwrap_or(Path::new("."))
                        .join(&location.file);
                    let companion = Container::open(&path).unwrap();
                    companion.tensor(COMPANION_TENSOR).unwrap().len()
                }
            })
            .sum()
    }

    /// Total size of every regular file in a directory tree.
    fn directory_bytes(root: &Path) -> u64 {
        fs::read_dir(root)
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    directory_bytes(&path)
                } else {
                    fs::metadata(path).unwrap().len()
                }
            })
            .sum()
    }

    fn verify(envelope: &[u8], fixture: &Fixture) {
        let verified = protect::verify(
            envelope,
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert!(verified.is_executable());
    }

    #[test]
    fn unpack_never_replaces_a_concurrently_created_destination() {
        let scratch = Scratch::new("unpack-no-replace");
        let fixture = fixture(&scratch);
        let packed = scratch.join("packed.safetensors");
        pack(&fixture.directory, &packed).unwrap();

        let output = scratch.join("output");
        fs::create_dir(&output).unwrap();
        fs::write(output.join("keep"), b"keep").unwrap();
        let error = unpack(&packed, &output).unwrap_err();
        assert!(error.to_string().contains("destination exists"), "{error}");
        assert_eq!(fs::read(output.join("keep")).unwrap(), b"keep");

        // A successful publication is likewise never replaced by a second
        // unpack of the same packed core.
        let fresh = scratch.join("fresh");
        unpack(&packed, &fresh).unwrap();
        let before = fs::read(fresh.join("model.safetensors")).unwrap();
        let error = unpack(&packed, &fresh).unwrap_err();
        assert!(error.to_string().contains("destination exists"), "{error}");
        assert_eq!(fs::read(fresh.join("model.safetensors")).unwrap(), before);
        // No staging tree survives a refused publication.
        let leftovers: Vec<_> = fs::read_dir(&scratch.0)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains("unpack-") || name.starts_with('.'))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    fn multi_payload_container_fixture(
        scratch: &Scratch,
    ) -> (PathBuf, Vec<u8>, Vec<u8>, Vec<u8>) {
        let base = fixture(scratch);
        let metadata = Metadata::open(&base.directory).unwrap();
        let weights_id = PayloadId::of(&base.payload);
        let graph_id = PayloadId::of(&base.stored);
        let frontend = metadata
            .primary()
            .tensor("frontend.tokenizer")
            .unwrap();
        let mut frontend_bytes = vec![0; frontend.len() as usize];
        frontend.read_at(0, &mut frontend_bytes).unwrap();
        let multi_path = base.directory.join("weights/layer.v2.safetensors");
        fs::create_dir_all(multi_path.parent().unwrap()).unwrap();
        let mut multi =
            Writer::new(File::create(&multi_path).unwrap(), container::PAYLOAD_FORMAT).unwrap();
        multi
            .add("part0", base.payload.len() as u64, Source::Bytes(base.payload.clone()))
            .unwrap();
        multi
            .add("part1", base.stored.len() as u64, Source::Bytes(base.stored.clone()))
            .unwrap();
        multi.finish().unwrap();
        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![
                wire::PayloadLocation {
                    payload_id: weights_id.as_bytes().to_vec(),
                    file: "weights/layer.v2.safetensors".into(),
                    tensor: "part0".into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: graph_id.as_bytes().to_vec(),
                    file: "weights/layer.v2.safetensors".into(),
                    tensor: "part1".into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: PayloadId::of(b"tokenizer-json").as_bytes().to_vec(),
                    file: String::new(),
                    tensor: "frontend.tokenizer".into(),
                    external_repository_id: 0,
                },
            ],
            available_deployments: vec!["sm120-tp1".into()],
            external_repositories: vec![],
        };
        let primary = base.directory.join("model.safetensors");
        let mut writer =
            Writer::new(File::create(&primary).unwrap(), container::PAYLOAD_FORMAT).unwrap();
        writer
            .add(reader::MANIFEST, base.envelope.len() as u64, Source::Bytes(base.envelope.clone()))
            .unwrap();
        writer
            .add(
                reader::LOCATIONS,
                locations.encode_to_vec().len() as u64,
                Source::Bytes(locations.encode_to_vec()),
            )
            .unwrap();
        writer
            .add("frontend.tokenizer", frontend_bytes.len() as u64, Source::Bytes(frontend_bytes))
            .unwrap();
        writer.finish().unwrap();
        (base.directory, base.envelope, base.payload, base.stored)
    }

    #[test]
    fn normalization_names_are_canonical_collision_safe_and_ancestor_safe() {
        let first = PayloadId::of(b"first normalization payload");
        let second = PayloadId::of(b"second normalization payload");
        let mut used = BTreeSet::new();
        let mut reserved = BTreeSet::new();
        assert_eq!(
            unique_companion_path("weights/layer-000.safetensors", COMPANION_TENSOR, first, &mut used)
                .unwrap(),
            "weights/layer-000.safetensors"
        );
        assert_eq!(
            packed_tensor_for("weights/layer-000.safetensors", COMPANION_TENSOR, first, &mut used, &reserved)
                .unwrap(),
            "weights.layer-000"
        );
        let name = packed_tensor_for("", "part0", first, &mut used, &reserved).unwrap();
        assert_eq!(name, "packed.part0");
        used.insert(name);
        let name = packed_tensor_for("", "part0", second, &mut used, &reserved).unwrap();
        assert_eq!(name, format!("packed.{}", second.to_hex()));
        reserved.insert("packed.part1".into());
        let name = packed_tensor_for("", "part1", first, &mut used, &reserved).unwrap();
        assert_eq!(name, format!("packed.{}", first.to_hex()));
        let mut ancestor = BTreeSet::from(["a".to_owned()]);
        let fallback =
            unique_companion_path("", "a.b", second, &mut ancestor).unwrap();
        assert_eq!(fallback, format!("packed/{}.safetensors", second.to_hex()));
        let mut dotted_used = BTreeSet::new();
        let dotted = packed_tensor_for(
            "weights/layer.v2.safetensors",
            COMPANION_TENSOR,
            first,
            &mut dotted_used,
            &reserved,
        )
        .unwrap();
        assert_eq!(dotted, format!("packed.{}", first.to_hex()));
        let mut primary_used = BTreeSet::new();
        let primary_reserved = BTreeSet::from(["weights.layer".to_owned()]);
        let collision = packed_tensor_for(
            "",
            "weights.layer",
            second,
            &mut primary_used,
            &primary_reserved,
        )
        .unwrap();
        assert!(!primary_reserved.contains(&collision));
    }

    #[test]
    fn signed_multi_payload_container_pack_unpack_preserves_bytes_and_manifest() {
        let scratch = Scratch::new("multi-payload-container");
        let (directory, envelope, weights, stored) = multi_payload_container_fixture(&scratch);
        let packed = scratch.join("multi-packed.safetensors");
        pack(&directory, &packed).unwrap();
        let packed_metadata = Metadata::open(&packed).unwrap();
        assert_eq!(packed_metadata.envelope, envelope);
        assert_eq!(
            packed_metadata
                .locations
                .locations
                .iter()
                .filter(|location| {
                    location.payload_id == PayloadId::of(&weights).as_bytes().to_vec()
                        || location.payload_id == PayloadId::of(&stored).as_bytes().to_vec()
                })
                .count(),
            2
        );
        let unpacked = scratch.join("multi-unpacked");
        unpack(&packed, &unpacked).unwrap();
        let unpacked_metadata = Metadata::open(&unpacked).unwrap();
        assert_eq!(unpacked_metadata.envelope, envelope);

        let file_backed = directory.join("file-backed-packed.safetensors");
        fs::copy(directory.join("model.safetensors"), &file_backed).unwrap();
        let file_backed_output = scratch.join("file-backed-unpacked");
        assert_eq!(form(&file_backed).unwrap(), Some(Form::Directory));
        assert!(unpack(&file_backed, &file_backed_output).is_err());
        unpack(&packed, &file_backed_output).unwrap();
        let file_backed_metadata = Metadata::open(&file_backed_output).unwrap();
        assert_eq!(file_backed_metadata.envelope, envelope);
        for (id, expected) in [
            (PayloadId::of(&weights), weights.as_slice()),
            (PayloadId::of(&stored), stored.as_slice()),
        ] {
            let location = unpacked_metadata
                .locations
                .locations
                .iter()
                .find(|location| location.payload_id == id.as_bytes().to_vec())
                .unwrap();
            let slice = if location.file.is_empty() {
                unpacked_metadata.primary().tensor(&location.tensor).unwrap()
            } else {
                let container = container::Container::open(&unpacked.join(&location.file)).unwrap();
                container.tensor(COMPANION_TENSOR).unwrap()
            };
            let mut bytes = vec![0; slice.len() as usize];
            slice.read_at(0, &mut bytes).unwrap();
            assert_eq!(bytes, expected);
        }
    }

    #[test]
    fn primary_path_and_directory_select_the_same_external_companion_form() {
        let scratch = Scratch::new("primary-form");
        let (directory, envelope, _weights, _stored) =
            multi_payload_container_fixture(&scratch);
        let primary = directory.join("model.safetensors");
        assert_eq!(form(&directory).unwrap(), Some(Form::Directory));
        assert_eq!(form(&primary).unwrap(), Some(Form::Directory));

        let from_directory = scratch.join("from-directory.safetensors");
        let from_primary = scratch.join("from-primary.safetensors");
        pack(&directory, &from_directory).unwrap();
        pack(&primary, &from_primary).unwrap();
        let directory_metadata = Metadata::open(&from_directory).unwrap();
        let primary_metadata = Metadata::open(&from_primary).unwrap();
        assert_eq!(directory_metadata.envelope, envelope);
        assert_eq!(primary_metadata.envelope, envelope);
        assert_eq!(
            directory_metadata.locations.locations,
            primary_metadata.locations.locations
        );
        assert_eq!(form(&from_directory).unwrap(), Some(Form::Packed));
        assert_eq!(form(&from_primary).unwrap(), Some(Form::Packed));
        assert!(pack(&from_primary, &scratch.join("packed-again.safetensors")).is_err());

        let unpacked = scratch.join("unpacked-from-primary");
        unpack(&from_primary, &unpacked).unwrap();
        assert_eq!(form(&unpacked).unwrap(), Some(Form::Directory));
        assert_eq!(
            form(&unpacked.join("model.safetensors")).unwrap(),
            Some(Form::Directory)
        );
        let unpacked_primary = unpacked.join("model.safetensors");
        let repacked = scratch.join("repacked-from-primary.safetensors");
        pack(&unpacked_primary, &repacked).unwrap();
        assert_eq!(Metadata::open(&repacked).unwrap().envelope, envelope);
        let verified = Verified::open(&repacked, None).unwrap();
        verified.payload_files().unwrap().verify().unwrap();

        // An explicit directory stays directory form even when every payload
        // is embedded in its primary; the primary file itself is true packed form.
        let embedded = scratch.join("embedded-directory");
        fs::create_dir(&embedded).unwrap();
        fs::copy(&from_primary, embedded.join("model.safetensors")).unwrap();
        assert_eq!(form(&embedded).unwrap(), Some(Form::Directory));
        assert_eq!(
            form(&embedded.join("model.safetensors")).unwrap(),
            Some(Form::Packed)
        );
        assert!(unpack(&embedded, &scratch.join("embedded-out")).is_err());
        pack(&embedded, &scratch.join("embedded-packed.safetensors")).unwrap();
        unpack(
            &embedded.join("model.safetensors"),
            &scratch.join("embedded-primary-out"),
        )
        .unwrap();
    }

    #[test]
    fn pack_unpack_round_trip_preserves_payload_identity_and_envelope() {
        let scratch = Scratch::new("identity-roundtrip");
        let fixture = fixture(&scratch);
        let packed = scratch.join("packed.safetensors");
        pack(&fixture.directory, &packed).unwrap();
        let manifest = Metadata::open(&packed).unwrap().envelope;
        let unpacked = scratch.join("unpacked");
        unpack(&packed, &unpacked).unwrap();
        let again = scratch.join("repacked.safetensors");
        pack(&unpacked, &again).unwrap();
        assert_eq!(
            Metadata::open(&again).unwrap().envelope,
            manifest,
            "signed envelope changed"
        );

        // Payload identities are identical under both canonical forms, and the
        // check needs no signing key.
        let first = Verified::open(&packed, None).unwrap();
        let second = Verified::open(&again, None).unwrap();
        first.payload_files().unwrap().verify().unwrap();
        second.payload_files().unwrap().verify().unwrap();
        let summary = |verified: &Verified| -> Vec<(Vec<u8>, u64)> {
            let mut payloads: Vec<(Vec<u8>, u64)> = verified
                .payload_files()
                .unwrap()
                .iter()
                .map(|(id, slice)| (id.to_vec(), slice.len()))
                .collect();
            payloads.sort();
            payloads
        };
        assert_eq!(summary(&first), summary(&second));
    }

    #[test]
    fn inline_catalog_round_trip_preserves_prepared_owners() {
        let scratch = Scratch::new("inline-catalog-roundtrip");
        let fixture = fixture_with_encoding(&scratch, b"stable-weight-bytes", 19, 64, false);
        let before = authenticated_prepared_ranks(&fixture.directory, 0, &fixture.publishers).unwrap();
        assert_eq!(before[0].owners.len(), 1);
        let packed = scratch.join("packed.safetensors");
        pack(&fixture.directory, &packed).unwrap();
        let unpacked = scratch.join("unpacked");
        unpack(&packed, &unpacked).unwrap();
        assert_eq!(Metadata::open(&unpacked).unwrap().envelope, fixture.envelope);
        let after = authenticated_prepared_ranks(&unpacked, 0, &fixture.publishers).unwrap();
        assert_eq!(before[0].owners, after[0].owners);
        let metadata = Metadata::open(&unpacked).unwrap();
        let envelope = protection::envelope(&metadata.envelope).unwrap();
        let rank = wire::RankBody::decode(envelope.ranks[0].body.as_slice()).unwrap();
        assert!(rank.prepared_weights.is_some());
        assert!(rank.compressed_prepared_weights.is_none());
    }

    #[test]
    fn reporting_writer_forwards_bytes_and_reports_each_write() {
        let mut written = 0u64;
        let mut sink = Vec::new();
        {
            let mut writer = Reporting::new(&mut sink, |count| written += count);
            writer.write_all(b"abc").unwrap();
            writer.write_all(b"defgh").unwrap();
            writer.flush().unwrap();
        }
        assert_eq!(sink, b"abcdefgh");
        assert_eq!(written, 8);
    }

    #[test]
    fn reported_pack_and_unpack_write_the_same_bytes_as_the_silent_forms() {
        let scratch = Scratch::new("reported-roundtrip");
        let fixture = fixture(&scratch);
        let silent = scratch.join("silent.safetensors");
        pack(&fixture.directory, &silent).unwrap();
        let reported = scratch.join("reported.safetensors");
        pack_with(&fixture.directory, &reported, None, &StartupProgress::silent()).unwrap();
        assert_eq!(fs::read(&silent).unwrap(), fs::read(&reported).unwrap());

        let unpacked = scratch.join("unpacked");
        unpack_with(&reported, &unpacked, None, &StartupProgress::silent()).unwrap();
        let again = scratch.join("repacked.safetensors");
        pack(&unpacked, &again).unwrap();
        assert_eq!(fs::read(&silent).unwrap(), fs::read(&again).unwrap());
    }

    #[test]
    fn reported_phases_count_physical_bytes_from_prediction_to_completion() {
        let scratch = Scratch::new("reported-counters");
        let fixture = fixture(&scratch);
        let (progress, observation) = StartupProgress::observed();

        let packed = scratch.join("packed.safetensors");
        pack_with(&fixture.directory, &packed, None, &progress).unwrap();
        let packed_len = fs::metadata(&packed).unwrap().len();
        let [verify_core, verify_data, write_packed, publish] = &observation.completed_phases()[..] else {
            panic!("pack must complete four phases");
        };
        assert_eq!(verify_core.label, "Verify core");
        assert_eq!(verify_core.detail, "metadata and commitments");
        assert_eq!(verify_data.label, "Verify stored data");
        // The phase reports the bytes it hashed: the located payloads of the
        // selected closure, whether embedded in the primary or stored in
        // companions.
        let verified = Verified::open(&fixture.directory, None).unwrap();
        let source_bytes = verified_bytes(&verified);
        assert_eq!(verify_data.total, Some(source_bytes));
        assert_eq!(verify_data.completed, source_bytes);
        assert_eq!(
            verify_data.detail,
            format!("{source_bytes} source bytes verified")
        );
        assert_eq!(write_packed.label, "Write packed core");
        assert_eq!(write_packed.total, Some(packed_len));
        assert_eq!(write_packed.completed, packed_len);
        assert_eq!(write_packed.detail, format!("{packed_len} bytes written"));
        assert_eq!(publish.label, "Publish packed core");

        let unpacked = scratch.join("unpacked");
        let after_pack = observation.completed_phases().len();
        unpack_with(&packed, &unpacked, None, &progress).unwrap();
        let unpacked_len = directory_bytes(&unpacked);
        let [verify_core, verify_data, write_companions, publish] =
            &observation.completed_phases()[after_pack..]
        else {
            panic!("unpack must complete four phases");
        };
        assert_eq!(verify_core.detail, "metadata and commitments");
        // Unpacking a packed core hashes every payload from its primary, so the
        // closure's bytes are the same set the pack direction reported.
        assert_eq!(verify_data.total, Some(source_bytes));
        assert_eq!(verify_data.completed, source_bytes);
        assert_eq!(
            verify_data.detail,
            format!("{source_bytes} source bytes verified")
        );
        assert_eq!(write_companions.label, "Write core companions");
        assert_eq!(write_companions.total, Some(unpacked_len));
        assert_eq!(write_companions.completed, unpacked_len);
        assert_eq!(
            write_companions.detail,
            format!("{unpacked_len} bytes written")
        );
        assert_eq!(publish.label, "Publish core directory");
    }

    #[test]
    fn reported_pack_counts_padding_written_between_misaligned_tensors() {
        let scratch = Scratch::new("reported-padding");
        let mut payload = vec![7u8; 3];
        payload.extend((0..9000u32).map(|value| value as u8));
        let fixture = fixture_with(&scratch, &payload, 4_096, 64);
        let (progress, observation) = StartupProgress::observed();
        let packed = scratch.join("misaligned.safetensors");
        pack_with(&fixture.directory, &packed, None, &progress).unwrap();
        let packed_len = fs::metadata(&packed).unwrap().len();
        // The misaligned tensors force the writer to insert zero padding between
        // them; the counted bytes include it, and the output contains it.
        let container = Container::open(&packed).unwrap();
        let padding: u64 = container
            .tensor_names()
            .filter(|name| name.starts_with(container::ALIGNMENT_PREFIX))
            .map(|name| container.tensor(name).unwrap().len())
            .sum();
        assert!(padding > 0);
        let logical: u64 = container
            .tensor_names()
            .filter(|name| !name.starts_with(container::ALIGNMENT_PREFIX))
            .map(|name| container.tensor(name).unwrap().len())
            .sum();
        // The first tensor's file offset is the header prefix; the file holds
        // the prefix, the logical payloads, and the inserted padding.
        let prefix = container
            .tensor_names()
            .map(|name| container.tensor(name).unwrap().offset())
            .min()
            .unwrap();
        assert_eq!(packed_len, prefix + logical + padding);
        let phase = observation
            .completed_phases()
            .into_iter()
            .find(|phase| phase.label == "Write packed core")
            .unwrap();
        assert_eq!(phase.total, Some(packed_len));
        assert_eq!(phase.completed, packed_len);
        assert_eq!(phase.detail, format!("{packed_len} bytes written"));
    }

    #[test]
    fn pack_then_unpack_preserves_signed_bytes_and_stored_executables() {
        let scratch = Scratch::new("roundtrip");
        let fixture = fixture(&scratch);
        let packed = scratch.join("packed.safetensors");
        pack(&fixture.directory, &packed).unwrap();

        let packed_container = Container::open(&packed).unwrap();
        let manifest = tensor_bytes(&packed_container, reader::MANIFEST);
        assert_eq!(manifest, fixture.envelope);
        verify(&manifest, &fixture);
        assert_eq!(
            tensor_bytes(&packed_container, "weights.layer-000"),
            fixture.payload
        );
        assert_eq!(
            tensor_bytes(&packed_container, "deployments.sm120-tp1.rank-0.graphs"),
            fixture.stored
        );

        let out = scratch.join("unpacked");
        unpack(&packed, &out).unwrap();
        let metadata = Metadata::open(&out).unwrap();
        assert_eq!(metadata.envelope, fixture.envelope);
        verify(&metadata.envelope, &fixture);
        assert_eq!(
            tensor_bytes(metadata.primary(), "frontend.tokenizer"),
            b"tokenizer-json".to_vec()
        );
        let weights = Container::open(&out.join("weights/layer-000.safetensors")).unwrap();
        assert_eq!(tensor_bytes(&weights, COMPANION_TENSOR), fixture.payload);
        let graphs =
            Container::open(&out.join("deployments/sm120-tp1/rank-0/graphs.safetensors")).unwrap();
        assert_eq!(tensor_bytes(&graphs, COMPANION_TENSOR), fixture.stored);
        // Unlocated descriptors in the fixture have no companion files written.
        assert!(!out.join("weights/stable-weight.safetensors").exists());
        assert!(!out.join("weights").read_dir().unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("stable-weight")
        }));
    }

    fn drop_location(directory: &Path, prefix: &str) {
        let primary = directory.join("model.safetensors");
        let container = Container::open(&primary).unwrap();
        let mut tensors: Vec<(String, Vec<u8>)> = Vec::new();
        for name in container.tensor_names() {
            if !name.starts_with(container::ALIGNMENT_PREFIX) && name != reader::LOCATIONS {
                tensors.push((name.to_owned(), tensor_bytes(&container, name)));
            }
        }
        let mut set =
            wire::LocationSet::decode(tensor_bytes(&container, reader::LOCATIONS).as_slice())
                .unwrap();
        drop(container);
        for location in &set.locations {
            if location.file.starts_with(prefix) && !location.file.is_empty() {
                let _ = fs::remove_file(directory.join(&location.file));
            }
        }
        set.locations
            .retain(|location| !location.file.starts_with(prefix));
        let locations = set.encode_to_vec();
        let mut writer =
            Writer::new(File::create(&primary).unwrap(), container::PAYLOAD_FORMAT).unwrap();
        for (name, bytes) in tensors {
            writer
                .add(&name, bytes.len() as u64, Source::Bytes(bytes))
                .unwrap();
        }
        writer
            .add(
                reader::LOCATIONS,
                locations.len() as u64,
                Source::Bytes(locations),
            )
            .unwrap();
        writer.finish().unwrap();
    }

    fn publish_source(
        scratch: &Scratch,
        name: &str,
        tp: u32,
        halves: &[&[u8]],
        columns: &[&[u8]],
        key: &signature::Ed25519KeyPair,
        publisher: &Publisher,
        model: &str,
        engram: bool,
    ) -> PathBuf {
        publish_source_with(
            scratch, name, tp, halves, columns, key, publisher, model, engram, None,
        )
    }

    #[derive(Clone, Copy)]
    enum EngramFixture {
        None,
        Shared,
        Tp1Shared,
        Partitioned,
        PartitionedMismatch,
    }

    const ENGRAM_HEADS: usize = 24;
    const ENGRAM_ROWS: usize = 48;
    const ENGRAM_WIDTH: usize = 256;
    const ENGRAM_SCALE_BLOCK: usize = 32;
    const ENGRAM_SCALES_PER_ROW: usize = ENGRAM_WIDTH / ENGRAM_SCALE_BLOCK;
    const ENGRAM_ROWS_PER_HEAD: usize = 2;

    fn engram_orders() -> Vec<u32> {
        let mut orders = vec![2; 8];
        orders.extend(std::iter::repeat_n(3, 8));
        orders.extend(std::iter::repeat_n(4, 8));
        orders
    }

    fn engram_tp1_offsets() -> Vec<u64> {
        (0..ENGRAM_HEADS)
            .map(|head| (head * ENGRAM_ROWS_PER_HEAD) as u64)
            .collect()
    }

    fn engram_tp2_offsets() -> Vec<u64> {
        (0..ENGRAM_HEADS)
            .map(|head| {
                ((head % 2) * (ENGRAM_ROWS / 2) + (head / 2) * ENGRAM_ROWS_PER_HEAD) as u64
            })
            .collect()
    }

    fn engram_multipliers() -> Vec<u64> {
        vec![1, 3, 5, 7]
    }

    fn engram_hash(offsets: Vec<u64>) -> wire::EngramHash {
        wire::EngramHash {
            method: wire::engram_hash::Method::XorModulo as i32,
            orders: engram_orders(),
            multipliers: engram_multipliers(),
            offsets,
            primes: vec![2; ENGRAM_HEADS],
        }
    }

    fn engram_tp1_weights() -> Vec<u8> {
        let mut weights = Vec::with_capacity(ENGRAM_ROWS * ENGRAM_WIDTH);
        for row in 0..ENGRAM_ROWS {
            for column in 0..ENGRAM_WIDTH {
                weights.push((row as u8).wrapping_mul(7).wrapping_add(column as u8));
            }
        }
        weights
    }

    fn engram_tp1_scales() -> Vec<u8> {
        let mut scales = Vec::with_capacity(ENGRAM_ROWS * ENGRAM_SCALES_PER_ROW);
        for row in 0..ENGRAM_ROWS {
            for block in 0..ENGRAM_SCALES_PER_ROW {
                scales.push((row as u8).wrapping_mul(19).wrapping_add(block as u8));
            }
        }
        scales
    }

    fn engram_tp2_shard(tp1: &[u8], row_bytes: usize, rank: usize) -> Vec<u8> {
        let rows_per_shard = ENGRAM_ROWS / 2;
        let mut shard = Vec::with_capacity(rows_per_shard * row_bytes);
        for head in (rank..ENGRAM_HEADS).step_by(2) {
            let begin = head * ENGRAM_ROWS_PER_HEAD * row_bytes;
            let end = begin + ENGRAM_ROWS_PER_HEAD * row_bytes;
            shard.extend_from_slice(&tp1[begin..end]);
        }
        shard
    }

    #[allow(deprecated)]
    fn publish_source_with(
        scratch: &Scratch,
        name: &str,
        tp: u32,
        halves: &[&[u8]],
        columns: &[&[u8]],
        key: &signature::Ed25519KeyPair,
        publisher: &Publisher,
        model: &str,
        engram: bool,
        rebuild: Option<runtime::RebuildManifest>,
    ) -> PathBuf {
        publish_source_impl(
            scratch,
            name,
            tp,
            halves,
            columns,
            key,
            publisher,
            model,
            if engram {
                EngramFixture::Shared
            } else {
                EngramFixture::None
            },
            rebuild,
        )
    }

    #[allow(deprecated)]
    fn publish_source_impl(
        scratch: &Scratch,
        name: &str,
        tp: u32,
        halves: &[&[u8]],
        columns: &[&[u8]],
        key: &signature::Ed25519KeyPair,
        publisher: &Publisher,
        model: &str,
        engram: EngramFixture,
        rebuild: Option<runtime::RebuildManifest>,
    ) -> PathBuf {
        publish_source_impl_with_alias(
            scratch,
            name,
            tp,
            halves,
            columns,
            key,
            publisher,
            model,
            engram,
            rebuild,
            false,
        )
    }

    #[allow(deprecated)]
    fn publish_source_impl_with_alias(
        scratch: &Scratch,
        name: &str,
        tp: u32,
        halves: &[&[u8]],
        columns: &[&[u8]],
        key: &signature::Ed25519KeyPair,
        publisher: &Publisher,
        model: &str,
        engram: EngramFixture,
        rebuild: Option<runtime::RebuildManifest>,
        aliased: bool,
    ) -> PathBuf {
        publish_source_full(
            scratch,
            name,
            tp,
            halves,
            columns,
            key,
            publisher,
            model,
            engram,
            None,
            rebuild,
            aliased,
        )
    }

    #[allow(deprecated)]
    #[allow(clippy::too_many_arguments)]
    fn publish_source_full(
        scratch: &Scratch,
        name: &str,
        tp: u32,
        halves: &[&[u8]],
        columns: &[&[u8]],
        key: &signature::Ed25519KeyPair,
        publisher: &Publisher,
        model: &str,
        engram: EngramFixture,
        preparation: Option<runtime::PreparationManifest>,
        rebuild: Option<runtime::RebuildManifest>,
        aliased: bool,
    ) -> PathBuf {
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };
        let root = scratch.join(name);
        fs::create_dir_all(&root).unwrap();
        let rows = halves[0].len() as u64 / 2;
        let mut ranks = Vec::new();
        for (index, half) in halves.iter().enumerate() {
            let weight = root.join(format!("weights-{index}.bin"));
            fs::write(&weight, half).unwrap();
            let graph = root.join(format!("graphs-{index}.bin"));
            fs::write(&graph, format!("graph-{tp}-{index}")).unwrap();
            let cubin = root.join(format!("cubins-{index}.bin"));
            fs::write(&cubin, format!("cubin-{tp}-{index}")).unwrap();
            let state = format!("state-{tp}-{index}").into_bytes();
            let begin = index as u64 * rows;
            let column = columns[index];
            let column_begin = if columns.len() == 1 { 0 } else { index as u64 };
            let total_rows = rows * columns.len() as u64;
            let weight_column = root.join(format!("columns-{index}.bin"));
            fs::write(&weight_column, column).unwrap();
            let rank = wire::RankBody {
                rank: index as u32,
                deployment_id: format!("sm120-tp{tp}"),
                context: Some(runtime::Context::default()),
                allocations: vec![wire::Allocation {
                    name: "weights".into(),
                    nbytes: 12288,
                    alignment: 4096,
                    address: Some(0x1000_0000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![
                    wire::Initializer {
                        allocation: "weights".into(),
                        destination_offset: 0,
                        source: Some(use_of(
                            PayloadId::of(&state),
                            state.len() as u64,
                            wire::PayloadRole::InitialState,
                        )),
                    },
                    wire::Initializer {
                        allocation: "weights".into(),
                        destination_offset: 4096,
                        source: Some(use_of(
                            PayloadId::of(half),
                            half.len() as u64,
                            wire::PayloadRole::Weights,
                        )),
                    },
                    wire::Initializer {
                        allocation: "weights".into(),
                        destination_offset: 8192,
                        source: Some(use_of(
                            PayloadId::of(column),
                            column.len() as u64,
                            wire::PayloadRole::Weights,
                        )),
                    },
                ],
                modules: vec![wire::Module {
                    name: "kernel".into(),
                    cubin: 0,
                    globals: vec![wire::ModuleGlobal {
                        symbol: "constant".into(),
                        contents: Some(use_of(
                            PayloadId::of(&state),
                            state.len() as u64,
                            wire::PayloadRole::InitialState,
                        )),
                        nbytes: state.len() as u64,
                        relocations: vec![],
                    }],
                }],
                functions: vec![wire::Function {
                    module: "kernel".into(),
                    symbol: "decode".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 1,
                    node_count: 1,
                    functions: vec![0],
                    ..Default::default()
                }],
                prepared_weights: Some(wire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![
                        wire::PreparedWeightView {
                            name: if aliased {
                                "mtp.attention['qkv_proj']".into()
                            } else {
                                "layer-000".into()
                            },
                            group: "layer".into(),
                            dtype: "uint8".into(),
                            element_bytes: 1,
                            shape: vec![rows, 2],
                            stride: vec![2, 1],
                            layout_type: "packed".into(),
                            allocation: 0,
                            offset: 4096,
                            nbytes: half.len() as u64,
                            packing: Some(wire::PackingParameters {
                                format: "uint8".into(),
                                locality_tile: 64,
                                ..Default::default()
                            }),
                            sources: vec![wire::WeightSource {
                pieces: vec![],
                                piece_encoding: String::new(),
                                tensor: "weight".into(),
                                ranges: vec![
                                    wire::TensorRange {
                                        begin,
                                        end: begin + rows,
                                    },
                                    wire::TensorRange { begin: 0, end: 2 },
                                ],
                                concatenation_axis: 0,
                            }],
                            statistics_domain: "tensor".into(),
                            padding: vec![],
                        },
                        wire::PreparedWeightView {
                            name: if aliased {
                                "mtp.attention['o_proj']".into()
                            } else {
                                "col-000".into()
                            },
                            group: "layer".into(),
                            dtype: "uint8".into(),
                            element_bytes: 1,
                            shape: vec![total_rows, if columns.len() == 1 { 2 } else { 1 }],
                            stride: vec![if columns.len() == 1 { 2 } else { 1 }, 1],
                            layout_type: "packed".into(),
                            allocation: 0,
                            offset: 8192,
                            nbytes: column.len() as u64,
                            packing: Some(wire::PackingParameters {
                                format: "uint8".into(),
                                locality_tile: 64,
                                ..Default::default()
                            }),
                            sources: vec![wire::WeightSource {
                pieces: vec![],
                                piece_encoding: String::new(),
                                tensor: "colweight".into(),
                                ranges: vec![
                                    wire::TensorRange {
                                        begin: 0,
                                        end: total_rows,
                                    },
                                    wire::TensorRange {
                                        begin: column_begin,
                                        end: column_begin + if columns.len() == 1 { 2 } else { 1 },
                                    },
                                ],
                                concatenation_axis: 0,
                            }],
                            statistics_domain: "tensor".into(),
                            padding: vec![],
                        },
                    ],
                    unavailable: vec![],
                }),
                ..Default::default()
            };
            ranks.push(PublishRank {
                body: rank,
                payloads: vec![
                    PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: if tp == 1 {
                            "weights/layer-000.safetensors".into()
                        } else {
                            format!("weights/layer-000/rank-{index}.safetensors")
                        },
                        source: crate::core::export::pin_file(&weight, half.len() as u64)
                            .unwrap()
                            .into(),
                        id: PayloadId::of(half),
                        tensor: None,
                    },
                    PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: if tp == 1 {
                            "weights/col-000.safetensors".into()
                        } else {
                            format!("weights/col-000/rank-{index}.safetensors")
                        },
                        source: crate::core::export::pin_file(
                            &weight_column,
                            column.len() as u64,
                        )
                        .unwrap()
                        .into(),
                        id: PayloadId::of(column),
                        tensor: None,
                    },
                    PublishPayload {
                        role: wire::PayloadRole::InitialState,
                        relative: format!("state/{tp}/{index}.safetensors"),
                        source: {
                            let path = root.join(format!("state-{index}.bin"));
                            fs::write(&path, &state).unwrap();
                            crate::core::export::pin_file(&path, state.len() as u64)
                                .unwrap()
                                .into()
                        },
                        id: PayloadId::of(&state),
                        tensor: None,
                    },
                ],
                resources: vec![
                    PublishResource {
                        kind: wire::ExecutableKind::Cubin,
                        path: cubin,
                        nbytes: format!("cubin-{tp}-{index}").len() as u64,
                    },
                    PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph,
                        nbytes: format!("graph-{tp}-{index}").len() as u64,
                    },
                ],
            });
        }
        let mut deployment_payloads = Vec::new();
        let mut engram_body = None;
        match engram {
            EngramFixture::None => {}
            EngramFixture::Shared => {
                let weights = b"engram-weights".to_vec();
                let scales = b"engram-scales!".to_vec();
                let weights_id = PayloadId::of(&weights);
                let scales_id = PayloadId::of(&scales);
                for (name, bytes, id, role) in [
                    (
                        "engram/weights.safetensors",
                        weights,
                        weights_id,
                        wire::PayloadRole::Weights,
                    ),
                    (
                        "engram/scales.safetensors",
                        scales,
                        scales_id,
                        wire::PayloadRole::TunedWeights,
                    ),
                ] {
                    let path = root.join(name.replace('/', "-"));
                    fs::write(&path, &bytes).unwrap();
                    deployment_payloads.push(PublishPayload {
                        role,
                        relative: name.into(),
                        source: crate::core::export::pin_file(&path, bytes.len() as u64)
                            .unwrap()
                            .into(),
                        id,
                        tensor: None,
                    });
                }
                engram_body = Some(wire::Engram {
                    token_map: vec![1, 2],
                    pad_token_id: 0,
                    compressed_vocabulary: 8,
                    tables: vec![wire::EngramTable {
                        layer: 1,
                        rows: 4,
                        embedding_width: 2,
                        scale_block: 16,
                        weights: Some(use_of(weights_id, 14, wire::PayloadRole::Weights)),
                        scales: Some(use_of(scales_id, 14, wire::PayloadRole::TunedWeights)),
                        hash: Some(wire::EngramHash {
                            method: wire::engram_hash::Method::XorModulo as i32,
                            ..Default::default()
                        }),
                        weight_buffer: "w".into(),
                        scale_buffer: "s".into(),
                        hash_buffer: "h".into(),
                        ready_event: "e".into(),
                        request_buffer: "r".into(),
                        prefetch_buffer: "p".into(),
                        encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                        global_scale: 1.0,
                        shards: vec![],
                    }],
                });
            }
            EngramFixture::Tp1Shared => {
                let weights = engram_tp1_weights();
                let scales = engram_tp1_scales();
                let weights_id = PayloadId::of(&weights);
                let scales_id = PayloadId::of(&scales);
                for (name, bytes, id, role) in [
                    (
                        "engram/tp1-weights.safetensors",
                        weights,
                        weights_id,
                        wire::PayloadRole::Weights,
                    ),
                    (
                        "engram/tp1-scales.safetensors",
                        scales,
                        scales_id,
                        wire::PayloadRole::TunedWeights,
                    ),
                ] {
                    let path = root.join(name.replace('/', "-"));
                    fs::write(&path, &bytes).unwrap();
                    deployment_payloads.push(PublishPayload {
                        role,
                        relative: name.into(),
                        source: crate::core::export::pin_file(&path, bytes.len() as u64)
                            .unwrap()
                            .into(),
                        id,
                        tensor: None,
                    });
                }
                engram_body = Some(wire::Engram {
                    token_map: vec![1, 2],
                    pad_token_id: 0,
                    compressed_vocabulary: 8,
                    tables: vec![wire::EngramTable {
                        layer: 1,
                        rows: ENGRAM_ROWS as u64,
                        embedding_width: ENGRAM_WIDTH as u32,
                        scale_block: ENGRAM_SCALE_BLOCK as u32,
                        weights: Some(use_of(
                            weights_id,
                            (ENGRAM_ROWS * ENGRAM_WIDTH) as u64,
                            wire::PayloadRole::Weights,
                        )),
                        scales: Some(use_of(
                            scales_id,
                            (ENGRAM_ROWS * ENGRAM_SCALES_PER_ROW) as u64,
                            wire::PayloadRole::TunedWeights,
                        )),
                        hash: Some(engram_hash(engram_tp1_offsets())),
                        weight_buffer: "w".into(),
                        scale_buffer: "s".into(),
                        hash_buffer: "h".into(),
                        ready_event: "e".into(),
                        request_buffer: "r".into(),
                        prefetch_buffer: "p".into(),
                        encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                        global_scale: 1.0,
                        shards: vec![],
                    }],
                });
            }
            EngramFixture::Partitioned | EngramFixture::PartitionedMismatch => {
                assert_eq!(halves.len(), 2, "partitioned Engram fixture requires TP2");
                let mismatch = matches!(engram, EngramFixture::PartitionedMismatch);
                let tp1_weights = engram_tp1_weights();
                let tp1_scales = engram_tp1_scales();
                let rows_per_shard = ENGRAM_ROWS / 2;
                let mut shards = Vec::new();
                for index in 0..halves.len() {
                    let weights = engram_tp2_shard(&tp1_weights, ENGRAM_WIDTH, index);
                    let scales = engram_tp2_shard(&tp1_scales, ENGRAM_SCALES_PER_ROW, index);
                    let weights_id = PayloadId::of(&weights);
                    let scales_id = PayloadId::of(&scales);
                    for (relative, bytes, id, role) in [
                        (
                            format!("engram/weights-rank-{index}.safetensors"),
                            weights,
                            weights_id,
                            wire::PayloadRole::Weights,
                        ),
                        (
                            format!("engram/scales-rank-{index}.safetensors"),
                            scales,
                            scales_id,
                            wire::PayloadRole::TunedWeights,
                        ),
                    ] {
                        let path = root.join(relative.replace('/', "-"));
                        fs::write(&path, &bytes).unwrap();
                        deployment_payloads.push(PublishPayload {
                            role,
                            relative: relative.into(),
                            source: crate::core::export::pin_file(&path, bytes.len() as u64)
                                .unwrap()
                                .into(),
                            id,
                            tensor: None,
                        });
                    }
                    shards.push(wire::EngramTableShard {
                        rank: index as u32,
                        first_row: (index * rows_per_shard) as u64,
                        rows: rows_per_shard as u64,
                        weights: Some(use_of(
                            weights_id,
                            (rows_per_shard * ENGRAM_WIDTH) as u64,
                            wire::PayloadRole::Weights,
                        )),
                        scales: Some(use_of(
                            scales_id,
                            (rows_per_shard * ENGRAM_SCALES_PER_ROW) as u64,
                            wire::PayloadRole::TunedWeights,
                        )),
                    });
                }
                engram_body = Some(wire::Engram {
                    token_map: vec![1, 2],
                    pad_token_id: 0,
                    compressed_vocabulary: if mismatch { 9 } else { 8 },
                    tables: vec![wire::EngramTable {
                        layer: 1,
                        rows: ENGRAM_ROWS as u64,
                        embedding_width: ENGRAM_WIDTH as u32,
                        scale_block: ENGRAM_SCALE_BLOCK as u32,
                        weights: None,
                        scales: None,
                        hash: Some(engram_hash(engram_tp2_offsets())),
                        weight_buffer: "w".into(),
                        scale_buffer: "s".into(),
                        hash_buffer: "h".into(),
                        ready_event: "e".into(),
                        request_buffer: "r".into(),
                        prefetch_buffer: "p".into(),
                        encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                        global_scale: 1.0,
                        shards,
                    }],
                });
            }
        }
        let frontend = b"tokenizer-json".to_vec();
        let frontend_id = PayloadId::of(&frontend);
        let frontend_path = root.join("frontend-tokenizer.bin");
        fs::write(&frontend_path, &frontend).unwrap();
        let template = b"chat-template".to_vec();
        let template_id = PayloadId::of(&template);
        let template_path = root.join("frontend-template.bin");
        fs::write(&template_path, &template).unwrap();
        let core = wire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: vec![7; 32],
            model_identity: model.into(),
            hardware_identity: "sm120".into(),
            publisher: Some(wire::PublisherMetadata {
                namespace: publisher.namespace.clone(),
                official_source: "https://huggingface.co/example/model".into(),
                license_name: "Example".into(),
                ..Default::default()
            }),
            frontend: Some(Default::default()),
            sampling_defaults: Some(Default::default()),
            payloads: vec![
                descriptor(frontend_id, &frontend),
                descriptor(template_id, &template),
            ],
            assets: vec![
                wire::FrontendAsset {
                    name: "tokenizer".into(),
                    payload: Some(use_of(
                        frontend_id,
                        frontend.len() as u64,
                        wire::PayloadRole::Frontend,
                    )),
                    sha256: frontend_id.as_bytes().to_vec(),
                },
                wire::FrontendAsset {
                    name: "chat_template".into(),
                    payload: Some(use_of(
                        template_id,
                        template.len() as u64,
                        wire::PayloadRole::Frontend,
                    )),
                    sha256: template_id.as_bytes().to_vec(),
                },
            ],
            deployments: vec![],
        };
        let core_id = [tp as u8; 32];
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let request = PublishRequest {
            core,
            payloads: vec![
                PublishPayload {
                    role: wire::PayloadRole::Frontend,
                    relative: String::new(),
                    source: crate::core::export::pin_file(&frontend_path, frontend.len() as u64)
                        .unwrap()
                        .into(),
                    id: frontend_id,
                    tensor: Some("frontend.tokenizer".into()),
                },
                PublishPayload {
                    role: wire::PayloadRole::Frontend,
                    relative: String::new(),
                    source: crate::core::export::pin_file(&template_path, template.len() as u64)
                        .unwrap()
                        .into(),
                    id: template_id,
                    tensor: Some("frontend.chat-template".into()),
                },
            ],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: format!("sm120-tp{tp}"),
                    architecture: vec![12, 0],
                    tensor_parallel: tp,
                    contract: Some(Default::default()),
                    engram: engram_body,
                    rebuild,
                    preparation,
                    ..Default::default()
                },
                ranks,
                payloads: deployment_payloads,
            }],
            core_id,
            public_key,
            accepted: publisher.namespace.clone(),
            no_weights: false,
        };
        crate::core::export::publish(&request, key, Destination::Directory(&root)).unwrap();
        root
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn promotion_links_unchanged_payloads_and_hashes_them_once() {
        use std::os::unix::fs::MetadataExt;
        let scratch = Scratch::new("promote-link");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let matrix: Vec<u8> = (10..18).collect();
        let full: Vec<u8> = (0..8).collect();
        let source = publish_source(
            &scratch,
            "promote-link-source",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let file_of = |metadata: &Metadata, id: PayloadId| {
            let location = metadata
                .locations
                .locations
                .iter()
                .find(|location| location.payload_id == id.as_bytes())
                .unwrap();
            metadata.path.parent().unwrap().join(&location.file)
        };
        let canonical = PayloadId::of(&full);
        let source_file = file_of(&Metadata::open(&source).unwrap(), canonical);
        let output = scratch.join("promoted");
        let (promoted, read) = container::count_payload_reads(std::slice::from_ref(&source_file), || {
            promote(
                &source,
                &output,
                std::slice::from_ref(&publisher),
                "example",
                "example",
                None,
                &key,
            )
        });
        promoted.unwrap();
        // Promotion keeps payload bytes, so the signed output links the source
        // object and hashes it once instead of verifying, copying and rehashing.
        assert_eq!(read, full.len() as u64);
        let promoted_file = file_of(&Metadata::open(&output).unwrap(), canonical);
        let (before, after) = (
            std::fs::metadata(&source_file).unwrap(),
            std::fs::metadata(&promoted_file).unwrap(),
        );
        assert_eq!((after.dev(), after.ino()), (before.dev(), before.ino()));
    }

    #[test]
    fn promotes_payload_core_with_fresh_identity() {
        let scratch = Scratch::new("promote");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let matrix: Vec<u8> = (10..18).collect();
        let full: Vec<u8> = (0..8).collect();
        let source = publish_source(
            &scratch,
            "promote-source",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let before = Metadata::open(&source).unwrap();
        let output = scratch.join("promoted");
        let promoted = promote(
            &source,
            &output,
            std::slice::from_ref(&publisher),
            "example",
            "example",
            None,
            &key,
        )
        .unwrap();
        assert!(!promoted.payloads.is_empty());
        let after = Metadata::open(&output).unwrap();
        let before_envelope = protect::envelope(&before.envelope).unwrap();
        let after_envelope = protect::envelope(&after.envelope).unwrap();
        assert_ne!(before_envelope.core_id, after_envelope.core_id);
        assert_eq!(
            before_envelope.core_body.len(),
            after_envelope.core_body.len()
        );
        let verified = protect::verify(
            &after.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let authorized = verified.authorize("example").unwrap();
        // Payload bytes survive promotion unchanged.
        let canonical = PayloadId::of(&full);
        let catalog = authorized.verified().catalog().clone();
        let files = after
            .payloads(&catalog, [canonical.as_bytes().as_slice()])
            .unwrap();
        files.verify().unwrap();
        let mut bytes = vec![0u8; full.len()];
        files
            .get(canonical.as_bytes())
            .unwrap()
            .read_at(0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, full);
        // Executables are preserved verbatim, authenticated against chunk commitments, and still decode.
        let mut before_ids = Vec::new();
        {
            let before_verified = protect::verify(
                &before.envelope,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment: 0,
                    rank: None,
                },
            )
            .unwrap();
            for resource in &before_verified.ranks()[0].resources {
                before_ids.push(resource.stored.as_ref().unwrap().payload_id.clone());
            }
        }
        let rank = &authorized.verified().ranks()[0];
        assert_eq!(rank.resources.len(), before_ids.len());
        for (resource, before_id) in rank.resources.iter().zip(before_ids) {
            let slice = resource.stored.as_ref().unwrap();
            assert_eq!(slice.payload_id, before_id);
            let payloads = after
                .payloads(&catalog, [slice.payload_id.as_slice()])
                .unwrap();
            let payload = payloads.get(&slice.payload_id).unwrap();
            let mut stored = vec![0u8; slice.nbytes as usize];
            payload.read_at(slice.offset, &mut stored).unwrap();
            let plaintext = authorized.open_resource(resource, &stored).unwrap();
            assert!(!plaintext.is_empty());
        }
    }

    #[test]
    fn promote_with_reports_verification_install_and_publication_phases() {
        let scratch = Scratch::new("promote-progress");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let rank0_weights: Vec<u8> = (0..8).collect();
        let rank1_weights: Vec<u8> = (8..16).collect();
        let col0: Vec<u8> = (16..24).collect();
        let col1: Vec<u8> = (24..32).collect();
        let source = publish_source(
            &scratch,
            "promote-progress-source",
            2,
            &[rank0_weights.as_slice(), rank1_weights.as_slice()],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );

        let (progress, observation) = StartupProgress::observed();
        let output = scratch.join("promoted");
        let published = promote_with(
            &source,
            &output,
            std::slice::from_ref(&publisher),
            "example",
            "example",
            None,
            &key,
            &progress,
        )
        .unwrap();

        let phases = observation.completed_phases();
        let labels: Vec<&str> = phases.iter().map(|phase| phase.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "Verify source core",
                "Install and verify payloads",
                "Publish core",
            ]
        );
        assert_eq!(phases[0].detail, "1 deployments");
        assert_eq!(
            phases.last().unwrap().detail,
            format!("{} payloads", published.payloads.len())
        );
    }

    #[test]
    fn combine_with_reports_verification_install_and_publication_phases() {
        let scratch = Scratch::new("combine-progress");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..16).collect();
        let half0: Vec<u8> = (0..8).collect();
        let half1: Vec<u8> = (8..16).collect();
        let col_full: Vec<u8> = (16..32).collect();
        let col0: Vec<u8> = (16..24).collect();
        let col1: Vec<u8> = (24..32).collect();
        let tp1 = publish_source(
            &scratch,
            "combine-tp1",
            1,
            &[full.as_slice()],
            &[col_full.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let tp2 = publish_source(
            &scratch,
            "combine-tp2",
            2,
            &[half0.as_slice(), half1.as_slice()],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );

        let (progress, observation) = StartupProgress::observed();
        let output = scratch.join("combined");
        let published = combine_with(
            &CombineRequest {
                sources: &[tp1, tp2],
                output: &output,
                publishers: std::slice::from_ref(&publisher),
                accepted: "example",
                target_accepted: "example",
                target_publisher: None,
                key: &key,
            },
            &progress,
        )
        .unwrap();

        let phases = observation.completed_phases();
        let labels: Vec<&str> = phases.iter().map(|phase| phase.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "Verify source cores",
                "Install and verify payloads",
                "Publish core",
            ]
        );
        assert_eq!(phases[0].detail, "2 deployments");
        assert!(phases[1].total.unwrap_or(0) > 0);
        assert_eq!(phases[1].completed, phases[1].total.unwrap());
        assert_eq!(
            phases.last().unwrap().detail,
            format!("{} payloads", published.payloads.len())
        );
    }

    fn move_core_payload_to_companion(directory: &Path, id: PayloadId) {
        let primary = directory.join("model.safetensors");
        let metadata = Metadata::open(directory).unwrap();
        let location = metadata
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == id.as_bytes().to_vec())
            .unwrap()
            .clone();
        assert!(location.file.is_empty());
        let slice = metadata.primary().tensor(&location.tensor).unwrap();
        let relative = "frontend/tokenizer.safetensors";
        let path = directory.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = File::create(&path).unwrap();
        write_companion(&mut file, &slice).unwrap();
        file.sync_all().unwrap();
        let mut tensors: Vec<(String, Vec<u8>)> = Vec::new();
        for name in metadata.primary().tensor_names() {
            if name == reader::LOCATIONS
                || name == location.tensor
                || name.starts_with(container::ALIGNMENT_PREFIX)
            {
                continue;
            }
            tensors.push((name.to_owned(), tensor_bytes(metadata.primary(), name)));
        }
        let mut set = wire::LocationSet::decode(
            tensor_bytes(metadata.primary(), reader::LOCATIONS).as_slice(),
        )
        .unwrap();
        for entry in &mut set.locations {
            if entry.payload_id == id.as_bytes().to_vec() {
                entry.file = relative.into();
                entry.tensor = container::COMPANION_TENSOR.into();
            }
        }
        let encoded = set.encode_to_vec();
        let mut writer =
            Writer::new(File::create(&primary).unwrap(), container::PAYLOAD_FORMAT).unwrap();
        for (name, bytes) in tensors {
            writer
                .add(&name, bytes.len() as u64, Source::Bytes(bytes))
                .unwrap();
        }
        writer
            .add(
                reader::LOCATIONS,
                encoded.len() as u64,
                Source::Bytes(encoded),
            )
            .unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn combine_embeds_core_payloads_that_live_in_companions() {
        let scratch = Scratch::new("frontend-companion");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let source = publish_source(
            &scratch,
            "frontend-source",
            1,
            &[(0..8u8).collect::<Vec<_>>().as_slice()],
            &[(10..18u8).collect::<Vec<_>>().as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let frontend = PayloadId::of(b"tokenizer-json");
        move_core_payload_to_companion(&source, frontend);
        let output = scratch.join("frontend-combined");
        combine(&CombineRequest {
            sources: std::slice::from_ref(&source),
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let location = metadata
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == frontend.as_bytes().to_vec())
            .unwrap();
        assert!(location.file.is_empty());
        let mut bytes = vec![0u8; 14];
        metadata
            .primary()
            .tensor(&location.tensor)
            .unwrap()
            .read_at(0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, b"tokenizer-json");
        let template = PayloadId::of(b"chat-template");
        let template_location = metadata
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == template.as_bytes().to_vec())
            .unwrap();
        assert!(template_location.file.is_empty());
        protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
    }

    #[test]
    #[allow(deprecated)]
    fn combine_preserves_independent_source_identities_but_rejects_semantic_differences() {
        let scratch = Scratch::new("rebuild-identity");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let half0 = &full[0..4];
        let half1 = &full[4..8];
        let col0 = [10u8, 12, 14, 16];
        let col1 = [11u8, 13, 15, 17];
        let rebuild = |identity: &str| runtime::RebuildManifest {
            version: 1,
            recipe: "qwen38".into(),
            source_identity: identity.into(),
            checkpoint_repository: "owner/model".into(),
            checkpoint_revision: "revision".into(),
            local_checkpoint: false,
            expert_scale_compression: Some("csf".into()),
            online_mxfp8: true,
            language_model_only: false,
            mla_compute_mode: "dense".into(),
            speculation: Some(runtime::RebuildSpeculation::default()),
            ..Default::default()
        };
        let publish_pair = |tag: &str, first: runtime::RebuildManifest, second: runtime::RebuildManifest| {
            let tp1 = publish_source_with(
                &scratch,
                &format!("{tag}-tp1"),
                1,
                &[full.as_slice()],
                &[matrix.as_slice()],
                &key,
                &publisher,
                "model",
                false,
                Some(first),
            );
            let tp2 = publish_source_with(
                &scratch,
                &format!("{tag}-tp2"),
                2,
                &[half0, half1],
                &[col0.as_slice(), col1.as_slice()],
                &key,
                &publisher,
                "model",
                false,
                Some(second),
            );
            (tp1, tp2)
        };

        let first_identity = "source-code-a";
        let second_identity = "source-code-b";
        let (tp1, tp2) = publish_pair("same-semantics", rebuild(first_identity), rebuild(second_identity));
        let combined = scratch.join("same-semantics-combined");
        combine(&CombineRequest {
            sources: &[tp1.clone(), tp2],
            output: &combined,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let metadata = Metadata::open(&combined).unwrap();
        let envelope = protect::envelope(&metadata.envelope).unwrap();
        let mut identities = BTreeMap::new();
        for deployment in &envelope.deployments {
            let body = wire::DeploymentBody::decode(deployment.body.as_slice()).unwrap();
            if let Some(rebuild) = body.rebuild {
                identities.insert(body.deployment_id, rebuild.source_identity);
            }
        }
        assert_eq!(
            identities.get("sm120-tp1").map(String::as_str),
            Some(first_identity)
        );
        assert_eq!(
            identities.get("sm120-tp2").map(String::as_str),
            Some(second_identity)
        );

        let store = crate::core::cache::Root::open(scratch.join("same-semantics-cache")).unwrap();
        let source = crate::core::cache::CoreSource::open(
            &combined,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        let entry = store.install_core(source, "model", "tp2").unwrap();
        let installed = Metadata::open(entry.directory()).unwrap();
        let installed_envelope = protect::envelope(&installed.envelope).unwrap();
        let installed_body = wire::DeploymentBody::decode(
            installed_envelope.deployments[1].body.as_slice(),
        )
        .unwrap();
        assert_eq!(
            installed_body.rebuild.unwrap().source_identity,
            second_identity
        );

        let mut legacy_json = serde_json::to_value(rebuild("same-code")).unwrap();
        legacy_json.as_object_mut().unwrap().remove("online_mxfp8_scope");
        let omitted_scope: runtime::RebuildManifest = serde_json::from_value(legacy_json).unwrap();
        assert!(omitted_scope.online_mxfp8_scope.is_empty());
        let mut explicit_scope = omitted_scope.clone();
        explicit_scope.online_mxfp8_scope = "all".into();
        assert!(rebuild_compatible(&Some(omitted_scope), &Some(explicit_scope)));

        for (label, online, scope, compatible) in [
            ("dflash-inherited-all", true, "all", true),
            ("dflash-inherited-empty-scope", true, "", true),
            ("dflash-checkpoint-body", false, "all", false),
            ("dflash-target-kda-only", true, "kda-input", false),
        ] {
            let mut implicit = rebuild("same-code");
            implicit.online_mxfp8 = online;
            implicit.online_mxfp8_scope = scope.into();
            implicit.speculation.as_mut().unwrap().method = "dflash2".into();
            let mut explicit = implicit.clone();
            explicit
                .speculation
                .as_mut()
                .unwrap()
                .draft_body_quantization = Some("mxfp8".into());
            let (tp1, tp2) = publish_pair(label, implicit, explicit);
            let output = scratch.join(&format!("{label}-combined"));
            let result = combine(&CombineRequest {
                sources: &[tp1, tp2],
                output: &output,
                publishers: std::slice::from_ref(&publisher),
                accepted: "example",
                target_accepted: "example",
                target_publisher: None,
                key: &key,
            });
            if compatible {
                result.unwrap();
                let metadata = Metadata::open(&output).unwrap();
                let envelope = protect::envelope(&metadata.envelope).unwrap();
                let recorded: BTreeSet<_> = envelope
                    .deployments
                    .iter()
                    .map(|deployment| {
                        wire::DeploymentBody::decode(deployment.body.as_slice())
                            .unwrap()
                            .rebuild
                            .unwrap()
                            .speculation
                            .unwrap()
                            .draft_body_quantization
                    })
                    .collect();
                assert_eq!(recorded, BTreeSet::from([None, Some("mxfp8".into())]));
            } else {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "source deployments disagree on checkpoint or preparation semantics"
                );
            }
        }

        let semantic_cases: [(&str, fn(&mut runtime::RebuildManifest)); 10] = [
            ("checkpoint-repository", |value| value.checkpoint_repository = "other/model".into()),
            ("checkpoint-revision", |value| value.checkpoint_revision = "other".into()),
            ("local-checkpoint", |value| value.local_checkpoint = true),
            ("recipe", |value| value.recipe = "other-recipe".into()),
            ("expert-scale-compression", |value| {
                value.expert_scale_compression = Some("native".into())
            }),
            ("online-mxfp8", |value| value.online_mxfp8 = false),
            ("online-mxfp8-scope", |value| value.online_mxfp8_scope = "kda-input".into()),
            ("draft-body-quantization", |value| {
                value.speculation.as_mut().unwrap().draft_body_quantization = Some("mxfp8".into())
            }),
            ("language-model-only", |value| value.language_model_only = true),
            ("mla-compute-mode", |value| value.mla_compute_mode = "sparse".into()),
        ];
        for (label, change) in semantic_cases {
            let first = rebuild("same-code");
            let mut second = rebuild("same-code");
            change(&mut second);
            let (tp1, tp2) = publish_pair(label, first, second);
            let output = scratch.join(&format!("{label}-combined"));
            let error = combine(&CombineRequest {
                sources: &[tp1, tp2],
                output: &output,
                publishers: std::slice::from_ref(&publisher),
                accepted: "example",
                target_accepted: "example",
                target_publisher: None,
                key: &key,
            })
            .expect_err("semantic rebuild mismatch must reject");
            assert_eq!(
                error.to_string(),
                "source deployments disagree on checkpoint or preparation semantics",
                "{label}: {error}"
            );
        }

        let first = rebuild("same-code");
        let mut second = rebuild("same-code");
        second.speculation.as_mut().unwrap().history_drafts = true;
        let (tp1, tp2) = publish_pair("speculation", first, second);
        let output = scratch.join("speculation-combined");
        let speculation_error = combine(&CombineRequest {
            sources: &[tp1, tp2],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .expect_err("speculation mismatch must reject");
        assert_eq!(
            speculation_error.to_string(),
            "source deployments disagree on checkpoint or preparation semantics",
            "speculation: {speculation_error}"
        );
    }

    #[test]
    fn multi_deployment_sources_are_preserved_and_recombine() {
        let scratch = Scratch::new("multi-source");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let half0 = &full[0..4];
        let half1 = &full[4..8];
        let col0 = [10u8, 12, 14, 16];
        let col1 = [11u8, 13, 15, 17];
        let tp1 = publish_source(
            &scratch,
            "multi-tp1",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let tp2 = publish_source(
            &scratch,
            "multi-tp2",
            2,
            &[half0, half1],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let combined = scratch.join("multi-combined");
        combine(&CombineRequest {
            sources: &[tp1, tp2],
            output: &combined,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        // A multi-deployment core is a valid combine input and promotion
        // source; neither operation may silently drop a deployment.
        let again = scratch.join("multi-again");
        combine(&CombineRequest {
            sources: std::slice::from_ref(&combined),
            output: &again,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let promoted = scratch.join("multi-promoted");
        promote(
            &combined,
            &promoted,
            std::slice::from_ref(&publisher),
            "example",
            "example",
            None,
            &key,
        )
        .unwrap();
        for artifact in [&again, &promoted] {
            let metadata = Metadata::open(artifact).unwrap();
            let ids: Vec<String> = protect::verify(
                &metadata.envelope,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment: 0,
                    rank: None,
                },
            )
            .unwrap()
            .core()
            .deployments
            .iter()
            .map(|entry| entry.deployment_id.clone())
            .collect();
            assert_eq!(ids, vec!["sm120-tp1".to_string(), "sm120-tp2".to_string()]);
            for deployment in 0..2 {
                protect::verify(
                    &metadata.envelope,
                    std::slice::from_ref(&publisher),
                    Selection::Deployment {
                        deployment,
                        rank: None,
                    },
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn packing_rejects_corrupted_payloads_without_staging_leftovers() {
        let scratch = Scratch::new("corrupt-pack");
        let fixture = fixture(&scratch);
        let companion = fixture.directory.join("weights/layer-000.safetensors");
        let mut bytes = fs::read(&companion).unwrap();
        let end = bytes.len() - 1;
        bytes[end] ^= 0xff;
        fs::write(&companion, bytes).unwrap();
        let output = scratch.join("corrupt-packed.safetensors");
        let error = pack(&fixture.directory, &output).err().unwrap().to_string();
        assert!(error.contains("content does not match"), "{error}");
        assert!(!output.exists());
        let leftovers: Vec<String> = fs::read_dir(&scratch.0)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| name.contains(".corrupt-packed.safetensors.pack-"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        // A stale staging name from an earlier process cannot block a new pack.
        fs::write(
            scratch.join(&format!(
                ".corrupt-packed.safetensors.pack-{}-0000000000000000",
                std::process::id()
            )),
            b"stale",
        )
        .unwrap();
    }

    #[test]
    fn combine_refuses_existing_output_without_polluting_it() {
        let scratch = Scratch::new("combine-guard");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let source = publish_source(
            &scratch,
            "guard-source",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let output = scratch.join("guard-output");
        combine(&CombineRequest {
            sources: std::slice::from_ref(&source),
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let primary = output.join("model.safetensors");
        let before = fs::read(&primary).unwrap();
        let error = combine(&CombineRequest {
            sources: &[source],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .err()
        .expect("existing output must be refused")
        .to_string();
        assert!(error.contains("destination exists"), "{error}");
        assert_eq!(fs::read(&primary).unwrap(), before);
        let leftovers: Vec<String> = fs::read_dir(&scratch.0)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| name.contains(".guard-output."))
            .collect();
        assert!(leftovers.is_empty(), "staging leftovers: {leftovers:?}");
    }

    #[test]
    fn promotes_across_namespaces_with_rewritten_identity() {
        let scratch = Scratch::new("cross-namespace");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let source_publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let target_publisher = Publisher {
            name: "Other".into(),
            namespace: "other".into(),
            public_key,
            development: false,
        };
        let matrix: Vec<u8> = (10..18).collect();
        let full: Vec<u8> = (0..8).collect();
        let source = publish_source(
            &scratch,
            "namespace-source",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &source_publisher,
            "model",
            false,
        );
        let output = scratch.join("namespace-promoted");
        let target = TargetPublisher {
            namespace: "other".into(),
            official_source: "https://huggingface.co/other/model".into(),
            development: false,
        };
        promote(
            &source,
            &output,
            &[source_publisher, target_publisher.clone()],
            "example",
            "other",
            Some(&target),
            &key,
        )
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let verified = protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&target_publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let publisher = verified.core().publisher.as_ref().unwrap();
        assert_eq!(publisher.namespace, "other");
        assert_eq!(
            publisher.official_source,
            "https://huggingface.co/other/model"
        );
        assert_eq!(publisher.license_name, "Example");
        assert_eq!(publisher.license_link, "");
        let authorized = verified.authorize("other").unwrap();
        let payloads = metadata
            .payloads(
                authorized.verified().catalog(),
                [PayloadId::of(&full).as_bytes().as_slice()],
            )
            .unwrap();
        payloads.verify().unwrap();
    }

    #[test]
    fn combine_packed_sources_use_readable_paths_for_bracketed_aliases() {
        let scratch = Scratch::new("combine-packed-aliases");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full = vec![0x51; 8];
        let half0 = vec![0x52; 8];
        let half1 = vec![0x53; 8];
        let matrix = vec![0x54; 8];
        let column1 = vec![0x55; 8];
        let tp1_dir = publish_source_impl_with_alias(
            &scratch,
            "alias-tp1",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::None,
            None,
            true,
        );
        let tp2_dir = publish_source_impl_with_alias(
            &scratch,
            "alias-tp2",
            2,
            &[half0.as_slice(), half1.as_slice()],
            &[matrix.as_slice(), column1.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::None,
            None,
            true,
        );
        let tp1 = scratch.join("packed-alias-tp1.safetensors");
        let tp2 = scratch.join("packed-alias-tp2.safetensors");
        pack(&tp1_dir, &tp1).unwrap();
        pack(&tp2_dir, &tp2).unwrap();
        for source in [&tp1, &tp2] {
            let metadata = Metadata::open(source).unwrap();
            assert!(metadata.locations.locations.iter().all(|location| location.file.is_empty()));
        }

        let output = scratch.join("packed-alias-combined");
        combine(&CombineRequest {
            sources: &[tp1, tp2],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let companions: Vec<_> = metadata
            .locations
            .locations
            .iter()
            .filter(|location| !location.file.is_empty())
            .collect();
        assert!(!companions.is_empty());
        for location in &companions {
            schema::location_path(&location.file).unwrap();
            container::validate_relative_path(&location.file).unwrap();
            assert!(!location.file.contains('['));
            assert!(!location.file.contains(']'));
        }
        let full_id = PayloadId::of(&full);
        let canonical = companions
            .iter()
            .find(|location| location.payload_id.as_slice() == full_id.as_bytes())
            .unwrap();
        assert_eq!(canonical.file, "weights/layer-000.safetensors");

        let selected = protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(selected.deployment().unwrap().deployment_id, "sm120-tp2");
        assert_eq!(selected.ranks().len(), 2);
        let slice = selected.ranks()[0].initializers[1]
            .source
            .as_ref()
            .unwrap()
            .slice
            .as_ref()
            .unwrap();
        let catalog = selected.catalog().clone();
        let files = metadata
            .payloads(&catalog, [slice.payload_id.as_slice()])
            .unwrap();
        files.verify().unwrap();
        let mut bytes = vec![0u8; slice.nbytes as usize];
        files
            .get(&slice.payload_id)
            .unwrap()
            .read_at(slice.offset, &mut bytes)
            .unwrap();
        assert_eq!(bytes, half0);
    }

    #[test]
    fn combines_engram_deployments_with_shared_planes() {
        let scratch = Scratch::new("combine-engram");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let half0 = &full[0..4];
        let half1 = &full[4..8];
        let col0 = [10u8, 12, 14, 16];
        let col1 = [11u8, 13, 15, 17];
        let tp1 = publish_source(
            &scratch,
            "engram-tp1",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            true,
        );
        let tp2 = publish_source(
            &scratch,
            "engram-tp2",
            2,
            &[half0, half1],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            true,
        );
        let output = scratch.join("engram-combined");
        combine(&CombineRequest {
            sources: &[tp1, tp2],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        for deployment in 0..2 {
            let verified = protect::verify(
                &metadata.envelope,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment,
                    rank: None,
                },
            )
            .unwrap();
            let body = verified.deployment().unwrap();
            let table = &body.engram.as_ref().unwrap().tables[0];
            let weights = table.weights.as_ref().unwrap().slice.as_ref().unwrap();
            assert!(
                body.payloads
                    .iter()
                    .any(|descriptor| descriptor.id == weights.payload_id),
                "deployment {deployment} must authenticate the engram descriptor"
            );
            let catalog = verified.catalog().clone();
            let files = metadata
                .payloads(&catalog, [weights.payload_id.as_slice()])
                .unwrap();
            files.verify().unwrap();
            let mut bytes = vec![0u8; weights.nbytes as usize];
            files
                .get(&weights.payload_id)
                .unwrap()
                .read_at(weights.offset, &mut bytes)
                .unwrap();
            assert_eq!(bytes, b"engram-weights");
        }
    }

    #[test]
    fn combines_tp1_shared_and_tp2_partitioned_engram_with_exact_planes() {
        let scratch = Scratch::new("combine-partitioned-engram");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let half0 = &full[0..4];
        let half1 = &full[4..8];
        let col0 = [10u8, 12, 14, 16];
        let col1 = [11u8, 13, 15, 17];
        let tp1 = publish_source_impl(
            &scratch,
            "partitioned-tp1",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::Tp1Shared,
            None,
        );
        let tp2 = publish_source_impl(
            &scratch,
            "partitioned-tp2",
            2,
            &[half0, half1],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::Partitioned,
            None,
        );
        let output = scratch.join("partitioned-engram-combined");
        combine(&CombineRequest {
            sources: &[tp1.clone(), tp2],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let tp1_selected = protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&publisher),
            protect::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let tp1_table = &tp1_selected
            .deployment()
            .unwrap()
            .engram
            .as_ref()
            .unwrap()
            .tables[0];
        assert_eq!(tp1_table.rows, ENGRAM_ROWS as u64);
        assert_eq!(tp1_table.embedding_width, ENGRAM_WIDTH as u32);
        assert_eq!(tp1_table.scale_block, ENGRAM_SCALE_BLOCK as u32);
        assert_eq!(
            tp1_table.encoding,
            wire::engram_table::Encoding::Fp8E4m3E8m0 as i32
        );
        let tp1_hash = tp1_table.hash.as_ref().unwrap();
        assert_eq!(tp1_hash.offsets, engram_tp1_offsets());
        assert_eq!(tp1_hash.orders, engram_orders());
        assert_eq!(tp1_hash.multipliers, engram_multipliers());
        assert_eq!(tp1_hash.primes, vec![2; ENGRAM_HEADS]);
        for (prime, offset) in tp1_hash.primes.iter().zip(&tp1_hash.offsets) {
            assert!(*prime >= 2);
            assert!(offset
                .checked_add(*prime)
                .is_some_and(|end| end <= tp1_table.rows));
        }
        assert!(tp1_table.shards.is_empty());
        let tp1_weights_use = tp1_table.weights.as_ref().unwrap().slice.as_ref().unwrap();
        let tp1_scales_use = tp1_table.scales.as_ref().unwrap().slice.as_ref().unwrap();
        assert_eq!(
            tp1_weights_use.nbytes,
            (ENGRAM_ROWS * ENGRAM_WIDTH) as u64
        );
        assert_eq!(
            tp1_scales_use.nbytes,
            (ENGRAM_ROWS * ENGRAM_SCALES_PER_ROW) as u64
        );
        let tp1_catalog = tp1_selected.catalog().clone();
        let tp1_files = metadata
            .payloads(
                &tp1_catalog,
                [
                    tp1_weights_use.payload_id.as_slice(),
                    tp1_scales_use.payload_id.as_slice(),
                ],
            )
            .unwrap();
        tp1_files.verify().unwrap();
        let mut tp1_weights = vec![0u8; tp1_weights_use.nbytes as usize];
        tp1_files
            .get(&tp1_weights_use.payload_id)
            .unwrap()
            .read_at(tp1_weights_use.offset, &mut tp1_weights)
            .unwrap();
        assert_eq!(tp1_weights, engram_tp1_weights());
        let mut tp1_scales = vec![0u8; tp1_scales_use.nbytes as usize];
        tp1_files
            .get(&tp1_scales_use.payload_id)
            .unwrap()
            .read_at(tp1_scales_use.offset, &mut tp1_scales)
            .unwrap();
        assert_eq!(tp1_scales, engram_tp1_scales());

        let selected = protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&publisher),
            protect::Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        let body = selected.deployment().unwrap();
        let table = &body.engram.as_ref().unwrap().tables[0];
        assert_eq!(table.rows, ENGRAM_ROWS as u64);
        assert_eq!(table.embedding_width, ENGRAM_WIDTH as u32);
        assert_eq!(table.scale_block, ENGRAM_SCALE_BLOCK as u32);
        assert_eq!(
            table.encoding,
            wire::engram_table::Encoding::Fp8E4m3E8m0 as i32
        );
        let hash = table.hash.as_ref().unwrap();
        assert_eq!(hash.offsets, engram_tp2_offsets());
        assert_eq!(hash.orders, engram_orders());
        assert_eq!(hash.multipliers, engram_multipliers());
        assert_eq!(hash.primes, vec![2; ENGRAM_HEADS]);
        assert_eq!(
            hash.orders,
            (2..=4).flat_map(|order| [order; 8]).collect::<Vec<_>>()
        );
        assert_eq!(hash.multipliers.len(), 4);
        assert!(hash.multipliers.iter().all(|multiplier| {
            *multiplier != 0
                && multiplier
                    .checked_mul(8)
                    .is_some_and(|scaled| scaled <= i64::MAX as u64)
        }));
        for (prime, offset) in hash.primes.iter().zip(&hash.offsets) {
            assert!(*prime >= 2);
            assert!(offset
                .checked_add(*prime)
                .is_some_and(|end| end <= table.rows));
        }
        assert!(table.weights.is_none());
        assert!(table.scales.is_none());
        assert_eq!(table.request_buffer, "r");
        assert_eq!(table.prefetch_buffer, "p");
        assert_eq!(table.shards.len(), 2);
        let catalog = selected.catalog().clone();
        let files = metadata
            .payloads(
                &catalog,
                table.shards.iter().flat_map(|shard| {
                    [&shard.weights, &shard.scales]
                        .into_iter()
                        .flatten()
                        .filter_map(|use_| use_.slice.as_ref().map(|slice| slice.payload_id.as_slice()))
                }),
            )
            .unwrap();
        files.verify().unwrap();
        let rows_per_shard = ENGRAM_ROWS / 2;
        for (index, shard) in table.shards.iter().enumerate() {
            assert_eq!(shard.rank, index as u32);
            assert_eq!(shard.first_row, (index * rows_per_shard) as u64);
            assert_eq!(shard.rows, rows_per_shard as u64);
            let weights = shard.weights.as_ref().unwrap().slice.as_ref().unwrap();
            let scales = shard.scales.as_ref().unwrap().slice.as_ref().unwrap();
            assert_eq!(weights.nbytes, (rows_per_shard * ENGRAM_WIDTH) as u64);
            assert_eq!(scales.nbytes, (rows_per_shard * ENGRAM_SCALES_PER_ROW) as u64);
            let mut bytes = vec![0u8; weights.nbytes as usize];
            files.get(&weights.payload_id).unwrap().read_at(0, &mut bytes).unwrap();
            assert_eq!(
                bytes,
                engram_tp2_shard(&tp1_weights, ENGRAM_WIDTH, index)
            );
            let mut bytes = vec![0u8; scales.nbytes as usize];
            files.get(&scales.payload_id).unwrap().read_at(0, &mut bytes).unwrap();
            assert_eq!(
                bytes,
                engram_tp2_shard(&tp1_scales, ENGRAM_SCALES_PER_ROW, index)
            );
        }

        let store = crate::core::cache::Root::open(scratch.join("partitioned-engram-cache")).unwrap();
        let source = crate::core::cache::CoreSource::open(
            &output,
            std::slice::from_ref(&publisher),
            protect::Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        let entry = store.install_core(source, "model", "tp2").unwrap();
        let installed = Metadata::open(entry.directory()).unwrap();
        let installed_verified = protect::verify(
            &installed.envelope,
            std::slice::from_ref(&publisher),
            protect::Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        let installed_table = &installed_verified
            .deployment()
            .unwrap()
            .engram
            .as_ref()
            .unwrap()
            .tables[0];
        assert_eq!(installed_table.rows, ENGRAM_ROWS as u64);
        assert_eq!(installed_table.shards.len(), 2);
        assert_eq!(installed_table.hash.as_ref().unwrap().offsets, engram_tp2_offsets());
        assert_eq!(
            installed_table.hash.as_ref().unwrap().multipliers,
            engram_multipliers()
        );
        let installed_catalog = installed_verified.catalog().clone();
        let installed_files = installed
            .payloads(
                &installed_catalog,
                installed_table.shards.iter().flat_map(|shard| {
                    [&shard.weights, &shard.scales]
                        .into_iter()
                        .flatten()
                        .filter_map(|use_| use_.slice.as_ref().map(|slice| slice.payload_id.as_slice()))
                }),
            )
            .unwrap();
        installed_files.verify().unwrap();
        for (index, shard) in installed_table.shards.iter().enumerate() {
            assert_eq!(shard.rank, index as u32);
            assert_eq!(shard.first_row, (index * rows_per_shard) as u64);
            assert_eq!(shard.rows, rows_per_shard as u64);
            let weights = shard.weights.as_ref().unwrap().slice.as_ref().unwrap();
            let scales = shard.scales.as_ref().unwrap().slice.as_ref().unwrap();
            let mut bytes = vec![0u8; weights.nbytes as usize];
            installed_files
                .get(&weights.payload_id)
                .unwrap()
                .read_at(0, &mut bytes)
                .unwrap();
            assert_eq!(
                bytes,
                engram_tp2_shard(&tp1_weights, ENGRAM_WIDTH, index)
            );
            let mut bytes = vec![0u8; scales.nbytes as usize];
            installed_files
                .get(&scales.payload_id)
                .unwrap()
                .read_at(0, &mut bytes)
                .unwrap();
            assert_eq!(
                bytes,
                engram_tp2_shard(&tp1_scales, ENGRAM_SCALES_PER_ROW, index)
            );
        }

        let mismatch = publish_source_impl(
            &scratch,
            "partitioned-mismatch",
            2,
            &[half0, half1],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::PartitionedMismatch,
            None,
        );
        let error = combine(&CombineRequest {
            sources: &[tp1.clone(), mismatch],
            output: &scratch.join("partitioned-mismatch-combined"),
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("source deployments disagree on engram semantics"),
            "{error}"
        );
    }

    // Exercises existing selected-closure verification for a corrupted source
    // payload. It does not claim a new publish_rank occurrence-selection bypass.
    #[test]
    fn combine_rejects_corrupted_source_payload_in_selected_closure() {
        use std::io::{Seek, SeekFrom};

        let scratch = Scratch::new("combine-corrupt-source-occurrence");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let shared = vec![0x11; 8];
        let other = vec![0x22; 8];
        let matrix = vec![0x33; 8];
        let other_column = vec![0x44; 8];
        let tp1 = publish_source_impl(
            &scratch,
            "corrupt-occurrence-tp1",
            1,
            &[shared.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::None,
            None,
        );
        let tp2 = publish_source_impl(
            &scratch,
            "corrupt-occurrence-tp2",
            2,
            &[shared.as_slice(), other.as_slice()],
            &[matrix.as_slice(), other_column.as_slice()],
            &key,
            &publisher,
            "model",
            EngramFixture::None,
            None,
        );
        let shared_id = PayloadId::of(&shared);
        let metadata = Metadata::open(&tp2).unwrap();
        let location = metadata
            .locations
            .locations
            .iter()
            .find(|location| {
                location.payload_id.as_slice() == shared_id.as_bytes() && !location.file.is_empty()
            })
            .unwrap();
        let path = metadata
            .path
            .parent()
            .unwrap()
            .join(&location.file);
        let original_len = fs::metadata(&path).unwrap().len();
        let offset = {
            let container = Container::open(&path).unwrap();
            let slice = container.tensor(&location.tensor).unwrap();
            let mut bytes = vec![0u8; shared.len()];
            slice.read_at(0, &mut bytes).unwrap();
            assert_eq!(bytes, shared);
            slice.offset()
        };
        let mut corrupt = shared.clone();
        corrupt[0] ^= 0xff;
        let mut file = OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&corrupt).unwrap();
        file.sync_all().unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), original_len);

        let output = scratch.join("corrupt-occurrence-combined");
        let error = combine(&CombineRequest {
            sources: &[tp1, tp2],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("payload content does not match its signed identity"),
            "{error}"
        );
        assert!(!output.exists());
        let output_name = output.file_name().unwrap().to_string_lossy();
        let prefix = format!(".{output_name}.");
        let leftovers: Vec<_> = fs::read_dir(&scratch.0)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name())
            .filter(|name| name.to_string_lossy().starts_with(&prefix))
            .collect();
        assert!(leftovers.is_empty(), "temporary paths remain: {leftovers:?}");
    }

    #[test]
    fn promotes_engram_payloads_unchanged() {
        let scratch = Scratch::new("promote-engram");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let matrix: Vec<u8> = (10..18).collect();
        let full: Vec<u8> = (0..8).collect();
        let source = publish_source(
            &scratch,
            "engram-source",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            true,
        );
        let before = Metadata::open(&source).unwrap();
        let before_verified = protect::verify(
            &before.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let table = &before_verified
            .deployment()
            .unwrap()
            .engram
            .as_ref()
            .unwrap()
            .tables[0];
        let weights = table.weights.as_ref().unwrap().slice.as_ref().unwrap();
        let scales = table.scales.as_ref().unwrap().slice.as_ref().unwrap();
        let weights_id = weights.payload_id.clone();
        let scales_id = scales.payload_id.clone();
        let mut weights_bytes = vec![0u8; weights.nbytes as usize];
        let mut scales_bytes = vec![0u8; scales.nbytes as usize];
        before
            .payloads(
                before_verified.catalog(),
                [weights_id.as_slice(), scales_id.as_slice()],
            )
            .unwrap()
            .get(&weights_id)
            .unwrap()
            .read_at(weights.offset, &mut weights_bytes)
            .unwrap();
        let before_files = before
            .payloads(before_verified.catalog(), [scales_id.as_slice()])
            .unwrap();
        before_files
            .get(&scales_id)
            .unwrap()
            .read_at(scales.offset, &mut scales_bytes)
            .unwrap();

        let output = scratch.join("engram-promoted");
        promote(
            &source,
            &output,
            std::slice::from_ref(&publisher),
            "example",
            "example",
            None,
            &key,
        )
        .unwrap();
        let after = Metadata::open(&output).unwrap();
        let after_verified = protect::verify(
            &after.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let table = &after_verified
            .deployment()
            .unwrap()
            .engram
            .as_ref()
            .unwrap()
            .tables[0];
        let weights = table.weights.as_ref().unwrap().slice.as_ref().unwrap();
        let scales = table.scales.as_ref().unwrap().slice.as_ref().unwrap();
        assert_eq!(weights.payload_id, weights_id);
        assert_eq!(scales.payload_id, scales_id);
        let files = after
            .payloads(
                after_verified.catalog(),
                [weights_id.as_slice(), scales_id.as_slice()],
            )
            .unwrap();
        let mut promoted_weights = vec![0u8; weights.nbytes as usize];
        let mut promoted_scales = vec![0u8; scales.nbytes as usize];
        files
            .get(&weights_id)
            .unwrap()
            .read_at(weights.offset, &mut promoted_weights)
            .unwrap();
        files
            .get(&scales_id)
            .unwrap()
            .read_at(scales.offset, &mut promoted_scales)
            .unwrap();
        assert_eq!(promoted_weights, weights_bytes);
        assert_eq!(promoted_scales, scales_bytes);
    }

    #[test]
    fn combines_multi_tp_cores_into_one_signed_artifact() {
        let scratch = Scratch::new("combine");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let half0 = &full[0..4];
        let half1 = &full[4..8];
        let col0 = [10u8, 12, 14, 16];
        let col1 = [11u8, 13, 15, 17];
        let tp1 = publish_source(
            &scratch,
            "tp1",
            1,
            &[full.as_slice()],
            &[matrix.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let tp2 = publish_source(
            &scratch,
            "tp2",
            2,
            &[half0, half1],
            &[col0.as_slice(), col1.as_slice()],
            &key,
            &publisher,
            "model",
            false,
        );
        let output = scratch.join("combined");
        let combined = combine(&CombineRequest {
            sources: &[tp2.clone(), tp1.clone()],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        assert_eq!(combined.payloads.len() > 0, true);
        let metadata = Metadata::open(&output).unwrap();
        let tp1_view = protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(tp1_view.deployment().unwrap().deployment_id, "sm120-tp1");
        let canonical_weights = PayloadId::of(&full);
        let canonical_location = metadata
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == canonical_weights.as_bytes().to_vec())
            .unwrap();
        assert_eq!(canonical_location.file, "weights/layer-000.safetensors");
        let tp2_view = protect::verify(
            &metadata.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(tp2_view.deployment().unwrap().deployment_id, "sm120-tp2");
        assert_eq!(tp2_view.ranks().len(), 2);
        // Non-canonical ranks keep their signed payload ids and direct companion locations
        // without emitting a legacy `flare.derivations` tensor.
        let catalog = tp2_view.catalog().clone();
        assert!(
            !metadata
                .primary()
                .tensor_names()
                .any(|name| name == reader::LEGACY_DERIVATIONS)
        );
        for rank in tp2_view.ranks() {
            let initializer = &rank.initializers[1];
            let slice = initializer.source.as_ref().unwrap().slice.as_ref().unwrap();
            assert_eq!(slice.offset, 0);
            assert_eq!(slice.nbytes, 4);
            assert!(
                metadata
                    .locations
                    .locations
                    .iter()
                    .any(|location| location.payload_id == slice.payload_id),
                "TP2 payload must be installed directly without derivations"
            );
        }
        assert!(
            !metadata
                .primary()
                .tensor_names()
                .any(|name| name == reader::LEGACY_DERIVATIONS)
        );
        for rank in tp2_view.ranks() {
            for (index, expected) in [
                (
                    1usize,
                    if rank.rank == 0 {
                        full[0..4].to_vec()
                    } else {
                        full[4..8].to_vec()
                    },
                ),
                (
                    2usize,
                    if rank.rank == 0 {
                        col0.to_vec()
                    } else {
                        col1.to_vec()
                    },
                ),
            ] {
                let id = PayloadId::from_bytes(
                    rank.initializers[index]
                        .source
                        .as_ref()
                        .unwrap()
                        .slice
                        .as_ref()
                        .unwrap()
                        .payload_id
                        .as_slice()
                        .try_into()
                        .unwrap(),
                );
                let payloads = metadata
                    .payloads(&catalog, [id.as_bytes().as_slice()])
                    .unwrap();
                let mut actual = vec![0u8; expected.len()];
                payloads.get(id.as_bytes()).unwrap().read_at(0, &mut actual).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(PayloadId::of(&expected), id);
            }
        }
        // Select only TP2 through the cache install path; materialized target payloads must be
        // resolved through each rank's signed initializer slice and match the exported shard.
        let cache_root = scratch.join("tp2-cache");
        let root = crate::core::cache::Root::open(&cache_root).unwrap();
        let source = crate::core::cache::CoreSource::open(
            &output,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        let entry = root.install_core(source, "model", "tp2").unwrap();
        let installed = Metadata::open(entry.directory()).unwrap();
        let view = protect::verify(
            &installed.envelope,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 1,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(view.deployment().unwrap().deployment_id, "sm120-tp2");
        for rank in view.ranks() {
            for (index, expected) in [
                (
                    1usize,
                    if rank.rank == 0 { full[0..4].to_vec() } else { full[4..8].to_vec() },
                ),
                (
                    2usize,
                    if rank.rank == 0 { col0.to_vec() } else { col1.to_vec() },
                ),
            ] {
                let slice = rank.initializers[index]
                    .source.as_ref().unwrap().slice.as_ref().unwrap();
                let id = PayloadId::from_bytes(slice.payload_id.as_slice().try_into().unwrap());
                assert_eq!(id, PayloadId::of(&expected));
                let location = installed
                    .locations
                    .locations
                    .iter()
                    .find(|location| location.payload_id == slice.payload_id)
                    .unwrap_or_else(|| panic!("install lacks rank {} initializer {index}", rank.rank));
                let payload = if location.file.is_empty() {
                    installed.primary().tensor(&location.tensor).unwrap()
                } else {
                    entry.payload(&location.file).unwrap()
                };
                let mut bytes = vec![0u8; slice.nbytes as usize];
                payload.read_at(slice.offset, &mut bytes).unwrap();
                assert_eq!(
                    bytes, expected,
                    "rank {} initializer {index} must bind its exported shard",
                    rank.rank
                );
            }
        }
    }

    #[test]
    fn selected_closures_do_not_require_unselected_payloads() {
        let scratch = Scratch::new("selection");
        let fixture = fixture(&scratch);
        drop_location(&fixture.directory, "deployments/");
        assert!(pack(&fixture.directory, &scratch.join("all.safetensors")).is_err());
        assert!(
            pack_selected(
                &fixture.directory,
                &scratch.join("dep0.safetensors"),
                Some(&[0])
            )
            .is_err()
        );
        let packed = scratch.join("selected.safetensors");
        pack_selected(&fixture.directory, &packed, Some(&[])).unwrap();
        let container = Container::open(&packed).unwrap();
        verify(&tensor_bytes(&container, reader::MANIFEST), &fixture);
        let unpacked = scratch.join("selected-directory");
        unpack_selected(&packed, &unpacked, Some(&[])).unwrap();
        assert!(Metadata::open(&unpacked).is_ok());
    }

    #[test]
    fn existing_outputs_are_never_removed_by_a_failed_conversion() {
        let scratch = Scratch::new("guard");
        let fixture = fixture(&scratch);
        let sentinel = b"existing user core".to_vec();

        let packed = scratch.join("packed.safetensors");
        fs::write(&packed, &sentinel).unwrap();
        assert!(pack(&fixture.directory, &packed).is_err());
        assert_eq!(fs::read(&packed).unwrap(), sentinel);

        let source = scratch.join("source-packed.safetensors");
        pack(&fixture.directory, &source).unwrap();
        let out = scratch.join("existing-directory");
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join("model.safetensors"), &sentinel).unwrap();
        assert!(unpack(&source, &out).is_err());
        assert_eq!(fs::read(out.join("model.safetensors")).unwrap(), sentinel);
    }

    #[test]
    fn tampered_payload_and_incomplete_closure_fail_closed() {
        let scratch = Scratch::new("tamper");
        let tampered = fixture(&scratch);
        let companion = tampered.directory.join("weights/layer-000.safetensors");
        let mut bytes = fs::read(&companion).unwrap();
        let end = bytes.len() - 1;
        bytes[end] ^= 0xff;
        fs::write(&companion, bytes).unwrap();
        assert!(pack(&tampered.directory, &scratch.join("bad.safetensors")).is_err());
        assert!(!scratch.join("bad.safetensors").exists());

        // Drop the required weights location so the selected closure is incomplete.
        let closure_scratch = Scratch::new("closure");
        let clean = fixture(&closure_scratch);
        let primary_path = clean.directory.join("model.safetensors");
        let container = Container::open(&primary_path).unwrap();
        let mut tensors: Vec<(String, Vec<u8>)> = Vec::new();
        for name in container.tensor_names() {
            if !name.starts_with(container::ALIGNMENT_PREFIX) && name != reader::LOCATIONS {
                tensors.push((name.to_owned(), tensor_bytes(&container, name)));
            }
        }
        drop(container);
        let mut set = wire::LocationSet::decode(
            wire::LocationSet::decode(
                tensor_bytes(&Container::open(&primary_path).unwrap(), reader::LOCATIONS)
                    .as_slice(),
            )
            .unwrap()
            .encode_to_vec()
            .as_slice(),
        )
        .unwrap();
        set.locations.retain(|location| {
            location.tensor != COMPANION_TENSOR || !location.file.starts_with("weights/")
        });
        let rewritten = set.encode_to_vec();
        let mut writer = Writer::new(
            File::create(&primary_path).unwrap(),
            container::PAYLOAD_FORMAT,
        )
        .unwrap();
        for (name, bytes) in tensors {
            if name == reader::LOCATIONS {
                continue;
            }
            writer
                .add(&name, bytes.len() as u64, Source::Bytes(bytes))
                .unwrap();
        }
        writer
            .add(
                reader::LOCATIONS,
                rewritten.len() as u64,
                Source::Bytes(rewritten),
            )
            .unwrap();
        writer.finish().unwrap();
        assert!(pack(&clean.directory, &scratch.join("closure.safetensors")).is_err());
    }

    #[test]
    #[allow(deprecated)]
    fn rebuild_manifest_row_shard_prefill_defaults_false_for_legacy_json_and_round_trips() {
        let mut legacy = serde_json::to_value(runtime::RebuildManifest::default()).unwrap();
        assert!(legacy.as_object_mut().unwrap().remove("row_shard_prefill").is_some());
        let omitted: runtime::RebuildManifest = serde_json::from_value(legacy).unwrap();
        assert!(!omitted.row_shard_prefill);

        let mut enabled = omitted.clone();
        enabled.row_shard_prefill = true;
        let decoded = runtime::RebuildManifest::decode(enabled.encode_to_vec().as_slice()).unwrap();
        assert!(decoded.row_shard_prefill);
        assert!(rebuild_compatible(&Some(omitted), &Some(decoded)));
    }

    #[test]
    #[allow(deprecated)]
    fn combine_supports_preparation_manifest_and_cross_version_legacy_rebuild() {
        let scratch = Scratch::new("preparation-combine");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let full: Vec<u8> = (0..8).collect();
        let matrix: Vec<u8> = (10..18).collect();
        let half0 = &full[0..4];
        let half1 = &full[4..8];
        let col0 = [10u8, 12, 14, 16];
        let col1 = [11u8, 13, 15, 17];

        let legacy_tp1 = runtime::RebuildManifest {
            version: 1,
            recipe: "qwen38".into(),
            source_identity: "legacy-source".into(),
            checkpoint_repository: "owner/model".into(),
            checkpoint_revision: "revision".into(),
            online_mxfp8: true,
            mla_compute_mode: "auto".into(),
            speculation: Some(runtime::RebuildSpeculation {
                method: "dflash2".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let modern_tp2 = runtime::PreparationManifest {
            version: crate::runtime_core::PREPARATION_MANIFEST_VERSION,
            recipe: "qwen38".into(),
            source_identity: "modern-source".into(),
            checkpoint_repository: "owner/model".into(),
            checkpoint_revision: "revision".into(),
            local_checkpoint: false,
            reproduction_args: vec!["ignition".into(), "export".into(), "owner/model@revision".into()],
            parameters: vec![
                runtime::PreparationParameter {
                    key: "future_deployment_flag".into(),
                    scope: runtime::PreparationParameterScope::Deployment as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::BoolValue(true)),
                    }),
                },
                runtime::PreparationParameter {
                    key: "language_model_only".into(),
                    scope: runtime::PreparationParameterScope::Combine as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::BoolValue(false)),
                    }),
                },
                runtime::PreparationParameter {
                    key: "mla_compute_mode".into(),
                    scope: runtime::PreparationParameterScope::Combine as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::StringValue("auto".into())),
                    }),
                },
                runtime::PreparationParameter {
                    key: "online_mxfp8".into(),
                    scope: runtime::PreparationParameterScope::TargetWeight as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::BoolValue(true)),
                    }),
                },
                runtime::PreparationParameter {
                    key: "online_mxfp8_scope".into(),
                    scope: runtime::PreparationParameterScope::TargetWeight as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::StringValue("all".into())),
                    }),
                },
                runtime::PreparationParameter {
                    key: "speculation.draft_body_quantization".into(),
                    scope: runtime::PreparationParameterScope::DraftWeight as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::StringValue("mxfp8".into())),
                    }),
                },
                runtime::PreparationParameter {
                    key: "speculation.has_draft".into(),
                    scope: runtime::PreparationParameterScope::DraftWeight as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::BoolValue(true)),
                    }),
                },
                runtime::PreparationParameter {
                    key: "speculation.method".into(),
                    scope: runtime::PreparationParameterScope::DraftWeight as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::StringValue("dflash2".into())),
                    }),
                },
                runtime::PreparationParameter {
                    key: "speculation.vocabulary_parallel_sampling".into(),
                    scope: runtime::PreparationParameterScope::Combine as i32,
                    value: Some(runtime::PreparationValue {
                        value: Some(runtime::preparation_value::Value::BoolValue(false)),
                    }),
                },
            ],
        };

        let tp1 = publish_source_full(
            &scratch, "cross-tp1", 1, &[full.as_slice()], &[matrix.as_slice()],
            &key, &publisher, "model", EngramFixture::None, None, Some(legacy_tp1), false,
        );
        let tp2 = publish_source_full(
            &scratch, "cross-tp2", 2, &[half0, half1], &[col0.as_slice(), col1.as_slice()],
            &key, &publisher, "model", EngramFixture::None, Some(modern_tp2.clone()), None, false,
        );
        let combined = scratch.join("cross-combined");
        combine(&CombineRequest {
            sources: &[tp1.clone(), tp2],
            output: &combined,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();

        let metadata = Metadata::open(&combined).unwrap();
        let envelope = protect::envelope(&metadata.envelope).unwrap();
        let tp1_body = wire::DeploymentBody::decode(envelope.deployments[0].body.as_slice()).unwrap();
        let tp2_body = wire::DeploymentBody::decode(envelope.deployments[1].body.as_slice()).unwrap();
        assert!(tp1_body.rebuild.is_some() && tp1_body.preparation.is_none());
        assert!(tp2_body.rebuild.is_none() && tp2_body.preparation.as_ref() == Some(&modern_tp2));

        // A different drafter method must reject combination.
        let mut wrong_method = modern_tp2.clone();
        wrong_method
            .parameters
            .iter_mut()
            .find(|p| p.key == "speculation.method")
            .unwrap()
            .value = Some(runtime::PreparationValue {
            value: Some(runtime::preparation_value::Value::StringValue("mtp".into())),
        });
        let tp2_wrong_method = publish_source_full(
            &scratch, "cross-tp2-wrong-method", 2, &[half0, half1], &[col0.as_slice(), col1.as_slice()],
            &key, &publisher, "model", EngramFixture::None, Some(wrong_method), None, false,
        );
        let method_error = combine(&CombineRequest {
            sources: &[tp1.clone(), tp2_wrong_method],
            output: &scratch.join("cross-wrong-method-combined"),
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert!(method_error.to_string().contains("preparation semantics"), "{method_error}");

        // A new semantic Ignition parameter in Combine scope must match across deployments.
        let mut mismatch = modern_tp2;
        mismatch.parameters.push(runtime::PreparationParameter {
            key: "z_future_semantic_flag".into(),
            scope: runtime::PreparationParameterScope::Combine as i32,
            value: Some(runtime::PreparationValue {
                value: Some(runtime::preparation_value::Value::StringValue("custom".into())),
            }),
        });
        let tp2_mismatch = publish_source_full(
            &scratch, "cross-tp2-mismatch", 2, &[half0, half1], &[col0.as_slice(), col1.as_slice()],
            &key, &publisher, "model", EngramFixture::None, Some(mismatch), None, false,
        );
        let error = combine(&CombineRequest {
            sources: &[tp1, tp2_mismatch],
            output: &scratch.join("cross-mismatch-combined"),
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "source deployments disagree on checkpoint or preparation semantics"
        );
    }

    #[test]
    fn pack_unpack_and_combine_preserve_external_extents_payloads() {
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };

        let scratch = Scratch::new("external-extents-conversion");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let mut dir_bytes = Vec::with_capacity(24);
        dir_bytes.extend_from_slice(&0u32.to_le_bytes());
        dir_bytes.extend_from_slice(&0u32.to_le_bytes());
        dir_bytes.extend_from_slice(&0u64.to_le_bytes());
        dir_bytes.extend_from_slice(&4096u64.to_le_bytes());
        let dir_id = PayloadId::of(&dir_bytes);
        let seg_bytes = vec![0x5Au8; 4096];
        let seg_id = PayloadId::of(&seg_bytes);

        let publish_source = |name: &str, dep_id: &str, seed: u8, include_extents: bool| {
            let root = scratch.join(name);
            fs::create_dir_all(&root).unwrap();
            let weight_bytes = vec![seed; 64];
            let weight_id = PayloadId::of(&weight_bytes);
            let weight_path = root.join("weights.bin");
            let cubin_path = root.join("cubin.bin");
            let graph_path = root.join("graph.bin");
            fs::write(&weight_path, &weight_bytes).unwrap();
            fs::write(&cubin_path, b"cubin").unwrap();
            fs::write(&graph_path, b"graph").unwrap();
            let mut payloads = vec![PublishPayload {
                role: wire::PayloadRole::Weights,
                relative: "weights/layer-0.safetensors".into(),
                source: crate::core::export::pin_file(&weight_path, weight_bytes.len() as u64)
                    .unwrap()
                    .into(),
                id: weight_id,
                tensor: None,
            }];
            let external_extents = if include_extents {
                let dir_path = root.join("ext-dir.bin");
                let seg_path = root.join("ext-seg.bin");
                fs::write(&dir_path, &dir_bytes).unwrap();
                fs::write(&seg_path, &seg_bytes).unwrap();
                payloads.push(PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: format!("deployments/{dep_id}/rank-0/extents-experts-dir.safetensors"),
                    source: crate::core::export::pin_file(&dir_path, dir_bytes.len() as u64)
                        .unwrap()
                        .into(),
                    id: dir_id,
                    tensor: None,
                });
                payloads.push(PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: "weights/extents-experts-seg-0.safetensors".into(),
                    source: crate::core::export::pin_file(&seg_path, seg_bytes.len() as u64)
                        .unwrap()
                        .into(),
                    id: seg_id,
                    tensor: None,
                });
                vec![wire::ExternalExtentTable {
                    channel: "experts".into(),
                    directory: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: dir_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: dir_bytes.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                    segments: vec![wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: seg_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: seg_bytes.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }],
                }]
            } else {
                vec![]
            };
            let rank = wire::RankBody {
                rank: 0,
                deployment_id: dep_id.into(),
                context: Some(runtime::Context::default()),
                allocations: vec![wire::Allocation {
                    name: "weights".into(),
                    nbytes: 64,
                    alignment: 256,
                    address: Some(0x1000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![wire::Initializer {
                    allocation: "weights".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: weight_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: weight_bytes.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                }],
                modules: vec![wire::Module {
                    name: "kernel".into(),
                    cubin: 0,
                    globals: vec![],
                }],
                functions: vec![wire::Function {
                    module: "kernel".into(),
                    symbol: "decode".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 1,
                    node_count: 1,
                    functions: vec![0],
                    ..Default::default()
                }],
                external_extents,
                ..Default::default()
            };
            let out_dir = scratch.join(&format!("{name}-core"));
            fs::create_dir_all(&out_dir).unwrap();
            let request = PublishRequest {
                core: wire::CoreBody {
                    model_identity: "example/extents-model".into(),
                    hardware_identity: "sm120".into(),
                    frontend: Some(runtime::FrontendSettings::default()),
                    sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                    publisher: Some(wire::PublisherMetadata {
                        namespace: "example".into(),
                        official_source: "https://huggingface.co/example/extents-model".into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                payloads: vec![],
                deployments: vec![PublishDeployment {
                    body: wire::DeploymentBody {
                        deployment_id: dep_id.into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 1,
                        contract: Some(runtime::ServingContract::default()),
                        ..Default::default()
                    },
                    ranks: vec![PublishRank {
                        body: rank,
                        payloads,
                        resources: vec![
                            PublishResource {
                                kind: wire::ExecutableKind::Cubin,
                                path: cubin_path,
                                nbytes: 5,
                            },
                            PublishResource {
                                kind: wire::ExecutableKind::Graph,
                                path: graph_path,
                                nbytes: 5,
                            },
                        ],
                    }],
                    payloads: vec![],
                }],
                core_id: [seed; 32],
                public_key,
                accepted: "example".into(),
                no_weights: false,
            };
            crate::core::export::publish(&request, &key, Destination::Directory(&out_dir)).unwrap();
            out_dir
        };

        let first = publish_source("src-a", "sm120-tp1-a", 11, true);
        let second = publish_source("src-b", "sm120-tp1-b", 22, true);

        // 1. Keyless pack and unpack must preserve external_extents locations and bytes.
        let packed = scratch.join("packed.safetensors");
        pack(&first, &packed).unwrap();
        let unpacked = scratch.join("unpacked");
        unpack(&packed, &unpacked).unwrap();
        let unpacked_verified = Verified::open(&unpacked, None).unwrap();
        let unpacked_files = unpacked_verified.payload_files().unwrap();
        unpacked_files.verify().unwrap();
        assert_eq!(unpacked_files.get(dir_id.as_bytes()).unwrap().len(), dir_bytes.len() as u64);
        assert_eq!(unpacked_files.get(seg_id.as_bytes()).unwrap().len(), seg_bytes.len() as u64);

        // 2. `combine` must copy external_extents payloads into PublishRank.payloads and pass validation.
        let combined = scratch.join("combined");
        combine(&CombineRequest {
            sources: &[first.clone(), second.clone()],
            output: &combined,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();

        let metadata = Metadata::open(&combined).unwrap();
        for deployment in 0..2 {
            let verified = protect::verify_metadata(
                &metadata,
                std::slice::from_ref(&publisher),
                protect::Selection::Deployment {
                    deployment,
                    rank: None,
                },
            )
            .unwrap();
            let required = reader::required_payloads(&verified).unwrap();
            assert!(required.contains(dir_id.as_bytes().as_slice()));
            assert!(required.contains(seg_id.as_bytes().as_slice()));
            let files = metadata
                .payloads(verified.catalog(), required.iter().map(Vec::as_slice))
                .unwrap();
            files.verify().unwrap();
            let mut got_dir = vec![0u8; dir_bytes.len()];
            files.get(dir_id.as_bytes()).unwrap().read_at(0, &mut got_dir).unwrap();
            assert_eq!(got_dir, dir_bytes);
            let mut got_seg = vec![0u8; seg_bytes.len()];
            files.get(seg_id.as_bytes()).unwrap().read_at(0, &mut got_seg).unwrap();
            assert_eq!(got_seg, seg_bytes);
        }
    }

    #[test]
    fn pack_unpack_and_combine_deduplicate_strided_initializers_with_external_extents() {
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };

        let scratch = Scratch::new("strided-combine");
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };

        // Shared 4 KiB-aligned slab payload: 4 records * 4096 B (each: 2048 B w1, 1024 B w2, 1024 B tail pad).
        let shared_slab: Vec<u8> = (0..(4 * 4096)).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let slab_id = PayloadId::of(&shared_slab);
        let small_weights: Vec<u8> = (0..64).map(|i| (i as u8).wrapping_mul(3)).collect();
        let small_id = PayloadId::of(&small_weights);
        let mut dir_bytes = Vec::with_capacity(24);
        dir_bytes.extend_from_slice(&0u32.to_le_bytes());
        dir_bytes.extend_from_slice(&0u32.to_le_bytes());
        dir_bytes.extend_from_slice(&0u64.to_le_bytes());
        dir_bytes.extend_from_slice(&(shared_slab.len() as u64).to_le_bytes());
        let dir_id = PayloadId::of(&dir_bytes);

        let write_blob = |name: &str, data: &[u8]| -> PathBuf {
            let p = scratch.join(name);
            fs::write(&p, data).unwrap();
            p
        };

        let publish_one = |name: &str, dep_id: &str, seed: u8, pooled: bool| -> PathBuf {
            let cubin_path = write_blob(&format!("{name}.cubin"), b"CUBIN");
            let graph_path = write_blob(&format!("{name}.graph"), b"GRAPH");
            let small_path = write_blob(&format!("{name}.small"), &small_weights);
            let slab_path = write_blob(&format!("{name}.slab"), &shared_slab);
            let mut payloads = vec![
                PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: "weights/small.safetensors".into(),
                    source: crate::core::export::pin_file(&small_path, small_weights.len() as u64)
                        .unwrap()
                        .into(),
                    id: small_id,
                    tensor: None,
                },
                PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: "weights/extents-000.safetensors".into(),
                    source: crate::core::export::pin_file(&slab_path, shared_slab.len() as u64)
                        .unwrap()
                        .into(),
                    id: slab_id,
                    tensor: None,
                },
            ];
            let mut allocations = vec![wire::Allocation {
                name: "small".into(),
                nbytes: 64,
                alignment: 256,
                address: Some(0x1000),
                memory: runtime::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }];
            let mut strided_initializers = Vec::new();
            let mut external_extents = Vec::new();
            if pooled {
                let dir_path = write_blob(&format!("{name}.dir"), &dir_bytes);
                payloads.push(PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: format!("deployments/{dep_id}/rank-0/extents-dir.safetensors"),
                    source: crate::core::export::pin_file(&dir_path, dir_bytes.len() as u64)
                        .unwrap()
                        .into(),
                    id: dir_id,
                    tensor: None,
                });
                external_extents.push(wire::ExternalExtentTable {
                    channel: "experts".into(),
                    directory: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: dir_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: dir_bytes.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                    segments: vec![wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: slab_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: shared_slab.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }],
                });
            } else {
                allocations.push(wire::Allocation {
                    name: "w1".into(),
                    nbytes: 4 * 2048,
                    alignment: 256,
                    address: Some(0x10_0000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                });
                allocations.push(wire::Allocation {
                    name: "w2".into(),
                    nbytes: 4 * 1024,
                    alignment: 256,
                    address: Some(0x20_0000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                });
                strided_initializers.push(wire::StridedInitializer {
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: slab_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: shared_slab.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                    record_stride: 4096,
                    record_count: 4,
                    fields: vec![
                        wire::StridedField {
                            allocation: "w1".into(),
                            destination_offset: 0,
                            destination_stride: 2048,
                            source_offset: 0,
                            nbytes: 2048,
                            inner_count: 0,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        wire::StridedField {
                            allocation: "w2".into(),
                            destination_offset: 0,
                            destination_stride: 1024,
                            source_offset: 2048,
                            nbytes: 1024,
                            inner_count: 0,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                    ],
                });
            }
            let rank = wire::RankBody {
                rank: 0,
                deployment_id: dep_id.into(),
                context: Some(runtime::Context::default()),
                allocations,
                initializers: vec![wire::Initializer {
                    allocation: "small".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: small_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: small_weights.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                }],
                strided_initializers,
                modules: vec![wire::Module {
                    name: "kernel".into(),
                    cubin: 0,
                    globals: vec![],
                }],
                functions: vec![wire::Function {
                    module: "kernel".into(),
                    symbol: "decode".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 1,
                    node_count: 1,
                    functions: vec![0],
                    ..Default::default()
                }],
                external_extents,
                ..Default::default()
            };
            let out_dir = scratch.join(&format!("{name}-core"));
            fs::create_dir_all(&out_dir).unwrap();
            let request = PublishRequest {
                core: wire::CoreBody {
                    model_identity: "example/unified-model".into(),
                    hardware_identity: "sm120".into(),
                    frontend: Some(runtime::FrontendSettings::default()),
                    sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                    publisher: Some(wire::PublisherMetadata {
                        namespace: "example".into(),
                        official_source: "https://huggingface.co/example/unified-model".into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                payloads: vec![],
                deployments: vec![PublishDeployment {
                    body: wire::DeploymentBody {
                        deployment_id: dep_id.into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 1,
                        contract: Some(runtime::ServingContract::default()),
                        ..Default::default()
                    },
                    ranks: vec![PublishRank {
                        body: rank,
                        payloads,
                        resources: vec![
                            PublishResource {
                                kind: wire::ExecutableKind::Cubin,
                                path: cubin_path,
                                nbytes: 5,
                            },
                            PublishResource {
                                kind: wire::ExecutableKind::Graph,
                                path: graph_path,
                                nbytes: 5,
                            },
                        ],
                    }],
                    payloads: vec![],
                }],
                core_id: [seed; 32],
                public_key,
                accepted: "example".into(),
                no_weights: false,
            };
            crate::core::export::publish(&request, &key, Destination::Directory(&out_dir)).unwrap();
            out_dir
        };

        let resident = publish_one("resident", "sm120-tp1-fixed", 31, false);
        let pooled = publish_one("pooled", "sm120-tp1-pooled", 32, true);

        // Combine resident (StridedInitializer) and pooled (ExternalExtentTable) into one core.
        let combined = scratch.join("combined");
        combine(&CombineRequest {
            sources: &[resident.clone(), pooled.clone()],
            output: &combined,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();

        // Pack and unpack the combined core to verify strided_initializers survive keyless conversion.
        let packed = scratch.join("combined.safetensors");
        pack(&combined, &packed).unwrap();
        let unpacked = scratch.join("unpacked");
        unpack(&packed, &unpacked).unwrap();

        let metadata = Metadata::open(&unpacked).unwrap();
        // The shared slab payload must appear exactly once in LocationSet (zero duplication).
        let slab_locations: Vec<_> = metadata
            .locations
            .locations
            .iter()
            .filter(|loc| loc.payload_id == slab_id.as_bytes())
            .collect();
        assert_eq!(slab_locations.len(), 1);

        for deployment in 0..2 {
            let verified = protect::verify_metadata(
                &metadata,
                std::slice::from_ref(&publisher),
                protect::Selection::Deployment {
                    deployment,
                    rank: None,
                },
            )
            .unwrap();
            let required = reader::required_payloads(&verified).unwrap();
            assert!(required.contains(slab_id.as_bytes().as_slice()));
            let files = metadata
                .payloads(verified.catalog(), required.iter().map(Vec::as_slice))
                .unwrap();
            files.verify().unwrap();
            let mut got = vec![0u8; shared_slab.len()];
            files.get(slab_id.as_bytes()).unwrap().read_at(0, &mut got).unwrap();
            assert_eq!(got, shared_slab);
        }
    }

    fn publish_multirank_core_for_assemble(
        scratch: &Scratch,
        label: &str,
        dep_id: &str,
        model_identity: &str,
        rank_count: u32,
        shared_weights: &[u8],
        shared_relative: &str,
        tokenizer: &[u8],
        seed: u8,
        key: &signature::Ed25519KeyPair,
    ) -> PathBuf {
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource, pin_file,
        };

        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let shared_id = PayloadId::of(shared_weights);
        let tokenizer_id = PayloadId::of(tokenizer);

        let write_blob = |name: &str, data: &[u8]| -> PathBuf {
            let path = scratch.join(name);
            fs::write(&path, data).unwrap();
            path
        };

        let tok_path = write_blob(&format!("{label}-tokenizer.json"), tokenizer);
        let shared_path = write_blob(&format!("{label}-shared.bin"), shared_weights);

        let mut publish_ranks = Vec::with_capacity(rank_count as usize);
        for rank in 0..rank_count {
            let unique_weights: Vec<u8> = (0..128u8)
                .map(|i| i.wrapping_add(seed).wrapping_add((rank as u8) * 17))
                .collect();
            let unique_id = PayloadId::of(&unique_weights);
            let unique_path = write_blob(&format!("{label}-r{rank}-unique.bin"), &unique_weights);
            let cubin_bytes = format!("CUBIN-{label}-r{rank}").into_bytes();
            let graph_bytes = format!("GRAPH-{label}-r{rank}").into_bytes();
            let cubin_path = write_blob(&format!("{label}-r{rank}.cubin"), &cubin_bytes);
            let graph_path = write_blob(&format!("{label}-r{rank}.graph"), &graph_bytes);

            let rank_body = wire::RankBody {
                rank,
                deployment_id: dep_id.into(),
                context: Some(runtime::Context::default()),
                allocations: vec![
                    wire::Allocation {
                        name: "shared".into(),
                        nbytes: shared_weights.len() as u64,
                        alignment: 256,
                        address: Some(0x10_0000),
                        memory: runtime::Memory::Device as i32,
                        sizing: None,
                        relocations: vec![],
                    },
                    wire::Allocation {
                        name: "unique".into(),
                        nbytes: unique_weights.len() as u64,
                        alignment: 256,
                        address: Some(0x20_0000),
                        memory: runtime::Memory::Device as i32,
                        sizing: None,
                        relocations: vec![],
                    },
                ],
                initializers: vec![
                    wire::Initializer {
                        allocation: "shared".into(),
                        destination_offset: 0,
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: shared_id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: shared_weights.len() as u64,
                            }),
                            role: wire::PayloadRole::Weights as i32,
                        }),
                    },
                    wire::Initializer {
                        allocation: "unique".into(),
                        destination_offset: 0,
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: unique_id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: unique_weights.len() as u64,
                            }),
                            role: wire::PayloadRole::Weights as i32,
                        }),
                    },
                ],
                modules: vec![wire::Module {
                    name: "kernel".into(),
                    cubin: 0,
                    globals: vec![],
                }],
                functions: vec![wire::Function {
                    module: "kernel".into(),
                    symbol: "decode".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 1,
                    node_count: 1,
                    functions: vec![0],
                    ..Default::default()
                }],
                ..Default::default()
            };

            let shared_rank_relative = if rank == 0 {
                shared_relative.to_owned()
            } else {
                format!("weights/{dep_id}/rank-{rank}/shared-dup.safetensors")
            };
            publish_ranks.push(PublishRank {
                body: rank_body,
                payloads: vec![
                    PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: shared_rank_relative,
                        source: pin_file(&shared_path, shared_weights.len() as u64)
                            .unwrap()
                            .into(),
                        id: shared_id,
                        tensor: None,
                    },
                    PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: format!("weights/{dep_id}/rank-{rank}/unique.safetensors"),
                        source: pin_file(&unique_path, unique_weights.len() as u64)
                            .unwrap()
                            .into(),
                        id: unique_id,
                        tensor: None,
                    },
                ],
                resources: vec![
                    PublishResource {
                        kind: wire::ExecutableKind::Cubin,
                        path: cubin_path,
                        nbytes: cubin_bytes.len() as u64,
                    },
                    PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path,
                        nbytes: graph_bytes.len() as u64,
                    },
                ],
            });
        }

        let out_dir = scratch.join(&format!("{label}-core"));
        fs::create_dir_all(&out_dir).unwrap();
        let request = PublishRequest {
            core: wire::CoreBody {
                model_identity: model_identity.into(),
                hardware_identity: "sm120".into(),
                frontend: Some(runtime::FrontendSettings::default()),
                sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/shared-model".into(),
                    ..Default::default()
                }),
                assets: vec![wire::FrontendAsset {
                    name: "tokenizer".into(),
                    payload: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: tokenizer_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: tokenizer.len() as u64,
                        }),
                        role: wire::PayloadRole::Frontend as i32,
                    }),
                    sha256: tokenizer_id.as_bytes().to_vec(),
                }],
                ..Default::default()
            },
            payloads: vec![PublishPayload {
                role: wire::PayloadRole::Frontend,
                relative: String::new(),
                source: pin_file(&tok_path, tokenizer.len() as u64).unwrap().into(),
                id: tokenizer_id,
                tensor: Some("frontend.tokenizer".into()),
            }],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: dep_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: rank_count,
                    contract: Some(runtime::ServingContract::default()),
                    ..Default::default()
                },
                ranks: publish_ranks,
                payloads: vec![],
            }],
            core_id: [seed; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        crate::core::export::publish(&request, key, Destination::Directory(&out_dir)).unwrap();
        out_dir
    }

    #[test]
    fn assemble_deployments_deduplicates_shared_payloads_without_derivations() {
        let scratch = Scratch::new("assemble-deployments");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };

        let shared_weights: Vec<u8> = (0..4096u32).map(|i| ((i * 31) & 0xff) as u8).collect();
        let shared_id = PayloadId::of(&shared_weights);
        let tokenizer = b"{\"version\":\"1.0\"}".to_vec();

        let tp2 = publish_multirank_core_for_assemble(
            &scratch,
            "tp2",
            "sm120-tp2",
            "example/shared-model",
            2,
            &shared_weights,
            "weights/tp2/layer-000.safetensors",
            &tokenizer,
            11,
            &key,
        );
        let tp4 = publish_multirank_core_for_assemble(
            &scratch,
            "tp4",
            "sm120-tp4",
            "example/shared-model",
            4,
            &shared_weights,
            "weights/shared/layer-000.safetensors",
            &tokenizer,
            22,
            &key,
        );

        let output = scratch.join("assembled");
        let published = assemble_deployments(&CombineRequest {
            sources: &[tp4.clone(), tp2.clone()],
            output: &output,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();

        assert_eq!(published.directory, output);
        let metadata = Metadata::open(&output).unwrap();
        assert_eq!(published.manifest, metadata.envelope);
        assert!(
            !metadata
                .primary()
                .tensor_names()
                .any(|name| name == reader::LEGACY_DERIVATIONS)
        );
        assert!(metadata.locations.external_repositories.is_empty());
        assert_eq!(
            metadata.locations.available_deployments,
            vec!["sm120-tp2", "sm120-tp4"]
        );

        // Shared weight payload is deduplicated to one LocationSet entry and one file on disk,
        // preferring the canonical `weights/shared/...` path over `weights/tp2/...`.
        let shared_locs: Vec<_> = metadata
            .locations
            .locations
            .iter()
            .filter(|loc| loc.payload_id == shared_id.as_bytes())
            .collect();
        assert_eq!(shared_locs.len(), 1);
        assert_eq!(shared_locs[0].file, "weights/shared/layer-000.safetensors");
        assert_eq!(shared_locs[0].tensor, COMPANION_TENSOR);
        assert_eq!(shared_locs[0].external_repository_id, 0);
        assert!(output.join("weights/shared/layer-000.safetensors").exists());
        assert!(!output.join("weights/tp2/layer-000.safetensors").exists());

        // Both deployments verify with globally unique resource ids and valid payload digests.
        let mut all_resource_ids = BTreeSet::new();
        for (deployment, expected_ranks, expected_id) in
            [(0usize, 2usize, "sm120-tp2"), (1usize, 4usize, "sm120-tp4")]
        {
            let verified = protect::verify_metadata(
                &metadata,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment,
                    rank: None,
                },
            )
            .unwrap();
            assert_eq!(verified.deployment().unwrap().deployment_id, expected_id);
            assert_eq!(verified.core().payloads.len(), 1);
            assert_eq!(verified.ranks().len(), expected_ranks);
            for rank in verified.ranks() {
                for resource in &rank.resources {
                    assert_ne!(resource.resource_id, 0);
                    assert!(all_resource_ids.insert(resource.resource_id));
                }
            }
            let required = reader::required_payloads(&verified).unwrap();
            assert!(required.contains(shared_id.as_bytes().as_slice()));
            let files = metadata
                .payloads(verified.catalog(), required.iter().map(Vec::as_slice))
                .unwrap();
            files.verify().unwrap();
            let mut got = vec![0u8; shared_weights.len()];
            files
                .get(shared_id.as_bytes())
                .unwrap()
                .read_at(0, &mut got)
                .unwrap();
            assert_eq!(got, shared_weights);
            verified.authorize("example").unwrap();

            // Individual rank selection also verifies cleanly.
            let rank0 = protect::verify_metadata(
                &metadata,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment,
                    rank: Some(0),
                },
            )
            .unwrap();
            assert_eq!(rank0.ranks().len(), 1);
            Verified::open(&output, Some(&[deployment])).unwrap();
        }
        assert_eq!(all_resource_ids.len(), (2 + 4) * 2);
    }

    #[test]
    fn assemble_deployments_rejects_incompatible_or_corrupt_sources() {
        use std::io::{Seek, SeekFrom};

        let scratch = Scratch::new("assemble-reject");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let shared = vec![0x5a; 512];
        let tokenizer = b"{}".to_vec();

        let core_a = publish_multirank_core_for_assemble(
            &scratch,
            "a",
            "sm120-tp2",
            "example/shared-model",
            2,
            &shared,
            "weights/shared/layer-000.safetensors",
            &tokenizer,
            31,
            &key,
        );
        let core_dup_id = publish_multirank_core_for_assemble(
            &scratch,
            "dup",
            "sm120-tp2",
            "example/shared-model",
            2,
            &shared,
            "weights/shared/layer-000.safetensors",
            &tokenizer,
            32,
            &key,
        );
        let core_other_model = publish_multirank_core_for_assemble(
            &scratch,
            "other-model",
            "sm120-tp4",
            "example/other-model",
            4,
            &shared,
            "weights/shared/layer-000.safetensors",
            &tokenizer,
            33,
            &key,
        );

        let dup_out = scratch.join("dup-out");
        let err = assemble_deployments(&CombineRequest {
            sources: &[core_a.clone(), core_dup_id],
            output: &dup_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert!(err.to_string().contains("repeat one deployment id"), "{err}");
        assert!(!dup_out.exists());

        let mismatch_out = scratch.join("mismatch-out");
        let err = assemble_deployments(&CombineRequest {
            sources: &[core_a.clone(), core_other_model],
            output: &mismatch_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("same prepared model"),
            "{err}"
        );
        assert!(!mismatch_out.exists());

        // Tampering with the shared companion file must be rejected on digest verification.
        let companion_path = core_a.join("weights/shared/layer-000.safetensors");
        let offset = {
            let container = Container::open(&companion_path).unwrap();
            container.tensor(COMPANION_TENSOR).unwrap().offset()
        };
        {
            let mut file = OpenOptions::new().write(true).open(&companion_path).unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.write_all(&[0xa5]).unwrap();
            file.sync_all().unwrap();
        }
        let corrupt_out = scratch.join("corrupt-out");
        let err = assemble_deployments(&CombineRequest {
            sources: &[core_a],
            output: &corrupt_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("content does not match its signed identity"),
            "{err}"
        );
        assert!(!corrupt_out.exists());
    }

    #[test]
    fn relocate_locations_rewrites_unsigned_locations_keylessly_and_omits_relocated_files() {
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource, pin_file,
        };

        let scratch = Scratch::new("relocate-locations");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };

        let w0 = vec![0x11u8; 1024];
        let w1 = vec![0x22u8; 1024];
        let w_keep = vec![0x33u8; 512];
        let tokenizer = b"{\"tokenizer\":true}".to_vec();
        let w0_id = PayloadId::of(&w0);
        let w1_id = PayloadId::of(&w1);
        let w_keep_id = PayloadId::of(&w_keep);
        let tok_id = PayloadId::of(&tokenizer);

        let write_blob = |name: &str, data: &[u8]| -> PathBuf {
            let path = scratch.join(name);
            fs::write(&path, data).unwrap();
            path
        };
        let w0_path = write_blob("w0.bin", &w0);
        let w1_path = write_blob("w1.bin", &w1);
        let w_keep_path = write_blob("wkeep.bin", &w_keep);
        let tok_path = write_blob("tok.json", &tokenizer);
        let cubin_path = write_blob("k.cubin", b"CUBIN");
        let graph_path = write_blob("g.graph", b"GRAPH");

        let source_dir = scratch.join("source");
        fs::create_dir_all(&source_dir).unwrap();
        let rank_body = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(runtime::Context::default()),
            allocations: vec![
                wire::Allocation {
                    name: "a0".into(),
                    nbytes: w0.len() as u64,
                    alignment: 256,
                    address: Some(0x10_0000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                },
                wire::Allocation {
                    name: "a1".into(),
                    nbytes: w1.len() as u64,
                    alignment: 256,
                    address: Some(0x20_0000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                },
                wire::Allocation {
                    name: "ak".into(),
                    nbytes: w_keep.len() as u64,
                    alignment: 256,
                    address: Some(0x30_0000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                },
            ],
            initializers: vec![
                wire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w0_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: w0.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
                wire::Initializer {
                    allocation: "a1".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w1_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: w1.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
                wire::Initializer {
                    allocation: "ak".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w_keep_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: w_keep.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            modules: vec![wire::Module {
                name: "kernel".into(),
                cubin: 0,
                globals: vec![],
            }],
            functions: vec![wire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 1,
                node_count: 1,
                functions: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = PublishRequest {
            core: wire::CoreBody {
                model_identity: "example/thin-model".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(runtime::FrontendSettings::default()),
                sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/thin-model".into(),
                    ..Default::default()
                }),
                assets: vec![wire::FrontendAsset {
                    name: "tokenizer".into(),
                    payload: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: tok_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: tokenizer.len() as u64,
                        }),
                        role: wire::PayloadRole::Frontend as i32,
                    }),
                    sha256: tok_id.as_bytes().to_vec(),
                }],
                ..Default::default()
            },
            payloads: vec![PublishPayload {
                role: wire::PayloadRole::Frontend,
                relative: String::new(),
                source: pin_file(&tok_path, tokenizer.len() as u64).unwrap().into(),
                id: tok_id,
                tensor: Some("frontend.tokenizer".into()),
            }],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(runtime::ServingContract::default()),
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: rank_body,
                    payloads: vec![
                        PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/layer-000.safetensors".into(),
                            source: pin_file(&w0_path, w0.len() as u64).unwrap().into(),
                            id: w0_id,
                            tensor: None,
                        },
                        PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/layer-001.safetensors".into(),
                            source: pin_file(&w1_path, w1.len() as u64).unwrap().into(),
                            id: w1_id,
                            tensor: None,
                        },
                        PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/local-keep.safetensors".into(),
                            source: pin_file(&w_keep_path, w_keep.len() as u64).unwrap().into(),
                            id: w_keep_id,
                            tensor: None,
                        },
                    ],
                    resources: vec![
                        PublishResource {
                            kind: wire::ExecutableKind::Cubin,
                            path: cubin_path,
                            nbytes: 5,
                        },
                        PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph_path,
                            nbytes: 5,
                        },
                    ],
                }],
                payloads: vec![],
            }],
            core_id: [41u8; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        crate::core::export::publish(&request, &key, Destination::Directory(&source_dir)).unwrap();

        let same_repo_hint = wire::ExternalRepositoryHint {
            id: 1,
            repository: String::new(),
            commit_sha: "0123456789abcdef0123456789abcdef01234567".into(),
        };
        let cross_repo_hint = wire::ExternalRepositoryHint {
            id: 2,
            repository: "org/weights".into(),
            commit_sha: "fedcba9876543210fedcba9876543210fedcba98".into(),
        };
        let mut relocated = BTreeMap::new();
        relocated.insert(w0_id, (1, "weights/layer-000.safetensors".to_owned()));
        relocated.insert(w1_id, (2, "shards/layer-001.safetensors".to_owned()));

        let thin_dir = scratch.join("thin");
        relocate_locations(&RelocateLocationsRequest {
            source: &source_dir,
            output: &thin_dir,
            external_repositories: vec![same_repo_hint.clone(), cross_repo_hint.clone()],
            relocated,
        })
        .unwrap();

        let source_meta = Metadata::open(&source_dir).unwrap();
        let thin_meta = Metadata::open(&thin_dir).unwrap();
        // Signed envelope (CoreBody, DeploymentBody, RankBody, signatures) is preserved byte-for-byte.
        assert_eq!(thin_meta.envelope, source_meta.envelope);
        assert_eq!(
            tensor_bytes(thin_meta.primary(), "frontend.tokenizer"),
            tokenizer
        );
        schema::validate_locations(&thin_meta.locations).unwrap();
        assert_eq!(
            thin_meta.locations.external_repositories,
            vec![same_repo_hint.clone(), cross_repo_hint.clone()]
        );

        let verified = protect::verify_metadata(
            &thin_meta,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        verified.authorize("example").unwrap();

        let loc_for = |id: PayloadId| {
            thin_meta
                .locations
                .locations
                .iter()
                .find(|loc| loc.payload_id == id.as_bytes())
                .unwrap()
        };
        assert_eq!(loc_for(w0_id).external_repository_id, 1);
        assert_eq!(loc_for(w0_id).file, "weights/layer-000.safetensors");
        assert_eq!(loc_for(w0_id).tensor, COMPANION_TENSOR);
        assert_eq!(loc_for(w1_id).external_repository_id, 2);
        assert_eq!(loc_for(w1_id).file, "shards/layer-001.safetensors");
        assert_eq!(loc_for(w1_id).tensor, COMPANION_TENSOR);
        assert_eq!(loc_for(w_keep_id).external_repository_id, 0);
        assert_eq!(loc_for(tok_id).external_repository_id, 0);

        // Relocated companion files are absent; non-relocated companion files remain present.
        assert!(!thin_dir.join("weights/layer-000.safetensors").exists());
        assert!(!thin_dir.join("weights/layer-001.safetensors").exists());
        assert!(!thin_dir.join("shards/layer-001.safetensors").exists());
        for kept in [
            "weights/local-keep.safetensors",
            "deployments/sm120-tp1/rank-0/kernels.safetensors",
            "deployments/sm120-tp1/rank-0/graphs.safetensors",
        ] {
            assert_eq!(
                fs::read(thin_dir.join(kept)).unwrap(),
                fs::read(source_dir.join(kept)).unwrap()
            );
        }

        // Packing a thin core without materialized external companions fails with a clear error.
        let pack_err = pack(&thin_dir, &scratch.join("packed.safetensors")).unwrap_err();
        assert!(
            pack_err.to_string().contains("not materialized locally"),
            "{pack_err}"
        );

        // Second relocation merges existing referenced hints and rejects hint id collisions.
        let colliding_hint = wire::ExternalRepositoryHint {
            id: 1,
            repository: "other/repo".into(),
            commit_sha: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        };
        let mut second_relocated = BTreeMap::new();
        second_relocated.insert(w_keep_id, (1, "weights/local-keep.safetensors".to_owned()));
        let collision_out = scratch.join("collision");
        let collision_err = relocate_locations(&RelocateLocationsRequest {
            source: &thin_dir,
            output: &collision_out,
            external_repositories: vec![colliding_hint],
            relocated: second_relocated,
        })
        .unwrap_err();
        assert!(
            collision_err.to_string().contains("collides with an existing hint"),
            "{collision_err}"
        );
        assert!(!collision_out.exists());

        let third_hint = wire::ExternalRepositoryHint {
            id: 3,
            repository: "org/more-weights".into(),
            commit_sha: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        };
        let mut third_relocated = BTreeMap::new();
        third_relocated.insert(w_keep_id, (3, "weights/local-keep.safetensors".to_owned()));
        let thinner_dir = scratch.join("thinner");
        relocate_locations(&RelocateLocationsRequest {
            source: &thin_dir,
            output: &thinner_dir,
            external_repositories: vec![third_hint.clone()],
            relocated: third_relocated,
        })
        .unwrap();
        let thinner_meta = Metadata::open(&thinner_dir).unwrap();
        assert_eq!(thinner_meta.envelope, source_meta.envelope);
        assert_eq!(
            thinner_meta.locations.external_repositories,
            vec![same_repo_hint, cross_repo_hint, third_hint]
        );
        assert!(!thinner_dir.join("weights/local-keep.safetensors").exists());

        // Fixture actually carrying a `flare.derivations` tensor preserves it byte-for-byte.
        let base = fixture(&scratch);
        let expected_derivations = attach_legacy_derivations(&base.directory, &base.payload);
        let base_meta = Metadata::open(&base.directory).unwrap();
        assert_eq!(
            tensor_bytes(base_meta.primary(), reader::LEGACY_DERIVATIONS),
            expected_derivations
        );
        let weight_id = PayloadId::of(&base.payload);
        let deriv_out = scratch.join("deriv-relocated");
        let hint = wire::ExternalRepositoryHint {
            id: 1,
            repository: String::new(),
            commit_sha: "1111111111111111111111111111111111111111".into(),
        };
        let mut map = BTreeMap::new();
        map.insert(weight_id, (1, "weights/layer-000.safetensors".to_owned()));
        relocate_locations(&RelocateLocationsRequest {
            source: &base.directory,
            output: &deriv_out,
            external_repositories: vec![hint],
            relocated: map,
        })
        .unwrap();
        let deriv_meta = Metadata::open(&deriv_out).unwrap();
        assert_eq!(deriv_meta.envelope, base_meta.envelope);
        assert_eq!(
            tensor_bytes(deriv_meta.primary(), reader::LEGACY_DERIVATIONS),
            expected_derivations
        );
        assert!(!deriv_out.join("weights/layer-000.safetensors").exists());
        assert!(
            deriv_out
                .join("deployments/sm120-tp1/rank-0/graphs.safetensors")
                .exists()
        );
    }

    #[test]
    fn relocate_locations_rejects_invalid_inputs_and_leaves_no_output() {
        let scratch = Scratch::new("relocate-reject");
        let base = fixture(&scratch);
        let weight_id = PayloadId::of(&base.payload);
        let frontend_id = PayloadId::of(b"tokenizer-json");
        let unknown_id = PayloadId::of(b"absent-payload");
        let valid_sha = "0123456789abcdef0123456789abcdef01234567".to_owned();

        // Packed source core is rejected.
        let packed = scratch.join("packed.safetensors");
        pack(&base.directory, &packed).unwrap();
        let packed_out = scratch.join("packed-out");
        let mut map = BTreeMap::new();
        map.insert(weight_id, (1, "weights/layer-000.safetensors".to_owned()));
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &packed,
            output: &packed_out,
            external_repositories: vec![wire::ExternalRepositoryHint {
                id: 1,
                repository: String::new(),
                commit_sha: valid_sha.clone(),
            }],
            relocated: map.clone(),
        })
        .unwrap_err();
        assert!(err.to_string().contains("directory cores"), "{err}");
        assert!(!packed_out.exists());

        // Unknown payload id is rejected.
        let unknown_out = scratch.join("unknown-out");
        let mut unknown_map = BTreeMap::new();
        unknown_map.insert(unknown_id, (1, "weights/absent.safetensors".to_owned()));
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &base.directory,
            output: &unknown_out,
            external_repositories: vec![wire::ExternalRepositoryHint {
                id: 1,
                repository: String::new(),
                commit_sha: valid_sha.clone(),
            }],
            relocated: unknown_map,
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("not present in source location set"),
            "{err}"
        );
        assert!(!unknown_out.exists());

        // Invalid commit SHA (short, uppercase, or non-hex) is rejected.
        for (index, bad_sha) in [
            "0123456789abcdef",
            "0123456789ABCDEF0123456789abcdef01234567",
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        ]
        .into_iter()
        .enumerate()
        {
            let bad_sha_out = scratch.join(&format!("bad-sha-{index}"));
            let err = relocate_locations(&RelocateLocationsRequest {
                source: &base.directory,
                output: &bad_sha_out,
                external_repositories: vec![wire::ExternalRepositoryHint {
                    id: 1,
                    repository: String::new(),
                    commit_sha: bad_sha.to_owned(),
                }],
                relocated: map.clone(),
            })
            .unwrap_err();
            assert!(err.to_string().contains("commit_sha"), "{err}");
            assert!(!bad_sha_out.exists());
        }

        // Primary-embedded payload relocation is rejected.
        let primary_out = scratch.join("primary-out");
        let mut primary_map = BTreeMap::new();
        primary_map.insert(frontend_id, (1, "frontend/tokenizer.safetensors".to_owned()));
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &base.directory,
            output: &primary_out,
            external_repositories: vec![wire::ExternalRepositoryHint {
                id: 1,
                repository: String::new(),
                commit_sha: valid_sha.clone(),
            }],
            relocated: primary_map,
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("primary-embedded payload"),
            "{err}"
        );
        assert!(!primary_out.exists());

        // Absent external repository hint id is rejected.
        let missing_hint_out = scratch.join("missing-hint-out");
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &base.directory,
            output: &missing_hint_out,
            external_repositories: vec![],
            relocated: map.clone(),
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("absent external repository hint"),
            "{err}"
        );
        assert!(!missing_hint_out.exists());

        // Existing destination directory is never replaced.
        let existing_out = scratch.join("existing-out");
        fs::create_dir(&existing_out).unwrap();
        fs::write(existing_out.join("keep"), b"keep").unwrap();
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &base.directory,
            output: &existing_out,
            external_repositories: vec![wire::ExternalRepositoryHint {
                id: 1,
                repository: String::new(),
                commit_sha: valid_sha,
            }],
            relocated: map,
        })
        .unwrap_err();
        assert!(err.to_string().contains("destination exists"), "{err}");
        assert_eq!(fs::read(existing_out.join("keep")).unwrap(), b"keep");
    }

    #[test]
    fn relocate_locations_rejects_remote_path_collisions() {
        use crate::core::export::{
            Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource, pin_file,
        };

        let scratch = Scratch::new("relocate-collisions");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();

        let source_dir = scratch.join("source");
        fs::create_dir_all(&source_dir).unwrap();
        let w0 = vec![0x11u8; 128];
        let w1 = vec![0x22u8; 128];
        let w_keep = vec![0x33u8; 128];
        let w0_id = PayloadId::of(&w0);
        let w1_id = PayloadId::of(&w1);
        let w_keep_id = PayloadId::of(&w_keep);
        let w0_path = scratch.join("w0.bin");
        let w1_path = scratch.join("w1.bin");
        let w_keep_path = scratch.join("w_keep.bin");
        let graph_path = scratch.join("graph.bin");
        fs::write(&w0_path, &w0).unwrap();
        fs::write(&w1_path, &w1).unwrap();
        fs::write(&w_keep_path, &w_keep).unwrap();
        fs::write(&graph_path, b"graph").unwrap();

        let rank_body = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(runtime::Context::default()),
            allocations: vec![wire::Allocation {
                name: "w".into(),
                nbytes: 384,
                alignment: 256,
                address: Some(0x1000),
                memory: runtime::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![
                wire::Initializer {
                    allocation: "w".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w0_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 128,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
                wire::Initializer {
                    allocation: "w".into(),
                    destination_offset: 128,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w1_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 128,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
                wire::Initializer {
                    allocation: "w".into(),
                    destination_offset: 256,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w_keep_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 128,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                edge_count: 0,
                flags: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            ..Default::default()
        };
        let request = PublishRequest {
            core: wire::CoreBody {
                model_identity: "example/collision-test".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/collision".into(),
                    license_name: "Example".into(),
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
                    contract: Some(runtime::ServingContract::default()),
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: rank_body,
                    payloads: vec![
                        PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/layer-000.safetensors".into(),
                            source: pin_file(&w0_path, 128).unwrap().into(),
                            id: w0_id,
                            tensor: None,
                        },
                        PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/layer-001.safetensors".into(),
                            source: pin_file(&w1_path, 128).unwrap().into(),
                            id: w1_id,
                            tensor: None,
                        },
                        PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/local-keep.safetensors".into(),
                            source: pin_file(&w_keep_path, 128).unwrap().into(),
                            id: w_keep_id,
                            tensor: None,
                        },
                    ],
                    resources: vec![PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path,
                        nbytes: 5,
                    }],
                }],
                payloads: vec![],
            }],
            core_id: [44u8; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        crate::core::export::publish(&request, &key, Destination::Directory(&source_dir)).unwrap();

        let hint1 = wire::ExternalRepositoryHint {
            id: 1,
            repository: "org/weights-a".into(),
            commit_sha: "0123456789abcdef0123456789abcdef01234567".into(),
        };
        let hint2 = wire::ExternalRepositoryHint {
            id: 2,
            repository: "org/weights--b".into(),
            commit_sha: "fedcba9876543210fedcba9876543210fedcba98".into(),
        };

        // 1. Two relocated payloads targeting the same remote_path (even across different hints) must fail.
        let mut dup_remote = BTreeMap::new();
        dup_remote.insert(w0_id, (1, "weights/same.safetensors".to_owned()));
        dup_remote.insert(w1_id, (2, "weights/same.safetensors".to_owned()));
        let out1 = scratch.join("out-dup-remote");
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &source_dir,
            output: &out1,
            external_repositories: vec![hint1.clone(), hint2.clone()],
            relocated: dup_remote,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("collides with relocated payload"), "{err}");
        assert!(!out1.exists());

        // 2. Relocated payload colliding with a retained local companion must fail.
        let mut hit_local = BTreeMap::new();
        hit_local.insert(w0_id, (1, "weights/local-keep.safetensors".to_owned()));
        let out2 = scratch.join("out-hit-local");
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &source_dir,
            output: &out2,
            external_repositories: vec![hint1.clone()],
            relocated: hit_local,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("collides with a retained companion"), "{err}");
        assert!(!out2.exists());

        // 3. Second chained relocation colliding with an earlier external companion path must fail.
        let mut step1 = BTreeMap::new();
        step1.insert(w0_id, (1, "weights/layer-000.safetensors".to_owned()));
        let thin1 = scratch.join("thin-step1");
        relocate_locations(&RelocateLocationsRequest {
            source: &source_dir,
            output: &thin1,
            external_repositories: vec![hint1],
            relocated: step1,
        })
        .unwrap();
        let mut step2 = BTreeMap::new();
        step2.insert(w1_id, (2, "weights/layer-000.safetensors".to_owned()));
        let out3 = scratch.join("out-hit-prev-external");
        let err = relocate_locations(&RelocateLocationsRequest {
            source: &thin1,
            output: &out3,
            external_repositories: vec![hint2],
            relocated: step2,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("collides with a retained companion"), "{err}");
        assert!(!out3.exists());
    }

    #[test]
    fn assemble_deployments_edge_cases_packed_engram_derivations_and_mismatches() {
        let scratch = Scratch::new("assemble-edge-cases");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let shared = vec![0x6bu8; 512];
        let tokenizer = b"{\"v\":1}".to_vec();

        // 1. Mixed packed + directory sources assemble cleanly.
        let dir_tp2 = publish_multirank_core_for_assemble(
            &scratch,
            "dir-tp2",
            "sm120-tp2",
            "example/edge-model",
            2,
            &shared,
            "weights/shared/layer-000.safetensors",
            &tokenizer,
            51,
            &key,
        );
        let dir_tp4 = publish_multirank_core_for_assemble(
            &scratch,
            "dir-tp4",
            "sm120-tp4",
            "example/edge-model",
            4,
            &shared,
            "weights/tp4/layer-000.safetensors",
            &tokenizer,
            52,
            &key,
        );
        let packed_tp2 = scratch.join("packed-tp2.safetensors");
        pack(&dir_tp2, &packed_tp2).unwrap();
        let mixed_out = scratch.join("mixed-assembled");
        assemble_deployments(&CombineRequest {
            sources: &[packed_tp2, dir_tp4.clone()],
            output: &mixed_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let mixed_meta = Metadata::open(&mixed_out).unwrap();
        assert_eq!(
            mixed_meta.locations.available_deployments,
            vec!["sm120-tp2", "sm120-tp4"]
        );
        for dep in 0..2 {
            let v = protect::verify_metadata(
                &mixed_meta,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment: dep,
                    rank: None,
                },
            )
            .unwrap();
            let req = reader::required_payloads(&v).unwrap();
            mixed_meta
                .payloads(v.catalog(), req.iter().map(Vec::as_slice))
                .unwrap()
                .verify()
                .unwrap();
        }

        // 2. Colliding deployment-scoped Engram companions disambiguate to `/shared/` and never `rank-4294967295`.
        let mut used = BTreeSet::from(["engram/weights.safetensors".to_owned()]);
        let disambiguated = unique_companion_relative(
            &mut used,
            "engram/weights.safetensors".to_owned(),
            "sm120-tp2",
            None,
            PayloadId::of(b"engram-second"),
        )
        .unwrap();
        assert!(
            disambiguated.contains("/shared/"),
            "deployment-scoped collision must use /shared/, got {disambiguated}"
        );
        assert!(
            !disambiguated.contains("4294967295"),
            "must never emit u32::MAX sentinel, got {disambiguated}"
        );

        let engram_tp1 = publish_source_full(
            &scratch,
            "engram-tp1",
            1,
            &[&[1, 2, 3, 4, 5, 6, 7, 8]],
            &[&[11, 12, 13, 14, 15, 16, 17, 18]],
            &key,
            &publisher,
            "example/engram-model",
            EngramFixture::Tp1Shared,
            None,
            None,
            false,
        );
        let engram_tp2 = publish_source_full(
            &scratch,
            "engram-tp2",
            2,
            &[&[1, 2, 3, 4], &[5, 6, 7, 8]],
            &[&[11, 12, 15, 16], &[13, 14, 17, 18]],
            &key,
            &publisher,
            "example/engram-model",
            EngramFixture::Partitioned,
            None,
            None,
            false,
        );
        // Rewrite engram-tp2's first engram shard file path so it collides with engram-tp1's path.
        {
            let meta = Metadata::open(&engram_tp2).unwrap();
            let mut locs = meta.locations.clone();
            let first_engram = locs
                .locations
                .iter_mut()
                .find(|l| l.file == "engram/weights-rank-0.safetensors")
                .unwrap();
            fs::rename(
                engram_tp2.join("engram/weights-rank-0.safetensors"),
                engram_tp2.join("engram/tp1-weights.safetensors"),
            )
            .unwrap();
            first_engram.file = "engram/tp1-weights.safetensors".into();
            let manifest = meta.primary().tensor(reader::MANIFEST).unwrap();
            let primary_path = engram_tp2.join("model.safetensors");
            let temp_primary = engram_tp2.join("model.collide-tmp");
            let mut out = File::create(&temp_primary).unwrap();
            let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
            writer
                .add(reader::MANIFEST, manifest.len(), Source::Slice(manifest))
                .unwrap();
            let encoded = locs.encode_to_vec();
            writer
                .add(reader::LOCATIONS, encoded.len() as u64, Source::Bytes(encoded))
                .unwrap();
            for name in meta.primary().tensor_names() {
                if name == reader::MANIFEST
                    || name == reader::LOCATIONS
                    || name.starts_with(container::ALIGNMENT_PREFIX)
                {
                    continue;
                }
                let t = meta.primary().tensor(name).unwrap();
                writer.add(name, t.len(), Source::Slice(t)).unwrap();
            }
            writer.finish().unwrap();
            drop(out);
            drop(meta);
            fs::rename(temp_primary, primary_path).unwrap();
        }
        let engram_out = scratch.join("engram-assembled");
        assemble_deployments(&CombineRequest {
            sources: &[engram_tp1.clone(), engram_tp2],
            output: &engram_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let engram_meta = Metadata::open(&engram_out).unwrap();
        assert!(
            engram_meta
                .locations
                .locations
                .iter()
                .all(|loc| !loc.file.contains("4294967295")),
            "assembled engram locations must never contain rank-4294967295: {:?}",
            engram_meta.locations.locations
        );
        assert!(
            engram_meta
                .locations
                .locations
                .iter()
                .any(|loc| loc.file.contains("/shared/")),
            "colliding engram companion must disambiguate under /shared/: {:?}",
            engram_meta.locations.locations
        );

        // 3. Mismatched Engram semantics (compressed_vocabulary 8 vs 9) must be rejected.
        let engram_bad = publish_source_full(
            &scratch,
            "engram-bad",
            2,
            &[&[1, 2, 3, 4], &[5, 6, 7, 8]],
            &[&[11, 12, 15, 16], &[13, 14, 17, 18]],
            &key,
            &publisher,
            "example/engram-model",
            EngramFixture::PartitionedMismatch,
            None,
            None,
            false,
        );
        let bad_engram_out = scratch.join("engram-mismatch");
        assert!(
            assemble_deployments(&CombineRequest {
                sources: &[engram_tp1.clone(), engram_bad],
                output: &bad_engram_out,
                publishers: std::slice::from_ref(&publisher),
                accepted: "example",
                target_accepted: "example",
                target_publisher: None,
                key: &key,
            })
            .is_err()
        );
        assert!(!bad_engram_out.exists());

        // 4. Mismatched PreparationManifest (recipe disagreement) must be rejected.
        let prep_a = publish_source_full(
            &scratch,
            "prep-a",
            1,
            &[&[1, 2, 3, 4, 5, 6, 7, 8]],
            &[&[11, 12, 13, 14, 15, 16, 17, 18]],
            &key,
            &publisher,
            "example/prep-model",
            EngramFixture::None,
            Some(runtime::PreparationManifest {
                version: 1,
                recipe: "recipe-a".into(),
                ..Default::default()
            }),
            None,
            false,
        );
        let prep_b = publish_source_full(
            &scratch,
            "prep-b",
            2,
            &[&[1, 2, 3, 4], &[5, 6, 7, 8]],
            &[&[11, 12, 15, 16], &[13, 14, 17, 18]],
            &key,
            &publisher,
            "example/prep-model",
            EngramFixture::None,
            Some(runtime::PreparationManifest {
                version: 1,
                recipe: "recipe-b".into(),
                ..Default::default()
            }),
            None,
            false,
        );
        let bad_prep_out = scratch.join("prep-mismatch");
        let err = assemble_deployments(&CombineRequest {
            sources: &[prep_a, prep_b],
            output: &bad_prep_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("checkpoint or preparation semantics"),
            "unexpected error: {err}"
        );
        assert!(!bad_prep_out.exists());

        // 5. Source core actually carrying a `flare.derivations` tensor is assembled without emitting `flare.derivations`.
        let deriv_base = fixture(&scratch);
        let deriv_bytes = attach_legacy_derivations(&deriv_base.directory, &deriv_base.payload);
        let deriv_src_meta = Metadata::open(&deriv_base.directory).unwrap();
        assert_eq!(
            tensor_bytes(deriv_src_meta.primary(), reader::LEGACY_DERIVATIONS),
            deriv_bytes
        );
        let deriv_assembled = scratch.join("deriv-assembled");
        let deriv_pub = assemble_deployments(&CombineRequest {
            sources: &[deriv_base.directory.clone()],
            output: &deriv_assembled,
            publishers: &deriv_base.publishers,
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let deriv_out_meta = Metadata::open(&deriv_pub.directory).unwrap();
        assert!(
            !deriv_out_meta
                .primary()
                .tensor_names()
                .any(|name| name == reader::LEGACY_DERIVATIONS)
        );

        // 6. Conflicting PayloadDescriptor.nbytes for the same PayloadId across sources is rejected.
        let make_signed_with_extra_descriptor =
            |name: &str, dep_id: &str, extra_id: PayloadId, extra_nbytes: u64| -> PathBuf {
                let dir = scratch.join(name);
                fs::create_dir_all(&dir).unwrap();
                let w = vec![0x7au8; 64];
                let w_id = PayloadId::of(&w);
                let g = b"graph-bytes".to_vec();
                let (g_stored, g_meta) = crate::core::protection::compress(&g).unwrap();
                let g_id = PayloadId::of(&g_stored);
                let write_comp = |rel: &str, data: &[u8]| {
                    let p = dir.join(rel);
                    fs::create_dir_all(p.parent().unwrap()).unwrap();
                    let mut out = File::create(&p).unwrap();
                    let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
                    writer
                        .add(COMPANION_TENSOR, data.len() as u64, Source::Bytes(data.to_vec()))
                        .unwrap();
                    writer.finish().unwrap();
                };
                write_comp("weights/w.safetensors", &w);
                let graph_rel = format!("deployments/{dep_id}/rank-0/graphs.safetensors");
                write_comp(&graph_rel, &g_stored);

                let rank = wire::RankBody {
                    rank: 0,
                    deployment_id: dep_id.into(),
                    context: Some(runtime::Context::default()),
                    allocations: vec![wire::Allocation {
                        name: "w".into(),
                        nbytes: 64,
                        alignment: 256,
                        address: Some(0x1000),
                        memory: runtime::Memory::Device as i32,
                        sizing: None,
                        relocations: vec![],
                    }],
                    initializers: vec![wire::Initializer {
                        allocation: "w".into(),
                        destination_offset: 0,
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: w_id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: 64,
                            }),
                            role: wire::PayloadRole::Weights as i32,
                        }),
                    }],
                    resources: vec![wire::ExecutableResource {
                        resource_id: 1,
                        kind: wire::ExecutableKind::Graph as i32,
                        stored: Some(wire::PayloadSlice {
                            payload_id: g_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: g_stored.len() as u64,
                        }),
                        decoded_nbytes: g.len() as u64,
                        chunk_nbytes: schema::MAX_CHUNK as u32,
                        chunk_sha256: g_meta.chunk_sha256,
                    }],
                    graphs: vec![wire::Graph {
                        name: "decode".into(),
                        resource: 0,
                        node_count: 1,
                        ..Default::default()
                    }],
                    payloads: vec![
                        wire::PayloadDescriptor {
                            id: w_id.as_bytes().to_vec(),
                            nbytes: 64,
                        },
                        wire::PayloadDescriptor {
                            id: g_id.as_bytes().to_vec(),
                            nbytes: g_stored.len() as u64,
                        },
                    ],
                    ..Default::default()
                };
                let rank_bytes = rank.encode_to_vec();
                let dep = wire::DeploymentBody {
                    deployment_id: dep_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(runtime::ServingContract::default()),
                    ranks: vec![wire::RankCommitment {
                        rank: 0,
                        body_digest: protect::sha256(&rank_bytes).to_vec(),
                    }],
                    payloads: vec![
                        wire::PayloadDescriptor {
                            id: w_id.as_bytes().to_vec(),
                            nbytes: 64,
                        },
                        wire::PayloadDescriptor {
                            id: g_id.as_bytes().to_vec(),
                            nbytes: g_stored.len() as u64,
                        },
                        wire::PayloadDescriptor {
                            id: extra_id.as_bytes().to_vec(),
                            nbytes: extra_nbytes,
                        },
                    ],
                    ..Default::default()
                };
                let dep_bytes = dep.encode_to_vec();
                let core = wire::CoreBody {
                    format_version: schema::FORMAT_VERSION,
                    core_id: vec![0x77; 32],
                    model_identity: "example/conflict-nbytes".into(),
                    hardware_identity: "sm120".into(),
                    publisher: Some(wire::PublisherMetadata {
                        namespace: "example".into(),
                        official_source: "https://huggingface.co/example/conflict".into(),
                        license_name: "Example".into(),
                        ..Default::default()
                    }),
                    frontend: Some(Default::default()),
                    sampling_defaults: Some(Default::default()),
                    deployments: vec![wire::DeploymentCommitment {
                        deployment_id: dep_id.into(),
                        body_digest: protect::sha256(&dep_bytes).to_vec(),
                    }],
                    ..Default::default()
                };
                let mut builder =
                    protect::EnvelopeBuilder::new(core.encode_to_vec(), public_key, [0x77; 32])
                        .unwrap();
                builder.deployment(0, dep_bytes).unwrap();
                builder.rank(0, 0, rank_bytes).unwrap();
                let envelope = builder.sign(&key).unwrap();
                let locs = wire::LocationSet {
                    version: schema::FORMAT_VERSION,
                    locations: vec![
                        wire::PayloadLocation {
                            payload_id: w_id.as_bytes().to_vec(),
                            file: "weights/w.safetensors".into(),
                            tensor: COMPANION_TENSOR.into(),
                            external_repository_id: 0,
                        },
                        wire::PayloadLocation {
                            payload_id: g_id.as_bytes().to_vec(),
                            file: graph_rel,
                            tensor: COMPANION_TENSOR.into(),
                            external_repository_id: 0,
                        },
                    ],
                    available_deployments: vec![dep_id.into()],
                    external_repositories: vec![],
                }
                .encode_to_vec();
                let mut out = File::create(dir.join("model.safetensors")).unwrap();
                let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
                writer
                    .add(reader::MANIFEST, envelope.len() as u64, Source::Bytes(envelope))
                    .unwrap();
                writer
                    .add(reader::LOCATIONS, locs.len() as u64, Source::Bytes(locs))
                    .unwrap();
                writer.finish().unwrap();
                dir
            };
        let conflict_id = PayloadId::of(b"shared-id-conflict");
        let conflict_a =
            make_signed_with_extra_descriptor("conflict-a", "sm120-tp1-a", conflict_id, 128);
        let conflict_b =
            make_signed_with_extra_descriptor("conflict-b", "sm120-tp1-b", conflict_id, 256);
        for single in [&conflict_a, &conflict_b] {
            let meta = Metadata::open(single).unwrap();
            protect::verify(
                &meta.envelope,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment: 0,
                    rank: None,
                },
            )
            .expect("each source core must verify independently before cross-source conflict check");
        }
        let conflict_out = scratch.join("conflict-out");
        let err = assemble_deployments(&CombineRequest {
            sources: &[conflict_a, conflict_b],
            output: &conflict_out,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("conflicting payload lengths for one digest"),
            "unexpected conflict error: {err}"
        );
        assert!(!conflict_out.exists());
    }

    #[allow(deprecated)]
    fn attach_legacy_derivations(directory: &Path, source_payload: &[u8]) -> Vec<u8> {
        let source_id = PayloadId::of(source_payload);
        let target_id = PayloadId::of(b"legacy-derived-target-bytes");
        let set = wire::DerivationSet {
            version: schema::FORMAT_VERSION,
            derivations: vec![wire::Derivation {
                target_payload_id: target_id.as_bytes().to_vec(),
                operations: vec![wire::DerivationOperation {
                    operation: Some(wire::derivation_operation::Operation::Copy(
                        wire::DerivationCopy {
                            source_payload_id: source_id.as_bytes().to_vec(),
                            source_offset: 0,
                            destination_offset: 0,
                            contiguous_bytes: source_payload.len().min(16) as u64,
                            extents: vec![],
                            source_strides: vec![],
                            destination_strides: vec![],
                        },
                    )),
                }],
            }],
        };
        let encoded = set.encode_to_vec();
        let primary_path = directory.join("model.safetensors");
        let container = Container::open(&primary_path).unwrap();
        let mut tensors: Vec<(String, Vec<u8>)> = Vec::new();
        for name in container.tensor_names() {
            if !name.starts_with(container::ALIGNMENT_PREFIX)
                && name != reader::LEGACY_DERIVATIONS
            {
                tensors.push((name.to_owned(), tensor_bytes(&container, name)));
            }
        }
        drop(container);
        let temp = directory.join("model.with-derivations.tmp");
        let mut writer = Writer::new(File::create(&temp).unwrap(), container::PAYLOAD_FORMAT)
            .unwrap();
        for (name, bytes) in tensors {
            writer
                .add(&name, bytes.len() as u64, Source::Bytes(bytes))
                .unwrap();
        }
        writer
            .add(
                reader::LEGACY_DERIVATIONS,
                encoded.len() as u64,
                Source::Bytes(encoded.clone()),
            )
            .unwrap();
        writer.finish().unwrap();
        fs::rename(&temp, &primary_path).unwrap();
        encoded
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn assemble_deployments_hashes_priority_promoted_winner_once_and_verifies_losing_source() {
        let scratch = Scratch::new("assemble-priority-hash-once");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let shared_weights: Vec<u8> = (0..4096u32).map(|i| ((i * 19 + 3) & 0xff) as u8).collect();
        let tokenizer = b"{\"version\":\"1.0\"}".to_vec();
        // Put the lower-priority path (`weights/tp2/...`) first and the higher-priority path
        // (`weights/shared/...`) second so `record_companion` promotes the second candidate.
        let tp2 = publish_multirank_core_for_assemble(
            &scratch,
            "tp2-first",
            "sm120-tp2",
            "example/priority-model",
            2,
            &shared_weights,
            "weights/tp2/layer-000.safetensors",
            &tokenizer,
            11,
            &key,
        );
        let tp4 = publish_multirank_core_for_assemble(
            &scratch,
            "tp4-second",
            "sm120-tp4",
            "example/priority-model",
            4,
            &shared_weights,
            "weights/shared/layer-000.safetensors",
            &tokenizer,
            22,
            &key,
        );
        let winner_file = tp4.join("weights/shared/layer-000.safetensors");
        let loser_file = tp2.join("weights/tp2/layer-000.safetensors");

        let out = scratch.join("assembled");
        let (res, winner_reads) =
            container::count_payload_reads(std::slice::from_ref(&winner_file), || {
                assemble_deployments(&CombineRequest {
                    sources: &[tp2.clone(), tp4.clone()],
                    output: &out,
                    publishers: std::slice::from_ref(&publisher),
                    accepted: "example",
                    target_accepted: "example",
                    target_publisher: None,
                    key: &key,
                })
            });
        res.unwrap();
        assert_eq!(
            winner_reads,
            shared_weights.len() as u64,
            "priority-promoted winning companion must be hashed once, not twice"
        );

        // When both sources hardlink the same companion inode, the shared file is hashed once total.
        fs::remove_file(&loser_file).unwrap();
        fs::hard_link(&winner_file, &loser_file).unwrap();
        let out_linked = scratch.join("assembled-linked");
        let (res_linked, linked_reads) =
            container::count_payload_reads(std::slice::from_ref(&winner_file), || {
                assemble_deployments(&CombineRequest {
                    sources: &[tp2.clone(), tp4.clone()],
                    output: &out_linked,
                    publishers: std::slice::from_ref(&publisher),
                    accepted: "example",
                    target_accepted: "example",
                    target_publisher: None,
                    key: &key,
                })
            });
        res_linked.unwrap();
        assert_eq!(
            linked_reads,
            shared_weights.len() as u64,
            "hardlinked duplicate companion inode should be hashed once"
        );

        // Replace losing companion with a corrupted copy; assembly must reject it.
        fs::remove_file(&loser_file).unwrap();
        let mut corrupt = shared_weights.clone();
        corrupt[0] ^= 0xff;
        write_companion_file(&tp2, "weights/tp2/layer-000.safetensors", &corrupt);
        let out_bad = scratch.join("assembled-bad-loser");
        let err = assemble_deployments(&CombineRequest {
            sources: &[tp2, tp4],
            output: &out_bad,
            publishers: std::slice::from_ref(&publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("does not match its signed identity"),
            "unexpected error for corrupted losing occurrence: {err}"
        );
        assert!(!out_bad.exists());
    }

    #[test]
    fn promote_rejects_corrupted_executable_chunk_commitment_and_invalid_zstd() {
        let scratch = Scratch::new("promote-bad-exec");
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };

        let build_bad_exec_core = |name: &str, bad_zstd: bool| -> PathBuf {
            let dir = scratch.join(name);
            fs::create_dir_all(&dir).unwrap();
            let w = vec![0x55u8; 64];
            let w_id = PayloadId::of(&w);
            let (g_stored, g_chunk_sha256, decoded_nbytes) = if bad_zstd {
                let raw = b"not-a-valid-zstd-frame-at-all".to_vec();
                let chunk = protect::sha256(&raw).to_vec();
                (raw, vec![chunk], 16u64)
            } else {
                let plain = b"valid-graph-plaintext".to_vec();
                let (stored, mut meta) = protect::compress(&plain).unwrap();
                meta.chunk_sha256[0][0] ^= 0xff;
                (stored, meta.chunk_sha256, plain.len() as u64)
            };
            let g_id = PayloadId::of(&g_stored);
            write_companion_file(&dir, "weights/w.safetensors", &w);
            write_companion_file(
                &dir,
                "deployments/sm120-tp1/rank-0/graphs.safetensors",
                &g_stored,
            );
            let rank = wire::RankBody {
                rank: 0,
                deployment_id: "sm120-tp1".into(),
                context: Some(runtime::Context::default()),
                allocations: vec![wire::Allocation {
                    name: "w".into(),
                    nbytes: 64,
                    alignment: 256,
                    address: Some(0x1000),
                    memory: runtime::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![wire::Initializer {
                    allocation: "w".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: w_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                }],
                resources: vec![wire::ExecutableResource {
                    resource_id: 1,
                    kind: wire::ExecutableKind::Graph as i32,
                    stored: Some(wire::PayloadSlice {
                        payload_id: g_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: g_stored.len() as u64,
                    }),
                    decoded_nbytes,
                    chunk_nbytes: schema::MAX_CHUNK as u32,
                    chunk_sha256: g_chunk_sha256,
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                payloads: vec![
                    wire::PayloadDescriptor {
                        id: w_id.as_bytes().to_vec(),
                        nbytes: 64,
                    },
                    wire::PayloadDescriptor {
                        id: g_id.as_bytes().to_vec(),
                        nbytes: g_stored.len() as u64,
                    },
                ],
                ..Default::default()
            };
            let rank_bytes = rank.encode_to_vec();
            let dep = wire::DeploymentBody {
                deployment_id: "sm120-tp1".into(),
                architecture: vec![12, 0],
                tensor_parallel: 1,
                contract: Some(runtime::ServingContract::default()),
                ranks: vec![wire::RankCommitment {
                    rank: 0,
                    body_digest: protect::sha256(&rank_bytes).to_vec(),
                }],
                payloads: vec![
                    wire::PayloadDescriptor {
                        id: w_id.as_bytes().to_vec(),
                        nbytes: 64,
                    },
                    wire::PayloadDescriptor {
                        id: g_id.as_bytes().to_vec(),
                        nbytes: g_stored.len() as u64,
                    },
                ],
                ..Default::default()
            };
            let dep_bytes = dep.encode_to_vec();
            let core = wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![0x88; 32],
                model_identity: "example/bad-exec".into(),
                hardware_identity: "sm120".into(),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/bad-exec".into(),
                    license_name: "Example".into(),
                    ..Default::default()
                }),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                deployments: vec![wire::DeploymentCommitment {
                    deployment_id: "sm120-tp1".into(),
                    body_digest: protect::sha256(&dep_bytes).to_vec(),
                }],
                ..Default::default()
            };
            let mut builder =
                protect::EnvelopeBuilder::new(core.encode_to_vec(), public_key, [0x88; 32])
                    .unwrap();
            builder.deployment(0, dep_bytes).unwrap();
            builder.rank(0, 0, rank_bytes).unwrap();
            let envelope = builder.sign(&key).unwrap();
            let locs = wire::LocationSet {
                version: schema::FORMAT_VERSION,
                locations: vec![
                    wire::PayloadLocation {
                        payload_id: w_id.as_bytes().to_vec(),
                        file: "weights/w.safetensors".into(),
                        tensor: COMPANION_TENSOR.into(),
                        external_repository_id: 0,
                    },
                    wire::PayloadLocation {
                        payload_id: g_id.as_bytes().to_vec(),
                        file: "deployments/sm120-tp1/rank-0/graphs.safetensors".into(),
                        tensor: COMPANION_TENSOR.into(),
                        external_repository_id: 0,
                    },
                ],
                available_deployments: vec!["sm120-tp1".into()],
                external_repositories: vec![],
            }
            .encode_to_vec();
            let mut out = File::create(dir.join("model.safetensors")).unwrap();
            let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
            writer
                .add(reader::MANIFEST, envelope.len() as u64, Source::Bytes(envelope))
                .unwrap();
            writer
                .add(reader::LOCATIONS, locs.len() as u64, Source::Bytes(locs))
                .unwrap();
            writer.finish().unwrap();
            dir
        };

        let bad_chunk_dir = build_bad_exec_core("bad-chunk", false);
        let bad_chunk_out = scratch.join("bad-chunk-out");
        let err = promote(
            &bad_chunk_dir,
            &bad_chunk_out,
            std::slice::from_ref(&publisher),
            "example",
            "example",
            None,
            &key,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("chunk content verification failed"),
            "unexpected error for corrupted chunk_sha256: {err}"
        );
        assert!(!bad_chunk_out.exists());

        let bad_zstd_dir = build_bad_exec_core("bad-zstd", true);
        let bad_zstd_out = scratch.join("bad-zstd-out");
        let err = promote(
            &bad_zstd_dir,
            &bad_zstd_out,
            std::slice::from_ref(&publisher),
            "example",
            "example",
            None,
            &key,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("verify executable resource"),
            "unexpected error for undecodable zstd frame: {err}"
        );
        assert!(!bad_zstd_out.exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn write_payload_companion_and_digest_streams_slice_in_one_pass() {
        let scratch = Scratch::new("companion-digest-one-pass");
        let base = fixture(&scratch);
        let packed = scratch.join("packed.safetensors");
        pack(&base.directory, &packed).unwrap();
        let container = Container::open(&packed).unwrap();
        let weight_slice = container.tensor("weights.layer-000").unwrap();
        let expected_id = PayloadId::of(&base.payload);
        let out_dir = scratch.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let (digest, reads) = container::count_payload_reads(std::slice::from_ref(&packed), || {
            container::write_payload_companion_and_digest(
                &out_dir,
                "weights/layer-000.safetensors",
                &weight_slice,
            )
        });
        assert_eq!(digest.unwrap(), expected_id);
        assert_eq!(reads, base.payload.len() as u64);
        let written = Container::open(&out_dir.join("weights/layer-000.safetensors")).unwrap();
        assert_eq!(written.tensor(COMPANION_TENSOR).unwrap().digest().unwrap(), expected_id);
    }
}
