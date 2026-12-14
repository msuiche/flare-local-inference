/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank assembly and immutable core publication.
use super::archive::{self, Container, Layout};
use super::protection;
use super::{
    ExportResult as Result, FilePart, FileSource, RankOutput, invalid, wire,
};
use prost::Message;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::Path,
    path::PathBuf,
    time::SystemTime,
};

#[derive(Clone, Debug)]
pub(crate) struct Role {
    pub kind: u32,
    pub owner: Option<usize>,
    pub span: wire::Span,
}
pub(crate) fn roles(index: &wire::ModelIndex) -> Result<Vec<Role>> {
    let mut result = Vec::new();
    for (owner, rank) in index.ranks.iter().enumerate() {
        let mut kinds = BTreeMap::new();
        for (kind, names) in [
            (
                2,
                rank.modules
                    .iter()
                    .map(|m| m.file.as_str())
                    .chain(rank.graphs.iter().map(|g| g.resource.as_str()))
                    .collect::<Vec<_>>(),
            ),
            (
                3,
                rank.modules
                    .iter()
                    .flat_map(|m| m.globals.iter().map(|g| g.file.as_str()))
                    .collect(),
            ),
            (
                4,
                rank.allocations
                    .iter()
                    .filter_map(|a| a.file.as_deref())
                    .collect(),
            ),
        ] {
            for name in names {
                if !rank.resources.contains_key(name)
                    || kinds
                        .insert(name, kind)
                        .is_some_and(|previous| previous != kind)
                {
                    return Err(invalid("missing or conflicting resource classification"));
                }
            }
        }
        if kinds.len() != rank.resources.len() {
            return Err(invalid("unclassified core resource"));
        }
        for (name, kind) in kinds {
            result.push(Role {
                kind,
                owner: Some(owner),
                span: rank.resources[name].clone(),
            });
        }
        if rank
            .allocations
            .iter()
            .flat_map(|a| &a.data_spans)
            .any(|s| !s.filename.is_empty())
        {
            return Err(invalid("allocation destination spans cannot name a file"));
        }
    }
    for asset in &index.assets {
        result.push(Role {
            kind: 3,
            owner: None,
            span: asset
                .payload
                .clone()
                .ok_or_else(|| invalid("asset lacks payload"))?,
        });
    }
    if let Some(engram) = &index.engram {
        for table in &engram.tables {
            if table.shards.is_empty() {
                result.push(Role {
                    kind: 4,
                    owner: None,
                    span: table
                        .weights
                        .clone()
                        .ok_or_else(|| invalid("embedding table lacks payload plane"))?,
                });
                if let Some(scales) =
                    helios_core::core::schema::engram_scales(table.encoding, &table.scales)?
                {
                    result.push(Role { kind: 4, owner: None, span: scales.clone() });
                }
            } else {
                if table.weights.is_some() || table.scales.is_some() {
                    return Err(invalid(
                        "partitioned embedding tables cannot also hold shared planes",
                    ));
                }
                for shard in &table.shards {
                    if shard.rank as usize >= index.ranks.len() {
                        return Err(invalid("embedding partition owner outside core ranks"));
                    }
                    result.push(Role {
                        kind: 4,
                        owner: Some(shard.rank as usize),
                        span: shard
                            .weights
                            .clone()
                            .ok_or_else(|| invalid("embedding partition lacks payload plane"))?,
                    });
                    if let Some(scales) =
                        helios_core::core::schema::engram_scales(table.encoding, &shard.scales)?
                    {
                        result.push(Role {
                            kind: 4,
                            owner: Some(shard.rank as usize),
                            span: scales.clone(),
                        });
                    }
                }
            }
        }
    }
    for role in &result {
        let span = &role.span;
        if !span.filename.is_empty() {
            archive::validate_filename(&span.filename)?;
            if index.version != 5 || role.kind != 4 {
                return Err(invalid(
                    "only stored data in model index 5 may reference a companion",
                ));
            }
        }
        if span.nbytes == 0 || span.offset.checked_add(span.nbytes).is_none() {
            return Err(invalid("empty or overflowing core resource"));
        }
    }
    let mut ordered: Vec<_> = result.iter().map(|r| &r.span).collect();
    ordered.sort_by_key(|s| (&s.filename, s.offset));
    for pair in ordered.windows(2) {
        if pair[0].filename == pair[1].filename && pair[0].offset + pair[0].nbytes > pair[1].offset
        {
            return Err(invalid("overlapping core resources"));
        }
    }
    Ok(result)
}
pub(crate) fn validate_index(index: &wire::ModelIndex, length: u64) -> Result<()> {
    if !matches!(index.version, 4 | 5) || index.ranks.is_empty() {
        return Err(invalid("unsupported model index"));
    }
    let mut spans: Vec<&wire::Span> = index
        .ranks
        .iter()
        .flat_map(|r| r.resources.values())
        .collect();
    spans.extend(index.assets.iter().filter_map(|a| a.payload.as_ref()));
    if let Some(engram) = &index.engram {
        for table in &engram.tables {
            if table.shards.is_empty() {
                spans.extend(table.weights.iter());
                spans.extend(table.scales.iter());
            } else {
                if table.weights.is_some() || table.scales.is_some() {
                    return Err(invalid(
                        "partitioned embedding tables cannot also hold shared planes",
                    ));
                }
                for shard in &table.shards {
                    spans.extend(shard.weights.iter());
                    spans.extend(shard.scales.iter());
                }
            }
        }
    }
    for span in spans {
        if !span.filename.is_empty() {
            archive::validate_filename(&span.filename)?;
            if index.version != 5 {
                return Err(invalid("companion references require model index 5"));
            }
        } else if span
            .offset
            .checked_add(span.nbytes)
            .is_none_or(|end| end > length)
        {
            return Err(invalid("resource exceeds model core payload"));
        }
    }
    if index
        .ranks
        .iter()
        .flat_map(|r| &r.allocations)
        .flat_map(|a| &a.data_spans)
        .any(|s| !s.filename.is_empty())
    {
        return Err(invalid("allocation destination spans cannot name a file"));
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
struct Sources {
    index: wire::ModelIndex,
    payload: Vec<FilePart>,
    /// Stable semantic weight groups resolved during capture.
    #[serde(default)]
    weight_payload: Option<super::WeightPayloadSources>,
    /// Platform identity detected on the preparing device.
    #[serde(default)]
    hardware: Option<String>,
    /// External 4 KiB-aligned extent tables published per rank for `Execution.async_transfers`.
    #[serde(default)]
    external_extents: Vec<super::ExternalExtentInput>,
    /// File-backed strided scatter initializers emitted into `RankBody.strided_initializers`.
    #[serde(default)]
    strided_initializers: Vec<super::ResolvedStridedInitializer>,
    /// Optional explicit deployment ID override for multi-deployment exports.
    #[serde(default)]
    deployment_id: Option<String>,
}
pub(crate) fn write_sources(path: &Path, rank: &RankOutput) -> Result<()> {
    let length = validate_payload(&rank.payload)?;
    validate_index(&rank.index, length)?;
    let mut output = BufWriter::new(
        OpenOptions::new().write(true).create_new(true).open(path)?,
    );
    serde_json::to_writer(
        &mut output,
        &Sources {
            index: rank.index.clone(),
            payload: rank.payload.clone(),
            weight_payload: rank.weight_payload.clone(),
            hardware: rank.hardware.clone(),
            external_extents: rank.external_extents.clone(),
            strided_initializers: rank.strided_initializers.clone(),
            deployment_id: rank.deployment_id.clone(),
        },
    )?;
    output.flush()?;
    output.get_ref().sync_all()?;
    Ok(())
}
/// Payload identities one staged rank source requires from the core cache.
pub(crate) fn source_payload_ids(path: &Path) -> Result<Vec<helios_core::core::PayloadId>> {
    let record: Sources = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    let mut ids = Vec::new();
    if let Some(sources) = record.weight_payload.as_ref() {
        if let Some(engram) = &sources.engram {
            for source in super::weight_reuse::engram_uses(engram) {
                let slice = source.slice.as_ref().ok_or_else(|| invalid("cached Engram plane has no slice"))?;
                ids.push(helios_core::core::PayloadId::from_bytes(slice.payload_id.as_slice().try_into()?));
            }
        }
        for group in sources
            .groups
            .iter()
            .chain(std::iter::once(&sources.initial_state))
        {
            if group.payload_id.is_empty() {
                continue;
            }
            let bytes: [u8; 32] = group
                .payload_id
                .as_slice()
                .try_into()
                .map_err(|_| invalid("staged payload id is not 32 bytes"))?;
            ids.push(helios_core::core::PayloadId::from_bytes(bytes));
        }
    }
    Ok(ids)
}

pub(crate) fn read_sources(path: &Path) -> Result<RankOutput> {
    let record: Sources = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    validate_index(&record.index, validate_payload(&record.payload)?)?;
    Ok(RankOutput {
        hardware: record.hardware,
        payload_leases: Default::default(),
        index: record.index,
        payload: record.payload,
        allocations: vec![],
        module_globals: vec![],
        external: vec![],
        staging: None,
        weight_payload: record.weight_payload,
        external_extents: record.external_extents,
        strided_initializers: record.strided_initializers,
        deployment_id: record.deployment_id,
    })
}
pub(crate) fn validate_payload(parts: &[FilePart]) -> Result<u64> {
    let mut end = 0;
    for part in parts {
        if part.offset < end || part.source.offset.checked_add(part.source.nbytes).is_none() {
            return Err(invalid(
                "core payload ranges must be ordered and disjoint",
            ));
        }
        end = part
            .offset
            .checked_add(part.source.nbytes)
            .ok_or_else(|| invalid("payload length overflow"))?;
    }
    Ok(end)
}
pub(crate) fn locate(parts: &[FilePart], span: &wire::Span) -> Result<Vec<FileSource>> {
    let end = span
        .offset
        .checked_add(span.nbytes)
        .ok_or_else(|| invalid("resource length overflow"))?;
    let first = parts
        .partition_point(|p| p.offset <= span.offset)
        .checked_sub(1)
        .ok_or_else(|| invalid("rank export resource lies outside its recorded sources"))?;
    if span.nbytes == 0 {
        let part = &parts[first];
        if span.offset
            > part
                .offset
                .checked_add(part.source.nbytes)
                .ok_or_else(|| invalid("payload length overflow"))?
        {
            return Err(invalid(
                "rank export resource lies outside its recorded sources",
            ));
        }
        return Ok(vec![FileSource {
            path: part.source.path.clone(),
            offset: part.source.offset + span.offset - part.offset,
            nbytes: 0,
        }]);
    }
    let mut cursor = span.offset;
    let mut found = Vec::new();
    for part in &parts[first..] {
        let stop = part
            .offset
            .checked_add(part.source.nbytes)
            .ok_or_else(|| invalid("payload length overflow"))?;
        if part.offset > cursor || cursor >= stop {
            break;
        }
        let size = end.min(stop) - cursor;
        found.push(FileSource {
            path: part.source.path.clone(),
            offset: part.source.offset + cursor - part.offset,
            nbytes: size,
        });
        cursor += size;
        if cursor == end {
            return Ok(found);
        }
    }
    Err(invalid(
        "rank export resource lies outside its recorded sources",
    ))
}

/// Validate captured rank outputs directly against their per-rank payloads without
/// synthesizing an intermediate merged legacy v4 `ModelIndex`.
pub(crate) fn validate_ranks(
    ranks: &[RankOutput],
    cluster: Option<&wire::Cluster>,
) -> Result<()> {
    let hardware = ranks
        .iter()
        .filter_map(|rank| rank.hardware.as_deref())
        .collect::<BTreeSet<_>>();
    if hardware.len() > 1 {
        return Err(invalid("rank exports disagree about the preparing device"));
    }
    if let Some(cluster) = cluster
        && ranks.len() != cluster.world as usize
    {
        return Err(invalid(
            "a multi-host core holds every rank of its cluster",
        ));
    }
    for (rank, source) in ranks.iter().enumerate() {
        if source.index.ranks.len() != 1 {
            return Err(invalid("rank export must contain one resource bundle"));
        }
        let bundle = &source.index.ranks[0];
        if bundle
            .allocations
            .iter()
            .flat_map(|a| &a.data_spans)
            .any(|s| !s.filename.is_empty())
        {
            return Err(invalid("allocation destination spans cannot name a file"));
        }
        for span in bundle.resources.values() {
            locate(&source.payload, span)?;
        }
        if rank == 0 {
            for asset in &source.index.assets {
                let span = asset
                    .payload
                    .as_ref()
                    .ok_or_else(|| invalid("asset lacks payload"))?;
                locate(&source.payload, span)?;
            }
            if let Some(engram) = &source.index.engram {
                for table in &engram.tables {
                    if table.shards.is_empty() {
                        locate(
                            &source.payload,
                            table.weights.as_ref().unwrap_or(&wire::Span::default()),
                        )?;
                        if let Some(scales) =
                            helios_core::core::schema::engram_scales(table.encoding, &table.scales)?
                        {
                            locate(&source.payload, scales)?;
                        }
                    } else {
                        if table.weights.is_some() || table.scales.is_some() {
                            return Err(invalid(
                                "partitioned embedding tables cannot also hold shared planes",
                            ));
                        }
                        for shard in &table.shards {
                            locate(
                                &source.payload,
                                shard.weights.as_ref().unwrap_or(&wire::Span::default()),
                            )?;
                            if let Some(scales) = helios_core::core::schema::engram_scales(
                                table.encoding,
                                &shard.scales,
                            )? {
                                locate(&source.payload, scales)?;
                            }
                        }
                    }
                }
            }
        } else if source.index.engram.is_some() {
            return Err(invalid(
                "offloaded embedding tables must be stored once on rank zero",
            ));
        }
    }
    Ok(())
}

use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

/// Signed hardware identity and deployment label of a core exported without a
/// device identity; it names no platform.
const UNKNOWN_DEVICE: &str = "unknown-device";

fn py_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}
fn decode_payload(value: &str) -> Result<Vec<FilePart>> {
    let tuples: Vec<(u64, String, u64, u64)> = serde_json::from_str(value)?;
    Ok(tuples
        .into_iter()
        .map(|(offset, path, source_offset, nbytes)| FilePart {
            offset,
            source: FileSource {
                path: path.into(),
                offset: source_offset,
                nbytes,
            },
        })
        .collect())
}
#[pyfunction]
#[pyo3(signature=(path,ranks,peer_memory,publisher,cluster,cache=None))]
fn export_payload(
    py: Python<'_>,
    path: String,
    ranks: Vec<String>,
    peer_memory: String,
    publisher: Option<String>,
    cluster: Option<String>,
    cache: Option<String>,
) -> PyResult<String> {
    py.detach(|| {
        let ranks: Result<Vec<_>> = ranks.iter().map(|p| read_sources(Path::new(p))).collect();
        let peers: Vec<wire::PeerMemory> = serde_json::from_str(&peer_memory)?;
        let cluster: Option<wire::Cluster> =
            cluster.as_deref().map(serde_json::from_str).transpose()?;
        let publisher = publisher
            .as_deref()
            .map(serde_json::from_str::<protection::PublisherRequest>)
            .transpose()?
            .map(|p| p.publisher())
            .transpose()?
            .ok_or_else(|| invalid("payload export requires a publisher identity"))?;
        let result = publish_payload(
            Path::new(&path),
            &ranks?,
            peers,
            cluster,
            &publisher,
            cache.map(PathBuf::from),
            false,
            "directory",
        )?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(serde_json::to_string(&result)?)
    })
    .map_err(py_error)
}
#[pyfunction]
#[pyo3(signature=(path,ranks,peer_memory,publisher,cluster,cache,no_weights=false,form="directory"))]
fn export_combine(
    py: Python<'_>,
    path: String,
    ranks: Vec<String>,
    peer_memory: String,
    publisher: Option<String>,
    cluster: Option<String>,
    cache: Option<String>,
    no_weights: bool,
    form: &str,
) -> PyResult<String> {
    py.detach(|| {
        let sources: Result<Vec<_>> = ranks.iter().map(|p| read_sources(Path::new(p))).collect();
        let sources = sources?;
        let peers: Vec<wire::PeerMemory> = serde_json::from_str(&peer_memory)?;
        let cluster: Option<wire::Cluster> =
            cluster.as_deref().map(serde_json::from_str).transpose()?;
        let publisher = publisher
            .as_deref()
            .map(serde_json::from_str::<protection::PublisherRequest>)
            .transpose()?
            .map(|p| p.publisher())
            .transpose()?;
        let publisher = publisher.ok_or_else(|| invalid("export requires a publisher identity"))?;
        let result = publish_payload(
            Path::new(&path),
            &sources,
            peers,
            cluster,
            &publisher,
            cache.map(PathBuf::from),
            no_weights,
            form,
        )?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(serde_json::to_string(&result)?)
    })
    .map_err(py_error)
}
#[pyfunction]
fn export_write_sources(
    py: Python<'_>,
    path: String,
    index: Vec<u8>,
    payload: String,
    hardware: Option<String>,
    weight_payload: Option<String>,
) -> PyResult<()> {
    py.detach(|| {
        let index = wire::ModelIndex::decode(index.as_slice())?;
        let payload = decode_payload(&payload)?;
        // Rewrites carry the captured side metadata forward: export naming needs the
        // real capture platform, and declared weight groups need their payload ids.
        let weight_payload = match weight_payload {
            Some(value) => Some(serde_json::from_str(&value)?),
            None => None,
        };
        write_sources(
            Path::new(&path),
            &RankOutput {
                hardware,
                payload_leases: Default::default(),
                index,
                payload,
                allocations: vec![],
                module_globals: vec![],
                external: vec![],
                staging: None,
                weight_payload,
                external_extents: vec![],
                strided_initializers: vec![],
                deployment_id: None,
            },
        )
    })
    .map_err(py_error)
}
#[pyfunction]
fn export_read_sources(py: Python<'_>, path: String) -> PyResult<String> {
    py.detach(|| {
        let rank = read_sources(Path::new(&path))?;
        let payload: Vec<_> = rank
            .payload
            .iter()
            .map(|p| {
                (
                    p.offset,
                    p.source.path.to_string_lossy().into_owned(),
                    p.source.offset,
                    p.source.nbytes,
                )
            })
            .collect();
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(serde_json::to_string(
            &serde_json::json!({
                "index":rank.index.encode_to_vec(),
                "payload":payload,
                "hardware":rank.hardware,
                "weight_payload":rank.weight_payload,
            }),
        )?)
    })
    .map_err(py_error)
}
/// Publish captured ranks of one tensor-parallel deployment in the payload
/// core format. The directory canonical form is produced; packed form is a
/// keyless container conversion of it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_payload(
    path: &Path,
    ranks: &[RankOutput],
    peer_memory: Vec<wire::PeerMemory>,
    cluster: Option<wire::Cluster>,
    publisher: &protection::Publisher,
    cache: Option<PathBuf>,
    no_weights: bool,
    form: &str,
) -> Result<serde_json::Value> {
    publish_payload_with_fd_limits(
        path,
        ranks,
        peer_memory,
        cluster,
        publisher,
        cache,
        no_weights,
        form,
        process_descriptor_limits(),
    )
}

#[allow(clippy::too_many_arguments)]
fn publish_payload_with_fd_limits(
    path: &Path,
    ranks: &[RankOutput],
    peer_memory: Vec<wire::PeerMemory>,
    cluster: Option<wire::Cluster>,
    publisher: &protection::Publisher,
    cache: Option<PathBuf>,
    no_weights: bool,
    form: &str,
    fd_limits: Option<DescriptorLimits>,
) -> Result<serde_json::Value> {
    if !matches!(form, "directory" | "packed") {
        return Err(invalid(format!("unknown core form {form:?}")));
    }
    use helios_core::core::{export as payload_export, schema::wire as pwire};
    if ranks.is_empty() {
        return Err(invalid("payload export requires at least one rank"));
    }
    // An empty destination publishes into the shared core cache only.
    let cache_only = path.as_os_str().is_empty();
    // The payload form is a directory at exactly the requested path. The
    // caller chooses directory output; this never rewrites the destination.
    if !cache_only && path.exists() {
        return Err(invalid("payload export destination already exists"));
    }
    if cache_only && cache.is_none() {
        return Err(invalid("cache-only export requires the core cache"));
    }
    if no_weights && cache.is_none() {
        return Err(invalid("no-weights export requires the core cache"));
    }
    if !cache_only {
        const RESERVED: &str = "payload export destination already exists";
        if path.exists() {
            return Err(invalid(RESERVED));
        }
    }
    validate_ranks(ranks, cluster.as_ref())?;
    let reused_engram = ranks[0]
        .weight_payload
        .as_ref()
        .and_then(|sources| sources.engram.as_ref());
    if reused_engram.is_some() && cache.is_none() {
        return Err(invalid("Engram reuse requires the core cache"));
    }
    let needs_cache = ranks.iter().any(|rank| {
        rank.weight_payload.as_ref().is_some_and(|sources| {
            sources
                .groups
                .iter()
                .chain(std::iter::once(&sources.initial_state))
                .any(|group| !group.payload_id.is_empty())
        })
    });
    if needs_cache && cache.is_none() {
        return Err(invalid(
            "declared capture payloads require the core cache; use --model-cache",
        ));
    }
    preflight_export_fds_with_limits(
        ranks,
        ranks[0].index.assets.len(),
        cache.is_some(),
        fd_limits,
    )?;
    let parent = if cache_only {
        cache.as_deref().unwrap_or(Path::new("."))
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    };
    fs::create_dir_all(parent)?;
    let staging_directory = tempfile::Builder::new()
        .prefix(".flare-payload-")
        .tempdir_in(parent)?;
    let staging = staging_directory.path().to_path_buf();
    let progress = helios_core::startup::StartupProgress::stderr_rows();
    let result = (|| -> Result<serde_json::Value> {
        let assembly = progress.phase("Assemble core payloads", Some(ranks.len() as u64));
        let root_rank = &ranks[0].index;
        let root_payload = &ranks[0].payload;
        let rank_count = u32::try_from(ranks.len()).map_err(|_| invalid("too many ranks"))?;
        let architecture = root_rank.ranks[0].architecture.clone();
        // Capture records a platform unless the request asked for no device
        // identity (`device_identity: "none"`). Such a core claims no platform:
        // its signed hardware identity and deployment use the unknown-device label.
        let platform = ranks.iter().find_map(|rank| rank.hardware.clone());
        let hardware_identity = platform
            .clone()
            .unwrap_or_else(|| UNKNOWN_DEVICE.to_string());
        let has_dynamic_extents = ranks.iter().any(|rank| {
            !rank.external_extents.is_empty()
                || rank.index.ranks.first().is_some_and(|bundle| {
                    bundle.allocations.iter().any(|alloc| {
                        alloc.sizing.as_ref().is_some_and(|s| {
                            s.capacity == wire::Capacity::DevicePool as i32
                        })
                    })
                })
        });
        let deployment_id = ranks[0]
            .deployment_id
            .clone()
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| match (cluster.is_some(), has_dynamic_extents) {
                (true, true) => format!("{hardware_identity}-tp{rank_count}-cluster-pool"),
                (true, false) => format!("{hardware_identity}-tp{rank_count}-cluster"),
                (false, true) => format!("{hardware_identity}-tp{rank_count}-pool"),
                (false, false) => format!("{hardware_identity}-tp{rank_count}"),
            });
        let mut core_payloads = Vec::new();
        let mut assets = Vec::new();
        for (position, asset) in root_rank.assets.iter().enumerate() {
            let span = asset
                .payload
                .as_ref()
                .ok_or_else(|| invalid("frontend asset lacks a payload"))?;
            let (id, nbytes, source) = payload_source(
                root_payload,
                span,
                &staging,
                &format!("frontend-{position}.payload"),
                None,
            )?;
            let tensor = format!(
                "frontend.{}",
                match asset.name.as_str() {
                    "tokenizer" => "tokenizer".to_string(),
                    "chat_template" | "chat-template" => "chat-template".to_string(),
                    other => other.replace('_', "-"),
                }
            );
            assets.push(pwire::FrontendAsset {
                name: asset.name.clone(),
                payload: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes,
                    }),
                    role: pwire::PayloadRole::Frontend as i32,
                }),
                sha256: hex_bytes(&asset.sha256)?,
            });
            core_payloads.push(payload_export::PublishPayload {
                role: pwire::PayloadRole::Frontend,
                relative: String::new(),
                source: source.into(),
                id,
                tensor: Some(tensor),
            });
        }
        let core_id = random_id()?;
        let core = pwire::CoreBody {
            format_version: helios_core::core::schema::FORMAT_VERSION,
            core_id: core_id.to_vec(),
            model_identity: root_rank
                .contract
                .as_ref()
                .map(|c| c.model_id.clone())
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| "model".into()),
            hardware_identity: hardware_identity.clone(),
            publisher: Some(pwire::PublisherMetadata {
                namespace: publisher.namespace.clone(),
                official_source: publisher.official_source.clone(),
                development: publisher.development,
                license_name: publisher
                    .license
                    .as_ref()
                    .map(|l| l.name.clone())
                    .unwrap_or_default(),
                license_link: publisher
                    .license
                    .as_ref()
                    .map(|l| l.link.clone())
                    .unwrap_or_default(),
                // Rank topology belongs to the deployment, never to publisher identity: a
                // publisher identity that encoded the rank count would prevent combining
                // independently exported tensor-parallel sizes into one core.
                ranks: 0,
            }),
            frontend: root_rank.frontend.clone(),
            sampling_defaults: root_rank.sampling_defaults.clone(),
            payloads: vec![],
            assets,
            deployments: vec![],
        };
        let cache_root = match cache.as_deref() {
            Some(path) => Some(helios_core::core::cache::Root::open(path)?),
            None => None,
        };
        let mut leases: LeaseMap = BTreeMap::new();
        let mut engram_payloads = Vec::new();
        let root_atom_dir = ranks[0]
            .weight_payload
            .as_ref()
            .and_then(|sources| sources.lcm_atom_dir.as_deref());
        let engram = if let Some(engram) = reused_engram {
            Some(cached_engram(
                engram,
                cache_root
                    .as_ref()
                    .ok_or_else(|| invalid("Engram reuse requires the core cache"))?,
                &deployment_id,
                root_atom_dir.is_some(),
                &mut engram_payloads,
                &mut leases,
            )?)
        } else {
            root_rank
                .engram
                .as_ref()
                .map(|engram| {
                    core_engram_with_atoms(
                        engram,
                        root_payload,
                        &staging,
                        &deployment_id,
                        &mut engram_payloads,
                        cache_root.as_ref(),
                        &mut leases,
                        root_atom_dir,
                    )
                })
                .transpose()?
        };
        // Cache object leases stay alive until publication completes, so GC cannot unlink a declared
        // payload between lookup and its slice reaching the publisher.
        let mut atom_sources: BTreeMap<
            helios_core::core::PayloadId,
            payload_export::PayloadSource,
        > = BTreeMap::new();
        let mut rank_plans = Vec::with_capacity(ranks.len());
        for (position, rank) in ranks.iter().enumerate() {
            assembly.detail(format!("rank {position}"));
            rank_plans.push(rank_plan_with_atoms(
                rank,
                position as u32,
                rank_count,
                &peer_memory,
                &staging,
                &deployment_id,
                cache_root.as_ref(),
                &mut leases,
                &mut atom_sources,
            )?);
            assembly.advance(1);
        }
        // When multiple ranks reference the same PayloadId under the same shared
        // relative path, keep the canonical path on the first occurrence and give
        // later occurrences unique placeholders so preflight passes while
        // publication deduplicates by PayloadId.
        let mut seen_cross_rank_ids: BTreeSet<helios_core::core::PayloadId> = BTreeSet::new();
        let mut used_cross_rank_paths: BTreeSet<String> = engram_payloads
            .iter()
            .map(|payload| payload.relative.clone())
            .collect();
        let mut dedup_counter = 0u64;
        for (rank_pos, plan) in rank_plans.iter_mut().enumerate() {
            for payload in &mut plan.payloads {
                if seen_cross_rank_ids.insert(payload.id) {
                    used_cross_rank_paths.insert(payload.relative.clone());
                } else if !used_cross_rank_paths.insert(payload.relative.clone()) {
                    loop {
                        let candidate = format!(
                            "weights/dedup/rank-{rank_pos}-{dedup_counter}.safetensors"
                        );
                        dedup_counter += 1;
                        if used_cross_rank_paths.insert(candidate.clone()) {
                            payload.relative = candidate;
                            break;
                        }
                    }
                }
            }
        }
        #[allow(deprecated)]
        let deployment = pwire::DeploymentBody {
            deployment_id: deployment_id.clone(),
            architecture,
            tensor_parallel: rank_count,
            contract: root_rank.contract.clone(),
            cluster: cluster.clone(),
            rebuild: root_rank.rebuild.clone(),
            engram,
            payloads: vec![],
            ranks: vec![],
            preparation: root_rank.preparation.clone(),
        };
        let staged_payloads =
            core_payloads.len() + rank_plans.iter().map(|r| r.payloads.len()).sum::<usize>();
        let request = payload_export::PublishRequest {
            core,
            payloads: core_payloads,
            deployments: vec![payload_export::PublishDeployment {
                body: deployment,
                ranks: rank_plans,
                payloads: engram_payloads,
            }],
            core_id,
            public_key: publisher.public_key().try_into().unwrap(),
            accepted: publisher.namespace.clone(),
            no_weights,
        };
        assembly.finish(format!("{rank_count} ranks"));
        let reuse = ranks.iter().any(|rank| rank.weight_payload.as_ref()
            .is_some_and(|sources| !sources.cached.is_empty() || sources.engram.is_some()));
        let cached_weights: Vec<_> = if reuse {
            let mut ids = BTreeSet::new();
            for rank in ranks {
                if let Some(sources) = &rank.weight_payload {
                    for descriptor in &sources.cached {
                        ids.insert(helios_core::core::PayloadId::from_bytes(descriptor.id.as_slice().try_into()?));
                    }
                    if let Some(engram) = &sources.engram {
                        for source in super::weight_reuse::engram_uses(engram) {
                            let slice = source.slice.as_ref().ok_or_else(|| invalid("cached Engram plane has no slice"))?;
                            ids.insert(helios_core::core::PayloadId::from_bytes(slice.payload_id.as_slice().try_into()?));
                        }
                    }
                }
            }
            leases
                .iter()
                .filter(|(id, _)| ids.contains(*id))
                .map(|(_, object)| object.clone())
                .collect()
        } else { Vec::new() };
        let cached_sources: Vec<_> = cached_weights.iter().map(|object|
            super::io::Source::from_file(object.file().clone(), object.slice().offset(), object.length()))
            .collect::<Result<_>>()?;
        if let Some(root) = cache_root {
            // The cache owns model-key encoding: an unusable identity is an
            // error, never a lossy rewrite that could merge two models.
            let model = helios_core::core::cache::model_key(&request.core.model_identity)?;
            let candidate = helios_core::core::naming::deployment_candidate(
                platform.as_deref(),
                &[rank_count],
                SystemTime::now(),
            )
            .ok_or_else(|| invalid("export naming requires a supported platform"))?;
            let mut staging_entry = root.stage_named(&model, &candidate)?;
            let published = if reuse { payload_export::publish_reusing_cached_weights(
                &request, publisher.signing_key(),
                payload_export::Destination::Cache(&root, &mut staging_entry), &cached_weights,
            )? } else { payload_export::publish(
                &request,
                publisher.signing_key(),
                payload_export::Destination::Cache(&root, &mut staging_entry),
            )? };
            for source in &cached_sources {
                if !source.identity().same_content(&super::io::Identity::of(&source.file)?) {
                    return Err(invalid("cached weight source changed during publication"));
                }
            }
            write_rank_atom_manifests(staging_entry.directory(), ranks)?;
            let commit = progress.phase("Commit core", None);
            let payload_ids: Vec<String> = published
                .payloads
                .iter()
                .map(|payload| payload.id.to_string())
                .collect();
            let placements: Vec<serde_json::Value> = published
                .payloads
                .iter()
                .filter_map(|payload| {
                    payload.tensor.as_ref().map(|tensor| {
                        serde_json::json!({"id": payload.id.to_string(), "tensor": tensor})
                    })
                })
                .collect();
            let pending = staging_entry.entry().to_string();
            let committed = match staging_entry.commit() {
                Ok(entry) => entry,
                Err(error) => {
                    // commit can fail after the entry rename (directory sync); that tree exists
                    // but is unselected and not collectable. Report and remove it best-effort.
                    let cleanup = root.remove(&model, &pending, false);
                    return Err(match cleanup {
                        Ok(()) => invalid(error.to_string()),
                        Err(cleanup) => invalid(format!(
                            "{error}; unselected cache entry {model}@{pending} could not be removed: {cleanup}"
                        )),
                    });
                }
            };
            let entry_id = committed.id().to_string();
            let model_key = committed.model().to_string();
            // Standalone output precedes this export's own default publication. A failure here
            // means the default was never touched by this export; remove only our own entry and
            // never clear or rewrite a ref someone else may have selected concurrently.
            if !cache_only {
                let standalone = (|| -> Result<()> {
                    if form == "packed" {
                        let directory = staging.join("packed");
                        root.export_entry(&committed, &directory)?;
                        let packed = staging.join("model.safetensors");
                        helios_core::core::conversion::pack(&directory, &packed)?;
                        fs::hard_link(&packed, path).map_err(|error| {
                            invalid(format!(
                                "publish packed core at {}: {error}",
                                path.display()
                            ))
                        })?;
                        // The core is published; a stale temporary is not a failure.
                        let _ = fs::remove_file(&packed);
                        helios_core::core::export::sync_destination_parent(path)?;
                    } else {
                        root.export_entry(&committed, path)?;
                    }
                    Ok(())
                })();
                if let Err(error) = standalone {
                    drop(committed);
                    return match root.remove(&model_key, &entry_id, false) {
                        Ok(()) => Err(error),
                        Err(cleanup) => Err(invalid(format!(
                            "{error}; the failed export left cache entry {model_key}@{entry_id}, which could not be removed: {cleanup}; remove it with `flare models remove`"
                        ))),
                    };
                }
            }
            // The entry is complete; this is the only step that selects it. `write_ref` renames
            // under the publication and model locks, so a failure after the rename may already be
            // visible. Do not guess or roll back another caller's selection.
            if let Err(error) = root.publish_entry(&committed) {
                drop(committed);
                return Err(invalid(format!(
                    "publishing the default for completed cache entry {model_key}@{entry_id} failed: {error}; the entry is retained and the ref update may already be visible; verify with `flare models list`"
                )));
            }
            commit.finish(committed.directory().display().to_string());
            return Ok(serde_json::json!({
                "format": format!("payload-{form}"),
                "destination": if cache_only {
                    "cache".to_string()
                } else {
                    format!("cache-and-{form}")
                },
                "path": (!cache_only).then(|| path.display().to_string()),
                "entry_path": committed.directory().display().to_string(),
                "model": committed.model(),
                "entry": committed.id(),
                "payloads": staged_payloads,
                "payload_ids": payload_ids,
                "placements": placements,
            }));
        }
        if cache_only {
            return Err(invalid("cache-only export requires the core cache"));
        }
        // Without a configured cache the tree is built in the private staging
        // workspace and published with the shared atomic no-replace rename.
        let core_directory = staging.join("core");
        fs::create_dir_all(&core_directory)?;
        let published = payload_export::publish(
            &request,
            publisher.signing_key(),
            payload_export::Destination::Directory(&core_directory),
        )?;
        write_rank_atom_manifests(&core_directory, ranks)?;
        let commit = progress.phase("Commit core", None);
        let payload_ids: Vec<String> = published
            .payloads
            .iter()
            .map(|payload| payload.id.to_string())
            .collect();
        let placements: Vec<serde_json::Value> = published
            .payloads
            .iter()
            .filter_map(|payload| {
                payload.tensor.as_ref().map(
                    |tensor| serde_json::json!({"id": payload.id.to_string(), "tensor": tensor}),
                )
            })
            .collect();
        if form == "packed" {
            let packed = staging.join("model.safetensors");
            helios_core::core::conversion::pack(&core_directory, &packed)?;
            fs::hard_link(&packed, path).map_err(|error| {
                invalid(format!(
                    "publish packed core at {}: {error}",
                    path.display()
                ))
            })?;
            // The core is published; a stale temporary is not a failure.
            let _ = fs::remove_file(&packed);
            helios_core::core::export::sync_destination_parent(path)?;
        } else {
            helios_core::core::export::publish_staged_directory(&core_directory, path)?;
        }
        commit.finish(path.display().to_string());
        Ok(serde_json::json!({
            "format": format!("payload-{form}"),
            "path": path.display().to_string(),
            "manifest_bytes": published.manifest.len(),
            "payloads": published.payloads.len(),
            "payload_ids": payload_ids,
            "placements": placements,
        }))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

type Materialized = (helios_core::core::PayloadId, u64, PathBuf);
type PayloadSource = (
    helios_core::core::PayloadId,
    u64,
    helios_core::core::container::Slice,
);
type ResolvedPlane = (
    PayloadSource,
    Option<helios_core::core::cache::PayloadObject>,
);
type LeaseMap =
    BTreeMap<helios_core::core::PayloadId, helios_core::core::cache::PayloadObject>;

const ENGRAM_IO_BUFFER_BYTES: usize = 4 << 20;
const ENGRAM_ASSEMBLY_WORKERS: usize = helios_core::core::export::MAX_PAYLOAD_INSTALL_WORKERS;

fn lease_payload(
    root: &helios_core::core::cache::Root,
    leases: &mut LeaseMap,
    id: helios_core::core::PayloadId,
) -> Result<Option<helios_core::core::cache::PayloadObject>> {
    if let Some(existing) = leases.get(&id) {
        return Ok(Some(existing.clone()));
    }
    let Some(opened) = root.payload(id)? else {
        return Ok(None);
    };
    leases.insert(id, opened.clone());
    Ok(Some(opened))
}

fn stream_pieces(
    pieces: &[FileSource],
    mut sink: Option<&mut dyn std::io::Write>,
) -> Result<helios_core::core::PayloadId> {
    use ring::digest::{Context, SHA256};
    use std::io::{Read, Seek};

    let total = pieces
        .iter()
        .fold(0u64, |sum, piece| sum.saturating_add(piece.nbytes));
    let capacity = usize::try_from(total)
        .unwrap_or(ENGRAM_IO_BUFFER_BYTES)
        .clamp(4096, ENGRAM_IO_BUFFER_BYTES);
    let mut context = Context::new(&SHA256);
    let mut buffer = vec![0u8; capacity];
    for piece in pieces {
        let mut source = File::open(&piece.path)?;
        source.seek(std::io::SeekFrom::Start(piece.offset))?;
        let mut remaining = piece.nbytes;
        while remaining > 0 {
            let chunk = remaining.min(buffer.len() as u64) as usize;
            source.read_exact(&mut buffer[..chunk])?;
            context.update(&buffer[..chunk]);
            if let Some(writer) = sink.as_deref_mut() {
                writer.write_all(&buffer[..chunk])?;
            }
            remaining -= chunk as u64;
        }
    }
    Ok(helios_core::core::PayloadId::from_digest(context.finish()))
}

fn materialize_pieces_to_file(
    pieces: &[FileSource],
    nbytes: u64,
    file: File,
    path: PathBuf,
) -> Result<Materialized> {
    let capacity = usize::try_from(nbytes)
        .unwrap_or(ENGRAM_IO_BUFFER_BYTES)
        .clamp(4096, ENGRAM_IO_BUFFER_BYTES);
    let writer = std::io::BufWriter::with_capacity(capacity, file);
    let write_result = (|| -> Result<helios_core::core::PayloadId> {
        let mut writer = writer;
        let id = stream_pieces(pieces, Some(&mut writer))?;
        let file = writer.into_inner().map_err(|error| error.into_error())?;
        file.sync_all()?;
        Ok(id)
    })();
    match write_result {
        Ok(id) => Ok((id, nbytes, path)),
        Err(error) => {
            let _ = fs::remove_file(&path);
            Err(error)
        }
    }
}

fn materialize_pieces(
    pieces: &[FileSource],
    nbytes: u64,
    staging: &Path,
    name: &str,
) -> Result<Materialized> {
    let path = staging.join(name);
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    materialize_pieces_to_file(pieces, nbytes, file, path)
}

fn resolve_payload_source(
    payload: &[FilePart],
    span: &wire::Span,
    staging: &Path,
    name: &str,
    cache: Option<(&helios_core::core::cache::Root, &LeaseMap)>,
) -> Result<ResolvedPlane> {
    use helios_core::core::{container::Slice, export::pin_file};
    let pieces = locate(payload, span)?;
    if let [piece] = pieces.as_slice() {
        let source = Slice::new(
            std::sync::Arc::new(File::open(&piece.path)?),
            piece.offset,
            piece.nbytes,
        )?;
        return Ok(((source.digest()?, span.nbytes, source), None));
    }
    if let Some((root, existing_leases)) = cache {
        let id = stream_pieces(&pieces, None)?;
        if let Some(existing) = existing_leases.get(&id)
            && existing.length() == span.nbytes
        {
            return Ok(((id, span.nbytes, existing.slice().clone()), None));
        }
        if let Some(object) = root.payload(id)?
            && object.length() == span.nbytes
        {
            let slice = object.slice().clone();
            return Ok(((id, span.nbytes, slice), Some(object)));
        }
    }
    let (id, nbytes, path) = materialize_pieces(&pieces, span.nbytes, staging, name)?;
    Ok(((id, nbytes, pin_file(&path, nbytes)?), None))
}

fn payload_source(
    payload: &[FilePart],
    span: &wire::Span,
    staging: &Path,
    name: &str,
    cache: Option<(&helios_core::core::cache::Root, &mut LeaseMap)>,
) -> Result<PayloadSource> {
    let ((id, nbytes, slice), opened) = resolve_payload_source(
        payload,
        span,
        staging,
        name,
        cache.as_ref().map(|(root, leases)| (*root, &**leases)),
    )?;
    let source = match (cache, opened) {
        (Some((_, leases)), Some(object)) => {
            leases.entry(id).or_insert(object).slice().clone()
        }
        _ => slice,
    };
    Ok((id, nbytes, source))
}

/// Translate declared provenance exactly: source tensors, their ordered
/// half-open per-axis ranges, concatenation axis, declared packing geometry, and
/// the statistic domain. Absent declarations stay absent rather than being
/// approximated from names.
fn prepared_provenance(
    view: &super::WeightPayloadView,
) -> (
    Vec<helios_core::core::schema::wire::WeightSource>,
    Option<helios_core::core::schema::wire::PackingParameters>,
    String,
) {
    use helios_core::core::schema::wire as pwire;
    let sources = view
        .sources
        .iter()
        .map(|source| pwire::WeightSource {
            tensor: source.tensor.clone(),
            ranges: source
                .ranges
                .iter()
                .map(|(begin, end)| pwire::TensorRange {
                    begin: *begin,
                    end: *end,
                })
                .collect(),
            concatenation_axis: source.concatenation_axis.unwrap_or(0),
            piece_encoding: source.piece_encoding.clone(),
            pieces: source
                .pieces
                .iter()
                .map(|piece| pwire::WeightPiece {
                    source_offset: piece.source_offset,
                    destination_offset: piece.destination_offset,
                    contiguous_bytes: piece.contiguous_bytes,
                    extents: piece.extents.clone(),
                    source_strides: piece.source_strides.clone(),
                    destination_strides: piece.destination_strides.clone(),
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    // Prefer declared geometry; a bare format name stays format-only rather than
    // having geometry inferred from it.
    let packing = match &view.packing_parameters {
        Some(parameters) => Some(pwire::PackingParameters {
            format: parameters.format.clone(),
            block_size: parameters.block_size,
            group_size: parameters.group_size,
            scale_atom_rows: parameters.scale_atom_rows,
            tile_order: parameters.tile_order,
            row_rotation: parameters.row_rotation,
            locality_tile: parameters.locality_tile,
        }),
        None => (!view.packing.is_empty()).then(|| pwire::PackingParameters {
            format: view.packing.clone(),
            ..Default::default()
        }),
    };
    (sources, packing, view.statistics_domain.clone())
}

fn hex_bytes(text: &str) -> Result<Vec<u8>> {
    if text.len() % 2 != 0 {
        return Err(invalid("invalid hexadecimal digest"));
    }
    (0..text.len())
        .step_by(2)
        .map(|index| {
            u8::from_str_radix(&text[index..index + 2], 16)
                .map_err(|_| invalid("invalid hexadecimal digest"))
        })
        .collect()
}

/// True when one semantic group's pieces on one allocation cover the range.
fn group_covers(
    spans: &[super::WeightPayloadSourceSpan],
    allocation: &str,
    start: u64,
    end: u64,
) -> bool {
    let mut pieces: Vec<(u64, u64)> = spans
        .iter()
        .filter(|span| span.allocation == allocation)
        .map(|span| {
            (
                span.destination_offset,
                span.destination_offset + span.nbytes,
            )
        })
        .collect();
    pieces.sort_unstable();
    let mut cursor = start;
    for (piece_start, piece_stop) in pieces {
        if piece_start > cursor {
            break;
        }
        cursor = cursor.max(piece_stop);
        if cursor >= end {
            return true;
        }
    }
    false
}

fn random_id() -> Result<[u8; 32]> {
    let mut bytes = [0u8; 32];
    let rng = ring::rand::SystemRandom::new();
    ring::rand::SecureRandom::fill(&rng, &mut bytes)
        .map_err(|_| invalid("core identity generation failed"))?;
    Ok(bytes)
}

fn safe_group(name: &str) -> Result<String> {
    let safe = !name.is_empty()
        && name != "."
        && name != ".."
        && name.len() <= 96
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if safe {
        Ok(name.to_string())
    } else {
        Err(invalid("unsafe weight group name"))
    }
}

pub(crate) fn safe_relative_stem(name: &str) -> Result<String> {
    if name.is_empty() || name.starts_with('/') || name.ends_with('/') {
        return Err(invalid("unsafe relative weight payload stem"));
    }
    let mut parts = Vec::new();
    for component in name.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return Err(invalid("unsafe relative weight payload stem"));
        }
        parts.push(safe_group(component)?);
    }
    if parts.is_empty() || parts.len() > 4 {
        return Err(invalid("unsafe relative weight payload stem"));
    }
    Ok(parts.join("/"))
}

fn write_rank_atom_manifests(directory: &Path, ranks: &[RankOutput]) -> Result<()> {
    for (position, rank) in ranks.iter().enumerate() {
        if let Some(sources) = rank.weight_payload.as_ref()
            && !sources.lcm_atoms.is_empty()
        {
            super::lcm_atoms::write_rank_manifest(directory, position as u32, &sources.lcm_atoms)?;
        }
    }
    Ok(())
}

fn estimated_export_fds(
    ranks: &[RankOutput],
    core_payloads: usize,
    has_cache: bool,
) -> (usize, usize, usize) {
    let mut distinct_cached = BTreeSet::new();
    let mut has_lcm_atoms = false;
    let mut uncached_groups = 0usize;
    let mut external_extent_cached_leases = 0usize;
    for rank in ranks {
        if let Some(sources) = &rank.weight_payload {
            for group in sources
                .groups
                .iter()
                .chain(std::iter::once(&sources.initial_state))
            {
                if !group.payload_id.is_empty() {
                    distinct_cached.insert(group.payload_id.as_slice());
                } else if !group.spans.is_empty() {
                    uncached_groups += 1;
                }
            }
            if !sources.lcm_atoms.is_empty() {
                has_lcm_atoms = true;
            }
            if let Some(engram) = &sources.engram {
                for source in super::weight_reuse::engram_uses(engram) {
                    if let Some(slice) = source.slice.as_ref() {
                        distinct_cached.insert(slice.payload_id.as_slice());
                    }
                }
            }
        }
        rank.visit_source_paths(|source| match source {
            super::RankSourcePath::PayloadPart { .. } => {}
            super::RankSourcePath::ExternalExtentDirectory { .. }
            | super::RankSourcePath::ExternalExtentSegment { .. }
            | super::RankSourcePath::StridedInitializer { .. } => {
                if has_cache {
                    external_extent_cached_leases += 1;
                } else {
                    uncached_groups += 1;
                }
            }
        });
    }
    let mut engram_cached_leases = 0usize;
    let mut engram_planes = 0usize;
    let reused_engram = ranks
        .first()
        .and_then(|rank| rank.weight_payload.as_ref())
        .and_then(|sources| sources.engram.as_ref());
    if reused_engram.is_none()
        && let Some(root_rank) = ranks.first()
        && let Some(engram) = &root_rank.index.engram
    {
        for table in &engram.tables {
            let spans: Vec<&wire::Span> = if table.shards.is_empty() {
                [table.weights.as_ref(), table.scales.as_ref()]
                    .into_iter()
                    .flatten()
                    .collect()
            } else {
                table
                    .shards
                    .iter()
                    .flat_map(|shard| [shard.weights.as_ref(), shard.scales.as_ref()])
                    .flatten()
                    .collect()
            };
            for span in spans {
                engram_planes += 1;
                let multi_file = locate(&root_rank.payload, span)
                    .map_or(true, |pieces| pieces.len() > 1);
                if multi_file && has_cache {
                    // Multi-file Engram planes can hit the core cache and retain a lease (2 FDs).
                    engram_cached_leases += 1;
                } else {
                    uncached_groups += 1;
                }
            }
        }
    }
    let engram_worker_fds = if engram_planes > 1 {
        engram_planes.min(ENGRAM_ASSEMBLY_WORKERS) * 2
    } else {
        0
    };
    // LCM atoms use lazy path-backed sources opened and closed per worker rather
    // than retaining one file descriptor per distinct atom.
    if has_lcm_atoms {
        uncached_groups = uncached_groups.saturating_add(1);
    }
    let cached_leases = distinct_cached
        .len()
        .saturating_add(engram_cached_leases)
        .saturating_add(external_extent_cached_leases);
    // Each deduplicated cache lease holds 2 FDs (data + flock); each uncached payload and
    // rank staging file holds 1 FD, plus parallel Engram assembly I/O and runtime headroom.
    let required = cached_leases
        .saturating_mul(2)
        .saturating_add(uncached_groups)
        .saturating_add(engram_worker_fds)
        .saturating_add(core_payloads)
        .saturating_add(ranks.len().saturating_mul(4))
        .saturating_add(64);
    (required, cached_leases, uncached_groups)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DescriptorLimits {
    open: usize,
    soft: Option<u64>,
    hard: Option<u64>,
}

#[cfg(unix)]
fn current_open_fds(soft: Option<u64>) -> usize {
    #[cfg(target_os = "linux")]
    const FD_DIR: &str = "/proc/self/fd";
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    const FD_DIR: &str = "/dev/fd";

    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        match fs::read_dir(FD_DIR) {
            Ok(entries) => entries
                .filter_map(std::result::Result::ok)
                .count()
                .saturating_sub(1),
            // Process already exhausted its per-process descriptor table; fail closed at `soft`.
            Err(error) if error.raw_os_error() == Some(libc::EMFILE) => soft
                .and_then(|limit| usize::try_from(limit).ok())
                .unwrap_or(usize::MAX),
            // If the FD directory is unavailable (for example, unmounted procfs in a sandbox),
            // fall back to 0 so the incremental assembly estimate still runs.
            Err(_) => 0,
        }
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    )))]
    {
        let _ = soft;
        0
    }
}

fn process_descriptor_limits() -> Option<DescriptorLimits> {
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` initializes the provided `libc::rlimit` struct.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
            return None;
        }
        #[allow(clippy::unnecessary_cast)]
        let soft = (limit.rlim_cur != libc::RLIM_INFINITY).then_some(limit.rlim_cur as u64);
        #[allow(clippy::unnecessary_cast)]
        let hard = (limit.rlim_max != libc::RLIM_INFINITY).then_some(limit.rlim_max as u64);
        let open = current_open_fds(soft);
        Some(DescriptorLimits { open, soft, hard })
    }
    #[cfg(not(unix))]
    {
        None
    }
}

fn preflight_export_fds_with_limits(
    ranks: &[RankOutput],
    core_payloads: usize,
    has_cache: bool,
    limits: Option<DescriptorLimits>,
) -> Result<()> {
    let Some(limits) = limits else {
        return Ok(());
    };
    let Some(soft) = limits.soft else {
        return Ok(());
    };
    let (assembly, cached_leases, uncached_groups) =
        estimated_export_fds(ranks, core_payloads, has_cache);
    let open = u64::try_from(limits.open).unwrap_or(u64::MAX);
    let required = open.saturating_add(u64::try_from(assembly).unwrap_or(u64::MAX));
    if required > soft {
        let advice = match limits.hard {
            Some(hard) if required > hard => format!(
                concat!(
                    "exceeding the current soft limit of {soft} and hard limit of {hard}; ",
                    "raise the process hard limit to at least {required} ",
                    "and set `ulimit -Sn {required}` before exporting"
                ),
                soft = soft,
                hard = hard,
                required = required,
            ),
            _ => format!(
                concat!(
                    "exceeding the current soft limit of {soft}; ",
                    "raise it with `ulimit -Sn {required}` before exporting"
                ),
                soft = soft,
                required = required,
            ),
        };
        return Err(invalid(format!(
            concat!(
                "TP core export needs approximately {required} open file descriptors ",
                "({open} currently open, {cached_leases} cached leases, ",
                "{uncached_groups} uncached weight payloads), {advice}"
            ),
            required = required,
            open = open,
            cached_leases = cached_leases,
            uncached_groups = uncached_groups,
            advice = advice,
        )));
    }
    Ok(())
}

fn cached_engram(
    engram: &helios_core::core::schema::wire::Engram,
    root: &helios_core::core::cache::Root,
    deployment: &str,
    canonical_shards: bool,
    installed: &mut Vec<helios_core::core::export::PublishPayload>,
    leases: &mut LeaseMap,
) -> Result<helios_core::core::schema::wire::Engram> {
    use helios_core::core::{PayloadId, export::PublishPayload, schema::wire as pwire};
    for (index, table) in engram.tables.iter().enumerate() {
        let mut planes = vec![
            (
                format!("weights/engram-{index}-weights.safetensors"),
                &table.weights,
            ),
            (
                format!("weights/engram-{index}-scales.safetensors"),
                &table.scales,
            ),
        ];
        for (position, shard) in table.shards.iter().enumerate() {
            let (weights_path, scales_path) = if canonical_shards {
                (
                    format!("weights/shard-{position:02}/engram-{index}-weights.safetensors"),
                    format!("weights/shard-{position:02}/engram-{index}-scales.safetensors"),
                )
            } else {
                (
                    format!("deployments/{deployment}/engram-{index}-shard-{position}-weights.safetensors"),
                    format!("deployments/{deployment}/engram-{index}-shard-{position}-scales.safetensors"),
                )
            };
            planes.extend([(weights_path, &shard.weights), (scales_path, &shard.scales)]);
        }
        for (relative, source) in planes {
            let Some(source) = source else { continue };
            let slice = source
                .slice
                .as_ref()
                .ok_or_else(|| invalid("cached Engram plane has no slice"))?;
            let id = PayloadId::from_bytes(slice.payload_id.as_slice().try_into()?);
            let object = lease_payload(root, leases, id)?
                .ok_or_else(|| invalid(format!("missing cached Engram payload {id}")))?;
            if slice
                .offset
                .checked_add(slice.nbytes)
                .is_none_or(|end| end > object.length())
            {
                return Err(invalid("cached Engram plane exceeds its payload object"));
            }
            installed.push(PublishPayload {
                role: pwire::PayloadRole::Weights,
                relative,
                source: object.slice().clone().into(),
                id,
                tensor: None,
            });
        }
    }
    Ok(engram.clone())
}

#[cfg(test)]
fn core_engram(
    engram: &wire::Engram,
    payload: &[FilePart],
    staging: &Path,
    deployment: &str,
    installed: &mut Vec<helios_core::core::export::PublishPayload>,
    cache: Option<&helios_core::core::cache::Root>,
    leases: &mut LeaseMap,
) -> Result<helios_core::core::schema::wire::Engram> {
    core_engram_with_atoms(
        engram, payload, staging, deployment, installed, cache, leases, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn core_engram_with_atoms(
    engram: &wire::Engram,
    payload: &[FilePart],
    staging: &Path,
    deployment: &str,
    installed: &mut Vec<helios_core::core::export::PublishPayload>,
    cache: Option<&helios_core::core::cache::Root>,
    leases: &mut LeaseMap,
    atom_dir: Option<&Path>,
) -> Result<helios_core::core::schema::wire::Engram> {
    use helios_core::core::schema::wire as pwire;

    struct PlaneJob<'a> {
        span: &'a wire::Span,
        staging_name: String,
        relative: String,
    }

    enum TablePlan {
        Shared {
            weights_idx: usize,
            scales_idx: Option<usize>,
        },
        Partitioned(Vec<(u32, u64, u64, usize, Option<usize>)>),
    }

    let mut jobs = Vec::new();
    let mut plans = Vec::with_capacity(engram.tables.len());
    for (index, table) in engram.tables.iter().enumerate() {
        if table.shards.is_empty() {
            let weights_span = table
                .weights
                .as_ref()
                .ok_or_else(|| invalid("engram table lacks weights"))?;
            let weights_idx = jobs.len();
            jobs.push(PlaneJob {
                span: weights_span,
                staging_name: format!("engram-{index}-w.payload"),
                relative: format!("weights/engram-{index}-weights.safetensors"),
            });
            let scales_idx = helios_core::core::schema::engram_scales(table.encoding, &table.scales)?
                .map(|scales_span| {
                    let idx = jobs.len();
                    jobs.push(PlaneJob {
                        span: scales_span,
                        staging_name: format!("engram-{index}-s.payload"),
                        relative: format!("weights/engram-{index}-scales.safetensors"),
                    });
                    idx
                });
            plans.push(TablePlan::Shared {
                weights_idx,
                scales_idx,
            });
        } else {
            if table.weights.is_some() || table.scales.is_some() {
                return Err(invalid(
                    "partitioned engram table cannot also carry shared planes",
                ));
            }
            let mut shard_plans = Vec::with_capacity(table.shards.len());
            let mut current_rank: Option<u32> = None;
            let mut expected_row = 0u64;
            for (position, shard) in table.shards.iter().enumerate() {
                let rank_ok = match current_rank {
                    None => shard.rank == 0,
                    Some(prev) => shard.rank == prev || shard.rank == prev + 1,
                };
                if !rank_ok || shard.first_row != expected_row || shard.rows == 0 {
                    return Err(invalid(
                        "engram partitions must cover table rows in rank order",
                    ));
                }
                current_rank = Some(shard.rank);
                expected_row = expected_row
                    .checked_add(shard.rows)
                    .ok_or_else(|| invalid("engram partition overflow"))?;
                let weights_span = shard
                    .weights
                    .as_ref()
                    .ok_or_else(|| invalid("engram shard lacks weights"))?;
                let (weights_relative, scales_relative) = if atom_dir.is_some() {
                    (
                        format!("weights/shard-{position:02}/engram-{index}-weights.safetensors"),
                        format!("weights/shard-{position:02}/engram-{index}-scales.safetensors"),
                    )
                } else {
                    (
                        format!(
                            "deployments/{deployment}/engram-{index}-shard-{position}-weights.safetensors"
                        ),
                        format!(
                            "deployments/{deployment}/engram-{index}-shard-{position}-scales.safetensors"
                        ),
                    )
                };
                let weights_idx = jobs.len();
                jobs.push(PlaneJob {
                    span: weights_span,
                    staging_name: format!("engram-{index}-shard-{position}-w.payload"),
                    relative: weights_relative,
                });
                let scales_idx =
                    helios_core::core::schema::engram_scales(table.encoding, &shard.scales)?.map(
                        |scales_span| {
                            let idx = jobs.len();
                            jobs.push(PlaneJob {
                                span: scales_span,
                                staging_name: format!("engram-{index}-shard-{position}-s.payload"),
                                relative: scales_relative,
                            });
                            idx
                        },
                    );
                shard_plans.push((
                    shard.rank,
                    shard.first_row,
                    shard.rows,
                    weights_idx,
                    scales_idx,
                ));
            }
            if expected_row != table.rows {
                return Err(invalid("engram partitions must cover all table rows"));
            }
            plans.push(TablePlan::Partitioned(shard_plans));
        }
    }

    let existing_leases = &*leases;
    let resolved = helios_core::core::export::run_payload_workers(
        jobs.len(),
        ENGRAM_ASSEMBLY_WORKERS,
        |index| jobs[index].span.nbytes,
        |index| -> Result<(
            (
                helios_core::core::PayloadId,
                u64,
                helios_core::core::export::PayloadSource,
            ),
            Option<helios_core::core::cache::PayloadObject>,
        )> {
            let job = &jobs[index];
            if let Some(atom_dir) = atom_dir
                && cache.is_none()
            {
                let pieces = locate(payload, job.span)?;
                let id = stream_pieces(&pieces, None)?;
                let source = super::lcm_atoms::store_pieces_as_atom_blob(
                    atom_dir,
                    &pieces,
                    id,
                    job.span.nbytes,
                )?;
                return Ok(((id, job.span.nbytes, source), None));
            }
            let ((id, nbytes, slice), opened) = resolve_payload_source(
                payload,
                job.span,
                staging,
                &job.staging_name,
                cache.map(|root| (root, existing_leases)),
            )?;
            Ok(((id, nbytes, slice.into()), opened))
        },
        |error| invalid(format!("spawn Engram plane worker: {error}")),
        || invalid("Engram plane worker panicked"),
    );
    let mut resolved = match resolved {
        Ok(resolved) => resolved,
        Err(error) => {
            for job in &jobs {
                let _ = fs::remove_file(staging.join(&job.staging_name));
            }
            return Err(error);
        }
    };

    for (job, ((id, _, source), opened)) in jobs.iter().zip(&mut resolved) {
        let publish_source = if let Some(object) = opened.take() {
            let leased: helios_core::core::export::PayloadSource =
                leases.entry(*id).or_insert(object).slice().clone().into();
            *source = leased.clone();
            leased
        } else {
            source.clone()
        };
        installed.push(helios_core::core::export::PublishPayload {
            role: pwire::PayloadRole::Weights,
            relative: job.relative.clone(),
            source: publish_source,
            id: *id,
            tensor: None,
        });
    }

    let use_of = |id: &helios_core::core::PayloadId, nbytes: u64| pwire::PayloadUse {
        slice: Some(pwire::PayloadSlice {
            payload_id: id.as_bytes().to_vec(),
            offset: 0,
            nbytes,
        }),
        role: pwire::PayloadRole::Weights as i32,
    };
    let mut tables = Vec::with_capacity(engram.tables.len());
    for (table, plan) in engram.tables.iter().zip(plans) {
        let (weights, scales, shards) = match plan {
            TablePlan::Shared {
                weights_idx,
                scales_idx,
            } => {
                let ((w_id, w_len, _), _) = &resolved[weights_idx];
                let scales = scales_idx.map(|idx| {
                    let ((s_id, s_len, _), _) = &resolved[idx];
                    use_of(s_id, *s_len)
                });
                (Some(use_of(w_id, *w_len)), scales, Vec::new())
            }
            TablePlan::Partitioned(shard_plans) => {
                let mut shards = Vec::with_capacity(shard_plans.len());
                for (rank, first_row, rows, weights_idx, scales_idx) in shard_plans {
                    let ((w_id, w_len, _), _) = &resolved[weights_idx];
                    let scales = scales_idx.map(|idx| {
                        let ((s_id, s_len, _), _) = &resolved[idx];
                        use_of(s_id, *s_len)
                    });
                    shards.push(pwire::EngramTableShard {
                        rank,
                        first_row,
                        rows,
                        weights: Some(use_of(w_id, *w_len)),
                        scales,
                    });
                }
                (None, None, shards)
            }
        };
        tables.push(pwire::EngramTable {
            layer: table.layer,
            rows: table.rows,
            embedding_width: table.embedding_width,
            scale_block: table.scale_block,
            weights,
            scales,
            hash: table.hash.as_ref().map(|hash| pwire::EngramHash {
                method: hash.method,
                orders: hash.orders.clone(),
                multipliers: hash.multipliers.clone(),
                primes: hash.primes.clone(),
                offsets: hash.offsets.clone(),
            }),
            weight_buffer: table.weight_buffer.clone(),
            scale_buffer: table.scale_buffer.clone(),
            hash_buffer: table.hash_buffer.clone(),
            ready_event: table.ready_event.clone(),
            encoding: table.encoding,
            request_buffer: table.request_buffer.clone(),
            global_scale: table.global_scale,
            shards,
            prefetch_buffer: table.prefetch_buffer.clone(),
        });
    }
    Ok(pwire::Engram {
        token_map: engram.token_map.clone(),
        pad_token_id: engram.pad_token_id,
        compressed_vocabulary: engram.compressed_vocabulary,
        tables,
    })
}

/// Accumulates one rank's initial-state bytes into a single payload file.
struct StateFile {
    path: PathBuf,
    file: File,
    hasher: sha2::Sha256,
    offset: u64,
}

impl StateFile {
    fn new(path: PathBuf) -> Result<Self> {
        let file = File::create(&path)?;
        Ok(Self {
            path,
            file,
            hasher: sha2::Digest::new(),
            offset: 0,
        })
    }

    fn append(&mut self, payload: &[FilePart], span: &wire::Span) -> Result<(u64, u64)> {
        use sha2::Digest;
        let start = self.offset;
        for piece in locate(payload, span)? {
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut source = File::open(&piece.path)?;
            source.seek(SeekFrom::Start(piece.offset))?;
            let mut remaining = piece.nbytes;
            let mut buffer = vec![0u8; 1 << 20];
            while remaining > 0 {
                let chunk = remaining.min(buffer.len() as u64) as usize;
                source.read_exact(&mut buffer[..chunk])?;
                self.hasher.update(&buffer[..chunk]);
                self.file.write_all(&buffer[..chunk])?;
                remaining -= chunk as u64;
            }
            self.offset = self
                .offset
                .checked_add(piece.nbytes)
                .ok_or_else(|| invalid("initial-state length overflow"))?;
        }
        Ok((start, self.offset - start))
    }

    fn finish(self) -> Result<(helios_core::core::PayloadId, u64, PathBuf)> {
        use sha2::Digest;
        self.file.sync_all()?;
        let digest: [u8; 32] = self.hasher.finalize().into();
        Ok((
            helios_core::core::PayloadId::from_bytes(digest),
            self.offset,
            self.path,
        ))
    }
}

/// Convert one captured rank into a core rank plan.
///
/// Semantic weight groups keep their declared storage class: stable groups are
/// canonical (`weights/<group>` at TP1), tensor-parallel-specific
/// (`weights/tp<N>/rank-R/<group>` above TP1, so distinct exported sizes cannot
/// share one relative path), tuned
/// groups are deployment/rank scoped. Every other retained byte — unclassified
/// captures, residual state, module globals — is appended to one per-rank
/// initial-state payload with signed slices.
#[allow(dead_code)]
fn rank_plan(
    rank: &RankOutput,
    rank_index: u32,
    tensor_parallel: u32,
    peers: &[wire::PeerMemory],
    staging: &Path,
    deployment_id: &str,
    cache: Option<&helios_core::core::cache::Root>,
    leases: &mut LeaseMap,
) -> Result<helios_core::core::export::PublishRank> {
    let mut atom_sources = BTreeMap::new();
    rank_plan_with_atoms(
        rank,
        rank_index,
        tensor_parallel,
        peers,
        staging,
        deployment_id,
        cache,
        leases,
        &mut atom_sources,
    )
}

#[allow(clippy::too_many_arguments)]
fn rank_plan_with_atoms(
    rank: &RankOutput,
    rank_index: u32,
    tensor_parallel: u32,
    peers: &[wire::PeerMemory],
    staging: &Path,
    deployment_id: &str,
    cache: Option<&helios_core::core::cache::Root>,
    leases: &mut LeaseMap,
    atom_sources: &mut BTreeMap<
        helios_core::core::PayloadId,
        helios_core::core::export::PayloadSource,
    >,
) -> Result<helios_core::core::export::PublishRank> {
    use helios_core::core::{export as payload_export, schema::wire as pwire};
    let bundle = &rank.index.ranks[0];
    let mut allocations = Vec::with_capacity(bundle.allocations.len());
    for allocation in &bundle.allocations {
        allocations.push(pwire::Allocation {
            name: allocation.name.clone(),
            nbytes: allocation.nbytes,
            alignment: allocation.alignment,
            address: allocation.address,
            memory: allocation.memory,
            sizing: allocation.sizing.clone(),
            relocations: allocation.relocations.clone(),
        });
    }
    let mut payloads = Vec::new();
    let mut initializers = Vec::new();
    let mut strided_initializers = Vec::new();
    let mut rank_payload_ids: BTreeSet<helios_core::core::PayloadId> = BTreeSet::new();
    let mut state = StateFile::new(staging.join(format!("rank-{rank_index}-state.payload")))?;
    let canonical = tensor_parallel == 1;
    // A cached initial-state object and locally staged module globals are two payloads with the
    // same role; they need distinct canonical names or one would overwrite the other.
    let mut cached_state = false;

    if let Some(sources) = rank.weight_payload.as_ref() {
        for group in sources
            .groups
            .iter()
            .chain(std::iter::once(&sources.initial_state))
        {
            let tuned = group.storage.as_str() == "tuned" || group.name.ends_with(":tuned");
            let base = group.name.strip_suffix(":tuned").unwrap_or(&group.name);
            let base = safe_group(base)?;
            let is_state = std::ptr::eq(group, &sources.initial_state);
            let total: u64 = group.spans.iter().try_fold(0u64, |sum, span| {
                sum.checked_add(span.nbytes)
                    .ok_or_else(|| invalid("weight group overflow"))
            })?;
            if !group.payload_id.is_empty() {
                // Declared capture publishes each group as one shared cache object. `source_offset`
                // is relative to that object and already accounts for owner-anchored zero elision,
                // so no staging file is written or re-read here.
                let root = cache.ok_or_else(|| {
                    invalid("declared capture payloads require the core cache")
                })?;
                let id_bytes: [u8; 32] = group
                    .payload_id
                    .as_slice()
                    .try_into()
                    .map_err(|_| invalid("declared payload identity is not 32 bytes"))?;
                let id = helios_core::core::PayloadId::from_bytes(id_bytes);
                let object = lease_payload(root, leases, id)?.ok_or_else(|| {
                    invalid(format!(
                        "declared payload {id} is absent from the core cache"
                    ))
                })?;
                if object.length() != group.nbytes {
                    return Err(invalid(format!(
                        "declared payload {id} length {} differs from group {} length {}",
                        object.length(),
                        group.name,
                        group.nbytes
                    )));
                }
                let role = if is_state {
                    pwire::PayloadRole::InitialState
                } else if tuned {
                    pwire::PayloadRole::TunedWeights
                } else {
                    pwire::PayloadRole::Weights
                };
                if is_state {
                    cached_state = true;
                }
                let relative = if is_state {
                    format!(
                        "deployments/{deployment_id}/rank-{rank_index}/initial-state.safetensors"
                    )
                } else if tuned {
                    format!("weights/tuned/{deployment_id}/rank-{rank_index}/{base}.safetensors")
                } else if canonical {
                    format!("weights/{base}.safetensors")
                } else {
                    format!("weights/tp{tensor_parallel}/rank-{rank_index}/{base}.safetensors")
                };
                if rank_payload_ids.insert(id) {
                    payloads.push(payload_export::PublishPayload {
                        role,
                        relative,
                        source: object.slice().clone().into(),
                        id,
                        tensor: None,
                    });
                }
                if group.spans.is_empty() {
                    return Err(invalid(format!(
                        "declared payload {} has no spans",
                        group.name
                    )));
                }
                for span in &group.spans {
                    if span.nbytes == 0 {
                        continue;
                    }
                    let end = span
                        .source_offset
                        .checked_add(span.nbytes)
                        .ok_or_else(|| invalid("declared payload span overflow"))?;
                    if end > group.nbytes {
                        return Err(invalid(format!(
                            "declared payload {} span exceeds its stored bytes",
                            group.name
                        )));
                    }
                    initializers.push(pwire::Initializer {
                        allocation: span.allocation.clone(),
                        destination_offset: span.destination_offset,
                        source: Some(pwire::PayloadUse {
                            slice: Some(pwire::PayloadSlice {
                                payload_id: group.payload_id.clone(),
                                offset: span.source_offset,
                                nbytes: span.nbytes,
                            }),
                            role: role as i32,
                        }),
                    });
                }
                continue;
            }
            if is_state {
                for span in &group.spans {
                    if span.nbytes == 0 {
                        continue;
                    }
                    let wire_span = wire::Span {
                        offset: span.source_offset,
                        nbytes: span.nbytes,
                        filename: String::new(),
                    };
                    let (offset, nbytes) = state.append(&rank.payload, &wire_span)?;
                    initializers.push(pwire::Initializer {
                        allocation: span.allocation.clone(),
                        destination_offset: span.destination_offset,
                        source: Some(pwire::PayloadUse {
                            slice: Some(pwire::PayloadSlice {
                                payload_id: Vec::new(),
                                offset,
                                nbytes,
                            }),
                            role: pwire::PayloadRole::InitialState as i32,
                        }),
                    });
                }
                continue;
            }
            if total == 0 || group.spans.is_empty() {
                continue;
            }
            let storage_class = if tuned { "tuned" } else { "stable" };
            let (id, nbytes, path) = materialize_payload_spans(
                &rank.payload,
                &group.spans,
                staging,
                &format!("rank-{rank_index}-{storage_class}-{base}.payload"),
            )?;
            if nbytes == 0 {
                let _ = fs::remove_file(&path);
                continue;
            }
            let relative = if tuned {
                format!("weights/tuned/{deployment_id}/rank-{rank_index}/{base}.safetensors")
            } else if canonical {
                format!("weights/{base}.safetensors")
            } else {
                format!("weights/tp{tensor_parallel}/rank-{rank_index}/{base}.safetensors")
            };
            let role = if tuned {
                pwire::PayloadRole::TunedWeights
            } else {
                pwire::PayloadRole::Weights
            };
            if rank_payload_ids.insert(id) {
                payloads.push(payload_export::PublishPayload {
                    role,
                    relative,
                    source: payload_export::pin_file(&path, nbytes)?.into(),
                    id,
                    tensor: None,
                });
            }
            let mut offset = 0u64;
            for span in &group.spans {
                if span.nbytes == 0 {
                    continue;
                }
                initializers.push(pwire::Initializer {
                    allocation: span.allocation.clone(),
                    destination_offset: span.destination_offset,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset,
                            nbytes: span.nbytes,
                        }),
                        role: role as i32,
                    }),
                });
                offset += span.nbytes;
            }
        }
        if !sources.lcm_atoms.is_empty() {
            let atom_dir = sources
                .lcm_atom_dir
                .as_deref()
                .ok_or_else(|| invalid("LCM atoms require lcm_atom_dir"))?;
            for atom in &sources.lcm_atoms {
                let id = helios_core::core::PayloadId::parse(&atom.payload_id_hex)?;
                let source = match atom_sources.get(&id) {
                    Some(existing) => {
                        if existing.len() != atom.nbytes {
                            return Err(invalid(format!(
                                "LCM atom {id} length {} differs from cached source length {}",
                                atom.nbytes,
                                existing.len()
                            )));
                        }
                        existing.clone()
                    }
                    None => {
                        let resolved =
                            super::lcm_atoms::atom_blob_source(atom_dir, id, atom.nbytes)?;
                        atom_sources.insert(id, resolved.clone());
                        resolved
                    }
                };
                if rank_payload_ids.insert(id) {
                    payloads.push(payload_export::PublishPayload {
                        role: super::lcm_atoms::atom_payload_role(atom),
                        relative: format!(
                            "weights/atoms/rank-{rank_index}/{}.safetensors",
                            atom.payload_id_hex
                        ),
                        source,
                        id,
                        tensor: None,
                    });
                }
                match super::lcm_atoms::atom_initializer_binding(atom, id, 0)? {
                    super::lcm_atoms::AtomInitBinding::Plain(init) => initializers.push(init),
                    super::lcm_atoms::AtomInitBinding::Strided(strided) => {
                        strided_initializers.push(strided)
                    }
                }
            }
        }
    } else {
        for allocation in &bundle.allocations {
            let Some(file) = allocation.file.as_ref() else {
                continue;
            };
            let span = bundle
                .resources
                .get(file)
                .ok_or_else(|| invalid("allocation names an absent resource"))?;
            let (offset, nbytes) = state.append(&rank.payload, span)?;
            if nbytes == 0 {
                continue;
            }
            let mut payload_offset = offset;
            for data_span in &allocation.data_spans {
                if data_span.nbytes == 0 {
                    continue;
                }
                initializers.push(pwire::Initializer {
                    allocation: allocation.name.clone(),
                    destination_offset: data_span.offset,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: Vec::new(),
                            offset: payload_offset,
                            nbytes: data_span.nbytes,
                        }),
                        role: pwire::PayloadRole::InitialState as i32,
                    }),
                });
                payload_offset += data_span.nbytes;
            }
        }
    }

    let mut resources = Vec::new();
    let mut modules = Vec::new();
    for (index, module) in bundle.modules.iter().enumerate() {
        let span = bundle
            .resources
            .get(&module.file)
            .ok_or_else(|| invalid("module names an absent resource"))?;
        let path = materialize_span(
            &rank.payload,
            span,
            staging,
            &format!("rank{rank_index}-cubin-{index}.plain"),
        )?;
        resources.push(payload_export::PublishResource {
            kind: pwire::ExecutableKind::Cubin,
            path,
            nbytes: span.nbytes,
        });
        let mut globals = Vec::new();
        for (global_index, global) in module.globals.iter().enumerate() {
            let span = bundle
                .resources
                .get(&global.file)
                .ok_or_else(|| invalid("module global names an absent resource"))?;
            let (offset, nbytes) = state.append(&rank.payload, span)?;
            if nbytes != global.nbytes {
                return Err(invalid(
                    "module global length differs from its stored bytes",
                ));
            }
            let _ = global_index;
            globals.push(pwire::ModuleGlobal {
                symbol: global.symbol.clone(),
                nbytes: global.nbytes,
                contents: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: Vec::new(),
                        offset,
                        nbytes,
                    }),
                    role: pwire::PayloadRole::InitialState as i32,
                }),
                relocations: global.relocations.clone(),
            });
        }
        modules.push(pwire::Module {
            name: module.name.clone(),
            cubin: index as u32,
            globals,
        });
    }
    let mut graphs = Vec::new();
    let cubin_count = resources.len() as u32;
    for (index, graph) in bundle.graphs.iter().enumerate() {
        let span = bundle
            .resources
            .get(&graph.resource)
            .ok_or_else(|| invalid("graph names an absent resource"))?;
        let path = materialize_span(
            &rank.payload,
            span,
            staging,
            &format!("rank{rank_index}-graph-{index}.plain"),
        )?;
        resources.push(payload_export::PublishResource {
            kind: pwire::ExecutableKind::Graph,
            path,
            nbytes: span.nbytes,
        });
        graphs.push(pwire::Graph {
            name: graph.name.clone(),
            flags: graph.flags,
            resource: cubin_count + index as u32,
            node_count: graph.node_count,
            edge_count: graph.edge_count,
            functions: graph.functions.clone(),
            min_compute_sms: graph.min_compute_sms,
            max_cluster_size: graph.max_cluster_size,
        });
    }

    // One initial-state payload per rank carries residual state and globals.
    let (state_id, state_nbytes, state_path) = state.finish()?;
    if state_nbytes > 0 {
        if rank_payload_ids.insert(state_id) {
            payloads.push(payload_export::PublishPayload {
                role: pwire::PayloadRole::InitialState,
                relative: if cached_state {
                    format!(
                        "deployments/{deployment_id}/rank-{rank_index}/initial-state-globals.safetensors"
                    )
                } else {
                    format!("deployments/{deployment_id}/rank-{rank_index}/initial-state.safetensors")
                },
                source: payload_export::pin_file(&state_path, state_nbytes)?.into(),
                id: state_id,
                tensor: None,
            });
        }
        for initializer in &mut initializers {
            if let Some(use_) = initializer.source.as_mut()
                && let Some(slice) = use_.slice.as_mut()
                && slice.payload_id.is_empty()
            {
                slice.payload_id = state_id.as_bytes().to_vec();
            }
        }
        for module in &mut modules {
            for global in &mut module.globals {
                if let Some(use_) = global.contents.as_mut()
                    && let Some(slice) = use_.slice.as_mut()
                {
                    slice.payload_id = state_id.as_bytes().to_vec();
                }
            }
        }
    } else {
        let _ = fs::remove_file(&state_path);
    }

    let peers = selected_peers(peers, rank_index)
        .into_iter()
        .map(|peer| wire::PeerMemory {
            owner: peer.owner,
            address: peer.address,
            nbytes: peer.nbytes,
            readers: peer.readers,
        })
        .collect();
    let prepared = match bundle.rebuild_weights.as_ref() {
        Some(catalog) => Some(convert_prepared(
            catalog,
            bundle,
            rank.weight_payload.as_ref(),
        )?),
        None => None,
    };
    let functions = bundle
        .functions
        .iter()
        .map(|function| pwire::Function {
            module: function.module.clone(),
            symbol: function.symbol.clone(),
            parameter_sizes: function.parameter_sizes.clone(),
            attributes: function.attributes.clone(),
        })
        .collect();
    let extent_atom_dir = rank
        .weight_payload
        .as_ref()
        .and_then(|sources| sources.lcm_atom_dir.as_deref());
    let resolve_extent_file = |path: &Path,
                               leases: &mut LeaseMap|
     -> Result<(
        helios_core::core::PayloadId,
        u64,
        payload_export::PayloadSource,
    )> {
        let nbytes = fs::metadata(path)?.len();
        if nbytes == 0 {
            return Err(invalid(format!(
                "external extent file {} is empty",
                path.display()
            )));
        }
        let pinned = payload_export::pin_file(path, nbytes)?;
        let id = pinned.digest()?;
        if let Some(root) = cache
            && let Some(object) = lease_payload(root, leases, id)?
            && object.length() == nbytes
        {
            return Ok((id, nbytes, object.slice().clone().into()));
        }
        if let Some(atom_dir) = extent_atom_dir {
            let source = super::lcm_atoms::store_slice_as_atom_blob(atom_dir, &pinned, id)?;
            return Ok((id, nbytes, source));
        }
        Ok((id, nbytes, pinned.into()))
    };
    let mut external_extents = Vec::with_capacity(rank.external_extents.len());
    for ext in &rank.external_extents {
        let safe_ch = safe_group(&ext.channel)?;
        let (dir_id, dir_nbytes, dir_source) = resolve_extent_file(&ext.directory, leases)?;
        let dir_relative = format!(
            "deployments/{deployment_id}/rank-{rank_index}/extents-{safe_ch}-dir.safetensors"
        );
        if rank_payload_ids.insert(dir_id) {
            payloads.push(payload_export::PublishPayload {
                role: pwire::PayloadRole::Weights,
                relative: dir_relative,
                source: dir_source.into(),
                id: dir_id,
                tensor: None,
            });
        }
        let mut segment_uses = Vec::with_capacity(ext.segments.len());
        for (seg_idx, seg_path) in ext.segments.iter().enumerate() {
            let (seg_id, seg_nbytes, seg_source) = resolve_extent_file(seg_path, leases)?;
            let seg_relative = match ext.segment_names.get(seg_idx) {
                Some(name) if !name.is_empty() => {
                    format!("weights/{}.safetensors", safe_relative_stem(name)?)
                }
                _ if canonical => format!("weights/extents-{safe_ch}-seg-{seg_idx}.safetensors"),
                _ => format!(
                    "weights/tp{tensor_parallel}/rank-{rank_index}/extents-{safe_ch}-seg-{seg_idx}.safetensors"
                ),
            };
            if rank_payload_ids.insert(seg_id) {
                payloads.push(payload_export::PublishPayload {
                    role: pwire::PayloadRole::Weights,
                    relative: seg_relative,
                    source: seg_source.into(),
                    id: seg_id,
                    tensor: None,
                });
            }
            segment_uses.push(pwire::PayloadUse {
                slice: Some(pwire::PayloadSlice {
                    payload_id: seg_id.as_bytes().to_vec(),
                    offset: 0,
                    nbytes: seg_nbytes,
                }),
                role: pwire::PayloadRole::Weights as i32,
            });
        }
        external_extents.push(pwire::ExternalExtentTable {
            channel: ext.channel.clone(),
            directory: Some(pwire::PayloadUse {
                slice: Some(pwire::PayloadSlice {
                    payload_id: dir_id.as_bytes().to_vec(),
                    offset: 0,
                    nbytes: dir_nbytes,
                }),
                role: pwire::PayloadRole::Weights as i32,
            }),
            segments: segment_uses,
        });
    }

    let mut seen_strided: HashMap<PathBuf, (helios_core::core::PayloadId, u64)> = HashMap::new();
    strided_initializers.reserve(rank.strided_initializers.len());
    for (strided_idx, init) in rank.strided_initializers.iter().enumerate() {
        let (seg_id, seg_nbytes) = if let Some(&cached) = seen_strided.get(&init.source_path) {
            cached
        } else {
            let (id, nbytes, source) = resolve_extent_file(&init.source_path, leases)?;
            let relative = match &init.payload_name {
                Some(name) if !name.is_empty() => {
                    let stem = safe_relative_stem(name)?;
                    if stem.contains('/') || canonical {
                        format!("weights/{stem}.safetensors")
                    } else {
                        format!("weights/tp{tensor_parallel}/rank-{rank_index}/{stem}.safetensors")
                    }
                }
                _ => {
                    let stem = format!("strided-seg-{strided_idx}");
                    if canonical {
                        format!("weights/{stem}.safetensors")
                    } else {
                        format!("weights/tp{tensor_parallel}/rank-{rank_index}/{stem}.safetensors")
                    }
                }
            };
            if rank_payload_ids.insert(id) {
                payloads.push(payload_export::PublishPayload {
                    role: pwire::PayloadRole::Weights,
                    relative,
                    source: source.into(),
                    id,
                    tensor: None,
                });
            }
            seen_strided.insert(init.source_path.clone(), (id, nbytes));
            (id, nbytes)
        };
        let total_nbytes = init
            .record_stride
            .checked_mul(init.record_count)
            .ok_or_else(|| invalid("strided initializer source extent overflow"))?;
        let end = init
            .source_offset
            .checked_add(total_nbytes)
            .ok_or_else(|| invalid("strided initializer source extent overflow"))?;
        if end > seg_nbytes {
            return Err(invalid(
                "strided initializer source extent exceeds segment file length",
            ));
        }
        strided_initializers.push(pwire::StridedInitializer {
            source: Some(pwire::PayloadUse {
                slice: Some(pwire::PayloadSlice {
                    payload_id: seg_id.as_bytes().to_vec(),
                    offset: init.source_offset,
                    nbytes: total_nbytes,
                }),
                role: pwire::PayloadRole::Weights as i32,
            }),
            record_stride: init.record_stride,
            record_count: init.record_count,
            fields: init
                .fields
                .iter()
                .map(|f| pwire::StridedField {
                    allocation: f.allocation.clone(),
                    destination_offset: f.destination_offset,
                    destination_stride: f.destination_stride,
                    source_offset: f.source_offset,
                    nbytes: f.nbytes,
                    inner_count: f.inner_count,
                    inner_source_stride: f.inner_source_stride,
                    inner_destination_stride: f.inner_destination_stride,
                })
                .collect(),
        });
    }

    payload_export::coalesce_initializers(&mut initializers)?;
    let mut body = pwire::RankBody {
            rank: rank_index,
            deployment_id: deployment_id.to_string(),
            context: bundle.context.clone(),
            reservations: bundle.reservations.clone(),
            allocations,
            initializers,
            strided_initializers,
            payloads: vec![],
            resources: vec![],
            modules,
            functions,
            graphs,
            events: bundle.events.clone(),
            peers,
            execution: bundle.execution.clone(),
            roce: bundle.roce.clone(),
            prepared_weights: prepared,
            compressed_prepared_weights: None,
            external_extents,
    };
    helios_core::core::prepared_weights::compact(&mut body)?;
    Ok(payload_export::PublishRank {
        body,
        payloads,
        resources,
    })
}

/// Select peer records the rank owns or reads.
fn selected_peers(peers: &[wire::PeerMemory], rank: u32) -> Vec<wire::PeerMemory> {
    peers
        .iter()
        .filter(|peer| peer.owner == rank || peer.readers.contains(&rank))
        .cloned()
        .collect()
}

fn materialize_payload_spans(
    payload: &[FilePart],
    spans: &[super::WeightPayloadSourceSpan],
    staging: &Path,
    name: &str,
) -> Result<Materialized> {
    let mut pieces = Vec::new();
    let mut total = 0u64;
    for span in spans {
        let span_value = wire::Span {
            offset: span.source_offset,
            nbytes: span.nbytes,
            filename: String::new(),
        };
        for piece in locate(payload, &span_value)? {
            total = total
                .checked_add(piece.nbytes)
                .ok_or_else(|| invalid("payload length overflow"))?;
            pieces.push(piece);
        }
    }
    materialize_pieces(&pieces, total, staging, name)
}

fn materialize_span(
    payload: &[FilePart],
    span: &wire::Span,
    staging: &Path,
    name: &str,
) -> Result<PathBuf> {
    use std::io::{Read, Seek};

    const DISPOSABLE_SPAN_BUFFER_BYTES: usize = 4 << 20;

    let pieces = locate(payload, span)?;
    let path = staging.join(name);
    let capacity = usize::try_from(span.nbytes)
        .unwrap_or(DISPOSABLE_SPAN_BUFFER_BYTES)
        .clamp(4096, DISPOSABLE_SPAN_BUFFER_BYTES);
    let writer = BufWriter::with_capacity(capacity, File::create(&path)?);
    let mut buffer = vec![0u8; capacity];
    let write_result = (|| -> Result<()> {
        let mut writer = writer;
        for piece in &pieces {
            let mut source = File::open(&piece.path)?;
            source.seek(std::io::SeekFrom::Start(piece.offset))?;
            let mut remaining = piece.nbytes;
            while remaining > 0 {
                let chunk = remaining.min(buffer.len() as u64) as usize;
                source.read_exact(&mut buffer[..chunk])?;
                writer.write_all(&buffer[..chunk])?;
                remaining -= chunk as u64;
            }
        }
        let _file = writer.into_inner().map_err(|error| error.into_error())?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = fs::remove_file(&path);
        return Err(error);
    }
    Ok(path)
}

pub(crate) fn convert_prepared(
    catalog: &wire::RebuildWeights,
    bundle: &wire::BundleIndex,
    groups: Option<&super::WeightPayloadSources>,
) -> Result<helios_core::core::schema::wire::PreparedWeightCatalog> {
    use helios_core::core::schema::wire as pwire;
    let index_of: std::collections::BTreeMap<&str, u64> = bundle
        .allocations
        .iter()
        .enumerate()
        .map(|(i, a)| (a.name.as_str(), i as u64))
        .collect();
    let views_by_name: std::collections::HashMap<&str, &super::WeightPayloadView> = groups
        .map(|groups| {
            let mut map = std::collections::HashMap::with_capacity(groups.views.len());
            for view in &groups.views {
                map.entry(view.name.as_str()).or_insert(view);
            }
            map
        })
        .unwrap_or_default();
    let mut views = Vec::with_capacity(catalog.tensors.len());
    for tensor in &catalog.tensors {
        let storage = tensor
            .storage
            .as_ref()
            .ok_or_else(|| invalid("prepared weight lacks storage"))?;
        let allocation = *index_of
            .get(storage.allocation.as_str())
            .ok_or_else(|| invalid("prepared weight names an absent allocation"))?;
        let extent = if tensor.shape.contains(&0) {
            0u64
        } else {
            tensor
                .shape
                .iter()
                .zip(&tensor.stride)
                .try_fold(1u64, |value, (&size, &stride)| {
                    (size - 1)
                        .checked_mul(stride)
                        .and_then(|span| value.checked_add(span))
                })
                .and_then(|value| value.checked_mul(u64::from(tensor.element_bytes)))
                .ok_or_else(|| invalid("prepared weight extent overflow"))?
        };
        let recorded = views_by_name.get(tensor.name.as_str()).copied();
        // Prefer the declared semantic group for this view; retained-coverage
        // inference exists only for older captures without declarations.
        let mut group = recorded
            .map(|view| view.group.clone())
            .unwrap_or_default();
        let declared_group = !group.is_empty();
        // Coverage remains the fallback that must not introduce equivalence:
        // it only applies when the declaration named no group for this view.
        let mut matched: Option<&str> = None;
        let mut ambiguous = false;
        if let (false, Some(groups)) = (declared_group, groups) {
            let end = storage
                .offset
                .checked_add(extent)
                .ok_or_else(|| invalid("prepared weight extent overflow"))?;
            for candidate in groups.groups.iter() {
                if group_covers(
                    &candidate.spans,
                    storage.allocation.as_str(),
                    storage.offset,
                    end,
                ) {
                    if matched.replace(candidate.name.as_str()).is_some() {
                        ambiguous = true;
                    }
                }
            }
        }
        if !declared_group {
            group = match (matched, ambiguous) {
                (Some(name), false) => name.to_string(),
                _ => String::new(),
            };
        }
        let (sources, packing, statistics_domain) =
            recorded.map(prepared_provenance).unwrap_or_default();
        views.push(pwire::PreparedWeightView {
            name: tensor.name.clone(),
            group,
            dtype: tensor.dtype.clone(),
            element_bytes: tensor.element_bytes,
            shape: tensor.shape.clone(),
            stride: tensor.stride.clone(),
            layout_type: tensor.layout_type.clone(),
            allocation,
            offset: storage.offset,
            nbytes: extent,
            packing,
            sources,
            padding: vec![],
            statistics_domain,
        });
    }
    Ok(pwire::PreparedWeightCatalog {
        version: catalog.version,
        views,
        unavailable: catalog.unavailable.clone(),
    })
}

pub(crate) fn read_index(path: &Path) -> Result<(wire::ModelIndex, u64)> {
    read_index_container(Container::open(path)?)
}
fn read_index_container(container: Container) -> Result<(wire::ModelIndex, u64)> {
    let index = if container.format == "flare-staging" {
        wire::ModelIndex::decode(container.envelope.as_slice())?
    } else {
        let envelope = wire::ProtectedIndex::decode(container.envelope.as_slice())?;
        if envelope.version != 6 || envelope.groups.len() != 3 || envelope.ranks.is_empty() {
            return Err(invalid("invalid protected core envelope"));
        }
        let metadata = wire::PublisherMetadata::decode(envelope.groups[0].body.as_slice())?;
        let mut index = metadata
            .index
            .ok_or_else(|| invalid("missing signed model index"))?;
        for group in envelope.ranks {
            let rank = wire::RankProtection::decode(group.body.as_slice())?;
            index
                .ranks
                .push(rank.bundle.ok_or_else(|| invalid("missing rank bundle"))?);
        }
        index
    };
    let length = if let Some(layout) = &container.layout {
        layout.files[""].iter().map(|(n, _)| n).sum()
    } else {
        container.payload_length
    };
    validate_index(&index, length)?;
    Ok((index, container.base))
}
#[pyfunction]
fn export_read_index<'py>(py: Python<'py>, path: String) -> PyResult<(Bound<'py, PyBytes>, u64)> {
    let (bytes, base) = py
        .detach(|| read_index(Path::new(&path)).map(|(index, base)| (index.encode_to_vec(), base)))
        .map_err(py_error)?;
    Ok((PyBytes::new(py, &bytes), base))
}
fn container_json(container: Container) -> Result<String> {
    Ok(serde_json::to_string(
        &serde_json::json!({"header":container.header_json,"base":container.base,"envelope":container.envelope,"layout":container.layout}),
    )?)
}
#[pyfunction]
fn export_read_container(py: Python<'_>, path: String) -> PyResult<String> {
    py.detach(|| container_json(Container::open(Path::new(&path))?))
        .map_err(py_error)
}
#[pyfunction]
fn export_read_container_fd(py: Python<'_>, descriptor: i64) -> PyResult<String> {
    py.detach(|| {
        container_json(Container::from_file(std::sync::Arc::new(duplicate_file(
            descriptor,
        )?))?)
    })
    .map_err(py_error)
}
fn duplicate_file(descriptor: i64) -> Result<File> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        let descriptor = i32::try_from(descriptor)?;
        let duplicate = unsafe { libc::fcntl(descriptor, libc::F_DUPFD_CLOEXEC, 0) };
        if duplicate < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(unsafe { File::from_raw_fd(duplicate) })
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::FromRawHandle;
        use windows_sys::Win32::{
            Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle},
            System::Threading::GetCurrentProcess,
        };
        unsafe extern "C" {
            fn _get_osfhandle(fd: i32) -> isize;
        }
        let handle = unsafe { _get_osfhandle(i32::try_from(descriptor)?) };
        if handle == -1 {
            return Err(invalid("invalid core file descriptor"));
        }
        let process = unsafe { GetCurrentProcess() };
        let mut duplicate = std::ptr::null_mut();
        if unsafe {
            DuplicateHandle(
                process,
                handle as *mut _,
                process,
                &mut duplicate,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(unsafe { File::from_raw_handle(duplicate) })
    }
}
#[pyfunction]
fn export_read_payload<'py>(
    py: Python<'py>,
    path: String,
    filename: String,
    offset: u64,
    nbytes: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py
        .detach(|| {
            let mut files = archive::CoreSources::open(Path::new(&path))?;
            let mut buffer = vec![0; nbytes];
            files.read_at(&filename, offset, &mut buffer)?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(buffer)
        })
        .map_err(py_error)?;
    Ok(PyBytes::new(py, &bytes))
}
#[pyfunction]
fn export_payload_length(py: Python<'_>, path: String, filename: String) -> PyResult<u64> {
    py.detach(|| archive::CoreSources::open(Path::new(&path))?.logical_length(&filename))
        .map_err(py_error)
}
#[pyfunction]
fn export_container_header<'py>(
    py: Python<'py>,
    length: u64,
    index_size: u64,
    format: String,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = archive::container_header(length, index_size, &format).map_err(py_error)?;
    Ok(PyBytes::new(py, &bytes))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCoreFiles>()?;
    module.add_function(wrap_pyfunction!(export_locate_sources, module)?)?;
    module.add_function(wrap_pyfunction!(export_roles, module)?)?;
    module.add_function(wrap_pyfunction!(export_validate_layout, module)?)?;
    module.add_function(wrap_pyfunction!(export_signature_message, module)?)?;
    module.add_function(wrap_pyfunction!(export_validate_publisher, module)?)?;
    module.add_function(wrap_pyfunction!(export_validate_license, module)?)?;
    super::protection::register(module)?;
    module.add_function(wrap_pyfunction!(export_payload, module)?)?;
    module.add_function(wrap_pyfunction!(export_combine, module)?)?;
    module.add_function(wrap_pyfunction!(export_write_sources, module)?)?;
    module.add_function(wrap_pyfunction!(export_read_sources, module)?)?;
    module.add_function(wrap_pyfunction!(export_read_index, module)?)?;
    module.add_function(wrap_pyfunction!(export_read_index_fd, module)?)?;
    module.add_function(wrap_pyfunction!(export_read_container, module)?)?;
    module.add_function(wrap_pyfunction!(export_read_container_fd, module)?)?;
    module.add_function(wrap_pyfunction!(export_read_payload, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_length, module)?)?;
    module.add_function(wrap_pyfunction!(export_container_header, module)?)?;
    Ok(())
}
#[pyfunction]
fn export_roles(py: Python<'_>, index: Vec<u8>) -> PyResult<String> {
    py.detach(||{let index=wire::ModelIndex::decode(index.as_slice())?;let roles=roles(&index)?;let values:Vec<_>=roles.into_iter().map(|r|serde_json::json!([r.kind,r.owner,{"offset":r.span.offset,"nbytes":r.span.nbytes,"filename":r.span.filename}])).collect();Ok::<_,Box<dyn std::error::Error+Send+Sync>>(serde_json::to_string(&values)?)}).map_err(py_error)
}
#[pyfunction]
fn export_validate_layout(layout: String) -> PyResult<()> {
    let layout: Layout = serde_json::from_str(&layout).map_err(py_error)?;
    layout.validate().map_err(py_error)
}
#[pyfunction]
fn export_signature_message<'py>(
    py: Python<'py>,
    core: Vec<u8>,
    signer: Vec<u8>,
    kind: u32,
    body: Vec<u8>,
) -> Bound<'py, PyBytes> {
    PyBytes::new(
        py,
        &protection::signature_message(&core, &signer, kind, &body),
    )
}
#[pyfunction]
fn export_validate_publisher(namespace: String, source: Option<String>) -> PyResult<()> {
    match source {
        Some(source) => protection::validate_source(&namespace, &source),
        None => protection::validate_namespace(&namespace),
    }
    .map_err(py_error)
}
#[pyfunction]
fn export_validate_license(name: String, link: String) -> PyResult<()> {
    protection::validate_license(&wire::License { name, link }).map_err(py_error)
}

#[pyclass]
struct NativeCoreFiles {
    files: std::sync::Mutex<Option<archive::CoreSources>>,
}
#[pymethods]
impl NativeCoreFiles {
    #[new]
    fn new(path: String) -> PyResult<Self> {
        Ok(Self {
            files: std::sync::Mutex::new(Some(
                archive::CoreSources::open(Path::new(&path)).map_err(py_error)?,
            )),
        })
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            self.files
                .lock()
                .map_err(|_| invalid("core reader lock poisoned"))?
                .take();
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        })
        .map_err(py_error)
    }
    fn length(&self, py: Python<'_>, filename: String) -> PyResult<u64> {
        py.detach(|| {
            self.files
                .lock()
                .map_err(|_| invalid("core reader lock poisoned"))?
                .as_mut()
                .ok_or_else(|| invalid("core reader is closed"))?
                .logical_length(&filename)
        })
        .map_err(py_error)
    }
    fn read_at<'py>(
        &self,
        py: Python<'py>,
        filename: String,
        offset: u64,
        nbytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let data = py
            .detach(|| {
                let mut files = self
                    .files
                    .lock()
                    .map_err(|_| invalid("core reader lock poisoned"))?;
                let files = files
                    .as_mut()
                    .ok_or_else(|| invalid("core reader is closed"))?;
                let length = files.logical_length(&filename)?;
                let count = (nbytes as u64).min(length.saturating_sub(offset)) as usize;
                let mut bytes = vec![0; count];
                if count > 0 {
                    files.read_at(&filename, offset, &mut bytes)?;
                }
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>(bytes)
            })
            .map_err(py_error)?;
        Ok(PyBytes::new(py, &data))
    }
}
#[pyfunction]
fn export_locate_sources(
    py: Python<'_>,
    path: String,
    offset: u64,
    nbytes: u64,
) -> PyResult<String> {
    py.detach(|| {
        let rank = read_sources(Path::new(&path))?;
        let sources = locate(
            &rank.payload,
            &wire::Span {
                offset,
                nbytes,
                filename: String::new(),
            },
        )?;
        let values: Vec<_> = sources
            .iter()
            .map(|s| (&s.path, s.offset, s.nbytes))
            .collect();
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(serde_json::to_string(&values)?)
    })
    .map_err(py_error)
}

#[pyfunction]
fn export_read_index_fd<'py>(
    py: Python<'py>,
    descriptor: i64,
) -> PyResult<(Bound<'py, PyBytes>, u64)> {
    let (bytes, base) = py
        .detach(|| {
            let (index, base) = read_index_container(Container::from_file(std::sync::Arc::new(
                duplicate_file(descriptor)?,
            ))?)?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((index.encode_to_vec(), base))
        })
        .map_err(py_error)?;
    Ok((PyBytes::new(py, &bytes), base))
}

#[cfg(test)]
mod payload_export_tests {
    use super::super::{
        WeightPayloadGroup, WeightPayloadSource, WeightPayloadSources, WeightPayloadView,
    };
    use super::*;
    use helios_core::core::reader::Metadata;

    fn staged_rank(root: &Path) -> RankOutput {
        staged_rank_seeded(root, 0x11)
    }

    fn staged_rank_seeded(root: &Path, fill: u8) -> RankOutput {
        let weight = vec![fill; 64];
        let cubin = b"cubin-bytes".to_vec();
        let graph = b"graph-bytes".to_vec();
        for (name, bytes) in [
            ("storage-0.bin", &weight),
            ("cubin.bin", &cubin),
            ("graph.bin", &graph),
        ] {
            std::fs::write(root.join(name), bytes).unwrap();
        }
        let mut bundle = wire::BundleIndex {
            architecture: vec![12, 0],
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: weight.len() as u64,
                alignment: 256,
                file: Some("storage-0.bin".into()),
                data_spans: vec![wire::Span {
                    offset: 0,
                    nbytes: weight.len() as u64,
                    filename: String::new(),
                }],
                address: Some(0x1000),
                ..Default::default()
            }],
            modules: vec![wire::Module {
                name: "kernel".into(),
                file: "cubin.bin".into(),
                globals: vec![],
            }],
            functions: vec![wire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                ..Default::default()
            }],
            graphs: vec![wire::GraphIndex {
                name: "decode".into(),
                resource: "graph.bin".into(),
                node_count: 1,
                functions: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        };
        bundle.resources.insert(
            "storage-0.bin".into(),
            wire::Span {
                offset: 0,
                nbytes: weight.len() as u64,
                filename: String::new(),
            },
        );
        bundle.resources.insert(
            "cubin.bin".into(),
            wire::Span {
                offset: 4096,
                nbytes: cubin.len() as u64,
                filename: String::new(),
            },
        );
        bundle.resources.insert(
            "graph.bin".into(),
            wire::Span {
                offset: 8192,
                nbytes: graph.len() as u64,
                filename: String::new(),
            },
        );
        let payload = vec![
            FilePart {
                offset: 0,
                source: FileSource {
                    path: root.join("storage-0.bin"),
                    offset: 0,
                    nbytes: weight.len() as u64,
                },
            },
            FilePart {
                offset: 4096,
                source: FileSource {
                    path: root.join("cubin.bin"),
                    offset: 0,
                    nbytes: cubin.len() as u64,
                },
            },
            FilePart {
                offset: 8192,
                source: FileSource {
                    path: root.join("graph.bin"),
                    offset: 0,
                    nbytes: graph.len() as u64,
                },
            },
        ];
        RankOutput {
            hardware: Some("gb202".to_string()),
            payload_leases: Default::default(),
            index: wire::ModelIndex {
                version: 4,
                ranks: vec![bundle],
                contract: Some(Default::default()),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                ..Default::default()
            },
            payload,
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: None,
            weight_payload: None,
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
        }
    }

    fn binding(owner: u32, readers: Vec<u32>) -> wire::PeerMemory {
        wire::PeerMemory {
            owner,
            address: 0x1000 + u64::from(owner) * 0x1000,
            nbytes: 4096,
            readers,
        }
    }

    #[test]
    fn peer_bindings_include_imports_consumed_by_the_selected_rank() {
        let peers = vec![
            binding(1, vec![0]),
            binding(2, vec![3]),
            binding(0, vec![1, 2]),
        ];
        let selected = selected_peers(&peers, 0);
        let owners: Vec<u32> = selected.iter().map(|peer| peer.owner).collect();
        assert_eq!(owners, vec![1, 0]);
        let selected = selected_peers(&peers, 3);
        assert_eq!(
            selected.iter().map(|peer| peer.owner).collect::<Vec<_>>(),
            vec![2]
        );
        assert!(selected_peers(&peers, 9).is_empty());
    }

    #[test]
    fn two_rank_peer_records_are_owner_inclusive_and_survive_publication() {
        let base = std::env::temp_dir().join(format!(
            "flare-peer-publication-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let mut first = staged_rank_seeded(&sources, 0x11);
        first.index.ranks[0].allocations[0].address = Some(0x1000);
        first.index.ranks[0].allocations.push(wire::Allocation {
            name: "peer-rank1".into(),
            nbytes: 64,
            alignment: 256,
            address: Some(0x2000),
            memory: wire::Memory::Peer as i32,
            ..Default::default()
        });
        let mut second = staged_rank_seeded(&sources, 0x22);
        second.index.ranks[0].allocations[0].address = Some(0x2000);
        second.index.ranks[0].allocations.push(wire::Allocation {
            name: "peer-rank0".into(),
            nbytes: 64,
            alignment: 256,
            address: Some(0x1000),
            memory: wire::Memory::Peer as i32,
            ..Default::default()
        });
        let peers = vec![
            wire::PeerMemory {
                owner: 0,
                address: 0x1000,
                nbytes: 64,
                readers: vec![0, 1],
            },
            wire::PeerMemory {
                owner: 1,
                address: 0x2000,
                nbytes: 64,
                readers: vec![0, 1],
            },
        ];
        let output = base.join("core");
        publish_payload(
            &output,
            &[first, second],
            peers,
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
        let mut rank_bodies = Vec::new();
        for signed in &envelope.ranks {
            rank_bodies.push(
                helios_core::core::schema::wire::RankBody::decode(signed.body.as_slice())
                    .unwrap(),
            );
        }
        rank_bodies.sort_by_key(|body| body.rank);
        assert_eq!(rank_bodies.len(), 2);
        for body in rank_bodies {
            let owners: Vec<u32> = body.peers.iter().map(|peer| peer.owner).collect();
            assert_eq!(owners, vec![0, 1]);
            for peer in &body.peers {
                assert!(peer.readers.contains(&peer.owner));
                assert_eq!(peer.readers, vec![0, 1]);
            }
            let peer_allocations: Vec<_> = body
                .allocations
                .iter()
                .filter(|allocation| allocation.memory == wire::Memory::Peer as i32)
                .map(|allocation| (allocation.address, allocation.nbytes))
                .collect();
            let expected_peer = if body.rank == 0 {
                (Some(0x2000), 64)
            } else {
                (Some(0x1000), 64)
            };
            assert_eq!(peer_allocations, vec![expected_peer]);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn invalid_payload_paths_are_rejected_before_any_output() {
        use helios_core::core::export as payload_export;
        use helios_core::core::schema::wire as pwire;
        use helios_core::core::PayloadId;

        let base = std::env::temp_dir().join(format!(
            "flare-invalid-payload-path-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let source = base.join("source.bin");
        std::fs::write(&source, b"test").unwrap();
        let invalid = "weights/weights.tree.model.language_model.layers[16].mlp_hyper_connection.hc_norm.weight.safetensors";
        let payload = || payload_export::PublishPayload {
            role: pwire::PayloadRole::Weights,
            relative: invalid.into(),
            source: payload_export::pin_file(&source, 4).unwrap().into(),
            id: PayloadId::of(b"test"),
            tensor: None,
        };
        let publisher = publisher();

        for (label, rank_payloads, deployment_payloads) in [
            ("rank", vec![payload()], Vec::new()),
            ("deployment", Vec::new(), vec![payload()]),
        ] {
            let output = base.join(label);
            let request = payload_export::PublishRequest {
                core: pwire::CoreBody::default(),
                payloads: Vec::new(),
                deployments: vec![payload_export::PublishDeployment {
                    body: pwire::DeploymentBody {
                        deployment_id: "gb202-tp1".into(),
                        ..Default::default()
                    },
                    ranks: vec![payload_export::PublishRank {
                        body: pwire::RankBody::default(),
                        payloads: rank_payloads,
                        resources: Vec::new(),
                    }],
                    payloads: deployment_payloads,
                }],
                core_id: [1; 32],
                public_key: publisher.public_key().try_into().unwrap(),
                accepted: "example".into(),
                no_weights: false,
            };
            let error = payload_export::publish(
                &request,
                publisher.signing_key(),
                payload_export::Destination::Directory(&output),
            )
            .unwrap_err();
            assert!(error.to_string().contains(invalid), "{label}: {error}");
            assert!(
                error.to_string().contains("payload destination"),
                "{label}: {error}"
            );
            assert!(!output.exists(), "{label} created output");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn group_coverage_accepts_multiple_pieces_and_rejects_partial_cover() {
        let span = |offset: u64, nbytes: u64| crate::export::WeightPayloadSourceSpan {
            allocation: "device-0".into(),
            destination_offset: offset,
            source_offset: offset,
            nbytes,
        };
        let pieces = vec![span(0, 8), span(8, 8), span(0x100, 8)];
        assert!(group_covers(&pieces, "device-0", 0, 16));
        assert!(group_covers(&pieces, "device-0", 4, 16));
        assert!(!group_covers(&pieces, "device-0", 0, 24));
        assert!(!group_covers(&pieces, "device-0", 0x100, 0x110));
        assert!(!group_covers(&pieces, "device-1", 0, 8));
    }

    fn publisher() -> protection::Publisher {
        protection::Publisher::from_seed(
            &[7u8; 32],
            "example".into(),
            "https://huggingface.co/example/model".into(),
            false,
            None,
        )
        .unwrap()
    }

    fn verify_published(metadata: &Metadata, signer: &protection::Publisher) -> Result<()> {
        let key = helios_core::runtime_core::Publisher {
            name: signer.namespace.clone(),
            namespace: signer.namespace.clone(),
            public_key: signer.public_key().try_into().unwrap(),
            development: false,
        };
        let verified = helios_core::core::protection::verify_with_bodies(
            &metadata.envelope,
            Some(metadata.body_store()),
            std::slice::from_ref(&key),
            helios_core::core::protection::Selection::Deployment { deployment: 0, rank: None },
        )?;
        let ids = helios_core::core::reader::required_payloads(&verified)?;
        metadata.payloads(verified.catalog(), ids.iter().map(Vec::as_slice))?.verify()?;
        Ok(())
    }

    fn manifest_ids(root: &Path) -> (Vec<u8>, Vec<String>) {
        let metadata = Metadata::open(root).unwrap();
        let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
        let ids = metadata
            .locations
            .locations
            .iter()
            .filter(|location| !location.file.is_empty())
            .map(|location| {
                location
                    .payload_id
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect()
            })
            .collect();
        (envelope.core_id, ids)
    }

    #[test]
    #[allow(deprecated)]
    fn reuse_weights_publishes_cached_payloads_without_live_weight_sources() -> Result<()> {
        use crate::export::{
            CaptureRequest, WeightPayloadGroup, WeightPayloadSourceSpan, WeightPayloadSources,
        };
        use helios_core::core::{PayloadId, cache::Root};
        let directory = tempfile::tempdir()?;
        let root = Root::open(directory.path().join("cache"))?;
        assert!(super::super::weight_reuse::open_source(root.path(), "model", "[]").is_err());
        let stages = directory.path().join("stages");
        fs::create_dir_all(&stages)?;
        let mut rank = staged_rank(&stages);
        let rebuild = wire::RebuildManifest {
            version: 1,
            recipe: "fixture".into(),
            checkpoint_repository: "fixture/model".into(),
            checkpoint_revision: "revision-a".into(),
            tensor_parallel: 1,
            ..Default::default()
        };
        rank.index.rebuild = Some(rebuild.clone());
        rank.index.ranks[0].rebuild_weights = Some(wire::RebuildWeights {
            version: 1,
            tensors: (0..4)
                .map(|index| wire::RebuildTensor {
                    name: format!("weight-{index}"),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "device-0".into(),
                        offset: index * 16,
                    }),
                    ..Default::default()
                })
                .collect(),
            unavailable: vec![],
        });
        let mut groups = Vec::new();
        let mut views = Vec::new();
        for index in 0..2u64 {
            let group_name = ["embedding", "layer-000"][index as usize];
            let bytes = vec![index as u8 + 1; 32];
            let id = PayloadId::of(&bytes);
            root.insert_payload(id, 32, std::io::Cursor::new(bytes))?;
            groups.push(WeightPayloadGroup {
                name: group_name.into(),
                storage: if index == 0 { "stable" } else { "tuned" }.into(),
                nbytes: 32,
                payload_id: id.as_bytes().to_vec(),
                spans: (0..2)
                    .map(|part| WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: index * 32 + part * 16,
                        source_offset: part * 16,
                        nbytes: 16,
                    })
                    .collect(),
            });
            for part in 0..2 {
                views.push(serde_json::json!({
                    "name":format!("weight-{}",index * 2 + part),"group":group_name,
                    "storage":if index == 0 {"stable"} else {"tuned"},
                    "element_bytes":1,"shape":[16],"stride":[1],"address":0x1000 + index * 32 + part * 16,
                }));
            }
        }
        rank.weight_payload = Some(WeightPayloadSources {
            cached: Vec::new(),
            engram: None,
            groups: groups.clone(),
            views: views
                .iter()
                .cloned()
                .map(serde_json::from_value)
                .collect::<std::result::Result<_, _>>()?,
            initial_state: WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "state".into(),
                ..Default::default()
            },
            ..Default::default()
        });
        let first = publish_payload(
            Path::new(""),
            &[rank.clone()],
            vec![],
            None,
            &publisher(),
            Some(root.path().to_path_buf()),
            false,
            "directory",
        )?;
        let signer = publisher();
        let profiles = serde_json::json!([{"namespace":signer.namespace,"name":"fixture",
            "public_key":signer.public_key(),"development":false}])
        .to_string();
        let source = super::super::weight_reuse::open_source(root.path(), "model", &profiles)?;
        let mut metadata = serde_json::to_value(&source.source)?;
        let signed_bytes = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            metadata["envelope"].as_str().unwrap(),
        )?;
        let envelope = helios_core::core::protection::envelope(&signed_bytes)?;
        let stored_rank = helios_core::core::schema::wire::RankBody::decode(
            envelope.ranks[0].body.as_slice(),
        )?;
        assert!(stored_rank.prepared_weights.is_none());
        assert!(stored_rank.compressed_prepared_weights.is_some());
        // A new export carrying `PreparationManifest` can reuse weights from a cached
        // legacy `RebuildManifest` deployment when target-weight semantics agree.
        metadata["preparation_manifest"] = serde_json::json!({
            "version": 1,
            "recipe": "fixture",
            "checkpoint_repository": "fixture/model",
            "checkpoint_revision": "revision-a",
            "parameters": [
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": false}},
                {"key": "online_mxfp8_scope", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"string_value": "all"}}
            ]
        });
        // Live sources contain only fresh state; the weight bytes cannot be read here.
        fs::write(stages.join("storage-0.bin"), vec![0x77u8; 32])?;
        let bundle = &mut rank.index.ranks[0];
        bundle.allocations[0].name = "moved".into();
        bundle.allocations[0].nbytes = 512;
        bundle.allocations[0].address = Some(0x2000);
        bundle.allocations[0].data_spans = vec![wire::Span {
            offset: 320,
            nbytes: 32,
            ..Default::default()
        }];
        bundle.resources.get_mut("storage-0.bin").unwrap().nbytes = 32;
        for tensor in &mut bundle.rebuild_weights.as_mut().unwrap().tensors {
            let storage = tensor.storage.as_mut().unwrap();
            storage.allocation = "moved".into();
            storage.offset += 256;
        }
        rank.payload[0].source.nbytes = 32;
        rank.allocations = vec![super::super::Allocation {
            name: "moved".into(),
            address: 0x2000,
            nbytes: 512,
            alignment: 256,
            initialize: "snapshot".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "device".into(),
            snapshot_spans: Some(vec![(256, 96)]),
            sizing: None,
        }];
        rank.staging = Some(stages.clone());
        for (index, view) in views.iter_mut().enumerate() {
            view["address"] = (0x2100 + index * 16).into();
        }
        let mut request: CaptureRequest = serde_json::from_value(serde_json::json!({
            "path":stages.join("rank.json"),"context":0,"graphs":[],"allocations":[],
            "numeric":[[0x2100,0x2140]],
            "weight_payload":{"version":1,"views":views},
            "options":{"cache":root.path(),"no_weights":true,"reuse_weights":metadata},
        }))?;
        let reused =
            super::super::capture::resolve_staged_weight_payload(&request, &mut rank)?.unwrap();
        assert_eq!(reused.groups.len(), 2);
        for (group, previous) in reused.groups.iter().zip(&groups) {
            assert_eq!(group.payload_id, previous.payload_id);
            assert_eq!(
                group.spans[0].destination_offset,
                previous.spans[0].destination_offset + 256
            );
            assert_eq!(group.spans[0].allocation, "moved");
            assert_eq!(group.spans[0].nbytes, 32);
        }
        let declaration: super::super::weight_payload::WeightPayloadDeclaration =
            serde_json::from_value(request.weight_payload.clone().unwrap())?;
        let catalog = super::super::weight_payload::extract(&declaration.into_request(
            super::super::capture::weight_allocations(&rank.allocations),
            Vec::new(),
        ))?;
        for fault in ["gap", "group", "allocation", "storage"] {
            let mut invalid_catalog = catalog.clone();
            match fault {
                "gap" => invalid_catalog.groups[0].spans[0].nbytes -= 1,
                "group" => {
                    let span = invalid_catalog.groups[0].spans.pop().unwrap();
                    invalid_catalog
                        .groups
                        .push(super::super::weight_payload::WeightGroupPayload {
                            name: "other".into(),
                            storage: super::super::weight_payload::StorageClass::Stable,
                            nbytes: span.nbytes,
                            spans: vec![span],
                        });
                }
                "allocation" => invalid_catalog.groups[0].spans[0].allocation = "other".into(),
                "storage" => {
                    invalid_catalog.groups[0].storage =
                        super::super::weight_payload::StorageClass::Tuned
                }
                _ => unreachable!(),
            }
            let error = request
                .options
                .reuse_weights
                .as_ref()
                .unwrap()
                .groups(&request, &rank, &invalid_catalog, &reused)
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("not covered by one declared weight group"),
                "{fault}: {error}"
            );
        }
        assert!(!reused.initial_state.payload_id.is_empty());
        assert_eq!(
            super::super::weight_reuse::numeric_ranges(&request, &rank.allocations)?,
            vec![(0x2100, 0x2140)]
        );
        rank.weight_payload = Some(reused);
        let watched: Vec<_> = groups.iter().map(|group| {
            root.payload(PayloadId::from_bytes(group.payload_id.as_slice().try_into().unwrap()))
                .unwrap().unwrap().path().to_path_buf()
        }).collect();
        let publish = || publish_payload(
            Path::new(""),
            &[rank.clone()],
            vec![],
            None,
            &signer,
            Some(root.path().to_path_buf()),
            true,
            "directory",
        );
        #[cfg(unix)]
        let (second, bytes_read) = helios_core::core::container::count_payload_reads(&watched, publish);
        #[cfg(not(unix))]
        let second = publish();
        let second = second?;
        #[cfg(unix)]
        assert_eq!(bytes_read, 0, "cached weights must not be read during publication");
        let first_entry = root.entry(
            first["model"].as_str().unwrap(),
            first["entry"].as_str().unwrap(),
        )?;
        let second_entry = root.entry(
            second["model"].as_str().unwrap(),
            second["entry"].as_str().unwrap(),
        )?;
        let first_meta = Metadata::open(first_entry.directory())?;
        let second_meta = Metadata::open(second_entry.directory())?;
        for group in &groups {
            let locate = |metadata: &Metadata| {
                metadata
                    .locations
                    .locations
                    .iter()
                    .find(|location| location.payload_id == group.payload_id)
                    .unwrap()
                    .file
                    .clone()
            };
            let left = first_entry.directory().join(locate(&first_meta));
            let right = second_entry.directory().join(locate(&second_meta));
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(fs::metadata(left)?.ino(), fs::metadata(right)?.ino());
            }
            #[cfg(not(unix))]
            {
                assert_eq!(fs::read(left)?, fs::read(right)?);
            }
        }
        // Reuse rejects a changed checkpoint or a changed tuned layout.
        let original = request.options.reuse_weights.clone();
        let mut changed = metadata.clone();
        changed["preparation_manifest"]["checkpoint_revision"] = "revision-b".into();
        request.options.reuse_weights = Some(serde_json::from_value(changed)?);
        assert!(super::super::capture::resolve_staged_weight_payload(&request, &mut rank).is_err());
        request.options.reuse_weights = original;
        rank.index.ranks[0]
            .rebuild_weights
            .as_mut()
            .unwrap()
            .tensors[3]
            .stride[0] = 2;
        assert!(super::super::capture::resolve_staged_weight_payload(&request, &mut rank).is_err());
        Ok(())
    }
    #[test]
    fn cache_only_export_commits_an_entry_and_no_weights_reuses_payloads() {
        use helios_core::core::cache::Root;
        let base = std::env::temp_dir().join(format!("flare-adapter-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let cache = base.join("cache");
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let first = publish_payload(
            Path::new(""),
            &[staged_rank(&sources)],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();
        let model = first["model"].as_str().unwrap().to_string();
        let entry = first["entry"].as_str().unwrap().to_string();
        let root = Root::open(&cache).unwrap();
        let committed = root.entry(&model, &entry).unwrap();
        assert!(committed.directory().join("model.safetensors").exists());
        assert!(entry.starts_with("gb202-tp1-"), "{entry}");
        assert_eq!(entry.len(), "gb202-tp1-".len() + 12, "{entry}");
        assert_eq!(root.resolve(&model).unwrap().unwrap().id(), entry.as_str());

        // Identical weight bytes hit the cache; executables are re-sealed under
        // the fresh core identity.
        let second = publish_payload(
            Path::new(""),
            &[staged_rank(&sources)],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            true,
            "directory",
        )
        .unwrap();
        let second_entry = second["entry"].as_str().unwrap().to_string();
        assert!(
            second_entry.starts_with(&format!("{entry}-2")),
            "{second_entry}"
        );
        assert_eq!(
            root.resolve(&model).unwrap().unwrap().id(),
            second_entry.as_str()
        );

        // Same bytes, same content ID: even an initial-state object must reject
        // a corrupted cached copy rather than silently replacing it.
        for blob in std::fs::read_dir(cache.join("blobs")).unwrap().flatten() {
            let path = blob.path();
            let metadata = std::fs::metadata(&path).unwrap();
            if !metadata.is_file() {
                continue;
            }
            let length = metadata.len();
            std::fs::remove_file(&path).unwrap();
            std::fs::write(&path, vec![0x5au8; length as usize]).unwrap();
        }
        assert!(
            publish_payload(
                Path::new(""),
                &[staged_rank(&sources)],
                vec![],
                None,
                &publisher(),
                Some(cache.clone()),
                true,
                "directory"
            )
            .is_err()
        );
        // A failed export leaves the previously selected default untouched.
        assert_eq!(
            root.resolve(&model).unwrap().unwrap().id(),
            second_entry.as_str()
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cached_declared_groups_use_object_offsets_and_span_initializers() {
        use crate::export::{WeightPayloadGroup, WeightPayloadSourceSpan, WeightPayloadSources};
        use helios_core::core::PayloadId;
        use helios_core::core::cache::Root;
        let base =
            std::env::temp_dir().join(format!("flare-declared-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let cache = base.join("cache");
        std::fs::create_dir_all(&base).unwrap();
        let root = Root::open(&cache).unwrap();
        // Two nonzero owner blocks with an elided zero block between their destinations.
        let stored = b"firstblksecondblk".to_vec();
        let id = PayloadId::of(&stored);
        root.insert_payload(
            id,
            stored.len() as u64,
            std::io::Cursor::new(stored.clone()),
        )
        .unwrap();
        let group = WeightPayloadGroup {
            name: "layer-0".into(),
            storage: "stable".into(),
            nbytes: stored.len() as u64,
            spans: vec![
                WeightPayloadSourceSpan {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source_offset: 0,
                    nbytes: 8,
                },
                WeightPayloadSourceSpan {
                    allocation: "device-0".into(),
                    destination_offset: 16,
                    source_offset: 8,
                    nbytes: 9,
                },
            ],
            payload_id: id.as_bytes().to_vec(),
        };
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let mut rank = staged_rank(&sources);
        rank.index.ranks[0].allocations[0].nbytes = 4096;
        rank.weight_payload = Some(WeightPayloadSources {
            cached: Vec::new(),
            engram: None,
            groups: vec![group],
            initial_state: WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "stable".into(),
                nbytes: 0,
                spans: vec![],
                payload_id: vec![],
            },
            views: vec![],
            ..Default::default()
        });
        let published = publish_payload(
            Path::new(""),
            &[rank.clone()],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();
        let entry = published["entry"].as_str().unwrap().to_string();
        let model = published["model"].as_str().unwrap().to_string();
        let committed = root.entry(&model, &entry).unwrap();
        let metadata = Metadata::open(committed.directory()).unwrap();
        assert!(
            metadata
                .locations
                .locations
                .iter()
                .any(|location| location.payload_id == id.as_bytes())
        );
        let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
        let deployment = helios_core::core::schema::wire::DeploymentBody::decode(
            envelope.deployments[0].body.as_slice(),
        )
        .unwrap();
        let rank_body = envelope
            .ranks
            .iter()
            .find(|rank| rank.deployment == 0)
            .unwrap();
        let body = helios_core::core::schema::wire::RankBody::decode(rank_body.body.as_slice())
            .unwrap();
        assert!(
            deployment
                .payloads
                .iter()
                .any(|payload| payload.id == id.as_bytes())
        );
        // Exact initializers: destination offsets keep the gapped layout, and slice offsets are
        // object-relative stored offsets rather than accumulated.
        assert_eq!(body.initializers.len(), 2);
        let slices: Vec<(u64, u64, u64)> = body
            .initializers
            .iter()
            .map(|initializer| {
                let slice = initializer.source.as_ref().unwrap().slice.as_ref().unwrap();
                (initializer.destination_offset, slice.offset, slice.nbytes)
            })
            .collect();
        assert_eq!(slices, vec![(0, 0, 8), (16, 8, 9)]);
        // no_weights reuses the same cached object without any staged weight file.
        let reused = publish_payload(
            Path::new(""),
            &[rank],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            true,
            "directory",
        )
        .unwrap();
        assert!(
            reused["entry"]
                .as_str()
                .unwrap()
                .starts_with(&format!("{entry}-2"))
        );
        // A declared payload absent from the cache is a hard error, never a re-materialization.
        let empty = Root::open(base.join("empty-cache")).unwrap();
        let _ = empty;
        let mut missing = staged_rank(&sources);
        missing.weight_payload = Some(WeightPayloadSources {
            cached: Vec::new(),
            engram: None,
            groups: vec![WeightPayloadGroup {
                name: "layer-0".into(),
                storage: "stable".into(),
                nbytes: stored.len() as u64,
                spans: vec![WeightPayloadSourceSpan {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source_offset: 0,
                    nbytes: stored.len() as u64,
                }],
                payload_id: PayloadId::of(b"absent payload").as_bytes().to_vec(),
            }],
            initial_state: WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "stable".into(),
                nbytes: 0,
                spans: vec![],
                payload_id: vec![],
            },
            views: vec![],
            ..Default::default()
        });
        assert!(
            publish_payload(
                Path::new(""),
                &[missing],
                vec![],
                None,
                &publisher(),
                Some(cache),
                false,
                "directory"
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn failed_standalone_export_preserves_the_default_and_removes_the_new_entry() {
        use helios_core::core::cache::Root;
        let base = std::env::temp_dir().join(format!("flare-default-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let cache = base.join("cache");
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let first = publish_payload(
            Path::new(""),
            &[staged_rank(&sources)],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();
        let model = first["model"].as_str().unwrap().to_string();
        let first_entry = first["entry"].as_str().unwrap().to_string();
        let root = Root::open(&cache).unwrap();
        assert_eq!(root.resolve(&model).unwrap().unwrap().id(), first_entry);
        // A conflicting standalone destination fails before the default is written.
        let conflict = base.join("occupied");
        std::fs::create_dir_all(&conflict).unwrap();
        let error = publish_payload(
            &conflict,
            &[staged_rank(&sources)],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap_err();
        assert!(error.to_string().contains("exists"), "{error}");
        // Previous default is unchanged and the just-created cache entry was removed.
        assert_eq!(root.resolve(&model).unwrap().unwrap().id(), first_entry);
        assert_eq!(root.versions(&model).unwrap(), vec![first_entry]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn combined_frontend_asset_uses_combined_payload_coordinates() {

        let base = std::env::temp_dir().join(format!("flare-asset-shift-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("sources")).unwrap();
        let sources = base.join("sources");
        let mut first = staged_rank_seeded(&sources, 0x11);
        let second = staged_rank_seeded(&sources, 0x22);
        let frontend = b"shifted-frontend-asset".to_vec();
        std::fs::write(sources.join("frontend.bin"), &frontend).unwrap();
        let frontend_sha_digest = ring::digest::digest(&ring::digest::SHA256, &frontend);
        let frontend_sha = frontend_sha_digest
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        first.index.assets.push(wire::Asset {
            name: "tokenizer".into(),
            payload: Some(wire::Span {
                offset: 12288,
                nbytes: frontend.len() as u64,
                filename: String::new(),
            }),
            sha256: frontend_sha.clone(),
        });
        first.payload.push(FilePart {
            offset: 12288,
            source: FileSource {
                path: sources.join("frontend.bin"),
                offset: 0,
                nbytes: frontend.len() as u64,
            },
        });
        let output = base.join("core");
        publish_payload(
            &output,
            &[first, second],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let source_publisher = publisher();
        let signer = helios_core::runtime_core::Publisher {
            name: "test".into(),
            namespace: source_publisher.namespace.clone(),
            public_key: source_publisher.public_key().try_into().unwrap(),
            development: false,
        };
        let verified = helios_core::core::protection::verify(
            &metadata.envelope,
            std::slice::from_ref(&signer),
            helios_core::core::protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let asset = verified
            .core()
            .assets
            .iter()
            .find(|asset| asset.name == "tokenizer")
            .unwrap();
        let slice = asset.payload.as_ref().unwrap().slice.as_ref().unwrap();
        let location = metadata
            .locations
            .locations
            .iter()
            .find(|location| location.payload_id == slice.payload_id)
            .unwrap();
        let stored = if location.file.is_empty() {
            metadata.primary().tensor(&location.tensor).unwrap()
        } else {
            let container =
                helios_core::core::container::Container::open(&output.join(&location.file))
                    .unwrap();
            container.tensor(&location.tensor).unwrap()
        };
        let mut bytes = vec![0; stored.len() as usize];
        stored.read_at(0, &mut bytes).unwrap();
        assert_eq!(bytes, frontend);
        assert_eq!(
            slice.payload_id,
            helios_core::core::PayloadId::of(&bytes).as_bytes()
        );
        assert_eq!(asset.sha256, frontend_sha_digest.as_ref());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn published_catalog_accepts_rank3_source_for_flat_owner() {
        let base = std::env::temp_dir().join(format!("flare-rank3-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("sources")).unwrap();
        let sources = base.join("sources");
        let mut rank = staged_rank_seeded(&sources, 0x33);
        rank.index.ranks[0].rebuild_weights = Some(wire::RebuildWeights {
            version: 1,
            tensors: vec![wire::RebuildTensor {
                name: "experts.w13".into(),
                dtype: "uint8".into(),
                element_bytes: 1,
                shape: vec![64],
                stride: vec![1],
                storage: Some(wire::Reference {
                    allocation: "device-0".into(),
                    offset: 0,
                }),
                ..Default::default()
            }],
            unavailable: vec![],
        });
        rank.weight_payload = Some(WeightPayloadSources {
            cached: Vec::new(),
            engram: None,
            groups: vec![],
            initial_state: WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "stable".into(),
                nbytes: 0,
                spans: vec![],
                payload_id: vec![],
            },
            views: vec![WeightPayloadView {
                name: "experts.w13".into(),
                group: "experts".into(),
                storage: "stable".into(),
                sources: vec![WeightPayloadSource {
                    tensor: "experts.0.up_proj.weight".into(),
                    ranges: vec![(0, 8), (0, 4), (0, 2)],
                    concatenation_axis: Some(0),
                    pieces: vec![],
                    piece_encoding: String::new(),
                }],
                packing: "iq2_xxs".into(),
                packing_parameters: None,
                statistics_domain: "tensor".into(),
            }],
            ..Default::default()
        });
        let output = base.join("core");
        let published = publish_payload(
            &output,
            &[rank],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        assert!(published.is_object());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn reuse_engram_hardlinks_shared_and_partitioned_embedding_planes() -> Result<()> {
        use crate::export::{CaptureRequest, WeightPayloadGroup, WeightPayloadSources};
        use helios_core::core::cache::Root;
        let cases = [
            (false, wire::engram_table::Encoding::Nvfp4E4m3Global),
            (true, wire::engram_table::Encoding::Nvfp4E4m3Global),
            (false, wire::engram_table::Encoding::Bf16),
            (true, wire::engram_table::Encoding::Bf16),
            (false, wire::engram_table::Encoding::Fp8E4m3Global),
            (true, wire::engram_table::Encoding::Fp8E4m3Global),
        ];
        for (partitioned, encoding) in cases {
            let single_plane = matches!(
                encoding,
                wire::engram_table::Encoding::Bf16 | wire::engram_table::Encoding::Fp8E4m3Global
            );
            let directory = tempfile::tempdir()?;
            let stages = directory.path().join("stages");
            fs::create_dir_all(&stages)?;
            let root = Root::open(directory.path().join("cache"))?;
            let mut rank = staged_rank(&stages);
            let world = if partitioned { 2 } else { 1 };
            #[allow(deprecated)]
            {
                rank.index.rebuild = Some(wire::RebuildManifest {
                    version: 1,
                    recipe: "fixture".into(),
                    checkpoint_repository: "fixture/model".into(),
                    checkpoint_revision: "revision-a".into(),
                    tensor_parallel: world,
                    ..Default::default()
                });
            }
            let (mut table, plane_specs): (wire::EngramTable, &[(&str, usize)]) = match encoding {
                wire::engram_table::Encoding::Bf16 => (
                    wire::EngramTable {
                        layer: 0,
                        rows: world as u64,
                        embedding_width: 8,
                        scale_block: 0,
                        hash: Some(wire::EngramHash {
                            method: wire::engram_hash::Method::Identity as i32,
                            ..Default::default()
                        }),
                        weight_buffer: "weights".into(),
                        scale_buffer: String::new(),
                        hash_buffer: "hashes".into(),
                        request_buffer: "requests".into(),
                        ready_event: "ready".into(),
                        encoding: encoding as i32,
                        global_scale: 0.0,
                        ..Default::default()
                    },
                    &[("weights", 16)],
                ),
                wire::engram_table::Encoding::Fp8E4m3Global => (
                    wire::EngramTable {
                        layer: 0,
                        rows: world as u64,
                        embedding_width: 16,
                        scale_block: 0,
                        hash: Some(wire::EngramHash {
                            method: wire::engram_hash::Method::Identity as i32,
                            ..Default::default()
                        }),
                        weight_buffer: "weights".into(),
                        scale_buffer: String::new(),
                        hash_buffer: "hashes".into(),
                        request_buffer: "requests".into(),
                        ready_event: "ready".into(),
                        encoding: encoding as i32,
                        global_scale: 0.25,
                        ..Default::default()
                    },
                    &[("weights", 16)],
                ),
                _ => (
                    wire::EngramTable {
                        layer: 1,
                        rows: world as u64,
                        embedding_width: 160,
                        scale_block: 16,
                        hash: Some(wire::EngramHash {
                            method: wire::engram_hash::Method::EosXorModulo as i32,
                            ..Default::default()
                        }),
                        weight_buffer: "weights".into(),
                        scale_buffer: "scales".into(),
                        hash_buffer: "hashes".into(),
                        request_buffer: "requests".into(),
                        ready_event: "ready".into(),
                        encoding: encoding as i32,
                        global_scale: 1.0,
                        ..Default::default()
                    },
                    &[("weights", 80), ("scales", 10)],
                ),
            };
            let mut cursor = 12288;
            for shard in 0..world {
                let mut planes = Vec::new();
                for &(plane, length) in plane_specs {
                    let path = stages.join(format!("engram-{shard}-{plane}.bin"));
                    fs::write(&path, vec![shard as u8 + 1; length])?;
                    rank.payload.push(FilePart {
                        offset: cursor,
                        source: FileSource {
                            path,
                            offset: 0,
                            nbytes: length as u64,
                        },
                    });
                    planes.push(wire::Span {
                        offset: cursor,
                        nbytes: length as u64,
                        ..Default::default()
                    });
                    cursor += length as u64;
                }
                if partitioned {
                    table.shards.push(wire::EngramTableShard {
                        rank: shard,
                        first_row: u64::from(shard),
                        rows: 1,
                        weights: Some(planes[0].clone()),
                        scales: planes.get(1).cloned(),
                    });
                } else {
                    table.weights = Some(planes[0].clone());
                    table.scales = planes.get(1).cloned();
                }
            }
            rank.index.engram = Some(wire::Engram {
                token_map: vec![],
                pad_token_id: if single_plane { 0 } else { 1 },
                compressed_vocabulary: if single_plane { world } else { 100 },
                tables: vec![table],
            });
            let mut ranks = vec![rank.clone()];
            if partitioned {
                let peer = stages.join("peer");
                fs::create_dir(&peer)?;
                ranks.push(staged_rank(&peer));
            }
            let signer = publisher();
            let first = publish_payload(
                Path::new(""),
                &ranks,
                vec![],
                None,
                &signer,
                Some(root.path().to_path_buf()),
                false,
                "directory",
            )?;
            let profiles = serde_json::json!([{"namespace":signer.namespace,"name":"fixture",
                "public_key":signer.public_key(),"development":false}])
            .to_string();
            let source = super::super::weight_reuse::open_source(root.path(), "model", &profiles)?;
            let mut source_metadata = serde_json::to_value(&source.source)?;
            source_metadata["rebuild_manifest"] = serde_json::json!({"version":1,"recipe":"fixture",
                "checkpoint_repository":"fixture/model","checkpoint_revision":"revision-a","tensor_parallel":world});
            let request: CaptureRequest = serde_json::from_value(serde_json::json!({
                "path":stages.join("rank.json"),"context":0,"world_size":world,"graphs":[],"allocations":[],
                "options":{"cache":root.path(),"reuse_weights":source_metadata},
            }))?;
            let mut data = serde_json::to_value(rank.index.engram.as_ref().unwrap())?;
            data["tables"][0]["weight_buffer"] = "rebound_weights".into();
            let set_planes = |value: &mut serde_json::Value| {
                for &(plane, nbytes) in plane_specs {
                    value[plane] = serde_json::json!([{"path":stages.join("absent-checkpoint"),"offset":0,"nbytes":nbytes}]);
                }
            };
            if partitioned {
                for shard in data["tables"][0]["shards"].as_array_mut().unwrap() {
                    set_planes(shard);
                }
            } else {
                set_planes(&mut data["tables"][0]);
            }
            let reused = request
                .options
                .reuse_weights
                .as_ref()
                .unwrap()
                .engram(&request, &rank, &data)?;
            assert_eq!(reused.tables[0].weight_buffer, "rebound_weights");
            if single_plane {
                assert!(reused.tables[0].scales.is_none());
                assert!(reused.tables[0].shards.iter().all(|s| s.scales.is_none()));
            }
            rank.index.engram = None;
            for part in rank.payload.drain(3..) {
                fs::remove_file(part.source.path)?;
            }
            rank.weight_payload = Some(WeightPayloadSources {
                engram: Some(reused.clone()),
                initial_state: WeightPayloadGroup {
                    name: "initial-state".into(),
                    ..Default::default()
                },
                ..Default::default()
            });
            ranks[0] = rank.clone();
            let watched: Vec<_> = super::super::weight_reuse::engram_uses(&reused).iter().map(|source| {
                let id = helios_core::core::PayloadId::from_bytes(source.slice.as_ref().unwrap().payload_id.as_slice().try_into().unwrap());
                root.payload(id).unwrap().unwrap().path().to_path_buf()
            }).collect();
            let publish = || publish_payload(
                Path::new(""),
                &ranks,
                vec![],
                None,
                &signer,
                Some(root.path().to_path_buf()),
                true,
                "directory",
            );
            #[cfg(unix)]
            let (second, bytes_read) = helios_core::core::container::count_payload_reads(&watched, publish);
            #[cfg(not(unix))]
            let second = publish();
            let second = second?;
            #[cfg(unix)]
            assert_eq!(bytes_read, 0, "cached Engram planes must not be read during publication");
            let first_entry = root.entry(
                first["model"].as_str().unwrap(),
                first["entry"].as_str().unwrap(),
            )?;
            let second_entry = root.entry(
                second["model"].as_str().unwrap(),
                second["entry"].as_str().unwrap(),
            )?;
            let first_meta = Metadata::open(first_entry.directory())?;
            let second_meta = Metadata::open(second_entry.directory())?;
            verify_published(&second_meta, &signer)?;
            for source in super::super::weight_reuse::engram_uses(&reused) {
                let id = &source.slice.as_ref().unwrap().payload_id;
                let locate = |metadata: &Metadata| {
                    metadata
                        .locations
                        .locations
                        .iter()
                        .find(|location| &location.payload_id == id)
                        .unwrap()
                        .file
                        .clone()
                };
                let left = first_entry.directory().join(locate(&first_meta));
                let right = second_entry.directory().join(locate(&second_meta));
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    assert_eq!(fs::metadata(left)?.ino(), fs::metadata(right)?.ino());
                }
                #[cfg(not(unix))]
                {
                    assert_eq!(fs::read(left)?, fs::read(right)?);
                }
            }
            data["tables"][0]["global_scale"] = 2.0.into();
            assert!(
                request
                    .options
                    .reuse_weights
                    .as_ref()
                    .unwrap()
                    .engram(&request, &rank, &data)
                    .is_err()
            );
        }
        Ok(())
    }
    #[test]
    fn published_engram_uses_weight_roles_for_empty_token_map() {
        let base = std::env::temp_dir().join(format!("flare-engram-roles-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("sources")).unwrap();
        let sources = base.join("sources");
        let mut rank = staged_rank_seeded(&sources, 0x44);
        let weights = vec![0u8; 80];
        let scales = vec![0u8; 10];
        std::fs::write(sources.join("engram-w.bin"), &weights).unwrap();
        std::fs::write(sources.join("engram-s.bin"), &scales).unwrap();
        rank.index.engram = Some(wire::Engram {
            token_map: vec![],
            pad_token_id: 1,
            compressed_vocabulary: 100,
            tables: vec![wire::EngramTable {
                layer: 1, rows: 1, embedding_width: 160, scale_block: 16,
                weights: Some(wire::Span { offset: 12288, nbytes: 80, filename: String::new() }),
                scales: Some(wire::Span { offset: 12368, nbytes: 10, filename: String::new() }),
                hash: Some(wire::EngramHash {
                    method: wire::engram_hash::Method::EosXorModulo as i32,
                    orders: vec![], multipliers: vec![], primes: vec![], offsets: vec![],
                }),
                weight_buffer: "ple_weights".into(), scale_buffer: "ple_scales".into(),
                hash_buffer: "ple_hashes".into(), request_buffer: "ple_requests".into(),
                ready_event: "ple_ready".into(),
                encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                global_scale: 1.0,
                ..Default::default()
            }],
        });
        rank.payload.push(FilePart { offset: 12288, source: FileSource {
            path: sources.join("engram-w.bin"), offset: 0, nbytes: 80 } });
        rank.payload.push(FilePart { offset: 12368, source: FileSource {
            path: sources.join("engram-s.bin"), offset: 0, nbytes: 10 } });
        let output = base.join("core");
        publish_payload(&output, &[rank], vec![], None, &publisher(), None, false, "directory").unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn payload_source_pins_exact_file_range_without_staging() {
        use helios_core::core::PayloadId;
        let base = tempfile::tempdir().unwrap();
        let path = base.path().join("checkpoint.bin");
        fs::write(&path, b"prefix-weights-suffix").unwrap();
        let parts = [FilePart {
            offset: 4096,
            source: FileSource {
                path: path.clone(),
                offset: 3,
                nbytes: 14,
            },
        }];
        let span = wire::Span {
            offset: 4100,
            nbytes: 7,
            ..Default::default()
        };
        let staging = base.path().join("absent-staging");
        let (id, nbytes, source) = payload_source(&parts, &span, &staging, "unused", None).unwrap();
        assert_eq!(id, PayloadId::of(b"weights"));
        assert_eq!(nbytes, 7);
        assert_eq!(source.offset(), 7);
        assert!(!staging.exists());
        let mut bytes = [0; 7];
        source.read_at(0, &mut bytes).unwrap();
        assert_eq!(&bytes, b"weights");

        fs::rename(&path, base.path().join("retained.bin")).unwrap();
        fs::write(&path, b"replacement").unwrap();
        assert_eq!(source.digest().unwrap(), id);
        fs::write(base.path().join("retained.bin"), b"prefix-changed-suffix").unwrap();
        assert_ne!(source.digest().unwrap(), id);
    }

    #[test]
    fn payload_source_joins_fragmented_ranges() {
        use helios_core::core::PayloadId;
        let base = tempfile::tempdir().unwrap();
        let first = base.path().join("first.bin");
        let second = base.path().join("second.bin");
        fs::write(&first, b"xxabcdyy").unwrap();
        fs::write(&second, b"zefghzz").unwrap();
        let parts = [
            FilePart {
                offset: 100,
                source: FileSource {
                    path: first,
                    offset: 2,
                    nbytes: 4,
                },
            },
            FilePart {
                offset: 104,
                source: FileSource {
                    path: second,
                    offset: 1,
                    nbytes: 4,
                },
            },
        ];
        let span = wire::Span {
            offset: 102,
            nbytes: 4,
            ..Default::default()
        };
        let (id, nbytes, source) =
            payload_source(&parts, &span, base.path(), "joined", None).unwrap();
        assert_eq!(id, PayloadId::of(b"cdef"));
        assert_eq!(nbytes, 4);
        assert_eq!(fs::read(base.path().join("joined")).unwrap(), b"cdef");
        let mut bytes = [0; 4];
        source.read_at(0, &mut bytes).unwrap();
        assert_eq!(&bytes, b"cdef");
    }

    #[test]
    fn payload_source_reuses_cached_blob_for_fragmented_range_without_staging() {
        use helios_core::core::{PayloadId, cache::Root};
        let base = tempfile::tempdir().unwrap();
        let first = base.path().join("first.bin");
        let second = base.path().join("second.bin");
        fs::write(&first, b"xxabcdyy").unwrap();
        fs::write(&second, b"zefghzz").unwrap();
        let parts = [
            FilePart {
                offset: 100,
                source: FileSource {
                    path: first,
                    offset: 2,
                    nbytes: 4,
                },
            },
            FilePart {
                offset: 104,
                source: FileSource {
                    path: second,
                    offset: 1,
                    nbytes: 4,
                },
            },
        ];
        let span = wire::Span {
            offset: 102,
            nbytes: 4,
            ..Default::default()
        };
        let root = Root::open(base.path().join("cache")).unwrap();
        let expected_id = PayloadId::of(b"cdef");
        root.insert_payload(expected_id, 4, std::io::Cursor::new(b"cdef"))
            .unwrap();
        let absent_staging = base.path().join("absent-staging");
        let mut leases = BTreeMap::new();
        let (id, nbytes, source) = payload_source(
            &parts,
            &span,
            &absent_staging,
            "joined",
            Some((&root, &mut leases)),
        )
        .unwrap();
        assert_eq!(id, expected_id);
        assert_eq!(nbytes, 4);
        assert!(!absent_staging.exists());
        assert!(leases.contains_key(&expected_id));
        let mut bytes = [0; 4];
        source.read_at(0, &mut bytes).unwrap();
        assert_eq!(&bytes, b"cdef");
    }

    #[test]
    fn preflight_export_fds_counts_multi_file_engram_leases() {
        let mut rank0 = empty_rank(Some("gb202"));
        let dummy = PathBuf::from("shard.safetensors");
        // Logical payload [0..16) split into two files [0..8) and [8..16).
        rank0.payload = vec![
            FilePart {
                offset: 0,
                source: FileSource {
                    path: dummy.clone(),
                    offset: 0,
                    nbytes: 8,
                },
            },
            FilePart {
                offset: 8,
                source: FileSource {
                    path: dummy,
                    offset: 8,
                    nbytes: 8,
                },
            },
        ];
        let multi_span = wire::Span {
            offset: 4,
            nbytes: 8,
            ..Default::default()
        };
        let single_span = wire::Span {
            offset: 0,
            nbytes: 4,
            ..Default::default()
        };
        // Two tables x four shards: multi-file weights + single-file scales per shard = 8 multi + 8 single.
        let shards: Vec<_> = (0..4)
            .map(|rank| wire::EngramTableShard {
                rank,
                first_row: rank as u64,
                rows: 1,
                weights: Some(multi_span.clone()),
                scales: Some(single_span.clone()),
            })
            .collect();
        rank0.index.engram = Some(wire::Engram {
            tables: vec![
                wire::EngramTable {
                    layer: 1,
                    shards: shards.clone(),
                    ..Default::default()
                },
                wire::EngramTable {
                    layer: 14,
                    shards,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let ranks = [
            rank0,
            empty_rank(Some("gb202")),
            empty_rank(Some("gb202")),
            empty_rank(Some("gb202")),
        ];
        let (req_cached, leases_cached, uncached_cached) = estimated_export_fds(&ranks, 2, true);
        assert_eq!(leases_cached, 8);
        assert_eq!(uncached_cached, 8);
        assert_eq!(req_cached, 8 * 2 + 8 + 8 * 2 + 2 + 4 * 4 + 64);

        let (req_nocache, leases_nocache, uncached_nocache) =
            estimated_export_fds(&ranks, 2, false);
        assert_eq!(leases_nocache, 0);
        assert_eq!(uncached_nocache, 16);
        assert_eq!(req_nocache, 16 + 8 * 2 + 2 + 4 * 4 + 64);
    }

    #[test]
    fn preflight_export_fds_accepts_sufficient_or_unlimited_limits() {
        let ranks = [empty_rank(Some("gb202")), empty_rank(Some("gb202"))];
        let (assembly, _, _) = estimated_export_fds(&ranks, 2, true);
        let open = 32usize;
        let required = (open + assembly) as u64;

        preflight_export_fds_with_limits(
            &ranks,
            2,
            true,
            Some(DescriptorLimits {
                open,
                soft: Some(required),
                hard: Some(required),
            }),
        )
        .expect("exact required soft limit should pass");

        preflight_export_fds_with_limits(
            &ranks,
            2,
            true,
            Some(DescriptorLimits {
                open,
                soft: None,
                hard: None,
            }),
        )
        .expect("unlimited soft limit should pass");

        preflight_export_fds_with_limits(&ranks, 2, true, None)
            .expect("non-Unix or unavailable rlimit should pass");
    }

    #[test]
    fn preflight_export_fds_accounts_for_open_fds_and_reports_soft_and_hard_limits() {
        let mut rank0 = empty_rank(Some("gb202"));
        rank0.weight_payload = Some(WeightPayloadSources {
            groups: vec![
                WeightPayloadGroup {
                    name: "layer-000".into(),
                    storage: "stable".into(),
                    nbytes: 64,
                    spans: vec![],
                    payload_id: vec![7; 32],
                },
                WeightPayloadGroup {
                    name: "layer-001".into(),
                    storage: "stable".into(),
                    nbytes: 64,
                    spans: vec![crate::export::WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: 0,
                        nbytes: 64,
                    }],
                    payload_id: vec![],
                },
            ],
            initial_state: WeightPayloadGroup::default(),
            views: vec![],
            cached: vec![],
            engram: None,
            ..Default::default()
        });
        let ranks = [rank0, empty_rank(Some("gb202"))];
        let (assembly, leases, uncached) = estimated_export_fds(&ranks, 1, true);
        assert_eq!(leases, 1);
        assert_eq!(uncached, 1);

        // Soft limit exceeds assembly alone, but open + assembly exceeds soft limit.
        let open = 50usize;
        let soft = (assembly + 10) as u64;
        let required = (open + assembly) as u64;
        for hard_limit in [Some(required + 128), None] {
            let soft_err = preflight_export_fds_with_limits(
                &ranks,
                1,
                true,
                Some(DescriptorLimits {
                    open,
                    soft: Some(soft),
                    hard: hard_limit,
                }),
            )
            .unwrap_err()
            .to_string();
            assert!(
                !soft_err.contains("  "),
                "unexpected whitespace: {soft_err}"
            );
            assert!(
                soft_err.contains(&format!("approximately {required} open file descriptors")),
                "{soft_err}"
            );
            assert!(
                soft_err.contains(&format!("{open} currently open")),
                "{soft_err}"
            );
            assert!(soft_err.contains("1 cached leases"), "{soft_err}");
            assert!(
                soft_err.contains("1 uncached weight payloads"),
                "{soft_err}"
            );
            assert!(
                soft_err.contains(&format!("soft limit of {soft}")),
                "{soft_err}"
            );
            assert!(
                soft_err.contains(&format!("`ulimit -Sn {required}`")),
                "{soft_err}"
            );
            assert!(!soft_err.contains("hard limit"), "{soft_err}");
        }

        // When hard limit is also below required, report both soft and hard limits.
        let hard = required - 1;
        let hard_err = preflight_export_fds_with_limits(
            &ranks,
            1,
            true,
            Some(DescriptorLimits {
                open,
                soft: Some(soft),
                hard: Some(hard),
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(
            !hard_err.contains("  "),
            "unexpected whitespace: {hard_err}"
        );
        assert!(
            hard_err.contains(&format!("soft limit of {soft} and hard limit of {hard}")),
            "{hard_err}"
        );
        assert!(
            hard_err.contains(&format!("hard limit to at least {required}")),
            "{hard_err}"
        );
        assert!(
            hard_err.contains(&format!("`ulimit -Sn {required}`")),
            "{hard_err}"
        );
    }

    #[test]
    fn publish_payload_preflight_rejects_before_creating_staging_or_opening_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let rank0_dir = dir.path().join("r0");
        let rank1_dir = dir.path().join("r1");
        std::fs::create_dir_all(&rank0_dir).unwrap();
        std::fs::create_dir_all(&rank1_dir).unwrap();
        let mut rank0 = staged_rank_seeded(&rank0_dir, 0x11);
        let rank1 = staged_rank_seeded(&rank1_dir, 0x22);

        // Point a frontend asset at a nonexistent path: if preflight ran after frontend
        // staging, payload_source() would fail with NotFound instead of the FD preflight error.
        rank0.payload.push(FilePart {
            offset: 16384,
            source: FileSource {
                path: dir.path().join("never-opened-tokenizer.json"),
                offset: 0,
                nbytes: 16,
            },
        });
        rank0.index.assets.push(wire::Asset {
            name: "tokenizer".into(),
            payload: Some(wire::Span {
                offset: 16384,
                nbytes: 16,
                filename: String::new(),
            }),
            sha256: "00".repeat(32),
        });

        let ranks = [rank0, rank1];
        let (assembly, _, _) = estimated_export_fds(&ranks, ranks[0].index.assets.len(), true);
        let open = 16usize;
        let required = (open + assembly) as u64;
        let soft = required - 1;
        let out_parent = dir.path().join("uncreated-parent");
        let out_path = out_parent.join("core");
        let cache_dir = dir.path().join("uncreated-cache");
        let signer = publisher();

        let err = publish_payload_with_fd_limits(
            &out_path,
            &ranks,
            vec![],
            None,
            &signer,
            Some(cache_dir.clone()),
            false,
            "directory",
            Some(DescriptorLimits {
                open,
                soft: Some(soft),
                hard: Some(required + 64),
            }),
        )
        .unwrap_err()
        .to_string();

        assert!(!err.contains("  "), "unexpected whitespace: {err}");
        assert!(
            err.contains(&format!("approximately {required} open file descriptors")),
            "{err}"
        );
        assert!(err.contains(&format!("`ulimit -Sn {required}`")), "{err}");
        assert!(
            !out_parent.exists(),
            "preflight must reject before creating parent or staging directories"
        );
        assert!(
            !cache_dir.exists(),
            "preflight must reject before opening or creating the cache root"
        );
        assert!(
            !out_path.exists(),
            "preflight must reject before creating destination core"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn process_descriptor_limits_reports_open_descriptors() {
        let limits = process_descriptor_limits().expect("Linux getrlimit(RLIMIT_NOFILE) succeeds");
        assert!(
            limits.open >= 1,
            "expected at least one open descriptor in test process"
        );
    }

    #[test]
    fn core_engram_preserves_shared_and_partitioned_plane_layouts() {
        use helios_core::core::schema::wire as pwire;
        let base = std::env::temp_dir().join(format!(
            "flare-engram-partitioned-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("sources")).unwrap();
        let sources = base.join("sources");
        let shared_weights = vec![0x11; 80];
        let shared_scales = vec![0x22; 10];
        let shard0_weights = vec![0x33; 256];
        let shard0_scales = vec![0x44; 8];
        let shard1_weights = vec![0x55; 256];
        let shard1_scales = vec![0x66; 8];
        let bf16_shared_weights = vec![0x77; 32];
        let bf16_shard0_weights = vec![0x88; 16];
        let bf16_shard1_weights = vec![0x99; 16];
        let fp8_shared_weights = vec![0xaa; 16];
        let fp8_shard0_weights = vec![0xbb; 8];
        let fp8_shard1_weights = vec![0xcc; 8];
        for (name, bytes) in [
            ("shared-w.bin", &shared_weights),
            ("shared-s.bin", &shared_scales),
            ("shard0-w.bin", &shard0_weights),
            ("shard0-s.bin", &shard0_scales),
            ("shard1-w.bin", &shard1_weights),
            ("shard1-s.bin", &shard1_scales),
            ("bf16-shared-w.bin", &bf16_shared_weights),
            ("bf16-shard0-w.bin", &bf16_shard0_weights),
            ("bf16-shard1-w.bin", &bf16_shard1_weights),
            ("fp8-shared-w.bin", &fp8_shared_weights),
            ("fp8-shard0-w.bin", &fp8_shard0_weights),
            ("fp8-shard1-w.bin", &fp8_shard1_weights),
        ] {
            fs::write(sources.join(name), bytes).unwrap();
        }
        let mut rank = staged_rank_seeded(&sources, 0x77);
        rank.index.engram = Some(wire::Engram {
            token_map: vec![1, 2],
            pad_token_id: 0,
            compressed_vocabulary: 4,
            tables: vec![
                wire::EngramTable {
                    layer: 1,
                    rows: 1,
                    embedding_width: 160,
                    scale_block: 16,
                    weights: Some(wire::Span {
                        offset: 12288,
                        nbytes: shared_weights.len() as u64,
                        filename: String::new(),
                    }),
                    scales: Some(wire::Span {
                        offset: 12368,
                        nbytes: shared_scales.len() as u64,
                        filename: String::new(),
                    }),
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        orders: vec![],
                        multipliers: vec![],
                        primes: vec![],
                        offsets: vec![],
                    }),
                    weight_buffer: "shared_weights".into(),
                    scale_buffer: "shared_scales".into(),
                    hash_buffer: "shared_hashes".into(),
                    ready_event: "shared_ready".into(),
                    encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    request_buffer: "shared_requests".into(),
                    prefetch_buffer: String::new(),
                    global_scale: 1.0,
                    shards: vec![],
                },
                wire::EngramTable {
                    layer: 2,
                    rows: 2,
                    embedding_width: 256,
                    scale_block: 32,
                    weights: None,
                    scales: None,
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        orders: vec![],
                        multipliers: vec![],
                        primes: vec![],
                        offsets: vec![],
                    }),
                    weight_buffer: "partitioned_weights".into(),
                    scale_buffer: "partitioned_scales".into(),
                    hash_buffer: "partitioned_hashes".into(),
                    ready_event: "partitioned_ready".into(),
                    encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                    request_buffer: "partitioned_requests".into(),
                    prefetch_buffer: String::new(),
                    global_scale: 1.0,
                    shards: vec![
                        wire::EngramTableShard {
                            rank: 0,
                            first_row: 0,
                            rows: 1,
                            weights: Some(wire::Span {
                                offset: 12448,
                                nbytes: shard0_weights.len() as u64,
                                filename: String::new(),
                            }),
                            scales: Some(wire::Span {
                                offset: 12704,
                                nbytes: shard0_scales.len() as u64,
                                filename: String::new(),
                            }),
                        },
                        wire::EngramTableShard {
                            rank: 1,
                            first_row: 1,
                            rows: 1,
                            weights: Some(wire::Span {
                                offset: 12712,
                                nbytes: shard1_weights.len() as u64,
                                filename: String::new(),
                            }),
                            scales: Some(wire::Span {
                                offset: 12968,
                                nbytes: shard1_scales.len() as u64,
                                filename: String::new(),
                            }),
                        },
                    ],
                },
                wire::EngramTable {
                    layer: 3,
                    rows: 2,
                    embedding_width: 8,
                    weights: Some(wire::Span { offset: 13000, nbytes: bf16_shared_weights.len() as u64, ..Default::default() }),
                    hash: Some(wire::EngramHash { method: wire::engram_hash::Method::XorModulo as i32, ..Default::default() }),
                    weight_buffer: "bf16_shared_weights".into(),
                    hash_buffer: "bf16_shared_hashes".into(),
                    ready_event: "bf16_shared_ready".into(),
                    encoding: wire::engram_table::Encoding::Bf16 as i32,
                    request_buffer: "bf16_shared_requests".into(),
                    ..Default::default()
                },
                wire::EngramTable {
                    layer: 4,
                    rows: 2,
                    embedding_width: 8,
                    hash: Some(wire::EngramHash { method: wire::engram_hash::Method::XorModulo as i32, ..Default::default() }),
                    weight_buffer: "bf16_part_weights".into(),
                    hash_buffer: "bf16_part_hashes".into(),
                    ready_event: "bf16_part_ready".into(),
                    encoding: wire::engram_table::Encoding::Bf16 as i32,
                    request_buffer: "bf16_part_requests".into(),
                    shards: vec![
                        wire::EngramTableShard {
                            rank: 0, first_row: 0, rows: 1, scales: None,
                            weights: Some(wire::Span { offset: 13032, nbytes: bf16_shard0_weights.len() as u64, ..Default::default() }),
                        },
                        wire::EngramTableShard {
                            rank: 1, first_row: 1, rows: 1, scales: None,
                            weights: Some(wire::Span { offset: 13048, nbytes: bf16_shard1_weights.len() as u64, ..Default::default() }),
                        },
                    ],
                    ..Default::default()
                },
                wire::EngramTable {
                    layer: 5,
                    rows: 2,
                    embedding_width: 8,
                    global_scale: 0.005126953125,
                    weights: Some(wire::Span { offset: 13064, nbytes: fp8_shared_weights.len() as u64, ..Default::default() }),
                    hash: Some(wire::EngramHash { method: wire::engram_hash::Method::XorModulo as i32, ..Default::default() }),
                    weight_buffer: "fp8_shared_weights".into(),
                    hash_buffer: "fp8_shared_hashes".into(),
                    ready_event: "fp8_shared_ready".into(),
                    encoding: wire::engram_table::Encoding::Fp8E4m3Global as i32,
                    request_buffer: "fp8_shared_requests".into(),
                    ..Default::default()
                },
                wire::EngramTable {
                    layer: 6,
                    rows: 2,
                    embedding_width: 8,
                    global_scale: 0.005126953125,
                    hash: Some(wire::EngramHash { method: wire::engram_hash::Method::XorModulo as i32, ..Default::default() }),
                    weight_buffer: "fp8_part_weights".into(),
                    hash_buffer: "fp8_part_hashes".into(),
                    ready_event: "fp8_part_ready".into(),
                    encoding: wire::engram_table::Encoding::Fp8E4m3Global as i32,
                    request_buffer: "fp8_part_requests".into(),
                    shards: vec![
                        wire::EngramTableShard {
                            rank: 0, first_row: 0, rows: 1, scales: None,
                            weights: Some(wire::Span { offset: 13080, nbytes: fp8_shard0_weights.len() as u64, ..Default::default() }),
                        },
                        wire::EngramTableShard {
                            rank: 1, first_row: 1, rows: 1, scales: None,
                            weights: Some(wire::Span { offset: 13088, nbytes: fp8_shard1_weights.len() as u64, ..Default::default() }),
                        },
                    ],
                    ..Default::default()
                },
            ],
        });
        for (offset, name, nbytes) in [
            (12288, "shared-w.bin", shared_weights.len()),
            (12368, "shared-s.bin", shared_scales.len()),
            (12448, "shard0-w.bin", shard0_weights.len()),
            (12704, "shard0-s.bin", shard0_scales.len()),
            (12712, "shard1-w.bin", shard1_weights.len()),
            (12968, "shard1-s.bin", shard1_scales.len()),
            (13000, "bf16-shared-w.bin", bf16_shared_weights.len()),
            (13032, "bf16-shard0-w.bin", bf16_shard0_weights.len()),
            (13048, "bf16-shard1-w.bin", bf16_shard1_weights.len()),
            (13064, "fp8-shared-w.bin", fp8_shared_weights.len()),
            (13080, "fp8-shard0-w.bin", fp8_shard0_weights.len()),
            (13088, "fp8-shard1-w.bin", fp8_shard1_weights.len()),
        ] {
            rank.payload.push(FilePart {
                offset,
                source: FileSource {
                    path: sources.join(name),
                    offset: 0,
                    nbytes: nbytes as u64,
                },
            });
        }
        let assembly = base.join("assembly");
        fs::create_dir(&assembly).unwrap();
        let mut installed = Vec::new();
        let mut leases = BTreeMap::new();
        core_engram(
            rank.index.engram.as_ref().unwrap(),
            &rank.payload,
            &assembly,
            "gb202-tp2",
            &mut installed,
            None,
            &mut leases,
        )
        .unwrap();
        assert_eq!(installed.len(), 12);
        assert_eq!(fs::read_dir(&assembly).unwrap().count(), 0);
        for payload in &installed {
            assert_eq!(payload.source.digest().unwrap(), payload.id);
        }
        for bad_idx in [2usize, 3usize, 4usize, 5usize] {
            let mut bad_engram = rank.index.engram.clone().unwrap();
            if bad_idx % 2 == 0 {
                bad_engram.tables[bad_idx].scales = bad_engram.tables[bad_idx].weights.clone();
            } else {
                bad_engram.tables[bad_idx].shards[0].scales =
                    bad_engram.tables[bad_idx].shards[0].weights.clone();
            }
            assert!(core_engram(&bad_engram, &rank.payload, &assembly, "gb202-tp2-bad", &mut Vec::new(), None, &mut BTreeMap::new()).is_err());
        }
        let output = base.join("core");
        let mut second = rank.clone();
        second.index.engram = None;
        let signer = publisher();
        publish_payload(&output, &[rank, second], vec![], None, &signer, None, false, "directory").unwrap();

        let metadata = Metadata::open(&output).unwrap();
        verify_published(&metadata, &signer).unwrap();
        let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
        let deployment = pwire::DeploymentBody::decode(envelope.deployments[0].body.as_slice())
            .unwrap();
        let engram = deployment.engram.unwrap();
        assert_eq!(engram.tables.len(), 6);
        let shared = &engram.tables[0];
        assert!(shared.weights.is_some() && shared.scales.is_some());
        assert!(shared.shards.is_empty());
        let partitioned = &engram.tables[1];
        assert!(partitioned.weights.is_none() && partitioned.scales.is_none());
        assert_eq!(partitioned.shards.len(), 2);
        assert_eq!(
            partitioned
                .shards
                .iter()
                .map(|shard| (shard.rank, shard.first_row, shard.rows))
                .collect::<Vec<_>>(),
            vec![(0, 0, 1), (1, 1, 1)]
        );
        let bf16_shared = &engram.tables[2];
        assert!(bf16_shared.weights.is_some() && bf16_shared.scales.is_none());
        assert!(bf16_shared.shards.is_empty());
        let bf16_part = &engram.tables[3];
        assert!(bf16_part.weights.is_none() && bf16_part.scales.is_none());
        assert_eq!(bf16_part.shards.len(), 2);
        assert!(bf16_part.shards.iter().all(|s| s.scales.is_none()));
        let fp8_shared = &engram.tables[4];
        assert!(fp8_shared.weights.is_some() && fp8_shared.scales.is_none());
        assert!(fp8_shared.shards.is_empty());
        assert_eq!(fp8_shared.global_scale, 0.005126953125);
        let fp8_part = &engram.tables[5];
        assert!(fp8_part.weights.is_none() && fp8_part.scales.is_none());
        assert_eq!(fp8_part.shards.len(), 2);
        assert!(fp8_part.shards.iter().all(|s| s.scales.is_none()));
        assert_eq!(fp8_part.global_scale, 0.005126953125);

        let read_use = |use_: &pwire::PayloadUse| -> Vec<u8> {
            assert_eq!(use_.role, pwire::PayloadRole::Weights as i32);
            let slice = use_.slice.as_ref().unwrap();
            let location = metadata
                .locations
                .locations
                .iter()
                .find(|location| location.payload_id == slice.payload_id)
                .unwrap();
            let stored = if location.file.is_empty() {
                metadata.primary().tensor(&location.tensor).unwrap()
            } else {
                helios_core::core::container::Container::open(
                    &output.join(&location.file),
                )
                .unwrap()
                .tensor(&location.tensor)
                .unwrap()
            };
            let mut bytes = vec![0; slice.nbytes as usize];
            stored.read_at(slice.offset, &mut bytes).unwrap();
            bytes
        };
        for (plane, use_) in [("weights", shared.weights.as_ref().unwrap()), ("scales", shared.scales.as_ref().unwrap())] {
            let id = &use_.slice.as_ref().unwrap().payload_id;
            let locations: Vec<_> = metadata.locations.locations.iter()
                .filter(|location| &location.payload_id == id).collect();
            assert_eq!(locations.len(), 1);
            assert_eq!(locations[0].file, format!("weights/engram-0-{plane}.safetensors"));
        }
        assert_eq!(read_use(shared.weights.as_ref().unwrap()), shared_weights);
        assert_eq!(read_use(shared.scales.as_ref().unwrap()), shared_scales);
        assert_eq!(
            read_use(partitioned.shards[0].weights.as_ref().unwrap()),
            shard0_weights
        );
        assert_eq!(
            read_use(partitioned.shards[0].scales.as_ref().unwrap()),
            shard0_scales
        );
        assert_eq!(
            read_use(partitioned.shards[1].weights.as_ref().unwrap()),
            shard1_weights
        );
        assert_eq!(
            read_use(partitioned.shards[1].scales.as_ref().unwrap()),
            shard1_scales
        );
        assert_eq!(
            read_use(bf16_shared.weights.as_ref().unwrap()),
            bf16_shared_weights
        );
        assert_eq!(
            read_use(bf16_part.shards[0].weights.as_ref().unwrap()),
            bf16_shard0_weights
        );
        assert_eq!(
            read_use(bf16_part.shards[1].weights.as_ref().unwrap()),
            bf16_shard1_weights
        );
        assert_eq!(
            read_use(fp8_shared.weights.as_ref().unwrap()),
            fp8_shared_weights
        );
        assert_eq!(
            read_use(fp8_part.shards[0].weights.as_ref().unwrap()),
            fp8_shard0_weights
        );
        assert_eq!(
            read_use(fp8_part.shards[1].weights.as_ref().unwrap()),
            fp8_shard1_weights
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn core_engram_parallel_assembly_reuses_fragmented_cache_and_deduplicates_leases() {
        use helios_core::core::{PayloadId, cache::Root};
        let base = tempfile::tempdir().unwrap();
        let sources = base.path().join("sources");
        fs::create_dir_all(&sources).unwrap();
        let assembly = base.path().join("assembly");
        fs::create_dir_all(&assembly).unwrap();
        let root = Root::open(base.path().join("cache")).unwrap();

        let mut parts = Vec::new();
        let mut cursor = 16384u64;
        let mut add_fragmented = |tag: &str, left: &[u8], right: &[u8]| -> wire::Span {
            let left_path = sources.join(format!("{tag}-a.bin"));
            let right_path = sources.join(format!("{tag}-b.bin"));
            fs::write(&left_path, left).unwrap();
            fs::write(&right_path, right).unwrap();
            let start = cursor;
            parts.push(FilePart {
                offset: cursor,
                source: FileSource {
                    path: left_path,
                    offset: 0,
                    nbytes: left.len() as u64,
                },
            });
            cursor += left.len() as u64;
            parts.push(FilePart {
                offset: cursor,
                source: FileSource {
                    path: right_path,
                    offset: 0,
                    nbytes: right.len() as u64,
                },
            });
            cursor += right.len() as u64;
            wire::Span {
                offset: start,
                nbytes: (left.len() + right.len()) as u64,
                filename: String::new(),
            }
        };

        let cached_shared_scales = b"shared-scale-bytes";
        let cached_dup_scales = b"duplicate-shard-scales!!";
        let cached_bf16_shard = b"cached-bf16-row!";
        let shared_scales_id = PayloadId::of(cached_shared_scales);
        let dup_scales_id = PayloadId::of(cached_dup_scales);
        let bf16_shard_id = PayloadId::of(cached_bf16_shard);
        root.insert_payload(
            shared_scales_id,
            cached_shared_scales.len() as u64,
            std::io::Cursor::new(cached_shared_scales),
        )
        .unwrap();
        root.insert_payload(
            dup_scales_id,
            cached_dup_scales.len() as u64,
            std::io::Cursor::new(cached_dup_scales),
        )
        .unwrap();
        root.insert_payload(
            bf16_shard_id,
            cached_bf16_shard.len() as u64,
            std::io::Cursor::new(cached_bf16_shard),
        )
        .unwrap();

        let shared_w = add_fragmented("shared-w", &[0x11; 40], &[0x12; 40]);
        let shared_s = add_fragmented(
            "shared-s",
            &cached_shared_scales[..8],
            &cached_shared_scales[8..],
        );
        let mut shards = Vec::new();
        for rank in 0..4u32 {
            let w = add_fragmented(
                &format!("shard-{rank}-w"),
                &vec![0x20 + rank as u8; 128],
                &vec![0x30 + rank as u8; 128],
            );
            let s = if rank < 2 {
                add_fragmented(
                    &format!("shard-{rank}-s"),
                    &cached_dup_scales[..10],
                    &cached_dup_scales[10..],
                )
            } else {
                add_fragmented(
                    &format!("shard-{rank}-s"),
                    &vec![0x40 + rank as u8; 12],
                    &vec![0x50 + rank as u8; 12],
                )
            };
            shards.push(wire::EngramTableShard {
                rank,
                first_row: u64::from(rank),
                rows: 1,
                weights: Some(w),
                scales: Some(s),
            });
        }
        let mut bf16_shards = Vec::new();
        for rank in 0..4u32 {
            let w = if rank == 0 {
                add_fragmented(
                    "bf16-shard-0-w",
                    &cached_bf16_shard[..8],
                    &cached_bf16_shard[8..],
                )
            } else {
                add_fragmented(
                    &format!("bf16-shard-{rank}-w"),
                    &vec![0x60 + rank as u8; 8],
                    &vec![0x70 + rank as u8; 8],
                )
            };
            bf16_shards.push(wire::EngramTableShard {
                rank,
                first_row: u64::from(rank),
                rows: 1,
                weights: Some(w),
                scales: None,
            });
        }

        let engram = wire::Engram {
            token_map: vec![1, 2],
            pad_token_id: 0,
            compressed_vocabulary: 4,
            tables: vec![
                wire::EngramTable {
                    layer: 1,
                    rows: 1,
                    embedding_width: 160,
                    scale_block: 16,
                    weights: Some(shared_w),
                    scales: Some(shared_s),
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        ..Default::default()
                    }),
                    weight_buffer: "shared_weights".into(),
                    scale_buffer: "shared_scales".into(),
                    hash_buffer: "shared_hashes".into(),
                    ready_event: "shared_ready".into(),
                    encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    request_buffer: "shared_requests".into(),
                    prefetch_buffer: String::new(),
                    global_scale: 1.0,
                    shards: vec![],
                },
                wire::EngramTable {
                    layer: 2,
                    rows: 4,
                    embedding_width: 256,
                    scale_block: 32,
                    weights: None,
                    scales: None,
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        ..Default::default()
                    }),
                    weight_buffer: "part_weights".into(),
                    scale_buffer: "part_scales".into(),
                    hash_buffer: "part_hashes".into(),
                    ready_event: "part_ready".into(),
                    encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                    request_buffer: "part_requests".into(),
                    prefetch_buffer: String::new(),
                    global_scale: 1.0,
                    shards,
                },
                wire::EngramTable {
                    layer: 3,
                    rows: 4,
                    embedding_width: 8,
                    hash: Some(wire::EngramHash { method: wire::engram_hash::Method::XorModulo as i32, ..Default::default() }),
                    weight_buffer: "bf16_part_weights".into(),
                    hash_buffer: "bf16_part_hashes".into(),
                    ready_event: "bf16_part_ready".into(),
                    encoding: wire::engram_table::Encoding::Bf16 as i32,
                    request_buffer: "bf16_part_requests".into(),
                    shards: bf16_shards,
                    ..Default::default()
                },
            ],
        };

        let mut installed = Vec::new();
        let mut leases = BTreeMap::new();
        let resolved = core_engram(
            &engram,
            &parts,
            &assembly,
            "gb10-tp4",
            &mut installed,
            Some(&root),
            &mut leases,
        )
        .unwrap();

        assert_eq!(installed.len(), 14);
        assert_eq!(leases.len(), 3);
        assert!(leases.contains_key(&shared_scales_id));
        assert!(leases.contains_key(&dup_scales_id));
        assert!(leases.contains_key(&bf16_shard_id));
        assert!(!assembly.join("engram-0-s.payload").exists());
        assert!(!assembly.join("engram-1-shard-0-s.payload").exists());
        assert!(!assembly.join("engram-1-shard-1-s.payload").exists());
        assert!(!assembly.join("engram-2-shard-0-w.payload").exists());
        assert!(assembly.join("engram-0-w.payload").exists());
        assert!(assembly.join("engram-1-shard-2-s.payload").exists());
        assert!(assembly.join("engram-1-shard-3-s.payload").exists());
        assert!(assembly.join("engram-2-shard-1-w.payload").exists());
        assert!(assembly.join("engram-2-shard-3-w.payload").exists());
        assert!(std::sync::Arc::ptr_eq(
            installed[3].source.as_slice().unwrap().file(),
            installed[5].source.as_slice().unwrap().file()
        ));
        assert!(std::sync::Arc::ptr_eq(
            installed[3].source.as_slice().unwrap().file(),
            leases[&dup_scales_id].slice().file()
        ));
        assert!(std::sync::Arc::ptr_eq(
            installed[10].source.as_slice().unwrap().file(),
            leases[&bf16_shard_id].slice().file()
        ));
        for payload in &installed {
            assert_eq!(payload.source.digest().unwrap(), payload.id);
        }
        assert_eq!(
            resolved.tables[1].shards[0]
                .scales
                .as_ref()
                .unwrap()
                .slice
                .as_ref()
                .unwrap()
                .payload_id,
            dup_scales_id.as_bytes()
        );
        assert_eq!(
            resolved.tables[1].shards[1]
                .scales
                .as_ref()
                .unwrap()
                .slice
                .as_ref()
                .unwrap()
                .payload_id,
            dup_scales_id.as_bytes()
        );
        assert!(resolved.tables[2].shards.iter().all(|s| s.scales.is_none()));
        assert_eq!(
            resolved.tables[2].shards[0]
                .weights
                .as_ref()
                .unwrap()
                .slice
                .as_ref()
                .unwrap()
                .payload_id,
            bf16_shard_id.as_bytes()
        );
        for rank in 1..4usize {
            let mut actual = vec![0u8; 16];
            installed[10 + rank]
                .source
                .open_slice()
                .unwrap()
                .read_at(0, &mut actual)
                .unwrap();
            let mut expected = vec![0x60 + rank as u8; 8];
            expected.extend(std::iter::repeat_n(0x70 + rank as u8, 8));
            assert_eq!(actual, expected);
        }

        let with_engram = RankOutput {
            hardware: None,
            payload_leases: Default::default(),
            index: wire::ModelIndex { version: 4, ranks: vec![wire::BundleIndex::default(); 4], engram: Some(engram), ..Default::default() },
            payload: parts,
            allocations: Vec::new(),
            module_globals: Vec::new(),
            external: Vec::new(),
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
            deployment_id: None,
            staging: None,
            weight_payload: None,
        };
        let (_, _, uncached_planes) = estimated_export_fds(std::slice::from_ref(&with_engram), 0, false);
        let (_, cached_leases, cached_uncached) = estimated_export_fds(std::slice::from_ref(&with_engram), 0, true);
        assert_eq!((uncached_planes, cached_leases, cached_uncached), (14, 14, 0));
    }

    #[test]
    fn materialize_payload_spans_rejects_u64_total_overflow_before_staging() {
        use crate::export::WeightPayloadSourceSpan;

        let base = tempfile::tempdir().unwrap();
        let assembly = base.path().join("assembly");
        fs::create_dir_all(&assembly).unwrap();
        let parts = [FilePart {
            offset: 0,
            source: FileSource {
                path: base.path().join("unopened.bin"),
                offset: 0,
                nbytes: u64::MAX,
            },
        }];
        let half_plus_two = (u64::MAX / 2) + 2;
        let spans = [
            WeightPayloadSourceSpan {
                allocation: "weights".into(),
                destination_offset: 0,
                source_offset: 0,
                nbytes: half_plus_two,
            },
            WeightPayloadSourceSpan {
                allocation: "weights".into(),
                destination_offset: half_plus_two,
                source_offset: 0,
                nbytes: half_plus_two,
            },
        ];
        let err = materialize_payload_spans(&parts, &spans, &assembly, "overflow.payload")
            .expect_err("overflowing span byte total must fail before staging");
        assert!(
            err.to_string().contains("payload length overflow"),
            "expected payload length overflow, got: {err}"
        );
        assert!(!assembly.join("overflow.payload").exists());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn engram_and_span_materialization_clean_up_staged_files_on_flush_enospc_and_sibling_failure() {
        use crate::export::WeightPayloadSourceSpan;
        use std::os::unix::fs::symlink;

        let base = tempfile::tempdir().unwrap();
        let sources = base.path().join("sources");
        let assembly = base.path().join("assembly");
        fs::create_dir_all(&sources).unwrap();
        fs::create_dir_all(&assembly).unwrap();

        let mut parts = Vec::new();
        let mut cursor = 4096u64;
        let mut add_fragmented = |tag: &str, left: &[u8], right: &[u8]| -> wire::Span {
            let left_path = sources.join(format!("{tag}-a.bin"));
            let right_path = sources.join(format!("{tag}-b.bin"));
            fs::write(&left_path, left).unwrap();
            fs::write(&right_path, right).unwrap();
            let start = cursor;
            parts.push(FilePart {
                offset: cursor,
                source: FileSource {
                    path: left_path,
                    offset: 0,
                    nbytes: left.len() as u64,
                },
            });
            cursor += left.len() as u64;
            parts.push(FilePart {
                offset: cursor,
                source: FileSource {
                    path: right_path,
                    offset: 0,
                    nbytes: right.len() as u64,
                },
            });
            cursor += right.len() as u64;
            wire::Span {
                offset: start,
                nbytes: (left.len() + right.len()) as u64,
                filename: String::new(),
            }
        };

        // Payloads stay below ENGRAM_IO_BUFFER_BYTES (4 MiB) so write_all buffers in
        // memory and ENOSPC is raised only when BufWriter flushes via into_inner().
        let piece_span = add_fragmented("piece-enospc", &[0xA1; 32_768], &[0xA2; 32_768]);
        let span_fail = add_fragmented("span-fail", &[0xB1; 8_192], &[0xB2; 8_192]);
        let t0_w = add_fragmented("t0-w", &[0x11; 16_384], &[0x12; 16_384]);
        let t0_s = add_fragmented("t0-s", &[0x21; 4_096], &[0x22; 4_096]);
        let t1_w = add_fragmented("t1-w", &[0x31; 16_384], &[0x32; 16_384]);
        let t1_s = add_fragmented("t1-s", &[0x41; 4_096], &[0x42; 4_096]);

        let pieces = locate(&parts, &piece_span).unwrap();
        let piece_target = assembly.join("piece-enospc.payload");
        symlink("/dev/full", &piece_target).unwrap();
        let piece_file = File::create(&piece_target).unwrap();
        let piece_err = materialize_pieces_to_file(
            &pieces,
            piece_span.nbytes,
            piece_file,
            piece_target.clone(),
        )
        .expect_err("flush to /dev/full must fail with ENOSPC");
        assert!(
            piece_err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.raw_os_error() == Some(libc::ENOSPC)),
            "expected ENOSPC, got: {piece_err}"
        );
        assert!(
            fs::symlink_metadata(&piece_target).is_err(),
            "materialize_pieces_to_file leaked staged path after flush ENOSPC"
        );

        // Existing staged paths must fail with AlreadyExists without truncating or removing them.
        let existing_target = assembly.join("existing.payload");
        let sentinel = b"keep-existing-payload";
        fs::write(&existing_target, sentinel).unwrap();
        let existing_piece_err =
            materialize_pieces(&pieces, piece_span.nbytes, &assembly, "existing.payload")
                .expect_err("materialize_pieces must refuse to overwrite an existing staged file");
        assert!(
            existing_piece_err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists),
            "expected AlreadyExists, got: {existing_piece_err}"
        );
        assert_eq!(fs::read(&existing_target).unwrap(), sentinel);

        let existing_spans = [WeightPayloadSourceSpan {
            allocation: "weights".into(),
            destination_offset: 0,
            source_offset: piece_span.offset,
            nbytes: piece_span.nbytes,
        }];
        let existing_span_err =
            materialize_payload_spans(&parts, &existing_spans, &assembly, "existing.payload")
                .expect_err(
                    "materialize_payload_spans must refuse to overwrite an existing staged file",
                );
        assert!(
            existing_span_err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists),
            "expected AlreadyExists, got: {existing_span_err}"
        );
        assert_eq!(fs::read(&existing_target).unwrap(), sentinel);
        fs::remove_file(&existing_target).unwrap();

        // A mid-stream read error during materialize_payload_spans must unlink its new staged file.
        fs::write(sources.join("span-fail-b.bin"), &[0xB2; 16]).unwrap();
        let weight_spans = [WeightPayloadSourceSpan {
            allocation: "weights".into(),
            destination_offset: 0,
            source_offset: span_fail.offset,
            nbytes: span_fail.nbytes,
        }];
        let span_target = assembly.join("span-fail.payload");
        let span_err =
            materialize_payload_spans(&parts, &weight_spans, &assembly, "span-fail.payload")
                .expect_err("truncated second piece must fail materialization");
        assert!(
            span_err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof),
            "expected UnexpectedEof, got: {span_err}"
        );
        assert!(
            fs::symlink_metadata(&span_target).is_err(),
            "materialize_payload_spans leaked staged path after mid-stream failure"
        );

        // Single-worker panic parity: max_workers=1 converts a worker panic through
        // on_panic instead of unwinding past cleanup.
        let panic_err = helios_core::core::export::run_payload_workers::<(), String>(
            1,
            1,
            |_| 1,
            |_| panic!("simulated single-worker panic"),
            |e| format!("spawn: {e}"),
            || "single worker panic caught".to_string(),
        )
        .expect_err("single-worker panic must convert to Err");
        assert!(panic_err.contains("single worker panic caught"));

        // Parallel core_engram assembly: three planes materialize cleanly while the
        // fourth plane fails mid-stream after creating its staged file; neither the
        // failed target nor completed sibling .payload files may remain in staging.
        fs::write(sources.join("t1-s-b.bin"), &[0x42; 16]).unwrap();
        let engram = wire::Engram {
            token_map: vec![1, 2],
            pad_token_id: 0,
            compressed_vocabulary: 4,
            tables: vec![
                wire::EngramTable {
                    layer: 1,
                    rows: 1,
                    embedding_width: 160,
                    scale_block: 16,
                    weights: Some(t0_w),
                    scales: Some(t0_s),
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        ..Default::default()
                    }),
                    weight_buffer: "t0_w".into(),
                    scale_buffer: "t0_s".into(),
                    hash_buffer: "t0_h".into(),
                    ready_event: "t0_r".into(),
                    encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    request_buffer: "t0_req".into(),
                    prefetch_buffer: String::new(),
                    global_scale: 1.0,
                    shards: vec![],
                },
                wire::EngramTable {
                    layer: 2,
                    rows: 1,
                    embedding_width: 160,
                    scale_block: 16,
                    weights: Some(t1_w),
                    scales: Some(t1_s),
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        ..Default::default()
                    }),
                    weight_buffer: "t1_w".into(),
                    scale_buffer: "t1_s".into(),
                    hash_buffer: "t1_h".into(),
                    ready_event: "t1_r".into(),
                    encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    request_buffer: "t1_req".into(),
                    prefetch_buffer: String::new(),
                    global_scale: 1.0,
                    shards: vec![],
                },
            ],
        };
        let mut installed = Vec::new();
        let mut leases = BTreeMap::new();
        assert!(
            core_engram(
                &engram,
                &parts,
                &assembly,
                "gb10-tp1",
                &mut installed,
                None,
                &mut leases,
            )
            .is_err()
        );
        assert!(installed.is_empty());
        assert!(leases.is_empty());
        let leftovers: Vec<_> = fs::read_dir(&assembly)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert!(
            leftovers.is_empty(),
            "core_engram leaked staged files on parallel worker failure: {leftovers:?}"
        );

        // Descriptor preflight accounts for assembled Engram planes and parallel worker I/O.
        let bare_rank = RankOutput {
            hardware: None,
            payload_leases: Default::default(),
            index: wire::ModelIndex {
                version: 4,
                ranks: vec![wire::BundleIndex::default()],
                engram: None,
                ..Default::default()
            },
            payload: parts,
            allocations: Vec::new(),
            module_globals: Vec::new(),
            external: Vec::new(),
            staging: None,
            weight_payload: None,
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
            deployment_id: None,
        };
        let mut engram_rank = bare_rank.clone();
        engram_rank.index.engram = Some(engram);
        let (baseline_fds, _, baseline_uncached) =
            estimated_export_fds(std::slice::from_ref(&bare_rank), 2, false);
        let (uncached_fds, _, engram_uncached) =
            estimated_export_fds(std::slice::from_ref(&engram_rank), 2, false);
        let (cached_fds, cached_leases, cached_uncached) =
            estimated_export_fds(std::slice::from_ref(&engram_rank), 2, true);
        assert_eq!(baseline_uncached, 0);
        assert_eq!(engram_uncached, 4);
        assert_eq!(cached_leases, 4);
        assert_eq!(cached_uncached, 0);
        // Four fragmented planes add 4 retained FDs without cache + 8 worker FDs (4 workers * 2 FDs).
        assert_eq!(uncached_fds - baseline_fds, 4 + 8);
        // With a core cache, each fragmented plane can retain a 2-FD PayloadObject lease.
        assert_eq!(cached_fds - baseline_fds, 8 + 8);
    }

    #[test]
    fn multi_shard_rank_succeeds_and_invalid_engram_shard_order_is_rejected_without_mutation() {
        let base = std::env::temp_dir().join(format!(
            "flare-engram-shard-order-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("sources")).unwrap();
        let sources = base.join("sources");
        let weights = vec![0x31; 32];
        let scales = vec![0x42; 8];
        fs::write(sources.join("shard-w.bin"), &weights).unwrap();
        fs::write(sources.join("shard-s.bin"), &scales).unwrap();
        let mut rank = staged_rank_seeded(&sources, 0x77);
        rank.index.engram = Some(wire::Engram {
            token_map: vec![1, 2],
            pad_token_id: 0,
            compressed_vocabulary: 4,
            tables: vec![wire::EngramTable {
                layer: 1,
                rows: 2,
                embedding_width: 256,
                scale_block: 32,
                weights: None,
                scales: None,
                hash: Some(wire::EngramHash {
                    method: wire::engram_hash::Method::XorModulo as i32,
                    orders: vec![],
                    multipliers: vec![],
                    primes: vec![],
                    offsets: vec![],
                }),
                weight_buffer: "shard_weights".into(),
                scale_buffer: "shard_scales".into(),
                hash_buffer: "shard_hashes".into(),
                ready_event: "shard_ready".into(),
                encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                request_buffer: "shard_requests".into(),
                prefetch_buffer: String::new(),
                global_scale: 1.0,
                shards: vec![
                    wire::EngramTableShard {
                        rank: 0,
                        first_row: 0,
                        rows: 1,
                        weights: Some(wire::Span {
                            offset: 12288,
                            nbytes: weights.len() as u64,
                            filename: String::new(),
                        }),
                        scales: Some(wire::Span {
                            offset: 12320,
                            nbytes: scales.len() as u64,
                            filename: String::new(),
                        }),
                    },
                    wire::EngramTableShard {
                        rank: 0,
                        first_row: 1,
                        rows: 1,
                        weights: Some(wire::Span {
                            offset: 12288,
                            nbytes: weights.len() as u64,
                            filename: String::new(),
                        }),
                        scales: Some(wire::Span {
                            offset: 12320,
                            nbytes: scales.len() as u64,
                            filename: String::new(),
                        }),
                    },
                ],
            }],
        });
        rank.payload.push(FilePart {
            offset: 12288,
            source: FileSource {
                path: sources.join("shard-w.bin"),
                offset: 0,
                nbytes: weights.len() as u64,
            },
        });
        rank.payload.push(FilePart {
            offset: 12320,
            source: FileSource {
                path: sources.join("shard-s.bin"),
                offset: 0,
                nbytes: scales.len() as u64,
            },
        });

        // Two contiguous shards owned by rank 0 in a 1-rank export publish cleanly.
        let valid_output = base.join("valid-core");
        publish_payload(
            &valid_output,
            std::slice::from_ref(&rank),
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .expect("contiguous multi-shard rank 0 must publish cleanly");
        assert!(valid_output.exists());

        // Non-monotonic shard rank order must fail before publication without mutating sources.
        let mut bad_rank = rank;
        bad_rank.index.engram.as_mut().unwrap().tables[0].shards[1].rank = 2;
        let output = base.join("bad-core");
        let error = publish_payload(
            &output,
            &[bad_rank],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .expect_err("skipped shard ranks must fail before publication");
        assert!(
            error.to_string().contains("must cover table rows in rank order"),
            "{error}"
        );
        assert!(!output.exists());
        assert_eq!(fs::read(sources.join("shard-w.bin")).unwrap(), weights);
        assert_eq!(fs::read(sources.join("shard-s.bin")).unwrap(), scales);

        let (gap_w0, gap_w1) = (vec![0x51; 16], vec![0x52; 32]);
        fs::write(sources.join("gap-w0.bin"), &gap_w0).unwrap();
        fs::write(sources.join("gap-w1.bin"), &gap_w1).unwrap();
        let mut gap_rank0 = staged_rank_seeded(&sources, 0x88);
        gap_rank0.index.engram = Some(wire::Engram {
            compressed_vocabulary: 4,
            tables: vec![wire::EngramTable {
                rows: 4,
                embedding_width: 8,
                hash: Some(wire::EngramHash { method: wire::engram_hash::Method::Identity as i32, ..Default::default() }),
                weight_buffer: "gap_weights".into(),
                hash_buffer: "gap_hashes".into(),
                ready_event: "gap_ready".into(),
                encoding: wire::engram_table::Encoding::Bf16 as i32,
                request_buffer: "gap_requests".into(),
                shards: vec![
                    wire::EngramTableShard { rank: 0, first_row: 0, rows: 1, scales: None, weights: Some(wire::Span { offset: 12288, nbytes: 16, ..Default::default() }) },
                    wire::EngramTableShard { rank: 1, first_row: 2, rows: 2, scales: None, weights: Some(wire::Span { offset: 12304, nbytes: 32, ..Default::default() }) },
                ],
                ..Default::default()
            }],
            ..Default::default()
        });
        for (offset, name, nbytes) in [(12288, "gap-w0.bin", 16), (12304, "gap-w1.bin", 32)] {
            gap_rank0.payload.push(FilePart { offset, source: FileSource { path: sources.join(name), offset: 0, nbytes } });
        }
        let mut gap_rank1 = gap_rank0.clone();
        gap_rank1.index.engram = None;
        let gap_output = base.join("gap-core");
        let gap_err = publish_payload(&gap_output, &[gap_rank0, gap_rank1], vec![], None, &publisher(), None, false, "directory")
            .expect_err("gapped BF16 shards must fail before publication");
        assert!(gap_err.to_string().contains("must cover table rows in rank order"), "{gap_err}");
        assert!(!gap_output.exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn custom_cluster_identity_preserves_captured_hardware_identity() {
        use helios_core::core::schema::wire as pwire;
        let base =
            std::env::temp_dir().join(format!("flare-hardware-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let cluster = wire::Cluster {
            world: 1,
            export_id: "custom-export".into(),
        };
        let output = base.join("core");
        publish_payload(
            &output,
            &[staged_rank(&sources)],
            vec![],
            Some(cluster),
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let metadata = Metadata::open(&output).unwrap();
        let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
        let body = pwire::CoreBody::decode(envelope.core_body.as_slice()).unwrap();
        assert_eq!(body.hardware_identity, "gb202");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn default_deployment_id_uses_human_readable_names_for_cluster_and_pool() {
        use helios_core::core::schema::wire as pwire;
        let base = std::env::temp_dir()
            .join(format!("flare-deployment-id-naming-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();

        let inspect_deployment = |output: &std::path::Path| -> pwire::DeploymentBody {
            let metadata = Metadata::open(output).unwrap();
            let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
            let raw = helios_core::core::protection::read_deployment_body(
                &envelope.deployments[0],
                Some(metadata.body_store().as_ref()),
            )
            .unwrap();
            pwire::DeploymentBody::decode(raw.as_ref()).unwrap()
        };

        let make_pooled_rank = |dir: &std::path::Path| {
            let mut rank = staged_rank(dir);
            rank.index.ranks[0].allocations.push(wire::Allocation {
                name: "tiered_moe_device_pool".into(),
                address: Some(0x2001_0000),
                nbytes: 0,
                alignment: 4096,
                memory: wire::Memory::Device as i32,
                sizing: Some(wire::Sizing {
                    capacity: wire::Capacity::DevicePool as i32,
                    unit_bytes: 4096,
                    maximum: 4,
                    minimum: 1,
                    pin_in_device: false,
                }),
                ..Default::default()
            });
            rank
        };

        let uuid_export_id = "ba7bd45f3f5840548fe2833b0c678cbc";

        let single_res = base.join("single-res");
        publish_payload(
            &single_res,
            &[staged_rank(&sources)],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let dep = inspect_deployment(&single_res);
        assert_eq!(dep.deployment_id, "gb202-tp1");
        assert!(dep.cluster.is_none());

        let single_pool = base.join("single-pool");
        publish_payload(
            &single_pool,
            &[make_pooled_rank(&sources)],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let dep = inspect_deployment(&single_pool);
        assert_eq!(dep.deployment_id, "gb202-tp1-pool");
        assert!(dep.cluster.is_none());

        let cluster_res = base.join("cluster-res");
        publish_payload(
            &cluster_res,
            &[staged_rank(&sources)],
            vec![],
            Some(wire::Cluster {
                world: 1,
                export_id: uuid_export_id.into(),
            }),
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let dep = inspect_deployment(&cluster_res);
        assert_eq!(dep.deployment_id, "gb202-tp1-cluster");
        assert_eq!(
            dep.cluster.as_ref().map(|c| c.export_id.as_str()),
            Some(uuid_export_id)
        );

        let cluster_pool = base.join("cluster-pool");
        publish_payload(
            &cluster_pool,
            &[make_pooled_rank(&sources)],
            vec![],
            Some(wire::Cluster {
                world: 1,
                export_id: uuid_export_id.into(),
            }),
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let dep = inspect_deployment(&cluster_pool);
        assert_eq!(dep.deployment_id, "gb202-tp1-cluster-pool");
        assert_eq!(
            dep.cluster.as_ref().map(|c| c.export_id.as_str()),
            Some(uuid_export_id)
        );

        let explicit_cluster = base.join("explicit-cluster");
        let mut custom_rank = staged_rank(&sources);
        custom_rank.deployment_id = Some("custom-deployment".into());
        publish_payload(
            &explicit_cluster,
            &[custom_rank],
            vec![],
            Some(wire::Cluster {
                world: 1,
                export_id: uuid_export_id.into(),
            }),
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();
        let dep = inspect_deployment(&explicit_cluster);
        assert_eq!(dep.deployment_id, "custom-deployment");
        assert_eq!(
            dep.cluster.as_ref().map(|c| c.export_id.as_str()),
            Some(uuid_export_id)
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cached_state_and_staged_globals_use_unique_payload_names() {
        use crate::export::{WeightPayloadGroup, WeightPayloadSourceSpan, WeightPayloadSources};
        use helios_core::core::PayloadId;
        use helios_core::core::cache::Root;
        let base = std::env::temp_dir().join(format!("flare-state-globals-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let cache = base.join("cache");
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let root = Root::open(&cache).unwrap();
        let state_bytes = b"residSt8".to_vec();
        let state_id = PayloadId::of(&state_bytes);
        root.insert_payload(state_id, 8, std::io::Cursor::new(state_bytes))
            .unwrap();
        let weight_bytes = b"weights8".to_vec();
        let weight_id = PayloadId::of(&weight_bytes);
        root.insert_payload(weight_id, 8, std::io::Cursor::new(weight_bytes))
            .unwrap();
        let mut rank = staged_rank(&sources);
        rank.index.ranks[0].allocations[0].nbytes = 4096;
        let globals = b"global16".to_vec();
        std::fs::write(sources.join("globals.bin"), &globals).unwrap();
        rank.index.ranks[0].modules[0].globals.push(wire::Global {
            symbol: "const".into(),
            file: "globals.bin".into(),
            nbytes: globals.len() as u64,
            relocations: vec![],
        });
        rank.index.ranks[0].resources.insert(
            "globals.bin".into(),
            wire::Span {
                offset: 12288,
                nbytes: globals.len() as u64,
                filename: String::new(),
            },
        );
        rank.payload.push(FilePart {
            offset: 12288,
            source: FileSource {
                path: sources.join("globals.bin"),
                offset: 0,
                nbytes: globals.len() as u64,
            },
        });
        rank.weight_payload = Some(WeightPayloadSources {
            cached: Vec::new(),
            engram: None,
            groups: vec![WeightPayloadGroup {
                name: "layer-0".into(),
                storage: "stable".into(),
                nbytes: 8,
                spans: vec![WeightPayloadSourceSpan {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source_offset: 0,
                    nbytes: 8,
                }],
                payload_id: weight_id.as_bytes().to_vec(),
            }],
            initial_state: WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "stable".into(),
                nbytes: 8,
                spans: vec![WeightPayloadSourceSpan {
                    allocation: "device-0".into(),
                    destination_offset: 32,
                    source_offset: 0,
                    nbytes: 8,
                }],
                payload_id: state_id.as_bytes().to_vec(),
            },
            views: vec![],
            ..Default::default()
        });
        let published = publish_payload(
            Path::new(""),
            &[rank],
            vec![],
            None,
            &publisher(),
            Some(cache),
            false,
            "directory",
        )
        .unwrap();
        let entry = published["entry"].as_str().unwrap().to_string();
        let model = published["model"].as_str().unwrap().to_string();
        let committed = root.entry(&model, &entry).unwrap();
        let metadata = Metadata::open(committed.directory()).unwrap();
        let mut names: Vec<String> = metadata
            .locations
            .locations
            .iter()
            .map(|location| location.file.clone())
            .collect();
        names.retain(|name| !name.is_empty());
        names.sort();
        names.dedup();
        assert!(
            names
                .iter()
                .any(|name| name.ends_with("initial-state.safetensors")),
            "{names:?}"
        );
        assert!(
            names
                .iter()
                .any(|name| name.ends_with("initial-state-globals.safetensors")),
            "{names:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn payload_publication_coalesces_adjacent_initializers_and_preserves_destination_gaps() {
        use crate::export::{WeightPayloadGroup, WeightPayloadSourceSpan, WeightPayloadSources};
        for (case, spans, expected_count) in [
            (
                "adjacent",
                vec![
                    WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: 0,
                        nbytes: 32,
                    },
                    WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 32,
                        source_offset: 32,
                        nbytes: 32,
                    },
                ],
                1usize,
            ),
            (
                "gap",
                vec![
                    WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: 0,
                        nbytes: 32,
                    },
                    WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 64,
                        source_offset: 32,
                        nbytes: 32,
                    },
                ],
                2usize,
            ),
        ] {
            let base = std::env::temp_dir().join(format!(
                "flare-initializer-coalesce-{}-{case}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&base);
            let sources = base.join("sources");
            std::fs::create_dir_all(&sources).unwrap();
            let mut rank = staged_rank_seeded(&sources, 0x11);
            rank.index.ranks[0].allocations[0].nbytes = 128;
            rank.weight_payload = Some(WeightPayloadSources {
                cached: Vec::new(),
                engram: None,
                groups: vec![WeightPayloadGroup {
                    name: "layer-0".into(),
                    storage: "stable".into(),
                    nbytes: 64,
                    spans,
                    payload_id: vec![],
                }],
                initial_state: WeightPayloadGroup {
                    name: "state".into(),
                    storage: "state".into(),
                    ..Default::default()
                },
                views: vec![],
                ..Default::default()
            });
            let output = base.join("core");
            publish_payload(
                &output,
                &[rank],
                vec![],
                None,
                &publisher(),
                None,
                false,
                "directory",
            )
            .unwrap();
            let metadata = Metadata::open(&output).unwrap();
            let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
            let body = helios_core::core::schema::wire::RankBody::decode(
                envelope.ranks[0].body.as_slice(),
            )
            .unwrap();
            assert_eq!(body.initializers.len(), expected_count, "{case}");
            if expected_count == 1 {
                let slice = body.initializers[0]
                    .source
                    .as_ref()
                    .unwrap()
                    .slice
                    .as_ref()
                    .unwrap();
                assert_eq!(body.initializers[0].destination_offset, 0);
                assert_eq!(slice.offset, 0);
                assert_eq!(slice.nbytes, 64);
            } else {
                assert_eq!(body.initializers[0].destination_offset, 0);
                assert_eq!(body.initializers[1].destination_offset, 64);
                assert_eq!(body.initializers[0].source.as_ref().unwrap().slice.as_ref().unwrap().nbytes, 32);
                assert_eq!(body.initializers[1].source.as_ref().unwrap().slice.as_ref().unwrap().nbytes, 32);
            }
            let _ = std::fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn payload_publication_rejects_overlapping_initializer_boundaries() {
        use crate::export::{WeightPayloadGroup, WeightPayloadSourceSpan, WeightPayloadSources};
        let base = std::env::temp_dir().join(format!(
            "flare-initializer-overlap-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let mut rank = staged_rank_seeded(&sources, 0x11);
        rank.index.ranks[0].allocations[0].nbytes = 128;
        rank.weight_payload = Some(WeightPayloadSources {
            cached: Vec::new(),
            engram: None,
            groups: vec![WeightPayloadGroup {
                name: "layer-0".into(),
                storage: "stable".into(),
                nbytes: 64,
                spans: vec![
                    WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: 0,
                        nbytes: 32,
                    },
                    WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 16,
                        source_offset: 32,
                        nbytes: 32,
                    },
                ],
                payload_id: vec![],
            }],
            initial_state: WeightPayloadGroup {
                name: "state".into(),
                storage: "state".into(),
                ..Default::default()
            },
            views: vec![],
            ..Default::default()
        });
        let output = base.join("core");
        let error = publish_payload(
            &output,
            &[rank],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .expect_err("overlapping initializer boundaries must be rejected");
        assert!(
            error.to_string().contains("overlap"),
            "unexpected overlap failure: {error}"
        );
        assert!(!output.exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tp2_and_tp4_rank0_groups_publish_and_convert_without_name_collision() {
        use crate::export::{WeightPayloadGroup, WeightPayloadSourceSpan, WeightPayloadSources};
        use helios_core::core::{conversion, reader as payload_reader};
        let base = std::env::temp_dir().join(format!("flare-tp-compose-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let publisher = publisher();
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = ring::signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let publish = |name: &str, ranks: usize, byte: u8| -> std::path::PathBuf {
            let sources = base.join(format!("{name}-sources"));
            std::fs::create_dir_all(&sources).unwrap();
            let mut rank = staged_rank(&sources);
            std::fs::write(sources.join("storage-0.bin"), vec![byte; 64]).unwrap();
            rank.payload[0].source.path = sources.join("storage-0.bin");
            rank.weight_payload = Some(WeightPayloadSources {
                cached: Vec::new(),
                engram: None,
                groups: vec![WeightPayloadGroup {
                    name: "layer-0".into(),
                    storage: "stable".into(),
                    nbytes: 64,
                    spans: vec![WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: 0,
                        nbytes: 64,
                    }],
                    payload_id: vec![],
                }],
                initial_state: WeightPayloadGroup {
                    name: "initial-state".into(),
                    storage: "stable".into(),
                    nbytes: 0,
                    spans: vec![],
                    payload_id: vec![],
                },
                views: vec![],
                ..Default::default()
            });
            let mut all = Vec::new();
            for _ in 0..ranks {
                all.push(rank.clone());
            }
            let output = base.join(name);
            publish_payload(
                &output,
                &all,
                vec![],
                None,
                &publisher,
                None,
                false,
                "directory",
            )
            .unwrap();
            output
        };
        let tp2 = publish("tp2", 2, 0x11);
        let tp4 = publish("tp4", 4, 0x22);
        for (path, tp) in [(&tp2, 2), (&tp4, 4)] {
            let metadata = payload_reader::Metadata::open(path).unwrap();
            assert!(
                metadata
                    .locations
                    .locations
                    .iter()
                    .any(|location| location.file.contains(&format!("weights/tp{tp}/rank-0/"))),
                "{tp}: {:?}",
                metadata
                    .locations
                    .locations
                    .iter()
                    .map(|l| &l.file)
                    .collect::<Vec<_>>()
            );
        }
        let runtime_publisher = helios_core::runtime_core::Publisher {
            name: "Flare test publisher".into(),
            namespace: publisher.namespace.clone(),
            public_key: publisher.public_key().try_into().unwrap(),
            development: publisher.development,
        };
        let combined = base.join("combined");
        conversion::combine(&conversion::CombineRequest {
            sources: &[tp2.clone(), tp4.clone()],
            output: &combined,
            publishers: std::slice::from_ref(&runtime_publisher),
            accepted: "example",
            target_accepted: "example",
            target_publisher: None,
            key: &key,
        })
        .unwrap();
        let assert_both = |path: &std::path::Path, label: &str| {
            let metadata = payload_reader::Metadata::open(path).unwrap();
            let names: Vec<String> = metadata
                .locations
                .locations
                .iter()
                .map(|l| l.file.clone())
                .collect();
            assert!(
                names.iter().any(|name| name.contains("tp2/rank-0/")),
                "{label}: {names:?}"
            );
            assert!(
                names.iter().any(|name| name.contains("tp4/rank-0/")),
                "{label}: {names:?}"
            );
            let ids: std::collections::BTreeSet<Vec<u8>> = metadata
                .locations
                .locations
                .iter()
                .filter(|l| l.file.contains("rank-0/") && l.file.contains("/tp"))
                .map(|l| l.payload_id.clone())
                .collect();
            assert!(
                ids.len() >= 2,
                "{label}: distinct TP rank0 bytes must survive"
            );
        };
        assert_both(&combined, "combined");
        let packed = base.join("combined.safetensors");
        conversion::pack(&combined, &packed).unwrap();
        let unpacked = base.join("unpacked");
        conversion::unpack(&packed, &unpacked).unwrap();
        assert_both(&unpacked, "unpacked");
        let _ = std::fs::remove_dir_all(&base);
    }

    fn empty_rank(hardware: Option<&str>) -> RankOutput {
        RankOutput {
            hardware: hardware.map(str::to_string),
            payload_leases: Default::default(),
            index: wire::ModelIndex {
                version: 4,
                ranks: vec![Default::default()],
                ..Default::default()
            },
            payload: vec![],
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: None,
            weight_payload: None,
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
        }
    }

    #[test]
    fn staged_sources_preserve_hardware_and_reject_inconsistent_ranks() {
        let directory =
            std::env::temp_dir().join(format!("flare-sources-hardware-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("rank-0.json");
        write_sources(&path, &empty_rank(Some("gb202"))).unwrap();
        let read = read_sources(&path).unwrap();
        assert_eq!(read.hardware.as_deref(), Some("gb202"));
        assert!(
            validate_ranks(
                &[empty_rank(Some("gb202")), empty_rank(Some("gb10"))],
                None
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn changed_undeclared_state_publishes_fresh_under_no_weights() {
        let base = std::env::temp_dir().join(format!("flare-adapter-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let cache = base.join("cache");
        let sources = base.join("sources");
        std::fs::create_dir_all(&sources).unwrap();
        let first = publish_payload(
            Path::new(""),
            &[staged_rank_seeded(&sources, 0x11)],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();
        let model = first["model"].as_str().unwrap().to_string();
        // Different state bytes mean a different content ID: fresh state is
        // allowed under --no-weights and the new entry becomes default.
        let second = publish_payload(
            Path::new(""),
            &[staged_rank_seeded(&sources, 0x22)],
            vec![],
            None,
            &publisher(),
            Some(cache.clone()),
            true,
            "directory",
        )
        .unwrap();
        let entry = second["entry"].as_str().unwrap().to_string();
        assert_ne!(first["entry"], second["entry"]);
        let root = helios_core::core::cache::Root::open(&cache).unwrap();
        assert_eq!(root.resolve(&model).unwrap().unwrap().id(), entry);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sync_parent_normalizes_a_relative_basename() {
        let directory = std::env::temp_dir().join(format!("flare-sync-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let previous = std::env::current_dir().unwrap();
        std::env::set_current_dir(&directory).unwrap();
        let result = helios_core::core::export::sync_destination_parent(Path::new("model.safetensors"));
        std::env::set_current_dir(previous).unwrap();
        let _ = std::fs::remove_dir_all(&directory);
        result.unwrap();
    }

    #[test]
    fn payload_export_writes_runnable_artifact_and_fresh_identity() {
        let base = std::env::temp_dir().join(format!("flare-adapter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let first = base.join("first");
        let second = base.join("second");
        for destination in [&first, &second] {
            let sources = base.join(format!(
                "sources-{}",
                destination.file_name().unwrap().to_string_lossy()
            ));
            std::fs::create_dir_all(&sources).unwrap();
            let rank = staged_rank(&sources);
            let result = publish_payload(
                destination,
                &[rank],
                vec![],
                None,
                &publisher(),
                None,
                false,
                "directory",
            )
            .unwrap();
            assert_eq!(result["format"], "payload-directory");
            assert!(destination.join("model.safetensors").exists());
            assert!(
                destination
                    .join("deployments/gb202-tp1/rank-0/initial-state.safetensors")
                    .exists()
            );
            assert!(
                destination
                    .join("deployments/gb202-tp1/rank-0/kernels.safetensors")
                    .exists()
            );
            assert!(
                destination
                    .join("deployments/gb202-tp1/rank-0/graphs.safetensors")
                    .exists()
            );
        }
        let (first_id, first_payloads) = manifest_ids(&first);
        let (second_id, second_payloads) = manifest_ids(&second);
        assert_ne!(first_id, second_id);
        assert!(!first_payloads.is_empty());
        // Compressed executable payloads are deterministic; only the fresh
        // core identity differs.
        assert_eq!(first_payloads, second_payloads);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn disposable_span_materialization_preserves_bytes_and_cleans_up_failed_flushes() {
        let base = tempfile::tempdir().unwrap();
        let sources = base.path().join("sources");
        let assembly = base.path().join("assembly");
        fs::create_dir_all(&sources).unwrap();
        fs::create_dir_all(&assembly).unwrap();

        let left: Vec<u8> = (0..19_000).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        let right: Vec<u8> = (0..23_000).map(|i| ((i * 31 + 9) & 0xff) as u8).collect();
        let left_path = sources.join("part-a.bin");
        let right_path = sources.join("part-b.bin");
        fs::write(&left_path, &left).unwrap();
        fs::write(&right_path, &right).unwrap();
        let parts = vec![
            FilePart {
                offset: 4096,
                source: FileSource {
                    path: left_path,
                    offset: 0,
                    nbytes: left.len() as u64,
                },
            },
            FilePart {
                offset: 4096 + left.len() as u64,
                source: FileSource {
                    path: right_path,
                    offset: 0,
                    nbytes: right.len() as u64,
                },
            },
        ];
        let span = wire::Span {
            offset: 4096,
            nbytes: (left.len() + right.len()) as u64,
            filename: String::new(),
        };
        let written = materialize_span(&parts, &span, &assembly, "graph-0.plain").unwrap();
        let mut expected = left;
        expected.extend_from_slice(&right);
        assert_eq!(fs::read(&written).unwrap(), expected);

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::symlink;
            let full_target = assembly.join("cubin-enospc.plain");
            symlink("/dev/full", &full_target).unwrap();
            let err = materialize_span(&parts, &span, &assembly, "cubin-enospc.plain")
                .expect_err("flush to /dev/full must fail with ENOSPC");
            assert!(
                err.downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.raw_os_error() == Some(libc::ENOSPC)),
                "expected ENOSPC, got: {err}"
            );
            assert!(
                fs::symlink_metadata(&full_target).is_err(),
                "materialize_span leaked staged path after flush ENOSPC"
            );
        }
    }

    #[test]
    fn uncached_mixed_stable_and_tuned_groups_do_not_overwrite_each_other() {
        let base = tempfile::tempdir().unwrap();
        let sources = base.path().join("sources");
        let destination = base.path().join("out");
        fs::create_dir_all(&sources).unwrap();

        let mut rank = staged_rank(&sources);
        let stable_bytes = vec![0xaa; 32];
        let tuned_bytes = vec![0xbb; 32];
        let mut combined = Vec::with_capacity(64);
        combined.extend_from_slice(&stable_bytes);
        combined.extend_from_slice(&tuned_bytes);
        fs::write(sources.join("storage-0.bin"), &combined).unwrap();
        let weight_offset = rank.index.ranks[0].resources["storage-0.bin"].offset;
        rank.weight_payload = Some(WeightPayloadSources {
            groups: vec![
                super::super::WeightPayloadGroup {
                    name: "layer-000".into(),
                    storage: "stable".into(),
                    spans: vec![super::super::WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: weight_offset,
                        nbytes: 32,
                    }],
                    payload_id: Vec::new(),
                    nbytes: 0,
                },
                super::super::WeightPayloadGroup {
                    name: "layer-000:tuned".into(),
                    storage: "tuned".into(),
                    spans: vec![super::super::WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 32,
                        source_offset: weight_offset + 32,
                        nbytes: 32,
                    }],
                    payload_id: Vec::new(),
                    nbytes: 0,
                },
            ],
            initial_state: super::super::WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "initial-state".into(),
                ..Default::default()
            },
            views: Vec::new(),
            cached: Vec::new(),
            engram: None,
            ..Default::default()
        });

        publish_payload(
            &destination,
            &[rank],
            vec![],
            None,
            &publisher(),
            None,
            false,
            "directory",
        )
        .unwrap();

        let stable_container = helios_core::core::container::Container::open(
            &destination.join("weights/layer-000.safetensors"),
        )
        .unwrap();
        let stable_slice = stable_container
            .tensor(helios_core::core::container::COMPANION_TENSOR)
            .unwrap();
        let mut actual_stable = vec![0u8; 32];
        stable_slice.read_at(0, &mut actual_stable).unwrap();
        assert_eq!(actual_stable, stable_bytes);

        let tuned_container = helios_core::core::container::Container::open(
            &destination.join("weights/tuned/gb202-tp1/rank-0/layer-000.safetensors"),
        )
        .unwrap();
        let tuned_slice = tuned_container
            .tensor(helios_core::core::container::COMPANION_TENSOR)
            .unwrap();
        let mut actual_tuned = vec![0u8; 32];
        tuned_slice.read_at(0, &mut actual_tuned).unwrap();
        assert_eq!(actual_tuned, tuned_bytes);
    }

    #[test]
    fn external_extents_fd_preflight_cache_dedup_and_weight_reuse_open_source() -> Result<()> {
        use helios_core::core::{PayloadId, cache::Root};

        let directory = tempfile::tempdir()?;
        let root = Root::open(directory.path().join("cache"))?;
        let stages = directory.path().join("stages");
        fs::create_dir_all(&stages)?;

        let dir_path = stages.join("experts.dir");
        let seg0_path = stages.join("experts-0.seg");
        let seg1_path = stages.join("experts-1.seg");
        let mut dir_bytes = Vec::with_capacity(48);
        for seg_idx in 0u32..2 {
            dir_bytes.extend_from_slice(&seg_idx.to_le_bytes());
            dir_bytes.extend_from_slice(&0u32.to_le_bytes());
            dir_bytes.extend_from_slice(&0u64.to_le_bytes());
            dir_bytes.extend_from_slice(&4096u64.to_le_bytes());
        }
        let seg0_bytes = vec![0xA1u8; 4096];
        let seg1_bytes = vec![0xB2u8; 4096];
        fs::write(&dir_path, &dir_bytes)?;
        fs::write(&seg0_path, &seg0_bytes)?;
        fs::write(&seg1_path, &seg1_bytes)?;
        let dir_id = PayloadId::of(&dir_bytes);
        let seg0_id = PayloadId::of(&seg0_bytes);
        let seg1_id = PayloadId::of(&seg1_bytes);

        let bare = staged_rank(&stages);
        let mut with_extents = staged_rank(&stages);
        with_extents.external_extents = vec![super::super::ExternalExtentInput {
            channel: "experts".into(),
            directory: dir_path.clone(),
            segments: vec![seg0_path.clone(), seg1_path.clone()],
            segment_names: vec![],
        }];

        // 1. FD preflight accounts for directory + 2 segments (3 cached leases or 3 pinned FDs).
        let (bare_req_cached, bare_leases_cached, bare_uncached_cached) =
            estimated_export_fds(std::slice::from_ref(&bare), 0, true);
        let (ext_req_cached, ext_leases_cached, ext_uncached_cached) =
            estimated_export_fds(std::slice::from_ref(&with_extents), 0, true);
        assert_eq!(ext_leases_cached, bare_leases_cached + 3);
        assert_eq!(ext_uncached_cached, bare_uncached_cached);
        assert_eq!(ext_req_cached, bare_req_cached + 6);

        let (bare_req_uncached, bare_leases_uncached, bare_uncached_uncached) =
            estimated_export_fds(std::slice::from_ref(&bare), 0, false);
        let (ext_req_uncached, ext_leases_uncached, ext_uncached_uncached) =
            estimated_export_fds(std::slice::from_ref(&with_extents), 0, false);
        assert_eq!(ext_leases_uncached, bare_leases_uncached);
        assert_eq!(ext_uncached_uncached, bare_uncached_uncached + 3);
        assert_eq!(ext_req_uncached, bare_req_uncached + 3);

        // 2. Publish a core whose only Weights payloads are external_extents (allocations use InitialState).
        publish_payload(
            Path::new(""),
            std::slice::from_ref(&with_extents),
            vec![],
            None,
            &publisher(),
            Some(root.path().to_path_buf()),
            false,
            "directory",
        )?;

        // 3. Re-planning against the populated cache deduplicates external_extents via cache leases.
        let replan_staging = directory.path().join("replan-stage");
        fs::create_dir_all(&replan_staging)?;
        let mut leases = LeaseMap::new();
        let plan = rank_plan(
            &with_extents,
            0,
            1,
            &[],
            &replan_staging,
            "sm120-tp1",
            Some(&root),
            &mut leases,
        )?;
        assert!(leases.contains_key(&dir_id));
        assert!(leases.contains_key(&seg0_id));
        assert!(leases.contains_key(&seg1_id));
        for id in [dir_id, seg0_id, seg1_id] {
            let payload = plan
                .payloads
                .iter()
                .find(|payload| payload.id == id)
                .expect("external extent payload in rank plan");
            // Cached payload slice starts past the 4 KiB safetensors header, not at raw offset 0.
            assert_eq!(
                payload.source.as_slice().unwrap().offset(),
                helios_core::core::container::ALIGNMENT
            );
        }

        // 4. `--reuse-weights` `open_source` recognizes external_extents weight payloads and fails if one is missing.
        let signer = publisher();
        let profiles = serde_json::json!([{
            "namespace": signer.namespace,
            "name": "fixture",
            "public_key": signer.public_key(),
            "development": false
        }])
        .to_string();
        assert!(super::super::weight_reuse::open_source(root.path(), "model", &profiles).is_ok());

        let seg1_blob = root.path().join("blobs").join(format!("{seg1_id}.safetensors"));
        fs::remove_file(&seg1_blob)?;
        let err = super::super::weight_reuse::open_source(root.path(), "model", &profiles)
            .err()
            .expect("missing cached external_extents blob must fail open_source")
            .to_string();
        assert!(err.contains("missing cached payload"), "{err}");
        Ok(())
    }
}

#[cfg(test)]
mod packing_metadata_tests {
    use super::super::{
        WeightPayloadPiece, WeightPayloadSource, WeightPayloadView,
        weight_payload::WeightPackingParameters,
    };

    #[test]
    fn prepared_provenance_carries_declared_byte_pieces_only() {
        let legacy = WeightPayloadSource {
            tensor: "model.embed.weight".into(),
            ranges: vec![(0, 8)],
            concatenation_axis: Some(0),
            pieces: vec![],
            piece_encoding: String::new(),
        };
        let view = WeightPayloadView {
            name: "embed".into(),
            group: "embedding".into(),
            storage: "stable".into(),
            sources: vec![legacy],
            packing: String::new(),
            packing_parameters: None,
            statistics_domain: String::new(),
        };
        let (sources, _, _) = super::prepared_provenance(&view);
        assert!(sources[0].pieces.is_empty());
        assert_eq!(sources[0].ranges[0].begin, 0);
        assert_eq!(sources[0].ranges[0].end, 8);

        let mapped = WeightPayloadView {
            sources: vec![WeightPayloadSource {
                tensor: "model.experts.0.up_proj.weight_scale".into(),
                ranges: vec![(0, 2304), (0, 8), (0, 74)],
                concatenation_axis: Some(0),
                piece_encoding: "w4a16_mma_k16_n64_v1".into(),
                pieces: vec![WeightPayloadPiece {
                    source_offset: 0,
                    destination_offset: 0,
                    contiguous_bytes: 4,
                    extents: vec![9, 4, 32, 112],
                    source_strides: vec![57344, 14336, 448, 4],
                    destination_strides: vec![57344, 4, 16, 512],
                }],
            }],
            ..view
        };
        let (sources, _, _) = super::prepared_provenance(&mapped);
        assert_eq!(sources[0].pieces.len(), 1);
        assert_eq!(sources[0].pieces[0].contiguous_bytes, 4);
        assert_eq!(
            sources[0].pieces[0].destination_strides,
            vec![57344, 4, 16, 512]
        );
        assert_eq!(sources[0].ranges.len(), 3);
        assert_eq!(sources[0].piece_encoding, "w4a16_mma_k16_n64_v1");
    }

    #[test]
    fn signed_packing_parameters_carry_only_declared_geometry() {
        let declared = WeightPayloadView {
            name: "layers.0.experts".into(),
            group: "layer-0".into(),
            storage: "stable".into(),
            sources: vec![],
            packing: "nvfp4".into(),
            packing_parameters: Some(WeightPackingParameters {
                format: "nvfp4".into(),
                group_size: 16,
                ..Default::default()
            }),
            statistics_domain: "tensor".into(),
        };
        let (_, packing, domain) = super::prepared_provenance(&declared);
        let packing = packing.expect("declared parameters must reach the signed view");
        assert_eq!(packing.format, "nvfp4");
        assert_eq!(packing.group_size, 16);
        // Nothing is inferred from the format name.
        assert_eq!(packing.block_size, 0);
        assert_eq!(packing.scale_atom_rows, 0);
        assert_eq!(packing.tile_order, 0);
        assert_eq!(packing.row_rotation, 0);
        assert_eq!(packing.locality_tile, 0);
        assert_eq!(domain, "tensor");

        // A producer that only knows a format stays format-only.
        let plain = WeightPayloadView {
            packing_parameters: None,
            ..declared
        };
        let (_, packing, _) = super::prepared_provenance(&plain);
        let packing = packing.expect("format-only packing is preserved");
        assert_eq!(packing.format, "nvfp4");
        assert_eq!(packing.group_size, 0);

        // No packing at all stays absent.
        let absent = WeightPayloadView {
            packing: String::new(),
            packing_parameters: None,
            ..plain
        };
        let (_, packing, _) = super::prepared_provenance(&absent);
        assert!(packing.is_none());
    }
}

#[cfg(test)]
mod lcm_pipeline_tests {
    use super::*;
    use super::super::protection::Publisher as ExportPublisher;

    fn publisher() -> ExportPublisher {
        ExportPublisher::from_seed(
            &[9u8; 32],
            "t".into(),
            "https://huggingface.co/t/model".into(),
            false,
            None,
        )
        .unwrap()
    }

    fn staged_rank(root: &Path) -> RankOutput {
        let weight = vec![0x11u8; 64];
        let cubin = b"cubin-bytes".to_vec();
        let graph = b"graph-bytes".to_vec();
        for (name, bytes) in [
            ("storage-0.bin", &weight),
            ("cubin.bin", &cubin),
            ("graph.bin", &graph),
        ] {
            fs::write(root.join(name), bytes).unwrap();
        }
        let mut bundle = wire::BundleIndex {
            architecture: vec![12, 0],
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: weight.len() as u64,
                alignment: 256,
                file: Some("storage-0.bin".into()),
                data_spans: vec![wire::Span {
                    offset: 0,
                    nbytes: weight.len() as u64,
                    filename: String::new(),
                }],
                address: Some(0x10000),
                ..Default::default()
            }],
            modules: vec![wire::Module {
                name: "kernel".into(),
                file: "cubin.bin".into(),
                globals: vec![],
            }],
            functions: vec![wire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                ..Default::default()
            }],
            graphs: vec![wire::GraphIndex {
                name: "decode".into(),
                resource: "graph.bin".into(),
                node_count: 1,
                functions: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        };
        bundle.resources.insert(
            "storage-0.bin".into(),
            wire::Span {
                offset: 0,
                nbytes: weight.len() as u64,
                filename: String::new(),
            },
        );
        bundle.resources.insert(
            "cubin.bin".into(),
            wire::Span {
                offset: weight.len() as u64,
                nbytes: cubin.len() as u64,
                filename: String::new(),
            },
        );
        bundle.resources.insert(
            "graph.bin".into(),
            wire::Span {
                offset: (weight.len() + cubin.len()) as u64,
                nbytes: graph.len() as u64,
                filename: String::new(),
            },
        );
        RankOutput {
            index: wire::ModelIndex {
                version: 4,
                ranks: vec![bundle],
                contract: Some(wire::ServingContract {
                    model_id: "t/model".into(),
                    identity: "t/model".into(),
                    max_sequence_tokens: 8,
                    prefill_chunk_size: 1,
                    pages: 1,
                    state_rows: 1,
                    page_tokens: 1,
                    model_contract: Some(wire::ModelContract {
                        vocabulary: 8,
                        graphs: vec![wire::GraphContract {
                            graph: "decode".into(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                ..Default::default()
            },
            payload: vec![
                FilePart {
                    offset: 0,
                    source: FileSource {
                        path: root.join("storage-0.bin"),
                        offset: 0,
                        nbytes: weight.len() as u64,
                    },
                },
                FilePart {
                    offset: weight.len() as u64,
                    source: FileSource {
                        path: root.join("cubin.bin"),
                        offset: 0,
                        nbytes: cubin.len() as u64,
                    },
                },
                FilePart {
                    offset: (weight.len() + cubin.len()) as u64,
                    source: FileSource {
                        path: root.join("graph.bin"),
                        offset: 0,
                        nbytes: graph.len() as u64,
                    },
                },
            ],
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: Some(root.to_path_buf()),
            weight_payload: None,
            hardware: Some("sm120".into()),
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            payload_leases: Default::default(),
        }
    }

    #[test]
    fn capture_to_core_to_lcm_assembly_pipeline_deduplicates_named_extents_and_reconstructs_all_regions()
    -> Result<()> {
        use helios_core::core::{
            PayloadId, container, protection, reader::Metadata, schema, schema::wire as pwire,
        };
        use helios_core::runtime_core::Publisher as RuntimePublisher;

        let dir = tempfile::tempdir()?;
        let atom_dir = dir.path().join("atoms");
        let slab_path = dir.path().join("slab.bin");
        let flag_path = dir.path().join("flag.bin");
        let ext_dir_path = dir.path().join("experts.dir");

        // 4 KiB-aligned segment shared between resident strided_initializer and offload external_extents.
        let mut slab_bytes = vec![0u8; 4096];
        for (i, b) in slab_bytes.iter_mut().enumerate() {
            *b = ((i * 7 + 13) & 0xFF) as u8;
        }
        let flag_bytes = 1i32.to_le_bytes().to_vec();
        let ext_dir_bytes = vec![0u8; helios_core::async_transfer::EXTENT_ENTRY_BYTES * 2];
        fs::write(&slab_path, &slab_bytes)?;
        fs::write(&flag_path, &flag_bytes)?;
        fs::write(&ext_dir_path, &ext_dir_bytes)?;

        // Build deterministic 1024-byte allocation:
        // [0..64):    norm.weight (Stable, Replicated)
        // [64..128):  tuned.scale (Tuned, Replicated)
        // [128..192): proj.col2d  (Stable, Partitioned lcm_shards=2: 2 rows x 2 shards x 16B)
        // [192..256): residual initial_state (unclaimed)
        // [256..320): zero_ranges (excluded from initial_state)
        // [320..736): 3D strided initializer region on resident (2 outer x 3 inner x 32B, outer=256, inner=64)
        // [736..740): 4-byte flag region initialized by strided_initializer ("shared/repack-flag")
        // [740..1024): zero-padded tail in zero_ranges
        let mut alloc_bytes = vec![0u8; 1024];
        for i in 0..64usize {
            alloc_bytes[i] = (0x10 + i) as u8;
            alloc_bytes[64 + i] = (0x50 + i) as u8;
            alloc_bytes[128 + i] = (0x90 + i) as u8;
            alloc_bytes[192 + i] = (0xC0 + i) as u8;
        }
        // Populate non-zero sentinel bytes inside zero_ranges so we verify they are excluded and stay zero.
        alloc_bytes[256..320].fill(0xEE);
        // Populate covered region bytes that must be excluded by 3D strided initializer on resident.
        alloc_bytes[320..736].fill(0xDD);
        alloc_bytes[736..740].fill(0xCC);

        let build_child = |stage_name: &str, deployment_id: &str, resident: bool| -> Result<RankOutput> {
            let stage = dir.path().join(stage_name);
            fs::create_dir_all(&stage)?;
            let storage_path = stage.join("storage-0.bin");
            let cubin_path = stage.join("cubin.bin");
            let graph_path = stage.join("graph.bin");
            fs::write(&storage_path, &alloc_bytes)?;
            fs::write(&cubin_path, b"cubin-bytes")?;
            fs::write(&graph_path, b"graph-bytes")?;

            let mut bundle = wire::BundleIndex {
                architecture: vec![12, 0],
                context: Some(Default::default()),
                allocations: vec![
                    wire::Allocation {
                        name: "device-0".into(),
                        nbytes: 1024,
                        alignment: 256,
                        file: Some("storage-0.bin".into()),
                        data_spans: vec![wire::Span {
                            offset: 0,
                            nbytes: 1024,
                            filename: String::new(),
                        }],
                        address: Some(0x10000),
                        ..Default::default()
                    },
                    wire::Allocation {
                        name: "zero-scratch".into(),
                        nbytes: 256,
                        alignment: 256,
                        address: Some(0x20000),
                        ..Default::default()
                    },
                ],
                modules: vec![wire::Module {
                    name: "kernel".into(),
                    file: "cubin.bin".into(),
                    globals: vec![],
                }],
                functions: vec![wire::Function {
                    module: "kernel".into(),
                    symbol: "decode".into(),
                    ..Default::default()
                }],
                graphs: vec![wire::GraphIndex {
                    name: "decode".into(),
                    resource: "graph.bin".into(),
                    node_count: 1,
                    functions: vec![0],
                    ..Default::default()
                }],
                ..Default::default()
            };
            bundle.resources.insert(
                "storage-0.bin".into(),
                wire::Span {
                    offset: 0,
                    nbytes: 1024,
                    filename: String::new(),
                },
            );
            bundle.resources.insert(
                "cubin.bin".into(),
                wire::Span {
                    offset: 1024,
                    nbytes: 11,
                    filename: String::new(),
                },
            );
            bundle.resources.insert(
                "graph.bin".into(),
                wire::Span {
                    offset: 1035,
                    nbytes: 11,
                    filename: String::new(),
                },
            );
            let mut index = wire::ModelIndex {
                version: 4,
                ranks: vec![bundle],
                contract: Some(wire::ServingContract {
                    model_id: "t/model".into(),
                    identity: "t/model".into(),
                    max_sequence_tokens: 8,
                    prefill_chunk_size: 1,
                    pages: 1,
                    state_rows: 1,
                    page_tokens: 1,
                    model_contract: Some(wire::ModelContract {
                        vocabulary: 8,
                        graphs: vec![wire::GraphContract {
                            graph: "decode".into(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                ..Default::default()
            };
            if !resident {
                index.ranks[0].execution = Some(wire::Execution {
                    async_transfers: vec![wire::AsyncTransfer {
                        name: "experts".into(),
                        alignment: 4096,
                        ..Default::default()
                    }],
                    ..Default::default()
                });
            }

            let allocations = vec![
                super::super::Allocation {
                    name: "device-0".into(),
                    address: 0x10000,
                    nbytes: 1024,
                    alignment: 256,
                    initialize: "snapshot".into(),
                    relocations: vec![],
                    preserve_address: false,
                    memory: "device".into(),
                    snapshot_spans: None,
                    sizing: None,
                },
                super::super::Allocation {
                    name: "zero-scratch".into(),
                    address: 0x20000,
                    nbytes: 256,
                    alignment: 256,
                    initialize: "zero".into(),
                    relocations: vec![],
                    preserve_address: false,
                    memory: "device".into(),
                    snapshot_spans: None,
                    sizing: None,
                },
            ];
            let mut views = vec![
                serde_json::json!({
                    "name": "norm.weight",
                    "group": "layer-0",
                    "storage": "stable",
                    "partition": {"kind": "replicated"},
                    "element_bytes": 1,
                    "shape": [64],
                    "stride": [1],
                    "address": 0x10000
                }),
                serde_json::json!({
                    "name": "tuned.scale",
                    "group": "layer-0",
                    "storage": "tuned",
                    "partition": {"kind": "replicated"},
                    "element_bytes": 1,
                    "shape": [64],
                    "stride": [1],
                    "address": 0x10040
                }),
                serde_json::json!({
                    "name": "proj.col2d",
                    "group": "layer-0",
                    "storage": "stable",
                    "partition": {
                        "kind": "partitioned",
                        "lcm_shards": 2,
                        "parts": [
                            {"shard_index": 0, "byte_offset": 0, "outer_rows": 2, "outer_stride_bytes": 32, "atom_row_bytes": 16},
                            {"shard_index": 1, "byte_offset": 16, "outer_rows": 2, "outer_stride_bytes": 32, "atom_row_bytes": 16}
                        ]
                    },
                    "element_bytes": 1,
                    "shape": [2, 32],
                    "stride": [32, 1],
                    "address": 0x10080
                }),
            ];
            if resident {
                // View wholly covered by the 3D strided initializer must be excluded automatically.
                views.push(serde_json::json!({
                    "name": "slab.covered",
                    "group": "layer-1",
                    "storage": "stable",
                    "partition": {"kind": "opaque"},
                    "element_bytes": 1,
                    "shape": [416],
                    "stride": [1],
                    "address": 0x10000 + 320
                }));
            }

            let strided_inputs = if resident {
                vec![
                    super::super::StridedInitializerInput {
                        source_path: slab_path.clone(),
                        source_offset: 0,
                        record_stride: 128,
                        record_count: 2,
                        fields: vec![super::super::StridedFieldInput {
                            address: 0x10000 + 320,
                            destination_stride: 256,
                            source_offset: 0,
                            nbytes: 32,
                            inner_count: 3,
                            inner_source_stride: 32,
                            inner_destination_stride: 64,
                        }],
                        payload_name: Some("shard-00/extents-experts-seg-000".into()),
                    },
                    super::super::StridedInitializerInput {
                        source_path: flag_path.clone(),
                        source_offset: 0,
                        record_stride: 4,
                        record_count: 1,
                        fields: vec![super::super::StridedFieldInput {
                            address: 0x10000 + 736,
                            destination_stride: 4,
                            source_offset: 0,
                            nbytes: 4,
                            inner_count: 0,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        }],
                        payload_name: Some("shared/repack-flag".into()),
                    },
                ]
            } else {
                vec![]
            };
            let resolved_strided = if resident {
                vec![
                    super::super::ResolvedStridedInitializer {
                        source_path: slab_path.clone(),
                        source_offset: 0,
                        record_stride: 128,
                        record_count: 2,
                        fields: vec![super::super::ResolvedStridedField {
                            allocation: "device-0".into(),
                            destination_offset: 320,
                            destination_stride: 256,
                            source_offset: 0,
                            nbytes: 32,
                            inner_count: 3,
                            inner_source_stride: 32,
                            inner_destination_stride: 64,
                        }],
                        payload_name: Some("shard-00/extents-experts-seg-000".into()),
                    },
                    super::super::ResolvedStridedInitializer {
                        source_path: flag_path.clone(),
                        source_offset: 0,
                        record_stride: 4,
                        record_count: 1,
                        fields: vec![super::super::ResolvedStridedField {
                            allocation: "device-0".into(),
                            destination_offset: 736,
                            destination_stride: 4,
                            source_offset: 0,
                            nbytes: 4,
                            inner_count: 0,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        }],
                        payload_name: Some("shared/repack-flag".into()),
                    },
                ]
            } else {
                vec![]
            };
            let external_extents = if !resident {
                vec![super::super::ExternalExtentInput {
                    channel: "experts".into(),
                    directory: ext_dir_path.clone(),
                    segments: vec![slab_path.clone()],
                    segment_names: vec!["shard-00/extents-experts-seg-000".into()],
                }]
            } else {
                vec![]
            };

            let mut zero_ranges = vec![(0x10000 + 256, 64), (0x10000 + 740, 284)];
            if !resident {
                zero_ranges.push((0x10000 + 320, 420));
            }
            let capture_req = super::super::CaptureRequest {
                path: stage.join("rank.sources"),
                cupti_path: None,
                context: 0,
                rank: 0,
                world_size: 1,
                local_ranks: None,
                publisher: None,
                granularity: 256,
                peer_addresses: vec![],
                peer_mappings: vec![],
                graphs: vec![],
                allocations: allocations.clone(),
                discover_allocations: false,
                kernels: vec![],
                modules: BTreeMap::new(),
                reservations: vec![],
                events: BTreeMap::new(),
                numeric: vec![],
                inactive: vec![],
                roots: vec![],
                parameter_layouts: BTreeMap::new(),
                zero_ranges,
                device_address_floor: 0,
                device_identity: super::super::DeviceIdentity::None,
                execution: None,
                external_extents: external_extents.clone(),
                strided_initializers: strided_inputs,
                deployment_id: Some(deployment_id.into()),
                server: None,
                transports: vec![],
                rebuild_weights: None,
                weight_payload: Some(serde_json::json!({"version": 1, "views": views})),
                core_data: None,
                options: super::super::ExportOptions {
                    cache: None,
                    no_weights: false,
                    remote_cache: false,
                    reuse_weights: None,
                    lcm_atom_dir: Some(atom_dir.clone()),
                    lcm_shards: Some(2),
                },
                sources: true,
            };
            let mut rank = RankOutput {
                index,
                payload: vec![
                    FilePart {
                        offset: 0,
                        source: FileSource {
                            path: storage_path,
                            offset: 0,
                            nbytes: 1024,
                        },
                    },
                    FilePart {
                        offset: 1024,
                        source: FileSource {
                            path: cubin_path,
                            offset: 0,
                            nbytes: 11,
                        },
                    },
                    FilePart {
                        offset: 1035,
                        source: FileSource {
                            path: graph_path,
                            offset: 0,
                            nbytes: 11,
                        },
                    },
                ],
                allocations,
                module_globals: vec![],
                external: vec![],
                staging: Some(stage),
                weight_payload: None,
                hardware: Some("sm120".into()),
                external_extents,
                strided_initializers: resolved_strided,
                deployment_id: Some(deployment_id.into()),
                payload_leases: Default::default(),
            };
            let resolved_weights =
                super::super::capture::resolve_staged_weight_payload(&capture_req, &mut rank)?;
            rank.weight_payload = resolved_weights;
            Ok(rank)
        };

        let res_rank = build_child("stage-res", "sm120-tp1-res", true)?;
        let off_rank = build_child("stage-off", "sm120-tp1-off", false)?;

        // Confirm `slab.covered` was excluded from LCM atoms while `tuned.scale` kept `tuned` storage.
        let res_atoms = &res_rank.weight_payload.as_ref().unwrap().lcm_atoms;
        assert!(res_atoms.iter().all(|a| a.view_name != "slab.covered"));
        assert!(
            res_atoms
                .iter()
                .any(|a| a.view_name == "tuned.scale" && a.storage == "tuned")
        );

        let signer = publisher();
        let pub_info = RuntimePublisher {
            name: signer.namespace.clone(),
            namespace: signer.namespace.clone(),
            public_key: signer.public_key().try_into().unwrap(),
            development: signer.development,
        };
        let child_res = dir.path().join("child-res");
        let child_off = dir.path().join("child-off");
        publish_payload(
            &child_res,
            std::slice::from_ref(&res_rank),
            vec![],
            None,
            &signer,
            None,
            false,
            "directory",
        )?;
        publish_payload(
            &child_off,
            std::slice::from_ref(&off_rank),
            vec![],
            None,
            &signer,
            None,
            false,
            "directory",
        )?;

        // Child exports with `cache=None` write sidecars and hardlink atom blobs directly.
        assert!(child_res.join("lcm-atoms-rank-0.json").is_file());
        assert!(child_off.join("lcm-atoms-rank-0.json").is_file());
        assert!(child_res.join("weights/shard-00/extents-experts-seg-000.safetensors").is_file());
        assert!(child_off.join("weights/shard-00/extents-experts-seg-000.safetensors").is_file());
        assert!(child_res.join("weights/shared/repack-flag.safetensors").is_file());

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            for atom in res_atoms {
                let blob = atom_dir
                    .join("blobs")
                    .join(format!("{}.safetensors", atom.payload_id_hex));
                let child_atom = child_res
                    .join("weights/atoms/rank-0")
                    .join(format!("{}.safetensors", atom.payload_id_hex));
                assert_eq!(fs::metadata(&blob)?.ino(), fs::metadata(&child_atom)?.ino());
            }
        }

        // Verify unique PayloadDescriptors inside RankBody.payloads.
        let child_meta = Metadata::open(&child_res)?;
        let child_verified = protection::verify_metadata(
            &child_meta,
            std::slice::from_ref(&pub_info),
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )?;
        let rank_ids: Vec<&[u8]> = child_verified.ranks()[0]
            .payloads
            .iter()
            .map(|d| d.id.as_slice())
            .collect();
        let unique_rank_ids: BTreeSet<&[u8]> = rank_ids.iter().copied().collect();
        assert_eq!(rank_ids.len(), unique_rank_ids.len());
        assert!(child_verified.ranks()[0].initializers.iter().any(|init| {
            init.destination_offset == 64
                && init.source.as_ref().map(|u| u.role) == Some(pwire::PayloadRole::TunedWeights as i32)
        }));

        // Assemble both child cores and verify resident strided_initializer + offload external_extents
        // deduplicate onto ONE single `weights/shard-00/extents-experts-seg-000.safetensors` companion
        // and share one inode across atom_dir/blobs, both child exports, and the assembled core.
        let assembled = dir.path().join("assembled");
        let report = super::super::lcm_atoms::assemble_lcm_deployments(
            &super::super::lcm_atoms::LcmAssembleRequest {
                sources: &[child_res.clone(), child_off.clone()],
                output: &assembled,
                publishers: std::slice::from_ref(&pub_info),
                accepted: &signer.namespace,
                target_accepted: &signer.namespace,
                key: signer.signing_key(),
                fail_on_divergence: true,
            },
        )?;
        assert_eq!(report.deployments, 2);
        assert!(report.divergences.is_empty());

        let meta = Metadata::open(&assembled)?;
        let slab_id = PayloadId::of(&slab_bytes);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let blob_slab = atom_dir
                .join("blobs")
                .join(format!("{}.safetensors", slab_id.to_hex()));
            let res_slab = child_res.join("weights/shard-00/extents-experts-seg-000.safetensors");
            let off_slab = child_off.join("weights/shard-00/extents-experts-seg-000.safetensors");
            let asm_slab = assembled.join("weights/shard-00/extents-experts-seg-000.safetensors");
            let ino = fs::metadata(&blob_slab)?.ino();
            assert_eq!(fs::metadata(&res_slab)?.ino(), ino);
            assert_eq!(fs::metadata(&off_slab)?.ino(), ino);
            assert_eq!(fs::metadata(&asm_slab)?.ino(), ino);
        }
        let slab_locs: Vec<&pwire::PayloadLocation> = meta
            .locations
            .locations
            .iter()
            .filter(|l| l.payload_id == slab_id.as_bytes())
            .collect();
        assert_eq!(slab_locs.len(), 1);
        assert_eq!(
            slab_locs[0].file,
            "weights/shard-00/extents-experts-seg-000.safetensors"
        );
        assert!(
            meta.locations
                .locations
                .iter()
                .any(|l| l.file == "weights/shared/repack-flag.safetensors")
        );

        // Verify byte-exact reconstruction of `device-0` for both deployments.
        for dep_idx in 0..2 {
            let verified = protection::verify_metadata(
                &meta,
                std::slice::from_ref(&pub_info),
                protection::Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )?;
            let dep = verified.deployment().unwrap();
            let rank = &verified.ranks()[0];
            let mut out = vec![0u8; 1024];
            let mut locs = BTreeMap::new();
            for loc in &meta.locations.locations {
                locs.insert(loc.payload_id.clone(), loc);
            }
            let open_payload = |pid: &[u8]| -> container::Slice {
                let loc = locs[pid];
                let (_, file) = container::open_relative(&assembled, &loc.file).unwrap();
                container::Container::open_pinned(file)
                    .unwrap()
                    .tensor(&loc.tensor)
                    .unwrap()
            };
            for init in &rank.initializers {
                if init.allocation != "device-0" {
                    continue;
                }
                let s = init.source.as_ref().unwrap().slice.as_ref().unwrap();
                let dst = init.destination_offset as usize;
                open_payload(&s.payload_id)
                    .read_at(s.offset, &mut out[dst..dst + s.nbytes as usize])
                    .unwrap();
            }
            for strided in &rank.strided_initializers {
                let s = strided.source.as_ref().unwrap().slice.as_ref().unwrap();
                let slice = open_payload(&s.payload_id);
                for field in &strided.fields {
                    if field.allocation != "device-0" {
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
                            slice
                                .read_at(src, &mut out[dst..dst + field.nbytes as usize])
                                .unwrap();
                        }
                    }
                }
            }
            let mut expected = vec![0u8; 1024];
            expected[0..256].copy_from_slice(&alloc_bytes[0..256]);
            if dep.deployment_id == "sm120-tp1-res" {
                for o in 0..2usize {
                    for i in 0..3usize {
                        let src = o * 128 + i * 32;
                        let dst = 320 + o * 256 + i * 64;
                        expected[dst..dst + 32].copy_from_slice(&slab_bytes[src..src + 32]);
                    }
                }
                expected[736..740].copy_from_slice(&flag_bytes);
            }
            assert_eq!(out, expected, "deployment {}", dep.deployment_id);
        }
        Ok(())
    }

    #[test]
    fn lcm_atoms_2500_stress_publishes_and_assembles_with_o1_fds_and_no_cache_writes() -> Result<()> {
        use helios_core::core::{
            PayloadId, container, protection, reader::Metadata,
        };
        use helios_core::runtime_core::Publisher as RuntimePublisher;

        const ATOM_COUNT: usize = 2_500;
        const ATOM_BYTES: usize = 32;
        let total_bytes = (ATOM_COUNT * ATOM_BYTES) as u64;

        let dir = tempfile::tempdir()?;
        let atom_dir = dir.path().join("atoms");
        let stage = dir.path().join("stage");
        fs::create_dir_all(&stage)?;

        // Build 2,500 distinct 32-byte replicated views inside one allocation.
        let mut raw = vec![0u8; ATOM_COUNT * ATOM_BYTES];
        let mut views = Vec::with_capacity(ATOM_COUNT);
        for i in 0..ATOM_COUNT {
            let off = i * ATOM_BYTES;
            raw[off..off + 8].copy_from_slice(&(i as u64).to_le_bytes());
            raw[off + 8..off + 16].copy_from_slice(&((i as u64) ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
            raw[off + 16..off + 24].copy_from_slice(&((i as u64).wrapping_mul(31)).to_le_bytes());
            raw[off + 24..off + 32].copy_from_slice(&((i as u64).wrapping_add(99)).to_le_bytes());
            views.push(super::super::weight_payload::WeightViewInput {
                name: format!("layer.atom_{i:04}"),
                group: format!("layer-{:02}", i / 100),
                storage: super::super::weight_payload::StorageClass::Stable,
                alias_of: None,
                sources: vec![],
                packing: "uint8".into(),
                packing_parameters: None,
                statistics_domain: String::new(),
                partition: Some(super::super::weight_payload::PartitionSpec::Replicated),
                element_bytes: 1,
                shape: vec![ATOM_BYTES as u64],
                stride: vec![1],
                address: 0x10000 + off as u64,
            });
        }
        let allocs = vec![super::super::weight_payload::WeightAllocationInput {
            name: "device-0".into(),
            address: 0x10000,
            nbytes: total_bytes,
        }];
        let retained = BTreeSet::from(["device-0"]);
        let atoms = super::super::lcm_atoms::extract_atoms(
            &atom_dir,
            &views,
            &allocs,
            &retained,
            &mut |_, off, dst| {
                dst.copy_from_slice(&raw[off as usize..off as usize + dst.len()]);
                Ok(())
            },
        )?;
        assert_eq!(atoms.len(), ATOM_COUNT);
        let distinct_ids: BTreeSet<&str> = atoms.iter().map(|a| a.payload_id_hex.as_str()).collect();
        assert_eq!(distinct_ids.len(), ATOM_COUNT);

        let mut bare = staged_rank(&stage);
        bare.index.ranks[0].allocations[0].nbytes = total_bytes;
        bare.index.ranks[0].allocations[0].data_spans[0].nbytes = total_bytes;
        bare.hardware = Some("sm120".into());

        let mut with_atoms = bare.clone();
        with_atoms.weight_payload = Some(super::super::WeightPayloadSources {
            initial_state: super::super::WeightPayloadGroup {
                name: super::super::weight_payload::INITIAL_STATE_PAYLOAD.into(),
                storage: "state".into(),
                ..Default::default()
            },
            lcm_atom_dir: Some(atom_dir.clone()),
            lcm_atoms: atoms.clone(),
            ..Default::default()
        });

        // FD preflight must count 2,500 lazy path-backed atoms as O(1) (at most 1 extra FD).
        let (bare_req, _, bare_uncached) = estimated_export_fds(std::slice::from_ref(&bare), 0, false);
        let (atom_req, _, atom_uncached) =
            estimated_export_fds(std::slice::from_ref(&with_atoms), 0, false);
        assert_eq!(atom_uncached, bare_uncached + 1);
        assert_eq!(atom_req, bare_req + 1);

        let signer = publisher();
        let child_dir = dir.path().join("child-2500");
        publish_payload_with_fd_limits(
            &child_dir,
            std::slice::from_ref(&with_atoms),
            vec![],
            None,
            &signer,
            None,
            false,
            "directory",
            Some(DescriptorLimits {
                open: 64,
                soft: Some(1024),
                hard: Some(4096),
            }),
        )?;

        let pub_info = RuntimePublisher {
            name: signer.namespace.clone(),
            namespace: signer.namespace.clone(),
            public_key: signer.public_key().try_into().unwrap(),
            development: signer.development,
        };
        // Verify every child atom companion sequentially (O(1) open FDs) and confirm
        // Linux hardlinking from `atom_dir/blobs/` into `child_dir/weights/atoms/rank-0/`.
        let child_meta = Metadata::open(&child_dir)?;
        let child_verified = protection::verify_metadata(
            &child_meta,
            std::slice::from_ref(&pub_info),
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )?;
        assert_eq!(child_verified.ranks()[0].initializers.len(), ATOM_COUNT);
        for loc in &child_meta.locations.locations {
            if loc.file.starts_with("weights/atoms/") {
                let id = PayloadId::from_bytes(loc.payload_id.as_slice().try_into()?);
                let (_, file) = container::open_relative(&child_dir, &loc.file)?;
                let slice = container::Container::open_pinned(file)?.tensor(&loc.tensor)?;
                assert_eq!(slice.digest()?, id);
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::fs::MetadataExt;
                    let blob = atom_dir.join("blobs").join(format!("{id}.safetensors"));
                    assert_eq!(
                        fs::metadata(&blob)?.ino(),
                        fs::metadata(child_dir.join(&loc.file))?.ino()
                    );
                }
            }
        }

        // Assemble all 2,500 atoms with O(1) open FDs and verify byte-exact reconstruction.
        let assembled = dir.path().join("assembled-2500");
        let report = super::super::lcm_atoms::assemble_lcm_deployments(
            &super::super::lcm_atoms::LcmAssembleRequest {
                sources: &[child_dir],
                output: &assembled,
                publishers: std::slice::from_ref(&pub_info),
                accepted: &signer.namespace,
                target_accepted: &signer.namespace,
                key: signer.signing_key(),
                fail_on_divergence: true,
            },
        )?;
        assert_eq!(report.deployments, 1);
        assert_eq!(report.shared_bytes, total_bytes);
        assert!(report.divergences.is_empty());

        let meta = Metadata::open(&assembled)?;
        let verified = protection::verify_metadata(
            &meta,
            std::slice::from_ref(&pub_info),
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )?;
        let required = helios_core::core::reader::required_payloads(&verified)?;
        meta.payloads(verified.catalog(), required.iter().map(Vec::as_slice))?
            .verify()?;
        let mut reconstructed = vec![0u8; raw.len()];
        let mut locs = BTreeMap::new();
        for loc in &meta.locations.locations {
            locs.insert(loc.payload_id.clone(), loc);
        }
        for init in &verified.ranks()[0].initializers {
            if init.allocation != "device-0" {
                continue;
            }
            let s = init.source.as_ref().unwrap().slice.as_ref().unwrap();
            let loc = locs[&s.payload_id];
            let (_, file) = container::open_relative(&assembled, &loc.file)?;
            let slice = container::Container::open_pinned(file)?.tensor(&loc.tensor)?;
            let dst = init.destination_offset as usize;
            slice.read_at(s.offset, &mut reconstructed[dst..dst + s.nbytes as usize])?;
        }
        assert_eq!(reconstructed, raw);
        let _ = PayloadId::of(&reconstructed);
        Ok(())
    }

    #[test]
    fn core_engram_with_atoms_deduplicates_multi_piece_plane_without_staging_copy() -> Result<()> {
        use helios_core::core::PayloadId;

        let dir = tempfile::tempdir()?;
        let p0 = dir.path().join("shard-0.bin");
        let p1 = dir.path().join("shard-1.bin");
        let b0: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        let b1: Vec<u8> = (17u8..=255).cycle().take(4096).collect();
        fs::write(&p0, &b0)?;
        fs::write(&p1, &b1)?;
        let mut combined = b0.clone();
        combined.extend_from_slice(&b1);
        let expected_id = PayloadId::of(&combined);

        let parts = vec![
            FilePart {
                offset: 0,
                source: FileSource {
                    path: p0,
                    offset: 0,
                    nbytes: b0.len() as u64,
                },
            },
            FilePart {
                offset: b0.len() as u64,
                source: FileSource {
                    path: p1,
                    offset: 0,
                    nbytes: b1.len() as u64,
                },
            },
        ];
        let engram = wire::Engram {
            token_map: vec![1, 2],
            pad_token_id: 0,
            compressed_vocabulary: 4,
            tables: vec![wire::EngramTable {
                layer: 1,
                rows: 4,
                embedding_width: 1024,
                scale_block: 0,
                encoding: helios_core::core::schema::wire::engram_table::Encoding::Bf16 as i32,
                weights: Some(wire::Span {
                    offset: 0,
                    nbytes: combined.len() as u64,
                    ..Default::default()
                }),
                scales: None,
                shards: vec![],
                ..Default::default()
            }],
        };
        let atom_dir = dir.path().join("atoms");
        let stage1 = dir.path().join("stage1");
        let stage2 = dir.path().join("stage2");
        fs::create_dir_all(&stage1)?;
        fs::create_dir_all(&stage2)?;

        let mut inst1 = Vec::new();
        let mut leases1 = BTreeMap::new();
        core_engram_with_atoms(
            &engram,
            &parts,
            &stage1,
            "sm120-tp1-offload",
            &mut inst1,
            None,
            &mut leases1,
            Some(&atom_dir),
        )?;
        assert_eq!(inst1.len(), 1);
        assert_eq!(inst1[0].id, expected_id);
        assert_eq!(fs::read_dir(&stage1)?.count(), 0);
        let blob_path = atom_dir
            .join("blobs")
            .join(format!("{}.safetensors", expected_id.to_hex()));
        assert!(blob_path.is_file());

        #[cfg(unix)]
        let ino_before = {
            use std::os::unix::fs::MetadataExt;
            fs::metadata(&blob_path)?.ino()
        };

        let mut inst2 = Vec::new();
        let mut leases2 = BTreeMap::new();
        core_engram_with_atoms(
            &engram,
            &parts,
            &stage2,
            "sm120-tp2-offload",
            &mut inst2,
            None,
            &mut leases2,
            Some(&atom_dir),
        )?;
        assert_eq!(inst2.len(), 1);
        assert_eq!(inst2[0].id, expected_id);
        assert_eq!(fs::read_dir(&stage2)?.count(), 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::metadata(&blob_path)?.ino(), ino_before);
        }
        let mut read_back = Vec::new();
        inst2[0].source.copy_to(&mut read_back)?;
        assert_eq!(read_back, combined);
        Ok(())
    }
}
