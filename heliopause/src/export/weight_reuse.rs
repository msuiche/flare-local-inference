/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reuse signed weight payloads with compatible declared preparation layouts.

use std::collections::{BTreeMap, BTreeSet};

use helios_core::core::{
    cache, protection, reader,
    schema::{RankPayloadUse, wire as pwire},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::{Deserialize, Serialize};

use super::{
    CaptureRequest, RankOutput, Result, WeightPayloadGroup, WeightPayloadSourceSpan,
    WeightPayloadSources, invalid, weight_payload,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Source {
    #[serde(with = "envelope_base64")]
    envelope: Vec<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    external_bodies: Vec<ExternalBodyEntry>,
    publishers: Vec<helios_core::runtime_core::Publisher>,
    #[serde(default)]
    preparation_manifest: Option<serde_json::Value>,
    #[serde(default)]
    rebuild_manifest: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExternalBodyEntry {
    sha256: String,
    #[serde(with = "envelope_base64")]
    bytes: Vec<u8>,
}

mod envelope_base64 {
    use base64::{Engine, display::Base64Display, engine::general_purpose::STANDARD};
    use serde::{Deserializer, Serializer, de};

    pub(super) fn serialize<S>(envelope: &[u8], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_str(&Base64Display::new(envelope, &STANDARD))
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct EnvelopeVisitor;

        impl de::Visitor<'_> for EnvelopeVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a base64-encoded signed weight envelope")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                STANDARD.decode(value).map_err(E::custom)
            }
        }

        deserializer.deserialize_str(EnvelopeVisitor)
    }
}

#[pyclass(module = "flare_heliopause")]
pub(crate) struct NativeWeightSource {
    pub(crate) source: Source,
    catalog: protection::VerifiedCore,
    // The entry's hardlinks retain all payloads without one open file per weight.
    _entry: cache::Entry,
}

#[pymethods]
impl NativeWeightSource {
    fn validate_preparation(
        &self,
        manifest: &str,
        world_size: usize,
        architecture: Vec<i32>,
    ) -> PyResult<()> {
        let check = || -> Result<()> {
            let expected = parse_preparation(&serde_json::from_str(manifest)?)?;
            Source::select_deployment(&self.catalog, &expected, world_size, &architecture)?;
            Ok(())
        };
        check().map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn metadata(&self) -> PyResult<String> {
        serde_json::to_string(&self.source)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyfunction]
fn export_reuse_weights(
    py: Python<'_>,
    cache: String,
    model: String,
    profiles: String,
) -> PyResult<NativeWeightSource> {
    py.detach(|| open_source(std::path::Path::new(&cache), &model, &profiles))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn open_source(
    cache: &std::path::Path,
    model: &str,
    profiles: &str,
) -> Result<NativeWeightSource> {
    let root = cache::Root::open(cache)?;
    let entry = root.resolve(&cache::model_key(&model)?)?.ok_or_else(|| {
        invalid(
            "--reuse-weights requires a cached default model version; export with weights first",
        )
    })?;
    let metadata = reader::Metadata::open(&root.primary(&entry)?)?;
    let publishers = super::conversion::payload_publishers(&profiles)?;
    let catalog = protection::verify_metadata(
        &metadata,
        &publishers,
        protection::Selection::Catalog,
    )?;
    if catalog.core().model_identity != model {
        return Err(invalid("cached weight source belongs to a different model"));
    }
    let mut payloads = BTreeSet::new();
    for deployment in 0..catalog.deployment_count() {
        let verified = protection::verify_metadata(
            &metadata,
            &publishers,
            protection::Selection::Deployment {
                deployment,
                rank: None,
            },
        )?;
        for rank in verified.ranks() {
            rank.try_visit_payload_uses(|use_| -> Result<()> {
                let source = match use_ {
                    RankPayloadUse::Initializer(_, source)
                    | RankPayloadUse::StridedInitializer(_, source)
                    | RankPayloadUse::ExternalExtentDirectory(_, source) => source,
                    RankPayloadUse::ExternalExtentSegment(_, source) => Some(source),
                    RankPayloadUse::ModuleGlobal(..) | RankPayloadUse::ExecutableResource(..) => {
                        return Ok(());
                    }
                };
                let Some(source) = source.filter(|source| is_weight(source.role)) else {
                    return Ok(());
                };
                let slice = source
                    .slice
                    .as_ref()
                    .ok_or_else(|| invalid("weight payload use has no slice"))?;
                if payloads.contains(&slice.payload_id) {
                    return Ok(());
                }
                let id = helios_core::core::PayloadId::from_bytes(
                    slice.payload_id.as_slice().try_into()?,
                );
                let object = root.payload(id)?.ok_or_else(|| {
                    invalid(format!("--reuse-weights is missing cached payload {id}"))
                })?;
                if object.length() != verified.catalog().length(&slice.payload_id)? {
                    return Err(invalid(format!(
                        "cached weight payload {id} has a different length"
                    )));
                }
                payloads.insert(slice.payload_id.clone());
                Ok(())
            })?;
        }
        if let Some(engram) = verified.deployment().and_then(|body| body.engram.as_ref()) {
            for source in engram_uses(engram) {
                let slice = source
                    .slice
                    .as_ref()
                    .ok_or_else(|| invalid("cached Engram plane has no slice"))?;
                let id = helios_core::core::PayloadId::from_bytes(
                    slice.payload_id.as_slice().try_into()?,
                );
                let object = root.payload(id)?.ok_or_else(|| {
                    invalid(format!(
                        "--reuse-weights is missing cached Engram payload {id}"
                    ))
                })?;
                if object.length() != verified.catalog().length(&slice.payload_id)? {
                    return Err(invalid("cached Engram payload has a different length"));
                }
                payloads.insert(slice.payload_id.clone());
            }
        }
    }
    if payloads.is_empty() {
        return Err(invalid(
            "--reuse-weights requires a cached model version containing weights",
        ));
    }
    let envelope_wire = protection::envelope(&metadata.envelope)?;
    let body_store = metadata.body_store();
    let mut external_bodies = Vec::new();
    for (sha256, stored_nbytes) in protection::external_body_refs(&envelope_wire)? {
        let bytes = body_store.read_body(&sha256, stored_nbytes)?;
        external_bodies.push(ExternalBodyEntry {
            sha256: helios_core::core::PayloadId::from_bytes(sha256).to_hex(),
            bytes,
        });
    }
    Ok(NativeWeightSource {
        catalog,
        source: Source {
            envelope: metadata.envelope,
            external_bodies,
            publishers,
            preparation_manifest: None,
            rebuild_manifest: None,
        },
        _entry: entry,
    })
}

fn is_weight(role: i32) -> bool {
    role == pwire::PayloadRole::Weights as i32 || role == pwire::PayloadRole::TunedWeights as i32
}

pub(crate) fn numeric_ranges(
    request: &CaptureRequest,
    allocations: &[super::Allocation],
) -> Result<Vec<(u64, u64)>> {
    if request.options.reuse_weights.is_none() {
        return Ok(Vec::new());
    }
    let declaration: weight_payload::WeightPayloadDeclaration = serde_json::from_value(
        request
            .weight_payload
            .clone()
            .ok_or_else(|| invalid("--reuse-weights requires semantic weight declarations"))?,
    )?;
    let owners = super::capture::weight_allocations(allocations);
    let addresses: BTreeMap<_, _> = owners
        .iter()
        .map(|owner| (owner.name.as_str(), owner.address))
        .collect();
    let catalog = weight_payload::extract(
        &declaration.into_request(owners.clone(), request.zero_ranges.clone()),
    )?;
    let mut ranges = Vec::new();
    for group in &catalog.groups {
        for span in &group.spans {
            let start = addresses[span.allocation.as_str()] + span.destination_offset;
            let end = start + span.nbytes;
            for &(numeric_start, numeric_end) in &request.numeric {
                let begin = start.max(numeric_start);
                let stop = end.min(numeric_end);
                if begin < stop {
                    ranges.push((begin, stop));
                }
            }
        }
    }
    Ok(super::reachability::merge_ranges(ranges))
}

fn parse_preparation(value: &serde_json::Value) -> Result<super::wire::PreparationManifest> {
    let manifest = super::binding::message("PreparationManifest", value)?;
    helios_core::runtime_core::validate_preparation_manifest(&manifest)?;
    Ok(manifest)
}

#[allow(deprecated)]
fn expected_preparation(source: &Source) -> Result<super::wire::PreparationManifest> {
    match (&source.preparation_manifest, &source.rebuild_manifest) {
        (Some(_), Some(_)) => Err(invalid(
            "--reuse-weights cannot specify both preparation_manifest and deprecated rebuild_manifest",
        )),
        (Some(value), None) => parse_preparation(value),
        (None, Some(value)) => {
            let legacy: super::wire::RebuildManifest =
                super::binding::message("RebuildManifest", value)?;
            Ok(helios_core::runtime_core::from_legacy_rebuild_manifest(
                &legacy,
            ))
        }
        (None, None) => Err(invalid(
            "--reuse-weights requires preparation input metadata",
        )),
    }
}

impl Source {
    pub(crate) fn engram(
        &self,
        request: &CaptureRequest,
        output: &RankOutput,
        data: &serde_json::Value,
    ) -> Result<pwire::Engram> {
        let verified = self.deployment(request, output)?;
        let previous = verified
            .deployment()
            .and_then(|body| body.engram.as_ref())
            .ok_or_else(|| invalid("--reuse-weights requires cached Engram embedding tables"))?;
        let mut metadata = data.clone();
        for table in metadata["tables"]
            .as_array_mut()
            .ok_or_else(|| invalid("Engram tables must be an array"))?
        {
            plane_lengths(table)?;
            if let Some(shards) = table
                .get_mut("shards")
                .and_then(|value| value.as_array_mut())
            {
                for shard in shards {
                    plane_lengths(shard)?;
                }
            }
        }
        let current: super::wire::Engram = super::binding::message("Engram", &metadata)?;
        rebind_engram(previous, &current)
    }

    pub(crate) fn groups(
        &self,
        request: &CaptureRequest,
        output: &RankOutput,
        catalog: &weight_payload::WeightPayloadCatalog,
        views: &WeightPayloadSources,
    ) -> Result<Vec<WeightPayloadGroup>> {
        let verified = self.deployment(request, output)?;
        map_groups(
            verified
                .rank(request.rank as u32)
                .ok_or_else(|| invalid("cached deployment lacks the preparation rank"))?,
            verified.catalog(),
            output,
            catalog,
            views,
        )
    }

    fn body_store(&self) -> Result<Option<std::sync::Arc<dyn protection::BodyStore>>> {
        if self.external_bodies.is_empty() {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(self.external_bodies.len());
        for entry in &self.external_bodies {
            let id = helios_core::core::PayloadId::parse(&entry.sha256)?;
            entries.push((*id.as_bytes(), entry.bytes.clone()));
        }
        Ok(Some(std::sync::Arc::new(
            protection::MemoryBodyStore::from_entries(entries),
        )))
    }

    fn deployment(
        &self,
        request: &CaptureRequest,
        output: &RankOutput,
    ) -> Result<protection::VerifiedCore> {
        let expected = expected_preparation(self)?;
        let bodies = self.body_store()?;
        let shared = protection::verify_with_bodies(
            &self.envelope,
            bodies.clone(),
            &self.publishers,
            protection::Selection::Catalog,
        )?;
        let deployment = Self::select_deployment(
            &shared,
            &expected,
            request.world_size,
            &output.index.ranks[0].architecture,
        )?;
        Ok(protection::verify_with_bodies(
            &self.envelope,
            bodies,
            &self.publishers,
            protection::Selection::Deployment {
                deployment,
                rank: Some(request.rank as u32),
            },
        )?)
    }

    // Preflight and publication must accept the same signed deployment metadata.
    #[allow(deprecated)]
    fn select_deployment(
        shared: &protection::VerifiedCore,
        expected: &super::wire::PreparationManifest,
        world_size: usize,
        architecture: &[i32],
    ) -> Result<usize> {
        let mut incompatible = false;
        for deployment in 0..shared.deployment_count() {
            let body = shared.deployment_body(deployment)?;
            if body.tensor_parallel as usize != world_size || body.architecture != architecture {
                continue;
            }
            let Some(previous) = helios_core::runtime_core::resolve_preparation(
                body.preparation.as_ref(),
                body.rebuild.as_ref(),
            )?
            else {
                incompatible = true;
                continue;
            };
            if !helios_core::runtime_core::compatible_for_weight_reuse(previous.as_ref(), expected)
            {
                incompatible = true;
                continue;
            }
            return Ok(deployment);
        }
        if incompatible {
            return Err(invalid(
                "--reuse-weights requires the same recipe, checkpoint revision, tensor-parallel size, and weight conversion settings (including requested draft weights)",
            ));
        }
        Err(invalid(
            "--reuse-weights has no cached deployment with the requested architecture and tensor-parallel size",
        ))
    }
}

pub(crate) fn engram_uses(engram: &pwire::Engram) -> Vec<&pwire::PayloadUse> {
    engram
        .tables
        .iter()
        .flat_map(|table| {
            table.weights.iter().chain(table.scales.iter()).chain(
                table
                    .shards
                    .iter()
                    .flat_map(|shard| shard.weights.iter().chain(shard.scales.iter())),
            )
        })
        .collect()
}

fn plane_lengths(value: &mut serde_json::Value) -> Result<()> {
    for plane in ["weights", "scales"] {
        if let Some(parts) = value.get_mut(plane).filter(|parts| !parts.is_null()) {
            let sources: Vec<super::FileSource> = serde_json::from_value(parts.clone())?;
            let nbytes = sources.iter().try_fold(0u64, |sum, source| {
                sum.checked_add(source.nbytes)
                    .ok_or_else(|| invalid("Engram plane length overflow"))
            })?;
            *parts = serde_json::json!({"offset":0,"nbytes":nbytes});
        }
    }
    Ok(())
}

fn rebind_engram(previous: &pwire::Engram, current: &super::wire::Engram) -> Result<pwire::Engram> {
    if previous.token_map != current.token_map
        || previous.pad_token_id != current.pad_token_id
        || previous.compressed_vocabulary != current.compressed_vocabulary
        || previous.tables.len() != current.tables.len()
    {
        return Err(invalid(
            "Engram vocabulary or table catalog differs from the cached weights",
        ));
    }
    let plane = |old: &Option<pwire::PayloadUse>,
                 new: &Option<super::wire::Span>|
     -> Result<Option<pwire::PayloadUse>> {
        match (old, new) {
            (None, None) => Ok(None),
            (Some(old), Some(new))
                if old
                    .slice
                    .as_ref()
                    .is_some_and(|slice| slice.nbytes == new.nbytes) =>
            {
                Ok(Some(old.clone()))
            }
            _ => Err(invalid(
                "Engram weight or scale plane differs from the cached layout",
            )),
        }
    };
    let mut result = previous.clone();
    for (old, new) in result.tables.iter_mut().zip(&current.tables) {
        let hash_matches = match (&old.hash, &new.hash) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.method == b.method
                    && a.orders == b.orders
                    && a.multipliers == b.multipliers
                    && a.primes == b.primes
                    && a.offsets == b.offsets
            }
            _ => false,
        };
        if old.layer != new.layer
            || old.rows != new.rows
            || old.embedding_width != new.embedding_width
            || old.scale_block != new.scale_block
            || old.encoding != new.encoding
            || old.global_scale.to_bits() != new.global_scale.to_bits()
            || !hash_matches
            || old.shards.len() != new.shards.len()
        {
            return Err(invalid(
                "Engram embedding table geometry, encoding, or hashing differs from the cached weights",
            ));
        }
        old.weights = plane(&old.weights, &new.weights)?;
        old.scales = plane(&old.scales, &new.scales)?;
        for (old, new) in old.shards.iter_mut().zip(&new.shards) {
            if old.rank != new.rank || old.first_row != new.first_row || old.rows != new.rows {
                return Err(invalid(
                    "Engram embedding shard partition differs from the cached weights",
                ));
            }
            old.weights = plane(&old.weights, &new.weights)?;
            old.scales = plane(&old.scales, &new.scales)?;
        }
        old.weight_buffer = new.weight_buffer.clone();
        old.scale_buffer = new.scale_buffer.clone();
        old.hash_buffer = new.hash_buffer.clone();
        old.ready_event = new.ready_event.clone();
        old.request_buffer = new.request_buffer.clone();
        old.prefetch_buffer = new.prefetch_buffer.clone();
    }
    Ok(result)
}

struct CachedInitSlice<'a> {
    start: u64,
    end: u64,
    storage: weight_payload::StorageClass,
    payload_id: &'a [u8],
    source_offset: u64,
}

struct CachedInitializers<'a> {
    weights: BTreeMap<&'a str, Vec<CachedInitSlice<'a>>>,
    non_weights: BTreeMap<&'a str, Vec<(u64, u64)>>,
    strided: BTreeMap<&'a str, Vec<(&'a pwire::StridedField, u64)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceSource<'a> {
    Zero,
    Stored {
        group_name: &'a str,
        storage: weight_payload::StorageClass,
        payload_id: &'a [u8],
        source_offset: u64,
    },
}

struct AssignedPiece<'a> {
    start: u64,
    end: u64,
    source: PieceSource<'a>,
}

struct RetainedView<'a> {
    view: &'a pwire::PreparedWeightView,
    old: &'a pwire::PreparedWeightView,
    old_allocation: &'a str,
    new_allocation: &'a str,
    runs: Vec<(u64, u64)>,
}
fn index_cached_initializers<'a>(
    previous: &'a pwire::RankBody,
    payloads: &helios_core::core::schema::Catalog,
) -> Result<CachedInitializers<'a>> {
    let mut weights = BTreeMap::<&'a str, Vec<CachedInitSlice<'a>>>::new();
    let mut non_weights = BTreeMap::<&'a str, Vec<(u64, u64)>>::new();
    for initializer in &previous.initializers {
        let Some(source) = initializer.source.as_ref() else {
            continue;
        };
        let slice = source
            .slice
            .as_ref()
            .ok_or_else(|| invalid("cached initializer has no slice"))?;
        let start = initializer.destination_offset;
        let end = start
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("cached initializer extent overflow"))?;
        if slice.nbytes == 0 {
            continue;
        }
        if is_weight(source.role) {
            let payload_len = payloads.length(&slice.payload_id)?;
            let slice_end = slice
                .offset
                .checked_add(slice.nbytes)
                .ok_or_else(|| invalid("cached weight initializer source extent overflow"))?;
            if slice_end > payload_len {
                return Err(invalid(
                    "cached weight initializer slice exceeds payload length",
                ));
            }
            let storage = if source.role == pwire::PayloadRole::TunedWeights as i32 {
                weight_payload::StorageClass::Tuned
            } else {
                weight_payload::StorageClass::Stable
            };
            weights
                .entry(initializer.allocation.as_str())
                .or_default()
                .push(CachedInitSlice {
                    start,
                    end,
                    storage,
                    payload_id: slice.payload_id.as_slice(),
                    source_offset: slice.offset,
                });
        } else {
            non_weights
                .entry(initializer.allocation.as_str())
                .or_default()
                .push((start, end));
        }
    }
    for (allocation, slices) in &mut weights {
        slices.sort_by_key(|slice| (slice.start, slice.end));
        for pair in slices.windows(2) {
            if pair[0].end > pair[1].start {
                return Err(invalid(format!(
                    "cached weight initializers overlap in allocation {allocation}"
                )));
            }
        }
    }
    for ranges in non_weights.values_mut() {
        *ranges = super::reachability::merge_ranges(std::mem::take(ranges));
    }
    let mut strided = BTreeMap::<&'a str, Vec<(&'a pwire::StridedField, u64)>>::new();
    for initializer in &previous.strided_initializers {
        if initializer.record_count == 0 {
            continue;
        }
        for field in &initializer.fields {
            if field.nbytes == 0 {
                continue;
            }
            strided
                .entry(field.allocation.as_str())
                .or_default()
                .push((field, initializer.record_count));
        }
    }
    Ok(CachedInitializers {
        weights,
        non_weights,
        strided,
    })
}

fn ranges_overlap(sorted_ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = sorted_ranges.partition_point(|&(_, stop)| stop <= start);
    idx < sorted_ranges.len() && sorted_ranges[idx].0 < end
}

fn periodic_run_overlaps(
    base: u64,
    count: u64,
    stride: u64,
    width: u64,
    run_start: u64,
    run_end: u64,
) -> Result<bool> {
    if count == 0 || width == 0 || run_start >= run_end {
        return Ok(false);
    }
    let first_end = base
        .checked_add(width)
        .ok_or_else(|| invalid("cached strided initializer extent overflow"))?;
    if count == 1 {
        return Ok(run_start < first_end && base < run_end);
    }
    if stride < width {
        return Err(invalid(
            "cached strided initializer stride is smaller than field width",
        ));
    }
    let last_start = (count - 1)
        .checked_mul(stride)
        .and_then(|span| base.checked_add(span))
        .ok_or_else(|| invalid("cached strided initializer extent overflow"))?;
    let last_end = last_start
        .checked_add(width)
        .ok_or_else(|| invalid("cached strided initializer extent overflow"))?;
    if run_end <= base || run_start >= last_end {
        return Ok(false);
    }
    if run_start <= base {
        return Ok(true);
    }
    let rel = run_start - base;
    let idx = (rel / stride).min(count - 1);
    for candidate in [Some(idx), idx.checked_add(1).filter(|&n| n < count)]
        .into_iter()
        .flatten()
    {
        let rec_start = base + candidate * stride;
        let rec_end = rec_start + width;
        if run_start < rec_end && rec_start < run_end {
            return Ok(true);
        }
    }
    Ok(false)
}

fn strided_field_overlaps(
    field: &pwire::StridedField,
    record_count: u64,
    run_start: u64,
    run_end: u64,
) -> Result<bool> {
    if record_count == 0 || field.nbytes == 0 || run_start >= run_end {
        return Ok(false);
    }
    let (inner_count, _, inner_dst_stride) = helios_core::core::schema::normalize_strided_inner(
        field.nbytes,
        field.inner_count,
        field.inner_source_stride,
        field.inner_destination_stride,
    )
    .ok_or_else(|| invalid("cached strided initializer has invalid inner geometry"))?;
    let inner_span = if inner_count == 1 {
        field.nbytes
    } else {
        (inner_count - 1)
            .checked_mul(inner_dst_stride)
            .and_then(|span| span.checked_add(field.nbytes))
            .ok_or_else(|| invalid("cached strided initializer inner extent overflow"))?
    };
    if record_count == 1 {
        return periodic_run_overlaps(
            field.destination_offset,
            inner_count,
            inner_dst_stride,
            field.nbytes,
            run_start,
            run_end,
        );
    }
    if field.destination_stride < inner_span {
        return Err(invalid(
            "cached strided initializer outer stride is smaller than inner span",
        ));
    }
    let last_start = (record_count - 1)
        .checked_mul(field.destination_stride)
        .and_then(|span| field.destination_offset.checked_add(span))
        .ok_or_else(|| invalid("cached strided initializer extent overflow"))?;
    let last_end = last_start
        .checked_add(inner_span)
        .ok_or_else(|| invalid("cached strided initializer extent overflow"))?;
    if run_end <= field.destination_offset || run_start >= last_end {
        return Ok(false);
    }
    let idx = if run_start <= field.destination_offset {
        0
    } else {
        ((run_start - field.destination_offset) / field.destination_stride).min(record_count - 1)
    };
    for candidate in [Some(idx), idx.checked_add(1).filter(|&n| n < record_count)]
        .into_iter()
        .flatten()
    {
        let outer_start = field.destination_offset + candidate * field.destination_stride;
        let outer_end = outer_start + inner_span;
        if run_start < outer_end
            && outer_start < run_end
            && periodic_run_overlaps(
                outer_start,
                inner_count,
                inner_dst_stride,
                field.nbytes,
                run_start,
                run_end,
            )?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

struct CoverageSpan<'a> {
    start: u64,
    end: u64,
    group: &'a weight_payload::WeightGroupPayload,
}

fn piece_sources_agree(
    piece: &AssignedPiece<'_>,
    existing: &AssignedPiece<'_>,
    ov_start: u64,
) -> Result<bool> {
    match (piece.source, existing.source) {
        (PieceSource::Zero, PieceSource::Zero) => Ok(true),
        (
            PieceSource::Stored {
                group_name: pg,
                storage: ps,
                payload_id: pp,
                source_offset: po,
            },
            PieceSource::Stored {
                group_name: eg,
                storage: es,
                payload_id: ep,
                source_offset: eo,
            },
        ) => {
            let piece_src = po
                .checked_add(ov_start - piece.start)
                .ok_or_else(|| invalid("reused weight source offset overflow"))?;
            let existing_src = eo
                .checked_add(ov_start - existing.start)
                .ok_or_else(|| invalid("reused weight source offset overflow"))?;
            Ok(pg == eg && ps == es && pp == ep && piece_src == existing_src)
        }
        (PieceSource::Zero, PieceSource::Stored { .. })
        | (PieceSource::Stored { .. }, PieceSource::Zero) => Ok(false),
    }
}

fn slice_piece_source<'a>(source: PieceSource<'a>, advance: u64) -> Result<PieceSource<'a>> {
    match source {
        PieceSource::Zero => Ok(PieceSource::Zero),
        PieceSource::Stored {
            group_name,
            storage,
            payload_id,
            source_offset,
        } => Ok(PieceSource::Stored {
            group_name,
            storage,
            payload_id,
            source_offset: source_offset
                .checked_add(advance)
                .ok_or_else(|| invalid("reused weight source offset overflow"))?,
        }),
    }
}

fn deduplicate_assigned_pieces<'a>(
    allocation: &str,
    mut pieces: Vec<AssignedPiece<'a>>,
) -> Result<Vec<AssignedPiece<'a>>> {
    pieces.sort_by_key(|piece| (piece.start, piece.end));
    let mut emitted: Vec<AssignedPiece<'a>> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let mut cursor = piece.start;
        let mut idx = emitted.partition_point(|existing| existing.end <= piece.start);
        while idx < emitted.len() && emitted[idx].start < piece.end {
            let existing = &emitted[idx];
            let ov_start = cursor.max(existing.start);
            let ov_end = piece.end.min(existing.end);
            if ov_start < ov_end {
                if !piece_sources_agree(&piece, existing, ov_start)? {
                    return Err(invalid(format!(
                        "reused weight views conflict at {allocation}[{ov_start}..{ov_end}]; export without --reuse-weights"
                    )));
                }
                cursor = ov_end;
            }
            idx += 1;
        }
        if cursor < piece.end {
            emitted.push(AssignedPiece {
                start: cursor,
                end: piece.end,
                source: slice_piece_source(piece.source, cursor - piece.start)?,
            });
        }
    }
    Ok(emitted)
}

fn coalesce_group_spans(spans: &mut Vec<WeightPayloadSourceSpan>) -> Result<()> {
    spans.sort_by(|left, right| {
        left.allocation
            .cmp(&right.allocation)
            .then_with(|| left.destination_offset.cmp(&right.destination_offset))
            .then_with(|| left.source_offset.cmp(&right.source_offset))
    });
    let mut coalesced: Vec<WeightPayloadSourceSpan> = Vec::with_capacity(spans.len());
    for span in spans.drain(..) {
        if let Some(last) = coalesced.last_mut()
            && last.allocation == span.allocation
            && last.destination_offset.checked_add(last.nbytes) == Some(span.destination_offset)
            && last.source_offset.checked_add(last.nbytes) == Some(span.source_offset)
        {
            last.nbytes = last
                .nbytes
                .checked_add(span.nbytes)
                .ok_or_else(|| invalid("reused weight span extent overflow"))?;
        } else {
            coalesced.push(span);
        }
    }
    *spans = coalesced;
    Ok(())
}

fn declared_group_base(group: &weight_payload::WeightGroupPayload) -> Option<&str> {
    match group.storage {
        weight_payload::StorageClass::Stable => Some(group.name.as_str()),
        weight_payload::StorageClass::Tuned => group.name.strip_suffix(":tuned"),
        weight_payload::StorageClass::State => None,
    }
}

fn ranges_cover(sorted_ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = sorted_ranges.partition_point(|&(_, hi)| hi < end);
    idx < sorted_ranges.len() && sorted_ranges[idx].0 <= start && end <= sorted_ranges[idx].1
}

fn find_covering_group<'a>(
    sorted_spans: &[CoverageSpan<'a>],
    start: u64,
    end: u64,
) -> Option<&'a weight_payload::WeightGroupPayload> {
    if start >= end {
        return None;
    }
    let idx = sorted_spans.partition_point(|span| span.end < end);
    sorted_spans
        .get(idx)
        .filter(|span| span.start <= start && end <= span.end)
        .map(|span| span.group)
}

fn map_groups(
    previous: &pwire::RankBody,
    payloads: &helios_core::core::schema::Catalog,
    output: &RankOutput,
    catalog: &weight_payload::WeightPayloadCatalog,
    views: &WeightPayloadSources,
) -> Result<Vec<WeightPayloadGroup>> {
    let bundle = &output.index.ranks[0];
    let rebuild = bundle
        .rebuild_weights
        .as_ref()
        .ok_or_else(|| invalid("--reuse-weights requires declared weight views"))?;
    let current = super::core::convert_prepared(rebuild, bundle, Some(views))?;
    let prior = helios_core::core::prepared_weights::catalog(previous)?.ok_or_else(|| {
        invalid("cached rank has no prepared weight catalog; export with weights first")
    })?;
    let mut old_views = BTreeMap::<&str, &pwire::PreparedWeightView>::new();
    for view in &prior.views {
        if old_views.insert(view.name.as_str(), view).is_some() {
            return Err(invalid(format!(
                "cached weight catalog has duplicate view {}",
                view.name
            )));
        }
    }
    let cached = index_cached_initializers(previous, payloads)?;

    // Publication coalesces adjacent initializers across owner spans. Index
    // merged per-group spans by (storage, allocation) in sorted disjoint order
    // so every piece lookup resolves in O(log R), and index groups by base name
    // so view-to-group matching is hoisted outside per-run loops.
    let mut coverage_by_storage_alloc =
        BTreeMap::<(weight_payload::StorageClass, &str), Vec<CoverageSpan<'_>>>::new();
    let mut groups_by_base = BTreeMap::<&str, Vec<&weight_payload::WeightGroupPayload>>::new();
    let mut all_groups = Vec::<&weight_payload::WeightGroupPayload>::with_capacity(catalog.groups.len());
    for group in &catalog.groups {
        all_groups.push(group);
        if let Some(base) = declared_group_base(group) {
            groups_by_base.entry(base).or_default().push(group);
        }
        let mut allocations = BTreeMap::<&str, Vec<(u64, u64)>>::new();
        for span in &group.spans {
            if span.nbytes == 0 {
                continue;
            }
            let end = span
                .destination_offset
                .checked_add(span.nbytes)
                .ok_or_else(|| invalid("declared weight span extent overflow"))?;
            allocations
                .entry(span.allocation.as_str())
                .or_default()
                .push((span.destination_offset, end));
        }
        for (allocation, ranges) in allocations {
            let entry = coverage_by_storage_alloc
                .entry((group.storage, allocation))
                .or_default();
            for (start, end) in super::reachability::merge_ranges(ranges) {
                entry.push(CoverageSpan { start, end, group });
            }
        }
    }
    for ((_, allocation), spans) in &mut coverage_by_storage_alloc {
        spans.sort_by_key(|span| (span.start, span.end));
        for pair in spans.windows(2) {
            if pair[0].end > pair[1].start {
                return Err(invalid(format!(
                    "declared weight groups overlap in allocation {allocation}"
                )));
            }
        }
    }

    // Rebind each retained declared tensor view independently from its cached
    // occupied byte runs. Cached allocations that disappear or hold only
    // omitted views are skipped, and compatible views may move to different
    // offsets or allocations without preserving a single allocation-wide shift.
    let declared_views: BTreeSet<&str> =
        views.views.iter().map(|view| view.name.as_str()).collect();
    let mut seen_current = BTreeSet::<&str>::new();
    let mut retained_views = Vec::<RetainedView<'_>>::new();
    let mut covered_by_views = BTreeMap::<&str, Vec<(u64, u64)>>::new();
    let mut group_owner_ranges =
        BTreeMap::<(&str, weight_payload::StorageClass, &str), Vec<(u64, u64)>>::new();

    for view in &current.views {
        if !seen_current.insert(view.name.as_str()) {
            return Err(invalid(format!(
                "declared weight catalog has duplicate view {}",
                view.name
            )));
        }
        if !declared_views.contains(view.name.as_str()) {
            continue;
        }
        let old = old_views.get(view.name.as_str()).ok_or_else(|| {
            invalid(format!(
                "cached weights lack view {}; export with weights",
                view.name
            ))
        })?;
        let mut normalized = (*old).clone();
        normalized.allocation = view.allocation;
        normalized.offset = view.offset;
        if normalized != *view {
            return Err(invalid(format!(
                "weight view {} has a different layout or checkpoint mapping; export without --reuse-weights",
                view.name
            )));
        }
        let old_allocation = previous
            .allocations
            .get(old.allocation as usize)
            .ok_or_else(|| invalid("cached weight allocation is absent"))?;
        let new_allocation = bundle
            .allocations
            .get(view.allocation as usize)
            .ok_or_else(|| invalid("declared weight allocation is absent"))?;
        let old_view_end = old
            .offset
            .checked_add(old.nbytes)
            .ok_or_else(|| invalid("cached weight view extent overflow"))?;
        if old_view_end > old_allocation.nbytes {
            return Err(invalid(format!(
                "cached weight view {} exceeds its allocation",
                old.name
            )));
        }
        let new_view_end = view
            .offset
            .checked_add(view.nbytes)
            .ok_or_else(|| invalid("declared weight view extent overflow"))?;
        if new_view_end > new_allocation.nbytes {
            return Err(invalid(format!(
                "declared weight view {} exceeds its allocation",
                view.name
            )));
        }
        if view.nbytes == 0 {
            continue;
        }
        let runs = weight_payload::occupied_runs_for_layout(
            &view.name,
            u64::from(view.element_bytes),
            &view.shape,
            &view.stride,
        )?;
        let matching_groups: &[&weight_payload::WeightGroupPayload] = if view.group.is_empty() {
            all_groups.as_slice()
        } else {
            groups_by_base
                .get(view.group.as_str())
                .map(Vec::as_slice)
                .unwrap_or(&[])
        };
        let mut placed_runs = Vec::with_capacity(runs.len());
        for &(rel_start, rel_end) in &runs {
            if rel_end > view.nbytes {
                return Err(invalid(format!(
                    "weight view {} occupied range exceeds declared extent",
                    view.name
                )));
            }
            let new_run_start = view
                .offset
                .checked_add(rel_start)
                .ok_or_else(|| invalid("reused weight offset overflow"))?;
            let new_run_end = view
                .offset
                .checked_add(rel_end)
                .ok_or_else(|| invalid("reused weight offset overflow"))?;
            placed_runs.push((new_run_start, new_run_end));
        }
        covered_by_views
            .entry(new_allocation.name.as_str())
            .or_default()
            .extend_from_slice(&placed_runs);
        for group in matching_groups {
            group_owner_ranges
                .entry((
                    group.name.as_str(),
                    group.storage,
                    new_allocation.name.as_str(),
                ))
                .or_default()
                .extend_from_slice(&placed_runs);
        }
        retained_views.push(RetainedView {
            view,
            old,
            old_allocation: old_allocation.name.as_str(),
            new_allocation: new_allocation.name.as_str(),
            runs,
        });
    }

    for ranges in covered_by_views.values_mut() {
        *ranges = super::reachability::merge_ranges(std::mem::take(ranges));
    }
    for ranges in group_owner_ranges.values_mut() {
        *ranges = super::reachability::merge_ranges(std::mem::take(ranges));
    }

    let mut assigned_by_allocation = BTreeMap::<&str, Vec<AssignedPiece<'_>>>::new();
    for retained in retained_views {
        let view = retained.view;
        let old = retained.old;
        let old_weights = cached
            .weights
            .get(retained.old_allocation)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let old_non_weights = cached
            .non_weights
            .get(retained.old_allocation)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let old_strided = cached
            .strided
            .get(retained.old_allocation)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let assigned_for_alloc = assigned_by_allocation
            .entry(retained.new_allocation)
            .or_default();

        for (rel_start, rel_end) in retained.runs {
            let old_run_start = old
                .offset
                .checked_add(rel_start)
                .ok_or_else(|| invalid("cached weight view run offset overflow"))?;
            let old_run_end = old
                .offset
                .checked_add(rel_end)
                .ok_or_else(|| invalid("cached weight view run offset overflow"))?;
            let new_run_start = view
                .offset
                .checked_add(rel_start)
                .ok_or_else(|| invalid("reused weight offset overflow"))?;
            let new_run_end = view
                .offset
                .checked_add(rel_end)
                .ok_or_else(|| invalid("reused weight offset overflow"))?;

            if ranges_overlap(old_non_weights, old_run_start, old_run_end) {
                return Err(invalid(format!(
                    "cached weight view {} overlaps non-weight initial state; export without --reuse-weights",
                    view.name
                )));
            }
            for &(field, record_count) in old_strided {
                if strided_field_overlaps(field, record_count, old_run_start, old_run_end)? {
                    return Err(invalid(format!(
                        "cached weight view {} overlaps a strided initializer; export without --reuse-weights",
                        view.name
                    )));
                }
            }

            let mut old_pos = old_run_start;
            let mut idx = old_weights.partition_point(|slice| slice.end <= old_run_start);
            while idx < old_weights.len() && old_weights[idx].start < old_run_end {
                let slice = &old_weights[idx];
                let piece_old_start = old_run_start.max(slice.start);
                let piece_old_end = old_run_end.min(slice.end);
                if piece_old_start > old_pos {
                    let zero_start = new_run_start
                        .checked_add(old_pos - old_run_start)
                        .ok_or_else(|| invalid("reused weight offset overflow"))?;
                    let zero_end = new_run_start
                        .checked_add(piece_old_start - old_run_start)
                        .ok_or_else(|| invalid("reused weight extent overflow"))?;
                    assigned_for_alloc.push(AssignedPiece {
                        start: zero_start,
                        end: zero_end,
                        source: PieceSource::Zero,
                    });
                }
                let piece_nbytes = piece_old_end - piece_old_start;
                let offset = new_run_start
                    .checked_add(piece_old_start - old_run_start)
                    .ok_or_else(|| invalid("reused weight offset overflow"))?;
                let end = offset
                    .checked_add(piece_nbytes)
                    .ok_or_else(|| invalid("reused weight extent overflow"))?;
                let group = coverage_by_storage_alloc
                    .get(&(slice.storage, retained.new_allocation))
                    .and_then(|spans| find_covering_group(spans, offset, end))
                    .filter(|group| {
                        group_owner_ranges
                            .get(&(
                                group.name.as_str(),
                                group.storage,
                                retained.new_allocation,
                            ))
                            .is_some_and(|ranges| ranges_cover(ranges, offset, end))
                    })
                    .ok_or_else(|| {
                        invalid(format!(
                            "rank {} cached {} weight initializer {}[{offset}..{end}] is not covered by one declared weight group; export with weights",
                            previous.rank,
                            slice.storage.as_str(),
                            retained.new_allocation,
                        ))
                    })?;
                let source_offset = slice
                    .source_offset
                    .checked_add(piece_old_start - slice.start)
                    .ok_or_else(|| invalid("reused weight source offset overflow"))?;
                assigned_for_alloc.push(AssignedPiece {
                    start: offset,
                    end,
                    source: PieceSource::Stored {
                        group_name: group.name.as_str(),
                        storage: group.storage,
                        payload_id: slice.payload_id,
                        source_offset,
                    },
                });
                old_pos = piece_old_end;
                idx += 1;
            }
            if old_pos < old_run_end {
                let zero_start = new_run_start
                    .checked_add(old_pos - old_run_start)
                    .ok_or_else(|| invalid("reused weight offset overflow"))?;
                assigned_for_alloc.push(AssignedPiece {
                    start: zero_start,
                    end: new_run_end,
                    source: PieceSource::Zero,
                });
            }
        }
    }

    for group in &catalog.groups {
        for span in &group.spans {
            if span.nbytes == 0 {
                continue;
            }
            let span_end = span
                .destination_offset
                .checked_add(span.nbytes)
                .ok_or_else(|| invalid("declared weight span extent overflow"))?;
            let covered = covered_by_views
                .get(span.allocation.as_str())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let uncovered =
                super::reachability::subtract_ranges(span.destination_offset, span_end, covered);
            if let Some(&(missing_start, missing_end)) = uncovered.first() {
                return Err(invalid(format!(
                    "rank {} declared weight group {} range {}[{missing_start}..{missing_end}] has no matching retained weight view; export with weights",
                    previous.rank, group.name, span.allocation,
                )));
            }
        }
    }

    let mut result = BTreeMap::<String, WeightPayloadGroup>::new();
    for (allocation, pieces) in assigned_by_allocation {
        for piece in deduplicate_assigned_pieces(allocation, pieces)? {
            let PieceSource::Stored {
                group_name,
                storage,
                payload_id,
                source_offset,
            } = piece.source
            else {
                continue;
            };
            let resolved = result
                .entry(group_name.to_string())
                .or_insert_with(|| WeightPayloadGroup {
                    name: group_name.to_string(),
                    storage: storage.as_str().to_string(),
                    nbytes: 0,
                    spans: Vec::new(),
                    payload_id: payload_id.to_vec(),
                });
            if resolved.payload_id.as_slice() != payload_id {
                return Err(invalid(
                    "cached weight group uses multiple payload objects; export with weights",
                ));
            }
            resolved.nbytes = payloads.length(payload_id)?;
            resolved.spans.push(WeightPayloadSourceSpan {
                allocation: allocation.to_string(),
                destination_offset: piece.start,
                source_offset,
                nbytes: piece.end - piece.start,
            });
        }
    }
    for group in result.values_mut() {
        coalesce_group_spans(&mut group.spans)?;
    }
    Ok(result.into_values().collect())
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(export_reuse_weights, module)?)?;
    module.add_class::<NativeWeightSource>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Source;
    use helios_core::runtime_core::{
        compatible_for_weight_reuse, from_legacy_rebuild_manifest,
        wire::{RebuildManifest, RebuildSpeculation},
    };

    #[allow(deprecated)]
    fn legacy_compatible(previous: &RebuildManifest, expected: &RebuildManifest) -> bool {
        compatible_for_weight_reuse(
            &from_legacy_rebuild_manifest(previous),
            &from_legacy_rebuild_manifest(expected),
        )
    }

    #[test]
    #[allow(deprecated)]
    fn draft_body_quantization_must_match_for_weight_reuse() {
        let manifest = |value: Option<&str>| RebuildManifest {
            speculation: Some(RebuildSpeculation {
                draft_body_quantization: value.map(str::to_string),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(legacy_compatible(&manifest(None), &manifest(None)));
        assert!(legacy_compatible(
            &manifest(Some("mxfp8")),
            &manifest(Some("mxfp8"))
        ));
        for (previous, expected) in [(None, Some("mxfp8")), (Some("mxfp8"), None)] {
            assert!(!legacy_compatible(
                &manifest(previous),
                &manifest(expected)
            ));
        }
    }

    #[test]
    #[allow(deprecated)]
    fn weight_reuse_resolves_inherited_dflash_body_precision() {
        for (online, scope, equivalent) in [
            (true, "all", true),
            (true, "", true),
            (false, "all", false),
            (false, "", false),
            (true, "kda-input", false),
        ] {
            let implicit = RebuildManifest {
                online_mxfp8: online,
                online_mxfp8_scope: scope.into(),
                speculation: Some(RebuildSpeculation {
                    method: "dflash2".into(),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut explicit = implicit.clone();
            explicit
                .speculation
                .as_mut()
                .unwrap()
                .draft_body_quantization = Some("mxfp8".into());
            assert_eq!(legacy_compatible(&implicit, &explicit), equivalent);
            assert_eq!(legacy_compatible(&explicit, &implicit), equivalent);
            // Disabling drafts reuses only target views, whose compatibility is
            // validated independently of the unconsumed draft-body setting.
            let mut target_only = implicit.clone();
            target_only.speculation = None;
            assert!(legacy_compatible(&implicit, &target_only));
            assert!(legacy_compatible(&explicit, &target_only));
            assert!(!legacy_compatible(&target_only, &explicit));
        }
    }

    #[test]
    fn source_metadata_preserves_envelope_bytes() {
        let bytes: Vec<u8> = (0..=255).collect();
        for length in [0, 1, 2, 3, 255, 256] {
            let source = Source {
                envelope: bytes[..length].to_vec(),
                external_bodies: Vec::new(),
                publishers: Vec::new(),
                preparation_manifest: Some(serde_json::json!({"version":1,"recipe":"fixture"})),
                rebuild_manifest: None,
            };
            let json = serde_json::to_string(&source).unwrap();
            let metadata: serde_json::Value = serde_json::from_str(&json).unwrap();
            let encoded = metadata["envelope"].as_str().unwrap();
            assert_eq!(encoded.len(), length.div_ceil(3) * 4);
            let from_json: Source = serde_json::from_str(&json).unwrap();
            let from_value: Source = serde_json::from_value(metadata).unwrap();
            for restored in [from_json, from_value] {
                assert_eq!(restored.envelope, source.envelope);
                assert_eq!(restored.preparation_manifest, source.preparation_manifest);
            }
        }
    }

    #[test]
    fn source_metadata_uses_standard_padded_base64() {
        let source = Source {
            envelope: vec![0xfb, 0xff],
            external_bodies: Vec::new(),
            publishers: Vec::new(),
            preparation_manifest: None,
            rebuild_manifest: None,
        };
        let metadata = serde_json::to_value(&source).unwrap();
        assert_eq!(metadata["envelope"], "+/8=");
        let restored: Source = serde_json::from_value(metadata).unwrap();
        assert_eq!(restored.envelope, source.envelope);
    }

    #[test]
    fn source_metadata_rejects_invalid_envelope_encoding() {
        for envelope in [
            serde_json::json!("*"),
            serde_json::json!("+/8"),
            serde_json::json!("+/9="),
            serde_json::json!("+/8=\n"),
            serde_json::json!([251, 255]),
            serde_json::Value::Null,
        ] {
            let metadata = serde_json::json!({"envelope":envelope,"publishers":[]});
            assert!(
                serde_json::from_value::<Source>(metadata.clone()).is_err(),
                "{metadata}"
            );
        }
    }

    #[test]
    fn map_groups_skips_omitted_draft_weights_and_clips_coalesced_initializers() {
        use super::super::{RankOutput, WeightPayloadSources, WeightPayloadView, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let base_id = vec![0x11u8; 32];
        let draft_id = vec![0x22u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[
                pwire::PayloadDescriptor {
                    id: base_id.clone(),
                    nbytes: 512,
                },
                pwire::PayloadDescriptor {
                    id: draft_id.clone(),
                    nbytes: 256,
                },
            ])
            .unwrap();

        // Previous core had a shared arena holding base weights at [0..256) coalesced
        // with draft weights at [256..512), plus a separate draft-only allocation.
        let prior_catalog = pwire::PreparedWeightCatalog {
            version: 1,
            views: vec![
                pwire::PreparedWeightView {
                    name: "layers.0.w".into(),
                    group: "layer-000".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 256,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                },
                pwire::PreparedWeightView {
                    name: "draft.0.w".into(),
                    group: "draft".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 256,
                    nbytes: 256,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                },
                pwire::PreparedWeightView {
                    name: "draft.1.w".into(),
                    group: "draft".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 1,
                    offset: 0,
                    nbytes: 256,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                },
            ],
            unavailable: vec![],
        };
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![
                pwire::Allocation {
                    name: "weights-0".into(),
                    nbytes: 512,
                    ..Default::default()
                },
                pwire::Allocation {
                    name: "draft-only".into(),
                    nbytes: 256,
                    ..Default::default()
                },
            ],
            initializers: vec![
                // Coalesced across base [0..256) and dropped draft [256..512).
                pwire::Initializer {
                    allocation: "weights-0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: base_id.clone(),
                            offset: 0,
                            nbytes: 512,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                // Separate draft-only allocation absent from `--no-mtp` export.
                pwire::Initializer {
                    allocation: "draft-only".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: draft_id,
                            offset: 0,
                            nbytes: 256,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            prepared_weights: Some(prior_catalog),
            ..Default::default()
        };

        // Target `--no-mtp` export declares only `layers.0.w` shifted by +64 bytes.
        let mut output = RankOutput {
            index: wire::ModelIndex::default(),
            payload: vec![],
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: None,
            weight_payload: None,
            hardware: None,
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            payload_leases: Default::default(),
        };
        output.index.ranks.push(wire::BundleIndex {
            allocations: vec![wire::Allocation {
                name: "new-weights".into(),
                nbytes: 512,
                ..Default::default()
            }],
            rebuild_weights: Some(wire::RebuildWeights {
                version: 1,
                tensors: vec![wire::RebuildTensor {
                    name: "layers.0.w".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    storage: Some(wire::Reference {
                        allocation: "new-weights".into(),
                        offset: 64,
                    }),
                }],
                unavailable: vec![],
            }),
            ..Default::default()
        });
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "layer-000".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 256,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-weights".into(),
                    destination_offset: 64,
                    nbytes: 256,
                }],
            }],
            state: weight_payload::WeightGroupPayload {
                name: "initial-state".into(),
                storage: weight_payload::StorageClass::State,
                nbytes: 0,
                spans: vec![],
            },
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![WeightPayloadView {
                name: "layers.0.w".into(),
                group: "layer-000".into(),
                storage: "stable".into(),
                sources: vec![],
                packing: String::new(),
                packing_parameters: None,
                statistics_domain: String::new(),
            }],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "layer-000");
        assert_eq!(groups[0].payload_id, base_id);
        assert_eq!(groups[0].spans.len(), 1);
        assert_eq!(groups[0].spans[0].allocation, "new-weights");
        assert_eq!(groups[0].spans[0].destination_offset, 64);
        assert_eq!(groups[0].spans[0].source_offset, 0);
        assert_eq!(groups[0].spans[0].nbytes, 256);
    }

    #[test]
    fn map_groups_preserves_retained_initializer_when_omitted_view_aliases_it() {
        use super::super::{
            RankOutput, WeightPayloadSources, WeightPayloadView, weight_payload, wire,
        };
        use helios_core::core::schema::{Catalog, wire as pwire};

        let embed_id = vec![0x33u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: embed_id.clone(),
                nbytes: 512,
            }])
            .unwrap();
        // Prior core has `embed_tokens` at [0, 256), a tied omitted draft view
        // `mtp.embed_tokens` aliasing [0, 256), and a separate omitted draft
        // projection `mtp.fc` at [256, 512) in the same coalesced initializer.
        let prior_catalog = pwire::PreparedWeightCatalog {
            version: 1,
            views: vec![
                pwire::PreparedWeightView {
                    name: "embed_tokens".into(),
                    group: "embed".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 256,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                },
                pwire::PreparedWeightView {
                    name: "mtp.embed_tokens".into(),
                    group: "embed".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 256,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                },
                pwire::PreparedWeightView {
                    name: "mtp.fc".into(),
                    group: "draft".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 256,
                    nbytes: 256,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                },
            ],
            ..Default::default()
        };
        let previous = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "old-embed".into(),
                nbytes: 512,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-embed".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: embed_id.clone(),
                        offset: 0,
                        nbytes: 512,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(prior_catalog),
            ..Default::default()
        };
        let mut output = RankOutput {
            index: wire::ModelIndex::default(),
            payload: vec![],
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: None,
            weight_payload: None,
            hardware: None,
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            payload_leases: Default::default(),
        };
        output.index.ranks.push(wire::BundleIndex {
            allocations: vec![wire::Allocation {
                name: "new-embed".into(),
                nbytes: 256,
                ..Default::default()
            }],
            rebuild_weights: Some(wire::RebuildWeights {
                version: 1,
                tensors: vec![wire::RebuildTensor {
                    name: "embed_tokens".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![128],
                    stride: vec![1],
                    layout_type: String::new(),
                    storage: Some(wire::Reference {
                        allocation: "new-embed".into(),
                        offset: 0,
                    }),
                }],
                unavailable: vec![],
            }),
            ..Default::default()
        });
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "embed".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 256,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-embed".into(),
                    destination_offset: 0,
                    nbytes: 256,
                }],
            }],
            state: weight_payload::WeightGroupPayload {
                name: "initial-state".into(),
                storage: weight_payload::StorageClass::State,
                nbytes: 0,
                spans: vec![],
            },
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![WeightPayloadView {
                name: "embed_tokens".into(),
                group: "embed".into(),
                storage: "stable".into(),
                sources: vec![],
                packing: String::new(),
                packing_parameters: None,
                statistics_domain: String::new(),
            }],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "embed");
        assert_eq!(groups[0].payload_id, embed_id);
        assert_eq!(groups[0].spans.len(), 1);
        assert_eq!(groups[0].spans[0].allocation, "new-embed");
        assert_eq!(groups[0].spans[0].destination_offset, 0);
        assert_eq!(groups[0].spans[0].source_offset, 0);
        assert_eq!(groups[0].spans[0].nbytes, 256);
    }

    fn test_rank_output(
        allocations: Vec<super::super::wire::Allocation>,
        tensors: Vec<super::super::wire::RebuildTensor>,
    ) -> super::super::RankOutput {
        use super::super::{RankOutput, wire};
        let mut output = RankOutput {
            index: wire::ModelIndex::default(),
            payload: vec![],
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: None,
            weight_payload: None,
            hardware: None,
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            payload_leases: Default::default(),
        };
        output.index.ranks.push(wire::BundleIndex {
            allocations,
            rebuild_weights: Some(wire::RebuildWeights {
                version: 1,
                tensors,
                unavailable: vec![],
            }),
            ..Default::default()
        });
        output
    }

    fn prior_view(
        name: &str,
        group: &str,
        allocation: u64,
        offset: u64,
        nbytes: u64,
        shape: Vec<u64>,
        stride: Vec<u64>,
    ) -> helios_core::core::schema::wire::PreparedWeightView {
        helios_core::core::schema::wire::PreparedWeightView {
            name: name.into(),
            group: group.into(),
            dtype: "bfloat16".into(),
            element_bytes: 2,
            shape,
            stride,
            layout_type: String::new(),
            allocation,
            offset,
            nbytes,
            packing: None,
            sources: vec![],
            padding: vec![],
            statistics_domain: String::new(),
        }
    }

    fn rebuild_tensor(
        name: &str,
        allocation: &str,
        offset: u64,
        shape: Vec<u64>,
        stride: Vec<u64>,
    ) -> super::super::wire::RebuildTensor {
        use super::super::wire;
        wire::RebuildTensor {
            name: name.into(),
            dtype: "bfloat16".into(),
            element_bytes: 2,
            shape,
            stride,
            layout_type: String::new(),
            storage: Some(wire::Reference {
                allocation: allocation.into(),
                offset,
            }),
        }
    }

    fn payload_view(name: &str, group: &str, storage: &str) -> super::super::WeightPayloadView {
        super::super::WeightPayloadView {
            name: name.into(),
            group: group.into(),
            storage: storage.into(),
            sources: vec![],
            packing: String::new(),
            packing_parameters: None,
            statistics_domain: String::new(),
        }
    }

    fn empty_state() -> super::super::weight_payload::WeightGroupPayload {
        use super::super::weight_payload;
        weight_payload::WeightGroupPayload {
            name: "initial-state".into(),
            storage: weight_payload::StorageClass::State,
            nbytes: 0,
            spans: vec![],
        }
    }

    #[test]
    fn map_groups_rebinds_views_moving_independently_and_reordering_inside_one_allocation() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let layer_id = vec![0x41u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: layer_id.clone(),
                nbytes: 768,
            }])
            .unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "arena-0".into(),
                nbytes: 768,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "arena-0".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: layer_id.clone(),
                        offset: 0,
                        nbytes: 768,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("layers.0.w0", "layer-0", 0, 0, 256, vec![128], vec![1]),
                    prior_view("draft.w", "draft", 0, 256, 256, vec![128], vec![1]),
                    prior_view("layers.0.w1", "layer-0", 0, 512, 256, vec![128], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        let output = test_rank_output(
            vec![wire::Allocation {
                name: "arena-new".into(),
                nbytes: 640,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("layers.0.w1", "arena-new", 0, vec![128], vec![1]),
                rebuild_tensor("layers.0.w0", "arena-new", 320, vec![128], vec![1]),
            ],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "layer-0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 512,
                spans: vec![
                    weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "arena-new".into(),
                        destination_offset: 0,
                        nbytes: 256,
                    },
                    weight_payload::PayloadSpan {
                        payload_offset: 256,
                        allocation: "arena-new".into(),
                        destination_offset: 320,
                        nbytes: 256,
                    },
                ],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![
                payload_view("layers.0.w0", "layer-0", "stable"),
                payload_view("layers.0.w1", "layer-0", "stable"),
            ],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].payload_id, layer_id);
        assert_eq!(groups[0].spans.len(), 2);
        assert_eq!(groups[0].spans[0].allocation, "arena-new");
        assert_eq!(groups[0].spans[0].destination_offset, 0);
        assert_eq!(groups[0].spans[0].source_offset, 512);
        assert_eq!(groups[0].spans[0].nbytes, 256);
        assert_eq!(groups[0].spans[1].allocation, "arena-new");
        assert_eq!(groups[0].spans[1].destination_offset, 320);
        assert_eq!(groups[0].spans[1].source_offset, 0);
        assert_eq!(groups[0].spans[1].nbytes, 256);
    }

    #[test]
    fn map_groups_splits_and_merges_allocations_and_ignores_disappeared_padded_allocations() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let stable_id = vec![0x42u8; 32];
        let gone_id = vec![0x43u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[
                pwire::PayloadDescriptor {
                    id: stable_id.clone(),
                    nbytes: 1024,
                },
                pwire::PayloadDescriptor {
                    id: gone_id.clone(),
                    nbytes: 512,
                },
            ])
            .unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![
                pwire::Allocation {
                    name: "old-a".into(),
                    nbytes: 512,
                    ..Default::default()
                },
                pwire::Allocation {
                    name: "old-b".into(),
                    nbytes: 256,
                    ..Default::default()
                },
                pwire::Allocation {
                    name: "old-gone".into(),
                    nbytes: 512,
                    ..Default::default()
                },
            ],
            initializers: vec![
                pwire::Initializer {
                    allocation: "old-a".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: stable_id.clone(),
                            offset: 0,
                            nbytes: 512,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "old-b".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: stable_id.clone(),
                            offset: 512,
                            nbytes: 256,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "old-gone".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: gone_id,
                            offset: 0,
                            nbytes: 512,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("a0", "g0", 0, 0, 256, vec![128], vec![1]),
                    prior_view("a1", "g0", 0, 256, 256, vec![128], vec![1]),
                    prior_view("b0", "g0", 1, 0, 256, vec![128], vec![1]),
                    prior_view("draft.gone", "draft", 2, 0, 256, vec![128], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        let output = test_rank_output(
            vec![
                wire::Allocation {
                    name: "new-left".into(),
                    nbytes: 512,
                    ..Default::default()
                },
                wire::Allocation {
                    name: "new-merged".into(),
                    nbytes: 512,
                    ..Default::default()
                },
            ],
            vec![
                rebuild_tensor("a0", "new-left", 128, vec![128], vec![1]),
                rebuild_tensor("a1", "new-merged", 0, vec![128], vec![1]),
                rebuild_tensor("b0", "new-merged", 256, vec![128], vec![1]),
            ],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 768,
                spans: vec![
                    weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "new-left".into(),
                        destination_offset: 128,
                        nbytes: 256,
                    },
                    weight_payload::PayloadSpan {
                        payload_offset: 256,
                        allocation: "new-merged".into(),
                        destination_offset: 0,
                        nbytes: 512,
                    },
                ],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![
                payload_view("a0", "g0", "stable"),
                payload_view("a1", "g0", "stable"),
                payload_view("b0", "g0", "stable"),
            ],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].spans.len(), 2);
        assert_eq!(groups[0].spans[0].allocation, "new-left");
        assert_eq!(groups[0].spans[0].destination_offset, 128);
        assert_eq!(groups[0].spans[0].source_offset, 0);
        assert_eq!(groups[0].spans[0].nbytes, 256);
        assert_eq!(groups[0].spans[1].allocation, "new-merged");
        assert_eq!(groups[0].spans[1].destination_offset, 0);
        assert_eq!(groups[0].spans[1].source_offset, 256);
        assert_eq!(groups[0].spans[1].nbytes, 512);
    }

    #[test]
    fn map_groups_rebinds_strided_view_without_stealing_inter_row_holes() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x44u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 512,
            }])
            .unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-strided".into(),
                nbytes: 256,
                ..Default::default()
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "old-strided".into(),
                    destination_offset: 64,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: payload_id.clone(),
                            offset: 0,
                            nbytes: 80,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "old-strided".into(),
                    destination_offset: 80,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: payload_id.clone(),
                            offset: 256,
                            nbytes: 16,
                        }),
                        role: pwire::PayloadRole::InitialState as i32,
                    }),
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view(
                    "strided.w",
                    "g-strided",
                    0,
                    64,
                    80,
                    vec![3, 8],
                    vec![16, 1],
                )],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        let output = test_rank_output(
            vec![wire::Allocation {
                name: "new-strided".into(),
                nbytes: 256,
                ..Default::default()
            }],
            vec![rebuild_tensor(
                "strided.w",
                "new-strided",
                128,
                vec![3, 8],
                vec![16, 1],
            )],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g-strided".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 48,
                spans: vec![
                    weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "new-strided".into(),
                        destination_offset: 128,
                        nbytes: 16,
                    },
                    weight_payload::PayloadSpan {
                        payload_offset: 16,
                        allocation: "new-strided".into(),
                        destination_offset: 160,
                        nbytes: 16,
                    },
                    weight_payload::PayloadSpan {
                        payload_offset: 32,
                        allocation: "new-strided".into(),
                        destination_offset: 192,
                        nbytes: 16,
                    },
                ],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![payload_view("strided.w", "g-strided", "stable")],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        let spans = &groups[0].spans;
        assert_eq!(spans.len(), 3);
        assert_eq!(
            spans
                .iter()
                .map(|s| (s.destination_offset, s.source_offset, s.nbytes))
                .collect::<Vec<_>>(),
            vec![(128, 0, 16), (160, 32, 16), (192, 64, 16)]
        );
    }

    #[test]
    fn map_groups_deduplicates_tied_aliases_supports_untying_and_rejects_conflicts() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x45u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 512,
            }])
            .unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-embed".into(),
                nbytes: 512,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-embed".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 512,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("embed", "embed", 0, 0, 256, vec![128], vec![1]),
                    prior_view("lm_head", "embed", 0, 0, 256, vec![128], vec![1]),
                    prior_view("other", "embed", 0, 256, 256, vec![128], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let views = WeightPayloadSources {
            views: vec![
                payload_view("embed", "embed", "stable"),
                payload_view("lm_head", "embed", "stable"),
                payload_view("other", "embed", "stable"),
            ],
            ..Default::default()
        };

        let tied_output = test_rank_output(
            vec![wire::Allocation {
                name: "new-embed".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("embed", "new-embed", 128, vec![128], vec![1]),
                rebuild_tensor("lm_head", "new-embed", 128, vec![128], vec![1]),
            ],
        );
        let tied_catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "embed".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 256,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-embed".into(),
                    destination_offset: 128,
                    nbytes: 256,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let tied =
            super::map_groups(&previous, &payloads, &tied_output, &tied_catalog, &views).unwrap();
        assert_eq!(tied.len(), 1);
        assert_eq!(tied[0].spans.len(), 1);
        assert_eq!(tied[0].spans[0].destination_offset, 128);
        assert_eq!(tied[0].spans[0].source_offset, 0);
        assert_eq!(tied[0].spans[0].nbytes, 256);

        let untied_output = test_rank_output(
            vec![wire::Allocation {
                name: "new-embed".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("embed", "new-embed", 0, vec![128], vec![1]),
                rebuild_tensor("lm_head", "new-embed", 256, vec![128], vec![1]),
            ],
        );
        let untied_catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "embed".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 512,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-embed".into(),
                    destination_offset: 0,
                    nbytes: 512,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let untied =
            super::map_groups(&previous, &payloads, &untied_output, &untied_catalog, &views)
                .unwrap();
        assert_eq!(untied.len(), 1);
        assert_eq!(untied[0].spans.len(), 2);
        assert_eq!(
            untied[0]
                .spans
                .iter()
                .map(|s| (s.destination_offset, s.source_offset, s.nbytes))
                .collect::<Vec<_>>(),
            vec![(0, 0, 256), (256, 0, 256)]
        );

        let conflict_output = test_rank_output(
            vec![wire::Allocation {
                name: "new-embed".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("embed", "new-embed", 0, vec![128], vec![1]),
                rebuild_tensor("other", "new-embed", 128, vec![128], vec![1]),
            ],
        );
        let conflict_catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "embed".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 384,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-embed".into(),
                    destination_offset: 0,
                    nbytes: 384,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let err = super::map_groups(
            &previous,
            &payloads,
            &conflict_output,
            &conflict_catalog,
            &views,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("reused weight views conflict"),
            "{err}"
        );
    }

    #[test]
    fn map_groups_preserves_zero_elided_blocks_across_independent_moves() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x46u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 65536,
            }])
            .unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-zero".into(),
                nbytes: 196608,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-zero".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 65536,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("v_partial", "g0", 0, 0, 131072, vec![65536], vec![1]),
                    prior_view("v_zero", "g1", 0, 131072, 65536, vec![32768], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        let output = test_rank_output(
            vec![wire::Allocation {
                name: "new-zero".into(),
                nbytes: 262144,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("v_partial", "new-zero", 65536, vec![65536], vec![1]),
                rebuild_tensor("v_zero", "new-zero", 0, vec![32768], vec![1]),
            ],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![
                weight_payload::WeightGroupPayload {
                    name: "g0".into(),
                    storage: weight_payload::StorageClass::Stable,
                    nbytes: 131072,
                    spans: vec![weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "new-zero".into(),
                        destination_offset: 65536,
                        nbytes: 131072,
                    }],
                },
                weight_payload::WeightGroupPayload {
                    name: "g1".into(),
                    storage: weight_payload::StorageClass::Stable,
                    nbytes: 65536,
                    spans: vec![weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "new-zero".into(),
                        destination_offset: 0,
                        nbytes: 65536,
                    }],
                },
            ],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![
                payload_view("v_partial", "g0", "stable"),
                payload_view("v_zero", "g1", "stable"),
            ],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "g0");
        assert_eq!(groups[0].spans.len(), 1);
        assert_eq!(groups[0].spans[0].destination_offset, 65536);
        assert_eq!(groups[0].spans[0].source_offset, 0);
        assert_eq!(groups[0].spans[0].nbytes, 65536);
    }

    #[test]
    fn map_groups_rejects_non_weight_or_strided_overlap_and_uncovered_catalog_spans() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x47u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 512,
            }])
            .unwrap();

        let base_output = test_rank_output(
            vec![wire::Allocation {
                name: "new-a".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![rebuild_tensor("w0", "new-a", 0, vec![128], vec![1])],
        );
        let base_catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 256,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-a".into(),
                    destination_offset: 0,
                    nbytes: 256,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![payload_view("w0", "g0", "stable")],
            ..Default::default()
        };

        let prev_non_weight = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-a".into(),
                nbytes: 256,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-a".into(),
                destination_offset: 128,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 64,
                    }),
                    role: pwire::PayloadRole::InitialState as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view("w0", "g0", 0, 0, 256, vec![128], vec![1])],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let err =
            super::map_groups(&prev_non_weight, &payloads, &base_output, &base_catalog, &views)
                .unwrap_err();
        assert!(
            err.to_string().contains("overlaps non-weight initial state"),
            "{err}"
        );

        let prev_strided = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-a".into(),
                nbytes: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 16,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "old-a".into(),
                    destination_offset: 192,
                    destination_stride: 16,
                    source_offset: 0,
                    nbytes: 16,
                    ..Default::default()
                }],
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view("w0", "g0", 0, 0, 256, vec![128], vec![1])],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let err =
            super::map_groups(&prev_strided, &payloads, &base_output, &base_catalog, &views)
                .unwrap_err();
        assert!(
            err.to_string().contains("overlaps a strided initializer"),
            "{err}"
        );

        let prev_valid = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-a".into(),
                nbytes: 256,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-a".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 256,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view("w0", "g0", 0, 0, 256, vec![128], vec![1])],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let uncovered_catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 384,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-a".into(),
                    destination_offset: 0,
                    nbytes: 384,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let err = super::map_groups(
            &prev_valid,
            &payloads,
            &base_output,
            &uncovered_catalog,
            &views,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("has no matching retained weight view"),
            "{err}"
        );

        // Non-overlapping strided initializer in the same cached allocation must NOT reject reuse.
        let mut prev_disjoint_strided = prev_valid.clone();
        prev_disjoint_strided.allocations[0].nbytes = 512;
        prev_disjoint_strided
            .strided_initializers
            .push(pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id,
                        offset: 0,
                        nbytes: 64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 16,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "old-a".into(),
                    destination_offset: 256,
                    destination_stride: 64,
                    source_offset: 0,
                    nbytes: 16,
                    ..Default::default()
                }],
            });
        let ok = super::map_groups(
            &prev_disjoint_strided,
            &payloads,
            &base_output,
            &base_catalog,
            &views,
        )
        .unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].spans.len(), 1);
        assert_eq!(ok[0].spans[0].nbytes, 256);
    }

    #[test]
    fn map_groups_preserves_stable_and_tuned_separation_and_rejects_multi_payload_group() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let stable_id = vec![0x48u8; 32];
        let tuned_id = vec![0x49u8; 32];
        let other_stable_id = vec![0x4au8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[
                pwire::PayloadDescriptor {
                    id: stable_id.clone(),
                    nbytes: 256,
                },
                pwire::PayloadDescriptor {
                    id: tuned_id.clone(),
                    nbytes: 256,
                },
                pwire::PayloadDescriptor {
                    id: other_stable_id.clone(),
                    nbytes: 256,
                },
            ])
            .unwrap();

        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-mixed".into(),
                nbytes: 512,
                ..Default::default()
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "old-mixed".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: stable_id.clone(),
                            offset: 0,
                            nbytes: 256,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "old-mixed".into(),
                    destination_offset: 256,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: tuned_id.clone(),
                            offset: 0,
                            nbytes: 256,
                        }),
                        role: pwire::PayloadRole::TunedWeights as i32,
                    }),
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("w.stable", "layer-0", 0, 0, 256, vec![128], vec![1]),
                    prior_view("w.tuned", "layer-0", 0, 256, 256, vec![128], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        let output = test_rank_output(
            vec![
                wire::Allocation {
                    name: "new-stable".into(),
                    nbytes: 512,
                    ..Default::default()
                },
                wire::Allocation {
                    name: "new-tuned".into(),
                    nbytes: 512,
                    ..Default::default()
                },
            ],
            vec![
                rebuild_tensor("w.stable", "new-stable", 64, vec![128], vec![1]),
                rebuild_tensor("w.tuned", "new-tuned", 192, vec![128], vec![1]),
            ],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![
                weight_payload::WeightGroupPayload {
                    name: "layer-0".into(),
                    storage: weight_payload::StorageClass::Stable,
                    nbytes: 256,
                    spans: vec![weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "new-stable".into(),
                        destination_offset: 64,
                        nbytes: 256,
                    }],
                },
                weight_payload::WeightGroupPayload {
                    name: "layer-0:tuned".into(),
                    storage: weight_payload::StorageClass::Tuned,
                    nbytes: 256,
                    spans: vec![weight_payload::PayloadSpan {
                        payload_offset: 0,
                        allocation: "new-tuned".into(),
                        destination_offset: 192,
                        nbytes: 256,
                    }],
                },
            ],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![
                payload_view("w.stable", "layer-0", "stable"),
                payload_view("w.tuned", "layer-0", "tuned"),
            ],
            ..Default::default()
        };
        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].name, "layer-0");
        assert_eq!(groups[0].storage, "stable");
        assert_eq!(groups[0].payload_id, stable_id);
        assert_eq!(groups[0].spans[0].allocation, "new-stable");
        assert_eq!(groups[0].spans[0].destination_offset, 64);
        assert_eq!(groups[1].name, "layer-0:tuned");
        assert_eq!(groups[1].storage, "tuned");
        assert_eq!(groups[1].payload_id, tuned_id);
        assert_eq!(groups[1].spans[0].allocation, "new-tuned");
        assert_eq!(groups[1].spans[0].destination_offset, 192);

        let multi_prev = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-a".into(),
                nbytes: 512,
                ..Default::default()
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "old-a".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: stable_id,
                            offset: 0,
                            nbytes: 256,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "old-a".into(),
                    destination_offset: 256,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: other_stable_id,
                            offset: 0,
                            nbytes: 256,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("v0", "layer-0", 0, 0, 256, vec![128], vec![1]),
                    prior_view("v1", "layer-0", 0, 256, 256, vec![128], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let multi_out = test_rank_output(
            vec![wire::Allocation {
                name: "new-a".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("v0", "new-a", 0, vec![128], vec![1]),
                rebuild_tensor("v1", "new-a", 256, vec![128], vec![1]),
            ],
        );
        let multi_cat = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "layer-0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 512,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-a".into(),
                    destination_offset: 0,
                    nbytes: 512,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let multi_views = WeightPayloadSources {
            views: vec![
                payload_view("v0", "layer-0", "stable"),
                payload_view("v1", "layer-0", "stable"),
            ],
            ..Default::default()
        };
        let err =
            super::map_groups(&multi_prev, &payloads, &multi_out, &multi_cat, &multi_views)
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("cached weight group uses multiple payload objects"),
            "{err}"
        );
    }

    #[test]
    fn map_groups_ignores_rebuild_views_excluded_from_declared_weight_payload() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x4bu8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 512,
            }])
            .unwrap();
        // Prior core has dense weight `w0` [0..256) plus strided-initialized `s0` [256..320).
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-a".into(),
                nbytes: 512,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-a".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 256,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 256,
                        nbytes: 64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 16,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "old-a".into(),
                    destination_offset: 256,
                    destination_stride: 16,
                    source_offset: 0,
                    nbytes: 16,
                    ..Default::default()
                }],
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("w0", "g0", 0, 0, 256, vec![128], vec![1]),
                    prior_view("s0", "", 0, 256, 64, vec![32], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        // Current export keeps both `w0` and `s0` in `rebuild_weights`, while `s0` was
        // excluded from `views.views` / `catalog.groups` (handled by strided initializers).
        let output = test_rank_output(
            vec![wire::Allocation {
                name: "new-a".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("w0", "new-a", 128, vec![128], vec![1]),
                rebuild_tensor("s0", "new-a", 384, vec![32], vec![1]),
            ],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 256,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-a".into(),
                    destination_offset: 128,
                    nbytes: 256,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: vec![payload_view("w0", "g0", "stable")],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].spans.len(), 1);
        assert_eq!(groups[0].spans[0].destination_offset, 128);
        assert_eq!(groups[0].spans[0].source_offset, 0);
        assert_eq!(groups[0].spans[0].nbytes, 256);
    }

    #[test]
    fn reuse_weights_publishes_split_and_reordered_views_without_reading_cached_payloads()
    -> super::Result<()> {
        use std::fs;
        use std::path::Path;

        use super::super::{
            Allocation, CaptureRequest, FilePart, FileSource, RankOutput, WeightPayloadGroup,
            WeightPayloadSourceSpan, WeightPayloadSources, capture, core, protection, wire,
        };
        use helios_core::core::{PayloadId, cache, reader, schema::wire as pwire};

        let dir = tempfile::tempdir()?;
        let root = cache::Root::open(dir.path().join("cache"))?;
        let stages = dir.path().join("stage");
        fs::create_dir_all(&stages)?;
        let signer = protection::Publisher::from_seed(
            &[7u8; 32],
            "example".into(),
            "https://huggingface.co/example/model".into(),
            false,
            None,
        )?;
        let profiles = serde_json::json!([{
            "namespace": signer.namespace,
            "name": "fixture",
            "public_key": signer.public_key(),
            "development": false,
        }])
        .to_string();

        let state_bytes = vec![0x55u8; 16];
        let cubin = b"cubin-bytes".to_vec();
        let graph = b"graph-bytes".to_vec();
        fs::write(stages.join("state-0.bin"), &state_bytes)?;
        fs::write(stages.join("cubin.bin"), &cubin)?;
        fs::write(stages.join("graph.bin"), &graph)?;
        let layer_bytes: Vec<u8> = (0u8..48).collect();
        let layer_id = PayloadId::of(&layer_bytes);
        root.insert_payload(layer_id, 48, std::io::Cursor::new(layer_bytes))?;
        let gone_bytes = vec![0x99u8; 32];
        let gone_id = PayloadId::of(&gone_bytes);
        root.insert_payload(gone_id, 32, std::io::Cursor::new(gone_bytes))?;

        let make_bundle = |allocations: Vec<wire::Allocation>,
                           tensors: Vec<wire::RebuildTensor>| {
            let mut bundle = wire::BundleIndex {
                architecture: vec![12, 0],
                context: Some(Default::default()),
                allocations,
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
                rebuild_weights: Some(wire::RebuildWeights {
                    version: 1,
                    tensors,
                    unavailable: vec![],
                }),
                ..Default::default()
            };
            bundle.resources.insert(
                "state-0.bin".into(),
                wire::Span {
                    offset: 0,
                    nbytes: state_bytes.len() as u64,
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
            bundle
        };
        let make_payload = || {
            vec![
                FilePart {
                    offset: 0,
                    source: FileSource {
                        path: stages.join("state-0.bin"),
                        offset: 0,
                        nbytes: state_bytes.len() as u64,
                    },
                },
                FilePart {
                    offset: 4096,
                    source: FileSource {
                        path: stages.join("cubin.bin"),
                        offset: 0,
                        nbytes: cubin.len() as u64,
                    },
                },
                FilePart {
                    offset: 8192,
                    source: FileSource {
                        path: stages.join("graph.bin"),
                        offset: 0,
                        nbytes: graph.len() as u64,
                    },
                },
            ]
        };

        let first_bundle = make_bundle(
            vec![
                wire::Allocation {
                    name: "old-arena".into(),
                    nbytes: 64,
                    alignment: 16,
                    address: Some(0x1000),
                    file: Some("state-0.bin".into()),
                    data_spans: vec![wire::Span {
                        offset: 48,
                        nbytes: 16,
                        filename: String::new(),
                    }],
                    ..Default::default()
                },
                wire::Allocation {
                    name: "old-gone".into(),
                    nbytes: 32,
                    alignment: 16,
                    address: Some(0x2000),
                    ..Default::default()
                },
            ],
            vec![
                wire::RebuildTensor {
                    name: "w0".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "old-arena".into(),
                        offset: 0,
                    }),
                    ..Default::default()
                },
                wire::RebuildTensor {
                    name: "draft.inline".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "old-arena".into(),
                        offset: 16,
                    }),
                    ..Default::default()
                },
                wire::RebuildTensor {
                    name: "w1".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "old-arena".into(),
                        offset: 32,
                    }),
                    ..Default::default()
                },
                wire::RebuildTensor {
                    name: "draft.gone".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "old-gone".into(),
                        offset: 0,
                    }),
                    ..Default::default()
                },
            ],
        );

        let first_rank = RankOutput {
            index: wire::ModelIndex {
                version: 4,
                contract: Some(Default::default()),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                preparation: Some(wire::PreparationManifest {
                    version: 1,
                    recipe: "fixture".into(),
                    checkpoint_repository: "fixture/model".into(),
                    checkpoint_revision: "rev-1".into(),
                    parameters: vec![
                        wire::PreparationParameter {
                            key: "online_mxfp8".into(),
                            scope: wire::PreparationParameterScope::TargetWeight as i32,
                            value: Some(wire::PreparationValue {
                                value: Some(wire::preparation_value::Value::BoolValue(false)),
                            }),
                        },
                        wire::PreparationParameter {
                            key: "online_mxfp8_scope".into(),
                            scope: wire::PreparationParameterScope::TargetWeight as i32,
                            value: Some(wire::PreparationValue {
                                value: Some(wire::preparation_value::Value::StringValue(
                                    "all".into(),
                                )),
                            }),
                        },
                    ],
                    ..Default::default()
                }),
                ranks: vec![first_bundle],
                ..Default::default()
            },
            payload: make_payload(),
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: Some(stages.clone()),
            weight_payload: Some(WeightPayloadSources {
                cached: vec![],
                engram: None,
                groups: vec![
                    WeightPayloadGroup {
                        name: "layer-0".into(),
                        storage: "stable".into(),
                        nbytes: 48,
                        payload_id: layer_id.as_bytes().to_vec(),
                        spans: vec![WeightPayloadSourceSpan {
                            allocation: "old-arena".into(),
                            destination_offset: 0,
                            source_offset: 0,
                            nbytes: 48,
                        }],
                    },
                    WeightPayloadGroup {
                        name: "draft-gone".into(),
                        storage: "stable".into(),
                        nbytes: 32,
                        payload_id: gone_id.as_bytes().to_vec(),
                        spans: vec![WeightPayloadSourceSpan {
                            allocation: "old-gone".into(),
                            destination_offset: 0,
                            source_offset: 0,
                            nbytes: 32,
                        }],
                    },
                ],
                views: vec![
                    payload_view("w0", "layer-0", "stable"),
                    payload_view("draft.inline", "layer-0", "stable"),
                    payload_view("w1", "layer-0", "stable"),
                    payload_view("draft.gone", "draft-gone", "stable"),
                ],
                initial_state: WeightPayloadGroup {
                    name: "initial-state".into(),
                    storage: "state".into(),
                    ..Default::default()
                },
                ..Default::default()
            }),
            hardware: Some("gb202".to_string()),
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            payload_leases: Default::default(),
        };

        core::publish_payload(
            Path::new(""),
            &[first_rank],
            vec![],
            None,
            &signer,
            Some(root.path().to_path_buf()),
            false,
            "directory",
        )?;

        let source = super::open_source(root.path(), "model", &profiles)?;
        let mut metadata = serde_json::to_value(&source.source)?;
        metadata["preparation_manifest"] = serde_json::json!({
            "version": 1,
            "recipe": "fixture",
            "checkpoint_repository": "fixture/model",
            "checkpoint_revision": "rev-1",
            "parameters": [
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": false}},
                {"key": "online_mxfp8_scope", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"string_value": "all"}}
            ]
        });

        let mut expected = super::parse_preparation(&metadata["preparation_manifest"])?;
        let select = |manifest: &wire::PreparationManifest, size, arch: &[i32]| {
            super::Source::select_deployment(&source.catalog, manifest, size, arch)
        };
        select(&expected, 1, &[12, 0])?;
        assert!(select(&expected, 2, &[12, 0]).is_err());
        assert!(select(&expected, 1, &[9, 0]).is_err());
        expected.parameters.push(wire::PreparationParameter {
            key: "speculation.method".into(),
            scope: wire::PreparationParameterScope::DraftWeight as i32,
            value: Some(wire::PreparationValue {
                value: Some(wire::preparation_value::Value::StringValue("dfly2".into())),
            }),
        });
        assert!(select(&expected, 1, &[12, 0]).is_err());

        let second_bundle = make_bundle(
            vec![
                wire::Allocation {
                    name: "split-a".into(),
                    nbytes: 64,
                    alignment: 16,
                    address: Some(0x3000),
                    file: Some("state-0.bin".into()),
                    data_spans: vec![wire::Span {
                        offset: 48,
                        nbytes: 16,
                        filename: String::new(),
                    }],
                    ..Default::default()
                },
                wire::Allocation {
                    name: "split-b".into(),
                    nbytes: 64,
                    alignment: 16,
                    address: Some(0x4000),
                    ..Default::default()
                },
            ],
            vec![
                wire::RebuildTensor {
                    name: "w1".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "split-a".into(),
                        offset: 32,
                    }),
                    ..Default::default()
                },
                wire::RebuildTensor {
                    name: "w0".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    storage: Some(wire::Reference {
                        allocation: "split-b".into(),
                        offset: 16,
                    }),
                    ..Default::default()
                },
            ],
        );

        let mut second_rank = RankOutput {
            index: wire::ModelIndex {
                version: 4,
                contract: Some(Default::default()),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                ranks: vec![second_bundle],
                ..Default::default()
            },
            payload: make_payload(),
            allocations: vec![
                Allocation {
                    name: "split-a".into(),
                    address: 0x3000,
                    nbytes: 64,
                    alignment: 16,
                    initialize: "snapshot".into(),
                    relocations: vec![],
                    preserve_address: true,
                    memory: "device".into(),
                    snapshot_spans: Some(vec![(32, 32)]),
                    sizing: None,
                },
                Allocation {
                    name: "split-b".into(),
                    address: 0x4000,
                    nbytes: 64,
                    alignment: 16,
                    initialize: "snapshot".into(),
                    relocations: vec![],
                    preserve_address: true,
                    memory: "device".into(),
                    snapshot_spans: Some(vec![(16, 16)]),
                    sizing: None,
                },
            ],
            module_globals: vec![],
            external: vec![],
            staging: Some(stages.clone()),
            weight_payload: None,
            hardware: Some("gb202".to_string()),
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            payload_leases: Default::default(),
        };

        let request: CaptureRequest = serde_json::from_value(serde_json::json!({
            "path": stages.join("rank.json"),
            "context": 0,
            "graphs": [],
            "allocations": [],
            "numeric": [[0x3020, 0x3030], [0x4010, 0x4020]],
            "weight_payload": {
                "version": 1,
                "views": [
                    {"name": "w1", "group": "layer-0", "storage": "stable", "element_bytes": 1, "shape": [16], "stride": [1], "address": 0x3020},
                    {"name": "w0", "group": "layer-0", "storage": "stable", "element_bytes": 1, "shape": [16], "stride": [1], "address": 0x4010},
                ]
            },
            "options": {"cache": root.path(), "no_weights": true, "reuse_weights": metadata},
        }))?;
        let reused = capture::resolve_staged_weight_payload(&request, &mut second_rank)?.unwrap();
        assert_eq!(reused.groups.len(), 1);
        assert_eq!(reused.groups[0].payload_id, layer_id.as_bytes());
        assert_eq!(
            reused.groups[0]
                .spans
                .iter()
                .map(|s| (
                    s.allocation.as_str(),
                    s.destination_offset,
                    s.source_offset,
                    s.nbytes
                ))
                .collect::<Vec<_>>(),
            vec![("split-a", 32, 32, 16), ("split-b", 16, 0, 16)]
        );
        second_rank.weight_payload = Some(reused);

        let watched = vec![root.payload(layer_id)?.unwrap().path().to_path_buf()];
        let publish = || {
            core::publish_payload(
                Path::new(""),
                &[second_rank.clone()],
                vec![],
                None,
                &signer,
                Some(root.path().to_path_buf()),
                true,
                "directory",
            )
        };
        #[cfg(unix)]
        let (second, bytes_read) =
            helios_core::core::container::count_payload_reads(&watched, publish);
        #[cfg(not(unix))]
        let second = publish();
        let second = second?;
        #[cfg(unix)]
        assert_eq!(
            bytes_read, 0,
            "cached weights must not be read when rebinding moved views"
        );

        let entry = root.entry(
            second["model"].as_str().unwrap(),
            second["entry"].as_str().unwrap(),
        )?;
        let meta = reader::Metadata::open(entry.directory())?;
        let key = helios_core::runtime_core::Publisher {
            namespace: signer.namespace.clone(),
            name: signer.namespace.clone(),
            public_key: signer.public_key().try_into().unwrap(),
            development: false,
        };
        let verified = helios_core::core::protection::verify_with_bodies(
            &meta.envelope,
            Some(meta.body_store()),
            std::slice::from_ref(&key),
            helios_core::core::protection::Selection::Deployment {
                deployment: 0,
                rank: Some(0),
            },
        )?;
        let rank_body = verified.rank(0).unwrap();
        let weight_inits: Vec<_> = rank_body
            .initializers
            .iter()
            .filter_map(|init| {
                let source = init.source.as_ref()?;
                if source.role != pwire::PayloadRole::Weights as i32 {
                    return None;
                }
                let slice = source.slice.as_ref()?;
                Some((
                    init.allocation.as_str(),
                    init.destination_offset,
                    slice.payload_id.as_slice(),
                    slice.offset,
                    slice.nbytes,
                ))
            })
            .collect();
        assert_eq!(
            weight_inits,
            vec![
                ("split-a", 32, layer_id.as_bytes().as_slice(), 32, 16),
                ("split-b", 16, layer_id.as_bytes().as_slice(), 0, 16),
            ]
        );
        Ok(())
    }

    #[test]
    fn map_groups_rejects_full_and_partial_zero_elision_alias_conflicts_and_deduplicates_tied_zeros()
    {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x4cu8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 131072,
            }])
            .unwrap();

        // Full zero-elided `z0` [0..65536) and `z1` [65536..131072), plus stored `nz` [131072..196608).
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-a".into(),
                nbytes: 196608,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-a".into(),
                destination_offset: 131072,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 65536,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("z0", "g0", 0, 0, 65536, vec![32768], vec![1]),
                    prior_view("z1", "g0", 0, 65536, 65536, vec![32768], vec![1]),
                    prior_view("nz", "g0", 0, 131072, 65536, vec![32768], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let single_catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 65536,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-a".into(),
                    destination_offset: 0,
                    nbytes: 65536,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };

        // 1. Aliasing zero-elided `z0` onto stored `nz` must fail closed.
        let full_conflict = test_rank_output(
            vec![wire::Allocation {
                name: "new-a".into(),
                nbytes: 65536,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("z0", "new-a", 0, vec![32768], vec![1]),
                rebuild_tensor("nz", "new-a", 0, vec![32768], vec![1]),
            ],
        );
        let views_conflict = WeightPayloadSources {
            views: vec![
                payload_view("z0", "g0", "stable"),
                payload_view("nz", "g0", "stable"),
            ],
            ..Default::default()
        };
        let err = super::map_groups(
            &previous,
            &payloads,
            &full_conflict,
            &single_catalog,
            &views_conflict,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("reused weight views conflict"),
            "{err}"
        );

        // 2. Aliasing two zero-elided views (`z0` and `z1`) deduplicates cleanly.
        let tied_zeros = test_rank_output(
            vec![wire::Allocation {
                name: "new-a".into(),
                nbytes: 65536,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("z0", "new-a", 0, vec![32768], vec![1]),
                rebuild_tensor("z1", "new-a", 0, vec![32768], vec![1]),
            ],
        );
        let views_zeros = WeightPayloadSources {
            views: vec![
                payload_view("z0", "g0", "stable"),
                payload_view("z1", "g0", "stable"),
            ],
            ..Default::default()
        };
        let ok = super::map_groups(
            &previous,
            &payloads,
            &tied_zeros,
            &single_catalog,
            &views_zeros,
        )
        .unwrap();
        assert!(ok.is_empty());

        // 3. Partial zero-elision conflict: `partial` is stored [0..65536) + zero [65536..131072),
        //    `full` is stored [0..131072) -> aliasing them must fail closed on [65536..131072).
        let prev_partial = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-p".into(),
                nbytes: 262144,
                ..Default::default()
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "old-p".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: payload_id.clone(),
                            offset: 0,
                            nbytes: 65536,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "old-p".into(),
                    destination_offset: 131072,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id,
                            offset: 0,
                            nbytes: 131072,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("partial", "g0", 0, 0, 131072, vec![65536], vec![1]),
                    prior_view("full", "g0", 0, 131072, 131072, vec![65536], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let partial_out = test_rank_output(
            vec![wire::Allocation {
                name: "new-p".into(),
                nbytes: 131072,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("partial", "new-p", 0, vec![65536], vec![1]),
                rebuild_tensor("full", "new-p", 0, vec![65536], vec![1]),
            ],
        );
        let partial_cat = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 131072,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-p".into(),
                    destination_offset: 0,
                    nbytes: 131072,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let partial_views = WeightPayloadSources {
            views: vec![
                payload_view("partial", "g0", "stable"),
                payload_view("full", "g0", "stable"),
            ],
            ..Default::default()
        };
        let err = super::map_groups(
            &prev_partial,
            &payloads,
            &partial_out,
            &partial_cat,
            &partial_views,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("reused weight views conflict at new-p[65536..131072]"),
            "{err}"
        );
    }

    #[test]
    fn map_groups_returns_empty_when_all_views_are_excluded_from_declared_weight_payload() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x4du8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 64,
            }])
            .unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-strided".into(),
                nbytes: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id,
                        offset: 0,
                        nbytes: 64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 16,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "old-strided".into(),
                    destination_offset: 0,
                    destination_stride: 16,
                    source_offset: 0,
                    nbytes: 16,
                    ..Default::default()
                }],
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view("s0", "", 0, 0, 64, vec![32], vec![1])],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let output = test_rank_output(
            vec![wire::Allocation {
                name: "new-strided".into(),
                nbytes: 256,
                ..Default::default()
            }],
            vec![rebuild_tensor("s0", "new-strided", 0, vec![32], vec![1])],
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![],
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources::default();
        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert!(groups.is_empty());
    }

    #[test]
    fn map_groups_rebinds_tied_storage_shared_across_distinct_semantic_groups() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x4eu8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 256,
            }])
            .unwrap();
        // `a.embed` belongs to group `misc` while `b.head` belongs to group `layer-0`,
        // both aliasing [0..256) (for example target embedding shared with a draft layer).
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-tied".into(),
                nbytes: 256,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-tied".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 256,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    prior_view("a.embed", "misc", 0, 0, 256, vec![128], vec![1]),
                    prior_view("b.head", "layer-0", 0, 0, 256, vec![128], vec![1]),
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let output = test_rank_output(
            vec![wire::Allocation {
                name: "new-tied".into(),
                nbytes: 512,
                ..Default::default()
            }],
            vec![
                rebuild_tensor("a.embed", "new-tied", 128, vec![128], vec![1]),
                rebuild_tensor("b.head", "new-tied", 128, vec![128], vec![1]),
            ],
        );
        // `weight_payload::extract` assigns the shared bytes to primary owner `misc`.
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "misc".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 256,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-tied".into(),
                    destination_offset: 128,
                    nbytes: 256,
                }],
            }],
            state: empty_state(),
            aliases: vec![weight_payload::WeightAlias {
                name: "b.head".into(),
                of: "a.embed".into(),
            }],
        };
        let views = WeightPayloadSources {
            views: vec![
                payload_view("a.embed", "misc", "stable"),
                payload_view("b.head", "layer-0", "stable"),
            ],
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "misc");
        assert_eq!(groups[0].payload_id, payload_id);
        assert_eq!(groups[0].spans.len(), 1);
        assert_eq!(groups[0].spans[0].allocation, "new-tied");
        assert_eq!(groups[0].spans[0].destination_offset, 128);
        assert_eq!(groups[0].spans[0].source_offset, 0);
        assert_eq!(groups[0].spans[0].nbytes, 256);
    }

    #[test]
    fn map_groups_handles_many_strided_runs_and_groups_in_subquadratic_time() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        // 16,384 non-contiguous strided runs (16 bytes each, 32-byte stride -> 524,288 bytes)
        // plus 64 sibling groups sharing the same persistent allocation.
        let run_count: u64 = 16_384;
        let run_bytes: u64 = 16;
        let stride_bytes: u64 = 32;
        let strided_extent = (run_count - 1) * stride_bytes + run_bytes;
        let sibling_count: u64 = 64;
        let sibling_bytes: u64 = 64;
        let total_old = strided_extent + sibling_count * sibling_bytes + 64;

        let strided_id = vec![0x4fu8; 32];
        let mut payloads = Catalog::new();
        let mut descriptors = vec![pwire::PayloadDescriptor {
            id: strided_id.clone(),
            nbytes: strided_extent,
        }];
        let mut prior_views = vec![prior_view(
            "big.strided",
            "g-big",
            0,
            0,
            strided_extent,
            vec![run_count, run_bytes / 2],
            vec![stride_bytes / 2, 1],
        )];
        let mut previous_inits = vec![pwire::Initializer {
            allocation: "old-arena".into(),
            destination_offset: 0,
            source: Some(pwire::PayloadUse {
                slice: Some(pwire::PayloadSlice {
                    payload_id: strided_id.clone(),
                    offset: 0,
                    nbytes: strided_extent,
                }),
                role: pwire::PayloadRole::Weights as i32,
            }),
        }];

        let strided_new_base: u64 = 64;
        let mut rebuild_tensors = vec![rebuild_tensor(
            "big.strided",
            "new-arena",
            strided_new_base,
            vec![run_count, run_bytes / 2],
            vec![stride_bytes / 2, 1],
        )];
        let mut strided_spans = Vec::with_capacity(run_count as usize);
        for i in 0..run_count {
            strided_spans.push(weight_payload::PayloadSpan {
                payload_offset: i * run_bytes,
                allocation: "new-arena".into(),
                destination_offset: strided_new_base + i * stride_bytes,
                nbytes: run_bytes,
            });
        }
        let mut catalog_groups = vec![weight_payload::WeightGroupPayload {
            name: "g-big".into(),
            storage: weight_payload::StorageClass::Stable,
            nbytes: run_count * run_bytes,
            spans: strided_spans,
        }];
        let mut payload_views = vec![payload_view("big.strided", "g-big", "stable")];

        let sibling_old_base = strided_extent + 64;
        let sibling_new_base = strided_new_base + strided_extent + 64;
        for s in 0..sibling_count {
            let mut id = vec![0x50u8; 32];
            id[0] = (s as u8).wrapping_add(1);
            descriptors.push(pwire::PayloadDescriptor {
                id: id.clone(),
                nbytes: sibling_bytes,
            });
            let gname = format!("sibling-{s:03}");
            let vname = format!("sib.{s}");
            let old_off = sibling_old_base + s * sibling_bytes;
            let new_off = sibling_new_base + (sibling_count - 1 - s) * sibling_bytes;
            prior_views.push(prior_view(
                &vname,
                &gname,
                0,
                old_off,
                sibling_bytes,
                vec![sibling_bytes / 2],
                vec![1],
            ));
            previous_inits.push(pwire::Initializer {
                allocation: "old-arena".into(),
                destination_offset: old_off,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: id,
                        offset: 0,
                        nbytes: sibling_bytes,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            });
            rebuild_tensors.push(rebuild_tensor(
                &vname,
                "new-arena",
                new_off,
                vec![sibling_bytes / 2],
                vec![1],
            ));
            catalog_groups.push(weight_payload::WeightGroupPayload {
                name: gname.clone(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: sibling_bytes,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-arena".into(),
                    destination_offset: new_off,
                    nbytes: sibling_bytes,
                }],
            });
            payload_views.push(payload_view(&vname, &gname, "stable"));
        }

        payloads.insert_all(&descriptors).unwrap();
        let previous = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-arena".into(),
                nbytes: total_old,
                ..Default::default()
            }],
            initializers: previous_inits,
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: prior_views,
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let output = test_rank_output(
            vec![wire::Allocation {
                name: "new-arena".into(),
                nbytes: sibling_new_base + sibling_count * sibling_bytes,
                ..Default::default()
            }],
            rebuild_tensors,
        );
        let catalog = weight_payload::WeightPayloadCatalog {
            groups: catalog_groups,
            state: empty_state(),
            aliases: vec![],
        };
        let views = WeightPayloadSources {
            views: payload_views,
            ..Default::default()
        };

        let groups = super::map_groups(&previous, &payloads, &output, &catalog, &views).unwrap();
        assert_eq!(groups.len(), (sibling_count + 1) as usize);
        let big = groups.iter().find(|g| g.name == "g-big").unwrap();
        assert_eq!(big.payload_id, strided_id);
        assert_eq!(big.spans.len(), run_count as usize);
        assert_eq!(big.spans[0].destination_offset, strided_new_base);
        assert_eq!(big.spans[0].source_offset, 0);
        assert_eq!(big.spans[0].nbytes, run_bytes);
        let last = big.spans.last().unwrap();
        assert_eq!(
            last.destination_offset,
            strided_new_base + (run_count - 1) * stride_bytes
        );
        assert_eq!(last.source_offset, (run_count - 1) * stride_bytes);
        assert_eq!(last.nbytes, run_bytes);
    }

    #[test]
    fn map_groups_checks_3d_strided_inner_slices_without_false_positives_in_inner_holes() {
        use super::super::{WeightPayloadSources, weight_payload, wire};
        use helios_core::core::schema::{Catalog, wire as pwire};

        let payload_id = vec![0x51u8; 32];
        let mut payloads = Catalog::new();
        payloads
            .insert_all(&[pwire::PayloadDescriptor {
                id: payload_id.clone(),
                nbytes: 512,
            }])
            .unwrap();
        // 3D StridedField: 2 outer records at stride 128 starting at offset 0.
        // Each outer record has inner_count=3, inner_destination_stride=32, nbytes=16:
        //   record 0 slices: [0..16), [32..48), [64..80); inner holes: [16..32), [48..64)
        //   record 1 slices: [128..144), [160..176), [192..208); inner holes: [144..160), [176..192)
        let strided = pwire::StridedInitializer {
            source: Some(pwire::PayloadUse {
                slice: Some(pwire::PayloadSlice {
                    payload_id: payload_id.clone(),
                    offset: 0,
                    nbytes: 192,
                }),
                role: pwire::PayloadRole::Weights as i32,
            }),
            record_stride: 96,
            record_count: 2,
            fields: vec![pwire::StridedField {
                allocation: "old-3d".into(),
                destination_offset: 0,
                destination_stride: 128,
                source_offset: 0,
                nbytes: 16,
                inner_count: 3,
                inner_source_stride: 32,
                inner_destination_stride: 32,
            }],
        };

        // 1. Retained view sitting strictly in inner hole [16..32) succeeds.
        let prev_hole = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-3d".into(),
                nbytes: 256,
                ..Default::default()
            }],
            initializers: vec![pwire::Initializer {
                allocation: "old-3d".into(),
                destination_offset: 16,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 256,
                        nbytes: 16,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            strided_initializers: vec![strided.clone()],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view("w.hole", "g0", 0, 16, 16, vec![8], vec![1])],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let out_hole = test_rank_output(
            vec![wire::Allocation {
                name: "new-3d".into(),
                nbytes: 64,
                ..Default::default()
            }],
            vec![rebuild_tensor("w.hole", "new-3d", 0, vec![8], vec![1])],
        );
        let cat_hole = weight_payload::WeightPayloadCatalog {
            groups: vec![weight_payload::WeightGroupPayload {
                name: "g0".into(),
                storage: weight_payload::StorageClass::Stable,
                nbytes: 16,
                spans: vec![weight_payload::PayloadSpan {
                    payload_offset: 0,
                    allocation: "new-3d".into(),
                    destination_offset: 0,
                    nbytes: 16,
                }],
            }],
            state: empty_state(),
            aliases: vec![],
        };
        let views_hole = WeightPayloadSources {
            views: vec![payload_view("w.hole", "g0", "stable")],
            ..Default::default()
        };
        let ok =
            super::map_groups(&prev_hole, &payloads, &out_hole, &cat_hole, &views_hole).unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].spans[0].source_offset, 256);
        assert_eq!(ok[0].spans[0].nbytes, 16);

        // 2. Retained view overlapping record 1 inner slice k=2 ([192..208)) fails closed.
        let prev_hit = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "old-3d".into(),
                nbytes: 256,
                ..Default::default()
            }],
            initializers: vec![],
            strided_initializers: vec![strided],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![prior_view("w.hit", "g0", 0, 192, 16, vec![8], vec![1])],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        let out_hit = test_rank_output(
            vec![wire::Allocation {
                name: "new-3d".into(),
                nbytes: 64,
                ..Default::default()
            }],
            vec![rebuild_tensor("w.hit", "new-3d", 0, vec![8], vec![1])],
        );
        let views_hit = WeightPayloadSources {
            views: vec![payload_view("w.hit", "g0", "stable")],
            ..Default::default()
        };
        let err =
            super::map_groups(&prev_hit, &payloads, &out_hit, &cat_hole, &views_hit).unwrap_err();
        assert!(
            err.to_string().contains("overlaps a strided initializer"),
            "{err}"
        );
    }
}
