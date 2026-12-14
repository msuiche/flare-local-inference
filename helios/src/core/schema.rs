/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Typed payload-core schema and bounded semantic validation.
//!
//! The generated Protobuf types describe signed payload identity, rank placement, initialization,
//! and execution geometry. Physical container placement is the separate, unsigned
//! [`wire::LocationSet`]. Every validator here is bounded: it checks sizes, identifier shapes,
//! arithmetic, and cross-references before any consumer allocates from the data.

use super::invalid;
use crate::Result;
use crate::runtime_core::wire as runtime;
use std::collections::{BTreeMap, BTreeSet};

pub mod wire {
    include!(concat!(env!("OUT_DIR"), "/flare.core.rs"));
}

/// One payload reference inside a [`wire::RankBody`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RankPayloadUse<'a> {
    Initializer(&'a wire::Initializer, Option<&'a wire::PayloadUse>),
    StridedInitializer(&'a wire::StridedInitializer, Option<&'a wire::PayloadUse>),
    ModuleGlobal(&'a wire::ModuleGlobal, Option<&'a wire::PayloadUse>),
    ExternalExtentDirectory(&'a wire::ExternalExtentTable, Option<&'a wire::PayloadUse>),
    ExternalExtentSegment(&'a wire::ExternalExtentTable, &'a wire::PayloadUse),
    ExecutableResource(&'a wire::ExecutableResource, Option<&'a wire::PayloadSlice>),
}

impl<'a> RankPayloadUse<'a> {
    /// Returns the typed `PayloadUse` for non-executable rank payload references.
    pub fn payload_use(self) -> Option<&'a wire::PayloadUse> {
        match self {
            Self::Initializer(_, use_)
            | Self::StridedInitializer(_, use_)
            | Self::ModuleGlobal(_, use_)
            | Self::ExternalExtentDirectory(_, use_) => use_,
            Self::ExternalExtentSegment(_, use_) => Some(use_),
            Self::ExecutableResource(..) => None,
        }
    }

    /// Returns the underlying `PayloadSlice` for any rank payload reference.
    pub fn slice(self) -> Option<&'a wire::PayloadSlice> {
        match self {
            Self::Initializer(_, use_)
            | Self::StridedInitializer(_, use_)
            | Self::ModuleGlobal(_, use_)
            | Self::ExternalExtentDirectory(_, use_) => {
                use_.and_then(|value| value.slice.as_ref())
            }
            Self::ExternalExtentSegment(_, use_) => use_.slice.as_ref(),
            Self::ExecutableResource(_, slice) => slice,
        }
    }
}

impl wire::RankBody {
    /// Visits every payload-bearing field of a rank body in deterministic order.
    pub fn visit_payload_uses(&self, mut visit: impl FnMut(RankPayloadUse<'_>)) {
        let _ = self.try_visit_payload_uses::<std::convert::Infallible>(|use_| {
            visit(use_);
            Ok(())
        });
    }

    /// Fallibly visits every payload-bearing field of a rank body in deterministic order.
    ///
    /// Destructuring every field of `RankBody` and its payload-bearing records without `..`
    /// ensures new fields in `core.proto` fail compilation until classified here.
    pub fn try_visit_payload_uses<E>(
        &self,
        mut visit: impl FnMut(RankPayloadUse<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let Self {
            rank: _,
            deployment_id: _,
            context: _,
            reservations: _,
            allocations: _,
            initializers,
            payloads: _,
            resources,
            modules,
            functions: _,
            graphs: _,
            events: _,
            peers: _,
            execution: _,
            roce: _,
            prepared_weights: _,
            compressed_prepared_weights: _,
            external_extents,
            strided_initializers,
        } = self;

        for initializer in initializers {
            let wire::Initializer {
                allocation: _,
                destination_offset: _,
                source,
            } = initializer;
            visit(RankPayloadUse::Initializer(initializer, source.as_ref()))?;
        }
        for strided in strided_initializers {
            let wire::StridedInitializer {
                source,
                record_stride: _,
                record_count: _,
                fields: _,
            } = strided;
            visit(RankPayloadUse::StridedInitializer(strided, source.as_ref()))?;
        }
        for module in modules {
            let wire::Module {
                name: _,
                cubin: _,
                globals,
            } = module;
            for global in globals {
                let wire::ModuleGlobal {
                    symbol: _,
                    nbytes: _,
                    contents,
                    relocations: _,
                } = global;
                visit(RankPayloadUse::ModuleGlobal(global, contents.as_ref()))?;
            }
        }
        for table in external_extents {
            let wire::ExternalExtentTable {
                channel: _,
                segments,
                directory,
            } = table;
            visit(RankPayloadUse::ExternalExtentDirectory(
                table,
                directory.as_ref(),
            ))?;
            for segment in segments {
                visit(RankPayloadUse::ExternalExtentSegment(table, segment))?;
            }
        }
        for resource in resources {
            let wire::ExecutableResource {
                resource_id: _,
                kind: _,
                stored,
                decoded_nbytes: _,
                chunk_nbytes: _,
                chunk_sha256: _,
            } = resource;
            visit(RankPayloadUse::ExecutableResource(resource, stored.as_ref()))?;
        }
        Ok(())
    }
}

/// Envelope and body format version this build understands.
pub const FORMAT_VERSION: u32 = 2;
/// Bound on one serialized signed body, matching the metadata tensor limit.
pub const MAX_BODY: usize = 128 << 20;
/// Bound on the complete serialized envelope.
pub const MAX_ENVELOPE: usize = 128 << 20;
/// Bound on all selected, reconstructed rank bodies before inflating their
/// compressed weight catalogs. Limits aggregate host memory committed during
/// verification while allowing 16-rank MoE cores (~37 MiB per rank, each
/// within `MAX_BODY`).
pub const MAX_SELECTED_RANK_METADATA: u64 = 1 << 30;
/// Executable compressed chunk size. Authentication covers chunks of exactly this size.
pub const MAX_CHUNK: usize = 4 << 20;
/// Bound on compressed chunks for one executable resource (4 TiB at the fixed chunk size).
/// Bulk executable storage is not subject to the metadata limit; only this structural bound and
/// checked arithmetic apply.
pub const MAX_EXECUTABLE_CHUNKS: u64 = 1 << 20;
/// Bound on payload descriptors per catalog.
pub const MAX_DESCRIPTORS: usize = 1 << 20;
/// Bound on physical locations.
pub const MAX_LOCATIONS: usize = 1 << 20;
/// Bound on outer axes in one piece; the innermost run is `contiguous_bytes`.
pub const MAX_PIECE_AXES: usize = 6;
/// Bound on declared logical source axes. Source tensors and flattened prepared
/// owners have independent coordinate domains, so this is not the owner rank.
pub const MAX_SOURCE_AXES: usize = 8;


fn bounded_name(value: &str, limit: usize, what: &str) -> Result<()> {
    if value.is_empty() || value.len() > limit || value.chars().any(char::is_control) {
        return Err(invalid(format!("invalid {what}")));
    }
    Ok(())
}

// Mangled CUDA symbols use the enclosing signed metadata body's size bound.
fn symbol_name(value: &str, what: &str) -> Result<()> {
    if value.is_empty() || value.chars().any(char::is_control) {
        return Err(invalid(format!("invalid {what}")));
    }
    Ok(())
}

fn digest(id: &[u8], what: &str) -> Result<()> {
    if id.len() != 32 {
        return Err(invalid(format!("{what} must be a 32-byte SHA-256 digest")));
    }
    Ok(())
}

/// Payload lengths authenticated by the core, deployment, and rank catalogs.
///
/// A digest identifies bytes; the catalog records how many. Two descriptors for one digest must
/// agree on length, and every slice is checked against the recorded length before use.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    lengths: BTreeMap<Vec<u8>, u64>,
}

impl Catalog {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.lengths.len()
    }
    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }
    pub fn insert(&mut self, descriptor: &wire::PayloadDescriptor) -> Result<()> {
        digest(&descriptor.id, "payload id")?;
        if descriptor.nbytes == 0 {
            return Err(invalid("payload descriptor has zero length"));
        }
        if self.lengths.len() >= MAX_DESCRIPTORS {
            return Err(invalid("too many payload descriptors"));
        }
        match self.lengths.get(&descriptor.id) {
            Some(&previous) if previous != descriptor.nbytes => {
                Err(invalid("conflicting payload lengths for one digest"))
            }
            _ => {
                self.lengths
                    .insert(descriptor.id.clone(), descriptor.nbytes);
                Ok(())
            }
        }
    }
    pub fn insert_all<'a>(
        &mut self,
        descriptors: impl IntoIterator<Item = &'a wire::PayloadDescriptor>,
    ) -> Result<()> {
        for descriptor in descriptors {
            self.insert(descriptor)?;
        }
        Ok(())
    }
    /// Every authenticated payload id in catalog order.
    pub fn ids(&self) -> Vec<&[u8]> {
        self.lengths.keys().map(|id| id.as_slice()).collect()
    }
    pub fn length(&self, id: &[u8]) -> Result<u64> {
        self.lengths
            .get(id)
            .copied()
            .ok_or_else(|| invalid("slice references an absent payload descriptor"))
    }
    pub fn check_slice(&self, slice: &wire::PayloadSlice) -> Result<u64> {
        let length = self.length(slice.payload_id.as_slice())?;
        let end = slice
            .offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("payload slice overflow"))?;
        if slice.nbytes == 0 || end > length {
            return Err(invalid("payload slice exceeds its payload"));
        }
        Ok(length)
    }
    /// Validate one authenticated use and the role permitted for it.
    pub fn check_use(
        &self,
        value: &wire::PayloadUse,
        permitted: &[wire::PayloadRole],
    ) -> Result<u64> {
        let slice = value
            .slice
            .as_ref()
            .ok_or_else(|| invalid("payload use has no slice"))?;
        let role = role_of(value)?;
        if !permitted.is_empty() && !permitted.contains(&role) {
            return Err(invalid("payload use role is not permitted here"));
        }
        self.check_slice(slice)
    }
}

/// The role of one authenticated use, rejecting the unspecified value.
pub fn size(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid("size exceeds the host address space"))
}

/// The role of one authenticated use, rejecting the unspecified value.
pub fn role_of(value: &wire::PayloadUse) -> Result<wire::PayloadRole> {
    let role =
        wire::PayloadRole::try_from(value.role).map_err(|_| invalid("unknown payload role"))?;
    if role == wire::PayloadRole::Unspecified {
        return Err(invalid("payload use has no role"));
    }
    Ok(role)
}

/// Validate publisher identity fields in a signed core body or an unverified claim.
pub fn validate_publisher_metadata(publisher: &wire::PublisherMetadata) -> Result<()> {
    let namespace = publisher.namespace.as_str();
    if namespace.is_empty()
        || namespace.len() > 96
        || !namespace.as_bytes()[0].is_ascii_alphanumeric()
        || !namespace
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(invalid("invalid publisher namespace"));
    }
    let source = publisher.official_source.as_str();
    if publisher.development {
        if namespace != "local-development" || source != "local-development" {
            return Err(invalid("invalid development publisher identity"));
        }
    } else {
        let prefix = format!("https://huggingface.co/{namespace}/");
        let Some(repository) = source.strip_prefix(&prefix) else {
            return Err(invalid(
                "official source is not under the publisher namespace",
            ));
        };
        if repository.is_empty()
            || repository.len() > 96
            || !repository.as_bytes()[0].is_ascii_alphanumeric()
            || !repository
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(invalid("invalid official source repository"));
        }
    }
    let name = publisher.license_name.as_str();
    let link = publisher.license_link.as_str();
    if !name.is_empty() && (name.len() > 128 || name.chars().any(char::is_control)) {
        return Err(invalid("invalid license name"));
    }
    if name.is_empty() && !link.is_empty() {
        return Err(invalid("license link requires a license name"));
    }
    if !link.is_empty()
        && (link.len() > 512
            || !link.starts_with("https://")
            || !link.bytes().all(|b| b.is_ascii_graphic()))
    {
        return Err(invalid("invalid license link"));
    }
    Ok(())
}

/// Validate the shared body and build the shared payload catalog.
pub fn validate_core(body: &wire::CoreBody) -> Result<Catalog> {
    if body.format_version != FORMAT_VERSION {
        return Err(invalid("unsupported core format version"));
    }
    digest(&body.core_id, "core id")?;
    bounded_name(&body.model_identity, 256, "model identity")?;
    bounded_name(&body.hardware_identity, 256, "hardware identity")?;
    validate_publisher_metadata(
        body.publisher
            .as_ref()
            .ok_or_else(|| invalid("core has no publisher metadata"))?,
    )?;
    if body.frontend.is_none() {
        return Err(invalid("core has no frontend settings"));
    }
    let mut catalog = Catalog::new();
    catalog.insert_all(&body.payloads)?;
    let mut names = BTreeSet::new();
    for asset in &body.assets {
        bounded_name(&asset.name, 128, "asset name")?;
        if !names.insert(asset.name.as_str()) {
            return Err(invalid("duplicate frontend asset name"));
        }
        let payload = asset
            .payload
            .as_ref()
            .ok_or_else(|| invalid("frontend asset has no payload"))?;
        let length = catalog.check_use(payload, &[wire::PayloadRole::Frontend])?;
        digest(&asset.sha256, "asset digest")?;
        if payload
            .slice
            .as_ref()
            .is_some_and(|slice| slice.nbytes != length)
        {
            return Err(invalid("frontend asset must use its whole payload"));
        }
    }
    if body.deployments.is_empty() {
        return Err(invalid("core has no deployments"));
    }
    let mut ids = BTreeSet::new();
    for commitment in &body.deployments {
        bounded_name(&commitment.deployment_id, 128, "deployment id")?;
        if !ids.insert(commitment.deployment_id.as_str()) {
            return Err(invalid("duplicate deployment id"));
        }
        digest(&commitment.body_digest, "deployment commitment")?;
    }
    Ok(catalog)
}

/// Effective tensor-parallel size for one deployment body.
///
/// Protobuf permits `tensor_parallel == 0` to mean `ranks.len()`. Returns `None`
/// when `tensor_parallel == 0` and `ranks` is empty or exceeds `u32::MAX`.
pub fn effective_tensor_parallel(body: &wire::DeploymentBody) -> Option<u32> {
    if body.tensor_parallel != 0 {
        Some(body.tensor_parallel)
    } else {
        u32::try_from(body.ranks.len())
            .ok()
            .filter(|&ranks| ranks > 0)
    }
}

/// High-level serving modality derived from a `ModelContract`'s graph operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractMode {
    Text,
    DiffusionOnly,
    Omni,
}

/// Classify a protobuf `ModelContract` from its declared graph operations in one scan.
pub fn contract_mode(model: &crate::runtime_core::wire::ModelContract) -> ContractMode {
    let mut has_diffusion = false;
    let mut has_text = false;
    for graph in &model.graphs {
        match crate::runtime_core::wire::GraphOperation::try_from(graph.kind) {
            Ok(
                crate::runtime_core::wire::GraphOperation::DiffusionEncode
                | crate::runtime_core::wire::GraphOperation::DiffusionDenoise
                | crate::runtime_core::wire::GraphOperation::DiffusionDecode,
            ) => has_diffusion = true,
            Ok(
                crate::runtime_core::wire::GraphOperation::Prefill
                | crate::runtime_core::wire::GraphOperation::TerminalPrefill
                | crate::runtime_core::wire::GraphOperation::ScoredPrefill
                | crate::runtime_core::wire::GraphOperation::Resume
                | crate::runtime_core::wire::GraphOperation::Decode
                | crate::runtime_core::wire::GraphOperation::Speculative
                | crate::runtime_core::wire::GraphOperation::Mixed,
            ) => has_text = true,
            _ => {}
        }
    }
    match (has_text, has_diffusion) {
        (false, true) => ContractMode::DiffusionOnly,
        (true, true) => ContractMode::Omni,
        _ => ContractMode::Text,
    }
}

/// Classify a deployment body's serving modality from its embedded `ModelContract`.
pub fn deployment_contract_mode(body: &wire::DeploymentBody) -> ContractMode {
    body.contract
        .as_ref()
        .and_then(|contract| contract.model_contract.as_ref())
        .map_or(ContractMode::Text, contract_mode)
}

/// Whether a protobuf `ModelContract` declares diffusion graphs with no text-forward graphs.
pub fn is_diffusion_only_contract(model: &crate::runtime_core::wire::ModelContract) -> bool {
    contract_mode(model) == ContractMode::DiffusionOnly
}

/// Validate one deployment body against its owning core body and extend the catalog with its payloads.
pub fn validate_deployment(
    core: &wire::CoreBody,
    body: &wire::DeploymentBody,
    catalog: &mut Catalog,
) -> Result<u32> {
    bounded_name(&body.deployment_id, 128, "deployment id")?;
    // Compute capability is (major, minor); a minor of zero is the normal core form.
    if body.architecture.len() != 2
        || body.architecture[0] <= 0
        || body.architecture[1] < 0
        || body.architecture.iter().any(|&value| value > 1024)
    {
        return Err(invalid(
            "deployment architecture must name a compute capability",
        ));
    }
    if body.contract.is_none() {
        return Err(invalid("deployment has no serving contract"));
    }
    if deployment_contract_mode(body) != ContractMode::DiffusionOnly
        && core.sampling_defaults.is_none()
    {
        return Err(invalid("core has no sampling defaults"));
    }
    let ranks = u32::try_from(body.ranks.len()).map_err(|_| invalid("too many ranks"))?;
    if ranks == 0 {
        return Err(invalid("deployment has no ranks"));
    }
    if body.tensor_parallel != 0 && body.tensor_parallel != ranks {
        return Err(invalid("tensor-parallel size differs from the rank count"));
    }
    for (position, commitment) in body.ranks.iter().enumerate() {
        if commitment.rank as usize != position {
            return Err(invalid("rank commitments must be ordered from zero"));
        }
        digest(&commitment.body_digest, "rank commitment")?;
    }
    catalog.insert_all(&body.payloads)?;
    if let Some(engram) = &body.engram {
        validate_engram(engram, ranks, catalog)?;
    }
    Ok(ranks)
}

/// Whether an `EngramTable` encoding carries a separate scale plane.
/// Rejects `Unspecified` and unknown encodings.
pub fn engram_encoding_has_scales(encoding: i32) -> Result<bool> {
    match wire::engram_table::Encoding::try_from(encoding) {
        Ok(
            wire::engram_table::Encoding::Fp8E4m3E8m0
            | wire::engram_table::Encoding::Nvfp4E4m3Global,
        ) => Ok(true),
        Ok(
            wire::engram_table::Encoding::Bf16
            | wire::engram_table::Encoding::Fp8E4m3Global,
        ) => Ok(false),
        _ => Err(invalid("engram table has no encoding")),
    }
}

/// Validate presence or absence of an optional scale plane against `encoding`.
pub fn engram_scales<'a, T>(encoding: i32, scales: &'a Option<T>) -> Result<Option<&'a T>> {
    if engram_encoding_has_scales(encoding)? {
        scales
            .as_ref()
            .ok_or_else(|| invalid("engram table has no scales plane"))
            .map(Some)
    } else if scales.is_some() {
        Err(invalid("single-plane engram table cannot carry scales plane"))
    } else {
        Ok(None)
    }
}

fn validate_engram(engram: &wire::Engram, ranks: u32, catalog: &Catalog) -> Result<()> {
    if engram.tables.is_empty() {
        return Err(invalid("engram catalog has no tables"));
    }
    if engram.compressed_vocabulary == 0 {
        return Err(invalid("engram catalog has no compressed vocabulary"));
    }
    let token_map_empty = engram.token_map.is_empty();
    if token_map_empty {
        if engram.pad_token_id >= engram.compressed_vocabulary {
            return Err(invalid("engram pad token is outside the compressed vocabulary"));
        }
    } else {
        if engram.pad_token_id >= engram.token_map.len() as u32
            || engram
                .token_map
                .iter()
                .any(|token| *token >= engram.compressed_vocabulary)
        {
            return Err(invalid("engram token map is outside the compressed vocabulary"));
        }
    }
    let roles = [wire::PayloadRole::Weights, wire::PayloadRole::TunedWeights];
    for table in &engram.tables {
        let encoding = wire::engram_table::Encoding::try_from(table.encoding)
            .map_err(|_| invalid("engram table has no encoding"))?;
        if table.rows == 0 || table.embedding_width == 0 {
            return Err(invalid("engram table has no rows or width"));
        }
        bounded_name(&table.weight_buffer, 64, "engram weight buffer")?;
        let single_plane_row_bytes = match encoding {
            wire::engram_table::Encoding::Fp8E4m3E8m0
            | wire::engram_table::Encoding::Nvfp4E4m3Global => {
                bounded_name(&table.scale_buffer, 64, "engram scale buffer")?;
                None
            }
            wire::engram_table::Encoding::Bf16 => {
                if !table.scale_buffer.is_empty()
                    || table.scale_block != 0
                    || table.global_scale.to_bits() != 0
                {
                    return Err(invalid("single-plane engram table cannot carry scale metadata"));
                }
                Some(
                    u64::from(table.embedding_width)
                        .checked_mul(2)
                        .ok_or_else(|| invalid("BF16 engram row width overflow"))?,
                )
            }
            wire::engram_table::Encoding::Fp8E4m3Global => {
                if !table.scale_buffer.is_empty() || table.scale_block != 0 {
                    return Err(invalid("single-plane engram table cannot carry scale metadata"));
                }
                if !(table.global_scale.is_finite() && table.global_scale > 0.0) {
                    return Err(invalid(
                        "FP8 global engram table requires a finite positive global scale",
                    ));
                }
                Some(u64::from(table.embedding_width))
            }
            wire::engram_table::Encoding::Unspecified => {
                return Err(invalid("engram table has no encoding"));
            }
        };
        if !table.prefetch_buffer.is_empty() {
            if table.request_buffer.is_empty() {
                return Err(invalid(
                    "engram prefetch mailbox requires GPU request delivery",
                ));
            }
            bounded_name(&table.prefetch_buffer, 64, "engram prefetch buffer")?;
        }
        let hash = table
            .hash
            .as_ref()
            .ok_or_else(|| invalid("engram table has no hash description"))?;
        let method = wire::engram_hash::Method::try_from(hash.method)
            .map_err(|_| invalid("engram hash has no method"))?;
        if method == wire::engram_hash::Method::Unspecified {
            return Err(invalid("engram hash has no method"));
        }
        if token_map_empty {
            if !matches!(
                method,
                wire::engram_hash::Method::EosXorModulo | wire::engram_hash::Method::Identity
            ) || table.request_buffer.is_empty()
            {
                return Err(invalid(
                    "engram without a token map requires request delivery with EOS XOR or identity indexing",
                ));
            }
        } else if method != wire::engram_hash::Method::XorModulo {
            return Err(invalid(
                "engram with a token map requires XOR-modulo hashing",
            ));
        }
        if method == wire::engram_hash::Method::Identity {
            if !hash.orders.is_empty()
                || !hash.multipliers.is_empty()
                || !hash.primes.is_empty()
                || !hash.offsets.is_empty()
                || engram.compressed_vocabulary as u64 != table.rows
            {
                return Err(invalid(
                    "identity engram index cannot carry hash arrays or mismatched vocabulary",
                ));
            }
        } else if !hash.orders.is_empty()
            && (hash.orders.len() != hash.primes.len() || hash.orders.len() != hash.offsets.len())
        {
            return Err(invalid("engram hash head arrays disagree"));
        }
        if table.shards.is_empty() {
            let weights = table
                .weights
                .as_ref()
                .ok_or_else(|| invalid("engram table has no weights plane"))?;
            catalog.check_use(weights, &roles)?;
            if let Some(row_bytes) = single_plane_row_bytes {
                let expected = table
                    .rows
                    .checked_mul(row_bytes)
                    .ok_or_else(|| invalid("single-plane engram plane size overflow"))?;
                if weights.slice.as_ref().map(|slice| slice.nbytes) != Some(expected) {
                    return Err(invalid("single-plane engram plane size mismatch"));
                }
            }
            if let Some(scales) = engram_scales(table.encoding, &table.scales)? {
                catalog.check_use(scales, &roles)?;
            }
        } else {
            if table.weights.is_some() || table.scales.is_some() {
                return Err(invalid("partitioned table carries shared planes too"));
            }
            if table.request_buffer.is_empty() {
                return Err(invalid(
                    "partitioned engram table requires GPU request delivery",
                ));
            }
            if ranks == 0 || table.shards.len() < ranks as usize {
                return Err(invalid(
                    "engram partitions must cover every deployment rank",
                ));
            }
            let mut end = 0u64;
            let mut current_rank: Option<u32> = None;
            for shard in &table.shards {
                let rank_ok = match current_rank {
                    None => shard.rank == 0,
                    Some(prev) => shard.rank == prev || shard.rank == prev + 1,
                };
                if !rank_ok || shard.rank >= ranks || shard.first_row != end || shard.rows == 0 {
                    return Err(invalid(
                        "engram partitions must cover table rows in rank order",
                    ));
                }
                current_rank = Some(shard.rank);
                end = end
                    .checked_add(shard.rows)
                    .ok_or_else(|| invalid("engram partition overflow"))?;
                if end > table.rows {
                    return Err(invalid("engram partition exceeds table rows"));
                }
                let weights = shard
                    .weights
                    .as_ref()
                    .ok_or_else(|| invalid("engram partition has no weights plane"))?;
                catalog.check_use(weights, &roles)?;
                if let Some(row_bytes) = single_plane_row_bytes {
                    let expected = shard
                        .rows
                        .checked_mul(row_bytes)
                        .ok_or_else(|| invalid("single-plane engram partition size overflow"))?;
                    if weights.slice.as_ref().map(|slice| slice.nbytes) != Some(expected) {
                        return Err(invalid("single-plane engram partition size mismatch"));
                    }
                }
                if let Some(scales) = engram_scales(table.encoding, &shard.scales)? {
                    catalog.check_use(scales, &roles)?;
                }
            }
            if current_rank != Some(ranks - 1) {
                return Err(invalid(
                    "engram partitions must cover every deployment rank",
                ));
            }
            if end != table.rows {
                return Err(invalid("engram partitions must cover all table rows"));
            }
        }
    }
    Ok(())
}

/// Compute `(unit_bytes * count)` rounded up to power-of-two `alignment`, returning `None`
/// on invalid alignment or `u64` overflow.
pub(crate) fn align_up_product(unit_bytes: u64, count: u64, alignment: u64) -> Option<u64> {
    if !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    let raw = unit_bytes.checked_mul(count)?;
    Some(raw.checked_add(mask)? & !mask)
}

/// Compute aligned `(minimum_bytes, maximum_bytes)` for a runtime-sized allocation.
///
/// Returns `None` when the alignment is not a non-zero power of two, `unit_bytes` or `maximum`
/// is zero, `minimum > maximum`, or either aligned product overflows `u64`.
pub(crate) fn sizing_bounds_bytes(
    unit_bytes: u64,
    minimum: u64,
    maximum: u64,
    alignment: u64,
) -> Option<(u64, u64)> {
    if !alignment.is_power_of_two() || unit_bytes == 0 || maximum == 0 || minimum > maximum {
        return None;
    }
    let min_bytes = align_up_product(unit_bytes, minimum, alignment)?;
    let max_bytes = align_up_product(unit_bytes, maximum, alignment)?;
    Some((min_bytes, max_bytes))
}

fn allocation_extent(allocation: &wire::Allocation) -> Result<u64> {
    match &allocation.sizing {
        Some(sizing) => {
            if allocation.nbytes != 0
                || allocation.address.is_none()
                || !allocation.relocations.is_empty()
                || allocation.memory != runtime::Memory::Device as i32
                || !matches!(sizing.capacity, 0 | 1 | 2)
                || (sizing.pin_in_device && sizing.capacity != runtime::Capacity::KvPages as i32)
            {
                return Err(invalid("invalid runtime-sized allocation"));
            }
            let (_, max_bytes) = sizing_bounds_bytes(
                sizing.unit_bytes,
                sizing.minimum,
                sizing.maximum,
                allocation.alignment,
            )
            .ok_or_else(|| invalid("invalid runtime-sized allocation"))?;
            Ok(max_bytes)
        }
        None => Ok(allocation.nbytes),
    }
}

fn validate_relocation(
    relocation: &runtime::Relocation,
    owner_extent: u64,
    extents: &BTreeMap<&str, u64>,
    owner_label: &str,
) -> Result<()> {
    let target = relocation
        .target
        .as_ref()
        .ok_or_else(|| invalid("relocation has no target"))?;
    let target_extent = extents
        .get(target.allocation.as_str())
        .ok_or_else(|| invalid("relocation names an absent allocation"))?;
    if target.offset >= *target_extent {
        return Err(invalid("relocation target is outside its allocation"));
    }
    let width = match runtime::RelocationKind::try_from(relocation.kind) {
        Ok(runtime::RelocationKind::Pointer) => 8,
        Ok(runtime::RelocationKind::TensorMap) => 128,
        Err(_) => return Err(invalid("unknown relocation kind")),
    };
    if relocation
        .offset
        .checked_add(width)
        .is_none_or(|end| end > owner_extent)
    {
        return Err(invalid(format!("relocation is outside its {owner_label}")));
    }
    Ok(())
}

/// Validate one rank body against the authenticated catalog and core-wide resource ids.
pub fn validate_rank(
    body: &wire::RankBody,
    ranks: u32,
    catalog: &mut Catalog,
    resource_ids: &mut BTreeSet<u64>,
) -> Result<()> {
    bounded_name(&body.deployment_id, 128, "deployment id")?;
    catalog.insert_all(&body.payloads)?;
    if body.rank >= ranks {
        return Err(invalid("rank id is outside its deployment"));
    }
    if body.context.is_none() {
        return Err(invalid("rank has no CUDA context description"));
    }
    let mut extents = BTreeMap::new();
    for allocation in &body.allocations {
        bounded_name(&allocation.name, 128, "allocation name")?;
        if !allocation.alignment.is_power_of_two() {
            return Err(invalid("allocation alignment must be a power of two"));
        }
        let extent = allocation_extent(allocation)?;
        if extent == 0 {
            return Err(invalid("allocation has no extent"));
        }
        if let Some(address) = allocation.address {
            if address == 0 || address % allocation.alignment != 0 {
                return Err(invalid("allocation address is unaligned"));
            }
        } else if allocation.memory == runtime::Memory::MappedHost as i32 {
            return Err(invalid("mapped host allocation has no address"));
        }
        if allocation.memory == runtime::Memory::MappedHost as i32
            && (extent % 4096 != 0 || allocation.address.is_none_or(|v| v % 4096 != 0))
        {
            return Err(invalid("mapped host allocation must cover complete pages"));
        }
        if allocation.memory == runtime::Memory::Peer as i32 && allocation.address.is_none() {
            return Err(invalid("peer allocation has no address"));
        }
        if extents.insert(allocation.name.as_str(), extent).is_some() {
            return Err(invalid("duplicate allocation name"));
        }
    }
    for (name, &extent) in &extents {
        if let Some(allocation) = body.allocations.iter().find(|a| a.name == *name) {
            for relocation in &allocation.relocations {
                validate_relocation(relocation, extent, &extents, "allocation")?;
            }
        }
    }
    validate_initializers(body, &extents, catalog)?;

    for (index, resource) in body.resources.iter().enumerate() {
        validate_resource(resource, catalog)?;
        if !resource_ids.insert(resource.resource_id) {
            return Err(invalid("duplicate executable resource id"));
        }
        let _ = index;
    }

    let mut module_names = BTreeSet::new();
    for module in &body.modules {
        bounded_name(&module.name, 128, "module name")?;
        if !module_names.insert(module.name.as_str()) {
            return Err(invalid("duplicate module name"));
        }
        if body
            .resources
            .get(module.cubin as usize)
            .is_none_or(|resource| resource.kind != wire::ExecutableKind::Cubin as i32)
        {
            return Err(invalid("module cubin reference is not a cubin resource"));
        }
        let mut symbols = BTreeSet::new();
        for global in &module.globals {
            symbol_name(&global.symbol, "module symbol")?;
            if !symbols.insert(global.symbol.as_str()) {
                return Err(invalid("duplicate module global symbol"));
            }
            let contents = global
                .contents
                .as_ref()
                .ok_or_else(|| invalid("module global has no contents"))?;
            catalog.check_use(contents, &[wire::PayloadRole::InitialState])?;
            // Globals may be slices of a combined initial-state payload, so the length that must
            // agree is this use's slice, not the whole payload.
            let length = contents.slice.as_ref().map_or(0, |slice| slice.nbytes);
            if global.nbytes == 0 || length != global.nbytes {
                return Err(invalid(
                    "module global length differs from its payload slice",
                ));
            }
            for relocation in &global.relocations {
                validate_relocation(relocation, global.nbytes, &extents, "module global")?;
            }
        }
    }
    for function in &body.functions {
        if !module_names.contains(function.module.as_str()) {
            return Err(invalid("function names an absent module"));
        }
        symbol_name(&function.symbol, "function symbol")?;
        if function.parameter_sizes.len() > 128 {
            return Err(invalid("function declares too many parameters"));
        }
    }
    let mut graph_names = BTreeSet::new();
    for graph in &body.graphs {
        bounded_name(&graph.name, 128, "graph name")?;
        if !graph_names.insert(graph.name.as_str()) {
            return Err(invalid("duplicate graph name"));
        }
        if body
            .resources
            .get(graph.resource as usize)
            .is_none_or(|resource| resource.kind != wire::ExecutableKind::Graph as i32)
        {
            return Err(invalid("graph resource reference is not a graph resource"));
        }
        if graph.node_count == 0 {
            return Err(invalid("graph has no nodes"));
        }
        for function in &graph.functions {
            if (*function as usize) >= body.functions.len() {
                return Err(invalid("graph names an absent function"));
            }
        }
    }
    if body.graphs.is_empty() || body.allocations.is_empty() {
        return Err(invalid("rank has no graphs or allocations"));
    }
    let mut events = BTreeSet::new();
    for event in &body.events {
        bounded_name(event, 128, "event name")?;
        if !events.insert(event.as_str()) {
            return Err(invalid("duplicate event name"));
        }
    }
    let mut peer_addresses = BTreeSet::new();
    for peer in &body.peers {
        if peer.owner >= ranks
            || peer.nbytes == 0
            || peer.address == 0
            || !peer_addresses.insert(peer.address)
        {
            return Err(invalid("invalid peer memory record"));
        }
        let mut readers = BTreeSet::new();
        if peer.readers.is_empty()
            || !peer.readers.contains(&peer.owner)
            || peer
                .readers
                .iter()
                .any(|&reader| reader >= ranks || !readers.insert(reader))
        {
            return Err(invalid("invalid peer memory reader"));
        }
    }
    super::prepared_weights::validate_wrapper(body)?;
    if let Some(weights) = &body.prepared_weights {
        validate_rank_prepared_weights(body, weights)?;
    }
    validate_external_extents(body, catalog)?;
    Ok(())
}

fn validate_external_extents(body: &wire::RankBody, catalog: &Catalog) -> Result<()> {
    let roles = [
        wire::PayloadRole::Weights,
        wire::PayloadRole::TunedWeights,
        wire::PayloadRole::InitialState,
    ];
    let mut channels = BTreeSet::new();
    for table in &body.external_extents {
        bounded_name(&table.channel, 128, "external extent channel")?;
        if !channels.insert(table.channel.as_str()) {
            return Err(invalid("duplicate external extent channel"));
        }
        let directory = table
            .directory
            .as_ref()
            .ok_or_else(|| invalid("external extent table lacks a directory payload"))?;
        catalog.check_use(directory, &roles)?;
        let dir_bytes = directory.slice.as_ref().map_or(0, |slice| slice.nbytes);
        if dir_bytes % (crate::async_transfer::EXTENT_ENTRY_BYTES as u64) != 0 {
            return Err(invalid(
                "external extent directory length is not a multiple of entry size",
            ));
        }
        if table.segments.is_empty() && dir_bytes != 0 {
            return Err(invalid(
                "nonempty external extent directory requires backing segments",
            ));
        }
        for segment in &table.segments {
            catalog.check_use(segment, &roles)?;
        }
    }
    Ok(())
}

/// Validate an inline catalog or a catalog decoded from authenticated rank metadata.
pub fn validate_rank_prepared_weights(
    body: &wire::RankBody,
    weights: &wire::PreparedWeightCatalog,
) -> Result<()> {
    let ordered: Vec<(&str, u64)> = body.allocations.iter()
        .map(|allocation| Ok((allocation.name.as_str(), allocation_extent(allocation)?)))
        .collect::<Result<_>>()?;
    validate_prepared_weights(weights, &ordered)
}

/// Maximum fields per `StridedInitializer` record.
pub const MAX_STRIDED_FIELDS: usize = 64;
/// Maximum external repository hints in a `LocationSet`.
pub const MAX_EXTERNAL_REPOSITORIES: usize = 64;

/// Validate fixed-stride source geometry and return the consumed source byte length.
pub fn validate_strided_source(
    record_stride: u64,
    record_count: u64,
    source_slice_nbytes: u64,
) -> Option<u64> {
    if record_stride == 0 || record_count == 0 {
        return None;
    }
    let total = record_stride.checked_mul(record_count)?;
    (total <= source_slice_nbytes).then_some(total)
}

/// Normalize optional 3D inner repeat dimensions on a `StridedField`.
///
/// `inner_count == 0` or `1` represents a single contiguous run per record and requires zero
/// inner strides. `inner_count > 1` requires both inner strides to be at least `nbytes`.
pub fn normalize_strided_inner(
    nbytes: u64,
    inner_count: u64,
    inner_source_stride: u64,
    inner_destination_stride: u64,
) -> Option<(u64, u64, u64)> {
    if nbytes == 0 {
        return None;
    }
    if inner_count <= 1 {
        if inner_source_stride != 0 || inner_destination_stride != 0 {
            return None;
        }
        Some((1, nbytes, nbytes))
    } else if inner_source_stride >= nbytes && inner_destination_stride >= nbytes {
        Some((inner_count, inner_source_stride, inner_destination_stride))
    } else {
        None
    }
}

/// Validated destination bounds and normalized inner repeat geometry for one `StridedField`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedStridedField3d {
    pub destination_start: u64,
    pub destination_end: u64,
    pub inner_count: u64,
    pub inner_source_stride: u64,
    pub inner_destination_stride: u64,
}

/// Compute `(count - 1) * stride + item_bytes` with checked `u64` arithmetic.
///
/// Returns `None` when `count == 0`, `item_bytes == 0`, or the span overflows `u64`.
pub(crate) fn checked_strided_span(count: u64, stride: u64, item_bytes: u64) -> Option<u64> {
    if count == 0 || item_bytes == 0 {
        return None;
    }
    if count == 1 {
        return Some(item_bytes);
    }
    (count - 1).checked_mul(stride)?.checked_add(item_bytes)
}

/// Validate one 2D `StridedField` against its record stride, record count, and destination
/// allocation extent. Returns the half-open destination envelope `[start, end)`.
pub fn validate_strided_field(
    record_stride: u64,
    record_count: u64,
    destination_offset: u64,
    destination_stride: u64,
    source_offset: u64,
    nbytes: u64,
    allocation_extent: u64,
) -> Option<(u64, u64)> {
    validate_strided_field_3d(
        record_stride,
        record_count,
        destination_offset,
        destination_stride,
        source_offset,
        nbytes,
        1,
        0,
        0,
        allocation_extent,
    )
    .map(|v| (v.destination_start, v.destination_end))
}

/// Validate one 2D or 3D `StridedField` against its record stride, record count, optional inner
/// repeat geometry, and destination allocation extent. Returns validated destination bounds
/// together with the normalized inner geometry so callers do not normalize twice.
#[allow(clippy::too_many_arguments)]
pub fn validate_strided_field_3d(
    record_stride: u64,
    record_count: u64,
    destination_offset: u64,
    destination_stride: u64,
    source_offset: u64,
    nbytes: u64,
    inner_count: u64,
    inner_source_stride: u64,
    inner_destination_stride: u64,
    allocation_extent: u64,
) -> Option<ValidatedStridedField3d> {
    if record_stride == 0 || record_count == 0 || nbytes == 0 {
        return None;
    }
    let (inner_count, inner_src_stride, inner_dst_stride) =
        normalize_strided_inner(nbytes, inner_count, inner_source_stride, inner_destination_stride)?;
    let inner_src_span = checked_strided_span(inner_count, inner_src_stride, nbytes)?;
    if source_offset.checked_add(inner_src_span)? > record_stride {
        return None;
    }
    let inner_dst_span = checked_strided_span(inner_count, inner_dst_stride, nbytes)?;
    if destination_stride < inner_dst_span {
        return None;
    }
    let span = checked_strided_span(record_count, destination_stride, inner_dst_span)?;
    let end = destination_offset.checked_add(span)?;
    (end <= allocation_extent).then_some(ValidatedStridedField3d {
        destination_start: destination_offset,
        destination_end: end,
        inner_count,
        inner_source_stride: inner_src_stride,
        inner_destination_stride: inner_dst_stride,
    })
}

/// Collapse one maximal contiguous prefix starting at `members[start]` into a single periodic
/// cluster for a group sharing `(repeat_count, period_stride)`.
///
/// `members` must be sorted in non-decreasing offset order with positive byte lengths. Returns
/// `Some((next_index, base_offset, cluster_span))` where `next_index > start` and every byte
/// written by `members[start..next_index]` across repeats `0..repeat_count` is pairwise disjoint
/// and contained in `[base_offset, base_offset + cluster_span)`. When `max_total_span` is
/// `Some(limit)`, additionally requires `cluster_span <= limit`.
pub(crate) fn collapse_periodic_cluster(
    members: &[(u64, u64)],
    start: usize,
    repeat_count: u64,
    period_stride: u64,
    max_total_span: Option<u64>,
) -> Option<(usize, u64, u64)> {
    if start >= members.len() || repeat_count == 0 {
        return None;
    }
    let repeat_span = (repeat_count - 1).checked_mul(period_stride)?;
    let base = members[start].0;
    let mut idx = start;
    let mut prev_phase_end = 0u64;
    let mut max_phase_end = 0u64;
    let mut count_in_cluster = 0usize;
    while idx < members.len() {
        let (off, len) = members[idx];
        if len == 0 {
            return None;
        }
        let phase = off.checked_sub(base)?;
        let phase_end = phase.checked_add(len)?;
        let fits_limit = match max_total_span {
            Some(limit) => repeat_span
                .checked_add(phase_end)
                .is_some_and(|span| span <= limit),
            None => true,
        };
        if phase_end > period_stride || !fits_limit {
            if count_in_cluster > 0 {
                break;
            }
            return None;
        }
        if phase < prev_phase_end {
            return None;
        }
        prev_phase_end = phase_end;
        max_phase_end = max_phase_end.max(phase_end);
        count_in_cluster += 1;
        idx += 1;
    }
    let cluster_span = repeat_span.checked_add(max_phase_end)?;
    Some((idx, base, cluster_span))
}

/// One validated strided write pattern targeting a single allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StridedDestination {
    pub destination_offset: u64,
    pub outer_count: u64,
    pub outer_stride: u64,
    pub inner_count: u64,
    pub inner_stride: u64,
    pub nbytes: u64,
}

/// Verify that plain contiguous spans and 2D/3D strided writes targeting one allocation are
/// pairwise byte-disjoint.
///
/// Strided fields sharing identical `(outer_count, outer_stride, inner_count, inner_stride)`
/// whose phases fit within one period are collapsed into a single cluster after proving their
/// intra-period phase intervals are disjoint, so interleaved column-sharded or 3D slab writes
/// validate in `O(F log F)` without expanding individual repeats.
pub(crate) fn validate_allocation_disjointness(
    plain_spans: &[(u64, u64)],
    strided: &[StridedDestination],
) -> bool {
    let mut envelopes: Vec<(u64, u64)> = Vec::with_capacity(plain_spans.len() + strided.len());
    envelopes.extend_from_slice(plain_spans);

    // Stage 1: collapse inner-period clusters sharing `(outer_count, outer_stride, inner_count, inner_stride)`.
    // Each collapsed inner cluster is fed into Stage 2 keyed by `(outer_count, outer_stride)`.
    let mut inner_groups: BTreeMap<(u64, u64, u64, u64), Vec<(u64, u64)>> = BTreeMap::new();
    let mut outer_groups: BTreeMap<(u64, u64), Vec<(u64, u64)>> = BTreeMap::new();

    for item in strided {
        if item.nbytes == 0 || item.outer_count == 0 || item.inner_count == 0 {
            return false;
        }
        match (item.outer_count, item.inner_count) {
            (1, 1) => {
                let Some(end) = item.destination_offset.checked_add(item.nbytes) else {
                    return false;
                };
                envelopes.push((item.destination_offset, end));
            }
            (1, ic) => {
                outer_groups
                    .entry((ic, item.inner_stride))
                    .or_default()
                    .push((item.destination_offset, item.nbytes));
            }
            (oc, 1) => {
                outer_groups
                    .entry((oc, item.outer_stride))
                    .or_default()
                    .push((item.destination_offset, item.nbytes));
            }
            (oc, ic) => {
                inner_groups
                    .entry((oc, item.outer_stride, ic, item.inner_stride))
                    .or_default()
                    .push((item.destination_offset, item.nbytes));
            }
        }
    }

    for ((outer_count, outer_stride, inner_count, inner_stride), mut members) in inner_groups {
        members.sort_unstable();
        let mut idx = 0usize;
        while idx < members.len() {
            let Some((next, base, inner_span)) = collapse_periodic_cluster(
                &members,
                idx,
                inner_count,
                inner_stride,
                Some(outer_stride),
            ) else {
                return false;
            };
            outer_groups
                .entry((outer_count, outer_stride))
                .or_default()
                .push((base, inner_span));
            idx = next;
        }
    }

    // Stage 2: collapse outer-period clusters sharing `(outer_count, outer_stride)`.
    for ((outer_count, outer_stride), mut members) in outer_groups {
        members.sort_unstable();
        let mut idx = 0usize;
        while idx < members.len() {
            let Some((next, base, cluster_span)) =
                collapse_periodic_cluster(&members, idx, outer_count, outer_stride, None)
            else {
                return false;
            };
            let Some(cluster_end) = base.checked_add(cluster_span) else {
                return false;
            };
            envelopes.push((base, cluster_end));
            idx = next;
        }
    }

    envelopes.sort_unstable();
    !envelopes.windows(2).any(|pair| pair[1].0 < pair[0].1)
}

fn validate_initializers(
    body: &wire::RankBody,
    extents: &BTreeMap<&str, u64>,
    catalog: &Catalog,
) -> Result<()> {
    let roles = [
        wire::PayloadRole::Weights,
        wire::PayloadRole::TunedWeights,
        wire::PayloadRole::InitialState,
    ];
    let mut plain_ranges: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    let mut strided_ranges: BTreeMap<&str, Vec<StridedDestination>> = BTreeMap::new();
    for initializer in &body.initializers {
        let extent = extents
            .get(initializer.allocation.as_str())
            .ok_or_else(|| invalid("initializer names an absent allocation"))?;
        let end = initializer
            .destination_offset
            .checked_add(
                initializer
                    .source
                    .as_ref()
                    .and_then(|source| source.slice.as_ref())
                    .map_or(0, |slice| slice.nbytes),
            )
            .ok_or_else(|| invalid("initializer destination overflow"))?;
        if end > *extent || end == initializer.destination_offset {
            return Err(invalid("initializer destination is outside its allocation"));
        }
        let source = initializer
            .source
            .as_ref()
            .ok_or_else(|| invalid("initializer has no source"))?;
        catalog.check_use(source, &roles)?;
        plain_ranges
            .entry(initializer.allocation.as_str())
            .or_default()
            .push((initializer.destination_offset, end));
    }
    if !body.strided_initializers.is_empty() {
        let alloc_meta: BTreeMap<&str, &wire::Allocation> = body
            .allocations
            .iter()
            .map(|a| (a.name.as_str(), a))
            .collect();
        for strided in &body.strided_initializers {
            let source = strided
                .source
                .as_ref()
                .ok_or_else(|| invalid("strided initializer has no source"))?;
            catalog.check_use(source, &roles)?;
            let slice_nbytes = source
                .slice
                .as_ref()
                .map_or(0, |slice| slice.nbytes);
            validate_strided_source(strided.record_stride, strided.record_count, slice_nbytes)
                .ok_or_else(|| invalid("strided initializer source geometry exceeds its payload slice"))?;
            if strided.fields.is_empty() || strided.fields.len() > MAX_STRIDED_FIELDS {
                return Err(invalid("strided initializer field count is out of bounds"));
            }
            for field in &strided.fields {
                let extent = extents
                    .get(field.allocation.as_str())
                    .ok_or_else(|| invalid("strided initializer field names an absent allocation"))?;
                let alloc = alloc_meta[field.allocation.as_str()];
                if alloc.sizing.is_some() || alloc.memory == runtime::Memory::Peer as i32 {
                    return Err(invalid(
                        "strided initializer cannot target runtime-sized or peer allocations",
                    ));
                }
                let validated = validate_strided_field_3d(
                    strided.record_stride,
                    strided.record_count,
                    field.destination_offset,
                    field.destination_stride,
                    field.source_offset,
                    field.nbytes,
                    field.inner_count,
                    field.inner_source_stride,
                    field.inner_destination_stride,
                    *extent,
                )
                .ok_or_else(|| invalid("strided initializer field geometry is invalid or out of bounds"))?;
                strided_ranges
                    .entry(field.allocation.as_str())
                    .or_default()
                    .push(StridedDestination {
                        destination_offset: field.destination_offset,
                        outer_count: strided.record_count,
                        outer_stride: field.destination_stride,
                        inner_count: validated.inner_count,
                        inner_stride: validated.inner_destination_stride,
                        nbytes: field.nbytes,
                    });
            }
        }
    }
    let all_allocs: BTreeSet<&str> = plain_ranges
        .keys()
        .chain(strided_ranges.keys())
        .copied()
        .collect();
    for name in all_allocs {
        let plain = plain_ranges.get(name).map_or(&[][..], Vec::as_slice);
        let strided = strided_ranges.get(name).map_or(&[][..], Vec::as_slice);
        if !validate_allocation_disjointness(plain, strided) {
            return Err(invalid(format!("initializers for {name} overlap")));
        }
    }
    Ok(())
}

fn validate_resource(resource: &wire::ExecutableResource, catalog: &Catalog) -> Result<()> {
    if resource.resource_id == 0 {
        return Err(invalid("executable resource id must be assigned"));
    }
    let kind = wire::ExecutableKind::try_from(resource.kind)
        .map_err(|_| invalid("unknown executable resource kind"))?;
    let role = match kind {
        wire::ExecutableKind::Cubin => wire::PayloadRole::Kernels,
        wire::ExecutableKind::Graph => wire::PayloadRole::Graphs,
        wire::ExecutableKind::Unspecified => {
            return Err(invalid("executable resource has no kind"));
        }
    };
    let stored = resource
        .stored
        .as_ref()
        .ok_or_else(|| invalid("executable resource has no stored bytes"))?;
    catalog.check_slice(stored)?;
    let maximum = MAX_EXECUTABLE_CHUNKS * MAX_CHUNK as u64;
    if resource.decoded_nbytes == 0 || resource.decoded_nbytes > maximum
        || stored.nbytes == 0 || stored.nbytes > maximum
    {
        return Err(invalid("invalid executable resource length"));
    }
    if resource.chunk_nbytes as usize != MAX_CHUNK {
        return Err(invalid("executable chunks must use the fixed chunk size"));
    }
    let chunks = stored.nbytes.div_ceil(MAX_CHUNK as u64);
    if resource.chunk_sha256.len() as u64 != chunks
        || resource
            .chunk_sha256
            .iter()
            .any(|digest| digest.len() != 32)
    {
        return Err(invalid("executable chunk commitments are inconsistent"));
    }
    let use_ = wire::PayloadUse {
        slice: Some(stored.clone()),
        role: role as i32,
    };
    catalog.check_use(&use_, &[role])?;
    Ok(())
}

fn validate_prepared_weights(
    catalog: &wire::PreparedWeightCatalog,
    extents: &[(&str, u64)],
) -> Result<()> {
    if catalog.version == 0 {
        return Err(invalid("prepared weight catalog has no version"));
    }
    let mut names = std::collections::HashSet::with_capacity(catalog.views.len());
    for view in &catalog.views {
        bounded_name(&view.name, 256, "weight view name")?;
        if !names.insert(view.name.as_str()) {
            return Err(invalid("duplicate prepared weight view"));
        }
        let extent = extents
            .get(view.allocation as usize)
            .map(|(_, extent)| *extent)
            .ok_or_else(|| invalid("weight view names an absent allocation"))?;
        if view.nbytes == 0 {
            return Err(invalid("weight view has no bytes"));
        }
        let end = view
            .offset
            .checked_add(view.nbytes)
            .ok_or_else(|| invalid("weight view overflow"))?;
        if end > extent {
            return Err(invalid("weight view exceeds its allocation"));
        }
        // `layout_type` names a packing owner when one exists. A plain strided tensor has none,
        // because the container owner is optional and packing is described separately.
        if view.element_bytes == 0 || view.dtype.is_empty() {
            return Err(invalid("weight view has no dtype"));
        }
        // A scalar owner has empty shape and stride; every other view must carry
        // exactly one stride per dimension. A missing stride must not be
        // interpreted as an implicit contiguous layout.
        if view.stride.len() != view.shape.len() {
            return Err(invalid("weight view strides disagree with its shape"));
        }
        let elements = if view.shape.is_empty() {
            1u64
        } else {
            let mut highest = 0u64;
            for (dimension, stride) in view.shape.iter().zip(&view.stride) {
                if *dimension == 0 {
                    return Err(invalid("weight view has an empty axis"));
                }
                highest = highest
                    .checked_add(
                        (*dimension - 1)
                            .checked_mul(*stride)
                            .ok_or_else(|| invalid("weight view stride extent overflow"))?,
                    )
                    .ok_or_else(|| invalid("weight view stride extent overflow"))?;
            }
            highest
                .checked_add(1)
                .ok_or_else(|| invalid("weight view extent overflow"))?
        };
        let covered = elements
            .checked_mul(view.element_bytes as u64)
            .ok_or_else(|| invalid("weight view byte extent overflow"))?;
        if covered > view.nbytes {
            return Err(invalid(
                "weight view bytes do not cover its shape and strides",
            ));
        }
        if let Some(packing) = &view.packing
            && packing.format.is_empty()
        {
            return Err(invalid("weight view packing has no format"));
        }
        for source in &view.sources {
            bounded_name(&source.tensor, 512, "weight source tensor")?;
            if source.ranges.len() > MAX_SOURCE_AXES {
                return Err(invalid("weight source has too many axes"));
            }
            for range in &source.ranges {
                if range.begin >= range.end {
                    return Err(invalid("weight source range is empty"));
                }
            }
            if !source.piece_encoding.is_empty()
                && (source.piece_encoding.len() > 128
                    || !source
                        .piece_encoding
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric()
                            || matches!(byte, b'_' | b'.' | b'-')))
            {
                return Err(invalid("weight source has an invalid piece encoding"));
            }
            validate_weight_pieces(source, view)?;
        }
        for padding in &view.padding {
            if padding.nbytes == 0 || padding.fill.is_empty() {
                return Err(invalid("weight padding has no fill"));
            }
            if padding
                .offset
                .checked_add(padding.nbytes)
                .is_none_or(|end| end > view.nbytes)
            {
                return Err(invalid("weight padding is outside its view"));
            }
        }
    }
    Ok(())
}

/// Validate affine byte pieces. Empty pieces retain the legacy semantics and
/// are not interpreted here; present pieces are bounded raw-byte maps whose
/// destination must stay inside the owning view. Source bounds remain the
/// producer's checkpoint declaration because the catalog carries no source
/// tensor length.
fn validate_weight_pieces(source: &wire::WeightSource, view: &wire::PreparedWeightView) -> Result<()> {
    if source.pieces.is_empty() {
        return Ok(());
    }
    for piece in &source.pieces {
        let axes = piece.extents.len();
        if axes > MAX_PIECE_AXES
            || piece.source_strides.len() != axes
            || piece.destination_strides.len() != axes
        {
            return Err(invalid("weight piece axes disagree with its strides"));
        }
        if piece.contiguous_bytes == 0 || piece.contiguous_bytes > view.nbytes {
            return Err(invalid("weight piece has an invalid contiguous run"));
        }
        let mut source_span = piece.contiguous_bytes;
        let mut destination_span = piece.contiguous_bytes;
        for ((extent, source_stride), destination_stride) in piece
            .extents
            .iter()
            .zip(&piece.source_strides)
            .zip(&piece.destination_strides)
        {
            if *extent == 0 || *source_stride == 0 || *destination_stride == 0 {
                return Err(invalid("weight piece has an empty extent or stride"));
            }
            source_span = source_span
                .checked_add(
                    (*extent - 1)
                        .checked_mul(*source_stride)
                        .ok_or_else(|| invalid("weight piece source extent overflow"))?,
                )
                .ok_or_else(|| invalid("weight piece source extent overflow"))?;
            destination_span = destination_span
                .checked_add(
                    (*extent - 1)
                        .checked_mul(*destination_stride)
                        .ok_or_else(|| invalid("weight piece destination extent overflow"))?,
                )
                .ok_or_else(|| invalid("weight piece destination extent overflow"))?;
        }
        piece
            .source_offset
            .checked_add(source_span)
            .ok_or_else(|| invalid("weight piece source bounds overflow"))?;
        let destination_end = piece
            .destination_offset
            .checked_add(destination_span)
            .ok_or_else(|| invalid("weight piece destination bounds overflow"))?;
        if destination_end > view.nbytes {
            return Err(invalid("weight piece is outside its owner view"));
        }
    }
    Ok(())
}

/// Whether `id` is a valid Hugging Face `ORG/NAME` repository identifier.
///
/// Both segments must be non-empty, at most 128 ASCII bytes, composed of
/// `[A-Za-z0-9._-]`, free of `..`, and must neither start nor end with `.` or `-`.
/// Double hyphens such as `org/model--v2` are valid Hugging Face identifiers.
pub fn is_valid_repository_id(id: &str) -> bool {
    let Some((org, name)) = id.split_once('/') else {
        return false;
    };
    if name.contains('/') {
        return false;
    }
    [org, name].into_iter().all(|segment| {
        !segment.is_empty()
            && segment.len() <= 128
            && !segment.starts_with(['.', '-'])
            && !segment.ends_with(['.', '-'])
            && !segment.contains("..")
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    })
}

/// Validate one unsigned external Hugging Face repository hint.
pub fn validate_external_repository_hint(hint: &wire::ExternalRepositoryHint) -> Result<()> {
    if hint.id == 0 {
        return Err(invalid("external repository hint id must be nonzero"));
    }
    if !hint.repository.is_empty() && !is_valid_repository_id(&hint.repository) {
        return Err(invalid("invalid external repository identifier"));
    }
    if hint.commit_sha.len() != 40
        || !hint
            .commit_sha
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(invalid(
            "external repository commit_sha must be 40 lowercase hex characters",
        ));
    }
    Ok(())
}

/// Validate physical locations. These are unsigned hints; a core that omits or misplaces one
/// fails its payload digest check when the payload is read, never with wrong bytes.
pub fn validate_locations(set: &wire::LocationSet) -> Result<()> {
    if set.version != FORMAT_VERSION {
        return Err(invalid("unsupported location set version"));
    }
    if set.locations.len() > MAX_LOCATIONS {
        return Err(invalid("too many payload locations"));
    }
    if set.external_repositories.len() > MAX_EXTERNAL_REPOSITORIES {
        return Err(invalid("too many external repository hints"));
    }
    let mut repo_ids = BTreeSet::new();
    for hint in &set.external_repositories {
        validate_external_repository_hint(hint)?;
        if !repo_ids.insert(hint.id) {
            return Err(invalid("duplicate external repository hint id"));
        }
    }
    let mut seen = BTreeSet::new();
    let mut seen_file_tensors: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut file_repo_ids: BTreeMap<&str, u32> = BTreeMap::new();
    for location in &set.locations {
        digest(&location.payload_id, "payload id")?;
        if !seen.insert(location.payload_id.as_slice()) {
            return Err(invalid("payload resolves to more than one location"));
        }
        location_path(&location.file)?;
        bounded_name(&location.tensor, 512, "payload tensor name")?;
        if location.external_repository_id != 0 {
            if !repo_ids.contains(&location.external_repository_id) {
                return Err(invalid(
                    "payload location references an absent external repository hint",
                ));
            }
            if location.file.is_empty() {
                return Err(invalid(
                    "external payload location must specify a relative companion path",
                ));
            }
        }
        if !seen_file_tensors.insert((location.file.as_str(), location.tensor.as_str())) {
            return Err(invalid(
                "distinct payloads collide on the same location path and tensor",
            ));
        }
        if !location.file.is_empty() {
            match file_repo_ids.entry(location.file.as_str()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(location.external_repository_id);
                }
                std::collections::btree_map::Entry::Occupied(slot)
                    if *slot.get() != location.external_repository_id =>
                {
                    return Err(invalid(
                        "distinct payloads collide on the same companion path across repositories",
                    ));
                }
                std::collections::btree_map::Entry::Occupied(_) => {}
            }
        }
    }
    for deployment in &set.available_deployments {
        bounded_name(deployment, 128, "deployment id")?;
    }
    Ok(())
}

/// Validate a location path: relative, beneath the core root, no traversal or separators
/// outside the allowed set. The empty path names the primary.
pub fn location_path(file: &str) -> Result<()> {
    if file.is_empty() {
        return Ok(());
    }
    if file.len() > 512 || file.bytes().any(|b| b == b'\\' || b == 0) {
        return Err(invalid("invalid location path"));
    }
    if file.starts_with('/') || file.ends_with('/') {
        return Err(invalid("location path must be relative"));
    }
    let mut components = 0usize;
    for component in file.split('/') {
        components += 1;
        if components > 16
            || component.is_empty()
            || component == "."
            || component == ".."
            || component.len() > 128
            || !component
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(invalid("invalid location path component"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    fn descriptor(id: u8, nbytes: u64) -> wire::PayloadDescriptor {
        wire::PayloadDescriptor {
            id: vec![id; 32],
            nbytes,
        }
    }
    fn slice(id: u8, offset: u64, nbytes: u64) -> wire::PayloadSlice {
        wire::PayloadSlice {
            payload_id: vec![id; 32],
            offset,
            nbytes,
        }
    }
    fn use_of(id: u8, offset: u64, nbytes: u64, role: wire::PayloadRole) -> wire::PayloadUse {
        wire::PayloadUse {
            slice: Some(slice(id, offset, nbytes)),
            role: role as i32,
        }
    }
    fn publisher() -> wire::PublisherMetadata {
        wire::PublisherMetadata {
            namespace: "example".into(),
            official_source: "https://huggingface.co/example/model".into(),
            development: false,
            license_name: "Example".into(),
            license_link: "https://example.com/license".into(),
            ranks: 0,
        }
    }
    fn initializer(offset: u64, nbytes: u64) -> wire::Initializer {
        wire::Initializer {
            allocation: "state".into(),
            destination_offset: offset,
            source: Some(use_of(1, 0, nbytes, wire::PayloadRole::Weights)),
        }
    }

    #[test]
    fn catalog_rejects_conflicting_lengths_and_bad_ids() {
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, 4096)).unwrap();
        catalog.insert(&descriptor(1, 4096)).unwrap();
        assert!(catalog.insert(&descriptor(1, 8192)).is_err());
        assert!(catalog.insert(&descriptor(1, 0)).is_err());
        assert!(
            catalog
                .insert(&wire::PayloadDescriptor {
                    id: vec![1; 31],
                    nbytes: 1
                })
                .is_err()
        );
        assert!(catalog.check_slice(&slice(2, 0, 1)).is_err());
        assert!(catalog.check_slice(&slice(1, 1, 4096)).is_err());
        assert!(catalog.check_slice(&slice(1, 0, 0)).is_err());
        assert_eq!(catalog.check_slice(&slice(1, 4096 - 16, 16)).unwrap(), 4096);
    }

    #[test]
    fn use_roles_are_checked_per_consuming_binding() {
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, 64)).unwrap();
        let weights = use_of(1, 0, 64, wire::PayloadRole::Weights);
        assert!(
            catalog
                .check_use(&weights, &[wire::PayloadRole::Weights])
                .is_ok()
        );
        assert!(
            catalog
                .check_use(&weights, &[wire::PayloadRole::Frontend])
                .is_err()
        );
        let unknown = wire::PayloadUse {
            slice: Some(slice(1, 0, 64)),
            role: 0,
        };
        assert!(
            catalog
                .check_use(&unknown, &[wire::PayloadRole::Weights])
                .is_err()
        );
        let absent = use_of(9, 0, 64, wire::PayloadRole::Weights);
        assert!(
            catalog
                .check_use(&absent, &[wire::PayloadRole::Weights])
                .is_err()
        );
    }

    #[test]
    fn core_body_requires_identity_contract_and_unique_assets() {
        let body = wire::CoreBody {
            format_version: FORMAT_VERSION,
            core_id: vec![7; 32],
            model_identity: "model".into(),
            hardware_identity: "sm120".into(),
            publisher: Some(publisher()),
            frontend: Some(runtime::FrontendSettings::default()),
            sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
            payloads: vec![descriptor(1, 64)],
            assets: vec![wire::FrontendAsset {
                name: "tokenizer".into(),
                payload: Some(use_of(1, 0, 64, wire::PayloadRole::Frontend)),
                sha256: vec![0; 32],
            }],
            deployments: vec![wire::DeploymentCommitment {
                deployment_id: "sm120-tp1".into(),
                body_digest: vec![3; 32],
            }],
        };
        assert!(validate_core(&body).is_ok());
        let mut wrong_version = body.clone();
        wrong_version.format_version = FORMAT_VERSION + 1;
        assert!(validate_core(&wrong_version).is_err());
        let mut partial_asset = body.clone();
        partial_asset.assets[0]
            .payload
            .as_mut()
            .unwrap()
            .slice
            .as_mut()
            .unwrap()
            .nbytes = 32;
        assert!(validate_core(&partial_asset).is_err());
        let mut duplicate = body.clone();
        duplicate.assets.push(body.assets[0].clone());
        assert!(validate_core(&duplicate).is_err());
        let mut no_link = body.clone();
        no_link.publisher.as_mut().unwrap().license_link.clear();
        assert!(validate_core(&no_link).is_ok());
        let mut link_only = body.clone();
        link_only.publisher.as_mut().unwrap().license_name.clear();
        assert!(validate_core(&link_only).is_err());
        let mut no_license = body;
        no_license.publisher.as_mut().unwrap().license_name.clear();
        no_license.publisher.as_mut().unwrap().license_link.clear();
        assert!(validate_core(&no_license).is_ok());
    }

    fn module_rank() -> (wire::RankBody, Catalog) {
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, 64)).unwrap();
        catalog.insert(&descriptor(2, 32)).unwrap();
        catalog.insert(&descriptor(3, 32)).unwrap();
        let resource = |id, kind| wire::ExecutableResource {
            resource_id: id,
            kind,
            stored: Some(slice(2 + (id as u8 - 4).min(1), 0, 32)),
            decoded_nbytes: 16,
            chunk_nbytes: MAX_CHUNK as u32,
            chunk_sha256: vec![vec![0; 32]],
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(runtime::Context::default()),
            allocations: vec![wire::Allocation {
                name: "state".into(),
                nbytes: 4096,
                alignment: 4096,
                address: Some(0x1000_0000),
                memory: runtime::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![wire::Initializer {
                allocation: "state".into(),
                destination_offset: 0,
                source: Some(use_of(1, 0, 64, wire::PayloadRole::InitialState)),
            }],
            resources: vec![
                resource(4, wire::ExecutableKind::Cubin as i32),
                resource(5, wire::ExecutableKind::Graph as i32),
            ],
            modules: vec![wire::Module {
                name: "model".into(),
                cubin: 0,
                globals: vec![
                    wire::ModuleGlobal {
                        symbol: "first".into(),
                        nbytes: 8,
                        contents: Some(use_of(1, 0, 8, wire::PayloadRole::InitialState)),
                        relocations: vec![],
                    },
                    wire::ModuleGlobal {
                        symbol: "second".into(),
                        nbytes: 8,
                        contents: Some(use_of(1, 8, 8, wire::PayloadRole::InitialState)),
                        relocations: vec![],
                    },
                ],
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                flags: 0,
                resource: 1,
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            ..Default::default()
        };
        (rank, catalog)
    }

    #[test]
    fn cuda_symbols_preserve_long_names_and_reject_invalid_strings() {
        for symbol in ["_f0".to_owned(), format!("_Z{}", "template_parameter_".repeat(4096))] {
            let (mut rank, mut catalog) = module_rank();
            rank.functions.push(wire::Function {
                module: "model".into(),
                symbol: symbol.clone(),
                ..Default::default()
            });
            rank.modules[0].globals[0].symbol = symbol;
            validate_rank(&rank, 1, &mut catalog, &mut BTreeSet::new()).unwrap();
        }
        for invalid_symbol in ["", "kernel\0suffix", "kernel\nsuffix"] {
            for global in [false, true] {
                let (mut rank, mut catalog) = module_rank();
                if global {
                    rank.modules[0].globals[0].symbol = invalid_symbol.into();
                } else {
                    rank.functions.push(wire::Function {
                        module: "model".into(),
                        symbol: invalid_symbol.into(),
                        ..Default::default()
                    });
                }
                let error = validate_rank(&rank, 1, &mut catalog, &mut BTreeSet::new()).unwrap_err();
                assert!(error.to_string().contains(if global { "module symbol" } else { "function symbol" }));
            }
        }
    }

    #[test]
    fn module_globals_may_share_slices_of_one_payload() {
        let (rank, mut catalog) = module_rank();
        let mut ids = BTreeSet::new();
        assert!(validate_rank(&rank, 1, &mut catalog, &mut ids).is_ok());
        let mut wrong = rank.clone();
        wrong.modules[0].globals[0].nbytes = 16;
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, 64)).unwrap();
        catalog.insert(&descriptor(2, 32)).unwrap();
        catalog.insert(&descriptor(3, 32)).unwrap();
        let mut ids = BTreeSet::new();
        assert!(validate_rank(&wrong, 1, &mut catalog, &mut ids).is_err());
    }

    #[test]
    fn runtime_sized_extent_rounding_is_checked() {
        let allocation = wire::Allocation {
            name: "pages".into(),
            nbytes: 0,
            alignment: 4096,
            address: Some(0x1000_0000),
            memory: runtime::Memory::Device as i32,
            sizing: Some(runtime::Sizing {
                capacity: 1,
                unit_bytes: u64::MAX / 2,
                maximum: 2,
                minimum: 0,
                pin_in_device: false,
            }),
            relocations: vec![],
        };
        assert!(allocation_extent(&allocation).is_err());
        let mut ok = allocation;
        ok.sizing = Some(runtime::Sizing {
            capacity: 1,
            unit_bytes: 300,
            maximum: 100,
            minimum: 10,
            pin_in_device: false,
        });
        assert_eq!(allocation_extent(&ok).unwrap(), 32768);
        ok.sizing.as_mut().unwrap().pin_in_device = true;
        assert_eq!(allocation_extent(&ok).unwrap(), 32768);
        for non_kv in [0, 2] {
            ok.sizing.as_mut().unwrap().capacity = non_kv;
            assert!(allocation_extent(&ok).is_err());
        }
        ok.sizing.as_mut().unwrap().capacity = 1;
        ok.sizing.as_mut().unwrap().pin_in_device = false;
        ok.sizing.as_mut().unwrap().minimum = 101;
        assert!(allocation_extent(&ok).is_err());
    }

    #[test]
    fn weight_views_must_fit_their_allocation_and_declare_geometry() {
        let extents = [("weights", 4096u64)];
        let view = |offset: u64, nbytes: u64| wire::PreparedWeightView {
            name: "layer.0".into(),
            group: "layer".into(),
            dtype: "f16".into(),
            element_bytes: 2,
            shape: vec![64, 32],
            stride: vec![32, 1],
            layout_type: "row".into(),
            allocation: 0,
            offset,
            nbytes,
            packing: None,
            sources: vec![],
            padding: vec![],
            statistics_domain: String::new(),
        };
        let catalog = |view| wire::PreparedWeightCatalog {
            version: 1,
            views: vec![view],
            unavailable: vec![],
        };
        assert!(validate_prepared_weights(&catalog(view(0, 4096)), &extents).is_ok());
        assert!(validate_prepared_weights(&catalog(view(1, 4096)), &extents).is_err());
        assert!(validate_prepared_weights(&catalog(view(4096, 1)), &extents).is_err());
        // A direct tensor view: no packing owner, empty layout type, torch strides.
        let mut direct = view(0, 4096);
        direct.layout_type.clear();
        direct.packing = None;
        assert!(validate_prepared_weights(&catalog(direct), &extents).is_ok());
        // A scalar owner: empty shape and stride, one element of bytes.
        let scalar = |nbytes: u64| wire::PreparedWeightView {
            name: "scale".into(),
            group: "layer".into(),
            dtype: "f32".into(),
            element_bytes: 4,
            shape: vec![],
            stride: vec![],
            layout_type: String::new(),
            allocation: 0,
            offset: 0,
            nbytes,
            packing: None,
            sources: vec![],
            padding: vec![],
            statistics_domain: String::new(),
        };
        assert!(validate_prepared_weights(&catalog(scalar(4)), &extents).is_ok());
        assert!(validate_prepared_weights(&catalog(scalar(2)), &extents).is_err());
        let mut wrong_stride = view(0, 64);
        wrong_stride.stride = vec![1];
        assert!(validate_prepared_weights(&catalog(wrong_stride), &extents).is_err());
        let mut missing_stride = view(0, 2);
        missing_stride.shape = vec![u64::MAX];
        missing_stride.stride.clear();
        assert!(validate_prepared_weights(&catalog(missing_stride), &extents).is_err());
        let mut empty_axis = view(0, 2);
        empty_axis.shape = vec![0, 2];
        empty_axis.stride = vec![2, 1];
        assert!(validate_prepared_weights(&catalog(empty_axis), &extents).is_err());
        let mut no_dtype = view(0, 64);
        no_dtype.dtype.clear();
        assert!(validate_prepared_weights(&catalog(no_dtype), &extents).is_err());
    }

    #[test]
    fn weight_pieces_are_bounded_and_legacy_sources_remain_empty() {
        let extents = [("weights", 16 << 30)];
        let view = |nbytes: u64| wire::PreparedWeightView {
            name: "experts.w1_fp4".into(),
            group: "experts".into(),
            dtype: "u8".into(),
            element_bytes: 1,
            shape: vec![nbytes],
            stride: vec![1],
            layout_type: String::new(),
            allocation: 0,
            offset: 0,
            nbytes,
            packing: None,
            sources: vec![
                wire::WeightSource {
                    tensor: "model.experts.0.up_proj.weight".into(),
                    ranges: vec![wire::TensorRange {
                        begin: 0,
                        end: 516096,
                    }],
                    concatenation_axis: 0,
                    piece_encoding: String::new(),
                    pieces: vec![wire::WeightPiece {
                        source_offset: 0,
                        destination_offset: 0,
                        contiguous_bytes: 4,
                        extents: vec![9, 4, 32, 112],
                        source_strides: vec![57344, 14336, 448, 4],
                        destination_strides: vec![57344, 4, 16, 512],
                    }],
                },
            ],
            padding: vec![],
            statistics_domain: String::new(),
        };
        let catalog = |view| wire::PreparedWeightCatalog {
            version: 1,
            views: vec![view],
            unavailable: vec![],
        };
        assert!(validate_prepared_weights(&catalog(view(516096)), &extents).is_ok());

        // A prior source without pieces serializes to the same legacy wire form.
        let legacy = wire::WeightSource {
            tensor: "model.embed.weight".into(),
            ranges: vec![wire::TensorRange { begin: 0, end: 8 }],
            concatenation_axis: 0,
            piece_encoding: String::new(),
            pieces: vec![],
        };
        let decoded = wire::WeightSource::decode(legacy.encode_to_vec().as_slice()).unwrap();
        assert!(decoded.pieces.is_empty());
        assert_eq!(decoded.ranges, legacy.ranges);

        // Prior wire data may carry field 4 pieces without field 5 encoding.
        let prior_pieces = [
            0x0a, 0x06, b'w', b'e', b'i', b'g', b'h', b't',
            0x12, 0x04, 0x08, 0x00, 0x10, 0x08,
            0x22, 0x06, 0x18, 0x04, 0x20, 0x01, 0x28, 0x01, 0x30, 0x01,
        ];
        let prior = wire::WeightSource::decode(&prior_pieces[..]).unwrap();
        assert_eq!(prior.pieces.len(), 1);
        assert_eq!(prior.pieces[0].contiguous_bytes, 4);
        assert!(prior.piece_encoding.is_empty());

        let mapped = view(516096).sources[0].clone();
        let decoded = wire::WeightSource::decode(mapped.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.pieces.len(), 1);
        assert_eq!(decoded.pieces[0].destination_strides, vec![57344, 4, 16, 512]);
        let roundtrip = wire::PreparedWeightView {
            sources: vec![decoded],
            ..view(516096)
        };
        assert!(validate_prepared_weights(&catalog(roundtrip), &extents).is_ok());

        // A serialized prior WeightSource has no field 4; its fixed bytes must
        // continue to decode and validate without reinterpretation.
        let prior_bytes = [
            0x0a, 0x06, b'w', b'e', b'i', b'g', b'h', b't',
            0x12, 0x04, 0x08, 0x00, 0x10, 0x08,
            0x18, 0x01,
        ];
        let prior_source = wire::WeightSource::decode(&prior_bytes[..]).unwrap();
        assert_eq!(prior_source.tensor, "weight");
        assert_eq!(prior_source.concatenation_axis, 1);
        assert!(prior_source.pieces.is_empty());
        let prior_view = wire::PreparedWeightView {
            sources: vec![prior_source],
            ..view(4096)
        };
        assert!(validate_prepared_weights(&catalog(prior_view), &extents).is_ok());

        // The w13 owner maps one local packed row per outer index; the
        // contiguous run is the packed row width, not local * row width.
        let w13_nbytes = 1152 * 3584;
        let w13_view = wire::PreparedWeightView {
            name: "experts.w1_fp4.actual".into(),
            shape: vec![w13_nbytes],
            stride: vec![1],
            nbytes: w13_nbytes,
            sources: vec![wire::WeightSource {
                tensor: "model.experts.0.up_proj.weight".into(),
                ranges: vec![wire::TensorRange { begin: 0, end: 1152 }],
                concatenation_axis: 0,
                piece_encoding: String::new(),
                pieces: vec![wire::WeightPiece {
                    source_offset: 0,
                    destination_offset: 0,
                    contiguous_bytes: 3584,
                    extents: vec![1152],
                    source_strides: vec![3584],
                    destination_strides: vec![3584],
                }],
            }],
            ..view(w13_nbytes)
        };
        assert!(validate_prepared_weights(&catalog(w13_view), &extents).is_ok());
        let mut overlapping = wire::PreparedWeightView {
            name: "experts.w1_fp4.overlap".into(),
            nbytes: w13_nbytes,
            ..view(w13_nbytes)
        };
        overlapping.sources[0].ranges[0].end = 1152;
        overlapping.sources[0].pieces[0].contiguous_bytes = 1152 * 3584;
        assert!(validate_prepared_weights(&catalog(overlapping), &extents).is_err());

        // A valid contiguous run may exceed 4 GiB; the owner bound is the limit.
        let large = wire::PreparedWeightView {
            name: "experts.large".into(),
            shape: vec![6 << 30],
            nbytes: 6 << 30,
            sources: vec![wire::WeightSource {
                tensor: "model.large.weight".into(),
                ranges: vec![wire::TensorRange { begin: 0, end: 6 << 30 }],
                concatenation_axis: 0,
                piece_encoding: String::new(),
                pieces: vec![wire::WeightPiece {
                    source_offset: 0,
                    destination_offset: 0,
                    contiguous_bytes: 5 << 30,
                    extents: vec![],
                    source_strides: vec![],
                    destination_strides: vec![],
                }],
            }],
            ..view(6 << 30)
        };
        assert!(validate_prepared_weights(&catalog(large), &extents).is_ok());

        // Source tensor rank is independent of a flattened prepared owner rank.
        let mut rank3 = view(4096);
        rank3.sources[0].pieces.clear();
        rank3.sources[0].ranges = vec![
            wire::TensorRange { begin: 0, end: 8 },
            wire::TensorRange { begin: 0, end: 4 },
            wire::TensorRange { begin: 0, end: 2 },
        ];
        assert!(validate_prepared_weights(&catalog(rank3), &extents).is_ok());
        let mut encoded_rank3 = view(4096);
        encoded_rank3.sources[0].ranges = vec![
            wire::TensorRange { begin: 0, end: 8 },
            wire::TensorRange { begin: 0, end: 4 },
            wire::TensorRange { begin: 0, end: 2 },
        ];
        encoded_rank3.sources[0].piece_encoding = "iq2_xs_desc_n64_k128_v1".into();
        encoded_rank3.sources[0].pieces = vec![wire::WeightPiece {
            source_offset: 0,
            destination_offset: 0,
            contiguous_bytes: 512,
            extents: vec![],
            source_strides: vec![],
            destination_strides: vec![],
        }];
        assert!(validate_prepared_weights(&catalog(encoded_rank3), &extents).is_ok());
        let mut too_many = view(4096);
        too_many.sources[0].pieces.clear();
        too_many.sources[0].ranges = (0..9).map(|_| wire::TensorRange { begin: 0, end: 1 }).collect();
        assert!(validate_prepared_weights(&catalog(too_many), &extents).is_err());

        let mut encoded = view(516096);
        encoded.sources[0].piece_encoding = "w4a16_mma_k16_n64_v1".into();
        assert!(validate_prepared_weights(&catalog(encoded), &extents).is_ok());
        let mut bad_encoding = view(516096);
        bad_encoding.sources[0].piece_encoding = "bad encoding".into();
        assert!(validate_prepared_weights(&catalog(bad_encoding), &extents).is_err());

        let mut invalid = view(516096);
        let piece = &mut invalid.sources[0].pieces[0];
        piece.extents.push(1);
        assert!(validate_prepared_weights(&catalog(invalid), &extents).is_err());

        let mut overflow = view(516096);
        overflow.sources[0].pieces[0].destination_offset = u64::MAX;
        assert!(validate_prepared_weights(&catalog(overflow), &extents).is_err());

        let mut outside = view(100);
        outside.sources[0].pieces[0].destination_strides = vec![57344, 4, 16, 512];
        outside.sources[0].pieces[0].destination_offset = 1;
        assert!(validate_prepared_weights(&catalog(outside), &extents).is_err());

        let mut no_run = view(516096);
        no_run.sources[0].pieces[0].contiguous_bytes = 0;
        assert!(validate_prepared_weights(&catalog(no_run), &extents).is_err());
    }

    #[test]
    fn locations_reject_traversal_and_duplicates() {
        let set = wire::LocationSet {
            version: FORMAT_VERSION,
            locations: vec![wire::PayloadLocation {
                payload_id: vec![1; 32],
                file: "weights/layer-000.safetensors".into(),
                tensor: "flare.payload".into(),
                external_repository_id: 0,
            }],
            available_deployments: vec!["sm120-tp1".into()],
            external_repositories: vec![],
        };
        assert!(validate_locations(&set).is_ok());
        for file in [
            "../escape.safetensors",
            "/abs.safetensors",
            "weights/",
            "weights//x",
            "weights\\x",
            "a/../b",
        ] {
            let mut bad = set.clone();
            bad.locations[0].file = file.into();
            assert!(validate_locations(&bad).is_err(), "{file}");
        }
        let mut duplicate = set;
        duplicate.locations.push(duplicate.locations[0].clone());
        assert!(validate_locations(&duplicate).is_err());
        assert!(location_path("").is_ok());
    }

    #[test]
    fn locations_validate_external_repository_hints() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let valid = wire::LocationSet {
            version: FORMAT_VERSION,
            locations: vec![
                wire::PayloadLocation {
                    payload_id: vec![1; 32],
                    file: "weights/shard-00/group-000.safetensors".into(),
                    tensor: "flare.payload".into(),
                    external_repository_id: 1,
                },
                wire::PayloadLocation {
                    payload_id: vec![2; 32],
                    file: "weights/shared/group-000.safetensors".into(),
                    tensor: "flare.payload".into(),
                    external_repository_id: 2,
                },
            ],
            available_deployments: vec!["sm120-tp1".into()],
            external_repositories: vec![
                wire::ExternalRepositoryHint {
                    id: 1,
                    repository: String::new(),
                    commit_sha: sha.into(),
                },
                wire::ExternalRepositoryHint {
                    id: 2,
                    repository: "hyperflare-models/example-weights".into(),
                    commit_sha: sha.into(),
                },
            ],
        };
        assert!(validate_locations(&valid).is_ok());

        // Zero hint id is reserved for the local core repository.
        let mut zero_id = valid.clone();
        zero_id.external_repositories[0].id = 0;
        assert!(validate_locations(&zero_id).is_err());

        // Duplicate hint id is rejected.
        let mut dup_id = valid.clone();
        dup_id.external_repositories[1].id = 1;
        assert!(validate_locations(&dup_id).is_err());

        // Dangling reference to an absent hint id is rejected.
        let mut dangling = valid.clone();
        dangling.locations[0].external_repository_id = 99;
        assert!(validate_locations(&dangling).is_err());

        // External location with empty file (primary) is rejected.
        let mut empty_file = valid.clone();
        empty_file.locations[0].file.clear();
        assert!(validate_locations(&empty_file).is_err());

        // Invalid commit_sha (uppercase or wrong length) is rejected.
        for bad_sha in [
            "0123456789ABCDEF0123456789abcdef01234567",
            "0123456789abcdef",
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        ] {
            let mut bad = valid.clone();
            bad.external_repositories[0].commit_sha = bad_sha.into();
            assert!(validate_locations(&bad).is_err(), "{bad_sha}");
        }

        // Valid Hugging Face double-hyphen repository identifiers are accepted.
        let mut double_hyphen = valid.clone();
        double_hyphen.external_repositories[1].repository = "my--org/model--v2.1_rc1".into();
        assert!(validate_locations(&double_hyphen).is_ok());

        // Invalid repository identifiers are rejected.
        for bad_repo in [
            "no-slash",
            "a/b/c",
            "../escape",
            "org/..",
            "org/name with space",
            "https://huggingface.co/org/name",
            ".org/model",
            "org/.model",
            "-org/model",
            "org/-model",
            "org./model",
            "org/model.",
            "org-/model",
            "org/model-",
            "org/model..v2",
        ] {
            let mut bad = valid.clone();
            bad.external_repositories[1].repository = bad_repo.into();
            assert!(validate_locations(&bad).is_err(), "{bad_repo}");
        }

        // Colliding relative file across different external_repository_id values (1 vs 2) is rejected.
        let mut cross_external = valid.clone();
        cross_external.locations[1].file = cross_external.locations[0].file.clone();
        assert!(validate_locations(&cross_external).is_err());

        // Colliding relative file across external_repository_id 1 vs 2 even with distinct tensors is rejected.
        cross_external.locations[1].tensor = "other.tensor".into();
        assert!(validate_locations(&cross_external).is_err());

        // Colliding relative file between local (0) and external (1) is rejected.
        let mut local_vs_external = valid.clone();
        local_vs_external.locations[1].external_repository_id = 0;
        local_vs_external.locations[1].file = local_vs_external.locations[0].file.clone();
        assert!(validate_locations(&local_vs_external).is_err());

        // Distinct payloads sharing the same (file, tensor) in the same repo are rejected.
        let mut same_file_tensor = valid.clone();
        same_file_tensor.locations[1].external_repository_id = 1;
        same_file_tensor.locations[1].file = same_file_tensor.locations[0].file.clone();
        assert!(validate_locations(&same_file_tensor).is_err());

        // Distinct payloads in a single multi-tensor local companion with distinct tensors remain valid.
        let mut multi_tensor_local = valid;
        multi_tensor_local.external_repositories.clear();
        multi_tensor_local.locations[0].external_repository_id = 0;
        multi_tensor_local.locations[1].external_repository_id = 0;
        multi_tensor_local.locations[1].file = multi_tensor_local.locations[0].file.clone();
        multi_tensor_local.locations[0].tensor = "part0".into();
        multi_tensor_local.locations[1].tensor = "part1".into();
        assert!(validate_locations(&multi_tensor_local).is_ok());
    }

    #[test]
    fn executable_resources_are_not_limited_by_the_metadata_bound() {
        let decoded = MAX_BODY as u64 + 1;
        let stored = decoded / 2;
        let chunks = stored.div_ceil(MAX_CHUNK as u64);
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, stored)).unwrap();
        let resource = wire::ExecutableResource {
            resource_id: 3,
            kind: wire::ExecutableKind::Cubin as i32,
            stored: Some(slice(1, 0, stored)),
            decoded_nbytes: decoded,
            chunk_nbytes: MAX_CHUNK as u32,
            chunk_sha256: vec![vec![0; 32]; chunks as usize],
        };
        assert!(validate_resource(&resource, &catalog).is_ok());
        let mut too_many = resource.clone();
        too_many.decoded_nbytes = (MAX_EXECUTABLE_CHUNKS + 1) * MAX_CHUNK as u64;
        assert!(validate_resource(&too_many, &catalog).is_err());
        let mut inconsistent = resource.clone();
        inconsistent.chunk_sha256.pop();
        assert!(validate_resource(&inconsistent, &catalog).is_err());
    }

    #[test]
    fn initializers_must_be_disjoint_and_in_bounds() {
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, 4096)).unwrap();
        let body = |initializers| wire::RankBody {
            initializers,
            ..Default::default()
        };
        let extents = BTreeMap::from([("state", 8192u64)]);
        assert!(
            validate_initializers(
                &body(vec![initializer(0, 4096), initializer(4096, 4096)]),
                &extents,
                &catalog
            )
            .is_ok()
        );
        assert!(
            validate_initializers(
                &body(vec![initializer(0, 4096), initializer(2048, 4096)]),
                &extents,
                &catalog
            )
            .is_err()
        );
        // Leading holes stay zero: allocations start zeroed and need no initializer there.
        assert!(
            validate_initializers(&body(vec![initializer(4096, 4096)]), &extents, &catalog).is_ok()
        );
        assert!(
            validate_initializers(&body(vec![initializer(4096, 8192)]), &extents, &catalog)
                .is_err()
        );
        assert!(
            validate_initializers(&body(vec![initializer(0, 8192)]), &extents, &catalog).is_err()
        );
        let mut absent = initializer(0, 16);
        absent.allocation = "missing".into();
        assert!(validate_initializers(&body(vec![absent]), &extents, &catalog).is_err());
        let mut wrong_role = initializer(0, 16);
        wrong_role.source.as_mut().unwrap().role = wire::PayloadRole::Kernels as i32;
        assert!(validate_initializers(&body(vec![wrong_role]), &extents, &catalog).is_err());
    }
    #[test]
    fn qwen_eos_engram_without_token_map_is_valid() {
        let mut catalog = Catalog::new();
        catalog.insert(&descriptor(1, 80)).unwrap();
        catalog.insert(&descriptor(2, 20)).unwrap();
        let use_ = |id: u8, nbytes: u64| wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: vec![id; 32],
                offset: 0,
                nbytes,
            }),
            role: wire::PayloadRole::Weights as i32,
        };
        let table = wire::EngramTable {
            layer: 1,
            rows: 320001536,
            embedding_width: 160,
            scale_block: 16,
            weights: Some(use_(1, 80)),
            scales: Some(use_(2, 20)),
            hash: Some(wire::EngramHash {
                method: wire::engram_hash::Method::EosXorModulo as i32,
                orders: (2..=3).flat_map(|order| [order; 8]).collect(),
                primes: vec![2; 16],
                offsets: vec![0; 16],
                ..Default::default()
            }),
            weight_buffer: "ple_weights".into(),
            scale_buffer: "ple_scales".into(),
            hash_buffer: "ple_hashes".into(),
            request_buffer: "ple_requests".into(),
            ready_event: "ple_ready".into(),
            encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
            global_scale: 1.0,
            ..Default::default()
        };
        let engram = wire::Engram {
            token_map: vec![],
            pad_token_id: 1,
            compressed_vocabulary: 248320,
            tables: vec![table.clone()],
        };
        assert!(validate_engram(&engram, 1, &catalog).is_ok());

        let mut wrong_hash = engram.clone();
        wrong_hash.tables[0].hash.as_mut().unwrap().method =
            wire::engram_hash::Method::XorModulo as i32;
        assert!(validate_engram(&wrong_hash, 1, &catalog).is_err());

        let mut no_request = engram.clone();
        no_request.tables[0].request_buffer.clear();
        assert!(validate_engram(&no_request, 1, &catalog).is_err());

        let mut mapped = engram.clone();
        mapped.token_map = vec![0, 1];
        let error = validate_engram(&mapped, 1, &catalog).unwrap_err().to_string();
        assert!(error.contains("requires XOR-modulo"), "{error}");

        let mut mapped_xor = mapped;
        mapped_xor.tables[0].hash.as_mut().unwrap().method =
            wire::engram_hash::Method::XorModulo as i32;
        assert!(validate_engram(&mapped_xor, 1, &catalog).is_ok());
    }

    #[test]
    fn bf16_identity_single_plane_engram_validation() {
        let mut catalog = Catalog::new();
        let rows = 4u64;
        let width = 8960u32;
        let nbytes = rows * u64::from(width) * 2;
        let half = (rows / 2) * u64::from(width) * 2;
        catalog.insert(&descriptor(1, nbytes)).unwrap();
        catalog.insert(&descriptor(2, 64)).unwrap();
        catalog.insert(&descriptor(3, half)).unwrap();
        catalog.insert(&descriptor(4, half)).unwrap();
        let use_ = |id: u8, bytes: u64| wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: vec![id; 32],
                offset: 0,
                nbytes: bytes,
            }),
            role: wire::PayloadRole::Weights as i32,
        };
        let table = wire::EngramTable {
            layer: 0,
            rows,
            embedding_width: width,
            scale_block: 0,
            weights: Some(use_(1, nbytes)),
            scales: None,
            hash: Some(wire::EngramHash {
                method: wire::engram_hash::Method::Identity as i32,
                ..Default::default()
            }),
            weight_buffer: "ple_weights".into(),
            scale_buffer: String::new(),
            hash_buffer: "ple_hashes".into(),
            request_buffer: "ple_requests".into(),
            ready_event: "ple_ready".into(),
            encoding: wire::engram_table::Encoding::Bf16 as i32,
            global_scale: 0.0,
            ..Default::default()
        };
        let engram = wire::Engram {
            token_map: vec![],
            pad_token_id: 0,
            compressed_vocabulary: rows as u32,
            tables: vec![table],
        };
        assert!(validate_engram(&engram, 1, &catalog).is_ok());

        let assert_err = |candidate: &wire::Engram, ranks: u32, needle: &str| {
            let err = validate_engram(candidate, ranks, &catalog).unwrap_err().to_string();
            assert!(err.contains(needle), "expected {needle:?}, got {err:?}");
        };

        let mut bad_size = engram.clone();
        bad_size.tables[0].weights = Some(use_(1, 17920));
        assert_err(&bad_size, 1, "plane size mismatch");

        let mut bad_vocab = engram.clone();
        bad_vocab.compressed_vocabulary = 2;
        assert_err(&bad_vocab, 1, "mismatched vocabulary");

        let mut with_scales = engram.clone();
        with_scales.tables[0].scales = Some(use_(2, 64));
        assert_err(&with_scales, 1, "cannot carry scales plane");

        let mut with_scale_buf = engram.clone();
        with_scale_buf.tables[0].scale_buffer = "ple_scales".into();
        assert_err(&with_scale_buf, 1, "cannot carry scale metadata");

        let mut with_hash_arrays = engram.clone();
        with_hash_arrays.tables[0].hash.as_mut().unwrap().orders = vec![1];
        assert_err(&with_hash_arrays, 1, "cannot carry hash arrays");

        let mut no_request = engram.clone();
        no_request.tables[0].request_buffer.clear();
        assert_err(&no_request, 1, "requires request delivery");

        let mut neg_zero = engram.clone();
        neg_zero.tables[0].global_scale = -0.0;
        assert_err(&neg_zero, 1, "cannot carry scale metadata");

        let mut partitioned = engram;
        partitioned.tables[0].weights = None;
        partitioned.tables[0].shards = vec![
            wire::EngramTableShard {
                rank: 0,
                first_row: 0,
                rows: 2,
                weights: Some(use_(3, half)),
                scales: None,
            },
            wire::EngramTableShard {
                rank: 1,
                first_row: 2,
                rows: 2,
                weights: Some(use_(4, half)),
                scales: None,
            },
        ];
        assert!(validate_engram(&partitioned, 2, &catalog).is_ok());

        let mut gapped = partitioned.clone();
        gapped.tables[0].shards[0].rows = 1;
        gapped.tables[0].shards[0].weights = Some(use_(3, u64::from(width) * 2));
        assert_err(&gapped, 2, "must cover table rows in rank order");

        let mut short_tail = partitioned.clone();
        short_tail.tables[0].shards[1].rows = 1;
        short_tail.tables[0].shards[1].weights = Some(use_(4, u64::from(width) * 2));
        assert_err(&short_tail, 2, "must cover all table rows");

        let mut wrong_order = partitioned.clone();
        wrong_order.tables[0].shards.swap(0, 1);
        assert_err(&wrong_order, 2, "must cover table rows in rank order");

        let mut bad_shard_bytes = partitioned.clone();
        bad_shard_bytes.tables[0].shards[0].weights = Some(use_(3, u64::from(width) * 2));
        assert_err(&bad_shard_bytes, 2, "partition size mismatch");

        let mut shard_with_scales = partitioned.clone();
        shard_with_scales.tables[0].shards[0].scales = Some(use_(2, 64));
        assert_err(&shard_with_scales, 2, "cannot carry scales plane");
    }

    #[test]
    fn validates_single_plane_fp8_global_engram_table() {
        let mut catalog = Catalog::new();
        let rows = 4u64;
        let width = 128u32;
        let nbytes = rows * u64::from(width);
        let half = (rows / 2) * u64::from(width);
        catalog.insert(&descriptor(1, nbytes)).unwrap();
        catalog.insert(&descriptor(2, 64)).unwrap();
        catalog.insert(&descriptor(3, half)).unwrap();
        catalog.insert(&descriptor(4, half)).unwrap();
        let use_ = |id: u8, bytes: u64| wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: vec![id; 32],
                offset: 0,
                nbytes: bytes,
            }),
            role: wire::PayloadRole::Weights as i32,
        };
        let table = wire::EngramTable {
            layer: 1,
            rows,
            embedding_width: width,
            scale_block: 0,
            weights: Some(use_(1, nbytes)),
            scales: None,
            hash: Some(wire::EngramHash {
                method: wire::engram_hash::Method::EosXorModulo as i32,
                orders: vec![2; 16],
                multipliers: vec![1, 3, 5],
                primes: vec![2; 16],
                offsets: vec![0; 16],
            }),
            weight_buffer: "ple_weights".into(),
            scale_buffer: String::new(),
            hash_buffer: "ple_hashes".into(),
            request_buffer: "ple_requests".into(),
            ready_event: "ple_ready".into(),
            encoding: wire::engram_table::Encoding::Fp8E4m3Global as i32,
            global_scale: 0.25,
            ..Default::default()
        };
        let engram = wire::Engram {
            token_map: vec![],
            pad_token_id: 248044,
            compressed_vocabulary: 248320,
            tables: vec![table],
        };
        assert!(validate_engram(&engram, 1, &catalog).is_ok());

        let assert_err = |candidate: &wire::Engram, ranks: u32, needle: &str| {
            let err = validate_engram(candidate, ranks, &catalog).unwrap_err().to_string();
            assert!(err.contains(needle), "expected {needle:?}, got {err:?}");
        };

        for bad_scale in [0.0f32, -0.25, f32::NAN, f32::INFINITY] {
            let mut bad = engram.clone();
            bad.tables[0].global_scale = bad_scale;
            assert_err(&bad, 1, "finite positive global scale");
        }

        let mut bad_block = engram.clone();
        bad_block.tables[0].scale_block = 16;
        assert_err(&bad_block, 1, "cannot carry scale metadata");

        let mut with_scale_buf = engram.clone();
        with_scale_buf.tables[0].scale_buffer = "ple_scales".into();
        assert_err(&with_scale_buf, 1, "cannot carry scale metadata");

        let mut with_scales = engram.clone();
        with_scales.tables[0].scales = Some(use_(2, 64));
        assert_err(&with_scales, 1, "cannot carry scales plane");

        let mut bad_size = engram.clone();
        bad_size.tables[0].weights = Some(use_(1, nbytes - 1));
        assert_err(&bad_size, 1, "plane size mismatch");

        let mut partitioned = engram;
        partitioned.tables[0].weights = None;
        partitioned.tables[0].shards = vec![
            wire::EngramTableShard {
                rank: 0,
                first_row: 0,
                rows: 2,
                weights: Some(use_(3, half)),
                scales: None,
            },
            wire::EngramTableShard {
                rank: 1,
                first_row: 2,
                rows: 2,
                weights: Some(use_(4, half)),
                scales: None,
            },
        ];
        assert!(validate_engram(&partitioned, 2, &catalog).is_ok());

        let mut bad_shard_bytes = partitioned.clone();
        bad_shard_bytes.tables[0].shards[0].weights = Some(use_(3, u64::from(width)));
        assert_err(&bad_shard_bytes, 2, "partition size mismatch");

        // Multiple contiguous shards per rank allow cross-TP sharing of canonical shard files.
        let mut multi_shard = partitioned;
        let quarter = u64::from(width);
        let mut q_catalog = Catalog::new();
        for id in 11u8..=14 {
            q_catalog.insert(&descriptor(id, quarter)).unwrap();
        }
        let make_shards = |shard_ranks: [u32; 4]| {
            shard_ranks
                .into_iter()
                .enumerate()
                .map(|(i, rank)| wire::EngramTableShard {
                    rank,
                    first_row: i as u64,
                    rows: 1,
                    weights: Some(use_(11 + i as u8, quarter)),
                    scales: None,
                })
                .collect::<Vec<_>>()
        };
        multi_shard.tables[0].shards = make_shards([0, 0, 0, 0]);
        assert!(validate_engram(&multi_shard, 1, &q_catalog).is_ok());
        assert!(validate_engram(&multi_shard, 2, &q_catalog).is_err());

        multi_shard.tables[0].shards = make_shards([0, 0, 1, 1]);
        assert!(validate_engram(&multi_shard, 2, &q_catalog).is_ok());
        assert!(validate_engram(&multi_shard, 1, &q_catalog).is_err());
        assert!(validate_engram(&multi_shard, 4, &q_catalog).is_err());

        multi_shard.tables[0].shards = make_shards([0, 1, 2, 3]);
        assert!(validate_engram(&multi_shard, 4, &q_catalog).is_ok());

        for bad_ranks in [[0, 2, 2, 3], [0, 1, 0, 1], [1, 1, 2, 3], [0, 0, 1, 2]] {
            multi_shard.tables[0].shards = make_shards(bad_ranks);
            assert!(
                validate_engram(&multi_shard, 4, &q_catalog).is_err(),
                "expected rejection for shard ranks {bad_ranks:?}"
            );
        }
    }

    #[test]
    fn peer_memory_requires_owner_inclusive_unique_readers_and_unique_addresses() {
        let peer = |owner, address, readers| runtime::PeerMemory {
            owner,
            address,
            nbytes: 4096,
            readers,
        };
        let validate = |peers| {
            let (mut rank, mut catalog) = module_rank();
            rank.peers = peers;
            validate_rank(&rank, 2, &mut catalog, &mut BTreeSet::new())
        };
        assert!(
            validate(vec![
                peer(0, 0x1000, vec![0, 1]),
                peer(1, 0x2000, vec![1, 0]),
            ])
            .is_ok()
        );
        assert!(validate(vec![peer(0, 0x1000, vec![1])]).is_err());
        assert!(validate(vec![peer(0, 0x1000, vec![0, 0])]).is_err());
        assert!(validate(vec![peer(0, 0x1000, vec![0, 2])]).is_err());
        assert!(validate(vec![peer(0, 0x1000, vec![])]).is_err());
        assert!(
            validate(vec![
                peer(0, 0x1000, vec![0, 1]),
                peer(1, 0x1000, vec![0, 1]),
            ])
            .is_err()
        );
    }

    #[test]
    fn validate_rank_rejects_out_of_bounds_module_global_relocations() {
        let (mut rank, mut catalog) = module_rank();
        let offset = rank.modules[0].globals[0].nbytes;
        let allocation = rank.allocations[0].name.clone();
        rank.modules[0].globals[0].relocations.push(runtime::Relocation {
            offset,
            kind: runtime::RelocationKind::Pointer as i32,
            target: Some(runtime::Reference {
                allocation,
                offset: 0,
            }),
        });
        let error = validate_rank(&rank, 1, &mut catalog, &mut BTreeSet::new())
            .unwrap_err()
            .to_string();
        assert!(error.contains("relocation is outside its module global"), "{error}");
    }

    #[test]
    fn visit_payload_uses_covers_all_rank_payload_categories() {
        let (mut rank, _) = module_rank();
        let init_id = vec![0x11; 32];
        let strided_id = vec![0x12; 32];
        let dir_id = vec![0x22; 32];
        let seg0_id = vec![0x33; 32];
        let seg1_id = vec![0x44; 32];
        rank.initializers.push(wire::Initializer {
            allocation: "weights".into(),
            destination_offset: 0,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: init_id.clone(),
                    offset: 0,
                    nbytes: 16,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
        });
        rank.strided_initializers.push(wire::StridedInitializer {
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: strided_id.clone(),
                    offset: 0,
                    nbytes: 64,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
            record_stride: 32,
            record_count: 2,
            fields: vec![wire::StridedField {
                allocation: "weights".into(),
                destination_offset: 64,
                destination_stride: 16,
                source_offset: 0,
                nbytes: 16,
                inner_count: 0,
                inner_source_stride: 0,
                inner_destination_stride: 0,
            }],
        });
        rank.external_extents.push(wire::ExternalExtentTable {
            channel: "experts".into(),
            directory: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: dir_id.clone(),
                    offset: 0,
                    nbytes: 24,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
            segments: vec![
                wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: seg0_id.clone(),
                        offset: 0,
                        nbytes: 4096,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                },
                wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: seg1_id.clone(),
                        offset: 0,
                        nbytes: 8192,
                    }),
                    role: wire::PayloadRole::InitialState as i32,
                },
            ],
        });

        let mut visited = Vec::new();
        rank.visit_payload_uses(|use_| {
            let tag = match use_ {
                RankPayloadUse::Initializer(..) => "init",
                RankPayloadUse::StridedInitializer(..) => "strided",
                RankPayloadUse::ModuleGlobal(..) => "global",
                RankPayloadUse::ExternalExtentDirectory(..) => "ext_dir",
                RankPayloadUse::ExternalExtentSegment(..) => "ext_seg",
                RankPayloadUse::ExecutableResource(..) => "exec",
            };
            visited.push((tag, use_.slice().unwrap().payload_id.clone()));
        });
        let existing_init = rank.initializers[0]
            .source
            .as_ref()
            .unwrap()
            .slice
            .as_ref()
            .unwrap()
            .payload_id
            .clone();
        let existing_globals: Vec<_> = rank
            .modules
            .iter()
            .flat_map(|module| module.globals.iter())
            .map(|global| {
                (
                    "global",
                    global
                        .contents
                        .as_ref()
                        .unwrap()
                        .slice
                        .as_ref()
                        .unwrap()
                        .payload_id
                        .clone(),
                )
            })
            .collect();
        let mut expected = vec![
            ("init", existing_init),
            ("init", init_id),
            ("strided", strided_id),
        ];
        expected.extend(existing_globals);
        expected.extend([
            ("ext_dir", dir_id),
            ("ext_seg", seg0_id),
            ("ext_seg", seg1_id),
            (
                "exec",
                rank.resources[0].stored.as_ref().unwrap().payload_id.clone(),
            ),
            (
                "exec",
                rank.resources[1].stored.as_ref().unwrap().payload_id.clone(),
            ),
        ]);
        assert_eq!(visited, expected);
    }

    #[test]
    fn validate_external_extents_checks_directory_slice_length() {
        let (mut rank, mut catalog) = module_rank();
        // Whole payload is 30 bytes (not a multiple of 24), while the directory slice is 24 bytes.
        let combined_id = vec![0x55; 32];
        let seg_id = vec![0x66; 32];
        catalog
            .insert_all(&[
                wire::PayloadDescriptor {
                    id: combined_id.clone(),
                    nbytes: 30,
                },
                wire::PayloadDescriptor {
                    id: seg_id.clone(),
                    nbytes: 4096,
                },
            ])
            .unwrap();
        rank.external_extents.push(wire::ExternalExtentTable {
            channel: "experts".into(),
            directory: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: combined_id.clone(),
                    offset: 4,
                    nbytes: 24,
                }),
                role: wire::PayloadRole::InitialState as i32,
            }),
            segments: vec![wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: seg_id,
                    offset: 0,
                    nbytes: 4096,
                }),
                role: wire::PayloadRole::Weights as i32,
            }],
        });
        validate_rank(&rank, 1, &mut catalog.clone(), &mut BTreeSet::new()).unwrap();

        // Whole payload is 48 bytes (multiple of 24), while the directory slice is 12 bytes (invalid).
        let bad_id = vec![0x77; 32];
        catalog
            .insert(&wire::PayloadDescriptor {
                id: bad_id.clone(),
                nbytes: 48,
            })
            .unwrap();
        rank.external_extents[0].directory = Some(wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: bad_id,
                offset: 0,
                nbytes: 12,
            }),
            role: wire::PayloadRole::InitialState as i32,
        });
        let err = validate_rank(&rank, 1, &mut catalog, &mut BTreeSet::new())
            .unwrap_err()
            .to_string();
        assert!(err.contains("multiple of entry size"), "{err}");
    }

    #[test]
    fn validate_strided_initializers_bounds_padding_and_overlap() {
        let (mut rank, mut catalog) = module_rank();
        // Existing rank has a 64-byte "weights" allocation initialized at [0..64].
        // Add two separate destination allocations for scattered fields.
        rank.allocations.push(wire::Allocation {
            name: "w1".into(),
            nbytes: 128,
            alignment: 64,
            address: Some(0x2000_0000),
            memory: runtime::Memory::Device as i32,
            sizing: None,
            relocations: vec![],
        });
        rank.allocations.push(wire::Allocation {
            name: "w2".into(),
            nbytes: 64,
            alignment: 64,
            address: Some(0x2000_1000),
            memory: runtime::Memory::Device as i32,
            sizing: None,
            relocations: vec![],
        });
        let slab_id = vec![0x88; 32];
        // 4 records of 64 bytes each (32B w1 + 16B w2 + 16B tail padding).
        catalog
            .insert(&wire::PayloadDescriptor {
                id: slab_id.clone(),
                nbytes: 256,
            })
            .unwrap();
        rank.strided_initializers.push(wire::StridedInitializer {
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: slab_id.clone(),
                    offset: 0,
                    nbytes: 256,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
            record_stride: 64,
            record_count: 4,
            fields: vec![
                wire::StridedField {
                    allocation: "w1".into(),
                    destination_offset: 0,
                    destination_stride: 32,
                    source_offset: 0,
                    nbytes: 32,
                    inner_count: 0,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                },
                wire::StridedField {
                    allocation: "w2".into(),
                    destination_offset: 0,
                    destination_stride: 16,
                    source_offset: 32,
                    nbytes: 16,
                    inner_count: 0,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                },
            ],
        });
        validate_rank(&rank, 1, &mut catalog.clone(), &mut BTreeSet::new()).unwrap();

        // Source record_count * record_stride exceeding slice must fail.
        let mut bad_count = rank.clone();
        bad_count.strided_initializers[0].record_count = 5;
        assert!(validate_rank(&bad_count, 1, &mut catalog.clone(), &mut BTreeSet::new()).is_err());

        // Destination stride smaller than field nbytes must fail.
        let mut bad_stride = rank.clone();
        bad_stride.strided_initializers[0].fields[0].destination_stride = 16;
        assert!(validate_rank(&bad_stride, 1, &mut catalog.clone(), &mut BTreeSet::new()).is_err());

        // Field overflowing destination allocation must fail.
        let mut bad_dest = rank.clone();
        bad_dest.strided_initializers[0].fields[0].destination_offset = 1;
        assert!(validate_rank(&bad_dest, 1, &mut catalog.clone(), &mut BTreeSet::new()).is_err());

        // Overlapping with a plain initializer on the same allocation must fail.
        let mut bad_overlap = rank.clone();
        bad_overlap.initializers.push(wire::Initializer {
            allocation: "w1".into(),
            destination_offset: 64,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: slab_id,
                    offset: 0,
                    nbytes: 16,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
        });
        let err = validate_rank(&bad_overlap, 1, &mut catalog.clone(), &mut BTreeSet::new())
            .unwrap_err()
            .to_string();
        assert!(err.contains("overlap"), "{err}");

        // Targeting a runtime-sized allocation must fail.
        let mut bad_sized = rank.clone();
        bad_sized.allocations.push(wire::Allocation {
            name: "pool".into(),
            nbytes: 0,
            alignment: 4096,
            address: Some(0x2001_0000),
            memory: runtime::Memory::Device as i32,
            sizing: Some(runtime::Sizing {
                capacity: runtime::Capacity::DevicePool as i32,
                unit_bytes: 4096,
                maximum: 4,
                minimum: 1,
                pin_in_device: false,
            }),
            relocations: vec![],
        });
        bad_sized.strided_initializers[0].fields[0].allocation = "pool".into();
        assert!(validate_rank(&bad_sized, 1, &mut catalog, &mut BTreeSet::new()).is_err());
    }

    #[test]
    fn validate_3d_strided_and_interleaved_shards() {
        let (mut rank, mut catalog) = module_rank();
        // Destination allocation holds 4 experts of a [8 rows, 64 bytes/row] matrix = 2048 bytes,
        // populated by two interleaved column shards (32 bytes/row each).
        rank.allocations.push(wire::Allocation {
            name: "experts".into(),
            nbytes: 2048,
            alignment: 64,
            address: Some(0x2000_0000),
            memory: runtime::Memory::Device as i32,
            sizing: None,
            relocations: vec![],
        });
        let shard0_id = vec![0x91; 32];
        let shard1_id = vec![0x92; 32];
        // Each shard has 4 records of 8 * 32 = 256 bytes each = 1024 bytes.
        for id in [&shard0_id, &shard1_id] {
            catalog
                .insert(&wire::PayloadDescriptor {
                    id: id.clone(),
                    nbytes: 1024,
                })
                .unwrap();
        }
        let make_strided = |id: &Vec<u8>, dst_offset: u64| wire::StridedInitializer {
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: id.clone(),
                    offset: 0,
                    nbytes: 1024,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
            record_stride: 256,
            record_count: 4,
            fields: vec![wire::StridedField {
                allocation: "experts".into(),
                destination_offset: dst_offset,
                destination_stride: 512,
                source_offset: 0,
                nbytes: 32,
                inner_count: 8,
                inner_source_stride: 32,
                inner_destination_stride: 64,
            }],
        };
        rank.strided_initializers.push(make_strided(&shard0_id, 0));
        rank.strided_initializers.push(make_strided(&shard1_id, 32));
        validate_rank(&rank, 1, &mut catalog.clone(), &mut BTreeSet::new()).unwrap();

        // 1-byte phase overlap between the two interleaved shards must fail.
        let mut overlap = rank.clone();
        overlap.strided_initializers[1].fields[0].destination_offset = 31;
        let err = validate_rank(&overlap, 1, &mut catalog.clone(), &mut BTreeSet::new())
            .unwrap_err()
            .to_string();
        assert!(err.contains("overlap"), "{err}");

        // Inner destination stride smaller than nbytes must fail.
        let mut bad_inner = rank.clone();
        bad_inner.strided_initializers[0].fields[0].inner_destination_stride = 16;
        assert!(validate_rank(&bad_inner, 1, &mut catalog.clone(), &mut BTreeSet::new()).is_err());

        // Nonzero inner stride with inner_count == 0 must fail.
        let mut stray_stride = rank.clone();
        stray_stride.strided_initializers[0].fields[0].inner_count = 0;
        assert!(
            validate_rank(&stray_stride, 1, &mut catalog.clone(), &mut BTreeSet::new()).is_err()
        );

        // Two-level interleaving: 2 halves per outer record, each half composed of 2 inner shards.
        let mut two_level = module_rank().0;
        two_level.allocations.push(wire::Allocation {
            name: "experts2".into(),
            nbytes: 4096,
            alignment: 64,
            address: Some(0x2000_0000),
            memory: runtime::Memory::Device as i32,
            sizing: None,
            relocations: vec![],
        });
        let mut two_level_cat = module_rank().1;
        for (i, dst_off) in [0u64, 32, 512, 544].into_iter().enumerate() {
            let id = vec![0xa0 + i as u8; 32];
            two_level_cat
                .insert(&wire::PayloadDescriptor {
                    id: id.clone(),
                    nbytes: 1024,
                })
                .unwrap();
            two_level.strided_initializers.push(wire::StridedInitializer {
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id,
                        offset: 0,
                        nbytes: 1024,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
                record_stride: 256,
                record_count: 4,
                fields: vec![wire::StridedField {
                    allocation: "experts2".into(),
                    destination_offset: dst_off,
                    destination_stride: 1024,
                    source_offset: 0,
                    nbytes: 32,
                    inner_count: 8,
                    inner_source_stride: 32,
                    inner_destination_stride: 64,
                }],
            });
        }
        validate_rank(&two_level, 1, &mut two_level_cat, &mut BTreeSet::new()).unwrap();
    }

    #[test]
    fn periodic_disjointness_matches_brute_force_oracle_on_small_geometries() {
        let expand = |d: StridedDestination| -> Vec<(u64, u64)> {
            let mut out = Vec::new();
            for o in 0..d.outer_count {
                for i in 0..d.inner_count {
                    let start = d.destination_offset + o * d.outer_stride + i * d.inner_stride;
                    out.push((start, start + d.nbytes));
                }
            }
            out
        };
        let brute_disjoint = |items: &[StridedDestination]| -> bool {
            let mut segs: Vec<(u64, u64)> = items.iter().copied().flat_map(expand).collect();
            segs.sort_unstable();
            !segs.windows(2).any(|w| w[1].0 < w[0].1)
        };
        // Exhaustively check pairs of small 2D and 3D patterns: our checker must never
        // accept an overlapping pair (soundness).
        for o2 in [0u64, 1, 2, 3, 4, 8, 12, 16, 20, 24] {
            let a = StridedDestination {
                destination_offset: 0,
                outer_count: 3,
                outer_stride: 16,
                inner_count: 2,
                inner_stride: 8,
                nbytes: 4,
            };
            let b = StridedDestination {
                destination_offset: o2,
                outer_count: 3,
                outer_stride: 16,
                inner_count: 2,
                inner_stride: 8,
                nbytes: 4,
            };
            if validate_allocation_disjointness(&[], &[a, b]) {
                assert!(brute_disjoint(&[a, b]), "false accept for o2={o2}");
            }
        }
    }

    #[test]
    fn strided_disjointness_oracle_randomized_and_exhaustive_3_and_4_fields_with_plain_spans() {
        let expand = |d: StridedDestination| -> Option<Vec<(u64, u64)>> {
            let mut out = Vec::new();
            for o in 0..d.outer_count {
                let ob = d.destination_offset.checked_add(o.checked_mul(d.outer_stride)?)?;
                for i in 0..d.inner_count {
                    let start = ob.checked_add(i.checked_mul(d.inner_stride)?)?;
                    let end = start.checked_add(d.nbytes)?;
                    out.push((start, end));
                }
            }
            Some(out)
        };
        let brute_disjoint = |plain: &[(u64, u64)], items: &[StridedDestination]| -> bool {
            let mut segs: Vec<(u64, u64)> = plain.to_vec();
            for &item in items {
                let Some(expanded) = expand(item) else {
                    return false;
                };
                segs.extend(expanded);
            }
            segs.sort_unstable();
            !segs.windows(2).any(|w| w[1].0 < w[0].1)
        };

        // Regression 1: cross-period wrap-around (oc=2, os=480, ic=8, is=64, offsets 0 & 32, nbytes=32).
        // Outer 0 of offset=32 ends at 32 + 7*64 + 32 = 512, colliding with outer 1 of offset=0 at [480..512).
        let wrap_a = StridedDestination {
            destination_offset: 0,
            outer_count: 2,
            outer_stride: 480,
            inner_count: 8,
            inner_stride: 64,
            nbytes: 32,
        };
        let wrap_b = StridedDestination {
            destination_offset: 32,
            outer_count: 2,
            outer_stride: 480,
            inner_count: 8,
            inner_stride: 64,
            nbytes: 32,
        };
        assert!(!brute_disjoint(&[], &[wrap_a, wrap_b]));
        assert!(
            !validate_allocation_disjointness(&[], &[wrap_a, wrap_b]),
            "cross-period wrap-around overlap must be rejected"
        );

        // Regression 2: multi-cluster Stage 1 -> Stage 2 merging and plain-span collision checks.
        let merged_fields = [0u64, 32, 512, 544].map(|off| StridedDestination {
            destination_offset: off,
            outer_count: 4,
            outer_stride: 1024,
            inner_count: 8,
            inner_stride: 64,
            nbytes: 32,
        });
        assert!(validate_allocation_disjointness(&[(4096, 4224)], &merged_fields));
        assert!(brute_disjoint(&[(4096, 4224)], &merged_fields));
        // Plain span hitting an interior byte of the merged Stage 2 envelope must fail.
        assert!(!validate_allocation_disjointness(&[(1568, 1600)], &merged_fields));
        // Adding a fifth field that overlaps the second Stage 1 cluster must fail.
        let mut with_overlap = merged_fields.to_vec();
        with_overlap.push(StridedDestination {
            destination_offset: 575,
            outer_count: 4,
            outer_stride: 1024,
            inner_count: 8,
            inner_stride: 64,
            nbytes: 32,
        });
        assert!(!validate_allocation_disjointness(&[], &with_overlap));

        // Regression 3: u64::MAX overflow boundaries in validate_allocation_disjointness and validate_strided_field_3d.
        let overflow_cases = [
            // (1, 1) offset + nbytes overflow.
            StridedDestination {
                destination_offset: u64::MAX - 4,
                outer_count: 1,
                outer_stride: 16,
                inner_count: 1,
                inner_stride: 16,
                nbytes: 8,
            },
            // (inner_count - 1) * inner_stride overflow.
            StridedDestination {
                destination_offset: 0,
                outer_count: 2,
                outer_stride: u64::MAX,
                inner_count: u64::MAX,
                inner_stride: 4,
                nbytes: 4,
            },
            // (outer_count - 1) * outer_stride overflow.
            StridedDestination {
                destination_offset: 0,
                outer_count: u64::MAX,
                outer_stride: 8,
                inner_count: 1,
                inner_stride: 4,
                nbytes: 4,
            },
            // base + cluster_span overflow.
            StridedDestination {
                destination_offset: u64::MAX - 8,
                outer_count: 2,
                outer_stride: 16,
                inner_count: 2,
                inner_stride: 8,
                nbytes: 4,
            },
        ];
        for case in overflow_cases {
            assert!(
                !validate_allocation_disjointness(&[], &[case]),
                "overflow case must be rejected: {case:?}"
            );
        }
        assert!(
            validate_strided_field_3d(u64::MAX, 2, u64::MAX - 8, 16, 0, 4, 2, 8, 8, u64::MAX)
                .is_none()
        );
        assert!(
            validate_strided_field_3d(u64::MAX, 1, 0, 16, u64::MAX - 2, 4, 1, 0, 0, u64::MAX)
                .is_none()
        );

        // Exhaustive small-grid oracle over 3 fields mixing (1,1), (oc,1), (1,ic), (oc,ic) + a plain span.
        let modes = [(1u64, 1u64), (3, 1), (1, 3), (2, 2)];
        let mut exhaustive_accepted = 0usize;
        let mut exhaustive_rejected = 0usize;
        for &(oc0, ic0) in &modes {
            for &(oc1, ic1) in &modes {
                for off1 in [0u64, 4, 8, 12, 16, 32] {
                    for off2 in [0u64, 4, 8, 24, 48] {
                        let items = [
                            StridedDestination {
                                destination_offset: 0,
                                outer_count: oc0,
                                outer_stride: 16,
                                inner_count: ic0,
                                inner_stride: 8,
                                nbytes: 4,
                            },
                            StridedDestination {
                                destination_offset: off1,
                                outer_count: oc1,
                                outer_stride: 16,
                                inner_count: ic1,
                                inner_stride: 8,
                                nbytes: 4,
                            },
                            StridedDestination {
                                destination_offset: off2,
                                outer_count: 2,
                                outer_stride: 16,
                                inner_count: 2,
                                inner_stride: 8,
                                nbytes: 4,
                            },
                        ];
                        let plain = [(64u64, 72u64)];
                        if validate_allocation_disjointness(&plain, &items) {
                            exhaustive_accepted += 1;
                            assert!(
                                brute_disjoint(&plain, &items),
                                "false accept in exhaustive grid: items={items:?}"
                            );
                        } else {
                            exhaustive_rejected += 1;
                        }
                    }
                }
            }
        }
        assert!(exhaustive_accepted > 0 && exhaustive_rejected > 0);

        // Deterministic randomized oracle over 3 and 4 fields mixing all dimension modes + plain spans.
        let mut seed = 0x51a7_9c3d_8e2f_104bu64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut rand_accepted = 0usize;
        let mut rand_rejected = 0usize;
        for trial in 0..3000usize {
            let field_count = if trial % 2 == 0 { 3 } else { 4 };
            let shared_os = [16u64, 24, 32, 48][(next_u64() as usize) % 4];
            let shared_is = [4u64, 8, 12, 16][(next_u64() as usize) % 4];
            let mut items = Vec::with_capacity(field_count);
            for _ in 0..field_count {
                let (oc, ic) = match (next_u64() % 4) as u8 {
                    0 => (1, 1),
                    1 => ((next_u64() % 3) + 2, 1),
                    2 => (1, (next_u64() % 3) + 2),
                    _ => ((next_u64() % 3) + 2, (next_u64() % 3) + 2),
                };
                let nbytes = ((next_u64() % 4) + 1) * 2;
                let inner_stride = if ic == 1 {
                    nbytes
                } else if next_u64() % 3 != 0 {
                    shared_is.max(nbytes)
                } else {
                    nbytes + (next_u64() % 4) * 2
                };
                let min_outer = (ic - 1) * inner_stride + nbytes;
                let outer_stride = if oc == 1 {
                    min_outer
                } else if next_u64() % 3 != 0 {
                    shared_os.max(min_outer)
                } else {
                    min_outer + (next_u64() % 4) * 4
                };
                let destination_offset = (next_u64() % 40) * 2;
                items.push(StridedDestination {
                    destination_offset,
                    outer_count: oc,
                    outer_stride,
                    inner_count: ic,
                    inner_stride,
                    nbytes,
                });
            }
            let plain_count = (next_u64() % 3) as usize;
            let mut plain = Vec::with_capacity(plain_count);
            for _ in 0..plain_count {
                let start = (next_u64() % 64) * 2;
                let len = ((next_u64() % 4) + 1) * 2;
                plain.push((start, start + len));
            }
            if validate_allocation_disjointness(&plain, &items) {
                rand_accepted += 1;
                assert!(
                    brute_disjoint(&plain, &items),
                    "false accept on trial {trial}: plain={plain:?}, items={items:?}"
                );
            } else {
                rand_rejected += 1;
            }
        }
        assert!(rand_accepted > 50, "expected nontrivial accepted cases, got {rand_accepted}");
        assert!(rand_rejected > 50, "expected nontrivial rejected cases, got {rand_rejected}");
    }

    #[test]
    fn legacy_wire_bytes_without_external_repos_or_3d_fields_decode_and_validate() {
        use prost::Message as _;

        // Encode LocationSet with absent external_repositories and external_repository_id == 0
        // (wire-identical to cores written before field 4 existed).
        let legacy_locations = wire::LocationSet {
            version: FORMAT_VERSION,
            locations: vec![wire::PayloadLocation {
                payload_id: vec![0x42; 32],
                file: "weights/layer-000.safetensors".into(),
                tensor: "flare.payload".into(),
                external_repository_id: 0,
            }],
            available_deployments: vec!["gb202-tp4".into()],
            external_repositories: Vec::new(),
        };
        let encoded_loc = legacy_locations.encode_to_vec();
        let decoded_loc = wire::LocationSet::decode(encoded_loc.as_slice()).unwrap();
        assert!(decoded_loc.external_repositories.is_empty());
        assert_eq!(decoded_loc.locations[0].external_repository_id, 0);
        validate_locations(&decoded_loc).expect("legacy LocationSet must validate");

        // Encode 2D StridedField with absent inner_count / inner_source_stride /
        // inner_destination_stride (default 0 on the wire).
        let legacy_field = wire::StridedField {
            allocation: "weights".into(),
            destination_offset: 64,
            destination_stride: 128,
            source_offset: 16,
            nbytes: 32,
            inner_count: 0,
            inner_source_stride: 0,
            inner_destination_stride: 0,
        };
        let encoded_field = legacy_field.encode_to_vec();
        let decoded_field = wire::StridedField::decode(encoded_field.as_slice()).unwrap();
        assert_eq!(decoded_field.inner_count, 0);
        assert_eq!(decoded_field.inner_source_stride, 0);
        assert_eq!(decoded_field.inner_destination_stride, 0);
        let validated = validate_strided_field_3d(
            256,
            4,
            decoded_field.destination_offset,
            decoded_field.destination_stride,
            decoded_field.source_offset,
            decoded_field.nbytes,
            decoded_field.inner_count,
            decoded_field.inner_source_stride,
            decoded_field.inner_destination_stride,
            1024,
        )
        .expect("legacy 2D StridedField must validate and normalize");
        assert_eq!(
            validated,
            ValidatedStridedField3d {
                destination_start: 64,
                destination_end: 64 + 3 * 128 + 32,
                inner_count: 1,
                inner_source_stride: 32,
                inner_destination_stride: 32,
            }
        );
        assert!(validate_allocation_disjointness(
            &[(0, 64)],
            &[StridedDestination {
                destination_offset: validated.destination_start,
                outer_count: 4,
                outer_stride: 128,
                inner_count: validated.inner_count,
                inner_stride: validated.inner_destination_stride,
                nbytes: 32,
            }],
        ));

        // Legacy single-shard-per-rank Engram table (shards.len() == ranks) round-trips through
        // protobuf wire bytes and validates cleanly.
        let mut catalog = Catalog::new();
        let rows = 4u64;
        let width = 128u32;
        let half = (rows / 2) * u64::from(width) * 2;
        catalog.insert(&descriptor(10, half)).unwrap();
        catalog.insert(&descriptor(11, half)).unwrap();
        let legacy_engram = wire::Engram {
            compressed_vocabulary: rows as u32,
            pad_token_id: 0,
            token_map: Vec::new(),
            tables: vec![wire::EngramTable {
                layer: 0,
                rows,
                embedding_width: width,
                hash: Some(wire::EngramHash {
                    method: wire::engram_hash::Method::Identity as i32,
                    ..Default::default()
                }),
                weight_buffer: "ple_weights".into(),
                hash_buffer: "ple_hashes".into(),
                request_buffer: "ple_requests".into(),
                ready_event: "ple_ready".into(),
                shards: vec![
                    wire::EngramTableShard {
                        rank: 0,
                        first_row: 0,
                        rows: 2,
                        weights: Some(use_of(10, 0, half, wire::PayloadRole::Weights)),
                        scales: None,
                    },
                    wire::EngramTableShard {
                        rank: 1,
                        first_row: 2,
                        rows: 2,
                        weights: Some(use_of(11, 0, half, wire::PayloadRole::Weights)),
                        scales: None,
                    },
                ],
                encoding: wire::engram_table::Encoding::Bf16 as i32,
                ..Default::default()
            }],
        };
        let encoded_engram = legacy_engram.encode_to_vec();
        let decoded_engram = wire::Engram::decode(encoded_engram.as_slice()).unwrap();
        validate_engram(&decoded_engram, 2, &catalog)
            .expect("legacy one-shard-per-rank Engram table must validate");
    }

    #[test]
    fn strided_and_disjointness_guards_reject_individual_zero_and_asymmetric_bounds() {
        // normalize_strided_inner: single nonzero inner stride when inner_count <= 1 must fail.
        assert_eq!(normalize_strided_inner(16, 1, 16, 0), None);
        assert_eq!(normalize_strided_inner(16, 1, 0, 16), None);
        assert_eq!(normalize_strided_inner(16, 0, 16, 0), None);
        assert_eq!(normalize_strided_inner(16, 0, 0, 16), None);
        // normalize_strided_inner: only one inner stride below nbytes when inner_count > 1 must fail.
        assert_eq!(normalize_strided_inner(16, 2, 8, 16), None);
        assert_eq!(normalize_strided_inner(16, 2, 16, 8), None);

        // checked_strided_span: each zero argument independently returns None.
        assert_eq!(checked_strided_span(0, 16, 4), None);
        assert_eq!(checked_strided_span(2, 16, 0), None);
        assert_eq!(checked_strided_span(1, 0, 4), Some(4));

        // validate_strided_field_3d: each zero parameter independently returns None.
        assert_eq!(validate_strided_field_3d(0, 2, 0, 32, 0, 16, 1, 0, 0, 1024), None);
        assert_eq!(validate_strided_field_3d(64, 0, 0, 32, 0, 16, 1, 0, 0, 1024), None);
        assert_eq!(validate_strided_field_3d(64, 2, 0, 32, 0, 0, 1, 0, 0, 1024), None);

        // collapse_periodic_cluster: start >= len, repeat_count == 0, and first-member overflow.
        assert_eq!(collapse_periodic_cluster(&[(0, 4)], 1, 2, 16, None), None);
        assert_eq!(collapse_periodic_cluster(&[(0, 4)], 0, 0, 16, None), None);
        assert_eq!(collapse_periodic_cluster(&[(0, 20)], 0, 2, 16, None), None);
        assert_eq!(collapse_periodic_cluster(&[(0, 12)], 0, 2, 16, Some(20)), None);

        // validate_allocation_disjointness: each zero field independently rejects.
        let base_item = StridedDestination {
            destination_offset: 0,
            outer_count: 2,
            outer_stride: 32,
            inner_count: 2,
            inner_stride: 16,
            nbytes: 8,
        };
        assert!(validate_allocation_disjointness(&[], &[base_item]));
        assert!(!validate_allocation_disjointness(
            &[],
            &[StridedDestination { nbytes: 0, ..base_item }]
        ));
        assert!(!validate_allocation_disjointness(
            &[],
            &[StridedDestination {
                outer_count: 1,
                inner_count: 1,
                nbytes: 0,
                ..base_item
            }]
        ));
        assert!(!validate_allocation_disjointness(
            &[],
            &[StridedDestination { outer_count: 0, ..base_item }]
        ));
        assert!(!validate_allocation_disjointness(
            &[],
            &[StridedDestination { inner_count: 0, ..base_item }]
        ));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{
        align_up_product, checked_strided_span, collapse_periodic_cluster, validate_strided_field,
        validate_strided_field_3d, validate_strided_source,
    };

    #[kani::proof]
    fn align_up_product_matches_u128_oracle() {
        let unit_bytes: u64 = kani::any();
        let count: u64 = kani::any();
        let alignment: u64 = kani::any();

        let got = align_up_product(unit_bytes, count, alignment);

        let expected = if alignment.is_power_of_two() {
            let raw = (unit_bytes as u128) * (count as u128);
            let mask = (alignment - 1) as u128;
            let aligned = (raw + mask) & !mask;
            if aligned <= u64::MAX as u128 {
                Some(aligned as u64)
            } else {
                None
            }
        } else {
            None
        };

        assert_eq!(got, expected);
        if let Some(bytes) = got {
            let raw = (unit_bytes as u128) * (count as u128);
            assert_eq!(bytes & (alignment - 1), 0);
            assert!(bytes as u128 >= raw);
            assert!((bytes as u128) < raw + (alignment as u128));
        }
    }

    #[kani::proof]
    fn strided_source_matches_u128_oracle() {
        let record_stride: u64 = kani::any();
        let record_count: u64 = kani::any();
        let slice_nbytes: u64 = kani::any();

        let got = validate_strided_source(record_stride, record_count, slice_nbytes);

        let total = (record_stride as u128) * (record_count as u128);
        let expected =
            record_stride > 0 && record_count > 0 && total <= (slice_nbytes as u128);

        match got {
            Some(bytes) => {
                assert!(expected);
                assert_eq!(bytes as u128, total);
            }
            None => {
                assert!(!expected);
            }
        }
    }

    #[kani::proof]
    fn checked_strided_span_matches_u128_oracle() {
        let count: u64 = kani::any();
        let stride: u64 = kani::any();
        let item_bytes: u64 = kani::any();

        let got = checked_strided_span(count, stride, item_bytes);

        let expected = if count > 0 && item_bytes > 0 {
            let span = ((count - 1) as u128) * (stride as u128) + (item_bytes as u128);
            u64::try_from(span).ok()
        } else {
            None
        };

        assert_eq!(got, expected);
    }

    #[kani::proof]
    fn strided_field_matches_u128_oracle() {
        let record_stride: u64 = kani::any();
        let record_count: u64 = kani::any();
        let dst_offset: u64 = kani::any();
        let dst_stride: u64 = kani::any();
        let src_offset: u64 = kani::any();
        let nbytes: u64 = kani::any();
        let alloc_extent: u64 = kani::any();

        let got = validate_strided_field(
            record_stride,
            record_count,
            dst_offset,
            dst_stride,
            src_offset,
            nbytes,
            alloc_extent,
        );

        let src_end = (src_offset as u128) + (nbytes as u128);
        let span_end = if record_count > 0 {
            (dst_offset as u128)
                + ((record_count - 1) as u128) * (dst_stride as u128)
                + (nbytes as u128)
        } else {
            0
        };
        let expected = record_stride > 0
            && record_count > 0
            && nbytes > 0
            && src_end <= (record_stride as u128)
            && dst_stride >= nbytes
            && span_end <= (alloc_extent as u128);

        match got {
            Some((start, end)) => {
                assert!(expected);
                assert_eq!(start, dst_offset);
                assert_eq!(end as u128, span_end);
            }
            None => {
                assert!(!expected);
            }
        }
    }

    /// Prove `validate_strided_field_3d` against a `u128` oracle over all `u16` counts, offsets,
    /// strides, widths, and extents (`0..=65535`). Full `u64` single-axis multiplication overflow
    /// is independently proved by `checked_strided_span_matches_u128_oracle`, and full `u64`
    /// offset/stride/extent overflow composition is proved by
    /// `strided_field_3d_u64_bounds_match_u128_oracle`.
    #[kani::proof]
    fn strided_field_3d_matches_u128_oracle() {
        let record_stride = u64::from(kani::any::<u16>());
        let record_count = u64::from(kani::any::<u16>());
        let dst_offset = u64::from(kani::any::<u16>());
        let dst_stride = u64::from(kani::any::<u16>());
        let src_offset = u64::from(kani::any::<u16>());
        let nbytes = u64::from(kani::any::<u16>());
        let inner_count = u64::from(kani::any::<u16>());
        let inner_src_stride = u64::from(kani::any::<u16>());
        let inner_dst_stride = u64::from(kani::any::<u16>());
        let alloc_extent = u64::from(kani::any::<u16>());

        check_strided_field_3d_against_u128_oracle(
            record_stride,
            record_count,
            dst_offset,
            dst_stride,
            src_offset,
            nbytes,
            inner_count,
            inner_src_stride,
            inner_dst_stride,
            alloc_extent,
        );
    }

    /// Prove `validate_strided_field_3d` against a `u128` oracle across unconstrained `u64`
    /// offsets, strides, widths, and extents for small repeat counts `0..=4` (covering absent,
    /// single, even, odd, and multi-repeat 3D overflow boundaries at `u64::MAX`).
    #[kani::proof]
    fn strided_field_3d_u64_bounds_match_u128_oracle() {
        let record_stride: u64 = kani::any();
        let record_count = u64::from(kani::any::<u8>() % 5);
        let dst_offset: u64 = kani::any();
        let dst_stride: u64 = kani::any();
        let src_offset: u64 = kani::any();
        let nbytes: u64 = kani::any();
        let inner_count = u64::from(kani::any::<u8>() % 5);
        let inner_src_stride: u64 = kani::any();
        let inner_dst_stride: u64 = kani::any();
        let alloc_extent: u64 = kani::any();

        check_strided_field_3d_against_u128_oracle(
            record_stride,
            record_count,
            dst_offset,
            dst_stride,
            src_offset,
            nbytes,
            inner_count,
            inner_src_stride,
            inner_dst_stride,
            alloc_extent,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_strided_field_3d_against_u128_oracle(
        record_stride: u64,
        record_count: u64,
        dst_offset: u64,
        dst_stride: u64,
        src_offset: u64,
        nbytes: u64,
        inner_count: u64,
        inner_src_stride: u64,
        inner_dst_stride: u64,
        alloc_extent: u64,
    ) {
        let got = validate_strided_field_3d(
            record_stride,
            record_count,
            dst_offset,
            dst_stride,
            src_offset,
            nbytes,
            inner_count,
            inner_src_stride,
            inner_dst_stride,
            alloc_extent,
        );

        let (norm_ok, ic, iss, ids) = if inner_count <= 1 {
            (
                inner_src_stride == 0 && inner_dst_stride == 0,
                1u128,
                nbytes as u128,
                nbytes as u128,
            )
        } else {
            (
                inner_src_stride >= nbytes && inner_dst_stride >= nbytes,
                inner_count as u128,
                inner_src_stride as u128,
                inner_dst_stride as u128,
            )
        };
        let inner_src_span = (ic - 1) * iss + (nbytes as u128);
        let inner_dst_span = (ic - 1) * ids + (nbytes as u128);
        let src_end = (src_offset as u128) + inner_src_span;
        let span_end = if record_count > 0 {
            (dst_offset as u128)
                + ((record_count - 1) as u128) * (dst_stride as u128)
                + inner_dst_span
        } else {
            0
        };
        let expected = record_stride > 0
            && record_count > 0
            && nbytes > 0
            && norm_ok
            && src_end <= (record_stride as u128)
            && (dst_stride as u128) >= inner_dst_span
            && span_end <= (alloc_extent as u128);

        match got {
            Some(validated) => {
                assert!(expected);
                assert_eq!(validated.destination_start, dst_offset);
                assert_eq!(validated.destination_end as u128, span_end);
                assert_eq!(validated.inner_count as u128, ic);
                assert_eq!(validated.inner_source_stride as u128, iss);
                assert_eq!(validated.inner_destination_stride as u128, ids);
            }
            None => {
                assert!(!expected);
            }
        }
    }

    /// Prove that `collapse_periodic_cluster` guarantees pairwise byte disjointness across all
    /// collapsed members and all repeats, exact containment in `[base, base + cluster_span)`, and
    /// `cluster_span <= limit` when `max_total_span` is `Some(limit)` over sorted 1..=3 member
    /// arrays with `u16` offsets/lengths/strides/limits and `0..=3` repeat counts (covering
    /// absent, single, adjacent, and non-adjacent repeat pairs). Full `u64` repeat counts,
    /// offsets, lengths, strides, and intra-period phase invariants are independently proved by
    /// `periodic_cluster_collapse_u64_invariants`.
    #[kani::proof]
    #[kani::unwind(4)]
    fn periodic_cluster_collapse_sound() {
        let m0 = (u64::from(kani::any::<u16>()), u64::from(kani::any::<u16>()));
        let m1 = (u64::from(kani::any::<u16>()), u64::from(kani::any::<u16>()));
        let m2 = (u64::from(kani::any::<u16>()), u64::from(kani::any::<u16>()));
        kani::assume(m0.0 <= m1.0 && m1.0 <= m2.0);
        let members = [m0, m1, m2];
        let slice: &[(u64, u64)] = match kani::any::<u8>() & 0x03 {
            0 => &members[..1],
            1 => &members[..2],
            _ => &members[..3],
        };
        let repeat_count = u64::from(kani::any::<u8>() & 0x03);
        let period_stride = u64::from(kani::any::<u16>());
        let max_total_span = if kani::any::<bool>() {
            Some(u64::from(kani::any::<u32>()))
        } else {
            None
        };

        if let Some((next, base, cluster_span)) =
            collapse_periodic_cluster(slice, 0, repeat_count, period_stride, max_total_span)
        {
            assert!(next >= 1 && next <= slice.len());
            assert_eq!(base, m0.0);
            if let Some(limit) = max_total_span {
                assert!(cluster_span <= limit);
            }
            let a = usize::from(kani::any::<u8>() & 0x03);
            let b = usize::from(kani::any::<u8>() & 0x03);
            kani::assume(a < next && b < next);
            let ra = kani::any::<u8>() & 0x03;
            let rb = kani::any::<u8>() & 0x03;
            kani::assume(ra <= rb && u64::from(rb) < repeat_count);

            let (oa, la) = match a {
                0 => m0,
                1 => m1,
                _ => m2,
            };
            let (ob, lb) = match b {
                0 => m0,
                1 => m1,
                _ => m2,
            };
            let repeat_offset = |r: u8| match r {
                0 => 0u64,
                1 => period_stride,
                _ => period_stride + period_stride,
            };
            let sa = oa + repeat_offset(ra);
            let ea = sa + la;
            let env_end = base + cluster_span;
            assert!(sa >= base && ea <= env_end);

            if a != b || ra != rb {
                let sb = ob + repeat_offset(rb);
                let eb = sb + lb;
                assert!(ea <= sb || eb <= sa);
            }
        }
    }

    /// Prove that `collapse_periodic_cluster` is overflow-safe and preserves exact intra-period
    /// phase ordering, period containment, and `u128` span equality across unconstrained `u64`
    /// offsets, lengths, repeat counts, strides, and optional outer limits.
    #[kani::proof]
    #[kani::unwind(4)]
    fn periodic_cluster_collapse_u64_invariants() {
        let m0 = (kani::any::<u64>(), kani::any::<u64>());
        let m1 = (kani::any::<u64>(), kani::any::<u64>());
        let m2 = (kani::any::<u64>(), kani::any::<u64>());
        kani::assume(m0.0 <= m1.0 && m1.0 <= m2.0);
        let members = [m0, m1, m2];
        let slice: &[(u64, u64)] = match kani::any::<u8>() & 0x03 {
            0 => &members[..1],
            1 => &members[..2],
            _ => &members[..3],
        };
        let repeat_count: u64 = kani::any();
        let period_stride: u64 = kani::any();
        let max_total_span = if kani::any::<bool>() {
            Some(kani::any::<u64>())
        } else {
            None
        };

        if let Some((next, base, cluster_span)) =
            collapse_periodic_cluster(slice, 0, repeat_count, period_stride, max_total_span)
        {
            assert!(repeat_count > 0);
            assert!(next >= 1 && next <= slice.len());
            assert_eq!(base, members[0].0);
            if let Some(limit) = max_total_span {
                assert!(cluster_span <= limit);
            }
            let last = members[next - 1];
            let last_end = (last.0 as u128) + (last.1 as u128);
            let max_phase_end = last_end - (base as u128);
            assert!(max_phase_end <= period_stride as u128);
            let expected_span =
                ((repeat_count - 1) as u128) * (period_stride as u128) + max_phase_end;
            assert_eq!(cluster_span as u128, expected_span);
            assert!(members[0].1 > 0);
            if next >= 2 {
                assert!(members[1].1 > 0);
                assert!((members[0].0 as u128) + (members[0].1 as u128) <= (members[1].0 as u128));
            }
            if next >= 3 {
                assert!(members[2].1 > 0);
                assert!((members[1].0 as u128) + (members[1].1 as u128) <= (members[2].0 as u128));
            }
        }
    }

    /// Positive reachability check: a 3-way interleaved periodic cluster is accepted and collapsed
    /// into a single envelope covering all repeats.
    #[kani::proof]
    #[kani::unwind(5)]
    fn periodic_cluster_collapse_accepts_interleaved_members() {
        let base = u64::from(kani::any::<u32>());
        let repeat_count = u64::from(kani::any::<u8>() % 8 + 2);
        let members = [(base, 4u64), (base + 4, 4u64), (base + 8, 4u64)];
        let got = collapse_periodic_cluster(&members, 0, repeat_count, 16, Some(repeat_count * 16));
        assert_eq!(got, Some((3, base, (repeat_count - 1) * 16 + 12)));
    }
}
