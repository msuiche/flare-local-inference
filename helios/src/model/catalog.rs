/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared validation and selection for every prepared model's graph catalog.

use crate::{
    Result,
    execution::{ExecutionManifest, GraphKind, SamplingMode},
    model::ModelConfig,
    scheduler::speculation,
};

pub fn validate(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    let has_text = config.contract.has_text();
    let has_diffusion = config.contract.has_diffusion();
    let wrap = |error: crate::Error| match error {
        crate::Error::Execution(crate::ExecutionError::Manifest(_)) => error,
        _ => crate::ExecutionError::Manifest(crate::Failure::caused_by(error.to_string(), error))
            .into(),
    };
    if has_text || !has_diffusion {
        validate_inner(config, manifest).map_err(wrap)?;
    }
    if has_diffusion {
        validate_diffusion_inner(config, manifest, has_text).map_err(wrap)?;
    }
    Ok(())
}

pub fn validate_diffusion(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    validate_diffusion_inner(config, manifest, config.contract.has_text()).map_err(|error| {
        match error {
            crate::Error::Execution(crate::ExecutionError::Manifest(_)) => error,
            _ => crate::ExecutionError::Manifest(crate::Failure::caused_by(
                error.to_string(),
                error,
            ))
            .into(),
        }
    })
}

fn validate_diffusion_inner(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    has_text: bool,
) -> Result<()> {
    use std::collections::HashSet;

    manifest.validate()?;
    if !has_text
        && (config.max_top_logprobs != 0
            || config.logprob_token_id_capacity != 0
            || manifest.max_top_logprobs()? != 0
            || manifest.logprob_token_id_capacity() != 0)
    {
        return Err("diffusion cores do not support generation logprobs".into());
    }
    config.contract.validate(manifest)?;
    let bounds = config
        .contract
        .iteration_bounds
        .as_ref()
        .ok_or("diffusion validation requires iteration_bounds")?;
    bounds.validate()?;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || config.completion_token_capacity != manifest.completion_token_capacity
        || config.eos_token_ids.len() > 8
        || (!has_text
            && (config.contract.cache.page_tokens != 0
                || config.limits.pages != 0
                || config.limits.snapshots != 0
                || !config.speculative_widths.is_empty()
                || config.speculative_fixed_width.is_some()))
    {
        return Err("invalid prepared diffusion model configuration".into());
    }
    if !has_text
        && manifest
            .graphs
            .iter()
            .any(|graph| !graph.kind.is_diffusion() && graph.kind != GraphKind::Vision)
    {
        return Err("diffusion-only model cannot include non-diffusion graphs".into());
    }
    if !has_text {
        for graph in &manifest.graphs {
            if graph.kind == GraphKind::Vision {
                select_shape_with_drafts(
                    config,
                    manifest,
                    graph.kind,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.prefill_capacity,
                    graph.packed_token_capacity,
                    graph.draft_tokens,
                    graph.sampling_mode,
                )?;
            }
        }
        for &tokens in &config.contract.vision.patch_capacities {
            select(
                config,
                manifest,
                GraphKind::Vision,
                1,
                tokens,
                0,
                SamplingMode::General,
            )?;
        }
    }
    if !manifest
        .graphs
        .iter()
        .any(|graph| graph.kind == GraphKind::DiffusionEncode)
    {
        return Err("prepared diffusion model lacks a diffusion_encode graph".into());
    }
    if !manifest
        .graphs
        .iter()
        .any(|graph| graph.kind == GraphKind::DiffusionDenoise)
    {
        return Err("prepared diffusion model lacks a diffusion_denoise graph".into());
    }
    if !manifest
        .graphs
        .iter()
        .any(|graph| graph.kind == GraphKind::DiffusionDecode)
    {
        return Err("prepared diffusion model lacks a diffusion_decode graph".into());
    }

    let mut decode_patch_tokens = HashSet::new();
    let mut denoise_patch_tokens = HashSet::new();
    let mut seen_image_variants = HashSet::new();
    for graph in &manifest.graphs {
        if !graph.kind.is_diffusion() {
            continue;
        }
        if !(1..=config.limits.request_slots).contains(&graph.batch_capacity)
            || graph.token_capacity == 0
        {
            return Err("invalid diffusion graph batch or token capacity".into());
        }
        let semantics = config.contract.graph(&graph.name)?;
        match graph.kind {
            GraphKind::DiffusionDenoise => {
                denoise_patch_tokens.insert(graph.token_capacity);
            }
            GraphKind::DiffusionDecode => {
                decode_patch_tokens.insert(graph.token_capacity);
                for output in &semantics.outputs {
                    if output.kind.uses_frame_telemetry() {
                        continue;
                    }
                    let buffer = manifest.buffer(&output.buffer)?;
                    output.kind.validate_buffer_layout(
                        graph.batch_capacity,
                        buffer.dtype,
                        &buffer.shape,
                        buffer.nbytes,
                        output.rate_hz,
                    )?;
                    if output.kind.is_image_output() {
                        let (width, height) = output
                            .kind
                            .image_dimensions(&buffer.shape)
                            .ok_or("invalid image output buffer shape")?;
                        if !seen_image_variants.insert((graph.batch_capacity, width, height)) {
                            return Err(format!(
                                "duplicate diffusion_decode image resolution {width}x{height} at batch_capacity {}",
                                graph.batch_capacity
                            )
                            .into());
                        }
                    }
                }
            }
            GraphKind::DiffusionEncode => {}
            _ => unreachable!(),
        }
    }

    for &patch_tokens in &decode_patch_tokens {
        if !denoise_patch_tokens.contains(&patch_tokens) {
            return Err(format!(
                "diffusion_decode token_capacity {patch_tokens} lacks a matching diffusion_denoise graph"
            )
            .into());
        }
    }
    for &patch_tokens in &denoise_patch_tokens {
        if !decode_patch_tokens.contains(&patch_tokens) {
            return Err(format!(
                "diffusion_denoise token_capacity {patch_tokens} matches no diffusion_decode graph"
            )
            .into());
        }
    }

    let capabilities = crate::model::CoreCapabilities::from_contract(&config.contract, manifest)?;
    capabilities.validate_unique_video_variants(manifest)?;
    if capabilities.image_outputs.is_empty() && capabilities.video_outputs.is_empty() {
        return Err("prepared diffusion model declares no image or video output ports".into());
    }
    Ok(())
}

fn validate_inner(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    manifest.validate()?;
    if config.max_top_logprobs != manifest.max_top_logprobs()?
        || config.logprob_token_id_capacity != manifest.logprob_token_id_capacity()
    {
        return Err("model logprob capacity differs from its declared output buffers".into());
    }
    config.contract.validate(manifest)?;
    config.sampling_ranges.validate(&config.sampling_defaults)?;
    if config
        .sampling_ranges
        .top_k
        .is_some_and(|range| range.max > config.contract.vocabulary as i32)
    {
        return Err("sampling top_k range exceeds the prepared vocabulary".into());
    }
    config.limits.validate_prefill()?;
    let page_tokens = crate::model::scheduler_capabilities(config).page_tokens;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || !config
            .prepared_sequence_tokens
            .is_multiple_of(page_tokens.max(1))
        || page_tokens == 0
        || !config
            .limits
            .max_sequence_tokens
            .is_multiple_of(page_tokens)
        || config.limits.pages == 0
        || config.limits.pages > i32::MAX as u32
        || config.limits.snapshots > i32::MAX as u32 - (config.limits.request_capacity() + 1) as u32
        || config.max_new_tokens == 0
        || config.max_new_tokens > i32::MAX as u32
        || config.sampling_defaults.top_k > config.contract.vocabulary as i32
        || config.eos_token_ids.len() > 8
        || config
            .eos_token_ids
            .iter()
            .any(|id| *id as usize >= config.contract.vocabulary)
    {
        return Err("invalid prepared model configuration".into());
    }
    speculation::validate_widths(&config.speculative_widths)?;
    if config.completion_token_capacity != manifest.completion_token_capacity
        || config.speculative_widths.iter().any(|&width| width > manifest.completion_token_capacity) {
        return Err("model widths exceed the declared completion capacity".into());
    }
    if !config.speculative_widths.is_empty() && config.speculative_token_capacity == 0 {
        return Err("speculative token capacity must be positive".into());
    }
    if config
        .speculative_fixed_width
        .is_some_and(|w| !config.speculative_widths.contains(&w))
    {
        return Err(
            "speculative_fixed_width must belong to the prepared speculative_widths".into(),
        );
    }
    for graph in &manifest.graphs {
        if graph.kind.is_diffusion() {
            continue;
        }
        select_shape_with_drafts(
            config,
            manifest,
            graph.kind,
            graph.batch_capacity,
            graph.token_capacity,
            graph.prefill_capacity,
            graph.packed_token_capacity,
            graph.draft_tokens,
            graph.sampling_mode,
        )?;
    }
    let lifecycle_batches: std::collections::BTreeSet<usize> = manifest
        .graphs
        .iter()
        .filter(|graph| {
            matches!(
                graph.kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Resume
            ) && graph.token_capacity == 1
                && graph.prefill_capacity == 0
                && graph.sampling_mode == SamplingMode::General
        })
        .map(|graph| graph.batch_capacity)
        .collect();
    if lifecycle_batches.is_empty() {
        return Err("prepared model lacks lifecycle graphs".into());
    }
    let generation_batches: std::collections::BTreeSet<usize> = manifest
        .graphs
        .iter()
        .filter(|graph| {
            if config.speculative_widths.is_empty() {
                graph.kind == GraphKind::Decode
                    && graph.token_capacity == 1
                    && graph.prefill_capacity == 0
                    && graph.sampling_mode == SamplingMode::General
            } else {
                graph.kind == GraphKind::Speculative
            }
        })
        .map(|graph| graph.batch_capacity)
        .collect();
    if generation_batches.is_empty() {
        let missing = if config.speculative_widths.is_empty() {
            "Decode"
        } else {
            "speculative"
        };
        return Err(format!("prepared model lacks {missing} graph").into());
    }
    let required_batches: std::collections::BTreeSet<usize> =
        lifecycle_batches.union(&generation_batches).copied().collect();
    for &batch in &required_batches {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
        ] {
            select(config, manifest, kind, batch, 1, 0, SamplingMode::General)?;
        }
        if config.speculative_widths.is_empty() {
            select(
                config,
                manifest,
                GraphKind::Decode,
                batch,
                1,
                0,
                SamplingMode::General,
            )?;
        }
    }
    select(
        config,
        manifest,
        GraphKind::Prefill,
        1,
        config.limits.prefill_chunk_size,
        0,
        SamplingMode::General,
    )?;
    for &tokens in &config.contract.vision.patch_capacities {
        select(
            config,
            manifest,
            GraphKind::Vision,
            1,
            tokens,
            0,
            SamplingMode::General,
        )?;
    }
    if config.contract.audio_input.enabled() {
        select(
            config,
            manifest,
            GraphKind::AudioEncode,
            1,
            1,
            0,
            SamplingMode::General,
        )?;
    }
    if !config.speculative_widths.is_empty() {
        let has_wider_width = config.speculative_widths.iter().any(|&width| width > 1);
        for &batch in &required_batches {
            if !manifest.graphs.iter().any(|graph| {
                graph.kind == GraphKind::Speculative
                    && graph.batch_capacity == batch
                    && graph.token_capacity == 1
            }) {
                return Err(format!(
                    "prepared model lacks width-one speculative graph for batch {batch}"
                )
                .into());
            }
            if has_wider_width
                && batch * 2 <= config.speculative_token_capacity
                && !manifest.graphs.iter().any(|graph| {
                    graph.kind == GraphKind::Speculative
                        && graph.batch_capacity == batch
                        && graph.token_capacity > 1
                })
            {
                return Err(
                    format!("prepared model lacks speculative graph for batch {batch}").into(),
                );
            }
        }
    }
    Ok(())
}

fn speculative_shape(config: &ModelConfig, batch: usize, tokens: usize) -> bool {
    (1..=config.limits.request_slots).contains(&batch)
        && config.speculative_widths.contains(&tokens)
        && (tokens == 1 || (batch * tokens <= config.speculative_token_capacity && config
            .speculative_fixed_width
            .is_none_or(|width| width == tokens)))
}

pub fn select(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    mode: SamplingMode,
) -> Result<usize> {
    if kind == GraphKind::Speculative {
        let mut matching = manifest.graphs.iter().enumerate().filter(|(_, graph)|
            graph.kind == kind && graph.batch_capacity == batch && graph.token_capacity == tokens
                && graph.prefill_capacity == prefill && graph.sampling_mode == mode);
        let (index, _) = matching.next().ok_or_else(|| format!("prepared model lacks speculative graph for batch {batch}, width {tokens}"))?;
        if matching.next().is_some() {
            return Err("speculative graph selection requires explicit draft and target-row capacities".into());
        }
        return Ok(index);
    }

    select_shape(config, manifest, kind, batch, tokens, prefill, 0, mode)
}

pub fn select_shape(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, mode: SamplingMode,
) -> Result<usize> {
    select_shape_with_drafts(config, manifest, kind, batch, tokens, prefill, packed, 0, mode)
}

pub fn select_shape_with_drafts(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize, mode: SamplingMode,
) -> Result<usize> {
    let declared = (1..=config.limits.request_slots).contains(&batch)
        && match kind {
            GraphKind::Mixed => {
                batch >= 2
                    && prefill > 0
                    && prefill.is_multiple_of(64)
                    && prefill <= config.limits.prefill_chunk_size
                    && if config.speculative_widths.is_empty() {
                        tokens == 1
                    } else {
                        speculative_shape(config, batch, tokens)
                    }
            }
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                if batch == 1 {
                    packed == 0
                        && tokens > 0
                        && tokens <= config.limits.prefill_chunk_size
                        && tokens.is_multiple_of(64)
                } else {
                    crate::execution::valid_packed_prefill_geometry(
                        batch,
                        tokens,
                        packed,
                        usize::MAX,
                        Some(config.limits.prefill_chunk_size),
                    )
                }
            }
            GraphKind::ScoredPrefill => {
                batch == 1
                    && packed == 0
                    && tokens > 0
                    && tokens <= config.limits.prefill_chunk_size
                    && tokens.is_multiple_of(64)
            }
            GraphKind::Vision => {
                batch == 1 && config.contract.vision.patch_capacities.contains(&tokens)
            }
            GraphKind::AudioEncode => {
                batch == 1 && tokens == 1 && packed == 0 && config.contract.audio_input.enabled()
            }
            GraphKind::Speculative => {
                config.speculative_widths.contains(&tokens)
                    && drafts < config.completion_token_capacity
                    && packed >= batch && packed <= batch.saturating_mul(tokens)
                    && (tokens == 1 || packed <= config.speculative_token_capacity)
            }
            _ => tokens == 1,
        };
    if !declared || (kind != GraphKind::Mixed && prefill != 0) {
        return Err(format!(
            "undeclared prepared graph kind or capacity: {kind:?}, batch {batch}, tokens {tokens}"
        )
        .into());
    }
    let mut matches = manifest.graphs.iter().enumerate().filter(|(_, graph)| {
        graph.kind == kind
            && graph.batch_capacity == batch
            && graph.token_capacity == tokens
            && graph.prefill_capacity == prefill
            && graph.packed_token_capacity == packed
            && graph.draft_tokens == drafts
            && graph.sampling_mode == mode
    });
    let (index, _) = matches.next().ok_or_else(|| {
        format!("prepared model lacks {kind:?}/{mode:?} graph with batch {batch}, tokens {tokens}")
    })?;
    if matches.next().is_some() {
        return Err("ambiguous prepared model graph capacity".into());
    }
    Ok(index)
}
