/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Structural serving capabilities derived from prepared graph I/O ports and buffers.

use crate::{
    Result,
    execution::ExecutionManifest,
    model::contract::{GraphOperation, IterationBounds, OutputKind, PreparedContract, ValueSource},
};

/// Input or output media modality supported by a prepared core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Modality {
    Text,
    Image,
    Video,
    Audio,
}

impl Modality {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

/// Prepared image output variant derived from a graph's `OutputBinding` and registered buffer shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageOutputVariant {
    pub graph_name: String,
    pub graph_index: usize,
    pub buffer: String,
    pub kind: OutputKind,
    pub width: u32,
    pub height: u32,
    pub patch_tokens: u64,
    pub default_variant: bool,
}

/// Structural input/output modalities and variant geometry derived from a loaded core.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreCapabilities {
    pub input_modalities: Vec<Modality>,
    pub output_modalities: Vec<Modality>,
    pub logprobs: bool,
    pub prompt_logprobs: bool,
    pub image_editing: bool,
    pub preview_images: bool,
    pub image_outputs: Vec<ImageOutputVariant>,
    pub iteration_bounds: Option<IterationBounds>,
}

impl CoreCapabilities {
    /// Derive structural capabilities from a prepared contract and its execution manifest.
    pub fn from_contract(
        contract: &PreparedContract,
        manifest: &ExecutionManifest,
    ) -> Result<Self> {
        let legacy_implicit_outputs = contract.graphs.iter().all(|graph| graph.outputs.is_empty());
        let mut has_text_input = false;
        let mut has_image_input = contract.vision.enabled();
        let mut has_text_output = false;
        let mut has_image_output = false;
        let mut has_video_output = false;
        let mut has_audio_output = false;
        let mut logprobs = false;
        let mut prompt_logprobs = false;
        let mut diffusion_encode_binds_image = false;
        let mut preview_images = false;
        let mut image_outputs = Vec::new();

        for (graph_index, descriptor) in manifest.graphs.iter().enumerate() {
            let semantics = contract.graph(&descriptor.name)?;
            let is_diffusion_encode = semantics.kind == GraphOperation::DiffusionEncode;
            for input in &semantics.inputs {
                match input.source {
                    ValueSource::PromptToken | ValueSource::PromptAndPendingToken => {
                        has_text_input = true;
                    }
                    ValueSource::ImageTensor => {
                        has_image_input = true;
                        if is_diffusion_encode {
                            diffusion_encode_binds_image = true;
                        }
                    }
                    ValueSource::ImageFeatureSlot if is_diffusion_encode => {
                        diffusion_encode_binds_image = true;
                    }
                    _ => {}
                }
            }
            if legacy_implicit_outputs && contract.vocabulary > 0 && semantics.kind.is_text_forward()
            {
                has_text_output = true;
            }
            for output in &semantics.outputs {
                match output.kind {
                    OutputKind::TextTokens => {
                        has_text_output = true;
                    }
                    OutputKind::Logprobs => {
                        logprobs = true;
                    }
                    OutputKind::PromptLogprobs => {
                        prompt_logprobs = true;
                    }
                    OutputKind::ImageRgbU8 | OutputKind::ImageRgbaU8 => {
                        let buffer = manifest.buffer(&output.buffer)?;
                        output.kind.validate_buffer_layout(
                            descriptor.batch_capacity,
                            buffer.dtype,
                            &buffer.shape,
                            buffer.nbytes,
                            output.rate_hz,
                        )?;
                        has_image_output = true;
                        let (width, height) = output
                            .kind
                            .image_dimensions(&buffer.shape)
                            .ok_or("invalid image output buffer shape")?;
                        image_outputs.push(ImageOutputVariant {
                            graph_name: descriptor.name.clone(),
                            graph_index,
                            buffer: output.buffer.clone(),
                            kind: output.kind,
                            width,
                            height,
                            patch_tokens: descriptor.token_capacity as u64,
                            default_variant: output.default_variant,
                        });
                    }
                    OutputKind::ImagePreviewRgbU8 => {
                        let buffer = manifest.buffer(&output.buffer)?;
                        output.kind.validate_buffer_layout(
                            descriptor.batch_capacity,
                            buffer.dtype,
                            &buffer.shape,
                            buffer.nbytes,
                            output.rate_hz,
                        )?;
                        preview_images = true;
                    }
                    OutputKind::VideoRgbU8 => {
                        let buffer = manifest.buffer(&output.buffer)?;
                        output.kind.validate_buffer_layout(
                            descriptor.batch_capacity,
                            buffer.dtype,
                            &buffer.shape,
                            buffer.nbytes,
                            output.rate_hz,
                        )?;
                        has_video_output = true;
                    }
                    OutputKind::AudioPcmF32 => {
                        let buffer = manifest.buffer(&output.buffer)?;
                        output.kind.validate_buffer_layout(
                            descriptor.batch_capacity,
                            buffer.dtype,
                            &buffer.shape,
                            buffer.nbytes,
                            output.rate_hz,
                        )?;
                        has_audio_output = true;
                    }
                }
            }
        }
        if legacy_implicit_outputs {
            logprobs = manifest.max_top_logprobs()? > 0;
            prompt_logprobs = manifest.prompt_logprob_capacity()? > 0;
        }

        let mut input_modalities = Vec::new();
        if has_text_input {
            input_modalities.push(Modality::Text);
        }
        if has_image_input {
            input_modalities.push(Modality::Image);
        }

        let mut output_modalities = Vec::new();
        if has_text_output {
            output_modalities.push(Modality::Text);
        }
        if has_image_output {
            output_modalities.push(Modality::Image);
        }
        if has_video_output {
            output_modalities.push(Modality::Video);
        }
        if has_audio_output {
            output_modalities.push(Modality::Audio);
        }

        let image_editing = contract.vision.enabled() && diffusion_encode_binds_image;

        Ok(Self {
            input_modalities,
            output_modalities,
            logprobs,
            prompt_logprobs,
            image_editing,
            preview_images,
            image_outputs,
            iteration_bounds: contract.iteration_bounds,
        })
    }

    pub fn accepts(&self, modality: Modality) -> bool {
        self.input_modalities.contains(&modality)
    }

    pub fn produces(&self, modality: Modality) -> bool {
        self.output_modalities.contains(&modality)
    }

    pub fn default_image_output_index(&self) -> Option<usize> {
        if self.image_outputs.is_empty() {
            return None;
        }
        self.image_outputs
            .iter()
            .position(|variant| variant.default_variant)
            .or(Some(0))
    }

    pub fn default_image_output(&self) -> Option<&ImageOutputVariant> {
        self.default_image_output_index()
            .and_then(|index| self.image_outputs.get(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{BufferDescriptor, Dtype, GraphDescriptor, GraphKind, OutputReadback, SamplingMode},
        model::{
            VisionCapabilities,
            contract::{
                CacheContract, FrontendContract, GraphContract, GraphOperation, InputIndexing,
                IterationBounds, OutputBinding, OutputKind, PreparedContract, ValueBinding,
                ValueSource,
            },
        },
    };

    fn make_contract_and_manifest(
        vision_enabled: bool,
        encode_image_source: Option<ValueSource>,
    ) -> (PreparedContract, ExecutionManifest) {
        let mut encode_inputs = Vec::new();
        if let Some(source) = encode_image_source {
            encode_inputs.push(ValueBinding {
                buffer: "vision_slot".into(),
                source,
                indexing: InputIndexing::Scalar,
                value_offset: 0,
                padding: -1,
                tensor: String::new(),
                parameter: String::new(),
            });
        }
        let rgb_bytes = 16 * 16 * 3;
        let manifest = ExecutionManifest {
            abi_version: crate::execution::ABI_VERSION,
            device: 0,
            context: 1,
            max_active: 1,
            completion_token_capacity: 1,
            input_frame_bytes: 1024,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![BufferDescriptor {
                name: "rgb_out".into(),
                address: 0x10_0000,
                nbytes: rgb_bytes,
                dtype: Dtype::Uint8,
                shape: vec![1, 16, 16, 3],
                strides: vec![rgb_bytes, 16 * 3, 3, 1],
            }],
            graphs: vec![
                GraphDescriptor {
                    name: "encode".into(),
                    kind: GraphKind::DiffusionEncode,
                    sampling_mode: SamplingMode::General,
                    handle: 1,
                    batch_capacity: 1,
                    token_capacity: 64,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 0,
                    output_bindings: vec![],
                    grammar_delivery: false,
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                },
                GraphDescriptor {
                    name: "decode".into(),
                    kind: GraphKind::DiffusionDecode,
                    sampling_mode: SamplingMode::General,
                    handle: 2,
                    batch_capacity: 1,
                    token_capacity: 64,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 0,
                    output_bindings: vec![OutputReadback {
                        buffer_name: "rgb_out".into(),
                        rank_zero_only: true,
                    }],
                    grammar_delivery: false,
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                },
            ],
            peer_copy_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
            cache: None,
            engram: None,
            grammar_delivery: None,
            offload: None,
            collectives: None,
            async_transfers: None,
        };
        let vision = if vision_enabled {
            VisionCapabilities {
                feature_slots: 1,
                features_per_request: 16,
                max_images: 2,
                patches_per_feature: 4,
                patch_capacities: vec![64],
                patch_features: 0,
            }
        } else {
            VisionCapabilities::disabled()
        };
        let contract = PreparedContract {
            version: 3,
            vocabulary: 0,
            input_vocabulary: 256,
            vision,
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 0,
                regions: vec![],
                page_tables: vec![],
            },
            graphs: vec![
                GraphContract {
                    graph: "encode".into(),
                    kind: GraphOperation::DiffusionEncode,
                    inputs: encode_inputs,
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "decode".into(),
                    kind: GraphOperation::DiffusionDecode,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![OutputBinding {
                        buffer: "rgb_out".into(),
                        kind: OutputKind::ImageRgbU8,
                        rate_hz: 0,
                        default_variant: true,
                    }],
                },
            ],
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: None,
                image_layout: None,
                rejected_tokens: vec![],
                position_dimensions: 0,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                prefix_boundary: None,
                image_tokens: None,
            },
            core_parameters: vec![],
            iteration_bounds: Some(IterationBounds {
                default_steps: 4,
                min_steps: 1,
                max_steps: 16,
            }),
        };
        (contract, manifest)
    }

    #[test]
    fn image_editing_derives_structurally_from_vision_and_diffusion_encode_bindings() {
        let (c_pos_slot, m_pos_slot) =
            make_contract_and_manifest(true, Some(ValueSource::ImageFeatureSlot));
        assert!(
            CoreCapabilities::from_contract(&c_pos_slot, &m_pos_slot)
                .unwrap()
                .image_editing
        );

        let (c_pos_tensor, m_pos_tensor) =
            make_contract_and_manifest(true, Some(ValueSource::ImageTensor));
        assert!(
            CoreCapabilities::from_contract(&c_pos_tensor, &m_pos_tensor)
                .unwrap()
                .image_editing
        );

        // Vision enabled without image binding on DiffusionEncode must derive false.
        let (c_no_binding, m_no_binding) = make_contract_and_manifest(true, None);
        assert!(
            !CoreCapabilities::from_contract(&c_no_binding, &m_no_binding)
                .unwrap()
                .image_editing
        );

        // Image binding on DiffusionEncode without enabled vision must derive false.
        let (c_no_vision, m_no_vision) =
            make_contract_and_manifest(false, Some(ValueSource::ImageFeatureSlot));
        assert!(
            !CoreCapabilities::from_contract(&c_no_vision, &m_no_vision)
                .unwrap()
                .image_editing
        );
    }
}
