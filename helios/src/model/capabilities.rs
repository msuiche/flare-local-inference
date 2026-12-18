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

/// Co-emitted planar PCM audio specification paired with a video decode graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioOutputSpec {
    pub buffer: String,
    pub channels: u8,
    pub samples_per_channel: usize,
    pub sample_rate: u32,
}

/// Prepared video output variant derived from a graph's `VIDEO_NV12_U8` output and buffer shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoOutputVariant {
    pub graph_name: String,
    pub graph_index: usize,
    pub buffer: String,
    pub kind: OutputKind,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub patch_tokens: u64,
    pub default_variant: bool,
    pub audio: Option<AudioOutputSpec>,
}

/// Standalone audio output variant derived from a graph's `AUDIO_PCM_F32` output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioOutputVariant {
    pub graph_name: String,
    pub graph_index: usize,
    pub buffer: String,
    pub sample_rate: u32,
    pub channels: u8,
    pub max_samples_per_step: usize,
    pub streaming: bool,
    pub default_variant: bool,
}

/// Structural speech generation capabilities derived from `FrontendContract.speech` and `AudioInputCapabilities`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechCapabilities {
    pub languages: Vec<String>,
    pub default_language: String,
    pub supports_instructions: bool,
    pub voice_cloning: bool,
    pub audio_input_sample_rate: u32,
    pub audio_input_channels: u8,
    pub audio_input_max_samples: usize,
    pub supports_ref_text: bool,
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
    pub video_outputs: Vec<VideoOutputVariant>,
    pub audio_outputs: Vec<AudioOutputVariant>,
    pub speech: Option<SpeechCapabilities>,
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
        let has_audio_input = contract.audio_input.enabled();
        let mut has_text_output = false;
        let mut has_image_output = false;
        let mut has_video_output = false;
        let mut has_audio_output = false;
        let mut logprobs = false;
        let mut prompt_logprobs = false;
        let mut diffusion_encode_binds_image = false;
        let mut prefill_binds_audio_feature_slot = false;
        let mut preview_images = false;
        let mut image_outputs = Vec::new();
        let mut video_outputs = Vec::new();
        let mut audio_outputs = Vec::new();

        for (graph_index, descriptor) in manifest.graphs.iter().enumerate() {
            let semantics = contract.graph(&descriptor.name)?;
            let is_diffusion_encode = semantics.kind == GraphOperation::DiffusionEncode;
            let is_prefill_or_mixed = matches!(
                semantics.kind,
                GraphOperation::Prefill
                    | GraphOperation::TerminalPrefill
                    | GraphOperation::ScoredPrefill
                    | GraphOperation::Mixed
            );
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
                    ValueSource::AudioFeatureSlot if is_prefill_or_mixed => {
                        prefill_binds_audio_feature_slot = true;
                    }
                    _ => {}
                }
            }
            if legacy_implicit_outputs && contract.vocabulary > 0 && semantics.kind.is_text_forward()
            {
                has_text_output = true;
            }
            let mut graph_video_idx: Option<usize> = None;
            let mut graph_audio: Option<(AudioOutputSpec, bool)> = None;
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
                    OutputKind::VideoNv12U8 => {
                        let buffer = manifest.buffer(&output.buffer)?;
                        output.kind.validate_buffer_layout(
                            descriptor.batch_capacity,
                            buffer.dtype,
                            &buffer.shape,
                            buffer.nbytes,
                            output.rate_hz,
                        )?;
                        if graph_video_idx.is_some() {
                            return Err("a graph may declare at most one VIDEO_NV12_U8 output".into());
                        }
                        let (width, height, frames) = output
                            .kind
                            .video_nv12_dimensions(&buffer.shape)
                            .ok_or("invalid VIDEO_NV12_U8 output buffer shape")?;
                        has_video_output = true;
                        graph_video_idx = Some(video_outputs.len());
                        video_outputs.push(VideoOutputVariant {
                            graph_name: descriptor.name.clone(),
                            graph_index,
                            buffer: output.buffer.clone(),
                            kind: output.kind,
                            width,
                            height,
                            frames,
                            fps: output.rate_hz,
                            patch_tokens: descriptor.token_capacity as u64,
                            default_variant: output.default_variant,
                            audio: None,
                        });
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
                        if graph_audio.is_some() {
                            return Err("a graph may declare at most one AUDIO_PCM_F32 output".into());
                        }
                        let (channels, samples_per_channel) = output
                            .kind
                            .audio_geometry(&buffer.shape)
                            .ok_or("invalid AUDIO_PCM_F32 output buffer shape")?;
                        graph_audio = Some((
                            AudioOutputSpec {
                                buffer: output.buffer.clone(),
                                channels,
                                samples_per_channel,
                                sample_rate: output.rate_hz,
                            },
                            output.default_variant,
                        ));
                    }
                }
            }
            if let Some((audio, default_variant)) = graph_audio {
                if audio.channels == 0 || audio.channels > 8 || audio.samples_per_channel < 16 {
                    return Err(
                        "AUDIO_PCM_F32 requires 1..=8 channels and at least 16 samples"
                            .into(),
                    );
                }
                if let Some(v_idx) = graph_video_idx {
                    let video = &video_outputs[v_idx];
                    // Loose duration bound (0.25x video duration minimum, 4x plus 0.5 s upper slack
                    // for latent-hop padding) catches mismatched sample rates or frame counts early
                    // at load time.
                    let video_samples_num = u128::from(video.frames) * u128::from(audio.sample_rate);
                    let audio_samples_scaled =
                        (audio.samples_per_channel as u128) * u128::from(video.fps);
                    let half_sec_scaled = u128::from(audio.sample_rate) * u128::from(video.fps) / 2;
                    let min_scaled = (video_samples_num / 4).max(1);
                    let max_scaled = video_samples_num
                        .saturating_mul(4)
                        .saturating_add(half_sec_scaled);
                    if audio_samples_scaled < min_scaled || audio_samples_scaled > max_scaled {
                        return Err(
                            "co-emitted AUDIO_PCM_F32 duration is incompatible with VIDEO_NV12_U8 clip duration"
                                .into(),
                        );
                    }
                    video_outputs[v_idx].audio = Some(audio);
                } else {
                    audio_outputs.push(AudioOutputVariant {
                        graph_name: descriptor.name.clone(),
                        graph_index,
                        buffer: audio.buffer,
                        sample_rate: audio.sample_rate,
                        channels: audio.channels,
                        max_samples_per_step: audio.samples_per_channel,
                        streaming: semantics.has_standalone_ar_audio_output()
                            && semantics.kind.is_text_forward(),
                        default_variant,
                    });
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
        if has_audio_input {
            input_modalities.push(Modality::Audio);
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
        let voice_cloning = contract.audio_input.enabled() && prefill_binds_audio_feature_slot;
        let speech = if !audio_outputs.is_empty() || contract.frontend.speech.is_some() {
            let sf = contract.frontend.speech.as_ref();
            Some(SpeechCapabilities {
                languages: sf.map(|s| s.languages.clone()).unwrap_or_default(),
                default_language: sf.map(|s| s.default_language.clone()).unwrap_or_default(),
                supports_instructions: sf.is_some_and(|s| s.supports_instructions),
                voice_cloning,
                audio_input_sample_rate: contract.audio_input.sample_rate,
                audio_input_channels: contract.audio_input.channels,
                audio_input_max_samples: contract.audio_input.max_samples,
                supports_ref_text: contract.audio_input.supports_ref_text,
            })
        } else {
            None
        };

        Ok(Self {
            input_modalities,
            output_modalities,
            logprobs,
            prompt_logprobs,
            image_editing,
            preview_images,
            image_outputs,
            video_outputs,
            audio_outputs,
            speech,
            iteration_bounds: contract.iteration_bounds,
        })
    }

    pub fn accepts(&self, modality: Modality) -> bool {
        self.input_modalities.contains(&modality)
    }

    pub fn produces(&self, modality: Modality) -> bool {
        self.output_modalities.contains(&modality)
    }

    /// Whether this core exposes at least one servable NV12 video output variant (`/v1/videos`).
    pub fn serves_video(&self) -> bool {
        self.produces(Modality::Video) && !self.video_outputs.is_empty()
    }

    /// Whether this core exposes at least one streaming autoregressive audio output variant
    /// (`/v1/audio/speech`, `/v1/audio/voices`).
    pub fn serves_audio_speech(&self) -> bool {
        self.produces(Modality::Audio) && self.default_streaming_audio_output().is_some()
    }

    /// Default streaming autoregressive `AUDIO_PCM_F32` output variant, if any.
    pub fn default_streaming_audio_output(&self) -> Option<&AudioOutputVariant> {
        let mut streaming = self.audio_outputs.iter().filter(|v| v.streaming);
        let first = streaming.next()?;
        if first.default_variant {
            return Some(first);
        }
        streaming.find(|v| v.default_variant).or(Some(first))
    }

    /// Verify every `VIDEO_NV12_U8` variant has a unique
    /// `(batch_capacity, width, height, frames, fps)` identity in `manifest`.
    pub fn validate_unique_video_variants(&self, manifest: &ExecutionManifest) -> Result<()> {
        let mut seen = std::collections::HashSet::with_capacity(self.video_outputs.len());
        for variant in &self.video_outputs {
            let descriptor = manifest
                .graphs
                .get(variant.graph_index)
                .ok_or("video output variant references an unknown graph index")?;
            if !seen.insert((
                descriptor.batch_capacity,
                variant.width,
                variant.height,
                variant.frames,
                variant.fps,
            )) {
                return Err(format!(
                    "duplicate diffusion_decode video variant {}x{}x{}@{} at batch_capacity {}",
                    variant.width,
                    variant.height,
                    variant.frames,
                    variant.fps,
                    descriptor.batch_capacity
                )
                .into());
            }
        }
        Ok(())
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

    pub fn default_video_output_index(&self) -> Option<usize> {
        if self.video_outputs.is_empty() {
            return None;
        }
        self.video_outputs
            .iter()
            .position(|variant| variant.default_variant)
            .or(Some(0))
    }

    pub fn default_video_output(&self) -> Option<&VideoOutputVariant> {
        self.default_video_output_index()
            .and_then(|index| self.video_outputs.get(index))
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
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
            cache: None,
            engram: None,
            grammar_delivery: None,
            shared_host_kv: None,
            copy_gate: None,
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
                speech: None,
            },
            core_parameters: vec![],
            iteration_bounds: Some(IterationBounds {
                default_steps: 4,
                min_steps: 1,
                max_steps: 16,
            }),
            audio_input: Default::default(),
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

    #[test]
    fn video_nv12_and_coemitted_audio_derive_video_capabilities() {
        let (mut contract, mut manifest) =
            make_contract_and_manifest(true, Some(ValueSource::ImageFeatureSlot));
        let width = 320usize;
        let height = 180usize;
        let frames = 24usize;
        let nv12_h = height * 3 / 2;
        let nv12_bytes = frames * nv12_h * width;
        let audio_samples = 24_000usize;
        let audio_bytes = 2 * audio_samples * 4;

        manifest.buffers = vec![
            BufferDescriptor {
                name: "video_out".into(),
                address: 0x10_0000,
                nbytes: nv12_bytes,
                dtype: Dtype::Uint8,
                shape: vec![1, frames, nv12_h, width],
                strides: vec![nv12_bytes, nv12_h * width, width, 1],
            },
            BufferDescriptor {
                name: "audio_out".into(),
                address: 0x40_0000,
                nbytes: audio_bytes,
                dtype: Dtype::Float32,
                shape: vec![1, 2, audio_samples],
                strides: vec![2 * audio_samples, audio_samples, 1],
            },
        ];
        manifest.graphs[1].output_bindings = vec![
            OutputReadback {
                buffer_name: "video_out".into(),
                rank_zero_only: true,
            },
            OutputReadback {
                buffer_name: "audio_out".into(),
                rank_zero_only: true,
            },
        ];
        contract.graphs[1].outputs = vec![
            OutputBinding {
                buffer: "video_out".into(),
                kind: OutputKind::VideoNv12U8,
                rate_hz: 24,
                default_variant: true,
            },
            OutputBinding {
                buffer: "audio_out".into(),
                kind: OutputKind::AudioPcmF32,
                rate_hz: 24_000,
                default_variant: false,
            },
        ];

        let caps = CoreCapabilities::from_contract(&contract, &manifest).unwrap();
        assert_eq!(caps.output_modalities, vec![Modality::Video, Modality::Audio]);
        assert!(caps.image_editing);
        assert_eq!(caps.video_outputs.len(), 1);
        let variant = caps.default_video_output().unwrap();
        assert_eq!((variant.width, variant.height, variant.frames, variant.fps), (320, 180, 24, 24));
        let audio = variant.audio.as_ref().unwrap();
        assert_eq!(audio.buffer, "audio_out");
        assert_eq!(audio.sample_rate, 24_000);
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.samples_per_channel, 24_000);

        // Zero FPS on VIDEO_NV12_U8 must fail capability derivation.
        let mut bad_fps = contract.clone();
        bad_fps.graphs[1].outputs[0].rate_hz = 0;
        assert!(CoreCapabilities::from_contract(&bad_fps, &manifest).is_err());

        // Odd NV12 width must fail capability derivation.
        let mut bad_width_manifest = manifest.clone();
        bad_width_manifest.buffers[0].shape = vec![1, frames, nv12_h, 319];
        bad_width_manifest.buffers[0].nbytes = frames * nv12_h * 319;
        assert!(CoreCapabilities::from_contract(&contract, &bad_width_manifest).is_err());

        // Grossly mismatched co-emitted audio duration (both too long and too short on <= 2 s clips)
        // must fail capability derivation.
        let mut bad_audio_manifest = manifest.clone();
        let bad_samples = 240_000usize; // 10 s of 24 kHz audio paired with 1 s of video.
        bad_audio_manifest.buffers[1].shape = vec![1, 2, bad_samples];
        bad_audio_manifest.buffers[1].strides = vec![2 * bad_samples, bad_samples, 1];
        bad_audio_manifest.buffers[1].nbytes = 2 * bad_samples * 4;
        assert!(CoreCapabilities::from_contract(&contract, &bad_audio_manifest).is_err());

        let mut short_audio_manifest = manifest.clone();
        let short_samples = 16usize; // 0.67 ms of 24 kHz audio paired with 1 s of video.
        short_audio_manifest.buffers[1].shape = vec![1, 2, short_samples];
        short_audio_manifest.buffers[1].strides = vec![2 * short_samples, short_samples, 1];
        short_audio_manifest.buffers[1].nbytes = 2 * short_samples * 4;
        assert!(CoreCapabilities::from_contract(&contract, &short_audio_manifest).is_err());

        // serves_video() is true for VIDEO_NV12_U8 and false for unimplemented VIDEO_RGB_U8.
        assert!(caps.serves_video());
        caps.validate_unique_video_variants(&manifest).unwrap();
        let mut duplicate_video = caps.clone();
        duplicate_video.video_outputs.push(variant.clone());
        assert!(duplicate_video.validate_unique_video_variants(&manifest).is_err());

        let mut rgb_only = caps.clone();
        rgb_only.video_outputs.clear();
        assert!(rgb_only.produces(Modality::Video));
        assert!(!rgb_only.serves_video());
    }
}
