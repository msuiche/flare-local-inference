/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prepared storage, value sources, and frontend syntax independent of model identity.

use super::VisionCapabilities;
use crate::{
    Result,
    execution::{BufferDescriptor, Dtype, ExecutionManifest, GraphKind, TunedBinding},
};

#[cfg(kani)]
mod kani_proofs;

macro_rules! contract_enum {
    ($name:ident { $($variant:ident = $value:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(i32)]
        pub enum $name { $($variant = $value),+ }
        impl TryFrom<i32> for $name {
            type Error = crate::Error;
            fn try_from(value: i32) -> Result<Self> {
                match value {
                    $($value => Ok(Self::$variant),)+
                    _ => Err(concat!("unsupported ", stringify!($name)).into()),
                }
            }
        }
        #[cfg(any(feature = "frontend", feature = "runtime-core"))]
        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
                serializer.serialize_i32(*self as i32)
            }
        }
        #[cfg(any(feature = "frontend", feature = "runtime-core"))]
        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
                let value = <i32 as serde::Deserialize>::deserialize(deserializer)?;
                Self::try_from(value).map_err(serde::de::Error::custom)
            }
        }
    };
}

contract_enum!(HistoryKind {
    PagedKeyValue = 1, PagedLatent = 2, SlidingWindow = 3, RecurrentState = 4, ContinuationState = 5,
});
contract_enum!(ValueSource {
    Constant = 1, RequestSlot = 2, RequestGeneration = 3, LiveRows = 4,
    QueryLength = 5, SampleEnabled = 6, PromptToken = 7, PendingToken = 8,
    PromptAndPendingToken = 9, PromptPosition = 10, ImageFeatureIndex = 11,
    ImageLeftContext = 12, ImageRightContext = 13, PageTable = 14,
    LiveStateRows = 15, LiveStateRow = 16, PrefixStateRow = 17, SnapshotStateRow = 18,
    ConsumedTokens = 19, SnapshotConsumedTokens = 20, PrefillRow = 21,
    SamplingSeed = 22, SamplingParameters = 23, SamplingTopK = 24, MaxNewTokens = 25,
    EosTokenIds = 26, EosCount = 27, PromptHistogram = 28, GrammarMask = 29,
    GrammarEnabled = 30, CopyTokenIds = 31, CopyTokenCount = 32,
    CopyConsumedTokens = 33, CopyGeneration = 34, CopyGrammarMask = 35,
    CopyGrammarCount = 36, ImageTensor = 37, ImageFeatureSlot = 38, PromptTargetToken = 39, SpeculativePrefixLimit = 40,
    PromptLookaheadToken = 41, PromptLookaheadLength = 42, CoreParameter = 43,
    DiffusionStepIndex = 44, DiffusionStepCount = 45, ImageWidth = 46, ImageHeight = 47, VideoFrames = 48,
    LanguageIndex = 49, AudioTensor = 50, AudioFeatureSlot = 51, AudioLength = 52,
});
contract_enum!(InputIndexing { Scalar = 1, SubmissionRow = 2, RequestRow = 3, PackedToken = 4, ActiveRow = 5 });
contract_enum!(StateAccessKind { Read = 1, Write = 2, ReadWrite = 3 });
contract_enum!(ToolParserKind { QwenCoder = 1, GlmArgumentTags = 2, Dsml = 3, Xtml = 4, MiniMaxXml = 5, GemmaCall = 6, Atem = 7, TmlJson = 8, TaggedJson = 9, DelimitedArgsJson = 10 });
contract_enum!(ReasoningParserKind { ThinkTags = 1, XtmlThink = 2, MmThink = 3, ChannelThought = 4, RecipientHeaders = 5, ContentHeaders = 6 });
contract_enum!(ImagePreparationKind { Qwen = 1, Mimo = 2, Deepseek = 3, Moonvit = 4, Step = 5, Radio = 6, DeepseekRowMajor = 7, Glm = 8, PatchMerge = 9, PaddedGrid = 10, AreaBudget = 11, MaxSidePatchMerge = 12 });
contract_enum!(ImageLayoutKind { Qwen = 1, Mimo = 2, Deepseek = 3, Moonvit = 4, Step = 5, Radio = 6, DeepseekRowMajor = 7, Glm = 8, Bracketed = 9, ClassToken = 10, RowBroken = 11 });
contract_enum!(GraphOperation {
    Init = 1, Restore = 2, Snapshot = 3, Prefill = 4, Decode = 5, Resume = 6,
    Vision = 7, Speculative = 8, Mixed = 9, ScoredPrefill = 12, TerminalPrefill = 14,
    DiffusionEncode = 15, DiffusionDenoise = 16, DiffusionDecode = 17, AudioEncode = 18,
});
contract_enum!(OutputKind {
    ImageRgbU8 = 1,
    ImageRgbaU8 = 2,
    ImagePreviewRgbU8 = 3,
    VideoRgbU8 = 4,
    AudioPcmF32 = 5,
    TextTokens = 6,
    Logprobs = 7,
    PromptLogprobs = 8,
    VideoNv12U8 = 9,
});

impl GraphOperation {
    pub const fn is_diffusion(self) -> bool {
        matches!(
            self,
            Self::DiffusionEncode | Self::DiffusionDenoise | Self::DiffusionDecode
        )
    }

    pub const fn is_text_forward(self) -> bool {
        matches!(
            self,
            Self::Prefill
                | Self::TerminalPrefill
                | Self::ScoredPrefill
                | Self::Resume
                | Self::Decode
                | Self::Speculative
                | Self::Mixed
        )
    }
}

impl OutputKind {
    pub const fn is_image_output(self) -> bool {
        matches!(self, Self::ImageRgbU8 | Self::ImageRgbaU8)
    }

    pub const fn is_video_nv12_output(self) -> bool {
        matches!(self, Self::VideoNv12U8)
    }

    /// True for double-buffered per-frame telemetry outputs carried outside bulk `output_bindings`.
    pub const fn uses_frame_telemetry(self) -> bool {
        matches!(self, Self::TextTokens | Self::Logprobs | Self::PromptLogprobs)
    }

    /// Return `(width, height)` for `[B, H, W, C]` image buffer shapes.
    pub fn image_dimensions(self, shape: &[usize]) -> Option<(u32, u32)> {
        match self {
            Self::ImageRgbU8 | Self::ImageRgbaU8 | Self::ImagePreviewRgbU8 => {
                if shape.len() != 4 {
                    return None;
                }
                let height = u32::try_from(shape[1]).ok().filter(|&h| h > 0)?;
                let width = u32::try_from(shape[2]).ok().filter(|&w| w > 0)?;
                Some((width, height))
            }
            Self::VideoRgbU8
            | Self::VideoNv12U8
            | Self::AudioPcmF32
            | Self::TextTokens
            | Self::Logprobs
            | Self::PromptLogprobs => None,
        }
    }

    /// Return `(width, height, frames)` for `[B, T, H * 3 / 2, W]` NV12 video buffer shapes.
    pub fn video_nv12_dimensions(self, shape: &[usize]) -> Option<(u32, u32, u32)> {
        if self != Self::VideoNv12U8 || shape.len() != 4 {
            return None;
        }
        let frames = u32::try_from(shape[1]).ok().filter(|&t| t > 0)?;
        let nv12_rows = shape[2];
        if nv12_rows == 0 || nv12_rows % 3 != 0 {
            return None;
        }
        let height = u32::try_from((nv12_rows / 3).checked_mul(2)?).ok()?;
        let width = u32::try_from(shape[3]).ok().filter(|&w| w > 0 && w % 2 == 0)?;
        Some((width, height, frames))
    }

    /// Return `(channels, samples_per_channel)` for `[B, C, S]` planar audio buffer shapes.
    pub fn audio_geometry(self, shape: &[usize]) -> Option<(u8, usize)> {
        if self != Self::AudioPcmF32 || shape.len() != 3 {
            return None;
        }
        let channels = u8::try_from(shape[1]).ok().filter(|&c| c > 0)?;
        let samples = shape[2];
        if samples == 0 {
            return None;
        }
        Some((channels, samples))
    }

    pub(crate) fn validate_buffer_layout_inner(
        self,
        batch_capacity: usize,
        dtype: Dtype,
        shape: &[usize],
        nbytes: usize,
        rate_hz: u32,
    ) -> std::result::Result<usize, &'static str> {
        if self.uses_frame_telemetry() {
            return Err("frame-telemetry output kinds do not use bulk output buffer layouts");
        }
        if batch_capacity == 0 || shape.first() != Some(&batch_capacity) {
            return Err("output buffer leading dimension must match graph batch_capacity");
        }
        let per_item_elements = match self {
            Self::ImageRgbU8 | Self::ImagePreviewRgbU8 => {
                if dtype != Dtype::Uint8
                    || rate_hz != 0
                    || shape.len() != 4
                    || shape[1] == 0
                    || shape[2] == 0
                    || u32::try_from(shape[1]).is_err()
                    || u32::try_from(shape[2]).is_err()
                    || shape[3] != 3
                {
                    return Err(
                        "output buffer dtype, shape, or rate_hz violates canonical OutputKind layout",
                    );
                }
                shape[1]
                    .checked_mul(shape[2])
                    .and_then(|pixels| pixels.checked_mul(3))
            }
            Self::ImageRgbaU8 => {
                if dtype != Dtype::Uint8
                    || rate_hz != 0
                    || shape.len() != 4
                    || shape[1] == 0
                    || shape[2] == 0
                    || u32::try_from(shape[1]).is_err()
                    || u32::try_from(shape[2]).is_err()
                    || shape[3] != 4
                {
                    return Err(
                        "output buffer dtype, shape, or rate_hz violates canonical OutputKind layout",
                    );
                }
                shape[1]
                    .checked_mul(shape[2])
                    .and_then(|pixels| pixels.checked_mul(4))
            }
            Self::VideoRgbU8 => {
                if dtype != Dtype::Uint8
                    || rate_hz == 0
                    || shape.len() != 5
                    || shape[1] == 0
                    || shape[2] == 0
                    || shape[3] == 0
                    || u32::try_from(shape[2]).is_err()
                    || u32::try_from(shape[3]).is_err()
                    || shape[4] != 3
                {
                    return Err(
                        "output buffer dtype, shape, or rate_hz violates canonical OutputKind layout",
                    );
                }
                shape[1]
                    .checked_mul(shape[2])
                    .and_then(|frames_h| frames_h.checked_mul(shape[3]))
                    .and_then(|voxels| voxels.checked_mul(3))
            }
            Self::VideoNv12U8 => {
                if dtype != Dtype::Uint8
                    || rate_hz == 0
                    || shape.len() != 4
                    || shape[1] == 0
                    || u32::try_from(shape[1]).is_err()
                    || shape[2] == 0
                    || shape[2] % 3 != 0
                    || (shape[2] / 3).checked_mul(2).and_then(|h| u32::try_from(h).ok()).is_none()
                    || shape[3] == 0
                    || shape[3] % 2 != 0
                    || u32::try_from(shape[3]).is_err()
                {
                    return Err(
                        "output buffer dtype, shape, or rate_hz violates canonical OutputKind layout",
                    );
                }
                shape[1]
                    .checked_mul(shape[2])
                    .and_then(|rows| rows.checked_mul(shape[3]))
            }
            Self::AudioPcmF32 => {
                if dtype != Dtype::Float32
                    || rate_hz == 0
                    || shape.len() != 3
                    || shape[1] == 0
                    || shape[2] == 0
                {
                    return Err(
                        "output buffer dtype, shape, or rate_hz violates canonical OutputKind layout",
                    );
                }
                shape[1].checked_mul(shape[2])
            }
            Self::TextTokens | Self::Logprobs | Self::PromptLogprobs => unreachable!(),
        }
        .ok_or("output buffer shape element count overflow")?;
        let per_item_bytes = per_item_elements
            .checked_mul(dtype.size())
            .ok_or("output buffer byte extent overflow")?;
        let expected_bytes =
            crate::execution::checked_output_readback_bytes(per_item_bytes, batch_capacity)
                .ok_or("output buffer byte extent overflow")?;
        if expected_bytes != nbytes {
            return Err("output buffer byte extent does not match canonical shape and dtype");
        }
        Ok(expected_bytes)
    }

    /// Validate canonical dtype, shape, rate_hz, and checked total byte extent for an output buffer.
    pub fn validate_buffer_layout(
        self,
        batch_capacity: usize,
        dtype: Dtype,
        shape: &[usize],
        nbytes: usize,
        rate_hz: u32,
    ) -> Result<usize> {
        self.validate_buffer_layout_inner(batch_capacity, dtype, shape, nbytes, rate_hz)
            .map_err(Into::into)
    }
}

impl TryFrom<GraphKind> for GraphOperation {
    type Error = crate::Error;

    fn try_from(kind: GraphKind) -> Result<Self> {
        Ok(match kind {
            GraphKind::Init => Self::Init,
            GraphKind::Restore => Self::Restore,
            GraphKind::Snapshot => Self::Snapshot,
            GraphKind::Prefill => Self::Prefill,
            GraphKind::TerminalPrefill => Self::TerminalPrefill,
            GraphKind::ScoredPrefill => Self::ScoredPrefill,
            GraphKind::Decode => Self::Decode,
            GraphKind::Resume => Self::Resume,
            GraphKind::Vision => Self::Vision,
            GraphKind::Speculative => Self::Speculative,
            GraphKind::Mixed => Self::Mixed,
            GraphKind::DiffusionEncode => Self::DiffusionEncode,
            GraphKind::DiffusionDenoise => Self::DiffusionDenoise,
            GraphKind::DiffusionDecode => Self::DiffusionDecode,
            GraphKind::AudioEncode => Self::AudioEncode,
        })
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct PreparedContract {
    pub version: u32,
    pub vocabulary: usize,
    pub input_vocabulary: usize,
    pub vision: VisionCapabilities,
    pub cache: CacheContract,
    pub graphs: Vec<GraphContract>,
    pub frontend: FrontendContract,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub core_parameters: Vec<CoreParameter>,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub iteration_bounds: Option<IterationBounds>,
    #[cfg_attr(
        any(feature = "frontend", feature = "runtime-core"),
        serde(default, deserialize_with = "deserialize_null_default")
    )]
    pub audio_input: AudioInputCapabilities,
}

#[cfg(any(feature = "frontend", feature = "runtime-core"))]
fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    T: Default + serde::Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(<Option<T> as serde::Deserialize>::deserialize(deserializer)?.unwrap_or_default())
}

/// Prepared reference-audio input capacity for zero-shot voice cloning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct AudioInputCapabilities {
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub feature_slots: usize,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub sample_rate: u32,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub channels: u8,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub max_samples: usize,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub supports_ref_text: bool,
}

impl AudioInputCapabilities {
    pub fn enabled(&self) -> bool {
        self.max_samples > 0
    }

    pub fn effective_feature_slots(&self, concurrency: usize) -> usize {
        if !self.enabled() {
            0
        } else if self.feature_slots > 0 {
            self.feature_slots
        } else {
            concurrency
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.enabled() {
            if self.feature_slots != 0
                || self.sample_rate != 0
                || self.channels != 0
                || self.supports_ref_text
            {
                return Err("audio_input requires positive max_samples when configured".into());
            }
            return Ok(());
        }
        if self.sample_rate == 0 || !(1..=8).contains(&self.channels) || self.max_samples < 16 {
            return Err("invalid audio_input sample_rate, channels, or max_samples".into());
        }
        Ok(())
    }
}

/// Inclusive step-count bounds and default for iterative graph families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct IterationBounds {
    pub default_steps: u32,
    pub min_steps: u32,
    pub max_steps: u32,
}

impl IterationBounds {
    pub fn validate(&self) -> Result<()> {
        if self.min_steps == 0
            || self.default_steps < self.min_steps
            || self.default_steps > self.max_steps
        {
            return Err("invalid iteration bounds".into());
        }
        Ok(())
    }
}

/// Semantic output port binding a graph's readback buffer to a canonical media kind.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct OutputBinding {
    pub buffer: String,
    pub kind: OutputKind,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub rate_hz: u32,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub default_variant: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CoreParameterRange {
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CoreParameter {
    pub name: String,
    pub default_value: f32,
    pub range: Option<CoreParameterRange>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CodecField {
    pub buffer: String,
    pub offset: u64,
    pub length: u64,
    pub encoding: u32,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CodecLayout {
    pub revision: u32,
    pub fields: Vec<CodecField>,
    #[cfg_attr(
        any(feature = "frontend", feature = "runtime-core"),
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub gpu_module: Option<String>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct CacheContract {
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub codec_layout: Option<CodecLayout>,
    pub page_tokens: usize,
    pub regions: Vec<HistoryRegion>,
    pub page_tables: Vec<PageTableView>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct HistoryRegion {
    pub kind: HistoryKind,
    pub storage: StateView,
    pub tokens_per_record: usize,
    pub window_tokens: usize,
    /// True when this paged history region holds identical bytes across every local TP rank
    /// so host-backed CUDA VMM pages can share one physical host allocation across ranks.
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub replicated: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct PageTableView {
    pub buffer: String,
    pub page_offset: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ValueBinding {
    pub buffer: String,
    pub source: ValueSource,
    pub indexing: InputIndexing,
    pub value_offset: i64,
    pub padding: i64,
    pub tensor: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub parameter: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct StateView {
    pub buffer: String,
    pub offset: usize,
    pub stride: usize,
    pub nbytes: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct StateAccess {
    pub view: StateView,
    pub access: StateAccessKind,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CompletionCursor {
    pub state: StateView,
    pub lag_tokens: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct GraphContract {
    pub graph: String,
    pub kind: GraphOperation,
    pub inputs: Vec<ValueBinding>,
    pub state: Vec<StateAccess>,
    pub state_rows_per_request: usize,
    pub draft_cursor: Option<CompletionCursor>,
    pub embedding_tables: Vec<u32>,
    pub pending_token: Option<StateView>,
    pub tuned_bindings: Vec<TunedBinding>,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub outputs: Vec<OutputBinding>,
}

impl GraphContract {
    /// Returns the `AUDIO_PCM_F32` output binding when this non-diffusion graph emits
    /// standalone autoregressive audio (not co-emitted alongside `VIDEO_NV12_U8`).
    pub fn standalone_ar_audio_output(&self) -> Option<&OutputBinding> {
        if self.kind.is_diffusion()
            || self
                .outputs
                .iter()
                .any(|output| output.kind == OutputKind::VideoNv12U8)
        {
            return None;
        }
        self.outputs
            .iter()
            .find(|output| output.kind == OutputKind::AudioPcmF32)
    }

    /// Whether this non-diffusion graph declares a standalone `AUDIO_PCM_F32` output
    /// (not co-emitted alongside `VIDEO_NV12_U8`).
    pub fn has_standalone_ar_audio_output(&self) -> bool {
        self.standalone_ar_audio_output().is_some()
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ToolParser {
    pub kind: ToolParserKind,
    pub wrapping_newlines: u32,
    pub tag_separator: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub open: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub close: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub args_marker: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub call_id_marker: String,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ReasoningParser {
    pub kind: ReasoningParserKind,
    pub open: String,
    pub close: String,
    pub wrapping_newlines: u32,
    pub terminal_markers: Vec<String>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct PrefixBoundary {
    pub roles: Vec<String>,
    pub append_role: Option<String>,
    pub continue_final_message: bool,
    pub minimum_messages: usize,
    pub required_start: String,
    pub required_end: String,
    pub required_marker: String,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct FrontendContract {
    pub tools: Option<ToolParser>,
    pub reasoning: Option<ReasoningParser>,
    pub image_preparation: Option<ImagePreparationKind>,
    pub image_layout: Option<ImageLayoutKind>,
    pub rejected_tokens: Vec<u32>,
    pub position_dimensions: usize,
    pub assistant_marker: String,
    pub message_end_markers: Vec<String>,
    pub prefix_boundary: Option<PrefixBoundary>,
    pub image_tokens: Option<ImageTokenLayout>,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub speech: Option<SpeechFrontendContract>,
}

/// Speech frontend metadata declaring supported languages and style instructions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct SpeechFrontendContract {
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub languages: Vec<String>,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub default_language: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub supports_instructions: bool,
}

impl SpeechFrontendContract {
    pub fn validate(&self) -> Result<()> {
        let mut seen_languages = std::collections::HashSet::new();
        for language in &self.languages {
            if language.is_empty() || !seen_languages.insert(language.as_str()) {
                return Err("speech frontend languages must be nonempty and unique".into());
            }
        }
        if !self.default_language.is_empty()
            && !seen_languages.contains(self.default_language.as_str())
        {
            return Err("speech frontend default_language must appear in languages".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ImageTokenLayout {
    pub feature_token: u32,
    pub span: Option<ImageSpan>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ImageSpan {
    pub start_token: u32,
    pub end_token: u32,
    pub max_tokens: usize,
    pub interior_tokens: Vec<u32>,
    pub unscoped_tokens: Vec<u32>,
}

impl ImageTokenLayout {
    /// The feature token and every token that the image span writes.
    pub fn token_ids(&self) -> impl Iterator<Item = u32> + '_ {
        let span = self.span.iter().flat_map(|span| {
            [span.start_token, span.end_token]
                .into_iter()
                .chain(span.interior_tokens.iter().copied())
                .chain(span.unscoped_tokens.iter().copied())
        });
        std::iter::once(self.feature_token).chain(span)
    }
}

pub fn canonical_core_parameter(value: f32) -> f32 {
    if value == 0. { 0. } else { value }
}

pub fn narrow_core_parameter(value: f64) -> Option<f32> {
    if !value.is_finite() || value.abs() > f32::MAX as f64 {
        return None;
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() || (value != 0. && narrowed == 0.) {
        return None;
    }
    Some(canonical_core_parameter(narrowed))
}

impl CoreParameter {
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty()
            || !self.default_value.is_finite()
            || self.range.is_some_and(|range| {
                !range.min.is_finite()
                    || !range.max.is_finite()
                    || range.min > range.max
                    || !(range.min..=range.max).contains(&self.default_value)
            })
        {
            return Err("invalid core-parameter declaration".into());
        }
        Ok(())
    }

    pub fn resolve_value(&self, requested: Option<f32>) -> Result<f32> {
        let mut value = requested.unwrap_or(self.default_value);
        if !value.is_finite() {
            return Err("core_parameters values must be finite FP32 numbers".into());
        }
        if let Some(range) = self.range {
            value = value.clamp(range.min, range.max);
        }
        Ok(canonical_core_parameter(value))
    }

    pub fn validate_value(&self, value: f32) -> bool {
        value.is_finite()
            && value.to_bits() == canonical_core_parameter(value).to_bits()
            && self
                .range
                .is_none_or(|range| value >= range.min && value <= range.max)
    }
}

pub fn validate_core_parameter_declarations(parameters: &[CoreParameter]) -> Result<()> {
    let mut names = std::collections::HashSet::new();
    for parameter in parameters {
        parameter.validate()?;
        if !names.insert(parameter.name.as_str()) {
            return Err("duplicate core-parameter declaration".into());
        }
    }
    Ok(())
}

pub fn apply_core_parameter_defaults(
    parameters: &mut [CoreParameter],
    overrides: &crate::model::CoreParameters,
) -> Result<()> {
    let mut updates = Vec::with_capacity(overrides.len());
    for (name, &value) in overrides {
        if name.is_empty() {
            return Err("core parameter names must be nonempty".into());
        }
        let Some(index) = parameters.iter().position(|parameter| parameter.name == *name) else {
            if parameters.is_empty() {
                return Err(format!(
                    "core parameter '{name}' is not declared by this model core (the core declares no core parameters)"
                )
                .into());
            }
            let declared = parameters
                .iter()
                .map(|parameter| parameter.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "core parameter '{name}' is not declared by this model core (declared: {declared})"
            )
            .into());
        };
        if !value.is_finite() {
            return Err(
                format!("core parameter '{name}' default must be a finite FP32 number").into(),
            );
        }
        let value = canonical_core_parameter(value);
        if let Some(range) = parameters[index].range
            && !(range.min..=range.max).contains(&value)
        {
            return Err(format!(
                "core parameter '{name}' default {value} is outside declared range [{}, {}]",
                canonical_core_parameter(range.min),
                canonical_core_parameter(range.max),
            )
            .into());
        }
        updates.push((index, value));
    }
    for (index, value) in updates {
        parameters[index].default_value = value;
    }
    Ok(())
}

pub fn validate_resolved_core_parameters(
    parameters: &[CoreParameter],
    values: &crate::model::CoreParameters,
) -> Result<()> {
    if values.len() != parameters.len()
        || parameters.iter().any(|parameter| {
            values
                .get(&parameter.name)
                .is_none_or(|&value| !parameter.validate_value(value))
        })
    {
        return Err("core_parameters does not match the model core's resolved parameters".into());
    }
    Ok(())
}

impl PreparedContract {
    pub fn has_text(&self) -> bool {
        self.graphs.iter().any(|graph| graph.kind.is_text_forward())
    }

    pub fn has_diffusion(&self) -> bool {
        self.graphs.iter().any(|graph| graph.kind.is_diffusion())
    }

    pub fn is_diffusion(&self) -> bool {
        self.has_diffusion()
    }

    pub fn is_diffusion_only(&self) -> bool {
        self.has_diffusion() && !self.has_text()
    }

    pub fn is_omni(&self) -> bool {
        self.has_text() && self.has_diffusion()
    }

    /// True when the core emits text tokens (either via legacy implicit outputs or explicit `TEXT_TOKENS`).
    pub fn has_text_output(&self) -> bool {
        if !self.has_text() {
            return false;
        }
        let any_explicit = self.graphs.iter().any(|g| !g.outputs.is_empty());
        if !any_explicit {
            return self.vocabulary > 0;
        }
        self.graphs
            .iter()
            .any(|g| g.outputs.iter().any(|o| o.kind == OutputKind::TextTokens))
    }

    pub fn graph(&self, name: &str) -> Result<&GraphContract> {
        self.graphs
            .iter()
            .find(|g| g.graph == name)
            .ok_or_else(|| format!("graph {name} has no semantic contract").into())
    }

    pub fn core_parameter(&self, name: &str) -> Option<&CoreParameter> {
        self.core_parameters
            .iter()
            .find(|parameter| parameter.name == name)
    }

    pub fn resolve_core_parameters(
        &self,
        requested: &crate::model::CoreParameters,
    ) -> Result<crate::model::CoreParameters> {
        if requested
            .keys()
            .any(|name| self.core_parameter(name).is_none())
        {
            return Err(
                "core_parameters contains a parameter not declared by the model core".into(),
            );
        }
        let mut resolved = crate::model::CoreParameters::new();
        for parameter in &self.core_parameters {
            let value = parameter.resolve_value(requested.get(&parameter.name).copied())?;
            resolved.insert(parameter.name.clone(), value);
        }
        Ok(resolved)
    }

    pub fn validate_core_parameters(&self, values: &crate::model::CoreParameters) -> Result<()> {
        validate_resolved_core_parameters(&self.core_parameters, values)
    }

    pub fn validate(&self, manifest: &ExecutionManifest) -> Result<()> {
        if !(1..=3).contains(&self.version) {
            return Err("unsupported prepared model contract version; re-export the model core".into());
        }
        let has_text = self.has_text();
        let has_diffusion = self.has_diffusion();
        let diffusion_only = has_diffusion && !has_text;
        if has_diffusion {
            let Some(bounds) = &self.iteration_bounds else {
                return Err("diffusion model contract requires iteration_bounds".into());
            };
            bounds.validate()?;
        } else if self.iteration_bounds.is_some() {
            return Err("iteration_bounds requires at least one diffusion graph".into());
        }
        if ((!diffusion_only) && (self.vocabulary == 0 || self.cache.page_tokens == 0))
            || self.input_vocabulary == 0
            || self.input_vocabulary < self.vocabulary
            || self.input_vocabulary > u32::MAX as usize
            || !matches!(self.frontend.position_dimensions, 0 | 3)
        {
            return Err("invalid prepared model contract vocabulary or geometry".into());
        }
        if self.cache.page_tokens == 0 && !self.cache.page_tables.is_empty() {
            return Err("page-table views require a positive cache page size".into());
        }
        self.vision.validate()?;
        self.audio_input.validate()?;
        validate_core_parameter_declarations(&self.core_parameters)?;
        let mut text_forward_count = 0usize;
        let mut text_parameter_counts: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::new();
        let mut saw_diffusion = false;
        let mut saw_audio_encode = false;
        let mut bound_diffusion_parameters = std::collections::HashSet::new();
        self.frontend.validate_for(!self.has_text_output())?;
        if self.vision.enabled() != self.frontend.image_layout.is_some()
            || self.frontend.image_layout.is_some() != self.frontend.image_preparation.is_some()
        {
            return Err("image processing and prepared vision capacities must agree".into());
        }
        for region in &self.cache.regions {
            region.storage.validate(manifest)?;
            if region.tokens_per_record == 0
                || (matches!(
                    region.kind,
                    HistoryKind::PagedKeyValue | HistoryKind::PagedLatent
                ) && (self.cache.page_tokens == 0
                    || !self
                        .cache
                        .page_tokens
                        .is_multiple_of(region.tokens_per_record)
                    || region.window_tokens != 0))
                || (region.kind == HistoryKind::SlidingWindow && region.window_tokens == 0)
            {
                return Err("invalid attention history storage geometry".into());
            }
        }
        if self.vision.enabled() != self.frontend.image_tokens.is_some()
            || self.frontend.image_tokens.as_ref().is_some_and(|layout| {
                layout.feature_token as usize >= self.input_vocabulary
                    || layout.span.as_ref().is_some_and(|span| {
                        span.max_tokens == 0
                            || span.start_token == span.end_token
                            || [span.start_token, span.end_token]
                                .iter()
                                .chain(&span.interior_tokens)
                                .chain(&span.unscoped_tokens)
                                .any(|id| *id as usize >= self.input_vocabulary)
                    })
            })
        {
            return Err("invalid prepared image-token layout".into());
        }
        let mut views = std::collections::HashSet::new();
        for view in &self.cache.page_tables {
            if !views.insert(&view.buffer) {
                return Err("duplicate page-table view".into());
            }
        }
        let protected: std::collections::HashSet<_> = manifest.tuning_graphs.iter()
            .flat_map(|graph| graph.outputs.iter().chain(std::iter::once(&graph.status_buffer)))
            .collect();
        for name in &protected {
            manifest.buffer(name)?;
            if self.cache.regions.iter().any(|region| &region.storage.buffer == *name)
                || self.cache.page_tables.iter().any(|view| &view.buffer == *name)
                || self.graphs.iter().any(|graph| {
                    graph.inputs.iter().any(|input| &input.buffer == *name)
                        || graph.outputs.iter().any(|output| &output.buffer == *name)
                        || graph.state.iter().any(|state| &state.view.buffer == *name)
                        || graph.pending_token.as_ref().is_some_and(|view| &view.buffer == *name)
                        || graph.draft_cursor.as_ref().is_some_and(|cursor| &cursor.state.buffer == *name)
                }) {
                return Err("startup tuning storage overlaps request inputs or state".into());
            }
        }
        let mut names = std::collections::HashSet::new();
        for graph in &self.graphs {
            if !names.insert(&graph.graph) || graph.state_rows_per_request == 0 {
                return Err(
                    "duplicate graph contract or invalid continuation-row requirement".into(),
                );
            }
        }
        let mut default_variant_kinds = std::collections::HashSet::new();
        for descriptor in &manifest.graphs {
            let graph = self.graph(&descriptor.name)?;
            if graph.kind != descriptor.kind.try_into()? {
                return Err("semantic graph operation differs from its execution catalog".into());
            }
            let semantic: std::collections::BTreeMap<_, _> = graph.tuned_bindings.iter()
                .map(|binding| (&binding.buffer, &binding.tuning_graph)).collect();
            let physical: std::collections::BTreeMap<_, _> = descriptor.tuned_bindings.iter()
                .map(|binding| (&binding.buffer, &binding.tuning_graph)).collect();
            if semantic.len() != graph.tuned_bindings.len()
                || physical.len() != descriptor.tuned_bindings.len() || semantic != physical {
                return Err("semantic tuned bindings differ from the execution catalog".into());
            }
            let mut seen_outputs = std::collections::HashSet::new();
            let mut bulk_outputs = std::collections::HashSet::new();
            for output in &graph.outputs {
                if output.buffer.is_empty() || !seen_outputs.insert(output.buffer.as_str()) {
                    return Err("graph outputs must have unique non-empty buffer names".into());
                }
                let has_readback = descriptor
                    .output_bindings
                    .iter()
                    .any(|binding| binding.buffer_name == output.buffer);
                if output.kind.uses_frame_telemetry() {
                    if has_readback {
                        return Err(
                            "frame-telemetry outputs must not declare graph output_bindings".into(),
                        );
                    }
                    if output.rate_hz != 0 || output.default_variant {
                        return Err(
                            "frame-telemetry outputs must have rate_hz == 0 and default_variant == false"
                                .into(),
                        );
                    }
                    match output.kind {
                        OutputKind::TextTokens => {
                            if output.buffer != "completion_records" || self.vocabulary == 0 {
                                return Err(
                                    "TEXT_TOKENS output requires completion_records and positive vocabulary"
                                        .into(),
                                );
                            }
                            let buffer = manifest.buffer(&output.buffer)?;
                            let expected_shape = [
                                2,
                                manifest.request_capacity(),
                                manifest.completion_fields(),
                            ];
                            if buffer.dtype != Dtype::Int64
                                || buffer.shape != expected_shape
                                || buffer.nbytes != 2 * manifest.completion_bytes()
                            {
                                return Err(
                                    "TEXT_TOKENS completion_records buffer violates canonical layout"
                                        .into(),
                                );
                            }
                        }
                        OutputKind::Logprobs => {
                            if output.buffer != "completion_logprobs"
                                || manifest.max_top_logprobs()? == 0
                            {
                                return Err(
                                    "LOGPROBS output requires completion_logprobs with positive max_top_logprobs"
                                        .into(),
                                );
                            }
                        }
                        OutputKind::PromptLogprobs => {
                            if output.buffer != "prompt_logprobs"
                                || manifest.prompt_logprob_capacity()? == 0
                            {
                                return Err(
                                    "PROMPT_LOGPROBS output requires prompt_logprobs with positive prompt_logprob_capacity"
                                        .into(),
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
                    if !has_readback {
                        return Err(
                            "semantic output must have one graph output readback binding".into(),
                        );
                    }
                    bulk_outputs.insert(output.buffer.as_str());
                    let buffer = manifest.buffer(&output.buffer)?;
                    output.kind.validate_buffer_layout(
                        descriptor.batch_capacity,
                        buffer.dtype,
                        &buffer.shape,
                        buffer.nbytes,
                        output.rate_hz,
                    )?;
                    if output.default_variant && !default_variant_kinds.insert(output.kind) {
                        return Err(
                            "at most one default_variant output is allowed per OutputKind".into(),
                        );
                    }
                }
            }
            if bulk_outputs.len() != descriptor.output_bindings.len() {
                return Err("graph output readback bindings must match semantic outputs".into());
            }
            let targets: Vec<_> = graph.inputs.iter().filter(|b| b.source == ValueSource::PromptTargetToken).collect();
            if (descriptor.kind == GraphKind::ScoredPrefill && (targets.len() != 1
                || targets[0].indexing != InputIndexing::PackedToken || targets[0].value_offset != 0
                || targets[0].padding != -1 || targets[0].buffer != "prompt_target_tokens"))
                || (descriptor.kind != GraphKind::ScoredPrefill && !targets.is_empty()) {
                return Err("prompt targets belong only to scored prefill graphs".into());
            }
            let la_tokens: Vec<_> = graph.inputs.iter().filter(|b| b.source == ValueSource::PromptLookaheadToken).collect();
            let la_lengths: Vec<_> = graph.inputs.iter().filter(|b| b.source == ValueSource::PromptLookaheadLength).collect();
            if !la_tokens.is_empty() || !la_lengths.is_empty() {
                if !matches!(
                    descriptor.kind,
                    GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill | GraphKind::Mixed
                ) {
                    return Err("prompt lookahead inputs belong only to prefill-capable graphs".into());
                }
                if la_tokens.len() != 1
                    || la_lengths.len() != 1
                    || la_tokens[0].buffer != "lookahead_token_ids"
                    || la_tokens[0].indexing != InputIndexing::PackedToken
                    || la_tokens[0].value_offset != 0
                    || la_tokens[0].padding != 0
                    || la_lengths[0].buffer != "lookahead_query_lengths"
                    || la_lengths[0].indexing != InputIndexing::SubmissionRow
                    || la_lengths[0].value_offset != 0
                    || la_lengths[0].padding != 0
                    || manifest.buffer(&la_lengths[0].buffer)?.dtype != crate::execution::Dtype::Int32
                {
                    return Err("prompt lookahead requires paired packed lookahead_token_ids and int32 submission-row lookahead_query_lengths bindings".into());
                }
            }
            let text_forward = descriptor.kind.is_text_forward();
            let is_diffusion_graph = descriptor.kind.is_diffusion();
            let is_audio_encode = descriptor.kind == GraphKind::AudioEncode;
            if text_forward {
                text_forward_count += 1;
            }
            saw_diffusion |= is_diffusion_graph;
            saw_audio_encode |= is_audio_encode;
            if is_audio_encode {
                if !self.audio_input.enabled() {
                    return Err("audio_encode graph requires enabled audio_input capacity".into());
                }
                let has_tensor = graph.inputs.iter().any(|i| i.source == ValueSource::AudioTensor);
                let has_length = graph.inputs.iter().any(|i| i.source == ValueSource::AudioLength);
                let has_slot = graph.inputs.iter().any(|i| i.source == ValueSource::AudioFeatureSlot);
                if !has_tensor || !has_length || !has_slot {
                    return Err(
                        "audio_encode graph requires AUDIO_TENSOR, AUDIO_LENGTH, and AUDIO_FEATURE_SLOT inputs"
                            .into(),
                    );
                }
            }
            let mut graph_parameters = std::collections::HashSet::new();
            let mut destinations = std::collections::HashSet::new();
            for input in &graph.inputs {
                if !destinations.insert(&input.buffer)
                    || !descriptor
                        .input_bindings
                        .iter()
                        .any(|b| b.buffer_name == input.buffer)
                {
                    return Err("semantic input must have one graph transport binding".into());
                }
                if matches!(
                    input.source,
                    ValueSource::DiffusionStepIndex
                        | ValueSource::DiffusionStepCount
                        | ValueSource::ImageWidth
                        | ValueSource::ImageHeight
                        | ValueSource::VideoFrames
                ) && !is_diffusion_graph
                {
                    return Err("diffusion value sources belong only to diffusion graphs".into());
                }
                if matches!(input.source, ValueSource::AudioTensor | ValueSource::AudioLength)
                    && !is_audio_encode
                {
                    return Err("audio_tensor and audio_length belong only to audio_encode graphs".into());
                }
                if input.source == ValueSource::AudioFeatureSlot
                    && !is_audio_encode
                    && !descriptor.kind.is_prefill()
                    && descriptor.kind != GraphKind::Mixed
                {
                    return Err("audio_feature_slot belongs only to audio_encode or prefill graphs".into());
                }
                if input.source == ValueSource::LanguageIndex {
                    if !text_forward
                        && !matches!(descriptor.kind, GraphKind::Init | GraphKind::Restore)
                    {
                        return Err("language_index belongs only to autoregressive graphs".into());
                    }
                    if !self
                        .frontend
                        .speech
                        .as_ref()
                        .is_some_and(|speech| !speech.languages.is_empty())
                    {
                        return Err(
                            "language_index requires non-empty frontend.speech.languages".into(),
                        );
                    }
                }
                let buffer = manifest.buffer(&input.buffer)?;
                let mut stride = 1;
                if buffer
                    .shape
                    .iter()
                    .zip(&buffer.strides)
                    .rev()
                    .any(|(size, actual)| {
                        let mismatch = *actual != stride;
                        stride = stride.saturating_mul(*size);
                        mismatch
                    })
                {
                    return Err("host input bindings require contiguous prepared storage".into());
                }
                let core_parameter = input.source == ValueSource::CoreParameter;
                if core_parameter == input.parameter.is_empty() {
                    return Err("invalid core-parameter graph binding".into());
                }
                if core_parameter {
                    if !text_forward && !is_diffusion_graph {
                        return Err(
                            "core-parameter bindings belong only to text forward graphs or diffusion graphs"
                                .into(),
                        );
                    }
                    if self.core_parameter(&input.parameter).is_none()
                        || buffer.dtype != crate::execution::Dtype::Float32
                        || buffer.shape.is_empty()
                        || buffer.shape[0] < manifest.request_capacity()
                        || buffer.shape[1..].iter().any(|&extent| extent != 1)
                        || !matches!(
                            input.indexing,
                            InputIndexing::SubmissionRow
                                | InputIndexing::RequestRow
                                | InputIndexing::ActiveRow
                        )
                        || input.value_offset != 0
                        || input.padding != 0
                        || !input.tensor.is_empty()
                    {
                        return Err("invalid core-parameter graph binding".into());
                    }
                    graph_parameters.insert(input.parameter.as_str());
                    if is_diffusion_graph {
                        bound_diffusion_parameters.insert(input.parameter.as_str());
                    }
                }
            }
            if text_forward {
                for name in &graph_parameters {
                    *text_parameter_counts.entry(*name).or_insert(0) += 1;
                }
            }
            let prefix: Vec<_> = graph.inputs.iter().filter(|input| input.source == ValueSource::SpeculativePrefixLimit).collect();
            let query: Vec<_> = graph.inputs.iter().filter(|input| input.source == ValueSource::QueryLength).collect();
            if descriptor.kind == GraphKind::Speculative {
                let binding = match (prefix.as_slice(), query.as_slice()) {
                    ([binding], []) | ([], [binding]) => binding,
                    _ => return Err("speculative operation requires exact query lengths or prefix ceilings exclusively".into()),
                };
                if binding.indexing != InputIndexing::SubmissionRow
                    || binding.value_offset != 0 || binding.padding != 0
                    || manifest.buffer(&binding.buffer)?.dtype != crate::execution::Dtype::Int32 {
                    return Err("speculative lengths require one int32 submission-row binding".into());
                }
                if !prefix.is_empty() && descriptor.draft_tokens > 0
                    && descriptor.confidence_width != descriptor.draft_tokens {
                    return Err("device prefix allocation requires declared proposal confidence output".into());
                }
            } else if !prefix.is_empty() {
                return Err("speculative prefix ceilings require a speculative operation".into());
            }
            for access in &graph.state {
                access.view.validate(manifest)?;
            }
            if graph.inputs.iter().any(|b| {
                matches!(
                    b.source,
                    ValueSource::CopyTokenIds
                        | ValueSource::CopyTokenCount
                        | ValueSource::CopyConsumedTokens
                        | ValueSource::CopyGeneration
                        | ValueSource::CopyGrammarMask
                        | ValueSource::CopyGrammarCount
                ) && !matches!(descriptor.kind, GraphKind::Speculative | GraphKind::Mixed)
            }) {
                return Err("copy proposals require a verification operation".into());
            }
            if let Some(cursor) = &graph.draft_cursor {
                cursor.state.validate(manifest)?;
                if !graph.state.iter().any(|access| {
                    access.access != StateAccessKind::Read && access.view.contains(&cursor.state)
                }) {
                    return Err("history cursor requires a declared graph state update".into());
                }
            }
            if let Some(pending) = &graph.pending_token {
                pending.validate(manifest)?;
                if !graph
                    .state
                    .iter()
                    .any(|s| s.view.contains(pending) && s.access != StateAccessKind::Write)
                {
                    return Err("pending token requires a declared device-state read".into());
                }
            }
            if let Some(pending) = &graph.pending_token {
                for operation in [
                    GraphOperation::Init,
                    GraphOperation::Restore,
                    GraphOperation::Prefill,
                    GraphOperation::TerminalPrefill,
                    GraphOperation::ScoredPrefill,
                    GraphOperation::Resume,
                    GraphOperation::Decode,
                    GraphOperation::Speculative,
                    GraphOperation::Mixed,
                ] {
                    let mut producers = self
                        .graphs
                        .iter()
                        .filter(|producer| producer.kind == operation)
                        .peekable();
                    let required = matches!(operation, GraphOperation::Init | GraphOperation::Restore | GraphOperation::Prefill);
                    if (required && producers.peek().is_none()) || producers.any(|producer| {
                            !producer.state.iter().any(|s| {
                                s.access != StateAccessKind::Read && s.view.contains(pending)
                            })
                        })
                    {
                        return Err(
                            "device pending-token input lacks an admission or sampling producer"
                                .into(),
                        );
                    }
                }
            }
            if matches!(
                descriptor.kind,
                GraphKind::Decode
                    | GraphKind::Speculative
                    | GraphKind::Mixed
            ) && !graph.inputs.iter().any(|b| {
                matches!(
                    b.source,
                    ValueSource::PendingToken | ValueSource::PromptAndPendingToken
                )
            }) && graph.pending_token.is_none()
            {
                return Err("decode graph must declare its pending token source".into());
            }
        }
        if self.audio_input.enabled() && !saw_audio_encode {
            return Err("enabled audio_input capacity requires an audio_encode graph".into());
        }
        if !self.core_parameters.is_empty() {
            if diffusion_only {
                if !saw_diffusion || bound_diffusion_parameters.len() != self.core_parameters.len() {
                    return Err(
                        "every declared core parameter must be bound by at least one selected diffusion graph"
                            .into(),
                    );
                }
            } else if !has_diffusion {
                if text_forward_count == 0 {
                    return Err(
                        "declared core parameters require at least one selected text forward graph"
                            .into(),
                    );
                }
                if self.core_parameters.iter().any(|parameter| {
                    text_parameter_counts
                        .get(parameter.name.as_str())
                        .copied()
                        .unwrap_or(0)
                        != text_forward_count
                }) {
                    return Err(
                        "every selected text forward graph must bind every declared core parameter"
                            .into(),
                    );
                }
            } else {
                for parameter in &self.core_parameters {
                    let count = text_parameter_counts
                        .get(parameter.name.as_str())
                        .copied()
                        .unwrap_or(0);
                    let bound_all_text = text_forward_count > 0 && count == text_forward_count;
                    if count > 0 && !bound_all_text {
                        return Err(
                            "every selected text forward graph must bind each text core parameter"
                                .into(),
                        );
                    }
                    let bound_diffusion =
                        saw_diffusion && bound_diffusion_parameters.contains(parameter.name.as_str());
                    if !bound_all_text && !bound_diffusion {
                        return Err(
                            "every declared core parameter must be bound by all text forward graphs or at least one diffusion graph"
                                .into(),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

impl StateView {
    fn contains(&self, other: &Self) -> bool {
        self.buffer == other.buffer
            && self.stride == other.stride
            && self.offset <= other.offset
            && self
                .offset
                .checked_add(self.nbytes)
                .zip(other.offset.checked_add(other.nbytes))
                .is_some_and(|(outer, inner)| inner <= outer)
    }

    fn validate(&self, manifest: &ExecutionManifest) -> Result<()> {
        let buffer = manifest.buffer(&self.buffer)?;
        if !self.fits_storage(buffer) {
            return Err("persistent state view exceeds its prepared storage".into());
        }
        Ok(())
    }

    fn fits_storage(&self, buffer: &BufferDescriptor) -> bool {
        self.nbytes != 0
            && !buffer.shape.is_empty()
            && buffer
                .strides
                .first()
                .and_then(|stride| stride.checked_mul(buffer.dtype.size()))
                == Some(self.stride)
            && self
                .offset
                .checked_add(self.nbytes)
                .is_some_and(|end| end <= self.stride)
            && buffer.shape[0]
                .checked_mul(self.stride)
                .is_some_and(|end| end <= buffer.nbytes)
    }
}

fn valid_delimiters(open: &str, close: &str, fixed: Option<(&str, &str)>) -> bool {
    match fixed {
        Some((expected_open, expected_close)) => open == expected_open && close == expected_close,
        None => !open.is_empty() && !close.is_empty() && open != close,
    }
}

impl FrontendContract {
    #[cfg(test)]
    fn validate(&self) -> Result<()> {
        self.validate_for(false)
    }

    fn validate_for(&self, allow_empty_assistant_marker: bool) -> Result<()> {
        if (!allow_empty_assistant_marker && self.assistant_marker.is_empty())
            || self.message_end_markers.iter().any(String::is_empty)
        {
            return Err("assistant envelope requires nonempty delimiters".into());
        }
        if let Some(speech) = &self.speech {
            speech.validate()?;
        }
        if let Some(tool) = &self.tools {
            let delimiters_ok = match tool.kind {
                ToolParserKind::TaggedJson => {
                    valid_delimiters(&tool.open, &tool.close, None)
                        && tool.args_marker.is_empty()
                        && tool.call_id_marker.is_empty()
                }
                ToolParserKind::DelimitedArgsJson => {
                    !tool.open.is_empty()
                        && tool.close.is_empty()
                        && !tool.args_marker.is_empty()
                        && tool.open != tool.args_marker
                        && (tool.call_id_marker.is_empty()
                            || (tool.call_id_marker != tool.open
                                && tool.call_id_marker != tool.args_marker))
                }
                _ => {
                    valid_delimiters(&tool.open, &tool.close, Some(("", "")))
                        && tool.args_marker.is_empty()
                        && tool.call_id_marker.is_empty()
                }
            };
            if !delimiters_ok
                || tool.wrapping_newlines > 1
                || (tool.kind != ToolParserKind::QwenCoder && tool.wrapping_newlines != 0)
                || (tool.kind != ToolParserKind::Dsml && !tool.tag_separator.is_empty())
                || !matches!(tool.tag_separator.as_str(), "" | " ")
            {
                return Err("unsupported tool parser syntax parameters".into());
            }
        }
        if self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::Atem)
            != self.reasoning.as_ref().is_some_and(|r| r.kind == ReasoningParserKind::RecipientHeaders)
        {
            return Err("ATEM recipient framing requires recipient-header reasoning syntax".into());
        }
        if self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::TmlJson)
            != self.reasoning.as_ref().is_some_and(|r| r.kind == ReasoningParserKind::ContentHeaders)
        {
            return Err("TML JSON framing requires content-header reasoning syntax".into());
        }
        if self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::Xtml)
            != self.reasoning.as_ref().is_some_and(|r| r.kind == ReasoningParserKind::XtmlThink)
        {
            return Err("XTML framing requires XTML think reasoning syntax".into());
        }
        if let Some(reasoning) = &self.reasoning {
            let mut dsml = false;
            let tool_open = match self.tools.as_ref() {
                Some(tool) => match tool.kind {
                    ToolParserKind::Dsml => {
                        dsml = true;
                        if reasoning.kind != ReasoningParserKind::ThinkTags {
                            return Err("DSML tool syntax supports only think-tag reasoning".into());
                        }
                        None
                    }
                    ToolParserKind::DelimitedArgsJson => {
                        if reasoning.kind != ReasoningParserKind::ThinkTags {
                            return Err(
                                "delimited-args tool syntax supports only think-tag reasoning"
                                    .into(),
                            );
                        }
                        let markers = [
                            tool.open.as_str(),
                            tool.args_marker.as_str(),
                            tool.call_id_marker.as_str(),
                        ];
                        if markers
                            .iter()
                            .filter(|marker| !marker.is_empty())
                            .any(|&marker| marker == reasoning.open || marker == reasoning.close)
                        {
                            return Err(
                                "reasoning delimiters must be distinct from delimited-args tool markers"
                                    .into(),
                            );
                        }
                        Some(tool.open.as_str())
                    }
                    ToolParserKind::QwenCoder | ToolParserKind::GlmArgumentTags => {
                        Some("<tool_call>")
                    }
                    ToolParserKind::GemmaCall => Some("<|tool_call>"),
                    ToolParserKind::TaggedJson => Some(tool.open.as_str()),
                    _ => None,
                },
                None => None,
            };
            let fixed = match reasoning.kind {
                ReasoningParserKind::ThinkTags => dsml.then_some(("<think>", "</think>")),
                ReasoningParserKind::XtmlThink => Some(("<|open|>think<|sep|>", "<|close|>think<|sep|>")),
                ReasoningParserKind::MmThink => Some(("<mm:think>", "</mm:think>")),
                ReasoningParserKind::ChannelThought => Some(("<|channel>thought", "<channel|>")),
                ReasoningParserKind::RecipientHeaders => Some(("<|start|>assistant to=self<|message|>", "<|eom|>")),
                ReasoningParserKind::ContentHeaders => Some(("<|content_thinking|>", "<|end_message|>")),
            };
            if !valid_delimiters(&reasoning.open, &reasoning.close, fixed)
                || (matches!(
                    reasoning.kind,
                    ReasoningParserKind::XtmlThink
                        | ReasoningParserKind::RecipientHeaders
                        | ReasoningParserKind::ContentHeaders
                ) && (reasoning.wrapping_newlines != 0 || !reasoning.terminal_markers.is_empty()))
                || reasoning.wrapping_newlines > 1
                || reasoning
                    .terminal_markers
                    .iter()
                    .any(|marker| Some(marker.as_str()) != tool_open)
            {
                return Err("unsupported think-tag reasoning parameters".into());
            }
        }
        if self.prefix_boundary.as_ref().is_some_and(|p| {
            p.roles.is_empty()
                || p.roles.iter().any(String::is_empty)
                || p.append_role.as_ref().is_some_and(String::is_empty)
        }) {
            return Err("prefix boundary requires nonempty message roles".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_contract_versions_validate_declared_state_storage() {
        let config = crate::model::tests::config();
        let manifest = crate::model::testing::manifest(&config);
        for version in [1, 2, 3] {
            let mut contract = config.contract.clone();
            contract.version = version;
            contract.validate(&manifest).unwrap();
            contract.graphs[0].state[0].view.buffer = "missing_state".into();
            assert!(contract.validate(&manifest).is_err());
        }
        for version in [0, 4, u32::MAX] {
            let mut contract = config.contract.clone();
            contract.version = version;
            assert!(contract.validate(&manifest).is_err());
        }
    }

    #[test]
    fn state_view_validation_resolves_buffers_and_preserves_storage_errors() {
        use crate::{Error, ExecutionError, execution::Dtype};
        let view = StateView { buffer: "state".into(), offset: 4, stride: 16, nbytes: 12 };
        let buffer = BufferDescriptor {
            name: "state".into(), address: 4096, nbytes: 32,
            dtype: Dtype::Int32, shape: vec![2], strides: vec![4],
        };
        let mut manifest = ExecutionManifest {
            engram: None, grammar_delivery: None, collectives: None, async_transfers: None, cache: None, shared_host_kv: None, copy_gate: None, offload: None,
            abi_version: crate::execution::ABI_VERSION, context: 0, device: 0,
            completion_token_capacity: 8,
            max_active: 1, input_frame_bytes: 8,
            buffers: vec![BufferDescriptor {
                name: "other".into(), shape: vec![], ..buffer.clone()
            }, buffer],
            async_transfer_channels: 0,
            queued_upload_module: None,
            graphs: vec![], peer_copy_graphs: vec![], tuning_graphs: vec![], persistent_workers: vec![], video_outputs: vec![], audio_output_graphs: vec![],
        };
        view.validate(&manifest).unwrap();
        let mut missing = view.clone();
        missing.buffer = "missing".into();
        missing.nbytes = 0;
        let error = missing.validate(&manifest).unwrap_err();
        assert!(matches!(&error, Error::Execution(ExecutionError::Manifest(_))));
        assert_eq!(error.to_string(), "unknown buffer \"missing\"");

        type Invalid = (&'static str, fn(&mut StateView, &mut BufferDescriptor));
        let cases: [Invalid; 9] = [
            ("zero extent", |v, _| v.nbytes = 0),
            ("empty shape", |_, b| b.shape.clear()),
            ("missing element stride", |_, b| b.strides.clear()),
            ("mismatched byte stride", |_, b| b.strides[0] = 5),
            ("element stride overflow", |_, b| b.strides[0] = usize::MAX),
            ("view extent overflow", |v, _| v.offset = usize::MAX),
            ("view extends past its row", |v, _| v.offset = 5),
            ("row extent overflow", |_, b| b.shape[0] = usize::MAX),
            ("rows extend past storage", |_, b| b.nbytes = 31),
        ];
        for (name, invalidate) in cases {
            let mut invalid_view = view.clone();
            let saved = manifest.buffers[1].clone();
            invalidate(&mut invalid_view, &mut manifest.buffers[1]);
            let error = invalid_view.validate(&manifest).unwrap_err();
            assert!(matches!(&error, Error::Execution(ExecutionError::State(_))), "{name}");
            assert_eq!(error.to_string(), "persistent state view exceeds its prepared storage", "{name}");
            manifest.buffers[1] = saved;
        }
        let exact = StateView {
            buffer: "state".into(), offset: usize::MAX - 1, stride: usize::MAX, nbytes: 1,
        };
        manifest.buffers[1].dtype = Dtype::Uint8;
        manifest.buffers[1].shape = vec![1];
        manifest.buffers[1].strides = vec![usize::MAX];
        manifest.buffers[1].nbytes = usize::MAX;
        exact.validate(&manifest).unwrap();
    }

    #[test]
    fn recipient_syntax_requires_matching_typed_parsers_and_known_identifiers() {
        assert_eq!(ToolParserKind::try_from(7).unwrap(), ToolParserKind::Atem);
        assert_eq!(ToolParserKind::try_from(10).unwrap(), ToolParserKind::DelimitedArgsJson);
        assert_eq!(ImagePreparationKind::try_from(12).unwrap(), ImagePreparationKind::MaxSidePatchMerge);
        assert_eq!(ImageLayoutKind::try_from(11).unwrap(), ImageLayoutKind::RowBroken);
        assert_eq!(ReasoningParserKind::try_from(5).unwrap(), ReasoningParserKind::RecipientHeaders);
        for value in [0, 11, 999] { assert!(ToolParserKind::try_from(value).is_err()); }
        for value in [0, 7, 999] { assert!(ReasoningParserKind::try_from(value).is_err()); }
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {kind: ToolParserKind::Atem, wrapping_newlines: 0, tag_separator: String::new(), open: String::new(), close: String::new(), args_marker: String::new(), call_id_marker: String::new() });
        assert!(syntax.validate().is_err());
        syntax.reasoning = Some(ReasoningParser {kind: ReasoningParserKind::ThinkTags, open: "<think>".into(), close: "</think>".into(), wrapping_newlines: 0, terminal_markers: vec![]});
        let reasoning = syntax.reasoning.as_mut().unwrap();
        reasoning.kind = ReasoningParserKind::RecipientHeaders;
        reasoning.open = "<|start|>assistant to=self<|message|>".into();
        reasoning.close = "<|eom|>".into();
        reasoning.wrapping_newlines = 0;
        reasoning.terminal_markers.clear();
        syntax.tools.as_mut().unwrap().wrapping_newlines = 0;
        assert!(syntax.validate().is_ok());
    }

    #[test]
    fn content_header_syntax_requires_matching_json_tools_and_delimiters() {
        assert_eq!(ToolParserKind::try_from(8).unwrap(), ToolParserKind::TmlJson);
        assert_eq!(ReasoningParserKind::try_from(6).unwrap(), ReasoningParserKind::ContentHeaders);
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser { kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0, tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        assert!(syntax.validate().is_err());
        syntax.reasoning = Some(ReasoningParser { kind: ReasoningParserKind::ContentHeaders,
            open: "<|content_thinking|>".into(), close: "<|end_message|>".into(),
            wrapping_newlines: 0, terminal_markers: vec![] });
        assert!(syntax.validate().is_ok());
        syntax.reasoning.as_mut().unwrap().close = "</think>".into();
        assert!(syntax.validate().is_err());
        syntax.reasoning.as_mut().unwrap().close = "<|end_message|>".into();
        syntax.tools = None;
        assert!(syntax.validate().is_err());
    }

    #[test]
    #[cfg(any(feature = "frontend", feature = "runtime-core"))]
    fn inkling2_recipe_frontend_declares_valid_content_header_syntax() {
        // tests/recipes/test_inkling2_frontend.py checks that the recipe declares this fixture.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/support/contracts/inkling2_frontend.json");
        let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for (variant, preparation, layout) in [
            ("text", None, None),
            ("vision", Some(ImagePreparationKind::PaddedGrid), Some(ImageLayoutKind::ClassToken)),
        ] {
            let frontend: FrontendContract = serde_json::from_value(fixture[variant].clone()).unwrap();
            frontend.validate().unwrap();
            assert_eq!(frontend.tools.as_ref().unwrap().kind, ToolParserKind::TmlJson);
            assert_eq!(frontend.reasoning.as_ref().unwrap().kind, ReasoningParserKind::ContentHeaders);
            assert_eq!((frontend.image_preparation, frontend.image_layout), (preparation, layout));
            assert_eq!(frontend.image_tokens.is_some(), layout.is_some());
        }
    }

    #[test]
    fn startup_tuning_bindings_match_transport_and_exclude_request_state() {
        use crate::execution::{BufferDescriptor, Dtype, TuningGraphDescriptor};
        let config = crate::model::tests::config();
        let mut contract = config.contract.clone();
        let mut manifest = crate::model::testing::manifest(&config);
        let base = manifest.buffers.iter().map(|buffer| buffer.address + buffer.nbytes).max().unwrap() + 256;
        for (index, name) in ["tuning_winner", "tuning_status"].into_iter().enumerate() {
            manifest.buffers.push(BufferDescriptor {
                name: name.into(), address: (base + 255) / 256 * 256 + index * 256,
                nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1],
            });
        }
        manifest.tuning_graphs.push(TuningGraphDescriptor {
            name: "startup_tune".into(), handle: 99999, outputs: vec!["tuning_winner".into()],
            status_buffer: "tuning_status".into(),
        });
        let binding = TunedBinding { buffer: "tuning_winner".into(), tuning_graph: "startup_tune".into() };
        manifest.graphs[0].tuned_bindings.push(binding.clone());
        let name = manifest.graphs[0].name.clone();
        contract.graphs.iter_mut().find(|graph| graph.graph == name).unwrap().tuned_bindings.push(binding);
        contract.validate(&manifest).unwrap();
        let mut wrong = contract.clone();
        wrong.graphs.iter_mut().find(|graph| graph.graph == name).unwrap().tuned_bindings.clear();
        assert!(wrong.validate(&manifest).unwrap_err().to_string().contains("semantic tuned bindings"));
        let mut wrong = contract.clone();
        let graph = wrong.graphs.iter_mut().find(|graph| graph.graph == name).unwrap();
        graph.tuned_bindings.push(graph.tuned_bindings[0].clone());
        assert!(wrong.validate(&manifest).unwrap_err().to_string().contains("semantic tuned bindings"));
        for protected in [contract.graphs[0].inputs[0].buffer.clone(),
            contract.graphs[0].state[0].view.buffer.clone()] {
            let mut wrong_manifest = manifest.clone();
            wrong_manifest.tuning_graphs[0].status_buffer = protected;
            assert!(contract.validate(&wrong_manifest).unwrap_err().to_string().contains("overlaps request"));
        }
    }

    #[test]
    fn startup_tuning_outputs_cannot_alias_cache_storage() {
        let config = crate::model::tests::config();
        let mut contract = config.contract.clone();
        let mut manifest = crate::model::testing::manifest(&config);
        let storage = contract.graphs[0].state[0].view.clone();
        contract.cache.regions.push(HistoryRegion {
            kind: HistoryKind::RecurrentState, storage: storage.clone(), tokens_per_record: 1, window_tokens: 0, replicated: false,
        });
        manifest.tuning_graphs.push(crate::execution::TuningGraphDescriptor {
            name: "tune".into(), handle: 99999, outputs: vec![storage.buffer], status_buffer: "frame_index".into(),
        });
        assert!(contract.validate(&manifest).unwrap_err().to_string().contains("overlaps request"));
    }

    #[test]
    fn pending_token_admission_writes_are_distinct_from_generation_reads() {
        let mut config = crate::model::tests::config();
        let manifest = crate::model::testing::manifest(&config);
        let pending = config.contract.graphs.iter()
            .find_map(|graph| graph.pending_token.clone()).unwrap();
        for graph in &mut config.contract.graphs {
            if matches!(graph.kind, GraphOperation::Init | GraphOperation::Restore) {
                graph.pending_token = None;
                for state in &mut graph.state {
                    if state.view.contains(&pending) {
                        state.access = StateAccessKind::Write;
                    }
                }
            }
        }
        config.contract.validate(&manifest).unwrap();
        for operation in [GraphOperation::Init, GraphOperation::Restore] {
            let mut invalid = config.contract.clone();
            invalid.graphs.iter_mut().find(|graph| graph.kind == operation)
                .unwrap().pending_token = Some(pending.clone());
            assert!(invalid.validate(&manifest).unwrap_err().to_string()
                .contains("pending token requires a declared device-state read"));

            let mut missing_producer = config.contract.clone();
            missing_producer.graphs.iter_mut().find(|graph| graph.kind == operation)
                .unwrap().state.retain(|state| !state.view.contains(&pending));
            assert!(missing_producer.validate(&manifest).unwrap_err().to_string()
                .contains("device pending-token input lacks an admission or sampling producer"));
        }
        let mut invalid = config.contract.clone();
        for state in &mut invalid.graphs.iter_mut()
            .find(|graph| graph.kind == GraphOperation::Decode).unwrap().state
        {
            if state.view.contains(&pending) {
                state.access = StateAccessKind::Write;
            }
        }
        assert!(invalid.validate(&manifest).unwrap_err().to_string()
            .contains("pending token requires a declared device-state read"));
    }

    #[test]
    fn reasoning_terminal_markers_follow_the_declared_tool_opener() {
        let think = (ReasoningParserKind::ThinkTags, "<think>", "</think>");
        let channel = (ReasoningParserKind::ChannelThought, "<|channel>thought", "<channel|>");
        let bare = (ReasoningParserKind::ChannelThought, "<|channel>", "<channel|>");
        for (tool, (kind, open, close), marker, valid) in [
            (ToolParserKind::QwenCoder, think, "<tool_call>", true),
            (ToolParserKind::GlmArgumentTags, think, "<tool_call>", true),
            (ToolParserKind::GemmaCall, channel, "<|tool_call>", true),
            (ToolParserKind::GemmaCall, think, "<|tool_call>", true),
            (ToolParserKind::GemmaCall, channel, "<tool_call>", false),
            (ToolParserKind::QwenCoder, think, "<|tool_call>", false),
            (ToolParserKind::MiniMaxXml, think, "<tool_call>", false),
            (ToolParserKind::GemmaCall, bare, "<|tool_call>", false),
        ] {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.tools = Some(ToolParser {
                kind: tool,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            syntax.reasoning = Some(ReasoningParser {
                kind,
                open: open.into(),
                close: close.into(),
                wrapping_newlines: 1,
                terminal_markers: vec![marker.into()],
            });
            let result = syntax.validate();
            assert_eq!(result.is_ok(), valid, "{tool:?} {open} {marker} {result:?}");
        }
    }

    #[test]
    fn generic_think_tags_and_tagged_json_validate_custom_delimiters() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::TaggedJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<ctrl3>".into(),
            close: "<ctrl4>".into(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<ctrl1>".into(),
            close: "<ctrl2>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<ctrl3>".into()],
        });
        syntax.validate().unwrap();

        // Terminal marker must match the declared TaggedJson opener.
        let mut bad_marker = syntax.clone();
        bad_marker.reasoning.as_mut().unwrap().terminal_markers = vec!["<tool_call>".into()];
        assert!(bad_marker.validate().is_err());

        // Empty or identical delimiters are rejected for both ThinkTags and TaggedJson.
        for (open, close) in [("", "</t>"), ("<t>", ""), ("<t>", "<t>")] {
            let mut bad_reason = syntax.clone();
            bad_reason.reasoning.as_mut().unwrap().open = open.into();
            bad_reason.reasoning.as_mut().unwrap().close = close.into();
            assert!(bad_reason.validate().is_err());

            let mut bad_tool = syntax.clone();
            bad_tool.tools.as_mut().unwrap().open = open.into();
            bad_tool.tools.as_mut().unwrap().close = close.into();
            bad_tool.reasoning = None;
            assert!(bad_tool.validate().is_err());
        }

        // Fixed-tag tool parsers reject custom open/close strings.
        let mut bad_fixed = syntax.clone();
        bad_fixed.reasoning = None;
        bad_fixed.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<ctrl3>".into(),
            close: "<ctrl4>".into(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        assert!(bad_fixed.validate().is_err());

        // DelimitedArgsJson requires open and args_marker, forbids close, and validates distinctness.
        let mut delimited = syntax.clone();
        delimited.tools = Some(ToolParser {
            kind: ToolParserKind::DelimitedArgsJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "[CALL]".into(),
            close: String::new(),
            args_marker: "[ARGS]".into(),
            call_id_marker: "[ID]".into(),
        });
        delimited.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "[THINK]".into(),
            close: "[/THINK]".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["[CALL]".into()],
        });
        delimited.validate().unwrap();
        let mut delimited_no_id = delimited.clone();
        delimited_no_id.tools.as_mut().unwrap().call_id_marker.clear();
        delimited_no_id.validate().unwrap();
        let mut delimited_with_close = delimited.clone();
        delimited_with_close.tools.as_mut().unwrap().close = "[/CALL]".into();
        assert!(delimited_with_close.validate().is_err());
        let mut delimited_no_args = delimited.clone();
        delimited_no_args.tools.as_mut().unwrap().args_marker.clear();
        assert!(delimited_no_args.validate().is_err());
        let mut delimited_dup = delimited.clone();
        delimited_dup.tools.as_mut().unwrap().call_id_marker = "[ARGS]".into();
        assert!(delimited_dup.validate().is_err());
        let mut delimited_reason_collision = delimited.clone();
        delimited_reason_collision.reasoning.as_mut().unwrap().open = "[CALL]".into();
        assert!(delimited_reason_collision.validate().is_err());

        // Tool-free outputs accept custom ThinkTags delimiters.
        let mut tool_free = syntax.clone();
        tool_free.tools = None;
        tool_free.reasoning.as_mut().unwrap().terminal_markers.clear();
        tool_free.validate().unwrap();

        // DSML accepts fixed <think>/</think> or no reasoning, and rejects custom ThinkTags or other kinds.
        let dsml_tool = ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        };
        let mut dsml_default = syntax.clone();
        dsml_default.tools = Some(dsml_tool.clone());
        dsml_default.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        dsml_default.validate().unwrap();

        let mut dsml_none = dsml_default.clone();
        dsml_none.reasoning = None;
        dsml_none.validate().unwrap();

        let mut dsml_custom = dsml_default.clone();
        dsml_custom.reasoning.as_mut().unwrap().open = "<ctrl1>".into();
        dsml_custom.reasoning.as_mut().unwrap().close = "<ctrl2>".into();
        assert!(dsml_custom.validate().is_err());

        let mut dsml_mm = dsml_default.clone();
        dsml_mm.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::MmThink,
            open: "<mm:think>".into(),
            close: "</mm:think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        assert!(dsml_mm.validate().is_err());

        // XTML and XTML_THINK require each other bidirectionally.
        let xtml_tool = ToolParser {
            kind: ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        };
        let xtml_reason = ReasoningParser {
            kind: ReasoningParserKind::XtmlThink,
            open: "<|open|>think<|sep|>".into(),
            close: "<|close|>think<|sep|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        };
        let mut xtml_valid = syntax.clone();
        xtml_valid.tools = Some(xtml_tool.clone());
        xtml_valid.reasoning = Some(xtml_reason.clone());
        xtml_valid.validate().unwrap();

        let mut xtml_with_think = xtml_valid.clone();
        xtml_with_think.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<ctrl1>".into(),
            close: "<ctrl2>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        assert!(xtml_with_think.validate().is_err());

        let mut xtml_without_reason = xtml_valid.clone();
        xtml_without_reason.reasoning = None;
        assert!(xtml_without_reason.validate().is_err());

        let mut xtml_reason_without_tool = xtml_valid.clone();
        xtml_reason_without_tool.tools = None;
        assert!(xtml_reason_without_tool.validate().is_err());
    }

    #[test]
    fn iteration_bounds_output_ports_and_diffusion_catalog_validation() {
        use crate::execution::{
            BufferDescriptor, Dtype, GraphDescriptor, InputBinding, OutputReadback, SamplingMode,
        };
        use crate::model::{
            CoreCapabilities, Modality, ModelConfig, SamplingParameters, SamplingRanges,
        };
        use crate::scheduler::SchedulerLimits;

        let valid_bounds = IterationBounds {
            default_steps: 28,
            min_steps: 4,
            max_steps: 50,
        };
        valid_bounds.validate().unwrap();

        for bad in [
            IterationBounds { min_steps: 0, ..valid_bounds },
            IterationBounds { default_steps: 2, ..valid_bounds },
            IterationBounds { default_steps: 51, ..valid_bounds },
        ] {
            assert!(bad.validate().is_err());
        }

        // Canonical OutputKind layout validation across all five variants.
        OutputKind::ImageRgbU8
            .validate_buffer_layout(1, Dtype::Uint8, &[1, 64, 128, 3], 64 * 128 * 3, 0)
            .unwrap();
        OutputKind::ImageRgbaU8
            .validate_buffer_layout(1, Dtype::Uint8, &[1, 64, 128, 4], 64 * 128 * 4, 0)
            .unwrap();
        OutputKind::ImagePreviewRgbU8
            .validate_buffer_layout(2, Dtype::Uint8, &[2, 32, 64, 3], 2 * 32 * 64 * 3, 0)
            .unwrap();
        OutputKind::VideoRgbU8
            .validate_buffer_layout(1, Dtype::Uint8, &[1, 8, 64, 64, 3], 8 * 64 * 64 * 3, 24)
            .unwrap();
        OutputKind::AudioPcmF32
            .validate_buffer_layout(1, Dtype::Float32, &[1, 2, 16000], 2 * 16000 * 4, 48000)
            .unwrap();
        assert!(OutputKind::ImageRgbU8
            .validate_buffer_layout(1, Dtype::Uint8, &[1, 64, 128, 3], 64 * 128 * 3, 24)
            .is_err());
        assert!(OutputKind::VideoRgbU8
            .validate_buffer_layout(1, Dtype::Uint8, &[1, 8, 64, 64, 3], 8 * 64 * 64 * 3, 0)
            .is_err());
        assert!(OutputKind::AudioPcmF32
            .validate_buffer_layout(1, Dtype::Uint8, &[1, 2, 16000], 2 * 16000, 48000)
            .is_err());

        // Build a complete zero-KV diffusion contract and manifest with two aspect ratios
        // sharing patch_tokens = 2048 and a CoreParameter bound only by DiffusionDenoise.
        let rgb_bytes = 1024 * 512 * 3;
        let buffers = vec![
            BufferDescriptor { name: "frame_index".into(), address: 0x1000, nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "submission_sequence".into(), address: 0x2000, nbytes: 8, dtype: Dtype::Int64, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "completion_records".into(), address: 0x3000, nbytes: 2 * 24 * 8, dtype: Dtype::Int64, shape: vec![2, 1, 24], strides: vec![24, 24, 1] },
            BufferDescriptor { name: "prompt_tokens".into(), address: 0x3800, nbytes: 128 * 4, dtype: Dtype::Int32, shape: vec![128], strides: vec![1] },
            BufferDescriptor { name: "query_lengths".into(), address: 0x5000, nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "step_idx".into(), address: 0x6000, nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "step_cnt".into(), address: 0x7000, nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "img_w".into(), address: 0x8000, nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "img_h".into(), address: 0x9000, nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "cfg_scale".into(), address: 0xA000, nbytes: 4, dtype: Dtype::Float32, shape: vec![1], strides: vec![1] },
            BufferDescriptor { name: "rgb_landscape".into(), address: 0x10_0000, nbytes: rgb_bytes, dtype: Dtype::Uint8, shape: vec![1, 512, 1024, 3], strides: vec![rgb_bytes, 1024 * 3, 3, 1] },
            BufferDescriptor { name: "rgb_portrait".into(), address: 0x40_0000, nbytes: rgb_bytes, dtype: Dtype::Uint8, shape: vec![1, 1024, 512, 3], strides: vec![rgb_bytes, 512 * 3, 3, 1] },
        ];
        let base_bindings = vec![
            InputBinding { buffer_name: "frame_index".into(), host_offset: 0, nbytes: 4 },
            InputBinding { buffer_name: "submission_sequence".into(), host_offset: 8, nbytes: 8 },
        ];
        let mut encode_bindings = base_bindings.clone();
        encode_bindings.push(InputBinding { buffer_name: "prompt_tokens".into(), host_offset: 16, nbytes: 128 * 4 });
        encode_bindings.push(InputBinding { buffer_name: "query_lengths".into(), host_offset: 528, nbytes: 4 });
        let mut denoise_bindings = base_bindings.clone();
        denoise_bindings.push(InputBinding { buffer_name: "step_idx".into(), host_offset: 1044, nbytes: 4 });
        denoise_bindings.push(InputBinding { buffer_name: "step_cnt".into(), host_offset: 1048, nbytes: 4 });
        denoise_bindings.push(InputBinding { buffer_name: "img_w".into(), host_offset: 1052, nbytes: 4 });
        denoise_bindings.push(InputBinding { buffer_name: "img_h".into(), host_offset: 1056, nbytes: 4 });
        denoise_bindings.push(InputBinding { buffer_name: "cfg_scale".into(), host_offset: 1060, nbytes: 4 });

        let manifest = ExecutionManifest {
            engram: None, grammar_delivery: None, collectives: None, async_transfers: None, cache: None, shared_host_kv: None, copy_gate: None, offload: None,
            abi_version: crate::execution::ABI_VERSION,
            completion_token_capacity: 8,
            context: 1, device: 0, max_active: 1, input_frame_bytes: 2048,
            async_transfer_channels: 0, queued_upload_module: None,
            buffers,
            graphs: vec![
                GraphDescriptor {
                    name: "encode_b1".into(), kind: GraphKind::DiffusionEncode, sampling_mode: SamplingMode::General,
                    handle: 1, batch_capacity: 1, token_capacity: 128, packed_token_capacity: 0, prefill_capacity: 0,
                    confidence_width: 0, draft_tokens: 0, estimated_duration_ns: 1000,
                    output_bindings: vec![],
                    grammar_delivery: false,
                    input_bindings: encode_bindings, tuned_bindings: vec![],
                },
                GraphDescriptor {
                    name: "denoise_b1_2048".into(), kind: GraphKind::DiffusionDenoise, sampling_mode: SamplingMode::General,
                    handle: 2, batch_capacity: 1, token_capacity: 2048, packed_token_capacity: 0, prefill_capacity: 0,
                    confidence_width: 0, draft_tokens: 0, estimated_duration_ns: 1000,
                    output_bindings: vec![],
                    grammar_delivery: false,
                    input_bindings: denoise_bindings, tuned_bindings: vec![],
                },
                GraphDescriptor {
                    name: "decode_b1_1024x512".into(), kind: GraphKind::DiffusionDecode, sampling_mode: SamplingMode::General,
                    handle: 3, batch_capacity: 1, token_capacity: 2048, packed_token_capacity: 0, prefill_capacity: 0,
                    confidence_width: 0, draft_tokens: 0, estimated_duration_ns: 1000,
                    output_bindings: vec![OutputReadback { buffer_name: "rgb_landscape".into(), rank_zero_only: true }],
                    grammar_delivery: false,
                    input_bindings: base_bindings.clone(), tuned_bindings: vec![],
                },
                GraphDescriptor {
                    name: "decode_b1_512x1024".into(), kind: GraphKind::DiffusionDecode, sampling_mode: SamplingMode::General,
                    handle: 4, batch_capacity: 1, token_capacity: 2048, packed_token_capacity: 0, prefill_capacity: 0,
                    confidence_width: 0, draft_tokens: 0, estimated_duration_ns: 1000,
                    output_bindings: vec![OutputReadback { buffer_name: "rgb_portrait".into(), rank_zero_only: true }],
                    grammar_delivery: false,
                    input_bindings: base_bindings, tuned_bindings: vec![],
                },
            ],
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(), tuning_graphs: vec![], persistent_workers: vec![],
        };

        let contract = PreparedContract {
            version: 3,
            vocabulary: 0,
            input_vocabulary: 32_000,
            vision: VisionCapabilities::disabled(),
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 0,
                regions: vec![],
                page_tables: vec![],
            },
            graphs: vec![
                GraphContract {
                    graph: "encode_b1".into(), kind: GraphOperation::DiffusionEncode,
                    inputs: vec![
                        ValueBinding { buffer: "prompt_tokens".into(), source: ValueSource::PromptToken, indexing: InputIndexing::PackedToken, value_offset: 0, padding: 0, tensor: String::new(), parameter: String::new() },
                        ValueBinding { buffer: "query_lengths".into(), source: ValueSource::QueryLength, indexing: InputIndexing::SubmissionRow, value_offset: 0, padding: 0, tensor: String::new(), parameter: String::new() },
                    ],
                    state: vec![], state_rows_per_request: 1, draft_cursor: None, embedding_tables: vec![], pending_token: None, tuned_bindings: vec![], outputs: vec![],
                },
                GraphContract {
                    graph: "denoise_b1_2048".into(), kind: GraphOperation::DiffusionDenoise,
                    inputs: vec![
                        ValueBinding { buffer: "step_idx".into(), source: ValueSource::DiffusionStepIndex, indexing: InputIndexing::SubmissionRow, value_offset: 0, padding: 0, tensor: String::new(), parameter: String::new() },
                        ValueBinding { buffer: "step_cnt".into(), source: ValueSource::DiffusionStepCount, indexing: InputIndexing::SubmissionRow, value_offset: 0, padding: 0, tensor: String::new(), parameter: String::new() },
                        ValueBinding { buffer: "img_w".into(), source: ValueSource::ImageWidth, indexing: InputIndexing::SubmissionRow, value_offset: 0, padding: 0, tensor: String::new(), parameter: String::new() },
                        ValueBinding { buffer: "img_h".into(), source: ValueSource::ImageHeight, indexing: InputIndexing::SubmissionRow, value_offset: 0, padding: 0, tensor: String::new(), parameter: String::new() },
                        ValueBinding { buffer: "cfg_scale".into(), source: ValueSource::CoreParameter, indexing: InputIndexing::SubmissionRow, value_offset: 0, padding: 0, tensor: String::new(), parameter: "guidance_scale".into() },
                    ],
                    state: vec![], state_rows_per_request: 1, draft_cursor: None, embedding_tables: vec![], pending_token: None, tuned_bindings: vec![], outputs: vec![],
                },
                GraphContract {
                    graph: "decode_b1_1024x512".into(), kind: GraphOperation::DiffusionDecode,
                    inputs: vec![], state: vec![], state_rows_per_request: 1, draft_cursor: None, embedding_tables: vec![], pending_token: None, tuned_bindings: vec![],
                    outputs: vec![OutputBinding { buffer: "rgb_landscape".into(), kind: OutputKind::ImageRgbU8, rate_hz: 0, default_variant: true }],
                },
                GraphContract {
                    graph: "decode_b1_512x1024".into(), kind: GraphOperation::DiffusionDecode,
                    inputs: vec![], state: vec![], state_rows_per_request: 1, draft_cursor: None, embedding_tables: vec![], pending_token: None, tuned_bindings: vec![],
                    outputs: vec![OutputBinding { buffer: "rgb_portrait".into(), kind: OutputKind::ImageRgbU8, rate_hz: 0, default_variant: false }],
                },
            ],
            frontend: FrontendContract {
                tools: None, reasoning: None, image_preparation: None, image_layout: None,
                rejected_tokens: vec![], position_dimensions: 0,
                assistant_marker: String::new(),
                message_end_markers: vec![], prefix_boundary: None, image_tokens: None,
                speech: None,
            },
            core_parameters: vec![CoreParameter {
                name: "guidance_scale".into(),
                default_value: 4.0,
                range: Some(CoreParameterRange { min: 1.0, max: 12.0 }),
            }],
            iteration_bounds: Some(valid_bounds),
            audio_input: Default::default(),
        };
        contract.validate(&manifest).unwrap();

        let caps = CoreCapabilities::from_contract(&contract, &manifest).unwrap();
        assert_eq!(caps.input_modalities, vec![Modality::Text]);
        assert_eq!(caps.output_modalities, vec![Modality::Image]);
        assert!(!caps.preview_images);
        assert_eq!(caps.image_outputs.len(), 2);
        assert_eq!((caps.image_outputs[0].width, caps.image_outputs[0].height, caps.image_outputs[0].patch_tokens), (1024, 512, 2048));
        assert_eq!((caps.image_outputs[1].width, caps.image_outputs[1].height, caps.image_outputs[1].patch_tokens), (512, 1024, 2048));
        assert_eq!(caps.default_image_output_index(), Some(0));

        // Reject duplicate default_variant for the same OutputKind.
        let mut dup_default = contract.clone();
        dup_default.graphs[3].outputs[0].default_variant = true;
        assert!(dup_default.validate(&manifest).is_err());

        // Reject missing iteration_bounds on diffusion contract.
        let mut missing_bounds = contract.clone();
        missing_bounds.iteration_bounds = None;
        assert!(missing_bounds.validate(&manifest).is_err());

        let mut config = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 512,
            contract: contract.clone(),
            identity: [7; 32],
            model_id: "diffusion-test".into(),
            limits: SchedulerLimits {
                request_slots: 1,
                max_active: 1,
                max_sequence_tokens: 0,
                prefill_chunk_size: 0,
                pages: 0,
                snapshots: 0,
            },
            eos_token_ids: vec![],
            sampling_defaults: SamplingParameters::default(),
            sampling_ranges: SamplingRanges::default(),
            max_new_tokens: 0,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 0,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        // fit_context preserves prepared_sequence_tokens when page_tokens == 0.
        config.fit_context();
        assert_eq!(config.limits.max_sequence_tokens, 512);
        crate::model::catalog::validate(&config, &manifest).unwrap();
        crate::model::catalog::validate_diffusion(&config, &manifest).unwrap();

        // Decode token_capacity uncovered by DiffusionDenoise fails catalog::validate_diffusion.
        let mut uncovered_decode = manifest.clone();
        uncovered_decode.graphs[3].token_capacity = 4096;
        assert!(crate::model::catalog::validate_diffusion(&config, &uncovered_decode).is_err());

        // Duplicate (width, height) decode graphs at the same batch_capacity fail catalog validation.
        let mut dup_res_manifest = manifest.clone();
        let portrait = dup_res_manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "rgb_portrait")
            .unwrap();
        portrait.shape = vec![1, 512, 1024, 3];
        portrait.strides = vec![rgb_bytes, 1024 * 3, 3, 1];
        assert!(crate::model::catalog::validate_diffusion(&config, &dup_res_manifest).is_err());

        // Unbound CoreParameter fails diffusion contract validation.
        let mut unbound_param = contract.clone();
        unbound_param.core_parameters.push(CoreParameter {
            name: "unused".into(),
            default_value: 1.0,
            range: None,
        });
        assert!(unbound_param.validate(&manifest).is_err());

        // Nonzero pages fails diffusion catalog validation.
        let mut bad_pages = config.clone();
        bad_pages.limits.pages = 1;
        assert!(crate::model::catalog::validate_diffusion(&bad_pages, &manifest).is_err());
    }

    #[test]
    fn frame_telemetry_outputs_validate_and_drive_core_capabilities() {
        use crate::{
            execution::{
                BufferDescriptor, Dtype, GraphDescriptor, GraphKind, OutputReadback, PROMPT_FIELDS,
                SamplingMode,
            },
            model::{CoreCapabilities, Modality},
        };

        // Legacy core with empty graph outputs infers text output and logprobs from manifest buffers.
        let mut config = crate::model::tests::config();
        let legacy_no_lp_manifest = crate::model::testing::manifest(&config);
        config.contract.validate(&legacy_no_lp_manifest).unwrap();
        let legacy_no_lp =
            CoreCapabilities::from_contract(&config.contract, &legacy_no_lp_manifest).unwrap();
        assert_eq!(legacy_no_lp.output_modalities, vec![Modality::Text]);
        assert!(!legacy_no_lp.logprobs);
        assert!(!legacy_no_lp.prompt_logprobs);

        config.max_top_logprobs = crate::execution::MAX_TOP_LOGPROBS;
        let mut legacy_lp_manifest = crate::model::testing::manifest(&config);
        for (index, graph) in legacy_lp_manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        legacy_lp_manifest.validate().unwrap();
        config.contract.validate(&legacy_lp_manifest).unwrap();
        let legacy_lp =
            CoreCapabilities::from_contract(&config.contract, &legacy_lp_manifest).unwrap();
        assert_eq!(legacy_lp.output_modalities, vec![Modality::Text]);
        assert!(legacy_lp.logprobs);
        assert!(!legacy_lp.prompt_logprobs);

        // Add a ScoredPrefill graph + prompt_target_tokens + prompt_logprobs for full telemetry coverage.
        let mut explicit_config = config.clone();
        let mut scored_graph = explicit_config
            .contract
            .graphs
            .iter()
            .find(|g| g.kind == GraphOperation::Prefill && g.graph == "Prefill-1-1")
            .unwrap()
            .clone();
        scored_graph.graph = "ScoredPrefill-1-1".into();
        scored_graph.kind = GraphOperation::ScoredPrefill;
        scored_graph.inputs.push(ValueBinding {
            buffer: "prompt_target_tokens".into(),
            source: ValueSource::PromptTargetToken,
            indexing: InputIndexing::PackedToken,
            value_offset: 0,
            padding: -1,
            tensor: String::new(),
            parameter: String::new(),
        });
        scored_graph.outputs = vec![
            OutputBinding {
                buffer: "completion_records".into(),
                kind: OutputKind::TextTokens,
                rate_hz: 0,
                default_variant: false,
            },
            OutputBinding {
                buffer: "completion_logprobs".into(),
                kind: OutputKind::Logprobs,
                rate_hz: 0,
                default_variant: false,
            },
            OutputBinding {
                buffer: "prompt_logprobs".into(),
                kind: OutputKind::PromptLogprobs,
                rate_hz: 0,
                default_variant: false,
            },
        ];
        for graph in &mut explicit_config.contract.graphs {
            if graph.kind == GraphOperation::Decode {
                graph.outputs = vec![
                    OutputBinding {
                        buffer: "completion_records".into(),
                        kind: OutputKind::TextTokens,
                        rate_hz: 0,
                        default_variant: false,
                    },
                    OutputBinding {
                        buffer: "completion_logprobs".into(),
                        kind: OutputKind::Logprobs,
                        rate_hz: 0,
                        default_variant: false,
                    },
                ];
            }
        }
        explicit_config.contract.graphs.push(scored_graph);

        let mut explicit_manifest = crate::model::testing::manifest(&explicit_config);
        let prompt_cap = explicit_config.limits.prefill_chunk_size;
        // testing::manifest creates prompt_target_tokens as Int64 by default; fix to Int32 and add prompt_logprobs.
        let next_addr = explicit_manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let target_buf = explicit_manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "prompt_target_tokens")
            .unwrap();
        target_buf.dtype = Dtype::Int32;
        target_buf.nbytes = prompt_cap * 4;
        for graph in &mut explicit_manifest.graphs {
            if graph.kind == GraphKind::ScoredPrefill {
                graph.token_capacity = prompt_cap;
                if let Some(binding) = graph
                    .input_bindings
                    .iter_mut()
                    .find(|b| b.buffer_name == "prompt_target_tokens")
                {
                    binding.nbytes = prompt_cap * 4;
                }
            }
        }
        explicit_manifest.buffers.push(BufferDescriptor {
            name: "prompt_logprobs".into(),
            address: next_addr,
            nbytes: 2 * prompt_cap * PROMPT_FIELDS * 4,
            dtype: Dtype::Int32,
            shape: vec![2, prompt_cap, PROMPT_FIELDS],
            strides: vec![prompt_cap * PROMPT_FIELDS, PROMPT_FIELDS, 1],
        });
        for (index, graph) in explicit_manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        explicit_manifest.validate().unwrap();
        explicit_config.contract.validate(&explicit_manifest).unwrap();

        let explicit_caps =
            CoreCapabilities::from_contract(&explicit_config.contract, &explicit_manifest).unwrap();
        assert_eq!(explicit_caps.output_modalities, vec![Modality::Text]);
        assert!(explicit_caps.logprobs);
        assert!(explicit_caps.prompt_logprobs);

        // Reject TextTokens / Logprobs / PromptLogprobs on wrong buffer name, default_variant,
        // nonzero rate_hz, or matching ExecutionGraph.output_bindings entry.
        for (kind, valid_buffer) in [
            (OutputKind::TextTokens, "completion_records"),
            (OutputKind::Logprobs, "completion_logprobs"),
            (OutputKind::PromptLogprobs, "prompt_logprobs"),
        ] {
            let mut wrong_buf = explicit_config.contract.clone();
            let scored = wrong_buf
                .graphs
                .iter_mut()
                .find(|g| g.kind == GraphOperation::ScoredPrefill)
                .unwrap();
            scored
                .outputs
                .iter_mut()
                .find(|o| o.kind == kind)
                .unwrap()
                .buffer = "pending".into();
            assert!(
                wrong_buf.validate(&explicit_manifest).is_err(),
                "{kind:?} must reject wrong buffer name"
            );

            let mut bad_default = explicit_config.contract.clone();
            let scored = bad_default
                .graphs
                .iter_mut()
                .find(|g| g.kind == GraphOperation::ScoredPrefill)
                .unwrap();
            scored
                .outputs
                .iter_mut()
                .find(|o| o.kind == kind)
                .unwrap()
                .default_variant = true;
            assert!(
                bad_default.validate(&explicit_manifest).is_err(),
                "{kind:?} must reject default_variant == true"
            );

            let mut bad_rate = explicit_config.contract.clone();
            let scored = bad_rate
                .graphs
                .iter_mut()
                .find(|g| g.kind == GraphOperation::ScoredPrefill)
                .unwrap();
            scored
                .outputs
                .iter_mut()
                .find(|o| o.kind == kind)
                .unwrap()
                .rate_hz = 1;
            assert!(
                bad_rate.validate(&explicit_manifest).is_err(),
                "{kind:?} must reject rate_hz > 0"
            );

            let mut bad_readback_manifest = explicit_manifest.clone();
            bad_readback_manifest
                .graphs
                .iter_mut()
                .find(|g| g.kind == GraphKind::ScoredPrefill)
                .unwrap()
                .output_bindings
                .push(OutputReadback {
                    buffer_name: valid_buffer.into(),
                    rank_zero_only: true,
                });
            assert!(
                explicit_config
                    .contract
                    .validate(&bad_readback_manifest)
                    .is_err(),
                "{kind:?} must reject matching ExecutionGraph.output_bindings"
            );
        }

        // Omni core with explicit TextTokens + ImageRgbU8 derives both Text and Image modalities.
        let mut omni_contract = explicit_config.contract.clone();
        let mut omni_manifest = explicit_manifest.clone();
        let rgb_addr = omni_manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let rgb_bytes = 64 * 128 * 3;
        omni_manifest.buffers.push(BufferDescriptor {
            name: "rgb_out".into(),
            address: rgb_addr,
            nbytes: rgb_bytes,
            dtype: Dtype::Uint8,
            shape: vec![1, 64, 128, 3],
            strides: vec![rgb_bytes, 128 * 3, 3, 1],
        });
        let frame_binding = omni_manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "frame_index")
            .unwrap()
            .clone();
        let seq_binding = omni_manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "submission_sequence")
            .unwrap()
            .clone();
        omni_manifest.graphs.push(GraphDescriptor {
            name: "decode_image".into(),
            kind: GraphKind::DiffusionDecode,
            sampling_mode: SamplingMode::General,
            handle: 99,
            batch_capacity: 1,
            token_capacity: 32,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            estimated_duration_ns: 1000,
            input_bindings: vec![frame_binding, seq_binding],
            tuned_bindings: vec![],
            output_bindings: vec![OutputReadback {
                buffer_name: "rgb_out".into(),
                rank_zero_only: true,
            }],
            grammar_delivery: false,
        });
        omni_contract.graphs.push(GraphContract {
            graph: "decode_image".into(),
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
        });
        let omni_caps = CoreCapabilities::from_contract(&omni_contract, &omni_manifest).unwrap();
        assert_eq!(
            omni_caps.output_modalities,
            vec![Modality::Text, Modality::Image]
        );
        assert!(omni_caps.logprobs);
        assert!(omni_caps.prompt_logprobs);
        assert_eq!(omni_caps.image_outputs.len(), 1);
        assert_eq!(
            (omni_caps.image_outputs[0].width, omni_caps.image_outputs[0].height),
            (128, 64)
        );

        // An explicit-output core with vocabulary > 0 and no TextTokens binding does not
        // advertise Modality::Text.
        let mut no_text_contract = omni_contract;
        for graph in &mut no_text_contract.graphs {
            graph
                .outputs
                .retain(|output| output.kind != OutputKind::TextTokens);
        }
        assert!(no_text_contract.vocabulary > 0);
        let no_text_caps =
            CoreCapabilities::from_contract(&no_text_contract, &omni_manifest).unwrap();
        assert!(!no_text_caps.produces(Modality::Text));
        assert!(no_text_caps.produces(Modality::Image));
    }

    #[test]
    fn omni_contract_validates_with_catalog_core_parameters_and_capabilities() {
        use crate::{
            execution::{BufferDescriptor, Dtype, GraphDescriptor, GraphKind, OutputReadback, SamplingMode},
            model::{CoreCapabilities, Modality},
        };
        let mut config = crate::model::tests::config();
        config.speculative_widths.clear();
        config
            .contract
            .graphs
            .retain(|g| g.kind != GraphOperation::Speculative);
        config.contract.iteration_bounds = Some(IterationBounds {
            min_steps: 1,
            max_steps: 16,
            default_steps: 4,
        });
        config.contract.core_parameters = vec![
            CoreParameter {
                name: "gain".into(),
                default_value: 1.0,
                range: Some(CoreParameterRange { min: 0.0, max: 4.0 }),
            },
            CoreParameter {
                name: "guidance_scale".into(),
                default_value: 4.0,
                range: Some(CoreParameterRange { min: 1.0, max: 15.0 }),
            },
        ];

        let gain_binding = ValueBinding {
            buffer: "param_gain".into(),
            source: ValueSource::CoreParameter,
            indexing: InputIndexing::RequestRow,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: "gain".into(),
        };
        for graph in &mut config.contract.graphs {
            if graph.kind.is_text_forward() {
                graph.inputs.push(gain_binding.clone());
                graph.outputs.push(OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                });
            }
        }

        let mut manifest = crate::model::testing::manifest(&config);
        let req_cap = manifest.request_capacity();
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let guidance_nbytes = req_cap * std::mem::size_of::<f32>();
        manifest.buffers.push(BufferDescriptor {
            name: "param_guidance".into(),
            address: next_addr,
            nbytes: guidance_nbytes,
            dtype: Dtype::Float32,
            shape: vec![req_cap],
            strides: vec![1],
        });
        next_addr = (next_addr + guidance_nbytes).next_multiple_of(8);
        let rgb_bytes = 32 * 32 * 3;
        manifest.buffers.push(BufferDescriptor {
            name: "rgb_out".into(),
            address: next_addr,
            nbytes: rgb_bytes,
            dtype: Dtype::Uint8,
            shape: vec![1, 32, 32, 3],
            strides: vec![rgb_bytes, 32 * 3, 3, 1],
        });

        let frame_binding = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "frame_index")
            .unwrap()
            .clone();
        let seq_binding = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "submission_sequence")
            .unwrap()
            .clone();
        let guidance_binding = ValueBinding {
            buffer: "param_guidance".into(),
            source: ValueSource::CoreParameter,
            indexing: InputIndexing::RequestRow,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: "guidance_scale".into(),
        };
        let diffusion_graphs = [
            (
                "diffusion_encode_64",
                GraphKind::DiffusionEncode,
                GraphOperation::DiffusionEncode,
                1,
                64,
                vec![],
                vec![],
            ),
            (
                "diffusion_denoise_b1_t64",
                GraphKind::DiffusionDenoise,
                GraphOperation::DiffusionDenoise,
                1,
                64,
                vec![],
                vec![],
            ),
            (
                "diffusion_decode_32x32",
                GraphKind::DiffusionDecode,
                GraphOperation::DiffusionDecode,
                1,
                64,
                vec![OutputReadback {
                    buffer_name: "rgb_out".into(),
                    rank_zero_only: true,
                }],
                vec![OutputBinding {
                    buffer: "rgb_out".into(),
                    kind: OutputKind::ImageRgbU8,
                    rate_hz: 0,
                    default_variant: true,
                }],
            ),
        ];
        let guidance_input_binding = crate::execution::InputBinding {
            buffer_name: "param_guidance".into(),
            host_offset: manifest.input_frame_bytes,
            nbytes: guidance_nbytes,
        };
        manifest.input_frame_bytes = (manifest.input_frame_bytes + guidance_nbytes).next_multiple_of(8);
        for (idx, (name, kind, op, batch, tokens, readbacks, outputs)) in
            diffusion_graphs.into_iter().enumerate()
        {
            let mut input_bindings = vec![frame_binding.clone(), seq_binding.clone()];
            if op == GraphOperation::DiffusionDenoise {
                input_bindings.push(guidance_input_binding.clone());
            }
            manifest.graphs.push(GraphDescriptor {
                name: name.into(),
                kind,
                sampling_mode: SamplingMode::General,
                handle: 200 + idx,
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                confidence_width: 0,
                draft_tokens: 0,
                estimated_duration_ns: 1000,
                input_bindings,
                tuned_bindings: vec![],
                output_bindings: readbacks,
                grammar_delivery: false,
            });
            config.contract.graphs.push(GraphContract {
                graph: name.into(),
                kind: op,
                inputs: if op == GraphOperation::DiffusionDenoise {
                    vec![guidance_binding.clone()]
                } else {
                    vec![]
                },
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
                outputs,
            });
        }
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }

        assert!(config.contract.has_text());
        assert!(config.contract.has_diffusion());
        assert!(!config.contract.is_diffusion_only());
        assert!(config.contract.is_omni());
        config.contract.validate(&manifest).unwrap();
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let caps = CoreCapabilities::from_contract(&config.contract, &manifest).unwrap();
        assert_eq!(caps.input_modalities, vec![Modality::Text]);
        assert_eq!(caps.output_modalities, vec![Modality::Text, Modality::Image]);
        assert_eq!(caps.image_outputs.len(), 1);
        assert_eq!(
            (caps.image_outputs[0].width, caps.image_outputs[0].height),
            (32, 32)
        );
        assert_eq!(caps.iteration_bounds, config.contract.iteration_bounds);

        // Partial text-forward core-parameter binding must fail on omni cores.
        let mut partial_text = config.contract.clone();
        partial_text
            .graphs
            .iter_mut()
            .find(|g| g.kind == GraphOperation::Decode)
            .unwrap()
            .inputs
            .retain(|b| b.source != ValueSource::CoreParameter);
        assert!(partial_text.validate(&manifest).is_err());

        // Binding a core parameter on Init must fail on omni cores.
        let mut on_init = config.contract.clone();
        on_init
            .graphs
            .iter_mut()
            .find(|g| g.kind == GraphOperation::Init)
            .unwrap()
            .inputs
            .push(gain_binding);
        assert!(on_init.validate(&manifest).is_err());
    }

    #[test]
    fn omni_vision_cfg_contract_validates_with_catalog_packing_and_capabilities() {
        use crate::{
            execution::{
                BufferDescriptor, Dtype, GraphDescriptor, GraphKind, InputBinding, OutputReadback,
                SamplingMode,
            },
            model::{CoreCapabilities, Inputs, Modality, VisionCapabilities},
            scheduler::DiffusionCatalog,
        };

        let mut config = crate::model::tests::config();
        config.speculative_widths.clear();
        config
            .contract
            .graphs
            .retain(|g| g.kind != GraphOperation::Speculative);
        config.contract.vocabulary = 152_000;
        config.contract.input_vocabulary = 152_000;
        config.eos_token_ids = vec![151_645];
        config.contract.vision = VisionCapabilities {
            feature_slots: 2,
            features_per_request: 16,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![64],
            patch_features: 0,
        };
        config.contract.frontend.image_preparation = Some(ImagePreparationKind::Qwen);
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
        config.contract.frontend.position_dimensions = 3;
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: 151_655,
            span: None,
        });
        config.contract.frontend.tools = Some(ToolParser {
            kind: ToolParserKind::TaggedJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<tool_call>".into(),
            close: "</tool_call>".into(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        config.contract.frontend.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        });
        config.contract.iteration_bounds = Some(IterationBounds {
            default_steps: 35,
            min_steps: 1,
            max_steps: 50,
        });
        config.contract.core_parameters = vec![CoreParameter {
            name: "guidance_scale".into(),
            default_value: 4.0,
            range: Some(CoreParameterRange { min: 1.0, max: 15.0 }),
        }];

        for graph in &mut config.contract.graphs {
            if graph.kind.is_text_forward() {
                graph.outputs.push(OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                });
            }
        }

        let mut manifest = crate::model::testing::manifest(&config);
        let req_cap = manifest.request_capacity();
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut add_input_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| -> InputBinding {
            let elems: usize = shape.iter().product();
            let nbytes = elems * dtype.size();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            manifest.buffers.push(BufferDescriptor {
                name: name.into(),
                address: next_addr,
                nbytes,
                dtype,
                shape,
                strides,
            });
            next_addr = (next_addr + nbytes).next_multiple_of(8);
            let binding = InputBinding {
                buffer_name: name.into(),
                host_offset: next_host,
                nbytes,
            };
            next_host = (next_host + nbytes).next_multiple_of(8);
            binding
        };

        let frame_binding = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "frame_index")
            .unwrap()
            .clone();
        let seq_binding = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "submission_sequence")
            .unwrap()
            .clone();

        // Add Qwen vision encoder graph (`GraphKind::Vision`, patch capacity 64).
        let mut vision_input_bindings = vec![frame_binding.clone(), seq_binding.clone()];
        let mut vision_semantic = Vec::new();
        for (buf, source, dtype, shape, tensor) in [
            ("vision_slot", ValueSource::RequestSlot, Dtype::Int64, vec![1], ""),
            ("vision_generation", ValueSource::RequestGeneration, Dtype::Int64, vec![1], ""),
            ("vision_enc_feature_slot", ValueSource::ImageFeatureSlot, Dtype::Int32, vec![1], ""),
            ("vision_pixel_values", ValueSource::ImageTensor, Dtype::Float32, vec![64, 1536], "vision_pixel_values"),
            ("vision_position_ids", ValueSource::ImageTensor, Dtype::Int64, vec![64, 2], "vision_position_ids"),
            ("vision_interpolation_indices", ValueSource::ImageTensor, Dtype::Int64, vec![64, 4], "vision_interpolation_indices"),
            ("vision_interpolation_weights", ValueSource::ImageTensor, Dtype::Float32, vec![64, 4], "vision_interpolation_weights"),
            ("vision_cu_seqlens", ValueSource::ImageTensor, Dtype::Int32, vec![2], "vision_cu_seqlens"),
            ("vision_num_patches", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_num_patches"),
            ("vision_feature_offset", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_feature_offset"),
        ] {
            vision_input_bindings.push(add_input_buf(buf, dtype, shape));
            vision_semantic.push(ValueBinding {
                buffer: buf.into(),
                source,
                indexing: InputIndexing::Scalar,
                value_offset: 0,
                padding: 0,
                tensor: tensor.into(),
                parameter: String::new(),
            });
        }
        manifest.graphs.push(GraphDescriptor {
            name: "vision_64".into(),
            kind: GraphKind::Vision,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            estimated_duration_ns: 1000,
            input_bindings: vision_input_bindings,
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
        config.contract.graphs.push(GraphContract {
            graph: "vision_64".into(),
            kind: GraphOperation::Vision,
            inputs: vision_semantic,
            state: vec![],
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
            outputs: vec![],
        });

        // Add diffusion graphs with `guidance_scale` core parameter on `DiffusionDenoise`.
        let diff_prompt_ib = add_input_buf("diff_prompt_tokens", Dtype::Int32, vec![64]);
        let diff_qlen_ib = add_input_buf("diff_query_lengths", Dtype::Int32, vec![req_cap]);
        let guidance_ib = add_input_buf("diff_guidance_scale", Dtype::Float32, vec![req_cap]);
        manifest.input_frame_bytes = next_host;

        let rgb_bytes = 32 * 32 * 3;
        manifest.buffers.push(BufferDescriptor {
            name: "rgb_out".into(),
            address: next_addr,
            nbytes: rgb_bytes,
            dtype: Dtype::Uint8,
            shape: vec![1, 32, 32, 3],
            strides: vec![rgb_bytes, 32 * 3, 3, 1],
        });

        let val = |buffer: &str, source: ValueSource, indexing: InputIndexing, parameter: &str| ValueBinding {
            buffer: buffer.into(),
            source,
            indexing,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: parameter.into(),
        };
        let guidance_binding = val(
            "diff_guidance_scale",
            ValueSource::CoreParameter,
            InputIndexing::SubmissionRow,
            "guidance_scale",
        );

        manifest.graphs.push(GraphDescriptor {
            name: "diffusion_encode_64".into(),
            kind: GraphKind::DiffusionEncode,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            estimated_duration_ns: 1000,
            input_bindings: vec![
                frame_binding.clone(),
                seq_binding.clone(),
                diff_prompt_ib,
                diff_qlen_ib,
            ],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
        config.contract.graphs.push(GraphContract {
            graph: "diffusion_encode_64".into(),
            kind: GraphOperation::DiffusionEncode,
            inputs: vec![
                val("diff_prompt_tokens", ValueSource::PromptToken, InputIndexing::PackedToken, ""),
                val("diff_query_lengths", ValueSource::QueryLength, InputIndexing::SubmissionRow, ""),
            ],
            state: vec![],
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
            outputs: vec![],
        });

        manifest.graphs.push(GraphDescriptor {
            name: "diffusion_denoise_b1_t64".into(),
            kind: GraphKind::DiffusionDenoise,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            estimated_duration_ns: 1000,
            input_bindings: vec![frame_binding.clone(), seq_binding.clone(), guidance_ib],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
        config.contract.graphs.push(GraphContract {
            graph: "diffusion_denoise_b1_t64".into(),
            kind: GraphOperation::DiffusionDenoise,
            inputs: vec![guidance_binding.clone()],
            state: vec![],
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
            outputs: vec![],
        });

        manifest.graphs.push(GraphDescriptor {
            name: "diffusion_decode_32x32".into(),
            kind: GraphKind::DiffusionDecode,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            estimated_duration_ns: 1000,
            input_bindings: vec![frame_binding, seq_binding],
            tuned_bindings: vec![],
            output_bindings: vec![OutputReadback {
                buffer_name: "rgb_out".into(),
                rank_zero_only: true,
            }],
            grammar_delivery: false,
        });
        config.contract.graphs.push(GraphContract {
            graph: "diffusion_decode_32x32".into(),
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
        });

        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }

        assert!(config.contract.has_text());
        assert!(config.contract.has_diffusion());
        assert!(config.contract.is_omni());
        assert!(!config.contract.is_diffusion_only());
        assert!(config.contract.vision.enabled());
        config.contract.validate(&manifest).unwrap();
        crate::model::catalog::validate(&config, &manifest).unwrap();
        let _inputs = Inputs::new(&config, &manifest).unwrap();

        let defaults = config
            .contract
            .resolve_core_parameters(&Default::default())
            .unwrap();
        assert_eq!(defaults.get("guidance_scale"), Some(&4.0));

        let caps = CoreCapabilities::from_contract(&config.contract, &manifest).unwrap();
        assert_eq!(caps.input_modalities, vec![Modality::Text, Modality::Image]);
        assert_eq!(caps.output_modalities, vec![Modality::Text, Modality::Image]);
        assert_eq!(
            caps.iteration_bounds,
            Some(IterationBounds {
                default_steps: 35,
                min_steps: 1,
                max_steps: 50,
            })
        );
        assert_eq!(caps.image_outputs.len(), 1);
        assert_eq!(
            (caps.image_outputs[0].width, caps.image_outputs[0].height),
            (32, 32)
        );

        let diff_catalog = DiffusionCatalog::from_contract(&manifest, &config.contract).unwrap();
        assert_eq!(
            (diff_catalog.default_steps, diff_catalog.min_steps, diff_catalog.max_steps),
            (35, 1, 50)
        );
        assert_eq!(diff_catalog.state_rows_per_request, 1);

        // When text graphs require multiple state rows per request, DiffusionCatalog aligns its stride.
        let mut wide_contract = config.contract.clone();
        wide_contract
            .graphs
            .iter_mut()
            .find(|g| g.kind == GraphOperation::Decode)
            .unwrap()
            .state_rows_per_request = 4;
        let wide_catalog = DiffusionCatalog::from_contract(&manifest, &wide_contract).unwrap();
        assert_eq!(wide_catalog.state_rows_per_request, 4);
        assert_eq!(wide_catalog.state_row_for_slot(0), 1);
        assert_eq!(wide_catalog.state_row_for_slot(1), 5);

        // Binding a diffusion core parameter on Vision must be rejected.
        let mut on_vision = config.contract.clone();
        let mut vision_manifest = manifest.clone();
        let guidance_bind = vision_manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::DiffusionDenoise)
            .unwrap()
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "diff_guidance_scale")
            .unwrap()
            .clone();
        vision_manifest
            .graphs
            .iter_mut()
            .find(|g| g.kind == GraphKind::Vision)
            .unwrap()
            .input_bindings
            .push(guidance_bind);
        on_vision
            .graphs
            .iter_mut()
            .find(|g| g.kind == GraphOperation::Vision)
            .unwrap()
            .inputs
            .push(guidance_binding);
        assert!(on_vision.validate(&vision_manifest).is_err());
    }

    #[test]
    fn text_contract_rejects_stray_iteration_bounds() {
        let config = crate::model::tests::config();
        let manifest = crate::model::testing::manifest(&config);
        let mut config = config;
        config.contract.iteration_bounds = Some(IterationBounds {
            default_steps: 20,
            min_steps: 1,
            max_steps: 50,
        });
        assert!(!config.contract.has_diffusion());
        assert!(!config.contract.is_diffusion_only());
        assert!(!config.contract.is_omni());
        let err = config.contract.validate(&manifest).unwrap_err();
        assert!(
            err.to_string().contains("iteration_bounds"),
            "unexpected error: {err}"
        );
    }
}
