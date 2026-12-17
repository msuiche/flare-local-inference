/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::contract::*;
use super::*;
use crate::execution::TokenVector;

struct CompletionFixture {
    config: ModelConfig,
    graph: GraphContract,
    kind: GraphKind,
    record: CompletionRecord,
    _detached_vector: Option<TokenVector>,
}

fn completion_fixture(tokens_below_vocabulary: bool) -> CompletionFixture {
    let vocabulary: u32 = kani::any();
    kani::assume(vocabulary > 0);
    let lag: u32 = kani::any();
    let has_cursor: bool = kani::any();
    let speculative: bool = kani::any();
    let graph = GraphContract {
        graph: String::new(),
        kind: GraphOperation::Speculative,
        inputs: Vec::new(),
        state: Vec::new(),
        state_rows_per_request: 1,
        draft_cursor: has_cursor.then_some(CompletionCursor {
            state: StateView {
                buffer: String::new(),
                offset: 0,
                stride: 8,
                nbytes: 8,
            },
            lag_tokens: lag as usize,
        }),
        embedding_tables: Vec::new(),
        pending_token: None,
        tuned_bindings: Vec::new(),
        outputs: Vec::new(),
    };
    let len = usize::from(kani::any::<u8>());
    kani::assume(len <= 16);
    let raw_tokens: [i64; 16] = kani::any();
    if tokens_below_vocabulary {
        for token in raw_tokens {
            kani::assume(token < i64::from(vocabulary));
        }
    }
    let mut tokens = Vec::from(raw_tokens);
    tokens.truncate(len);
    let config = ModelConfig {
        completion_token_capacity: 16,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 1,
        contract: PreparedContract {
            version: 3,
            vocabulary: vocabulary as usize,
            input_vocabulary: vocabulary as usize,
            vision: VisionCapabilities::disabled(),
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 64,
                regions: Vec::new(),
                page_tables: Vec::new(),
            },
            graphs: Vec::new(),
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: None,
                image_layout: None,
                rejected_tokens: Vec::new(),
                position_dimensions: 0,
                assistant_marker: String::new(),
                message_end_markers: Vec::new(),
                prefix_boundary: None,
                image_tokens: None,
                speech: None,
            },
            core_parameters: Vec::new(),
            iteration_bounds: None,
            audio_input: Default::default(),
        },
        identity: [0; 32],
        model_id: String::new(),
        limits: SchedulerLimits {
            request_slots: 1,
            max_active: 1,
            max_sequence_tokens: 1,
            prefill_chunk_size: 1,
            pages: 1,
            snapshots: 1,
        },
        eos_token_ids: Vec::new(),
        sampling_defaults: Default::default(),
        sampling_ranges: Default::default(),
        max_new_tokens: 1,
        speculative_widths: Vec::new(),
        speculative_fixed_width: None,
        speculative_token_capacity: 1,
        decode_weight_bytes: 0,
        device_pages: None,
    };
    let vector = TokenVector {
        tokens,
        model_reserved: kani::any(),
        draft_cache_consumed: kani::any(),
        emitted_count: 0,
        offered_drafts: 0,
        accepted_drafts: 0,
        copy_offered_mask: 0,
        verification_width: 1,
    };
    let mut record = CompletionRecord {
        status: kani::any(),
        token_id: kani::any(),
        consumed_tokens: kani::any(),
        vector: Some(vector),
        ..Default::default()
    };
    let detached_vector = if kani::any::<bool>() {
        record.vector.take()
    } else {
        None
    };
    let kind = if speculative {
        GraphKind::Speculative
    } else {
        GraphKind::Decode
    };
    CompletionFixture {
        config,
        graph,
        kind,
        record,
        _detached_vector: detached_vector,
    }
}

fn expected_cursor(fixture: &CompletionFixture) -> i64 {
    fixture.graph.draft_cursor.as_ref().map_or(-1, |cursor| {
        (i128::from(fixture.record.consumed_tokens) - cursor.lag_tokens as i128).max(0) as i64
    })
}

#[kani::proof]
#[kani::unwind(20)]
fn accepted_completions_meet_token_and_cursor_requirements() {
    let fixture = completion_fixture(false);
    let record = &fixture.record;
    if validate_completion(&fixture.config, &fixture.graph, fixture.kind, record).is_ok() {
        if record.status == 1 || record.status == 2 {
            assert!(record.token_id < fixture.config.contract.vocabulary as i64);
        }
        if let Some(vector) = &record.vector {
            assert_eq!(vector.model_reserved, -1);
            if matches!(fixture.kind, GraphKind::Speculative) && record.status != 3 {
                assert_eq!(vector.draft_cache_consumed, expected_cursor(&fixture));
            }
            let index = usize::from(kani::any::<u8>());
            if index < vector.tokens.len() {
                assert!(vector.tokens[index] < fixture.config.contract.vocabulary as i64);
            }
        }
    }
}

#[kani::proof]
#[kani::unwind(20)]
fn completions_meeting_token_and_cursor_requirements_are_accepted() {
    let fixture = completion_fixture(true);
    let record = &fixture.record;
    if record.status == 1 || record.status == 2 {
        kani::assume(record.token_id < fixture.config.contract.vocabulary as i64);
    }
    if let Some(vector) = &record.vector {
        kani::assume(vector.model_reserved == -1);
        if matches!(fixture.kind, GraphKind::Speculative) && record.status != 3 {
            kani::assume(vector.draft_cache_consumed == expected_cursor(&fixture));
        }
    }
    assert!(validate_completion(&fixture.config, &fixture.graph, fixture.kind, record).is_ok());
}

#[kani::proof]
fn output_readback_bytes_matches_wide_arithmetic_and_rejects_overflow() {
    let per_item_bytes: usize = kani::any();
    let batch_capacity: usize = kani::any();
    let wide = (per_item_bytes as u128) * (batch_capacity as u128);
    let expected = (per_item_bytes > 0 && batch_capacity > 0 && wide <= usize::MAX as u128)
        .then_some(wide as usize);
    assert_eq!(
        crate::execution::checked_output_readback_bytes(per_item_bytes, batch_capacity),
        expected
    );
}

#[kani::proof]
fn output_kind_canonical_layout_matches_wide_byte_arithmetic() {
    use crate::execution::Dtype;

    let kind = match kani::any::<u8>() % 9 {
        0 => OutputKind::ImageRgbU8,
        1 => OutputKind::ImageRgbaU8,
        2 => OutputKind::ImagePreviewRgbU8,
        3 => OutputKind::VideoRgbU8,
        4 => OutputKind::AudioPcmF32,
        5 => OutputKind::TextTokens,
        6 => OutputKind::Logprobs,
        7 => OutputKind::PromptLogprobs,
        _ => OutputKind::VideoNv12U8,
    };
    let dtype = match kani::any::<u8>() % 8 {
        0 => Dtype::Bool,
        1 => Dtype::Uint8,
        2 => Dtype::Float8E4m3fn,
        3 => Dtype::Int32,
        4 => Dtype::Int64,
        5 => Dtype::Float32,
        6 => Dtype::Float16,
        _ => Dtype::Bfloat16,
    };
    let batch_capacity = usize::from(kani::any::<u8>());
    let rate_hz: u32 = kani::any();
    let nbytes: usize = kani::any();
    let raw_shape: [usize; 5] = [
        usize::from(kani::any::<u8>()),
        usize::from(kani::any::<u16>()),
        usize::from(kani::any::<u16>()),
        usize::from(kani::any::<u8>()),
        usize::from(kani::any::<u8>()),
    ];
    let rank = usize::from(kani::any::<u8>() % 6);
    let shape = &raw_shape[..rank];

    let result = kind.validate_buffer_layout_inner(batch_capacity, dtype, shape, nbytes, rate_hz);
    let expected_per_item: Option<u128> =
        if batch_capacity == 0 || shape.first() != Some(&batch_capacity) {
            None
        } else {
            match kind {
                OutputKind::ImageRgbU8 | OutputKind::ImagePreviewRgbU8
                    if dtype == Dtype::Uint8
                        && rate_hz == 0
                        && shape.len() == 4
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[3] == 3 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * 3)
                }
                OutputKind::ImageRgbaU8
                    if dtype == Dtype::Uint8
                        && rate_hz == 0
                        && shape.len() == 4
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[3] == 4 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * 4)
                }
                OutputKind::VideoRgbU8
                    if dtype == Dtype::Uint8
                        && rate_hz > 0
                        && shape.len() == 5
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[3] > 0
                        && shape[4] == 3 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * (shape[3] as u128) * 3)
                }
                OutputKind::VideoNv12U8
                    if dtype == Dtype::Uint8
                        && rate_hz > 0
                        && shape.len() == 4
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[2] % 3 == 0
                        && shape[3] > 0
                        && shape[3] % 2 == 0 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * (shape[3] as u128))
                }
                OutputKind::AudioPcmF32
                    if dtype == Dtype::Float32
                        && rate_hz > 0
                        && shape.len() == 3
                        && shape[1] > 0
                        && shape[2] > 0 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128))
                }
                _ => None,
            }
        };
    let expected = expected_per_item
        .map(|elements| elements * (dtype.size() as u128) * (batch_capacity as u128))
        .filter(|&wide| wide <= usize::MAX as u128 && wide as usize == nbytes)
        .map(|wide| wide as usize);
    assert_eq!(result.ok(), expected);
    if result.is_ok() {
        assert!(!kind.uses_frame_telemetry());
        match kind {
            OutputKind::ImageRgbU8 | OutputKind::ImageRgbaU8 | OutputKind::ImagePreviewRgbU8 => {
                assert_eq!(
                    kind.image_dimensions(shape),
                    Some((shape[2] as u32, shape[1] as u32))
                );
            }
            OutputKind::VideoRgbU8 | OutputKind::AudioPcmF32 => {
                assert_eq!(kind.image_dimensions(shape), None);
                assert_eq!(kind.video_nv12_dimensions(shape), None);
            }
            OutputKind::VideoNv12U8 => {
                assert_eq!(kind.image_dimensions(shape), None);
                assert_eq!(
                    kind.video_nv12_dimensions(shape),
                    Some((shape[3] as u32, ((shape[2] / 3) * 2) as u32, shape[1] as u32))
                );
            }
            OutputKind::TextTokens | OutputKind::Logprobs | OutputKind::PromptLogprobs => {
                unreachable!();
            }
        }
    }
}

#[kani::proof]
fn iteration_bounds_validation_enforces_ordered_positive_step_range() {
    let bounds = IterationBounds {
        default_steps: kani::any(),
        min_steps: kani::any(),
        max_steps: kani::any(),
    };
    let expected = bounds.min_steps >= 1
        && bounds.min_steps <= bounds.default_steps
        && bounds.default_steps <= bounds.max_steps;
    assert_eq!(bounds.validate().is_ok(), expected);
}
