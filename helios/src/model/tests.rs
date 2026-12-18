/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::contract::*;
use super::testing::manifest;
use super::*;
use crate::{
    cache::Fence,
    execution::{CompletionRecord, GraphKind},
    scheduler::{RequestScheduler, RequestSpec, SchedulerLimits},
};

#[test]
fn prompt_scoring_recognizes_features_without_protected_image_spans() {
    let data = PromptData { positions: vec![], vision_token_indices: vec![-1, 0, 1, -1, -1, -1],
        spans: vec![4..5], ..PromptData::default() };
    assert!(!data.is_image_position(0));
    assert!(data.is_image_position(1));
    assert!(data.is_image_position(2));
    assert!(!data.is_image_position(3));
    assert!(data.is_image_position(4));
    assert!(!data.is_image_position(5));
    assert!(!data.is_image_position(6));
}

pub(super) fn config() -> ModelConfig {
    ModelConfig {
        completion_token_capacity: 16,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 2048,
        contract: super::testing::metadata(),
        identity: [1; 32],
        model_id: "qwen38".into(),
        limits: SchedulerLimits {
            request_slots: 4,
            max_active: 4,
            max_sequence_tokens: 2048,
            prefill_chunk_size: 512,
            pages: 64,
            snapshots: 40,
        },
        eos_token_ids: vec![248046, 248044],
        sampling_ranges: Default::default(),
        sampling_defaults: SamplingParameters::default(),
        max_new_tokens: 256,
        speculative_widths: Vec::new(),
        speculative_fixed_width: None,
        speculative_token_capacity: 512,
        decode_weight_bytes: 0,
        device_pages: None,
    }
}

fn bind_text_forward_core_parameters(
    contract: &mut PreparedContract,
    bindings: &[(&str, &str)],
    indexing: InputIndexing,
) {
    for graph in &mut contract.graphs {
        if !matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Resume
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
        ) {
            continue;
        }
        for &(buffer, parameter) in bindings {
            let mut binding =
                testing::binding(buffer, ValueSource::CoreParameter, indexing, 0, 0);
            binding.parameter = parameter.into();
            graph.inputs.push(binding);
        }
    }
}

#[test]
fn generic_core_parameters_resolve_pack_and_enforce_text_forward_contracts() {
    let mut config = config();
    config.contract.core_parameters = vec![
        CoreParameter {
            name: "gain".into(),
            default_value: 0.,
            range: Some(CoreParameterRange { min: 0., max: 1. }),
        },
        CoreParameter {
            name: "offset".into(),
            default_value: 0.25,
            range: None,
        },
    ];
    bind_text_forward_core_parameters(
        &mut config.contract,
        &[("request_gain", "gain"), ("request_offset", "offset")],
        InputIndexing::RequestRow,
    );
    let manifest = manifest(&config);
    assert_eq!(
        manifest.buffer("admission_parameters").unwrap().shape,
        [config.limits.request_capacity(), 6]
    );
    let requested = std::collections::BTreeMap::from([("gain".into(), 3.)]);
    let resolved = config.contract.resolve_core_parameters(&requested).unwrap();
    assert_eq!(
        resolved,
        std::collections::BTreeMap::from([("gain".into(), 1.), ("offset".into(), 0.25)])
    );
    let mut unknown = requested.clone();
    unknown.insert("unknown".into(), 1.);
    assert!(config.contract.resolve_core_parameters(&unknown).is_err());

    let mut defaults = config.contract.core_parameters.clone();
    let original = defaults.clone();
    let mut mixed_invalid = std::collections::BTreeMap::from([
        ("gain".into(), 0.75),
        ("missing".into(), 1.0),
    ]);
    let err = contract::apply_core_parameter_defaults(&mut defaults, &mixed_invalid)
        .unwrap_err()
        .to_string();
    assert!(err.contains("missing") && err.contains("gain") && err.contains("offset"), "{err}");
    assert_eq!(defaults, original, "rejection must not mutate earlier parameters");

    mixed_invalid = std::collections::BTreeMap::from([
        ("offset".into(), -2.0),
        ("gain".into(), 1.5),
    ]);
    let err = contract::apply_core_parameter_defaults(&mut defaults, &mixed_invalid)
        .unwrap_err()
        .to_string();
    assert!(err.contains("gain") && err.contains("[0, 1]"), "{err}");
    assert_eq!(defaults, original, "out-of-range rejection must not mutate earlier parameters");

    let empty_err = contract::apply_core_parameter_defaults(
        &mut [],
        &std::collections::BTreeMap::from([("gain".into(), 0.5)]),
    )
    .unwrap_err()
    .to_string();
    assert!(empty_err.contains("no core parameters"), "{empty_err}");

    for bad in [
        std::collections::BTreeMap::from([(String::new(), 0.0)]),
        std::collections::BTreeMap::from([("gain".into(), f32::NAN)]),
        std::collections::BTreeMap::from([("gain".into(), f32::INFINITY)]),
        std::collections::BTreeMap::from([("gain".into(), -0.001)]),
    ] {
        assert!(contract::apply_core_parameter_defaults(&mut defaults, &bad).is_err());
        assert_eq!(defaults, original);
    }

    contract::apply_core_parameter_defaults(
        &mut defaults,
        &std::collections::BTreeMap::from([("gain".into(), -0.0), ("offset".into(), -3.5)]),
    )
    .unwrap();
    assert_eq!(defaults[0].default_value.to_bits(), 0.0f32.to_bits());
    assert_eq!(defaults[1].default_value, -3.5);

    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: vec![7; 4],
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    };
    // Parameterless plan_admission/admit reject declaring cores at admission time
    // rather than building plans without core-parameter prefix identity.
    assert!(scheduler.plan_admission(&spec).is_err());
    assert!(scheduler.admit(spec.clone()).is_err());
    assert_eq!(scheduler.free_slot_count(), 4);

    // Unified validation rejects out-of-range and non-canonical -0.0 values in plan_admission_with_core_parameters.
    let out_of_range =
        std::collections::BTreeMap::from([("gain".into(), 2.), ("offset".into(), 0.25)]);
    assert!(
        scheduler
            .plan_admission_with_core_parameters(&spec, &out_of_range)
            .is_err()
    );
    let neg_zero =
        std::collections::BTreeMap::from([("gain".into(), -0.0f32), ("offset".into(), 0.25)]);
    assert!(
        scheduler
            .plan_admission_with_core_parameters(&spec, &neg_zero)
            .is_err()
    );

    let plan = scheduler
        .plan_admission_with_core_parameters(&spec, &resolved)
        .unwrap();
    let handle = scheduler.admit_planned(spec, plan, None).unwrap().handle;
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: resolved,
        max_new_tokens: 2,
        prompt: vec![7; 4],
        data: PromptData {
            positions: (0..4).map(|position| [position; 3]).collect(),
            vision_token_indices: vec![-1; 4],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let init = scheduler.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    scheduler.commit(&init, Fence(1)).unwrap();
    pack_inputs(&mut inputs, &config, &scheduler, &init, &admissions).unwrap();
    assert!(
        !inputs
            .uploads()
            .iter()
            .any(|upload| upload.buffer == "request_gain")
    );
    let mut initialized = vec![CompletionRecord::default(); config.limits.request_capacity()];
    initialized[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &initialized, Default::default())
        .unwrap();

    let prefill = scheduler.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    scheduler.commit(&prefill, Fence(2)).unwrap();
    pack_inputs(&mut inputs, &config, &scheduler, &prefill, &admissions).unwrap();
    let uploads = inputs.uploads();
    for (buffer, expected) in [("request_gain", 1.0f32), ("request_offset", 0.25f32)] {
        let upload = uploads.iter().find(|upload| upload.buffer == buffer).unwrap();
        assert_eq!(upload.offset, 0);
        assert_eq!(upload.bytes, expected.to_le_bytes());
    }

    config.contract.validate(&manifest).unwrap();
    let mut wrong_type = manifest.clone();
    wrong_type
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .dtype = crate::execution::Dtype::Int32;
    assert!(config.contract.validate(&wrong_type).is_err());

    let mut wrong_width = manifest.clone();
    wrong_width
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .shape
        .push(2);
    assert!(config.contract.validate(&wrong_width).is_err());

    let mut no_row_dimension = manifest.clone();
    no_row_dimension
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .shape = vec![];
    assert!(config.contract.validate(&no_row_dimension).is_err());

    let mut short_buffer = manifest.clone();
    short_buffer
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .shape[0] -= 1;
    assert!(config.contract.validate(&short_buffer).is_err());

    // Omitting a core-parameter binding from even one selected text forward graph is rejected.
    let mut missing_on_decode = config.contract.clone();
    missing_on_decode
        .graphs
        .iter_mut()
        .find(|graph| graph.kind == GraphOperation::Decode)
        .unwrap()
        .inputs
        .retain(|input| input.parameter != "gain");
    let error = missing_on_decode
        .validate(&manifest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("every selected text forward graph"), "{error}");

    // Binding a core parameter on a non-forward graph (Init, Restore, Snapshot, Vision) is rejected.
    for forbidden in [
        GraphOperation::Init,
        GraphOperation::Restore,
        GraphOperation::Snapshot,
    ] {
        let mut on_maintenance = config.clone();
        let target = on_maintenance
            .contract
            .graphs
            .iter_mut()
            .find(|graph| graph.kind == forbidden)
            .unwrap();
        let mut binding = testing::binding(
            "request_gain",
            ValueSource::CoreParameter,
            InputIndexing::RequestRow,
            0,
            0,
        );
        binding.parameter = "gain".into();
        target.inputs.push(binding);
        let maintenance_manifest = self::manifest(&on_maintenance);
        let error = on_maintenance
            .contract
            .validate(&maintenance_manifest)
            .unwrap_err()
            .to_string();
        assert!(error.contains("text forward graphs"), "{forbidden:?}: {error}");
    }

    // Binding a core parameter on a Vision graph is rejected at load time (never deferred to pack_vision).
    let mut on_vision = config.clone();
    let mut vision_binding = testing::binding(
        "request_gain",
        ValueSource::CoreParameter,
        InputIndexing::RequestRow,
        0,
        0,
    );
    vision_binding.parameter = "gain".into();
    on_vision.contract.graphs.push(GraphContract {
        graph: "vision-1-1".into(),
        kind: GraphOperation::Vision,
        inputs: vec![vision_binding],
        state: vec![],
        state_rows_per_request: 1,
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        tuned_bindings: vec![],
        outputs: vec![],
    });
    let mut vision_manifest = manifest.clone();
    vision_manifest.graphs.push(crate::execution::GraphDescriptor {
        name: "vision-1-1".into(),
        kind: GraphKind::Vision,
        batch_capacity: 1,
        token_capacity: 1,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        output_bindings: vec![],
        grammar_delivery: false,
        sampling_mode: crate::execution::SamplingMode::General,
        handle: 0,
        input_bindings: vec![crate::execution::InputBinding {
            buffer_name: "request_gain".into(),
            host_offset: 0,
            nbytes: config.limits.request_capacity() * 4,
        }],
        tuned_bindings: vec![],
        estimated_duration_ns: 1000,
    });
    let error = on_vision
        .contract
        .validate(&vision_manifest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("text forward graphs"), "{error}");

    let mut duplicate = config.contract.clone();
    duplicate
        .core_parameters
        .push(duplicate.core_parameters[0].clone());
    assert!(duplicate.validate(&manifest).is_err());

    let mut non_core_parameter = config.contract.clone();
    non_core_parameter.graphs.iter_mut().for_each(|graph| {
        if let Some(binding) = graph.inputs.first_mut() {
            binding.parameter = "undeclared".into();
        }
    });
    assert!(non_core_parameter.validate(&manifest).is_err());
}

#[test]
fn core_parameters_pack_sparse_permuted_rows_and_preserve_prefix_values() {
    let mut config = config();
    config.contract.core_parameters = vec![CoreParameter {
        name: "gain".into(),
        default_value: 0.25,
        range: None,
    }];
    bind_text_forward_core_parameters(
        &mut config.contract,
        &[("request_gain", "gain")],
        InputIndexing::SubmissionRow,
    );
    let manifest = manifest(&config);
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: vec![7; 4],
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    };
    let requests = [0.125f32, 0.25, 0.5, 0.75]
        .into_iter()
        .map(|gain| {
            let parameters = std::collections::BTreeMap::from([("gain".into(), gain)]);
            let plan = scheduler
                .plan_admission_with_core_parameters(&spec, &parameters)
                .unwrap();
            let handle = scheduler
                .admit_planned(spec.clone(), plan, None)
                .unwrap()
                .handle;
            assert_eq!(scheduler.request(handle).unwrap().core_parameters(), &parameters);
            (handle, parameters)
        })
        .collect::<Vec<_>>();
    for index in [0, 2] {
        scheduler.cancel(requests[index].0).unwrap();
    }

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    for index in [1, 3] {
        let handle = requests[index].0;
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: requests[index].1.clone(),
            max_new_tokens: 2,
            prompt: vec![7; 4],
            data: PromptData {
                positions: (0..4).map(|position| [position; 3]).collect(),
                vision_token_indices: vec![-1; 4],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
    }
    let step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Decode,
        batch_capacity: 4,
        token_capacity: 1,
        packed_token_capacity: 0,
        mixed: None,
        requires_feedback: true,
        lanes: [3, 1]
            .map(|index| crate::scheduler::ScheduledLane {
                request: requests[index].0,
                start_position: 0,
                tokens: 1,
            })
            .into(),
    };

    for indexing in [
        InputIndexing::SubmissionRow,
        InputIndexing::ActiveRow,
        InputIndexing::RequestRow,
    ] {
        let mut indexed_config = config.clone();
        for graph in &mut indexed_config.contract.graphs {
            if let Some(binding) = graph
                .inputs
                .iter_mut()
                .find(|binding| binding.buffer == "request_gain")
            {
                binding.indexing = indexing;
            }
        }
        let mut inputs = Inputs::new(&indexed_config, &manifest).unwrap();
        admissions[3]
            .as_mut()
            .unwrap()
            .core_parameters
            .insert("gain".into(), 0.5);
        assert!(
            pack_inputs(&mut inputs, &indexed_config, &scheduler, &step, &admissions).is_err()
        );
        admissions[3]
            .as_mut()
            .unwrap()
            .core_parameters
            .insert("gain".into(), 0.75);
        pack_inputs(&mut inputs, &indexed_config, &scheduler, &step, &admissions).unwrap();

        let uploads = inputs
            .uploads()
            .into_iter()
            .filter(|upload| upload.buffer == "request_gain")
            .collect::<Vec<_>>();
        assert_eq!(
            uploads.len(),
            if indexing == InputIndexing::SubmissionRow {
                1
            } else {
                2
            }
        );
        let mut actual = vec![0xa5; config.limits.request_capacity() * 4];
        for upload in uploads {
            let end = upload.offset + upload.bytes.len();
            actual[upload.offset..end].copy_from_slice(upload.bytes);
        }
        let mut expected = vec![0xa5; actual.len()];
        let destinations = match indexing {
            InputIndexing::SubmissionRow => {
                expected.fill(0);
                [0, 1]
            }
            InputIndexing::ActiveRow => [0, 1],
            InputIndexing::RequestRow => [3, 1],
            InputIndexing::Scalar | InputIndexing::PackedToken => unreachable!(),
        };
        for (destination, value) in destinations.into_iter().zip([0.75f32, 0.25]) {
            expected[destination * 4..(destination + 1) * 4]
                .copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(actual, expected, "{indexing:?}");
    }
}

#[test]
fn admission_histogram_seed_and_partial_page_uploads_preserve_native_semantics() {
    let config = config();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&self::manifest(&config).graphs)
        .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 65],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters {
            seed: u64::MAX,
            temperature: 1.,
            ..Default::default()
        },
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: vec![7; 65],
        data: PromptData {
            positions: (0..65).map(|p| [p; 3]).collect(),
            vision_token_indices: vec![-1; 65],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    admissions[0].as_ref().unwrap().validate(&config).unwrap();
    let mut inputs = Inputs::new(&config, &manifest(&config)).unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert_state_bindings(&inputs, &scheduler, &step);
    let uploads = inputs.uploads();
    let seed = uploads
        .iter()
        .find(|u| u.buffer == "admission_seed_bits")
        .unwrap();
    assert_eq!(seed.bytes, &[255; 8]);
    let histogram = uploads
        .iter()
        .find(|u| u.buffer == "admission_histogram")
        .unwrap();
    assert_eq!(
        i32::from_le_bytes(histogram.bytes[28..32].try_into().unwrap()),
        65
    );
    for ignore_eos in [false, true, false] {
        admissions[0].as_mut().unwrap().ignore_eos = ignore_eos;
        crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
        assert_state_bindings(&inputs, &scheduler, &step);
        let uploads = inputs.uploads();
        let count = uploads
            .iter()
            .find(|upload| upload.buffer == "admission_eos_count")
            .unwrap();
        assert_eq!(
            i32::from_le_bytes(count.bytes.try_into().unwrap()),
            if ignore_eos { 0 } else { 2 }
        );
        let ids = uploads
            .iter()
            .find(|upload| upload.buffer == "admission_eos_token_ids")
            .unwrap();
        assert_eq!(
            i64::from_le_bytes(ids.bytes[..8].try_into().unwrap()),
            248046
        );
        assert_eq!(config.eos_token_ids, [248046, 248044]);
    }
    let mut initialized = vec![CompletionRecord::default(); 4];
    initialized[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &initialized, Default::default())
        .unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert_state_bindings(&inputs, &scheduler, &step);
    assert_eq!(
        inputs
            .uploads()
            .iter()
            .find(|u| u.buffer == "page_tables")
            .unwrap()
            .bytes
            .len(),
        8
    );
    let mut records = vec![CompletionRecord::default(); 4];
    records[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 2,
        consumed_tokens: 65,
        generated_tokens: 1,
        token_id: 9,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(2), &records, Default::default())
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(4)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert_state_bindings(&inputs, &scheduler, &step);
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "page_tables"));
    assert!(
        !inputs
            .uploads()
            .iter()
            .any(|u| u.buffer == "token_ids" || u.buffer == "admission_histogram")
    );
}

#[test]
#[cfg(any(feature = "runtime-core", feature = "frontend"))]
fn large_prefill_uploads_preserve_token_position_and_image_indices_without_tail_padding() {
    let mut config = config();
    let image_contract: PreparedContract =
        serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json")).unwrap();
    config.contract.vision = image_contract.vision;
    config.contract.frontend = image_contract.frontend;
    config.limits.max_sequence_tokens = 8192;
    config.prepared_sequence_tokens = 8192;
    config.limits.prefill_chunk_size = 4096;
    config.limits.pages = 128;
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&self::manifest(&config).graphs)
        .unwrap();
    let prompt: Vec<u32> = (0..4113).collect();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: prompt.clone(),
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 4,
        data: PromptData {
            positions: prompt.iter().map(|&token| [token as i64; 3]).collect(),
            vision_token_indices: prompt
                .iter()
                .map(|&token| if token % 2 == 0 { token as i32 } else { -1 })
                .collect(),
            ..Default::default()
        },
        prompt,
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();
    let mut inputs = Inputs::new(&config, &manifest(&config)).unwrap();
    for (sequence, start, count, capacity) in [(2, 0, 4096, 4096), (3, 4096, 17, 4096)] {
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.lanes[0].tokens, step.token_capacity),
            (count, capacity)
        );
        scheduler.commit(&step, Fence(sequence)).unwrap();
        crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
        assert_state_bindings(&inputs, &scheduler, &step);
        let uploads = inputs.uploads();
        let bytes = |name| {
            uploads
                .iter()
                .find(|upload| upload.buffer == name)
                .unwrap()
                .bytes
        };
        let tokens: Vec<u8> = (start..start + count)
            .flat_map(|id| (id as i64).to_le_bytes())
            .collect();
        let positions: Vec<u8> = (start..start + count)
            .flat_map(|id| [id as i64; 3])
            .flat_map(i64::to_le_bytes)
            .collect();
        let image_indices: Vec<u8> = (start..start + count)
            .map(|id| if id % 2 == 0 { id as i32 } else { -1 })
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(bytes("token_ids"), tokens);
        assert_eq!(bytes("prefill_positions"), positions);
        assert_eq!(bytes("vision_token_indices"), image_indices);
        assert_eq!(bytes("vision_feature_slot"), (-1i32).to_le_bytes());
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens: (start + count) as i64,
            generated_tokens: i64::from(sequence == 3),
            token_id: if sequence == 3 { 77 } else { -1 },
            status: 1,
            ..Default::default()
        };
        scheduler
            .complete(Fence(sequence), &records, Default::default())
            .unwrap();
    }
}

#[test]
fn admission_rejects_nonfinite_parameters_and_inconsistent_positions() {
    assert!(
        SamplingParameters {
            temperature: f32::NAN,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        SamplingParameters {
            top_p: f32::from_bits(1),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        SamplingParameters {
            temperature: 1.,
            top_k: -1,
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
}

fn assert_state_bindings(
    inputs: &Inputs,
    scheduler: &RequestScheduler,
    step: &crate::scheduler::ScheduledStep,
) {
    let uploads = inputs.uploads();
    for lane in &step.lanes {
        let request = scheduler.request(lane.request).unwrap();
        let binding = uploads
            .iter()
            .find(|upload| {
                upload.buffer == "request_state_rows"
                    && upload.offset == lane.request.slot as usize * 64
            })
            .unwrap();
        let rows: Vec<_> = binding
            .bytes
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[0], request.state_slot.0 as i64);
        for column in 0..scheduler.execution_rows() {
            assert_eq!(rows[column], request.state_slot.0 as i64 + column as i64);
        }
        assert!(
            rows[scheduler.execution_rows()..]
                .iter()
                .all(|row| *row == 0)
        );
    }
}

fn retain_prompt(s: &mut RequestScheduler, fence: u64) {
    let step = s.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Snapshot);
    s.commit(&step, Fence(fence)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        let request = s.request(lane.request).unwrap();
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: request.consumed_tokens as i64,
            generated_tokens: request.generated_tokens as i64,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
    }
    s.complete(Fence(fence), &records, Default::default())
        .unwrap();
}

#[test]
fn completion_frontiers_follow_declared_history_cursor() {
    let config = config();
    let mut contract = config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Speculative)
        .unwrap()
        .clone();
    let mut record = CompletionRecord {
        consumed_tokens: 65,
        token_id: 7,
        status: 1,
        vector: Some(crate::execution::TokenVector {
            emitted_count: 1,
            tokens: vec![7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            draft_cache_consumed: 64,
            ..Default::default()
        }),
        ..Default::default()
    };
    validate_completion(&config, &contract, GraphKind::Speculative, &record).unwrap();
    record.vector.as_mut().unwrap().draft_cache_consumed = 65;
    assert!(validate_completion(&config, &contract, GraphKind::Speculative, &record).is_err());
    contract.draft_cursor.as_mut().unwrap().lag_tokens = 0;
    validate_completion(&config, &contract, GraphKind::Speculative, &record).unwrap();
    contract.draft_cursor = None;
    assert!(validate_completion(&config, &contract, GraphKind::Speculative, &record).is_err());
    record.vector.as_mut().unwrap().draft_cache_consumed = -1;
    validate_completion(&config, &contract, GraphKind::Speculative, &record).unwrap();
    record.vector.as_mut().unwrap().tokens[0] = config.contract.vocabulary as i64;
    assert!(validate_completion(&config, &contract, GraphKind::Speculative, &record).is_err());
}

#[test]
fn invalid_sources_and_storage_views_reject_before_packing() {
    let config = config();
    let manifest = manifest(&config);
    for mutate in [
        (|c: &mut PreparedContract| c.graphs[0].inputs[0].source = ValueSource::PendingToken)
            as fn(&mut PreparedContract),
        |c| c.graphs[0].inputs[0].indexing = InputIndexing::Scalar,
        |c| c.graphs[0].state[0].view.nbytes = 33,
        |c| c.graphs[0].state[0].view.stride = 64,
        |c| c.graphs[0].state_rows_per_request = 0,
        |c| c.graphs[0].kind = GraphOperation::Vision,
        |c| c.graphs[0].inputs[0].buffer = "absent".into(),
        |c| c.cache.page_tables.clear(),
        |c| c.graphs[0].state.clear(),
    ] {
        let mut bad = config.clone();
        mutate(&mut bad.contract);
        assert!(Inputs::new(&bad, &manifest).is_err());
    }
    let mut missing_producer = config.clone();
    for graph in &mut missing_producer.contract.graphs {
        if graph.kind == GraphOperation::Init {
            graph.state.retain(|s| s.view.buffer != "pending");
        }
    }
    assert!(Inputs::new(&missing_producer, &manifest).is_err());
    for strides in [vec![], vec![usize::MAX]] {
        let mut malformed = manifest.clone();
        malformed
            .buffers
            .iter_mut()
            .find(|buffer| buffer.name == "pending")
            .unwrap()
            .strides = strides;
        assert!(Inputs::new(&config, &malformed).is_err());
    }
}

#[cfg(feature = "server")]
#[test]
fn enum_values_and_unknown_contract_fields_fail_closed() {
    let contract = testing::metadata();
    let original = serde_json::to_value(&contract).unwrap();
    for value in [0, -1, 999] {
        let mut invalid = original.clone();
        invalid["graphs"][0]["inputs"][0]["source"] = value.into();
        assert!(serde_json::from_value::<PreparedContract>(invalid).is_err());
        let mut invalid = original.clone();
        invalid["graphs"][0]["kind"] = value.into();
        assert!(serde_json::from_value::<PreparedContract>(invalid).is_err());
    }
    let mut invalid = original;
    invalid["supports_page_growth"] = true.into();
    assert!(serde_json::from_value::<PreparedContract>(invalid).is_err());
}

#[test]
fn host_feedback_is_derived_from_inputs_without_model_identity() {
    let mut config = config();
    assert!(scheduler_capabilities_with_manifest(&config, &manifest(&config)).unwrap().completion_inputs.is_empty());
    for graph in &mut config.contract.graphs {
        if graph.kind == GraphOperation::Decode {
            graph.inputs.push(testing::binding(
                "sampled_ids",
                ValueSource::PendingToken,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
            graph.pending_token = None;
        }
    }
    assert_eq!(
        scheduler_capabilities_with_manifest(&config, &manifest(&config)).unwrap().completion_inputs,
        config.contract.graphs.iter().filter(|graph| graph.kind == GraphOperation::Decode).map(|graph| {
            let descriptor = manifest(&config).graphs.into_iter().find(|descriptor| descriptor.name == graph.graph).unwrap();
            ((GraphKind::Decode, descriptor.batch_capacity, 0, 1, 0, 0), vec!["sampled_ids".to_owned()])
        }).collect::<Vec<_>>()
    );
    config.model_id = "unregistered-family".into();
    assert_eq!(
        scheduler_capabilities_with_manifest(&config, &manifest(&config)).unwrap().completion_inputs,
        config.contract.graphs.iter().filter(|graph| graph.kind == GraphOperation::Decode).map(|graph| {
            let descriptor = manifest(&config).graphs.into_iter().find(|descriptor| descriptor.name == graph.graph).unwrap();
            ((GraphKind::Decode, descriptor.batch_capacity, 0, 1, 0, 0), vec!["sampled_ids".to_owned()])
        }).collect::<Vec<_>>()
    );
}

#[test]
fn packing_follows_value_bindings_after_buffers_and_model_are_renamed() {
    let config = config();
    let manifest = manifest(&config);
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&manifest.graphs)
        .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 65],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: true,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters {
            seed: u64::MAX,
            ..Default::default()
        },
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: vec![7; 65],
        data: PromptData {
            positions: (0..65).map(|p| [p; 3]).collect(),
            ..Default::default()
        },
        grammar: AdmissionGrammar::Masked(vec![i32::MIN; config.contract.vocabulary.div_ceil(32)]),
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    let mut original = Inputs::new(&config, &manifest).unwrap();
    pack_inputs(&mut original, &config, &scheduler, &step, &admissions).unwrap();
    let rename = |name: &str| format!("prepared_{name}");
    let mut changed = config.clone();
    changed.model_id = "independent-recipe".into();
    for graph in &mut changed.contract.graphs {
        for input in &mut graph.inputs {
            input.buffer = rename(&input.buffer);
        }
        for state in &mut graph.state {
            state.view.buffer = rename(&state.view.buffer);
        }
        if let Some(cursor) = &mut graph.draft_cursor {
            cursor.state.buffer = rename(&cursor.state.buffer);
        }
        if let Some(pending) = &mut graph.pending_token {
            pending.buffer = rename(&pending.buffer);
        }
    }
    for view in &mut changed.contract.cache.page_tables {
        view.buffer = rename(&view.buffer);
    }
    for region in &mut changed.contract.cache.regions {
        region.storage.buffer = rename(&region.storage.buffer);
    }
    let mut changed_manifest = manifest.clone();
    let reserved = |name: &str| {
        matches!(
            name,
            "frame_index" | "submission_sequence" | "completion_records"
        )
    };
    for buffer in &mut changed_manifest.buffers {
        if !reserved(&buffer.name) {
            buffer.name = rename(&buffer.name);
        }
    }
    for graph in &mut changed_manifest.graphs {
        for binding in &mut graph.input_bindings {
            if !reserved(&binding.buffer_name) {
                binding.buffer_name = rename(&binding.buffer_name);
            }
        }
    }
    let mut renamed = Inputs::new(&changed, &changed_manifest).unwrap();
    pack_inputs(&mut renamed, &changed, &scheduler, &step, &admissions).unwrap();
    let expected: Vec<_> = original
        .uploads()
        .iter()
        .map(|u| (rename(u.buffer), u.offset, u.bytes.to_vec()))
        .collect();
    let actual: Vec<_> = renamed
        .uploads()
        .iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn legacy_copy_bindings_pack_neutral_sentinels_without_copy_proposals() {
    let mut config = config();
    config.speculative_widths = (1..=8).collect();
    config.speculative_fixed_width = Some(8);
    add_copy_inputs(&mut config);
    let mut manifest = manifest(&config);
    manifest
        .graphs
        .retain(|graph| graph.kind != GraphKind::Prefill || graph.batch_capacity == 1);
    for (index, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }
    catalog::validate(&config, &manifest).unwrap();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    scheduler
        .enable_speculation(&config.speculative_widths)
        .unwrap();
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 65],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    let mut completed = vec![CompletionRecord::default(); 4];
    completed[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        token_id: -1,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &completed, Default::default())
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[0] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 16,
        prompt: vec![7; 65],
        data: PromptData {
            positions: (0..65).map(|p| [p; 3]).collect(),
            vision_token_indices: vec![-1; 65],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    completed[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 2,
        consumed_tokens: 65,
        generated_tokens: 1,
        token_id: 7,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(2), &completed, Default::default())
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Speculative);
    assert_eq!(step.token_capacity, 8);
    scheduler.commit(&step, Fence(4)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploads = inputs.uploads();
    let bytes = |name| uploads.iter().find(|u| u.buffer == name).unwrap().bytes;
    let i64s = |name| {
        bytes(name)
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let i32s = |name| {
        bytes(name)
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    assert_eq!(i64s("copy_token_ids"), [-1; 7]);
    assert_eq!(i32s("copy_token_count"), [0]);
    assert_eq!(i64s("copy_expected_consumed"), [-1]);
    assert_eq!(i64s("copy_generation"), [0]);
    assert_eq!(i32s("copy_grammar_mask_count"), [0]);
    assert!(!uploads.iter().any(|u| u.buffer == "copy_grammar_mask"));
}

fn add_copy_inputs(config: &mut ModelConfig) {
    use InputIndexing::RequestRow;
    use ValueSource::*;
    for graph in &mut config.contract.graphs {
        if graph.kind != GraphOperation::Speculative {
            continue;
        }
        for (name, source) in [
            ("copy_token_ids", CopyTokenIds),
            ("copy_token_count", CopyTokenCount),
            ("copy_expected_consumed", CopyConsumedTokens),
            ("copy_generation", CopyGeneration),
            ("copy_grammar_mask", CopyGrammarMask),
            ("copy_grammar_mask_count", CopyGrammarCount),
        ] {
            graph
                .inputs
                .push(testing::binding(name, source, RequestRow, 0, 0));
        }
    }
}

#[test]
fn mixed_native_uploads_pack_prompt_after_the_decode_extent_and_sample_only_eligible_rows() {
    for width in [1, 3] {
        let mut config = config();
        if width > 1 {
            config.speculative_widths = vec![1, 3];
        }
        let m = mixed_manifest(&mut config, width);
        let mut scheduler = RequestScheduler::new(
            config.identity,
            config.limits,
            scheduler_capabilities(&config),
        )
        .unwrap();
        scheduler
            .enable_speculation(&config.speculative_widths)
            .unwrap();
        scheduler
            .mixed_graphs(&[(2, width, 64), (2, width, 128)])
            .unwrap();
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        let mut admit = |scheduler: &mut RequestScheduler, count: usize, token: u32| {
            let prompt = vec![token; count];
            let h = scheduler
                .admit(RequestSpec {
                    prompt: prompt.clone(),
                    message_boundaries: vec![],
                    conditioning: vec![],
                    max_new_tokens: 16,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            admissions[h.slot as usize] = Some(Admission {
                handle: h,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 16,
                prompt,
                data: PromptData {
                    positions: (0..count).map(|p| [p as i64; 3]).collect(),
                    vision_token_indices: vec![-1; count],
                    ..Default::default()
                },
                grammar: AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
            h
        };
        let d = admit(&mut scheduler, 65, 7);
        for (fence, kind, consumed, generated, token) in [
            (1, GraphKind::Init, 0, 0, -1),
            (2, GraphKind::Prefill, 65, 1, 7),
        ] {
            let plan = scheduler.phase_plan(kind, Some(d));
            scheduler.commit(&plan, Fence(fence)).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            records[d.slot as usize] = CompletionRecord {
                generation: d.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: consumed,
                generated_tokens: generated,
                token_id: token,
                status: 1,
                ..Default::default()
            };
            scheduler
                .complete(Fence(fence), &records, Default::default())
                .unwrap();
        }
        retain_prompt(&mut scheduler, 3);
        let p = admit(&mut scheduler, 129, 11);
        let init = scheduler.phase_plan(GraphKind::Init, Some(p));
        scheduler.commit(&init, Fence(4)).unwrap();
        let mut records = vec![CompletionRecord::default(); 4];
        records[p.slot as usize] = CompletionRecord {
            generation: p.generation as i64,
            submission_sequence: 4,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        scheduler
            .complete(Fence(4), &records, Default::default())
            .unwrap();
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed);
        assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(1));
        scheduler.commit(&plan, Fence(5)).unwrap();
        let mut inputs = Inputs::new(&config, &m).unwrap();
        crate::model::pack_inputs(&mut inputs, &config, &scheduler, &plan, &admissions).unwrap();
        let uploads = inputs.uploads();
        let integers = |name: &str| {
            uploads
                .iter()
                .find(|u| u.buffer == name)
                .unwrap()
                .bytes
                .chunks_exact(4)
                .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(integers("prefill_row"), [1]);
        assert_eq!(integers("vision_feature_slot"), [-1]);
        assert_eq!(integers("query_lengths"), [width as i32, 64, 0, 0]);
        assert_eq!(integers("sample_enabled"), [1, 0, 0, 0]);
        assert_eq!(
            uploads
                .iter()
                .filter(|u| u.buffer == "query_lengths")
                .count(),
            1
        );
        for (name, bytes_per_token) in [
            ("token_ids", 8),
            ("prefill_positions", 24),
            ("vision_token_indices", 4),
        ] {
            let upload = uploads.iter().find(|u| u.buffer == name).unwrap();
            assert_eq!(upload.offset, width * bytes_per_token);
            assert_eq!(upload.bytes.len(), 64 * bytes_per_token);
        }
        let tokens = uploads.iter().find(|u| u.buffer == "token_ids").unwrap();
        assert!(
            tokens
                .bytes
                .chunks_exact(8)
                .all(|v| i64::from_le_bytes(v.try_into().unwrap()) == 11)
        );
        let mut wrong = (*plan).clone();
        wrong.mixed.as_mut().unwrap().prefill_row = Some(0);
        assert!(
            crate::model::pack_inputs(&mut inputs, &config, &scheduler, &wrong, &admissions)
                .is_err()
        );
    }
}

fn mixed_manifest(config: &mut ModelConfig, width: usize) -> crate::execution::ExecutionManifest {
    use crate::execution::{BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode};
    let mut manifest = manifest(config);
    let address = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(8);
    manifest.buffers.push(BufferDescriptor {
        name: "prefill_row".into(),
        address,
        nbytes: 4,
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
    });
    let mut bindings = manifest
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill)
        .unwrap()
        .input_bindings
        .clone();
    bindings.push(InputBinding {
        buffer_name: "prefill_row".into(),
        host_offset: manifest.input_frame_bytes,
        nbytes: 4,
    });
    manifest.input_frame_bytes += 8;
    let prefill = config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Prefill)
        .unwrap()
        .clone();
    let decode = config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Decode)
        .unwrap()
        .clone();
    for capacity in [64, 128] {
        let name = format!("mixed-{capacity}");
        let mut semantics = prefill.clone();
        semantics.graph = name.clone();
        semantics.kind = GraphOperation::Mixed;
        semantics.pending_token = decode.pending_token.clone();
        semantics.inputs.push(testing::binding(
            "prefill_row",
            ValueSource::PrefillRow,
            InputIndexing::Scalar,
            0,
            -1,
        ));
        config.contract.graphs.push(semantics);
        manifest.graphs.push(GraphDescriptor { tuned_bindings: vec![], confidence_width: 0, draft_tokens: 0,
            packed_token_capacity: 0,
            output_bindings: vec![],
            grammar_delivery: false,
            name,
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 2,
            token_capacity: width,
            prefill_capacity: capacity,
            estimated_duration_ns: if capacity == 64 { 1 } else { 10_000_000 },
            input_bindings: bindings.clone(),
        });
    }
    manifest
}

#[test]
fn state_transfer_and_resume_upload_fixture() {
    let config = config();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    let mut manifest = manifest(&config);
    // Keep transfer copies within the default checkpoint work allowance.
    for graph in &mut manifest.graphs {
        if graph.kind == GraphKind::Snapshot {
            graph.estimated_duration_ns = 1;
        }
    }
    scheduler.prefill_graphs(&[config.limits.prefill_chunk_size]).unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    for cycle in 0..2 {
        let prompt = vec![7; 64];
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: prompt.clone(),
                conditioning: vec![],
                max_new_tokens: 2,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 2,
            prompt,
            data: PromptData {
                positions: (0..64).map(|i| [i, i + 1, i + 2]).collect(),
                vision_token_indices: vec![-1; 64],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        for (offset, kind, consumed, generated, token, status) in if cycle == 0 {
            vec![
                (1, GraphKind::Init, 0, 0, -1, 1),
                (2, GraphKind::Prefill, 64, 1, 7, 1),
                (3, GraphKind::Snapshot, 64, 1, -1, 1),
                (4, GraphKind::Decode, 65, 2, 8, 2),
                (5, GraphKind::Snapshot, 65, 2, -1, 1),
            ]
        } else {
            vec![
                (1, GraphKind::Restore, 64, 0, -1, 1),
                (2, GraphKind::Resume, 64, 1, 7, 1),
                (3, GraphKind::Decode, 65, 2, 8, 2),
                (4, GraphKind::Snapshot, 65, 2, -1, 1),
            ]
        } {
            let fence = Fence(cycle * 5 + offset);
            let step = scheduler.plan().unwrap_or_else(|| {
                let request = scheduler.request(handle).unwrap();
                panic!("missing {kind:?} in cycle {cycle}: phase {:?}, accounting {:?}",
                    request.phase, request.checkpoint_accounting());
            });
            assert_eq!(step.kind, kind);
            scheduler.commit(&step, fence).unwrap();
            crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions)
                .unwrap();
            assert_state_bindings(&inputs, &scheduler, &step);
            assert!(!inputs.uploads().is_empty());
            if matches!(
                kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
            ) {
                let uploads = inputs.uploads();
                let values = |name| {
                    uploads
                        .iter()
                        .find(|u| u.buffer == name)
                        .unwrap()
                        .bytes
                        .chunks_exact(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(values("state_expected_consumed"), [consumed, -1, -1, -1]);
                if kind == GraphKind::Snapshot {
                    assert_eq!(values("state_source_slots"), [1, 0, 0, 0]);
                    assert_eq!(
                        values("state_destination_slots")[0],
                        scheduler
                            .snapshot_slot(
                                scheduler.request(handle).unwrap().snapshot_destination()
                            )
                            .0 as i64
                    );
                }
            }
            let mut records = vec![CompletionRecord::default(); 4];
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: consumed,
                generated_tokens: generated,
                token_id: token,
                status,
                ..Default::default()
            };
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(step.estimated_duration_ns());
            scheduler.complete(fence, &records, timing).unwrap();
        }
        scheduler.finish(handle).unwrap();
    }
}

#[cfg(feature = "images")]
#[test]
fn vision_upload_selects_source_image_independently_of_destination_feature_offset() {
    use crate::frontend::images::{ImageGeometry, ProcessedImages};
    let mut config = config();
    config.contract =
        serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json")).unwrap();
    let images = ProcessedImages {
        pixel_values: (0..8 * 1536).map(|i| (i as f32 - 71.) / 32.).collect(),
        geometry: (0..2)
            .map(|_| ImageGeometry {
                height: 32,
                width: 32,
                grid_thw: [1, 2, 2],
                patches: 4,
                tokens: 1,
            })
            .collect(),
        position_ids: (0..8).map(|i| [i, i + 1]).collect(),
        interpolation_indices: (0..8).map(|i| [i, i + 1, i + 2, i + 3]).collect(),
        interpolation_weights: vec![[0.25; 4]; 8],
        cu_seqlens: vec![0, 4, 8],
    };
    for (image, destination) in [(0, 0), (1, 1), (1, 0)] {
        let staging = crate::frontend::images::packing::prepare(
            &config,
            crate::scheduler::RequestHandle {
                slot: 3,
                generation: 19,
            },
            &images,
            image,
            destination,
        )
        .unwrap();
        let uploads = staging.uploads();
        assert_eq!(
            uploads
                .iter()
                .find(|u| u.buffer == "vision_feature_offset")
                .unwrap()
                .bytes,
            (destination as i32).to_le_bytes()
        );
        let pixels = uploads
            .iter()
            .find(|u| u.buffer == "vision_pixel_values")
            .unwrap();
        assert_eq!(
            pixels.bytes,
            images.pixel_values[image * 4 * 1536..(image + 1) * 4 * 1536]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(feature = "images")]
#[test]
fn legacy_bracketed_core_omitting_patch_features_loads_and_stages_1176_wide_pixels() {
    use crate::execution::{BufferDescriptor, Dtype, GraphDescriptor, GraphKind, InputBinding, SamplingMode};
    use crate::frontend::images::{ImageGeometry, ProcessedImages};
    use crate::model::contract::{
        GraphContract, GraphOperation, ImageLayoutKind, ImagePreparationKind, ImageTokenLayout,
        InputIndexing, PreparedContract, ValueBinding, ValueSource,
    };

    let mut base_config = config();
    base_config
        .contract
        .graphs
        .retain(|g| g.kind != GraphOperation::Prefill || g.graph == "Prefill-1-1");
    let mut base_manifest = manifest(&base_config);
    let mut contract = base_config.contract.clone();
    contract.vision = VisionCapabilities {
        feature_slots: 1,
        features_per_request: 4,
        max_images: 1,
        patches_per_feature: 4,
        patch_capacities: vec![16],
        patch_features: 0,
    };
    contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
    contract.frontend.image_preparation = Some(ImagePreparationKind::PatchMerge);
    contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: 42,
        span: None,
    });
    let scalar_binding = |name: &str, source: ValueSource, tensor: &str| ValueBinding {
        buffer: name.into(),
        source,
        indexing: InputIndexing::Scalar,
        value_offset: 0,
        padding: 0,
        tensor: tensor.into(),
        parameter: String::new(),
    };
    contract.graphs.push(GraphContract {
        graph: "vision-1-16".into(),
        kind: GraphOperation::Vision,
        state_rows_per_request: 1,
        inputs: vec![
            scalar_binding("vision_slot", ValueSource::RequestSlot, ""),
            scalar_binding("vision_generation", ValueSource::RequestGeneration, ""),
            scalar_binding("vision_feature_slot", ValueSource::ImageFeatureSlot, ""),
            scalar_binding("vision_pixel_values", ValueSource::ImageTensor, "vision_pixel_values"),
            scalar_binding("vision_position_ids", ValueSource::ImageTensor, "vision_position_ids"),
            scalar_binding("vision_cu_seqlens", ValueSource::ImageTensor, "vision_cu_seqlens"),
            scalar_binding("vision_num_patches", ValueSource::ImageTensor, "vision_num_patches"),
            scalar_binding("vision_num_features", ValueSource::ImageTensor, "vision_num_features"),
            scalar_binding("vision_feature_offset", ValueSource::ImageTensor, "vision_feature_offset"),
        ],
        state: vec![],
        outputs: vec![],
        pending_token: None,
        draft_cursor: None,
        tuned_bindings: vec![],
        embedding_tables: vec![],
    });

    // Simulate a legacy core JSON that predates `vision.patch_features`.
    let mut json = serde_json::to_value(&contract).unwrap();
    json["vision"].as_object_mut().unwrap().remove("patch_features");
    let decoded: PreparedContract = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.vision.patch_features, 0);

    let mut legacy_config = base_config;
    legacy_config.contract = decoded;

    let build_manifest = |pixel_rows: usize, pixel_width: usize| {
        let mut m = base_manifest.clone();
        let mut address = m
            .buffers
            .iter()
            .map(|b| (b.address + b.nbytes).next_multiple_of(8))
            .max()
            .unwrap_or(0x10000);
        let mut host = m.input_frame_bytes;
        let frame_offset = m.graphs[0].input_bindings[0].clone();
        let seq_offset = m.graphs[0].input_bindings[1].clone();
        let mut bindings = vec![frame_offset, seq_offset];
        for (name, dtype, shape) in [
            ("vision_slot", Dtype::Int64, vec![1]),
            ("vision_generation", Dtype::Int64, vec![1]),
            ("vision_feature_slot", Dtype::Int32, vec![1]),
            ("vision_pixel_values", Dtype::Float32, vec![pixel_rows, pixel_width]),
            ("vision_position_ids", Dtype::Int64, vec![16, 2]),
            ("vision_cu_seqlens", Dtype::Int32, vec![2]),
            ("vision_num_patches", Dtype::Int32, vec![1]),
            ("vision_num_features", Dtype::Int32, vec![1]),
            ("vision_feature_offset", Dtype::Int32, vec![1]),
        ] {
            if let Some(existing) = m
                .graphs
                .iter()
                .flat_map(|g| &g.input_bindings)
                .find(|b| b.buffer_name == name)
                .cloned()
            {
                bindings.push(existing);
                continue;
            }
            let nbytes = shape.iter().product::<usize>() * dtype.size();
            let mut stride = 1;
            let mut strides: Vec<_> = shape
                .iter()
                .rev()
                .map(|n| {
                    let s = stride;
                    stride *= n;
                    s
                })
                .collect();
            strides.reverse();
            m.buffers.push(BufferDescriptor {
                name: name.into(),
                address,
                nbytes,
                dtype,
                shape,
                strides,
            });
            bindings.push(InputBinding {
                buffer_name: name.into(),
                host_offset: host,
                nbytes,
            });
            address += nbytes.next_multiple_of(8);
            host += nbytes.next_multiple_of(8);
        }
        m.input_frame_bytes = host;
        let next_handle = m.graphs.iter().map(|g| g.handle).max().unwrap_or(0) + 1;
        m.graphs.push(GraphDescriptor {
            name: "vision-1-16".into(),
            kind: GraphKind::Vision,
            sampling_mode: SamplingMode::General,
            handle: next_handle,
            batch_capacity: 1,
            token_capacity: 16,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1000,
            input_bindings: bindings,
            output_bindings: vec![],
            tuned_bindings: vec![],
            grammar_delivery: false,
        });
        for (index, graph) in m.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        m
    };

    // Legacy 1176-wide Bracketed core loads cleanly through Inputs::new and stages 16 * 1176 floats.
    let legacy_manifest = build_manifest(16, 1176);
    legacy_manifest.validate().unwrap();
    assert!(Inputs::new(&legacy_config, &legacy_manifest).is_ok());
    let images = ProcessedImages {
        pixel_values: (0..16 * 1176).map(|i| i as f32).collect(),
        geometry: vec![ImageGeometry {
            height: 56,
            width: 56,
            grid_thw: [1, 4, 4],
            patches: 16,
            tokens: 4,
        }],
        position_ids: (0..16).map(|i| [i % 4, i / 4]).collect(),
        interpolation_indices: vec![],
        interpolation_weights: vec![],
        cu_seqlens: vec![0, 16],
    };
    let staged = crate::frontend::images::packing::prepare(
        &legacy_config,
        crate::scheduler::RequestHandle { slot: 0, generation: 1 },
        &images,
        0,
        0,
    )
    .unwrap();
    let pixels = staged
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "vision_pixel_values")
        .unwrap();
    assert_eq!(pixels.bytes.len(), 16 * 1176 * 4);

    // Oversized or undersized row width on 1176-wide legacy Bracketed core is rejected, while 32-row padded is accepted.
    assert!(Inputs::new(&legacy_config, &build_manifest(16, 768)).is_err());
    assert!(Inputs::new(&legacy_config, &build_manifest(16, 1536)).is_err());
    let padded_manifest = build_manifest(32, 1176);
    padded_manifest.validate().unwrap();
    assert!(Inputs::new(&legacy_config, &padded_manifest).is_ok());

    // 768-wide Bracketed core accepts [16, 768] and [32, 768] and rejects [16, 1176] and [16, 1536].
    let mut explicit_config = legacy_config.clone();
    explicit_config.contract.vision.patch_features = 768;
    let manifest_768 = build_manifest(16, 768);
    manifest_768.validate().unwrap();
    assert!(Inputs::new(&explicit_config, &manifest_768).is_ok());
    let padded_768 = build_manifest(32, 768);
    padded_768.validate().unwrap();
    assert!(Inputs::new(&explicit_config, &padded_768).is_ok());
    assert!(Inputs::new(&explicit_config, &build_manifest(16, 1176)).is_err());
    assert!(Inputs::new(&explicit_config, &build_manifest(16, 1536)).is_err());

    // Non-square patches_per_feature is rejected at Inputs::new.
    let mut non_square = legacy_config;
    non_square.contract.vision.patches_per_feature = 3;
    non_square.contract.vision.patch_capacities = vec![15];
    base_manifest = build_manifest(16, 1176);
    assert!(Inputs::new(&non_square, &base_manifest).is_err());
}

#[test]
fn vision_capabilities_validate_patch_features_multiple_of_three() {
    let make = |patch_features: usize| VisionCapabilities {
        feature_slots: 1,
        features_per_request: 1024,
        max_images: 4,
        patches_per_feature: 9,
        patch_capacities: vec![36],
        patch_features,
    };
    assert!(make(0).validate().is_ok());
    assert!(make(768).validate().is_ok());
    for invalid in [1usize, 769] {
        let err = make(invalid).validate().unwrap_err().to_string();
        assert!(err.contains("invalid prepared vision capabilities"), "{invalid}: {err}");
    }
}

fn grammar_packing_fixture() -> (
    ModelConfig,
    crate::execution::ExecutionManifest,
    RequestScheduler,
    Vec<Option<Admission>>,
    crate::scheduler::ScheduledStep,
) {
    let mut config = config();
    config.limits.request_slots = 8;
    config.limits.max_active = 8;
    config.limits.pages = 256;
    config.contract.vocabulary = 129280;
    config.contract.input_vocabulary = 129280;
    let mut template = config
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == "Speculative-4-6")
        .unwrap()
        .clone();
    template.graph = "Speculative-8-6".into();
    template.inputs.push(super::testing::binding(
        "pending_input_ids",
        ValueSource::PendingToken,
        InputIndexing::SubmissionRow,
        0,
        0,
    ));
    config.contract.graphs.push(template.clone());
    let mut manifest = manifest(&config);
    let descriptor = manifest
        .graphs
        .iter()
        .find(|g| g.name == template.graph)
        .unwrap()
        .clone();
    for (kind, operation, name) in [
        (GraphKind::Decode, GraphOperation::Decode, "proposal8x6"),
    ] {
        let mut contract = template.clone();
        contract.graph = name.into();
        contract.kind = operation;
        config.contract.graphs.push(contract);
        let mut graph = descriptor.clone();
        graph.name = name.into();
        graph.kind = kind;
        graph.draft_tokens = 0;
        graph.token_capacity = 1;
        graph.packed_token_capacity = 0;
        manifest.graphs.push(graph);
    }
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    let mut admissions = Vec::new();
    let mut lanes = Vec::new();
    for _ in 0..8 {
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: vec![7; 66],
                conditioning: vec![],
                max_new_tokens: 512,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions.push(Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 512,
            prompt: vec![7; 66],
            data: PromptData::default(),
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        }));
        lanes.push(crate::scheduler::ScheduledLane {
            request: handle,
            start_position: 0,
            tokens: 3,
        });
    }
    let step = crate::scheduler::ScheduledStep { draft_tokens: 0,
        kind: GraphKind::Decode,
        batch_capacity: 8,
        token_capacity: 1,
        packed_token_capacity: 0,
        mixed: None,
        requires_feedback: true,
        lanes,
    };
    (config, manifest, scheduler, admissions, step)
}

#[test]
fn grammar_mask_packing_preserves_bits_row_layout_and_transitions() {
    use InputIndexing::*;
    let (config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
    step.lanes = [6, 1, 3].map(|slot| step.lanes[slot].clone()).into();
    let words = config.contract.vocabulary.div_ceil(32);
    for indexing in [RequestRow, ActiveRow, SubmissionRow] {
        let mut config = config.clone();
        for graph in &mut config.contract.graphs {
            for binding in &mut graph.inputs {
                if binding.buffer == "sampling_grammar_mask" {
                    binding.indexing = indexing;
                }
            }
        }
        for kind in [GraphKind::Decode, GraphKind::Speculative] {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            let mut inputs = Inputs::new(&config, &manifest).unwrap();
            // Graph inputs persist between submissions; uploads only change what they cover.
            let mut actual = vec![0xa5; 8 * words * 4];
            let mut expected =
                vec![if indexing == SubmissionRow { 0 } else { 0xa5 }; actual.len()];
            for round in 0..6 {
                if indexing == SubmissionRow {
                    // Submission rows are repacked in full with every step.
                    actual.fill(0xa5);
                    expected.fill(0);
                }
                for (slot, admission) in admissions.iter_mut().enumerate() {
                    admission.as_mut().unwrap().grammar = match (round, slot) {
                        (0, 1) | (1, 6) => AdmissionGrammar::Masked(
                            (0..words)
                                .map(|i| [i32::MIN, i32::MAX, 0, -1][i % 4])
                                .collect(),
                        ),
                        (0, 6) => AdmissionGrammar::Masked(vec![0; words]),
                        (1, 3) => AdmissionGrammar::Masked(vec![1; words]),
                        (3, 1) => AdmissionGrammar::Masked(vec![]),
                        _ => AdmissionGrammar::Disabled,
                    };
                }
                pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
                let mut uploaded = 0;
                for upload in inputs
                    .uploads()
                    .into_iter()
                    .filter(|u| u.buffer == "sampling_grammar_mask")
                {
                    assert!(!upload.bytes.is_empty());
                    uploaded += upload.bytes.len();
                    actual[upload.offset..upload.offset + upload.bytes.len()]
                        .copy_from_slice(upload.bytes);
                }
                if round == 5 && indexing != SubmissionRow {
                    // A repeated unconstrained submission leaves the resident masks in place.
                    assert_eq!(uploaded, 0, "{indexing:?} {kind:?} round {round}");
                }
                for (row, lane) in step.lanes.iter().enumerate() {
                    let slot = lane.request.slot as usize;
                    let destination = if indexing == RequestRow { slot } else { row };
                    let mask = admissions[slot].as_ref().unwrap().grammar.mask();
                    // Empty masks leave the row untouched, including its padding.
                    if mask.is_some_and(<[i32]>::is_empty) {
                        continue;
                    }
                    for word in 0..words {
                        let value = mask.map_or(-1, |m| m[word]);
                        let offset = (destination * words + word) * 4;
                        expected[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                assert_eq!(actual, expected, "{indexing:?} {kind:?} round {round}");
            }
        }
    }
}

#[test]
fn grammar_mask_cache_survives_alternating_graph_indexing() {
    for indexing in [InputIndexing::RequestRow, InputIndexing::ActiveRow] {
        let (mut config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
        for graph in &mut config.contract.graphs {
            for binding in &mut graph.inputs {
                if binding.buffer == "sampling_grammar_mask" {
                    binding.indexing = if graph.kind == GraphOperation::Speculative {
                        InputIndexing::SubmissionRow
                    } else { indexing };
                }
            }
        }
        step.lanes = [6, 1, 3].map(|slot| step.lanes[slot].clone()).into();
        let words = config.contract.vocabulary.div_ceil(32);
        let mut actual = vec![0xa5; 8 * words * 4];
        let mut inputs = Inputs::new(&config, &manifest).unwrap();
        for kind in [GraphKind::Decode, GraphKind::Speculative, GraphKind::Decode] {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            for admission in admissions.iter_mut().flatten() {
                admission.grammar = if kind == GraphKind::Speculative {
                    AdmissionGrammar::Masked(vec![0; words])
                } else {
                    AdmissionGrammar::Disabled
                };
            }
            pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
            for upload in inputs.uploads().into_iter().filter(|u| u.buffer == "sampling_grammar_mask") {
                actual[upload.offset..upload.offset + upload.bytes.len()].copy_from_slice(upload.bytes);
            }
            if kind == GraphKind::Decode {
                for (row, lane) in step.lanes.iter().enumerate() {
                    let destination = if indexing == InputIndexing::RequestRow { lane.request.slot as usize } else { row };
                    assert!(actual[destination * words * 4..(destination + 1) * words * 4].iter().all(|&b| b == 0xff),
                        "{indexing:?}: graph alternation must restore unconstrained mask bytes");
                }
            }
        }
    }
}

#[test]
fn grammar_mask_cache_invalidates_other_bindings_and_graph_writes() {
    for mode in ["missing-input", "offset-input", "state-write"] {
        let (mut config, manifest, scheduler, admissions, mut step) = grammar_packing_fixture();
        let words = config.contract.vocabulary.div_ceil(32);
        let graph = config.contract.graphs.iter_mut().find(|g| g.graph == "Speculative-8-6").unwrap();
        if mode == "missing-input" {
            graph.inputs.retain(|b| b.buffer != "sampling_grammar_mask");
        } else if mode == "offset-input" {
            graph.inputs.iter_mut().find(|b| b.buffer == "sampling_grammar_mask").unwrap().value_offset = 1;
        } else {
            graph.state.push(StateAccess {
                view: StateView { buffer: "sampling_grammar_mask".into(), offset: 0, stride: words * 4, nbytes: words * 4 },
                access: StateAccessKind::Write,
            });
        }
        step.lanes = vec![step.lanes[1].clone()];
        let mut inputs = Inputs::new(&config, &manifest).unwrap();
        let mut actual = vec![0xa5; 8 * words * 4];
        for kind in [GraphKind::Decode, GraphKind::Speculative, GraphKind::Speculative, GraphKind::Decode] {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
            for upload in inputs.uploads().into_iter().filter(|u| u.buffer == "sampling_grammar_mask") {
                actual[upload.offset..upload.offset + upload.bytes.len()].copy_from_slice(upload.bytes);
            }
            if kind == GraphKind::Decode || mode == "state-write" {
                assert!(actual[words * 4..2 * words * 4].iter().all(|&b| b == 0xff), "{mode}: missing unconstrained upload");
            }
            if kind == GraphKind::Speculative {
                // Model execution may overwrite a destination not preserved by
                // its semantic input contract; reproduce that device write.
                actual.fill(0);
            }
        }
    }
}

#[test]
fn grammar_mask_cache_discards_unsubmitted_rows_after_pack_error() {
    let (config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
    let words = config.contract.vocabulary.div_ceil(32);
    step.lanes = [0, 7].map(|slot| step.lanes[slot].clone()).into();
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    admissions[7].as_mut().unwrap().grammar = AdmissionGrammar::Masked(vec![0; words + 1]);
    assert!(pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).is_err());
    admissions[7].as_mut().unwrap().grammar = AdmissionGrammar::Disabled;
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploaded: usize = inputs.uploads().iter().filter(|u| u.buffer == "sampling_grammar_mask").map(|u| u.bytes.len()).sum();
    assert_eq!(uploaded, 2 * words * 4, "the failed pack uploaded neither row");
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "sampling_grammar_mask"));
}

#[test]
#[cfg(any(feature = "runtime-core", feature = "frontend"))]
fn prefill_compacts_execution_feature_indices_and_preserves_admission_metadata() {
    let mut config = config();
    let image_contract: PreparedContract =
        serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json")).unwrap();
    config.contract.vision = image_contract.vision;
    config.contract.frontend = image_contract.frontend;
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&manifest(&config).graphs)
        .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            prompt: vec![7; 4],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
        })
        .unwrap();
    scheduler
        .set_conditioned_features(handle, &[128..192])
        .unwrap();
    let canonical = vec![-1, 128, 129, -1];
    let mut admissions = std::array::from_fn::<_, 4, _>(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 1,
        prompt: vec![7; 4],
        data: PromptData {
            positions: vec![[0; 3]; 4],
            vision_token_indices: canonical.clone(),
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let init = scheduler.plan().unwrap();
    scheduler.commit(&init, Fence(1)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();
    let prefill = scheduler.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    scheduler.commit(&prefill, Fence(2)).unwrap();
    let mut inputs = Inputs::new(&config, &manifest(&config)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &prefill, &admissions).unwrap();
    let uploads = inputs.uploads();
    let indices = uploads
        .iter()
        .find(|upload| upload.buffer == "vision_token_indices")
        .unwrap();
    assert_eq!(
        indices.bytes,
        [-1i32, 0, 1, -1]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        admissions[handle.slot as usize]
            .as_ref()
            .unwrap()
            .data
            .vision_token_indices,
        canonical
    );
}
include!("packed_round_tests.rs");

#[test]
fn committed_generation_cursors_require_feedback_while_unused_prompt_positions_do_not() {
    use crate::execution::{ExecutionTiming, TokenVector};
    for speculative in [false, true] {
        for source in [Some(ValueSource::ConsumedTokens), Some(ValueSource::SnapshotConsumedTokens), None] {
            let mut config = config();
            config.limits.max_active = 1;
            if speculative {
                config.speculative_widths = vec![1, 8];
                config.speculative_fixed_width = Some(8);
            }
            let kind = if speculative { GraphKind::Speculative } else { GraphKind::Decode };
            let operation = if speculative { GraphOperation::Speculative } else { GraphOperation::Decode };
            let width = if speculative { 8 } else { 1 };
            let semantics = config.contract.graphs.iter_mut().find(|graph| graph.kind == operation
                && graph.graph.split('-').nth(1) == Some("1")
                && graph.graph.split('-').nth(2) == Some(if speculative { "8" } else { "1" })).unwrap();
            assert!(semantics.pending_token.is_some());
            if let Some(source) = source {
                semantics.inputs.push(testing::binding("generation_cursor", source, InputIndexing::SubmissionRow, 0, 0));
            }
            semantics.inputs.push(testing::binding("generation_positions", ValueSource::PromptPosition, InputIndexing::PackedToken, 0, 0));
            let mut manifest = manifest(&config);
            manifest.graphs.retain(|graph| graph.batch_capacity == 1
                && if speculative { graph.kind != GraphKind::Decode
                    && (graph.kind != GraphKind::Speculative || [1, 8].contains(&graph.token_capacity)) }
                else { graph.kind != GraphKind::Speculative });
            for (index, graph) in manifest.graphs.iter_mut().enumerate() { graph.handle = index + 1; }
            let names: std::collections::HashSet<_> = manifest.graphs.iter().map(|graph| graph.name.clone()).collect();
            config.contract.graphs.retain(|graph| names.contains(&graph.graph));
            catalog::validate(&config, &manifest).unwrap();
            let mut inputs = Inputs::new(&config, &manifest).unwrap();
            let capabilities = scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
            if source.is_some() {
                assert_eq!(capabilities.completion_inputs,
                    vec![((kind, 1, if speculative { 7 } else { 0 }, width, if speculative { 8 } else { 0 }, 0),
                        vec!["generation_cursor".to_owned()])]);
            } else { assert!(capabilities.completion_inputs.is_empty()); }
            let mut scheduler = RequestScheduler::new(config.identity, config.limits, capabilities).unwrap();
            if speculative {
                scheduler.enable_speculation(&config.speculative_widths).unwrap();
                scheduler.fixed_speculative_width(Some(8)).unwrap();
            }
            scheduler.measured_graph_durations(&manifest.graphs).unwrap();
            let handle = scheduler.admit(RequestSpec { message_boundaries: vec![], prompt: vec![7; 64], conditioning: vec![],
                max_new_tokens: 64, grammar_constrained: false, prompt_logprobs: false, growable_output: false, preserve_message_anchor: false }).unwrap();
            let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
            admissions[handle.slot as usize] = Some(Admission { handle, sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 64, prompt: vec![7; 64], data: PromptData {
                    positions: (0..64).map(|position| [position; 3]).collect(),
                    vision_token_indices: vec![-1; 64], ..Default::default()
                }, grammar: AdmissionGrammar::Disabled, ignore_eos: true, prompt_logprobs: false });
            let mut timing = ExecutionTiming::default();
            timing.gpu_ns[0] = Some(1000);
            let mut sequence = 0;
            let generation = loop {
                let plan = scheduler.plan().unwrap();
                if plan.kind == kind { break plan; }
                sequence += 1;
                let fence = Fence(sequence);
                let live = scheduler.request(handle).unwrap();
                let consumed = if plan.kind.is_prefill() { 64 } else { live.consumed_tokens as i64 };
                let emits = plan.kind.is_prefill() || plan.kind == GraphKind::Resume;
                let mut vector = TokenVector { emitted_count: i64::from(emits), ..Default::default() };
                if emits { vector.tokens[0] = 7; }
                let record = CompletionRecord { generation: handle.generation as i64, submission_sequence: fence.0 as i64,
                    consumed_tokens: consumed, generated_tokens: live.generated_tokens as i64 + i64::from(emits),
                    token_id: if emits { 7 } else { -1 }, status: 1, vector: Some(vector), ..Default::default() };
                scheduler.commit(&plan, fence).unwrap();
                let mut records = vec![CompletionRecord::default(); 4]; records[handle.slot as usize] = record;
                scheduler.complete(fence, &records, timing).unwrap();
            };
            scheduler.observe_execution(&generation, timing);
            let generation = scheduler.plan().unwrap();
            assert_eq!((generation.kind, generation.token_capacity), (kind, width));
            assert_eq!(scheduler.plan_requires_feedback(&generation), source.is_some());
            let before = scheduler.request(handle).unwrap();
            let (consumed, generated) = (before.consumed_tokens, before.generated_tokens);
            let fence = Fence(sequence + 1);
            scheduler.commit(&generation, fence).unwrap();
            pack_inputs(&mut inputs, &config, &scheduler, &generation, &admissions).unwrap();
            let uploads = inputs.uploads();
            assert!(!uploads.iter().any(|upload| upload.buffer == "generation_positions"));
            if source.is_some() {
                let cursor = uploads.iter().find(|upload| upload.buffer == "generation_cursor").unwrap();
                assert_eq!(i64::from_le_bytes(cursor.bytes[..8].try_into().unwrap()), consumed as i64);
                assert!(scheduler.plan().is_none());
                let mut vector = TokenVector { emitted_count: 1, verification_width: width as i64,
                    offered_drafts: generation.lanes[0].tokens as i64 - 1, ..Default::default() };
                vector.tokens[0] = 7;
                let mut records = vec![CompletionRecord::default(); 4];
                records[handle.slot as usize] = CompletionRecord { generation: handle.generation as i64,
                    submission_sequence: fence.0 as i64, consumed_tokens: consumed as i64 + 1,
                    generated_tokens: generated as i64 + 1, token_id: 7, status: 1,
                    vector: Some(vector), ..Default::default() };
                scheduler.complete(fence, &records, timing).unwrap();
                let next = scheduler.plan().unwrap();
                scheduler.commit(&next, Fence(fence.0 + 1)).unwrap();
                pack_inputs(&mut inputs, &config, &scheduler, &next, &admissions).unwrap();
                let uploads = inputs.uploads();
                let cursor = uploads.iter().find(|upload| upload.buffer == "generation_cursor").unwrap();
                assert_eq!(i64::from_le_bytes(cursor.bytes[..8].try_into().unwrap()), consumed as i64 + 1);
            } else {
                let next = scheduler.plan().unwrap();
                assert_eq!(next.lanes[0].request, handle);
                scheduler.commit(&next, Fence(fence.0 + 1)).unwrap();
            }
        }
    }
}

#[test]
fn terminal_prefill_with_committed_cursor_populates_completion_inputs_and_requires_empty_queue() {
    use crate::execution::{ExecutionTiming, TokenVector};
    for source in [
        Some(ValueSource::ConsumedTokens),
        Some(ValueSource::SnapshotConsumedTokens),
        None,
    ] {
        let mut cfg = config();
        cfg.limits.max_active = 1;
        cfg.speculative_widths.clear();
        cfg.speculative_token_capacity = 0;

        let chunk_tokens = cfg.limits.prefill_chunk_size;
        let base_contract = cfg
            .contract
            .graphs
            .iter()
            .find(|g| g.kind == GraphOperation::Prefill && g.graph == "Prefill-1-1")
            .unwrap()
            .clone();
        let mut term_contract = base_contract.clone();
        term_contract.graph = format!("TerminalPrefill-1-{chunk_tokens}");
        term_contract.kind = GraphOperation::TerminalPrefill;
        if let Some(source) = source {
            term_contract.inputs.push(testing::binding(
                "terminal_cursor",
                source,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
        cfg.contract.graphs.push(term_contract);

        let mut m = manifest(&cfg);
        m.graphs.retain(|g| {
            !matches!(
                g.kind,
                GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision
            ) && (g.kind != GraphKind::Prefill
                || (g.batch_capacity == 1 && g.token_capacity == chunk_tokens))
        });
        for (index, graph) in m.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        let names: std::collections::HashSet<_> =
            m.graphs.iter().map(|graph| graph.name.clone()).collect();
        cfg.contract
            .graphs
            .retain(|graph| names.contains(&graph.graph));
        let term_graph = m
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::TerminalPrefill)
            .unwrap()
            .clone();

        catalog::validate(&cfg, &m).unwrap();
        let mut inputs = Inputs::new(&cfg, &m).unwrap();
        let capabilities = scheduler_capabilities_with_manifest(&cfg, &m).unwrap();
        if source.is_some() {
            assert_eq!(
                capabilities.completion_inputs,
                vec![(
                    (
                        GraphKind::TerminalPrefill,
                        term_graph.batch_capacity,
                        term_graph.draft_tokens,
                        term_graph.token_capacity,
                        term_graph.packed_token_capacity,
                        term_graph.prefill_capacity,
                    ),
                    vec!["terminal_cursor".to_owned()],
                )]
            );
        } else {
            assert!(capabilities.completion_inputs.is_empty());
        }

        let prompt_len = chunk_tokens * 2;
        let mut scheduler =
            RequestScheduler::new(cfg.identity, cfg.limits, capabilities).unwrap();
        scheduler.prefill_graphs(&[chunk_tokens]).unwrap();
        scheduler.terminal_prefill_graphs(&[chunk_tokens]).unwrap();
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: vec![7; prompt_len],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt: vec![7; prompt_len],
            data: PromptData {
                positions: (0..prompt_len as i64).map(|position| [position; 3]).collect(),
                vision_token_indices: vec![-1; prompt_len],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: true,
            prompt_logprobs: false,
        });

        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(1000);
        let mut seq = 0u64;
        // Advance past init / state ops until the first non-terminal Prefill chunk.
        let chunk0 = loop {
            let plan = scheduler.plan().unwrap();
            if plan.kind == GraphKind::Prefill {
                break plan;
            }
            seq += 1;
            let fence = Fence(seq);
            scheduler.commit(&plan, fence).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: 0,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                vector: Some(TokenVector::default()),
                ..Default::default()
            };
            scheduler.complete(fence, &records, timing).unwrap();
        };
        assert!(!scheduler.plan_requires_feedback(&chunk0));
        assert!(!scheduler.plan_requires_empty_queue(&chunk0));
        seq += 1;
        let chunk0_fence = Fence(seq);
        scheduler.commit(&chunk0, chunk0_fence).unwrap();

        if source.is_some() {
            // While chunk 0 is in flight, TerminalPrefill binding ConsumedTokens or
            // SnapshotConsumedTokens must require an empty queue and wait for chunk 0.
            assert!(
                scheduler.plan().is_none(),
                "TerminalPrefill with {source:?} must not chain behind an in-flight Prefill chunk"
            );
            let mut records = vec![CompletionRecord::default(); 4];
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: chunk0_fence.0 as i64,
                consumed_tokens: chunk_tokens as i64,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                vector: Some(TokenVector::default()),
                ..Default::default()
            };
            scheduler.complete(chunk0_fence, &records, timing).unwrap();
            let tail = scheduler.plan().unwrap();
            assert_eq!(tail.kind, GraphKind::TerminalPrefill);
            assert!(scheduler.plan_requires_feedback(&tail));
            assert!(scheduler.plan_requires_empty_queue(&tail));
            seq += 1;
            scheduler.commit(&tail, Fence(seq)).unwrap();
            pack_inputs(&mut inputs, &cfg, &scheduler, &tail, &admissions).unwrap();
            let uploads = inputs.uploads();
            let cursor = uploads
                .iter()
                .find(|upload| upload.buffer == "terminal_cursor")
                .unwrap();
            assert_eq!(
                i64::from_le_bytes(cursor.bytes[..8].try_into().unwrap()),
                chunk_tokens as i64
            );
        } else {
            // Control: without completion-dependent inputs, TerminalPrefill chains behind chunk 0.
            let tail = scheduler.plan().unwrap();
            assert_eq!(tail.kind, GraphKind::TerminalPrefill);
            assert!(scheduler.plan_requires_feedback(&tail));
            assert!(!scheduler.plan_requires_empty_queue(&tail));
        }
    }
}

#[test]
fn prompt_lookahead_contract_validation_rejects_malformed_bindings() {
    let base_with_lookahead = || {
        let mut cfg = config();
        for graph in &mut cfg.contract.graphs {
            if graph.kind == GraphOperation::Prefill {
                graph.inputs.push(testing::binding(
                    "lookahead_token_ids",
                    ValueSource::PromptLookaheadToken,
                    InputIndexing::PackedToken,
                    0,
                    0,
                ));
                graph.inputs.push(testing::binding(
                    "lookahead_query_lengths",
                    ValueSource::PromptLookaheadLength,
                    InputIndexing::SubmissionRow,
                    0,
                    0,
                ));
            }
        }
        let m = manifest(&cfg);
        (cfg, m)
    };
    let (ok_cfg, ok_manifest) = base_with_lookahead();
    assert!(Inputs::new(&ok_cfg, &ok_manifest).is_ok());

    // Unpaired lookahead token without length must reject.
    let (mut bad_cfg, bad_manifest) = base_with_lookahead();
    for graph in &mut bad_cfg.contract.graphs {
        if graph.kind == GraphOperation::Prefill {
            graph
                .inputs
                .retain(|b| b.source != ValueSource::PromptLookaheadLength);
        }
    }
    assert!(Inputs::new(&bad_cfg, &bad_manifest).is_err());

    // Lookahead on a decode graph must reject.
    let mut decode_cfg = config();
    for graph in &mut decode_cfg.contract.graphs {
        if graph.kind == GraphOperation::Decode {
            graph.inputs.push(testing::binding(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                InputIndexing::PackedToken,
                0,
                0,
            ));
            graph.inputs.push(testing::binding(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
    }
    let decode_manifest = manifest(&decode_cfg);
    assert!(Inputs::new(&decode_cfg, &decode_manifest).is_err());

    // Wrong buffer name, non-zero padding, or non-Int32 length dtype must reject.
    let (mut bad_name_cfg, _) = base_with_lookahead();
    for graph in &mut bad_name_cfg.contract.graphs {
        if let Some(b) = graph
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::PromptLookaheadToken)
        {
            b.buffer = "wrong_lookahead_name".into();
        }
    }
    let bad_name_manifest = manifest(&bad_name_cfg);
    assert!(Inputs::new(&bad_name_cfg, &bad_name_manifest).is_err());

    let (mut bad_pad_cfg, bad_pad_manifest) = base_with_lookahead();
    for graph in &mut bad_pad_cfg.contract.graphs {
        if let Some(b) = graph
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::PromptLookaheadToken)
        {
            b.padding = -1;
        }
    }
    assert!(Inputs::new(&bad_pad_cfg, &bad_pad_manifest).is_err());

    let (bad_dtype_cfg, mut bad_dtype_manifest) = base_with_lookahead();
    bad_dtype_manifest
        .buffers
        .iter_mut()
        .find(|b| b.name == "lookahead_query_lengths")
        .unwrap()
        .dtype = crate::execution::Dtype::Int64;
    assert!(Inputs::new(&bad_dtype_cfg, &bad_dtype_manifest).is_err());
}

#[test]
fn prompt_lookahead_packing_distributes_budget_across_single_multi_and_mixed_lanes() {
    use crate::scheduler::{MixedStep, ScheduledLane, ScheduledStep};

    let mut cfg = config();
    for graph in &mut cfg.contract.graphs {
        if graph.kind == GraphOperation::Prefill {
            graph.inputs.push(testing::binding(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                InputIndexing::PackedToken,
                0,
                0,
            ));
            graph.inputs.push(testing::binding(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
    }
    let mut m = mixed_manifest(&mut cfg, 1);
    for graph in &mut cfg.contract.graphs {
        if graph.kind == GraphOperation::Mixed
            && !graph
                .inputs
                .iter()
                .any(|b| b.source == ValueSource::PromptLookaheadToken)
        {
            graph.inputs.push(testing::binding(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                InputIndexing::PackedToken,
                0,
                0,
            ));
            graph.inputs.push(testing::binding(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
    }
    for g in &mut m.graphs {
        if g.kind == GraphKind::Mixed {
            for name in ["lookahead_token_ids", "lookahead_query_lengths"] {
                if !g.input_bindings.iter().any(|b| b.buffer_name == name) {
                    let b = m.buffers.iter().find(|b| b.name == name).unwrap();
                    g.input_bindings.push(crate::execution::InputBinding {
                        buffer_name: b.name.clone(),
                        host_offset: 0,
                        nbytes: b.nbytes,
                    });
                }
            }
        }
    }
    let prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity >= 2)
        .unwrap()
        .clone();
    let mixed_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Mixed && g.batch_capacity == 2 && g.prefill_capacity == 64)
        .unwrap()
        .clone();
    let mut inputs = Inputs::new(&cfg, &m).unwrap();
    let mut scheduler = RequestScheduler::new(
        cfg.identity,
        cfg.limits,
        scheduler_capabilities(&cfg),
    )
    .unwrap();
    scheduler.mixed_graphs(&[(2, 1, 64), (2, 1, 128)]).unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    let mut admit = |scheduler: &mut RequestScheduler, start_tok: u32, count: usize| {
        let prompt: Vec<u32> = (start_tok..start_tok + count as u32).collect();
        let h = scheduler
            .admit(RequestSpec {
                prompt: prompt.clone(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[h.slot as usize] = Some(Admission {
            handle: h,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt,
            data: PromptData {
                positions: (0..count).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; count],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        h
    };
    let a = admit(&mut scheduler, 1000, 900);
    let b = admit(&mut scheduler, 2000, 356);
    let c = admit(&mut scheduler, 3000, 64);

    let read_i32 = |uploads: &[crate::execution::Upload<'_>], name: &str| -> Vec<i32> {
        let u = uploads.iter().find(|u| u.buffer == name).unwrap();
        u.bytes
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    };
    let read_i64 = |uploads: &[crate::execution::Upload<'_>], name: &str| -> Vec<i64> {
        let mut out = Vec::new();
        for u in uploads.iter().filter(|u| u.buffer == name) {
            out.extend(
                u.bytes
                    .chunks_exact(8)
                    .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap())),
            );
        }
        out
    };

    // 1. Single prefill lane (tokens=300, remaining=600, lookahead capacity=512) -> full 512 tokens.
    let single = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: prefill_graph.batch_capacity,
        token_capacity: prefill_graph.token_capacity,
        packed_token_capacity: prefill_graph.packed_token_capacity,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: a,
            start_position: 0,
            tokens: 300,
        }],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &single, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![512, 0, 0, 0]);
    let toks = read_i64(&ups, "lookahead_token_ids");
    assert_eq!(toks, (1300i64..1812).collect::<Vec<_>>());

    // 2. Single prefill lane at tail (zero remaining) -> 0 lookahead tokens.
    let tail = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: prefill_graph.batch_capacity,
        token_capacity: prefill_graph.token_capacity,
        packed_token_capacity: prefill_graph.packed_token_capacity,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: c,
            start_position: 0,
            tokens: 64,
        }],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &tail, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![0, 0, 0, 0]);
    assert!(read_i64(&ups, "lookahead_token_ids").is_empty());

    // 3. Multi-lane prefill (two 256-token lanes, capacity=512): lane 0 caps at lane.tokens=256
    //    (not remaining=644), lane 1 caps at remaining=100.
    let multi = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: prefill_graph.batch_capacity,
        token_capacity: prefill_graph.token_capacity,
        packed_token_capacity: prefill_graph.packed_token_capacity,
        mixed: None,
        lanes: vec![
            ScheduledLane {
                request: a,
                start_position: 0,
                tokens: 256,
            },
            ScheduledLane {
                request: b,
                start_position: 0,
                tokens: 256,
            },
        ],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &multi, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![256, 100, 0, 0]);
    let mut expected: Vec<i64> = (1256..1512).collect();
    expected.extend(2256..2356);
    assert_eq!(read_i64(&ups, "lookahead_token_ids"), expected);

    // 4. Transition `c` into decode phase and `a` into prefill phase, then pack a mixed step.
    for (fence, kind, consumed, generated, token) in [
        (1, GraphKind::Init, 0, 0, -1),
        (2, GraphKind::Prefill, 64, 1, 3000),
        (3, GraphKind::Snapshot, 64, 1, -1),
    ] {
        let plan = scheduler.phase_plan(kind, Some(c));
        scheduler.commit(&plan, Fence(fence)).unwrap();
        let mut records = vec![CompletionRecord::default(); 4];
        records[c.slot as usize] = CompletionRecord {
            generation: c.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: consumed,
            generated_tokens: generated,
            token_id: token,
            status: 1,
            ..Default::default()
        };
        scheduler
            .complete(Fence(fence), &records, Default::default())
            .unwrap();
    }
    let init_a = scheduler.phase_plan(GraphKind::Init, Some(a));
    scheduler.commit(&init_a, Fence(4)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    records[a.slot as usize] = CompletionRecord {
        generation: a.generation as i64,
        submission_sequence: 4,
        token_id: -1,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(4), &records, Default::default())
        .unwrap();
    let mixed = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Mixed,
        batch_capacity: mixed_graph.batch_capacity,
        token_capacity: mixed_graph.token_capacity,
        packed_token_capacity: mixed_graph.packed_token_capacity,
        mixed: Some(MixedStep {
            prefill_capacity: 64,
            prefill_row: Some(1),
            speculative: false,
        }),
        lanes: vec![
            ScheduledLane {
                request: c,
                start_position: 64,
                tokens: 1,
            },
            ScheduledLane {
                request: a,
                start_position: 0,
                tokens: 64,
            },
        ],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &mixed, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![0, 512, 0, 0]);
    assert_eq!(
        read_i64(&ups, "lookahead_token_ids"),
        (1064i64..1576).collect::<Vec<_>>()
    );
}

#[test]
fn continuation_prompt_validation_permits_decoded_in_vocab_image_and_span_tokens_only_after_initial_prompt() {
    let mut cfg = config();
    cfg.contract.vocabulary = 100;
    cfg.contract.input_vocabulary = 105;
    cfg.contract.vision = VisionCapabilities {
        feature_slots: 4,
        features_per_request: 64,
        max_images: 4,
        patches_per_feature: 4,
        patch_features: 0,
        patch_capacities: vec![256],
    };
    cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: 18,
        span: None,
    });

    let positions = |len: usize| (0..len).map(|p| [p as i64; 3]).collect();

    // Initial prompt with matched image features passes strict validation.
    let initial_tokens = vec![1, 18, 18, 2];
    let initial_data = PromptData {
        positions: positions(4),
        vision_token_indices: vec![-1, 0, 1, -1],
        spans: vec![],
        ..PromptData::default()
    };
    validate_prompt_data(&cfg, &initial_tokens, &initial_data).unwrap();

    // Initial prompt with an unindexed feature token fails strict validation.
    let unindexed_initial = PromptData {
        positions: positions(4),
        vision_token_indices: vec![-1, -1, 1, -1],
        spans: vec![],
        ..PromptData::default()
    };
    assert!(validate_prompt_data(&cfg, &initial_tokens, &unindexed_initial).is_err());

    // Continuation appending an in-vocab feature token with index -1 passes continuation validation.
    let cont_tokens = vec![1, 18, 18, 2, 7, 18];
    let cont_data = PromptData {
        positions: positions(6),
        vision_token_indices: vec![-1, 0, 1, -1, -1, -1],
        spans: vec![],
        ..PromptData::default()
    };
    assert!(validate_prompt_data(&cfg, &cont_tokens, &cont_data).is_err());
    validate_continuation_prompt_data(&cfg, &cont_tokens, &cont_data, 4).unwrap();

    // An Admission constructed for the continuation validates against the original prompt boundary.
    let admission = Admission {
        handle: crate::scheduler::RequestHandle {
            slot: 0,
            generation: 1,
        },
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: cont_tokens.clone(),
        data: cont_data.clone(),
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    };
    assert!(admission.validate(&cfg).is_err());
    admission.validate_continuation(&cfg, 4).unwrap();

    // Rejects unindexed feature token inside the original prompt prefix.
    let bad_prefix = PromptData {
        positions: positions(6),
        vision_token_indices: vec![-1, -1, 1, -1, -1, -1],
        spans: vec![],
        ..PromptData::default()
    };
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &bad_prefix, 4).is_err());

    // Rejects nonnegative feature indices in the generated continuation suffix.
    let bad_suffix_index = PromptData {
        positions: positions(6),
        vision_token_indices: vec![-1, 0, 1, -1, -1, 2],
        spans: vec![],
        ..PromptData::default()
    };
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &bad_suffix_index, 4).is_err());

    // Rejects out-of-vocabulary sentinel tokens in the generated continuation suffix.
    let oov_suffix = vec![1, 18, 18, 2, 7, 102];
    assert!(validate_continuation_prompt_data(&cfg, &oov_suffix, &cont_data, 4).is_err());

    // Rejects invalid initial_prompt_tokens boundaries.
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &cont_data, 0).is_err());
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &cont_data, 7).is_err());

    // Atomic image spans remain enforced in 0..initial_prompt_tokens while decoded in-vocab span
    // tokens are allowed in the continuation suffix without synthetic spans.
    cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: 18,
        span: Some(ImageSpan {
            start_token: 16,
            end_token: 17,
            max_tokens: 8,
            interior_tokens: vec![19],
            unscoped_tokens: vec![],
        }),
    });
    let span_tokens = vec![1, 16, 18, 19, 17, 2, 16, 18, 19, 17];
    let span_data = PromptData {
        positions: positions(10),
        vision_token_indices: vec![-1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
        spans: vec![1..5],
            ..PromptData::default()
    };
    assert!(validate_prompt_data(&cfg, &span_tokens, &span_data).is_err());
    validate_continuation_prompt_data(&cfg, &span_tokens, &span_data, 6).unwrap();

    // Unscoped span token inside the initial prompt prefix is rejected.
    let mut bad_span_prefix = span_tokens.clone();
    bad_span_prefix[0] = 16;
    assert!(validate_continuation_prompt_data(&cfg, &bad_span_prefix, &span_data, 6).is_err());

    // Span extending into the continuation suffix is rejected.
    let bad_span_end = PromptData {
        positions: positions(10),
        vision_token_indices: vec![-1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
        spans: vec![1..5, 6..10],
        ..PromptData::default()
    };
    assert!(validate_continuation_prompt_data(&cfg, &span_tokens, &bad_span_end, 6).is_err());
}

#[test]
fn packed_prefill_contract_validation_and_multi_lane_packing() {
    let mut cfg = config();
    cfg.limits.max_active = 4;
    cfg.limits.request_slots = 4;
    cfg.limits.prefill_chunk_size = 512;
    cfg.speculative_widths.clear();
    cfg.speculative_token_capacity = 0;

    // Build a valid base catalog (B == 1 prefill + decode + lifecycle), then add packed
    // TerminalPrefill (B=4, W=128, P=512).
    let mut m = testing::manifest(&cfg);
    m.graphs.retain(|g| {
        !matches!(g.kind, GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision)
            && (g.kind != GraphKind::Prefill || g.batch_capacity == 1)
    });
    cfg.contract
        .graphs
        .retain(|g| m.graphs.iter().any(|mg| mg.name == g.graph));

    let base_prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .unwrap()
        .clone();
    let base_prefill_contract = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == base_prefill_graph.name)
        .unwrap()
        .clone();

    // Add packed TerminalPrefill (B=4, W=128, P=512) without vision bindings.
    let mut packed_graph = base_prefill_graph.clone();
    packed_graph.name = "terminal-prefill-b4-w128-p512".into();
    packed_graph.kind = GraphKind::TerminalPrefill;
    packed_graph.handle = m.graphs.iter().map(|g| g.handle).max().unwrap_or(0) + 1;
    packed_graph.batch_capacity = 4;
    packed_graph.token_capacity = 128;
    packed_graph.packed_token_capacity = 512;
    packed_graph.input_bindings.retain(|b| {
        !matches!(
            b.buffer_name.as_str(),
            "vision_token_indices" | "vision_feature_slot"
        )
    });
    m.graphs.push(packed_graph.clone());
    // Also register a tight packed shape (B=4, W=128, P=256 < B*W) to verify aggregate P caps.
    let mut tight_packed_graph = packed_graph.clone();
    tight_packed_graph.name = "terminal-prefill-b4-w128-p256".into();
    tight_packed_graph.packed_token_capacity = 256;
    m.graphs.push(tight_packed_graph.clone());
    for (index, graph) in m.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }

    let mut packed_contract = base_prefill_contract.clone();
    packed_contract.graph = packed_graph.name.clone();
    packed_contract.kind = GraphOperation::TerminalPrefill;
    packed_contract.inputs.retain(|i| {
        !matches!(
            i.source,
            ValueSource::ImageFeatureIndex
                | ValueSource::ImageFeatureSlot
                | ValueSource::ImageLeftContext
                | ValueSource::ImageRightContext
        )
    });
    cfg.contract.graphs.push(packed_contract.clone());
    let mut tight_packed_contract = packed_contract.clone();
    tight_packed_contract.graph = tight_packed_graph.name.clone();
    cfg.contract.graphs.push(tight_packed_contract);

    catalog::validate(&cfg, &m).unwrap();

    // Reject vision bindings on B >= 2 packed prefill graphs.
    for bad_binding in [
        testing::binding(
            "vision_feature_slot",
            ValueSource::ImageFeatureSlot,
            InputIndexing::Scalar,
            0,
            -1,
        ),
        testing::binding(
            "vision_token_indices",
            ValueSource::ImageFeatureIndex,
            InputIndexing::PackedToken,
            0,
            0,
        ),
    ] {
        let mut bad_cfg = cfg.clone();
        let mut bad_m = m.clone();
        let g = bad_cfg
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == packed_graph.name)
            .unwrap();
        g.inputs.push(bad_binding.clone());
        let buf = bad_m
            .buffers
            .iter()
            .find(|b| b.name == bad_binding.buffer)
            .unwrap()
            .clone();
        bad_m
            .graphs
            .iter_mut()
            .find(|g| g.name == packed_graph.name)
            .unwrap()
            .input_bindings
            .push(crate::execution::InputBinding {
                buffer_name: buf.name,
                host_offset: 0,
                nbytes: buf.nbytes,
            });
        assert!(
            Inputs::new(&bad_cfg, &bad_m).is_err(),
            "expected {:?} on B>=2 packed prefill to be rejected",
            bad_binding.source
        );
    }

    // Reject P > prefill_chunk_size in catalog::validate.
    {
        let mut over_m = m.clone();
        over_m
            .graphs
            .iter_mut()
            .find(|g| g.name == packed_graph.name)
            .unwrap()
            .packed_token_capacity = 576;
        assert!(catalog::validate(&cfg, &over_m).is_err());
    }

    // Pack 3 active lanes (finishing 64, continuing 100/200, finishing 32) + 1 inactive row.
    let mut inputs = Inputs::new(&cfg, &m).unwrap();
    let mut caps = scheduler_capabilities(&cfg);
    caps.vision.feature_slots = 4;
    caps.vision.features_per_request = 16;
    caps.vision.max_images = 1;
    caps.vision.patches_per_feature = 4;
    caps.vision.patch_capacities = vec![4];
    let mut scheduler = RequestScheduler::new(cfg.identity, cfg.limits, caps).unwrap();
    scheduler
        .prefill_graphs(&[cfg.limits.prefill_chunk_size])
        .unwrap();
    scheduler
        .packed_prefill_graphs(&[
            (GraphKind::TerminalPrefill, 4, 128, 256),
            (GraphKind::TerminalPrefill, 4, 128, 512),
        ])
        .unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    let mut admit = |start_tok: u32, len: usize| {
        let prompt: Vec<u32> = (start_tok..start_tok + len as u32).collect();
        let h = scheduler
            .admit(RequestSpec {
                prompt: prompt.clone(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[h.slot as usize] = Some(Admission {
            handle: h,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt,
            data: PromptData {
                positions: (0..len).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        h
    };
    let h0 = admit(1000, 64);
    let h1 = admit(2000, 200);
    let h2 = admit(3000, 32);
    let h3 = admit(4000, 128);
    drop(admit);

    let step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::TerminalPrefill,
        batch_capacity: 4,
        token_capacity: 128,
        packed_token_capacity: 512,
        mixed: None,
        lanes: vec![
            crate::scheduler::ScheduledLane { request: h0, start_position: 0, tokens: 64 },
            crate::scheduler::ScheduledLane { request: h1, start_position: 0, tokens: 100 },
            crate::scheduler::ScheduledLane { request: h2, start_position: 0, tokens: 32 },
        ],
        requires_feedback: true,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions).unwrap();
    let ups = inputs.uploads();
    let read_i32 = |name: &str| -> Vec<i32> {
        ups.iter()
            .find(|u| u.buffer == name)
            .unwrap()
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let read_i64 = |name: &str| -> Vec<i64> {
        let mut out = Vec::new();
        for u in ups.iter().filter(|u| u.buffer == name) {
            out.extend(
                u.bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap())),
            );
        }
        out
    };
    assert_eq!(read_i32("live_rows"), vec![3]);
    assert_eq!(read_i32("query_lengths"), vec![64, 100, 32, 0]);
    assert_eq!(read_i32("sample_enabled"), vec![1, 0, 1, 0]);
    assert_eq!(
        read_i32("row_slot_ids"),
        vec![h0.slot as i32, h1.slot as i32, h2.slot as i32, -1]
    );
    let expected_tokens: Vec<i64> = (1000i64..1064)
        .chain(2000i64..2100)
        .chain(3000i64..3032)
        .collect();
    assert_eq!(read_i64("token_ids"), expected_tokens);

    // Reject a lane exceeding W_req (128).
    let mut bad_lane = step.clone();
    bad_lane.lanes[1].tokens = 129;
    assert!(pack_inputs(&mut inputs, &cfg, &scheduler, &bad_lane, &admissions).is_err());

    // Reject aggregate packed tokens exceeding P (256) even when every lane fits W_req (128).
    let over_p = crate::scheduler::ScheduledStep {
        packed_token_capacity: 256,
        lanes: vec![
            crate::scheduler::ScheduledLane { request: h0, start_position: 0, tokens: 64 },
            crate::scheduler::ScheduledLane { request: h1, start_position: 0, tokens: 128 },
            crate::scheduler::ScheduledLane { request: h3, start_position: 0, tokens: 128 },
        ],
        ..step.clone()
    };
    over_p
        .validate_mixed()
        .expect_err("packed prefill must enforce aggregate packed token capacity");
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &over_p, &admissions)
        .expect_err("packed prefill must enforce aggregate packed token capacity");
    assert!(
        err.to_string()
            .contains("packed prefill lanes exceed their captured geometry"),
        "unexpected error: {err}"
    );

    // Reject an image-conditioned lane submitted to a B >= 2 packed prefill graph.
    scheduler.set_vision_images(h2, &[4]).unwrap();
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions)
        .expect_err("packed prefill must reject image-conditioned lanes");
    assert!(
        err.to_string()
            .contains("packed prefill graph does not support image-conditioned lanes"),
        "unexpected error: {err}"
    );
}

#[test]
fn audio_encode_packing_rejects_scalar_packed_prefill_and_validates_prompt_data() {
    use crate::execution::{BufferDescriptor, Dtype, GraphKind};
    use crate::model::contract::{
        AudioInputCapabilities, GraphContract, GraphOperation, InputIndexing,
        SpeechFrontendContract, ValueSource,
    };

    let mut cfg = config();
    cfg.contract
        .graphs
        .retain(|g| g.kind != GraphOperation::Speculative);
    cfg.contract.audio_input = AudioInputCapabilities {
        sample_rate: 24_000,
        channels: 1,
        max_samples: 128,
        feature_slots: 2,
        supports_ref_text: true,
    };
    cfg.contract.frontend.speech = Some(SpeechFrontendContract {
        languages: vec!["en".into(), "es".into()],
        default_language: "en".into(),
        supports_instructions: true,
    });
    let mut manifest = manifest(&cfg);
    cfg.contract.graphs.push(GraphContract {
        graph: "audio_encode".into(),
        kind: GraphOperation::AudioEncode,
        state_rows_per_request: 1,
        inputs: vec![
            super::testing::binding("ae_slot", ValueSource::RequestSlot, InputIndexing::Scalar, 0, 0),
            super::testing::binding("ae_gen", ValueSource::RequestGeneration, InputIndexing::Scalar, 0, 0),
            super::testing::binding("ae_feature_slot", ValueSource::AudioFeatureSlot, InputIndexing::Scalar, 0, 0),
            super::testing::binding("ae_length", ValueSource::AudioLength, InputIndexing::Scalar, 0, 0),
            super::testing::binding("ae_tensor", ValueSource::AudioTensor, InputIndexing::Scalar, 0, 0),
        ],
        outputs: vec![],
        state: vec![],
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        tuned_bindings: vec![],
    });
    let mut prefill_packed = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == "Prefill-2-1")
        .unwrap()
        .clone();
    prefill_packed.graph = "prefill_packed".into();
    prefill_packed.inputs.push(super::testing::binding(
        "audio_slots_row",
        ValueSource::AudioFeatureSlot,
        InputIndexing::SubmissionRow,
        0,
        -1,
    ));
    cfg.contract.graphs.push(prefill_packed);

    // Add AudioTensor buffer with Float32 [1, 128] and AudioEncode graph (batch=1, tokens=1).
    let next_offset = manifest.input_frame_bytes;
    let align = |off: usize, a: usize| (off + a - 1) & !(a - 1);
    let mut cursor = align(next_offset, 8);
    let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| -> crate::execution::InputBinding {
        let elems: usize = shape.iter().product();
        let nbytes = elems * dtype.size();
        cursor = align(cursor, dtype.size());
        let off = cursor;
        cursor += nbytes;
        let device_addr = 0x1000_0000usize + off;
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        manifest.buffers.push(BufferDescriptor {
            name: name.into(),
            dtype,
            shape,
            strides,
            nbytes,
            address: device_addr,
        });
        crate::execution::InputBinding {
            buffer_name: name.into(),
            host_offset: off,
            nbytes,
        }
    };
    let reserved = manifest.graphs[0].input_bindings[..2].to_vec();
    let ae_bindings = vec![
        reserved[0].clone(),
        reserved[1].clone(),
        add_buf("ae_slot", Dtype::Int32, vec![1]),
        add_buf("ae_gen", Dtype::Int64, vec![1]),
        add_buf("ae_feature_slot", Dtype::Int32, vec![1]),
        add_buf("ae_length", Dtype::Int32, vec![1]),
        add_buf("ae_tensor", Dtype::Float32, vec![1, 128]),
    ];
    let audio_slots_row = add_buf(
        "audio_slots_row",
        Dtype::Int32,
        vec![cfg.limits.request_capacity()],
    );
    manifest.input_frame_bytes = align(cursor, 8);
    let max_handle = manifest.graphs.iter().map(|g| g.handle).max().unwrap_or(1);
    manifest.graphs.push(crate::execution::GraphDescriptor {
        name: "audio_encode".into(),
        kind: GraphKind::AudioEncode,
        handle: max_handle + 1,
        batch_capacity: 1,
        token_capacity: 1,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        input_bindings: ae_bindings,
        output_bindings: vec![],
        ..manifest.graphs[0].clone()
    });
    let mut packed_desc = manifest
        .graphs
        .iter()
        .find(|g| g.name == "Prefill-2-1")
        .unwrap()
        .clone();
    packed_desc.name = "prefill_packed".into();
    packed_desc.handle = max_handle + 2;
    packed_desc.batch_capacity = 2;
    packed_desc.token_capacity = 64;
    packed_desc.packed_token_capacity = 128;
    packed_desc.input_bindings.push(audio_slots_row);
    manifest.graphs.push(packed_desc);
    for (i, g) in manifest.graphs.iter_mut().enumerate() {
        g.handle = i + 1;
    }

    // Manifest and catalog accept (1, 1) AudioEncode and reject batch_capacity == 2.
    manifest.validate().unwrap();
    crate::model::catalog::validate(&cfg, &manifest).unwrap();
    let mut bad_batch = manifest.clone();
    bad_batch
        .graphs
        .iter_mut()
        .find(|g| g.kind == GraphKind::AudioEncode)
        .unwrap()
        .batch_capacity = 2;
    assert!(bad_batch.validate().is_err());

    // Missing AudioEncode when audio_input.enabled() must be rejected by catalog validation.
    let mut missing_ae = manifest.clone();
    missing_ae.graphs.retain(|g| g.kind != GraphKind::AudioEncode);
    assert!(crate::model::catalog::validate(&cfg, &missing_ae).is_err());

    // Inputs::new must reject AudioFeatureSlot with Scalar indexing on packed prefill (B >= 2).
    let mut bad_scalar_cfg = cfg.clone();
    bad_scalar_cfg
        .contract
        .graphs
        .iter_mut()
        .find(|g| g.graph == "prefill_packed")
        .unwrap()
        .inputs
        .last_mut()
        .unwrap()
        .indexing = InputIndexing::Scalar;
    assert!(Inputs::new(&bad_scalar_cfg, &manifest).is_err());

    // Inputs::new must reject AudioLength with elements > 1.
    let mut bad_len_manifest = manifest.clone();
    let len_buf = bad_len_manifest
        .buffers
        .iter_mut()
        .find(|b| b.name == "ae_length")
        .unwrap();
    len_buf.shape = vec![2];
    len_buf.nbytes = 8;
    assert!(Inputs::new(&cfg, &bad_len_manifest).is_err());

    // Valid Inputs::new + pack_audio_encode packs slot, generation, audio_slot, length, and zero-padded f32 audio.
    let mut inputs = Inputs::new(&cfg, &manifest).unwrap();
    let audio = crate::model::PreparedAudioInput {
        sample_rate: 24_000,
        channels: 1,
        samples_per_channel: 20,
        planar: (0..20).map(|i| (i as f32 + 1.0) * 0.05).collect(),
    };
    let handle = crate::scheduler::RequestHandle {
        slot: 1,
        generation: 7,
    };
    inputs.pack_audio_encode(&cfg, handle, 1, &audio).unwrap();
    let uploads = inputs.uploads();
    let find_u = |name: &str| uploads.iter().find(|u| u.buffer == name).unwrap().bytes;
    assert_eq!(i32::from_le_bytes(find_u("ae_slot").try_into().unwrap()), 1);
    assert_eq!(i64::from_le_bytes(find_u("ae_gen").try_into().unwrap()), 7);
    assert_eq!(
        i32::from_le_bytes(find_u("ae_feature_slot").try_into().unwrap()),
        1
    );
    assert_eq!(
        i32::from_le_bytes(find_u("ae_length").try_into().unwrap()),
        20
    );
    let tensor_bytes = find_u("ae_tensor");
    assert_eq!(tensor_bytes.len(), 128 * 4);
    assert_eq!(
        f32::from_le_bytes(tensor_bytes[0..4].try_into().unwrap()),
        0.05
    );
    assert_eq!(
        f32::from_le_bytes(tensor_bytes[20 * 4..21 * 4].try_into().unwrap()),
        0.0
    );

    // Packed prefill (B >= 2) must reject audio-conditioned lanes at packing time.
    let mut scheduler = crate::scheduler::RequestScheduler::new(
        cfg.identity,
        cfg.limits,
        crate::model::scheduler_capabilities_with_manifest(&cfg, &manifest).unwrap(),
    )
    .unwrap();
    scheduler.set_audio_input_slots(2);
    let h0 = scheduler
        .admit(crate::scheduler::RequestSpec {
            prompt: vec![1; 32],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let h1 = scheduler
        .admit(crate::scheduler::RequestSpec {
            prompt: vec![2; 32],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    scheduler.assign_audio_input(h0).unwrap();
    let make_adm = |h: crate::scheduler::RequestHandle, tok: u32| Admission {
        handle: h,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: vec![tok; 32],
        data: PromptData {
            positions: (0..32).map(|i| [i as i64; 3]).collect(),
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    };
    let mut admissions: Vec<Option<Admission>> =
        (0..cfg.limits.request_capacity()).map(|_| None).collect();
    admissions[h0.slot as usize] = Some(make_adm(h0, 1));
    admissions[h1.slot as usize] = Some(make_adm(h1, 2));
    let packed_step = crate::scheduler::ScheduledStep {
        kind: GraphKind::Prefill,
        batch_capacity: 2,
        token_capacity: 64,
        packed_token_capacity: 128,
        draft_tokens: 0,
        mixed: None,
        requires_feedback: false,
        lanes: vec![
            crate::scheduler::ScheduledLane {
                request: h0,
                start_position: 0,
                tokens: 32,
            },
            crate::scheduler::ScheduledLane {
                request: h1,
                start_position: 0,
                tokens: 32,
            },
        ],
    };
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &packed_step, &admissions)
        .expect_err("packed prefill must reject audio-conditioned lanes");
    assert!(
        err.to_string()
            .contains("packed prefill graph does not support audio-conditioned lanes"),
        "unexpected error: {err}"
    );

    // validate_prompt_data rejects invalid audio_reference and language_index.
    let valid_positions: Vec<[i64; 3]> = (0..4).map(|i| [i; 3]).collect();
    let valid_tokens = vec![1, 2, 3, 4];
    let ok_data = PromptData {
        positions: valid_positions.clone(),
        language_index: Some(0),
        audio_reference: Some(audio.clone()),
        ..Default::default()
    };
    validate_prompt_data(&cfg, &valid_tokens, &ok_data).unwrap();

    let mut bad_sr = ok_data.clone();
    bad_sr.audio_reference.as_mut().unwrap().sample_rate = 16_000;
    assert!(validate_prompt_data(&cfg, &valid_tokens, &bad_sr).is_err());

    let mut bad_len = ok_data.clone();
    bad_len.audio_reference.as_mut().unwrap().samples_per_channel = 129;
    bad_len.audio_reference.as_mut().unwrap().planar = vec![0.0; 129];
    assert!(validate_prompt_data(&cfg, &valid_tokens, &bad_len).is_err());

    let mut bad_lang = ok_data.clone();
    bad_lang.language_index = Some(-1);
    assert!(validate_prompt_data(&cfg, &valid_tokens, &bad_lang).is_err());

    // Binding ValueSource::LanguageIndex without non-empty SpeechFrontend.languages must fail
    // both contract validation and prompt data validation.
    let mut no_lang_cfg = cfg.clone();
    no_lang_cfg.contract.frontend.speech = None;
    let mut no_lang_manifest = manifest.clone();
    no_lang_manifest.buffers.push(BufferDescriptor {
        name: "lang_idx".into(),
        address: 0x99_0000,
        nbytes: 16,
        dtype: Dtype::Int32,
        shape: vec![4],
        strides: vec![1],
    });
    no_lang_cfg.contract.graphs[0].inputs.push(testing::binding(
        "lang_idx",
        ValueSource::LanguageIndex,
        InputIndexing::SubmissionRow,
        0,
        -1,
    ));
    assert!(no_lang_cfg.contract.validate(&no_lang_manifest).is_err());
    assert!(validate_prompt_data(&no_lang_cfg, &valid_tokens, &ok_data).is_err());

    // serves_audio_speech and default_streaming_audio_output filter out non-streaming variants.
    let mut caps = crate::model::CoreCapabilities::from_contract(&cfg.contract, &manifest).unwrap();
    assert!(!caps.serves_audio_speech());
    assert!(caps.default_streaming_audio_output().is_none());
    caps.output_modalities.push(crate::model::Modality::Audio);
    caps.audio_outputs.push(crate::model::AudioOutputVariant {
        graph_name: "diffusion_audio".into(),
        graph_index: 0,
        buffer: "audio_out".into(),
        sample_rate: 48_000,
        channels: 2,
        max_samples_per_step: 64,
        streaming: false,
        default_variant: true,
    });
    assert!(!caps.serves_audio_speech());
    assert!(caps.default_streaming_audio_output().is_none());
    caps.audio_outputs.push(crate::model::AudioOutputVariant {
        graph_name: "ar_decode".into(),
        graph_index: 1,
        buffer: "ar_audio_out".into(),
        sample_rate: 24_000,
        channels: 1,
        max_samples_per_step: 32,
        streaming: true,
        default_variant: false,
    });
    assert!(caps.serves_audio_speech());
    let selected = caps.default_streaming_audio_output().unwrap();
    assert_eq!(selected.graph_name, "ar_decode");
    assert_eq!(selected.sample_rate, 24_000);
}
