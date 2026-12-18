/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

const MAX_OUTPUT_TOKENS: usize = 16;
const MAX_DRAFT_TOKENS: usize = 15;
const VECTOR_RECORD_FIELDS: usize = 32;
use super::*;

#[test]
fn optional_readiness_output_preserves_uninstrumented_manifests_and_rejects_invalid_layouts() {
    let mut value = manifest();
    value.validate().unwrap();
    value.buffers.push(BufferDescriptor { name: "readiness_timestamps".into(), address: 0x10000,
        nbytes: 96, dtype: Dtype::Int64, shape: vec![2, 6], strides: vec![6, 1] });
    value.validate().unwrap();
    value.buffers.last_mut().unwrap().shape = vec![2, 2, 3];
    value.buffers.last_mut().unwrap().strides = vec![6, 3, 1];
    assert!(value.validate().is_err());
    value.buffers.last_mut().unwrap().shape = vec![2, 6];
    value.buffers.last_mut().unwrap().strides = vec![6, 1];
    value.buffers.last_mut().unwrap().dtype = Dtype::Float32;
    assert!(value.validate().is_err());
}

#[test]
fn optional_speculative_survival_validates_frame_layout() {
    let mut value = manifest();
    value.abi_version = ABI_VERSION;
    value.buffers[2].shape = vec![2, 4, VECTOR_RECORD_FIELDS];
    value.buffers[2].strides = vec![4 * VECTOR_RECORD_FIELDS, VECTOR_RECORD_FIELDS, 1];
    value.buffers[2].nbytes = 2 * 4 * VECTOR_RECORD_FIELDS * 8;
    value.validate().unwrap();
    value.buffers.push(BufferDescriptor { name: "completion_speculative_survival".into(),
        address: 0x10000, nbytes: 2 * 4 * MAX_DRAFT_TOKENS * 4, dtype: Dtype::Float32,
        shape: vec![2, 4, MAX_DRAFT_TOKENS], strides: vec![4 * MAX_DRAFT_TOKENS, MAX_DRAFT_TOKENS, 1] });
    value.validate().unwrap();
    for (shape, dtype) in [(vec![1, 8, 7], Dtype::Float32), (vec![2, 2, 14], Dtype::Float32),
        (vec![2, 4, MAX_DRAFT_TOKENS], Dtype::Int32)] {
        let mut invalid = value.clone();
        let buffer = invalid.buffers.last_mut().unwrap();
        buffer.shape = shape;
        buffer.dtype = dtype;
        assert!(invalid.validate().is_err());
    }
    value.graphs[0].input_bindings.push(InputBinding {
        buffer_name: "completion_speculative_survival".into(), host_offset: 0, nbytes: 2 * 4 * MAX_DRAFT_TOKENS * 4 });
    assert!(value.validate().is_err());
}

#[test]
fn fp8_cache_buffers_use_single_byte_elements() {
    let mut value = manifest();
    let dtype = Dtype::try_from("float8_e4m3fn").unwrap();
    assert_eq!(dtype, Dtype::Float8E4m3fn);
    assert_eq!(dtype.size(), 1);
    value.buffers.push(BufferDescriptor {
        name: "kv_pages".into(),
        address: 0x10000,
        nbytes: 1024,
        dtype,
        shape: vec![4, 64, 4],
        strides: vec![256, 4, 1],
    });
    value.validate().unwrap();
    value.buffers.last_mut().unwrap().nbytes *= 2;
    assert!(value.validate().is_err());
}

#[test]
fn tensor_parallel_capacity_rejects_more_than_sixteen_ranks() {
    let pairs: Vec<_> = (0..16)
        .map(|_| {
            let (local, peer) = crate::execution::rank_stream::test_pair().unwrap();
            (RankStream::from(local), peer)
        })
        .collect();
    let (sockets, _peers): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let result = unsafe { TensorParallelExecutor::new(manifest(), sockets) };
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("at most sixteen")
    );
    let result = unsafe { threaded::ThreadedExecutor::new(manifest(), vec![manifest(); 16]) };
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("at most sixteen")
    );
}

#[test]
fn completion_wire_decodes_every_configured_lane() {
    for capacity in [1, 2, 8, 64] {
        for fields in [VECTOR_RECORD_FIELDS] {
            let mut bytes = vec![0u8; capacity * fields * 8];
            let last = (capacity - 1) * fields * 8;
            for (field, value) in [(0, 7i64), (1, 9), (4, -1), (5, 1)] {
                bytes[last + field * 8..last + (field + 1) * 8]
                    .copy_from_slice(&value.to_le_bytes());
            }
            if fields == VECTOR_RECORD_FIELDS {
                for (field, value) in [(12, -1i64), (15, 1)] {
                    bytes[last + field * 8..last + (field + 1) * 8]
                        .copy_from_slice(&value.to_le_bytes());
                }
                for field in 16..VECTOR_RECORD_FIELDS {
                    bytes[last + field * 8..last + (field + 1) * 8]
                        .copy_from_slice(&(-1i64).to_le_bytes());
                }
            }
            let records = transport::decode_records(&bytes, Fence(9), capacity, fields).unwrap();
            assert_eq!(records.len(), capacity);
            assert_eq!(records[capacity - 1].generation, 7);
            assert!(
                transport::decode_records(&bytes[..bytes.len() - 8], Fence(9), capacity, fields)
                    .is_err()
            );
        }
    }
}
use crate::cache::Fence;
use crate::{Error, ExecutionError};

pub(super) fn manifest() -> ExecutionManifest {
    let buffers = vec![
        BufferDescriptor {
            name: "frame_index".into(),
            address: 0x1000,
            nbytes: 4,
            dtype: Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
        },
        BufferDescriptor {
            name: "submission_sequence".into(),
            address: 0x2000,
            nbytes: 8,
            dtype: Dtype::Int64,
            shape: vec![1],
            strides: vec![1],
        },
        BufferDescriptor {
            name: "completion_records".into(),
            address: 0x3000,
            nbytes: 2 * 4 * VECTOR_RECORD_FIELDS * 8,
            dtype: Dtype::Int64,
            shape: vec![2, 4, VECTOR_RECORD_FIELDS],
            strides: vec![4 * VECTOR_RECORD_FIELDS, VECTOR_RECORD_FIELDS, 1],
        },
        BufferDescriptor {
            name: "tokens".into(),
            address: 0x4000,
            nbytes: 32,
            dtype: Dtype::Int64,
            shape: vec![4],
            strides: vec![1],
        },
    ];
    let graph = GraphDescriptor { tuned_bindings: vec![], confidence_width: 0, draft_tokens: 0, packed_token_capacity: 0,
        output_bindings: vec![],
        grammar_delivery: false,
        name: "decode4".into(),
        kind: GraphKind::Decode,
        sampling_mode: SamplingMode::General,
        handle: 0x5000,
        batch_capacity: 4,
        token_capacity: 1,
        prefill_capacity: 0,
        estimated_duration_ns: 1_000_000,
        input_bindings: vec![
            InputBinding {
                buffer_name: "frame_index".into(),
                host_offset: 0,
                nbytes: 4,
            },
            InputBinding {
                buffer_name: "submission_sequence".into(),
                host_offset: 8,
                nbytes: 8,
            },
            InputBinding {
                buffer_name: "tokens".into(),
                host_offset: 16,
                nbytes: 32,
            },
        ],
    };
    ExecutionManifest { completion_token_capacity: 16, tuning_graphs: vec![], persistent_workers: vec![],
        engram: None,
        grammar_delivery: None,
        collectives: None,
        async_transfers: None,
        cache: None,
        shared_host_kv: None, copy_gate: None, offload: None,
        abi_version: ABI_VERSION,
        context: 1,
        device: 0,
        max_active: 4,
        input_frame_bytes: 48,
        buffers,
        graphs: vec![graph],
        async_transfer_channels: 0,
        queued_upload_module: None,
        peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
    }
}

#[test]
fn execution_abi_labels_do_not_reject_valid_layouts() {
    for abi in [0, 1, 5, 6, 7, u32::MAX] {
        let mut value = manifest();
        value.abi_version = abi;
        value.validate().unwrap();
        value.buffers[2].shape[2] += 1;
        assert!(value.validate().is_err());
    }
    assert!(SamplingMode::try_from("greedy").is_err());
    assert!(SamplingMode::try_from("automatic").is_err());
}

#[test]
fn required_completion_and_input_layouts_are_checked_before_cuda() {
    let original = manifest();
    original.validate().unwrap();
    let mut changed = original.clone();
    changed.buffers[2].shape = vec![4, 2, 8];
    changed.buffers[2].strides = vec![16, 8, 1];
    assert!(matches!(
        changed.validate().unwrap_err(),
        Error::Execution(ExecutionError::Manifest(_))
    ));
    changed = original.clone();
    changed.buffers[3].address = 0x3008;
    assert!(matches!(
        changed.validate().unwrap_err(),
        Error::Execution(ExecutionError::Manifest(_))
    ));
    changed = original.clone();
    changed.buffers[3].strides = vec![2];
    assert!(matches!(
        changed.validate().unwrap_err(),
        Error::Execution(ExecutionError::Manifest(_))
    ));
    changed = original.clone();
    changed.buffers[3].address = usize::MAX - 8;
    assert!(changed.validate().is_err());
    changed = original;
    changed.graphs[0]
        .input_bindings
        .retain(|binding| binding.buffer_name != "frame_index");
    assert!(matches!(
        changed.validate().unwrap_err(),
        Error::Execution(ExecutionError::Manifest(_))
    ));
}

#[test]
fn graph_variants_share_one_nonoverlapping_input_layout() {
    let mut manifest = manifest();
    let mut graph = manifest.graphs[0].clone();
    graph.name = "decode2".into();
    graph.handle += 1;
    graph.batch_capacity = 2;
    manifest.graphs.push(graph);
    manifest.validate().unwrap();
    manifest.graphs[1].input_bindings[2].host_offset = 8;
    assert!(matches!(
        manifest.validate().unwrap_err(),
        Error::Execution(ExecutionError::Manifest(_))
    ));
    manifest.graphs.pop();
    manifest.graphs[0].input_bindings[2].host_offset = 8;
    assert!(matches!(
        manifest.validate().unwrap_err(),
        Error::Execution(ExecutionError::Manifest(_))
    ));
}

#[test]
fn prefill_transport_alignment_is_independent_of_model_context_limit() {
    let mut manifest = manifest();
    manifest.graphs[0].kind = GraphKind::Prefill;
    manifest.graphs[0].batch_capacity = 1;
    for capacity in [1, 16, 64, 128, 256, 512, 3072, 4096, 8192, 262144, 262208] {
        manifest.graphs[0].token_capacity = capacity;
        manifest.validate().unwrap();
    }
    for capacity in [0, 2, 15, 32, 63, 65, 513, 4095, usize::MAX] {
        manifest.graphs[0].token_capacity = capacity;
        assert!(manifest.validate().is_err());
    }
}

#[test]
fn partial_uploads_reject_overlaps_reserved_inputs_and_misalignment() {
    let manifest = manifest();
    let mut storage = Vec::new();
    transport::validate_uploads(
        &manifest,
        0,
        &[Upload {
            buffer: "tokens",
            offset: 8,
            bytes: &[1; 8],
        }],
        &mut storage,
    )
    .unwrap();
    assert!(
        transport::validate_uploads(
            &manifest,
            0,
            &[Upload {
                buffer: "tokens",
                offset: 1,
                bytes: &[1; 8]
            }],
            &mut storage,
        )
        .is_err()
    );
    assert!(
        transport::validate_uploads(
            &manifest,
            0,
            &[Upload {
                buffer: "tokens",
                offset: 32,
                bytes: &[1; 8]
            }],
            &mut storage,
        )
        .is_err()
    );
    assert!(
        transport::validate_uploads(
            &manifest,
            0,
            &[Upload {
                buffer: "frame_index",
                offset: 0,
                bytes: &[0; 4]
            }],
            &mut storage,
        )
        .is_err()
    );
    assert!(
        transport::validate_uploads(
            &manifest,
            0,
            &[
                Upload {
                    buffer: "tokens",
                    offset: 0,
                    bytes: &[1; 16]
                },
                Upload {
                    buffer: "tokens",
                    offset: 8,
                    bytes: &[2; 8]
                }
            ],
            &mut storage,
        )
        .is_err()
    );
}

#[test]
fn upload_and_completion_failures_keep_distinct_domains() {
    let manifest = manifest();
    let mut storage = Vec::new();
    let uploads = [Upload {
        buffer: "tokens",
        offset: 1,
        bytes: &[1; 8],
    }];
    let error = match transport::validate_uploads(&manifest, 0, &uploads, &mut storage) {
        Err(error) => error,
        Ok(_) => panic!("misaligned upload was accepted"),
    };
    assert!(matches!(error, Error::Execution(ExecutionError::Upload(_))));
    assert_eq!(
        error.to_string(),
        "unaligned or out-of-range upload: tokens"
    );
    assert!(storage.is_empty());

    let error = transport::decode_records(&[0; 8], Fence(1), 4, 8).unwrap_err();
    assert!(matches!(
        error,
        Error::Execution(ExecutionError::Completion(_))
    ));
    assert_eq!(error.to_string(), "completion extent mismatch");
}

#[test]
fn physical_lane_records_reject_stale_sequences_and_impossible_status() {
    let mut records = [[0i64; VECTOR_RECORD_FIELDS]; 4];
    records[3][..8].copy_from_slice(&[7, 9, 65, 2, 88, 1, 0, 0]);
    records[3][8] = 1;
    records[3][12] = -1;
    records[3][15] = 1;
    records[3][16..].fill(-1);
    records[3][16] = 88;
    let bytes = |records: [[i64; VECTOR_RECORD_FIELDS]; 4]| {
        records.into_iter().flatten().flat_map(i64::to_le_bytes).collect::<Vec<_>>()
    };
    let decoded = transport::decode_records(&bytes(records), Fence(9), 4, VECTOR_RECORD_FIELDS).unwrap();
    assert_eq!(decoded[3].generation, 7);
    assert_eq!(decoded[3].token_id, 88);
    assert_eq!(decoded[0].status, 0);
    assert!(transport::decode_records(&bytes(records), Fence(10), 4, VECTOR_RECORD_FIELDS).is_err());
    records[3][0] = 0;
    assert!(transport::decode_records(&bytes(records), Fence(9), 4, VECTOR_RECORD_FIELDS).is_err());
    records[3][0] = 7;
    records[3][5] = 4;
    assert!(transport::decode_records(&bytes(records), Fence(9), 4, VECTOR_RECORD_FIELDS).is_err());
    assert!(transport::decode_records(&[0; 4 * 8 * 8], Fence(9), 4, 8).is_err());
}

#[test]
fn speculative_requires_vector_storage_and_explicit_target_geometry() {
    let mut manifest = manifest();
    manifest.abi_version = ABI_VERSION;
    manifest.buffers[2].shape = vec![2, 4, VECTOR_RECORD_FIELDS];
    manifest.buffers[2].strides = vec![4 * VECTOR_RECORD_FIELDS, VECTOR_RECORD_FIELDS, 1];
    manifest.buffers[2].nbytes = 2 * 4 * VECTOR_RECORD_FIELDS * 8;
    manifest.graphs[0].kind = GraphKind::Speculative;
    for batch in [1, 2, 4] {
        manifest.graphs[0].batch_capacity = batch;
        for depth in 0..=7 {
            manifest.graphs[0].draft_tokens = depth;
            for width in 1..=depth + 1 {
                manifest.graphs[0].token_capacity = width;
                if width == 1 && depth != 0 {
                    assert!(manifest.validate().is_err());
                    continue;
                }
                for target in batch..=batch * width {
                    manifest.graphs[0].packed_token_capacity = target;
                    manifest.validate().unwrap();
                }
            }
        }
    }
    let mut invalid = manifest.clone();
    invalid.graphs[0].packed_token_capacity = 0;
    assert!(invalid.validate().is_err());
    let mut invalid = manifest.clone();
    invalid.graphs[0].packed_token_capacity = 33;
    assert!(invalid.validate().is_err());
    let mut invalid = manifest.clone();
    invalid.graphs[0].token_capacity = 17;
    assert!(invalid.validate().is_err());
    manifest.abi_version = 3;
    manifest.validate().unwrap();
}

#[test]
fn speculative_operation_consumes_embeddings_and_rejects_removed_graph_names() {
    assert_eq!(GraphKind::try_from("speculative").unwrap(), GraphKind::Speculative);
    assert!(crate::engram::consumes(GraphKind::Speculative));
    assert!(crate::model::contract::GraphOperation::try_from(GraphKind::Speculative).is_ok());
    for name in ["proposal", "verification", "packed_speculative"] {
        assert!(GraphKind::try_from(name).is_err());
    }
}

#[test]
fn vector_parser_rejects_counts_tails_and_stale_epochs_without_cuda() {
    let mut vector = TokenVector {
        emitted_count: 3,
        offered_drafts: 7,
        accepted_drafts: 3,
        copy_offered_mask: 3,
        model_reserved: 65,
        draft_cache_consumed: 66,
        verification_width: 8,
        tokens: vec![-1; 16],
        ..Default::default()
    };
    vector.tokens[..3].copy_from_slice(&[40, 41, 42]);
    let good = CompletionRecord {
        generation: 3,
        submission_sequence: 9,
        consumed_tokens: 67,
        generated_tokens: 4,
        token_id: 42,
        status: 2,
        vector: Some(vector),
        ..Default::default()
    };
    let encoded = |row: CompletionRecord| {
        let mut bytes = vec![0; 4 * VECTOR_RECORD_FIELDS * 8];
        for (dst, field) in bytes[..VECTOR_RECORD_FIELDS * 8]
            .chunks_exact_mut(8)
            .zip(row.fields())
        {
            dst.copy_from_slice(&field.to_le_bytes());
        }
        bytes
    };
    assert_eq!(
        transport::decode_records(&encoded(good.clone()), Fence(9), 4, VECTOR_RECORD_FIELDS).unwrap()[0],
        good
    );
    for change in 0..8 {
        let mut row = good.clone();
        let v = row.vector.as_mut().unwrap();
        match change {
            0 => v.emitted_count = 9,
            1 => v.tokens[3] = 1,
            2 => v.accepted_drafts = 1,
            3 => v.offered_drafts = 8,
            4 => v.copy_offered_mask = 128,
            5 => v.draft_cache_consumed = -2,
            6 => row.token_id = 40,
            _ => row.submission_sequence = 8,
        }
        assert!(
            transport::decode_records(&encoded(row), Fence(9), 4, VECTOR_RECORD_FIELDS).is_err(),
            "change{change}"
        );
    }
}

#[test]
fn resolved_uploads_reject_unknown_missing_duplicate_and_invalid_ranges() {
    let manifest = manifest();
    manifest.validate().unwrap();
    let mut storage = Vec::new();
    let valid = Upload {
        buffer: "tokens",
        offset: 8,
        bytes: &[1; 8],
    };
    for uploads in [
        vec![Upload {
            buffer: "missing",
            offset: 0,
            bytes: &[0; 8],
        }],
        vec![Upload {
            buffer: "completion_records",
            offset: 0,
            bytes: &[0; 8],
        }],
        vec![Upload {
            buffer: "submission_sequence",
            offset: 0,
            bytes: &[0; 8],
        }],
        vec![Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &[],
        }],
        vec![Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &[0; 7],
        }],
        vec![Upload {
            buffer: "tokens",
            offset: usize::MAX - 7,
            bytes: &[0; 16],
        }],
        vec![Upload {
            buffer: "tokens",
            offset: 24,
            bytes: &[0; 16],
        }],
        vec![
            Upload {
                buffer: "tokens",
                offset: 8,
                bytes: &[0; 8],
            },
            Upload {
                buffer: "tokens",
                offset: 8,
                bytes: &[0; 8],
            },
        ],
        vec![
            Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &[0; 16],
            },
            Upload {
                buffer: "tokens",
                offset: 8,
                bytes: &[0; 16],
            },
        ],
    ] {
        assert!(transport::validate_uploads(&manifest, 0, &uploads, &mut storage).is_err());
    }
    assert!(transport::validate_uploads(&manifest, 1, &[], &mut storage).is_err());
    let mut missing = manifest.clone();
    missing.buffers.retain(|buffer| buffer.name != "tokens");
    assert!(transport::validate_uploads(&missing, 0, &[valid], &mut storage).is_err());
    missing = manifest.clone();
    missing.graphs[0]
        .input_bindings
        .retain(|binding| binding.buffer_name != "frame_index");
    assert!(transport::validate_uploads(&missing, 0, &[], &mut storage).is_err());

    // Failure can leave scratch descriptors, but the next validation clears them.
    let accepted = [Upload {
        buffer: "tokens",
        offset: 24,
        bytes: &[5; 8],
    }];
    let resolved = transport::validate_uploads(&manifest, 0, &accepted, &mut storage).unwrap();
    assert_eq!(
        resolved.copies().collect::<Vec<_>>(),
        vec![
            transport::ResolvedUpload {
                host_offset: 40,
                device_address: 0x4018,
                nbytes: 8
            },
            transport::ResolvedUpload {
                host_offset: 0,
                device_address: 0x1000,
                nbytes: 4
            },
            transport::ResolvedUpload {
                host_offset: 8,
                device_address: 0x2000,
                nbytes: 8
            },
        ]
    );
}

#[test]
fn failed_validation_never_changes_a_staged_frame() {
    let manifest = manifest();
    let mut storage = Vec::new();
    let mut frame = vec![0xA5; manifest.input_frame_bytes];
    let before = frame.clone();
    let uploads = [
        Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &[1; 8],
        },
        Upload {
            buffer: "tokens",
            offset: 4,
            bytes: &[2; 8],
        },
    ];
    if let Ok(resolved) = transport::validate_uploads(&manifest, 0, &uploads, &mut storage) {
        resolved.stage(&mut frame, 0, 1);
        panic!("invalid command reached frame staging");
    }
    assert_eq!(frame, before);
    // An omitted upload is valid; only executor-owned input words are staged.
    let resolved = transport::validate_uploads(&manifest, 0, &[], &mut storage).unwrap();
    resolved.stage(&mut frame, 1, 2);
    assert_eq!(&frame[..4], &1i32.to_le_bytes());
    assert_eq!(&frame[8..16], &2i64.to_le_bytes());
    assert_eq!(&frame[4..8], &before[4..8]);
    assert_eq!(&frame[16..], &before[16..]);
    assert_eq!(resolved.copies().count(), 2);
}

#[test]
fn reusable_resolution_preserves_two_frames_and_exact_partial_copy_ranges() {
    let manifest = manifest();
    manifest.validate().unwrap();
    let mut storage = Vec::with_capacity(12);
    let pointer = storage.as_ptr();
    let capacity = storage.capacity();
    let mut frames = [
        vec![0xA5; manifest.input_frame_bytes],
        vec![0x5A; manifest.input_frame_bytes],
    ];
    let mut device = vec![0xCC; 0x4020];
    let first = {
        let bytes = 0x0123_4567_89AB_CDEFi64.to_le_bytes();
        let uploads = [Upload {
            buffer: "tokens",
            offset: 8,
            bytes: &bytes,
        }];
        let resolved = transport::validate_uploads(&manifest, 0, &uploads, &mut storage).unwrap();
        resolved.stage(&mut frames[0], 0, 10);
        let copies = resolved.copies().collect::<Vec<_>>();
        assert_eq!(&frames[0][24..32], &bytes);
        copies
    };
    let staged = frames[0].clone();
    {
        let bytes = (-77i64).to_le_bytes();
        let uploads = [Upload {
            buffer: "tokens",
            offset: 24,
            bytes: &bytes,
        }];
        let resolved = transport::validate_uploads(&manifest, 0, &uploads, &mut storage).unwrap();
        resolved.stage(&mut frames[1], 1, 11);
        assert_eq!(&frames[1][40..48], &bytes);
    }
    assert_eq!(frames[0], staged);
    assert_eq!(storage.as_ptr(), pointer);
    assert_eq!(storage.capacity(), capacity);
    // The first pinned frame remains sufficient after source bytes and descriptors
    // were replaced. This CPU transfer model checks the actual resolved ranges.
    for binding in first {
        device[binding.device_address..binding.device_address + binding.nbytes]
            .copy_from_slice(&frames[0][binding.host_offset..binding.host_offset + binding.nbytes]);
    }
    assert_eq!(&device[0x1000..0x1004], &0i32.to_le_bytes());
    assert_eq!(&device[0x2000..0x2008], &10i64.to_le_bytes());
    assert_eq!(
        &device[0x4008..0x4010],
        &0x0123_4567_89AB_CDEFi64.to_le_bytes()
    );
    assert_eq!(&device[0x4000..0x4008], &[0xCC; 8]);
    assert_eq!(&device[0x4010..0x4020], &[0xCC; 16]);
    let uploads = [Upload {
        buffer: "tokens",
        offset: 16,
        bytes: &[0x71; 8],
    }];
    let resolved = transport::validate_uploads(&manifest, 0, &uploads, &mut storage).unwrap();
    resolved.stage(&mut frames[0], 0, 12);
    for binding in resolved.copies() {
        device[binding.device_address..binding.device_address + binding.nbytes]
            .copy_from_slice(&frames[0][binding.host_offset..binding.host_offset + binding.nbytes]);
    }
    assert_eq!(
        &device[0x4008..0x4010],
        &0x0123_4567_89AB_CDEFi64.to_le_bytes()
    );
    assert_eq!(&device[0x4010..0x4018], &[0x71; 8]);
    assert_eq!(&device[0x4018..0x4020], &[0xCC; 8]);
    assert_eq!(&device[0x2000..0x2008], &12i64.to_le_bytes());
}

#[test]
fn fragmented_upload_descriptors_reuse_their_highwater_capacity() {
    let manifest = manifest();
    let mut storage = Vec::with_capacity(1);
    let uploads = [24, 0, 16, 8].map(|offset| Upload {
        buffer: "tokens",
        offset,
        bytes: &[0x31; 8],
    });
    let mut frame = vec![0xA5; manifest.input_frame_bytes];
    transport::validate_uploads(&manifest, 0, &uploads, &mut storage)
        .unwrap()
        .stage(&mut frame, 0, 1);
    let pointer = storage.as_ptr();
    let capacity = storage.capacity();
    assert!(capacity >= 4);
    assert_eq!(&frame[16..48], &[0x31; 32]);
    for sequence in 2..258 {
        let count = sequence as usize % 5;
        let resolved =
            transport::validate_uploads(&manifest, 0, &uploads[..count], &mut storage).unwrap();
        assert_eq!(resolved.copies().count(), count + 2);
        resolved.stage(&mut frame, 0, sequence);
        assert_eq!(storage.as_ptr(), pointer);
        assert_eq!(storage.capacity(), capacity);
    }
}

#[test]
fn mixed_manifest_requires_independent_prompt_capacity_and_a_role_input() {
    let mut m = manifest();
    m.abi_version = ABI_VERSION;
    m.buffers[2].shape = vec![2, 4, VECTOR_RECORD_FIELDS];
    m.buffers[2].strides = vec![4 * VECTOR_RECORD_FIELDS, VECTOR_RECORD_FIELDS, 1];
    m.buffers[2].nbytes = 2 * 4 * VECTOR_RECORD_FIELDS * 8;
    m.graphs[0].kind = GraphKind::Mixed;
    m.graphs[0].prefill_capacity = 512;
    m.graphs[0].token_capacity = 8;
    assert!(m.validate().is_err());
    m.buffers.push(BufferDescriptor {
        name: "prefill_row".into(),
        address: 0x6000,
        nbytes: 4,
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
    });
    let offset = m.input_frame_bytes;
    m.input_frame_bytes += 8;
    m.graphs[0].input_bindings.push(InputBinding {
        buffer_name: "prefill_row".into(),
        host_offset: offset,
        nbytes: 4,
    });
    m.validate().unwrap();
    assert_eq!(m.graphs[0].packed_tokens(), 536);
    for (batch, width, prefill) in [
        (1, 8, 512),
        (4, 17, 512),
        (4, 8, 0),
        (4, 8, 65),
        (4, 8, 1usize << 31),
    ] {
        let mut bad = m.clone();
        bad.graphs[0].batch_capacity = batch;
        bad.graphs[0].token_capacity = width;
        bad.graphs[0].prefill_capacity = prefill;
        assert!(bad.validate().is_err());
    }
    m.graphs[0].kind = GraphKind::Speculative;
    assert!(m.validate().is_err());
}

pub(super) fn with_logprobs(k: usize) -> ExecutionManifest {
    let mut value = manifest();
    let fields = LOGPROB_PAIR_FIELDS * (1 + k);
    value.buffers.push(BufferDescriptor {
        name: "completion_logprobs".into(), address: 0x10000,
        nbytes: 2 * 4 * MAX_OUTPUT_TOKENS * fields * size_of::<i32>(),
        dtype: Dtype::Int32, shape: vec![2, 4, MAX_OUTPUT_TOKENS, fields],
        strides: vec![4 * MAX_OUTPUT_TOKENS * fields, MAX_OUTPUT_TOKENS * fields, fields, 1],
    });
    value.buffers.push(BufferDescriptor {
        name: "logprob_requested".into(), address: if k == MAX_LOGPROB_TOKEN_IDS { 0x60000 } else { 0x20000 },
        nbytes: 16, dtype: Dtype::Int32, shape: vec![4], strides: vec![1],
    });
    value.graphs[0].input_bindings.push(InputBinding {
        buffer_name: "logprob_requested".into(),
        host_offset: value.input_frame_bytes, nbytes: 16,
    });
    value.input_frame_bytes += 16;
    if k == MAX_LOGPROB_TOKEN_IDS {
        for (name, address, shape, strides) in [
            ("logprob_token_ids", 0x40000, vec![4, k], vec![k, 1]),
            ("logprob_token_id_counts", 0x50000, vec![4], vec![1]),
        ] {
            let nbytes = shape.iter().product::<usize>() * 4;
            value.buffers.push(BufferDescriptor {
                name: name.into(),
                address,
                nbytes,
                dtype: Dtype::Int32,
                shape,
                strides,
            });
            value.graphs[0].input_bindings.push(InputBinding {
                buffer_name: name.into(),
                host_offset: value.input_frame_bytes,
                nbytes,
            });
            value.input_frame_bytes += nbytes;
        }
    }
    value
}

#[test]
fn old_execution_manifests_serve_without_logprob_outputs_and_partial_declarations_fail() {
    let old = manifest();
    old.validate().unwrap();
    assert_eq!(old.max_top_logprobs().unwrap(), 0);
    for k in (1..=MAX_TOP_LOGPROBS).chain([MAX_LOGPROB_TOKEN_IDS]) {
        let current = with_logprobs(k);
        current.validate().unwrap();
        assert_eq!(current.max_top_logprobs().unwrap(), k.min(MAX_TOP_LOGPROBS));
        for name in ["completion_logprobs", "logprob_requested"] {
            let mut partial = current.clone();
            partial.buffers.retain(|b| b.name != name);
            let error = partial.max_top_logprobs().unwrap_err();
            assert!(matches!(&error, Error::Execution(ExecutionError::Manifest(_))));
            assert!(error.to_string().contains(name));
            assert!(partial.validate().is_err());
        }
    }
    for k in [0, MAX_TOP_LOGPROBS + 1] {
        assert!(with_logprobs(k).validate().is_err());
    }
    let mut missing = with_logprobs(MAX_TOP_LOGPROBS);
    missing.graphs[0].input_bindings.pop();
    assert!(missing.validate().is_err());
    for field in 0..4 {
        let mut malformed = with_logprobs(MAX_TOP_LOGPROBS);
        let output = malformed.buffers.iter_mut()
            .find(|b| b.name == "completion_logprobs").unwrap();
        output.shape[field] += 1;
        let error = malformed.max_top_logprobs().unwrap_err();
        assert!(matches!(&error, Error::Execution(ExecutionError::Manifest(_))));
        let message = error.to_string();
        assert!(message.contains("completion_logprobs"));
        assert!(message.contains("expected Int32 shape") && message.contains("got Int32 shape"));
        assert!(malformed.validate().is_err());
    }
}

#[test]
fn logprob_readback_uses_only_emitted_positions_and_validates_chosen_ids() {
    let mut records = vec![CompletionRecord { vector: Some(TokenVector { tokens: vec![-1; 16], ..Default::default() }), ..Default::default() }; 4];
    records[2] = CompletionRecord {
        generation: 9, submission_sequence: 7, consumed_tokens: 3,
        generated_tokens: 2, token_id: 8, status: 1,
        vector: Some(TokenVector {
            emitted_count: 2, offered_drafts: 1, accepted_drafts: 1, verification_width: 2,
            tokens: vec![7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], ..Default::default()
        }),
        ..Default::default()
    };
    for k in 1..=MAX_TOP_LOGPROBS {
        let fields = 2 * (1 + k);
        let mut words = vec![-1i32; 4 * MAX_OUTPUT_TOKENS * fields];
        for (position, token) in [7, 8].into_iter().enumerate() {
            let start = (2 * MAX_OUTPUT_TOKENS + position) * fields;
            let row = &mut words[start..start + fields];
            row[0] = token;
            row[1] = (-3f32).to_bits() as i32;
            row[2] = 5;
            row[3] = (-2f32).to_bits() as i32;
        }
        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let decoded = transport::decode_logprobs(&bytes, &records, k, fields, 1 << 2, &[]).unwrap();
        assert!(decoded[0].iter().all(Option::is_none));
        assert_eq!(decoded[2][0].as_ref().unwrap().token, 7);
        assert_eq!(decoded[2][1].as_ref().unwrap().logprob, -3.);
        assert_eq!(decoded[2][0].as_ref().unwrap().top.len(), 1);
        assert!(decoded[2][2..].iter().all(Option::is_none));
        records[2].vector.as_mut().unwrap().tokens[0] = 4;
        assert!(transport::decode_logprobs(&bytes, &records, k, fields, 1 << 2, &[]).is_err());
        records[2].vector.as_mut().unwrap().tokens[0] = 7;
    }
}

#[test]
fn prompt_payload_guards_ranks_order_and_frame_extents_are_checked() {
    let row = |token: i32, lp: f32, rank: i32| {
        let mut words = vec![-1i32; PROMPT_FIELDS];
        words[..3].copy_from_slice(&[token, lp.to_bits() as i32, rank]);
        for i in 0..MAX_TOP_LOGPROBS {
            words[3 + 2 * i] = i as i32;
            words[4 + 2 * i] = (-((i + 1) as f32)).to_bits() as i32;
        }
        words
    };
    let guard = row(-1, f32::NAN, 0);
    let actual = row(30, -12., 43);
    let bytes: Vec<_> = guard.iter().chain(&actual).flat_map(|v| v.to_ne_bytes()).collect();
    let result = transport::decode_prompt_logprobs(&bytes, 2).unwrap();
    assert!(result[0].is_none());
    let value = result[1].as_ref().unwrap();
    assert_eq!(value.rank, 43);
    assert_eq!(value.value.token, 30);
    assert_eq!(value.value.top[19], (19, -20.));
    assert!(transport::decode_prompt_logprobs(&bytes[..bytes.len() - 1], 2).is_err());
    assert_eq!(transport::decode_prompt_logprobs(&bytes, 1).unwrap(), vec![None]);
    for bad in [row(30, f32::NAN, 1), row(30, -1., 0), row(-1, -1., 0)] {
        let bytes: Vec<_> = bad.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert!(transport::decode_prompt_logprobs(&bytes, 1).is_err());
    }
}

#[test]
fn older_manifests_have_no_prompt_storage_and_scoring_requires_a_complete_layout() {
    let mut value = manifest();
    assert_eq!(value.prompt_logprob_capacity().unwrap(), 0);
    value.validate().unwrap();
    value.buffers.push(BufferDescriptor { name: "prompt_target_tokens".into(), address: 0x100000,
        nbytes: 512 * 4, dtype: Dtype::Int32, shape: vec![512], strides: vec![1] });
    assert!(value.validate().is_err());
}

#[test]
fn prompt_catalog_storage_and_bindings_are_validated_together() {
    let mut value = with_logprobs(MAX_TOP_LOGPROBS);
    value.buffers.push(BufferDescriptor { name: "prompt_target_tokens".into(), address: 0x300000,
        nbytes: 512 * 4, dtype: Dtype::Int32, shape: vec![512], strides: vec![1] });
    value.buffers.push(BufferDescriptor { name: "prompt_logprobs".into(), address: 0x400000,
        nbytes: 2 * 512 * PROMPT_FIELDS * 4, dtype: Dtype::Int32, shape: vec![2, 512, PROMPT_FIELDS],
        strides: vec![512 * PROMPT_FIELDS, PROMPT_FIELDS, 1] });
    value.graphs[0].kind = GraphKind::ScoredPrefill;
    value.graphs[0].batch_capacity = 1;
    value.graphs[0].token_capacity = 512;
    value.graphs[0].input_bindings.push(InputBinding { buffer_name: "prompt_target_tokens".into(),
        host_offset: value.input_frame_bytes, nbytes: 512 * 4 });
    value.input_frame_bytes += 512 * 4;
    value.validate().unwrap();
    assert_eq!(value.prompt_logprob_capacity().unwrap(), 512);
    let mut narrow = value.clone();
    let output = narrow
        .buffers
        .iter_mut()
        .find(|b| b.name == "completion_logprobs")
        .unwrap();
    output.shape[3] = 4;
    output.strides = vec![4 * MAX_OUTPUT_TOKENS * 4, MAX_OUTPUT_TOKENS * 4, 4, 1];
    output.nbytes = 2 * 4 * MAX_OUTPUT_TOKENS * 4 * 4;
    assert_eq!(narrow.max_top_logprobs().unwrap(), 1);
    assert!(narrow.validate().is_err());
    for name in ["prompt_logprobs", "prompt_target_tokens"] {
        let mut partial = value.clone();
        partial.buffers.retain(|b| b.name != name);
        assert!(partial.validate().is_err());
    }
    let mut malformed = value.clone();
    malformed.graphs[0].token_capacity = 1024;
    assert!(malformed.validate().is_err());
    let mut missing = value.clone();
    missing.graphs[0].input_bindings.retain(|b| b.buffer_name != "prompt_target_tokens");
    assert!(missing.validate().is_err());
    let mut ordinary = value;
    ordinary.graphs[0].kind = GraphKind::Prefill;
    assert!(ordinary.validate().is_err());
}

#[test]
fn packed_combined_peer_agreement_checks_the_complete_committed_vector() {
    let mut vector = TokenVector { verification_width: 6, tokens: vec![-1; 16], ..Default::default() };
    vector.offered_drafts = 1;
    let record = CompletionRecord { generation: 1, submission_sequence: 1, consumed_tokens: 65,
        token_id: -1, status: 1, vector: Some(vector), ..Default::default() };
    let completion = || FrameCompletion { speculative_survival: None, prompt_logprobs: None, outputs: vec![], video_outputs: Vec::new(), fence: crate::cache::Fence(1), graph_index: 0,
        records: vec![record.clone(); 4].into(), timing: Default::default(), logprobs: None, proposal_confidence: None };
    for mutation in 0..5 {
        let root = completion(); let mut peer = completion();
        match mutation {
            0 => peer.records[3].vector.as_mut().unwrap().offered_drafts = 2,
            1 => peer.records[3].vector.as_mut().unwrap().accepted_drafts = 1,
            2 => peer.records[3].vector.as_mut().unwrap().verification_width = 5,
            3 => peer.records[3].generated_tokens = 1,
            _ => peer.records[3].token_id = 100,
        }
        assert!(parallel::agree(&root, &peer).is_ok(), "legacy agreement contract remains unchanged");
        assert!(parallel::agree_speculative(&root, &peer).is_err());
    }
    parallel::agree_speculative(&completion(), &completion()).unwrap();
}

#[test]
fn packed_combined_peer_agreement_ignores_only_undefined_inactive_vector_payload() {
    let active = CompletionRecord { generation: 1, submission_sequence: 1, consumed_tokens: 65,
        token_id: -1, status: 1, vector: Some(TokenVector { verification_width: 6, tokens: vec![-1; 16], ..Default::default() }),
        ..Default::default() };
    let mut root = FrameCompletion { speculative_survival: None, prompt_logprobs: None, outputs: vec![], video_outputs: Vec::new(), fence: crate::cache::Fence(1), graph_index: 0,
        records: vec![active.clone(); 4].into(), timing: Default::default(), logprobs: None, proposal_confidence: None };
    root.records[3].status = 0;
    let mut peer_records = root.records.clone();
    peer_records[3].generated_tokens = 17;
    peer_records[3].token_id = 400;
    peer_records[3].vector.as_mut().unwrap().offered_drafts = 6;
    peer_records[3].vector.as_mut().unwrap().verification_width = 7;
    peer_records[3].vector.as_mut().unwrap().tokens[7] = 999;
    // Both byte images satisfy the transport ABI; inactive payload is not state.
    for records in [&root.records, &peer_records] {
        let bytes: Vec<_> = records.iter().flat_map(|r| r.fields()).flat_map(i64::to_le_bytes).collect();
        transport::decode_records(&bytes, crate::cache::Fence(1), 4, VECTOR_RECORD_FIELDS).unwrap();
    }
    let mut peer = FrameCompletion { speculative_survival: None, prompt_logprobs: None, outputs: vec![], video_outputs: Vec::new(), records: peer_records, fence: root.fence, graph_index: root.graph_index,
        timing: Default::default(), logprobs: None, proposal_confidence: None };
    parallel::agree_speculative(&root, &peer).unwrap();
    peer.records[3].generation += 1;
    assert!(parallel::agree_speculative(&root, &peer).is_err(), "base epoch checks remain unchanged");
}

#[test]
fn explicit_logprob_decoding_preserves_order_appends_sample_and_honors_pitch() {
    for count in [1, 20, 21, 127, 128] {
        for fields in [2 + 2 * count.max(MAX_TOP_LOGPROBS), LOGPROB_FIELDS] {
            let mut records = vec![CompletionRecord { vector: Some(TokenVector { tokens: vec![-1; 16], ..Default::default() }), ..Default::default() }; 2];
            records[1].status = 1;
            records[1].token_id = 999;
            records[1].vector.as_mut().unwrap().emitted_count = 1;
            records[1].vector.as_mut().unwrap().tokens[0] = 999;
            let ids: Vec<u32> = (0..count as u32).rev().collect();
            let selections = [vec![], ids.clone()];
            let mut words = vec![-777i32; 2 * MAX_OUTPUT_TOKENS * fields];
            let start = MAX_OUTPUT_TOKENS * fields;
            words[start] = 999;
            words[start + 1] = (-4f32).to_bits() as i32;
            for (i, id) in ids.iter().enumerate() {
                words[start + 2 + 2 * i] = *id as i32;
                words[start + 3 + 2 * i] = (-2f32).to_bits() as i32;
            }
            let decode = |words: &[i32], records: &[CompletionRecord]| {
                let bytes: Vec<_> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
                transport::decode_logprobs(
                    &bytes,
                    records,
                    MAX_TOP_LOGPROBS,
                    fields,
                    2,
                    &selections,
                )
            };
            let result = decode(&words, &records).unwrap();
            let value = result[1][0].as_ref().unwrap();
            assert_eq!(value.top.len(), count + 1);
            assert_eq!(
                value.top[..count].iter().map(|p| p.0).collect::<Vec<_>>(),
                ids
            );
            assert_eq!(value.top[count], (999, -4.));
            assert!(result[1][1..].iter().all(Option::is_none));
            words[start] = ids[0] as i32;
            records[1].token_id = i64::from(ids[0]);
            records[1].vector.as_mut().unwrap().tokens[0] = i64::from(ids[0]);
            assert_eq!(
                decode(&words, &records).unwrap()[1][0]
                    .as_ref()
                    .unwrap()
                    .top
                    .len(),
                count
            );
            words[start + 2] = 999;
            assert!(decode(&words, &records).is_err());
        }
    }
    let current = with_logprobs(MAX_LOGPROB_TOKEN_IDS);
    for name in ["logprob_token_ids", "logprob_token_id_counts"] {
        let mut partial = current.clone();
        partial.buffers.retain(|buffer| buffer.name != name);
        assert!(partial.validate().is_err());
        let mut missing = current.clone();
        missing.graphs[0]
            .input_bindings
            .retain(|binding| binding.buffer_name != name);
        assert!(missing.validate().is_err());
    }
}

#[test]
fn confidence_readback_is_declared_per_graph_and_bounded_by_frame_capacity() {
    let mut manifest = manifest();
    let graph = &mut manifest.graphs[0];
    graph.kind = GraphKind::Speculative;
    graph.draft_tokens = 3;
    graph.token_capacity = 2;
    graph.packed_token_capacity = 5;
    manifest.validate().unwrap();
    manifest.graphs[0].confidence_width = 3;
    assert!(manifest.validate().is_err());
    manifest.buffers.push(BufferDescriptor {
        name: "proposal_confidence".into(), address: 0x20000,
        nbytes: 2 * 4 * MAX_DRAFT_TOKENS * 4, dtype: Dtype::Float32,
        shape: vec![2, 4, MAX_DRAFT_TOKENS], strides: vec![4 * MAX_DRAFT_TOKENS, MAX_DRAFT_TOKENS, 1],
    });
    manifest.validate().unwrap();
    let mut no_readback = manifest.graphs[0].clone();
    no_readback.name = "speculative_without_confidence".into();
    no_readback.handle += 1;
    no_readback.confidence_width = 0;
    manifest.graphs.push(no_readback);
    manifest.validate().unwrap();
    let mut invalid = manifest.clone();
    invalid.graphs[0].confidence_width = 4;
    assert!(invalid.validate().is_err());
    let mut invalid = manifest.clone();
    let buffer = invalid.buffers.last_mut().unwrap();
    buffer.shape = vec![2, 4, 2];
    buffer.strides = vec![8, 2, 1];
    buffer.nbytes = 2 * 4 * 2 * 4;
    assert!(invalid.validate().is_err());
}

#[test]
fn scheduler_width_one_round_has_no_proposal_work() {
    use crate::scheduler::{ScheduledLane, ScheduledStep, RequestHandle};
    let mut step = ScheduledStep {
        kind: GraphKind::Speculative, batch_capacity: 1, token_capacity: 1,
        draft_tokens: 0, packed_token_capacity: 1, mixed: None, requires_feedback: false,
        lanes: vec![ScheduledLane { request: RequestHandle { slot: 0, generation: 1 }, start_position: 64, tokens: 1 }],
    };
    step.validate_mixed().unwrap();
    step.draft_tokens = 1;
    assert!(step.validate_mixed().is_err());
    step.token_capacity = 2;
    step.draft_tokens = 7;
    step.validate_mixed().unwrap();
}

#[test]
#[should_panic(expected = "completion serialization requires a token vector")]
fn completion_serialization_rejects_missing_vector_storage() {
    CompletionRecord::default().fields();
}

pub(super) fn tuning_manifest() -> ExecutionManifest {
    let mut value = manifest();
    for (name, address, dtype, nbytes) in [
        ("choice", 0x10000, Dtype::Int64, 8),
        ("tuning_status", 0x10010, Dtype::Int32, 4),
    ] {
        value.buffers.push(BufferDescriptor { name: name.into(), address, dtype, nbytes,
            shape: vec![1], strides: vec![1] });
    }
    value.tuning_graphs.push(TuningGraphDescriptor { name: "select".into(), handle: 0x90000,
        outputs: vec!["choice".into()], status_buffer: "tuning_status".into() });
    value.graphs[0].tuned_bindings.push(TunedBinding { buffer: "choice".into(), tuning_graph: "select".into() });
    value
}

#[test]
fn tuning_outputs_have_exact_producers_and_no_host_writers() {
    let valid = tuning_manifest();
    valid.validate().unwrap();
    for mutation in 0..7 {
        let mut value = valid.clone();
        match mutation {
            0 => value.graphs[0].tuned_bindings[0].tuning_graph = "missing".into(),
            1 => value.graphs[0].tuned_bindings[0].buffer = "missing".into(),
            2 => value.tuning_graphs[0].outputs.push("choice".into()),
            3 => value.tuning_graphs[0].status_buffer = "choice".into(),
            4 => value.tuning_graphs[0].outputs = vec!["frame_index".into()],
            5 => value.tuning_graphs[0].handle = value.graphs[0].handle,
            _ => { let duplicate = value.graphs[0].tuned_bindings[0].clone(); value.graphs[0].tuned_bindings.push(duplicate); },
        }
        assert!(value.validate().is_err(), "mutation {mutation}");
    }
}

#[test]
fn tuning_order_is_manifest_order_and_deduplicates_consumers() {
    let mut value = tuning_manifest();
    value.graphs.push(value.graphs[0].clone());
    assert_eq!(value.referenced_tuning_graphs(), vec![0]);
    value.graphs.iter_mut().for_each(|graph| graph.tuned_bindings.clear());
    assert!(value.referenced_tuning_graphs().is_empty());
}

#[test]
fn core_sized_completion_records_roundtrip_without_a_fixed_depth_ceiling() {
    for capacity in [1usize, 8, 16, 33, 65] {
        let tokens: Vec<_> = (0..capacity).map(|i| 100 + i as i64).collect();
        let record = CompletionRecord { generation: 1, submission_sequence: 2, consumed_tokens: capacity as i64,
            generated_tokens: capacity as i64, token_id: *tokens.last().unwrap(), status: 1,
            vector: Some(TokenVector { emitted_count: capacity as i64, offered_drafts: capacity as i64 - 1,
                accepted_drafts: capacity as i64 - 1, copy_offered_mask: 0,
                verification_width: capacity as i64, tokens, ..Default::default() }), ..Default::default() };
        let fields = COMPLETION_METADATA_FIELDS + capacity;
        let bytes: Vec<_> = record.fields().into_iter().flat_map(i64::to_le_bytes).collect();
        let decoded = transport::decode_records(&bytes, Fence(2), 1, fields).unwrap();
        assert_eq!(decoded[0], record);
        assert!(transport::decode_records(&bytes[..bytes.len() - 8], Fence(2), 1, fields).is_err());
        let mut invalid = record;
        invalid.vector.as_mut().unwrap().verification_width = capacity as i64 + 1;
        assert!(invalid.validate_vector().is_err());
        let mut manifest = manifest();
        manifest.completion_token_capacity = capacity;
        let output = &mut manifest.buffers[2];
        output.address = 0x10000;
        output.shape = vec![2, 4, fields];
        output.strides = vec![4 * fields, fields, 1];
        output.nbytes = 2 * 4 * fields * 8;
        manifest.graphs[0].kind = GraphKind::Speculative;
        manifest.graphs[0].token_capacity = capacity;
        manifest.graphs[0].draft_tokens = capacity - 1;
        manifest.graphs[0].packed_token_capacity = 4 * capacity;
        manifest.validate().unwrap();
        if capacity > 1 {
            manifest.buffers.push(BufferDescriptor { name: "completion_speculative_survival".into(),
                address: 0x20000, nbytes: 2 * 4 * (capacity - 1) * 4, dtype: Dtype::Float32,
                shape: vec![2, 4, capacity - 1], strides: vec![4 * (capacity - 1), capacity - 1, 1] });
            manifest.validate().unwrap();
        }
        manifest.completion_token_capacity += 1;
        assert!(manifest.validate().is_err());
    }
    assert_eq!(resolve_completion_token_capacity(0), 8);
    assert_eq!(resolve_completion_token_capacity(1), 1);
    assert_eq!(resolve_completion_token_capacity(65), 65);
    let mut previous = manifest();
    previous.abi_version = 5;
    previous.validate().unwrap();
}

#[test]
fn core_sized_logprobs_and_survival_decode_active_and_padding_rows() {
    for capacity in [1usize, 8, 16, 33, 65] {
        let mut records = vec![CompletionRecord { vector: Some(TokenVector {
            tokens: vec![-1; capacity], ..Default::default() }), ..Default::default() }; 2];
        records[1].status = 1;
        records[1].token_id = 42;
        let vector = records[1].vector.as_mut().unwrap();
        vector.tokens[0] = 42;
        vector.emitted_count = 1;
        let fields = 4;
        let mut words = vec![0i32; 2 * capacity * fields];
        let start = capacity * fields;
        words[start..start + 4].copy_from_slice(&[42, (-0.5f32).to_bits() as i32, 42, (-0.5f32).to_bits() as i32]);
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let decoded = transport::decode_logprobs(&bytes, &records, 1, fields, 2, &[vec![], vec![]]).unwrap();
        assert_eq!(decoded[1].len(), capacity);
        assert_eq!(decoded[1][0].as_ref().unwrap().token, 42);
        assert!(decoded[0].iter().all(Option::is_none));
        assert!(decoded[1][1..].iter().all(Option::is_none));
        let rows = vec![vec![-1.0; capacity - 1]; 2];
        validate_speculative_survival(&rows, &records).unwrap();
        let mut invalid = rows;
        invalid[0].push(-1.0);
        assert!(validate_speculative_survival(&invalid, &records).is_err());
    }
}

#[test]
fn eight_token_completions_accept_shorter_proposal_confidence() {
    let mut value = manifest();
    value.abi_version = 5;
    value.completion_token_capacity = resolve_completion_token_capacity(0);
    let output = &mut value.buffers[2];
    output.shape = vec![2, 4, 24];
    output.strides = vec![96, 24, 1];
    output.nbytes = 2 * 4 * 24 * 8;
    value.graphs[0].kind = GraphKind::Speculative;
    value.graphs[0].token_capacity = 6;
    value.graphs[0].draft_tokens = 5;
    value.graphs[0].packed_token_capacity = 24;
    value.graphs[0].confidence_width = 5;
    value.buffers.push(BufferDescriptor { name: "proposal_confidence".into(),
        address: 0x20000, nbytes: 2 * 4 * 5 * 4, dtype: Dtype::Float32,
        shape: vec![2, 4, 5], strides: vec![20, 5, 1] });
    value.validate().unwrap();
    value.graphs[0].confidence_width = 6;
    value.graphs[0].draft_tokens = 6;
    value.graphs[0].token_capacity = 7;
    assert!(value.validate().is_err());
}

#[test]
fn proposal_confidence_validation_describes_submission_row_layout() {
    let mut value = manifest();
    value.max_active = 3;
    assert_eq!(value.request_capacity(), 4);
    value.graphs[0].kind = GraphKind::Speculative;
    value.graphs[0].token_capacity = 6;
    value.graphs[0].draft_tokens = 5;
    value.graphs[0].packed_token_capacity = 24;
    value.graphs[0].confidence_width = 5;
    value.buffers.push(BufferDescriptor {
        name: "proposal_confidence".into(),
        address: 0x20000,
        nbytes: 2 * 4 * 5 * 4,
        dtype: Dtype::Float32,
        shape: vec![2, 4, 5],
        strides: vec![20, 5, 1],
    });
    value.validate().unwrap();

    for (shape, strides, nbytes, dtype) in [
        (vec![2, 3, 5], vec![15, 5, 1], 2 * 3 * 5 * 4, Dtype::Float32),
        (vec![1, 4, 5], vec![20, 5, 1], 4 * 5 * 4, Dtype::Float32),
        (vec![2, 4, 16], vec![64, 16, 1], 2 * 4 * 16 * 4, Dtype::Float32),
        (vec![2, 4, 5], vec![20, 5, 1], 2 * 4 * 5 * 4, Dtype::Int32),
    ] {
        let mut invalid = value.clone();
        let buffer = invalid.buffers.last_mut().unwrap();
        buffer.shape = shape;
        buffer.strides = strides;
        buffer.nbytes = nbytes;
        buffer.dtype = dtype;
        let error = invalid.validate().unwrap_err().to_string();
        assert!(error.contains("submission row"), "{error}");
        assert!(error.contains("request_capacity"), "{error}");
        assert!(error.contains("draft depth 1..=completion_token_capacity - 1"), "{error}");
        assert!(!error.contains("request slot"), "{error}");
        assert!(!error.contains("request_slots"), "{error}");
    }

    let mut width_exceeds = value.clone();
    width_exceeds.graphs[0].confidence_width = 6;
    width_exceeds.graphs[0].draft_tokens = 6;
    width_exceeds.graphs[0].token_capacity = 7;

    let mut width_mismatch = value.clone();
    width_mismatch.graphs[0].confidence_width = 4;

    let mut non_speculative = value.clone();
    non_speculative.graphs[0].kind = GraphKind::Decode;
    non_speculative.graphs[0].token_capacity = 1;
    non_speculative.graphs[0].draft_tokens = 0;
    non_speculative.graphs[0].packed_token_capacity = 0;
    non_speculative.graphs[0].confidence_width = 1;

    for invalid in [width_exceeds, width_mismatch, non_speculative] {
        let error = invalid.validate().unwrap_err().to_string();
        assert!(error.contains("speculative graph whose confidence_width equals draft_tokens"), "{error}");
        assert!(error.contains("request_capacity"), "{error}");
        assert!(error.contains("submission-row"), "{error}");
        assert!(error.contains("draft depth 1..=completion_token_capacity - 1"), "{error}");
        assert!(!error.contains("request slot"), "{error}");
        assert!(!error.contains("request_slots"), "{error}");
    }
}

#[test]
fn persistent_worker_manifest_validation_enforces_handles_alignment_and_cardinality() {
    let mut value = manifest();
    let worker = PersistentWorkerDescriptor {
        worker_sm_count: 8,
        graph: "worker_loop".into(),
        handle: 0x99000,
        stop_flag_allocation: "worker_ctrl".into(),
        stop_flag_offset: 0,
        stop_flag_address: 0x2000_0000_0000,
        metrics_allocation: None,
        metrics_offset: 0,
        metrics_address: 0,
        metrics_count: 0,
        control: None,
    };
    value.persistent_workers = vec![worker.clone()];
    value.validate().unwrap();

    // Optional mapped-host u64 counter range validates when aligned and nonzero.
    let mut with_metrics = value.clone();
    {
        let w = &mut with_metrics.persistent_workers[0];
        w.metrics_allocation = Some("worker_ctrl".into());
        w.metrics_offset = 64;
        w.metrics_address = 0x2000_0000_0040;
        w.metrics_count = 8;
    }
    with_metrics.validate().unwrap();

    // More than one persistent worker is rejected explicitly.
    let mut two_workers = value.clone();
    let mut second = worker.clone();
    second.graph = "worker_loop_2".into();
    second.handle = 0x9a000;
    two_workers.persistent_workers.push(second);
    assert!(two_workers.validate().is_err());

    // Multi-rank execution rejects persistent workers explicitly.
    assert!(unsafe { threaded::ThreadedExecutor::new(value.clone(), vec![value.clone()]) }.is_err());
    assert!(unsafe { threaded::ThreadedExecutor::new(manifest(), vec![value.clone()]) }.is_err());

    for mutation in 0..14 {
        let mut bad = if mutation < 8 {
            value.clone()
        } else {
            with_metrics.clone()
        };
        let w = &mut bad.persistent_workers[0];
        match mutation {
            0 => w.worker_sm_count = 0,
            1 => w.graph = bad.graphs[0].name.clone(),
            2 => w.handle = bad.graphs[0].handle,
            3 => w.handle = 0,
            4 => w.stop_flag_allocation.clear(),
            5 => w.stop_flag_offset = 2,
            6 => w.stop_flag_address = 0x2000_0000_0002,
            7 => w.metrics_offset = 8,
            8 => w.metrics_allocation = None,
            9 => w.metrics_count = 0,
            10 => w.metrics_allocation = Some(String::new()),
            11 => w.metrics_offset = 68,
            12 => w.metrics_address = 0,
            _ => w.metrics_address = 0x2000_0000_0044,
        }
        assert!(
            bad.validate().is_err(),
            "expected persistent worker manifest mutation {mutation} to fail"
        );
    }
}

#[test]
fn packed_prefill_manifest_validation_enforces_geometry_and_excludes_scored_prefill() {
    for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
        for (batch, width, packed) in [(2, 128, 128), (4, 128, 512), (4, 256, 512)] {
            let mut value = manifest();
            value.graphs[0].kind = kind;
            value.graphs[0].batch_capacity = batch;
            value.graphs[0].token_capacity = width;
            value.graphs[0].packed_token_capacity = packed;
            value.graphs[0].draft_tokens = 0;
            value.validate().unwrap();
            assert_eq!(value.graphs[0].packed_tokens(), packed);
        }
    }
    let bad_cases = [
        (GraphKind::Prefill, 1, 128, 128, 0),         // B == 1 forbids nonzero packed_token_capacity
        (GraphKind::TerminalPrefill, 1, 128, 128, 0), // B == 1 forbids nonzero packed_token_capacity
        (GraphKind::Prefill, 4, 128, 0, 0),           // B >= 2 requires explicit P
        (GraphKind::Prefill, 4, 128, 96, 0),          // P must be 64-aligned
        (GraphKind::Prefill, 4, 128, 32, 0),          // P < 64
        (GraphKind::Prefill, 4, 256, 128, 0),         // W > P
        (GraphKind::Prefill, 4, 64, 320, 0),          // P > B * W
        (GraphKind::Prefill, 4, 128, 512, 1),         // draft_tokens must be 0
        (GraphKind::ScoredPrefill, 4, 128, 512, 0),   // ScoredPrefill stays B == 1
    ];
    for (kind, batch, width, packed, drafts) in bad_cases {
        let mut value = manifest();
        value.graphs[0].kind = kind;
        value.graphs[0].batch_capacity = batch;
        value.graphs[0].token_capacity = width;
        value.graphs[0].packed_token_capacity = packed;
        value.graphs[0].draft_tokens = drafts;
        assert!(
            value.validate().is_err(),
            "expected invalid packed prefill ({kind:?}, B={batch}, W={width}, P={packed}, D={drafts}) to fail"
        );
    }
}

#[test]
fn output_readback_manifest_validation_checks_generic_bindings_drain_and_overlaps() {
    assert_eq!(GraphKind::try_from("diffusion_encode").unwrap(), GraphKind::DiffusionEncode);
    assert_eq!(GraphKind::try_from("diffusion_denoise").unwrap(), GraphKind::DiffusionDenoise);
    assert_eq!(GraphKind::try_from("diffusion_decode").unwrap(), GraphKind::DiffusionDecode);
    assert!(GraphKind::DiffusionEncode.is_diffusion());
    assert!(GraphKind::DiffusionDenoise.is_diffusion());
    assert!(GraphKind::DiffusionDecode.is_diffusion());
    assert!(!GraphKind::Decode.is_diffusion());
    assert!(!GraphKind::DiffusionEncode.pipelines());
    assert!(GraphKind::DiffusionDenoise.pipelines());
    assert!(!GraphKind::DiffusionDecode.pipelines());
    assert!(crate::model::contract::GraphOperation::try_from(GraphKind::DiffusionEncode).is_ok());
    assert!(crate::model::contract::GraphOperation::try_from(GraphKind::DiffusionDenoise).is_ok());
    assert!(crate::model::contract::GraphOperation::try_from(GraphKind::DiffusionDecode).is_ok());
    assert_eq!(checked_output_readback_bytes(1024, 2), Some(2048));
    assert_eq!(checked_output_readback_bytes(0, 2), None);
    assert_eq!(checked_output_readback_bytes(1024, 0), None);
    assert_eq!(checked_output_readback_bytes(usize::MAX, 2), None);

    let mut base = manifest();
    let payload_bytes = 2 * 64 * 64 * 3;
    let sidecar_bytes = 2 * 32 * 4;
    base.buffers.push(BufferDescriptor {
        name: "out_primary".into(),
        address: 0x10_0000,
        nbytes: payload_bytes,
        dtype: Dtype::Uint8,
        shape: vec![2, 64, 64, 3],
        strides: vec![64 * 64 * 3, 64 * 3, 3, 1],
    });
    base.buffers.push(BufferDescriptor {
        name: "out_sidecar".into(),
        address: 0x20_0000,
        nbytes: sidecar_bytes,
        dtype: Dtype::Float32,
        shape: vec![2, 32],
        strides: vec![32, 1],
    });
    let reserved = base.graphs[0].input_bindings[..2].to_vec();
    base.graphs = vec![
        GraphDescriptor {
            name: "encode_b2".into(),
            kind: GraphKind::DiffusionEncode,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 128,
            output_bindings: vec![],
            input_bindings: reserved.clone(),
            ..base.graphs[0].clone()
        },
        GraphDescriptor {
            name: "denoise_b2_t1024".into(),
            kind: GraphKind::DiffusionDenoise,
            handle: 2,
            batch_capacity: 2,
            token_capacity: 1024,
            output_bindings: vec![],
            input_bindings: reserved.clone(),
            ..base.graphs[0].clone()
        },
        GraphDescriptor {
            name: "decode_b2_t1024".into(),
            kind: GraphKind::DiffusionDecode,
            handle: 3,
            batch_capacity: 2,
            token_capacity: 1024,
            output_bindings: vec![
                OutputReadback {
                    buffer_name: "out_primary".into(),
                    rank_zero_only: true,
                },
                OutputReadback {
                    buffer_name: "out_sidecar".into(),
                    rank_zero_only: false,
                },
            ],
            input_bindings: reserved.clone(),
            ..base.graphs[0].clone()
        },
    ];
    base.validate().unwrap();
    assert!(base.graphs[1].can_pipeline());
    assert!(!base.graphs[2].can_pipeline());
    assert_eq!(base.max_output_readback_bytes(true).unwrap(), payload_bytes + sidecar_bytes);
    assert_eq!(base.max_output_readback_bytes(false).unwrap(), sidecar_bytes);

    // Non-decode graphs (including DiffusionDenoise) may declare output_bindings and lose pipelining structurally.
    let mut preview = base.clone();
    preview.graphs[1].output_bindings.push(OutputReadback {
        buffer_name: "out_sidecar".into(),
        rank_zero_only: true,
    });
    preview.validate().unwrap();
    assert!(!preview.graphs[1].can_pipeline());

    // DiffusionDecode requires at least one output binding.
    let mut bad = base.clone();
    bad.graphs[2].output_bindings.clear();
    assert!(bad.validate().is_err());

    // Duplicate or empty output bindings are rejected.
    let mut bad = base.clone();
    bad.graphs[2].output_bindings.push(OutputReadback {
        buffer_name: "out_primary".into(),
        rank_zero_only: true,
    });
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.graphs[2].output_bindings[0].buffer_name.clear();
    assert!(bad.validate().is_err());

    // Leading dimension of any output binding must equal graph.batch_capacity.
    let mut bad = base.clone();
    bad.buffers.push(BufferDescriptor {
        name: "out_wrong_batch".into(),
        address: 0x30_0000,
        nbytes: 64 * 64 * 3,
        dtype: Dtype::Uint8,
        shape: vec![1, 64, 64, 3],
        strides: vec![64 * 64 * 3, 64 * 3, 3, 1],
    });
    bad.graphs[2].output_bindings = vec![OutputReadback {
        buffer_name: "out_wrong_batch".into(),
        rank_zero_only: true,
    }];
    assert!(bad.validate().is_err());

    // Reserved transport buffers cannot be bound as output readbacks.
    let mut bad = base.clone();
    bad.graphs[2].output_bindings = vec![OutputReadback {
        buffer_name: "completion_records".into(),
        rank_zero_only: true,
    }];
    assert!(bad.validate().is_err());

    // Host input bindings cannot reference an output readback buffer.
    let mut bad = base.clone();
    bad.input_frame_bytes = 64 + payload_bytes;
    bad.graphs[0].input_bindings.push(InputBinding {
        buffer_name: "out_primary".into(),
        host_offset: 64,
        nbytes: payload_bytes,
    });
    assert!(bad.validate().is_err());

    // Tuning outputs cannot overlap an output readback buffer.
    let mut bad = base.clone();
    bad.buffers.push(BufferDescriptor {
        name: "tune_status".into(),
        address: 0x40_0000,
        nbytes: 4,
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
    });
    bad.tuning_graphs.push(TuningGraphDescriptor {
        name: "tuner".into(),
        handle: 0x50_0000,
        outputs: vec!["out_primary".into()],
        status_buffer: "tune_status".into(),
    });
    assert!(bad.validate().is_err());

    // Parallel wire layout distinguishes output_bindings names and rank_zero_only flags.
    let layout_base = parallel::wire::layout(&base);
    let mut changed_flag = base.clone();
    changed_flag.graphs[2].output_bindings[0].rank_zero_only = false;
    assert_ne!(layout_base, parallel::wire::layout(&changed_flag));
    let mut changed_buf = base.clone();
    changed_buf.graphs[2].output_bindings[0].buffer_name = "out_other".into();
    assert_ne!(layout_base, parallel::wire::layout(&changed_buf));

    // Bindings copied on every rank are distinct from those only rank zero copies.
    assert_eq!(
        base.graphs[2]
            .all_rank_output_bindings()
            .map(|binding| binding.buffer_name.as_str())
            .collect::<Vec<_>>(),
        ["out_sidecar"]
    );
}

#[test]
fn mixed_graph_sampling_rows_and_grammar_delivery_validation_cover_decode_only_cohorts() {
    let mut base = manifest();
    let req_cap = base.request_capacity();
    let commit_cap = base.completion_token_capacity;
    let mask_words = 4;

    // Mixed(B=4, W=6, prefill=64): decode-only cohorts need B * W = 24 sampling rows,
    // not 1 + (B - 1) * W = 19.
    let mut mixed = base.graphs[0].clone();
    mixed.name = "mixed_b4_w6_p64".into();
    mixed.handle = 0x7777;
    mixed.kind = GraphKind::Mixed;
    mixed.batch_capacity = 4;
    mixed.token_capacity = 6;
    mixed.draft_tokens = 0;
    mixed.prefill_capacity = 64;
    mixed.packed_token_capacity = 0;
    mixed.grammar_delivery = true;
    assert_eq!(mixed.sampling_rows(), 24);

    base.buffers.push(BufferDescriptor {
        name: "prefill_row".into(),
        address: 0x30_0000,
        nbytes: 4,
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
    });
    let prefill_row_offset = base.input_frame_bytes;
    mixed.input_bindings.push(InputBinding {
        buffer_name: "prefill_row".into(),
        host_offset: prefill_row_offset,
        nbytes: 4,
    });
    base.input_frame_bytes = prefill_row_offset + 8;
    base.graphs.push(mixed);

    let attach_grammar = |m: &mut ExecutionManifest, max_packed_rows: usize| {
        let controller = crate::grammar_delivery::Controller::new_for_test(
            crate::grammar_delivery::Descriptor {
                mailbox_buffer: "grammar_proposal_mailbox".into(),
                row_mask_index_buffer: "grammar_row_mask_index".into(),
                masks_buffer: "grammar_masks".into(),
                ready_event: "grammar_ready".into(),
                max_packed_rows,
                mask_words,
                commit_token_capacity: commit_cap,
                readiness_interval: None,
            },
            req_cap,
            commit_cap,
        )
        .unwrap();
        m.grammar_delivery = Some(crate::grammar_delivery::Binding {
            controller,
            event: 0x1234,
        });
        let mb_words = crate::grammar_delivery::mailbox_words(req_cap, commit_cap).unwrap();
        m.buffers.push(BufferDescriptor {
            name: "grammar_proposal_mailbox".into(),
            address: 0x40_0000,
            nbytes: mb_words * 8,
            dtype: Dtype::Int64,
            shape: vec![mb_words],
            strides: vec![1],
        });
        m.buffers.push(BufferDescriptor {
            name: "grammar_row_mask_index".into(),
            address: 0x50_0000,
            nbytes: max_packed_rows * 4,
            dtype: Dtype::Int32,
            shape: vec![max_packed_rows],
            strides: vec![1],
        });
        m.buffers.push(BufferDescriptor {
            name: "grammar_masks".into(),
            address: 0x60_0000,
            nbytes: max_packed_rows * mask_words * 4,
            dtype: Dtype::Int32,
            shape: vec![max_packed_rows, mask_words],
            strides: vec![mask_words, 1],
        });
    };

    // max_packed_rows = 19 (1 + 3 * 6) must be rejected.
    let mut undersized = base.clone();
    attach_grammar(&mut undersized, 19);
    let err = undersized
        .validate()
        .expect_err("Mixed grammar_delivery graph must reject max_packed_rows < B * W")
        .to_string();
    assert!(err.contains("24"), "unexpected error: {err}");

    // max_packed_rows = 24 (4 * 6) is accepted.
    let mut sized = base;
    attach_grammar(&mut sized, 24);
    sized.validate().unwrap();
}

#[test]
fn grammar_delivery_manifest_rejects_overlapping_engram_readiness_interval() {
    use crate::engram::{Binding, Index, Plane, Shared, Table};

    let make_manifest = |readiness_intervals: usize, grammar_interval: usize| {
        let mut m = manifest();
        let req_cap = m.request_capacity();
        let commit_cap = m.completion_token_capacity;
        let max_packed_rows = 8;
        let mask_words = 4;
        let shared = Shared::layout_fixture(
            Index {
                tables: vec![Table {
                    layer: 1,
                    planes: crate::engram::Planes::two(
                        Plane::single(0, 0, 25600, 256),
                        Plane::single(0, 0, 800, 8),
                    ),
                    partition: None,
                    heads: 24,
                    per_rank: false,
                    weights: "weights".into(),
                    scales: Some("scales".into()),
                    hashes: "hashes".into(),
                    event: "ready".into(),
                    request: Some("requests".into()),
                    prefetch: None,
                }],
            },
            1,
        );
        m.engram = Some(Binding {
            shared,
            rank: 0,
            events: vec![0x5555],
        });
        let controller = crate::grammar_delivery::Controller::new_for_test(
            crate::grammar_delivery::Descriptor {
                mailbox_buffer: "grammar_proposal_mailbox".into(),
                row_mask_index_buffer: "grammar_row_mask_index".into(),
                masks_buffer: "grammar_masks".into(),
                ready_event: "grammar_ready".into(),
                max_packed_rows,
                mask_words,
                commit_token_capacity: commit_cap,
                readiness_interval: Some(grammar_interval),
            },
            req_cap,
            commit_cap,
        )
        .unwrap();
        m.grammar_delivery = Some(crate::grammar_delivery::Binding {
            controller,
            event: 0x1234,
        });
        let mb_words = crate::grammar_delivery::mailbox_words(req_cap, commit_cap).unwrap();
        m.buffers.push(BufferDescriptor {
            name: "grammar_proposal_mailbox".into(),
            address: 0x40_0000,
            nbytes: mb_words * 8,
            dtype: Dtype::Int64,
            shape: vec![mb_words],
            strides: vec![1],
        });
        m.buffers.push(BufferDescriptor {
            name: "grammar_row_mask_index".into(),
            address: 0x50_0000,
            nbytes: max_packed_rows * 4,
            dtype: Dtype::Int32,
            shape: vec![max_packed_rows],
            strides: vec![1],
        });
        m.buffers.push(BufferDescriptor {
            name: "grammar_masks".into(),
            address: 0x60_0000,
            nbytes: max_packed_rows * mask_words * 4,
            dtype: Dtype::Int32,
            shape: vec![max_packed_rows, mask_words],
            strides: vec![mask_words, 1],
        });
        let cols = readiness_intervals * 3;
        m.buffers.push(BufferDescriptor {
            name: "readiness_timestamps".into(),
            address: 0x70_0000,
            nbytes: 2 * cols * 8,
            dtype: Dtype::Int64,
            shape: vec![2, cols],
            strides: vec![cols, 1],
        });
        m
    };

    // Overlapping interval 0 (engram uses interval 0) must be rejected.
    let err = make_manifest(2, 0)
        .validate()
        .expect_err("grammar readiness_interval overlapping engram must fail")
        .to_string();
    assert!(err.contains("engram"), "unexpected error: {err}");

    // Extra unused intervals beyond engram + grammar must be rejected.
    assert!(make_manifest(3, 1).validate().is_err());

    // Interval 1 with 2 total intervals (1 engram + 1 grammar) is accepted.
    make_manifest(2, 1).validate().unwrap();
}

#[test]
fn video_outputs_require_rank_zero_output_binding_and_bypass_host_readback_budget() {
    use crate::model::contract::{GraphContract, GraphOperation, OutputBinding, OutputKind};

    let width = 64usize;
    let height = 32usize;
    let nv12_h = height * 3 / 2;
    let frames = 8usize;
    let video_bytes = frames * nv12_h * width;
    let audio_samples = 8_000usize;
    let audio_bytes = 2 * audio_samples * 4;

    let mut base = manifest();
    base.buffers.push(BufferDescriptor {
        name: "video_nv12".into(),
        address: 0x30_0000,
        nbytes: video_bytes,
        dtype: Dtype::Uint8,
        shape: vec![1, frames, nv12_h, width],
        strides: vec![video_bytes, nv12_h * width, width, 1],
    });
    base.buffers.push(BufferDescriptor {
        name: "audio_pcm".into(),
        address: 0x40_0000,
        nbytes: audio_bytes,
        dtype: Dtype::Float32,
        shape: vec![1, 2, audio_samples],
        strides: vec![2 * audio_samples, audio_samples, 1],
    });
    base.graphs.push(GraphDescriptor {
        name: "decode_video".into(),
        kind: GraphKind::DiffusionDecode,
        sampling_mode: SamplingMode::General,
        handle: 0x104,
        batch_capacity: 1,
        token_capacity: 64,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        confidence_width: 0,
        draft_tokens: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![
            InputBinding {
                buffer_name: "frame_index".into(),
                host_offset: 0,
                nbytes: 4,
            },
            InputBinding {
                buffer_name: "submission_sequence".into(),
                host_offset: 8,
                nbytes: 8,
            },
        ],
        tuned_bindings: vec![],
        output_bindings: vec![
            OutputReadback {
                buffer_name: "video_nv12".into(),
                rank_zero_only: true,
            },
            OutputReadback {
                buffer_name: "audio_pcm".into(),
                rank_zero_only: true,
            },
        ],
        grammar_delivery: false,
    });

    let mut contract = crate::model::testing::metadata();
    contract.graphs.push(GraphContract {
        graph: "decode_video".into(),
        kind: GraphOperation::DiffusionDecode,
        inputs: vec![],
        state: vec![],
        state_rows_per_request: 1,
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        tuned_bindings: vec![],
        outputs: vec![
            OutputBinding {
                buffer: "video_nv12".into(),
                kind: OutputKind::VideoNv12U8,
                rate_hz: 24,
                default_variant: true,
            },
            OutputBinding {
                buffer: "audio_pcm".into(),
                kind: OutputKind::AudioPcmF32,
                rate_hz: 24_000,
                default_variant: false,
            },
        ],
    });

    // Valid rank_zero_only binding binds cleanly and excludes NV12 bytes from pinned readback.
    let mut valid = base.clone();
    valid.bind_video_outputs(&contract).unwrap();
    valid.validate().unwrap();
    assert_eq!(valid.video_outputs.len(), 1);
    assert_eq!(valid.max_output_readback_bytes(true).unwrap(), audio_bytes);
    assert_eq!(valid.max_output_readback_bytes(false).unwrap(), 0);

    // rank_zero_only = false must be rejected by both bind_video_outputs and validate().
    let mut not_rank_zero = base.clone();
    not_rank_zero.graphs.last_mut().unwrap().output_bindings[0].rank_zero_only = false;
    assert!(not_rank_zero.bind_video_outputs(&contract).is_err());

    let mut tampered = valid.clone();
    tampered.graphs.last_mut().unwrap().output_bindings[0].rank_zero_only = false;
    assert!(tampered.validate().is_err());

    // Missing output_bindings entry must be rejected by both bind_video_outputs and validate().
    let mut missing = base.clone();
    missing.graphs.last_mut().unwrap().output_bindings.remove(0);
    assert!(missing.bind_video_outputs(&contract).is_err());

    let mut tampered_missing = valid.clone();
    tampered_missing.graphs.last_mut().unwrap().output_bindings.remove(0);
    assert!(tampered_missing.validate().is_err());

    // batch_capacity != 1 must be rejected by both bind_video_outputs and validate().
    let mut batched = base.clone();
    batched.graphs.last_mut().unwrap().batch_capacity = 2;
    if let Some(buf) = batched.buffers.iter_mut().find(|b| b.name == "video_nv12") {
        buf.shape[0] = 2;
        buf.nbytes *= 2;
    }
    if let Some(buf) = batched.buffers.iter_mut().find(|b| b.name == "audio_pcm") {
        buf.shape[0] = 2;
        buf.nbytes *= 2;
    }
    assert!(batched.bind_video_outputs(&contract).is_err());

    let mut tampered_batch = valid.clone();
    tampered_batch.graphs.last_mut().unwrap().batch_capacity = 2;
    if let Some(buf) = tampered_batch.buffers.iter_mut().find(|b| b.name == "video_nv12") {
        buf.shape[0] = 2;
        buf.nbytes *= 2;
    }
    if let Some(buf) = tampered_batch.buffers.iter_mut().find(|b| b.name == "audio_pcm") {
        buf.shape[0] = 2;
        buf.nbytes *= 2;
    }
    assert!(tampered_batch.validate().is_err());
}

#[test]
fn decode_records_scopes_nonzero_reserved_to_active_audio_lanes_and_validates_sample_bounds() {
    let encode = |rows: &[CompletionRecord]| -> Vec<u8> {
        rows.iter()
            .flat_map(|row| row.fields())
            .flat_map(i64::to_le_bytes)
            .collect()
    };
    let make_row = |status: i64, reserved: i64| CompletionRecord {
        generation: if status == 0 { 0 } else { 1 },
        submission_sequence: if status == 0 { 0 } else { 9 },
        consumed_tokens: if status == 0 { 0 } else { 4 },
        generated_tokens: if status == 0 { 0 } else { 1 },
        token_id: if matches!(status, 1 | 2) { 5 } else { -1 },
        status,
        error_code: if status == 3 { 2 } else { 0 },
        reserved,
        vector: Some(TokenVector {
            emitted_count: if matches!(status, 1 | 2) { 1 } else { 0 },
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: {
                let mut t = vec![-1; 16];
                if matches!(status, 1 | 2) {
                    t[0] = 5;
                }
                t
            },
        }),
    };

    // Non-audio decode_records strictly requires reserved == 0 even on active status 1/2 lanes.
    let active_nonzero = vec![make_row(1, 32), make_row(0, 0)];
    assert!(
        transport::decode_records(&encode(&active_nonzero), Fence(9), 2, VECTOR_RECORD_FIELDS)
            .is_err()
    );

    // Audio-enabled decoding allows non-negative reserved on status 1 and 2, rejects negative,
    // and still strictly requires reserved == 0 on inactive (0) and error (3) lanes.
    let decoded = transport::decode_records_with_options(
        &encode(&active_nonzero),
        Fence(9),
        2,
        VECTOR_RECORD_FIELDS,
        true,
    )
    .unwrap();
    assert_eq!(decoded[0].reserved, 32);
    assert_eq!(decoded[0].validate_audio_output_samples(64).unwrap(), 32);
    assert!(
        decoded[0].validate_audio_output_samples(31).is_err(),
        "validate_audio_output_samples must enforce max_samples"
    );

    let finished_nonzero = vec![make_row(2, 16), make_row(0, 0)];
    assert!(
        transport::decode_records_with_options(
            &encode(&finished_nonzero),
            Fence(9),
            2,
            VECTOR_RECORD_FIELDS,
            true,
        )
        .is_ok()
    );

    let negative = vec![make_row(1, -1), make_row(0, 0)];
    assert!(
        transport::decode_records_with_options(
            &encode(&negative),
            Fence(9),
            2,
            VECTOR_RECORD_FIELDS,
            true,
        )
        .is_err()
    );

    let inactive_nonzero = vec![make_row(0, 1), make_row(0, 0)];
    assert!(
        transport::decode_records_with_options(
            &encode(&inactive_nonzero),
            Fence(9),
            2,
            VECTOR_RECORD_FIELDS,
            true,
        )
        .is_err()
    );

    let error_nonzero = vec![make_row(3, 1), make_row(0, 0)];
    assert!(
        transport::decode_records_with_options(
            &encode(&error_nonzero),
            Fence(9),
            2,
            VECTOR_RECORD_FIELDS,
            true,
        )
        .is_err()
    );

    // validate_audio_output_samples boundary checks.
    assert_eq!(make_row(1, 0).validate_audio_output_samples(64).unwrap(), 0);
    assert_eq!(make_row(1, 64).validate_audio_output_samples(64).unwrap(), 64);
    assert!(make_row(1, 65).validate_audio_output_samples(64).is_err());
    assert!(make_row(1, -1).validate_audio_output_samples(64).is_err());
}

#[test]
fn bind_audio_outputs_scopes_allows_audio_output_samples_strictly_to_ar_audio_graphs() {
    use crate::model::contract::{GraphContract, GraphOperation, OutputBinding, OutputKind};

    let mut m = manifest();
    // Graph 0: non-diffusion decode with AUDIO_PCM_F32 output binding.
    m.graphs[0].name = "ar_audio_decode".into();
    m.graphs[0].kind = GraphKind::Decode;
    m.graphs[0].output_bindings = vec![OutputReadback {
        buffer_name: "ar_audio".into(),
        rank_zero_only: true,
    }];
    // Graph 1: non-diffusion decode with non-audio ImageRgbU8 bulk output binding.
    let mut non_audio_ar = m.graphs[0].clone();
    non_audio_ar.name = "ar_image_decode".into();
    non_audio_ar.output_bindings = vec![OutputReadback {
        buffer_name: "ar_rgb".into(),
        rank_zero_only: true,
    }];
    // Graph 2: diffusion decode with AUDIO_PCM_F32 output binding.
    let mut diffusion_audio = m.graphs[0].clone();
    diffusion_audio.name = "diff_audio_decode".into();
    diffusion_audio.kind = GraphKind::DiffusionDecode;
    diffusion_audio.output_bindings = vec![OutputReadback {
        buffer_name: "diff_audio".into(),
        rank_zero_only: true,
    }];
    // Graph 3: non-diffusion decode co-declaring VIDEO_NV12_U8 + AUDIO_PCM_F32.
    let mut av_ar = m.graphs[0].clone();
    av_ar.name = "ar_video_audio_decode".into();
    av_ar.output_bindings = vec![
        OutputReadback {
            buffer_name: "ar_video".into(),
            rank_zero_only: true,
        },
        OutputReadback {
            buffer_name: "ar_co_audio".into(),
            rank_zero_only: true,
        },
    ];
    m.graphs = vec![m.graphs[0].clone(), non_audio_ar, diffusion_audio, av_ar];

    let mut contract = crate::model::testing::metadata();
    let mk_graph = |name: &str, kind: GraphOperation, outputs: Vec<OutputBinding>| GraphContract {
        graph: name.into(),
        kind,
        inputs: vec![],
        state: vec![],
        state_rows_per_request: 1,
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        tuned_bindings: vec![],
        outputs,
    };
    contract.graphs = vec![
        mk_graph(
            "ar_audio_decode",
            GraphOperation::Decode,
            vec![OutputBinding {
                buffer: "ar_audio".into(),
                kind: OutputKind::AudioPcmF32,
                rate_hz: 24_000,
                default_variant: true,
            }],
        ),
        mk_graph(
            "ar_image_decode",
            GraphOperation::Decode,
            vec![OutputBinding {
                buffer: "ar_rgb".into(),
                kind: OutputKind::ImageRgbU8,
                rate_hz: 0,
                default_variant: false,
            }],
        ),
        mk_graph(
            "diff_audio_decode",
            GraphOperation::DiffusionDecode,
            vec![OutputBinding {
                buffer: "diff_audio".into(),
                kind: OutputKind::AudioPcmF32,
                rate_hz: 24_000,
                default_variant: false,
            }],
        ),
        mk_graph(
            "ar_video_audio_decode",
            GraphOperation::Decode,
            vec![
                OutputBinding {
                    buffer: "ar_video".into(),
                    kind: OutputKind::VideoNv12U8,
                    rate_hz: 24,
                    default_variant: false,
                },
                OutputBinding {
                    buffer: "ar_co_audio".into(),
                    kind: OutputKind::AudioPcmF32,
                    rate_hz: 24_000,
                    default_variant: false,
                },
            ],
        ),
    ];

    m.bind_audio_outputs(&contract);
    assert!(m.allows_audio_output_samples(0));
    assert!(!m.allows_audio_output_samples(1));
    assert!(!m.allows_audio_output_samples(2));
    assert!(!m.allows_audio_output_samples(3));
    assert!(!m.allows_audio_output_samples(99));

    // Manifest validation rejects out-of-range, duplicate, diffusion, or unbound audio_output_graphs.
    let mut base = manifest();
    let mut oob = base.clone();
    oob.audio_output_graphs = vec![99];
    assert!(oob.validate().is_err());

    let mut no_bindings = base.clone();
    no_bindings.audio_output_graphs = vec![0];
    assert!(no_bindings.validate().is_err());

    let audio_buf = BufferDescriptor {
        name: "audio_out".into(),
        address: 0x900000,
        nbytes: 4 * 16 * 4,
        dtype: Dtype::Float32,
        shape: vec![4, 1, 16],
        strides: vec![16, 16, 1],
    };
    base.buffers.push(audio_buf);
    base.graphs[0].output_bindings = vec![OutputReadback {
        buffer_name: "audio_out".into(),
        rank_zero_only: true,
    }];
    let mut valid_audio = base.clone();
    valid_audio.audio_output_graphs = vec![0];
    valid_audio.validate().unwrap();

    let mut dup = base.clone();
    dup.audio_output_graphs = vec![0, 0];
    assert!(dup.validate().is_err());

    let mut diffusion = base;
    diffusion.graphs[0].kind = GraphKind::DiffusionDecode;
    diffusion.graphs[0].batch_capacity = 1;
    diffusion.graphs[0].token_capacity = 1;
    diffusion.buffers.last_mut().unwrap().shape = vec![1, 1, 16];
    diffusion.buffers.last_mut().unwrap().nbytes = 16 * 4;
    diffusion.audio_output_graphs = vec![0];
    assert!(diffusion.validate().is_err());
}
