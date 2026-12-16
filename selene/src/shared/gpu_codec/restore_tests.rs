// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::shared::codec::{Field, kv_page_split_shuffle};
use Encoding::*;

/// Build a GKV1 packet with raw chunks and run-length encoded padding. Use the
/// native forward layout, independent of the CPU decoder's source offsets.
fn packet(fields: &[(Encoding, usize)]) -> (GpuPlan, Vec<u8>, Vec<u8>) {
    let mut raw = Vec::new();
    let mut transformed = Vec::new();
    let mut layout = Vec::new();
    let mut tmp = [0u8; PAGE_SCALE_TMP];
    for &(encoding, length) in fields {
        let offset = raw.len();
        layout.push(Field {
            offset,
            length,
            encoding,
        });
        if encoding == Float32Matrix128 {
            // All-zero matrices have zero predictor widths and no low bits.
            raw.resize(offset + length, 0);
            transformed.resize(raw.len(), 0);
            continue;
        }
        raw.extend((offset..offset + length).map(|i| (i ^ (i >> 9) ^ (i >> 16)) as u8));
        let data = &raw[offset..];
        match encoding {
            Bytes => transformed.extend_from_slice(data),
            Bfloat16 | Convolution20 | Convolution32 => {
                transformed.extend(data.iter().step_by(2));
                transformed.extend(data[1..].iter().step_by(2));
            }
            _ => {
                let spec = encoding.page_spec().unwrap();
                transformed.resize(raw.len(), 0);
                // SAFETY: disjoint equal-length buffers, whole blocks, and scratch
                // for the largest multi-byte scale plane in one block.
                assert_eq!(length % spec.block, 0);
                let rc = unsafe {
                    kv_page_split_shuffle(
                        transformed[offset..].as_mut_ptr(),
                        data.as_ptr(),
                        length,
                        spec.kind,
                        false,
                        tmp.as_mut_ptr(),
                    )
                };
                assert_eq!(rc, 0);
            }
        }
    }
    raw.resize(raw.len() + 4096, 0);
    transformed.resize(raw.len(), 0);
    let plan = GpuPlan::from_plan(&Plan::new(raw.len(), &layout).unwrap()).unwrap();
    let mut lanes = vec![0; plan.num_mats() * MATRIX_ELEMS];
    for op in plan.coalesce() {
        assert_eq!(op.ans_offset, lanes.len());
        lanes.extend_from_slice(&transformed[op.trans_offset..op.trans_offset + op.length]);
    }
    let mut packet = Vec::new();
    for word in [
        MAGIC,
        VERSION,
        raw.len() as u32,
        plan.num_chunks() as u32,
        plan.num_mats() as u32,
        0,
    ] {
        packet.extend(word.to_le_bytes());
    }
    packet.resize(plan.metadata_bytes(), 0);
    for (i, (&offset, &size)) in plan
        .chunk_offsets()
        .iter()
        .zip(plan.chunk_sizes())
        .enumerate()
    {
        let chunk = &lanes[offset..offset + size];
        let entry = if size > 2 && chunk.iter().all(|&b| b == 0) {
            packet.extend([1, 0]);
            2
        } else {
            packet.extend_from_slice(chunk);
            RAW_FLAG | size as u32
        };
        let pos = HEADER_BYTES + 4 * i;
        packet[pos..pos + 4].copy_from_slice(&entry.to_le_bytes());
    }
    assert!(packet.len() < raw.len());
    (plan, packet, raw)
}

#[test]
fn mixed_page_restore_stages_only_shuffled_fields() {
    // Separated fields share lanes. The matrices and direct fields leave holes
    // in the output that must not appear in the packed shuffle scratch.
    let (plan, packet, raw) = packet(&[
        (Bytes, 4096),
        (Latent576, 2 * 73_728),
        (Bfloat16, 8192),
        (WindowFp4, 33_792),
        (Latent528, 2 * 135_168),
        (Float32Matrix128, 2 * MATRIX_BYTES),
        (Convolution20, 640),
        (LatentFp4, 18_432),
        (Index132, 2 * 8448),
        (Fp8Page512, 2 * 32_768),
        (Convolution32, 512),
        (Latent576, 73_728),
    ]);
    let shuffled = 8192 + 2 * 135_168 + 640 + 2 * 8448 + 512;
    let stored = crc32_par(&packet, None);
    let original = crc32_par(&raw, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for workers in [None, Some(&pool)] {
        CPU_DECODE_SCRATCH.with(|cell| drop(cell.take()));
        let chunks = [&packet[..7], &packet[7..65537], &packet[65537..]];
        let mut out = vec![0xa5; raw.len()];
        plan.decode_checked_cpu(&chunks, &mut out, stored, original, workers)
            .unwrap();
        assert!(out == raw);
        let staged = CPU_DECODE_SCRATCH.with(|cell| cell.borrow().trans_buf.capacity());
        assert_eq!(staged, shuffled, "only shuffled fields need staging");

        for (sc, oc, cause) in [
            (stored ^ 1, original, Checksum::Stored),
            (stored, original ^ 1, Checksum::Original),
        ] {
            out.fill(0xa5);
            let err = plan
                .decode_checked_cpu(&chunks, &mut out, sc, oc, workers)
                .unwrap_err();
            assert_eq!(
                err.get_ref().unwrap().downcast_ref::<Checksum>(),
                Some(&cause)
            );
            if cause == Checksum::Stored {
                assert!(out.iter().all(|&b| b == 0xa5));
            }
        }
    }
}

#[test]
fn direct_restore_needs_no_transform_scratch() {
    let (plan, packet, raw) = packet(&[(Bytes, 96 << 10), (LatentFp4, 4 * 18_432)]);
    let mut out = vec![0xa5; raw.len()];
    CPU_DECODE_SCRATCH.with(|cell| drop(cell.take()));
    plan.decode_checked_cpu(
        &[&packet],
        &mut out,
        crc32_par(&packet, None),
        crc32_par(&raw, None),
        None,
    )
    .unwrap();
    assert!(out == raw);
    CPU_DECODE_SCRATCH.with(|cell| assert_eq!(cell.borrow().trans_buf.capacity(), 0));
}

#[test]
#[ignore = "CPU GKV1 decode microbenchmark; run in release mode with --nocapture"]
fn bench_gkv_rehydrate() {
    use std::time::Instant;

    // Synthetic, non-matrix shares below and above the scratch retention limit.
    // The BF16-only case controls for work that cannot bypass the gather.
    for (case, fields, iterations) in [
        (
            "direct",
            &[(Bytes, 96 << 10), (LatentFp4, 4 * 18_432)][..],
            256,
        ),
        ("split", &[(WindowFp4, 96 * 33_792), (Bfloat16, 8192)], 16),
        ("shuffle", &[(Bfloat16, 3 << 20)][..], 16),
    ] {
        let (plan, packet, raw) = packet(fields);
        let stored = crc32_par(&packet, None);
        let original = crc32_par(&raw, None);
        let mut out = vec![0xa5; raw.len()];
        CPU_DECODE_SCRATCH.with(|cell| drop(cell.take()));
        let decode = |out: &mut [u8]| {
            plan.decode_checked_cpu(&[&packet], out, stored, original, None)
                .unwrap();
        };
        decode(&mut out);
        assert!(out == raw);
        let retained = CPU_DECODE_SCRATCH.with(|cell| cell.borrow().trans_buf.capacity());
        let start = Instant::now();
        for _ in 0..iterations {
            decode(&mut out);
        }
        let ns = start.elapsed().as_nanos();
        assert!(out == raw);
        println!(
            "case={case} plan={} bytes={} stored_crc={stored} original_crc={original} \
             retained_transform_bytes={retained} iterations={iterations} ns={ns}",
            plan.id(),
            raw.len(),
        );
    }
}
