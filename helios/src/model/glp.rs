/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLP (GGUF Layer Projection) control-vector reader.
//!
//! A GLP file is a GGUF v3 container with a `glp.*` metadata namespace and
//! `direction.N` F32 tensors. The operation is **projective**:
//! `h <- h - alpha * (h . d_hat) d_hat`, NOT llama.cpp's additive `h <- h + v`.
//! The two are not interchangeable — a projective direction loaded into an
//! additive consumer raises no error and produces wrong output, so the
//! operation travels with the data in `glp.mode` and an unrecognised mode
//! is fatal.
//!
//! Spec: https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md
//!
//! This module reads the container and enforces the spec's fail-closed
//! gates at load. The apply site is the graph execution boundary — the
//! steering is applied to the hidden-state tensors between graph launches,
//! not inside the CUDA graphs themselves.

use std::collections::BTreeMap;
use std::io::{self, Read};

/// A parsed GLP file: the metadata and the per-layer directions.
#[derive(Debug, Clone)]
pub struct GlpFile {
    pub meta: BTreeMap<String, String>,
    pub directions: BTreeMap<usize, Vec<f32>>,
}

/// Read a GLP GGUF file from a byte slice.
///
/// Enforces the spec's fail-closed gates at load:
/// - `glp.mode` must be `"project"` (absent means add per spec — an additive
///   file in a projective consumer fails silently, so it is fatal here)
/// - `direction.0` is rejected (unshippable per the GLP spec)
/// - `glp.layer_ids_zero_based` must agree with the tensor names
/// - `glp.content_sha256` is verified over the concatenated direction
///   tensors in layer order (when present)
///
/// Returns an error for any gate failure. The caller must not ignore the
/// error: a failed gate means the file is wrong for this consumer.
pub fn read_glp(data: &[u8]) -> io::Result<GlpFile> {
    if data.len() < 24 || &data[0..4] != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
    }
    let n_tensors = u64::from_le_bytes(data[8..16].try_into().unwrap());
    let n_kv = u64::from_le_bytes(data[16..24].try_into().unwrap());
    let mut pos = 24;
    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let klen = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let key = String::from_utf8_lossy(&data[pos..pos + klen as usize]).into_owned();
        pos += klen as usize;
        let vtype = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        match vtype {
            8 => {
                let slen = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                pos += 8;
                let val = String::from_utf8_lossy(&data[pos..pos + slen as usize]).into_owned();
                pos += slen as usize;
                meta.insert(key, val);
            }
            4 | 5 => {
                let val = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                meta.insert(key, val.to_string());
            }
            6 => {
                let val = f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                meta.insert(key, val.to_string());
            }
            7 => {
                let val = data[pos];
                pos += 1;
                meta.insert(key, val.to_string());
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData,
                format!("unsupported kv type {} for {}", vtype, key))),
        }
    }
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let nlen = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let name = String::from_utf8_lossy(&data[pos..pos + nlen as usize]).into_owned();
        pos += nlen as usize;
        let ndim = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let mut dims = Vec::new();
        for _ in 0..ndim {
            dims.push(u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }
        let dtype = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let offset = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;
        infos.push((name, dtype, dims, offset));
    }
    let data_start = (pos + 31) & !31; // tensors aligned to 32 bytes
    let mut tensors = BTreeMap::new();
    for (name, dtype, dims, offset) in infos {
        let n: usize = dims.iter().product::<u64>() as usize;
        if dtype != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                format!("{}: expected fp32, got dtype {}", name, dtype)));
        }
        let start = data_start + offset as usize;
        let end = start + n * 4;
        if end > data.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                format!("{}: tensor data out of bounds", name)));
        }
        let values: Vec<f32> = data[start..end]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        tensors.insert(name, values);
    }

    // Fail-closed gates
    if meta.get("glp.mode").map(|s| s.as_str()) != Some("project") {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("glp.mode={:?}: this is a projective consumer; an additive control vector is silently wrong here",
                meta.get("glp.mode"))));
    }
    let spec_version: u32 = meta.get("glp.spec_version")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let hook = meta.get("glp.hook_point").map(|s| s.as_str());
    if hook != Some("hc_fold_pre_engram") {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("glp.hook_point={:?}: this runtime implements only hc_fold_pre_engram (the DeepSeek V4.1 fold site); residual_stream_post_layer and other sites are not supported by this graph execution pipeline",
                hook)));
    }
    if spec_version < 3 {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("glp.hook_point=hc_fold_pre_engram requires spec_version >= 3, got {}",
                spec_version)));
    }
    let rank: u32 = meta.get("glp.rank")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    if rank != 1 {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("glp.rank={} needs a rank-k reader", rank)));
    }

    let mut directions = BTreeMap::new();
    for (name, values) in tensors {
        if let Some(rest) = name.strip_prefix("direction.") {
            let idx: usize = rest.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData,
                    format!("{}: direction.N must be a layer index", name))
            })?;
            if idx == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData,
                    "direction.0 is unshippable per the GLP spec"));
            }
            directions.insert(idx, values);
        }
    }
    if directions.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            "no direction.N tensors found"));
    }
    let widths: std::collections::BTreeSet<usize> = directions.values().map(|v| v.len()).collect();
    if widths.len() != 1 {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("inconsistent direction widths: {:?}", widths)));
    }

    // layer-id cross-check
    if let Some(declared) = meta.get("glp.layer_ids_zero_based") {
        let want: Vec<usize> = declared.split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let have: Vec<usize> = directions.keys().copied().collect();
        if want != have {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                format!("glp.layer_ids_zero_based declares {:?} but tensors resolve to {:?}",
                    want, have)));
        }
    }

    // content_sha256 gate — use the sha2 crate (now a required dependency).
    if let Some(sha) = meta.get("glp.content_sha256") {
        use sha2::{Sha256, Digest};
        let mut hasher = Sha256::new();
        for (_, values) in &directions {
            for v in values {
                hasher.update(&v.to_le_bytes());
            }
        }
        let computed = format!("{:x}", hasher.finalize());
        if computed != *sha {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                format!("content_sha256 mismatch: computed {} vs declared {}", computed, sha)));
        }
    }

    Ok(GlpFile { meta, directions })
}

/// The fold-site semantics for the DeepSeek V4.1 family.
///
/// The V4.1 decoder layer returns its raw FFN output and defers the
/// hyper-connection fold to the next layer's fused post/pre call. The fold
/// computes `mhc_post_tilelang(ffn_out, residual, post_mix, res_mix)` and
/// the single stream is `folded.mean(dim=1)`.
///
/// Direction indexing: layer i's start-fold folds layer i-1's FFN write,
/// so it applies `direction[i-1]`; the post-loop fold applies `direction[39]`.
/// Coverage is L1-39 (direction.0 is unshippable per the GLP spec).
pub fn fold_site_layer_for_direction(direction_idx: usize, total_layers: usize) -> usize {
    if direction_idx == 0 {
        return 0; // unshippable
    }
    if direction_idx < total_layers - 1 {
        direction_idx + 1 // start-fold of layer i+1 folds layer i's FFN write
    } else {
        total_layers - 1 // post-loop fold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_glp() -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"GGUF");
        data.extend_from_slice(&3u32.to_le_bytes());
        data.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        data.extend_from_slice(&3u64.to_le_bytes()); // n_kv

        // glp.mode = "project"
        let key = b"glp.mode";
        data.extend_from_slice(&(key.len() as u64).to_le_bytes());
        data.extend_from_slice(key);
        data.extend_from_slice(&8u32.to_le_bytes());
        let val = b"project";
        data.extend_from_slice(&(val.len() as u64).to_le_bytes());
        data.extend_from_slice(val);

        // glp.spec_version = 3
        let key = b"glp.spec_version";
        data.extend_from_slice(&(key.len() as u64).to_le_bytes());
        data.extend_from_slice(key);
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&3u32.to_le_bytes());

        // glp.hook_point = "hc_fold_pre_engram"
        let key = b"glp.hook_point";
        data.extend_from_slice(&(key.len() as u64).to_le_bytes());
        data.extend_from_slice(key);
        data.extend_from_slice(&8u32.to_le_bytes());
        let val = b"hc_fold_pre_engram";
        data.extend_from_slice(&(val.len() as u64).to_le_bytes());
        data.extend_from_slice(val);

        // glp.layer_ids_zero_based = "1,2"
        let key = b"glp.layer_ids_zero_based";
        data.extend_from_slice(&(key.len() as u64).to_le_bytes());
        data.extend_from_slice(key);
        data.extend_from_slice(&8u32.to_le_bytes());
        let val = b"1,2";
        data.extend_from_slice(&(val.len() as u64).to_le_bytes());
        data.extend_from_slice(val);

        // direction.1 [4] fp32
        let name = b"direction.1";
        data.extend_from_slice(&(name.len() as u64).to_le_bytes());
        data.extend_from_slice(name);
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&4u64.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());

        // direction.2 [4] fp32
        let name = b"direction.2";
        data.extend_from_slice(&(name.len() as u64).to_le_bytes());
        data.extend_from_slice(name);
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&4u64.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(&16u64.to_le_bytes());

        while data.len() % 32 != 0 {
            data.push(0);
        }
        for v in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data
    }

    #[test]
    fn test_read_glp_valid() {
        let data = build_minimal_glp();
        let glp = read_glp(&data).expect("valid GLP should parse");
        assert_eq!(glp.meta.get("glp.mode"), Some(&"project".to_string()));
        assert_eq!(glp.meta.get("glp.spec_version"), Some(&"3".to_string()));
        assert_eq!(glp.directions.len(), 2);
        assert_eq!(glp.directions[&1], vec![1.0, 0.0, 0.0, 0.0]);
        assert_eq!(glp.directions[&2], vec![0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_fold_site_layer_for_direction() {
        assert_eq!(fold_site_layer_for_direction(1, 40), 2);
        assert_eq!(fold_site_layer_for_direction(38, 40), 39);
        assert_eq!(fold_site_layer_for_direction(39, 40), 39);
        assert_eq!(fold_site_layer_for_direction(0, 40), 0);
    }

    #[test]
    fn test_read_glp_rejects_additive_mode() {
        let mut data = build_minimal_glp();
        // Replace "project" with "add" in the metadata
        let needle = b"project";
        let pos = data.windows(needle.len()).position(|w| w == needle).unwrap();
        data[pos..pos + needle.len()].copy_from_slice(b"add\0\0\0\0");
        let result = read_glp(&data);
        assert!(result.is_err());
    }
}