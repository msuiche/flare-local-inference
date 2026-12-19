/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Preparation-only GLP loading through the canonical weightless Rust reader.

use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use sha2::{Digest, Sha256};
use weightless_glp::{FoldSite, HookPoint};

/// Read and validate a GLP file for one prepared model geometry.
///
/// Directions are little-endian FP32 bytes so Python can construct tensors without
/// intermediate Python float objects. The file digest covers the exact source bytes.
#[pyfunction(name = "read_glp")]
pub(crate) fn read_glp(
    py: Python<'_>,
    path: String,
    model_width: usize,
    total_layers: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let (glp, digest) = py
        .detach(|| {
            let data = std::fs::read(&path).map_err(|error| format!("{path}: {error}"))?;
            let glp = weightless_glp::read_glp(&data).map_err(|error| error.to_string())?;
            glp.validate_for_model(model_width, total_layers)
                .map_err(|error| error.to_string())?;
            let digest = format!("{:x}", Sha256::digest(&data));
            Ok::<_, String>((glp, digest))
        })
        .map_err(PyValueError::new_err)?;

    let result = PyDict::new(py);
    result.set_item("spec_version", glp.spec_version)?;
    result.set_item(
        "hook_point",
        match glp.hook_point {
            HookPoint::ResidualStreamPostLayer => "residual_stream_post_layer",
            HookPoint::HcFoldPreEngram => "hc_fold_pre_engram",
        },
    )?;
    result.set_item("alpha_default", glp.alpha_default)?;
    result.set_item("rank", glp.rank)?;
    result.set_item("orthonormal", glp.orthonormal)?;
    result.set_item("width", glp.width)?;
    result.set_item("sha256", digest)?;
    result.set_item(
        "dir_scales",
        match &glp.dir_scales {
            Some(scales) => PyList::new(py, scales)?.into_any(),
            None => py.None().into_bound(py),
        },
    )?;

    let layer_scales = PyDict::new(py);
    if let Some(scales) = &glp.layer_scales {
        for (layer, scale) in scales {
            layer_scales.set_item(layer, scale)?;
        }
    }
    result.set_item("layer_scales", layer_scales)?;

    let directions = PyDict::new(py);
    let alphas = PyDict::new(py);
    let fold_sites = PyDict::new(py);
    for (layer, basis) in &glp.directions {
        let mut layer_directions = Vec::with_capacity(basis.len());
        let mut layer_alphas = Vec::with_capacity(basis.len());
        for (direction, values) in basis.iter().enumerate() {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            layer_directions.push(PyBytes::new(py, &bytes));
            layer_alphas.push(glp.alpha_for(*layer, direction).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "invalid effective alpha for layer {layer} direction {direction}"
                ))
            })?);
        }
        directions.set_item(layer, PyList::new(py, layer_directions)?)?;
        alphas.set_item(layer, layer_alphas)?;
        let site = weightless_glp::fold_site_for_direction(*layer, total_layers)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        match site {
            FoldSite::StartFold(next) => fold_sites.set_item(layer, next)?,
            FoldSite::PostLoop => fold_sites.set_item(layer, py.None())?,
        }
    }
    result.set_item("directions", directions)?;
    result.set_item("alphas", alphas)?;
    result.set_item("fold_sites", fold_sites)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn push_meta(out: &mut Vec<u8>, key: &str, vtype: u32, payload: &[u8]) {
        push_string(out, key);
        out.extend_from_slice(&vtype.to_le_bytes());
        out.extend_from_slice(payload);
    }

    fn fixture() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&6u64.to_le_bytes());
        push_meta(&mut out, "glp.mode", 8, &{
            let mut value = Vec::new();
            push_string(&mut value, "project");
            value
        });
        push_meta(&mut out, "glp.spec_version", 4, &3u32.to_le_bytes());
        push_meta(&mut out, "glp.hook_point", 8, &{
            let mut value = Vec::new();
            push_string(&mut value, "hc_fold_pre_engram");
            value
        });
        push_meta(&mut out, "glp.alpha_default", 6, &2.0f32.to_le_bytes());
        push_meta(&mut out, "glp.dir_scales", 8, &{
            let mut value = Vec::new();
            push_string(&mut value, "0.5");
            value
        });
        push_meta(&mut out, "glp.layer_scales", 8, &{
            let mut value = Vec::new();
            push_string(&mut value, "1:4.0");
            value
        });
        for (name, offset) in [("direction.1", 0u64), ("direction.39", 32u64)] {
            push_string(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&2u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.resize((out.len() + 31) & !31, 0);
        out.extend_from_slice(&1.0f32.to_le_bytes());
        out.extend_from_slice(&0.0f32.to_le_bytes());
        out.resize(out.len() + 24, 0);
        out.extend_from_slice(&0.0f32.to_le_bytes());
        out.extend_from_slice(&1.0f32.to_le_bytes());
        out
    }

    #[test]
    fn binding_returns_validated_direction_bytes_and_fold_sites() {
        Python::initialize();
        Python::attach(|py| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            file.write_all(&fixture()).unwrap();
            let result = read_glp(py, file.path().to_string_lossy().into_owned(), 2, 40).unwrap();
            assert_eq!(
                result
                    .get_item("rank")
                    .unwrap()
                    .unwrap()
                    .extract::<u32>()
                    .unwrap(),
                1
            );
            assert_eq!(
                result
                    .get_item("width")
                    .unwrap()
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                2
            );
            assert_eq!(
                result
                    .get_item("spec_version")
                    .unwrap()
                    .unwrap()
                    .extract::<u32>()
                    .unwrap(),
                3
            );
            assert_eq!(
                result
                    .get_item("hook_point")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "hc_fold_pre_engram"
            );
            let directions = result.get_item("directions").unwrap().unwrap();
            let basis = directions.get_item(39).unwrap();
            let bytes = basis.get_item(0).unwrap();
            let bytes = bytes.cast::<PyBytes>().unwrap().as_bytes();
            assert_eq!(bytes, [0.0f32.to_le_bytes(), 1.0f32.to_le_bytes()].concat());
            let fold_sites = result.get_item("fold_sites").unwrap().unwrap();
            assert!(fold_sites.get_item(39).unwrap().is_none());
            assert_eq!(
                fold_sites.get_item(1).unwrap().extract::<usize>().unwrap(),
                2
            );
            let alphas = result.get_item("alphas").unwrap().unwrap();
            assert_eq!(
                alphas
                    .get_item(1)
                    .unwrap()
                    .get_item(0)
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                4.0
            );
            assert_eq!(
                alphas
                    .get_item(39)
                    .unwrap()
                    .get_item(0)
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                1.0
            );
            let dir_scales = result.get_item("dir_scales").unwrap().unwrap();
            assert_eq!(
                dir_scales.get_item(0).unwrap().extract::<f64>().unwrap(),
                0.5
            );
            let layer_scales = result.get_item("layer_scales").unwrap().unwrap();
            assert_eq!(
                layer_scales.get_item(1).unwrap().extract::<f64>().unwrap(),
                4.0
            );
            assert_eq!(
                result
                    .get_item("sha256")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                format!("{:x}", Sha256::digest(fixture()))
            );
        });
    }

    #[test]
    fn binding_rejects_model_width_mismatch() {
        Python::initialize();
        Python::attach(|py| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            file.write_all(&fixture()).unwrap();
            let error = read_glp(py, file.path().to_string_lossy().into_owned(), 3, 40)
                .expect_err("width mismatch must fail");
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error
                .to_string()
                .contains("does not match model hidden size"));
        });
    }
}
