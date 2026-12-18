/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI Images HTTP/SSE API (`/v1/images/generations`, `/v1/images/edits`) and RGB image encoding.

use std::{
    convert::Infallible,
    sync::{Arc, atomic::Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Extension, Json,
    extract::{FromRequest, Multipart, Request, State},
    http::{StatusCode, header},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event as SseEvent, KeepAlive},
    },
};
use base64::Engine as _;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio::sync::OwnedSemaphorePermit;

use super::{
    HttpState,
    diffusion_runtime::{DecodedImage, DiffusionEvent, DiffusionGeneration, DiffusionRequest},
    http,
    protocol::Protocol,
};
use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result,
    frontend::{
        Frontend,
        images::{ImageEncoding, ImageInput, ImageProcessor, ImageSource, PreparedImageInput, RgbImage},
    },
    model::{
        CoreCapabilities, CoreParameters,
        contract::{PreparedContract, canonical_core_parameter},
    },
};

const DEFAULT_JPEG_COMPRESSION: u8 = 85;
const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

const UNSUPPORTED_STANDARD_IMAGE_FIELDS: [&str; 6] = [
    "quality",
    "style",
    "background",
    "moderation",
    "partial_images",
    "input_fidelity",
];

const RESERVED_IMAGE_REQUEST_FIELDS: [&str; 15] = [
    "model",
    "prompt",
    "size",
    "n",
    "response_format",
    "output_format",
    "output_compression",
    "stream",
    "negative_prompt",
    "seed",
    "num_inference_steps",
    "core_parameters",
    "image",
    "images",
    "mask",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Png,
    Jpeg,
    Webp,
}

impl OutputFormat {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "png" => Ok(Self::Png),
            "jpeg" => Ok(Self::Jpeg),
            "webp" => Ok(Self::Webp),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported output_format '{other}'; supported formats: png, jpeg, webp"),
            )),
        }
    }
}

struct DecodedImageRequest {
    prompt: String,
    resolution_index: usize,
    size_label: String,
    explicit_size: bool,
    n: usize,
    output_format: OutputFormat,
    output_compression: u8,
    stream: bool,
    seed: Option<u64>,
    total_steps: u32,
    core_parameters: CoreParameters,
}

pub(super) struct RawImagePayload {
    pub(super) bytes: Vec<u8>,
    pub(super) content_type: Option<String>,
}

pub(super) fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(super) fn os_random_seed() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut bytes = [0u8; 8];
        let mut filled = 0usize;
        while filled < bytes.len() {
            let n = unsafe {
                libc::getrandom(
                    bytes[filled..].as_mut_ptr().cast::<libc::c_void>(),
                    bytes.len() - filled,
                    0,
                )
            };
            if n > 0 {
                filled += n as usize;
            } else {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
        }
        if filled == bytes.len() {
            return u64::from_le_bytes(bytes);
        }
    }
    use std::hash::BuildHasher;
    std::collections::hash_map::RandomState::new().hash_one(unix_timestamp_secs())
}

/// Weight of log aspect-ratio error relative to log linear-scale error when snapping a
/// requested `WxH` size to the nearest prepared image output variant.
const SIZE_ASPECT_WEIGHT: f64 = 3.0;
const SIZE_SCALE_WEIGHT: f64 = 1.0;

fn resolve_size(
    capabilities: &CoreCapabilities,
    requested: Option<&str>,
) -> Result<(usize, String)> {
    let default_idx = capabilities.default_image_output_index().ok_or_else(|| {
        Error::execution(
            ExecutionError::Manifest,
            "model core declares no image output variants",
        )
    })?;
    let Some(size_str) = requested.filter(|s| !s.eq_ignore_ascii_case("auto")) else {
        let res = &capabilities.image_outputs[default_idx];
        return Ok((default_idx, format!("{}x{}", res.width, res.height)));
    };
    let parsed = size_str
        .split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
        .filter(|&(w, h)| w > 0 && h > 0);
    let Some((width, height)) = parsed else {
        let supported = capabilities
            .image_outputs
            .iter()
            .map(|r| format!("{}x{}", r.width, r.height))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("invalid size '{size_str}'; expected WIDTHxHEIGHT or 'auto' (prepared: {supported})"),
        ));
    };
    if let Some(idx) = capabilities
        .image_outputs
        .iter()
        .position(|r| r.width == width && r.height == height)
    {
        return Ok((idx, format!("{width}x{height}")));
    }

    let req_log_aspect = (f64::from(width) / f64::from(height)).ln();
    let req_log_scale = 0.5 * (f64::from(width) * f64::from(height)).ln();
    let mut best_idx = default_idx;
    let mut best_score = f64::INFINITY;
    for (idx, candidate) in capabilities.image_outputs.iter().enumerate() {
        let cand_log_aspect = (f64::from(candidate.width) / f64::from(candidate.height)).ln();
        let cand_log_scale = 0.5 * (f64::from(candidate.width) * f64::from(candidate.height)).ln();
        let score = SIZE_ASPECT_WEIGHT * (cand_log_aspect - req_log_aspect).abs()
            + SIZE_SCALE_WEIGHT * (cand_log_scale - req_log_scale).abs();
        let better = if (score - best_score).abs() <= 1e-12 {
            let best = &capabilities.image_outputs[best_idx];
            let cand_area = u64::from(candidate.width) * u64::from(candidate.height);
            let best_area = u64::from(best.width) * u64::from(best.height);
            (candidate.default_variant, cand_area) > (best.default_variant, best_area)
        } else {
            score < best_score
        };
        if better {
            best_idx = idx;
            best_score = score;
        }
    }
    let chosen = &capabilities.image_outputs[best_idx];
    Ok((best_idx, format!("{}x{}", chosen.width, chosen.height)))
}

fn parse_optional_f32(object: &Map<String, Value>, field: &str) -> Result<Option<f32>> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(number) = value.as_f64() else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field} must be a finite number"),
        ));
    };
    let narrowed = number as f32;
    if !narrowed.is_finite() || (number != 0.0 && narrowed == 0.0) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field} is outside the finite FP32 range"),
        ));
    }
    Ok(Some(narrowed))
}

pub(super) fn resolve_diffusion_core_parameters(
    contract: &PreparedContract,
    object: &Map<String, Value>,
) -> Result<CoreParameters> {
    let mut requested = CoreParameters::new();
    if let Some(raw) = object.get("core_parameters")
        && !raw.is_null()
    {
        let map = raw.as_object().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "core_parameters must be a JSON object",
            )
        })?;
        for (key, value) in map {
            let number = value.as_f64().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("core_parameters.{key} must be a finite number"),
                )
            })?;
            let narrowed = number as f32;
            if !narrowed.is_finite() || (number != 0.0 && narrowed == 0.0) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("core_parameters.{key} is outside the finite FP32 range"),
                ));
            }
            requested.insert(key.clone(), narrowed);
        }
    }

    let mut alias_candidates: Vec<&str> = Vec::with_capacity(contract.core_parameters.len() + 2);
    for decl in &contract.core_parameters {
        if !RESERVED_IMAGE_REQUEST_FIELDS.contains(&decl.name.as_str())
            && !UNSUPPORTED_STANDARD_IMAGE_FIELDS.contains(&decl.name.as_str())
        {
            alias_candidates.push(decl.name.as_str());
        }
    }
    for well_known in ["guidance_scale", "true_cfg_scale"] {
        if !alias_candidates.contains(&well_known) {
            alias_candidates.push(well_known);
        }
    }

    for field in alias_candidates {
        if let Some(top_value) = parse_optional_f32(object, field)? {
            if contract.core_parameter(field).is_none() {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    format!("{field} is not declared by this model core"),
                ));
            }
            if let Some(&existing) = requested.get(field) {
                if canonical_core_parameter(existing).to_bits()
                    != canonical_core_parameter(top_value).to_bits()
                {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "conflicting values for {field} in top-level field and core_parameters"
                        ),
                    ));
                }
            } else {
                requested.insert(field.to_owned(), top_value);
            }
        }
    }

    contract
        .resolve_core_parameters(&requested)
        .map_err(|e| Error::admission(AdmissionError::Invalid, e.to_string()))
}

fn decode_request(
    body: Value,
    contract: &PreparedContract,
    capabilities: &CoreCapabilities,
    max_n: usize,
) -> Result<DecodedImageRequest> {
    if !capabilities.produces(crate::model::Modality::Image) {
        return Err(Error::admission(
            AdmissionError::Feature,
            "image generation is not supported by this model core",
        ));
    }
    let bounds = capabilities.iteration_bounds.ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "image generation is not supported by this model core",
        )
    })?;
    let object = body.as_object().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "request body must be a JSON object",
        )
    })?;

    for field in UNSUPPORTED_STANDARD_IMAGE_FIELDS {
        if let Some(value) = object.get(field)
            && !value.is_null()
            && value != &Value::Bool(false)
        {
            return Err(Error::admission(
                AdmissionError::Feature,
                format!("{field} is not supported"),
            ));
        }
    }

    if let Some(model) = object.get("model")
        && !model.is_null()
        && !model.is_string()
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "model must be a string",
        ));
    }

    let prompt = object
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "prompt is required and must be a nonempty string",
            )
        })?
        .to_owned();

    let size_arg = match object.get("size") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "size must be a WxH string",
            ));
        }
    };
    let explicit_size = size_arg.is_some_and(|s| !s.eq_ignore_ascii_case("auto"));
    let (resolution_index, size_label) = resolve_size(capabilities, size_arg)?;

    let n = match object.get("n") {
        None | Some(Value::Null) => 1usize,
        Some(value) => {
            let count = value
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "n must be a positive integer",
                    )
                })?;
            if count == 0 || count > max_n {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("n must be between 1 and {max_n}"),
                ));
            }
            count
        }
    };

    match object.get("response_format") {
        None | Some(Value::Null) => {}
        Some(Value::String(fmt)) if fmt == "b64_json" => {}
        Some(Value::String(fmt)) if fmt == "url" => {
            return Err(Error::admission(
                AdmissionError::Feature,
                "response_format 'url' is not supported; use 'b64_json'",
            ));
        }
        Some(Value::String(fmt)) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported response_format '{fmt}'; supported format: b64_json"),
            ));
        }
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "response_format must be a string",
            ));
        }
    }

    let output_format = match object.get("output_format") {
        None | Some(Value::Null) => OutputFormat::Png,
        Some(Value::String(fmt)) => OutputFormat::parse(fmt)?,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "output_format must be a string",
            ));
        }
    };

    let output_compression = match object.get("output_compression") {
        None | Some(Value::Null) => DEFAULT_JPEG_COMPRESSION,
        Some(value) => {
            let q = value
                .as_u64()
                .and_then(|v| u8::try_from(v).ok())
                .filter(|&v| (1..=100).contains(&v))
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "output_compression must be an integer between 1 and 100",
                    )
                })?;
            q
        }
    };

    let stream = match object.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "stream must be a boolean",
            ));
        }
    };

    match object.get("negative_prompt") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) if text.is_empty() => {}
        Some(Value::String(_)) => {
            return Err(Error::admission(
                AdmissionError::Feature,
                "negative_prompt is not supported",
            ));
        }
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "negative_prompt must be a string",
            ));
        }
    }

    let seed = match object.get("seed") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let s = value.as_u64().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    "seed must be a nonnegative 64-bit integer",
                )
            })?;
            Some(s)
        }
    };

    let total_steps = match object.get("num_inference_steps") {
        None | Some(Value::Null) => bounds.default_steps,
        Some(value) => {
            let steps = value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "num_inference_steps must be a positive integer",
                    )
                })?;
            if steps < bounds.min_steps || steps > bounds.max_steps {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "num_inference_steps {steps} is outside supported range {}..={}",
                        bounds.min_steps, bounds.max_steps
                    ),
                ));
            }
            steps
        }
    };

    let core_parameters = resolve_diffusion_core_parameters(contract, object)?;

    Ok(DecodedImageRequest {
        prompt,
        resolution_index,
        size_label,
        explicit_size,
        n,
        output_format,
        output_compression,
        stream,
        seed,
        total_steps,
        core_parameters,
    })
}

/// Encodes packed `uint8[H, W, C]` (`C = 3` RGB8 or `C = 4` RGBA8) bytes into PNG, JPEG, or
/// lossless WebP bytes. JPEG drops the alpha channel (`RGBX`) because JPEG has no alpha channel.
pub(crate) fn encode_image_bytes(
    width: u32,
    height: u32,
    channels: u8,
    bytes: &[u8],
    format: OutputFormat,
    compression: u8,
) -> Result<Vec<u8>> {
    if channels != 3 && channels != 4 {
        return Err(Error::execution(
            ExecutionError::Completion,
            "unsupported diffusion image output channel count",
        ));
    }
    let ch = channels as usize;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(ch))
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            Error::execution(
                ExecutionError::Completion,
                "invalid diffusion image output dimensions",
            )
        })?;
    if bytes.len() != expected {
        return Err(Error::execution(
            ExecutionError::Completion,
            "diffusion image output byte length does not match dimensions",
        ));
    }

    match format {
        OutputFormat::Png => {
            let mut out = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut out, width, height);
                encoder.set_color(if channels == 4 {
                    png::ColorType::Rgba
                } else {
                    png::ColorType::Rgb
                });
                encoder.set_depth(png::BitDepth::Eight);
                let mut writer = encoder.write_header().map_err(|e| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!("PNG header encoding failed: {e}"),
                    )
                })?;
                writer.write_image_data(bytes).map_err(|e| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!("PNG image encoding failed: {e}"),
                    )
                })?;
            }
            Ok(out)
        }
        OutputFormat::Jpeg => {
            let mut compressor = turbojpeg::Compressor::new().map_err(|e| {
                Error::execution(
                    ExecutionError::Completion,
                    format!("JPEG encoder initialization failed: {e}"),
                )
            })?;
            compressor
                .set_quality(i32::from(compression.clamp(1, 100)))
                .map_err(|e| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!("JPEG encoder quality configuration failed: {e}"),
                    )
                })?;
            let pitch = (width as usize).checked_mul(ch).ok_or_else(|| {
                Error::execution(ExecutionError::Completion, "JPEG pitch overflow")
            })?;
            let tj_image = turbojpeg::Image {
                pixels: bytes,
                width: width as usize,
                pitch,
                height: height as usize,
                format: if channels == 4 {
                    turbojpeg::PixelFormat::RGBX
                } else {
                    turbojpeg::PixelFormat::RGB
                },
            };
            compressor.compress_to_vec(tj_image).map_err(|e| {
                Error::execution(
                    ExecutionError::Completion,
                    format!("JPEG image encoding failed: {e}"),
                )
            })
        }
        OutputFormat::Webp => {
            let mut out = Vec::new();
            image_webp::WebPEncoder::new(&mut out)
                .encode(
                    bytes,
                    width,
                    height,
                    if channels == 4 {
                        image_webp::ColorType::Rgba8
                    } else {
                        image_webp::ColorType::Rgb8
                    },
                )
                .map_err(|e| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!("WebP image encoding failed: {e}"),
                    )
                })?;
            Ok(out)
        }
    }
}

fn encode_image_b64(
    image: &DecodedImage,
    format: OutputFormat,
    compression: u8,
) -> Result<String> {
    let bytes = encode_image_bytes(
        image.width,
        image.height,
        image.channels,
        &image.bytes,
        format,
        compression,
    )?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

pub(super) async fn read_request_body(
    body: axum::body::Body,
    limit: usize,
) -> std::result::Result<axum::body::Bytes, (StatusCode, String)> {
    match tokio::time::timeout(BODY_READ_TIMEOUT, axum::body::to_bytes(body, limit)).await {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(err)) => {
            let mut too_large = err.to_string().contains("length limit exceeded");
            let mut source = std::error::Error::source(&err);
            while !too_large
                && let Some(cause) = source
            {
                if cause.to_string().contains("length limit exceeded") {
                    too_large = true;
                }
                source = cause.source();
            }
            if too_large {
                Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body exceeds limit".into(),
                ))
            } else {
                Err((
                    StatusCode::BAD_REQUEST,
                    format!("failed to read request body: {err}"),
                ))
            }
        }
        Err(_) => Err((
            StatusCode::REQUEST_TIMEOUT,
            "request body read timed out".into(),
        )),
    }
}

pub(super) fn with_request_id(mut response: Response, id: &str) -> Response {
    if let Ok(value) = id.parse() {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}

pub(super) fn rejection(state: &HttpState, id: &str, stage: &str, failure: Error) -> Response {
    if state.log_to_stderr {
        http::log_failure(id, stage, &failure);
    }
    let (status, body) = http::failure_body(state, Protocol::Chat, failure);
    with_request_id((status, Json(body)).into_response(), id)
}

/// Handler for `POST /v1/images/generations`.
pub(super) async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    state.runtime.metrics().http_requests[super::metrics::Metrics::HTTP_REQUEST_IMAGES_GENERATIONS]
        .fetch_add(1, Ordering::Relaxed);
    let id = format!(
        "img-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );
    if let Err(failure) = state.supports_diffusion() {
        return rejection(&state, &id, "admission", failure);
    }

    let encoding = request
        .headers()
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = match read_request_body(request.into_body(), state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };
    let body = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
        Ok(body) => body,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };

    let decoded = match decode_request(
        body,
        &state.runtime.config().contract,
        &state.capabilities,
        state.ingress_capacity,
    ) {
        Ok(decoded) => decoded,
        Err(failure) => return rejection(&state, &id, "decode", failure),
    };

    let extra_ingress = if decoded.n > 1 {
        match state
            .ingress_slots
            .clone()
            .try_acquire_many_owned((decoded.n - 1) as u32)
        {
            Ok(permits) => Some(permits),
            Err(_) => {
                state
                    .runtime
                    .metrics()
                    .admission_rejected(super::metrics::AdmissionLimit::HttpSlots);
                return with_request_id(
                    http::error(
                        Protocol::Chat,
                        StatusCode::TOO_MANY_REQUESTS,
                        "native generation admission is full",
                    ),
                    &id,
                );
            }
        }
    } else {
        None
    };

    let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
        return with_request_id(
            http::error(
                Protocol::Chat,
                StatusCode::SERVICE_UNAVAILABLE,
                "server is shutting down",
            ),
            &id,
        );
    };

    let frontend = state.frontend.clone();
    let prompt_text = decoded.prompt.clone();
    let tokenized = tokio::task::spawn_blocking(move || -> Result<Vec<u32>> {
        let _permit = frontend_permit;
        frontend.render_prompt(&prompt_text)
    })
    .await;

    let prompt_tokens = match tokenized {
        Ok(Ok(tokens)) => tokens,
        Ok(Err(error)) => {
            return rejection(
                &state,
                &id,
                "prepare",
                Error::admission(AdmissionError::Invalid, error.to_string()),
            );
        }
        Err(_) => {
            return rejection(
                &state,
                &id,
                "prepare",
                Error::execution(ExecutionError::Worker, "frontend tokenization worker failed"),
            );
        }
    };

    let input_vocab = state.runtime.config().contract.input_vocabulary;
    if prompt_tokens.iter().any(|&t| (t as usize) >= input_vocab) {
        return rejection(
            &state,
            &id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt token exceeds model input vocabulary",
            ),
        );
    }
    let rejected_tokens = &state.runtime.config().contract.frontend.rejected_tokens;
    if prompt_tokens.iter().any(|t| rejected_tokens.contains(t)) {
        return rejection(
            &state,
            &id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt contains an input token outside the prepared frontend contract",
            ),
        );
    }

    let mut requests = Vec::with_capacity(decoded.n);
    for i in 0..decoded.n {
        let seed = match decoded.seed {
            Some(base) => base.wrapping_add(i as u64),
            None => os_random_seed(),
        };
        requests.push(DiffusionRequest {
            prompt_tokens: prompt_tokens.clone(),
            prompt_positions: Vec::new(),
            vision_token_indices: Vec::new(),
            vision_images: Vec::new(),
            resolution_index: decoded.resolution_index,
            total_steps: decoded.total_steps,
            seed,
            core_parameters: decoded.core_parameters.clone(),
        });
    }

    let generations = match state.generate_diffusion(requests) {
        Ok(generations) => generations,
        Err(failure) => return rejection(&state, &id, "admission", failure),
    };

    if decoded.stream {
        stream_response(
            id,
            "image_generation",
            generations,
            decoded.output_format,
            decoded.output_compression,
            decoded.size_label,
            ingress,
            extra_ingress,
        )
    } else {
        json_response(
            &state,
            id,
            generations,
            decoded.output_format,
            decoded.output_compression,
            decoded.size_label,
            ingress,
            extra_ingress,
        )
        .await
    }
}

pub(super) fn sniff_image_encoding(bytes: &[u8], content_type: Option<&str>) -> Option<ImageEncoding> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        return Some(ImageEncoding::Png);
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(ImageEncoding::Jpeg);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(ImageEncoding::Webp);
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some(ImageEncoding::Gif);
    }
    let mime = content_type.map(|ct| {
        ct.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
    });
    match mime.as_deref() {
        Some("image/png") => Some(ImageEncoding::Png),
        Some("image/jpeg" | "image/jpg") => Some(ImageEncoding::Jpeg),
        Some("image/webp") => Some(ImageEncoding::Webp),
        Some("image/gif") => Some(ImageEncoding::Gif),
        _ => None,
    }
}

pub(super) fn decode_raw_image(processor: &ImageProcessor, payload: &RawImagePayload) -> Result<RgbImage> {
    if payload.bytes.is_empty() {
        return Err(Error::admission(
            AdmissionError::Image,
            "input image payload is empty",
        ));
    }
    if payload.bytes.len() > processor.max_encoded_bytes() {
        return Err(Error::admission(
            AdmissionError::Image,
            "encoded image exceeds the configured byte limit",
        ));
    }
    let encoding =
        sniff_image_encoding(&payload.bytes, payload.content_type.as_deref()).ok_or_else(|| {
            Error::admission(
                AdmissionError::Image,
                "unsupported input image format; supported formats: PNG, JPEG, WebP, GIF",
            )
        })?;
    processor
        .decode_encoded(encoding, &payload.bytes)
        .map_err(|error| error.admission_context(AdmissionError::Image))
}

fn decode_base64_image_string(raw: &str, max_encoded_bytes: usize) -> Result<RawImagePayload> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::admission(
            AdmissionError::Image,
            "input image string must be nonempty",
        ));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(Error::admission(
            AdmissionError::Image,
            "remote image URLs are not supported; provide base64 bytes or a base64 data URL",
        ));
    }
    let (data, content_type) = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(Error::admission(
                AdmissionError::Image,
                "invalid image data URL; expected data:image/<format>;base64,<data>",
            ));
        };
        let Some(mime) = meta.strip_suffix(";base64") else {
            return Err(Error::admission(
                AdmissionError::Image,
                "image data URL must use base64 encoding",
            ));
        };
        (payload.trim(), Some(mime.trim().to_ascii_lowercase()))
    } else {
        (trimmed, None)
    };
    if data.len() > max_encoded_bytes.div_ceil(3).saturating_mul(4) {
        return Err(Error::admission(
            AdmissionError::Image,
            "encoded image exceeds the configured byte limit",
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|error| {
            Error::Admission(AdmissionError::Image(Failure::caused_by(
                format!("invalid image base64: {error}"),
                error,
            )))
        })?;
    if bytes.is_empty() {
        return Err(Error::admission(
            AdmissionError::Image,
            "input image payload is empty",
        ));
    }
    if bytes.len() > max_encoded_bytes {
        return Err(Error::admission(
            AdmissionError::Image,
            "encoded image exceeds the configured byte limit",
        ));
    }
    Ok(RawImagePayload {
        bytes,
        content_type,
    })
}

pub(super) fn parse_json_image_entry(value: &Value, max_encoded_bytes: usize) -> Result<RawImagePayload> {
    match value {
        Value::String(s) => decode_base64_image_string(s, max_encoded_bytes),
        Value::Object(obj) => {
            if let Some(url_val) = obj.get("image_url") {
                match url_val {
                    Value::String(s) => decode_base64_image_string(s, max_encoded_bytes),
                    Value::Object(inner) => match inner.get("url").and_then(Value::as_str) {
                        Some(s) => decode_base64_image_string(s, max_encoded_bytes),
                        None => Err(Error::admission(
                            AdmissionError::Invalid,
                            "image_url object requires a string 'url' field",
                        )),
                    },
                    _ => Err(Error::admission(
                        AdmissionError::Invalid,
                        "image_url must be a string or object with a string 'url' field",
                    )),
                }
            } else if let Some(b64) = obj.get("b64_json").and_then(Value::as_str) {
                decode_base64_image_string(b64, max_encoded_bytes)
            } else {
                Err(Error::admission(
                    AdmissionError::Invalid,
                    "image object requires an 'image_url' or 'b64_json' field",
                ))
            }
        }
        _ => Err(Error::admission(
            AdmissionError::Invalid,
            "image input must be a base64 string, data URL, or object",
        )),
    }
}

fn parse_json_edit_payload(
    body: Value,
    max_encoded_bytes: usize,
) -> Result<(Value, Vec<RawImagePayload>)> {
    let Some(object) = body.as_object() else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "request body must be a JSON object",
        ));
    };
    if let Some(mask) = object.get("mask")
        && !mask.is_null()
        && mask.as_str() != Some("")
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "inpainting mask is not supported by this model core",
        ));
    }
    let has_image = object.get("image").is_some_and(|v| !v.is_null());
    let has_images = object.get("images").is_some_and(|v| !v.is_null());
    if has_image && has_images {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "specify either 'image' or 'images', not both",
        ));
    }
    let mut payloads = Vec::new();
    if has_image {
        match &object["image"] {
            Value::Array(items) => {
                for item in items {
                    payloads.push(parse_json_image_entry(item, max_encoded_bytes)?);
                }
            }
            single => payloads.push(parse_json_image_entry(single, max_encoded_bytes)?),
        }
    } else if has_images {
        let Some(items) = object["images"].as_array() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "images must be an array",
            ));
        };
        for item in items {
            payloads.push(parse_json_image_entry(item, max_encoded_bytes)?);
        }
    }
    if payloads.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "at least one input image is required",
        ));
    }
    Ok((body, payloads))
}

async fn parse_multipart_edit_payload(
    parts: axum::http::request::Parts,
    bytes: axum::body::Bytes,
    max_encoded_bytes: usize,
    contract: &PreparedContract,
) -> Result<(Value, Vec<RawImagePayload>)> {
    let request = Request::from_parts(parts, axum::body::Body::from(bytes));
    let mut multipart = Multipart::from_request(request, &()).await.map_err(|error| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid multipart/form-data request: {error}"),
        )
    })?;
    let mut fields = Map::new();
    let mut payloads = Vec::new();
    while let Some(field) = multipart.next_field().await.map_err(|error| {
        Error::admission(
            AdmissionError::Invalid,
            format!("malformed multipart field: {error}"),
        )
    })? {
        let name = field.name().unwrap_or("").to_owned();
        let content_type = field.content_type().map(str::to_owned);
        match name.as_str() {
            "image" | "image[]" => {
                let data = field.bytes().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("failed to read image part: {error}"),
                    )
                })?;
                if data.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Image,
                        "input image part is empty",
                    ));
                }
                if data.len() > max_encoded_bytes {
                    return Err(Error::admission(
                        AdmissionError::Image,
                        "encoded image exceeds the configured byte limit",
                    ));
                }
                payloads.push(RawImagePayload {
                    bytes: data.to_vec(),
                    content_type,
                });
            }
            "mask" => {
                let data = field.bytes().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("failed to read mask part: {error}"),
                    )
                })?;
                if !data.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Feature,
                        "inpainting mask is not supported by this model core",
                    ));
                }
            }
            "prompt" => {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field 'prompt': {error}"),
                    )
                })?;
                fields.insert("prompt".into(), Value::String(text));
            }
            "model" | "negative_prompt" | "size" | "response_format" | "output_format" => {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field '{name}': {error}"),
                    )
                })?;
                if !text.is_empty() {
                    fields.insert(name, Value::String(text));
                }
            }
            "n" | "output_compression" | "seed" | "num_inference_steps" => {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field '{name}': {error}"),
                    )
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let parsed = trimmed.parse::<u64>().map_err(|_| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("{name} must be a nonnegative integer"),
                        )
                    })?;
                    fields.insert(name, Value::from(parsed));
                }
            }
            "stream" => {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field 'stream': {error}"),
                    )
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let flag = if trimmed.eq_ignore_ascii_case("true") {
                        true
                    } else if trimmed.eq_ignore_ascii_case("false") {
                        false
                    } else {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            "stream must be 'true' or 'false'",
                        ));
                    };
                    fields.insert("stream".into(), Value::Bool(flag));
                }
            }
            "core_parameters" => {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field 'core_parameters': {error}"),
                    )
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let parsed: Value = serde_json::from_str(trimmed).map_err(|_| {
                        Error::admission(
                            AdmissionError::Invalid,
                            "core_parameters must be a JSON object",
                        )
                    })?;
                    fields.insert("core_parameters".into(), parsed);
                }
            }
            other if UNSUPPORTED_STANDARD_IMAGE_FIELDS.contains(&other) => {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field '{name}': {error}"),
                    )
                })?;
                if !text.trim().is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Feature,
                        format!("{name} is not supported"),
                    ));
                }
            }
            other if matches!(other, "guidance_scale" | "true_cfg_scale")
                || contract.core_parameter(other).is_some() =>
            {
                let text = field.text().await.map_err(|error| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid UTF-8 in field '{name}': {error}"),
                    )
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let parsed = trimmed
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64)
                        .ok_or_else(|| {
                            Error::admission(
                                AdmissionError::Invalid,
                                format!("{name} must be a finite number"),
                            )
                        })?;
                    fields.insert(name, Value::Number(parsed));
                }
            }
            _ => {}
        }
    }
    if payloads.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "at least one input image is required",
        ));
    }
    Ok((Value::Object(fields), payloads))
}

fn scaled_preserving_aspect(width: usize, height: usize, scale: f64) -> (usize, usize) {
    let min_side = width.min(height).max(1) as f64;
    let clamped_scale = scale.clamp(1.0 / min_side, 1.0);
    let mut cw = ((width as f64) * clamped_scale).floor().max(1.0) as usize;
    let mut ch = ((height as f64) * clamped_scale).floor().max(1.0) as usize;
    cw = cw.min(width);
    ch = ch.min(height);
    // Keep integer rounding within the frontend's 200:1 aspect-ratio limit so bisection
    // never trips an aspect-ratio rejection on valid extreme-aspect images.
    if cw > ch.saturating_mul(200) {
        cw = ch.saturating_mul(200).min(width);
    } else if ch > cw.saturating_mul(200) {
        ch = cw.saturating_mul(200).min(height);
    }
    (cw, ch)
}

fn fit_single_image_patches(
    processor: &ImageProcessor,
    width: usize,
    height: usize,
    max_patch_cap: usize,
) -> Result<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(Error::admission(
            AdmissionError::Image,
            "input image dimensions must be positive",
        ));
    }
    if width.max(height) as f64 / width.min(height) as f64 > 200.0 {
        return processor
            .geometry(width, height)
            .map(|_| (width, height))
            .map_err(|error| error.admission_context(AdmissionError::Image));
    }
    if let Ok(geom) = processor.geometry(width, height)
        && geom.patches <= max_patch_cap
    {
        return Ok((width, height));
    }
    let min_scale = 1.0 / (width.min(height) as f64);
    let mut best: Option<(usize, usize)> = None;
    let mut record_if_fits = |cw: usize, ch: usize| -> bool {
        if let Ok(geom) = processor.geometry(cw, ch)
            && geom.patches <= max_patch_cap
        {
            if best.is_none_or(|(bw, bh)| {
                (cw as u128) * (ch as u128) > (bw as u128) * (bh as u128)
            }) {
                best = Some((cw, ch));
            }
            return true;
        }
        false
    };
    let (min_w, min_h) = scaled_preserving_aspect(width, height, min_scale);
    record_if_fits(min_w, min_h);
    let mut lo = min_scale;
    let mut hi = 1.0f64;
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let (cw, ch) = scaled_preserving_aspect(width, height, mid);
        if record_if_fits(cw, ch) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best.ok_or_else(|| {
        Error::admission(
            AdmissionError::Context,
            format!(
                "input image ({width}x{height}) cannot fit prepared vision patch capacity of {max_patch_cap}"
            ),
        )
    })
}

pub(super) fn fit_images_to_diffusion_budget(
    processor: &ImageProcessor,
    images: &[RgbImage],
    max_patch_cap: usize,
    available_image_tokens: usize,
    max_prompt_tokens: usize,
) -> Result<Vec<RgbImage>> {
    if available_image_tokens == 0 {
        return Err(Error::admission(
            AdmissionError::Context,
            format!(
                "prompt leaves no diffusion token budget for input images within capacity {max_prompt_tokens}"
            ),
        ));
    }
    let mut target_dims = Vec::with_capacity(images.len());
    for img in images {
        target_dims.push(fit_single_image_patches(
            processor,
            img.width(),
            img.height(),
            max_patch_cap,
        )?);
    }
    let total_tokens = |dims: &[(usize, usize)]| -> Option<usize> {
        let mut total = 0usize;
        for &(w, h) in dims {
            let geom = processor.geometry(w, h).ok()?;
            if geom.patches > max_patch_cap {
                return None;
            }
            total = total.checked_add(geom.tokens)?;
        }
        Some(total)
    };
    let final_dims = if total_tokens(&target_dims).is_some_and(|t| t <= available_image_tokens) {
        target_dims
    } else {
        let scale_all = |s: f64| -> Vec<(usize, usize)> {
            target_dims
                .iter()
                .map(|&(w, h)| scaled_preserving_aspect(w, h, s))
                .collect()
        };
        // Each image clamps its own scale so larger images can keep shrinking.
        let mut lo = 0.0;
        let mut hi = 1.0f64;
        let mut best: Option<Vec<(usize, usize)>> = None;
        let min_dims = scale_all(lo);
        if total_tokens(&min_dims).is_some_and(|t| t <= available_image_tokens) {
            best = Some(min_dims);
        }
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            let cand = scale_all(mid);
            if total_tokens(&cand).is_some_and(|t| t <= available_image_tokens) {
                best = Some(cand);
                lo = mid;
            } else {
                hi = mid;
            }
        }
        best.ok_or_else(|| {
            Error::admission(
                AdmissionError::Context,
                format!(
                    "input images exceed prepared diffusion token budget of {max_prompt_tokens}"
                ),
            )
        })?
    };

    images
        .iter()
        .zip(final_dims)
        .map(|(img, (w, h))| {
            if img.width() == w && img.height() == h {
                Ok(img.clone())
            } else {
                crate::frontend::images::resize_bicubic(img, w, h)
                    .map_err(|error| error.admission_context(AdmissionError::Image))
            }
        })
        .collect()
}

pub(super) fn render_edit_prompt(
    frontend: &Frontend,
    image_count: usize,
    text: &str,
) -> Result<crate::frontend::RenderedPrompt> {
    let mut content = Vec::with_capacity(image_count + 1);
    for idx in 0..image_count {
        content.push(json!({
            "type": "image_url",
            "image_url": { "url": format!("image://{idx}") }
        }));
    }
    content.push(json!({
        "type": "text",
        "text": text
    }));
    let messages = [json!({
        "role": "user",
        "content": content
    })];
    let mut options = Map::new();
    options.insert("add_generation_prompt".into(), Value::Bool(true));
    frontend.render_chat(&messages, &options)
}

struct PreparedEditInputs {
    prompt_tokens: Vec<u32>,
    prompt_positions: Vec<[i64; 3]>,
    vision_token_indices: Vec<i32>,
    vision_images: Vec<PreparedImageInput>,
    resolution_index: usize,
    size_label: String,
}

/// Handler for `POST /v1/images/edits`.
pub(super) async fn edit(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    state.runtime.metrics().http_requests[super::metrics::Metrics::HTTP_REQUEST_IMAGES_EDITS]
        .fetch_add(1, Ordering::Relaxed);
    let id = format!(
        "img-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );
    let processor = match state.supports_image_editing() {
        Ok(processor) => processor.clone(),
        Err(failure) => return rejection(&state, &id, "admission", failure),
    };
    let Some(catalog) = state.runtime.diffusion_catalog().cloned() else {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "image editing is not supported by this model core",
            ),
        );
    };

    let (parts, body) = request.into_parts();
    let content_type = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("multipart/form-data");
    let encoding = parts
        .headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = match read_request_body(body, state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };

    let max_encoded_bytes = processor.max_encoded_bytes();
    let contract = &state.runtime.config().contract;
    let (body_value, raw_images) = if is_multipart {
        if !matches!(encoding.as_str(), "" | "identity") {
            return with_request_id(
                http::error(
                    Protocol::Chat,
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "multipart requests require identity Content-Encoding",
                ),
                &id,
            );
        }
        match parse_multipart_edit_payload(parts, bytes, max_encoded_bytes, contract).await {
            Ok(parsed) => parsed,
            Err(failure) => return rejection(&state, &id, "decode", failure),
        }
    } else {
        let json_body = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
            Ok(body) => body,
            Err((status, message)) => {
                return with_request_id(http::error(Protocol::Chat, status, message), &id);
            }
        };
        match parse_json_edit_payload(json_body, max_encoded_bytes) {
            Ok(parsed) => parsed,
            Err(failure) => return rejection(&state, &id, "decode", failure),
        }
    };

    let config = state.runtime.config().clone();
    let max_images = config.contract.vision.max_images;
    if max_images > 0 && raw_images.len() > max_images {
        return rejection(
            &state,
            &id,
            "decode",
            Error::admission(
                AdmissionError::Invalid,
                format!(
                    "input image count {} exceeds maximum of {max_images}",
                    raw_images.len()
                ),
            ),
        );
    }
    if let Err(error) = processor.check_batch(raw_images.len(), 0) {
        return rejection(
            &state,
            &id,
            "decode",
            error.admission_context(AdmissionError::Image),
        );
    }

    let decoded = match decode_request(
        body_value,
        &config.contract,
        &state.capabilities,
        state.ingress_capacity,
    ) {
        Ok(decoded) => decoded,
        Err(failure) => return rejection(&state, &id, "decode", failure),
    };

    let extra_ingress = if decoded.n > 1 {
        match state
            .ingress_slots
            .clone()
            .try_acquire_many_owned((decoded.n - 1) as u32)
        {
            Ok(permits) => Some(permits),
            Err(_) => {
                state
                    .runtime
                    .metrics()
                    .admission_rejected(super::metrics::AdmissionLimit::HttpSlots);
                return with_request_id(
                    http::error(
                        Protocol::Chat,
                        StatusCode::TOO_MANY_REQUESTS,
                        "native generation admission is full",
                    ),
                    &id,
                );
            }
        }
    } else {
        None
    };

    let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
        return with_request_id(
            http::error(
                Protocol::Chat,
                StatusCode::SERVICE_UNAVAILABLE,
                "server is shutting down",
            ),
            &id,
        );
    };

    let frontend = state.frontend.clone();
    let capabilities = state.capabilities.clone();
    let prompt_text = decoded.prompt.clone();
    let explicit_size = decoded.explicit_size;
    let initial_resolution_index = decoded.resolution_index;
    let initial_size_label = decoded.size_label.clone();

    let prepared_result = tokio::task::spawn_blocking(move || -> Result<PreparedEditInputs> {
        let _permit = frontend_permit;
        let decoded_images: Vec<RgbImage> = raw_images
            .iter()
            .map(|payload| decode_raw_image(&processor, payload))
            .collect::<Result<Vec<_>>>()?;

        let (resolution_index, size_label) = if explicit_size {
            (initial_resolution_index, initial_size_label)
        } else {
            let first = &decoded_images[0];
            let source_size = format!("{}x{}", first.width(), first.height());
            resolve_size(&capabilities, Some(&source_size))?
        };

        let rendered_cond = render_edit_prompt(&frontend, decoded_images.len(), &prompt_text)
            .map_err(|error| error.admission_context(AdmissionError::Invalid))?;

        let max_prompt_tokens = catalog
            .max_prompt_tokens()
            .min(config.limits.max_sequence_tokens);
        let base_tokens = rendered_cond.token_ids.len();
        let headroom = if max_prompt_tokens >= 256 {
            64
        } else {
            max_prompt_tokens / 8
        };
        let reserved = base_tokens.saturating_add(headroom);
        let max_patch_cap = catalog
            .vision_graphs
            .last()
            .map(|&(_, cap)| cap)
            .or_else(|| config.contract.vision.patch_capacities.last().copied())
            .unwrap_or(0);
        let mut available_image_tokens = max_prompt_tokens
            .saturating_sub(reserved)
            .min(config.contract.vision.features_per_request);

        let build_inputs = |fitted: Vec<RgbImage>| -> Result<crate::model::PreparedInput> {
            let shared_inputs: Vec<ImageInput> = fitted
                .into_iter()
                .map(|img| -> Result<ImageInput> {
                    let description = processor
                        .describe_image(&img)
                        .map_err(|error| error.admission_context(AdmissionError::Image))?;
                    Ok(ImageInput {
                        description,
                        source: ImageSource::Decoded(Arc::new(img)),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            crate::model::prepare_image_inputs(
                &config,
                &frontend,
                Some(&processor),
                &rendered_cond,
                shared_inputs,
            )
            .map_err(|error| error.admission_context(AdmissionError::Invalid))
        };

        let fitted = fit_images_to_diffusion_budget(
            &processor,
            &decoded_images,
            max_patch_cap,
            available_image_tokens,
            max_prompt_tokens,
        )?;
        let mut prepared_cond = build_inputs(fitted)?;

        if prepared_cond.tokens.len() > max_prompt_tokens {
            let overshoot = prepared_cond.tokens.len() - max_prompt_tokens;
            available_image_tokens = available_image_tokens.saturating_sub(overshoot);
            let refitted = fit_images_to_diffusion_budget(
                &processor,
                &decoded_images,
                max_patch_cap,
                available_image_tokens,
                max_prompt_tokens,
            )?;
            prepared_cond = build_inputs(refitted)?;
            if prepared_cond.tokens.len() > max_prompt_tokens {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "prompt exceeds prepared diffusion token capacity of {max_prompt_tokens}"
                    ),
                ));
            }
        }

        Ok(PreparedEditInputs {
            prompt_tokens: prepared_cond.tokens,
            prompt_positions: prepared_cond.data.positions,
            vision_token_indices: prepared_cond.data.vision_token_indices,
            vision_images: prepared_cond.conditioned_inputs,
            resolution_index,
            size_label,
        })
    })
    .await;

    let prepared = match prepared_result {
        Ok(Ok(prepared)) => prepared,
        Ok(Err(error)) => return rejection(&state, &id, "prepare", error),
        Err(_) => {
            return rejection(
                &state,
                &id,
                "prepare",
                Error::execution(ExecutionError::Worker, "frontend image preparation worker failed"),
            );
        }
    };

    let input_vocab = state.runtime.config().contract.input_vocabulary;
    if prepared
        .prompt_tokens
        .iter()
        .any(|&t| (t as usize) >= input_vocab)
    {
        return rejection(
            &state,
            &id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt token exceeds model input vocabulary",
            ),
        );
    }

    let mut requests = Vec::with_capacity(decoded.n);
    for i in 0..decoded.n {
        let seed = match decoded.seed {
            Some(base) => base.wrapping_add(i as u64),
            None => os_random_seed(),
        };
        requests.push(DiffusionRequest {
            prompt_tokens: prepared.prompt_tokens.clone(),
            prompt_positions: prepared.prompt_positions.clone(),
            vision_token_indices: prepared.vision_token_indices.clone(),
            vision_images: prepared.vision_images.clone(),
            resolution_index: prepared.resolution_index,
            total_steps: decoded.total_steps,
            seed,
            core_parameters: decoded.core_parameters.clone(),
        });
    }

    let generations = match state.generate_diffusion(requests) {
        Ok(generations) => generations,
        Err(failure) => return rejection(&state, &id, "admission", failure),
    };

    if decoded.stream {
        stream_response(
            id,
            "image_edit",
            generations,
            decoded.output_format,
            decoded.output_compression,
            prepared.size_label,
            ingress,
            extra_ingress,
        )
    } else {
        json_response(
            &state,
            id,
            generations,
            decoded.output_format,
            decoded.output_compression,
            prepared.size_label,
            ingress,
            extra_ingress,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn json_response(
    state: &HttpState,
    id: String,
    generations: Vec<DiffusionGeneration>,
    output_format: OutputFormat,
    output_compression: u8,
    size_label: String,
    _ingress: Arc<OwnedSemaphorePermit>,
    _extra_ingress: Option<OwnedSemaphorePermit>,
) -> Response {
    let count = generations.len();
    let mut active: Vec<Option<DiffusionGeneration>> =
        generations.into_iter().map(Some).collect();
    let mut encoded: Vec<Option<String>> = vec![None; count];
    let mut remaining = count;
    let mut encode_tasks = futures_util::stream::FuturesUnordered::new();

    // Poll children concurrently so images begin encoding on CPU workers as soon as each decodes.
    while remaining > 0 || !encode_tasks.is_empty() {
        tokio::select! {
            biased;
            Some(encoded_result) = encode_tasks.next(), if !encode_tasks.is_empty() => {
                match encoded_result {
                    Ok((idx, Ok(b64))) => {
                        encoded[idx] = Some(b64);
                    }
                    Ok((_, Err(err))) => {
                        drop(active);
                        return rejection(state, &id, "encode", err);
                    }
                    Err(_) => {
                        drop(active);
                        return rejection(
                            state,
                            &id,
                            "encode",
                            Error::execution(ExecutionError::Worker, "image encoding worker failed"),
                        );
                    }
                }
            }
            Some((idx, event)) = next_optional_generation_event(&mut active), if remaining > 0 => {
                match event {
                    Some(DiffusionEvent::Progress { .. }) => {}
                    Some(DiffusionEvent::Completed(image)) => {
                        remaining -= 1;
                        active[idx] = None;
                        encode_tasks.push(tokio::task::spawn_blocking(move || {
                            (idx, encode_image_b64(&image, output_format, output_compression))
                        }));
                    }
                    Some(DiffusionEvent::CompletedVideo(_)) => {
                        drop(active);
                        return rejection(
                            state,
                            &id,
                            "generation",
                            Error::execution(
                                ExecutionError::Completion,
                                "image generation received unexpected video output",
                            ),
                        );
                    }
                    Some(DiffusionEvent::Error(err)) => {
                        drop(active);
                        return rejection(state, &id, "generation", err);
                    }
                    None => {
                        let err = active[idx]
                            .take()
                            .map(|g| g.failure())
                            .unwrap_or_else(|| {
                                Error::execution(
                                    ExecutionError::Worker,
                                    "diffusion worker closed without completing the image",
                                )
                            });
                        drop(active);
                        return rejection(state, &id, "generation", err);
                    }
                }
            }
        }
    }

    let mut data = Vec::with_capacity(encoded.len());
    for item in encoded {
        let Some(b64) = item else {
            return rejection(
                state,
                &id,
                "encode",
                Error::execution(
                    ExecutionError::Worker,
                    "diffusion image completed without encoded payload",
                ),
            );
        };
        data.push(json!({ "b64_json": b64 }));
    }
    let body = json!({
        "created": unix_timestamp_secs(),
        "data": data,
        "output_format": output_format.as_str(),
        "size": size_label,
    });
    with_request_id(Json(body).into_response(), &id)
}

#[allow(clippy::too_many_arguments)]
fn stream_response(
    id: String,
    event_prefix: &'static str,
    generations: Vec<DiffusionGeneration>,
    output_format: OutputFormat,
    output_compression: u8,
    size_label: String,
    ingress: Arc<OwnedSemaphorePermit>,
    extra_ingress: Option<OwnedSemaphorePermit>,
) -> Response {
    let stream = async_stream::stream! {
        let _ingress = ingress;
        let _extra_ingress = extra_ingress;
        let mut active: Vec<Option<DiffusionGeneration>> =
            generations.into_iter().map(Some).collect();
        let mut remaining = active.len();

        while remaining > 0 {
            let Some((idx, event)) = next_optional_generation_event(&mut active).await else {
                break;
            };
            match event {
                Some(DiffusionEvent::Progress { step, total_steps }) => {
                    let event_name = format!("{event_prefix}.progress");
                    let payload = json!({
                        "type": event_name,
                        "index": idx,
                        "step": step,
                        "total_steps": total_steps,
                    });
                    yield Ok::<SseEvent, Infallible>(
                        SseEvent::default()
                            .event(event_name)
                            .data(payload.to_string()),
                    );
                }
                Some(DiffusionEvent::Completed(image)) => {
                    active[idx] = None;
                    remaining -= 1;
                    let encoded = tokio::task::spawn_blocking(move || {
                        encode_image_b64(&image, output_format, output_compression)
                    })
                    .await;
                    match encoded {
                        Ok(Ok(b64)) => {
                            let event_name = format!("{event_prefix}.completed");
                            let payload = json!({
                                "type": event_name,
                                "index": idx,
                                "b64_json": b64,
                                "created_at": unix_timestamp_secs(),
                                "size": size_label,
                                "output_format": output_format.as_str(),
                            });
                            yield Ok(
                                SseEvent::default()
                                    .event(event_name)
                                    .data(payload.to_string()),
                            );
                        }
                        Ok(Err(err)) => {
                            let payload = Protocol::Chat.failure(&err);
                            yield Ok(
                                SseEvent::default()
                                    .event("error")
                                    .data(payload.to_string()),
                            );
                            break;
                        }
                        Err(_) => {
                            let err = Error::execution(
                                ExecutionError::Worker,
                                "image encoding worker failed",
                            );
                            let payload = Protocol::Chat.failure(&err);
                            yield Ok(
                                SseEvent::default()
                                    .event("error")
                                    .data(payload.to_string()),
                            );
                            break;
                        }
                    }
                }
                Some(DiffusionEvent::CompletedVideo(_)) => {
                    let err = Error::execution(
                        ExecutionError::Completion,
                        "image generation received unexpected video output",
                    );
                    let payload = Protocol::Chat.failure(&err);
                    yield Ok(
                        SseEvent::default()
                            .event("error")
                            .data(payload.to_string()),
                    );
                    break;
                }
                Some(DiffusionEvent::Error(err)) => {
                    let payload = Protocol::Chat.failure(&err);
                    yield Ok(
                        SseEvent::default()
                            .event("error")
                            .data(payload.to_string()),
                    );
                    break;
                }
                None => {
                    let err = active[idx]
                        .take()
                        .map(|g| g.failure())
                        .unwrap_or_else(|| {
                            Error::execution(
                                ExecutionError::Worker,
                                "diffusion worker closed without completing the image",
                            )
                        });
                    let payload = Protocol::Chat.failure(&err);
                    yield Ok(
                        SseEvent::default()
                            .event("error")
                            .data(payload.to_string()),
                    );
                    break;
                }
            }
        }
    };

    with_request_id(
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response(),
        &id,
    )
}

async fn next_optional_generation_event(
    generations: &mut [Option<DiffusionGeneration>],
) -> Option<(usize, Option<DiffusionEvent>)> {
    use std::task::Poll;
    std::future::poll_fn(|cx| {
        let mut any_active = false;
        for (idx, slot) in generations.iter_mut().enumerate() {
            let Some(generation) = slot.as_mut() else {
                continue;
            };
            any_active = true;
            match generation.events.poll_recv(cx) {
                Poll::Ready(item) => return Poll::Ready(Some((idx, item))),
                Poll::Pending => {}
            }
        }
        if !any_active {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::GraphKind,
        frontend::{Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TokenizerSettings},
        model::contract::{CoreParameter, CoreParameterRange},
        scheduler::DiffusionPolicyConfig,
        server::{
            HttpState, ServingRuntime,
            diffusion_runtime::{
                DiffusionRuntime,
                tests::{
                    MockDiffusionExecutor, RecordedSubmission, test_diffusion_manifest_and_config,
                    test_diffusion_vision_manifest_and_config,
                },
            },
            router,
        },
    };
    use std::io::Cursor;
    use std::net::SocketAddr;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::{Semaphore, watch};

    fn raw_text_frontend() -> Frontend {
        let dir = std::env::temp_dir().join(format!(
            "flare-diffusion-test-tok-{}",
            os_random_seed()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0u32..128)
            .map(|i| {
                let ch = char::from(i as u8);
                (ch.to_string(), Value::from(i))
            })
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(&raw));
        std::fs::write(&tok_path, &raw).unwrap();
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::RawText,
            image_placeholder_token_id: None,
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
        };
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path.clone(),
                    sha256: digest,
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: None,
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        frontend
    }

    fn pattern_rgb(w: u32, h: u32, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        let bias = (seed & 0xff) as u8;
        for y in 0..h {
            for x in 0..w {
                out.push(((x * 13) as u8).wrapping_add(bias));
                out.push(((y * 17) as u8).wrapping_add(bias.wrapping_mul(3)));
                out.push((((x ^ y) * 7) as u8).wrapping_add(bias.wrapping_mul(5)));
            }
        }
        out
    }

    async fn diffusion_http_app(
        core_params: Vec<CoreParameter>,
    ) -> (
        SocketAddr,
        tokio::task::JoinHandle<()>,
        Arc<DiffusionRuntime>,
        Arc<Mutex<Vec<RecordedSubmission>>>,
    ) {
        diffusion_http_app_with_ingress(core_params, 8).await
    }

    async fn diffusion_http_app_with_ingress(
        core_params: Vec<CoreParameter>,
        ingress_permits: usize,
    ) -> (
        SocketAddr,
        tokio::task::JoinHandle<()>,
        Arc<DiffusionRuntime>,
        Arc<Mutex<Vec<RecordedSubmission>>>,
    ) {
        let (manifest, config) = test_diffusion_manifest_and_config(core_params);
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                64,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        MockDiffusionExecutor::new(exec_manifest, Arc::new(pattern_rgb));
                    exec.recorded = recorded_exec;
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let frontend = Arc::new(raw_text_frontend());
        let response_model = runtime.config().model_id.clone();
        let capabilities = Arc::new(runtime.capabilities().clone());
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(ingress_permits)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, serving, runtime, recorded)
    }

    fn decode_chunked(mut raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let Some(pos) = raw.windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let size_str = std::str::from_utf8(&raw[..pos]).unwrap().trim();
            let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
            raw = &raw[pos + 2..];
            if size == 0 {
                break;
            }
            out.extend_from_slice(&raw[..size]);
            raw = &raw[size + 2..];
        }
        out
    }

    async fn send_json(
        addr: SocketAddr,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, String, Vec<u8>) {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let payload = body.map(|v| v.to_string()).unwrap_or_default();
        let req = format!(
            "{method} {uri} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        let split = response
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response separator");
        let headers = String::from_utf8_lossy(&response[..split]).to_string();
        let status_code: u16 = headers
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let status = StatusCode::from_u16(status_code).unwrap();
        let raw_body = &response[split + 4..];
        let body_bytes = if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            decode_chunked(raw_body)
        } else {
            raw_body.to_vec()
        };
        (status, headers, body_bytes)
    }

    async fn send_multipart(
        addr: SocketAddr,
        uri: &str,
        boundary: &str,
        parts: &[(&str, Option<(&str, &str)>, &[u8])],
    ) -> (StatusCode, String, Vec<u8>) {
        let mut body = Vec::new();
        for &(name, file_meta, data) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            if let Some((filename, content_type)) = file_meta {
                body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
                    )
                    .as_bytes(),
                );
            } else {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
            }
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let header = format!(
            "POST {uri} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes()).await.unwrap();
        stream.write_all(&body).await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        let split = response
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response separator");
        let headers = String::from_utf8_lossy(&response[..split]).to_string();
        let status_code: u16 = headers
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let status = StatusCode::from_u16(status_code).unwrap();
        let raw_body = &response[split + 4..];
        let body_bytes = if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            decode_chunked(raw_body)
        } else {
            raw_body.to_vec()
        };
        (status, headers, body_bytes)
    }

    #[tokio::test]
    async fn json_generation_round_trips_png_jpeg_and_webp_rgb_bytes() {
        let params = vec![CoreParameter {
            name: "guidance_scale".into(),
            default_value: 4.0,
            range: Some(CoreParameterRange { min: 1.0, max: 20.0 }),
        }];
        let (addr, serving, runtime, _recorded) = diffusion_http_app(params).await;

        let expected_rgb = pattern_rgb(16, 16, 42);

        // PNG exact RGB match (omitted/empty negative_prompt accepted)
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "cat",
                "size": "16x16",
                "output_format": "png",
                "seed": 42,
                "num_inference_steps": 3,
                "guidance_scale": 6.5,
                "negative_prompt": ""
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["output_format"], "png");
        assert_eq!(body["size"], "16x16");
        let raw_png = base64::engine::general_purpose::STANDARD
            .decode(body["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let decoder = png::Decoder::new(Cursor::new(raw_png));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded_png = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_png).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        assert_eq!(&decoded_png[..info.buffer_size()], expected_rgb.as_slice());

        // WebP lossless exact RGB match
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "cat",
                "size": "16x16",
                "output_format": "webp",
                "seed": 42,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["output_format"], "webp");
        let raw_webp = base64::engine::general_purpose::STANDARD
            .decode(body["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(raw_webp)).unwrap();
        assert_eq!(decoder.dimensions(), (16, 16));
        let mut decoded_webp = vec![0u8; decoder.output_buffer_size().unwrap()];
        decoder.read_image(&mut decoded_webp).unwrap();
        assert_eq!(decoded_webp, expected_rgb);

        // JPEG valid decodable RGB at specified quality
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "cat",
                "size": "32x16",
                "output_format": "jpeg",
                "output_compression": 95,
                "seed": 42,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["output_format"], "jpeg");
        assert_eq!(body["size"], "32x16");
        let raw_jpg = base64::engine::general_purpose::STANDARD
            .decode(body["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut decompressor = turbojpeg::Decompressor::new().unwrap();
        let header = decompressor.read_header(&raw_jpg).unwrap();
        assert_eq!((header.width, header.height), (32, 16));
        let mut decoded_jpg = turbojpeg::Image {
            pixels: vec![0u8; header.width * header.height * 3],
            width: header.width,
            pitch: header.width * 3,
            height: header.height,
            format: turbojpeg::PixelFormat::RGB,
        };
        decompressor.decompress(&raw_jpg, decoded_jpg.as_deref_mut()).unwrap();
        let expected_32 = pattern_rgb(32, 16, 42);
        let max_diff = decoded_jpg
            .pixels
            .iter()
            .zip(&expected_32)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max_diff < 20, "JPEG round-trip max pixel error {max_diff} too large");

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn sse_streaming_emits_ordered_progress_then_completed() {
        let (addr, serving, runtime, _) = diffusion_http_app(Vec::new()).await;
        let (status, headers, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "sun",
                "size": "16x16",
                "stream": true,
                "seed": 99,
                "num_inference_steps": 4
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers.to_ascii_lowercase().contains("text/event-stream"));
        let text = String::from_utf8(bytes).unwrap();
        let mut events: Vec<(String, Value)> = Vec::new();
        for block in text.split("\n\n") {
            let mut event_name = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event:") {
                    event_name = v.trim().to_owned();
                } else if let Some(v) = line.strip_prefix("data:") {
                    data.push_str(v.trim());
                }
            }
            if !event_name.is_empty() && !data.is_empty() {
                events.push((event_name, serde_json::from_str(&data).unwrap()));
            }
        }
        assert_eq!(events.len(), 5, "expected 4 progress + 1 completed: {events:?}");
        for step in 1..=4u64 {
            let (name, payload) = &events[(step - 1) as usize];
            assert_eq!(name, "image_generation.progress");
            assert_eq!(payload["type"], "image_generation.progress");
            assert_eq!(payload["index"], 0);
            assert_eq!(payload["step"], step);
            assert_eq!(payload["total_steps"], 4);
        }
        let (name, completed) = &events[4];
        assert_eq!(name, "image_generation.completed");
        assert_eq!(completed["type"], "image_generation.completed");
        assert_eq!(completed["index"], 0);
        assert_eq!(completed["size"], "16x16");
        assert_eq!(completed["output_format"], "png");
        let raw = base64::engine::general_purpose::STANDARD
            .decode(completed["b64_json"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(Cursor::new(raw)).read_info().unwrap();
        let mut decoded = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded).unwrap();
        assert_eq!(&decoded[..info.buffer_size()], pattern_rgb(16, 16, 99).as_slice());

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn batched_generation_extra_slot_rejection_counts_http_slots() {
        let (addr, serving, runtime, _) = diffusion_http_app_with_ingress(Vec::new(), 2).await;
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "cat",
                "size": "16x16",
                "n": 3,
                "num_inference_steps": 1
            })),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["message"], "native generation admission is full");
        let text = runtime.metrics().render();
        assert!(text.contains(
            "\nflare_admission_rejections_total{reason=\"http_slots\"} 1\n"
        ));
        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn multi_image_n2_increments_deterministic_seed_and_preserves_order() {
        let (addr, serving, runtime, recorded) = diffusion_http_app(Vec::new()).await;
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "twin",
                "n": 2,
                "seed": 1000,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let data = body["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);

        for (i, expected_seed) in [(0usize, 1000u64), (1usize, 1001u64)] {
            let raw = base64::engine::general_purpose::STANDARD
                .decode(data[i]["b64_json"].as_str().unwrap())
                .unwrap();
            let mut reader = png::Decoder::new(Cursor::new(raw)).read_info().unwrap();
            let mut decoded = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut decoded).unwrap();
            assert_eq!(
                &decoded[..info.buffer_size()],
                pattern_rgb(16, 16, expected_seed).as_slice()
            );
        }

        // Verify both seeds were uploaded to DiffusionEncode.
        let encode_seeds: Vec<u64> = recorded
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.kind == GraphKind::DiffusionEncode)
            .map(|s| i64::from_le_bytes(s.uploads["sampling_seed"][0..8].try_into().unwrap()) as u64)
            .collect();
        assert_eq!(encode_seeds, vec![1000, 1001]);

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn explicit_rejections_and_models_metadata_on_diffusion_core() {
        let params = vec![CoreParameter {
            name: "guidance_scale".into(),
            default_value: 4.0,
            range: Some(CoreParameterRange { min: 1.0, max: 20.0 }),
        }];
        let (addr, serving, runtime, _) = diffusion_http_app(params).await;

        // Malformed sizes fail admission; non-exact WxH sizes snap to the closest prepared variant.
        for bad_size in ["not-a-size", "0x1024", "1024"] {
            let (status, _, bytes) = send_json(
                addr,
                "POST",
                "/v1/images/generations",
                Some(json!({ "prompt": "a", "size": bad_size })),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "size={bad_size}");
            let msg = serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["message"]
                .as_str()
                .unwrap()
                .to_owned();
            assert!(msg.contains("16x16") && msg.contains("32x16"), "msg={msg}");
        }
        // "auto" selects the default variant and non-exact WxH snaps by aspect ratio + scale.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "size": "auto" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["size"], "16x16");

        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "size": "1536x1024" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["size"], "32x16");

        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "size": "999x999" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["size"], "16x16");

        // Out-of-range num_inference_steps
        let (status, _, _) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "num_inference_steps": 999 })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // Non-empty negative_prompt -> 400 unsupported_feature.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "negative_prompt": "ugly" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err["error"]["code"], "unsupported_feature");
        assert_eq!(err["error"]["message"], "negative_prompt is not supported");

        // Undeclared top-level true_cfg_scale -> 400 unsupported_feature
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "true_cfg_scale": 3.0 })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );

        // Conflicting guidance_scale between top-level and core_parameters -> 400
        let (status, _, _) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "a",
                "guidance_scale": 5.0,
                "core_parameters": { "guidance_scale": 7.0 }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // response_format: "url" -> 400 unsupported_feature
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "a", "response_format": "url" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );

        // Text-generation routes on diffusion core -> 400 unsupported_feature
        for (path, payload) in [
            ("/v1/chat/completions", json!({"model": "org/test-diffusion", "messages": [{"role": "user", "content": "hi"}]})),
            ("/v1/completions", json!({"model": "org/test-diffusion", "prompt": "hi"})),
            ("/v1/messages", json!({"model": "org/test-diffusion", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})),
            ("/v1/responses", json!({"model": "org/test-diffusion", "input": "hi"})),
            ("/v1/systemone", json!({"model": "org/test-diffusion", "questions": []})),
            ("/v1/decisions", json!({"model": "org/test-diffusion", "questions": []})),
        ] {
            let (status, _, bytes) = send_json(addr, "POST", path, Some(payload)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "path={path}");
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            if path != "/v1/messages" {
                assert_eq!(body["error"]["code"], "unsupported_feature", "path={path}");
            }
        }

        // GET /v1/models advertises diffusion metadata
        let (status, _, bytes) = send_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(status, StatusCode::OK);
        let models_json: Value = serde_json::from_slice(&bytes).unwrap();
        let card = &models_json["data"][0];
        assert_eq!(card["permission"][0]["allow_sampling"], false);
        assert_eq!(card["permission"][0]["allow_logprobs"], false);
        assert_eq!(card["flare"]["input_modalities"], json!(["text"]));
        assert_eq!(card["flare"]["output_modalities"], json!(["image"]));
        assert_eq!(
            card["architecture"],
            json!({
                "modality": "text->image",
                "input_modalities": ["text"],
                "output_modalities": ["image"],
            })
        );
        assert!(card["flare"].get("modalities").is_none());
        assert_eq!(card["flare"]["resolutions"], json!(["16x16", "32x16"]));
        assert_eq!(card["flare"]["default_resolution"], "16x16");
        assert!(card["flare"].get("default_steps").is_none());
        assert!(card["flare"].get("min_steps").is_none());
        assert!(card["flare"].get("max_steps").is_none());
        assert_eq!(card["flare"]["steps"], json!({"default": 4, "min": 1, "max": 16}));
        assert!(card["flare"].get("negative_prompt").is_none());
        assert_eq!(card["flare"]["core_parameters"][0]["name"], "guidance_scale");

        // GET /v1/model/info advertises image_generation mode and /v1/images/generations endpoint
        let (status, _, bytes) = send_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(status, StatusCode::OK);
        let info_json: Value = serde_json::from_slice(&bytes).unwrap();
        let entry = &info_json["data"][0];
        assert_eq!(entry["model_info"]["mode"], "image_generation");
        assert_eq!(
            entry["model_info"]["supported_endpoints"],
            json!(["/v1/images/generations"])
        );
        assert_eq!(entry["model_info"]["supports_vision"], false);
        assert_eq!(
            entry["model_info"]["supported_sizes"],
            json!(["16x16", "32x16"])
        );
        assert_eq!(entry["model_info"]["default_size"], "16x16");

        serving.abort();
        runtime.close();
    }

    #[test]
    fn diffusion_bootstrap_loads_zero_kv_config_and_rejects_llm_only_options() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let dir = std::env::temp_dir().join(format!(
            "flare-diffusion-bootstrap-{}",
            os_random_seed()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(&raw));
        std::fs::write(&tok_path, &raw).unwrap();

        let base_config = json!({
            "model_id": config.model_id,
            "identity": "42".repeat(32),
            "model_contract": config.contract,
            "max_sequence_tokens": config.prepared_sequence_tokens,
            "prefill_chunk_size": 0,
            "pages": 0,
            "state_rows": config.limits.request_slots,
            "snapshots": 0,
            "page_tokens": 0,
            "frontend": {
                "prompt_encoder": 4,
                "tokenizer": {},
                "eos_token_ids": [],
            },
            "assets": {
                "tokenizer": {
                    "path": tok_path.to_str().unwrap(),
                    "sha256": digest,
                }
            },
            "scheduler_policy": "throughput",
        });

        let loaded = crate::server::Bootstrap::load(&base_config.to_string(), &manifest).unwrap();
        assert!(loaded.model.contract.is_diffusion());
        assert_eq!(loaded.model.limits.pages, 0);
        assert_eq!(loaded.model.max_new_tokens, 0);

        for (key, val) in [
            ("thinking_token_budget", json!(512)),
            ("mtp_adaptive_verification_alpha", json!(0.25)),
            ("scheduler_terminal_value", json!(1.0)),
            ("scheduler_checkpoint_extra_work_fraction", json!(0.1)),
            ("sleep_on_idle_seconds", json!(60)),
            ("wake_on_request", json!(true)),
        ] {
            let mut bad = base_config.clone();
            bad[key] = val;
            let err = crate::server::Bootstrap::load(&bad.to_string(), &manifest)
                .err()
                .expect(key);
            assert!(
                err.to_string().contains("not supported for diffusion"),
                "{key}: {err}"
            );
        }
        let mut wake_false = base_config.clone();
        wake_false["wake_on_request"] = json!(false);
        assert!(crate::server::Bootstrap::load(&wake_false.to_string(), &manifest).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_size_snaps_to_closest_aspect_ratio_and_scale() {
        use crate::model::{ImageOutputVariant, Modality, contract::OutputKind};

        let make_caps = |variants: &[(u32, u32, bool)]| CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: vec![Modality::Image],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            iteration_bounds: None,
            video_outputs: Vec::new(),
            audio_outputs: Vec::new(),
            speech: None,
            image_outputs: variants
                .iter()
                .enumerate()
                .map(|(i, &(width, height, default_variant))| ImageOutputVariant {
                    graph_name: format!("decode_{width}x{height}"),
                    graph_index: i,
                    buffer: format!("rgb_{width}x{height}"),
                    kind: OutputKind::ImageRgbU8,
                    width,
                    height,
                    patch_tokens: 256,
                    default_variant,
                })
                .collect(),
        };

        let caps = make_caps(&[
            (1024, 1024, true),
            (1280, 720, false),
            (720, 1280, false),
        ]);
        for (req, expected) in [
            (None, "1024x1024"),
            (Some("auto"), "1024x1024"),
            (Some("AUTO"), "1024x1024"),
            (Some("1024x1024"), "1024x1024"),
            (Some("1280X720"), "1280x720"),
            (Some("1536x1024"), "1280x720"),
            (Some("1024x1536"), "720x1280"),
            (Some("1792x1024"), "1280x720"),
            (Some("1024x1792"), "720x1280"),
            (Some("512x512"), "1024x1024"),
            (Some("1000x950"), "1024x1024"),
            (Some("1920x1080"), "1280x720"),
            (Some("1080x1920"), "720x1280"),
        ] {
            let (_, label) = resolve_size(&caps, req).unwrap();
            assert_eq!(label, expected, "req={req:?}");
        }

        // Same aspect ratio picks the closer resolution scale.
        let multi_scale = make_caps(&[(512, 512, false), (1024, 1024, true)]);
        assert_eq!(resolve_size(&multi_scale, Some("512x512")).unwrap().1, "512x512");
        assert_eq!(resolve_size(&multi_scale, Some("600x600")).unwrap().1, "512x512");
        assert_eq!(resolve_size(&multi_scale, Some("768x768")).unwrap().1, "1024x1024");

        // Malformed dimensions still fail admission.
        for bad in ["", "invalid", "1024", "0x1024", "1024x0", "-5x10"] {
            assert!(resolve_size(&caps, Some(bad)).is_err(), "bad={bad:?}");
        }
    }

    fn omni_jinja_frontend() -> Frontend {
        let dir = std::env::temp_dir().join(format!("flare-omni-test-tok-{}", os_random_seed()));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let tpl_path = dir.join("chat_template.jinja");
        let vocab: tokenizers::models::bpe::Vocab = (0u32..128)
            .map(|b| {
                let ch = match b {
                    33..=126 => char::from_u32(b).unwrap(),
                    0..=32 => char::from_u32(256 + b).unwrap(),
                    _ => char::from_u32(256 + 33).unwrap(),
                };
                (ch.to_string(), b)
            })
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([
                tokenizers::AddedToken::from("<|assistant|>", true),
                tokenizers::AddedToken::from("<|eos|>", true),
            ])
            .unwrap();
        let raw_tok = tokenizer.to_string(false).unwrap().into_bytes();
        let raw_tpl = b"{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";
        use sha2::{Digest, Sha256};
        let tok_digest = format!("{:x}", Sha256::digest(&raw_tok));
        let tpl_digest = format!("{:x}", Sha256::digest(raw_tpl));
        std::fs::write(&tok_path, &raw_tok).unwrap();
        std::fs::write(&tpl_path, raw_tpl).unwrap();
        let eos_id = tokenizer.token_to_id("<|eos|>").unwrap();
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: vec![eos_id],
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
        };
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path.clone(),
                    sha256: tok_digest,
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: Some(crate::frontend::Asset {
                    path: tpl_path.clone(),
                    sha256: tpl_digest,
                    range: None,
                }),
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        frontend
    }

    fn omni_manifest_and_config(max_active: usize) -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        use crate::execution::{
            BufferDescriptor, Dtype, GraphDescriptor, InputBinding, OutputReadback, SamplingMode,
        };
        use crate::model::{
            SamplingParameters,
            contract::{
                GraphContract, GraphOperation, InputIndexing, IterationBounds, OutputBinding,
                OutputKind, ValueBinding, ValueSource,
            },
        };
        use crate::scheduler::SchedulerLimits;

        let mut config = crate::model::ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 256,
            contract: crate::model::testing::metadata(),
            identity: [1; 32],
            model_id: "omni-test-core".into(),
            limits: SchedulerLimits {
                request_slots: max_active.next_power_of_two(),
                max_active,
                max_sequence_tokens: 256,
                prefill_chunk_size: 64,
                pages: 32,
                snapshots: 16,
            },
            eos_token_ids: vec![129],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters {
                top_k: -1,
                ..SamplingParameters::default()
            },
            max_new_tokens: 64,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 64,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        config.contract.vocabulary = 130;
        config.contract.input_vocabulary = 130;
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.assistant_marker = "<|assistant|>".into();
        config.contract.iteration_bounds = Some(IterationBounds {
            min_steps: 1,
            max_steps: 16,
            default_steps: 3,
        });
        config.contract.graphs.retain(|g| {
            !matches!(g.kind, GraphOperation::Speculative)
                && g.graph
                    .split('-')
                    .nth(1)
                    .and_then(|b| b.parse::<usize>().ok())
                    .is_none_or(|b| b <= config.limits.request_slots)
        });
        for g in &mut config.contract.graphs {
            g.inputs.retain(|b| {
                !matches!(
                    b.source,
                    ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                        | ValueSource::PromptPosition
                )
            });
            if g.kind.is_text_forward() {
                g.outputs.push(OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                });
            }
        }

        let mut manifest = crate::model::testing::manifest(&config);
        manifest.max_active = max_active;
        let slots = manifest.request_capacity();

        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| {
            let elem_count: usize = shape.iter().product();
            let nbytes = elem_count * dtype.size();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            let desc = BufferDescriptor {
                name: name.into(),
                address: next_addr,
                nbytes,
                dtype,
                shape,
                strides,
            };
            next_addr = (next_addr + nbytes).next_multiple_of(8);
            manifest.buffers.push(desc);
        };
        add_buf("diff_live_rows", Dtype::Int32, vec![1]);
        add_buf("diff_row_slot_ids", Dtype::Int32, vec![slots]);
        add_buf("diff_row_generations", Dtype::Int64, vec![slots]);
        add_buf("diff_row_state_rows", Dtype::Int32, vec![slots]);
        add_buf("diff_prompt_tokens", Dtype::Int32, vec![64]);
        add_buf("diff_query_lengths", Dtype::Int32, vec![slots]);
        add_buf("diff_step_index", Dtype::Int32, vec![slots]);
        add_buf("diff_step_count", Dtype::Int32, vec![slots]);
        add_buf("diff_sampling_seed", Dtype::Int64, vec![slots]);
        add_buf("diff_rgb_out", Dtype::Uint8, vec![1, 16, 16, 3]);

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
        let mut diff_host_offsets = std::collections::HashMap::new();
        let mut next_host_offset = manifest.input_frame_bytes.next_multiple_of(8);
        for name in [
            "diff_live_rows",
            "diff_row_slot_ids",
            "diff_row_generations",
            "diff_row_state_rows",
            "diff_prompt_tokens",
            "diff_query_lengths",
            "diff_step_index",
            "diff_step_count",
            "diff_sampling_seed",
        ] {
            let nbytes = manifest.buffer(name).unwrap().nbytes;
            diff_host_offsets.insert(name.to_owned(), next_host_offset);
            next_host_offset = (next_host_offset + nbytes).next_multiple_of(8);
        }
        manifest.input_frame_bytes = next_host_offset;

        let make_input_binding =
            |buf_name: &str, manifest_ref: &crate::execution::ExecutionManifest| {
                let buf = manifest_ref.buffer(buf_name).unwrap();
                InputBinding {
                    buffer_name: buf_name.into(),
                    host_offset: diff_host_offsets[buf_name],
                    nbytes: buf.nbytes,
                }
            };
        let make_val = |buf: &str, source: ValueSource, indexing: InputIndexing, padding: i64| ValueBinding {
            buffer: buf.into(),
            source,
            indexing,
            value_offset: 0,
            padding,
            tensor: String::new(),
            parameter: String::new(),
        };

        let mut push_diff_graph = |name: &str,
                                   kind: GraphKind,
                                   op: GraphOperation,
                                   batch: usize,
                                   tokens: usize,
                                   inputs: Vec<ValueBinding>,
                                   readbacks: Vec<OutputReadback>,
                                   outputs: Vec<OutputBinding>| {
            let mut input_bindings = vec![frame_binding.clone(), seq_binding.clone()];
            for b in &inputs {
                input_bindings.push(make_input_binding(&b.buffer, &manifest));
            }
            let handle = manifest.graphs.len() + 1;
            manifest.graphs.push(GraphDescriptor {
                grammar_delivery: false,
                name: name.into(),
                kind,
                sampling_mode: SamplingMode::General,
                handle,
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                confidence_width: 0,
                draft_tokens: 0,
                estimated_duration_ns: 1000,
                input_bindings,
                tuned_bindings: Vec::new(),
                output_bindings: readbacks,
            });
            config.contract.graphs.push(GraphContract {
                graph: name.into(),
                kind: op,
                inputs,
                state: Vec::new(),
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs,
            });
        };

        let common_diff_inputs = || {
            vec![
                make_val("diff_live_rows", ValueSource::LiveRows, InputIndexing::Scalar, 0),
                make_val("diff_row_slot_ids", ValueSource::RequestSlot, InputIndexing::SubmissionRow, -1),
                make_val("diff_row_generations", ValueSource::RequestGeneration, InputIndexing::SubmissionRow, 0),
                make_val("diff_row_state_rows", ValueSource::LiveStateRow, InputIndexing::SubmissionRow, 0),
            ]
        };

        let mut enc_inputs = common_diff_inputs();
        enc_inputs.push(make_val("diff_prompt_tokens", ValueSource::PromptToken, InputIndexing::PackedToken, 0));
        enc_inputs.push(make_val("diff_query_lengths", ValueSource::QueryLength, InputIndexing::SubmissionRow, 0));
        enc_inputs.push(make_val("diff_sampling_seed", ValueSource::SamplingSeed, InputIndexing::SubmissionRow, 0));
        push_diff_graph(
            "diffusion_encode_64",
            GraphKind::DiffusionEncode,
            GraphOperation::DiffusionEncode,
            1,
            64,
            enc_inputs,
            Vec::new(),
            Vec::new(),
        );

        for batch in 1..=slots.min(2) {
            let mut den_inputs = common_diff_inputs();
            den_inputs.push(make_val("diff_step_index", ValueSource::DiffusionStepIndex, InputIndexing::SubmissionRow, 0));
            den_inputs.push(make_val("diff_step_count", ValueSource::DiffusionStepCount, InputIndexing::SubmissionRow, 0));
            den_inputs.push(make_val("diff_sampling_seed", ValueSource::SamplingSeed, InputIndexing::SubmissionRow, 0));
            push_diff_graph(
                &format!("diffusion_denoise_b{batch}_t64"),
                GraphKind::DiffusionDenoise,
                GraphOperation::DiffusionDenoise,
                batch,
                64,
                den_inputs,
                Vec::new(),
                Vec::new(),
            );
        }

        let dec_inputs = common_diff_inputs();
        push_diff_graph(
            "diffusion_decode_16x16",
            GraphKind::DiffusionDecode,
            GraphOperation::DiffusionDecode,
            1,
            64,
            dec_inputs,
            vec![OutputReadback {
                buffer_name: "diff_rgb_out".into(),
                rank_zero_only: true,
            }],
            vec![OutputBinding {
                buffer: "diff_rgb_out".into(),
                kind: OutputKind::ImageRgbU8,
                rate_hz: 0,
                default_variant: true,
            }],
        );

        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        manifest.validate().unwrap();
        config.contract.validate(&manifest).unwrap();
        crate::model::catalog::validate(&config, &manifest).unwrap();
        (manifest, config)
    }

    #[derive(Clone, Debug)]
    struct OmniRecordedStep {
        kind: GraphKind,
        slots: Vec<usize>,
        guidance_scales: Vec<f32>,
        vision_num_patches: Option<i32>,
        vision_feature_slot: Option<i32>,
        vision_token_indices: Option<Vec<i32>>,
        prompt_positions: Option<Vec<[i64; 3]>>,
    }

    #[derive(Clone, Copy, Default)]
    struct MockTextSlot {
        consumed: i64,
        generated: i64,
        max_new_tokens: i64,
        finished: bool,
    }

    struct MockOmniExecutor {
        manifest: crate::execution::ExecutionManifest,
        next_fence: u64,
        in_flight: std::collections::VecDeque<(
            crate::cache::Fence,
            usize,
            Vec<crate::execution::CompletionRecord>,
            Vec<crate::execution::BufferReadback>,
            u64,
            bool,
        )>,
        text_slots: Vec<Option<MockTextSlot>>,
        diff_slots: Vec<Option<(u64, u64)>>,
        recorded: Arc<Mutex<Vec<OmniRecordedStep>>>,
        rgb_generator: Arc<dyn Fn(u32, u32, u64) -> Vec<u8> + Send + Sync>,
        hold_gates: std::collections::HashMap<GraphKind, Arc<std::sync::atomic::AtomicBool>>,
    }

    impl MockOmniExecutor {
        fn new(
            manifest: crate::execution::ExecutionManifest,
            recorded: Arc<Mutex<Vec<OmniRecordedStep>>>,
            rgb_generator: Arc<dyn Fn(u32, u32, u64) -> Vec<u8> + Send + Sync>,
        ) -> Self {
            let cap = manifest.request_capacity();
            Self {
                manifest,
                next_fence: 1,
                in_flight: std::collections::VecDeque::new(),
                text_slots: vec![None; cap],
                diff_slots: vec![None; cap],
                recorded,
                rgb_generator,
                hold_gates: std::collections::HashMap::new(),
            }
        }
    }

    impl crate::server::runtime::RuntimeExecutor for MockOmniExecutor {
        fn manifest(&self) -> &crate::execution::ExecutionManifest {
            &self.manifest
        }

        fn can_submit_step(
            &self,
            _graph: usize,
            requires_empty_queue: bool,
            _blocks_following: bool,
        ) -> bool {
            if self.in_flight.iter().any(|entry| entry.5) {
                return false;
            }
            if requires_empty_queue {
                self.in_flight.is_empty()
            } else {
                self.in_flight.len() < 2
            }
        }

        fn next_fence(&self) -> Result<crate::cache::Fence> {
            Ok(crate::cache::Fence(self.next_fence))
        }

        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[crate::execution::Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<crate::cache::Fence>> {
            if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
                return Ok(None);
            }
            let fence = crate::cache::Fence(self.next_fence);
            self.next_fence += 1;

            let mut upload_map: std::collections::HashMap<String, Vec<u8>> =
                std::collections::HashMap::new();
            for u in uploads {
                let buf = self.manifest.buffer(u.buffer)?;
                let entry = upload_map
                    .entry(u.buffer.to_owned())
                    .or_insert_with(|| vec![0u8; buf.nbytes]);
                entry[u.offset..u.offset + u.bytes.len()].copy_from_slice(u.bytes);
            }

            let kind = self.manifest.graphs[graph].kind;
            let cap = self.manifest.request_capacity();
            let mut records = vec![crate::execution::CompletionRecord::default(); cap];
            let mut outputs = Vec::new();
            let mut active_slots = Vec::new();
            let mut guidance_scales = Vec::new();
            let mut vision_num_patches = None;
            let mut vision_feature_slot = None;
            let mut vision_token_indices = None;
            let mut prompt_positions = None;

            if kind.is_diffusion() {
                let live_rows = i32::from_le_bytes(
                    upload_map["diff_live_rows"][0..4].try_into().unwrap(),
                ) as usize;
                let slot_bytes = &upload_map["diff_row_slot_ids"];
                let gen_bytes = &upload_map["diff_row_generations"];
                let seed_bytes = upload_map.get("diff_sampling_seed");
                if kind == GraphKind::DiffusionEncode {
                    if let Some(slot_b) = upload_map.get("diff_vision_feature_slot") {
                        vision_feature_slot =
                            Some(i32::from_le_bytes(slot_b[0..4].try_into().unwrap()));
                    }
                    if let Some(idx_b) = upload_map.get("diff_vision_token_indices") {
                        let qlen = i32::from_le_bytes(
                            upload_map["diff_query_lengths"][0..4].try_into().unwrap(),
                        ) as usize;
                        vision_token_indices = Some(
                            idx_b[..qlen * 4]
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                                .collect(),
                        );
                    }
                    if let Some(pos_b) = upload_map.get("diff_prompt_positions") {
                        let qlen = i32::from_le_bytes(
                            upload_map["diff_query_lengths"][0..4].try_into().unwrap(),
                        ) as usize;
                        prompt_positions = Some(
                            pos_b[..qlen * 24]
                                .chunks_exact(24)
                                .map(|c| {
                                    [
                                        i64::from_le_bytes(c[0..8].try_into().unwrap()),
                                        i64::from_le_bytes(c[8..16].try_into().unwrap()),
                                        i64::from_le_bytes(c[16..24].try_into().unwrap()),
                                    ]
                                })
                                .collect(),
                        );
                    }
                }
                if kind == GraphKind::DiffusionDenoise
                    && let Some(guidance_bytes) = upload_map.get("diff_guidance_scale")
                {
                    for r in 0..live_rows {
                        let value = f32::from_le_bytes(
                            guidance_bytes[r * 4..r * 4 + 4].try_into().unwrap(),
                        );
                        guidance_scales.push(value);
                    }
                }
                for r in 0..live_rows {
                    let slot =
                        i32::from_le_bytes(slot_bytes[r * 4..r * 4 + 4].try_into().unwrap())
                            as usize;
                    let generation =
                        i64::from_le_bytes(gen_bytes[r * 8..r * 8 + 8].try_into().unwrap()) as u64;
                    // Physical slots must never collide with a live text request.
                    assert!(
                        self.text_slots[slot].is_none_or(|state| state.finished),
                        "diffusion graph used physical slot {slot} still held by live text"
                    );
                    self.text_slots[slot] = None;
                    let seed = seed_bytes
                        .map(|sb| {
                            i64::from_le_bytes(sb[r * 8..r * 8 + 8].try_into().unwrap()) as u64
                        })
                        .or_else(|| self.diff_slots[slot].map(|(_, s)| s))
                        .unwrap_or(0);
                    self.diff_slots[slot] = Some((generation, seed));
                    active_slots.push(slot);
                    records[slot] = crate::execution::CompletionRecord {
                        status: 1,
                        generation: generation as i64,
                        submission_sequence: fence.0 as i64,
                        ..Default::default()
                    };
                    if kind == GraphKind::DiffusionDecode {
                        let desc = &self.manifest.graphs[graph];
                        for binding in &desc.output_bindings {
                            let buf = self.manifest.buffer(&binding.buffer_name).unwrap();
                            let h = buf.shape[1] as u32;
                            let w = buf.shape[2] as u32;
                            outputs.push(crate::execution::BufferReadback {
                                buffer_name: binding.buffer_name.clone(),
                                dtype: buf.dtype,
                                shape: buf.shape.clone(),
                                bytes: (self.rgb_generator)(w, h, seed),
                            });
                        }
                        self.diff_slots[slot] = None;
                    }
                }
            } else if kind == GraphKind::Vision {
                let slot = i64::from_le_bytes(
                    upload_map["vision_slot"][0..8].try_into().unwrap(),
                ) as usize;
                let generation = i64::from_le_bytes(
                    upload_map["vision_generation"][0..8].try_into().unwrap(),
                ) as u64;
                assert!(
                    self.diff_slots[slot].is_none(),
                    "vision graph used physical slot {slot} still held by diffusion"
                );
                let patches = i32::from_le_bytes(
                    upload_map["vision_num_patches"][0..4].try_into().unwrap(),
                );
                assert!(patches > 0, "vision graph must receive positive patch count");
                vision_num_patches = Some(patches);
                if let Some(slot_b) = upload_map.get("vision_enc_feature_slot") {
                    vision_feature_slot =
                        Some(i32::from_le_bytes(slot_b[0..4].try_into().unwrap()));
                }
                active_slots.push(slot);
                let (consumed, generated) = match self.text_slots[slot] {
                    Some(state) if !state.finished => (state.consumed, state.generated),
                    _ => {
                        self.text_slots[slot] = None;
                        (0, 0)
                    }
                };
                records[slot] = crate::execution::CompletionRecord {
                    status: 1,
                    generation: generation as i64,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: consumed,
                    generated_tokens: generated,
                    token_id: -1,
                    ..Default::default()
                };
            } else {
                let (live_rows, slot_bytes, gen_bytes) = if matches!(
                    kind,
                    GraphKind::Init | GraphKind::Restore
                ) {
                    (
                        i32::from_le_bytes(
                            upload_map["admission_count"][0..4].try_into().unwrap(),
                        ) as usize,
                        &upload_map["admission_slots"],
                        &upload_map["admission_generations"],
                    )
                } else {
                    (
                        i32::from_le_bytes(upload_map["live_rows"][0..4].try_into().unwrap())
                            as usize,
                        &upload_map["row_slot_ids"],
                        &upload_map["row_generations"],
                    )
                };
                for r in 0..live_rows {
                    let slot =
                        i32::from_le_bytes(slot_bytes[r * 4..r * 4 + 4].try_into().unwrap())
                            as usize;
                    let generation =
                        i64::from_le_bytes(gen_bytes[r * 8..r * 8 + 8].try_into().unwrap()) as u64;
                    assert!(
                        self.diff_slots[slot].is_none(),
                        "text graph used physical slot {slot} still held by diffusion"
                    );
                    active_slots.push(slot);
                    match kind {
                        GraphKind::Init | GraphKind::Restore => {
                            let consumed = i64::from_le_bytes(
                                upload_map["state_expected_consumed"][r * 8..r * 8 + 8]
                                    .try_into()
                                    .unwrap(),
                            );
                            let max_new = i64::from_le_bytes(
                                upload_map["admission_max_new_tokens"][r * 8..r * 8 + 8]
                                    .try_into()
                                    .unwrap(),
                            );
                            self.text_slots[slot] = Some(MockTextSlot {
                                consumed,
                                generated: 0,
                                max_new_tokens: max_new,
                                finished: false,
                            });
                            records[slot] = crate::execution::CompletionRecord {
                                status: 1,
                                generation: generation as i64,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: consumed,
                                generated_tokens: 0,
                                token_id: -1,
                                ..Default::default()
                            };
                        }
                        GraphKind::Snapshot => {
                            let state = self.text_slots[slot].unwrap();
                            records[slot] = crate::execution::CompletionRecord {
                                status: 1,
                                generation: generation as i64,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: state.consumed,
                                generated_tokens: state.generated,
                                token_id: -1,
                                ..Default::default()
                            };
                            if state.generated >= state.max_new_tokens {
                                self.text_slots[slot] = None;
                            }
                        }
                        GraphKind::Prefill => {
                            let qlen = i32::from_le_bytes(
                                upload_map["query_lengths"][r * 4..r * 4 + 4]
                                    .try_into()
                                    .unwrap(),
                            ) as i64;
                            let sample = i32::from_le_bytes(
                                upload_map["sample_enabled"][r * 4..r * 4 + 4]
                                    .try_into()
                                    .unwrap(),
                            ) != 0;
                            let state = self.text_slots[slot].as_mut().unwrap();
                            state.consumed += qlen;
                            let token_id = if sample {
                                state.generated += 1;
                                b'O' as i64
                            } else {
                                -1
                            };
                            let finished = sample && state.generated >= state.max_new_tokens;
                            if finished {
                                state.finished = true;
                            }
                            records[slot] = crate::execution::CompletionRecord {
                                status: if finished { 2 } else { 1 },
                                generation: generation as i64,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: state.consumed,
                                generated_tokens: state.generated,
                                token_id,
                                ..Default::default()
                            };
                        }
                        GraphKind::Resume | GraphKind::Decode => {
                            let state = self.text_slots[slot].as_mut().unwrap();
                            if kind == GraphKind::Decode {
                                state.consumed += 1;
                            }
                            state.generated += 1;
                            let token_id = if state.generated == 1 {
                                b'O' as i64
                            } else {
                                b'K' as i64
                            };
                            let finished = state.generated >= state.max_new_tokens;
                            if finished {
                                state.finished = true;
                            }
                            records[slot] = crate::execution::CompletionRecord {
                                status: if finished { 2 } else { 1 },
                                generation: generation as i64,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: state.consumed,
                                generated_tokens: state.generated,
                                token_id,
                                ..Default::default()
                            };
                        }
                        other => panic!("unexpected mock omni text graph kind {other:?}"),
                    }
                }
            }

            let dur_ns = match kind {
                GraphKind::DiffusionEncode => 60_000_000,
                GraphKind::DiffusionDenoise => 150_000_000,
                GraphKind::DiffusionDecode => 80_000_000,
                GraphKind::Prefill => 10_000_000,
                GraphKind::Decode | GraphKind::Resume => 4_000_000,
                _ => 1_000_000,
            };
            self.recorded.lock().unwrap().push(OmniRecordedStep {
                kind,
                slots: active_slots,
                guidance_scales,
                vision_num_patches,
                vision_feature_slot,
                vision_token_indices,
                prompt_positions,
            });
            self.in_flight.push_back((
                fence,
                graph,
                records,
                outputs,
                dur_ns,
                blocks_following,
            ));
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
            if let Some((_, graph_index, _, _, _, _)) = self.in_flight.front() {
                let kind = self.manifest.graphs[*graph_index].kind;
                if self
                    .hold_gates
                    .get(&kind)
                    .is_some_and(|gate| !gate.load(std::sync::atomic::Ordering::Acquire))
                {
                    return Ok(None);
                }
            }
            let Some((fence, graph_index, records, outputs, dur_ns, _)) =
                self.in_flight.pop_front()
            else {
                return Ok(None);
            };
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(dur_ns);
            Ok(Some(crate::execution::FrameCompletion {
                fence,
                graph_index,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                speculative_survival: None,
                proposal_confidence: None,
                outputs,
                video_outputs: Vec::new(),
                timing: crate::execution::ExecutionTiming {
                    gpu_ns,
                    wall_ns: dur_ns,
                    queued: false,
                    readiness: None,
                    grammar_wait_ns: None,
                },
            }))
        }

        fn park(&self) -> bool {
            false
        }

        fn outstanding(&self) -> usize {
            self.in_flight.len()
        }

        fn has_copy_gate(&self) -> bool {
            false
        }

        fn set_offload_background_urgent(&self, _urgent: bool) {}

        fn close(&mut self) -> crate::Shutdown {
            self.in_flight.clear();
            crate::Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    #[tokio::test]
    async fn omni_model_runtime_serves_concurrent_text_and_diffusion_on_one_worker() {
        use crate::model::{PromptData, SamplingParameters};
        use crate::scheduler::PolicyConfig;
        use crate::server::{GenerationEvent, ModelRuntime, Prompt};

        let (manifest, config) = omni_manifest_and_config(2);
        let frontend = Arc::new(omni_jinja_frontend());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let runtime = ModelRuntime::start_with_executor(
            manifest,
            config,
            16,
            64,
            frontend,
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
            move |exec_manifest| {
                Ok(MockOmniExecutor::new(
                    exec_manifest,
                    recorded_exec,
                    Arc::new(pattern_rgb),
                ))
            },
        )
        .unwrap();
        assert!(runtime.supports_diffusion());

        // Submit 2 text requests and 2 diffusion requests concurrently (4 > max_active = 2).
        let make_text_prompt = |seed: u64| Prompt {
            tokens: vec![b'h' as u32, b'i' as u32, 128],
            message_boundaries: Vec::new(),
            data: PromptData::default(),
            conditioned_inputs: Vec::new(),
            conditioning: Vec::new(),
            sampling: SamplingParameters {
                top_k: -1,
                seed,
                ..SamplingParameters::default()
            },
            core_parameters: Default::default(),
            max_new_tokens: 6,
            reasoning_cut: None,
            stop_sequences: Vec::new(),
            stop_strings: Vec::new(),
            grammar: None,
            tml_guard: None,
            ignore_eos: false,
            cache_salt: None,
            logprobs: false,
            logprob_token_ids: Vec::new(),
            prompt_logprobs: false,
            preserve_message_anchor: false,
            defer_uneconomical_anchor: false,
        };
        let mut text_gens = runtime
            .generate_many(vec![make_text_prompt(1), make_text_prompt(2)])
            .unwrap();
        let mut diff_gens = runtime
            .generate_diffusion(vec![
                DiffusionRequest {
                    prompt_tokens: vec![b'c' as u32, b'a' as u32, b't' as u32],
                    prompt_positions: Vec::new(),
                    vision_token_indices: Vec::new(),
                    vision_images: Vec::new(),
                    resolution_index: 0,
                    total_steps: 3,
                    seed: 11,
                    core_parameters: Default::default(),
                },
                DiffusionRequest {
                    prompt_tokens: vec![b'd' as u32, b'o' as u32, b'g' as u32],
                    prompt_positions: Vec::new(),
                    vision_token_indices: Vec::new(),
                    vision_images: Vec::new(),
                    resolution_index: 0,
                    total_steps: 3,
                    seed: 22,
                    core_parameters: Default::default(),
                },
            ])
            .unwrap();

        for stream in &mut text_gens {
            let mut tokens = Vec::new();
            let mut saw_finished = false;
            while let Some(ev) = stream.events.recv().await {
                match ev {
                    GenerationEvent::Token(tok) => tokens.push(tok),
                    GenerationEvent::Finished { generated_tokens, .. } => {
                        assert_eq!(generated_tokens, 6);
                        saw_finished = true;
                        break;
                    }
                    GenerationEvent::Error(err) => panic!("text generation failed: {err}"),
                    _ => {}
                }
            }
            assert!(saw_finished);
            assert_eq!(tokens.len(), 6);
        }

        for (stream, expected_seed) in diff_gens.iter_mut().zip([11u64, 22u64]) {
            let mut steps = Vec::new();
            let mut completed_image = None;
            while let Some(ev) = stream.events.recv().await {
                match ev {
                    DiffusionEvent::Progress { step, total_steps } => {
                        assert_eq!(total_steps, 3);
                        steps.push(step);
                    }
                    DiffusionEvent::Completed(img) => {
                        completed_image = Some(img);
                        break;
                    }
                    DiffusionEvent::Error(err) => panic!("diffusion generation failed: {err}"),
                    DiffusionEvent::CompletedVideo(_) => panic!("unexpected video completion"),
                }
            }
            assert_eq!(steps, vec![1, 2, 3]);
            let img = completed_image.expect("diffusion request must complete with RGB bytes");
            assert_eq!((img.width, img.height), (16, 16));
            assert_eq!(img.bytes, pattern_rgb(16, 16, expected_seed));
        }

        let steps = recorded.lock().unwrap().clone();
        assert!(steps.iter().any(|s| s.kind == GraphKind::Decode));
        assert!(steps.iter().any(|s| s.kind == GraphKind::DiffusionDenoise));
        assert!(steps.iter().any(|s| s.kind == GraphKind::DiffusionDecode));
        assert!(
            steps.iter().all(|s| s.slots.iter().all(|&slot| slot < 2)),
            "all omni submissions must stay within max_active physical slots"
        );

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn omni_http_server_serves_models_chat_completions_and_images_generations_concurrently() {
        use crate::scheduler::PolicyConfig;
        use crate::server::ModelRuntime;

        let (manifest, config) = omni_manifest_and_config(2);
        let frontend = Arc::new(omni_jinja_frontend());
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                frontend.tokenizer(),
                config.contract.vocabulary,
                &config.eos_token_ids,
                &[],
            )
            .unwrap(),
        );
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest,
                config,
                16,
                64,
                frontend.clone(),
                PolicyConfig::default(),
                DiffusionPolicyConfig::default(),
                move |exec_manifest| {
                    Ok(MockOmniExecutor::new(
                        exec_manifest,
                        recorded_exec,
                        Arc::new(pattern_rgb),
                    ))
                },
            )
            .unwrap(),
        );
        let response_model = runtime.config().model_id.clone();
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Text {
                model: runtime.clone(),
                grammar: Some(grammar),
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Verify /v1/models and /v1/model/info advertise unified omni capabilities.
        let (models_status, _, models_bytes) = send_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(models_status, StatusCode::OK);
        let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
        let model_entry = &models_json["data"][0];
        assert_eq!(
            model_entry["architecture"]["modality"],
            json!("text->text+image")
        );
        assert_eq!(
            model_entry["architecture"]["input_modalities"],
            json!(["text"])
        );
        assert_eq!(
            model_entry["architecture"]["output_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(model_entry["flare"]["resolutions"], json!(["16x16"]));
        assert!(model_entry["flare"]["sampling_defaults"].is_object());

        let (info_status, _, info_bytes) = send_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(info_status, StatusCode::OK);
        let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
        let endpoints = info_json["data"][0]["model_info"]["supported_endpoints"]
            .as_array()
            .unwrap();
        assert!(endpoints.contains(&json!("/v1/chat/completions")));
        assert!(endpoints.contains(&json!("/v1/images/generations")));

        // 2. Hit BOTH /v1/chat/completions AND /v1/images/generations concurrently on ONE server!
        let chat_req = send_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "omni-test-core",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "stream": false
            })),
        );
        let image_req = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "model": "omni-test-core",
                "prompt": "sunset",
                "size": "16x16",
                "steps": 3,
                "seed": 77,
                "output_format": "png"
            })),
        );
        let ((chat_status, _, chat_bytes), (img_status, _, img_bytes)) =
            tokio::join!(chat_req, image_req);

        assert_eq!(
            chat_status,
            StatusCode::OK,
            "chat failed: {}",
            String::from_utf8_lossy(&chat_bytes)
        );
        let chat_json: Value = serde_json::from_slice(&chat_bytes).unwrap();
        assert_eq!(chat_json["choices"][0]["message"]["content"], "OKKK");

        assert_eq!(
            img_status,
            StatusCode::OK,
            "images failed: {}",
            String::from_utf8_lossy(&img_bytes)
        );
        let img_json: Value = serde_json::from_slice(&img_bytes).unwrap();
        let b64 = img_json["data"][0]["b64_json"].as_str().unwrap();
        let png_bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap();
        let decoder = png::Decoder::new(Cursor::new(png_bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded_png = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_png).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        assert_eq!(&decoded_png[..info.buffer_size()], pattern_rgb(16, 16, 77).as_slice());

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn omni_vision_cfg_http_and_runtime_discovery_chat_vision_and_diffusion_concurrently() {
        use crate::execution::{
            BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode,
        };
        use crate::frontend::images::{
            ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings,
        };
        use crate::model::{
            VisionCapabilities,
            contract::{
                CoreParameter, CoreParameterRange, GraphContract, GraphOperation, ImageLayoutKind,
                ImagePreparationKind, ImageTokenLayout, InputIndexing, IterationBounds, ToolParser,
                ToolParserKind, ValueBinding, ValueSource,
            },
        };
        use crate::scheduler::PolicyConfig;
        use crate::server::ModelRuntime;
        use sha2::{Digest, Sha256};

        // Build a Qwen-vision-capable tokenizer and chat template supporting both string
        // prompts (`render_prompt` for diffusion) and multimodal content arrays (VLM chat).
        let vocab: tokenizers::models::bpe::Vocab = (0u32..128)
            .map(|b| {
                let ch = match b {
                    33..=126 => char::from_u32(b).unwrap(),
                    0..=32 => char::from_u32(256 + b).unwrap(),
                    _ => char::from_u32(256 + 33).unwrap(),
                };
                (ch.to_string(), b)
            })
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([
                tokenizers::AddedToken::from("<|assistant|>", true),
                tokenizers::AddedToken::from("<|eos|>", true),
                tokenizers::AddedToken::from("<|vision_start|>", true),
                tokenizers::AddedToken::from("<|vision_end|>", true),
                tokenizers::AddedToken::from("<|image_pad|>", true),
                tokenizers::AddedToken::from("<|video_pad|>", true),
            ])
            .unwrap();
        tokenizer
            .add_tokens([
                tokenizers::AddedToken::from("<tool_call>", false),
                tokenizers::AddedToken::from("</tool_call>", false),
            ])
            .unwrap();
        let eos_id = tokenizer.token_to_id("<|eos|>").unwrap();
        let image_pad_id = tokenizer.token_to_id("<|image_pad|>").unwrap();
        let video_pad_id = tokenizer.token_to_id("<|video_pad|>").unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);

        let dir = std::env::temp_dir().join(format!("flare-omni-vl-test-{}", os_random_seed()));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let tpl_path = dir.join("chat_template.jinja");
        let raw_tok = tokenizer.to_string(false).unwrap().into_bytes();
        let raw_tpl = concat!(
            "{% for m in messages %}",
            "{% if m.content is string %}{{ m.content }}",
            "{% else %}{% for p in m.content %}",
            "{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>",
            "{% elif p.type == 'text' %}{{ p.text }}{% endif %}",
            "{% endfor %}{% endif %}",
            "{% mark %}{% endfor %}",
            "{% if add_generation_prompt %}<|assistant|>{% endif %}",
        )
        .as_bytes();
        std::fs::write(&tok_path, &raw_tok).unwrap();
        std::fs::write(&tpl_path, raw_tpl).unwrap();

        let qwen_image_settings = QwenImageSettings {
            min_pixels: 1024,
            max_pixels: 1024,
            position_side: 48,
            image_token_id: image_pad_id,
            video_token_id: video_pad_id,
        };
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: vec![eos_id],
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: Some(ImageSettings::Qwen(qwen_image_settings.clone())),
        };
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&raw_tok)),
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: Some(crate::frontend::Asset {
                    path: tpl_path,
                    sha256: format!("{:x}", Sha256::digest(raw_tpl)),
                    range: None,
                }),
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        // Extend the omni manifest/config with Qwen vision, CFG negative prompt, guidance_scale,
        // variable step bounds (1..=50, default 35), and TaggedJson tool parsing.
        let (mut manifest, mut config) = omni_manifest_and_config(2);
        config.eos_token_ids = vec![eos_id];
        config.contract.vocabulary = vocab_size;
        config.contract.input_vocabulary = vocab_size;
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
            feature_token: image_pad_id,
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
        config.contract.frontend.reasoning = None;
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

        // Resize vocabulary-dependent text buffers and restore Qwen prefill multimodal inputs.
        let slots = manifest.request_capacity();
        let chunk = config.limits.prefill_chunk_size;
        let grammar_words = vocab_size.div_ceil(32);
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut host_offsets: std::collections::HashMap<String, (usize, usize)> =
            std::collections::HashMap::new();
        for buf in &mut manifest.buffers {
            if buf.name == "admission_histogram" {
                buf.shape = vec![slots, vocab_size];
                buf.strides = vec![vocab_size, 1];
                buf.nbytes = slots * vocab_size * buf.dtype.size();
                buf.address = next_addr;
                next_addr = (next_addr + buf.nbytes).next_multiple_of(8);
                host_offsets.insert(buf.name.clone(), (next_host, buf.nbytes));
                next_host = (next_host + buf.nbytes).next_multiple_of(8);
            } else if buf.name == "admission_grammar_mask" || buf.name == "sampling_grammar_mask" {
                buf.shape = vec![slots, grammar_words];
                buf.strides = vec![grammar_words, 1];
                buf.nbytes = slots * grammar_words * buf.dtype.size();
                buf.address = next_addr;
                next_addr = (next_addr + buf.nbytes).next_multiple_of(8);
                host_offsets.insert(buf.name.clone(), (next_host, buf.nbytes));
                next_host = (next_host + buf.nbytes).next_multiple_of(8);
            }
        }
        for graph in &mut manifest.graphs {
            for binding in &mut graph.input_bindings {
                if let Some(&(offset, nbytes)) = host_offsets.get(&binding.buffer_name) {
                    binding.host_offset = offset;
                    binding.nbytes = nbytes;
                }
            }
        }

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
            let ib = InputBinding {
                buffer_name: name.into(),
                host_offset: next_host,
                nbytes,
            };
            next_host = (next_host + nbytes).next_multiple_of(8);
            ib
        };

        let prefill_pos_ib = add_input_buf("prefill_positions", Dtype::Int64, vec![chunk, 3]);
        let prefill_vis_idx_ib = add_input_buf("vision_token_indices", Dtype::Int32, vec![chunk]);
        let prefill_vis_slot_ib = add_input_buf("vision_feature_slot", Dtype::Int32, vec![1]);
        for (desc, contract_graph) in manifest.graphs.iter_mut().zip(&mut config.contract.graphs) {
            if desc.kind == GraphKind::Prefill {
                desc.input_bindings.push(prefill_pos_ib.clone());
                contract_graph.inputs.push(ValueBinding {
                    buffer: "prefill_positions".into(),
                    source: ValueSource::PromptPosition,
                    indexing: InputIndexing::PackedToken,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
                if desc.batch_capacity == 1 {
                    desc.input_bindings.push(prefill_vis_idx_ib.clone());
                    desc.input_bindings.push(prefill_vis_slot_ib.clone());
                    contract_graph.inputs.push(ValueBinding {
                        buffer: "vision_token_indices".into(),
                        source: ValueSource::ImageFeatureIndex,
                        indexing: InputIndexing::PackedToken,
                        value_offset: 0,
                        padding: -1,
                        tensor: String::new(),
                        parameter: String::new(),
                    });
                    contract_graph.inputs.push(ValueBinding {
                        buffer: "vision_feature_slot".into(),
                        source: ValueSource::ImageFeatureSlot,
                        indexing: InputIndexing::Scalar,
                        value_offset: 0,
                        padding: -1,
                        tensor: String::new(),
                        parameter: String::new(),
                    });
                }
            }
        }

        // Add Qwen vision encoder graph (`GraphKind::Vision`, patch capacity 64).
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
        let mut vision_ibs = vec![frame_binding, seq_binding];
        let mut vision_inputs = Vec::new();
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
            vision_ibs.push(add_input_buf(buf, dtype, shape));
            vision_inputs.push(ValueBinding {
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
            grammar_delivery: false,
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
            input_bindings: vision_ibs,
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
        });
        config.contract.graphs.push(GraphContract {
            graph: "vision_64".into(),
            kind: GraphOperation::Vision,
            inputs: vision_inputs,
            state: Vec::new(),
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: Vec::new(),
            pending_token: None,
            tuned_bindings: Vec::new(),
            outputs: Vec::new(),
        });

        // Bind guidance_scale ONLY to DiffusionDenoise.
        let guidance_ib = add_input_buf("diff_guidance_scale", Dtype::Float32, vec![slots]);
        manifest.input_frame_bytes = next_host;

        for (desc, contract_graph) in manifest.graphs.iter_mut().zip(&mut config.contract.graphs) {
            if desc.kind == GraphKind::DiffusionDenoise {
                desc.input_bindings.push(guidance_ib.clone());
                contract_graph.inputs.push(ValueBinding {
                    buffer: "diff_guidance_scale".into(),
                    source: ValueSource::CoreParameter,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: "guidance_scale".into(),
                });
            }
        }
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        manifest.validate().unwrap();
        config.contract.validate(&manifest).unwrap();
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let declared = crate::model::declared_control_tokens(&frontend, &config.contract.frontend).unwrap();
        let frontend = Arc::new(frontend.with_controls(declared));
        let image_processor = Arc::new(
            ImageProcessor::load(
                ImageSettings::Qwen(qwen_image_settings),
                ImageLimits {
                    patches_per_feature: 4,
                    ..Default::default()
                },
            )
            .unwrap(),
        );

        // Verify diffusion prompt rendering works cleanly with Qwen vision settings attached.
        assert!(!frontend.render_prompt("sunset").unwrap().is_empty());

        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );

        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                frontend.tokenizer(),
                config.contract.vocabulary,
                &config.eos_token_ids,
                &[],
            )
            .unwrap(),
        );
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest,
                config,
                16,
                64,
                frontend.clone(),
                PolicyConfig::default(),
                DiffusionPolicyConfig::default(),
                move |exec_manifest| {
                    Ok(MockOmniExecutor::new(
                        exec_manifest,
                        recorded_exec,
                        Arc::new(pattern_rgb),
                    ))
                },
            )
            .unwrap(),
        );
        let response_model = runtime.config().model_id.clone();
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Text {
                model: runtime.clone(),
                grammar: Some(grammar),
            },
            capabilities,
            frontend,
            images: Some(image_processor),
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Verify /v1/models, /v1/model/info, and /api/show discovery metadata.
        let (models_status, _, models_bytes) = send_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(models_status, StatusCode::OK);
        let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
        let card = &models_json["data"][0];
        assert_eq!(
            card["architecture"],
            json!({
                "modality": "text+image->text+image",
                "input_modalities": ["text", "image"],
                "output_modalities": ["text", "image"],
            })
        );
        assert_eq!(card["flare"]["input_modalities"], json!(["text", "image"]));
        assert_eq!(card["flare"]["output_modalities"], json!(["text", "image"]));
        assert!(card["flare"].get("negative_prompt").is_none());
        assert_eq!(card["flare"]["image_editing"], json!(false));
        assert_eq!(
            card["flare"]["steps"],
            json!({"default": 35, "min": 1, "max": 50})
        );
        assert_eq!(
            card["flare"]["core_parameters"],
            json!([{
                "name": "guidance_scale",
                "default": 4.0,
                "range": {"min": 1.0, "max": 15.0}
            }])
        );
        assert!(card["flare"]["max_images_per_prompt"].as_u64().unwrap() > 0);

        let (info_status, _, info_bytes) = send_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(info_status, StatusCode::OK);
        let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
        let model_info = &info_json["data"][0]["model_info"];
        assert_eq!(model_info["mode"], json!("chat"));
        assert_eq!(model_info["supports_vision"], json!(true));
        let endpoints = model_info["supported_endpoints"].as_array().unwrap();
        assert!(endpoints.contains(&json!("/v1/chat/completions")));
        assert!(endpoints.contains(&json!("/v1/images/generations")));
        assert!(!endpoints.contains(&json!("/v1/images/edits")));

        // An omni core whose DiffusionEncode does not bind ImageFeatureSlot/ImageTensor
        // must reject POST /v1/images/edits with unsupported_feature.
        let (edit_rej_status, _, edit_rej_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({ "prompt": "edit", "image": "" })),
        )
        .await;
        assert_eq!(edit_rej_status, StatusCode::BAD_REQUEST);
        let edit_rej: Value = serde_json::from_slice(&edit_rej_bytes).unwrap();
        assert_eq!(edit_rej["error"]["code"], "unsupported_feature");
        assert!(
            edit_rej["error"]["message"]
                .as_str()
                .unwrap()
                .contains("image editing is not supported")
        );

        let (show_status, _, show_bytes) = send_json(
            addr,
            "POST",
            "/api/show",
            Some(json!({"model": "omni-test-core"})),
        )
        .await;
        assert_eq!(show_status, StatusCode::OK);
        let show_json: Value = serde_json::from_slice(&show_bytes).unwrap();
        assert_eq!(
            show_json["capabilities"],
            json!(["completion", "vision", "tools", "image_generation"])
        );

        // 2. Run a VLM chat request (with PNG image) and a CFG diffusion request concurrently.
        let png_input =
            encode_image_bytes(32, 32, 3, &pattern_rgb(32, 32, 5), OutputFormat::Png, 90)
            .unwrap();
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png_input)
        );
        let chat_req = send_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "omni-test-core",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": "describe"}
                    ]
                }],
                "max_tokens": 4,
                "stream": false
            })),
        );
        let image_req = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "model": "omni-test-core",
                "prompt": "sunset",
                "guidance_scale": 7.5,
                "num_inference_steps": 4,
                "size": "16x16",
                "seed": 91,
                "output_format": "png"
            })),
        );
        let ((chat_status, _, chat_bytes), (img_status, _, img_bytes)) =
            tokio::join!(chat_req, image_req);

        assert_eq!(
            chat_status,
            StatusCode::OK,
            "VLM chat failed: {}",
            String::from_utf8_lossy(&chat_bytes)
        );
        let chat_json: Value = serde_json::from_slice(&chat_bytes).unwrap();
        assert_eq!(chat_json["choices"][0]["message"]["content"], "OKKK");

        assert_eq!(
            img_status,
            StatusCode::OK,
            "CFG diffusion failed: {}",
            String::from_utf8_lossy(&img_bytes)
        );
        let img_json: Value = serde_json::from_slice(&img_bytes).unwrap();
        let b64 = img_json["data"][0]["b64_json"].as_str().unwrap();
        let decoded_bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap();
        let decoder = png::Decoder::new(Cursor::new(decoded_bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded_png = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_png).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        assert_eq!(
            &decoded_png[..info.buffer_size()],
            pattern_rgb(16, 16, 91).as_slice()
        );

        let steps = recorded.lock().unwrap().clone();
        assert!(
            steps
                .iter()
                .any(|s| s.kind == GraphKind::Vision && s.vision_num_patches.is_some_and(|n| n > 0)),
            "VLM chat request must execute GraphKind::Vision"
        );
        assert!(steps.iter().any(|s| s.kind == GraphKind::Prefill));
        assert!(steps.iter().any(|s| s.kind == GraphKind::Decode));
        assert!(steps.iter().any(|s| s.kind == GraphKind::DiffusionEncode));
        let denoise_steps: Vec<_> = steps
            .iter()
            .filter(|s| s.kind == GraphKind::DiffusionDenoise)
            .collect();
        assert_eq!(denoise_steps.len(), 4);
        for step in denoise_steps {
            assert_eq!(
                step.guidance_scales,
                vec![7.5f32],
                "CFG guidance_scale must reach every DiffusionDenoise step"
            );
        }
        assert!(steps.iter().any(|s| s.kind == GraphKind::DiffusionDecode));

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn omni_image_editing_http_multipart_json_downscale_and_concurrent_vlm_chat() {
        use crate::execution::{
            BufferDescriptor, Dtype, GraphDescriptor, InputBinding, OutputReadback, SamplingMode,
        };
        use crate::frontend::images::{
            ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings,
        };
        use crate::model::{
            VisionCapabilities,
            contract::{
                CoreParameter, CoreParameterRange, GraphContract, GraphOperation, ImageLayoutKind,
                ImagePreparationKind, ImageTokenLayout, InputIndexing, IterationBounds,
                OutputBinding, OutputKind, ValueBinding, ValueSource,
            },
        };
        use crate::scheduler::PolicyConfig;
        use crate::server::ModelRuntime;
        use sha2::{Digest, Sha256};

        // Build a Qwen-vision tokenizer & chat template supporting multimodal chat + diffusion edits.
        let vocab: tokenizers::models::bpe::Vocab = (0u32..128)
            .map(|b| {
                let ch = match b {
                    33..=126 => char::from_u32(b).unwrap(),
                    0..=32 => char::from_u32(256 + b).unwrap(),
                    _ => char::from_u32(256 + 33).unwrap(),
                };
                (ch.to_string(), b)
            })
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([
                tokenizers::AddedToken::from("<|assistant|>", true),
                tokenizers::AddedToken::from("<|eos|>", true),
                tokenizers::AddedToken::from("<|vision_start|>", true),
                tokenizers::AddedToken::from("<|vision_end|>", true),
                tokenizers::AddedToken::from("<|image_pad|>", true),
                tokenizers::AddedToken::from("<|video_pad|>", true),
            ])
            .unwrap();
        let eos_id = tokenizer.token_to_id("<|eos|>").unwrap();
        let image_pad_id = tokenizer.token_to_id("<|image_pad|>").unwrap();
        let video_pad_id = tokenizer.token_to_id("<|video_pad|>").unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);

        let dir = std::env::temp_dir().join(format!("flare-omni-edit-test-{}", os_random_seed()));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let tpl_path = dir.join("chat_template.jinja");
        let raw_tok = tokenizer.to_string(false).unwrap().into_bytes();
        let raw_tpl = concat!(
            "{% for m in messages %}",
            "{% if m.content is string %}{{ m.content }}",
            "{% else %}{% for p in m.content %}",
            "{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>",
            "{% elif p.type == 'text' %}{{ p.text }}{% endif %}",
            "{% endfor %}{% endif %}",
            "{% mark %}{% endfor %}",
            "{% if add_generation_prompt %}<|assistant|>{% endif %}",
        )
        .as_bytes();
        std::fs::write(&tok_path, &raw_tok).unwrap();
        std::fs::write(&tpl_path, raw_tpl).unwrap();

        // Allow variable image sizes up to 16M px in Qwen settings so oversized inputs
        // exercise fit-to-diffusion-budget bicubic downscaling into the 64-patch vision graph.
        let qwen_image_settings = QwenImageSettings {
            min_pixels: 1024,
            max_pixels: 16_777_216,
            position_side: 48,
            image_token_id: image_pad_id,
            video_token_id: video_pad_id,
        };
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: vec![eos_id],
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: Some(ImageSettings::Qwen(qwen_image_settings.clone())),
        };
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&raw_tok)),
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: Some(crate::frontend::Asset {
                    path: tpl_path,
                    sha256: format!("{:x}", Sha256::digest(raw_tpl)),
                    range: None,
                }),
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        // Build an omni core with a SINGLE shared vision feature slot (feature_slots = 1),
        // vision-conditioned DiffusionEncode bindings, and two output resolutions (16x16 & 32x16).
        let (mut manifest, mut config) = omni_manifest_and_config(2);
        config.eos_token_ids = vec![eos_id];
        config.contract.vocabulary = vocab_size;
        config.contract.input_vocabulary = vocab_size;
        config.contract.vision = VisionCapabilities {
            feature_slots: 1,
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
            feature_token: image_pad_id,
            span: None,
        });
        config.contract.iteration_bounds = Some(IterationBounds {
            default_steps: 2,
            min_steps: 1,
            max_steps: 16,
        });
        config.contract.core_parameters = vec![CoreParameter {
            name: "guidance_scale".into(),
            default_value: 4.0,
            range: Some(CoreParameterRange { min: 1.0, max: 15.0 }),
        }];

        let slots = manifest.request_capacity();
        let chunk = config.limits.prefill_chunk_size;
        let grammar_words = vocab_size.div_ceil(32);
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut host_offsets: std::collections::HashMap<String, (usize, usize)> =
            std::collections::HashMap::new();
        for buf in &mut manifest.buffers {
            if buf.name == "admission_histogram" {
                buf.shape = vec![slots, vocab_size];
                buf.strides = vec![vocab_size, 1];
                buf.nbytes = slots * vocab_size * buf.dtype.size();
                buf.address = next_addr;
                next_addr = (next_addr + buf.nbytes).next_multiple_of(8);
                host_offsets.insert(buf.name.clone(), (next_host, buf.nbytes));
                next_host = (next_host + buf.nbytes).next_multiple_of(8);
            } else if buf.name == "admission_grammar_mask" || buf.name == "sampling_grammar_mask" {
                buf.shape = vec![slots, grammar_words];
                buf.strides = vec![grammar_words, 1];
                buf.nbytes = slots * grammar_words * buf.dtype.size();
                buf.address = next_addr;
                next_addr = (next_addr + buf.nbytes).next_multiple_of(8);
                host_offsets.insert(buf.name.clone(), (next_host, buf.nbytes));
                next_host = (next_host + buf.nbytes).next_multiple_of(8);
            }
        }
        for graph in &mut manifest.graphs {
            for binding in &mut graph.input_bindings {
                if let Some(&(offset, nbytes)) = host_offsets.get(&binding.buffer_name) {
                    binding.host_offset = offset;
                    binding.nbytes = nbytes;
                }
            }
        }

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
            let ib = InputBinding {
                buffer_name: name.into(),
                host_offset: next_host,
                nbytes,
            };
            next_host = (next_host + nbytes).next_multiple_of(8);
            ib
        };

        let prefill_pos_ib = add_input_buf("prefill_positions", Dtype::Int64, vec![chunk, 3]);
        let prefill_vis_idx_ib = add_input_buf("vision_token_indices", Dtype::Int32, vec![chunk]);
        let prefill_vis_slot_ib = add_input_buf("vision_feature_slot", Dtype::Int32, vec![1]);
        for (desc, contract_graph) in manifest.graphs.iter_mut().zip(&mut config.contract.graphs) {
            if desc.kind == GraphKind::Prefill {
                desc.input_bindings.push(prefill_pos_ib.clone());
                contract_graph.inputs.push(ValueBinding {
                    buffer: "prefill_positions".into(),
                    source: ValueSource::PromptPosition,
                    indexing: InputIndexing::PackedToken,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
                if desc.batch_capacity == 1 {
                    desc.input_bindings.push(prefill_vis_idx_ib.clone());
                    desc.input_bindings.push(prefill_vis_slot_ib.clone());
                    contract_graph.inputs.push(ValueBinding {
                        buffer: "vision_token_indices".into(),
                        source: ValueSource::ImageFeatureIndex,
                        indexing: InputIndexing::PackedToken,
                        value_offset: 0,
                        padding: -1,
                        tensor: String::new(),
                        parameter: String::new(),
                    });
                    contract_graph.inputs.push(ValueBinding {
                        buffer: "vision_feature_slot".into(),
                        source: ValueSource::ImageFeatureSlot,
                        indexing: InputIndexing::Scalar,
                        value_offset: 0,
                        padding: -1,
                        tensor: String::new(),
                        parameter: String::new(),
                    });
                }
            }
        }

        // Vision encoder graph (`vision_64`).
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
        let mut vision_ibs = vec![frame_binding, seq_binding];
        let mut vision_inputs = Vec::new();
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
            vision_ibs.push(add_input_buf(buf, dtype, shape));
            vision_inputs.push(ValueBinding {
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
            grammar_delivery: false,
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
            input_bindings: vision_ibs,
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
        });
        config.contract.graphs.push(GraphContract {
            graph: "vision_64".into(),
            kind: GraphOperation::Vision,
            inputs: vision_inputs,
            state: Vec::new(),
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: Vec::new(),
            pending_token: None,
            tuned_bindings: Vec::new(),
            outputs: Vec::new(),
        });

        // Add vision-conditioned inputs to DiffusionEncode and guidance_scale to DiffusionDenoise.
        let diff_pos_ib = add_input_buf("diff_prompt_positions", Dtype::Int64, vec![64, 3]);
        let diff_vis_idx_ib = add_input_buf("diff_vision_token_indices", Dtype::Int32, vec![64]);
        let diff_vis_slot_ib = add_input_buf("diff_vision_feature_slot", Dtype::Int32, vec![1]);
        let guidance_ib = add_input_buf("diff_guidance_scale", Dtype::Float32, vec![slots]);

        // Add a second landscape decode resolution (32x16) to verify auto aspect-ratio snapping.
        let rgb_32x16_bytes = 32 * 16 * 3;
        manifest.buffers.push(BufferDescriptor {
            name: "diff_rgb_out_32x16".into(),
            address: next_addr,
            nbytes: rgb_32x16_bytes,
            dtype: Dtype::Uint8,
            shape: vec![1, 16, 32, 3],
            strides: vec![rgb_32x16_bytes, 32 * 3, 3, 1],
        });
        next_addr = (next_addr + rgb_32x16_bytes).next_multiple_of(8);
        let _ = next_addr;
        let decode_template_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::DiffusionDecode)
            .unwrap();
        let decode_32x16_ibs = manifest.graphs[decode_template_idx].input_bindings.clone();
        let decode_32x16_inputs = config.contract.graphs[decode_template_idx].inputs.clone();
        manifest.graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "diffusion_decode_32x16".into(),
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
            input_bindings: decode_32x16_ibs,
            tuned_bindings: Vec::new(),
            output_bindings: vec![OutputReadback {
                buffer_name: "diff_rgb_out_32x16".into(),
                rank_zero_only: true,
            }],
        });
        config.contract.graphs.push(GraphContract {
            graph: "diffusion_decode_32x16".into(),
            kind: GraphOperation::DiffusionDecode,
            inputs: decode_32x16_inputs,
            state: Vec::new(),
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: Vec::new(),
            pending_token: None,
            tuned_bindings: Vec::new(),
            outputs: vec![OutputBinding {
                buffer: "diff_rgb_out_32x16".into(),
                kind: OutputKind::ImageRgbU8,
                rate_hz: 0,
                default_variant: false,
            }],
        });

        manifest.input_frame_bytes = next_host;

        for (desc, contract_graph) in manifest.graphs.iter_mut().zip(&mut config.contract.graphs) {
            if desc.kind == GraphKind::DiffusionEncode {
                for (ib, buf, source, indexing, padding) in [
                    (diff_pos_ib.clone(), "diff_prompt_positions", ValueSource::PromptPosition, InputIndexing::PackedToken, 0),
                    (diff_vis_idx_ib.clone(), "diff_vision_token_indices", ValueSource::ImageFeatureIndex, InputIndexing::PackedToken, -1),
                    (diff_vis_slot_ib.clone(), "diff_vision_feature_slot", ValueSource::ImageFeatureSlot, InputIndexing::Scalar, -1),
                ] {
                    desc.input_bindings.push(ib);
                    contract_graph.inputs.push(ValueBinding {
                        buffer: buf.into(),
                        source,
                        indexing,
                        value_offset: 0,
                        padding,
                        tensor: String::new(),
                        parameter: String::new(),
                    });
                }
            } else if desc.kind == GraphKind::DiffusionDenoise {
                desc.input_bindings.push(guidance_ib.clone());
                contract_graph.inputs.push(ValueBinding {
                    buffer: "diff_guidance_scale".into(),
                    source: ValueSource::CoreParameter,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: "guidance_scale".into(),
                });
            }
        }
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        manifest.validate().unwrap();
        config.contract.validate(&manifest).unwrap();
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let declared =
            crate::model::declared_control_tokens(&frontend, &config.contract.frontend).unwrap();
        let frontend = Arc::new(frontend.with_controls(declared));
        let image_processor = Arc::new(
            ImageProcessor::load(
                ImageSettings::Qwen(qwen_image_settings),
                ImageLimits::for_vision(&config.contract.vision, config.limits.max_sequence_tokens)
                    .unwrap(),
            )
            .unwrap(),
        );
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        assert!(capabilities.image_editing);

        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                frontend.tokenizer(),
                config.contract.vocabulary,
                &config.eos_token_ids,
                &[],
            )
            .unwrap(),
        );
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest,
                config,
                16,
                64,
                frontend.clone(),
                PolicyConfig::default(),
                DiffusionPolicyConfig::default(),
                move |exec_manifest| {
                    Ok(MockOmniExecutor::new(
                        exec_manifest,
                        recorded_exec,
                        Arc::new(pattern_rgb),
                    ))
                },
            )
            .unwrap(),
        );
        let response_model = runtime.config().model_id.clone();
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Text {
                model: runtime.clone(),
                grammar: Some(grammar),
            },
            capabilities,
            frontend,
            images: Some(image_processor),
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 4 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 4 * 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Verify /v1/models and /v1/model/info advertise image_editing = true and /v1/images/edits.
        let (models_status, _, models_bytes) = send_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(models_status, StatusCode::OK);
        let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
        assert_eq!(models_json["data"][0]["flare"]["image_editing"], json!(true));

        let (info_status, _, info_bytes) = send_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(info_status, StatusCode::OK);
        let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
        let endpoints = info_json["data"][0]["model_info"]["supported_endpoints"]
            .as_array()
            .unwrap();
        assert!(endpoints.contains(&json!("/v1/images/edits")));

        // 2. Mask rejection in both multipart/form-data and application/json.
        let small_png =
            encode_image_bytes(64, 32, 3, &pattern_rgb(64, 32, 3), OutputFormat::Png, 90).unwrap();
        let small_b64 = base64::engine::general_purpose::STANDARD.encode(&small_png);
        let (mask_mp_status, _, mask_mp_bytes) = send_multipart(
            addr,
            "/v1/images/edits",
            "bound-mask",
            &[
                ("image", Some(("in.png", "image/png")), &small_png),
                ("mask", Some(("mask.png", "image/png")), &small_png),
                ("prompt", None, b"paint sky blue"),
            ],
        )
        .await;
        assert_eq!(mask_mp_status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&mask_mp_bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );

        let (mask_json_status, _, mask_json_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "image": format!("data:image/png;base64,{small_b64}"),
                "mask": format!("data:image/png;base64,{small_b64}"),
                "prompt": "paint sky blue"
            })),
        )
        .await;
        assert_eq!(mask_json_status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&mask_json_bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );

        // Non-empty negative_prompt is rejected on /v1/images/edits (multipart and JSON).
        let (neg_mp_status, _, neg_mp_bytes) = send_multipart(
            addr,
            "/v1/images/edits",
            "bound-neg",
            &[
                ("image", Some(("in.png", "image/png")), &small_png),
                ("prompt", None, b"paint sky blue"),
                ("negative_prompt", None, b"blurry"),
            ],
        )
        .await;
        assert_eq!(neg_mp_status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&neg_mp_bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );

        let (neg_json_status, _, neg_json_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "image": format!("data:image/png;base64,{small_b64}"),
                "prompt": "paint sky blue",
                "negative_prompt": "blurry"
            })),
        )
        .await;
        assert_eq!(neg_json_status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&neg_json_bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );

        // 3. Multipart /v1/images/edits with omitted size snaps 64x32 input -> 32x16 output,
        // runs Vision -> DiffusionEncode (with slot 0, 3D positions, and vision feature indices)
        // -> Denoise -> Decode.
        recorded.lock().unwrap().clear();
        let (mp_status, _, mp_bytes) = send_multipart(
            addr,
            "/v1/images/edits",
            "bound-edit",
            &[
                ("image", Some(("landscape.png", "image/png")), &small_png),
                ("prompt", None, b"watercolor"),
                ("seed", None, b"123"),
                ("num_inference_steps", None, b"2"),
                ("guidance_scale", None, b"5.5"),
            ],
        )
        .await;
        assert_eq!(
            mp_status,
            StatusCode::OK,
            "multipart edit failed: {}",
            String::from_utf8_lossy(&mp_bytes)
        );
        let mp_json: Value = serde_json::from_slice(&mp_bytes).unwrap();
        assert_eq!(mp_json["size"], "32x16");
        let out_png = base64::engine::general_purpose::STANDARD
            .decode(mp_json["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(Cursor::new(out_png)).read_info().unwrap();
        let mut decoded_rgb = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_rgb).unwrap();
        assert_eq!((info.width, info.height), (32, 16));
        assert_eq!(&decoded_rgb[..info.buffer_size()], pattern_rgb(32, 16, 123).as_slice());

        {
            let steps = recorded.lock().unwrap().clone();
            let vision_pos = steps
                .iter()
                .position(|s| s.kind == GraphKind::Vision)
                .expect("edit must run GraphKind::Vision");
            let encode_pos = steps
                .iter()
                .position(|s| s.kind == GraphKind::DiffusionEncode)
                .expect("edit must run GraphKind::DiffusionEncode");
            assert!(vision_pos < encode_pos, "Vision must precede DiffusionEncode");
            assert_eq!(steps[vision_pos].vision_feature_slot, Some(0));
            let enc = &steps[encode_pos];
            assert_eq!(enc.vision_feature_slot, Some(0));
            let vis_idx = enc.vision_token_indices.as_ref().unwrap();
            assert!(
                vis_idx.iter().any(|&i| i >= 0),
                "cond vision_token_indices must reference encoded features: {vis_idx:?}"
            );
            assert_eq!(enc.prompt_positions.as_ref().unwrap().len(), vis_idx.len());
        }

        // 4. JSON /v1/images/edits with stream=true and {"image_url": ...} emits image_edit.* SSE.
        let (sse_status, sse_headers, sse_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "images": [{ "image_url": format!("data:image/png;base64,{small_b64}") }],
                "prompt": "oil",
                "size": "16x16",
                "stream": true,
                "seed": 55,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(sse_status, StatusCode::OK);
        assert!(sse_headers.to_ascii_lowercase().contains("text/event-stream"));
        let sse_text = String::from_utf8(sse_bytes).unwrap();
        assert!(sse_text.contains("event: image_edit.progress"));
        assert!(sse_text.contains("event: image_edit.completed"));

        // 5. Oversized image (512x256 -> 512 patches >> 64 patch cap) automatically downscales
        // preserving aspect ratio (snapping to 32x16) and completes cleanly.
        recorded.lock().unwrap().clear();
        let big_png =
            encode_image_bytes(512, 256, 3, &pattern_rgb(512, 256, 9), OutputFormat::Png, 90)
                .unwrap();
        let big_b64 = base64::engine::general_purpose::STANDARD.encode(&big_png);
        let (big_status, _, big_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "image": big_b64,
                "prompt": "sketch",
                "seed": 77,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(
            big_status,
            StatusCode::OK,
            "oversized edit failed: {}",
            String::from_utf8_lossy(&big_bytes)
        );
        let big_json: Value = serde_json::from_slice(&big_bytes).unwrap();
        assert_eq!(big_json["size"], "32x16");
        {
            let steps = recorded.lock().unwrap().clone();
            let vision_step = steps
                .iter()
                .find(|s| s.kind == GraphKind::Vision)
                .expect("oversized edit must run GraphKind::Vision");
            assert!(
                vision_step.vision_num_patches.unwrap() <= 64,
                "downscaled image must fit vision patch capacity 64"
            );
        }

        // 6. Concurrent VLM chat + image edit sharing the sole feature_slot (feature_slots = 1).
        let chat_req = send_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "omni-test-core",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{small_b64}")}},
                        {"type": "text", "text": "describe"}
                    ]
                }],
                "max_tokens": 3,
                "stream": false
            })),
        );
        let edit_req = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "image": format!("data:image/png;base64,{small_b64}"),
                "prompt": "neon",
                "size": "16x16",
                "seed": 88,
                "num_inference_steps": 2
            })),
        );
        let ((chat_status, _, chat_bytes), (edit_status, _, edit_bytes)) =
            tokio::join!(chat_req, edit_req);
        assert_eq!(
            chat_status,
            StatusCode::OK,
            "concurrent VLM chat failed: {}",
            String::from_utf8_lossy(&chat_bytes)
        );
        assert_eq!(
            edit_status,
            StatusCode::OK,
            "concurrent image edit failed: {}",
            String::from_utf8_lossy(&edit_bytes)
        );

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn diffusion_only_vision_http_discovery_edits_and_generations() {
        use crate::frontend::images::{
            ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings,
        };
        use sha2::{Digest, Sha256};

        // Build an unmarked Qwen-vision Jinja frontend matching Bootstrap::load for diffusion-only cores.
        let vocab: tokenizers::models::bpe::Vocab = (0u32..128)
            .map(|b| {
                let ch = match b {
                    33..=126 => char::from_u32(b).unwrap(),
                    0..=32 => char::from_u32(256 + b).unwrap(),
                    _ => char::from_u32(256 + 33).unwrap(),
                };
                (ch.to_string(), b)
            })
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([
                tokenizers::AddedToken::from("<|vision_start|>", true),
                tokenizers::AddedToken::from("<|vision_end|>", true),
                tokenizers::AddedToken::from("<|image_pad|>", true),
                tokenizers::AddedToken::from("<|video_pad|>", true),
            ])
            .unwrap();
        let image_pad_id = tokenizer.token_to_id("<|image_pad|>").unwrap();
        let video_pad_id = tokenizer.token_to_id("<|video_pad|>").unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);

        let dir = std::env::temp_dir().join(format!(
            "flare-diff-only-vision-http-{}",
            os_random_seed()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let tpl_path = dir.join("chat_template.jinja");
        let raw_tok = tokenizer.to_string(false).unwrap().into_bytes();
        // No `{% mark %}` boundary annotations (diffusion-only cores use unmarked templates).
        let raw_tpl = concat!(
            "{% for m in messages %}",
            "{% if m.content is string %}{{ m.content }}",
            "{% else %}{% for p in m.content %}",
            "{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>",
            "{% elif p.type == 'text' %}{{ p.text }}{% endif %}",
            "{% endfor %}{% endif %}",
            "{% endfor %}",
        )
        .as_bytes();
        std::fs::write(&tok_path, &raw_tok).unwrap();
        std::fs::write(&tpl_path, raw_tpl).unwrap();

        let qwen_image_settings = QwenImageSettings {
            min_pixels: 1024,
            max_pixels: 16_777_216,
            position_side: 48,
            image_token_id: image_pad_id,
            video_token_id: video_pad_id,
        };
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: Some(ImageSettings::Qwen(qwen_image_settings.clone())),
        };
        let frontend = Frontend::load_with_settings_unmarked(
            FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&raw_tok)),
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: Some(crate::frontend::Asset {
                    path: tpl_path,
                    sha256: format!("{:x}", Sha256::digest(raw_tpl)),
                    range: None,
                }),
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let params = vec![CoreParameter {
            name: "guidance_scale".into(),
            default_value: 4.0,
            range: Some(CoreParameterRange { min: 1.0, max: 15.0 }),
        }];
        let (manifest, config) =
            test_diffusion_vision_manifest_and_config(1, params, image_pad_id, vocab_size);
        assert!(config.contract.is_diffusion_only());
        assert_eq!(config.contract.vocabulary, 0);
        assert_eq!(config.contract.cache.page_tokens, 0);
        assert!(config.contract.vision.enabled());
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let declared =
            crate::model::declared_control_tokens(&frontend, &config.contract.frontend).unwrap();
        let frontend = Arc::new(frontend.with_controls(declared));
        let image_processor = Arc::new(
            ImageProcessor::load(
                ImageSettings::Qwen(qwen_image_settings),
                ImageLimits::for_vision(&config.contract.vision, config.limits.max_sequence_tokens)
                    .unwrap(),
            )
            .unwrap(),
        );

        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                16,
                64,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        MockDiffusionExecutor::new(exec_manifest, Arc::new(pattern_rgb));
                    exec.recorded = recorded_exec;
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let capabilities = Arc::new(runtime.capabilities().clone());
        assert!(capabilities.image_editing);
        let response_model = runtime.config().model_id.clone();

        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: Some(image_processor),
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 4 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 4 * 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. /v1/models and /v1/model/info advertise diffusion-only vision image editing.
        let (models_status, _, models_bytes) = send_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(models_status, StatusCode::OK);
        let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
        let card = &models_json["data"][0];
        assert_eq!(
            card["architecture"],
            json!({
                "modality": "text+image->image",
                "input_modalities": ["text", "image"],
                "output_modalities": ["image"],
            })
        );
        assert_eq!(card["flare"]["image_editing"], json!(true));
        assert!(card["flare"]["max_images_per_prompt"].as_u64().unwrap() > 0);

        let (info_status, _, info_bytes) = send_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(info_status, StatusCode::OK);
        let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
        let model_info = &info_json["data"][0]["model_info"];
        assert_eq!(model_info["mode"], json!("image_generation"));
        assert_eq!(model_info["supports_vision"], json!(true));
        assert_eq!(
            model_info["supported_endpoints"],
            json!(["/v1/images/generations", "/v1/images/edits"])
        );

        // 2. Multipart POST /v1/images/edits snaps 64x32 -> 32x16 and runs Vision -> Encode -> Denoise -> Decode.
        let landscape_png =
            encode_image_bytes(64, 32, 3, &pattern_rgb(64, 32, 3), OutputFormat::Png, 90).unwrap();
        let landscape_b64 = base64::engine::general_purpose::STANDARD.encode(&landscape_png);
        recorded.lock().unwrap().clear();
        let (mp_status, _, mp_bytes) = send_multipart(
            addr,
            "/v1/images/edits",
            "bound-diff-only-edit",
            &[
                ("image", Some(("in.png", "image/png")), &landscape_png),
                ("prompt", None, b"watercolor"),
                ("seed", None, b"123"),
                ("num_inference_steps", None, b"2"),
                ("guidance_scale", None, b"6.5"),
            ],
        )
        .await;
        assert_eq!(
            mp_status,
            StatusCode::OK,
            "multipart edit failed: {}",
            String::from_utf8_lossy(&mp_bytes)
        );
        let mp_json: Value = serde_json::from_slice(&mp_bytes).unwrap();
        assert_eq!(mp_json["size"], "32x16");
        let out_png = base64::engine::general_purpose::STANDARD
            .decode(mp_json["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(Cursor::new(out_png)).read_info().unwrap();
        let mut decoded_rgb = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_rgb).unwrap();
        assert_eq!((info.width, info.height), (32, 16));
        assert_eq!(&decoded_rgb[..info.buffer_size()], pattern_rgb(32, 16, 123).as_slice());

        {
            let steps = recorded.lock().unwrap();
            let vision_pos = steps
                .iter()
                .position(|s| s.kind == GraphKind::Vision)
                .expect("edit must run GraphKind::Vision");
            let encode_pos = steps
                .iter()
                .position(|s| s.kind == GraphKind::DiffusionEncode)
                .expect("edit must run GraphKind::DiffusionEncode");
            assert!(vision_pos < encode_pos);
            assert_eq!(
                i32::from_le_bytes(
                    steps[vision_pos].uploads["vision_enc_feature_slot"][0..4]
                        .try_into()
                        .unwrap()
                ),
                0
            );
            assert_eq!(
                i32::from_le_bytes(
                    steps[encode_pos].uploads["vision_feature_slot"][0..4]
                        .try_into()
                        .unwrap()
                ),
                0
            );
            let vis_idx: Vec<i32> = steps[encode_pos].uploads["vision_token_indices"]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert!(vis_idx.iter().any(|&v| v >= 0));
            let denoise = steps
                .iter()
                .find(|s| s.kind == GraphKind::DiffusionDenoise)
                .unwrap();
            assert_eq!(
                f32::from_le_bytes(denoise.uploads["guidance_scale"][0..4].try_into().unwrap()),
                6.5
            );
        }

        // 3. JSON POST /v1/images/edits with n=2 exercises feature_slots=1 backpressure.
        let (json_status, _, json_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "image": format!("data:image/png;base64,{landscape_b64}"),
                "prompt": "neon",
                "size": "16x16",
                "n": 2,
                "seed": 40,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(
            json_status,
            StatusCode::OK,
            "JSON n=2 edit failed: {}",
            String::from_utf8_lossy(&json_bytes)
        );
        let json_body: Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(json_body["data"].as_array().unwrap().len(), 2);

        // 4. JSON POST /v1/images/edits with stream=true emits image_edit.* SSE events.
        let (sse_status, sse_headers, sse_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/edits",
            Some(json!({
                "images": [{ "image_url": format!("data:image/png;base64,{landscape_b64}") }],
                "prompt": "oil",
                "size": "16x16",
                "stream": true,
                "seed": 55,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(sse_status, StatusCode::OK);
        assert!(sse_headers.to_ascii_lowercase().contains("text/event-stream"));
        let sse_text = String::from_utf8(sse_bytes).unwrap();
        assert!(sse_text.contains("event: image_edit.progress"));
        assert!(sse_text.contains("event: image_edit.completed"));

        // 5. POST /v1/images/generations (T2I) on the same vision-capable diffusion-only core
        // runs without GraphKind::Vision and uploads vision_feature_slot = -1.
        recorded.lock().unwrap().clear();
        let (t2i_status, _, t2i_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "mountain sunrise",
                "size": "16x16",
                "seed": 99,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(
            t2i_status,
            StatusCode::OK,
            "T2I generation failed: {}",
            String::from_utf8_lossy(&t2i_bytes)
        );
        let t2i_json: Value = serde_json::from_slice(&t2i_bytes).unwrap();
        let t2i_png = base64::engine::general_purpose::STANDARD
            .decode(t2i_json["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(Cursor::new(t2i_png)).read_info().unwrap();
        let mut decoded_rgb = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_rgb).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        assert_eq!(&decoded_rgb[..info.buffer_size()], pattern_rgb(16, 16, 99).as_slice());

        {
            let steps = recorded.lock().unwrap();
            assert!(steps.iter().all(|s| s.kind != GraphKind::Vision));
            let enc = steps
                .iter()
                .find(|s| s.kind == GraphKind::DiffusionEncode)
                .unwrap();
            assert_eq!(
                i32::from_le_bytes(enc.uploads["vision_feature_slot"][0..4].try_into().unwrap()),
                -1
            );
            let vis_idx: Vec<i32> = enc.uploads["vision_token_indices"]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert!(vis_idx.iter().all(|&v| v == -1));
        }

        // 6. Multipart edit rejects unsupported OpenAI fields and /metrics counts images_edits.
        let (unsup_status, _, unsup_bytes) = send_multipart(
            addr,
            "/v1/images/edits",
            "bound-diff-only-unsup",
            &[
                ("image", Some(("in.png", "image/png")), &landscape_png),
                ("prompt", None, b"watercolor"),
                ("quality", None, b"high"),
            ],
        )
        .await;
        assert_eq!(unsup_status, StatusCode::BAD_REQUEST);
        assert_eq!(
            serde_json::from_slice::<Value>(&unsup_bytes).unwrap()["error"]["code"],
            "unsupported_feature"
        );
        let (metrics_status, _, metrics_bytes) = send_json(addr, "GET", "/metrics", None).await;
        assert_eq!(metrics_status, StatusCode::OK);
        let metrics_text = String::from_utf8(metrics_bytes).unwrap();
        assert!(
            metrics_text.contains("flare_http_requests_total{api=\"images_edits\"} ")
                && !metrics_text.contains("flare_http_requests_total{api=\"images_edits\"} 0\n"),
            "images_edits counter must be non-zero:\n{metrics_text}"
        );

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    fn pattern_rgba(w: u32, h: u32, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        let bias = (seed & 0xff) as u8;
        for y in 0..h {
            for x in 0..w {
                out.push(((x * 13) as u8).wrapping_add(bias));
                out.push(((y * 17) as u8).wrapping_add(bias.wrapping_mul(3)));
                out.push((((x ^ y) * 7) as u8).wrapping_add(bias.wrapping_mul(5)));
                out.push(match (x + y) % 3 {
                    0 => 0,
                    1 => 128,
                    _ => 255,
                });
            }
        }
        out
    }

    #[tokio::test]
    async fn rgba8_round_trips_png_webp_and_jpeg_over_http() {
        let (mut manifest, mut config) = test_diffusion_manifest_and_config(Vec::new());
        let rgba_buf = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "rgb_16x16")
            .unwrap();
        rgba_buf.address = 0x9000_0000;
        rgba_buf.shape = vec![1, 16, 16, 4];
        rgba_buf.strides = vec![16 * 16 * 4, 16 * 4, 4, 1];
        rgba_buf.nbytes = 16 * 16 * 4;
        config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == "decode_16x16")
            .unwrap()
            .outputs[0]
            .kind = crate::model::contract::OutputKind::ImageRgbaU8;

        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                64,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(pattern_rgba),
                    ))
                },
            )
            .unwrap(),
        );
        let frontend = Arc::new(raw_text_frontend());
        let response_model = runtime.config().model_id.clone();
        let capabilities = Arc::new(runtime.capabilities().clone());
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let expected = pattern_rgba(16, 16, 42);

        // PNG preserves RGBA8 alpha channel losslessly.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "alpha",
                "size": "16x16",
                "output_format": "png",
                "seed": 42,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let raw_png = base64::engine::general_purpose::STANDARD
            .decode(body["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(Cursor::new(raw_png)).read_info().unwrap();
        let mut decoded_png = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded_png).unwrap();
        assert_eq!(info.color_type, png::ColorType::Rgba);
        assert_eq!(&decoded_png[..info.buffer_size()], expected.as_slice());

        // WebP preserves RGBA8 alpha channel losslessly.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "alpha",
                "size": "16x16",
                "output_format": "webp",
                "seed": 42,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let raw_webp = base64::engine::general_purpose::STANDARD
            .decode(body["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(raw_webp)).unwrap();
        assert!(decoder.has_alpha());
        let mut decoded_webp = vec![0u8; decoder.output_buffer_size().unwrap()];
        decoder.read_image(&mut decoded_webp).unwrap();
        assert_eq!(decoded_webp, expected);

        // JPEG drops alpha via RGBX and encodes valid RGB output.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "alpha",
                "size": "16x16",
                "output_format": "jpeg",
                "output_compression": 95,
                "seed": 42,
                "num_inference_steps": 2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let raw_jpg = base64::engine::general_purpose::STANDARD
            .decode(body["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let mut decompressor = turbojpeg::Decompressor::new().unwrap();
        let header = decompressor.read_header(&raw_jpg).unwrap();
        assert_eq!((header.width, header.height), (16, 16));
        let mut decoded_jpg = turbojpeg::Image {
            pixels: vec![0u8; header.width * header.height * 3],
            width: header.width,
            pitch: header.width * 3,
            height: header.height,
            format: turbojpeg::PixelFormat::RGB,
        };
        decompressor
            .decompress(&raw_jpg, decoded_jpg.as_deref_mut())
            .unwrap();
        let expected_rgb: Vec<u8> = expected
            .chunks_exact(4)
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        let max_diff = decoded_jpg
            .pixels
            .iter()
            .zip(&expected_rgb)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max_diff < 25, "RGBA->JPEG RGB error {max_diff} too large");

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn images_api_rejects_unsupported_fields_accepts_custom_core_params_records_metrics_and_rejects_pure_diffusion_cache_reset()
    {
        let params = vec![CoreParameter {
            name: "cfg_scale".into(),
            default_value: 3.5,
            range: Some(CoreParameterRange {
                min: 0.0,
                max: 20.0,
            }),
        }];
        let (manifest, mut config) = test_diffusion_manifest_and_config(params);
        // Reject character '!' (token id 33 in raw_text_frontend) via FrontendContract::rejected_tokens.
        config.contract.frontend.rejected_tokens = vec![b'!' as u32];
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                64,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        MockDiffusionExecutor::new(exec_manifest, Arc::new(pattern_rgb));
                    exec.recorded = recorded_exec;
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let frontend = Arc::new(raw_text_frontend());
        let response_model = runtime.config().model_id.clone();
        let capabilities = Arc::new(runtime.capabilities().clone());
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. All unsupported standard OpenAI Images fields must fail closed with unsupported_feature.
        for (field, val) in [
            ("quality", json!("high")),
            ("style", json!("vivid")),
            ("background", json!("transparent")),
            ("moderation", json!("low")),
            ("partial_images", json!(2)),
            ("input_fidelity", json!("high")),
        ] {
            let mut body = json!({ "prompt": "cat" });
            body[field] = val;
            let (status, _, bytes) = send_json(addr, "POST", "/v1/images/generations", Some(body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "field={field}");
            let err: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err["error"]["code"], "unsupported_feature", "field={field}");
        }

        // 2. Subnormal FP32 underflow (nonzero f64 narrowing to 0.0f32) must be rejected.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "cat", "cfg_scale": 1e-50 })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err["error"]["code"], "invalid_request");

        // 3. FrontendContract::rejected_tokens must reject prompts containing banned token '!'.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "hello!" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("outside the prepared frontend contract"),
            "unexpected error: {err}"
        );

        // 4. Custom declared core_parameter (`cfg_scale`) accepted as a top-level field.
        let (status, _, bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "cat",
                "size": "16x16",
                "num_inference_steps": 2,
                "cfg_scale": 7.25
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        {
            let steps = recorded.lock().unwrap();
            let denoise = steps
                .iter()
                .find(|s| s.kind == GraphKind::DiffusionDenoise)
                .expect("expected DiffusionDenoise");
            assert_eq!(
                f32::from_le_bytes(denoise.uploads["cfg_scale"][0..4].try_into().unwrap()),
                7.25
            );
        }

        // 5. Pure-diffusion POST /v1/cache/reset and POST /v1/sleep fail closed with 400.
        let (reset_status, _, reset_bytes) =
            send_json(addr, "POST", "/v1/cache/reset", None).await;
        assert_eq!(reset_status, StatusCode::BAD_REQUEST);
        let reset_err: Value = serde_json::from_slice(&reset_bytes).unwrap();
        assert!(
            reset_err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("prefix cache reset is not supported"),
            "unexpected cache reset error: {reset_err}"
        );
        let (sleep_status, _, sleep_bytes) =
            send_json(addr, "POST", "/v1/sleep", Some(json!({ "level": 1 }))).await;
        assert_eq!(sleep_status, StatusCode::BAD_REQUEST);
        let sleep_err: Value = serde_json::from_slice(&sleep_bytes).unwrap();
        assert!(
            sleep_err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("VMM GPU sleep is not configured"),
            "unexpected sleep error: {sleep_err}"
        );

        // 6. Prometheus /metrics reports images_generations requests and diffusion_* graph launches.
        let (metrics_status, _, metrics_bytes) = send_json(addr, "GET", "/metrics", None).await;
        assert_eq!(metrics_status, StatusCode::OK);
        let metrics_text = String::from_utf8(metrics_bytes).unwrap();
        assert!(
            metrics_text.contains("flare_http_requests_total{api=\"images_generations\"} "),
            "missing images_generations counter:\n{metrics_text}"
        );
        assert!(
            !metrics_text.contains("flare_http_requests_total{api=\"images_generations\"} 0\n"),
            "images_generations counter must be non-zero:\n{metrics_text}"
        );
        for kind in ["diffusion_encode", "diffusion_denoise", "diffusion_decode"] {
            assert!(
                metrics_text.contains(&format!("flare_graph_launches_total{{kind=\"{kind}\"}} ")),
                "missing launch counter for {kind}:\n{metrics_text}"
            );
            assert!(
                !metrics_text.contains(&format!("flare_graph_launches_total{{kind=\"{kind}\"}} 0\n")),
                "launch counter for {kind} must be non-zero:\n{metrics_text}"
            );
        }

        serving.abort();
        runtime.close();
    }

    #[test]
    fn edit_canvas_can_shrink_after_palette_reaches_its_minimum_size() {
        use crate::frontend::images::{ImageLimits, ImageSettings, QwenImageSettings};

        let processor = ImageProcessor::load(
            ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 1024,
                max_pixels: 65_536,
                position_side: 48,
                image_token_id: 200,
                video_token_id: 201,
            }),
            ImageLimits {
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let images = [
            RgbImage::new(256, 256, pattern_rgb(256, 256, 1)).unwrap(),
            RgbImage::new(2, 2, pattern_rgb(2, 2, 2)).unwrap(),
        ];

        // At half scale the palette is one pixel, but the canvas still needs 16 tokens.
        let fitted = fit_images_to_diffusion_budget(&processor, &images, 256, 10, 128).unwrap();
        let processed = processor.process(&fitted).unwrap();
        assert_eq!(processed.geometry[0].tokens, 9);
        assert_eq!(processed.geometry[1].tokens, 1);
        assert!(matches!(
            fit_images_to_diffusion_budget(&processor, &images, 256, 1, 128),
            Err(Error::Admission(AdmissionError::Context(_)))
        ));
    }

    #[test]
    fn extreme_aspect_ratio_image_downscales_within_200_limit() {
        use crate::frontend::images::{
            ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings,
        };
        let vision = crate::model::VisionCapabilities {
            feature_slots: 1,
            features_per_request: 16,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![64],
            patch_features: 0,
        };
        let processor = ImageProcessor::load(
            ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 1024,
                max_pixels: 16_777_216,
                position_side: 48,
                image_token_id: 200,
                video_token_id: 201,
            }),
            ImageLimits::for_vision(&vision, 1024).unwrap(),
        )
        .unwrap();

        // 1990x10 has exact aspect ratio 199:1 (<= 200:1) and exceeds the 64-patch budget.
        let (fw, fh) = fit_single_image_patches(&processor, 1990, 10, 64)
            .expect("199:1 image must downscale cleanly without hitting false >200 aspect rejection");
        let geom = processor.geometry(fw, fh).unwrap();
        assert!(geom.patches <= 64);
        assert!(fw.max(fh) <= fw.min(fh) * 200);

        // 2010x10 exceeds the 200:1 aspect ratio limit and must still be rejected.
        assert!(fit_single_image_patches(&processor, 2010, 10, 64).is_err());
    }

    #[test]
    fn omni_startup_fails_closed_on_unsupported_diffusion_binding_before_readiness() {
        use crate::model::contract::{InputIndexing, ValueBinding, ValueSource};
        use crate::scheduler::PolicyConfig;
        use crate::server::ModelRuntime;

        let (mut manifest, mut config) = omni_manifest_and_config(2);
        let encode_graph = config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.kind == crate::model::contract::GraphOperation::DiffusionEncode)
            .unwrap();
        let buf_name = "unsupported_image_tensor".to_owned();
        let nbytes = 3 * 16 * 16 * 4;
        let host_offset = manifest.input_frame_bytes;
        manifest.input_frame_bytes += nbytes;
        manifest.buffers.push(crate::execution::BufferDescriptor {
            name: buf_name.clone(),
            address: 0x9000_0000,
            nbytes,
            dtype: crate::execution::Dtype::Float32,
            shape: vec![1, 3, 16, 16],
            strides: vec![3 * 16 * 16, 16 * 16, 16, 1],
        });
        manifest
            .graphs
            .iter_mut()
            .find(|g| g.kind == GraphKind::DiffusionEncode)
            .unwrap()
            .input_bindings
            .push(crate::execution::InputBinding {
                buffer_name: buf_name.clone(),
                host_offset,
                nbytes,
            });
        encode_graph.inputs.push(ValueBinding {
            buffer: buf_name,
            source: ValueSource::ImageTensor,
            indexing: InputIndexing::SubmissionRow,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        });

        let frontend = Arc::new(omni_jinja_frontend());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let result = ModelRuntime::start_with_executor(
            manifest,
            config,
            8,
            32,
            frontend,
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
            move |exec_manifest| {
                Ok(MockOmniExecutor::new(
                    exec_manifest,
                    recorded,
                    Arc::new(pattern_rgb),
                ))
            },
        );
        let err = match result {
            Ok(_) => panic!("omni startup must fail closed before readiness on ValueSource::ImageTensor"),
            Err(err) => err,
        };
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("ImageTensor"),
            "unexpected startup error: {}",
            err.message
        );
    }

    #[tokio::test]
    async fn omni_sleep_drains_concurrent_text_and_diffusion_then_resumes_after_wake() {
        use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
        use crate::scheduler::PolicyConfig;
        use crate::server::ModelRuntime;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct MockOmniSleep {
            status: Mutex<SleepStatus>,
        }
        impl SleepController for MockOmniSleep {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                let mut status = self.status.lock().unwrap();
                status.is_sleeping = true;
                status.level = Some(level.as_u8());
                status.reclaimed_bytes = 1 << 30;
                status.kept_mapped_bytes = 1 << 20;
                status.host_backup_bytes = 1 << 30;
                Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                })
            }
            fn wake(&self) -> Result<WakeOutcome> {
                let mut status = self.status.lock().unwrap();
                *status = SleepStatus::default();
                Ok(WakeOutcome {
                    restored_bytes: 1 << 30,
                })
            }
            fn status(&self) -> SleepStatus {
                *self.status.lock().unwrap()
            }
        }

        let (manifest, config) = omni_manifest_and_config(2);
        let frontend = Arc::new(omni_jinja_frontend());
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                frontend.tokenizer(),
                config.contract.vocabulary,
                &config.eos_token_ids,
                &[],
            )
            .unwrap(),
        );
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let denoise_gate_exec = denoise_gate.clone();

        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest,
                config,
                16,
                64,
                frontend.clone(),
                PolicyConfig::default(),
                DiffusionPolicyConfig::default(),
                move |exec_manifest| {
                    let mut exec = MockOmniExecutor::new(
                        exec_manifest,
                        recorded_exec,
                        Arc::new(pattern_rgb),
                    );
                    exec.hold_gates
                        .insert(GraphKind::DiffusionDenoise, denoise_gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        runtime.attach_sleep_controller(Arc::new(MockOmniSleep {
            status: Mutex::new(SleepStatus::default()),
        }));

        let response_model = runtime.config().model_id.clone();
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Text {
                model: runtime.clone(),
                grammar: Some(grammar),
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let app = router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Launch concurrent text chat + diffusion image generation while DiffusionDenoise is held.
        let chat_task = tokio::spawn(send_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "omni-test-core",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "stream": false
            })),
        ));
        let img_task = tokio::spawn(send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "model": "omni-test-core",
                "prompt": "sun",
                "size": "16x16",
                "num_inference_steps": 2,
                "seed": 31
            })),
        ));

        // Wait until DiffusionDenoise is actually in flight so sleep must drain active diffusion work.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !recorded
            .lock()
            .unwrap()
            .iter()
            .any(|s| s.kind == GraphKind::DiffusionDenoise)
        {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for DiffusionDenoise before sleep"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        // Initiate sleep concurrently, then release the denoise gate so both requests drain cleanly.
        let sleep_task = tokio::spawn(send_json(
            addr,
            "POST",
            "/v1/sleep",
            Some(json!({ "level": 1 })),
        ));
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        denoise_gate.store(true, Ordering::Release);

        let (chat_res, img_res, sleep_res) = tokio::join!(chat_task, img_task, sleep_task);
        let (chat_status, _, chat_bytes) = chat_res.unwrap();
        assert_eq!(chat_status, StatusCode::OK, "{}", String::from_utf8_lossy(&chat_bytes));
        let (img_status, _, img_bytes) = img_res.unwrap();
        assert_eq!(img_status, StatusCode::OK, "{}", String::from_utf8_lossy(&img_bytes));
        let (sleep_status, _, sleep_bytes) = sleep_res.unwrap();
        assert_eq!(sleep_status, StatusCode::OK, "{}", String::from_utf8_lossy(&sleep_bytes));
        assert!(runtime.sleep_status().is_sleeping);

        // While sleeping, both chat and image generation must be rejected.
        let (chat_sleep_status, _, _) = send_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "omni-test-core",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2
            })),
        )
        .await;
        assert_eq!(chat_sleep_status, StatusCode::SERVICE_UNAVAILABLE);
        let (img_sleep_status, _, _) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "sun", "size": "16x16" })),
        )
        .await;
        assert_eq!(img_sleep_status, StatusCode::SERVICE_UNAVAILABLE);

        // Wake up and verify both chat and image generation work again.
        let (wake_status, _, wake_bytes) = send_json(addr, "POST", "/v1/wake_up", None).await;
        assert_eq!(wake_status, StatusCode::OK, "{}", String::from_utf8_lossy(&wake_bytes));
        assert!(!runtime.sleep_status().is_sleeping);

        let (chat_after_status, _, chat_after_bytes) = send_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "omni-test-core",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "stream": false
            })),
        )
        .await;
        assert_eq!(
            chat_after_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&chat_after_bytes)
        );
        let (img_after_status, _, img_after_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "model": "omni-test-core",
                "prompt": "moon",
                "size": "16x16",
                "num_inference_steps": 2,
                "seed": 32
            })),
        )
        .await;
        assert_eq!(
            img_after_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&img_after_bytes)
        );

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn pure_diffusion_http_sleep_drains_active_generation_and_resumes_after_wake() {
        use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        struct MockPureDiffusionSleep {
            status: Mutex<SleepStatus>,
        }
        impl SleepController for MockPureDiffusionSleep {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                let host_backup_bytes = if level == SleepLevel::Level1 { 1 << 30 } else { 0 };
                let outcome = SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 2 << 30,
                    kept_mapped_bytes: 1 << 20,
                    host_backup_bytes,
                };
                *self.status.lock().unwrap() = SleepStatus {
                    is_sleeping: true,
                    level: Some(level.as_u8()),
                    reclaimed_bytes: outcome.reclaimed_bytes,
                    kept_mapped_bytes: outcome.kept_mapped_bytes,
                    host_backup_bytes: outcome.host_backup_bytes,
                };
                Ok(outcome)
            }
            fn wake(&self) -> Result<WakeOutcome> {
                *self.status.lock().unwrap() = SleepStatus::default();
                Ok(WakeOutcome {
                    restored_bytes: 2 << 30,
                })
            }
            fn status(&self) -> SleepStatus {
                *self.status.lock().unwrap()
            }
        }

        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let denoise_gate_exec = denoise_gate.clone();
        let exec_manifest = manifest.clone();

        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        MockDiffusionExecutor::new(exec_manifest, Arc::new(pattern_rgb));
                    exec.recorded = recorded_exec;
                    exec.hold_gates
                        .insert(GraphKind::DiffusionDenoise, denoise_gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        runtime.attach_sleep_controller(Arc::new(MockPureDiffusionSleep {
            status: Mutex::new(SleepStatus::default()),
        }));

        let frontend = Arc::new(raw_text_frontend());
        let response_model = runtime.config().model_id.clone();
        let capabilities = Arc::new(runtime.capabilities().clone());
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(state.clone(), &[], 1024 * 1024);
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (health_status, _, health_bytes) = send_json(addr, "GET", "/health", None).await;
        assert_eq!(health_status, StatusCode::OK);
        let health_json: Value = serde_json::from_slice(&health_bytes).unwrap();
        assert_eq!(health_json["status"], "ok");

        // Start an image generation that blocks inside DiffusionDenoise.
        let active_img = tokio::spawn(async move {
            send_json(
                addr,
                "POST",
                "/v1/images/generations",
                Some(json!({
                    "prompt": "aurora",
                    "size": "16x16",
                    "num_inference_steps": 2,
                    "seed": 11
                })),
            )
            .await
        });

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == GraphKind::DiffusionDenoise)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(recorded
            .lock()
            .unwrap()
            .iter()
            .any(|s| s.kind == GraphKind::DiffusionDenoise));

        // Issue POST /v1/sleep while DiffusionDenoise is held in flight.
        let sleep_req = tokio::spawn(async move {
            send_json(addr, "POST", "/v1/sleep", Some(json!({ "level": 1 }))).await
        });

        // Wait until sleep pauses HTTP admission so new image requests get HTTP 503.
        let pause_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < pause_deadline {
            if !*state.accepting.lock().unwrap() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(!*state.accepting.lock().unwrap());
        assert!(!runtime.sleep_status().is_sleeping);
        let (paused_status, _, _) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({ "prompt": "blocked", "size": "16x16" })),
        )
        .await;
        assert_eq!(paused_status, StatusCode::SERVICE_UNAVAILABLE);

        // Release held DiffusionDenoise so active generation finishes and sleep completes.
        denoise_gate.store(true, Ordering::Release);
        let (img_status, _, img_bytes) = active_img.await.unwrap();
        assert_eq!(
            img_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&img_bytes)
        );
        let (sleep_status, _, sleep_bytes) = sleep_req.await.unwrap();
        assert_eq!(
            sleep_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&sleep_bytes)
        );
        let sleep_json: Value = serde_json::from_slice(&sleep_bytes).unwrap();
        assert_eq!(sleep_json["is_sleeping"], true);
        assert_eq!(sleep_json["level"], 1);
        assert_eq!(sleep_json["reclaimed_bytes"], 2u64 << 30);
        assert_eq!(sleep_json["evicted_checkpoints"], 0);
        assert_eq!(sleep_json["evicted_pages"], 0);

        // GET /v1/sleep and GET /health reflect sleeping state; POST /v1/cache/reset stays 400.
        let (status_code, _, status_bytes) = send_json(addr, "GET", "/v1/sleep", None).await;
        assert_eq!(status_code, StatusCode::OK);
        let status_json: Value = serde_json::from_slice(&status_bytes).unwrap();
        assert_eq!(status_json["is_sleeping"], true);
        assert_eq!(status_json["level"], 1);

        let (health_sleep_status, _, health_sleep_bytes) =
            send_json(addr, "GET", "/health", None).await;
        assert_eq!(health_sleep_status, StatusCode::OK);
        let health_sleep_json: Value = serde_json::from_slice(&health_sleep_bytes).unwrap();
        assert_eq!(health_sleep_json["status"], "sleeping");
        assert_eq!(health_sleep_json["level"], 1);

        let (reset_status, _, _) = send_json(addr, "POST", "/v1/cache/reset", None).await;
        assert_eq!(reset_status, StatusCode::BAD_REQUEST);

        // Downgrade Level 1 -> Level 2 works; Level 2 -> Level 1 returns 400.
        let (l2_status, _, l2_bytes) =
            send_json(addr, "POST", "/v1/sleep", Some(json!({ "level": 2 }))).await;
        assert_eq!(l2_status, StatusCode::OK);
        let l2_json: Value = serde_json::from_slice(&l2_bytes).unwrap();
        assert_eq!(l2_json["level"], 2);
        let (l1_status, _, _) =
            send_json(addr, "POST", "/v1/sleep", Some(json!({ "level": 1 }))).await;
        assert_eq!(l1_status, StatusCode::BAD_REQUEST);

        // Wake up and verify normal image generation resumes.
        let (wake_status, _, wake_bytes) = send_json(addr, "POST", "/v1/wake_up", None).await;
        assert_eq!(
            wake_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&wake_bytes)
        );
        let wake_json: Value = serde_json::from_slice(&wake_bytes).unwrap();
        assert_eq!(wake_json["is_sleeping"], false);
        assert_eq!(wake_json["restored_bytes"], 2u64 << 30);

        let (after_status, _, after_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "sunrise",
                "size": "16x16",
                "num_inference_steps": 2,
                "seed": 22
            })),
        )
        .await;
        assert_eq!(
            after_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&after_bytes)
        );

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn pure_diffusion_http_sleep_drain_timeout_restores_admission() {
        use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        struct NoopSleep;
        impl SleepController for NoopSleep {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 0,
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 0,
                })
            }
            fn wake(&self) -> Result<WakeOutcome> {
                Ok(WakeOutcome { restored_bytes: 0 })
            }
            fn status(&self) -> SleepStatus {
                SleepStatus::default()
            }
        }

        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let denoise_gate_exec = denoise_gate.clone();
        let exec_manifest = manifest.clone();

        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        MockDiffusionExecutor::new(exec_manifest, Arc::new(pattern_rgb));
                    exec.recorded = recorded_exec;
                    exec.hold_gates
                        .insert(GraphKind::DiffusionDenoise, denoise_gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        runtime.attach_sleep_controller(Arc::new(NoopSleep));

        let frontend = Arc::new(raw_text_frontend());
        let response_model = runtime.config().model_id.clone();
        let capabilities = Arc::new(runtime.capabilities().clone());
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(Semaphore::new(2)),
            ingress_slots: Arc::new(Semaphore::new(8)),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(state, &[], 1024 * 1024);
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let active_img = tokio::spawn(async move {
            send_json(
                addr,
                "POST",
                "/v1/images/generations",
                Some(json!({
                    "prompt": "held",
                    "size": "16x16",
                    "num_inference_steps": 2,
                    "seed": 17
                })),
            )
            .await
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == GraphKind::DiffusionDenoise)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Sleep with a short 1s timeout hits 409 Conflict while DiffusionDenoise is held.
        let (sleep_status, _, _) = send_json(
            addr,
            "POST",
            "/v1/sleep?level=1&timeout_seconds=1",
            None,
        )
        .await;
        assert_eq!(sleep_status, StatusCode::CONFLICT);
        assert!(!runtime.sleep_status().is_sleeping);

        // Release gate -> original request finishes AND admission was restored for new requests.
        denoise_gate.store(true, Ordering::Release);
        let (orig_status, _, _) = active_img.await.unwrap();
        assert_eq!(orig_status, StatusCode::OK);

        let (next_status, _, next_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "after-timeout",
                "size": "16x16",
                "num_inference_steps": 2,
                "seed": 18
            })),
        )
        .await;
        assert_eq!(
            next_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&next_bytes)
        );

        // Hold a direct runtime.generate(...) request with HTTP ingress empty so
        // POST /v1/sleep passes wait_for_ingress_drain and times out inside
        // DiffusionRuntime::sleep(...), exercising AdmissionPauseGuard::reopen()
        // end-to-end through HTTP.
        recorded.lock().unwrap().clear();
        denoise_gate.store(false, Ordering::Release);
        let direct_req = crate::server::diffusion_runtime::DiffusionRequest {
            prompt_tokens: vec![1, 2, 3],
            prompt_positions: Vec::new(),
            vision_token_indices: Vec::new(),
            vision_images: Vec::new(),
            resolution_index: 0,
            total_steps: 2,
            seed: 19,
            core_parameters: std::collections::BTreeMap::new(),
        };
        let mut direct_gens = runtime.generate(vec![direct_req]).unwrap();
        let direct_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < direct_deadline {
            if recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == GraphKind::DiffusionDenoise)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let (rt_sleep_status, _, _) =
            send_json(addr, "POST", "/v1/sleep?level=1&timeout_seconds=1", None).await;
        assert_eq!(rt_sleep_status, StatusCode::CONFLICT);
        assert!(!runtime.sleep_status().is_sleeping);
        assert!(runtime.healthy());

        denoise_gate.store(true, Ordering::Release);
        let mut direct_done = false;
        while let Some(ev) = direct_gens[0].events.recv().await {
            if matches!(
                ev,
                crate::server::diffusion_runtime::DiffusionEvent::Completed(_)
            ) {
                direct_done = true;
                break;
            }
        }
        assert!(direct_done);

        let (post_rt_status, _, post_rt_bytes) = send_json(
            addr,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "prompt": "after-runtime-timeout",
                "size": "16x16",
                "num_inference_steps": 2,
                "seed": 20
            })),
        )
        .await;
        assert_eq!(
            post_rt_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&post_rt_bytes)
        );

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }
}
