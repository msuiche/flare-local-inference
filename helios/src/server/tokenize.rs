/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{HttpState, http, metrics::Metrics, models, protocol, request};
use crate::Result;
use axum::{
    Extension, Json,
    extract::{Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{sync::Arc, sync::atomic::Ordering, time::Duration};
use tokio::sync::OwnedSemaphorePermit;

/// Upper bound on counted tokens for one request. Over-context prompts remain
/// countable (unlike `/v1/messages/count_tokens`, which rejects them), but a
/// finite bound keeps the transient allocations of one large request from
/// amplifying while ingress and frontend permits are held.
const TOKENIZE_TOKEN_MULTIPLIER: usize = 4;

#[derive(Deserialize)]
struct Options {
    model: Option<String>,
    prompt: Option<String>,
    add_special_tokens: Option<bool>,
    return_token_strs: Option<bool>,
    chat_template: Option<String>,
    mm_processor_kwargs: Option<serde_json::Map<String, Value>>,
    media_io_kwargs: Option<serde_json::Map<String, Value>>,
}

#[derive(Serialize)]
struct TokenizeResponse<'a> {
    count: usize,
    max_model_len: usize,
    tokens: &'a [u32],
    token_strs: Option<Vec<Option<String>>>,
}

fn wire_error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    http::error(protocol::Protocol::Chat, status, message)
}

fn validate_body(body: &Value, opts: &Options) -> Result<()> {
    let fields = body.as_object().ok_or("expected a JSON object")?;
    // Serializers emit explicit `null` for omitted fields, so selectors are
    // presence-checked by value, not by key.
    let has_prompt = fields.get("prompt").is_some_and(|value| !value.is_null());
    let has_messages = fields.get("messages").is_some_and(|value| !value.is_null());
    if has_prompt && has_messages {
        return Err("prompt and messages cannot both be supplied".into());
    }
    if !has_prompt && !has_messages {
        return Err("provide a prompt or messages".into());
    }
    if opts.chat_template.is_some() {
        return Err("request chat templates are disabled".into());
    }
    if opts.mm_processor_kwargs.as_ref().is_some_and(|options| !options.is_empty()) {
        return Err("request multimodal processor overrides are disabled".into());
    }
    if opts.media_io_kwargs.as_ref().is_some_and(|options| !options.is_empty()) {
        return Err("request media I/O overrides are disabled".into());
    }
    if fields.get("truncation").is_some_and(|value| !value.is_null() && value != &Value::Bool(false)) {
        return Err("truncation is not supported".into());
    }
    for name in ["truncate_prompt_tokens", "truncation_side"] {
        if fields.get(name).is_some_and(|value| !value.is_null()) {
            return Err(format!("{name} is not supported").into());
        }
    }
    if fields.get("max_length").is_some_and(|value| !value.is_null()) {
        return Err("max_length is not supported".into());
    }
    // No field is silently dropped on either input shape: anything outside
    // the honoured set is rejected by name. Explicit `null` counts as absent,
    // matching the selector checks above and serialized omitted fields.
    if has_prompt {
        for name in fields.iter().filter(|(_, value)| !value.is_null()).map(|(name, _)| name) {
            if !matches!(
                name.as_str(),
                "model" | "prompt" | "add_special_tokens" | "return_token_strs" | "chat_template"
                    | "mm_processor_kwargs" | "media_io_kwargs" | "truncation" | "max_length"
                    | "truncate_prompt_tokens" | "truncation_side"
            ) {
                return Err(format!("unsupported prompt field: {name}").into());
            }
        }
    } else {
        // The prompt encoder owns chat special tokens and Chat Completions
        // never runs the tokenizer post-processor, so a second BOS pass here
        // would only diverge from what generation would submit.
        if opts.add_special_tokens == Some(true) {
            return Err("add_special_tokens is not supported for chat requests; the chat template owns special tokens".into());
        }
        // Only fields the shared Chat pipeline reads: `thinking`, `include`,
        // and `max_output_tokens` belong to the Messages and Responses
        // protocols and are rejected by name here; `metadata` is parsed by
        // the pipeline but only echoes in the response, so it never changes
        // the count.
        for name in fields.iter().filter(|(_, value)| !value.is_null()).map(|(name, _)| name) {
            if !matches!(
                name.as_str(),
                "model" | "messages" | "tools" | "tool_choice" | "response_format"
                    | "thinking_token_budget" | "reasoning_effort" | "chat_template_kwargs"
                    | "add_generation_prompt" | "continue_final_message" | "add_special_tokens"
                    | "return_token_strs" | "max_tokens" | "max_completion_tokens" | "metadata"
                    | "chat_template" | "mm_processor_kwargs" | "media_io_kwargs" | "truncation"
                    | "max_length" | "truncate_prompt_tokens" | "truncation_side"
                    | "documents" | "enable_thinking"
            ) {
                return Err(format!("unsupported chat field: {name}").into());
            }
        }
    }
    Ok(())
}

fn tokenize(state: &HttpState, body: Value, raw: &[u8], opts: Options) -> Result<Response> {
    validate_body(&body, &opts)?;
    let (model, grammar) = state.text_runtime()?;
    let frontend = &state.frontend;
    let config = state.runtime.config();
    let wants_strs = opts.return_token_strs.unwrap_or(false);
    let tokens = if let Some(text) = opts.prompt {
        frontend.encode(&text, opts.add_special_tokens.unwrap_or(true))?
    } else {
        let mut decoded = protocol::decode(protocol::Protocol::Chat, body, false)?;
        if decoded.request.tools.iter().any(|tool| tool.strict) {
            protocol::attach_raw_strict_tool_parameters(protocol::Protocol::Chat, raw, &mut decoded.request.tools)?;
        }
        request::compile_strict_validators_requiring_raw(grammar, &decoded.request)?;
        decoded.request.options.thinking_budget =
            decoded.request.options.thinking_budget.or(state.thinking_token_budget.map(
                |tokens| super::inference::ThinkingBudget::Required(u64::from(tokens)),
            ));
        let prepared = request::prepare_for_tokenization(
            frontend, state.images.as_deref(), grammar, model.config(), &decoded.request,
            model.input_store(),
        )?;
        prepared.prompt.tokens
    };
    let limit = TOKENIZE_TOKEN_MULTIPLIER.saturating_mul(config.limits.max_sequence_tokens);
    if tokens.len() > limit {
        return Err(format!("prompt exceeds the {limit}-token tokenization limit").into());
    }
    if tokens.iter().any(|token| config.contract.frontend.rejected_tokens.contains(token)) {
        return Err("prompt contains an input token outside the prepared frontend contract".into());
    }
    // Input-only vision IDs above the vocabulary have no string form and
    // serialize as null entries here.
    let token_strs = wants_strs.then(|| {
        tokens
            .iter()
            .map(|&id| frontend.tokenizer().id_to_token(id))
            .collect::<Vec<_>>()
    });
    let response = TokenizeResponse {
        count: tokens.len(),
        max_model_len: config.limits.max_sequence_tokens,
        tokens: &tokens,
        token_strs,
    };
    Ok(Json(response).into_response())
}

pub(super) async fn handle(
    State(state): State<Arc<HttpState>>,
    Extension(names): Extension<Arc<[String]>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    // Count at handler entry like `generate` does: behind auth and
    // admission, before the body is read, so transport failures count too.
    state.runtime.metrics().http_requests[Metrics::HTTP_REQUEST_TOKENIZE].fetch_add(1, Ordering::Relaxed);
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let bytes = match tokio::time::timeout(
        Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), state.max_body_bytes),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => return wire_error(StatusCode::PAYLOAD_TOO_LARGE, error),
        Err(_) => return wire_error(StatusCode::REQUEST_TIMEOUT, "request body read timed out"),
    };
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => return wire_error(StatusCode::SERVICE_UNAVAILABLE, "native frontend is shutting down"),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = ingress;
        let (body, raw) = match http::decode_json_body(&bytes, &encoding, state.max_body_bytes) {
            Ok(body) => body,
            Err((status, error)) => return wire_error(status, error),
        };
        let opts: Options = match Options::deserialize(&body) {
            Ok(opts) => opts,
            Err(error) => return wire_error(StatusCode::BAD_REQUEST, error),
        };
        if let Some(model) = &opts.model {
            if !names.contains(model) {
                return (StatusCode::NOT_FOUND, Json(models::model_not_found_body(model))).into_response();
            }
        }
        match tokenize(&state, body, &raw, opts) {
            Ok(response) => response,
            Err(error) => {
                let (status, body) = http::preparation_error(error).into_http_parts(&state, protocol::Protocol::Chat);
                (status, Json(body)).into_response()
            },
        }
    })
    .await
    {
        Ok(response) => response,
        Err(error) => wire_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    }
}
