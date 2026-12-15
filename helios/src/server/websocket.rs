/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persistent WebSocket transport for `GET /v1/responses` with connection-local
//! continuation state (`previous_response_id`) dropped on disconnect.

use super::{HttpState, admit_generation_with_wake, http, inference, protocol::Protocol};
use crate::frontend::RenderedPrefix;
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::StatusCode,
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    sync::{Arc, atomic::Ordering},
    time::Instant,
};
use tokio::sync::watch;

/// Maximum memory retained in a single WebSocket connection's 1-entry cache.
const WEBSOCKET_LOCAL_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Connection-scoped state for the most recent completed or incomplete response
/// on one `GET /v1/responses` WebSocket. Dropped immediately on socket close.
#[derive(Clone, Debug)]
pub(super) struct CachedResponse {
    pub id: String,
    /// Canonical conversation items through this response's output, excluding
    /// top-level `instructions` (which remain per-request).
    pub conversation: Vec<inference::Message>,
    /// Verified rendered prompt prefix handle for incremental delta tokenization.
    pub prefix: Option<Arc<RenderedPrefix>>,
    pub estimated_bytes: usize,
}

impl CachedResponse {
    pub fn new(
        id: String,
        conversation: Vec<inference::Message>,
        prefix: Option<Arc<RenderedPrefix>>,
    ) -> Self {
        let estimated_bytes = std::mem::size_of::<Self>()
            + id.len()
            + estimate_messages_bytes(&conversation)
            + prefix.as_ref().map_or(0, |p| p.estimated_bytes());
        Self {
            id,
            conversation,
            prefix,
            estimated_bytes,
        }
    }
}

fn estimate_messages_bytes(messages: &[inference::Message]) -> usize {
    messages
        .iter()
        .map(|message| {
            std::mem::size_of::<inference::Message>()
                + message.phase.as_ref().map_or(0, String::len)
                + message.parts.iter().map(estimate_part_bytes).sum::<usize>()
        })
        .sum()
}

fn estimate_part_bytes(part: &inference::Part) -> usize {
    let base = std::mem::size_of::<inference::Part>();
    match part {
        inference::Part::Text(s)
        | inference::Part::Image(s)
        | inference::Part::Reasoning(s) => base + s.len(),
        inference::Part::ToolCall {
            id,
            name,
            arguments,
            arguments_source,
        } => {
            base + id.as_ref().map_or(0, String::len)
                + name.len()
                + estimate_json_bytes(arguments)
                + arguments_source.as_ref().map_or(0, String::len)
        }
        inference::Part::ToolResult {
            id,
            name,
            content,
            ..
        } => {
            base + id.as_ref().map_or(0, String::len)
                + name.as_ref().map_or(0, String::len)
                + content.iter().map(estimate_part_bytes).sum::<usize>()
        }
    }
}

fn estimate_json_bytes(value: &Value) -> usize {
    match value {
        Value::Null | Value::Bool(_) => 8,
        Value::Number(_) => 16,
        Value::String(s) => std::mem::size_of::<String>() + s.len(),
        Value::Array(items) => {
            std::mem::size_of::<Vec<Value>>()
                + items.iter().map(estimate_json_bytes).sum::<usize>()
        }
        Value::Object(map) => {
            std::mem::size_of::<serde_json::Map<String, Value>>()
                + map
                    .iter()
                    .map(|(k, v)| std::mem::size_of::<String>() + k.len() + estimate_json_bytes(v))
                    .sum::<usize>()
        }
    }
}

pub(super) fn non_websocket_error() -> Response {
    http::error(
        Protocol::Responses,
        StatusCode::BAD_REQUEST,
        "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
    )
}

pub(super) async fn responses_websocket(
    State(state): State<Arc<HttpState>>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    responses_websocket_with_cache_limit(state, upgrade, WEBSOCKET_LOCAL_MAX_BYTES).await
}

pub(super) async fn responses_websocket_with_cache_limit(
    state: Arc<HttpState>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
) -> Response {
    let Ok(ws) = upgrade else {
        return non_websocket_error();
    };
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, axum::Json(body)).into_response();
    }
    if !state.runtime.healthy() {
        return http::error(
            Protocol::Responses,
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let limit = state.max_body_bytes;
    ws.max_message_size(limit)
        .max_frame_size(limit)
        .on_upgrade(move |socket| serve_socket(state, socket, local_max_bytes))
}

fn ws_error_event(status: StatusCode, mut body: Value) -> Value {
    let error = body
        .as_object_mut()
        .and_then(|map| map.remove("error"))
        .unwrap_or(body);
    json!({
        "type": "error",
        "status": status.as_u16(),
        "error": error,
    })
}

async fn send_ws_error(socket: &mut WebSocket, status: StatusCode, body: Value) -> bool {
    let text = ws_error_event(status, body).to_string();
    socket.send(Message::Text(text.into())).await.is_ok()
}

async fn serve_socket(state: Arc<HttpState>, mut socket: WebSocket, local_max_bytes: usize) {
    let mut shutdown = state.shutdown_tx.subscribe();
    let mut local_cache: Option<Arc<CachedResponse>> = None;
    loop {
        if *shutdown.borrow() {
            let _ = socket.send(Message::Close(None)).await;
            break;
        }
        let next = tokio::select! {
            _ = shutdown.changed() => {
                let _ = socket.send(Message::Close(None)).await;
                break;
            }
            message = socket.recv() => message,
        };
        let Some(Ok(message)) = next else {
            break;
        };
        match message {
            Message::Text(text) => {
                if !handle_text_frame(
                    &state,
                    &mut socket,
                    &mut shutdown,
                    &mut local_cache,
                    local_max_bytes,
                    text.into(),
                )
                .await
                {
                    break;
                }
            }
            Message::Binary(_) => {
                if !send_ws_error(
                    &mut socket,
                    StatusCode::BAD_REQUEST,
                    Protocol::Responses.error(
                        StatusCode::BAD_REQUEST,
                        "WebSocket frames must be UTF-8 JSON text",
                    ),
                )
                .await
                {
                    break;
                }
            }
            Message::Ping(payload) => {
                if socket.send(Message::Pong(payload)).await.is_err() {
                    break;
                }
            }
            Message::Pong(_) => {}
            Message::Close(_) => break,
        }
    }
}

async fn handle_text_frame(
    state: &Arc<HttpState>,
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    local_cache: &mut Option<Arc<CachedResponse>>,
    local_max_bytes: usize,
    raw_bytes: axum::body::Bytes,
) -> bool {
    let parsed: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(value) => value,
        Err(error) => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid JSON WebSocket frame: {error}"),
                ),
            )
            .await;
        }
    };
    let Some(object) = parsed.as_object() else {
        return send_ws_error(
            socket,
            StatusCode::BAD_REQUEST,
            Protocol::Responses.error(
                StatusCode::BAD_REQUEST,
                "WebSocket event must be a JSON object",
            ),
        )
        .await;
    };
    match object.get("type").and_then(Value::as_str) {
        Some("response.create") => {}
        Some("response.cancel") => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "no response is currently in progress",
                ),
            )
            .await;
        }
        _ => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "unsupported WebSocket event type; expected response.create",
                ),
            )
            .await;
        }
    }
    if object.get("stream") == Some(&Value::Bool(false)) {
        return send_ws_error(
            socket,
            StatusCode::BAD_REQUEST,
            Protocol::Responses.error(
                StatusCode::BAD_REQUEST,
                "stream=false is not supported over WebSocket; WebSocket responses always stream events",
            ),
        )
        .await;
    }
    let ingress = match admit_generation_with_wake(state).await {
        Ok(permit) => permit,
        Err((status, message)) => {
            return send_ws_error(socket, status, Protocol::Responses.error(status, message)).await;
        }
    };
    struct TouchActivityOnDrop<'a>(&'a HttpState);
    impl Drop for TouchActivityOnDrop<'_> {
        fn drop(&mut self) {
            self.0.touch_activity();
        }
    }
    let _activity_guard = TouchActivityOnDrop(state);
    state.runtime.metrics().http_requests[Protocol::Responses.request_metric(false)]
        .fetch_add(1, Ordering::Relaxed);
    let mut first_response = state.first_response.observe(Instant::now());
    let ingress_ns = super::observation::monotonic_ns();
    let started = match http::start_generation(
        state.clone(),
        Protocol::Responses,
        http::StartMode::WebSocket,
        raw_bytes,
        "identity".into(),
        ingress,
        local_cache.clone(),
        ingress_ns,
    )
    .await
    {
        http::StartGenerationResult::Started(started) => started,
        http::StartGenerationResult::Error { status, body, .. } => {
            return send_ws_error(socket, status, body).await;
        }
        http::StartGenerationResult::Count(_) => unreachable!(),
    };
    let http::StartedGeneration {
        id,
        mut delivery,
        ..
    } = started;
    // Stage connection-local cache updates until the terminal completion frame
    // has been written to the socket so mid-finish cancellation cannot publish
    // a cancelled response and the loop exits before polling socket.recv() again.
    let mut pending_cache: Option<Arc<CachedResponse>> = None;
    let mut next_sequence: u64 = 0;
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                drop(delivery);
                let _ = socket.send(Message::Close(None)).await;
                return false;
            }
            event = delivery.next() => {
                match event {
                    Some(http::Delivery::Cached(cached)) => {
                        pending_cache = Some(cached);
                    }
                    Some(http::Delivery::Frame(frame)) => {
                        if super::latency::stream_text(&frame.data) {
                            first_response.output();
                        }
                        if let Some(seq) = frame.data.get("sequence_number").and_then(Value::as_u64) {
                            next_sequence = seq.saturating_add(1);
                        }
                        let terminal = matches!(
                            frame.data.get("type").and_then(Value::as_str),
                            Some("response.completed" | "response.incomplete")
                        );
                        if socket
                            .send(Message::Text(frame.data.to_string().into()))
                            .await
                            .is_err()
                        {
                            return false;
                        }
                        if terminal {
                            if let Some(cached) = pending_cache.take() {
                                if cached.estimated_bytes <= local_max_bytes {
                                    *local_cache = Some(cached);
                                } else {
                                    *local_cache = None;
                                }
                            }
                            drop(delivery);
                            return true;
                        }
                    }
                    Some(http::Delivery::Failed(error, frame)) => {
                        if state.log_to_stderr {
                            http::log_failure(&id, "websocket", &error);
                        }
                        drop(delivery);
                        return socket
                            .send(Message::Text(frame.data.to_string().into()))
                            .await
                            .is_ok();
                    }
                    Some(http::Delivery::Complete(_)) | None => {
                        return true;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) | Some(Ok(Message::Close(_))) => {
                        return false;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            return false;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => {
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "WebSocket frames must be UTF-8 JSON text",
                            ),
                        )
                        .await
                        {
                            return false;
                        }
                    }
                    Some(Ok(Message::Text(mid_text))) => {
                        let is_cancel = serde_json::from_str::<Value>(mid_text.as_str())
                            .ok()
                            .and_then(|v| v.get("type").and_then(Value::as_str).map(|t| t == "response.cancel"))
                            .unwrap_or(false);
                        if is_cancel {
                            drop(delivery);
                            let cancelled = json!({
                                "type": "response.cancelled",
                                "sequence_number": next_sequence,
                                "response": {
                                    "id": id,
                                    "object": "response",
                                    "status": "cancelled",
                                }
                            });
                            return socket
                                .send(Message::Text(cancelled.to_string().into()))
                                .await
                                .is_ok();
                        }
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "a response is already in progress on this WebSocket connection",
                            ),
                        )
                        .await
                        {
                            return false;
                        }
                    }
                }
            }
        }
    }
}
