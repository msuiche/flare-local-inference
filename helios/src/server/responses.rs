/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded in-memory response retention (`store: true`) and `GET`/`DELETE`
//! handlers for `/v1/responses/{id}`.

use super::{HttpState, http, inference, protocol::Protocol};
use crate::frontend::RenderedPrefix;
use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Default maximum number of responses retained in the server-wide store.
pub(super) const DEFAULT_MAX_ENTRIES: usize = 1024;
/// Default maximum estimated bytes retained in the server-wide store (256 MiB).
pub(super) const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Default idle time-to-live for entries in the server-wide store.
pub(super) const DEFAULT_TTL: Duration = Duration::from_secs(3600);

/// Retained continuation state for a completed or incomplete Responses turn.
///
/// Used both for connection-local `GET /v1/responses` WebSocket state
/// (`response == None`) and for `store: true` entries in [`ResponseStore`]
/// (`response == Some(_)`).
#[derive(Clone, Debug)]
pub(super) struct CachedResponse {
    pub id: String,
    /// Canonical conversation items through this response's output, excluding
    /// top-level `instructions` (which remain per-request).
    pub conversation: Vec<inference::Message>,
    /// Verified rendered prompt prefix handle for incremental delta tokenization.
    pub prefix: Option<Arc<RenderedPrefix>>,
    /// Serialized Responses object returned by `GET /v1/responses/{id}` when
    /// `store: true`.
    pub response: Option<Value>,
    pub estimated_bytes: usize,
}

impl CachedResponse {
    pub fn new(
        id: String,
        conversation: Vec<inference::Message>,
        prefix: Option<Arc<RenderedPrefix>>,
        response: Option<Value>,
    ) -> Self {
        let estimated_bytes = std::mem::size_of::<Self>()
            + id.len()
            + estimate_messages_bytes(&conversation)
            + prefix.as_ref().map_or(0, |p| p.estimated_bytes())
            + response.as_ref().map_or(0, estimate_json_bytes);
        Self {
            id,
            conversation,
            prefix,
            response,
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

struct Slot {
    value: Arc<CachedResponse>,
    last_accessed: Instant,
    access_tick: u64,
}

struct ResponseStoreInner {
    entries: HashMap<String, Slot>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    next_tick: u64,
}

impl ResponseStoreInner {
    fn alloc_tick(&mut self) -> u64 {
        let tick = self.next_tick;
        self.next_tick = self.next_tick.wrapping_add(1);
        tick
    }

    fn is_expired(&self, last_accessed: Instant, now: Instant) -> bool {
        now.saturating_duration_since(last_accessed) >= self.ttl
    }

    fn remove_entry(&mut self, id: &str) -> Option<Slot> {
        let removed = self.entries.remove(id)?;
        self.total_bytes = self
            .total_bytes
            .saturating_sub(removed.value.estimated_bytes);
        Some(removed)
    }

    fn evict_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let total_bytes = &mut self.total_bytes;
        self.entries.retain(|_, slot| {
            if now.saturating_duration_since(slot.last_accessed) >= ttl {
                *total_bytes = total_bytes.saturating_sub(slot.value.estimated_bytes);
                false
            } else {
                true
            }
        });
    }

    fn evict_oldest_live(&mut self) -> bool {
        let Some(oldest_id) = self
            .entries
            .iter()
            .min_by_key(|(_, slot)| (slot.last_accessed, slot.access_tick))
            .map(|(id, _)| id.clone())
        else {
            return false;
        };
        self.remove_entry(&oldest_id).is_some()
    }
}

/// Bounded thread-safe server-wide LRU and idle-TTL store for `store: true`
/// Responses entries.
pub(super) struct ResponseStore {
    inner: Mutex<ResponseStoreInner>,
}

impl Default for ResponseStore {
    fn default() -> Self {
        Self::with_limits(DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES, DEFAULT_TTL)
    }
}

impl ResponseStore {
    pub fn with_limits(max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            inner: Mutex::new(ResponseStoreInner {
                entries: HashMap::new(),
                total_bytes: 0,
                max_entries,
                max_bytes,
                ttl,
                next_tick: 1,
            }),
        }
    }

    pub fn insert(&self, entry: Arc<CachedResponse>) -> bool {
        self.insert_at(entry, Instant::now())
    }

    pub fn get(&self, id: &str) -> Option<Arc<CachedResponse>> {
        self.get_at(id, Instant::now())
    }

    pub fn delete(&self, id: &str) -> bool {
        self.delete_at(id, Instant::now())
    }

    pub(crate) fn insert_at(&self, entry: Arc<CachedResponse>, now: Instant) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.evict_expired(now);
        if inner.max_entries == 0 || entry.estimated_bytes > inner.max_bytes {
            inner.remove_entry(&entry.id);
            return false;
        }
        inner.remove_entry(&entry.id);
        while inner.entries.len() >= inner.max_entries
            || inner.total_bytes.saturating_add(entry.estimated_bytes) > inner.max_bytes
        {
            if !inner.evict_oldest_live() {
                break;
            }
        }
        let access_tick = inner.alloc_tick();
        inner.total_bytes = inner.total_bytes.saturating_add(entry.estimated_bytes);
        inner.entries.insert(
            entry.id.clone(),
            Slot {
                value: entry,
                last_accessed: now,
                access_tick,
            },
        );
        true
    }

    pub(crate) fn get_at(&self, id: &str, now: Instant) -> Option<Arc<CachedResponse>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ttl = inner.ttl;
        let access_tick = inner.next_tick;
        match inner.entries.get_mut(id) {
            None => None,
            Some(slot) if now.saturating_duration_since(slot.last_accessed) >= ttl => {
                inner.remove_entry(id);
                None
            }
            Some(slot) => {
                slot.last_accessed = now;
                slot.access_tick = access_tick;
                let value = slot.value.clone();
                inner.next_tick = access_tick.wrapping_add(1);
                Some(value)
            }
        }
    }

    pub(crate) fn delete_at(&self, id: &str, now: Instant) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(removed) = inner.remove_entry(id) else {
            return false;
        };
        !inner.is_expired(removed.last_accessed, now)
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (inner.entries.len(), inner.total_bytes)
    }
}

fn not_found(id: &str) -> Response {
    http::error(
        Protocol::Responses,
        StatusCode::NOT_FOUND,
        format!("Response with id '{id}' not found."),
    )
}

/// Handler for `GET /v1/responses/{id}`.
pub(super) async fn retrieve(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
) -> Response {
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, Json(body)).into_response();
    }
    if let Some(cached) = state.responses.get(&id)
        && let Some(response) = cached.response.as_ref()
    {
        return Json(response).into_response();
    }
    not_found(&id)
}

/// Handler for `DELETE /v1/responses/{id}`.
pub(super) async fn delete(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
) -> Response {
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, Json(body)).into_response();
    }
    if !state.responses.delete(&id) {
        return not_found(&id);
    }
    Json(json!({
        "id": id,
        "object": "response.deleted",
        "deleted": true,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(id: &str, text: &str) -> Arc<CachedResponse> {
        Arc::new(CachedResponse::new(
            id.to_owned(),
            vec![inference::Message {
                role: inference::Role::User,
                parts: vec![inference::Part::Text(text.to_owned())],
                phase: None,
            }],
            None,
            Some(json!({"id": id, "object": "response", "text": text})),
        ))
    }

    #[test]
    fn insert_get_delete_and_estimated_bytes_include_response_json() {
        let with_resp = sample_entry("r1", "hello");
        let without_resp = Arc::new(CachedResponse::new(
            "r1".to_owned(),
            with_resp.conversation.clone(),
            None,
            None,
        ));
        assert!(with_resp.estimated_bytes > without_resp.estimated_bytes);

        let store = ResponseStore::with_limits(8, 1024 * 1024, Duration::from_secs(60));
        let t0 = Instant::now();
        assert!(store.get_at("r1", t0).is_none());
        assert!(!store.delete_at("r1", t0));

        assert!(store.insert_at(with_resp.clone(), t0));
        assert_eq!(store.stats().0, 1);
        assert_eq!(store.stats().1, with_resp.estimated_bytes);
        assert_eq!(store.get_at("r1", t0).unwrap().id, "r1");

        assert!(store.delete_at("r1", t0));
        assert!(!store.delete_at("r1", t0));
        assert!(store.get_at("r1", t0).is_none());
        assert_eq!(store.stats(), (0, 0));
    }

    #[test]
    fn lru_evicts_least_recently_used_by_entry_count() {
        let store = ResponseStore::with_limits(2, 1024 * 1024, Duration::from_secs(60));
        let t0 = Instant::now();
        let e1 = sample_entry("r1", "a");
        let e2 = sample_entry("r2", "b");
        let e3 = sample_entry("r3", "c");
        assert!(store.insert_at(e1, t0));
        assert!(store.insert_at(e2.clone(), t0 + Duration::from_secs(1)));
        // Touch r1 so r2 becomes the least recently used entry.
        assert!(store.get_at("r1", t0 + Duration::from_secs(2)).is_some());
        assert!(store.insert_at(e3, t0 + Duration::from_secs(3)));

        assert!(store.get_at("r1", t0 + Duration::from_secs(4)).is_some());
        assert!(store.get_at("r2", t0 + Duration::from_secs(4)).is_none());
        assert!(store.get_at("r3", t0 + Duration::from_secs(4)).is_some());
        assert_eq!(store.stats().0, 2);
        assert_ne!(e2.id, "r1");
    }

    #[test]
    fn byte_limit_evicts_oldest_and_rejects_oversized_without_evicting_existing() {
        let e1 = sample_entry("r1", "1111");
        let e2 = sample_entry("r2", "2222");
        let e3 = sample_entry("r3", "3333");
        let oversized = sample_entry("big", &"x".repeat(4096));
        let max_bytes = e1.estimated_bytes + e2.estimated_bytes;
        let store = ResponseStore::with_limits(16, max_bytes, Duration::from_secs(60));
        let t0 = Instant::now();

        assert!(store.insert_at(e1.clone(), t0));
        assert!(store.insert_at(e2.clone(), t0));
        // Inserting an oversized entry must fail and leave existing entries intact.
        assert!(!store.insert_at(oversized, t0));
        assert!(store.get_at("r1", t0).is_some());
        assert!(store.get_at("r2", t0).is_some());

        // Inserting e3 evicts r1 (now oldest after touching r1 then r2 above).
        assert!(store.insert_at(e3.clone(), t0));
        assert!(store.get_at("r1", t0).is_none());
        assert!(store.get_at("r2", t0).is_some());
        assert!(store.get_at("r3", t0).is_some());
        assert_eq!(store.stats().1, e2.estimated_bytes + e3.estimated_bytes);
    }

    #[test]
    fn ttl_expires_idle_entries_and_refreshes_on_get() {
        let store = ResponseStore::with_limits(8, 1024 * 1024, Duration::from_secs(10));
        let t0 = Instant::now();
        assert!(store.insert_at(sample_entry("r1", "a"), t0));
        assert!(store.insert_at(sample_entry("r2", "b"), t0));
        // Refresh r1 at t=6s; leave r2 untouched.
        assert!(store.get_at("r1", t0 + Duration::from_secs(6)).is_some());
        // At t=11s, r2 has expired while r1 remains live.
        assert!(store.get_at("r2", t0 + Duration::from_secs(11)).is_none());
        assert!(store.get_at("r1", t0 + Duration::from_secs(11)).is_some());
        // Delete on an expired entry reports false.
        assert!(store.insert_at(sample_entry("r3", "c"), t0 + Duration::from_secs(11)));
        assert!(!store.delete_at("r3", t0 + Duration::from_secs(21)));
    }
}
