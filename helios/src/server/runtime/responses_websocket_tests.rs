/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end HTTP and WebSocket integration tests for `GET /v1/responses`
//! WebSocket transport, connection-local `previous_response_id` delta
//! continuation, warmup, auth, and cancellation.

use super::*;
use crate::server::router;
use axum::http::StatusCode;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::{net::SocketAddr, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message as WsMessage, client::IntoClientRequest},
};

/// Byte-level ChatML fixture with `<think>...</think>` reasoning and Qwen function-tag tool calls.
fn responses_tool_fixture() -> Fixture {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "flare-responses-ws-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&directory);
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let vocabulary: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "</function>",
                "</parameter>",
            ]
            .map(|s| tokenizers::AddedToken::from(s, true)),
        )
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let template = concat!(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n",
        "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
        "{% if m.content is string %}{{ m.content }}{% endif %}",
        "{% if m.tool_calls %}{% for tc in m.tool_calls %}",
        "<tool_call><function={{ tc.function.name }}>",
        "{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>{{ v }}</parameter>{% endfor %}",
        "</function></tool_call>",
        "{% endfor %}{% endif %}",
        "<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n"
    );
    let tok_bytes = tokenizer.to_string(false).unwrap();
    let tok_path = directory.join("tokenizer.json");
    let tpl_path = directory.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tpl_path, template).unwrap();
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                range: None,
            },
            tokens: crate::frontend::TokenizerSettings::default(),
            chat_template: Some(Asset {
                path: tpl_path,
                sha256: format!("{:x}", Sha256::digest(template.as_bytes())),
                range: None,
            }),
        },
        serde_json::Map::new(),
    )
    .unwrap();

    let mut fixture = Fixture::new();
    fixture.frontend = frontend;
    fixture.config.eos_token_ids = vec![eos];
    fixture.config.limits.max_sequence_tokens = 16_384;
    fixture.config.max_new_tokens = 512;
    fixture.config.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
    fixture.config.contract.frontend.reasoning = Some(crate::model::contract::ReasoningParser {
        kind: crate::model::contract::ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    fixture.config.contract.frontend.tools = Some(crate::model::contract::ToolParser {
        kind: crate::model::contract::ToolParserKind::QwenCoder,
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        tag_separator: "=".into(),
        wrapping_newlines: 0,
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    fixture
}

fn ws_test_state(
    sender: mpsc::SyncSender<WorkerMessage>,
    api_key: Option<String>,
) -> Arc<crate::server::HttpState> {
    http_state_for(responses_tool_fixture(), sender, api_key, &[])
}

fn feed_reply(incoming: Incoming, frontend: &Frontend, reply_text: &str) {
    let tokens = frontend.encode(reply_text, false).unwrap();
    let prompt_tokens = incoming.prompt.tokens.len();
    if let Some(admission) = incoming.admission.lock().unwrap().take() {
        let _ = admission.send(Ok(()));
    }
    for &tok in &tokens {
        let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
    }
    let _ = incoming.events.blocking_send(GenerationEvent::Finished {
        prompt_tokens,
        generated_tokens: tokens.len() as u32,
        reused_prompt_tokens: 0,
        reason: "stop",
        termination: crate::output::Termination::Eos,
        stop_sequence: None,
    });
}

fn decode_chunked(mut input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = input.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&input[..pos]).unwrap().trim();
        let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
        input = &input[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
    out
}

async fn send_http(
    addr: SocketAddr,
    method: &str,
    uri: &str,
    body: Option<Value>,
    auth: Option<&str>,
) -> (StatusCode, Value) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
    let mut req = format!("{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(token) = auth {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("missing HTTP header terminator");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status_code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body_bytes = &raw[split + 4..];
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };
    let text = std::str::from_utf8(&decoded).unwrap();
    (
        StatusCode::from_u16(status_code).unwrap(),
        serde_json::from_str(text).unwrap(),
    )
}

async fn read_ws_json(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("timed out waiting for WebSocket event")
            .expect("WebSocket closed unexpectedly")
            .expect("WebSocket read error");
        match msg {
            WsMessage::Text(text) => return serde_json::from_str(text.as_str()).unwrap(),
            WsMessage::Ping(_) | WsMessage::Pong(_) => continue,
            other => panic!("unexpected WebSocket frame: {other:?}"),
        }
    }
}

#[tokio::test]
async fn http_responses_rejects_unknown_previous_id_unsupported_controls_and_plain_get() {
    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let state = ws_test_state(sender, None);
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    for body in [
        json!({"model": "qwen-worker-phases", "input": "hi", "background": true}),
        json!({"model": "qwen-worker-phases", "input": "hi", "conversation": "c"}),
    ] {
        let (status, resp) = send_http(addr, "POST", "/v1/responses", Some(body), None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
        assert_eq!(resp["error"]["code"], "unsupported_feature", "{resp}");
    }

    let (missing_status, missing_resp) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({"model": "qwen-worker-phases", "input": "hi", "previous_response_id": "resp-1"})),
        None,
    )
    .await;
    assert_eq!(missing_status, StatusCode::BAD_REQUEST, "{missing_resp}");
    assert_eq!(missing_resp["error"]["code"], "previous_response_not_found");
    assert_eq!(missing_resp["error"]["param"], "previous_response_id");

    let (get_status, get_resp) = send_http(addr, "GET", "/v1/responses", None, None).await;
    assert_eq!(get_status, StatusCode::BAD_REQUEST, "{get_resp}");
    assert_eq!(get_resp["error"]["code"], "invalid_request_error");

    for method in ["GET", "DELETE"] {
        let (status, resp) = send_http(addr, method, "/v1/responses/resp-missing", None, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{method}: {resp}");
        assert_eq!(resp["error"]["code"], "not_found_error");
    }

    server_task.abort();
}

#[tokio::test]
async fn websocket_responses_multi_turn_tool_loop_local_cache_warmup_parity_and_auth() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, Some("secret-key".into()));
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Unauthenticated upgrade is rejected with 401.
    let unauth_err = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .expect_err("unauthenticated WS upgrade must be rejected");
    assert!(unauth_err.to_string().contains("401"), "{unauth_err}");

    // Authenticated upgrade succeeds; opening 5 idle sockets must hold zero ingress slots
    // even when ingress_capacity is 4.
    let connect_authed = || async {
        let mut req = format!("ws://{addr}/v1/responses")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer secret-key".parse().unwrap());
        connect_async(req).await.unwrap().0
    };
    let mut idle_sockets = Vec::new();
    for _ in 0..5 {
        idle_sockets.push(connect_authed().await);
    }
    assert_eq!(
        state.ingress_slots.available_permits(),
        state.ingress_capacity,
        "idle WebSocket connections must not hold generation ingress permits"
    );

    let mut ws = idle_sockets.pop().unwrap();
    let mut ws2 = idle_sockets.pop().unwrap();

    // background: true is rejected over WebSocket as well.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "background": true,
            "input": "hi"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let bg_err = read_ws_json(&mut ws).await;
    assert_eq!(bg_err["type"], "error");
    assert_eq!(bg_err["status"], 400);
    assert_eq!(bg_err["error"]["code"], "unsupported_feature");

    // 1. Warmup (`generate: false`) does not touch the worker and yields a chainable response ID.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "store": false,
            "instructions": "Be terse.",
            "input": "Project context loaded."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut warmup_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        warmup_events.push(ev);
        if done {
            break;
        }
    }
    assert_eq!(warmup_events[0]["type"], "response.created");
    let warmup_resp = &warmup_events.last().unwrap()["response"];
    assert_eq!(warmup_resp["status"], "completed");
    assert_eq!(warmup_resp["store"], false);
    assert_eq!(warmup_resp["output"], json!([]));
    assert_eq!(warmup_resp["usage"]["output_tokens"], 0);
    assert!(warmup_resp["usage"]["input_tokens"].as_u64().unwrap() > 0);
    let warmup_id = warmup_resp["id"].as_str().unwrap().to_owned();
    assert!(
        receiver.try_recv().is_err(),
        "generate=false must not submit to GPU worker"
    );
    let warmup_metrics = state.runtime.metrics().render();
    for expected in [
        "\nflare_request_e2e_seconds_count 0\n",
        "\nflare_request_choices_count 0\n",
        "\nflare_request_max_choice_generated_tokens_count 0\n",
        "\nflare_time_to_first_response_seconds_count 0\n",
    ] {
        assert!(
            warmup_metrics.contains(expected),
            "warmup must not enter delivery histograms: missing {expected}"
        );
    }

    let captured_prompts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let worker_prompts = captured_prompts.clone();
    let worker_frontend = frontend.clone();
    let worker = thread::spawn(move || {
        let replies = [
            "<think>Need lookup.</think><tool_call><function=lookup><parameter=city>NYC</parameter></function></tool_call>",
            "NYC is 65F.",
            "Stateless baseline.",
        ];
        for reply in replies {
            let Ok(message) = receiver.recv() else { break };
            let mut batch = message.into_text();
            let incoming = batch.remove(0);
            worker_prompts
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            feed_reply(incoming, &worker_frontend, reply);
        }
    });

    let tools = json!([{
        "type": "function",
        "name": "lookup",
        "description": "Look up weather.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }]);

    // 2. Turn 1 on socket 1 chaining from warmup_id -> emits reasoning + function call.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": warmup_id,
            "instructions": "Be terse.",
            "input": "Check NYC.",
            "tools": tools
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut turn1_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        turn1_events.push(ev);
        if done {
            break;
        }
    }
    assert!(
        turn1_events
            .iter()
            .any(|e| e["type"] == "response.function_call_arguments.delta")
    );
    let turn1_resp = &turn1_events.last().unwrap()["response"];
    let turn1_id = turn1_resp["id"].as_str().unwrap().to_owned();
    assert_eq!(turn1_resp["store"], false);
    assert_eq!(turn1_resp["previous_response_id"], warmup_id);
    let output1 = turn1_resp["output"].as_array().unwrap();
    assert_eq!(output1.len(), 2);
    let call_id = output1[1]["call_id"].as_str().unwrap().to_owned();
    let turn1_metrics = state.runtime.metrics().render();
    for expected in [
        "\nflare_request_e2e_seconds_count 1\n",
        "\nflare_request_choices_count 1\n",
        "\nflare_request_max_choice_generated_tokens_count 1\n",
        "\nflare_time_to_first_response_seconds_count 1\n",
    ] {
        assert!(
            turn1_metrics.contains(expected),
            "WebSocket turn must record delivery histograms: missing {expected}"
        );
    }

    // Socket 2 cannot reference socket 1's connection-local state.
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "cross-socket"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err_ev = read_ws_json(&mut ws2).await;
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["status"], 400);
    assert_eq!(err_ev["error"]["code"], "previous_response_not_found");
    assert_eq!(err_ev["error"]["param"], "previous_response_id");

    // 3. Turn 2 on socket 1 chaining from turn1_id with delta function_call_output only.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "65F"}],
            "tools": tools
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut turn2_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        turn2_events.push(ev);
        if done {
            break;
        }
    }
    let turn2_resp = &turn2_events.last().unwrap()["response"];
    assert_eq!(turn2_resp["previous_response_id"], turn1_id);
    assert_eq!(turn2_resp["output"][0]["content"][0]["text"], "NYC is 65F.");

    // Connection-local cache retains only the latest entry: referencing stale turn1_id now fails cleanly.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "stale"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let stale_ev = read_ws_json(&mut ws).await;
    assert_eq!(stale_ev["type"], "error");
    assert_eq!(stale_ev["status"], 400);
    assert_eq!(stale_ev["error"]["code"], "previous_response_not_found");

    // 4. Stateless HTTP baseline matching Turn 2 produces identical prompt tokens.
    let (baseline_status, _) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "instructions": "Be terse.",
            "input": [
                {"type": "message", "role": "user", "content": "Project context loaded."},
                {"type": "message", "role": "user", "content": "Check NYC."},
                output1[0],
                output1[1],
                {"type": "function_call_output", "call_id": call_id, "output": "65F"}
            ],
            "tools": tools
        })),
        Some("secret-key"),
    )
    .await;
    assert_eq!(baseline_status, StatusCode::OK);

    worker.join().unwrap();
    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 3);
    assert_eq!(
        prompts[1], prompts[2],
        "WebSocket delta previous_response_id turn must tokenize identically to stateless full history"
    );

    drop(idle_sockets);
    drop(ws);
    drop(ws2);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_disconnect_and_cancel_abort_generation_and_release_permits() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Case 1: Mid-stream client disconnect cancels native generation and releases permits.
    let (mut ws1, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws1.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "stream forever"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let incoming1 =
        tokio::task::spawn_blocking(move || receiver.recv().unwrap().into_text().remove(0))
        .await
        .unwrap();
    let cancel1 = incoming1.cancelled.clone();
    let tok = frontend.encode("hello", false).unwrap()[0];
    incoming1.events.send(GenerationEvent::Token(tok)).await.unwrap();
    let created = read_ws_json(&mut ws1).await;
    assert_eq!(created["type"], "response.created");
    drop(ws1);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !cancel1.load(Ordering::Acquire) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "dropping WebSocket did not cancel active generation"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(incoming1);
    while state.ingress_slots.available_permits() != state.ingress_capacity {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Case 2: Explicit `response.cancel` cancels the active turn, does not cache it, and keeps the socket usable.
    let (sender2, receiver2) = mpsc::sync_channel::<WorkerMessage>(8);
    let state2 = ws_test_state(sender2, None);
    let frontend2 = state2.frontend.clone();
    let app2 = router(state2.clone(), &[], state2.max_body_bytes);
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server_task2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, app2).await;
    });

    let (mut ws2, _) = connect_async(format!("ws://{addr2}/v1/responses"))
        .await
        .unwrap();
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "cancel me"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let (tx_rec, rx_rec) = tokio::sync::oneshot::channel();
    let worker2 = thread::spawn(move || {
        let first = receiver2.recv().unwrap().into_text().remove(0);
        let _ = tx_rec.send(first);
        let second = receiver2.recv().unwrap().into_text().remove(0);
        feed_reply(second, &frontend2, "after cancel");
    });
    let incoming2 = rx_rec.await.unwrap();
    let cancel2 = incoming2.cancelled.clone();
    let ev = read_ws_json(&mut ws2).await;
    assert_eq!(ev["type"], "response.created");
    let cancelled_id = ev["response"]["id"].as_str().unwrap().to_owned();
    ws2.send(WsMessage::Text(
        json!({"type": "response.cancel"}).to_string().into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws2).await;
        if ev["type"] == "response.cancelled" {
            break;
        }
    }
    assert!(cancel2.load(Ordering::Acquire));
    drop(incoming2);

    // Cancelled response must not be cached for previous_response_id.
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": cancelled_id,
            "input": "should fail"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err = read_ws_json(&mut ws2).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["status"], 400);
    assert_eq!(err["error"]["code"], "previous_response_not_found");

    // Socket remains usable for a subsequent turn after response.cancel.
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "next turn"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws2).await;
        if ev["type"] == "response.completed" {
            assert_eq!(
                ev["response"]["output"][0]["content"][0]["text"],
                "after cancel"
            );
            break;
        }
    }
    worker2.join().unwrap();
    drop(ws2);
    let _ = state.shutdown_tx.send(true);
    let _ = state2.shutdown_tx.send(true);
    server_task.abort();
    server_task2.abort();
}

#[tokio::test]
async fn websocket_rapid_sequential_pipelining_never_rejects_next_turn() {
    let turns = 25usize;
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let worker = thread::spawn(move || {
        for turn in 0..turns {
            let incoming = receiver.recv().unwrap().into_text().remove(0);
            feed_reply(incoming, &frontend, &format!("reply-{turn}"));
        }
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    let mut prev_id: Option<String> = None;
    for turn in 0..turns {
        let mut req = json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": format!("turn-{turn}")
        });
        if let Some(ref id) = prev_id {
            req["previous_response_id"] = json!(id);
        }
        ws.send(WsMessage::Text(req.to_string().into()))
            .await
            .unwrap();
        let completed = loop {
            let ev = read_ws_json(&mut ws).await;
            assert_ne!(
                ev["type"], "error",
                "spurious WebSocket error on rapid turn {turn}: {ev}"
            );
            if ev["type"] == "response.completed" {
                break ev;
            }
        };
        assert_eq!(
            completed["response"]["output"][0]["content"][0]["text"],
            format!("reply-{turn}")
        );
        prev_id = Some(completed["response"]["id"].as_str().unwrap().to_owned());
    }

    worker.join().unwrap();
    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_control_errors_and_cancel_preserve_prior_cache_and_sequence() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (tx_turn2, rx_turn2) = tokio::sync::oneshot::channel();
    let worker = thread::spawn(move || {
        // Turn 1 completes normally.
        let t1 = receiver.recv().unwrap().into_text().remove(0);
        feed_reply(t1, &frontend, "first answer");
        // Turn 2 is handed to the test so it stays active until cancelled.
        let t2 = receiver.recv().unwrap().into_text().remove(0);
        let _ = tx_turn2.send(t2);
        // Turn 3 chains from Turn 1 after Turn 2 is cancelled.
        let t3 = receiver.recv().unwrap().into_text().remove(0);
        feed_reply(t3, &frontend, "third answer");
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();

    // Idle response.cancel and stream: false emit 400 error events without closing the socket.
    ws.send(WsMessage::Text(
        json!({"type": "response.cancel"}).to_string().into(),
    ))
    .await
    .unwrap();
    let idle_cancel_err = read_ws_json(&mut ws).await;
    assert_eq!(idle_cancel_err["type"], "error");
    assert_eq!(idle_cancel_err["status"], 400);

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "stream": false,
            "input": "non-streaming"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let stream_false_err = read_ws_json(&mut ws).await;
    assert_eq!(stream_false_err["type"], "error");
    assert_eq!(stream_false_err["status"], 400);

    // Turn 1 populates the connection-local cache.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "turn 1"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let turn1_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // Turn 2 chains from Turn 1; while active, concurrent response.create returns 400
    // and leaves Turn 2 running until response.cancel arrives.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "turn 2"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let incoming2 = rx_turn2.await.unwrap();
    let cancel2 = incoming2.cancelled.clone();
    let created2 = read_ws_json(&mut ws).await;
    assert_eq!(created2["type"], "response.created");
    let turn2_id = created2["response"]["id"].as_str().unwrap().to_owned();
    let mut last_seq = created2["sequence_number"].as_u64().unwrap();

    // Concurrent response.create mid-turn emits 400 error while Turn 2 stays active.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "concurrent"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if let Some(seq) = ev.get("sequence_number").and_then(Value::as_u64) {
            last_seq = seq;
        }
        if ev["type"] == "error" {
            assert_eq!(ev["status"], 400);
            break;
        }
    }

    // Cancel Turn 2 and verify response.cancelled carries a monotonic sequence_number.
    ws.send(WsMessage::Text(
        json!({"type": "response.cancel"}).to_string().into(),
    ))
    .await
    .unwrap();
    let cancelled_ev = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.cancelled" {
            break ev;
        }
        if let Some(seq) = ev.get("sequence_number").and_then(Value::as_u64) {
            last_seq = seq;
        }
    };
    assert_eq!(cancelled_ev["sequence_number"], json!(last_seq + 1));
    assert_eq!(cancelled_ev["response"]["id"], turn2_id);
    assert_eq!(cancelled_ev["response"]["status"], "cancelled");
    assert!(cancel2.load(Ordering::Acquire));
    drop(incoming2);

    // Turn 2's cancelled ID is not cached, while Turn 1's ID remains intact and chainable.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn2_id,
            "input": "from cancelled"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let missing_ev = read_ws_json(&mut ws).await;
    assert_eq!(missing_ev["type"], "error");
    assert_eq!(missing_ev["error"]["code"], "previous_response_not_found");

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "turn 3 from preserved turn 1"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["previous_response_id"], turn1_id);
            assert_eq!(
                ev["response"]["output"][0]["content"][0]["text"],
                "third answer"
            );
            break;
        }
    }

    worker.join().unwrap();
    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_oversized_entry_clears_connection_local_cache() {
    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let state = ws_test_state(sender, None);
    let app = axum::Router::new()
        .route(
            "/v1/responses",
            axum::routing::get(
                |axum::extract::State(state): axum::extract::State<Arc<crate::server::HttpState>>,
                 upgrade: std::result::Result<
                    axum::extract::ws::WebSocketUpgrade,
                    axum::extract::ws::rejection::WebSocketUpgradeRejection,
                >| async move {
                    crate::server::websocket::responses_websocket_with_cache_limit(
                        state, upgrade, 64,
                    )
                    .await
                },
            ),
        )
        .with_state(state.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    // Warmup produces a CachedResponse larger than the 64-byte limit, clearing local_cache.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "input": "This input easily exceeds sixty-four bytes once rendered and cached."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let oversized_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "previous_response_id": oversized_id,
            "input": "chained"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err_ev = read_ws_json(&mut ws).await;
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["status"], 400);
    assert_eq!(err_ev["error"]["code"], "previous_response_not_found");

    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

async fn send_http_raw(
    addr: SocketAddr,
    method: &str,
    uri: &str,
    body: Option<Value>,
    auth: Option<&str>,
) -> (StatusCode, String) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
    let mut req = format!("{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(token) = auth {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("missing HTTP header terminator");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status_code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body_bytes = &raw[split + 4..];
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };
    (
        StatusCode::from_u16(status_code).unwrap(),
        String::from_utf8(decoded).unwrap(),
    )
}

fn parse_sse_data(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

#[tokio::test]
async fn http_stateful_responses_store_chain_branch_get_delete_and_auth() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let state = ws_test_state(sender, Some("secret-key".into()));
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let captured_prompts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let worker_prompts = captured_prompts.clone();
    let worker = thread::spawn(move || {
        let replies = [
            "ephemeral reply",
            "<think>Need lookup.</think><tool_call><function=lookup><parameter=city>NYC</parameter></function></tool_call>",
            "NYC is 65F.",
            "Stateless baseline.",
            "Branch answer.",
            "Streamed branch.",
            "Unstored leaf.",
        ];
        for reply in replies {
            let Ok(message) = receiver.recv() else { break };
            let incoming = message.into_text().remove(0);
            worker_prompts
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            feed_reply(incoming, &frontend, reply);
        }
    });

    let auth = Some("secret-key");
    // 1. Default store=false is not retained.
    let (st, eph) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({"model": "qwen-worker-phases", "input": "hello"})),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{eph}");
    assert_eq!(eph["store"], false);
    let eph_id = eph["id"].as_str().unwrap();
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{eph_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _) = send_http(addr, "DELETE", &format!("/v1/responses/{eph_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 2. Warmup with store=true and generate=false is retained without invoking worker.
    let (st, warmup) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "instructions": "Be terse.",
            "input": "Project context loaded.",
            "generate": false,
            "store": true
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{warmup}");
    assert_eq!(warmup["store"], true);
    assert_eq!(warmup["status"], "completed");
    assert_eq!(warmup["output"], json!([]));
    let warmup_id = warmup["id"].as_str().unwrap().to_owned();

    // GET/DELETE require bearer authentication when api_key is configured.
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{warmup_id}"), None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _) = send_http(addr, "DELETE", &format!("/v1/responses/{warmup_id}"), None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // GET succeeds even while all generation ingress slots are exhausted.
    let held_permits = state
        .ingress_slots
        .acquire_many(state.ingress_capacity as u32)
        .await
        .unwrap();
    let (st, fetched_warmup) = send_http(
        addr,
        "GET",
        &format!("/v1/responses/{warmup_id}"),
        None,
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{fetched_warmup}");
    assert_eq!(fetched_warmup, warmup);
    drop(held_permits);

    let tools = json!([{
        "type": "function",
        "name": "lookup",
        "description": "Look up weather.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }]);

    // 3. Turn 1 chains from warmup with store=true and returns reasoning + tool call.
    let (st, turn1) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": warmup_id,
            "instructions": "Be terse.",
            "input": "Check NYC.",
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn1}");
    assert_eq!(turn1["store"], true);
    assert_eq!(turn1["previous_response_id"], warmup_id);
    let turn1_id = turn1["id"].as_str().unwrap().to_owned();
    let output1 = turn1["output"].as_array().unwrap();
    let call_id = output1[1]["call_id"].as_str().unwrap().to_owned();

    // 4. Turn 2 chains from turn1 with delta function_call_output only.
    let (st, turn2) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "65F"}],
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn2}");
    assert_eq!(turn2["output"][0]["content"][0]["text"], "NYC is 65F.");
    let turn2_id = turn2["id"].as_str().unwrap().to_owned();
    let (st, fetched_turn2) =
        send_http(addr, "GET", &format!("/v1/responses/{turn2_id}"), None, auth).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fetched_turn2["id"], turn2_id);
    assert_eq!(fetched_turn2["store"], true);
    assert_eq!(fetched_turn2["output"], turn2["output"]);

    // 5. Stateless baseline matching Turn 2 tokenizes identically.
    let (st, _) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "instructions": "Be terse.",
            "input": [
                {"type": "message", "role": "user", "content": "Project context loaded."},
                {"type": "message", "role": "user", "content": "Check NYC."},
                output1[0],
                output1[1],
                {"type": "function_call_output", "call_id": call_id, "output": "65F"}
            ],
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 6. Branching from earlier turn1_id remains valid after turn2 completed.
    let (st, branch) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "70F"}],
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{branch}");
    assert_eq!(branch["previous_response_id"], turn1_id);

    // 7. Streaming SSE with store=true emits store=true and retains the completed response.
    let (st, sse_raw) = send_http_raw(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "stream": true,
            "store": true,
            "previous_response_id": turn1_id,
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "72F"}]
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse_raw}");
    let sse_events = parse_sse_data(&sse_raw);
    assert_eq!(sse_events[0]["type"], "response.created");
    assert_eq!(sse_events[0]["response"]["store"], true);
    let sse_done = sse_events
        .iter()
        .find(|ev| ev["type"] == "response.completed")
        .expect("missing response.completed SSE event");
    assert_eq!(sse_done["response"]["store"], true);
    let sse_id = sse_done["response"]["id"].as_str().unwrap().to_owned();
    let (st, fetched_sse) =
        send_http(addr, "GET", &format!("/v1/responses/{sse_id}"), None, auth).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fetched_sse["output"][0]["content"][0]["text"], "Streamed branch.");

    // 8. store=false request can chain from a stored response without retaining itself.
    let (st, leaf) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": sse_id,
            "input": "one-off"
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{leaf}");
    assert_eq!(leaf["store"], false);
    let leaf_id = leaf["id"].as_str().unwrap();
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{leaf_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 9. DELETE removes the entry and blocks subsequent GET, DELETE, and chaining.
    let (st, deleted) = send_http(
        addr,
        "DELETE",
        &format!("/v1/responses/{turn1_id}"),
        None,
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{deleted}");
    assert_eq!(
        deleted,
        json!({"id": turn1_id, "object": "response.deleted", "deleted": true})
    );
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{turn1_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _) = send_http(addr, "DELETE", &format!("/v1/responses/{turn1_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, err) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "after delete"
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "previous_response_not_found");

    worker.join().unwrap();
    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 7);
    assert_eq!(
        prompts[2], prompts[3],
        "HTTP delta previous_response_id turn must tokenize identically to stateless full history"
    );

    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn failed_http_and_websocket_store_true_cross_transport_behavior() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let worker = thread::spawn(move || {
        // 1. Fail the first HTTP store=true generation.
        let failed = receiver.recv().unwrap().into_text().remove(0);
        if let Some(admission) = failed.admission.lock().unwrap().take() {
            let _ = admission.send(Ok(()));
        }
        let _ = failed
            .events
            .blocking_send(GenerationEvent::Error(crate::Error::execution(
                crate::ExecutionError::Worker,
                "boom",
            )));
        // 2. Complete the HTTP turn chained from the WebSocket store=true warmup.
        let chained = receiver.recv().unwrap().into_text().remove(0);
        feed_reply(chained, &frontend, "from http after ws");
    });

    // Failed store=true request must not retain an entry.
    let failed_seq = state.ids.load(Ordering::Relaxed);
    let (st, fail_body) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({"model": "qwen-worker-phases", "input": "fail", "store": true})),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{fail_body}");
    let failed_id = format!("resp-{:016x}-{failed_seq}", state.run);
    assert!(state.responses.get(&failed_id).is_none());

    // WebSocket store=true warmup is visible via HTTP GET and chainable from HTTP.
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "store": true,
            "input": "shared context"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["store"], true);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };
    drop(ws);

    // Remains retrievable and chainable after the WebSocket disconnects.
    let (st, fetched) = send_http(addr, "GET", &format!("/v1/responses/{ws_id}"), None, None).await;
    assert_eq!(st, StatusCode::OK, "{fetched}");
    assert_eq!(fetched["id"], ws_id);
    assert_eq!(fetched["store"], true);

    let (st, chained) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "previous_response_id": ws_id,
            "input": "follow up over http"
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{chained}");
    assert_eq!(chained["output"][0]["content"][0]["text"], "from http after ws");

    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{failed_id}"), None, None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_ne!(failed_id, ws_id);

    // WebSocket store=false (default) warmup stays connection-local and is invisible over HTTP.
    let (mut ws_local, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "input": "local only"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let local_id = loop {
        let ev = read_ws_json(&mut ws_local).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["store"], false);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{local_id}"), None, None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // A subsequent store=true turn on the same socket clears the connection-local
    // cache and lives exclusively in ResponseStore: chaining works while present,
    // and DELETE invalidates chaining on the originating socket (as well as the
    // cleared prior store=false entry).
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "store": true,
                "input": "stored on ws"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let ws_stored_id = loop {
        let ev = read_ws_json(&mut ws_local).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["store"], true);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "previous_response_id": local_id,
                "input": "stale local"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let stale_ev = read_ws_json(&mut ws_local).await;
    assert_eq!(stale_ev["type"], "error");
    assert_eq!(stale_ev["status"], 400);
    assert_eq!(stale_ev["error"]["code"], "previous_response_not_found");

    // Chaining from ws_stored_id succeeds via ResponseStore before DELETE.
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "store": true,
                "previous_response_id": ws_stored_id,
                "input": "still stored"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let ws_chained_id = loop {
        let ev = read_ws_json(&mut ws_local).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["previous_response_id"], ws_stored_id);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // Deleting the most recent store=true response must invalidate chaining on
    // the originating socket (proving it was not duplicated into local_cache).
    let (st, _) = send_http(
        addr,
        "DELETE",
        &format!("/v1/responses/{ws_chained_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "previous_response_id": ws_chained_id,
                "input": "after delete"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let deleted_ev = read_ws_json(&mut ws_local).await;
    assert_eq!(deleted_ev["type"], "error");
    assert_eq!(deleted_ev["status"], 400);
    assert_eq!(deleted_ev["error"]["code"], "previous_response_not_found");
    drop(ws_local);

    worker.join().unwrap();
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}
