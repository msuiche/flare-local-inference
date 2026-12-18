/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use super::encode::{duration_ms, finite_ratio};
use crate::{
    output::{Event, Termination},
    server::{inference::{Input, Part, RawPrompt, ToolChoice, template_messages}, runtime::RequestTimings},
};
use serde_json::{Value, json};

fn request(protocol: Protocol, body: Value) -> inference::Request {
    decode(protocol, body, false).unwrap().request
}
fn tools() -> Vec<inference::Tool> {
    vec![inference::Tool {
        name: "lookup".into(),
        namespace: None,
        namespace_description: None,
        description: "Find a value".into(),
        parameters: json!({"type":"object"}),
        raw_parameters: None,
        declared_parameters: true,
        strict: false,
        custom: false,
        grammar: None,
    }]
}
fn encoder(protocol: Protocol) -> Encoder {
    encoder_with_choice(protocol, ToolChoice::Auto)
}
fn encoder_with_choice(protocol: Protocol, tool_choice: ToolChoice) -> Encoder {
    encoder_with_parallel(protocol, tool_choice, true)
}
fn encoder_with_parallel(protocol: Protocol, tool_choice: ToolChoice, parallel: bool) -> Encoder {
    Encoder::new(
        protocol,
        "test".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 17,
            image_tokens: 0,
        }],
        tools(),
        tool_choice,
        parallel,
        true,
        json!({}),
    )
}
/// A Responses encoder whose only tool takes free-form text and validates it
/// against a grammar.
fn custom_tool_encoder(tool_choice: ToolChoice) -> Encoder {
    let mut tools = tools();
    tools[0].custom = true;
    let mut encoder = Encoder::new(
        Protocol::Responses,
        "test".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 17,
            image_tokens: 0,
        }],
        tools,
        tool_choice,
        true,
        true,
        json!({}),
    );
    let compiler = crate::grammar::GrammarCompiler::new(
        &crate::grammar::tests::byte_tokenizer(),
        320,
        &[256, 257],
        &[],
    )
    .unwrap();
    encoder.set_tool_grammars(std::collections::HashMap::from([(
        "lookup".to_owned(),
        compiler.compile_text("regex", "SELECT [a-z]+").unwrap(),
    )]));
    encoder
}
fn request_timings(
    first_step_ns: Option<u64>,
    first_token_ns: Option<u64>,
    last_token_ns: Option<u64>,
    offered_drafts: u64,
    accepted_drafts: u64,
) -> RequestTimings {
    RequestTimings {
        first_step_ns,
        first_token_ns,
        last_token_ns,
        offered_drafts,
        accepted_drafts,
    }
}

fn assert_finite_numbers(value: &Value) {
    for key in [
        "prompt_ms",
        "prompt_per_token_ms",
        "prompt_per_second",
        "predicted_ms",
        "predicted_per_token_ms",
        "predicted_per_second",
    ] {
        assert!(value[key].is_number(), "{key}: {}", value[key]);
        assert!(value[key].as_f64().is_some_and(f64::is_finite), "{key}: {}", value[key]);
    }
}

fn events() -> Vec<Event> {
    vec![
        Event::Reasoning("考え".into()),
        Event::Content("Answer ✓".into()),
        Event::ToolBegin {
            index: 0,
            name: "lookup".into(),
            id: Some("call_1".into()),
        },
        Event::ToolArguments {
            index: 0,
            text: "{\"query\":\"".into(),
        },
        Event::ToolArguments {
            index: 0,
            text: "café\"}".into(),
        },
        Event::ToolEnd { index: 0 },
    ]
}

#[test]
fn protocols_decode_to_equivalent_conversations() {
    let chat = request(
        Protocol::Chat,
        json!({"messages":[{"role":"system","content":"Instructions"},{"role":"user","content":"Hello"}],"max_tokens":123,"temperature":0.7}),
    );
    let messages = request(
        Protocol::Messages,
        json!({"system":"Instructions","messages":[{"role":"user","content":[{"type":"text","text":"Hello"}]}],"max_tokens":123,"temperature":0.7}),
    );
    let responses = request(
        Protocol::Responses,
        json!({"instructions":"Instructions","input":"Hello","max_output_tokens":123,"temperature":0.7,"store":false}),
    );
    assert_eq!(chat, messages);
    assert_eq!(chat, responses);
}

#[test]
fn required_tool_choice_is_shared_and_requires_declared_tools() {
    let mut requests = vec![];
    for (protocol, mut body) in [
        (
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"Hello"}],
            "tool_choice":"required","tools":[{"type":"function","function":{"name":"lookup"}}]}),
        ),
        (
            Protocol::Messages,
            json!({"messages":[{"role":"user","content":"Hello"}],
            "tool_choice":{"type":"any"},"tools":[{"name":"lookup"}]}),
        ),
        (
            Protocol::Responses,
            json!({"input":"Hello",
            "tool_choice":"required","tools":[{"type":"function","name":"lookup"}]}),
        ),
    ] {
        // Token counting and generation use the same tool-choice contract.
        for count in [false, true] {
            body[if protocol == Protocol::Responses {
                "max_output_tokens"
            } else {
                "max_tokens"
            }] = json!(128);
            let req = decode(protocol, body.clone(), count).unwrap().request;
            assert_eq!(req.tool_choice, ToolChoice::Required);
            requests.push(req);
        }
        body["tools"] = json!([]);
        let error = decode(protocol, body, false).err().unwrap();
        assert_eq!(
            error.to_string(),
            "required tool choice needs at least one tool"
        );
    }
    assert!(requests.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn named_tool_choices_decode_validate_and_preserve_messages() {
    let mut requests = vec![];
    for (protocol, mut body, choice) in [
        (Protocol::Chat, json!({"messages":[{"role":"user","content":"Hello"}],
            "tools":[{"type":"function","function":{"name":"lookup"}}]}),
            json!({"type":"function","function":{"name":"lookup"}})),
        (Protocol::Messages, json!({"messages":[{"role":"user","content":"Hello"}],
            "max_tokens":128,"tools":[{"name":"lookup"}]}),
            json!({"type":"tool","name":"lookup"})),
        (Protocol::Responses, json!({"input":"Hello",
            "tools":[{"type":"function","name":"lookup"}]}),
            json!({"type":"function","name":"lookup"})),
    ] {
        body[if protocol == Protocol::Responses { "max_output_tokens" } else { "max_tokens" }] = json!(128);
        let auto = request(protocol, body.clone());
        body["tool_choice"] = choice;
        for count in [false, true] {
            let named = decode(protocol, body.clone(), count).unwrap().request;
            assert_eq!(named.tool_choice, ToolChoice::Named("lookup".into()));
            assert_eq!(auto.input, named.input);
            assert_eq!(auto.options, named.options);
            let Input::Conversation(messages) = &named.input else { panic!() };
            assert_eq!(
                template_messages(messages, named.tool_choice.clone(), &[], true).unwrap(),
                template_messages(messages, ToolChoice::Auto, &[], true).unwrap(),
            );
            requests.push(named);
        }
        for name in [json!("missing"), json!(""), json!(null), json!(3)] {
            let mut invalid = body.clone();
            if protocol == Protocol::Chat {
                invalid["tool_choice"]["function"]["name"] = name;
            } else {
                invalid["tool_choice"]["name"] = name;
            }
            assert!(decode(protocol, invalid, false).is_err());
        }
        body["tools"] = json!([]);
        assert!(decode(protocol, body, false).err().unwrap().to_string().contains("not declared"));
    }
    assert!(requests.windows(2).all(|pair| pair[0] == pair[1]));
    for (kind, tool) in [
        ("custom", json!({"type":"custom","name":"lookup"})),
        ("function", json!({"type":"function","name":"lookup"})),
    ] {
        let body = json!({"input":"Hello","tools":[tool],
            "tool_choice":{"type":kind,"name":"lookup"}});
        assert!(decode(Protocol::Responses, body.clone(), false).is_ok());
        let mut wrong_kind = body;
        wrong_kind["tool_choice"]["type"] = json!(if kind == "custom" { "function" } else { "custom" });
        assert!(decode(Protocol::Responses, wrong_kind, false).is_err());
    }
    let named = request(Protocol::Responses, json!({"input":"Hello",
        "tools":[{"type":"namespace","name":"db","tools":[{"type":"function","name":"lookup"}]}],
        "tool_choice":{"type":"function","name":"db__lookup"}}));
    assert_eq!(named.tool_choice, ToolChoice::Named(named.tools[0].native_name()));
}

#[test]
fn named_calls_strip_answer_text_and_validate_before_emitting_other_tools() {
    use crate::server::output::Block;
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        for chunked in [false, true] {
            let mut enc = encoder_with_choice(protocol, ToolChoice::Named("lookup".into()));
            let mut generated = events();
            generated.insert(0, Event::ContentLogprobs(vec![]));
            generated.push(Event::Content("Done".into()));
            let mut frames = enc.start();
            for chunk in generated.chunks(if chunked { 1 } else { generated.len() }) {
                frames.extend(enc.apply(0, chunk.to_vec()).unwrap());
            }
            frames.extend(enc.finish(0, Termination::Eos, 19, 0, None).unwrap());
            assert!(enc.outputs[0].blocks.iter().all(|b| !matches!(b, Block::Text(_))));
            assert!(enc.outputs[0].blocks.iter().any(|b| matches!(b, Block::Reasoning(s) if s == "考え")));
            assert!(enc.outputs[0].blocks.iter().any(|b| matches!(b,
                Block::Tool { name, arguments, .. } if name == "lookup" && arguments == "{\"query\":\"café\"}")));
            for value in frames.iter().map(|f| &f.data).chain(std::iter::once(&enc.response())) {
                let text = value.to_string();
                assert!(!text.contains("Answer ✓") && !text.contains("Done"));
            }
            match protocol {
                Protocol::Chat => {
                    assert!(enc.response()["choices"][0]["message"]["content"].is_null());
                    assert_eq!(enc.response()["usage"]["completion_tokens"], 19);
                }
                Protocol::Messages => assert_eq!(enc.response()["usage"]["output_tokens"], 19),
                Protocol::Responses => {
                    assert_eq!(enc.response()["usage"]["output_tokens"], 19);
                    assert_eq!(enc.response()["tool_choice"], json!({"type":"function","name":"lookup"}));
                }
                _ => unreachable!(),
            }
        }
        for other in ["other_declared", "unknown"] {
            let mut declared = tools().remove(0);
            declared.name = "other_declared".into();
            let mut declared_tools = tools();
            declared_tools.push(declared);
            let mut enc = Encoder::new(protocol, "test".into(), "model".into(), 1, 1,
                vec![PromptUsage { tokens: 17, image_tokens: 0 }], declared_tools,
                ToolChoice::Named("lookup".into()), true, true, json!({}));
            let error = enc.apply(0, vec![Event::ToolBegin { index: 0, name: other.into(), id: None }]).unwrap_err();
            assert!(error.to_string().contains("tool_choice selects"));
            assert!(enc.outputs[0].blocks.is_empty());
            assert!(!enc.failure(&error).done);
        }
        for cause in [Termination::Eos, Termination::UserStop, Termination::OutputLimit] {
            for generated in [
                vec![Event::Content("Only prose".into())],
                events().into_iter().filter(|e| !matches!(e, Event::ToolEnd { .. })).collect(),
            ] {
                let mut enc = encoder_with_choice(protocol, ToolChoice::Named("lookup".into()));
                enc.apply(0, generated).unwrap();
                let error = enc.finish(0, cause, 19, 0, None).unwrap_err();
                let failure = enc.failure(&error);
                assert!(!failure.done);
                if protocol == Protocol::Responses {
                    assert_eq!(failure.data["type"], "response.failed");
                    assert_eq!(failure.data["response"]["tool_choice"], json!({"type":"function","name":"lookup"}));
                }
            }
        }
    }
}

#[test]
fn named_custom_tool_choice_preserves_input_and_response_metadata() {
    let mut declared = tools();
    declared[0].custom = true;
    let mut enc = Encoder::new(Protocol::Responses, "test".into(), "model".into(), 1, 1,
        vec![PromptUsage { tokens: 17, image_tokens: 0 }], declared,
        ToolChoice::Named("lookup".into()), true, true, json!({}));
    enc.start();
    let frames = enc.apply(0, vec![
        Event::Content("Explanation".into()),
        Event::ToolBegin { index: 0, name: "lookup".into(), id: Some("call_1".into()) },
        Event::ToolArguments { index: 0, text: "{\"input\":\"exact\\ntext\"}".into() },
        Event::ToolEnd { index: 0 },
    ]).unwrap();
    enc.finish(0, Termination::Eos, 12, 0, None).unwrap();
    assert!(frames.iter().any(|f| f.data["type"] == "response.custom_tool_call_input.done"
        && f.data["input"] == "exact\ntext"));
    let response = enc.response();
    assert_eq!(response["tool_choice"], json!({"type":"custom","name":"lookup"}));
    assert_eq!(response["output"].as_array().unwrap().len(), 1);
    assert_eq!(response["output"][0]["type"], "custom_tool_call");
    assert_eq!(response["output"][0]["input"], "exact\ntext");
}

#[test]
fn required_tool_instruction_preserves_history_and_sampling() {
    for messages in [
        json!([{"role":"user","content":"Hello"}]),
        json!([{"role":"system","content":"Policy"},{"role":"user","content":"Hello"}]),
        json!([{"role":"system","content":[{"type":"text","text":"Policy"},{"type":"text","text":"More policy"}]},
            {"role":"user","content":"Hello"}]),
        json!([{"role":"developer","content":"Policy"},{"role":"user","content":"Hello"},
            {"role":"assistant","content":"Let me"}]),
    ] {
        let body = json!({"messages":messages,"tools":[{"type":"function","function":{"name":"lookup"}}],
            "temperature":0.7,"top_p":0.95,"seed":123});
        let auto = request(Protocol::Chat, body.clone());
        let mut required_body = body;
        required_body["tool_choice"] = json!("required");
        let required = request(Protocol::Chat, required_body);
        assert_eq!(auto.input, required.input);
        assert_eq!(auto.options, required.options);
        let Input::Conversation(messages) = &required.input else {
            panic!()
        };
        let baseline = template_messages(messages, ToolChoice::Auto, &[], true).unwrap();
        let native = template_messages(messages, ToolChoice::Required, &[], true).unwrap();
        assert_eq!(native[0]["role"], "system");
        assert!(
            native[0]["content"]
                .to_string()
                .contains("must call at least one")
        );
        let offset = usize::from(baseline[0]["role"] == "system");
        assert_eq!(native[1..], baseline[offset..]);
        if offset == 1 {
            assert!(native[0]["content"].to_string().contains("Policy"));
        }
    }
}

#[test]
fn required_tool_choice_fails_without_a_completed_call_for_every_termination() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        for cause in [
            Termination::Eos,
            Termination::UserStop,
            Termination::OutputLimit,
        ] {
            for events in [
                vec![],
                vec![Event::Content("No tool needed".into())],
                vec![Event::Reasoning("Thinking".into())],
            ] {
                let mut enc = encoder_with_choice(protocol, ToolChoice::Required);
                enc.start();
                enc.apply(0, events).unwrap();
                let error = enc.finish(0, cause, 1, 0, None).unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("did not produce a completed tool call")
                );
                let failure = enc.failure(&error);
                assert!(!failure.done);
                match protocol {
                    Protocol::Chat => {
                        assert_eq!(failure.data["error"]["type"], "server_error");
                        assert!(enc.response()["choices"][0]["finish_reason"].is_null());
                    }
                    Protocol::Messages => {
                        assert_eq!(failure.event.as_deref(), Some("error"));
                        assert!(enc.response()["stop_reason"].is_null());
                    }
                    Protocol::Responses => {
                        assert_eq!(failure.event.as_deref(), Some("response.failed"));
                        assert_eq!(failure.data["response"]["status"], "failed");
                        assert_eq!(failure.data["response"]["tool_choice"], "required");
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

#[test]
fn required_tool_choice_accepts_complete_calls_and_rejects_unknown_or_unfinished_calls() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        let mut enc = encoder_with_choice(protocol, ToolChoice::Required);
        let mut frames = enc.start();
        frames.extend(enc.apply(0, events()).unwrap());
        frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
        match protocol {
            Protocol::Chat => {
                assert_eq!(enc.response()["choices"][0]["finish_reason"], "tool_calls")
            }
            Protocol::Messages => assert_eq!(frames.last().unwrap().data["type"], "message_stop"),
            Protocol::Responses => {
                assert_eq!(frames.last().unwrap().data["type"], "response.completed");
                assert_eq!(enc.response()["tool_choice"], "required");
            }
            _ => unreachable!(),
        }
        let mut enc = encoder_with_choice(protocol, ToolChoice::Required);
        let mut unfinished = events();
        unfinished.pop();
        enc.apply(0, unfinished).unwrap();
        assert!(
            enc.finish(0, Termination::OutputLimit, 12, 0, None)
                .is_err()
        );
        let mut enc = encoder_with_choice(protocol, ToolChoice::Required);
        let error = enc
            .apply(
                0,
                vec![Event::ToolBegin {
                    index: 0,
                    name: "undeclared".into(),
                    id: None,
                }],
            )
            .unwrap_err();
        assert!(error.to_string().contains("undeclared tool"));
    }
}

#[test]
fn auto_tool_choice_returns_unknown_calls_across_parsers_and_protocols() {
    use crate::{
        model::contract::{ToolParser, ToolParserKind},
        output::{Input as OutputInput, OutputConfig, OutputPipeline, Piece, tagged},
    };

    let cases = [
        (
            ToolParserKind::QwenCoder,
            1,
            "",
            "<tool_call><function=missing__lookup><parameter=query>\ncafé\n</parameter></function></tool_call>",
        ),
        (
            ToolParserKind::QwenCoder,
            0,
            "",
            "<tool_call><function=missing__lookup><parameter=query>café</parameter></function></tool_call>",
        ),
        (
            ToolParserKind::GlmArgumentTags,
            0,
            "",
            "<tool_call>missing__lookup<arg_key>query</arg_key><arg_value>café</arg_value></tool_call>",
        ),
        (
            ToolParserKind::Dsml,
            0,
            "",
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"missing__lookup\"><｜DSML｜parameter name=\"query\" string=\"true\">café</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
        ),
        (
            ToolParserKind::Dsml,
            0,
            " ",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"missing__lookup\"><｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ),
        (
            ToolParserKind::Xtml,
            0,
            "",
            concat!(
                "<|close|>response<|sep|><|open|>tools<|sep|>",
                "<|open|>call tool=\"missing__lookup\" index=\"1\"<|sep|>",
                "<|open|>argument key=\"query\" type=\"string\"<|sep|>café",
                "<|close|>argument<|sep|><|close|>call<|sep|>",
                "<|close|>tools<|sep|><|close|>message<|sep|>"
            ),
        ),
    ];
    let markers = [
        (1, "<|open|>"),
        (2, "<|close|>"),
        (3, "<|sep|>"),
        (4, "｜DSML｜"),
    ];
    for (kind, wrapping_newlines, separator, text) in cases {
        let mut pieces = Vec::new();
        let mut rest = text;
        while let Some((at, id, marker)) = markers
            .iter()
            .filter_map(|(id, marker)| rest.find(marker).map(|at| (at, *id, *marker)))
            .min_by_key(|(at, _, _)| *at)
        {
            pieces.push(Piece::Text(rest[..at].into()));
            pieces.push(Piece::Token(id));
            pieces.push(Piece::Text(marker.into()));
            rest = &rest[at + marker.len()..];
        }
        pieces.push(Piece::Text(rest.into()));
        for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
            for split_characters in [false, true] {
                let mut syntax = crate::model::testing::metadata().frontend;
                syntax.tools = Some(ToolParser {
                    kind,
                    wrapping_newlines,
                    tag_separator: separator.into(),
                    open: String::new(),
                    close: String::new(),
                    args_marker: String::new(),
                    call_id_marker: String::new(),
                });
                let mut parser = OutputPipeline::new(OutputConfig {
                    syntax,
                    control_tokens: markers
                        .iter()
                        .map(|(id, text)| (*id, (*text).into()))
                        .collect(),
                    content: tagged::OutputConfig {
                        structured: false,
                        start: tagged::OutputStart::Content,
                        tools: vec![json!({"type":"function","function":{
                            "name":"lookup","parameters":{"type":"object","properties":{"query":{"type":"string"}}}
                        }})],
                    },
                });
                let mut enc = encoder(protocol);
                let mut frames = enc.start();
                let mut events = Vec::new();
                for piece in &pieces {
                    let inputs: Vec<_> = match piece {
                        Piece::Logprob(_) => {
                            unreachable!("tool parser fixture contains only tokens and text")
                        }
                        Piece::Token(id) => vec![OutputInput::Token(*id)],
                        // Control tokens decode whole; split only ordinary text.
                        Piece::Text(text)
                            if split_characters
                                && !markers.iter().any(|(_, marker)| text.as_str() == *marker) =>
                        {
                            text.char_indices()
                                .map(|(at, ch)| OutputInput::Text(&text[at..at + ch.len_utf8()]))
                                .collect()
                        }
                        Piece::Text(text) => vec![OutputInput::Text(text)],
                    };
                    for input in inputs {
                        let parsed = parser.push(input).unwrap();
                        events.extend(parsed.clone());
                        frames.extend(enc.apply(0, parsed).unwrap());
                    }
                }
                let parsed = parser.finish(Termination::Eos).unwrap();
                events.extend(parsed.clone());
                frames.extend(enc.apply(0, parsed).unwrap());
                frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
                let response = enc.response();
                let expected = json!({"query":"café"});
                match protocol {
                    Protocol::Chat => {
                        let call = &response["choices"][0]["message"]["tool_calls"][0];
                        assert_eq!(call["function"]["name"], "missing__lookup");
                        assert_eq!(
                            serde_json::from_str::<Value>(
                                call["function"]["arguments"].as_str().unwrap()
                            )
                            .unwrap(),
                            expected
                        );
                        assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
                        assert!(frames.iter().any(|f| f.data["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "missing__lookup"));
                        assert!(frames.last().unwrap().done);
                    }
                    Protocol::Messages => {
                        assert_eq!(response["content"][0]["name"], "missing__lookup");
                        assert_eq!(response["content"][0]["input"], expected);
                        assert_eq!(response["stop_reason"], "tool_use");
                        assert!(
                            frames
                                .iter()
                                .any(|f| f.data["content_block"]["name"] == "missing__lookup")
                        );
                        assert_eq!(frames.last().unwrap().data["type"], "message_stop");
                    }
                    Protocol::Responses => {
                        let call = &response["output"][0];
                        assert_eq!(call["type"], "function_call");
                        assert_eq!(call["name"], "missing__lookup");
                        assert!(call.get("namespace").is_none());
                        assert_eq!(
                            serde_json::from_str::<Value>(call["arguments"].as_str().unwrap())
                                .unwrap(),
                            expected
                        );
                        assert_eq!(response["status"], "completed");
                        assert!(
                            frames
                                .iter()
                                .any(|f| f.data["item"]["name"] == "missing__lookup")
                        );
                        assert_eq!(frames.last().unwrap().data["type"], "response.completed");
                    }
                    _ => unreachable!(),
                }
                let streamed_arguments: String =
                    frames
                        .iter()
                        .filter_map(|frame| {
                            match protocol {
                                Protocol::Chat => frame.data["choices"][0]["delta"]["tool_calls"]
                                    [0]["function"]["arguments"]
                                    .as_str(),
                                Protocol::Messages => frame.data["delta"]["partial_json"].as_str(),
                                Protocol::Responses
                                    if frame.data["type"]
                                        == "response.function_call_arguments.delta" =>
                                {
                                    frame.data["delta"].as_str()
                                }
                                _ => None,
                            }
                        })
                        .collect();
                assert_eq!(
                    serde_json::from_str::<Value>(&streamed_arguments).unwrap(),
                    expected
                );
                let mut required = encoder_with_choice(protocol, ToolChoice::Required);
                assert!(
                    required
                        .apply(0, events)
                        .unwrap_err()
                        .to_string()
                        .contains("undeclared tool")
                );
            }
        }
    }
}

#[test]
fn glm_arguments_that_mismatch_declared_types_complete_every_protocol() {
    use crate::{
        model::contract::{ToolParser, ToolParserKind},
        output::{Input as OutputInput, OutputConfig, OutputPipeline, tagged},
    };

    let text = "<tool_call>lookup<arg_key>enabled</arg_key><arg_value>\"true\"</arg_value><arg_key>count</arg_key><arg_value>two</arg_value></tool_call>";
    let expected = json!({"enabled":"true","count":"two"});
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut parser = OutputPipeline::new(OutputConfig {
            syntax,
            control_tokens: vec![],
            content: tagged::OutputConfig {
                structured: false,
                start: tagged::OutputStart::Content,
                tools: vec![json!({"type":"function","function":{
                    "name":"lookup","parameters":{"type":"object","properties":{
                        "enabled":{"type":"boolean"},"count":{"type":"integer"}
                    }}
                }})],
            },
        });
        let mut enc = encoder(protocol);
        let mut frames = enc.start();
        for (at, ch) in text.char_indices() {
            let parsed = parser
                .push(OutputInput::Text(&text[at..at + ch.len_utf8()]))
                .unwrap();
            frames.extend(enc.apply(0, parsed).unwrap());
        }
        let parsed = parser.finish(Termination::Eos).unwrap();
        frames.extend(enc.apply(0, parsed).unwrap());
        frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
        let response = enc.response();
        let arguments = match protocol {
            Protocol::Chat => {
                assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
                assert!(frames.last().unwrap().done);
                let call = &response["choices"][0]["message"]["tool_calls"][0];
                assert_eq!(call["function"]["name"], "lookup");
                serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap())
                    .unwrap()
            }
            Protocol::Messages => {
                assert_eq!(response["stop_reason"], "tool_use");
                assert_eq!(frames.last().unwrap().data["type"], "message_stop");
                assert_eq!(response["content"][0]["name"], "lookup");
                response["content"][0]["input"].clone()
            }
            Protocol::Responses => {
                assert_eq!(response["status"], "completed");
                assert_eq!(frames.last().unwrap().data["type"], "response.completed");
                let call = &response["output"][0];
                assert_eq!(call["name"], "lookup");
                serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap()
            }
            _ => unreachable!(),
        };
        assert_eq!(arguments, expected, "{protocol:?}");
    }
}

#[test]
fn parallel_tool_controls_decode_to_the_same_limit() {
    for (protocol, body) in [
        (
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"Hello"}]}),
        ),
        (
            Protocol::Messages,
            json!({"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}),
        ),
        (Protocol::Responses, json!({"input":"Hello"})),
    ] {
        assert!(request(protocol, body.clone()).parallel_tool_calls);
        let mut disabled = body.clone();
        disabled["parallel_tool_calls"] = json!(false);
        assert!(!request(protocol, disabled).parallel_tool_calls);
        let mut enabled = body;
        enabled["parallel_tool_calls"] = json!(true);
        assert!(request(protocol, enabled).parallel_tool_calls);
    }
    for disabled in [false, true] {
        let req = request(
            Protocol::Messages,
            json!({"messages":[{"role":"user","content":"Hello"}],
            "max_tokens":32,"tool_choice":{"type":"auto","disable_parallel_tool_use":disabled}}),
        );
        assert_eq!(req.parallel_tool_calls, !disabled);
    }
    assert!(
        decode(
            Protocol::Messages,
            json!({"messages":[{"role":"user","content":"Hello"}],
        "max_tokens":32,"parallel_tool_calls":false,
        "tool_choice":{"type":"auto","disable_parallel_tool_use":"invalid"}}),
            false
        )
        .is_err()
    );
}

#[test]
fn disabled_parallel_calls_stop_before_the_second_call_is_emitted() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        for choice in [ToolChoice::Auto, ToolChoice::Required, ToolChoice::Named("lookup".into())] {
            for parallel in [false, true] {
                for together in [false, true] {
                    let mut enc = encoder_with_parallel(protocol, choice.clone(), parallel);
                    let mut first = events();
                    if !together {
                        enc.apply(0, std::mem::take(&mut first)).unwrap();
                    }
                    first.extend([
                        Event::ToolBegin { index: 1, name: if parallel { "lookup" } else { "unknown" }.into(), id: Some("second".into()) },
                        Event::ToolArguments { index: 1, text: "{}".into() },
                        Event::ToolEnd { index: 1 },
                        Event::Content("after second".into()),
                    ]);
                    let frames = enc.apply(0, first).unwrap();
                    assert_eq!(enc.tool_limit_reached(0), !parallel);
                    if !parallel {
                        assert!(!format!("{frames:?}").contains("second"));
                        assert!(enc.apply(0, vec![Event::Content("ignored".into())]).unwrap().is_empty());
                    }
                    let cause = if parallel { Termination::Eos } else if together {
                        Termination::UserStop
                    } else { Termination::OutputLimit };
                    enc.finish(0, cause, 12, 0, Some("discarded stop".into())).unwrap();
                    if !parallel && protocol == Protocol::Messages {
                        assert!(enc.response()["stop_sequence"].is_null());
                    }
                    let calls = enc.outputs[0].blocks.iter().filter(|b| matches!(b, super::super::output::Block::Tool { .. })).count();
                    assert_eq!(calls, if parallel { 2 } else { 1 });
                    match protocol {
                        Protocol::Chat => assert_eq!(enc.response()["choices"][0]["finish_reason"], "tool_calls"),
                        Protocol::Messages => assert_eq!(enc.response()["stop_reason"], "tool_use"),
                        Protocol::Responses => assert_eq!(enc.response()["status"], "completed"),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
}

#[test]
fn disabled_parallel_calls_allow_zero_or_one_and_combine_with_required() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        for choice in [ToolChoice::Auto, ToolChoice::Required, ToolChoice::Named("lookup".into())] {
            for count in [0, 1] {
                let mut enc = encoder_with_parallel(protocol, choice.clone(), false);
                enc.apply(
                    0,
                    if count == 1 {
                        events()
                    } else {
                        vec![Event::Content("OK".into())]
                    },
                )
                .unwrap();
                let result = enc.finish(0, Termination::Eos, 12, 0, None);
                assert_eq!(result.is_ok(), count == 1 || choice == ToolChoice::Auto);
                if protocol == Protocol::Responses {
                    assert_eq!(enc.response()["parallel_tool_calls"], false);
                }
            }
        }
    }
}

#[test]
fn developer_and_system_instructions_lower_to_one_template_preamble() {
    let req = request(
        Protocol::Responses,
        json!({"instructions":"System policy", "input":[
            {"role":"developer","content":"Repository rules"},
            {"role":"user","content":"Do the task"},
            {"role":"developer","content":"Additional rules"}
        ]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
    assert_eq!(native.len(), 2);
    assert_eq!(
        native[0],
        json!({"role":"system","content":"System instructions:\nSystem policy\n\nDeveloper instructions:\nRepository rules\n\nDeveloper instructions:\nAdditional rules"})
    );
    assert_eq!(native[1]["role"], "user");
}
#[test]
fn response_history_retains_reasoning_calls_results_and_namespaces() {
    let req = request(
        Protocol::Responses,
        json!({"input":[{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Think"}]},{"type":"function_call","call_id":"c","name":"run","namespace":"shell","arguments":"{\"x\":2}"},{"type":"function_call_output","call_id":"c","output":[{"type":"input_text","text":"ok"}]},{"role":"user","content":"Continue"}],"tools":[{"type":"namespace","name":"shell","tools":[{"type":"function","name":"run","parameters":{"type":"object"}}]}]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    assert_eq!(messages.len(), 3);
    assert!(
        matches!(&messages[0].parts[..],[Part::Reasoning(_),Part::ToolCall{name,..}] if name=="shell__run")
    );
    let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
    assert_eq!(native[0]["reasoning_content"], "Think");
    assert_eq!(native[0]["tool_calls"][0]["id"], "c");
    assert_eq!(native[1]["tool_call_id"], "c");
}
#[test]
fn responses_history_uses_summary_only_when_reasoning_text_is_empty() {
    for (text, expected) in [("", "Check café hours"), ("Read the sign", "Read the sign")] {
        let req = request(
            Protocol::Responses,
            json!({"input": [
                {"role":"user", "content":"When does the café open?"},
                {"type":"reasoning",
                 "content":[{"type":"reasoning_text", "text":""}, {"type":"reasoning_text", "text":text}],
                 "summary":[{"type":"summary_text", "text":"Check café hours"}]},
                {"role":"assistant", "content":"At nine."},
                {"role":"user", "content":"And on Sundays?"}
            ]}),
        );
        let Input::Conversation(messages) = req.input else {
            panic!()
        };
        let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
        assert_eq!(native[1]["reasoning_content"], expected);
        assert_eq!(native[1]["content"], "At nine.");
    }
}
#[test]
fn messages_accept_webp_image_sources() {
    let req = request(
        Protocol::Messages,
        json!({"max_tokens":4,"messages":[{"role":"user",
        "content":[{"type":"image","source":{"type":"base64","media_type":"image/webp","data":"AA=="}}]}]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
    assert_eq!(
        native[0]["content"][0]["image_url"]["url"],
        "data:image/webp;base64,AA=="
    );
}

#[test]
fn messages_accept_gif_image_sources() {
    let req = request(
        Protocol::Messages,
        json!({"max_tokens":4,"messages":[{"role":"user",
        "content":[{"type":"image","source":{"type":"base64","media_type":"image/gif","data":"AA=="}}]}]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
    assert_eq!(
        native[0]["content"][0]["image_url"]["url"],
        "data:image/gif;base64,AA=="
    );
}

#[test]
fn messages_preserve_mixed_tool_results_and_images() {
    let req = request(
        Protocol::Messages,
        json!({"max_tokens":4,"messages":[{"role":"user","content":[{"type":"text","text":"before"},{"type":"tool_result","tool_use_id":"c","is_error":true,"content":[{"type":"text","text":"failed"}]},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},{"type":"text","text":"after"}]}]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
    assert_eq!(native.len(), 3);
    assert_eq!(native[0]["content"], "before");
    assert_eq!(native[1]["is_error"], true);
    assert_eq!(
        native[2]["content"][0]["image_url"]["url"],
        "data:image/png;base64,AA=="
    );
}

#[test]
fn messages_preserve_inline_system_text_and_discard_message_controls() {
    let body = json!({"max_tokens":32,"system":"Initial instructions",
    "output_config":{"effort":"low"},"messages":[
        {"role":"user","content":"Hello"},
        {"role":"system","content":[{"type":"text","text":"Environment","cache_control":{"type":"ephemeral"}}],
            "output_config":{"effort":"xhigh"}},
        {"role":"assistant","content":"Ready"},
        {"role":"user","content":"Continue"},
        {"role":"system","content":[],"output_config":{"effort":"high"}}
    ]});
    for count in [false, true] {
        let req = decode(Protocol::Messages, body.clone(), count)
            .unwrap()
            .request;
        assert_eq!(req.options.effort, Some(inference::Effort::Low));
        let Input::Conversation(messages) = req.input else {
            panic!()
        };
        assert_eq!(
            template_messages(&messages, ToolChoice::Auto, &[], true).unwrap(),
            vec![
                json!({"role":"system","content":"Initial instructions"}),
                json!({"role":"user","content":"Hello"}),
                json!({"role":"system","content":"Environment"}),
                json!({"role":"assistant","content":"Ready"}),
                json!({"role":"user","content":"Continue"}),
            ]
        );
    }
}

#[test]
fn messages_empty_system_controls_do_not_break_assistant_continuation() {
    let req = request(
        Protocol::Messages,
        json!({"max_tokens":32,"messages":[
            {"role":"user","content":"Finish the sentence"},
            {"role":"assistant","content":"The answer is"},
            {"role":"system","content":[],"output_config":{"effort":"xhigh"}},
            {"role":"system","content":"","thinking":{"type":"disabled"}}
        ]}),
    );
    assert_eq!(req.options.effort, None);
    assert_eq!(req.options.template.get("enable_thinking"), None);
    assert_eq!(req.options.template["continue_final_message"], true);
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    assert_eq!(messages.len(), 2);
}
#[test]
fn all_completion_prompt_forms_and_choice_counts() {
    for (value, prompts) in [
        (json!("x"), 1),
        (json!(["x", "y"]), 2),
        (json!([1, 2]), 1),
        (json!([[1, 2], [3]]), 2),
    ] {
        let req = request(
            Protocol::Completions,
            json!({"prompt":value,"n":3,"max_tokens":0,"echo":true}),
        );
        assert_eq!(req.generation_count().unwrap(), prompts * 3);
        assert_eq!(req.options.output_limit, Some(0));
    }
    let req = request(Protocol::Completions, json!({"prompt":[1,3,2]}));
    assert_eq!(
        req.input,
        Input::Raw(vec![RawPrompt::Tokens(vec![1, 3, 2])])
    );
    for value in [
        json!([]),
        json!([[]]),
        json!([-1]),
        json!([1, "x"]),
        json!(["x", [1]]),
    ] {
        assert!(decode(Protocol::Completions, json!({"prompt":value}), false).is_err());
    }
}
#[test]
fn unsupported_controls_are_rejected_before_generation() {
    for field in [
        json!({"conversation":"c"}),
        json!({"background":true}),
        json!({"previous_response_id":""}),
        json!({"store":"yes"}),
        json!({"generate":"no"}),
        json!({"tool_choice":{"type":"function","name":"lookup"}}),
        json!({"truncation":"auto"}),
        json!({"tools":[{"type":"custom","name":"f","strict":true}]}),
        json!({"tools":[{"type":"web_search"}]}),
        json!({"audio":{"voice":"alloy"}}),
    ] {
        let mut body = json!({"input":"x"});
        body.as_object_mut()
            .unwrap()
            .extend(field.as_object().unwrap().clone());
        assert!(decode(Protocol::Responses, body, false).is_err());
    }
    let stateful = decode(
        Protocol::Responses,
        json!({
            "instructions": "Be brief.",
            "previous_response_id": "resp-1",
            "store": false,
            "generate": false,
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]
        }),
        false,
    )
    .unwrap();
    assert!(!stateful.generate);
    assert!(!stateful.store);
    assert_eq!(stateful.previous_response_id.as_deref(), Some("resp-1"));
    assert_eq!(stateful.instructions.as_deref(), Some("Be brief."));
    let Input::Conversation(delta) = stateful.request.input else {
        panic!("expected conversation input");
    };
    assert_eq!(delta.len(), 1);
    assert_eq!(delta[0].role, inference::Role::Tool);

    let empty_delta = decode(
        Protocol::Responses,
        json!({"previous_response_id": "resp-1"}),
        false,
    )
    .unwrap();
    assert!(empty_delta.generate);
    assert!(!empty_delta.store);
    assert_eq!(empty_delta.previous_response_id.as_deref(), Some("resp-1"));
    assert!(matches!(empty_delta.request.input, Input::Conversation(ref m) if m.is_empty()));

    let stored = decode(
        Protocol::Responses,
        json!({"input": "save me", "store": true}),
        false,
    )
    .unwrap();
    assert!(stored.store);
    let stored_null = decode(
        Protocol::Responses,
        json!({"input": "default false", "store": null}),
        false,
    )
    .unwrap();
    assert!(!stored_null.store);

    let mut encoder = Encoder::new(
        Protocol::Responses,
        "resp-store-1".into(),
        "test-model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 2,
            image_tokens: 0,
        }],
        vec![],
        ToolChoice::Auto,
        true,
        false,
        json!({}),
    );
    encoder.set_store(true);
    let created = encoder.start();
    assert_eq!(created[0].data["response"]["store"], true);
    let _ = encoder.finish(0, Termination::Eos, 0, 0, None).unwrap();
    assert_eq!(encoder.complete_response()["store"], true);

    for field in [
        json!({"suffix":"tail"}),
        json!({"best_of":2}),
    ] {
        let mut body = json!({"prompt":"x"});
        body.as_object_mut()
            .unwrap()
            .extend(field.as_object().unwrap().clone());
        assert!(decode(Protocol::Completions, body, false).is_err());
    }
}
#[test]
fn reasoning_mapping_and_explicit_template_overrides() {
    for (budget, effort) in [
        (5000, inference::Effort::Low),
        (5001, inference::Effort::High),
        (20001, inference::Effort::Max),
    ] {
        let req = request(
            Protocol::Messages,
            json!({"max_tokens":30000,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"enabled","budget_tokens":budget}}),
        );
        assert_eq!(req.options.effort, Some(effort));
    }
    let req = request(
        Protocol::Responses,
        json!({"input":"x","reasoning":{"effort":"none"},"chat_template_kwargs":{"enable_thinking":true}}),
    );
    assert_eq!(req.options.template["enable_thinking"], true);
}

#[test]
fn messages_preserve_context_and_custom_function_schemas() {
    let body = json!({"max_tokens":32,"messages":[{"role":"user","content":"x"}],
        "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},
        "tools":[{"type":"custom","name":"lookup","input_schema":{"type":"object","properties":{"query":{"type":"string"}}}}]});
    let req = request(Protocol::Messages, body.clone());
    assert!(!req.tools[0].custom);
    assert_eq!(
        req.tools[0].parameters["properties"]["query"]["type"],
        "string"
    );
    let mut edits = body;
    edits["context_management"]["edits"][0]["keep"] = json!({"type":"thinking_turns","value":1});
    assert!(decode(Protocol::Messages, edits, false).is_err());
}

#[test]
fn custom_tool_input_requires_a_string_before_completion() {
    for args in [r#"{"input":"hello"}"#, r#"{"input":3}"#, "{}"] {
        let mut tools = tools();
        tools[0].custom = true;
        let mut e = Encoder::new(
            Protocol::Responses,
            "test".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage {
                tokens: 1,
                image_tokens: 0,
            }],
            tools,
            ToolChoice::Auto,
            true,
            false,
            json!({}),
        );
        let result = e.apply(
            0,
            vec![
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: None,
                },
                Event::ToolArguments {
                    index: 0,
                    text: args.into(),
                },
                Event::ToolEnd { index: 0 },
            ],
        );
        if args.contains("hello") {
            assert!(result.is_ok());
            e.finish(0, Termination::Eos, 5, 0, None).unwrap();
            assert_eq!(e.response()["output"][0]["input"], "hello");
        } else {
            assert!(result.is_err());
            assert_eq!(
                e.failure(&"invalid tool input".into()).data["type"],
                "response.failed"
            );
        }
    }
}
#[test]
fn tool_name_collisions_and_unknown_custom_formats_are_explicit_errors() {
    for tools in [
        json!([{"type":"function","name":"a__b"},{"type":"namespace","name":"a","tools":[{"type":"function","name":"b"}]}]),
        json!([{"type":"custom","name":"patch","format":{"type":"grammar","syntax":"unknown","definition":"start: /./"}}]),
    ] {
        assert!(
            decode(
                Protocol::Responses,
                json!({"input":"x","tools":tools}),
                false
            )
            .is_err()
        );
    }
}
#[test]
fn messages_stream_reconstructs_ordered_buffered_blocks() {
    let mut encoder = encoder(Protocol::Messages);
    let mut frames = encoder.start();
    frames.extend(encoder.apply(0, events()).unwrap());
    frames.extend(encoder.finish(0, Termination::Eos, 12, 3, None).unwrap());
    let expected = encoder.response();
    assert_eq!(expected["stop_reason"], "tool_use");
    assert_eq!(expected["usage"]["input_tokens"], 14);
    assert_eq!(expected["usage"]["cache_read_input_tokens"], 3);
    assert_eq!(expected["usage"]["output_tokens"], 12);
    let mut blocks = vec![];
    for frame in &frames {
        let i = frame.data["index"].as_u64().unwrap_or(0) as usize;
        match frame.data["type"].as_str() {
            Some("content_block_start") => blocks.push(frame.data["content_block"].clone()),
            Some("content_block_delta") => {
                let delta = &frame.data["delta"];
                match delta["type"].as_str().unwrap() {
                    "text_delta" => {
                        let s = blocks[i]["text"].as_str().unwrap().to_owned()
                            + delta["text"].as_str().unwrap();
                        blocks[i]["text"] = json!(s)
                    }
                    "thinking_delta" => {
                        let s = blocks[i]["thinking"].as_str().unwrap().to_owned()
                            + delta["thinking"].as_str().unwrap();
                        blocks[i]["thinking"] = json!(s)
                    }
                    "signature_delta" => blocks[i]["signature"] = delta["signature"].clone(),
                    "input_json_delta" => {
                        let s = blocks[i]
                            .get("partial")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned()
                            + delta["partial_json"].as_str().unwrap();
                        blocks[i]["partial"] = json!(s)
                    }
                    _ => panic!(),
                }
            }
            Some("content_block_stop") if blocks[i]["type"] == "tool_use" => {
                let partial = blocks[i]
                    .as_object_mut()
                    .unwrap()
                    .remove("partial")
                    .unwrap();
                blocks[i]["input"] = serde_json::from_str(partial.as_str().unwrap()).unwrap();
            }
            _ => {}
        }
    }
    assert_eq!(json!(blocks), expected["content"]);
    assert_eq!(frames.last().unwrap().data["type"], "message_stop");
}

#[test]
fn chat_usage_excludes_tool_calls_before_a_thinking_frame() {
    use crate::{
        output::{OutputConfig, OutputPipeline, tagged},
        server::output::{Decoder, tests::frontend},
    };

    let pieces = [
        "<|message_model|>",
        "lookup",
        "<|content_invoke_tool_json|>",
        r#"{"name":"lookup","args":{"q":"café"}}"#,
        "<|end_message|>",
        "<|content_thinking|>",
        "Plan",
    ];
    let frontend = frontend(&pieces);
    let mut contracts: Value = serde_json::from_str(include_str!(
        "../../../tests/support/contracts/inkling2_frontend.json"
    ))
    .unwrap();
    let config = OutputConfig {
        syntax: serde_json::from_value(contracts["text"].take()).unwrap(),
        control_tokens: [0, 2, 4, 5]
            .map(|id| (id, pieces[id as usize].into()))
            .to_vec(),
        content: tagged::OutputConfig {
            start: tagged::OutputStart::RecipientFrame,
            structured: false,
            tools: vec![json!({"function":{"name":"lookup"}})],
        },
    };
    let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config));
    let mut enc = encoder(Protocol::Chat);
    let tokens = [0, 1, 2, 3, 4, 0, 5, 6, 4];
    for token in tokens {
        enc.apply(0, decoder.push(token).unwrap()).unwrap();
    }
    enc.apply(0, decoder.finish(Termination::Eos).unwrap())
        .unwrap();
    enc.report_reasoning_tokens(0, decoder.reasoning_tokens());
    let frames = enc
        .finish(0, Termination::Eos, tokens.len() as u32, 0, None)
        .unwrap();
    let response = enc.response();
    let message = &response["choices"][0]["message"];
    assert_eq!(
        message["tool_calls"][0]["function"]["arguments"],
        r#"{"q":"café"}"#
    );
    assert_eq!(message["reasoning_content"], "Plan");
    let usage = &response["usage"];
    assert_eq!(usage["completion_tokens"], tokens.len());
    // The thinking frame contributes its two headers and the token spelling "Plan".
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 3);
    assert_eq!(&frames[frames.len() - 2].data["usage"], usage);
}

#[test]
fn chat_usage_reports_reasoning_tokens_and_completions_omits_them() {
    let mut chat = encoder(Protocol::Chat);
    let mut frames = chat.start();
    frames.extend(chat.apply(0, events()).unwrap());
    chat.report_reasoning_tokens(0, 5);
    frames.extend(chat.finish(0, Termination::Eos, 12, 3, None).unwrap());
    assert_eq!(
        chat.response()["usage"]["completion_tokens_details"]["reasoning_tokens"],
        5,
        "clients translating Chat traffic read completion_tokens_details"
    );
    let chat_usage = &chat.response()["usage"];
    assert!(
        chat_usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap()
            <= chat_usage["completion_tokens"].as_u64().unwrap(),
        "reasoning is a subset of generated output"
    );

    let mut plain = encoder(Protocol::Completions);
    let mut frames = plain.start();
    frames.extend(plain.apply(0, events()).unwrap());
    plain.report_reasoning_tokens(0, 5);
    frames.extend(plain.finish(0, Termination::Eos, 12, 3, None).unwrap());
    assert!(
        plain.response()["usage"].get("completion_tokens_details").is_none(),
        "raw completions has no reasoning region to report"
    );
}

#[test]
fn responses_stream_has_stable_ids_sequence_and_terminal_output() {
    let mut encoder = encoder(Protocol::Responses);
    let mut frames = encoder.start();
    frames.extend(encoder.apply(0, events()).unwrap());
    encoder.report_reasoning_tokens(0, 7);
    frames.extend(encoder.finish(0, Termination::Eos, 12, 3, None).unwrap());
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.data["sequence_number"], i as u64);
    }
    let done: Vec<_> = frames
        .iter()
        .filter(|f| f.data["type"] == "response.output_item.done")
        .map(|f| f.data["item"].clone())
        .collect();
    assert_eq!(json!(done), encoder.response()["output"]);
    assert_eq!(frames.last().unwrap().data["response"], encoder.response());
    assert_eq!(
        encoder.response()["usage"]["input_tokens_details"]["cached_tokens"],
        3
    );
    assert_eq!(
        encoder.response()["usage"]["output_tokens_details"]["reasoning_tokens"],
        7,
        "the Responses usage schema requires output_tokens_details"
    );
    let responses_usage = &encoder.response()["usage"];
    assert!(
        responses_usage["output_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap()
            <= responses_usage["output_tokens"].as_u64().unwrap(),
        "reasoning is a subset of generated output"
    );
    let mut history = encoder.response()["output"].as_array().unwrap().clone();
    history.push(json!({"type":"function_call_output","call_id":"call_1","output":"found"}));
    assert!(
        decode(
            Protocol::Responses,
            json!({"input":history,"tools":[{"type":"function","name":"lookup"}]}),
            false
        )
        .is_ok()
    );
}

#[test]
fn responses_failure_preserves_completed_output_items() {
    let mut enc = custom_tool_encoder(ToolChoice::Auto);
    let _ = enc.start();
    let call = |index, input: &str| {
        [
            Event::ToolBegin {
                index,
                name: "lookup".into(),
                id: None,
            },
            Event::ToolArguments {
                index,
                text: json!({"input": input}).to_string(),
            },
            Event::ToolEnd { index },
        ]
    };
    let mut first = vec![Event::Reasoning("Check the city".into())];
    first.extend(call(0, "SELECT city"));
    let frames = enc.apply(0, first).unwrap();
    let done: Vec<_> = frames
        .iter()
        .filter(|frame| frame.event.as_deref() == Some("response.output_item.done"))
        .map(|frame| &frame.data["item"])
        .collect();
    assert_eq!(done[0]["content"][0]["text"], "Check the city");
    assert_eq!(done[1]["input"], "SELECT city");

    let error = enc.apply(0, call(1, "SELECT *").into()).unwrap_err();
    let failed = enc.failure(&error);
    assert_eq!(failed.event.as_deref(), Some("response.failed"));
    let output = &failed.data["response"]["output"];
    assert_eq!(&output[0], done[0]);
    assert_eq!(&output[1], done[1]);
    assert_ne!(output[2]["status"], "completed");
}

#[test]
fn thinking_markers_round_trip_and_foreign_opaque_history_is_rejected() {
    let mut encoder = encoder(Protocol::Messages);
    encoder
        .apply(0, vec![Event::Reasoning("think".into())])
        .unwrap();
    encoder
        .finish(0, Termination::OutputLimit, 1, 0, None)
        .unwrap();
    let output = encoder.response();
    assert!(decode(Protocol::Messages,json!({"messages":[{"role":"assistant","content":output["content"]},{"role":"user","content":"next"}],"max_tokens":2}),false).is_ok());
    assert!(
        decode(
            Protocol::Responses,
            json!({"input":[{"type":"reasoning","summary":[],"encrypted_content":"opaque"}]}),
            false
        )
        .is_err()
    );
}
#[test]
fn final_timings_report_counts_rates_and_protocol_placement() {
    for protocol in [
        Protocol::Chat,
        Protocol::Completions,
        Protocol::Messages,
        Protocol::Responses,
    ] {
        let mut enc = encoder(protocol);
        enc.report_timings(0, request_timings(Some(1_000_000), Some(11_000_000), Some(31_000_000), 7, 5));
        let frames = enc.finish(0, Termination::Eos, 5, 9, None).unwrap();
        let expected = json!({
            "cache_n": 9,
            "prompt_n": 8,
            "prompt_ms": 10.0,
            "prompt_per_token_ms": 1.25,
            "prompt_per_second": 800.0,
            "predicted_n": 5,
            "predicted_ms": 20.0,
            "predicted_per_token_ms": 5.0,
            "predicted_per_second": 200.0,
            "draft_n": 7,
            "draft_n_accepted": 5,
        });
        assert_eq!(enc.complete_response()["timings"], expected);
        match protocol {
            Protocol::Chat | Protocol::Completions => {
                assert_eq!(frames[frames.len() - 2].data["timings"], expected);
                assert_eq!(frames[frames.len() - 2].data["choices"], json!([]));
                assert!(frames.last().unwrap().done);
                assert!(frames.last().unwrap().data.get("timings").is_none());
            }
            Protocol::Messages => {
                let delta = frames.iter().find(|frame| frame.data["type"] == "message_delta").unwrap();
                assert_eq!(delta.data["timings"], expected);
            }
            Protocol::Responses => {
                let terminal = frames.last().unwrap();
                assert_eq!(terminal.data["timings"], expected);
                assert!(terminal.data["response"].get("timings").is_none());
                let mut incomplete = encoder(protocol);
                incomplete.report_timings(0, request_timings(Some(1_000_000), Some(11_000_000), Some(31_000_000), 7, 5));
                let frames = incomplete.finish(0, Termination::OutputLimit, 5, 9, None).unwrap();
                let terminal = frames.last().unwrap();
                assert_eq!(terminal.data["type"], "response.incomplete");
                assert_eq!(terminal.data["timings"], expected);
                assert!(terminal.data["response"].get("timings").is_none());
            }
        }
    }
}

#[test]
fn final_choice_carries_timings_when_stream_usage_is_not_requested() {
    for protocol in [Protocol::Chat, Protocol::Completions] {
        let mut enc = encoder(protocol);
        enc.include_usage = false;
        enc.report_timings(0, request_timings(Some(1), Some(2), Some(3), 0, 0));
        let frames = enc.finish(0, Termination::Eos, 2, 4, None).unwrap();
        assert_eq!(frames[0].data["timings"]["cache_n"], 4);
        assert_eq!(frames[0].data["choices"][0]["finish_reason"], "stop");
        assert!(frames[0].data.get("usage").is_none());
        assert!(frames.last().unwrap().done);
        assert!(frames.last().unwrap().data.get("timings").is_none());
    }
}

#[test]
fn multi_choice_and_multi_prompt_completions_omit_timings() {
    // n = 2 (including max_tokens = 1 zero-decode case) omits timings.
    let mut multi_choice = Encoder::new(
        Protocol::Completions,
        "test".into(),
        "model".into(),
        1,
        2,
        vec![PromptUsage { tokens: 17, image_tokens: 0 }],
        vec![],
        ToolChoice::Auto,
        true,
        false,
        json!({}),
    );
    multi_choice.report_timings(0, request_timings(Some(1_000_000), Some(10_000_000), Some(10_000_000), 2, 1));
    multi_choice.report_timings(1, request_timings(Some(2_000_000), Some(20_000_000), Some(20_000_000), 5, 3));
    let f0 = multi_choice.finish(0, Termination::OutputLimit, 1, 4, None).unwrap();
    let f1 = multi_choice.finish(1, Termination::OutputLimit, 1, 4, None).unwrap();
    assert!(f0.iter().chain(&f1).all(|frame| frame.data.get("timings").is_none()));
    assert!(multi_choice.complete_response().get("timings").is_none());

    // Batched prompts (prompts.len() = 2, n = 1) omits timings.
    let mut multi_prompt = Encoder::new(
        Protocol::Completions,
        "test".into(),
        "model".into(),
        1,
        1,
        vec![
            PromptUsage { tokens: 10, image_tokens: 0 },
            PromptUsage { tokens: 10_000, image_tokens: 0 },
        ],
        vec![],
        ToolChoice::Auto,
        true,
        false,
        json!({}),
    );
    multi_prompt.report_timings(0, request_timings(Some(0), Some(1_000_000), Some(2_000_000), 0, 0));
    multi_prompt.report_timings(1, request_timings(Some(1_000_000), Some(501_000_000), Some(510_000_000), 0, 0));
    let p0 = multi_prompt.finish(0, Termination::Eos, 2, 0, None).unwrap();
    let p1 = multi_prompt.finish(1, Termination::Eos, 2, 0, None).unwrap();
    assert!(p0.iter().chain(&p1).all(|frame| frame.data.get("timings").is_none()));
    assert!(multi_prompt.complete_response().get("timings").is_none());
}

#[test]
fn parallel_tool_limit_preserves_timings_while_ordinary_cancel_omits_it() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        let mut tool_stopped = encoder(protocol);
        tool_stopped.set_tool_limit_reached(0, true);
        tool_stopped.report_timings(
            0,
            request_timings(Some(1_000_000), Some(11_000_000), Some(31_000_000), 4, 3),
        );
        let frames = tool_stopped
            .finish(0, Termination::Cancelled, 5, 9, None)
            .unwrap();
        let response = tool_stopped.complete_response();
        assert_eq!(response["timings"]["cache_n"], 9);
        assert_eq!(response["timings"]["prompt_n"], 8);
        assert_eq!(response["timings"]["predicted_n"], 5);
        assert_eq!(response["timings"]["draft_n"], 4);
        assert_eq!(response["timings"]["draft_n_accepted"], 3);
        let terminal = frames
            .iter()
            .rev()
            .find(|frame| !frame.done && frame.event.as_deref() != Some("message_stop"))
            .unwrap();
        assert_eq!(terminal.data["timings"], response["timings"]);

        let mut tool_errored = encoder(protocol);
        tool_errored.set_tool_limit_reached(0, true);
        tool_errored.report_timings(
            0,
            request_timings(Some(1_000_000), Some(11_000_000), Some(31_000_000), 4, 3),
        );
        let err_frames = tool_errored
            .finish(0, Termination::ExecutionError, 5, 9, None)
            .unwrap();
        assert!(tool_errored.complete_response().get("timings").is_none());
        assert!(err_frames.iter().all(|frame| frame.data.get("timings").is_none()));
    }
}

#[test]
fn zero_decode_and_missing_endpoint_responses_omit_timings() {
    for (first_step, first_token, last_token, generated, cached) in [
        // Score-only prefill / token-1 guard termination with prompt_n > 0 must not fabricate prompt_ms = 0.0.
        (Some(1_000_000), None, None, 0, 0),
        (Some(1_000_000), None, None, 0, 17),
        // Missing first_step_ns also lacks both endpoints of prompt_ms.
        (None, Some(11_000_000), Some(11_000_000), 1, 0),
    ] {
        for protocol in [
            Protocol::Chat,
            Protocol::Completions,
            Protocol::Messages,
            Protocol::Responses,
        ] {
            let mut enc = encoder(protocol);
            enc.report_timings(0, request_timings(first_step, first_token, last_token, 0, 0));
            let frames = enc
                .finish(0, Termination::OutputLimit, generated, cached, None)
                .unwrap();
            assert!(enc.complete_response().get("timings").is_none());
            assert!(frames.iter().all(|frame| frame.data.get("timings").is_none()));
        }
    }
}

#[test]
fn zero_decode_and_nonfinite_guards_emit_finite_zero_rates() {
    for (first_token, last_token, generated) in [
        (Some(11_000_000), Some(11_000_000), 1),
        (Some(11_000_000), Some(9_000_000), 2),
    ] {
        let mut enc = encoder(Protocol::Chat);
        enc.report_timings(0, request_timings(Some(1_000_000), first_token, last_token, 0, 0));
        enc.finish(0, Termination::OutputLimit, generated, 17, None).unwrap();
        let timings = enc.complete_response()["timings"].clone();
        assert_eq!(timings["cache_n"], 17);
        assert_eq!(timings["prompt_n"], 0);
        assert_eq!(timings["prompt_per_token_ms"], 0.0);
        assert_eq!(timings["prompt_per_second"], 0.0);
        assert_eq!(timings["predicted_per_token_ms"], 0.0);
        assert_eq!(timings["predicted_per_second"], 0.0);
        assert!(timings.get("draft_n").is_none());
        assert!(timings.get("draft_n_accepted").is_none());
        assert_finite_numbers(&timings);
    }
    assert_eq!(duration_ms(Some(2), Some(1)), 0.0);
    assert_eq!(finite_ratio(1.0, 0.0), 0.0);
    assert_eq!(finite_ratio(f64::NAN, 1.0), 0.0);
    assert_eq!(finite_ratio(f64::INFINITY, 1.0), 0.0);
    assert_eq!(finite_ratio(f64::MAX, f64::MIN_POSITIVE), 0.0);
}

#[test]
fn cancelled_failed_and_unobserved_responses_omit_timings() {
    for protocol in [
        Protocol::Chat,
        Protocol::Completions,
        Protocol::Messages,
        Protocol::Responses,
    ] {
        let mut unobserved = encoder(protocol);
        let frames = unobserved.finish(0, Termination::Eos, 1, 0, None).unwrap();
        assert!(unobserved.complete_response().get("timings").is_none());
        assert!(frames.iter().all(|frame| frame.data.get("timings").is_none()));

        let mut cancelled = encoder(protocol);
        cancelled.report_timings(0, request_timings(Some(1), Some(2), Some(3), 2, 1));
        let frames = cancelled.finish(0, Termination::Cancelled, 1, 0, None).unwrap();
        assert!(cancelled.complete_response().get("timings").is_none());
        assert!(frames.iter().all(|frame| frame.data.get("timings").is_none()));

        let mut failed = encoder(protocol);
        failed.report_timings(0, request_timings(Some(1), Some(2), Some(3), 2, 1));
        let failure = failed.failure(&crate::Error::from("test failure"));
        assert!(failure.data.get("timings").is_none());
        assert!(failure.data["response"].get("timings").is_none());
    }
}

#[test]
fn usage_reports_uncached_partial_and_full_prefix_reuse() {
    for protocol in [
        Protocol::Chat,
        Protocol::Completions,
        Protocol::Messages,
        Protocol::Responses,
    ] {
        for (generated, cached) in [(0, 0), (4, 0), (4, 9), (4, 17)] {
            let mut enc = encoder(protocol);
            let start = enc.start();
            if protocol == Protocol::Messages {
                assert_eq!(start[0].data["message"]["usage"]["input_tokens"], 17);
                assert_eq!(
                    start[0].data["message"]["usage"]["cache_read_input_tokens"],
                    0
                );
            }
            let frames = enc
                .finish(0, Termination::OutputLimit, generated, cached, None)
                .unwrap();
            let response = enc.response();
            let usage = &response["usage"];
            match protocol {
                Protocol::Chat | Protocol::Completions => {
                    // Chat carries a completion breakdown; Completions predates
                    // the field and its wire shape is unchanged.
                    let mut expected = json!({
                        "prompt_tokens":17,"completion_tokens":generated,
                        "total_tokens":17 + generated,
                        "prompt_tokens_details":{"cached_tokens":cached},
                    });
                    if protocol == Protocol::Chat {
                        expected["completion_tokens_details"] = json!({"reasoning_tokens": 0});
                    }
                    assert_eq!(usage, &expected);
                    assert_eq!(frames[frames.len() - 2].data["usage"], *usage);
                    assert_eq!(frames[frames.len() - 2].data["choices"], json!([]));
                    assert!(frames.last().unwrap().done);
                    assert!(
                        frames[..frames.len() - 2]
                            .iter()
                            .all(|f| f.data["usage"].is_null())
                    );
                }
                Protocol::Messages => {
                    assert_eq!(
                        usage,
                        &json!({
                            "input_tokens":17-cached,"output_tokens":generated,
                            "cache_creation_input_tokens":0,"cache_read_input_tokens":cached,
                        })
                    );
                    let delta = frames
                        .iter()
                        .find(|f| f.data["type"] == "message_delta")
                        .unwrap();
                    assert_eq!(delta.data["usage"], *usage);
                }
                Protocol::Responses => {
                    assert_eq!(
                        usage,
                        &json!({
                            "input_tokens":17,"output_tokens":generated,
                            "total_tokens":17 + generated,
                            "input_tokens_details":{"cached_tokens":cached},
                            "output_tokens_details":{"reasoning_tokens":0},
                        })
                    );
                    assert_eq!(frames.last().unwrap().data["response"]["usage"], *usage);
                }
            }
        }
    }
}

#[test]
fn image_usage_is_a_prompt_subset_and_stream_usage_remains_opt_in() {
    for include_usage in [false, true] {
        let mut enc = Encoder::new(
            Protocol::Chat,
            "c".into(),
            "m".into(),
            1,
            1,
            vec![PromptUsage {
                tokens: 17,
                image_tokens: 8,
            }],
            vec![],
            ToolChoice::Auto,
            true,
            include_usage,
            json!({}),
        );
        let mut frames = enc.start();
        frames.extend(enc.apply(0, vec![Event::Content("answer".into())]).unwrap());
        frames.extend(enc.finish(0, Termination::Eos, 4, 9, None).unwrap());
        let expected = json!({"prompt_tokens":17,"completion_tokens":4,"total_tokens":21,
            "prompt_tokens_details":{"cached_tokens":9,"multimodal_tokens":{"image":8}},
            "completion_tokens_details":{"reasoning_tokens":0}});
        assert_eq!(enc.response()["usage"], expected);
        let usage_frames: Vec<_> = frames
            .iter()
            .filter(|f| f.data["usage"].is_object())
            .collect();
        if include_usage {
            assert_eq!(usage_frames.len(), 1);
            assert_eq!(usage_frames[0].data["usage"], expected);
        } else {
            assert!(frames.iter().all(|f| f.data.get("usage").is_none()));
        }
    }
}

#[test]
fn continuous_usage_counts_hidden_and_merged_tokens_without_extra_text_frames() {
    for protocol in [Protocol::Chat, Protocol::Completions] {
        let mut encoder = Encoder::new(protocol, "c".into(), "m".into(), 1, 1,
            vec![PromptUsage { tokens: 17, image_tokens: 0 }], vec![], ToolChoice::Auto,
            true, true, json!({}));
        encoder.set_continuous_usage(true);
        // Three generated byte tokens can decode to one text fragment.
        for _ in 0..3 { encoder.observe_generated_token(0); }
        let frames = encoder.apply(0, vec![Event::Content("€".into())]).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].data["usage"]["completion_tokens"], 3);
        // Structural tokens are counted even when the decoder produces no text.
        encoder.observe_generated_token(0);
        encoder.observe_generated_token(0);
        assert!(encoder.apply(0, vec![]).unwrap().is_empty());
        let terminal = encoder.finish(0, Termination::Eos, 5, 0, None).unwrap();
        for frame in terminal.iter().filter(|frame| frame.data["usage"].is_object()) {
            assert_eq!(frame.data["usage"]["completion_tokens"], 5);
            assert_eq!(frame.data["usage"]["total_tokens"], 22);
        }
        assert_eq!(encoder.response()["usage"]["completion_tokens"], 5);
    }
}

#[test]
fn continuous_usage_sums_choices_without_counting_finished_choices_twice() {
    let mut encoder = Encoder::new(Protocol::Chat, "c".into(), "m".into(), 1, 2,
        vec![PromptUsage { tokens: 17, image_tokens: 0 }], vec![], ToolChoice::Auto,
        true, true, json!({}));
    encoder.set_continuous_usage(true);
    for _ in 0..3 { encoder.observe_generated_token(0); }
    for _ in 0..2 { encoder.observe_generated_token(1); }
    let frames = encoder.apply(1, vec![Event::Content("second".into())]).unwrap();
    assert_eq!(frames[0].data["choices"][0]["index"], 1);
    assert_eq!(frames[0].data["usage"]["completion_tokens"], 5);
    encoder.finish(0, Termination::Eos, 3, 9, None).unwrap();
    encoder.observe_generated_token(1);
    let frames = encoder.apply(1, vec![Event::Content(" choice".into())]).unwrap();
    assert_eq!(frames[0].data["usage"]["completion_tokens"], 6);
    encoder.finish(1, Termination::OutputLimit, 3, 9, None).unwrap();
    assert_eq!(encoder.usage_value()["completion_tokens"], 6);
    assert_eq!(encoder.usage_value()["prompt_tokens"], 17);
}

#[test]
fn continuous_usage_reports_cached_tokens_before_finish() {
    for protocol in [Protocol::Chat, Protocol::Completions] {
        for cached in [0u64, 9] {
            let mut encoder = Encoder::new(
                protocol,
                "c".into(),
                "m".into(),
                1,
                1,
                vec![PromptUsage {
                    tokens: 17,
                    image_tokens: 0,
                }],
                vec![],
                ToolChoice::Auto,
                true,
                true,
                json!({}),
            );
            encoder.set_continuous_usage(true);
            encoder.report_cached_tokens(0, cached);
            let start = encoder.start();
            if protocol == Protocol::Chat {
                assert_eq!(start.len(), 1);
                assert_eq!(
                    start[0].data["usage"]["prompt_tokens_details"]["cached_tokens"],
                    cached
                );
                assert_eq!(start[0].data["usage"]["completion_tokens"], 0);
            }
            encoder.observe_generated_token(0);
            let frames = encoder.apply(0, vec![Event::Content("hi".into())]).unwrap();
            assert_eq!(frames.len(), 1);
            assert_eq!(
                frames[0].data["usage"]["prompt_tokens_details"]["cached_tokens"],
                cached
            );
            assert_eq!(frames[0].data["usage"]["completion_tokens"], 1);
            let terminal = encoder.finish(0, Termination::Eos, 1, cached, None).unwrap();
            let usage_frames: Vec<_> = terminal
                .iter()
                .filter(|frame| frame.data["usage"].is_object())
                .collect();
            assert_eq!(usage_frames.len(), 2);
            for frame in usage_frames {
                assert_eq!(
                    frame.data["usage"]["prompt_tokens_details"]["cached_tokens"],
                    cached
                );
                assert_eq!(frame.data["usage"]["completion_tokens"], 1);
            }
        }
    }
}

#[test]
fn continuous_usage_multi_choice_reports_first_choice_cached_tokens_per_prompt() {
    let mut encoder = Encoder::new(
        Protocol::Completions,
        "c".into(),
        "m".into(),
        1,
        2,
        vec![
            PromptUsage {
                tokens: 10,
                image_tokens: 0,
            },
            PromptUsage {
                tokens: 12,
                image_tokens: 0,
            },
        ],
        vec![],
        ToolChoice::Auto,
        true,
        true,
        json!({}),
    );
    encoder.set_continuous_usage(true);
    for (choice, cached) in [(0, 5), (1, 9), (2, 3), (3, 7)] {
        encoder.report_cached_tokens(choice, cached);
        encoder.observe_generated_token(choice);
    }
    let frames = encoder
        .apply(1, vec![Event::Content("sibling".into())])
        .unwrap();
    assert_eq!(
        frames[0].data["usage"]["prompt_tokens_details"]["cached_tokens"],
        8
    );
    for (choice, cached) in [(0, 5), (1, 9), (2, 3), (3, 7)] {
        let terminal = encoder
            .finish(choice, Termination::OutputLimit, 1, cached, None)
            .unwrap();
        for frame in terminal
            .iter()
            .filter(|frame| frame.data["usage"].is_object())
        {
            assert_eq!(
                frame.data["usage"]["prompt_tokens_details"]["cached_tokens"],
                8
            );
        }
    }
}

#[test]
fn batch_stream_indices_echo_and_totals() {
    let mut encoder = Encoder::new(
        Protocol::Completions,
        "c".into(),
        "m".into(),
        1,
        2,
        vec![
            PromptUsage {
                tokens: 3,
                image_tokens: 0,
            },
            PromptUsage {
                tokens: 4,
                image_tokens: 0,
            },
        ],
        vec![],
        ToolChoice::Auto,
        true,
        true,
        json!({}),
    );
    for i in [3, 0, 2, 1] {
        let frames = encoder
            .apply(i, vec![Event::Content(format!("choice{i}"))])
            .unwrap();
        assert_eq!(frames[0].data["choices"][0]["index"], i);
        let frames = encoder
            .finish(i, Termination::OutputLimit, 2, [1, 3, 2, 4][i], None)
            .unwrap();
        if i == 1 {
            assert!(frames.last().unwrap().done);
            assert_eq!(
                frames[frames.len() - 2].data["usage"],
                encoder.response()["usage"]
            );
        } else {
            assert!(!frames.last().unwrap().done);
        }
    }
    let response = encoder.response();
    assert_eq!(
        response["usage"],
        json!({"prompt_tokens":7,"completion_tokens":8,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":3}})
    );
    for i in 0..4 {
        assert_eq!(response["choices"][i]["text"], format!("choice{i}"));
    }
}
#[test]
fn failures_have_no_success_terminal_and_stops_remain_exact() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        let mut enc = encoder(protocol);
        enc.apply(0, vec![Event::Content("partial".into())])
            .unwrap();
        let frame = enc.failure(&"broken".into());
        assert!(!frame.done);
        if protocol == Protocol::Responses {
            assert_eq!(frame.data["type"], "response.failed");
            assert_eq!(frame.data["response"]["status"], "failed");
        }
    }
    let mut enc = encoder(Protocol::Messages);
    enc.finish(0, Termination::UserStop, 3, 0, Some("世界".into()))
        .unwrap();
    assert_eq!(enc.response()["stop_sequence"], "世界");
    assert_eq!(enc.response()["stop_reason"], "stop_sequence");
}

#[test]
fn stream_errors_preserve_typed_codes_and_protocol_envelopes() {
    use crate::{AdmissionError, Error, ExecutionError};
    for (error, kind, code) in [
        (
            Error::admission(AdmissionError::Capacity, "full"),
            "server_error",
            "capacity_exhausted",
        ),
        (
            Error::admission(AdmissionError::Unavailable, "stopped"),
            "server_error",
            "server_unavailable",
        ),
        (
            Error::admission(AdmissionError::Context, "too long"),
            "invalid_request_error",
            "context_length_exceeded",
        ),
        (
            Error::execution(ExecutionError::Capacity, "slow consumer"),
            "server_error",
            "execution_capacity_exceeded",
        ),
        (
            Error::execution(ExecutionError::State, "unregistered tool"),
            "server_error",
            "server_error",
        ),
    ] {
        for protocol in [
            Protocol::Chat,
            Protocol::Completions,
            Protocol::Responses,
            Protocol::Messages,
        ] {
            let mut enc = encoder(protocol);
            let frame = enc.failure(&error);
            assert!(!frame.done);
            let body = if protocol == Protocol::Responses {
                assert_eq!(frame.event.as_deref(), Some("response.failed"));
                assert_eq!(frame.data["response"]["status"], "failed");
                &frame.data["response"]["error"]
            } else {
                &frame.data["error"]
            };
            assert_eq!(body["message"], error.to_string());
            if protocol == Protocol::Messages {
                assert_eq!(frame.event.as_deref(), Some("error"));
                assert_eq!(
                    body["type"],
                    if kind == "server_error" {
                        "api_error"
                    } else {
                        kind
                    }
                );
                assert!(body.get("code").is_none());
            } else {
                assert_eq!(body["code"], code);
                if protocol != Protocol::Responses {
                    assert_eq!(body["type"], kind);
                    assert_eq!(body.get("param"), Some(&Value::Null));
                }
            }
        }
    }
}

#[test]
fn output_limit_marks_only_the_open_response_item_incomplete() {
    let mut e = encoder(Protocol::Responses);
    let mut frames = e
        .apply(
            0,
            vec![
                Event::Reasoning("think".into()),
                Event::Content("partial".into()),
            ],
        )
        .unwrap();
    frames.extend(e.finish(0, Termination::OutputLimit, 4, 0, None).unwrap());
    let response = e.response();
    assert_eq!(response["status"], "incomplete");
    assert_eq!(response["output"][0]["status"], "completed");
    assert_eq!(response["output"][1]["status"], "incomplete");
    let done: Vec<_> = frames
        .iter()
        .filter(|f| f.data["type"] == "response.output_item.done")
        .map(|f| f.data["item"].clone())
        .collect();
    assert_eq!(json!(done), response["output"]);
}

#[test]
fn chat_history_without_call_ids_retains_template_semantics() {
    let req = request(
        Protocol::Chat,
        json!({"messages":[
            {"role":"user","content":"Find it"},
            {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","content":"found"}
        ]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    let native = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
    assert_eq!(native.len(), 3);
    assert!(native[1]["tool_calls"][0].get("id").is_none());
    assert!(native[2].get("tool_call_id").is_none());
}

#[test]
fn empty_text_messages_preserve_conversation_roles() {
    let req = request(
        Protocol::Chat,
        json!({"messages":[
            {"role":"system","content":""}, {"role":"user","content":""},
            {"role":"assistant","content":null}
        ]}),
    );
    let Input::Conversation(messages) = req.input else {
        panic!()
    };
    assert_eq!(
        template_messages(&messages, ToolChoice::Auto, &[], true).unwrap(),
        vec![
            json!({"role":"system","content":""}),
            json!({"role":"user","content":""}),
            json!({"role":"assistant","content":""})
        ]
    );
}

#[test]
fn generation_logprob_controls_have_endpoint_specific_types_and_limits() {
    for (protocol, base, accepted, rejected) in [
        (Protocol::Chat, json!({"messages":[{"role":"user","content":"x"}]}),
            vec![json!({"logprobs":true,"top_logprobs":20}), json!({"top_logprobs":0})],
            vec![json!({"top_logprobs":1}), json!({"logprobs":1}), json!({"logprobs":true,"top_logprobs":21})]),
        (Protocol::Completions, json!({"prompt":"x"}), vec![json!({"logprobs":0}), json!({"logprobs":20}), json!({"logprobs":1,"echo":true})],
            vec![json!({"logprobs":true}), json!({"logprobs":-1})]),
        (Protocol::Responses, json!({"input":"x"}),
            vec![json!({"top_logprobs":20,"include":["message.output_text.logprobs"]}), json!({"include":["unrelated"]})],
            vec![json!({"top_logprobs":1}), json!({"logprobs":true})]),
        (Protocol::Messages, json!({"messages":[{"role":"user","content":"x"}],"max_tokens":1}), vec![],
            vec![json!({"logprobs":false}), json!({"top_logprobs":0}), json!({"return_tokens_as_token_ids":true})]),
    ] {
        for (fields, valid) in accepted.into_iter().map(|v| (v,true)).chain(rejected.into_iter().map(|v| (v,false))) {
            let mut body = base.clone();
            body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
            assert_eq!(decode(protocol, body.clone(), false).is_ok(), valid, "{protocol:?}: {body}");
        }
    }
    let body = json!({"messages":[{"role":"assistant","content":"Cletus:"}], "max_tokens":1,
        "continue_final_message":true,"add_generation_prompt":false,"logprobs":true,"top_logprobs":20});
    let request = decode(Protocol::Chat, body, false).unwrap().request;
    assert_eq!(request.options.logprobs.unwrap().top,20);
    assert!(request.options.sampling.temperature.is_none());
}

#[test]
fn prompt_logprob_request_types_limits_streaming_and_endpoint_placement() {
    for protocol in [Protocol::Completions, Protocol::Chat] {
        let base = if protocol == Protocol::Completions { json!({"prompt":"x"}) }
            else { json!({"messages":[{"role":"user","content":"x"}]}) };
        for top in [0, 1, 20] {
            let mut body = base.clone(); body["prompt_logprobs"] = json!(top);
            let decoded = super::decode::decode(protocol, body.clone(), false).unwrap();
            assert_eq!(decoded.request.options.prompt_logprobs, Some(top));
            body["stream"] = json!(true);
            assert!(super::decode::decode(protocol, body, false).is_err());
        }
        for bad in [json!(-1), json!(21), json!(true), json!(1.5), json!("1")] {
            let mut body = base.clone(); body["prompt_logprobs"] = bad;
            assert!(super::decode::decode(protocol, body, false).is_err());
        }
    }
    for protocol in [Protocol::Messages, Protocol::Responses] {
        assert!(super::decode::decode(protocol, json!({"prompt_logprobs":0}), false).is_err());
    }
    let decoded = super::decode::decode(Protocol::Completions,
        json!({"prompt":[1,2],"echo":true,"logprobs":2,"max_tokens":0,"stream":true}), false).unwrap();
    assert_eq!(decoded.request.options.prompt_logprobs, Some(2));
    assert_eq!(decoded.request.options.logprobs.unwrap().top, 2);
}

#[test]
fn requested_logprob_ids_require_enablement_and_validate_before_deduplication() {
    for (protocol, base, enable) in [
        (
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"x"}]}),
            json!({"logprobs":true}),
        ),
        (
            Protocol::Completions,
            json!({"prompt":"x"}),
            json!({"logprobs":0}),
        ),
        (
            Protocol::Responses,
            json!({"input":"x"}),
            json!({"include":["message.output_text.logprobs"]}),
        ),
    ] {
        for empty in [Value::Null, json!([])] {
            let mut body = base.clone();
            body["logprob_token_ids"] = empty;
            assert!(decode(protocol, body, false).is_ok());
        }
        let mut body = base.clone();
        body["logprob_token_ids"] = json!([9, 2, 9, 1]);
        assert!(decode(protocol, body.clone(), false).is_err());
        body.as_object_mut()
            .unwrap()
            .extend(enable.as_object().unwrap().clone());
        let options = decode(protocol, body.clone(), false)
            .unwrap()
            .request
            .options
            .logprobs
            .unwrap();
        assert_eq!(options.ids, [9, 2, 1]);
        for count in [1, 20, 21, 127, 128] {
            body["logprob_token_ids"] = json!((0..count).collect::<Vec<_>>());
            assert_eq!(
                decode(protocol, body.clone(), false)
                    .unwrap()
                    .request
                    .options
                    .logprobs
                    .unwrap()
                    .ids
                    .len(),
                count
            );
        }
        for invalid in [
            json!(true),
            json!(1),
            json!([true]),
            json!([1.0]),
            json!([1.5]),
            json!([-1]),
            json!([2147483648u64]),
            json!([u64::MAX]),
            json!(["1"]),
            json!(vec![1; 129]),
        ] {
            body["logprob_token_ids"] = invalid;
            assert!(decode(protocol, body.clone(), false).is_err(), "{body}");
        }
    }
    let echoed = decode(
        Protocol::Completions,
        json!({"prompt":[1,2],"echo":true,"logprobs":20,"logprob_token_ids":[3],"max_tokens":0}),
        false,
    )
    .unwrap();
    assert_eq!(echoed.request.options.prompt_logprobs, Some(20));
    assert_eq!(echoed.request.options.logprobs.unwrap().ids, [3]);
    for ids in [Value::Null, json!([]), json!([1])] {
        assert!(decode(Protocol::Messages,
            json!({"messages":[{"role":"user","content":"x"}],"max_tokens":1,"logprob_token_ids":ids}), false).is_err());
    }
}


#[test]
fn strict_function_tools_decode_and_gate_streaming_and_buffered_output_across_protocols() {
    let compiler = crate::grammar::GrammarCompiler::new(
        &crate::grammar::tests::byte_tokenizer(),
        320,
        &[256, 257],
        &[],
    )
    .unwrap();

    // Decode acceptance and explicit rejections on Chat & Responses
    let chat_ok = decode(
        Protocol::Chat,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                        "additionalProperties": false
                    }
                }
            }]
        }),
        false,
    )
    .unwrap();
    assert!(chat_ok.request.tools[0].strict);

    let resp_ok = decode(
        Protocol::Responses,
        json!({
            "input": "hi",
            "tools": [{
                "type": "function",
                "name": "lookup",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                    "additionalProperties": false
                }
            }]
        }),
        false,
    )
    .unwrap();
    assert!(resp_ok.request.tools[0].strict);

    let msg_ok = decode(
        Protocol::Messages,
        json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "name": "lookup",
                    "strict": true,
                    "input_schema": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                        "additionalProperties": false
                    }
                },
                {
                    "type": "custom",
                    "name": "lookup_custom_client",
                    "strict": true,
                    "input_schema": {
                        "type": "object",
                        "properties": {"n": {"type": "integer", "minimum": 1}},
                        "required": ["n"],
                        "additionalProperties": false
                    }
                }
            ]
        }),
        false,
    )
    .unwrap();
    assert!(msg_ok.request.tools[0].strict);
    assert!(msg_ok.request.tools[1].strict);

    // Exact decimal raw-JSON scanning works for Messages input_schema too.
    let msg_raw = br#"{
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{
            "name": "bounded",
            "strict": true,
            "input_schema": {
                "type": "object",
                "properties": {"x": {"type": "integer", "minimum": 9007199254740993}},
                "required": ["x"],
                "additionalProperties": false
            }
        }]
    }"#;
    let mut msg_bounded = decode(
        Protocol::Messages,
        serde_json::from_slice(msg_raw).unwrap(),
        false,
    )
    .unwrap();
    super::attach_raw_strict_tool_parameters(
        Protocol::Messages,
        msg_raw,
        &mut msg_bounded.request.tools,
    )
    .unwrap();
    assert!(msg_bounded.request.tools[0].raw_parameters.is_some());
    assert!(
        crate::server::request::compile_strict_validators_requiring_raw(
            &compiler,
            &msg_bounded.request
        )
        .is_err(),
        "unrepresentable >2^53 integer bound must be rejected on Messages strict tools"
    );

    // Reject strict:true without parameters/input_schema, non-bool strict, or strict on Responses custom tools
    for (protocol, bad_body) in [
        (
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","strict":true}}]}),
        ),
        (
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","strict":"yes","parameters":{"type":"object"}}}]}),
        ),
        (
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"custom","custom":{"name":"f","strict":true}}]}),
        ),
        (
            Protocol::Responses,
            json!({"input":"hi","tools":[{"type":"function","name":"f","strict":true}]}),
        ),
        (
            Protocol::Responses,
            json!({"input":"hi","tools":[{"type":"custom","name":"f","strict":true}]}),
        ),
        (
            Protocol::Messages,
            json!({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","strict":true}]}),
        ),
        (
            Protocol::Messages,
            json!({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","strict":"yes","input_schema":{"type":"object"}}]}),
        ),
    ] {
        assert!(
            decode(protocol, bad_body.clone(), false).is_err(),
            "expected decode rejection for {protocol:?}: {bad_body}"
        );
    }

    // Encoder strict gating: key-order-independent pass, zero-SSE-leak on invalid or truncated call
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "string", "minLength": 2},
            "b": {"type": "integer", "minimum": 10}
        },
        "required": ["a", "b"],
        "additionalProperties": false
    });
    for protocol in [Protocol::Chat, Protocol::Responses, Protocol::Messages] {
        let make_enc = || {
            let validator = crate::grammar::strict::validate_strict_tool_schema(
                &compiler, "lookup", &schema,
            )
            .unwrap();
            let strict_tools = vec![inference::Tool {
                name: "lookup".into(),
                namespace: None,
                namespace_description: None,
                description: String::new(),
                parameters: schema.clone(),
                raw_parameters: None,
                declared_parameters: true,
                strict: true,
                custom: false,
                grammar: None,
            }];
            let mut enc = Encoder::new(
                protocol,
                "req_strict".into(),
                "model".into(),
                0,
                1,
                vec![PromptUsage::default()],
                strict_tools,
                ToolChoice::Auto,
                true,
                false,
                Value::Null,
            );
            let mut map = std::collections::HashMap::new();
            map.insert("lookup".to_owned(), validator);
            enc.set_strict_validators(map);
            enc
        };

        for invalid in [
            Event::ToolBegin { index: 1, name: "lookup".into(), id: None },
            Event::ToolArguments { index: 1, text: String::new() },
            Event::ToolEnd { index: 1 },
        ] {
            let mut enc = make_enc();
            let _ = enc.start();
            assert!(enc.apply(0, vec![
                Event::ToolBegin { index: 0, name: "lookup".into(), id: None },
                Event::ToolArguments { index: 0, text: r#"{"a":"ok","b":12}"#.into() },
            ]).unwrap().is_empty());
            assert!(enc.apply(0, vec![invalid]).is_err());
        }

        // Argument fragments in generation order remain private until ToolEnd.
        let mut enc = make_enc();
        let _ = enc.start();
        let pre_frames = enc
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_1".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"a":"ok","#.into(),
                    },
                ],
            )
            .unwrap();
        assert!(
            pre_frames.is_empty(),
            "strict tool must not stream partial unvalidated frames: {pre_frames:?}"
        );
        let end_frames = enc
            .apply(
                0,
                vec![
                    Event::ToolArguments {
                        index: 0,
                        text: r#""b":12}"#.into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap();
        assert!(!end_frames.is_empty());
        enc.finish(0, Termination::Eos, 8, 0, None).unwrap();
        if protocol == Protocol::Messages {
            let resp = enc.response();
            assert_eq!(resp["stop_reason"], "tool_use");
            assert_eq!(resp["content"][0]["type"], "tool_use");
            assert_eq!(resp["content"][0]["name"], "lookup");
            assert_eq!(resp["content"][0]["input"], json!({"a": "ok", "b": 12}));
        }

        // Validation must not convert a generated integer through binary64.
        let mut enc = make_enc();
        let _ = enc.start();
        let args = r#"{"a": "ok", "b": 123456789012345678901234567890}"#;
        let held = enc.apply(0, vec![
            Event::ToolBegin { index: 0, name: "lookup".into(), id: None },
            Event::ToolArguments { index: 0, text: args.into() },
        ]).unwrap();
        assert!(held.is_empty());
        let frames = enc.apply(0, vec![Event::ToolEnd { index: 0 }]).unwrap();
        assert!(!frames.is_empty());
        enc.finish(0, Termination::Eos, 8, 0, None).unwrap();

        // 2. Invalid schema value fails at ToolEnd with zero previously leaked tool frames
        let mut enc = make_enc();
        let _ = enc.start();
        let held = enc
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_2".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"a":"ok","b":3}"#.into(),
                    },
                ],
            )
            .unwrap();
        assert!(held.is_empty());
        assert!(enc.apply(0, vec![Event::ToolEnd { index: 0 }]).is_err());

        let mut enc = make_enc();
        let _ = enc.start();
        assert!(enc.apply(0, vec![Event::ToolBegin { index:0, name:"lookup".into(), id:None },
            Event::ToolArguments { index:0, text:r#"{"a":"ok","b":12.0000000000000001}"#.into() }]).unwrap().is_empty());
        assert!(enc.apply(0, vec![Event::ToolEnd { index:0 }]).is_err());

        // 3a. Truncated strict call at Eos fails explicitly without leaking partial frames
        let mut enc = make_enc();
        let _ = enc.start();
        let held = enc
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_3".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"a":"ok""#.into(),
                    },
                ],
            )
            .unwrap();
        assert!(held.is_empty());
        assert!(enc.finish(0, Termination::Eos, 8, 0, None).is_err());

        // 3b. Truncated strict call at OutputLimit under Auto drops the unvalidated call and reports length
        let mut enc = make_enc();
        let _ = enc.start();
        let held = enc
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_4".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"a":"ok""#.into(),
                    },
                ],
            )
            .unwrap();
        assert!(held.is_empty());
        enc.finish(0, Termination::OutputLimit, 8, 0, None).unwrap();
        match protocol {
            Protocol::Chat => {
                assert_eq!(enc.response()["choices"][0]["finish_reason"], "length");
                assert!(enc.response()["choices"][0]["message"]["tool_calls"].is_null());
            }
            Protocol::Responses => {
                assert_eq!(enc.response()["status"], "incomplete");
                assert!(enc.response()["output"].as_array().unwrap().is_empty());
            }
            Protocol::Messages => {
                assert_eq!(enc.response()["stop_reason"], "max_tokens");
                assert!(enc.response()["content"].as_array().unwrap().is_empty());
            }
            Protocol::Completions => unreachable!(),
        }
    }
}

#[test]
fn strict_tool_wires_reach_encoder_only_after_parser_completion() {
    use crate::{
        model::contract::{ToolParser, ToolParserKind},
        output::{
            Input as OutputInput, OutputConfig, OutputPipeline, Piece,
            tagged::{self, OutputStart},
            tml::CONTROL_MARKERS,
        },
    };

    #[derive(Clone, Copy)]
    struct Case {
        name: &'static str,
        kind: ToolParserKind,
        separator: &'static str,
        start: OutputStart,
        controls: &'static [&'static str],
        valid: &'static str,
        invalid: &'static str,
        truncated: &'static str,
    }

    fn pieces(wire: &str, controls: &[(u32, String)]) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut rest = wire;
        while let Some((at, id, marker)) = controls
            .iter()
            .filter_map(|(id, marker)| {
                rest.find(marker)
                    .map(|at| (at, *id, marker.as_str()))
            })
            .min_by_key(|(at, _, _)| *at)
        {
            pieces.push(Piece::Text(rest[..at].into()));
            pieces.push(Piece::Token(id));
            pieces.push(Piece::Text(marker.into()));
            rest = &rest[at + marker.len()..];
        }
        pieces.push(Piece::Text(rest.into()));
        pieces
    }

    fn push_input(
        parser: &mut OutputPipeline,
        encoder: &mut Encoder,
        input: OutputInput<'_>,
        case: &str,
    ) -> crate::Result<usize> {
        let events = parser
            .push(input)
            .unwrap_or_else(|error| panic!("{case} parser rejected valid wire syntax: {error}"));
        let completed = events
            .iter()
            .any(|event| matches!(event, Event::ToolEnd { .. }));
        let frames = encoder.apply(0, events)?;
        assert!(
            completed || frames.is_empty(),
            "{case} strict call streamed before the parser completed it"
        );
        Ok(frames.len())
    }

    fn stream_wire(
        parser: &mut OutputPipeline,
        encoder: &mut Encoder,
        wire: &str,
        controls: &[(u32, String)],
        case: &str,
    ) -> crate::Result<usize> {
        let mut frames = 0;
        for piece in pieces(wire, controls) {
            match piece {
                Piece::Token(id) => {
                    frames += push_input(parser, encoder, OutputInput::Token(id), case)?;
                }
                Piece::Text(text)
                    if controls
                        .iter()
                        .any(|(_, marker)| marker.as_str() == text.as_str()) =>
                {
                    frames +=
                        push_input(parser, encoder, OutputInput::Text(&text), case)?;
                }
                Piece::Text(text) => {
                    for (at, character) in text.char_indices() {
                        frames += push_input(
                            parser,
                            encoder,
                            OutputInput::Text(&text[at..at + character.len_utf8()]),
                            case,
                        )?;
                    }
                }
                Piece::Logprob(_) => unreachable!("strict wire fixtures contain no logprobs"),
            }
        }
        Ok(frames)
    }

    let cases = [
        Case {
            name: "Qwen",
            kind: ToolParserKind::QwenCoder,
            separator: "",
            start: OutputStart::Content,
            controls: &[],
            valid: "<function=lookup><parameter=q>ok</parameter></function>",
            invalid: "<function=lookup><parameter=q>x</parameter></function>",
            truncated: "<function=lookup><parameter=q>ok",
        },
        Case {
            name: "GLM",
            kind: ToolParserKind::GlmArgumentTags,
            separator: "",
            start: OutputStart::Content,
            controls: &[],
            valid: "<tool_call>lookup<arg_key>q</arg_key><arg_value>ok</arg_value></tool_call>",
            invalid: "<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>",
            truncated: "<tool_call>lookup<arg_key>q</arg_key><arg_value>ok",
        },
        Case {
            name: "DSML",
            kind: ToolParserKind::Dsml,
            separator: "",
            start: OutputStart::Content,
            controls: &["｜DSML｜"],
            valid: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"q\" string=\"true\">ok</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
            invalid: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"q\" string=\"true\">x</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
            truncated: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"q\" string=\"true\">ok",
        },
        Case {
            name: "TML",
            kind: ToolParserKind::TmlJson,
            separator: "",
            start: OutputStart::RecipientHeader,
            controls: &CONTROL_MARKERS,
            valid: "lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"ok\"}}<|end_message|>",
            invalid: "lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"x\"}}<|end_message|>",
            truncated: "lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"ok\"}",
        },
    ];
    let schema = json!({
        "type": "object",
        "properties": {"q": {"enum": ["ok"]}},
        "required": ["q"],
        "additionalProperties": false
    });
    let compiler = crate::grammar::GrammarCompiler::new(
        &crate::grammar::tests::byte_tokenizer(),
        320,
        &[256, 257],
        &[],
    )
    .unwrap();

    for case in cases {
        let controls: Vec<_> = case
            .controls
            .iter()
            .enumerate()
            .map(|(index, marker)| (index as u32 + 1, (*marker).to_owned()))
            .collect();
        let make_parser = || {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: case.kind,
                wrapping_newlines: 0,
                tag_separator: case.separator.into(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            OutputPipeline::new(OutputConfig {
                syntax,
                control_tokens: controls.clone(),
                content: tagged::OutputConfig {
                    structured: false,
                    start: case.start,
                    tools: vec![
                        json!({"type":"function","function":{
                            "name":"lookup","strict":true,"parameters":schema
                        }}),
                    ],
                },
            })
        };
        let make_encoder = || {
            let validator = crate::grammar::strict::validate_strict_tool_schema(
                &compiler, "lookup", &schema,
            )
            .unwrap();
            let strict_tools = vec![inference::Tool {
                name: "lookup".into(),
                namespace: None,
                namespace_description: None,
                description: String::new(),
                parameters: schema.clone(),
                raw_parameters: None,
                declared_parameters: true,
                strict: true,
                custom: false,
                grammar: None,
            }];
            let mut encoder = Encoder::new(
                Protocol::Chat,
                format!("strict_{}", case.name),
                "model".into(),
                0,
                1,
                vec![PromptUsage::default()],
                strict_tools,
                ToolChoice::Auto,
                true,
                false,
                Value::Null,
            );
            let mut validators = std::collections::HashMap::new();
            validators.insert("lookup".to_owned(), validator);
            encoder.set_strict_validators(validators);
            encoder
        };

        let mut parser = make_parser();
        let mut encoder = make_encoder();
        let _ = encoder.start();
        let frames =
            stream_wire(&mut parser, &mut encoder, case.valid, &controls, case.name).unwrap();
        assert!(frames > 0, "{} completed call emitted no frames", case.name);
        let tail = parser.finish(Termination::Eos).unwrap();
        assert!(encoder.apply(0, tail).unwrap().is_empty());
        let _ = encoder
            .finish(0, Termination::Eos, 1, 0, None)
            .unwrap();
        let response = encoder.response();
        let arguments = response["choices"][0]["message"]["tool_calls"][0]["function"]
            ["arguments"]
            .as_str()
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            json!({"q":"ok"}),
            "{}",
            case.name
        );

        let mut parser = make_parser();
        let mut encoder = make_encoder();
        let _ = encoder.start();
        assert!(
            stream_wire(
                &mut parser,
                &mut encoder,
                case.invalid,
                &controls,
                case.name
            )
            .is_err(),
            "{} invalid completed call reached the client",
            case.name
        );
        assert!(
            encoder.response()["choices"][0]["message"]["tool_calls"].is_null(),
            "{} invalid call mutated the response",
            case.name
        );

        let mut parser = make_parser();
        let mut encoder = make_encoder();
        let _ = encoder.start();
        assert_eq!(
            stream_wire(
                &mut parser,
                &mut encoder,
                case.truncated,
                &controls,
                case.name
            )
            .unwrap(),
            0,
            "{} truncated call streamed",
            case.name
        );
        let tail = parser.finish(Termination::OutputLimit).unwrap();
        assert!(tail.is_empty(), "{} parser emitted a truncated call", case.name);
        assert!(encoder.apply(0, tail).unwrap().is_empty());
        let _ = encoder
            .finish(0, Termination::OutputLimit, 1, 0, None)
            .unwrap();
        assert!(
            encoder.response()["choices"][0]["message"]["tool_calls"].is_null(),
            "{} truncated call reached the response",
            case.name
        );

        // Strict calls missing only their outer closing tag still fail at EOS.
        if let Some(unclosed_strict) = match case.kind {
            ToolParserKind::QwenCoder => Some("<function=lookup><parameter=q>ok</parameter>"),
            ToolParserKind::GlmArgumentTags => {
                Some("<tool_call>lookup<arg_key>q</arg_key><arg_value>ok</arg_value>")
            }
            _ => None,
        } {
            let mut parser = make_parser();
            let mut encoder = make_encoder();
            let _ = encoder.start();
            assert_eq!(
                stream_wire(
                    &mut parser,
                    &mut encoder,
                    unclosed_strict,
                    &controls,
                    case.name
                )
                .unwrap(),
                0,
                "{} unclosed strict call streamed early",
                case.name
            );
            assert!(
                parser.finish(Termination::Eos).is_err(),
                "{} unclosed strict call unexpectedly succeeded at EOS",
                case.name
            );
        }
    }
}

#[test]
fn unclosed_tagged_tool_calls_at_eos_match_protocol_and_control_semantics() {
    use crate::{
        model::contract::{ToolParser, ToolParserKind},
        output::{Input as OutputInput, OutputConfig, OutputPipeline, tagged},
    };

    struct Case {
        name: &'static str,
        kind: ToolParserKind,
        wrapping_newlines: u32,
        declared_unclosed: &'static str,
        undeclared_unclosed: &'static str,
        two_calls_second_unclosed: &'static str,
    }
    let cases = [
        Case {
            name: "glm",
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            declared_unclosed: "Answer.<tool_call>lookup<arg_key>query</arg_key><arg_value>café</arg_value>",
            undeclared_unclosed: "<tool_call>missing__lookup<arg_key>query</arg_key><arg_value>café</arg_value>",
            two_calls_second_unclosed: "<tool_call>lookup<arg_key>query</arg_key><arg_value>first</arg_value></tool_call><tool_call>lookup<arg_key>query</arg_key><arg_value>second</arg_value>",
        },
        Case {
            name: "qwen",
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 1,
            declared_unclosed: "Answer.\n\n<tool_call>\n<function=lookup>\n<parameter=query>\ncafé\n</parameter>\n",
            undeclared_unclosed: "<tool_call>\n<function=missing__lookup>\n<parameter=query>\ncafé\n</parameter>\n",
            two_calls_second_unclosed: "<tool_call><function=lookup><parameter=query>first</parameter></function></tool_call><tool_call><function=lookup><parameter=query>second</parameter>",
        },
        Case {
            name: "mimo",
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            declared_unclosed: "Answer.<tool_call><function=lookup><parameter=query>café</parameter>",
            undeclared_unclosed: "<tool_call><function=missing__lookup><parameter=query>café</parameter>",
            two_calls_second_unclosed: "<tool_call><function=lookup><parameter=query>first</parameter></function></tool_call><tool_call><function=lookup><parameter=query>second</parameter>",
        },
        Case {
            name: "gemma",
            kind: ToolParserKind::GemmaCall,
            wrapping_newlines: 0,
            declared_unclosed: "Answer.<|tool_call>call:lookup{query:<|\"|>café<|\"|>}",
            undeclared_unclosed: "<|tool_call>call:missing__lookup{query:<|\"|>café<|\"|>}",
            two_calls_second_unclosed: "<|tool_call>call:lookup{query:<|\"|>first<|\"|>}<tool_call|><|tool_call>call:lookup{query:<|\"|>second<|\"|>}",
        },
        Case {
            name: "minimax",
            kind: ToolParserKind::MiniMaxXml,
            wrapping_newlines: 0,
            declared_unclosed: "Answer.]<]minimax[>[<tool_call>]<]minimax[>[<invoke name='lookup'>]<]minimax[>[<query>café]<]minimax[>[</query>",
            undeclared_unclosed: "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name='missing__lookup'>]<]minimax[>[<query>café]<]minimax[>[</query>",
            two_calls_second_unclosed: "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name='lookup'>]<]minimax[>[<query>first]<]minimax[>[</query>]<]minimax[>[</invoke>]<]minimax[>[<invoke name='lookup'>]<]minimax[>[<query>second]<]minimax[>[</query>",
        },
    ];
    let declared_tool = json!({"type":"function","function":{
        "name":"lookup","parameters":{"type":"object","properties":{"query":{"type":"string"}}}
    }});

    for case in cases {
        let make_parser = || {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: case.kind,
                wrapping_newlines: case.wrapping_newlines,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            OutputPipeline::new(OutputConfig {
                syntax,
                control_tokens: vec![],
                content: tagged::OutputConfig {
                    structured: false,
                    start: tagged::OutputStart::Content,
                    tools: vec![declared_tool.clone()],
                },
            })
        };

        for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
            // 1. Auto mode with declared unclosed call at EOS (char-by-char streaming).
            let mut parser = make_parser();
            let mut enc = encoder(protocol);
            let mut frames = enc.start();
            for (at, ch) in case.declared_unclosed.char_indices() {
                let parsed = parser
                    .push(OutputInput::Text(&case.declared_unclosed[at..at + ch.len_utf8()]))
                    .unwrap();
                frames.extend(enc.apply(0, parsed).unwrap());
            }
            let tail = parser.finish(Termination::Eos).unwrap();
            frames.extend(enc.apply(0, tail).unwrap());
            frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
            let response = enc.response();
            let expected = json!({"query":"café"});
            match protocol {
                Protocol::Chat => {
                    assert_eq!(response["choices"][0]["finish_reason"], "tool_calls", "{}", case.name);
                    assert_eq!(response["choices"][0]["message"]["content"], "Answer.", "{}", case.name);
                    let call = &response["choices"][0]["message"]["tool_calls"][0];
                    assert_eq!(call["function"]["name"], "lookup", "{}", case.name);
                    assert_eq!(
                        serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
                        expected
                    );
                    assert!(frames.last().unwrap().done);
                }
                Protocol::Messages => {
                    assert_eq!(response["stop_reason"], "tool_use", "{}", case.name);
                    assert_eq!(response["content"][0]["text"], "Answer.", "{}", case.name);
                    assert_eq!(response["content"][1]["name"], "lookup", "{}", case.name);
                    assert_eq!(response["content"][1]["input"], expected);
                    assert_eq!(frames.last().unwrap().data["type"], "message_stop");
                }
                Protocol::Responses => {
                    assert_eq!(response["status"], "completed", "{}", case.name);
                    assert_eq!(response["output"][0]["content"][0]["text"], "Answer.", "{}", case.name);
                    let call = &response["output"][1];
                    assert_eq!(call["name"], "lookup", "{}", case.name);
                    assert_eq!(
                        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
                        expected
                    );
                    assert_eq!(frames.last().unwrap().data["type"], "response.completed");
                }
                _ => unreachable!(),
            }
            let streamed_arguments: String = frames
                .iter()
                .filter_map(|frame| match protocol {
                    Protocol::Chat => frame.data["choices"][0]["delta"]["tool_calls"][0]
                        ["function"]["arguments"]
                        .as_str(),
                    Protocol::Messages => frame.data["delta"]["partial_json"].as_str(),
                    Protocol::Responses
                        if frame.data["type"] == "response.function_call_arguments.delta" =>
                    {
                        frame.data["delta"].as_str()
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                serde_json::from_str::<Value>(&streamed_arguments).unwrap(),
                expected,
                "{} {protocol:?}",
                case.name
            );

            // 1b. Required tool_choice succeeds on declared unclosed EOS call.
            let mut parser = make_parser();
            let mut req_ok = encoder_with_choice(protocol, ToolChoice::Required);
            let _ = req_ok.start();
            let ev1 = parser.push(OutputInput::Text(case.declared_unclosed)).unwrap();
            req_ok.apply(0, ev1).unwrap();
            let ev2 = parser.finish(Termination::Eos).unwrap();
            req_ok.apply(0, ev2).unwrap();
            req_ok.finish(0, Termination::Eos, 12, 0, None).unwrap();
            match protocol {
                Protocol::Chat => assert_eq!(req_ok.response()["choices"][0]["finish_reason"], "tool_calls"),
                Protocol::Messages => assert_eq!(req_ok.response()["stop_reason"], "tool_use"),
                Protocol::Responses => assert_eq!(req_ok.response()["status"], "completed"),
                _ => unreachable!(),
            }

            // 2. Named tool_choice omits answer text and succeeds on unclosed EOS call.
            let mut parser = make_parser();
            let mut named = encoder_with_choice(protocol, ToolChoice::Named("lookup".into()));
            let _ = named.start();
            let ev1 = parser.push(OutputInput::Text(case.declared_unclosed)).unwrap();
            named.apply(0, ev1).unwrap();
            let ev2 = parser.finish(Termination::Eos).unwrap();
            named.apply(0, ev2).unwrap();
            named.finish(0, Termination::Eos, 12, 0, None).unwrap();
            let named_resp = named.response();
            match protocol {
                Protocol::Chat => {
                    assert!(named_resp["choices"][0]["message"]["content"].is_null(), "{}", case.name);
                    assert_eq!(named_resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
                }
                Protocol::Messages => {
                    assert_eq!(named_resp["content"].as_array().unwrap().len(), 1, "{}", case.name);
                    assert_eq!(named_resp["content"][0]["name"], "lookup");
                }
                Protocol::Responses => {
                    assert_eq!(named_resp["output"].as_array().unwrap().len(), 1, "{}", case.name);
                    assert_eq!(named_resp["output"][0]["name"], "lookup");
                }
                _ => unreachable!(),
            }

            // 3. Auto accepts undeclared unclosed EOS call; Required and Named reject it.
            let mut parser = make_parser();
            let mut events = parser.push(OutputInput::Text(case.undeclared_unclosed)).unwrap();
            events.extend(parser.finish(Termination::Eos).unwrap());
            let mut auto_enc = encoder(protocol);
            auto_enc.apply(0, events.clone()).unwrap();
            auto_enc.finish(0, Termination::Eos, 8, 0, None).unwrap();
            let mut required_enc = encoder_with_choice(protocol, ToolChoice::Required);
            assert!(required_enc.apply(0, events.clone()).is_err(), "{} {protocol:?}", case.name);
            let mut wrong_named = encoder_with_choice(protocol, ToolChoice::Named("lookup".into()));
            assert!(wrong_named.apply(0, events).is_err(), "{} {protocol:?}", case.name);

            // 4. parallel_tool_calls: false keeps call 1 and discards unclosed call 2 at EOS.
            let mut parser = make_parser();
            let mut single = Encoder::new(
                protocol,
                format!("single_{}", case.name),
                "model".into(),
                0,
                1,
                vec![PromptUsage::default()],
                vec![inference::Tool {
                    name: "lookup".into(),
                    namespace: None,
                    namespace_description: None,
                    description: String::new(),
                    parameters: json!({"type":"object","properties":{"query":{"type":"string"}}}),
                    raw_parameters: None,
                    declared_parameters: true,
                    strict: false,
                    custom: false,
                    grammar: None,
                }],
                ToolChoice::Auto,
                false,
                false,
                Value::Null,
            );
            let _ = single.start();
            let ev1 = parser.push(OutputInput::Text(case.two_calls_second_unclosed)).unwrap();
            single.apply(0, ev1).unwrap();
            let ev2 = parser.finish(Termination::Eos).unwrap();
            single.apply(0, ev2).unwrap();
            assert!(single.tool_limit_reached(0), "{} {protocol:?}", case.name);
            single.finish(0, Termination::Eos, 12, 0, None).unwrap();
            let single_resp = single.response();
            match protocol {
                Protocol::Chat => {
                    let calls = single_resp["choices"][0]["message"]["tool_calls"].as_array().unwrap();
                    assert_eq!(calls.len(), 1, "{}", case.name);
                    assert_eq!(calls[0]["function"]["arguments"], r#"{"query":"first"}"#);
                    assert_eq!(single_resp["choices"][0]["finish_reason"], "tool_calls");
                }
                Protocol::Messages => {
                    assert_eq!(single_resp["content"].as_array().unwrap().len(), 1, "{}", case.name);
                    assert_eq!(single_resp["content"][0]["input"], json!({"query":"first"}));
                    assert_eq!(single_resp["stop_reason"], "tool_use");
                }
                Protocol::Responses => {
                    assert_eq!(single_resp["output"].as_array().unwrap().len(), 1, "{}", case.name);
                    assert_eq!(single_resp["output"][0]["arguments"], r#"{"query":"first"}"#);
                    assert_eq!(single_resp["status"], "completed");
                }
                _ => unreachable!(),
            }

            // 5. OutputLimit omits structurally complete unclosed call and reports limit finish reason.
            let mut parser = make_parser();
            let mut limited = encoder(protocol);
            let _ = limited.start();
            let ev1 = parser.push(OutputInput::Text(case.declared_unclosed)).unwrap();
            limited.apply(0, ev1).unwrap();
            let ev2 = parser.finish(Termination::OutputLimit).unwrap();
            assert!(ev2.is_empty(), "{}", case.name);
            limited.apply(0, ev2).unwrap();
            limited.finish(0, Termination::OutputLimit, 12, 0, None).unwrap();
            let limited_resp = limited.response();
            match protocol {
                Protocol::Chat => {
                    assert_eq!(limited_resp["choices"][0]["finish_reason"], "length", "{}", case.name);
                    assert!(limited_resp["choices"][0]["message"]["tool_calls"].is_null());
                }
                Protocol::Messages => {
                    assert_eq!(limited_resp["stop_reason"], "max_tokens", "{}", case.name);
                    assert_eq!(limited_resp["content"].as_array().unwrap().len(), 1);
                }
                Protocol::Responses => {
                    assert_eq!(limited_resp["status"], "incomplete", "{}", case.name);
                    assert_eq!(limited_resp["output"].as_array().unwrap().len(), 1);
                }
                _ => unreachable!(),
            }

            // 6. UserStop omits structurally complete unclosed call and reports stop reason.
            let mut parser = make_parser();
            let mut stopped = encoder(protocol);
            let _ = stopped.start();
            let ev1 = parser.push(OutputInput::Text(case.declared_unclosed)).unwrap();
            stopped.apply(0, ev1).unwrap();
            let ev2 = parser.finish(Termination::UserStop).unwrap();
            assert!(ev2.is_empty(), "{}", case.name);
            stopped.apply(0, ev2).unwrap();
            stopped
                .finish(0, Termination::UserStop, 12, 0, Some("STOP".into()))
                .unwrap();
            let stopped_resp = stopped.response();
            match protocol {
                Protocol::Chat => {
                    assert_eq!(stopped_resp["choices"][0]["finish_reason"], "stop", "{}", case.name);
                    assert!(stopped_resp["choices"][0]["message"]["tool_calls"].is_null());
                }
                Protocol::Messages => {
                    assert_eq!(stopped_resp["stop_reason"], "stop_sequence", "{}", case.name);
                    assert_eq!(stopped_resp["stop_sequence"], "STOP");
                    assert_eq!(stopped_resp["content"].as_array().unwrap().len(), 1);
                }
                Protocol::Responses => {
                    assert_eq!(stopped_resp["status"], "completed", "{}", case.name);
                    assert_eq!(stopped_resp["output"].as_array().unwrap().len(), 1);
                }
                _ => unreachable!(),
            }
        }
    }
}

fn assert_synthesized_protocol_tool_call_id(id: &str) {
    assert_eq!(id.len(), 37, "unexpected synthesized tool-call ID length: {id}");
    assert!(id.len() <= 40, "synthesized tool-call ID exceeds 40 chars: {id}");
    let hex = id
        .strip_prefix("call_")
        .expect("synthesized tool-call ID must start with call_");
    assert_eq!(hex.len(), 32);
    assert!(
        hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "synthesized tool-call ID must be lowercase hex: {id}"
    );
    assert!(
        id.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        "synthesized tool-call ID must satisfy [a-zA-Z0-9_-]+: {id}"
    );
}

#[test]
fn synthesized_tool_call_ids_stay_bounded_across_protocols_modes_and_restarts() {
    use std::collections::HashSet;

    let run_a = "0123456789abcdef";
    let run_b = "fedcba9876543210";

    // Chat Completions: six-digit (100000) and u64::MAX request counters, multi-choice,
    // 12 parallel calls, streaming and buffered parity, and distinct IDs across server restarts.
    let mut chat_all_ids = HashSet::new();
    for (run, seq) in [(run_a, 100_000u64), (run_b, 100_000), (run_a, u64::MAX)] {
        let req_id = format!("chatcmpl-{run}-{seq}");
        let mut enc = Encoder::new(
            Protocol::Chat,
            req_id,
            "model".into(),
            1,
            2,
            vec![PromptUsage {
                tokens: 17,
                image_tokens: 0,
            }],
            tools(),
            ToolChoice::Auto,
            true,
            true,
            json!({}),
        );
        let mut frames = enc.start();
        for choice in 0..2 {
            let mut evs = Vec::new();
            for index in 0..12 {
                evs.push(Event::ToolBegin {
                    index,
                    name: "lookup".into(),
                    id: None,
                });
                evs.push(Event::ToolArguments {
                    index,
                    text: format!(r#"{{"q":"c{choice}_{index}"}}"#),
                });
                evs.push(Event::ToolEnd { index });
            }
            frames.extend(enc.apply(choice, evs).unwrap());
            frames.extend(enc.finish(choice, Termination::Eos, 12, 0, None).unwrap());
        }
        let response = enc.response();
        for choice in 0..2 {
            let streamed_ids: Vec<String> = frames
                .iter()
                .filter(|f| f.data["choices"][0]["index"].as_u64() == Some(choice as u64))
                .filter_map(|f| f.data["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .filter_map(|call| call["id"].as_str().map(str::to_owned))
                .collect();
            assert_eq!(streamed_ids.len(), 12);
            if choice == 0 {
                let buffered_ids: Vec<String> = response["choices"][0]["message"]["tool_calls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|call| call["id"].as_str().unwrap().to_owned())
                    .collect();
                assert_eq!(streamed_ids, buffered_ids);
            }
            for id in streamed_ids {
                assert_synthesized_protocol_tool_call_id(&id);
                assert!(chat_all_ids.insert(id));
            }
        }
    }

    // Responses (function_call and custom_tool_call) and Messages (tool_use) at u64::MAX across restarts.
    for (protocol, prefix, custom) in [
        (Protocol::Responses, "resp", false),
        (Protocol::Responses, "resp", true),
        (Protocol::Messages, "msg", false),
    ] {
        let mut run_ids = HashSet::new();
        for run in [run_a, run_b] {
            let req_id = format!("{prefix}-{run}-{}", u64::MAX);
            let mut declared = tools();
            declared[0].custom = custom;
            let mut enc = Encoder::new(
                protocol,
                req_id,
                "model".into(),
                1,
                1,
                vec![PromptUsage {
                    tokens: 17,
                    image_tokens: 0,
                }],
                declared,
                ToolChoice::Auto,
                true,
                true,
                json!({}),
            );
            let mut frames = enc.start();
            let mut evs = Vec::new();
            for index in 0..12 {
                evs.push(Event::ToolBegin {
                    index,
                    name: "lookup".into(),
                    id: None,
                });
                let args = if custom {
                    format!(r#"{{"input":"payload_{index}"}}"#)
                } else {
                    format!(r#"{{"q":"item_{index}"}}"#)
                };
                evs.push(Event::ToolArguments { index, text: args });
                evs.push(Event::ToolEnd { index });
            }
            frames.extend(enc.apply(0, evs).unwrap());
            frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
            let response = enc.response();

            let (streamed_ids, buffered_ids) = match protocol {
                Protocol::Responses => {
                    let expected_type = if custom {
                        "custom_tool_call"
                    } else {
                        "function_call"
                    };
                    let added_ids: Vec<String> = frames
                        .iter()
                        .filter(|f| f.data["type"] == "response.output_item.added")
                        .map(|f| {
                            assert_eq!(f.data["item"]["type"], expected_type);
                            f.data["item"]["call_id"].as_str().unwrap().to_owned()
                        })
                        .collect();
                    let done_ids: Vec<String> = frames
                        .iter()
                        .filter(|f| f.data["type"] == "response.output_item.done")
                        .map(|f| {
                            assert_eq!(f.data["item"]["type"], expected_type);
                            f.data["item"]["call_id"].as_str().unwrap().to_owned()
                        })
                        .collect();
                    assert_eq!(added_ids, done_ids);
                    let buffered: Vec<String> = response["output"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|item| {
                            assert_eq!(item["type"], expected_type);
                            item["call_id"].as_str().unwrap().to_owned()
                        })
                        .collect();
                    (done_ids, buffered)
                }
                Protocol::Messages => {
                    let streamed: Vec<String> = frames
                        .iter()
                        .filter(|f| f.data["type"] == "content_block_start")
                        .map(|f| {
                            assert_eq!(f.data["content_block"]["type"], "tool_use");
                            f.data["content_block"]["id"].as_str().unwrap().to_owned()
                        })
                        .collect();
                    let buffered: Vec<String> = response["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|block| {
                            assert_eq!(block["type"], "tool_use");
                            block["id"].as_str().unwrap().to_owned()
                        })
                        .collect();
                    (streamed, buffered)
                }
                _ => unreachable!(),
            };

            assert_eq!(streamed_ids.len(), 12);
            assert_eq!(streamed_ids, buffered_ids);
            for id in buffered_ids {
                assert_synthesized_protocol_tool_call_id(&id);
                assert!(run_ids.insert(id));
            }
        }
    }

    // Strict function tools (buffered via pending_strict_calls before re-emission) also synthesize
    // bounded, identical streaming and buffered IDs.
    let compiler = crate::grammar::GrammarCompiler::new(
        &crate::grammar::tests::byte_tokenizer(),
        320,
        &[256, 257],
        &[],
    )
    .unwrap();
    let schema = json!({
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
        "additionalProperties": false
    });
    for (protocol, req_id) in [
        (Protocol::Chat, format!("chatcmpl-{run_a}-100000")),
        (Protocol::Responses, format!("resp-{run_a}-{}", u64::MAX)),
    ] {
        let validator =
            crate::grammar::strict::validate_strict_tool_schema(&compiler, "lookup", &schema)
                .unwrap();
        let strict_tools = vec![inference::Tool {
            name: "lookup".into(),
            namespace: None,
            namespace_description: None,
            description: String::new(),
            parameters: schema.clone(),
            raw_parameters: None,
            declared_parameters: true,
            strict: true,
            custom: false,
            grammar: None,
        }];
        let mut enc = Encoder::new(
            protocol,
            req_id,
            "model".into(),
            1,
            1,
            vec![PromptUsage {
                tokens: 17,
                image_tokens: 0,
            }],
            strict_tools,
            ToolChoice::Auto,
            true,
            false,
            json!({}),
        );
        let mut validators = std::collections::HashMap::new();
        validators.insert("lookup".to_owned(), validator);
        enc.set_strict_validators(validators);
        let mut frames = enc.start();
        frames.extend(
            enc.apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: None,
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"q":"strict"}"#.into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap(),
        );
        frames.extend(enc.finish(0, Termination::Eos, 8, 0, None).unwrap());
        let response = enc.response();
        let (streamed_id, buffered_id) = match protocol {
            Protocol::Chat => (
                frames
                    .iter()
                    .filter_map(|f| f.data["choices"][0]["delta"]["tool_calls"].as_array())
                    .flatten()
                    .find_map(|call| call["id"].as_str().map(str::to_owned))
                    .unwrap(),
                response["choices"][0]["message"]["tool_calls"][0]["id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            ),
            Protocol::Responses => (
                frames
                    .iter()
                    .find(|f| f.data["type"] == "response.output_item.done")
                    .unwrap()
                    .data["item"]["call_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                response["output"][0]["call_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            ),
            _ => unreachable!(),
        };
        assert_eq!(streamed_id, buffered_id);
        assert_synthesized_protocol_tool_call_id(&buffered_id);
    }
}

#[test]
fn synthesized_high_counter_tool_call_ids_round_trip_through_decode_and_template_messages() {
    let cases = [
        (Protocol::Chat, "chatcmpl-0123456789abcdef-100000"),
        (
            Protocol::Responses,
            "resp-0123456789abcdef-18446744073709551615",
        ),
        (
            Protocol::Messages,
            "msg-0123456789abcdef-18446744073709551615",
        ),
    ];

    for (protocol, req_id) in cases {
        let mut enc = Encoder::new(
            protocol,
            req_id.into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage {
                tokens: 17,
                image_tokens: 0,
            }],
            tools(),
            ToolChoice::Auto,
            true,
            false,
            json!({}),
        );
        let _ = enc.start();
        enc.apply(
            0,
            vec![
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: None,
                },
                Event::ToolArguments {
                    index: 0,
                    text: r#"{"q":"first"}"#.into(),
                },
                Event::ToolEnd { index: 0 },
                Event::ToolBegin {
                    index: 1,
                    name: "lookup".into(),
                    id: None,
                },
                Event::ToolArguments {
                    index: 1,
                    text: r#"{"q":"second"}"#.into(),
                },
                Event::ToolEnd { index: 1 },
            ],
        )
        .unwrap();
        enc.finish(0, Termination::Eos, 12, 0, None).unwrap();
        let response = enc.response();

        let (id0, id1, follow_up) = match protocol {
            Protocol::Chat => {
                let message = &response["choices"][0]["message"];
                let calls = message["tool_calls"].as_array().unwrap();
                let id0 = calls[0]["id"].as_str().unwrap().to_owned();
                let id1 = calls[1]["id"].as_str().unwrap().to_owned();
                let body = json!({
                    "messages": [
                        {"role": "user", "content": "Look up both"},
                        message,
                        {"role": "tool", "tool_call_id": id1, "content": "second_result"},
                        {"role": "tool", "tool_call_id": id0, "content": "first_result"}
                    ],
                    "tools": [{"type": "function", "function": {"name": "lookup"}}]
                });
                (id0, id1, body)
            }
            Protocol::Responses => {
                let items = response["output"].as_array().unwrap();
                let id0 = items[0]["call_id"].as_str().unwrap().to_owned();
                let id1 = items[1]["call_id"].as_str().unwrap().to_owned();
                let mut input = vec![json!({"role": "user", "content": "Look up both"})];
                input.extend(items.iter().cloned());
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": id1,
                    "output": "second_result"
                }));
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": id0,
                    "output": "first_result"
                }));
                let body = json!({
                    "input": input,
                    "tools": [{"type": "function", "name": "lookup"}]
                });
                (id0, id1, body)
            }
            Protocol::Messages => {
                let blocks = response["content"].as_array().unwrap();
                let id0 = blocks[0]["id"].as_str().unwrap().to_owned();
                let id1 = blocks[1]["id"].as_str().unwrap().to_owned();
                let body = json!({
                    "messages": [
                        {"role": "user", "content": "Look up both"},
                        {"role": "assistant", "content": blocks},
                        {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": id1, "content": "second_result"},
                            {"type": "tool_result", "tool_use_id": id0, "content": "first_result"}
                        ]}
                    ],
                    "tools": [{"name": "lookup"}],
                    "max_tokens": 64
                });
                (id0, id1, body)
            }
            _ => unreachable!(),
        };

        assert_synthesized_protocol_tool_call_id(&id0);
        assert_synthesized_protocol_tool_call_id(&id1);
        assert_ne!(id0, id1);

        let decoded = decode(protocol, follow_up, false).unwrap().request;
        let Input::Conversation(messages) = decoded.input else {
            panic!("expected conversation input");
        };
        let rendered = template_messages(&messages, ToolChoice::Auto, &[], true).unwrap();
        assert_eq!(rendered.len(), 4);
        let rendered_calls = rendered[1]["tool_calls"].as_array().unwrap();
        assert_eq!(rendered_calls[0]["id"], id0);
        assert_eq!(rendered_calls[1]["id"], id1);
        // Reversed tool results are reordered to match the emitted synthesized call order.
        assert_eq!(rendered[2]["role"], "tool");
        assert_eq!(rendered[2]["tool_call_id"], id0);
        assert_eq!(rendered[2]["content"], "first_result");
        assert_eq!(rendered[3]["role"], "tool");
        assert_eq!(rendered[3]["tool_call_id"], id1);
        assert_eq!(rendered[3]["content"], "second_result");
    }
}

#[test]
fn responses_tools_echo_and_round_trip_standalone_custom_and_namespaces() {
    let schema = json!({
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
        "additionalProperties": false
    });
    let declared_tools = json!([
        {
            "type": "function",
            "name": "search",
            "description": "Search docs",
            "parameters": schema,
            "strict": true
        },
        {
            "type": "function",
            "name": "ping"
        },
        {
            "type": "custom",
            "name": "notes",
            "description": "Freeform note"
        },
        {
            "type": "custom",
            "name": "patch",
            "description": "Apply patch",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /ok/"}
        },
        {
            "type": "namespace",
            "name": "db",
            "description": "Database helpers",
            "tools": [
                {
                    "type": "function",
                    "name": "query",
                    "description": "Run SQL",
                    "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}},
                    "strict": false
                },
                {
                    "type": "custom",
                    "name": "raw",
                    "description": "Raw SQL"
                },
                {
                    "type": "custom",
                    "name": "regex_sql",
                    "description": "Matched SQL",
                    "format": {"type": "grammar", "syntax": "regex", "definition": "SELECT [a-z]+"}
                }
            ]
        },
        {
            "type": "namespace",
            "name": "empty_desc",
            "description": "",
            "tools": [
                {"type": "function", "name": "noop", "description": "No-op"}
            ]
        },
        {
            "type": "namespace",
            "name": "omitted_desc",
            "tools": [
                {"type": "function", "name": "stat", "description": "Stat"}
            ]
        }
    ]);
    let expected_echoed = json!([
        {
            "type": "function",
            "name": "search",
            "description": "Search docs",
            "parameters": schema,
            "strict": true
        },
        {
            "type": "function",
            "name": "ping",
            "parameters": null,
            "strict": false
        },
        {
            "type": "custom",
            "name": "notes",
            "description": "Freeform note",
            "format": {"type": "text"}
        },
        {
            "type": "custom",
            "name": "patch",
            "description": "Apply patch",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /ok/"}
        },
        {
            "type": "namespace",
            "name": "db",
            "description": "Database helpers",
            "tools": [
                {
                    "type": "function",
                    "name": "query",
                    "description": "Run SQL",
                    "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}},
                    "strict": false
                },
                {
                    "type": "custom",
                    "name": "raw",
                    "description": "Raw SQL",
                    "format": {"type": "text"}
                },
                {
                    "type": "custom",
                    "name": "regex_sql",
                    "description": "Matched SQL",
                    "format": {"type": "grammar", "syntax": "regex", "definition": "SELECT [a-z]+"}
                }
            ]
        },
        {
            "type": "namespace",
            "name": "empty_desc",
            "description": "",
            "tools": [
                {"type": "function", "name": "noop", "description": "No-op", "parameters": null, "strict": false}
            ]
        },
        {
            "type": "namespace",
            "name": "omitted_desc",
            "description": "",
            "tools": [
                {"type": "function", "name": "stat", "description": "Stat", "parameters": null, "strict": false}
            ]
        }
    ]);

    for (choice, expected_choice) in [
        (json!("auto"), json!("auto")),
        (json!("none"), json!("none")),
        (json!("required"), json!("required")),
        (
            json!({"type": "function", "name": "search"}),
            json!({"type": "function", "name": "search"}),
        ),
        (
            json!({"type": "custom", "name": "patch"}),
            json!({"type": "custom", "name": "patch"}),
        ),
        (
            json!({"type": "function", "name": "db__query"}),
            json!({"type": "function", "name": "db__query"}),
        ),
    ] {
        let decoded = decode(
            Protocol::Responses,
            json!({"input": "Hello", "tools": declared_tools, "tool_choice": choice}),
            false,
        )
        .unwrap();
        let mut enc = Encoder::new(
            Protocol::Responses,
            "resp_rt".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage {
                tokens: 5,
                image_tokens: 0,
            }],
            decoded.request.tools.clone(),
            decoded.request.tool_choice.clone(),
            decoded.request.parallel_tool_calls,
            false,
            json!({}),
        );
        let started = enc.start();
        assert_eq!(started[0].data["response"]["tools"], expected_echoed);
        assert_eq!(started[1].data["response"]["tools"], expected_echoed);
        assert_eq!(enc.response()["tools"], expected_echoed);
        assert_eq!(enc.response()["tool_choice"], expected_choice);

        // Round-trip: decode(encode(decode(x))) == decode(x)
        let round_tripped = decode(
            Protocol::Responses,
            json!({
                "input": "Hello",
                "tools": enc.response()["tools"],
                "tool_choice": enc.response()["tool_choice"]
            }),
            false,
        )
        .unwrap();
        assert_eq!(round_tripped.request, decoded.request);
    }

    // Verify template_inputs preserves namespace description ordering before grammar instructions
    // and adds no spurious leading newline for omitted or empty namespace descriptions.
    let decoded = decode(
        Protocol::Responses,
        json!({"input": "Hello", "tools": declared_tools}),
        false,
    )
    .unwrap();
    let round_tripped = {
        let enc = Encoder::new(
            Protocol::Responses,
            "resp_tpl".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage::default()],
            decoded.request.tools.clone(),
            ToolChoice::Auto,
            true,
            false,
            json!({}),
        );
        decode(
            Protocol::Responses,
            json!({"input": "Hello", "tools": enc.response()["tools"]}),
            false,
        )
        .unwrap()
    };
    let frontend = {
        use crate::frontend::{Asset, Frontend, FrontendAssets, FrontendSettings, TokenizerSettings};
        use sha2::{Digest, Sha256};
        let vocabulary: tokenizers::models::bpe::Vocab = [("a".into(), 0u32), ("b".into(), 1u32)]
            .into_iter()
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocabulary, vec![])
                .build()
                .unwrap(),
        );
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
            .unwrap();
        let eos = tokenizer.token_to_id("<eos>").unwrap();
        let bytes = tokenizer.to_string(false).unwrap();
        let template = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}";
        let path = std::env::temp_dir().join(format!(
            "flare-protocol-tools-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        let template_path = path.with_extension("jinja");
        std::fs::write(&path, &bytes).unwrap();
        std::fs::write(&template_path, template).unwrap();
        let settings: FrontendSettings =
            serde_json::from_value(json!({"tokenizer": {}, "eos_token_ids": [eos]})).unwrap();
        let loaded = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: path.clone(),
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
                },
                tokens: TokenizerSettings::default(),
                chat_template: Some(Asset {
                    path: template_path.clone(),
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(template.as_bytes())),
                }),
            },
            Default::default(),
            &settings,
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(template_path).unwrap();
        loaded
    };
    let (m1, r1, o1) =
        crate::server::request::template_inputs(&frontend, &decoded.request, 0).unwrap();
    let (m2, r2, o2) =
        crate::server::request::template_inputs(&frontend, &round_tripped.request, 0).unwrap();
    assert_eq!((&m1, &r1, &o1), (&m2, &r2, &o2));
    let lowered_tools = o1["tools"].as_array().unwrap();
    let by_name = |name: &str| {
        lowered_tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .unwrap()["function"]["description"]
            .as_str()
            .unwrap()
    };
    assert_eq!(by_name("db__query"), "Database helpers\nRun SQL");
    assert_eq!(by_name("db__raw"), "Database helpers\nRaw SQL");
    assert!(by_name("db__regex_sql").starts_with(
        "Database helpers\nMatched SQL\nPut the complete tool input in the input string. It must match this regex grammar exactly:\nSELECT [a-z]+"
    ));
    assert_eq!(by_name("empty_desc__noop"), "No-op");
    assert_eq!(by_name("omitted_desc__stat"), "Stat");

    // Empty namespace wrapper produces no callable tools and echoes [].
    let empty_ns = decode(
        Protocol::Responses,
        json!({"input": "Hello", "tools": [{"type": "namespace", "name": "empty", "description": "Unused", "tools": []}]}),
        false,
    )
    .unwrap();
    assert!(empty_ns.request.tools.is_empty());
    let enc = Encoder::new(
        Protocol::Responses,
        "resp_empty_ns".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage::default()],
        empty_ns.request.tools,
        ToolChoice::Auto,
        true,
        false,
        json!({}),
    );
    assert_eq!(enc.response()["tools"], json!([]));

    // Duplicate namespace names in one request are rejected.
    for dup_tools in [
        json!([
            {"type": "namespace", "name": "db", "description": "First", "tools": [{"type": "function", "name": "a"}]},
            {"type": "namespace", "name": "db", "description": "Second", "tools": [{"type": "function", "name": "b"}]}
        ]),
        json!([
            {"type": "namespace", "name": "db", "tools": []},
            {"type": "namespace", "name": "db", "tools": [{"type": "function", "name": "a"}]}
        ]),
    ] {
        let err = decode(
            Protocol::Responses,
            json!({"input": "Hello", "tools": dup_tools}),
            false,
        )
        .err()
        .unwrap();
        assert!(
            err.to_string().contains("duplicate tool namespace"),
            "{err}"
        );
    }
}

#[test]
fn responses_text_format_validation_echo_and_grammar_exclusion() {
    use crate::server::inference::Constraint;

    // Default when text or text.format is omitted or null: Decoded leaves text_format as None
    // and Encoder materializes {"type": "text"}. Explicit {"type": "text"} is preserved as Some.
    for (body, expected_decoded) in [
        (json!({"input": "Hello"}), None),
        (json!({"input": "Hello", "text": null}), None),
        (json!({"input": "Hello", "text": {}}), None),
        (json!({"input": "Hello", "text": {"format": null}}), None),
        (
            json!({"input": "Hello", "text": {"format": {"type": "text"}}}),
            Some(json!({"type": "text"})),
        ),
    ] {
        let decoded = decode(Protocol::Responses, body, false).unwrap();
        assert_eq!(decoded.text_format, expected_decoded);
        assert_eq!(decoded.request.options.constraint, None);
        let mut enc = encoder(Protocol::Responses);
        enc.set_text_format(decoded.text_format);
        assert_eq!(enc.response()["text"]["format"], json!({"type": "text"}));
    }

    // json_object echoes {"type": "json_object"} and sets Constraint::JsonObject.
    let json_obj = decode(
        Protocol::Responses,
        json!({"input": "Hello", "text": {"format": {"type": "json_object"}}}),
        false,
    )
    .unwrap();
    assert_eq!(json_obj.text_format, Some(json!({"type": "json_object"})));
    assert_eq!(json_obj.request.options.constraint, Some(Constraint::JsonObject));

    // json_schema echoes validated schema + optional metadata, omitting null/absent/extra fields.
    let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
    let full = decode(
        Protocol::Responses,
        json!({
            "input": "Hello",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "reply",
                    "description": "Reply payload",
                    "strict": true,
                    "schema": schema,
                    "extra_ignored": 42
                }
            }
        }),
        false,
    )
    .unwrap();
    let expected_full = json!({
        "type": "json_schema",
        "name": "reply",
        "description": "Reply payload",
        "strict": true,
        "schema": schema
    });
    assert_eq!(full.text_format, Some(expected_full.clone()));
    assert_eq!(
        full.request.options.constraint,
        Some(Constraint::Json(schema.clone()))
    );

    let minimal_and_nulls = decode(
        Protocol::Responses,
        json!({
            "input": "Hello",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": null,
                    "description": null,
                    "strict": null,
                    "schema": schema
                }
            }
        }),
        false,
    )
    .unwrap();
    assert_eq!(
        minimal_and_nulls.text_format,
        Some(json!({"type": "json_schema", "schema": schema}))
    );

    // Boolean schemas match helios/src/grammar.rs and preserve strict: false.
    for bool_schema in [true, false] {
        let decoded = decode(
            Protocol::Responses,
            json!({
                "input": "Hello",
                "text": {"format": {"type": "json_schema", "schema": bool_schema, "strict": false}}
            }),
            false,
        )
        .unwrap();
        assert_eq!(
            decoded.text_format,
            Some(json!({"type": "json_schema", "schema": bool_schema, "strict": false}))
        );
        assert_eq!(
            decoded.request.options.constraint,
            Some(Constraint::Json(json!(bool_schema)))
        );
    }

    // Encoder echoes configured text_format in response() and all SSE lifecycle events.
    let mut enc = encoder(Protocol::Responses);
    enc.set_text_format(full.text_format.clone());
    let started = enc.start();
    assert_eq!(started[0].data["response"]["text"]["format"], expected_full);
    assert_eq!(started[1].data["response"]["text"]["format"], expected_full);
    assert_eq!(enc.response()["text"]["format"], expected_full);
    let failed = enc.failure(&"boom".into());
    assert_eq!(failed.data["response"]["text"]["format"], expected_full);

    // Invalid text and text.format shapes are rejected with clear errors.
    for (body, expected_error) in [
        (json!({"input": "x", "text": "bad"}), "text must be a JSON object"),
        (json!({"input": "x", "text": 1}), "text must be a JSON object"),
        (json!({"input": "x", "text": []}), "text must be a JSON object"),
        (json!({"input": "x", "text": {"format": "text"}}), "text.format must be a JSON object"),
        (json!({"input": "x", "text": {"format": []}}), "text.format must be a JSON object"),
        (json!({"input": "x", "text": {"format": {"type": "xml"}}}), "unsupported output format"),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema"}}}),
            "text.format.schema must be a JSON object or boolean",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": null}}}),
            "text.format.schema must be a JSON object or boolean",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": 7}}}),
            "text.format.schema must be a JSON object or boolean",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": "obj"}}}),
            "text.format.schema must be a JSON object or boolean",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": []}}}),
            "text.format.schema must be a JSON object or boolean",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": {}, "name": 3}}}),
            "name must be a string",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": {}, "description": true}}}),
            "description must be a string",
        ),
        (
            json!({"input": "x", "text": {"format": {"type": "json_schema", "schema": {}, "strict": "true"}}}),
            "strict must be boolean",
        ),
    ] {
        let err = decode(Protocol::Responses, body.clone(), false).err().unwrap();
        assert!(
            err.to_string().contains(expected_error),
            "body={body} err={err}"
        );
    }

    // grammar succeeds with omitted/null text.format (echoing {"type": "text"}) and rejects explicit text.format.
    for body in [
        json!({"input": "x", "grammar": "start: /ok/"}),
        json!({"input": "x", "grammar": "start: /ok/", "text": null}),
        json!({"input": "x", "grammar": "start: /ok/", "text": {}}),
        json!({"input": "x", "grammar": "start: /ok/", "text": {"format": null}}),
    ] {
        let decoded = decode(Protocol::Responses, body, false).unwrap();
        assert_eq!(decoded.text_format, None);
        assert_eq!(
            decoded.request.options.constraint,
            Some(Constraint::Lark("start: /ok/".into()))
        );
    }
    for format in [
        json!({"type": "text"}),
        json!({"type": "json_object"}),
        json!({"type": "json_schema", "schema": {"type": "object"}}),
    ] {
        let err = decode(
            Protocol::Responses,
            json!({"input": "x", "grammar": "start: /ok/", "text": {"format": format}}),
            false,
        )
        .err()
        .unwrap();
        assert!(
            err.to_string().contains("mutually exclusive"),
            "{err}"
        );
    }
}

#[test]
fn responses_tool_outputs_decode_is_error_and_match_chat_and_messages() {
    let image_url = "data:image/png;base64,AA==";
    for kind in ["function_call_output", "custom_tool_call_output"] {
        // Explicit true, false, null, and omitted.
        for (flag_value, expected) in [
            (Some(json!(true)), true),
            (Some(json!(false)), false),
            (Some(Value::Null), false),
            (None, false),
        ] {
            let mut item = json!({
                "type": kind,
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "timeout"},
                    {"type": "input_image", "image_url": image_url}
                ]
            });
            if let Some(value) = flag_value {
                item["is_error"] = value;
            }
            let decoded = decode(
                Protocol::Responses,
                json!({
                    "input": [
                        {"role": "user", "content": "Go"},
                        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                        item
                    ]
                }),
                false,
            )
            .unwrap();
            let Input::Conversation(messages) = &decoded.request.input else {
                panic!()
            };
            assert_eq!(
                messages[2].parts,
                vec![Part::ToolResult {
                    id: Some("call_1".into()),
                    name: None,
                    content: vec![
                        Part::Text("timeout".into()),
                        Part::Image(image_url.into()),
                    ],
                    is_error: expected,
                }]
            );

            // Parity with Chat Completions and Anthropic Messages.
            let chat = request(
                Protocol::Chat,
                json!({
                    "messages": [
                        {"role": "user", "content": "Go"},
                        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
                        {
                            "role": "tool",
                            "tool_call_id": "call_1",
                            "is_error": expected,
                            "content": [
                                {"type": "text", "text": "timeout"},
                                {"type": "image_url", "image_url": {"url": image_url}}
                            ]
                        }
                    ]
                }),
            );
            let anthropic = request(
                Protocol::Messages,
                json!({
                    "max_tokens": 8,
                    "messages": [
                        {"role": "user", "content": "Go"},
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "lookup", "input": "{}"}]},
                        {
                            "role": "user",
                            "content": [{
                                "type": "tool_result",
                                "tool_use_id": "call_1",
                                "is_error": expected,
                                "content": [
                                    {"type": "text", "text": "timeout"},
                                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
                                ]
                            }]
                        }
                    ]
                }),
            );
            let Input::Conversation(chat_msgs) = &chat.input else { panic!() };
            let Input::Conversation(anth_msgs) = &anthropic.input else { panic!() };
            for failure_text in [false, true] {
                let resp_lowered =
                    template_messages(messages, ToolChoice::Auto, &[], failure_text).unwrap();
                let chat_lowered =
                    template_messages(chat_msgs, ToolChoice::Auto, &[], failure_text).unwrap();
                let anth_lowered =
                    template_messages(anth_msgs, ToolChoice::Auto, &[], failure_text).unwrap();
                assert_eq!(resp_lowered, chat_lowered, "{kind} failure_text={failure_text}");
                assert_eq!(resp_lowered, anth_lowered, "{kind} failure_text={failure_text}");
                assert_eq!(resp_lowered[2]["is_error"], expected);
                if expected && failure_text {
                    assert_eq!(resp_lowered[2]["content"][0]["text"], "Tool execution failed:");
                    assert_eq!(resp_lowered[2]["content"][1]["text"], "timeout");
                    assert_eq!(resp_lowered[2]["content"][2]["image_url"]["url"], image_url);
                } else {
                    assert_eq!(resp_lowered[2]["content"][0]["text"], "timeout");
                    assert_eq!(resp_lowered[2]["content"][1]["image_url"]["url"], image_url);
                }
            }
        }

        // Non-boolean is_error is rejected.
        for bad in [json!("true"), json!(1), json!([]), json!({})] {
            let err = decode(
                Protocol::Responses,
                json!({
                    "input": [{"type": kind, "call_id": "call_1", "output": "err", "is_error": bad}]
                }),
                false,
            )
            .err()
            .unwrap();
            assert!(
                err.to_string().contains("is_error must be boolean"),
                "{kind} {bad}: {err}"
            );
        }
    }
}

#[test]
fn an_announced_call_is_omitted_when_the_response_truncates() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            for fragment in [Some(r#"{"query":"par"#), None] {
                let mut encoder = encoder(protocol);
                let _ = encoder.start();
                let opening = encoder
                    .apply(
                        0,
                        vec![Event::ToolBegin {
                            index: 0,
                            name: "lookup".into(),
                            id: Some("call_1".into()),
                        }],
                    )
                    .unwrap();
                assert_eq!(opening.len(), 1, "{protocol:?} opens a call with one frame");
                match protocol {
                    Protocol::Chat => assert_eq!(
                        opening[0].data["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
                        "lookup"
                    ),
                    Protocol::Messages => {
                        assert_eq!(opening[0].event.as_deref(), Some("content_block_start"));
                        assert_eq!(opening[0].data["content_block"]["input"], json!({}));
                    }
                    Protocol::Responses => {
                        assert_eq!(
                            opening[0].event.as_deref(),
                            Some("response.output_item.added")
                        );
                        assert_eq!(opening[0].data["item"]["arguments"], "");
                    }
                    _ => unreachable!(),
                }
                if let Some(text) = fragment {
                    let fragments = encoder
                        .apply(
                            0,
                            vec![Event::ToolArguments {
                                index: 0,
                                text: text.into(),
                            }],
                        )
                        .unwrap();
                    assert_eq!(
                        fragments.len(),
                        1,
                        "{protocol:?} publishes one fragment frame"
                    );
                }
                let finished = encoder.finish(0, cause, 4, 0, None).unwrap();
                assert!(!finished.is_empty(), "{protocol:?} reports its finish");
                match protocol {
                    Protocol::Chat => {}
                    Protocol::Messages => assert!(
                        finished
                            .iter()
                            .any(|frame| frame.event.as_deref() == Some("content_block_stop")),
                        "{cause:?} left the announced block open"
                    ),
                    Protocol::Responses => assert!(
                        finished.iter().any(
                            |frame| frame.event.as_deref() == Some("response.output_item.done")
                        ),
                        "{cause:?} left the announced item open"
                    ),
                    _ => unreachable!(),
                }
                let response = encoder.response();
                match protocol {
                    Protocol::Chat => {
                        assert!(
                            response["choices"][0]["message"]
                                .get("tool_calls")
                                .is_none(),
                            "{cause:?}"
                        );
                        let reason = if cause == Termination::OutputLimit {
                            "length"
                        } else {
                            "stop"
                        };
                        assert_eq!(response["choices"][0]["finish_reason"], reason, "{cause:?}");
                    }
                    Protocol::Messages => {
                        assert!(
                            response["content"].as_array().unwrap().is_empty(),
                            "{cause:?}"
                        );
                        if cause == Termination::OutputLimit {
                            assert_eq!(response["stop_reason"], "max_tokens");
                        }
                    }
                    Protocol::Responses => {
                        assert!(
                            response["output"].as_array().unwrap().is_empty(),
                            "{cause:?}"
                        );
                        if cause == Termination::OutputLimit {
                            assert_eq!(response["status"], "incomplete");
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

#[test]
fn a_truncated_second_call_keeps_the_completed_first_call() {
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
        ] {
            let mut encoder = encoder(protocol);
            let _ = encoder.start();
            encoder
                .apply(
                    0,
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "lookup".into(),
                            id: Some("call_1".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: r#"{"query":"one"}"#.into(),
                        },
                        Event::ToolEnd { index: 0 },
                        Event::ToolBegin {
                            index: 1,
                            name: "lookup".into(),
                            id: Some("call_2".into()),
                        },
                        Event::ToolArguments {
                            index: 1,
                            text: r#"{"query":"tw"#.into(),
                        },
                    ],
                )
                .unwrap();
            encoder.finish(0, cause, 4, 0, None).unwrap();
            let response = encoder.response();
            match protocol {
                Protocol::Chat => {
                    let calls = response["choices"][0]["message"]["tool_calls"]
                        .as_array()
                        .unwrap();
                    assert_eq!(calls.len(), 1, "{cause:?}");
                    assert_eq!(calls[0]["function"]["arguments"], r#"{"query":"one"}"#);
                    let reason = match cause {
                        Termination::OutputLimit => "length",
                        Termination::UserStop => "stop",
                        _ => "tool_calls",
                    };
                    assert_eq!(response["choices"][0]["finish_reason"], reason, "{cause:?}");
                }
                Protocol::Messages => {
                    let content = response["content"].as_array().unwrap();
                    assert_eq!(content.len(), 1, "{cause:?}");
                    assert_eq!(content[0]["type"], "tool_use");
                    assert_eq!(content[0]["input"], json!({"query": "one"}));
                }
                Protocol::Responses => {
                    let output = response["output"].as_array().unwrap();
                    assert_eq!(output.len(), 1, "{cause:?}");
                    assert_eq!(output[0]["type"], "function_call");
                    assert_eq!(output[0]["arguments"], r#"{"query":"one"}"#);
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn dsml_arguments_reach_the_chat_wire_while_the_call_is_open() {
    use crate::{
        model::contract::{ToolParser, ToolParserKind},
        output::{
            Input as OutputInput, OutputConfig, OutputPipeline,
            tagged::{self, OutputStart},
        },
    };
    let mut syntax = crate::model::testing::metadata().frontend;
    syntax.reasoning = None;
    syntax.tools = Some(ToolParser {
        kind: ToolParserKind::Dsml,
        wrapping_newlines: 0,
        tag_separator: String::new(),
        open: String::new(),
        close: String::new(),
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    let mut parser = OutputPipeline::new(OutputConfig {
        syntax,
        control_tokens: vec![],
        content: tagged::OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"type":"function","function":{"name":"lookup"}})],
        },
    });
    let mut encoder = encoder(Protocol::Chat);
    let _ = encoder.start();
    let wire = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"q\" string=\"true\">ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
    let envelope_close = wire.find("</｜DSML｜invoke>").unwrap();
    let mut fragments = String::new();
    let mut arguments_before_close = 0;
    let mut named = false;
    for (at, character) in wire.char_indices() {
        let piece = &wire[at..at + character.len_utf8()];
        for frame in encoder.apply(0, parser.push(OutputInput::Text(piece)).unwrap()).unwrap() {
            for call in frame.data["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
            {
                if call["function"]["name"].as_str() == Some("lookup") {
                    named = true;
                }
                if let Some(arguments) = call["function"]["arguments"].as_str()
                    && !arguments.is_empty()
                {
                    fragments.push_str(arguments);
                    if at < envelope_close {
                        arguments_before_close += 1;
                    }
                }
            }
        }
    }
    let tail = parser.finish(Termination::Eos).unwrap();
    encoder.apply(0, tail).unwrap();
    encoder.finish(0, Termination::Eos, 8, 0, None).unwrap();
    assert!(named, "the call name never reached the wire");
    assert!(
        arguments_before_close > 2,
        "only {arguments_before_close} argument frames arrived before the envelope closed"
    );
    let expected = r#"{"q": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}"#;
    assert_eq!(fragments, expected);
    let stored = encoder.response()["choices"][0]["message"]["tool_calls"][0]["function"]
        ["arguments"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(stored, expected);
}

#[test]
fn a_truncated_custom_call_closes_incomplete_without_failing_the_request() {
    for cause in [
        Termination::OutputLimit,
        Termination::UserStop,
        Termination::Cancelled,
        Termination::ExecutionError,
    ] {
        // The first partial parses but fails the grammar; the second does not
        // parse at all.
        for partial in [r#"{"input":"nope"}"#, r#"{"input":"#] {
            let mut encoder = custom_tool_encoder(ToolChoice::Auto);
            let _ = encoder.start();
            let opening = encoder
                .apply(
                    0,
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "lookup".into(),
                            id: Some("call_1".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: partial.into(),
                        },
                    ],
                )
                .unwrap();
            assert_eq!(opening.len(), 1, "{cause:?} {partial:?}");
            let frames = encoder.finish(0, cause, 3, 0, None).unwrap();
            let done: Vec<_> = frames
                .iter()
                .filter(|frame| frame.event.as_deref() == Some("response.output_item.done"))
                .collect();
            assert_eq!(done.len(), 1, "{cause:?} {partial:?}");
            assert_eq!(done[0].data["item"]["type"], "custom_tool_call");
            assert_eq!(done[0].data["item"]["status"], "incomplete");
            assert_eq!(done[0].data["item"]["input"], "");
            assert!(
                !frames.iter().any(|frame| frame
                    .event
                    .as_deref()
                    .is_some_and(|name| name.starts_with("response.custom_tool_call_input"))),
                "{cause:?} {partial:?}"
            );
            assert_eq!(encoder.response()["output"], json!([]), "{cause:?} {partial:?}");
        }
    }
}

#[test]
fn an_abandoned_function_call_reports_incomplete() {
    for cause in [Termination::UserStop, Termination::Cancelled] {
        let mut encoder = encoder(Protocol::Responses);
        let _ = encoder.start();
        let streamed = encoder
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_1".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"query":"par"#.into(),
                    },
                ],
            )
            .unwrap();
        assert!(
            streamed
                .iter()
                .any(|frame| frame.event.as_deref()
                    == Some("response.function_call_arguments.delta")),
            "{cause:?}"
        );
        let frames = encoder.finish(0, cause, 2, 0, None).unwrap();
        let done: Vec<_> = frames
            .iter()
            .filter(|frame| frame.event.as_deref() == Some("response.output_item.done"))
            .collect();
        assert_eq!(done.len(), 1, "{cause:?}");
        assert_eq!(done[0].data["item"]["type"], "function_call");
        assert_eq!(done[0].data["item"]["status"], "incomplete");
        assert_eq!(done[0].data["item"]["arguments"], r#"{"query":"par"#);
        assert!(
            frames
                .iter()
                .any(|frame| frame.event.as_deref()
                    == Some("response.function_call_arguments.done")),
            "{cause:?}"
        );
        assert_eq!(encoder.response()["output"], json!([]), "{cause:?}");
    }
}

#[test]
fn a_truncated_call_does_not_satisfy_a_required_tool_choice() {
    for choice in [ToolChoice::Required, ToolChoice::Named("lookup".into())] {
        for mut encoder in [
            custom_tool_encoder(choice.clone()),
            encoder_with_choice(Protocol::Responses, choice.clone()),
        ] {
            let _ = encoder.start();
            encoder
                .apply(
                    0,
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "lookup".into(),
                            id: Some("call_1".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: r#"{"query":"par"#.into(),
                        },
                    ],
                )
                .unwrap();
            let error = encoder
                .finish(0, Termination::UserStop, 2, 0, None)
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("did not produce a completed tool call"),
                "{choice:?}: {error}"
            );
        }
    }
}

#[test]
fn chat_multi_choice_decode_encoding_per_choice_tool_limit_and_streaming_headers() {
    let chat_body = |n: Value, best_of: Option<Value>| {
        let mut body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": n,
        });
        if let Some(best_of) = best_of {
            body["best_of"] = best_of;
        }
        body
    };
    assert_eq!(
        decode(Protocol::Chat, chat_body(json!(1), None), false)
            .unwrap()
            .request
            .choices,
        1
    );
    assert_eq!(
        decode(Protocol::Chat, chat_body(json!(3), Some(json!(3))), false)
            .unwrap()
            .request
            .choices,
        3
    );
    assert!(decode(Protocol::Chat, chat_body(json!(0), None), false).is_err());
    assert!(decode(Protocol::Chat, chat_body(json!(2), Some(json!(3))), false).is_err());
    assert!(
        decode(
            Protocol::Messages,
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "n": 2}),
            false
        )
        .is_err()
    );
    assert!(
        decode(
            Protocol::Responses,
            json!({"input": "hi", "n": 2}),
            false
        )
        .is_err()
    );

    // Buffered + streamed Chat n = 2 with parallel_tool_calls: false isolates
    // choice 0's tool-limit stop from choice 1 and preserves choice-0 cached usage.
    let mut enc = Encoder::new(
        Protocol::Chat,
        "chat-multi".into(),
        "model".into(),
        1,
        2,
        vec![PromptUsage {
            tokens: 20,
            image_tokens: 0,
        }],
        tools(),
        ToolChoice::Auto,
        false,
        true,
        json!({}),
    );
    let start0 = enc.start();
    assert_eq!(start0.len(), 1);
    assert_eq!(start0[0].data["choices"][0]["index"], 0);
    assert_eq!(
        start0[0].data["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    let start1 = enc.start_choice(1);
    assert_eq!(start1.data["choices"][0]["index"], 1);
    assert_eq!(
        start1.data["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    assert!(start1.data["usage"].is_null());

    // Choice 0 emits two tool calls -> hits parallel_tool_calls=false limit.
    let mut c0_events = events();
    c0_events.extend([
        Event::ToolBegin {
            index: 1,
            name: "lookup".into(),
            id: Some("second".into()),
        },
        Event::ToolArguments {
            index: 1,
            text: "{}".into(),
        },
        Event::ToolEnd { index: 1 },
    ]);
    enc.apply(0, c0_events).unwrap();
    assert!(enc.tool_limit_reached(0));
    assert!(!enc.tool_limit_reached(1));

    // Choice 1 remains unaffected and emits reasoning + text content.
    let c1_frames = enc
        .apply(
            1,
            vec![
                Event::Reasoning("plan".into()),
                Event::Content("answer".into()),
            ],
        )
        .unwrap();
    assert!(!c1_frames.is_empty());
    assert!(c1_frames.iter().all(|f| f.data["choices"][0]["index"] == 1));
    assert!(!enc.tool_limit_reached(1));

    enc.report_reasoning_tokens(0, 2);
    enc.report_reasoning_tokens(1, 3);
    enc.report_timings(
        0,
        request_timings(Some(1_000_000), Some(11_000_000), Some(21_000_000), 0, 0),
    );
    enc.report_timings(
        1,
        request_timings(Some(12_000_000), Some(15_000_000), Some(25_000_000), 0, 0),
    );
    // Choice 0 reports 5 cached prompt tokens; choice 1 reports 20 (sibling reuse).
    let f0 = enc.finish(0, Termination::Cancelled, 6, 5, None).unwrap();
    assert!(f0.iter().all(|f| !f.done));
    assert_eq!(f0[0].data["choices"][0]["index"], 0);
    assert_eq!(f0[0].data["choices"][0]["finish_reason"], "tool_calls");

    let f1 = enc.finish(1, Termination::Eos, 4, 20, None).unwrap();
    assert_eq!(f1[0].data["choices"][0]["index"], 1);
    assert_eq!(f1[0].data["choices"][0]["finish_reason"], "stop");
    assert_eq!(f1[1].data["choices"], json!([]));
    assert_eq!(f1[1].data["usage"]["prompt_tokens"], 20);
    assert_eq!(f1[1].data["usage"]["completion_tokens"], 10);
    assert_eq!(f1[1].data["usage"]["total_tokens"], 30);
    assert_eq!(f1[1].data["usage"]["prompt_tokens_details"]["cached_tokens"], 5);
    assert_eq!(
        f1[1].data["usage"]["completion_tokens_details"]["reasoning_tokens"],
        5
    );
    assert!(f1[1].data.get("timings").is_none());
    assert!(f1[2].done);
    assert_eq!(enc.cached_tokens(), 5);

    let resp = enc.complete_response();
    assert!(resp.get("timings").is_none());
    let choices = resp["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    assert_eq!(choices[0]["index"], 0);
    assert_eq!(choices[0]["finish_reason"], "tool_calls");
    assert_eq!(choices[0]["message"]["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(choices[1]["index"], 1);
    assert_eq!(choices[1]["finish_reason"], "stop");
    assert_eq!(choices[1]["message"]["reasoning_content"], "plan");
    assert_eq!(choices[1]["message"]["content"], "answer");
    assert_eq!(resp["usage"]["prompt_tokens"], 20);
    assert_eq!(resp["usage"]["completion_tokens"], 10);
    assert_eq!(resp["usage"]["prompt_tokens_details"]["cached_tokens"], 5);
}
