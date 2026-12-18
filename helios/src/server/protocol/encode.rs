/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::Protocol;
use crate::{
    Result,
    output::{Event, Termination},
    server::{
        inference::{Tool, ToolChoice},
        output::{Accumulator, Block, Change, ResponseOutput, drops_unfinished_call},
        runtime::RequestTimings,
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) fn thinking_signature(text: &str) -> String {
    format!("flare-thinking-v1:{:x}", Sha256::digest(text.as_bytes()))
}

fn responses_tool_entry(tool: &Tool) -> Value {
    let mut entry = if tool.custom {
        let format = match &tool.grammar {
            Some(grammar) => json!({
                "type": "grammar",
                "syntax": grammar.syntax,
                "definition": grammar.source,
            }),
            None => json!({"type": "text"}),
        };
        json!({
            "type": "custom",
            "name": tool.name,
            "format": format,
        })
    } else {
        json!({
            "type": "function",
            "name": tool.name,
            "parameters": if tool.declared_parameters {
                tool.parameters.clone()
            } else {
                Value::Null
            },
            "strict": tool.strict,
        })
    };
    if !tool.description.is_empty() {
        entry["description"] = json!(tool.description);
    }
    entry
}
fn build_responses_tools(tools: &[Tool]) -> Value {
    let mut out: Vec<Value> = Vec::new();
    let mut namespaces: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for tool in tools {
        let entry = responses_tool_entry(tool);
        if let Some(ns) = tool.namespace.as_deref() {
            if let Some(&index) = namespaces.get(ns) {
                out[index]["tools"].as_array_mut().unwrap().push(entry);
            } else {
                namespaces.insert(ns, out.len());
                out.push(json!({
                    "type": "namespace",
                    "name": ns,
                    "description": tool.namespace_description.as_deref().unwrap_or(""),
                    "tools": [entry],
                }));
            }
        } else {
            out.push(entry);
        }
    }
    Value::Array(out)
}
#[derive(Clone, Debug)]
pub(crate) struct Frame {
    pub event: Option<String>,
    pub data: Value,
    pub done: bool,
}
impl Frame {
    fn json(data: Value) -> Self {
        Self {
            event: None,
            data,
            done: false,
        }
    }
    fn named(name: &str, data: Value) -> Self {
        Self {
            event: Some(name.into()),
            data,
            done: false,
        }
    }
    pub fn sse(self) -> axum::response::sse::Event {
        let mut event = axum::response::sse::Event::default();
        if let Some(name) = self.event {
            event = event.event(name);
        }
        event.data(if self.done {
            "[DONE]".into()
        } else {
            self.data.to_string()
        })
    }
}
#[derive(Clone, Default)]
struct Usage {
    generated: u32,
    cached: u64,
    reasoning: u32,
    /// The runtime ended the choice's generation as cancelled.
    cancelled: bool,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct PromptUsage {
    pub tokens: usize,
    pub image_tokens: usize,
}

pub(super) fn duration_ms(start: Option<u64>, end: Option<u64>) -> f64 {
    match (start, end) {
        (Some(start), Some(end)) if end >= start => (end - start) as f64 / 1_000_000.0,
        _ => 0.0,
    }
}

pub(super) fn finite_ratio(numerator: f64, denominator: f64) -> f64 {
    if !numerator.is_finite() || !denominator.is_finite() || denominator <= 0.0 {
        return 0.0;
    }
    let value = numerator / denominator;
    if value.is_finite() { value } else { 0.0 }
}

pub(crate) struct Encoder {
    logprob_format: Option<(crate::server::inference::LogprobOptions, std::sync::Arc<crate::frontend::Frontend>)>,
    logprob_entries: Vec<Vec<crate::server::logprobs::Formatted>>,
    part_logprobs: Vec<Vec<Value>>,
    prompt_format: Option<(usize, std::sync::Arc<crate::frontend::Frontend>)>,
    prompt_values: Vec<Vec<Value>>,
    prompt_legacy: Vec<Value>,
    prompt_positions: Vec<usize>,
    prompt_offsets: Vec<usize>,
    echo_offsets: Vec<usize>,
    echo_logprobs: bool,
    streaming: bool,
    pub protocol: Protocol,
    pub id: String,
    pub model: String,
    pub created: u64,
    pub include_usage: bool,
    continuous_usage: bool,
    pub outputs: Vec<ResponseOutput>,
    chats: Vec<Accumulator>,
    tools: Vec<Tool>,
    tool_choice: ToolChoice,
    parallel_tool_calls: bool,
    tool_limit_reached: Vec<bool>,
    tool_grammars: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    strict_validators: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    pending_strict_calls: Vec<Option<(usize, String, Option<String>, String)>>,
    prompts: Vec<PromptUsage>,
    choices_per_prompt: usize,
    usage: Vec<Usage>,
    timings: Vec<RequestTimings>,
    suppress_timings: bool,
    reasons: Vec<Option<&'static str>>,
    stop: Option<String>,
    sequence: u64,
    metadata: Value,
    responses_tools: Value,
    text_format: Option<Value>,
    completed_items: usize,
    incomplete_item: Option<usize>,
    previous_response_id: Option<String>,
    store: bool,
}
impl Encoder {
    pub fn new(
        protocol: Protocol,
        id: String,
        model: String,
        created: u64,
        choices_per_prompt: usize,
        prompts: Vec<PromptUsage>,
        tools: Vec<Tool>,
        tool_choice: ToolChoice,
        parallel_tool_calls: bool,
        include_usage: bool,
        metadata: Value,
    ) -> Self {
        let choices = prompts.len() * choices_per_prompt;
        let responses_tools = if protocol == Protocol::Responses {
            build_responses_tools(&tools)
        } else {
            Value::Null
        };
        Self {
            protocol,
            logprob_format: None,
            logprob_entries: vec![vec![]; choices],
            part_logprobs: vec![],
            prompt_format: None,
            prompt_values: vec![],
            prompt_legacy: vec![],
            prompt_positions: vec![],
            prompt_offsets: vec![],
            echo_offsets: vec![],
            echo_logprobs: false,
            streaming: false,
            chats: (0..choices)
                .map(|i| Accumulator::new(format!("{id}_{i}")))
                .collect(),
            outputs: (0..choices).map(|_| ResponseOutput::default()).collect(),
            usage: vec![Usage::default(); choices],
            timings: vec![RequestTimings::default(); choices],
            suppress_timings: false,
            reasons: vec![None; choices],
            id,
            model,
            created,
            tools,
            tool_choice,
            parallel_tool_calls,
            tool_limit_reached: vec![false; choices],
            tool_grammars: Default::default(),
            strict_validators: Default::default(),
            pending_strict_calls: vec![None; choices],
            prompts,
            choices_per_prompt,
            include_usage,
            continuous_usage: false,
            stop: None,
            sequence: 0,
            metadata,
            responses_tools,
            text_format: None,
            completed_items: 0,
            incomplete_item: None,
            previous_response_id: None,
            store: false,
        }
    }
    pub fn set_previous_response_id(&mut self, previous_response_id: Option<String>) {
        self.previous_response_id = previous_response_id;
    }
    pub fn set_store(&mut self, store: bool) {
        self.store = store;
    }
    pub fn assistant_message(&self) -> Option<crate::server::inference::Message> {
        use crate::server::inference::{Message, Part, Role};
        let mut parts = Vec::new();
        for block in &self.outputs[0].blocks {
            match block {
                Block::Text(text) => parts.push(Part::Text(text.clone())),
                Block::Reasoning(text) => parts.push(Part::Reasoning(text.clone())),
                Block::Tool {
                    id,
                    name,
                    arguments,
                    ..
                } => {
                    let parsed = serde_json::from_str::<Value>(arguments)
                        .ok()
                        .filter(Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    let is_custom = self.tool(name).is_some_and(|t| t.custom);
                    parts.push(Part::ToolCall {
                        id: Some(id.clone()),
                        name: name.clone(),
                        arguments: parsed,
                        arguments_source: (!is_custom).then(|| arguments.clone()),
                    });
                }
            }
        }
        (!parts.is_empty()).then_some(Message {
            role: Role::Assistant,
            parts,
            phase: None,
        })
    }
    pub fn set_text_format(&mut self, format: Option<Value>) {
        self.text_format = format;
    }
    pub fn set_tool_grammars(
        &mut self,
        grammars: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    ) {
        self.tool_grammars = grammars;
    }
    pub(crate) fn set_strict_validators(
        &mut self,
        validators: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    ) {
        self.strict_validators = validators;
    }
    pub fn set_logprobs(&mut self, options: Option<crate::server::inference::LogprobOptions>, frontend: std::sync::Arc<crate::frontend::Frontend>, streaming: bool) {
        self.logprob_format = options.map(|options| (options, frontend));
        self.streaming = streaming;
    }
    pub fn set_prompt_logprobs(&mut self, top: Option<usize>, frontend: std::sync::Arc<crate::frontend::Frontend>,
        echo: bool, echo_offsets: Vec<usize>) {
        if top.is_none() { return; }
        let choices = self.outputs.len();
        self.prompt_values = vec![vec![]; choices];
        self.prompt_positions = vec![0; choices];
        self.prompt_offsets = vec![0; choices];
        if echo {
            self.prompt_legacy = vec![json!({"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]}); choices];
        }
        self.prompt_format = top.map(|top| (top, frontend));
        self.echo_logprobs = echo;
        self.echo_offsets = echo_offsets;
    }

    pub fn prompt_logprobs(&mut self, index: usize, start: usize, tokens: &[u32],
        values: &[Option<crate::execution::PromptLogprobs>]) -> Result<Vec<Frame>> {
        if self.prompt_positions[index] != start { return Err("prompt logprob chunks are out of order".into()); }
        let (top, frontend) = self.prompt_format.as_ref().ok_or("unexpected prompt logprobs")?;
        let token_ids = self.logprob_format.as_ref().is_some_and(|(o, _)| o.token_ids);
        let (dictionaries, mut legacy) = crate::server::logprobs::prompt(tokens, values, *top,
            token_ids, frontend, &mut self.prompt_offsets[index], self.echo_logprobs)?;
        self.prompt_positions[index] += tokens.len();
        if self.echo_logprobs {
            let requested = self.logprob_format.as_ref().unwrap().0.top;
            if requested != *top {
                let mut offset = legacy["text_offset"][0].as_u64().unwrap_or(0) as usize;
                legacy = crate::server::logprobs::prompt(tokens, values, requested, token_ids, frontend, &mut offset, true)?.1;
            }
        }
        if !self.streaming {
            self.prompt_values[index].extend(dictionaries);
            if self.echo_logprobs { crate::server::logprobs::append_legacy(&mut self.prompt_legacy[index], legacy); }
            return Ok(vec![]);
        }
        let mut frame = self.chunk(index, json!(""), Value::Null);
        frame.data["choices"][0]["logprobs"] = legacy;
        Ok(vec![frame])
    }

    pub fn set_continuous_usage(&mut self, enabled: bool) {
        self.continuous_usage = self.include_usage && enabled;
    }

    /// Count raw generated tokens before text decoding can merge or hide them.
    pub fn observe_generated_token(&mut self, index: usize) {
        self.usage[index].generated += 1;
    }
    /// Record the reused prompt tokens finalized when a choice produces its
    /// first token so streaming usage reports cache hits before `finish`.
    pub fn report_cached_tokens(&mut self, index: usize, cached: u64) {
        self.usage[index].cached = cached;
    }
    pub fn report_timings(&mut self, index: usize, timings: RequestTimings) {
        self.timings[index] = timings;
    }

    pub fn finished_with_tool_calls(&self, index: usize) -> bool {
        self.reasons[index] == Some("tool_calls")
    }

    /// Record how many of a choice's generated tokens the output pipeline
    /// published as reasoning. The count is absolute, so streaming usage can
    /// refresh it with the decoder's running total on every chunk.
    pub fn report_reasoning_tokens(&mut self, index: usize, tokens: u32) {
        self.usage[index].reasoning = tokens;
    }
    fn named(&mut self, name: &str, mut data: Value) -> Frame {
        data["type"] = json!(name);
        if self.protocol == Protocol::Responses {
            data["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
        }
        Frame::named(name, data)
    }
    fn chunk(&self, index: usize, delta: Value, finish: Value) -> Frame {
        let mut data = if self.protocol == Protocol::Completions {
            json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":[{"index":index,"text":delta.as_str().unwrap_or(""),"logprobs":null,"finish_reason":finish}]})
        } else {
            json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":self.model,"choices":[{"index":index,"delta":delta,"finish_reason":finish}]})
        };
        if self.include_usage {
            data["usage"] = if self.continuous_usage { self.usage_value() } else { Value::Null };
        }
        Frame::json(data)
    }
    pub fn tool_limit_reached(&self, index: usize) -> bool {
        self.tool_limit_reached[index]
    }
    #[cfg(test)]
    pub(super) fn set_tool_limit_reached(&mut self, index: usize, reached: bool) {
        self.tool_limit_reached[index] = reached;
    }
    pub fn start_choice(&self, index: usize) -> Frame {
        self.chunk(index, json!({"role":"assistant","content":""}), Value::Null)
    }
    pub fn start(&mut self) -> Vec<Frame> {
        match self.protocol {
            Protocol::Chat => vec![self.start_choice(0)],
            Protocol::Completions => vec![],
            Protocol::Messages => {
                let mut message = self.response();
                message["content"] = json!([]);
                message["stop_reason"] = Value::Null;
                message["usage"]["output_tokens"] = json!(0);
                vec![self.named("message_start", json!({"message":message}))]
            }
            Protocol::Responses => {
                let response = self.response();
                vec![
                    self.named("response.created", json!({"response": response.clone()})),
                    self.named("response.in_progress", json!({"response": response})),
                ]
            }
        }
    }
    fn tool(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t| t.native_name() == name)
    }
    fn item_id(&self, index: usize) -> String {
        format!("item_{}_{index}", self.id)
    }
    fn item(&self, index: usize, complete: bool) -> Value {
        let complete = complete || index < self.completed_items;
        let status = if self.incomplete_item == Some(index) {
            "incomplete"
        } else if complete {
            "completed"
        } else {
            "in_progress"
        };
        let id = self.item_id(index);
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => {
                let mut part = json!({"type":"output_text","text":text,"annotations":[]});
                if self.logprob_format.is_some() {
                    part["logprobs"] = json!(self.part_logprobs.get(index).cloned().unwrap_or_default());
                }
                json!({"id":id,"type":"message","role":"assistant","status":status,"content":if complete{json!([part])}else{json!([])}})
            }
            Block::Reasoning(text) => {
                json!({"id":id,"type":"reasoning","status":status,"summary":[],"content":if complete{json!([{"type":"reasoning_text","text":text}])}else{json!([])}})
            }
            Block::Tool {
                id: call_id,
                name,
                arguments,
                ..
            } => {
                let tool = self.tool(name);
                if tool.is_some_and(|t| t.custom) {
                    let input = if complete {
                        serde_json::from_str::<Value>(arguments)
                            .ok()
                            .and_then(|v| v.get("input").cloned())
                            .unwrap_or(Value::Null)
                    } else {
                        json!("")
                    };
                    let mut item = json!({"id":id,"type":"custom_tool_call","status":status,"call_id":call_id,"name":tool.unwrap().name,"input":input});
                    if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                        item["namespace"] = json!(namespace);
                    }
                    item
                } else {
                    let mut item = json!({"id":id,"type":"function_call","status":status,"call_id":call_id,"name":tool.map(|t|t.name.as_str()).unwrap_or(name),"arguments":if complete{arguments.as_str()}else{""}});
                    if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                        item["namespace"] = json!(namespace);
                    }
                    item
                }
            }
        }
    }
    fn anthropic_block(&self, index: usize, complete: bool) -> Value {
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => json!({"type":"text","text":if complete{text.as_str()}else{""}}),
            Block::Reasoning(text) => {
                json!({"type":"thinking","thinking":if complete{text.as_str()}else{""},"signature":if complete{thinking_signature(text)}else{String::new()}})
            }
            Block::Tool {
                id,
                name,
                arguments,
                ..
            } => {
                json!({"type":"tool_use","id":id,"name":name,"input":if complete{serde_json::from_str::<Value>(arguments).unwrap_or(json!({}))}else{json!({})}})
            }
        }
    }
    fn change(&mut self, change: Change) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        match (self.protocol, change) {
            (Protocol::Messages, Change::Start(i)) => {
                let block = self.anthropic_block(i, false);
                frames.push(self.named(
                    "content_block_start",
                    json!({"index":i,"content_block":block}),
                ));
            }
            (Protocol::Messages, Change::Delta(i, text)) => {
                let delta = match &self.outputs[0].blocks[i] {
                    Block::Text(_) => json!({"type":"text_delta","text":text}),
                    Block::Reasoning(_) => json!({"type":"thinking_delta","thinking":text}),
                    Block::Tool { .. } => json!({"type":"input_json_delta","partial_json":text}),
                };
                frames.push(self.named("content_block_delta", json!({"index":i,"delta":delta})));
            }
            (Protocol::Messages, Change::End(i)) => {
                if let Block::Reasoning(text) = &self.outputs[0].blocks[i] {
                    frames.push(self.named("content_block_delta",json!({"index":i,"delta":{"type":"signature_delta","signature":thinking_signature(text)}})));
                }
                frames.push(self.named("content_block_stop", json!({"index":i})));
            }
            (Protocol::Responses, Change::Start(i)) => {
                frames.push(self.named(
                    "response.output_item.added",
                    json!({"output_index":i,"item":self.item(i,false)}),
                ));
                if matches!(
                    &self.outputs[0].blocks[i],
                    Block::Text(_) | Block::Reasoning(_)
                ) {
                    let kind = if matches!(&self.outputs[0].blocks[i], Block::Text(_)) {
                        "output_text"
                    } else {
                        "reasoning_text"
                    };
                    let mut part = if kind == "output_text" {
                        json!({"type":kind,"text":"","annotations":[]})
                    } else {
                        json!({"type":kind,"text":""})
                    };
                    if kind == "output_text" && self.logprob_format.is_some() { part["logprobs"] = json!([]); }
                    frames.push(self.named("response.content_part.added",json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"part":part})));
                }
            }
            (Protocol::Responses, Change::Delta(i, text)) => {
                let name = match &self.outputs[0].blocks[i] {
                    Block::Text(_) => "response.output_text.delta",
                    Block::Reasoning(_) => "response.reasoning_text.delta",
                    Block::Tool { name, .. } => {
                        if self.tool(name).is_some_and(|t| t.custom) {
                            return Ok(frames);
                        }
                        "response.function_call_arguments.delta"
                    }
                };
                let mut data = json!({"item_id":self.item_id(i),"output_index":i,"delta":text});
                if !matches!(&self.outputs[0].blocks[i], Block::Tool { .. }) {
                    data["content_index"] = json!(0);
                }
                frames.push(self.named(name, data));
            }
            (Protocol::Responses, Change::End(i)) => {
                let abandoned = self.outputs[0].is_abandoned(i);
                let mut custom = false;
                if let Block::Tool { name, arguments, .. } = &self.outputs[0].blocks[i]
                    && self.tool(name).is_some_and(|tool| tool.custom)
                {
                    custom = true;
                    if !abandoned {
                        let value: Value = serde_json::from_str(arguments)
                            .map_err(|e| format!("invalid custom tool arguments: {e}"))?;
                        if !value.get("input").is_some_and(Value::is_string) {
                            return Err("custom tool input must be text".into());
                        }
                        if let Some(grammar) = self.tool_grammars.get(name) {
                            grammar.validate(value["input"].as_str().unwrap())?;
                        }
                    }
                }
                // A truncated custom call has no complete input, so its item
                // reports an empty string instead of the partial arguments.
                let complete = !(abandoned && custom);
                let item = self.item(i, complete);
                match &self.outputs[0].blocks[i] {
                    Block::Text(text) | Block::Reasoning(text) => {
                        let name = if matches!(&self.outputs[0].blocks[i], Block::Text(_)) {
                            "response.output_text.done"
                        } else {
                            "response.reasoning_text.done"
                        };
                        let mut data = json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"text":text});
                        if name == "response.output_text.done" && self.logprob_format.is_some() {
                            data["logprobs"] = item["content"][0]["logprobs"].clone();
                        }
                        frames.push(self.named(name, data));
                        frames.push(self.named("response.content_part.done",json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"part":item["content"][0]})));
                    }
                    Block::Tool { .. } => {
                        if item["type"] == "custom_tool_call" {
                            if !item["input"].is_string() {
                                return Err("custom tool input must be text".into());
                            }
                            if !abandoned {
                                frames.push(self.named("response.custom_tool_call_input.delta",json!({"item_id":self.item_id(i),"output_index":i,"delta":item["input"]})));
                                frames.push(self.named("response.custom_tool_call_input.done",json!({"item_id":self.item_id(i),"output_index":i,"input":item["input"]})));
                            }
                        } else {
                            frames.push(self.named("response.function_call_arguments.done",json!({"item_id":self.item_id(i),"output_index":i,"arguments":item["arguments"]})));
                        }
                    }
                }
                frames.push(self.named(
                    "response.output_item.done",
                    json!({"output_index":i,"item":item}),
                ));
                // A later response.failed must retain completed items. Count them
                // only after custom tool validation, not when the block closes.
                if self.incomplete_item != Some(i) {
                    self.completed_items = i + 1;
                }
            }
            _ => {}
        }
        Ok(frames)
    }
    pub fn apply(&mut self, index: usize, events: Vec<Event>) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        let mut content_logprobs = Vec::new();
        for event in events {
            if self.tool_limit_reached[index] {
                break;
            }
            if matches!(self.tool_choice, ToolChoice::Named(_))
                && matches!(&event, Event::Content(_) | Event::ContentLogprobs(_))
            {
                continue;
            }
            match &event {
                Event::TokenLogprobs(entries) => {
                    if self.protocol != Protocol::Responses {
                        let (options, frontend) = self.logprob_format.as_ref().ok_or("unexpected logprob entries")?;
                        let entries = entries.iter().map(|e| {
                            let mut value = crate::server::logprobs::format(e, options, frontend)?;
                            value.offset += self.echo_offsets.get(index).copied().unwrap_or(0);
                            Ok(value)
                        }).collect::<Result<Vec<_>>>()?;
                        if !self.streaming { self.logprob_entries[index].extend(entries.iter().cloned()); }
                        if self.streaming && !entries.is_empty() {
                            let mut frame = self.chunk(index, if self.protocol == Protocol::Completions { json!("") } else { json!({}) }, Value::Null);
                            frame.data["choices"][0]["logprobs"] = if self.protocol == Protocol::Completions {
                                crate::server::logprobs::legacy(&entries)
                            } else { crate::server::logprobs::chat(&entries) };
                            frames.push(frame);
                        }
                    }
                    continue;
                }
                Event::ContentLogprobs(entries) => {
                    if self.protocol == Protocol::Responses {
                        let (options, frontend) = self.logprob_format.as_ref().ok_or("unexpected content logprobs")?;
                        content_logprobs = entries.iter().map(|e| crate::server::logprobs::format(e, options, frontend).map(|e| e.entry))
                            .collect::<Result<_>>()?;
                    }
                    continue;
                }
                _ => {}
            }
            if let Event::ToolBegin {
                index: call_idx,
                name,
                id,
            } = &event
            {
                if self.pending_strict_calls[index].is_some() {
                    return Err("tool call began before the pending strict call ended".into());
                }
                if !self.parallel_tool_calls && self.outputs[index].has_tools() {
                    self.tool_limit_reached[index] = true;
                    self.usage[index].cancelled = true;
                    break;
                }
                if let ToolChoice::Named(selected) = &self.tool_choice {
                    if name != selected {
                        return Err(format!("model emitted tool {name:?}, but tool_choice selects {selected:?}").into());
                    }
                }
                if self.tool_choice != ToolChoice::Auto && self.tool(name).is_none() {
                    return Err(format!("model emitted undeclared tool {name}").into());
                }
                if self.tool(name).is_some_and(|t| t.strict) {
                    self.pending_strict_calls[index] =
                        Some((*call_idx, name.clone(), id.clone(), String::new()));
                    continue;
                }
            }
            if let Event::ToolArguments { index: arg_idx, text } = &event
                && let Some((call_idx, _, _, pending_args)) = &mut self.pending_strict_calls[index]
            {
                if arg_idx != call_idx {
                    return Err("argument index does not match the pending strict call".into());
                }
                pending_args.push_str(text);
                continue;
            }
            let (single, group) = if let Event::ToolEnd { index: end_idx } = &event
                && let Some((pending_idx, ..)) = &self.pending_strict_calls[index]
            {
                if end_idx != pending_idx {
                    return Err("end index does not match the pending strict call".into());
                }
                let (call_idx, name, id, arguments) = self.pending_strict_calls[index].take().unwrap();
                self.strict_validators.get(&name)
                    .ok_or_else(|| format!("missing compiled strict validator for tool {name:?}"))?
                    .validate(&arguments)?;
                (None, Some([
                    Event::ToolBegin {
                        index: call_idx,
                        name,
                        id,
                    },
                    Event::ToolArguments {
                        index: call_idx,
                        text: arguments,
                    },
                    Event::ToolEnd { index: call_idx },
                ]))
            } else {
                (Some(event), None)
            };
            for event in single.into_iter().chain(group.into_iter().flatten()) {
                if self.protocol == Protocol::Chat {
                    for delta in self.chats[index].apply(vec![event.clone()])? {
                        frames.push(self.chunk(index, delta, Value::Null));
                    }
                } else if self.protocol == Protocol::Completions {
                    if let Event::Content(text) = &event {
                        frames.push(self.chunk(index, json!(text), Value::Null));
                    }
                }
                for change in self.outputs[index].apply(event, &self.id)? {
                if let Change::Delta(part, _) = &change {
                    if self.protocol == Protocol::Responses && self.logprob_format.is_some()
                        && matches!(self.outputs[index].blocks[*part], Block::Text(_)) {
                        self.part_logprobs.resize_with(self.outputs[index].blocks.len(), Vec::new);
                        self.part_logprobs[*part].extend(content_logprobs.iter().cloned());
                        let mut deltas = self.change(change)?;
                        for frame in &mut deltas {
                            if frame.data["type"] == "response.output_text.delta" {
                                frame.data["logprobs"] = json!(content_logprobs);
                            }
                        }
                        content_logprobs.clear();
                        frames.extend(deltas);
                        continue;
                    }
                }
                    frames.extend(self.change(change)?);
                }
            }
        }
        Ok(frames)
    }
    pub fn finish_warmup(&mut self) -> Vec<Frame> {
        self.reasons[0] = Some("stop");
        self.usage[0] = Usage::default();
        let response = self.response();
        vec![self.named("response.completed", json!({"response": response}))]
    }
    pub fn finish(
        &mut self,
        index: usize,
        cause: Termination,
        generated: u32,
        cached: u64,
        stop: Option<String>,
    ) -> Result<Vec<Frame>> {
        let execution_error = cause == Termination::ExecutionError;
        let tool_limit = self.tool_limit_reached[index];
        let cancelled = cause == Termination::Cancelled || self.usage[index].cancelled;
        let cause = if tool_limit { Termination::Cancelled } else { cause };
        if execution_error || (!tool_limit && cause == Termination::Cancelled) {
            self.suppress_timings = true;
        }
        if let Some((_, name, _, _)) = self.pending_strict_calls[index].take()
            && cause == Termination::Eos
        {
            return Err(format!("incomplete strict tool call {name:?} at end of generation").into());
        }
        let stop = if tool_limit { None } else { stop };
        let mut frames = vec![];
        if self.protocol == Protocol::Chat {
            if drops_unfinished_call(cause) {
                self.chats[index].discard_unfinished_call();
            }
            self.chats[index].finish()?;
        }
        let mut abandoned = false;
        for change in self.outputs[index].finish(cause)? {
            if self.protocol == Protocol::Responses
                && let Change::End(i) = &change
            {
                // An abandoned block is incomplete whatever ended it. Any other
                // block is incomplete only when the output limit cut it short.
                let truncated = self.outputs[index].is_abandoned(*i);
                if truncated || cause == Termination::OutputLimit {
                    self.incomplete_item = Some(*i);
                }
                abandoned |= truncated;
            }
            frames.extend(self.change(change)?);
        }
        self.outputs[index].discard_abandoned();
        // The buffered response is rendered after this returns, so the marking
        // outlives the change that set it unless the item is gone.
        if abandoned {
            self.incomplete_item = None;
        }
        if matches!(self.tool_choice, ToolChoice::Required | ToolChoice::Named(_))
            && !self.outputs[index].has_tools()
        {
            return Err("required tool choice was not satisfied: the model did not produce a completed tool call".into());
        }
        let reason = if cause == Termination::OutputLimit {
            "length"
        } else if cause != Termination::UserStop && self.outputs[index].has_tools() {
            "tool_calls"
        } else {
            "stop"
        };
        self.reasons[index] = Some(reason);
        self.usage[index] = Usage {
            generated,
            cached,
            reasoning: self.usage[index].reasoning,
            cancelled,
        };
        self.stop = stop;
        if matches!(self.protocol, Protocol::Chat | Protocol::Completions) {
            frames.push(self.chunk(
                index,
                if self.protocol == Protocol::Chat {
                    json!({})
                } else {
                    json!("")
                },
                json!(reason),
            ));
        }
        if self.reasons.iter().all(Option::is_some) {
            match self.protocol {
                Protocol::Chat | Protocol::Completions => {
                    if self.include_usage {
                        let mut frame = self.chunk(0, Value::Null, Value::Null);
                        frame.data["choices"] = json!([]);
                        frame.data["usage"] = self.usage_value();
                        frames.push(frame);
                    }
                    frames.push(Frame {
                        event: None,
                        data: Value::Null,
                        done: true,
                    });
                }
                Protocol::Messages => {
                    let response = self.response();
                    frames.push(self.named("message_delta",json!({"delta":{"stop_reason":response["stop_reason"],"stop_sequence":response["stop_sequence"]},"usage":self.usage_value()})));
                    frames.push(self.named("message_stop", json!({})));
                }
                Protocol::Responses => {
                    let response = self.response();
                    frames.push(self.named(
                        if reason == "length" {
                            "response.incomplete"
                        } else {
                            "response.completed"
                        },
                        json!({"response":response}),
                    ));
                }
            }
            // The final payload precedes [DONE] or message_stop. Responses has no sentinel.
            if let Some(timings) = self.timings_value()
                && let Some(frame) = frames.iter_mut().rev().find(|frame| {
                    !frame.done && frame.event.as_deref() != Some("message_stop")
                })
            {
                frame.data["timings"] = timings;
            }
        }
        Ok(frames)
    }

    pub(crate) fn cached_tokens(&self) -> u64 {
        // Prompt usage counts each input once even with n > 1. Use its first
        // choice's admission lookup, independent of completion order or reuse
        // by later siblings after that choice has published a checkpoint.
        self.usage
            .iter()
            .step_by(self.choices_per_prompt)
            .map(|u| u.cached)
            .sum()
    }

    fn timings_value(&self) -> Option<Value> {
        if self.suppress_timings || self.prompts.len() != 1 || self.usage.len() != 1 {
            return None;
        }
        let timing = self.timings[0];
        if timing.first_step_ns.is_none() || timing.first_token_ns.is_none() {
            return None;
        }
        let prompt_tokens = self.prompts[0].tokens as u64;
        let cache_n = self.usage[0].cached;
        let prompt_n = prompt_tokens.saturating_sub(cache_n);
        let predicted_n = u64::from(self.usage[0].generated);
        let intervals = predicted_n.saturating_sub(1);
        let prompt_ms = duration_ms(timing.first_step_ns, timing.first_token_ns);
        let predicted_ms = duration_ms(timing.first_token_ns, timing.last_token_ns);
        let offered = timing.offered_drafts;
        let accepted = timing.accepted_drafts;
        let mut value = json!({
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": finite_ratio(prompt_ms, prompt_n as f64),
            "prompt_per_second": finite_ratio(prompt_n as f64 * 1000.0, prompt_ms),
            "predicted_n": predicted_n,
            "predicted_ms": predicted_ms,
            "predicted_per_token_ms": finite_ratio(predicted_ms, intervals as f64),
            "predicted_per_second": finite_ratio(intervals as f64 * 1000.0, predicted_ms),
        });
        if offered > 0 {
            value["draft_n"] = json!(offered);
            value["draft_n_accepted"] = json!(accepted);
        }
        Some(value)
    }

    /// Generated-token count of each finished choice in response order, `None`
    /// for a choice whose generation the runtime ended as cancelled.
    pub fn choice_generated_tokens(&self) -> Vec<Option<u32>> {
        self.usage
            .iter()
            .map(|usage| (!usage.cancelled).then_some(usage.generated))
            .collect()
    }
    pub fn usage_value(&self) -> Value {
        let prompt_tokens: usize = self.prompts.iter().map(|p| p.tokens).sum();
        let image_tokens: usize = self.prompts.iter().map(|p| p.image_tokens).sum();
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let reasoning: u64 = self.usage.iter().map(|u| u.reasoning as u64).sum();
        let cached = self.cached_tokens();
        match self.protocol {
            Protocol::Chat | Protocol::Completions => {
                let mut details = json!({"cached_tokens":cached});
                if image_tokens > 0 {
                    details["multimodal_tokens"] = json!({"image":image_tokens});
                }
                let mut usage = json!({"prompt_tokens":prompt_tokens,"completion_tokens":generated,"total_tokens":prompt_tokens as u64+generated,"prompt_tokens_details":details});
                if self.protocol == Protocol::Chat {
                    usage["completion_tokens_details"] = json!({"reasoning_tokens":reasoning});
                }
                usage
            }
            Protocol::Messages => {
                json!({"input_tokens":prompt_tokens as u64-cached,"output_tokens":generated,"cache_creation_input_tokens":0,"cache_read_input_tokens":cached})
            }
            Protocol::Responses => {
                json!({"input_tokens":prompt_tokens,"output_tokens":generated,"total_tokens":prompt_tokens as u64+generated,"input_tokens_details":{"cached_tokens":cached},"output_tokens_details":{"reasoning_tokens":reasoning}})
            }
        }
    }
    pub fn response(&self) -> Value {
        match self.protocol {
            Protocol::Chat => {
                let choices: Vec<Value> = (0..self.chats.len())
                    .map(|i| {
                        let mut choice = json!({
                            "index": i,
                            "message": self.chats[i].message(),
                            "finish_reason": self.reasons[i],
                        });
                        if self.logprob_format.is_some() {
                            choice["logprobs"] =
                                crate::server::logprobs::chat(&self.logprob_entries[i]);
                        }
                        choice
                    })
                    .collect();
                let mut response = json!({"id":self.id,"object":"chat.completion","created":self.created,"model":self.model,"choices":choices,"usage":self.usage_value()});
                if self.prompt_format.is_some() { response["prompt_logprobs"] = json!(self.prompt_values[0]); }
                response
            }
            Protocol::Completions => {
                json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":self.outputs.iter().enumerate().map(|(i,o)| {
                    let logprobs = if self.logprob_format.is_some() {
                        let generated = crate::server::logprobs::legacy(&self.logprob_entries[i]);
                        if self.echo_logprobs {
                            let mut prompt = self.prompt_legacy[i].clone();
                            crate::server::logprobs::append_legacy(&mut prompt, generated);
                            prompt
                        } else { generated }
                    } else { Value::Null };
                    let mut choice = json!({"index":i,"text":o.text(),"logprobs":logprobs,"finish_reason":self.reasons[i]});
                    if self.prompt_format.is_some() { choice["prompt_logprobs"] = json!(self.prompt_values[i]); }
                    choice
                }).collect::<Vec<_>>(),"usage":self.usage_value()})
            }
            Protocol::Messages => {
                json!({"id":self.id,"type":"message","role":"assistant","model":self.model,"content":(0..self.outputs[0].blocks.len()).map(|i|self.anthropic_block(i,true)).collect::<Vec<_>>(),"stop_reason":self.reasons[0].map(|r|if r=="length"{"max_tokens"}else if r=="tool_calls"{"tool_use"}else if self.stop.is_some(){"stop_sequence"}else{"end_turn"}),"stop_sequence":self.stop,"usage":self.usage_value()})
            }
            Protocol::Responses => {
                let complete = self.reasons[0].is_some();
                let incomplete = self.reasons[0] == Some("length");
                let tool_choice = match &self.tool_choice {
                    ToolChoice::Auto => json!("auto"),
                    ToolChoice::None => json!("none"),
                    ToolChoice::Required => json!("required"),
                    ToolChoice::Named(name) => json!({
                        "type": if self.tool(name).is_some_and(|tool| tool.custom) { "custom" } else { "function" },
                        "name": name,
                    }),
                };
                let text_format = self
                    .text_format
                    .clone()
                    .unwrap_or_else(|| json!({"type": "text"}));
                json!({"id":self.id,"object":"response","created_at":self.created,"model":self.model,"status":if !complete{"in_progress"}else if incomplete{"incomplete"}else{"completed"},"error":null,"incomplete_details":if incomplete{json!({"reason":"max_output_tokens"})}else{Value::Null},"output":(0..self.outputs[0].blocks.len()).map(|i|self.item(i,complete)).collect::<Vec<_>>(),"usage":if complete{self.usage_value()}else{Value::Null},"store":self.store,"previous_response_id":self.previous_response_id,"metadata":self.metadata,"parallel_tool_calls":self.parallel_tool_calls,"tool_choice":tool_choice,"tools":self.responses_tools,"text":{"format":text_format}})
            }
        }
    }
    pub fn complete_response(&self) -> Value {
        let mut response = self.response();
        if let Some(timings) = self.timings_value() {
            response["timings"] = timings;
        }
        response
    }

    pub fn failure(&mut self, error: &crate::Error) -> Frame {
        self.suppress_timings = true;
        let body = self.protocol.failure(error);
        match self.protocol {
            Protocol::Messages => Frame::named("error", body),
            Protocol::Responses => {
                let mut response = self.response();
                response["status"] = json!("failed");
                response["error"] =
                    json!({"code":body["error"]["code"],"message":body["error"]["message"]});
                self.named("response.failed", json!({"response":response}))
            }
            _ => Frame::json(body),
        }
    }
}
