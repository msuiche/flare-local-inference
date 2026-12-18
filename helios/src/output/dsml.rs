/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Translate the official DeepSeek parser's actions into shared output events.

use super::{
    Event, Input, ModelOutput, Termination,
    tagged::{OutputConfig, OutputStart},
};
use crate::Result;
use deepseek_recipe::stream::{
    ParsingOptions, ThinkingInitialStage,
    output_parser::{ArgumentsLabel, ChunkKind, OutputAction, OutputActionSegment, OutputParser},
};
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use std::collections::HashSet;

const BUFFER_LIMIT: usize = 1024 * 1024;

pub(crate) const CONTROL_MARKERS: [&str; 2] = [
    deepseek_recipe_core::special_tokens::SpecialToken::ThinkingEnd.default_str(),
    deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str(),
];

#[derive(Default)]
struct Call {
    name: String,
    arguments: String,
    strict: bool,
    /// Where the current `string="false"` value starts in `arguments`.
    literal: Option<usize>,
    literal_quoted: bool,
    literal_escaped: bool,
    published_argument_bytes: usize,
}

impl Call {
    fn check_size(&self) -> Result<()> {
        if self.name.len().saturating_add(self.arguments.len()) > BUFFER_LIMIT {
            return Err("DeepSeek tool call exceeds the 1 MiB buffer bound".into());
        }
        Ok(())
    }

    /// Publishes argument bytes appended since the previous call.
    ///
    /// A value whose `string="false"` text may still be rewritten stays private
    /// until `close_literal` decides, so published text never changes afterwards.
    fn publish(&mut self, index: usize, events: &mut Vec<Event>) -> Result<()> {
        self.check_size()?;
        if self.literal.is_some() || self.published_argument_bytes == self.arguments.len() {
            return Ok(());
        }
        events.push(Event::ToolArguments {
            index,
            text: self.arguments[self.published_argument_bytes..].to_owned(),
        });
        self.published_argument_bytes = self.arguments.len();
        Ok(())
    }

    /// Retain the model's text when it cannot be decoded as a value in the argument object.
    fn close_literal(&mut self) {
        let Some(start) = self.literal.take() else {
            return;
        };
        self.literal_quoted = false;
        self.literal_escaped = false;
        let text = &self.arguments[start..];
        // A one-element array consumes the same nesting level as the argument object
        // and requires the parameter to contain exactly one JSON value.
        if serde_json::from_str::<[Value; 1]>(&format!("[{text}]")).is_err() {
            let retained = serde_json::to_string(text).expect("serializing a string cannot fail");
            self.arguments.replace_range(start.., &retained);
        }
    }
}

pub struct DsmlOutput<const SPACED: bool> {
    consumed: usize,
    reasoning_open: bool,
    spans: Vec<Option<std::ops::Range<usize>>>,
    machine: Option<OutputParser>,
    pending: String,
    last_action: OutputAction,
    call: Option<Call>,
    strict_tools: HashSet<String>,
    calls: usize,
    structured: bool,
    verbatim: bool,
    special_tokens: Vec<(u32, String)>,
    last_token: Option<u32>,
}

impl<const SPACED: bool> DsmlOutput<SPACED> {
    fn apply(&mut self, actions: Vec<OutputActionSegment>, events: &mut Vec<Event>) -> Result<()> {
        let mut consumed = 0;
        for segment in actions {
            let end = consumed + segment.byte_len;
            let source = self
                .pending
                .get(consumed..end)
                .ok_or("DeepSeek parser returned an invalid source span")?;
            // The upstream parser skips leading newlines; other non-reasoning actions end reasoning.
            if self.reasoning_open
                && segment.action != OutputAction::Reasoning
                && !(segment.action == OutputAction::Skip && source.bytes().all(|b| b == b'\n'))
            {
                self.reasoning_open = false;
            }
            let repeated = self.last_action == segment.action;
            self.last_action = segment.action;
            match segment.action {
                OutputAction::Content => {
                    if !source.is_empty() {
                        self.spans
                            .push(Some(self.consumed + consumed..self.consumed + end));
                        events.push(Event::Content(source.to_owned()));
                        self.verbatim = self.structured && !source.trim().is_empty();
                    }
                }
                OutputAction::Reasoning => {
                    if !source.is_empty() {
                        events.push(Event::Reasoning(source.to_owned()));
                    }
                }
                OutputAction::ToolCallBegin if !repeated => {
                    if self.call.is_some() {
                        return Err(
                            "DeepSeek parser began a tool call before completing its predecessor"
                                .into(),
                        );
                    }
                    self.call = Some(Call::default());
                }
                OutputAction::ToolName => {
                    self.call
                        .as_mut()
                        .ok_or("DeepSeek tool name has no call")?
                        .name
                        .push_str(source);
                }
                OutputAction::ToolNameEnd if !repeated => {
                    let call = self.call.as_mut().ok_or("DeepSeek tool name has no call")?;
                    call.strict = self.strict_tools.contains(&call.name);
                    if call.name.is_empty() {
                        return Err("tool function name is empty".into());
                    }
                    events.push(Event::ToolBegin {
                        index: self.calls,
                        name: call.name.clone(),
                        id: None,
                    });
                }
                OutputAction::LabelToolCallArguments(label) if !repeated => {
                    let call = self
                        .call
                        .as_mut()
                        .ok_or("DeepSeek tool arguments have no call")?;
                    if label == ArgumentsLabel::ArgumentSeparator {
                        call.close_literal();
                    }
                    call.arguments.push_str(label.as_str());
                    // The parser labels a string value's opening quote; other values follow bare.
                    call.literal = match label {
                        ArgumentsLabel::KeyValueSeparator => Some(call.arguments.len()),
                        ArgumentsLabel::StringOpen => None,
                        _ => call.literal,
                    };
                }
                OutputAction::ToolCallArgumentsText {
                    is_string_value: string,
                } => {
                    let call = self.call.as_mut().ok_or("DeepSeek tool arguments have no call")?;
                    if string {
                        let escaped = serde_json::to_string(source)
                            .expect("serializing a string cannot fail");
                        call.arguments.push_str(&escaped[1..escaped.len() - 1]);
                    } else {
                        if call.strict && call.literal.is_some() {
                            for b in source.bytes() {
                                if call.literal_escaped { call.literal_escaped = false; }
                                else if call.literal_quoted && b == b'\\' { call.literal_escaped = true; }
                                else if b == b'"' { call.literal_quoted = !call.literal_quoted; }
                            }
                        }
                        call.arguments.push_str(source);
                    }
                    call.publish(self.calls, events)?;
                }
                OutputAction::ToolCallArgumentsEnd { closing_text } if !repeated => {
                    let mut call = self
                        .call
                        .take()
                        .ok_or("DeepSeek tool arguments have no call")?;
                    call.close_literal();
                    call.arguments.push_str(closing_text);
                    validate_arguments(&call.arguments)?;
                    call.publish(self.calls, events)?;
                    events.push(Event::ToolEnd { index: self.calls });
                    self.calls += 1;
                }
                OutputAction::Label(label) if !repeated => {
                    self.spans.push(None);
                    events.push(Event::Content(label.into()))
                }
                OutputAction::ToSpace => {
                    self.spans
                        .push(Some(self.consumed + consumed..self.consumed + end));
                    events.push(Event::Content(" ".into()));
                }
                _ => {}
            }
            if let Some(call) = &self.call {
                call.check_size()?;
            }
            consumed = end;
            if self.verbatim {
                break;
            }
        }
        self.pending.drain(..consumed);
        self.consumed += consumed;
        if self.verbatim && !self.pending.is_empty() {
            self.spans
                .push(Some(self.consumed..self.consumed + self.pending.len()));
            self.consumed += self.pending.len();
            events.push(Event::Content(std::mem::take(&mut self.pending)));
        }
        if self.pending.len() > BUFFER_LIMIT {
            return Err("DeepSeek parser exceeds the 1 MiB buffer bound".into());
        }
        Ok(())
    }

    pub fn reasoning_open(&self) -> bool {
        self.reasoning_open
    }

    pub fn with_special_tokens(mut self, tokens: Vec<(u32, String)>) -> Self {
        self.special_tokens = tokens;
        self
    }

    fn present(&mut self, text: &str, kind: ChunkKind, events: &mut Vec<Event>) -> Result<()> {
        let mut rest = text;
        while self.structured
            && !self.verbatim
            && !rest.is_empty()
            && kind != ChunkKind::SpecialToken
        {
            let length = rest.chars().next().unwrap().len_utf8();
            self.feed(&rest[..length], kind, events)?;
            rest = &rest[length..];
        }
        if !rest.is_empty() {
            if self.verbatim {
                self.spans
                    .push(Some(self.consumed..self.consumed + rest.len()));
                self.consumed += rest.len();
                events.push(Event::Content(rest.to_owned()));
            } else {
                self.feed(rest, kind, events)?;
            }
        }
        Ok(())
    }

    fn feed(&mut self, text: &str, kind: ChunkKind, events: &mut Vec<Event>) -> Result<()> {
        self.pending.push_str(text);
        let actions = self.machine.as_mut().unwrap().feed(text, kind);
        self.apply(actions, events)
    }
}

impl<const SPACED: bool> ModelOutput for DsmlOutput<SPACED> {
    type Config = OutputConfig;

    fn new(config: OutputConfig) -> Self {
        Self {
            consumed: 0,
            reasoning_open: config.start == OutputStart::Reasoning,
            spans: vec![],
            machine: Some(OutputParser::new(ParsingOptions {
                parse_tool_calls: !config.tools.is_empty(),
                starts_in_tool_calls: config.start == OutputStart::ToolBody,
                // Helios grammars also support scalar JSON and non-JSON languages.
                parse_json_output: false,
                thinking_initial_stage: (config.start == OutputStart::Reasoning)
                    .then_some(ThinkingInitialStage::ReasoningStart),
                ..ParsingOptions::default()
            })),
            pending: String::new(),
            last_action: OutputAction::Skip,
            call: None,
            strict_tools: config.tools.iter().filter_map(|tool| {
                let f = tool.get("function")?;
                (f["strict"].as_bool() == Some(true)).then(|| f["name"].as_str()).flatten().map(str::to_owned)
            }).collect(),
            calls: 0,
            structured: config.structured,
            verbatim: false,
            special_tokens: Vec::new(),
            last_token: None,
        }
    }

    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        Some(crate::grammar::OutputEnvelope {
            recipient: None,
            delimited_args: None,
            reasoning_end: (config.start == OutputStart::Reasoning).then_some("</think>".into()),
            tool: (!config.tools.is_empty()).then_some(if SPACED {
                ("<｜DSML｜ calls>".into(), "</｜DSML｜ calls>".into())
            } else {
                ("<｜DSML｜tool_calls>".into(), "</｜DSML｜tool_calls>".into())
            }),
            function: None,
            tool_ends_reasoning: false,
            response: None,
            message_close: None,
            tool_body_start: config.start == OutputStart::ToolBody,
        })
    }

    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    fn consumed_bytes(&self) -> usize {
        self.consumed
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        if self.machine.is_none() {
            return Err("output presentation is finished".into());
        }
        let text = match input {
            Input::Token(token) => {
                self.last_token = Some(token);
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        // A completed control token ends its decoded span; clipped stop spans carry no token ID.
        let special = self.last_token.take().and_then(|token| {
            self.special_tokens
                .iter()
                .find(|(id, _)| *id == token)
                .map(|(_, text)| text.clone())
        });
        let plain_kind = if self.special_tokens.is_empty() {
            ChunkKind::Text
        } else {
            ChunkKind::PlainTokens
        };
        let mut events = Vec::new();
        if let Some(marker) = special {
            if !text.ends_with(&marker) {
                return Err("DeepSeek control token does not match decoded text".into());
            }
            let end = text.len() - marker.len();
            self.present(&text[..end], plain_kind, &mut events)?;
            let kind = if marker == "｜DSML｜" && self.call.as_ref().is_some_and(|call| call.literal_quoted) {
                ChunkKind::PlainTokens
            } else { ChunkKind::SpecialToken };
            self.present(&text[end..], kind, &mut events)?;
        } else {
            self.present(text, plain_kind, &mut events)?;
        }
        Ok(events)
    }

    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        let machine = self
            .machine
            .take()
            .ok_or("output presentation is finished")?;
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.pending.clear();
            self.call = None;
            return Ok(vec![]);
        }
        let mut events = Vec::new();
        if !self.verbatim {
            self.apply(machine.finish(), &mut events)?;
        }
        if self.call.take().is_some() && cause == Termination::Eos {
            return Err("incomplete DeepSeek tool call at end of response".into());
        }
        Ok(events)
    }
}

fn validate_arguments(arguments: &str) -> Result<()> {
    struct Arguments;
    impl<'de> Visitor<'de> for Arguments {
        type Value = ();
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a tool argument object with nonempty, unique keys")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<(), M::Error> {
            let mut keys = HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if key.is_empty() || !keys.insert(key) {
                    return Err(serde::de::Error::custom(
                        "tool argument names must be nonempty and unique",
                    ));
                }
                map.next_value::<Value>()?;
            }
            Ok(())
        }
    }
    let mut decoder = serde_json::Deserializer::from_str(arguments);
    decoder
        .deserialize_map(Arguments)
        .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
    decoder
        .end()
        .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
    Ok(())
}

#[cfg(test)]
mod deepseek41_syntax_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    type DeepSeekOutput = DsmlOutput<true>;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn every_utf8_split_preserves_multiple_calls_and_typed_values() {
        let text = "thought</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter></｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = DeepSeekOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert_eq!(
                message["tool_calls"][1]["function"]["arguments"],
                "{\"n\": 3}"
            );
        }
    }
}

#[cfg(test)]
mod deepseek4_syntax_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    type DeepSeekOutput = DsmlOutput<false>;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn every_utf8_split_preserves_multiple_calls_and_typed_values() {
        let text = "thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"n\" string=\"false\">3</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = DeepSeekOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert_eq!(
                message["tool_calls"][1]["function"]["arguments"],
                "{\"n\": 3}"
            );
        }
    }
}

#[cfg(test)]
mod reasoning_close_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;

    /// The reported shape: reasoning, its close delimiter token, a short answer, a
    /// second close delimiter token, and the rest of the answer. The DeepSeek
    /// parser skips a thinking-end token outside reasoning, so no close delimiter
    /// reaches content. A plain-text spelling is plain tokens and stays content.
    fn check<const SPACED: bool>(feed: usize, spelled: bool) {
        let close = (128822, "</think>".to_owned());
        let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools: vec![],
        })
        .with_special_tokens(vec![(128821, "<think>".to_owned()), close.clone()]);
        let mut output = Accumulator::new("close".into());
        let second = if spelled { None } else { Some(close.0) };
        let pieces = [
            (None, "Reason."),
            (Some(close.0), close.1.as_str()),
            (None, "Answer."),
            (second, close.1.as_str()),
            (None, "More."),
        ];
        for (token, text) in pieces {
            if let Some(token) = token {
                output
                    .apply(parser.push(Input::Token(token)).unwrap())
                    .unwrap();
                output
                    .apply(parser.push(Input::Text(text)).unwrap())
                    .unwrap();
            } else if feed == 0 {
                output
                    .apply(parser.push(Input::Text(text)).unwrap())
                    .unwrap();
            } else {
                for character in text.chars() {
                    output
                        .apply(parser.push(Input::Text(&character.to_string())).unwrap())
                        .unwrap();
                }
            }
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let message = output.message();
        assert_eq!(message["reasoning_content"], "Reason.");
        assert_eq!(
            message["content"],
            if spelled { "Answer.</think>More." } else { "Answer.More." }
        );
    }

    #[test]
    fn compact_close_delimiter_tokens_after_reasoning_never_become_content() {
        for feed in 0..2 {
            check::<false>(feed, false);
            check::<false>(feed, true);
        }
    }

    #[test]
    fn spaced_close_delimiter_tokens_after_reasoning_never_become_content() {
        for feed in 0..2 {
            check::<true>(feed, false);
            check::<true>(feed, true);
        }
    }
}

#[cfg(test)]
mod prefixed_tool_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn check<const SPACED: bool>() {
        let separator = if SPACED { " " } else { "" };
        let close = if SPACED {
            "</｜DSML｜ calls>"
        } else {
            "</｜DSML｜tool_calls>"
        };
        let text = format!(
            "\n<｜DSML｜{separator}invoke name=\"lookup\"><｜DSML｜{separator}parameter name=\"city\" string=\"true\">東京</｜DSML｜{separator}parameter></｜DSML｜{separator}invoke>{close}"
        );
        for split in text
            .char_indices()
            .map(|(offset, _)| offset)
            .chain([text.len()])
        {
            let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
                structured: true,
                start: OutputStart::ToolBody,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert!(message.get("reasoning_content").is_none_or(Value::is_null));
        }
    }

    #[test]
    fn compact_tool_body_accepts_every_utf8_split() {
        check::<false>();
    }

    #[test]
    fn spaced_tool_body_accepts_every_utf8_split() {
        check::<true>();
    }
}

#[cfg(test)]
mod retained_literal_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    /// One call whose `string="false"` values are, in order, `values`, between two
    /// `string="true"` parameters. The output is fed in two pieces split at every
    /// character boundary, and then one character at a time.
    fn arguments<const SPACED: bool>(values: &[&str]) -> Result<Vec<Value>> {
        let separator = if SPACED { " " } else { "" };
        let calls = if SPACED { "calls" } else { "tool_calls" };
        let mut text = format!(
            "thought</think><｜DSML｜{separator}{calls}>\n<｜DSML｜{separator}invoke name=\"run\">\n<｜DSML｜{separator}parameter name=\"label\" string=\"true\">a \"b\" \\.</｜DSML｜{separator}parameter>\n"
        );
        for (index, value) in values.iter().enumerate() {
            text.push_str(&format!(
                "<｜DSML｜{separator}parameter name=\"v{index}\" string=\"false\">{value}</｜DSML｜{separator}parameter>\n"
            ));
        }
        text.push_str(&format!(
            "<｜DSML｜{separator}parameter name=\"tail\" string=\"true\">[\"kept\\.\"</｜DSML｜{separator}parameter>\n</｜DSML｜{separator}invoke>\n</｜DSML｜{separator}{calls}>"
        ));
        let characters: Vec<_> = text
            .char_indices()
            .map(|(offset, character)| &text[offset..offset + character.len_utf8()])
            .collect();
        let mut feeds: Vec<Vec<&str>> = text
            .char_indices()
            .map(|(offset, _)| vec![&text[..offset], &text[offset..]])
            .collect();
        feeds.push(characters);
        let mut results = Vec::new();
        for feed in feeds {
            let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"run"}})],
            });
            let mut output = Accumulator::new("request".into());
            for piece in feed {
                output.apply(parser.push(Input::Text(piece))?)?;
            }
            output.apply(parser.finish(Termination::Eos)?)?;
            output.finish()?;
            let message = output.message();
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            let text = message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap();
            results.push(serde_json::from_str(text).expect("arguments are a JSON object"));
        }
        results.dedup();
        assert_eq!(results.len(), 1, "every feed parses alike");
        Ok(results)
    }

    fn check<const SPACED: bool>() {
        // Shell text written as JSON by hand: an invalid escape, an unescaped
        // quote, an unterminated string, trailing text, and an empty value.
        let invalid = [
            r#"["grep -E '[0-9]+\.[0-9]+' a.log"]"#,
            r#"{"command": "sed 's/"old"/new/g'"}"#,
            r#""echo unterminated"#,
            "3 apples",
            "",
        ];
        let parsed = arguments::<SPACED>(&invalid).unwrap();
        assert_eq!(parsed[0]["label"], "a \"b\" \\.");
        for (index, raw) in invalid.iter().enumerate() {
            assert_eq!(parsed[0][format!("v{index}")], json!(raw));
        }
        // A string parameter after a retained value is escaped as before.
        assert_eq!(parsed[0]["tail"], "[\"kept\\.\"");
        // Valid JSON values keep their type, also between and after retained ones.
        let mixed = ["[1, \"a\\\\.b\"]", "nope", " {\"k\": null} ", "true"];
        let parsed = arguments::<SPACED>(&mixed).unwrap();
        assert_eq!(
            parsed[0],
            json!({"label": "a \"b\" \\.", "v0": [1, "a\\.b"], "v1": "nope", "v2": {"k": null}, "v3": true, "tail": "[\"kept\\.\""})
        );
    }

    #[test]
    fn compact_invalid_json_values_are_retained_as_strings() {
        check::<false>();
    }

    #[test]
    fn spaced_invalid_json_values_are_retained_as_strings() {
        check::<true>();
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function":{"name":"write"}})],
        }
    }

    fn envelope(parameters: &str) -> String {
        format!("thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n{parameters}</｜DSML｜invoke>\n</｜DSML｜tool_calls>")
    }

    fn string_parameter(name: &str, value: &str) -> String {
        format!(
            "<｜DSML｜parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜parameter>\n"
        )
    }

    fn arguments(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn finish_arguments(parser: &mut DsmlOutput<false>, output: &mut Accumulator) {
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
    }

    #[test]
    fn a_call_opens_and_publishes_arguments_before_its_envelope_closes() {
        let content = "x".repeat(64);
        let text = envelope(&format!(
            "{}{}",
            string_parameter("path", "a.txt"),
            string_parameter("content", &content)
        ));
        let expected = format!("{{\"path\": \"a.txt\", \"content\": \"{content}\"}}");
        let envelope_close = text.find("</｜DSML｜invoke>").unwrap();
        let mut parser = DsmlOutput::<false>::new(config());
        let mut output = Accumulator::new("stream".into());
        let mut published = String::new();
        let mut began = false;
        let mut ended = false;
        for (at, character) in text.char_indices() {
            let before_close = at < envelope_close;
            for event in parser.push(Input::Text(&character.to_string())).unwrap() {
                if before_close {
                    assert!(
                        !matches!(event, Event::ToolEnd { .. }),
                        "the call ended before its envelope closed"
                    );
                    match &event {
                        Event::ToolBegin { index, name, .. } => {
                            assert_eq!((*index, name.as_str()), (0, "write"));
                            assert!(published.is_empty(), "arguments preceded the call header");
                            began = true;
                        }
                        Event::ToolArguments { text, .. } => published.push_str(text),
                        _ => {}
                    }
                } else if matches!(event, Event::ToolEnd { .. }) {
                    ended = true;
                }
                output.apply(vec![event]).unwrap();
            }
        }
        assert!(began, "the call was announced only when its envelope closed");
        assert!(
            expected.starts_with(&published),
            "published fragments are not a prefix of the arguments: {published}"
        );
        assert!(ended, "the completed call never ended");
        finish_arguments(&mut parser, &mut output);
        let stored = output.message()["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(stored, expected);
    }

    #[test]
    fn published_fragments_reconstruct_the_stored_arguments_at_every_split() {
        let content = "é".repeat(24);
        let text = envelope(&format!(
            "{}{}{}",
            string_parameter("path", "a.txt"),
            string_parameter("content", &content),
            "<｜DSML｜parameter name=\"count\" string=\"false\">42</｜DSML｜parameter>\n"
        ));
        let expected = format!("{{\"path\": \"a.txt\", \"content\": \"{content}\", \"count\": 42}}");
        let invoke_close = text.find("</｜DSML｜invoke>").unwrap();
        for split in text
            .char_indices()
            .map(|(at, _)| at)
            .chain([text.len(), invoke_close])
        {
            let mut parser = DsmlOutput::<false>::new(config());
            let mut output = Accumulator::new("split".into());
            let mut events = parser.push(Input::Text(&text[..split])).unwrap();
            events.extend(parser.push(Input::Text(&text[split..])).unwrap());
            let fragments = arguments(&events);
            let begins = events
                .iter()
                .filter(|event| matches!(event, Event::ToolBegin { .. }))
                .count();
            let ends = events
                .iter()
                .filter(|event| matches!(event, Event::ToolEnd { .. }))
                .count();
            output.apply(events).unwrap();
            finish_arguments(&mut parser, &mut output);
            let stored = output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!((begins, ends), (1, 1), "split {split}");
            assert_eq!(fragments, expected, "split {split}");
            assert_eq!(stored, expected, "split {split}");
        }
        // A push that stops before the invoke close already published a prefix.
        let mut parser = DsmlOutput::<false>::new(config());
        let published = arguments(&parser.push(Input::Text(&text[..invoke_close])).unwrap());
        assert!(!published.is_empty(), "nothing was published before the envelope closed");
        assert!(expected.starts_with(&published), "{published}");
    }

    #[test]
    fn a_rewritten_literal_value_publishes_only_its_final_text() {
        let text = envelope(&format!(
            "{}{}{}",
            string_parameter("label", "a \"b\""),
            "<｜DSML｜parameter name=\"v\" string=\"false\">3 apples</｜DSML｜parameter>\n",
            string_parameter("tail", "x")
        ));
        let tail = text.find("<｜DSML｜parameter name=\"tail\"").unwrap();
        let cut = tail + text[tail..].find('>').unwrap() + 1;
        let mut parser = DsmlOutput::<false>::new(config());
        let mut events = parser.push(Input::Text(&text[..cut])).unwrap();
        let published = arguments(&events);
        assert!(
            published.contains("\"v\": \"3 apples\""),
            "the retained value was not published when the next parameter opened: {published}"
        );
        assert!(!published.contains("\"v\": 3 apples"), "{published}");
        assert!(!events.iter().any(|event| matches!(event, Event::ToolEnd { .. })));
        events.extend(parser.push(Input::Text(&text[cut..])).unwrap());
        assert_eq!(
            serde_json::from_str::<Value>(&arguments(&events)).unwrap(),
            json!({"label": "a \"b\"", "v": "3 apples", "tail": "x"})
        );
    }

    #[test]
    fn a_truncated_announced_call_is_omitted_from_the_stored_message() {
        for (parameters, cut_at, publishes) in [
            (
                string_parameter("content", &"x".repeat(32)),
                "</｜DSML｜parameter>",
                true,
            ),
            (String::new(), ">\n</｜DSML｜invoke>", false),
        ] {
            let text = envelope(&parameters);
            let cut = text.find(cut_at).unwrap();
            for cause in [
                Termination::OutputLimit,
                Termination::UserStop,
                Termination::ExecutionError,
            ] {
                let mut parser = DsmlOutput::<false>::new(config());
                let mut output = Accumulator::new("truncated".into());
                let events = parser.push(Input::Text(&text[..cut])).unwrap();
                assert!(
                    events.iter().any(|event| matches!(event, Event::ToolBegin { index: 0, name, .. } if name == "write")),
                    "the call name was never announced"
                );
                assert_eq!(!arguments(&events).is_empty(), publishes, "{cut_at}");
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, Event::ToolEnd { .. }))
                );
                output.apply(events).unwrap();
                output.apply(parser.finish(cause).unwrap()).unwrap();
                output.discard_unfinished_call();
                output.finish().unwrap();
                assert!(output.message().get("tool_calls").is_none(), "{cause:?}");
            }
        }
    }

    #[test]
    fn dsml_truncated_second_call_keeps_the_completed_first_call() {
        let text = "thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"path\" string=\"true\">a.txt</｜DSML｜parameter></｜DSML｜invoke>\n<｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"path\" string=\"true\">b";
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::ExecutionError,
        ] {
            let mut parser = DsmlOutput::<false>::new(config());
            let mut output = Accumulator::new("two_calls".into());
            output.apply(parser.push(Input::Text(text)).unwrap()).unwrap();
            output
                .apply(parser.finish(cause).unwrap())
                .unwrap();
            output.discard_unfinished_call();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought", "{cause:?}");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1, "{cause:?}");
            assert_eq!(calls[0]["function"]["arguments"], "{\"path\": \"a.txt\"}");
        }
    }
}

#[cfg(test)]
mod rejection_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use serde_json::json;

    fn parser() -> DsmlOutput<false> {
        DsmlOutput::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"type":"function", "function":{"name":"write"}})],
        })
    }

    #[test]
    fn end_of_sequence_inside_an_announced_call_is_an_error() {
        let mut parser = parser();
        let events = parser.push(Input::Text(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"q\" string=\"true\">par",
        )).unwrap();
        assert!(events.iter().any(|event| matches!(event, Event::ToolBegin { .. })));
        assert!(events.iter().any(|event| matches!(event, Event::ToolArguments { .. })));
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn a_rejected_argument_object_fails_after_its_fragments_are_published() {
        let text = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"q\" string=\"true\">a</｜DSML｜parameter><｜DSML｜parameter name=\"q\" string=\"true\">b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let first_value = text.find("</｜DSML｜parameter>").unwrap() + "</｜DSML｜parameter>".len();
        let mut parser = parser();
        let events = parser.push(Input::Text(&text[..first_value])).unwrap();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::ToolBegin { index: 0, name, .. } if name == "write")),
            "the call name was never announced"
        );
        assert!(
            events.iter().any(|event| matches!(event, Event::ToolArguments { text, .. } if !text.is_empty())),
            "no argument fragment was published before the rejection"
        );
        let err = parser.push(Input::Text(&text[first_value..])).unwrap_err();
        assert!(err.to_string().contains("unique"), "{err}");
    }
}
