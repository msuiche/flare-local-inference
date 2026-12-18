/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Incremental think/tool envelopes with statically selected model payload syntax.

use super::{Event, Input, ModelOutput, Progress, ReasoningParser, Termination, ToolCallParser};
use crate::Result;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputStart {
    RecipientHeader,
    RecipientFrame,
    Content,
    Reasoning,
    ToolBody,
}

#[derive(Clone)]
pub struct OutputConfig {
    pub structured: bool,
    pub start: OutputStart,
    pub tools: Vec<Value>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Candidate {
    Complete(Vec<(String, String)>),
    InJsonString,
    /// Apparent closing tag appeared inside an open non-JSON argument value.
    IncompleteValue,
}

pub trait ToolDialect {
    const NAME: &'static str;
    const TRIM_NEWLINES: bool;
    const OPEN: &'static str;
    const CLOSE: &'static str;
    const FUNCTION: Option<(&'static str, &'static str)> = None;
    const TOOL_ENDS_REASONING: bool = false;
    /// True when the entire tool body is a single JSON value, so `TaggedTools` tracks
    /// JSON string boundaries incrementally in O(n) rather than rescanning from byte 0.
    const JSON_BODY: bool = false;
    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>>;
    /// Evaluates whether `body` before a candidate closing tag completes a call,
    /// sits inside an open JSON string (`Candidate::InJsonString`), or sits inside
    /// an open non-JSON argument value (`Candidate::IncompleteValue`).
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse(body, tools).map(Candidate::Complete)
    }
    /// Advances linearly across an open non-JSON argument value after
    /// `Candidate::IncompleteValue`. Returns `Ok(advance)` when a value-ending
    /// boundary appears at `tail[..advance]` (resuming closer scanning at
    /// `tail[advance..]`), or `Err(safe_advance)` to advance `search_from` past
    /// bytes that cannot start a value-ending boundary and wait for more input.
    fn scan_value_end(_tail: &str) -> std::result::Result<usize, usize> {
        Ok(0)
    }
    /// Parse an unclosed call body at natural end-of-sequence (`Termination::Eos`).
    /// Accepts only structurally complete, self-delimited, non-strict calls.
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>>;
    /// Whether text beginning with `OPEN` or the function opener starts a call
    /// rather than mentioning the tag in prose; `None` until more text decides.
    fn starts_call(_text: &str) -> Option<bool> {
        Some(true)
    }
}

pub struct ThinkReasoning<D: ToolDialect> {
    dialect: std::marker::PhantomData<D>,
    buffer: String,
    open: String,
    close: String,
    tool_open: String,
    trim_newlines: usize,
    tools: bool,
    trim_wrap: bool,
    tool_ends_reasoning: bool,
    tool_undecided: bool,
    finishing: bool,
    /// Delimiters with a token count only at `offsets`; other spellings are text.
    open_token: bool,
    close_token: bool,
    /// Ascending byte offsets, in the composer's concatenated text, where a
    /// delimiter token's text begins. Buffers hold plain text because tool dialects
    /// and logprob spans index it directly, so token identity sits beside the text
    /// instead of as an escaped sentinel in it. Every unparsed byte lies at or after
    /// `received` minus the three buffer lengths; offsets below that are dropped.
    offsets: Vec<usize>,
    /// Composer byte offset of the end of `buffer`.
    end: usize,
}
impl<D: ToolDialect> ThinkReasoning<D> {
    fn find_delimiter(&self, text: &str, start: usize, close: bool) -> Option<usize> {
        let (marker, token) = if close {
            (&self.close, self.close_token)
        } else {
            (&self.open, self.open_token)
        };
        if !token {
            return text.find(marker.as_str());
        }
        self.offsets
            .iter()
            .filter_map(|offset| offset.checked_sub(start))
            .find(|&at| {
                text.get(at..)
                    .is_some_and(|rest| rest.starts_with(marker.as_str()))
            })
    }
    fn without_open(&self, text: &str, start: usize) -> String {
        if !self.tool_ends_reasoning {
            return text.to_owned();
        }
        if !self.open_token {
            return text.replace(&self.open, "");
        }
        let mut kept = String::with_capacity(text.len());
        let mut from = 0;
        for at in self
            .offsets
            .iter()
            .filter_map(|offset| offset.checked_sub(start))
        {
            if at >= from
                && text
                    .get(at..)
                    .is_some_and(|rest| rest.starts_with(&self.open))
            {
                kept.push_str(&text[from..at]);
                from = at + self.open.len();
            }
        }
        kept.push_str(&text[from..]);
        kept
    }
}
impl<D: ToolDialect> ReasoningParser for ThinkReasoning<D> {
    fn push(&mut self, input: Input<'_>) -> Result<Progress> {
        let Input::Text(text) = input else {
            return Ok(Progress::default());
        };
        self.buffer.push_str(text);
        while self.trim_newlines > 0 && !self.buffer.is_empty() {
            if self.buffer.starts_with('\n') {
                self.buffer.remove(0);
                self.trim_newlines -= 1;
            } else {
                self.trim_newlines = 0;
            }
        }
        let start = self.end - self.buffer.len();
        let mut progress = Progress::default();
        let mut boundary = self
            .find_delimiter(&self.buffer, start, true)
            .map(|at| (at, self.close.len()));
        let mut undecided = None;
        if self.tools && self.tool_ends_reasoning && !self.tool_open.is_empty() {
            for (at, _) in self.buffer.match_indices(self.tool_open.as_str()) {
                if boundary.is_some_and(|(end, _)| end < at) {
                    break;
                }
                match D::starts_call(&self.buffer[at..]) {
                    Some(false) => continue,
                    None if !self.finishing => {
                        undecided = Some(at);
                        boundary = None;
                    }
                    _ => boundary = Some((at, 0)),
                }
                break;
            }
        }
        self.tool_undecided = undecided.is_some();
        if let Some((end, consumed)) = boundary {
            let text = &self.buffer[..end];
            let text = if self.trim_wrap {
                text.strip_suffix('\n').unwrap_or(text)
            } else {
                text
            };
            let text = self.without_open(text, start);
            if !text.is_empty() {
                progress.events.push(Event::Reasoning(text));
            }
            self.buffer.drain(..end + consumed);
            progress.remainder = Some(std::mem::take(&mut self.buffer));
        } else {
            // Token delimiters arrive whole; only the newline they would trim is held.
            let mut hold = if self.close_token {
                usize::from(self.trim_wrap && self.buffer.ends_with('\n'))
            } else {
                partial_marker(&self.buffer, &[&self.close, &format!("\n{}", self.close)])
            };
            if self.tool_ends_reasoning {
                if !self.open_token {
                    hold = hold.max(partial_marker(&self.buffer, &[&self.open]));
                }
                if self.tools && !self.tool_open.is_empty() {
                    hold = hold.max(partial_marker(&self.buffer, &[self.tool_open.as_str()]));
                }
            }
            if let Some(at) = undecided {
                let line = self.buffer[..at].trim_end_matches('\n').len();
                hold = hold.max(self.buffer.len() - line);
            }
            let visible = self.buffer.len() - hold;
            let text = self.without_open(&self.buffer[..visible], start);
            self.buffer.drain(..visible);
            if !text.is_empty() {
                progress.events.push(Event::Reasoning(text));
            }
        }
        Ok(progress)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        let text = std::mem::take(&mut self.buffer);
        Ok(
            if text.is_empty()
                || matches!(cause, Termination::Cancelled | Termination::ExecutionError)
            {
                vec![]
            } else {
                vec![Event::Reasoning(text)]
            },
        )
    }
}

pub struct TaggedTools<D: ToolDialect> {
    dialect: std::marker::PhantomData<D>,
    buffer: String,
    close: String,
    search_from: usize,
    in_json_string: bool,
    in_value: bool,
    escaped: bool,
    confirmed: bool,
    outer_closed: bool,
    tools: Arc<[Value]>,
    index: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EosDecision {
    Omit,
    Reject,
    ParseEos,
}

fn advance_json_string(bytes: &[u8], in_string: &mut bool, escaped: &mut bool) {
    for &b in bytes {
        if *escaped {
            *escaped = false;
        } else if *in_string && b == b'\\' {
            *escaped = true;
        } else if b == b'"' {
            *in_string = !*in_string;
        }
    }
}

fn miss_search_cursor(buffer: &str, search_from: usize, max_close: usize) -> usize {
    let idx = crate::floor_char_boundary(
        buffer,
        buffer.len().saturating_sub(max_close.saturating_sub(1)),
    );
    search_from.max(idx)
}

fn select_candidate(
    outer: Option<usize>,
    outer_len: usize,
    inner: Option<usize>,
    inner_len: usize,
) -> Option<(usize, usize, bool)> {
    let mut candidate = outer.map(|at| (at, at + outer_len, true));
    if let Some(at) = inner
        && candidate.is_none_or(|(end, _, _)| at < end)
    {
        candidate = Some((at + inner_len, at + inner_len, false));
    }
    candidate
}

impl<D: ToolDialect> TaggedTools<D> {
    fn eos_decision(&self, cause: Termination) -> EosDecision {
        if matches!(
            cause,
            Termination::Cancelled
                | Termination::ExecutionError
                | Termination::UserStop
                | Termination::ProtocolStop
                | Termination::OutputLimit
        ) {
            EosDecision::Omit
        } else if !self.confirmed || self.in_json_string || self.in_value {
            EosDecision::Reject
        } else {
            EosDecision::ParseEos
        }
    }
    fn emit_calls(&self, calls: Vec<(String, String)>) -> Vec<Event> {
        let mut events = Vec::with_capacity(calls.len() * 3);
        for (offset, (name, arguments)) in calls.into_iter().enumerate() {
            let index = self.index + offset;
            events.push(Event::ToolBegin {
                index,
                name,
                id: None,
            });
            events.push(Event::ToolArguments {
                index,
                text: arguments,
            });
            events.push(Event::ToolEnd { index });
        }
        events
    }
    fn incomplete_error() -> crate::Error {
        let mut message = String::with_capacity(21 + D::NAME.len());
        message.push_str("incomplete ");
        message.push_str(D::NAME);
        message.push_str(" tool call");
        message.into()
    }
}
impl<D: ToolDialect> ToolCallParser for TaggedTools<D> {
    fn push(&mut self, input: Input<'_>) -> Result<Progress> {
        let Input::Text(text) = input else {
            return Ok(Progress::default());
        };
        self.buffer.push_str(text);
        if self.buffer.len() > 1024 * 1024 {
            return Err("tool call exceeds the 1 MiB parser bound".into());
        }
        let calls = loop {
            if self.in_json_string {
                while self.search_from < self.buffer.len() {
                    let b = self.buffer.as_bytes()[self.search_from];
                    self.search_from += 1;
                    if self.escaped {
                        self.escaped = false;
                    } else if b == b'\\' {
                        self.escaped = true;
                    } else if b == b'"' {
                        self.in_json_string = false;
                        break;
                    }
                }
                if self.in_json_string {
                    return Ok(Progress::default());
                }
            }
            if self.in_value {
                match D::scan_value_end(&self.buffer[self.search_from..]) {
                    Ok(advance) => {
                        self.search_from += advance;
                        self.in_value = false;
                    }
                    Err(advance) => {
                        self.search_from += advance;
                        return Ok(Progress::default());
                    }
                }
            }
            let tail = &self.buffer[self.search_from..];
            let (inner, inner_len) = match D::FUNCTION {
                Some((_, close)) => (tail.find(close), close.len()),
                None => (None, 0),
            };
            let Some((end, consumed, outer_closed)) = select_candidate(
                tail.find(self.close.as_str()),
                self.close.len(),
                inner,
                inner_len,
            ) else {
                let next = miss_search_cursor(
                    &self.buffer,
                    self.search_from,
                    self.close.len().max(inner_len),
                );
                if D::JSON_BODY && next > self.search_from {
                    advance_json_string(
                        &self.buffer.as_bytes()[self.search_from..next],
                        &mut self.in_json_string,
                        &mut self.escaped,
                    );
                }
                self.search_from = next;
                if self.in_json_string {
                    continue;
                }
                return Ok(Progress::default());
            };
            let prev = self.search_from;
            let end = prev + end;
            self.search_from = prev + consumed;
            if D::JSON_BODY {
                advance_json_string(
                    &self.buffer.as_bytes()[prev..end],
                    &mut self.in_json_string,
                    &mut self.escaped,
                );
                if self.in_json_string {
                    // Advance across the skipped delimiter bytes too so `(in_json_string, escaped)`
                    // remains exact at `self.search_from` even if `self.close` contains `\` or `"`.
                    advance_json_string(
                        &self.buffer.as_bytes()[end..self.search_from],
                        &mut self.in_json_string,
                        &mut self.escaped,
                    );
                    continue;
                }
            }
            match D::parse_candidate(&self.buffer[..end], &self.tools)? {
                Candidate::Complete(calls) => {
                    self.buffer.drain(..self.search_from);
                    self.search_from = 0;
                    self.in_json_string = false;
                    self.in_value = false;
                    self.escaped = false;
                    self.outer_closed = outer_closed;
                    break calls;
                }
                Candidate::InJsonString => self.in_json_string = true,
                Candidate::IncompleteValue => self.in_value = true,
            }
        };
        Ok(Progress {
            events: self.emit_calls(calls),
            remainder: Some(std::mem::take(&mut self.buffer)),
        })
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        let decision = self.eos_decision(cause);
        let body = std::mem::take(&mut self.buffer);
        self.search_from = 0;
        self.in_json_string = false;
        self.in_value = false;
        self.escaped = false;
        match decision {
            EosDecision::Omit => Ok(vec![]),
            EosDecision::Reject => Err(Self::incomplete_error()),
            EosDecision::ParseEos => {
                let calls = D::parse_eos(&body, &self.tools)?;
                Ok(self.emit_calls(calls))
            }
        }
    }
}

enum Mode {
    Verbatim,
    Content,
    Reasoning,
    Tool,
}

pub struct TaggedOutput<D: ToolDialect> {
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    reasoning_enabled: bool,
    initial_close: bool,
    mode: Mode,
    structured: bool,
    outer_tool_pending: bool,
    buffer: String,
    trim_newlines: usize,
    tools: Arc<[Value]>,
    tool_open: String,
    tool_close: String,
    reasoning: ThinkReasoning<D>,
    tool: Option<TaggedTools<D>>,
    calls: usize,
    finishing: bool,
    delimiter_tokens: Vec<(u32, String)>,
    pending_delimiters: VecDeque<String>,
    pending_text: String,
}
impl<D: ToolDialect> TaggedOutput<D> {
    pub fn reasoning_open(&self) -> bool {
        matches!(self.mode, Mode::Reasoning) && !self.reasoning.tool_undecided
    }

    /// Override the tool envelope delimiters for dialects whose tags come from the contract.
    pub fn with_tool_delimiters(mut self, open: &str, close: &str) -> Self {
        self.tool_open = open.to_owned();
        self.tool_close = close.to_owned();
        self.reasoning.tool_open = open.to_owned();
        if let Some(tool) = &mut self.tool {
            tool.close = close.to_owned();
        }
        self
    }

    /// `control_tokens` lists delimiters that occupy one tokenizer token; those
    /// count only where generated as that token.
    pub fn with_reasoning(
        mut self,
        syntax: Option<&crate::model::contract::ReasoningParser>,
        control_tokens: &[(u32, String)],
    ) -> Self {
        self.reasoning_enabled = syntax.is_some();
        if let Some(syntax) = syntax {
            self.reasoning.open.clone_from(&syntax.open);
            self.reasoning.close.clone_from(&syntax.close);
            self.initial_close = matches!(self.mode, Mode::Content)
                && syntax.kind == crate::model::contract::ReasoningParserKind::MmThink;
            self.delimiter_tokens = control_tokens
                .iter()
                .filter(|(_, marker)| *marker == syntax.open || *marker == syntax.close)
                .cloned()
                .collect();
            self.reasoning.open_token =
                self.delimiter_tokens.iter().any(|(_, m)| *m == syntax.open);
            self.reasoning.close_token = self
                .delimiter_tokens
                .iter()
                .any(|(_, m)| *m == syntax.close);
        }
        self.reasoning.trim_wrap = syntax.is_some_and(|s| s.wrapping_newlines > 0);
        self.reasoning.tool_ends_reasoning = !self.tool_open.is_empty()
            && syntax.is_some_and(|s| s.terminal_markers.iter().any(|m| m == &self.tool_open));
        self
    }
}
impl<D: ToolDialect> ModelOutput for TaggedOutput<D> {
    type Config = OutputConfig;
    fn new(config: OutputConfig) -> Self {
        let tools = !config.tools.is_empty();
        let definitions: Arc<[Value]> = config.tools.into();
        Self {
            received: 0,
            spans: vec![],
            reasoning_enabled: true,
            initial_close: false,
            mode: match config.start {
                OutputStart::Content
                | OutputStart::RecipientHeader
                | OutputStart::RecipientFrame => Mode::Content,
                OutputStart::Reasoning => Mode::Reasoning,
                OutputStart::ToolBody => Mode::Tool,
            },
            structured: config.structured,
            outer_tool_pending: false,
            buffer: String::new(),
            trim_newlines: 0,
            tools: definitions.clone(),
            tool_open: D::OPEN.to_owned(),
            tool_close: D::CLOSE.to_owned(),
            reasoning: ThinkReasoning {
                buffer: String::new(),
                open: "<think>".into(),
                close: "</think>".into(),
                tool_open: D::OPEN.to_owned(),
                trim_newlines: 0,
                tools,
                trim_wrap: D::TRIM_NEWLINES,
                tool_ends_reasoning: D::TOOL_ENDS_REASONING,
                tool_undecided: false,
                finishing: false,
                dialect: std::marker::PhantomData,
                open_token: false,
                close_token: false,
                offsets: vec![],
                end: 0,
            },
            tool: (config.start == OutputStart::ToolBody).then(|| TaggedTools {
                dialect: std::marker::PhantomData,
                buffer: String::new(),
                close: D::CLOSE.to_owned(),
                search_from: 0,
                in_json_string: false,
                in_value: false,
                escaped: false,
                confirmed: true,
                outer_closed: false,
                tools: definitions,
                index: 0,
            }),
            calls: 0,
            finishing: false,
            delimiter_tokens: vec![],
            pending_delimiters: VecDeque::new(),
            pending_text: String::new(),
        }
    }
    #[cfg(feature = "server")]
    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        Some(crate::grammar::OutputEnvelope {
            recipient: None,
            delimited_args: None,
            reasoning_end: (config.start == OutputStart::Reasoning).then_some("</think>".into()),
            tool: (!config.tools.is_empty()).then_some((D::OPEN.into(), D::CLOSE.into())),
            function: D::FUNCTION,
            tool_ends_reasoning: D::TOOL_ENDS_REASONING,
            response: None,
            message_close: None,
            tool_body_start: config.start == OutputStart::ToolBody,
        })
    }
    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    fn consumed_bytes(&self) -> usize {
        // Nested reasoning/tool buffers cannot become content, even before their close marker.
        self.received - self.buffer.len()
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(token) => {
                if let Some((_, marker)) = self.delimiter_tokens.iter().find(|(id, _)| *id == token)
                {
                    self.pending_delimiters.push_back(marker.clone());
                    return Ok(vec![]);
                }
                return match self.mode {
                    Mode::Reasoning => self.reasoning.push(input).map(|p| p.events),
                    Mode::Tool => self.tool.as_mut().unwrap().push(input).map(|p| p.events),
                    _ => Ok(vec![]),
                };
            }
            Input::Text(text) => text,
        };
        // A token precedes its text, possibly by several pushes.
        self.pending_text.push_str(text);
        let mut output = Vec::new();
        while let Some(marker) = self.pending_delimiters.front() {
            let Some(at) = self.pending_text.find(marker.as_str()) else {
                let visible =
                    self.pending_text.len() - partial_marker(&self.pending_text, &[marker]);
                let text: String = self.pending_text.drain(..visible).collect();
                output.extend(self.parse(&text)?);
                return Ok(output);
            };
            let end = at + marker.len();
            self.reasoning.offsets.push(self.received + at);
            self.pending_delimiters.pop_front();
            let text: String = self.pending_text.drain(..end).collect();
            output.extend(self.parse(&text)?);
        }
        let text = std::mem::take(&mut self.pending_text);
        output.extend(self.parse(&text)?);
        let unparsed = self.buffer.len()
            + self.reasoning.buffer.len()
            + self.tool.as_ref().map_or(0, |tool| tool.buffer.len());
        let floor = self.received.saturating_sub(unparsed);
        self.reasoning.offsets.retain(|&offset| offset >= floor);
        Ok(output)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.pending_delimiters.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.pending_text.clear();
            self.buffer.clear();
            return match self.mode {
                Mode::Reasoning => self.reasoning.finish(cause),
                Mode::Tool => self.tool.as_mut().unwrap().finish(cause),
                _ => Ok(vec![]),
            };
        }
        self.finishing = true;
        self.reasoning.finishing = true;
        let mut output = self.push(Input::Text(""))?;
        match self.mode {
            Mode::Reasoning => output.extend(self.reasoning.finish(cause)?),
            Mode::Tool => {
                let events = self.tool.as_mut().unwrap().finish(cause)?;
                self.calls += events
                    .iter()
                    .filter(|event| matches!(event, Event::ToolBegin { .. }))
                    .count();
                output.extend(events);
            }
            _ => {
                let start = self.received - self.buffer.len();
                let text = std::mem::take(&mut self.buffer);
                if !text.is_empty() {
                    self.spans.push(Some(start..start + text.len()));
                    output.push(Event::Content(text));
                }
            }
        }
        Ok(output)
    }
}

impl<D: ToolDialect> TaggedOutput<D> {
    fn parse(&mut self, text: &str) -> Result<Vec<Event>> {
        self.received += text.len();
        self.buffer.push_str(text);
        let mut output = Vec::new();
        loop {
            while self.trim_newlines > 0 {
                if self.buffer.is_empty() {
                    return Ok(output);
                }
                if self.buffer.starts_with('\n') {
                    self.buffer.remove(0);
                    self.trim_newlines -= 1;
                } else {
                    self.trim_newlines = 0;
                }
            }
            match self.mode {
                Mode::Verbatim => {
                    let start = self.received - self.buffer.len();
                    let text = std::mem::take(&mut self.buffer);
                    if !text.is_empty() {
                        self.spans.push(Some(start..start + text.len()));
                        output.push(Event::Content(text));
                    }
                    return Ok(output);
                }
                Mode::Reasoning | Mode::Tool => {
                    let text = std::mem::take(&mut self.buffer);
                    let reasoning = matches!(self.mode, Mode::Reasoning);
                    let progress = if reasoning {
                        self.reasoning.end = self.received;
                        self.reasoning.push(Input::Text(&text))?
                    } else {
                        self.tool.as_mut().unwrap().push(Input::Text(&text))?
                    };
                    self.calls += progress
                        .events
                        .iter()
                        .filter(|event| matches!(event, Event::ToolBegin { .. }))
                        .count();
                    output.extend(progress.events);
                    let Some(remainder) = progress.remainder else {
                        return Ok(output);
                    };
                    self.buffer = remainder;
                    self.mode = Mode::Content;
                    if reasoning {
                        self.trim_newlines = if self.reasoning.trim_wrap { 2 } else { 0 };
                    } else {
                        let outer_closed =
                            self.tool.as_ref().is_some_and(|tool| tool.outer_closed);
                        self.tool = None;
                        self.outer_tool_pending = D::FUNCTION.is_some() && !outer_closed;
                    }
                }
                Mode::Content => {
                    if self.initial_close {
                        let start = self.received - self.buffer.len();
                        if self.buffer.is_empty()
                            || (!self.reasoning.close_token
                                && self.reasoning.close.starts_with(&self.buffer)
                                && self.buffer.len() < self.reasoning.close.len())
                        {
                            return Ok(output);
                        }
                        self.initial_close = false;
                        if self.reasoning.find_delimiter(&self.buffer, start, true) == Some(0) {
                            self.buffer.drain(..self.reasoning.close.len());
                            continue;
                        }
                    }
                    if self.outer_tool_pending {
                        let text = self.buffer.trim_start();
                        if text.is_empty()
                            || (self.tool_close.starts_with(text) && text.len() < self.tool_close.len())
                            || D::FUNCTION.is_some_and(|(open, _)| {
                                open.starts_with(text) && text.len() < open.len()
                            })
                        {
                            return Ok(output);
                        }
                        self.outer_tool_pending = false;
                        if !self.tool_close.is_empty() && text.starts_with(self.tool_close.as_str()) {
                            let at = self.buffer.find(self.tool_close.as_str()).unwrap();
                            self.buffer.drain(..at + self.tool_close.len());
                            continue;
                        }
                        if D::FUNCTION.is_some_and(|(open, _)| text.starts_with(open)) {
                            let whitespace = self.buffer.len() - text.len();
                            self.buffer.drain(..whitespace);
                        }
                    }
                    let start = self.received - self.buffer.len();
                    if self.structured {
                        let text = self.buffer.trim_start();
                        if text.is_empty() {
                            return Ok(output);
                        }
                        let markers = [
                            self.tool_open.as_str(),
                            self.tool_close.as_str(),
                            D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                            if self.reasoning.close_token {
                                ""
                            } else {
                                self.reasoning.close.as_str()
                            },
                        ];
                        let control = markers
                            .iter()
                            .filter(|marker| !marker.is_empty())
                            .any(|marker| text.starts_with(marker) || marker.starts_with(text))
                            || (self.reasoning.close_token
                                && self.reasoning.find_delimiter(&self.buffer, start, true)
                                    == Some(self.buffer.len() - text.len()));
                        if !control {
                            self.mode = Mode::Verbatim;
                            continue;
                        }
                    }
                    // Reasoning consumes the first close delimiter. A later one that
                    // arrives as its delimiter token is protocol markup as well, so it
                    // is dropped instead of becoming answer text. An opener before it
                    // takes precedence because that envelope owns the delimiter.
                    if (self.reasoning.tool_ends_reasoning || self.reasoning.close_token)
                        && let Some(at) = self.reasoning.find_delimiter(&self.buffer, start, true)
                    {
                        let earlier = self
                            .reasoning
                            .find_delimiter(&self.buffer, start, false)
                            .is_some_and(|opener| opener < at)
                            || (!self.tools.is_empty()
                                && [
                                    self.tool_open.as_str(),
                                    D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                                ]
                                .iter()
                                .filter(|marker| !marker.is_empty())
                                .flat_map(|marker| self.buffer[..at].match_indices(marker))
                                .any(|(open, _)| {
                                    D::starts_call(&self.buffer[open..]) != Some(false)
                                }));
                        if !earlier {
                            let prefix: String = self.buffer.drain(..at).collect();
                            self.buffer.drain(..self.reasoning.close.len());
                            if !prefix.is_empty() {
                                self.spans.push(Some(start..start + prefix.len()));
                                output.push(Event::Content(prefix));
                            }
                            continue;
                        }
                    }
                    let mut marker = self
                        .reasoning_enabled
                        .then(|| self.reasoning.find_delimiter(&self.buffer, start, false))
                        .flatten()
                        .map(|at| (at, false));
                    let mut bare_function = false;
                    let mut confirmed = true;
                    let mut undecided = None;
                    if !self.tools.is_empty() && !self.tool_open.is_empty() {
                        let mut openers: Vec<_> = self
                            .buffer
                            .match_indices(self.tool_open.as_str())
                            .chain(
                                D::FUNCTION
                                    .into_iter()
                                    .flat_map(|(open, _)| self.buffer.match_indices(open)),
                            )
                            .collect();
                        openers.sort_unstable();
                        for (at, opener) in openers {
                            if marker.is_some_and(|(first, _)| first < at) {
                                break;
                            }
                            match D::starts_call(&self.buffer[at..]) {
                                Some(false) => continue,
                                None if !self.finishing => undecided = Some(at),
                                decision => {
                                    marker = Some((at, true));
                                    bare_function = opener != self.tool_open.as_str();
                                    confirmed = decision == Some(true);
                                }
                            }
                            break;
                        }
                    }
                    if let Some((at, tool)) = marker {
                        let prefix = &self.buffer[..at];
                        let prefix = if tool && D::TRIM_NEWLINES {
                            if self.calls == 0 {
                                prefix.strip_suffix("\n\n").unwrap_or(prefix)
                            } else {
                                prefix.strip_suffix('\n').unwrap_or(prefix)
                            }
                        } else {
                            prefix
                        };
                        if !prefix.is_empty() {
                            let start = self.received - self.buffer.len();
                            self.spans.push(Some(start..start + prefix.len()));
                            output.push(Event::Content(prefix.to_owned()));
                        }
                        self.buffer.drain(
                            ..at + if bare_function {
                                0
                            } else if tool {
                                self.tool_open.len()
                            } else {
                                self.reasoning.open.len()
                            },
                        );
                        self.mode = if tool { Mode::Tool } else { Mode::Reasoning };
                        if tool {
                            self.tool = Some(TaggedTools {
                                dialect: std::marker::PhantomData,
                                buffer: String::new(),
                                close: self.tool_close.clone(),
                                search_from: 0,
                                in_json_string: false,
                                in_value: false,
                                escaped: false,
                                confirmed,
                                outer_closed: false,
                                tools: self.tools.clone(),
                                index: self.calls,
                            });
                        } else {
                            self.reasoning = ThinkReasoning {
                                dialect: std::marker::PhantomData,
                                buffer: String::new(),
                                open: self.reasoning.open.clone(),
                                close: self.reasoning.close.clone(),
                                tool_open: self.tool_open.clone(),
                                trim_newlines: u8::from(self.reasoning.trim_wrap) as usize,
                                trim_wrap: self.reasoning.trim_wrap,
                                tool_ends_reasoning: self.reasoning.tool_ends_reasoning,
                                tool_undecided: false,
                                tools: !self.tools.is_empty(),
                                finishing: self.finishing,
                                open_token: self.reasoning.open_token,
                                close_token: self.reasoning.close_token,
                                offsets: std::mem::take(&mut self.reasoning.offsets),
                                end: self.received,
                            };
                        }
                    } else {
                        let newline = format!("\n{}", self.tool_open);
                        let double_newline = format!("\n\n{}", self.tool_open);
                        let mut markers = vec![];
                        if self.reasoning_enabled && !self.reasoning.open_token {
                            markers.push(self.reasoning.open.as_str());
                        }
                        if !self.tools.is_empty() && !self.tool_open.is_empty() {
                            markers.extend([self.tool_open.as_str(), &double_newline, &newline]);
                        }
                        let mut hold = partial_marker(&self.buffer, &markers);
                        if self.reasoning.tool_ends_reasoning && !self.reasoning.close_token {
                            hold = hold.max(partial_marker(
                                &self.buffer,
                                &[self.reasoning.close.as_str()],
                            ));
                        }
                        if !self.tools.is_empty()
                            && let Some((open, _)) = D::FUNCTION
                        {
                            hold = hold.max(partial_marker(
                                &self.buffer,
                                &[open, self.tool_close.as_str()],
                            ));
                        }
                        if let Some(at) = undecided {
                            hold = hold.max(
                                self.buffer.len() - self.buffer[..at].trim_end_matches('\n').len(),
                            );
                        }
                        let start = self.received - self.buffer.len();
                        let text: String = self.buffer.drain(..self.buffer.len() - hold).collect();
                        if !text.is_empty() {
                            self.spans.push(Some(start..start + text.len()));
                            output.push(Event::Content(text));
                        }
                        return Ok(output);
                    }
                }
            }
        }
    }
}

pub(super) fn partial_marker(text: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for marker in markers {
        let mut len = text.len().min(marker.len().saturating_sub(1));
        while len > best {
            if marker.is_char_boundary(len) && text.ends_with(&marker[..len]) {
                best = len;
                break;
            }
            len -= 1;
        }
    }
    best
}

/// Insertion-ordered argument map that preserves raw JSON tokens.
pub(super) struct RawArguments(Vec<(String, Box<serde_json::value::RawValue>)>);

impl RawArguments {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.0.iter().any(|(k, _)| k == key)
    }
    pub(super) fn insert(&mut self, key: String, value: Box<serde_json::value::RawValue>) {
        self.0.push((key, value));
    }
    pub(super) fn insert_value(&mut self, key: String, value: &Value) -> Result<()> {
        let raw = serde_json::value::to_raw_value(value).map_err(|error| {
            crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error))
        })?;
        self.0.push((key, raw));
        Ok(())
    }
    pub(super) fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error)).into()
        })
    }
}

impl serde::Serialize for RawArguments {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Preserve exact raw JSON tokens (such as >64-bit integers) on strict non-string scalars.
pub(super) fn strict_nonstring_raw(
    raw: &str,
    schema: Option<&Value>,
) -> Option<Box<serde_json::value::RawValue>> {
    let kinds = schema?.get("type")?;
    let is_nonstring = kinds.as_str().is_some_and(|t| t != "string")
        || kinds
            .as_array()
            .is_some_and(|a| !a.is_empty() && !a.iter().any(|k| k.as_str() == Some("string")));
    if !is_nonstring {
        return None;
    }
    serde_json::from_str::<Box<serde_json::value::RawValue>>(raw.trim()).ok()
}

/// Parse a declared JSON container before interpreting tag text inside it.
/// Raw strings and malformed non-strict values retain their dialect's fallback.
pub(super) fn container_parameter<'a>(
    raw: &'a str,
    schema: Option<&Value>,
) -> std::result::Result<Option<(Box<serde_json::value::RawValue>, &'a str)>, InJsonString> {
    let trimmed = raw.trim_start();
    let first = trimmed.as_bytes().first().copied();
    let expected = match first {
        Some(b'[') => "array",
        Some(b'{') => "object",
        _ => return Ok(None),
    };
    let kinds = schema.and_then(|s| s.get("type"));
    if !kinds.is_some_and(|t| {
        t.as_str() == Some(expected)
            || t.as_array().is_some_and(|a| {
                a.iter().any(|k| k.as_str() == Some(expected))
                    && !a.iter().any(|k| k.as_str() == Some("string"))
            })
    }) {
        return Ok(None);
    }
    let mut stream =
        serde_json::Deserializer::from_str(trimmed).into_iter::<Box<serde_json::value::RawValue>>();
    match stream.next() {
        Some(Ok(value)) => Ok(Some((value, trimmed[stream.byte_offset()..].trim_start()))),
        Some(Err(e)) if e.is_eof() => {
            let (mut quoted, mut escaped) = (false, false);
            advance_json_string(trimmed.as_bytes(), &mut quoted, &mut escaped);
            if quoted { Err(InJsonString) } else { Ok(None) }
        }
        _ => Ok(None),
    }
}

pub(super) struct InJsonString;

pub(crate) fn parameter_value(raw: &str, schema: Option<&Value>) -> Result<Value> {
    // Tool schemas guide tag-to-JSON conversion; non-strict calls retain invalid values.
    Ok(match declared_value(raw, schema, 0)? {
        Declared::Value(value) => value,
        Declared::Unconstrained | Declared::NoMatch => {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into()))
        }
    })
}

enum Declared {
    Value(Value),
    Unconstrained,
    NoMatch,
}

fn matches_json_kind(value: &Value, kind: &str) -> bool {
    match kind {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "number" => value.is_number(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    }
}

fn declared_value(raw: &str, schema: Option<&Value>, depth: usize) -> Result<Declared> {
    let Some(schema) = schema else {
        return Ok(Declared::Value(Value::String(raw.into())));
    };
    if depth >= 128 {
        return Ok(Declared::Unconstrained);
    }
    if let Some(allowed) = schema.as_bool() {
        return Ok(if allowed {
            Declared::Unconstrained
        } else {
            Declared::NoMatch
        });
    }
    let types = schema.get("type");
    if types == Some(&Value::String("string".into())) {
        return Ok(Declared::Value(Value::String(raw.into())));
    }
    if types.is_none() {
        if let Some(constant) = schema.get("const") {
            return Ok(if constant.is_string() {
                Declared::Value(Value::String(raw.into()))
            } else {
                Declared::NoMatch
            });
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            if !values.is_empty() && values.iter().all(Value::is_string) {
                return Ok(Declared::Value(Value::String(raw.into())));
            }
            return Ok(Declared::NoMatch);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = schema.get(key).and_then(Value::as_array) {
                let mut string_fallback = None;
                let mut unconstrained = false;
                let mut invalid = None;
                for branch in branches {
                    match declared_value(raw, Some(branch), depth + 1) {
                        Ok(Declared::Value(value)) if !value.is_string() => {
                            return Ok(Declared::Value(value));
                        }
                        Ok(Declared::Value(value)) => {
                            string_fallback.get_or_insert(value);
                        }
                        Ok(Declared::Unconstrained) => unconstrained = true,
                        Ok(Declared::NoMatch) => {}
                        Err(error) => invalid = invalid.or(Some(error)),
                    }
                }
                if unconstrained {
                    return Ok(Declared::Unconstrained);
                }
                if let Some(value) = string_fallback {
                    return Ok(Declared::Value(value));
                }
                return invalid.map_or(Ok(Declared::NoMatch), Err);
            }
        }
        if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
            let mut string_fallback = None;
            let mut all_unconstrained = true;
            let mut invalid = None;
            for branch in branches {
                match declared_value(raw, Some(branch), depth + 1) {
                    Ok(Declared::Value(value)) if !value.is_string() => {
                        return Ok(Declared::Value(value));
                    }
                    Ok(Declared::Value(value)) => {
                        all_unconstrained = false;
                        string_fallback.get_or_insert(value);
                    }
                    Ok(Declared::Unconstrained) => {}
                    Ok(Declared::NoMatch) => all_unconstrained = false,
                    Err(error) => {
                        all_unconstrained = false;
                        invalid = invalid.or(Some(error));
                    }
                }
            }
            if let Some(value) = string_fallback {
                return Ok(Declared::Value(value));
            }
            if all_unconstrained {
                return Ok(Declared::Unconstrained);
            }
            return invalid.map_or(Ok(Declared::NoMatch), Err);
        }
        return Ok(Declared::Unconstrained);
    }
    let kinds: Vec<_> = match types {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => return Err("invalid tool parameter type declaration".into()),
    };
    let parsed: std::result::Result<Value, _> = serde_json::from_str(raw);
    let mut allow_string = false;
    for kind in kinds {
        if kind == "string" {
            allow_string = true;
            continue;
        }
        if let Ok(value) = &parsed
            && matches_json_kind(value, kind)
        {
            return Ok(Declared::Value(value.clone()));
        }
    }
    if allow_string {
        return Ok(Declared::Value(Value::String(raw.into())));
    }
    Ok(Declared::NoMatch)
}

#[cfg(kani)]
mod kani_proofs;

#[cfg(test)]
mod tests {
    use super::*;

    struct MultiCallDialect;
    impl ToolDialect for MultiCallDialect {
        const NAME: &'static str = "multi";
        const TRIM_NEWLINES: bool = false;
        const OPEN: &'static str = "<T>";
        const CLOSE: &'static str = "</T>";
        fn parse(body: &str, _tools: &[Value]) -> Result<Vec<(String, String)>> {
            Ok(body
                .split(',')
                .map(|name| (name.to_owned(), "{}".to_owned()))
                .collect())
        }
        fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
            Self::parse(body, tools)
        }
        fn starts_call(text: &str) -> Option<bool> {
            let rest = text.strip_prefix(Self::OPEN).unwrap_or(text);
            if rest.is_empty() || rest == "maybe" {
                None
            } else {
                Some(true)
            }
        }
    }

    #[test]
    fn emit_calls_and_finish_track_call_indices_and_reject_unconfirmed_or_json_string() {
        let mut parser = TaggedOutput::<MultiCallDialect>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![serde_json::json!({"function": {"name": "a"}})],
        });
        let first = parser.push(Input::Text("<T>a</T><T>b,c")).unwrap();
        assert_eq!(parser.calls, 1);
        assert!(matches!(first[0], Event::ToolBegin { index: 0, .. }));
        let rest = parser.finish(Termination::Eos).unwrap();
        assert_eq!(parser.calls, 3);
        let indices: Vec<_> = rest
            .iter()
            .filter_map(|e| match e {
                Event::ToolBegin { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(indices, vec![1, 2]);

        // Unconfirmed opener promoted at finish is rejected even if parse_eos would succeed.
        let mut undecided = TaggedOutput::<MultiCallDialect>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![serde_json::json!({"function": {"name": "maybe"}})],
        });
        assert!(undecided.push(Input::Text("<T>maybe")).unwrap().is_empty());
        assert!(undecided.finish(Termination::Eos).is_err());

        // Unfinished JSON string inside TaggedTools is rejected at EOS even if confirmed.
        let mut tools = TaggedTools::<MultiCallDialect> {
            dialect: std::marker::PhantomData,
            buffer: "a".into(),
            close: MultiCallDialect::CLOSE.into(),
            search_from: 0,
            in_json_string: true,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: Arc::from([]),
            index: 0,
        };
        assert!(tools.finish(Termination::Eos).is_err());
    }

    #[test]
    fn tagged_tools_advances_search_cursor_across_multi_kilobyte_streams() {
        use crate::output::chatml::FunctionTags;
        use serde_json::json;

        let tools: Arc<[Value]> = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    }
                }
            }
        })]
        .into();
        let segment = "line with café 世界 😀 and partial < or </ or </func or </tool_cal text\n";
        let body_content = segment.repeat(950);
        assert!(body_content.len() > 64 * 1024);
        let prefix = format!(
            "<function=write_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=content>\n{body_content}"
        );
        let suffix = "\n</parameter>\n</function>\n</tool_call>Done.";
        let full = format!("{prefix}{suffix}");

        let mut single = TaggedTools::<FunctionTags<true>> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: FunctionTags::<true>::CLOSE.into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: tools.clone(),
            index: 0,
        };
        let expected = single.push(Input::Text(&full)).unwrap();
        assert_eq!(expected.remainder.as_deref(), Some("\n</tool_call>Done."));

        let mut streamed = TaggedTools::<FunctionTags<true>> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: FunctionTags::<true>::CLOSE.into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools,
            index: 0,
        };
        let max_close = "</tool_call>".len().max("</function>".len());
        let mut last_search_from = 0;
        let chars: Vec<char> = prefix.chars().collect();
        for chunk in chars.chunks(3) {
            let text: String = chunk.iter().collect();
            let progress = streamed.push(Input::Text(&text)).unwrap();
            assert!(progress.events.is_empty());
            assert!(progress.remainder.is_none());
            assert!(streamed.search_from >= last_search_from);
            if streamed.buffer.len() >= max_close {
                // At most max_close - 1 trailing bytes plus up to 3 UTF-8 continuation bytes stay unscanned.
                assert!(
                    streamed.buffer.len() - streamed.search_from <= max_close + 3,
                    "buffer_len={} search_from={}",
                    streamed.buffer.len(),
                    streamed.search_from
                );
            }
            last_search_from = streamed.search_from;
        }
        let mut actual_events = Vec::new();
        let mut actual_remainder = None;
        let mut suffix_chars = suffix.chars();
        for ch in suffix_chars.by_ref() {
            let text = ch.to_string();
            let progress = streamed.push(Input::Text(&text)).unwrap();
            actual_events.extend(progress.events);
            if let Some(mut remainder) = progress.remainder {
                remainder.extend(suffix_chars);
                actual_remainder = Some(remainder);
                break;
            }
        }
        assert_eq!(actual_events, expected.events);
        assert_eq!(actual_remainder, expected.remainder);
    }

    #[test]
    fn tagged_tools_recovers_from_closing_tags_inside_json_strings() {
        use crate::output::chatml::ChatMlOutput;
        use serde_json::json;

        fn coalesce_content(events: Vec<Event>) -> Vec<Event> {
            let mut merged: Vec<Event> = Vec::new();
            for event in events {
                match (merged.last_mut(), event) {
                    (Some(Event::Content(prev)), Event::Content(next)) => prev.push_str(&next),
                    (_, other) => merged.push(other),
                }
            }
            merged
        }

        let config = OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({
                "type": "function",
                "function": {
                    "name": "patch",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ops": {"type": "array", "items": {"type": "string"}},
                            "meta": {"type": "object"}
                        },
                        "required": ["ops", "meta"],
                        "additionalProperties": false
                    }
                }
            })],
        };
        let payload = concat!(
            "Applying edit.\n\n<tool_call>\n<function=patch>\n",
            "<parameter=ops>\n",
            r#"["keep </function>", "escaped \"</tool_call>\" and \\", "end with </function>", "tail </tool_call>"]"#,
            "\n</parameter>\n",
            "<parameter=meta>\n",
            r#"{"note": "café </function> 世界 </tool_call>", "closing": "</function>"}"#,
            "\n</parameter>\n</function>\n</tool_call>After.",
        );

        let mut whole = ChatMlOutput::new(config.clone());
        let mut expected = whole.push(Input::Text(payload)).unwrap();
        expected.extend(whole.finish(Termination::Eos).unwrap());
        let expected = coalesce_content(expected);

        for step in [1usize, 2, 5, 11, 12, 13] {
            let mut parser = ChatMlOutput::new(config.clone());
            let mut actual = Vec::new();
            let chars: Vec<char> = payload.chars().collect();
            for chunk in chars.chunks(step) {
                let text: String = chunk.iter().collect();
                actual.extend(parser.push(Input::Text(&text)).unwrap());
            }
            actual.extend(parser.finish(Termination::Eos).unwrap());
            assert_eq!(coalesce_content(actual), expected, "chunk step {step}");
        }
    }

    #[test]
    fn tagged_json_advances_cursor_preserves_json_string_state_and_eos() {
        use crate::output::tagged_json::TaggedJson;
        use serde_json::json;

        let make_tools = |tools: Arc<[Value]>| TaggedTools::<TaggedJson> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: "</tool_call>".into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools,
            index: 0,
        };
        let tools: Arc<[Value]> = vec![json!({
            "type": "function",
            "function": {"name": "write_file"}
        })]
        .into();

        // 1. JSON string containing escaped quotes, escaped backslashes, and literal closing tags
        //    must produce identical events across every chunk boundary size.
        let payload = concat!(
            r#"{"name":"write_file","arguments":{"note":"café \"</tool_call>\" \\"#,
            r#" and </tool_call> tail","count":12345678901234567890}}</tool_call>After."#,
        );
        let mut whole = make_tools(tools.clone());
        let expected = whole.push(Input::Text(payload)).unwrap();
        assert_eq!(expected.remainder.as_deref(), Some("After."));

        for step in [1usize, 2, 3, 7, 11, 12, 13, 19] {
            let mut streamed = make_tools(tools.clone());
            let mut events = Vec::new();
            let mut remainder = None;
            let chars: Vec<char> = payload.chars().collect();
            let mut iter = chars.chunks(step);
            for chunk in iter.by_ref() {
                let text: String = chunk.iter().collect();
                let progress = streamed.push(Input::Text(&text)).unwrap();
                events.extend(progress.events);
                if let Some(mut rem) = progress.remainder {
                    for tail_chunk in iter {
                        rem.extend(tail_chunk);
                    }
                    remainder = Some(rem);
                    break;
                }
            }
            assert_eq!(events, expected.events, "chunk step {step}");
            assert_eq!(remainder, expected.remainder, "chunk step {step}");
        }

        // 2. Long non-string JSON body (large integer array) advances search_from linearly on misses.
        let mut long_parser = make_tools(tools.clone());
        let prefix = format!(r#"{{"name":"write_file","arguments":{{"nums":[{}"#, "12345,".repeat(12_000));
        let mut prev_cursor = 0;
        let max_close = "</tool_call>".len();
        for chunk in prefix.as_bytes().chunks(17) {
            let text = std::str::from_utf8(chunk).unwrap();
            let progress = long_parser.push(Input::Text(text)).unwrap();
            assert!(progress.events.is_empty());
            assert!(long_parser.search_from >= prev_cursor);
            if long_parser.buffer.len() >= max_close {
                assert!(long_parser.buffer.len() - long_parser.search_from <= max_close + 3);
            }
            prev_cursor = long_parser.search_from;
        }
        let done = long_parser.push(Input::Text("0]}}</tool_call>")).unwrap();
        assert_eq!(done.events.len(), 3);
        assert_eq!(done.remainder.as_deref(), Some(""));

        // 3. Unclosed-tag EOS call whose closing quote sits inside the trailing `max_close - 1`
        //    bytes must not leave `in_json_string` latched true at finish(Eos).
        let eos_body = r#"{"name":"write_file","arguments":{"x":"abcdefgh"}}"#;
        let mut eos_single = make_tools(tools.clone());
        assert!(eos_single.push(Input::Text(eos_body)).unwrap().events.is_empty());
        assert!(!eos_single.in_json_string);
        let eos_events = eos_single.finish(Termination::Eos).unwrap();
        assert_eq!(eos_events.len(), 3);

        // Also test when an escape sequence straddles `len - (max_close - 1)` right before EOS.
        let eos_escaped = r#"{"name":"write_file","arguments":{"x":"abc\"def"}}"#;
        for split in 1..eos_escaped.len() {
            let mut p = make_tools(tools.clone());
            assert!(p.push(Input::Text(&eos_escaped[..split])).unwrap().events.is_empty());
            assert!(p.push(Input::Text(&eos_escaped[split..])).unwrap().events.is_empty());
            assert!(!p.in_json_string, "split={split}");
            assert_eq!(p.finish(Termination::Eos).unwrap().len(), 3, "split={split}");
        }
    }
}
