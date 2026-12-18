/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native JSON-schema and llguidance Lark constraints over exact tokenizer bytes.

use std::borrow::Cow;
use std::sync::Arc;

use llguidance::api::{GrammarWithLexer, ParserLimits, TopLevelGrammar};
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, ParserFactory, token_bytes_from_tokenizer_json};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::{AdmissionError, Error, Failure, Result};

#[cfg(feature = "server")]
pub(crate) mod strict;

const MAX_GRAMMAR_BYTES: usize = 262_144;
const MAX_SCHEMA_NODES: usize = 8_192;
const MAX_SCHEMA_DEPTH: usize = 64;

/// Assistant recipient framing and the registered tool recipient names.
pub struct RecipientEnvelope {
    pub syntax: crate::model::contract::ToolParserKind,
    pub start: crate::output::tagged::OutputStart,
    pub tools: Vec<String>,
}

/// Token-delimited tool-call framing (`<call_open><name>[<call_id_marker><id>]<args_marker>{...}`)
/// with optional think-tag reasoning delimiters, read from the prepared contract.
pub struct DelimitedArgsEnvelope {
    pub start: crate::output::tagged::OutputStart,
    pub call_open: String,
    pub args_marker: String,
    pub call_id_marker: Option<String>,
    pub reasoning_open: Option<String>,
    pub reasoning_close: Option<String>,
    pub tools: Vec<String>,
}

/// Delimiters supplied by the same protocol that parses generated output.
pub struct OutputEnvelope {
    pub recipient: Option<RecipientEnvelope>,
    pub delimited_args: Option<DelimitedArgsEnvelope>,
    pub reasoning_end: Option<Cow<'static, str>>,
    pub tool: Option<(Cow<'static, str>, Cow<'static, str>)>,
    pub function: Option<(&'static str, &'static str)>,
    pub tool_ends_reasoning: bool,
    pub tool_body_start: bool,
    pub response: Option<(&'static str, &'static str)>,
    /// Optional protocol closure between the last output block and EOS.
    pub message_close: Option<&'static str>,
}

struct CheckpointTokenizer {
    tokenizer: Tokenizer,
    trie: TokTrie,
}

impl TokenizerEnv for CheckpointTokenizer {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.tokenizer
                .encode(text, false)
                .expect("validated byte-level checkpoint tokenizer failed to encode UTF-8")
                .get_ids()
                .to_vec()
        })
    }

    fn tokenize_is_canonical(&self) -> bool {
        // NFC normalization need not preserve grammar bytes. Masking uses the exact
        // byte trie; disabling token forcing prevents retokenization of those bytes.
        false
    }
}

/// Shared tokenizer and bounded grammar compiler; each request owns its parser.
pub struct GrammarCompiler {
    factory: ParserFactory,
    model_vocab: usize,
    tokenizer_vocab: usize,
    eos_ids: Arc<[u32]>,
    delimiters: Arc<[(u32, String)]>,
    special_tokens: Vec<(u32, String)>,
}

impl GrammarCompiler {
    /// `delimiters` are single-token output delimiters that grammars reference by
    /// token ID, so their text spelled in ordinary pieces never matches them. Their
    /// bytes remain ordinary text, which answers may contain.
    pub fn new(
        tokenizer: &Tokenizer,
        model_vocab: usize,
        eos_ids: &[u32],
        delimiters: &[(u32, String)],
    ) -> Result<Self> {
        if model_vocab == 0 || model_vocab > u32::MAX as usize {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar model vocabulary must fit a nonzero u32",
            ));
        }
        let json = tokenizer.to_string(false).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error,
            )))
        })?;
        let json: Value = serde_json::from_str(&json).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::caused_by(
                error.to_string(),
                error,
            )))
        })?;
        let has_byte_decoder = json["decoder"]["type"] == "ByteLevel"
            || (json["decoder"]["type"] == "Sequence"
                && json["decoder"]["decoders"]
                    .as_array()
                    .is_some_and(|decoders| decoders.iter().any(|d| d["type"] == "ByteFallback")));
        if !has_byte_decoder {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar requires a ByteLevel or ByteFallback checkpoint decoder",
            ));
        }
        let bytes = token_bytes_from_tokenizer_json(&json).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error.into_boxed_dyn_error(),
            )))
        })?;
        if bytes.len() > model_vocab || bytes.is_empty() || bytes.iter().any(Vec::is_empty) {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar tokenizer has missing IDs or exceeds the model vocabulary",
            ));
        }
        if delimiters.iter().any(|&(id, _)| id as usize >= bytes.len()) {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar delimiter token exceeds the tokenizer vocabulary",
            ));
        }
        if eos_ids.is_empty()
            || eos_ids.iter().enumerate().any(|(index, &id)| {
                id as usize >= bytes.len()
                    || eos_ids[..index].contains(&id)
                    || bytes[id as usize][0] != TokTrie::SPECIAL_TOKEN_MARKER
            })
        {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar EOS IDs must be distinct checkpoint special tokens",
            ));
        }
        let added = tokenizer.get_added_vocabulary();
        let special_tokens = added.get_vocab().iter()
            .filter(|(name, _)| added.is_special_token(name))
            .map(|(name, &id)| (id, name.clone()))
            .collect();
        let tokenizer_vocab = bytes.len();
        let trie = TokTrie::from(&TokRxInfo::new(tokenizer_vocab as u32, eos_ids[0]), &bytes)
            .with_eos_tokens(eos_ids);
        let mut tokenizer = tokenizer.clone();
        tokenizer.with_truncation(None).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error,
            )))
        })?;
        tokenizer.with_padding(None);
        let environment: TokEnv = Arc::new(CheckpointTokenizer { tokenizer, trie });
        let mut factory = ParserFactory::new_simple(&environment).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error.into_boxed_dyn_error(),
            )))
        })?;
        factory.quiet();
        *factory.limits_mut() = ParserLimits {
            max_grammar_size: 131_072,
            max_lexer_states: 32_768,
            verbose_errors: false,
            ..ParserLimits::default()
        };
        Ok(Self {
            factory,
            model_vocab,
            tokenizer_vocab,
            special_tokens,
            eos_ids: eos_ids.into(),
            delimiters: delimiters.into(),
        })
    }

    /// The delimiters these grammars reference as tokens, which output parsers gate on.
    pub fn delimiters(&self) -> &[(u32, String)] {
        &self.delimiters
    }

    /// Compile supported JSON-schema assertions strictly; external references and
    /// compiler option extensions are rejected before compilation.
    pub fn compile_json_schema(&self, schema: &Value) -> Result<RequestGrammar> {
        self.compile_json_schema_in(schema, None)
    }

    pub(crate) fn compile_json_schema_in(
        &self,
        schema: &Value,
        envelope: Option<&OutputEnvelope>,
    ) -> Result<RequestGrammar> {
        if schema.to_string().len() > MAX_GRAMMAR_BYTES {
            return Err(Error::admission(
                AdmissionError::Grammar,
                format!("JSON schema exceeds {MAX_GRAMMAR_BYTES} bytes"),
            ));
        }
        validate_schema_nodes(schema, "$", 0, &mut 0)?;
        self.compile_envelope(TopLevelGrammar::from_json_schema(schema.clone()), envelope)
    }

    /// Compile the llguidance Lark dialect. Embedded JSON and compiler directives
    /// use separate APIs so they cannot override strict JSON-schema validation.
    pub fn compile_lark(&self, grammar: &str) -> Result<RequestGrammar> {
        self.compile_lark_in(grammar, None)
    }

    pub(crate) fn compile_lark_in(
        &self,
        grammar: &str,
        envelope: Option<&OutputEnvelope>,
    ) -> Result<RequestGrammar> {
        validate_lark(grammar)?;
        self.compile_envelope(TopLevelGrammar::from_lark(grammar.to_owned()), envelope)
    }

    fn compile_envelope(
        &self,
        mut grammar: TopLevelGrammar,
        envelope: Option<&OutputEnvelope>,
    ) -> Result<RequestGrammar> {
        let Some(envelope) = envelope else {
            return self.compile(grammar);
        };
        if let Some(delimited) = &envelope.delimited_args {
            return self.compile_delimited_args(grammar, delimited);
        }
        if let Some(recipient) = &envelope.recipient {
            return match recipient.syntax {
                crate::model::contract::ToolParserKind::TmlJson => {
                    self.compile_content_headers(grammar, recipient)
                }
                _ => self.compile_recipient(grammar, recipient),
            };
        }
        if envelope.reasoning_end.is_none()
            && envelope.tool.is_none()
            && envelope.response.is_none()
            && envelope.message_close.is_none()
            && !envelope.tool_body_start
        {
            return self.compile(grammar);
        }
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        if let Some((open, close)) = envelope.response {
            rules.push_str(&format!(
                "wrapped_answer: {} @answer {}\nempty_answer: {} {}\n",
                self.marker(open),
                self.marker(close),
                self.marker(open),
                self.marker(close)
            ));
        } else {
            rules.push_str("wrapped_answer: @answer\n");
        }
        let branches = if let Some((open, close)) = envelope.tool.as_ref() {
            if let Some((function_open, function_close)) = envelope.function {
                rules.push_str(&format!(
                    "tool_after_open: ws {} tool_body (ws {})?\ntool: {} tool_after_open | tool_after_open\n",
                    self.marker(function_open), self.marker(close), self.compound_marker(open)
                ));
                rules.push_str(&self.region("tool_body", function_close));
            } else {
                rules.push_str(&format!(
                    "tool_after_open: tool_body\ntool: {} tool_after_open\n",
                    self.compound_marker(open)
                ));
                rules.push_str(&self.region("tool_body", close));
            }
            rules.push_str(
                "tools_suffix: (ws tool)* (ws wrapped_answer)?\ntools: tool tools_suffix\n",
            );
            if envelope.response.is_some() {
                "(wrapped_answer (ws tool)* | empty_answer ws tools)"
            } else {
                "(wrapped_answer | tools)"
            }
        } else {
            "wrapped_answer"
        };
        let ending = envelope.message_close.map_or_else(
            || "ws".to_owned(),
            |close| format!("ws ({})?", self.compound_marker(close)),
        );
        if envelope.tool_body_start {
            if envelope.tool.is_none() {
                return Err("tool-body output start requires tool syntax".into());
            }
            rules.push_str(&format!("start: tool_after_open tools_suffix {ending}\n"));
        } else if let Some(end) = envelope.reasoning_end.as_deref() {
            if let Some((open, _)) = envelope
                .tool
                .as_ref()
                .filter(|_| envelope.tool_ends_reasoning)
            {
                let open = open.as_ref();
                rules.push_str(&self.delimited_region("reasoning_done", end, &[end, open]));
                rules.push_str(&self.delimited_region("reasoning_tool", open, &[end, open]));
                // Only the outer tool opener implicitly ends reasoning.
                rules.push_str(&format!(
                    "start: (reasoning_done ws {branches} | reasoning_tool tool_after_open tools_suffix) {ending}\n",
                ));
            } else {
                rules.push_str(&self.region("reasoning", end));
                rules.push_str(&format!("start: reasoning ws {branches} {ending}\n"));
            }
        } else {
            rules.push_str(&format!("start: ws {branches} {ending}\n"));
        }
        grammar.grammars[0].name = Some("answer".into());
        grammar
            .grammars
            .insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn compile_recipient(&self, mut grammar: TopLevelGrammar, envelope: &RecipientEnvelope) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let mut rules = String::new();
        let marker = |text: &str| self.marker(text);
        let message = marker("<|message|>");
        let resume = format!("{} {} {}", marker("<|eom|>"), marker("<|start|>"), marker("assistant"));
        rules.push_str(&format!("resume: {resume}\n"));
        rules.push_str(&self.region("reasoning_body", "<|eom|>"));
        rules.push_str(&self.region("commentary_body", "<|eom|>"));
        let restart = format!("{} {}", marker("<|start|>"), marker("assistant"));
        rules.push_str(&format!(
            "reasoning: {} {message} reasoning_body {restart}\ncommentary: {} {message} commentary_body {restart}\nanswer: {} {message} @answer\n",
            marker(" to=self"), marker(" to=commentary"), marker(" to=user")));
        let mut ending = "answer".to_owned();
        if !envelope.tools.is_empty() {
            rules.push_str("ws: /[ \\t\\r\\n]*/\n");
            rules.push_str(&self.region("parameters", "</atem:invoke>"));
            let open = marker("<atem:function_calls>");
            let close = marker("</atem:function_calls>");
            let mut names = Vec::new();
            let mut invocations = Vec::new();
            for (index, name) in envelope.tools.iter().enumerate() {
                let attr = name.replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;");
                let invoke = marker(&format!("<atem:invoke name=\"{attr}\">"));
                rules.push_str(&format!("invoke_{index}: {invoke} parameters\nnamed_tool_{index}: {} {message} {open} ws invoke_{index} ws {close}\n", marker(&format!(" to={name}"))));
                names.push(format!("named_tool_{index}"));
                invocations.push(format!("invoke_{index}"));
            }
            rules.push_str(&format!("invocation: {}\ntool_body: {open} ws invocation ws {close}\ntool: {} | {} {message} tool_body\n", invocations.join(" | "), names.join(" | "), marker(" to=tool")));
            rules.push_str("tools: tool (resume (reasoning | commentary)* tool)* (resume (reasoning | commentary)* answer)?\n");
            ending = "(answer | tools)".into();
        }
        rules.push_str(&format!("tail: (reasoning | commentary)* {ending}\n"));
        match envelope.start {
            OutputStart::RecipientHeader => rules.push_str("start: tail\n"),
            OutputStart::RecipientFrame => rules.push_str(&format!("start: {restart} tail\n")),
            OutputStart::Reasoning => rules.push_str(&format!("start: reasoning_body {restart} tail\n")),
            OutputStart::Content => rules.push_str("start: @answer\n"),
            OutputStart::ToolBody => {
                if envelope.tools.is_empty() { return Err("tool continuation requires registered tools".into()); }
                rules.push_str("start: tool_body (resume tail)?\n");
            }
        }
        grammar.grammars[0].name = Some("answer".into());
        grammar.grammars.insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn compile_content_headers(&self, mut grammar: TopLevelGrammar, envelope: &RecipientEnvelope) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let restart = self.marker("<|message_model|>");
        let end = self.marker("<|end_message|>");
        let mut rules = self.region("thinking_body", "<|end_message|>");
        rules.push_str(&format!("thinking: {} thinking_body {restart}\nanswer: {} @answer {end}\n",
            self.marker("<|content_thinking|>"), self.marker("<|content_text|>")));
        grammar.grammars[0].name = Some("answer".into());
        let mut tools = vec![];
        for (index, name) in envelope.tools.iter().enumerate() {
            let mut payload = TopLevelGrammar::from_json_schema(serde_json::json!({
                "type":"object", "properties":{"name":{"const":name},"args":{"type":"object"}},
                "required":["name","args"], "additionalProperties":false,
            })).grammars.remove(0);
            payload.name = Some(format!("payload_{index}"));
            grammar.grammars.push(payload);
            rules.push_str(&format!("tool_{index}: {} {} @payload_{index} {end}\n",
                self.marker(name), self.marker("<|content_invoke_tool_json|>")));
            tools.push(format!("tool_{index}"));
        }
        let ending = if tools.is_empty() { "answer" } else {
            rules.push_str(&format!("tool: {}\ntools: tool ({restart} thinking* tool)* ({restart} thinking* answer)?\n", tools.join(" | ")));
            "(answer | tools)"
        };
        rules.push_str(&format!("tail: thinking* {ending}\n"));
        match envelope.start {
            OutputStart::RecipientHeader => rules.push_str("start: tail\n"),
            OutputStart::RecipientFrame => rules.push_str(&format!("start: {restart} tail\n")),
            OutputStart::Reasoning => rules.push_str(&format!("start: thinking_body {restart} tail\n")),
            OutputStart::Content => rules.push_str(&format!("start: @answer {end}\n")),
            OutputStart::ToolBody => return Err("structured output cannot continue a TML tool body".into()),
        }
        grammar.grammars.insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn compile_delimited_args(
        &self,
        mut grammar: TopLevelGrammar,
        env: &DelimitedArgsEnvelope,
    ) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let reasoning = env
            .reasoning_open
            .as_deref()
            .zip(env.reasoning_close.as_deref());
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        if let Some((open, close)) = reasoning {
            rules.push_str(&self.delimited_region(
                "thinking_body",
                close,
                &[close, env.call_open.as_str()],
            ));
            rules.push_str(&format!(
                "thinking: {} thinking_body\n",
                self.marker(open)
            ));
        }
        grammar.grammars[0].name = Some("answer".into());
        let ending = if env.tools.is_empty() {
            "@answer".to_owned()
        } else {
            let mut obj = TopLevelGrammar::from_json_schema(serde_json::json!({"type": "object"}))
                .grammars
                .remove(0);
            obj.name = Some("tool_args".into());
            grammar.grammars.push(obj);
            let call_open = self.marker(&env.call_open);
            let args_tok = self.marker(&env.args_marker);
            let call_id_part = if let Some(id_marker) = env.call_id_marker.as_deref() {
                let call_id_tok = self.marker(id_marker);
                rules.push_str(&format!("call_id: {call_id_tok} /[A-Za-z0-9_-]{{1,64}}/\n"));
                "(call_id)? "
            } else {
                ""
            };
            let mut tools = Vec::with_capacity(env.tools.len());
            for (index, name) in env.tools.iter().enumerate() {
                rules.push_str(&format!(
                    "tool_{index}: {call_open} {} {call_id_part}{args_tok} ws @tool_args\n",
                    serde_json::to_string(name).unwrap()
                ));
                tools.push(format!("tool_{index}"));
            }
            rules.push_str(&format!(
                "tool: {}\ntools: tool (ws tool)*\n",
                tools.join(" | ")
            ));
            "(@answer | tools)".to_owned()
        };
        match env.start {
            OutputStart::Reasoning => {
                if reasoning.is_none() {
                    return Err("reasoning output start requires reasoning syntax".into());
                }
                rules.push_str(&format!("start: thinking_body ws {ending} ws\n"));
            }
            OutputStart::Content => {
                if reasoning.is_some() {
                    rules.push_str(&format!("start: ws (thinking ws)? {ending} ws\n"));
                } else {
                    rules.push_str(&format!("start: ws {ending} ws\n"));
                }
            }
            _ => return Err("unsupported delimited-args grammar output start".into()),
        }
        grammar.grammars.insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn marker(&self, text: &str) -> String {
        if text.is_empty() {
            String::new()
        } else {
            self.token_id(text).map_or_else(
                || serde_json::to_string(text).unwrap(),
                |id| format!("<[{id}]>"),
            )
        }
    }

    fn compound_marker(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        if let Some(id) = self.token_id(text) {
            return format!("<[{id}]>");
        }
        let mut rest = text;
        let mut pieces = Vec::new();
        while let Some((at, spelling, id)) = self.special_tokens.iter()
            .filter(|(_, spelling)| !spelling.is_empty())
            .filter_map(|(id, spelling)| rest.find(spelling).map(|at| (at, spelling.as_str(), *id)))
            .min_by_key(|(at, spelling, _)| (*at, std::cmp::Reverse(spelling.len())))
        {
            if at > 0 {
                pieces.push(serde_json::to_string(&rest[..at]).unwrap());
            }
            pieces.push(format!("<[{id}]>"));
            rest = &rest[at + spelling.len()..];
        }
        if !rest.is_empty() {
            pieces.push(serde_json::to_string(rest).unwrap());
        }
        pieces.join(" ")
    }

    /// The ID of a declared delimiter or special token, which grammars match only as
    /// that token.
    fn token_id(&self, text: &str) -> Option<u32> {
        self.delimiters
            .iter()
            .find(|(_, marker)| marker == text)
            .map(|&(id, _)| id)
            .or_else(|| self.factory.tok_env().tok_trie().get_special_token(text))
    }

    fn region(&self, name: &str, close: &str) -> String {
        if let Some(end) = self.token_id(close) {
            let specials: Vec<_> = self.special_tokens.iter()
                .filter(|(id, _)| *id != end && !self.eos_ids.contains(id))
                .map(|(id, _)| id.to_string())
                .collect();
            let body = if specials.is_empty() {
                "/(?s:.*)/".into()
            } else {
                format!("(/(?s:.+)/ | <[{}]>)*", specials.join(","))
            };
            format!("{name}: {body} <[{end}]>\n")
        } else if let Some((at, spelling, id)) = self.special_tokens.iter()
            .filter(|(id, spelling)| !spelling.is_empty() && !self.eos_ids.contains(id))
            .filter_map(|(id, spelling)| close.find(spelling)
                .filter(|&at| &close[..at] == "</" && at + spelling.len() < close.len())
                .map(|at| (at, spelling.as_str(), *id)))
            .min_by_key(|(at, spelling, _)| (*at, std::cmp::Reverse(spelling.len())))
        {
            let before = &close[..at];
            let after = &close[at + spelling.len()..];
            let specials = self.special_tokens.iter()
                .filter(|(id, _)| !self.eos_ids.contains(id))
                .map(|(id, _)| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let tail = format!("{}_TAIL", name.to_uppercase());
            format!("{tail}: (/[^<]+/ & ~({} /(?s:.*)/))\n{name}: (/[^<]+/ | \"<\" | <[{specials}]> | {} <[{id}]> {tail})* {} <[{id}]> {}\n", serde_json::to_string(after).unwrap(), serde_json::to_string(before).unwrap(), serde_json::to_string(before).unwrap(), serde_json::to_string(after).unwrap())
        } else {
            // Lazy suffixes consume the delimiter without token backtracking.
            format!(
                "{name}[suffix={}]: /(?s:.*)/\n",
                serde_json::to_string(close).unwrap()
            )
        }
    }

    fn delimited_region(&self, name: &str, close: &str, ends: &[&str]) -> String {
        let literals: Vec<_> = ends
            .iter()
            .filter(|end| self.token_id(end).is_none())
            .map(|end| serde_json::to_string(end).unwrap())
            .collect();
        let text = if literals.is_empty() {
            "/(?s:.*)/".to_owned()
        } else {
            format!(
                "(/(?s:.*)/ & ~(/(?s:.*)/ ({}) /(?s:.*)/))",
                literals.join(" | ")
            )
        };
        let excluded: Vec<_> = ends.iter().filter_map(|end| self.token_id(end)).collect();
        let specials: Vec<_> = self.special_tokens.iter()
            .filter(|(id, _)| !excluded.contains(id) && !self.eos_ids.contains(id))
            .map(|(id, _)| id.to_string())
            .collect();
        let terminal = format!("{}_TEXT", name.to_uppercase());
        let ending = if let Some(id) = self.token_id(close) {
            format!("{name}_end: {terminal} <[{id}]>\n")
        } else {
            format!(
                "{name}_end[suffix={}]: {terminal}\n",
                serde_json::to_string(close).unwrap()
            )
        };
        let prefix = if specials.is_empty() {
            String::new()
        } else {
            format!("({terminal} <[{}]>)* ", specials.join(","))
        };
        format!("{terminal}: {text}\n{ending}{name}: {prefix}{name}_end\n")
    }

    /// Compile a complete JSON byte language without sampling masks.
    pub(crate) fn compile_json_schema_text(&self, schema: &Value) -> Result<TextGrammar> {
        self.compile_text_grammar(
            TopLevelGrammar::from_json_schema(schema.clone()),
            "strict tool JSON schema",
        )
    }

    /// Compile a complete custom-tool input contract without sampling masks.
    pub(crate) fn compile_text(&self, syntax: &str, source: &str) -> Result<TextGrammar> {
        let grammar = match syntax {
            "lark" => {
                validate_lark(source)?;
                let mut g = GrammarWithLexer::from_lark(source.to_owned());
                // Clear the default name so standalone validation rejects any @subgrammar reference.
                g.name = None;
                TopLevelGrammar::from_grammar(g)
            }
            "regex" if !source.is_empty() && source.len() <= MAX_GRAMMAR_BYTES => {
                TopLevelGrammar::from_regex(source)
            }
            _ => {
                return Err(Error::admission(
                    AdmissionError::Grammar,
                    "custom tool format requires a bounded Lark or regex grammar",
                ));
            }
        };
        self.compile_text_grammar(grammar, "custom tool grammar")
    }

    fn compile_text_grammar(
        &self,
        grammar: TopLevelGrammar,
        description: &'static str,
    ) -> Result<TextGrammar> {
        let parser = self.factory.create_parser(grammar).map_err(|e| {
            Error::admission(AdmissionError::Grammar, format!("invalid {description}: {e:#}"))
        })?;
        let mut matcher = Matcher::new(Ok(parser));
        let warnings = matcher.grammar_warnings();
        if !warnings.is_empty() || matcher.is_error() {
            return Err(Error::admission(
                AdmissionError::Grammar,
                format!(
                    "invalid {description}: {}",
                    matcher.get_error().unwrap_or_else(|| warnings.join("; "))
                ),
            ));
        }
        Ok(TextGrammar { matcher, description })
    }

    fn compile(&self, grammar: TopLevelGrammar) -> Result<RequestGrammar> {
        let parser = self.factory.create_parser(grammar).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                format!("invalid grammar: {error:#}"),
                error.into_boxed_dyn_error(),
            )))
        })?;
        let mut matcher = Matcher::new(Ok(parser));
        let warnings = matcher.grammar_warnings();
        if !warnings.is_empty() {
            return Err(Error::admission(
                AdmissionError::Grammar,
                format!(
                    "grammar compilation warnings are rejected: {}",
                    warnings.join("; ")
                ),
            ));
        }
        let mut request = RequestGrammar {
            matcher,
            mask: vec![0; self.model_vocab.div_ceil(32)],
            tokenizer_vocab: self.tokenizer_vocab,
            eos_ids: self.eos_ids.clone(),
            accepting: false,
            stopped: false,
            mask_dirty: false,
            error: None,
        };
        request.refresh_mask()?;
        Ok(request)
    }
}

fn validate_lark(grammar: &str) -> Result<()> {
    if grammar.is_empty() || grammar.len() > MAX_GRAMMAR_BYTES {
        return Err(Error::admission(
            AdmissionError::Grammar,
            format!("Lark grammar must contain 1..={MAX_GRAMMAR_BYTES} bytes"),
        ));
    }
    if grammar.contains("%json") || grammar.contains("%llguidance") {
        return Err(Error::admission(
            AdmissionError::Grammar,
            "Lark %json and %llguidance directives are unsupported; use the JSON-schema API for schemas",
        ));
    }
    Ok(())
}

pub(crate) struct TextGrammar {
    matcher: Matcher,
    description: &'static str,
}
impl TextGrammar {
    pub fn validate(&self, text: &str) -> Result<()> {
        let subject = match self.description {
            "custom tool grammar" => "custom tool input",
            "strict tool JSON schema" => "strict tool arguments",
            description => description,
        };
        let mut matcher = self.matcher.clone();
        let environment = matcher
            .tok_env()
            .map_err(|e| format!("{}: {e}", self.description))?;
        let trie = environment.tok_trie();
        // Greedy tokenization preserves the exact bytes, without checkpoint normalization.
        let tokens = trie.greedy_tokenize(text.as_bytes());
        if trie.decode_raw(&tokens) != text.as_bytes() {
            return Err(format!("{subject} cannot be represented by the tokenizer byte trie").into());
        }
        let consumed = matcher
            .try_consume_tokens(&tokens)
            .map_err(|e| format!("{subject} failed grammar validation: {e}"))?;
        if consumed != tokens.len()
            || !matcher.is_accepting().map_err(|e| format!("{subject} failed grammar validation: {e}"))?
        {
            return Err(format!("{subject} does not match its grammar").into());
        }
        Ok(())
    }
}

/// Per-generation parser. Advance once per sampled completion before uploading
/// the following mask; prompt tokens and consumed pending tokens do not advance it.
#[derive(Clone)]
pub struct RequestGrammar {
    matcher: Matcher,
    mask: Vec<i32>,
    tokenizer_vocab: usize,
    eos_ids: Arc<[u32]>,
    accepting: bool,
    stopped: bool,
    /// True after `try_advance_unmasked` consumed a token without recomputing `mask`.
    mask_dirty: bool,
    error: Option<Error>,
}

impl RequestGrammar {
    /// Int32 words with token t stored in bit (t % 32) of word (t / 32).
    /// Padded model IDs and the mask of a stopped or failed parser are zero.
    pub fn mask(&self) -> &[i32] {
        debug_assert!(
            !self.mask_dirty,
            "sync_mask must run before reading a deferred grammar mask"
        );
        &self.mask
    }

    pub fn allows(&self, token: u32) -> bool {
        debug_assert!(
            !self.mask_dirty,
            "sync_mask must run before querying a deferred grammar mask"
        );
        (token as usize) < self.tokenizer_vocab
            && self.mask[token as usize / 32] as u32 & (1 << (token % 32)) != 0
    }

    pub fn is_accepting(&self) -> bool {
        self.accepting && self.error.is_none()
    }

    /// True after a permitted EOS token was consumed, not merely at a valid prefix.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Recomputes the vocabulary mask when `try_advance_unmasked` deferred it.
    pub fn sync_mask(&mut self) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if !self.mask_dirty || self.stopped {
            return Ok(());
        }
        self.mask_dirty = false;
        self.refresh_mask()
    }

    /// Validates and consumes a token generated without device mask enforcement.
    /// Returns `Ok(false)` without modifying parser state when the token is
    /// forbidden; defers full vocabulary mask computation until `sync_mask`.
    pub fn try_advance_unmasked(&mut self, token: u32) -> Result<bool> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped || (token as usize) >= self.tokenizer_vocab {
            return Ok(false);
        }
        if self.eos_ids.contains(&token) {
            let accepting = match self.matcher.is_accepting() {
                Ok(value) => value,
                Err(error) => {
                    return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                        format!("grammar acceptance check failed: {error:#}"),
                        error.into_boxed_dyn_error(),
                    ))));
                }
            };
            if !accepting {
                return Ok(false);
            }
            self.stopped = true;
            self.accepting = true;
            self.mask.fill(0);
            self.mask_dirty = false;
            return Ok(true);
        }
        let consumed = match self.matcher.try_consume_tokens(&[token]) {
            Ok(consumed) => consumed,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar advancement failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        if consumed == 0 {
            return Ok(false);
        }
        if !self.matcher.stop_reason().is_ok() {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("grammar stopped with {:?}", self.matcher.stop_reason()),
            ));
        }
        self.accepting = match self.matcher.is_accepting() {
            Ok(value) => value,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar acceptance check failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        self.mask_dirty = true;
        Ok(true)
    }

    pub fn advance(&mut self, token: u32) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar already consumed EOS",
            ));
        }
        if self.mask_dirty {
            self.sync_mask()?;
        }
        if !self.allows(token) {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("token {token} is forbidden by the grammar mask"),
            ));
        }
        if self.eos_ids.contains(&token) {
            if !self.accepting {
                return self.fail(Error::admission(
                    AdmissionError::Grammar,
                    "grammar EOS reached a non-accepting parser state",
                ));
            }
            self.stopped = true;
            self.mask.fill(0);
            self.mask_dirty = false;
            return Ok(());
        }
        if let Err(error) = self.matcher.consume_token(token) {
            return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                format!("grammar advancement failed: {error:#}"),
                error.into_boxed_dyn_error(),
            ))));
        }
        self.refresh_mask()
    }

    fn refresh_mask(&mut self) -> Result<()> {
        if !self.refresh_mask_available()? {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                "grammar has no allowed checkpoint tokens",
            ));
        }
        Ok(())
    }

    fn refresh_mask_available(&mut self) -> Result<bool> {
        self.mask.fill(0);
        self.mask_dirty = false;
        if !self.matcher.stop_reason().is_ok() {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("grammar stopped with {:?}", self.matcher.stop_reason()),
            ));
        }
        self.accepting = match self.matcher.is_accepting() {
            Ok(value) => value,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar acceptance check failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        let allowed = match self.matcher.compute_mask_or_eos() {
            Ok(mask) => mask,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar mask computation failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        for (destination, &word) in self.mask.iter_mut().zip(allowed.as_slice()) {
            *destination = word as i32;
        }
        let tail = self.tokenizer_vocab % 32;
        if tail != 0 {
            self.mask[self.tokenizer_vocab / 32] &= ((1_u32 << tail) - 1) as i32;
        }
        Ok(self.mask.iter().any(|&word| word != 0))
    }

    fn fail<T>(&mut self, error: Error) -> Result<T> {
        self.mask.fill(0);
        self.accepting = false;
        self.mask_dirty = false;
        self.error = Some(error.clone());
        Err(error)
    }

    fn copy_clamped_vob_slice(
        &self,
        vob_words: &[u32],
        word_offset: usize,
        word_count: usize,
        destination: &mut [i32],
    ) -> bool {
        destination.fill(0);
        let tail_word = self.tokenizer_vocab / 32;
        let tail_bits = self.tokenizer_vocab % 32;
        let mut any_allowed = false;
        for (idx, dst) in destination.iter_mut().enumerate().take(word_count) {
            let global_word = word_offset + idx;
            let mut word = if global_word < vob_words.len() {
                vob_words[global_word]
            } else {
                0
            };
            if global_word > tail_word {
                word = 0;
            } else if global_word == tail_word {
                word &= if tail_bits == 0 {
                    0
                } else {
                    (1u32 << tail_bits) - 1
                };
            }
            *dst = word as i32;
            if word != 0 {
                any_allowed = true;
            }
        }
        any_allowed
    }
}

impl crate::grammar_delivery::GrammarEvaluator for RequestGrammar {
    fn advance_committed(&mut self, tokens: &[u32]) -> Result<()> {
        for &token in tokens {
            let allowed = self.try_advance_unmasked(token)?;
            if !allowed {
                return self.fail(Error::admission(
                    AdmissionError::Grammar,
                    format!("committed token {token} is forbidden by the grammar"),
                ));
            }
        }
        Ok(())
    }

    fn compute_speculative_masks(
        &mut self,
        proposed: &[u32],
        row_count: usize,
        word_offset: usize,
        word_count: usize,
        output: &mut [i32],
    ) -> Result<usize> {
        output.fill(0);
        if row_count == 0 || word_count == 0 {
            return Ok(0);
        }
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped {
            return Ok(0);
        }
        // Row 0: compute directly into output when mask_dirty is set to avoid double-copying
        // through `self.mask`; `sync_mask()` still lazily refreshes `self.mask` if reclaimed.
        if self.mask_dirty {
            if !self.matcher.stop_reason().is_ok() {
                return self.fail(Error::admission(
                    AdmissionError::Grammar,
                    format!("grammar stopped with {:?}", self.matcher.stop_reason()),
                ));
            }
            let vob = match self.matcher.compute_mask_or_eos() {
                Ok(mask) => mask,
                Err(error) => {
                    return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                        format!("speculative grammar mask computation failed: {error:#}"),
                        error.into_boxed_dyn_error(),
                    ))));
                }
            };
            let _ = self.copy_clamped_vob_slice(
                vob.as_slice(),
                word_offset,
                word_count,
                &mut output[..word_count],
            );
        } else {
            let row0 = &mut output[..word_count];
            for (idx, dst) in row0.iter_mut().enumerate() {
                let global = word_offset + idx;
                *dst = self.mask.get(global).copied().unwrap_or(0);
            }
        }
        let mut reachable = 1usize;
        let drafts = row_count.saturating_sub(1).min(proposed.len());
        if drafts > 0 {
            // Walk speculative draft tokens on an ephemeral clone rather than mutating
            // `self.matcher` and calling `rollback()`, avoiding stale Earley rows from
            // `llguidance 1.9.1`'s rollback truncation order and keeping uncommitted
            // draft failures from poisoning the committed parser state.
            let mut spec = self.matcher.clone();
            for (k, &token) in proposed.iter().take(drafts).enumerate() {
                if (token as usize) >= self.tokenizer_vocab || self.eos_ids.contains(&token) {
                    break;
                }
                let Ok(consumed) = spec.try_consume_tokens(&[token]) else {
                    break;
                };
                if consumed == 0 || !spec.stop_reason().is_ok() {
                    // Draft `k` is forbidden by row `k`'s mask or stops the grammar;
                    // verification rejects it deterministically and later rows are unreachable.
                    break;
                }
                let Ok(vob) = spec.compute_mask_or_eos() else {
                    break;
                };
                let dst = &mut output[(k + 1) * word_count..(k + 2) * word_count];
                let _ = self.copy_clamped_vob_slice(vob.as_slice(), word_offset, word_count, dst);
                reachable = k + 2;
            }
        }
        Ok(reachable)
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

fn validate_schema_nodes(
    schema: &Value,
    path: &str,
    depth: usize,
    nodes: &mut usize,
) -> Result<()> {
    *nodes += 1;
    if depth > MAX_SCHEMA_DEPTH || *nodes > MAX_SCHEMA_NODES {
        return Err(Error::admission(
            AdmissionError::Grammar,
            "JSON schema exceeds the depth or node limit",
        ));
    }
    if schema.is_boolean() {
        return Ok(());
    }
    let object = schema.as_object().ok_or_else(|| {
        Error::admission(
            AdmissionError::Grammar,
            format!("schema {path} must be an object or boolean"),
        )
    })?;
    for (key, value) in object {
        let child = format!("{path}/{key}");
        match key.as_str() {
            "$ref" => {
                if !value
                    .as_str()
                    .is_some_and(|reference| reference.starts_with('#'))
                {
                    return Err(Error::admission(
                        AdmissionError::Grammar,
                        format!("schema {child} must reference the same document"),
                    ));
                }
            }
            "$defs" | "definitions" | "properties" | "patternProperties" => {
                let entries = value.as_object().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Grammar,
                        format!("schema {child} must be an object"),
                    )
                })?;
                for (name, nested) in entries {
                    validate_schema_nodes(nested, &format!("{child}/{name}"), depth + 1, nodes)?;
                }
            }
            "anyOf" | "oneOf" | "allOf" | "prefixItems" => {
                let entries = value.as_array().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Grammar,
                        format!("schema {child} must be an array"),
                    )
                })?;
                for (index, nested) in entries.iter().enumerate() {
                    validate_schema_nodes(nested, &format!("{child}/{index}"), depth + 1, nodes)?;
                }
            }
            "items" if value.is_array() => {
                for (index, nested) in value.as_array().unwrap().iter().enumerate() {
                    validate_schema_nodes(nested, &format!("{child}/{index}"), depth + 1, nodes)?;
                }
            }
            "items" | "additionalItems" | "additionalProperties" => {
                validate_schema_nodes(value, &child, depth + 1, nodes)?;
            }
            "$anchor" | "$schema" | "$id" | "id" | "$comment" | "title" | "description"
            | "default" | "readOnly" | "writeOnly" | "examples" | "contentMediaType"
            | "contentEncoding" | "const" | "enum" | "type" | "minItems" | "maxItems"
            | "required" | "minProperties" | "maxProperties" | "minLength" | "maxLength"
            | "pattern" | "format" | "minimum" | "maximum" | "exclusiveMinimum"
            | "exclusiveMaximum" | "multipleOf" => {}
            _ => {
                return Err(Error::admission(
                    AdmissionError::Grammar,
                    format!("unsupported JSON-schema keyword {child}"),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn byte_tokenizer() -> Tokenizer {
        byte_tokenizer_with(&[])
    }

    /// Adds non-special tokens from 258, as checkpoints declare reasoning delimiters.
    pub(crate) fn byte_tokenizer_with(added: &[&str]) -> Tokenizer {
        byte_tokenizer_with_added(added, false)
    }

    /// Adds special tokens from 258, as checkpoints that reserve their delimiters declare them.
    pub(crate) fn byte_tokenizer_with_special(added: &[&str]) -> Tokenizer {
        byte_tokenizer_with_added(added, true)
    }

    fn byte_tokenizer_with_added(added: &[&str], special: bool) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        let mut extra = 256;
        for byte in 0..=255_u32 {
            let mapped = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            vocab.insert(char::from_u32(mapped).unwrap().to_string(), json!(byte));
        }
        let mut added_tokens = vec![
            json!({"id":256,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
            json!({"id":257,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
        ];
        for (id, content) in (258..).zip(added) {
            added_tokens.push(json!({"id":id,"content":content,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":special}));
        }
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "post_processor": null,
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model": {"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"vocab":vocab,"merges":[]}
        });
        Tokenizer::from_bytes(tokenizer.to_string()).unwrap()
    }

    /// SentencePiece-style vocabulary: `<unk>` is 0, `<0xNN>` byte tokens are 1..=256.
    fn byte_fallback_tokenizer(decoders: Value) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_string(), json!(0));
        for byte in 0..=255_u32 {
            vocab.insert(format!("<0x{byte:02X}>"), json!(byte + 1));
        }
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id":257,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                {"id":258,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type":"Sequence","decoders":decoders},
            "model": {"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"vocab":vocab,"merges":[]}
        });
        Tokenizer::from_bytes(tokenizer.to_string()).unwrap()
    }

    fn accepts(compiler: &GrammarCompiler, schema: &Value, text: &str, eos: u32) -> bool {
        let mut request = compiler.compile_json_schema(schema).unwrap();
        for &token in text.as_bytes() {
            if request.advance(u32::from(token)).is_err() {
                return false;
            }
        }
        request.advance(eos).is_ok()
    }

    #[test]
    fn byte_fallback_decoder_compiles_byte_token_grammars() {
        let tokenizer = byte_fallback_tokenizer(json!([
            {"type":"Replace","pattern":{"String":"\u{2581}"},"content":" "},
            {"type":"ByteFallback"},
            {"type":"Fuse"}
        ]));
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[257, 258], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false});
        let advance_text = |text: &str| {
            let mut request = compiler.compile_json_schema(&schema).unwrap();
            for &byte in text.as_bytes() {
                if request.advance(u32::from(byte) + 1).is_err() {
                    return false;
                }
            }
            request.advance(258).is_ok()
        };
        assert!(advance_text(r#"{"ok":true}"#));
        assert!(!advance_text(r#"{"ok":1}"#));
    }

    #[test]
    fn decoder_without_byte_tokens_is_rejected() {
        let tokenizer = byte_fallback_tokenizer(json!([{"type":"Fuse"}]));
        assert!(GrammarCompiler::new(&tokenizer, 320, &[257, 258], &[]).is_err());
    }

    #[test]
    fn exact_mask_words_eos_and_padded_ids() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut request = compiler.compile_lark(r"start: /[\x1f]/").unwrap();
        assert_eq!(request.mask().len(), 10);
        assert_eq!(request.mask()[0], i32::MIN);
        assert_eq!(request.mask().iter().filter(|&&word| word != 0).count(), 1);
        request.advance(31).unwrap();
        assert!(request.is_accepting());
        assert!(!request.is_stopped());
        assert!(request.allows(256) && request.allows(257));
        assert!((258..320).all(|id| !request.allows(id)));
        request.advance(257).unwrap();
        assert!(request.is_stopped());
        assert!(request.mask().iter().all(|&word| word == 0));
        assert!(request.advance(257).is_err());
    }

    #[test]
    fn output_envelope_constrains_only_the_answer() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"const":{"ok":true}});
        for reasoning in [false, true] {
            let envelope = OutputEnvelope {
                delimited_args: None,
                recipient: None,
                reasoning_end: reasoning.then_some("</think>".into()),
                tool: Some(("<tool_call>".into(), "</tool_call>".into())),
                function: None,
                tool_ends_reasoning: false,
                response: None,
                message_close: None,
                tool_body_start: false,
            };
            for (text, expected) in [
                (r#"{"ok":true}"#, true),
                (r#"{"ok":false}"#, false),
                ("<tool_call>arbitrary arguments</tool_call>", true),
                (
                    "<tool_call>one</tool_call>\n<tool_call>two</tool_call>",
                    true,
                ),
                ("<tool_call>one</tool_call>\n{\"ok\":true}", true),
                ("<tool_call>one</tool_call>\n{\"ok\":false}", false),
                ("<tool_call>one</tool_call>junk", false),
                ("<tool_call>unterminated", false),
                ("plain text", false),
                ("", false),
            ] {
                let text = if reasoning {
                    format!("Think about {{nonsense}} and <tool_call> literally.</think>\n\n{text}")
                } else {
                    text.into()
                };
                let mut grammar = compiler
                    .compile_json_schema_in(&schema, Some(&envelope))
                    .unwrap();
                let accepted = text
                    .bytes()
                    .map(u32::from)
                    .chain([256])
                    .all(|token| grammar.advance(token).is_ok());
                assert_eq!(accepted, expected, "{text}");
            }
        }
    }

    #[test]
    fn xtml_response_envelope_constrains_answers_and_allows_tool_calls() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for reasoning in [false, true] {
            let envelope = OutputEnvelope {
                delimited_args: None,
                recipient: None,
                reasoning_end: reasoning.then_some("<|close|>think<|sep|><|open|>response<|sep|>".into()),
                tool: Some(("<|open|>tools<|sep|>".into(), "<|close|>tools<|sep|>".into())),
                function: None,
                tool_ends_reasoning: false,
                response: Some(("", "<|close|>response<|sep|>")),
                message_close: Some("<|close|>message<|sep|>"),
                tool_body_start: false,
            };
            for (body, expected) in [
                (r#"{"ok":true}<|close|>response<|sep|>"#, true),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message<|sep|>"#,
                    true,
                ),
                (
                    r#"{"ok":false}<|close|>response<|sep|><|close|>message<|sep|>"#,
                    false,
                ),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message"#,
                    false,
                ),
                (r#"{"ok":true}<|close|>message<|sep|>"#, false),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message<|sep|>junk"#,
                    false,
                ),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message<|sep|> "#,
                    false,
                ),
                (
                    r#"{"ok":true}<|close|>response<|sep|> <|close|>message<|sep|>"#,
                    true,
                ),
                (r#"{"ok":false}<|close|>response<|sep|>"#, false),
                (
                    "<|close|>response<|sep|><|open|>tools<|sep|>call<|close|>tools<|sep|>",
                    true,
                ),
                (
                    "<|close|>response<|sep|><|open|>tools<|sep|>call<|close|>tools<|sep|><|close|>message<|sep|>",
                    true,
                ),
                ("<|open|>tools<|sep|>call<|close|>tools<|sep|>", false),
                (r#"{"ok":true}"#, false),
            ] {
                let text = if reasoning {
                    format!(
                        "Consider.{}{}",
                        envelope.reasoning_end.as_deref().unwrap(),
                        body
                    )
                } else {
                    body.into()
                };
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                    .unwrap();
                let accepted = text
                    .bytes()
                    .map(u32::from)
                    .chain([256])
                    .all(|token| grammar.advance(token).is_ok());
                assert_eq!(accepted, expected, "{text}");
            }
        }
    }

    #[test]
    fn xtml_message_close_mask_matches_output_parser() {
        use crate::model::contract::{ToolParser, ToolParserKind};
        use crate::output::{
            Event, Input, OutputConfig, OutputPipeline, Termination,
            tagged::{OutputConfig as TaggedConfig, OutputStart},
        };

        let markers = ["<|open|>", "<|close|>", "<|sep|>"];
        let tokenizer = byte_tokenizer_with(&markers);
        let controls: Vec<_> = markers
            .iter()
            .map(|marker| (tokenizer.token_to_id(marker).unwrap(), (*marker).to_owned()))
            .collect();
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &controls).unwrap();
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        for start in [OutputStart::Content, OutputStart::Reasoning] {
            for tools in [
                vec![],
                vec![json!({"type":"function","function":{"name":"lookup"}})],
            ] {
                let config = OutputConfig {
                    syntax: syntax.clone(),
                    control_tokens: controls.clone(),
                    content: TaggedConfig {
                        start,
                        structured: true,
                        tools,
                    },
                };
                let envelope = OutputPipeline::grammar_envelope(&config).unwrap();
                let mut parser = OutputPipeline::new(config);
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                    .unwrap();
                let prefix = if start == OutputStart::Reasoning {
                    "Plan.<|close|>think<|sep|><|open|>response<|sep|>"
                } else {
                    ""
                };
                let response = format!("{prefix}{{\"ok\":true}}<|close|>response<|sep|>");
                let mut content = String::new();
                for text in [response.as_str(), "<|close|>message<|sep|>"] {
                    for &token in tokenizer.encode(text, false).unwrap().get_ids() {
                        grammar.advance(token).unwrap();
                        parser.push(Input::Token(token)).unwrap();
                        let decoded = tokenizer.decode(&[token], false).unwrap();
                        for event in parser.push(Input::Text(&decoded)).unwrap() {
                            if let Event::Content(text) = event {
                                content.push_str(&text);
                            }
                        }
                    }
                    if text == response {
                        let close = tokenizer.token_to_id("<|close|>").unwrap();
                        assert_ne!(grammar.mask()[close as usize / 32] & (1 << (close % 32)), 0);
                    }
                }
                assert_eq!(content, r#"{"ok":true}"#);
                let allowed: Vec<_> = (0..320)
                    .filter(|id| grammar.mask()[id / 32] & (1 << (id % 32)) != 0)
                    .collect();
                assert_eq!(allowed, [256, 257]);
                grammar.advance(256).unwrap();
                assert!(parser.finish(Termination::Eos).unwrap().is_empty());
            }
        }
    }

    #[test]
    fn qwen_envelope_preserves_implicit_reasoning_and_function_boundaries() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let envelope = OutputEnvelope {
            delimited_args: None,
            recipient: None,
            reasoning_end: Some("</think>".into()),
            tool: Some(("<tool_call>".into(), "</tool_call>".into())),
            function: Some(("<function=", "</function>")),
            tool_ends_reasoning: true,
            response: None,
            message_close: None,
            tool_body_start: false,
        };
        for (text, accepted) in [
            ("thought</think>{\"ok\":true}", true),
            ("thought<tool_call><function=f></function>", true),
            (
                "thought<tool_call><function=f></function></tool_call>",
                true,
            ),
            ("thought</think><function=f></function>{\"ok\":true}", true),
            (
                "thought<tool_call><function=f></function><function=f></function>",
                true,
            ),
            (
                "thought<tool_call>literal</tool_call></think>{\"ok\":true}",
                false,
            ),
            ("thought</think>{\"ok\":false}", false),
            (
                "thought<tool_call><function=f></function>junk</tool_call>",
                false,
            ),
        ] {
            let mut grammar = compiler
                .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                .unwrap();
            let result = text
                .bytes()
                .map(u32::from)
                .chain([256])
                .all(|id| grammar.advance(id).is_ok());
            assert_eq!(result, accepted, "{text}");
        }
    }

    #[test]
    fn single_token_reasoning_delimiters_end_reasoning_only_as_tokens() {
        let tokenizer = byte_tokenizer_with(&["<think>", "</think>"]);
        let delimiters = [(258, "<think>".into()), (259, "</think>".into())];
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &delimiters).unwrap();
        // \x01 and \x02 stand for the <think> and </think> tokens; other bytes are text.
        let ids = |text: &str| -> Vec<u32> {
            text.bytes()
                .map(|byte| match byte {
                    1 => 258,
                    2 => 259,
                    byte => u32::from(byte),
                })
                .collect()
        };
        for tool_ends_reasoning in [false, true] {
            let envelope = OutputEnvelope {
                delimited_args: None,
                recipient: None,
            reasoning_end: Some("</think>".into()),
                tool: Some(("<tool_call>".into(), "</tool_call>".into())),
                function: Some(("<function=", "</function>")),
                tool_ends_reasoning,
                response: None,
                message_close: None,
                tool_body_start: false,
            };
            for (text, accepted) in [
                ("Spell </think> and <think> here.\x02{\"ok\":true}", true),
                ("Spelled </think>{\"ok\":false}\x02{\"ok\":true}", true),
                ("plan\x01more\x02{\"ok\":true}", true),
                ("plan\x02{\"ok\":false}", false),
                ("plan</think>{\"ok\":true}", false),
            ] {
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                    .unwrap();
                let result = ids(text)
                    .into_iter()
                    .chain([256])
                    .all(|id| grammar.advance(id).is_ok());
                assert_eq!(result, accepted, "{text:?} {tool_ends_reasoning}");
            }
            for (text, accepted) in [
                ("plan\x02\"\x01a\x02 </think>\"", true),
                ("plan\x02\"a\"\x02", false),
            ] {
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"type":"string"}), Some(&envelope))
                    .unwrap();
                let result = ids(text)
                    .into_iter()
                    .chain([256])
                    .all(|id| grammar.advance(id).is_ok());
                assert_eq!(result, accepted, "{text:?} {tool_ends_reasoning}");
            }
        }
    }

    #[test]
    #[ignore = "requires FLARE_TEST_SNAPSHOT with the Qwen tokenizer"]
    fn qwen_output_envelope_uses_checkpoint_token_bytes() {
        let path = std::path::PathBuf::from(std::env::var_os("FLARE_TEST_SNAPSHOT").unwrap());
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json")).unwrap();
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let think = tokenizer.token_to_id("<think>").unwrap();
        let end = tokenizer.token_to_id("</think>").unwrap();
        let delimiters = [(think, "<think>".into()), (end, "</think>".into())];
        let compiler = GrammarCompiler::new(&tokenizer, 248320, &[eos], &delimiters).unwrap();
        let encode = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
        // Spells reasoning delimiters in ordinary pieces.
        let spelled = |text: &str| -> Vec<u32> {
            let mut ids = Vec::new();
            let mut rest = text;
            while let Some(at) = ["<think>", "</think>"]
                .iter()
                .filter_map(|delimiter| rest.find(delimiter))
                .min()
            {
                ids.extend(encode(&rest[..at]));
                ids.extend(encode("<"));
                rest = &rest[at + 1..];
            }
            ids.extend(encode(rest));
            ids
        };
        let per_char = |text: &str| -> Vec<u32> {
            text.chars()
                .flat_map(|ch| encode(&ch.to_string()))
                .collect()
        };
        let schema = json!({"type":"object","properties":{"literal":{"type":"string"}},"required":["literal"],"additionalProperties":false});
        let literal = r#"{"literal":"<think>東京</think><tool_call>literal</tool_call>"}"#;
        for reasoning in [false, true] {
            let envelope = OutputEnvelope {
                delimited_args: None,
                recipient: None,
                reasoning_end: reasoning.then_some("</think>".into()),
                tool: Some(("<tool_call>".into(), "</tool_call>".into())),
                function: Some(("<function=", "</function>")),
                tool_ends_reasoning: true,
                response: None,
                message_close: None,
                tool_body_start: false,
            };
            let prefix = |pieces: &dyn Fn(&str) -> Vec<u32>| -> Vec<u32> {
                if reasoning {
                    [
                        pieces("Consider </think> first."),
                        vec![end],
                        pieces("\n\n"),
                    ]
                    .concat()
                } else {
                    Vec::new()
                }
            };
            let mut grammar = compiler
                .compile_json_schema_in(&schema, Some(&envelope))
                .unwrap();
            for token in [prefix(&spelled), encode(r#"{"literal":""#)].concat() {
                grammar.advance(token).unwrap();
            }
            assert!(grammar.allows(think) && grammar.allows(end));
            for text in [
                literal,
                "<tool_call><function=lookup><parameter=query>東京</parameter></function></tool_call>",
            ] {
                let canonical = [prefix(&spelled), spelled(text)].concat();
                let fragmented = [prefix(&per_char), per_char(text)].concat();
                let delimiter_tokens = [prefix(&spelled), encode(text)].concat();
                for tokens in [canonical, fragmented, delimiter_tokens] {
                    let mut grammar = compiler
                        .compile_json_schema_in(&schema, Some(&envelope))
                        .unwrap();
                    for &token in &tokens {
                        grammar.advance(token).unwrap();
                    }
                    grammar.advance(eos).unwrap();
                    assert!(grammar.is_stopped());
                }
            }
        }
    }

    #[test]
    fn custom_tool_grammars_validate_complete_exact_text_repeatedly() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for (syntax, source) in [
            ("regex", "café[0-9]+"),
            ("lark", "start: \"café\" /[0-9]+/"),
        ] {
            let grammar = compiler.compile_text(syntax, source).unwrap();
            for _ in 0..2 {
                assert!(grammar.validate("café42").is_ok());
                for text in ["", "café", "cafe\u{301}42", "café42tail", "prefixcafé42"] {
                    assert!(grammar.validate(text).is_err(), "{syntax}: {text:?}");
                }
            }
        }
        assert!(
            compiler
                .compile_text("lark", "start: missing_rule")
                .is_err()
        );
        assert!(
            compiler
                .compile_text("lark", "%llguidance {}\nstart: /./")
                .is_err()
        );
        assert!(compiler.compile_text("regex", "(").is_err());
    }

    #[test]
    fn required_fields_enums_ranges_and_additional_properties() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{
            "action":{"enum":["read","write"]},
            "count":{"type":"integer","minimum":1,"maximum":3}
        },"required":["action","count"],"additionalProperties":false});
        for text in [
            r#"{"action":"read","count":1}"#,
            r#"{"action":"write", "count":3}"#,
        ] {
            assert!(accepts(&compiler, &schema, text, 256), "{text}");
        }
        for text in [
            r#"{"action":"read"}"#,
            r#"{"action":"erase","count":1}"#,
            r#"{"action":"read","count":0}"#,
            r#"{"action":"read","count":4}"#,
            r#"{"action":"read","count":2,"extra":true}"#,
            r#"{"action":"read","count":"2"}"#,
        ] {
            assert!(!accepts(&compiler, &schema, text, 257), "{text}");
        }
    }

    #[test]
    fn local_references_arrays_unicode_and_nullable_values() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"$defs":{"item":{"anyOf":[{"type":"null"},{"enum":["é","猫","😀"]}]}},
            "type":"array","items":{"$ref":"#/$defs/item"},"minItems":1,"maxItems":2});
        for text in [r#"[null]"#, r#"["é","猫"]"#, r#"["😀"]"#] {
            assert!(accepts(&compiler, &schema, text, 257), "{text}");
        }
        for text in ["[]", "[null,null,null]", "[false]", r#"["wrong"]"#] {
            assert!(!accepts(&compiler, &schema, text, 256), "{text}");
        }
    }

    #[test]
    fn parser_failure_preserves_typed_first_cause() {
        use std::error::Error as _;

        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut request = compiler.compile_lark("start: \"a\"").unwrap();
        let original = request
            .fail::<()>(Error::Admission(AdmissionError::Grammar(
                Failure::caused_by(
                    "parser fixture failure",
                    std::io::Error::from_raw_os_error(5),
                ),
            )))
            .unwrap_err();
        let cached = request.advance(b'a' as u32).unwrap_err();
        assert!(matches!(
            cached,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert_eq!(cached.to_string(), "parser fixture failure");
        assert!(std::ptr::eq(
            cached.source().unwrap(),
            original.source().unwrap()
        ));
        assert_eq!(
            cached
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(5)
        );
        assert!(request.mask().iter().all(|&word| word == 0));
    }

    #[test]
    fn compiler_failure_retains_library_cause() {
        use std::error::Error as _;

        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let error = compiler.compile_lark("start: missing_rule").err().unwrap();
        assert!(matches!(
            error,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert!(error.source().is_some());
        let invalid = compiler.compile_lark("").err().unwrap();
        assert!(matches!(
            invalid,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert!(invalid.source().is_none());
    }

    #[test]
    fn masked_tokens_poison_parser_without_permissive_fallback() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut request = compiler
            .compile_json_schema(&json!({"const":true}))
            .unwrap();
        assert!(!request.allows(256));
        let error = request.advance(b'f' as u32).unwrap_err();
        assert!(matches!(
            error,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert_eq!(
            error.to_string(),
            "token 102 is forbidden by the grammar mask"
        );
        let cached = request.advance(b't' as u32).unwrap_err();
        assert!(matches!(
            cached,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert_eq!(cached.to_string(), error.to_string());
        assert!(request.mask().iter().all(|&word| word == 0));
        assert!(!request.is_accepting());
    }

    #[test]
    fn unsupported_invalid_and_external_schemas_fail_before_admission() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for schema in [
            json!({"type":"array","uniqueItems":true}),
            json!({"type":"integer","minimim":1}),
            json!({"properties":{"x":{"nullable":true}}}),
            json!({"type":"string","minLength":-1}),
            json!({"type":"string","format":"not-a-format"}),
            json!({"oneOf":[{"type":"integer"},{"type":"number"}]}),
            json!({"x-guidance":{"lenient":true},"uniqueItems":true}),
            json!({"$ref":"https://example.invalid/schema"}),
            json!({"$ref":"file:///etc/passwd"}),
            json!({"$ref":"#/$defs/missing"}),
            json!({"type":"integer","minimum":5,"maximum":1}),
            json!(false),
        ] {
            assert!(
                compiler.compile_json_schema(&schema).is_err(),
                "accepted {schema}"
            );
        }
        assert!(
            compiler
                .compile_lark("start: %json {\"x-guidance\":{\"lenient\":true}}")
                .is_err()
        );
        assert!(compiler.compile_lark("start: missing").is_err());
    }

    #[test]
    fn bounded_compilation_and_thread_ownership() {
        fn send_sync<T: Send + Sync>() {}
        fn send<T: Send>() {}
        send_sync::<GrammarCompiler>();
        send::<RequestGrammar>();
        let compiler =
            Arc::new(GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap());
        let mut schema = json!(true);
        for _ in 0..=MAX_SCHEMA_DEPTH {
            schema = json!({"type":"array","items":schema});
        }
        assert!(compiler.compile_json_schema(&schema).is_err());
        assert!(
            compiler
                .compile_lark(&" ".repeat(MAX_GRAMMAR_BYTES + 1))
                .is_err()
        );
        let compiler2 = compiler.clone();
        let mut request =
            std::thread::spawn(move || compiler2.compile_json_schema(&json!({"const":7})).unwrap())
                .join()
                .unwrap();
        request.advance(b'7' as u32).unwrap();
        request.advance(256).unwrap();
        assert!(request.is_stopped());
    }

    #[test]
    fn reject_tokenizer_or_eos_geometry_mismatch() {
        let tokenizer = byte_tokenizer();
        assert!(GrammarCompiler::new(&tokenizer, 257, &[256], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[256, 256], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[256, 319], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[b'a' as u32], &[]).is_err());
    }

    #[test]
    #[ignore = "requires FLARE_CHECKPOINT pointing to the exact Qwen3.8 checkpoint"]
    fn checkpoint_mask_trace() {
        let snapshot = std::path::PathBuf::from(
            std::env::var_os("FLARE_CHECKPOINT").expect("FLARE_CHECKPOINT is required"),
        );
        let reference = check_checkpoint_masks(&snapshot, None);
        let trace_path = std::env::temp_dir().join(format!(
            "flare-grammar-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let traced = check_checkpoint_masks(&snapshot, Some(&trace_path));
        let saved: Value = serde_json::from_slice(&std::fs::read(&trace_path).unwrap()).unwrap();
        std::fs::remove_file(trace_path).unwrap();
        assert_eq!(reference, traced);
        assert_eq!(reference, saved);
    }

    fn check_checkpoint_masks(
        snapshot: &std::path::Path,
        trace_output: Option<&std::path::Path>,
    ) -> Value {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(snapshot.join("tokenizer.json")).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
        );
        let tokenizer = Tokenizer::from_bytes(&bytes).unwrap();
        let compiler = GrammarCompiler::new(&tokenizer, 248_320, &[248_046, 248_044], &[]).unwrap();
        assert_eq!(compiler.tokenizer_vocab, 248_077);
        let cases = [
            (
                "tool_arguments",
                json!({"type":"object","properties":{"path":{"const":"/tmp/猫.txt"},"lines":{"type":"integer","minimum":1,"maximum":3}},"required":["path","lines"],"additionalProperties":false}),
                r#"{"path":"/tmp/猫.txt","lines":2}"#,
            ),
            (
                "unicode_choices",
                json!({"type":"array","items":{"enum":["é","猫","😀"]},"minItems":1,"maxItems":3}),
                r#"["é","猫","😀"]"#,
            ),
        ];
        let mut traces = Vec::new();
        for (name, schema, text) in cases {
            for eos in [248_046, 248_044] {
                let mut request = compiler.compile_json_schema(&schema).unwrap();
                let tokens = tokenizer.encode(text, false).unwrap();
                let mut steps = Vec::new();
                for &token in tokens.get_ids().iter().chain([eos].iter()) {
                    assert!(request.allows(token), "{name}: forbidden token {token}");
                    assert!((248_077..248_320).all(|id| !request.allows(id)));
                    let words: Vec<u8> = request
                        .mask()
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect();
                    steps.push(json!({"token":token,"allowed_count":request.mask().iter().map(|word| word.count_ones()).sum::<u32>(),"mask_sha256":format!("{:x}",Sha256::digest(&words)),"accepting":request.is_accepting()}));
                    request.advance(token).unwrap();
                }
                assert!(request.is_stopped());
                assert_eq!(tokenizer.decode(tokens.get_ids(), false).unwrap(), text);
                traces
                    .push(json!({"name":name,"schema":schema,"text":text,"eos":eos,"steps":steps}));
            }
        }
        let tokenizer_json: Value = serde_json::from_slice(&bytes).unwrap();
        let token_bytes = token_bytes_from_tokenizer_json(&tokenizer_json).unwrap();
        for text in ["é猫😀", "e\u{301}猫😀"] {
            let grammar = format!("start: {}", serde_json::to_string(text).unwrap());
            let tokens: Vec<u32> = text
                .as_bytes()
                .iter()
                .map(|&byte| {
                    token_bytes
                        .iter()
                        .position(|value| value.as_slice() == [byte])
                        .unwrap() as u32
                })
                .chain([248_046])
                .collect();
            let mut request = compiler.compile_lark(&grammar).unwrap();
            let mut consumed = 0;
            let mut steps = Vec::new();
            for &token in &tokens {
                let remaining = &text.as_bytes()[consumed..];
                for id in 0..248_320 {
                    let expected = if id == 248_046 || id == 248_044 {
                        remaining.is_empty()
                    } else {
                        token_bytes
                            .get(id)
                            .is_some_and(|bytes| !bytes.is_empty() && remaining.starts_with(bytes))
                    };
                    assert_eq!(
                        request.allows(id as u32),
                        expected,
                        "literal {text:?}, consumed {consumed}, token {id}"
                    );
                }
                let words: Vec<u8> = request
                    .mask()
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                steps.push(json!({"token":token,"allowed_count":request.mask().iter().map(|word| word.count_ones()).sum::<u32>(),"mask_sha256":format!("{:x}",Sha256::digest(&words)),"accepting":request.is_accepting()}));
                request.advance(token).unwrap();
                if token != 248_046 {
                    consumed += token_bytes[token as usize].len();
                }
            }
            assert!(request.is_stopped());
            assert_eq!(
                tokenizer
                    .decode(&tokens[..tokens.len() - 1], false)
                    .unwrap(),
                text
            );
            traces.push(json!({"name":"literal_byte_boundaries","lark":grammar,"text":text,"eos":248046,"full_vocab_mask_equality":true,"steps":steps}));
        }
        let mut incomplete = compiler
            .compile_json_schema(&json!({"const":{"ok":true}}))
            .unwrap();
        assert!(incomplete.advance(248_046).is_err());
        let trace = json!({"model":"local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD","revision":"dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2","llguidance":"1.9.1","tokenizers":"0.23.2","mask_words":7760,"tokenizer_vocab":248077,"model_vocab":248320,"traces":traces});
        if let Some(path) = trace_output {
            std::fs::write(path, serde_json::to_string_pretty(&trace).unwrap() + "\n").unwrap();
        }
        trace
    }

    #[test]
    fn prefixed_dsml_tool_body_preserves_json_and_lark_answer_constraints() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for (open, close, separator) in [
            ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>", ""),
            ("<｜DSML｜ calls>", "</｜DSML｜ calls>", " "),
        ] {
            let envelope = OutputEnvelope {
                delimited_args: None,
                recipient: None,
                reasoning_end: None,
                tool: Some((open.into(), close.into())),
                function: None,
                tool_ends_reasoning: false,
                tool_body_start: true,
                response: None,
                message_close: None,
            };
            let body = format!(
                "\n<｜DSML｜{separator}invoke name=\"lookup\"></｜DSML｜{separator}invoke>{close}"
            );
            for lark in [false, true] {
                for (suffix, expected) in [
                    ("", true),
                    (" true", true),
                    (" false", false),
                    (" junk", false),
                ] {
                    let mut grammar = if lark {
                        compiler
                            .compile_lark_in("start: \"true\"", Some(&envelope))
                            .unwrap()
                    } else {
                        compiler
                            .compile_json_schema_in(&json!({"const": true}), Some(&envelope))
                            .unwrap()
                    };
                    let text = format!("{body}{suffix}");
                    let accepted = text
                        .bytes()
                        .map(u32::from)
                        .chain([256])
                        .all(|token| grammar.advance(token).is_ok());
                    assert_eq!(accepted, expected, "lark={lark}: {text}");
                }
            }
        }
    }

    #[test]
    fn unmasked_advancement_matches_masked_decisions_and_defers_mask_sync() {
        let mut tokenizer = byte_tokenizer();
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("</think>", true)])
            .unwrap();
        let think_end = tokenizer.token_to_id("</think>").unwrap();
        let tokenizer_vocab = tokenizer.get_vocab_size(true);
        let model_vocab = tokenizer_vocab + 32;
        let compiler =
            GrammarCompiler::new(&tokenizer, model_vocab, &[256, 257], &[(think_end, "</think>".into())])
                .unwrap();
        let envelope = OutputEnvelope {
            delimited_args: None,
            recipient: None,
            reasoning_end: Some("</think>".into()),
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let schema = json!({"const": {"ok": true}});
        let mut masked = compiler
            .compile_json_schema_in(&schema, Some(&envelope))
            .unwrap();
        let mut unmasked = compiler
            .compile_json_schema_in(&schema, Some(&envelope))
            .unwrap();

        // Reasoning tokens succeed without refreshing the mask.
        for &byte in b"step 1" {
            let token = u32::from(byte);
            assert!(unmasked.try_advance_unmasked(token).unwrap());
            masked.advance(token).unwrap();
            assert_eq!(unmasked.is_accepting(), masked.is_accepting());
        }
        // Forbidden tokens (premature EOS and padded out-of-vocab ID) return Ok(false)
        // without poisoning or mutating parser state.
        assert!(!unmasked.try_advance_unmasked(256).unwrap());
        assert!(!unmasked.try_advance_unmasked(257).unwrap());
        assert!(!unmasked.try_advance_unmasked(tokenizer_vocab as u32).unwrap());
        assert!(!unmasked.try_advance_unmasked((model_vocab - 1) as u32).unwrap());

        // Closing reasoning stays valid; syncing the deferred mask reproduces the exact
        // bitmask and accepting state of step-by-step masked advancement.
        assert!(unmasked.try_advance_unmasked(think_end).unwrap());
        masked.advance(think_end).unwrap();
        unmasked.sync_mask().unwrap();
        assert_eq!(unmasked.mask(), masked.mask());
        assert_eq!(unmasked.is_accepting(), masked.is_accepting());

        // Constrained continuation rejects invalid bytes and accepts the valid answer + EOS.
        assert!(!unmasked.allows(u32::from(b'x')));
        for &byte in br#"{"ok":true}"# {
            let token = u32::from(byte);
            unmasked.advance(token).unwrap();
            masked.advance(token).unwrap();
            assert_eq!(unmasked.mask(), masked.mask());
        }
        assert!(unmasked.is_accepting());
        assert!(unmasked.try_advance_unmasked(256).unwrap());
        masked.advance(256).unwrap();
        assert!(unmasked.is_stopped());
        assert!(!unmasked.try_advance_unmasked(u32::from(b'a')).unwrap());
    }

    #[test]
    fn speculative_masks_match_sequential_advance_and_preserve_parser_state_across_w8() {
        use crate::grammar_delivery::GrammarEvaluator;

        let tokenizer = byte_tokenizer();
        let tokenizer_vocab = tokenizer.get_vocab_size(true);
        let model_vocab = tokenizer_vocab + 47;
        let word_count = model_vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(&tokenizer, model_vocab, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "a": {"const": 12},
                "b": {"const": true}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        });
        let mut spec = compiler.compile_json_schema(&schema).unwrap();
        let mut reference = compiler.compile_json_schema(&schema).unwrap();

        let burst: Vec<u32> = br#"{"a":12"#.iter().map(|&b| u32::from(b)).collect();
        assert_eq!(burst.len(), 7);
        let mut expected = Vec::new();
        expected.extend_from_slice(reference.mask());
        for &tok in &burst {
            reference.advance(tok).unwrap();
            expected.extend_from_slice(reference.mask());
        }

        let mut actual = vec![-1i32; 8 * word_count];
        let reachable = spec
            .compute_speculative_masks(&burst, 8, 0, word_count, &mut actual)
            .unwrap();
        assert_eq!(reachable, 8);
        assert_eq!(actual, expected);

        // Verify padded tail bits beyond tokenizer_vocab are zero in every speculative row.
        for row in 0..8 {
            let row_slice = &actual[row * word_count..(row + 1) * word_count];
            for token in tokenizer_vocab..model_vocab {
                let bit = (row_slice[token / 32] as u32 >> (token % 32)) & 1;
                assert_eq!(bit, 0, "padded token {token} allowed in row {row}");
            }
        }

        // Rollback left `spec` at its exact initial pre-speculation state.
        let mut fresh = compiler.compile_json_schema(&schema).unwrap();
        assert_eq!(spec.mask(), fresh.mask());
        assert_eq!(spec.is_accepting(), fresh.is_accepting());
        for &tok in br#"{"a":12,"b":true}"#.iter().map(|b| u32::from(*b)).collect::<Vec<_>>().iter() {
            spec.advance(tok).unwrap();
            fresh.advance(tok).unwrap();
            assert_eq!(spec.mask(), fresh.mask());
        }
        assert!(spec.is_accepting());
    }

    #[test]
    fn speculative_masks_stop_on_illegal_draft_zero_unreachable_rows_and_rollback() {
        use crate::grammar_delivery::GrammarEvaluator;

        let tokenizer = byte_tokenizer();
        let model_vocab = tokenizer.get_vocab_size(true) + 16;
        let word_count = model_vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(&tokenizer, model_vocab, &[256], &[]).unwrap();
        let schema = json!({"const": {"ok": true}});
        let mut spec = compiler.compile_json_schema(&schema).unwrap();
        let mut reference = compiler.compile_json_schema(&schema).unwrap();

        // First two drafts `{` and `"` are legal; third draft `Z` is forbidden by `"ok"`.
        let proposed: Vec<u32> = b"{\"Z\":true}".iter().map(|&b| u32::from(b)).collect();
        let mut out = vec![-1i32; 8 * word_count];
        let reachable = spec
            .compute_speculative_masks(&proposed[..7], 8, 0, word_count, &mut out)
            .unwrap();
        assert_eq!(reachable, 3);

        // Rows 0, 1, 2 match sequential advance; rows 3..8 are all zero.
        for (row, opt_tok) in [None, Some(u32::from(b'{')), Some(u32::from(b'"'))]
            .into_iter()
            .enumerate()
        {
            if let Some(tok) = opt_tok {
                reference.advance(tok).unwrap();
            }
            assert_eq!(
                &out[row * word_count..(row + 1) * word_count],
                reference.mask()
            );
        }
        for row in 3..8 {
            assert!(
                out[row * word_count..(row + 1) * word_count]
                    .iter()
                    .all(|&w| w == 0),
                "unreachable row {row} must be zeroed"
            );
        }
        // Parser rolled back cleanly and accepts the legal JSON via advance_committed.
        spec.advance_committed(&[u32::from(b'{'), u32::from(b'"')]).unwrap();
        spec.sync_mask().unwrap();
        assert_eq!(spec.mask(), reference.mask());
    }

    #[test]
    fn speculative_masks_cross_reasoning_close_boundary_in_single_burst() {
        use crate::grammar_delivery::GrammarEvaluator;

        let mut tokenizer = byte_tokenizer();
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("</think>", true)])
            .unwrap();
        let think_end = tokenizer.token_to_id("</think>").unwrap();
        let model_vocab = tokenizer.get_vocab_size(true) + 16;
        let word_count = model_vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(
            &tokenizer,
            model_vocab,
            &[256],
            &[(think_end, "</think>".into())],
        )
        .unwrap();
        let envelope = OutputEnvelope {
            delimited_args: None,
            recipient: None,
            reasoning_end: Some("</think>".into()),
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let schema = json!({"const": {"k": 1}});
        let mut grammar = compiler
            .compile_json_schema_in(&schema, Some(&envelope))
            .unwrap();

        // Single speculative burst crosses from free reasoning through `</think>` into JSON.
        let legal_burst = [
            u32::from(b'o'),
            u32::from(b'k'),
            think_end,
            u32::from(b'{'),
            u32::from(b'"'),
            u32::from(b'k'),
            u32::from(b'"'),
        ];
        let mut out = vec![0i32; 8 * word_count];
        let reachable = grammar
            .compute_speculative_masks(&legal_burst, 8, 0, word_count, &mut out)
            .unwrap();
        assert_eq!(reachable, 8);
        // Row 3 (immediately after `</think>`) allows `{` and forbids arbitrary prose `x`.
        let row3 = &out[3 * word_count..4 * word_count];
        let bit_at = |row: &[i32], tok: u32| ((row[tok as usize / 32] as u32) >> (tok % 32)) & 1;
        assert_eq!(bit_at(row3, u32::from(b'{')), 1);
        assert_eq!(bit_at(row3, u32::from(b'x')), 0);

        // An illegal post-`</think>` draft `x` stops reachability at row 4 without rollback corruption.
        let bad_burst = [
            u32::from(b'o'),
            u32::from(b'k'),
            think_end,
            u32::from(b'x'),
            u32::from(b'{'),
        ];
        let mut out_bad = vec![-1i32; 6 * word_count];
        let reachable_bad = grammar
            .compute_speculative_masks(&bad_burst, 6, 0, word_count, &mut out_bad)
            .unwrap();
        assert_eq!(reachable_bad, 4);
        assert!(out_bad[4 * word_count..].iter().all(|&w| w == 0));

        // Grammar remains intact at the beginning of reasoning.
        grammar.advance_committed(&legal_burst).unwrap();
        grammar.sync_mask().unwrap();
        assert!(grammar.allows(u32::from(b':')));
        assert!(!grammar.allows(u32::from(b'x')));
    }

    #[test]
    fn speculative_masks_support_vocab_parallel_shard_slicing_across_empty_local_row() {
        use crate::grammar_delivery::GrammarEvaluator;

        let tokenizer = byte_tokenizer();
        let model_vocab = tokenizer.get_vocab_size(true) + 32;
        let full_words = model_vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(&tokenizer, model_vocab, &[256], &[]).unwrap();
        // Token '!' (33) is in word 1; token 'a' (97) is in word 3; token '!' again is in word 1.
        // Shard starting at word_offset=3 has NO allowed tokens for row 0 ('!') or row 2 ('!'),
        // but DOES have token 'a' allowed for row 1!
        let mut full = compiler.compile_lark(r#"start: "!a!""#).unwrap();
        let mut shard = compiler.compile_lark(r#"start: "!a!""#).unwrap();

        let proposed = [u32::from(b'!'), u32::from(b'a'), u32::from(b'!')];
        let mut full_out = vec![0i32; 4 * full_words];
        let full_reach = full
            .compute_speculative_masks(&proposed, 4, 0, full_words, &mut full_out)
            .unwrap();
        assert_eq!(full_reach, 4);

        let shard_offset = 3usize;
        let shard_words = full_words - shard_offset;
        let mut shard_out = vec![0i32; 4 * shard_words];
        let shard_reach = shard
            .compute_speculative_masks(&proposed, 4, shard_offset, shard_words, &mut shard_out)
            .unwrap();
        assert_eq!(shard_reach, 4);
        for row in 0..4 {
            assert_eq!(
                &shard_out[row * shard_words..(row + 1) * shard_words],
                &full_out[row * full_words + shard_offset..(row + 1) * full_words],
                "vocab-parallel shard mismatch at row {row}"
            );
        }
        // Confirm row 0 had zero local bits in shard, yet row 1 still populated 'a' (97 = word 3, bit 1).
        assert!(shard_out[..shard_words].iter().all(|&w| w == 0));
        assert_eq!((shard_out[shard_words] as u32 >> (97 % 32)) & 1, 1);
    }

    #[test]
    fn speculative_masks_preserve_committed_parser_across_branching_lookahead_and_terminal_drafts() {
        use crate::grammar_delivery::GrammarEvaluator;

        let tokenizer = byte_tokenizer();
        let vocab = tokenizer.get_vocab_size(true);
        let word_count = vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(&tokenizer, vocab, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "a": { "type": "string" },
                "b": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["a"]
        });

        let mut grammar = compiler.compile_json_schema(&schema).unwrap();
        let mut reference = compiler.compile_json_schema(&schema).unwrap();

        // Advance committed state into a key prefix `{"a` then speculate into a string value
        // branch (`":"hello"}`) and a rejected/terminal branch across multiple rounds.
        let prefix: Vec<u32> = b"{\"a".iter().map(|&b| u32::from(b)).collect();
        grammar.advance_committed(&prefix).unwrap();
        reference.advance_committed(&prefix).unwrap();

        let spec_branch_1: Vec<u32> = b"\":\"x\",\"b\":[\"z\"]}"
            .iter()
            .map(|&b| u32::from(b))
            .collect();
        let mut out1 = vec![0i32; 8 * word_count];
        let reach1 = grammar
            .compute_speculative_masks(&spec_branch_1, 8, 0, word_count, &mut out1)
            .unwrap();
        assert_eq!(reach1, 8);

        // Speculating past object completion into invalid trailing tokens must stop cleanly
        // without poisoning `grammar.error` or mutating the committed matcher state.
        let spec_branch_2: Vec<u32> = b"\":\"\"}EXTRA"
            .iter()
            .map(|&b| u32::from(b))
            .collect();
        let mut out2 = vec![0i32; 8 * word_count];
        let reach2 = grammar
            .compute_speculative_masks(&spec_branch_2, 8, 0, word_count, &mut out2)
            .unwrap();
        assert!(reach2 >= 1 && reach2 < 8);

        // Next round row-0 mask must match an untouched reference matcher bit-for-bit.
        let mut row0_actual = vec![0i32; word_count];
        let mut row0_expected = vec![0i32; word_count];
        assert_eq!(
            grammar
                .compute_speculative_masks(&[], 1, 0, word_count, &mut row0_actual)
                .unwrap(),
            1
        );
        assert_eq!(
            reference
                .compute_speculative_masks(&[], 1, 0, word_count, &mut row0_expected)
                .unwrap(),
            1
        );
        assert_eq!(row0_actual, row0_expected);

        // Committing `":"v"}` and EOS succeeds cleanly.
        let rest: Vec<u32> = b"\":\"v\"}".iter().map(|&b| u32::from(b)).collect();
        grammar.advance_committed(&rest).unwrap();
        grammar.sync_mask().unwrap();
        assert!(grammar.allows(256));
    }

    #[cfg(feature = "server")]
    #[test]
    fn delimited_args_envelope_constrains_reasoning_json_answers_and_tool_calls() {
        use crate::output::tagged::OutputStart;
        let mut tokenizer = byte_tokenizer();
        let specials = ["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "<call>", "<args>"];
        tokenizer
            .add_special_tokens(specials.map(|t| tokenizers::AddedToken::from(t, true)))
            .unwrap();
        // Register non-control added reasoning delimiters to match tokenizers whose reasoning
        // tags are non-control single tokens.
        tokenizer
            .add_tokens(["[THINK]", "[/THINK]"].map(|t| tokenizers::AddedToken::from(t, false)))
            .unwrap();
        let tok = |s: &str| tokenizer.token_to_id(s).unwrap();
        let think_open = tok("[THINK]");
        let think_close = tok("[/THINK]");
        let tool_calls = tok("[TOOL_CALLS]");
        let args = tok("[ARGS]");
        let call_id = tok("[CALL_ID]");
        let custom_open = tok("<call>");
        let custom_args = tok("<args>");
        let delimiters = vec![
            (think_open, "[THINK]".to_owned()),
            (think_close, "[/THINK]".to_owned()),
        ];
        let vocab = tokenizer.get_vocab_size(true);
        let compiler = GrammarCompiler::new(&tokenizer, vocab, &[256], &delimiters).unwrap();
        let envelope = |start, tools: Vec<String>| OutputEnvelope {
            recipient: None,
            delimited_args: Some(DelimitedArgsEnvelope {
                start,
                call_open: "[TOOL_CALLS]".into(),
                args_marker: "[ARGS]".into(),
                call_id_marker: Some("[CALL_ID]".into()),
                reasoning_open: Some("[THINK]".into()),
                reasoning_close: Some("[/THINK]".into()),
                tools,
            }),
            reasoning_end: Some("[/THINK]".into()),
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false});

        let accepts = |env: &OutputEnvelope, tokens: &[u32]| {
            let mut g = compiler
                .compile_json_schema_in(&schema, Some(env))
                .unwrap();
            tokens.iter().all(|&id| g.advance(id).is_ok()) && g.advance(256).is_ok()
        };
        let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();

        // 1. Optional [THINK]...[/THINK] then JSON answer.
        let mut seq = vec![think_open];
        seq.extend(bytes("step 1"));
        seq.push(think_close);
        seq.extend(bytes("{\"ok\":true}"));
        assert!(accepts(&envelope(OutputStart::Content, vec![]), &seq));

        // 2. Invalid JSON answer rejected.
        let bad = bytes("{\"ok\":\"no\"}");
        assert!(!accepts(&envelope(OutputStart::Content, vec![]), &bad));

        // 3. Tool call with [TOOL_CALLS]name[ARGS]{...} and parallel call with [CALL_ID].
        let mut parallel = vec![tool_calls];
        parallel.extend(bytes("lookup"));
        parallel.push(args);
        parallel.extend(bytes("{\"q\":\"rust\"}"));
        parallel.push(tool_calls);
        parallel.extend(bytes("lookup"));
        parallel.push(call_id);
        parallel.extend(bytes("id_9"));
        parallel.push(args);
        parallel.extend(bytes("{\"q\":\"cuda\"}"));
        assert!(accepts(&envelope(OutputStart::Content, vec!["lookup".into()]), &parallel));

        // 4. Spoofed literal "[TOOL_CALLS]lookup[ARGS]{}" as ordinary bytes is rejected.
        let spoofed = bytes("[TOOL_CALLS]lookup[ARGS]{\"q\":\"x\"}");
        assert!(!accepts(&envelope(OutputStart::Content, vec!["lookup".into()]), &spoofed));

        // 5. Reasoning continuation starts directly inside thinking_body.
        let mut cont = bytes("more thinking");
        cont.push(think_close);
        cont.extend(bytes("{\"ok\":false}"));
        assert!(accepts(&envelope(OutputStart::Reasoning, vec![]), &cont));

        // 6. Custom markers without call_id_marker or reasoning work purely from declared markers.
        let custom_env = OutputEnvelope {
            recipient: None,
            delimited_args: Some(DelimitedArgsEnvelope {
                start: OutputStart::Content,
                call_open: "<call>".into(),
                args_marker: "<args>".into(),
                call_id_marker: None,
                reasoning_open: None,
                reasoning_close: None,
                tools: vec!["lookup".into()],
            }),
            reasoning_end: None,
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let mut custom_seq = vec![custom_open];
        custom_seq.extend(bytes("lookup"));
        custom_seq.push(custom_args);
        custom_seq.extend(bytes("{\"q\":\"ok\"}"));
        assert!(accepts(&custom_env, &custom_seq));
    }
}

#[cfg(all(test,feature="server"))]
mod recipient_tests {
    use super::*;
    use serde_json::json;
    use crate::output::tagged::OutputStart;

    #[test]
    #[ignore = "requires FLARE_MUSE_SPARK_SNAPSHOT checkpoint tokenizer"]
    fn recipient_headers_constrain_checkpoint_answers_and_tool_recipients() {
        let snapshot=std::path::PathBuf::from(std::env::var_os("FLARE_MUSE_SPARK_SNAPSHOT").unwrap());
        let tokenizer=Tokenizer::from_file(snapshot.join("tokenizer.json")).unwrap();
        let controls=["<|start|>","<|message|>","<|eom|>","<|eot|>"].map(|s|(tokenizer.token_to_id(s).unwrap(),s.to_owned()));
        let compiler=GrammarCompiler::new(&tokenizer,tokenizer.get_vocab_size(true),&[200001,200008],&controls).unwrap();
        let envelope=|start,tools:Vec<String>| OutputEnvelope {
            delimited_args: None,
            recipient:Some(RecipientEnvelope{syntax:crate::model::contract::ToolParserKind::Atem,start,tools}),reasoning_end:None,tool:None,function:None,
            tool_ends_reasoning:false,tool_body_start:false,response:None,message_close:None,
        };
        let answer=r#"{"ok":true}"#;
        let tool=" to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">café</atem:parameter></atem:invoke></atem:function_calls>";
        let resume="<|eom|><|start|>assistant";
        let reasoning=format!(" to=self<|message|>Plan 世界{resume}");
        let commentary=format!(" to=commentary<|message|>Checking.{resume}");
        for (start,tools,text,valid) in [
            (OutputStart::RecipientHeader,vec![],format!(" to=user<|message|>{answer}"),true),
            (OutputStart::RecipientHeader,vec![],format!("{reasoning}{commentary} to=user<|message|>{answer}"),true),
            (OutputStart::RecipientHeader,vec![]," to=user<|message|>{\"ok\":false}".into(),false),
            (OutputStart::RecipientHeader,vec![],tool.into(),false),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.into(),true),
            (OutputStart::RecipientHeader,vec!["lookup".into()],format!("{reasoning}{tool}{resume}{commentary}{tool}"),true),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("to=lookup","to=other"),false),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("name=\"lookup\"", "name=\"other\""),false),
            (OutputStart::RecipientHeader,vec!["lookup".into(),"other".into()],tool.replace("name=\"lookup\"", "name=\"other\""),false),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("to=lookup", "to=tool"),true),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("</atem:function_calls>", "<atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>"),false),
            (OutputStart::Reasoning,vec![],format!("Plan{resume} to=user<|message|>{answer}"),true),
            (OutputStart::Content,vec![],answer.into(),true),
            (OutputStart::RecipientFrame,vec![],format!("<|start|>assistant{reasoning} to=user<|message|>{answer}"),true),
            (OutputStart::RecipientFrame,vec![],format!(" to=user<|message|>{answer}"),false),
        ] {
            let mut request=compiler.compile_json_schema_in(&json!({"const":{"ok":true}}),Some(&envelope(start,tools))).unwrap();
            let tokens=tokenizer.encode(text.clone(),false).unwrap().get_ids().to_vec();
            let accepted=tokens.into_iter().all(|id|request.advance(id).is_ok()) && request.advance(200008).is_ok();
            assert_eq!(accepted,valid,"{text}");
        }
    }
}
