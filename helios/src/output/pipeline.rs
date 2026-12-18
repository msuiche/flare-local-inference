/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Independent prepared syntax selection for streamed reasoning and tool calls.

use super::{
    Event, Input, ModelOutput, Termination,
    tagged::{OutputConfig as TaggedConfig, TaggedOutput},
};
use crate::{
    Result,
    model::contract::{FrontendContract, ReasoningParserKind, ToolParser, ToolParserKind},
};

#[derive(Clone)]
pub struct OutputConfig {
    pub syntax: FrontendContract,
    pub content: TaggedConfig,
    /// Delimiters that occupy one tokenizer token and count only when generated as it.
    pub control_tokens: Vec<(u32, String)>,
}

impl OutputConfig {
    /// Follow-on control tokens that open a model text frame after a forced
    /// reasoning close, when the output format requires them and no tools are active.
    pub(crate) fn reasoning_close_tail(&self) -> Vec<u32> {
        if self.syntax.reasoning.as_ref().map(|r| r.kind)
            == Some(ReasoningParserKind::ContentHeaders)
            && self.content.tools.is_empty()
        {
            super::tml::text_frame_opener(&self.control_tokens)
                .map(|tokens| tokens.to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    }
}

pub enum OutputPipeline {
    FunctionTags(TaggedOutput<super::chatml::FunctionTags<true>>),
    CompactFunctionTags(TaggedOutput<super::chatml::FunctionTags<false>>),
    ArgumentTags(TaggedOutput<super::argument_tags::ArgumentTags>),
    Dsml(super::dsml::DsmlOutput<false>),
    SpacedDsml(super::dsml::DsmlOutput<true>),
    Xtml(super::xtml::XtmlOutput),
    Recipient(super::recipient::RecipientOutput),
    Tml(super::tml::TmlOutput),
    DelimitedArgsJson(super::delimited_args::DelimitedArgsOutput),
    MiniMaxXml(TaggedOutput<super::minimax_xml::MiniMaxXml>),
    GemmaCall(TaggedOutput<super::gemma_call::GemmaCall>),
    TaggedJson(TaggedOutput<super::tagged_json::TaggedJson>),
    Text(TaggedOutput<PlainText>),
}

pub struct PlainText;
impl super::tagged::ToolDialect for PlainText {
    const NAME: &'static str = "plain text";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "";
    const CLOSE: &'static str = "";
    fn parse(_: &str, _: &[serde_json::Value]) -> Result<Vec<(String, String)>> {
        Err("tool parsing is not configured".into())
    }
    fn parse_eos(_: &str, _: &[serde_json::Value]) -> Result<Vec<(String, String)>> {
        Err("tool parsing is not configured".into())
    }
}

macro_rules! dispatch {
    ($self:expr, $parser:ident => $body:expr) => {
        match $self {
            OutputPipeline::FunctionTags($parser) => $body,
            OutputPipeline::CompactFunctionTags($parser) => $body,
            OutputPipeline::ArgumentTags($parser) => $body,
            OutputPipeline::Dsml($parser) => $body,
            OutputPipeline::SpacedDsml($parser) => $body,
            OutputPipeline::Xtml($parser) => $body,
            OutputPipeline::Recipient($parser) => $body,
            OutputPipeline::Tml($parser) => $body,
            OutputPipeline::DelimitedArgsJson($parser) => $body,
            OutputPipeline::MiniMaxXml($parser) => $body,
            OutputPipeline::GemmaCall($parser) => $body,
            OutputPipeline::TaggedJson($parser) => $body,
            OutputPipeline::Text($parser) => $body,
        }
    };
}

impl OutputPipeline {
    pub fn new(config: OutputConfig) -> Self {
        let reasoning = config.syntax.reasoning.as_ref();
        match config
            .syntax
            .tools
            .as_ref()
            .map(|t| (t.kind, t.wrapping_newlines, t.tag_separator.as_str()))
        {
            Some((ToolParserKind::TmlJson, _, _)) => Self::Tml(super::tml::TmlOutput::new(config.content, config.control_tokens)),
            Some((ToolParserKind::DelimitedArgsJson, _, _)) => {
                let tool = config.syntax.tools.as_ref().unwrap();
                Self::DelimitedArgsJson(super::delimited_args::DelimitedArgsOutput::new(
                    config.content,
                    tool,
                    reasoning,
                    config.control_tokens,
                ))
            }
            Some((ToolParserKind::Atem, _, _)) => Self::Recipient(super::recipient::RecipientOutput::new(config.content, config.control_tokens)),
            Some((ToolParserKind::QwenCoder, 0, _)) => Self::CompactFunctionTags(
                TaggedOutput::new(config.content).with_reasoning(reasoning, &config.control_tokens),
            ),
            Some((ToolParserKind::QwenCoder, _, _)) => Self::FunctionTags(
                TaggedOutput::new(config.content).with_reasoning(reasoning, &config.control_tokens),
            ),
            Some((ToolParserKind::GlmArgumentTags, _, _)) => Self::ArgumentTags(
                TaggedOutput::new(config.content).with_reasoning(reasoning, &config.control_tokens),
            ),
            Some((ToolParserKind::Dsml, _, " ")) => {
                Self::SpacedDsml(super::dsml::DsmlOutput::new(config.content).with_special_tokens(config.control_tokens))
            }
            Some((ToolParserKind::Dsml, _, _)) => {
                Self::Dsml(super::dsml::DsmlOutput::new(config.content).with_special_tokens(config.control_tokens))
            }
            Some((ToolParserKind::Xtml, _, _)) => Self::Xtml(super::xtml::XtmlOutput::new(
                config.content,
                config.control_tokens,
            )),
            Some((ToolParserKind::MiniMaxXml, _, _)) => Self::MiniMaxXml(
                TaggedOutput::new(config.content).with_reasoning(reasoning, &config.control_tokens),
            ),
            Some((ToolParserKind::GemmaCall, _, _)) => Self::GemmaCall(
                TaggedOutput::new(config.content).with_reasoning(reasoning, &config.control_tokens),
            ),
            Some((ToolParserKind::TaggedJson, _, _)) => {
                let tool = config.syntax.tools.as_ref().unwrap();
                Self::TaggedJson(
                    TaggedOutput::new(config.content)
                        .with_tool_delimiters(&tool.open, &tool.close)
                        .with_reasoning(reasoning, &config.control_tokens),
                )
            }
            None => Self::Text(
                TaggedOutput::new(config.content).with_reasoning(reasoning, &config.control_tokens),
            ),
        }
    }

    /// Whether the parser `new` selects gates reasoning delimiters by token identity.
    /// XTML, recipient-header, and content-header framing carry their own control tokens.
    pub fn gates_reasoning_tokens(syntax: &FrontendContract) -> bool {
        match syntax.tools.as_ref().map(|t| t.kind) {
            Some(ToolParserKind::Xtml | ToolParserKind::Atem | ToolParserKind::TmlJson) => false,
            Some(
                ToolParserKind::Dsml
                | ToolParserKind::QwenCoder
                | ToolParserKind::GlmArgumentTags
                | ToolParserKind::MiniMaxXml
                | ToolParserKind::GemmaCall
                | ToolParserKind::TaggedJson
                | ToolParserKind::DelimitedArgsJson,
            )
            | None => true,
        }
    }

    /// The markers of the framing that `tool` writes, each of which must be one tokenizer token.
    pub(crate) fn envelope_markers(tool: &ToolParser) -> Vec<&str> {
        match tool.kind {
            ToolParserKind::Xtml => vec!["<|open|>", "<|close|>", "<|sep|>"],
            ToolParserKind::Atem => vec!["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
            ToolParserKind::TmlJson => super::tml::CONTROL_MARKERS.to_vec(),
            ToolParserKind::DelimitedArgsJson => {
                let mut markers = vec![tool.open.as_str(), tool.args_marker.as_str()];
                if !tool.call_id_marker.is_empty() {
                    markers.push(tool.call_id_marker.as_str());
                }
                markers
            }
            ToolParserKind::QwenCoder
            | ToolParserKind::GlmArgumentTags
            | ToolParserKind::Dsml
            | ToolParserKind::MiniMaxXml
            | ToolParserKind::GemmaCall
            | ToolParserKind::TaggedJson => vec![],
        }
    }

    /// The delimiter strings that the prepared syntax names: its reasoning delimiters and terminal
    /// markers, and the delimiters of the tool-call parser the contract selects. Fixed-syntax tool
    /// kinds list their own markers here, while `TaggedJson` and `DelimitedArgsJson` read their
    /// markers from the contract; every new kind must be handled here.
    pub fn declared_markers(syntax: &FrontendContract) -> Vec<&str> {
        use super::tagged::ToolDialect;
        fn dialect<D: ToolDialect>() -> Vec<&'static str> {
            [D::OPEN, D::CLOSE]
                .into_iter()
                .chain(D::FUNCTION.into_iter().flat_map(|(open, close)| [open, close]))
                .collect()
        }
        let mut markers = Vec::new();
        if let Some(reasoning) = &syntax.reasoning {
            markers.extend([reasoning.open.as_str(), reasoning.close.as_str()]);
            markers.extend(reasoning.terminal_markers.iter().map(String::as_str));
        }
        if let Some(tools) = &syntax.tools {
            markers.extend(match tools.kind {
                ToolParserKind::QwenCoder => dialect::<super::chatml::FunctionTags<true>>(),
                ToolParserKind::GlmArgumentTags => [
                    dialect::<super::argument_tags::ArgumentTags>(),
                    super::argument_tags::ARGUMENT_MARKERS.to_vec(),
                ]
                .concat(),
                ToolParserKind::MiniMaxXml => dialect::<super::minimax_xml::MiniMaxXml>(),
                ToolParserKind::GemmaCall => dialect::<super::gemma_call::GemmaCall>(),
                ToolParserKind::TaggedJson => vec![tools.open.as_str(), tools.close.as_str()],
                ToolParserKind::Dsml => super::dsml::CONTROL_MARKERS.to_vec(),
                ToolParserKind::Xtml
                | ToolParserKind::Atem
                | ToolParserKind::TmlJson
                | ToolParserKind::DelimitedArgsJson => Self::envelope_markers(tools),
            });
        }
        markers
    }

    pub fn grammar_envelope(config: &OutputConfig) -> Option<crate::grammar::OutputEnvelope> {
        let mut envelope = match config
            .syntax
            .tools
            .as_ref()
            .map(|t| (t.kind, t.wrapping_newlines, t.tag_separator.as_str()))
        {
            Some((kind @ (ToolParserKind::Atem | ToolParserKind::TmlJson), _, _)) => Some(crate::grammar::OutputEnvelope {
                recipient: Some(crate::grammar::RecipientEnvelope {
                    syntax: kind,
                    start: config.content.start,
                    tools: config.content.tools.iter().filter_map(|t| t["function"]["name"].as_str().map(str::to_owned)).collect(),
                }), delimited_args: None, reasoning_end: None, tool: None, function: None,
                tool_ends_reasoning: false, response: None, message_close: None, tool_body_start: false,
            }),
            Some((ToolParserKind::DelimitedArgsJson, _, _)) => {
                let tool = config.syntax.tools.as_ref().unwrap();
                let has_control =
                    |marker: &str| config.control_tokens.iter().any(|(_, m)| m == marker);
                let reasoning = config
                    .syntax
                    .reasoning
                    .as_ref()
                    .filter(|r| has_control(&r.open) && has_control(&r.close));
                Some(crate::grammar::OutputEnvelope {
                    recipient: None,
                    delimited_args: Some(crate::grammar::DelimitedArgsEnvelope {
                        start: config.content.start,
                        call_open: tool.open.clone(),
                        args_marker: tool.args_marker.clone(),
                        call_id_marker: (!tool.call_id_marker.is_empty())
                            .then(|| tool.call_id_marker.clone()),
                        reasoning_open: reasoning.map(|r| r.open.clone()),
                        reasoning_close: reasoning.map(|r| r.close.clone()),
                        tools: config
                            .content
                            .tools
                            .iter()
                            .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                            .collect(),
                    }),
                    reasoning_end: reasoning.map(|r| r.close.clone().into()),
                    tool: None,
                    function: None,
                    tool_ends_reasoning: false,
                    response: None,
                    message_close: None,
                    tool_body_start: false,
                })
            }
            Some((ToolParserKind::QwenCoder, 0, _)) => {
                TaggedOutput::<super::chatml::FunctionTags<false>>::grammar_envelope(
                    &config.content,
                )
            }
            Some((ToolParserKind::QwenCoder, _, _)) => {
                TaggedOutput::<super::chatml::FunctionTags<true>>::grammar_envelope(&config.content)
            }
            Some((ToolParserKind::GlmArgumentTags, _, _)) => {
                TaggedOutput::<super::argument_tags::ArgumentTags>::grammar_envelope(
                    &config.content,
                )
            }
            Some((ToolParserKind::Dsml, _, " ")) => {
                super::dsml::DsmlOutput::<true>::grammar_envelope(&config.content)
            }
            Some((ToolParserKind::Dsml, _, _)) => {
                super::dsml::DsmlOutput::<false>::grammar_envelope(&config.content)
            }
            Some((ToolParserKind::Xtml, _, _)) => Some(crate::grammar::OutputEnvelope {
                recipient: None,
                delimited_args: None,
                reasoning_end: config
                    .content
                    .start
                    .eq(&super::tagged::OutputStart::Reasoning)
                    .then_some("<|close|>think<|sep|><|open|>response<|sep|>".into()),
                tool: (!config.content.tools.is_empty()).then_some((
                    super::xtml::TOOLS_OPEN.into(),
                    super::xtml::TOOLS_CLOSE.into(),
                )),
                function: None,
                tool_ends_reasoning: false,
                response: Some(("", super::xtml::RESPONSE_CLOSE)),
                message_close: Some(super::xtml::MESSAGE_CLOSE),
                tool_body_start: false,
            }),
            Some((ToolParserKind::MiniMaxXml, _, _)) => {
                TaggedOutput::<super::minimax_xml::MiniMaxXml>::grammar_envelope(&config.content)
            }
            Some((ToolParserKind::GemmaCall, _, _)) => {
                TaggedOutput::<super::gemma_call::GemmaCall>::grammar_envelope(&config.content)
            }
            Some((ToolParserKind::TaggedJson, _, _)) => {
                TaggedOutput::<super::tagged_json::TaggedJson>::grammar_envelope(&config.content)
                    .map(|mut envelope| {
                        if let Some(tool) = config.syntax.tools.as_ref() {
                            envelope.tool = (!config.content.tools.is_empty())
                                .then_some((tool.open.clone().into(), tool.close.clone().into()));
                        }
                        envelope
                    })
            }
            None => Some(crate::grammar::OutputEnvelope {
                recipient: None,
                delimited_args: None,
                reasoning_end: (config.content.start == super::tagged::OutputStart::Reasoning)
                    .then_some("</think>".into()),
                tool: None,
                function: None,
                tool_ends_reasoning: false,
                response: None,
                message_close: None,
                tool_body_start: false,
            }),
        }?;
        let tagged_reasoning = !matches!(
            config.syntax.tools.as_ref().map(|t| t.kind),
            Some(
                ToolParserKind::Dsml
                    | ToolParserKind::Xtml
                    | ToolParserKind::Atem
                    | ToolParserKind::TmlJson
                    | ToolParserKind::DelimitedArgsJson
            )
        );
        if tagged_reasoning && config.content.start == super::tagged::OutputStart::Reasoning {
            if let Some(reasoning) = config.syntax.reasoning.as_ref() {
                if !matches!(
                    reasoning.kind,
                    ReasoningParserKind::XtmlThink
                        | ReasoningParserKind::RecipientHeaders
                        | ReasoningParserKind::ContentHeaders
                ) {
                    envelope.reasoning_end = Some(reasoning.close.clone().into());
                }
            }
        }
        envelope.tool_ends_reasoning = config.syntax.reasoning.as_ref().is_some_and(|r| {
            envelope
                .tool
                .as_ref()
                .is_some_and(|(open, _)| r.terminal_markers.iter().any(|m| m == open.as_ref()))
        });
        Some(envelope)
    }

    pub fn reasoning_open(&self) -> bool {
        dispatch!(self, parser => parser.reasoning_open())
    }

    pub fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        dispatch!(self, parser => parser.push(input))
    }
    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        dispatch!(self, parser => parser.finish(cause))
    }
}

impl ModelOutput for OutputPipeline {
    type Config = OutputConfig;
    fn new(config: Self::Config) -> Self {
        OutputPipeline::new(config)
    }
    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        OutputPipeline::grammar_envelope(config)
    }
    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        dispatch!(self, parser => parser.content_spans())
    }
    fn consumed_bytes(&self) -> usize {
        dispatch!(self, parser => parser.consumed_bytes())
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        OutputPipeline::push(self, input)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        OutputPipeline::finish(self, cause)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn run(
        syntax: FrontendContract,
        text: &str,
        tools: Vec<serde_json::Value>,
        structured: bool,
    ) -> serde_json::Value {
        let mut parser = OutputPipeline::new(OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured,
                start: crate::output::tagged::OutputStart::Content,
                tools,
            },
        });
        let mut output = Accumulator::new("contract".into());
        for character in text.chars() {
            output
                .apply(parser.push(Input::Text(&character.to_string())).unwrap())
                .unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        output.message()
    }

    #[test]
    fn reasoning_state_follows_recognized_closes_and_tool_boundaries() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        });
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let config = |syntax| OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"function":{"name":"lookup"}})],
            },
        };
        let mut parser = OutputPipeline::new(config(syntax.clone()));
        assert!(parser.reasoning_open());
        parser.push(Input::Text("plan<tool_call>")).unwrap();
        parser.push(Input::Text("\n<funct")).unwrap();
        parser.push(Input::Text("ion=lookup></function>")).unwrap();
        parser.push(Input::Text("</tool_call>")).unwrap();
        assert!(!parser.reasoning_open());
        let mut parser = OutputPipeline::new(config(syntax.clone()));
        parser.push(Input::Text("mention <tool_call>")).unwrap();
        assert!(!parser.reasoning_open());
        parser.push(Input::Text(" in prose")).unwrap();
        assert!(parser.reasoning_open());
        parser.push(Input::Text("</think>")).unwrap();
        assert!(!parser.reasoning_open());
        for (separator, opener) in [("", "<｜DSML｜tool_calls>"), (" ", "<｜DSML｜ calls>")] {
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::Dsml,
                wrapping_newlines: 0,
                tag_separator: separator.into(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            for boundary in ["</think>", opener] {
                let mut parser = OutputPipeline::new(config(syntax.clone()));
                assert!(parser.reasoning_open());
                parser.push(Input::Text("\n")).unwrap();
                assert!(parser.reasoning_open());
                parser.push(Input::Text(boundary)).unwrap();
                assert!(!parser.reasoning_open(), "{boundary}");
            }
        }
    }

    #[test]
    fn absent_parsers_preserve_plain_and_structured_content() {
        use super::super::tagged::ToolDialect;
        assert!(PlainText::parse("body", &[]).is_err());
        assert!(PlainText::parse_eos("body", &[]).is_err());
        for structured in [false, true] {
            let text = "{\"literal\":\"<think>content</think><tool_call>\"}";
            assert_eq!(
                run(
                    crate::model::testing::metadata().frontend,
                    text,
                    vec![],
                    structured
                )["content"],
                text
            );
        }
    }

    #[test]
    fn tool_parser_does_not_implicitly_enable_reasoning() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let tools = vec![json!({"type":"function","function":{"name":"lookup"}})];
        let result = run(
            syntax.clone(),
            "<think>literal</think><tool_call><function=lookup></function></tool_call>",
            tools,
            false,
        );
        assert_eq!(result["content"], "<think>literal</think>");
        assert!(result.get("reasoning_content").is_none());
        assert_eq!(result["tool_calls"][0]["function"]["name"], "lookup");
        syntax.tools = None;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let result = run(syntax, "<think>plan</think>answer", vec![], false);
        assert_eq!(result["reasoning_content"], "plan");
        assert_eq!(result["content"], "answer");
    }
    #[test]
    fn mm_think_and_namespace_tools_stream_at_every_utf8_boundary() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::MiniMaxXml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::MmThink,
            open: "<mm:think>".into(),
            close: "</mm:think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{"n":{"type":"integer"}}}}}),
        ];
        let text = "</mm:think><mm:think>café 世界</mm:think>Searching. ]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name='lookup'>]<]minimax[>[<n>3]<]minimax[>[</n>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=lookup>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=search>]<]minimax[>[<q>7]<]minimax[>[</q>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let config = OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![],
                content: TaggedConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    structured: false,
                    tools: tools.clone(),
                },
            };
            let mut parser = OutputPipeline::new(config);
            let mut output = Accumulator::new("xml".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let result = output.message();
            assert_eq!(result["reasoning_content"], "café 世界", "split {split}");
            assert_eq!(result["content"], "Searching. ", "split {split}");
            assert_eq!(
                result["tool_calls"][0]["function"]["arguments"],
                "{\"n\":3}"
            );
            assert_eq!(result["tool_calls"][1]["function"]["arguments"], "{}");
            assert_eq!(result["tool_calls"][2]["function"]["name"], "search");
            assert_eq!(
                result["tool_calls"][2]["function"]["arguments"],
                "{\"q\":\"7\"}"
            );
        }
        assert_eq!(
            run(
                syntax.clone(),
                "</mm:think>answer</mm:think>",
                vec![],
                false
            )["content"],
            "answer</mm:think>"
        );
        let config = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                start: crate::output::tagged::OutputStart::Reasoning,
                structured: true,
                tools: vec![],
            },
        };
        assert_eq!(
            OutputPipeline::grammar_envelope(&config)
                .unwrap()
                .reasoning_end
                .as_deref(),
            Some("</mm:think>")
        );
        let mut parser = OutputPipeline::new(config.clone());
        assert_eq!(
            parser
                .push(Input::Text("plan</mm:think>{\"ok\":true}"))
                .unwrap(),
            vec![
                Event::Reasoning("plan".into()),
                Event::Content("{\"ok\":true}".into())
            ]
        );
    }

    #[test]
    fn channel_thought_and_gemma_calls_stream_at_every_utf8_boundary() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GemmaCall,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec!["<|tool_call>".into()],
        });
        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{"n":{"type":"integer"}}}}}),
        ];
        let stream = |text: &str, split: usize, start| {
            let mut parser = OutputPipeline::new(OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![],
                content: TaggedConfig {
                    start,
                    structured: false,
                    tools: tools.clone(),
                },
            });
            let mut output = Accumulator::new("gemma".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            output.message()
        };
        let content = crate::output::tagged::OutputStart::Content;
        let text = "<|channel>thought\ncafé 世界\n<channel|>Checking. <|tool_call>call:lookup{n:3,q:<|\"|>a,b<|\"|>}<tool_call|><|tool_call>call:other{}<tool_call|>";
        for split in text.char_indices().map(|(at, _)| at) {
            let result = stream(text, split, content);
            assert_eq!(result["reasoning_content"], "café 世界", "split {split}");
            assert_eq!(result["content"], "Checking. ", "split {split}");
            assert_eq!(
                result["tool_calls"][0]["function"]["arguments"],
                "{\"n\":3,\"q\":\"a,b\"}"
            );
            assert_eq!(result["tool_calls"][1]["function"]["name"], "other");
            assert_eq!(result["tool_calls"][1]["function"]["arguments"], "{}");
        }
        let text = "<|channel>thought\nplan<|tool_call>call:lookup{n:1}<tool_call|>";
        for split in text.char_indices().map(|(at, _)| at) {
            let result = stream(text, split, content);
            assert_eq!(result["reasoning_content"], "plan", "split {split}");
            assert_eq!(result["tool_calls"][0]["function"]["arguments"], "{\"n\":1}");
        }
        let result = stream("<channel|>answer", 0, content);
        assert_eq!(result["content"], "answer");
        assert!(result.get("reasoning_content").is_none());
        let reasoning = crate::output::tagged::OutputStart::Reasoning;
        let text = "resume\n<channel|>Done.";
        for split in text.char_indices().map(|(at, _)| at) {
            let result = stream(text, split, reasoning);
            assert_eq!(result["reasoning_content"], "resume", "split {split}");
            assert_eq!(result["content"], "Done.", "split {split}");
        }
        let envelope = OutputPipeline::grammar_envelope(&OutputConfig {
            syntax: syntax.clone(),
            control_tokens: vec![],
            content: TaggedConfig {
                start: reasoning,
                structured: true,
                tools: tools.clone(),
            },
        })
        .unwrap();
        assert_eq!(envelope.reasoning_end.as_deref(), Some("<channel|>"));
        assert_eq!(
            envelope
                .tool
                .as_ref()
                .map(|(open, close)| (open.as_ref(), close.as_ref())),
            Some(("<|tool_call>", "<tool_call|>"))
        );
        assert!(envelope.tool_ends_reasoning);
    }

    /// Pieces marked `true` arrive as their delimiter token and then its text.
    /// Feed 0 sends each text after its token, feed 1 delays delimiter text into
    /// the next push, and feed 2 sends one character per push.
    fn delimited(
        syntax: &FrontendContract,
        start: crate::output::tagged::OutputStart,
        tools: &[serde_json::Value],
        pieces: &[(bool, &str)],
        feed: usize,
    ) -> serde_json::Value {
        let reasoning = syntax.reasoning.as_ref().unwrap();
        let control_tokens = [(1, reasoning.open.clone()), (2, reasoning.close.clone())];
        delimited_by(syntax, &control_tokens, start, tools, pieces, feed)
    }

    fn delimited_by(
        syntax: &FrontendContract,
        control_tokens: &[(u32, String)],
        start: crate::output::tagged::OutputStart,
        tools: &[serde_json::Value],
        pieces: &[(bool, &str)],
        feed: usize,
    ) -> serde_json::Value {
        let control_tokens = control_tokens.to_vec();
        let mut parser = OutputPipeline::new(OutputConfig {
            syntax: syntax.clone(),
            control_tokens: control_tokens.clone(),
            content: TaggedConfig {
                structured: false,
                start,
                tools: tools.to_vec(),
            },
        });
        let mut output = Accumulator::new("delimited".into());
        let mut push = |input: Input<'_>| {
            output.apply(parser.push(input).unwrap()).unwrap();
        };
        let mut delayed = String::new();
        for &(token, text) in pieces {
            if token {
                let id = control_tokens.iter().find(|(_, m)| m == text).unwrap().0;
                push(Input::Token(id));
            }
            match feed {
                0 => push(Input::Text(text)),
                1 if token => delayed.push_str(text),
                1 => push(Input::Text(&(std::mem::take(&mut delayed) + text))),
                _ => {
                    for character in text.chars() {
                        push(Input::Text(&character.to_string()));
                    }
                }
            }
        }
        push(Input::Text(&delayed));
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        output.message()
    }

    /// Each entry is an optional control-token ID and the text it decodes to.
    /// Feed 0 pushes each entry separately, feed 1 splits every text into single
    /// characters, and feed 2 pushes every token first and all text in one piece.
    fn pushes_message(
        syntax: &FrontendContract,
        control_tokens: &[(u32, String)],
        start: crate::output::tagged::OutputStart,
        tools: &[serde_json::Value],
        pushes: &[(Option<u32>, &str)],
        feed: usize,
    ) -> serde_json::Value {
        let mut parser = OutputPipeline::new(OutputConfig {
            syntax: syntax.clone(),
            control_tokens: control_tokens.to_vec(),
            content: TaggedConfig {
                structured: false,
                start,
                tools: tools.to_vec(),
            },
        });
        let mut output = Accumulator::new("delimiters".into());
        let mut send = |parser: &mut OutputPipeline, input: Input<'_>| {
            output.apply(parser.push(input).unwrap()).unwrap();
        };
        if feed == 2 {
            for (token, _) in pushes {
                if let Some(token) = token {
                    send(&mut parser, Input::Token(*token));
                }
            }
            let text: String = pushes.iter().map(|(_, text)| *text).collect();
            send(&mut parser, Input::Text(&text));
        } else {
            for (token, text) in pushes {
                if let Some(token) = token {
                    send(&mut parser, Input::Token(*token));
                }
                if feed == 0 {
                    send(&mut parser, Input::Text(text));
                } else {
                    for character in text.chars() {
                        send(&mut parser, Input::Text(&character.to_string()));
                    }
                }
            }
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        output.message()
    }

    fn contract(source: &str) -> FrontendContract {
        serde_json::from_str::<crate::model::PreparedContract>(source)
            .unwrap()
            .frontend
    }

    /// The reported GLM-5.3 shape: reasoning, its close delimiter token, a short
    /// answer, a second close delimiter token, then the rest of the answer. The
    /// model's template treats every close delimiter in an assistant message as a
    /// reasoning boundary, so a delimiter generated as its token never reaches
    /// content. Every parser that gates reasoning delimiters by token identity
    /// follows the same rule.
    #[test]
    fn close_delimiter_tokens_after_reasoning_never_become_content() {
        use crate::output::tagged::OutputStart;
        let qwen = contract(include_str!("../../tests/support/contracts/qwen38.json"));
        let glm = contract(include_str!("../../tests/support/contracts/glm53.json"));
        let mimo = contract(include_str!("../../tests/support/contracts/mimo_v2.json"));
        let control = [(1, "<think>".to_owned()), (2, "</think>".to_owned())];
        let text = |text| (None, text);
        let close = (Some(2), "</think>");
        let pieces = [
            text("Reason."),
            close,
            text("**CFM6HF6M, 11."),
            close,
            text("**CFM6HF6M, 11**\n\nThe vault access code is CFM6HF6M."),
        ];
        let reasoning = "Reason.";
        let content = "**CFM6HF6M, 11.**CFM6HF6M, 11**\n\nThe vault access code is CFM6HF6M.";
        for (name, syntax) in [("glm", &glm), ("qwen", &qwen), ("mimo", &mimo)] {
            for feed in 0..3 {
                let message =
                    pushes_message(syntax, &control, OutputStart::Reasoning, &[], &pieces, feed);
                assert_eq!(message["reasoning_content"], reasoning, "{name} feed {feed}");
                assert_eq!(message["content"], content, "{name} feed {feed}");
            }
        }
        // Without a tool parser the pipeline still gates the declared delimiters.
        let mut plain = glm.clone();
        plain.tools = None;
        for feed in 0..3 {
            let message =
                pushes_message(&plain, &control, OutputStart::Reasoning, &[], &pieces, feed);
            assert_eq!(message["reasoning_content"], reasoning, "feed {feed}");
            assert_eq!(message["content"], content, "feed {feed}");
        }

        let mut minimax = qwen.clone();
        minimax.tools = Some(ToolParser {
            kind: ToolParserKind::MiniMaxXml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        minimax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::MmThink,
            open: "<mm:think>".into(),
            close: "</mm:think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let minimax_control = [
            (1, "<mm:think>".to_owned()),
            (2, "</mm:think>".to_owned()),
        ];
        let minimax_pieces = [
            text("Reason."),
            (Some(2), "</mm:think>"),
            text("**CFM6HF6M, 11."),
            (Some(2), "</mm:think>"),
            text("**CFM6HF6M, 11**\n\nThe vault access code is CFM6HF6M."),
        ];
        for feed in 0..3 {
            let message = pushes_message(
                &minimax,
                &minimax_control,
                OutputStart::Reasoning,
                &[],
                &minimax_pieces,
                feed,
            );
            assert_eq!(message["reasoning_content"], reasoning, "feed {feed}");
            assert_eq!(message["content"], content, "feed {feed}");
        }

        let mut gemma = qwen.clone();
        gemma.tools = Some(ToolParser {
            kind: ToolParserKind::GemmaCall,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        gemma.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec!["<|tool_call>".into()],
        });
        let gemma_control = [(2, "<channel|>".to_owned())];
        let gemma_pieces = [
            text("<|channel>thought\nReason.\n"),
            (Some(2), "<channel|>"),
            text("Answer. "),
            (Some(2), "<channel|>"),
            text("More."),
        ];
        for feed in 0..3 {
            let message = pushes_message(
                &gemma,
                &gemma_control,
                OutputStart::Content,
                &[],
                &gemma_pieces,
                feed,
            );
            assert_eq!(message["reasoning_content"], reasoning, "feed {feed}");
            assert_eq!(message["content"], "Answer. More.", "feed {feed}");
        }
    }

    /// The same shape with a plain-text close delimiter spelling: only the token
    /// is protocol markup, so the spelling stays answer text.
    #[test]
    fn plain_close_delimiter_spellings_remain_content() {
        use crate::output::tagged::OutputStart;
        let glm = contract(include_str!("../../tests/support/contracts/glm53.json"));
        let control = [(1, "<think>".to_owned()), (2, "</think>".to_owned())];
        let pieces = [
            (None, "Reason."),
            (Some(2), "</think>"),
            (None, "The answer is 42. Write </think> to close."),
        ];
        for feed in 0..3 {
            let message =
                pushes_message(&glm, &control, OutputStart::Reasoning, &[], &pieces, feed);
            assert_eq!(message["reasoning_content"], "Reason.", "feed {feed}");
            assert_eq!(
                message["content"], "The answer is 42. Write </think> to close.",
                "feed {feed}"
            );
        }
    }

    /// Dropping the delimiter token leaves content spans on the emitted answer
    /// bytes and counts the dropped bytes as consumed.
    #[test]
    fn dropped_close_delimiters_keep_content_spans_and_consumed_bytes() {
        use crate::output::tagged::OutputStart;
        let glm = contract(include_str!("../../tests/support/contracts/glm53.json"));
        let control = [(1, "<think>".to_owned()), (2, "</think>".to_owned())];
        let pushes = [
            (None, "Reason."),
            (Some(2), "</think>"),
            (None, "Answer."),
            (Some(2), "</think>"),
            (None, "More."),
        ];
        let mut parser = OutputPipeline::new(OutputConfig {
            syntax: glm,
            control_tokens: control.to_vec(),
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![],
            },
        });
        let mut composer = String::new();
        let mut spans = vec![];
        let mut content = String::new();
        for (token, text) in pushes {
            if let Some(token) = token {
                assert!(parser.push(Input::Token(token)).unwrap().is_empty());
            }
            composer.push_str(text);
            let events = parser.push(Input::Text(text)).unwrap();
            let mut emitted = parser.content_spans().into_iter();
            for event in events {
                if let Event::Content(fragment) = event {
                    let range = emitted.next().flatten().expect("content lacks a span");
                    assert_eq!(&composer[range.clone()], fragment);
                    content.push_str(&fragment);
                    spans.push(range);
                }
            }
            assert_eq!(parser.consumed_bytes(), composer.len());
        }
        assert_eq!(content, "Answer.More.");
        assert_eq!(parser.consumed_bytes(), composer.len());
        let close = composer.rfind("</think>").unwrap();
        assert!(
            spans.iter().all(|range| !range.contains(&close)),
            "{spans:?} covers the dropped delimiter at {close}"
        );
        assert!(spans.windows(2).all(|pair| pair[0].end <= pair[1].start));
    }

    /// XTML channels carry their own control tokens. A reasoning close delimiter
    /// generated as its control tokens in the response channel is protocol
    /// markup, not answer text, and ordinary text escapes its `<` bytes so only
    /// control-token text matches a raw marker.
    #[test]
    fn xml_reasoning_close_after_reasoning_never_becomes_content() {
        use crate::output::tagged::OutputStart;
        let mut syntax = contract(include_str!("../../tests/support/contracts/qwen38.json"));
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::XtmlThink,
            open: "<|open|>think<|sep|>".into(),
            close: "<|close|>think<|sep|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let control = [
            (101, "<|open|>".to_owned()),
            (102, "<|close|>".to_owned()),
            (103, "<|sep|>".to_owned()),
        ];
        let pieces = [
            (None, "Reason."),
            (Some(102), "<|close|>"),
            (None, "think"),
            (Some(103), "<|sep|>"),
            (Some(101), "<|open|>"),
            (None, "response"),
            (Some(103), "<|sep|>"),
            (None, "Answer. "),
            (Some(102), "<|close|>"),
            (None, "think"),
            (Some(103), "<|sep|>"),
            (None, "More."),
        ];
        for feed in 0..3 {
            let message =
                pushes_message(&syntax, &control, OutputStart::Reasoning, &[], &pieces, feed);
            assert_eq!(message["reasoning_content"], "Reason.", "feed {feed}");
            assert_eq!(message["content"], "Answer. More.", "feed {feed}");
        }
        // A spelled close delimiter stays answer text.
        let pieces = [
            (None, "Reason."),
            (Some(102), "<|close|>"),
            (None, "think"),
            (Some(103), "<|sep|>"),
            (Some(101), "<|open|>"),
            (None, "response"),
            (Some(103), "<|sep|>"),
            (None, "Write <|close|>think<|sep|> to close."),
        ];
        for feed in 0..3 {
            let message =
                pushes_message(&syntax, &control, OutputStart::Reasoning, &[], &pieces, feed);
            assert_eq!(
                message["content"], "Write <|close|>think<|sep|> to close.",
                "feed {feed}"
            );
        }
    }

    #[test]
    fn finish_releases_text_held_for_a_delimiter_token() {
        use crate::output::tagged::OutputStart;
        let qwen = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        let reasoning = qwen.reasoning.as_ref().unwrap();
        let control_tokens = vec![(1, reasoning.open.clone()), (2, reasoning.close.clone())];
        for (start, token, held) in [
            (OutputStart::Reasoning, 2, "</thi"),
            (OutputStart::Content, 1, "<thi"),
        ] {
            for cause in [
                Termination::Eos,
                Termination::OutputLimit,
                Termination::UserStop,
                Termination::Cancelled,
                Termination::ExecutionError,
            ] {
                let mut parser = OutputPipeline::new(OutputConfig {
                    syntax: qwen.clone(),
                    control_tokens: control_tokens.clone(),
                    content: TaggedConfig {
                        structured: false,
                        start,
                        tools: vec![],
                    },
                });
                let mut events = parser.push(Input::Text("plan")).unwrap();
                events.extend(parser.push(Input::Token(token)).unwrap());
                events.extend(parser.push(Input::Text(held)).unwrap());
                events.extend(parser.finish(cause).unwrap());
                let text: String = events
                    .iter()
                    .map(|event| match event {
                        Event::Reasoning(text) if start == OutputStart::Reasoning => text.as_str(),
                        Event::Content(text) if start == OutputStart::Content => text.as_str(),
                        event => panic!("{event:?} for {start:?} {cause:?}"),
                    })
                    .collect();
                let discarded =
                    matches!(cause, Termination::Cancelled | Termination::ExecutionError);
                let expected = if discarded {
                    "plan".to_owned()
                } else {
                    format!("plan{held}")
                };
                assert_eq!(text, expected, "{start:?} {cause:?}");
            }
        }
    }

    #[test]
    fn single_token_reasoning_delimiters_leave_spelled_tags_as_text() {
        use crate::output::tagged::OutputStart;
        let contract = |source: &str| {
            serde_json::from_str::<crate::model::PreparedContract>(source)
                .unwrap()
                .frontend
        };
        let qwen = contract(include_str!("../../tests/support/contracts/qwen38.json"));
        let glm = contract(include_str!("../../tests/support/contracts/glm53.json"));
        let mimo = contract(include_str!("../../tests/support/contracts/mimo_v2.json"));
        let (open, close) = ((true, "<think>"), (true, "</think>"));
        let text = |text| (false, text);
        let cases: &[(&[(bool, &str)], &str, &str)] = &[
            (
                &[
                    text("Closes with </think> first.\nKeep it short."),
                    close,
                    text("The answer is 42."),
                ],
                "Closes with </think> first.\nKeep it short.",
                "The answer is 42.",
            ),
            (
                &[text("Mention <think> here."), close, text("OK")],
                "Mention <think> here.",
                "OK",
            ),
            (
                &[text("plan"), close, text("Write </think> to close.")],
                "plan",
                "Write </think> to close.",
            ),
            (
                &[
                    text("plan"),
                    close,
                    text("Write <think> to open, then text."),
                ],
                "plan",
                "Write <think> to open, then text.",
            ),
            (
                &[
                    text("plan"),
                    close,
                    text("The `<think>` and `</think>` tags mark reasoning."),
                ],
                "plan",
                "The `<think>` and `</think>` tags mark reasoning.",
            ),
            (
                &[
                    text("plan"),
                    close,
                    text("answer "),
                    open,
                    text("more"),
                    close,
                    text("done"),
                ],
                "planmore",
                "answer done",
            ),
        ];
        for syntax in [&qwen, &glm, &mimo] {
            for (pieces, reasoning, content) in cases {
                for feed in 0..3 {
                    let message = delimited(syntax, OutputStart::Reasoning, &[], pieces, feed);
                    assert_eq!(
                        message["reasoning_content"], *reasoning,
                        "{pieces:?} feed {feed}"
                    );
                    assert_eq!(message["content"], *content, "{pieces:?} feed {feed}");
                }
            }
        }
        for feed in 0..3 {
            let message = delimited(
                &qwen,
                OutputStart::Reasoning,
                &[],
                &[
                    text("Closes with </think> first.\n"),
                    close,
                    text("\n\nThe answer is 42."),
                ],
                feed,
            );
            assert_eq!(message["reasoning_content"], "Closes with </think> first.");
            assert_eq!(message["content"], "The answer is 42.");
        }

        let tools = [json!({"type":"function","function":{"name":"lookup"}})];
        let call = "<tool_call><function=lookup></function></tool_call>";
        let implicit = format!("Look up Paris.{call}");
        let tool_cases: &[(&[(bool, &str)], &str, &str, usize)] = &[
            (
                &[open, text("Look up Paris."), close, close, text(call)],
                "Look up Paris.",
                "",
                1,
            ),
            (&[open, text(&implicit)], "Look up Paris.", "", 1),
            (
                &[text("plan"), close, text("Note: </think> stays.")],
                "plan",
                "Note: </think> stays.",
                0,
            ),
            (
                &[text("Use <think> literally."), close, text("ok")],
                "Use <think> literally.",
                "ok",
                0,
            ),
        ];
        for syntax in [&qwen, &mimo] {
            for (pieces, reasoning, content, calls) in tool_cases {
                for feed in 0..3 {
                    let message = delimited(syntax, OutputStart::Reasoning, &tools, pieces, feed);
                    assert_eq!(
                        message["reasoning_content"], *reasoning,
                        "{pieces:?} feed {feed}"
                    );
                    assert_eq!(
                        message["content"].as_str().unwrap_or_default(),
                        *content,
                        "{pieces:?} feed {feed}"
                    );
                    assert_eq!(
                        message
                            .get("tool_calls")
                            .map_or(0, |c| c.as_array().unwrap().len()),
                        *calls,
                        "{pieces:?} feed {feed}"
                    );
                }
            }
        }

        // A prose mention of the opener is not a call, so it does not own a later
        // close delimiter token: that token is still protocol markup and must not
        // become content. The mention stays buffered until the delimiter token
        // resolves it as prose, which is the state the opener check inspects. Both
        // the Qwen function-tag and GLM argument-tag dialects run the shape:
        // reasoning, the first close token, the mention, a second close token, then
        // the rest of the sentence.
        let prose = "Mention <tool_call> ";
        let prose_cases: &[(&str, &FrontendContract)] = &[("qwen", &qwen), ("glm", &glm)];
        for (name, syntax) in prose_cases {
            for feed in 0..3 {
                let message = delimited(
                    syntax,
                    OutputStart::Reasoning,
                    &tools,
                    &[text("Plan."), close, text(prose), close, text("in prose.")],
                    feed,
                );
                let content = message["content"].as_str().unwrap_or_default();
                assert_eq!(message["reasoning_content"], "Plan.", "{name} feed {feed}");
                assert_eq!(
                    content, "Mention <tool_call> in prose.",
                    "{name} feed {feed}"
                );
                assert!(!content.contains("</think>"), "{name} feed {feed}");
                assert_eq!(
                    message
                        .get("tool_calls")
                        .map_or(0, |c| c.as_array().unwrap().len()),
                    0,
                    "{name} feed {feed}"
                );
            }
        }

        let mut minimax = crate::model::testing::metadata().frontend;
        minimax.tools = Some(ToolParser {
            kind: ToolParserKind::MiniMaxXml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        minimax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::MmThink,
            open: "<mm:think>".into(),
            close: "</mm:think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        for (pieces, reasoning, content) in [
            (
                &[(true, "</mm:think>"), text("answer</mm:think>")][..],
                None,
                "answer</mm:think>",
            ),
            (&[text("</mm:think>answer")][..], None, "</mm:think>answer"),
            (
                &[
                    (true, "<mm:think>"),
                    text("Quote </mm:think> here."),
                    (true, "</mm:think>"),
                    text("done"),
                ][..],
                Some("Quote </mm:think> here."),
                "done",
            ),
        ] {
            for feed in 0..3 {
                let message = delimited(&minimax, OutputStart::Content, &[], pieces, feed);
                assert_eq!(
                    message.get("reasoning_content").and_then(|r| r.as_str()),
                    reasoning,
                    "{pieces:?} feed {feed}"
                );
                assert_eq!(message["content"], content, "{pieces:?} feed {feed}");
            }
        }
    }

    #[test]
    fn channel_thought_gates_only_its_single_token_close() {
        use crate::output::tagged::OutputStart;
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GemmaCall,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec!["<|tool_call>".into()],
        });
        let control_tokens = [(2, "<channel|>".to_owned())];
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{"n":{"type":"integer"}}}}}),
        ];
        let close = (true, "<channel|>");
        let text = |text| (false, text);
        let call = "<|tool_call>call:lookup{n:1}<tool_call|>";
        let cases: &[(OutputStart, &[(bool, &str)], Option<&str>, &str, usize)] = &[
            (
                OutputStart::Reasoning,
                &[text("Quote <channel|> here.\n"), close, text("Answer.")],
                Some("Quote <channel|> here."),
                "Answer.",
                0,
            ),
            (
                OutputStart::Content,
                &[
                    text("<|channel>thought\nWrite <channel|> to close.\n"),
                    close,
                    text("Done."),
                ],
                Some("Write <channel|> to close."),
                "Done.",
                0,
            ),
            (
                OutputStart::Content,
                &[text("Answer with <channel|> spelled.")],
                None,
                "Answer with <channel|> spelled.",
                0,
            ),
            (
                OutputStart::Content,
                &[text("Use <|chan to begin.")],
                None,
                "Use <|chan to begin.",
                0,
            ),
            (
                OutputStart::Content,
                &[close, text("answer")],
                None,
                "answer",
                0,
            ),
            (
                OutputStart::Content,
                &[text("<channel|>answer")],
                None,
                "<channel|>answer",
                0,
            ),
            (
                OutputStart::Reasoning,
                &[text("Quote <channel|> first."), text(call)],
                Some("Quote <channel|> first."),
                "",
                1,
            ),
            (
                OutputStart::Content,
                &[
                    text("<|channel>thought\nplan\n"),
                    close,
                    text("Calling. "),
                    text(call),
                ],
                Some("plan"),
                "Calling. ",
                1,
            ),
        ];
        for (start, pieces, reasoning, content, calls) in cases {
            for feed in 0..3 {
                let message = delimited_by(&syntax, &control_tokens, *start, &tools, pieces, feed);
                assert_eq!(
                    message.get("reasoning_content").and_then(|r| r.as_str()),
                    *reasoning,
                    "{pieces:?} feed {feed}"
                );
                assert_eq!(
                    message["content"].as_str().unwrap_or_default(),
                    *content,
                    "{pieces:?} feed {feed}"
                );
                assert_eq!(
                    message
                        .get("tool_calls")
                        .map_or(0, |c| c.as_array().unwrap().len()),
                    *calls,
                    "{pieces:?} feed {feed}"
                );
            }
        }
    }

    #[test]
    fn token_gated_reasoning_delimiters_preserve_unclosed_eos_tool_calls() {
        use crate::output::tagged::OutputStart;
        let glm = contract(include_str!("../../tests/support/contracts/glm53.json"));
        let tools = [json!({"type":"function","function":{
            "name":"run","parameters":{"type":"object","properties":{"text":{"type":"string"}}}
        }})];
        let close = (true, "</think>");
        let text = |s| (false, s);

        // Token-gated `</think>` (including a duplicate close delimiter) followed by an
        // unclosed GLM call at EOS recovers the call across all delivery modes.
        for (pieces, content) in [
            (
                &[
                    text("Plan."),
                    close,
                    text("<tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>"),
                ][..],
                "",
            ),
            (
                &[
                    text("Plan."),
                    close,
                    text("Note. "),
                    close,
                    text("<tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>"),
                ][..],
                "Note. ",
            ),
        ] {
            for feed in 0..3 {
                let message = delimited(&glm, OutputStart::Reasoning, &tools, pieces, feed);
                assert_eq!(message["reasoning_content"], "Plan.", "{pieces:?} feed {feed}");
                assert_eq!(
                    message["content"].as_str().unwrap_or_default(),
                    content,
                    "{pieces:?} feed {feed}"
                );
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), 1, "{pieces:?} feed {feed}");
                assert_eq!(calls[0]["function"]["name"], "run");
                assert_eq!(calls[0]["function"]["arguments"], r#"{"text":"ok"}"#);
            }
        }

        // Plain-text `</think>` (not the control token) keeps `<tool_call>...` inside reasoning.
        for feed in 0..3 {
            let message = delimited(
                &glm,
                OutputStart::Reasoning,
                &tools,
                &[text(
                    "Plan.</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>",
                )],
                feed,
            );
            assert_eq!(
                message["reasoning_content"],
                "Plan.</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>",
                "feed {feed}"
            );
            assert!(message.get("tool_calls").is_none(), "feed {feed}");
        }

        // Gemma 4 implicit reasoning end into an unclosed `<|tool_call>` at EOS.
        let mut gemma = crate::model::testing::metadata().frontend;
        gemma.tools = Some(ToolParser {
            kind: ToolParserKind::GemmaCall,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        gemma.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec!["<|tool_call>".into()],
        });
        let gemma_control = [(2, "<channel|>".to_owned())];
        let gemma_tools = [json!({"function":{"name":"lookup","parameters":{"properties":{
            "n":{"type":"integer"}
        }}}})];
        for feed in 0..3 {
            let message = delimited_by(
                &gemma,
                &gemma_control,
                OutputStart::Reasoning,
                &gemma_tools,
                &[text("Quote <channel|> first."), text("<|tool_call>call:lookup{n:1}")],
                feed,
            );
            assert_eq!(
                message["reasoning_content"], "Quote <channel|> first.",
                "feed {feed}"
            );
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                r#"{"n":1}"#,
                "feed {feed}"
            );
        }
    }

    #[test]
    fn generic_think_tags_and_tagged_json_parse_custom_delimiters_and_grammar() {
        use crate::output::tagged::OutputStart;
        fn text(s: &str) -> (bool, &str) { (false, s) }
        fn token(s: &str) -> (bool, &str) { (true, s) }
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::TaggedJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<ctrl3>".into(),
            close: "<ctrl4>".into(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<ctrl1>".into(),
            close: "<ctrl2>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<ctrl3>".into()],
        });
        let control = [(8, "<ctrl1>".to_owned()), (9, "<ctrl2>".to_owned())];
        let tools = [json!({"function":{"name":"search","parameters":{"type":"object"}}})];

        // Grammar envelope uses dynamic reasoning_end and tool delimiters.
        let envelope = OutputPipeline::grammar_envelope(&OutputConfig {
            syntax: syntax.clone(),
            control_tokens: control.to_vec(),
            content: TaggedConfig {
                structured: true,
                start: OutputStart::Reasoning,
                tools: tools.to_vec(),
            },
        })
        .unwrap();
        assert_eq!(envelope.reasoning_end.as_deref(), Some("<ctrl2>"));
        assert_eq!(
            envelope
                .tool
                .as_ref()
                .map(|(o, c)| (o.as_ref(), c.as_ref())),
            Some(("<ctrl3>", "<ctrl4>"))
        );
        assert!(envelope.tool_ends_reasoning);

        // Literal `<ctrl2>` without its control token stays inside reasoning; real token 9 closes it.
        for feed in 0..3 {
            let message = delimited_by(
                &syntax,
                &control,
                OutputStart::Reasoning,
                &tools,
                &[
                    text("Quote <ctrl2> inside thought."),
                    token("<ctrl2>"),
                    text(r#"Answer<ctrl3>{"name":"search","arguments":{"q":"ok"}}<ctrl4>"#),
                ],
                feed,
            );
            assert_eq!(message["reasoning_content"], "Quote <ctrl2> inside thought.");
            assert_eq!(message["content"], "Answer");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["function"]["name"], "search");
            assert_eq!(calls[0]["function"]["arguments"], r#"{"q":"ok"}"#);
        }

        // Direct `<ctrl3>` from reasoning closes reasoning and emits the tool call.
        for feed in 0..3 {
            let message = delimited_by(
                &syntax,
                &control,
                OutputStart::Reasoning,
                &tools,
                &[text(r#"Plan.<ctrl3>{"name":"search","arguments":{"q":"x"}}<ctrl4>"#)],
                feed,
            );
            assert_eq!(message["reasoning_content"], "Plan.");
            assert!(message["content"].is_null());
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["function"]["name"], "search");
            assert_eq!(calls[0]["function"]["arguments"], r#"{"q":"x"}"#);
        }

        // Tool-free custom ThinkTags also uses its contract close delimiter in grammar_envelope.
        let mut tool_free = syntax.clone();
        tool_free.tools = None;
        tool_free.reasoning.as_mut().unwrap().terminal_markers.clear();
        let envelope = OutputPipeline::grammar_envelope(&OutputConfig {
            syntax: tool_free,
            control_tokens: control.to_vec(),
            content: TaggedConfig {
                structured: true,
                start: OutputStart::Reasoning,
                tools: vec![],
            },
        })
        .unwrap();
        assert_eq!(envelope.reasoning_end.as_deref(), Some("<ctrl2>"));
        assert!(envelope.tool.is_none());

        // Dedicated non-TaggedOutput tool parsers preserve their own reasoning_end.
        let mut dsml = syntax.clone();
        dsml.tools = Some(ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let dsml_envelope = OutputPipeline::grammar_envelope(&OutputConfig {
            syntax: dsml,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: true,
                start: OutputStart::Reasoning,
                tools: tools.to_vec(),
            },
        })
        .unwrap();
        assert_eq!(dsml_envelope.reasoning_end.as_deref(), Some("</think>"));

        let mut xtml = syntax.clone();
        xtml.tools = Some(ToolParser {
            kind: ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let xtml_envelope = OutputPipeline::grammar_envelope(&OutputConfig {
            syntax: xtml,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: true,
                start: OutputStart::Reasoning,
                tools: tools.to_vec(),
            },
        })
        .unwrap();
        assert_eq!(
            xtml_envelope.reasoning_end.as_deref(),
            Some("<|close|>think<|sep|><|open|>response<|sep|>")
        );
    }

    #[test]
    fn delimited_args_pipeline_streams_reasoning_and_calls_with_declared_markers() {
        let syntax = FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::DelimitedArgsJson,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: "[TOOL_CALLS]".into(),
                close: String::new(),
                args_marker: "[ARGS]".into(),
                call_id_marker: "[CALL_ID]".into(),
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags,
                open: "[THINK]".into(),
                close: "[/THINK]".into(),
                wrapping_newlines: 0,
                terminal_markers: vec!["[TOOL_CALLS]".into()],
            }),
            image_preparation: None,
            image_layout: None,
            rejected_tokens: vec![],
            position_dimensions: 0,
            assistant_marker: "[/INST]".into(),
            message_end_markers: vec!["</s>".into(), "[/TOOL_RESULTS]".into()],
            prefix_boundary: None,
            image_tokens: None,
            speech: None,
        };
        let config = OutputConfig {
            syntax,
            control_tokens: vec![
                (9, "[TOOL_CALLS]".into()),
                (32, "[ARGS]".into()),
                (33, "[CALL_ID]".into()),
                (34, "[THINK]".into()),
                (35, "[/THINK]".into()),
            ],
            content: TaggedConfig {
                structured: false,
                start: super::super::tagged::OutputStart::Content,
                tools: vec![json!({"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}})],
            },
        };
        let envelope = OutputPipeline::grammar_envelope(&config).unwrap();
        let delimited = envelope.delimited_args.as_ref().unwrap();
        assert_eq!(delimited.call_open, "[TOOL_CALLS]");
        assert_eq!(delimited.args_marker, "[ARGS]");
        assert_eq!(delimited.call_id_marker.as_deref(), Some("[CALL_ID]"));
        assert_eq!(delimited.reasoning_open.as_deref(), Some("[THINK]"));
        assert_eq!(delimited.reasoning_close.as_deref(), Some("[/THINK]"));
        assert_eq!(envelope.reasoning_end.as_deref(), Some("[/THINK]"));

        let mut pipeline = OutputPipeline::new(config);
        let mut acc = Accumulator::new("delimited-req".into());
        for (id, text) in [
            (34, "[THINK]"),
            (500, "thinking"),
            (9, "[TOOL_CALLS]"),
            (501, "search"),
            (32, "[ARGS]"),
            (502, "{\"q\":\"helios\"}"),
        ] {
            let e1 = pipeline.push(Input::Token(id)).unwrap();
            acc.apply(e1).unwrap();
            let e2 = pipeline.push(Input::Text(text)).unwrap();
            acc.apply(e2).unwrap();
        }
        let end = pipeline.finish(Termination::Eos).unwrap();
        acc.apply(end).unwrap();
        acc.finish().unwrap();
        let msg = acc.message();
        assert_eq!(msg["reasoning_content"], "thinking");
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "search");
        assert_eq!(msg["tool_calls"][0]["function"]["arguments"], "{\"q\":\"helios\"}");
    }

    #[test]
    fn delimited_args_pipeline_omits_non_control_reasoning_from_grammar_and_parser() {
        let syntax = FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::DelimitedArgsJson,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: "[TOOL_CALLS]".into(),
                close: String::new(),
                args_marker: "[ARGS]".into(),
                call_id_marker: String::new(),
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags,
                open: "<multi_think>".into(),
                close: "</multi_think>".into(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            }),
            image_preparation: None,
            image_layout: None,
            rejected_tokens: vec![],
            position_dimensions: 0,
            assistant_marker: "[/INST]".into(),
            message_end_markers: vec!["</s>".into()],
            prefix_boundary: None,
            image_tokens: None,
            speech: None,
        };
        // Neither `<multi_think>` nor `</multi_think>` is a single-token control.
        let config = OutputConfig {
            syntax,
            control_tokens: vec![(9, "[TOOL_CALLS]".into()), (32, "[ARGS]".into())],
            content: TaggedConfig {
                structured: true,
                start: super::super::tagged::OutputStart::Content,
                tools: vec![],
            },
        };
        let envelope = OutputPipeline::grammar_envelope(&config).unwrap();
        let delimited = envelope.delimited_args.as_ref().unwrap();
        assert_eq!(delimited.reasoning_open, None);
        assert_eq!(delimited.reasoning_close, None);
        assert_eq!(envelope.reasoning_end, None);

        let mut pipeline = OutputPipeline::new(config);
        let mut acc = Accumulator::new("delimited-multi-think".into());
        acc.apply(pipeline.push(Input::Text("<multi_think>x</multi_think>")).unwrap())
            .unwrap();
        acc.apply(pipeline.finish(Termination::Eos).unwrap()).unwrap();
        acc.finish().unwrap();
        assert!(acc.message().get("reasoning_content").is_none());
        assert_eq!(acc.message()["content"], "<multi_think>x</multi_think>");
    }
}
