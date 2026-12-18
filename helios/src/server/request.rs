/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{inference::ToolChoice, runtime::{Prompt, ReasoningCut}};
use crate::{
    AdmissionError, Error, Failure, FrontendError, Result,
    frontend::{Frontend, images::ImageProcessor},
    model::{ModelConfig, SamplingParameters, SamplingRange, SamplingRanges},
};
use base64::Engine;
use serde_json::{Map, Value};

pub(super) mod clamps;

use clamps::{SamplingClamps, SamplingParameter};

pub struct PreparedRequest {
    pub prompt: Prompt,
    pub stream: bool,
    pub output: crate::output::OutputConfig,
    pub rendered_prompt: String,
}

pub fn prepare(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    body: Value,
) -> Result<PreparedRequest> {
    prepare_inner(frontend, processor, compiler, config, body).map_err(|error| match error {
        Error::Admission(_) => error,
        Error::Frontend(FrontendError::ImageDecode(_)) => {
            error.admission_context(AdmissionError::Image)
        }
        _ => error.admission_context(AdmissionError::Invalid),
    })
}

fn prepare_inner(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    body: Value,
) -> Result<PreparedRequest> {
    if body.get("model").and_then(Value::as_str) != Some(config.model_id.as_str()) {
        return Err("requested model is not loaded".into());
    }
    let decoded = super::protocol::decode(super::protocol::Protocol::Chat, body, false)?;
    if decoded.request.choices != 1 {
        return Err("n must be 1 for single-request preparation".into());
    }
    let prepared = prepare_inference(
        frontend,
        processor,
        compiler,
        config,
        &decoded.request,
        0,
        false,
    )?;
    Ok(PreparedRequest {
        prompt: prepared.prompt,
        output: prepared.output.ok_or("chat requires parsed output")?,
        stream: decoded.stream,
        rendered_prompt: prepared.rendered_prompt,
    })
}

pub(super) struct PreparedInference {
    pub prompt: Prompt,
    pub output: Option<crate::output::OutputConfig>,
    pub rendered_prompt: String,
    pub echo: String,
    pub prefix: Option<crate::frontend::RenderedPrefix>,
    pub sampling_clamps: SamplingClamps,
}

impl PreparedInference {
    pub(super) fn clone_for_choice(&self, seed: u64, omit_prompt_logprobs: bool) -> Self {
        let mut prompt = self.prompt.clone();
        prompt.sampling.seed = seed;
        if omit_prompt_logprobs {
            prompt.prompt_logprobs = false;
        }
        Self {
            prompt,
            output: self.output.clone(),
            rendered_prompt: self.rendered_prompt.clone(),
            echo: self.echo.clone(),
            prefix: None,
            sampling_clamps: self.sampling_clamps,
        }
    }
}

pub(super) fn prepare_inference(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
) -> Result<PreparedInference> {
    prepare_inference_cached(
        frontend, processor, compiler, config, request, index, count_only, None,
    )
}

pub(super) fn compile_strict_validators(
    compiler: &crate::grammar::GrammarCompiler,
    request: &super::inference::Request,
) -> Result<std::collections::HashMap<String, crate::grammar::TextGrammar>> {
    compile_strict_validators_with_raw_policy(compiler, request, false)
}

pub(super) fn compile_strict_validators_requiring_raw(
    compiler: &crate::grammar::GrammarCompiler,
    request: &super::inference::Request,
) -> Result<std::collections::HashMap<String, crate::grammar::TextGrammar>> {
    compile_strict_validators_with_raw_policy(compiler, request, true)
}

fn compile_strict_validators_with_raw_policy(
    compiler: &crate::grammar::GrammarCompiler,
    request: &super::inference::Request,
    require_raw: bool,
) -> Result<std::collections::HashMap<String, crate::grammar::TextGrammar>> {
    use std::collections::{HashMap, hash_map::Entry};
    let mut validators = HashMap::new();
    for tool in request.tools.iter().filter(|tool| tool.strict) {
        match validators.entry(tool.native_name()) {
            Entry::Occupied(e) => {
                return Err(format!("ambiguous strict tool name {:?}", e.key()).into());
            }
            Entry::Vacant(e) => {
                if require_raw && tool.declared_parameters && tool.raw_parameters.is_none() {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Grammar,
                        format!(
                            "strict tool {:?} is missing raw JSON parameters for exact bound validation",
                            e.key()
                        ),
                    ));
                }
                let validator = crate::grammar::strict::validate_strict_tool_schema_with_raw(
                    compiler,
                    e.key(),
                    &tool.parameters,
                    tool.raw_parameters.as_deref(),
                )?;
                e.insert(validator);
            }
        }
    }
    if !validators.is_empty() {
        for tool in request.tools.iter().filter(|tool| !tool.strict) {
            let conflict = match &tool.namespace {
                None => validators.contains_key(&tool.name),
                Some(_) => validators.contains_key(&tool.native_name()),
            };
            if conflict {
                return Err(format!("ambiguous strict tool name {:?}", tool.native_name()).into());
            }
        }
    }
    Ok(validators)
}

pub(super) fn prepare_inference_cached(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<PreparedInference> {
    compile_strict_validators(compiler, request)?;
    for tool in &request.tools {
        if let Some(tool_grammar) = &tool.grammar {
            compiler.compile_text(&tool_grammar.syntax, &tool_grammar.source)?;
        }
    }
    prepare_validated_inference(frontend, processor, compiler, config, request, index, count_only, input_store)
}

pub(super) fn prepare_validated_inference(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<PreparedInference> {
    prepare_validated_inference_with_prefix(
        frontend,
        processor,
        compiler,
        config,
        request,
        index,
        count_only,
        input_store,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_validated_inference_with_prefix(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
    previous_prefix: Option<&crate::frontend::RenderedPrefix>,
    capture_prefix: bool,
) -> Result<PreparedInference> {
    prepare_inference_inner(frontend, processor, compiler, config, request, index, count_only,
        input_store, previous_prefix, capture_prefix, false)
}

pub(super) fn prepare_for_tokenization(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<PreparedInference> {
    prepare_inference_inner(frontend, processor, compiler, config, request, 0, true,
        input_store, None, false, true)
}

#[allow(clippy::too_many_arguments)]
fn prepare_inference_inner(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
    previous_prefix: Option<&crate::frontend::RenderedPrefix>,
    capture_prefix: bool,
    allow_over_context: bool,
) -> Result<PreparedInference> {
    use super::inference::{Constraint, RawPrompt};
    let opts = &request.options;
    if let Some(top) = opts.prompt_logprobs {
        if !config.contract.graphs.iter().any(|g| g.kind == crate::model::contract::GraphOperation::ScoredPrefill) {
            return Err("prompt logprobs are not available in this model core; export with --prompt-logprobs".into());
        }
        if top > crate::execution::MAX_TOP_LOGPROBS { return Err("prompt_logprobs exceeds 20".into()); }
    }
    if let Some(logprobs) = &opts.logprobs {
        if !logprobs.ids.is_empty() && config.logprob_token_id_capacity == 0 {
            return Err("logprob_token_ids are not available in this model core; re-export to enable them".into());
        }
        if config.max_top_logprobs == 0 {
            return Err("logprobs are not available in this model core".into());
        }
        if logprobs
            .ids
            .iter()
            .any(|id| *id as usize >= config.contract.vocabulary)
        {
            return Err("logprob_token_ids contains an ID outside the model vocabulary".into());
        }
        if logprobs.top > config.max_top_logprobs {
            return Err(format!("top_logprobs exceeds this core's maximum of {}", config.max_top_logprobs).into());
        }
    }
    let mut object = serde_json::to_value(&opts.sampling)
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    if let Some(limit) = opts.output_limit {
        object.insert("max_tokens".into(), limit.into());
    }
    let object = &object;
    let structured = opts.constraint.is_some();
    let (normalized, raw, options) = template_inputs(frontend, request, index)?;
    let (rendered, echo, prefix) = if let Some(raw) = raw {
        let (mut token_ids, echo, decoded_text) = match raw {
            RawPrompt::Text(text) => (frontend.encode(text, true)?, text.clone(), None),
            RawPrompt::Tokens(ids) => {
                if ids.is_empty()
                    || ids
                        .iter()
                        .any(|id| *id as usize >= config.contract.vocabulary)
                {
                    return Err("token prompt must contain valid vocabulary IDs".into());
                }
                let decoded = frontend.decode(ids, false)?;
                (ids.clone(), decoded.clone(), Some(decoded))
            }
        };
        if token_ids.is_empty() {
            token_ids.push(
                frontend
                    .bos_token_id()
                    .ok_or("empty prompt requires a BOS token declared by the core")?,
            );
        }
        let text = match decoded_text {
            Some(text) => text,
            None => frontend.decode(&token_ids, false)?,
        };
        (
            crate::frontend::RenderedPrompt {
                message_boundaries: Vec::new(),
                text,
                token_ids,
                image_sources: Vec::new(),
                image_checkpoint_hints: Vec::new(),
                ordinary: Vec::new(),
            },
            echo,
            None,
        )
    } else if capture_prefix || previous_prefix.is_some() {
        let (rendered, next_prefix, _) =
            frontend.render_chat_with_prefix(&normalized, &options, previous_prefix)?;
        (rendered, String::new(), next_prefix)
    } else {
        (frontend.render_chat(&normalized, &options)?, String::new(), None)
    };
    let images = describe_images(&rendered.image_sources, processor, input_store)?;
    let mut output = if raw.is_some() {
        None
    } else {
        Some(crate::model::prepare_output(
            config,
            frontend,
            &rendered,
            &normalized,
            &options,
            structured,
            compiler.delimiters(),
        )?)
    };
    let tool_syntax = config
        .contract
        .frontend
        .tools
        .as_ref()
        .map(|t| (t.kind, t.wrapping_newlines as usize, t.tag_separator.clone()));
    let selected_tool = |tool: &super::inference::Tool| match &request.tool_choice {
        ToolChoice::Named(name) => tool.native_name() == *name,
        _ => true,
    };
    let has_active_strict_tool = request.tool_choice != ToolChoice::None
        && request
            .tools
            .iter()
            .any(|tool| tool.strict && selected_tool(tool));
    let has_compilable_custom_grammar = request.tool_choice != ToolChoice::None
        && tool_syntax.as_ref().is_some_and(|(kind, _, _)| {
            request.tools.iter().any(|tool| {
                selected_tool(tool)
                    && tool.grammar.as_ref().is_some_and(|g| {
                        crate::grammar::strict::compiles_custom_tool_grammar(*kind, &g.syntax)
                    })
            })
        });
    let active_tools: Vec<crate::grammar::strict::StrictToolSpec> =
        if has_active_strict_tool || has_compilable_custom_grammar {
            request
                .tools
                .iter()
                .filter(|tool| selected_tool(tool))
                .map(|tool| crate::grammar::strict::StrictToolSpec {
                    name: tool.native_name(),
                    constraint: if tool.strict {
                        crate::grammar::strict::ToolConstraint::StrictSchema(&tool.parameters)
                    } else if let Some(grammar) = &tool.grammar {
                        crate::grammar::strict::ToolConstraint::CustomGrammar {
                            syntax: &grammar.syntax,
                            source: &grammar.source,
                        }
                    } else {
                        crate::grammar::strict::ToolConstraint::Free
                    },
                })
                .collect()
        } else {
            Vec::new()
        };
    if !active_tools.is_empty() && raw.is_some() {
        return Err("strict function tools are not supported on raw Completions".into());
    }
    let envelope = output
        .as_ref()
        .and_then(crate::output::OutputPipeline::grammar_envelope);
    let grammar = if !active_tools.is_empty() {
        use crate::grammar::strict::{AnswerConstraint, ToolGrammarPlan};
        let answer_constraint = opts.constraint.as_ref().map(|c| match c {
            Constraint::JsonObject => AnswerConstraint::JsonObject,
            Constraint::Json(schema) => AnswerConstraint::Json(schema),
            Constraint::Lark(source) => AnswerConstraint::Lark(source),
        });
        let dsml_token = output.as_ref().and_then(|o| {
            let dsml_name = deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str();
            o.control_tokens
                .iter()
                .find(|(_, m)| m == dsml_name)
                .cloned()
        });
        let plan = ToolGrammarPlan {
            tools: active_tools,
            syntax: tool_syntax,
            dsml_token,
            allow_undeclared: request.tool_choice == ToolChoice::Auto,
            require_call: matches!(
                request.tool_choice,
                ToolChoice::Required | ToolChoice::Named(_)
            ),
            single_call: !request.parallel_tool_calls,
        };
        Some(compiler.compile_presented_strict_tools(answer_constraint, envelope.as_ref(), &plan, output.as_mut().map(|o| &mut o.content))?)
    } else {
        match &opts.constraint {
            Some(Constraint::JsonObject) => Some(compiler.compile_json_schema_in(
                &serde_json::json!({"type":"object"}),
                envelope.as_ref(),
            )?),
            Some(Constraint::Json(schema)) => {
                Some(compiler.compile_json_schema_in(schema, envelope.as_ref())?)
            }
            Some(Constraint::Lark(source)) => {
                Some(compiler.compile_lark_in(source, envelope.as_ref())?)
            }
            None => None,
        }
    };
    let mut message_boundaries = rendered.message_boundaries.clone();
    let crate::model::PreparedInput {
        tokens,
        token_expansions,
        data,
        conditioning,
        conditioned_inputs,
    } = crate::model::prepare_image_inputs(config, frontend, processor, &rendered, images)?;
    let mut expansions = token_expansions.iter().peekable();
    let mut additional = 0;
    for boundary in &mut message_boundaries {
        let original = *boundary;
        while let Some((index, count)) = expansions.peek() {
            if *index >= original { break; }
            additional += count;
            expansions.next();
        }
        *boundary += additional;
    }
    if !rendered.image_checkpoint_hints.is_empty() {
        for &index in &rendered.image_checkpoint_hints {
            let image = conditioned_inputs
                .get(index)
                .ok_or("image checkpoint hint has no prepared image")?;
            if image.token_span.end < tokens.len() {
                message_boundaries.push(image.token_span.end);
            }
        }
        message_boundaries.sort_unstable();
        message_boundaries.dedup();
    }
    let (mut sampling, clamped) =
        sampling_parameters_clamped(object, &config.sampling_defaults, &config.sampling_ranges)?;
    sampling.seed = sampling.seed.wrapping_add(index as u64);
    let core_parameters = config
        .contract
        .resolve_core_parameters(&opts.core_parameters)?;
    let stop_sequences = opts.token_stops.clone();
    super::stops::TokenStops::new(stop_sequences.clone(), config.contract.vocabulary)?;
    let stop_strings = opts.stops.clone();
    super::stops::validate_strings(&stop_strings, !stop_sequences.is_empty())?;
    if grammar.is_some() && !stop_sequences.is_empty() {
        return Err("structured output cannot be combined with custom token stops".into());
    }
    if grammar.is_some()
        && requests_continuation(
            options
                .get("continue_final_message")
                .or_else(|| frontend.template_default("continue_final_message")),
        )
    {
        return Err("structured output cannot continue an existing assistant message".into());
    }
    // Token counts, warmups, and zero-limit completions resolve sampling values but never sample.
    let no_output = count_only || (raw.is_some() && opts.output_limit == Some(0));
    let mut max_new_tokens = if no_output {
        if !allow_over_context && tokens.len() > config.limits.max_sequence_tokens {
            return Err(Error::admission(
                AdmissionError::Context,
                "prompt exceeds model context",
            ));
        }
        0
    } else {
        output_limit(
            object,
            config.max_new_tokens,
            tokens.len(),
            config.limits.max_sequence_tokens,
        )?
    };
    let reasoning_cut = if let Some(budget) = opts.thinking_budget {
        let unsupported = "thinking_token_budget is not supported by this model's reasoning format";
        let output = output.as_ref().ok_or(unsupported)?;
        let close = if output.content.start == crate::output::tagged::OutputStart::Content {
            None
        } else {
            let close = thinking_budget_close(frontend, config, output.content.start)?;
            if close.is_none() && matches!(budget, super::inference::ThinkingBudget::Required(_)) {
                return Err(unsupported.into());
            }
            close
        };
        if let Some(close) = close {
            (budget.tokens() < u64::from(max_new_tokens)).then(|| {
                let budget = budget.tokens() as u32;
                let after = max_new_tokens - budget;
                let mut tokens = vec![close];
                if grammar.is_none() {
                    let tail = output.reasoning_close_tail();
                    if !tail.is_empty() && tokens.len() + tail.len() < after as usize {
                        tokens.extend(tail);
                    }
                }
                max_new_tokens = budget;
                ReasoningCut {
                    close: tokens,
                    after,
                    output: Some(output.clone()),
                }
            })
        } else {
            None
        }
    } else {
        None
    };
    let ignore_eos = opts.ignore_eos;
    if ignore_eos && grammar.is_some() {
        return Err("structured output cannot ignore end-of-sequence tokens".into());
    }
    let tml_guard = if grammar.is_none() && raw.is_none() {
        output
            .as_ref()
            .filter(|out| {
                out.syntax
                    .tools
                    .as_ref()
                    .is_some_and(|t| t.kind == crate::model::contract::ToolParserKind::TmlJson)
            })
            .and_then(|out| {
                let allow_tools =
                    !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
                let allow_thinking = crate::frontend::tml::thinking_enabled(frontend, &options);
                let eos_ids: &[u32] = if ignore_eos { &[] } else { &config.eos_token_ids };
                crate::output::tml::TmlFrameGuard::new(
                    out.content.start,
                    &out.control_tokens,
                    eos_ids,
                    config.contract.vocabulary,
                    allow_tools,
                    allow_thinking,
                )
            })
    } else {
        None
    };
    let first_is_system = normalized
        .first()
        .is_some_and(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")));
    let min_prev_boundaries = if first_is_system { 3 } else { 2 };
    let trailing_message_mutated = raw.is_none()
        && previous_prefix
            .zip(prefix.as_ref())
            .is_some_and(|(prev, next)| prev.trailing_message_mutated(next, min_prev_boundaries));
    let starts_reasoning = output
        .as_ref()
        .is_some_and(|o| o.content.start == crate::output::tagged::OutputStart::Reasoning);
    let preserve_message_anchor = if trailing_message_mutated {
        let last_message_end = prefix
            .as_ref()
            .and_then(crate::frontend::RenderedPrefix::last_message_token_end)
            .map(|original| {
                original
                    + token_expansions
                        .iter()
                        .take_while(|&&(index, _)| index < original)
                        .map(|&(_, count)| count)
                        .sum::<usize>()
            });
        if message_boundaries.len() >= 2
            && let Some(end) = last_message_end
            && end < tokens.len()
            && message_boundaries.last() == Some(&end)
        {
            message_boundaries.pop();
        }
        true
    } else if !starts_reasoning || count_only {
        false
    } else {
        !(raw.is_none() && frontend.generation_prompt_is_prefix_invariant(&options))
    };
    let sampling_clamps = if no_output {
        SamplingClamps::default()
    } else {
        clamped
    };
    Ok(PreparedInference {
        prompt: Prompt {
            tokens,
            message_boundaries,
            data,
            conditioned_inputs,
            conditioning,
            sampling,
            core_parameters,
            max_new_tokens,
            reasoning_cut,
            stop_sequences,
            stop_strings,
            grammar,
            tml_guard,
            ignore_eos,
            cache_salt: opts.cache_salt.clone(),
            logprobs: opts.logprobs.is_some(),
            logprob_token_ids: opts
                .logprobs
                .as_ref()
                .map_or_else(Vec::new, |options| options.ids.clone()),
            prompt_logprobs: opts.prompt_logprobs.is_some(),
            preserve_message_anchor,
            defer_uneconomical_anchor: trailing_message_mutated,
        },
        output,
        rendered_prompt: rendered.text,
        echo,
        prefix,
        sampling_clamps,
    })
}

/// Lowers a request into the normalized messages and options its prompt encoder
/// renders, or selects its raw prompt.
pub(super) fn template_inputs<'a>(
    frontend: &Frontend,
    request: &'a super::inference::Request,
    index: usize,
) -> Result<(Vec<Value>, Option<&'a super::inference::RawPrompt>, serde_json::Map<String, Value>)> {
    use super::inference::{Constraint, Input, ToolChoice};
    let opts = &request.options;
    // Encoders without their own tool-choice and response-format syntax receive
    // shared instruction messages.
    let shared_lowering = !frontend.prompt_encoder().renders_tool_choice();
    let (mut normalized, raw) = match &request.input {
        Input::Conversation(messages) => (
            super::inference::template_messages(
                messages,
                if shared_lowering {
                    request.tool_choice.clone()
                } else {
                    ToolChoice::Auto
                },
                &request.checkpoint_hints,
                !frontend.prompt_encoder().renders_tool_errors(),
            )?,
            None,
        ),
        Input::Raw(prompts) => (vec![], Some(&prompts[index / request.choices])),
    };
    frontend.normalize_inline_system_messages(&mut normalized)?;
    let mut options = opts.template.clone();
    let mut system_schema = None;
    match &opts.constraint {
        Some(Constraint::Json(schema)) => {
            if frontend.renders_json_schema() {
                options.insert("json_schema".into(), schema.clone());
            } else {
                system_schema = Some(schema.clone());
            }
        }
        Some(Constraint::JsonObject) => {
            if frontend.renders_json_object_format() || !shared_lowering {
                options.insert("response_format".into(), "json_object".into());
            } else {
                system_schema = Some(serde_json::json!({"type":"object"}));
            }
        }
        _ => {}
    }
    if raw.is_none()
        && let Some(schema) = system_schema
    {
        super::inference::append_system_instruction(
            &mut normalized,
            &format!(
                "Return the final answer as a JSON value matching this schema. Do not wrap it in Markdown fences or add text outside the JSON value. Tool calls may precede the final answer.\nJSON schema:\n{schema}"
            ),
        )?;
    }
    let tool_choice = match request.tool_choice {
        ToolChoice::Auto => None,
        ToolChoice::None => Some("none"),
        ToolChoice::Required => Some("required"),
        ToolChoice::Named(_) => Some("auto"),
    };
    if let Some(choice) = tool_choice {
        options.insert("tool_choice".into(), choice.into());
    }
    if !options.contains_key("reasoning_effort") {
        if let Some(effort) = opts.effort {
            use super::inference::Effort;
            let candidates: &[&str] = match effort {
                Effort::Minimal => &["minimal", "low"],
                Effort::Low => &["low"],
                Effort::Medium => &["medium", "high"],
                Effort::High => &["high", "medium"],
                Effort::Max => &["max", "xhigh", "high", "medium"],
            };
            options.insert(
                "reasoning_effort".into(),
                frontend.resolve_effort(candidates)?.into(),
            );
        }
    }

    if request.tool_choice == ToolChoice::None {
        options.insert("tools".into(), Value::Array(vec![]));
    } else if !request.tools.is_empty() {
        options.insert("tools".into(), Value::Array(request.tools.iter().filter(|tool| {
            match &request.tool_choice {
                ToolChoice::Named(name) => tool.native_name() == *name,
                _ => true,
            }
        }).map(|tool| {
            let base = match tool
                .namespace_description
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                Some(prefix) => format!("{prefix}\n{}", tool.description),
                None => tool.description.clone(),
            };
            let description = if let Some(grammar) = &tool.grammar {
                format!("{base}\nPut the complete tool input in the input string. It must match this {} grammar exactly:\n{}", grammar.syntax, grammar.source)
            } else {
                base
            };
            let mut function = serde_json::json!({"name":tool.native_name(), "description":description, "parameters":tool.parameters});
            // TMLv0 distinguishes absent parameters from an empty object schema.
            if !tool.declared_parameters && frontend.prompt_encoder() == crate::frontend::PromptEncoder::TmlV0 {
                function.as_object_mut().unwrap().remove("parameters");
            }
            serde_json::json!({"type":"function", "function":function})
        }).collect()));
    }
    if !options.contains_key("add_generation_prompt")
        && requests_continuation(options.get("continue_final_message"))
    {
        options.insert("add_generation_prompt".into(), Value::Bool(false));
    }
    Ok((normalized, raw, options))
}

pub(super) fn thinking_budget_close(
    frontend: &Frontend,
    config: &ModelConfig,
    start: crate::output::tagged::OutputStart,
) -> Result<Option<u32>> {
    use crate::model::contract::ReasoningParserKind;
    use crate::output::tagged::OutputStart;
    let Some(syntax) = &config.contract.frontend.reasoning else {
        return Ok(None);
    };
    let supported_start = matches!(start, OutputStart::Reasoning | OutputStart::Content)
        || (matches!(start, OutputStart::RecipientFrame | OutputStart::RecipientHeader)
            && syntax.kind == ReasoningParserKind::ContentHeaders);
    if !supported_start {
        return Ok(None);
    }
    let close = frontend.encode(&syntax.close, false)?;
    Ok(match close.as_slice() {
        [close] => Some(*close),
        _ => None,
    })
}

fn output_limit(
    object: &Map<String, Value>,
    configured: u32,
    prompt: usize,
    context: usize,
) -> Result<u32> {
    let remaining = context.saturating_sub(prompt);
    let requested = object
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| object.get("max_tokens").filter(|v| !v.is_null()));
    let limit = match requested {
        Some(value) => value
            .as_u64()
            .ok_or("output limit must be a nonnegative integer")?,
        None => {
            if remaining == 0 {
                return Err(Error::admission(
                    AdmissionError::Context,
                    if prompt > context {
                        format!(
                            "prompt of {prompt} tokens exceeds this server's context of {context} tokens"
                        )
                    } else {
                        format!(
                            "prompt of {prompt} tokens fills this server's context of {context} tokens, leaving no room for output tokens"
                        )
                    },
                ));
            }
            (configured as usize).min(remaining) as u64
        }
    };
    let max_new_tokens = u32::try_from(limit).map_err(|error| {
        Error::Admission(AdmissionError::Invalid(Failure::caused_by(
            "output limit exceeds uint32",
            error,
        )))
    })?;
    if max_new_tokens == 0 || max_new_tokens > i32::MAX as u32 {
        return Err("output limit must be between 1 and 2147483647 tokens".into());
    }
    if prompt
        .checked_add(max_new_tokens as usize)
        .is_none_or(|count| count > context)
    {
        return Err(Error::admission(
            AdmissionError::Context,
            format!(
                "prompt of {prompt} tokens plus an output limit of {max_new_tokens} tokens exceeds this server's context of {context} tokens"
            ),
        ));
    }
    Ok(max_new_tokens)
}

fn requests_continuation(value: Option<&Value>) -> bool {
    value.is_some_and(|value| {
        value == &Value::Bool(true) || value.as_str().is_some_and(|field| !field.is_empty())
    })
}

/// `sampling_parameters_clamped` without clamp reporting, for callers that only need the
/// effective values.
#[cfg(test)]
pub(super) fn sampling_parameters(
    object: &Map<String, Value>,
    defaults: &SamplingParameters,
    ranges: &SamplingRanges,
) -> Result<SamplingParameters> {
    Ok(sampling_parameters_clamped(object, defaults, ranges)?.0)
}

/// Resolves a request's effective sampling parameters and reports which explicit finite
/// values lay outside the core's declared bound.
fn sampling_parameters_clamped(
    object: &Map<String, Value>,
    defaults: &SamplingParameters,
    ranges: &SamplingRanges,
) -> Result<(SamplingParameters, SamplingClamps)> {
    ranges.validate(defaults)?;
    let top_k = ranges
        .top_k
        .unwrap_or_else(|| SamplingRange::fixed(defaults.top_k));
    let mut clamps = SamplingClamps::default();
    let sampling = SamplingParameters {
        seed: integer(object, "seed", defaults.seed)?,
        temperature: sampling_number(
            object,
            SamplingParameter::Temperature,
            defaults.temperature,
            ranges.temperature,
            &mut clamps,
        )?,
        top_p: sampling_number(
            object,
            SamplingParameter::TopP,
            defaults.top_p,
            ranges.top_p,
            &mut clamps,
        )?,
        min_p: sampling_number(
            object,
            SamplingParameter::MinP,
            defaults.min_p,
            ranges.min_p,
            &mut clamps,
        )?,
        repetition_penalty: sampling_number(
            object,
            SamplingParameter::RepetitionPenalty,
            defaults.repetition_penalty,
            ranges.repetition_penalty,
            &mut clamps,
        )?,
        presence_penalty: sampling_number(
            object,
            SamplingParameter::PresencePenalty,
            defaults.presence_penalty,
            ranges.presence_penalty,
            &mut clamps,
        )?,
        frequency_penalty: sampling_number(
            object,
            SamplingParameter::FrequencyPenalty,
            defaults.frequency_penalty,
            ranges.frequency_penalty,
            &mut clamps,
        )?,
        top_k: object
            .get("top_k")
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_i64()
                    .map(i128::from)
                    .or_else(|| value.as_u64().map(i128::from))
                    .map(|v| {
                        if !(i128::from(top_k.min)..=i128::from(top_k.max)).contains(&v) {
                            clamps.insert(SamplingParameter::TopK);
                        }
                        v.clamp(i128::from(top_k.min), i128::from(top_k.max)) as i32
                    })
                    .ok_or("top_k must be an integer")
            })
            .transpose()?
            .unwrap_or(defaults.top_k),
    };
    sampling.validate()?;
    Ok((sampling, clamps))
}

fn sampling_number(
    object: &Map<String, Value>,
    parameter: SamplingParameter,
    default: f32,
    range: Option<SamplingRange<f32>>,
    clamps: &mut SamplingClamps,
) -> Result<f32> {
    let range = range.unwrap_or_else(|| SamplingRange::fixed(default));
    let (min, max) = (f64::from(range.min), f64::from(range.max));
    object
        .get(parameter.name())
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_f64()
                .filter(|v| v.is_finite())
                .map(|v| {
                    let effective = v.clamp(min, max) as f32;
                    // JSON decimals can differ from their FP32 bound on widening.
                    // Count policy changes, not ordinary FP32 representation loss.
                    if effective != v as f32 {
                        clamps.insert(parameter);
                    }
                    effective
                })
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("{} must be a finite number", parameter.name()),
                    )
                })
        })
        .unwrap_or(Ok(default))
}

fn integer(object: &Map<String, Value>, name: &str, default: u64) -> Result<u64> {
    object
        .get(name)
        .map(|v| {
            v.as_u64().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("{name} must be a nonnegative integer"),
                )
            })
        })
        .unwrap_or(Ok(default))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_data_url(width: u32, height: u32) -> String {
        let mut info = png::Info::with_size(width, height);
        info.color_type = png::ColorType::Rgb;
        info.bit_depth = png::BitDepth::Eight;
        let mut bytes = vec![];
        {
            let encoder = png::Encoder::with_info(&mut bytes, info).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&vec![255; width as usize * height as usize * 3])
                .unwrap();
        }
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    }

    #[test]
    fn ignored_strict_tools_still_require_compiler_admissible_schemas() {
        use crate::server::inference::{Input, Options, Request, Tool};

        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();
        let tool = |name: &str, parameters: Value| Tool {
            name: name.into(),
            namespace: None,
            namespace_description: None,
            description: String::new(),
            parameters,
            raw_parameters: None,
            declared_parameters: true,
            strict: true,
            custom: false,
            grammar: None,
        };
        let selected = tool(
            "selected",
            serde_json::json!({
                "type": "object",
                "additionalProperties": false
            }),
        );
        let invalid = tool(
            "ignored",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 5, "maximum": 1}
                },
                "required": ["n"],
                "additionalProperties": false
            }),
        );

        for tool_choice in [
            ToolChoice::None,
            ToolChoice::Named("selected".into()),
        ] {
            let mut request = Request {
                input: Input::Conversation(Vec::new()),
                checkpoint_hints: Vec::new(),
                options: Options::default(),
                tools: vec![selected.clone()],
                tool_choice,
                parallel_tool_calls: true,
                choices: 1,
            };
            assert!(compile_strict_validators(&compiler, &request).is_ok());
            request.tools.push(invalid.clone());
            assert!(compile_strict_validators(&compiler, &request).is_err());
            request.tools = vec![selected.clone(), selected.clone()];
            assert!(compile_strict_validators(&compiler, &request).err().unwrap().to_string().contains("ambiguous strict tool name"));
            for reverse in [false, true] {
                let loose = Tool { strict: false, ..selected.clone() };
                request.tools = vec![loose, selected.clone()];
                if reverse { request.tools.reverse(); }
                assert!(compile_strict_validators(&compiler, &request).err().unwrap().to_string().contains("ambiguous strict tool name"));
            }
        }
    }

    #[test]
    fn image_history_can_exceed_feature_storage_but_remains_context_bounded() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        let initial = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let geometry = initial.geometry(1075, 1521).unwrap();
        let vision = crate::model::VisionCapabilities { feature_slots: 1, max_images: 1,
            features_per_request: geometry.tokens, patches_per_feature: 9,
            patch_capacities: vec![geometry.patches],
            patch_features: 0, };
        let context = 2 * geometry.tokens + 64;
        let limits = crate::server::config::image_limits(&vision, context).unwrap();
        let processor = ImageProcessor::load(ImageSettings::Deepseek4 {}, limits).unwrap();
        let url = png_data_url(1075, 1521);
        let images = describe_images(&[url.clone(), url.clone()], Some(&processor), None).unwrap();
        assert_eq!(images.len(), 2);
        assert!(images.iter().map(|image| image.description.geometry.tokens).sum::<usize>()
            > vision.features_per_request);
        assert_eq!(processor.preparation_counts().prepared_images, 0);
        let error = describe_images(&[url.clone(), url.clone(), url.clone()], Some(&processor), None).unwrap_err();
        assert!(error.to_string().contains(&format!("max_image_tokens_per_prompt is {context}")));
        let constrained = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits {
            max_patches_per_image: geometry.patches - 9, ..limits
        }).unwrap();
        assert!(describe_images(&[url], Some(&constrained), None).unwrap_err().to_string()
            .contains("max_image_tokens_per_image"));
    }

    #[test]
    fn image_budget_rejections_report_the_whole_request_in_tokens_and_name_the_overrun() {
        use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
        // DeepSeek merges nine 14-px patches into one image token.
        let page = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default())
            .unwrap()
            .geometry(1075, 1521)
            .unwrap();
        let small = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default())
            .unwrap()
            .geometry(200, 200)
            .unwrap();
        assert_eq!(page.patches, page.tokens * 9);
        let budget = 4 * page.tokens;
        let processor = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits {
                max_total_patches: budget * 9,
                max_patches_per_image: page.patches,
                patches_per_feature: 9,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let four = vec![png_data_url(1075, 1521); 4];
        assert_eq!(describe_images(&four, Some(&processor), None).unwrap().len(), 4);

        // Five pages: the fifth crosses the budget; the total covers all five.
        let five = vec![png_data_url(1075, 1521); 5];
        let error = describe_images(&five, Some(&processor), None).map(|images| images.len()).unwrap_err();
        assert!(matches!(error, Error::Admission(AdmissionError::Image(_))));
        let message = error.to_string();
        assert!(
            message.contains(&format!(
                "request needs {} image tokens ({} patches); max_image_tokens_per_prompt is {budget} ({} patches)",
                5 * page.tokens,
                5 * page.patches,
                budget * 9
            )),
            "{message}"
        );
        assert!(
            message.contains(&format!("image 5 of 5 (1075x1521 px, {} tokens) crosses the budget", page.tokens)),
            "{message}"
        );

        // The total is the request's, whatever the image order; only the named image moves.
        let crossing = |costs: &[usize]| {
            let mut sum = 0;
            costs.iter().position(|cost| { sum += cost; sum > budget }).unwrap() + 1
        };
        let mut mixed = vec![png_data_url(200, 200); 10];
        mixed.extend(five.iter().cloned());
        let mut costs = vec![small.tokens; 10];
        costs.extend([page.tokens; 5]);
        let total = 10 * small.patches + 5 * page.patches;
        let forward = describe_images(&mixed, Some(&processor), None).map(|images| images.len()).unwrap_err().to_string();
        let forward_crossing = crossing(&costs);
        mixed.reverse();
        costs.reverse();
        let reverse = describe_images(&mixed, Some(&processor), None).map(|images| images.len()).unwrap_err().to_string();
        let reverse_crossing = crossing(&costs);
        assert_ne!(forward_crossing, reverse_crossing);
        for message in [&forward, &reverse] {
            assert!(
                message.contains(&format!("request needs {} image tokens ({total} patches)", processor.limits().tokens(total))),
                "{message}"
            );
        }
        assert!(forward.contains(&format!("image {forward_crossing} of 15 (1075x1521 px")), "{forward}");
        assert!(reverse.contains(&format!("image {reverse_crossing} of 15 (1075x1521 px")), "{reverse}");

        // Single-image limits name the observed size and the limit in effect: a square image
        // normalizes to more tokens than one page, which is this processor's per-image cap.
        let oversized = describe_images(&[png_data_url(2000, 2000)], Some(&processor), None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(oversized.contains("max_image_tokens_per_image is"), "{oversized}");
        let processor = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits { max_input_pixels: 1000, ..ImageLimits::default() },
        )
        .unwrap();
        let pixels = describe_images(&[png_data_url(40, 40)], Some(&processor), None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(pixels.contains("image is 40x40 px; max_image_pixels is 1000"), "{pixels}");
    }
    #[test]
    fn gif_data_url_is_decoded_and_described() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        let encoded = include_bytes!("../../../tests/frontend/gif-inputs/frame-offset.gif");
        let url = format!(
            "data:image/gif;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(encoded)
        );
        let processor = ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap();
        let images = describe_images(&[url], Some(&processor), None).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].description.width, images[0].description.height), (20, 12));
        let error = describe_images(&["data:image/gif;base64,AA==".into()], Some(&processor), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid GIF"), "{error}");
    }

    #[test]
    fn source_cache_coalesces_decoding_and_preserves_media_validation() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        use flare_selene::input::{DiskBudget, InputStore};
        use std::sync::{Arc, Barrier};

        let processor = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let store = InputStore::start(2 << 20, None, DiskBudget::new(0, 0)).unwrap();
        let source = png_data_url(200, 200);
        let barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|scope| {
            let handles = (0..4).map(|_| {
                let barrier = barrier.clone();
                let processor = &processor;
                let store = &store;
                let source = &source;
                scope.spawn(move || {
                    barrier.wait();
                    describe_images(std::slice::from_ref(source), Some(processor), Some(store))
                        .unwrap()[0].description.clone()
                })
            }).collect::<Vec<_>>();
            let descriptions = handles.into_iter().map(|handle| handle.join().unwrap()).collect::<Vec<_>>();
            assert!(descriptions.windows(2).all(|pair| pair[0] == pair[1]));
        });
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        assert_eq!(processor.preparation_counts().prepared_images, 0);
        let invalid = source.replacen("image/png", "image/jpeg", 1);
        assert!(describe_images(&[invalid], Some(&processor), Some(&store)).is_err());

        let restricted = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits { max_input_pixels: 1000, ..ImageLimits::default() },
        ).unwrap();
        let error = describe_images(&[source], Some(&restricted), Some(&store)).unwrap_err();
        assert!(error.to_string().contains("max_image_pixels is 1000"), "{error}");
    }

    #[test]
    fn omitted_output_limit_uses_remaining_context_and_explicit_limits_win() {
        let limit = |value: Value, configured, prompt| {
            output_limit(value.as_object().unwrap(), configured, prompt, 262144)
        };
        assert_eq!(limit(serde_json::json!({}), 262144, 144).unwrap(), 262000);
        assert_eq!(
            limit(serde_json::json!({"max_tokens":null}), 262144, 144).unwrap(),
            262000
        );
        assert_eq!(limit(serde_json::json!({}), 1024, 144).unwrap(), 1024);
        assert_eq!(limit(serde_json::json!({}), 1024, 262140).unwrap(), 4);
        assert_eq!(
            limit(serde_json::json!({"max_tokens":4096}), 1024, 144).unwrap(),
            4096
        );
        assert_eq!(
            limit(
                serde_json::json!({"max_tokens":32,"max_completion_tokens":64}),
                262144,
                144
            )
            .unwrap(),
            64
        );
        assert_eq!(
            limit(
                serde_json::json!({"max_tokens":32,"max_completion_tokens":null}),
                262144,
                144
            )
            .unwrap(),
            32
        );
        for body in [
            serde_json::json!({"max_tokens":0}),
            serde_json::json!({"max_tokens":-1}),
            serde_json::json!({"max_tokens":262144}),
            serde_json::json!({"max_tokens":"32"}),
        ] {
            assert!(limit(body, 262144, 144).is_err());
        }
        for (body, prompt) in [
            (serde_json::json!({"max_tokens":0}), 144),
            (serde_json::json!({"max_completion_tokens":0}), 262144),
        ] {
            let error = limit(body, 262144, prompt).unwrap_err();
            assert!(!matches!(error, Error::Admission(AdmissionError::Context(_))), "{error:?}");
            assert!(
                error.to_string().contains("output limit must be between 1 and 2147483647 tokens"),
                "{error}"
            );
        }
        for body in [
            serde_json::json!({}),
            serde_json::json!({"max_tokens":null}),
            serde_json::json!({"max_completion_tokens":null}),
        ] {
            let filled = limit(body.clone(), 262144, 262144).unwrap_err();
            assert!(matches!(filled, Error::Admission(AdmissionError::Context(_))), "{filled:?}");
            assert!(
                filled.to_string().contains("fills this server's context of 262144 tokens, leaving no room for output tokens"),
                "{filled}"
            );
            let exceeded = limit(body, 262144, 262145).unwrap_err();
            assert!(matches!(exceeded, Error::Admission(AdmissionError::Context(_))), "{exceeded:?}");
            assert!(
                exceeded.to_string().contains("prompt of 262145 tokens exceeds this server's context of 262144 tokens"),
                "{exceeded}"
            );
        }
        let explicit_overflow = limit(serde_json::json!({"max_tokens":1}), 262144, 262144).unwrap_err();
        assert!(
            matches!(explicit_overflow, Error::Admission(AdmissionError::Context(_))),
            "{explicit_overflow:?}"
        );
    }
    #[test]
    fn absent_sampling_ranges_fix_distribution_parameters_and_preserve_seed() {
        let defaults = SamplingParameters {
            seed: 123,
            temperature: 1.,
            top_p: 0.95,
            top_k: -1,
            ..SamplingParameters::default()
        };
        let ranges = SamplingRanges::default();
        let empty = sampling_parameters(&Map::new(), &defaults, &ranges).unwrap();
        assert_eq!(empty.top_k, -1);
        assert_eq!(empty.temperature, 1.);
        let values = serde_json::json!({"seed":0,"temperature":0.,"top_p":1,"top_k":0,
            "min_p":1.,"repetition_penalty":0.,"presence_penalty":-3.,"frequency_penalty":9.});
        let explicit = sampling_parameters(values.as_object().unwrap(), &defaults, &ranges).unwrap();
        assert_eq!(explicit.seed, 0);
        assert_eq!(explicit.values(), defaults.values());
        assert_eq!(explicit.top_k, defaults.top_k);
        assert_eq!(defaults.seed, 123);
        assert_eq!(defaults.temperature, 1.);
    }

    #[test]
    fn sampling_clamps_at_inclusive_model_bounds_before_validation_and_narrowing() {
        let defaults = SamplingParameters::default();
        let ranges = SamplingRanges {
            temperature: Some(SamplingRange { min: 0.5, max: 1.5 }),
            top_p: Some(SamplingRange { min: 0.5, max: 1. }),
            min_p: Some(SamplingRange { min: 0., max: 0.5 }),
            repetition_penalty: Some(SamplingRange { min: 0.5, max: 2. }),
            presence_penalty: Some(SamplingRange { min: -2., max: 2. }),
            frequency_penalty: Some(SamplingRange { min: -1., max: 1. }),
            top_k: Some(SamplingRange { min: 1, max: 100 }),
        };
        for (value, top_k, expected, expected_k) in [
            (
                -1e100,
                serde_json::json!(i64::MIN),
                [0.5, 0.5, 0., 0.5, -2., -1.],
                1,
            ),
            (
                1e100,
                serde_json::json!(u64::MAX),
                [1.5, 1., 0.5, 2., 2., 1.],
                100,
            ),
            (0.5, serde_json::json!(50), [0.5; 6], 50),
        ] {
            let body = serde_json::json!({"seed":u64::MAX,"temperature":value,"top_p":value,
                "min_p":value,"repetition_penalty":value,"presence_penalty":value,"frequency_penalty":value,"top_k":top_k});
            let result = sampling_parameters(body.as_object().unwrap(), &defaults, &ranges).unwrap();
            assert_eq!(result.values(), expected);
            assert_eq!(result.top_k, expected_k);
            assert_eq!(result.seed, u64::MAX);
        }
    }

    #[test]
    fn sampling_rejects_nonnumeric_values_and_fractional_top_k() {
        for body in [
            serde_json::json!({"temperature":"0.5"}),
            serde_json::json!({"temperature":false}),
            serde_json::json!({"top_k":1.5}),
            serde_json::json!({"seed":-1}),
        ] {
            assert!(
                sampling_parameters(
                    body.as_object().unwrap(),
                    &SamplingParameters::default(),
                    &SamplingRanges::default()
                )
                .is_err()
            );
        }
    }
}

fn describe_images(
    sources: &[String],
    processor: Option<&ImageProcessor>,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<Vec<crate::frontend::images::ImageInput>> {
    use crate::frontend::images::{ImageDescription, ImageEncoding, ImageInput};
    use std::sync::Arc;

    // Every image is described and costed before the budget verdict, so a rejection reports
    // the request's complete image-token total and the image that crossed the budget.
    // Images past the overrun are costed but not retained.
    let mut images = Vec::new();
    let mut image_patches = 0usize;
    let mut overrun = None;
    for (index, url) in sources.iter().enumerate() {
        let processor = processor.ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "prepared model does not support image inputs",
            )
        })?;
        processor
            .check_batch(index + 1, 0)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
        let (data, encoding) =
            if let Some(data) = url.strip_prefix("data:image/png;base64,") {
                (data, ImageEncoding::Png)
            } else if let Some(data) = url.strip_prefix("data:image/jpeg;base64,") {
                (data, ImageEncoding::Jpeg)
            } else if let Some(data) = url.strip_prefix("data:image/webp;base64,") {
                (data, ImageEncoding::Webp)
            } else if let Some(data) = url.strip_prefix("data:image/gif;base64,") {
                (data, ImageEncoding::Gif)
            } else {
                return Err(Error::admission(
                    AdmissionError::Image,
                    "image input requires a base64 PNG, JPEG, WebP, or GIF data URL",
                ));
            };
        if data.len() > processor.max_encoded_bytes().div_ceil(3).saturating_mul(4) {
            return Err(Error::admission(
                AdmissionError::Image,
                "encoded image exceeds the configured byte limit",
            ));
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|error| {
                Error::Admission(AdmissionError::Image(Failure::caused_by(
                    format!("invalid image base64: {error}"),
                    error,
                )))
            })?;
        if bytes.len() > processor.max_encoded_bytes() {
            return Err(Error::admission(
                AdmissionError::Image,
                "encoded image exceeds the configured byte limit",
            ));
        }
        let source_key = processor.source_identity(encoding, &bytes);
        let _source_guard = input_store.map(|store| store.source_guard(source_key));
        let description = input_store.and_then(|store| {
            let record = store.get_blocking(source_key, false)?;
            let description = ImageDescription::decode(&record.metadata).ok().filter(|description| {
                processor.geometry(description.width, description.height).ok()
                    == Some(description.geometry)
            });
            if description.is_none() {
                store.invalidate(source_key);
            }
            description
        });
        let (description, decoded) = match description {
            Some(description) => (description, None),
            None => {
                let image = processor.decode_encoded(encoding, &bytes)
                    .map_err(|error| error.admission_context(AdmissionError::Image))?;
                let description = processor.describe_image(&image)
                    .map_err(|error| error.admission_context(AdmissionError::Image))?;
                if let Some(store) = input_store {
                    store.insert(source_key, Arc::new(flare_selene::input::PreparedInputRecord {
                        metadata: description.encode()?.into(),
                        payload: None,
                    }));
                }
                (description, Some(image))
            }
        };
        let geometry = processor
            .geometry(description.width, description.height)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
        image_patches = image_patches
            .checked_add(geometry.patches)
            .ok_or_else(|| Error::admission(AdmissionError::Image, "image patch count overflow"))?;
        if overrun.is_none() && image_patches > processor.limits().max_total_patches {
            overrun = Some(crate::frontend::images::ImageOverrun {
                ordinal: index + 1,
                width: description.width,
                height: description.height,
                tokens: geometry.tokens,
            });
        }
        if overrun.is_none() {
            images.push(ImageInput {
                description,
                source: processor.encoded_source(encoding, bytes.into(), decoded),
            });
        }
    }
    if let Some(processor) = processor.filter(|_| !sources.is_empty()) {
        processor
            .check_budget(sources.len(), image_patches, overrun)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
    }
    Ok(images)
}

#[cfg(test)]
#[path = "request/recipient_tests.rs"]
mod recipient_tests;

#[cfg(test)]
#[path = "request/tml_tests.rs"]
mod tml_tests;

#[cfg(test)]
#[path = "request/clamp_tests.rs"]
mod clamp_tests;
