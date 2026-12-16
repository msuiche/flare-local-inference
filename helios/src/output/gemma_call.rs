/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Brace-delimited calls with bare keys and `<|"|>`-quoted strings.

use crate::{Result, output::tagged::Candidate};
use serde_json::{Map, Value};

const QUOTE: &str = "<|\"|>";
const MAX_SCHEMA_DEPTH: usize = 128;
const MAX_SCHEMA_WORK: usize = 32_768;
const COMBINERS: [(&str, bool); 3] = [("allOf", true), ("anyOf", false), ("oneOf", false)];
const OBJ_KEYS: [&str; 4] = [
    "properties",
    "additionalProperties",
    "patternProperties",
    "required",
];
const ARR_KEYS: [&str; 3] = ["items", "prefixItems", "additionalItems"];

#[derive(Clone, Copy, PartialEq, Eq)]
struct TypeMask(u8);
impl TypeMask {
    const NULL: u8 = 1 << 0;
    const BOOL: u8 = 1 << 1;
    const INT: u8 = 1 << 2;
    const NUM: u8 = 1 << 3;
    const STR: u8 = 1 << 4;
    const ARR: u8 = 1 << 5;
    const OBJ: u8 = 1 << 6;
    const ALL: u8 = 0x7f;

    fn from_name(name: &str) -> u8 {
        match name {
            "null" => Self::NULL,
            "boolean" => Self::BOOL,
            "integer" => Self::INT,
            "number" => Self::INT | Self::NUM,
            "string" => Self::STR,
            "array" => Self::ARR,
            "object" => Self::OBJ,
            _ => 0,
        }
    }
    fn from_value(v: &Value) -> u8 {
        match v {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOL,
            Value::Number(n) if is_json_integer(n) => Self::INT,
            Value::Number(_) => Self::NUM,
            Value::String(_) => Self::STR,
            Value::Array(_) => Self::ARR,
            Value::Object(_) => Self::OBJ,
        }
    }
    fn local(obj: &Map<String, Value>) -> u8 {
        let mut mask = match obj.get("type") {
            Some(Value::String(k)) => Self::from_name(k),
            Some(Value::Array(ks)) => ks
                .iter()
                .filter_map(Value::as_str)
                .fold(0, |a, k| a | Self::from_name(k)),
            _ => Self::ALL,
        };
        if let Some(c) = obj.get("const") {
            mask &= Self::from_value(c);
        }
        if let Some(vs) = obj.get("enum").and_then(Value::as_array) {
            mask &= vs.iter().fold(0, |a, v| a | Self::from_value(v));
        }
        mask
    }
    fn with_implicit(mask: u8, obj: &Map<String, Value>) -> u8 {
        if mask != Self::ALL
            || obj.contains_key("type")
            || obj.contains_key("const")
            || obj.contains_key("enum")
            || COMBINERS.iter().any(|(k, _)| obj.contains_key(*k))
        {
            return mask;
        }
        let mut imp = 0;
        if OBJ_KEYS.iter().any(|k| obj.contains_key(*k)) {
            imp |= Self::OBJ;
        }
        if ARR_KEYS.iter().any(|k| obj.contains_key(*k)) {
            imp |= Self::ARR;
        }
        if imp != 0 { imp } else { mask }
    }
}

/// JSON Schema 2020-12 section 6.1.1 treats finite numbers with zero fraction as integers.
fn is_json_integer(n: &serde_json::Number) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

enum Step {
    Prop(String),
    Item(Option<usize>),
}

struct SchemaBudget<'a> {
    root: Option<&'a Value>,
    path: Vec<Step>,
    remaining: usize,
}
impl<'a> SchemaBudget<'a> {
    fn eval(
        &mut self,
        node: &'a Value,
        at: usize,
        is_tuple: &mut bool,
        depth: usize,
    ) -> Option<u8> {
        if self.remaining == 0 || depth >= MAX_SCHEMA_DEPTH {
            return Some(TypeMask::ALL);
        }
        self.remaining -= 1;
        let Value::Object(obj) = node else {
            return (*node != Value::Bool(false)).then_some(TypeMask::ALL);
        };
        let mut mask = if let Some(step) = self.path.get(at) {
            let local = TypeMask::with_implicit(TypeMask::local(obj), obj);
            let bit = match step {
                Step::Prop(_) => TypeMask::OBJ,
                Step::Item(_) => TypeMask::ARR,
            };
            if local & bit == 0 {
                return None;
            }
            let child = match step {
                Step::Prop(k) => match obj.get("properties").and_then(|p| p.get(k)) {
                    Some(p) => Some(p),
                    None if obj
                        .get("patternProperties")
                        .and_then(Value::as_object)
                        .is_some_and(|p| !p.is_empty()) =>
                    {
                        None
                    }
                    None => obj.get("additionalProperties"),
                },
                Step::Item(None) => {
                    let items = obj.get("items");
                    if obj.get("prefixItems").is_some_and(Value::is_array)
                        || items.is_some_and(Value::is_array)
                    {
                        *is_tuple |= at + 1 == self.path.len();
                        None
                    } else {
                        items
                    }
                }
                Step::Item(Some(idx)) => obj
                    .get("prefixItems")
                    .and_then(Value::as_array)
                    .and_then(|p| p.get(*idx))
                    .or_else(|| match obj.get("items") {
                        Some(Value::Array(t)) => t.get(*idx).or_else(|| obj.get("additionalItems")),
                        items => items,
                    }),
            };
            match child {
                Some(c) => self.eval(c, at + 1, is_tuple, depth + 1)?,
                None => TypeMask::ALL,
            }
        } else {
            TypeMask::local(obj)
        };
        for (key, all) in COMBINERS {
            let Some(bs) = obj
                .get(key)
                .and_then(Value::as_array)
                .filter(|b| all || !b.is_empty())
            else {
                continue;
            };
            let mut sub: Option<u8> = all.then_some(TypeMask::ALL);
            for b in bs {
                let bm = self.eval(b, at, is_tuple, depth + 1);
                if self.remaining == 0 {
                    return Some(TypeMask::ALL);
                }
                sub = match (all, sub, bm) {
                    (true, Some(a), Some(b)) => Some(a & b),
                    (true, _, _) => None,
                    (false, Some(a), Some(b)) => Some(a | b),
                    (false, a, b) => a.or(b),
                };
                if matches!((all, sub), (true, None))
                    || (!all
                        && sub == Some(TypeMask::ALL)
                        && (*is_tuple || !matches!(self.path.last(), Some(Step::Item(None)))))
                {
                    break;
                }
            }
            mask &= sub?;
        }
        if at == self.path.len() {
            mask = TypeMask::with_implicit(mask, obj);
            if obj.get("nullable").and_then(Value::as_bool) == Some(true) {
                mask |= TypeMask::NULL;
            }
        }
        Some(mask)
    }
    fn mask(&mut self, is_tuple: &mut bool) -> TypeMask {
        let Some(root) = self.root else {
            return TypeMask(TypeMask::ALL);
        };
        TypeMask(self.eval(root, 0, is_tuple, 0).unwrap_or(0))
    }
}

fn parse_bare_literal(raw: &str, cached: Option<TypeMask>, budget: &mut SchemaBudget<'_>) -> Value {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.into());
    };
    if v.is_object() || v.is_array() {
        return Value::String(raw.into());
    }
    let m = cached.unwrap_or_else(|| budget.mask(&mut false)).0;
    if m == TypeMask::ALL
        || m & TypeMask::STR == 0
        || (!v.is_string() && m & TypeMask::from_value(&v) != 0)
    {
        v
    } else {
        Value::String(raw.into())
    }
}

enum ParseError {
    UnterminatedQuote,
    Other(crate::Error),
}

impl From<&str> for ParseError {
    fn from(message: &str) -> Self {
        Self::Other(message.into())
    }
}

fn quoted<'a>(text: &mut &'a str) -> Option<std::result::Result<&'a str, ParseError>> {
    let current: &'a str = text;
    let body = current.strip_prefix(QUOTE)?;
    Some(match body.split_once(QUOTE) {
        Some((value, rest)) => {
            *text = rest;
            Ok(value)
        }
        None => Err(ParseError::UnterminatedQuote),
    })
}

fn value(
    text: &mut &str,
    cached_mask: Option<TypeMask>,
    budget: &mut SchemaBudget<'_>,
    depth: usize,
) -> std::result::Result<Value, ParseError> {
    if depth > 128 {
        return Err("tool call arguments exceed the nesting bound".into());
    }
    *text = text.trim_start();
    if let Some(string) = quoted(text) {
        return Ok(Value::String(string?.into()));
    }
    let current = *text;
    let close = if let Some(rest) = current.strip_prefix('{') {
        *text = rest;
        '}'
    } else if let Some(rest) = current.strip_prefix('[') {
        *text = rest;
        ']'
    } else {
        let end = current.find([',', '}', ']']).unwrap_or(current.len());
        let raw = current[..end].trim();
        *text = &current[end..];
        if raw.is_empty() {
            return Err("tool call argument is empty".into());
        }
        return Ok(parse_bare_literal(raw, cached_mask, budget));
    };
    let mut fields = Map::new();
    let mut items = Vec::new();
    let uniform_mask = if close == ']' && !text.trim_start().starts_with(']') {
        budget.path.push(Step::Item(None));
        let mut is_tuple = false;
        let mask = budget.mask(&mut is_tuple);
        if is_tuple && budget.remaining > 0 {
            budget.path.pop();
            None
        } else {
            Some(mask)
        }
    } else {
        None
    };
    loop {
        *text = text.trim_start();
        if let Some(rest) = text.strip_prefix(close) {
            *text = rest;
            break;
        }
        if !(fields.is_empty() && items.is_empty()) {
            *text = text
                .strip_prefix(',')
                .ok_or("tool call arguments require comma separators")?
                .trim_start();
        }
        if close == ']' {
            let parsed = if uniform_mask.is_some() {
                value(text, uniform_mask, budget, depth + 1)?
            } else {
                budget.path.push(Step::Item(Some(items.len())));
                let parsed = value(text, None, budget, depth + 1)?;
                budget.path.pop();
                parsed
            };
            items.push(parsed);
            continue;
        }
        let key = match quoted(text) {
            Some(key) => key?.to_owned(),
            None => {
                let current = *text;
                let (key, _) = current
                    .split_once(':')
                    .ok_or("tool call argument requires a key")?;
                if key.contains([',', '{', '}', '[', ']']) {
                    return Err("tool call argument requires a key".into());
                }
                *text = &current[key.len()..];
                key.trim().to_owned()
            }
        };
        *text = text
            .trim_start()
            .strip_prefix(':')
            .ok_or("tool call argument requires a key separator")?;
        if key.is_empty() {
            return Err("tool call argument key is empty".into());
        }
        budget.path.push(Step::Prop(key));
        let parsed = value(text, None, budget, depth + 1)?;
        if let Some(Step::Prop(key)) = budget.path.pop() {
            fields.insert(key, parsed);
        }
    }
    if uniform_mask.is_some() {
        budget.path.pop();
    }
    Ok(if close == ']' {
        Value::Array(items)
    } else {
        Value::Object(fields)
    })
}

pub struct GemmaCall;
impl GemmaCall {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = body.trim_start();
        let call = body
            .strip_prefix("call:")
            .or_else(|| body.strip_prefix(':'))
            .ok_or("tool call requires a call: prefix")?;
        let (name, _) = call
            .split_once('{')
            .ok_or("tool call requires brace-delimited arguments")?;
        let mut rest = &call[name.len()..];
        let name = name.trim();
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict Gemma call tool call".into());
        }
        let mut budget = SchemaBudget {
            root: function.and_then(|function| function.get("parameters")),
            path: Vec::new(),
            remaining: MAX_SCHEMA_WORK,
        };
        let arguments = match value(&mut rest, None, &mut budget, 0) {
            Ok(arguments) => arguments,
            Err(ParseError::UnterminatedQuote) => return Ok(Candidate::IncompleteValue),
            Err(ParseError::Other(error)) => return Err(error),
        };
        if !rest.trim().is_empty() {
            return Err("unexpected content after tool call arguments".into());
        }
        Ok(Candidate::Complete(vec![(
            name.to_owned(),
            arguments.to_string(),
        )]))
    }
}
impl super::tagged::ToolDialect for GemmaCall {
    const NAME: &'static str = "Gemma call";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<|tool_call>";
    const CLOSE: &'static str = "<tool_call|>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        match tail.find(QUOTE) {
            Some(at) => Ok(at + QUOTE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[QUOTE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(body: &str, tools: &[Value]) -> Result<(String, Value)> {
        let (name, arguments) = GemmaCall::parse(body, tools)?.remove(0);
        Ok((name, serde_json::from_str(&arguments).unwrap()))
    }

    #[test]
    fn nested_values_follow_the_template_argument_syntax() {
        let body = "call:plan{a:<|\"|>x, {y}: [z]<|\"|>,b:3,c:2.50,d:true,e:null,\
                    f:[1,<|\"|>two<|\"|>,{g:[]}],h:{<|\"|>quoted key<|\"|>:-1e3},i:{}}";
        assert_eq!(
            parse(body, &[]).unwrap(),
            (
                "plan".into(),
                json!({"a":"x, {y}: [z]","b":3,"c":2.5,"d":true,"e":null,
                       "f":[1,"two",{"g":[]}],"h":{"quoted key":-1e3},"i":{}})
            )
        );
    }

    #[test]
    fn declared_string_schemas_keep_bare_literals_as_text() {
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{
            "zip":{"type":"string"},"n":{"type":"integer"},
            "tags":{"type":"array","items":{"type":"string"}}}}}}),
        ];
        let body = "call:lookup{zip:02139,n:7,tags:[1,true],word:bare text}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({"zip":"02139","n":7,"tags":["1","true"],"word":"bare text"})
        );
        let (name, args) = parse("call:missing{zip:02139,n:7}", &tools).unwrap();
        assert_eq!(
            (name.as_str(), args),
            ("missing", json!({"zip":"02139","n":7}))
        );
    }

    #[test]
    fn bare_openers_and_empty_arguments() {
        assert_eq!(
            parse("\n:lookup{}", &[]).unwrap(),
            ("lookup".into(), json!({}))
        );
        assert_eq!(
            parse("call:lookup{ }", &[]).unwrap(),
            ("lookup".into(), json!({}))
        );
    }

    #[test]
    fn malformed_calls_are_rejected() {
        for body in [
            "lookup{}",
            "call:{}",
            "call:lookup",
            "call:lookup{a:1",
            "call:lookup{a:<|\"|>open}",
            "call:lookup{a:<|\"|>x<|\"|> b:2}",
            "call:lookup{a:}",
            "call:lookup{:1}",
            "call:lookup{a}",
            "call:lookup{a,b:1}",
            "call:lookup{}trailing",
        ] {
            assert!(GemmaCall::parse(body, &[]).is_err(), "{body}");
        }
        let nested = format!("call:lookup{{a:{}{}}}", "[".repeat(130), "]".repeat(130));
        assert!(GemmaCall::parse(&nested, &[]).is_err());
    }

    #[test]
    fn unclosed_gemma_calls_recover_balanced_braces_at_eos_and_reject_incomplete() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{
                "n":{"type":"integer"},"q":{"type":"string"}
            }}}}),
        ];
        for (text, expected_calls) in [
            (
                "<|tool_call>call:lookup{n:3,q:<|\"|>a,b<|\"|>}",
                vec![("lookup", json!({"n":3,"q":"a,b"}))],
            ),
            ("<|tool_call>call:lookup{}\n", vec![("lookup", json!({}))]),
            ("<|tool_call>:lookup{n:1}", vec![("lookup", json!({"n":1}))]),
            (
                "<|tool_call>call:lookup{n:1}<tool_call|><|tool_call>call:other{q:<|\"|>café<|\"|>}",
                vec![("lookup", json!({"n":1})), ("other", json!({"q":"café"}))],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("gemma-eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let calls = output.message()["tool_calls"].as_array().unwrap().clone();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }
        for invalid in [
            "<|tool_call>",
            "<|tool_call>call:lookup",
            "<|tool_call>call:lookup{n:3",
            "<|tool_call>call:lookup{q:<|\"|>open}",
            "<|tool_call>call:lookup{n:3}<tool_call",
            "<|tool_call>call:lookup{n:3}trailing",
            "<|tool_call>call:lookup{n:1}<|tool_call>call:lookup{n:2}",
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser.push(Input::Text(invalid)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{invalid:?}");
        }
        // Strict tool rejects omitted `<tool_call|>` at EOS.
        let mut strict_parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![
                json!({"function":{"name":"lookup","strict":true,"parameters":{
                    "type":"object","additionalProperties":false,"required":["n"],
                    "properties":{"n":{"type":"integer"}}
                }}}),
            ],
        });
        strict_parser
            .push(Input::Text("<|tool_call>call:lookup{n:3}"))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text("<|tool_call>call:lookup{n:3}"))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn literal_closing_tool_tag_inside_quoted_string_parses_across_splits() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{
                "q":{"type":"string"},"items":{"type":"array","items":{"type":"string"}}
            }}}}),
        ];
        let text = "<|tool_call>call:lookup{q:<|\"|>grep <tool_call|> pattern<|\"|>,items:[<|\"|>a<tool_call|>b<|\"|>]}<tool_call|>";
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("gemma-literal-close".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let calls = output.message()["tool_calls"].as_array().unwrap().clone();
            assert_eq!(calls.len(), 1, "split {split}");
            let args: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                args,
                json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]}),
                "split {split}"
            );
        }

        // Single-character streaming also preserves literal `<tool_call|>`.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let mut output = Accumulator::new("gemma-char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]})
        );

        // Unterminated `<|"|>` string followed by `<tool_call|>` and EOS still fails.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let pushed = parser.push(Input::Text(
            "<|tool_call>call:lookup{q:<|\"|>unfinished<tool_call|>",
        ));
        assert!(pushed.is_err() || parser.finish(Termination::Eos).is_err());

        // Many literal `<tool_call|>` markers inside one `<|"|>` string scan linearly.
        let repeated = "<tool_call|>".repeat(40_000);
        let large = format!("<|tool_call>call:lookup{{q:<|\"|>{repeated}<|\"|>}}<tool_call|>");
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        });
        let mut output = Accumulator::new("gemma-linear".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["q"].as_str().unwrap(), repeated);
    }

    #[test]
    fn union_and_nullable_scalars_type_bare_literals() {
        let tools = [json!({"function":{"name":"search","parameters":{
            "type":"object","properties":{
                "opt_int":{"anyOf":[{"type":"integer"},{"type":"null"}]},
                "opt_str":{"anyOf":[{"type":"string"},{"type":"null"}]},
                "str_or_int":{"anyOf":[{"type":"string"},{"type":"integer"}]},
                "one_of_str":{"oneOf":[{"type":"string"},{"type":"null"}]},
                "type_list":{"type":["string","null"]},
                "nullable_true":{"type":"string","nullable":true},
                "nullable_false":{"type":"string","nullable":false},
                "enum_str":{"enum":["true","false","123"]},
                "const_str":{"const":"123"},
                "all_of_str":{"allOf":[{"type":["string","integer"]},{"type":"string"}]},
                "all_of_nonnull":{"allOf":[{"type":["string","null"]},{"type":"string"}]},
                "all_of_int":{"allOf":[{"type":["string","number"]},{"type":["string","integer"]}]},
                "all_types_str":{"allOf":[
                    {"type":["null","boolean","number","string","array","object"],"properties":{"id":{"type":"string"}}},
                    {"type":"string"}
                ]},
                "sibling_comb_str":{"allOf":[
                    {"properties":{"id":{"type":"string"}},"anyOf":[{"type":"object"},{}]},
                    {"type":"string"}
                ]}
            }
        }}})];

        let first = "call:search{opt_int:42,opt_str:12345,str_or_int:1.5,one_of_str:0,\
                     type_list:true,nullable_true:12345,nullable_false:null,enum_str:false,\
                     const_str:123,all_of_str:42,all_of_nonnull:null,all_of_int:1.5,\
                     all_types_str:123,sibling_comb_str:456}";
        assert_eq!(
            parse(first, &tools).unwrap().1,
            json!({
                "opt_int": 42, "opt_str": "12345", "str_or_int": "1.5", "one_of_str": "0",
                "type_list": "true", "nullable_true": "12345", "nullable_false": "null",
                "enum_str": "false", "const_str": "123", "all_of_str": "42",
                "all_of_nonnull": "null", "all_of_int": "1.5",
                "all_types_str": "123", "sibling_comb_str": "456"
            })
        );

        // Null branches, integer unions, and zero-fraction floats (JSON Schema 2020-12 6.1.1).
        let second = "call:search{opt_int:null,opt_str:null,str_or_int:42,one_of_str:null,\
                      type_list:null,nullable_true:null,nullable_false:true,all_of_int:1.0}";
        assert_eq!(
            parse(second, &tools).unwrap().1,
            json!({
                "opt_int": null, "opt_str": null, "str_or_int": 42, "one_of_str": null,
                "type_list": null, "nullable_true": null, "nullable_false": "true",
                "all_of_int": 1.0
            })
        );
        assert_eq!(
            parse("call:search{str_or_int:1e2}", &tools).unwrap().1,
            json!({"str_or_int": 1e2})
        );
    }

    #[test]
    fn nested_containers_propagate_schemas_through_combiners() {
        let tools = [json!({"function":{"name":"run","parameters":{
            "type":"object","properties":{
                "opt_list":{"anyOf":[
                    {"type":"array","items":{"anyOf":[{"type":"string"},{"type":"null"}]}},
                    {"type":"null"}
                ]},
                "obj_list":{"anyOf":[
                    {"type":"array","items":{"type":"object","properties":{"id":{"type":"string"}}}},
                    {"type":"null"}
                ]},
                "open_list":{"anyOf":[
                    {"type":"array","items":{"type":"string"}},
                    {"type":"array"}
                ]},
                "tuple_2020":{"oneOf":[
                    {"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}],"items":{"type":"string"}},
                    {"type":"null"}
                ]},
                "tuple_07":{"anyOf":[
                    {"type":"array","items":[{"type":"string"},{"type":"integer"}],"additionalItems":{"type":"string"}},
                    {"type":"null"}
                ]},
                "tuple_forbid":{"anyOf":[
                    {"prefixItems":[{"type":"string"}],"items":false},
                    {"type":"array","items":{"type":"string"}}
                ]},
                "tuple_open_tail":{"anyOf":[
                    {"prefixItems":[{"type":"string"}]},
                    {"type":"array","items":{"type":"string"}}
                ]},
                "opt_dict":{"anyOf":[
                    {"type":"object","additionalProperties":{"anyOf":[{"type":"string"},{"type":"null"}]}},
                    {"type":"null"}
                ]},
                "all_of_obj":{"allOf":[
                    {"type":"object","properties":{"k":{"type":["string","integer"]}}},
                    {"anyOf":[
                        {"type":"object","properties":{"kind":{"const":"a"},"k":{"type":"string"}}},
                        {"type":"object","properties":{"kind":{"const":"b"},"other":{"type":"boolean"}}}
                    ]}
                ]},
                "all_of_forbid":{"allOf":[
                    {"type":"object","properties":{"k":{"type":["string","integer"]}}},
                    {"anyOf":[
                        {"type":"object","properties":{"k":{"type":"string"}},"additionalProperties":false},
                        {"type":"object","properties":{"other":{"type":"boolean"}},"additionalProperties":false}
                    ]}
                ]},
                "strict_union":{"anyOf":[
                    {"type":"object","properties":{"a_only":{"type":"string"}},"additionalProperties":false},
                    {"type":"object","properties":{"b_only":{"type":"integer"}},"additionalProperties":false}
                ]},
                "pattern_obj":{"type":"object","patternProperties":{"^x":{"type":"string"}}},
                "empty_pat":{"type":"object","patternProperties":{},"additionalProperties":{"type":"string"}},
                "null_obj":{"type":"object","nullable":true,"properties":{"id":{"type":"string"}}},
                "null_arr":{"type":"array","nullable":true,"items":{"type":"string"}},
                "union_obj":{"type":["object","null"],"properties":{"id":{"type":"string"}}},
                "arr_of_tuples":{"type":"array","items":{"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}]}},
                "tuple_after_all":{"anyOf":[
                    {"type":"array","items":{"type":["null","boolean","number","string","array","object"],"properties":{"id":{"type":"string"}}}},
                    {"type":"array","prefixItems":[{"type":"object","properties":{"id":{"type":"string"}}}]}
                ]}
            }
        }}})];

        let body = "call:run{opt_list:[123,null,true],obj_list:[{id:42}],open_list:[123],\
                    tuple_2020:[true,7,123],tuple_07:[123,7,true],tuple_forbid:[1,2],\
                    tuple_open_tail:[1,2],opt_dict:{a:123,b:null},all_of_obj:{k:42,other:true},\
                    all_of_forbid:{k:42},strict_union:{a_only:12345},pattern_obj:{x1:123},\
                    empty_pat:{k:123},null_obj:{id:123},null_arr:[123,null],union_obj:{id:456},\
                    arr_of_tuples:[[1,2],[true,3]],tuple_after_all:[{id:789}]}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({
                "opt_list": ["123", null, "true"], "obj_list": [{"id": "42"}], "open_list": [123],
                "tuple_2020": ["true", 7, "123"], "tuple_07": ["123", 7, "true"],
                "tuple_forbid": ["1", "2"], "tuple_open_tail": ["1", 2],
                "opt_dict": {"a": "123", "b": null}, "all_of_obj": {"k": 42, "other": true},
                "all_of_forbid": {"k": "42"}, "strict_union": {"a_only": "12345"},
                "pattern_obj": {"x1": 123}, "empty_pat": {"k": "123"},
                "null_obj": {"id": "123"}, "null_arr": ["123", "null"],
                "union_obj": {"id": "456"}, "arr_of_tuples": [["1", 2], ["true", 3]],
                "tuple_after_all": [{"id": "789"}]
            })
        );
        // Base `["string", "integer"]` in `all_of_obj` still coerces bare booleans to strings,
        // and container `nullable: true` does not leak into non-nullable child properties.
        assert_eq!(
            parse("call:run{all_of_obj:{k:true},null_obj:{id:null}}", &tools)
                .unwrap()
                .1,
            json!({"all_of_obj": {"k": "true"}, "null_obj": {"id": "null"}})
        );

        // Union[ModelA, dict/Any] keeps properties unconstrained across open branch shapes.
        for open_branch in [
            json!(true),
            json!({}),
            json!({"type": "object"}),
            json!({"description": "any value"}),
            json!({"type": "object", "additionalProperties": true}),
        ] {
            let union_any = [json!({"function":{"name":"u","parameters":{"anyOf":[
                {"type":"object","properties":{"k":{"type":"string"}}},
                open_branch
            ]}}})];
            assert_eq!(
                parse("call:u{k:12345}", &union_any).unwrap().1,
                json!({"k": 12345})
            );
        }

        // Non-tuple array item schema is hoisted once per array, keeping large arrays typed.
        let n = 20_000;
        let mut large = String::with_capacity(n * 2 + 24);
        large.push_str("call:run{opt_list:[");
        for i in 0..n {
            if i > 0 {
                large.push(',');
            }
            large.push('1');
        }
        large.push_str("]}");
        let arr = parse(&large, &tools).unwrap().1["opt_list"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(arr.len(), n);
        assert_eq!(arr[0], json!("1"));
        assert_eq!(arr[n - 1], json!("1"));
    }

    #[test]
    fn deep_and_wide_schemas_fail_open_within_work_budget() {
        // Alternating allOf/anyOf exceeding MAX_SCHEMA_DEPTH fails open cleanly.
        let mut deep_obj = json!({"type": "object", "properties": {"id": {"type": "string"}}});
        let mut deep_leaf = json!({"type": "string"});
        for i in 0..160 {
            deep_obj = if i % 2 == 0 {
                json!({"allOf": [deep_obj]})
            } else {
                json!({"anyOf": [deep_obj, {"type": "null"}]})
            };
            deep_leaf = json!({"allOf": [deep_leaf]});
        }
        let deep_tools = [json!({"function": {"name": "deep", "parameters": deep_obj}})];
        assert_eq!(
            parse("call:deep{id:12345}", &deep_tools).unwrap().1,
            json!({"id": 12345})
        );
        let leaf_tools = [json!({"function": {"name": "leaf", "parameters": {
            "type": "object", "properties": {"id": deep_leaf}
        }}})];
        assert_eq!(
            parse("call:leaf{id:12345}", &leaf_tools).unwrap().1,
            json!({"id": 12345})
        );

        // Wide tuple union over a large array exhausts MAX_SCHEMA_WORK and fails open fast.
        let wide_branches: Vec<Value> = (0..256)
            .map(|_| json!({"type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "string"}}))
            .collect();
        let wide_schema = json!({"type": "object", "properties": {"a": {"anyOf": wide_branches}}});
        let wide_tools = [json!({"function": {"name": "wide", "parameters": wide_schema}})];
        let n = 2_000;
        let mut body = String::with_capacity(n * 2 + 16);
        body.push_str("call:wide{a:[");
        for i in 0..n {
            if i > 0 {
                body.push(',');
            }
            body.push('1');
        }
        body.push_str("]}");
        let (_, args) = parse(&body, &wide_tools).unwrap();
        let arr = args["a"].as_array().unwrap();
        assert_eq!(arr.len(), n);
        assert_eq!(arr[0], json!("1"));
        assert_eq!(arr[n - 1], json!(1));
    }
}
