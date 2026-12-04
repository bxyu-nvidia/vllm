// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::{Map, Value};
use vllm_tokenizer::{DecodedText, DynTokenizer};

use super::{
    Result, StructuralTagBuilder, Tool, ToolCallDelta, ToolParser, ToolParserOutput, ToolSchemas,
};
use crate::nemotron4::{ControlToken, NemotronTokens};
use crate::utils::partial_prefix_len;

/// Nemotron4's wrapped XML tool calls, with recoverable missing closing tags.
/// Arguments are committed once per call, identically for streamed and complete output.
pub struct Nemotron4ToolParser {
    buffer: DecodedText,
    call: ControlToken,
    end_call: ControlToken,
    tokens: Option<NemotronTokens>,
    schemas: ToolSchemas,
    in_call: bool,
    scan_from: usize,
    next_index: usize,
}

impl Nemotron4ToolParser {
    pub fn new(tools: &[Tool]) -> Self {
        let tools: Vec<_> = tools
            .iter()
            .cloned()
            .map(|mut tool| {
                tool.parameters = expand_schema(&tool.parameters, &tool.parameters, 0);
                tool
            })
            .collect();
        Self {
            buffer: DecodedText::default(),
            call: ControlToken::new("<tool_call>"),
            end_call: ControlToken::new("</tool_call>"),
            tokens: None,
            schemas: ToolSchemas::from_tools(&tools),
            in_call: false,
            scan_from: 0,
            next_index: 0,
        }
    }

    fn emit_call(&mut self, body: &str, out: &mut ToolParserOutput) -> bool {
        let (body, tail) = body
            .rfind("</function>")
            .map_or((body, ""), |at| body.split_at(at + "</function>".len()));
        let Some((name, params)) = function_body(body) else {
            return false;
        };
        let arguments: Map<_, _> = params
            .into_iter()
            .map(|(key, raw)| {
                let mut value = self.schemas.convert_param_with_schema(name, &key, raw.clone());
                if value.is_string()
                    && let Some(json) = python_literal_json(&raw)
                {
                    let converted = self.schemas.convert_param_with_schema(name, &key, json);
                    if !converted.is_string() {
                        value = converted;
                    }
                }
                if value.is_string()
                    && let Ok(number) = raw.trim().parse::<f64>()
                    && number.is_finite()
                    && number.fract() == 0.0
                {
                    let converted =
                        self.schemas.convert_param_with_schema(name, &key, format!("{number:.0}"));
                    if converted.is_i64() || converted.is_u64() {
                        value = converted;
                    }
                }
                (key, value)
            })
            .collect();
        out.push_call(ToolCallDelta {
            tool_index: self.next_index,
            name: Some(name.into()),
            arguments: Value::Object(arguments).to_string(),
        });
        self.next_index += 1;
        if !tail.trim().is_empty() {
            out.push_text(tail);
        }
        true
    }

    fn advance(&mut self, finishing: bool, out: &mut ToolParserOutput) {
        loop {
            if !self.in_call {
                if let Some(at) = self.call.find(&self.buffer, 0) {
                    out.push_text(self.buffer.drain_prefix(at).text);
                    // Keep the opening marker until the body is confirmed, so prose is lossless.
                    self.in_call = true;
                    self.scan_from = self.call.text.len();
                } else {
                    let keep = if finishing {
                        0
                    } else {
                        partial_prefix_len(&self.buffer.text, &self.call.text)
                    };
                    let len = self.buffer.text.len() - keep;
                    out.push_text(self.buffer.drain_prefix(len).text);
                    return;
                }
            }
            let start = self.call.text.len();
            let body = self.buffer.text[start..].trim_start();
            if !body.starts_with("<function=") && !"<function=".starts_with(body) {
                out.push_text(self.buffer.drain_prefix(start).text);
                self.in_call = false;
                continue;
            }
            let end = self.end_call.find(&self.buffer, self.scan_from);
            // The next opener also terminates a call whose wrapper closer was omitted.
            let next = self.call.find(&self.buffer, self.scan_from);
            let boundary = match (end, next) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            if let Some(at) = boundary {
                let is_end = end == Some(at);
                let body = self.buffer.text[start..at].to_string();
                if self.emit_call(&body, out) {
                    let _ = self
                        .buffer
                        .drain_prefix(at + if is_end { self.end_call.text.len() } else { 0 });
                } else {
                    out.push_text(
                        self.buffer
                            .drain_prefix(at + if is_end { self.end_call.text.len() } else { 0 })
                            .text,
                    );
                }
                self.in_call = false;
                self.scan_from = 0;
                continue;
            }
            if finishing {
                let body = self.buffer.text[start..].to_string();
                // Preserve a sentence following a complete function with no wrapper closer.
                let (call, tail) = body.rfind("</function>").map_or((body.as_str(), ""), |at| {
                    body.split_at(at + "</function>".len())
                });
                if self.emit_call(call, out) {
                    out.push_text(tail);
                    self.buffer.clear();
                } else {
                    out.push_text(self.buffer.take().text);
                }
                self.in_call = false;
                return;
            }
            self.scan_from = self.buffer.text.len()
                - partial_prefix_len(&self.buffer.text, &self.call.text)
                    .max(partial_prefix_len(&self.buffer.text, &self.end_call.text));
            return;
        }
    }
}

impl ToolParser for Nemotron4ToolParser {
    fn create(tools: &[Tool]) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::new(tools)))
    }

    fn initialize_tokenizer(&mut self, tokenizer: DynTokenizer) {
        let tokens = NemotronTokens::new(tokenizer.as_ref());
        self.call = tokens.call.clone();
        self.end_call = tokens.end_call.clone();
        self.tokens = Some(tokens);
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        Some(xgrammar_structural_tag::Model::Qwen3Coder.builder())
    }

    fn parse_into(&mut self, chunk: &str, out: &mut ToolParserOutput) -> Result<()> {
        self.parse_decoded_into(DecodedText::unattributed(chunk), out)
    }

    fn parse_decoded_into(&mut self, delta: DecodedText, out: &mut ToolParserOutput) -> Result<()> {
        let delta = match &self.tokens {
            Some(tokens) => tokens.strip_stop_tokens(delta),
            None => delta,
        };
        self.buffer.append(delta);
        self.advance(false, out);
        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut out = ToolParserOutput::default();
        self.advance(true, &mut out);
        let _ = self.reset();
        Ok(out)
    }

    fn reset(&mut self) -> String {
        self.in_call = false;
        self.scan_from = 0;
        self.next_index = 0;
        self.buffer.take().text
    }
}

/// Read a function and its line-framed parameters, retaining each parameter's first value.
fn function_body(body: &str) -> Option<(&str, Vec<(String, String)>)> {
    let body = body.trim();
    let rest = body.strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    if name.is_empty() || name.contains(['<', '\n']) {
        return None;
    }
    rest = rest.trim_start();
    if !rest.starts_with("<parameter=") && !rest.starts_with("</function>") {
        return None;
    }
    let mut params = Vec::new();
    let end = rest.rfind("</function>").unwrap_or(rest.len());
    rest = &rest[..end];
    while let Some(raw) = rest.strip_prefix("<parameter=") {
        let (key, value) = raw.split_once('>')?;
        let next = value.match_indices("<parameter=").find_map(|(at, _)| {
            let before = &value[..at];
            (before.trim_end().ends_with("</parameter>") || before.ends_with('\n')).then_some(at)
        });
        let chunk_end = next.unwrap_or(value.len());
        let chunk = &value[..chunk_end];
        let raw_value = chunk.rfind("</parameter>").map_or(chunk, |at| &chunk[..at]);
        let raw_value = raw_value.strip_prefix('\n').unwrap_or(raw_value);
        let raw_value = raw_value.strip_suffix('\n').unwrap_or(raw_value);
        if !params.iter().any(|(seen, _)| seen == key) {
            params.push((key.to_string(), raw_value.to_string()));
        }
        let Some(at) = next else { break };
        rest = &value[at..];
    }
    Some((name, params))
}

/// Expand local references and combinator properties for schema-based argument coercion.
fn expand_schema(value: &Value, root: &Value, depth: usize) -> Value {
    if depth > 24 {
        return value.clone();
    }
    let Some(object) = value.as_object() else {
        return match value {
            Value::Array(items) => {
                Value::Array(items.iter().map(|v| expand_schema(v, root, depth + 1)).collect())
            }
            _ => value.clone(),
        };
    };
    let mut out = object.clone();
    if let Some(reference) =
        object.get("$ref").and_then(Value::as_str).and_then(|r| r.strip_prefix('#'))
        && let Some(target) = root.pointer(reference)
        && let Value::Object(base) = expand_schema(target, root, depth + 1)
    {
        out.remove("$ref");
        for (key, value) in base {
            out.entry(key).or_insert(value);
        }
    }
    let mut properties =
        out.get("properties").and_then(Value::as_object).cloned().unwrap_or_default();
    for kind in ["allOf", "anyOf", "oneOf"] {
        if let Some(items) = out.get(kind).and_then(Value::as_array) {
            for item in items {
                let expanded = expand_schema(item, root, depth + 1);
                if let Some(fields) = expanded.get("properties").and_then(Value::as_object) {
                    for (name, schema) in fields {
                        properties.entry(name.clone()).or_insert_with(|| schema.clone());
                    }
                }
            }
        }
    }
    if !properties.is_empty() {
        out.insert("properties".into(), Value::Object(properties));
    }
    // Preserve definitions so the existing converter can resolve nested/recursive references.
    Value::Object(out)
}

/// Translate JSON-like Python literals without executing model-supplied code.
fn python_literal_json(raw: &str) -> Option<String> {
    let mut chars = raw.trim().chars().peekable();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        match c {
            '\'' | '"' => {
                let quote = c;
                let mut value = String::new();
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == quote {
                        closed = true;
                        break;
                    }
                    if c == '\\' {
                        value.push(match chars.next()? {
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            '\\' => '\\',
                            '\'' => '\'',
                            '"' => '"',
                            _ => return None,
                        });
                    } else {
                        value.push(c);
                    }
                }
                if !closed {
                    return None;
                }
                out.push_str(&serde_json::to_string(&value).ok()?);
            }
            ',' => {
                while chars.peek().is_some_and(|c| c.is_whitespace()) {
                    chars.next();
                }
                if !chars.peek().is_some_and(|c| matches!(c, ']' | '}')) {
                    out.push(',');
                }
            }
            c if c.is_alphabetic() => {
                let mut word = String::from(c);
                while chars.peek().is_some_and(|c| c.is_alphabetic()) {
                    word.push(chars.next()?);
                }
                out.push_str(match word.as_str() {
                    "True" | "true" => "true",
                    "False" | "false" => "false",
                    "None" | "null" => "null",
                    _ => return None,
                });
            }
            c => out.push(c),
        }
    }
    serde_json::from_str::<Value>(&out).ok().map(|v| v.to_string())
}

#[cfg(test)]
mod tests;
