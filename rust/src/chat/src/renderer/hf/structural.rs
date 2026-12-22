// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Encode NT4 template controls separately from client text. The checkpoint
//! spells controls in template literals, including literals used by its
//! startswith/split tests. Private markers preserve that distinction through
//! Jinja concatenation, macros and JSON serialization. Client strings remain
//! unchanged, and all text between controls is encoded in one ordinary span.
//!
//! This is not a general provenance interpreter: templates must spell each
//! control in a literal (or a tokenizer special-token variable), rather than
//! assemble controls using character arithmetic or slicing their spellings.

use std::cmp::Reverse;
use std::collections::HashMap;

use minijinja::machinery::{Token, tokenize};
use regex_automata::meta::Regex;
use serde_json::Value;
use thiserror_ext::AsReport as _;
use vllm_tokenizer::DynTokenizer;

use crate::error::{Error, Result};

pub(super) struct StructuralEncoding {
    tokenizer: DynTokenizer,
    controls: Vec<(String, u32)>,
    literals: Regex,
    prefix: String,
}

impl StructuralEncoding {
    pub(super) fn new(tokenizer: DynTokenizer) -> Result<Self> {
        let mut controls = tokenizer.added_vocab().to_vec();
        if controls.is_empty() {
            return Err(Error::ChatTemplate(
                "NT4 structural rendering requires a tokenizer with added vocabulary".into(),
            ));
        }
        controls.sort_by_key(|(text, _)| Reverse(text.len()));
        let patterns: Vec<_> =
            controls.iter().map(|(text, _)| regex_syntax::escape(text)).collect();
        let literals = Regex::new_many(&patterns)
            .map_err(|error| Error::ChatTemplate(error.to_report_string()))?;
        Ok(Self {
            tokenizer,
            controls,
            literals,
            prefix: format!("__vllm_control_{}_", uuid::Uuid::new_v4().simple()),
        })
    }

    pub(super) fn mark(&self, text: &str) -> String {
        let mut out = String::new();
        let mut end = 0;
        for found in self.literals.find_iter(text) {
            out.push_str(&text[end..found.start()]);
            out.push_str(&format!("{}{}__", self.prefix, found.pattern().as_usize()));
            end = found.end();
        }
        out.push_str(&text[end..]);
        out
    }

    /// Rewrite parsed literals, including escaped spellings, without changing
    /// comments, identifiers, delimiters or whitespace-control syntax.
    pub(super) fn mark_template(&self, source: &str) -> Result<String> {
        let mut edits = Vec::new();
        for token in tokenize(source, false, Default::default(), Default::default()) {
            let (token, span) =
                token.map_err(|error| Error::ChatTemplate(error.to_report_string()))?;
            let (text, quoted) = match &token {
                Token::TemplateData(text) => (*text, false),
                Token::Str(text) => (*text, true),
                Token::String(text) => (text.as_ref(), true),
                _ => continue,
            };
            let marked = self.mark(text);
            if marked != text {
                let replacement = if quoted {
                    serde_json::to_string(&marked).expect("strings serialize to JSON")
                } else {
                    marked
                };
                edits.push((
                    span.start_offset as usize..span.end_offset as usize,
                    replacement,
                ));
            }
        }
        let mut source = source.to_owned();
        for (span, replacement) in edits.into_iter().rev() {
            source.replace_range(span, &replacement);
        }
        Ok(source)
    }

    /// Reject marker collisions even in map keys, tools, documents and kwargs.
    /// The per-renderer nonce makes accidental collisions extremely unlikely;
    /// validation ensures they can never promote client data to control IDs.
    pub(super) fn validate_data(&self, value: &Value) -> Result<()> {
        match value {
            Value::String(text) if text.contains(&self.prefix) => {
                return Err(Error::ChatTemplate(
                    "client data contains a reserved rendering marker".into(),
                ));
            }
            Value::Array(values) => {
                for value in values {
                    self.validate_data(value)?;
                }
            }
            Value::Object(values) => {
                for (key, value) in values {
                    if key.contains(&self.prefix) {
                        return Err(Error::ChatTemplate(
                            "client data contains a reserved rendering marker".into(),
                        ));
                    }
                    self.validate_data(value)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn mark_special_tokens(&self, value: &mut Value) {
        match value {
            Value::String(text) => *text = self.mark(text),
            Value::Array(values) => {
                for value in values {
                    self.mark_special_tokens(value);
                }
            }
            _ => {}
        }
    }

    pub(super) fn encode(&self, rendered: &str) -> Result<Vec<u32>> {
        let mut remaining = rendered;
        let mut ids = Vec::new();
        while let Some(start) = remaining.find(&self.prefix) {
            ids.extend(self.tokenizer.encode_ordinary(&remaining[..start])?);
            let after_prefix = &remaining[start + self.prefix.len()..];
            let (index, tail) = after_prefix
                .split_once("__")
                .ok_or_else(|| Error::ChatTemplate("incomplete template control marker".into()))?;
            let control = index
                .parse::<usize>()
                .ok()
                .and_then(|i| self.controls.get(i))
                .ok_or_else(|| Error::ChatTemplate("invalid template control marker".into()))?;
            ids.push(control.1);
            remaining = tail;
        }
        ids.extend(self.tokenizer.encode_ordinary(remaining)?);
        Ok(ids)
    }

    pub(super) fn context(
        &self,
        mut value: Value,
        special_tokens: Option<Value>,
        kwargs: Option<&HashMap<String, Value>>,
    ) -> Result<Value> {
        self.validate_data(&value)?;
        if let Some(Value::Object(specials)) = special_tokens {
            for (key, mut special) in specials {
                // Request/default kwargs override tokenizer variables and are data.
                if !kwargs.is_some_and(|kwargs| kwargs.contains_key(&key)) {
                    self.mark_special_tokens(&mut special);
                    value[&key] = special;
                }
            }
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests;
