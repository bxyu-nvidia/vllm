// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Control-token identity shared by the Nemotron4 output parsers.
//!
//! Input still uses the Rust HF renderer and the checkpoint's chat template.
//! TODO: add provenance-aware input encoding for client text that spells control tokens.
//! TODO: resolve custom control-token namespaces beyond the plain and `nemo:` spellings.

use vllm_tokenizer::{DecodedText, TokenAnchor, Tokenizer};

#[derive(Clone, Debug)]
pub(crate) struct ControlToken {
    pub text: String,
    pub id: Option<u32>,
    require_id: bool,
}

impl ControlToken {
    pub fn new(text: &str) -> Self {
        Self {
            text: text.into(),
            id: None,
            require_id: false,
        }
    }

    pub fn resolve(text: &str, tokenizer: &dyn Tokenizer) -> Self {
        let namespaced = if let Some(name) = text.strip_prefix("<|") {
            format!("<|nemo:{name}")
        } else if let Some(name) = text.strip_prefix("</") {
            format!("</nemo:{name}")
        } else {
            format!("<nemo:{}", &text[1..])
        };
        let namespaced_slash = text.strip_prefix("</").map(|name| format!("<nemo:/{name}"));
        for spelling in [
            Some(text),
            Some(namespaced.as_str()),
            namespaced_slash.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(id) = tokenizer.token_to_id(spelling) {
                return Self {
                    text: spelling.into(),
                    id: Some(id),
                    require_id: true,
                };
            }
        }
        Self {
            require_id: true,
            ..Self::new(text)
        }
    }

    /// Locate a complete marker, accepting plain text only for text-only parser instances.
    pub fn find(&self, buffer: &DecodedText, from: usize) -> Option<usize> {
        if !self.require_id {
            return buffer.text.get(from..)?.find(&self.text).map(|at| at + from);
        }
        let id = self.id?;
        let first = buffer.attributions.partition_point(|attr| {
            let offset = match attr.anchor {
                TokenAnchor::Visible { byte_offset } | TokenAnchor::ZeroWidth { byte_offset } => {
                    byte_offset
                }
            };
            (offset as usize) < from
        });
        buffer.attributions[first..].iter().find_map(|attr| {
            let TokenAnchor::Visible { byte_offset } = attr.anchor else {
                return None;
            };
            let at = byte_offset as usize;
            (attr.token_id == id && at >= from && buffer.text.get(at..)?.starts_with(&self.text))
                .then_some(at)
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NemotronTokens {
    pub think: ControlToken,
    pub end_think: ControlToken,
    pub call: ControlToken,
    pub end_call: ControlToken,
    pub turn: ControlToken,
    pub stops: Vec<ControlToken>,
}

impl NemotronTokens {
    pub fn new(tokenizer: &dyn Tokenizer) -> Self {
        Self {
            think: ControlToken::resolve("<think>", tokenizer),
            end_think: ControlToken::resolve("</think>", tokenizer),
            call: ControlToken::resolve("<tool_call>", tokenizer),
            end_call: ControlToken::resolve("</tool_call>", tokenizer),
            turn: ControlToken::resolve("<|im_start|>", tokenizer),
            stops: ["<|im_end|>", "</s>"].map(|s| ControlToken::resolve(s, tokenizer)).into(),
        }
    }

    pub fn strip_stop_tokens(&self, mut text: DecodedText) -> DecodedText {
        // A literal spelling in ordinary text is not an EOS token.
        if let Some(at) = self.stops.iter().filter_map(|stop| stop.find(&text, 0)).min() {
            text = text.drain_prefix(at);
        }
        text.attributions
            .retain(|attr| !self.stops.iter().any(|s| s.id == Some(attr.token_id)));
        text
    }
}
