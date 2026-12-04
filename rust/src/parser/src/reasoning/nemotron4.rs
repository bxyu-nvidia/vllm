// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use super::{ReasoningDelta, ReasoningError, ReasoningParser, Result};
use crate::nemotron4::NemotronTokens;
use crate::output_grammar::{self, OutputGrammarContext};
use crate::utils::partial_prefix_len;

/// Nemotron4 reasoning with token-aware boundaries and terminal tool-call recovery.
/// A tool call inside unfinished reasoning is held until its terminal position is known.
pub struct Nemotron4ReasoningParser {
    tokens: NemotronTokens,
    buffer: DecodedText,
    held: DecodedText,
    in_reasoning: bool,
    fresh: bool,
    strip_newline: bool,
    tools_enabled: bool,
    force_nonempty_content: bool,
    content_seen: bool,
    candidate: bool,
    scan_from: usize,
}

impl Nemotron4ReasoningParser {
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        let tokens = NemotronTokens::new(tokenizer.as_ref());
        for marker in [&tokens.think, &tokens.end_think] {
            if marker.id.is_none() {
                return Err(ReasoningError::MissingToken {
                    token: marker.text.clone(),
                });
            }
        }
        Ok(Self {
            tokens,
            buffer: DecodedText::default(),
            held: DecodedText::default(),
            in_reasoning: true,
            fresh: true,
            strip_newline: false,
            tools_enabled: false,
            force_nonempty_content: false,
            content_seen: false,
            candidate: false,
            scan_from: 0,
        })
    }

    fn reason(&mut self, piece: DecodedText, out: &mut ReasoningDelta) {
        if self.force_nonempty_content {
            self.held.append(piece);
        } else {
            out.push_reasoning(piece);
        }
    }

    fn content(&mut self, piece: DecodedText, out: &mut ReasoningDelta) {
        if self.force_nonempty_content && !self.content_seen && piece.text.trim().is_empty() {
            self.buffer.append(piece);
        } else {
            self.content_seen |= !piece.text.trim().is_empty();
            out.push_reasoning(self.held.take());
            out.push_content(piece);
        }
    }

    fn advance(&mut self, finishing: bool) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        if self.in_reasoning && self.fresh && !self.buffer.text.is_empty() {
            if self.tokens.think.find(&self.buffer, 0) == Some(0) {
                let _ = self.buffer.drain_prefix(self.tokens.think.text.len());
                self.strip_newline = true;
            } else if !finishing && self.tokens.think.text.starts_with(&self.buffer.text) {
                return out;
            }
            self.fresh = false;
        }
        if self.strip_newline {
            if self.buffer.text.is_empty() && !finishing {
                return out;
            }
            if self.buffer.text.starts_with('\n') {
                let _ = self.buffer.drain_prefix(1);
            }
            self.strip_newline = false;
        }
        if !self.in_reasoning {
            let piece = self.buffer.take();
            self.content(piece, &mut out);
            if finishing && self.force_nonempty_content && !self.content_seen {
                out.push_content(self.held.take());
                out.push_content(self.buffer.take());
            }
            return out;
        }
        if let Some(at) = self.tokens.end_think.find(&self.buffer, self.scan_from) {
            let piece = self.buffer.drain_prefix(at);
            self.reason(piece, &mut out);
            let _ = self.buffer.drain_prefix(self.tokens.end_think.text.len());
            self.in_reasoning = false;
            let piece = self.buffer.take();
            self.content(piece, &mut out);
            if finishing && self.force_nonempty_content && !self.content_seen {
                out.push_content(self.held.take());
                out.push_content(self.buffer.take());
            }
            return out;
        }
        if !self.candidate
            && self.tools_enabled
            && let Some(at) = self.tokens.call.find(&self.buffer, 0)
        {
            let piece = self.buffer.drain_prefix(at);
            self.reason(piece, &mut out);
            self.candidate = true;
        }
        if finishing {
            if self.candidate
                && let Some(at) = terminal_calls(&self.buffer, &self.tokens)
            {
                let reasoning = self.buffer.drain_prefix(at);
                self.reason(reasoning, &mut out);
                out.push_reasoning(self.held.take());
                out.push_content(self.buffer.take());
            } else {
                let piece = self.buffer.take();
                self.reason(piece, &mut out);
                if self.force_nonempty_content {
                    out.push_content(self.held.take());
                }
            }
        } else if self.candidate {
            // Only search newly arrived bytes for an explicit reasoning closer.
            self.scan_from = self.buffer.text.len()
                - partial_prefix_len(&self.buffer.text, &self.tokens.end_think.text);
        } else {
            let keep = partial_prefix_len(&self.buffer.text, &self.tokens.end_think.text).max(
                if self.tools_enabled {
                    partial_prefix_len(&self.buffer.text, &self.tokens.call.text)
                } else {
                    0
                },
            );
            let piece = self.buffer.drain_prefix(self.buffer.text.len() - keep);
            self.reason(piece, &mut out);
        }
        out
    }
}

/// Find a suffix containing only complete wrapped function calls and whitespace.
fn terminal_calls(text: &DecodedText, tokens: &NemotronTokens) -> Option<usize> {
    let mut from = 0;
    let mut suffix = None;
    while let Some(at) = tokens.call.find(text, from) {
        if suffix.is_some() && !text.text[from..at].trim().is_empty() {
            suffix = None;
        }
        let start = at + tokens.call.text.len();
        let next = tokens.call.find(text, start).unwrap_or(text.text.len());
        let end = tokens.end_call.find(text, start).unwrap_or(text.text.len()).min(next);
        let body = text.text[start..end].trim();
        if body.starts_with("<function=")
            && body.ends_with("</function>")
            && let Some(header_end) = body.find('>')
            && !body["<function=".len()..header_end].is_empty()
            && (body[header_end + 1..].trim_start().starts_with("<parameter=")
                || body[header_end + 1..].trim_start().starts_with("</function>"))
        {
            suffix.get_or_insert(at);
        } else {
            suffix = None;
        }
        from = if end < next {
            end + tokens.end_call.text.len()
        } else {
            end
        };
    }
    suffix.filter(|_| text.text[from..].trim().is_empty())
}

impl ReasoningParser for Nemotron4ReasoningParser {
    fn create(tokenizer: DynTokenizer) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self::new(tokenizer)?))
    }

    fn configure(&mut self, tools_enabled: bool, force_nonempty_content: bool) {
        self.tools_enabled = tools_enabled;
        self.force_nonempty_content = force_nonempty_content;
    }

    fn initialize(&mut self, prompt: &[u32]) -> Result<()> {
        self.buffer.clear();
        self.held.clear();
        self.fresh = true;
        self.content_seen = false;
        self.candidate = false;
        self.scan_from = 0;
        self.strip_newline = false;
        self.in_reasoning = true;
        for id in prompt.iter().rev() {
            if Some(*id) == self.tokens.end_think.id {
                self.in_reasoning = false;
                break;
            }
            if Some(*id) == self.tokens.think.id || Some(*id) == self.tokens.turn.id {
                break;
            }
        }
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn wrap_visible_format(
        &self,
        _ctx: &OutputGrammarContext<'_>,
        visible: &Format,
    ) -> output_grammar::Result<Option<Format>> {
        Ok(Some(if self.in_reasoning {
            Format::sequence(vec![
                Format::tag("", Format::any_text(), self.tokens.end_think.text.as_str()),
                visible.clone(),
            ])
        } else {
            visible.clone()
        }))
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        self.buffer.append(self.tokens.strip_stop_tokens(delta));
        Ok(self.advance(false))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(self.advance(true))
    }
}

#[cfg(test)]
mod tests;
