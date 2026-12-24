// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::OnceLock;

use fastokens::{Error as FastokensError, pre_tokenizers::Error as PreTokenizerError};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tokenizers::Tokenizer as HfTokenizer;
use tracing::warn;

use crate::Result;

/// A lazily constructed fallback using the exact configuration loaded at startup.
pub(super) struct HfFallback {
    tokenizer_json: Box<str>,
    right_aligned_digits: bool,
    tokenizer: OnceLock<std::result::Result<Box<HfTokenizer>, String>>,
}

impl HfFallback {
    pub(super) fn new(tokenizer_json: &Value) -> Result<Self> {
        let right_aligned_digits = has_right_aligned_digits(&tokenizer_json["pre_tokenizer"]);
        let tokenizer_json = serde_json::to_string(tokenizer_json).map_err(|error| {
            tokenizer_error!("failed to retain tokenizer: {}", error.as_report())
        })?;
        Ok(Self {
            tokenizer_json: tokenizer_json.into_boxed_str(),
            right_aligned_digits,
            tokenizer: OnceLock::new(),
        })
    }

    pub(super) fn recover(
        &self,
        error: FastokensError,
        encode: impl FnOnce(&HfTokenizer) -> tokenizers::Result<Vec<u32>>,
    ) -> Result<Vec<u32>> {
        // Fastokens wraps PCRE2 runtime errors in Unsupported, without a numeric code.
        if !matches!(&error, FastokensError::PreTokenizer(PreTokenizerError::Unsupported(message))
            if message.starts_with("PCRE2:") && message.contains("JIT stack limit reached"))
        {
            return Err(tokenizer_error!("encoding failed: {}", error.as_report()));
        }

        self.encode("fastokens regex JIT stack exhausted", encode)
            .map_err(|fallback_error| {
                tokenizer_error!(
                    "encoding failed: {}; {}",
                    error.as_report(),
                    fallback_error.as_report(),
                )
            })
    }

    pub(super) fn needs_reference_encoding(&self, text: &str) -> bool {
        // Fastokens 0.2.1 uses 1 KiB overlap between parallel regex chunks.
        // This lookahead needs the end of the digit run, even when each match
        // is only three digits. Runs beyond that overlap can silently misalign.
        if !self.right_aligned_digits || text.len() < 1024 {
            return false;
        }
        let mut run_bytes = 0;
        text.chars().any(|c| {
            run_bytes = if c.is_numeric() {
                run_bytes + c.len_utf8()
            } else {
                0
            };
            run_bytes >= 1024
        })
    }

    pub(super) fn encode(
        &self,
        reason: &str,
        encode: impl FnOnce(&HfTokenizer) -> tokenizers::Result<Vec<u32>>,
    ) -> Result<Vec<u32>> {
        let tokenizer = self.tokenizer.get_or_init(|| {
            // One warning and one fallback construction per tokenizer, even when
            // multiple requests encounter the limit concurrently. Never log input text.
            warn!(
                reason,
                "using HuggingFace tokenizers for affected encodings"
            );
            HfTokenizer::from_bytes(self.tokenizer_json.as_bytes())
                .map(Box::new)
                .map_err(|error| error.to_report_string())
        });
        let tokenizer = tokenizer.as_ref().map_err(|fallback_error| {
            tokenizer_error!("HuggingFace fallback could not load: {}", fallback_error)
        })?;
        encode(tokenizer).map_err(|error| {
            tokenizer_error!(
                "HuggingFace fallback encoding failed: {}",
                error.as_report()
            )
        })
    }
}

fn has_right_aligned_digits(pre_tokenizer: &Value) -> bool {
    match pre_tokenizer["type"].as_str() {
        Some("Split") => pre_tokenizer["pattern"]["Regex"]
            .as_str()
            .is_some_and(|pattern| pattern.contains(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))")),
        Some("Sequence") => pre_tokenizer["pretokenizers"]
            .as_array()
            .is_some_and(|steps| steps.iter().any(has_right_aligned_digits)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrelated_errors_do_not_load_or_use_fallback() {
        let fallback = HfFallback::new(&Value::Null).unwrap();
        let error = fallback
            .recover(
                FastokensError::Model("missing vocabulary entry".into()),
                |_| panic!("model errors must not use the regex fallback"),
            )
            .unwrap_err();
        assert!(error.0.contains("missing vocabulary entry"));
        assert!(fallback.tokenizer.get().is_none());
    }

    #[test]
    fn fallback_load_failure_preserves_original_error() {
        let fallback = HfFallback::new(&Value::Null).unwrap();
        let error = fallback
            .recover(
                PreTokenizerError::Unsupported("PCRE2: JIT stack limit reached".into()).into(),
                |_| panic!("invalid tokenizer must not encode"),
            )
            .unwrap_err();
        assert!(error.0.contains("JIT stack limit reached"));
        assert!(error.0.contains("HuggingFace fallback could not load"));
    }
}
