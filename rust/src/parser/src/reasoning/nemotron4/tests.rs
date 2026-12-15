// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use std::sync::Arc;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution};

pub(crate) fn tokenizer() -> DynTokenizer {
    Arc::new(
        TestTokenizer::new()
            .with_special_token("<think>", 256)
            .with_special_token("</think>", 257)
            .with_special_token("<tool_call>", 258)
            .with_special_token("</tool_call>", 259)
            .with_special_token("<|im_start|>", 260)
            .with_special_token("<|im_end|>", 261),
    )
}

fn collect(text: &str, width: usize, prompt: &[u32], tools: bool, force: bool) -> (String, String) {
    let mut parser = Nemotron4ReasoningParser::new(tokenizer()).unwrap();
    parser.configure(tools, force);
    parser.initialize(prompt).unwrap();
    let mut reasoning = String::new();
    let mut content = String::new();
    let tokenizer = tokenizer();
    let mut input = DecodedText::default();
    let mut rest = text;
    while !rest.is_empty() {
        let marker = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
            .into_iter()
            .find(|s| rest.starts_with(s));
        let (spelling, id) = match marker {
            Some(marker) => (marker, tokenizer.token_to_id(marker).unwrap()),
            None => (&rest[..rest.chars().next().unwrap().len_utf8()], 42),
        };
        input.append(DecodedText {
            text: spelling.into(),
            attributions: [TokenAttribution {
                token_id: id,
                anchor: TokenAnchor::Visible { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        });
        rest = &rest[spelling.len()..];
    }
    while !input.text.is_empty() {
        let end = input.text.char_indices().nth(width).map_or(input.text.len(), |(at, _)| at);
        let delta = parser.push(input.drain_prefix(end)).unwrap();
        reasoning.push_str(&delta.reasoning.map_or_else(String::new, |v| v.text));
        content.push_str(&delta.content.map_or_else(String::new, |v| v.text));
    }
    let delta = parser.finish().unwrap();
    reasoning.push_str(&delta.reasoning.map_or_else(String::new, |v| v.text));
    content.push_str(&delta.content.map_or_else(String::new, |v| v.text));
    (reasoning, content)
}

#[test]
fn boundaries_preserve_content_and_whitespace_at_every_chunk_size() {
    let text = "<think>\nréfléchir</think>\n answer <think>literal</think> \n";
    for width in 1..=text.len() {
        assert_eq!(
            collect(text, width, &[256], false, false),
            (
                "réfléchir".into(),
                "\n answer <think>literal</think> \n".into()
            ),
            "width={width}"
        );
    }
    assert_eq!(
        collect("answer <think>literal", 1, &[260, 256, 257], false, false),
        ("".into(), "answer <think>literal".into())
    );
    // A new assistant turn does not inherit an earlier turn's closed reasoning.
    assert_eq!(
        collect("reason", 1, &[257, 260], false, false),
        ("reason".into(), "".into())
    );
}

#[test]
fn terminal_calls_escape_unclosed_reasoning_only_when_tools_are_enabled() {
    let call =
        "<tool_call>\n<function=run><parameter=command>pwd</parameter></function></tool_call>";
    for width in 1..=call.len() {
        let text = format!("consider {call}\n");
        assert_eq!(
            collect(&text, width, &[256], true, false),
            ("consider ".into(), format!("{call}\n"))
        );
        assert_eq!(
            collect(&text, width, &[256], false, false),
            (text.clone(), "".into())
        );
        let draft = format!("{text}but that would be wrong");
        assert_eq!(
            collect(&draft, width, &[256], true, false),
            (draft, "".into())
        );
    }
    let text = format!("draft {call} revise {call}");
    assert_eq!(
        collect(&text, 1, &[256], true, false),
        (format!("draft {call} revise "), call.into())
    );
}

#[test]
fn nonempty_fallback_does_not_duplicate_reasoning_or_drop_whitespace() {
    for width in 1..=40 {
        assert_eq!(
            collect("work</think> \n", width, &[256], false, true),
            ("".into(), "work \n".into())
        );
        assert_eq!(
            collect("work", width, &[256], false, true),
            ("".into(), "work".into())
        );
        assert_eq!(
            collect("work</think> answer \n", width, &[256], false, true),
            ("work".into(), " answer \n".into())
        );
    }
}

#[test]
fn boundaries_use_ids_and_reasoning_usage_excludes_markers_and_stop() {
    let mut parser = Nemotron4ReasoningParser::new(tokenizer()).unwrap();
    parser.initialize(&[256]).unwrap();
    let mut result = ReasoningDelta::default();
    for (id, text) in [
        (42, "quoted </think>"),
        (257, "</think>"),
        (43, "answer"),
        (261, "<|im_end|>"),
    ] {
        let delta = parser
            .push(DecodedText {
                text: text.into(),
                attributions: [TokenAttribution {
                    token_id: id,
                    anchor: TokenAnchor::Visible { byte_offset: 0 },
                }]
                .into_iter()
                .collect(),
            })
            .unwrap();
        if let Some(value) = delta.reasoning {
            result.push_reasoning(value);
        }
        if let Some(value) = delta.content {
            result.push_content(value);
        }
    }
    assert!(parser.finish().unwrap().is_empty());
    let reasoning = result.reasoning.unwrap();
    assert_eq!(reasoning.text, "quoted </think>");
    assert_eq!(
        reasoning.attributions.iter().map(|v| v.token_id).collect::<Vec<_>>(),
        [42]
    );
    assert_eq!(result.content.unwrap().text, "answer");
}
