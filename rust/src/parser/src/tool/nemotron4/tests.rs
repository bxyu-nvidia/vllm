// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use serde_json::json;
use std::sync::Arc;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{TokenAnchor, TokenAttribution};

fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "run".into(),
        description: None,
        strict: None,
        defer_loading: None,
        parameters: json!({"allOf":[{"$ref":"#/$defs/args"}], "$defs":{"args":{
            "type":"object", "properties":{"command":{"type":"string"},"count":{"type":"integer"},"options":{"type":"object"}}
        }}}),
    }]
}
fn collect(text: &str, width: usize) -> ToolParserOutput {
    let mut parser = Nemotron4ToolParser::new(&tools());
    let mut output = ToolParserOutput::default();
    let chars: Vec<_> = text.chars().collect();
    for chunk in chars.chunks(width) {
        parser.parse_into(&chunk.iter().collect::<String>(), &mut output).unwrap();
    }
    output.append(parser.finish().unwrap());
    output.coalesce()
}

#[test]
fn streamed_calls_preserve_arguments_text_and_indices() {
    let call = "<tool_call><function=run><parameter=command>echo été</parameter>\n<parameter=count>3.0</parameter><parameter=options>{'x': None, 'ok': True, 'values': [1, 2,],}</parameter></function></tool_call>";
    let input = format!("\nBefore\n{call}\nBetween\n{call}\nAfter\n");
    for width in 1..=input.len() {
        let out = collect(&input, width);
        assert_eq!(
            out.normal_text(),
            "\nBefore\n\nBetween\n\nAfter\n",
            "width={width}"
        );
        let calls = out.calls();
        assert_eq!(calls.len(), 2, "width={width}");
        for (index, call) in calls.iter().enumerate() {
            assert_eq!(call.tool_index, index);
            assert_eq!(call.name.as_deref(), Some("run"));
            assert_eq!(
                serde_json::from_str::<Value>(&call.arguments).unwrap(),
                json!({"command":"echo été","count":3,"options":{"x":null,"ok":true,"values":[1,2]}})
            );
        }
    }
}

#[test]
fn recovery_keeps_first_duplicate_and_literal_closing_tags() {
    let input = "<tool_call><function=run><parameter=command>echo '</parameter>'</parameter>\n<parameter=command>wrong</parameter>\n<parameter=count>3</function>done";
    for width in 1..=input.len() {
        let out = collect(input, width);
        assert_eq!(out.normal_text(), "done");
        assert_eq!(out.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&out.calls()[0].arguments).unwrap(),
            json!({"command":"echo '</parameter>'","count":3})
        );
    }
}

#[test]
fn incomplete_calls_and_format_mentions_remain_content() {
    for input in [
        "<function=run><parameter=command>pwd</parameter></function>",
        "example <tool_call> is the wrapper",
        "<tool_call><function=run>not parameters",
        "<tool_call><function=run",
        "<tool_call><func",
        "ordinary </think> text",
    ] {
        for width in 1..=input.len() {
            let out = collect(input, width);
            assert!(out.calls().is_empty(), "{input} width={width}");
            assert_eq!(out.normal_text(), input);
        }
    }
}

#[test]
fn trailing_prose_survives_a_late_wrapper_closer() {
    let out = collect(
        "<tool_call><function=run></function>\nDone.</tool_call>\nMore",
        1,
    );
    assert_eq!(out.calls().len(), 1);
    assert_eq!(out.normal_text(), "\nDone.\nMore");
}

#[test]
fn only_real_control_token_ids_open_calls_through_combined_parser() {
    use crate::reasoning::{Nemotron4ReasoningParser, ReasoningParser};
    use crate::unified::{CombinedParser, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};
    let tokenizer: DynTokenizer = Arc::new(
        TestTokenizer::new()
            .with_special_token("<think>", 256)
            .with_special_token("</think>", 257)
            .with_special_token("<tool_call>", 258)
            .with_special_token("</tool_call>", 259),
    );
    let mut reasoning = Nemotron4ReasoningParser::new(tokenizer.clone()).unwrap();
    reasoning.configure(true, false);
    let mut tool = Nemotron4ToolParser::new(&tools());
    tool.initialize_tokenizer(tokenizer);
    let mut parser = CombinedParser::new(Some(Box::new(reasoning)), Some(Box::new(tool)));
    parser.initialize(&[256]).unwrap();
    let mut out = UnifiedParserOutput::default();
    for (id, text) in [
        (20, "work"),
        (257, "</think>"),
        (
            21,
            "quoted <tool_call><function=run></function></tool_call>\n",
        ),
        (258, "<tool_call>"),
        (
            22,
            "<function=run><parameter=command>pwd</parameter></function>",
        ),
        (259, "</tool_call>"),
    ] {
        parser
            .parse_into(
                DecodedText {
                    text: text.into(),
                    attributions: [TokenAttribution {
                        token_id: id,
                        anchor: TokenAnchor::Visible { byte_offset: 0 },
                    }]
                    .into_iter()
                    .collect(),
                },
                &mut out,
            )
            .unwrap();
    }
    out.append(parser.finish().unwrap());
    let calls: Vec<_> = out
        .events
        .iter()
        .filter_map(|event| match event {
            UnifiedParserEvent::ToolCall(call) => Some(call),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, r#"{"command":"pwd"}"#);
    assert!(out.events.iter().any(|event| matches!(event, UnifiedParserEvent::Text(text) if text.starts_with("quoted <tool_call>"))));
}
