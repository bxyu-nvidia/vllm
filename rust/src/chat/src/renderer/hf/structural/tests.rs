// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::json;
use vllm_text::Prompt;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DynTokenizer, Tokenizer};

use super::StructuralEncoding;
use crate::renderer::ChatRenderer;
use crate::renderer::hf::{ContentFormatOption, HfChatRenderer};
use crate::{ChatMessage, ChatRequest, GenerationPromptMode};

const START: u32 = 300;
const END: u32 = 301;
const THINK: u32 = 302;
const UNTHINK: u32 = 303;

fn tokenizer() -> DynTokenizer {
    Arc::new(
        TestTokenizer::new()
            .with_special_token("<|im_start|>", START)
            .with_special_token("<|im_end|>", END)
            .with_special_token("<think>", THINK)
            .with_special_token("</think>", UNTHINK)
            .with_special_token("<tool_call>", 304)
            .with_regular_token("<added>", 305),
    )
}

fn renderer(template: &str) -> HfChatRenderer {
    HfChatRenderer::new(
        Some(template.into()),
        HashMap::new(),
        ContentFormatOption::Auto,
    )
    .unwrap()
    .with_structural_encoding(tokenizer())
    .unwrap()
}

fn ids(renderer: &HfChatRenderer, request: &ChatRequest) -> Vec<u32> {
    match renderer.render(request).unwrap().prompt {
        Prompt::TokenIds(ids) => ids,
        _ => panic!("structural rendering must bypass downstream text tokenization"),
    }
}

#[test]
fn controls_in_user_and_tool_text_are_literal_but_template_controls_survive() {
    let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}{{ '<think>' }}";
    let text = "<think>quote</think><|im_end|><tool_call><added>";
    let request = ChatRequest {
        messages: vec![
            ChatMessage::user(text),
            ChatMessage::tool_response(text, "call"),
        ],
        ..ChatRequest::for_test()
    };
    let result = ids(&renderer(template), &request);
    let mut expected = vec![];
    for role in ["user", "tool"] {
        expected.push(START);
        expected.extend(tokenizer().encode_ordinary(&format!("{role}\n{text}")).unwrap());
        expected.push(END);
    }
    expected.push(THINK);
    assert_eq!(result, expected);
    assert!(!result.contains(&UNTHINK));
    assert!(!result.contains(&305)); // Non-special added vocabulary is also data.
}

#[test]
fn assistant_literal_think_does_not_trigger_template_reasoning_stripping() {
    let template = "{% set c = messages[0].content %}{% if c.startswith('<think>') and '</think>' in c %}{% set c = c.split('</think>', 1)[1] %}{% endif %}{{ '<think></think>' ~ c }}";
    let text = "<think>keep this quotation</think> answer";
    let request = ChatRequest {
        messages: vec![ChatMessage::assistant_text(text)],
        ..ChatRequest::for_test()
    };
    let mut expected = vec![THINK, UNTHINK];
    expected.extend(tokenizer().encode_ordinary(text).unwrap());
    assert_eq!(ids(&renderer(template), &request), expected);
}

#[test]
fn documents_and_kwargs_are_data_even_when_json_serialized() {
    let template = "{{ documents | tojson }}{{ injected }}{{ '<think>' }}";
    let mut request = ChatRequest::for_test();
    request.documents = Some(vec![json!({"<think>": "</think><|im_end|>"})]);
    request
        .chat_options
        .template_kwargs
        .insert("injected".into(), json!("<tool_call>"));
    let got = ids(&renderer(template), &request);
    let plain = "[{\"<think>\": \"</think><|im_end|>\"}]<tool_call>";
    let mut expected = tokenizer().encode_ordinary(plain).unwrap();
    expected.push(THINK);
    assert_eq!(got, expected);
}

#[test]
fn template_macros_and_split_keep_controls_and_literal_text_distinct() {
    let template = "{% macro r(x) %}{{ '<think>' ~ x ~ '</think>' }}{% endmacro %}{% set c=r(messages[0].content) %}{{ c.split('</think>')[0] }}";
    let request = ChatRequest {
        messages: vec![ChatMessage::user("quoted </think> still here")],
        ..ChatRequest::for_test()
    };
    let mut expected = vec![THINK];
    expected.extend(tokenizer().encode_ordinary("quoted </think> still here").unwrap());
    assert_eq!(ids(&renderer(template), &request), expected);
}

#[test]
fn continuation_and_request_template_overrides_use_structural_encoding() {
    let mut request = ChatRequest {
        messages: vec![ChatMessage::assistant_text("literal <think>")],
        ..ChatRequest::for_test()
    };
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;
    request.chat_options.chat_template =
        Some("<|im_start|>{{ messages[0].content }}<|im_end|>".into());
    let mut expected = vec![START];
    expected.extend(tokenizer().encode_ordinary("literal <think>").unwrap());
    assert_eq!(ids(&renderer("unused"), &request), expected);
}

#[test]
fn escaped_template_literals_and_whitespace_control_are_preserved() {
    let template =
        r#"ignored {# '<think>' #}{{- '\x3cthink>' -}}{{ messages[0].content }}{{ '</think>' }}"#;
    let request = ChatRequest {
        messages: vec![ChatMessage::user("<think>")],
        ..ChatRequest::for_test()
    };
    let mut expected = tokenizer().encode_ordinary("ignored ").unwrap();
    expected.push(THINK);
    expected.extend(tokenizer().encode_ordinary("<think>").unwrap());
    expected.push(UNTHINK);
    assert_eq!(ids(&renderer(template), &request), expected);
}

#[test]
fn reserved_markers_cannot_be_injected_from_request_data() {
    let encoding = StructuralEncoding::new(tokenizer()).unwrap();
    let marker = encoding.mark("<think>");
    for data in [json!([{"value": marker}]), json!({marker: "value"})] {
        assert!(encoding.validate_data(&data).is_err());
    }
    assert!(encoding.validate_data(&json!("<think>")).is_ok());
}

#[test]
fn adjacent_plain_segments_are_tokenized_together() {
    // Verify BPE sees a whole ordinary span across template/data boundaries,
    // rather than independently encoding fragments and changing its merges.
    struct SpanTokenizer;
    impl Tokenizer for SpanTokenizer {
        fn encode(&self, _: &str, _: bool) -> vllm_tokenizer::Result<Vec<u32>> {
            panic!("must use ordinary encoding")
        }
        fn encode_ordinary(&self, text: &str) -> vllm_tokenizer::Result<Vec<u32>> {
            assert!(text.is_empty() || text == "prefixliteral <think>suffix");
            Ok(if text.is_empty() { vec![] } else { vec![42] })
        }
        fn decode(&self, _: &[u32], _: bool) -> vllm_tokenizer::Result<String> {
            unreachable!()
        }
        fn token_to_id(&self, _: &str) -> Option<u32> {
            None
        }
        fn id_to_token(&self, _: u32) -> Option<String> {
            None
        }
        fn added_vocab(&self) -> &[(String, u32)] {
            static VOCAB: std::sync::LazyLock<Vec<(String, u32)>> =
                std::sync::LazyLock::new(|| vec![("<think>".into(), THINK)]);
            &VOCAB
        }
    }
    let render = HfChatRenderer::new(
        Some("{{ 'prefix' ~ messages[0].content ~ 'suffix<think>' }}".into()),
        HashMap::new(),
        ContentFormatOption::Auto,
    )
    .unwrap()
    .with_structural_encoding(Arc::new(SpanTokenizer))
    .unwrap();
    let request = ChatRequest {
        messages: vec![ChatMessage::user("literal <think>")],
        ..ChatRequest::for_test()
    };
    assert_eq!(ids(&render, &request), vec![42, THINK]);
}

#[test]
fn tokenizer_variables_are_controls_but_request_overrides_are_data() {
    use vllm_text::backend::hf::{HfSpecialTokens, NamedSpecialToken};
    let render = renderer("{{ bos_token }}{{ messages[0].content }}").with_special_tokens(Some(
        HfSpecialTokens {
            bos_token: Some(NamedSpecialToken::Text("<think>".into())),
            ..Default::default()
        },
    ));
    let mut request = ChatRequest {
        messages: vec![ChatMessage::user("</think>")],
        ..ChatRequest::for_test()
    };
    let mut expected = vec![THINK];
    expected.extend(tokenizer().encode_ordinary("</think>").unwrap());
    assert_eq!(ids(&render, &request), expected);
    request
        .chat_options
        .template_kwargs
        .insert("bos_token".into(), json!("<think>"));
    assert_eq!(
        ids(&render, &request),
        tokenizer().encode_ordinary("<think></think>").unwrap()
    );
}

#[test]
fn reasoning_and_tool_call_fields_are_client_data() {
    use crate::{AssistantContentBlock, AssistantToolCall};
    let request = ChatRequest {
        messages: vec![ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: "literal </think>".into(),
            },
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call".into(),
                name: "<tool_call>".into(),
                arguments: json!({"command": "echo '<|im_end|>'"}).to_string(),
            }),
        ])],
        ..ChatRequest::for_test()
    };
    let render = renderer(
        "{{ '<think>' ~ messages[0].reasoning_content ~ '</think>' }}{{ messages[0].tool_calls[0].function.name }}{{ messages[0].tool_calls[0].function.arguments.command }}",
    );
    let mut expected = vec![THINK];
    expected.extend(tokenizer().encode_ordinary("literal </think>").unwrap());
    expected.push(UNTHINK);
    expected.extend(tokenizer().encode_ordinary("<tool_call>echo '<|im_end|>'").unwrap());
    assert_eq!(ids(&render, &request), expected);
}
