// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;

#[test]
fn nemotron4_pixels_match_python_processor() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/multimodal/nemotron4/fixtures");
    let cases: Value =
        serde_json::from_slice(&std::fs::read(root.join("cases.json")).unwrap()).unwrap();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let width = case["width"].as_u64().unwrap() as u32;
        let height = case["height"].as_u64().unwrap() as u32;
        let image = if case["alpha"].as_bool().unwrap() {
            DynamicImage::ImageRgba8(image::RgbaImage::from_fn(width, height, |x, y| {
                image::Rgba(std::array::from_fn(|c| {
                    ((x * 17 + y * 31 + c as u32 * 53) % 256) as u8
                }))
            }))
        } else {
            DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
                image::Rgb(std::array::from_fn(|c| {
                    ((x * 17 + y * 31 + c as u32 * 53) % 256) as u8
                }))
            }))
        };
        let processor = Nemotron4Processor {
            longest_edge: case["edge"].as_u64().unwrap() as u32,
            multiple: 28,
        };
        let output = processor.preprocess(&[image]).unwrap();
        let shape: Vec<usize> = serde_json::from_value(case["shape"].clone()).unwrap();
        assert_eq!(output.encoder_input.shape(), shape, "{name}");
        let reference = std::fs::read(root.join(format!("{name}.f32"))).unwrap();
        assert_eq!(reference.len(), output.encoder_input.len() * 4);
        let error = output
            .encoder_input
            .iter()
            .zip(reference.chunks_exact(4))
            .map(|(&actual, bytes)| (actual - f32::from_le_bytes(bytes.try_into().unwrap())).abs())
            .fold(0.0, f32::max);
        assert!(
            error < 2e-6,
            "{name}: maximum normalized pixel error {error}"
        );
    }
}

use crate::multimodal::{
    MmLimitSpec, MmModality, MultimodalConfigFiles, MultimodalModelInfo, finalize_rendered_prompt,
};
use crate::renderer::hf::{ChatTemplateContentFormatOption, HfChatRenderer, MultimodalRenderInfo};
use crate::{ChatContentPart, ChatMessage, ChatRenderer, ChatRequest};
use base64::Engine as _;
use std::sync::Arc;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::MmKwargValue;
use vllm_engine_core_client::protocol::tensor::WireArrayData;
use vllm_text::Prompt;
use vllm_tokenizer::test_utils::TestTokenizer;

fn image_url(width: u32, height: u32) -> String {
    let mut bytes = std::io::Cursor::new(Vec::new());
    DynamicImage::new_rgb8(width, height)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
    )
}

#[tokio::test]
async fn nemotron4_renders_and_sends_unpadded_images_with_correct_embedding_masks() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.json");
    let processor = directory.path().join("processor_config.json");
    std::fs::write(
        &config,
        json!({"model_type":"nemotron4", "image_token_id":1000,
        "vision_config":{"patch_size":14}, "spatial_merge_size":2})
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        &processor,
        json!({"image_token":"<nemo:img>",
        "image_break_token":"<nemo:img_break>", "image_end_token":"<nemo:/img>",
        "image_processor":{"size":{"longest_edge":56}}})
        .to_string(),
    )
    .unwrap();
    let tokenizer = Arc::new(
        TestTokenizer::new()
            .with_special_token("<nemo:img>", 1000)
            .with_special_token("<nemo:img_break>", 1001)
            .with_special_token("<nemo:/img>", 1002),
    );
    let info = MultimodalModelInfo::from_paths(
        "test".into(),
        Some("nemotron4".into()),
        MultimodalConfigFiles {
            config: Some(&config),
            processor_config: Some(&processor),
            ..Default::default()
        },
        tokenizer.clone(),
        HashMap::from([(MmModality::Image, MmLimitSpec::Count(256))]),
        &Default::default(),
    )
    .unwrap()
    .unwrap();
    let renderer = HfChatRenderer::new(Some("{% for part in messages[0].content %}{% if part.type == 'image' %}<nemo:img>{% else %}{{ part.text }}{% endif %}{% endfor %}".into()),
        HashMap::new(), ChatTemplateContentFormatOption::OpenAi).unwrap()
        .with_multimodal(Some(MultimodalRenderInfo {image_token:Some("<nemo:img>".into()), ..Default::default()}))
        .with_structural_encoding(tokenizer).unwrap();
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![
            ChatContentPart::text("<nemo:img>"), // Literal client text must stay ordinary.
            ChatContentPart::image_url(image_url(112, 112)),
            ChatContentPart::image_url(image_url(28, 56)),
        ])],
        ..ChatRequest::for_test()
    };
    let (prompt, features) = finalize_rendered_prompt(
        &request,
        renderer.render(&request).unwrap(),
        Some(&info),
        ModelDtype::BFloat16,
        Some(4096),
    )
    .await
    .unwrap();
    let Prompt::TokenIds(tokens) = prompt else {
        panic!("tokenized image prompt")
    };
    let features = features.unwrap();
    assert_eq!(features.len(), 2);
    let prefix_len = "<nemo:img>".len();
    assert_eq!(
        &tokens[prefix_len..],
        &[1000, 1000, 1001, 1000, 1000, 1002, 1000, 1001, 1000, 1002]
    );
    for (index, (shape, length, valid)) in
        [(vec![3, 56, 56], 6, 4), (vec![3, 56, 28], 4, 2)].into_iter().enumerate()
    {
        let feature = &features[index];
        assert_eq!(feature.mm_position.length, length);
        assert_eq!(
            feature.mm_position.offset,
            prefix_len + if index == 0 { 0 } else { 6 }
        );
        let mask = feature.mm_position.is_embed.as_ref().unwrap();
        let WireArrayData::RawView(bytes) = &mask.data else {
            panic!("inline mask")
        };
        assert_eq!(bytes.iter().filter(|&&v| v != 0).count(), valid);
        let data = feature.data.as_ref().unwrap();
        assert_eq!(data.len(), 1);
        let Some(MmKwargValue::Tensor(tensor)) = &data["pixel_values"].data else {
            panic!("pixel tensor")
        };
        assert_eq!(tensor.shape, shape);
    }
    // 192-page GDP documents must not be constrained by a model-spec limit of one.
    let media = llm_multimodal::MediaContentPart::ImageUrl {
        url: image_url(1, 1),
        detail: None,
        uuid: None,
    };
    let mut pages = vec![1000; 192];
    assert_eq!(
        info.prepare_multimodal(
            vec![media.clone(); 192],
            &mut pages,
            ModelDtype::BFloat16,
            Some(4096)
        )
        .await
        .unwrap()
        .len(),
        192
    );
    let mut limited = info;
    limited.limit_mm_per_prompt.insert(MmModality::Image, MmLimitSpec::Count(1));
    assert!(matches!(
        limited
            .prepare_multimodal(
                vec![media.clone(), media],
                &mut vec![1000; 2],
                ModelDtype::BFloat16,
                Some(4096)
            )
            .await,
        Err(crate::error::Error::MmLimitExceeded { limit: 1, .. })
    ));
}

#[tokio::test]
async fn nemotron4_server_image_overrides_resize_pixels_and_prompt_tokens() {
    use crate::backend::hf::HfChatBackend;
    use crate::{ChatBackend, LoadModelBackendsOptions};
    use vllm_text::backend::hf::ResolvedModelFiles;

    let directory = tempfile::tempdir().unwrap();
    let model = directory.path().to_str().unwrap();
    let original_config = json!({"model_type":"nemotron4", "image_token_id":1000,
        "vision_config":{"patch_size":14,"image_size":1036}, "spatial_merge_size":2});
    std::fs::write(
        directory.path().join("config.json"),
        original_config.to_string(),
    )
    .unwrap();
    std::fs::write(directory.path().join("tokenizer.json"), "{}").unwrap();
    std::fs::write(
        directory.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{{ messages[0].content }}"}"#,
    )
    .unwrap();
    let tokenizer = Arc::new(
        TestTokenizer::new()
            .with_special_token("<img>", 1000)
            .with_special_token("<image_break>", 1001)
            .with_special_token("</img>", 1002),
    );
    let media = llm_multimodal::MediaContentPart::ImageUrl {
        url: image_url(2048, 28),
        detail: None,
        uuid: None,
    };
    // CLI size wins over both checkpoint formats, including square-size exports.
    for source in [
        None,
        Some("preprocessor_config.json"),
        Some("processor_config.json"),
    ] {
        for checkpoint_size in [
            json!({"longest_edge":1036}),
            json!({"height":512,"width":512}),
        ] {
            if let Some(source) = source {
                let mut value = json!({"size":checkpoint_size});
                if source == "processor_config.json" {
                    value = json!({"image_processor":value});
                }
                std::fs::write(directory.path().join(source), value.to_string()).unwrap();
            }
            let options = LoadModelBackendsOptions {
                hf_overrides: serde_json::from_value(json!({"vision_config":{"image_size":2072}}))
                    .unwrap(),
                mm_processor_kwargs: serde_json::from_value(json!({"size":{"longest_edge":2048}}))
                    .unwrap(),
                ..Default::default()
            };
            let mut files = ResolvedModelFiles::new(model, None).await.unwrap();
            files.apply_overrides(&options.hf_overrides).unwrap();
            let patched: Value = serde_json::from_slice(
                &std::fs::read(files.config_path.as_ref().unwrap()).unwrap(),
            )
            .unwrap();
            assert_eq!(
                patched["vision_config"],
                json!({"patch_size":14,"image_size":2072})
            );
            let backend = HfChatBackend::from_resolved_model_files(
                files,
                model.into(),
                options,
                tokenizer.clone(),
            )
            .unwrap();
            let mut tokens = vec![1000];
            let features = backend
                .multimodal_model_info()
                .unwrap()
                .prepare_multimodal(
                    vec![media.clone()],
                    &mut tokens,
                    ModelDtype::BFloat16,
                    Some(8192),
                )
                .await
                .unwrap();
            // 2048 rounds up to 74 merged patches plus one row-end token.
            assert_eq!(tokens, [vec![1000; 74], vec![1002]].concat());
            assert_eq!(features[0].mm_position.length, 75);
            let Some(MmKwargValue::Tensor(tensor)) =
                &features[0].data.as_ref().unwrap()["pixel_values"].data
            else {
                panic!("expected image pixels")
            };
            assert_eq!(tensor.shape, vec![3, 28, 2072]);
            if let Some(source) = source {
                std::fs::remove_file(directory.path().join(source)).unwrap();
            }
        }
    }
    // Neither override mutates the checkpoint, and no flag retains the 1036px default.
    assert_eq!(
        serde_json::from_slice::<Value>(
            &std::fs::read(directory.path().join("config.json")).unwrap()
        )
        .unwrap(),
        original_config
    );
    let backend = HfChatBackend::from_resolved_model_files(
        ResolvedModelFiles::new(model, None).await.unwrap(),
        model.into(),
        LoadModelBackendsOptions::default(),
        tokenizer,
    )
    .unwrap();
    let mut tokens = vec![1000];
    let features = backend
        .multimodal_model_info()
        .unwrap()
        .prepare_multimodal(vec![media], &mut tokens, ModelDtype::BFloat16, Some(8192))
        .await
        .unwrap();
    assert_eq!(features[0].mm_position.length, 38);
    let Some(MmKwargValue::Tensor(tensor)) =
        &features[0].data.as_ref().unwrap()["pixel_values"].data
    else {
        panic!("expected image pixels")
    };
    assert_eq!(tensor.shape, vec![3, 28, 1036]);
}

#[test]
fn image_size_override_rejects_unsupported_model_instead_of_ignoring_it() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.json");
    std::fs::write(&config, r#"{"model_type":"qwen3_vl"}"#).unwrap();
    let error = MultimodalModelInfo::from_paths(
        "test".into(),
        Some("qwen3_vl".into()),
        MultimodalConfigFiles {
            config: Some(&config),
            ..Default::default()
        },
        Arc::new(TestTokenizer::new()),
        HashMap::new(),
        &serde_json::from_value(json!({"size":{"longest_edge":2048}})).unwrap(),
    )
    .err()
    .expect("unsupported model should fail at startup");
    assert!(matches!(error, crate::error::Error::Multimodal(message)
        if message.contains("only supported for Nemotron4")));
}

#[tokio::test]
#[ignore = "requires NT4_MODEL_DIR and NT4_IMAGE_PROMPT_IDS generated from the checkpoint"]
async fn nemotron4_checkpoint_image_prompt_parity() {
    use crate::backend::hf::HfChatBackend;
    use crate::{ChatBackend, LoadModelBackendsOptions};
    use vllm_text::backend::hf::ResolvedModelFiles;
    use vllm_tokenizer::HuggingFaceTokenizer;
    let model = std::env::var("NT4_MODEL_DIR").unwrap();
    let tokenizer = Arc::new(
        HuggingFaceTokenizer::new_hf(&std::path::Path::new(&model).join("tokenizer.json")).unwrap(),
    );
    let files = ResolvedModelFiles::new(&model, None).await.unwrap();
    let backend = HfChatBackend::from_resolved_model_files(
        files,
        model,
        LoadModelBackendsOptions::default(),
        tokenizer,
    )
    .unwrap();
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![
            ChatContentPart::text("Describe both images."),
            ChatContentPart::image_url(image_url(28, 28)),
            ChatContentPart::image_url(image_url(28, 56)),
        ])],
        ..ChatRequest::for_test()
    };
    let (actual, features) = finalize_rendered_prompt(
        &request,
        backend.chat_renderer().render(&request).unwrap(),
        backend.multimodal_model_info(),
        ModelDtype::BFloat16,
        Some(1048576),
    )
    .await
    .unwrap();
    let expected: Vec<u32> = serde_json::from_slice(
        &std::fs::read(std::env::var("NT4_IMAGE_PROMPT_IDS").unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(actual, Prompt::TokenIds(expected));
    assert_eq!(features.unwrap().len(), 2);
}
