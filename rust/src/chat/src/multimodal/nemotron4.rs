// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! NT4 image contract, matching vllm/transformers_utils/processors/nemotron4.py.

use std::collections::HashMap;

use image::DynamicImage;
use llm_multimodal::registry::{ModelRegistryError, RegistryResult};
use llm_multimodal::vision::transforms::TransformError;
use llm_multimodal::{
    Modality, ModelMetadata, ModelProcessorSpec, PreProcessorConfig, PreprocessedEncoderInputs,
    PromptReplacement, VisionPreProcessor,
};
use ndarray::Array4;
use serde_json::{Value, json};

pub(super) struct Nemotron4Spec;

fn token<'a>(metadata: &'a ModelMetadata<'_>, key: &str, fallback: &'a str) -> &'a str {
    metadata.config["_processor_config"][key].as_str().unwrap_or(fallback)
}

fn geometry(metadata: &ModelMetadata<'_>) -> RegistryResult<u32> {
    let patch = metadata.config_u32(&["vision_config", "patch_size"]);
    let merge = metadata.config_u32(&["spatial_merge_size"]);
    // The Python processor's resize alignment is 28, independently of config.
    if patch != Some(14) || merge != Some(2) {
        return Err(ModelRegistryError::InvalidConfig {
            message: "NT4 image preprocessing requires patch_size=14 and spatial_merge_size=2"
                .into(),
        });
    }
    Ok(28)
}

impl ModelProcessorSpec for Nemotron4Spec {
    fn name(&self) -> &'static str {
        "nemotron4"
    }

    fn matches(&self, metadata: &ModelMetadata<'_>) -> bool {
        metadata.config_model_type() == Some("nemotron4")
    }

    fn placeholder_token(&self, metadata: &ModelMetadata<'_>) -> RegistryResult<String> {
        let marker = token(metadata, "image_token", "<img>");
        if Some(metadata.token_id(marker)? as u32) != metadata.config_u32(&["image_token_id"]) {
            return Err(ModelRegistryError::InvalidConfig {
                message: "NT4 image_token must match image_token_id; check processor_config.json"
                    .into(),
            });
        }
        Ok(marker.into())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata<'_>) -> RegistryResult<i32> {
        metadata.token_id(&self.placeholder_token(metadata)?)
    }

    fn modality_limits(&self, _: &ModelMetadata<'_>) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, usize::MAX)]))
    }

    fn processor_kwargs(&self, _: &ModelMetadata<'_>) -> RegistryResult<Value> {
        Ok(json!({}))
    }

    fn vision_processor(
        &self,
        metadata: &ModelMetadata<'_>,
        config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        if modality != Modality::Image {
            return Err(ModelRegistryError::UnsupportedModality {
                spec: self.name(),
                modality,
            });
        }
        let multiple = geometry(metadata)?;
        let longest_edge = match &config.size {
            None => 1036,
            Some(size) => *size.get("longest_edge").filter(|&&v| v > 0).ok_or_else(|| {
                ModelRegistryError::InvalidConfig {
                    message: "NT4 image size requires a positive longest_edge".into(),
                }
            })?,
        };
        // Resolve structural tokens at startup, not on the first image request.
        metadata.token_id(token(metadata, "image_break_token", "<image_break>"))?;
        metadata.token_id(token(metadata, "image_end_token", "</img>"))?;
        Ok(Box::new(Nemotron4Processor {
            longest_edge,
            multiple,
        }))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata<'_>,
        output: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let multiple = geometry(metadata)?;
        let marker = self.placeholder_token(metadata)?;
        let image = self.placeholder_token_id(metadata)?;
        let row_end = metadata.token_id(token(metadata, "image_break_token", "<image_break>"))?;
        let end = metadata.token_id(token(metadata, "image_end_token", "</img>"))?;
        Ok(output
            .item_sizes
            .iter()
            .map(|&(height, width)| {
                let (rows, columns) = (height / multiple, width / multiple);
                let mut tokens = Vec::with_capacity((rows * (columns + 1)) as usize);
                for row in 0..rows {
                    tokens.extend(std::iter::repeat_n(image, columns as usize));
                    tokens.push(if row + 1 == rows { end } else { row_end });
                }
                PromptReplacement::sequence(Modality::Image, &marker, tokens)
            })
            .collect())
    }
}

struct Nemotron4Processor {
    longest_edge: u32,
    multiple: u32,
}

impl Nemotron4Processor {
    fn resized_size(&self, width: u32, height: u32) -> (u32, u32) {
        let ratio = (width.max(height) as f64 / self.longest_edge as f64).max(1.0);
        let align = |n: u32| {
            ((n as f64 / ratio).round_ties_even() as u32).div_ceil(self.multiple) * self.multiple
        };
        (align(width), align(height))
    }
}

/// Pixel-area weights. For enlargement OpenCV INTER_AREA uses two neighbours
/// with area-aligned coordinates; mixed shrinking/enlarging uses that path too.
fn resize_weights(input: usize, output: usize, area: bool) -> Vec<Vec<(usize, f32)>> {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|dst| {
            let left = dst as f64 * scale;
            if area {
                let right = (dst + 1) as f64 * scale;
                (left.floor() as usize..right.ceil() as usize)
                    .filter(|&src| src < input)
                    .map(|src| {
                        (
                            src,
                            ((right.min((src + 1) as f64) - left.max(src as f64)) / scale) as f32,
                        )
                    })
                    .collect()
            } else {
                let first = (left.floor() as usize).min(input - 1);
                let fraction =
                    ((dst + 1) as f64 - (first + 1) as f64 / scale).max(0.0).fract() as f32;
                vec![
                    (first, 1.0 - fraction),
                    ((first + 1).min(input - 1), fraction),
                ]
            }
        })
        .collect()
}

impl VisionPreProcessor for Nemotron4Processor {
    fn default_mean(&self) -> [f64; 3] {
        [0.48145466, 0.4578275, 0.40821073]
    }

    fn default_std(&self) -> [f64; 3] {
        [0.26862954, 0.26130258, 0.27577711]
    }

    fn model_name(&self) -> &'static str {
        "nemotron4"
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> usize {
        let (w, h) = self.resized_size(width, height);
        ((w / self.multiple) * (h / self.multiple)) as usize
    }

    fn preprocess(
        &self,
        images: &[DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        // Process independently: Python removes batch padding before sending
        // each pixel tensor to the engine. Padding changes NT4 vision embeddings.
        let [image] = images else {
            return Err(TransformError::ShapeError(
                "NT4 preprocessing expects one image at a time".into(),
            ));
        };
        let (width, height) = self.resized_size(image.width(), image.height());
        if width == 0 || height == 0 || image.width() == 0 || image.height() == 0 {
            return Err(TransformError::ShapeError(
                "NT4 image dimensions must be positive".into(),
            ));
        }
        let source = image.to_rgba8();
        let (sw, sh) = (source.width() as usize, source.height() as usize);
        let (w, h) = (width as usize, height as usize);
        let area = w <= sw && h <= sh;
        let xs = resize_weights(sw, w, area);
        let ys = resize_weights(sh, h, area);
        // Composite onto white, then rescale in FP32 before area interpolation,
        // matching Nemotron4ImageProcessor rather than resizing RGB bytes.
        let rgb: Vec<[f32; 3]> = source
            .pixels()
            .map(|pixel| {
                std::array::from_fn(|c| {
                    let alpha = u32::from(pixel[3]);
                    let value = (u32::from(pixel[c]) * alpha + 255 * (255 - alpha) + 127) / 255;
                    value as f32 / 255.0
                })
            })
            .collect();
        let mut horizontal = vec![[0.0f32; 3]; sh * w];
        for y in 0..sh {
            for (x, weights) in xs.iter().enumerate() {
                for &(sx, weight) in weights {
                    for c in 0..3 {
                        horizontal[y * w + x][c] += rgb[y * sw + sx][c] * weight;
                    }
                }
            }
        }
        let mean = self.default_mean();
        let std = self.default_std();
        let mut pixels = Array4::zeros((1, 3, h, w));
        for (y, weights) in ys.iter().enumerate() {
            for x in 0..w {
                for c in 0..3 {
                    let value = weights
                        .iter()
                        .map(|&(sy, weight)| horizontal[sy * w + x][c] * weight)
                        .sum::<f32>();
                    pixels[[0, c, y, x]] = (value - mean[c] as f32) / std[c] as f32;
                }
            }
        }
        Ok(PreprocessedEncoderInputs {
            encoder_input: pixels.into_dyn(),
            item_sizes: vec![(height, width)],
            feature_token_counts: vec![
                ((width / self.multiple) * (height / self.multiple)) as usize,
            ],
            model_specific: HashMap::new(),
        })
    }
}

#[cfg(test)]
mod tests;
