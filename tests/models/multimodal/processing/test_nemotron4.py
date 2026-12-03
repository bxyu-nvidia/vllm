# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image boundaries, transparency, and spatial merging for Nemotron4."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.config import ModelConfig
from vllm.model_executor.models.mistral3 import Mistral3PatchMerger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.transformers_utils.configs.nemotron4 import Nemotron4Config
from vllm.transformers_utils.processors.nemotron4 import (
    Nemotron4ImageProcessor,
    Nemotron4Processor,
)

NEMO_IMAGE_TOKENS = {
    "image_token": "<nemo:img>",
    "image_break_token": "<nemo:img_break>",
    "image_end_token": "<nemo:/img>",
}


def _tokenizer(special_tokens: list[str]) -> TokenizersBackend:
    """Word-level tokenizer mapping `special_tokens` to ids 1, 2, ..."""
    vocab = {"<unk>": 0} | {token: i for i, token in enumerate(special_tokens, 1)}
    return TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        additional_special_tokens=special_tokens,
    )


def _model_config(
    path,
    tokenizer,
    processor_config: dict[str, str] | None = None,
    video_geometry: dict[str, object] | None = None,
    **kwargs,
) -> ModelConfig:
    """Save a tiny Nemotron4 checkpoint whose image token id is 1.

    ``video_geometry`` sets the video frame size fields of config.json
    (``video_target_num_patches``, ``video_maintain_aspect_ratio``).
    """
    tokenizer.save_pretrained(path)
    if processor_config is not None:
        (path / "processor_config.json").write_text(json.dumps(processor_config))
    Nemotron4Config(
        text_config={
            "layer_types": ["mlp"],
            "hidden_size": 8,
            "vocab_size": 5,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 8,
        },
        vision_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "patch_size": 14,
            "image_size": 56,
        },
        image_token_id=1,
        spatial_merge_size=2,
        architectures=["Nemotron4ForConditionalGeneration"],
        **(video_geometry or {}),
    ).save_pretrained(path)
    return ModelConfig(str(path), max_model_len=2048, **kwargs)


@pytest.fixture
def processor():
    tokenizer = _tokenizer(["<img>", "<image_break>", "</img>", "<video>"])
    return Nemotron4Processor(
        Nemotron4ImageProcessor(),
        tokenizer,
        patch_size=14,
        spatial_merge_size=2,
        image_token="<img>",
        image_break_token="<image_break>",
        image_end_token="</img>",
    )


@pytest.mark.parametrize(
    ("size", "expected_size", "expected_image_tokens"),
    [
        ((29, 29), (56, 56), 4),
        ((84, 56), (56, 84), 6),
        ((1700, 1540), (952, 1036), 1258),
        ((1054, 29), (56, 1036), 74),
    ],
)
def test_image_tokens_follow_actual_resize(
    processor, size, expected_size, expected_image_tokens
):
    result = processor(text="<img>", images=[Image.new("RGB", size)])
    pixels = result["pixel_values"][0]
    assert pixels.shape[-2:] == expected_size
    tokens = result["input_ids"][0].tolist()
    assert tokens.count(1) == expected_image_tokens
    assert tokens[-1] == 3
    assert tokens.count(2) == expected_size[0] // 28 - 1


def test_image_preprocessing_is_independent_of_other_image_sizes():
    processor = Nemotron4ImageProcessor()
    image = Image.new("RGB", (31, 59), "red")
    alone = processor(images=[image])["pixel_values"][0]
    batched = processor(images=[Image.new("RGB", (140, 28)), image])
    height, width = batched["image_sizes"][1]
    torch.testing.assert_close(
        alone, batched["pixel_values"][1, :, :height, :width], rtol=0, atol=0
    )
    assert batched["image_sizes"][0] != batched["image_sizes"][1]


def test_transparent_pixels_are_composited_on_white():
    processor = Nemotron4ImageProcessor()
    transparent = processor(images=[Image.new("RGBA", (28, 28), (255, 0, 0, 0))])
    white = processor(images=[Image.new("RGB", (28, 28), "white")])
    torch.testing.assert_close(transparent["pixel_values"][0], white["pixel_values"][0])


def test_patch_merger_keeps_channel_then_spatial_order_for_each_image():
    merger = Mistral3PatchMerger(2, spatial_merge_size=2, patch_size=1)
    with torch.no_grad():
        merger.merging_layer.weight.zero_()
        merger.merging_layer.weight[0, 0] = 1
        merger.merging_layer.weight[1, 7] = 1
    features = torch.arange(24, dtype=torch.float32).reshape(12, 2)
    actual = merger(features, torch.tensor([[2, 4], [2, 2]]))
    torch.testing.assert_close(
        actual, torch.tensor([[0.0, 11.0], [4.0, 15.0], [16.0, 23.0]])
    )


@pytest.mark.parametrize(
    ("num_frames", "configured_frames"),
    [(2, None), (18, None), (18, 18), (65, 64)],
)
def test_video_frames_use_image_embeddings_in_order(
    tmp_path, processor, num_frames, configured_frames
):
    # 16-patch video frames: a 56 x 56 frame keeps the size of the 56 x 56
    # image, so the video and image paths can be compared.
    model_config = _model_config(
        tmp_path,
        processor.tokenizer,
        video_geometry={"video_target_num_patches": 16},
        limit_mm_per_prompt={"image": 64, "video": 1},
        media_io_kwargs=(
            {"video": {"num_frames": configured_frames}}
            if configured_frames is not None
            else None
        ),
    )
    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    frames = np.stack(
        [
            np.full((56, 56, 3), (255 - i, 0, i), dtype=np.uint8)
            for i in range(num_frames)
        ]
    )

    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [frames]}),
    )
    max_frames = configured_frames or 16
    selected_indices = np.linspace(
        0, num_frames - 1, min(num_frames, max_frames)
    ).astype(int)
    images = [Image.fromarray(frames[i]) for i in selected_indices]
    image_result = mm_processor(
        "\n".join(["<img>"] * len(images)),
        mm_items=mm_processor.info.parse_mm_data({"image": images}),
    )

    pixels = result["mm_kwargs"]["video"][0]["pixel_values_videos"].data
    assert len(pixels) == len(images)
    assert pixels[0][0].mean() > pixels[-1][0].mean()
    assert pixels[0][2].mean() < pixels[-1][2].mean()
    placeholder = result["mm_placeholders"]["video"][0]
    assert placeholder.is_embed.sum().item() == 4 * len(images)
    assert result["prompt_token_ids"].count(processor.image_token_id) == 4 * len(images)
    assert result["prompt_token_ids"] == image_result["prompt_token_ids"]
    for video_pixels, image_item in zip(
        pixels, image_result["mm_kwargs"]["image"], strict=True
    ):
        torch.testing.assert_close(
            video_pixels, image_item["pixel_values"].data, rtol=0, atol=0
        )
    image_placeholders = image_result["mm_placeholders"]["image"]
    video_embed_positions = [
        placeholder.offset + i
        for i, embedded in enumerate(placeholder.is_embed.tolist())
        if embedded
    ]
    image_embed_positions = [
        image.offset + i
        for image in image_placeholders
        for i, embedded in enumerate(image.is_embed.tolist())
        if embedded
    ]
    assert video_embed_positions == image_embed_positions


@pytest.fixture
def nemo_token_config(tmp_path):
    tokenizer = _tokenizer([*NEMO_IMAGE_TOKENS.values(), "<nemo:video>"])
    # A 24-patch video frame that keeps the aspect ratio: an 84 x 56 frame
    # keeps its size (6 x 4 patches).
    return _model_config(
        tmp_path,
        tokenizer,
        processor_config=NEMO_IMAGE_TOKENS,
        video_geometry={
            "video_target_num_patches": 24,
            "video_maintain_aspect_ratio": True,
        },
        limit_mm_per_prompt={"image": 1, "video": 1},
    )


def test_profiling_uses_checkpoint_token_names(tmp_path):
    """Server startup profiles with the token names from processor_config.json."""
    tokenizer = _tokenizer([*NEMO_IMAGE_TOKENS.values(), "<nemo:video>"])
    model_config = _model_config(
        tmp_path,
        tokenizer,
        processor_config=NEMO_IMAGE_TOKENS,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    dummy = mm_processor.get_dummy_mm_inputs({"image": 1, "video": 1})

    # One 1036x1036 image (37x37 tokens) plus a video of 448x448 frames (the
    # default 1024 patches, 16x16 tokens): 2048 // (17 * 16) = 7 frames.
    assert dummy["prompt_token_ids"].count(1) == 37 * 37 + 7 * 16 * 16


@pytest.mark.parametrize(
    ("prompt", "modality", "media"),
    [
        ("<nemo:img>", "image", [Image.new("RGB", (84, 56))]),
        ("<nemo:video>", "video", [np.zeros((1, 56, 84, 3), dtype=np.uint8)]),
    ],
)
def test_checkpoint_placeholders_expand_to_image_tokens(
    nemo_token_config, prompt, modality, media
):
    mm_processor = MULTIMODAL_REGISTRY.create_processor(nemo_token_config)

    result = mm_processor(
        prompt, mm_items=mm_processor.info.parse_mm_data({modality: media})
    )

    # Two rows of three image tokens, a row break, and the image end token.
    assert result["prompt_token_ids"] == [1, 1, 1, 2, 1, 1, 1, 3]


def test_image_token_must_match_config_id(tmp_path):
    tokenizer = _tokenizer([*NEMO_IMAGE_TOKENS.values(), "<nemo:video>"])
    model_config = _model_config(tmp_path, tokenizer)

    with pytest.raises(ValueError, match="image_token_id=1"):
        MULTIMODAL_REGISTRY.create_processor(model_config).info.get_hf_processor()


@pytest.mark.parametrize(
    ("preprocessor_size", "processor_size", "mm_processor_kwargs", "edge", "width"),
    [
        # No size in the checkpoint: the 1036 px default.
        (None, None, None, 1036, 1036),
        # preprocessor_config.json, as in the 2048 px exports.
        ({"longest_edge": 2048}, None, None, 2048, 2072),
        # processor_config.json only.
        (None, {"longest_edge": 1540}, None, 1540, 1540),
        # --mm-processor-kwargs wins over the checkpoint.
        ({"longest_edge": 2048}, None, {"size": {"longest_edge": 1036}}, 1036, 1036),
        # An explicit size also replaces an incompatible checkpoint size.
        (
            {"height": 1024, "width": 1024},
            None,
            {"size": {"longest_edge": 1036}},
            1036,
            1036,
        ),
        (
            None,
            {"height": 1024, "width": 1024},
            {"size": {"longest_edge": 1036}},
            1036,
            1036,
        ),
    ],
)
def test_image_size_comes_from_checkpoint(
    tmp_path, preprocessor_size, processor_size, mm_processor_kwargs, edge, width
):
    """Images get the export's image processor size, not a fixed 1036 px."""
    if preprocessor_size is not None:
        (tmp_path / "preprocessor_config.json").write_text(
            json.dumps({"size": preprocessor_size})
        )
    processor_config = None
    if processor_size is not None:
        processor_config = {"image_processor": {"size": processor_size}}
    tokenizer = _tokenizer(["<img>", "<image_break>", "</img>", "<video>"])
    model_config = _model_config(
        tmp_path,
        tokenizer,
        processor_config=processor_config,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs=mm_processor_kwargs,
    )
    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    assert mm_processor.info.get_hf_processor().image_processor.size == {
        "longest_edge": edge
    }
    result = mm_processor(
        "<img>",
        mm_items=mm_processor.info.parse_mm_data(
            {"image": [Image.new("RGB", (3000, 56))]}
        ),
    )
    assert result["mm_kwargs"]["image"][0]["pixel_values"].data.shape[-1] == width
    # The memory profile uses a square image of the same longest edge.
    multiple = 28
    side = -(-edge // multiple)
    dummy = mm_processor.get_dummy_mm_inputs({"image": 1})
    assert dummy["prompt_token_ids"].count(1) == side * side


@pytest.mark.parametrize("override", [None, {"size": {"longest_edge": 1036}}])
def test_checkpoint_image_size_must_set_longest_edge_unless_overridden(
    tmp_path, override
):
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps({"size": {"height": 1024, "width": 1024}})
    )
    tokenizer = _tokenizer(["<img>", "<image_break>", "</img>", "<video>"])
    model_config = _model_config(tmp_path, tokenizer)

    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    if override is None:
        with pytest.raises(ValueError, match="size.longest_edge"):
            mm_processor.info.get_hf_processor()
    else:
        result = mm_processor(
            "<img>",
            mm_items=mm_processor.info.parse_mm_data(
                {"image": [Image.new("RGB", (3000, 56))]}
            ),
            hf_processor_mm_kwargs=override,
        )
        pixels = result["mm_kwargs"]["image"][0]["pixel_values"].data
        assert pixels.shape[-2:] == (28, 1036)
        assert result["prompt_token_ids"].count(1) == 37
