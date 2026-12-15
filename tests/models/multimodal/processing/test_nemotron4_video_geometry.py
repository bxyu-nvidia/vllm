# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron4 video frames get the training video size, not the image size.

NeMo RL training (``nemo_rl/data/energon/multimodal/task_encoders/
nemotron4_visual.py``) resizes every video frame to about
``video_target_num_patches`` ViT patches (1024 for the NM4 recipes, a square
grid: 448 x 448 pixels with 14-pixel patches), while images keep their aspect
ratio up to the 1036-pixel ``longest_edge``. Set ``NM4_NEMO_RL_ROOT`` to a
NeMo RL checkout to compare with the real training functions; without it, the
tests use fixed values produced by them.
"""

import ast
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.config import ModelConfig
from vllm.model_executor.models.nemotron4_vl import (
    Nemotron4DummyInputsBuilder,
    get_video_frame_geometry,
    resize_video_frame,
    video_frame_patch_grid,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.transformers_utils.configs.nemotron4 import Nemotron4Config
from vllm.transformers_utils.processors.nemotron4 import Nemotron4ImageProcessor

NEMO_RL_ROOT = os.environ.get("NM4_NEMO_RL_ROOT")
TRAINING_VISUAL = (
    Path(NEMO_RL_ROOT) / "nemo_rl/data/energon/multimodal/task_encoders"
    "/nemotron4_visual.py"
    if NEMO_RL_ROOT
    else None
)

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _load_training_process_frame():
    """Return the real training frame planner as f(w, h, target, keep) -> (w, h).

    ``process_frame`` is a closure of
    ``Nemotron4VisualTaskEncoder._plan_visual_occurrences``; its source is taken
    from the file with ``ast`` (the module imports Megatron Energon) and run
    with the closure variables of an NM4 run: no augmentation, downsample
    factor 2, the run's video options.
    """
    if TRAINING_VISUAL is None:
        return None
    source = TRAINING_VISUAL.read_text()
    [node] = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == "process_frame"
    ]
    code = "from __future__ import annotations\n" + ast.unparse(node)

    def call(width, height, target, maintain_aspect_ratio, patch_dim=14):
        namespace = {
            "math": math,
            "random": random,
            "self": SimpleNamespace(patch_dim=patch_dim, tiling_augment_prob=0.0),
            "data_augment": False,
            "min_num_patches": 4,
            "downsample_factor": 2,
            "video_target_patches": target,
            "video_maintain_aspect_ratio": maintain_aspect_ratio,
        }
        exec(compile(code, str(TRAINING_VISUAL), "exec"), namespace)
        frame = SimpleNamespace(
            width=width, height=height, is_video=True, aug_scale_frames_up=1.0
        )
        (columns, rows), _ = namespace["process_frame"](frame, 12100)
        return columns, rows

    return call


def _load_training_resize():
    """Return the real training pixel transform as f(image, w, h) -> tensor."""
    if TRAINING_VISUAL is None:
        return None
    source = TRAINING_VISUAL.read_text()
    tree = ast.parse(source)
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_composite_on_white", "_resize_like_nm4_export")
    ]
    assert len(nodes) == 2
    namespace = {"Image": Image, "np": np, "torch": torch}
    code = "from __future__ import annotations\n" + ast.unparse(
        ast.Module(body=nodes, type_ignores=[])
    )
    exec(compile(code, str(TRAINING_VISUAL), "exec"), namespace)
    return namespace["_resize_like_nm4_export"]


TRAINING_PROCESS_FRAME = _load_training_process_frame()
TRAINING_RESIZE = _load_training_resize()


def _tokenizer() -> TokenizersBackend:
    special_tokens = ["<img>", "<image_break>", "</img>", "<video>"]
    vocab = {"<unk>": 0} | {token: i for i, token in enumerate(special_tokens, 1)}
    return TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        additional_special_tokens=special_tokens,
    )


def _mm_processor(tmp_path, max_model_len=8192, **config_fields):
    """Processor of a tiny NM4 checkpoint with 14-pixel patches (as NM4)."""
    _tokenizer().save_pretrained(tmp_path)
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
        **config_fields,
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(
        str(tmp_path),
        max_model_len=max_model_len,
        limit_mm_per_prompt={"image": 1, "video": 1},
        media_io_kwargs={"video": {"num_frames": 4}},
    )
    return MULTIMODAL_REGISTRY.create_processor(model_config)


def _video(num_frames, height, width, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (num_frames, height, width, 3), dtype=np.uint8)


def test_geometry_defaults_to_training():
    assert get_video_frame_geometry(SimpleNamespace()) == (1024, False)
    config = SimpleNamespace(
        video_target_num_patches=None, video_maintain_aspect_ratio=None
    )
    assert get_video_frame_geometry(config) == (1024, False)


def test_geometry_reads_config():
    config = SimpleNamespace(
        video_target_num_patches=576, video_maintain_aspect_ratio=True
    )
    assert get_video_frame_geometry(config) == (576, True)


@pytest.mark.parametrize(
    "fields",
    [
        {"video_target_num_patches": 0},
        {"video_target_num_patches": 1024.0},
        {"video_target_num_patches": True},
        {"video_target_num_patches": 1000},  # not square
        {"video_maintain_aspect_ratio": "false"},
    ],
)
def test_geometry_rejects_invalid(fields):
    with pytest.raises(ValueError, match="video_"):
        get_video_frame_geometry(SimpleNamespace(**fields))


# (width, height, target, keep aspect) -> (columns, rows), from the training
# process_frame.
GRID_CASES = [
    (1280, 720, 1024, False, (32, 32)),
    (720, 1280, 1024, False, (32, 32)),
    (56, 56, 1024, False, (32, 32)),
    (1280, 720, 256, False, (16, 16)),
    (1280, 720, 16, False, (4, 4)),
    (1280, 720, 1024, True, (42, 24)),
    (720, 1280, 1024, True, (24, 42)),
    (640, 480, 1024, True, (36, 28)),
    (1000, 1000, 1024, True, (32, 32)),
    (84, 56, 24, True, (6, 4)),
    (4000, 10, 1024, True, (640, 2)),
]


@pytest.mark.parametrize(("width", "height", "target", "keep", "expected"), GRID_CASES)
def test_patch_grid_fixed_cases(width, height, target, keep, expected):
    assert video_frame_patch_grid(width, height, target, keep, 2) == expected


@pytest.mark.skipif(TRAINING_PROCESS_FRAME is None, reason="NM4_NEMO_RL_ROOT unset")
@pytest.mark.parametrize(("width", "height", "target", "keep", "expected"), GRID_CASES)
def test_patch_grid_fixed_cases_are_training_values(
    width, height, target, keep, expected
):
    assert TRAINING_PROCESS_FRAME(width, height, target, keep) == expected


@pytest.mark.skipif(TRAINING_PROCESS_FRAME is None, reason="NM4_NEMO_RL_ROOT unset")
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("target", [16, 64, 256, 576, 1024, 4096])
def test_patch_grid_matches_training(target, keep):
    rng = random.Random(target)
    sizes = [(rng.randint(1, 4000), rng.randint(1, 4000)) for _ in range(300)]
    sizes += [(1280, 720), (1920, 1080), (720, 1280), (640, 480), (1, 1)]
    for width, height in sizes:
        assert video_frame_patch_grid(
            width, height, target, keep, 2
        ) == TRAINING_PROCESS_FRAME(width, height, target, keep), (width, height)


@pytest.mark.parametrize(("height", "width"), [(720, 1280), (448, 448), (30, 50)])
def test_frame_pixels_match_training(height, width):
    """Pixels equal training's: float32 rescale, INTER_AREA resize, CLIP norm."""
    frame = _video(1, height, width)[0]
    actual = resize_video_frame(frame, 448, 448, Nemotron4ImageProcessor())
    assert actual.shape == (3, 448, 448)
    assert actual.dtype == torch.float32
    mean = torch.tensor(_CLIP_MEAN)[:, None, None]
    std = torch.tensor(_CLIP_STD)[:, None, None]
    if TRAINING_RESIZE is not None:
        reference = TRAINING_RESIZE(Image.fromarray(frame), 448, 448)
    else:
        import cv2

        array = np.asarray(frame, dtype=np.float32) / 255.0
        resized = cv2.resize(array, (448, 448), interpolation=cv2.INTER_AREA)
        reference = torch.from_numpy(resized).permute(2, 0, 1)
    torch.testing.assert_close(actual, (reference - mean) / std, rtol=0, atol=0)


def test_frame_rejects_non_rgb():
    with pytest.raises(ValueError, match="RGB"):
        resize_video_frame(
            np.zeros((8, 8, 4), np.uint8), 28, 28, Nemotron4ImageProcessor()
        )


def test_default_export_serves_the_training_frame_size(tmp_path):
    """An export without the fields: 448 x 448 frames, 16 x 16 tokens each."""
    mm_processor = _mm_processor(tmp_path)
    frames = _video(2, 720, 1280)
    result = mm_processor(
        "<video>", mm_items=mm_processor.info.parse_mm_data({"video": [frames]})
    )
    pixels = result["mm_kwargs"]["video"][0]["pixel_values_videos"].data
    assert [tuple(p.shape) for p in pixels] == [(3, 448, 448)] * 2
    dtype = mm_processor.info.ctx.model_config.dtype
    reference = resize_video_frame(frames[1], 448, 448, Nemotron4ImageProcessor())
    torch.testing.assert_close(pixels[1], reference.to(dtype), rtol=0, atol=0)
    tokens = result["prompt_token_ids"]
    assert tokens.count(1) == 2 * 16 * 16
    assert tokens.count(2) == 2 * 15  # <image_break> between the 16 rows
    assert tokens.count(3) == 2  # </img>
    assert result["mm_placeholders"]["video"][0].is_embed.sum().item() == 512


def test_images_keep_the_image_size(tmp_path):
    """Images still use longest_edge 1036 with the aspect ratio kept."""
    mm_processor = _mm_processor(tmp_path)
    result = mm_processor(
        "<img>",
        mm_items=mm_processor.info.parse_mm_data(
            {"image": [Image.new("RGB", (1280, 720))]}
        ),
    )
    pixels = result["mm_kwargs"]["image"][0]["pixel_values"].data
    assert tuple(pixels.shape[-2:]) == (588, 1036)
    assert result["prompt_token_ids"].count(1) == 21 * 37


def test_configured_aspect_ratio_geometry(tmp_path):
    mm_processor = _mm_processor(
        tmp_path, video_target_num_patches=1024, video_maintain_aspect_ratio=True
    )
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [_video(1, 720, 1280)]}),
    )
    [pixels] = result["mm_kwargs"]["video"][0]["pixel_values_videos"].data
    assert tuple(pixels.shape) == (3, 24 * 14, 42 * 14)
    assert result["prompt_token_ids"].count(1) == 12 * 21


def test_invalid_config_fails_at_profiling(tmp_path):
    mm_processor = _mm_processor(tmp_path, video_target_num_patches=1000)
    builder = Nemotron4DummyInputsBuilder(mm_processor.info)
    with pytest.raises(ValueError, match="must be square"):
        builder.get_dummy_mm_data(8192, {"video": 1}, {})


def test_dummy_video_uses_the_video_frame_size(tmp_path):
    mm_processor = _mm_processor(tmp_path)
    builder = Nemotron4DummyInputsBuilder(mm_processor.info)
    # 448 x 448 frames: 16 rows of 16 tokens and a break, 272 per frame. A long
    # sequence is capped by num_frames (4); a short one fits 3 frames.
    [video] = builder.get_dummy_mm_data(100_000, {"video": 1}, {})["video"]
    assert len(video) == 4
    assert video[0].shape[:2] == (448, 448)
    [video] = builder.get_dummy_mm_data(3 * 272 + 5, {"video": 1}, {})["video"]
    assert len(video) == 3
    dummy = mm_processor.get_dummy_mm_inputs({"video": 1})
    assert dummy["prompt_token_ids"].count(1) == 4 * 256
