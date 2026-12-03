# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron4 video temporal compression (tubelets of T frames).

The prompt-parity tests compare against the NeMo RL training prompt builder
``_video_prompt`` in
``nemo_rl/data/energon/multimodal/task_encoders/nemotron4_visual.py`` (lines
200-226 at the time of writing). Set ``NM4_NEMO_RL_ROOT`` to a NeMo RL checkout
to run the real training function; without it, the tests use a copy of its
formula (``_training_video_prompt_copy`` below) and fixed expected strings
that were produced by the training function.
"""

import ast
import math
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import nn
from transformers import TokenizersBackend

from vllm.config import ModelConfig
from vllm.model_executor.models.nemotron4 import Nemotron4ForCausalLM
from vllm.model_executor.models.nemotron4_mtp import Nemotron4MTP
from vllm.model_executor.models.nemotron4_vl import (
    NEMOTRON4_VIDEO_LOADER_BACKEND,
    Nemotron4DummyInputsBuilder,
    Nemotron4ForConditionalGeneration,
    Nemotron4VideoBackend,
    get_video_temporal_patch_size,
    group_frames_into_tubelets,
    loader_frame_selection,
    pad_to_temporal_multiple,
    profile_video_num_frames,
    select_video_frame_count,
    training_video_frame_times,
    video_frame_timestamps,
    video_prompt_text,
    video_prompt_token_ids,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.media import ImageMediaIO, VideoMediaIO
from vllm.multimodal.parse import VideoProcessorItems
from vllm.multimodal.video import VIDEO_LOADER_REGISTRY
from vllm.transformers_utils.configs.nemotron4 import Nemotron4Config
from vllm.transformers_utils.processors.nemotron4 import (
    Nemotron4ImageProcessor,
    Nemotron4Processor,
)

# nemo_rl nemotron4_tokenization.MM_MARKER and nemotron4_visual
# COMPACT_IMAGE_PLACEHOLDER.
TRAINING_MM_MARKER = ""
TRAINING_PLACEHOLDER = f"<img>{TRAINING_MM_MARKER}</img>"

NEMO_RL_ROOT = os.environ.get("NM4_NEMO_RL_ROOT")
EVAL_TOKENIZER = os.environ.get(
    "NM4_EVAL_TOKENIZER",
    "/lustre/fsw/portfolios/nemotron/projects/nemotron_sw_eval/eval/data/"
    "nemotron-4-nano/tokenizer-n4-v6-262k-8f5dd326777c-nt4-chat-img-fcf3c59d5145",
)


def _training_video_prompt_copy(
    frame_timestamps: Sequence[float], temporal_patch_size: int
) -> str:
    """Copy of nemotron4_visual._video_prompt with frame_timestamps given."""
    frame_count = len(frame_timestamps)
    lines = ["This is a video:"]
    for frame_start in range(0, frame_count, temporal_patch_size):
        frame_end = min(frame_start + temporal_patch_size, frame_count)
        timestamps = [
            f"{'Frame' if frame_index == frame_start else 'frame'} "
            f"{frame_index + 1} sampled at {frame_timestamps[frame_index]:.2f} seconds"
            for frame_index in range(frame_start, frame_end)
        ]
        lines.append(" and ".join(timestamps) + f": {TRAINING_PLACEHOLDER}")
    return "\n".join(lines) + "\n"


def _load_training_video_prompt():
    """Return the real training ``_video_prompt`` as f(timestamps, T) -> str.

    The training module imports Megatron Energon and torchvision, so this
    executes only the function source, taken from the file with ``ast``.
    """
    if not NEMO_RL_ROOT:
        return None
    path = (
        Path(NEMO_RL_ROOT)
        / "nemo_rl/data/energon/multimodal/task_encoders/nemotron4_visual.py"
    )
    tree = ast.parse(path.read_text())
    [node] = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_video_prompt"
    ]
    namespace: dict[str, Any] = {
        "Sequence": Sequence,
        "COMPACT_IMAGE_PLACEHOLDER": TRAINING_PLACEHOLDER,
    }
    segment = ast.get_source_segment(path.read_text(), node)
    assert segment is not None
    source = "from __future__ import annotations\n" + segment
    exec(compile(source, str(path), "exec"), namespace)
    function = namespace["_video_prompt"]

    def call(timestamps, temporal_patch_size):
        text, tubelets = function(
            None,
            temporal_patch_size=temporal_patch_size,
            frame_timestamps=timestamps,
        )
        assert tubelets == len(timestamps) // temporal_patch_size
        return text

    return call


TRAINING_VIDEO_PROMPT = _load_training_video_prompt()


def _load_training_select_video_frames():
    """Return the real training frame selection as f(duration, S, max) -> times.

    ``_NemotronVisualProcessorAdapter._select_video_frames`` and the metadata
    helpers it calls are taken from ``nemotron4_visual.py`` with ``ast``, as
    above. The adapter options are those of the NM4 run YAML
    (``video_max_num_frames``, ``video_aug_scale_frames_up: 4``,
    ``video_aug_scale_resolution_only: true``) and the adapter defaults
    (``video_min_num_frames=8``, ``video_default_fps=2``, no jitter).
    """
    if not NEMO_RL_ROOT:
        return None
    path = (
        Path(NEMO_RL_ROOT)
        / "nemo_rl/data/energon/multimodal/task_encoders/nemotron4_visual.py"
    )
    tree = ast.parse(path.read_text())
    helpers = {
        "_metadata",
        "_required_metadata_int",
        "_required_metadata_float",
        "_optional_metadata_float",
    }
    nodes: list[ast.stmt] = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helpers
    ]
    nodes += [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_VideoSelection"
    ]
    [adapter] = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_NemotronVisualProcessorAdapter"
    ]
    [method] = [
        n
        for n in adapter.body
        if isinstance(n, ast.FunctionDef) and n.name == "_select_video_frames"
    ]
    assert len(nodes) == len(helpers) + 1
    source = "from __future__ import annotations\n" + ast.unparse(
        ast.Module(body=[*nodes, method], type_ignores=[])
    )
    namespace = {"random": random, "torch": torch, "dataclass": dataclass}
    exec(compile(source, str(path), "exec"), namespace)
    function = namespace["_select_video_frames"]

    def call(duration, num_source_frames, max_frames=64, temporal_patch_size=2):
        options = SimpleNamespace(
            video_aug_scale_frames_up=4,
            video_aug_scale_resolution_up=None,
            video_aug_scale_resolution_only=True,
            video_min_num_frames=8,
            video_max_num_frames=max_frames,
            video_default_fps=2,
            temporal_patch_size=temporal_patch_size,
            video_frame_temporal_jitter=False,
        )
        ref = SimpleNamespace(
            modality="video",
            metadata=(
                ("video_duration", duration),
                ("video_num_frames", num_source_frames),
            ),
        )
        return list(function(options, ref).timestamps)

    return call


TRAINING_SELECT_VIDEO_FRAMES = _load_training_select_video_frames()

PROMPT_CASES = [
    ([0.25, 0.75, 1.25, 1.75], 2),
    ([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], 2),
    ([3.004999, 3.005001, 10.0, 125.126], 2),
    ([0.25, 0.75, 1.25], 1),
]
# No odd frame count with T = 2: training never makes one, and the processor
# keeps a multiple of T distinct frames (test_t2_processor_prompt_matches_training
# checks the text that vLLM actually sends).


@pytest.mark.parametrize(("timestamps", "temporal_patch_size"), PROMPT_CASES)
def test_video_prompt_text_matches_training(timestamps, temporal_patch_size):
    actual = video_prompt_text(timestamps, temporal_patch_size, TRAINING_PLACEHOLDER)
    assert actual == _training_video_prompt_copy(timestamps, temporal_patch_size)
    if TRAINING_VIDEO_PROMPT is not None:
        assert actual == TRAINING_VIDEO_PROMPT(timestamps, temporal_patch_size)


def test_video_prompt_text_fixed_t2():
    # Produced by nemo_rl nemotron4_visual._video_prompt(temporal_patch_size=2).
    expected = (
        "This is a video:\n"
        "Frame 1 sampled at 0.25 seconds and frame 2 sampled at 0.75 seconds: "
        f"{TRAINING_PLACEHOLDER}\n"
        "Frame 3 sampled at 1.25 seconds and frame 4 sampled at 1.75 seconds: "
        f"{TRAINING_PLACEHOLDER}\n"
    )
    assert video_prompt_text([0.25, 0.75, 1.25, 1.75], 2, TRAINING_PLACEHOLDER) == (
        expected
    )


@pytest.mark.parametrize(("value", "expected"), [(None, 1), (1, 1), (2, 2)])
def test_video_temporal_patch_size_from_config(value, expected):
    config = (
        SimpleNamespace()
        if value is None
        else SimpleNamespace(video_temporal_patch_size=value)
    )
    assert get_video_temporal_patch_size(config) == expected


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2", 3, 4])
def test_video_temporal_patch_size_rejects_invalid(value):
    # Megatron-Bridge check_video_temporal_compression accepts only 1 and 2.
    with pytest.raises(ValueError):
        get_video_temporal_patch_size(SimpleNamespace(video_temporal_patch_size=value))


@pytest.mark.parametrize(
    ("value", "separate", "expected"),
    [(2, True, 2), (2, None, 2), (1, False, 1), (2, False, None), (2, 0, None)],
)
def test_video_temporal_patch_size_needs_separate_video_embedder(
    value, separate, expected
):
    config = SimpleNamespace(video_temporal_patch_size=value)
    if separate is not None:
        config.separate_video_embedder = separate
    if expected is None:
        with pytest.raises(ValueError, match="separate_video_embedder"):
            get_video_temporal_patch_size(config)
    else:
        assert get_video_temporal_patch_size(config) == expected


@pytest.mark.parametrize(
    ("num_decoded", "max_frames", "expected"),
    [
        (16, 16, 16),
        (15, 16, 14),  # rounds down: 16 frames do not exist
        (40, 15, 14),  # rounds down: the cap is 15
        (3, 16, 2),
        (2, 16, 2),
        (1, 16, 1),  # shorter than T: the caller pads it
        (10, 1, 2),  # never below T when T frames exist, as in training
    ],
)
def test_select_video_frame_count(num_decoded, max_frames, expected):
    assert select_video_frame_count(num_decoded, max_frames, 2) == expected


@pytest.mark.parametrize("max_frames", range(1, 20))
def test_profile_covers_every_processed_video(max_frames):
    """The profiling video has the most tubelets that a real video can get."""
    profile = profile_video_num_frames(10**9, 1, max_frames, 2) // 2
    real = [-(-select_video_frame_count(n, max_frames, 2) // 2) for n in range(1, 64)]
    assert max(real) == profile


@pytest.mark.parametrize(
    ("items", "temporal_patch_size", "expected"),
    [
        ([1], 2, [1, 1]),
        ([1, 2], 2, [1, 2]),
        ([1, 2, 3], 2, [1, 2, 3, 3]),
        ([1, 2, 3], 1, [1, 2, 3]),
        ([1, 2, 3, 4], 3, [1, 2, 3, 4, 4, 4]),
    ],
)
def test_pad_to_temporal_multiple_repeats_last(items, temporal_patch_size, expected):
    assert pad_to_temporal_multiple(items, temporal_patch_size) == expected


def test_pad_to_temporal_multiple_rejects_empty():
    with pytest.raises(ValueError):
        pad_to_temporal_multiple([], 2)


def test_group_frames_into_tubelets_is_frame_major_and_pads():
    frames = [torch.full((3, 28, 56), float(i)) for i in range(3)]
    for frame_index, frame in enumerate(frames):
        frame[1] += 10 * frame_index + 0.5
    tubelets = group_frames_into_tubelets(frames, 2)
    assert [tuple(t.shape) for t in tubelets] == [(6, 28, 56), (6, 28, 56)]
    torch.testing.assert_close(tubelets[0][:3], frames[0], rtol=0, atol=0)
    torch.testing.assert_close(tubelets[0][3:], frames[1], rtol=0, atol=0)
    torch.testing.assert_close(tubelets[1][:3], frames[2], rtol=0, atol=0)
    # The odd last frame is repeated, as in the training encoder.
    torch.testing.assert_close(tubelets[1][3:], frames[2], rtol=0, atol=0)


def test_group_frames_into_tubelets_t1_is_identity():
    frames = [torch.randn(3, 28, 28) for _ in range(3)]
    tubelets = group_frames_into_tubelets(frames, 1)
    assert len(tubelets) == 3
    for tubelet, frame in zip(tubelets, frames):
        assert torch.equal(tubelet, frame)


def test_group_frames_into_tubelets_rejects_mixed_sizes():
    with pytest.raises(ValueError):
        group_frames_into_tubelets([torch.zeros(3, 28, 28), torch.zeros(3, 28, 56)], 2)


def test_video_conv_lazy_init_matches_image_conv_on_still_tubelet():
    """cat([W / T] * T) on a tubelet of T equal frames equals the image conv.

    This checks that the frame-major channel stacking matches the training
    lazy-init formula (Megatron-Bridge video_patch_weight_from_image).
    """
    torch.manual_seed(0)
    image_conv = nn.Conv2d(3, 8, kernel_size=14, stride=14, bias=False)
    video_conv = nn.Conv2d(6, 8, kernel_size=14, stride=14, bias=False)
    with torch.no_grad():
        video_conv.weight.copy_(torch.cat([image_conv.weight / 2] * 2, dim=1))
    frame = torch.randn(3, 28, 42)
    [tubelet] = group_frames_into_tubelets([frame, frame], 2)
    torch.testing.assert_close(
        video_conv(tubelet[None]), image_conv(frame[None]), rtol=1e-5, atol=1e-5
    )
    # Frame order: zero the second frame's weights; only frame 0 contributes.
    other = torch.randn(3, 28, 42)
    with torch.no_grad():
        video_conv.weight.zero_()
        video_conv.weight[:, :3] = image_conv.weight
    [tubelet] = group_frames_into_tubelets([frame, other], 2)
    torch.testing.assert_close(
        video_conv(tubelet[None]), image_conv(frame[None]), rtol=1e-5, atol=1e-5
    )


def test_video_frame_timestamps_use_source_indices_and_fps():
    metadata = {"fps": 2.0, "frames_indices": [0, 10, 20, 30]}
    assert video_frame_timestamps([0, 2, 3], metadata) == [0.0, 10.0, 15.0]
    assert video_frame_timestamps([0, 1], {"fps": 4}) == [0.0, 0.25]
    assert video_frame_timestamps([0], None) is None
    assert video_frame_timestamps([0], {"fps": 0}) is None
    assert video_frame_timestamps([0, 4], metadata) is None


@pytest.mark.parametrize(
    ("seq_len", "tokens_per_tubelet", "max_frames", "temporal", "expected"),
    [
        (10_000, 1000, 16, 2, 16),
        (10_000, 1000, 64, 2, 20),
        (999, 1000, 16, 2, 2),
        (10_000, 1000, 15, 2, 14),
        (10_000, 1000, 1, 2, 2),
        (3_000, 1000, 16, 1, 3),
    ],
)
def test_profile_video_num_frames(
    seq_len, tokens_per_tubelet, max_frames, temporal, expected
):
    actual = profile_video_num_frames(seq_len, tokens_per_tubelet, max_frames, temporal)
    assert actual == expected
    assert actual % temporal == 0
    assert actual // temporal * tokens_per_tubelet <= max(seq_len, tokens_per_tubelet)


def test_video_prompt_token_ids_splices_tubelets():
    vocab = {"A": 7}

    def encode(text):
        return [vocab["A"]] * len(text.split())

    tubelets = [[1, 1, 3], [1, 2, 1, 3]]
    ids = video_prompt_token_ids(encode, [0.0, 0.5, 1.0, 1.5], 2, tubelets)
    assert ids.count(1) == 4
    assert ids.count(3) == 2
    text = video_prompt_text([0.0, 0.5, 1.0, 1.5], 2, "")
    head, middle, tail = text.split("")
    n_head, n_middle = len(head.split()), len(middle.split())
    assert ids[:n_head] == [7] * n_head
    assert ids[n_head : n_head + 3] == tubelets[0]
    assert ids[n_head + 3 : n_head + 3 + n_middle] == [7] * n_middle
    assert ids[n_head + 3 + n_middle : n_head + 7 + n_middle] == tubelets[1]
    assert tail == "\n"
    with pytest.raises(ValueError):
        video_prompt_token_ids(encode, [0.0, 0.5, 1.0, 1.5], 2, tubelets[:1])


@pytest.mark.parametrize(
    "model_cls",
    [Nemotron4ForConditionalGeneration, Nemotron4ForCausalLM, Nemotron4MTP],
)
def test_video_patch_conv_weight_mapping(model_cls):
    name = model_cls.hf_to_vllm_mapper._map_name("model.video_patch_conv.weight")
    if model_cls is Nemotron4ForConditionalGeneration:
        assert name == "video_patch_conv.weight"
    else:
        # Text-only and MTP models skip the vision weights.
        assert name is None
    # The image conv mapping is unchanged.
    assert (
        Nemotron4ForConditionalGeneration.hf_to_vllm_mapper._map_name(
            "model.vision_tower.patch_conv.weight"
        )
        == "vision_tower.patch_conv.weight"
    )


class _FakeTower(nn.Module):
    """Runs only ``self.patch_conv`` and returns one row per 28x28 cell."""

    def __init__(self):
        super().__init__()
        self.patch_conv = nn.Conv2d(3, 4, kernel_size=28, stride=28, bias=False)

    def forward(self, images):
        return tuple(
            self.patch_conv(image[None]).flatten(2).permute(0, 2, 1)[0]
            for image in images
        )


def _fake_vl_model(temporal_patch_size):
    model = Nemotron4ForConditionalGeneration.__new__(Nemotron4ForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=14), spatial_merge_size=2
    )
    model.video_temporal_patch_size = temporal_patch_size
    model.vision_tower = _FakeTower()
    model.multi_modal_projector = lambda features, sizes: features
    if temporal_patch_size > 1:
        model.video_patch_conv = nn.Conv2d(
            3 * temporal_patch_size, 4, kernel_size=28, stride=28, bias=False
        )
    return model


@torch.no_grad()
def test_embed_videos_use_video_conv_per_tubelet():
    torch.manual_seed(0)
    model = _fake_vl_model(2)
    image_conv = model.vision_tower.patch_conv
    frames = [torch.randn(3, 56, 84) for _ in range(3)]
    image = torch.randn(3, 28, 28)
    [image_embeds, video_embeds] = model.embed_multimodal(
        pixel_values=[image], pixel_values_videos=[frames]
    )
    assert model.vision_tower.patch_conv is image_conv
    torch.testing.assert_close(
        image_embeds, image_conv(image[None]).flatten(2).permute(0, 2, 1)[0]
    )
    # Three frames pad to two tubelets of 2 x 3 = 6 cells each.
    assert video_embeds.shape == (12, 4)
    expected = torch.cat(
        [
            model.video_patch_conv(torch.cat(pair)[None]).flatten(2).permute(0, 2, 1)[0]
            for pair in ((frames[0], frames[1]), (frames[2], frames[2]))
        ]
    )
    torch.testing.assert_close(video_embeds, expected)


@torch.no_grad()
def test_embed_videos_t1_uses_image_conv_per_frame():
    model = _fake_vl_model(1)
    assert not hasattr(model, "video_patch_conv")
    frames = [torch.randn(3, 28, 56) for _ in range(3)]
    [video_embeds] = model.embed_multimodal(pixel_values_videos=[frames])
    expected = torch.cat(
        [
            model.vision_tower.patch_conv(f[None]).flatten(2).permute(0, 2, 1)[0]
            for f in frames
        ]
    )
    torch.testing.assert_close(video_embeds, expected)


def test_patch_conv_is_restored_after_error():
    model = _fake_vl_model(2)
    image_conv = model.vision_tower.patch_conv

    def boom(images):
        raise RuntimeError("boom")

    model.vision_tower.forward = boom
    with pytest.raises(RuntimeError):
        model._vision_tower_with_patch_conv([], model.video_patch_conv)
    assert model.vision_tower.patch_conv is image_conv


@pytest.fixture
def processor():
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(
            WordLevel(
                {
                    "<unk>": 0,
                    "<img>": 1,
                    "<image_break>": 2,
                    "</img>": 3,
                    "<video>": 4,
                },
                unk_token="<unk>",
            )
        ),
        unk_token="<unk>",
        additional_special_tokens=["<img>", "<image_break>", "</img>", "<video>"],
    )
    return Nemotron4Processor(
        Nemotron4ImageProcessor(),
        tokenizer,
        patch_size=14,
        spatial_merge_size=2,
        image_token="<img>",
        image_break_token="<image_break>",
        image_end_token="</img>",
    )


def _mm_processor(
    tmp_path,
    processor,
    temporal_patch_size,
    num_frames=None,
    image_token_id=1,
    video_kwargs=None,
):
    processor.tokenizer.save_pretrained(tmp_path)
    # 16-patch video frames: the 56 x 56 test frames keep their size, a 2 x 2
    # merged grid (the NM4 default of 1024 patches is tested in
    # test_nemotron4_video_geometry.py).
    extra = {"video_target_num_patches": 16}
    if temporal_patch_size is not None:
        extra["video_temporal_patch_size"] = temporal_patch_size
    config = Nemotron4Config(
        text_config={
            "layer_types": ["mlp"],
            "hidden_size": 8,
            "vocab_size": max(5, len(processor.tokenizer)),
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
        image_token_id=image_token_id,
        spatial_merge_size=2,
        architectures=["Nemotron4ForConditionalGeneration"],
        **extra,
    )
    config.save_pretrained(tmp_path)
    video_io_kwargs = dict(video_kwargs or {})
    if num_frames is not None:
        video_io_kwargs["num_frames"] = num_frames
    model_config = ModelConfig(
        str(tmp_path),
        max_model_len=4096,
        limit_mm_per_prompt={"image": 64, "video": 1},
        media_io_kwargs={"video": video_io_kwargs} if video_io_kwargs else None,
    )
    assert get_video_temporal_patch_size(model_config.hf_config) == (
        temporal_patch_size or 1
    )
    return MULTIMODAL_REGISTRY.create_processor(model_config)


def _video(num_frames):
    return np.stack(
        [
            np.full((56, 56, 3), (255 - i, 0, i), dtype=np.uint8)
            for i in range(num_frames)
        ]
    )


def _metadata(num_frames):
    return {
        "fps": 2.0,
        "frames_indices": list(range(0, 3 * num_frames, 3)),
        "total_num_frames": 3 * num_frames,
    }


@pytest.mark.parametrize(
    ("num_frames", "positions"),
    [(4, [0, 1, 2, 3]), (5, [0, 1, 2, 4]), (7, [0, 1, 2, 3, 4, 6]), (1, [0, 0])],
)
def test_t2_processor_emits_one_block_per_tubelet(
    tmp_path, processor, num_frames, positions
):
    mm_processor = _mm_processor(tmp_path, processor, 2)
    frames = _video(num_frames)
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data(
            {"video": [(frames, _metadata(num_frames))]}
        ),
    )
    item = result["mm_kwargs"]["video"][0]
    pixels = item["pixel_values_videos"].data
    timestamps = item["video_timestamps"].data.tolist()
    # An odd count keeps an even number of distinct frames, as in training;
    # only a one-frame video is padded with its last frame.
    assert len(pixels) == len(positions)
    assert timestamps == [1.5 * position for position in positions]
    for index, position in enumerate(positions):
        reference = pixels[positions.index(position)]
        assert torch.equal(pixels[index], reference)
        for other in range(len(positions)):
            if positions[other] != position:
                assert not torch.equal(pixels[index], pixels[other])
    tubelets = len(positions) // 2
    # 56x56 frames: a 2x2 merged grid, so 4 embeddings per tubelet.
    placeholder = result["mm_placeholders"]["video"][0]
    assert placeholder.is_embed.sum().item() == 4 * tubelets
    tokens = result["prompt_token_ids"]
    assert tokens.count(1) == 4 * tubelets
    assert tokens.count(3) == tubelets  # one </img> per tubelet
    assert tokens.count(2) == tubelets  # one <image_break> per 2-row grid


def test_t2_processor_without_metadata_uses_frame_positions(tmp_path, processor):
    mm_processor = _mm_processor(tmp_path, processor, 2)
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [_video(3)]}),
    )
    item = result["mm_kwargs"]["video"][0]
    assert item["video_timestamps"].data.tolist() == [0.0, 2.0]


@pytest.mark.parametrize("temporal_patch_size", [None, 2])
def test_processor_cache_keeps_video_timestamps(
    tmp_path, processor, temporal_patch_size
):
    """A served request goes through the processor cache (on by default).

    The cache rebuilds the items that miss it from their frames only; the
    loader metadata must survive, or a T = 2 prompt falls back to "frame i at
    i seconds". The first call misses the cache and the second one hits it.
    Both must give the prompt of the processor without a cache.
    """
    from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache

    mm_processor = _mm_processor(tmp_path, processor, temporal_patch_size)
    cache = MultiModalProcessorOnlyCache(mm_processor.info.ctx.model_config)
    frames = _video(4)

    def run(cache):
        return mm_processor(
            "<video>",
            mm_items=mm_processor.info.parse_mm_data(
                {"video": [(frames, _metadata(4))]}
            ),
            cache=cache,
        )

    reference = run(None)
    for _ in range(2):
        result = run(cache)
        assert result["prompt_token_ids"] == reference["prompt_token_ids"]
        item = result["mm_kwargs"]["video"][0]
        if temporal_patch_size == 2:
            # _metadata(4): fps 2, source frames 0, 3, 6, 9.
            assert item["video_timestamps"].data.tolist() == [0.0, 1.5, 3.0, 4.5]
        else:
            assert "video_timestamps" not in item


def test_t2_cache_key_includes_video_metadata(tmp_path, processor):
    """Same raw frames with a different fps must not share cached timestamps."""
    mm_processor = _mm_processor(tmp_path, processor, 2)
    frames = _video(4)
    hashes = []
    for fps in (2.0, 4.0):
        metadata = dict(_metadata(4), fps=fps)
        items = mm_processor.info.parse_mm_data({"video": [(frames, metadata)]})
        [key] = items["video"].get_all_items_for_hash()
        hashes.append(MultiModalHasher.hash_kwargs("sha256", video=key))
    assert hashes[0] != hashes[1]
    # Without metadata the key is the frames alone, as before.
    items = mm_processor.info.parse_mm_data({"video": [frames]})
    [key] = items["video"].get_all_items_for_hash()
    assert key is frames or np.array_equal(key, frames)


def test_t1_cache_key_is_unchanged(tmp_path, processor):
    mm_processor = _mm_processor(tmp_path, processor, None)
    frames = _video(4)
    items = mm_processor.info.parse_mm_data({"video": [(frames, _metadata(4))]})
    assert type(items["video"]) is VideoProcessorItems
    [key] = items["video"].get_all_items_for_hash()
    assert not isinstance(key, tuple)


@pytest.mark.parametrize("temporal_patch_size", [None, 1])
def test_t1_processor_has_no_timestamps_and_frame_blocks(
    tmp_path, processor, temporal_patch_size
):
    mm_processor = _mm_processor(tmp_path, processor, temporal_patch_size)
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [_video(5)]}),
    )
    item = result["mm_kwargs"]["video"][0]
    assert "video_timestamps" not in item
    assert len(item["pixel_values_videos"].data) == 5
    tokens = result["prompt_token_ids"]
    assert tokens.count(1) == 4 * 5
    assert tokens.count(3) == 5


@pytest.mark.parametrize("temporal_patch_size", [1, 2])
def test_dummy_video_fits_the_profile(tmp_path, processor, temporal_patch_size):
    mm_processor = _mm_processor(tmp_path, processor, temporal_patch_size, 7)
    builder = Nemotron4DummyInputsBuilder(mm_processor.info)
    # 56 x 56 frames (16 patches): 6 tokens per frame grid; the frame cap (7)
    # binds.
    data = builder.get_dummy_mm_data(100_000, {"video": 1}, {})
    [video] = data["video"]
    if temporal_patch_size == 1:
        assert len(video) == 7
    else:
        assert len(video) == 6
        # A real video with more frames than the cap keeps 6 frames too, so
        # it fits the encoder cache sized from this profile.
        result = mm_processor(
            "<video>",
            mm_items=mm_processor.info.parse_mm_data({"video": [_video(9)]}),
        )
        pixels = result["mm_kwargs"]["video"][0]["pixel_values_videos"].data
        assert len(pixels) == 6


def _training_video_token_ids(tokenizer, timestamps, height, width):
    """Training token IDs of a T = 2 video prompt (see the test below)."""
    image_id = tokenizer.convert_tokens_to_ids("<img>")
    break_id = tokenizer.convert_tokens_to_ids("<image_break>")
    if TRAINING_VIDEO_PROMPT is not None:
        text = TRAINING_VIDEO_PROMPT(timestamps, 2)
    else:
        text = _training_video_prompt_copy(timestamps, 2)
    text = text.replace(f"<img>{TRAINING_MM_MARKER}", TRAINING_MM_MARKER)
    row_width, rows = width // 28, height // 28
    visual = ([image_id] * row_width + [break_id]) * rows
    visual = visual[:-1]
    expected: list[int] = []
    segments = text.split(TRAINING_MM_MARKER)
    for index, segment in enumerate(segments):
        if segment:
            expected.extend(tokenizer.encode(segment, add_special_tokens=False))
        if index < len(segments) - 1:
            expected.extend(visual)
    return expected


def _eval_processor():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(EVAL_TOKENIZER)
    return Nemotron4Processor(
        Nemotron4ImageProcessor(),
        tokenizer,
        patch_size=14,
        spatial_merge_size=2,
        image_token="<img>",
        image_break_token="<image_break>",
        image_end_token="</img>",
    )


@pytest.mark.skipif(
    not os.path.isdir(EVAL_TOKENIZER), reason="eval tokenizer not available"
)
@pytest.mark.parametrize(
    ("timestamps", "size"),
    [
        ([0.25, 0.75, 1.25, 1.75], (56, 84)),
        ([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], (112, 56)),
        ([12.345, 13.0], (28, 28)),
    ],
)
def test_t2_prompt_token_ids_match_training(timestamps, size):
    """Token IDs of the vLLM replacement equal the training token IDs.

    Training (nemotron4_tokenization._processor_template_tokens_and_mask and
    nemotron4_visual._expand_visual_placeholders): drop "<img>" before each
    marker, encode the text between markers, put one image token at each
    marker, then expand it to rows of image tokens joined by <image_break>.
    """
    processor = _eval_processor()
    tokenizer = processor.tokenizer
    height, width = size
    expected = _training_video_token_ids(tokenizer, timestamps, height, width)

    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False)

    tubelet = encode(
        processor.replace_image_token({"image_sizes": [(height, width)]}, 0)
    )
    actual = video_prompt_token_ids(
        encode, timestamps, 2, [tubelet] * (len(timestamps) // 2)
    )
    assert actual == expected


@pytest.mark.skipif(
    not os.path.isdir(EVAL_TOKENIZER), reason="eval tokenizer not available"
)
@pytest.mark.parametrize(
    ("num_frames", "positions"), [(4, [0, 1, 2, 3]), (5, [0, 1, 2, 4])]
)
def test_t2_processor_prompt_matches_training(tmp_path, num_frames, positions):
    """The token IDs that the real processor sends equal the training IDs.

    This runs the full processor (frame selection, timestamps, prompt update)
    with the eval tokenizer. An odd decoded count keeps an even number of
    frames, so the text is the training text of those frames' times.
    """
    processor = _eval_processor()
    tokenizer = processor.tokenizer
    mm_processor = _mm_processor(
        tmp_path,
        processor,
        2,
        image_token_id=tokenizer.convert_tokens_to_ids("<img>"),
    )
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data(
            {"video": [(_video(num_frames), _metadata(num_frames))]}
        ),
    )
    timestamps = [1.5 * position for position in positions]
    expected = _training_video_token_ids(tokenizer, timestamps, 56, 56)
    tokens = result["prompt_token_ids"]
    starts = [
        i
        for i in range(len(tokens) - len(expected) + 1)
        if tokens[i : i + len(expected)] == expected
    ]
    assert len(starts) == 1
    # Nothing else in the prompt but the special tokens the tokenizer adds.
    special = len(tokenizer.encode("<video>")) - len(
        tokenizer.encode("<video>", add_special_tokens=False)
    )
    assert len(tokens) - len(expected) == special


# --- Frame sampling with the training rule (nemotron4_t2 video loader) ------

# (source frames S, source fps F, max_frames). D = S / F. Covers: fewer than
# min_frames frames, D < 1 s (negative times), the min of 8 frames, an odd
# 2 * D rounded up, 29.97 fps, the 64 cap and a 128 cap.
SAMPLING_CASES = [
    (90, 30.0, 64),
    (135, 30.0, 64),
    (300, 29.97, 64),
    (1800, 30.0, 64),
    (9000, 30.0, 64),
    (9000, 30.0, 128),
    (45, 30.0, 64),
    (1, 30.0, 64),  # decode tests skip it: see _loader_video
    (7, 30.0, 64),
    (25, 10.0, 64),
    (17, 2.0, 64),
]


def test_training_video_frame_times_fixed():
    # D = 3 s: N = max(int(2 * 3), 8) = 8, times (3 - 1) / 8 * (i + 0.5).
    indices, times = training_video_frame_times(90, 30.0)
    assert times == [0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875]
    assert indices == [3, 11, 18, 26, 33, 41, 48, 56]
    # D = 4.5 s: int(9) = 9 is rounded up to 10 (the source and cap allow it).
    indices, times = training_video_frame_times(135, 30.0)
    assert len(times) == 10
    # One frame: N = 1 rounds to T = 2; (D - 1) < 0 gives negative times, as in
    # training, and the frame index is clamped to 0.
    indices, times = training_video_frame_times(1, 30.0)
    assert [f"{t:.2f}" for t in times] == ["-0.24", "-0.72"]
    assert indices == [0, 0]
    # The cap: a long video gets max_frames frames.
    assert len(training_video_frame_times(9000, 30.0)[1]) == 64
    assert len(training_video_frame_times(9000, 30.0, max_frames=128)[1]) == 128


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_training_video_frame_times_needs_fps(bad):
    with pytest.raises(ValueError, match="fps"):
        training_video_frame_times(10, bad)


@pytest.mark.skipif(
    TRAINING_SELECT_VIDEO_FRAMES is None, reason="NM4_NEMO_RL_ROOT is not set"
)
@pytest.mark.parametrize(("num_source_frames", "fps", "max_frames"), SAMPLING_CASES)
def test_training_video_frame_times_match_training(num_source_frames, fps, max_frames):
    """Same times as the real training selection with duration S / F."""
    expected = TRAINING_SELECT_VIDEO_FRAMES(
        num_source_frames / fps, num_source_frames, max_frames
    )
    indices, times = training_video_frame_times(
        num_source_frames, fps, max_frames=max_frames
    )
    assert times == expected
    assert [f"{t:.2f}" for t in times] == [f"{t:.2f}" for t in expected]
    assert indices == [
        min(max(math.floor(t * fps), 0), num_source_frames - 1) for t in expected
    ]
    assert len(times) % 2 == 0


_BIT_BLOCK = 14  # 56x56 frames: a 4x4 grid of 14x14 blocks, one bit each.


def _bit_frame(index):
    """A 56x56 frame whose 16 black or white blocks spell ``index``."""
    frame = np.zeros((56, 56, 3), dtype=np.uint8)
    for bit in range(16):
        if index >> bit & 1:
            row, col = divmod(bit, 4)
            frame[
                row * _BIT_BLOCK : (row + 1) * _BIT_BLOCK,
                col * _BIT_BLOCK : (col + 1) * _BIT_BLOCK,
            ] = 255
    return frame


def _frame_id(frame):
    """Read back the index of a decoded ``_bit_frame`` (block centres only)."""
    frame = np.asarray(frame)
    index = 0
    for bit in range(16):
        row, col = divmod(bit, 4)
        block = frame[
            row * _BIT_BLOCK + 4 : (row + 1) * _BIT_BLOCK - 4,
            col * _BIT_BLOCK + 4 : (col + 1) * _BIT_BLOCK - 4,
        ]
        if block.mean() > 127:
            index |= 1 << bit
    return index


def _bit_video_bytes(tmp_path, num_frames, fps):
    """A video in which frame k shows k, so a decoded frame names its source.

    Motion JPEG in AVI: every frame is a key frame, so a one-frame video
    decodes too (an mp4v one-frame mp4 decodes to no frame in OpenCV).
    """
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / f"bits_{num_frames}_{fps}.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (56, 56))
    if not writer.isOpened():
        pytest.skip("OpenCV has no MJPG encoder")
    for index in range(num_frames):
        writer.write(_bit_frame(index))
    writer.release()
    return path.read_bytes()


@pytest.mark.parametrize(("num_source_frames", "fps", "max_frames"), SAMPLING_CASES)
def test_nemotron4_loader_decodes_the_training_frames(
    tmp_path, num_source_frames, fps, max_frames
):
    """The loader decodes the training frames and keeps the training labels.

    Each decoded frame carries its source index in its pixels. The processor
    selection maps every label to the frame ``floor(t * F)``, and the labels
    are the real training times when ``NM4_NEMO_RL_ROOT`` is set.
    """
    if num_source_frames == 1:
        pytest.skip("OpenCV decodes no frame from a one-frame test video")
    data = _bit_video_bytes(tmp_path, num_source_frames, fps)
    frames, metadata = Nemotron4VideoBackend.load_bytes(
        data, num_frames=32, fps=2, max_frames=max_frames
    )
    assert metadata["total_num_frames"] == num_source_frames
    source_fps = metadata["fps"]
    assert source_fps == pytest.approx(fps, rel=1e-3)
    indices, times = training_video_frame_times(
        num_source_frames, source_fps, max_frames=max_frames
    )
    if TRAINING_SELECT_VIDEO_FRAMES is not None:
        assert times == TRAINING_SELECT_VIDEO_FRAMES(
            num_source_frames / source_fps, num_source_frames, max_frames
        )
    assert metadata["frame_timestamps"] == times
    assert metadata["frame_source_indices"] == indices
    assert metadata["frame_temporal_patch_size"] == 2
    # Only the unique frames are decoded, in order.
    assert metadata["frames_indices"] == sorted(set(indices))
    assert [_frame_id(frame) for frame in frames] == metadata["frames_indices"]
    positions, labels = loader_frame_selection(metadata, len(frames), 2)
    assert [_frame_id(frames[p]) for p in positions] == indices
    assert labels == times


def test_nemotron4_loader_is_registered_for_media_io(tmp_path):
    """Importing the model module registers the loader; VideoMediaIO uses it.

    The frontend imports nemotron4_vl when it builds the multimodal processor
    (renderer init), before it loads any media.
    """
    assert (
        VIDEO_LOADER_REGISTRY.name2class[NEMOTRON4_VIDEO_LOADER_BACKEND]
        is Nemotron4VideoBackend
    )
    data = _bit_video_bytes(tmp_path, 300, 30.0)
    video_io = VideoMediaIO(
        ImageMediaIO(),
        num_frames=128,
        video_backend=NEMOTRON4_VIDEO_LOADER_BACKEND,
        fps=2,
        max_frames=64,
    )
    frames, metadata = video_io.load_bytes(data).media
    indices, times = training_video_frame_times(300, metadata["fps"])
    assert metadata["frame_timestamps"] == times
    assert metadata["video_backend"] == "opencv_nemotron4"
    assert len(frames) == len(set(indices)) == 20


def test_nemotron4_loader_rejects_unknown_options(tmp_path):
    data = _bit_video_bytes(tmp_path, 30, 30.0)
    with pytest.raises(TypeError, match="max_frame"):
        Nemotron4VideoBackend.load_bytes(data, max_frame=8)


def test_loader_frame_selection_without_loader_metadata():
    assert loader_frame_selection(None, 4, 2) is None
    assert loader_frame_selection(_metadata(4), 4, 2) is None


def test_loader_frame_selection_maps_missing_frames_to_previous():
    metadata = {
        "fps": 30.0,
        "frames_indices": [3, 11, 26],  # 18 failed to decode
        "frame_source_indices": [3, 11, 18, 26],
        "frame_timestamps": [0.125, 0.375, 0.625, 0.875],
        "frame_temporal_patch_size": 2,
    }
    positions, labels = loader_frame_selection(metadata, 3, 2)
    assert positions == [0, 1, 1, 2]
    assert labels == [0.125, 0.375, 0.625, 0.875]


def test_loader_frame_selection_checks_temporal_patch_size():
    metadata = {
        "fps": 30.0,
        "frames_indices": [3, 11],
        "frame_source_indices": [3, 11],
        "frame_timestamps": [0.125, 0.375],
        "frame_temporal_patch_size": 1,
    }
    with pytest.raises(ValueError, match="temporal_patch_size"):
        loader_frame_selection(metadata, 2, 2)


def _loader_video(tmp_path, num_source_frames, fps, **kwargs):
    """Frames and metadata of the nemotron4_t2 loader for a bit video.

    OpenCV (with the stock loader too) decodes no frame from a one-frame
    test file, so a one-frame video gets the metadata that the loader would
    write for it instead.
    """
    if num_source_frames == 1:
        indices, times = training_video_frame_times(1, fps, **kwargs)
        metadata = {
            "total_num_frames": 1,
            "fps": fps,
            "duration": 1 / fps,
            "video_backend": "opencv_nemotron4",
            "frames_indices": [0],
            "do_sample_frames": True,
            "frame_timestamps": times,
            "frame_source_indices": indices,
            "frame_temporal_patch_size": 2,
        }
        return np.stack([_bit_frame(0)]), metadata
    data = _bit_video_bytes(tmp_path, num_source_frames, fps)
    return Nemotron4VideoBackend.load_bytes(data, num_frames=32, fps=2, **kwargs)


@pytest.mark.parametrize(("num_source_frames", "expected"), [(90, 8), (1, 2)])
def test_t2_processor_uses_loader_frames_and_labels(
    tmp_path, processor, num_source_frames, expected
):
    """With loader labels the processor skips its own count and linspace.

    The processor does not sample the loader frames again (the loader
    already capped the count); it only checks them against the frame cap of
    the config (num_frames=8). A one-frame video gets the two training labels
    (both negative) for its padded tubelet.
    """
    frames, metadata = _loader_video(tmp_path, num_source_frames, 30.0)
    mm_processor = _mm_processor(tmp_path, processor, 2, num_frames=8)
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
    )
    item = result["mm_kwargs"]["video"][0]
    assert len(item["pixel_values_videos"].data) == expected
    assert item["video_timestamps"].data.tolist() == metadata["frame_timestamps"]
    assert result["prompt_token_ids"].count(3) == expected // 2


def test_processor_cache_keeps_loader_labels(tmp_path, processor):
    """A cache miss and a cache hit keep the loader frames and labels."""
    from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache

    frames, metadata = _loader_video(tmp_path, 300, 30.0)
    # The engine opts in to the loader, so the frame cap is the loader one
    # (64), not the stock 16 frames (20 loader frames would exceed it).
    mm_processor = _mm_processor(
        tmp_path,
        processor,
        2,
        video_kwargs={"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND},
    )
    cache = MultiModalProcessorOnlyCache(mm_processor.info.ctx.model_config)

    def run(cache):
        return mm_processor(
            "<video>",
            mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
            cache=cache,
        )

    reference = run(None)
    reference_pixels = reference["mm_kwargs"]["video"][0]["pixel_values_videos"].data
    assert len(reference_pixels) == 20
    for _ in range(2):
        result = run(cache)
        assert result["prompt_token_ids"] == reference["prompt_token_ids"]
        item = result["mm_kwargs"]["video"][0]
        assert item["video_timestamps"].data.tolist() == metadata["frame_timestamps"]
        pixels = item["pixel_values_videos"].data
        assert all(torch.equal(a, b) for a, b in zip(pixels, reference_pixels))


@pytest.mark.parametrize(
    ("temporal_patch_size", "video_kwargs", "expected"),
    [
        (2, {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND}, 64),
        (2, {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "max_frames": 32}, 32),
        (
            2,
            {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "num_frames": 128},
            64,
        ),
        (2, {"num_frames": 7}, 7),
        (None, {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND}, 16),
        (None, {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "num_frames": 7}, 7),
    ],
)
def test_max_video_frames_follows_the_loader_cap(
    tmp_path, processor, temporal_patch_size, video_kwargs, expected
):
    """At T > 1 the profile uses the loader cap; T = 1 keeps num_frames."""
    mm_processor = _mm_processor(
        tmp_path, processor, temporal_patch_size, video_kwargs=video_kwargs
    )
    assert mm_processor.info.get_max_video_frames() == expected


@pytest.mark.skipif(
    not os.path.isdir(EVAL_TOKENIZER), reason="eval tokenizer not available"
)
@pytest.mark.parametrize(
    ("num_source_frames", "fps"), [(90, 30.0), (135, 30.0), (300, 29.97), (1, 30.0)]
)
def test_t2_loader_prompt_matches_training(tmp_path, num_source_frames, fps):
    """Loader + processor token IDs equal the training token IDs.

    The training labels come from the real training selection (with
    ``NM4_NEMO_RL_ROOT``) for duration S / F, and the training prompt and
    token splice of ``_training_video_token_ids``.
    """
    frames, metadata = _loader_video(tmp_path, num_source_frames, fps)
    if TRAINING_SELECT_VIDEO_FRAMES is not None:
        timestamps = TRAINING_SELECT_VIDEO_FRAMES(
            num_source_frames / metadata["fps"], num_source_frames
        )
    else:
        _, timestamps = training_video_frame_times(num_source_frames, metadata["fps"])
    processor = _eval_processor()
    tokenizer = processor.tokenizer
    mm_processor = _mm_processor(
        tmp_path,
        processor,
        2,
        image_token_id=tokenizer.convert_tokens_to_ids("<img>"),
        video_kwargs={"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND},
    )
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
    )
    expected = _training_video_token_ids(tokenizer, timestamps, 56, 56)
    tokens = result["prompt_token_ids"]
    starts = [
        i
        for i in range(len(tokens) - len(expected) + 1)
        if tokens[i : i + len(expected)] == expected
    ]
    assert len(starts) == 1
    special = len(tokenizer.encode("<video>")) - len(
        tokenizer.encode("<video>", add_special_tokens=False)
    )
    assert len(tokens) - len(expected) == special


# Frame cap regression cases, shared with the NeMo RL and HF samplers:
# (source frames S, source fps F, max_frames, expected frame count N), T = 2,
# min_frames = 8, sampling fps 2. The cap counts the frames after the T
# padding: N is a multiple of T and at most max_frames // T * T. Rows with
# max_frames >= min_frames and an even max_frames are the settings that
# training accepts; the others check the short-video branch (S < min_frames),
# odd caps and caps below min_frames.
FRAME_CAP_CASES = [
    (7, 30.0, 4, 4),  # the reported case: was 6
    (7, 30.0, 5, 4),  # odd cap: was 6
    (7, 30.0, 6, 6),
    (7, 30.0, 7, 6),
    (7, 30.0, 64, 6),  # default cap: unchanged
    (6, 30.0, 4, 4),  # was 6
    (5, 30.0, 4, 4),
    (4, 30.0, 4, 4),
    (3, 30.0, 4, 2),
    (2, 30.0, 2, 2),
    (1, 30.0, 2, 2),  # one frame: one tubelet, the index repeats
    (1, 30.0, 64, 2),
    (7, 30.0, 2, 2),  # was 6
    (7, 30.0, 3, 2),  # was 6
    (9, 30.0, 4, 4),  # S >= min_frames: the cap already applied
    (90, 30.0, 5, 4),
    (90, 30.0, 64, 8),
    (135, 30.0, 64, 10),  # rounded up
    (17, 2.0, 64, 16),  # fps-limited, odd, rounded down
    (15, 2.0, 7, 6),  # fps-limited, odd cap
    (6, 2.0, 4, 4),  # was 6
    (300, 29.97, 64, 20),
    (1800, 30.0, 64, 64),
    (9000, 30.0, 64, 64),
    (9000, 30.0, 63, 62),
    (9000, 30.0, 128, 128),
]
TRAINING_VALID_FRAME_CAP_CASES = [
    case for case in FRAME_CAP_CASES if case[2] >= 8 and case[2] % 2 == 0
]


@pytest.mark.parametrize(
    ("num_source_frames", "fps", "max_frames", "expected"), FRAME_CAP_CASES
)
def test_training_video_frame_times_respects_the_cap(
    num_source_frames, fps, max_frames, expected
):
    indices, times = training_video_frame_times(
        num_source_frames, fps, max_frames=max_frames
    )
    assert len(times) == len(indices) == expected
    assert expected % 2 == 0 and 2 <= expected <= max_frames // 2 * 2
    assert all(0 <= index < num_source_frames for index in indices)


def test_training_video_frame_times_cap_sweep():
    """Every count fits the cap and the profiling video.

    Capping the short-video branch is the same as lowering min_frames to
    max_frames, so both give the same frames and labels.
    """
    for max_frames in range(2, 21):
        profile_tubelets = profile_video_num_frames(10**9, 1, max_frames, 2) // 2
        for fps in (30.0, 2.0, 0.5):
            for num_source_frames in range(1, 81):
                indices, times = training_video_frame_times(
                    num_source_frames, fps, max_frames=max_frames
                )
                case = (num_source_frames, fps, max_frames, len(times))
                assert len(times) % 2 == 0, case
                assert len(times) <= max_frames // 2 * 2, case
                assert len(times) // 2 <= profile_tubelets, case
                assert (indices, times) == training_video_frame_times(
                    num_source_frames,
                    fps,
                    max_frames=max_frames,
                    min_frames=min(8, max_frames),
                ), case


@pytest.mark.skipif(
    TRAINING_SELECT_VIDEO_FRAMES is None, reason="NM4_NEMO_RL_ROOT is not set"
)
@pytest.mark.parametrize(
    ("num_source_frames", "fps", "max_frames", "expected"),
    TRAINING_VALID_FRAME_CAP_CASES,
)
def test_frame_cap_cases_match_training(num_source_frames, fps, max_frames, expected):
    """For the settings that training accepts, training gives the same frames."""
    times = TRAINING_SELECT_VIDEO_FRAMES(
        num_source_frames / fps, num_source_frames, max_frames
    )
    assert len(times) == expected
    assert (
        training_video_frame_times(num_source_frames, fps, max_frames=max_frames)[1]
        == times
    )


@pytest.mark.parametrize(
    ("num_source_frames", "fps", "max_frames", "expected"),
    [case for case in FRAME_CAP_CASES if case[0] > 1 and case[0] <= 300],
)
def test_nemotron4_loader_respects_the_cap(
    tmp_path, num_source_frames, fps, max_frames, expected
):
    """The loader decodes at most max_frames // T * T frames (the cap)."""
    data = _bit_video_bytes(tmp_path, num_source_frames, fps)
    frames, metadata = Nemotron4VideoBackend.load_bytes(
        data, num_frames=32, fps=2, max_frames=max_frames
    )
    assert len(metadata["frame_timestamps"]) == expected
    assert len(frames) == len(set(metadata["frame_source_indices"])) <= expected
    positions, _ = loader_frame_selection(metadata, len(frames), 2)
    assert len(positions) == expected


def test_reported_case_fits_the_profile(tmp_path, processor):
    """7 frames with max_frames=4: 4 frames (2 tubelets), as the profile.

    Before the fix the loader kept 6 frames (3 tubelets) while the memory
    profile had 4 frames (2 tubelets).
    """
    video_kwargs = {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "max_frames": 4}
    mm_processor = _mm_processor(tmp_path, processor, 2, video_kwargs=video_kwargs)
    assert mm_processor.info.get_max_video_frames() == 4
    builder = Nemotron4DummyInputsBuilder(mm_processor.info)
    [dummy] = builder.get_dummy_mm_data(100_000, {"video": 1}, {})["video"]
    assert len(dummy) == 4
    frames, metadata = _loader_video(tmp_path, 7, 30.0, max_frames=4)
    assert len(metadata["frame_timestamps"]) == 4
    result = mm_processor(
        "<video>",
        mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
    )
    item = result["mm_kwargs"]["video"][0]
    assert len(item["pixel_values_videos"].data) == 4
    assert result["prompt_token_ids"].count(3) == 2  # one </img> per tubelet


def test_processor_rejects_loader_frames_over_the_cap(tmp_path, processor):
    """Loader frames sampled with a larger max_frames than the engine cap fail.

    For example a per-request media_io_kwargs max_frames above the
    engine-level one: the video would exceed the memory profile.
    """
    video_kwargs = {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "max_frames": 4}
    mm_processor = _mm_processor(tmp_path, processor, 2, video_kwargs=video_kwargs)
    frames, metadata = _loader_video(tmp_path, 90, 30.0, max_frames=8)
    assert len(metadata["frame_timestamps"]) == 8
    with pytest.raises(ValueError, match="frame cap 4"):
        mm_processor(
            "<video>",
            mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        )


@pytest.mark.parametrize(
    ("temporal_patch_size", "video_kwargs", "expected"),
    [
        (2, {"num_frames": 1}, None),
        (2, {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "max_frames": 1}, None),
        (2, {"num_frames": 2}, 2),
        (2, {"video_backend": NEMOTRON4_VIDEO_LOADER_BACKEND, "max_frames": 2}, 2),
        (None, {"num_frames": 1}, 1),
    ],
)
def test_max_video_frames_holds_one_tubelet(
    tmp_path, processor, temporal_patch_size, video_kwargs, expected
):
    """At T > 1 a frame cap below T fails: the cap counts padded frames."""
    mm_processor = _mm_processor(
        tmp_path, processor, temporal_patch_size, video_kwargs=video_kwargs
    )
    if expected is None:
        with pytest.raises(ValueError, match="video_temporal_patch_size"):
            mm_processor.info.get_max_video_frames()
    else:
        assert mm_processor.info.get_max_video_frames() == expected
