# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.reasoning import ReasoningParserManager


@pytest.mark.parametrize(
    "start,end,turn",
    [
        ("<think>", "</think>", "<|im_start|>"),
        ("<nemo:think>", "</nemo:think>", "<|nemo:im_start|>"),
        ("<nemo:think>", "<nemo:/think>", "<|nemo:im_start|>"),
    ],
)
def test_nemotron4_engine_boundaries(start, end, turn):
    tokenizer = SimpleNamespace(get_vocab=lambda: {start: 1, end: 2, turn: 3})
    parser = ReasoningParserManager.get_reasoning_parser("nemotron4")(tokenizer)
    assert parser.reasoning_start_str == start
    assert parser.reasoning_end_str == end
    assert not parser.is_reasoning_end([1, 7])
    assert parser.is_reasoning_end([1, 7, 2])
    assert not parser.is_reasoning_end([1, 2, 3, 7])
    assert parser.is_reasoning_end_streaming([1, 7], [2])
    assert not parser.is_reasoning_end_streaming([1, 7], [7])
    assert parser.extract_content_ids([1, 7, 2, 8]) == [8]
    assert parser.extract_content_ids([1, 7]) == []
    with pytest.raises(NotImplementedError, match="RUST_FRONTEND"):
        parser.extract_reasoning("test", None)


def test_nemotron4_missing_boundary_fails_before_serving():
    tokenizer = SimpleNamespace(get_vocab=lambda: {"<think>": 1})
    with pytest.raises(ValueError, match="missing reasoning token </think>"):
        ReasoningParserManager.get_reasoning_parser("nemotron4")(tokenizer)
