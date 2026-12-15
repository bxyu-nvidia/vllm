# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.reasoning.abs_reasoning_parsers import ReasoningParser
from vllm.tokenizers import TokenizerLike

if TYPE_CHECKING:
    from vllm.entrypoints.generate.base.protocol import DeltaMessage
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest


class Nemotron4ReasoningParser(ReasoningParser):
    """Engine-side reasoning boundaries for the Nemotron4 Rust output parser.

    The Rust frontend owns output extraction, terminal tool-call recovery and
    token accounting. The Python engine still needs reasoning delimiters for
    reasoning budgets and structured decoding.
    """

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self._start = self._resolve("<think>", "<nemo:think>")
        self._end = self._resolve("</think>", "</nemo:think>", "<nemo:/think>")
        self._turn = next(
            (
                self.vocab[s]
                for s in ("<|im_start|>", "<|nemo:im_start|>")
                if s in self.vocab
            ),
            None,
        )
        self._start_id = self.vocab[self._start]
        self._end_id = self.vocab[self._end]

    def _resolve(self, *spellings: str) -> str:
        for spelling in spellings:
            if spelling in self.vocab:
                return spelling
        raise ValueError(
            f"Nemotron4 tokenizer is missing reasoning token {spellings[0]}"
        )

    @property
    def reasoning_start_str(self) -> str:
        return self._start

    @property
    def reasoning_end_str(self) -> str:
        return self._end

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        for token in reversed(input_ids):
            if token == self._end_id:
                return True
            if token in (self._start_id, self._turn):
                return False
        return False

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        return self._end_id in delta_ids

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        try:
            end = input_ids.index(self._end_id)
        except ValueError:
            return []
        return input_ids[end + 1 :]

    def extract_reasoning(
        self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> tuple[str | None, str | None]:
        raise NotImplementedError(
            "nemotron4 output parsing requires VLLM_USE_RUST_FRONTEND=1"
        )

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> "DeltaMessage | None":
        raise NotImplementedError(
            "nemotron4 output parsing requires VLLM_USE_RUST_FRONTEND=1"
        )
