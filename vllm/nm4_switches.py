# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime switches for NM4 host-side optimizations."""

import os


def _switch(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    if value in ("1", "true"):
        return True
    if value in ("0", "false"):
        return False
    raise ValueError(f"{name} must be 0, 1, false or true, got {value!r}")


HOST2 = _switch("VLLM_NM4_HOST2", True)
CACHE_BLOCKS_HOIST = _switch("VLLM_NM4_CACHE_BLOCKS_HOIST", True)
PROMPT_PRIME = _switch("VLLM_NM4_PROMPT_PRIME", True)
PROMPT_PRIME_CARRY = _switch("VLLM_NM4_PROMPT_PRIME_CARRY", True)
