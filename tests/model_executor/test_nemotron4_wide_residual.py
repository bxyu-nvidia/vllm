# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron 4's fused wide-residual reads and writes against the PyTorch ports."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models import nemotron4
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The fused ports run on CUDA."
)

NUM_STREAMS = 3


def _config(learned_retention: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        wide_residual_num_streams=NUM_STREAMS,
        wide_residual_retention_max_forget=0.1,
        wide_residual_learned_retention=learned_retention,
    )


def _init(module: torch.nn.Module) -> torch.nn.Module:
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn_like(param))
    return module.to(device="cuda", dtype=torch.bfloat16)


def _norm(hidden_size: int) -> RMSNorm:
    norm = RMSNorm(hidden_size, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn_like(norm.weight))
    return norm


def _streams(num_tokens, hidden_size, dtype):
    return torch.randn(num_tokens, NUM_STREAMS * hidden_size, device="cuda").to(dtype)


def _unfused(monkeypatch, fn):
    with monkeypatch.context() as patch:
        patch.setattr(nemotron4, "_fuses_wide_residual", lambda *_: False)
        return fn()


# The PyTorch ports round each read to the norm's dtype before normalizing; the
# kernel normalizes the float32 read, as Inductor's fusion of the ports does.
_READ_TOLERANCE = dict(rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("num_tokens", [1, 7, 300])
@pytest.mark.parametrize("hidden_size", [320, 5632])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reads_match_ports(
    default_vllm_config, monkeypatch, num_tokens, hidden_size, dtype
):
    torch.manual_seed(0)
    readout = _init(nemotron4.Nemotron4WideResidualRead(_config()))
    port = _init(nemotron4.Nemotron4WideResidualConnection(_config()))
    norms = _norm(hidden_size), _norm(hidden_size)
    streams = _streams(num_tokens, hidden_size, dtype)

    def reads():
        return (
            readout.read(streams, norms[0]),
            port.read(streams, norms[1]),
            *nemotron4._read_pair(streams, (readout, norms[0]), (port, norms[1])),
        )

    expected = _unfused(monkeypatch, reads)
    for result, reference in zip(reads(), expected):
        assert result.dtype == torch.bfloat16
        torch.testing.assert_close(result, reference, **_READ_TOLERANCE)


@pytest.mark.parametrize("num_tokens", [1, 7, 300])
@pytest.mark.parametrize("hidden_size", [320, 5632])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("learned_retention", [True, False])
def test_write_read_matches_ports(
    default_vllm_config, monkeypatch, num_tokens, hidden_size, dtype, learned_retention
):
    torch.manual_seed(0)
    connection = nemotron4.Nemotron4WideResidualConnection
    writer = _init(connection(_config(learned_retention)))
    reader = _init(connection(_config()))
    norm = _norm(hidden_size)
    streams = _streams(num_tokens, hidden_size, dtype)
    update = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    original = streams.clone()

    def write_read():
        return writer.write_read(streams, update, reader, norm)

    expected_streams, expected_read = _unfused(monkeypatch, write_read)
    new_streams, read = write_read()

    torch.testing.assert_close(streams, original, rtol=0, atol=0)
    assert new_streams.dtype == dtype
    # The PyTorch port rounds bf16 streams after the retention and after the
    # write; the kernel rounds once.
    tolerance = {} if dtype == torch.float32 else _READ_TOLERANCE
    torch.testing.assert_close(new_streams, expected_streams, **tolerance)
    torch.testing.assert_close(read, expected_read, **_READ_TOLERANCE)


def test_plain_ports_keep_pytorch(default_vllm_config):
    """The MTP head's plain ports have no read logits: their reads stay norms."""
    torch.manual_seed(0)
    norm = _norm(320)
    hidden = torch.randn(5, 320, device="cuda", dtype=torch.bfloat16)
    read, connection = (
        nemotron4.Nemotron4PlainResidualRead(),
        nemotron4.Nemotron4PlainResidualConnection(),
    )

    first, second = nemotron4._read_pair(hidden, (read, norm), (connection, norm))

    torch.testing.assert_close(first, norm(hidden), rtol=0, atol=0)
    torch.testing.assert_close(second, norm(hidden), rtol=0, atol=0)
