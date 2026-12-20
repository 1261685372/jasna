# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from jasna.models.basicvsrpp.mmagic.basicvsr_plusplus_net import BasicVSRPlusPlusNet
from jasna.restorer.basicvsrpp_sub_engines import (
    EAGER_UPSAMPLE_BATCH,
    PREPROCESS_BATCH,
    PREPROCESS_MIN_BATCH,
    BasicVSRPlusPlusNetSplit,
    _SPyNetWrapper,
    create_eager_split_forward,
    padded_batch_size,
)


def test_spynet_wrapper_matches_original() -> None:

    torch.manual_seed(42)
    net = BasicVSRPlusPlusNet(mid_channels=16, num_blocks=2)
    net.eval()

    wrapper = _SPyNetWrapper(net.spynet)
    wrapper.eval()

    ref_img = torch.randn(4, 3, 64, 64)
    supp_img = torch.randn(4, 3, 64, 64)

    with torch.inference_mode():
        orig = net.spynet(ref_img, supp_img)
        wrap = wrapper(ref_img, supp_img)

    assert orig.shape == wrap.shape
    assert torch.allclose(orig, wrap, atol=1e-5, rtol=1e-5), \
        f"max diff: {(orig - wrap).abs().max().item()}"


def _build_split_from_net(net):
    return create_eager_split_forward(net)


def _split(*, preprocess: nn.Module | None = None, upsample: nn.Module | None = None) -> BasicVSRPlusPlusNetSplit:
    generator = BasicVSRPlusPlusNet(mid_channels=16, num_blocks=1)
    return BasicVSRPlusPlusNetSplit(generator, {}, preprocess, upsample, EAGER_UPSAMPLE_BATCH)


@pytest.mark.parametrize("T", [1, 2, 3, pytest.param(60, marks=pytest.mark.slow), pytest.param(71, marks=pytest.mark.slow)])
def test_split_forward_matches_pytorch_forward(T: int) -> None:
    """Verify that BasicVSRPlusPlusNetSplit produces the same output as the
    original BasicVSRPlusPlusNet.  T=1 and T=2 exercise the short-clip
    padding path (preprocess engine min batch = 3)."""

    torch.manual_seed(42)
    net = BasicVSRPlusPlusNet(mid_channels=16, num_blocks=2)
    net.eval()

    split = _build_split_from_net(net)

    torch.manual_seed(7)
    lqs = torch.randn(1, T, 3, 256, 256)

    with torch.inference_mode():
        ref = net(lqs)
        out = split(lqs)

    assert ref.shape == out.shape
    assert torch.allclose(ref, out, atol=1e-5, rtol=1e-5), \
        f"T={T} max diff: {(ref - out).abs().max().item()}"


def test_upsample_runs_in_padded_fixed_size_batches() -> None:
    """The upsample stage is per-frame, so it runs in EAGER_UPSAMPLE_BATCH-sized batches
    and the last batch is padded to a power of two; padded frames never reach the output."""

    batch_sizes: list[int] = []

    class _FrameIndexUpsample(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch_sizes.append(x.shape[0])
            return x[:, :1, :1, :1].expand(-1, 3, 8, 8)

    split = _split(upsample=_FrameIndexUpsample())

    t = 2 * EAGER_UPSAMPLE_BATCH + 3
    lqs = torch.zeros(1, t, 3, 8, 8)
    feats = {
        "spatial": [torch.full((1, 4, 2, 2), float(i)) for i in range(t)],
        "forward_1": [torch.randn(1, 4, 2, 2) for _ in range(t)],
    }

    out = split.upsample(lqs, feats)

    assert batch_sizes == [EAGER_UPSAMPLE_BATCH, EAGER_UPSAMPLE_BATCH, 4]
    assert torch.equal(out[0, :, 0, 0, 0], torch.arange(t, dtype=torch.float32))


@pytest.mark.parametrize(
    ("frames", "max_batch", "expected"),
    [(1, 8, 1), (2, 8, 2), (3, 8, 4), (5, 8, 8), (8, 8, 8), (9, 30, 16), (17, 30, 30)],
)
def test_padded_batch_size_rounds_up_to_a_power_of_two_within_the_maximum(frames, max_batch, expected) -> None:
    assert padded_batch_size(frames, max_batch) == expected


def test_preprocess_covers_every_clip_length_with_a_few_padded_batch_sizes() -> None:
    """Chunks overlap by one frame so every consecutive pair still gets a flow;
    each chunk is padded so all clip lengths share a handful of batch sizes,
    none below the engine's minimum, and padded frames never reach the output."""
    batch_sizes: set[int] = set()

    class _FrameIndexPreprocess(nn.Module):
        def forward(self, x: torch.Tensor):
            batch_sizes.add(x.shape[0])
            frames = x[:, 0, 0, 0]
            feats = frames.view(-1, 1, 1, 1)
            flows = frames[:-1].view(-1, 1, 1, 1)
            return feats, flows, flows.clone()

    split = _split(preprocess=_FrameIndexPreprocess())

    for t in range(1, 3 * PREPROCESS_BATCH + 2):
        lqs_flat = torch.arange(t, dtype=torch.float32).view(t, 1, 1, 1).expand(t, 3, 1, 1)
        feats, flows_fwd, flows_bwd = split._preprocess(lqs_flat)
        assert torch.equal(feats.flatten(), torch.arange(t, dtype=torch.float32)), t
        assert torch.equal(flows_fwd.flatten(), torch.arange(t - 1, dtype=torch.float32)), t
        assert torch.equal(flows_bwd, flows_fwd)

    assert len(batch_sizes) <= 5
    assert min(batch_sizes) >= PREPROCESS_MIN_BATCH
