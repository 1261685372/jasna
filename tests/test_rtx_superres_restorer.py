# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for jasna.restorer.rtx_superres_secondary_restorer covering init, restore, and close."""
from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch

from jasna.restorer.rtx_superres_secondary_restorer import RtxSuperresSecondaryRestorer


class _Quality:
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    ULTRA = "ultra"
    DENOISE_LOW = "denoise_low"
    DENOISE_MEDIUM = "denoise_medium"
    DENOISE_HIGH = "denoise_high"
    DENOISE_ULTRA = "denoise_ultra"
    DEBLUR_LOW = "deblur_low"
    DEBLUR_MEDIUM = "deblur_medium"
    DEBLUR_HIGH = "deblur_high"
    DEBLUR_ULTRA = "deblur_ultra"


class _MockVideoSuperRes:
    QualityLevel = _Quality

    def __init__(self, *, device, quality):
        self.device_id = device
        self.quality = quality
        self.output_width = 0
        self.output_height = 0

    def load(self):
        pass

    def run(self, frame, stream_ptr=None):
        result = MagicMock()
        result.image = torch.rand_like(frame)
        return result

    def close(self):
        pass


@pytest.fixture
def fake_nvvfx(monkeypatch):
    """nvvfx (RTX Video Effects) replaced by a fake for this test only."""
    module = ModuleType("nvvfx")
    module.VideoSuperRes = _MockVideoSuperRes
    monkeypatch.setitem(sys.modules, "nvvfx", module)


def _make_restorer(*, scale=4, quality="high", denoise="medium", deblur="none"):
    with patch("torch.cuda.current_stream") as mock_stream:
        mock_stream.return_value.cuda_stream = 12345
        return RtxSuperresSecondaryRestorer(
            device=torch.device("cuda:0"),
            scale=scale,
            quality=quality,
            denoise=denoise,
            deblur=deblur,
        )


@pytest.mark.usefixtures("fake_nvvfx")
class TestRtxSuperresRestore:
    @pytest.mark.parametrize(
        ("frame_count", "keep_start", "keep_end"),
        [(0, 0, 0), (5, 3, 3), (5, 4, 2)],
        ids=["no-frames", "empty-keep-range", "keep-end-before-start"],
    )
    def test_restore_returns_nothing_for_an_empty_keep_range(self, frame_count, keep_start, keep_end):
        restorer = _make_restorer()
        frames = torch.rand((frame_count, 3, 256, 256), dtype=torch.float32)
        assert restorer.restore(frames, keep_start=keep_start, keep_end=keep_end) == []

    def test_restore_rejects_wrong_input_size(self):
        restorer = _make_restorer()
        frames = torch.rand((2, 3, 384, 384), dtype=torch.float32)

        with pytest.raises(ValueError, match="expected frames shaped"):
            restorer.restore(frames, keep_start=0, keep_end=2)
