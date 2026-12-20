# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""NVIDIA RTX Video Effects (nvvfx): its video super resolution effects.

nvvfx (NVIDIA Maxine) ships its own TensorRT runtime (``libnvinfer``) and loads it with
``RTLD_GLOBAL``. Jasna has no other code that binds those symbols, so the module
imports directly.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

import torch

from jasna.pixels import to_uint8
from jasna.session_config import RtxLevelName, RtxQualityName
from jasna.upscale import Size


def import_nvvfx() -> ModuleType:
    """``nvvfx``: it ships its own TensorRT runtime and loads it into the global symbol scope."""
    import nvvfx

    return nvvfx


def cleanup_level_names(denoise: RtxLevelName, deblur: RtxLevelName) -> list[str]:
    """The denoise and deblur ``VideoSuperRes`` levels to run, in that order (``"none"`` skips one)."""
    return [f"{kind}_{level}" for kind, level in (("denoise", denoise), ("deblur", deblur)) if level != "none"]


def video_super_res(level_name: str, output_size: Size, device: torch.device):
    """A loaded ``VideoSuperRes`` effect at ``level_name`` (``"high"``, ``"denoise_low"``, ...) with
    a ``(width, height)`` output."""
    VideoSuperRes = import_nvvfx().VideoSuperRes
    effect = VideoSuperRes(device=device.index or 0, quality=getattr(VideoSuperRes.QualityLevel, level_name.upper()))
    effect.output_width, effect.output_height = output_size
    effect.load()
    return effect


@contextmanager
def on_default_stream(device: torch.device) -> Iterator[torch.cuda.Stream]:
    """Runs the block on the default stream, ordered after the caller's stream and before its later
    work: nvvfx effects fail on any stream but the default one they load with."""
    current = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    default.wait_stream(current)
    with torch.cuda.stream(default):
        yield default
    current.wait_stream(default)


class SuperResChain:
    """Super resolution to ``output_size``, then denoise and deblur at that size."""

    def __init__(
        self,
        device: torch.device,
        *,
        output_size: Size,
        quality: RtxQualityName,
        denoise: RtxLevelName,
        deblur: RtxLevelName,
    ) -> None:
        self._effects = [
            video_super_res(level, output_size, device) for level in (quality, *cleanup_level_names(denoise, deblur))
        ]

    def __call__(self, image: torch.Tensor, stream_ptr: int) -> torch.Tensor:
        """Float ``[3, h, w]`` in ``[0, 1]`` to the uint8 ``[3, H, W]`` output, run on ``stream_ptr``."""
        for effect in self._effects:
            image = torch.from_dlpack(effect.run(image, stream_ptr=stream_ptr).image).clone()
        return to_uint8(image)

    def close(self) -> None:
        for effect in self._effects:
            effect.close()
        self._effects.clear()
