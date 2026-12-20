# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Whole-frame upscaling with a super-resolution network: the PyTorch model. A
network runs twice when one pass leaves the frame much smaller than the output."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from jasna.engine_paths import model_weights_dir
from jasna.upscale import Size, finish_frame

_MAX_PASSES = 2
# The plain resize at the end may enlarge this much; more needs another network pass.
_RESIZE_FINISH_MAX = 1.25


def _load_span(path: Path, scale: int) -> nn.Module:
    from jasna.models.span import load_span

    return load_span(path, scale=scale)


def _load_realplksr(path: Path, scale: int) -> nn.Module:
    from jasna.models.realplksr import load_realplksr

    return load_realplksr(path, scale=scale)


@dataclass(frozen=True)
class UpscaleNetwork:
    weights_path: Path
    scale: int
    load: Callable[[Path, int], nn.Module]

    def network(self) -> nn.Module:
        return self.load(self.weights_path, self.scale)


UPSCALE_NETWORKS: dict[str, UpscaleNetwork] = {
    "span": UpscaleNetwork(model_weights_dir() / "span-nomosuni-2x.safetensors", 2, _load_span),
    "realplksr": UpscaleNetwork(
        model_weights_dir() / "realplksr-nomoswebphoto-4x.safetensors", 4, _load_realplksr
    ),
}
"""The ``SessionConfig.upscale_model`` values that run a network, and their network."""


def network_input_sizes(network: UpscaleNetwork, source_size: Size, output_size: Size) -> tuple[Size, ...]:
    """The input size of each pass: one, or two when the output is more than
    ``_RESIZE_FINISH_MAX`` taller than one pass makes it (the second pass upscales the first
    one's output)."""
    width, height = source_size
    passes = 1
    while passes < _MAX_PASSES and output_size[1] > height * network.scale**passes * _RESIZE_FINISH_MAX:
        passes += 1
    return tuple((width * network.scale**index, height * network.scale**index) for index in range(passes))


class NetworkFrameUpscaler:
    def __init__(
        self,
        network: UpscaleNetwork,
        device: torch.device,
        *,
        source_size: Size,
        output_size: Size,
        fp16: bool,
        strength: float,
    ) -> None:
        self._output_size = output_size
        self._strength = strength
        self._dtype = torch.float16 if fp16 else torch.float32
        module = network.network().to(device=device, dtype=self._dtype)
        passes = network_input_sizes(network, source_size, output_size)
        self._passes = [module] * len(passes)

    @torch.no_grad()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        image = frame[None].to(self._dtype).div_(255.0)
        for index, upscale in enumerate(self._passes):
            if index:
                image = image.clamp_(0.0, 1.0)
            image = upscale(image)
        return finish_frame(image, frame, self._output_size, self._strength)

    def close(self) -> None:
        self._passes = []
