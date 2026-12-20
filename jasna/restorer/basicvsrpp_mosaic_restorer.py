# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import logging
import os

import torch

logger = logging.getLogger(__name__)
from torch import Tensor

from jasna.accelerator import has_fast_fp16, is_amd_device
from jasna.models.basicvsrpp.inference import load_model
from jasna.upscale.nvvfx_effects import on_default_stream

AMD_GRAPHS_ENV = "JASNA_AMD_GRAPHS"


class _ClipGraph:
    """The split forward captured once for full-size clips, which carry almost every restored frame.

    Replay skips the per-kernel launch cost that dominates the eager forward on AMD. Capture runs
    before the pipeline threads start; other lengths keep running eager.
    """

    def __init__(self, forward, clip_size: int, device: torch.device, dtype: torch.dtype) -> None:
        self._input = torch.zeros((1, clip_size, 3, 256, 256), device=device, dtype=dtype)
        with torch.inference_mode():
            forward(self._input)  # kernel selection has to happen outside the capture
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, capture_error_mode="thread_local"):
                self._output = forward(self._input)

    def fits(self, lqs: Tensor) -> bool:
        return lqs.shape == self._input.shape

    def __call__(self, lqs: Tensor) -> Tensor:
        self._input.copy_(lqs)
        self._graph.replay()
        return self._output.clone()


class BasicvsrppMosaicRestorer:
    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device,
        max_clip_size: int,
        fp16: bool,
    ):
        self.device = torch.device(device)
        self.max_clip_size = int(max_clip_size)
        # PyTorch fp16 runs 4x slower than fp32 on GPUs without fast fp16 (e.g. GTX 16 cards).
        fp16 = fp16 and has_fast_fp16(self.device)
        self.input_dtype = torch.float16 if fp16 else torch.float32

        self._checkpoint_path = checkpoint_path
        self._fp16 = fp16
        self._load()

    def _load(self) -> None:
        checkpoint_path, fp16 = self._checkpoint_path, self._fp16
        self._split_forward = None
        self._clip_graph = None
        self.model = None

        from jasna.restorer.basicvsrpp_sub_engines import create_eager_split_forward

        self._split_forward = create_eager_split_forward(load_model(checkpoint_path, self.device, fp16))
        if is_amd_device(self.device) and os.environ.get(AMD_GRAPHS_ENV, "1") != "0":
            self._clip_graph = _ClipGraph(self._split_forward, self.max_clip_size, self.device, self.input_dtype)
        logger.info(
            "BasicVSR++ using the split forward with PyTorch sub-modules (fp16=%s, graph=%s)",
            fp16, self._clip_graph is not None,
        )

    def close(self) -> None:
        """Frees the model; the next ``raw_process`` loads it again."""
        self._clip_graph = None
        if self._split_forward is not None:
            self._split_forward.close()
            self._split_forward = None
        self.model = None

    def raw_process(self, video: list[Tensor]) -> torch.Tensor:
        """
        Args:
            video: list of (C, H, W) tensors in RGB format, [0, 255]
        Returns:
            (T, C, 256, 256) float tensor in [0, 1]
        """
        if self._split_forward is None and self.model is None:
            self._load()
        with torch.inference_mode():
            stacked = torch.stack(video).to(device=self.device, dtype=self.input_dtype, memory_format=torch.contiguous_format).div_(255.0)
            if self.device.type != "cuda":
                return self._forward(stacked.unsqueeze(0)).squeeze(0)
            # The split forward runs on the default stream; the result is recorded on the caller's.
            caller = torch.cuda.current_stream(self.device)
            with on_default_stream(self.device):
                result = self._forward(stacked.unsqueeze(0)).squeeze(0)
            result.record_stream(caller)
            return result

    def _forward(self, clip: torch.Tensor) -> torch.Tensor:
        if self._clip_graph is not None and self._clip_graph.fits(clip):
            return self._clip_graph(clip)
        if self._split_forward is not None:
            return self._split_forward(clip)
        return self.model(clip)
