"""RealPLKSR as the secondary restorer: the detected 256x256 mosaic patches through the
4x network, back to 1024x1024 frames."""
from __future__ import annotations

import logging
from pathlib import Path

import torch

from jasna.engine_paths import model_weights_dir
from jasna.pixels import to_uint8

logger = logging.getLogger(__name__)

REALPLKSR_INPUT_SIZE = 256
REALPLKSR_SCALE = 4
REALPLKSR_OUTPUT_SIZE = REALPLKSR_INPUT_SIZE * REALPLKSR_SCALE
REALPLKSR_WEIGHTS_NAME = "realplksr-nomoswebphoto-4x.safetensors"
# Frames per forward: the 4x output activations of a 256x256 patch are large enough that a
# whole clip at once is wasteful on a 16 GiB card.
REALPLKSR_BATCH = 8


def realplksr_weights_path() -> Path:
    return model_weights_dir() / REALPLKSR_WEIGHTS_NAME


class RealplksrSecondaryRestorer:
    name = "realplksr"
    num_workers = 1
    prefers_cpu_input = False

    def __init__(self, *, device: torch.device, fp16: bool = True) -> None:
        from jasna.accelerator import has_triton
        from jasna.models.realplksr import load_realplksr

        self.device = torch.device(device)
        self._dtype = torch.float16 if fp16 else torch.float32
        self.model = None

        self.model = load_realplksr(realplksr_weights_path(), scale=REALPLKSR_SCALE).to(
            device=self.device, dtype=self._dtype
        )
        if has_triton():
            self.model = torch.compile(self.model, fullgraph=True, dynamic=False)
            # Compiling patches every ``nn.Module`` call process-wide while it traces, which
            # breaks the models other pipeline threads run meanwhile (RF-DETR in the
            # decode thread), so compile before those threads start.
            self._compile_before_pipeline_threads_start()
        logger.info(
            "RealplksrSecondaryRestorer loaded: PyTorch (%s) (%dx%d -> %dx%d)",
            self._dtype,
            REALPLKSR_INPUT_SIZE, REALPLKSR_INPUT_SIZE,
            REALPLKSR_OUTPUT_SIZE, REALPLKSR_OUTPUT_SIZE,
        )

    @torch.inference_mode()
    def _compile_before_pipeline_threads_start(self) -> None:
        # Compile the exact input spec restore() always feeds (a full batch of contiguous
        # frames) so the first job never compiles mid-run while the other pipeline threads
        # forward through their own models.
        self.model(
            torch.zeros(
                REALPLKSR_BATCH, 3, REALPLKSR_INPUT_SIZE, REALPLKSR_INPUT_SIZE,
                dtype=self._dtype, device=self.device,
            )
        )

    @torch.inference_mode()
    def restore(self, frames_256: torch.Tensor, *, keep_start: int, keep_end: int) -> list[torch.Tensor]:
        T = int(frames_256.shape[0])
        ks = max(0, int(keep_start))
        ke = min(T, int(keep_end))
        if ks >= ke:
            return []

        # One fixed input spec for every call: contiguous layout, full batches only (a short
        # tail is zero-padded and its extra outputs dropped). The compiled graph then depends
        # on neither the clip length nor the incoming memory format, so no recompile happens
        # mid-run — a trace running while other threads forward is what corrupted the
        # compile cache and crashed detection on an earlier build.
        frames = frames_256[ks:ke].to(
            device=self.device, dtype=self._dtype, memory_format=torch.contiguous_format
        )
        count = frames.shape[0]
        if count % REALPLKSR_BATCH:
            pad = REALPLKSR_BATCH - count % REALPLKSR_BATCH
            frames = torch.cat([frames, frames.new_zeros(pad, *frames.shape[1:])])
        restored: list[torch.Tensor] = []
        for start in range(0, count, REALPLKSR_BATCH):
            take = min(REALPLKSR_BATCH, count - start)
            restored.extend(to_uint8(self.model(frames[start : start + REALPLKSR_BATCH]))[:take].unbind(0))
        return restored

    def close(self) -> None:
        self.model = None