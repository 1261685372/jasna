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
        self._compiled = None
        self._eager = load_realplksr(realplksr_weights_path(), scale=REALPLKSR_SCALE).to(
            device=self.device, dtype=self._dtype
        )
        if has_triton():
            from torch._inductor import config as inductor_config

            # Inductor's channels-last layout optimization miscompiles the convolution
            # ``assert_size_stride`` on some GPUs (sm_70 / V100: the generated wrapper
            # allocates a contiguous buffer while the assert expects channels-last
            # strides), so every real batch died there. Inductor reads this flag at trace
            # time and the fx-graph cache key includes it, so a compile outside the
            # warmup (a lazy recompile on the first restore batch) would flip back to
            # the broken channels-last plan. RealPLKSR is the only compiled model in the
            # pipeline, so disable the optimization for the whole process; if the
            # compiled path still misbehaves, ``_forward`` falls back to eager.
            inductor_config.layout_optimization = False
            self._compiled = torch.compile(self._eager, fullgraph=True, dynamic=False)
            try:
                # Compiling patches every ``nn.Module`` call process-wide while it traces, which
                # breaks the models other pipeline threads run meanwhile (RF-DETR in the
                # decode thread), so compile before those threads start.
                self._compile_before_pipeline_threads_start()
            except Exception:
                logger.warning(
                    "RealPLKSR torch.compile warmup failed; running eager for the rest of this process",
                    exc_info=True,
                )
                self._compiled = None
        self.model = self._compiled if self._compiled is not None else self._eager
        logger.info(
            "RealplksrSecondaryRestorer loaded: PyTorch (%s, %s) (%dx%d -> %dx%d)",
            self._dtype,
            "torch.compile" if self._compiled is not None else "eager",
            REALPLKSR_INPUT_SIZE, REALPLKSR_INPUT_SIZE,
            REALPLKSR_OUTPUT_SIZE, REALPLKSR_OUTPUT_SIZE,
        )

    @torch.inference_mode()
    def _compile_before_pipeline_threads_start(self) -> None:
        # Compile the exact input spec restore() always feeds (a full batch of contiguous
        # frames) so the first job never compiles mid-run while the other pipeline threads
        # forward through their own models.
        self._compiled(
            torch.zeros(
                REALPLKSR_BATCH, 3, REALPLKSR_INPUT_SIZE, REALPLKSR_INPUT_SIZE,
                dtype=self._dtype, device=self.device,
            )
        )

    @torch.inference_mode()
    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self._compiled is not None:
            try:
                return self._compiled(batch)
            except Exception:
                # On some GPUs the Inductor artifact fails its own stride asserts on the
                # first real batch even though the warmup passed. These are clean Python
                # exceptions (nothing corrupts the CUDA context), so retrying the same
                # batch on the eager model is safe. Fall back for good: a job that runs
                # slower still finishes, instead of crashing mid-clip.
                logger.warning(
                    "RealPLKSR compiled forward failed; running eager for the rest of this job",
                    exc_info=True,
                )
                self._compiled = None
                self.model = self._eager
        return self._eager(batch)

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
            restored.extend(to_uint8(self._forward(frames[start : start + REALPLKSR_BATCH]))[:take].unbind(0))
        return restored

    def close(self) -> None:
        self._compiled = None
        self._eager = None
        self.model = None