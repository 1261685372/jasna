# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Lightweight path helpers — no torch imports."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from jasna._frozen import is_frozen
from jasna.os_utils import install_dir

logger = logging.getLogger(__name__)


def model_weights_dir() -> Path:
    """Resolve the ``model_weights`` directory.

    When running as a frozen executable, models are bundled next to the executable.
    In a dev / source checkout we fall back to a CWD-relative path so existing dev
    workflows keep working.
    """
    if is_frozen():
        return install_dir() / "model_weights"
    return Path("model_weights")


def _compile_cache_stamp() -> str:
    """Build identity of the code that wrote the compile cache. Inductor artifact names key
    on the graph and the toolchain but not on the jasna build, so an artifact a crashed or
    interrupted run wrote under an older build would otherwise be reused as-is — and a
    half-poisoned artifact (wrong buffer layout assertions) then crashes the new run with no
    way for the user to tell where it came from."""
    from importlib.metadata import PackageNotFoundError, version

    from jasna import __version__

    try:
        torch_version = version("torch")
    except PackageNotFoundError:  # torch not installed: nothing compiles anyway
        torch_version = "none"
    return f"jasna-{__version__}-torch-{torch_version}"


def configure_torch_compile_cache() -> None:
    """Keep torch.compile's kernels and autotuning picks under ``model_weights`` (unless
    ``TORCHINDUCTOR_CACHE_DIR`` is set), so they survive reboots and later runs reuse the same
    kernels and autotuning picks. The default directory carries a build stamp (see
    ``_compile_cache_stamp``) so caches written by a different jasna or torch build are never
    read again."""
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        cache_dir = model_weights_dir() / "torch-compile-cache" / _compile_cache_stamp()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir.resolve())
    cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
    nearest = next(path for path in (cache, *cache.parents) if path.exists())
    if not os.access(nearest, os.W_OK):
        logger.warning("Compile cache %s is not writable: every LTX run will tune its kernels again", cache)


_DEFAULT_RESTORATION_MODELS = {
    "basicvsrpp": "lada_mosaic_restoration_model_generic_v1.2.pth",
    "ltx": "ltx-restore",
}


def default_restoration_model_path(model_name: str) -> Path:
    return model_weights_dir() / _DEFAULT_RESTORATION_MODELS[model_name]


SD15_HF_REPO = "Kruk2/sd-15-jav"
SD15_DIR = model_weights_dir() / "sd-15-jav"
SD15_CKPT_PATH = SD15_DIR / "sd15-200000.ckpt"
SD15_CKPT_ENC_PATH = SD15_DIR / "sd15-200000.ckpt.enc"


# The BasicVSR++ propagation directions: two rounds of bidirectional propagation.
BASICVSRPP_DIRECTIONS = ("backward_1", "forward_1", "backward_2", "forward_2")

# The preprocess stage runs in fixed-size batches instead of one call per clip: SPyNet needs
# frame pairs (shorter clips are padded), and a fixed batch keeps the compiled kernels and
# MIOpen tuning picks reusable across jobs regardless of the clip length.
BASICVSRPP_PREPROCESS_BATCH = 60