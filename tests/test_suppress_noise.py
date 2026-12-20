# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import jasna._suppress_noise as suppress_noise
from jasna._suppress_noise import install


_HIPBLAS_FALLBACK_WARNING = (
    "bgemm_internal_cublaslt error: HIPBLAS_STATUS_NOT_SUPPORTED when calling hipblasLtMatmul "
    "with transpose_mat1 t transpose_mat2 n m 461 n 1383 k 512 lda 512 ldb 512 ldc 461 "
    "abType 0 cType 0 computeType 6 scaleType 0. "
    "Will attempt to recover by calling cublas instead. "
    "(Triggered internally at /w/rockrel/pytorch/aten/src/ATen/hip/HIPBlas.cpp:575.)"
)


@pytest.mark.parametrize(("message", "muted"), [
    (_HIPBLAS_FALLBACK_WARNING, True),
    (_HIPBLAS_FALLBACK_WARNING.replace("HIPBLAS_STATUS_NOT_SUPPORTED", "HIPBLAS_STATUS_ALLOC_FAILED"), False),
    (_HIPBLAS_FALLBACK_WARNING.replace("HIPBLAS_STATUS", "CUBLAS_STATUS").replace("hipblasLtMatmul", "cublasLtMatmul"), False),
    (_HIPBLAS_FALLBACK_WARNING.split("Will attempt to recover")[0], False),
    ("an unrelated AMD warning", False),
], ids=["amd-fallback", "allocation-failure", "nvidia-fallback", "no-fallback", "unrelated"])
@pytest.mark.parametrize("module", ["torch.functional", "jasna.ltx.inference", "jasna.models.ltx_vae.transformer"])
def test_only_unsupported_hipblas_fallback_warning_is_muted(monkeypatch, message, muted, module) -> None:
    monkeypatch.setattr(suppress_noise, "_installed", False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        install()
        warnings.warn_explicit(message, UserWarning, module.replace(".", "/") + ".py", 373, module=module)
    assert len(caught) == (0 if muted else 1)


@pytest.mark.parametrize(
    ("logger_name", "level", "suppressed", "kept"),
    [
        (
            "torch._export.serde.serialize", logging.WARNING,
            ("Symbol %s did not appear in the graph that was deserialized", ("u0",)),
            ("a real warning", ()),
        ),
        (
            "torch.utils.flop_counter", logging.WARNING,
            ("triton not found; flop counting will not work for triton kernels", ()),
            ("some other flop message", ()),
        ),
        (
            "torch._inductor.select_algorithm", logging.ERROR,
            (
                "Runtime error during autotuning: \n%s. \nIgnoring this choice.",
                ("No valid triton configs. OutOfMemoryError: out of resource: triton_mm Required: 131072 Hardware limit:101376",),
            ),
            ("Runtime error during autotuning: \n%s. \nIgnoring this choice.", ("illegal memory access",)),
        ),
    ],
    ids=["deserialized-symbol", "flop-counter-triton", "autotune-shared-memory"],
)
def test_known_noise_is_filtered_and_other_records_pass(logger_name, level, suppressed, kept) -> None:
    install()
    logger = logging.getLogger(logger_name)

    def record(message, args):
        return logger.makeRecord(logger.name, level, "f", 1, message, args, None)

    assert not logger.filter(record(*suppressed))
    assert logger.filter(record(*kept))


def test_duplicate_install_does_not_add_filters_or_finders(monkeypatch) -> None:
    monkeypatch.setattr(suppress_noise, "_installed", False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))

    install()
    finders = tuple(sys.meta_path)
    filters = tuple(logging.getLogger("torch._inductor.select_algorithm").filters)
    install()

    assert tuple(sys.meta_path) == finders
    assert tuple(logging.getLogger("torch._inductor.select_algorithm").filters) == filters


@pytest.mark.skipif(not Path("assets/test_clip1_1080p.mp4").exists(), reason="needs the test clip")
def test_threaded_decoders_stop_early_after_install() -> None:
    script = (
        "import av\n"
        "from jasna._suppress_noise import install\n"
        "install()\n"
        "for _ in range(5):\n"
        "    with av.open('assets/test_clip1_1080p.mp4') as container:\n"
        "        stream = container.streams.video[0]\n"
        "        stream.codec_context.thread_type = 'AUTO'\n"
        "        for index, _frame in enumerate(container.decode(stream)):\n"
        "            if index == 5:\n"
        "                break\n"
    )
    subprocess.run(
        [sys.executable, "-c", script], cwd=Path(__file__).parents[1], capture_output=True, check=True, timeout=60
    )


def test_dynamo_cache_notice_is_silent_but_other_warnings_survive(monkeypatch):
    monkeypatch.setattr(suppress_noise, "_installed", False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        install()
        warnings.warn("dynamo_pgo force disabled by torch.compiler.config.force_disable_caches", UserWarning)
        warnings.warn("GPU allocation failed", UserWarning)
    assert [str(item.message) for item in caught] == ["GPU allocation failed"]
