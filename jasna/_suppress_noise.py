# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Suppress noisy warnings and log messages from torch.

Call ``install()`` once before importing torch.  The function is idempotent.
"""
from __future__ import annotations

import logging
import warnings

_installed = False


def _add_message_drop_filter(logger_name: str, *needles: str) -> None:
    """Drop any record on ``logger_name`` whose message contains one of ``needles``.
    Filtering on the source logger (not a handler) muting works regardless of which
    handler/formatter is upstream and survives torch._logging resetting logger levels."""

    class _Drop(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            message = record.getMessage()
            return not any(n in message for n in needles)

    logging.getLogger(logger_name).addFilter(_Drop())


def install() -> None:
    global _installed
    if _installed:
        return
    _installed = True

    warnings.filterwarnings(
        "ignore",
        message=r"^dynamo_pgo force disabled by torch\.compiler\.config\.force_disable_caches$",
        category=UserWarning,
    )

    warnings.filterwarnings(
        "ignore",
        message=r"^Unable to import quantization op\..*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"^Unable to import quantize op\..*",
    )
    warnings.filterwarnings(
        "ignore",
        message=(
            r"^bgemm_internal_cublaslt error: HIPBLAS_STATUS_NOT_SUPPORTED when calling hipblasLtMatmul "
            r".*\. Will attempt to recover by calling cublas instead\."
        ),
        category=UserWarning,
        module=r"^(?:torch|jasna)(?:\.|$)",
    )
    warnings.filterwarnings("ignore", message=r".*isinstance\(treespec, LeafSpec\).*", category=FutureWarning)
    warnings.filterwarnings(
        "ignore",
        message=r"^Unable to execute the generated python source code from the graph\..*",
        category=UserWarning,
        module=r"^torch\.export\.exported_program$",
    )
    logging.getLogger("torch.export.pt2_archive._package").setLevel(logging.ERROR)

    _add_message_drop_filter(
        "torch.distributed.elastic.multiprocessing.redirects", "Redirects are currently not supported"
    )
    _add_message_drop_filter(
        "torch._export.serde.serialize", "did not appear in the graph that was deserialized"
    )

    # torch's flop_counter logs "triton not found" through torch's own glog handler;
    # it is harmless for jasna — drop it by message.
    _add_message_drop_filter("torch.utils.flop_counter", "triton not found")
    # max-autotune tries Triton GEMM tiles sized for datacenter shared memory; consumer
    # GPUs reject them, and Inductor logs each skipped choice at ERROR.
    _add_message_drop_filter("torch._inductor.select_algorithm", "out of resource")
