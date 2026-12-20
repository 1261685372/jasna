# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Intel Quick Sync encoding: the job's encoder chain is NVIDIA → AMD → Quick Sync → CPU, and a
PC whose torch sees no GPU — an iGPU-only one — can still encode on the Intel GPU."""
from __future__ import annotations

import logging

import pytest
import torch

import jasna.media.video_encoder as video_encoder_module
from factories import video_metadata
from jasna.accelerator import AcceleratorVendor
from jasna.media.video_encoder import (
    VideoEncoder,
    intel_encoder_failure,
    log_cpu_fallback,
    resolve_encoder_vendor,
)


def test_a_job_uses_quick_sync_when_the_gpu_encoder_cannot_encode(monkeypatch):
    monkeypatch.setattr(video_encoder_module, "gpu_encoder_failure", lambda _device, _codec: "hevc_nvenc: no device")
    monkeypatch.setattr(video_encoder_module, "intel_encoder_failure", lambda _device, _codec: None)

    assert resolve_encoder_vendor("gpu", "cpu", "hevc") is AcceleratorVendor.INTEL


def test_a_job_uses_the_cpu_when_quick_sync_cannot_encode_either(monkeypatch):
    monkeypatch.setattr(video_encoder_module, "gpu_encoder_failure", lambda _device, _codec: "no NVENC")
    monkeypatch.setattr(video_encoder_module, "intel_encoder_failure", lambda _device, _codec: "no Intel GPU")

    assert resolve_encoder_vendor("gpu", "cpu", "hevc") is AcceleratorVendor.CPU


def test_a_job_keeps_the_gpu_when_its_own_encoder_works(monkeypatch):
    monkeypatch.setattr(video_encoder_module, "gpu_encoder_failure", lambda _device, _codec: None)
    monkeypatch.setattr(video_encoder_module, "vendor_for_device", lambda _device: AcceleratorVendor.NVIDIA)

    assert resolve_encoder_vendor("gpu", "cuda:0", "hevc") is AcceleratorVendor.NVIDIA


def test_fixed_quality_codecs_never_probe_the_gpu_or_quick_sync():
    assert resolve_encoder_vendor("gpu", "cpu", "ffv1") is AcceleratorVendor.CPU


def test_quick_sync_is_refused_when_the_pc_has_no_intel_gpu(monkeypatch):
    monkeypatch.setattr(video_encoder_module, "intel_qsv_available", lambda: False)

    assert intel_encoder_failure("cpu", "h264") == "this PC has no Intel GPU running Quick Sync"


def test_quick_sync_failure_names_a_qsv_encoder_missing_from_ffmpeg(monkeypatch):
    monkeypatch.setattr(video_encoder_module, "intel_qsv_available", lambda: True)

    def missing_codec(_name: str, _mode: str):
        raise ValueError("encoder 'h264_qsv' not found")

    monkeypatch.setattr(video_encoder_module.av, "Codec", missing_codec)

    assert intel_encoder_failure("cpu", "h264") == "h264_qsv is missing from the bundled FFmpeg libraries"


def test_a_quick_sync_encoder_that_worked_once_is_not_probed_again(monkeypatch):
    monkeypatch.setattr(video_encoder_module, "intel_qsv_available", lambda: False)
    monkeypatch.setattr(video_encoder_module, "_working_qsv_encoders", {"hevc"})

    assert intel_encoder_failure("cpu", "hevc") is None


def test_a_fallback_to_quick_sync_is_reported_at_info(caplog, monkeypatch):
    monkeypatch.setattr(video_encoder_module, "gpu_encoder_failure", lambda _device, _codec: "no NVENC")
    monkeypatch.setattr(video_encoder_module, "intel_encoder_failure", lambda _device, _codec: None)
    caplog.set_level(logging.INFO, logger="jasna.media.video_encoder")

    log_cpu_fallback("", codec="hevc", choice="gpu", device="cpu")

    assert "Quick Sync instead" in caplog.text


def test_a_fallback_past_quick_sync_to_the_cpu_is_reported_as_a_warning(caplog, monkeypatch):
    monkeypatch.setattr(video_encoder_module, "gpu_encoder_failure", lambda _device, _codec: "no NVENC")
    monkeypatch.setattr(video_encoder_module, "intel_encoder_failure", lambda _device, _codec: "no Intel GPU")
    caplog.set_level(logging.WARNING, logger="jasna.media.video_encoder")

    log_cpu_fallback("", codec="hevc", choice="gpu", device="cpu")

    assert "CPU instead, which is slower" in caplog.text


def _metadata():
    return video_metadata(fps=24, num_frames=100, video_file="fake_input.mkv", video_width=1920, video_height=1080, is_10bit=True)


def test_quick_sync_encodes_on_a_pc_whose_torch_sees_no_gpu(tmp_path):
    encoder = VideoEncoder(
        file=str(tmp_path / "quick_sync.mkv"),
        device=torch.device("cpu"),
        encoder_vendor=AcceleratorVendor.INTEL,
        metadata=_metadata(),
        codec="h264",
        encoder_settings={},
    )

    assert encoder.vendor is AcceleratorVendor.CPU
    assert encoder.encoder_vendor is AcceleratorVendor.INTEL
    assert encoder.encoder_name == "h264_qsv"


def test_a_cpu_device_still_refuses_every_encoder_but_quick_sync(tmp_path):
    with pytest.raises(RuntimeError, match="not supported on cpu"):
        VideoEncoder(
            file=str(tmp_path / "cpu.mkv"),
            device=torch.device("cpu"),
            encoder_vendor=AcceleratorVendor.CPU,
            metadata=_metadata(),
            codec="h264",
            encoder_settings={},
        )