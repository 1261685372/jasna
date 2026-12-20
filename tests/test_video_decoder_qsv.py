# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Intel Quick Sync decoding: it opens standalone like the AMF decoder, and a PC without an
Intel GPU running Quick Sync — or a stream it refuses — decodes in software instead."""
from __future__ import annotations

import torch

import jasna.media.video_decoder as module
from factories import write_dated_source
from jasna.accelerator import AcceleratorVendor
from jasna.media.probe import get_video_meta_data


class _StandaloneDecoder:
    """A decoder context that rejects what PyAV 18 rejects on a decoder: assigning a time_base,
    or None for a rational — the AMF and Quick Sync decoders share these constraints."""

    def __init__(self, name: str, opens: bool):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "opened", False)
        object.__setattr__(self, "_opens", opens)

    def __setattr__(self, name, value):
        if name == "time_base":
            raise RuntimeError("Cannot access 'time_base' as a decoder")
        if name in {"framerate", "sample_aspect_ratio"} and value is None:
            raise AttributeError("'NoneType' object has no attribute 'numerator'")
        object.__setattr__(self, name, value)

    def open(self, strict=False):
        if not self._opens:
            raise RuntimeError("MFX library initialization failure")
        object.__setattr__(self, "opened", True)


def _patch_contexts(monkeypatch, *, amf_opens: bool = True, qsv_opens: bool = True, intel_gpu: bool = True) -> list[str]:
    """Fake the decoder contexts FFmpeg would hand out, and record the names asked for."""
    monkeypatch.setattr(module, "intel_qsv_available", lambda: intel_gpu)
    created: list[str] = []

    class FakeCodecContext:
        @staticmethod
        def create(name: str, mode: str) -> _StandaloneDecoder:
            created.append(name)
            opens = qsv_opens if name.endswith("_qsv") else amf_opens
            return _StandaloneDecoder(name, opens)

    monkeypatch.setattr(module.av, "CodecContext", FakeCodecContext)
    return created


def _source(tmp_path, vendor):
    path = str(write_dated_source(tmp_path / "source.mp4"))
    return module._PyAvFrameSource(
        path, 3, torch.device("cpu"), get_video_meta_data(path), 1, vendor, False, None
    )


def test_intel_source_opens_the_qsv_decoder_of_the_stream_codec(monkeypatch, tmp_path):
    created = _patch_contexts(monkeypatch)
    source = _source(tmp_path, AcceleratorVendor.INTEL)
    decoder = source._decoder_ctx
    source.close(error_in_flight=False)

    assert (decoder.name, decoder.opened) == ("h264_qsv", True)
    assert decoder.framerate == 12
    assert decoder.sample_aspect_ratio == 1
    assert created == ["h264_qsv"]


def test_a_qsv_decoder_that_refuses_the_stream_falls_back_to_software(monkeypatch, tmp_path):
    _patch_contexts(monkeypatch, qsv_opens=False)
    source = _source(tmp_path, AcceleratorVendor.INTEL)
    source.close(error_in_flight=False)

    assert source._decoder_ctx is None
    assert source.video_stream.codec_context.thread_type.name == "AUTO"


def test_without_an_intel_gpu_quick_sync_is_never_opened(monkeypatch, tmp_path):
    created = _patch_contexts(monkeypatch, intel_gpu=False)
    source = _source(tmp_path, AcceleratorVendor.INTEL)
    source.close(error_in_flight=False)

    assert created == []
    assert source._decoder_ctx is None
    assert source.video_stream.codec_context.thread_type.name == "AUTO"


def test_an_amf_decoder_that_refuses_the_stream_falls_back_to_quick_sync(monkeypatch, tmp_path):
    created = _patch_contexts(monkeypatch, amf_opens=False)
    source = _source(tmp_path, AcceleratorVendor.AMD)
    decoder = source._decoder_ctx
    source.close(error_in_flight=False)

    assert (decoder.name, decoder.opened) == ("h264_qsv", True)
    assert created == ["h264_amf", "h264_qsv"]