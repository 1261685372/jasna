import torch
import pytest

from jasna.pixels import to_uint8
from jasna.restorer.realplksr_secondary_restorer import (
    REALPLKSR_INPUT_SIZE,
    REALPLKSR_OUTPUT_SIZE,
    RealplksrSecondaryRestorer,
)


class FrameUpscaler(torch.nn.Module):
    """Small 4x network for exercising secondary restoration on the CPU."""

    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")


def frames(values):
    return torch.stack([
        torch.full((3, REALPLKSR_INPUT_SIZE, REALPLKSR_INPUT_SIZE), value)
        for value in values
    ])


@pytest.fixture
def restorer(monkeypatch):
    # Keep the restorer uncompiled: Inductor needs a C++ toolchain this machine may lack.
    monkeypatch.setattr("jasna.accelerator.has_triton", lambda: False)
    monkeypatch.setattr("jasna.models.realplksr.load_realplksr", lambda path, *, scale=4: FrameUpscaler())
    r = RealplksrSecondaryRestorer(device=torch.device("cpu"), fp16=False)
    yield r
    r.close()


def test_restore_matches_model_and_preserves_keep_start_keep_end(restorer):
    r = restorer
    data = frames([0.2, 0.4, 0.6])
    expected = to_uint8(FrameUpscaler()(data[1:2]))[0]

    result = r.restore(data, keep_start=1, keep_end=2)

    assert len(result) == 1
    assert result[0].dtype == torch.uint8
    assert result[0].shape == (3, REALPLKSR_OUTPUT_SIZE, REALPLKSR_OUTPUT_SIZE)
    assert torch.equal(result[0].float(), expected)


def test_restore_clamps_keep_bounds(restorer):
    data = frames([0.2, 0.4])

    assert restorer.restore(data, keep_start=0, keep_end=0) == []
    assert len(restorer.restore(data, keep_start=-3, keep_end=99)) == 2


def test_restore_pads_a_short_tail_to_a_full_batch(restorer):
    # Every call feeds a full batch (the tail zero-padded), so the compiled graph never
    # depends on the clip length; the padded outputs are dropped.
    data = frames([0.1, 0.2, 0.3, 0.4, 0.5])

    result = restorer.restore(data, keep_start=0, keep_end=5)

    assert len(result) == 5
    expected = to_uint8(FrameUpscaler()(data))[0]
    assert torch.equal(result[0].float(), expected)


def test_restore_ignores_the_input_memory_format(restorer):
    data = frames([0.2, 0.4])

    plain = restorer.restore(data, keep_start=0, keep_end=2)
    channels_last = restorer.restore(
        data.to(memory_format=torch.channels_last), keep_start=0, keep_end=2
    )

    assert len(plain) == len(channels_last) == 2
    for a, b in zip(plain, channels_last):
        assert torch.equal(a, b)


def test_close_releases_model(restorer):
    r = restorer
    r.close()
    assert r.model is None


def test_has_triton_compiles_and_caches(monkeypatch):
    calls = []

    def fake_compile(model, **kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setattr("jasna.accelerator.has_triton", lambda: True)
    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr("jasna.models.realplksr.load_realplksr", lambda path, *, scale=4: FrameUpscaler())

    r = RealplksrSecondaryRestorer(device=torch.device("cpu"), fp16=False)
    r.restore(frames([0.2, 0.4]), keep_start=1, keep_end=2)

    assert len(calls) == 1
    assert calls[0] == {"fullgraph": True, "dynamic": False}


def test_warmup_failure_falls_back_to_eager(monkeypatch):
    # A compile artifact that dies even on the warmup batch must not take the whole job
    # down: __init__ keeps going and the eager model restores instead.
    class Broken(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("compile cache corrupted")

    monkeypatch.setattr("jasna.accelerator.has_triton", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: Broken())
    monkeypatch.setattr("jasna.models.realplksr.load_realplksr", lambda path, *, scale=4: FrameUpscaler())

    r = RealplksrSecondaryRestorer(device=torch.device("cpu"), fp16=False)

    assert r._compiled is None
    assert r.model is r._eager
    result = r.restore(frames([0.2, 0.4, 0.6]), keep_start=0, keep_end=3)
    expected = to_uint8(FrameUpscaler()(frames([0.2, 0.4, 0.6])))[0]
    assert torch.equal(result[0].float(), expected)


def test_compiled_runtime_failure_falls_back_sticky(monkeypatch):
    # The V100 failure mode: warmup passes but the first real batch trips the generated
    # stride assert. The batch is retried on the eager model and stays eager afterwards.
    class HalfBroken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            if x.abs().sum() > 0:
                raise AssertionError("assert_size_stride(buf, ...) mismatch")
            return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")

    broken = HalfBroken()
    monkeypatch.setattr("jasna.accelerator.has_triton", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: broken)
    monkeypatch.setattr("jasna.models.realplksr.load_realplksr", lambda path, *, scale=4: FrameUpscaler())

    r = RealplksrSecondaryRestorer(device=torch.device("cpu"), fp16=False)
    assert r._compiled is broken  # the warmup batch is zeros, so it passes

    data = frames([0.2, 0.4, 0.6])
    first = r.restore(data, keep_start=0, keep_end=3)

    assert r._compiled is None
    assert r.model is r._eager
    expected = to_uint8(FrameUpscaler()(data))[0]
    assert torch.equal(first[0].float(), expected)

    calls_at_fallback = broken.calls
    r.restore(frames([0.8]), keep_start=0, keep_end=1)
    assert broken.calls == calls_at_fallback  # the compiled path is never retried