from __future__ import annotations

import asyncio

import numpy as np
import pytest

from parakeet_service.batchworker import BatchWorker, InferencePool
from parakeet_service.config import TARGET_SR


class _Model:
    def recognize(self, value):
        if isinstance(value, list):
            return [float(item.sum()) for item in value]
        return float(value.sum())


@pytest.mark.asyncio
async def test_inference_pool_runs_and_rejects_after_stop():
    pool = InferencePool(lambda _name: _Model(), workers=2)
    results = await pool.submit_many(
        [np.ones(3, dtype=np.float32), np.ones(5, dtype=np.float32)], "model"
    )
    assert results == [3.0, 5.0]
    await pool.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        await pool.submit(np.ones(1, dtype=np.float32), "model")


@pytest.mark.asyncio
async def test_batch_worker_batches_same_model():
    worker = BatchWorker(lambda _name: _Model(), max_batch=4, window_ms=20)
    await worker.start()
    try:
        results = await worker.submit_many(
            [np.ones(2, dtype=np.float32), np.ones(4, dtype=np.float32)], "a"
        )
        assert results == [2.0, 4.0]
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_batch_worker_preserves_mixed_model_jobs():
    worker = BatchWorker(lambda _name: _Model(), max_batch=4, window_ms=20)
    await worker.start()
    try:
        first, second = await asyncio.gather(
            worker.submit(np.ones(2, dtype=np.float32), "a"),
            worker.submit(np.ones(3, dtype=np.float32), "b"),
        )
        assert (first, second) == (2.0, 3.0)
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_batch_worker_rejects_submission_before_start():
    worker = BatchWorker(lambda _name: _Model(), max_batch=2, window_ms=0)
    with pytest.raises(RuntimeError, match="not running"):
        await worker.submit(np.ones(1, dtype=np.float32), "a")
    await worker.stop()


@pytest.mark.asyncio
async def test_batch_worker_caps_padded_audio_per_batch():
    sizes = []

    class _Recording(_Model):
        def recognize(self, value):
            sizes.append(len(value) if isinstance(value, list) else 1)
            return super().recognize(value)

    sr = TARGET_SR
    worker = BatchWorker(
        lambda _name: _Recording(), max_batch=4, max_batch_audio_seconds=2.5, window_ms=20
    )
    await worker.start()
    try:
        # Two 1 s clips pad to 2 s and batch; a third would pad to 3 s.
        results = await worker.submit_many(
            [np.ones(sr, dtype=np.float32) for _ in range(3)], "a"
        )
        assert results == [float(sr)] * 3
        assert sizes == [2, 1]
    finally:
        await worker.stop()


class _Unmasked(_Model):
    """As an export with no padding mask: a batch of mixed lengths is lost."""

    mixes_lengths = False

    def __init__(self):
        self.calls = []

    def recognize(self, value):
        self.calls.append(len(value) if isinstance(value, list) else 1)
        if isinstance(value, list) and len({item.size for item in value}) > 1:
            return ["<unk>"] * len(value)
        return super().recognize(value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sizes, calls", [([2, 4, 3], [1, 1, 1]), ([3, 3], [2])], ids=["mixed", "equal"]
)
async def test_batch_worker_never_pads_for_a_model_that_cannot_mix_lengths(sizes, calls):
    model = _Unmasked()
    worker = BatchWorker(lambda _name: model, max_batch=4, window_ms=20)
    await worker.start()
    try:
        results = await worker.submit_many([np.ones(n, dtype=np.float32) for n in sizes], "a")
        assert results == [float(n) for n in sizes]
        assert model.calls == calls
    finally:
        await worker.stop()
