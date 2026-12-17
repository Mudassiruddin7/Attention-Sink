"""The distance curriculum: the main recipe first, then wider gaps for one task."""
from pathlib import Path

import numpy as np
import pytest

from sinkprobe.scaleup.corpus import ByteWindows
from sinkprobe.scaleup.train import Mixture, TrainConfig

DATA = Path(__file__).resolve().parents[1] / "data" / "wikitext103_validation.txt"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="needs the local text")


def widest(cfg, step, n=120):
    mix = Mixture(cfg, ByteWindows(str(DATA)), np.random.default_rng(0))
    seen = {}
    for _ in range(n):
        kind = mix.tasks[mix.turn % len(mix.tasks)].cfg.kind
        before = mix.turn
        b = mix.next_batch(step)
        if mix.turn > before and b["answer_gap"].numel():
            seen[kind] = max(seen.get(kind, 0), int(b["answer_gap"].max()))
    return mix, seen


def test_only_the_main_task_widens_and_nothing_is_dropped():
    cfg = TrainConfig(steps=1000, batch=4, gap_max=40, gap_start=16, task_rate=0.8)
    mix, early = widest(cfg, 499)
    assert mix.skipped() == []
    assert early["kv_vargap"] <= 16 and early["kv_multikey"] <= 16
    _, late = widest(cfg, 500)
    assert 30 < late["kv_vargap"] <= 40 and late["kv_multikey"] <= 16


def test_without_a_curriculum_batches_are_unchanged():
    a = Mixture(TrainConfig(batch=2), ByteWindows(str(DATA)), np.random.default_rng(1))
    b = Mixture(TrainConfig(batch=2), ByteWindows(str(DATA)), np.random.default_rng(1))
    for step in range(10):
        assert (a.next_batch()["tokens"] == b.next_batch(step)["tokens"]).all()
