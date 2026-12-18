"""Growing a binder's window from a trained run, and widening the gaps on competence."""
from pathlib import Path

import numpy as np
import pytest
import torch

from sinkprobe.scaleup.arch import ArchConfig, build
from sinkprobe.scaleup.corpus import ByteWindows
from sinkprobe.scaleup.train import Mixture, TrainConfig, load_grown

DATA = Path(__file__).resolve().parents[1] / "data" / "wikitext103_validation.txt"


def _model(design, seed):
    torch.manual_seed(seed)
    model, _ = build(ArchConfig(size="xs", design=design, logn_ref=128))
    return model.eval()


def _parent(tmp_path, design="bkf_conv16"):
    parent = _model(design, 0)
    with torch.no_grad():                   # trained-looking taps, not the default init
        for name, p in parent.named_parameters():
            if ".bind_" in name and name.endswith("conv.weight"):
                p.copy_(torch.randn_like(p) * 0.3)
    path = tmp_path / "parent.weights.pt"
    torch.save(parent.state_dict(), path)
    return parent, path


@pytest.mark.parametrize("child", ["bkf_conv16", "bkf_conv24", "bkf_conv32"])
def test_a_grown_model_computes_what_its_parent_did(tmp_path, child):
    parent, path = _parent(tmp_path)
    grown = _model(child, 1)                # different random weights before loading
    taps = load_grown(grown, path)
    width = int(child.removeprefix("bkf_conv"))
    assert all(v == [16, width] for v in taps.values()) and (bool(taps) == (width > 16))
    x = torch.randint(0, 300, (2, 96))
    with torch.no_grad():
        a, _ = parent(x)
        b, _ = grown(x)
    assert torch.allclose(a, b, atol=1e-5)


def test_the_new_taps_are_the_far_offsets(tmp_path):
    _, path = _parent(tmp_path)
    grown = _model("bkf_conv32", 1)
    load_grown(grown, path)
    for name, p in grown.named_parameters():
        if ".bind_" in name and name.endswith("conv.weight"):
            assert p.shape[-1] == 32
            assert (p[..., :16] == 0).all() and (p[..., 16:] != 0).any()


def test_anything_but_a_wider_window_is_refused(tmp_path):
    _, path = _parent(tmp_path)
    with pytest.raises(ValueError):
        load_grown(_model("bkf_conv8", 1), path)          # narrower
    with pytest.raises(ValueError):
        load_grown(_model("global_first", 1), path)       # no binder at all


@pytest.mark.skipif(not DATA.exists(), reason="needs the local text")
def test_gaps_widen_only_once_the_run_is_competent():
    cfg = TrainConfig(steps=1000, batch=2, gap_max=40, gap_start=16, widen_on=0.8)
    mix = Mixture(cfg, ByteWindows(str(DATA)), np.random.default_rng(0))
    assert mix.gap_now(999) == 16           # no fixed point: late is not enough
    mix.widened_at = 300
    assert mix.gap_now(299) == 16 and mix.gap_now(300) == 40
    fixed = Mixture(TrainConfig(steps=1000, gap_max=40, gap_start=16, widen_at=0.0),
                    ByteWindows(str(DATA)), np.random.default_rng(0))
    assert fixed.gap_now(0) == 40           # widen_at 0 is "from the first step"
