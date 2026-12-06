"""Checks a reviewer asked for, on the implementation the paper's numbers come from.

    python -m pytest tests/test_review.py -q

1. The binder's receptive field is exactly what the paper's arithmetic assumes: output
   t depends on inputs t-w+1 .. t and on nothing else, for every width used.
2. binder_reach() agrees with that measured receptive field and the task's layout.
3. An item's recorded key and value positions are where the tokens actually are.
4. The first global layer cannot see distance: permuting blocks of the input that leave
   the multiset of w-token windows unchanged leaves its output at the query unchanged.
5. The surgery edits add or remove exactly one token's term at one position.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sinkprobe.scaleup.arch import DESIGNS, ArchConfig, binder_reach, build  # noqa: E402
from sinkprobe.scaleup.corpus import KEY_SYMBOLS, VAL_SYMBOLS, ByteWindows  # noqa: E402
from sinkprobe.scaleup.review import _edit, kv_item, tap  # noqa: E402
from sinkprobe.scaleup.tasks import LongContextTask, study_config  # noqa: E402
from sinkprobe.vargap import Binder  # noqa: E402

DATA = ROOT / "data" / "wikitext103_validation.txt"


def influence(binder: Binder, t_len: int = 64, d: int = 8) -> np.ndarray:
    """M[t, s] = 1 if output t of the binder's added term depends on input s."""
    z = torch.randn(1, t_len, d, requires_grad=True)
    x = torch.zeros(1, t_len, d)
    term, _ = binder.mix_term(z, x)
    m = np.zeros((t_len, t_len), dtype=int)
    for t in range(t_len):
        g, = torch.autograd.grad(term[0, t].sum(), z, retain_graph=True)
        m[t] = (g[0].abs().sum(-1) > 0).numpy().astype(int)
    return m


@pytest.mark.parametrize("w", [2, 3, 4, 6, 8, 16, 32])
def test_causal_conv_reads_exactly_w_back(w):
    torch.manual_seed(0)
    b = Binder(8, 2, "conv", width=w)
    with torch.no_grad():
        b.conv.weight.copy_(torch.randn_like(b.conv.weight).abs() + 0.1)   # no zero taps
    m = influence(b)
    t = np.arange(64)
    want = ((t[:, None] - t[None, :] >= 0) & (t[:, None] - t[None, :] <= w - 1)).astype(int)
    assert (m == want).all()


def test_noncausal_conv_reads_the_future():
    """The positive control the paper keeps: a centred window sees t+1."""
    torch.manual_seed(0)
    b = Binder(8, 2, "conv", width=4, causal=False)
    with torch.no_grad():
        b.conv.weight.copy_(torch.randn_like(b.conv.weight).abs() + 0.1)
    m = influence(b)
    assert m[10, 11] == 1


def test_multi_taps_are_exactly_the_offsets():
    torch.manual_seed(0)
    b = Binder(8, 2, "multi", offsets=(1, 2, 4, 8, 16))
    with torch.no_grad():
        b.taps.copy_(torch.randn_like(b.taps).abs() + 0.1)
    m = influence(b)
    t = 40
    assert sorted(t - np.flatnonzero(m[t])) == [1, 2, 4, 8, 16]


@pytest.mark.parametrize("design", [d for d, s in DESIGNS.items()
                                    if s["bind"] == "conv" and s.get("causal", True)])
def test_reach_matches_receptive_field(design):
    """A key at p and its value at p+gap+1: the largest gap whose key lies inside the
    window read at the value is the reach the paper predicts, w - 2."""
    w = DESIGNS[design].get("width", 4)
    gaps_inside = [g for g in range(0, 64) if (g + 1) <= w - 1]
    measured = max(gaps_inside) if gaps_inside else None
    assert binder_reach(design) == (w - 2 if w >= 2 else None) == (
        measured if measured is not None else w - 2)


def test_key_and_value_sides():
    k_only, _ = build(ArchConfig(size="xs", design="bkf_conv4_konly"))
    v_only, _ = build(ArchConfig(size="xs", design="bkf_conv4_vonly"))
    for blk in k_only.blocks:
        if blk.kind == "S":
            assert blk.mix.bind_k.mode == "conv" and blk.mix.bind_v.mode == "none"
    for blk in v_only.blocks:
        if blk.kind == "S":
            assert blk.mix.bind_k.mode == "none" and blk.mix.bind_v.mode == "conv"


def test_frozen_binder_gets_no_gradient():
    model, _ = build(ArchConfig(size="xs", design="bkf_conv4_frozen"))
    frozen = [p for m in model.modules() if isinstance(m, Binder) for p in m.parameters()]
    assert frozen and all(not p.requires_grad for p in frozen)


@pytest.mark.skipif(not DATA.exists(), reason="needs the local validation text")
@pytest.mark.parametrize("kind", ["kv_vargap", "kv_shared"])
def test_item_positions_are_where_the_tokens_are(kind):
    windows = ByteWindows(str(DATA))
    task = LongContextTask(study_config(kind), windows)
    rng = np.random.default_rng(3)
    for _ in range(20):
        it = kv_item(task, 1024, rng)
        tok = it["tokens"]
        assert (tok[it["key_pos"]] == it["keys"]).all()
        assert (tok[it["value_pos"]] == it["values"]).all()
        assert (it["value_pos"] - it["key_pos"] == it["gaps"] + 1).all()
        a = it["asked"][0]
        assert tok[it["answer_pos"][0]] == it["keys"][a]
        assert tok[it["answer_pos"][0] + 1] == it["values"][a]
        if kind == "kv_vargap":
            assert np.isin(it["keys"], KEY_SYMBOLS).all()
            assert np.isin(it["values"], VAL_SYMBOLS).all()
    # identical to the item the scorer builds from the same random state
    b = task.build(1, 1024, np.random.default_rng(7))
    it = kv_item(task, 1024, np.random.default_rng(7))
    assert (b["tokens"][0].numpy() == it["tokens"]).all()
    a = it["asked"][0]
    assert int(b["key_pos"][0, 0]) == it["key_pos"][a]
    assert int(b["value_pos"][0, 0]) == it["value_pos"][a]


def _first_layer_output(model, seq):
    got = {}
    h = model.blocks[0].mix.register_forward_hook(lambda m, a, o: got.update(o=o[0]))
    with torch.no_grad():
        model(torch.tensor([seq]))
    h.remove()
    return got["o"][0, -1]


@pytest.mark.parametrize("design", ["bkf_conv4", "bkf_conv8", "bkf_conv4_frozen"])
def test_first_layer_is_blind_to_distance(design):
    """Proposition 1 of the paper, checked numerically on an untrained model.

    Each block sits between separators of length w-1, so moving a block moves its
    w-token windows without changing any of them. The first global layer sees the
    same multiset of windows, so its output at the last position must not change.
    """
    torch.manual_seed(0)
    model, _ = build(ArchConfig(size="xs", design=design))
    model.eval()
    w = DESIGNS[design]["width"]
    rng = np.random.default_rng(0)
    sep = [32] * (w - 1)
    b1, b2, b3 = (rng.integers(97, 123, size=6).tolist() for _ in range(3))
    filler = rng.integers(97, 123, size=40).tolist()
    tail = [257, 260]                                    # a query marker and a symbol
    near = [256] + sep + b1 + sep + filler + sep + b2 + sep + tail
    far = [256] + sep + b2 + sep + filler + sep + b1 + sep + tail
    other = [256] + sep + b3 + sep + filler + sep + b2 + sep + tail
    o_near, o_far = _first_layer_output(model, near), _first_layer_output(model, far)
    o_other = _first_layer_output(model, other)
    assert torch.allclose(o_near, o_far, atol=1e-5)
    assert not torch.allclose(o_near, o_other, atol=1e-5)    # the check can fail


def test_edit_adds_exactly_one_term():
    torch.manual_seed(0)
    b = Binder(8, 2, "conv", width=4)
    z = torch.randn(2, 30, 8)
    x = torch.zeros(2, 30, 8)
    base, _ = b.mix_term(z, x)
    plan = {"row": np.array([0, 1]), "src": np.array([3, 5]), "dst": np.array([20, 25])}
    offs = np.array([3, 3])
    wrapped = _edit(+1.0, plan, offs)(b, b.mix_term)
    out, _ = wrapped(z, x)
    want = base.clone()
    want[0, 20] += tap(b, 3) * z[0, 3]
    want[1, 25] += tap(b, 3) * z[1, 5]
    assert torch.allclose(out, want, atol=1e-6)
    diff = (out - base).abs().sum(-1)
    assert int((diff > 0).sum()) == 2                 # nothing else moved


def test_excise_removes_only_the_key():
    """Removing the key's term at the value equals recomputing with the key zeroed,
    at the value position."""
    torch.manual_seed(0)
    b = Binder(8, 2, "conv", width=4)
    z = torch.randn(1, 30, 8)
    x = torch.zeros(1, 30, 8)
    key, gap = 10, 1
    val = key + gap + 1
    plan = {"row": np.array([0]), "src": np.array([key]), "dst": np.array([val])}
    out, _ = _edit(-1.0, plan, np.array([gap + 1]))(b, b.mix_term)(z, x)
    z0 = z.clone()
    z0[0, key] = 0
    ref, _ = b.mix_term(z0, x)
    assert torch.allclose(out[0, val], ref[0, val], atol=1e-6)
