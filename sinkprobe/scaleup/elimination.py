"""Does a model answer past its window by ruling out the values it has already bound?

    python -m sinkprobe.scaleup.elimination --weights DIR --tags TAG [TAG ...] --text FILE

A pair past the window's edge cannot be looked up. It can still be answered if every
other value is visibly tied to some other key. With k of the twelve pairs past the edge,
the queried one among them, ruling out leaves k candidates, so accuracy should be 1/k,
whatever the distance. A lookup that really reaches further would not depend on k.

Runs on saved weights; a CPU is enough.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ..vargap import Binder
from .arch import ArchConfig, binder_reach, build
from .corpus import ByteWindows
from .evaluate import item_seed
from .mechanism import global_layers
from .review import _rate, kv_batch, predict
from .tasks import LongContextTask, study_config


class FixedGaps(LongContextTask):
    """The study task with the gap of every pair chosen by the caller.

    Pair 0 is always the queried one. far says how many pairs, pair 0 included, sit in
    the far range; the others sit in the near one.
    """

    def __init__(self, windows, far: int, far_range, near_range):
        super().__init__(study_config("kv_vargap"), windows)
        self.far, self.far_range, self.near_range = far, far_range, near_range

    def _kv(self, body_len, rng):
        task, n = self, self.cfg.n_pairs + self.cfg.n_decoys

        class Draw:
            """Passes every draw through except the gaps and the queried pair."""

            def __getattr__(self, name):
                return getattr(rng, name)

            def integers(self, low, high=None, size=None, **kw):
                if size == n:
                    gaps = rng.integers(task.near_range[0], task.near_range[1] + 1, size=n)
                    others = rng.permutation(np.arange(1, n))[:task.far - 1]
                    idx = np.concatenate([[0], others]).astype(int)
                    gaps[idx] = rng.integers(task.far_range[0], task.far_range[1] + 1,
                                             size=idx.size)
                    return gaps
                return rng.integers(low, high, size=size, **kw)

            def choice(self, a, size=None, replace=True, **kw):
                if isinstance(a, (int, np.integer)) and int(a) == task.cfg.n_pairs:
                    return np.array([0])
                return rng.choice(a, size=size, replace=replace, **kw)

        return super()._kv(body_len, Draw())


def accuracy(model, task, n_items, length=1024, batch=16, tag=""):
    rng = np.random.default_rng(item_seed("elimination", tag, length))
    hits, unbound, done = [], [], 0
    while done < n_items:
        n = min(batch, n_items - done)
        b = kv_batch(task, n, length, rng)
        want = b["tokens"][np.arange(n)[:, None], b["answer_pos"] + 1].ravel()
        p = predict(model, b["tokens"], b["answer_pos"], "cpu", False).ravel()
        hits.extend((p == want).astype(int))
        for i in range(n):
            far = b["gaps"][i] >= task.far_range[0]
            unbound.append(int(p[i] in set(b["values"][i][far].tolist())))
        done += n
    return {**_rate(hits), "answer_is_an_unbound_value": float(np.mean(unbound))}


@contextmanager
def key_binding_off(model, layers):
    got = [model.blocks[i].mix.bind_k for i in layers]
    for b in got:
        assert isinstance(b, Binder)
        b.enabled = False
    try:
        yield
    finally:
        for b in got:
            b.enabled = True


def load(path: Path, design: str, size: str = "s"):
    model, _ = build(ArchConfig(size=size, design=design))
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in state.items()})
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--design", default="bkf_conv16")
    ap.add_argument("--text", required=True)
    ap.add_argument("--items", type=int, default=256)
    ap.add_argument("--out", default="elimination.json")
    a = ap.parse_args()
    windows, reach = ByteWindows(a.text), binder_reach(a.design)
    out = {}
    for tag in a.tags:
        model = load(Path(a.weights) / f"{tag}.weights.pt", a.design)
        rec = {"reach": reach, "by_k": {}, "by_distance": {}, "by_gap": {}, "layers": {}}
        with torch.no_grad():
            for k in (1, 2, 3, 4, 6, 12):
                t = FixedGaps(windows, k, (reach + 1, reach + 2), (1, reach))
                rec["by_k"][k] = accuracy(model, t, a.items, tag=f"k{k}")
            for lo, hi in ((17, 24), (25, 40), (41, 64)):
                t = FixedGaps(windows, 1, (lo, hi), (1, reach))
                rec["by_distance"][f"{lo}-{hi}"] = accuracy(model, t, a.items, tag=f"d{lo}")
            for g in range(reach - 1, 41):
                # every pair sits at the same gap, so there is nothing to rule out
                t = FixedGaps(windows, 12, (g, g), (g, g))
                rec["by_gap"][g] = accuracy(model, t, a.items // 4, tag=f"g{g}")["em"]
            for i in global_layers(model):
                with key_binding_off(model, [i]):
                    rec["layers"][f"L{i}_keys_off"] = {
                        "inside": accuracy(model, FixedGaps(windows, 12, (1, reach), (1, reach)),
                                           a.items, tag="in")["em"],
                        "just_past": accuracy(model, FixedGaps(windows, 12, (reach + 1, reach + 2),
                                                               (1, reach)), a.items, tag="out")["em"]}
        out[tag] = rec
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(tag, flush=True)
        print("  1/k test   ", {k: (round(v["em"], 2), round(1 / k, 2), round(v["answer_is_an_unbound_value"], 2)) for k, v in rec["by_k"].items()})
        print("  k=1 far off", {k: round(v["em"], 2) for k, v in rec["by_distance"].items()})
        print("  by gap     ", {g: round(v, 2) for g, v in rec["by_gap"].items()})
        print("  key side off", rec["layers"], flush=True)


if __name__ == "__main__":
    main()
