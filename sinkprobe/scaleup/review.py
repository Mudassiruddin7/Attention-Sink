"""The tests a review of the first draft asked for, run at test time on a trained model.

The draft showed that a binder of width w gives a lookup that stops at gap w-2. A
reviewer asked for five more things, each of which needs the trained weights, so they
run at the end of a run rather than afterwards:

    side_knockout       switch off the key side or the value side of the binding alone.
                        The account predicts an asymmetry: a forward lookup needs the
                        key carried into the value's position, so the key side carries
                        it and the value side does not.
    patch_controls      the cross-item patch with its controls: a patch from the same
                        item (must change nothing), and patches of the key side or the
                        value side alone.
    surgery             remove only the key's term from the value position, inside the
                        window, against removing a filler token's term from the same
                        position; then, beyond the window, add the key's term to the value
                        position, add a different key's term instead, or add the queried
                        key's term to another pair's value. The last one redirects the
                        lookup if the binding alone decides what is retrieved.
    load_sweep          hold the distance fixed and change how many pairs compete, which
                        separates the window's edge from interference between pairs, and
                        record how often a wrong answer is still one of the values present.
    key_probe           whether the key can be read off the bound key vector at the value
                        position, inside and beyond the window, by a linear probe. This
                        says whether the information is there, which is a different
                        question from whether the model learned to use it.

Nothing trains and nothing is left behind: every switch is undone in a finally block.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..vargap import Binder, wilson
from .corpus import BOS, QRY, SEP, ByteWindows
from .evaluate import item_seed
from .mechanism import binders, global_layers, mcnemar
from .tasks import LongContextTask, gap_band_config, study_config
from .train import _autocast

KV_KINDS = ("kv_vargap", "kv_shared", "kv_multikey")


# ------------------------------------------------------------------ items with every pair
def kv_item(task: LongContextTask, length: int, rng: np.random.Generator) -> Dict:
    """One item laid out exactly as LongContextTask._one lays it out, but with the
    position of every pair kept, not only the queried one."""
    c = task.cfg
    if c.kind not in KV_KINDS:
        raise ValueError(f"kv_item needs one of {KV_KINDS}, got {c.kind}")
    qb, n_q = task.query_block(), task.n_scored()
    body_len = length - 1 - n_q * qb
    item = task._kv(body_len, rng)
    n_total = c.n_pairs + c.n_decoys
    seq = np.zeros(length, dtype=np.int64)
    seq[0] = BOS
    seq[1:1 + body_len] = item["body"]
    key_pos = np.array([1 + int(item["where"][i]) for i in range(n_total)], dtype=np.int64)
    gaps = np.asarray(item["gaps"], dtype=np.int64)
    val_pos = key_pos + gaps + 1
    base = 1 + body_len
    ans = []
    for qi, p in enumerate(item["asked"]):
        o = base + qi * qb
        seq[o] = QRY
        seq[o + 1] = item["keys"][int(p)]
        seq[o + 2] = item["values"][int(p)]
        ans.append(o + 1)
    return {"tokens": seq, "answer_pos": np.asarray(ans, dtype=np.int64),
            "asked": np.asarray(item["asked"], dtype=np.int64),
            "key_pos": key_pos, "value_pos": val_pos,
            "keys": np.asarray(item["keys"], dtype=np.int64),
            "values": np.asarray(item["values"], dtype=np.int64), "gaps": gaps}


def kv_batch(task: LongContextTask, n: int, length: int, rng: np.random.Generator) -> Dict:
    items = [kv_item(task, length, rng) for _ in range(n)]
    return {k: np.stack([it[k] for it in items]) for k in items[0]}


@torch.no_grad()
def predict(model, tokens: np.ndarray, answer_pos: np.ndarray, device: str,
            amp: bool) -> np.ndarray:
    """The model's answer at every query, markers excluded as in evaluate.score."""
    tok = torch.from_numpy(tokens).to(device)
    with _autocast(device, amp):
        logits, _ = model(tok)
    logits = logits.float()
    logits[..., [BOS, QRY, SEP]] = -float("inf")
    pos = torch.from_numpy(answer_pos).to(device)
    pred = logits.gather(1, pos[..., None].expand(-1, -1, logits.size(-1))).argmax(-1)
    return pred.cpu().numpy()


def _rate(hits: Sequence[int]) -> Dict:
    k, n = int(sum(hits)), len(hits)
    lo, hi = wilson(k, n) if n else (0.0, 0.0)
    return {"em": k / max(1, n), "n": n, "lo": lo, "hi": hi}


# ------------------------------------------------------------------ switches
@contextmanager
def side_off(model, side: str):
    """Silence the key-side or the value-side binders only."""
    got = []
    for m in model.modules():
        if hasattr(m, "bind_k") and hasattr(m, "bind_v"):
            b = m.bind_k if side == "k" else m.bind_v
            if isinstance(b, Binder) and b.mode != "none":
                got.append(b)
    for b in got:
        b.enabled = False
    try:
        yield len(got)
    finally:
        for b in got:
            b.enabled = True


def _side_of(model) -> Dict[int, str]:
    """id(binder) -> 'k' or 'v'."""
    out = {}
    for m in model.modules():
        if hasattr(m, "bind_k") and hasattr(m, "bind_v"):
            out[id(m.bind_k)] = "k"
            out[id(m.bind_v)] = "v"
    return out


@contextmanager
def wrapped_terms(model, fn):
    """Replace every binder's mix_term by fn(binder, original)."""
    got = binders(model)
    try:
        for b in got:
            orig = b.mix_term
            b.mix_term = fn(b, orig)
        yield got
    finally:
        for b in got:
            b.__dict__.pop("mix_term", None)


def tap(binder: Binder, offset: int) -> torch.Tensor:
    """The per-channel weight a conv binder gives the token `offset` positions back.

    nn.Conv1d with left padding w-1, truncated to the first T outputs, computes
    out[t] = sum_i W[:, 0, i] * z[t - (w - 1) + i], so offset j sits at index w-1-j.
    """
    w = binder.width
    if not 0 <= offset <= w - 1:
        raise ValueError(f"offset {offset} outside a width-{w} window")
    return binder.conv.weight[:, 0, w - 1 - offset]


# ------------------------------------------------------------------ 1. side knockout
def band_tasks(kind: str, windows: ByteWindows, reach: Optional[int],
               gap_max: int = 16) -> Dict[str, LongContextTask]:
    """Items drawn inside the window and beyond it separately, so a width-4 window is
    not left with an eighth of the sample."""
    if reach is None or reach < 1:
        return {"all": LongContextTask(study_config(kind, gap_max=gap_max), windows)}
    out = {"in": LongContextTask(gap_band_config(kind, 1, min(reach, gap_max)), windows)}
    if reach < gap_max:
        out["beyond"] = LongContextTask(gap_band_config(kind, reach + 1, gap_max), windows)
    return out


def side_knockout(model, tasks: Dict[str, LongContextTask], length: int, n_items: int,
                  device: str, amp: bool = True, batch: int = 16,
                  seed_tag: str = "review-side") -> Dict:
    """Intact, key side off, value side off, on the same items, per band."""
    out: Dict = {}
    model.eval()
    try:
        for band, task in tasks.items():
            seed = item_seed(seed_tag, task.cfg.kind, band, length)
            res: Dict[str, List[int]] = {}
            for cond, side in (("intact", None), ("k_off", "k"), ("v_off", "v")):
                rng = np.random.default_rng(seed)
                hits: List[int] = []
                done, usable = 0, True
                while done < n_items:
                    n = min(batch, n_items - done)
                    b = kv_batch(task, n, length, rng)
                    if side is None:
                        pred = predict(model, b["tokens"], b["answer_pos"], device, amp)
                    else:
                        with side_off(model, side) as k:
                            if k == 0:
                                usable = False
                                break
                            pred = predict(model, b["tokens"], b["answer_pos"], device, amp)
                    want = b["tokens"][np.arange(n)[:, None], b["answer_pos"] + 1]
                    hits.extend(int(x) for x in (pred == want).flatten())
                    done += n
                if usable:
                    res[cond] = hits
            out[band] = {c: _rate(h) for c, h in res.items()}
            for c in ("k_off", "v_off"):
                if c in res:
                    out[band][c]["paired"] = mcnemar(res["intact"], res[c])
    finally:
        model.train()
    return out


# ------------------------------------------------------------------ 2. patch controls
@torch.no_grad()
def patch_controls(model, tasks: Dict[str, LongContextTask], length: int, n_items: int,
                   device: str, amp: bool = True, batch: int = 16,
                   seed_tag: str = "review-patch") -> Dict:
    """Self-patch, and cross-item patches of the key side, the value side, or both."""
    got = binders(model)
    if not got:
        return {"skipped": "no binder in this design"}
    sides = _side_of(model)
    conds = {"self_both": ("self", "kv"), "cross_both": ("cross", "kv"),
             "cross_k": ("cross", "k"), "cross_v": ("cross", "v")}
    captured: Dict[int, torch.Tensor] = {}

    def capturing(binder, orig):
        def wrapper(z, x, collect=False):
            term, off = orig(z, x, collect=collect)
            captured[id(binder)] = term.detach()
            return term, off
        return wrapper

    out: Dict = {}
    model.eval()
    try:
        for band, task in tasks.items():
            rng = np.random.default_rng(item_seed(seed_tag, task.cfg.kind, band, length))
            base: List[int] = []
            hits = {c: [] for c in conds}
            done = 0
            while done < n_items:
                n = min(batch, n_items - done)
                b = kv_batch(task, n, length, rng)
                want = b["tokens"][np.arange(n)[:, None], b["answer_pos"] + 1]
                pred = predict(model, b["tokens"], b["answer_pos"], device, amp)
                base.extend(int(x) for x in (pred == want).flatten())
                for c, (src, which) in conds.items():
                    tokens = (b["tokens"] if src == "self"
                              else np.roll(b["tokens"], 1, axis=0))
                    captured.clear()
                    with wrapped_terms(model, capturing):
                        predict(model, tokens, b["answer_pos"], device, amp)
                    for bd in got:
                        if sides.get(id(bd)) in which:
                            bd.patch = captured[id(bd)]
                    try:
                        pred = predict(model, b["tokens"], b["answer_pos"], device, amp)
                    finally:
                        for bd in got:
                            bd.patch = None
                    hits[c].extend(int(x) for x in (pred == want).flatten())
                done += n
            out[band] = {"intact": _rate(base)}
            for c, h in hits.items():
                out[band][c] = {**_rate(h), "paired": mcnemar(base, h),
                                "identical_to_intact": float(np.mean(
                                    [x == y for x, y in zip(h, base)]))}
    finally:
        for bd in got:
            bd.patch = None
        model.train()
    return out


# ------------------------------------------------------------------ 3. surgery
def _edit(sign: float, plan: Dict[str, np.ndarray], offsets: np.ndarray):
    """A mix_term wrapper adding sign * tap(offset) * z[src] at dst, per batch row."""
    rows = torch.from_numpy(plan["row"])
    src = torch.from_numpy(plan["src"])
    dst = torch.from_numpy(plan["dst"])

    def make(binder, orig):
        def wrapper(z, x, collect=False):
            term, off = orig(z, x, collect=collect)
            term = term.clone()
            r, s, d = rows.to(z.device), src.to(z.device), dst.to(z.device)
            for j in sorted(set(int(o) for o in offsets)):
                m = torch.from_numpy(offsets == j).to(z.device)
                if not bool(m.any()):
                    continue
                c = tap(binder, j).to(term.dtype)
                term[r[m], d[m]] = term[r[m], d[m]] + sign * c * z[r[m], s[m]]
            return term, off
        return wrapper
    return make


@torch.no_grad()
def surgery(model, windows: ByteWindows, kind: str, device: str, reach: Optional[int],
            length: int = 4096, n_items: int = 128, amp: bool = True, batch: int = 16,
            beyond_bands: Sequence[Tuple[int, int]] = ((3, 16), (17, 24), (25, 40),
                                                       (41, 64))) -> Dict:
    """Necessity and sufficiency of the key's term at the value position.

    Inside the window: remove only the key's term from the queried value's position,
    against removing the term of the filler token just before the value (offset 1, which
    is never the key once the gap is at least 1).

    Beyond the window: add the key's term at the offset the binder's edge uses
    (offset w-1, the last one inside the window) to

        inject_own     the queried pair's own value: the lookup should come back,
                       at distances the model never trained on included;
        inject_other   the queried pair's value, but the term of a different key: the
                       control for "any edit at that position helps";
        redirect       another pair's value: if the binding alone decides what is
                       retrieved, the answer becomes that other pair's value.
    """
    got = binders(model)
    if not got or any(b.mode != "conv" for b in got):
        return {"skipped": "needs conv binders"}
    if reach is None or reach < 1:
        return {"skipped": "no window to test"}
    w = got[0].width
    edge_offset = w - 1
    model.eval()
    out: Dict = {"reach": reach, "edge_offset": edge_offset}
    try:
        # -------- inside the window
        task = LongContextTask(gap_band_config(kind, 1, reach), windows)
        if task.required_length() <= length:
            rng = np.random.default_rng(item_seed("review-surgery-in", kind, length))
            res = {"intact": [], "excise_key": [], "excise_filler": []}
            done = 0
            while done < n_items:
                n = min(batch, n_items - done)
                b = kv_batch(task, n, length, rng)
                a = b["asked"][:, 0]
                idx = np.arange(n)
                kp, vp, g = b["key_pos"][idx, a], b["value_pos"][idx, a], b["gaps"][idx, a]
                want = b["tokens"][idx[:, None], b["answer_pos"] + 1]
                res["intact"].extend((predict(model, b["tokens"], b["answer_pos"], device,
                                              amp) == want).flatten().astype(int))
                plans = {"excise_key": ({"row": idx, "src": kp, "dst": vp}, g + 1),
                         "excise_filler": ({"row": idx, "src": vp - 1, "dst": vp},
                                           np.ones(n, dtype=np.int64))}
                for c, (plan, offs) in plans.items():
                    with wrapped_terms(model, _edit(-1.0, plan, offs)):
                        p = predict(model, b["tokens"], b["answer_pos"], device, amp)
                    res[c].extend((p == want).flatten().astype(int))
                done += n
            out["inside"] = {c: _rate(h) for c, h in res.items()}
            for c in ("excise_key", "excise_filler"):
                out["inside"][c]["paired"] = mcnemar(res["intact"], res[c])
        # -------- beyond the window
        out["beyond"] = {}
        for lo, hi in beyond_bands:
            lo = max(lo, reach + 1)
            if lo > hi:
                continue
            task = LongContextTask(gap_band_config(kind, lo, hi), windows)
            if task.required_length() > length:
                out["beyond"][f"{lo}-{hi}"] = {"skipped": "too long"}
                continue
            rng = np.random.default_rng(item_seed("review-surgery-out", kind, lo, hi,
                                                  length))
            res = {"intact": [], "inject_own": [], "inject_other": [],
                   "redirect_to_other": [], "redirect_still_own": [],
                   "intact_in_context": []}
            done = 0
            while done < n_items:
                n = min(batch, n_items - done)
                b = kv_batch(task, n, length, rng)
                n_pairs = b["keys"].shape[1]
                a = b["asked"][:, 0]
                idx = np.arange(n)
                # a second pair per item, never the queried one
                other = (a + 1 + rng.integers(0, n_pairs - 1, size=n)) % n_pairs
                kp_a, vp_a = b["key_pos"][idx, a], b["value_pos"][idx, a]
                kp_o, vp_o = b["key_pos"][idx, other], b["value_pos"][idx, other]
                want = b["tokens"][idx[:, None], b["answer_pos"] + 1].ravel()
                val_o = b["values"][idx, other]
                offs = np.full(n, edge_offset, dtype=np.int64)
                p0 = predict(model, b["tokens"], b["answer_pos"], device, amp).ravel()
                res["intact"].extend((p0 == want).astype(int))
                res["intact_in_context"].extend(
                    int(p0[i] in set(b["values"][i].tolist())) for i in range(n))
                with wrapped_terms(model, _edit(+1.0, {"row": idx, "src": kp_a,
                                                       "dst": vp_a}, offs)):
                    p = predict(model, b["tokens"], b["answer_pos"], device, amp).ravel()
                res["inject_own"].extend((p == want).astype(int))
                with wrapped_terms(model, _edit(+1.0, {"row": idx, "src": kp_o,
                                                       "dst": vp_a}, offs)):
                    p = predict(model, b["tokens"], b["answer_pos"], device, amp).ravel()
                res["inject_other"].extend((p == want).astype(int))
                with wrapped_terms(model, _edit(+1.0, {"row": idx, "src": kp_a,
                                                       "dst": vp_o}, offs)):
                    p = predict(model, b["tokens"], b["answer_pos"], device, amp).ravel()
                res["redirect_to_other"].extend((p == val_o).astype(int))
                res["redirect_still_own"].extend((p == want).astype(int))
                done += n
            band = {c: _rate(h) for c, h in res.items()}
            band["inject_own"]["paired"] = mcnemar(res["intact"], res["inject_own"])
            band["inject_other"]["paired"] = mcnemar(res["intact"], res["inject_other"])
            out["beyond"][f"{lo}-{hi}"] = band
    finally:
        model.train()
    return out


# ------------------------------------------------------------------ 4. load sweep
@torch.no_grad()
def load_sweep(model, windows: ByteWindows, kind: str, device: str, reach: Optional[int],
               length: int = 4096, n_items: int = 128, amp: bool = True, batch: int = 16,
               totals: Sequence[int] = (4, 12, 24, 48), gap_max: int = 16) -> Dict:
    """Accuracy against the number of competing pairs, at a fixed distance band."""
    if kind not in KV_KINDS:
        return {"skipped": f"{kind} is not a key-value task"}
    bands = []
    if reach is not None and reach >= 1:
        bands.append(("inside", 1, reach))
        if reach < gap_max:
            bands.append(("beyond", reach + 1, gap_max))
    else:
        bands.append(("all", 1, gap_max))
    model.eval()
    out = {"reach": reach, "cells": []}
    try:
        for name, lo, hi in bands:
            for total in totals:
                cfg = gap_band_config(kind, lo, hi)
                cfg.n_decoys = total // 3
                cfg.n_pairs = total - cfg.n_decoys
                task = LongContextTask(cfg, windows)
                if task.required_length() > length:
                    out["cells"].append({"band": name, "pairs": total, "skipped": "too long"})
                    continue
                rng = np.random.default_rng(item_seed("review-load", kind, lo, hi, total))
                hits, present = [], []
                done = 0
                while done < n_items:
                    n = min(batch, n_items - done)
                    b = kv_batch(task, n, length, rng)
                    idx = np.arange(n)
                    want = b["tokens"][idx[:, None], b["answer_pos"] + 1].ravel()
                    p = predict(model, b["tokens"], b["answer_pos"], device, amp).ravel()
                    hits.extend((p == want).astype(int))
                    present.extend(int(p[i] in set(b["values"][i].tolist())) for i in range(n))
                    done += n
                out["cells"].append({"band": name, "lo": lo, "hi": hi, "pairs": total,
                                     **_rate(hits), "answer_in_context": float(np.mean(present)),
                                     "guess_bound": 1.0 / total})
    finally:
        model.train()
    return out


# ------------------------------------------------------------------ 5. key probe
@torch.no_grad()
def key_probe(model, task: LongContextTask, length: int, n_items: int, device: str,
              reach: Optional[int], amp: bool = True, batch: int = 16, ridge: float = 1.0,
              seed_tag: str = "review-probe") -> Dict:
    """Can a linear readout recover which key a value belongs to, from the first global
    layer's key vector at the value position? Read before and after the binder."""
    layers = global_layers(model)
    if not layers:
        return {"skipped": "no global layer"}
    attn = model.blocks[layers[0]].mix
    if not hasattr(attn, "bind_k"):
        return {"skipped": "first global layer has no binder slot"}
    grabbed: Dict[str, torch.Tensor] = {}

    def hook(_m, args, output):
        grabbed["pre"] = args[0].detach().float()
        grabbed["post"] = output[0].detach().float()

    handle = attn.bind_k.register_forward_hook(hook)
    feats = {"pre": [], "post": []}
    labels, gaps, item_ids = [], [], []
    model.eval()
    try:
        rng = np.random.default_rng(item_seed(seed_tag, task.cfg.kind, length))
        done = 0
        while done < n_items:
            n = min(batch, n_items - done)
            b = kv_batch(task, n, length, rng)
            predict(model, b["tokens"], b["answer_pos"], device, amp)
            vp = torch.from_numpy(b["value_pos"]).to(device)          # (n, pairs)
            for k in ("pre", "post"):
                z = grabbed[k]
                feats[k].append(z.gather(1, vp[..., None].expand(-1, -1, z.size(-1)))
                                .reshape(-1, z.size(-1)).cpu().numpy())
            labels.append(b["keys"].reshape(-1))
            gaps.append(b["gaps"].reshape(-1))
            item_ids.append(np.repeat(np.arange(done, done + n), b["keys"].shape[1]))
            done += n
    finally:
        handle.remove()
        model.train()
    y = np.concatenate(labels)
    g = np.concatenate(gaps)
    items = np.concatenate(item_ids)
    classes = np.unique(y)
    Y = (y[:, None] == classes[None, :]).astype(np.float64)
    train = items < n_items // 2
    test = ~train
    bound = -1 if reach is None else reach
    out = {"reach": reach, "n_train": int(train.sum()), "n_test": int(test.sum()),
           "chance": 1.0 / len(classes)}
    for k in ("pre", "post"):
        X = np.concatenate(feats[k]).astype(np.float64)
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
        X = (X - mu) / sd
        Xt = X[train]
        W = np.linalg.solve(Xt.T @ Xt + ridge * np.eye(X.shape[1]), Xt.T @ Y[train])
        hit = (classes[(X[test] @ W).argmax(1)] == y[test]).astype(int)
        gt = g[test]
        out[k] = {"in": _rate(hit[gt <= bound].tolist()),
                  "beyond": _rate(hit[gt > bound].tolist())}
    return out


# ------------------------------------------------------------------ all of it
def probe_review(model, windows: ByteWindows, kind: str, length: int, device: str,
                 reach: Optional[int], n_items: int = 256, band_length: int = 4096,
                 band_items: int = 128, gap_max: int = 16, amp: bool = True,
                 verbose: bool = True) -> Dict:
    """Every test above on one model. One failing test is recorded, not fatal."""
    if kind not in KV_KINDS:
        return {"skipped": f"{kind} is not a symbol key-value task"}
    task = LongContextTask(study_config(kind, gap_max=gap_max), windows)
    if task.required_length() > length:
        return {"skipped": f"{kind} needs {task.required_length()} tokens"}
    out: Dict = {"kind": kind, "length": length, "reach": reach}
    bands = band_tasks(kind, windows, reach, gap_max=gap_max)
    per_band = max(32, n_items // 2)
    steps = [
        ("side_knockout", lambda: side_knockout(model, bands, length, per_band, device,
                                                amp=amp)),
        ("patch_controls", lambda: patch_controls(model, bands, length, per_band, device,
                                                  amp=amp)),
        ("surgery", lambda: surgery(model, windows, kind, device, reach,
                                    length=band_length, n_items=band_items, amp=amp)),
        ("load_sweep", lambda: load_sweep(model, windows, kind, device, reach,
                                          length=band_length, n_items=band_items,
                                          amp=amp, gap_max=gap_max)),
        ("key_probe", lambda: key_probe(model, task, length, max(128, n_items // 2),
                                        device, reach, amp=amp)),
    ]
    for name, fn in steps:
        if verbose:
            print(f"  review: {name}", flush=True)
        try:
            out[name] = fn()
        except Exception as exc:                      # recorded, so the run still lands
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            if verbose:
                print(f"    failed: {out[name]['error']}", flush=True)
    return out
