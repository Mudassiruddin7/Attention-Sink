# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
#     "pyarrow",
#     "huggingface-hub",
#     "torch>=2.6",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# ///
"""Does the edge follow the window at widths 24 and 32?

Press Run all and leave it. Nothing waits for input after the token. Results go to the
same dataset folder as the binder-range runs, so the analysis scripts read both.
"""

import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        # Wider windows

        A binder of width `w` lets a one-layer lookup bridge a key-value gap of at most
        `w - 2`. Widths 4, 6, 8 and 16 stop where that says. Widths 24 and 32 have never
        learned the lookup at all: 0 of 8 at 300M tokens on gaps up to 16, and 0 of 8 with
        the gaps widened to 40 half way through 600M. Wider windows learn later (width 4
        at about 100 to 250M tokens, width 16 at 250 to 450M), so the fixed widening point
        came before either had learned anything.

        Three tests, each with its prediction written down before it runs.

        | Tier | What changes | Prediction |
        |---|---|---|
        | 13 | Width-16 runs that learned (seeds 2, 3, 4, 7) are widened to 24 and 32. The new taps start at zero, so the model starts out computing exactly what it did before. Then 300M tokens on gaps up to 40. Width 16 trained the same way is the control. | edges at 22 and 30; the control stays at 14 |
        | 14 | Widths 24 and 32 from scratch, 1.2B tokens. Gaps widen to 40 only once a run answers the pairs inside its window. | any run that learns stops at 22 or 30 |
        | 15 | Width 4 the same way, four more seeds. | edge at 2 |

        Tier 13 is the main one. Each parent gives three children that share its weights
        and its data and differ only in the window, so a moved edge can only be the window.
        A child that answers past `w - 2` would have to be using the second global layer;
        the layer ablations in every record say whether it is.

        Growing a trained model with the new weights at zero follows the function-preserving
        growth of Net2Net (Chen et al., 2016). Widening the gaps only once the run is ready
        is the competence-based pacing of Platanios et al. (2019).
        """
    )
    return


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    import torch

    REPO_URL = "https://github.com/Mudassiruddin7/Attention-Sink"
    BRANCH = "binder-range"
    _repo = Path("Attention-Sink")
    if not Path("sinkprobe").exists():
        # a folder kept across sessions can come back without its .git; clone it again
        if _repo.exists() and not (_repo / ".git").exists():
            shutil.rmtree(_repo)
        if not _repo.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH,
                            REPO_URL + ".git", str(_repo)], check=True)
        else:
            try:
                subprocess.run(["git", "-C", str(_repo), "fetch", "--depth", "1",
                                "origin", BRANCH], check=True)
                subprocess.run(["git", "-C", str(_repo), "checkout", "--force",
                                "FETCH_HEAD"], check=True)
            except subprocess.CalledProcessError as exc:
                print(f"could not refresh the clone (exit {exc.returncode}); using the "
                      f"code already on disk", flush=True)
    root = (Path(".") if Path("sinkprobe").exists() else _repo).resolve()
    if not (root / "sinkprobe" / "scaleup" / "train.py").exists():
        raise RuntimeError(f"no sinkprobe/scaleup/train.py under {root}; this notebook "
                           f"needs the {BRANCH} branch of {REPO_URL}")

    def use_repo():
        """Put the clone on the import path. Cells that import take this as an argument,
        so marimo runs the clone first."""
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        return root

    use_repo()
    from sinkprobe.scaleup import corpus, runner
    from sinkprobe.scaleup.train import load_grown as _check  # noqa: F401  needs the new code

    OUT = (Path.cwd() / "results_range").resolve()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)

    SEQ_LEN, BATCH = 1024, 16
    STEPS = 300_000_000 // (SEQ_LEN * BATCH)        # the unit the pricing cell quotes
    GATE_STEPS, GATE_THRESHOLD = 10_000, 0.5
    # Stop starting runs this far into a session. Running ones checkpoint and upload as
    # they go, and pick up where they stopped when the notebook is run again.
    SESSION_HOURS = 8.0
    # The card is saturated at about 200k tokens a second in all from four runs up, and a
    # run of this size peaks at 4.5 GB, so seven at once costs nothing in throughput.
    CONCURRENCY = 7
    TASKS = ["kv_vargap", "kv_multikey", "multi_hop", "freq_sym", "span_copy"]
    TRAIN_QUERIES, EVAL_ITEMS, BAND_ITEMS = 8, 512, 384
    EVAL_LENGTHS = [SEQ_LEN, 4096, 16384]
    # Cut on both sides of every predicted edge: 2, 14, 22 and 30. All pairs of an item
    # sit in one band, so past the edge there is nothing for a model to rule out.
    EDGE_BANDS = [[1, 1], [2, 2], [3, 3], [4, 14], [15, 20], [21, 22], [23, 24],
                  [25, 28], [29, 30], [31, 32], [33, 40], [41, 64]]
    # Answer this share of the pairs inside the window, twice running, before the gaps
    # widen. Learning is abrupt, so the check fires within a few million tokens of it.
    WIDEN_ON = 0.8

    TIERS = [13, 14, 15]

    def block(tier, name, designs, seeds, tokens, parent=None, lr=0.0, widen="now"):
        return {"tier": tier, "name": name, "designs": designs, "seeds": seeds,
                "tokens": tokens, "parent": parent, "lr": lr, "widen": widen}

    PLAN = [
        # --- tier 13: same weights, same data, only the window differs ------------
        # Parents are the four width-16 runs that stop at 14 with a one-layer lookup.
        # Seed 1 is left out because it already reaches past its edge through the
        # second global layer, seed 5 because its lookup needs the value side too, and
        # seeds 0 and 6 because they never learned. The rate is half the original peak,
        # warmed up again: the parent ended its schedule at a tenth of it.
        block(13, "EA grown from width 16", ["bkf_conv16", "bkf_conv24", "bkf_conv32"],
              [2, 3, 4, 7], 300_000_000, parent="s_bkf_conv16_s{seed}_600M", lr=1e-3),
        # --- tier 14: wide windows from scratch, widened when ready ---------------
        block(14, "EB width 24 and 32, from scratch", ["bkf_conv32", "bkf_conv24"],
              [4, 5], 1_200_000_000, widen="ready"),
        # --- tier 15: width 4 on the same schedule, more seeds --------------------
        block(15, "EC width 4, from scratch", ["bkf_conv4"], [2, 3, 4, 5],
              600_000_000, widen="ready"),
    ]
    PLAN = [b for b in PLAN if b["tier"] in TIERS]

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if gpu == "cpu":
        print("!" * 72)
        print("No GPU. Attach one with the notebook specs button in the header, then")
        print("run all again. The cells below will not start a run on the CPU.")
        print("!" * 72)
    print(f"device   : {gpu}")
    print(f"code     : {root}")
    print(f"results  : {OUT}")
    for _b in PLAN:
        print(f"  t{_b['tier']} {_b['name']:34s} {len(_b['designs'])}x{len(_b['seeds'])}"
              f"  {_b['tokens'] // 1_000_000}M"
              + (f"  from {_b['parent']}" if _b["parent"] else "  from scratch"))
    return (BAND_ITEMS, BATCH, CONCURRENCY, EDGE_BANDS, EVAL_ITEMS, EVAL_LENGTHS,
            GATE_STEPS, GATE_THRESHOLD, OUT, PLAN, Path, SEQ_LEN, SESSION_HOURS, STEPS,
            TASKS, TRAIN_QUERIES, WIDEN_ON, corpus, gpu, json, os, root, runner, shutil,
            subprocess, sys, time, torch, use_repo)


@app.cell
def _(mo):
    token_input = mo.ui.text(
        label="Hugging Face token (write access to the dataset)",
        kind="password", full_width=True,
        placeholder="paste here, or leave empty if HF_TOKEN is already set")
    token_input
    return (token_input,)


@app.cell
def _(OUT, corpus, json):
    corpus_cfg = {"name": "wikitext103", "cache": str(OUT / "corpus"), "shards": 1}
    corpus_meta = corpus.ensure_corpus(corpus.CorpusConfig(**corpus_cfg), verbose=True)
    print(json.dumps({k: v for k, v in corpus_meta.items() if k != "sha1_head"}, indent=2))
    return (corpus_cfg, corpus_meta)


@app.cell
def _(OUT, mo, os, token_input, use_repo):
    """Where finished runs go, and what earlier sessions already finished."""
    use_repo()
    from sinkprobe.scaleup.persist import make_store as _make_store

    _nl = chr(10)
    _typed = (token_input.value or "").strip()
    if _typed:
        os.environ["HF_TOKEN"] = _typed          # the worker processes inherit this
    STORE = {"kind": "all", "hf_repo": "mudassiruddin7/scaleup",
             "gh_repo": "Mudassiruddin7/Attention-Sink", "prefix": "binder_range"}
    store = _make_store(**STORE)
    mo.stop(not store.enabled, mo.md(_nl.join([
        "## Waiting for the token", "",
        "The server deletes what a run writes when the session ends, so nothing below "
        "runs until there is somewhere to keep the results. Paste a token above and the "
        "runs start on their own. The token is never written to this notebook."])))
    restored = store.sync_down(OUT)
    tidied = store.tidy()
    mo.md(_nl.join(["## Keeping the results", "", f"{store.describe()}.", "",
                    f"Records recovered from earlier sessions: **{len(restored)}**, "
                    f"leftover files cleared: **{len(tidied)}**."]))
    return (STORE, restored, store)


@app.cell
def _(GATE_STEPS, GATE_THRESHOLD, OUT, corpus_meta, json, runner, store, torch):
    """The learnability gate from the main notebook. Its result is in the dataset, so a
    session that restored it does not run it again."""
    _gate_path = OUT / "_gate.json"
    if _gate_path.exists():
        gate_result = json.loads(_gate_path.read_text(encoding="utf-8"))
    else:
        gate_result = runner.gate("cuda" if torch.cuda.is_available() else "cpu",
                                  corpus_meta, steps=GATE_STEPS,
                                  threshold=GATE_THRESHOLD, seq_len=192, verbose=True)
        _gate_path.write_text(json.dumps(gate_result), encoding="utf-8")
        store.put(_gate_path)
    print(f"gate passed: {gate_result['passed']}")
    return (gate_result,)


@app.cell
def _(BAND_ITEMS, BATCH, EDGE_BANDS, EVAL_ITEMS, EVAL_LENGTHS, OUT, PLAN, SEQ_LEN,
      STORE, TASKS, TRAIN_QUERIES, WIDEN_ON, corpus_cfg, gate_result, gpu, mo, restored):
    """One job specification per run. Nothing is trained here."""
    def _spec(b, design, seed):
        steps = b["tokens"] // (SEQ_LEN * BATCH)
        width = int(design.removeprefix("bkf_conv"))
        if b["parent"]:
            parent_tag = b["parent"].format(seed=seed)
            tag = f"s_{design}_s{seed}_from16_g40"
        else:
            parent_tag = None
            tag = f"s_{design}_s{seed}_{b['tokens'] // 1_000_000}M_g40a"
        train = {"size": "s", "design": design, "seed": seed, "seq_len": SEQ_LEN,
                 "batch": BATCH, "steps": steps, "task_rate": 0.8, "task_kinds": TASKS,
                 # every task but kv_vargap stays at 16, so none is dropped for length
                 "gap_max": 40, "gap_start": 16, "train_queries": TRAIN_QUERIES,
                 "probe_kind": "kv_vargap", "dense_early": True, "track_gaps": True,
                 # a reading, and so an upload, at least every 50M tokens: a session
                 # cut off costs at most that much of a long run
                 "eval_every": min(max(500, steps // 12), 3051), "eval_items": 256,
                 "ckpt_every": 200}
        if b["widen"] == "now":
            train["widen_at"] = 0.0                  # the parent already knows the task
        else:
            train["widen_on"] = WIDEN_ON
        if b["lr"]:
            train["lr"] = b["lr"]
        job = {"tag": tag, "out_dir": str(OUT), "corpus": {**corpus_cfg},
               "train": train,
               "eval": {"kinds": TASKS, "lengths": EVAL_LENGTHS, "n_items": EVAL_ITEMS,
                        "ablate_items": 256, "band_kinds": ["kv_vargap"],
                        "bands": EDGE_BANDS, "band_length": 4096,
                        "band_items": BAND_ITEMS, "mechanism_kind": "kv_vargap",
                        "mechanism_items": 384, "rows_items": 48},
               "overhead": {"lengths": [SEQ_LEN, 4096], "batch": 4},
               "ablate": True, "bands": True, "mechanism": True, "review": True,
               "keep_weights": True, "ckpt_sync_every": 1, "persist": True,
               "store": STORE, "ckpt_sync_mb": 600,
               "tier": b["tier"], "block": b["name"], "predicted_edge": width - 2}
        if parent_tag:
            job["parent"] = f"{parent_tag}.weights.pt"
        return job

    _ = restored                 # ordering: decide what is missing after the restore
    _ready = gate_result["passed"] and gpu != "cpu"
    jobs = ([_spec(b, d, s) for b in PLAN for d in b["designs"] for s in b["seeds"]]
            if _ready else [])
    mo.md(f"**{len(jobs)} runs queued.** Finished runs are skipped on a re-run."
          if jobs else "**No runs queued**: no GPU, or the gate did not pass.")
    return (jobs,)


@app.cell
def _(BATCH, OUT, SEQ_LEN, STEPS, corpus_meta, gate_result, jobs, json, mo, runner,
      store, torch, use_repo):
    """Price the plan: measured seconds per step, and the card's shared throughput."""
    use_repo()
    from sinkprobe.scaleup.corpus import ByteWindows as _ByteWindows
    from sinkprobe.scaleup.train import TrainConfig as _TrainConfig

    _nl = chr(10)
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _cal_path = OUT / "_calibration.json"
    calibration = (json.loads(_cal_path.read_text(encoding="utf-8"))
                   if _cal_path.exists() else {})
    if gate_result["passed"] and jobs:
        _windows = _ByteWindows(corpus_meta["train"], seed=0)
        for _d in sorted({j["train"]["design"] for j in jobs}):
            if f"s/{_d}" not in calibration:
                _cfg = _TrainConfig(size="s", design=_d, seq_len=SEQ_LEN, batch=BATCH,
                                    steps=STEPS, amp=(_device == "cuda"))
                calibration[f"s/{_d}"] = runner.calibrate(_cfg, _windows, _device,
                                                          steps=12)
        _cal_path.write_text(json.dumps(calibration), encoding="utf-8")
        store.put(_cal_path)

    def minutes_for(design, steps):
        """Alone on the card. Seven at once take about four times as long each."""
        cal = calibration.get(f"s/{design}")
        return None if cal is None else cal["seconds_per_step"] * steps / 60

    # Measured on this card: the runs share about 200k tokens a second however many
    # are in flight from four up.
    _tokens = sum(j["train"]["steps"] * SEQ_LEN * BATCH for j in jobs
                  if not (OUT / f"{j['tag']}.json").exists())
    mo.md(_nl.join(["## Projected cost", "",
                    f"**{len(jobs)} runs, {_tokens / 1e9:.1f}B tokens still to train: "
                    f"about {_tokens / 200_000 / 3600:.0f} hours of the card**, plus "
                    "about 25 minutes of scoring per run, which overlaps with training. "
                    "A session stops starting runs after SESSION_HOURS; run all again "
                    "and the rest resume from their last upload."]))
    return (calibration, minutes_for)


@app.cell
def _(OUT, Path, shutil):
    def bundle():
        """Results and logs as one zip, leaving out checkpoints, parents and the corpus."""
        staging = Path("wider_bundle")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        for item in OUT.iterdir():
            if item.name in ("ckpt", "corpus", "parents") or item.suffix == ".pt":
                continue
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, staging / item.name)
        return Path(shutil.make_archive("wider_windows_results", "zip", staging)).resolve()
    return (bundle,)


@app.cell
def _(CONCURRENCY, OUT, SESSION_HOURS, bundle, jobs, json, minutes_for, os, root,
      store, subprocess, sys, time):
    """Several runs at once, each in its own process, time-boxed.

    Tier first, so the grown runs land before the long ones start. A run that does not
    finish this session uploads its checkpoint as it goes and resumes in the next.
    """
    (OUT / "specs").mkdir(parents=True, exist_ok=True)
    _started = time.time()
    run_summary = []
    _pending = []
    for _job in jobs:
        if (OUT / f"{_job['tag']}.json").exists():
            run_summary.append({"tag": _job["tag"], "state": "already done"})
        else:
            _pending.append(_job)

    def _minutes(job):
        return minutes_for(job["train"]["design"], job["train"]["steps"]) or 0

    _pending.sort(key=lambda j: (j["tier"], _minutes(j)))
    _running = {}                 # proc -> (job, log handle, log path, start time)

    def _finish(proc):
        _job, _fh, _log, _t = _running.pop(proc)
        _fh.close()
        _tail = _log.read_text(encoding="utf-8", errors="ignore").splitlines()[-2:]
        _state = "done" if proc.returncode == 0 else "failed"
        print(f"  [{_state}] {_job['tag']} in {(time.time() - _t) / 60:.0f} min"
              + ("" if not _tail else "  " + _tail[-1][:90]), flush=True)
        run_summary.append({"tag": _job["tag"], "state": _state,
                            "returncode": proc.returncode,
                            "minutes": round((time.time() - _t) / 60, 1)})
        store.put(_log)

    def _launch(job):
        _spec_path = OUT / "specs" / f"{job['tag']}.json"
        _spec_path.write_text(json.dumps(job), encoding="utf-8")
        _log = OUT / "logs" / f"{job['tag']}.log"
        _fh = open(_log, "a", encoding="utf-8")       # a resumed run keeps its history
        proc = subprocess.Popen(
            [sys.executable, "-m", "sinkprobe.scaleup.runner", "--spec", str(_spec_path)],
            cwd=str(root), stdout=_fh, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        _running[proc] = (job, _fh, _log, time.time())
        print(f"  [start] t{job['tier']} {job['tag']}  ({len(_running)} in flight)",
              flush=True)

    print(f"{len(_pending)} runs to do, {CONCURRENCY} at a time", flush=True)
    while _pending or _running:
        for proc in [p for p in _running if p.poll() is not None]:
            _finish(proc)
            bundle()
        _left = SESSION_HOURS * 60 - (time.time() - _started) / 60
        while _pending and len(_running) < CONCURRENCY and _left > 0:
            _launch(_pending.pop(0))
        if _pending and _left <= 0:
            for _job in _pending:
                run_summary.append({"tag": _job["tag"], "state": "held back"})
            _pending = []
        if _running:
            time.sleep(20)
    (OUT / "_wider_summary.json").write_text(json.dumps(run_summary, indent=1),
                                             encoding="utf-8")
    store.put(OUT / "_wider_summary.json")
    bundle()
    print(f"\n{sum(1 for r in run_summary if r['state'] in ('done', 'already done'))}"
          f" of {len(jobs)} runs present", flush=True)
    return (run_summary,)


@app.cell
def _(OUT, jobs, json, mo, run_summary):
    """Every run of this notebook: did it learn, and where does it stop?"""
    _ = run_summary
    _nl = chr(10)

    def _bands(d):
        gb = (d.get("gap_bands") or {}).get("kv_vargap") or {}
        out = [(int(k.split("-")[0]), int(k.split("-")[1]), v["em"])
               for k, v in gb.items() if isinstance(v, dict) and "em" in v]
        return sorted(out)

    def _edge(bands):
        """Last band at least halfway between the run's best and worst band."""
        if not bands:
            return None
        top, bot = max(b[2] for b in bands), min(b[2] for b in bands)
        if top - bot < 0.2:
            return None
        cut = (top + bot) / 2
        return max(hi for lo, hi, v in bands if v >= cut)

    def _drop_l4(d):
        for c in (d.get("mechanism") or {}).get("head_ablation", {}).get("conditions", []):
            if c["label"] == "L4":
                v = c["by_reach"].get("beyond_reach")
                return None if not isinstance(v, dict) else v["em"]
        return None

    _rows = []
    for _job in jobs:
        _p = OUT / f"{_job['tag']}.json"
        if not _p.exists():
            _rows.append(f"| {_job['tag']} | {_job['predicted_edge']} | not yet | | | |")
            continue
        _d = json.loads(_p.read_text(encoding="utf-8"))
        _b = _bands(_d)
        _pred = _job["predicted_edge"]
        _inside = [v for lo, hi, v in _b if hi <= _pred]
        _learned = bool(_inside) and min(_inside) >= 0.5
        _past = [v for lo, hi, v in _b if lo > _pred]
        _steps = _d["train_config"]["steps"]
        _w = _d.get("widened_at")
        _rows.append(
            f"| {_job['tag']} | {_pred} | {'yes' if _learned else 'no'} | "
            f"{_edge(_b) if _learned else ''} | "
            f"{(sum(_past) / len(_past)) if _past else float('nan'):.2f} | "
            + ("from the start" if _d["train_config"].get("widen_at") == 0.0 else
               ("never" if _w is None else f"{_w / _steps:.0%} of the run"))
            + (f", drop L4 {_drop_l4(_d):.2f}" if _drop_l4(_d) is not None else "") + " |")
    mo.md(_nl.join(
        ["## Where each run stops", "",
         "Edge is the last distance band still answered, read off the run's own profile. "
         "Past the edge is the mean over the bands beyond the predicted edge; a one-layer "
         "lookup leaves that near 0.05.", "",
         "| run | predicted edge | learned | measured edge | past the edge | widened |",
         "|---|---|---|---|---|---|"] + _rows))
    return


@app.cell
def _(bundle, mo, run_summary, store):
    _nl = chr(10)
    _zip = bundle()
    store.put(_zip)
    _held = [r for r in run_summary if r["state"] == "held back"]
    _failed = [r for r in run_summary if r["state"] == "failed"]
    mo.md(_nl.join(
        ["## Download", "",
         f"[`{_zip.name}`]({_zip.name}) holds every record and log. It is also in the "
         "dataset, so it survives the session.", "",
         (f"**{len(_held)} runs were held back** for lack of session time. Run this "
          "notebook again and they start." if _held else "Every queued run was started."),
         "",
         (f"**{len(_failed)} runs failed**: {', '.join(r['tag'] for r in _failed)}. "
          "Their logs are in the zip." if _failed else "")]))
    return


if __name__ == "__main__":
    app.run()
