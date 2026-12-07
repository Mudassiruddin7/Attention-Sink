# Attention-Sink

Code and run records for two studies of how small hybrid language models find
things in their context.

| Study | One-line result | Read more |
|---|---|---|
| **How Far Does It Look?** | A short convolution on the keys of the first attention layer sets exactly where a lookup stops: at a gap of `w - 2` tokens. | below |
| **Attention sinks at long context** | Attention sinks and position bias measured separately, in small models and released checkpoints. | [docs/sinkprobe_study.md](docs/sinkprobe_study.md) |

---

## How far does it look?

![How the binder works](docs/figures/how_it_works.png)

The first attention layer has no position signal. It sees each token only as the
`w` tokens a short convolution mixed into it. So it can link a key to its value
only when both sit inside one window:

```mermaid
flowchart LR
    K["key"] --> G["gap of text tokens"] --> V["value"]
    V --> Q{"gap ≤ w − 2 ?"}
    Q -- yes --> Y["key and value share a window<br/>the lookup works"]
    Q -- no --> N["no window holds both<br/>the model can only guess"]
```

### What we found

| | |
|---|---|
| Runs that learned the lookup | **14 of 14** stop exactly where `w − 2` says |
| Runs without a first-layer binder | **0 of 34** learn a lookup at all |
| A random convolution, never trained | same edge as a trained one |
| Runs that learn it at all | about half; width 4 learned it in 4 of 4 |

![Accuracy against distance](docs/figures/where_it_stops.png)

Left: four width-4 runs, every seed shown. Right: the edge moves with the width
and ends at the outline each time. Every run, including the ones that failed, is
in [docs/figures/every_run.png](docs/figures/every_run.png).

---

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests -q            # receptive field, item layout, the first-layer argument
```

All training runs went through one notebook, `notebooks/binder_range.py`
(marimo), on a single NVIDIA RTX PRO 6000 Blackwell. A run takes about two hours.

```mermaid
flowchart LR
    NB["notebooks/binder_range.py<br/>trains and scores a run"] --> REC["run records<br/>one JSON per run"]
    REC --> HF[("Hugging Face dataset")]
    REC --> AN["analysis scripts<br/>statistics and figures"]
    AN --> PAPER["paper"]
```

## Where things are

| Folder | What is in it |
|---|---|
| `sinkprobe/vargap.py` | the binder: a short causal convolution on keys and values |
| `sinkprobe/scaleup/` | models, tasks, training, and every test-time probe |
| `notebooks/binder_range.py` | the training notebook |
| `tests/` | checks of the receptive field and the item layout |
| `docs/` | figures and the earlier attention-sink study |
| `legacy/` | the first pilot and old Colab notebooks |

## Data

Every run record, including runs that learned nothing, is on Hugging Face:
[mudassiruddin7/scaleup](https://huggingface.co/datasets/mudassiruddin7/scaleup).

## License

MIT. See [LICENSE](LICENSE).
