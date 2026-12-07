---
license: mit
pretty_name: Attention-Sink run records
tags:
  - hybrid-language-models
  - in-context-retrieval
  - interpretability
size_categories:
  - n<1K
---

# Attention-Sink run records

Every training run behind *How Far Does It Look?*, one JSON file per run, including
the runs that learned nothing. The code that made them is on
[GitHub](https://github.com/Mudassiruddin7/Attention-Sink).

![Accuracy against distance](assets/where_it_stops.png)

## What is here

| Folder | Contents |
|---|---|
| `binder_range/` | 84 training runs and 8 released-model measurements, for the paper |
| `scaleup/` | the earlier size ladder |

File names read as `size_design_seed`, for example `s_bkf_conv4_s0.json`:
size `s` (7.5M parameters), a width-4 binder on the first global layer, seed 0.

## What one record holds

| Key | Meaning |
|---|---|
| `train_config`, `model_config` | how the run was trained and built |
| `curve` | accuracy during training |
| `tasks` | final accuracy per task, with every item's outcome and distance |
| `gap_bands` | accuracy for each band of key-value distance, out to 64 |
| `mechanism` | knockout, patching, head ablation and attention readouts |

## Load it

```python
import json
from huggingface_hub import hf_hub_download

path = hf_hub_download("mudassiruddin7/scaleup", "binder_range/s_bkf_conv4_s0.json",
                       repo_type="dataset")
run = json.load(open(path))
print(run["gap_bands"]["kv_vargap"]["1-1"]["em"])   # accuracy at a gap of one token
```

All runs trained on one NVIDIA RTX PRO 6000 Blackwell.
