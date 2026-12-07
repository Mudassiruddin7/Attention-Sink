"""Tidy the results dataset on Hugging Face.

    HF_TOKEN=... python scripts/tidy_hf.py

Removes the partial curves and checkpoints of every run that already has a final
record, then squashes the dataset history into one commit with a plain message.
"""
from huggingface_hub import HfApi

from sinkprobe.scaleup.persist import make_store

REPO = "mudassiruddin7/scaleup"

for prefix in ("binder_range", "scaleup"):
    store = make_store("hf", hf_repo=REPO, prefix=prefix, verbose=False)
    print(prefix, "removed", store.tidy())
HfApi().super_squash_history(repo_id=REPO, repo_type="dataset",
                             commit_message="Run records and results")
print("history squashed")
