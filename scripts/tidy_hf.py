"""Tidy the results dataset on Hugging Face and give it a readable card.

    HF_TOKEN=... python scripts/tidy_hf.py

Removes the partial curves and checkpoints of every run that already has a final
record, uploads hf/README.md as the dataset card with its figure, then squashes
the dataset history into one commit with a plain message.
"""
from pathlib import Path

from huggingface_hub import HfApi

from sinkprobe.scaleup.persist import make_store

REPO = "mudassiruddin7/scaleup"
ROOT = Path(__file__).resolve().parents[1]

api = HfApi()
for prefix in ("binder_range", "scaleup"):
    store = make_store("hf", hf_repo=REPO, prefix=prefix, verbose=False)
    print(prefix, "removed", store.tidy())
api.upload_file(path_or_fileobj=str(ROOT / "hf" / "README.md"), path_in_repo="README.md",
                repo_id=REPO, repo_type="dataset", commit_message="Add dataset card")
api.upload_file(path_or_fileobj=str(ROOT / "docs" / "figures" / "where_it_stops.png"),
                path_in_repo="assets/where_it_stops.png", repo_id=REPO,
                repo_type="dataset", commit_message="Add card figure")
api.super_squash_history(repo_id=REPO, repo_type="dataset",
                         commit_message="Run records and results")
print("card uploaded, history squashed")
