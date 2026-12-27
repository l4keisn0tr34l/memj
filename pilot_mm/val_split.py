"""Deterministic, strictly disjoint TUNE (100) / VERDICT (400) split of Memory Maze validation trajectories.

Eliminates hyperparameter selection bias:
  - TUNE (100 trajs): hyperparameter tuning ONLY.
  - VERDICT (400 trajs): locked pass/fail verdict, baselines/controls, and GPU-B Step 1 lambda selection.
  - TEST (1,000 eval trajs): reported alongside only, NEVER used for selection.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import dataset as ds

DEFAULT_SPLIT_PATH = "configs/mm_val_tune_verdict_split.json"


def _split_hash(tune: list[str], verdict: list[str]) -> str:
    payload = json.dumps({"tune": tune, "verdict": verdict}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def verify_val_split(split: dict, man: dict | None = None) -> dict:
    """Assert disjointness, integrity hash, and exact partition of man['val'] (if manifest given)."""
    tune = list(split["tune"])
    verdict = list(split["verdict"])
    assert len(tune) == len(set(tune)), "duplicate names in tune"
    assert len(verdict) == len(set(verdict)), "duplicate names in verdict"
    overlap = set(tune) & set(verdict)
    assert not overlap, f"TUNE and VERDICT overlap on {len(overlap)} trajectories!"
    assert split.get("split_sha256") == _split_hash(tune, verdict), "val split hash mismatch"
    if man is not None:
        assert split.get("manifest_sha256") == man["sha256"], "val split manifest_sha256 mismatch"
        assert (set(tune) | set(verdict)) == set(man["val"]), "TUNE U VERDICT must equal man['val']"
        assert not (set(tune) & set(man["train"])) and not (set(verdict) & set(man["train"]))
        assert not (set(tune) & set(man["eval"])) and not (set(verdict) & set(man["eval"]))
    return split


def make_or_load_val_split(
    manifest_path: str = ds.MANIFEST,
    split_path: str = DEFAULT_SPLIT_PATH,
    n_tune: int = 100,
    seed: int = 42,
) -> dict:
    """Load frozen split JSON (verifying disjointness & sha256) or create it deterministically once."""
    man = ds.load_manifest(manifest_path)
    if os.path.exists(split_path):
        split = json.load(open(split_path))
        return verify_val_split(split, man)

    val_names = sorted(man["val"])
    assert 0 < n_tune < len(val_names), f"invalid n_tune={n_tune} for {len(val_names)} val trajectories"
    perm = np.random.default_rng(seed).permutation(len(val_names))
    tune = sorted(val_names[int(i)] for i in perm[:n_tune])
    verdict = sorted(val_names[int(i)] for i in perm[n_tune:])
    split = {
        "seed": int(seed),
        "n_tune": len(tune),
        "n_verdict": len(verdict),
        "manifest_sha256": man["sha256"],
        "tune": tune,
        "verdict": verdict,
        "split_sha256": _split_hash(tune, verdict),
    }
    verify_val_split(split, man)
    os.makedirs(os.path.dirname(split_path) or ".", exist_ok=True)
    with open(split_path + ".tmp", "w") as f:
        json.dump(split, f, indent=2)
    os.replace(split_path + ".tmp", split_path)
    return split


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=ds.MANIFEST)
    ap.add_argument("--out", default=DEFAULT_SPLIT_PATH)
    ap.add_argument("--n_tune", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    sp = make_or_load_val_split(a.manifest, a.out, a.n_tune, a.seed)
    print(f"OK {a.out}: tune={sp['n_tune']}, verdict={sp['n_verdict']}, sha256={sp['split_sha256'][:12]}")
