"""Stage 1 label-free training data loader (`Q1TrajData`) and evaluation label helpers.

Hard rule (Spec v2 Section 2, line 35):
- `Q1TrajData` loads training labels with keys `("act", "agent_pos", "agent_dir")` ONLY.
  It NEVER reads `"vis"`, `"layout"`, or `"maze_layout"`.
- Opens `oracle_{split}.npz` ONLY when `variant == "D"`.
- Opens `geom_{split}.npz` ONLY when `variant == "Geom"`.
- Returns `"oracle"` ONLY for `variant == "D"` and `"geom"` ONLY for `variant == "Geom"`.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

# Import pilot_mm.models first to preserve the PILOT_N_AGE=25 import-order invariant.
import pilot_mm.models  # noqa: F401
from pilot_mm.data import ROOT
from pilot_mm.dataset import (
    MANIFEST,
    StepSampler,
    _label_files,
    batch_indices,
    geom_path,
    load_manifest,
    loader,
    oracle_path,
)

TRAIN_LABEL_KEYS = ("act", "agent_pos", "agent_dir")
EVAL_LABEL_KEYS = ("act", "agent_pos", "agent_dir", "vis", "layout", "targets_pos", "targets_vec")
DEFAULT_TUNE_VERDICT_SPLIT = os.path.join("configs", "mm_val_tune_verdict_split.json")


def load_q1_labels(
    names: list[str],
    split: str,
    root: str = ROOT,
    keys: tuple[str, ...] = TRAIN_LABEL_KEYS,
) -> dict[str, np.ndarray]:
    """Load strictly the requested `keys` for `names` (in that order) from per-part label `.npz` files."""
    want = {n: i for i, n in enumerate(names)}
    out: dict[str, np.ndarray] = {}
    found = np.zeros(len(names), dtype=bool)
    for f in _label_files(split, root):
        with np.load(f) as d:
            fn = d["names"]
            rows = [i for i, n in enumerate(fn) if n in want]
            if not rows:
                continue
            dst = np.array([want[fn[i]] for i in rows], dtype=np.int64)
            for k in keys:
                a = d[k]
                if k not in out:
                    out[k] = np.zeros((len(names),) + a.shape[1:], dtype=a.dtype)
                out[k][dst] = a[rows]
            found[dst] = True
    assert found.all(), f"{int((~found).sum())} names without labels in split={split!r}"
    return out


def _load_precomputed_idx(path: str, key: str, names: list[str]) -> np.ndarray:
    with np.load(path) as d:
        pos = {n: i for i, n in enumerate(d["names"])}
        miss = [n for n in names if n not in pos]
        assert not miss, f"{len(miss)} trajectories missing from {path}"
        return d[key][[pos[n] for n in names]].astype(np.int64)


def load_split_names(
    split: str,
    manifest_path: str = MANIFEST,
    tune_verdict_path: str = DEFAULT_TUNE_VERDICT_SPLIT,
) -> tuple[list[str], str]:
    """Resolve canonical episode name list and underlying dataset split ('train'/'val'/'eval').

    - 'tune': 100 episodes in canonical `configs/mm_val_tune_verdict_split.json['tune']` order (in 'val').
    - 'verdict': 400 episodes in canonical `configs/mm_val_tune_verdict_split.json['verdict']` order (in 'val').
    - 'test' / 'eval': 1,000 episodes from `manifest['eval']` (in 'eval').
    - 'train': training episodes from `manifest['train']`.
    """
    man = load_manifest(manifest_path)
    if split in ("tune", "verdict"):
        with open(tune_verdict_path, "r") as f:
            sp = json.load(f)
        assert sp["manifest_sha256"] == man["sha256"], "tune/verdict split manifest sha256 mismatch"
        return list(sp[split]), "val"
    if split in ("test", "eval"):
        return list(man["eval"]), "eval"
    if split == "train":
        return list(man["train"]), "train"
    if split == "val":
        return list(man["val"]), "val"
    raise ValueError(f"Unknown split {split!r}")


class Q1TrajData(torch.utils.data.Dataset):
    """Training/evaluation trajectory dataset that NEVER reads simulator labels (`vis`, `layout`).

    Opens `oracle_{split}.npz` ONLY when `variant == "D"`.
    Opens `geom_{split}.npz` ONLY when `variant == "Geom"`.
    """

    def __init__(self, names: list[str], split: str, variant: str, root: str = ROOT):
        self.names = list(names)
        self.split = split
        self.variant = variant
        self.root = root
        self.dir = os.path.join(root, "eval" if split == "eval" else "train")

        lab = load_q1_labels(self.names, split, root=root, keys=TRAIN_LABEL_KEYS)
        self.act = lab["act"].astype(np.int64)
        self.pose = np.concatenate([lab["agent_pos"], lab["agent_dir"]], axis=-1).astype(np.float32)

        self.oracle: np.ndarray | None = None
        self.geom: np.ndarray | None = None
        if variant == "D":
            self.oracle = _load_precomputed_idx(oracle_path(split, root), "oracle_idx", self.names)
        elif variant == "Geom":
            self.geom = _load_precomputed_idx(geom_path(split, root), "geom_idx", self.names)

    def __len__(self) -> int:
        return len(self.names)

    def image(self, i: int) -> np.ndarray:
        with np.load(os.path.join(self.dir, self.names[i])) as d:
            return d["image"]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | int]:
        out: dict[str, torch.Tensor | int] = {
            "image": torch.from_numpy(self.image(i)),
            "act": torch.from_numpy(self.act[i]),
            "pose": torch.from_numpy(self.pose[i]),
            "i": i,
        }
        if self.oracle is not None:
            out["oracle"] = torch.from_numpy(self.oracle[i])
        if self.geom is not None:
            out["geom"] = torch.from_numpy(self.geom[i])
        return out


def load_eval_labels(names: list[str], split: str, root: str = ROOT) -> dict[str, np.ndarray]:
    """Evaluation-ONLY helper: loads visibility, layout, and target labels for scoring/oracle."""
    return load_q1_labels(names, split, root=root, keys=EVAL_LABEL_KEYS)


__all__ = [
    "DEFAULT_TUNE_VERDICT_SPLIT",
    "EVAL_LABEL_KEYS",
    "MANIFEST",
    "Q1TrajData",
    "ROOT",
    "StepSampler",
    "TRAIN_LABEL_KEYS",
    "batch_indices",
    "load_eval_labels",
    "load_manifest",
    "load_q1_labels",
    "load_split_names",
    "loader",
]
