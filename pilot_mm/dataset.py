"""Memory Maze training / validation / evaluation data: frozen manifest, labels, oracle sets, batch loader.

The training list is FROZEN in a manifest (data_mm/9x9/manifest.json) written once, before training; the loader
never lists the train directory (the downloader keeps adding files there). Every run stores the manifest's sha256
and refuses to resume against a different one (user: never change the training set during a run).

Per trajectory the loader returns
  image  [T,64,64,3] uint8      (decoded from the original npz in a loader worker)
  act    [T] int64              act[s] leads from frame s to s+1 (pilot_mm/data.py convention; act[T-1] = NOOP pad)
  pose   [T,4] float32          agent_pos (x, y) in tile units, agent_dir (dx, dy)
  oracle [T,k] int64            oracle set for predicting frame s (pilot_mm/oracle.py; -1 = empty)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import numpy as np
import torch

from .data import ROOT

MANIFEST = os.path.join(ROOT, "manifest.json")


# ------------------------------------------------------------------ manifest
def available_train_names(root=ROOT):
    """Names of fully extracted + labelled training trajectories (per-part label files), sorted."""
    names = []
    for f in sorted(glob.glob(os.path.join(root, "train_labels_part*.npz"))):
        names += list(np.load(f)["names"])
    return sorted(names)


def make_manifest(val_rule: str, n_val: int = 500, root=ROOT, path=MANIFEST, note: str = ""):
    """val_rule:
      'last_of_available' - validation = the last n_val of the available training trajectories by sorted name
                            (user option (a) when train-part9 is not available)
      'last_of_29k'       - validation = the last n_val of the full 29k by sorted name (needs all 10 parts)
    Writes the manifest once; refuses to overwrite."""
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; the training list is frozen")
    names = available_train_names(root)
    if val_rule == "last_of_29k":
        assert len(names) >= 29000, f"only {len(names)} training trajectories available"
    elif val_rule != "last_of_available":
        raise ValueError(val_rule)
    val, train = names[-n_val:], names[:-n_val]
    ev = sorted(np.load(os.path.join(root, "eval_labels.npz"))["names"])
    m = {"train": train, "val": val, "eval": list(ev), "val_rule": val_rule, "note": note}
    m["sha256"] = manifest_hash(m)
    with open(path, "w") as f:
        json.dump(m, f)
    return m


def manifest_hash(m):
    return hashlib.sha256(json.dumps({k: m[k] for k in ("train", "val", "eval")}, sort_keys=True).encode()).hexdigest()


def load_manifest(path=MANIFEST):
    m = json.load(open(path))
    assert manifest_hash(m) == m["sha256"], "manifest edited after it was written"
    assert not set(m["train"]) & set(m["val"]), "train/val overlap"
    assert not set(m["train"]) & set(m["eval"]) and not set(m["val"]) & set(m["eval"])
    return m


# ------------------------------------------------------------------ labels + oracle sets
def _label_files(split, root=ROOT):
    if split == "eval":
        return [os.path.join(root, "eval_labels.npz")]
    return sorted(glob.glob(os.path.join(root, "train_labels_part*.npz")))


def oracle_path(split, root=ROOT):
    return os.path.join(root, f"oracle_{'eval' if split == 'eval' else 'train'}.npz")


def geom_path(split, root=ROOT):
    return os.path.join(root, f"geom_{'eval' if split == 'eval' else 'train'}.npz")


def geom_frustum_path(split, root=ROOT):
    return os.path.join(root, f"geom_frustum_{'eval' if split == 'eval' else 'train'}.npz")


def load_geom_frustum(names, split, root=ROOT):
    p = geom_frustum_path(split, root)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    pos = {n: i for i, n in enumerate(d["names"])}
    if any(n not in pos for n in names):
        return None
    return d["frustum_packed"][[pos[n] for n in names]]


def load_labels(names, split, root=ROOT, keys=("act", "agent_pos", "agent_dir", "vis")):
    """Labels for `names` (in that order) from the per-part label files. split: 'train'/'val' (train parts) or 'eval'."""
    want = {n: i for i, n in enumerate(names)}
    out = {}
    for f in _label_files(split, root):
        d = np.load(f)
        fn = d["names"]
        rows = [i for i, n in enumerate(fn) if n in want]
        if not rows:
            continue
        dst = np.array([want[fn[i]] for i in rows])
        for k in keys:
            a = d[k]
            if k not in out:
                out[k] = np.zeros((len(names),) + a.shape[1:], dtype=a.dtype)
            out[k][dst] = a[rows]
        out.setdefault("_found", np.zeros(len(names), bool))[dst] = True
    assert out["_found"].all(), f"{(~out['_found']).sum()} names without labels"
    del out["_found"]
    return out


def load_oracle(names, split, root=ROOT):
    d = np.load(oracle_path(split, root))
    pos = {n: i for i, n in enumerate(d["names"])}
    miss = [n for n in names if n not in pos]
    assert not miss, f"{len(miss)} trajectories without oracle sets (run pilot_mm.precompute)"
    return d["oracle_idx"][[pos[n] for n in names]]


def load_geom(names, split, root=ROOT):
    d = np.load(geom_path(split, root))
    pos = {n: i for i, n in enumerate(d["names"])}
    miss = [n for n in names if n not in pos]
    assert not miss, f"{len(miss)} trajectories without geometric picker sets (run pilot_mm.geom)"
    return d["geom_idx"][[pos[n] for n in names]]


class TrajData(torch.utils.data.Dataset):
    """One item = one whole trajectory (image decoded here, labels from memory)."""

    def __init__(self, names, split, root=ROOT, with_oracle=True, with_geom=False,
                 with_vis_packed=False, with_geom_frustum=False):
        assert not (with_oracle and with_geom), "choose oracle or geom, not both"
        self.names, self.root = list(names), root
        self.dir = os.path.join(root, "eval" if split == "eval" else "train")
        lab = load_labels(self.names, split, root)
        self.act = lab["act"].astype(np.int64)
        self.pose = np.concatenate([lab["agent_pos"], lab["agent_dir"]], -1).astype(np.float32)
        self.vis = lab["vis"]
        self.with_vis_packed = with_vis_packed
        self.with_geom_frustum = with_geom_frustum
        self.geom_frustum = load_geom_frustum(self.names, split, root) if with_geom_frustum else None
        if with_oracle:
            self.oracle = load_oracle(self.names, split, root).astype(np.int64)
        elif with_geom:
            self.oracle = load_geom(self.names, split, root).astype(np.int64)
        else:
            self.oracle = None

    def __len__(self):
        return len(self.names)

    def image(self, i):
        with np.load(os.path.join(self.dir, self.names[i])) as d:
            return d["image"]

    def __getitem__(self, i):
        out = {"image": torch.from_numpy(self.image(i)), "act": torch.from_numpy(self.act[i]),
               "pose": torch.from_numpy(self.pose[i]), "i": i}
        if self.oracle is not None:
            out["oracle"] = torch.from_numpy(self.oracle[i])
        if self.with_vis_packed:
            out["vis_packed"] = torch.from_numpy(self.vis[i])
        if self.with_geom_frustum:
            if self.geom_frustum is not None:
                out["frustum_packed"] = torch.from_numpy(self.geom_frustum[i])
            else:
                from .geom import unoccluded_frustum
                F_u = unoccluded_frustum(self.pose[i, :, :2], self.pose[i, :, 2:])
                out["frustum_packed"] = torch.from_numpy(np.packbits(F_u.astype(np.uint8), axis=-1))
        return out


def batch_indices(seed, step, n, b):
    """Trajectories for training step `step`: depends only on (seed, step), identical across variants, so a
    resumed run sees exactly the batches an uninterrupted run would."""
    return np.random.default_rng([seed, step, 7]).choice(n, b, replace=False).tolist()


class StepSampler(torch.utils.data.Sampler):
    def __init__(self, seed, start, steps, n, b):
        self.seed, self.start, self.steps, self.n, self.b = seed, start, steps, n, b

    def __iter__(self):
        for step in range(self.start, self.steps):
            yield batch_indices(self.seed, step, self.n, self.b)

    def __len__(self):
        return self.steps - self.start


def loader(ds, seed, start, steps, b, workers=4):
    return torch.utils.data.DataLoader(ds, batch_sampler=StepSampler(seed, start, steps, len(ds), b),
                                       num_workers=workers, pin_memory=True, prefetch_factor=2 if workers else None,
                                       persistent_workers=False)


def eval_layout_groups(man=None, root=ROOT):
    """Test episodes split by whether their maze layout occurs in the TRAINING split (user, 25 Dec: report
    unseen-layout and seen-layout test episodes separately; evaluation only). Returns {"seen": [names], "unseen": [...]}."""
    man = man or load_manifest()
    tr = set(man["train"])
    seen_layouts = set()
    for f in _label_files("train", root):
        d = np.load(f)
        for n, l in zip(d["names"], d["layout"]):
            if n in tr:
                seen_layouts.add(l.tobytes())
    ev = np.load(os.path.join(root, "eval_labels.npz"))
    out = {"seen": [], "unseen": []}
    for n, l in zip(ev["names"], ev["layout"]):
        out["seen" if l.tobytes() in seen_layouts else "unseen"].append(str(n))
    out = {k: sorted(v) for k, v in out.items()}
    out["n_distinct_layouts"] = {k: len({ev["layout"][list(ev["names"]).index(n)].tobytes() for n in out[k]}) for k in ("seen", "unseen")}
    return out
