"""Memory Maze 9x9 offline data: subset selection, extraction, labels, action conversion.

Layout on disk (WSL disk, on C:):
  data_mm/9x9/{train,eval}/<name>.npz   original per-trajectory npz files, unchanged (compressed, ~3.4 MB)
  data_mm/9x9/{train,eval}_labels.npz   per-trajectory labels computed here (ray-cast visibility etc.)
  data_mm/9x9/train_files.txt           the 5000 training trajectories used (first 5000 by sorted name, parts 0-1)

Action convention (this project, same as the grid study): act[s] leads from frame s to frame s+1.
The dataset stores action[t] = the action that produced image[t], with action[0] all zeros, so
act[s] = argmax(action[s+1]) for s < T-1 and act[T-1] = NOOP padding.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np

from .raycast import visible_tiles

T_FULL = 1001
NOOP = 0
N_ACTIONS = 6
ROOT = os.environ.get("MM_DATA", "/home/aarnav/attjep/data_mm/9x9")


def convert_actions(action_onehot: np.ndarray) -> np.ndarray:
    """[T,6] one-hot (action[t] produced image[t], action[0] = 0) -> [T] int (act[s]: frame s -> s+1)."""
    a = np.asarray(action_onehot)
    if a[0].any():
        raise ValueError("action[0] should be all zeros (no action before the first frame)")
    if not (a[1:].sum(-1) == 1).all():
        raise ValueError("action[1:] should be one-hot")
    act = np.full(a.shape[0], NOOP, dtype=np.uint8)
    act[:-1] = a[1:].argmax(-1)
    return act


def traj_labels(d) -> dict:
    """Labels for one trajectory: visibility [T,9,9] (packed), layout, tile of agent, actions."""
    L = d["maze_layout"][0].astype(np.uint8)
    assert (d["maze_layout"] == L).all(), "maze layout changes within a trajectory"
    V = visible_tiles(L, d["agent_pos"], d["agent_dir"])
    return dict(
        vis=np.packbits(V.reshape(V.shape[0], -1), axis=-1),     # [T, 11] bytes -> 81 bits
        layout=L,
        act=convert_actions(d["action"]),
        agent_pos=d["agent_pos"].astype(np.float32),
        agent_dir=d["agent_dir"].astype(np.float32),
        targets_vec=d["targets_vec"].astype(np.float32),
        targets_pos=d["targets_pos"].astype(np.float32),
        target_color=d["target_color"].astype(np.float32),
    )


def unpack_vis(packed: np.ndarray, side: int = 9) -> np.ndarray:
    n = side * side
    return np.unpackbits(packed, axis=-1, count=n).reshape(*packed.shape[:-1], side, side).astype(bool)


def _extract(job):
    zpath, member, out = job
    if not os.path.exists(out):
        with zipfile.ZipFile(zpath) as z:
            raw = z.read(member)
        tmp = out + ".tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, out)
    with np.load(out) as d:
        lab = traj_labels(d)
        assert d["image"].shape == (T_FULL, 64, 64, 3)
    return os.path.basename(out), lab


def prepare(split: str, zips: list[str], n: int | None, workers: int):
    out_dir = os.path.join(ROOT, split)
    os.makedirs(out_dir, exist_ok=True)
    members = []
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            members += [(zp, m) for m in z.namelist() if m.endswith(".npz")]
    members.sort(key=lambda zm: os.path.basename(zm[1]))
    if n is not None:
        members = members[:n]
    names = [os.path.basename(m) for _, m in members]
    assert len(set(names)) == len(names), "duplicate trajectory names"
    with open(os.path.join(ROOT, f"{split}_files.txt"), "w") as f:
        f.write("\n".join(f"{os.path.basename(zp)}:{m}" for zp, m in members) + "\n")
    jobs = [(zp, m, os.path.join(out_dir, os.path.basename(m))) for zp, m in members]
    t0 = time.time()
    labs = {}
    with Pool(workers) as pool:
        for i, (name, lab) in enumerate(pool.imap(_extract, jobs, chunksize=4)):
            labs[name] = lab
            if (i + 1) % 250 == 0:
                print(f"[{split}] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    keys = list(next(iter(labs.values())).keys())
    np.savez_compressed(os.path.join(ROOT, f"{split}_labels.npz"), names=np.array(names),
                        **{k: np.stack([labs[nm][k] for nm in names]) for k in keys})
    stats = {"split": split, "n": len(names), "seconds": round(time.time() - t0)}
    print(json.dumps(stats), flush=True)
    return stats


def c_free_gb() -> float:
    st = os.statvfs("/mnt/c")
    return st.f_bavail * st.f_frsize / 1e9


class DiskStop(RuntimeError):
    pass


def extract_part(zpath: str, part: str, workers: int, min_free_gb: float):
    """Extract every trajectory of one training part to ROOT/train (CRC-checked by zipfile on read; each file
    must load with the expected image shape), write labels for the part, return the member count.
    Stops (DiskStop) if C: free space falls below min_free_gb (the WSL disk file lives on C: and only grows)."""
    out_dir = os.path.join(ROOT, "train")
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        members = sorted(m for m in z.namelist() if m.endswith(".npz"))
    jobs = [(zpath, m, os.path.join(out_dir, os.path.basename(m))) for m in members]
    if c_free_gb() < min_free_gb:
        raise DiskStop(f"C: free {c_free_gb():.1f} GB < {min_free_gb} GB before {part}")
    t0 = time.time()
    labs, names = [], []
    with Pool(workers) as pool:
        for i, (name, lab) in enumerate(pool.imap(_extract, jobs, chunksize=4)):
            names.append(name); labs.append(lab)
            if (i + 1) % 100 == 0:
                free = c_free_gb()
                if free < min_free_gb:
                    pool.terminate()
                    raise DiskStop(f"C: free {free:.1f} GB < {min_free_gb} GB during {part} ({i + 1}/{len(jobs)})")
            if (i + 1) % 500 == 0:
                print(f"[{part}] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s, C: free {c_free_gb():.1f} GB)", flush=True)
    assert len(names) == len(members) == len(set(names))
    keys = list(labs[0].keys())
    np.savez_compressed(os.path.join(ROOT, f"train_labels_{part}.npz"), names=np.array(names),
                        **{k: np.stack([l[k] for l in labs]) for k in keys})
    with open(os.path.join(ROOT, f"train_files_{part}.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    print(json.dumps({"part": part, "n": len(names), "seconds": round(time.time() - t0),
                      "c_free_gb": round(c_free_gb(), 1)}), flush=True)
    return len(names)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "extract_part":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("--zip", required=True); ap.add_argument("--part", required=True)
        ap.add_argument("--workers", type=int, default=3); ap.add_argument("--min_free_gb", type=float, default=25.0)
        a = ap.parse_args()
        try:
            extract_part(a.zip, a.part, a.workers, a.min_free_gb)
        except DiskStop as e:
            print("MM_DISK_STOP", e, flush=True)
            sys.exit(3)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "eval"])
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    prepare(a.split, a.zips, a.n, a.workers)


if __name__ == "__main__":
    main()
