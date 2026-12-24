"""Trivial baselines (no training), scored with exactly the same masks and bins as the models.

  majority  : predict the most common cell type of the training observations for every cell.
  copy_last : free-running: predict the last real observation (o_199) for every test step;
              teacher-forced: predict the previous real observation (o_{s-1}) for target o_s.
              (Plain egocentric copy, not shifted by the agent's motion.)

Usage: python -m pilot.baselines --data data --out runs_baselines
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .evaluate import PREFIX, Acc, cat_masks, inside_map, summarise, world_views


def score(pred_fn, test, mode):
    O = test["obs"]
    N, T = O.shape[:2]
    acc = Acc(T - PREFIX)
    INS = inside_map(world_views(test["pose"]))
    for s in range(PREFIX, T):
        pred = pred_fn(s, mode).reshape(N, -1)
        target = O[:, s].reshape(N, -1).long()
        masks = cat_masks(test["cat"][:, s], test["mem_real"][:, s], INS[:, s])
        acc.add(s - PREFIX, (pred == target).float(), masks)
    return summarise(acc.correct, acc.count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs_baselines")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for setting in ("revisit", "control"):
        tr = np.load(os.path.join(args.data, f"{setting}_train.npz"))
        majority = int(np.bincount(tr["obs"].ravel(), minlength=7).argmax())
        d = np.load(os.path.join(args.data, f"{setting}_test.npz"))
        test = {k: torch.from_numpy(d[k]) for k in ("obs", "pose", "cat", "mem_real")}
        O = test["obs"].long()
        fns = {
            "majority": lambda s, mode: torch.full_like(O[:, s], majority),
            "copy_last": lambda s, mode: O[:, PREFIX - 1] if mode == "free_running" else O[:, s - 1],
        }
        for name, fn in fns.items():
            res = {mode: score(fn, test, mode) for mode in ("free_running", "teacher_forced")}
            res["meta"] = {"baseline": name, "setting": setting, "majority_class": majority}
            json.dump(res, open(os.path.join(args.out, f"{setting}_{name}.json"), "w"))
            fr, tf = res["free_running"]["bins"]["1-100"], res["teacher_forced"]["bins"]["1-100"]
            print(f"{setting:8s} {name:9s} FR mem {fr['memory']:.3f} nov {fr['novel']:.3f} inw {fr['in_window']:.3f} | "
                  f"TF mem {tf['memory']:.3f} nov {tf['novel']:.3f} inw {tf['in_window']:.3f}")


if __name__ == "__main__":
    main()
