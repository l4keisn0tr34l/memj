"""Memory Maze test evaluation of one trained run (official eval split, 1,000 episodes; never used for selection).

python -m pilot_mm.test_eval runs_mm/mm_B_s0 [--judge PATH] [--out results/mm_test]

- Free-run (main metric): five 100-step free-runs per episode (t0 = 500..900), judge accuracy by tile category and
  horizon, object metrics, image MSE, and the free-run cosine between z-hat and z (every variant; user, 25 Dec).
- One-step (filtered): frames 501-1000 teacher-forced; judge accuracy by in-window / memory / novel, on frames
  decoded from z-hat and from real z (the z-hat gap), one-step cosine.
- Every metric for all 1,000 episodes and separately for seen-layout (299) and unseen-layout (701) episodes
  (user, 25 Dec; evaluation only; data_mm/9x9/eval_layout_groups.json).
- B, E, Bc (content-only scorer, no pose in query/key), Bh (content-only scorer, soft-to-hard, no pose in query/key),
  and Geom also free-run with memory restricted to real items before t0 (B-real, E-real, Bc-real, Bh-real, Geom-real;
  evaluation only). The success bar for Bc and Bh is E-real.
The judge used is recorded (path, steps), with its accuracy on real test-pool frames (steps 500-1000)."""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import dataset as ds
from .evaluate import REAL_ONLY_VARIANTS, freerun_eval, onestep_eval
from .judge import Judge, evaluate_pool, load_pool
from .models import MMWorldModel

REAL_ONLY_RUNS = ("B", "E", "Bc", "Bh", "Geom")  # user, 25-27 Dec (incl. B-real for symmetric backfill)


def combine(parts):
    """parts: {group: metrics dict with key and key_n}; returns the pooled metrics over the groups."""
    out = {}
    keys = [k for k in next(iter(parts.values())) if not k.endswith("_n")]
    for k in keys:
        n = sum(p.get(k + "_n", 0.0) for p in parts.values())
        c = sum(p[k] * p.get(k + "_n", 0.0) for p in parts.values() if p.get(k + "_n", 0.0) > 0)
        out[k] = c / n if n else float("nan")
        out[k + "_n"] = n
    return out


def selected_judge_path():
    p = "runs_mm/judge_selected.json"
    return json.load(open(p))["path"] if os.path.exists(p) else "runs_mm/judge/judge.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--out", default="results/mm_test")
    ap.add_argument("--n", type=int, default=None, help="debug only: first n episodes of each group")
    a = ap.parse_args()
    dev = torch.device("cuda")
    man = ds.load_manifest()
    name = os.path.basename(a.run.rstrip("/"))
    ck = torch.load(os.path.join(a.run, "ckpt_final.pt"), map_location=dev, weights_only=False)
    assert ck.get("manifest") in (None, man["sha256"])
    meta = json.load(open(os.path.join(a.run, "meta.json"))) if os.path.exists(os.path.join(a.run, "meta.json")) else {}
    variant = ck.get("variant") or name.split("_")[1]
    m = MMWorldModel(variant, lm=float(meta.get("lm", ck.get("lm", 0.0)))).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    jpath = a.judge or selected_judge_path()
    jk = torch.load(jpath, map_location=dev, weights_only=False)
    assert jk["manifest"] == man["sha256"]
    judge = Judge().to(dev).eval()
    judge.load_state_dict(jk["model"])
    for p in judge.parameters():
        p.requires_grad_(False)
    groups = json.load(open(os.path.join(ds.ROOT, "eval_layout_groups.json")))
    names = man["eval"]
    pos = {n: i for i, n in enumerate(names)}
    data = ds.TrajData(names, "eval", with_oracle=(variant == "D"), with_geom=(variant == "Geom"))
    lab = ds.load_labels(names, "eval", keys=("vis", "layout", "targets_pos", "targets_vec"))
    t0 = time.time()
    res = {"run": name, "variant": variant, "judge": {"path": jpath, "steps": jk["steps"]}, "episodes": {}}
    eimg, emeta, enames = load_pool("eval", dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        res["judge"]["real_frames_test_pool"] = evaluate_pool(judge, eimg, emeta, dev)
    modes = [("freerun", lambda idx: freerun_eval(m, judge, data, lab, idx, dev)),
             ("onestep", lambda idx: onestep_eval(m, judge, data, lab, idx, dev))]
    if variant in REAL_ONLY_RUNS:
        assert variant in REAL_ONLY_VARIANTS
        modes.append(("freerun_real_only", lambda idx: freerun_eval(m, judge, data, lab, idx, dev, real_only=True)))
    for mode, fn in modes:
        parts = {}
        for g in ("seen", "unseen"):
            idx = sorted(pos[n] for n in groups[g])[:a.n]
            res["episodes"][g] = len(idx)
            parts[g] = fn(idx)
        res[mode] = {"all": combine(parts), **parts}
        print(f"{name} {mode} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res["eval_minutes"] = (time.time() - t0) / 60
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, name + (f"_debug{a.n}" if a.n else "") + ".json")
    json.dump(res, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)
    print(f"TEST_EVAL_DONE {name} -> {out}", flush=True)


if __name__ == "__main__":
    main()
