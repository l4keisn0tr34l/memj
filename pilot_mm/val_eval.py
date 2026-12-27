"""Memory Maze validation-only evaluation of a trained run (500 held-out val trajectories; never touches test).

Used for model/hyperparameter selection (e.g., comparing lambda = 0 vs lambda = 0.01 across A, B, Bc, Bh on
validation episodes only, per the approved 26 Dec protocol).

Computes on man["val"]:
  - freerun_eval (5 x 100-step free-runs per val trajectory = 2,500 rollouts): raw & balanced tile accuracy,
    wall/free recall, wall F1, image MSE, object metrics, free-run cos(z-hat, z), retrieval diagnostics.
  - freerun_real_only for REAL_ONLY_RUNS (E, Bc, Bh, Geom).
  - onestep_eval (first --onestep_n val trajectories, default 100): one-step cos(z-hat, z), decoded z-hat vs real-z
    judge accuracy, one-step memory joint coverage.
  - z representation geometry on real val frames: z_std_per_dim, z_effective_rank, and cos_z_different_frames
    (random unrelated frame pairs, so raw free-run cosine is always read against the anisotropy floor).

Usage:
  .venv/bin/python -m pilot_mm.val_eval runs_mm_lam001/mm_B_s0 --out results/mm_val
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from . import dataset as ds
from .evaluate import REAL_ONLY_VARIANTS, freerun_eval, onestep_eval
from .judge import Judge
from .models import MMWorldModel
from .test_eval import REAL_ONLY_RUNS, selected_judge_path
from .train import collapse_stats
from .val_split import DEFAULT_SPLIT_PATH, make_or_load_val_split


@torch.no_grad()
def latent_geometry(model, data, dev, n_traj: int = 16, n_pairs: int = 4096):
    """Compute z_std_per_dim, z_effective_rank, and cos_z_different_frames on real validation frames."""
    zs = []
    use_amp = dev.type == "cuda"
    for i in range(min(n_traj, len(data))):
        img = data[i]["image"][None].to(dev)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.encoder(img)[0].float()
        else:
            z = model.encoder(img)[0].float()
        zs.append(z)
    Z = torch.cat(zs, dim=0)                                        # [M, D]
    std, rank = collapse_stats(Z, n=min(2048, Z.shape[0]), seed=0)
    g = torch.Generator(device=Z.device).manual_seed(0)
    M = Z.shape[0]
    i1 = torch.randint(0, M, (n_pairs,), generator=g, device=Z.device)
    i2 = torch.randint(0, M, (n_pairs,), generator=g, device=Z.device)
    # Exclude exact same frame indices
    same = i1 == i2
    if same.any():
        i2 = torch.where(same, (i2 + 1) % M, i2)
    z1 = F.normalize(Z[i1], dim=-1)
    z2 = F.normalize(Z[i2], dim=-1)
    cos_diff = float((z1 * z2).sum(dim=-1).mean().item())
    l2_diff = float((Z[i1] - Z[i2]).norm(dim=-1).mean().item())
    return {
        "z_std_per_dim": float(std),
        "z_effective_rank": float(rank),
        "cos_z_different_frames": cos_diff,
        "l2_z_different_frames": l2_diff,
        "n_frames": int(M),
    }


def evaluate_val_run(
    run_dir: str,
    judge_path: str | None = None,
    out_dir: str = "results/mm_val",
    tag: str | None = None,
    n: int | None = None,
    onestep_n: int = 100,
    dev_str: str = "cuda",
    data_root: str = ds.ROOT,
    val_split_json: str = DEFAULT_SPLIT_PATH,
    subset: str = "all",
):
    dev = torch.device(dev_str)
    man_path = os.path.join(data_root, "manifest.json")
    man = ds.load_manifest(man_path)
    name = os.path.basename(run_dir.rstrip("/"))
    ck = torch.load(os.path.join(run_dir, "ckpt_final.pt"), map_location=dev, weights_only=False)
    assert ck.get("manifest") in (None, man["sha256"])
    meta_p = os.path.join(run_dir, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    variant = ck.get("variant") or name.split("_")[1]
    lm = float(meta.get("lm", ck.get("lm", 0.0)))
    stem = tag or f"{name}_lam{lm:g}" + (f"_{subset}" if subset != "all" else "")

    m = MMWorldModel(variant, lm=lm).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()

    jpath = judge_path or selected_judge_path()
    jk = torch.load(jpath, map_location=dev, weights_only=False)
    assert jk["manifest"] == man["sha256"]
    judge = Judge().to(dev).eval()
    judge.load_state_dict(jk["model"])
    for p in judge.parameters():
        p.requires_grad_(False)

    if subset == "all":
        names = man["val"]
    elif subset in ("tune", "verdict"):
        sp = make_or_load_val_split(man_path, val_split_json, n_tune=100, seed=42)
        names = sp[subset]
    else:
        raise ValueError(f"Unknown val subset: {subset}")
    names = names[:n] if n else names
    data = ds.TrajData(names, "val", root=data_root, with_oracle=(variant == "D"), with_geom=(variant == "Geom"))
    lab = ds.load_labels(names, "val", root=data_root, keys=("vis", "layout", "targets_pos", "targets_vec"))
    idx = list(range(len(names)))

    t0 = time.time()
    geom_stats = latent_geometry(m, data, dev, n_traj=min(16, len(names)))
    fr = freerun_eval(m, judge, data, lab, idx, dev)
    os_ = onestep_eval(m, judge, data, lab, idx[:min(onestep_n, len(idx))], dev)

    res = {
        "run": name,
        "tag": stem,
        "run_dir": run_dir,
        "variant": variant,
        "lm": lm,
        "split": f"val_{subset}" if subset != "all" else "val",
        "n_episodes": len(names),
        "n_onestep_episodes": min(onestep_n, len(idx)),
        "judge": {"path": jpath, "steps": jk["steps"]},
        "latent_geometry": geom_stats,
        "freerun": fr,
        "onestep": os_,
    }
    if variant in REAL_ONLY_RUNS:
        assert variant in REAL_ONLY_VARIANTS
        res["freerun_real_only"] = freerun_eval(m, judge, data, lab, idx, dev, real_only=True)
    res["eval_minutes"] = (time.time() - t0) / 60.0

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, stem + (f"_debug{n}" if n else "") + ".json")
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    print(f"VAL_EVAL_DONE {stem} ({len(names)} val eps, {res['eval_minutes']:.2f} min) -> {out}", flush=True)
    return res, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--out", default="results/mm_val")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n", type=int, default=None, help="debug/test only: first n val episodes")
    ap.add_argument("--onestep_n", type=int, default=100)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--data_root", default=ds.ROOT)
    ap.add_argument("--val_split_json", default=DEFAULT_SPLIT_PATH)
    ap.add_argument("--subset", choices=("all", "tune", "verdict"), default="all")
    a = ap.parse_args()
    evaluate_val_run(a.run, a.judge, a.out, a.tag, a.n, a.onestep_n, a.dev, a.data_root, a.val_split_json, a.subset)


if __name__ == "__main__":
    main()
