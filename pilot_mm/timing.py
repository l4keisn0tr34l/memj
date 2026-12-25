"""Memory Maze timing test: s/step and peak VRAM per variant with the approved recipe (nothing changed to fit),
data-loader throughput, and B-soft2hard's soft phase (attention over all ~1,000 candidates).

python -m pilot_mm.timing [--variants Bh_soft,A,B,...] [--steps 20] [--out results/mm_timing.json]
Uses the first 400 available training trajectories (timing only; no manifest needed, nothing is saved but the json).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .models import MMWorldModel, param_report
from . import dataset as ds
from .train import RECIPE, compute_loss, to_dev


def loader_throughput(data, n_batches=40, workers=4):
    it = iter(ds.loader(data, 0, 0, n_batches, RECIPE["batch_traj"], workers))
    next(it)
    t = time.time()
    for _ in range(n_batches - 1):
        next(it)
    dt = time.time() - t
    return {"workers": workers, "traj_per_s": (n_batches - 1) * RECIPE["batch_traj"] / dt,
            "s_per_batch": dt / (n_batches - 1)}


def time_variant(name, data, steps, warm=3, workers=4):
    variant, phase = (name.split("_") + [None])[:2]
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = MMWorldModel(variant, lm=0.1).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    gen = torch.Generator(device=dev).manual_seed(0)
    R = dict(RECIPE)
    it = iter(ds.loader(data, 0, 0, warm + steps, R["batch_traj"], workers))
    res = {"variant": variant, "phase": phase, "params": param_report(model)}
    try:
        t_data, times = 0.0, []
        for step in range(warm + steps):
            td = time.time()
            b = to_dev(next(it), dev)
            torch.cuda.synchronize()
            t_data += (time.time() - td) if step >= warm else 0.0
            if variant == "Bh":
                model.predictor.k_train = b["act"].shape[1] if phase == "soft" else None
            t = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, logs, _ = compute_loss(model, b, np.random.default_rng(step), R, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            if step >= warm:
                times.append(time.time() - t)
        res.update(ok=True, gpu_s_per_step=float(np.mean(times)), gpu_s_per_step_std=float(np.std(times)),
                   data_wait_s_per_step=t_data / steps, loss=loss.item(),
                   peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20)
    except torch.cuda.OutOfMemoryError as e:
        res.update(ok=False, error="OOM", detail=str(e)[:300],
                   peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="Bh_soft,Bh_hard,A,B,C,D,E,G,Bc")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/mm_timing.json")
    a = ap.parse_args()
    names = ds.available_train_names()[:400]
    data = ds.TrajData(names, "train", with_oracle=True)
    free, total = torch.cuda.mem_get_info()
    out = {"gpu": torch.cuda.get_device_name(), "gpu_free_mib_at_start": free / 2 ** 20, "gpu_total_mib": total / 2 ** 20,
           "loader": [loader_throughput(data, workers=w) for w in (2, 4, 6)], "runs": []}
    print(json.dumps(out["loader"]), flush=True)
    for v in a.variants.split(","):
        r = time_variant(v, data, a.steps, workers=a.workers)
        out["runs"].append(r)
        print(json.dumps({k: r[k] for k in r if k != "params"}), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
