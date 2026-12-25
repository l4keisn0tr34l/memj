"""Memory Maze timing test: s/step and peak VRAM per variant with the approved recipe (nothing changed to fit),
data-loader throughput, and B-soft2hard's soft phase (attention over all ~1,000 candidates).

python -m pilot_mm.timing [--variants Bh_soft,A,B,...] [--steps 20] [--out results/mm_timing.json]
Each variant runs in its own process (an out-of-memory error in one cannot stop the others).
Entries "Bh_soft+ckpt", "+chunkN" (and combinations) time the full recipe with an exact memory fix
(train.loss_backward_exact: same loss and gradients; measurement only, nothing adopted).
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
from .train import RECIPE, compute_loss, loss_backward_exact, to_dev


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
    frac, chunks, ckpt = 1.0, 1, False
    if "+" in name:                                   # exact memory fixes (measurement only): +ckpt, +chunkN
        name, *fx = name.split("+")
        for f in fx:
            if f == "ckpt":
                ckpt = True
            elif f.startswith("chunk"):
                chunks = int(f[5:])
            else:
                raise ValueError(f)
    if "@" in name:
        name, f = name.split("@")
        frac = float(f)
    variant, phase = (name.split("_") + [None])[:2]
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = MMWorldModel(variant, lm=0.1).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    gen = torch.Generator(device=dev).manual_seed(0)
    R = dict(RECIPE)
    if frac != 1.0:
        R.update(tf_targets=max(1, round(R["tf_targets"] * frac)), rollout_starts=max(1, round(R["rollout_starts"] * frac)))
    it = iter(ds.loader(data, 0, 0, warm + steps, R["batch_traj"], workers))
    res = {"variant": variant, "phase": phase, "frac": frac, "chunks": chunks, "ckpt": ckpt, "tf_targets": R["tf_targets"],
           "rollout_starts": R["rollout_starts"], "params": param_report(model)}
    try:
        t_data, times = 0.0, []
        for step in range(warm + steps):
            td = time.time()
            b = to_dev(next(it), dev)
            torch.cuda.synchronize()
            t_data += (time.time() - td) if step >= warm else 0.0
            if variant == "Bh":   # Bh_soft: all candidates; Bh_k{K}: K kept (narrowing phase); Bh_hard: k = 8
                model.predictor.k_train = (b["act"].shape[1] if phase == "soft" else
                                           int(phase[1:]) if phase and phase.startswith("k") else None)
            t = time.time()
            opt.zero_grad(set_to_none=True)
            if chunks == 1 and not ckpt:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, logs, _ = compute_loss(model, b, np.random.default_rng(step), R, gen)
                loss.backward()
                loss = loss.item()
            else:
                loss, logs = loss_backward_exact(model, b, np.random.default_rng(step), R, gen, chunks=chunks, ckpt=ckpt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            if step >= warm:
                times.append(time.time() - t)
        res.update(ok=True, gpu_s_per_step=float(np.mean(times)), gpu_s_per_step_std=float(np.std(times)),
                   data_wait_s_per_step=t_data / steps, loss=float(loss),
                   peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" not in str(e).lower():
            raise
        res.update(ok=False, error="OOM", detail=str(e)[:300],
                   peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    import subprocess
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="Bh_soft,Bh_soft+ckpt,Bh_soft+chunk2,Bh_soft+chunk4,Bh_soft+chunk8,Bh_soft+ckpt+chunk2,Bh_soft+ckpt+chunk4,Bh_hard,A,B,C,D,E,G,Bc")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/mm_timing.json")
    ap.add_argument("--one", default=None, help="internal: time one variant, print its json")
    ap.add_argument("--no_loader", action="store_true", help="skip the loader throughput test")
    a = ap.parse_args()
    names = ds.available_train_names()[:400]
    data = ds.TrajData(names, "train", with_oracle=True)
    if a.one:
        print("RESULT " + json.dumps(time_variant(a.one, data, a.steps, workers=a.workers)), flush=True)
        return
    free, total = torch.cuda.mem_get_info()
    out = {"gpu": torch.cuda.get_device_name(), "gpu_free_mib_at_start": free / 2 ** 20, "gpu_total_mib": total / 2 ** 20,
           "loader": [] if a.no_loader else [loader_throughput(data, workers=w) for w in (2, 4, 6)], "runs": []}
    print(json.dumps(out["loader"]), flush=True)
    for v in a.variants.split(","):
        p = subprocess.run([sys.executable, "-m", "pilot_mm.timing", "--one", v, "--steps", str(a.steps),
                            "--workers", str(a.workers)], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        r = json.loads(line[-1][7:]) if line else {"variant": v, "ok": False, "error": f"process exit {p.returncode}",
                                                   "detail": p.stderr[-600:]}
        r["name"] = v
        out["runs"].append(r)
        print(json.dumps({k: r[k] for k in r if k != "params"}), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
