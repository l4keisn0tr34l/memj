"""Cost benchmark for the proposed long-history follow-up (no training, synthetic data).

Measures, for decoder variants A, B, C, D, the seconds per training step and peak GPU memory of the
unchanged training recipe at a given episode length, and the time / memory of free-running evaluation.
Usage: .venv/bin/python scripts/bench_long_history.py --T 1100 --prefix 1000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import pilot.evaluate as ev
from pilot.models import WorldModel
from pilot.train import RECIPE, compute_loss


def synth(n, T, W, K, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 7, (n, T, 7, 7), generator=g, dtype=torch.uint8)
    act = torch.randint(0, 4, (n, T), generator=g, dtype=torch.uint8)
    pose = torch.stack([torch.randint(0, 19, (n, T), generator=g), torch.randint(0, 19, (n, T), generator=g),
                        torch.randint(0, 4, (n, T), generator=g)], -1).to(torch.uint8)
    s = torch.arange(T)[None, :, None]
    jmax = s - 1 - W
    oi = (torch.rand(n, T, K, generator=g) * (jmax + 1).clamp(min=1)).long()
    oi = torch.where(jmax >= 0, oi, torch.full_like(oi, -1))
    d = {"obs": obs, "act": act, "pose": pose, "oracle_idx": oi,
         "oracle_ncover": torch.zeros(n, T, dtype=torch.uint8),
         "cat": torch.randint(0, 3, (n, T, 49), generator=g).to(torch.uint8),
         "mem_real": torch.zeros(n, T, 49, dtype=torch.bool)}
    return {k: v.to(dev) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1100)
    ap.add_argument("--prefix", type=int, default=1000)
    ap.add_argument("--variants", default="ABCD")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--eval_eps", type=int, default=20)
    ap.add_argument("--eval_chunk", type=int, default=20)
    args = ap.parse_args()
    dev = torch.device("cuda")
    R = RECIPE
    out = {}
    for v in args.variants:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        m = WorldModel("dec", v, W=R["W"], k=R["k"]).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=R["lr"], betas=R["betas"])
        batch = synth(R["batch_episodes"], args.T, R["W"], R["k"], dev)
        rng = np.random.default_rng(0)
        gen = torch.Generator(device=dev).manual_seed(0)
        m.train()
        times = []
        try:
            for i in range(args.steps + 3):
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = compute_loss(m, batch, rng, R, gen)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
                if i >= 3:
                    times.append(time.time() - t0)
            train = {"sec_per_step": float(np.mean(times)),
                     "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20}
        except torch.cuda.OutOfMemoryError as e:
            train = {"oom": str(e).split("\n")[0]}
        del batch, opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ev.PREFIX = args.prefix
        test = synth(args.eval_eps, args.T, R["W"], R["k"], dev, seed=1)
        m.eval()
        try:
            torch.cuda.synchronize()
            t0 = time.time()
            ev.run_mode(m, None, test, "free_running", seed=0, chunk=args.eval_chunk, S=1)
            torch.cuda.synchronize()
            fr = time.time() - t0
            evinfo = {"free_running_sec": fr, "episodes": args.eval_eps, "chunk": args.eval_chunk,
                      "est_free_running_min_500_eps": fr * 500 / args.eval_eps / 60,
                      "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2 ** 20}
        except torch.cuda.OutOfMemoryError as e:
            evinfo = {"oom": str(e).split("\n")[0]}
        out[v] = {"train": train, "eval": evinfo}
        print(v, json.dumps(out[v]), flush=True)
        del m, test
    print(json.dumps({"T": args.T, "prefix": args.prefix, "results": out}))


if __name__ == "__main__":
    main()
