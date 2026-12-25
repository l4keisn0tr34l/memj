"""Bh chunk table (user, 25 Dec: use the 4-chunk exact fix only while it is needed; run unchunked once the candidate
count fits). Measures Bh's full-recipe training step at kept-candidate counts k with 1, 2 and 4 chunks (each in its
own process, as in the timing test) and records, per chunk count, the largest measured k whose peak reserved VRAM
stays within the budget. Training then uses the fewest chunks whose limit covers the step's k (pilot_mm.train.
bh_chunks); the maths is identical for any chunk count. Also gives the step times for the Bh time estimate.

python -m pilot_mm.bh_chunks --out results/mm_bh_chunks.json"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .train import RECIPE          # first: pilot_mm sets PILOT_N_AGE before pilot.models is imported
from pilot.train import bh_k

GRID = {1: [16, 32, 48, 64, 96, 128, 192, 256, 384, 512], 2: [256, 384, 512, 640, 768, 896, 1001], 4: [1001]}


def measure(k, chunks, steps):
    name = f"Bh_k{k}" + (f"+chunk{chunks}" if chunks > 1 else "")
    p = subprocess.run([sys.executable, "-m", "pilot_mm.timing", "--one", name, "--steps", str(steps)],
                       capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {"ok": False, "error": f"process exit {p.returncode}", "detail": p.stderr[-400:]}
    r.pop("params", None)
    r.update(name=name, k=k, chunks=chunks)
    return r


def estimate_hours(meas, table, steps=50000, T=1001):
    """Bh training time from the measured step times (linear interpolation in k per chunk count)."""
    import numpy as np
    from .train import bh_chunks
    pts = {}
    for m in meas:
        if m.get("ok"):
            pts.setdefault(m["chunks"], []).append((m["k"], m["gpu_s_per_step"]))
    tot = 0.0
    for s in range(0, steps, 50):
        k = bh_k(s, steps, T, RECIPE)
        c = bh_chunks(k, table)
        xs, ys = zip(*sorted(pts[c]))
        tot += 50 * float(np.interp(k, xs, ys))
    return tot / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mm_bh_chunks.json")
    ap.add_argument("--budget_mib", type=float, default=6600.0)
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()
    meas, max_k = [], {}
    for c, ks in GRID.items():
        for k in ks:
            r = measure(k, c, a.steps)
            meas.append(r)
            fits = r.get("ok") and r["peak_reserved_mib"] <= a.budget_mib
            print(json.dumps({x: r.get(x) for x in ("name", "ok", "gpu_s_per_step", "peak_alloc_mib", "peak_reserved_mib")}), flush=True)
            if not fits:
                break
            max_k[c] = k
    hard = measure(8, 1, a.steps)                       # hard phase (k = 8), for the time estimate
    hard["k"] = 8
    meas.append(hard)
    if 4 not in max_k and 1001 not in max_k.values():
        max_k[8] = 10 ** 9                              # 4 chunks did not fit the widest phase: 8 chunks there
    else:
        max_k[max(max_k)] = 10 ** 9                     # the largest fitting chunk count covers everything above
    out = {"budget_peak_reserved_mib": a.budget_mib, "max_k": {str(c): k for c, k in sorted(max_k.items())},
           "measurements": meas}
    try:
        out["estimated_hours_50k"] = estimate_hours(meas, {int(c): k for c, k in out["max_k"].items()})
    except Exception as e:                              # estimate only; the table is what training needs
        out["estimate_error"] = str(e)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "measurements"}), flush=True)


if __name__ == "__main__":
    main()
