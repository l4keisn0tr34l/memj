"""Run a set of training jobs with a fixed number running at once. Finished runs (result.json) are skipped,
interrupted runs resume from their latest checkpoint.

Usage:
  python -m pilot.runqueue --study original --steps 30000 --parallel 3
  python -m pilot.runqueue --study extension --steps 30000 --parallel 3
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def jobs_for(study):
    jobs = []
    if study == "original":
        for seed in (0, 1, 2):
            for setting in ("revisit", "control"):
                for v in "ABCDEFG":
                    jobs.append(("dec", v, setting, seed))
    elif study == "extension":
        for seed in (0, 1, 2):
            for arch in ("jepa", "jedi"):
                for v in "ABDE":
                    jobs.append((arch, v, "revisit", seed))
    elif study == "bsup":          # diagnostic: B-nopose-supervised (Bc + ranking loss), revisit, 3 seeds
        jobs = [("dec", "Bs", "revisit", s) for s in (0, 1, 2)]
    elif study == "fixes_bh":      # retrieval fix: B-soft2hard, revisit, 3 seeds (run one at a time: 4.3 GB soft phase)
        jobs = [("dec", "Bh", "revisit", s) for s in (0, 1, 2)]
    elif study == "fixes_bu":      # retrieval fix: B-util, revisit, 3 seeds
        jobs = [("dec", "Bu", "revisit", s) for s in (0, 1, 2)]
    elif study == "bcontent":      # follow-up: B without pose in its retrieval query/keys
        for seed in (0, 1, 2):
            for setting in ("revisit", "control"):
                jobs.append(("dec", "Bc", setting, seed))
    elif study == "lm_main":       # grid latent-matching rerun (user order: A and B first, then Bh, then Bc, then D)
        jobs = [("dec", v, "revisit", s) for v in ("A", "B", "Bh", "Bc", "D") for s in (0, 1, 2)]
    elif study == "long":          # follow-up: 1000-step prefix on a 41x41 map (run with PILOT_N=41 PILOT_PREFIX=1000 PILOT_N_AGE=25)
        for seed in (0, 1, 2):
            for v in "ABCD":
                jobs.append(("dec", v, "revisit", seed))
    else:
        raise ValueError(study)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--logs", default="logs/runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--extra", default="", help="extra pilot.train arguments, e.g. '--lm 0.1'")
    ap.add_argument("--heavy", default="", help="variant whose run needs more VRAM (e.g. Bh): at most one at a time, "
                                                  "and then at most --heavy_parallel runs in total")
    ap.add_argument("--heavy_parallel", type=int, default=2)
    ap.add_argument("--pause_file", default="", help="while this file exists, start no new jobs (running ones finish)")
    args = ap.parse_args()
    os.makedirs(args.logs, exist_ok=True)
    pending = [j for j in jobs_for(args.study)
               if not os.path.exists(os.path.join(args.out, f"{j[0]}_{j[2]}_{j[1]}_s{j[3]}", "result.json"))]
    print(f"{len(pending)} jobs pending", flush=True)
    running = []
    failed = []
    env = dict(os.environ, PILOT_CONCURRENCY=str(args.parallel), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    retries = {}
    while pending or running:
        while pending and len(running) < args.parallel:
            if args.pause_file and os.path.exists(args.pause_file):
                break
            heavy_running = any(n.split("_")[2] == args.heavy for _, n, _, _ in running)
            nxt_heavy = pending[0][1] == args.heavy
            limit = args.heavy_parallel if (heavy_running or nxt_heavy) and args.heavy else args.parallel
            if len(running) >= limit or (nxt_heavy and heavy_running):
                break
            arch, v, setting, seed = pending.pop(0)
            name = f"{arch}_{setting}_{v}_s{seed}"
            cmd = [sys.executable, "-m", "pilot.train", "--arch", arch, "--variant", v, "--setting", setting,
                   "--seed", str(seed), "--steps", str(args.steps), "--out", args.out, "--data", args.data] + args.extra.split()
            lf = open(os.path.join(args.logs, name + ".log"), "a")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            running.append((p, name, lf, time.time()))
            print(f"[{time.strftime('%H:%M:%S')}] start {name}", flush=True)
        time.sleep(10)
        still = []
        for p, name, lf, t0 in running:
            rc = p.poll()
            if rc is None:
                still.append((p, name, lf, t0))
                continue
            lf.close()
            status = "done" if rc == 0 else f"FAILED rc={rc}"
            if rc != 0:
                # e.g. a transient GPU out-of-memory with 4 jobs at once: retry (resumes from ckpt_latest.pt)
                retries[name] = retries.get(name, 0) + 1
                if retries[name] <= 2:
                    arch, setting, v, seed = name.split("_")
                    pending.append((arch, v, setting, int(seed[1:])))
                    status += f", re-queued (retry {retries[name]})"
                else:
                    failed.append(name)
            print(f"[{time.strftime('%H:%M:%S')}] {status} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        running = still
    print(f"all finished; failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
