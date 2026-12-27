"""Memory Maze job queue: python -m pilot_mm.queue --jobs A:0,A:1,... --lm 0.1 --steps 50000 --parallel P --out runs_mm
Runs pilot_mm.train jobs, at most P at once, in the given order; a failed job is retried twice (it resumes from its
checkpoint); finished jobs (train_done.json) are skipped. With --post, the command runs after each job finishes (and
for skipped finished jobs whose post marker is missing). Exit 1 if any job failed for good."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

MIN_FREE_DISK_GIB = 25.0


def _check_free_disk(min_gib: float = MIN_FREE_DISK_GIB) -> str | None:
    """Return a failure message if /mnt/c (when mounted) or the repo filesystem has < min_gib GiB free."""
    for label, path in (("C:", "/mnt/c"), ("repo", ".")):
        if not os.path.exists(path):
            continue
        free_gib = shutil.disk_usage(path).free / (1024 ** 3)
        if free_gib < min_gib:
            return f"{label} free disk {free_gib:.2f} GiB < {min_gib:.1f} GiB threshold"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--out", default="runs_mm")
    ap.add_argument("--logs", default="logs/runs_mm")
    ap.add_argument("--extra", default="")
    ap.add_argument("--max_seed", type=int, default=0,
                    help="hard gate: halt before starting any job with seed > max_seed unless approved")
    ap.add_argument("--allow_multi_seed", action="store_true")
    ap.add_argument("--allow_e_bh_seeds_1_2", action="store_true",
                    help="scoped gate: allow ONLY (E,1), (Bh,1), (E,2), (Bh,2) when logs/ALLOW_MM_E_BH_SEEDS_1_2 and logs/mm_seed0_post.done exist")
    ap.add_argument("--post", default="", help="command run after each finished job, {run} = its run directory "
                    "(e.g. the test evaluation); one at a time, before the next job starts; one retry")
    a = ap.parse_args()
    os.makedirs(a.logs, exist_ok=True)
    jobs = [(v, int(s)) for v, s in (j.split(":") for j in a.jobs.split(","))]
    pending = [j for j in jobs if not os.path.exists(os.path.join(a.out, f"mm_{j[0]}_s{j[1]}", "train_done.json"))]
    print(f"{len(pending)} jobs pending", flush=True)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    running, failed, retries = [], [], {}

    def post(name):
        if not a.post:
            return
        rdir = os.path.join(a.out, name)
        mark = os.path.join(rdir, "post_done")
        if os.path.exists(mark):
            return
        cmd = a.post.replace("{run}", rdir)
        for attempt in (1, 2):
            with open(os.path.join(a.logs, name + ".post.log"), "a") as lf:
                rc = subprocess.run(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
            print(f"[{time.strftime('%H:%M:%S')}] post {name}: {'ok' if rc == 0 else f'FAILED rc={rc}'} (attempt {attempt})", flush=True)
            if rc == 0:
                open(mark, "w").close()
                return
        failed.append(name + " (post)")

    for v, s in jobs:
        if (v, s) not in pending:
            post(f"mm_{v}_s{s}")
    while pending or running:
        while pending and len(running) < a.parallel:
            if os.path.exists("logs/OVERNIGHT_HALT"):
                print(f"[{time.strftime('%H:%M:%S')}] HALTED: logs/OVERNIGHT_HALT present (no new jobs started)", flush=True)
                pending.clear()
                break
            disk_err = _check_free_disk()
            if disk_err is not None:
                os.makedirs("logs", exist_ok=True)
                open("logs/PAUSE_GRID", "a").close()
                print(f"[{time.strftime('%H:%M:%S')}] HALTED_LOW_DISK: {disk_err}; keeping logs/PAUSE_GRID intact and not starting next job", flush=True)
                pending.clear()
                break
            v, s = pending[0]
            if s > a.max_seed:
                allow_all = a.allow_multi_seed and os.path.exists("logs/ALLOW_MM_SEEDS_1_2")
                allow_e_bh = (
                    a.allow_e_bh_seeds_1_2
                    and os.path.exists("logs/ALLOW_MM_E_BH_SEEDS_1_2")
                    and os.path.exists("logs/mm_seed0_post.done")
                    and (v, s) in {("E", 1), ("Bh", 1), ("E", 2), ("Bh", 2)}
                )
                if not (allow_all or allow_e_bh):
                    print(f"[{time.strftime('%H:%M:%S')}] HALTED before mm_{v}_s{s}: seed > {a.max_seed} not permitted by seed gate", flush=True)
                    pending.clear()
                    break
            pending.pop(0)
            name = f"mm_{v}_s{s}"
            cmd = [sys.executable, "-m", "pilot_mm.train", "--variant", v, "--seed", str(s), "--steps", str(a.steps),
                   "--lm", a.lm, "--out", a.out] + a.extra.split()
            lf = open(os.path.join(a.logs, name + ".log"), "a")
            running.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), name, lf, time.time(), (v, s)))
            print(f"[{time.strftime('%H:%M:%S')}] start {name}", flush=True)
        time.sleep(15)
        still = []
        for p, name, lf, t0, job in running:
            rc = p.poll()
            if rc is None:
                still.append((p, name, lf, t0, job))
                continue
            lf.close()
            status = "done" if rc == 0 else f"FAILED rc={rc}"
            if rc != 0:
                retries[name] = retries.get(name, 0) + 1
                if retries[name] <= 2:
                    pending.append(job)
                    status += f", re-queued (retry {retries[name]})"
                else:
                    failed.append(name)
            print(f"[{time.strftime('%H:%M:%S')}] {status} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if rc == 0:
                post(name)
        running = still
    print(f"all finished; failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
