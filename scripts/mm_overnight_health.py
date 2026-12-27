"""Overnight supervisor health check (read-only except /tmp/mm_overnight_stall.json and PAUSE_GRID re-touch).

Checks all 8 required conditions:
  1. logs/PAUSE_GRID present (re-touches if missing AND flags failure)
  2. At most 1 root training job on the GPU (correctly ignores PyTorch DataLoader child workers)
  3. GPU temperature <= 85 C
  4. Free disk >= 25 GB on both /home/aarnav/attjep and /mnt/c (when mounted)
  5. No NaN/inf loss or grad_norm in the active run's train_log.jsonl
  6. No fatal CUDA OOM / unhandled exception in the active run's log or permanent queue failure
  7. No stalled training step counter (no step increase for >= 30 min while pilot_mm.train is running)
  8. No unapproved Seed-1 run (runs_mm/mm_*_s1 or --seed 1 without logs/ALLOW_MM_SEEDS_1_2)

Exit code 0 = healthy, 1 = health failure (prints JSON summary to stdout).
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

STALL_STATE = "/tmp/mm_overnight_stall.json"
STALL_LIMIT_SEC = 1800   # 30 min
MAX_TEMP_C = 85.0
MIN_DISK_GB = 25.0


def _root_train_procs():
    """Return list of (pid, cmd) for root training processes (excluding PyTorch DataLoader workers)."""
    out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,args="], text=True)
    matches = {}
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, args = int(parts[0]), int(parts[1]), parts[2]
        if ("pilot_mm.train" in args or "pilot.train" in args) and "grep" not in args and "mm_overnight_health" not in args:
            matches[pid] = (ppid, args)
    roots = [(pid, args) for pid, (ppid, args) in matches.items() if ppid not in matches]
    return roots


def _gpu_stats():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        util, mem_u, mem_t, temp = [float(x.strip()) for x in out.split(",")]
        return {"util_pct": util, "mem_used_mib": mem_u, "mem_total_mib": mem_t, "temp_c": temp}
    except Exception as e:
        return {"error": str(e)}


def _disk_free_gb(path):
    if not os.path.exists(path):
        return None
    st = shutil.disk_usage(path)
    return st.free / (1024 ** 3)


def _proc_start_time(pid: int) -> float | None:
    try:
        return os.stat(f"/proc/{pid}").st_ctime
    except OSError:
        return None


def _active_run_dir(roots):
    if not roots:
        return None
    _, args = roots[0]
    m_v = re.search(r"--variant\s+(\S+)", args)
    m_s = re.search(r"--seed\s+(\d+)", args)
    m_o = re.search(r"--out\s+(\S+)", args)
    if m_v and m_s:
        out_dir = m_o.group(1) if m_o else "runs_mm"
        return os.path.join(out_dir, f"mm_{m_v.group(1)}_s{m_s.group(1)}")
    return None


def main():
    failures = []
    info = {"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. PAUSE_GRID present
    if not os.path.exists("logs/PAUSE_GRID"):
        open("logs/PAUSE_GRID", "a").close()
        failures.append("PAUSE_GRID_MISSING (re-touched logs/PAUSE_GRID)")
    info["pause_grid_present"] = True

    # 2. Root training processes on GPU
    roots = _root_train_procs()
    info["n_root_train_procs"] = len(roots)
    info["root_train_procs"] = [{"pid": p, "cmd": c} for p, c in roots]
    if len(roots) > 1:
        failures.append(f"MULTIPLE_TRAIN_PROCS ({len(roots)} root training jobs active)")

    # 3. GPU temp
    gpu = _gpu_stats()
    info["gpu"] = gpu
    if "error" in gpu:
        failures.append(f"NVIDIA_SMI_ERROR ({gpu['error']})")
    elif gpu["temp_c"] > MAX_TEMP_C:
        failures.append(f"GPU_OVERHEAT ({gpu['temp_c']:.1f} C > {MAX_TEMP_C} C)")

    # 4. Free disk >= 25 GB on repo filesystem and Windows C:
    disk_repo = _disk_free_gb("/home/aarnav/attjep")
    disk_c = _disk_free_gb("/mnt/c")
    info["disk_free_gb"] = {"repo": round(disk_repo, 1) if disk_repo is not None else None,
                            "win_c": round(disk_c, 1) if disk_c is not None else None}
    if disk_repo is not None and disk_repo < MIN_DISK_GB:
        failures.append(f"LOW_DISK_REPO ({disk_repo:.1f} GB < {MIN_DISK_GB} GB)")
    if disk_c is not None and disk_c < MIN_DISK_GB:
        failures.append(f"LOW_DISK_C ({disk_c:.1f} GB < {MIN_DISK_GB} GB)")

    # 5 & 7. NaN/inf loss + stalled step counter on active training run
    active_dir = _active_run_dir(roots)
    info["active_run_dir"] = active_dir
    if active_dir:
        root_pid = roots[0][0]
        proc_t0 = _proc_start_time(root_pid)
        tlog = os.path.join(active_dir, "train_log.jsonl")
        last_step = -1
        last_loss = None
        if os.path.exists(tlog):
            with open(tlog) as f:
                lines = f.readlines()[-20:]
            for ln in reversed(lines):
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                if "val" in d and isinstance(d["val"], dict):
                    for vk, vv in d["val"].items():
                        if vv is None or not math.isfinite(float(vv)):
                            failures.append(f"NON_FINITE_VAL_LOSS ({active_dir} step={d.get('step')} {vk}={vv})")
                if "step" in d and "loss" in d:
                    last_step = int(d["step"])
                    last_loss = d["loss"]
                    gn = d.get("grad_norm", 0.0)
                    if (last_loss is None or not math.isfinite(float(last_loss))
                            or gn is None or not math.isfinite(float(gn))):
                        failures.append(f"NON_FINITE_LOSS ({active_dir} step={last_step} loss={last_loss} gn={gn})")
                    break
        info["active_step"] = None if last_step < 0 else last_step
        info["active_loss"] = last_loss
        # Track stall across invocations (including hangs at step 0 before train_log.jsonl exists)
        now = time.time()
        prev = json.load(open(STALL_STATE)) if os.path.exists(STALL_STATE) else {}
        if prev.get("run_dir") == active_dir and prev.get("pid") == root_pid and prev.get("step") == last_step:
            stalled_sec = now - float(prev.get("ts", now))
            info["stalled_sec"] = round(stalled_sec, 1)
            if stalled_sec >= STALL_LIMIT_SEC:
                failures.append(f"STALLED_TRAINING ({active_dir} stuck at step {last_step} for {stalled_sec/60:.1f} min)")
        else:
            with open(STALL_STATE, "w") as f:
                json.dump({"run_dir": active_dir, "pid": root_pid, "step": last_step, "ts": now}, f)
            info["stalled_sec"] = 0.0

        # 6. Check active run stdout/stderr log for fatal OOM / unhandled crash written during THIS process lifetime
        run_name = os.path.basename(active_dir)
        out_base = os.path.basename(os.path.dirname(active_dir))
        log_cand = os.path.join("logs", out_base, f"{run_name}.log")
        if os.path.exists(log_cand):
            log_mtime = os.path.getmtime(log_cand)
            if proc_t0 is None or log_mtime >= proc_t0 - 1.0:
                tail = open(log_cand, errors="ignore").read()[-4000:]
                if "Traceback (most recent call last):" in tail:
                    failures.append(f"FATAL_ERROR_IN_LOG ({log_cand})")

    # Check permanent queue failures in the current queue session of main or E/Bh seeds 1-2 queue logs
    for qlog, pat in (
        ("logs/mm_main_queue.log", r"Seed-0 queue waiting|resuming Seed-0-only queue"),
        ("logs/mm_e_bh_seeds12_queue.log", r"START_E_BH_SEEDS_1_2"),
    ):
        if os.path.exists(qlog):
            qtext = open(qlog, errors="ignore").read()
            markers = list(re.finditer(pat, qtext))
            qtail = qtext[markers[-1].start():] if markers else qtext[-2000:]
            m_fails = re.findall(r"all finished; failed:\s*(\[[^\]]+\])", qtail)
            if m_fails and m_fails[-1] != "[]":
                failures.append(f"QUEUE_PERMANENT_FAILURE ({qlog}: {m_fails[-1]})")

    # 8. Unapproved Seed-1/2 check (only E/Bh s1/s2 allowed after mm_seed0_post.done + ALLOW_MM_E_BH_SEEDS_1_2)
    allow_all = os.path.exists("logs/ALLOW_MM_SEEDS_1_2")
    allow_e_bh = os.path.exists("logs/ALLOW_MM_E_BH_SEEDS_1_2") and os.path.exists("logs/mm_seed0_post.done")
    approved_dirs = {"runs_mm/mm_E_s1", "runs_mm/mm_Bh_s1", "runs_mm/mm_E_s2", "runs_mm/mm_Bh_s2"}
    approved_pairs = {("E", "1"), ("Bh", "1"), ("E", "2"), ("Bh", "2")}
    s12_dirs = sorted(set(glob.glob("runs_mm/mm_*_s1") + glob.glob("runs_mm/mm_*_s2")))
    bad_dirs = [d for d in s12_dirs if not (allow_all or (allow_e_bh and d in approved_dirs))]
    bad_procs = []
    for p, c in roots:
        ms = re.search(r"--seed\s+([1-9]\d*)\b", c)
        if not ms:
            continue
        mv = re.search(r"--variant\s+(\S+)", c)
        pair = (mv.group(1) if mv else "", ms.group(1))
        if not (allow_all or (allow_e_bh and pair in approved_pairs)):
            bad_procs.append((p, c))
    if bad_dirs or bad_procs:
        failures.append(f"UNAPPROVED_SEED1_2 (dirs={bad_dirs}, procs={len(bad_procs)})")

    info["ok"] = len(failures) == 0
    info["failures"] = failures
    print(json.dumps(info, indent=2))
    sys.exit(0 if info["ok"] else 1)


if __name__ == "__main__":
    main()
