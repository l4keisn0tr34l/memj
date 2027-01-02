#!/usr/bin/env bash
# L32 job (PC): Memory Maze seed 0, Bh only (A at L32 runs on the Colab L4; user, 2 Jan), 50k steps, lm 0, --rollout_starts 2 --rollout_len 32 (branch icwm-l32).
# Same env and flags as the icwm chain (logs_icwm/chain.sh) except the two rollout flags; scoring exactly as the chain
# (pilot_mm.test_eval <run> --judge <plateau judge> --out results/mm_test); for Bh also the picker diagnostic
# scripts/mm_picker_tf_vs_fr.py as made for seed 0 (defaults: split eval, 34 trajectories, CPU; once normal, once
# --real_only). Each result is committed (explicit paths; index lock wait; 3 tries), pushed and announced by ntfy.
# ONLY AFTER THE USER CONFIRMS THE REVIEW. Launch detached:
#   setsid nohup bash logs_l32/l32_run.sh > logs_l32/l32_run.out 2>&1 < /dev/null &
set -uo pipefail

W=/home/aarnav/attjep-l32
cd "$W" || exit 1
PY=/home/aarnav/attjep/.venv/bin/python
export MM_DATA=/home/aarnav/attjep/data_mm/9x9
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NTFY_URL=https://ntfy.sh/memj-bh-8c3075fbdcc9c296
JUDGE=/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt
S0=/home/aarnav/attjep/runs_mm
FLAGS="--seed 0 --steps 50000 --lm 0 --rollout_starts 2 --rollout_len 32 --out runs_mm"
L=logs_l32
EV=$L/events.log
mkdir -p "$L/runs" results/mm_test results/mm_picker_diag

echo $$ > "$L/chain.pid"
ts() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }
ev() { echo "[$(ts)] $*" | tee -a "$EV"; }
notify() { local i; for i in 1 2 3; do curl -s --max-time 15 -d "$1" "$NTFY_URL" >/dev/null 2>&1 && { ev "ntfy: $1"; return 0; }; sleep 10; done; ev "ntfy FAILED: $1"; }
c_free() { "$PY" -I -c 'import os; s=os.statvfs("/mnt/c"); print(f"{s.f_bavail*s.f_frsize/2**30:.2f}")'; }

PGID=$(ps -o pgid= -p $$ | tr -d ' ')
ev "L32 job start: pid=$$ pgid=$PGID (pid==pgid: $([ "$$" = "$PGID" ] && echo yes || echo NO)); code $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
setsid nohup bash "$L/disk_watchdog.sh" "$L/chain.pid" > "$L/disk_watchdog.out" 2>&1 < /dev/null &
sleep 3
ev "disk watchdog launched (own session, SIGSTOP below 25 GiB): $(pgrep -f "$L/disk_watchdog.sh" | tr '\n' ' ')"

gpu_idle() {   # as the icwm chain gate: no compute app, < 1500 MiB used, no pilot/q1/item1 python process
  local apps used procs="" p
  apps=$(timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  used=$(timeout 30 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  for p in $(pgrep -f 'pilot_mm\.(train|test_eval|queue|judge|item1)|pilot\.(train|runqueue)|attjep-q1|q1\.|item1_eval|crosscheck'); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python*) procs+="$p:$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-80) ";; esac
  done
  GPU_STATE="compute_apps=$apps mem_used=${used:-?}MiB procs=[${procs}]"
  [ "${apps:-1}" = "0" ] && [ -n "$used" ] && [ "$used" -lt 1500 ] && [ -z "$procs" ]
}

gates() {   # $1 = label; up to 30 min for an idle GPU; C: >= 27 GiB free
  local i f
  for i in $(seq 60); do gpu_idle && break; sleep 30; done
  if ! gpu_idle; then ev "GATE FAIL ($1): GPU not idle after 30 min: $GPU_STATE"; return 1; fi
  f=$(c_free)
  if ! "$PY" -I -c "import sys; sys.exit(0 if float('$f') >= 27 else 1)"; then ev "GATE FAIL ($1): C: free $f GiB < 27"; return 1; fi
  ev "gates ok ($1): $GPU_STATE; C: free $f GiB"; GATE_FREE=$f
}

meta_check() {   # $1 = variant. vs seed 0: only name and the two rollout settings may differ (args gain 2 keys)
  "$PY" -I - "$S0/mm_$1_s0/meta.json" "runs_mm/mm_$1_L32_s0/meta.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v})
    return out
fa, fb = flat(a), flat(b)
diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
allowed = {"name", "recipe.rollout_starts", "recipe.rollout_len", "args.rollout_starts", "args.rollout_len"}
ok = set(diff) <= allowed and fb["recipe.rollout_starts"] == 2 and fb["recipe.rollout_len"] == 32
print(("META OK" if ok else "META MISMATCH") + ": differing keys " + ", ".join(f"{k}: {fa.get(k)!r} -> {fb.get(k)!r}" for k in diff))
sys.exit(0 if ok else 1)
PY
}

progress() {   # $1 = run name; prints "step mean_s_per_step eta_ist"
  "$PY" -I - "runs_mm/$1/train_log.jsonl" <<'PY'
import json, sys, datetime
rows = [json.loads(l) for l in open(sys.argv[1]) if '"sec_per_step"' in l]
rows = [r for r in rows if r["step"] > 0]
if not rows: print("0 nan -"); sys.exit()
sps = sum(r["sec_per_step"] for r in rows) / len(rows)
step = rows[-1]["step"]
eta = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))) + datetime.timedelta(seconds=sps * (50000 - step))
print(step, f"{sps:.4f}", eta.strftime("%d %b %H:%M IST"))
PY
}

commit_push() {   # $1 = message title, rest = files
  local title=$1; shift
  local files=("$@") lock try ok=0 w
  lock="$(git rev-parse --git-dir)/index.lock"
  local msg="$title

L32 run (seed 0, 50,000 steps, lambda 0, rollout_starts 2 x rollout_len 32; otherwise the e8fd2b0 recipe).
Files: ${files[*]}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_019EeKrngwMMxMFtVGGALiga"
  for try in 1 2 3; do
    w=0; while [ -e "$lock" ] && [ $w -lt 120 ]; do sleep 10; w=$((w + 1)); done
    if [ -e "$lock" ]; then ev "commit try $try: $lock held for 20 min"
    elif git add -- "${files[@]}" && git commit -q -m "$msg" -- "${files[@]}"; then ok=1; break
    else ev "commit try $try failed"; fi
    sleep 60
  done
  if [ $ok = 0 ]; then ev "COMMIT FAILED 3 times: $title"; notify "L32 $title: COMMIT FAILED 3 times (files kept)"; return 1; fi
  ev "committed: $(git log --oneline -1)"
  for try in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 120 git push -u origin icwm-l32 >> "$L/push.log" 2>&1; then
      ev "pushed icwm-l32"; notify "L32 $title: committed and pushed (icwm-l32)"; return 0
    fi
    ev "push try $try failed"; sleep 60
  done
  notify "L32 $title: committed locally but PUSH FAILED 3 times"; return 1
}

run_one() {   # $1 = variant
  local v=$1 name=mm_$1_L32_s0 try rc tp r500=0 r25k=0 metaok=0 st sps eta out
  for try in 1 2 3; do
    gates "$name train try $try" || { notify "L32 FAILED: $name not started (gate: see logs_l32/events.log)"; return 1; }
    ev "start $name (try $try): $PY -m pilot_mm.train --variant $v $FLAGS"
    notify "L32 START $name (try $try), C: free ${GATE_FREE} GiB"
    "$PY" -m pilot_mm.train --variant "$v" $FLAGS >> "$L/runs/$name.log" 2>&1 &
    tp=$!
    echo "$tp" > "$L/train.pid"
    ev "$name training pid $tp"
    while kill -0 "$tp" 2>/dev/null; do
      sleep 30
      if [ $metaok = 0 ] && [ -f "runs_mm/$name/meta.json" ] && [ "runs_mm/$name/meta.json" -nt "$L/chain.pid" ]; then
        if out=$(meta_check "$v"); then ev "$name $out"; metaok=1
        else ev "$name $out -> pausing training (SIGSTOP pid $tp)"; kill -STOP "$tp"
             notify "L32 FAILED: $name recipe differs from seed 0 beyond the rollout flags; training paused (SIGSTOP)"; return 1; fi
      fi
      if [ -f "runs_mm/$name/train_log.jsonl" ]; then
        read -r st sps eta < <(progress "$name")
        if [ $r500 = 0 ] && [ "${st:-0}" -ge 500 ]; then r500=1; ev "$name: step $st, $sps s/step, ETA $eta"; notify "L32 $name running: $sps s/step at step $st, ETA $eta"; fi
        if [ $r25k = 0 ] && [ "${st:-0}" -ge 25000 ]; then r25k=1; ev "$name halfway: step $st, ETA $eta"; notify "L32 $name halfway: step $st, ETA $eta"; fi
      fi
    done
    wait "$tp"; rc=$?
    if [ -f "runs_mm/$name/train_done.json" ]; then
      ev "done $name training (rc=$rc): $(cat runs_mm/$name/train_done.json)"; notify "L32 FINISHED training $name; scoring next"; break
    fi
    ev "FAILED $name training try $try (rc=$rc): $(tail -3 "$L/runs/$name.log" | tr '\n' ' ' | cut -c1-400)"
    notify "L32 FAILED $name training try $try (rc=$rc)$([ $try -lt 3 ] && echo '; retrying (resumes from checkpoint)')"
    [ $try = 3 ] && return 1
  done
  for try in 1 2; do
    gates "$name score try $try" || { notify "L32 FAILED: $name scoring not started (gate)"; return 1; }
    ev "score $name (try $try): $PY -m pilot_mm.test_eval runs_mm/$name --judge $JUDGE --out results/mm_test"
    rm -f "$L/score_marker"; touch "$L/score_marker"
    "$PY" -m pilot_mm.test_eval "runs_mm/$name" --judge "$JUDGE" --out results/mm_test >> "$L/runs/$name.post.log" 2>&1; rc=$?
    if [ $rc = 0 ] && [ "results/mm_test/$name.json" -nt "$L/score_marker" ]; then
      touch "runs_mm/$name/post_done"
      modes=$("$PY" -I -c "import json; d=json.load(open('results/mm_test/$name.json')); print(' '.join(k for k in ('freerun','onestep','freerun_real_only') if k in d), d['judge']['path'])")
      ev "scored $name -> results/mm_test/$name.json (modes + judge: $modes)"
      if [ "$v" = Bh ] && [[ " $modes " != *" freerun_real_only "* ]]; then ev "Bh result has NO real-only mode"; notify "L32 FAILED: $name scored without the real-only mode"; return 1; fi
      commit_push "Memory Maze $name: test results" "results/mm_test/$name.json"
      return 0
    fi
    ev "FAILED scoring $name try $try (rc=$rc)"; notify "L32 FAILED scoring $name try $try (rc=$rc)"
  done
  return 1
}

picker() {   # Bh picker diagnostics, as made for seed 0 (CPU; defaults: split eval, n_traj 34): normal, then --real_only
  local name=mm_Bh_L32_s0 mode stem rc files=()
  for mode in normal real_only; do
    stem=$name$([ $mode = real_only ] && echo _real_only)
    if [ -f "results/mm_picker_diag/${stem}_tf_vs_fr.json" ]; then
      ev "picker $mode: ${stem}_tf_vs_fr.json exists; not recomputed"
    else
      ev "picker $mode: CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY scripts/mm_picker_tf_vs_fr.py runs_mm/$name $([ $mode = real_only ] && echo --real_only)"
      CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=/tmp/mpl PYTHONPATH=. nice -n 10 "$PY" scripts/mm_picker_tf_vs_fr.py "runs_mm/$name" \
        $([ $mode = real_only ] && echo --real_only) >> "$L/runs/$name.picker_$mode.log" 2>&1; rc=$?
      if [ $rc != 0 ] || [ ! -f "results/mm_picker_diag/${stem}_tf_vs_fr.json" ]; then
        ev "picker $mode FAILED rc=$rc: $(tail -3 "$L/runs/$name.picker_$mode.log" | tr '\n' ' ' | cut -c1-300)"; notify "L32 FAILED: picker diagnostic ($mode) for $name"; return 1
      fi
      ev "picker $mode done -> results/mm_picker_diag/${stem}_tf_vs_fr.json"
    fi
    files+=("results/mm_picker_diag/${stem}_tf_vs_fr.json")
    [ -f "figures/mm_picker_diag/${stem}_tf_vs_fr_rank.png" ] && files+=("figures/mm_picker_diag/${stem}_tf_vs_fr_rank.png")
  done
  [ -z "$(git status --porcelain -- "${files[@]}")" ] && { ev "picker: outputs already committed"; return 0; }
  commit_push "Memory Maze mm_Bh_L32_s0: picker diagnostics (normal and real-only)" "${files[@]}"
}

FAILED=""
for v in Bh; do   # user, 2 Jan 2027 IST: only Bh on the PC; A at L32 runs on the Colab L4
  if [ -f "results/mm_test/mm_${v}_L32_s0.json" ]; then ev "mm_${v}_L32_s0 already scored; skipping"; continue; fi
  run_one "$v" || { FAILED="mm_${v}_L32_s0"; break; }
done
if [ -z "$FAILED" ]; then picker || FAILED="Bh picker"; fi
if [ -z "$FAILED" ]; then ev "ALL DONE"; notify "L32 ALL DONE (PC): Bh at L32 trained, scored, picker diagnostics committed and pushed"
else ev "STOPPED after failure in $FAILED"; notify "L32 STOPPED after failure in $FAILED (see logs_l32/events.log)"; fi
ev "L32 job exit"
