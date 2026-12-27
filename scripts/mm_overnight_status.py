"""Generate STATUS_MORNING.md at every overnight milestone or halt (read-only except writing STATUS_MORNING.md)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess


IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def _ist_str(ts: float | None = None) -> str:
    d = dt.datetime.fromtimestamp(ts, IST) if ts is not None else dt.datetime.now(IST)
    return d.strftime("%d %b %Y %H:%M IST")


def _mtime_ist(path: str) -> str:
    return _ist_str(os.path.getmtime(path)) if os.path.exists(path) else "—"


def _read_text(path: str) -> str:
    return open(path).read().strip() if os.path.exists(path) else ""


def _health_snapshot() -> dict:
    try:
        out = subprocess.check_output(
            [".venv/bin/python", "scripts/mm_overnight_health.py"],
            stderr=subprocess.STDOUT,
            text=True,
        )
        return json.loads(out)
    except subprocess.CalledProcessError as e:
        try:
            return json.loads(e.output)
        except Exception:
            return {"ok": False, "failures": [e.output.strip()[:300]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="RUNNING")
    ap.add_argument("--step", default="")
    ap.add_argument("--failure", default="")
    ap.add_argument("--out", default="STATUS_MORNING.md")
    args = ap.parse_args()

    h = _health_snapshot()
    lines = [
        f"# Overnight Status — {_ist_str()}",
        "",
        f"- **Supervisor state:** `{args.state}`" + (f" (current/last step: `{args.step}`)" if args.step else ""),
        f"- **Failure / halt reason:** `{args.failure or 'None'}`",
        f"- **Guardrails:** `logs/PAUSE_GRID`={'present' if os.path.exists('logs/PAUSE_GRID') else 'MISSING'}, "
        f"`logs/ALLOW_MM_SEEDS_1_2`={'present' if os.path.exists('logs/ALLOW_MM_SEEDS_1_2') else 'absent (seeds 1-2 gated)'}",
    ]

    gpu = h.get("gpu", {})
    if "temp_c" in gpu:
        lines.append(
            f"- **Hardware:** GPU `{gpu['util_pct']:.0f}%` util, `{gpu['mem_used_mib']:.0f}/{gpu['mem_total_mib']:.0f} MiB`, "
            f"`{gpu['temp_c']:.1f} °C` | Disk free: repo `{h.get('disk_free_gb', {}).get('repo')} GB`, "
            f"C: `{h.get('disk_free_gb', {}).get('win_c')} GB`"
        )
    if h.get("active_run_dir"):
        lines.append(
            f"- **Currently training:** `{h['active_run_dir']}` at step `{h.get('active_step')}` "
            f"(loss `{h.get('active_loss')}`, stalled `{h.get('stalled_sec', 0):.0f}s`)"
        )
    else:
        lines.append("- **Currently training:** none (evaluating, probing, or completed)")

    lines += ["", "## Completed Milestones (IST)", "", "| Milestone | Status | Completed Time (IST) |", "|---|---|---|"]
    milestones = [
        ("mm_A_s0 (λ=0)", "results/mm_test/mm_A_s0.json"),
        ("mm_B_s0 (λ=0)", "results/mm_test/mm_B_s0.json"),
        ("mm_D_s0 (λ=0)", "results/mm_test/mm_D_s0.json"),
        ("mm_Bc_s0 (λ=0)", "results/mm_test/mm_Bc_s0.json"),
        ("mm_Bh_s0 (λ=0)", "results/mm_test/mm_Bh_s0.json"),
        ("mm_E_s0 (λ=0)", "results/mm_test/mm_E_s0.json"),
        ("mm_C_s0 (λ=0)", "results/mm_test/mm_C_s0.json"),
        ("mm_G_s0 (λ=0)", "results/mm_test/mm_G_s0.json"),
        ("mm_Geom_s0 (λ=0)", "results/mm_test/mm_Geom_s0.json"),
        ("Seed-0 Post (backfill + Geom + 9 MapProbes)", "logs/mm_seed0_post.done"),
        ("E s0 Picker Diagnostics (probs + TF-vs-FR)", "results/mm_picker_diag/mm_E_s0.json"),
        ("mm_A_s0 (λ=0.01)", "results/mm_test_lam001/mm_A_s0.json"),
        ("mm_B_s0 (λ=0.01)", "results/mm_test_lam001/mm_B_s0.json"),
        ("mm_Bh_s0 (λ=0.01)", "results/mm_test_lam001/mm_Bh_s0.json"),
        ("λ=0.01 Post + Validation Verdict", "logs/mm_lam001_post.done"),
    ]
    for lbl, path in milestones:
        done = os.path.exists(path)
        lines.append(f"| {lbl} | {'DONE' if done else 'pending'} | {_mtime_ist(path) if done else '—'} |")

    # Geom quick highlight if finished
    if os.path.exists("results/mm_test/mm_Geom_s0.json"):
        gd = json.load(open("results/mm_test/mm_Geom_s0.json"))
        gf = gd["freerun"]["all"]
        gr = gd["freerun_real_only"]["all"]
        gbal = 0.5 * (gf["wall_rec_all_h1_100"] + gf["free_rec_all_h1_100"]) * 100
        grbal = 0.5 * (gr["wall_rec_all_h1_100"] + gr["free_rec_all_h1_100"]) * 100
        lines += [
            "",
            "## Geom s0 Highlight (Non-Learned Pose+FOV Frustum Cover)",
            f"- **Normal:** `{gf['tile_all_h1_100']*100:.1f}%` raw / `{gbal:.1f}%` bal, img MSE `{gf['imgmse_h1_100']:.4f}`, "
            f"cos `{gf['cos_zhat_z_h1_100']:.3f}`, joint cov `{gf.get('retr_joint_cov_h1_100', 0)*100:.1f}%` (`share real {gf.get('retr_frac_real_h1_100', 0)*100:.1f}%`).",
            f"- **Geom-real (`< t0`):** `{gr['tile_all_h1_100']*100:.1f}%` raw / `{grbal:.1f}%` bal, img MSE `{gr['imgmse_h1_100']:.4f}`, "
            f"cos `{gr['cos_zhat_z_h1_100']:.3f}`, joint cov `{gr.get('retr_joint_cov_h1_100', 0)*100:.1f}%`.",
        ]

    # Embed main Seed-0 test table (includes E-real vs B/Bc/Bh plain >1 pp verdict + rank table!)
    tt = _read_text("results/mm_test_table.md")
    if tt:
        lines += ["", "---", "", tt]

    # Embed official MapProbe table alongside published numbers
    pt = _read_text("results/mm_probe_table.md")
    if pt:
        lines += ["", "---", "", pt]

    # Embed λ = 0 vs λ = 0.01 comparison & validation-only verdict (reported, never acted on!)
    lt = _read_text("results/mm_lam001_comparison.md")
    if lt:
        lines += ["", "---", "", lt]

    # Always include explicit Needs Your Decision section
    lines += [
        "",
        "---",
        "",
        "## Needs Your Decision",
        "1. **Seeds 1–2 & `λ` choice (NEVER auto-launched; `logs/ALLOW_MM_SEEDS_1_2` remains absent):**",
        "   - If `λ = 0.01` passed the validation rule (`results/mm_lam001_decision.json`): choose **(a)** keep main 3-seed table at `λ = 0` and report `λ = 0.01` separately, or **(b)** switch main table to `λ = 0.01` and re-run Seed 0 of all variants.",
        "   - Otherwise decide whether to launch Seeds 1–2 at `λ = 0` or pivot first to iso-frame longer training rollouts (`L = 32 > W = 16`, [LONGER_ROLLOUT_PROPOSAL.md](LONGER_ROLLOUT_PROPOSAL.md)).",
        "2. **Post-Seed-0 pose framing (`F1` vs. `F3` only; `F2` is parked):** choose between **(F1)** truly pose-free visual world model (remove pose from `X`, `mtok`, and scorer) and **(F3)** privileged-pose training → pose-free deployment, informed by `E-real`, `Geom`, `C`, and `MapProbe`.",
        "3. **Any failure above (if halted):** review the exact failure reason before restarting.",
    ]

    with open(args.out + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
