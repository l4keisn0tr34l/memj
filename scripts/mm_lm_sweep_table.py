"""Writes results/mm_lm_sweep_table.md from results/mm_lm_sweep.json (per-lambda table at 5k and 10k + decision)."""
import json
import sys
src = sys.argv[1] if len(sys.argv) > 1 else "results/mm_lm_sweep.json"
d = json.load(open(src)); R, D = d["results"], d.get("decision", {})
lams = sorted({r["lambda"] for r in R.values()}); steps = sorted({r["step"] for r in R.values()})
rows = [("one-step cosine z-hat vs z (reported, not in the rule)", "onestep_cos_zhat_z", 3, 1),
        ("free-run cosine z-hat vs z, h 1-100 (rule)", "freerun_cos_zhat_z_1_100", 3, 1),
        ("free-run cosine, h 1-10", "freerun_cos_zhat_z_1_10", 3, 1),
        ("free-run cosine, h 51-100", "freerun_cos_zhat_z_51_100", 3, 1),
        ("judge accuracy, frames decoded from z-hat (%), one-step", "judge_acc_decoded_zhat", 1, 100),
        ("judge accuracy, frames decoded from real z (%), one-step", "judge_acc_decoded_real_z", 1, 100),
        ("gap between the two, absolute (pp)", None, 1, 100),
        ("z std per dimension (collapse check)", "z_std_per_dim", 3, 1),
        ("z effective rank (collapse check)", "z_effective_rank", 1, 1),
        ("validation image MSE, teacher-forced (5% filter)", "val_image_mse", 5, 1),
        ("judge free-run accuracy, visible tiles, h 1-100 (%) (selection)", "freerun_judge_tile_acc_1_100", 1, 100),
        ("judge free-run accuracy, seen tiles, h 1-100 (%)", "freerun_judge_tile_seen_1_100", 1, 100),
        ("free-run image MSE, h 1-100", "freerun_image_mse_1_100", 5, 1)]
out = ["# Memory Maze lambda sweep (A seed 0, 500 validation trajectories)", ""]
# judge accuracy next to every results table (user, 25 Dec)
import os
jc = "results/mm_judge_compare.json"
if os.path.exists(jc):
    J = json.load(open(jc)); k = J["kept"]; j = J["judges"][k]
    out += [f"Judge used: the {k} judge ({j['steps']} steps; {j['path']}). Wall/free accuracy on visible tiles: "
            f"real validation frames {100*j['real_frames']['tile_acc']:.1f}%; one-step decoded validation frames of the "
            f"λ = 0 run at 10k {100*j['onestep_decoded_zhat']:.1f}% (decoded from z-hat), "
            f"{100*j['onestep_decoded_real_z']:.1f}% (decoded from real z). Per-λ one-step decoded accuracy is in the "
            "table below.", ""]
for st in steps:
    ls = [l for l in lams if f"lam{l:g}@{st}" in R]
    out += [f"## At {st//1000}k", "", "| measure | " + " | ".join(f"λ = {l:g}" for l in ls) + " |", "|---|" + "---|" * len(ls)]
    for name, key, nd, sc in rows:
        vals = []
        for l in ls:
            r = R[f"lam{l:g}@{st}"]
            v = abs(r["judge_acc_decoded_zhat"] - r["judge_acc_decoded_real_z"]) if key is None else r[key]
            vals.append(f"{v*sc:.{nd}f}")
        out.append(f"| {name} | " + " | ".join(vals) + " |")
    out.append("")
if D:
    out += ["## Checks at the last step (against λ = 0)", ""]
    for l in lams:
        c = D[f"lam{l:g}"]; out.append(f"- λ = {l:g}: {'passes' if c['passes'] else 'fails: ' + '; '.join(c['reasons'])}")
    out += ["", f"Selected: λ = {D['selected']:g} ({D['rule']})", "", "## Launch rule", "", D["launch_rule"], ""]
    out += [f"- {k}: {'yes' if v else 'no'}" for k, v in D["launch_conditions"].items()]
    out += ["", f"Launch: {'yes, via ' + D['launch_via'] if D['launch'] else 'no'}", ""]
open(src.replace(".json", "_table.md"), "w").write("\n".join(out)); print("\n".join(out))
