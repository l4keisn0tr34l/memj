"""Writes results/lm_sweep_table.md from results/lm_sweep.json (per-lambda table at 5k and 10k + decision)."""
import json
d = json.load(open("results/lm_sweep.json")); R, D = d["results"], d["decision"]
lams = sorted({r["lambda"] for r in R.values()}); steps = sorted({r["step"] for r in R.values()})
tag = lambda l: f"lam{l:g}"
rows = [("one-step cosine z-hat vs z (not used for the rule)", "cos_zhat_z", 3, 1),
        ("free-run cosine z-hat vs z, h 1-100", "freerun_cos_zhat_z_1_100", 3, 1),
        ("free-run cosine, h 1-10", "freerun_cos_zhat_z_1_10", 3, 1),
        ("free-run cosine, h 51-100", "freerun_cos_zhat_z_51_100", 3, 1),
        ("decoder accuracy on z-hat (%), one-step", "decoder_cell_acc_on_zhat", 1, 100),
        ("decoder accuracy on real z (%), one-step", "decoder_cell_acc_on_real_z", 1, 100),
        ("gap between acc(z-hat) and acc(real z), absolute (pp)", None, 1, 100),
        ("cosine between z of different frames", "cos_z_different_frames", 3, 1),
        ("z std per dimension (collapse check)", "z_std_per_dim", 3, 1),
        ("z effective rank (collapse check)", "z_effective_rank", 1, 1),
        ("validation CE (image filter)", "val_ce", 4, 1),
        ("validation free-run accuracy, all in-map, h 1-100 (%) (selection)", "val_freerun_all_1_100", 1, 100),
        ("validation free-run accuracy, memory cells, h 1-100 (%)", "val_freerun_memory_1_100", 1, 100)]
out = ["# Grid lambda sweep (A seed 0, validation episodes)", ""]
for st in steps:
    out += [f"## At {st//1000}k", "", "| measure | " + " | ".join(f"λ = {l:g}" for l in lams) + " |",
            "|---|" + "---|" * len(lams)]
    for name, key, nd, sc in rows:
        vals = []
        for l in lams:
            r = R[f"{tag(l)}@{st}"]
            v = abs(r["decoder_cell_acc_on_zhat"] - r["decoder_cell_acc_on_real_z"]) if key is None else r[key]
            vals.append(f"{v*sc:.{nd}f}")
        out.append(f"| {name} | " + " | ".join(vals) + " |")
    out.append("")
out += ["## Checks at 10k (against λ = 0)", ""]
for l in lams:
    c = D[tag(l)]; out.append(f"- λ = {l:g}: {'passes' if c['passes'] else 'fails: ' + '; '.join(c['reasons'])}")
out += ["", f"Selected: λ = {D['selected']:g} ({D['rule']})", "", "## Launch rule", ""]
out += [f"- {k}: {'yes' if v else 'NO'}" for k, v in D["launch_conditions"].items()]
out += ["", f"Launch: {'yes' if D['launch'] else 'no'}", ""]
open("results/lm_sweep_table.md", "w").write("\n".join(out)); print("\n".join(out))
