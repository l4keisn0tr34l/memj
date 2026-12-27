"""Memory Maze official offline map-probe table (context comparison vs. Memory Maze Table 4 & S4WM Table 6).

Reads results/mm_mapprobe/mm_*_s*.json -> results/mm_probe_table.md.
Prints all three comparability caveats directly below the table (not our headline metric).
"""
from __future__ import annotations

import glob
import json
import numpy as np

ORDER = ["A", "B", "D", "Geom", "Bc", "Bh", "E", "C", "G"]
NAMES = {
    "A": "A window (ours)",
    "B": "B learned pose (ours)",
    "D": "D oracle (ours)",
    "Geom": "Geom frustum pose+FOV (ours)",
    "Bc": "Bc content-only scorer (no pose in Q/K, ours)",
    "Bh": "Bh content-only scorer, soft-to-hard (no pose in Q/K, ours)",
    "E": "E random (ours)",
    "C": "C full history (ours)",
    "G": "G GRU (ours)",
}

# Verified PDF numbers (user-confirmed 26 Dec 2026)
PUBLISHED_MM = [
    ("Constant baseline (Memory Maze Table 4)", "80.8", "23.9"),
    ("VAE, no memory (Memory Maze Table 4)", "84.1 ± 0.3", "17.2 ± 0.2"),
    ("RSSM (Memory Maze Table 4)", "89.0 ± 0.3", "8.3 ± 0.3"),
    ("VAE+GRU TBTT (Memory Maze Table 4)", "90.0 ± 0.1", "7.8 ± 0.2"),
    ("RSSM TBTT (Memory Maze Table 4)", "94.0 ± 0.5", "6.2 ± 0.3"),
    ("Supervised oracle (Memory Maze Table 4)", "99.7 ± 0.1", "0.3 ± 0.1"),
]

PUBLISHED_S4WM = [
    ("RSSM-TBTT (S4WM Table 6)", "95.0", "5.4"),
    ("TSSM-XL (S4WM Table 6)", "86.4", "10.2"),
    ("S4WM (S4WM Table 6)", "88.4", "8.9"),
    ("S5WM (S4WM Table 6)", "98.3", "1.8"),
]


def main():
    R = {}
    for f in sorted(glob.glob("results/mm_mapprobe/mm_*_s[0-9].json")):
        d = json.load(open(f))
        R.setdefault(d["variant"], {})[int(d["run"].rsplit("_s", 1)[1])] = d
    vs = [v for v in ORDER if v in R]

    def fmt(v, get, sc=1.0, nd=1):
        xs = [get(R[v][s]) * sc for s in sorted(R[v])]
        m = f"{np.mean(xs):.{nd}f}"
        return m + (" (" + ", ".join(f"{x:.{nd}f}" for x in xs) + ")" if len(xs) > 1 else "")

    out = [
        "# Memory Maze 9×9 Official Offline Map-Probe Results (Context Comparison)",
        "",
        "Protocol: separate 4-hidden-layer MLPs (`1024` units, `LayerNorm eps=1e-3` + `ELU`, `Adam 3e-4 eps=1e-5`, "
        "matching Memory Maze `arXiv:2210.13383` Table `hparams_probe`), natural state (`[h_t, z_t]` for window/C; "
        "raw 3×360 GRU states + `z_t` for G), pose in WallsProbe only (no pose in ObjectsProbe), fixed step budget "
        "on 11,100 training trajs, scored on steps 500–1000 of all 1,000 official eval trajectories.",
        "",
        "## Our Variants (11,100 trajs, 50k steps, +pose input)",
        "",
        "| Variant | Seeds | Probe steps (plateau?) | Walls Acc all (%) ↑ | Seen-layout (%) | Unseen-layout (%) | Objects MSE all ↓ | Seen MSE | Unseen MSE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in vs:
        ss = sorted(R[v])
        def _step_lbl(d):
            if "training" in d:
                return f"{d['training']['steps_used']//1000}k(fixed)"
            return f"{d['plateau']['steps_used']//1000}k({'Y' if d['plateau']['plateau_reached'] else 'N'})"
        st_str = ", ".join(_step_lbl(R[v][s]) for s in ss)
        out.append(
            f"| {NAMES[v]} | {','.join(map(str, ss))} | {st_str} | "
            f"{fmt(v, lambda d: d['mapprobe']['all']['walls_acc'], 100, 1)} | "
            f"{fmt(v, lambda d: d['mapprobe']['seen']['walls_acc'], 100, 1)} | "
            f"{fmt(v, lambda d: d['mapprobe']['unseen']['walls_acc'], 100, 1)} | "
            f"{fmt(v, lambda d: d['mapprobe']['all']['objects_mse'], 1, 2)} | "
            f"{fmt(v, lambda d: d['mapprobe']['seen']['objects_mse'], 1, 2)} | "
            f"{fmt(v, lambda d: d['mapprobe']['unseen']['objects_mse'], 1, 2)} |"
        )

    out += [
        "",
        "## Published Reference Numbers (29,000 trajs, 1M steps, NO pose input to world model)",
        "",
        "| Method | Walls Acc (%) ↑ | Objects MSE ↓ |",
        "|---|---:|---:|",
    ]
    for name, w, o in PUBLISHED_MM + PUBLISHED_S4WM:
        out.append(f"| {name} | {w} | {o} |")

    out += [
        "",
        "### Context Caveats (Not Directly Comparable; Not Our Headline Metric)",
        "1. **Training data & budget:** Our models were trained on **11,100 trajectories for 50k steps** (batch 8 × 128 TF + 16×4 RO), vs. **29,000 trajectories for 1M steps** in Memory Maze and S4WM.",
        "2. **Pose input asymmetry:** Our world models received `agent_pos` and `agent_dir` as inputs during training, whereas published Memory Maze and S4WM models receive **images and actions only** (pose enters only the probe).",
        "3. **Global-map probe bias:** Predicting the entire 9×9 map from a single step's `[h_t, z_t]` structurally favors running-map / full-history models (`C`, `G`, RSSM, S4WM) over on-demand retrieval (`B, D, Geom, Bc, Bh`), whose `h_t` retrieves only the 8 frames relevant to the *next local view*. Our headline evaluation remains the 100-step free-run rollout.",
    ]
    open("results/mm_probe_table.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
