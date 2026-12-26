"""Measure cos_z_different_frames and FR cosine margins for Memory Maze sweep (10k) and final 50k checkpoints (CPU)."""
from __future__ import annotations

import json
import os
import torch

from pilot_mm.models import MMWorldModel
from pilot_mm import dataset as ds
from pilot_mm.val_eval import latent_geometry


def main():
    torch.set_num_threads(6)
    dev = torch.device("cpu")
    man = ds.load_manifest()
    val_data = ds.TrajData(man["val"][:16], "val", with_oracle=False)
    sweep = json.load(open("results/mm_lm_sweep.json"))["results"]

    out = {"sweep_10k_val16": {}, "final_50k_val16": {}}
    for lam in (0, 0.01, 0.1, 1):
        k = f"lam{lam:g}@10000"
        p = f"runs_mm_sweep/lam{lam:g}/mm_A_s0/ckpt_step10000.pt"
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location=dev, weights_only=False)
        m = MMWorldModel("A", lm=float(lam)).to(dev).eval()
        m.load_state_dict(ck["model"])
        g = latent_geometry(m, val_data, dev, n_traj=16, n_pairs=4096)
        fr_cos = sweep[k]["freerun_cos_zhat_z_1_100"]
        fr_cos_10 = sweep[k]["freerun_cos_zhat_z_1_10"]
        fr_cos_51 = sweep[k]["freerun_cos_zhat_z_51_100"]
        os_cos = sweep[k]["onestep_cos_zhat_z"]
        d = g["cos_z_different_frames"]
        g.update({
            "freerun_cos_1_100": fr_cos,
            "freerun_cos_1_10": fr_cos_10,
            "freerun_cos_51_100": fr_cos_51,
            "onestep_cos": os_cos,
            "margin_fr_1_100": fr_cos - d,
            "margin_fr_1_10": fr_cos_10 - d,
            "margin_fr_51_100": fr_cos_51 - d,
            "margin_onestep": os_cos - d,
        })
        out["sweep_10k_val16"][f"lam{lam:g}"] = g
        print(
            f"sweep {k:13s}: FR={fr_cos:.3f} (h1-10={fr_cos_10:.3f}, h51-100={fr_cos_51:.3f}) | "
            f"diff={d:.3f} | margin={fr_cos-d:+.3f} (h1-10={fr_cos_10-d:+.3f}, h51={fr_cos_51-d:+.3f}) | "
            f"1step={os_cos:.3f} (m={os_cos-d:+.3f}) | std={g['z_std_per_dim']:.3f} rank={g['z_effective_rank']:.1f}",
            flush=True,
        )

    for v in ("A", "B", "D", "Bc"):
        p = f"runs_mm/mm_{v}_s0/ckpt_final.pt"
        tp = f"results/mm_test/mm_{v}_s0.json"
        if not (os.path.exists(p) and os.path.exists(tp)):
            continue
        ck = torch.load(p, map_location=dev, weights_only=False)
        m = MMWorldModel(v, lm=0.0).to(dev).eval()
        m.load_state_dict(ck["model"])
        g = latent_geometry(m, val_data, dev, n_traj=16, n_pairs=4096)
        tr = json.load(open(tp))
        fr_cos = tr["freerun"]["all"]["cos_zhat_z_h1_100"]
        fr_cos_10 = tr["freerun"]["all"]["cos_zhat_z_h1_10"]
        fr_cos_51 = tr["freerun"]["all"]["cos_zhat_z_h51_100"]
        os_cos = tr["onestep"]["all"]["cos_zhat_z"]
        d = g["cos_z_different_frames"]
        g.update({
            "freerun_cos_1_100_test": fr_cos,
            "freerun_cos_1_10_test": fr_cos_10,
            "freerun_cos_51_100_test": fr_cos_51,
            "onestep_cos_test": os_cos,
            "margin_fr_1_100": fr_cos - d,
            "margin_fr_1_10": fr_cos_10 - d,
            "margin_fr_51_100": fr_cos_51 - d,
            "margin_onestep": os_cos - d,
        })
        out["final_50k_val16"][f"mm_{v}_s0"] = g
        print(
            f"final mm_{v}_s0 (50k): FR={fr_cos:.3f} (h1-10={fr_cos_10:.3f}, h51-100={fr_cos_51:.3f}) | "
            f"diff={d:.3f} | margin={fr_cos-d:+.3f} (h51={fr_cos_51-d:+.3f}) | "
            f"1step={os_cos:.3f} (m={os_cos-d:+.3f}) | std={g['z_std_per_dim']:.3f} rank={g['z_effective_rank']:.1f}",
            flush=True,
        )

    with open("results/mm_sweep_anisotropy.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote results/mm_sweep_anisotropy.json")


if __name__ == "__main__":
    main()
