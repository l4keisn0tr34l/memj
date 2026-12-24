"""Measure B-util's utility scale u_j = CE(no memory) - CE({j}) on B-without-pose checkpoints (val split), to set
tau_min and the warm-up threshold. Same target/candidate sampling as training."""
import json, sys
import numpy as np, torch
from pilot.models import WorldModel
from pilot.train import RECIPE, load_split, get_batch, utility_loss
dev = torch.device("cuda")
d = load_split("data/revisit_val.npz", dev, eval_keys=False)
d["cat"] = torch.from_numpy(np.load("data/revisit_val.npz")["cat"]).to(dev)
R = dict(RECIPE, util_tau_min=1e-9)
out = {}
for ck in sys.argv[1:]:
    m = WorldModel("dec", "Bc").to(dev)
    m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["model"]); m.train()
    rng = np.random.default_rng(0); gen = torch.Generator(device=dev).manual_seed(0)
    U, SD = [], []
    for b in range(8):
        idx = torch.from_numpy(rng.choice(d["act"].shape[0], 32, replace=False)).to(dev)
        bt = get_batch(d, idx)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            H = m.encoder(bt["obs"]); T = H.shape[1]
            t = torch.from_numpy(rng.integers(0, T - 1, size=(32, 32))).to(dev)
            m.predictor.rank_info = {}
            _, info = m.predictor.features(H, bt["act"], bt["pose"], t, bt["oracle_idx"], gen)
            ri, m.predictor.rank_info = m.predictor.rank_info, None
            _, logs, _ = utility_loss(m, bt, H, t, info, ri, R, gen)
            U.append(m.predictor.util_dbg[0].float().cpu()); SD.append(m.predictor.util_dbg[1].float().cpu())
    u = torch.cat(U); sd = torch.cat(SD)
    q = lambda x, p: float(torch.quantile(x, p))
    agg = {"n_targets": len(u), "u_mean_all16": float(u.mean()), "u_mean_top8": float(u[:, :8].mean()),
           "u_mean_rand8": float(u[:, 8:].mean()), "u_absmedian": float(u.abs().median()),
           "u_best_of16_mean": float(u.max(1).values.mean()),
           "std_p10": q(sd, .1), "std_p25": q(sd, .25), "std_median": q(sd, .5), "std_p75": q(sd, .75), "std_p90": q(sd, .9)}
    out[ck] = agg
    print(ck, json.dumps({k: round(v, 5) for k, v in agg.items()}), flush=True)
json.dump(out, open("results/util_scale.json", "w"), indent=1)
