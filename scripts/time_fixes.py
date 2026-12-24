"""Step time and peak VRAM of Bc vs Bh (soft phase / hard) vs Bu, at the real recipe (GPU shared with other runs:
compare ratios, not absolute times)."""
import time, numpy as np, torch
from pilot.models import WorldModel
from pilot.train import RECIPE, load_split, get_batch, compute_loss
dev = torch.device("cuda")
d = load_split("data/revisit_train.npz", dev, eval_keys=False)
d["cat"] = torch.from_numpy(np.load("data/revisit_train.npz")["cat"]).to(dev)
R = dict(RECIPE)
for name, var, kt, on in [("Bc", "Bc", None, False), ("Bh soft (all)", "Bh", 300, False), ("Bh anneal k=40", "Bh", 40, False),
                          ("Bh hard", "Bh", 8, False), ("Bu (util on)", "Bu", None, True), ("Bc again", "Bc", None, False)]:
    torch.manual_seed(0); m = WorldModel("dec", var).to(dev); m.train()
    opt = torch.optim.AdamW(m.parameters(), 3e-4)
    m.predictor.k_train = kt; m.predictor.step_frac = 0.5 if on else 0.0
    rng = np.random.default_rng(0); gen = torch.Generator(device=dev).manual_seed(0)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(25):
        idx = torch.from_numpy(rng.choice(d["act"].shape[0], R["batch_episodes"], replace=False)).to(dev)
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, logs = compute_loss(m, get_batch(d, idx), rng, R, gen)
        opt.zero_grad(); loss.backward(); opt.step(); torch.cuda.synchronize()
        ts.append(time.time() - t0)
    print(f"{name:16s} {np.median(ts[5:]):.3f} s/step  peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB  "
          + (f"util_on={logs.get('util_on')} kl={logs.get('loss_util_kl', 0):.3f}" if var == "Bu" else ""), flush=True)
    del m, opt; torch.cuda.empty_cache()
