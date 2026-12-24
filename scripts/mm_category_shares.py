"""Share of maze tiles per category over free-run steps 501-1000 (true trajectory visibility, ray-cast)."""
import io, sys, zipfile
import numpy as np
sys.path.insert(0, "/home/aarnav/attjep")
from pilot_mm.raycast import visible_tiles

zpath, n_eps = sys.argv[1], int(sys.argv[2])
z = zipfile.ZipFile(zpath)
names = sorted(n for n in z.namelist() if n.endswith(".npz"))[:n_eps]
PREFIX = 500
for W in (16, 32, 64):
    tot = np.zeros(4); tot_wall = np.zeros(4); tot_free = np.zeros(4)
    for nm in names:
        d = np.load(io.BytesIO(z.read(nm)))
        L = d["maze_layout"][0]
        V = visible_tiles(L, d["agent_pos"], d["agent_dir"])          # [1001,9,9]; index = observation index
        T = V.shape[0]
        cum = np.cumsum(V, 0)                                        # cum[t] = sightings in obs 0..t
        prefix_seen = cum[PREFIX]                                    # seen in obs 0..500 (real context)
        for t in range(PREFIX + 1, T):
            seen_before = cum[t - 1] > 0
            inwin = (cum[t - 1] - (cum[t - 1 - W] if t - 1 - W >= 0 else 0)) > 0
            mem_prefix = ~inwin & (prefix_seen > 0)
            mem_fr = ~inwin & seen_before & (prefix_seen == 0)
            never = ~seen_before
            for i, m in enumerate((inwin, mem_prefix, mem_fr, never)):
                tot[i] += m.sum(); tot_wall[i] += (m & (L == 0)).sum(); tot_free[i] += (m & (L == 1)).sum()
    names_c = ["in-window", "memory (seen in steps 0-500)", "seen only in free-run part, outside window", "never seen before t"]
    print(f"W={W}  (tiles x steps, {n_eps} eval episodes, steps 501-1000)")
    for i, c in enumerate(names_c):
        print(f"   {c:45s} all {tot[i]/tot.sum():.3f}   wall tiles {tot_wall[i]/tot_wall.sum():.3f}   free tiles {tot_free[i]/tot_free.sum():.3f}")
