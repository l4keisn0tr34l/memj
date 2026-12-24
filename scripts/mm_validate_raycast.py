"""Validate the 2-D ray-caster against MuJoCo depth renders of the egocentric camera.

For each frame: render depth (64x64, the dataset resolution), unproject every pixel to world xyz with the
camera pose and fovy, map hits to maze tiles (grid = world_xy / 2 + center, the agent_pos transform), and
compare that tile set with visible_tiles() at the same agent_pos / agent_dir.
"""
import sys
import numpy as np
sys.path.insert(0, "/home/aarnav/attjep")
import memory_maze.tasks as tasks
from pilot_mm.raycast import visible_tiles

n_eps, n_steps = int(sys.argv[1]), int(sys.argv[2])
R = 64
tp = fp = fn = 0
per_frame_recall = []
BINS = ((0, 1.5), (1.5, 3), (3, 5), (5, 13))
bin_tp = np.zeros(4); bin_fp = np.zeros(4); bin_fn = np.zeros(4); own_in_depth = 0
tp1 = fp1 = fn1 = 0
cam_tiles_far = []
for ep in range(n_eps):
    env = tasks.memory_maze_9x9(global_observables=True, seed=1000 + ep)
    ts = env.reset()
    ph = env.physics
    cam = ph.model.name2id("walker/egocentric", "camera")
    fovy = float(ph.model.cam_fovy[cam])
    L = ts.observation["maze_layout"]
    H, W = L.shape
    center = np.array([W, H]) / 2.0          # (maze_size + 2 - 2) / 2
    rng = np.random.default_rng(ep)
    stuck, prev, a = 0, None, 1
    for t in range(n_steps):
        ts = env.step(a)
        o = ts.observation
        p = o["agent_pos"].copy()
        stuck = stuck + 1 if prev is not None and np.linalg.norm(p - prev) < 0.01 else 0
        a = int(rng.choice([2, 3, 4, 5])) if stuck > 1 or rng.random() < 0.15 else 1
        prev = p
        if t % 3:
            continue
        depth = ph.render(R, R, camera_id=cam, depth=True)
        f = (R / 2) / np.tan(np.radians(fovy) / 2)
        jj, ii = np.meshgrid(np.arange(R) + 0.5, np.arange(R) + 0.5)
        dirs = np.stack([(jj - R / 2) / f, -(ii - R / 2) / f, -np.ones_like(jj)], -1)     # camera frame
        pts_cam = dirs * depth[..., None]
        xmat = ph.data.cam_xmat[cam].reshape(3, 3)
        pts = pts_cam.reshape(-1, 3) @ xmat.T + ph.data.cam_xpos[cam]
        ray = pts - ph.data.cam_xpos[cam]
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True) + 1e-9
        ok = depth.reshape(-1) < 50                                      # drop sky / far plane
        pts_in = pts[ok] + 0.02 * ray[ok]                                # nudge hits into the surface's tile
        g = pts_in[:, :2] / 2.0 + center
        tx, ty = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
        m = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
        D = np.zeros((H, W), bool); D[ty[m], tx[m]] = True
        V1, C = visible_tiles(L, p[None], o["agent_dir"][None], min_rays=1, return_counts=True)
        V1, C = V1[0], C[0]
        V = visible_tiles(L, p[None], o["agent_dir"][None])[0]          # defaults: own tile excluded, floor cut, min_rays
        ox, oy = int(np.floor(p[0])), int(np.floor(p[1]))
        own_in_depth += int(D[oy, ox]); D[oy, ox] = False                 # compare without the own tile
        tp1 += (D & V1).sum(); fp1 += (V1 & ~D).sum(); fn1 += (D & ~V1).sum()
        yy, xx = np.mgrid[0:H, 0:W]
        dist = np.hypot(xx + 0.5 - p[0], yy + 0.5 - p[1])
        for b, (lo, hi) in enumerate(BINS):
            sel = (dist >= lo) & (dist < hi)
            bin_tp[b] += (D & V & sel).sum(); bin_fp[b] += (V & ~D & sel).sum(); bin_fn[b] += (D & ~V & sel).sum()
        tp += (D & V).sum(); fp += (V & ~D).sum(); fn += (D & ~V).sum()
        if D.sum():
            per_frame_recall.append((D & V).sum() / D.sum())
print("(agent's own tile excluded from both sets; floor cutoff on)")
print(f"min_rays=1: recall {tp1/(tp1+fn1):.3f} precision {tp1/(tp1+fp1):.3f}")
print("default (min_rays=3):")
print(f"frames with tiles in the depth render {len(per_frame_recall)}  camera fovy {fovy}")
print(f"tiles seen in depth render that the ray-caster also marks (recall): {tp / (tp + fn):.3f}")
print(f"ray-cast tiles that appear in the depth render (precision):      {tp / (tp + fp):.3f}")
for b, (lo, hi) in enumerate(BINS):
    print(f"  tile-centre distance {lo}-{hi}: precision {bin_tp[b]/(bin_tp[b]+bin_fp[b]):.3f}  recall {bin_tp[b]/(bin_tp[b]+bin_fn[b]):.3f}  (n ray-cast {int(bin_tp[b]+bin_fp[b])})")
print(f"frames where the own tile appears in the depth render: {own_in_depth}")
print(f"median per-frame recall {np.median(per_frame_recall):.3f}, 5th percentile {np.percentile(per_frame_recall, 5):.3f}")
