"""Procedural grid world, scripted policy, cell-category labels and oracle retrieval sets.

Index convention (shared everywhere, see `pilot/conventions.py`):
  the predictor at step t sees observations o_{t-W+1..t} in its window and predicts o_{t+1}.
  For target step s = t+1 a view cell is
    in-window          if its last sighting before s is >= s-W        (i.e. >= t-W+1)
    memory-resolvable  if its last sighting before s is <= s-1-W      (i.e. <= t-W)
    novel              if it was never seen before s.
  Retrieval / oracle candidates for target s are steps j <= s-1-W (= t-W).
"""
from __future__ import annotations

from collections import deque

import os

import numpy as np

from .conventions import CAT_INWIN, CAT_MEM, CAT_NOVEL, CAT_NONE, candidate_max, is_inwindow

# ---------------------------------------------------------------- constants
N = int(os.environ.get("PILOT_N", 19))   # interior map size (19 in the main study; PILOT_N=41 for long history)
SCALE = N / 19                            # size-dependent constants below scale with the map side (=1 at N=19)
VIEW = 7          # egocentric view is VIEW x VIEW, agent at bottom-centre facing "up"
PAD = VIEW        # wall padding around the interior so every view cell exists
P = N + 2 * PAD   # padded side
N_COLOURS = 6
N_TYPES = 1 + N_COLOURS   # 0 = wall, 1..6 = floor colours
WALL = 0

FWD, LEFT, RIGHT, STAY = 0, 1, 2, 3
N_ACTIONS = 4
DIRS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])  # N, E, S, W (row, col)

AGENT_VIEW_RC = (VIEW - 1, VIEW // 2)  # agent's own cell inside the view


def _view_offsets():
    """Offsets (forward f, lateral l) for every view cell (row, col)."""
    rows, cols = np.meshgrid(np.arange(VIEW), np.arange(VIEW), indexing="ij")
    f = (VIEW - 1) - rows          # bottom row = agent row, f = 0
    l = cols - VIEW // 2           # right is positive
    return f.ravel(), l.ravel()


_F, _L = _view_offsets()
# per direction: world (drow, dcol) offsets of the 49 view cells
_VIEW_DR = np.zeros((4, VIEW * VIEW), dtype=np.int64)
_VIEW_DC = np.zeros((4, VIEW * VIEW), dtype=np.int64)
for _d in range(4):
    fwd = DIRS[_d]
    right = DIRS[(_d + 1) % 4]
    _VIEW_DR[_d] = _F * fwd[0] + _L * right[0]
    _VIEW_DC[_d] = _F * fwd[1] + _L * right[1]


def view_cells(r: int, c: int, d: int) -> np.ndarray:
    """Flat padded-map indices of the 49 view cells (row-major in the egocentric view)."""
    return (r + _VIEW_DR[d]) * P + (c + _VIEW_DC[d])


def view_cells_batch(r, c, d):
    """Vectorised version; r, c, d are arrays of padded coordinates. Returns [..., 49]."""
    r = np.asarray(r)[..., None]
    c = np.asarray(c)[..., None]
    d = np.asarray(d)
    return (r + _VIEW_DR[d]) * P + (c + _VIEW_DC[d])


def step_pose(r, c, d, a):
    """Deterministic pose transition assuming a forward move is never blocked."""
    if a == FWD:
        return r + DIRS[d][0], c + DIRS[d][1], d
    if a == LEFT:
        return r, c, (d - 1) % 4
    if a == RIGHT:
        return r, c, (d + 1) % 4
    return r, c, d


# ---------------------------------------------------------------- map generation
def _largest_component(free: np.ndarray) -> np.ndarray:
    seen = np.zeros_like(free, dtype=bool)
    best = None
    best_n = 0
    for r0 in range(free.shape[0]):
        for c0 in range(free.shape[1]):
            if free[r0, c0] and not seen[r0, c0]:
                comp = []
                q = deque([(r0, c0)])
                seen[r0, c0] = True
                while q:
                    r, c = q.popleft()
                    comp.append((r, c))
                    for dr, dc in DIRS:
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < free.shape[0] and 0 <= cc < free.shape[1] and free[rr, cc] and not seen[rr, cc]:
                            seen[rr, cc] = True
                            q.append((rr, cc))
                if len(comp) > best_n:
                    best_n = len(comp)
                    best = comp
    mask = np.zeros_like(free, dtype=bool)
    if best:
        rr, cc = zip(*best)
        mask[list(rr), list(cc)] = True
    return mask


def generate_map(rng: np.random.Generator, wall_p: float = 0.22, n_seeds: int = round(10 * SCALE ** 2), noise_p: float = 0.10):
    """Returns padded grid [P, P] of cell types (0 wall, 1..6 colours) with a connected free area."""
    while True:
        free = rng.random((N, N)) >= wall_p
        free = _largest_component(free)
        if free.sum() >= 0.6 * N * N:
            break
    # spatially correlated colours: Voronoi regions + iid noise
    seeds = rng.integers(0, N, size=(n_seeds, 2))
    seed_col = rng.integers(1, N_COLOURS + 1, size=n_seeds)
    rr, cc = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    d2 = (rr[..., None] - seeds[:, 0]) ** 2 + (cc[..., None] - seeds[:, 1]) ** 2
    col = seed_col[np.argmin(d2, axis=-1)]
    noise = rng.random((N, N)) < noise_p
    col = np.where(noise, rng.integers(1, N_COLOURS + 1, size=(N, N)), col)
    interior = np.where(free, col, WALL)
    grid = np.zeros((P, P), dtype=np.uint8)
    grid[PAD:PAD + N, PAD:PAD + N] = interior
    return grid


def interior_mask():
    m = np.zeros((P, P), dtype=bool)
    m[PAD:PAD + N, PAD:PAD + N] = True
    return m


_INTERIOR = interior_mask()


# ---------------------------------------------------------------- navigation
def bfs_dist(passable: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
    """BFS distance (in moves) from goal over passable cells; -1 if unreachable."""
    dist = np.full(passable.shape, -1, dtype=np.int32)
    if not passable[goal]:
        return dist
    dist[goal] = 0
    q = deque([goal])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if passable[rr, cc] and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                q.append((rr, cc))
    return dist


def nav_action(r, c, d, dist, rng):
    """Action moving one step along the BFS gradient towards the goal (never a blocked forward)."""
    here = dist[r, c]
    if here <= 0:
        return None
    options = []
    for nd in range(4):
        rr, cc = r + DIRS[nd][0], c + DIRS[nd][1]
        if dist[rr, cc] >= 0 and dist[rr, cc] == here - 1:
            options.append(nd)
    if not options:
        return None
    if d in options:
        return FWD
    nd = options[rng.integers(len(options))]
    diff = (nd - d) % 4
    if diff == 1:
        return RIGHT
    if diff == 3:
        return LEFT
    return LEFT if rng.random() < 0.5 else RIGHT


def valid_actions(grid, allowed, r, c, d):
    acts = [LEFT, RIGHT, STAY]
    rr, cc = r + DIRS[d][0], c + DIRS[d][1]
    if grid[rr, cc] != WALL and allowed[rr, cc]:
        acts.append(FWD)
    return acts


# ---------------------------------------------------------------- episode generation
def generate_episode(seed: int, control: bool, T: int = 300, prefix: int = 200, W: int = 16, k: int = 8,
                     eps: float = 0.1, return_debug: bool = False):
    """Simulate one episode. Observation o_s is taken after the move into step s (and after any control redraw).

    Returns dict of arrays:
      obs [T,7,7] uint8, act [T] uint8 (act[s] leads from o_s to o_{s+1}; act[T-1] = STAY padding),
      pose [T,3] uint8 (interior row, col, dir), cat [T,49] uint8 (category of each cell of o_s
      relative to the window ending at s-1; CAT_NONE for s=0), mem_real [T,49] bool (memory cell
      whose first sighting is in the prefix), oracle_idx [T,k] int16 (oracle set for predicting
      o_s, -1 = empty), oracle_ncover [T] uint8, grid0 [P,P] uint8, reserved [P,P] bool.
    """
    rng = np.random.default_rng(seed)
    rh = rw = round(10 * SCALE)          # reserved corner: same share of the map at every size
    found = False
    while not found:
        grid = generate_map(rng)
        # reserved region (not entered during the prefix) in a random corner
        corner = rng.integers(4)
        r0 = PAD if corner in (0, 1) else PAD + N - rh
        c0 = PAD if corner in (0, 2) else PAD + N - rw
        reserved = np.zeros((P, P), dtype=bool)
        reserved[r0:r0 + rh, c0:c0 + rw] = True
        # start position: free, outside the reserved region, in a large component reachable without reserved
        # cells; if the reserved region cuts the map into small pieces, draw a new map (bounded retries)
        free = (grid != WALL) & _INTERIOR
        starts = np.argwhere(free & ~reserved)
        for _ in range(30):
            r, c = starts[rng.integers(len(starts))]
            dist = bfs_dist(free & ~reserved, (r, c))
            if (dist >= 0).sum() >= 0.4 * free.sum():
                found = True
                break
    grid0 = grid.copy()
    d = int(rng.integers(4))
    r, c = int(r), int(c)

    obs = np.zeros((T, VIEW, VIEW), dtype=np.uint8)
    act = np.full(T, STAY, dtype=np.uint8)
    pose = np.zeros((T, 3), dtype=np.uint8)
    cat = np.full((T, VIEW * VIEW), CAT_NONE, dtype=np.uint8)
    mem_real = np.zeros((T, VIEW * VIEW), dtype=bool)
    oracle_idx = np.full((T, k), -1, dtype=np.int16)
    oracle_ncover = np.zeros(T, dtype=np.uint8)

    last_seen = np.full(P * P, -1, dtype=np.int64)
    first_seen = np.full(P * P, -1, dtype=np.int64)
    vis = np.zeros((T, P * P), dtype=bool)  # vis[j, cell]: cell in view at step j
    views = np.zeros((T, VIEW * VIEW), dtype=np.int64)
    interior_flat = _INTERIOR.ravel()

    fresh_maps = {}
    redraw_log = [] if return_debug else None
    goal = None
    goal_age = 0

    for s in range(T):
        # ---- control setting: redraw cells whose last sighting just left the window
        if control and s > 0:
            trig = np.nonzero((last_seen >= 0) & (last_seen == candidate_max(s, W)) & interior_flat)[0]
            if trig.size:
                key = s // W
                if key not in fresh_maps:
                    fresh_maps = {key: generate_map(np.random.default_rng([seed, 7919, key]))}
                fm = fresh_maps[key].ravel()
                flat = grid.ravel()
                agent_cell = r * P + c
                trig = trig[trig != agent_cell]
                flat[trig] = fm[trig]
                grid = flat.reshape(P, P)
                if return_debug:
                    redraw_log.append((s, trig.copy()))

        # ---- observe
        vc = view_cells(r, c, d)
        views[s] = vc
        obs[s] = grid.ravel()[vc].reshape(VIEW, VIEW)
        pose[s] = (r - PAD, c - PAD, d)
        if s > 0:
            ls = last_seen[vc]
            cs = np.where(ls < 0, CAT_NOVEL, np.where(is_inwindow(ls, s, W), CAT_INWIN, CAT_MEM))
            cat[s] = cs
            mem_real[s] = (cs == CAT_MEM) & (first_seen[vc] >= 0) & (first_seen[vc] < prefix)
            # ---- oracle set for predicting o_s from history up to t = s-1
            jmax = candidate_max(s, W)
            if jmax >= 0:
                n_cand = jmax + 1
                mem_cells = vc[(cs == CAT_MEM) & interior_flat[vc]]   # in-map memory cells only (approved change 6)
                chosen = []
                if mem_cells.size:
                    cover = vis[:n_cand][:, mem_cells]
                    unc = np.ones(mem_cells.size, dtype=bool)
                    for _ in range(k):
                        gains = cover[:, unc].sum(1).astype(np.int64)
                        if chosen:
                            gains[chosen] = -1
                        best = gains.max()
                        if best <= 0:
                            break
                        j = n_cand - 1 - int(np.argmax(gains[::-1]))   # most recent wins ties
                        chosen.append(j)
                        unc &= ~cover[j]
                        if not unc.any():
                            break
                ncov = len(chosen)
                if len(chosen) < k:
                    overlap = vis[:n_cand][:, vc].sum(1)
                    order = np.lexsort((-np.arange(n_cand), -overlap))  # overlap desc, recency desc
                    for j in order:
                        if len(chosen) >= k:
                            break
                        if j not in chosen:
                            chosen.append(int(j))
                oracle_idx[s, :len(chosen)] = chosen
                oracle_ncover[s] = ncov
        # update sightings
        last_seen[vc] = s
        newly = first_seen[vc] < 0
        first_seen[vc[newly]] = s
        vis[s, vc] = True

        if s == T - 1:
            break

        # ---- policy
        test_mode = s >= prefix - 1
        free = (grid != WALL) & _INTERIOR
        allowed = free if test_mode else (free & ~reserved)
        if test_mode and s == prefix - 1:
            goal = None
        need_goal = goal is None or (r, c) == goal or goal_age > round(40 * SCALE) or not allowed[goal]
        if need_goal:
            goal = _pick_goal(rng, allowed, free, reserved, (r, c), last_seen, first_seen, s, test_mode, prefix)
            goal_age = 0
        goal_age += 1
        a = None
        if rng.random() >= eps and goal is not None:
            dist = bfs_dist(allowed, goal)
            a = nav_action(r, c, d, dist, rng)
            if a is None:
                goal = None
        if a is None:
            va = valid_actions(grid, allowed, r, c, d)
            a = va[rng.integers(len(va))]
        # safety: the policy must never attempt a blocked move
        if a == FWD:
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            assert grid[rr, cc] != WALL, "policy attempted a blocked move"
        act[s] = a
        r, c, d = step_pose(r, c, d, a)

    out = dict(obs=obs, act=act, pose=pose, cat=cat, mem_real=mem_real, oracle_idx=oracle_idx,
               oracle_ncover=oracle_ncover, grid0=grid0, reserved=reserved)
    if return_debug:
        out["redraw_log"] = redraw_log
        out["views"] = views
        out["grid_final"] = grid
    return out


def _pick_goal(rng, allowed, free, reserved, here, last_seen, first_seen, s, test_mode, prefix):
    dist = bfs_dist(allowed, here)
    reach = dist > 0
    ls = last_seen.reshape(P, P)
    fs = first_seen.reshape(P, P)
    if not test_mode:
        # exploration: one of the nearest unseen reachable cells, sometimes a random reachable cell
        unseen = reach & (ls < 0)
        if unseen.any() and rng.random() < 0.85:
            cand = np.argwhere(unseen)
            dd = dist[unseen]
            near = cand[np.argsort(dd, kind="stable")[:5]]
            g = near[rng.integers(len(near))]
            return int(g[0]), int(g[1])
    else:
        if rng.random() < 0.3:
            # enter the reserved region, preferably unseen cells
            cand = np.argwhere(reach & reserved & (ls < 0))
            if len(cand) == 0:
                cand = np.argwhere(reach & reserved)
            if len(cand):
                g = cand[rng.integers(len(cand))]
                return int(g[0]), int(g[1])
        # return to a landmark seen in the prefix and not seen recently, not too close
        cand = np.argwhere(reach & (fs >= 0) & (fs < prefix) & (ls <= s - 30) & (dist >= 4))
        if len(cand) == 0:
            cand = np.argwhere(reach & (fs >= 0) & (dist >= 4))
        if len(cand):
            g = cand[rng.integers(len(cand))]
            return int(g[0]), int(g[1])
    cand = np.argwhere(reach)
    if len(cand) == 0:
        return None
    g = cand[rng.integers(len(cand))]
    return int(g[0]), int(g[1])
