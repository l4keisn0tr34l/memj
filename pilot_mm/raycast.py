"""2-D ray-caster for Memory Maze tile visibility.

Conventions (verified on the official eval data, see MEMORY_MAZE_PLAN.md):
  - maze_layout[y, x] == 1 means FREE, 0 means WALL (outer boundary walls are not in the layout; out of bounds = wall)
  - agent_pos = (x, y) in grid units; the agent's tile is (floor(x), floor(y))
  - agent_dir = unit vector (dx, dy); forward motion increases agent_pos along it
  - camera: fovy = 80 deg on a square 64x64 image (dm_control jumping_ball_with_head.xml), so 80 deg horizontally

A tile is visible at a step if some ray inside the horizontal field of view reaches it before hitting a wall:
free tiles a ray passes through, and the first wall tile it hits. Height and camera tilt are ignored (2-D).
A FREE tile counts as visible only if the ray leaves it beyond floor_min_dist (its floor is in the image);
wall tiles are tall and count when hit at any distance. A tile needs >= MIN_RAYS rays (about one pixel of
angular width); thinner slivers do not show in a 64x64 image.
The agent's own tile is NOT visible (its floor is below the camera's view; user decision 2026-12-24):
exclude_own=True everywhere (categories, oracle D, view probe targets).
"""
from __future__ import annotations

import numpy as np

FOV_DEG = 80.0
CAM_HEIGHT = 0.45      # camera height in tile units (0.90 world / xy scale 2.0), measured in physics
CAM_PITCH_DEG = 5.71   # camera pitched down, measured in physics
MIN_RAYS = 3           # >= 3 of 161 rays (1.5 deg, about one 64x64 pixel = 1.25 deg) must reach a tile


def floor_min_dist(off_rad, fov_deg=FOV_DEG, h=CAM_HEIGHT, pitch_deg=CAM_PITCH_DEG):
    """Nearest horizontal distance (tile units) at which the floor is in view along bearing offset off_rad."""
    p, tv = np.radians(pitch_deg), np.tan(np.radians(fov_deg) / 2)
    fwd = np.cos(p) - tv * np.sin(p)          # forward component of the bottom-edge pixel ray
    vert = tv * np.cos(p) + np.sin(p)         # downward component
    return h * fwd / vert / np.cos(off_rad)


def visible_tiles(layout, pos, direction, n_rays=161, fov_deg=FOV_DEG, max_cross=64, exclude_own=True, return_counts=False, floor_cut=True,
                  min_rays=MIN_RAYS):
    """layout [H,W] (1 free), pos [T,2], direction [T,2] -> visible [T,H,W] bool.

    Vectorised grid traversal (Amanatides-Woo DDA) over all steps and rays at once.
    """
    layout = np.asarray(layout)
    H, W = layout.shape
    pos = np.asarray(pos, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    T = pos.shape[0]
    theta = np.arctan2(direction[:, 1], direction[:, 0])                       # [T]
    off = np.radians(np.linspace(-fov_deg / 2, fov_deg / 2, n_rays))          # [R]
    ang = theta[:, None] + off[None, :]                                        # [T,R]
    dx, dy = np.cos(ang), np.sin(ang)
    dmin = np.broadcast_to(floor_min_dist(off)[None, :] if floor_cut else np.zeros(len(off))[None, :], ang.shape)
    x0 = np.broadcast_to(pos[:, 0:1], ang.shape).copy()
    y0 = np.broadcast_to(pos[:, 1:2], ang.shape).copy()
    cx = np.floor(x0).astype(np.int64)
    cy = np.floor(y0).astype(np.int64)
    step_x = np.where(dx > 0, 1, -1)
    step_y = np.where(dy > 0, 1, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tdx = np.where(dx != 0, np.abs(1.0 / dx), np.inf)
        tdy = np.where(dy != 0, np.abs(1.0 / dy), np.inf)
        tmx = np.where(dx > 0, (cx + 1 - x0) * tdx, (x0 - cx) * tdx)
        tmy = np.where(dy > 0, (cy + 1 - y0) * tdy, (y0 - cy) * tdy)
    own_x, own_y = cx[:, 0].copy(), cy[:, 0].copy()
    vis = np.zeros((T, H, W), dtype=bool)
    need_counts = return_counts or min_rays > 1
    counts = np.zeros((T, H, W), dtype=np.int32) if need_counts else None
    tt = np.broadcast_to(np.arange(T)[:, None], ang.shape)
    alive = np.ones(ang.shape, dtype=bool)
    for _ in range(max_cross):
        inb = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        m0 = alive & inb
        free = np.zeros(ang.shape, dtype=bool)
        free[m0] = layout[cy[m0], cx[m0]] == 1
        exit_d = np.minimum(tmx, tmy)                    # distance where the ray leaves this tile
        m = m0 & (~free | (exit_d > dmin))
        vis[tt[m], cy[m], cx[m]] = True
        if need_counts:
            np.add.at(counts, (tt[m], cy[m], cx[m]), 1)
        alive = alive & inb & free                      # stop after a wall tile or leaving the maze
        if not alive.any():
            break
        go_x = tmx < tmy
        cx = np.where(alive & go_x, cx + step_x, cx)
        tmx = np.where(alive & go_x, tmx + tdx, tmx)
        cy = np.where(alive & ~go_x, cy + step_y, cy)
        tmy = np.where(alive & ~go_x, tmy + tdy, tmy)
    if exclude_own:
        ok = (own_x >= 0) & (own_x < W) & (own_y >= 0) & (own_y < H)
        vis[np.arange(T)[ok], own_y[ok], own_x[ok]] = False
        if need_counts:
            counts[np.arange(T)[ok], own_y[ok], own_x[ok]] = 0
    if min_rays > 1:
        vis &= counts >= min_rays
    return (vis, counts) if return_counts else vis
