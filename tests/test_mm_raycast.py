"""Unit tests for the Memory Maze ray-caster."""
import numpy as np

from pilot_mm.raycast import visible_tiles


def one(layout, pos, ang_deg, **kw):
    kw.setdefault("min_rays", 1)   # geometry tests: single-ray semantics; min_rays tested separately
    d = np.array([[np.cos(np.radians(ang_deg)), np.sin(np.radians(ang_deg))]])
    return visible_tiles(np.array(layout), np.array([pos], float), d, **kw)[0]


def test_own_tile_excluded_by_default():
    L = np.ones((9, 9), int)
    for ang in range(0, 360, 30):
        assert not one(L, (4.5, 4.5), ang)[4, 4]
        assert one(L, (4.5, 4.5), ang, exclude_own=False)[4, 4]


def test_open_room_field_of_view():
    """Facing +x in an open room: tiles ahead inside +-40 deg are visible, tiles behind are not."""
    L = np.ones((9, 9), int)
    v = one(L, (0.5, 4.5), 0)
    assert v[4, 1:].all() and not v[4, 0]      # straight ahead along the row; own tile excluded
    assert not v[:, 0].any()                   # own column: nothing (own tile excluded, others at 90 deg)
    v2 = one(L, (4.5, 4.5), 0)
    assert not v2[:, :4].any()                  # everything behind (x < 4) invisible
    # tile at 30 deg is visible, tile at 60 deg is not
    assert v2[4 + 2, 4 + 3]                     # atan2(2,3) = 33.7 deg -> inside 40
    assert not v2[4 + 3, 4 + 1]                 # atan2(3,1) = 71.6 deg -> outside


def test_wall_blocks_view():
    L = np.ones((9, 9), int)
    L[4, 6] = 0                                  # wall two tiles ahead
    v = one(L, (4.5, 4.5), 0, fov_deg=2.0)       # narrow beam straight ahead
    assert v[4, 5] and v[4, 6]                   # free tile and the wall itself
    assert not v[4, 7:].any()                    # nothing behind the wall


def test_corridor_and_boundary():
    L = np.zeros((9, 9), int)
    L[4, :] = 1                                  # horizontal corridor
    v = one(L, (0.5, 4.5), 0)
    assert v[4, 1:].all()
    assert v[3, 1] and v[5, 1]                   # side walls next to the corridor are hit
    assert not v[2].any() and not v[6].any()     # beyond the side walls: never visible
    # looking at the boundary from the last tile: only in-bounds tiles reported, no error
    v = one(L, (8.5, 4.5), 0)
    assert not v[4, 8] and v.sum() == 0     # facing the outer boundary: nothing in bounds


def test_vectorised_matches_single():
    rng = np.random.default_rng(0)
    L = (rng.random((9, 9)) > 0.3).astype(int)
    pos = rng.random((20, 2)) * 9
    ang = rng.random(20) * 2 * np.pi
    d = np.stack([np.cos(ang), np.sin(ang)], -1)
    V = visible_tiles(L, pos, d)
    for i in range(20):
        assert (V[i] == visible_tiles(L, pos[i:i + 1], d[i:i + 1])[0]).all()


def test_symmetry_mirror():
    """Mirroring the layout and the pose left-right mirrors the visible set."""
    rng = np.random.default_rng(1)
    L = (rng.random((9, 9)) > 0.3).astype(int)
    L[4, 4] = 1
    v = one(L, (4.5, 4.3), 20)
    vm = one(L[:, ::-1], (9 - 4.5, 4.3), 160)
    assert (v == vm[:, ::-1]).all()


def test_floor_cut_near_free_tile():
    """Free tile ahead whose far edge lies within the floor cutoff is not visible; with floor_cut off it is."""
    from pilot_mm.raycast import floor_min_dist
    assert abs(floor_min_dist(0.0) - 0.439) < 0.01
    L = np.ones((9, 9), int)
    assert one(L, (4.7, 4.5), 0)[4, 5]          # tile ahead: left at 1.3 > cutoff -> visible
    # agent at (4.8, 4.9) facing +x: rays only clip the corner of tile (y=5, x=4), leaving it at <= 0.26,
    # inside the floor cutoff (>= 0.44) -> not visible; without the cutoff it would be
    assert not one(L, (4.8, 4.9), 0)[5, 4]
    assert one(L, (4.8, 4.9), 0, floor_cut=False)[5, 4]
    # a WALL tile clipped the same way stays visible (walls are tall)
    L2 = L.copy(); L2[5, 4] = 0
    assert one(L2, (4.8, 4.9), 0)[5, 4]


def test_min_rays_drops_slivers_only():
    rng = np.random.default_rng(3)
    L = (rng.random((9, 9)) > 0.3).astype(int)
    pos = rng.random((50, 2)) * 9
    ang = rng.random(50) * 2 * np.pi
    d = np.stack([np.cos(ang), np.sin(ang)], -1)
    v1, c = visible_tiles(L, pos, d, min_rays=1, return_counts=True)
    v3 = visible_tiles(L, pos, d, min_rays=3)
    assert (v3 <= v1).all()
    assert (v3 == (v1 & (c >= 3))).all()
    # a narrow beam (1 ray) sees nothing under min_rays=3
    assert not visible_tiles(L, pos, d, n_rays=1, fov_deg=0.0, min_rays=3).any()
