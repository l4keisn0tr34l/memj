import numpy as np
import pytest

from pilot.conventions import CAT_INWIN, CAT_MEM, CAT_NOVEL, CAT_NONE, candidate_max
from pilot.env import (FWD, PAD, P, WALL, AGENT_VIEW_RC, generate_episode, step_pose, view_cells)

W, K, T, PREFIX = 16, 8, 300, 200
SEEDS = list(range(12))


@pytest.fixture(scope="module", params=[False, True], ids=["revisit", "control"])
def episodes(request):
    return [generate_episode(s, request.param, T=T, prefix=PREFIX, W=W, k=K, return_debug=True) for s in SEEDS], request.param


def test_no_blocked_moves_pose_follows_actions(episodes):
    """Approved change (a): pose must follow from actions alone, i.e. the policy never tries a blocked move."""
    eps, _ = episodes
    for ep in eps:
        pose = ep["pose"].astype(int)
        for s in range(T - 1):
            r, c, d = pose[s]
            nr, nc, nd = step_pose(r, c, d, int(ep["act"][s]))
            assert (nr, nc, nd) == tuple(pose[s + 1]), f"pose not determined by action at step {s}"
            if ep["act"][s] == FWD:
                # the cell ahead was free in the agent's own view, and the agent stands on a free cell next
                assert ep["obs"][s][AGENT_VIEW_RC[0] - 1, AGENT_VIEW_RC[1]] != WALL
                assert ep["obs"][s + 1][AGENT_VIEW_RC] != WALL
        # agent never stands on a wall
        assert (ep["obs"][:, AGENT_VIEW_RC[0], AGENT_VIEW_RC[1]] != WALL).all()


def test_views_match_pose(episodes):
    eps, _ = episodes
    for ep in eps:
        pose = ep["pose"].astype(int)
        for s in range(T):
            vc = view_cells(pose[s, 0] + PAD, pose[s, 1] + PAD, pose[s, 2])
            assert (vc == ep["views"][s]).all()


def test_category_labels_brute_force(episodes):
    eps, _ = episodes
    for ep in eps:
        views = ep["views"]
        assert (ep["cat"][0] == CAT_NONE).all()
        for s in range(1, T, 7):
            t = s - 1
            win = set(views[max(0, t - W + 1):t + 1].ravel().tolist())
            old = set(views[:max(0, t - W + 1)].ravel().tolist())
            for i, cell in enumerate(views[s]):
                if cell in win:
                    exp = CAT_INWIN
                elif cell in old:
                    exp = CAT_MEM
                else:
                    exp = CAT_NOVEL
                assert ep["cat"][s, i] == exp, (s, i)


def test_oracle_only_uses_steps_older_than_window(episodes):
    eps, _ = episodes
    for ep in eps:
        views = ep["views"]
        for s in range(1, T):
            idx = ep["oracle_idx"][s]
            valid = idx[idx >= 0]
            assert (valid <= candidate_max(s, W)).all(), "oracle used a step inside the window or in the future"
            assert len(set(valid.tolist())) == len(valid)
            inside = lambda cl: PAD <= cl // P < P - PAD and PAD <= cl % P < P - PAD
            mem_cells = set(c for c in views[s][ep["cat"][s] == CAT_MEM].tolist() if inside(c))
            nc = ep["oracle_ncover"][s]
            for j in valid[:nc]:
                assert mem_cells & set(views[j].tolist()), "covering step sees no memory cell"
            if mem_cells:
                assert nc >= 1


def test_control_redraw_matches_categories(episodes):
    """Control: every memory-resolvable cell was redrawn after its last sighting; no in-window cell was."""
    eps, control = episodes
    for ep in eps:
        views = ep["views"]
        redraw_at = {}
        for s, cells in ep["redraw_log"]:
            for cl in cells.tolist():
                redraw_at.setdefault(cl, []).append(s)
        if not control:
            assert not ep["redraw_log"]
            assert (ep["grid_final"] == ep["grid0"]).all()
            continue
        assert ep["redraw_log"], "control setting produced no redraws"
        interior = lambda cl: PAD <= cl // P < P - PAD and PAD <= cl % P < P - PAD
        for s in range(1, T):
            for i, cell in enumerate(views[s]):
                cell = int(cell)
                seen = np.nonzero((views[:s] == cell).any(1))[0]
                if len(seen) == 0:
                    continue
                last = seen[-1]
                redrawn = any(last < r <= s for r in redraw_at.get(cell, []))
                if ep["cat"][s, i] == CAT_MEM and interior(cell):
                    assert redrawn, f"memory cell not redrawn (s={s})"
                if ep["cat"][s, i] == CAT_INWIN:
                    assert not redrawn, f"in-window cell redrawn (s={s})"
