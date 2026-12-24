"""Memory Maze data: action alignment (action[t] -> image[t], action[0] empty) and label sanity."""
import glob
import os

import numpy as np
import pytest

from pilot_mm.data import NOOP, convert_actions

EVAL_DIR = os.path.join(os.environ.get("MM_DATA", "/home/aarnav/attjep/data_mm/9x9"), "eval")
FILES = sorted(glob.glob(os.path.join(EVAL_DIR, "*.npz")))[:10]


def test_convert_actions_synthetic():
    seq = [3, 1, 4, 0, 5]                         # actions taken from frames 0..4
    oh = np.zeros((6, 6))
    for s, a in enumerate(seq):
        oh[s + 1, a] = 1                          # dataset: action[t] produced image[t]
    act = convert_actions(oh)
    assert list(act[:-1]) == seq and act[-1] == NOOP
    with pytest.raises(ValueError):
        convert_actions(np.eye(6))                # action[0] non-empty -> rejected


@pytest.mark.skipif(not FILES, reason="eval data not extracted yet")
def test_action_alignment_real_data():
    """In real trajectories, act[s] explains the motion from frame s to s+1, and not from s-1 to s."""
    switch_now, switch_before, fwd_now = [], [], []
    for f in FILES:
        d = np.load(f)
        assert not d["action"][0].any(), "action[0] must be empty"
        act = convert_actions(d["action"])
        P, D = d["agent_pos"], d["agent_dir"]
        step = ((P[1:] - P[:-1]) * D[:-1]).sum(-1)                        # forward motion s -> s+1
        ang = np.degrees(np.arctan2(D[1:, 1], D[1:, 0]) - np.arctan2(D[:-1, 1], D[:-1, 0]))
        ang = (ang + 180) % 360 - 180                                    # heading change s -> s+1
        fwd_now.append(step[act[:-1] == 1])
        # switch points: forward-only at s-1, turn-left at s. Correct alignment: heading turns from s to s+1,
        # not from s-1 to s. (The scripted policy repeats actions, so only switch points separate the two.)
        sw = np.nonzero((act[1:-1] == 2) & (act[:-2] == 1))[0] + 1
        switch_now.append(ang[sw]); switch_before.append(ang[sw - 1])
    fwd_now = np.concatenate(fwd_now)
    switch_now, switch_before = np.concatenate(switch_now), np.concatenate(switch_before)
    assert len(switch_now) >= 10
    assert fwd_now.mean() > 0.2                  # forward: ~0.24 tiles per step
    assert switch_now.mean() > 12                # turn-left acts on the next transition (~ +17.6 deg)
    assert abs(switch_before.mean()) < 5         # ...and not on the previous one
    # no-op / turn-only actions produce little forward motion
    a = convert_actions(np.load(FILES[0])["action"])[:-1]
    d = np.load(FILES[0]); step = ((d["agent_pos"][1:] - d["agent_pos"][:-1]) * d["agent_dir"][:-1]).sum(-1)
    if (a == 2).sum() > 5:
        assert step[a == 2].mean() < 0.1
