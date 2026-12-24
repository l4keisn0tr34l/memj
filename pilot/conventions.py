"""Single source of truth for the window / memory index convention.

The predictor at step t holds observations o_{t-W+1..t} in its window and predicts o_{t+1}.
Everything (model windows, cell labels, oracle and retrieval candidates, control redraws) uses
these helpers so the convention can't drift between components.
"""
import numpy as np

CAT_INWIN, CAT_MEM, CAT_NOVEL, CAT_NONE = 0, 1, 2, 255
CAT_NAMES = {CAT_INWIN: "in_window", CAT_MEM: "memory", CAT_NOVEL: "novel"}


def window_start(t, W):
    """First step index in the window of the predictor at step t (may be negative = padding)."""
    return t - W + 1


def candidate_max(s, W):
    """Largest step index that is a retrieval candidate when predicting target step s (= t+1).

    Candidates are steps strictly older than the window: j <= t-W = s-1-W.
    """
    return s - 1 - W


def is_inwindow(last_seen, s, W):
    """A cell of target o_s last seen at `last_seen` (< s) lies in the window ending at t = s-1."""
    return np.asarray(last_seen) >= s - W
