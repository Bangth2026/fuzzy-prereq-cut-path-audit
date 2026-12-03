"""Hand-computed checks of the two data definitions the manuscript rests on (docs/v39_analysis_plan.md, G):
the query events (Section 3.2 of the manuscript) and the behavioural score beta (Section 3.5)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v38_common import query_events_v  # noqa: E402
from v22_common import behavioural_scores  # noqa: E402

IDX = {"A": 0, "B": 1, "C": 2}


def events(d, **kw):
    M, stats = query_events_v(d, IDX, d.user_id.unique(), G=5, **kw)
    tot = np.asarray(M.sum(axis=1)).ravel().reshape(3, 3)
    return tot, stats


def log(rows):
    return pd.DataFrame(rows, columns=["user_id", "kc", "correct"])


def test_query_events_first_attempt_order_and_failure():
    # first attempts: A (correct), B (wrong), C (wrong); the repeated A (wrong) is not a first attempt
    d = log([("u1", "A", 1), ("u1", "B", 0), ("u1", "A", 0), ("u1", "C", 0)])
    tot, stats = events(d)
    want = np.zeros((3, 3)); want[0, 1] = 1; want[0, 2] = 1; want[1, 2] = 1      # (A,B), (A,C), (B,C)
    assert np.array_equal(tot, want)
    assert stats["learners_with_events"] == 1 and stats["median"] == 3


def test_no_event_when_first_attempt_correct():
    d = log([("u1", "A", 0), ("u1", "B", 1), ("u1", "B", 0)])       # B correct at its first attempt
    tot, _ = events(d)
    assert tot.sum() == 0


def test_window_keeps_only_recent_concepts():
    d = log([("u1", "A", 1), ("u1", "B", 1), ("u1", "C", 0)])
    tot, _ = events(d, window=1)
    want = np.zeros((3, 3)); want[1, 2] = 1                                    # only B is within one concept of C
    assert np.array_equal(tot, want)


def test_learner_weighting_sums_to_one_per_learner():
    d = log([("u1", "A", 1), ("u1", "B", 0), ("u1", "C", 0), ("u2", "A", 1), ("u2", "C", 0)])
    tot, _ = events(d, learner_weight=True)
    assert np.isclose(tot.sum(), 2.0)
    assert np.isclose(tot[0, 2], 1 / 3 + 1.0)                                  # u1 gives 1/3, u2 gives 1


def test_beta_groups_and_centring():
    # u1: A then B, both correct -> P, z_B = 0
    # u2: B wrong then A correct -> N (A not attempted before B), z_B = -0.5
    # u3: A wrong, A correct, B correct -> P (A mastered before B's first attempt), z_B = +0.5
    # u4: A wrong then B wrong -> attempted A before B but never mastered it: in neither group
    d = log([("u1", "A", 1), ("u1", "B", 1),
             ("u2", "B", 0), ("u2", "A", 1),
             ("u3", "A", 0), ("u3", "A", 1), ("u3", "B", 1),
             ("u4", "A", 0), ("u4", "B", 0)])
    r = behavioural_scores(d, IDX, d.user_id.unique(), min_group=1, pairs=np.array([[0, 1]]))
    assert r.nP.iloc[0] == 2 and r.nN.iloc[0] == 1
    assert np.isclose(r.beta.iloc[0], 0.25 - (-0.5))


def test_beta_undefined_below_minimum_group():
    d = log([("u1", "A", 1), ("u1", "B", 1), ("u2", "B", 0), ("u2", "A", 1)])
    r = behavioural_scores(d, IDX, d.user_id.unique(), pairs=np.array([[0, 1]]))   # default minimum of 30
    assert np.isnan(r.beta.iloc[0])
