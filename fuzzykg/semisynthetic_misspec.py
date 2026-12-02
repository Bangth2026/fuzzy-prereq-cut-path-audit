"""Misspecified semi-synthetic worlds (release 19.0.0, docs/v31_analysis_log.md, item B).

The simulator of fuzzykg.semisynthetic is kept unchanged. This module adds three departures from it, each of which
the behavioural score beta of Eq. (1) or the constructions do not model:

* topic-specific ability: every learner has, besides theta, one ability eta ~ N(0, sd_topic) per community; the
  probability of a correct answer uses theta + eta. Centring by the learner's mean correctness (Eq. 1) removes theta
  but only part of eta.
* ability-dependent skipping: when a concept is about to be practised, the learner skips it with probability
  skip * sigmoid(3 eta) and is treated as having mastered it (the learner "tests out"); a skipped concept leaves no
  record in the log. Learners who skip a are therefore in the comparison group N of every pair (a, b) and are
  stronger in the topic than learners in P, which biases beta of pairs inside a community downwards.
* curriculum sequencing without prerequisite effect: with probability curr the next concept is the first concept of
  the community not yet done in a fixed curriculum order, a random permutation of the community drawn once per
  world and unrelated to the DAG. This induces order in the log (and links in the transition graph) without any
  effect on performance.
* unequal community sizes: with uneven=True community sizes are drawn from a Dirichlet(2, ..., 2) share of K (at
  least five concepts each) instead of K / B each.

The log and the ground truth have the same format as fuzzykg.semisynthetic, so the constructions, beta and the
true prerequisite score are computed by the same code."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]


@dataclass
class MisWorld:
    K: int = 120
    B: int = 8
    p_comm: float = 0.85
    parents_max: int = 3
    noise: float = 0.2
    suggest: float = 0.2
    interleave: float = 0.0
    N: int = 10000
    span: int = 3
    learn: float = 0.35
    max_tries: int = 6
    seed: int = 0
    sd_topic: float = 0.0
    skip: float = 0.0
    curr: float = 0.0
    uneven: bool = False


def community_sizes(w: MisWorld, rng):
    if not w.uneven:
        return np.full(w.B, w.K // w.B)
    while True:
        sh = rng.dirichlet(np.full(w.B, 2.0))
        sz = np.maximum(5, np.round(sh * w.K).astype(int))
        sz[-1] += w.K - sz.sum()
        if sz.min() >= 5:
            return sz


def make_dag_mis(w: MisWorld, rng):
    sizes = community_sizes(w, rng)
    comm = np.repeat(np.arange(w.B), sizes)
    K = comm.size
    par_src, par_dst, par_w = [], [], []
    for c in range(K):
        pos_in = np.flatnonzero((comm == comm[c]) & (np.arange(K) < c))
        pos_out = np.flatnonzero(comm < comm[c])
        k = rng.integers(1, w.parents_max + 1)
        chosen = set()
        for _ in range(k):
            if pos_in.size and (rng.random() < w.p_comm or pos_out.size == 0):
                p = int(rng.choice(pos_in))
            elif pos_out.size:
                p = int(rng.choice(pos_out[-3 * (K // w.B):]))
            else:
                continue
            chosen.add(p)
        for p in chosen:
            par_src.append(p); par_dst.append(c); par_w.append(float(rng.uniform(0.3, 1.0)))
    curriculum = np.concatenate([rng.permutation(np.flatnonzero(comm == b)) for b in range(w.B)])
    return comm, np.array(par_src, int), np.array(par_dst, int), np.array(par_w), curriculum


@njit(cache=True)
def _simulate_mis(K, comm, B, span, pptr, pidx, pw, cptr, cidx, curriculum, N, noise, suggest, interleave, learn,
                  max_tries, sd_topic, skip, curr, seed):
    np.random.seed(seed)
    cap = N * K * 3
    U = np.empty(cap, np.int64); C = np.empty(cap, np.int64); Y = np.empty(cap, np.int8)
    t = 0
    for u in range(N):
        theta = np.random.normal()
        eta = np.empty(B)
        for b in range(B):
            eta[b] = sd_topic * np.random.normal()
        start = np.random.randint(0, B - span + 1)
        mastered = np.zeros(K, np.bool_); attempted = np.zeros(K, np.bool_)
        last = -1
        for b in range(start, start + span):
            members = np.flatnonzero(comm == b)
            remaining = members.size
            done = np.zeros(K, np.bool_)
            while remaining > 0:
                if interleave > 0 and np.random.random() < interleave:
                    rev = np.flatnonzero(attempted & (comm >= start) & (comm <= b))
                    if rev.size:
                        r = rev[np.random.randint(0, rev.size)]
                        pen = 0.0
                        for j in range(pptr[r], pptr[r + 1]):
                            if not mastered[pidx[j]]:
                                pen += pw[j]
                        z = theta + eta[comm[r]] + 2.0 * mastered[r] - 1.0 - 1.5 * pen
                        U[t] = u; C[t] = r; Y[t] = np.random.random() < 1.0 / (1.0 + np.exp(-z)); t += 1
                nxt = -1
                if curr > 0 and np.random.random() < curr:
                    for c in curriculum:
                        if comm[c] == b and not done[c]:
                            nxt = c
                            break
                if nxt < 0 and last >= 0 and np.random.random() < suggest:
                    for j in range(cptr[last], cptr[last + 1]):
                        ch = cidx[j]
                        if comm[ch] == b and not done[ch]:
                            nxt = ch
                            break
                if nxt < 0 and np.random.random() < noise:
                    cand = members[~done[members]]
                    nxt = cand[np.random.randint(0, cand.size)]
                if nxt < 0:
                    for c in members:
                        if done[c]:
                            continue
                        ok = True
                        for j in range(pptr[c], pptr[c + 1]):
                            if not attempted[pidx[j]]:
                                ok = False
                                break
                        if ok:
                            nxt = c
                            break
                    if nxt < 0:
                        cand = members[~done[members]]
                        nxt = cand[0]
                c = nxt
                if skip > 0 and np.random.random() < skip / (1.0 + np.exp(-3.0 * eta[b])):
                    # tests out: counts as mastered and as met for eligibility, leaves no record
                    mastered[c] = True; attempted[c] = True
                    done[c] = True; remaining -= 1; last = c
                    continue
                for _ in range(max_tries):
                    pen = 0.0; gate = 1.0
                    for j in range(pptr[c], pptr[c + 1]):
                        if not mastered[pidx[j]]:
                            pen += pw[j]; gate *= (1.0 - pw[j])
                    z = theta + eta[b] + 2.0 * mastered[c] - 1.0 - 1.5 * pen
                    y = np.random.random() < 1.0 / (1.0 + np.exp(-z))
                    U[t] = u; C[t] = c; Y[t] = y; t += 1
                    attempted[c] = True
                    if not mastered[c] and np.random.random() < learn * gate:
                        mastered[c] = True
                    if mastered[c] and y:
                        break
                done[c] = True; remaining -= 1; last = c
    return U[:t], C[:t], Y[:t]


def simulate_mis(w: MisWorld, learner_seed: int, N: int):
    """Log of N learners of world w (the world, i.e. DAG and curriculum, depends on w.seed only)."""
    import pandas as pd
    rng = np.random.default_rng(w.seed)
    comm, ps, pd_, pw, curriculum = make_dag_mis(w, rng)
    K = comm.size
    o = np.argsort(pd_, kind="stable"); pptr = np.zeros(K + 1, np.int64); np.add.at(pptr, pd_ + 1, 1); pptr = np.cumsum(pptr)
    o2 = np.argsort(ps, kind="stable"); cptr = np.zeros(K + 1, np.int64); np.add.at(cptr, ps + 1, 1); cptr = np.cumsum(cptr)
    U, C, Y = _simulate_mis(K, comm, w.B, w.span, pptr, ps[o], pw[o], cptr, pd_[o2], curriculum, N, w.noise,
                            w.suggest, w.interleave, w.learn, w.max_tries, w.sd_topic, w.skip, w.curr, learner_seed)
    log = pd.DataFrame({"user_id": U.astype(str), "kc": C, "correct": Y.astype(int), "order": np.arange(U.size)})
    truth = {"community": comm, "dag_src": ps, "dag_dst": pd_, "dag_w": pw}
    return log, truth
