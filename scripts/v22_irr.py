#!/usr/bin/env python3
"""Release 8.0.0, Section I of docs/v22_preregistration.md: reliability of the Junyi crowd prerequisite
scores from the per-rater ratings released in relationship_annotation_{training,testing}.csv
(column Prerequisite_raw, ratings joined by '_').

* ICC(1) and ICC(1,k) from a one-way random-effects ANOVA with unequal group sizes (k0 = the usual
  adjusted mean group size), the reliability of a single rating and of the mean of k ratings;
* split-half reliability: the raters of every pair split at random into two halves, the Pearson and Spearman
  correlation of the half means over pairs, stepped up by Spearman-Brown; 200 random splits;
* implied ceiling sqrt(reliability of the mean) for the correlation of any score with the released mean.
Writes results/v22/irr.json.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.loaders import load_junyi_expert  # noqa: E402


def main():
    _, ann = load_junyi_expert()
    R = [np.array([float(v) for v in str(s).split("_") if v != ""]) for s in ann.Prerequisite_raw]
    k = np.array([r.size for r in R]); N = len(R); n_tot = k.sum()
    means = np.array([r.mean() for r in R]); grand = np.concatenate(R).mean()
    ssb = float((k * (means - grand) ** 2).sum()); ssw = float(sum(((r - r.mean()) ** 2).sum() for r in R))
    msb = ssb / (N - 1); msw = ssw / (n_tot - N)
    k0 = (n_tot - (k ** 2).sum() / n_tot) / (N - 1)
    icc1 = (msb - msw) / (msb + (k0 - 1) * msw)
    icc1k = (msb - msw) / msb
    rng = np.random.default_rng(2026)
    sh_p, sh_s = [], []
    keep = k >= 2
    for _ in range(200):
        a, b = [], []
        for r in np.array(R, dtype=object)[keep]:
            p = rng.permutation(r.size); h = r.size // 2
            a.append(r[p[:h]].mean()); b.append(r[p[h:]].mean())
        rp = pearsonr(a, b).statistic; rs = spearmanr(a, b).statistic
        sh_p.append(2 * rp / (1 + rp)); sh_s.append(2 * rs / (1 + rs))
    out = {"pairs": int(N), "ratings": int(n_tot), "k_min": int(k.min()), "k_max": int(k.max()), "k_mean": float(k.mean()),
           "icc1_single": float(icc1), "icc1k_mean": float(icc1k), "k0": float(k0),
           "split_half_pearson_sb": [float(np.mean(sh_p)), float(np.percentile(sh_p, 2.5)), float(np.percentile(sh_p, 97.5))],
           "split_half_spearman_sb": [float(np.mean(sh_s)), float(np.percentile(sh_s, 2.5)), float(np.percentile(sh_s, 97.5))],
           "ceiling_sqrt_icc1k": float(np.sqrt(icc1k)), "ceiling_sqrt_splithalf_spearman": float(np.sqrt(np.mean(sh_s)))}
    os.makedirs("results/v22", exist_ok=True)
    json.dump(out, open("results/v22/irr.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
