# Revised IPM manuscript (release 8.0.0): table and figure -> script -> result file

The analysis plan of this release, with its five dated deviations, is `docs/v22_preregistration.md`; it was committed
before any `scripts/v22_*.py` script was run on real data. Items carried over from release 7.0.0 keep their scripts
(see `docs/paper_map_ipm.md` and `REPRODUCE.md`).

| Revised manuscript item | Script | Result file | Time (2-core machine) |
|---|---|---|---|
| Fig. 1 (design), Fig. 3 (behavioural vs crowd quality; kappa curve) | `scripts/v22_figures.py` | `docs/v8_figure1.*`, `docs/v8_figure4.*` | 1 min |
| Fig. 2 (semi-synthetic audit) | release 7.0.0, `scripts/v21_figures.py` | `docs/v7_figure2.*` | |
| Table 2 (semi-synthetic audit and simple rules); Table 8 (cut rules, backbones); Fig. 3b; Tables S16g | `scripts/v22_cuts.py` | `results/v22/cuts.json` | 2 min |
| Table 3 (with and without suggested attempts); Tables S16c-d | `scripts/v22_unsuggested.py` (needs the Junyi log) | `results/v22/unsuggested.json` | 10 min |
| Tables 4 and 5, Fig. 3a (behavioural cross-validation), Tables S16a-b | `scripts/v22_bcv.py` (needs the raw logs) | `results/v22/bcv.json` | 15 min |
| Table 6a (prerequisite recommendation, certified selection), Table S16i | `scripts/v22_prereq_csa.py`; ties: `scripts/v22_ties.py` | `results/v22/prereq_csa.json`, `results/v22/ties.json` | 15 min |
| Table 6b (next-concept, absolute MRR, bigram, two tie rules), Table S16h | `scripts/v22_nextconcept.py` (needs the raw logs) | `results/v22/nextconcept.json` (first run, superseded by deviation 5: `nextconcept_firstrun.json`) | 10 min |
| Table 7 (harmful switches) | from the four files above | | |
| Table 9 (three objectives), Section 5.5 EdNet bundles, Tables S16e-f, S16.6 | `scripts/v22_partition.py` (needs EdNet-Contents) | `results/v22/partition.json` | 10 min |
| Section 5.3 decomposition with three nulls, Table S16e | `scripts/v22_decomp_paths.py` | `results/v22/decomp_paths.json` | 20 min |
| Table 10 (Wikispeedia), Table S16j | `scripts/v22_wikispeedia.py` (needs the SNAP files) | `results/v22/wikispeedia.json` | 6 min |
| Section 4.2 crowd reliability, S16.3 | `scripts/v22_irr.py` | `results/v22/irr.json` | seconds |
| Shared code (split, candidates, behavioural score, certified selection) | `scripts/v22_common.py` | | |
