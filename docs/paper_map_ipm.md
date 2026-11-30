# IPM manuscript: table and figure -> script -> result file (release 7.0.0)

The IPM manuscript reorganises the earlier (KBS) manuscript of releases 6.0.0 to 6.1.0. Items that existed there keep their scripts and result files (see `REPRODUCE.md`, whose rows use the earlier numbering in the left column given here in brackets).

| IPM item | Earlier item | Script | Result file |
|---|---|---|---|
| Table 1 (graphs) | Table 1 | `scripts/build_*`, `scripts/v15_partitions.py` | `data/graphs/*`, `results/v15/` |
| Table 2, Section 5.1, Fig. 2 (semi-synthetic audit) | Table 2, Section 7, Fig. 2 | `scripts/v16_semisynthetic.py`, `scripts/v16_summarise.py`, `scripts/v16_injected.py`, `scripts/v17_divergence_null.py` | `results/v16/summary.json`, `results/v17/` |
| Table 3 (reach and order) | Table 4 | `scripts/v18_reach.py` | `results/v18/reach.json` |
| Fig. 3 (value vs tau_E) | Fig. 3 | `scripts/v16_junyi_pruning.py`; drawn by `scripts/v21_figures.py` | `results/v16/junyi_pruning_value.json`, `docs/v7_figure3.*` |
| Section 5.2 (cross-fitted threshold +0.133; three-level score) | Section 8.1 | `scripts/v19_misc.py`, `scripts/v18_crossfit.py` | `results/v19/misc.json`, `results/v18/crossfit.json` |
| Table 4, Fig. 4 (paths, usable share, hop-penalised score) | Table 6, Fig. 4 | `scripts/v15_value_paths.py`, `scripts/v15_crossdomain.py`; drawn by `scripts/v21_figures.py` | `results/v15/`, `docs/v7_figure4.*` |
| Table 5 (hybrid path scores), Table S14c | new | `scripts/v21_hybrid.py` | `results/v21/hybrid.json` |
| Table 6, Fig. 5 (construction ablation), Tables S14d-e | new | `scripts/v21_ablation.py`, `scripts/v21_figures.py` | `results/v21/ablation.json`, `docs/v7_figure5.*` |
| Section 5.4 partition value over B_2 and seed triples | Section 8.1 | `scripts/v18_partition.py`, `scripts/v19_interior.py`, `scripts/v20_partition.py` | `results/v18/`, `results/v19/interior.json`, `results/v20/partition_triples.json` |
| Table 7 (robust decisions), external check | Table 5, Section 8.2 | `scripts/v16_real.py`, `scripts/v17_summarise.py` | `results/v17/summary.json` |
| Section 5.4 topology nulls, Table S14b | new | `scripts/v21_nulls.py`, `scripts/v21_supp.py` | `results/v21/nulls/*.json` |
| Table 8 (held-out tasks) | Table 7 | `scripts/v20_kbs.py A C`, `scripts/v20_nextconcept.py` | `results/v20/kbs.json`, `results/v20/nextconcept.json` |
| Table 9 (primary results) | Table 8 (plus one row from `results/v21/hybrid.json`) | `scripts/v20_kbs.py`, `scripts/v19_robust.py perm`, `scripts/v20_partition.py`, `scripts/v21_hybrid.py` | `results/v20/`, `results/v19/robust.json`, `results/v21/hybrid.json` |
| Table 10 (decision guide) | Table 9 | as the rows it summarises | |
| Fig. 1 (design) | Fig. 1 (redrawn) | `scripts/v21_figures.py` | `docs/v7_figure1.*` |
| Table S14a (decomposition) | Table 3 | `scripts/v15_value_paths.py`, `scripts/v16_junyi_pruning.py`, `scripts/v16_real.py` | `results/v15/value_paths.json`, `results/v16/` |

Section numbers of the earlier manuscript used in the Supplementary Material, Sections S1 to S13, map to the IPM manuscript as follows: 3.1 -> 3.1; 3.2 -> 3.3; 3.3 -> 3.2; 4.1 to 4.5 -> 3.4; 5 -> 3.5; 6.1 to 6.3 -> 4.1 to 4.3; 7.1 to 7.3 -> 5.1; 8.1 -> 5.2 and 5.4; 8.2 -> 5.4; 8.3 -> 5.3; 8.4 -> 5.5; 8.5 -> 5.6; 9.1 -> 6.1; 9.2 -> 3.6 and Table 10; 9.3 -> 6.3. Tables: 3 -> S14a; 4 -> 3; 5 -> 7; 6 -> 4; 7 -> 8; 8 -> 9; 9 -> 10.
