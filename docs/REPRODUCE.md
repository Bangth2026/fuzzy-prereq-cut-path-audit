# Reproducing the tables and figures of the DMKD manuscript (release 20.0.0 numbering; see docs/paper_map_dmkd_v2.md and v3)

## Environment
Python 3.13 on Linux, one CPU core. Pinned versions in `requirements-lock.txt` (install with
`pip install -r requirements-lock.txt`); the analyses were run with numpy 2.5, pandas 3.0, scipy 1.18, networkx 3.7,
matplotlib 3.11 and pyarrow 26 (parquet cache of the large logs).

## Data
All logs are public (see the Data availability statement of the paper). `data/loaders.py` documents the expected file
names; place the raw files under `data/raw/` (or point the loaders to them) and the scripts rebuild every graph. Derived
graphs and every result file used in the paper are already in `results/`, so tables can be regenerated without the raw logs.

## Order of the scripts and what they produce
| Manuscript item | Script | Result file | Run time (one core) | Peak memory |
|---|---|---|---|---|
| Table 2 (graphs) | scripts/v24_selection.py | results/v24/selection.json | 2–6 min per graph | up to ~12 GB (Junyi, ASSISTments 2012) |
| Table 3 (simulation), Table S19 | scripts/v24_coverage.py, scripts/v30_calibration.py | results/v24/coverage/, results/v30/calibration.json | ~3 h for 120 worlds; seconds for the tabulation | ~4 GB |
| Tables 6–7 (BCV, crowd), Fig. 4 | scripts/v24_tables.py, v24_table3.py, v26_figures.py | results/v24/tables.json, table3.json | minutes | <2 GB |
| Table 9 (proxy sensitivity) | v24_selection.py, v23_selection.py, v26_junyi.py, v30_mingroup.py | results/v24, v23, v26/junyi.json, v30/mingroup.json | ~10 min (min-group) | ~8 GB |
| Table 10 (prerequisite recommendation) | scripts/v24_prereq.py | results/v24/prereq.json | minutes | <2 GB |
| Table 11 (Wikispeedia) | scripts/v22_wikispeedia.py | results/v22/wikispeedia.json | minutes | <2 GB |
| Table 12, Tables S15–S18 (MovieLens-1M) | v26_movielens.py, v27_movielens.py, v28_small_samples_1se.py | results/v26–v28/movielens.json | ~2 min main, ~3 min per burst graph | ~3 GB |
| Tables S4b–S4e (bootstrap checks) | v26_violation.py, v26_blocks.py, v27_blocks.py, v30_bootstrap_sensitivity.py | results/v26–v30 | ~5 min each | ~6 GB |
| Table 3 all-pairs column, Table 4, Fig. 3, Section S3.1 | scripts/v31_power.py, v31_figures.py | results/v31/power.json | seconds | <1 GB |
| Table 5, Table S20 (misspecified worlds) | scripts/v31_misspec.py, v31_misspec_summary.py | results/v31/misspec/, misspec_summary.json | about 45 s per world on one core; 25 worlds | ~1.7 GB per process |
| Table 8, Table S22, narrow-group rows of Table 7 | scripts/v31_decomp.py | results/v31/decomp.json | ~5 min including reading the log | ~5 GB (chunked Junyi loader) |
| Table S21 | scripts/v31_narrow.py | results/v31/narrow.json | seconds | <1 GB |
| Table 5, Table S20 (misspecified worlds, full grid with diagnostics) | scripts/v32_misspec.py, v32_misspec_summary.py | results/v32/misspec/, misspec_summary.json | 35–100 s per world on one core; 100 worlds | ~1.7 GB per process |
| Table 8 (reach-target rows), Table S23, Section S4.5 | scripts/v32_decomp.py, v32_decomp_summary.py | results/v32/decomp.json | ~2 min per small log, ~5 min per large log | up to ~5 GB |

`docs/paper_map_dmkd_v1.md` and `docs/paper_map_ipm_v3.md` give the item-by-item map of earlier versions. Dated analysis
plans: docs/v22_preregistration.md to docs/v27_analysis_plan.md and docs/v30_analysis_plan.md; analysis logs of releases 19.0.0 and 20.0.0: docs/v31_analysis_log.md, docs/v32_analysis_log.md.
