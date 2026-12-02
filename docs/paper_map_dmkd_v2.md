# Map from the DMKD manuscript (release 19.0.0) to scripts and result files

Numbers are those of the release-19.0.0 manuscript and of its Online Resource 1. "Table S…" is Online Resource 1.

| Manuscript item | Script | Result file |
|---|---|---|
| Fig. 1 | scripts/v31_figures.py | docs/v31_figure1.* |
| Table 1 | (literature) | |
| Table 2 | scripts/v24_selection.py | results/v24/selection.json |
| Table 3 (incl. all-pairs column), Table S19 | scripts/v24_coverage.py, v30_calibration.py, v31_power.py | results/v24/coverage/, results/v30/calibration.json, results/v31/power.json |
| Fig. 2 | scripts/v31_figures.py | docs/v31_figure2.* (data: results/v24/tables.json) |
| Table 4, Fig. 3 | scripts/v31_power.py, v31_figures.py | results/v31/power.json, docs/v31_figure4.* |
| Table 5, Table S20 | scripts/v31_misspec.py, v31_misspec_summary.py | results/v31/misspec/, misspec_summary.json |
| Table 6, Table S2 | scripts/v24_selection.py, v24_table3.py | results/v24/selection.json, table3.* |
| Table 7 (narrow-group rows: v31) | scripts/v23_crowd_diff.py, v31_decomp.py | results/v23/crowd_diff.json, results/v31/decomp.json |
| Table 8, Table S22 | scripts/v31_decomp.py | results/v31/decomp.json |
| Fig. 4 | scripts/v31_figures.py | docs/v31_figure3.* (data: results/v23/selection.json) |
| Table 9 | scripts/v24_selection.py, v23_selection.py, v26_junyi.py, v30_mingroup.py | results/v24, v23, v26/junyi.json, v30/mingroup.json |
| Table S21 | scripts/v31_narrow.py | results/v31/narrow.json |
| Table 10 | scripts/v24_prereq.py | results/v24/prereq.json |
| Table 11 | scripts/v22_wikispeedia.py | results/v22/wikispeedia.json |
| Table 12, Tables S15–S18 | scripts/v26_movielens.py, v27_movielens.py, v28_small_samples_1se.py | results/v26–v28/movielens.json |
| Section S3.1 (kind of violated bounds) | scripts/v31_power.py | results/v31/power.json |
| Tables S4b–S4e | scripts/v26_violation.py, v26_blocks.py, v27_blocks.py, v30_bootstrap_sensitivity.py | results/v26–v30 |

Earlier numbering: docs/paper_map_dmkd_v1.md. Old → new table numbers of the main text: 4 → 6, 5 → 7, 6 → 9,
7 → 10, 8 → 11, 9 → 12, 10 → 13; Tables 4, 5 and 8 are new; Fig. 3 (Junyi) is now Fig. 4 and the new Fig. 3 shows power.
