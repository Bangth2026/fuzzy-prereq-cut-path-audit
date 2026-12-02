# Map from the DMKD manuscript (v1) to scripts and result files

Table and figure numbers are those of the IPM eighth revision (release 15.0.0), which the DMKD manuscript keeps unchanged; "Supplementary" there is "Online Resource 1" here.


| Manuscript item | Script | Result file |
|---|---|---|
| Fig. 1 | scripts/v23_figures.py | docs/v9_figure1.* |
| Table 1 | scripts/v22_bcv.py | results/v22/bcv.json |
| Table 2, Fig. 2, Table S4 | scripts/v23_coverage.py, v23_coverage_summary.py, v23_tables.py, v23_figures.py | results/v23/coverage/, coverage_summary.json, tables.json |
| Table 3, Tables S2-S3, S9 | scripts/v23_selection.py | results/v23/selection.json |
| Table 4, Table S10 | scripts/v23_crowd_diff.py | results/v23/crowd_diff.json |
| Fig. 3, Tables S7-S8 | scripts/v23_selection.py, v23_figures.py | results/v23/selection.json |
| Table 5, Table S11 | scripts/v23_prereq.py | results/v23/prereq.json |
| Next-concept (Section 5.4), Tables S12-S13 | scripts/v22_nextconcept.py | results/v22/nextconcept.json |
| Table 6, Table S14 | scripts/v22_wikispeedia.py | results/v22/wikispeedia.json |
| Table S1 | scripts/v23_copractice_sens.py | results/v23/copractice_sens.json |
| Tables S5-S6 | scripts/v22_unsuggested.py, v22_irr.py | results/v22/unsuggested.json, irr.json |
| Section S7 (MOOCCubeX) | scripts/v23_mooccubex.py | results/v23/mooccubex.json |

## Release 10.0.0 (third revision)

| Manuscript item | Script | Result file |
|---|---|---|
| Table 1, Table 3, Tables S2-S3 | scripts/v24_selection.py, v24_table3.py | results/v24/selection.json, table3.* |
| Table 2, Fig. 2, Table S4 | scripts/v24_coverage.py, v24_tables.py, v24_figures.py | results/v24/coverage/, tables.json |
| Table 5, Table S11 | scripts/v24_prereq.py | results/v24/prereq.json |
| Figs. 1 and 3 | scripts/v24_figures.py | docs/v10_figure1.*, v10_figure3.* |

## Release 11.0.0

| Manuscript item | Script | Result file |
|---|---|---|
| Table 7, Table S15 | scripts/v25_movielens.py | results/v25/movielens.json |
| Fig. 1 | scripts/v25_figures.py | docs/v11_figure1.* |

## Release 12.0.0 (fifth revision)

| Manuscript item | Script | Result file |
|---|---|---|
| Table 7, Section 5.5, Tables S15-S16 | scripts/v26_movielens.py | results/v26/movielens.json |
| Section 5.2 (pairs met in both orders), Table S5b; E2 ordering (Section 4.4) | scripts/v26_junyi.py | results/v26/junyi.json |
| Section 5.1 (violations per selection), Table S4b | scripts/v26_violation.py | results/v26/violation.json |
| Section 3.5 (number of blocks), Table S4c | scripts/v26_blocks.py | results/v26/blocks.json |
| Table 2 switch counts; Table 3 footnote | scripts/v24_tables.py, v24_table3.py | results/v24/tables.json, table3.json |
| Figs. 1-3 | scripts/v26_figures.py | docs/v12_figure* |

## Release 13.0.0 (sixth revision)

| Manuscript item | Script | Result file |
|---|---|---|
| Section 5.5 (small samples, randomised bursts), Tables S16-S17 | scripts/v27_movielens.py | results/v27/movielens.json |
| Section 3.5 (number of blocks), Table S4c (ASSISTments 2017 rows) | scripts/v27_blocks.py | results/v27/blocks.json |
| Table 7 (best of 40) | scripts/v26_movielens.py | results/v26/movielens.json |

## Release 14.0.0 (seventh revision)

| Manuscript item | Script | Result file |
|---|---|---|
| Table 8, Table S16 (1-SE columns), Table S17 caption | scripts/v28_small_samples_1se.py | results/v28/movielens.json |

## Release 15.0.0 (eighth revision)

| Manuscript item | Script | Result file |
|---|---|---|
| Section 5.1 (sources of harmful switches), Section 4.3 (best true candidate), Table S4d | scripts/v29_harm_breakdown.py | results/v29/harm_breakdown.json |
