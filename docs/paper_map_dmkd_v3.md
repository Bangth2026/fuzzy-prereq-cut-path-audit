# Map from the DMKD manuscript (release 20.0.0) to scripts and result files

As docs/paper_map_dmkd_v2.md, with these changes:

| Manuscript item | Script | Result file |
|---|---|---|
| Table 5, Table S20 (misspecified worlds, full grid, diagnostics) | scripts/v32_misspec.py, v32_misspec_summary.py | results/v32/misspec/, misspec_summary.json |
| Table 8 (reach-target rows), Table S23, Section S4.5 | scripts/v32_decomp.py, v32_decomp_summary.py | results/v32/decomp.json, decomp_summary.json |
| Table 8 (other rows), Table S22 | scripts/v31_decomp.py | results/v31/decomp.json |

The manuscript title is now "Risk-controlled selection of prerequisite-graph representations from learner logs".
