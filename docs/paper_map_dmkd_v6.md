# Map from the DMKD manuscript (release 23.0.0) to scripts and result files

Manuscript: "Pruning prerequisite graphs mined from learner logs by certified query coverage".

| Manuscript item | Script | Result file |
|---|---|---|
| Algorithms 1 and 6 (stages 1 and 2) | scripts/v35_common.py | – |
| Fig. 1 | scripts/v35_figures.py | docs/v35_figure1.* |
| Tables 3, 4, 5; Fig. 2; Section 5.1 | scripts/v35_sim.py, v35_summary.py, v35_extra.py, v35_tables.py, v35_figures.py | results/v35/sim/, sim_summary.json, sim_extra.json, tables.json |
| Table 6; Section 5.2 (rules on real graphs, saturation check) | scripts/v35_real.py, v35_tables.py | results/v35/real.json, tables.json |
| Tables 7, 8; Fig. 3 (Junyi, 40 candidates) | as Tables 7 and 8 and Fig. 4 of docs/paper_map_dmkd_v3.md | as there |
| Online Resource 1, Section S11 (earlier study, Tables S27–S32, Figs. S1–S2) | as Tables 3–6, 9, 10 and Figs. 2–3 of docs/paper_map_dmkd_v2.md to v5.md | as there |
| Online Resource 1, Section S12 | scripts/v35_* | results/v35/ |
