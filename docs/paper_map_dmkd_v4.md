# Map from the DMKD manuscript (release 21.0.0) to scripts and result files

As docs/paper_map_dmkd_v3.md, with these changes:

| Manuscript item | Script | Result file |
|---|---|---|
| Tables 3 and 4 (rows "Reach target, 95%"), Online Resource 1 Tables S19 and S20 (same rows) | scripts/v33_reach_sim.py, v33_reach_same.py, v33_reach_summary.py | results/v33/reach_sim/, reach_summary.json |
| Section 5.5 (item graphs, summary); Online Resource 1 Section S6.3: Table S24 (Wikispeedia; Table 11 of docs/paper_map_dmkd_v2.md), Table S25 (MovieLens-1M; Table 12 there) | scripts/v22_wikispeedia.py; scripts/v26_movielens.py, v27_movielens.py, v28_small_samples_1se.py | results/v22/wikispeedia.json; results/v26–v28/movielens.json |
| Table 11 (decision guide, no computed values) | – | – |
