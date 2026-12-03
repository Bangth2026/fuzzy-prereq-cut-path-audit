# Analysis log, release 28.0.0 (plan: docs/v40_analysis_plan.md, commit c61ce80)

3 December 2026. Runs: scripts/v40_runloop.sh A and B; summaries scripts/v40_tables.py -> results/v40/tables.json.
No deviation from the plan.

* A (calibrated failure rates): calibration reached the targets (stylised 0.290; tier 2 0.272, 0.429, 0.156) with
  intercept shifts of about +3 logits. Coverage gained +0.043 (+0.039, +0.047) in the calibrated stylised cell and
  +0.008 (+0.005, +0.010; 90% +0.005, +0.010) over the 48 calibrated tier-2 worlds (aligned +0.012, shuffled +0.004;
  aligned Algebra +0.023). Both parts of the reading rule hold: the tier-2 gain is inside +/- 0.02 and the stylised
  interval lies above the tier-2 interval.
* B (StARS over observed links): stylised C0 +0.046 (+0.041, +0.051); tier 2 aligned +0.004 (-0.006, +0.015),
  shuffled -0.006 (-0.015, +0.002). With this normalisation StARS shows the same pattern as coverage (planned
  normalisation of release 27.0.0: no stylised gain). It chose thresholds 0.2 to 0.6 instead of 0.
