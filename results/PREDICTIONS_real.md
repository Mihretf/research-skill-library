# Predictions for group_residual on real data (written before running)

Written 2026-12-17, before `group_residual` existed or was run.
Baseline: `results/real_data_v1.csv` (first run of run_real.py). Plain group
p@m was 0.00 on optdigits, 0.00 on musk and 0.002 on fraud.

**Idea.** On real data the tightest group of m rows is a cluster of normal rows.
The top-k directions above the MP edge (k = 26 optdigits, 74 musk, 13 fraud) hold
that normal structure. Project them out, then run group on what is left.

## Prediction (from the tutor)
- optdigits: helps, p@m goes above 0.
- musk: helps, p@m goes above 0.5.
- fraud: stays bad. Frauds mostly differ from each other (the independent case),
  so group is the wrong tool there by design.

## Extra prediction (Claude, added before the run)
- musk may NOT reach 0.5. svd already finds musk's anomalies (p@m 0.98), so the
  anomalies make up some of the top-74 directions themselves. Projecting those out
  removes the anomaly signal along with the normal structure. The same risk
  applies wherever the anomalies are strong enough to sit above the MP edge:
  group_residual can only help for groups below the edge.
