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

## Outcome (added after the run)

Source: `results/real_data.csv` and `results/group_real_diagnosis.csv`.

| dataset | group p@m / AUC | group_residual p@m / AUC | prediction held? |
|---|---|---|---|
| optdigits | 0.00 / 0.79 | 0.013 (2 of 150) / 0.35 | technically (p@m > 0), but AUC fell from 0.79 to 0.35, so in practice no |
| musk | 0.00 / 0.50 | 0.00 / 0.49 | tutor's no; Claude's extra prediction yes |
| fraud | 0.002 / 0.11 | 0.020 / 0.50 | yes, stays bad |

**Why Fix 1 failed.** The top-k directions are not only normal structure: 83%
(optdigits), 99% (musk) and 92% (fraud) of the anomalies' own energy lies in
them, so projecting them out removes the anomalies too. After the projection
the true anomalies are no longer a group: tightness 0.245, -0.007 and 0.023,
against 0.381, 0.371 and 0.541 for the best group the search finds.

**What does point to Fix 2.** Before any projection, the anomalies in
optdigits and musk ARE a tight group (mean cosine 0.647 and 0.742). The search
misses them only because a cluster of normal rows is slightly tighter (0.760 and
0.784). A score that also rewards being far from the other rows (Fix 2) attacks
exactly that gap. In fraud the anomalies are looser (0.360 vs 0.431).

**On synthetic data Fix 1 does work** (tests/test_group_detect.py: plain
group <= 0.2, group_residual >= 0.8 at strength 5.5 with 2 strong normal
directions), but only while the anomaly group stays below the MP edge. In a
trial at strength 6.0 the group crossed the edge on one seed (k = 3), got
projected out, and group_residual fell to 0.25.

---

# Predictions for group_isolated (Fix 2), written before running

Written 2026-12-17, before `group_isolated_scores` existed or was run.
Baseline: `results/real_data_v2.csv` (6 detectors, including group_residual).

**Idea.** Use the same truncated power search, but score each candidate group as
mean similarity inside the group minus mean similarity to its m nearest rows
outside it. A normal cluster is tight but sits inside a crowd of similar rows; a
real anomaly group should be tight and far from everyone else. Diagnosis
(`results/group_real_diagnosis.csv`): the true anomalies are a tight group in
optdigits (0.647) and musk (0.742) but lose to a slightly tighter normal cluster
(0.760, 0.784). Fraud anomalies are looser (0.360 vs 0.431).

## Prediction (from the tutor)
- optdigits: helps. Its tight normal clusters sit inside crowds of similar digits.
- musk: may tie with plain group.
- fraud: still fails. Frauds are too loose (0.36) to form a group at all.

## Extra prediction (Claude, added before the run)
- fraud: agree it fails on p@m, but its AUC should rise from plain group's 0.11
  toward 0.5. Plain group's AUC is far below chance because it locks onto a
  normal cluster and scores those rows highest; if the new score stops choosing
  that cluster, the AUC loses its systematic inversion.
- musk: the isolation score itself is not the problem there, so if the search
  ever reaches the anomaly group it should win clearly (p@m well above 0.5).
  The risk is that the power iterations never converge onto the anomaly group
  from any starting row, in which case no selection rule can pick it: then all
  three datasets stay near p@m 0.

## Outcome for group_isolated (added after the run)

Sources: `results/real_data.csv` (7 detectors) and `results/group_isolated_checks.csv`.

| dataset | group p@m / AUC | group_isolated p@m / AUC | best other detector p@m | prediction held? |
|---|---|---|---|---|
| optdigits | 0.00 / 0.79 | **0.99 / 1.00** | 0.01 (ae, group_residual) | tutor: yes, helps |
| musk | 0.00 / 0.50 | **1.00 / 1.00** | 0.99 (norm) | tutor "may tie": it beat plain group outright and ties norm/svd; Claude's "well above 0.5": yes |
| fraud | 0.002 / 0.11 | **0.87 / 0.97** | 0.69 (svd) | **no, both predictions wrong**: it did not fail, and it beats every other detector |

Fraud's anomalies are loose by mean cosine (0.36), but loose and far from the
normal rows is enough for the isolation score.

**Robustness checks (important for how this is reported):**
- Fraud subsample: other draws of the 5,000 normal rows give p@m 0.866 (seed 1)
  and 0.864 (seed 2), so the fraud result is not a lucky sample.
- **It depends heavily on knowing m.** run_real.py gives it the true anomaly
  count. Guessing 2x too high fails everywhere (p@m 0.00 optdigits, 0.00 musk,
  0.002 fraud). Guessing 2x too low still works on musk (1.00) and fraud (0.835)
  but fails on optdigits (0.00). On synthetic data a guess within 2x kept most of
  the advantage (README 3.5); on real data it does not. So the honest claim is:
  "with the right group size, choosing groups by isolation instead of tightness
  finds the anomalies in all three datasets". Without a good m it is not usable yet.
