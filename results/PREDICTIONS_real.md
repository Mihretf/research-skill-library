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

---

# Predictions for pick_m (choosing m without labels), written before running

Written 2026-12-17, before `pick_m` existed or was run.

**Method.** Run group_isolated for each m in the grid
10, 15, 20, 30, 50, 75, 100, 150, 200 and keep the m with the highest isolation
score. Labels are never used to choose. Report the chosen m and p@(true m) / AUC.

**Why it could work.** Too small an m: the nearest rows outside the group are the
rest of the anomalies, so isolation drops. Too large: normal rows get pulled into
the group, so the within-group similarity drops. Isolation should peak near the true m.

**Prediction (Claude).**
- musk (true m 97): works. Any m from about 48 to 97 already gave p@m 1.00, so
  even a wrong pick inside that range is fine. Expect p@97 >= 0.9.
- optdigits (true m 150): the risky one. A 2x wrong m gave p@m 0.00 in both
  directions, and the isolation at m = 300 (0.242) was higher than at m = 75
  (0.189) even though m = 300 found nothing, so isolation does not obviously
  peak at the truth here. Expect a coin flip: either about 150 is chosen and
  p@150 is near 0.99, or a wrong m is chosen and p@150 is near 0.
- fraud (true m 492): the true m is OUTSIDE the grid (largest is 200), so the
  best possible pick is 200 (0.4x). At 0.5x (m = 246), p@492 was 0.835, so expect
  200 to be chosen and p@492 to be somewhat lower, roughly 0.6-0.8.

## Outcome for pick_m (added after the run)

Source: `results/group_isolated_auto_m.csv` (isolation score for every m tried).

| dataset | true m | chosen m | p@true m / AUC | prediction held? |
|---|---|---|---|---|
| musk | 97 | 100 | **1.00 / 1.00** | yes |
| optdigits | 150 | 10 | 0.00 / 0.42 | the "wrong m" side of the coin flip |
| fraud | 492 | 50 | 0.06 / 0.46 | **no**: expected 200 to be chosen and p@492 of 0.6-0.8 |

Isolation by m:

| m | 10 | 15 | 20 | 30 | 50 | 75 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| optdigits | **0.578** | 0.310 | 0.264 | 0.196 | 0.193 | 0.189 | 0.243 | 0.307 | 0.229 |
| musk | 0.150 | 0.217 | 0.174 | 0.136 | 0.184 | 0.503 | **0.557** | 0.201 | 0.159 |
| fraud | 0.276 | 0.246 | 0.218 | 0.282 | **0.315** | 0.250 | 0.230 | 0.216 | 0.295 |

**What it shows.**
- Musk has one clear peak at the true size (0.50-0.56 at m = 75-100, against 0.14-0.22 elsewhere), and picking the maximum works.
- Optdigits has a local peak at exactly the true m = 150 (0.307), but a group of
  10 rows is far more isolated (0.578) and wins. Small groups can be very isolated
  just by being small (for example a handful of near-identical rows), so the raw
  score is biased toward small m.
- Fraud has no clear peak (0.22-0.32 everywhere), and its true m is outside the grid.

**So "pick the highest isolation" chooses m on 1 of 3 datasets.** The
small-m bias suggests fixes (a minimum m, comparing each m's isolation with the
same m on column-shuffled data, or taking the largest local peak), but these
ideas come from seeing this result, so any of them must be tested on data not
used to invent it, or with predictions written first, before it counts.
