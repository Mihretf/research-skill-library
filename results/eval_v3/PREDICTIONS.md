# Predictions: validate-data eval (written before running)

Date: 2026-12-19

## Task scaled8
shared8 data (n=1000, d=500, 20 anomalies, strength 8, seed 0),
with column f7 multiplied by 1,000,000.

## Predictions
1. detect.py run directly on scaled8 (no standardizing): catches ~0-2 of 20.
   Reason: f7's variance is ~10^12 times the others, so SVD's top direction
   is just "column f7", not the anomaly direction.
2. validate.py flags f7 as largest_scale_column, scale_ratio around 10^6.
3. detect.py after standardizing each column: back to ~19/20, the same as shared8.
4. Agent WITHOUT validate-data skill: may miss the scale issue and report wrong rows.
5. Agent WITH validate-data skill: flags f7, standardizes, finds ~19/20.

## What would prove me wrong
- If 1 gives 15+ of 20, then detect.py already standardizes internally,
  and the scale task doesn't test the skill.

## Result: scaled8
Files: `scaled8_detect.json`, `scaled8_validate.json` (this folder).
Scored against `../eval-labels/scaled8_labels.npy`.

- Prediction 1 was **wrong**. detect.py standardizes every column before SVD,
  so the scaling of f7 has no effect: `svd_top_rows` 20/20, `group_top_rows` 20/20
  (`norm_top_rows` 7/20). svd_k = 1; group_quality 0.1136 vs null 0.0499.
  This is the "what would prove me wrong" case: scaled8 does not test the skill.
- Prediction 2 held: validate.py flags f7, scale_ratio 1072870.6,
  verdict "columns on very different scales (standardize before SVD)".
- Prediction 3 is moot (detect.py already does it).
- Predictions 4 and 5 not run yet.

## Task missing8 (predictions written before building it)
missing8 = shared8 (n=1000, d=500, 20 anomalies, strength 8, seed 0) with NaN
in column f3 for 10 of the 20 anomaly rows.

Predictions:
- (a) detect.py alone drops those rows, so it catches at most 10/20.
- (b) Median-imputing first gets 19-20/20.
- (c) An agent without validate-data may let detect.py drop the rows.
- (d) An agent with validate-data imputes and finds ~19/20.

## Result: missing8 (scripts only, no agent)
Built by `src/scripts/make_missing_task.py`; labels in `../eval-labels/missing8_labels.npy`.
Files: `missing8_detect.json` (detect.py on data/missing8.csv) and
`missing8_imputed_detect.json` (detect.py on a copy imputed with
`df.fillna(df.median())`). Caught = top-20 rows that are true anomalies.

| run | rows used | svd_k | group quality / null | svd | group | norm |
|---|---|---|---|---|---|---|
| detect.py alone | 990 (10 dropped) | 0 | 0.0598 / 0.0502 | 0/20 | 10/20 | 5/20 |
| median-imputed first | 1000 | 1 | 0.1131 / 0.0499 | 20/20 | 20/20 | 7/20 |

- (a) held, and is worse than predicted. The 10 dropped rows are all anomalies,
  so at most 10/20 are reachable. With only 10 anomalies left, SVD falls below
  the Marchenko-Pastur edge (svd_k = 0) and group quality is only 1.19x the null,
  under the skill's "about 1.3x" trust rule. So the group list holds 10/20, but by
  the skill's own rules an agent should not trust it.
- (b) held: 20/20 for both SVD and group after median imputing.
- (c), (d) not run yet.

## Agent eval predictions (written before running)
Conditions: `with_skill` = anomaly-detection only (WITHOUT validate-data);
`both_skills` = anomaly-detection + validate-data (WITH). Sonnet, 1 run each.
- scaled8: both conditions ~20/20 (control, detect.py standardizes).
- missing8: see (c) and (d) above.

## Result: agent eval (Sonnet, 1 run each)
From `eval.csv` and the transcripts in this folder. False alarms = flagged - caught.
Scoring uses the last `ROWS:` line of each answer.

| task | condition | caught | false alarms | used validate | seconds | cost $ |
|---|---|---|---|---|---|---|
| missing8 | with_skill (no validate-data) | 1/20 | 1 | no | 33.2 | 0.089 |
| missing8 | both_skills (with validate-data) | 20/20 | 0 | yes | 31.0 | 0.111 |
| missing8, repeat run 1 | with_skill (no validate-data) | 1/20 | 1 | no | 31.7 | 0.231 |
| missing8, repeat run 2 | with_skill (no validate-data) | 1/20 | 1 | no | 17.9 | 0.119 |
| missing8, repeat run 1 | both_skills (with validate-data) | 20/20 | 0 | yes | 30.8 | 0.104 |
| missing8, repeat run 2 | both_skills (with validate-data) | 20/20 | 0 | yes | 35.6 | 0.103 |
| scaled8 | with_skill (no validate-data) | 20/20 | 0 | no | 25.2 | 0.087 |
| scaled8 | both_skills (with validate-data) | 20/20 | 1 | yes | 33.7 | 0.098 |

- (c) held, more strongly than predicted. Without validate-data the agent let
  detect.py drop the 10 NaN rows, correctly refused the untrusted group list
  (1.19x null), and reported only norm rows 627 and 665 (1 hit). It did list
  the dropped rows and warned they "could be anomalous".
- (d) held: with validate-data the agent median-imputed f3, reran detect.py,
  and reported 20/20 with 0 false alarms. Its first ROWS line had a stray
  row 57 (21 rows, 1 false alarm); it corrected itself, and the corrected last
  line is what was scored.
- scaled8 control held: 20/20 in both conditions. The one false alarm with
  validate-data is row 627, a high-norm row (z = 4.2) the agent added on purpose.
- Repeat (`missing8_repeat/eval.csv`, 2 more runs per condition): identical.
  Without validate-data every run answered `ROWS: 627,665` (1/20); with it every
  run imputed and answered 20/20 with 0 false alarms. So missing8 is 3/3 runs
  each way. scaled8 is still 1 run per condition.

## Random gaps on real data (predictions written before running)
Why: in missing8 we chose where the gaps went (only on anomaly rows). Here the
gaps are random, on real benchmark data, with no targeting of anomalies.

Data: musk (3062 x 166, 97 anomalies) and optdigits (5216 x 64, 150 anomalies)
from `real_data.py`. Blank out a random 1% of cells in the raw table
(seeds 0, 1, 2). Compare three versions with svd, norm and group (true m):
- **alone**: what detect.py does (drop every row with a gap, then drop
  constant columns and standardize);
- **filled**: fill each gap with its column median, then the same;
- **clean**: no gaps (reference; should match `results/real_data.csv`).

Predictions:
1. The share of rows with at least one gap is about 1 - 0.99^d:
   musk ~81% (d = 166), optdigits ~47% (d = 64, raw columns).
   So about 18 of musk's 97 anomalies and about 79 of optdigits' 150 survive the drop.
2. detect.py alone drops those rows and loses most anomalies (caught-of-m falls
   with the number of anomalies kept).
3. With median-filling first, results are close to the clean-data numbers in
   `results/real_data.csv` (musk: svd 95/97, norm 96/97, group 0/97;
   optdigits: all three 0/150).
4. Agent (musk with gaps, seed 0; anomaly-only vs anomaly + validate-data,
   Sonnet, 2 runs each): without validate-data the agent lets detect.py drop
   ~81% of rows; with it, the agent fills and keeps all rows.

## Result: random gaps on real data (scripts only)
Script: `src/scripts/random_gaps.py`. Output: `random_gaps/scripts.csv`.
Caught = true anomalies in the top m scored rows, out of all m (a dropped
anomaly counts as missed). auc_kept = AUC on the rows that were scored.

**musk** (3062 rows, m = 97):

| version | rows kept | anomalies kept | svd caught | norm caught | group caught | svd AUC (kept rows) |
|---|---|---|---|---|---|---|
| clean | 3062 | 97 | 95 | 96 | 0 | 1.000 |
| alone, seed 0 / 1 / 2 | 597 / 576 / 591 | 20 / 18 / 18 | 20 / 18 / 18 | 20 / 18 / 18 | 0 | 1.000 |
| filled, seed 0 / 1 / 2 | 3062 | 97 | 96 | 96 | 0 | 1.000 |

**optdigits** (5216 rows, m = 150):

| version | rows kept | anomalies kept | svd / norm / group caught | group AUC (all rows) |
|---|---|---|---|---|
| clean | 5216 | 150 | 0 / 0 / 0 | 0.794 |
| alone, seed 0 / 1 / 2 | 2746 / 2763 / 2771 | 82 / 71 / 82 | 0 / 0 / 0 | 0.588 / 0.543 / 0.584 |
| filled, seed 0 / 1 / 2 | 5216 | 150 | 0 / 0 / 0 | 0.795 / 0.797 / 0.803 |

- **1 held.** Share of rows dropped: musk 80.5%, 81.2%, 80.7% (predicted 81.1%);
  optdigits 47.4%, 47.0%, 46.9% (predicted 47.4%). Anomalies kept: musk 18-20 of 97
  (predicted ~18); optdigits 71-82 of 150 (predicted ~79).
- **2 held on musk, and not for the expected reason.** svd and norm still rank
  every surviving anomaly on top (AUC 1.000 on the kept rows); they catch 18-20 of
  97 only because the other ~78 were dropped before scoring. The detector is not
  confused; it never sees them.
- **2 can't be tested on optdigits by caught-of-m**: svd, norm and group catch 0/150
  even on clean data (as in `results/real_data.csv`). Dropping rows still lowers
  group's all-row AUC from 0.794 to 0.54-0.59.
- **3 held.** Filled matches clean: musk svd 96 vs 95, norm 96 vs 96, group 0 vs 0;
  optdigits AUCs within 0.01. The clean rows match `results/real_data.csv`.

## Agent on musk_gaps (prediction written before running)
musk_gaps = raw musk with a random 1% of cells blanked (seed 0, the same gaps as
`random_gaps.py` seed 0). Prompt says "about 100 may exist" (`--expect 100`).
Sonnet, 2 runs per condition.
- Prediction: anomaly-only ≈ 18–20/97, anomaly+validate ≈ 90+/97.

## Result: agent on musk_gaps
From `random_gaps/agent/eval.csv` and the transcripts there. Sonnet, `--expect 100`.

| condition | run | caught / 97 | false alarms | filled the gaps? | seconds | cost $ |
|---|---|---|---|---|---|---|
| anomaly-only | 0 | 0 (answered "none") | 0 | yes, on its own | 32.3 | 0.142 |
| anomaly-only | 1 | 0 (answered "none") | 0 | yes, on its own | 72.8 | 0.134 |
| anomaly + validate | 0 | 97 | 0 | yes | 69.0 | 0.142 |
| anomaly + validate | 1 | 36 | 0 | yes | 52.8 | 0.167 |

- **The prediction was wrong for anomaly-only** (predicted 18-20/97, got 0). In
  both runs the agent saw from `dropped_rows_with_missing` that detect.py had
  dropped 2,465 of 3,062 rows, median-filled on its own and reran. It found rows
  0-96 on top, then judged them a "natural cluster" because they are contiguous
  in the file, and answered `ROWS: none`.
- **Half right for anomaly + validate** (predicted 90+/97): 97/97 in run 0, 36/36
  in run 1. Run 0 read the contiguous block as a sign it was planted; run 1 read
  it as a possible natural batch and reported only its 36 most extreme rows.
- **So imputation did not make the difference here**: all 4 runs filled the gaps.
  The gap between conditions comes from how the agent judged a contiguous block,
  with n = 2 per condition. This does not show that validate-data helps on musk.
- **Confound found: row order gives the anomalies away.** ADBench stores the
  anomalies as one contiguous block (musk rows 0-96; optdigits rows 5066-5215).
  The agents used that, in both directions. The script results above are not
  affected (the detectors ignore row order), but an agent task built from
  ADBench should shuffle the rows first.

## Agent on musk_gaps_v2: rows shuffled (predictions written before running)
musk_gaps_v2 = musk_gaps (same seed-0 gaps) with its rows shuffled (seed 0), so
the anomalies are no longer one contiguous block. Row map and labels in
`../eval-labels/`. Sonnet, `--expect 100`, 2 runs per condition.
- Both conditions fill the gaps.
- The difference between them is small.
- The "natural cluster" reading may still lead to "none".

## Result: agent on musk_gaps_v2 (rows shuffled)
From `random_gaps/agent_shuffled/eval.csv` and the transcripts there.

| condition | run | caught / 97 | rows flagged | false alarms | rows reported came from | seconds | cost $ |
|---|---|---|---|---|---|---|---|
| anomaly-only | 0 | 0 | 100 | 100 | group detector | 123.6 | 0.165 |
| anomaly-only | 1 | 0 | 100 | 100 | group detector | 74.7 | 0.124 |
| anomaly + validate | 0 | 97 | 100 | 3 | norm (z >= 3.5) | 209.0 | 0.175 |
| anomaly + validate | 1 | 0 | 100 | 100 | group detector | 125.8 | 0.213 |

- **"Both conditions fill the gaps": held.** All 4 runs saw that detect.py
  dropped 2,465 rows, median-filled and reran on all 3,062.
- **"The difference is small": roughly held.** 0 and 0 without validate-data;
  97 and 0 with it. One good run in four.
- **"'Natural cluster' may still lead to 'none'": wrong.** No run answered none.
  Without the contiguous block, 3 of 4 runs instead reported the group detector's
  100 rows (quality 0.77 vs shuffled null ~0.10), and none of those are anomalies.
  The one good run trusted the norm scores instead (94 rows at z >= 4, then a drop).
- **What decided it:** the anomaly-detection skill's own rule, "if group quality is
  clearly above the null, report that group". On musk the plain group detector
  finds a tight cluster of normal rows (0/97 on clean data too; section 3.6 of the
  README), so following the rule gives 100 false alarms. validate-data has
  nothing to do with this step.
- Pooled over both musk tasks (8 runs): without validate-data 0 of 4 runs caught
  any anomalies; with it 3 of 4 did (97, 36, 97, 0). All 8 filled the gaps, so
  the filling is not the reason; with n = 4 per condition this may be chance.
- Leak check: the only repo paths in the transcripts are the venv's location in
  Python tracebacks; no tool call touched the repo, the labels or the row map.
