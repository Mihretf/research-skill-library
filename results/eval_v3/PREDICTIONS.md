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
