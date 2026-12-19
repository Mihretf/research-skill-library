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