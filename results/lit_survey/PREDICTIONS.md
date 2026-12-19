# Predictions: lit-survey as anomaly detection (written before running)

Rule: predictions are never edited after they are committed. Results are added
below each block, including wrong ones.

## Phase 1: benchmark + baselines (2026-12-19, before building anything)

Benchmark plan: ~200 real photonic / optical neural network papers from OpenAlex
(DOI + abstract required), 25 wrong-year, 25 wrong-author, 25 invented titles,
shuffled with seed 0 and split 50/50 into build / test. Baselines run on BUILD only.

v2 = current `verify.py` (Crossref title search, best title match among top 5;
flag if title similarity < 0.85, year differs, or first author differs).
v3 = v2 with the claimed first author added to the Crossref query (`query.author`).

Predictions for BUILD:
1. v2 invented titles: catches all or all but one (>= 90%). Nothing in Crossref
   has a title similarity >= 0.85 to a title confirmed to have none >= 0.7.
2. v2 wrong-year: catches ~85-95%. Misses happen when a second record of the
   same paper (conference version, preprint, erratum) carries the shifted year.
3. v2 wrong-author: catches ~90-100% (any wrong record also fails the author check).
4. v2 real papers wrongly flagged: 15-30%, like litB (3/10). Causes: OpenAlex year
   differs from Crossref's issued year (online-first vs print), short or generic
   titles where the journal record is not in the top 5, and duplicate records.
5. v3 real papers wrongly flagged: lower than v2, roughly 8-20%. Putting the author
   in the query brings the right record into the top 5 more often. It does
   nothing for year disagreements between OpenAlex and Crossref.
6. v3 catch rates: within ~1 fake of v2 for each type. For wrong-author fakes, the
   wrong author in the query pulls in other records, but they still fail the author check.
7. Neither baseline gets real papers wrongly flagged under 5% while keeping catch
   rates at or above 90%. This is the gap the later phases try to close.

What would prove me wrong:
- If v2 flags < 10% of real papers, the build half is easier than litA/litB
  (probably famous papers with long distinctive titles), and the benchmark
  needs harder real entries before it is worth tuning on.
- If v3 flags more real papers than v2, then the author string in the query
  hurts the ranking (for example names with accents or particles).

## Result: Phase 1 (BUILD half only)
Benchmark: 250 OpenAlex papers pulled (`data/lit_bench/real.json`); 50 became
wrong-year / wrong-author sources and left the real pool; 25 invented titles
added. 275 entries: build 138 (103 real, 9 wrong-year, 11 wrong-author,
15 invented), test 137 (97 / 16 / 14 / 10). Invented-title check:
`../eval-labels/lit_invented_check.json` (39/40 candidates under 0.7; the first 25 used).

Scores: `results/lit_survey/baselines_build.csv`; raw output
`baselines_build_v2.json`, `baselines_build_v3.json`; false-alarm causes
`baselines_build_false_alarms.json`.

| method | wrong_year | wrong_author | invented | real wrongly flagged |
|---|---|---|---|---|
| v2 | 9/9 | 11/11 | 15/15 | 25/103 (24%) |
| v3 | 9/9 | 11/11 | 15/15 | 15/103 (15%) |

- Prediction 1 held (15/15 invented).
- Prediction 2 was wrong (too pessimistic): 9/9 wrong-year, above the predicted
  85-95%. No second record carrying the shifted year turned up on build.
- Prediction 3 held: 11/11.
- Prediction 4 held: v2 flags 24% of real papers. 14 of the 25 are "wrong record
  entirely" (title, year and author all mismatch); 7 are year only.
- Prediction 5 held: v3 flags 15%. Adding the author mostly fixes the
  wrong-record cases (14 -> 4); year-only disagreements stay (7 -> 8).
- Prediction 6 held: catch rates identical.
- Prediction 7 held: neither is near 5% real flagged.
- Caveat: with only 9-15 fakes per type on build, "100%" has wide error bars.
  The plain seed-0 split left wrong-year unbalanced (9 build vs 16 test).

### Change before TEST was ever scored: stratified split (2026-12-19)
The seed-0 plain shuffle left the fake types uneven (wrong-year 9 build vs 16 test).
The split was redone stratified by type (`bench.stratified_split`, seed 0) BEFORE
any method was scored on TEST. Same 275 entries, same ids and claims; 10 entries
changed half. `real.json` moved out of the repo to `../eval-labels/lit_bench/real.json`
(comparing it with build/test would reveal the fakes).

New halves: build 138 (100 real, 13 wrong-year, 12 wrong-author, 13 invented),
test 137 (100 / 12 / 13 / 12).

Baselines rerun on the new BUILD half (`results/lit_survey/baselines_build.csv`,
`baselines_build_false_alarms.json`; these replace the files above):

| method | wrong_year | wrong_author | invented | real wrongly flagged |
|---|---|---|---|---|
| v2 | 13/13 | 12/12 | 13/13 | 24/100 (24%) |
| v3 | 13/13 | 12/12 | 13/13 | 14/100 (14%) |

The verdicts on predictions 1-7 are unchanged. v3's remaining false alarms:
8 of 14 are year-only (OpenAlex year differs from the Crossref record it found).
