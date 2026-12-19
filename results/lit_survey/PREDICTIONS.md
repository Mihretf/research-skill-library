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
