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

## Phase 2: Method A, Fellegi-Sunter evidence scoring (2026-12-19, before running)

Setup: candidates = Crossref (title + claimed author, top 5) and OpenAlex
(title search, top 5), merged by DOI, best 5 by title similarity. Clues per
candidate: title similarity (>=0.95 / 0.85-0.95 / <0.85), first author
(exact / fuzzy / no), year (exact / +-1 / off, using every year the two
sources give for that DOI), venue present (yes / no). Score = sum log(m/u).
Supervised m from real claims vs their true-DOI candidate; u from all
candidates with the wrong DOI. EM fits m, u without labels. Threshold for
both: most fakes caught with <= 5/100 real flagged on BUILD.

Known bias, stated now: real claims copy OpenAlex metadata (title, year), so
an OpenAlex search finds real papers with exact agreement. That makes this
easier than for v2/v3, which use only Crossref. Real-world citations
come from many sources and would agree less neatly.

Predictions:
1. The true record is among the 5 candidates for >= 95/100 real BUILD papers.
2. Supervised weights: title >= 0.95 is the strongest positive clue (log m/u
   around +3 or more); author exact clearly positive; year off clearly
   negative; venue present close to 0 (most candidates have one).
3. FS supervised on BUILD at <= 5% real flagged: invented >= 12/13,
   wrong-author >= 10/12, wrong-year >= 9/13. Overall >= 85% of fakes.
   The weakest type is wrong-year: a ±1 year has only a mildly negative
   weight, because real claims also sometimes differ by a year.
4. FS EM: the same signs as supervised, but EM's "match" class is
   "same paper or a version of it", so it weighs year mismatches less.
   Predict EM catches fewer wrong-year fakes than supervised (by >= 2) at the
   same <= 5% real-flagged limit.
5. TEST (scored once): supervised real flagged rises above the build value
   but stays <= 8%; catch rates within ~2 fakes per type of BUILD.
6. FS supervised beats v3 on TEST real flagged (v3 was 14% on build) by at
   least half.

What would prove me wrong:
- If FS cannot get to <= 5% real flagged on BUILD without dropping below
  50% fakes caught, the clues are too coarse (likely year).
- If EM's weights have the wrong sign on title or author, the EM "match"
  class has latched onto something other than identity (for example, the venue).

## Result: Phase 2 (Fellegi-Sunter)
Note (2026-12-19): OpenAlex's keyless quota (1000 credits/day; a search costs 10)
ran out mid-build. Runs from here use a free OpenAlex API key (10,000 credits/day,
from the response headers), sent only to OpenAlex and never cached. Method unchanged.

Files: `results/lit_survey/fs_params.json` (weights, thresholds), `fs_build.csv`,
`fs_build.json`, `fs_build_tradeoff.json`, `figures/lit/tradeoff_fs_build.png`;
TEST (scored once): `method_fs.csv`, `fs_test.json`.

Supervised weights log(m/u): title high +3.49 / mid -0.92 / low -4.57;
author exact +1.50 / fuzzy -0.68 / no -4.35; year exact +1.87 / near -3.15 /
off -4.15; venue yes +0.01 / no -0.41. EM: title +4.87 / +0.46 / -2.17;
author +1.59 / -1.65 / -1.93; year +1.97 / -1.19 / -2.00; venue -0.01 / +0.25
(p = 0.229, 70 iterations). Thresholds (flag if best score < t): supervised
4.155, EM 6.849; label-free EM cut (posterior 0.5) 1.213.

| method | split | wrong_year | wrong_author | invented | real wrongly flagged |
|---|---|---|---|---|---|
| FS supervised | build | 13/13 | 12/12 | 13/13 | 1/100 |
| FS EM | build | 13/13 | 12/12 | 13/13 | 1/100 |
| FS EM, label-free cut | build | 0/13 | 0/12 | 13/13 | 1/100 |
| FS supervised | TEST | 12/12 | 13/13 | 12/12 | 0/100 |
| FS EM | TEST | 12/12 | 13/13 | 12/12 | 0/100 |
| FS EM, label-free cut | TEST | 0/12 | 0/13 | 9/12 | 0/100 |

- Prediction 1 held: the true record is among the candidates for 99/100 real build
  papers. The miss is ref091 "Optical Neural Networks" (Fennessy 2018, an
  arXiv DOI not in Crossref); its best candidate is Caulfield 1989 with the
  same title. That is also build's one false alarm.
- Prediction 2 held: title high +3.49, author exact positive, year off
  negative, venue ~0.
- Prediction 3 held (exceeded): 38/38 fakes at 1/100 real. My reason for it was
  wrong: a ±1 year is not mildly negative but -3.15, nearly as bad as "off".
- Prediction 4 was wrong. EM does weigh year mismatches less (near -1.19 vs
  -3.15), but with a threshold chosen on BUILD labels it catches the same 13/13.
  Without labels (posterior-0.5 cut) EM catches invented titles only:
  0 wrong-year, 0 wrong-author on both halves.
- Prediction 5: half right. Catch rates are within 2 of BUILD, but real
  flagged did not rise: it is 0/100 on TEST.
- Prediction 6: pending (v2/v3 on TEST are scored in Phase 4).

Why this looks too good, and what it does not show: real claims copy their
OpenAlex record exactly, and wrong-year fakes avoid every year either source
lists for the paper. On this benchmark a year that is off by one is therefore
a perfect fake signal. Real citations often carry a ±1 year (preprint vs
journal, online vs print); there, the "near" weight would cost real papers.
The TEST score measures this benchmark, not real-world reference lists.

## Phase 3: Method B, citation neighbours (2026-12-19, before running)

Setup: for each reference, take its best Fellegi-Sunter candidate (supervised
weights) and its OpenAlex record (via DOI if the candidate came from Crossref only).
"The list" = the half being checked (138 build refs, or 137 test refs).
Outgoing = its referenced_works that are best candidates of OTHER refs in the
list; incoming = works in the list that cite it (`filter=cites:<id>,openalex:<ids
of the others>`, cached). Total = outgoing + incoming. Also cited_by_count overall.
A record published in the last 12 months (before 2026-12-19) counts as unknown, never flagged.
Two versions:
- raw: the best candidate as found (literal reading of the spec);
- title-gated: the best candidate counts as the reference's record only if
  its title similarity is >= 0.85; otherwise the reference has no record (0 links,
  0 citations). The gate is part title check, and will be reported as such.
Rule family chosen on BUILD: flag if total links <= L and cited_by_count <= C,
choosing L and C for the most fakes caught with <= 5/100 real flagged.

Predictions:
1. Only 30-50% of real BUILD papers have >= 1 link inside the list. Many are
   conference papers with few or no referenced_works in OpenAlex. "0 links" alone
   would therefore flag half the real papers.
2. Wrong-year and wrong-author fakes have the same link distribution as real
   papers (their record is the real paper): ~0 caught beyond chance.
3. Raw version, invented titles: their best candidate is a real, related paper,
   so links are only somewhat lower than for real papers.
   Under the <= 5% real-flagged limit, raw catches <= 4 of 38 build fakes.
4. Title-gated version: all invented titles end up with no record (0 links),
   so it catches ~all invented (>= 11/12 on TEST) and ~0 of the other types.
   Real flagged stays within ~5% because real papers pass the title gate.
5. cited_by_count barely helps: fake sources are real papers. It mainly stops
   highly cited classics with few in-list links from being flagged.
6. The 12-month "unknown" rule affects 0-2 references (the newest claimed
   year is 2025, and the window starts 2025-12-19).

What would prove me wrong:
- Raw neighbours catching >= 10 of 38 build fakes at <= 5% real flagged would
  mean invented titles' best candidates are much less connected than real papers.

## Phase 4: combined (2026-12-19, before running)

Setup: logistic regression (scikit-learn, L2, C=1, standardized inputs) on two
features per reference, fit on BUILD labels (fake = 1): the FS supervised best
score (no candidate -> lowest finite build score - 5) and the raw neighbours
total link count. Flag if P(fake) is above a threshold chosen on BUILD with
the same rule (most fakes caught, <= 5/100 real flagged). TEST scored once.
v2 and v3 are also scored once on TEST here (fixed rules, nothing tuned).

Predictions:
1. v2 and v3 on TEST: >= 35/37 fakes caught; real flagged 18-30% (v2) and
   10-20% (v3), like BUILD.
2. The regression puts nearly all its weight on the FS score: the standardized
   link coefficient is under a third of the FS coefficient in size.
3. Combined on TEST is the same as FS supervised (>= 36/37 fakes, <= 2/100 real
   flagged); no gain, because FS is already at the ceiling on this benchmark.
4. (Phase 2, prediction 6) FS supervised flags under half as many real TEST
   papers as v3.

## Result: Phase 3 (citation neighbours)
Files: `neighbours_rule.json` (chosen rules, BUILD link summary), `neighbours_build.json`,
`neighbours_build.csv`; TEST (scored once): `method_neighbours.csv`,
`neighbours_test.json`; `figures/lit/neighbours_by_type.png`.

Link counts (raw best candidate; share with >= 1 in-list link, mean total):

| type | BUILD linked | BUILD mean | TEST linked | TEST mean |
|---|---|---|---|---|
| real | 64/100 | 3.15 | 78/100 | 3.83 |
| wrong-year | 9/13 | 1.92 | 8/12 | 3.25 |
| wrong-author | 8/12 | 2.58 | 9/13 | 2.62 |
| invented | 6/13 | 1.31 | 3/12 | 1.17 |

Chosen rule on BUILD, both versions: never flag (max_links = -1). No (L, C) on
the grid keeps real flagged <= 5/100 while catching any fake. On BUILD,
16/100 real papers have 0 in-list links AND 0 citations overall, the same
signature as a reference with no record. TEST: 0/37 fakes caught and 0/100
real flagged, for both versions (by construction of the rule).

- Prediction 1 was wrong: 64% of real BUILD papers have a link inside the list
  (78% on TEST), not 30-50%. Still, 36/100 have none.
- Prediction 2 held: wrong-year and wrong-author fakes look like real papers
  (67-69% linked); none caught.
- Prediction 3 held: raw catches 0 (<= 4). Invented titles' best candidates are
  less connected (46% / 25% linked) but overlap heavily with real papers.
- Prediction 4 was wrong: the title-gated version gives every invented
  title 0 links and 0 citations, but it catches none. A rule that flags them
  also flags the 16 isolated real papers, over the 5% limit.
- Prediction 5: moot. Even "0 links and 0 citations" fails the limit.
- Prediction 6 held: "recent" applied to 0 BUILD and 1 TEST reference.

Lesson: in a 137-paper list drawn from one field, about a sixth of real papers
are isolated (mostly recent conference papers nobody cites yet). "A fake has
no neighbours" holds, but "no neighbours means fake" does not.
Neighbours can only support other evidence, not decide alone.

## Result: Phase 4 (combined) and final TEST table
Files: `combined_params.json`, `combined_build.csv`, `combined_test.json`,
`baselines_test.csv` (+ `baselines_test_v2.json`, `baselines_test_v3.json`),
`final_test.csv`, `figures/lit/methods_test.png`.
Logistic regression, standardized coefficients: FS score -3.71, links -0.15;
P(fake) threshold 0.356 (chosen on BUILD: 38/38 fakes, 1/100 real).
(The first run crashed while writing JSON, before any TEST result was saved
or printed; it was rerun with only the serialization fixed.)

Final TEST table (137 references, each method scored once):

| method | wrong_year | wrong_author | invented | real wrongly flagged |
|---|---|---|---|---|
| v2 (title search) | 12/12 | 13/13 | 12/12 | 19/100 |
| v3 (title + author) | 12/12 | 13/13 | 12/12 | 13/100 |
| FS supervised | 12/12 | 13/13 | 12/12 | 0/100 |
| FS EM | 12/12 | 13/13 | 12/12 | 0/100 |
| FS EM, label-free cut | 0/12 | 0/13 | 9/12 | 0/100 |
| neighbours | 0/12 | 0/13 | 0/12 | 0/100 |
| neighbours, title-gated | 0/12 | 0/13 | 0/12 | 0/100 |
| combined (FS + links) | 12/12 | 13/13 | 12/12 | 0/100 |

- Prediction 1 held: v2 and v3 catch 37/37; real flagged 19% (v2) and 13% (v3).
- Prediction 2 held: the link coefficient is 4% of the FS coefficient in size.
- Prediction 3 held: combined = FS supervised; the links add nothing.
- Prediction 4 (Phase 2, prediction 6) held: FS flags 0/100 real papers vs v3's 13/100.

Every fixed-threshold method catches every fake on TEST; the methods differ
only in how many real papers they wrongly flag. With the Phase 2 caveat
(real claims copy OpenAlex metadata exactly), the defensible conclusion is
relative: scoring every candidate's clues (FS), using both catalogues and every year
a record carries, removes the false alarms v2/v3 raise. The absolute 0%
will not carry over to messy real-world reference lists.
