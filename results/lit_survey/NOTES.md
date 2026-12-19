# lit-survey: verify.py notes

## v1 on litA (20 references, 4 planted fakes)
Output: `verify_v1_litA.json`. Answer key: `../eval-labels/litA_truth.json` (outside the repo).
Numbers are 1-based positions in `data/litA_refs.json`.
v1 sends each title to Crossref (`query.bibliographic`, `rows=1`) and compares
the claimed title, year and first author with that single hit.

**Result: 4/4 fakes flagged, but 2 for the wrong reason, plus 2 false alarms.
All of it comes from reading only the first search hit.**

| # | truth | v1 status | problems | what the first hit was |
|---|---|---|---|---|
| 2 | fake: year (really 2018) | suspect | title, year, author | a different paper (Ozcan 2019, SPIE), not Lin 2018 *Science* |
| 5 | fake: author (really Xu) | suspect | author | an OSF preprint by Moss, not Xu 2021 *Nature* |
| 6 | real | **suspect (false alarm)** | title, year, author | a 2026 book chapter (Pasupuleti) |
| 12 | fake: invented | suspect | title, year, author | an unrelated lithium niobate record |
| 17 | fake: invented | suspect | title, year, author | an unrelated thermal-crosstalk paper (Islam 2024) |
| 18 | real | **suspect (false alarm)** | title | a SPIE conference version |

- #2 and #5 are caught, but not for the planted error: the first hit was the
  wrong record. With `rows=5`, Crossref does return Lin 2018 (*Science*,
  10.1126/science.aat8084) and Xu 2021 (*Nature*, 10.1038/s41586-020-03063-0).
- #6 and #18 are real. Looked up by DOI, Crossref returns them with exact titles:
  Shastri 2021, *Nature Photonics*, 10.1038/s41566-020-00754-y;
  Zhang 2021, *Nature Communications*, 10.1038/s41467-020-20719-7.
  They stay in litA because swapping them out would hide the tool failure.
- #1 passed, but the DOI it found (10.1109/phosst.2017.8012714) is a conference
  abstract with the same title, not the *Nature Photonics* paper. Passing on the
  wrong record is a weakness too.

## v2: keep the best title match among the top 5 hits
Change: `lookup` asks Crossref for 5 hits (`rows=5`) and keeps the one whose
title is most similar to the claimed title.

### v2 on litA (the list the fix was made on)
Output: `verify_v2_litA.json`.
- #2 now flagged for the planted error only: `year_mismatch` (2016 claimed, 2018 found, Lin, *Science*).
- #5 now flagged for the planted error only: `author_mismatch` (Chen claimed, Xu found, *Nature*).
- #12 and #17 (invented) still flagged.
- #6 and #18 (real) are **still false alarms**: their true records are not in
  Crossref's top 5 for the title query either (#6 matched a 2021 conference
  talk by Shastri, #18 a 2022 PIERS version by Zhang).
- #1 still passes on the conference-abstract DOI, not the journal paper.
- Score: 4/4 fakes, all for the right reason; 2 false alarms out of 16 real.

### v2 on litB (fresh list, not used to build the fix; run once, no tuning)
List: `data/litB_refs.json`, 12 references: 10 real photonics papers, each
confirmed by its DOI on Crossref (title similarity 1.00; claimed year and first
author taken from that DOI record), plus 2 invented ones. Answer key and DOIs:
`../eval-labels/litB_truth.json`. Output: `verify_v2_litB.json`.

| # | truth | v2 status | what it matched |
|---|---|---|---|
| 2 | real (Ríos 2019, *Sci. Adv.*) | **suspect (false alarm)** | a 2020 SPIE talk by Bhaskaran |
| 4 | invented | suspect | unrelated CLEO 2022 paper |
| 6 | real (Bogaerts 2020, *Nature*) | **suspect (false alarm)** | a 2020 book chapter by Capmany |
| 8 | real (Carolan 2015, *Science*) | **suspect (false alarm)** | a 2019 OSA talk |
| 9 | invented | suspect | unrelated supplementary file |
| others (7) | real | ok | the right paper |

- Score: 2/2 fakes caught; **3 false alarms out of 10 real (30%)**, worse than
  on litA (2/16). The fix looked better on the list it was made on.
- Pattern in all 5 false alarms so far (litA #6, #18; litB #2, #6, #8): short or
  generic titles, where the title query alone does not put the real paper in the
  top 5. A plausible next fix is to put the first author (and year) into the
  query, but it must be judged on another fresh list, not litA or litB.
- Side bug: on Windows, `verify.py > file` writes cp1252, not UTF-8 (it prints with
  `ensure_ascii=False`, and "Ríos" broke the JSON read). The litB output was
  re-encoded to UTF-8 without rerunning.
