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
