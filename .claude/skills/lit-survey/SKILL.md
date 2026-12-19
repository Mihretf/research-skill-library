---
name: lit-survey
description: Check that references in a literature survey or bibliography really exist and that their title, year and first author are right. Use before citing papers, when writing a related-work section, or when asked to verify or clean a reference list.
---

# Literature survey: check every citation before citing it

## Steps
1. Put the references in a JSON list, one object each:
   `[{"title": "...", "year": 2020, "first_author": "Shen"}, ...]`
   `first_author` is the family name only. Leave out a field you don't know rather than guessing it.
2. Run: `python .claude/skills/lit-survey/verify.py refs.json`
3. Each result has a `status`:
   - **`ok`**: the evidence (title, first author, year, venue) matches a real record well enough. Cite it, using
     the `match` fields (DOI, year and author as the record gives them).
   - **`suspect`**: no record matches well enough. Do **not** cite it yet. Look it up by DOI (if you have one)
     or by author name, and cite it only if you confirm a real record with that title. If you can't confirm
     it, drop it or tell the user it could not be verified.
   - `problems` says what disagreed: `title_mid` / `title_low`, `author_fuzzy` / `author_no`,
     `year_near` (off by one) / `year_off`, or `not_found` (no candidates at all).

## Rules
- **Never invent a DOI**, and never fill in a DOI, year or author that no record gave you.
- A `suspect` with only `year_near` is often a real paper whose preprint and journal years differ.
  Check the record's `years` in `match`, and cite with the year the record gives.
- `ok` is strong evidence, not proof: if the claim you attach to the paper matters, read its abstract.

## How it works
`verify.py` asks Crossref and OpenAlex for candidates and merges them by DOI. It then scores the best
candidate with Fellegi-Sunter weights (`fs_model.json`, fitted on a labelled benchmark): +3.5 for an
exact-looking title, −4.6 for a poor one, −4.4 for a different first author, −3.1 for a year off by one,
and so on. A reference is `ok` if its score reaches the threshold (4.15). On the held-out test half it
caught 37 of 37 fakes and flagged 0 of 100 real papers; the old v2 rule flagged 19 of 100
(README 3.10). The old rule is still available as `--method v2`.

All API answers are cached on disk and requests are rate-limited. No name or email is sent.
