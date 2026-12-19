# research-skill-library

**When can you find a hidden anomaly in high-dimensional data, and when is it mathematically impossible?**

This repo plants anomalies in synthetic high-dimensional data and tries to find them with four detectors: a random-matrix detector (SVD + Marchenko–Pastur), a row-length baseline, a group-similarity search (the truncated power method) and an autoencoder. It checks the results against the theoretical detection threshold, then runs the same detectors on three real ADBench datasets (optdigits, musk and credit-card fraud). The work is packaged as three Claude Code *skills*: `anomaly-detection` (the detectors, on any CSV), `validate-data` (checks a table before any analysis) and `lit-survey` (checks that cited papers exist and match their title, year and first author). Agent evals measure whether Claude finds the anomalies better with the skills than without them, and a locked benchmark of real and fake citations measures which citation check catches fakes without flagging real papers. It is the first part of a planned library of Claude Code skills for research data work (anomaly detection, data validation, literature checks, ICA).

## Key findings

1. **The SVD detector switches from failing to working where theory predicts.** With n = 1000 samples, d = 500 features and 20 planted anomalies, random-matrix theory says the anomaly direction becomes visible once strength > 5.95. Up to strength 5.0 the detector is at chance (AUC ≈ 0.49–0.51). By 7.0 it reaches AUC 0.98, and from 8.5 it catches every anomaly.
2. **Which detector wins depends on whether the anomalies share a pattern.** When all anomalies point in the same direction, SVD wins from strength 7 to 11, and a plain row-length baseline does better below 7. When each anomaly points in its own random direction, the baseline wins by far: it reaches AUC 0.99 by strength 10, while SVD needs about 25–27. That matches the threshold theory gives for a single anomaly (26.6).
3. **A small estimator bug cost about one unit of strength.** Estimating the noise level with the wrong median constant shifted the whole detection curve to the right. After the fix, the detector that estimates the noise matches one that is given the true noise level, apart from seed-to-seed variation.
4. **A group-similarity detector finds shared anomalies below the SVD threshold.** Searching for the tightest group of 20 rows that point the same way (the truncated power method) catches 67% of anomalies at strength 5.5 and 93% at 6.0, where SVD catches 4% and 19%. Its 50% point is about 1.4 units of strength earlier than SVD's. The MP/BBP threshold limits methods that look at eigenvalues; a method that uses the fact that only a few rows are involved isn't bound by it. It needs a rough guess of the group size, which SVD does not: a guess within about 2× of the truth keeps most of the advantage (85–88% at strength 6.0 for m = 10 or 40, against 93% with the true 20), and a guess 4× off loses most of it.
5. **On real data, tightness alone picks the wrong group.** On three ADBench datasets plain group finds no anomalies (p@m ≤ 0.002), because clusters of normal rows are slightly tighter than the anomalies (0.760 vs 0.647 on optdigits, 0.784 vs 0.742 on musk). Choosing the group by *isolation* instead (tight and far from the other rows) gives p@m 0.99, 1.00 and 0.87 (optdigits, musk, fraud), against 0.01, 0.99 and 0.69 for the best other detector. Plain norm and SVD remain strong baselines on musk and fraud (section 3.6).
6. **But it needs the group size, and choosing it without labels is unsolved.** Overestimating m by 2× drops the isolation detector to about 0 on all three datasets. Picking the m with the highest isolation chooses the right size only on musk, because small groups look isolated just by being small. Most of the predictions written before these real-data steps were wrong ([`results/PREDICTIONS_real.md`](results/PREDICTIONS_real.md)).
7. **A skill can make an agent worse.** v1 lost to unaided Claude on 2 of 5 tasks; instructions mattered as much as code. Reading k = 0 as "no anomalies" made Claude answer "none" on two tasks the unaided agent solved. v2 changed what SKILL.md says k = 0 means and added two detectors, and won back one of the two (shared65: 0 → 19 / 20) while still trailing on the other (indep8: 4 / 5 vs 8 / 11) (section 3.8).
8. **A data-validation skill helped only when the gaps were quiet.** On a synthetic task where 10 of 1,000 rows had a missing value, all of them anomalies, Claude with only the anomaly-detection skill let those rows be dropped and found 1 / 20 on all 3 runs; with the validate-data skill added, it filled them with column medians and found 20 / 20 on all 3 runs. This worked only after fixing the skill's own rule, which said to drop rows with missing values when they are under 5% of the table. When gaps were large (random 1% of cells on real data, which drops 81% of musk's rows), Claude noticed and filled them with or without validate-data (section 3.9).
9. **Instructions in a skill can override a correct detector.** On real data the group-trust rule made agents report normal rows: on musk with gaps, 3 of 4 runs reported the group detector's 100 rows, all normal, although on the same median-filled data the row-length detector ranks 96 of the 97 anomalies in its top 97 (section 3.9).
10. **A record-linkage score removes false alarms from a citation checker.** On a held-out set of 100 real papers and 37 fake citations (wrong year, wrong first author or invented title), Fellegi-Sunter scoring over Crossref + OpenAlex caught all 37 fakes and flagged 0 real papers, where the old title-search rule flagged 19. Real lists will be harder, because the benchmark makes a ±1 year a free signal. A citation-network signal could not tell fakes from real papers: 16% of real papers have no links and no citations (section 3.10).

---

## 1. Motivation

Many real datasets (sensor logs, transaction records, network traffic) have hundreds of features per row, and the interesting rows are rare. A standard way to look for structure is PCA/SVD: find the directions where the data varies most. The catch is that in high dimensions, **pure noise also produces large singular values**. A direction that looks important may be nothing more than chance.

Random matrix theory says exactly how large noise eigenvalues can get (the Marchenko–Pastur law), and when a real signal is strong enough to stick out past them (the BBP phase transition). This project asks:

- Does a detector built on that theory actually work right up to the predicted threshold, and fail below it?
- How does it compare to the simplest possible baseline?
- Does the answer change depending on what the anomalies look like?

The method is the same one used to validate data pipelines: **plant known problems in the data without telling the detector, and check whether it finds them.** Because the ground truth is known, every claim can be measured.

## 2. Setup

### 2.1 Synthetic data (`synth.py`)

`make_data(n=1000, d=500, n_anomalies=20, strength=3.0, seed=0, mode="shared")` returns a data matrix `X` (n × d) and a 0/1 label vector.

- Every entry starts as independent Gaussian noise, N(0, 1).
- `n_anomalies` randomly chosen rows get `strength × u` added, where `u` is a unit vector:
  - `mode="shared"`: one direction `u` for all anomalies (a common hidden pattern).
  - `mode="independent"`: each anomaly gets its own random direction.
- Only the anomaly rows change, and the tests check this.
- Inputs are checked: `n_anomalies > n`, a negative `strength` and an unknown `mode` raise a `ValueError`.

![Projection of each row onto the planted direction u, for strengths 0, 1, 3 and 6](figures/synth_strength.png)

*Each row projected onto the planted direction `u` (n = 1000, d = 500, 20 anomalies, seed 0). At strength 0–1 the anomalies sit inside the noise. By strength 6 they are completely separated. The detector never gets to see `u`, though: it has to find that direction among 500. At strength 6 the SVD detector catches only 19% of these anomalies (section 3.1).*

### 2.2 SVD + Marchenko–Pastur detector (`svd_detect.py`)

`svd_scores(X)` returns `(scores, k)`:

1. Center each column.
2. Compute the SVD and turn singular values into covariance eigenvalues: λ = s² / n.
3. Estimate the noise variance σ² as the **median eigenvalue** divided by the median of the Marchenko–Pastur distribution for this shape (`mp_median(d / n)`, 0.830 for d/n = 0.5).
4. Compute the Marchenko–Pastur upper edge: λ₊ = σ² (1 + √(d/n))². For d/n = 0.5 and σ² = 1 this is 2.91. Pure noise should not produce eigenvalues above it.
5. Let k = the number of eigenvalues above the edge. These are the directions treated as real signal.
6. Score each row by its squared projection onto those k directions. If k = 0, all scores are 0: the detector reports that it sees nothing, instead of guessing.

### 2.3 Baseline (`norm_detect.py`)

`norm_scores(X)` gives the squared length of each row after centering. It has no notion of a shared direction. It flags rows that are simply far from the center. Normal rows score about d = 500, and an anomaly adds strength² on top.

### 2.3b Group-similarity detector (`group_detect.py`)

`group_scores(X, m=20)` returns `(scores, quality)`. It looks for a small group of rows that point in similar directions:

1. Scale every row to length 1, so it compares *directions*, not sizes.
2. Build the n × n table of cosine similarities between rows.
3. **Grow a group:** start from a row and its m − 1 most similar neighbours, then repeatedly replace the group with the m rows most similar to it, until it stops changing. Do this from every starting row at once and keep the tightest group (highest mean similarity inside it, reported as `quality`).
4. Score every row by its similarity to that best group.

Step 3 is the **truncated power method** for sparse PCA (Yuan & Zhang, 2013): the power iteration behind SVD, forced to keep only m rows at each step. Unlike SVD and the norm baseline, it needs a group size m. In 3.4 it gets the true number of anomalies; 3.5 tests what happens when the guess is wrong.

### 2.4 Evaluation (`evaluate.py`)

`evaluate(scores, labels)` returns a dict with:

- **`precision_at_m`**: flag the top m rows, where m is the true number of anomalies, and report the fraction that are real. With this rule precision equals recall. Chance level is m/n = 0.02.
- **`auc`** (ROC AUC): the probability that a random anomaly scores above a random normal row. Chance is 0.5 and perfect is 1.0.
- **`hits`** and **`m`**: the raw counts behind precision@m.

It raises a `ValueError` if `labels` contains no anomalies.

### 2.5 The theoretical threshold

With m anomalies of strength s along a shared direction, the planted signal adds roughly s²·m/n of variance along `u`. The BBP transition says this becomes visible above the noise only when that spike exceeds √(d/n) (in units of σ²). Solving for s:

$$
s^{*} = \sqrt{\sqrt{d/n}\;\cdot\;\frac{n}{m}}
$$

| Setting | n | d | m | Predicted s* |
|---|---|---|---|---|
| Shared direction | 1000 | 500 | 20 | **5.95** |
| Independent directions (each anomaly alone, m = 1) | 1000 | 500 | 1 | **26.6** |

Below s* theory says the planted direction can't be told apart from noise by its eigenvalue. Above it, an outlier eigenvalue separates from the noise.

![Eigenvalue histogram vs Marchenko–Pastur density, strength 0 and strength 10](figures/spectrum.png)

*Left: pure noise (strength 0, seed 0). Every eigenvalue falls inside the Marchenko–Pastur curve; the largest is 2.84, under the edge at 2.91. Right: strength 10. One eigenvalue (3.83) sits outside the edge; that is the planted direction.*

## 3. Results

### 3.1 Detection vs strength (shared direction)

n = 1000, d = 500, 20 anomalies, 5 seeds, estimated σ².

![SVD detector: precision@m and AUC vs strength](figures/sweep_svd.png)

| Strength | precision@m | AUC |
|---|---|---|
| ≤ 5.0 | 0.02 (chance) | 0.49–0.51 |
| 5.5 | 0.04 | 0.52 |
| 6.0 | 0.19 | 0.63 |
| 6.5 | 0.34 | 0.75 |
| 7.0 | 0.77 | 0.98 |
| 7.5 | 0.90 | 1.00 |
| 8.0 | 0.98 | 1.00 |
| ≥ 8.5 | 1.00 | 1.00 |

The detector is at chance up to 5.0 and starts to move right around the predicted 5.95: precision is 0.19 at 6.0. The jump from 0.19 to 0.77 between 6.0 and 7.0 is the phase transition. It is spread over about 1.5 units of strength rather than being a sharp step, which is expected at finite n.

Source: `results/sweep_svd.csv`.

### 3.2 Does it matter whether anomalies share a pattern?

AUC vs strength for both detectors, both modes, n = 1000, d = 500, 20 anomalies, 3 seeds.

![AUC vs strength, SVD vs row-norm baseline, shared vs independent directions](figures/sweep_modes.png)

| Strength | shared: SVD | shared: norm | independent: SVD | independent: norm |
|---|---|---|---|---|
| 3 | 0.50 | 0.54 | 0.50 | 0.63 |
| 6 | 0.65 | 0.74 | 0.50 | 0.82 |
| 7 | **0.99** | 0.82 | 0.50 | 0.89 |
| 10 | 1.00 | 0.98 | 0.50 | **0.99** |
| 15 | 1.00 | 1.00 | 0.55 | 1.00 |
| 21 | 1.00 | 1.00 | 0.84 | 1.00 |
| 25 | 1.00 | 1.00 | 0.99 | 1.00 |
| 27 | 1.00 | 1.00 | 1.00 | 1.00 |

**Shared direction (all anomalies along one `u`):**
- SVD: AUC 0.50 up to strength 5, then 0.65 at 6 and 0.99 at 7.
- Norm baseline: a gradual rise. AUC 0.54 at 3, 0.74 at 6, 0.98 at 10, 1.00 from 12.
- The baseline does better up to 6, where SVD sees little or nothing. SVD wins from 7 until both reach 1.00 at 12.

**Independent directions (each anomaly its own random direction):**
- Norm baseline: 0.99 by strength 10, almost the same curve as in shared mode. It doesn't care about direction.
- SVD: 0.50 up to 14. From 15 to 20 one of the three seeds finds a direction and lifts the average to 0.55–0.57. It jumps at 21 (0.84) and reaches 1.00 by 27.
- The predicted threshold for one isolated anomaly is 26.6. Without a shared direction there is no pooled signal, so each anomaly has to clear the edge on its own.

**Takeaway:** the SVD detector is powerful when anomalies share structure, because it pools their signal, and close to useless when they don't. Which tool is right depends on a property of the anomalies that you usually don't know in advance. That is a reason to report *both* detectors, and a concrete thing an agent skill should check before picking a method.

Source: `results/sweep_modes.csv`.

### 3.3 Estimated vs true noise level

The first version of the noise estimator divided the median eigenvalue by a fixed 0.8. The correct value is the median of the Marchenko–Pastur distribution, which is 0.830 for d/n = 0.5. On pure noise the median eigenvalue really is about 0.83, so the old code overestimated σ² by about 4% and put the detection edge about 4% too high.

That sounds small, but just above the threshold the outlier eigenvalue only rises slowly with strength, so a slightly higher edge needs a much stronger anomaly to clear it. Running the same sweep with the old and the fixed estimator (`compare_noise_fix.py`):

![Old vs fixed noise estimator, fraction caught vs strength](figures/noise_fix_n1000.png)

| Strength | old (÷ 0.8) | fixed (÷ 0.830) |
|---|---|---|
| 6.0 | 0.00 | 0.18 |
| 6.5 | 0.00 | 0.33 |
| 7.0 | 0.18 | 0.77 |
| 7.5 | 0.71 | 0.90 |
| 8.0 | 0.98 | 0.98 |

The old estimator reached 18% caught at 7.0; the fixed one reaches it at 6.0. That is a cost of about one unit of strength.

To check that the fix leaves nothing on the table, `sweep.py --true-sigma` runs the same sweep with the detector given the true σ² = 1 instead of estimating it:

![Estimated vs true noise level, precision@m vs strength](figures/sweep_true_vs_est.png)

The two curves are identical at every strength except 6.5 (precision 0.34 estimated vs 0.22 true σ², 5 seeds), which is inside the seed-to-seed variation. With the fix, estimating the noise costs nothing measurable.

Sources: `results/sweep_svd.csv`, `results/sweep_svd_true_sigma.csv`; the old-vs-fixed table is printed by `compare_noise_fix.py`.

### 3.4 Below the SVD threshold: group similarity

Shared mode only, strength 3 to 9, n = 1000, d = 500, 20 anomalies, 5 seeds (`sweep_group.py`).

![SVD vs row norm vs group similarity, precision@m and AUC vs strength](figures/sweep_group.png)

| Strength | group precision@m | SVD precision@m | norm precision@m | group AUC | SVD AUC |
|---|---|---|---|---|---|
| 4.0 | 0.00 | 0.02 | 0.05 | 0.44 | 0.50 |
| 4.5 | 0.11 | 0.02 | 0.05 | 0.61 | 0.50 |
| 5.0 | 0.19 | 0.02 | 0.08 | 0.64 | 0.51 |
| 5.5 | **0.67** | 0.04 | 0.11 | 0.88 | 0.52 |
| 6.0 | **0.93** | 0.19 | 0.15 | 1.00 | 0.63 |
| 6.5 | 0.97 | 0.34 | 0.19 | 1.00 | 0.75 |
| 7.0 | 1.00 | 0.77 | 0.22 | 1.00 | 0.98 |

- **The group detector switches on before the predicted 5.95.** Interpolating between strengths, it reaches 50% precision at about 5.3; SVD reaches it at about 6.7.
- **This doesn't contradict the theory.** The BBP threshold says when the planted direction shows up as an outlier *eigenvalue*. The group detector never looks at eigenvalues. It uses the fact that only 20 of 1000 rows are involved, which is the idea behind sparse PCA.
- **It is given an advantage here.** It is told m = 20, the true number of anomalies. Section 3.5 shows that most of the advantage survives a guess within about 2×.
- **Below 4.5 it is worse than chance by AUC** (0.44 at 3.5 and 4.0). With no real group to find, it locks onto the tightest group of normal rows, and the real anomalies then score slightly below average.
- **SVD numbers match 3.1 exactly**, since the seeds and detector are the same.

Source: `results/sweep_group.csv`.

### 3.5 What if the group size is guessed wrong?

The group detector needs m. A reviewer could fairly say "of course it wins, you told it the answer", so this runs it with guesses from 4× too small to 4× too big. The true m is 20; precision@m is always measured on the top 20. Shared mode, 5 seeds (`sweep_m_guess.py`).

| m guess | strength 5.5 | strength 6.0 | strength 6.5 |
|---|---|---|---|
| 5 (4× too small) | 0.13 | 0.18 | 0.51 |
| 10 (2× too small) | 0.56 | **0.85** | 0.96 |
| **20 (true)** | 0.67 | **0.93** | 0.97 |
| 40 (2× too big) | 0.62 | **0.88** | 0.91 |
| 80 (4× too big) | 0.24 | 0.42 | 0.68 |
| *SVD (no m needed)* | *0.04* | *0.19* | *0.34* |

- **Within 2×, most of the advantage stays.** At strength 6.0, guesses of 10 or 40 give 0.85–0.88, against 0.93 with the true m and 0.19 for SVD.
- **4× off, most of it goes.** At m = 5 it is no better than SVD at strength 6.0 (0.18 vs 0.19). At m = 80 it is still ahead (0.42) but far below its best.
- **So the claim is:** the group detector needs a rough idea of how many anomalies there are, within about a factor of 2, not the exact number.

Source: `results/sweep_m_guess.csv`.

### 3.6 Real data (ADBench)

Everything above uses synthetic data, where the anomalies are the only structure. This section runs the same detectors, unchanged, on three real anomaly-detection benchmarks from ADBench (Han et al., 2022). No new detector settings were tuned on this data. Code: `real_data.py` (download and cache), `run_real.py` (all detectors).

#### Data

| dataset | rows × features used | anomalies |
|---|---|---|
| optdigits | 5216 × 62 | 150 (2.9%) |
| musk | 3062 × 166 | 97 (3.2%) |
| fraud (subsample) | 5492 × 29 | 492 (9.0%) |

- **Fraud is a subsample:** all 492 frauds plus 5,000 normal rows drawn at random (numpy `default_rng(0)`, without replacement) from the 284,807 rows. The group detectors build n × n tables, so the full set is too big for them. This raises the anomaly rate from 0.17% to 9.0%.
- **Preprocessing, the same for every detector:** drop constant columns (optdigits goes from 64 to 62), then standardise each column to mean 0 and sd 1.
- **Scoring:** precision@m at the true anomaly count, and AUC. The group detectors are given m = the true count, the same advantage they had in 3.4.

#### Predictions vs outcomes

Before each step after the first run, predictions were written down and committed. They are kept in [`results/PREDICTIONS_real.md`](results/PREDICTIONS_real.md), together with the outcomes. **Most were wrong:** only 3 of the 9 held cleanly, and the biggest surprise, group_isolated working on fraud, went against both predictions made for it.

| step | dataset | prediction | outcome |
|---|---|---|---|
| group_residual | optdigits | helps (p@m above 0) | 0.013, with AUC falling from 0.79 to 0.35: held only on paper |
| | musk | above 0.5 (a second prediction: it may not help) | 0.00: first wrong, second right |
| | fraud | stays bad | 0.02: held |
| group_isolated | optdigits | helps | 0.99: held |
| | musk | may tie with plain group | 1.00 against plain group's 0.00: better than predicted |
| | fraud | still fails | 0.87: **wrong** |
| auto-m | musk | works | 1.00: held |
| | optdigits | coin flip | wrong m chosen, 0.00 |
| | fraud | picks m = 200, p@m 0.6–0.8 | picks m = 50, 0.06: **wrong** |

#### Run v1: five detectors

![First real-data run: AUC of five detectors on optdigits, musk and fraud](figures/real_data_v1.png)

| dataset | svd | svd_residual | norm | group | ae |
|---|---|---|---|---|---|
| optdigits | 0.00 / 0.51 | 0.00 / 0.47 | 0.00 / 0.51 | 0.00 / 0.79 | 0.01 / **0.40** |
| musk | 0.98 / 1.00 | 0.80 / 0.98 | **0.99 / 1.00** | 0.00 / 0.50 | 0.26 / 0.89 |
| fraud | **0.69 / 0.93** | 0.38 / 0.75 | 0.67 / 0.92 | 0.00 / **0.11** | 0.31 / 0.78 |

*precision@m / AUC.*

- **Plain norm and SVD are strong baselines on musk and fraud** (p@m 0.98–0.99 and 0.67–0.69), but on optdigits both are at chance (AUC 0.51).
- **Plain group finds nothing on any dataset** (p@m 0.00, 0.00, 0.002). On fraud its AUC of 0.11 is far below chance: it locks onto a tight cluster of normal rows and ranks those highest.
- **The autoencoder inverts on optdigits** (AUC 0.40). On average it reconstructs the anomalies better than the normal rows.
- **Real data is not "noise plus a few spikes".** Many directions sit above the MP edge: k = 26, 74 and 13. svd_residual, which treats them as normal structure, is weaker than plain svd on all three datasets.

Source: `results/real_data_v1.csv`.

#### Fix 1: remove the strong directions first (group_residual) — failed

The idea: the normal clusters live in the top-k directions, so project those out (`svd_residual_matrix`) and run group on what is left. On synthetic data with 2 strong normal directions this works (test: plain group ≤ 0.2, group_residual ≥ 0.8). It fails on real data: p@m 0.013 on optdigits, with AUC falling from 0.79 to 0.35, and 0.00 on musk and 0.02 on fraud.

**Why:** the top-k directions also hold **83% (optdigits), 99% (musk) and 92% (fraud) of the anomalies' own energy**, so removing them removes the anomalies too. After the projection the true anomalies are no longer a group: their mean cosine similarity is 0.245, −0.007 and 0.023, against 0.381, 0.371 and 0.541 for the best group the search finds.

Source: `results/real_data.csv`, `results/group_real_diagnosis.csv`.

#### Diagnosis: the right group exists but loses narrowly

| dataset | true anomalies: mean cosine similarity | tightest group found (same size) |
|---|---|---|
| optdigits | 0.647 | 0.760 |
| musk | 0.742 | 0.784 |
| fraud | 0.360 | 0.431 |

On optdigits and musk the anomalies **are** a tight group. The search is not blind; it picks the wrong winner, because a cluster of normal rows is slightly tighter. On synthetic data the anomalies were the only group. On real data normal rows form tighter groups, so tightness alone isn't enough.

Source: `results/group_real_diagnosis.csv` (`diagnose_group_real.py`).

#### Fix 2: choose the group by isolation (group_isolated)

Same search, different winner. Each candidate group is scored as *mean similarity inside the group* minus *mean similarity of its m nearest outside rows to it*. A normal cluster is tight but sits inside a crowd of similar rows; the anomalies are tight and far from everyone else.

![All seven detectors on real data, including group_residual and group_isolated](figures/real_data.png)

| dataset | group_isolated p@m / AUC | plain group | best other detector (p@m) |
|---|---|---|---|
| optdigits | **0.99 / 1.00** (148 of 150) | 0.00 / 0.79 | 0.01 (ae, group_residual) |
| musk | **1.00 / 1.00** | 0.00 / 0.50 | 0.99 (norm) |
| fraud | **0.87 / 0.97** | 0.002 / 0.11 | 0.69 (svd) |

**This is given the true m.** Guessing it wrong (precision still measured at the true count):

| m used | optdigits | musk | fraud |
|---|---|---|---|
| ½ × true | 0.00 | 1.00 | 0.835 |
| true | 0.99 | 1.00 | 0.87 |
| 2 × true | 0.00 | 0.00 | 0.002 |

- **Overestimating m by 2× drops it to about 0 on all three datasets**, and underestimating by 2× breaks optdigits. On synthetic data a guess within 2× kept most of the advantage (3.5). On real data it does not.
- **The fraud result is not a lucky subsample.** Two other draws of the 5,000 normal rows give 0.866 and 0.864.
- **Synthetic check:** a test with three big normal clusters, slightly tighter than the anomaly group, gives plain group ≤ 0.1 and group_isolated ≥ 0.9.

Source: `results/real_data.csv`, `results/group_isolated_checks.csv` (`check_group_isolated.py`).

#### Choosing m without labels (auto-m): right only on musk

`pick_m` runs group_isolated for m = 10, 15, 20, 30, 50, 75, 100, 150, 200 and keeps the m with the highest isolation. Labels are never used to choose.

| dataset | true m | chosen m | p@true m / AUC |
|---|---|---|---|
| musk | 97 | 100 | **1.00 / 1.00** |
| optdigits | 150 | 10 | 0.00 / 0.42 |
| fraud | 492 (outside the grid) | 50 | 0.06 / 0.46 |

- **Musk has one clear peak** at the true size: isolation is 0.50–0.56 at m = 75–100 and 0.14–0.22 everywhere else.
- **Optdigits has a local peak at exactly the true m = 150** (0.307), but a 10-row group is far more isolated (0.578) and wins. Small groups can look isolated just by being small, so the raw score favours small m.
- **Fraud has no clear peak** (0.22–0.32 across the grid).

Source: `results/group_isolated_auto_m.csv` (`run_auto_m.py`).

#### Open question: choosing the group size without labels

group_isolated works on all three datasets when it knows m, and the max-isolation rule chooses m on only one. Three untested ideas:

- **Shuffled-null comparison:** compare each m's isolation with the isolation at the same m on column-shuffled data.
- **A minimum m.**
- **The largest local peak** instead of the overall maximum.

All three came from looking at these three datasets, so testing them here would be circular. They are future work, to be tested on fresh datasets with predictions written down first.

### 3.7 Autoencoder

An autoencoder (`ae_detect.py`, PyTorch) learns to compress each row to 8 numbers and rebuild it; the score is the rebuild error. It is trained on all rows, anomalies included, since real data comes without labels. `sweep_ae.py` runs it next to the other three detectors: n = 1000, d = 500, 20 anomalies, strength 0–15, both modes, 3 seeds.

![AUC vs strength for svd, norm, group and ae, shared and independent modes](figures/sweep_ae.png)

| strength | shared: ae | shared: norm | independent: ae | independent: norm |
|---|---|---|---|---|
| 0 | 0.44 | 0.47 | 0.56 | 0.55 |
| 5 | **0.58** | 0.67 | 0.68 | 0.76 |
| 8 | 0.40 | 0.89 | 0.81 | 0.93 |
| 10 | 0.30 | 0.98 | 0.86 | 0.99 |
| 12 | 0.25 | 1.00 | 0.87 | 1.00 |
| 15 | 0.25 | 1.00 | 0.85 | 1.00 |

*AUC, mean of 3 seeds.*

- **Shared mode: it peaks, then inverts.** The best AUC is 0.58 at strength 5. By strength 12–15 it falls to about 0.25, well below chance, so it ranks the anomalies as the *most* normal rows. Likely cause (not tested directly): 20 rows pushed along one shared direction are a pattern the autoencoder can learn, so it rebuilds them well, while pure noise can't be compressed. A contaminated autoencoder learns the anomaly direction as normal. It also inverts on optdigits (AUC 0.40, 3.6).
- **Independent mode: it tracks below norm.** Here there is no shared pattern to learn, and it behaves like a noisier row-length test. It is level with norm at strengths 0–1 (0.56 vs 0.55), then falls behind and levels off at 0.85–0.87 while norm reaches 1.00.

Source: `results/sweep_ae.csv`.

#### GPU check (Colab Tesla T4)

The autoencoder (`ae_detect.py`) takes `device="cuda"`. [`notebooks/colab_ae_gpu.ipynb`](notebooks/colab_ae_gpu.ipynb) was run once on Google Colab (torch 2.14.1+cu130, Tesla T4) to check that the GPU gives the same answers and to time it.

| run | CPU | GPU | speed-up | AUC (CPU / GPU) |
|---|---|---|---|---|
| n = 1000, d = 500, independent, strength 10 (50 epochs, batch 64) | 4.6 s | 3.0 s | 1.53× | 0.869 / 0.875 |
| n = 20,000, d = 500 (10 epochs, batch 512) | 2.2 s | 1.0 s | 2.26× | 0.973 / 0.973 |
| optdigits, GPU only | | | | – / 0.398 (p@m 0.007) |

- **Same answers, up to rounding.** CPU and GPU scores correlate at 0.9987 on the n = 1000 run. The small differences come from floating-point arithmetic on the GPU, which uses different kernels and summation orders, some of them non-deterministic, so the results are not bit-for-bit identical.
- **The speed-up grows with the size of the job,** from 1.53× to 2.26×. The larger run also uses bigger batches (512 vs 64), and these two runs can't separate data size from batch size.
- **Optdigits matches the CPU run** (AUC 0.397, p@m 0.007 in 3.6): the autoencoder inverts there on either device.

![Colab: torch version and GPU name](figures/colab/01_gpu_name.png)
![Colab: CPU vs GPU on n = 1000](figures/colab/02_cpu_vs_gpu_small.png)
![Colab: CPU vs GPU on n = 20,000](figures/colab/03_cpu_vs_gpu_20k.png)
![Colab: autoencoder on optdigits on the GPU](figures/colab/04_optdigits_gpu.png)

Source: [`results/colab_gpu.md`](results/colab_gpu.md) (numbers copied from the notebook output; one run each, so timings are rough).

### 3.8 Agent eval: Claude Code with vs without the skill

The detectors are packaged as a Claude Code skill (`.claude/skills/anomaly-detection/`: `SKILL.md` plus `detect.py`). The question is whether Claude finds the anomalies better with the skill than without it.

**Setup** (`run_eval.py`):
- **5 tasks**, each a 1000 × 500 CSV with 20 planted anomalies:
  - **shared8:** shared mode, strength 8.
  - **shared3:** shared mode, strength 3, below what any detector here finds reliably.
  - **shared65:** shared mode, strength 6.5, right at the SVD edge.
  - **indep8:** independent mode, strength 8.
  - **messy8:** shared8 plus one missing value, a constant column and a text column.
- **The agent:** Claude Code (`claude -p --model sonnet`), asked to find the anomalous rows and end with a `ROWS:` line.
- **Isolation:** every run gets a fresh, empty folder in the system temp directory containing only the CSV. With the skill, the skill folder is added too.
- **No answer key in reach:** the labels live in `../eval-labels`, outside the repo and outside every sandbox.
- **Predictions first:** they were written down before each batch except the first v1 pair (shared8, shared3), and every task is reported win or lose (`results/eval_v1/PREDICTIONS.md`, `results/eval_v2/PREDICTIONS.md`).

**Results** (hits / rows flagged; 20 anomalies per task):

| task | unaided (v1) | skill v1 | skill v2 (4 runs) |
|---|---|---|---|
| shared8 | 20 / 20 | 19 / 19 | 19 / 19 every run |
| shared3 | none flagged | none flagged | 0 / 1 every run (1 false alarm) |
| shared65 | **18 / 18** | **0 (answered "none")** | 19 / 20 every run |
| indep8 | **8 / 11** | **0 (answered "none")** | 4 / 5 every run |
| messy8 | 20 / 20 | 20 / 20, reported only the text column | 19–20 / 20, reported all 3 data problems every run |

**v1 lost to unaided Claude on 2 of 5 tasks.** On shared65 and indep8, `detect.py` found k = 0 (on shared65 the top singular value was 53.87 against an edge of 53.98), and following SKILL.md v1 Claude read that as "no anomalies" and answered `ROWS: none`. Without the skill, Claude invented its own approach. On shared65 it grew groups of 20 rows by repeatedly taking the rows most similar to the current group (the same idea as the truncated power method in 2.3b), checked the best group against pure-noise copies (score 0.091 vs 0.040–0.049), and returned 18 rows, all real. On indep8 it tested row lengths. In the v1 predictions shared65 was expected to be "close to a tie"; it was not.

**v2 fixed the instructions as much as the code.** SKILL.md v2 says k = 0 means "no shared pattern above the edge", not "no anomalies". `detect.py` v2 runs all three detectors (SVD, norm, group with a column-shuffled null) and reports which one flagged each row. Results:
- **shared65:** 19 / 20.
- **indep8:** 4 of 5 flagged rows are real. Still behind unaided Claude's 8 of 11: v2 accepts only rows with row-length z ≥ 3.5, which trades recall for precision.
- **shared8:** unchanged at 19 / 19.
- **messy8:** 19–20 / 20, and every v2 answer reports the dropped text column, the dropped constant column and the row skipped for its missing value.
- **shared3:** a new false alarm, 1 row, on every run.

**Faster and cheaper on the easy task.** On shared8 the unaided run took 147 s and $0.19; with skill v1 it took 17 s and $0.096, **8.6× faster at half the cost**. The v2 repeats took 12.5–38.1 s at $0.092–0.094 each, 3.9–11.7× faster. Times are wall-clock, including the agent's own computation, and the unaided figure is a single run.

**The 3-run repeat was identical** on every task except messy8, where one run left out the one row flagged only by the group detector. `detect.py` is deterministic and Claude mostly passes its output through, so the repeats show Claude isn't adding noise. They are not independent samples of the method.

Sources: `results/eval_v1/` and `results/eval_v2/` (`eval.csv`, transcripts, answers, `PREDICTIONS.md`), `results/eval_v2/v1_vs_v2.txt`, `results/eval_v2_repeat/summary.txt`. The shared8 times and costs come from the `duration_ms` and `total_cost_usd` fields of the transcripts, because `results/eval_v1/eval.csv` holds only the second v1 batch.

### 3.9 validate-data: does a second skill help?

A second skill, `.claude/skills/validate-data/` (`SKILL.md` plus `validate.py`), checks a CSV for missing values, non-numeric, constant and duplicate columns, too-small size and (new) columns on very different scales. The question is whether installing it next to the anomaly-detection skill changes what Claude finds. Predictions were written down before each step ([`results/eval_v3/PREDICTIONS.md`](results/eval_v3/PREDICTIONS.md)).

**Two new tasks**, both built from shared8 (n = 1000, d = 500, 20 anomalies, strength 8, seed 0):
- **scaled8:** column f7 multiplied by 1,000,000.
- **missing8:** f3 set to NaN in 10 of the 20 anomaly rows.

**scaled8: the prediction was wrong, so it is only a control.** I predicted `detect.py` would catch about 0–2 of 20, because f7's variance would swamp everything else. It caught 20/20 with SVD and with group, because `detect.py` already standardizes every column. `validate.py` did flag the problem (f7, scale ratio 1,072,870.6), but there was nothing left for it to fix.

**missing8: dropping the rows removes the anomalies.** `detect.py` drops rows with missing values, and here all 10 such rows are anomalies.

| `detect.py` run | rows used | SVD | group | group quality / shuffled null |
|---|---|---|---|---|
| on missing8 as is | 990 | 0 / 20 (k = 0) | 10 / 20 | 0.0598 / 0.0502 (1.19×) |
| after median-imputing f3 | 1000 | 20 / 20 (k = 1) | 20 / 20 | 0.1131 / 0.0499 |

With only 10 anomalies left, the shared pattern drops below the Marchenko–Pastur edge, and group quality is under the "about 1.3× the null" that the anomaly-detection skill requires before trusting the group list. So the 10 anomalies in that list are there, but the skill's own rules say not to report them.

**A bug in the skill instructions came first.** `validate-data/SKILL.md` said "missing values: drop those rows if under 5% of rows". missing8 has 10 of 1000 rows missing (1%), so the skill would have told Claude to drop exactly the anomalies. Before any agent run, the rule was changed to: never drop rows with missing values before anomaly detection; fill each missing cell with its column median and report which rows were filled. The agent was never run with the old rule.

**Agent results** (Claude Code, Sonnet; "without" = anomaly-detection skill only, "with" = both skills; caught / 20, false alarms = rows flagged that are not anomalies):

| task | without validate-data | with validate-data |
|---|---|---|
| missing8 (3 runs each) | 1 / 20, 1 false alarm, every run | 20 / 20, 0 false alarms, every run |
| scaled8 (1 run each) | 20 / 20, 0 false alarms | 20 / 20, 1 false alarm |

- **Without validate-data**, Claude let `detect.py` drop the 10 rows, correctly refused the weak group list, and answered `ROWS: 627,665` on all 3 runs: two rows far from the centre, one of them an anomaly. It did list the 10 dropped rows and said they "could be anomalous", but did not go back and check them.
- **With validate-data**, Claude median-imputed f3, reran `detect.py`, and returned the 20 anomalies on all 3 runs. In the first run its first `ROWS:` line had a stray 21st row, which it corrected itself; the corrected last line is the one scored.
- **On scaled8** the extra false alarm is row 627, a high row-length row (z = 4.2) that Claude added on purpose.
- Times were 18–36 s and costs $0.09–0.23 per run in both conditions.

The effect on missing8 comes from one choice by the agent, impute vs drop, and that choice was the same on every run in each condition. As with 3.8, `detect.py` is deterministic, so the repeats show the agent's choice is stable; they are not independent tests of the method. It is also one task, built so that the missing values fall on anomalies.

Sources: `results/eval_v3/` (`PREDICTIONS.md`, `eval.csv`, transcripts and answers, `scaled8_detect.json`, `scaled8_validate.json`, `missing8_detect.json`, `missing8_imputed_detect.json`) and `results/eval_v3/missing8_repeat/eval.csv`.

#### Random gaps on real data

missing8 was rigged: the gaps were put on anomaly rows. Here a random 1% of cells is blanked in the raw ADBench tables, with no targeting (`random_gaps.py`, seeds 0, 1, 2). A row has a gap with chance 1 − 0.99^d, so dropping rows with gaps should remove about 81% of musk (d = 166) and 47% of optdigits (d = 64).

| musk (97 anomalies) | rows kept | anomalies kept | SVD caught | norm caught |
|---|---|---|---|---|
| clean | 3062 | 97 | 95 | 96 |
| drop rows with gaps (`detect.py` default), seeds 0 / 1 / 2 | 597 / 576 / 591 | 20 / 18 / 18 | 20 / 18 / 18 | 20 / 18 / 18 |
| median-fill first, seeds 0 / 1 / 2 | 3062 | 97 | 96 | 96 |

- **The row loss matches the formula:** 80.5–81.2% of musk rows and 46.9–47.4% of optdigits rows are dropped.
- **The detectors are not confused; they never see the dropped rows.** On musk, SVD and norm still rank every surviving anomaly first (AUC 1.000 on the kept rows), so the loss is entirely the ~78 anomalies thrown away before scoring. Median-filling gives back the clean numbers.
- **optdigits can't show a loss in caught rows,** because SVD, norm and group catch 0 / 150 even on clean data (3.6). Dropping rows still lowers group's AUC from 0.794 to 0.54–0.59.

**The agent on musk with gaps** (seed 0; Sonnet; the prompt said "about 100 may exist"; 2 runs per condition):

| condition | caught / 97, run 1 | run 2 | false alarms |
|---|---|---|---|
| anomaly-detection only | 0 ("none") | 0 ("none") | 0 |
| anomaly-detection + validate-data | 97 | 36 | 0 |

The prediction (18–20 vs 90+) was wrong in an instructive way. **All four runs filled the gaps**, including both runs without validate-data: `detect.py` reports the rows it drops, and the agent saw that 2,465 of 3,062 were gone and redid the analysis with medians. The difference came later. The anomalies form rows 0–96 of the file, and **ADBench stores anomalies as one contiguous block** (optdigits: the last 150 rows). Both runs without validate-data, and the second run with it, judged that block a "natural cluster" of similar molecules and reported none or only its most extreme rows; the first run with validate-data read the same contiguity as a sign that the rows were planted. So this test does not show that validate-data helps on musk: imputation happened either way, and the outcome turned on a judgement about row order, with 2 runs per condition. An agent task built from ADBench needs its rows shuffled first. The script results above don't depend on row order.

**Rerun with the rows shuffled** (`musk_gaps_v2`: same gaps, rows shuffled with seed 0; 2 runs per condition):

| condition | caught / 97, run 1 | run 2 | false alarms |
|---|---|---|---|
| anomaly-detection only | 0 | 0 | 100, 100 |
| anomaly-detection + validate-data | 97 | 0 | 3, 100 |

All four runs filled the gaps again. Without the contiguous block, no run answered "none"; instead three of the four reported the group detector's 100 rows, none of which are anomalies, and one (with validate-data) trusted the row-length scores and caught 97. What decided it was the anomaly-detection skill's own rule, "if group quality is clearly above the null, report that group": on musk the plain group detector finds a tight cluster of normal rows (quality 0.77 against a shuffled null of about 0.10, and 0 / 97 on clean data, as in 3.6). So on real data with random gaps, the second skill was not what mattered: the agent fills the gaps either way, and the weak point is the first skill's rule for trusting the group detector. Across both musk tasks, runs without validate-data caught anomalies 0 times in 4 and runs with it 3 times in 4 (97, 36, 97, 0), but with every run filling the gaps there is no mechanism for that, and 4 runs per condition is too few to rule out chance.

#### What validate-data did, and what it didn't

- **Agents fill large gaps on their own.** On musk with random gaps, `detect.py` dropped 2,465 of 3,062 rows, and all 8 agent runs, with or without validate-data, noticed and filled them with medians.
- **validate-data changed the outcome only on missing8,** where the gaps were quiet: 10 dropped rows out of 1,000. Without validate-data the agent listed the dropped rows but did not go back to them (1 / 20 on 3 of 3 runs); with it, the agent filled them (20 / 20 on 3 of 3 runs).
- **Known limitation: on real data, the anomaly-detection skill's rule sent the agent to the wrong rows.** Skill v2 says to trust the group list when its quality beats the shuffled null. On shuffled musk with gaps, 3 of 4 runs followed that rule and reported 100 normal rows; the plain group detector finds a tight normal cluster there (3.6). The one good run trusted the row-length scores instead.

#### Open questions

- **Only trust the group list when another detector agrees?** On musk the agents found almost no overlap between the group list and the row-length list, and the row-length list was the right one (it catches 96 / 97 on median-filled musk). Requiring agreement would have avoided the 100 false alarms; it is untested, and would need to be judged on fresh data.
- **At what number of dropped rows does an unaided agent stop noticing?** It refilled 2,465 dropped rows of 3,062 every time, and did not refill 10 of 1,000. The threshold in between is unknown.

Sources: `results/eval_v3/random_gaps/scripts.csv`, `results/eval_v3/random_gaps/agent/` (`eval.csv`, transcripts, answers), `results/eval_v3/random_gaps/agent_shuffled/` and `results/eval_v3/PREDICTIONS.md`.

### 3.10 lit-survey: catching fake citations

AI agents writing literature surveys sometimes cite papers that don't exist, or real papers with the wrong year or first author. The `lit-survey` skill checks each claimed reference (title, year, first author) against Crossref and OpenAlex. The question here is which checking method catches fakes **without flagging real papers**. The setup treats this as anomaly detection: a few fakes hidden among many real references. Predictions were committed before each phase ([`results/lit_survey/PREDICTIONS.md`](results/lit_survey/PREDICTIONS.md)).

**Benchmark** (`src/scripts/lit_build_bench.py`). The benchmark has 200 real papers on photonic and optical neural networks, sampled from OpenAlex, with first authors confirmed in Crossref. It adds 75 fakes: 25 with the year shifted by 1–3 (never onto any year either catalogue lists for that paper), 25 with another paper's first author, and 25 invented titles. The references were split by type with seed 0 into a BUILD half (100 real + 38 fake) and a TEST half (100 real + 37 fake). Everything was built and tuned on BUILD, and each method was scored once on TEST. The answer key lives outside the repo (`../eval-labels/`), and every API response is cached in `data/lit_bench/cache/` (git-ignored).

**Methods**
- **v2 / v3:** the skill's old rule takes the best of 5 Crossref title hits and flags a reference if the title similarity is below 0.85 or the year or first author differs. v3 also sends the author to Crossref.
- **Fellegi-Sunter (FS)** (`src/research_skills/lit/fs.py`): record linkage. Candidates from Crossref and OpenAlex are merged by DOI, keeping every title, year and author spelling either source gives. Each clue gets a level: title high / mid / low, author exact / fuzzy / no, year exact / ±1 / off, venue yes / no. A level adds a weight log(m/u). Here m is how often the level appears when the candidate is the claimed paper, and u is how often it appears when the candidate is a different paper. A reference whose best candidate scores below the threshold is flagged. The threshold was chosen on BUILD as the one that catches the most fakes while flagging at most 5% of real papers. *Supervised* learns m and u from BUILD labels. *EM* learns them with no labels, but its threshold still uses labels. *Label-free* also sets the threshold without labels, at posterior P(match) = 0.5.
- **Citation neighbours** (`neighbours.py`): count how many other references in the same list a paper cites or is cited by. The idea was that fakes are isolated.
- **Combined** (`combine.py`): logistic regression on FS score + links.

**Results on TEST** (scored once; [`results/lit_survey/final_test.csv`](results/lit_survey/final_test.csv)):

| method | wrong year | wrong author | invented | all fakes | real flagged |
|---|---|---|---|---|---|
| v2 (old skill) | 12 / 12 | 13 / 13 | 12 / 12 | 37 / 37 | 19 / 100 |
| v3 (+ author query) | 12 / 12 | 13 / 13 | 12 / 12 | 37 / 37 | 13 / 100 |
| **FS supervised** | 12 / 12 | 13 / 13 | 12 / 12 | 37 / 37 | **0 / 100** |
| FS EM | 12 / 12 | 13 / 13 | 12 / 12 | 37 / 37 | 0 / 100 |
| FS EM, label-free threshold | 0 / 12 | 0 / 13 | 9 / 12 | 9 / 37 | 0 / 100 |
| neighbours (raw / title-gated) | 0 / 12 | 0 / 13 | 0 / 12 | 0 / 37 | 0 / 100 |
| combined (FS + links) | 12 / 12 | 13 / 13 | 12 / 12 | 37 / 37 | 0 / 100 |

![Fakes caught and real papers flagged on TEST, by method](figures/lit/methods_test.png)

- **Every method with a tuned threshold catches every fake; they differ in false alarms.** v2 flags 19 real papers. In 11 of them its best Crossref hit was a different record. In the other 8 it found the right record but the year or author disagreed, 6 of them on year alone (`results/lit_survey/baselines_test_false_alarms.json`). FS flags none, because it accepts any year or author spelling either catalogue gives and weighs the clues together.
- **EM learns nearly the same weights as the supervised fit without labels** (title-high +4.9 vs +3.5, author-no −1.9 vs −4.4, year-off −2.0 vs −4.1; `results/lit_survey/fs_params.json`). But a threshold set without labels catches only invented titles.
- **On BUILD, FS flagged 1 real paper:** "Optical Neural Networks" (Fennessy, 2018). Its generic title matched a different 1989 paper with the same title, and the real record was not among the candidates (`results/lit_survey/fs_build.json`, ref091). The trade-off curve shows how the threshold was chosen:

![FS trade-off on BUILD: fakes caught vs real flagged as the threshold moves](figures/lit/tradeoff_fs_build.png)

**Caveat: the years make this benchmark too easy.** Each real reference copies its OpenAlex record exactly. Each wrong-year fake avoids every year either catalogue lists. So on this benchmark a year that is off by one is a perfect fake signal, which real reference lists won't give: preprint and journal years often differ by one. FS's 0 / 100 is a best case. What should carry over is the comparison, FS against the v2 / v3 false alarms. The skill's SKILL.md therefore tells the agent to check `year_near` cases rather than reject them.

**Negative result: citation neighbours don't separate fakes from real papers.** 64 of 100 real BUILD papers have a citation link to another reference in the list (78 / 100 on TEST), more than predicted. But 36 have none, and 16 of 100 have no in-list links *and* zero citations overall. To a link-based rule, those look exactly like a fake. No rule on the BUILD grid caught any fake while flagging at most 5% of real papers, so the chosen rule never flags anything. Invented titles were the least connected (25% linked on TEST) but still overlap heavily with real papers (`results/lit_survey/neighbours_rule.json`, `neighbours_test.json`). In the combined model, links get a coefficient of −0.15 against FS's −3.71 (standardized; `combined_params.json`), so they add nothing.

![Share of references with any in-list citation link, by type](figures/lit/neighbours_by_type.png)

**The skill now uses FS supervised.** `.claude/skills/lit-survey/verify.py` scores with the BUILD weights and threshold in `fs_model.json` (written by `src/scripts/lit_export_model.py`); the old rule stays behind `--method v2`. In `SKILL.md`, "ok" means cite it, and "suspect" means look the paper up by DOI or author and cite it only if confirmed. Never invent a DOI.

#### Next questions
- **Claim checking:** does the cited paper actually support the sentence it is attached to? Existence is only the first test.
- **Catalogue coverage bias:** are real papers from African institutions and venues missing from Crossref / OpenAlex more often, so they get flagged as fakes more often?
- **Agent eval:** does an agent with the skill cite fewer fakes, and drop fewer real papers, than one without it? (Not run; needs agent runs.)
- **Harder fakes:** add ±1-year noise to real references and make fakes with near-miss titles, so that the year stops being a free signal.

Sources: `results/lit_survey/` (`PREDICTIONS.md`, `final_test.csv`, `baselines_test.csv`, `method_fs.csv`, `method_neighbours.csv`, `fs_params.json`, `combined_params.json`, `neighbours_rule.json`), `figures/lit/`.

## 4. Findings

1. **Theory predicts the failure point.** The SVD + MP detector does not degrade gradually. It goes from chance to near-perfect within about 1.5 units of strength, starting close to the BBP prediction of 5.95.
2. **Structure decides the winner.** Shared-direction anomalies favour SVD in the middle range; independent anomalies favour the plain norm baseline by a wide margin. SVD's threshold for independent anomalies (about 25–27) matches the single-anomaly prediction (26.6).
3. **The detector usually knows when it sees nothing, but not always.** When k = 0 it returns all-zero scores instead of a confident wrong answer, which matters if an agent or a pipeline acts on its output. But on pure noise (strength 0) one of the five seeds still finds k = 1: the largest noise eigenvalue happens to land just past the edge. So the edge is not a guarantee against false alarms.
4. **Small estimator details matter.** One wrong constant in the noise estimate cost about one unit of strength.
5. **The spectral threshold is not the limit for every method.** A group-similarity search (truncated power method) finds shared-direction anomalies about 1.4 units of strength below where SVD does. It needs the group size within about 2×, not exactly.
6. **On real data the anomalies are not the only group.** Normal rows form tighter clusters, so the tightest group is the wrong one. Choosing the group by isolation fixes this on optdigits, musk and fraud, but only when the group size is known (3.6).
7. **Removing structure can remove the signal.** Projecting out the strong directions before searching failed, because those directions hold 83–99% of the anomalies' own energy (3.6).
8. **An autoencoder trained on contaminated data can learn the anomalies as normal.** On shared anomalies its AUC peaks at 0.58 (strength 5) and then inverts to about 0.25 by strength 12–15. On independent anomalies it stays below the plain row-length baseline (3.7).

## 5. Limitations

- **Mostly synthetic data.** The synthetic experiments use Gaussian noise with independent features and σ² = 1. The real-data check (3.6) covers only three ADBench datasets, one run each, and fraud is a subsample with a 9% anomaly rate instead of 0.17%.
- **One kind of anomaly.** Anomalies are additive shifts along a direction. Other types (scaled rows, swapped features, clusters, gradual drift) are not tested yet.
- **Few seeds.** 3–5 seeds per point. The transition region (6.0–7.0) has visible seed-to-seed variation, for example the 0.34 vs 0.22 gap in 3.3.
- **False alarms on pure noise.** The detector uses the asymptotic Marchenko–Pastur edge with no safety margin, so at finite n the largest noise eigenvalue sometimes crosses it (1 seed in 5 at strength 0). A margin based on the Tracy–Widom distribution would control this.
- **No standard outlier methods yet.** No Isolation Forest or robust-PCA comparison.
- **The group detectors need m and are slow at scale.** On synthetic data a guess 4× off loses most of the advantage (3.5). On real data group_isolated needs m much more precisely, and the label-free choice of m works on 1 of 3 datasets (3.6). It also builds n × n tables (about n³ work per iteration), which is fine at n = 1000 but not at n = 100,000.
- **The skill's group-trust rule fails on real data.** `SKILL.md` tells the agent to report the group list when its quality beats the shuffled null. On musk that list is a tight cluster of normal rows, and 3 of 4 agent runs reported it (3.9). The agent evals are also small: 1–3 runs per condition.
- **Simplified threshold.** The formula in 2.5 uses s²·m/n for the spike size and ignores small corrections (for example, centering removes a fraction of the signal), so it only approximates where the transition sits.

## 6. Reproduce

All commands run from the repo root.

```bash
# install
python -m venv .venv
source .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt      # numpy, scipy, scikit-learn, matplotlib, pandas, pytest, torch
pip install -e .                     # makes `import research_skills` work

# run the tests
pytest -q

# figures (each one takes seconds unless noted)
python src/scripts/plot_synth.py            # -> figures/synth_strength.png
python src/scripts/plot_spectrum.py         # -> figures/spectrum.png
python src/scripts/compare_noise_fix.py     # -> figures/noise_fix_n1000.png (about 1.5 minutes)

# sweeps
python src/scripts/sweep.py                 # -> results/sweep_svd.csv, figures/sweep_svd.png
python src/scripts/sweep.py --true-sigma    # -> results/sweep_svd_true_sigma.csv, figures/sweep_svd_true_sigma.png
python src/scripts/plot_true_vs_est.py      # -> figures/sweep_true_vs_est.png (reads the two CSVs above)
python src/scripts/sweep_modes.py           # -> results/sweep_modes.csv, figures/sweep_modes.png (about 1.5 minutes)
python src/scripts/sweep_group.py           # -> results/sweep_group.csv, figures/sweep_group.png (about 1 minute)
python src/scripts/sweep_m_guess.py         # -> results/sweep_m_guess.csv (about 1 minute)
python src/scripts/sweep_ae.py              # -> results/sweep_ae.csv, figures/sweep_ae.png

# real data (downloads ADBench files into data/real/ on first use)
python src/scripts/run_real.py              # -> results/real_data.csv, figures/real_data.png (about 5 minutes)
python src/scripts/diagnose_group_real.py   # -> results/group_real_diagnosis.csv (about 2 minutes)
python src/scripts/check_group_isolated.py  # -> results/group_isolated_checks.csv (about 5 minutes)
python src/scripts/run_auto_m.py            # -> results/group_isolated_auto_m.csv (about 15-20 minutes)

# agent eval (needs the Claude Code CLI; costs about $0.10 per run; labels go to ../eval-labels)
python src/scripts/make_csv.py shared8 shared 8     # one call per task: name, mode, strength
python src/scripts/run_eval.py --tasks shared8 shared3 shared65 indep8 messy8 --out results/eval_new
python src/scripts/summarize_eval.py results/eval_new --agg
```

`pyproject.toml` has no dependency list, so `pip install -e .` on its own won't install numpy and the rest: run `requirements.txt` first. `torch` is used only by the autoencoder detector (`ae_detect.py`). If you want to skip the large download, install the other packages by hand and leave out the autoencoder.

All randomness goes through an explicit `seed`, so every number above can be regenerated exactly.

### Quick example

```python
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores
from research_skills.evaluate import evaluate

X, labels = make_data(n=1000, d=500, n_anomalies=20, strength=8.0, seed=0, mode="shared")
scores, k = svd_scores(X)
print(k, evaluate(scores, labels))   # k = number of directions above the MP edge
# 1 {'precision_at_m': 1.0, 'auc': 1.0, 'hits': 20, 'm': 20}
```

## 7. Tests

112 tests, all passing (`pytest -q`). None of them touch the network: the lit-survey tests use small saved API responses in `tests/data/lit/`. They cover:

- **Data generator (9):** output shapes; the number of anomalies; the same seed gives the same data and different seeds give different data; only anomaly rows move as strength changes; in independent mode every anomaly moves exactly `strength` and normal rows don't move; too many anomalies, a negative strength and an unknown mode raise errors.
- **SVD detector (3):** on pure noise it finds k = 0; at strength 10 it finds exactly one direction and at least 18 of its top 20 rows are real anomalies; scores have one entry per row and are never negative.
- **Group detectors (5):** one score per row and a quality between −1 and 1; at strength 6.0 (where SVD catches about 19%) at least 18 of its top 20 rows are real anomalies; group_residual beats plain group when 2 strong normal directions hide a group below the edge; group_isolated beats plain group when big normal clusters are slightly tighter than the anomaly group; pick_m finds the true group size (20) without labels.
- **SVD residual (2):** it removes 2 strong normal directions and finds anomalies pushed off them; with k = 0 it equals the norm baseline.
- **Autoencoder (4):** shape and non-negative scores; same seed, same result; `device="cpu"` matches the default; asking for CUDA without a GPU warns and falls back to the CPU.
- **Real data (2):** Optdigits loads as 5216 × 64 with about 2.9% anomalies; an unknown dataset name raises an error.
- **Evaluation (5):** a perfect ranking gives precision 1 and AUC 1; a reversed ranking gives precision 0 and AUC 0; a small hand-worked example matches; labels with no anomalies raise an error; and a strength-0 sanity check. With strength 0 the labels still mark 20 "anomalies", but the data is pure noise, so the detector must score at chance (AUC 0.5). If it scored higher, the experiment would be leaking the answer key.
- **validate-data (4):** a clean table passes; missing values, constant and duplicate columns, and columns on very different scales are reported.
- **lit-survey (78):**
  - *Fetching (11):* the same request in any parameter order hits the same cache entry; a second call is served from the cache; a timeout and a generic User-Agent are sent; a 404 is cached; retries back off and give up; a long Retry-After fails fast; the OpenAlex key is sent but never cached; requests are rate-limited.
  - *Parsing (16):* OpenAlex abstracts, DOIs and works; Crossref first authors, all years and missing fields; title normalisation and similarity; picking a first-author family name, with conflicts returning none.
  - *Benchmark and scoring (14):* fakes never reuse a true year or author; invented titles keep their donor's year and author; the split is deterministic and stratified by type; the public file holds only the claim; per-type scores, rejecting mismatched ids.
  - *Methods (29):* the v2 / v3 baselines; candidate merging by DOI; FS comparison levels, supervised and EM fits, best candidate, the trade-off curve and threshold choice; citation-link counting and the neighbours rule; the combined model.
  - *Skill (8):* `ok` for an exact match; `suspect` with the disagreeing fields named; `not_found` when there are no candidates; a missing year adds nothing; the model file loads and matches the BUILD fit.

## 8. Repository layout

```
research-skill-library/
├── src/
│   ├── research_skills/
│   │   ├── synth.py            # make_data: Gaussian noise + planted anomalies (shared / independent)
│   │   ├── svd_detect.py       # svd_scores, svd_residual_scores/_matrix, mp_median: SVD + Marchenko–Pastur edge
│   │   ├── norm_detect.py      # norm_scores: row-length baseline
│   │   ├── group_detect.py     # group_scores, group_residual_scores, group_isolated_scores, pick_m
│   │   ├── evaluate.py         # precision@m and ROC AUC
│   │   ├── ae_detect.py        # ae_scores: PyTorch autoencoder reconstruction error (cpu or cuda)
│   │   ├── real_data.py        # load_adbench: optdigits, musk, fraud (cached in data/real/)
│   │   └── lit/                # citation checking (lit-survey)
│   │       ├── fetch.py        # CachedClient: cached, rate-limited GET with retries (Crossref, OpenAlex)
│   │       ├── text.py, openalex.py, crossref.py   # normalising and parsing records
│   │       ├── bench.py        # fake citations (wrong year / author, invented) and the stratified split
│   │       ├── baselines.py    # v2 / v3: the old title-search rule
│   │       ├── candidates.py   # Crossref + OpenAlex candidates merged by DOI
│   │       ├── fs.py           # Fellegi-Sunter levels, supervised and EM fits, thresholds
│   │       ├── neighbours.py   # citation links within a reference list
│   │       ├── combine.py      # logistic regression on FS score + links
│   │       ├── score.py        # per-type catch rates and real-flagged rate
│   │       └── check.py        # check one reference with the saved FS model (used by the skill)
│   └── scripts/
│       ├── plot_synth.py, plot_spectrum.py, plot_transition.py
│       ├── finite_size.py, compare_noise_fix.py, plot_true_vs_est.py
│       ├── sweep.py, sweep_modes.py, sweep_group.py, sweep_m_guess.py, sweep_ae.py
│       ├── run_real.py, diagnose_group_real.py, check_group_isolated.py, run_auto_m.py   # real data
│       ├── make_csv.py, run_eval.py, summarize_eval.py   # agent eval: with vs without the skill
│       ├── make_missing_task.py, make_scaled_task.py, make_musk_gaps_task.py, random_gaps.py   # validate-data tasks
│       └── lit_build_bench.py, lit_baselines.py, lit_fs.py, lit_neighbours.py, lit_combined.py, lit_export_model.py   # lit-survey
├── tests/                      # one test_*.py per module (test_lit_*.py for lit/); offline fixtures in tests/data/lit/
├── notebooks/                  # colab_ae_gpu.ipynb: autoencoder CPU vs GPU timing on Colab
├── .claude/skills/
│   ├── anomaly-detection/      # the evaluated skill: SKILL.md + detect.py (SVD, norm, group on any CSV)
│   ├── validate-data/          # data checks before analysis: SKILL.md + validate.py (evaluated in 3.9)
│   └── lit-survey/             # citation check: SKILL.md + verify.py + fs_model.json (FS weights and threshold)
├── data/lit_bench/             # citation benchmark claims (build.json, test.json); API cache git-ignored
├── results/                    # CSV outputs of the sweeps, real-data runs and agent evals (eval_v1, eval_v2, eval_v2_repeat, eval_v3)
│   └── lit_survey/             # PREDICTIONS.md and every lit-survey result (final_test.csv, ...)
├── figures/                    # PNGs used in this README (figures/lit/ for lit-survey)
├── requirements.txt
└── pyproject.toml
```

## 9. Roadmap

The experiments above are the foundation. The aim is a small, stacked library of **Claude Code skills** for research data work, each one measured rather than assumed to help.

**Before the end of December 2026**
- [x] **`anomaly-detection` skill**: wrap the SVD + MP detector and the norm baseline as a `SKILL.md`, with guidance on when each one applies (shared vs independent structure, what k = 0 means). Done, with the group detector added in v2; see [3.8](#38-agent-eval-claude-code-with-vs-without-the-skill).
- [x] **`validate-data` skill**: checks shapes, missing values, scale and basic assumptions before any detector runs. The other skills build on it. Done; see [3.9](#39-validate-data-does-a-second-skill-help).
- [x] **Agent evaluation**: give Claude Code the same planted-anomaly tasks with and without the skills, and measure precision@m / AUC and the error rate of its answers. Done for anomaly-detection; see [3.8](#38-agent-eval-claude-code-with-vs-without-the-skill).
- [x] **`lit-survey` skill**: check that cited papers exist and match their title, year and first author, scored on a locked benchmark of real and fake citations. Done with Fellegi-Sunter scoring (37 / 37 fakes caught, 0 / 100 real papers flagged on TEST); see [3.10](#310-lit-survey-catching-fake-citations).

**Next (as time allows, otherwise summer 2027)**
- [x] **PyTorch autoencoder detector**: compare against SVD and the baseline in both modes. The open question from 3.2 was whether a nonlinear model closes the gap on independent anomalies: it does not (it stays below norm), and on shared anomalies it inverts; see [3.7](#37-autoencoder).
- [ ] **`fastica` skill**: FastICA from scratch for separating mixed sources, using the same validate-data skill.
- [ ] **Realistic synthetic data**: synthetic Ethiopian mobile-money transactions with planted fraud patterns and a distribution drift scenario, to test the detectors on data that looks like a real use case.
- [ ] More seeds, a Tracy–Widom margin on the MP edge, and more anomaly types (scaled rows, clusters, drift).
- [ ] A CI workflow that runs the tests on every push (none yet).

## References

- V. A. Marchenko and L. A. Pastur, "Distribution of eigenvalues for some sets of random matrices," *Mathematics of the USSR-Sbornik*, 1967.
- J. Baik, G. Ben Arous and S. Péché, "Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices," *Annals of Probability*, 2005.
- F. Benaych-Georges and R. R. Nadakuditi, "The singular values and vectors of low rank perturbations of large rectangular random matrices," *Journal of Multivariate Analysis*, 2012.
- S. Han, X. Hu, H. Huang, M. Jiang and Y. Zhao, "ADBench: Anomaly detection benchmark," *NeurIPS Datasets and Benchmarks Track*, 2022.
- X.-T. Yuan and T. Zhang, "Truncated power method for sparse eigenvalue problems," *Journal of Machine Learning Research*, 14:899–925, 2013.
