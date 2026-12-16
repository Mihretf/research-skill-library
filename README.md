# research-skills

**When can you find a hidden anomaly in high-dimensional data, and when is it mathematically impossible?**

This repo plants anomalies in synthetic high-dimensional data, tries to find them with a random-matrix detector (SVD + Marchenko–Pastur) and a simple baseline, and checks the results against the theoretical detection threshold. It is the first part of a planned library of Claude Code *skills* for research data work (anomaly detection, data validation, ICA). The plan is to test each skill by measuring whether an AI agent does better with it than without it.

## Key findings

1. **The SVD detector switches from failing to working where theory predicts.** With n = 1000 samples, d = 500 features and 20 planted anomalies, random-matrix theory says the anomaly direction becomes visible once strength > 5.95. Up to strength 5.0 the detector is at chance (AUC ≈ 0.49–0.51). By 7.0 it reaches AUC 0.98, and from 8.5 it catches every anomaly.
2. **Does the transition sharpen with more data? In progress (rerunning with fixed estimator).** The n = 1000 vs n = 4000 comparison was first run with the old, biased noise estimator (see 3.4) and is being rerun.
3. **Which detector wins depends on whether the anomalies share a pattern.** When all anomalies point in the same direction, SVD wins from strength 7 to 11, and a plain row-length baseline does better below 7. When each anomaly points in its own random direction, the baseline wins by far: it reaches AUC 0.99 by strength 10, while SVD needs about 25–27. That matches the threshold theory gives for a single anomaly (26.6).
4. **A small estimator bug cost about one unit of strength.** Estimating the noise level with the wrong median constant shifted the whole detection curve to the right. After the fix, the detector that estimates the noise matches one that is given the true noise level, apart from seed-to-seed variation.
5. **A group-similarity detector finds shared anomalies below the SVD threshold.** Searching for the tightest group of 20 rows that point the same way (the truncated power method) catches 67% of anomalies at strength 5.5 and 93% at 6.0, where SVD catches 4% and 19%. Its 50% point is about 1.4 units of strength earlier than SVD's. The MP/BBP threshold limits methods that look at eigenvalues; a method that uses the fact that only a few rows are involved isn't bound by it. It needs a rough guess of the group size, which SVD does not: a guess within about 2× of the truth keeps most of the advantage (85–88% at strength 6.0 for m = 10 or 40, against 93% with the true 20), and a guess 4× off loses most of it.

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

Step 3 is the **truncated power method** for sparse PCA (Yuan & Zhang, 2013): the power iteration behind SVD, forced to keep only m rows at each step. Unlike SVD and the norm baseline, it needs a group size m. In 3.5 it gets the true number of anomalies; 3.6 tests what happens when the guess is wrong.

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

The detector is at chance up to 5.0 and starts to move right around the predicted 5.95: precision is 0.19 at 6.0. The jump from 0.19 to 0.77 between 6.0 and 7.0 is the phase transition. It is spread over about 1.5 units of strength rather than being a sharp step, which is expected at finite n (see 3.2).

Source: `results/sweep_svd.csv`.

### 3.2 Finite-size effect: n = 1000 vs n = 4000

**In progress (rerunning with fixed estimator).**

This section compares n = 1000 and n = 4000 with the same shape ratio (d/n = 0.5) and the same 2% anomaly rate, so the predicted threshold is 5.95 for both. Random matrix theory says the sharp threshold is a large-n limit, so the larger run should give a steeper curve around 5.95.

The first version of this comparison was run with the old noise estimator (section 3.4), which shifted both curves to the right, so its numbers are not reported here. `src/scripts/finite_size.py` reruns it with the fixed estimator and will save `results/finite_size.csv` and `figures/transition_n1000_n4000.png`.

### 3.3 Does it matter whether anomalies share a pattern?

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

### 3.4 Estimated vs true noise level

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

### 3.5 Below the SVD threshold: group similarity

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
- **It is given an advantage here.** It is told m = 20, the true number of anomalies. Section 3.6 shows that most of the advantage survives a guess within about 2×.
- **Below 4.5 it is worse than chance by AUC** (0.44 at 3.5 and 4.0). With no real group to find, it locks onto the tightest group of normal rows, and the real anomalies then score slightly below average.
- **SVD numbers match 3.1 exactly**, since the seeds and detector are the same.

Source: `results/sweep_group.csv`.

### 3.6 What if the group size is guessed wrong?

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

## 4. Findings

1. **Theory predicts the failure point.** The SVD + MP detector does not degrade gradually. It goes from chance to near-perfect within about 1.5 units of strength, starting close to the BBP prediction of 5.95.
2. **More data should sharpen the transition.** In progress (rerunning with fixed estimator); see 3.2.
3. **Structure decides the winner.** Shared-direction anomalies favour SVD in the middle range; independent anomalies favour the plain norm baseline by a wide margin. SVD's threshold for independent anomalies (about 25–27) matches the single-anomaly prediction (26.6).
4. **The detector usually knows when it sees nothing, but not always.** When k = 0 it returns all-zero scores instead of a confident wrong answer, which matters if an agent or a pipeline acts on its output. But on pure noise (strength 0) one of the five seeds still finds k = 1: the largest noise eigenvalue happens to land just past the edge. So the edge is not a guarantee against false alarms.
5. **Small estimator details matter.** One wrong constant in the noise estimate cost about one unit of strength.
6. **The spectral threshold is not the limit for every method.** A group-similarity search (truncated power method) finds shared-direction anomalies about 1.4 units of strength below where SVD does. It needs the group size within about 2×, not exactly.

## 5. Limitations

- **Synthetic data only.** Gaussian noise with independent features and σ² = 1. Real data has correlated features, heavy tails and unknown noise levels.
- **One kind of anomaly.** Anomalies are additive shifts along a direction. Other types (scaled rows, swapped features, clusters, gradual drift) are not tested yet.
- **Few seeds.** 3–5 seeds per point. The transition region (6.0–7.0) has visible seed-to-seed variation, for example the 0.34 vs 0.22 gap in 3.4.
- **False alarms on pure noise.** The detector uses the asymptotic Marchenko–Pastur edge with no safety margin, so at finite n the largest noise eigenvalue sometimes crosses it (1 seed in 5 at strength 0). A margin based on the Tracy–Widom distribution would control this.
- **Three detectors.** No autoencoder, Isolation Forest or robust-PCA comparison yet.
- **The group detector needs a rough m and is slow at scale.** A guess 4× off loses most of its advantage (3.6). It also builds n × n tables (about n³ work per iteration), which is fine at n = 1000 but not at n = 100,000.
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
python src/scripts/finite_size.py           # -> results/finite_size.csv, figures/transition_n1000_n4000.png (about 20–30 minutes)
python src/scripts/compare_noise_fix.py     # -> figures/noise_fix_n1000.png (about 1.5 minutes)

# sweeps
python src/scripts/sweep.py                 # -> results/sweep_svd.csv, figures/sweep_svd.png
python src/scripts/sweep.py --true-sigma    # -> results/sweep_svd_true_sigma.csv, figures/sweep_svd_true_sigma.png
python src/scripts/plot_true_vs_est.py      # -> figures/sweep_true_vs_est.png (reads the two CSVs above)
python src/scripts/sweep_modes.py           # -> results/sweep_modes.csv, figures/sweep_modes.png (about 1.5 minutes)
python src/scripts/sweep_group.py           # -> results/sweep_group.csv, figures/sweep_group.png (about 1 minute)
python src/scripts/sweep_m_guess.py         # -> results/sweep_m_guess.csv (about 1 minute)
```

`pyproject.toml` has no dependency list, so `pip install -e .` on its own won't install numpy and the rest: run `requirements.txt` first. `torch` is only there for the planned autoencoder detector, which isn't written yet. If you want to skip the large download for now, install the other packages by hand.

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

19 tests, all passing (`pytest -q`). They cover:

- **Data generator (9):** output shapes; the number of anomalies; the same seed gives the same data and different seeds give different data; only anomaly rows move as strength changes; in independent mode every anomaly moves exactly `strength` and normal rows don't move; too many anomalies, a negative strength and an unknown mode raise errors.
- **SVD detector (3):** on pure noise it finds k = 0; at strength 10 it finds exactly one direction and at least 18 of its top 20 rows are real anomalies; scores have one entry per row and are never negative.
- **Group detector (2):** one score per row and a quality between −1 and 1; at strength 6.0 (where SVD catches about 19%) at least 18 of its top 20 rows are real anomalies.
- **Evaluation (5):** a perfect ranking gives precision 1 and AUC 1; a reversed ranking gives precision 0 and AUC 0; a small hand-worked example matches; labels with no anomalies raise an error; and a strength-0 sanity check. With strength 0 the labels still mark 20 "anomalies", but the data is pure noise, so the detector must score at chance (AUC 0.5). If it scored higher, the experiment would be leaking the answer key.

## 8. Repository layout

```
research-skills/
├── src/
│   ├── research_skills/
│   │   ├── synth.py            # make_data: Gaussian noise + planted anomalies (shared / independent)
│   │   ├── svd_detect.py       # svd_scores, mp_median: SVD + Marchenko–Pastur edge detector
│   │   ├── norm_detect.py      # norm_scores: row-length baseline
│   │   ├── group_detect.py     # group_scores: group similarity (truncated power method)
│   │   ├── evaluate.py         # precision@m and ROC AUC
│   │   └── ae_detect.py, ica.py, metrics.py, validate.py   # empty placeholders (roadmap)
│   └── scripts/
│       ├── plot_synth.py, plot_spectrum.py, plot_transition.py
│       ├── finite_size.py, compare_noise_fix.py, plot_true_vs_est.py
│       ├── sweep.py, sweep_modes.py, sweep_group.py, sweep_m_guess.py
│       └── make_csv.py, run_eval.py   # agent eval: with vs without the skill
├── tests/                      # test_synth, test_svd_detect, test_group_detect, test_evaluate (+ empty test_ae_detect, test_validate)
├── .claude/skills/anomaly-detection/   # first Claude Code skill: SKILL.md + detect.py (SVD + norm on any CSV)
├── skills/                     # anomaly-detect, validate-data, fastica: SKILL.md placeholders (roadmap)
├── results/                    # CSV outputs of the sweeps
├── figures/                    # PNGs used in this README
├── requirements.txt
└── pyproject.toml
```

## 9. Roadmap (planned, not done yet)

The experiments above are the foundation. The aim is a small, stacked library of **Claude Code skills** for research data work, each one measured rather than assumed to help.

**Before the end of December 2026**
- [ ] **`anomaly-detection` skill**: wrap the SVD + MP detector and the norm baseline as a `SKILL.md`, with guidance on when each one applies (shared vs independent structure, what k = 0 means).
- [ ] **`validate-data` skill**: checks shapes, missing values, scale and basic assumptions before any detector runs. The other skills build on it.
- [ ] **Agent evaluation**: give Claude Code the same planted-anomaly tasks with and without the skills, and measure precision@m / AUC and the error rate of its answers.

**Next (as time allows, otherwise summer 2027)**
- [ ] **PyTorch autoencoder detector**: compare against SVD and the baseline in both modes. The open question from 3.3 is whether a nonlinear model closes the gap on independent anomalies.
- [ ] **`fastica` skill**: FastICA from scratch for separating mixed sources, using the same validate-data skill.
- [ ] **Realistic synthetic data**: synthetic Ethiopian mobile-money transactions with planted fraud patterns and a distribution drift scenario, to test the detectors on data that looks like a real use case.
- [ ] More seeds, a Tracy–Widom margin on the MP edge, and more anomaly types (scaled rows, clusters, drift).
- [ ] A CI workflow (`.github/workflows/tests.yml` is currently empty).

## References

- V. A. Marchenko and L. A. Pastur, "Distribution of eigenvalues for some sets of random matrices," *Mathematics of the USSR-Sbornik*, 1967.
- J. Baik, G. Ben Arous and S. Péché, "Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices," *Annals of Probability*, 2005.
- F. Benaych-Georges and R. R. Nadakuditi, "The singular values and vectors of low rank perturbations of large rectangular random matrices," *Journal of Multivariate Analysis*, 2012.
- X.-T. Yuan and T. Zhang, "Truncated power method for sparse eigenvalue problems," *Journal of Machine Learning Research*, 14:899–925, 2013.
