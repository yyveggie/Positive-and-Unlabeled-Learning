# Statistical analysis plan for the revised empirical study

This plan was fixed before running the hierarchical reanalysis added in the
revision.  It does not claim prospective registration: the experiments and the
original cell-level Friedman/Wilcoxon analyses already existed.  Its purpose is
to separate the revised primary analysis from post-hoc interpretation.

## Primary endpoint and estimand

- The single primary endpoint for the twelve-method benchmark is test balanced
  accuracy after PU-only hyperparameter selection.
- The primary estimand is the equally weighted mean across the five tabular
  datasets, with label frequencies and seeds averaged within each dataset.
- The dataset is the highest independent sampling unit.  Label frequency and
  seed are repeated factors within dataset, and all method comparisons remain
  paired on the same resampled dataset--frequency--seed blocks.
- MNIST, F1, AUC/AP, calibration, rare-class, representation, and native-PU
  results are secondary or diagnostic analyses.

## Primary inference

1. Use a three-level paired hierarchical bootstrap with 10,000 replicates:
   resample datasets, then label frequencies within each sampled dataset, then
   seeds within each sampled dataset--frequency branch.  Report raw balanced-
   accuracy differences and percentile 95% confidence intervals.
2. Test all 66 pairwise method contrasts as one primary family.  Obtain a
   two-sided exact sign-flip p-value from the five dataset-level paired effects
   and control the family-wise error rate with Holm's procedure at 0.05.  This
   deliberately conservative test has only 32 sign assignments; the observed
   leader is a descriptive reference, not a preselected control.
3. Fit a linear mixed-effects sensitivity model to the selected runs, with
   method and label frequency as fixed effects, dataset as a random intercept,
   and a dataset-by-method variance component.  Compare the full model to a
   model without the method term by a maximum-likelihood likelihood-ratio test.
   A fuller covariance specification with dataset-by-frequency and
   dataset-by-seed components was attempted first, but its Hessian was not
   positive definite; the reproducible output records that convergence-driven
   simplification.  Because there are only five datasets, the bootstrap
   intervals carry the main inferential weight.

## Mechanism sensitivity model

On the factorial calibration experiment, fit balanced accuracy with fixed
effects for method, label frequency, labeling mechanism, and the
method-by-mechanism interaction.  Include a dataset random intercept plus
dataset-by-method and dataset-by-mechanism variance components.  Report nested
likelihood-ratio tests for the three-degree-of-freedom mechanism term and the
interaction as secondary sensitivity analyses.  The same convergence-driven
simplification from the initially attempted maximal covariance model applies.

## Model-selection-criterion reanalysis

Replace cell-level Wilcoxon tests by paired hierarchical bootstrap contrasts.
The five PU-computable criteria are each compared with Lee--Liu on test F1;
datasets, label frequencies, and seeds are resampled hierarchically while the
six methods remain paired.  Apply Holm correction across these five contrasts.
The estimated-prior versus true-prior contrasts form a separate two-comparison
secondary family and are Holm corrected.

## Robustness summaries and interpretation

- Compute average ranks only after first averaging frequencies and seeds within
  each dataset (five rank blocks), and report each method's worst-dataset mean.
- Retain the old 100-block Friedman/Nemenyi result only as a clearly labeled
  descriptive sensitivity analysis; it cannot establish independent evidence.
- A stable champion may be claimed only if its adjusted pairwise contrasts
  separate it from every competitor.  Otherwise report the set of methods not
  distinguishable from the observed leader and emphasize rank instability.
- Confidence intervals are estimation targets.  A non-significant adjusted
  contrast is not interpreted as proof of equivalence.

## Prospective native-PU extension (2026-08-15)

This secondary plan was fixed after data-construction and pipeline smoke tests,
but before the five-seed temporal runs. It is not prospectively registered and
does not alter the paper's primary twelve-method endpoint above.

- Cohorts are fixed historical risk sets: reviewed human Swiss-Prot proteins
  (2024_01 baseline, 2025_01 validation, 2026_02 test) and Debian bullseye
  source packages (2023-01-01 baseline, annual tracker boundaries thereafter).
  No supervised label is hidden. A zero test label means no confirmation by the
  horizon, not a verified negative.
- Debian presence is re-established from the matching annual bullseye
  `Sources` snapshot at every boundary. Packages absent at a boundary are
  censored, while a qualifying tracker assignment remains known thereafter and
  cannot later re-enter the unlabeled controls.
- Average precision is the primary temporal endpoint within each cohort because
  test confirmation rates are below one percent. AUROC, recall and enrichment
  at the top 1% and 5% are secondary. Thresholded and calibration metrics are
  excluded because the design supplies neither true negatives nor a deployable
  threshold.
- Every prior-dependent method receives the same baseline BBE estimate. No
  retrospective event rate is treated as the latent class prior. Four
  configurations per method are selected by the prior-free Lee--Liu criterion
  on the next-boundary P/U split; test events are never used for selection.
- Five seeds vary stochastic optimization only. Cohort dates and members stay
  fixed. Within each cohort, a paired hierarchical bootstrap resamples entities
  and seeds with identical draws for all methods. The observed AP leader is
  compared with the other eight methods as one Holm-adjusted family.
- The two cohorts are not a random sample of application domains. Results are
  interpreted separately by cohort; no population-level cross-domain winner or
  universal native-PU ranking is claimed.

Post-run audit note: the 2025--2026 Debian interval and its frozen cohort scores
were reserved before fitting and were not used for model selection. After the
two main test results were available, the same paired bootstrap and a separate
eight-contrast Holm family were applied to that interval to quantify temporal
robustness. Those audit intervals and contrasts are exploratory and do not
change the main-window analysis.

## Expanded deployable benchmark (fixed 2026-12-08, before any run)

This addendum was written after the earlier results and the Phase 2 theory
(manuscript Section 4.4) were known, but before any run of the expanded
design. It answers four review points: five datasets, a four-configuration
budget, a table that mixes true-prior and estimated-prior methods, and an
exact test that could not reach significance. It replaces the five-dataset
table as the primary comparison; the earlier table is kept as a secondary
result.

### Datasets (21)

Inclusion rule: every binary task of the original study, plus every dataset
used by a PU benchmark that the survey cites (Kiryo et al. 2017; Bekker et
al. 2019; Chen et al. 2020, VPU; Ivanov 2020, DEDPUL, and Garg et al. 2021,
BBE; Wang et al. 2026), if it is openly downloadable, has at least 500 rows,
and needs no new feature extractor. A source's binarization is used where it
states one.

| Dataset | Source of task | Positive class | Features |
|---|---|---|---|
| breast, spambase, mushroom, adult, bank | original study | as before | as before |
| mnist | Kiryo 2017 | even digits | raw pixels |
| cifar10 | Kiryo 2017; Chen 2020 | airplane, automobile, ship, truck | frozen CLIP ViT-B/32 (existing cifar_clip.npz) |
| news20 | Kiryo 2017 | alt., comp., misc., rec. | frozen MiniLM (existing news_minilm.npz) |
| covertype | Bekker 2019 | Lodgepole Pine | raw |
| segment | Bekker 2019 | sky, grass, foliage | raw |
| splice | Bekker 2019 | EI or IE junction | one-hot |
| pageblocks | Chen 2020; Ivanov 2020; Garg 2021 | non-text (classes 2-5) | raw |
| grid | Chen 2020 | stable | raw, `stab` dropped (it determines the label) |
| avila | Chen 2020 | class A | raw (VPU snapshot, train and test pooled) |
| fmnist | Chen 2020 | trouser, coat, sneaker | raw pixels |
| landsat | Ivanov 2020; Garg 2021 | class above the median (4, 5, 7) | raw |
| shuttle | Ivanov 2020; Garg 2021 | classes 2-7 | raw |
| wine | Ivanov 2020; Garg 2021 | red (vs white) | raw |
| concrete | Ivanov 2020; Garg 2021 | strength above the mean | raw |
| usps | Wang 2026 | digits 4, 5, 7, 8, 9 | raw pixels |
| letter | Wang 2026 | B C H I J K L O R S V W Z | raw |

Excluded before running: epsilon (size), STL-10 and ImageNette (raw images that
would need a new encoder), Bekker's hospital-readmission Diabetes (custom
preprocessing), Boston Housing (removed from scikit-learn over an ethically
problematic feature). Multiclass datasets with no binarization in these
sources (for example Waveform) were not considered.

### Protocol

Unchanged from the shared tabular protocol: at most 8000 rows (MNIST now
follows the same cap), stratified 60/20/20 split, train standardization,
SCAR labeling with c_nom in {0.1, 0.3, 0.5, 0.7}, five seeds, validation P/U
draw with seed+1000, last fifth of labeled positives held out for Elkan--Noto.
BBE is fitted once per cell on the training P/U data; every BBE method uses
that estimate.

### Methods and information tiers

Deployable family (primary, K = 12): U-as-negative, weighted CE, Elkan--Noto,
balanced P-vs-U with the sigmoid loss (prior-free; Menon et al. 2015,
Charoenphakdee et al. 2019), BBE->uPU, BBE->nnPU, BBE->ImbPU, BBE->CVIR,
BBE->DC-PU, VPU (official), HolisticPU (official), BBE->Dist-PU (official).

Oracle references (true prior, never ranked with the deployable family):
uPU, nnPU, ImbPU, CVIR, DC-PU, Dist-PU (official).

### Budget: 24 configurations for every method

Each method's earlier four-point grid crossed with two widths and three
training lengths.

- Self-implemented: lr {1e-2, 1e-3} x wd {0, 1e-4} x hidden {32, 128} x
  checkpoint epoch {10, 25, 50} (Adam, constant step size, so a checkpoint
  equals a shorter run).
- VPU: (lr, lambda) from its four-point grid x width {150, 600} (default 300)
  x epoch budget {10, 25, 50}; within a budget VPU keeps its own best epoch by
  validation variational loss, as released.
- Dist-PU: (warm_lr, co_mixup) grid x hidden {32, 128} x (warm, PU) epochs
  {(12, 12), (30, 30), (60, 60)}; separate runs because its cosine schedules
  depend on length.
- HolisticPU: (lr, warm_epochs) grid x width multiplier {0.5, 2} of the
  released 16-18-20-24 network x fine-tuning epochs {6, 15, 30} (constant-rate
  SGD, so a snapshot equals a shorter run).

### Selection and endpoints

Primary selection: Lee--Liu on the validation P/U split (no labels). Recorded
for sensitivity only: PU-AUC, validation nnPU risk and estimated F1 with the
cell's BBE prior. Primary endpoint: test balanced accuracy, averaged over
c_nom and seeds within each dataset; the dataset is the unit of inference.
Secondary: AUC, average precision, F1, ECE.

### Primary inference (deployable family)

1. Friedman test across the 21 datasets with the Iman--Davenport F
   correction.
2. All 66 pairwise contrasts by two-sided exact Wilcoxon signed-rank tests on
   the dataset-level means, Holm-corrected at 0.05 (Benavoli et al. 2016,
   rather than mean-rank post hoc tests). The critical-difference diagram
   plots average ranks and joins methods that this procedure does not
   separate; the Nemenyi critical difference is printed for reference only.
3. Estimation: paired hierarchical bootstrap (datasets, then c_nom, then
   seeds; 10,000 replicates) for each method's difference from the observed
   leader.
4. "Best" is claimed only for a method separated from every other one.
   "Performs alike" is claimed only after an equivalence test (below).

### Equivalence tests

Two one-sided paired t tests (TOST) on the 21 dataset-level differences,
margin 0.01 balanced accuracy, each side at 0.05 (equivalently the 90%
interval inside +-0.01). Pre-specified family, Holm-corrected:

- E1 balanced P-vs-U (sigmoid) vs BBE->ImbPU;
- E2 BBE->ImbPU vs ImbPU given the true prior (prior invariance);
- E3 balanced P-vs-U (sigmoid) vs ImbPU given the true prior.

Any other "alike" statement in the paper must pass the same test and is
reported with its interval.

### Theory predictions (secondary confirmatory)

From the cost-ratio identity, for uPU and nnPU the supplied prior helps
balanced accuracy when it lies closer to 1/2 than the true prior does.

- T1 (main benchmark): across datasets, the BBE-minus-true-prior difference
  in balanced accuracy increases with d = |alpha* - 1/2| - |alpha_hat - 1/2|
  (dataset means). One-sided Spearman test for uPU and for nnPU, Holm over
  the two. The same difference in AUC is reported descriptively.
- T2 (prior-misspecification track, below): supplying 1.5 alpha* moves the
  prior toward 1/2 exactly when alpha* < 0.4, so the balanced-accuracy change
  from 1.0 to 1.5 alpha* decreases with alpha*. One-sided Spearman test across
  the 21 datasets for uPU and nnPU, Holm over the two. At 0.5 alpha* the
  supplied prior always moves away from 1/2: predicted loss on every dataset
  (reported as a count).
- T3: ImbPU's change at 0.5 and 0.75 alpha* lies within +-0.01 (TOST, Holm
  over the two). The non-negativity check can fire at 1.25 and 1.5 alpha*,
  so those are descriptive.

### Prior-misspecification track (Track B)

The earlier design extended to the 21 datasets: c_nom = 0.5, five seeds,
factors {0.5, 0.75, 1.0, 1.25, 1.5}, methods uPU, nnPU, ImbPU, CVIR, DC-PU,
the four-point grid (lr x wd, hidden 64, 50 epochs) and Lee--Liu selection.

### Missing runs

A failed run is logged and kept out of selection. Dataset means use the
cells available; a method missing a whole dataset drops that dataset from
the Friedman test, and the number of complete datasets is reported.
