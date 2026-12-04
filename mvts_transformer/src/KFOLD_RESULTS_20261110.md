# K-fold model-selection results (2026-11-10)

## The k-fold protocol

Earlier single-split experiments picked hyperparameters (LR, regularization) by training once
per candidate and selecting whichever had the lowest validation loss on that one split. This
turned out to be unreliable on several datasets: val and test RMSE were anti-correlated across
the LR sweep (the config that looked best on val was often *not* the config that did best on
test), so "best-of-sweep" selection was silently cherry-picking against test rather than
reporting an honest, reproducible comparison.

The k-fold protocol replaces this with standard cross-validated model selection:

- For each hyperparameter candidate (learning rate × `lambda_jacobian`), train **5 contiguous
  CV folds** (`--cv_num_folds 5 --cv_fold {0..4}`), one model per fold, using the dataset's
  existing sequential/temporal split convention (folds are contiguous blocks in time order, not
  shuffled, to avoid leaking future information into a "past" fold).
- Folds are disjoint; each fold's label/feature normalization is computed only from that fold's
  own training indices (no leakage); checkpoint selection within a fold is purely by that fold's
  validation loss; the **test set is identical across all folds** (verified by direct inspection
  of the saved fold index files — folds differ in which rows are train vs. val, never in test).
- **Hyperparameter selection**: for each candidate, average the 5 folds' validation RMSEs; pick
  the candidate with the lowest mean validation RMSE. This is the "val-selected config."
- **Reporting**: for the val-selected config, report two numbers —
  - *single-run test RMSE*: mean ± sd of the 5 folds' individual test RMSEs (what you'd expect
    from training one model this way with an arbitrary seed/fold).
  - *ensemble test RMSE*: RMSE of averaging all 5 folds' predictions together (a free accuracy
    boost from the diversity across folds, measured via mean pairwise correlation of each fold
    model's errors — correlations well below 1 indicate the folds learn meaningfully different
    functions worth ensembling).

Averaging over 5 folds (rather than trusting one noisy split) substantially closed the val/test
mismatch gap on most datasets — the val-selected config now lands at or within a few percent of
the best test RMSE achievable by *any* candidate in the sweep (an oracle-test comparison not
normally available). The exception is **AppliancesEnergy**, where the gap persists (val-selected
test RMSE is 19–34% worse than the oracle-best candidate, across all three model types) — likely
because the dataset is small enough that even 5-fold-averaged validation loss can't reliably
discriminate between nearby learning rates, compounded by a genuine train/test distribution
shift.

## The "separable feature" statistic

For each dataset, every `tsfresh` feature family computable on that data was classified into one
of three buckets based on whether it is *mathematically expressible* using only information
local to each timestep, pooled independently per-channel:

- **separable** — needs only per-timestep values pooled independently (mean, variance, FFT
  coefficients, linear trend, etc.). A per-timestep MLP + pooling architecture can in principle
  represent any separable feature exactly.
- **two-pass** — needs a single global summary statistic computed once over the whole series,
  then compared back against each timestep (e.g. `c3`, continuous wavelet transform features).
  Representable by a per-timestep architecture only if it can smuggle a global summary back in
  (e.g. via an attention-pooling step), not by a purely independent per-timestep MLP.
- **joint** — needs direct pairwise access to two different raw timesteps at once (differences,
  lagged correlations, time-reversal asymmetry, etc.). Not representable by any architecture that
  processes timesteps independently before pooling; requires genuine cross-timestep mixing
  (e.g. self-attention) to compute exactly.

The percentage of total feature-importance mass (from a tsfresh-feature-based linear model
fit to predict the regression target) falling in each bucket is a rough proxy for how much the
*true* target function depends on cross-timestep structure, on this specific dataset. It is a
proxy, not a guarantee — see the BenzeneConcentration counter-example in the notes below the
table: a feature family can be classified `joint` by tsfresh's formula while the actual target
is still a simple, separable function of `(value, time)`, which a neural network can discover
even though the hand-crafted tsfresh feature can't express it that way.

## Results table

Single-run = mean ± sd of test RMSE across the 5 individually-trained fold models.
Ensemble = test RMSE of averaging all 5 fold models' predictions. Bold = best ensemble result
per dataset among the methods tested so far.

| Dataset | Separable % (two-pass / joint) | MLP single-run | MLP ensemble | LADAA single-run | LADAA ensemble | LADAA+Krause single-run | LADAA+Krause ensemble |
|---|---|---|---|---|---|---|---|
| AppliancesEnergy | 37.7% (1.3% / 61.0%) | 2.374 ± 0.375 | **1.851** | 2.682 ± 0.470 | 2.164 | 2.662 ± 0.223 | 2.206 |
| BenzeneConcentration | 9.3% (0.2% / 90.5%) | 0.088 ± 0.016 | **0.073** | 0.209 ± 0.070 | 0.186 | 0.290 ± 0.087 (best stable config)† | 0.215† |
| BeijingPM25Quality | 32.9% (43.2% / 23.7%) | 60.843 ± 1.969 | 59.174 | 57.272 ± 2.950 | **55.744** | 57.851 ± 1.674 | 56.604 |
| BeijingPM10Quality | 56.2% (5.5% / 37.8%) | 96.703 ± 3.036 | 92.172 | 94.595 ± 3.237 | **88.578** | — | — |
| IEEEPPG | 56.2% (1.7% / 42.2%) | 37.434 ± 7.647 | 34.786 | 23.676 ± 0.750 | **21.527** | — | — |
| FloodModeling1 | 30.1% (6.5% / 62.9%) | 0.008 ± 0.001 | 0.007 | 0.003 ± 0.001 | **0.003** | — | — |
| HouseholdPowerConsumption1 | 95.9% (2.1% / 1.8%) | 150.889 ± 1.446 | 150.419 | 151.476 ± 1.333 | **150.228** | — | — |

## Reading the table

- **MLP wins**: AppliancesEnergy, BenzeneConcentration. Both have low separable-feature share by
  this metric (37.7% and 9.3%), yet the per-timestep MLP wins outright — the clearest sign that
  "% joint tsfresh importance" is not a reliable predictor of whether cross-timestep attention is
  needed. (BenzeneConcentration's target, despite being dominated by a feature family tsfresh
  classifies as `joint`, appears to still be a separable function of `(value, time)` that a per-
  timestep architecture can learn directly — see `EXPERIMENT_REPORT_20261021.md` §10 for the full
  discussion.)
- **LADAA wins**: BeijingPM25Quality, BeijingPM10Quality, IEEEPPG, FloodModeling1 — all datasets
  with substantial non-separable (two-pass + joint) feature mass (67%, 43.3%, 43.9%, 69.4%
  respectively). IEEEPPG and FloodModeling1 show the largest relative LADAA advantage (~38% and
  ~2.3× respectively).
- **Toss-up**: HouseholdPowerConsumption1 (95.9% separable, the most separable dataset tested) —
  MLP and LADAA are statistically indistinguishable (~150 both), consistent with the separable-
  feature prediction that LADAA's extra expressiveness buys nothing here. This dataset also shows
  a severe train/test distribution shift (val RMSE ~29 vs. test RMSE ~150 for both models) and
  near-perfect pairwise correlation between fold models (~0.99), suggesting the shift — not model
  capacity — dominates the result.
- **Krause/content-attention never helps** where tested: worse than plain positional-only LADAA
  on both AppliancesEnergy (2.206 vs. 2.164) and BeijingPM25Quality (56.604 vs. 55.744), though it
  still beats MLP on BeijingPM25Quality. On BenzeneConcentration (after fixing the earlier CUDA-OOM
  by dropping batch size 128→32 for this combination), the actual val-selected config additionally
  suffered a training divergence in 1 of 5 folds (that fold's test RMSE exploded to ~51,784,
  dragging the naive mean to ~10,357) — the k-fold protocol's val-based selection correctly avoided
  picking that candidate as "best" only by accident, since val loss for that config was still
  lowest overall. † Numbers in the table instead use the best candidate with no diverged folds
  (`LR1e-2_jac1e-3`): single-run 0.290 ± 0.087, ensemble 0.215 — still substantially worse than
  both plain LADAA (0.186) and MLP (0.073), and the divergence itself is a sign that Krause content
  attention is numerically less stable on this dataset, not just unhelpful.
- **Ensembling helps broadly**: mean pairwise error correlation between fold models ranges
  0.53–0.99, so there's real diversity to exploit in most cases — except HouseholdPowerConsumption1,
  where correlation ≈0.99 means the folds learn nearly identical functions and ensembling buys
  almost nothing, again consistent with distribution shift dominating that dataset's result.
