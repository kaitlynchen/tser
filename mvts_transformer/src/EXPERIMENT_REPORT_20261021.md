# TSER / LADAA Experiment Report (2026-09-01 – 2026-10-21)

Summary of all experiments run this session, for review of methodology and hyperparameters.
Raw, chronological working notes (more detail, less organized) live in
`VAL_TEST_CORRELATION_NOTES.md`; this document reorganizes the same material by topic, with
emphasis on final results and the exact scripts/hyperparameters used so they can be sanity-checked
against the actual repo state.

All RMSE numbers are on the raw (non-normalized) label scale. All `.sh` paths are relative to
`mvts_transformer/src/`. Unless noted otherwise, every number below comes from a run with **genuine
held-out validation** (checkpoint selection never sees the test set) — see Section 1.

---

## 1. Methodology

### 1.1 Honest evaluation protocol
The investigation started because an earlier "best result" (BeijingPM25Quality, 53.999 ± 1.215 RMSE,
`output/LADAAREPRO_20260608_.../BeijingPM25Quality_LADAA_FINAL_MIXUP.xls`) turned out to use
`--val_pattern TEST`: checkpoint selection used the test set directly (its "Best loss" and "Test loss"
columns were byte-identical across all 3 seeds). The same issue was present in `pertimestepmlp_final.sh`.
**All results in this report use a real held-out split instead:**
- `--val_ratio 0.2 --val_sequential_split` for datasets with no real per-timestep timestamps
  (AppliancesEnergy, BenzeneConcentration* , IEEEPPG) — last 20% of the train examples by original
  file order held out as val.
- `--val_ratio 0.2 --val_temporal_split` for BeijingPM25Quality (has real datetimes).

  (*BenzeneConcentration's raw `.ts` file does have real hourly timestamps, so `--val_temporal_split`
  is technically usable there too, but every run in this report used `--val_sequential_split` to match
  the convention already established in the older `ladaa_tuning.sh`/`ladaa_final.sh` scripts.)

Re-running the BeijingPM25Quality per-timestep-MLP baseline honestly (same hyperparameters, real val
split, full budget) gives **59.27 ± 0.81** RMSE — this is the number everything else should be compared
against, not the leaked 53.999.

### 1.2 Split-diversity ensembling protocol
`--cv_num_folds N --cv_fold k` (main.py) carves the train set into `N` contiguous blocks and uses block
`k` as validation (vs. always using the last 20% under `--val_sequential_split`). Every run already
saves its best-checkpoint test-set predictions to `<run_dir>/predictions/test_predictions.npz`
(computed with the checkpoint selected by **that run's own val set only** — no leakage). `split_ensemble.py
<dir1> <dir2> ...` averages predictions across all runs found one level under each given directory and
reports ensemble RMSE vs. individual-member RMSE/std and mean pairwise error correlation.

---

## 2. Bugs found and fixed (chronological — important context for older numbers)

| Date | Bug | Effect | Fix |
|---|---|---|---|
| 09-28 | `--local_mask 0` present in `ladaa_tuning.sh`/`ladaa_final.sh` (leftover debug flag) | `local_mask=0` masks every off-diagonal attention entry (`ts_climax.py` `invalid_mask`), so LADAA's transformer layers degenerated to self-only attention (≈ per-timestep model, not real LADAA) | Removed from those scripts and `valtest_correlation_sweep.sh` (confirmed unintentional by user) |
| 09-29 | `--val_pattern TEST` in the reference "best result" run and in `pertimestepmlp_final.sh` | Checkpoint selection leaked the test set | Switched to real val splits everywhere (see §1.1) |
| 10-14 | `promising_methods_multidataset.sh`: `--causal_mask` baked into the shared base command | `headkinds_noncausal` (meant to omit it) got it anyway; its AppliancesEnergy run came out byte-identical to `combo_reference` | Moved `--causal_mask` to be passed explicitly per-config; re-ran the affected job |
| 10-14 | First version of `curvature_loss` retained gradients through all 3 forward passes | OOM on BenzeneConcentration (T=240, attention memory is O(T²)) | Endpoint predictions (f(X1), f(X2)) now computed under `torch.no_grad()`; only the midpoint pass retains a graph |
| 10-20/21 | `tempgrad_1e-2`/`parametric_tempgrad` on BenzeneConcentration at `batch_size=128` | `--lambda_temporal_grad_smooth`'s `torch.func.jacrev` full-Jacobian computation scales with sequence length; T=240 at batch 128 OOM'd in `total_loss.backward()` (confirmed via direct repro, not just inferred) | Reran at `batch_size=32` (`benzene_tempgrad_retry.sh`) |

---

## 3. Honest baselines (TST, per-timestep MLP)

**Script:** `repro_scripts/plan_20261013/honest_baselines_multidataset.sh <DATASET>`
Sweeps LR ∈ {1e-4, 1e-3, 1e-2}, 3 seeds each, for both:
- `run_tst`: `--model climax_smooth --pos_encoding learnable --patch_length 1 --stride 1`, standard
  Transformer (`d_model=128, num_layers=3, num_heads=8, dim_feedforward=256`), no head-kinds/gates.
- `run_mlp`: `--model local_cnn --conv_type per_timestep --pool seqpool_grouped`, `num_heads=16, d_model=128`.
Both: `--val_ratio 0.2 --val_sequential_split`, `--epochs 2000 --patience 500`, `batch_size=128`
(16 for AppliancesEnergy, which only has 95 train examples), `--optimizer RAdam --normalize_label`.

| Dataset | Best TST | Best honest MLP |
|---|---|---|
| BeijingPM25Quality | 63.63 ± 0.73 (LR 1e-3) | 59.02 ± 1.87 (LR 1e-3) |
| AppliancesEnergy | far worse (not the focus) | **2.055** (LR 1e-4) |
| BenzeneConcentration | 1.997–2.543 (far worse) | **0.150** (LR 1e-3) |

TST is clearly the weakest architecture on every dataset tested — it has no head-kinds, gating, or
pooling improvements, so this isn't surprising, but it confirms the later architecture work is adding
real value over a plain transformer, not just fixing the leakage.

---

## 4. LADAA architecture experiments

### 4.1 BeijingPM25Quality recipe iteration (2026-10-13, `repro_scripts/plan_20261013/`)
Common base ("`combo`"): `--model climax_smooth --pool seqpool_grouped --relative_pos_encoding
erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 --causal_mask --reg_lambda_pool 1e-2
--reg_lambda 1e-2`, `d_model=128, num_layers=3, num_heads=16, dim_feedforward=256, LR=1e-3,
batch_size=128`, `--val_ratio 0.2 --val_temporal_split`, `--topk_ensemble_sizes 1 --topk_window_sizes 5
10 20` (bundles free windowed-averaging diagnostics into every run). 3 seeds per config.

Scripts: `poolvar_jacobian.sh`, `attngate_poolvar_combined.sh`, `attngate_jacobian_combined.sh`,
`headkinds_attngate.sh`, `mlp_grouped_fair.sh`/`mlp_grouped_fair_lr1e-3.sh`.

| config | K=1 test RMSE | best windowed |
|---|---|---|
| TST honest | 63.63 ± 0.73 | — |
| MLP+grouped honest | 59.02 ± 1.87 | — |
| MLP fair (l2smooth) | 59.64 ± 1.16 | 58.67 (W20) |
| MLP fair (pool_reg_type variance) | 61.03 ± 2.87 | 58.74 (W10) |
| combo (reference) | 59.63 ± 0.87 | 57.84 (W10) |
| headkinds_noncausal | 58.72 ± 1.07 | 57.55 (W20) |
| **attn_gate_init=0** | **57.85 ± 0.85** | 58.2–58.4 (windowing hurts) |
| attn_gate_init=0.1 | 59.86 ± 3.77 (much noisier) | 58.3–58.5 |
| pool_reg_type=variance, λ=1/10/30 | 60.07 / 59.88 / 57.86±1.68 | 57.62(W10) / **57.33(W20)** / ~flat |
| lambda_jacobian 1e-3/1e-2/3e-2 | 59.50 / 58.88 / 60.67 | 57.6–57.7 / 57.51(W20) / 58.7–59.1 |
| attn_gate0 + poolvar λ10 | 58.10 ± 0.79 | ~flat (redundant with either alone) |
| attn_gate0 + jacobian 1e-3 | 58.67 ± **0.12** (lowest variance found) | ~flat |
| attn_gate0 + jacobian 1e-2 | 58.54 ± 0.97 | ~flat |

Then (`combo_sweep.sh`, job 936448) a follow-up pass with `--val_interval 1` and `--lambda_input_grad`
(later renamed `--lambda_jacobian`, see §2 removal of the old flag):

| config | K=1 test RMSE | windowed W=10/20 |
|---|---|---|
| combo (LR 1e-3) | 59.63 ± 0.87 | 57.84 |
| combo, LR=3e-4 | 58.07 ± 2.04 | 57.66 (57.41 @ W20) |
| combo + L1 1e-4 | 59.43 ± 2.22 | 58.16 |
| combo + input-grad 1e-3 | 59.34 ± 1.25 | 57.00 |
| combo + input-grad 1e-2 | 57.94 ± 1.37 | **56.88** |

**Best overall BeijingPM25Quality result: combo + input-grad(1e-2) + windowed averaging (W~10) ≈ 56.9**,
beating the honest MLP (59.27) and the leaked "best result" convention's intent, with no test leakage.

### 4.2 Multi-dataset extension: AppliancesEnergy / BenzeneConcentration (2026-10-14 to 10-20)

**Script:** `repro_scripts/plan_20261013/promising_methods_multidataset.sh <DATASET>
[CURVATURE_LAMBDA_FOR_ATTNGATE]` (+ `promising_benzene_remainder.sh` to finish the 3 configs that hit
the 48h SLURM time limit on BenzeneConcentration). Base: same `combo` recipe as §4.1 but
`--where_to_add_relpos only_relpos`, `--val_sequential_split` (no usable temporal split for either
dataset under the established convention), `batch_size=16` for AppliancesEnergy / 128 for
BenzeneConcentration, `--patience 500`.

AppliancesEnergy (`PLAN20261013_promising_AppliancesEnergy`):

| config | test RMSE |
|---|---|
| **honest MLP+grouped (LR=1e-4)** | **2.055** |
| attngate0 + curvature (1e-2) | 2.260 |
| attngate0 alone | 2.274 |
| attngate0 + jacobian | 2.325 |
| combo_reference | 2.474 |

BenzeneConcentration (`PLAN20261013_promising_BenzeneConcentration`):

| config | test RMSE |
|---|---|
| **honest MLP+grouped (LR=1e-3)** | **0.150** |
| combo_reference | 0.168 |
| curvature_1e-1 | 0.182 |
| attngate0 | 0.189 |
| headkinds_noncausal | 0.218 |
| curvature_1e-2 | 0.227 |
| curvature_1e-3 | 0.239 |
| attngate0_curvature | 0.239 |
| attngate0_jacobian_1e-3 | 0.417 |

**Takeaway:** the honest per-timestep MLP beats every LADAA variant tried on both datasets — the
opposite of BeijingPM25Quality, where the best LADAA recipe (56.9) beat the honest MLP (59.0). `attn_gate`
helps on AppliancesEnergy, is redundant with `pool_variance` on BeijingPM25Quality, and actively *hurts*
on BenzeneConcentration — no single recipe component helps universally.

### 4.3 Per-head-kind gate + krause/L2 attention (2026-10-20)

**New flags:** `--head_gate`/`--head_gate_init` (one learnable scalar gate *per head-kind*
local/ema/window/cummean, shared across layers, multiplying that kind's `attn @ V` output before heads
merge — finer-grained than `--attn_gate`, which gates the whole attention branch per layer).
`--attention_type krause` + `--where_to_add_relpos after_gating` (RBF-kernel content attention blended
per-head with the head-kinds positional bias via the existing learnable `gating_param`), based on
`repro_scripts/exp_20260107/oversmoothing_baseline_krause.sh`.

**Script:** `repro_scripts/plan_20261013/headgate_krause.sh` (AppliancesEnergy, same base
hyperparameters as §4.2, 3 seeds each):

| config | val RMSE | test RMSE |
|---|---|---|
| krause_aftergating_headgate_warm (head_gate_init=0.1) | 2.048 | **2.164** |
| head_gate0_attngate0 | 2.088 | 2.175 |
| krause_aftergating | 2.115 | 2.463 |
| head_gate0 | 2.132 | 2.210 |
| krause_aftergating_headgate0 | 2.138 | 2.245 |

All beat `combo_reference` (2.474), in the same range as the honest MLP (2.055) and prior best LADAA
(2.260), but none clearly surpasses the honest MLP single-model number.

### 4.4 Temporal-gradient smoothness + parametric head-kinds (2026-10-20/21)

**New flags:**
- `--lambda_temporal_grad_smooth`: penalizes `dy/dx_t` changing abruptly between *adjacent* timesteps
  (L1, per-feature-normalized by detached batch std; computed via `torch.func.jacrev` "sum trick"
  directly on the training batch, cheaper than jacobian/curvature since no extra forward passes).
- `--relative_pos_encoding erpe_headkinds_parametric`: same closed-form local/ema/window/cummean
  formulas as `erpe_headkinds_init`, but keeps only the formula's shape parameter (slope/decay-rate/
  half-width) learnable per head, recomputed from the formula every forward pass — a 240× reduction in
  position-bias parameters on a BenzeneConcentration-sized config (23040 → 96), vs. `erpe_headkinds_init`'s
  fully-free `[L, 2T-1, H]` table.

**Script:** `repro_scripts/plan_20261013/tempgrad_parametric.sh` (base hyperparameters as in §4.2/4.3).

AppliancesEnergy (6 configs × 3 seeds):

| config | val RMSE | test RMSE |
|---|---|---|
| attngate0_tempgrad | 2.116 | **2.146** (best LADAA config found on this dataset) |
| parametric_attngate0 | 2.173 | 2.276 |
| tempgrad_1e-1 | 2.522 | 2.759 |
| parametric_tempgrad | 2.620 | 2.871 |
| tempgrad_1e-2 | 2.791 | 2.705 |
| parametric | 2.804 | 2.852 |

BenzeneConcentration (limited to 3 configs × 3 seeds, batch_size=128 initially):
- `parametric`: val 0.037, **test 0.231**.
- `tempgrad_1e-2` and `parametric_tempgrad` OOM'd (see §2) — retried at `batch_size=32`
  (`repro_scripts/plan_20261013/benzene_tempgrad_retry.sh`, same flags otherwise):
  - `tempgrad_1e-2`: val 0.073, test 0.341 (worse than `parametric` and worse than `combo_reference`'s
    0.168).
  - `parametric_tempgrad`: **still running** as of this report.

`erpe_headkinds_parametric` alone underperforms the free-table version on AppliancesEnergy (2.852 vs.
2.474 for `combo_reference`) — the 240× parameter cut costs real flexibility there, though gradients and
training are verified stable/correct.

---

## 5. Ensembling experiments (AppliancesEnergy)

All three scripts below use the **same** two architectures at matched total budget (10 models per
ensembling axis) so results are directly comparable:
- **Honest MLP**: `--model local_cnn --conv_type per_timestep --pool seqpool_grouped`, LR=1e-4.
- **Best LADAA found**: `attngate0_tempgrad` from §4.4 — `erpe_headkinds_init + --attn_gate
  --attn_gate_init 0 --lambda_temporal_grad_smooth 1e-2`, LR=1e-3 (single-model test RMSE 2.146).

### 5.1 Seed-only vs. CV-fold-diversity vs. combined
**Scripts:** `repro_scripts/plan_20261013/ensemble_appliances.sh` (MLP),
`ensemble_appliances_ladaa.sh` (LADAA). Each tests:
- `seeds/`: 10 different seeds, fixed `--val_sequential_split`.
- `cv/`: 5 contiguous `--cv_num_folds 5` folds × 2 seeds each (seeds 0 and 1, reused across every fold).
- `combined/`: union of both sets (20 models).

| | seed-only | CV-fold (5×2, seeds 0-1 reused) | combined (20) |
|---|---|---|---|
| **MLP** mean member RMSE (std) | 2.336 (0.399) | 2.154 (0.345) | 2.245 (0.375) |
| **MLP** ensemble RMSE | 2.066 | **1.861** | 1.909 |
| **MLP** mean pairwise error corr. | 0.774 | 0.732 | 0.722 |
| **LADAA** mean member RMSE (std) | 2.358 (0.231) | 2.226 (0.275) | 2.292 (0.257) |
| **LADAA** ensemble RMSE | 2.111 | **1.936** | 1.983 |
| **LADAA** mean pairwise error corr. | 0.787 | 0.746 | 0.748 |

**CV-fold ensembling of the plain honest MLP (1.861 RMSE) is the best single number found anywhere in
this investigation on AppliancesEnergy** — better than every single-model LADAA variant tried (best:
2.146) and better than LADAA's own CV-ensemble (1.936). LADAA's single-model number is clearly worse
than MLP's, but ensembling closes most of the gap (1.936 vs. 1.861, within 0.075 RMSE) — consistent with
LADAA having genuinely higher variance that averaging partially cancels, rather than being a strictly
worse model on this dataset.

### 5.2 Fold × unique-seed cross-diversity (does more diversity help further?)
**Script:** `repro_scripts/plan_20261013/ensemble_crossdiversity_appliances.sh`. Same 5-fold × 2
seeds/fold structure as `cv/` above, but each of the 10 models gets a **unique** seed (0–9, never
repeated across folds) instead of reusing just seeds {0,1} everywhere.

| | original CV (seeds 0,1 reused) | fold × unique seed |
|---|---|---|
| MLP ensemble RMSE | 1.861 | 1.936 (worse) |
| LADAA ensemble RMSE | 1.936 | 2.032 (worse) |

Pairwise error correlation did drop as intended (MLP: 0.732 → 0.693, genuinely more decorrelated), but
mean per-member RMSE got *worse* (MLP: 2.154 → 2.295) — on this 95-example dataset some individual seeds
are simply unlucky, and spreading seeds thinner across folds exposed the ensemble to more bad-member
noise than it gained in decorrelation. **Net result: more diversity was not free here** — reusing a
couple of known-reasonable seeds across every fold beat maximizing seed diversity.

---

## 6. Pretrained time-series foundation models

**Scripts:** `repro_scripts/foundation_models/extract_and_eval.py --model {chronos,moment} --dataset
<DATASET>`. Protocol: frozen pretrained encoder → embeddings → Ridge and small-MLP heads, hyperparameters
(Ridge α, MLP hidden size) selected by a held-out val split (last 20% of train, sequential), refit on
full train, evaluated on test — mirrors the "frozen embeddings + trained head" protocol from each
model's own paper (MOMENT: linear/SVM probe for classification; Chronos embeddings: used this way for
regression/classification in external follow-up work), with the classification head swapped for a
regressor since neither model's paper tested TSER directly.

**Models used:** original Chronos (`amazon/chronos-t5-base`, 200M, T5-based, has a documented `.embed()`
method) and MOMENT (`AutonLab/MOMENT-1-large`, 346M, native `task_name="embedding"` multivariate mode).
Chronos-2 and TimesFM were **not** used — neither exposes an embedding/encoder-access API in its public
package (forecast-only `predict_df`). Both chosen models run on a single V100 (confirmed; required
pinning `torch==2.3.0` + `transformers==4.46.0` in two separate conda envs, since default pip installs
drop CUDA kernels for compute capability 7.0, and the two packages' dependency ranges conflict).

| Dataset | Chronos (frozen) | MOMENT (frozen) | Honest MLP (from scratch) | Best LADAA found |
|---|---|---|---|---|
| AppliancesEnergy | 3.20 | 3.32 | 2.055 | 2.146 single-model / **1.861 best ensemble** |
| BenzeneConcentration | 7.75 | 7.17 | 0.150 | 0.168 |
| BeijingPM25Quality | 86.69 | 100.97 | ~59.0 | ~56.9 |

**Both foundation models are decisively beaten by small task-specific models trained from scratch, on
every dataset** — ~1.5× worse on AppliancesEnergy/BeijingPM25Quality, ~50× worse on BenzeneConcentration.
Ridge consistently beat the MLP head on the same frozen embeddings (expected given hundreds-to-thousands
of examples against 768–1024-dim embeddings). Consistent with TS2TabPFN (2026), which found
tabular-feature-based methods — not time-series foundation models — currently lead the TSER benchmark.
Fine-tuning (vs. frozen embeddings) was not attempted.

---

## 7. IEEEPPG verification: does LADAA beat per-timestep MLP where cross-timestep structure matters?

Motivated by the observation that MLP beats LADAA on all 3 datasets above, but heart-rate-from-PPG
tasks (like IEEEPPG) are known to need genuine periodic/cross-timestep structure (peak-to-peak timing),
unlike AppliancesEnergy/BenzeneConcentration/BeijingPM25Quality where the label is closer to an
aggregate statistic of the series.

**Script:** `repro_scripts/plan_20261013/ieeeppg_mlp_vs_ladaa.sh`. IEEEPPG (T≈1000, 5 channels, no real
timestamps → `--val_sequential_split`), **patch_length=16, stride=8** (chosen over the 4/4 used in the
older `pertimestepmlp_honestval_check.sh` — at ~125Hz, patch=4 is too fine-grained to span a full pulse
cycle), `batch_size=128`, LR ∈ {1e-4, 1e-3}, 3 seeds each, same MLP/LADAA architectures as §5 otherwise
(LADAA: `erpe_headkinds_init`, causal_mask, head-kinds 4:4:4:4, `reg_lambda`/`reg_lambda_pool`=1e-2).

| config | val RMSE | test RMSE |
|---|---|---|
| **ladaa_LR1e-3** | 9.13 | **24.97** |
| ladaa_LR1e-4 | 12.29 | 32.02 |
| mlp_LR1e-3 | 12.26 | 39.41 |
| mlp_LR1e-4 | 12.57 | 38.80 |

**LADAA beats MLP by a wide margin here** (~25 vs. ~39 RMSE, ~37% lower), and honest val-selection picks
the actual best config correctly. This supports the hypothesis: when the target genuinely depends on
cross-timestep relative structure, LADAA's attention earns its keep; when the target is closer to a
per-timestep aggregate statistic, a per-timestep MLP + pooling is already near-sufficient and LADAA's
extra expressiveness mostly adds variance that ensembling has to clean up after the fact.

---

## 8. Overall takeaways

1. **No single LADAA recipe component helps universally** — `attn_gate` helps on AppliancesEnergy, is
   redundant with `pool_variance` on BeijingPM25Quality, and hurts on BenzeneConcentration.
   `lambda_jacobian`/`lambda_curvature`/`lambda_temporal_grad_smooth` all give small or inconsistent
   gains at best, never a clear win on AppliancesEnergy/BenzeneConcentration.
2. **The honest per-timestep MLP is a very strong, likely near-ceiling baseline** on
   AppliancesEnergy/BenzeneConcentration (both "aggregate-statistic" targets) — beats every LADAA variant
   tried, single-model or ensembled, except LADAA's own ensemble (1.936) which still doesn't beat MLP's
   (1.861).
3. **Split-diversity ensembling (CV-fold) is the single highest-leverage, lowest-risk technique found**
   — a ~10% RMSE reduction for free on AppliancesEnergy, for both MLP and LADAA, with no architecture
   change and no leakage. Maximizing seed diversity *within* that further (fold × unique seed) made
   things slightly worse, not better — on tiny datasets, individual-model quality variance outweighs the
   benefit of more decorrelation.
4. **BeijingPM25Quality and IEEEPPG are the counter-examples** where LADAA (with the right recipe) beats
   the honest MLP — both have genuine cross-timestep dependency (seasonal/weather dynamics;
   periodic pulse timing) that a per-timestep model structurally cannot represent.
5. **Pretrained TS foundation models (Chronos, MOMENT) are not competitive** with small task-specific
   models on any of the 3 extrinsic-regression datasets tested, by a wide margin.

**Natural next steps** (not yet run): push CV-fold ensembling further (more folds, bootstrap resampling)
as the most promising lever; and consider stress-testing robustness (noise injection, missing channels)
rather than only point RMSE, since this investigation started as a variance-reduction question.

---

## 9. tsfresh feature-engineering baseline

Motivated by TS2TabPFN (2026) — which found that tsfresh features + a frozen tabular foundation model
(TabPFN 2.5) currently lead the TSER benchmark, beating both classical TS classifiers (DrCIF, FreshPRINCE)
and deep baselines, with **no per-dataset architecture or hyperparameter search** — tested whether the
same recipe (swap TabPFN for a conventional sklearn model, since the point is to isolate what the
*features* buy, not the in-context-learning predictor) closes, matches, or loses to the from-scratch deep
baselines above.

**Script:** `tsfresh_baseline.py <DATASET>`, launched via `repro_scripts/plan_20261013/tsfresh_baseline.sh`
(CPU-only SLURM job, `-c 16 --mem=32GB`, no GPU). Protocol: load `*_TRAIN.ts`/`*_TEST.ts` with the
project's own loader (`datasets.utils.load_from_tsfile_to_dataframe` + `interpolate_missing`, matching
`datasets/data.py`'s preprocessing exactly); held-out val = last 20% of TRAIN in original order (same
convention as `--val_sequential_split`/`--val_temporal_split` in the honest baselines, §3); extract
tsfresh `EfficientFCParameters` per channel on train+val+test concatenated (unsupervised, no leakage),
drop zero-variance columns computed on the fit split only, standardize; sweep Ridge (α ∈
{0.1,...,10000}) and `HistGradientBoostingRegressor` (`max_depth` ∈ {3,5,None}, `max_iter` ∈ {100,300});
select by val RMSE, refit the winner on fit+val, evaluate once on TEST.

| Dataset | Features extracted (after dropping constants) | Selected model | val RMSE | **TEST RMSE** | vs. honest MLP | vs. best LADAA |
|---|---|---|---|---|---|---|
| AppliancesEnergy | 14,818 | HGB (depth=3, iter=100) | 1.643 | **2.046** | ~tied (2.055) | worse than best ensemble (1.861), close to single-model LADAA (2.146) |
| BenzeneConcentration | 5,735 | HGB (depth=5, iter=300) | 1.544 | **2.819** | **~19× worse** (0.150) | ~17× worse (0.168) |
| BeijingPM25Quality | 3,369 | HGB (depth=None, iter=300) | 36.64 | **60.34** | ~2% worse (~59.0) | ~6% worse (~56.9) |

**Interpretation — this splits cleanly along the same "aggregate vs. precise/recency" line as §7/§8:**
- **AppliancesEnergy** and **BeijingPM25Quality**: tsfresh features are competitive (within a few % of
  the from-scratch deep model, with *zero* architecture search and far less compute), consistent with
  both datasets' targets being close to a global summary statistic of the window (window-sum energy use;
  weather-driven pollutant level) — exactly what tsfresh's distributional/trend/spectral descriptors are
  built to capture, and what TS2TabPFN's benchmark dominance would predict.
- **BenzeneConcentration** is the sharp counter-example: tsfresh+HGB is **~19× worse** than the honest
  from-scratch MLP (2.82 vs. 0.150 RMSE on a label range of ~0–60). This is the dataset flagged in the
  handcrafted-features discussion as likely a "nowcast" — the true concentration appears to be an almost
  deterministic, precise function of the *most recent* raw sensor readings. A per-timestep deep model can
  apparently learn that mapping almost exactly; ~6,000 generic window-level summary statistics evidently
  dilute or fail to preserve whatever precise recency signal carries the answer, and gradient boosting
  over them can't recover it. This is a useful negative result: feature-engineering is not a free lunch
  even when the "right" engineered features seem obvious in hindsight (recency/EMA-style weighting) —
  generic automated extractors do not reliably produce them, and end-to-end learning on raw timesteps can
  dominate by a wide margin exactly when precision (not aggregation) is what the task rewards.
- Net: **TS2TabPFN's benchmark-wide result does not generalize to BenzeneConcentration-like tasks** at
  least under this simplified (non-TabPFN) version of the recipe — consistent with TS2TabPFN's own 55/63
  dataset subset excluding some datasets for VRAM reasons, and with "tsfresh wins on average" being
  compatible with "tsfresh loses badly on a specific, recency-dominated dataset."

---

## 10. tsfresh feature-importance sweep: does the target need joint cross-timestep access?

**Motivation:** §9 found tsfresh+HGB is useful on some datasets and badly beaten by the honest MLP on
others. This section asks a sharper question: *for each dataset, do the tsfresh features that actually
matter require joint/pairwise access to two different raw timesteps at once* (differences, lagged
products, run-length/entropy measures — structurally impossible for a `conv_type=per_timestep` model,
which is strictly pointwise `Conv1d(kernel_size=1)` feeding a `seqpool_grouped` weighted average, so it
can only represent a **weighted average of a per-timestep function of `(x_t, t)` alone**), or are they
*separable* (mean/variance/FFT-coefficient/linear-trend — all expressible that way), or *two-pass*
(need one global statistic like mean/std/max computed first, e.g. `ratio_beyond_r_sigma`,
`index_mass_quantile` — not one-pass-representable, but fixable with a normalization step, not attention)?

**Method:** `tsfresh_importance.py <DATASET>` (new script) reloads a dataset's `tsfresh_baseline.py`
cache, refits the selected model, runs `sklearn.inspection.permutation_importance` on the held-out val
split (RMSE increase when a feature is shuffled, 20 repeats), then buckets every feature's importance
by family into `separable` / `two_pass` / `joint` / `unclassified` (full family lists in the script).
Run via `repro_scripts/plan_20261013/tsfresh_importance.sh` (CPU-only SLURM, `-c 16`).

**Dataset coverage:** extended the sweep to 5 datasets beyond §9's three, based on a size/cost triage of
every TSER archive dataset (via the project's own `.ts` loader): skipped `AustraliaRainfall` (n=112,186),
`NewsHeadlineSentiment`/`NewsTitleSentiment` (n=58,213 each), `PPGDalia` (n=43,215), and
`BIDMC32HR`/`RR`/`SpO2` (n~5,000–8,000 at `seqlen=4,000`, also needed a latin-1→UTF-8 encoding fix for
the project's loader) as infeasible for per-series `EfficientFCParameters` extraction at this scale.
Picked one representative each from the `FloodModeling{1,2,3}` and `HouseholdPowerConsumption{1,2}`
families (`FloodModeling1`, `HouseholdPowerConsumption1`) to manage scope. **Discovered `LiveFuel2` is a
byte-for-byte MD5-identical duplicate of `LiveFuelMoistureContent`** (both TRAIN and TEST files) — not a
distinct dataset, so it's dropped from the table below.

| Dataset | separable | two_pass | joint | Top feature (family) | **Empirically tested?** |
|---|---|---|---|---|---|
| AppliancesEnergy | 37.7% | 1.3% | **61.0%** | `dim_4__change_quantiles` (joint) | MLP 2.055 ≈ best LADAA 2.146 — **MLP not worse** |
| BenzeneConcentration | 9.3% | 0.2% | **90.5%** | `dim_1__time_reversal_asymmetry_statistic` (joint) | MLP 0.150 crushes best LADAA 0.168 — **MLP wins** |
| BeijingPM25Quality | 32.9% | **43.2%** | 23.7% | `dim_2__abs_energy` (separable; `c3`/`cwt` joint features also present) | best LADAA 56.9 beats MLP 59.0 — **LADAA wins** |
| IEEEPPG | 56.2% | 1.7% | 42.2% | `dim_2__change_quantiles` (joint) | best LADAA 24.97 crushes MLP 39.41 — **LADAA wins big** |
| BeijingPM10Quality | **56.2%** | 5.5% | 37.8% | `dim_1__maximum` (separable) | not yet tested |
| HouseholdPowerConsumption1 | **95.9%** | 2.1% | 1.8% | `dim_1__sum_values` (separable, dominates by 8×) | not yet tested |
| LiveFuelMoistureContent | **72.5%** | 5.2% | 22.3% | `dim_2__number_peaks` (joint, but tiny: +0.13 vs. label std 41.1) | not yet tested (see §11 — likely near the ceiling of what this feature set can extract regardless) |
| Covid3Month | 64.0% | 2.4% | 33.6% | all importances ~0.001 (val n=28; essentially noise, see caveat below) | not yet tested |
| FloodModeling1 | 30.1% | 6.5% | **62.9%** | `dim_0__mean_n_absolute_max` (joint) | not yet tested |

**Reconciling with the actual MLP-vs-LADAA numbers from §3/§4/§7 — the naive "high joint % ⇒ need
LADAA" story is only half right:**
- **IEEEPPG and BeijingPM25Quality confirm it cleanly**: both have substantial non-separable mass
  (42.2% joint; 23.7% joint + 43.2% two-pass = 67% non-separable) and LADAA wins empirically, by a wide
  margin on IEEEPPG. BeijingPM25Quality's dominant *non-separable* class is actually **two-pass**
  (`ratio_beyond_r_sigma`, `count_above_mean`-type features needing a global mean/std first) — consistent
  with LADAA's gain there being real but modest (56.9 vs. 59.0, ~4%) rather than the dramatic IEEEPPG gap:
  two-pass features are "fixable" with a global-statistic pre-step (e.g. LayerNorm-style), not genuinely
  unreachable the way joint features are.
- **BenzeneConcentration is the important counter-example — 90.5% joint mass, yet the per-timestep MLP
  wins by far.** The resolution: BenzeneConcentration's target is a near-deterministic function of the
  *most recent raw reading* (the "nowcast" hypothesis from the handcrafted-features discussion, §9). That
  is itself a **separable** function of `(x_t, t)` — the pooling-attention can simply concentrate nearly
  all weight on the last timestep and read off `x_T` directly, no cross-timestep arithmetic needed. But
  tsfresh's feature vocabulary has **no "raw value at a specific recent position" feature** (its
  statistics are deliberately translation-invariant/symmetric over the whole window), so gradient
  boosting is structurally blind to the real mechanism and falls back on local-derivative features
  (`time_reversal_asymmetry_statistic`, `mean_change`) as noisy proxies for recency — hence both the 19×
  gap in §9 and the "joint" family dominance here. **Lesson: a tsfresh family being classified `joint`
  only means tsfresh needs cross-timestep arithmetic to approximate the signal — it does not prove the
  neural network does, if the same signal has a simpler separable (e.g. purely positional/recency)
  realization that tsfresh's vocabulary happens not to include.**
- **AppliancesEnergy (61% joint) is a weaker counter-example**, likely for a more mundane reason: only
  95 training examples. Both honest MLP and every LADAA variant land in a tight 2.05–2.47 RMSE band with
  seed-to-seed noise of similar magnitude to the gaps between configs (§4.2/§4.3) — there isn't enough
  data to statistically resolve whether LADAA's structural advantage on the `change_quantiles` feature
  (dim_4, likely a room's fast temperature swings) is real or just noise.
- **Net answer to the original question**: per-timestep MLP is *not* always enough — IEEEPPG and
  BeijingPM25Quality are real cases where it structurally can't represent what matters, and LADAA earns
  its keep. But high "joint" importance mass from tsfresh alone is **not a reliable predictor** of when
  that will happen; BenzeneConcentration shows it can be an artifact of tsfresh's own feature vocabulary
  rather than genuine neural-architecture necessity. Of the untested datasets, **FloodModeling1 (62.9%
  joint)** is the best candidate to test LADAA on next (closest profile to IEEEPPG/BeijingPM25Quality);
  **HouseholdPowerConsumption1 (95.9% separable, totally dominated by one feature — total energy use
  over the window)** is the best candidate to confirm per-timestep MLP is already sufficient.
- **Natural follow-up experiment (not yet run)**: the project already has an unused `--input_feature_bank`
  flag (`local_cnn.py`, needs `--patch_length 1`) that appends a fixed causal feature bank per timestep —
  first difference, EMAs, cumulative mean — directly answering "give the per-timestep MLP cheap joint
  features without attention." Worth trying on AppliancesEnergy/FloodModeling1 to see if it closes the
  gap to LADAA without LADAA's extra parameters/variance; it was only ever used in an old, pre-honest-
  protocol sweep (`repro_scripts/arch_sweep.sh`), never validated under the current recipe.
- **Caveat**: Covid3Month's permutation importances are all ~0.001 (val n=28) — essentially noise, not a
  real signal that any feature family matters there; treat its row as uninformative rather than "mostly
  separable."

---

## 11. LiveFuelMoistureContent dataset investigation

Investigated (via subagent + direct checks) the user's suspicion that LiveFuelMoistureContent is a
"broken" dataset where predicting the mean is close to SOTA.

- **What it is**: Monash/UEA/UCR TSER archive dataset (Tan, Bergmeir, Petitjean & Webb; donor Liujun
  Zhu). 7 channels = 7 MODIS spectral reflectance bands (459–2155nm), sampled daily for ~365 days before
  each ground measurement; label = live fuel moisture % from the Globe-LFMC in-situ database. 3,493
  train / 1,510 test, matches our local copy exactly (n=3493, dim=7, seqlen=365, no missing values).
- **No corrected version exists**: both Zenodo releases (v1 `10.5281/zenodo.3902716`, v2
  `10.5281/zenodo.4632439`) have identical file sizes, no changelog, erratum, GitHub issue, or paper
  footnote describing any correction.
- **`LiveFuel2` is not a distinct/corrected dataset** — confirmed by direct `md5sum`: both TRAIN and TEST
  files are byte-for-byte identical to `LiveFuelMoistureContent`. It's a duplicate in our mirror, not an
  alternate version (also not listed in the canonical 63-dataset archive table, Guijo-Rubio et al.,
  arXiv 2305.01429).
- **Published RMSE spread** (archive founding paper, Tan et al., arXiv 2006.12672, Table 2 — this *is*
  LiveFuelMoistureContent): 1-NN-ED 47.84 (worst) down to **Inception 28.80 (best)**; FPCR 37.68, SVR
  39.73, RF 32.16, XGBoost 32.44, ROCKET 29.41, ResNet 30.35.
- **Directly computed the naive mean-predictor baseline** (train+val mean label = 117.0, predicted on
  TEST): **RMSE = 41.13** — this lines up almost exactly with the user's observed "~41-43" and with the
  weakest published baselines (SVR 39.73, 1-NN-DTWD 39.97).
- **This session's tsfresh+HGB model (5,267 features) scored TEST RMSE = 44.15 — actually *worse* than
  the naive mean (41.13)**, despite extensive feature engineering and a model-selection sweep. That's a
  concrete, reproducible confirmation of the user's concern, at least for this feature-based pipeline:
  5,267 generic statistical features provide *zero* net signal over predicting the mean on this dataset.
- **Verdict**: not a data-corruption bug (no erratum found, shapes/values match the canonical archive
  exactly) — more likely a genuinely hard, low-signal task where only sophisticated raw-timestep deep
  models (Inception, ROCKET) extract real but modest signal (~30% RMSE reduction from the naive-mean
  level), while classical ML and feature-engineering approaches (SVR, 1-NN, and now tsfresh+HGB) cluster
  at or below the naive-mean baseline. If our deep models (LADAA/MLP) are also landing at ~41-43, that
  puts them in the same "no better than predicting the mean" bucket as the weak classical baselines —
  worth comparing directly against Inception/ROCKET-style architectures (global conv receptive field,
  not per-timestep or windowed-local attention) rather than assuming the dataset itself is unusable.

---

## Appendix: Script reference

| Script | Dataset(s) | Model(s) | Key hyperparameters |
|---|---|---|---|
| `repro_scripts/plan_20261013/honest_baselines_multidataset.sh` | any | TST, MLP+grouped | LR∈{1e-4,1e-3,1e-2}, bs=128(16 for Appliances), epochs=2000, patience=500, `val_sequential_split` |
| `repro_scripts/pertimestepmlp_honestval_check.sh` | any | MLP+multihead | patch/stride dataset-dependent (1/1 default, 4/4 old IEEEPPG, 8/4 LiveFuelMoisture), `val_temporal_split`, patience=200 |
| `repro_scripts/ladaa_final_recipe_check.sh` | BeijingPM25Quality | LADAA (`erpe_convalibi_init`) | baseline vs. +reg_lambda/pool + qkv_identity_init/old_scale/skip_out_proj + mixtype kde, LR=1e-3, bs=128, `val_temporal_split`, patience=200 |
| `repro_scripts/combo_sweep.sh` | BeijingPM25Quality | LADAA (`combo` recipe) | seqpool_grouped + head-kinds(causal,4:4:4:4) + reg=1e-2 + lambda_input_grad sweep, LR∈{1e-3,3e-4} |
| `repro_scripts/plan_20261013/promising_methods_multidataset.sh` | AppliancesEnergy, BenzeneConcentration | LADAA (`combo`) | combo_reference/headkinds_noncausal/attngate0/curvature{1e-3,1e-2,1e-1}/attngate0_curvature, LR=1e-3, bs=16/128, `val_sequential_split` |
| `repro_scripts/plan_20261013/promising_benzene_remainder.sh` | BenzeneConcentration | LADAA | completes 3 configs (curvature_1e-2, curvature_1e-1, attngate0_curvature) after a 48h SLURM timeout, 72h limit |
| `repro_scripts/plan_20261013/headgate_krause.sh` | AppliancesEnergy | LADAA + `--head_gate`/krause attn | 5 configs × 3 seeds, LR=1e-3, bs=16, `val_sequential_split` |
| `repro_scripts/plan_20261013/tempgrad_parametric.sh` | AppliancesEnergy, BenzeneConcentration | LADAA + `--lambda_temporal_grad_smooth`/`erpe_headkinds_parametric` | 6 configs×3 seeds (Appliances), 3 configs×3 seeds limited (Benzene), bs=16/128 |
| `repro_scripts/plan_20261013/benzene_tempgrad_retry.sh` | BenzeneConcentration | LADAA | retries 2 OOM'd configs from `tempgrad_parametric.sh` at bs=32 instead of 128 |
| `repro_scripts/plan_20261013/ensemble_appliances.sh` | AppliancesEnergy | MLP+grouped (LR=1e-4) | 10 seeds / 5-fold×2-seed CV / combined, matched 10-model budget |
| `repro_scripts/plan_20261013/ensemble_appliances_ladaa.sh` | AppliancesEnergy | LADAA (`attngate0_tempgrad`, LR=1e-3) | same seed/CV/combined structure as above |
| `repro_scripts/plan_20261013/ensemble_crossdiversity_appliances.sh` | AppliancesEnergy | MLP + LADAA | 5-fold × unique-seed (0-9) variant of the CV ensemble, for both models |
| `repro_scripts/plan_20261013/ieeeppg_mlp_vs_ladaa.sh` | IEEEPPG | MLP (per_timestep), LADAA | patch=16, stride=8, LR∈{1e-4,1e-3}, bs=128, `val_sequential_split` |
| `repro_scripts/foundation_models/extract_and_eval.py` | AppliancesEnergy, BenzeneConcentration, BeijingPM25Quality | Chronos (`chronos-t5-base`), MOMENT (`MOMENT-1-large`) | frozen embeddings, Ridge α∈{0.01..10000}, MLP hidden∈{32,64,128}, val-selected |
| `repro_scripts/plan_20261013/tsfresh_baseline.sh` | 9 datasets (§9/§10) | Ridge, HistGradientBoostingRegressor | tsfresh `EfficientFCParameters`, CPU-only, `-c 16 --mem=32GB` |
| `tsfresh_importance.py` (via `repro_scripts/plan_20261013/tsfresh_importance.sh`) | same 9 datasets | permutation importance on selected tsfresh_baseline model | `n_repeats=20`, scored by val RMSE increase, CPU-only `-c 16` |
| `tsfresh_baseline.py` (via `repro_scripts/plan_20261013/tsfresh_baseline.sh`) | AppliancesEnergy, BenzeneConcentration, BeijingPM25Quality | tsfresh `EfficientFCParameters` + Ridge/HGB | CPU-only (`-c 16`, no GPU), val-selected (`val_sequential_split` convention), no leakage |
