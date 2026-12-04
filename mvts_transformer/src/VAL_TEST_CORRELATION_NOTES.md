# Notes: reducing result variance / val-test correlation investigation

Context for picking this up in a new session. Started 2026-09-01.

## Motivating goal
Results are noisy/hyperparameter-sensitive, making it hard to tell which methods
are actually better. Broader plan discussed (not all started yet):
- **SWA** (weight averaging / ensembling last checkpoints) — agreed to try, not implemented yet.
- **Multi-seed hyperparameter tuning** instead of tuning on a single seed — agreed
  compute budget concern; suggested approach: single-seed for broad search, multi-seed
  (2-3) only for top-k candidates before picking a final config.
- **Val/test correlation** — currently being investigated (this is the active thread,
  see below). Concern: since train/val and test come from different time
  intervals for some datasets, a naive random train/val split makes val look more
  similar to train than test does. `--val_temporal_split` was already added to
  address this but effectiveness is unverified.

## Key finding: no new logging needed to check val/test correlation
`main.py` already evaluates **and logs** both val and test metrics for *every*
run, including hyperparameter-tuning sweep runs — not just a final selected
config. See `main.py:684-714` (test eval) and `main.py:930-937`
(`utils.register_record` call passes `aggr_metrics_val` and `aggr_metrics_test`
together). Columns land in the run's `.xls` records file as `Best <metric>` (val,
from `utils/utils.py:310-344`) and `Test <metric>`.

**Implication:** any existing (or new) tuning-sweep `.xls` file already has, per
hyperparameter config, both the val metric and the test metric. We can compute
Spearman rank correlation between `Best Loss` and `Test Loss` across all configs
in a sweep directly — no new runs needed *if* a clean sweep `.xls` already exists.
User wasn't sure they have a clean one saved, hence: run a fresh small sweep.

## Plan (in progress)
1. **Write a correlation analysis script** (not yet written) that:
   - Loads a tuning `.xls` records file (via `xlrd`/`pandas`).
   - Pulls the val metric column (`Best Loss`, or whichever regression metric,
     e.g. `Best Mse` — check actual column names once a real `.xls` exists) and
     `Test Loss` column.
   - Computes Spearman correlation across all hyperparameter configs.
   - Produces a scatter plot (val metric vs. test metric) + prints the
     correlation coefficient.
   - Should support comparing multiple `.xls` files (e.g. random-split sweep vs.
     `--val_temporal_split` sweep vs. `--val_sequential_split` sweep) side by side,
     once more than one exists.
2. **Generate a tuning sweep to test on**: user suggested starting with
   `AppliancesEnergy` (small dataset, 95 train examples — fast to iterate).
   Relevant scripts: `repro_scripts/ladaa_tuning.sh` and
   `repro_scripts/pertimestepmlp_tuning.sh` (both take `<DATASET>` as `$1`).
   - **NOTE:** user manually edited `repro_scripts/ladaa_tuning.sh` to remove
     `--causal_mask` from the active (uncommented) run command — already reflected
     in the working tree, don't revert it.
   - Full `ladaa_tuning.sh` active grid is `GATE_INIT(3) x LR(3) x CONVIT_SLOPE(2)`
     = 18 runs, each `--epochs 2000 --patience 500`. Planned to **trim this down**
     (smaller grid and/or fewer epochs/patience) for a first fast proof-of-concept
     pass, since the goal here is just to validate the correlation-analysis method,
     not to produce a final research-quality sweep. Full sweep can follow once the
     method is validated.
   - `pertimestepmlp_tuning.sh` is a simpler/cheaper alternative model
     (`local_cnn`, per-timestep MLP) if `ladaa_tuning.sh`'s `climax_smooth`
     LADAA model is too slow to iterate on.

## Environment notes
- Dataset path: `/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/AppliancesEnergy/`
  (contains `AppliancesEnergy_TRAIN.ts`, `AppliancesEnergy_TEST.ts`,
  `AppliancesEnergy_OLDTR.ts`). Full TSER archive lives alongside it at
  `/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/`.
- Conda env `tser` has the right deps (torch 2.3.0, xlwt/xlrd/xlutils, scipy).
  Activate with:
  `source /home/fs01/jyf6/miniconda3/etc/profile.d/conda.sh && conda activate tser`
  (plain `conda activate` fails in a fresh shell without `conda init`).
- The session this was written in was **CPU-only** (login/build node,
  `torch.cuda.is_available()` → False). Cluster is Slurm-based (`sbatch`/`srun`
  available, partitions `full` and `regular` have idle GPU nodes). User was in the
  process of moving to an **interactive GPU job** for the next session so runs
  don't need to go through batch queueing.
- Repro scripts have SLURM `#SBATCH` boilerplate at the top requesting a V100 and
  72h walltime — massive overkill for this quick diagnostic; if running directly
  in an interactive job, just run the trimmed loop's `python main.py ...` /
  `python test_best.py ...` lines directly rather than via `sbatch`.

## Next steps when resuming
1. Confirm interactive GPU job is up (`python -c "import torch;
   print(torch.cuda.is_available())"` should be `True`).
2. Write the val/test correlation script (see plan above).
3. Trim `ladaa_tuning.sh` (or `pertimestepmlp_tuning.sh`) grid for a fast
   AppliancesEnergy pass, run it, generate a `.xls` with several hyperparameter
   configs' val+test metrics.
4. Run the correlation script on the resulting `.xls`; report Spearman r and the
   scatter plot.
5. Based on the result, decide which mitigation (from the earlier discussion) is
   worth pursuing: rolling-origin/blocked temporal CV for val, a purge/embargo gap
   at the train/val boundary, or checking whether the shift is structural
   (location/year) rather than purely temporal.

## Update 2026-09-28
- Prediction-averaging: `--topk_ensemble_sizes` (global top-K by val loss) and `--topk_window_sizes` (contiguous window around best epoch) in main.py; per-run JSONs in `<run>/predictions/`. Windowed selection did NOT beat global top-K (autocorrelated neighbours). K=100 hurt the best per-timestep-MLP config; LADAA gained ~6% RMSE for K in 3..200. Ensemble val loss rises with K even when test improves, so K cannot be chosen by val loss of the ensemble.
- Split-diversity ensembling: `--cv_num_folds/--cv_fold` (main.py), `split_ensemble.py`, `repro_scripts/split_ensemble_sweep.sh`. AppliancesEnergy (per-timestep MLP, 5 members): diverse-split ensemble RMSE 2.043 (members 2.203±0.216) vs seed-only ensemble 2.093 (members 2.267±0.118); member error correlation ~0.83 in both, i.e. most error is shared (bias/shift), not variance. BeijingPM25Quality job 927213 pending at time of writing.
- New architecture options (see RESEARCH_PLAN_20260928.md): `--pool seqpool_grouped`, `--pool_reg_type`, `--conv_type dcn` (+`--dcn_rank/--dcn_parallel`), `--input_feature_bank`, `--relative_pos_encoding erpe_headkinds_init --head_kinds ...`. Sweeps: `repro_scripts/arch_sweep.sh` (groups pool_multihead, pool_grouped, dcn_bank) and `headkinds_sweep.sh`; summarize with `summarize_arch.py output/ARCH_<DATASET>_<GROUP>`.
- Possible bug to confirm: `--local_mask 0` (in ladaa_tuning.sh / ladaa_final.sh) masks every off-diagonal entry, i.e. self-only attention in the transformer layers.

## Correction 2026-09-28 (confirmed bug, not intentional)
User confirmed `--local_mask 0` in `ladaa_tuning.sh`/`ladaa_final.sh` was leftover debugging cruft, not
intended: with `local_mask=0`, `ts_climax.py`'s `invalid_mask` (lines ~317-325) masks every off-diagonal
attention entry, so LADAA's transformer layers were reduced to self-only attention (~= local_cnn plus
pooling), not real LADAA. Removed from `ladaa_tuning.sh`, `ladaa_final.sh`, and my own
`valtest_correlation_sweep.sh` (which had copied it).
**Everything reported today under "LADAA"/`climax_smooth` (the val/test-correlation dry run on
AppliancesEnergy, and both top-K and windowed prediction-averaging experiments) was run with this bug**,
so those specific numbers describe masked-attention LADAA, not real LADAA -- the methodology/code is
still valid, but the experiments should be re-run before drawing conclusions about LADAA itself.
`headkinds_sweep.sh` (job 927250) was written without `--local_mask 0`, so it is unaffected.

## Reruns after the local_mask fix (2026-09-28, continued)
- **LADAA top-K/windowed recheck** (`repro_scripts/ladaa_topk_recheck.sh`, job 929502, real attention this
  time): top-K still helps but more modestly (RMSE 2.251 at K=1 -> ~2.19 plateau for K=5..200, ~3%, vs the
  ~6% claimed under the bug). Windowed selection **flips**: W=5 (11 epochs) gives RMSE 2.162, the best
  result of the whole run (better than every top-K value), but gets monotonically worse for W>=10 up to
  2.23 at W=200. So for real LADAA, a NARROW window beats global top-K; conclusion from the buggy run
  ("windowed is a dead end") does not hold once attention is real.
- **val/test correlation recheck** (`valtest_correlation_sweep.sh`, job 929506): first attempt appended to
  the same output `.xls` used by the Sep-1 (buggy) run, so results were mixed (12 rows = 6 old + 6 new) --
  filtered to the 6 Sep-28 rows before analysis (see load in this file's history / rerun cell). Result:
  sequential split Spearman 0.43 / Pearson 0.33 (best-val config ranked #1/6 on test); random split
  Spearman -0.43 / Pearson -0.56 (best-val config ranked #5/6 on test). Same qualitative finding as before
  the fix: random split has an inverted/harmful val-test relationship, sequential split does not -- so
  that core conclusion was NOT an artifact of the local_mask bug. n=6/split is still small.
- **Script gotcha found:** `valtest_correlation_sweep.sh` has no `#SBATCH`/conda-activate boilerplate
  (only ever run interactively before) -- under plain `sbatch` it lands on a default partition with no GPU
  and the base Python env (crashes on `import ipdb`). Fixed by adding the same boilerplate the other
  repro_scripts use. Also: when resubmitting a sweep to the SAME records `.xls` path, old runs' rows are
  not distinguishable except by Timestamp -- use a fresh OUTPUT_DIR/file per attempt, or filter by
  Timestamp before analysis, as done here.
- **BeijingPM25Quality, seqpool_grouped vs seqpool_multihead** (`arch_focused_sweep.sh pool`, job 929504,
  3 seeds): grouped test RMSE 61.34 +/- 0.77 vs baseline multihead 63.03 +/- 0.77 -- grouped wins clearly
  here (unlike the roughly-tied result on AppliancesEnergy), at ~4x fewer pooling parameters. Promising.
- BeijingPM25Quality headkinds (job 929505) still running at time of writing.
- **BeijingPM25Quality headkinds** (job 929505, 3 seeds): `local:4,ema:4,window:4,cummean:4` test RMSE
  59.66 +/- 2.08 vs `erpe_convalibi_init` baseline 61.25 +/- 1.28 -- better on test, but val loss was
  slightly worse (38.69 vs 37.97, so val-based selection would have picked the baseline) and test_sd is
  wide enough at n=3 that this isn't a confident win yet. Directionally consistent with the AppliancesEnergy
  result though (where head-kinds won on both val and test there).

## Reference-number reproductions (2026-09-29)
- Reproduced the user's BeijingPM25Quality LADAA "best result" exactly: 53.998937 mean RMSE, std 1.215,
  from `output/LADAAREPRO_20260608_.../BeijingPM25Quality_LADAA_FINAL_MIXUP.xls` -- but confirmed its
  "Best loss" == "Test loss" for all 3 seeds, i.e. it used `--val_pattern TEST`, so checkpoint selection
  saw the test set directly (indirect test leakage). Same issue found in `pertimestepmlp_final.sh`.
- Reran `pertimestepmlp_final.sh BeijingPM25Quality` (same leaky val_pattern=TEST convention): mean RMSE
  56.17 (54.55, 57.48, 56.48) -- matches the user's remembered 55-56.
- Ran the same per-timestep MLP hyperparameters with genuine held-out (temporal) validation at the same
  full budget (2000 epochs/patience 200): test RMSE 59.27 +/- 0.81 (`pertimestepmlp_honestval_check.sh`,
  output/pertimestepmlp_honestval/). This is the fair number to compare LADAA against.
  For reference, `hk_mixed_4_4_4_4` LADAA got 59.66 +/- 2.08 under honest val but only at the smaller
  300-epoch/patience-50 budget used in `arch_focused_sweep.sh` -- already close to this MLP number despite
  the budget disadvantage. `ladaa_final_recipe_check.sh` (job 932614, still running) will give an
  apples-to-apples LADAA number (baseline erpe_convalibi_init, the full "recipe" extras, and an ablation)
  at the SAME full budget and honest val, to test directly whether LADAA can match/beat 59.27.

- **`ladaa_final_recipe_check.sh` results so far** (BeijingPM25Quality, honest temporal val, full budget):
  baseline 62.737 +/- 2.313, recipe (all extras) 58.431 +/- 1.132 -- recipe clearly wins, beats the honest
  MLP number (59.27 +/- 0.81) too, and is correctly selected by val. Confirms a properly-regularized LADAA
  CAN match/beat per-timestep MLP without test leakage. Ablation configs (only_reg,
  only_qkv_oldscale_skipout, only_mixup) still running to identify which piece(s) matter.

## Combined architecture + checkpoint-averaging sweep (2026-09-30, job 936448, ongoing)
`repro_scripts/combo_sweep.sh`: only_reg + seqpool_grouped + head-kinds(4:4:4:4, causal) combined,
--val_interval 1, with --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 bundled in for free
(no extra training cost -- reuses the same cached predictions per run).
- `combo` (LR=1e-3, L1=0): K=1 test RMSE 59.63 +/- 0.87. Windowed ensemble (W=5/10/20, averaged
  across the 3 seeds' own diagnostics): ~57.8-57.9 RMSE -- BEATS the earlier best `recipe` result
  (58.43 +/- 1.13) from ladaa_final_recipe_check.sh. So checkpoint/prediction averaging stacks with
  the architecture changes, consistent with the earlier AppliancesEnergy windowed-ensemble finding
  (narrow window beats raw best-epoch).
- Still running: combo_lr3e-4, combo_l1_1e-4, combo_inputgrad_lo (lambda_input_grad 1e-3),
  combo_inputgrad_hi (lambda_input_grad 1e-2) -- one-at-a-time ablation from `combo`.

## Combined sweep, final results (job 936448 complete)
| config | K=1 test RMSE | windowed W=10 |
|---|---|---|
| combo | 59.63 +/- 0.87 | 57.84 |
| combo_lr3e-4 | 58.07 +/- 2.04 | 57.66 (57.41 @ W=20) |
| combo_l1_1e-4 | 59.43 +/- 2.22 | 58.16 |
| combo_inputgrad_lo (1e-3) | 59.34 +/- 1.25 | 57.00 |
| combo_inputgrad_hi (1e-2) | 57.94 +/- 1.37 | **56.88** |

Best result of the whole investigation: combo_inputgrad_hi + windowed averaging (W~10) ~= 56.9 RMSE,
beating recipe (58.43), the honest MLP baseline (59.27), and plain combo (57.84 windowed). L1 (1e-4)
is the only variant that doesn't help (worse than plain combo on the windowed metric). Lower LR (3e-4)
gives a modest mean win but roughly doubles variance -- a real cost given this whole investigation's
goal. Emerging recipe: seqpool_grouped + head-kinds(4:4:4:4,causal) + reg_lambda/reg_lambda_pool(1e-2)
+ lambda_input_grad(1e-2) + windowed checkpoint/prediction averaging (W~10).
Next candidate step (not yet run): combine combo_inputgrad_hi's regularization with the lr3e-4 finding,
and/or test whether lambda_input_grad continues to help at even higher values.

## Implementation: per-head hard causal masking + lambda_jacobian consolidation (2026-10-13)
- **Per-head causal mask for head-kinds** (`models/ts_climax.py`): `erpe_headkinds_init` now records
  `self.head_kind_list` (per-head kind), and `__init__` builds `self.per_head_invalid_mask` ([H,T,T],
  hard non-learnable, literal -inf like the existing global `self.invalid_mask`): `ema`/`cummean` heads
  get `generate_square_subsequent_mask` (true causal), `local`/`window` heads get all-zero (bidirectional).
  Applied in `forward()` alongside the existing global `invalid_mask`, so `--causal_mask` still works
  (now redundantly restricts local/window too, additive) but is no longer REQUIRED for head-kinds to make
  sense -- `--head_kinds ... ` with no `--causal_mask` now gives genuinely bidirectional local/window
  heads and genuinely causal ema/cummean heads. Verified directly (attention-weight future-mass = 0 for
  ema/cummean, nonzero for local/window; composes correctly with --causal_mask; zero effect on
  non-headkinds configs, where `per_head_invalid_mask` stays None) and via a full main.py smoke run.
- **Consolidated on `lambda_jacobian`, removed `lambda_input_grad` entirely** (flag, running.py branch,
  main.py plotting/tracking, all now-dead tuple-unpacking fields). `jacobian_loss` (`ts_climax.py`) was
  already strictly better: reuses `utils.generate_mixup_data` (C-Mixup -- label-proximity-weighted
  pairing when `--mixtype kde`, convex `lambda~Beta(mix_alpha,mix_alpha)` interpolation) instead of
  `lambda_input_grad`'s ad hoc uniform-random pairing + alpha in [-0.5,1.5] (extrapolation, ignored
  `--mixtype`); and computes the gradient in `eval()` mode (frozen BatchNorm stats, no dropout), which
  the "sum-trick" per-example gradient needs to be valid when BatchNorm is present (train-mode BatchNorm
  mixes batch statistics across examples, contaminating `lambda_input_grad`'s isolation). Also deleted
  dead `random_vals`/`X_min`/`X_max` code in `jacobian_loss` (computed, never used).
  Updated 3 pre-existing scripts that used `--lambda_input_grad` to use `--lambda_jacobian` instead:
  `ladaa_tuning_input_grad.sh`, `exp_20260107/oversmoothing_baseline.sh`,
  `exp_20260107/oversmoothing_baseline_krause.sh`.
- Going forward: use `--lambda_jacobian` (not `--lambda_input_grad`, now removed) in all new sweeps.

## Plan 2026-10-13 results (all complete; BeijingPM25Quality, honest temporal val, no leakage)
Scripts in `repro_scripts/plan_20261013/`. "combo" baseline for comparison: seqpool_grouped +
head-kinds(causal, 4:4:4:4) + reg_lambda/reg_lambda_pool=1e-2, LR=1e-3 -- K=1 59.63+/-0.87, windowed
(W=10) 57.84 (from the 2026-09-30 combo_sweep.sh).

| config | K=1 test RMSE | best windowed |
|---|---|---|
| TST honest (best: LR=1e-3) | 63.63 +/- 0.73 | -- |
| MLP+grouped honest (best: LR=1e-3) | 59.02 +/- 1.87 | -- |
| MLP fair, LR=1e-3, l2smooth | 59.64 +/- 1.16 | 58.67 (W20) |
| MLP fair, LR=1e-3, variance | 61.03 +/- 2.87 | 58.74 (W10) |
| combo (reference) | 59.63 +/- 0.87 | 57.84 (W10) |
| headkinds_noncausal (no --causal_mask) | 58.72 +/- 1.07 | 57.55 (W20) |
| **attngate_init0** | **57.85 +/- 0.85** | 58.2-58.4 (windowing HURTS) |
| attngate_init0.1 | 59.86 +/- 3.77 (much noisier) | 58.3-58.5 |
| poolvar lam1 / lam10 / lam30 (--pool_reg_type variance) | 60.07 / 59.88 / 57.86+/-1.68 | 57.62(W10) / **57.33(W20)** / ~flat |
| jacobian 1e-3 / 1e-2 / 3e-2 | 59.50 / 58.88 / 60.67 | 57.6-57.7 / 57.51(W20) / 58.7-59.1 |
| attngate0 + poolvar_lam10 (combined) | 58.10 +/- 0.79 | ~flat, no better than either alone |
| attngate0 + jacobian_1e-3 (combined) | 58.67 +/- **0.12** (lowest variance of the whole investigation) | ~flat |
| attngate0 + jacobian_1e-2 (combined) | 58.54 +/- 0.97 | ~flat |

Key takeaways:
- TST and MLP honest baselines both land clearly below LADAA-family variants (TST worst at 63.6, plain
  MLP 59.0); confirms the architecture work is adding real value, not just fixing leakage.
- `attn_gate_init=0` (ReZero-style) alone is the best single raw (K=1) result and needs no windowed
  averaging -- windowing actually makes it slightly worse. `attn_gate_init=0.1` is dramatically worse/
  noisier: the EXACT-zero init matters a lot (training starts equivalent to the stable per-timestep MLP,
  phases in attention gradually).
- `pool_reg_type=variance` and `attn_gate` seem to solve a similar stabilization problem by different
  means: combining them (attngate0+poolvar_lam10) is worse than either alone (redundant, not additive).
  Within the poolvar-alone sweep, raw K=1 improves monotonically with lambda (1->10->30) while the
  windowed-averaging benefit shrinks correspondingly -- consistent with "this regularizer and windowed
  averaging are substitutes."
- `lambda_jacobian` (replacing the removed `lambda_input_grad`) peaks around 1e-2; 3e-2 over-regularizes.
  Does NOT look redundant with attn_gate the way poolvar did: attngate0+jacobian_1e-3 gives the single
  most stable config of the entire investigation (std=0.12), at a small mean cost vs attn_gate alone.
- Windowed/prediction averaging genuinely helps the per-timestep MLP too, once run at the correct LR
  (1e-3, not the earlier placeholder 1e-4) -- revises the 2026-09-30 note that it "doesn't help the MLP
  at all"; the effect is real but smaller than for LADAA (~1 RMSE vs ~1.5-2).
- Two genuinely different "best" answers depending on goal: lowest point estimate without needing
  averaging (attn_gate alone, 57.85+/-0.85) vs. lowest windowed estimate (poolvar_lam10, W20=57.33) vs.
  lowest variance (attngate0+jacobian_1e-3, 58.67+/-0.12).

Not yet tried: combining attn_gate with the OLDER recipe extras (qkv_identity_init/old_scale/
skip_out_proj, from ladaa_final_recipe_check.sh, 2026-09-29) -- those predate this round and weren't
revisited. Also haven't re-run any winning config with more than 3 seeds to firm up the variance
estimates, or tested on BenzeneConcentration/AppliancesEnergy (deferred this round per user request).

## New: curvature regularization (2026-10-14)
Implemented `--lambda_curvature` (`models/ts_climax.py:curvature_loss`, delegated from `local_cnn.py`
like `jacobian_loss`): penalizes deviation from a LINEAR interpolant -- given a C-Mixup pair (X1, X2,
lambd), compares the model's prediction on the mixed INPUT f(lambd*X1+(1-lambd)*X2) against the linearly
interpolated OUTPUT lambd*f(X1)+(1-lambd)*f(X2). Cheap finite-difference curvature estimate, no
Hessian/double-backward needed. Computed in eval() mode like jacobian_loss (frozen BatchNorm, no
dropout). Endpoint predictions (f(X1), f(X2)) are computed under `torch.no_grad()` and used as a fixed
target -- only the midpoint prediction's graph is retained, standard for this kind of consistency
regularizer, and keeps memory to ~1 extra graph-retaining forward pass instead of 3.

**Bug caught before it mattered:** the first version computed all 3 forward passes WITH gradients
retained, which OOM'd on BenzeneConcentration (seq_len=240, vs ~24-40 for AppliancesEnergy/
BeijingPM25Quality -- attention memory is O(T^2), so the longer sequence made the normally-tolerable
"3x forward pass" overhead fatal). Fixed by detaching the endpoint passes as above; re-verified clean on
BenzeneConcentration (with --attn_gate combined too) before launching real sweeps.

**Dataset note:** BenzeneConcentration's raw `.ts` file DOES have real per-timestep datetime strings
(hourly, 2004...), unlike AppliancesEnergy -- `--val_temporal_split` might actually be usable here
(unverified), but this round still used `--val_sequential_split` to match the established convention in
`ladaa_tuning.sh`/`ladaa_final.sh`/etc. for this dataset. Also: its `.ts` parsing (per-timestamp pandas
datetime construction) is slow (~3-4 min) and paid on EVERY `python main.py` invocation (no cross-run
caching), so multi-seed/multi-config sweeps on this dataset have real fixed overhead per run.

## Multi-dataset extension (2026-10-14, jobs 955498-955501, in progress)
`honest_baselines_multidataset.sh` (TST + MLP+grouped LR sweeps) and `promising_methods_multidataset.sh`
(combo_reference, headkinds_noncausal, attngate0, attngate0_jacobian_1e-3, curvature sweep {1e-3,1e-2,
1e-1}, attngate0_curvature) launched for AppliancesEnergy and BenzeneConcentration, mirroring the
BeijingPM25Quality round. `--val_sequential_split` for both (neither has usable temporal split in the
established convention). Results pending.

## Bug found and fixed: headkinds_noncausal was identical to combo_reference (2026-10-14)
`promising_methods_multidataset.sh` had `--causal_mask` baked into the shared `run()` base command, so
`headkinds_noncausal`'s call (which should OMIT it) got it anyway -- confirmed via
`configuration.json`: `causal_mask: true`. Result: its AppliancesEnergy numbers were byte-identical to
`combo_reference` (2.246/0.152/2.474/0.105 across val/val_sd/test/test_sd) -- a good sanity-check signal
that caught it (shouldn't ever see an exact match from independent stochastic training runs). Every
other config in the script was already SUPPOSED to have `--causal_mask`, so only `headkinds_noncausal`
was affected. Fixed by moving `--causal_mask` out of the base and passing it explicitly to every config
except `headkinds_noncausal`. BenzeneConcentration's job hadn't reached that config yet, so it was
killed and resubmitted clean (job 955639, replacing 955501). AppliancesEnergy's job (955499) had already
passed it, so it keeps running (other configs unaffected) and a separate `headkinds_noncausal_fixup.sh`
redoes just that one config once a GPU slot frees.

## Multi-dataset extension results (2026-10-16 to 2026-10-19)

**AppliancesEnergy (complete, `PLAN20261013_{honest_baselines,promising}_AppliancesEnergy`):** honest
MLP+grouped (LR=1e-4) gets test RMSE 2.055 (3 seeds), which **beats every LADAA variant tried**: best was
`attngate0+curvature` (2.260), then `attngate0` alone (2.274), then `attngate0+jacobian` (2.325), plain
`combo_reference` worst (2.474). Opposite of BeijingPM25Quality, where the best LADAA recipe (56.9) beat
the honest MLP (59.0) -- likely a small-data effect (95 train examples). One genuine positive: `attn_gate`
+ `curvature` combine *additively* (2.260 beats both alone), unlike `attn_gate`+`pool_variance`'s
redundancy on BeijingPM25Quality.

**BenzeneConcentration (honest baselines complete; promising methods partial, job 955639 hit the 48h
SLURM time limit after 5/8 configs, restarted as 963739 with -t 72h):** honest MLP+grouped (LR=1e-3) gets
0.150 RMSE, again beating the best LADAA variant found so far: plain `combo_reference` (0.168),
`attngate0` (0.189, WORSE than plain -- third distinct pattern), `headkinds_noncausal` (0.218),
`curvature_1e-3` (0.239), `attngate0+jacobian` (0.417, much worse). TST is far worse than either
(1.997-2.543). `attn_gate` actively hurting here (vs. helping on AppliancesEnergy, vs. being redundant
with pool_variance on BeijingPM25Quality) confirms: none of these "improvements" help universally, each
dataset has shown a different winner or even a reversed effect direction.

**Takeaway so far: no single LADAA recipe beats honest MLP+grouped on AppliancesEnergy or
BenzeneConcentration**, only on BeijingPM25Quality. This raises the question of whether LADAA (strictly
more expressive than per-timestep MLP, since `--attn_gate_init 0` makes the attention branch contribute
exactly 0 at init) should be *expected* to at least match MLP, and if so why it doesn't in practice --
see "Per-head-kind gate" section below.

**Ensembling experiment on AppliancesEnergy (job 965631, complete, `PLAN20261013_ENSEMBLE_AppliancesEnergy`):**
tested whether averaging predictions across independently-trained honest-MLP (LR=1e-4) models reduces
variance, using `split_ensemble.py` (averages `<run_dir>/predictions/test_predictions.npz` across runs,
no leakage since each run picks its own checkpoint via its own val set only):
- `seeds/` (10 seeds, same fixed `--val_sequential_split`): member RMSEs 1.829-3.232, mean 2.336 (std
  0.399) -- confirms high seed-variance is real (the original 3-seed number, 2.055, was seeds 0-2 only
  and got lucky). **Ensemble RMSE 2.066**, close to the best individual member (1.829) but not better.
  Mean pairwise error correlation across seeds: 0.774 (high -- different seeds largely agree on which
  examples are hard, limiting how much pure seed-averaging can achieve).
- `cv/` (5 contiguous `--cv_num_folds` x 2 seeds = 10 models, split-diversity): member RMSEs 1.851-2.902,
  mean 2.154 (std 0.345). **Ensemble RMSE 1.861** -- better than the seed-only ensemble, and **beats every
  single LADAA variant tried on this dataset** (best was 2.260). Error correlation 0.732, slightly lower
  than seed-only, consistent with split-diversity being a genuinely complementary noise source.
- `combined/` (all 20 models, seeds+folds): RMSE 1.909 -- worse than cv-only (1.861), i.e. adding the more
  correlated seed-only models doesn't help once you already have fold-diversity.
- **Conclusion: on tiny datasets, split-diversity ensembling of the SIMPLE honest MLP baseline is a
  cheap, leakage-free way to beat every fancier single-model LADAA variant tried so far** -- a stronger
  practical result than any of the architectural tweaks (attn_gate/jacobian/curvature/head-kinds).

## Per-head-kind gate (`--head_gate`) + krause/L2 content attention (2026-10-20)

Implemented `--head_gate`/`--head_gate_init` (options.py, models/ts_climax.py): unlike `--attn_gate`
(one scalar gating the WHOLE attention branch per layer), this adds one learnable scalar gate PER
HEAD-KIND (local/ema/window/cummean), SHARED across all layers (since `--head_kinds` assigns the same
kind to a given head index in every layer -- `head_kind_list` is built once and repeated across layers).
The gate multiplies that head-kind's `attn @ V` output (shape `[B,H,T,d_head]`) before heads are merged
and passed through the output projection (`models/ts_climax.py` `Attention_Rel_Scl.forward`, right after
`out = torch.matmul(attn, v)`), plumbed down from `ClimaX.forward_encoder` through
`TransformerEncoder`/`TransformerBatchNormEncoderLayer`/`_sa_block` as a new `head_gate_values` argument
(mirrors how `per_head_invalid_mask` is injected). Diagnostics: `model.get_head_gate_values()` returns
`{kind: value}`, logged to tensorboard (`head_gate/<kind>`) and at the end of training, same pattern as
`get_attn_gate_values()`.

Verified with smoke tests (forward+backward on dummy data): combines correctly with `--attn_gate`
(multiplicative), and confirmed a real ReZero-style dynamic -- with `--head_gate_init 0`, the gate's OWN
gradient is well-defined and nonzero (so it CAN learn to open), but every other attention parameter
(Q/K/V, krause_sigma, gating_param) gets EXACTLY ZERO gradient until the gate moves away from 0, since
they only influence the loss through a multiply-by-zero. Not a bug -- same mechanism `--attn_gate_init 0`
already relies on -- but worth knowing when combining `--head_gate_init 0` with a content-attention
mechanism (krause/L2) that itself needs gradient to learn; tried both `0` and `0.1` inits for that combo.

Also added a second idea from `repro_scripts/exp_20260107/oversmoothing_baseline_krause.sh` (which did
notably better than per-timestep MLP on AppliancesEnergy under the old leaked `test_best` setup): krause
content attention (RBF kernel on Q/K distance, learnable per-head bandwidth, bounded/smoother than
dot-product) blended with the head-kinds positional structure via `--where_to_add_relpos after_gating`
(a learnable per-head sigmoid blend between content and position attention, `gating_param` -- already
existed in the codebase, just unused by the `only_relpos` head-kinds configs). No new code needed for
this part; `after_gating`'s existing masking logic already correctly propagates head-kinds' causal/-inf
positions into the content-attention term (see the `mask_neginf` handling in `Attention_Rel_Scl.forward`,
specifically commented as being for this combination).

Launched `repro_scripts/plan_20261013/headgate_krause.sh` (job 969730, AppliancesEnergy, 5 new configs x
3 seeds): `head_gate0`, `head_gate0_attngate0`, `krause_aftergating`, `krause_aftergating_headgate0`,
`krause_aftergating_headgate_warm` (head_gate_init=0.1). Results pending.

## Temporal gradient smoothness + parametric head-kinds (2026-10-20)

Implemented two more ideas, discussed the same day:

**`--lambda_temporal_grad_smooth`** (options.py, `models/ts_climax.py:temporal_grad_smooth_loss`,
delegated in `models/local_cnn.py`, plumbed through `running.py`/`main.py` exactly like
`jacobian_loss`/`curvature_loss`): penalizes `dy/dx_t` changing abruptly between ADJACENT timesteps --
a different prior from `lambda_jacobian` (magnitude only, no cross-timestep relation) or
`lambda_curvature` (relates predictions at different EXAMPLES via interpolation, not across time
within one example). Uses the same "sum trick" + `torch.func.jacrev` as `jacobian_loss` to get the
full per-example Jacobian `[B, T, V]` in one reverse-mode pass directly on the training batch (no
extra forward passes needed, unlike jacobian/curvature's C-Mixup-interpolated points). Each feature's
gradient is normalized by its own (detached) batch std before differencing (so one large-magnitude
feature doesn't dominate), and uses L1 (not squared L2) difference, averaged over features -- an L1/TV
penalty tolerates a few genuine sharp transitions (e.g. an appliance turning on) while still pulling
the rest flat, where L2 would over-smooth real events. Smoke-tested: nonzero loss, correct gradient
into model params, no dtype/shape issues, verified via a real 2-epoch `main.py` run.

**`--relative_pos_encoding erpe_headkinds_parametric`**: same local/ema/window/cummean closed-form
formulas as `erpe_headkinds_init`, but instead of baking them into a static table that becomes a fully
free `[L, 2T-1, H]` `nn.Parameter` (which is what `erpe_headkinds_init` actually does -- confirmed by
reading `setup_relative_posenc`: the closed-form formulas are ONLY used to seed the initial values,
then every entry is fully free to drift independently during training), this keeps ONLY the formula's
shape parameter learnable per head (per layer): slope for "local", decay rate for "ema", half-width for
"window"; "cummean" has no shape parameter at all (a true cumulative mean needs a flat/zero bias --
there's nothing to learn, and a constant per-head level would have no effect after softmax anyway).
The bias table is recomputed fresh from the formula on every forward pass (mirrors how the existing
`convit`/`convit_half` branches already do this for their own, different formula -- this was the
cleanest existing precedent to follow). Verified a **240x reduction** in position-bias parameters on a
BenzeneConcentration-sized config (T=240, 16 heads, 3 layers): 23040 (free table + temp) vs. 96
(shape param + temp). Smoke-tested standalone, combined with `--head_gate`, and via a real `main.py`
run; `--head_gate`'s assertion message updated to mention both options (the underlying mechanism --
`self.head_kind_list` -- is set identically by both, so `--head_gate` and the per-head causal mask for
ema/cummean heads work unmodified with either).

Launched `repro_scripts/plan_20261013/tempgrad_parametric.sh` (job 969749, 72h limit, two phases in one
job to stay within the ~5-GPU budget): Phase 1, AppliancesEnergy, 6 configs x 3 seeds (`tempgrad_1e-2`,
`tempgrad_1e-1`, `attngate0_tempgrad`, `parametric`, `parametric_attngate0`, `parametric_tempgrad`).
Phase 2, BenzeneConcentration, LIMITED to 3 configs x 3 seeds (`parametric`, `tempgrad_1e-2`,
`parametric_tempgrad`) -- skipped attn_gate combos there since attn_gate is already known to hurt on
this dataset. Results pending.

## Pretrained time-series foundation models (2026-10-20), `repro_scripts/foundation_models/`

Evaluated two pretrained TS foundation models on all 3 datasets via the "frozen embeddings + trained
head" protocol used in their own papers (MOMENT: frozen encoder + SVM/linear probe for classification
in its paper; Chronos embeddings: used this way for regression/classification in a 2026 ARTEMIS paper
and a quantum-fine-tuning classification paper -- neither model's paper tested TSER directly, so the
head was swapped for a regressor: Ridge + small MLP, val-selected hyperparameters, same raw-label-scale
RMSE convention as the rest of this project).

**Model choice:** Chronos-2's public API (`Chronos2Pipeline`) only exposes `predict_df` (forecasting) --
no documented embedding/encoder-access method, so used the original Chronos (`ChronosPipeline`,
T5-based, `amazon/chronos-t5-base`, 200M params), which has a documented `.embed()` method added
specifically for this use case. It's univariate-only, so embedded each channel separately and
mean-pooled over time then channels. MOMENT (`AutonLab/MOMENT-1-large`, 346M params) natively handles
multivariate input in `task_name="embedding"` mode. TimesFM was skipped -- no embedding/classification
API in the official package, forecast-only. Both models comfortably run on a single V100 (confirmed;
needed `torch==2.3.0` + `transformers==4.46.0` pinned in two separate fresh conda envs, `tsfm` and
`tsfm_moment`, since newer default pip installs drop CUDA kernels for compute capability 7.0 / V100,
and the two packages' pinned dependency ranges conflict with each other).

**Results** (test RMSE, best of {Ridge, small MLP} head; honest small-model baselines from earlier in
this file shown for reference):

| Dataset | Chronos (frozen) | MOMENT (frozen) | Honest MLP (from scratch) | Best LADAA found |
|---|---|---|---|---|
| AppliancesEnergy | 3.20 | 3.32 | 2.055 | 2.260 (2.060 best single model was a lucky seed; 1.861 via CV-ensemble) |
| BenzeneConcentration | 7.75 | 7.17 | 0.150 | 0.168 |
| BeijingPM25Quality | 86.69 | 100.97 | ~59.0 | ~56.9 |

**Both foundation models are decisively beaten by small task-specific models trained from scratch on
every dataset** -- by ~1.5x on AppliancesEnergy/BeijingPM25Quality, by **~50x** on BenzeneConcentration.
Ridge consistently beat the small MLP head on top of the same frozen embeddings (expected: few hundred
to few thousand examples, 768-1024-dim embeddings, not enough data for a nonlinear head to beat a
well-regularized linear one). Plausible reasons for the gap: (1) TSER's "extrinsic regression" target
is an externally-defined scalar unrelated to forecasting the series' own continuation, a harder
zero-shot transfer than what these models were pretrained for; (2) the regression targets here are
tightly coupled to domain-specific signal structure (chemical concentration <-> gas sensor response,
energy use <-> appliance duty cycles) that a generic pretrained encoder has no exposure to; (3) frozen
embeddings necessarily discard task-specific discriminative information that even a simple
trained-from-scratch model picks up directly from supervision. This is consistent with TS2TabPFN
(2026), which found tabular-feature-based methods (not time-series foundation models) currently lead
on the TSER benchmark. Fine-tuning (vs. frozen embeddings) was not attempted -- given the size of the
gap, especially on BenzeneConcentration, it seems unlikely to close it, and is a nontrivial additional
lift; worth revisiting only if there's specific interest.
