# Plan: variance/loss-reduction ideas (2026-09-28)

Baseline model for A/B/D: `local_cnn` per-timestep MLP (`repro_scripts/pertimestepmlp_tuning.sh`),
`seqpool_multihead`, 3 layers, d_model 256. Test on AppliancesEnergy first (fast, 95 train ex.), then
BeijingPM25Quality. Evaluate with >=3 seeds per config and report mean±std test RMSE (single-seed
comparisons are not trustworthy here; see split-ensemble results for the noise level). Select
hyperparameters on val only; TEST is only read for final reporting.

## Literature notes
- **DCN-V2** (Wang et al. 2021, arXiv 2008.13535): cross layer `x_{l+1} = x_0 ⊙ (W x_l + b) + x_l`
  gives explicit bounded-degree multiplicative interactions (degree grows by 1 per layer); low-rank
  `W = U V^T` (rank r) makes it cheap; stacked (cross -> deep) and parallel structures both work.
- **Mega** (Ma et al. 2022, arXiv 2209.10655) / S4: an EMA is a causal convolution with kernel
  `α(1-α)^k`; multi-scale EMAs are strong, cheap sequence features.
- **Set Transformer PMA / CCT SeqPool**: pooling by learned queries; parameter count is dominated by the
  head-concat -> fc projection (`H*D -> D`), which is what we will shrink (grouped heads, à la
  grouped-query/channel-split attention).
- (Idea D below is a plain feature-bank front end; no specific paper, motivated by Mega/S4.)

## A. Compact, crisp pooling  (local_cnn, `--pool seqpool_grouped`)
Current `fc` is `Linear(H*pool_dim, D)`: at H=16, D=256 (start_concat) that is ~1.05M of 1.34M params.
1. New pool `seqpool_grouped`: scores `[B,T,H]` from the existing scorer; values split channel-wise into
   H groups of `pool_dim/H`; head h pools only group h; concat -> `[B, pool_dim]` -> `fc(pool_dim->D->out)`.
   (16x fewer params in the projection; same attention-map format `[B,H,T]` so plotting/regularizers work.)
2. Test `--where_to_add_abspos pooling_before_softmax` with it (pos_embed dim = H, already supported).
3. Regularizers on pooling attention `[B,H,T]` (new `--pool_reg_type`, weight `--reg_lambda_pool`):
   `smooth` (existing L1 diff), `l2smooth`, `entropy` (mean H(attn)), `variance` (temporal variance of
   attention mass: `sum_t a_t (t-mu)^2`, encourages a compact contiguous interval, which is what "crisp,
   well-defined interval" means and is NOT the same as low entropy: entropy also rewards isolated spikes).
4. Sweep: {seqpool_multihead, seqpool_grouped} x {before_pool_concat, pooling_before_softmax} x
   reg {none, smooth, variance, entropy} x lambda {1e-3, 1e-2, 1e-1}, LR fixed at 1e-3 first (LR 1e-3 was best in earlier sweeps).
Success: matches/beats baseline mean RMSE with lower seed std and fewer params.

## B. Multiplicative interactions (local_cnn, `--conv_type dcn`)
1. `CrossNet` module over `[B,D,T]` (per-timestep, kernel 1): L cross layers `x <- x0 * (U(V x) + b) + x`
   with rank r (`--dcn_rank`, 0 = full-rank V2), optional parallel deep MLP branch (`--dcn_parallel`),
   BatchNorm on the output of the cross stack only (x0 * Wx can blow up).
2. Drop-in for `conv_type`; same output shape, so pooling is unchanged.
3. Sweep: layers {2,3}, rank {0, 32}, parallel {0,1}, LR {1e-3, 1e-2}.

## C. LADAA head specialisation (models/ts_climax.py, after A/B)
Observation: with a causal mask, softmax attention with bias `-λ(t-s)` over `s<=t` is exactly a
normalised EMA with decay e^{-λ}; λ=0 is a cumulative mean; a hard window of K steps is a moving average;
sharp local convit heads give `x_t`, `x_{t-1}` so the out-projection can form `x_t - x_{t-1}`.
1. Read the current `erpe_convalibi_init` code path; add `--head_kinds` spec (e.g. `local:8,ema:4,window:2,cummean:2`)
   that sets per-head initial bias (kept learnable) and mask.
2. Run with `--causal_mask`; compare to current LADAA at equal head count.
(This is the most invasive change, so it goes last.)

## D. (Own idea) Fixed multi-scale feature bank front end  (local_cnn, `--input_feature_bank`)
Cheap test of C's hypothesis without attention: append causal features to each timestep before the
embedding: `x_t - x_{t-1}`, EMAs with several decays, cumulative mean. If the per-timestep MLP gains from these,
it is evidence that the LADAA benefit comes from such features; if not, C is less promising.

## Order of execution
Split-ensemble results (running, jobs 927212/927213) -> A -> B -> D -> C. Max 5 GPUs at a time.
