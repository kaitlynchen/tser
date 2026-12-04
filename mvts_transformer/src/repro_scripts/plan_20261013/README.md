# Plan 2026-10-13: honest baselines + recipe extensions

See `VAL_TEST_CORRELATION_NOTES.md` for full context. All scripts: genuine held-out (temporal) val,
no `--val_pattern TEST` leakage, BeijingPM25Quality only for this round, `--val_interval 2` (default)
unless noted. Summarize any resulting `output/PLAN20261013_*` dir with `python ../../summarize_arch.py
output/PLAN20261013_<name>_<DATASET>`.

- `tst_honest.sh` — Zerveas-TST-equivalent (plain ClimaX, no relpos, linear pool), LR sweep, honest val.
- `mlp_grouped_honest.sh` — per-timestep MLP + `seqpool_grouped`, LR sweep, honest val.
- `headkinds_attngate.sh` — one-at-a-time from `combo` (see `../combo_sweep.sh`): head-kinds without
  `--causal_mask` (now safe: per-head masking keeps ema/cummean causal, local/window bidirectional),
  and `--attn_gate` with `--attn_gate_init` in {0, 0.1}. `--val_interval 1` + windowed-averaging
  diagnostics bundled in for free, like `combo_sweep.sh`.
- `poolvar_jacobian.sh` — one-at-a-time from `combo`: `--pool_reg_type variance` (own lambda sweep,
  different scale than `l2smooth`) and `--lambda_jacobian` value sweep (replaces the removed
  `--lambda_input_grad`). Same `--val_interval 1` + windowed-averaging bundling.
- `mlp_grouped_fair.sh` — gives the per-timestep MLP the architecture-agnostic subset of LADAA's wins:
  `seqpool_grouped` + pooling-smoothness reg (`l2smooth` and `variance` variants) + `--lambda_jacobian`
  + windowed averaging. LR=1e-4 as a placeholder (matches the historical tuned LR for this
  dataset/model); revisit once `mlp_grouped_honest.sh`'s sweep result is in.
