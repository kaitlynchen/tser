#!/bin/bash
# Tests two new ideas, discussed 2026-10-20 (see VAL_TEST_CORRELATION_NOTES.md):
#   (1) --lambda_temporal_grad_smooth: penalizes dy/dx_t changing abruptly between adjacent
#       timesteps (L1, per-feature-normalized), computed directly on the training batch.
#   (2) --relative_pos_encoding erpe_headkinds_parametric: same local/ema/window/cummean closed-form
#       formulas as erpe_headkinds_init, but keeps ONLY the formula's shape parameter (slope/decay-
#       rate/half-width) learnable per head, recomputed from the formula every forward pass, instead
#       of a fully free [L,2T-1,H] table -- ~240x fewer position-bias parameters on a T=240 dataset.
#
# Phase 1: AppliancesEnergy (fast dataset, full sweep against known baselines -- honest MLP 2.055,
# best LADAA so far: attngate0+curvature 2.260, combo_reference 2.474).
# Phase 2: BenzeneConcentration, LIMITED to the 3 most informative configs (parametric alone,
# tempgrad alone, and both combined) -- this dataset is slow (T=240, ~4h/run), and attn_gate is
# already known to hurt here, so we skip attn_gate combos to keep this phase short.
#
# sbatch repro_scripts/plan_20261013/tempgrad_parametric.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J tempgrad_param
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 72:00:00

source ~/.bashrc
conda activate tser

run_appliances () {  # run_appliances <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUT_APPLIANCES" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUT_APPLIANCES}/${CFG}.xls" \
            --data_dir $DATA_DIR_APPLIANCES --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience 500 --val_interval 1 --lr 1e-3 --batch_size 16 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 --causal_mask \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run_benzene () {  # run_benzene <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUT_BENZENE" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUT_BENZENE}/${CFG}.xls" \
            --data_dir $DATA_DIR_BENZENE --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience 500 --val_interval 1 --lr 1e-3 --batch_size 128 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 --causal_mask \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

# ===================== Phase 1: AppliancesEnergy =====================
DATA_DIR_APPLIANCES="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/AppliancesEnergy/"
OUT_APPLIANCES="./output/PLAN20261013_tempgrad_parametric_AppliancesEnergy"

run_appliances tempgrad_1e-2          --relative_pos_encoding erpe_headkinds_init --lambda_temporal_grad_smooth 1e-2
run_appliances tempgrad_1e-1          --relative_pos_encoding erpe_headkinds_init --lambda_temporal_grad_smooth 1e-1
run_appliances attngate0_tempgrad     --relative_pos_encoding erpe_headkinds_init --attn_gate --attn_gate_init 0 --lambda_temporal_grad_smooth 1e-2
run_appliances parametric             --relative_pos_encoding erpe_headkinds_parametric
run_appliances parametric_attngate0   --relative_pos_encoding erpe_headkinds_parametric --attn_gate --attn_gate_init 0
run_appliances parametric_tempgrad    --relative_pos_encoding erpe_headkinds_parametric --lambda_temporal_grad_smooth 1e-2

python summarize_arch.py "$OUT_APPLIANCES"

# ===================== Phase 2: BenzeneConcentration (limited) =====================
DATA_DIR_BENZENE="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/BenzeneConcentration/"
OUT_BENZENE="./output/PLAN20261013_tempgrad_parametric_BenzeneConcentration"

run_benzene parametric          --relative_pos_encoding erpe_headkinds_parametric
run_benzene tempgrad_1e-2       --relative_pos_encoding erpe_headkinds_init --lambda_temporal_grad_smooth 1e-2
run_benzene parametric_tempgrad --relative_pos_encoding erpe_headkinds_parametric --lambda_temporal_grad_smooth 1e-2

python summarize_arch.py "$OUT_BENZENE"
