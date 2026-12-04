#!/bin/bash
# "Fair" per-timestep MLP baseline: gives the MLP the architecture-agnostic subset of LADAA's
# confirmed wins -- seqpool_grouped, pooling-smoothness reg (l2smooth and variance variants),
# --lambda_jacobian, and windowed-averaging diagnostics (--val_interval 1 + top-K/window sizes
# bundled in for free). Does NOT include reg_lambda (self-attention smoothness -- the MLP has no
# self-attention, it's a no-op there), QKV/out-proj tricks, head-kinds, or causal masking -- all
# genuinely attention-specific, not transferable. See VAL_TEST_CORRELATION_NOTES.md 2026-10-13.
# LR=1e-4 is a placeholder (matches the historical tuned LR for this dataset/model in
# pertimestepmlp_final.sh); revisit once mlp_grouped_honest.sh's LR sweep result is in.
# sbatch repro_scripts/plan_20261013/mlp_grouped_fair.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J mlp_fair
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/PLAN20261013_MLP_grouped_fair_LR1e-3_${DATA}"

run () {  # run <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience 200 --val_interval 1 --lr 1e-3 --batch_size 128 \
            --num_heads 16 --d_model 128 \
            --optimizer RAdam --task regression --normalize_label \
            --model local_cnn --conv_type per_timestep --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --pool seqpool_grouped --lambda_jacobian 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run mlp_fair_LR1e-3_l2smooth --reg_lambda_pool 1e-2
run mlp_fair_LR1e-3_variance --reg_lambda_pool 1 --pool_reg_type variance
