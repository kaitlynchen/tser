#!/bin/bash
# One-at-a-time ablations from the `combo` baseline (../combo_sweep.sh: seqpool_grouped + head-kinds
# (causal) + reg_lambda/reg_lambda_pool=1e-2 (l2smooth), LR=1e-3 -- test RMSE 59.63+/-0.87, windowed
# (W=10) 57.84):
#   poolvar_lamX: swap --pool_reg_type l2smooth (default) for `variance`, which is normalized by
#                 (T-1)^2 and so needs its own lambda scale, not reused from l2smooth's 1e-2.
#   jacobian_X:   add --lambda_jacobian X (replaces the removed --lambda_input_grad; jacobian_loss
#                 already does the better C-Mixup sampling + eval-mode gradient, see
#                 VAL_TEST_CORRELATION_NOTES.md 2026-10-13).
# Both keep --causal_mask (matching `combo`) and --reg_lambda_pool/--reg_lambda 1e-2 unless overridden,
# to isolate one new factor at a time. --val_interval 1 + windowed-averaging diagnostics bundled in.
# sbatch repro_scripts/plan_20261013/poolvar_jacobian.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J poolvar_jac
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/PLAN20261013_poolvar_jacobian_${DATA}"

run () {  # run <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience 200 --val_interval 1 --lr 1e-3 --batch_size 128 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention --causal_mask \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
            --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_grouped --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run poolvar_lam1   --reg_lambda_pool 1  --pool_reg_type variance
run poolvar_lam10  --reg_lambda_pool 10 --pool_reg_type variance
run jacobian_1e-3  --reg_lambda_pool 1e-2 --lambda_jacobian 1e-3
run jacobian_1e-2  --reg_lambda_pool 1e-2 --lambda_jacobian 1e-2
run jacobian_3e-2  --reg_lambda_pool 1e-2 --lambda_jacobian 3e-2
