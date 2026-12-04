#!/bin/bash
# Checks whether the extra techniques in the 2026-06-16 "best result" recipe
# (output/LADAAREPRO_20260608_.../BeijingPM25Quality_LADAA_FINAL_MIXUP.xls, RMSE 53.999+/-1.215,
# reproduced 2026-09-29) still help once evaluated honestly -- that reference run used
# --val_pattern TEST (checkpoint selection ON the test set, confirmed: its "Best loss" and "Test loss"
# columns are identical), so its number cannot be trusted at face value. Here every config uses a real
# held-out val split (temporal, since BeijingPM25Quality has real timestamps) at the SAME budget
# (epochs 2000, patience 200) as that recipe, so only the flags being tested differ.
#   baseline: erpe_convalibi_init, no extras (== headkinds_sweep.sh's convalibi_noncausal, but full budget)
#   recipe:   + --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --qkv_identity_init --old_scale --skip_out_proj --mixtype kde
# sbatch repro_scripts/ladaa_final_recipe_check.sh <DATASET>
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J recipe_check
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00
DATA=$1
SEEDS=${SEEDS:-"0 1 2"}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/ARCH_RECIPECHECK_${DATA}"

run () {
    CFG=$1; shift
    for SEED in $SEEDS; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience 200 --lr 1e-3 --batch_size 128 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --relative_pos_encoding erpe_convalibi_init --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_multihead --num_workers 4 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run baseline
run recipe --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --qkv_identity_init --old_scale --skip_out_proj --mixtype kde
# Individual-flag ablation, only meaningful if `recipe` above actually beats `baseline`
run only_reg --reg_lambda_pool 1e-2 --reg_lambda 1e-2
run only_qkv_oldscale_skipout --qkv_identity_init --old_scale --skip_out_proj
run only_mixup --mixtype kde
