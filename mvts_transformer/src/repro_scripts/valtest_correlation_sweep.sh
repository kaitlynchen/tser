#!/bin/bash

# ============================= USAGE ==============================
# Small diagnostic sweep for checking val/test correlation (see
# VAL_TEST_CORRELATION_NOTES.md and val_test_correlation.py at repo root).
# Not a real hyperparameter search -- trimmed grid + reduced patience, just
# enough configs to get a Spearman/Pearson correlation between val and test
# loss. Runs the SAME grid under --val_sequential_split and under a plain
# random split, so the two can be compared directly.
#
# sbatch repro_scripts/valtest_correlation_sweep.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J valtest_corr
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128
PATCH=1
STRIDE=1
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16
fi

OUTPUT_DIR="./output/VALTEST_CORR_${DATA}"

for SPLIT_NAME in sequential random
do
    if [ "$SPLIT_NAME" = "sequential" ]; then
        SPLIT="--val_sequential_split"
    else
        SPLIT=""
    fi

    OUTPUT_FILE="VALTEST_CORR_${DATA}_${SPLIT_NAME}"

    for LR in 1e-4 1e-3 1e-2
    do
        for CONVIT_SLOPE in 0.25 1
        do
            PARAM_STR="LR=${LR}_SLOPE=${CONVIT_SLOPE}"
            python main.py --output_dir "$OUTPUT_DIR" \
                --seed 0 --name "${OUTPUT_FILE}_${PARAM_STR}" \
                --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls" \
                --data_dir $DATA_DIR --data_class tsra \
                --pattern TRAIN --val_ratio 0.2 $SPLIT \
                --epochs 1000 --patience 150 \
                --lr $LR --batch_size $BS \
                --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
                --optimizer RAdam --task regression \
                --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention --normalize_label \
                --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
                --relative_pos_encoding erpe_convalibi_init --where_to_add_relpos only_relpos --convit_slope $CONVIT_SLOPE \
                --pool seqpool_multihead --num_workers 4
        done
    done
done
