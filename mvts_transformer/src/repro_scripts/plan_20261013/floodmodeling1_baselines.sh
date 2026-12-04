#!/bin/bash
# Honest per-timestep-MLP+seqpool_grouped baseline + the *literal* Zerveas TST architecture
# (--model transformer, models/ts_transformer.py:TSTransformerEncoderClassiregressor -- the original
# mvts_transformer model class, NOT the climax_smooth-as-plain-transformer stand-in used elsewhere in
# this repo as "tst") for FloodModeling1. No real timestamps -> --val_sequential_split, like
# AppliancesEnergy/BenzeneConcentration. seqlen=266 (univariate) is short enough for patch_length=1.
# sbatch repro_scripts/plan_20261013/floodmodeling1_baselines.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J fm1_base
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA="FloodModeling1"
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATIENCE=500
OUTPUT_DIR="./output/PLAN20261013_baselines_${DATA}"

run_tst_zerveas () {  # the actual Zerveas TSTransformerEncoderClassiregressor
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS \
            --num_layers 3 --num_heads 8 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model transformer --pos_encoding learnable \
            --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

run_mlp () {  # per-timestep MLP + seqpool_grouped
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS \
            --num_heads 16 --d_model 128 \
            --optimizer RAdam --task regression --normalize_label \
            --model local_cnn --conv_type per_timestep --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --pool seqpool_grouped --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

for LR in 1e-4 1e-3 1e-2; do
    run_tst_zerveas "tstzerveas_LR${LR}" $LR
    run_mlp "mlp_grouped_LR${LR}" $LR
done
