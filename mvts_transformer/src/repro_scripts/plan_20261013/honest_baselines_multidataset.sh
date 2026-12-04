#!/bin/bash
# Honest TST + per-timestep-MLP+seqpool_grouped baselines (see tst_honest.sh / mlp_grouped_honest.sh,
# which did this for BeijingPM25Quality), generalized to any dataset. Neither AppliancesEnergy nor
# BenzeneConcentration has real timestamps, so --val_sequential_split (not --val_temporal_split).
# sbatch repro_scripts/plan_20261013/honest_baselines_multidataset.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J honest_base
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATIENCE=500
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16  # only 95 train examples
fi
OUTPUT_DIR="./output/PLAN20261013_honest_baselines_${DATA}"

run_tst () {  # run_tst <config-name> <LR>
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS \
            --num_layers 3 --num_heads 8 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression \
            --model climax_smooth --pos_encoding learnable --patch_length 1 --stride 1 --smooth_attention \
            --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

run_mlp () {  # run_mlp <config-name> <LR>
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
    run_tst "tst_LR${LR}" $LR
    run_mlp "mlp_grouped_LR${LR}" $LR
done
