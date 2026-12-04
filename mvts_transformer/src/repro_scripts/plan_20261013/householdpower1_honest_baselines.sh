#!/bin/bash
# Honest per-timestep-MLP+seqpool_grouped baseline + the literal Zerveas TST architecture
# (--model transformer, models/ts_transformer.py:TSTransformerEncoderClassiregressor) for
# HouseholdPowerConsumption1. Unlike honest_baselines_multidataset.sh, this dataset has real
# timestamps (@timestamps true, distinct 2007/2008 start dates per example) -> --val_temporal_split,
# matching the BeijingPM25Quality convention. seqlen=1440 (5 channels) is too long for full
# self-attention at patch_length=1 on a V100 (O(T^2) attention memory blows up) -- the MLP/LADAA
# (climax-family) models support --patch_length/--stride directly (16/8, same choice as
# ieeeppg_mlp_vs_ladaa.sh, giving ~179 effective patches), but models/ts_transformer.py's
# TSTransformerEncoderClassiregressor does NOT use --patch_length at all (grep confirms it's only
# read by models/ts_climax*.py and models/local_cnn.py) -- it always sees the raw T=1440 series, so the
# Zerveas run below uses a much smaller batch size instead to keep O(T^2) attention memory in budget.
# sbatch repro_scripts/plan_20261013/householdpower1_honest_baselines.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J honest_hpc1
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA="HouseholdPowerConsumption1"
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; BS_TST=4; PATIENCE=500
OUTPUT_DIR="./output/PLAN20261013_honest_baselines_${DATA}"

run_tst_zerveas () {  # the actual Zerveas TSTransformerEncoderClassiregressor (models/ts_transformer.py)
    # No patching support -> sees the raw T=1440 series -> small batch size to keep O(T^2) attention
    # memory in budget (num_heads=8, d_model=128, 3 layers).
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS_TST \
            --num_layers 3 --num_heads 8 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model transformer --pos_encoding learnable \
            --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

run_mlp () {  # run_mlp <config-name> <LR>
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS \
            --num_heads 16 --d_model 128 \
            --optimizer RAdam --task regression --normalize_label \
            --model local_cnn --conv_type per_timestep --patch_length 16 --stride 8 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --pool seqpool_grouped --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

for LR in 1e-4 1e-3 1e-2; do
    run_tst_zerveas "tstzerveas_LR${LR}" $LR
    # run_mlp already completed successfully in the first submission of this script (job 1009352) --
    # skipping to save GPU time on rerun. Uncomment to redo both from scratch.
    # run_mlp "mlp_grouped_LR${LR}" $LR
done
