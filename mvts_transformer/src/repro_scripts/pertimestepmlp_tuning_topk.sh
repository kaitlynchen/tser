#!/bin/bash

# ============================= USAGE ==============================
# Same grid as pertimestepmlp_tuning.sh (per-timestep MLP), but with the
# top-K prediction-averaging ensemble enabled (see --topk_ensemble_sizes in
# options.py / VAL_TEST_CORRELATION_NOTES.md), to see how it does on a model
# family other than LADAA. Exploratory/curiosity run, not a full tuning sweep.
#
# ./repro_scripts/pertimestepmlp_tuning_topk.sh <DATASET>

# ======== SLURM BOILERPLATE - Ignore if not using Slurm. =========
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J topk_pertimestep
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 72:00:00

# ============================ DATASET ============================
DATA=$1
echo $DATA
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"

# ========== ACTIVATE ENVIRONMENT ==========
source ~/.bashrc
conda activate tser

# ======================= HYPERPARAMETERS =========================
BS=128
PATCH=1
STRIDE=1

if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16  # Use smaller batch size for AppliancesEnergy, since there are only 95 train examples
    SPLIT="--val_sequential_split"
elif [ "$DATA" = "BenzeneConcentration" ]; then
    SPLIT="--val_sequential_split"
elif [ "$DATA" = "IEEEPPG" ]; then
    PATCH=16
    STRIDE=8
    SPLIT="--val_sequential_split"
elif [ "$DATA" = "LiveFuelMoistureContent" ]; then
    PATCH=8
    STRIDE=4
    SPLIT="--val_sequential_split"
fi

for CONV_TYPE in per_timestep
do
    for POOL in seqpool_multihead
    do
        for WHERE_ABSPOS in before_pool_concat start_concat
        do
            for NUM_LAYERS in 3
            do
                OUTPUT_DIR="./output/TIMESTEP_TOPK_WINDOW_DRYRUN"
                OUTPUT_FILE="TIMESTEP_TOPK_WINDOW_DRYRUN_${DATA}_${CONV_TYPE}_POOL=${POOL}_ABSPOS=${WHERE_ABSPOS}_LAYERS=${NUM_LAYERS}"

                for LR in 1e-4 1e-3 1e-2
                do
                    for L1 in 0
                    do
                        for NOISE in 0
                        do
                            for SEED in 0
                            do
                                PARAM_STR="LR=${LR}_SEED=${SEED}"
                                python main.py --output_dir "$OUTPUT_DIR" \
                                    --seed $SEED --name "${OUTPUT_FILE}_${PARAM_STR}"  \
                                    --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls" \
                                    --data_dir $DATA_DIR --data_class tsra \
                                    --pattern TRAIN --val_ratio 0.2 $SPLIT \
                                    --epochs 2000 --patience 200 --val_interval 1 \
                                    --lr $LR --batch_size $BS --input_noise_std $NOISE \
                                    --num_heads 16 --d_model 256 --num_layers $NUM_LAYERS \
                                    --optimizer RAdam --task regression --normalize_label \
                                    --model local_cnn --conv_type $CONV_TYPE \
                                    --patch_length $PATCH --stride $STRIDE --smooth_attention \
                                    --pos_encoding learnable_sin_init --where_to_add_abspos $WHERE_ABSPOS \
                                    --pool $POOL \
                                    --topk_ensemble_sizes 1 100 \
                                    --topk_window_sizes 5 10 20 50 100 \
                                    --plot_loss --plot_accuracy
                            done
                        done
                    done
                done
                python test_best.py --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls"

            done
        done
    done
done
