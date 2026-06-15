#!/bin/bash

# ============================= USAGE ==============================
# Tunes hyperparameters for LADAA with input gradient regularization.

# ./repro_scripts/ladaa_tuning_input_grad.sh <DATASET>
# (replace <DATASET> with one of: AppliancesEnergy BeijingPM10Quality BeijingPM25Quality BenzeneConcentration IEEEPPG LiveFuelMoistureContent)
# Don't forget to change DATA_DIR and "ACTIVATE ENVIRONMENT" commands.

# Results will be written to `output/${OUTPUT_FILE}.xls` (you can modify OUTPUT_FILE in this script).
# Then, we test the best hyperparameters, and write result to `output/${OUTPUT_FILE}_TESTBEST.xls`
# NOTE: The "test loss" column is MSE, take square root to get RMSE (except for MEAN/STD rows, which are RMSE)

# ======== SLURM BOILERPLATE - Ignore if not using Slurm. =========
# Request the full partition
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
# Name the job so it's meaningful in the job list
#SBATCH -J erpe_convalibi_inputgrad
# Request 1 V100 GPU
#SBATCH --gpus v100:1
# Request 4 CPU cores (8 hyperthreads).
#SBATCH -c 4
# Specify the resources should be assigned to a single task on one node.
#SBATCH -N 1 -n 1
# Request a total of 80GB RAM
#SBATCH --mem=100GB
# Request a walltime limit of 72 hours
#SBATCH -t 72:00:00

# ============================ DATASET ============================
DATA=$1
echo $DATA
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"  # TODO: Change this!!!

# ========== ACTIVATE ENVIRONMENT (TODO: Change this!!!) ==========
source ~/.bashrc
conda activate tser

# ======================= HYPERPARAMETERS =========================
# Default settings
BS=128
PATCH=1
STRIDE=1
PATIENCE=200

# Dataset-specific overrides
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16  # Use smaller batch size for AppliancesEnergy, since there are only 95 train examples
    PATIENCE=500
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


# OUTPUT FILE
OUTPUT_DIR="./output/LADAA4_INPUT_GRAD_20260430"
OUTPUT_FILE="LADAA4_INPUT_GRAD_20260430_extrapolate_hyp2_${DATA}"

# TUNING
for LR in 1e-3 1e-2
do
    for CONVIT_SLOPE in 1
    do
        for LAYERS in 3
        do
            for HEADS in 16
            do
                for SMOOTH in 1e-3
                do
                    for L1 in 1e-3
                    do
                        for LAMBDA_INPUT_GRAD in 0 1e-4 1e-3 1e-2
                        do
                            for SEED in 0
                            do
                                # BASIC
                                PARAM_STR="LR=${LR}_POOLSMOOTH=${SMOOTH}_L1=${L1}_SLOPE=${CONVIT_SLOPE}_HEADS=${HEADS}_INPUTGRAD=${LAMBDA_INPUT_GRAD}_SEED=${SEED}"
                                python main.py --output_dir "$OUTPUT_DIR" \
                                    --seed $SEED --name "${OUTPUT_FILE}_${PARAM_STR}"  \
                                    --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls" \
                                    --data_dir $DATA_DIR --data_class tsra \
                                    --pattern TRAIN --val_ratio 0.2 $SPLIT \
                                    --epochs 2000 --patience $PATIENCE \
                                    --lr $LR --batch_size $BS \
                                    --num_layers $LAYERS --num_heads $HEADS --d_model 128 --dim_feedforward 256 \
                                    --optimizer RAdam --task regression \
                                    --plot_loss --plot_accuracy \
                                    --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention --normalize_label \
                                    --pos_encoding learnable_sin_init --where_to_add_abspos start_concat \
                                    --relative_pos_encoding erpe_convalibi_init --where_to_add_relpos only_relpos --convit_slope $CONVIT_SLOPE --alibi_min_slope 0.01 --alibi_max_slope 10 \
                                    --pool seqpool_multihead --reg_lambda_pool $SMOOTH --reg_lambda $SMOOTH --l1_reg $L1 --lambda_input_grad $LAMBDA_INPUT_GRAD --num_workers 4 
                            done
                        done
                    done
                done
            done
        done
    done
done

# TEST
python test_best.py --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls"
