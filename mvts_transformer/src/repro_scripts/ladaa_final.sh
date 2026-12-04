#!/bin/bash

# ============================= USAGE ==============================
# Runs best hyperparameters for LADAA.

# sbatch repro_scripts/ladaa_tuning.sh BeijingPM25Quality
# ./repro_scripts/ladaa_final.sh <DATASET>
# (replace <DATASET> with one of: AppliancesEnergy BeijingPM10Quality BeijingPM25Quality BenzeneConcentration IEEEPPG LiveFuelMoistureContent)
# Don't forget to change DATA_DIR and "ACTIVATE ENVIRONMENT" commands.

# Results will be written to `output/${OUTPUT_FILE}.xls` (you can modify OUTPUT_FILE in this script).
# NOTE: The "test loss" column is MSE, take square root to get RMSE.

# ======== SLURM BOILERPLATE - Ignore if not using Slurm. =========
# Request the full partition
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
# Name the job so it's meaningful in the job list
#SBATCH -J erpe_convalibi
# Request 1 V100 GPU
#SBATCH --gpus v100:1
# Request 4 CPU cores (8 hyperthreads).
#SBATCH -c 8
# Specify the resources should be assigned to a single task on one node.
#SBATCH -N 1 -n 1
# Request a total of 80GB RAM
#SBATCH --mem=20GB
# Request a walltime limit of 72 hours
#SBATCH -t 24:00:00

# ============================ DATASET ============================
DATA=$1
echo $DATA
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"  # TODO: Change this!!!

# ========== ACTIVATE ENVIRONMENT (TODO: Change this!!!) ==========
source ~/.bashrc
conda activate tser

# ======================= HYPERPARAMETERS =========================

# Normal arguments
BS=128
HEADS=16
PATCH=1
STRIDE=1
PATIENCE=200

# Dataset-specific overrides
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16  # Use smaller batch size for AppliancesEnergy, since there are only 95 train examples
    PATIENCE=500
elif [ "$DATA" = "BenzeneConcentration" ]; then
    PATIENCE=500
elif [ "$DATA" = "IEEEPPG" ]; then
    PATCH=4
    STRIDE=4
elif [ "$DATA" = "LiveFuelMoistureContent" ]; then
    PATCH=8
    STRIDE=4
fi

# Hyperparams
if [ "$DATA" = "AppliancesEnergy" ]; then
    LR=1e-2
    L1=1e-3
    CONVIT_SLOPE=0.25
    SMOOTH=1e-3
elif [ "$DATA" = "BeijingPM10Quality" ]; then
    LR=1e-3
    L1=0
    CONVIT_SLOPE=0.25
    SMOOTH=1e-3
elif [ "$DATA" = "BeijingPM25Quality" ]; then
    LR=1e-3
    L1=0
    CONVIT_SLOPE=0.25
    SMOOTH=1e-2
elif [ "$DATA" = "BenzeneConcentration" ]; then
    LR=1e-3
    L1=0
    CONVIT_SLOPE=0.25
    SMOOTH=1e-1
elif [ "$DATA" = "IEEEPPG" ]; then
    LR=1e-2
    CONVIT_SLOPE=0.25
    SMOOTH=1e-2
    L1=1e-3
elif [ "$DATA" = "LiveFuelMoistureContent" ]; then
    LR=1e-2
    L1=1e-4
    CONVIT_SLOPE=0.25
    SMOOTH=1e-1
fi


# ORIGINAL: --qkv_identity_init --old_scale --skip_out_proj
# OUTPROJ: --qkv_identity_init --old_scale
# OUTPROJ + NEWSCALE: --qkv_identity_init 
# OUTPROJ + OLDSCALE + NO QKV: --old_scale 

# OUTPUT FILE
OUTPUT_DIR="./output/LADAAREPRO_20260608_NOMIXUP_ABLATION"
OUTPUT_FILE="${DATA}_LADAA_FINAL_NOMIXUP_OUTPROJ_NEWSCALE_1LAYERS_LOCALMASK0"

for SEED in 0 1 2
do
    # BASIC
    PARAM_STR="LR=${LR}_LSMOOTH=${SMOOTH}_L1=${L1}_SLOPE=${CONVIT_SLOPE}_HEADS=${HEADS}_SEED=${SEED}"
    python main.py --output_dir "$OUTPUT_DIR" \
        --seed $SEED --name "${OUTPUT_FILE}_${PARAM_STR}"  \
        --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls" \
        --data_dir $DATA_DIR --data_class tsra \
        --pattern TRAIN --val_pattern TEST \
        --epochs 2000 --patience $PATIENCE \
        --lr $LR --batch_size $BS \
        --num_layers 1 --num_heads $HEADS --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression \
        --plot_loss --plot_accuracy \
        --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention --normalize_label \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_convalibi_init --where_to_add_relpos only_relpos --convit_slope $CONVIT_SLOPE \
        --pool seqpool_multihead --reg_lambda_pool $SMOOTH --reg_lambda $SMOOTH --l1_reg $L1 --qkv_identity_init
done

# OUTPUT_DIR="./output/LADAAREPRO_20260608_NEWCODE_REVERTALIBI_NEWPRENORM_SKIPOUTPROJ_025"
# OUTPUT_FILE="${DATA}_LADAA_FINAL_MIXUP"

# for SEED in 0 1 2
# do
#     # BASIC
#     PARAM_STR="LR=${LR}_LSMOOTH=${SMOOTH}_L1=${L1}_SLOPE=${CONVIT_SLOPE}_HEADS=${HEADS}_SEED=${SEED}"
#     python main.py --output_dir "$OUTPUT_DIR" \
#         --seed $SEED --name "${OUTPUT_FILE}_${PARAM_STR}"  \
#         --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls" \
#         --data_dir $DATA_DIR --data_class tsra \
#         --pattern TRAIN --val_pattern TEST \
#         --epochs 2000 --patience $PATIENCE \
#         --lr $LR --batch_size $BS \
#         --num_layers 3 --num_heads $HEADS --d_model 128 --dim_feedforward 256 \
#         --optimizer RAdam --task regression \
#         --plot_loss --plot_accuracy \
#         --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention --normalize_label \
#         --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
#         --relative_pos_encoding erpe_convalibi_init --where_to_add_relpos only_relpos --convit_slope $CONVIT_SLOPE \
#         --pool seqpool_multihead --reg_lambda_pool $SMOOTH --reg_lambda $SMOOTH --l1_reg $L1 --qkv_identity_init --old_scale --skip_out_proj --mixtype kde
# done


