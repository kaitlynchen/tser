#!/bin/bash

# ============================= USAGE ==============================
# Split-diversity ensembling experiment (see split_ensemble.py). For one dataset, trains
# NFOLDS members of a fixed per-timestep MLP config in two ways:
#   cv/    : member i holds out fold i of an NFOLDS-fold split (diverse train/val splits, seed 0)
#   seeds/ : member i uses the same single split but seed i (diverse init/data order only)
# then compares the ensembled test predictions of each. Same fixed hyperparameters throughout,
# so any difference is due to the source of diversity.
#
# sbatch repro_scripts/split_ensemble_sweep.sh <DATASET>
# python split_ensemble.py output/SPLITENS_<DATASET>/cv output/SPLITENS_<DATASET>/seeds

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J split_ens
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=$1
NFOLDS=${2:-5}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"

source ~/.bashrc
conda activate tser

# Defaults (large datasets) / dataset overrides
BS=128; PATCH=1; STRIDE=1; LR=1e-3; EPOCHS=300; PATIENCE=50; SPLIT=""
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16; EPOCHS=2000; PATIENCE=200; SPLIT="--val_sequential_split"
fi

run_member () {  # $1 = mode dir, $2 = name, $3 = seed, remaining = extra flags
    MODE=$1; NAME=$2; SEED=$3; shift 3
    python main.py --output_dir "./output/SPLITENS_${DATA}/${MODE}" \
        --seed $SEED --name "$NAME" \
        --records_file "./output/SPLITENS_${DATA}/${MODE}.xls" \
        --data_dir $DATA_DIR --data_class tsra \
        --pattern TRAIN --val_ratio 0.2 $SPLIT "$@" \
        --epochs $EPOCHS --patience $PATIENCE \
        --lr $LR --batch_size $BS --input_noise_std 0 \
        --num_heads 16 --d_model 256 --num_layers 3 \
        --optimizer RAdam --task regression --normalize_label \
        --model local_cnn --conv_type per_timestep \
        --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos start_concat \
        --pool seqpool_multihead
}

for I in $(seq 0 $((NFOLDS - 1)))
do
    run_member cv "${DATA}_cv_fold${I}" 0 --cv_num_folds $NFOLDS --cv_fold $I
    run_member seeds "${DATA}_seed${I}" $I
done

python split_ensemble.py "output/SPLITENS_${DATA}/cv" "output/SPLITENS_${DATA}/seeds"
