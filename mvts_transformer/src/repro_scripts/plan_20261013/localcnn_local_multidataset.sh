#!/bin/bash
# local_cnn with --conv_type local baseline, mirroring honest_baselines_multidataset.sh's run_mlp
# function (per_timestep MLP) EXACTLY except for the conv_type swap, so the comparison to the honest
# per-timestep-MLP baseline is as fair as possible. Used for AppliancesEnergy / BenzeneConcentration
# (no real timestamps -> --val_sequential_split).
# sbatch --gpus v100:1 -c 8 --mem=20GB -t 48:00:00 -p full --exclude=c0020,c0002 \
#   repro_scripts/plan_20261013/localcnn_local_multidataset.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J localcnn_local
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
OUTPUT_DIR="./output/PLAN20261013_localcnn_${DATA}"

run_mlp () {  # run_mlp <config-name> <LR>
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS \
            --num_heads 16 --d_model 128 \
            --optimizer RAdam --task regression --normalize_label \
            --model local_cnn --conv_type local --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --pool seqpool_grouped --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

for LR in 1e-4 1e-3 1e-2; do
    run_mlp "localcnn_local_LR${LR}" $LR
done
