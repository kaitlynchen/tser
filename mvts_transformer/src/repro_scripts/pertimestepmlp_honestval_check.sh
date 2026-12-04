#!/bin/bash
# Companion to pertimestepmlp_final.sh (which uses --val_pattern TEST, i.e. checkpoint selection
# leaks the test set), and to ladaa_final_recipe_check.sh. Same hyperparameters as
# pertimestepmlp_final.sh but with genuine held-out validation (temporal split), for a fair
# comparison point against the LADAA recipe-check job.
# sbatch repro_scripts/pertimestepmlp_honestval_check.sh <DATASET>
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J mlp_honestval
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00
DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATCH=1; STRIDE=1
if [ "$DATA" = "AppliancesEnergy" ]; then BS=16
elif [ "$DATA" = "IEEEPPG" ]; then PATCH=4; STRIDE=4
elif [ "$DATA" = "LiveFuelMoistureContent" ]; then PATCH=8; STRIDE=4
fi
if [ "$DATA" = "AppliancesEnergy" ]; then LR=1e-2
elif [ "$DATA" = "BeijingPM10Quality" ]; then LR=1e-4
elif [ "$DATA" = "BeijingPM25Quality" ]; then LR=1e-4
elif [ "$DATA" = "BenzeneConcentration" ]; then LR=1e-3
elif [ "$DATA" = "IEEEPPG" ]; then LR=1e-4
elif [ "$DATA" = "LiveFuelMoistureContent" ]; then LR=1e-4
fi

OUTPUT_DIR="./output/pertimestepmlp_honestval"
OUTPUT_FILE="${DATA}_per_timestep_HONESTVAL"
for SEED in 0 1 2
do
    python main.py --output_dir "$OUTPUT_DIR" \
        --seed $SEED --name "${OUTPUT_FILE}_seed${SEED}" \
        --records_file "${OUTPUT_DIR}/${OUTPUT_FILE}.xls" \
        --data_dir $DATA_DIR --data_class tsra \
        --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
        --epochs 2000 --patience 200 \
        --lr $LR --batch_size $BS \
        --num_heads 16 --d_model 128 \
        --optimizer RAdam --task regression --normalize_label \
        --model local_cnn --conv_type per_timestep \
        --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --pool seqpool_multihead > /dev/null 2>&1
done
echo "done"
