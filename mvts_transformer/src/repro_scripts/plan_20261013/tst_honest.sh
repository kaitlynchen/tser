#!/bin/bash
# Honest Zerveas-TST-equivalent baseline (see repro_scripts/repro_tst/repro_tst.sh, which used
# --val_pattern TEST). This mirrors that script's architecture (climax_smooth, plain --pos_encoding
# learnable, no relative_pos_encoding, default pool=linear) but with genuine held-out (temporal) val
# and a real LR sweep selected on val, instead of a single hardcoded LR picked via test leakage.
# sbatch repro_scripts/plan_20261013/tst_honest.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J tst_honest
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/PLAN20261013_TST_honest_${DATA}"

run () {  # run <config-name> <LR>
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience 500 --lr $LR --batch_size 128 \
            --num_layers 3 --num_heads 8 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression \
            --model climax_smooth --pos_encoding learnable --patch_length 1 --stride 1 --smooth_attention \
            --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

for LR in 1e-4 1e-3 1e-2; do
    run "tst_LR${LR}" $LR
done
