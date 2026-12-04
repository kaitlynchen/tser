#!/bin/bash

# ============================= USAGE ==============================
# LADAA head-specialisation experiments (RESEARCH_PLAN_20260928.md, part C).
# sbatch repro_scripts/headkinds_sweep.sh <DATASET>
# Deliberately does NOT pass --local_mask (a value of 0 restricts attention to the diagonal).
# Summarize with: python summarize_arch.py output/ARCH_<DATASET>_headkinds

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J headkinds
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 72:00:00

DATA=$1
SEEDS=${SEEDS:-"0 1 2"}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; EPOCHS=300; PATIENCE=50; SPLIT=""
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16; EPOCHS=1000; PATIENCE=150; SPLIT="--val_sequential_split"
fi
OUTPUT_DIR="./output/ARCH_${DATA}_headkinds"

run () {  # run <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in $SEEDS; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 $SPLIT \
            --epochs $EPOCHS --patience $PATIENCE --lr 1e-3 --batch_size $BS \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_multihead --reg_lambda_pool 0 --reg_lambda 0 --num_workers 4 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run convalibi_noncausal   --relative_pos_encoding erpe_convalibi_init
run convalibi_causal      --relative_pos_encoding erpe_convalibi_init --causal_mask
run hk_local8_ema8        --relative_pos_encoding erpe_headkinds_init --head_kinds local:8,ema:8 --causal_mask
run hk_mixed_4_6_4_2      --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:6,window:4,cummean:2 --causal_mask
run hk_mixed_2_8_4_2      --relative_pos_encoding erpe_headkinds_init --head_kinds local:2,ema:8,window:4,cummean:2 --causal_mask
run hk_mixed_4_4_4_4      --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 --causal_mask
