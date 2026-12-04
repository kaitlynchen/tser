#!/bin/bash
# Focused follow-up on the AppliancesEnergy arch_sweep.sh / headkinds_sweep.sh winners, for a second
# (larger) dataset. Only the configs that looked promising, each x SEEDS.
# sbatch repro_scripts/arch_focused_sweep.sh <DATASET> pool     (baseline seqpool_multihead vs seqpool_grouped, start_concat)
# sbatch repro_scripts/arch_focused_sweep.sh <DATASET> headkinds (convalibi_noncausal baseline vs local:4,ema:4,window:4,cummean:4)
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J arch_focused
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00
DATA=$1
GROUP=$2
SEEDS=${SEEDS:-"0 1 2"}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; EPOCHS=300; PATIENCE=50; SPLIT=""
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16; EPOCHS=2000; PATIENCE=200; SPLIT="--val_sequential_split"
fi
OUTPUT_DIR="./output/ARCH_FOCUSED_${DATA}_${GROUP}"

run () {
    CFG=$1; shift
    for SEED in $SEEDS; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 $SPLIT \
            --epochs $EPOCHS --patience $PATIENCE --lr 1e-3 --batch_size $BS \
            --optimizer RAdam --task regression --normalize_label --num_workers 4 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

if [ "$GROUP" = "pool" ]; then
    run baseline_multihead --model local_cnn --conv_type per_timestep --num_layers 3 --num_heads 16 --d_model 256 \
        --patch_length 1 --stride 1 --smooth_attention --pos_encoding learnable_sin_init \
        --pool seqpool_multihead --where_to_add_abspos start_concat
    run grouped --model local_cnn --conv_type per_timestep --num_layers 3 --num_heads 16 --d_model 256 \
        --patch_length 1 --stride 1 --smooth_attention --pos_encoding learnable_sin_init \
        --pool seqpool_grouped --where_to_add_abspos start_concat
elif [ "$GROUP" = "headkinds" ]; then
    run convalibi_noncausal --model climax_smooth --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --patch_length 1 --stride 1 --smooth_attention --pos_encoding learnable_sin_init \
        --where_to_add_abspos before_pool_concat --relative_pos_encoding erpe_convalibi_init \
        --where_to_add_relpos only_relpos --convit_slope 0.25 --pool seqpool_multihead
    run hk_mixed_4_4_4_4 --model climax_smooth --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --patch_length 1 --stride 1 --smooth_attention --pos_encoding learnable_sin_init \
        --where_to_add_abspos before_pool_concat --relative_pos_encoding erpe_headkinds_init \
        --head_kinds local:4,ema:4,window:4,cummean:4 --causal_mask \
        --where_to_add_relpos only_relpos --convit_slope 0.25 --pool seqpool_multihead
else
    echo "unknown group $GROUP"; exit 1
fi
