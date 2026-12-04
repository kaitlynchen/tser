#!/bin/bash
# Combines the confirmed wins so far on BeijingPM25Quality: only_reg (reg_lambda/reg_lambda_pool),
# seqpool_grouped pooling, and the local:4,ema:4,window:4,cummean:4 head-kinds mix (causal mask
# required). All configs also get --val_interval 1 + a small top-K/windowed prediction-averaging
# diagnostic bundled in for free (see val_test_correlation work), to check whether checkpoint
# averaging stacks with the architecture change. One-at-a-time ablation from the `combo` baseline:
# LR, L1, and the (cheap, Jacobian-equivalent) input-gradient regularizer each varied once.
# sbatch repro_scripts/combo_sweep.sh <DATASET>
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J combo_sweep
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00
DATA=$1
SEEDS=${SEEDS:-"0 1 2"}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/ARCH_COMBO_${DATA}"

run () {  # run <config-name> <LR> <L1> <extra flags...>
    CFG=$1; LR=$2; L1=$3; shift 3
    for SEED in $SEEDS; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience 200 --val_interval 1 --lr $LR --l1_reg $L1 --batch_size 128 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 --causal_mask \
            --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run combo             1e-3 0
run combo_lr3e-4       3e-4 0
run combo_l1_1e-4      1e-3 1e-4
run combo_inputgrad_lo 1e-3 0 --lambda_input_grad 1e-3
run combo_inputgrad_hi 1e-3 0 --lambda_input_grad 1e-2
