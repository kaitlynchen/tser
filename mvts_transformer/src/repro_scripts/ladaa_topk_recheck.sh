#!/bin/bash
# Rerun of the LADAA val/test-correlation + top-K/windowed prediction-averaging dry run
# (VAL_TEST_CORRELATION_NOTES.md), now WITHOUT the --local_mask 0 bug (see "Correction 2026-09-28").
# sbatch repro_scripts/ladaa_topk_recheck.sh <DATASET>
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J ladaa_recheck
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00
DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/TOPK_RECHECK_${DATA}"
python main.py --output_dir "$OUTPUT_DIR" \
    --seed 0 --name "topk_recheck_LR=1e-3_SLOPE=0.25" \
    --records_file "${OUTPUT_DIR}/topk_recheck.xls" \
    --data_dir $DATA_DIR --data_class tsra \
    --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
    --epochs 2000 --patience 500 --val_interval 1 \
    --lr 1e-3 --batch_size 16 \
    --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
    --optimizer RAdam --task regression \
    --model climax_smooth --patch_length 1 --stride 1 --smooth_attention --normalize_label \
    --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
    --relative_pos_encoding erpe_convalibi_init --where_to_add_relpos only_relpos --convit_slope 0.25 \
    --pool seqpool_multihead --num_workers 4 \
    --topk_ensemble_sizes 1 3 5 10 20 30 50 75 100 150 200 \
    --topk_window_sizes 5 10 20 30 50 75 100 150 200
