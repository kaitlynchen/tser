#!/bin/bash
# Corrective re-run: promising_methods_multidataset.sh originally had --causal_mask baked into its
# shared run() base, so its "headkinds_noncausal" config was silently identical to combo_reference
# (bug found 2026-10-14). Fixed in that script going forward; this just redoes headkinds_noncausal
# correctly (without --causal_mask) for a dataset where the buggy job already moved past it.
# sbatch repro_scripts/plan_20261013/headkinds_noncausal_fixup.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J hk_noncausal_fix
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATIENCE=500
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16
fi
OUTPUT_DIR="./output/PLAN20261013_promising_${DATA}"

for SEED in 0 1 2; do
    python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "headkinds_noncausal_seed${SEED}" \
        --records_file "${OUTPUT_DIR}/headkinds_noncausal.xls" \
        --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
        --epochs 2000 --patience $PATIENCE --val_interval 1 --lr 1e-3 --batch_size $BS \
        --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
        --where_to_add_relpos only_relpos --convit_slope 0.25 \
        --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 > /dev/null 2>&1
done
echo "done headkinds_noncausal (fixed)"
