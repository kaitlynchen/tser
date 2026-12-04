#!/bin/bash
# Promising methods from the BeijingPM25Quality round (see VAL_TEST_CORRELATION_NOTES.md 2026-10-13),
# generalized to AppliancesEnergy / BenzeneConcentration (--val_sequential_split, no real timestamps).
# Base is `combo`: seqpool_grouped + head-kinds(causal, 4:4:4:4) + reg_lambda/reg_lambda_pool=1e-2.
#   combo_reference:        combo itself (not yet run on these datasets)
#   headkinds_noncausal:    combo, drop --causal_mask
#   attngate0:               combo + --attn_gate --attn_gate_init 0 (best raw result on BeijingPM25Quality)
#   attngate0_jacobian_1e-3: + --lambda_jacobian 1e-3 (lowest-variance config found so far)
#   curvature_X:             combo + --lambda_curvature X (NEW: penalizes deviation from a linear
#                             interpolant between two C-Mixup-paired points -- see
#                             models/ts_climax.py:curvature_loss. Sweeping lambda since this is untested.)
#   attngate0_curvature:     combo + attn_gate + the best curvature lambda (filled in after the sweep;
#                             placeholder 1e-2 here, override via $2 if a better value is found first)
# All get --val_interval 1 + windowed-averaging diagnostics bundled in for free.
# sbatch repro_scripts/plan_20261013/promising_methods_multidataset.sh <DATASET> [CURVATURE_LAMBDA_FOR_ATTNGATE]

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J promising
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
CURV_LAMBDA_FOR_ATTNGATE=${2:-1e-2}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATIENCE=500
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16
fi
OUTPUT_DIR="./output/PLAN20261013_promising_${DATA}"

run () {  # run <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --val_interval 1 --lr 1e-3 --batch_size $BS \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
            --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

# NOTE: --causal_mask is NOT in the shared base above (bug found 2026-10-14: it WAS baked into the
# base, silently making "headkinds_noncausal" identical to combo_reference) -- every config below that
# should match `combo` passes --causal_mask explicitly; only headkinds_noncausal omits it.
run combo_reference                         --causal_mask
run headkinds_noncausal
run attngate0                 --causal_mask --attn_gate --attn_gate_init 0
run attngate0_jacobian_1e-3   --causal_mask --attn_gate --attn_gate_init 0 --lambda_jacobian 1e-3
run curvature_1e-3            --causal_mask --lambda_curvature 1e-3
run curvature_1e-2            --causal_mask --lambda_curvature 1e-2
run curvature_1e-1            --causal_mask --lambda_curvature 1e-1
run attngate0_curvature       --causal_mask --attn_gate --attn_gate_init 0 --lambda_curvature $CURV_LAMBDA_FOR_ATTNGATE
