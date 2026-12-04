#!/bin/bash
# AppliancesEnergy LADAA hill-climb, round 3: ensembling with the best new single-model recipe found
# in rounds 1-2 (r2_baseX_jac1e-3: non-causal + reg_lambda(_pool)=1e-3 + lambda_jacobian=1e-3, test
# RMSE 2.149, statistically tied with the historic attngate0_tempgrad causal recipe's 2.146). Same
# two ensembling axes as ensemble_appliances_ladaa.sh for direct comparability against its results
# (LADAA seed-only 2.111, LADAA CV-fold 1.936, MLP CV-fold 1.861 -- the best number found anywhere on
# this dataset so far), but WITHOUT --topk_ensemble_sizes/--topk_window_sizes (confirmed via main.py:
# these only ever write a separate diagnostic JSON, never touch the test_predictions.npz that
# split_ensemble.py reads, so dropping them is a pure simplification per the user's request) and
# WITHOUT the "combined" (seed+split union) variant, also per the user's request.
# sbatch repro_scripts/plan_20261013/appliances_hillclimb_ensemble.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J appl_hc_ens
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=AppliancesEnergy
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BASE_OUTPUT="./output/PLAN20261013_HILLCLIMB_ENSEMBLE_${DATA}"
SEEDS_DIR="${BASE_OUTPUT}/seeds"
CV_DIR="${BASE_OUTPUT}/cv"

run_ladaa () {  # run_ladaa <output_subdir> <name> <extra flags...>
    OUTDIR=$1; NAME=$2; shift; shift
    python main.py --output_dir "$OUTDIR" --name "$NAME" \
        --records_file "${OUTDIR}/records.xls" \
        --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 \
        --epochs 2000 --patience 500 --val_interval 1 --lr 1e-3 --batch_size 16 \
        --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 \
        --pool seqpool_grouped --reg_lambda_pool 1e-3 --reg_lambda 1e-3 --num_workers 4 \
        --relative_pos_encoding erpe_headkinds_init --attn_gate --attn_gate_init 0 \
        --lambda_temporal_grad_smooth 1e-2 --lambda_jacobian 1e-3 "$@" > /dev/null 2>&1
}

# (1) Seed-only ensemble: fixed sequential val split, 10 different seeds.
for SEED in 0 1 2 3 4 5 6 7 8 9; do
    run_ladaa "$SEEDS_DIR" "seed${SEED}" --seed $SEED --val_sequential_split
done
echo "done seeds"

# (2) Split-diversity ensemble: 5 contiguous CV folds as val, 2 seeds each (10 models total, matched budget).
for FOLD in 0 1 2 3 4; do
    for SEED in 0 1; do
        run_ladaa "$CV_DIR" "fold${FOLD}_seed${SEED}" --seed $SEED --cv_num_folds 5 --cv_fold $FOLD
    done
done
echo "done cv"

python split_ensemble.py "$SEEDS_DIR" "$CV_DIR"
