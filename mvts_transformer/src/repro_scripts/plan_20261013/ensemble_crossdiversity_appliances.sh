#!/bin/bash
# Third ensembling axis on AppliancesEnergy, for both the honest per-timestep MLP and the best LADAA
# config (attngate0_tempgrad). The existing "cv" ensembles (ensemble_appliances.sh /
# ensemble_appliances_ladaa.sh) use 5 --cv_num_folds folds x 2 seeds each, but REUSE the same 2 seeds
# (0,1) across every fold -- so init diversity is much narrower than the seed-only ensemble's 10
# distinct seeds. Here each of the 10 models gets a UNIQUE seed (0-9), crossed with its fold, so both
# diversity axes (val-split + init) are maximized simultaneously per model, not just per ensemble.
# Same total budget (10 models) as the other two axes, so directly comparable.
# sbatch repro_scripts/plan_20261013/ensemble_crossdiversity_appliances.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J ens_crossdiv
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=AppliancesEnergy
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

MLP_LR=1e-4
MLP_BASE="./output/PLAN20261013_ENSEMBLE_${DATA}"
MLP_CV_UNIQUESEED_DIR="${MLP_BASE}/cv_uniqueseed"

LADAA_BASE="./output/PLAN20261013_ENSEMBLE_LADAA_${DATA}"
LADAA_CV_UNIQUESEED_DIR="${LADAA_BASE}/cv_uniqueseed"

run_mlp () {  # run_mlp <output_subdir> <name> <extra flags...>
    OUTDIR=$1; NAME=$2; shift; shift
    python main.py --output_dir "$OUTDIR" --name "$NAME" \
        --records_file "${OUTDIR}/records.xls" \
        --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 \
        --epochs 2000 --patience 500 --lr $MLP_LR --batch_size 16 \
        --num_heads 16 --d_model 128 \
        --optimizer RAdam --task regression --normalize_label \
        --model local_cnn --conv_type per_timestep --patch_length 1 --stride 1 --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --pool seqpool_grouped --num_workers 4 "$@" > /dev/null 2>&1
}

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
        --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 --causal_mask \
        --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 \
        --relative_pos_encoding erpe_headkinds_init --attn_gate --attn_gate_init 0 \
        --lambda_temporal_grad_smooth 1e-2 "$@" > /dev/null 2>&1
}

# 5 folds x 2 models/fold, each model gets a UNIQUE seed 0-9 (fold and seed both vary, never repeat).
SEED=0
for FOLD in 0 1 2 3 4; do
    for REP in 0 1; do
        run_mlp "$MLP_CV_UNIQUESEED_DIR" "fold${FOLD}_seed${SEED}" --seed $SEED --cv_num_folds 5 --cv_fold $FOLD
        SEED=$((SEED+1))
    done
done
echo "done mlp cv_uniqueseed"

SEED=0
for FOLD in 0 1 2 3 4; do
    for REP in 0 1; do
        run_ladaa "$LADAA_CV_UNIQUESEED_DIR" "fold${FOLD}_seed${SEED}" --seed $SEED --cv_num_folds 5 --cv_fold $FOLD
        SEED=$((SEED+1))
    done
done
echo "done ladaa cv_uniqueseed"

python split_ensemble.py "$MLP_CV_UNIQUESEED_DIR" "$LADAA_CV_UNIQUESEED_DIR"
