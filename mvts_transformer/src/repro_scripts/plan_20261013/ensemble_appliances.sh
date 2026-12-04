#!/bin/bash
# Tests whether averaging predictions across independently-trained models reduces test variance on
# AppliancesEnergy's honest per-timestep-MLP+grouped baseline (LR=1e-4, see honest_baselines_multidataset.sh
# -- single-model test RMSE 2.055, averaged over 3 seeds with a FIXED sequential val split).
# Two ensembling axes, same model/hyperparams, same total budget (10 models each):
#   seeds/  10 different seeds, same fixed --val_sequential_split (pure seed-noise averaging)
#   cv/     5 contiguous --cv_num_folds folds x 2 seeds each (seed noise + val-split diversity)
# Each main.py run auto-saves its best-checkpoint test predictions to <run_dir>/predictions/test_predictions.npz
# (never uses TEST for checkpoint selection). split_ensemble.py averages these within a directory and reports
# ensemble RMSE vs. individual-member RMSE/std -- see its docstring for why this is leakage-free.
# sbatch repro_scripts/plan_20261013/ensemble_appliances.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J ens_appliances
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=AppliancesEnergy
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

LR=1e-4
BASE_OUTPUT="./output/PLAN20261013_ENSEMBLE_${DATA}"
SEEDS_DIR="${BASE_OUTPUT}/seeds"
CV_DIR="${BASE_OUTPUT}/cv"
COMBINED_DIR="${BASE_OUTPUT}/combined"

run_mlp () {  # run_mlp <output_subdir> <name> <extra flags...>
    OUTDIR=$1; NAME=$2; shift; shift
    python main.py --output_dir "$OUTDIR" --name "$NAME" \
        --records_file "${OUTDIR}/records.xls" \
        --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 \
        --epochs 2000 --patience 500 --lr $LR --batch_size 16 \
        --num_heads 16 --d_model 128 \
        --optimizer RAdam --task regression --normalize_label \
        --model local_cnn --conv_type per_timestep --patch_length 1 --stride 1 --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --pool seqpool_grouped --num_workers 4 "$@" > /dev/null 2>&1
}

# (1) Seed-only ensemble: fixed sequential val split, 10 different seeds.
for SEED in 0 1 2 3 4 5 6 7 8 9; do
    run_mlp "$SEEDS_DIR" "seed${SEED}" --seed $SEED --val_sequential_split
done
echo "done seeds"

# (2) Split-diversity ensemble: 5 contiguous CV folds as val, 2 seeds each (10 models total, matched budget).
for FOLD in 0 1 2 3 4; do
    for SEED in 0 1; do
        run_mlp "$CV_DIR" "fold${FOLD}_seed${SEED}" --seed $SEED --cv_num_folds 5 --cv_fold $FOLD
    done
done
echo "done cv"

# (3) Combined: union of both sets of runs (20 models), via symlinks so split_ensemble.py's one-level glob picks them up.
mkdir -p "$COMBINED_DIR"
for d in "$SEEDS_DIR"/*/ "$CV_DIR"/*/; do
    ln -sf "$(realpath "$d")" "$COMBINED_DIR/$(basename "$d")"
done
echo "done combined (symlinked)"

python split_ensemble.py "$SEEDS_DIR" "$CV_DIR" "$COMBINED_DIR"
