#!/bin/bash
# ROCKET / InceptionTime / XGBoost on the same 5 CV folds as kfold_select.sh -- see kfold_baselines.py.
# CPU-only (InceptionTime is forced off GPU, see rocket_inception_baseline.py).
# sbatch repro_scripts/plan_20261013/kfold_baselines.sh <DATASET> <rocket|inception|xgboost> <CFG> ["<FOLDS>"]
# Then: python summarize_arch.py output/PLAN20261013_KFOLDSELECT_<DATASET>_<MODEL>
#       python split_ensemble.py output/PLAN20261013_KFOLDSELECT_<DATASET>_<MODEL>/<CFG>

#SBATCH -p full
#SBATCH -J kfold_base
#SBATCH -c 16
#SBATCH -N 1 -n 1
#SBATCH --mem=32GB
#SBATCH -t 48:00:00

DATA=$1; MODEL=$2; CFG=$3; FOLDS=${4:-"0 1 2 3 4"}
if [ "$MODEL" = "xgboost" ]; then ENV=tser; else ENV=tser_tsc; fi
export CUDA_VISIBLE_DEVICES=""
/home/fs01/jyf6/miniconda3/envs/$ENV/bin/python kfold_baselines.py "$DATA" "$MODEL" "$CFG" $FOLDS
echo "EXIT $?"
