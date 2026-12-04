#!/bin/bash
# ROCKET + InceptionTime baselines, see rocket_inception_baseline.py. Uses `tser_tsc` conda env
# (aeon + tensorflow), NOT `tser` (kept separate from the PyTorch training jobs' shared env).
# InceptionTime is a CNN ensemble -> GPU. ROCKET's kernel transform also benefits from the node's
# CPU count via n_jobs=-1, covered by -c 8 here.
# sbatch repro_scripts/plan_20261013/rocket_inception_baseline.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J rocket_inc
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=24GB
#SBATCH -t 24:00:00

DATA=$1
source ~/.bashrc
conda activate tser_tsc

python rocket_inception_baseline.py "$DATA"
