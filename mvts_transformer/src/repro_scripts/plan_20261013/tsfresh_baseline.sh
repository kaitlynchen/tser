#!/bin/bash
# tsfresh features + Ridge/HGB baseline, CPU-only (no GPU needed for feature extraction or sklearn
# models). See tsfresh_baseline.py for the honest train/val/test protocol (mirrors
# honest_baselines_multidataset.sh's val split convention).
# sbatch repro_scripts/plan_20261013/tsfresh_baseline.sh <DATASET>

#SBATCH -p full
#SBATCH -J tsfresh_base
#SBATCH -c 16
#SBATCH -N 1 -n 1
#SBATCH --mem=32GB
#SBATCH -t 24:00:00

DATA=$1
source ~/.bashrc
conda activate tser

python tsfresh_baseline.py "$DATA"
