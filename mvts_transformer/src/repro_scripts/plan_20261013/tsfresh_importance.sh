#!/bin/bash
# Permutation-importance analysis for the tsfresh+HGB baseline, CPU-only.
# sbatch repro_scripts/plan_20261013/tsfresh_importance.sh <DATASET>

#SBATCH -p full
#SBATCH -J tsf_imp
#SBATCH -c 16
#SBATCH -N 1 -n 1
#SBATCH --mem=16GB
#SBATCH -t 4:00:00

DATA=$1
source ~/.bashrc
conda activate tser

python tsfresh_importance.py "$DATA" --top_n 15
