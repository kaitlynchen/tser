#!/bin/bash
# CPU-only variant of rocket_inception_baseline.sh -- InceptionTime forced to CPU in
# rocket_inception_baseline.py due to a cuDNN autotune failure on this cluster's V100 GPUs with the
# installed aeon/tensorflow version combo, so no --gpus needed here; use more CPUs instead.
# sbatch repro_scripts/plan_20261013/rocket_inception_baseline_cpu.sh <DATASET>

#SBATCH -p full
#SBATCH -J rocket_inc_cpu
#SBATCH -c 16
#SBATCH -N 1 -n 1
#SBATCH --mem=24GB
#SBATCH -t 24:00:00

DATA=$1
source ~/.bashrc
conda activate tser_tsc

python rocket_inception_baseline.py "$DATA"
