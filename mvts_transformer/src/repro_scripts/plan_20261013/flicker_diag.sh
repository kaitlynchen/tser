#!/bin/bash
# BenzeneConcentration val-flicker diagnostic (see flicker_diag.py). Runs each "<LR> <const|cos>" spec
# sequentially for one model. sbatch repro_scripts/plan_20261013/flicker_diag.sh <mlp|ladaa> "<LR>:<sched> ..." [EPOCHS]
#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J flicker
#SBATCH --gpus v100:1
#SBATCH -c 4
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00
M=$1; SPECS=$2; EP=${3:-600}
for S in $SPECS; do
    LR=${S%%:*}; SCH=${S##*:}
    /home/fs01/jyf6/miniconda3/envs/tser/bin/python flicker_diag.py $M $LR $SCH $EP output/FLICKER_DIAG/${M}_LR${LR}_${SCH}.jsonl 2> output/FLICKER_DIAG/${M}_LR${LR}_${SCH}.err
    echo "$M $LR $SCH exit $?"
done
