#!/bin/bash
# Diagnostic for the "does smoothness regularization prevent LADAA from learning a sharp
# last-timestep pooling spike on BenzeneConcentration" question: combo_reference but with
# --reg_lambda 0 --reg_lambda_pool 0 (the honest MLP baseline never sets these; the LADAA
# `combo` recipe bakes in 1e-2/1e-2, which penalizes exactly the kind of sharp one-hot pooling
# weight a last-timestep "nowcast" solution needs -- see running.py:pool_regularizer, l2smooth
# default, and running.py line 671 for the analogous content-attention smoothness term).
# sbatch repro_scripts/plan_20261013/benzene_noreg_diagnostic.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J benz_noreg
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA="BenzeneConcentration"
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

OUTPUT_DIR="./output/PLAN20261013_promising_${DATA}"
CFG="combo_noreg"
for SEED in 0 1 2; do
    python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
        --records_file "${OUTPUT_DIR}/${CFG}.xls" \
        --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
        --epochs 2000 --patience 500 --val_interval 1 --lr 1e-3 --batch_size 128 \
        --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
        --where_to_add_relpos only_relpos --convit_slope 0.25 --causal_mask \
        --pool seqpool_grouped --reg_lambda_pool 0 --reg_lambda 0 --num_workers 4 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 > /dev/null 2>&1
done
echo "done $CFG"
