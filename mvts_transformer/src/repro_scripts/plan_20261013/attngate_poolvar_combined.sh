#!/bin/bash
# Follow-up: do attn_gate (best raw K=1 result, 57.85+/-0.85, no benefit from windowed averaging) and
# pool_reg_type=variance at high lambda (worse raw K=1, but best windowed result, 57.33 @ W20) stack
# when combined? Also pushes reg_lambda_pool higher still (lam30) to see if the windowed-benefit trend
# continues. Base is `combo` (seqpool_grouped + head-kinds(causal) + reg_lambda/reg_lambda_pool=1e-2),
# see ../combo_sweep.sh and headkinds_attngate.sh / poolvar_jacobian.sh in this folder.
# sbatch repro_scripts/plan_20261013/attngate_poolvar_combined.sh <DATASET>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J attngate_poolvar
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser
OUTPUT_DIR="./output/PLAN20261013_attngate_poolvar_${DATA}"

run () {  # run <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_temporal_split \
            --epochs 2000 --patience 200 --val_interval 1 --lr 1e-3 --batch_size 128 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention --causal_mask \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
            --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_grouped --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run poolvar_lam30                        --reg_lambda_pool 30 --pool_reg_type variance
run attngate0_poolvar_lam10  --attn_gate --attn_gate_init 0 --reg_lambda_pool 10 --pool_reg_type variance
