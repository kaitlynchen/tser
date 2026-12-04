#!/bin/bash
# Completes promising_methods_multidataset.sh BenzeneConcentration (job 955639 hit the 48h SLURM time
# limit after 5/8 configs: combo_reference, headkinds_noncausal, attngate0, attngate0_jacobian_1e-3,
# curvature_1e-3 all done). Runs just the remaining 3: curvature_1e-2, curvature_1e-1, attngate0_curvature.
# Longer time limit (72h) since each config takes ~3+ hours here (long sequence, val_interval=1).
# sbatch repro_scripts/plan_20261013/promising_benzene_remainder.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J promising_rest
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 72:00:00

DATA=BenzeneConcentration
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATIENCE=500
OUTPUT_DIR="./output/PLAN20261013_promising_${DATA}"

run () {  # run <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --val_interval 1 --lr 1e-3 --batch_size $BS \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
            --where_to_add_relpos only_relpos --convit_slope 0.25 \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run curvature_1e-2      --causal_mask --lambda_curvature 1e-2
run curvature_1e-1      --causal_mask --lambda_curvature 1e-1
run attngate0_curvature --causal_mask --attn_gate --attn_gate_init 0 --lambda_curvature 1e-2
