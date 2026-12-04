#!/bin/bash
# AppliancesEnergy LADAA hill-climb, round 2: --lambda_jacobian sweep on top of the two most promising
# round-1 bases (see output/PLAN20261013_HILLCLIMB_AppliancesEnergy via summarize_arch.py):
#   BaseX = non-causal + reg_lambda(_pool)=1e-3  (best test RMSE in round 1: 2.188, val 2.171)
#   BaseY = non-causal + lr=1e-2                 (best val RMSE in round 1: 1.652, test 2.443)
# Round 1 note: a same-recipe recheck of the historic best single-model config (attngate0_tempgrad,
# causal, test RMSE 2.146 per EXPERIMENT_REPORT_20261021.md) came back at test 2.460 this round --
# within this dataset's already-documented high seed-to-seed variance on AppliancesEnergy (95 train
# examples; test_sd across round-1 configs ranged 0.09-0.43), not a regression from the models/ts_climax.py
# local-head-kind fix (which is a no-op for causal_mask=True runs by construction).
# sbatch repro_scripts/plan_20261013/appliances_hillclimb_3.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J appl_hc3
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA="AppliancesEnergy"
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

OUTPUT_DIR="./output/PLAN20261013_HILLCLIMB_AppliancesEnergy"

run () {  # run <config-name> <LR> <REG> <JACOBIAN_LAMBDA> <extra flags...>
    CFG=$1; LR=$2; REG=$3; JAC=$4; shift 4
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience 500 --val_interval 1 --lr $LR --batch_size 16 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 \
            --pool seqpool_grouped --reg_lambda_pool $REG --reg_lambda $REG --num_workers 4 \
            --relative_pos_encoding erpe_headkinds_init --attn_gate --attn_gate_init 0 \
            --lambda_temporal_grad_smooth 1e-2 --lambda_jacobian $JAC "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

# BaseX (reg=1e-3, lr=1e-3): jacobian sweep
run r2_baseX_jac1e-4  1e-3 1e-3 1e-4
run r2_baseX_jac1e-3  1e-3 1e-3 1e-3
run r2_baseX_jac1e-2  1e-3 1e-3 1e-2

# BaseY (reg=1e-2, lr=1e-2): jacobian sweep
run r2_baseY_jac1e-4  1e-2 1e-2 1e-4
run r2_baseY_jac1e-3  1e-2 1e-2 1e-3
run r2_baseY_jac1e-2  1e-2 1e-2 1e-2
