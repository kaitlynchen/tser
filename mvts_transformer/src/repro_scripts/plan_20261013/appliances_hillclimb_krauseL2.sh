#!/bin/bash
# AppliancesEnergy LADAA hill-climb, round 4: Krause-style content attention swap on top of the best
# recipe found in rounds 1-3 (r2_baseX_jac1e-3: non-causal + reg_lambda(_pool)=1e-3 +
# lambda_jacobian=1e-3, test RMSE 2.149). Per user instruction, swaps exactly these 4 flags (keeping
# everything else -- head_kinds, convit_slope, reg lambdas, attn_gate, lambda_temporal_grad_smooth,
# lambda_jacobian -- unchanged):
#   --where_to_add_abspos before_pool_concat -> start_concat
#   --attention_type dot (default, unset)    -> L2
#   --where_to_add_relpos before (default, unset) -> after_gating
#   --pos_encoding learnable_sin_init (unchanged)
# attention_type=L2 computes content attention from negative squared L2 distance between q/k instead
# of a dot product; where_to_add_relpos=after_gating blends softmax(content attn) with
# softmax(position/relative bias) via a learnable per-head sigmoid gate (self.gating_param, see
# models/ts_climax.py:1966/2093-2099) -- this gating mechanism is generic (not krause-specific; krause
# additionally does a hard top-k sparsification that this config does NOT use), confirmed by reading
# the Attention_Rel_Scl.forward code before running.
# sbatch repro_scripts/plan_20261013/appliances_hillclimb_krauseL2.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J appl_hc_krause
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

for SEED in 0 1 2; do
    python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "r4_krauseL2_seed${SEED}" \
        --records_file "${OUTPUT_DIR}/r4_krauseL2.xls" \
        --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
        --epochs 2000 --patience 500 --val_interval 1 --lr 1e-3 --batch_size 16 \
        --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos start_concat \
        --attention_type L2 --where_to_add_relpos after_gating \
        --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 \
        --pool seqpool_grouped --reg_lambda_pool 1e-3 --reg_lambda 1e-3 --num_workers 4 \
        --relative_pos_encoding erpe_headkinds_init --attn_gate --attn_gate_init 0 \
        --lambda_temporal_grad_smooth 1e-2 --lambda_jacobian 1e-3 > /dev/null 2>&1
done
echo "done r4_krauseL2"
