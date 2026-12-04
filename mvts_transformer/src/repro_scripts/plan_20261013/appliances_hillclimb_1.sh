#!/bin/bash
# AppliancesEnergy LADAA hill-climb, round 1a: causal_mask on/off + batch_size + convit_slope.
# Base recipe = attngate0_tempgrad (best known single-model LADAA, test RMSE 2.146, see
# tempgrad_parametric.sh / ensemble_appliances_ladaa.sh), minus --topk_ensemble_sizes/--topk_window_sizes
# (confirmed in main.py these only write a separate diagnostic JSON, never affect the single-model
# test RMSE written to records.xls -- dropping them is a pure simplification, no effect on results).
# Non-causal configs benefit from the models/ts_climax.py fix (this session) making erpe_headkinds_init's
# "local" head-kind offsets symmetric around 0 when --causal_mask is NOT set (previously always
# past/present-only, 0..n-1, regardless of masking -- an unintended one-sided bias with no causal
# justification once the global causal mask is removed). Causal configs are byte-identical to before
# the fix (gated on self.causal_mask), included here only as a sanity recheck, not because we expect
# any change.
# sbatch repro_scripts/plan_20261013/appliances_hillclimb_1.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J appl_hc1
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

run () {  # run <config-name> <LR> <BS> <CONVIT_SLOPE> <REG> <GATE_INIT> <extra flags...>
    CFG=$1; LR=$2; BS=$3; SLOPE=$4; REG=$5; GATE=$6; shift 6
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience 500 --val_interval 1 --lr $LR --batch_size $BS \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope $SLOPE \
            --pool seqpool_grouped --reg_lambda_pool $REG --reg_lambda $REG --num_workers 4 \
            --relative_pos_encoding erpe_headkinds_init --attn_gate --attn_gate_init $GATE \
            --lambda_temporal_grad_smooth 1e-2 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run r1_noncausal_base      1e-3 16 0.25 1e-2 0
run r1_causal_base_recheck 1e-3 16 0.25 1e-2 0 --causal_mask
run r1_noncausal_bs8       1e-3 8  0.25 1e-2 0
run r1_noncausal_bs32      1e-3 32 0.25 1e-2 0
run r1_noncausal_slope1.0  1e-3 16 1.0  1e-2 0
run r1_causal_slope1.0     1e-3 16 1.0  1e-2 0 --causal_mask
