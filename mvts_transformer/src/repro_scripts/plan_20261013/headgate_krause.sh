#!/bin/bash
# Tests two new ideas on top of the `combo` head-kinds recipe (seqpool_grouped + head-kinds causal +
# reg_lambda/reg_lambda_pool=1e-2), on AppliancesEnergy, where the honest MLP baseline (2.055) beats
# every LADAA variant tried so far (best so far: attngate0+curvature at 2.260 -- see
# VAL_TEST_CORRELATION_NOTES.md 2026-10-19):
#
#   (1) --head_gate: one learnable scalar PER HEAD-KIND (local/ema/window/cummean), shared across
#       layers, gating that kind's attn@V output before the heads are merged. Unlike --attn_gate (one
#       scalar for the WHOLE attention branch per layer), this lets the model shut off just the kinds
#       of cross-timestep dependency that don't pay for themselves on this dataset, rather than an
#       all-or-nothing switch. See --head_gate in options.py / models/ts_climax.py.
#   (2) krause/L2 content attention + --where_to_add_relpos after_gating: adds back a (learnable,
#       per-head) blend between content-based attention (RBF kernel on Q/K distance, bounded/smoother
#       than dot-product) and the head-kinds positional structure, instead of only_relpos (zero content
#       attention). Based on repro_scripts/exp_20260107/oversmoothing_baseline_krause.sh, which did
#       notably better than per-timestep MLP on AppliancesEnergy under the old leaked "test_best" setup.
#
# head_gate_init=0 means the WHOLE attention branch gets zero gradient into its content-attention
# params (krause_sigma, gating_param, Q/K/V) until the gate itself opens a bit (verified this is a
# real effect, not a bug -- standard ReZero dynamic: d(loss)/d(gate) is well-defined and nonzero even
# when the gate is 0, but downstream params only start getting gradient once gate != 0). So for the
# krause+after_gating combo we also try head_gate_init=0.1 to avoid a cold start where content
# attention has to wait for the gate before it can learn anything.
#
# sbatch repro_scripts/plan_20261013/headgate_krause.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J headgate_krause
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 24:00:00

DATA=AppliancesEnergy
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=16; PATIENCE=500
OUTPUT_DIR="./output/PLAN20261013_headgate_krause_${DATA}"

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
            --convit_slope 0.25 --causal_mask \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

# (1) Per-head-kind gate alone, and combined with the existing (whole-branch) attn_gate.
run head_gate0                     --where_to_add_relpos only_relpos --head_gate --head_gate_init 0
run head_gate0_attngate0           --where_to_add_relpos only_relpos --head_gate --head_gate_init 0 --attn_gate --attn_gate_init 0

# (2) Krause content attention + after_gating (adds back content attention, blended per-head with
# the head-kinds positional structure via the existing learnable gating_param).
run krause_aftergating             --where_to_add_relpos after_gating --attention_type krause --krause_sigma_init 1.0 --tied_qk

# (2) + per-head-kind gate on top, with a cold (0) and warm (0.1) start.
run krause_aftergating_headgate0        --where_to_add_relpos after_gating --attention_type krause --krause_sigma_init 1.0 --tied_qk --head_gate --head_gate_init 0
run krause_aftergating_headgate_warm    --where_to_add_relpos after_gating --attention_type krause --krause_sigma_init 1.0 --tied_qk --head_gate --head_gate_init 0.1

python summarize_arch.py "$OUTPUT_DIR"
