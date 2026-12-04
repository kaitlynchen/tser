#!/bin/bash
# K-fold model selection for per-timestep MLP (local_cnn+seqpool_grouped) and LADAA (climax_smooth
# "combo" recipe), to replace single-split LR-sweep selection (shown this session to be unreliable --
# val/test RMSE are anti-correlated across the LR sweep on AppliancesEnergy/BenzeneConcentration).
# For each (LR, lambda_jacobian) candidate, trains 5 contiguous CV folds (--cv_num_folds 5, one seed
# per fold, folds are sequential/temporal blocks matching this dataset's single-split convention, NOT
# shuffled -- see main.py:180-195). Selection and reporting both reuse existing tools, no new code:
#   python summarize_arch.py <OUTPUT_DIR>          # per-config mean val/test RMSE across the 5 folds
#                                                   #   -> prints the val-selected config automatically
#   python split_ensemble.py <OUTPUT_DIR>/<CFG>     # for the selected CFG: per-fold test RMSE (mean,std)
#                                                   #   AND the 5-fold ensemble test RMSE
# sbatch repro_scripts/plan_20261013/kfold_select.sh <DATASET> <mlp|ladaa|ladaa_krause|ladaa_gate0> <LR> ["<JAC values>"]
# The optional 4th arg is a space-separated list of --lambda_jacobian values (default "0 1e-3"); new
# values land in the same OUTPUT_DIR under distinct CFG names, so summarize_arch.py selects across all.

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J kfold_sel
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
MODEL=$2
LR=$3
JACS=${4:-"0 1e-3"}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

case "$DATA" in
    AppliancesEnergy)           SPLIT_FLAG="--val_sequential_split"; BS=16;  PATIENCE=500; PATCH=1;  STRIDE=1 ;;
    BenzeneConcentration)       SPLIT_FLAG="--val_sequential_split"; BS=128; PATIENCE=500; PATCH=1;  STRIDE=1 ;;
    BeijingPM25Quality)         SPLIT_FLAG="--val_temporal_split";   BS=128; PATIENCE=200; PATCH=1;  STRIDE=1 ;;
    BeijingPM10Quality)         SPLIT_FLAG="--val_temporal_split";   BS=128; PATIENCE=200; PATCH=1;  STRIDE=1 ;;
    IEEEPPG)                    SPLIT_FLAG="--val_sequential_split"; BS=128; PATIENCE=500; PATCH=16; STRIDE=8 ;;
    FloodModeling1)             SPLIT_FLAG="--val_sequential_split"; BS=128; PATIENCE=500; PATCH=1;  STRIDE=1 ;;
    HouseholdPowerConsumption1) SPLIT_FLAG="--val_temporal_split";   BS=128; PATIENCE=500; PATCH=16; STRIDE=8 ;;
    *) echo "Unknown dataset $DATA"; exit 1 ;;
esac

# ladaa_krause's RBF/Krause content attention computes pairwise Q/K distances (O(T^2) memory per
# head) on top of the usual positional attention -- confirmed via a debug rerun to CUDA-OOM in
# running.py:742 (total_loss.backward()) at BS=128/T=240 on BenzeneConcentration specifically (same
# OOM failure class as the earlier --attn_gate/FloodModeling1 bug this session). Drop batch size for
# just this combo rather than for every dataset.
if [ "$MODEL" = "ladaa_krause" ] && [ "$DATA" = "BenzeneConcentration" ]; then
    BS=32
fi

OUTPUT_DIR="./output/PLAN20261013_KFOLDSELECT_${DATA}_${MODEL}"

if [ "$MODEL" = "mlp" ]; then
    MODEL_FLAGS="--num_heads 16 --d_model 128 \
        --optimizer RAdam --task regression --normalize_label \
        --model local_cnn --conv_type per_timestep --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --pool seqpool_grouped"
elif [ "$MODEL" = "ladaa" ]; then
    MODEL_FLAGS="--num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
        --where_to_add_relpos only_relpos --convit_slope 0.25 --causal_mask \
        --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20"
elif [ "$MODEL" = "ladaa_krause" ]; then
    # Same `combo` base as ladaa, but blends in Krause/RBF content attention instead of pure
    # positional-only attention: --where_to_add_relpos after_gating (blend content+positional via the
    # learnable gating_param, instead of only_relpos's zero-content-attention), --attention_type krause
    # --krause_sigma_init 1.0 --tied_qk (RBF kernel on a genuine Q=K distance, not raw dot-product/L2),
    # --head_gate --head_gate_init 0.1 (WARM start -- head_gate_init=0 gives content-attention params
    # near-zero gradient until the gate opens, a documented cold-start trap; this combo is what got
    # test RMSE 2.164 on AppliancesEnergy in headgate_krause.sh's krause_aftergating_headgate_warm,
    # vs. the hill-climb's later --attention_type L2 (no tied_qk, no head_gate, cold/absent gate) which
    # got a much worse 2.383 -- testing whether the *correct* content-attention recipe helps once run
    # through the same k-fold selection protocol as mlp/ladaa, instead of a noisy single split.
    MODEL_FLAGS="--num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
        --where_to_add_relpos after_gating --attention_type krause --krause_sigma_init 1.0 --tied_qk \
        --head_gate --head_gate_init 0.1 --convit_slope 0.25 --causal_mask \
        --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20"
elif [ "$MODEL" = "ladaa_gate0" ]; then
    # Same as ladaa, plus a ReZero-style learnable per-layer gate on the attention branch initialized
    # to exactly 0, so every layer starts as a per-timestep FFN (LADAA starts as a per-timestep MLP)
    # and only mixes across timesteps if the gate learns to open.
    MODEL_FLAGS="--num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
        --where_to_add_relpos only_relpos --convit_slope 0.25 --causal_mask \
        --attn_gate --attn_gate_init 0 \
        --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20"
elif [[ "$MODEL" =~ ^ladaa_(small|sharp|lag|reg)$ ]]; then
    # ROCKET-inspired single-change variants of `ladaa` (flags appended to the ladaa recipe; argparse
    # keeps the last occurrence, so these override it):
    #   small: ROCKET is one shallow conv layer + linear readout -> 1 layer, d_model 64, ff 128
    #   sharp: local heads ~one-hot conv taps (--convit_slope 3 vs 0.25)
    #   lag:   sharp, and local heads replaced by "lag" heads at dilated offsets 0,1,2,4,..,64
    #          (ROCKET's exponential dilations), keeping a few ema/window/cummean heads
    #   reg:   dropout 0.3 (vs 0.1) + global L2 weight decay 1e-3 (vs none)
    case "$MODEL" in
        ladaa_small) EXTRA="--num_layers 1 --d_model 64 --dim_feedforward 128" ;;
        ladaa_sharp) EXTRA="--convit_slope 3" ;;
        ladaa_lag)   EXTRA="--convit_slope 3 --head_kinds lag:8,ema:4,window:2,cummean:2" ;;
        ladaa_reg)   EXTRA="--dropout 0.3 --global_reg --l2_reg 1e-3" ;;
    esac
    MODEL_FLAGS="--num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention \
        --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
        --relative_pos_encoding erpe_headkinds_init --head_kinds local:4,ema:4,window:4,cummean:4 \
        --where_to_add_relpos only_relpos --convit_slope 0.25 --causal_mask \
        --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 \
        --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 $EXTRA"
elif [ "$MODEL" = "tst" ]; then
    # Zerveas-TST-equivalent recipe from tst_honest.sh (plain learnable absolute pos-enc, dot-product
    # content attention, no relative pos-enc, default pooling), plus --normalize_label as for mlp/ladaa.
    MODEL_FLAGS="--num_layers 3 --num_heads 8 --d_model 128 --dim_feedforward 256 \
        --optimizer RAdam --task regression --normalize_label \
        --model climax_smooth --pos_encoding learnable --patch_length $PATCH --stride $STRIDE --smooth_attention"
else
    echo "Unknown model $MODEL (use mlp|ladaa|ladaa_krause|ladaa_gate0|ladaa_{small,sharp,lag,reg}|tst)"; exit 1
fi

mkdir -p "$OUTPUT_DIR"
for JAC in $JACS; do
    CFG="LR${LR}_jac${JAC}"
    RUN_OUTDIR="${OUTPUT_DIR}/${CFG}"
    RECORDS="${OUTPUT_DIR}/${CFG}.xls"
    for FOLD in 0 1 2 3 4; do
        python main.py --output_dir "$RUN_OUTDIR" --seed 0 --name "fold${FOLD}" \
            --records_file "$RECORDS" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 $SPLIT_FLAG \
            --cv_num_folds 5 --cv_fold $FOLD \
            --epochs 2000 --patience $PATIENCE --val_interval 1 --lr $LR --batch_size $BS \
            $MODEL_FLAGS --lambda_jacobian $JAC --num_workers 4 > /dev/null 2> "${OUTPUT_DIR}/${CFG}_fold${FOLD}.err"
        echo "$CFG fold$FOLD exit $?"
    done
    echo "done $CFG"
done
