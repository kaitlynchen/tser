#!/bin/bash

# ============================= USAGE ==============================
# Architecture experiments on local_cnn (per-timestep MLP); see RESEARCH_PLAN_20260928.md.
# sbatch repro_scripts/arch_sweep.sh <DATASET> <GROUP>
#   GROUP: pool_multihead | pool_grouped   (A: pooling variants x abspos x pool regularizer)
#          dcn_bank                        (B/D: baseline, DCN-V2 cross net, fixed feature bank)
# Every config is run with SEEDS (default 0 1 2); one records .xls per config in output/ARCH_<DATASET>_<GROUP>/.
# Summarize with: python summarize_arch.py output/ARCH_<DATASET>_<GROUP>

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J arch_sweep
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=$1
GROUP=$2
SEEDS=${SEEDS:-"0 1 2"}
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; EPOCHS=300; PATIENCE=50; SPLIT=""
if [ "$DATA" = "AppliancesEnergy" ]; then
    BS=16; EPOCHS=2000; PATIENCE=200; SPLIT="--val_sequential_split"
fi
OUTPUT_DIR="./output/ARCH_${DATA}_${GROUP}"

# run <config-name> <extra main.py flags...>; base flags mirror pertimestepmlp_tuning.sh
run () {
    CFG=$1; shift
    for SEED in $SEEDS; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 $SPLIT \
            --epochs $EPOCHS --patience $PATIENCE --batch_size $BS --input_noise_std 0 \
            --num_heads 16 --d_model 256 --num_layers 3 \
            --optimizer RAdam --task regression --normalize_label \
            --model local_cnn --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

LR=1e-3
if [ "$GROUP" = "pool_multihead" ] || [ "$GROUP" = "pool_grouped" ]; then
    POOL=${GROUP#pool_}; POOL="seqpool_${POOL}"
    for ABSPOS in start_concat before_pool_concat pooling_before_softmax; do
        for REG in "none 0" "l2smooth 1e-2" "variance 1" "variance 10" "entropy 1e-2" "entropy 1e-1"; do
            set -- $REG
            run "${POOL}_${ABSPOS}_${1}${2}" --conv_type per_timestep --lr $LR --pool $POOL \
                --where_to_add_abspos $ABSPOS --pool_reg_type $([ "$1" = none ] && echo l2smooth || echo $1) --reg_lambda_pool $2
        done
    done
elif [ "$GROUP" = "dcn_bank" ]; then
    for LR in 1e-3 1e-2; do
        BASE="--lr $LR --pool seqpool_multihead --where_to_add_abspos start_concat"
        run "baseline_LR${LR}" --conv_type per_timestep $BASE
        run "bank_LR${LR}" --conv_type per_timestep --input_feature_bank $BASE
        for LAYERS in 2 3; do for RANK in 0 32; do for PAR in 0 1; do
            EXTRA=""; [ $PAR = 1 ] && EXTRA="--dcn_parallel"
            run "dcn_L${LAYERS}_r${RANK}_par${PAR}_LR${LR}" --conv_type dcn --dcn_rank $RANK $EXTRA $BASE
        done; done; done
    done
else
    echo "unknown group $GROUP"; exit 1
fi
