#!/bin/bash
# Checks whether per-timestep MLP is actually weaker than LADAA on IEEEPPG (as expected -- PPG-based
# HR estimation needs genuine cross-timestep dependency, unlike AppliancesEnergy/BenzeneConcentration/
# BeijingPM25Quality where the honest MLP matched or beat every LADAA variant tried). Honest eval only
# (--val_ratio 0.2 --val_sequential_split; IEEEPPG has no real timestamps, @timestamps false, so no
# --val_temporal_split -- matches the convention in honest_baselines_multidataset.sh).
# Patch/stride 16/8 (not the old 4/4 used in pertimestepmlp_honestval_check.sh) per discussion --
# IEEEPPG is T~1000 at 125Hz, so patch=4 is too fine-grained to capture a single pulse cycle; 16/8
# gives ~8 samples/patch after downsampling and 50% overlap.
# Small LR sweep (1e-4, 1e-3) x 3 seeds for both models, matched budget.
# sbatch repro_scripts/plan_20261013/ieeeppg_mlp_vs_ladaa.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J ieeeppg_cmp
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 48:00:00

DATA=IEEEPPG
DATA_DIR="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/$DATA/"
source ~/.bashrc
conda activate tser

BS=128; PATIENCE=500; PATCH=16; STRIDE=8
OUTPUT_DIR="./output/PLAN20261013_IEEEPPG_mlp_vs_ladaa"

run_mlp () {  # run_mlp <config-name> <LR>
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --lr $LR --batch_size $BS \
            --num_heads 16 --d_model 128 \
            --optimizer RAdam --task regression --normalize_label \
            --model local_cnn --conv_type per_timestep --patch_length $PATCH --stride $STRIDE --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --pool seqpool_grouped --num_workers 4 > /dev/null 2>&1
    done
    echo "done $CFG"
}

run_ladaa () {  # run_ladaa <config-name> <LR>
    CFG=$1; LR=$2
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUTPUT_DIR" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUTPUT_DIR}/${CFG}.xls" \
            --data_dir $DATA_DIR --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience $PATIENCE --val_interval 1 --lr $LR --batch_size $BS \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length $PATCH --stride $STRIDE --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 --causal_mask \
            --relative_pos_encoding erpe_headkinds_init \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 > /dev/null 2>&1
    done
    echo "done $CFG"
}

for LR in 1e-4 1e-3; do
    run_mlp "mlp_LR${LR}" $LR
    run_ladaa "ladaa_LR${LR}" $LR
done

python summarize_arch.py "$OUTPUT_DIR"
