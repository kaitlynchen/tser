#!/bin/bash
# Retries the 2 BenzeneConcentration configs from tempgrad_parametric.sh that silently OOM'd
# (CUDA OOM in total_loss.backward(), from lambda_temporal_grad_smooth's jacrev-based Jacobian
# scaling with sequence length T=240 at batch_size=128). Same configs, batch_size 32 instead.
# Writes into the SAME output dir as tempgrad_parametric.sh's Phase 2 so summarize_arch.py picks
# up all 3 configs (parametric, tempgrad_1e-2, parametric_tempgrad) together.
# sbatch repro_scripts/plan_20261013/benzene_tempgrad_retry.sh

#SBATCH -p full
#SBATCH --exclude=c0020,c0002
#SBATCH -J benzene_retry
#SBATCH --gpus v100:1
#SBATCH -c 8
#SBATCH -N 1 -n 1
#SBATCH --mem=20GB
#SBATCH -t 72:00:00

DATA_DIR_BENZENE="/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER/BenzeneConcentration/"
OUT_BENZENE="./output/PLAN20261013_tempgrad_parametric_BenzeneConcentration"
source ~/.bashrc
conda activate tser

run_benzene () {  # run_benzene <config-name> <extra flags...>
    CFG=$1; shift
    for SEED in 0 1 2; do
        python main.py --output_dir "$OUT_BENZENE" --seed $SEED --name "${CFG}_seed${SEED}" \
            --records_file "${OUT_BENZENE}/${CFG}.xls" \
            --data_dir $DATA_DIR_BENZENE --data_class tsra --pattern TRAIN --val_ratio 0.2 --val_sequential_split \
            --epochs 2000 --patience 500 --val_interval 1 --lr 1e-3 --batch_size 32 \
            --num_layers 3 --num_heads 16 --d_model 128 --dim_feedforward 256 \
            --optimizer RAdam --task regression --normalize_label \
            --model climax_smooth --patch_length 1 --stride 1 --smooth_attention \
            --pos_encoding learnable_sin_init --where_to_add_abspos before_pool_concat \
            --head_kinds local:4,ema:4,window:4,cummean:4 --convit_slope 0.25 --causal_mask \
            --pool seqpool_grouped --reg_lambda_pool 1e-2 --reg_lambda 1e-2 --num_workers 4 \
            --topk_ensemble_sizes 1 --topk_window_sizes 5 10 20 "$@" > /dev/null 2>&1
    done
    echo "done $CFG"
}

run_benzene tempgrad_1e-2       --relative_pos_encoding erpe_headkinds_init --lambda_temporal_grad_smooth 1e-2
run_benzene parametric_tempgrad --relative_pos_encoding erpe_headkinds_parametric --lambda_temporal_grad_smooth 1e-2

python summarize_arch.py "$OUT_BENZENE"
