#!/bin/bash
cd /home/fs01/jyf6/tser/mvts_transformer/src/repro_scripts/foundation_models
source ~/.bashrc

# Wait for the already-running chronos/BenzeneConcentration job to finish.
until grep -q "Saved to" chronos_benzene.log 2>/dev/null; do sleep 5; done
echo "chronos/BenzeneConcentration done"

conda activate tsfm
python extract_and_eval.py --model chronos --dataset BeijingPM25Quality > chronos_beijing.log 2>&1
echo "chronos/BeijingPM25Quality done"

conda activate tsfm_moment
python extract_and_eval.py --model moment --dataset BenzeneConcentration > moment_benzene.log 2>&1
echo "moment/BenzeneConcentration done"

python extract_and_eval.py --model moment --dataset BeijingPM25Quality > moment_beijing.log 2>&1
echo "moment/BeijingPM25Quality done"

echo "ALL_DONE"
