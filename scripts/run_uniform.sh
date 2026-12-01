#!/usr/bin/env bash
# Evaluate PLMA on uniformly random synthetic QAP datasets.
# Usage: Run from the project root directory after activating the conda environment.
set -euo pipefail
seed=${1:-0}

python driver/eval.py --n 20 --embed_dim 128 --num_gcn_layers 1 \
    --checkpoint ./pretrained/uniform20.pth --clipping_value 0.0095 --temperature 4.0 \
    --num_finetune_steps 200 --chain_length 6 --num_actions 40 \
    -K 20 -M 20 --lr 1e-4 --seed "$seed" \
    --save_path ./results/main/uniform/uniform20.csv

python driver/eval.py --n 50 --embed_dim 128 --num_gcn_layers 8 \
    --checkpoint ./pretrained/uniform50.pth --clipping_value 1.0 --temperature 1.3 \
    --num_finetune_steps 200 --chain_length 16 --num_actions 100 \
    -K 20 -M 20 --lr 1e-4 --seed "$seed" \
    --save_path ./results/main/uniform/uniform50.csv

python driver/eval.py --n 100 --embed_dim 256 --num_gcn_layers 10 \
    --checkpoint ./pretrained/uniform100.pth --clipping_value 6.2 --temperature 1.0 \
    --seed "$seed" \
    --save_path ./results/main/uniform/uniform100.csv
