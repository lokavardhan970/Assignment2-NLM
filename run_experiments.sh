#!/usr/bin/env bash
set -e

DATA=${1:-data/dataset.txt}

python train_lm.py --data "$DATA" --out_dir runs/underfit --preset underfit
python train_lm.py --data "$DATA" --out_dir runs/overfit --preset overfit
python train_lm.py --data "$DATA" --out_dir runs/best --preset bestfit
