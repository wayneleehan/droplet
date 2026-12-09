#!/bin/bash
# Step 3A Task 1: fold-0 comparison of both backbones (sequential on one GPU)
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
$PY scripts/train_micro_encoder.py train --backbone convnext_small --folds 0 --epochs 60 --batch-size 32
$PY scripts/train_micro_encoder.py train --backbone dinov3_s_lora --folds 0 --epochs 60 --batch-size 64
