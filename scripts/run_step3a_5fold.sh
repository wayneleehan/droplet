#!/bin/bash
# Step 3A Task 1: remaining folds (fold 0 reused via --skip-done); winner (convnext) first
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
$PY scripts/train_micro_encoder.py train --backbone convnext_small --folds all --skip-done --epochs 60 --batch-size 32
$PY scripts/train_micro_encoder.py train --backbone dinov3_s_lora --folds all --skip-done --epochs 60 --batch-size 64
