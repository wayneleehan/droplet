#!/bin/bash
# Step 3B Task 1: train the drop-centre detector on all 5 folds (sequential), then OOF eval.
cd "$(dirname "$0")/.." || exit 1
EPOCHS=${EPOCHS:-160}
for f in 0 1 2 3 4; do
  .venv/bin/python scripts/train_center_detector.py --fold $f --epochs $EPOCHS --val-every 40 || exit 1
done
echo ALL_FOLDS_DONE
