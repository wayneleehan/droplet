#!/bin/bash
# Step 3B Task 3A: Phase 2 full pipeline (needs all 5 detector + micro_refine checkpoints).
set -e
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
$PY scripts/phase2_frozen.py oof --folds ${OOF_FOLDS:-0,1,2,3,4}
$PY scripts/phase2_frozen.py report_oof
# A1r / A2 (GT centres) do not depend on the detector; add them here if not already in st_runs.pkl
$PY scripts/phase2_frozen.py st --variants ${VARIANTS:-A4b,A3,A4,A5a,P2,P2_tta} --workers ${WORKERS:-26}
$PY scripts/phase2_frozen.py assemble equiv report
for k in 0 1 2 3 4; do
  si=$($PY -c "import json;print(json.load(open('data/meta/splits_5fold.json'))['folds']['$k']['val'][0])")
  $PY scripts/infer_single_image.py --ckpt runs/step3b/phase2_frozen/fold$k/physics_origin_net.pt \
    --image data/drive_raw/expanded_public_trial_2500_20261111-105236/scenes/scene_$(printf %05d $((si + 1))).png \
    --runs ${RUNS:-30} --json results/step3b/phase2_frozen/infer_fold$k.json
  [ "${ALL_FOLDS_INFER:-0}" = "1" ] || break
done
$PY scripts/phase2_frozen.py report
echo PHASE2_DONE
