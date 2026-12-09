#!/bin/bash
# Stage 2c downstream pipeline: waits for the 5 encoders, then features -> Phase 2 (N=286) -> Phase 3 (GPU, 5 models)
# in parallel with Phase 2 N=243 (CPU) -> collect.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
while [ ! -f runs/stage2c/encoder/fold4/final.pt ]; do sleep 60; done
sleep 20
$PY scripts/stage2c_features.py > runs/stage2c/features.stdout 2>&1 || { echo FAIL features > runs/stage2c/pipeline.done; exit 1; }
$PY scripts/stage2c_phase2.py train assemble equiv --sizes 286 --workers 15 > runs/stage2c/phase2_286.stdout 2>&1 || { echo FAIL p2 > runs/stage2c/pipeline.done; exit 1; }
$PY scripts/stage2c_phase3.py train collect --N 286 --models 0,1,2,3,4 > runs/stage2c/phase3.stdout 2>&1 &
P3=$!
$PY scripts/stage2c_phase2.py train collect --sizes 286,243 --workers 14 > runs/stage2c/phase2_243.stdout 2>&1
wait $P3
echo PIPELINE_DONE > runs/stage2c/pipeline.done
