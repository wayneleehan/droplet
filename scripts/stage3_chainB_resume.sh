#!/bin/bash
# Resume chain B after the Phase 2 N424 KeyError fix (val restricted to scenes with features): Phase 2 E424 -> Phase 3 E424 s0 k0-4.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; L=logs/stage3
S3_ENC=runs/stage3/encoder_N424 S3_FEAT=cache/stage3/p3_features_N424.pkl S3_P2OUT=runs/stage3/phase2_E424 \
  $PY scripts/stage3_phase2.py train assemble collect --sizes 424 --assemble-sizes 424 --workers 15 > $L/phase2_E424.stdout 2>&1 || { echo FAIL p2_424 > $L/chainB2.status; exit 1; }
for k in 0 1 2 3 4; do
  d=runs/stage3/phase3_E424/s0/N424/k$k; [ -f $d/result.pkl ] && continue
  $PY scripts/stage3_phase3.py train --N 424 --models $k --seed 0 --enc 424 --tag s0 --workers 4 > $L/p3_E424_N424_s0_k$k.stdout 2>&1
done
echo CHAIN_B_DONE > $L/chainB2.status
