#!/bin/bash
# Stage 3 training pipeline (resumable; every step skips finished outputs).
#  chain A: encoders N561 -> OOF features -> Phase 2 (561 + 477 held-out diag) -> Phase 3 queue (2 parallel):
#           s0 N561 k0-4, diag s0 N477 k0/k3, s1 N561 k0-4, s2 N561 k0-4
#  chain B (starts when the N561 encoders are done): encoders N424 -> features -> Phase 2 (424) -> Phase 3 s0 N424 k0-4
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
L=logs/stage3
while ! grep -q "prep done" $L/prep.log 2>/dev/null; do sleep 30; done
p3() {  # enc N seed k
  d=runs/stage3/phase3_E$1/s$3/N$2/k$4
  [ -f $d/result.pkl ] && return 0
  $PY scripts/stage3_phase3.py train --N $2 --models $4 --seed $3 --enc $1 --tag s$3 --workers 4 > $L/p3_E$1_N$2_s$3_k$4.stdout 2>&1
}
export -f p3; export PY L
chainA() {
  $PY scripts/stage3_encoder.py --N 561 --folds 0,1,2,3,4 > $L/encoder_N561.stdout 2>&1 || { echo FAIL enc561; return 1; }
  [ -f cache/stage3/p3_features_N561.pkl ] || $PY scripts/stage3_features.py --N 561 > $L/features_N561.stdout 2>&1 || { echo FAIL feat561; return 1; }
  S3_ENC=runs/stage3/encoder_N561 S3_FEAT=cache/stage3/p3_features_N561.pkl S3_P2OUT=runs/stage3/phase2_E561 \
    $PY scripts/stage3_phase2.py train assemble collect --sizes 561,477 --assemble-sizes 561,477 --workers 15 > $L/phase2_E561.stdout 2>&1 || { echo FAIL p2_561; return 1; }
  ( for k in 0 1 2 3 4; do echo "561 561 0 $k"; done; echo "561 477 0 0"; echo "561 477 0 3"
    for s in 1 2; do for k in 0 1 2 3 4; do echo "561 561 $s $k"; done; done ) | xargs -P 2 -L 1 bash -c 'p3 $0 $1 $2 $3'
  echo CHAIN_A_DONE
}
chainB() {
  while [ ! -f runs/stage3/encoder_N561/fold4/final.pt ]; do sleep 60; done
  $PY scripts/stage3_encoder.py --N 424 --folds 0,1,2,3,4 > $L/encoder_N424.stdout 2>&1 || { echo FAIL enc424; return 1; }
  [ -f cache/stage3/p3_features_N424.pkl ] || $PY scripts/stage3_features.py --N 424 > $L/features_N424.stdout 2>&1 || { echo FAIL feat424; return 1; }
  S3_ENC=runs/stage3/encoder_N424 S3_FEAT=cache/stage3/p3_features_N424.pkl S3_P2OUT=runs/stage3/phase2_E424 \
    $PY scripts/stage3_phase2.py train assemble collect --sizes 424 --assemble-sizes 424 --workers 15 > $L/phase2_E424.stdout 2>&1 || { echo FAIL p2_424; return 1; }
  for k in 0 1 2 3 4; do echo "424 424 0 $k"; done | xargs -P 1 -L 1 bash -c 'p3 $0 $1 $2 $3'
  echo CHAIN_B_DONE
}
chainA > $L/chainA.status 2>&1 &
chainB > $L/chainB.status 2>&1 &
wait
echo PIPELINE_DONE > $L/pipeline.done
