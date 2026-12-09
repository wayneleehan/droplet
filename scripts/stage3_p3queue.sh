#!/bin/bash
# Stage 3 Phase 3 queue for the N561 encoders (replaces chain A's Phase 3 step, which OOM'd when run next to the
# 12 GB N424 encoder training).  Waits until no encoder training is running, then 2 jobs in parallel:
# s0 N561 k0-4, diag s0 N477 k0/k3, s1 N561 k0-4, s2 N561 k0-4.  Resumable (skips finished result.pkl).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; L=logs/stage3
while [ ! -f runs/stage3/encoder_N424/fold4/final.pt ] || pgrep -f "stage3_encoder.py" > /dev/null; do sleep 60; done
p3() {
  d=runs/stage3/phase3_E$1/s$3/N$2/k$4
  [ -f $d/result.pkl ] && return 0
  $PY scripts/stage3_phase3.py train --N $2 --models $4 --seed $3 --enc $1 --tag s$3 --workers 4 > $L/p3_E$1_N$2_s$3_k$4.stdout 2>&1
}
export -f p3; export PY L
( for k in 0 1 2 3 4; do echo "561 561 0 $k"; done; echo "561 477 0 0"; echo "561 477 0 3"
  for s in 1 2; do for k in 0 1 2 3 4; do echo "561 561 $s $k"; done; done ) | xargs -P 2 -L 1 bash -c 'p3 $0 $1 $2 $3'
echo P3QUEUE_DONE > $L/p3queue.done
