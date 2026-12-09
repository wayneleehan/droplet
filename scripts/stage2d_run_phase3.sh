#!/bin/bash
# Stage 2d Task B: Phase 3 seeds 1, 2 for k = 0..4 at N = 286 (init = Stage 2c Phase 2, noise rule 'oof'), 3 jobs in parallel.
cd "$(dirname "$0")/.." || exit 1
for s in 1 2; do for k in 0 1 2 3 4; do echo "$s $k"; done; done | \
  xargs -P 3 -n 2 sh -c '.venv/bin/python scripts/stage2d_phase3.py train --N 286 --models $1 --seed $0 --rule oof --init runs/stage2c/phase2 --tag s$0 --workers 4 > runs/stage2d/p3_s$0_k$1.stdout 2>&1'
echo DONE > runs/stage2d/phase3_seeds.done
