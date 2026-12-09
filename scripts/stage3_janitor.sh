#!/bin/bash
# Disk guard for Stage 3 (root fs ~15 GB free): delete encoder stage-A checkpoints once the fold's final.pt exists
# (stage A is only the stage-B init; history/LR logs kept), and the 15 GB page cache once both encoder sets are done.
cd "$(dirname "$0")/.." || exit 1
while true; do
  for f in runs/stage3/encoder_N*/fold*/final.pt; do
    [ -f "$f" ] || continue; a=$(dirname $f)/stageA_final.pt
    [ -f "$a" ] && sleep 120 && rm -f "$a" && echo "$(date) removed $a"
  done
  if [ -f runs/stage3/encoder_N561/fold4/final.pt ] && [ -f runs/stage3/encoder_N424/fold4/final.pt ] && [ -f cache/stage3/pages_newdec_pad448.npy ]; then
    sleep 300; rm -f cache/stage3/pages_newdec_pad448.npy && echo "$(date) removed page cache"
  fi
  [ -f logs/stage3/pipeline.done ] && break
  sleep 300
done
