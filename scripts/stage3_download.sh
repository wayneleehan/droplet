#!/bin/bash
# Stage 3: download the 375-scene Dec batch (Drive folder: see config/data_sources.env) via drive.usercontent curl.
# Resumable: skips files that already exist and pass validation. Skips crops/. Parallel (4 jobs).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/config/data_sources.env" ] && source "$ROOT/config/data_sources.env"
DEST=$ROOT/data/drive_raw/expanded_public_trial_10k_dec_20261202
LIST=$ROOT/${DEC_FILE_LIST:-logs/dec_folder_list.txt}   # lines: "<file_id> <relative/path>"
export ROOT
mkdir -p $DEST/{labels,scenes,masks,satellite_masks}
valid() {  # $1 = file
  case "$1" in
    *.png) head -c 8 "$1" | grep -q PNG && tail -c 12 "$1" | grep -q IEND ;;
    *.json) $ROOT/.venv/bin/python -I -c "import json,sys; json.load(open(sys.argv[1]))" "$1" 2>/dev/null ;;
    *) [ -s "$1" ] && ! head -c 200 "$1" | grep -qi '<html\|<!doctype' ;;
  esac
}
export -f valid
dl() {
  fid=$1; rel=$2; out=$DEST/$rel
  if [ -s "$out" ] && valid "$out"; then exit 0; fi
  for try in 1 2 3 4; do
    curl -sL --max-time 300 -o "$out.part" "https://drive.usercontent.google.com/download?id=$fid&export=download&confirm=t"
    if valid "$out.part"; then mv "$out.part" "$out"; exit 0; fi
    sleep $((5*try))
  done
  rm -f "$out.part"; echo "FAIL $rel"
}
export -f dl; export DEST
grep -v ' crops/' $LIST | xargs -P 4 -n 2 bash -c 'dl "$0" "$1"'
for d in labels scenes masks satellite_masks; do echo "$d $(ls $DEST/$d | grep -v part | wc -l)"; done
ls -la $DEST
echo DOWNLOAD_DONE
