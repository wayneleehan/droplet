#!/bin/bash
# List Drive folders via gdown (listing works), download each file via drive.usercontent with curl.
# Folder IDs are read from config/data_sources.env (see config/data_sources.example.env).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/config/data_sources.env" ] || { echo "missing $ROOT/config/data_sources.env (copy config/data_sources.example.env)"; exit 1; }
source "$ROOT/config/data_sources.env"
DEST=$ROOT/data/drive_raw/expanded_public_trial_10k_add_20261125-134441
LST=$ROOT/logs/dl10k_lists; mkdir -p $LST
for pair in labels:$NEW_LABELS_FOLDER_ID scenes:$NEW_SCENES_FOLDER_ID masks:$NEW_MASKS_FOLDER_ID satellite_masks:$NEW_SATELLITE_MASKS_FOLDER_ID; do
  n=${pair%%:*}; id=${pair#*:}; mkdir -p $DEST/$n
  if [ ! -s $LST/$n.txt ]; then
    (cd /tmp && $ROOT/.venv/bin/python -I -c "import gdown,sys
fs=gdown.download_folder(id='$id',skip_download=True,quiet=True)
[print(f.id, f.path.split('/')[-1]) for f in fs]" > $LST/$n.txt)
  fi
  echo "$n listed $(wc -l < $LST/$n.txt)"
  while read fid fname; do
    out=$DEST/$n/$fname
    [ -s "$out" ] && continue
    for try in 1 2 3; do
      curl -sL --max-time 120 -o "$out.part" "https://drive.usercontent.google.com/download?id=$fid&export=download&confirm=t"
      if [[ $fname == *.png ]]; then head -c 4 "$out.part" | grep -q PNG && { mv "$out.part" "$out"; break; }
      else head -c 1 "$out.part" | grep -q '{' && { mv "$out.part" "$out"; break; }; fi
      sleep 5
    done
    [ -s "$out" ] || echo "FAIL $n $fname"
  done < $LST/$n.txt
  echo "$n done $(ls $DEST/$n | grep -v part | wc -l)"
done
