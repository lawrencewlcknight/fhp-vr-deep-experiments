#!/usr/bin/env bash
set -Eeuo pipefail
WORK="${VR_EVAL_WORK:?}"
OUT="$WORK/output"
DEST="${VR_EVAL_DEST:?}"
test -d "$OUT"
exec 9>"$WORK/sync.lock"
flock -w 480 9
for file in worker.log pip_freeze.txt resources.jsonl; do
  if [[ -f "$WORK/$file" ]]; then
    gcloud storage cp "$WORK/$file" "$DEST/diagnostics/${WORK##*/}/$file"
  fi
done
# Publish receipts only after all referenced outputs and resume files are durable.
gcloud storage rsync --recursive --exclude='.*[.]tmp$|(.*/)?SUCCESS[.]json$' "$OUT" "$DEST"
for section in smoke analysis; do
  if [[ -f "$OUT/$section/SUCCESS.json" ]]; then
    gcloud storage cp "$OUT/$section/SUCCESS.json" "$DEST/$section/SUCCESS.json"
  fi
done
