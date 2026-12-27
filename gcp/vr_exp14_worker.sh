#!/usr/bin/env bash
set -Eeuo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH}"
export DEBIAN_FRONTEND=noninteractive
WORK="${VR14_WORK:?}"
OUT="$WORK/output"
DEST="${VR14_DEST:?}"
mkdir -p "$WORK"/{source,policies} "$OUT"
exec > >(tee -a "$WORK/worker.log") 2>&1

timeout 180 gcloud storage cp "$DEST/inputs/source.tar.gz" "$WORK/source.tar.gz"
printf '%s  %s\n' "$VR14_SHA256" "$WORK/source.tar.gz" | sha256sum -c -
tar -xzf "$WORK/source.tar.gz" -C "$WORK/source"
cd "$WORK/source"
if [[ "$VR14_RESUME" == 1 ]]; then
  mkdir -p "$OUT/shards"
  timeout 900 gcloud storage rsync --recursive "$DEST/shards" "$OUT/shards"
fi

apt-get update
apt-get install -y python3 python3-venv ca-certificates
/usr/bin/python3 -I -m venv "$WORK/bootstrap"
"$WORK/bootstrap/bin/pip" install uv==0.8.22
export UV_PYTHON_INSTALL_DIR="$WORK/python"
"$WORK/bootstrap/bin/uv" python install 3.11.13
"$WORK/bootstrap/bin/uv" venv --python 3.11.13 --seed "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install --no-cache-dir -r requirements.txt
"$PY" -m pip check
"$PY" -m pip freeze > "$WORK/pip_freeze.txt"
export EVALUATION_SUITE_ROOT="$PWD" PYTHONPATH="$PWD" MPLCONFIGDIR="$WORK/mpl"
"$PY" -m fhp_vr_deep.batch_diagnostics monitor --output "$WORK/resources.jsonl" \
  --interval-seconds 30 --cloud-log-every 10 &
monitor=$!
# Only immutable, atomically completed shards are copied while scoring.
(
  while sleep 300; do
    if [[ -d "$OUT/shards" ]]; then
      flock -w 10 "$WORK/sync.lock" timeout 480 gcloud storage rsync --recursive \
        --exclude='.*[.]tmp$' "$OUT/shards" "$DEST/shards" || echo "Periodic sync deferred"
    fi
  done
) &
sync_pid=$!
trap 'kill "$monitor" "$sync_pid" 2>/dev/null || true' EXIT
mode=()
if [[ "$VR14_SMOKE" == 0 ]]; then mode+=(--production); fi
"$PY" -m experiments.fhp.exp14_vr_deep_evaluation.run \
    --input "$WORK/policies" --download --output "$OUT" --workers 16 "${mode[@]}"
test -s "$OUT/smoke/SUCCESS.json"
if [[ "$VR14_SMOKE" == 0 ]]; then test -s "$OUT/analysis/SUCCESS.json"; fi
