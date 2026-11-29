#!/usr/bin/env bash
# Standalone entry point. Copy this and the companion .py to delta together.
set -Eeuo pipefail
umask 077
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=/home/brenofarias/DDoS-Detector
PY="$REPO/venv/bin/python3"
[[ -x "$PY" ]] || { echo 'GA venv unavailable; no changes made' >&2; exit 1; }
cd "$REPO"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PY" "$HERE/upgrade_latam_ga_performance.py" "$@"
