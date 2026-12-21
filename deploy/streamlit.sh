#!/bin/sh
# Run from the repository root in an isolated dashboard-only deployment.
set -eu
unset ZENODO_ACCESS_TOKEN
export DDOS_RESULTS_ROOT="${COMPANION_ROOT:?Mount a verified read-only companion}"
test -d "$DDOS_RESULTS_ROOT"
export DDOS_EXPLAINABILITY_ROOT="$DDOS_RESULTS_ROOT/.disabled-explainability"
export DDOS_MEMORY_WATCH_ROOT="$DDOS_RESULTS_ROOT/.disabled-memory"
exec python3 -m streamlit run Dashboards/app.py --server.headless=true \
  --server.fileWatcherType=none --server.port="${PORT:-8501}" --server.address="${BIND_ADDRESS:-127.0.0.1}"
