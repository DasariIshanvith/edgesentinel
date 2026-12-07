#!/usr/bin/env bash
# Re-run every experiment in order. Logs go to reports/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p reports/logs
run() { local name=$1; shift; echo "=== $name"; "$PY" -u -m "$@" 2>&1 | grep --line-buffered -v -E "UserWarning|warn\(" | tee "reports/logs/$name.log"; }
run phase1_with_artifacts edgesentinel.train_baselines --keep-artifacts --models xgboost --random-models
run phase1                edgesentinel.train_baselines
run phase1_novel_rows    edgesentinel.evaluate_novel
run phase2                edgesentinel.train_device_aware
run phase3                edgesentinel.explain_and_calibrate
echo "=== ALL EXPERIMENTS DONE"
