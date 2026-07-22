#!/bin/bash
# ============================================================
# HYDRA-MuleNet: One-Click Pipeline Runner
# Heterogeneous Yielding Detection with Robust Adaptation
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

echo "============================================================"
echo "  HYDRA-MuleNet Pipeline"
echo "  Project: $PROJECT_DIR"
echo "============================================================"

cd "$PROJECT_DIR"

# Dependencies are deliberately installed outside this runner so executions
# are reproducible and do not silently alter the environment.
echo "[HYDRA] Install first: pip install -e '.[dev,graph,boosters,deep-learning]'"

# Create artifact directories
mkdir -p artifacts/{cache,features,models,oof,preds,submissions,reports,state}
mkdir -p logs

# Determine config
CONFIG="${1:-configs/default.yaml}"
echo "[HYDRA] Using config: $CONFIG"

# Run pipeline
echo "[HYDRA] Starting pipeline..."
python run_hydra.py --config "$CONFIG" "${@:2}"

echo ""
echo "============================================================"
echo "  HYDRA-MuleNet Pipeline Complete"
echo "============================================================"
echo "  Submission:    artifacts/submissions/submission.csv"
echo "  Architecture:  artifacts/reports/architecture_report.md"
echo "  Performance:   artifacts/reports/performance_report.md"
echo "  RH Report:     artifacts/reports/rh_proxy_report.md"
echo "  Self-Heal:     artifacts/reports/self_heal_report.md"
echo "  Final Report:  artifacts/reports/final_run_report.md"
echo "  Logs:          logs/hydra.log"
echo "============================================================"
