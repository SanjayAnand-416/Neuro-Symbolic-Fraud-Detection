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

# Install dependencies
echo "[HYDRA] Installing dependencies..."
pip install -q duckdb pandas numpy scikit-learn lightgbm pyarrow pyyaml matplotlib seaborn tqdm scipy 2>/dev/null || true
pip install -q xgboost catboost 2>/dev/null || echo "[HYDRA] Optional: xgboost/catboost not available, will use fallbacks"
pip install -q torch 2>/dev/null || echo "[HYDRA] Optional: PyTorch not available, will use LightGBM fallbacks for temporal/event branches"
pip install -q networkx 2>/dev/null || echo "[HYDRA] Optional: NetworkX not available, will use DuckDB-only graph features"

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
