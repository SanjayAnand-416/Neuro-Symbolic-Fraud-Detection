"""
HYDRA-MuleNet -- Report Generator
===================================
Generates structured Markdown reports for every phase of the pipeline:
architecture, performance, window localisation, regulatory health,
self-heal history, and a consolidated final report.

All reports are written to ``<artifacts_path>/reports/``.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _ensure_dir(path: str) -> str:
    """Create directory (and parents) if it does not exist; return path."""
    os.makedirs(path, exist_ok=True)
    return path


def _write(path: str, content: str) -> str:
    with open(path, "w") as fh:
        fh.write(content)
    logger.info("Report written to %s", path)
    return path


class ReportGenerator:
    """Produce Markdown reports and save them under *artifacts_path*."""

    # ------------------------------------------------------------------
    # 1. Architecture report
    # ------------------------------------------------------------------
    def write_architecture_report(
        self,
        artifacts_path: str,
        config: Dict[str, Any],
    ) -> str:
        """Full architecture description with MuleHunter.AI comparison."""
        report_dir = _ensure_dir(os.path.join(artifacts_path, "reports"))
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        lines: List[str] = [
            "# HYDRA-MuleNet Architecture Report",
            f"Generated: {ts}",
            "",
            "## 1. Pipeline Overview",
            "",
            "HYDRA-MuleNet is a **multi-branch ensemble** pipeline for detecting",
            "mule accounts in banking transaction data.  It combines five",
            "complementary modelling branches:",
            "",
            "| Branch | Input | Model | Purpose |",
            "|--------|-------|-------|---------|",
            "| B1 -- GBM Tabular | Aggregated account features | LightGBM / XGBoost | Baseline tabular classifier |",
            "| B2 -- Daily Neural | Daily time-series features | 1-D CNN + GRU | Temporal pattern detection |",
            "| B3 -- Event Neural | Per-transaction sequences | Transformer encoder | Fine-grained event modelling |",
            "| B4 -- Start Boundary | Same as B2 | Auxiliary head | Mule-activity onset detection |",
            "| B5 -- End Boundary | Same as B2 | Auxiliary head | Mule-activity offset detection |",
            "",
            "## 2. Fusion Strategy",
            "",
            "Out-of-fold predictions from each branch are fused via a",
            "multi-objective optimised weighted average (see",
            "`optimization/multi_objective.py`).  Weights are tuned to",
            "maximise `AUC + F1 + 0.5 * pseudo_IoU`.",
            "",
            "## 3. Temporal Localisation",
            "",
            "Suspiciousness curves are built per account, fused across",
            "branches, smoothed (Savitzky-Golay), and decoded into concrete",
            "(start, end) intervals via a 5-stage pipeline:",
            "",
            "1. Threshold segmentation",
            "2. DP-based optimal interval search",
            "3. Multi-interval merging",
            "4. Boundary refinement with neural start/end probabilities",
            "5. Plausibility enforcement (behavioural duration priors)",
            "",
            "## 4. Self-Heal Mechanism",
            "",
            "A fault-tolerant orchestrator monitors every step.  On failure",
            "it classifies the error, applies an automatic repair (e.g.",
            "fallback model, feature imputation, parameter adjustment),",
            "and logs the event for audit.",
            "",
            "## 5. MuleHunter.AI Competitive Analysis",
            "",
            "| Dimension | MuleHunter.AI | HYDRA-MuleNet |",
            "|-----------|---------------|---------------|",
            "| Modelling | Single GBM | Multi-branch ensemble (GBM + Neural) |",
            "| Temporal | None | Full temporal localisation with IoU |",
            "| Robustness | Basic | 7 RH proxies, slice analysis, worst-group |",
            "| Fault tolerance | Manual | Automated self-heal with audit trail |",
            "| Calibration | Uncalibrated | Isotonic / Platt + reliability diagrams |",
            "| Threshold | Static | Multi-objective optimised |",
            "",
            "## 6. Configuration Snapshot",
            "",
            "```json",
            json.dumps(config, indent=2, default=str),
            "```",
        ]

        path = os.path.join(report_dir, f"architecture_{ts}.md")
        return _write(path, "\n".join(lines))

    # ------------------------------------------------------------------
    # 2. Performance report
    # ------------------------------------------------------------------
    def write_performance_report(
        self,
        metrics_dict: Dict[str, Any],
        branch_metrics: Dict[str, Dict[str, Any]],
        calibration_info: Dict[str, Any],
        artifacts_path: str,
    ) -> str:
        report_dir = _ensure_dir(os.path.join(artifacts_path, "reports"))
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        lines: List[str] = [
            "# HYDRA-MuleNet Performance Report",
            f"Generated: {ts}",
            "",
            "## 1. Per-Branch Results",
            "",
            "| Branch | AUC | F1 | Best Threshold | Threshold IQR |",
            "|--------|-----|-----|----------------|---------------|",
        ]

        for branch, bm in branch_metrics.items():
            lines.append(
                f"| {branch} "
                f"| {bm.get('overall_auc', 'N/A'):.4f} "
                f"| {bm.get('overall_f1', 'N/A'):.4f} "
                f"| {bm.get('overall_best_threshold', 'N/A'):.4f} "
                f"| {bm.get('threshold_iqr', 'N/A'):.4f} |"
            )

        lines += [
            "",
            "## 2. Fused Ensemble",
            "",
        ]
        for key, val in metrics_dict.items():
            lines.append(f"- **{key}**: {val}")

        lines += [
            "",
            "## 3. Calibration",
            "",
            f"- Brier score: {calibration_info.get('brier_score', 'N/A')}",
            f"- ECE: {calibration_info.get('ece', 'N/A')}",
            "",
            "### Reliability Diagram Data",
            "",
            "| Bin | Predicted Mean | Actual Fraction | Count |",
            "|-----|----------------|-----------------|-------|",
        ]
        for b in calibration_info.get("bins", []):
            lines.append(
                f"| [{b.get('bin_lo', 0):.2f}, {b.get('bin_hi', 0):.2f}) "
                f"| {b.get('predicted_mean', 0):.4f} "
                f"| {b.get('actual_fraction', 0):.4f} "
                f"| {b.get('count', 0)} |"
            )

        path = os.path.join(report_dir, f"performance_{ts}.md")
        return _write(path, "\n".join(lines))

    # ------------------------------------------------------------------
    # 3. Window / localisation report
    # ------------------------------------------------------------------
    def write_window_report(
        self,
        window_metrics: Dict[str, Any],
        artifacts_path: str,
    ) -> str:
        report_dir = _ensure_dir(os.path.join(artifacts_path, "reports"))
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        lines: List[str] = [
            "# HYDRA-MuleNet Window Localisation Report",
            f"Generated: {ts}",
            "",
            "## Temporal IoU",
            "",
            f"- Mean IoU: {window_metrics.get('mean_iou', 'N/A')}",
            f"- Median IoU: {window_metrics.get('median_iou', 'N/A')}",
            f"- Coverage: {window_metrics.get('coverage', 'N/A')}",
            "",
            "## Window Length Statistics",
            "",
            f"- Containment rate: {window_metrics.get('containment_rate', 'N/A')}",
            f"- Median window length: {window_metrics.get('median_window_len', 'N/A')} days",
            f"- P90 window length: {window_metrics.get('p90_window_len', 'N/A')} days",
            f"- Max window length: {window_metrics.get('max_window_len', 'N/A')} days",
        ]

        path = os.path.join(report_dir, f"window_{ts}.md")
        return _write(path, "\n".join(lines))

    # ------------------------------------------------------------------
    # 4. Regulatory Health report
    # ------------------------------------------------------------------
    def write_rh_report(
        self,
        rh_proxies: Dict[str, Any],
        slice_metrics: pd.DataFrame,
        worst_group: Dict[str, Any],
        artifacts_path: str,
    ) -> str:
        report_dir = _ensure_dir(os.path.join(artifacts_path, "reports"))
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        lines: List[str] = [
            "# HYDRA-MuleNet Regulatory Health Report",
            f"Generated: {ts}",
            "",
            "## RH Proxy Metrics",
            "",
        ]
        for key, val in rh_proxies.items():
            lines.append(f"- **{key}**: {val}")

        lines += [
            "",
            "## Slice Analysis",
            "",
            "| Slice | Value | N | Pos | AUC | F1 |",
            "|-------|-------|---|-----|-----|----|",
        ]
        if not slice_metrics.empty:
            for _, row in slice_metrics.iterrows():
                lines.append(
                    f"| {row.get('slice_col', '')} "
                    f"| {row.get('slice_val', '')} "
                    f"| {row.get('n_samples', 0)} "
                    f"| {row.get('n_positive', 0)} "
                    f"| {row.get('auc', 'N/A'):.4f} "
                    f"| {row.get('best_f1', 'N/A'):.4f} |"
                )

        lines += [
            "",
            "## Worst Group",
            "",
            f"- Column: {worst_group.get('worst_slice_col', 'N/A')}",
            f"- Value: {worst_group.get('worst_slice_val', 'N/A')}",
            f"- AUC: {worst_group.get('worst_auc', 'N/A')}",
            f"- F1: {worst_group.get('worst_f1', 'N/A')}",
            f"- AUC gap: {worst_group.get('auc_gap', 'N/A')}",
            f"- F1 gap: {worst_group.get('f1_gap', 'N/A')}",
            "",
            "### Recommendations",
            "",
        ]
        for rec in worst_group.get("recommendations", []):
            lines.append(f"- {rec}")

        path = os.path.join(report_dir, f"rh_report_{ts}.md")
        return _write(path, "\n".join(lines))

    # ------------------------------------------------------------------
    # 5. Self-heal report
    # ------------------------------------------------------------------
    def write_self_heal_report(
        self,
        heal_history: List[Dict[str, Any]],
        artifacts_path: str,
    ) -> str:
        report_dir = _ensure_dir(os.path.join(artifacts_path, "reports"))
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        lines: List[str] = [
            "# HYDRA-MuleNet Self-Heal Report",
            f"Generated: {ts}",
            "",
            f"Total events: {len(heal_history)}",
            "",
        ]

        if heal_history:
            lines += [
                "| # | Step | Classification | Action | Outcome |",
                "|---|------|----------------|--------|---------|",
            ]
            for i, evt in enumerate(heal_history, 1):
                lines.append(
                    f"| {i} "
                    f"| {evt.get('step', 'N/A')} "
                    f"| {evt.get('classification', 'N/A')} "
                    f"| {evt.get('action', 'N/A')} "
                    f"| {evt.get('outcome', 'N/A')} |"
                )
        else:
            lines.append("No self-heal events recorded.")

        path = os.path.join(report_dir, f"self_heal_{ts}.md")
        return _write(path, "\n".join(lines))

    # ------------------------------------------------------------------
    # 6. Final consolidated report
    # ------------------------------------------------------------------
    def write_final_report(
        self,
        all_metrics: Dict[str, Any],
        config: Dict[str, Any],
        heal_history: List[Dict[str, Any]],
        artifacts_path: str,
    ) -> str:
        report_dir = _ensure_dir(os.path.join(artifacts_path, "reports"))
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        lines: List[str] = [
            "# HYDRA-MuleNet Final Report",
            f"Generated: {ts}",
            "",
            "## Executive Summary",
            "",
        ]

        # Key numbers
        auc = all_metrics.get("fused_auc", all_metrics.get("auc", "N/A"))
        f1 = all_metrics.get("fused_best_f1", all_metrics.get("best_f1", "N/A"))
        iou = all_metrics.get("mean_iou", "N/A")
        lines += [
            f"- **Fused AUC**: {auc}",
            f"- **Fused F1**: {f1}",
            f"- **Mean Temporal IoU**: {iou}",
            f"- **Self-heal events**: {len(heal_history)}",
            "",
            "## One-Click Rerun",
            "",
            "```bash",
            "python -m hydra_mulenet.core.orchestrator --config "
            + config.get("config_path", "hydra_mulenet/configs/default.yaml"),
            "```",
            "",
            "## Artifact Locations",
            "",
            f"- Models: `{os.path.join(artifacts_path, 'models')}`",
            f"- OOF predictions: `{os.path.join(artifacts_path, 'oof')}`",
            f"- Curves: `{os.path.join(artifacts_path, 'curves')}`",
            f"- Reports: `{report_dir}`",
            "",
            "## Full Metrics Dump",
            "",
            "```json",
            json.dumps(all_metrics, indent=2, default=str),
            "```",
            "",
            "## Configuration",
            "",
            "```json",
            json.dumps(config, indent=2, default=str),
            "```",
        ]

        path = os.path.join(report_dir, f"final_report_{ts}.md")
        return _write(path, "\n".join(lines))
