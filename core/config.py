"""
HYDRA-MuleNet Configuration Loader
====================================
Loads YAML configs with sensible defaults for every pipeline parameter.
"""

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = PROJECT_ROOT
CONFIG_DIR = PROJECT_ROOT / "configs"

# ---------------------------------------------------------------------------
# Deep-merge helper
# ---------------------------------------------------------------------------

def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge *override* into *base*. Returns a new dict."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULTS: Dict[str, Any] = {
    # ── Paths ──────────────────────────────────────────────────────────
    "paths": {
        "base_dir": str(BASE_DIR),
        "raw_data": str(BASE_DIR / "data" / "raw"),
        "transactions": str(BASE_DIR / "data" / "raw" / "transactions"),
        "transactions_additional": str(BASE_DIR / "data" / "raw" / "transactions_additional"),
        "artifacts": str(BASE_DIR / "artifacts"),
        "state": str(BASE_DIR / "artifacts" / "state"),
        "cache": str(BASE_DIR / "artifacts" / "cache"),
        "features": str(BASE_DIR / "artifacts" / "features"),
        "models": str(BASE_DIR / "artifacts" / "models"),
        "oof": str(BASE_DIR / "artifacts" / "oof"),
        "preds": str(BASE_DIR / "artifacts" / "preds"),
        "submissions": str(BASE_DIR / "artifacts" / "submissions"),
        "reports": str(BASE_DIR / "artifacts" / "reports"),
        "logs": str(BASE_DIR / "logs"),
    },

    # ── Data ───────────────────────────────────────────────────────────
    "data": {
        "accounts_file": "accounts.parquet",
        "accounts_additional_file": "accounts-additional.parquet",
        "customers_file": "customers.parquet",
        "demographics_file": "demographics.parquet",
        "branch_file": "branch.parquet",
        "product_details_file": "product_details.parquet",
        "customer_account_linkage_file": "customer_account_linkage.parquet",
        "train_labels_file": "train_labels.parquet",
        "test_accounts_file": "test_accounts.parquet",
        "duckdb_threads": 4,
        "duckdb_memory": "8GB",
        "chunk_size": 500_000,
    },

    # ── Features ───────────────────────────────────────────────────────
    "features": {
        "lookback_days": 120,
        "max_events": 200,
        "calendar_granularity": "day",
        "event_types": [
            "txn_cr", "txn_dr", "balance_snap", "login",
            "channel_change", "product_event",
        ],
        "graph": {
            "min_edge_weight": 2,
            "max_hops": 2,
            "community_algorithm": "louvain",
        },
    },

    # ── Models ─────────────────────────────────────────────────────────
    "models": {
        "lgb": {
            "n_estimators": 900,
            "learning_rate": 0.03,
            "max_depth": 7,
            "num_leaves": 63,
            "subsample": 0.75,
            "colsample_bytree": 0.60,
            "reg_alpha": 0.3,
            "reg_lambda": 1.2,
            "min_child_samples": 60,
            "verbose": -1,
        },
        "xgb": {
            "n_estimators": 420,
            "learning_rate": 0.04,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 0.2,
            "reg_lambda": 1.0,
            "min_child_weight": 40,
            "tree_method": "hist",
        },
        "cb": {
            "n_estimators": 420,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_strength": 0.8,
            "bagging_temperature": 0.7,
            "verbose": 0,
        },
    },

    # ── Training ───────────────────────────────────────────────────────
    "training": {
        "n_folds": 5,
        "seed": 42,
        "early_stopping_rounds": 100,
        "stratified": True,
        "group_col": "customer_id",
    },

    # ── Deep-learning branches ─────────────────────────────────────────
    "temporal": {
        "epochs": 8,
        "batch_size": 128,
        "lr": 5e-4,
        "hidden_dim": 64,
        "n_heads": 4,
        "dropout": 0.15,
        "seq_len": 120,
        "scheduler": "cosine",
    },
    "event_encoder": {
        "epochs": 8,
        "batch_size": 128,
        "lr": 5e-4,
        "hidden_dim": 48,
        "bidirectional": True,
        "dropout": 0.20,
        "max_events": 200,
    },

    # ── Fusion / meta-learner ──────────────────────────────────────────
    "fusion": {
        "meta_learner": "logistic",  # logistic | lgb_meta | ridge_meta
        "calibration_method": "isotonic",  # isotonic | platt
        "branches": [
            "static_backbone",
            "daily_temporal",
            "event_encoder",
            "graph_branch",
            "rh_shield",
        ],
    },

    # ── Localization ───────────────────────────────────────────────────
    "localization": {
        "window_sizes": [7, 14, 30],
        "stride": 1,
        "top_k_windows": 3,
        "min_confidence": 0.5,
    },

    # ── Optimization ───────────────────────────────────────────────────
    "optimization": {
        "objective": "binary",
        "metric": "auc",
        "direction": "maximize",
        "n_trials": 50,
        "timeout_seconds": 3600,
    },

    # ── Pipeline control ───────────────────────────────────────────────
    "pipeline": {
        "max_retries": 3,
        "skip_stages": [],
        "critical_stages": [
            "workspace_inspection",
            "data_audit",
            "canonical_data_model",
            "leakage_safe_splits",
            "static_backbone",
            "fusion_calibration",
            "final_inference",
            "submission_generation",
        ],
        "optional_stages": [
            "self_supervised_pretraining",
            "event_encoder",
            "graph_branch",
            "rh_shield",
            "robustness_evaluation",
            "multi_objective_tuning",
            "final_reports",
        ],
        "safe_mode": False,
        "dry_run": False,
    },
}


# ---------------------------------------------------------------------------
# Config class
# ---------------------------------------------------------------------------

class HydraConfig:
    """
    Immutable (after load) configuration container for the HYDRA-MuleNet
    pipeline.  Loads from YAML, merges over sensible defaults.
    """

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        self._cfg: Dict[str, Any] = copy.deepcopy(DEFAULTS)
        if overrides:
            self._cfg = _deep_merge(self._cfg, overrides)
        self._normalise_paths()

    def _normalise_paths(self) -> None:
        """Resolve all configured paths once, relative to the project root."""
        paths = self._cfg["paths"]
        base = Path(paths.get("base_dir", PROJECT_ROOT)).expanduser()
        if not base.is_absolute():
            base = (PROJECT_ROOT / base).resolve()
        paths["base_dir"] = str(base)
        for key, value in list(paths.items()):
            if key == "base_dir":
                continue
            candidate = Path(value).expanduser()
            paths[key] = str(candidate if candidate.is_absolute() else base / candidate)

    # ------------------------------------------------------------------
    # Factory: load from YAML file
    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, yaml_path: Optional[str] = None) -> "HydraConfig":
        """
        Load config from a YAML file.  Falls back to defaults if the file
        does not exist or pyyaml is not installed.
        """
        overrides: Dict[str, Any] = {}
        if yaml_path is not None:
            p = Path(yaml_path)
            if p.exists():
                try:
                    import yaml  # type: ignore

                    with open(p, "r", encoding="utf-8") as fh:
                        loaded = yaml.safe_load(fh)
                    if isinstance(loaded, dict):
                        overrides = loaded
                        # Older configs placed paths under ``data``. Preserve a
                        # useful migration path instead of silently ignoring it.
                        legacy_data = overrides.get("data", {})
                        if "base_path" in legacy_data:
                            overrides.setdefault("paths", {})["base_dir"] = legacy_data["base_path"]
                        if "raw_path" in legacy_data:
                            overrides.setdefault("paths", {})["raw_data"] = legacy_data["raw_path"]
                        if "artifacts_path" in legacy_data:
                            overrides.setdefault("paths", {})["artifacts"] = legacy_data["artifacts_path"]
                except ImportError:
                    pass  # pyyaml not installed; use defaults
        config = cls(overrides=overrides)
        artifacts = Path(config.paths["artifacts"])
        for key in ("state", "cache", "features", "models", "oof", "preds", "submissions", "reports"):
            if key not in overrides.get("paths", {}):
                config._cfg["paths"][key] = str(artifacts / key)
        return config

    @classmethod
    def from_defaults(cls) -> "HydraConfig":
        """Return config with pure defaults (no YAML)."""
        return cls()

    @classmethod
    def auto_load(cls) -> "HydraConfig":
        """
        Attempt to load the first *.yaml found in the configs directory,
        falling back to defaults if none exist.
        """
        if CONFIG_DIR.exists():
            yamls = sorted(CONFIG_DIR.glob("*.yaml"))
            if yamls:
                return cls.from_yaml(str(yamls[0]))
        return cls.from_defaults()

    # ------------------------------------------------------------------
    # Access helpers
    # ------------------------------------------------------------------
    def get(self, dotted_key: str, default: Any = None) -> Any:
        """
        Fetch a value using dot-separated path, e.g. ``'models.lgb.n_estimators'``.
        """
        keys = dotted_key.split(".")
        node = self._cfg
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node

    def __getitem__(self, key: str) -> Any:
        return self._cfg[key]

    def __contains__(self, key: str) -> bool:
        return key in self._cfg

    @property
    def raw(self) -> Dict[str, Any]:
        """Return a deep copy of the full config dict."""
        return copy.deepcopy(self._cfg)

    # ------------------------------------------------------------------
    # Section shortcuts
    # ------------------------------------------------------------------
    @property
    def paths(self) -> Dict[str, str]:
        return self._cfg["paths"]

    @property
    def data(self) -> Dict[str, Any]:
        return self._cfg["data"]

    @property
    def features_cfg(self) -> Dict[str, Any]:
        return self._cfg["features"]

    @property
    def models_cfg(self) -> Dict[str, Any]:
        return self._cfg["models"]

    @property
    def training(self) -> Dict[str, Any]:
        return self._cfg["training"]

    @property
    def pipeline_cfg(self) -> Dict[str, Any]:
        return self._cfg["pipeline"]

    @property
    def temporal(self) -> Dict[str, Any]:
        return self._cfg["temporal"]

    @property
    def event_encoder(self) -> Dict[str, Any]:
        return self._cfg["event_encoder"]

    @property
    def fusion(self) -> Dict[str, Any]:
        return self._cfg["fusion"]

    @property
    def localization(self) -> Dict[str, Any]:
        return self._cfg["localization"]

    @property
    def optimization(self) -> Dict[str, Any]:
        return self._cfg["optimization"]

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------
    def to_yaml_string(self) -> str:
        try:
            import yaml  # type: ignore

            return yaml.dump(self._cfg, default_flow_style=False, sort_keys=False)
        except ImportError:
            import json

            return json.dumps(self._cfg, indent=2)

    def fingerprint(self) -> str:
        """Deterministic hash of the config for cache-busting."""
        import hashlib
        import json

        blob = json.dumps(self._cfg, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"HydraConfig(fingerprint={self.fingerprint()[:12]}...)"
