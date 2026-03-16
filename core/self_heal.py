"""
HYDRA-MuleNet Self-Healing Manager
====================================
Classifies runtime exceptions into known failure categories and attempts
automated repair actions with bounded retries.

All heal actions are logged to ``artifacts/state/self_heal_history.json``.
"""

import importlib
import json
import os
import re
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
STATE_DIR = BASE_DIR / "hydra_mulenet" / "artifacts" / "state"
HEAL_HISTORY_FILE = STATE_DIR / "self_heal_history.json"

DEFAULT_MAX_RETRIES_PER_TYPE = 3

# ---------------------------------------------------------------------------
# Failure categories
# ---------------------------------------------------------------------------

FAILURE_CATEGORIES = [
    "import_error",
    "path_not_found",
    "schema_mismatch",
    "dtype_error",
    "timestamp_parse",
    "corrupt_cache",
    "model_serialization",
    "graph_build_failure",
    "memory_pressure",
    "nan_in_predictions",
    "empty_dataframe",
    "submission_invalid",
    "torch_cuda_oom",
    "convergence_fail",
]

# Mapping: failure_type -> repair action name
REPAIR_ACTIONS: Dict[str, str] = {
    "import_error":         "install_package",
    "path_not_found":       "create_directory",
    "schema_mismatch":      "recompute_upstream",
    "dtype_error":          "cast_and_retry",
    "timestamp_parse":      "normalize_timestamps",
    "corrupt_cache":        "delete_cache_rerun",
    "model_serialization":  "retrain_stage",
    "graph_build_failure":  "fallback_to_feature_hash",
    "memory_pressure":      "reduce_chunk_size",
    "nan_in_predictions":   "clip_and_impute",
    "empty_dataframe":      "recompute_upstream",
    "submission_invalid":   "fix_format_rewrite",
    "torch_cuda_oom":       "reduce_batch_size",
    "convergence_fail":     "reduce_lr_retry",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _safe_read_json(path: Path) -> Any:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    return []


def _safe_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    tmp.rename(path)


# ---------------------------------------------------------------------------
# Classification patterns (regex on exception message / type name)
# ---------------------------------------------------------------------------

_CLASSIFICATION_RULES: List[Tuple[str, Callable[[BaseException], bool]]] = [
    (
        "torch_cuda_oom",
        lambda e: (
            "CUDA out of memory" in str(e)
            or "OutOfMemoryError" in type(e).__name__
        ),
    ),
    (
        "import_error",
        lambda e: isinstance(e, (ImportError, ModuleNotFoundError)),
    ),
    (
        "path_not_found",
        lambda e: (
            isinstance(e, FileNotFoundError)
            or isinstance(e, OSError)
            and "No such file" in str(e)
        ),
    ),
    (
        "memory_pressure",
        lambda e: (
            isinstance(e, MemoryError)
            or "Cannot allocate memory" in str(e)
            or "memory" in str(e).lower()
            and "error" in str(e).lower()
        ),
    ),
    (
        "corrupt_cache",
        lambda e: (
            "UnpicklingError" in type(e).__name__
            or "corrupt" in str(e).lower()
            or "EOFError" in type(e).__name__
        ),
    ),
    (
        "model_serialization",
        lambda e: (
            "pickle" in str(e).lower()
            or "serializ" in str(e).lower()
            or "joblib" in str(e).lower()
        ),
    ),
    (
        "nan_in_predictions",
        lambda e: "nan" in str(e).lower() and "predict" in str(e).lower(),
    ),
    (
        "empty_dataframe",
        lambda e: (
            "empty" in str(e).lower()
            and ("dataframe" in str(e).lower() or "DataFrame" in str(e))
        ),
    ),
    (
        "schema_mismatch",
        lambda e: (
            "schema" in str(e).lower()
            or "column" in str(e).lower()
            and "not found" in str(e).lower()
        ),
    ),
    (
        "dtype_error",
        lambda e: (
            isinstance(e, (TypeError, ValueError))
            and ("dtype" in str(e).lower() or "cast" in str(e).lower())
        ),
    ),
    (
        "timestamp_parse",
        lambda e: (
            "timestamp" in str(e).lower()
            or "datetime" in str(e).lower()
            or "dateutil" in str(e).lower()
        ),
    ),
    (
        "graph_build_failure",
        lambda e: "graph" in str(e).lower() and (
            "build" in str(e).lower()
            or "adjacency" in str(e).lower()
            or "networkx" in str(e).lower()
        ),
    ),
    (
        "submission_invalid",
        lambda e: (
            "submission" in str(e).lower()
            or "format" in str(e).lower()
            and "invalid" in str(e).lower()
        ),
    ),
    (
        "convergence_fail",
        lambda e: (
            "converge" in str(e).lower()
            or "diverge" in str(e).lower()
            or "loss is nan" in str(e).lower()
        ),
    ),
]


# ---------------------------------------------------------------------------
# SelfHealManager
# ---------------------------------------------------------------------------

class SelfHealManager:
    """
    Classifies runtime exceptions into known failure types and applies
    automated repair actions with bounded retries.

    Attributes
    ----------
    max_retries : dict
        Per-failure-type maximum retry count.
    history : list
        In-memory log of all heal attempts, persisted to JSON.
    """

    def __init__(
        self,
        max_retries_per_type: int = DEFAULT_MAX_RETRIES_PER_TYPE,
        history_file: Optional[Path] = None,
    ):
        self._history_file = history_file or HEAL_HISTORY_FILE
        self._history: List[Dict[str, Any]] = _safe_read_json(self._history_file)
        if not isinstance(self._history, list):
            self._history = []

        # Per-type retry budget
        self._max_retries: Dict[str, int] = {
            ft: max_retries_per_type for ft in FAILURE_CATEGORIES
        }
        # Running counters
        self._retry_counts: Dict[str, int] = {ft: 0 for ft in FAILURE_CATEGORIES}

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def classify_failure(self, exc: BaseException) -> str:
        """
        Classify an exception into one of the known failure categories.
        Returns ``'unknown'`` if no rule matches.
        """
        for category, predicate in _CLASSIFICATION_RULES:
            try:
                if predicate(exc):
                    return category
            except Exception:
                continue
        return "unknown"

    # ------------------------------------------------------------------
    # Repair dispatcher
    # ------------------------------------------------------------------
    def attempt_repair(
        self,
        failure_type: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Attempt an automated repair for *failure_type*.

        Parameters
        ----------
        failure_type : str
            One of :data:`FAILURE_CATEGORIES` (or ``'unknown'``).
        context : dict, optional
            Extra context from the caller (stage name, paths, etc.).

        Returns
        -------
        bool
            ``True`` if the repair succeeded and the caller should retry.
            ``False`` if retries are exhausted or no repair is available.
        """
        context = context or {}

        # Check retry budget
        if failure_type not in self._max_retries:
            self._record(failure_type, "no_repair_available", False, context)
            return False

        if self._retry_counts.get(failure_type, 0) >= self._max_retries[failure_type]:
            self._record(failure_type, "retries_exhausted", False, context)
            return False

        self._retry_counts[failure_type] = self._retry_counts.get(failure_type, 0) + 1

        action_name = REPAIR_ACTIONS.get(failure_type, "no_action")
        handler = getattr(self, f"_repair_{action_name}", None)

        if handler is None:
            self._record(failure_type, action_name, False, context)
            return False

        try:
            success = handler(context)
        except Exception:
            success = False

        self._record(failure_type, action_name, success, context)
        return success

    # ------------------------------------------------------------------
    # Budget helpers
    # ------------------------------------------------------------------
    def retries_remaining(self, failure_type: str) -> int:
        budget = self._max_retries.get(failure_type, 0)
        used = self._retry_counts.get(failure_type, 0)
        return max(budget - used, 0)

    def reset_retries(self, failure_type: Optional[str] = None) -> None:
        if failure_type:
            self._retry_counts[failure_type] = 0
        else:
            self._retry_counts = {ft: 0 for ft in FAILURE_CATEGORIES}

    # ------------------------------------------------------------------
    # Repair actions
    # ------------------------------------------------------------------
    def _repair_install_package(self, ctx: Dict) -> bool:
        """Try to pip-install a missing package."""
        import subprocess
        import sys

        exc_msg = ctx.get("exception_message", "")
        # Extract module name from "No module named 'foo'"
        match = re.search(r"No module named ['\"]([^'\"]+)['\"]", exc_msg)
        if not match:
            return False
        pkg = match.group(1).split(".")[0]
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pkg],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            return True
        except Exception:
            return False

    def _repair_create_directory(self, ctx: Dict) -> bool:
        """Create missing directories."""
        path_str = ctx.get("missing_path", "")
        if not path_str:
            # Try to extract from exception message
            exc_msg = ctx.get("exception_message", "")
            match = re.search(r"['\"]([^'\"]+)['\"]", exc_msg)
            if match:
                path_str = match.group(1)
        if path_str:
            p = Path(path_str)
            if p.suffix:
                p = p.parent
            p.mkdir(parents=True, exist_ok=True)
            return True
        return False

    def _repair_recompute_upstream(self, ctx: Dict) -> bool:
        """
        Invalidate upstream stage checkpoint so it gets re-run.
        Requires 'checkpoint_manager' and 'upstream_stage' in context.
        """
        ckpt = ctx.get("checkpoint_manager")
        upstream = ctx.get("upstream_stage")
        if ckpt and upstream:
            ckpt.invalidate_stage(upstream)
            return True
        return False

    def _repair_cast_and_retry(self, ctx: Dict) -> bool:
        """Signal the caller to attempt dtype casting. Always returns True."""
        ctx["_repair_hint"] = "cast_dtypes"
        return True

    def _repair_normalize_timestamps(self, ctx: Dict) -> bool:
        """Signal the caller to normalise timestamp columns."""
        ctx["_repair_hint"] = "normalize_timestamps"
        return True

    def _repair_delete_cache_rerun(self, ctx: Dict) -> bool:
        """Delete the artifact cache directory and return True to trigger re-run."""
        cache_dir = ctx.get("cache_dir", str(BASE_DIR / "hydra_mulenet" / "artifacts" / "cache"))
        p = Path(cache_dir)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            p.mkdir(parents=True, exist_ok=True)
        return True

    def _repair_retrain_stage(self, ctx: Dict) -> bool:
        """
        Delete serialised model artifacts and invalidate the checkpoint
        so the stage re-trains from scratch.
        """
        model_path = ctx.get("model_path")
        if model_path and Path(model_path).exists():
            Path(model_path).unlink(missing_ok=True)
        ckpt = ctx.get("checkpoint_manager")
        stage = ctx.get("stage_name")
        if ckpt and stage:
            ckpt.invalidate_stage(stage)
        return True

    def _repair_fallback_to_feature_hash(self, ctx: Dict) -> bool:
        """Signal the caller to use a hashing-based fallback for graph features."""
        ctx["_repair_hint"] = "use_feature_hash"
        return True

    def _repair_reduce_chunk_size(self, ctx: Dict) -> bool:
        """Halve the chunk size in context."""
        current = ctx.get("chunk_size", 500_000)
        new_size = max(current // 2, 10_000)
        ctx["chunk_size"] = new_size
        ctx["_repair_hint"] = "reduce_chunk_size"
        return True

    def _repair_clip_and_impute(self, ctx: Dict) -> bool:
        """Signal the caller to clip NaNs / Infs and impute with median."""
        ctx["_repair_hint"] = "clip_and_impute"
        return True

    def _repair_fix_format_rewrite(self, ctx: Dict) -> bool:
        """Signal the caller to re-format the submission file."""
        ctx["_repair_hint"] = "fix_submission_format"
        return True

    def _repair_reduce_batch_size(self, ctx: Dict) -> bool:
        """Halve the batch size."""
        current = ctx.get("batch_size", 128)
        new_bs = max(current // 2, 8)
        ctx["batch_size"] = new_bs
        ctx["_repair_hint"] = "reduce_batch_size"
        return True

    def _repair_reduce_lr_retry(self, ctx: Dict) -> bool:
        """Halve the learning rate."""
        current = ctx.get("lr", 5e-4)
        new_lr = current * 0.5
        ctx["lr"] = new_lr
        ctx["_repair_hint"] = "reduce_lr"
        return True

    # ------------------------------------------------------------------
    # History management
    # ------------------------------------------------------------------
    def _record(
        self,
        failure_type: str,
        action: str,
        success: bool,
        context: Dict,
    ) -> None:
        entry = {
            "timestamp": _utcnow_iso(),
            "failure_type": failure_type,
            "action": action,
            "success": success,
            "stage": context.get("stage_name", ""),
            "exception_message": context.get("exception_message", ""),
            "retry_count": self._retry_counts.get(failure_type, 0),
        }
        self._history.append(entry)
        self._flush_history()

    def _flush_history(self) -> None:
        _safe_write_json(self._history_file, self._history)

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)

    def history_for_type(self, failure_type: str) -> List[Dict[str, Any]]:
        return [h for h in self._history if h["failure_type"] == failure_type]

    def summary(self) -> Dict[str, Dict[str, int]]:
        """Return {failure_type: {attempts: N, successes: M}}."""
        out: Dict[str, Dict[str, int]] = {}
        for h in self._history:
            ft = h["failure_type"]
            if ft not in out:
                out[ft] = {"attempts": 0, "successes": 0}
            out[ft]["attempts"] += 1
            if h.get("success"):
                out[ft]["successes"] += 1
        return out

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        total = len(self._history)
        successes = sum(1 for h in self._history if h.get("success"))
        return f"SelfHealManager(history={total}, successes={successes})"
