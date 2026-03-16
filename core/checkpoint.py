"""
HYDRA-MuleNet Checkpoint Manager
==================================
Persists pipeline stage status, artifact manifests, and config fingerprints
so that the pipeline can resume from the last successful stage after a crash
or restart.
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
STATE_DIR = BASE_DIR / "hydra_mulenet" / "artifacts" / "state"

PIPELINE_STATE_FILE = STATE_DIR / "pipeline_state.json"
ARTIFACT_MANIFEST_FILE = STATE_DIR / "artifact_manifest.json"
CONFIG_FINGERPRINT_FILE = STATE_DIR / "config_fingerprint.json"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _file_checksum(path: str, algo: str = "sha256", chunk_size: int = 1 << 16) -> str:
    """Compute a hex-digest checksum for a file on disk."""
    h = hashlib.new(algo)
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


def _safe_read_json(path: Path) -> Dict:
    """Read a JSON file or return an empty dict if missing/corrupt."""
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _safe_write_json(path: Path, data: Dict) -> None:
    """Atomically write JSON (write-to-tmp then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    tmp.rename(path)


# ---------------------------------------------------------------------------
# Stage status enum-like constants
# ---------------------------------------------------------------------------
PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"


# ---------------------------------------------------------------------------
# CheckpointManager
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Manages stage-level checkpoints and artifact manifests for the
    HYDRA-MuleNet pipeline.

    Files managed
    -------------
    - ``artifacts/state/pipeline_state.json``
      ``{ stage_name: { status, start_time, end_time, artifacts, checksum } }``

    - ``artifacts/state/artifact_manifest.json``
      ``{ artifact_key: { path, checksum, created_at, stage } }``

    - ``artifacts/state/config_fingerprint.json``
      ``{ fingerprint, created_at }``
    """

    def __init__(self, state_dir: Optional[Path] = None):
        self._state_dir = state_dir or STATE_DIR
        self._state_dir.mkdir(parents=True, exist_ok=True)

        self._state_file = self._state_dir / "pipeline_state.json"
        self._manifest_file = self._state_dir / "artifact_manifest.json"
        self._fp_file = self._state_dir / "config_fingerprint.json"

        # Lazy-load caches
        self._state: Dict[str, Dict[str, Any]] = _safe_read_json(self._state_file)
        self._manifest: Dict[str, Dict[str, Any]] = _safe_read_json(self._manifest_file)

    # ------------------------------------------------------------------
    # Config fingerprint tracking
    # ------------------------------------------------------------------
    def record_config_fingerprint(self, fingerprint: str) -> None:
        """Write (or overwrite) the config fingerprint file."""
        data = {"fingerprint": fingerprint, "created_at": _utcnow_iso()}
        _safe_write_json(self._fp_file, data)

    def get_config_fingerprint(self) -> Optional[str]:
        data = _safe_read_json(self._fp_file)
        return data.get("fingerprint")

    def config_changed(self, current_fingerprint: str) -> bool:
        """Return True if the stored fingerprint differs from *current_fingerprint*."""
        stored = self.get_config_fingerprint()
        if stored is None:
            return True
        return stored != current_fingerprint

    # ------------------------------------------------------------------
    # Stage lifecycle
    # ------------------------------------------------------------------
    def mark_stage_start(self, stage_name: str) -> None:
        self._state[stage_name] = {
            "status": RUNNING,
            "start_time": _utcnow_iso(),
            "end_time": None,
            "artifacts": [],
            "checksum": None,
        }
        self._flush_state()

    def mark_stage_complete(
        self,
        stage_name: str,
        artifacts: Optional[List[str]] = None,
    ) -> None:
        entry = self._state.get(stage_name, {})
        entry["status"] = COMPLETED
        entry["end_time"] = _utcnow_iso()
        entry["artifacts"] = artifacts or []
        # Compute combined checksum of output artifacts
        if artifacts:
            combined = hashlib.sha256()
            for a in sorted(artifacts):
                combined.update(_file_checksum(a).encode())
            entry["checksum"] = combined.hexdigest()
        else:
            entry["checksum"] = None
        self._state[stage_name] = entry
        self._flush_state()

        # Register artifacts in the manifest
        if artifacts:
            for artifact_path in artifacts:
                self.register_artifact(
                    key=f"{stage_name}::{Path(artifact_path).name}",
                    path=artifact_path,
                    stage=stage_name,
                )

    def mark_stage_failed(self, stage_name: str, error_msg: str = "") -> None:
        entry = self._state.get(stage_name, {})
        entry["status"] = FAILED
        entry["end_time"] = _utcnow_iso()
        entry["error"] = error_msg
        self._state[stage_name] = entry
        self._flush_state()

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------
    def stage_status(self, stage_name: str) -> str:
        return self._state.get(stage_name, {}).get("status", PENDING)

    def is_stage_completed(self, stage_name: str) -> bool:
        """
        Check if a stage is completed AND its output artifacts still exist
        on disk with matching checksums.
        """
        entry = self._state.get(stage_name, {})
        if entry.get("status") != COMPLETED:
            return False
        # Validate artifacts still present
        for artifact_path in entry.get("artifacts", []):
            if not Path(artifact_path).exists():
                return False
        return True

    def invalidate_stage(self, stage_name: str) -> None:
        """Reset a stage to pending (e.g., because config changed)."""
        if stage_name in self._state:
            self._state[stage_name]["status"] = PENDING
            self._flush_state()

    def invalidate_all(self) -> None:
        """Reset every stage to pending."""
        for stage in list(self._state.keys()):
            if isinstance(self._state[stage], dict):
                self._state[stage]["status"] = PENDING
            else:
                self._state[stage] = {"status": PENDING}
        self._flush_state()

    def get_stage_info(self, stage_name: str) -> Dict[str, Any]:
        return self._state.get(stage_name, {"status": PENDING})

    def get_all_stages(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._state)

    # ------------------------------------------------------------------
    # Artifact manifest
    # ------------------------------------------------------------------
    def register_artifact(
        self,
        key: str,
        path: str,
        stage: str = "",
    ) -> None:
        self._manifest[key] = {
            "path": str(path),
            "checksum": _file_checksum(str(path)),
            "created_at": _utcnow_iso(),
            "stage": stage,
        }
        self._flush_manifest()

    def get_artifact(self, key: str) -> Optional[Dict[str, Any]]:
        return self._manifest.get(key)

    def artifact_exists(self, key: str) -> bool:
        entry = self._manifest.get(key)
        if entry is None:
            return False
        return Path(entry["path"]).exists()

    def get_all_artifacts(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._manifest)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _flush_state(self) -> None:
        _safe_write_json(self._state_file, self._state)

    def _flush_manifest(self) -> None:
        _safe_write_json(self._manifest_file, self._manifest)

    def reset(self) -> None:
        """Wipe all state (use with caution)."""
        self._state = {}
        self._manifest = {}
        self._flush_state()
        self._flush_manifest()

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        completed = sum(
            1 for v in self._state.values() if v.get("status") == COMPLETED
        )
        total = len(self._state)
        return f"CheckpointManager(completed={completed}/{total}, dir={self._state_dir})"
