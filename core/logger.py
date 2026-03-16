"""
HYDRA-MuleNet Structured Logger
================================
Dual-sink logger (console + file) with structured output for pipeline stages,
metrics, and diagnostics.
"""

import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
LOG_DIR = BASE_DIR / "hydra_mulenet" / "logs"
LOG_FILE = LOG_DIR / "hydra.log"

# ---------------------------------------------------------------------------
# Formatter with structured fields
# ---------------------------------------------------------------------------

class StructuredFormatter(logging.Formatter):
    """Formatter that emits structured log lines with stage context."""

    def __init__(self, include_stage: bool = True):
        super().__init__()
        self.include_stage = include_stage

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        level = record.levelname.ljust(8)
        stage = getattr(record, "stage", "GLOBAL")
        msg = record.getMessage()
        if self.include_stage:
            return f"[{ts}] [{level}] [{stage}] {msg}"
        return f"[{ts}] [{level}] {msg}"


# ---------------------------------------------------------------------------
# HydraLogger
# ---------------------------------------------------------------------------

class HydraLogger:
    """
    Structured logger for the HYDRA-MuleNet pipeline.

    Features
    --------
    - Logs to both console (stderr) and a rotating log file.
    - Supports stage-scoped context (stage_start / stage_end).
    - Emits structured metric lines for downstream parsing.
    """

    _instance: Optional["HydraLogger"] = None

    def __init__(
        self,
        name: str = "hydra_mulenet",
        level: int = logging.DEBUG,
        log_file: Optional[Path] = None,
    ):
        self._name = name
        self._current_stage: str = "GLOBAL"
        self._stage_start_times: Dict[str, float] = {}
        self._log_file = log_file or LOG_FILE

        # Ensure log directory exists
        self._log_file.parent.mkdir(parents=True, exist_ok=True)

        # Build underlying Python logger
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.propagate = False

        # Prevent duplicate handlers on re-init
        if not self._logger.handlers:
            self._add_handlers()

    # ------------------------------------------------------------------
    # Singleton accessor (optional convenience)
    # ------------------------------------------------------------------
    @classmethod
    def get_logger(cls, **kwargs) -> "HydraLogger":
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    # ------------------------------------------------------------------
    # Handler setup
    # ------------------------------------------------------------------
    def _add_handlers(self) -> None:
        # Console handler (stderr so stdout stays clean for data)
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.INFO)
        console.setFormatter(StructuredFormatter(include_stage=True))
        self._logger.addHandler(console)

        # File handler
        try:
            fh = logging.FileHandler(str(self._log_file), mode="a", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(StructuredFormatter(include_stage=True))
            self._logger.addHandler(fh)
        except OSError as exc:
            console.handle(
                logging.LogRecord(
                    name=self._name,
                    level=logging.WARNING,
                    pathname=__file__,
                    lineno=0,
                    msg=f"Could not open log file {self._log_file}: {exc}",
                    args=(),
                    exc_info=None,
                )
            )

    # ------------------------------------------------------------------
    # Internal emit helper
    # ------------------------------------------------------------------
    def _emit(self, level: int, msg: str, **kwargs) -> None:
        extra = {"stage": self._current_stage}
        extra.update(kwargs)
        self._logger.log(level, msg, extra=extra)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def info(self, msg: str, **kwargs) -> None:
        self._emit(logging.INFO, msg, **kwargs)

    def warn(self, msg: str, **kwargs) -> None:
        self._emit(logging.WARNING, msg, **kwargs)

    def error(self, msg: str, **kwargs) -> None:
        self._emit(logging.ERROR, msg, **kwargs)

    def debug(self, msg: str, **kwargs) -> None:
        self._emit(logging.DEBUG, msg, **kwargs)

    def critical(self, msg: str, **kwargs) -> None:
        self._emit(logging.CRITICAL, msg, **kwargs)

    # ------------------------------------------------------------------
    # Stage lifecycle
    # ------------------------------------------------------------------
    def stage_start(self, stage_name: str) -> None:
        """Mark the beginning of a pipeline stage."""
        self._current_stage = stage_name
        self._stage_start_times[stage_name] = time.time()
        self._emit(
            logging.INFO,
            f"======== STAGE START: {stage_name} ========",
        )

    def stage_end(self, stage_name: str, status: str = "completed") -> None:
        """Mark the end of a pipeline stage with elapsed time."""
        elapsed = 0.0
        if stage_name in self._stage_start_times:
            elapsed = time.time() - self._stage_start_times.pop(stage_name)
        self._emit(
            logging.INFO,
            f"======== STAGE END: {stage_name} | status={status} | "
            f"elapsed={elapsed:.2f}s ========",
        )
        self._current_stage = "GLOBAL"

    # ------------------------------------------------------------------
    # Metric logging
    # ------------------------------------------------------------------
    def metric(
        self,
        name: str,
        value: Any,
        stage: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a structured metric line for downstream consumption."""
        s = stage or self._current_stage
        parts = [f"METRIC | {name}={value}"]
        if extra:
            for k, v in extra.items():
                parts.append(f"{k}={v}")
        self._current_stage = s
        self._emit(logging.INFO, " | ".join(parts))
        if stage:
            self._current_stage = "GLOBAL"

    # ------------------------------------------------------------------
    # Exception logging
    # ------------------------------------------------------------------
    def exception(self, msg: str, exc: Optional[BaseException] = None) -> None:
        """Log an error with optional exception traceback."""
        if exc is not None:
            self._logger.error(
                msg,
                exc_info=(type(exc), exc, exc.__traceback__),
                extra={"stage": self._current_stage},
            )
        else:
            self._emit(logging.ERROR, msg)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"HydraLogger(name={self._name!r}, file={self._log_file})"
