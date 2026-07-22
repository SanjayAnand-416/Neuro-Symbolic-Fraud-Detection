"""Small, dependency-light contracts for raw competition inputs."""
from __future__ import annotations

from typing import Iterable

import pandas as pd


REQUIRED_LABEL_COLUMNS = {"account_id", "is_mule"}
REQUIRED_ACCOUNT_COLUMNS = {"account_id"}
REQUIRED_TRANSACTION_COLUMNS = {"account_id"}


def validate_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    """Raise a useful error when a source table cannot meet the pipeline contract."""
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{name} must contain at least one row")


def validate_labels(labels: pd.DataFrame) -> None:
    validate_columns(labels, REQUIRED_LABEL_COLUMNS, "train_labels")
    if labels["account_id"].isna().any() or labels["account_id"].duplicated().any():
        raise ValueError("train_labels.account_id must be non-null and unique")
    values = set(labels["is_mule"].dropna().unique())
    if not values.issubset({0, 1, False, True}):
        raise ValueError("train_labels.is_mule must be binary")
