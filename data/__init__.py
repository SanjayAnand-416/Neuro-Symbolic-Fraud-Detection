"""
hydra_mulenet.data
==================
Data ingestion, canonical model building, and leakage-safe splitting.
"""

from .ingestion import DataIngestion
from .canonical import CanonicalDataModel
from .splits import LeakageSafeSplitter

__all__ = [
    "DataIngestion",
    "CanonicalDataModel",
    "LeakageSafeSplitter",
]
