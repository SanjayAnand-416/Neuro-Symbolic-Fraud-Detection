"""
hydra_mulenet.data
==================
Data ingestion, canonical model building, and leakage-safe splitting.
"""

from hydra_mulenet.data.ingestion import DataIngestion
from hydra_mulenet.data.canonical import CanonicalDataModel
from hydra_mulenet.data.splits import LeakageSafeSplitter

__all__ = [
    "DataIngestion",
    "CanonicalDataModel",
    "LeakageSafeSplitter",
]
