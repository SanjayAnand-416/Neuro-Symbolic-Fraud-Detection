import pandas as pd
import pytest

from data.schema import validate_labels


def test_label_contract_accepts_binary_unique_labels():
    validate_labels(pd.DataFrame({"account_id": ["a", "b"], "is_mule": [0, 1]}))


def test_label_contract_rejects_duplicates():
    with pytest.raises(ValueError, match="unique"):
        validate_labels(pd.DataFrame({"account_id": ["a", "a"], "is_mule": [0, 1]}))
