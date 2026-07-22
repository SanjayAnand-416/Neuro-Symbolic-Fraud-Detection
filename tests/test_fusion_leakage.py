import numpy as np

from models.fusion import _empirical_cdf


def test_test_rank_uses_train_reference_only():
    reference = np.array([0.1, 0.2, 0.9])
    values = np.array([0.2, 0.8])
    np.testing.assert_allclose(_empirical_cdf(reference, values), [2 / 3, 2 / 3])
