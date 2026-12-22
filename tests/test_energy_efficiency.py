import numpy as np

from src.data import prepare_energy_data


def test_training_only_preprocessing():
    rows = np.random.default_rng(123).normal(size=(768, 10))
    A, b, train, test, mean, scale, y_mean = prepare_energy_data(rows)
    assert A.shape == (614, 8)
    assert b.shape == (614,)
    assert len(test) == 154
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(768))
    np.testing.assert_allclose(A.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(A.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(b.mean(), 0, atol=1e-12)
    np.testing.assert_allclose(mean, rows[train, :8].mean(axis=0))
    np.testing.assert_allclose(scale, rows[train, :8].std(axis=0))
    np.testing.assert_allclose(y_mean, rows[train, 8].mean())
    # Changing held-out data and the unused cooling target cannot affect training.
    rows[test] += 1e6
    rows[:, 9] += 1e6
    A2, b2, *_ = prepare_energy_data(rows)
    np.testing.assert_array_equal(A, A2)
    np.testing.assert_array_equal(b, b2)
