import numpy as np
import pytest

from src.data import generate_linear_data
from src.optimizers import run_optimizer
from src.ridge import batch_gradient


@pytest.mark.parametrize("m", [1, 2, 3, 7, 8])
def test_optimizer(m):
    A, b, _ = generate_linear_data(8, 3, 0, 1, np.random.default_rng(42))

    w0 = np.zeros(3)
    lam = 0.01
    gamma = 0.01

    work, trajectory, diverged = run_optimizer(
        A, b, lam, w0, m, gamma, 16, np.random.default_rng(123)
    )

    # Verify computational work.
    np.testing.assert_array_equal(work, [0, 8, 16])

    # Independently reconstruct the expected updates.
    rng = np.random.default_rng(123)
    w = w0.copy()

    for epoch in range(2):
        indices = np.arange(8) if m == 8 else rng.permutation(8)

        for start in range(0, 8, m):
            batch = indices[start : start + m]
            w -= gamma * batch_gradient(A, b, w, lam, batch)

        np.testing.assert_allclose(trajectory[epoch + 1], w)

    assert not diverged
    np.testing.assert_array_equal(w0, np.zeros(3))


def test_divergence_detection():
    A = np.full((4, 1), 2.0)
    b = np.zeros(4)
    w0 = np.array([1e308])

    work, trajectory, diverged = run_optimizer(
        A, b, 0.01, w0, 4, 1.0, 12, np.random.default_rng(42)
    )

    assert diverged
    assert work[-1] == 4
    assert not np.all(np.isfinite(trajectory[-1]))


def test_sampling_with_replacement():
    A, b, _ = generate_linear_data(8, 3, 0, 1, np.random.default_rng(42))
    w0 = np.zeros(3)
    m, lam, gamma = 3, 0.01, 0.01
    work, trajectory, diverged = run_optimizer(
        A, b, lam, w0, m, gamma, 16, np.random.default_rng(123), replace=True
    )
    np.testing.assert_array_equal(work, [0, 8, 16])
    rng = np.random.default_rng(123)
    w = w0.copy()
    for epoch in range(2):
        indices = rng.integers(0, 8, size=8)
        for start in range(0, 8, m):
            w -= gamma * batch_gradient(A, b, w, lam, indices[start:start + m])
        np.testing.assert_allclose(trajectory[epoch + 1], w)
    assert not diverged
