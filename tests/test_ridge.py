from itertools import combinations, product

import numpy as np

from src.ridge import (
    batch_gradient,
    batch_objective,
    exact_optimum,
    full_gradient,
    hessian,
    individual_gradient,
    individual_loss,
    objective,
)

# Controlled test dataset
A = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0]])

b = np.array([1.0, 2.0, 3.0])
w = np.array([0.5, -0.3])
lam = 0.1


def finite_difference(f, w, h=1e-6):
    grad = np.zeros_like(w)

    for j in range(len(w)):
        e = np.zeros_like(w)
        e[j] = 1.0

        grad[j] = (f(w + h * e) - f(w - h * e)) / (2 * h)

    return grad


def test_individual_gradient():
    for i in range(len(b)):
        analytical = individual_gradient(A[i], b[i], w, lam)

        numerical = finite_difference(lambda x: individual_loss(A[i], b[i], x, lam), w)

        np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-8)


def test_full_gradient():
    analytical = full_gradient(A, b, w, lam)

    numerical = finite_difference(lambda x: objective(A, b, x, lam), w)

    np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-8)


def test_gradient_decomposition():
    gradients = np.array(
        [individual_gradient(A[i], b[i], w, lam) for i in range(len(b))]
    )

    np.testing.assert_allclose(gradients.mean(axis=0), full_gradient(A, b, w, lam))


def test_regularisation():
    difference = full_gradient(A, b, w, lam) - full_gradient(A, b, w, 0)

    np.testing.assert_allclose(difference, lam * w)


def test_exact_optimum():
    w_star = exact_optimum(A, b, lam)

    assert np.linalg.norm(full_gradient(A, b, w_star, lam)) < 1e-10


def test_normal_equations():
    w_star = exact_optimum(A, b, lam)

    residual = hessian(A, lam) @ w_star - A.T @ b / len(b)

    assert np.linalg.norm(residual) < 1e-10


def test_rank_deficient_optimum():
    A_rd = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])

    w_star = exact_optimum(A_rd, b, lam)

    assert np.linalg.norm(full_gradient(A_rd, b, w_star, lam)) < 1e-10


def test_batch_gradient():
    # Repeated index deliberately included
    indices = np.array([0, 0, 2])

    analytical = batch_gradient(A, b, w, lam, indices)

    numerical = finite_difference(lambda x: batch_objective(A, b, x, lam, indices), w)

    np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-8)


def test_single_example_batch():
    for i in range(len(b)):
        np.testing.assert_allclose(
            batch_gradient(A, b, w, lam, np.array([i])),
            individual_gradient(A[i], b[i], w, lam),
        )


def test_full_batch():
    indices = np.arange(len(b))

    np.testing.assert_allclose(
        batch_gradient(A, b, w, lam, indices), full_gradient(A, b, w, lam)
    )


def test_batch_regularisation():
    indices = np.array([0, 0, 2])

    difference = batch_gradient(A, b, w, lam, indices) - batch_gradient(
        A, b, w, 0, indices
    )

    np.testing.assert_allclose(difference, lam * w)


def test_unbiasedness_with_replacement():
    batches = list(product(range(len(b)), repeat=2))

    gradients = np.array([batch_gradient(A, b, w, lam, np.array(B)) for B in batches])

    np.testing.assert_allclose(gradients.mean(axis=0), full_gradient(A, b, w, lam))


def test_unbiasedness_without_replacement():
    batches = list(combinations(range(len(b)), 2))

    gradients = np.array([batch_gradient(A, b, w, lam, np.array(B)) for B in batches])

    np.testing.assert_allclose(gradients.mean(axis=0), full_gradient(A, b, w, lam))
