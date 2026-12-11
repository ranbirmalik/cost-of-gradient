import numpy as np


def objective(A, b, w, lam):
    n = A.shape[0]
    r = A @ w - b

    return (r @ r) / (2 * n) + (lam / 2) * (w @ w)


def individual_loss(a_i, b_i, w, lam):
    r = a_i @ w - b_i

    return 0.5 * r**2 + (lam / 2) * (w @ w)


def individual_gradient(a_i, b_i, w, lam):
    return a_i * (a_i @ w - b_i) + lam * w


def full_gradient(A, b, w, lam):
    n = A.shape[0]

    return A.T @ (A @ w - b) / n + lam * w


def hessian(A, lam):
    n, d = A.shape

    return A.T @ A / n + lam * np.eye(d)


def exact_optimum(A, b, lam):
    n = A.shape[0]

    H = hessian(A, lam)
    rhs = A.T @ b / n

    return np.linalg.solve(H, rhs)


def batch_objective(A, b, w, lam, indices):
    return objective(A[indices], b[indices], w, lam)


def batch_gradient(A, b, w, lam, indices):
    A_B = A[indices]
    b_B = b[indices]

    m = len(indices)

    return A_B.T @ (A_B @ w - b_B) / m + lam * w


def sample_batch(n, m, rng, replace=True):
    return rng.choice(n, size=m, replace=replace)
