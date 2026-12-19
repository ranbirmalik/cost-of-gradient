import numpy as np


def generate_linear_data(n, d, rho, sigma, rng):
    covariance = (1 - rho) * np.eye(d) + rho * np.ones((d, d))

    A = rng.multivariate_normal(
        mean=np.zeros(d),
        cov=covariance,
        size=n,
    )

    w_true = rng.normal(size=d)
    noise = rng.normal(size=n)

    b = A @ w_true + sigma * noise

    return A, b, w_true
