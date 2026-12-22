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


def load_energy_efficiency(path):
    expected = [f"X{i}" for i in range(1, 9)] + ["Y1", "Y2"]
    with open(path, encoding="utf-8") as f:
        if f.readline().strip().split(",") != expected:
            raise ValueError("Unexpected UCI Energy Efficiency columns.")
    rows = np.loadtxt(path, delimiter=",", skiprows=1)
    if rows.shape != (768, 10) or not np.all(np.isfinite(rows)):
        raise ValueError("Expected 768 complete observations with 10 columns.")
    return rows


def prepare_energy_data(rows, seed=42):
    """Split first, then compute training-only feature and Y1 statistics."""
    indices = np.random.default_rng(seed).permutation(len(rows))
    n_train = int(0.8 * len(rows))
    train, test = indices[:n_train], indices[n_train:]
    X = rows[train, :8]
    y = rows[train, 8]  # Heating load; never use cooling load (Y2).
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    if np.any(scale == 0):
        raise ValueError("A training feature has zero standard deviation.")
    y_mean = y.mean()
    return (X - mean) / scale, y - y_mean, train, test, mean, scale, y_mean
