import numpy as np

from src.ridge import (
    batch_gradient,
    full_gradient,
    individual_gradient,
)


def run_optimizer(A, b, lam, w0, m, gamma, W, rng, *, replace=False):
    n = A.shape[0]

    if not 1 <= m <= n:
        raise ValueError("Batch size must be between 1 and n.")

    if W < 0 or W % n != 0:
        raise ValueError("Work budget must be a multiple of n.")

    w = np.asarray(w0, dtype=float).copy()
    work = 0

    checkpoints = [0]
    trajectory = [w.copy()]
    diverged = False

    with np.errstate(over="ignore", invalid="ignore"):
        for epoch in range(W // n):
            if m == n and not replace:
                w -= gamma * full_gradient(A, b, w, lam)
                work += n

            else:
                indices = rng.integers(0, n, size=n) if replace else rng.permutation(n)

                for start in range(0, n, m):
                    batch = indices[start : start + m]

                    if m == 1:
                        i = batch[0]
                        g = individual_gradient(A[i], b[i], w, lam)
                    else:
                        g = batch_gradient(A, b, w, lam, batch)

                    w -= gamma * g
                    work += len(batch)

            checkpoints.append(work)
            trajectory.append(w.copy())

            if not np.all(np.isfinite(w)):
                diverged = True
                break

    return (
        np.array(checkpoints),
        np.array(trajectory),
        diverged,
    )
