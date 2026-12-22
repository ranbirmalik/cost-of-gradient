from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.ridge import batch_gradient, full_gradient, sample_batch

plt.style.use("ggplot")


# Experimental configuration

rng = np.random.default_rng(42)

n = 40
d = 5
lam = 0.1
m = 8
N = 100_000


# Controlled synthetic dataset

A = rng.normal(size=(n, d))
w_true = rng.normal(size=d)
b = A @ w_true + 0.1 * rng.normal(size=n)

parameters = [np.zeros(d), rng.normal(size=d)]

counts = np.arange(1, N + 1)

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

fig.suptitle(
    "Numerical Verification of Mini-Batch Unbiasedness", fontsize=15, fontweight="bold"
)


for row, w in enumerate(parameters):
    true_grad = full_gradient(A, b, w, lam)

    print(f"\nParameter vector {row + 1}")
    print("w:", w)
    print("Full gradient:", true_grad)

    for replace in [True, False]:
        label = "With replacement" if replace else "Without replacement"

        # Independently sample fresh batches at fixed w

        gradients = np.zeros((N, d))

        for k in range(N):
            indices = sample_batch(n, m, rng, replace)

            gradients[k] = batch_gradient(A, b, w, lam, indices)

        # Cumulative mean of sampled gradients

        running_mean = np.cumsum(gradients, axis=0) / counts[:, None]

        empirical_mean = running_mean[-1]

        errors = np.linalg.norm(running_mean - true_grad, axis=1)

        # Monte Carlo standard error for each component

        standard_error = gradients.std(axis=0, ddof=1) / np.sqrt(N)

        standardised_error = (empirical_mean - true_grad) / standard_error

        print(f"\n{label}")
        print("Empirical mean:", empirical_mean)
        print("Estimation error:", errors[-1])
        print("Standard errors:", standard_error)
        print("Standardised errors:", standardised_error)

        # Plot running mean of first gradient component

        ax[row, 0].semilogx(counts, running_mean[:, 0], label=label, linewidth=1.5)

        # Plot error across all gradient components

        ax[row, 1].loglog(counts, errors, label=label, linewidth=1.5)

    ax[row, 0].axhline(
        true_grad[0], color="black", linestyle="--", label="True gradient component"
    )

    ax[row, 0].set_title(f"Running mean — Parameter vector {row + 1}")

    ax[row, 0].set_xlabel("Number of sampled batches")
    ax[row, 0].set_ylabel("First gradient component")
    ax[row, 0].legend()

    ax[row, 1].set_title(f"Estimation error — Parameter vector {row + 1}")

    ax[row, 1].set_xlabel("Number of sampled batches")
    ax[row, 1].set_ylabel(r"$\|\hat{g}_N(w)-\nabla F(w)\|_2$")
    ax[row, 1].legend()


# Save figure

fig.tight_layout()

output = Path(__file__).resolve().parents[1] / "figures" / "phase_1"
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "unbiasedness_verification.png", dpi=300, bbox_inches="tight")

plt.show()
