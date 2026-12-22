from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.ridge import exact_optimum, full_gradient, hessian, objective

plt.style.use("ggplot")


# Experimental configuration

rng = np.random.default_rng(42)

n = 40
d = 5
lam = 0.1
iterations = 500


# Controlled synthetic dataset

A = rng.normal(size=(n, d))
w_true = rng.normal(size=d)

b = A @ w_true + 0.1 * rng.normal(size=n)


# Exact ridge benchmark

H = hessian(A, lam)
w_star = exact_optimum(A, b, lam)
F_star = objective(A, b, w_star, lam)

residual = H @ w_star - A.T @ b / n


# Full gradient descent

gamma = 1 / np.trace(H)

w = np.zeros(d)

objective_gaps = []
parameter_errors = []
gradient_norms = []

for t in range(iterations + 1):
    error = w - w_star
    grad = full_gradient(A, b, w, lam)

    # Numerically stable objective gap
    objective_gaps.append(0.5 * error @ H @ error)

    parameter_errors.append(np.linalg.norm(error))
    gradient_norms.append(np.linalg.norm(grad))

    if t < iterations:
        w = w - gamma * grad


# Numerical results

print("Exact ridge optimum:", w_star)
print("Optimal objective:", F_star)
print("Normal equation residual:", np.linalg.norm(residual))
print("Gradient norm at optimum:", np.linalg.norm(full_gradient(A, b, w_star, lam)))

print("\nGradient descent results")
print("Step size:", gamma)
print("Final parameter:", w)
print("Final objective gap:", objective_gaps[-1])
print("Final parameter error:", parameter_errors[-1])
print("Final gradient norm:", gradient_norms[-1])


# Plotting

fig, ax = plt.subplots(1, 3, figsize=(16, 5))

fig.suptitle(
    "Ridge Regression — Full Gradient Descent Verification",
    fontsize=15,
    fontweight="bold",
)

metrics = [objective_gaps, parameter_errors, gradient_norms]

titles = ["Objective suboptimality", "Parameter error", "Gradient norm"]

labels = [r"$F(w_t)-F(w^*)$", r"$\|w_t-w^*\|_2$", r"$\|\nabla F(w_t)\|_2$"]

for axis, values, title, label in zip(ax, metrics, titles, labels):
    values = np.asarray(values)

    # Zero cannot be displayed on a logarithmic axis
    values = np.where(values > 0, values, np.nan)

    axis.semilogy(values, linewidth=2)
    axis.set_title(title)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(label)

fig.tight_layout()


# Save figure

output = Path(__file__).resolve().parents[1] / "figures" / "phase_1"
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "ridge_verification.png", dpi=300, bbox_inches="tight")

plt.show()
