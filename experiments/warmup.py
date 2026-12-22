from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("ggplot")

# ==================================================
# Experimental configuration
# ==================================================

gamma = 0.5
w0 = 1.0
w_star = 2.0
W = 100
runs = 500

rng = np.random.default_rng(42)


# ==================================================
# Loss functions and gradients
# ==================================================


def f1(w):
    return 0.5 * w**2


def f2(w):
    return 0.5 * (w - 4) ** 2


def F(w):
    return (f1(w) + f2(w)) / 2


def gap(w):
    return 0.5 * (w - w_star) ** 2


def full_gradient(w):
    return w - 2


def stochastic_gradient(w, centre):
    return w - centre


# ==================================================
# Full gradient descent
# ==================================================

gd = np.zeros(W // 2 + 1)
gd[0] = w0

for t in range(W // 2):
    gd[t + 1] = gd[t] - gamma * full_gradient(gd[t])


# ==================================================
# Stochastic gradient descent
# ==================================================

sgd = np.zeros((runs, W + 1))
sgd[:, 0] = w0

for t in range(W):
    centres = rng.choice([0.0, 4.0], size=runs)

    sgd[:, t + 1] = sgd[:, t] - gamma * stochastic_gradient(sgd[:, t], centres)


# ==================================================
# Plotting
# ==================================================

w = np.linspace(-1, 5, 400)

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

fig.suptitle(
    "The Cost of a Gradient — Two-Loss Quadratic Example",
    fontsize=16,
    fontweight="bold",
)


# Plot 1: Loss functions

ax[0, 0].plot(w, f1(w), label="Individual loss 1")
ax[0, 0].plot(w, f2(w), label="Individual loss 2")
ax[0, 0].plot(w, F(w), label="Average loss", linewidth=2.5)

ax[0, 0].axvline(w_star, linestyle="--", color="black")

ax[0, 0].scatter(w_star, F(w_star), color="black", zorder=5)

ax[0, 0].set_title("Loss functions")
ax[0, 0].set_xlabel(r"$w$")
ax[0, 0].set_ylabel("Loss")
ax[0, 0].legend()


# Plot 2: Gradient disagreement

ax[0, 1].plot(w, w, label="Individual gradient 1")
ax[0, 1].plot(w, w - 4, label="Individual gradient 2")

ax[0, 1].plot(w, full_gradient(w), label="Full gradient", linewidth=2.5)

ax[0, 1].axhline(0, color="black", linewidth=0.8)
ax[0, 1].axvspan(0, 4, color="grey", alpha=0.15)

ax[0, 1].set_title("Gradient disagreement")
ax[0, 1].set_xlabel(r"$w$")
ax[0, 1].set_ylabel("Gradient")
ax[0, 1].legend()


# Plot 3: Parameter trajectories

ax[1, 0].plot(gd, label="GD", linewidth=2)

ax[1, 0].plot(sgd[0, : len(gd)], label="SGD (one run)")

ax[1, 0].axhline(w_star, linestyle="--", color="black", label=r"$w^*$")

ax[1, 0].set_title("Deterministic vs stochastic updates")
ax[1, 0].set_xlabel("Iteration")
ax[1, 0].set_ylabel(r"$w_t$")
ax[1, 0].legend()


# Plot 4: Equal-work comparison

work = np.arange(0, W + 1, 2)

ax[1, 1].plot(work, gap(gd), label="GD", linewidth=2)

ax[1, 1].plot(work, gap(sgd[:, ::2]).mean(axis=0), label=f"SGD (mean of {runs} runs)")

ax[1, 1].set_title("Suboptimality at equal work")
ax[1, 1].set_xlabel("Example-gradient evaluations")
ax[1, 1].set_ylabel(r"$F(w)-F(w^*)$")
ax[1, 1].legend()


# ==================================================
# Save figure
# ==================================================

fig.tight_layout()

output = Path(__file__).resolve().parents[1] / "figures" / "phase_0"
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "phase_0_warmup.png", dpi=300, bbox_inches="tight")


# ==================================================
# Numerical results
# ==================================================

print("Exact optimum:", w_star)
print("Optimal objective:", F(w_star))
print("Final GD objective gap:", gap(gd[-1]))
print("Mean final SGD objective gap:", gap(sgd[:, -1]).mean())

plt.show()
