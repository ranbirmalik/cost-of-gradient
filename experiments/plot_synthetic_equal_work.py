from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("ggplot")

data = np.load("results/phase_2/SE02_equal_work.npz")

batches = data["batch_sizes"]
steps = data["step_sizes"]
work = data["checkpoints"]
trajectories = data["trajectories"]
times = data["wall_seconds"]

# Do not silently exclude failed runs.
if data["failures"].any():
    raise ValueError("Failed runs require separate analysis.")

medians = np.median(trajectories, axis=1)
lower, upper = np.percentile(trajectories, [10, 90], axis=1)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

labels = ["SGD", "Mini-batch GD", "Full GD"]
summary = []

for i, m in enumerate(batches):
    label = f"{labels[i]} (m={m})"

    (line,) = ax[0].semilogy(work, medians[i], label=label)

    color = line.get_color()

    ax[0].fill_between(work, lower[i], upper[i], color=color, alpha=0.18)

    if i < 2:
        ax[1].semilogy(work, medians[i], color=color, label=label)

        ax[1].fill_between(work, lower[i], upper[i], color=color, alpha=0.18)

    for j, W in enumerate(work):
        summary.append([m, steps[i], W, medians[i, j], lower[i, j], upper[i, j]])

for axis in ax:
    axis.set_xlabel("Work (example-gradient evaluations)")
    axis.set_ylabel(r"Objective gap $F(w)-F(w^*)$")
    axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axis.legend()

ax[0].set_title("All three methods")
ax[1].set_title("Stochastic methods — detailed comparison")

fig.suptitle(
    "SE02 — Optimisation accuracy at equal computational work",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout()

output = Path("figures/phase_2")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "SE02_equal_work.png", dpi=300, bbox_inches="tight")

np.savetxt(
    "results/phase_2/SE02_summary.csv",
    summary,
    delimiter=",",
    header="batch_size,step_size,work,median_gap,p10,p90",
    comments="",
    fmt=["%d", "%.9g", "%d", "%.9e", "%.9e", "%.9e"],
)

p10, p90 = np.percentile(times, [10, 90], axis=1)

np.savetxt(
    "results/phase_2/SE02_timing_summary.csv",
    np.column_stack([batches, np.median(times, axis=1), p10, p90]),
    delimiter=",",
    header="batch_size,median_seconds,p10_seconds,p90_seconds",
    comments="",
    fmt=["%d", "%.9e", "%.9e", "%.9e"],
)

plt.close(fig)
