from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("ggplot")

data = np.load("results/phase_2/SE01_step_sizes.npz")

batches = data["batch_sizes"]
steps = data["step_sizes"]
medians = data["median_gaps"]
gaps = data["final_gaps"]
failures = data["failures"]
selected = data["selected_step_sizes"]

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
summary = []

for i, m in enumerate(batches):
    finite_medians = np.where(np.isfinite(medians[i]), medians[i], np.nan)

    (line,) = ax[0].loglog(steps, finite_medians, marker="o", label=f"m = {m}")

    color = line.get_color()

    lower = np.full(len(steps), np.nan)
    upper = np.full(len(steps), np.nan)

    for j, gamma in enumerate(steps):
        if not failures[i, j].any():
            lower[j], upper[j] = np.percentile(gaps[i, j], [10, 90])

        summary.append(
            [m, gamma, medians[i, j], failures[i, j].sum(), int(gamma == selected[i])]
        )

    ax[0].fill_between(steps, lower, upper, color=color, alpha=0.15)

    j = np.where(steps == selected[i])[0][0]

    ax[0].scatter(selected[i], medians[i, j], marker="*", s=180, color=color, zorder=5)

    ax[1].semilogx(
        steps, failures[i].sum(axis=1), marker="o", color=color, label=f"m = {m}"
    )

ax[0].set_title("Step-size sensitivity")
ax[0].set_xlabel(r"Step size $\gamma$")
ax[0].set_ylabel(r"Median final objective gap $F(w)-F(w^*)$")
ax[0].legend()

ax[1].set_title("Numerical failures")
ax[1].set_xlabel(r"Step size $\gamma$")
ax[1].set_ylabel("Failed runs (out of 20)")
ax[1].set_yticks([0, 5, 10, 15, 20])
ax[1].legend()

fig.suptitle(
    "SE01 — Step-size selection at equal computational work",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout()

output = Path("figures/phase_2")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "SE01_step_size_sensitivity.png", dpi=300, bbox_inches="tight")

np.savetxt(
    "results/phase_2/SE01_summary.csv",
    summary,
    delimiter=",",
    header="batch_size,step_size,median_gap,failures,selected",
    comments="",
    fmt=["%d", "%.9g", "%.9e", "%d", "%d"],
)

plt.close(fig)
