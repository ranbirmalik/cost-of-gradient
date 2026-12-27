"""Summarize saved settings and check the best stable constant-step full GD."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.synthetic_common import N, D, W, SIGMA, LAM, run_trial
from src.data import generate_linear_data
from src.ridge import hessian, exact_optimum


def best_constant_gd(rho, seed):
    A, b, _ = generate_linear_data(N, D, rho, SIGMA, np.random.default_rng(seed))
    H = hessian(A, LAM)
    w_star = exact_optimum(A, b, LAM)
    eig, vectors = np.linalg.eigh(H)
    c = 0.5 * eig * (vectors.T @ w_star)**2
    epochs = W // N
    # The exact-arithmetic final gap is convex in gamma, being a
    # nonnegative weighted sum of convex even powers of affine functions.
    # Its derivative is monotone, so bisection finds its stable minimum.
    lo, hi = 0.0, np.nextafter(2 / eig[-1], 0.0)
    for _ in range(70):
        mid = (lo + hi) / 2
        derivative = -2 * epochs * np.sum(c * eig * (1 - mid * eig)**(2 * epochs - 1))
        if derivative < 0:
            lo = mid
        else:
            hi = mid
    gamma = (lo + hi) / 2
    theoretical = np.sum(c * (1 - gamma * eig)**(2 * epochs))
    work, gaps, failed = run_trial(A, b, H, w_star, N, gamma, 0)
    assert not failed and work[-1] == W
    # Roundoff limits empirical results far above the exact-arithmetic gap.
    return gamma, gaps[-1], theoretical


def summarize(output):
    records = []
    for path in sorted(output.glob("rho_*_seed_*.npz")):
        with np.load(path) as r:
            rho, seed, grid = float(r["rho"]), int(r["data_seed"]), str(r["grid"])
            med = np.median(r["trajectories"][:, :, -1], axis=1)
            p10, p90 = np.percentile(r["trajectories"][:, :, -1], [10,90], axis=1)
            oracle_gamma, oracle_gap, oracle_exact = best_constant_gd(rho, seed)
            rec = dict(
                rho=rho, data_seed=seed, grid=grid, kappa=float(r["kappa"]),
                initial_gap=float(r["initial_gap"]),
                grad_residual=float(r["gradient_residual"]),
                gamma_sgd=r["selected"][0], gamma_mini=r["selected"][1],
                gamma_gd=r["selected"][2], gap_sgd=med[0], gap_mini=med[1],
                gap_gd=med[2], p10_sgd=p10[0], p90_sgd=p90[0],
                p10_mini=p10[1], p90_mini=p90[1],
                oracle_gamma=oracle_gamma, oracle_gd_gap=oracle_gap, oracle_exact_gap=oracle_exact,
                grid_winner=["SGD", "Mini-batch", "GD"][np.argmin(med)],
                oracle_winner=["SGD", "Mini-batch", "GD"][np.argmin([med[0],med[1],oracle_gap])],
                ratio_stoch_to_oracle=min(med[:2])/oracle_gap,
                tuning_failures=int(r["tune_failures"].sum()),
                eval_failures=int(r["eval_failures"].sum()),
            )
            records.append(rec)
    if not records:
        raise RuntimeError("No saved settings found")
    records.sort(key=lambda r: (r["grid"],r["data_seed"],r["rho"]))
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        print(f"{r['grid']:6s} seed={r['data_seed']:2d} rho={r['rho']:.4f} "
              f"k={r['kappa']:8.2f} SGD={r['gap_sgd']:.3e} mini={r['gap_mini']:.3e} "
              f"GD={r['gap_gd']:.3e} best GD={r['oracle_gd_gap']:.3e} "
              f"winner={r['grid_winner']}/{r['oracle_winner']}")
    return records


def plot(records, figures):
    plt.style.use("ggplot")
    figures.mkdir(parents=True, exist_ok=True)
    main = [r for r in records if r["data_seed"] == 42 and r["grid"] == "coarse"]
    if not main:
        return
    k = np.array([r["kappa"] for r in main])
    order = np.argsort(k)
    k = k[order]
    main = [main[i] for i in order]
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(9, 8), sharex=False,
                                   gridspec_kw={"height_ratios": [1.8, 1]})
    colors = {"sgd":"#e24a33", "mini":"#348abd", "gd":"#988ed5"}
    for method, name in [("sgd","SGD (m=1)"), ("mini","Mini-batch (m=32)"),
                         ("gd","Full GD (m=4096)")]:
        col = colors[method]
        ax.plot(k, [r[f"gap_{method}"] for r in main], "o-", color=col, label=name)
        if method != "gd":
            ax.fill_between(k, [r[f"p10_{method}"] for r in main],
                            [r[f"p90_{method}"] for r in main], color=col, alpha=.13)
    ax.plot(k, [r["oracle_gd_gap"] for r in main], "x--", color="#444444",
            label="Best stable constant-step GD")
    ax.set(xscale="log", yscale="log", xlabel="Empirical Hessian condition number (full sweep)", ylabel="Final objective gap",
           title="Conditioning sweep: equal work (50 epochs)")
    ax.legend(fontsize=9, loc="best")
    # The ratio panel is restricted to the transition region, so the
    # near-machine-precision baseline does not obscure the crossover.
    pivot = [r for r in main if .35 <= r["rho"] <= .5]
    pk = [r["kappa"] for r in pivot]
    for method, name in [("sgd","SGD / best GD"), ("mini","Mini-batch / best GD")]:
        zoom.plot(pk, [r[f"gap_{method}"]/r["oracle_gd_gap"] for r in pivot],
                  "o-", color=colors[method], label=name)
    # Fine-grid runs probe whether the original grid limits stochastic
    # accuracy; compare the better stochastic median to the GD oracle.
    fine = [r for r in records if r["data_seed"] == 42 and r["grid"] == "fine"]
    if fine:
        fine.sort(key=lambda r:r["kappa"])
        zoom.plot([r["kappa"] for r in fine], [r["ratio_stoch_to_oracle"] for r in fine],
                  "s--", color="#467d34", label="Fine-grid best stochastic / best GD")
    other = [r for r in records if r["grid"] == "coarse" and r["data_seed"] != 42]
    for seed in sorted({r["data_seed"] for r in other}):
        rows = sorted([r for r in other if r["data_seed"] == seed], key=lambda r:r["kappa"])
        zoom.plot([r["kappa"] for r in rows], [r["ratio_stoch_to_oracle"] for r in rows],
                  ".--", alpha=.65, label=f"Best stochastic / best GD (seed {seed})")
    zoom.axhline(1, color="black", lw=1.1, linestyle=":", label="Equal final gap")
    zoom.set(xscale="linear", yscale="log", xlabel="Empirical Hessian condition number (crossover region)",
             ylabel="Gap relative to best GD")
    zoom.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(figures / "conditioning_sweep.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results/conditioning"))
    p.add_argument("--figures", type=Path, default=Path("figures/conditioning"))
    args = p.parse_args()
    records = summarize(args.results)
    plot(records, args.figures)


if __name__ == "__main__":
    main()
