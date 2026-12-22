"""RE01/RE02: UCI Energy Efficiency, equal-work ridge optimisation."""

import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_energy_efficiency, prepare_energy_data
from src.optimizers import run_optimizer
from src.ridge import exact_optimum, full_gradient, hessian, objective

DATA = Path("data/energy_efficiency.csv")
RESULTS = Path("results/phase_3")
FIGURES = Path("figures/phase_3")
LAM = 0.01
SPLIT_SEED = 42
EPOCHS = 50
STEP_SIZES = np.logspace(-4, 0, 9)
TUNING_SEEDS = np.arange(3000, 3030)
EVAL_SEEDS = np.arange(4000, 4030)
CHECK_SEED = 5000


def trial(A, b, H, w_star, m, gamma, seed, replace=False):
    n, d = A.shape
    start = perf_counter()
    work, trajectory, diverged = run_optimizer(
        A,
        b,
        LAM,
        np.zeros(d),
        int(m),
        gamma,
        EPOCHS * n,
        np.random.default_rng(seed),
        replace=replace,
    )
    seconds = perf_counter() - start
    error = trajectory - w_star
    with np.errstate(over="ignore", invalid="ignore"):
        gaps = 0.5 * np.sum((error @ H) * error, axis=1)
    invalid = ~np.isfinite(gaps)
    gaps[invalid] = np.inf
    failed = diverged or invalid.any() or work[-1] != EPOCHS * n
    np.testing.assert_array_equal(work, n * np.arange(len(work)))
    return work, gaps, failed, seconds


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = load_energy_efficiency(DATA)
    A, b, train, test, mean, scale, y_mean = prepare_energy_data(rows, SPLIT_SEED)
    n, d = A.shape
    batches = np.array([1, 32, n])
    checkpoints = n * np.arange(EPOCHS + 1)
    # Rounded logarithmic spacing at whole-epoch common work checkpoints.
    plot_epochs = np.unique(np.rint(np.geomspace(1, EPOCHS, 20)).astype(int))
    H = hessian(A, LAM)
    L = np.linalg.eigvalsh(H)[-1]
    w_star = exact_optimum(A, b, LAM)
    residual = np.linalg.norm(full_gradient(A, b, w_star, LAM))
    assert residual < 1e-10
    np.testing.assert_allclose(A.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(A.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(b.mean(), 0, atol=1e-12)
    f_star = objective(A, b, w_star, LAM)
    # Verify objective-gap identity away from cancellation near optimum.
    np.testing.assert_allclose(
        objective(A, b, np.zeros(d), LAM) - f_star,
        0.5 * w_star @ H @ w_star,
        rtol=1e-12,
    )
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    print(f"Data: {rows.shape}, train/test={n}/{len(test)}, sha256={digest}")
    print(
        f"lambda={LAM}, W={EPOCHS * n}, F*={f_star:.12g}, ||grad F*||={residual:.3e}",
        flush=True,
    )
    np.savez(
        RESULTS / "RE00_preprocessing.npz",
        train_indices=train,
        test_indices=test,
        feature_mean=mean,
        feature_std=scale,
        response_mean=y_mean,
        w_star=w_star,
        hessian=H,
        f_star=f_star,
        gradient_residual=residual,
        split_seed=SPLIT_SEED,
        lam=LAM,
        L=L,
        dataset_sha256=digest,
    )

    # RE01: same grid for all methods, select only zero-failure configurations.
    shape = (len(batches), len(STEP_SIZES), len(TUNING_SEEDS))
    final_gaps = np.full(shape, np.inf)
    tune_failed = np.zeros(shape, dtype=bool)
    tune_work = np.zeros(shape, dtype=int)
    for i, m in enumerate(batches):
        for j, gamma in enumerate(STEP_SIZES):
            for k, seed in enumerate(TUNING_SEEDS):
                work, gaps, failed, _ = trial(A, b, H, w_star, m, gamma, seed)
                tune_failed[i, j, k] = failed
                tune_work[i, j, k] = work[-1]
                if not failed:
                    final_gaps[i, j, k] = gaps[-1]
            print(
                f"m={m:3d} gamma={gamma:.6g} median={np.median(final_gaps[i, j]):.6e} "
                f"failures={tune_failed[i, j].sum()}/{len(TUNING_SEEDS)}",
                flush=True,
            )
    medians = np.median(final_gaps, axis=2)
    # Full GD is not contractive for gamma >= 2/L even if no overflow occurs.
    unstable = (batches[:, None] == n) & (STEP_SIZES[None, :] >= 2 / L)
    eligible = ~tune_failed.any(axis=2) & np.isfinite(medians) & ~unstable
    if not eligible.any(axis=1).all():
        raise RuntimeError(
            "No fully successful step-size configuration for one or more methods"
        )
    chosen = np.argmin(np.where(eligible, medians, np.inf), axis=1)
    selected = STEP_SIZES[chosen]
    np.savez(
        RESULTS / "RE01_step_sizes.npz",
        batch_sizes=batches,
        step_sizes=STEP_SIZES,
        seeds=TUNING_SEEDS,
        final_gaps=final_gaps,
        failures=tune_failed,
        actual_work=tune_work,
        median_gaps=medians,
        selected_step_sizes=selected,
        checkpoints=checkpoints,
        full_gd_unstable=unstable,
    )
    np.savetxt(
        RESULTS / "RE01_summary.csv",
        [
            [
                m,
                gamma,
                medians[i, j],
                tune_failed[i, j].sum(),
                int(unstable[i, j]),
                int(j == chosen[i]),
            ]
            for i, m in enumerate(batches)
            for j, gamma in enumerate(STEP_SIZES)
        ],
        delimiter=",",
        header="batch_size,step_size,median_gap,failures,full_gd_unstable,selected",
        comments="",
        fmt=["%d", "%.9g", "%.9e", "%d", "%d", "%d"],
    )

    # RE02: independent evaluation seeds, not the tuning seeds.
    shape = (len(batches), len(EVAL_SEEDS), len(checkpoints))
    trajectories = np.full(shape, np.inf)
    failures = np.zeros(shape[:2], dtype=bool)
    actual_work = np.zeros(shape[:2], dtype=int)
    seconds = np.zeros(shape[:2])
    for i, (m, gamma) in enumerate(zip(batches, selected)):
        for k, seed in enumerate(EVAL_SEEDS):
            work, gaps, failed, duration = trial(A, b, H, w_star, m, gamma, seed)
            trajectories[i, k, : len(gaps)] = gaps
            failures[i, k] = failed
            actual_work[i, k] = work[-1]
            seconds[i, k] = duration
        print(
            f"Selected m={m}: gamma={gamma:.6g}, median final gap={np.median(trajectories[i, :, -1]):.6e}, "
            f"failures={failures[i].sum()}/{len(EVAL_SEEDS)}",
            flush=True,
        )
    # One inherited sampling-protocol check (m=32, its selected gamma).
    check_work, check_gaps, check_failed, _ = trial(
        A, b, H, w_star, 32, selected[1], CHECK_SEED, replace=True
    )
    np.savez(
        RESULTS / "RE02_equal_work.npz",
        batch_sizes=batches,
        step_sizes=selected,
        seeds=EVAL_SEEDS,
        checkpoints=checkpoints,
        plot_epochs=plot_epochs,
        trajectories=trajectories,
        failures=failures,
        actual_work=actual_work,
        wall_seconds=seconds,
        replacement_seed=CHECK_SEED,
        replacement_work=check_work,
        replacement_gaps=check_gaps,
        replacement_failed=check_failed,
    )
    print(f"Replacement check: final gap={check_gaps[-1]:.6e}; failed={check_failed}")
    if failures.any():
        raise RuntimeError(
            "Evaluation failures retained in NPZ; inspect them before plotting"
        )
    median = np.median(trajectories, axis=1)
    lo, hi = np.percentile(trajectories, [10, 90], axis=1)
    np.savetxt(
        RESULTS / "RE02_summary.csv",
        [
            [m, selected[i], w, median[i, j], lo[i, j], hi[i, j]]
            for i, m in enumerate(batches)
            for j, w in enumerate(checkpoints)
        ],
        delimiter=",",
        header="batch_size,step_size,work,median_gap,p10,p90",
        comments="",
        fmt=["%d", "%.9g", "%d", "%.9e", "%.9e", "%.9e"],
    )
    print("Epoch | SGD | Mini-batch | Full GD")
    for e in [0, 1, 2, 5, 10, 20, 50]:
        print(f"{e:5d} | " + " | ".join(f"{x:.6e}" for x in median[:, e]))

    plt.style.use("ggplot")
    # Mask failures and label them explicitly; finite gaps are log10 colours.
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = np.where(
        eligible, np.log10(np.maximum(medians, np.finfo(float).tiny)), np.nan
    )
    im = ax.imshow(colors, aspect="auto", cmap="viridis_r")
    ax.grid(False)
    for i, m in enumerate(batches):
        for j, gamma in enumerate(STEP_SIZES):
            label = (
                f"{medians[i, j]:.1e}" + (" *" if j == chosen[i] else "")
                if eligible[i, j]
                else f"UNSTABLE\n{medians[i, j]:.1e}"
                if unstable[i, j]
                else f"FAIL\n{tune_failed[i, j].sum()}/{len(TUNING_SEEDS)}"
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if eligible[i, j] else "black",
                bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1)
                if eligible[i, j]
                else None,
            )
    ax.set_xticks(range(len(STEP_SIZES)), [f"{x:.3g}" for x in STEP_SIZES])
    ax.set_yticks(range(len(batches)), [str(x) for x in batches])
    ax.set_xlabel("Step size gamma (* selected)")
    ax.set_ylabel("Batch size")
    ax.set_title("RE01 — UCI Energy Efficiency: median final objective gap")
    fig.colorbar(im, ax=ax, label="log10(median final gap)")
    fig.tight_layout()
    fig.savefig(
        FIGURES / "RE01_step_size_sensitivity.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (m, gamma) in enumerate(zip(batches, selected)):
        x = checkpoints[plot_epochs]
        (line,) = ax.loglog(
            x,
            median[i, plot_epochs],
            marker="o",
            markersize=3,
            label=f"m={m}, gamma={gamma:.3g}",
        )
        ax.fill_between(
            x, lo[i, plot_epochs], hi[i, plot_epochs], color=line.get_color(), alpha=0.2
        )
    ax.set_xlabel("Work (example-gradient evaluations)")
    ax.set_ylabel(r"Objective gap $F(w)-F(w^*)$")
    ax.set_title(
        "RE02 — Heating load: equal-work optimisation\nMedian and 10th–90th percentile (30 runs)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "RE02_equal_work.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Timing is reported separately, with no effect on the work comparison.
    tmed = np.median(seconds, axis=1)
    tlow, thigh = np.percentile(seconds, [10, 90], axis=1)
    np.savetxt(
        RESULTS / "RE02_timing_summary.csv",
        np.column_stack([batches, tmed, tlow, thigh]),
        delimiter=",",
        header="batch_size,median_seconds,p10_seconds,p90_seconds",
        comments="",
        fmt=["%d", "%.9e", "%.9e", "%.9e"],
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(m) for m in batches], tmed, yerr=[tmed - tlow, thigh - tmed], capsize=4)
    ax.set_yscale("log")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Optimizer wall-clock time (seconds)")
    ax.set_title("RE02 — Separate exploratory runtime comparison")
    fig.tight_layout()
    fig.savefig(FIGURES / "RE02_wall_clock.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
