from pathlib import Path

import numpy as np

from experiments.synthetic_common import (
    BATCH_SIZES,
    STEP_SIZES,
    TUNING_SEEDS,
    make_problem,
    run_trial,
)


def main():
    A, b, H, w_star = make_problem()

    shape = (len(BATCH_SIZES), len(STEP_SIZES), len(TUNING_SEEDS))

    final_gaps = np.full(shape, np.inf)
    failures = np.zeros(shape, dtype=bool)
    actual_work = np.zeros(shape, dtype=int)

    for i, m in enumerate(BATCH_SIZES):
        for j, gamma in enumerate(STEP_SIZES):
            for k, seed in enumerate(TUNING_SEEDS):
                work, gaps, failed = run_trial(A, b, H, w_star, m, gamma, seed)

                failures[i, j, k] = failed
                actual_work[i, j, k] = work[-1]

                if not failed:
                    final_gaps[i, j, k] = gaps[-1]

            median = np.median(final_gaps[i, j])

            print(
                f"m={m:4d} | gamma={gamma:.6f} | "
                f"median={median:.6e} | "
                f"failures={failures[i, j].sum()}/20",
                flush=True,
            )

    medians = np.median(final_gaps, axis=2)
    selected = np.full(len(BATCH_SIZES), np.nan)

    print("\nSelected step sizes:")

    for i, m in enumerate(BATCH_SIZES):
        eligible = ~failures[i].any(axis=1) & np.isfinite(medians[i])

        if eligible.any():
            j = np.argmin(np.where(eligible, medians[i], np.inf))
            selected[i] = STEP_SIZES[j]

        print(f"m={m}: gamma={selected[i]}")

    output = Path("results/phase_2")
    output.mkdir(parents=True, exist_ok=True)

    np.savez(
        output / "SE01_step_sizes.npz",
        batch_sizes=BATCH_SIZES,
        step_sizes=STEP_SIZES,
        seeds=TUNING_SEEDS,
        final_gaps=final_gaps,
        failures=failures,
        actual_work=actual_work,
        median_gaps=medians,
        selected_step_sizes=selected,
    )


if __name__ == "__main__":
    main()
