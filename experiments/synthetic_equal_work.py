from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.synthetic_common import (
    BATCH_SIZES,
    EVALUATION_SEEDS,
    N,
    W,
    make_problem,
    run_trial,
)


def main():
    A, b, H, w_star = make_problem()

    tuning = np.load("results/phase_2/SE01_step_sizes.npz")

    np.testing.assert_array_equal(tuning["batch_sizes"], BATCH_SIZES)

    selected = tuning["selected_step_sizes"]

    assert np.all(np.isfinite(selected))

    checkpoints = np.arange(0, W + 1, N)
    n_seeds = len(EVALUATION_SEEDS)

    shape = (len(BATCH_SIZES), n_seeds, len(checkpoints))

    trajectories = np.full(shape, np.inf)
    failures = np.zeros(shape[:2], dtype=bool)
    actual_work = np.zeros(shape[:2], dtype=int)
    wall_seconds = np.zeros(shape[:2])

    for i, (m, gamma) in enumerate(zip(BATCH_SIZES, selected)):
        for k, seed in enumerate(EVALUATION_SEEDS):
            start = perf_counter()

            work, gaps, failed = run_trial(A, b, H, w_star, m, gamma, seed)

            wall_seconds[i, k] = perf_counter() - start

            np.testing.assert_array_equal(work, checkpoints[: len(work)])

            trajectories[i, k, : len(gaps)] = gaps
            failures[i, k] = failed
            actual_work[i, k] = work[-1]

        print(f"\nBatch size: {m}")
        print(f"Step size: {gamma:.6g}")
        print(f"Failures: {failures[i].sum()}/{n_seeds}")
        print("Median final gap:", np.median(trajectories[i, :, -1]))
        print("Median trial time:", np.median(wall_seconds[i]))

    medians = np.median(trajectories, axis=1)

    print("\nMedian objective gaps at equal work:")
    print("Epoch | SGD | Mini-batch GD | Full GD")

    for e in [0, 1, 2, 5, 10, 20, 50]:
        print(f"{e:5d} | " + " | ".join(f"{x:.6e}" for x in medians[:, e]))

    output = Path("results/phase_2")
    output.mkdir(parents=True, exist_ok=True)

    np.savez(
        output / "SE02_equal_work.npz",
        batch_sizes=BATCH_SIZES,
        step_sizes=selected,
        seeds=EVALUATION_SEEDS,
        checkpoints=checkpoints,
        trajectories=trajectories,
        failures=failures,
        actual_work=actual_work,
        wall_seconds=wall_seconds,
        median_gaps=medians,
    )


if __name__ == "__main__":
    main()
