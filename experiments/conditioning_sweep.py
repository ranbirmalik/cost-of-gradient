"""Conditioning follow-up: paired correlation sweep with equal-work tuning/evaluation.

Run from the cost-of-gradient repository with its Python environment.
No changes to the original experiments or their results.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.synthetic_common import (
    N, D, SIGMA, LAM, W, BATCH_SIZES, STEP_SIZES,
    TUNING_SEEDS, EVALUATION_SEEDS, run_trial,
)
from src.data import generate_linear_data
from src.ridge import hessian, exact_optimum, full_gradient


def result_path(output, rho, seed, grid):
    return output / f"rho_{rho:.6f}_seed_{seed}_{grid}.npz"


def run_setting(rho, seed, grid_name, output):
    path = result_path(output, rho, seed, grid_name)
    if path.exists():
        return path
    A, b, w_true = generate_linear_data(N, D, rho, SIGMA, np.random.default_rng(seed))
    H = hessian(A, LAM)
    eig = np.linalg.eigvalsh(H)
    w_star = exact_optimum(A, b, LAM)
    residual = np.linalg.norm(full_gradient(A, b, w_star, LAM))
    assert residual < 1e-10
    # Fine sensitivity uses a common quarter-decade grid extending below
    # the original lower bound, which was selected by baseline SGD.
    steps = STEP_SIZES if grid_name == "coarse" else np.logspace(-5, 0, 21)
    shape = (len(BATCH_SIZES), len(steps), len(TUNING_SEEDS))
    tune = np.full(shape, np.inf)
    failures = np.zeros(shape, dtype=bool)
    unstable = (BATCH_SIZES[:, None] == N) & (steps[None, :] >= 2 / eig[-1])
    cached = {}
    coarse_path = result_path(output, rho, seed, "coarse")
    if grid_name == "fine" and coarse_path.exists():
        with np.load(coarse_path) as old:
            for j, gamma in enumerate(steps):
                match = np.flatnonzero(np.isclose(old["steps"], gamma, rtol=1e-12, atol=0))
                if len(match):
                    k = match[0]
                    cached[j] = (old["tune_final_gaps"][:, k].copy(),
                                 old["tune_failures"][:, k].copy())
    checkpoints = np.arange(0, W + 1, N)
    gaps = np.full((len(BATCH_SIZES), len(EVALUATION_SEEDS), len(checkpoints)), np.inf)
    eval_failed = np.zeros(gaps.shape[:2], dtype=bool)
    selected = np.empty(len(BATCH_SIZES))
    for i, m in enumerate(BATCH_SIZES):
        for j, gamma in enumerate(steps):
            if j in cached:
                tune[i,j], failures[i,j] = cached[j][0][i], cached[j][1][i]
                continue
            for k, run_seed in enumerate(TUNING_SEEDS):
                work, traj, failed = run_trial(A, b, H, w_star, int(m), gamma, run_seed)
                failures[i,j,k] = failed
                if not failed:
                    np.testing.assert_array_equal(work, checkpoints)
                    tune[i,j,k] = traj[-1]
        med = np.median(tune[i], axis=1)
        eligible = ~failures[i].any(axis=1) & np.isfinite(med) & ~unstable[i]
        if not eligible.any():
            raise RuntimeError(f"No eligible step size: rho={rho}, seed={seed}, m={m}")
        selected[i] = steps[np.argmin(np.where(eligible, med, np.inf))]
        for k, run_seed in enumerate(EVALUATION_SEEDS):
            work, traj, failed = run_trial(A, b, H, w_star, int(m), selected[i], run_seed)
            eval_failed[i,k] = failed
            if not failed:
                np.testing.assert_array_equal(work, checkpoints)
                gaps[i,k] = traj
    np.savez_compressed(
        path, rho=rho, data_seed=seed, grid=grid_name, n=N, d=D, lam=LAM, sigma=SIGMA,
        eigenvalues=eig, kappa=eig[-1]/eig[0], gradient_residual=residual,
        initial_gap=0.5*w_star@H@w_star, w_true=w_true,
        batch_sizes=BATCH_SIZES, steps=steps, selected=selected,
        tuning_seeds=TUNING_SEEDS, evaluation_seeds=EVALUATION_SEEDS,
        tune_final_gaps=tune, tune_failures=failures, full_gd_unstable=unstable,
        checkpoints=checkpoints, trajectories=gaps, eval_failures=eval_failed,
    )
    return path


def report(path):
    with np.load(path) as r:
        med = np.median(r["trajectories"][:, :, -1], axis=1)
        print(f"rho={r['rho']:.6f} seed={r['data_seed']} grid={r['grid']} "
              f"kappa={r['kappa']:.4f} "
              f"steps={r['selected']} med={med} "
              f"winner={r['batch_sizes'][np.argmin(med)]} "
              f"eval_fail={r['eval_failures'].sum()}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rhos", type=float, nargs="+", required=True)
    p.add_argument("--data-seeds", type=int, nargs="+", default=[42])
    p.add_argument("--grid", choices=["coarse", "fine"], default="coarse")
    p.add_argument("--output", type=Path, default=Path("results/conditioning"))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if not all(0 <= rho < 1 for rho in args.rhos):
        p.error("rho must be in [0, 1)")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_setting, r, s, args.grid, args.output)
                for r in args.rhos for s in args.data_seeds]
        for job in as_completed(jobs):
            report(job.result())


if __name__ == "__main__":
    main()
