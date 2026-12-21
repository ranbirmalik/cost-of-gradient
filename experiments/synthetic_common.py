import numpy as np

from src.data import generate_linear_data
from src.optimizers import run_optimizer
from src.ridge import exact_optimum, hessian

N = 4096
D = 20
RHO = 0
SIGMA = 1
LAM = 0.01
W = 50 * N

DATA_SEED = 42
TUNING_SEEDS = np.arange(1000, 1020)
EVALUATION_SEEDS = np.arange(2000, 2020)

BATCH_SIZES = np.array([1, 32, N])
STEP_SIZES = np.logspace(-4, 0, 9)


def make_problem():
    A, b, _ = generate_linear_data(N, D, RHO, SIGMA, np.random.default_rng(DATA_SEED))

    H = hessian(A, LAM)
    w_star = exact_optimum(A, b, LAM)

    return A, b, H, w_star


def run_trial(A, b, H, w_star, m, gamma, seed):
    work, trajectory, diverged = run_optimizer(
        A, b, LAM, np.zeros(D), m, gamma, W, np.random.default_rng(seed)
    )

    error = trajectory - w_star

    with np.errstate(over="ignore", invalid="ignore"):
        gaps = 0.5 * np.sum((error @ H) * error, axis=1)

    invalid = ~np.isfinite(gaps)
    gaps[invalid] = np.inf

    failed = diverged or invalid.any() or work[-1] != W

    return work, gaps, failed
