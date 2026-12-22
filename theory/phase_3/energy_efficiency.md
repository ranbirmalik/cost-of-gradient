# Phase 3 — UCI Energy Efficiency

## 1. Objective and dataset

Repeat the equal-work ridge optimisation comparison of Part 2 on the
UCI Energy Efficiency dataset (Tsanas and Xifara, 2012). The dataset
contains 768 simulated building configurations and eight features.
The response is heating load (Y1); cooling load (Y2) is excluded.

Source: [UCI Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency),
[official CSV](https://archive.ics.uci.edu/static/public/242/data.csv).
Dataset DOI: [10.24432/C51307](https://doi.org/10.24432/C51307).
The dataset is licensed under CC BY 4.0; it is retained unchanged in
`data/energy_efficiency.csv`. SHA-256:
`db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f`.

## 2. Preprocessing and benchmark

A fixed seeded permutation (seed 42) assigns 614 rows to training and
154 to the held-out test set. The feature means and population standard
deviations are computed on the training rows only. Each training feature
is transformed by subtracting its training mean and dividing by its
training standard deviation. The training heating response is centred
by its training mean. Every method uses this identical training objective.
No held-out errors are evaluated in this Core investigation.

No intercept is included in the centred regression. Indeed, if an
unpenalised intercept $c$ were fitted before centring, the first-order
condition in $c$ would be $c=\bar y-\bar x^\top w$ (using the design
matrix in the corresponding coordinate system). After feature and
response centring both means vanish, so the optimal intercept is zero.
In centred-feature coordinates and original response units it is the
training response mean. It is not a penalised slope coefficient.

The training ridge minimiser is computed by solving the normal equations
with `numpy.linalg.solve`. The benchmark objective is approximately
4.8747501 and the gradient residual norm is $8.07\times10^{-14}$.
The stable quadratic identity is used for objective gaps:

```math
F(w)-F(w^{\ast})=\tfrac12(w-w^{\ast})^\top H(w-w^{\ast}).
```

The data split indices, preprocessing statistics, benchmark and source
hash are saved in `results/phase_3/RE00_preprocessing.npz`.

## 3. Experimental protocol

| Parameter | Value |
|---|---:|
| Training observations | 614 |
| Held-out observations | 154 |
| Features | 8 |
| Regularisation | 0.01 |
| Initialisation | Zero vector |
| Batch sizes | 1, 32, 614 |
| Work budget | 30,700 (50 epochs) |
| Tuning seeds | 3000–3029 |
| Evaluation seeds | 4000–4029 |

The regularisation, work budget and geometric step-size grid retain the
Part 2 baseline as methodological choices; the official statement requires
a fixed regularisation and common grid rather than specific numeric values.
The same partition and initialisation are used in every run.

Random reshuffling is performed once per epoch. With batch size 32,
there are 19 complete batches of 32 and one partial batch of 6.
The partial gradient averages only those 6 examples and consumes 6
example-gradient evaluations. Total work is $W=\sum_t |B_t|$, and every
completed epoch consumes exactly 614 evaluations. Full GD is deterministic.

The main plot uses common approximately geometrically spaced whole-epoch
checkpoints on log–log axes (rounded from 20 geometrically spaced epochs,
with duplicates removed). All 51 epoch checkpoints, including zero work,
are saved numerically; zero work is excluded from the log-scale plot.
Reference-optimum computation and objective-gap evaluation do not count
as optimisation work.

## 4. RE01 — Step-size selection

All methods use the half-decade grid from $10^{-4}$ to $10^0$.
Thirty tuning seeds are used per configuration. Choose the smallest
median final objective gap among configurations with no numerical
failures, excluding analytically non-contractive full-GD settings
($\gamma\ge 2/L$, where $L$ is the largest Hessian eigenvalue).
The latter safeguard has no effect on the winning grid points.

Of 810 tuning runs, 90 encountered numerical failures (SGD at the two
largest step sizes and mini-batch GD at the largest). Full GD at step
size 1 also became unstable: its final gap was about $9.86\times10^{44}$
though still representable in floating point. It is marked separately.

| Batch size | Selected step size | Tuning median final gap |
|---:|---:|---:|
| 1 | 0.00316228 | 0.0250485 |
| 32 | 0.0316228 | 0.0458312 |
| 614 | 0.316228 | 0.211263 |

![Step-size sensitivity](../../figures/phase_3/RE01_step_size_sensitivity.png)

[Grid results](../../results/phase_3/RE01_summary.csv)

## 5. RE02 — Equal-work comparison

Thirty fresh seeds per method evaluate the selected step sizes. All
90 runs reached the full work budget. The plot shows medians and the
10th–90th percentile interval; the full-GD interval collapses to its
curve because its trajectory is deterministic on this fixed split.

| Batch size | Median final objective gap | 10th percentile | 90th percentile |
|---:|---:|---:|---:|
| 1 | 0.0155244 | 0.00690238 | 0.0387443 |
| 32 | 0.0435054 | 0.0396441 | 0.0575606 |
| 614 | 0.211263 | 0.211263 | 0.211263 |

SGD has the lowest median objective gap at **every positive recorded
checkpoint**; mini-batch GD is second. This reverses the ordering of
Part 2, where full GD won every positive checkpoint. The outcome
illustrates that the equal-work ranking depends on the objective and
step sizes, not solely on gradient-estimation accuracy. The training
Hessian condition number here is approximately 372, much larger than
about 1.30 in Part 2. This is consistent with slow full-GD convergence
along low-curvature directions, but a single fixed-dataset comparison
does not establish a causal relationship.

![Equal-work comparison](../../figures/phase_3/RE02_equal_work.png)

[Trajectory summary](../../results/phase_3/RE02_summary.csv) |
[Experiment](../../experiments/energy_efficiency.py)

A separate sampling check repeats the selected mini-batch configuration
with independent uniform sampling with replacement (seed 5000), drawing
614 examples per epoch and retaining the partial batch rule. It reaches
the full work budget with a final gap of approximately 0.06658. A single
check is not a statistical comparison of the sampling schemes.

Wall-clock optimisation timings are reported separately and describe
this implementation and hardware, not the work metric.

![Wall-clock timing](../../figures/phase_3/RE02_wall_clock.png)

## 6. Limitations and reproducibility

The study covers one split, one fixed value of regularisation, one shared
step-size grid and constant step sizes at a 50-epoch budget. The best
step sizes are grid-optimal under the selection rule, not globally optimal.
Variation measures optimisation randomness on the same training data,
not sampling uncertainty over train/test partitions. No claim about
held-out prediction error or statistical generalisation follows.
Cross-validation, split replication, detailed spectral diagnostics,
feature recoding and decreasing step sizes are deferred.

Run from the repository root:

```bash
python -m pytest -q
python -m experiments.energy_efficiency
```

No additional dependencies are required. All 21 automated tests pass,
including incomplete-batch accounting, sampling with replacement and
training-only preprocessing.
