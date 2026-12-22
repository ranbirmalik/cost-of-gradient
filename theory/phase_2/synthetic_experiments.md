# Phase 2 — Synthetic Data Experiments

## 1. Objective

Investigate the effect of mini-batch size on optimisation accuracy
under a fixed budget of individual gradient evaluations.

The comparison considers SGD, mini-batch gradient descent and
full gradient descent, using a common ridge regression objective.

## 2. Experimental configuration

Synthetic observations are generated independently according to

```math
a_i\sim\mathcal N(0,\Sigma_\rho),
\qquad
\Sigma_\rho=(1-\rho)I_d+\rho\mathbf1\mathbf1^\top.
```

Responses are generated using

```math
\mathbf b=Aw_{\mathrm{true}}+\sigma\varepsilon,
```

where the entries of $w_{\mathrm{true}}$ and $\varepsilon$
are independently standard normally distributed.

| Parameter | Value |
|---|---:|
| Observations | 4096 |
| Features | 20 |
| Feature correlation | 0 |
| Noise standard deviation | 1 |
| Regularisation | 0.01 |
| Batch sizes | 1, 32, 4096 |
| Maximum work budget | 204800 |
| Dataset seed | 42 |
| Initialisation | Zero vector |

The same dataset and initialisation are used throughout.

## 3. Optimisation and work accounting

Each method performs updates of the form

```math
w_{t+1}=w_t-\gamma g_{B_t}(w_t).
```

A batch of size $m$ is charged exactly $m$ individual
gradient evaluations. Thus, after $T$ updates,

```math
W=mT.
```

Random reshuffling is performed independently at the beginning
of each epoch for the stochastic methods. Full gradient descent
is deterministic.

Objective gaps are recorded at common work checkpoints

```math
W\in\lbrace 0,n,2n,\ldots,50n\rbrace .
```

Objective-gap monitoring and computation of the reference
minimiser are excluded from the optimisation work budget.

## 4. Accuracy metric

The exact ridge reference minimiser is computed numerically
by solving the normal equations.

Objective suboptimality is evaluated using the quadratic identity

```math
F(w)-F(w^{\ast})=\frac12(w-w^{\ast})^\top H(w-w^{\ast}),
```

avoiding cancellation near the optimum.

The measured gradient norm at the computed minimiser is
approximately $8.39\times10^{-15}$.

## 5. SE01 — Step-size selection

The same geometric grid is used for every batch size:

```math
\gamma\in\lbrace 10^{-4},10^{-3.5},\ldots,10^0\rbrace .
```

Each configuration is evaluated using twenty tuning seeds
(1000–1019). The selection criterion is the lowest median
final objective gap among configurations without numerical
failures.

Of the 540 attempted runs, 60 encountered numerical divergence.
All failures occurred for SGD at the three largest step sizes.

| Batch size | Selected step size | Median final gap |
|---:|---:|---:|
| 1 | 0.0001 | 7.495e-6 |
| 32 | 0.00316228 | 7.268e-6 |
| 4096 | 1.0 | 3.473e-29 |

These are the best step sizes on the prescribed grid, not
necessarily the globally optimal step sizes.

![Step-size sensitivity](../../figures/phase_2/SE01_step_size_sensitivity.png)

[Experiment](../../experiments/synthetic_step_sizes.py) |
[Numerical summary](../../results/phase_2/SE01_summary.csv)

## 6. SE02 — Equal-work comparison

The selected step sizes are evaluated using twenty separate
evaluation seeds (2000–2019). All sixty runs completed
the prescribed work budget without numerical failure.

The reported trajectories show median objective gaps and
10th–90th percentile intervals. The intervals quantify
optimisation variability on the fixed dataset.

| Batch size | Median final objective gap |
|---:|---:|
| 1 | 7.455e-6 |
| 32 | 7.132e-6 |
| 4096 | 3.473e-29 |

Full gradient descent achieved the lowest median objective
gap at every positive recorded work checkpoint.

![Equal-work comparison](../../figures/phase_2/SE02_equal_work.png)

[Experiment](../../experiments/synthetic_equal_work.py) |
[Numerical summary](../../results/phase_2/SE02_summary.csv)

## 7. Interpretation

The empirical Hessian has a condition number of approximately
1.296, indicating a well-conditioned optimisation problem.

Full gradient descent benefits from favourable spectral
geometry and the absence of stochastic gradient estimation
error. Its final objective gap is effectively at numerical
precision.

The stochastic methods exhibit persistent fluctuations
associated with their constant step sizes and stochastic
updates.

These results demonstrate that smaller batches do not
necessarily provide superior optimisation accuracy under
equal computational work.

## 8. Limitations

- The results concern one fixed, well-conditioned synthetic dataset.
- Work checkpoints do not resolve sub-epoch behaviour.
- Step sizes are selected for the final work budget rather
  than independently for each intermediate budget.
- The results concern optimisation accuracy, not
  statistical generalisation.
- Exploratory wall-clock timings depend on implementation,
  hardware and numerical vectorisation.

[Timing summary](../../results/phase_2/SE02_timing_summary.csv)

## 9. Numerical verification

The optimisation implementation was tested for parameter
updates, work accounting and numerical divergence detection.

All 17 automated tests passed during development.
