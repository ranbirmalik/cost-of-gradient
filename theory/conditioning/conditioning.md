# Conditioning and the equal-work crossover

## Research question

Does deterioration in the condition number of the ridge Hessian coincide with a change in the batch size that achieves the smallest objective suboptimality under fixed example-gradient work?

Motivation: the original synthetic baseline (condition number approximately 1.296) favoured full gradient descent, whereas the UCI Energy Efficiency training objective (condition number approximately 372.27) favoured SGD. These are different problems; their comparison alone does not isolate conditioning.

## Controlled synthetic protocol

Repeat SE01/SE02 using the original linear data generator with the equicorrelation covariance family

```math
\Sigma_\rho=(1-\rho)I_d+\rho\mathbf1\mathbf1^\top.
```

For fixed dataset seed, the underlying true coefficient vector and noise realization are held fixed while the feature covariance changes. In the population, the covariance eigenvalues are $1-\rho$ (multiplicity $d-1$) and $1+(d-1)\rho$ (multiplicity one). The population ridge Hessian therefore has condition number

```math
\frac{1+(d-1)\rho+\lambda}{1-\rho+\lambda}.
```

The experiment uses the eigenvalues of the **actual empirical Hessian** $H=A^\top A/n+\lambda I$, not this population approximation. We calculate the ratio of the largest to the smallest eigenvalue.

Fixed parameters: $n=4096$, $d=20$, $\sigma=1$, $\lambda=0.01$, zero initialisation, random reshuffling, batches of size 1, 32 and 4096, and 50 epochs (204,800 example-gradient evaluations). The reference optimum is computed using the original ridge solver and gaps are evaluated by the stable quadratic identity. Each batch size is tuned anew at each setting using the common nine-point geometric step-size grid, 20 tuning seeds (1000–1019) and minimum median final objective gap among configurations without numerical failure. Full-GD step sizes outside the stable interval are excluded. Twenty fresh evaluation seeds (2000–2019) give the reported medians and 10th–90th percentiles. Full GD is deterministic.

A finer common grid of 21 quarter-decade steps between $10^{-5}$ and $1$ is used around the transition for dataset seed 42, extending below the original grid's minimum. Independent dataset seeds 43 and 44 repeat the coarse-grid comparison at three correlations near the transition. These checks test sensitivity to step-size discretisation and data realization respectively.

## Stronger full-GD benchmark

A coarse grid may substantially underestimate full GD's performance: as the largest Hessian eigenvalue increases, the grid can skip over the best stable step size. We therefore also optimize the stable constant step size for full GD directly, without imposing a discretised grid.

Write the eigendecomposition $H=Q\mathrm{diag}(h_i)Q^\top$ and $z=Q^\top(w_0-w^{\ast})$. For $T=50$ full-GD steps with a constant $\gamma$,

```math
F(w_T)-F(w^{\ast})=\frac12\sum_i h_i z_i^2(1-\gamma h_i)^{2T}.
```

This exact-arithmetic expression is convex in $\gamma$ because each term is a nonnegative weighted even power of an affine function. Its monotone derivative is used in bisection to minimize it over the stable interval $\gamma\in[0,2/h_{\max})$. The resulting step size is then used in the original implementation to measure the actual final gap. Near numerical precision the measured and exact-arithmetic gaps can differ. This is an extra, deliberately favourable deterministic benchmark, not a replacement for the common-grid experiment.

## Results

For dataset seed 42 the original nine-point grid switches from full GD to mini-batch GD between $\rho=0.25$ and $0.30$ (empirical condition numbers 8.64 and 10.78). This early apparent switch is substantially explained by the coarse grid: at $\rho=0.30$, the measured GD gap is $6.89\times10^{-3}$ on the original grid but only $1.85\times10^{-8}$ with the stronger GD benchmark. Thus the raw grid-based switch is not a robust estimate of the conditioning crossover.

The key fine-grid sensitivity results (20 fresh evaluation seeds per method, seed 42):

| Correlation | Empirical condition number | SGD median | Mini-batch median | Best stable GD | Winner |
|---:|---:|---:|---:|---:|---|
| 0.400 | 16.09 | 2.886e-5 | 3.010e-5 | 9.762e-6 | GD |
| 0.425 | 17.70 | 3.686e-5 | 3.839e-5 | 2.428e-5 | GD |
| 0.450 | 19.45 | 4.254e-5 | 4.468e-5 | 7.281e-5 | SGD |
| 0.475 | 21.37 | 7.007e-5 | 7.485e-5 | 2.139e-4 | SGD |

Thus for the original data seed the observed crossover is bracketed by **condition numbers 17.70–19.45** (correlations 0.425–0.450). This is a sampled bracket, not a proof of uniqueness or an exactly identified threshold.

### Independent dataset check

Best stochastic median divided by best stable GD gap, using the original common grid for stochastic methods. A ratio less than 1 favours a stochastic method.

| Dataset seed | At correlation 0.40 (condition number ~16) | At 0.45 (~19) | At 0.50 (~23) |
|---:|---:|---:|---:|
| 42 | 7.52 | 0.993 | 0.089 |
| 43 | 8.57 | 0.877 | 0.203 |
| 44 | 8.35 | 1.36 | 0.306 |

All three datasets favour GD near condition number 16, while all three favour a stochastic method near condition number 23. Results around 19 are mixed; the original seed's coarse-grid comparison at 19.45 is nearly tied. The fine-grid sensitivity (seed 42 only) strengthens its stochastic advantage at that point. Hence the broader empirical transition region in these experiments is approximately **16–23**.

At higher conditioning on seed 42, SGD also beats both mini-batch and even best stable constant-step GD at condition numbers 185.63 and 354.45, with final median SGD gaps 3.906e-4 and 5.506e-4 respectively. The relative ordering of SGD and mini-batch GD is not monotone over the sweep, and their percentile intervals can overlap. It is therefore inappropriate to claim a universal SGD-versus-mini-batch threshold.

![Conditioning sweep](../../figures/conditioning/conditioning_sweep.png)

The top panel shows the common-grid medians with 10th–90th percentile bands and the stronger deterministic benchmark. The lower panel shows stochastic-to-best-GD gap ratios in the transition region, including the additional dataset seeds and the finer-grid check. Lines connect sampled settings for readability; they are not interpolated estimates of the true crossover.

## Interpretation and limitations

For deterministic GD, a large condition number makes it difficult for a single stable constant step size to efficiently reduce errors across all eigendirections. The stability constraint depends on the largest Hessian eigenvalue, while the smallest eigenvalues determine slow directions. Smaller batches can take many more parameter updates at the same example-gradient work budget, potentially making progress before full GD has significantly reduced error in these directions. Stochastic fluctuations nevertheless limit constant-step accuracy.

This experiment supports an association between conditioning and the relative effectiveness of stochastic methods in this covariance family. It does not establish conditioning as the only causal variable: changing feature correlation also changes gradient-noise geometry, the response signal and the spectral projections of the initial error. The crossover depends on the dataset, work budget, tuning protocol, regularisation and batch sizes; only three independent datasets were used in the near-transition check. Percentile bands measure random reshuffling variability, not uncertainty over all datasets. No held-out error, wall-clock comparison or alternative step-size schedule is studied.

## Verification and reproducibility

25 saved settings, each with 60 evaluation runs, for a total of 1,500 completed evaluation runs and zero evaluation failures. Every saved trajectory has the expected 51 whole-epoch checkpoints. The original Phase 2 result for the zero-correlation case is reproduced exactly, including selected step sizes and all trajectories. All 21 pre-existing automated tests pass. Numerical tuning failures are retained in the NPZ files.

Run from repository root in the existing virtual environment:

```bash
python -m experiments.conditioning_sweep --rhos 0 0.1 0.2 0.5 0.8 0.9 0.95 0.99
python -m experiments.conditioning_sweep --rhos 0.25 0.3 0.35 0.4 0.425 0.45 0.475
python -m experiments.conditioning_sweep --rhos 0.4 0.45 0.5 --data-seeds 43 44
python -m experiments.conditioning_sweep --rhos 0.4 0.425 0.45 0.475 --grid fine
python -m experiments.summarize_conditioning
```

The script reuses existing saved settings if present, and the fine grid reuses matching coarse-grid tuning trials if available. To regenerate everything, choose a new empty output directory with the sweep's `--output` option and pass the corresponding directory to the summarizer's `--results` option. The raw NPZ files contain tuning/evaluation seeds and trajectories, instability flags, empirical eigenvalues, selected steps and failures. The summary CSV is at `results/conditioning/summary.csv`.

