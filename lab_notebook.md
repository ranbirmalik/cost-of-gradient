# Research Lab Notebook

## NV01: Two-loss quadratic example

**Objective:** Illustrate gradient disagreement, stochastic
fluctuations and equal-work comparisons.

**Prediction:** Full gradient descent approaches the exact
optimum, while constant-step-size SGD exhibits persistent
fluctuations due to non-vanishing individual gradients.

**Observation:** The numerical results agree with the prediction.
At a work budget of 100, the GD objective gap is $3.9443\times10^{-31}$
(effectively zero), while the mean SGD objective gap across 500 runs is
approximately 0.685784.

**Numerical refinement:** The objective gap is evaluated using
the exact identity $F(w)-F(w^{\ast})=\frac12(w-2)^2$ to avoid
floating-point cancellation near the optimum.

**Plotting convention:** Matplotlib with ggplot styling.

**Limitation:** The comparison is specific to the selected
initialisation, step size and two-loss objective.

**Status:** Numerical investigation successfully executed.

## NV02 — Gradient verification

**Objective:** Verify analytical individual, full and mini-batch
gradients using central finite differences.

**Method:** Compare analytical and numerical gradients on a
controlled dataset, with additional tests for gradient
decomposition, regularisation and consistency across batch sizes.
Repeated indices are included to verify correct handling of
sampling with replacement.

**Observation:** All analytical gradients agreed with their
numerical approximations within the specified tolerances.
The regularisation contribution and special cases of
single-example and full-batch gradients were also verified.

**Numerical tolerances:** Central finite differences were
computed with a perturbation of $h=10^{-6}$, using a relative
tolerance of $10^{-6}$ and an absolute tolerance of $10^{-8}$
for gradient comparisons.

**Limitation:** Numerical verification is performed on controlled
test cases and complements, rather than replaces, the
analytical derivations.

**Status:** Complete. All 13 automated ridge regression tests passed.


## NV03 — Exact ridge benchmark

**Objective:** Compute and verify the ridge minimiser by
solving the normal equations.

**Method:** Direct linear-system solution using
`numpy.linalg.solve`.

**Observation:** The normal equation residual and gradient
norm at the computed optimum were approximately
$4.5776\times10^{-16}$ and $3.6537\times10^{-16}$,
respectively. The rank-deficient test also passed.

**Status:** Verified.

## NV04 — Numerical verification of unbiasedness

**Objective:** Verify that the empirical mean of independently
sampled mini-batch gradients approaches the full gradient.

**Method:** Sample 100,000 batches at each of two fixed parameter
vectors under both sampling models.

**Observation:** All 20 component-wise discrepancies were within
two estimated Monte Carlo standard errors.

**Limitation:** Finite-sample numerical agreement supports,
but does not replace, the mathematical proof of unbiasedness.

**Status:** Numerical verification successful.

## NV05 — Full gradient descent verification

**Objective:** Verify convergence of full gradient descent
towards the computed ridge benchmark.

**Prediction:** All three error metrics should decrease
towards numerical precision.

**Observation:** After 500 iterations, the objective gap
estimate, parameter error and gradient norm were approximately
$3.4884\times10^{-31}$, $1.0134\times10^{-15}$ and
$5.0585\times10^{-16}$, respectively.

**Limitation:** The experiment uses a small controlled synthetic
dataset. It verifies implementation correctness but does not
constitute the formal Task 2 investigation.

**Status:** Verified.


## SE01 — Step-size selection and sensitivity

**Objective:** Determine appropriate constant step sizes for
each batch size using a common geometric grid.

**Method:** Nine step sizes, three batch sizes and twenty tuning
seeds per configuration, with a work budget of 204800 individual
gradient evaluations.

**Prediction:** Larger batches may permit larger stable step sizes.

**Observation:** The selected step sizes were 0.0001, 0.00316228
and 1.0 for batch sizes 1, 32 and 4096, respectively.
Sixty of the 540 attempted runs encountered numerical divergence.

**Limitation:** Selection is restricted to the prescribed grid
and fixed final work budget.

**Status:** Complete.

## SE02 — Equal-work comparison

**Objective:** Compare optimisation accuracy across batch sizes
at common computational-work checkpoints.

**Method:** Use the selected step sizes from SE01 and twenty
fresh evaluation seeds per method.

**Observation:** All sixty runs completed successfully.
Final median objective gaps were approximately 7.455e-6,
7.132e-6 and 3.473e-29 for SGD, mini-batch GD and full GD.

Full GD achieved the lowest median objective gap at every
positive recorded checkpoint.

**Interpretation:** The well-conditioned Hessian favours
rapid deterministic convergence, while constant-step-size
stochastic methods exhibit persistent fluctuations.

**Limitation:** Results are specific to a single synthetic
dataset, with checkpoints recorded at complete epochs.
Step sizes were selected for the final work budget.

**Status:** Complete.


## RE00 — UCI Energy Efficiency benchmark

**Method:** Fixed seed-42 80/20 split (614 training and 154 test
rows), training-only feature scaling and response centring, heating
load as the target. Exact ridge optimum found using the normal equations.
Incomplete mini-batches average and charge their actual number of examples.

**Observation:** Benchmark gradient residual approximately 8.07e-14.
All 21 automated tests pass.

## RE01 — Step-size selection

**Method:** Same nine-point geometric grid for all methods, fixed
lambda=0.01 and 50 training epochs (30,700 example gradients), with 30
tuning seeds per configuration.

**Observation:** Selected step sizes for batches 1, 32 and 614 were
0.00316228, 0.0316228 and 0.316228. Ninety of 810 runs had numerical
failures, and the largest full-GD step size was unstable without overflow.

## RE02 — Equal-work comparison

**Method:** Thirty fresh evaluation seeds per method; plot median
and 10th–90th percentile at common work checkpoints.

**Observation:** All 90 evaluation runs completed. Final median gaps
were 0.0155244, 0.0435054 and 0.211263 for SGD, mini-batch GD and full GD.
SGD had the lowest median gap at every positive checkpoint, reversing the
Phase 2 ranking. Timing and a sampling-with-replacement check were reported
separately. The result concerns optimisation on a fixed training objective,
not held-out prediction error.

**Status:** Core experiment complete.

## CE01 — Supervisor follow-up: condition number and equal-work accuracy (27 December 2026)

**Hypothesis:** Increasing Hessian conditioning through feature correlation
may favour stochastic optimisation over full GD at fixed example-gradient work.

**Method:** Retune SE01/SE02 at 15 correlations with the original data seed and
fixed 204,800-example budget; repeat three correlations on two new dataset
seeds. Use a 21-point common finer step-size grid near the crossover. In an
additional sensitivity check, minimize GD's exact-arithmetic final gap over
stable constant step sizes, then measure the gap with the original optimiser.

**Observation:** The common coarse grid suggests a switch near condition numbers
8.64–10.78, but misses better stable full-GD steps. Against the stronger
deterministic benchmark and finer-grid stochastic runs, seed 42 changes
winner between 17.70 and 19.45. All three datasets favour GD near 16 and a
stochastic method near 23; near 19 the ranking is mixed.

**Limitation:** Correlation also changes gradient noise and initial-error
spectral projections. The transition is configuration-specific; the SGD versus
mini-batch ordering need not be monotone.

**Verification:** 25 saved settings; 1,500 evaluation runs, zero evaluation
failures; exact reproduction of original SE02 trajectories; all 21 existing
tests passed.

**Status:** Follow-up complete. [Full results](theory/conditioning/conditioning.md).
