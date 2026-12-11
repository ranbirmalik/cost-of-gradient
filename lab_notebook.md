# Research Lab Notebook

## 2026-12-11 — NV01: Two-loss quadratic example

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
the exact identity $F(w)-F(w^*)=\frac12(w-2)^2$ to avoid
floating-point cancellation near the optimum.

**Plotting convention:** Matplotlib with ggplot styling.

**Limitation:** The comparison is specific to the selected
initialisation, step size and two-loss objective.

**Status:** Numerical investigation successfully executed.
