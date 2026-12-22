# Phase 0 — The Two-Loss Quadratic Example

## 1. Problem formulation

Consider two individual loss functions without regularisation:

```math
f_1(w)=\frac12w^2,\qquad
f_2(w)=\frac12(w-4)^2.
```

The average objective is

```math
F(w)=\frac12(f_1(w)+f_2(w))
=\frac12(w-2)^2+2.
```

## 2. Gradient derivation and exact optimum

The individual gradients are

```math
f_1'(w)=w,\qquad f_2'(w)=w-4.
```

The full gradient is

```math
F'(w)=\frac12(f_1'(w)+f_2'(w))=w-2.
```

Since $F''(w)=1>0$, the objective is strictly
convex and has a unique minimiser:

```math
w^{\ast}=2,\qquad F(w^{\ast})=2.
```

The objective suboptimality is therefore

```math
F(w)-F(w^{\ast})=\frac12(w-2)^2.
```

## 3. Gradient disagreement

At $w=1$,

```math
f_1'(1)=1,\qquad f_2'(1)=-3,\qquad F'(1)=-1.
```

The negative full gradient points towards the optimum.
However, the negative gradient of the first loss points
in the opposite direction, increasing the average objective
for every positive step size.

More generally, the individual gradients have opposite
signs throughout $w\in(0,4)$.

## 4. Deterministic and stochastic updates

For a step size $\gamma>0$, full gradient descent gives

```math
w_{t+1}=(1-\gamma)w_t+2\gamma.
```

Single-example stochastic gradient descent gives

```math
w_{t+1}=
\begin{cases}
(1-\gamma)w_t, & I_t=1,\\
(1-\gamma)w_t+4\gamma, & I_t=2.
\end{cases}
```

## 5. Unbiasedness

For fixed $w$, let $I$ be uniformly distributed over
$\lbrace 1,2\rbrace $. Then

```math
\mathbb E[f_I'(w)]
=\frac12w+\frac12(w-4)
=F'(w).
```

Thus, the single-example gradient is an unbiased
estimator of the full gradient. (Something we will explicitly proven in Phase 1.)

## 6. Gradient cancellation at the optimum

At $w^{\ast}=2$,

```math
f_1'(w^{\ast})=2,\qquad
f_2'(w^{\ast})=-2,\qquad
F'(w^{\ast})=0.
```

Although the full gradient vanishes, neither of the
individual gradients do. Consequently, constant-step-size SGD
continues to exhibit stochastic fluctuations even at
the optimum.

This illustrates the origin of the stochastic noise floor.

## 7. Computational work

A full-gradient update requires two example-gradient
evaluations, whereas a single-example stochastic update
requires one.

For a work budget of $W$ example-gradient evaluations,
SGD can perform $W$ updates, while full gradient descent
can perform $\lfloor W/2\rfloor$ updates.

Comparisons at equal iteration counts therefore do not
represent comparisons at equal computational work.

## 8. Numerical investigation

The experiment uses the following configuration:

- Initial parameter: $w_0=1$
- Constant step size: $\gamma=0.5$
- Work budget: $W=100$ example-gradient evaluations
- Independent SGD runs: 500
- Random seed: 42
- Sampling: uniform, with replacement

![Phase 0 numerical investigation](../../figures/phase_0/phase_0_warmup.png)

### Observations

1. The average objective has its unique minimum at $w^{\ast}=2$.

2. Individual gradients disagree in sign over the interval $(0,4)$.

3. Full gradient descent converges towards the optimum, whereas
   constant-step-size SGD exhibits persistent fluctuations.

4. At equal computational work, GD achieves a smaller objective
   gap under the chosen experimental configuration. In this case,
   the suboptimality goes to zero over some threshold computational
   work, whereas SGD shows stochastic fluctuations and never settles.

| Metric | Observed value |
|---|---:|
| Exact optimum | 2.0 |
| Optimal objective | 2.0 |
| Final GD objective gap | $3.9443\times10^{-31}$ |
| Mean final SGD objective gap | 0.685784 |

These observations illustrate the trade-off between gradient
accuracy and computational expenditure. They do not establish
the general superiority of either optimisation method.

### Reproducibility

From the repository root, execute:

```bash
python experiments/warmup.py
```

Source: [warmup.py](../../experiments/warmup.py)
