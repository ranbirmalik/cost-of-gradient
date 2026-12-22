# Phase 1 — Mathematical Foundations of Ridge Regression

## 1. Notation and problem formulation

Let

- $n$ denote the number of observations.
- $d$ denote the number of features.
- $a_i\in\mathbb R^d$ denote the feature vector of observation $i$.
- $b_i\in\mathbb R$ denote its response.
- $w\in\mathbb R^d$ denote the parameter vector.
- $\lambda>0$ denote the regularisation parameter.

Define the design matrix and response vector as

```math
A=\begin{bmatrix}
a_1^\top\\
a_2^\top\\
\vdots\\
a_n^\top
\end{bmatrix}\in\mathbb R^{n\times d},
\qquad
\mathbf b=\begin{bmatrix}
b_1\\
b_2\\
\vdots\\
b_n
\end{bmatrix}\in\mathbb R^n.
```

The ridge regression objective is

```math
F(w)=\frac{1}{2n}\sum_{i=1}^{n}(a_i^\top w-b_i)^2
+\frac{\lambda}{2}\|w\|_2^2.
```

Equivalently, in matrix notation,

```math
F(w)=\frac{1}{2n}\|Aw-\mathbf b\|_2^2
+\frac{\lambda}{2}\|w\|_2^2.
```

## 2. Per-example decomposition

Define the regularised individual loss as

```math
f_i(w)=\frac12(a_i^\top w-b_i)^2
+\frac{\lambda}{2}\|w\|_2^2.
```

Consequently,

```math
F(w)=\frac1n\sum_{i=1}^{n}f_i(w).
```

Including the regularisation term inside each individual loss
preserves the original objective because averaging the identical
penalty terms gives exactly one regularisation term.

## 3. Individual gradient

Define the residual

```math
r_i(w)=a_i^\top w-b_i.
```

Since

```math
\nabla r_i(w)=a_i,
```

the chain rule gives

```math
\nabla\left(\frac12r_i(w)^2\right)
=r_i(w)a_i.
```

Furthermore,

```math
\nabla\left(\frac{\lambda}{2}w^\top w\right)
=\lambda w.
```

Therefore,

```math
\boxed{
\nabla f_i(w)=a_i(a_i^\top w-b_i)+\lambda w
}
```

## 4. Full gradient

By linearity of differentiation,

```math
\begin{aligned}
\nabla F(w)
&=\frac1n\sum_{i=1}^{n}\nabla f_i(w)\\
&=\frac1n\sum_{i=1}^{n}a_i(a_i^\top w-b_i)
+\lambda w.
\end{aligned}
```

Using the matrix representation,

```math
\boxed{
\nabla F(w)=\frac1n A^\top(Aw-\mathbf b)+\lambda w
}
```

Expanding this expression gives

```math
\nabla F(w)=
\left(\frac1n A^\top A+\lambda I_d\right)w
-\frac1n A^\top\mathbf b.
```

## 5. Hessian and strong convexity

Differentiating the full gradient yields the constant Hessian

```math
\boxed{
H=\nabla^2F(w)=\frac1n A^\top A+\lambda I_d
}
```

For any $v\in\mathbb R^d$,

```math
\begin{aligned}
v^\top Hv
&=\frac1n v^\top A^\top Av+\lambda v^\top v\\
&=\frac1n\|Av\|_2^2+\lambda\|v\|_2^2\\
&\geq\lambda\|v\|_2^2.
\end{aligned}
```

Hence,

```math
H\succeq\lambda I_d\succ0.
```

Therefore, $F$ is $\lambda$-strongly convex and $H$ is
invertible, regardless of the rank of $A$.

Regularisation thus guarantees a unique global minimiser.

## 6. Exact ridge optimum

The first-order optimality condition is

```math
\nabla F(w^{\ast})=0.
```

Substituting the full gradient,

```math
\frac1n A^\top(Aw^{\ast}-\mathbf b)+\lambda w^{\ast}=0.
```

Rearranging gives the ridge normal equations:

```math
\boxed{
\left(\frac1n A^\top A+\lambda I_d\right)w^{\ast}
=\frac1n A^\top\mathbf b
}
```

Equivalently,

```math
(A^\top A+n\lambda I_d)w^{\ast}=A^\top\mathbf b.
```

The unique analytical solution is

```math
w^{\ast}=(A^\top A+n\lambda I_d)^{-1}A^\top\mathbf b.
```

For numerical computation, the linear system is solved directly
rather than explicitly constructing the matrix inverse.

## 7. Full gradient descent

Starting from an initial parameter vector $w_0$, full gradient
descent performs the iterative update

```math
w_{t+1}=w_t-\gamma\nabla F(w_t),
```

where $\gamma>0$ is the step size.

For ridge regression,

```math
w_{t+1}=w_t-\gamma
\left[\frac1n A^\top(Aw_t-\mathbf b)+\lambda w_t\right].
```

The exact ridge optimum provides a reference against which
the numerical accuracy of iterative optimisation methods
can be evaluated.

## 8. Numerical evaluation of objective suboptimality

Since the ridge objective is quadratic with constant Hessian
$H$, its Taylor expansion about the exact minimiser is exact:

```math
F(w)=F(w^{\ast})+\nabla F(w^{\ast})^\top(w-w^{\ast})
+\frac12(w-w^{\ast})^\top H(w-w^{\ast}).
```

Using $\nabla F(w^{\ast})=0$, we obtain

```math
F(w)-F(w^{\ast})=\frac12(w-w^{\ast})^\top H(w-w^{\ast}).
```

This expression avoids floating-point cancellation associated
with directly subtracting nearly equal objective values.

Numerically, the computed ridge minimiser is used in place
of the exact mathematical minimiser. Consequently, errors
near machine precision should be interpreted accordingly.

## 9. Numerical verification

### Experimental configuration

- Number of observations: $n=40$
- Number of features: $d=5$
- Regularisation parameter: $\lambda=0.1$
- Random seed: 42
- Initial parameter: $w_0=0$
- Number of GD iterations: 500
- Step size: $\gamma=1/\mathrm{tr}(H)$

Since $H$ is positive definite, its trace provides an upper
bound on its largest eigenvalue. This gives a conservative
step size for gradient descent.

### Exact ridge benchmark

The computed ridge minimiser is approximately

```math
w^{\ast}=
\begin{bmatrix}
0.28306861\\
1.11812312\\
0.01739449\\
0.54651878\\
-1.79802284
\end{bmatrix}.
```

### Numerical results

| Metric | Observed value |
|---|---:|
| Optimal objective | 0.2878383643 |
| Normal equation residual norm | $4.5776\times10^{-16}$ |
| Gradient norm at computed optimum | $3.6537\times10^{-16}$ |
| Step size | 0.2286122 |
| Final objective gap estimate | $3.4884\times10^{-31}$ |
| Final parameter error | $1.0134\times10^{-15}$ |
| Final gradient norm | $5.0585\times10^{-16}$ |

![Ridge regression verification](../../figures/phase_1/ridge_verification.png)

### Observations

- The computed ridge solution satisfies the normal equations
  to floating-point precision.
- Full gradient descent approaches the computed exact benchmark.
- The approximately linear decrease on logarithmic axes is
  consistent with geometric convergence.
- The eventual plateau is attributable to numerical precision
  rather than stochastic gradient noise.

### Automated verification

All seven deterministic ridge tests passed, covering individual
and full gradients, gradient decomposition, regularisation,
normal equations and rank-deficient design matrices.

### Reproducibility

Execute from the repository root:

```bash
python -m pytest tests/test_ridge.py -v
python -m experiments.verify_ridge
```

- [Mathematical implementation](../../src/ridge.py)
- [Automated tests](../../tests/test_ridge.py)
- [Verification experiment](../../experiments/verify_ridge.py)
