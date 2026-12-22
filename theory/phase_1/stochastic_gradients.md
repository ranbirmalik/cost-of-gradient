# Phase 1 — Stochastic Gradient Estimation

## 1. Mini-batch gradient

Recall the finite-sum representation of the ridge objective:

```math
F(w)=\frac1n\sum_{i=1}^{n}f_i(w),
```

where

```math
\nabla f_i(w)=a_i(a_i^\top w-b_i)+\lambda w.
```

Let $B$ denote a sampled collection of $m$ observation
indices. Repeated indices are permitted when sampling
with replacement.

The mini-batch gradient estimator is defined as

```math
g_B(w)=\frac1m\sum_{i\in B}\nabla f_i(w).
```

Substituting the individual gradient,

```math
\begin{aligned}
g_B(w)
&=\frac1m\sum_{i\in B}
\left[a_i(a_i^\top w-b_i)+\lambda w\right]\\
&=\frac1m\sum_{i\in B}a_i(a_i^\top w-b_i)
+\lambda w.
\end{aligned}
```

Let $A_B\in\mathbb R^{m\times d}$ and
$\mathbf b_B\in\mathbb R^m$ denote the sampled design
matrix and response vector, respectively.

Then

```math
\boxed{
g_B(w)=\frac1m A_B^\top(A_Bw-\mathbf b_B)+\lambda w
}
```

The regularisation contribution is exactly $\lambda w$,
independently of the batch size.

## 2. Unbiasedness: sampling with replacement

Fix $w\in\mathbb R^d$.

Let $I_1,\ldots,I_m$ be independent random indices,
each uniformly distributed over $\lbrace 1,\ldots,n\rbrace $.

For every $j$,

```math
\begin{aligned}
\mathbb E[\nabla f_{I_j}(w)]
&=\sum_{i=1}^{n}\frac1n\nabla f_i(w)\\
&=\nabla F(w).
\end{aligned}
```

By linearity of expectation,

```math
\begin{aligned}
\mathbb E[g_B(w)]
&=\mathbb E\left[
\frac1m\sum_{j=1}^{m}\nabla f_{I_j}(w)
\right]\\
&=\frac1m\sum_{j=1}^{m}
\mathbb E[\nabla f_{I_j}(w)]\\
&=\frac1m\sum_{j=1}^{m}\nabla F(w)\\
&=\nabla F(w).
\end{aligned}
```

Hence,

```math
\boxed{\mathbb E[g_B(w)]=\nabla F(w)}
```

The mini-batch gradient is therefore an unbiased estimator
of the full gradient.

## 3. Unbiasedness: sampling without replacement

Suppose $B$ is sampled uniformly from all subsets of
$\lbrace 1,\ldots,n\rbrace $ having cardinality $m$, where
$1\leq m\leq n$.

Define the inclusion indicator

```math
X_i=\begin{cases}
1,&i\in B,\\
0,&i\notin B.
\end{cases}
```

The probability that observation $i$ is included is

```math
\mathbb P(i\in B)
=\frac{\binom{n-1}{m-1}}{\binom{n}{m}}
=\frac mn.
```

Consequently,

```math
\mathbb E[X_i]=\frac mn.
```

The mini-batch gradient can be expressed as

```math
g_B(w)=\frac1m\sum_{i=1}^{n}X_i\nabla f_i(w).
```

Taking expectations,

```math
\begin{aligned}
\mathbb E[g_B(w)]
&=\frac1m\sum_{i=1}^{n}
\mathbb E[X_i]\nabla f_i(w)\\
&=\frac1m\sum_{i=1}^{n}\frac mn\nabla f_i(w)\\
&=\frac1n\sum_{i=1}^{n}\nabla f_i(w)\\
&=\nabla F(w).
\end{aligned}
```

Thus, unbiasedness also holds under uniform sampling
without replacement.

Independence is not required for this expectation result.

## 4. Stochastic gradient descent

The mini-batch stochastic gradient descent update is

```math
w_{t+1}=w_t-\gamma_tg_{B_t}(w_t),
```

where $\gamma_t>0$ denotes the step size.

Special cases include:

- $m=1$: single-example stochastic gradient descent.
- $1<m<n$: mini-batch stochastic gradient descent.
- $m=n$ without replacement: full gradient descent.

Sampling $n$ observations with replacement does not
necessarily recover the full gradient, since observations
may be repeated or omitted.

If each batch is freshly and uniformly sampled independently
of the preceding sampling history, then

```math
\mathbb E[g_{B_t}(w_t)\mid w_t]=\nabla F(w_t).
```

This conditional unbiasedness does not automatically extend
to random reshuffling within an epoch.

## 5. Computational expenditure

A mini-batch update of size $m$ is charged $m$
example-gradient evaluations.

Under a fixed work budget $W$, the number of complete
updates available is

```math
T=\left\lfloor\frac Wm\right\rfloor.
```

Smaller batches permit more frequent updates, whereas
larger batches provide more accurate gradient estimates
in the mean-square sense.

Unbiasedness alone does not guarantee that individual
stochastic updates decrease the full objective.

## 6. Numerical verification of unbiasedness

The unbiasedness of the mini-batch gradient estimator
was numerically investigated using independent random
batch sampling at fixed parameter vectors.

### Experimental configuration

- Number of observations: $n=40$
- Number of features: $d=5$
- Batch size: $m=8$
- Regularisation parameter: $\lambda=0.1$
- Independently sampled batches per configuration: $N=100,000$
- Random seed: 42
- Parameter vectors: zero vector and a randomly generated vector
- Sampling: with and without replacement

The empirical mean gradient is

```math
\hat{g}_N(w)=\frac1N\sum_{k=1}^{N}g_{B_k}(w).
```

By the law of large numbers and the unbiasedness result,

```math
\hat{g}_N(w)\xrightarrow{\text{a.s.}}\nabla F(w).
```

The estimation error is measured by

```math
e_N(w)=\|\hat{g}_N(w)-\nabla F(w)\|_2.
```

### Numerical results

| Parameter | Sampling | Final estimation error |
|---|---|---:|
| 1 | With replacement | 0.003983 |
| 1 | Without replacement | 0.002980 |
| 2 | With replacement | 0.005297 |
| 2 | Without replacement | 0.009279 |

All 20 component-wise discrepancies lie within two
estimated Monte Carlo standard errors of their respective
theoretical gradient components.

These results are consistent with the analytical
unbiasedness property under both sampling models.

![Numerical verification of unbiasedness](../../figures/phase_1/unbiasedness_verification.png)

### Automated verification

Unbiasedness was additionally verified through exhaustive
enumeration of possible batches on a small controlled dataset.

All 13 automated ridge regression tests passed.

### Reproducibility

Execute from the repository root:

```bash
python -m pytest tests/test_ridge.py -v
python -m experiments.verify_unbiasedness
```

Source: [Verification experiment](../../experiments/verify_unbiasedness.py)
