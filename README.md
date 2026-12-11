# The Cost of a Gradient

### An investigation into stochastic optimisation and computational efficiency

**Author:** Ranbir Malik
**Institution:** Indian Institute of Technology Delhi
**Supervisor:** Prof. Harmender Gahlawat
**Project:** MTL2003 — Winter Research Project, 2026

## 1. Research objective

This project investigates the trade-off between gradient estimation
accuracy and computational expenditure in stochastic optimisation,
using ridge regression as a mathematically tractable setting.

The central research question is:

> For a fixed budget of example-gradient evaluations, how does
> mini-batch size affect optimisation accuracy?

All methods minimise the same ridge regression objective:

$$
F(w)=\frac{1}{2n}\|Aw-\mathbf b\|_2^2
+\frac{\lambda}{2}\|w\|_2^2,
\qquad \lambda>0.
$$

## 2. Project progress

The current work establishes the mathematical and computational
foundations required for subsequent experimental investigations.

### Phase 0 — Mathematical warm-up

- Two-loss quadratic example
- Gradient disagreement
- Deterministic and stochastic updates
- Gradient unbiasedness
- Stochastic fluctuations
- Equal-work comparisons

[Mathematical documentation and numerical results](theory/phase_0/warmup.md)

### Phase 1 — Mathematical foundations

- Individual, full and mini-batch gradient derivations
- Unbiasedness with and without replacement
- Hessian and strong convexity
- Exact ridge normal equations
- Finite-difference gradient verification
- Numerical verification of unbiasedness
- Full gradient descent verification

**Documentation:**

- [Ridge regression](theory/phase_1/ridge_regression.md)
- [Stochastic gradient estimation](theory/phase_1/stochastic_gradients.md)

## 3. Numerical verification

| Investigation | Description | Status |
|---|---|---|
| NV01 | Two-loss quadratic example | Complete |
| NV02 | Gradient verification | Complete |
| NV03 | Exact ridge benchmark | Complete |
| NV04 | Numerical unbiasedness | Complete |
| NV05 | Full gradient descent | Complete |

All 13 automated ridge regression tests passed.

The controlled synthetic datasets used in these investigations
serve to verify the mathematical implementation. They do not
constitute the formal comparative experiments of Task 2.

## 4. Selected figures

### Two-loss quadratic example

![Phase 0](figures/phase_0_warmup.png)

### Full gradient descent verification

![Ridge verification](figures/ridge_verification.png)

### Numerical verification of unbiasedness

![Unbiasedness verification](figures/unbiasedness_verification.png)

## 5. Repository organisation

| Directory / File | Purpose |
|---|---|
| `theory/` | Mathematical derivations and documentation |
| `src/` | Reusable mathematical implementations |
| `experiments/` | Reproducible numerical investigations |
| `tests/` | Automated correctness tests |
| `figures/` | Generated visualisations |
| `results/` | Numerical output storage |
| `reading_notes/` | Literature notes |
| `lab_notebook.md` | Research observations and decisions |
| `requirements.txt` | Python dependencies |

## 6. Reproducibility

The project uses Python 3.13, NumPy, Matplotlib and pytest.

### Environment setup

Using uv:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Automated tests

```bash
python -m pytest -v
```

### Reproduce numerical investigations

Execute from the repository root:

```bash
python -m experiments.warmup
python -m experiments.verify_ridge
python -m experiments.verify_unbiasedness
```

All experiments use documented random seeds.
Figures are generated using Matplotlib with ggplot styling.

## 7. Subsequent investigations

- Equal-work comparison of batch sizes 1, 32 and n
  on synthetic linear data.
- Investigation using the UCI Energy Efficiency dataset.
- Constant versus decreasing step-size schedules.
- Further investigation of gradient covariance and variance
  reduction.

## 8. Reference

Bottou, L. (2012). Stochastic Gradient Descent Tricks.
In *Neural Networks: Tricks of the Trade*, pp. 421–436.
Springer.

[Paper](https://leon.bottou.org/papers/bottou-tricks-2012)

---

Independent winter research project — Work in progress.
