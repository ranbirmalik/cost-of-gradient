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

```math
F(w)=\frac{1}{2n}\|Aw-\mathbf b\|_2^2
+\frac{\lambda}{2}\|w\|_2^2,
\qquad \lambda>0.
```

## 2. Project progress

The Core requirements of the three official project parts have been
implemented and numerically investigated.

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

### Phase 2 — Synthetic data experiments

- Synthetic linear regression data generation.
- Equal-work comparison of SGD, mini-batch GD and full GD.
- Common-grid step-size selection using independent tuning seeds.
- Evaluation across twenty fresh seeds per method.

| Investigation | Description | Status |
|---|---|---|
| SE01 | Step-size selection and sensitivity | Complete |
| SE02 | Equal-work comparison | Complete |

Full gradient descent achieved the lowest median objective gap
at every positive recorded work checkpoint on the well-conditioned
baseline problem.

[Experimental methodology and results](theory/phase_2/synthetic_experiments.md)

### Phase 3 — UCI Energy Efficiency

- Heating-load ridge regression with training-only preprocessing.
- Fixed 80/20 split; exact ridge benchmark and incomplete-batch work accounting.
- Step-size selection and evaluation using 30 independent seeds per configuration.
- Equal-work comparison with median and 10th–90th percentile spread.

| Investigation | Description | Status |
|---|---|---|
| RE00 | Data preprocessing and exact ridge benchmark | Complete |
| RE01 | Step-size selection and sensitivity | Complete |
| RE02 | Equal-work comparison | Complete |

SGD achieved the lowest median objective gap at every positive work
checkpoint on the UCI training objective, reversing the ranking in Phase 2.

[Experimental methodology and results](theory/phase_3/energy_efficiency.md)

### Supervisor follow-up — Hessian conditioning and the crossover

- Controlled synthetic feature-correlation sweep at equal work.
- Step-size retuning at every setting and a stronger stable constant-step GD benchmark.
- Fine-grid sensitivity and independent dataset checks around the transition.

The original dataset exhibits a crossover between empirical Hessian
condition numbers 17.70 and 19.45. Across three datasets, the broader
observed transition region is approximately 16–23. These are
configuration-specific empirical findings, not a universal threshold.

[Follow-up methodology, results and reproducibility](theory/conditioning/conditioning.md)

## 3. Numerical verification

| Investigation | Description | Status |
|---|---|---|
| NV01 | Two-loss quadratic example | Complete |
| NV02 | Gradient verification | Complete |
| NV03 | Exact ridge benchmark | Complete |
| NV04 | Numerical unbiasedness | Complete |
| NV05 | Full gradient descent | Complete |

All 21 automated tests pass, covering ridge regression, optimisation,
incomplete batches, sampling with replacement and training-only preprocessing.

The controlled synthetic datasets used in these investigations
serve to verify the mathematical implementation. They do not
constitute the formal comparative experiments of Task 2.

## 4. Selected figures

### Two-loss quadratic example

![Phase 0](figures/phase_0/phase_0_warmup.png)

### Full gradient descent verification

![Ridge verification](figures/phase_1/ridge_verification.png)

### Numerical verification of unbiasedness

![Unbiasedness verification](figures/phase_1/unbiasedness_verification.png)

### UCI Energy Efficiency — equal-work comparison

![Energy Efficiency](figures/phase_3/RE02_equal_work.png)

### Supervisor follow-up — conditioning sweep

![Conditioning and the equal-work crossover](figures/conditioning/conditioning_sweep.png)

## 5. Repository organisation

| Directory / File | Purpose |
|---|---|
| `theory/` | Mathematical derivations and documentation |
| `src/` | Reusable mathematical implementations |
| `data/` | Original real-data CSV and source attribution in Phase 3 documentation |
| `experiments/` | Reproducible numerical investigations |
| `tests/` | Automated correctness tests |
| `figures/` | Generated visualisations |
| `results/` | Numerical output storage |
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
python -m experiments.synthetic_step_sizes
python -m experiments.plot_synthetic_step_sizes
python -m experiments.synthetic_equal_work
python -m experiments.plot_synthetic_equal_work
python -m experiments.energy_efficiency
```

All experiments use documented random seeds.
Figures are generated using Matplotlib with ggplot styling.

## 7. Subsequent investigations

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
