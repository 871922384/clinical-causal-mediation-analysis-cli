# R cross-check

The Python engine is verified against **R 4.6.1** on every commit. The comparison is
deliberately independent: the R script re-derives each quantity from `stats::lm` and
`stats::glm` fits rather than calling the Python code, and it does not depend on the
`mediation` package — only the R standard library plus `jsonlite` for serialisation.

## How to run it

```bash
# 1. Generate the reference numbers (R >= 4.4, jsonlite installed)
Rscript examples/r_cross_check.R --emit tests/r_reference_mediation.json

# 2. Run the Python side
python -m unittest tests.test_r_crosscheck -v
```

CI runs exactly these two commands in the `r-crosscheck` job after installing
`jsonlite`.

## What is compared

| Block | Quantities |
| --- | --- |
| `linear` | mediator and outcome coefficients, `vcov`, standard errors, `σ_M`, `σ_Y` |
| `linear` | `ACME(0)`, `ACME(1)`, `ADE(0)`, `ADE(1)`, `TE`, `PM` |
| `linear` | Sobel, Aroian and Goodman standard errors, Sobel `z` and `p` |
| `linear` | `ρ*`, `R_M²·R_Y²`, `ACME(ρ)` on the full ρ grid |
| `linear_interaction` | outcome coefficients including `T:M`, all conditional effects |
| `logit` | logistic coefficients, `vcov` at the converged MLE, deviance |
| `logit` | the four potential-outcome means `E[Y(t, M(t'))]` and the derived effects |

Term order differs between the two implementations (the interaction term sits before
the covariates in Python and at the end in R), so the test maps coefficients by name
rather than by position.

## Why the logistic covariance is recomputed in R

`summary.glm()` reports `vcov` evaluated at the working weights of the **penultimate**
IRLS iterate, which differs from the covariance at the converged maximum-likelihood
estimate by roughly `1e-7` relative for this dataset. The cross-check instead forms
`(Xᵀ W X)⁻¹` at the converged fitted values in both languages:

```r
mu <- as.numeric(fitted(fit_g))
W  <- mu * (1 - mu)
solve(crossprod(X, W * X))
```

This is the statistically correct covariance and lets the two implementations agree
to `~1e-14` instead of stopping at the optimizer's tolerance.

## Why the logistic ACME uses quadrature

For a binary outcome the ACME lives on the probability scale and has no closed form:

```
E[Y(t, M(t'))] = ∫ expit(β₀ + β₁t + (β₂ + β₃t)(μ(t') + σ_M u)) φ(u) du
```

Both implementations evaluate this integral with Gauss–Legendre nodes on `[-9, 9]`
weighted by the standard normal density `φ(u)`. R uses 201 nodes and Python uses 96,
so agreement is a genuine convergence check rather than a shared code path. The R
version averages over the empirical covariate distribution, matching the Python loop
over observations.

## Tolerances

`test_r_crosscheck.py` asserts `assertAlmostEqual(..., delta=1e-11)` for every point
estimate, covariance entry, Sobel standard error and sensitivity quantity. The
observed maximum absolute deviations on the bundled synthetic dataset are:

| Quantity | Max absolute deviation |
| --- | --- |
| Linear coefficients | `5.7e-14` |
| Linear `vcov` entries | `2.0e-15` |
| Linear ACME / ADE / TE | `4.4e-16` |
| Sobel standard error | `7.2e-16` |
| Interaction coefficients | `2.3e-14` |
| Interaction ACME / ADE / TE | `2.0e-14` |
| Logistic coefficients | `9.1e-14` |
| Logistic `vcov` entries | `5.3e-14` |
| Logistic potential outcomes | `6.5e-14` |
| `ρ*` | `4.4e-16` |
| `ACME(ρ)` grid | `4.9e-15` |

All values are far inside the `1e-11` budget.

## `--r-code`

`clinical-mediation mediate ... --r-code` prints a standalone script that loads the
same CSV, fits the same models and prints the ACME/ADE/TE decomposition, the Sobel
test and the sensitivity grid. For a logistic outcome the script embeds a compact
Gauss–Legendre routine so the probability-scale ACME can be reproduced without any
package. CI executes the emitted script with `Rscript` and compares its output to the
Python point estimates at `1e-9`.
