# clinical-mediation

[![CI](https://github.com/871922384/clinical-causal-mediation-analysis-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-causal-mediation-analysis-cli/actions/workflows/ci.yml)

**Zero-dependency clinical causal mediation analysis for biostatisticians, mechanism-of-action studies and AI coding agents.**

`clinical-mediation` is a Python 3.10+ command line tool and library that decomposes a
treatment effect into an indirect (mediated) and a direct component using the
Imai–Keele–Tingley potential-outcomes framework. It ships analytical ACME/ADE
estimators, Sobel/Aroian/Goodman tests, exposure–mediator interaction, deterministic
Monte-Carlo inference, the Imai–Keele–Yamamoto residual-correlation sensitivity
analysis, and publication-ready SVG graphics — all with **no third-party runtime
dependencies**.

```
pip install .
clinical-mediation mediate --data examples/syn_trial_mediation.csv \
    --treatment treatment --mediator mediator --outcome outcome \
    --covariates age,severity
```

## Why this exists

Mediation analysis is easy to run and hard to run correctly. Off-the-shelf scripts
mix up the ACME/ADE identities, forget that the proportion mediated needs its own
interval, and quietly assume no exposure–mediator interaction. This tool fixes the
definitions, exposes the decomposition identities as first-class output, and makes
every number reproducible:

- **Analytical point estimates** — the ACME/ADE/TE identity
  `ACME(1) + ADE(0) = ACME(0) + ADE(1) = TE` is reported and checked on every run.
- **Two inference engines** — seeded quasi-Bayesian Monte Carlo (default) and a
  nonparametric row bootstrap, both with percentile intervals and two-sided p-values.
- **Interaction aware** — `--interaction T:M` fits the product term and reports the
  conditional effects `ACME(0)`, `ACME(1)`, `ADE(0)`, `ADE(1)`.
- **Binary outcomes** — `--outcome-family logit` fits an IRLS logistic model and
  evaluates the ACME on the probability scale by Gauss–Legendre quadrature over the
  mediator residual.
- **Sensitivity analysis** — `sensitivity` sweeps ρ from −0.9 to 0.9 and reports
  `ACME(ρ)`, its bootstrap interval, the zero crossing `ρ*`, and the equivalent
  `R_M² · R_Y²` variance product.
- **Deterministic graphics** — coordinates are snapped to six decimals before being
  formatted to two, so the generated SVG is byte-identical across macOS ARM64 and
  Linux x86_64.
- **Reproducible in R** — `--r-code` prints a base-R script that refits everything
  with `stats::lm` / `stats::glm` and recomputes the Sobel and sensitivity quantities.

## Installation

Python 3.10, 3.11 and 3.12 are supported. There are no runtime dependencies.

```bash
git clone https://github.com/871922384/clinical-causal-mediation-analysis-cli
cd clinical-causal-mediation-analysis-cli
python3 -m venv .venv && . .venv/bin/activate
pip install .
clinical-mediation --version        # clinical-mediation 1.0.0
```

For development:

```bash
pip install -e .
python -m unittest discover -s tests -v
```

## Quick start

The repository ships a fully synthetic trial dataset (`SYN-` identifiers only) with a
continuous outcome and a binary outcome column:

```bash
# Continuous outcome, two covariates, quasi-Bayesian inference
clinical-mediation mediate \
  --data examples/syn_trial_mediation.csv \
  --treatment treatment --mediator mediator --outcome outcome \
  --covariates age,severity --n-sims 1000 --seed 42

# Add an exposure-mediator interaction
clinical-mediation mediate ... --interaction T:M

# Binary outcome on the probability scale
clinical-mediation mediate ... --outcome-family logit \
  --outcome outcome_binary

# Nonparametric bootstrap instead of quasi-Bayes
clinical-mediation mediate ... --sim-method bootstrap

# Imai-Keele-Yamamoto sensitivity over rho
clinical-mediation sensitivity \
  --data examples/syn_trial_mediation.csv \
  --treatment treatment --mediator mediator --outcome outcome \
  --covariates age,severity --rho-grid=-0.9:0.9:0.05

# Deterministic SVG reports
clinical-mediation plot-mediation ... --out gallery/mediation-linear.svg
clinical-mediation plot-sensitivity ... --out gallery/sensitivity-linear.svg

# Machine-readable output and a reproducible R script
clinical-mediation mediate ... --json > result.json
clinical-mediation mediate ... --r-code > cross_check.R
```

## Commands

| Command | Purpose |
| --- | --- |
| `mediate` | ACME, ADE, total effect, proportion mediated, Sobel/Aroian/Goodman |
| `sensitivity` | Imai–Keele–Yamamoto ρ grid, `ACME(ρ)`, `ρ*`, `R_M²·R_Y²` |
| `plot-mediation` | Causal schematic + effect bars + proportion-mediated panel (SVG) |
| `plot-sensitivity` | `ACME(ρ)` curve + confidence ribbon + zero-crossing marker (SVG) |
| `engines` | List engines, supported outcomes and references |

Global flags: `--json`, `--version`. `mediate` additionally supports `--r-code`.

## Statistical definitions

Let `M(t)` be the potential mediator under treatment `t ∈ {0,1}` and `Y(t,m)` the
potential outcome under treatment `t` and mediator value `m`.

| Quantity | Definition |
| --- | --- |
| ACME(t) | `E[Y(t, M(1)) − Y(t, M(0))]` |
| ADE(t) | `E[Y(1, M(t)) − Y(0, M(t))]` |
| TE | `E[Y(1, M(1)) − Y(0, M(0))]` |
| PM | `ACME_avg / TE` |

With the linear mediator model `M ~ T + X` and outcome model `Y ~ T + M + X`
(optionally `+ T:M`), the point estimates are analytical:

- no interaction: `ACME = a₁·b₂`, `ADE = b₁`, `TE = b₁ + a₁·b₂`;
- with interaction: `ACME(t) = a₁·(b₂ + b₃t)` and
  `ADE(t) = b₁ + b₃·E[M(t)]`.

The identity `ACME(1) + ADE(0) = ACME(0) + ADE(1) = TE` holds by construction and is
reported as a diagnostic. Sobel, Aroian and Goodman standard errors are provided for
the linear, no-interaction case. For a logistic outcome the four potential-outcome
means are evaluated by quadrature over the normal mediator residual; no probit
approximation is used.

The sensitivity analysis (Imai, Keele & Yamamoto 2010) assumes
`Corr(e_M, e_Y) = ρ` and applies the exact regression adjustment

```
ACME(ρ) = a₁ · (b₂ − ρ · σ_Y / σ_M)
ADE(ρ)  = ADE + ρ · a₁ · σ_Y / σ_M
ρ*      = b₂ · σ_M / σ_Y            (the value where ACME(ρ) = 0)
```

so the total effect is invariant to ρ. `R_M² · R_Y² = ρ²` is the share of residual
variance a single unobserved confounder would need to explain.

## Output

`--json` emits a stable schema with the model coefficients, covariance information,
potential-outcome means, effect summaries and the full decomposition. Text output is
a fixed-width report with the model tables, effect intervals and the identity check.

## Reproducibility

- **Seeded simulation.** Quasi-Bayes and bootstrap draws use a documented
  Mersenne-Twister stream; the same seed gives the same intervals.
- **Deterministic SVG.** All plotting arithmetic is limited to `+ − × ÷ √` and
  `round`, then formatted with a fixed decimal count.
- **R cross-check.** `examples/r_cross_check.R` fits the same models with base R and
  writes `tests/r_reference_mediation.json`; the Python suite asserts agreement to
  better than `1e-11` on point estimates, covariance matrices, Sobel and sensitivity
  quantities. See [`docs/r-crosscheck.md`](docs/r-crosscheck.md).
- **Gallery determinism.** CI rebuilds the gallery with
  `scripts/build_gallery.sh` and fails if `git diff --exit-code -- gallery` is dirty.

## Gallery

The `gallery/` directory is generated by `scripts/build_gallery.sh` from the synthetic
datasets:

- `mediation-linear.svg` — continuous outcome, no interaction
- `mediation-interaction.svg` — continuous outcome with `T:M`
- `mediation-logit.svg` — binary outcome on the probability scale
- `sensitivity-linear.svg` — `ACME(ρ)` curve with the 95% ribbon

## Scope and compliance

This is a **statistical methodology tool**. It does not diagnose, treat, prescribe or
recommend any clinical action, and its output must not be used as clinical advice.
Every bundled dataset is 100% synthetic: identifiers start with `SYN-`, and there are
no real patients, hospitals, products or brands. The project makes no claims about
journal metrics, impact factors or citation quartiles and does not bypass paywalls.

## Related tools

Part of a small, dependency-free research toolkit:

- [`jikeyan-research-mcp`](https://github.com/871922384/jikeyan-research-mcp) — research workflow automation
- [`clinical-regression-models-cli`](https://github.com/871922384/clinical-regression-models-cli) — regression model diagnostics
- [`propensity-score-matching-cli`](https://github.com/871922384/propensity-score-matching-cli) — propensity score matching

Ecosystem links:

- Tools index — <https://jikeyan.cn/en/tools/>
- MeSH explorer — <https://global.jikeyan.cn/en/mesh/>
- Downloads — <https://jikeyan.cn/download/>

## References

- Imai, Keele & Tingley (2010). A general approach to causal mediation analysis.
  *Psychological Methods* 15(4), 309–334.
- Imai, Keele & Yamamoto (2010). Identification, inference and sensitivity analysis
  for causal mediation effects. *Statistical Science* 25(1), 51–71.
- Baron & Kenny (1986). The moderator–mediator variable distinction in social
  psychological research. *Journal of Personality and Social Psychology* 51(6), 1173–1182.
- Sobel (1982). Asymptotic confidence intervals for indirect effects in structural
  equation models. *Sociological Methodology* 13, 290–312.

## Citation

If you use this tool, please cite it via [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
