#!/usr/bin/env Rscript
# ---------------------------------------------------------------------------
# Base-R numerical reference for clinical-mediation.
#
# Fits the mediator and outcome models with stats::lm / stats::glm and
# recomputes every quantity the Python engine reports using an independent
# derivation.  Only the R standard library is required to run the analysis;
# jsonlite is used solely to serialise the reference numbers.
#
# Usage:
#   Rscript examples/r_cross_check.R
#   Rscript examples/r_cross_check.R --emit tests/r_reference_mediation.json
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("the jsonlite package is required to emit the reference file")
  }
})

args <- commandArgs(trailingOnly = TRUE)
emit_path <- NULL
if (length(args) >= 2 && identical(args[1], "--emit")) {
  emit_path <- args[2]
}

root <- getwd()
data_path <- file.path(root, "examples", "syn_trial_mediation.csv")
if (!file.exists(data_path)) {
  stop(sprintf("example dataset not found at %s", data_path))
}

d <- read.csv(data_path, stringsAsFactors = FALSE)
needed <- c("treatment", "mediator", "outcome", "outcome_binary", "age", "severity")
d <- d[complete.cases(d[, needed, drop = FALSE]), , drop = FALSE]

n <- nrow(d)

## ---------------------------------------------------------------------------
## Quadrature for the logistic-normal integral (Gauss-Legendre, base R only)
## ---------------------------------------------------------------------------
gauleg <- function(n, a = -1, b = 1) {
  m <- (n + 1) %/% 2
  xm <- 0.5 * (b + a)
  xl <- 0.5 * (b - a)
  nodes <- numeric(n)
  weights <- numeric(n)
  for (i in seq_len(m)) {
    z <- cos(pi * (i - 0.25) / (n + 0.5))
    pp <- 0
    for (iter in seq_len(50)) {
      p1 <- 1
      p2 <- 0
      for (j in seq_len(n)) {
        p3 <- p2
        p2 <- p1
        p1 <- ((2 * j - 1) * z * p2 - (j - 1) * p3) / j
      }
      pp <- n * (z * p1 - p2) / (z * z - 1)
      z1 <- z
      z <- z1 - p1 / pp
      if (abs(z - z1) <= 3e-16) break
    }
    nodes[i] <- xm - xl * z
    nodes[n - i + 1] <- xm + xl * z
    w <- 2 * xl / ((1 - z * z) * pp * pp)
    weights[i] <- w
    weights[n - i + 1] <- w
  }
  list(nodes = nodes, weights = weights)
}

rule <- gauleg(201, -9, 9)

## ---------------------------------------------------------------------------
## Model fits
## ---------------------------------------------------------------------------
fit_m <- lm(mediator ~ treatment + age + severity, data = d)
fit_y <- lm(outcome ~ treatment + mediator + age + severity, data = d)
fit_i <- lm(outcome ~ treatment * mediator + age + severity, data = d)
fit_g <- glm(
  outcome_binary ~ treatment + mediator + age + severity,
  family = binomial(link = "logit"),
  data = d
)

a <- coef(fit_m)
b <- coef(fit_y)
bi <- coef(fit_i)
bg <- coef(fit_g)

a1 <- unname(a[["treatment"]])
b2 <- unname(b[["mediator"]])
c1 <- unname(b[["treatment"]])
b2i <- unname(bi[["mediator"]])
c1i <- unname(bi[["treatment"]])
b3 <- unname(bi[["treatment:mediator"]])

mbar0 <- unname(a[["(Intercept)"]]) +
  unname(a[["age"]]) * mean(d$age) +
  unname(a[["severity"]]) * mean(d$severity)
mbar1 <- mbar0 + a1

# Covariance at the converged MLE (the same quantity the Python engine forms
# from the final IRLS weights).
Xg <- model.matrix(fit_g)
mu_g <- as.numeric(fitted(fit_g))
W_g <- mu_g * (1 - mu_g)
vcov_g <- solve(crossprod(Xg, W_g * Xg))

acme0 <- a1 * b2
acme1 <- a1 * b2
ade0 <- c1
ade1 <- c1
te <- acme0 + c1

acme0_i <- a1 * b2i
acme1_i <- a1 * (b2i + b3)
ade0_i <- c1i + b3 * mbar0
ade1_i <- c1i + b3 * mbar1
te_i <- acme0_i + ade1_i

## ---------------------------------------------------------------------------
## Sobel / Aroian / Goodman
## ---------------------------------------------------------------------------
se_a1 <- summary(fit_m)$coefficients["treatment", "Std. Error"]
se_b2 <- summary(fit_y)$coefficients["mediator", "Std. Error"]
sobel_se <- sqrt(b2^2 * se_a1^2 + a1^2 * se_b2^2)
aroian_se <- sqrt(b2^2 * se_a1^2 + a1^2 * se_b2^2 + se_a1^2 * se_b2^2)
goodman_se <- sqrt(max(b2^2 * se_a1^2 + a1^2 * se_b2^2 - se_a1^2 * se_b2^2, 0))
sobel_z <- (a1 * b2) / sobel_se
sobel_p <- 2 * (1 - pnorm(abs(sobel_z)))

sigma_m <- summary(fit_m)$sigma
sigma_y <- summary(fit_y)$sigma
rho_at_zero <- b2 * sigma_m / sigma_y

rho_grid <- seq(-0.9, 0.9, by = 0.05)
acme_by_rho <- sapply(rho_grid, function(rho) a1 * (b2 - rho * sigma_y / sigma_m))
names(acme_by_rho) <- sprintf("%.2f", rho_grid)

## ---------------------------------------------------------------------------
## Binary outcome: average over the empirical covariate distribution
## ---------------------------------------------------------------------------
eta_cov <- unname(bg[["age"]]) * d$age + unname(bg[["severity"]]) * d$severity
mu0 <- unname(a[["(Intercept)"]]) +
  unname(a[["age"]]) * d$age +
  unname(a[["severity"]]) * d$severity
mu1 <- mu0 + a1

b0 <- unname(bg[["(Intercept)"]])
c1g <- unname(bg[["treatment"]])
b2g <- unname(bg[["mediator"]])

pot <- function(t, tp) {
  mu <- if (tp == 1) mu1 else mu0
  slope <- b2g + b3g * t
  centre <- b0 + c1g * t + slope * mu + eta_cov
  values <- plogis(outer(centre, slope * sigma_m * rule$nodes, "+"))
  mean(as.numeric(values %*% (rule$weights * dnorm(rule$nodes))))
}
b3g <- 0
p00 <- pot(0, 0)
p01 <- pot(0, 1)
p10 <- pot(1, 0)
p11 <- pot(1, 1)

g_acme0 <- p01 - p00
g_acme1 <- p11 - p10
g_ade0 <- p10 - p00
g_ade1 <- p11 - p01
g_te <- p11 - p00

## ---------------------------------------------------------------------------
## Assemble and serialise
## ---------------------------------------------------------------------------
as_vec <- function(x) as.numeric(unname(x))
as_mat <- function(m) {
  out <- lapply(seq_len(nrow(m)), function(i) as_vec(m[i, ]))
  out
}

payload <- list(
  meta = list(
    r_version = R.version.string,
    n = n,
    dataset = "examples/syn_trial_mediation.csv"
  ),
  terms = list(
    mediator = colnames(model.matrix(fit_m)),
    outcome = colnames(model.matrix(fit_y)),
    interaction = colnames(model.matrix(fit_i)),
    logit = colnames(model.matrix(fit_g))
  ),
  linear = list(
    coef_m = as_vec(a),
    coef_y = as_vec(b),
    vcov_m = as_mat(vcov(fit_m)),
    vcov_y = as_mat(vcov(fit_y)),
    se_m = as_vec(sqrt(diag(vcov(fit_m)))),
    se_y = as_vec(sqrt(diag(vcov(fit_y)))),
    sigma_m = sigma_m,
    sigma_y = sigma_y,
    acme_control = acme0,
    acme_treated = acme1,
    acme_average = acme0,
    ade_control = ade0,
    ade_treated = ade1,
    ade_average = ade0,
    total_effect = te,
    proportion_mediated = acme0 / te,
    sobel_se = sobel_se,
    aroian_se = aroian_se,
    goodman_se = goodman_se,
    sobel_z = sobel_z,
    sobel_p = sobel_p,
    rho_at_zero = rho_at_zero,
    r2_product_at_zero = rho_at_zero^2,
    rho_grid = as_vec(rho_grid),
    acme_by_rho = as_vec(acme_by_rho)
  ),
  linear_interaction = list(
    coef_y = as_vec(bi),
    acme_control = acme0_i,
    acme_treated = acme1_i,
    acme_average = 0.5 * (acme0_i + acme1_i),
    ade_control = ade0_i,
    ade_treated = ade1_i,
    ade_average = 0.5 * (ade0_i + ade1_i),
    total_effect = te_i,
    mbar0 = mbar0,
    mbar1 = mbar1
  ),
  logit = list(
    coef_y = as_vec(bg),
    vcov_y = as_mat(vcov_g),
    se_y = as_vec(sqrt(diag(vcov_g))),
    deviance = unname(fit_g$deviance),
    p00 = p00,
    p01 = p01,
    p10 = p10,
    p11 = p11,
    acme_control = g_acme0,
    acme_treated = g_acme1,
    acme_average = 0.5 * (g_acme0 + g_acme1),
    ade_control = g_ade0,
    ade_treated = g_ade1,
    ade_average = 0.5 * (g_ade0 + g_ade1),
    total_effect = g_te
  )
)

json <- jsonlite::toJSON(payload, auto_unbox = TRUE, digits = 17, pretty = TRUE, null = "null")

if (is.null(emit_path)) {
  cat(json, "\n")
} else {
  dir.create(dirname(emit_path), showWarnings = FALSE, recursive = TRUE)
  writeLines(json, emit_path)
  cat(sprintf("wrote %s (n = %d)\n", emit_path, n))
}
