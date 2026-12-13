#!/usr/bin/env bash
# Rebuild the deterministic SVG gallery from the synthetic example datasets.
#
# The output must be byte-identical across machines; CI runs this script and then
# `git diff --exit-code -- gallery` to enforce that property.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python3}"
mkdir -p gallery

COMMON=(
  --data examples/syn_trial_mediation.csv
  --treatment treatment
  --mediator mediator
  --covariates age,severity
  --n-sims 1000
  --seed 42
)

"$PYTHON" -m clinical_mediation_cli plot-mediation \
  "${COMMON[@]}" --outcome outcome \
  --out gallery/mediation-linear.svg

"$PYTHON" -m clinical_mediation_cli plot-mediation \
  "${COMMON[@]}" --outcome outcome --interaction "T:M" \
  --out gallery/mediation-interaction.svg

"$PYTHON" -m clinical_mediation_cli plot-mediation \
  "${COMMON[@]}" --outcome outcome_binary --outcome-family logit \
  --out gallery/mediation-logit.svg

"$PYTHON" -m clinical_mediation_cli plot-sensitivity \
  "${COMMON[@]}" --outcome outcome \
  --out gallery/sensitivity-linear.svg

echo "gallery rebuilt in $ROOT/gallery"
