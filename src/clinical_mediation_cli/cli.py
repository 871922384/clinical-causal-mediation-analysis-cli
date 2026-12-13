"""Command line entry point for ``clinical-mediation``."""

from __future__ import annotations

import argparse
import json
import os
import sys

from ._version import __version__
from .data import DataError, build_design, load_table
from .mediation import (
    AnalysisError,
    MediationSpec,
    mediate,
)
from .models import RegressionError
from .rscript import render_r_code
from .sensitivity import parse_rho_grid, sensitivity
from .svg import render_mediation_svg, render_sensitivity_svg

__all__ = ["main", "build_parser"]

PROG = "clinical-mediation"

_ENGINES = [
    {
        "name": "mediate",
        "summary": "ACME / ADE / total effect / proportion mediated with interaction support",
        "inference": ["quasi-bayes (default)", "bootstrap"],
        "outcomes": ["linear", "logit"],
        "reference": "Imai, Keele & Tingley (2010)",
    },
    {
        "name": "sensitivity",
        "summary": "Imai-Keele-Yamamoto correlated-residual sensitivity over a rho grid",
        "inference": ["bootstrap"],
        "outcomes": ["linear"],
        "reference": "Imai, Keele & Yamamoto (2010)",
    },
    {
        "name": "plot-mediation",
        "summary": "Deterministic SVG schematic, effect bars and proportion-mediated panel",
        "inference": ["quasi-bayes", "bootstrap"],
        "outcomes": ["linear", "logit"],
        "reference": "clinical-mediation SVG renderer",
    },
    {
        "name": "plot-sensitivity",
        "summary": "ACME(rho) curve with a shaded confidence ribbon and zero crossing",
        "inference": ["bootstrap"],
        "outcomes": ["linear"],
        "reference": "clinical-mediation SVG renderer",
    },
]


def _split_covariates(text: str | None) -> list[str]:
    if not text:
        return []
    out = []
    for part in text.split(","):
        name = part.strip()
        if name:
            out.append(name)
    return out


def _interaction_flag(value: str | None, treatment: str, mediator: str) -> bool:
    if value is None:
        return False
    if value in ("auto", "T:M", "t:m"):
        return True
    if value == f"{treatment}:{mediator}":
        return True
    raise DataError(
        f"--interaction must be {treatment}:{mediator} (or omitted), got {value!r}"
    )


def _format_table(headers: list[str], rows: list[list[str]], indent: str = "  ") -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = []
    header = indent + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    lines.append(header.rstrip())
    lines.append(indent + "  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append(
            indent
            + "  ".join(
                cell.ljust(widths[i]) if i < len(row) - 1 else cell
                for i, cell in enumerate(row)
            ).rstrip()
        )
    return "\n".join(lines)


def _num(value: float, places: int = 4) -> str:
    if value != value:
        return "n/a"
    return f"{value:.{places}f}"


def _effect_line(label: str, summary) -> str:
    return (
        f"  {label:<22}{_num(summary.estimate):>10}   "
        f"SE {_num(summary.se):>8}   95% CI "
        f"[{_num(summary.ci_low)}, {_num(summary.ci_high)}]   "
        f"p = {_num(summary.p_value, 4)}"
    )


def _print_mediate_text(result, table, spec) -> None:  # noqa: ANN001
    fit = result.fit
    design = fit.design
    out = []
    out.append(f"{PROG} {__version__} | mediate")
    out.append(
        f"input: {table.source} (n = {design.n}, rows dropped = {design.dropped})"
    )
    out.append(
        f"outcome family: {spec.outcome_family} | "
        f"interaction: {'yes' if spec.interaction else 'no'} | "
        f"inference: {result.sim_method} ({result.n_sims} draws, seed {result.seed})"
    )
    out.append("")
    mediator_formula = " + ".join([spec.treatment] + list(spec.covariates))
    outcome_terms = [spec.treatment, spec.mediator]
    if spec.interaction:
        outcome_terms.append(f"{spec.treatment}*{spec.mediator}")
    outcome_formula = " + ".join(outcome_terms + list(spec.covariates))
    out.append(f"Mediator model: {spec.mediator} ~ {mediator_formula}")
    out.append(
        _format_table(
            ["term", "estimate", "std.err", "z", "p"],
            [
                [
                    name,
                    _num(coef),
                    _num(se),
                    _num(coef / se if se else float("nan"), 3),
                    _num(
                        2.0 * (1.0 - _norm_cdf(abs(coef / se))) if se else float("nan"),
                        4,
                    ),
                ]
                for name, coef, se in zip(
                    fit.mediator_model.names,
                    fit.mediator_model.coef,
                    fit.mediator_model.se,
                )
            ],
        )
    )
    out.append("")
    out.append(f"Outcome model: {spec.outcome} ~ {outcome_formula}")
    out.append(
        _format_table(
            ["term", "estimate", "std.err"],
            [
                [name, _num(coef), _num(se)]
                for name, coef, se in zip(
                    fit.outcome_model.names,
                    fit.outcome_model.coef,
                    fit.outcome_model.se,
                )
            ],
        )
    )
    out.append("")
    out.append("Effects")
    out.append(_effect_line("ACME (average)", result.acme))
    out.append(_effect_line("ADE (average)", result.ade))
    out.append(_effect_line("Total effect", result.total_effect))
    if result.proportion_mediated is not None:
        out.append(_effect_line("Proportion mediated", result.proportion_mediated))
    else:
        out.append("  Proportion mediated   n/a (total effect is zero)")
    out.append("")
    out.append("Conditional effects")
    out.append(
        f"  ACME(0) = {_num(fit.acme_control)}   ACME(1) = {_num(fit.acme_treated)}"
    )
    out.append(
        f"  ADE(0)  = {_num(fit.ade_control)}   ADE(1)  = {_num(fit.ade_treated)}"
    )
    gap_a = abs(fit.acme_treated + fit.ade_control - fit.total_effect)
    gap_b = abs(fit.acme_control + fit.ade_treated - fit.total_effect)
    out.append(
        f"  identity: ACME(1)+ADE(0) = {_num(fit.acme_treated + fit.ade_control)}  "
        f"ACME(0)+ADE(1) = {_num(fit.acme_control + fit.ade_treated)}  "
        f"TE = {_num(fit.total_effect)}  (max gap {gap_a if gap_a > gap_b else gap_b:.2e})"
    )
    if fit.sobel is not None:
        out.append("")
        out.append("Sobel / Aroian / Goodman (linear, no interaction)")
        sobel = fit.sobel
        out.append(
            f"  estimate = {_num(sobel['estimate'])}   SE = {_num(sobel['se'])}   "
            f"z = {_num(sobel['z'], 3)}   p = {_num(sobel['p_value'], 4)}"
        )
        out.append(
            f"  Aroian SE = {_num(sobel['aroian_se'])}   "
            f"Goodman SE = {_num(sobel['goodman_se'])}"
        )
    out.append("")
    out.append(
        "Note: synthetic demo data only; this is a statistical methodology tool, "
        "not clinical advice."
    )
    print("\n".join(out))


def _norm_cdf(z: float) -> float:
    import math

    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _print_sensitivity_text(result, table, design) -> None:  # noqa: ANN001
    out = []
    out.append(f"{PROG} {__version__} | sensitivity")
    out.append(f"input: {table.source} (n = {design.n}, rows dropped = {design.dropped})")
    out.append(
        "model: linear outcome, no exposure-mediator interaction | "
        f"inference: bootstrap ({result.n_sims} draws, seed {result.seed})"
    )
    out.append(
        f"a1 = {_num(result.a1)}   b2 = {_num(result.b2)}   "
        f"sigma_m = {_num(result.sigma_m)}   sigma_y = {_num(result.sigma_y)}"
    )
    out.append(
        f"rho at which ACME = 0: {_num(result.rho_at_zero)} "
        f"(R_M^2 x R_Y^2 = {_num(result.r2_product_at_zero)})"
    )
    out.append("")
    rows = [
        [
            _num(row.rho, 2),
            _num(row.acme),
            _num(row.se),
            f"[{_num(row.ci_low)}, {_num(row.ci_high)}]",
            _num(row.ade),
            _num(row.r2_product),
        ]
        for row in result.grid
    ]
    out.append(
        _format_table(
            ["rho", "ACME(rho)", "bootstrap SE", "95% CI", "ADE(rho)", "R_M^2*R_Y^2"],
            rows,
        )
    )
    out.append("")
    out.append(
        "Interpretation: rho is the residual correlation between the mediator and "
        "outcome models; the ACME is robust while rho stays on the same side of "
        "the zero crossing."
    )
    print("\n".join(out))


def _emit_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _resolve_out(path: str | None) -> str | None:
    if path is None:
        return None
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    return path


def _cmd_mediate(args: argparse.Namespace) -> int:
    table = load_table(args.data)
    covariates = _split_covariates(args.covariates)
    interaction = _interaction_flag(args.interaction, args.treatment, args.mediator)
    design = build_design(
        table,
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=covariates,
        outcome_family=args.outcome_family,
    )
    spec = MediationSpec(
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=tuple(covariates),
        interaction=interaction,
        outcome_family=args.outcome_family,
    )
    if args.r_code:
        sys.stdout.write(render_r_code(design, spec, data_path=args.data))
        return 0
    result = mediate(
        design,
        spec,
        sim_method=args.sim_method,
        n_sims=args.n_sims,
        seed=args.seed,
        alpha=args.alpha,
    )
    if args.json:
        payload = result.to_dict()
        payload["version"] = __version__
        payload["input"] = table.source
        payload["rows_dropped"] = design.dropped
        _emit_json(payload)
    else:
        _print_mediate_text(result, table, spec)
    return 0


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    table = load_table(args.data)
    covariates = _split_covariates(args.covariates)
    if args.interaction is not None:
        raise AnalysisError(
            "sensitivity analysis does not accept --interaction; "
            "remove the flag to use the closed-form IKY adjustment"
        )
    design = build_design(
        table,
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=covariates,
        outcome_family=args.outcome_family,
    )
    spec = MediationSpec(
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=tuple(covariates),
        interaction=False,
        outcome_family=args.outcome_family,
    )
    rho_values = parse_rho_grid(args.rho_grid)
    result = sensitivity(
        design,
        spec,
        rho_values=rho_values,
        n_sims=args.n_sims,
        seed=args.seed,
        alpha=args.alpha,
    )
    if args.json:
        payload = result.to_dict()
        payload["version"] = __version__
        payload["input"] = table.source
        payload["rows_dropped"] = design.dropped
        _emit_json(payload)
    else:
        _print_sensitivity_text(result, table, design)
    return 0


def _cmd_plot_mediation(args: argparse.Namespace) -> int:
    table = load_table(args.data)
    covariates = _split_covariates(args.covariates)
    interaction = _interaction_flag(args.interaction, args.treatment, args.mediator)
    design = build_design(
        table,
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=covariates,
        outcome_family=args.outcome_family,
    )
    spec = MediationSpec(
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=tuple(covariates),
        interaction=interaction,
        outcome_family=args.outcome_family,
    )
    result = mediate(
        design,
        spec,
        sim_method=args.sim_method,
        n_sims=args.n_sims,
        seed=args.seed,
        alpha=args.alpha,
    )
    svg = render_mediation_svg(result)
    path = _resolve_out(args.out)
    if path is None:
        sys.stdout.write(svg)
    else:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(svg)
        print(f"wrote {path}")
    return 0


def _cmd_plot_sensitivity(args: argparse.Namespace) -> int:
    table = load_table(args.data)
    covariates = _split_covariates(args.covariates)
    if args.interaction is not None:
        raise AnalysisError(
            "plot-sensitivity does not accept --interaction"
        )
    design = build_design(
        table,
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=covariates,
        outcome_family=args.outcome_family,
    )
    spec = MediationSpec(
        treatment=args.treatment,
        mediator=args.mediator,
        outcome=args.outcome,
        covariates=tuple(covariates),
        interaction=False,
        outcome_family=args.outcome_family,
    )
    result = sensitivity(
        design,
        spec,
        rho_values=parse_rho_grid(args.rho_grid),
        n_sims=args.n_sims,
        seed=args.seed,
        alpha=args.alpha,
    )
    svg = render_sensitivity_svg(result)
    path = _resolve_out(args.out)
    if path is None:
        sys.stdout.write(svg)
    else:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(svg)
        print(f"wrote {path}")
    return 0


def _cmd_engines(args: argparse.Namespace) -> int:
    if args.json:
        _emit_json({"version": __version__, "engines": _ENGINES})
        return 0
    lines = [f"{PROG} {__version__} | available engines", ""]
    for engine in _ENGINES:
        lines.append(f"  {engine['name']}")
        lines.append(f"    {engine['summary']}")
        lines.append(
            f"    inference: {', '.join(engine['inference'])}; "
            f"outcomes: {', '.join(engine['outcomes'])}"
        )
        lines.append(f"    reference: {engine['reference']}")
        lines.append("")
    sys.stdout.write("\n".join(lines))
    return 0


def _add_data_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="CSV or JSON input file")
    parser.add_argument("--treatment", required=True, help="treatment column name")
    parser.add_argument("--mediator", required=True, help="mediator column name")
    parser.add_argument("--outcome", required=True, help="outcome column name")
    parser.add_argument(
        "--covariates",
        default="",
        help="comma-separated covariate columns (default: none)",
    )
    parser.add_argument(
        "--outcome-family",
        choices=["linear", "logit"],
        default="linear",
        help="outcome model link (default: linear)",
    )
    parser.add_argument(
        "--n-sims",
        type=int,
        default=1000,
        help="simulation draws (default: 1000)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="two-sided alpha (default: 0.05)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Zero-dependency clinical causal mediation analysis: Imai-Keele-Tingley "
            "ACME/ADE, Sobel tests, exposure-mediator interaction, rho sensitivity "
            "and deterministic SVG reporting."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"{PROG} {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_mediate = subparsers.add_parser(
        "mediate", help="estimate ACME, ADE, total effect and proportion mediated"
    )
    _add_data_options(p_mediate)
    p_mediate.add_argument(
        "--interaction",
        nargs="?",
        const="auto",
        default=None,
        help="include an exposure-mediator product term (optional T:M value)",
    )
    p_mediate.add_argument(
        "--sim-method",
        choices=["quasi-bayes", "bootstrap"],
        default="quasi-bayes",
        help="interval estimation method (default: quasi-bayes)",
    )
    p_mediate.add_argument("--json", action="store_true", help="emit JSON")
    p_mediate.add_argument(
        "--r-code", action="store_true", help="print a reproducible base-R script"
    )
    p_mediate.set_defaults(func=_cmd_mediate)

    p_sens = subparsers.add_parser(
        "sensitivity", help="Imai-Keele-Yamamoto rho sensitivity analysis"
    )
    _add_data_options(p_sens)
    p_sens.add_argument(
        "--rho-grid",
        default="-0.9:0.9:0.05",
        help="rho grid as min:max:step (default: -0.9:0.9:0.05)",
    )
    p_sens.add_argument(
        "--interaction",
        nargs="?",
        const="auto",
        default=None,
        help="unsupported for sensitivity; present for a clear error message",
    )
    p_sens.add_argument("--json", action="store_true", help="emit JSON")
    p_sens.set_defaults(func=_cmd_sensitivity)

    p_plot_m = subparsers.add_parser(
        "plot-mediation", help="write a deterministic mediation SVG"
    )
    _add_data_options(p_plot_m)
    p_plot_m.add_argument(
        "--interaction",
        nargs="?",
        const="auto",
        default=None,
        help="include an exposure-mediator product term (optional T:M value)",
    )
    p_plot_m.add_argument(
        "--sim-method",
        choices=["quasi-bayes", "bootstrap"],
        default="quasi-bayes",
    )
    p_plot_m.add_argument("--out", default=None, help="output SVG path (default: stdout)")
    p_plot_m.set_defaults(func=_cmd_plot_mediation)

    p_plot_s = subparsers.add_parser(
        "plot-sensitivity", help="write a deterministic sensitivity SVG"
    )
    _add_data_options(p_plot_s)
    p_plot_s.add_argument(
        "--rho-grid",
        default="-0.9:0.9:0.05",
        help="rho grid as min:max:step (default: -0.9:0.9:0.05)",
    )
    p_plot_s.add_argument(
        "--interaction",
        nargs="?",
        const="auto",
        default=None,
        help="unsupported for sensitivity plots",
    )
    p_plot_s.add_argument("--out", default=None, help="output SVG path (default: stdout)")
    p_plot_s.set_defaults(func=_cmd_plot_sensitivity)

    p_engines = subparsers.add_parser("engines", help="list available engines")
    p_engines.add_argument("--json", action="store_true", help="emit JSON")
    p_engines.set_defaults(func=_cmd_engines)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (DataError, AnalysisError, RegressionError) as exc:
        sys.stderr.write(f"{PROG}: error: {exc}\n")
        return 2
    except FileNotFoundError as exc:
        sys.stderr.write(f"{PROG}: error: {exc}\n")
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        sys.stderr.write(f"{PROG}: interrupted\n")
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
