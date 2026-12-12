import argparse
import csv
import json
from pathlib import Path

from .assessment import assess


def report_markdown(result):
    lines = [
        "# LLE consistency assessment",
        "",
        f"Verdict: **{result['verdict']}** at kappa = {result['kappa']:g}.",
        "",
        result["method"] + ".",
        "",
        f"These results measure compatibility of the observations with the supplied fitted {result.get('model_type', 'UNIQUAC')} model. "
        "Rejection can reflect experimental error, model inadequacy, rounded parameters, or uncertainty assumptions. "
        "Acceptance cannot establish independent thermodynamic accuracy.",
        "",
    ]
    if "ternary" in result["method"]:
        lines += [
            "**The binary paper’s dataset acceptance and kappa quality grades do not apply to these ternary data.** "
            "The values below are exploratory model-assisted diagnostics.",
            "",
        ]
    if "paper_criteria" in result:
        mapping = (
            "input columns and uncertainties exchanged"
            if result["phases_swapped"]
            else "input order unchanged"
        )
        lines.extend(
            [
                f"Phase I is richer in {result['phase_I_rich_in']} ({mapping}).",
                result["quality"],
                "",
            ]
        )
        sensitivity = result["sensitivity"]
        if sensitivity["kappa"] != 3:
            label = (
                "incomplete"
                if not sensitivity["complete"]
                else ("pass" if sensitivity["passed"] else "fail")
            )
            lines.extend(
                [
                    f"Sensitivity only at κ = {sensitivity['kappa']:g} · residual criteria {label}. The reference decision uses κ = 3.",
                    "",
                ]
            )
    if result["stability_screen_failed"]:
        lines += [
            "**A negative tangent-plane distance was found: at least one predicted phase pair fails the model stability screen.**",
            "",
        ]
    lines += [
        "| Metric | Available / total | Mean b | VPN (%) | Conditional criterion met |",
        "|---|---:|---|---|---|",
    ]

    def fmt(v):
        return ", ".join(f"{x:.5g}" for x in v) if isinstance(v, list) else str(v)

    for key, s in result["summaries"].items():
        lines.append(
            f"| {key} | {s['n']} / {s['n'] + s['missing']} | {fmt(s.get('mean_b', []))} | {fmt(s.get('VPN_percent', []))} | {s.get('criterion_met', 'unavailable')} |"
        )
    if result["boundary_summaries"]:
        lines += [
            "",
            "Binary boundary rows are excluded from the ternary aggregates; their separate aggregates are in JSON.",
            "",
        ]
    if "paper_criteria" in result:
        lines += [
            "",
            "## Binary decision",
            "",
            f"Common integration anchor: T = {result['anchor']['T_K']:.2f} K, source point {result['anchor']['source_point_id']}.",
            "",
        ]
        for phase, decision in result["paper_criteria"]["phases"].items():
            lines.append(
                f"Phase {phase}: VPN for T OR x = {decision['VPN_OR_percent']:.1f}%; full phase criterion = {decision['passed']}."
            )
        lines += [
            "",
            f"Forward differential criterion = {result['paper_criteria']['differential']['passed']}; complete assessment = {result['paper_criteria']['complete']}.",
            "",
        ]
    lines += [
        "",
        "b = kappa × standard uncertainty − absolute residual; b > 0 passes the conditional point check. "
        "Mean b > 0 and VPN > 50% define the displayed aggregate diagnostic, separately for every coordinate. "
        "Composition scores are dimensionless; temperature scores are K; zeta is dimensionless. "
        + (
            "For ternary composition checks the fixed organic x1 coordinate has an imposed zero residual."
            if "ternary" in result["method"]
            else "Binary composition scores refer to the single independent x1 coordinate; reverse zeta is diagnostic only."
        ),
        "",
        "| Point | T (K) | Mode | max abs dxI | max abs dxII | Minimum TPD/RT | Trial x1 | Notes |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for p in result["points"]:

        def err(key):
            if key not in p:
                return "unavailable"
            value = p[key]["residual"]
            return f"{max(abs(v) for v in value) if isinstance(value, list) else abs(value):.5g}"

        lines.append(
            f"| {p['id']} | {p['T_K']:.2f} | {p['method']} | {err('xI_score')} | {err('xII_score')} | {p.get('min_TPD_RT', p.get('minimum_grid_TPD_RT', 'unavailable'))} | {p.get('min_location', [''])[0]} | {'; '.join(p['warnings'])} |"
        )
    lines += ["", "## Interpretation and assumptions", ""] + [
        f"- {s}" for s in result["limitations"]
    ]
    lines += [
        "",
        (
            "Integer kappa minimum (scan 2–10): " + str(result["kappa_min_integer_scan_2_to_10"])
            if "kappa_min_integer_scan_2_to_10" in result
            else "Integer kappa minimum (scan 1–10, binary only): "
            + str(result["kappa_min_integer_scan_1_to_10"])
        ),
        "",
        "Reference: Fernández, Ortega & Wisniak (2022), DOI [10.1002/aic.17630](https://doi.org/10.1002/aic.17630).",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Assess paired binary/ternary isobaric LLE using NRTL or UNIQUAC"
    )
    parser.add_argument("data")
    parser.add_argument("model")
    parser.add_argument("--output", default="results/assessment")
    parser.add_argument(
        "--exploratory-ternary",
        action="store_true",
        help="Explicitly enable the unpublished ternary extension; binary is the default",
    )
    parser.add_argument(
        "--model-type",
        choices=["NRTL", "UNIQUAC"],
        help="Select model parser; defaults to model_type in JSON (legacy default: UNIQUAC)",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=3.0,
        help="Additional binary sensitivity threshold. Reference κ remains 3.",
    )
    parser.add_argument("--stability-resolution", type=int, default=24)
    args = parser.parse_args()
    if args.stability_resolution < 4:
        parser.error("stability resolution must be >=4")
    try:
        result = assess(
            args.data,
            json.loads(Path(args.model).read_text()),
            args.kappa,
            args.stability_resolution,
            args.model_type,
            args.exploratory_ternary,
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    output.with_suffix(".md").write_text(report_markdown(result))
    # Flat scores are convenient for plotting in any spreadsheet/package.
    with output.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "T_K",
                "metric",
                "coordinate",
                "residual",
                "sigma",
                "b",
                "passed",
                "kappa",
                "phase_I_rich_in",
                "phases_swapped",
            ]
        )
        for p in result["points"]:
            for metric in result["summaries"]:
                if metric not in p:
                    continue
                s = p[metric]
                vals = [
                    v if isinstance(v, list) else [v]
                    for v in [s["residual"], s["sigma"], s["b"], s["passed"]]
                ]
                for j, row in enumerate(zip(*vals)):
                    w.writerow(
                        [
                            p["id"],
                            p["T_K"],
                            metric,
                            j + 1,
                            *row,
                            result["kappa"],
                            result.get("phase_I_rich_in", ""),
                            result.get("phases_swapped", ""),
                        ]
                    )
    print(f"{result['verdict']} at κ = {result['kappa']:g} · {output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
