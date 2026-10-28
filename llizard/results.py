"""Copyable summaries and spreadsheet tables for the test tabs."""

import csv
from collections import Counter
from io import StringIO

VERDICTS = {
    "conditionally_accepted": "Conditionally accepted",
    "rejected_data_model_pair": "Data and model combination rejected",
    "incomplete": "Incomplete assessment",
    "model_stability_failed": "Model stability screen failed",
}
STATUSES = {
    "no_lower_energy_found": "No lower energy found",
    "lower_energy_found": "Lower energy found",
    "unresolved": "Unresolved",
}


def tsv(rows):
    stream = StringIO()
    csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(rows)
    return stream.getvalue()


def value(v):
    return "" if v is None else f"{v:.8g}"


def binary_report(result):
    decision = result["paper_criteria"]
    conditions = result["standard_uncertainties"]
    kmin = result["kappa_min_integer_scan_2_to_10"]
    points = result["points"]
    summary = [
        f"Gibbs–Duhem consistency (Fernández et al.) · {result['model_type']}",
        f"{VERDICTS[result['verdict']]} at κ = {result['kappa']:g}, {len(points)} tie-lines.",
        f"Minimum integer κ in scan 2–10: {kmin if kmin is not None else 'unavailable'}.",
        f"Phase I / II integral VPN: {decision['phases']['I']['VPN_OR_percent']:.1f}% / "
        f"{decision['phases']['II']['VPN_OR_percent']:.1f}%. "
        f"Differential VPN: {decision['differential']['VPN_percent']:.1f}%.",
        f"Standard uncertainties u(T), u(xᴵ), u(xᴵᴵ): {conditions['T_K']:g} K, "
        f"{conditions['xI']:g}, {conditions['xII']:g}.",
        "This verdict describes the data and model together. Excess enthalpy comes from the model.",
    ]
    table = [
        [
            "Row",
            "T (K)",
            "Δx I",
            "Δx II",
            "ΔT I (K)",
            "ΔT II (K)",
            "Δζ I",
            "Integral I",
            "Integral II",
            "Differential I",
            "Minimum grid TPD/RT",
            "Details",
        ]
    ]
    keys = ("xI_score", "xII_score", "TI_score", "TII_score", "zeta_I")
    for p in points:
        checks = [p[f"integral_{phase}"] for phase in ("I", "II")]
        flags = [
            "Pass" if check["passed"] else "Fail" if check["evaluated"] else "Unavailable"
            for check in checks
        ]
        differential = p.get("zeta_I")
        table.append(
            [
                p["id"],
                value(p["T_K"]),
                *(value(p.get(k, {}).get("residual")) for k in keys),
                *flags,
                "Pass"
                if differential and differential["passed"]
                else "Fail"
                if differential
                else "Unavailable",
                value(p.get("minimum_grid_TPD_RT")),
                " | ".join(p["warnings"]),
            ]
        )
    return "\n".join(summary), tsv(table)


def stability_report(result):
    points = result["points"]
    names = result["model"]["components"]
    summary = [
        f"Common tangent-plane stability (Marcilla et al.) · {result['model']['model_type']}",
        f"Numerical search with {result['resolution']} subdivisions and TPD/RT tolerance {result['TPD_tolerance_RT']:g}.",
        "Each calculated split uses the midpoint of the measured tie-line as its overall composition.",
    ]
    for label, count in (("Ternary tie-lines", 3), ("Binary boundary tie-lines", 2)):
        statuses = Counter(p["status"] for p in points if len(p["components"]) == count)
        if statuses:
            summary.append(
                f"{label} ({sum(statuses.values())}) · "
                + ", ".join(
                    f"{statuses[key]} {display.lower()}" for key, display in STATUSES.items()
                )
            )
    gaps = [entry for entry in result["edges"] if entry["sampled_gap_endpoints_x_first"]]
    if gaps:
        summary += [
            "",
            "Predicted binary miscibility gaps (mole fraction of first component).",
        ]
        for entry in gaps:
            pair = " + ".join(entry["pair"])
            ranges = ", ".join(
                f"{lo:.5g} to {hi:.5g}" for lo, hi in entry["sampled_gap_endpoints_x_first"]
            )
            summary.append(f"{pair} at {entry['T_K']:g} K · {ranges}")
    table = [
        [
            "Row",
            "T (K)",
            "Components tested",
            "Status",
            "Minimum TPD/RT",
            "Maximum |Δ ln activity|",
            *(f"Calc I · {name}" for name in names),
            *(f"Calc II · {name}" for name in names),
            "Competing split ΔG/RT",
            "Details",
        ]
    ]
    for p in points:
        split = p.get("competing_split", {})
        ends = []
        for phase in ("I", "II"):
            calculated = p.get(f"calculated_{phase}")
            by_name = dict(zip(p["components"], calculated)) if calculated is not None else {}
            ends.extend(
                value(by_name.get(name, 0) if calculated is not None else None) for name in names
            )
        table.append(
            [
                p["id"],
                value(p["T_K"]),
                " + ".join(p["components"]),
                STATUSES[p["status"]],
                value(p.get("min_TPD_RT")),
                value(p.get("max_log_activity_residual")),
                *ends,
                value(split.get("energy_change_RT")),
                p.get("reason", split.get("solver_error", "")),
            ]
        )
    return "\n".join(summary), tsv(table)
