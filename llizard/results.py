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
    "isoactivity_failed": "Tb · Supplied activities differ",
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
    mapping = "input II → I, input I → II" if result["phases_swapped"] else "input order unchanged"
    scan = (
        str(kmin)
        if kmin
        else ("above 10" if result["verdict"] == "rejected_data_model_pair" else "unavailable")
    )
    summary = [
        f"Gibbs–Duhem consistency (Fernández et al.) · {result['model_type']}",
        f"{VERDICTS[result['verdict']]} at κ = {result['kappa']:g}, {len(points)} tie-lines.",
        f"Minimum integer κ in scan 2–10: {scan}. {result['quality']}",
        f"Phase I is richer in {result['phase_I_rich_in']} ({mapping}).",
        f"Phase I / II integral VPN: {decision['phases']['I']['VPN_OR_percent']:.1f}% / "
        f"{decision['phases']['II']['VPN_OR_percent']:.1f}%. "
        f"Differential VPN: {decision['differential']['VPN_percent']:.1f}%.",
        f"Standard uncertainties u(T), u(xᴵ), u(xᴵᴵ): {conditions['T_K']:g} K, "
        f"{conditions['xI']:g}, {conditions['xII']:g}.",
        "This verdict describes the data and model together. Excess enthalpy comes from the model.",
    ]
    for label, phase in decision["phases"].items():
        means = ", ".join(
            f"{k[0]} = {value(mean) or 'unavailable'} ({phase['counts'][k]}/{phase['total']})"
            for k, mean in phase["mean_b"].items()
        )
        summary.append(f"Phase {label} mean b · {means}")
    diff = decision["differential"]
    summary.append(
        f"Differential mean b = {value(diff['mean_b']) or 'unavailable'} ({diff['evaluated']}/{diff['total']})."
    )
    sensitivity = result["sensitivity"]
    if sensitivity["kappa"] != 3:
        outcome = (
            "incomplete"
            if not sensitivity["complete"]
            else ("pass" if sensitivity["passed"] else "fail")
        )
        summary.append(
            f"Sensitivity only · residual criteria at κ = {sensitivity['kappa']:g} · {outcome}. The reference decision uses κ = 3."
        )
    if any(not p["ratio_uncertainty_reliable"] for p in points):
        summary.append(
            "Trace fractions make the linearized ζ uncertainty unreliable. Interpret the nominal scores cautiously."
        )
    table = [
        [
            "Row",
            "Phase I rich in",
            "Input order",
            "Reference κ",
            "T (K)",
            "Δx I",
            "Δx II",
            "ΔT I (K)",
            "ΔT II (K)",
            "Δζ I",
            "Integral I",
            "Integral II",
            "Differential I",
            "Minimum TPD/RT",
            "Trial x₁",
            "Mesh change in minimum",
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
                result["phase_I_rich_in"],
                mapping,
                "3",
                value(p["T_K"]),
                *(value(p.get(k, {}).get("residual")) for k in keys),
                *flags,
                "Pass"
                if differential and differential["passed"]
                else "Fail"
                if differential
                else "Unavailable",
                value(p.get("min_TPD_RT")),
                value(p.get("min_location", [None])[0]),
                value(p.get("refinement_change_RT")),
                " | ".join(p["warnings"]),
            ]
        )
    return "\n".join(summary), tsv(table)


def stability_report(result):
    points = result["points"]
    names = result["model"]["components"]
    direct = result["input_mode"] == "calculated"
    summary = [
        f"Common tangent-plane stability (Marcilla et al.) · {result['model']['model_type']}",
        f"Numerical search with {result['resolution']} subdivisions and TPD/RT tolerance {result['TPD_tolerance_RT']:g}.",
        (
            f"Supplied calculated endpoints · Tb checks input activities. Rounding allowance {result['rounding_allowance']:g} in |Δ ln a|."
            if direct
            else "Measured inputs · Ta checks the reconstructed split at each midpoint. Tb is unassessed."
        ),
        "Ta checks whether a lower energy is found for the candidate. A numerical search cannot certify global stability.",
        result["coverage"],
    ]
    for label, count in (("Ternary tie-lines", 3), ("Binary boundary tie-lines", 2)):
        statuses = Counter(p["status"] for p in points if len(p["components"]) == count)
        if statuses:
            summary.append(
                f"{label} ({sum(statuses.values())}) · "
                + ", ".join(
                    f"{statuses[key]} {display.lower()}"
                    for key, display in STATUSES.items()
                    if statuses[key]
                )
            )
    if not direct:
        shifts = [p["max_endpoint_shift"] for p in points if "max_endpoint_shift" in p]
        if shifts:
            summary.append(f"Largest change from an input mole fraction · {max(shifts):.6g}")
    summary += [
        "",
        "Type B · expected miscibility and predicted gaps (first component mole fraction)",
    ]
    for entry in result["edges"]:
        pair = " + ".join(entry["pair"])
        ranges = ", ".join(
            f"{lo:.6g} to {hi:.6g}" for lo, hi in entry.get("gap_endpoints_x_first", [])
        )
        predicted = entry.get("reason", ranges or "no gap found")
        summary.append(
            f"{pair} at {entry['T_K']:g} K · expected {entry['expected']} · {predicted} · B {entry['B']}"
        )
    table = [
        [
            "Row",
            "T (K)",
            "Components tested",
            "Input",
            "Tb",
            "Ta",
            "Input max |Δ ln activity|",
            "Max endpoint shift",
            "Shift I (tested order)",
            "Shift II (tested order)",
            "Status",
            "Minimum TPD/RT",
            "Candidate max |Δ ln activity|",
            "Trial fractions (tested order)",
            "Failed refinements",
            *(f"Calc I · {name}" for name in names),
            *(f"Calc II · {name}" for name in names),
            "Competing split ΔG/RT",
            "Competing split method",
            "Competing plane search",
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
                result["input_mode"],
                p.get("Tb", "unassessed"),
                p.get("Ta", "unassessed"),
                value(p.get("max_input_mismatch")),
                value(p.get("max_endpoint_shift")),
                ", ".join(map(value, p.get("residual_I", []))),
                ", ".join(map(value, p.get("residual_II", []))),
                STATUSES[p["status"]],
                value(p.get("min_TPD_RT")),
                value(p.get("max_log_activity_residual")),
                ", ".join(map(value, p.get("min_location", []))),
                p.get("refinement_failures", ""),
                *ends,
                value(split.get("energy_change_RT")),
                split.get("method", ""),
                split.get("support_search", ""),
                p.get("reason", split.get("solver_error", "")),
            ]
        )
    return "\n".join(summary), tsv(table)


def correlation_report(result):
    """Readable interpretation, spreadsheet coefficients and point diagnostics."""
    basis = result.basis + " fractions"
    if result.molar_masses:
        basis += " from mole input"
    assignment = (
        "Automatic by enrichment"
        if result.carrier_phase == "auto"
        else f"Fixed carrier phase {result.carrier_phase}"
    )
    summary = [
        f"Tie-line correlations · {basis} · Y = A + B X",
        f"Carrier {result.carrier} · solute {result.solute} · solvent {result.solvent}",
        assignment,
        "R² describes linearity only. It cannot establish experimental accuracy, thermodynamic consistency or phase stability.",
    ]
    if result.basis == "mole":
        summary.append(
            "The reference equations use mass fractions. Select conversion for mole input to compare coefficients."
        )
    if result.molar_masses:
        masses = " / ".join(map(value, result.molar_masses))
        summary.append(f"Molar masses in carrier / solute / solvent order · {masses} g/mol")
    header = ["T (K)", "p (kPa)", "Equation", "Basis", "Carrier", "Solute", "Solvent", "Assignment"]
    coefficients = [[*header, "Used", "Total", "A", "B", "R²", "RMSE (Y)", "Notes"]]
    points = [
        [
            *header,
            "Row",
            "Carrier input phase",
            "X",
            "Y",
            "Fitted Y",
            "Y − fitted Y",
            "Excluded because",
            "Warnings",
        ]
    ]
    previous = None
    for fit in result.fits:
        conditions = (fit.temperature, fit.pressure)
        if conditions != previous:
            summary.extend(["", f"{fit.temperature:g} K · {fit.pressure:g} kPa"])
            for point in fit.points:
                if point.warning:
                    summary.append(f"Row {point.row} · {point.warning}")
            previous = conditions
        common = [
            *conditions,
            fit.equation,
            basis,
            result.carrier,
            result.solute,
            result.solvent,
            assignment,
        ]
        a, b, r2, rmse = map(value, (fit.intercept, fit.slope, fit.r_squared, fit.rmse))
        coefficients.append([*common, fit.n, len(fit.points), a, b, r2, rmse, fit.note])
        line = f"{fit.equation} · {fit.n}/{len(fit.points)} rows"
        if fit.slope is not None:
            line += f" · A = {a}   B = {b}   R² = {r2 or 'undefined'}   RMSE = {rmse}"
        if fit.note:
            line += f" · {fit.note}"
        summary.append(line)
        for point in fit.points:
            points.append(
                [
                    *common,
                    point.row,
                    point.carrier_phase,
                    value(point.x),
                    value(point.y),
                    value(point.fitted),
                    value(point.residual),
                    point.excluded,
                    point.warning,
                ]
            )
    if any(fit.n < len(fit.points) for fit in result.fits):
        summary.append("\nSee the point table for excluded rows and reasons.")
    return "\n".join(summary), tsv(coefficients), tsv(points)
