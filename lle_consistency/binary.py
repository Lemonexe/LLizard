"""Paired isobaric binary implementation of Fernández et al., Eqs. 9–17.

One model coexistence anchor at the dataset's lowest T defines each integrated
branch. The third component and the exploratory ternary code are never used.
"""

import numpy as np

from .assessment import aggregate, read_rows, score
from .integration import binary_rhs, integrate_binary_branch, integrate_binary_temperature
from .model import R, model_from_dict
from .numerics import NumericalFailure, activities, equilibrium
from .tangent import TPD_TOL, binary_minimum, contact_check


def binary_decision(points, kappa):
    """Section 4.1: positive phase mean in either direction, VPN of T OR x >50%.

    Missing directions do not invalidate an available alternative. Missing both
    directions at any row prevents a complete assessment. Missing zeta likewise
    prevents a complete paired-data assessment. Equality b=0 does not pass.
    """
    phases = {}
    for phase in ("I", "II"):
        keys = ("x" + phase + "_score", "T" + phase + "_score")
        means = {}
        passing = []
        available = []
        for key in keys:
            ss = [p[key] for p in points if key in p]
            means[key] = (
                float(np.mean([kappa * s["sigma"] - abs(s["residual"]) for s in ss]))
                if ss
                else None
            )
        for p in points:
            ss = [p[k] for k in keys if k in p]
            available.append(bool(ss))
            passing.append(any(kappa * s["sigma"] > abs(s["residual"]) for s in ss))
        # A global mean must represent the complete series in that direction.
        globals_ok = any(
            means[k] is not None and all(k in p for p in points) and means[k] > 0 for k in keys
        )
        phases[phase] = dict(
            mean_b=means,
            counts={k: sum(k in p for p in points) for k in keys},
            VPN_OR_percent=100 * sum(passing) / len(points),
            evaluated=sum(available),
            total=len(points),
            passed=bool(globals_ok and sum(passing) > len(points) / 2 and all(available)),
        )
    zz = [p["zeta_I"] for p in points if "zeta_I" in p]
    zb = [kappa * s["sigma"] - abs(s["residual"]) for s in zz]
    differential = dict(
        mean_b=float(np.mean(zb)) if zb else None,
        VPN_percent=100 * sum(v > 0 for v in zb) / len(points),
        evaluated=len(zz),
        total=len(points),
        passed=bool(
            len(zz) == len(points) and np.mean(zb) > 0 and sum(v > 0 for v in zb) > len(points) / 2
        ),
    )
    complete = all(v["evaluated"] == len(points) for v in phases.values()) and len(zz) == len(
        points
    )
    return dict(
        phases=phases,
        differential=differential,
        complete=complete,
        passed=bool(
            complete and all(v["passed"] for v in phases.values()) and differential["passed"]
        ),
    )


def assess_binary(data_path, config, kappa=3.0, stability_resolution=24, model_type=None):
    return assess_binary_rows(
        read_rows(data_path, 2), config, kappa, stability_resolution, model_type
    )


def assess_binary_rows(rows, config, kappa=3.0, stability_resolution=24, model_type=None):
    """Assess validated (id, temperature, pressure, x, y) records."""
    model = model_from_dict(config, model_type)
    if len(model.components) != 2:
        raise ValueError("Binary assessment requires exactly two model components")
    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be positive")
    if "pressure_kPa" in config and abs(rows[0][2] - config["pressure_kPa"]) > 1e-6:
        raise ValueError("Data pressure differs from model metadata")
    u = config["uncertainty"]
    input_k = float(u["input_coverage_factor"])
    if not np.isfinite(input_k) or input_k <= 0:
        raise ValueError("Positive finite input coverage factor required")
    sig = np.array([u["T_expanded"], u["xI_expanded"], u["xII_expanded"]], float) / input_k
    if not np.isfinite(sig).all() or np.any(sig <= 0):
        raise ValueError("Positive finite uncertainties required")
    bounds = config.get("T_bounds_K", [min(r[1] for r in rows) - 20, max(r[1] for r in rows) + 20])
    if (
        len(bounds) != 2
        or not 0 < bounds[0] < bounds[1]
        or any(not bounds[0] <= r[1] <= bounds[1] for r in rows)
    ):
        raise ValueError("Temperature bounds must include all measured temperatures")
    requested_kappa = kappa
    kappa = 3.0
    rich = [str(i) for i, _, _, x, y in rows if x[0] > y[0]]
    lean = [str(i) for i, _, _, x, y in rows if x[0] < y[0]]
    if len(rich) + len(lean) != len(rows):
        raise ValueError("Binary input contains coincident endpoints")
    if rich and lean:
        raise ValueError(
            "Mixed phase order. Check rows with the richer phase in column II: " + ", ".join(lean)
        )
    swapped = bool(lean)
    if swapped:
        rows = [(ident, T, p, y, x) for ident, T, p, x, y in rows]
        sig = sig[[0, 2, 1]]
    # Keep measured independent x1; set dependent x2 by closure, do not normalize x1.
    observed = []
    for ident, T, p, x, y in rows:
        if not 0 < x[0] < 1 or not 0 < y[0] < 1:
            raise ValueError("Binary LLE requires interior fractions of both present species")
        observed.append((ident, T, p, np.array([x[0], 1 - x[0]]), np.array([y[0], 1 - y[0]]), x, y))
    first = min(observed, key=lambda r: r[1])
    T0 = first[1]
    anchor = dict(
        T_K=T0,
        source_point_id=first[0],
        boundary_condition="Model isoactivity at minimum measured T; never force an experimental point onto the reference curve",
    )
    try:
        a0, b0 = equilibrium(model, T0, first[3], first[4])
        anchor.update(xI=a0.tolist(), xII=b0.tolist(), contact=contact_check(model, T0, a0, b0))
    except (NumericalFailure, np.linalg.LinAlgError) as exc:
        anchor["failure"] = str(exc)
    points = []
    for ident, T, p, x, y, xraw, yraw in observed:
        out = dict(
            id=ident,
            T_K=T,
            p_kPa=p,
            active_components=model.components,
            method="binary",
            xI_observed=x.tolist(),
            xII_observed=y.tolist(),
            closure_correction_I=(x - xraw).tolist(),
            closure_correction_II=(y - yraw).tolist(),
            warnings=[],
            ln_activity_difference=(activities(model, T, x) - activities(model, T, y)).tolist(),
            hE_observed_J_mol=[float(model.he(T, x)), float(model.he(T, y))],
        )
        out["ratio_uncertainty_reliable"] = bool(min(x.min() / sig[1], y.min() / sig[2]) >= 3)
        if not out["ratio_uncertainty_reliable"]:
            out["warnings"].append(
                "A ratio denominator or trace fraction is below 3 standard uncertainties: linearized zeta coverage is unreliable."
            )
        if "failure" not in anchor:
            try:
                coarse = integrate_binary_temperature(model, T0, a0[0], b0[0], [T], max_step=0.5)[0]
                fine = integrate_binary_temperature(model, T0, a0[0], b0[0], [T], max_step=0.25)[0]
                if np.max(abs(coarse - fine)) > min(sig[1:]) / 100:
                    raise NumericalFailure(
                        "x(T) failed step-halving uncertainty-based convergence check"
                    )
                a = np.array([fine[0], 1 - fine[0]])
                b = np.array([fine[1], 1 - fine[1]])
                out["contact"] = contact_check(model, T, a, b)
                out.update(binary_minimum(model, T, a, b, stability_resolution))
                out.update(
                    xI_calculated=a.tolist(),
                    xII_calculated=b.tolist(),
                    xI_score=score(x[0] - a[0], sig[1], kappa),
                    xII_score=score(y[0] - b[0], sig[2], kappa),
                    x_method="Eq. 9 inverse parameterization, common lowest-T anchor; RK4 step-halving checked",
                )
                # Published forward zeta; reverse orientation is an extra diagnostic only.
                for phase, xx, yy, aa, bb, sx, sy in [
                    ("I", x, y, a, b, sig[1], sig[2]),
                    ("II", y, x, b, a, sig[2], sig[1]),
                ]:
                    try:
                        ze = yy[1] / xx[1] - yy[0] / xx[0]
                        grad = binary_rhs(model, aa[0], np.array([T, bb[0]]))[0]
                        zc = float(
                            bb @ model.dln_dx(T, aa)[:, 0]
                            + (model.he(T, bb) / (R * T * T) + bb @ model.dln_dT(T, aa)) * grad
                        )
                        dx = yy[1] / xx[1] ** 2 + yy[0] / xx[0] ** 2
                        dy = -1 / xx[1] - 1 / xx[0]
                        sz = float(np.hypot(dx * sx, dy * sy))
                        out["zeta_" + phase] = dict(
                            observed=float(ze), calculated=zc, **score(ze - zc, sz, kappa)
                        )
                    except (NumericalFailure, np.linalg.LinAlgError) as exc:
                        out["warnings"].append(f"zeta {phase} unavailable: {exc}")
            except (NumericalFailure, np.linalg.LinAlgError) as exc:
                out["warnings"].append(f"x(T) unavailable: {exc}")
            for phase, xx, aa, bb in [("I", x, a0, b0), ("II", y, b0, a0)]:
                try:
                    distance = abs(xx[0] - aa[0])
                    step = max(distance / 128, 1e-12)
                    coarse = integrate_binary_branch(
                        model, T0, aa[0], bb[0], [xx[0]], max_step=step
                    )[0]
                    fine = integrate_binary_branch(
                        model, T0, aa[0], bb[0], [xx[0]], max_step=step / 2
                    )[0]
                    tc = float(fine[0])
                    if abs(coarse[0] - tc) > sig[0] / 100:
                        raise NumericalFailure("T(x) failed step-halving convergence check")
                    if not bounds[0] <= tc <= bounds[1]:
                        raise NumericalFailure("T(x) outside configured model temperature bounds")
                    other = np.array([fine[1], 1 - fine[1]])
                    out["T" + phase + "_contact"] = contact_check(model, tc, xx, other)
                    stability = binary_minimum(model, tc, xx, other, stability_resolution)
                    out["T" + phase + "_stability"] = stability
                    if stability["min_TPD_RT"] < -TPD_TOL:
                        raise NumericalFailure("Inverse prediction fails the supporting-line check")
                    out["T" + phase + "_calculated_K"] = tc
                    out["T" + phase + "_score"] = score(T - tc, sig[0], kappa)
                    out["T" + phase + "_method"] = (
                        "Eq. 9 explicit integration from common lowest-T model anchor; step-halving checked"
                    )
                except (NumericalFailure, np.linalg.LinAlgError) as exc:
                    out["warnings"].append(f"T({phase}) unavailable: {exc}")
        else:
            out["warnings"].append("No valid integration anchor: " + anchor["failure"])
        for phase in ("I", "II"):
            ss = [
                out[key] for key in ("x" + phase + "_score", "T" + phase + "_score") if key in out
            ]
            out["integral_" + phase] = dict(evaluated=bool(ss), passed=any(s["passed"] for s in ss))
        points.append(out)
    metrics = ["xI_score", "xII_score", "TI_score", "TII_score", "zeta_I", "zeta_II"]
    summaries = {key: aggregate([p[key] for p in points if key in p], kappa) for key in metrics}
    for s in summaries.values():
        s["missing"] = len(points) - s["n"]
    decision = binary_decision(points, kappa)
    unstable = any(p.get("min_TPD_RT", 0) < -TPD_TOL for p in points)
    kmin = next((k for k in range(2, 11) if binary_decision(points, k)["passed"]), None)
    verdict = (
        "model_stability_failed"
        if unstable
        else "incomplete"
        if not decision["complete"]
        else "conditionally_accepted"
        if decision["passed"]
        else "rejected_data_model_pair"
    )
    sensitivity = dict(kappa=requested_kappa, **binary_decision(points, requested_kappa))
    return dict(
        method="published paired binary test, Eqs. 9–17 and Section 4.1",
        model_type=type(model).__name__,
        model_config=config,
        kappa=kappa,
        verdict=verdict,
        anchor=anchor,
        phases_swapped=swapped,
        phase_I_rich_in=model.components[0],
        sensitivity=sensitivity,
        quality=quality_message(kmin, verdict),
        stability_resolution=stability_resolution,
        TPD_tolerance_RT=TPD_TOL,
        standard_uncertainties=dict(T_K=sig[0], xI=sig[1], xII=sig[2]),
        paper_criteria=decision,
        kappa_min_integer_scan_2_to_10=kmin if not unstable else None,
        stability_screen_failed=unstable,
        summaries=summaries,
        boundary_summaries={},
        points=points,
        limitations=[
            "Binary paired-data implementation; no ternary projection, anchoring coordinate or ternary acceptance rule is used.",
            "The tested object is data + model. Excess enthalpy is derived from the supplied model without independent calorimetry or VLE constraints.",
            "Both directions use one common model isoactivity anchor at the lowest measured temperature. The paper specifies the lowest-temperature integration end but not a fully reproducible numerical boundary-condition algorithm; the model anchor is explicit here.",
            "x(T) uses inverse-parameterized Eq. 9; T(x) uses explicit Eq. 9. RK4 step-halving and isoactivity drift checks are required. Critical points, turning points and out-of-bound predictions remain unavailable.",
            "x1 is the independent measured fraction; x2=1-x1. The printed x2 is retained for closure correction diagnostics. No trace fraction is rescaled to force closure.",
            "Paper Section 4.1: each phase needs a positive full-series mean b in x or T and >50% points passing x OR T. The paired differential test also needs positive mean b and >50% positive points. Missing directions can use an available alternative; missing all alternatives is incomplete.",
            "Expanded uncertainties are converted with the configured input coverage factor provided by the researcher.",
            "Zeta uses first-order propagation with independent phase x1 errors; no fitted-parameter or model uncertainty is available. Trace fractions can invalidate Gaussian ratio/coverage interpretations even when the nominal criterion passes.",
            "Kappa minimum scans integers 2–10, matching the paper quality scale starting at 2. Null means not found, incomplete or unstable; inspect verdict. The quality scale describes the data and reference model together.",
            "The binary stability screen refines local minima on two meshes. A negative witness rejects a candidate. The search cannot certify global stability.",
            "Only measured paired binary data are accepted; unpaired cloud-point mode is outside this interface. Source-paper example parameters/SI were not supplied, so exact reproduction of its numerical tables has not been established.",
        ],
    )


def quality_message(kmin, verdict):
    """Interpret the integer scan independently of the sensitivity threshold."""
    if verdict == "model_stability_failed":
        return "Quality unavailable because the reference model failed stability."
    if verdict == "incomplete":
        return "Quality unavailable because the assessment is incomplete."
    if kmin is None:
        return "No pass through κ = 10. Unsuitable for practical use."
    if kmin == 2:
        return "High quality on the Fernández scale."
    if kmin == 3:
        return "Sufficient consistency on the Fernández scale."
    if kmin == 4:
        return "Limited to applications requiring lower precision."
    return "Unsuitable for practical use on the Fernández scale."
