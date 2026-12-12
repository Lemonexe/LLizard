"""Marcilla phase stability assessment at fixed T,p. Energies are in units of RT."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linprog, minimize
from scipy.special import expit, softmax

from .assessment import read_rows
from .model import model_from_dict
from .numerics import activities, logits
from .tangent import (
    ROOT_TOL,
    TPD_TOL,
    NumericalFailure,
    binary_minimum,
    contact_check,
    edge_curve,
    edge_mesh,
    edge_minimum,
    refine_gaps,
)
from .tangent import gaps as gaps

EXPECTATIONS = ("unknown", "miscible", "partial")
INPUT_MODES = ("measured", "calculated")


def composition(v):
    return softmax(np.r_[v, 0.0])


def feed_split(model, T, x, y):
    """Solve equality of activities AND the lever rule at the tie-line midpoint."""
    n = len(x) - 1
    feed = (x + y) / 2

    def unpack(v):
        return composition(v[:n]), composition(v[n : 2 * n]), expit(v[-1])

    def residual(v):
        a, b, f = unpack(v)
        return np.r_[
            activities(model, T, a) - activities(model, T, b), (f * a + (1 - f) * b - feed)[:-1]
        ]

    initial = np.clip(np.r_[logits(x), logits(y), 0.0], -49.0, 49.0)
    fit = least_squares(
        residual, initial, bounds=(-50, 50), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=500
    )
    a, b, f = unpack(fit.x)
    if np.linalg.norm(a - b) < 0.05:

        def scaled(v):
            left, right, _ = unpack(v)
            return residual(v) / max(np.linalg.norm(left - right), 1e-15)

        fit = least_squares(
            scaled, fit.x, bounds=(-50, 50), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=500
        )
        a, b, f = unpack(fit.x)
    if (
        not fit.success
        or not np.isfinite(fit.fun).all()
        or min(f, 1 - f) < 1e-8
        or np.max(abs(residual(fit.x))) > ROOT_TOL
    ):
        raise ValueError("No distinct isoactive, mass-balanced candidate near these observations")
    if (a - b) @ (x - y) < 0:
        a, b, f = b, a, 1 - f
    return a, b, float(f)


class Surface:
    def __init__(self, model, T, resolution):
        self.model, self.T = model, T
        self.n = len(model.components)
        self.resolution = resolution
        self.refinement_failures = 0
        u = edge_mesh(resolution)
        self.edges = {ij: edge_curve(model, T, *ij, u) for ij in combinations(range(self.n), 2)}
        if any(not np.isfinite(energies).all() for _, energies in self.edges.values()):
            raise ValueError(
                f"Nonfinite mixing energy on a binary edge at {T:g} K. Check the model parameters."
            )
        self.mesh, self.neighbors = None, []
        if self.n == 3:
            triples = [
                (i, j, resolution - i - j)
                for i in range(resolution + 1)
                for j in range(resolution + 1 - i)
            ]
            index = {v: k for k, v in enumerate(triples)}
            squared = np.square(np.array(triples, dtype=float))
            self.mesh = squared / squared.sum(axis=1)[:, None]
            self.energy = np.array([model.mixing_g(T, w) for w in self.mesh])
            if not np.isfinite(self.energy).all():
                raise ValueError(
                    f"Nonfinite ternary mixing energy at {T:g} K. Check the model parameters."
                )
            for i, j, k in triples:
                adjacent = [
                    (i + 1, j - 1, k),
                    (i - 1, j + 1, k),
                    (i + 1, j, k - 1),
                    (i - 1, j, k + 1),
                    (i, j + 1, k - 1),
                    (i, j - 1, k + 1),
                ]
                self.neighbors.append([index[v] for v in adjacent if v in index])

    def edge_gaps(self, i, j):
        return refine_gaps(self.model, self.T, i, j, *self.edges[i, j])

    def minimum(self, mu, a, b):
        self.refinement_failures = 0

        def distance(w):
            return float(self.model.mixing_g(self.T, w) - w @ mu)

        candidates = [(distance(w), w) for w in (a, b)]
        for (i, j), (points, g) in self.edges.items():
            candidate, failed = edge_minimum(self.model, self.T, i, j, points, g, mu)
            candidates.append(candidate)
            self.refinement_failures += failed
        if self.n == 3:
            values = self.energy - self.mesh @ mu
            seeds = [
                self.mesh[k]
                for k, adj in enumerate(self.neighbors)
                if values[k] <= min(values[adj])
            ]
            seeds.extend([a, b, np.ones(3) / 3])
            seeds.extend(0.8 * np.eye(3) + 0.2 / 3)

            def objective(v):
                w = composition(v)
                delta = activities(self.model, self.T, w) - mu
                value = w @ delta
                return value, (w * (delta - value))[:-1]

            for w in seeds:
                candidates.append((distance(w), w))
                interior = np.maximum(w, 1e-8)
                fit = minimize(
                    objective,
                    logits(interior),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(-38, 38)] * 2,
                    options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 250},
                )
                if not fit.success or not np.isfinite(fit.fun):
                    # Line searches can stall at a flat minimum. Retry with
                    # a derivative-free local method before reporting a failure.
                    fit = minimize(
                        lambda z: distance(composition(z)),
                        logits(interior),
                        method="Nelder-Mead",
                        bounds=[(-38, 38)] * 2,
                        options={"maxiter": 500, "xatol": 1e-8, "fatol": 1e-13},
                    )
                if not fit.success or not np.isfinite(fit.fun):
                    self.refinement_failures += 1
                else:
                    candidates.append((distance(composition(fit.x)), composition(fit.x)))
        return min(candidates, key=lambda item: item[0])

    def competing_split(self, feed, a, b, f, witness):
        # LP convexifies the sampled surface at exactly the same feed. Up to n
        # support points can contribute, including a candidate three-liquid split.
        split_g = f * self.model.mixing_g(self.T, a) + (1 - f) * self.model.mixing_g(self.T, b)
        if self.n == 3:
            # Refine the three contacts and then impose the feed lever rule.
            def contacts(v):
                return np.array([composition(z) for z in v.reshape(3, 2)])

            def differences(v):
                chemical = np.array([activities(self.model, self.T, w) for w in contacts(v)])
                return (chemical[1:] - chemical[0]).ravel()

            initial = np.clip(
                np.r_[logits(a), logits(b), logits(np.maximum(witness, 1e-14))], -49.0, 49.0
            )
            fit = least_squares(
                differences,
                initial,
                bounds=(-50, 50),
                gtol=1e-14,
                xtol=1e-14,
                ftol=1e-14,
                max_nfev=300,
            )
            phases = contacts(fit.x)
            if fit.success and np.linalg.cond(phases) < 1e10 and max(abs(fit.fun)) < ROOT_TOL:
                weights = np.linalg.solve(phases.T, feed)
                if min(weights) > 0:
                    energy = sum(
                        fraction * self.model.mixing_g(self.T, w)
                        for fraction, w in zip(weights, phases)
                    )
                    if energy < split_g:
                        minimum, _ = self.minimum(
                            activities(self.model, self.T, phases[0]), *phases[:2]
                        )
                        return dict(
                            method="three isoactive liquids at same feed",
                            support_search=(
                                "unresolved"
                                if self.refinement_failures
                                else "lower_energy_found"
                                if minimum < -TPD_TOL
                                else "no_lower_energy_found"
                            ),
                            energy_change_RT=float(energy - split_g),
                            min_TPD_RT=float(minimum),
                            compositions=phases.tolist(),
                            mole_fractions=weights.tolist(),
                        )
        blocks = [np.array([a, b, feed, witness]), *(points for points, _ in self.edges.values())]
        energies = [
            [self.model.mixing_g(self.T, w) for w in blocks[0]],
            *(g for _, g in self.edges.values()),
        ]
        if self.mesh is not None:
            blocks.append(self.mesh)
            energies.append(self.energy)
        points = np.vstack(blocks)
        fit = linprog(
            np.concatenate(energies), A_eq=points.T, b_eq=feed, bounds=(0, None), method="highs"
        )
        if not fit.success:
            return {"solver_error": fit.message}
        active = fit.x > 1e-8
        split_g = f * self.model.mixing_g(self.T, a) + (1 - f) * self.model.mixing_g(self.T, b)
        return dict(
            method="sampled convex envelope at same feed",
            energy_change_RT=float(fit.fun - split_g),
            compositions=points[active].tolist(),
            mole_fractions=fit.x[active].tolist(),
        )


def assess_stability(data, config, resolution=48, **options):
    result, surfaces = assess_stability_rows(read_rows(data, 3), config, resolution, **options)
    result["source_data"] = str(data)
    return result, surfaces


def assess_pair(surface, row, x, y, input_mode, rounding):
    """Distinguish a direct test of supplied contacts from midpoint reconstruction."""
    model, T = surface.model, surface.T
    direct = input_mode == "calculated"
    delta = activities(model, T, x) - activities(model, T, y)
    if not np.isfinite(delta).all():
        raise NumericalFailure("Nonfinite input log activities")
    row.update(
        observed_log_activity_residual=delta.tolist(),
        max_input_mismatch=float(max(abs(delta))),
        Ta="unassessed",
        Tb="unassessed" if direct else "not_applicable",
    )
    if direct:
        # Keep the actual supplied points. A tolerance for rounding cannot
        # turn two different tangent planes into one supporting plane.
        if row["max_input_mismatch"] > ROOT_TOL:
            if row["max_input_mismatch"] <= rounding:
                raise NumericalFailure(
                    "Mismatch within the stated rounding allowance. Supply more digits to test the plane."
                )
            row.update(
                status="isoactivity_failed",
                Tb="failed",
                reason="Supplied calculated endpoints disagree in activity beyond the allowance.",
            )
            return
        a, b, f = x, y, 0.5
        row["Tb"] = "passed"
    else:
        a, b, f = feed_split(model, T, x, y)
    mu = activities(model, T, a)
    feed = (x + y) / 2
    row.update(
        calculated_I=a.tolist(),
        calculated_II=b.tolist(),
        phase_I_fraction=f,
        max_log_activity_residual=float(max(abs(mu - activities(model, T, b)))),
        max_balance_residual=float(max(abs(f * a + (1 - f) * b - feed))),
        residual_I=(a - x).tolist(),
        residual_II=(b - y).tolist(),
        max_endpoint_shift=float(np.max(abs(np.r_[a - x, b - y]))),
    )
    if row["max_balance_residual"] > ROOT_TOL:
        raise NumericalFailure("Mass balance did not converge")
    row["contact"] = contact_check(model, T, a, b)
    if surface.n == 2:
        row.update(binary_minimum(model, T, a, b, surface.resolution))
        minimum, w = row["min_TPD_RT"], np.asarray(row["min_location"])
    else:
        minimum, w = surface.minimum(mu, a, b)
        row.update(
            min_TPD_RT=float(minimum),
            min_location=w.tolist(),
            refinement_failures=surface.refinement_failures,
        )
    if minimum < -TPD_TOL:
        row.update(status="lower_energy_found", Ta="failed")
        try:
            row["competing_split"] = surface.competing_split(feed, a, b, f, w)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
            row["competing_split"] = {"solver_error": str(exc)}
    elif row["refinement_failures"]:
        raise NumericalFailure("Some local minima could not be refined")
    else:
        row.update(status="no_lower_energy_found", Ta="no_violation_found")


def check_expectations(values):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 3
        or any(v not in EXPECTATIONS for v in values)
    ):
        raise ValueError("Specify unknown, miscible or partial for pairs 12, 13 and 23")
    return values


def compare_edges(surface, expected):
    for (i, j), expectation in zip(surface.edges, check_expectations(expected)):
        w, g = surface.edges[i, j]
        item = dict(
            T_K=surface.T,
            pair=[surface.model.components[i], surface.model.components[j]],
            expected=expectation,
            sampled_gap_endpoints_x_first=gaps(w[:, i], g),
        )
        try:
            refined = surface.edge_gaps(i, j)
            item["gap_endpoints_x_first"] = refined
            item["B"] = (
                "unknown"
                if expectation == "unknown"
                else "matched"
                if len(refined) == int(expectation == "partial")
                else "failed"
            )
        except (NumericalFailure, ValueError, np.linalg.LinAlgError) as exc:
            item.update(B="unresolved", reason=str(exc))
        yield item


def assess_stability_rows(
    rows,
    config,
    resolution=48,
    *,
    input_mode="measured",
    rounding=0.0,
    expectations=None,
    expectations_by_T=None,
):
    """Check supplied or reconstructed endpoints. Rounding is in |Δ ln activity|."""
    if resolution < 12:
        raise ValueError("Use at least 12 subdivisions")
    if input_mode not in INPUT_MODES or not np.isfinite(rounding) or rounding < 0:
        raise ValueError("Invalid input mode or log-activity rounding allowance")
    if expectations is None:
        expectations = ["unknown"] * 3
    check_expectations(expectations)
    overrides = {float(t): check_expectations(v) for t, v in (expectations_by_T or {}).items()}
    temperatures = sorted({r[1] for r in rows})
    if not set(overrides).issubset(temperatures):
        raise ValueError("Expected miscibility specified at a temperature outside the input table")
    model = model_from_dict(config)
    if len(model.components) != 3:
        raise ValueError("Provide ternary parameters")
    points = []
    surfaces = {}
    topology = []
    if "pressure_kPa" in config and abs(rows[0][2] - config["pressure_kPa"]) > 1e-6:
        raise ValueError("Data pressure differs from model metadata")
    for ident, T, p, xraw, yraw in rows:
        active = np.flatnonzero((xraw + yraw) > 0)
        if len(active) < 2 or min(xraw[active].min(), yraw[active].min()) <= 0:
            raise ValueError(f"Check active components at row {ident}")
        x, y = xraw[active], yraw[active]
        if input_mode == "measured":
            x, y = x / x.sum(), y / y.sum()
        key = T, tuple(active)
        if key not in surfaces:
            surfaces[key] = Surface(model.subset(active), T, resolution)
        surface = surfaces[key]
        row = dict(
            id=ident,
            T_K=T,
            p_kPa=p,
            components=surface.model.components,
            observed_I=x.tolist(),
            observed_II=y.tolist(),
            feed=((x + y) / 2).tolist(),
            input_mode=input_mode,
        )
        points.append(row)
        try:
            if input_mode == "calculated" and max(abs(x.sum() - 1), abs(y.sum() - 1)) > 1.0e-12:
                raise NumericalFailure(
                    "Supplied calculated endpoints must sum to one. Supply more digits for the direct check."
                )
            assess_pair(surface, row, x, y, input_mode, rounding)
        except (ValueError, NumericalFailure, np.linalg.LinAlgError, FloatingPointError) as exc:
            row.update(status="unresolved", reason=str(exc))
    for T in temperatures:
        key = T, (0, 1, 2)
        if key not in surfaces:
            surfaces[key] = Surface(model, T, resolution)
        topology.extend(compare_edges(surfaces[key], overrides.get(T, expectations)))
    return dict(
        model=config,
        resolution=resolution,
        TPD_tolerance_RT=TPD_TOL,
        input_mode=input_mode,
        rounding_allowance=rounding,
        coverage="Supplied rows only. Coverage of the full heterogeneous region is unassessed.",
        root_tolerance=ROOT_TOL,
        edges=topology,
        points=points,
    ), surfaces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Output file prefix")
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default="measured")
    parser.add_argument(
        "--rounding",
        type=float,
        default=0.0,
        help="Rounding allowance in absolute log-activity difference",
    )
    parser.add_argument(
        "--expected", choices=EXPECTATIONS, nargs=3, help="Expected miscibility for 12, 13, 23"
    )
    args = parser.parse_args()
    try:
        config = json.loads(args.model.read_text())
        result, _ = assess_stability(
            args.data,
            config,
            args.resolution,
            input_mode=args.input_mode,
            rounding=args.rounding,
            expectations=args.expected,
            expectations_by_T=config.get("expectations_by_T"),
        )
    except (ValueError, KeyError, OSError, NumericalFailure) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    fields = [
        "id",
        "T_K",
        "p_kPa",
        "components",
        "input_mode",
        "status",
        "Tb",
        "Ta",
        "max_input_mismatch",
        "max_endpoint_shift",
        "min_TPD_RT",
        "min_location",
        "max_log_activity_residual",
        "max_balance_residual",
        "residual_I",
        "residual_II",
        "refinement_failures",
        "reason",
    ]
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["points"])


if __name__ == "__main__":
    main()
