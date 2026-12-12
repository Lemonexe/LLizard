"""Empirical ternary tie-line correlations, independent of the activity model.

Directions and natural logarithms follow Eqs. 4–6 of
https://pmc.ncbi.nlm.nih.gov/articles/PMC10576737/ (mass fractions).
The same transformations on mole fractions are an explicit alternative basis.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import log, log1p

import numpy as np


@dataclass
class Point:
    row: str
    carrier_phase: str
    x: float | None = None
    y: float | None = None
    fitted: float | None = None
    residual: float | None = None
    excluded: str = ""


@dataclass
class Fit:
    temperature: float
    pressure: float
    equation: str
    points: list[Point]
    intercept: float | None = None
    slope: float | None = None
    r_squared: float | None = None
    rmse: float | None = None
    note: str = ""

    @property
    def n(self):
        return sum(not point.excluded for point in self.points)


@dataclass
class Correlations:
    carrier: str
    solute: str
    solvent: str
    basis: str
    fits: list[Fit]
    molar_masses: tuple[float, ...] | None = None


def _regress(fit):
    """OLS with an intercept in transformed coordinates. Keep omitted rows."""
    used = [point for point in fit.points if not point.excluded]
    if len(used) < 2:
        fit.note = "Need at least two usable rows."
        return
    x = np.array([point.x for point in used])
    y = np.array([point.y for point in used])
    dx = x - x.mean()
    dy = y - y.mean()
    eps = 32 * np.finfo(float).eps
    # Log ratios close to one can fluctuate around zero at machine precision.
    x_tol = eps * max(1.0, max(abs(x)))
    if np.ptp(x) <= x_tol:
        fit.note = "No resolvable variation in X."
        return
    constant = np.ptp(y) <= eps * max(1.0, max(abs(y)))
    # Scale centered coordinates before taking dot products.
    xs = dx / max(abs(dx))
    fit.slope = 0.0 if constant else float((xs @ dy) / (xs @ xs) / max(abs(dx)))
    fit.intercept = float(y.mean() - fit.slope * x.mean())
    predicted = y.mean() + fit.slope * dx
    errors = y - predicted
    fit.rmse = float(np.sqrt(np.mean(errors**2)))
    if constant:
        fit.note = "Constant Y. R² is undefined."
    else:
        fit.r_squared = float(np.clip(1 - errors @ errors / (dy @ dy), 0, 1))
    if np.count_nonzero(np.diff(np.sort(x)) > x_tol) == 1:
        fit.note += " Only two distinct X values. Linearity cannot be assessed."
        fit.note = fit.note.strip()
    for point, yhat, residual in zip(used, predicted, errors):
        point.fitted = float(yhat)
        point.residual = float(residual)


def _coordinates(ident, first, second):
    """Assign phases by relative enrichment, without changing the input table."""
    a, b, phase = first, second, "I"
    if a[0] < b[0]:
        a, b, phase = b, a, "II"
    if a[0] <= b[0] or b[2] <= a[2]:
        return [
            Point(ident, "", excluded="Carrier and solvent must enrich opposite phases.")
            for _ in range(3)
        ]

    u, v = float(a[0]), float(b[2])
    bachman = Point(ident, phase, v / u, v)
    if not np.isfinite(bachman.x):
        bachman = Point(ident, phase, excluded="Carrier fraction too small for a finite ratio.")
    if u >= 1 or v >= 1:
        othmer = Point(ident, phase, excluded="Pure endpoint gives a zero logarithm argument.")
    else:
        othmer = Point(ident, phase, log1p(-u) - log(u), log1p(-v) - log(v))
    if a[1] == 0 or b[1] == 0:
        hand = Point(ident, phase, excluded="Zero solute in one or both phases.")
    else:
        hand = Point(ident, phase, log(b[1]) - log(v), log(a[1]) - log(u))
    return bachman, othmer, hand


def correlate(rows, components, roles=(0, 1, 2), *, basis="mole", molar_masses=None):
    """Fit validated ternary rows separately for each temperature and pressure.

    roles gives zero-based carrier, solute and solvent column indices. Optional
    molar masses in original column order convert mole input to mass fractions.
    """
    if len(components) != 3 or len(set(components)) != 3 or not all(components):
        raise ValueError("Enter three distinct component names.")
    if sorted(roles) != [0, 1, 2]:
        raise ValueError("Assign each component exactly one role.")
    if basis not in ("mass", "mole"):
        raise ValueError("Choose mass or mole fractions.")
    if molar_masses is not None:
        if basis != "mole":
            raise ValueError("Molar masses apply only to mole input.")
        masses = np.asarray(molar_masses, float)
        if masses.shape != (3,) or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("Supply three positive molar masses.")
        basis = "mass"

    def fractions(values):
        w = np.asarray(values, float)
        if (
            w.shape != (3,)
            or not np.isfinite(w).all()
            or np.any(w < 0)
            or np.any(w > 1)
            or abs(w.sum() - 1) > 2e-4 + 1e-12
        ):
            raise ValueError("Each ternary phase must contain three fractions summing to one.")
        if molar_masses is not None:
            w = w * (masses / masses.max())
            if w.sum() == 0:
                raise ValueError("Check the range of the molar masses.")
        return (w / w.sum())[list(roles)]

    groups = defaultdict(list)
    for ident, t, p, first, second in rows:
        groups[t, p].append(_coordinates(ident, fractions(first), fractions(second)))
    if not groups:
        raise ValueError("Paste at least one ternary tie-line.")
    fits = []
    for (t, p), points in sorted(groups.items()):
        for i, name in enumerate(("Bachman", "Othmer–Tobias", "Hand")):
            fit = Fit(t, p, name, [line[i] for line in points])
            _regress(fit)
            fits.append(fit)
    role_masses = tuple(float(masses[i]) for i in roles) if molar_masses is not None else None
    return Correlations(*(components[i] for i in roles), basis, fits, role_masses)
