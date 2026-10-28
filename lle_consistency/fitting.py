"""Fit LLE interaction parameters using log-activity equality at measured endpoints."""

from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from .model import model_from_dict
from .numerics import activities


def fit_parameters(rows, config, free):
    """Optimize named (matrix, i, j) entries and diagnose local identifiability."""
    active_rows = []
    for _, T, _, x, y in rows:
        active = np.flatnonzero(x + y > 0)
        x, y = x[active], y[active]
        active_rows.append((T, active, x / x.sum(), y / y.sum()))

    free = tuple(free)
    if not free or len(set(free)) != len(free):
        raise ValueError("Select distinct parameters to fit.")
    base_model = model_from_dict(config)
    n = len(base_model.components)
    for key, i, j in free:
        if (
            key not in ("a", "b", "alpha")
            or key not in config
            or i == j
            or min(i, j) < 0
            or max(i, j) >= n
        ):
            raise ValueError("Invalid free interaction parameter.")
        if key == "alpha" and i > j:
            raise ValueError("Select the symmetric α entry once.")
        temperatures = {T for T, active, *_ in active_rows if i in active and j in active}
        if not temperatures:
            raise ValueError(
                "A free parameter has no tie-line containing both interacting components."
            )
        if len(temperatures) == 1 and key == "a" and ("b", i, j) in free:
            raise ValueError(
                "Fit either a or b for each direction when that pair has only one temperature."
            )

    residual_count = sum(len(active) for _, active, *_ in active_rows)
    if residual_count < len(free):
        raise ValueError("Add tie-lines or fit fewer parameters.")

    scales = np.array([300.0 if key == "b" else 1.0 for key, _, _ in free])
    start = np.array([config[key][i][j] for key, i, j in free]) / scales
    lower = [0 if key == "alpha" else -np.inf for key, _, _ in free]

    def updated(values):
        trial = deepcopy(config)
        for (key, i, j), value in zip(free, values * scales):
            trial[key][i][j] = float(value)
            if key == "alpha":
                trial[key][j][i] = float(value)
        return trial

    def residuals(values):
        model = model_from_dict(updated(values))
        subsets = {}
        result = []
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for T, active, x, y in active_rows:
                indices = tuple(active)
                if indices not in subsets:
                    subsets[indices] = model if len(active) == n else model.subset(active)
                subset = subsets[indices]
                result.extend(activities(subset, T, x) - activities(subset, T, y))
        return np.asarray(result)

    initial = residuals(start)
    if not np.isfinite(initial).all():
        raise ValueError("Starting parameters produce nonfinite activities.")

    def objective(values):
        return np.nan_to_num(residuals(values), nan=1e6, posinf=1e6, neginf=-1e6)

    fit = least_squares(objective, start, bounds=(lower, np.inf), max_nfev=1000)
    final = residuals(fit.x)
    if not fit.success or not np.isfinite(final).all():
        raise ValueError(f"Fit failed. {fit.message}")
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    rank = int(np.sum(singular > max(singular[0] * 1e-6, 1e-10)))
    warnings = []
    if rank < len(free):
        warnings.append(
            "Some free parameters are poorly determined. Try fixing more parameters or adding data."
        )
    if any(fit.active_mask):
        warnings.append("At least one fitted parameter reached a bound.")
    return {
        "config": updated(fit.x),
        "free": [list(key) for key in free],
        "initial_rms": float(np.sqrt(np.mean(initial**2))),
        "final_rms": float(np.sqrt(np.mean(final**2))),
        "max_residual": float(np.max(np.abs(final))),
        "rows": len(rows),
        "rank": rank,
        "warnings": warnings,
    }
