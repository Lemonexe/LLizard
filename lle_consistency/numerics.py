"""Damped Newton solver and equilibrium derivatives."""

import numpy as np

from .model import jacobian
from .tangent import NumericalFailure, activities, binary_minimum, contact_check


def solve(fun, initial, max_iter=100, tolerance=2e-9):
    v = np.asarray(initial, float)
    for _ in range(max_iter):
        f = np.asarray(fun(v), float)
        if not np.isfinite(f).all():
            break
        if np.max(np.abs(f)) < tolerance:
            return v
        J = jacobian(fun, v)
        step = np.linalg.lstsq(J, -f, rcond=1e-12)[0]
        length = np.linalg.norm(step)
        if length > 5:
            step *= 5 / length
        improved = False
        for scale in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
            trial = v + scale * step
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                ft = fun(trial)
            if np.isfinite(ft).all() and np.linalg.norm(ft) < np.linalg.norm(f):
                v = trial
                improved = True
                break
        if not improved:
            break
    raise NumericalFailure("Newton solve failed to reach isoactivity tolerance")


def fractions(z):
    # Smooth normalization; clipping would destroy complex-step derivatives.
    shift = max(0, float(np.max(np.real(z))))
    v = np.exp(np.r_[z, 0] - shift)
    return v / v.sum()


def logits(x):
    return np.log(np.asarray(x)[:-1] / x[-1])


def equilibrium(model, T, x, y, anchor=0):
    n = len(x)

    def unpack(v):
        return fractions(v[: n - 1]), fractions(v[n - 1 :])

    def fun(v):
        a, b = unpack(v)
        f = activities(model, T, a) - activities(model, T, b)
        return np.r_[f, 10 * (a[anchor] - x[anchor])] if n == 3 else f

    v = solve(fun, np.r_[logits(x), logits(y)])
    a, b = unpack(v)
    # A nearly coincident initial guess can pass the raw tolerance. Polish
    # the normalized equations before checking if two contacts are resolved.
    if np.linalg.norm(a - b) < 0.05:

        def scaled(z):
            left, right = unpack(z)
            d = left - right
            # Analytic extension for complex-step Jacobians.
            return fun(z) / np.sqrt(d @ d + 1e-30)

        v = solve(scaled, v, tolerance=1e-11)
        a, b = unpack(v)
    contact_check(model, T, a, b)
    if (a - b) @ (x - y) < 0:
        a, b = b, a
    return a, b


def temperature_at_composition(model, T, x, y, T_bounds):
    n = len(x)

    def unpack(v):
        return fractions(v[: n - 1]), v[-1] * 300

    def fun(v):
        b, t = unpack(v)
        return activities(model, t, x) - activities(model, t, b)

    v = solve(fun, np.r_[logits(y), T / 300])
    b, t = unpack(v)
    if not T_bounds[0] <= t <= T_bounds[1] or np.linalg.norm(x - b) < 1e-5:
        raise NumericalFailure("Temperature prediction outside bounds or trivial root")
    return float(t), b


def temperature_gradient(model, T, x, y):
    """Implicit coexistence derivative dT/dx^I from isoactivity.

    F=ln(a^I)-ln(a^II); solve F_y dy + F_T dT = -F_x dx.
    This supplies the slope in paper Eq. 13 (and the ternary extension).
    """
    n = len(x)

    def f(v):
        yy = np.r_[v[: n - 1], 1 - np.sum(v[: n - 1])]
        return activities(model, v[-1], x) - activities(model, v[-1], yy)

    M = jacobian(f, np.r_[y[:-1], T])
    if np.linalg.cond(M) > 1e12:
        raise NumericalFailure("Singular coexistence slope (critical/turning region)")
    Fx = jacobian(lambda u: activities(model, T, np.r_[u, 1 - np.sum(u)]), x[:-1])
    return -np.linalg.solve(M, Fx)[-1]


def zeta(model, T, x, y):
    grad = temperature_gradient(model, T, x, y)
    B = model.he(T, y) / (8.31446261815324 * T * T) + y @ model.dln_dT(T, x)
    return model.dln_dx(T, x).T @ y + B * grad


def stability_screen(model, T, x, y, resolution=24):
    """Finite simplex TPD screen; negative certifies instability, positive is not proof."""
    mu = activities(model, T, x)
    n = len(x)
    if n == 2:
        return binary_minimum(model, T, x, y, resolution)["min_TPD_RT"]
    else:
        grid = [
            np.array([i, j, resolution - i - j]) / resolution
            for i in range(resolution + 1)
            for j in range(resolution + 1 - i)
        ]
    return min(float(model.mixing_g(T, w) - w @ mu) for w in grid + [x, y])
