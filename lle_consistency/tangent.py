"""Numerical checks shared by the Fernández and Marcilla workflows.

Energies are dimensionless (per RT). No finite search certifies global stability.
"""

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import expit, logit

TPD_TOL = 1e-8
ROOT_TOL = 1e-9


class NumericalFailure(RuntimeError):
    pass


def activities(model, T, x):
    return np.log(x) + model.ln_gamma(T, x)


def activity_jacobian(model, T, x):
    """Independent coordinates with the final fraction set by closure."""
    ideal = np.vstack([np.diag(1 / x[:-1]), -np.ones(len(x) - 1) / x[-1]])
    return ideal + model.dln_dx(T, x)


def contact_check(model, T, a, b):
    """Exclude unresolved points on/near the trivial a=b isoactivity branch.

    The minimum-norm Newton step estimates how far the endpoints are from
    isoactivity. A real pair of separated contacts on a nonlinear section
    must have decreasing slope somewhere between them (Rolle's theorem).
    This is distinct from requiring the candidate to be globally stable.
    """
    separation = float(np.linalg.norm(a - b))
    if not np.isfinite(separation) or separation < 1e-8 or min(a.min(), b.min()) <= 0:
        raise NumericalFailure("Cannot resolve two distinct liquid compositions")
    delta = activities(model, T, a) - activities(model, T, b)
    jac = np.column_stack([activity_jacobian(model, T, a), -activity_jacobian(model, T, b)])
    if not np.isfinite(jac).all() or not np.isfinite(delta).all():
        raise NumericalFailure("Nonfinite contact derivatives or activities")
    # Normalize rows so that trace-component derivatives do not dominate the SVD.
    scale = np.linalg.norm(jac, axis=1)
    if np.any(scale == 0):
        raise NumericalFailure("Singular activity derivatives")
    step, _, rank, s = np.linalg.lstsq(jac / scale[:, None], -delta / scale, rcond=None)
    correction = float(np.linalg.norm(step))
    mismatch = float(max(abs(delta)))
    if rank < len(a) or correction > separation * 1e-3 or mismatch > 1e-7 * separation:
        raise NumericalFailure(
            "Ill-conditioned or unresolved isoactivity contacts near a single-phase root"
        )
    direction = (b - a) / separation

    def curvature(t):
        # d²(g/RT)/ds² per unit distance along the tie-line
        w = (1 - t) * a + t * b
        return float(direction @ activity_jacobian(model, T, w) @ direction[:-1])

    middle = (a + b) / 2
    g = np.array([model.mixing_g(T, w) for w in (a, b, middle)])
    gap = float(g[2] - 0.5 * (g[0] + g[1]))
    floor = 256 * np.finfo(float).eps * max(1.0, max(abs(g)))
    # A resolved positive midpoint excess already establishes nonconvexity.
    # Otherwise sample the actual curvature, including unsupported tie-lines.
    if gap <= floor or separation < 0.05:
        curvatures = np.array([curvature(t) for t in np.linspace(0, 1, 17)])
        if not np.isfinite(curvatures).all() or min(curvatures) >= 0:
            raise NumericalFailure("No resolved nonconvex section between candidate contacts")
        if abs(gap) <= floor:
            excursions = [
                model.mixing_g(T, (1 - t) * a + t * b) - (1 - t) * g[0] - t * g[1]
                for t in (0.125, 0.25, 0.375, 0.625, 0.75, 0.875)
            ]
            if max(abs(np.asarray(excursions))) <= floor:
                raise NumericalFailure("Contact energy separation is below numerical precision")
    return dict(
        separation=separation,
        scaled_mismatch=mismatch / separation,
        endpoint_correction=correction,
        condition=float(s[0] / s[-1]),
        midpoint_excess_RT=gap,
    )


def edge_mesh(resolution):
    trace = np.geomspace(1e-12, 0.05, 60)
    return np.unique(np.r_[np.linspace(0, 1, 16 * resolution + 1), trace, 1 - trace])


def _sample_edge(model, T, i, j, u):
    w = np.zeros((len(u), len(model.components)))
    w[:, i], w[:, j] = u, 1 - u
    g = np.array([model.mixing_g(T, v) for v in w])
    if not np.isfinite(g).all():
        raise NumericalFailure(f"Nonfinite mixing energy on an edge at {T:g} K")
    return w, g


def edge_curve(model, T, i, j, u):
    """Concentrate extra samples around inflections and curvature minima.

    A shallow nonconvex pocket may fit between two uniform samples. Use
    divided differences on the nonuniform grid to choose refinement sites.
    """
    w, g = _sample_edge(model, T, i, j, u)
    slopes = np.diff(g) / np.diff(u)
    curvature = 2 * np.diff(slopes) / (u[2:] - u[:-2])
    transitions = np.flatnonzero(np.diff(np.signbit(curvature))) + 1
    minima = np.flatnonzero(
        (curvature[1:-1] <= curvature[:-2]) & (curvature[1:-1] < curvature[2:])
    ) + 2
    sites = np.union1d(transitions, minima)
    if not len(sites):
        return w, g
    extra = np.linspace(u[sites - 1], u[sites + 1], 17).ravel()
    extra = np.setdiff1d(extra, u)
    new_w, new_g = _sample_edge(model, T, i, j, extra)
    order = np.argsort(np.r_[u, extra])
    return np.vstack([w, new_w])[order], np.r_[g, new_g][order]


def edge_minimum(model, T, i, j, points, g, mu):
    """Check all sampled wells and the pure limits, then refine each bracket."""
    values = g - points @ mu
    if not np.isfinite(values).all():
        raise NumericalFailure("Nonfinite tangent distances")
    k = int(np.argmin(values))
    best = (float(values[k]), points[k])

    def at(t):
        w = np.zeros(len(mu))
        w[i], w[j] = t, 1 - t
        return w

    wells = np.flatnonzero((values[1:-1] < values[:-2]) & (values[1:-1] <= values[2:])) + 1
    failures = 0
    for k in wells:
        lo, hi = points[k - 1, i], points[k + 1, i]

        # Center the variable to retain precision next to either pure limit.
        def objective(z):
            w = at(lo + z * (hi - lo))
            return float(model.mixing_g(T, w) - w @ mu)

        fit = minimize_scalar(objective, bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
        if not fit.success or not np.isfinite(fit.fun):
            failures += 1
        elif fit.fun < best[0]:
            best = (float(fit.fun), at(lo + fit.x * (hi - lo)))
    return best, failures


def binary_minimum(model, T, a, b, resolution=24):
    """Refine the supporting-line search and cross-check a negative witness."""
    if resolution < 4:
        raise ValueError("Use at least four initial subdivisions")
    mu = activities(model, T, a)
    contacts = [(float(model.mixing_g(T, w) - w @ mu), w) for w in (a, b)]
    candidates = list(contacts)
    minima = []
    failures = 0
    for n in (resolution, 2 * resolution):
        points, g = edge_curve(model, T, 0, 1, edge_mesh(n))
        best, failed = edge_minimum(model, T, 0, 1, points, g, mu)
        failures += failed
        candidates.append(best)
        minima.append(min(contacts + [best], key=lambda item: item[0])[0])
    value, w = min(candidates, key=lambda item: item[0])
    if value < -TPD_TOL:
        frac = (w[0] - b[0]) / (a[0] - b[0])
        chord = frac * model.mixing_g(T, a) + (1 - frac) * model.mixing_g(T, b)
        if model.mixing_g(T, w) - chord >= -TPD_TOL:
            raise NumericalFailure("Tangent and chord disagree on a possible instability")
    elif failures or abs(minima[0] - minima[1]) > TPD_TOL / 2:
        raise NumericalFailure("Binary tangent minimum did not converge")
    return dict(
        min_TPD_RT=value,
        min_location=w.tolist(),
        refinement_failures=failures,
        refinement_change_RT=abs(minima[0] - minima[1]),
    )


def gaps(u, g):
    """Skipped intervals on the lower convex envelope of the sampled edge."""
    hull = []
    for k in range(len(u)):
        while len(hull) >= 2:
            i, j = hull[-2:]
            if (g[j] - g[i]) * (u[k] - u[j]) < (g[k] - g[j]) * (u[j] - u[i]):
                break
            hull.pop()
        hull.append(k)
    output = []
    for i, j in zip(hull, hull[1:]):
        if j > i + 1:
            chord = np.interp(u[i : j + 1], u[[i, j]], g[[i, j]])
            # Detect shallow gaps above the roundoff floor, independently of
            # the tolerance for rejecting an already estimated tangent.
            if max(g[i : j + 1] - chord) > 256 * np.finfo(float).eps * max(1, abs(g[i]), abs(g[j])):
                output.append([float(u[i]), float(u[j])])
    return output


def refine_gaps(model, T, i, j, points, g):
    """Locate nontrivial common tangents seeded by the lower hull."""
    binary = model.subset(np.array([i, j]))
    result = []
    for lo, hi in gaps(points[:, i], g):
        mid = (lo + hi) / 2

        def endpoints(v):
            return np.column_stack((expit(v), expit(-v)))

        def residual(v):
            a, b = endpoints(v)
            return activities(binary, T, a) - activities(binary, T, b)

        start = logit(np.clip([lo, hi], 1e-15, 1 - 1e-15))
        fit = least_squares(
            residual,
            start,
            bounds=([-50, logit(mid)], [logit(mid), 50]),
            gtol=1e-14,
            ftol=1e-14,
            xtol=1e-14,
        )
        a, b = endpoints(fit.x)
        if not fit.success or max(abs(fit.fun)) > ROOT_TOL or b[0] - a[0] < (hi - lo) / 2:
            raise NumericalFailure("Could not refine a sampled miscibility gap")
        contact_check(binary, T, a, b)
        (minimum, _), failed = edge_minimum(
            binary, T, 0, 1, points[:, [i, j]], g, activities(binary, T, a)
        )
        if failed or minimum < -TPD_TOL:
            raise NumericalFailure("Could not verify the binary supporting tangent")
        result.append([float(a[0]), float(b[0])])
    return result
