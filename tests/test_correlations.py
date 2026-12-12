"""Model-free ternary correlations in the conventions of Eqs. 4–6 at
https://pmc.ncbi.nlm.nih.gov/articles/PMC10576737/. Fixtures are synthetic
except for the existing LLE_plotter example documented in examples/README.md.
"""

import csv
import math
from io import StringIO
from pathlib import Path
from statistics import linear_regression

import numpy as np
import pytest

from lle_consistency.correlations import correlate
from llizard.data import InputError, check_state, defaults, tie_lines
from llizard.results import correlation_report

NAMES = ["Water", "Acetone", "Toluene"]


def example():
    data = Path(__file__).resolve().parents[1] / "examples" / "water-acetone-toluene.tsv"
    cells = [s.split() + [""] for s in data.read_text().splitlines()[2:13]]
    return tie_lines(cells, 3, "101.325", "298.15", empirical=True)


def test_directions_and_ols():
    rows = [
        ("a", 300, 100, [0.8, 0.15, 0.05], [0.02, 0.08, 0.9]),
        ("b", 300, 100, [0.7, 0.2, 0.1], [0.08, 0.12, 0.8]),
        ("c", 300, 100, [0.65, 0.23, 0.12], [0.1, 0.21, 0.69]),
        ("d", 300, 100, [0.62, 0.26, 0.12], [0.14, 0.28, 0.58]),
    ]
    result = correlate(rows, NAMES, basis="mass")
    assert [fit.equation for fit in result.fits] == ["Bachman", "Othmer–Tobias", "Hand"]
    for i, fit in enumerate(result.fits):
        pairs = []
        for _, _, _, (u, s, _), (_, t, v) in rows:
            pairs.append(
                [
                    (v / u, v),
                    (math.log((1 - u) / u), math.log((1 - v) / v)),
                    (math.log(t / v), math.log(s / u)),
                ][i]
            )
        x, y = map(np.asarray, zip(*pairs))
        slope, intercept = linear_regression(x, y)
        errors = y - (intercept + slope * x)
        assert fit.slope == pytest.approx(slope)
        assert fit.intercept == pytest.approx(intercept)
        assert fit.r_squared == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
        assert fit.rmse == pytest.approx(math.sqrt(sum(errors**2) / len(y)))
        np.testing.assert_allclose([(p.x, p.y) for p in fit.points], pairs)
        np.testing.assert_allclose([p.residual for p in fit.points], errors)
        np.testing.assert_allclose([p.fitted for p in fit.points], y - errors)


def test_conditions_roles_and_phase_permutation():
    rows = example()
    expected = correlate(rows, NAMES)
    permuted = [(index, t, p, b[[2, 0, 1]], a[[2, 0, 1]]) for index, t, p, a, b in rows]
    mixed = permuted + [(index, 310, p, a, b) for index, t, p, a, b in permuted[:3]]
    result = correlate(mixed, ["Toluene", "Water", "Acetone"], roles=(1, 2, 0))
    assert [f.n for f in result.fits] == [11, 11, 10, 3, 3, 2]
    for fit, original in zip(result.fits, expected.fits):
        assert fit.temperature == 298.15
        assert fit.slope == pytest.approx(original.slope)
        assert fit.intercept == pytest.approx(original.intercept)
        assert fit.r_squared == pytest.approx(original.r_squared)
        assert fit.points[1].carrier_phase == "I"
    assert result.fits[-1].temperature == 310
    assert "two distinct" in result.fits[-1].note


def test_conversion_before_role_mapping_and_no_mutation():
    rows = example()
    original = np.array([r[3:] for r in rows])
    masses = np.array([18.0, 58.0, 92.0])
    weights = original * masses
    weights /= weights.sum(axis=2, keepdims=True)
    converted = correlate(rows, NAMES, (2, 1, 0), molar_masses=masses)
    direct = correlate(
        [(*r[:3], *w) for r, w in zip(rows, weights)], NAMES, (2, 1, 0), basis="mass"
    )
    assert "mass" in converted.basis
    np.testing.assert_array_equal(original, [r[3:] for r in rows])
    for a, b in zip(converted.fits, direct.fits):
        assert a.intercept == pytest.approx(b.intercept)
        assert a.slope == pytest.approx(b.slope)
        assert a.rmse == pytest.approx(b.rmse)


def test_zero_and_ambiguous_endpoints():
    cells = [
        ["95", "0", "5", "3", "10", "87", ""],
        ["100", "0", "0", "2", "0", "98", ""],
        ["50", "15", "35", "40", "40", "20", ""],
    ]
    with pytest.raises(InputError, match="one-sided"):
        tie_lines(cells, 3, "100", "298", True)
    rows = tie_lines(cells, 3, "100", "298", True, empirical=True)
    result = correlate(rows, NAMES, basis="mass")
    bachman, othmer, hand = result.fits
    assert [f.n for f in result.fits] == [2, 1, 0]
    assert hand.points[0].excluded and othmer.points[1].excluded
    assert all(f.points[2].excluded for f in result.fits)
    assert hand.slope is None and othmer.slope is None
    assert bachman.points[0].y == pytest.approx(0.87)


def test_constant_coordinates_and_reports():
    rows = [
        (str(i), 298, 100, [u, 1 - u - 0.05, 0.05], [0.1, 0.2, 0.7])
        for i, u in enumerate([0.85, 0.75, 0.65])
    ]
    result = correlate(rows, NAMES)
    assert result.fits[0].slope == 0
    assert result.fits[0].r_squared is None
    assert result.fits[-1].slope is None
    assert "variation" in result.fits[-1].note
    summary, coefficients, points = correlation_report(correlate(example(), NAMES))
    assert "10/11" in summary and "mole" in summary
    metrics = list(csv.DictReader(StringIO(coefficients), delimiter="\t"))
    data = list(csv.DictReader(StringIO(points), delimiter="\t"))
    assert len(metrics) == 3 and len(data) == 33
    assert metrics[2]["Used"] == "10"
    assert [r["Row"] for r in data if r["Excluded because"]] == ["1"]
    assert all(None not in row and None not in row.values() for row in metrics + data)


def test_session_and_invalid_settings():
    old = check_state({"version": 1})
    assert old["correlation_roles"] == [0, 1, 2] and not old["mass_input"]
    new = dict(
        defaults(),
        n=3,
        parameters=[["0"] * 5] * 3,
        convert_to_mass=True,
        molar_masses=["18", "58", "92"],
        correlation_roles=[2, 1, 0],
    )
    assert check_state(new) == new
    with pytest.raises(ValueError):
        check_state(dict(new, correlation_roles=[0, 0, 1]))
    for bad in ([0, 1, 1], [1, 1], [1, np.nan, 1]):
        with pytest.raises(ValueError):
            correlate(example(), NAMES, molar_masses=bad)
    with pytest.raises(ValueError):
        correlate(example(), NAMES, basis="mass", molar_masses=[1, 1, 1])
    with pytest.raises(ValueError):
        correlate(example(), NAMES, roles=[2, 2, 0])
