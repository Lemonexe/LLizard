"""Model-free ternary correlations in the conventions of Eqs. 4–6 at
https://pmc.ncbi.nlm.nih.gov/articles/PMC10576737/. See examples/README.md for data sources.
"""

import csv
import math
from io import StringIO
from itertools import permutations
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


def test_saien_table_4_mass_fraction_regressions():
    """Independent scipy.stats.linregress on the printed data after phase closure.

    The published Table 7 coefficients are not reproducible from Table 4.
    Use the original measurement precision, excluding the nonclosing 308.2 K series.
    """
    data = Path(__file__).resolve().parents[1] / "examples" / "water-phenol-des.tsv"
    rows = tie_lines(
        [s.split() for s in data.read_text().splitlines()], 3, "81.5", "", empirical=True
    )
    result = correlate(rows, ["Water", "Phenol", "DES"], basis="mass")
    assert [f.temperature for f in result.fits] == [293.2] * 3 + [298.2] * 3
    assert all(f.n == 8 and f.pressure == 81.5 for f in result.fits)
    expected = [
        (-0.120180309251, 1.117575684851, 0.9999494799471, 0.0003887994608288),
        (2.736219585097, 1.165129560073, 0.999601567844, 0.01108724098277),
        (-2.094838432753, 1.053922617434, 0.9973684652895, 0.0310057176914),
        (-0.1194962597181, 1.11610431691, 0.9999393477579, 0.0004516265218486),
        (2.862959227955, 1.208755264468, 0.9997924577457, 0.008330097850106),
        (-2.121849927898, 1.022025212909, 0.9957984698031, 0.039827981856),
    ]
    np.testing.assert_allclose(
        [(f.intercept, f.slope, f.r_squared, f.rmse) for f in result.fits],
        expected,
        rtol=0,
        atol=1e-12,
    )
    assert [p.row for p in result.fits[3].points if p.warning] == ["12", "13"]


def test_auto_enrichment_ties_independent_of_column_order():
    # The first endpoint previously summed to 0.9999999999999999 in one column order.
    endpoints = np.array(
        [
            [[0.41, 0.24, 0.35], [0.41, 0.05, 0.54]],
            [[0.41, 0.24, 0.35], [0.409999999999999, 0.05, 0.540000000000001]],
            [[0.55, 0.10, 0.35], [0.41, 0.24, 0.35]],
            [[0.55, 0.10, 0.35], [0.41, 0.239999999, 0.350000001]],
        ]
    )
    for order in permutations(range(3)):
        for phases in [endpoints, endpoints[:, ::-1]]:
            rows = [(str(i), 298, 100, a, b) for i, (a, b) in enumerate(phases[:, :, list(order)])]
            result = correlate(rows, [NAMES[i] for i in order], tuple(np.argsort(order)))
            for fit in result.fits:
                assert [p.row for p in fit.points if not p.excluded] == ["3"]


def test_fixed_phase_keeps_ambiguous_and_reversed_rows_with_warning():
    rows = [
        ("tie", 300, 100, [0.41, 0.24, 0.35], [0.41, 0.05, 0.54]),
        ("reversed", 300, 100, [0.02, 0.08, 0.9], [0.8, 0.15, 0.05]),
    ]
    fixed = correlate(rows, NAMES, carrier_phase="I")
    swapped = correlate([(i, t, p, b, a) for i, t, p, a, b in rows], NAMES, carrier_phase="II")
    for f, g in zip(fixed.fits, swapped.fits):
        assert f.n == g.n == 2
        assert f.slope == pytest.approx(g.slope)
        assert all(p.carrier_phase == "I" and "fixed" in p.warning for p in f.points)
        assert all(p.carrier_phase == "II" for p in g.points)
    assert fixed.fits[0].points[1].y == pytest.approx(0.05)
    assert all("Fixed carrier phase I" in text for text in correlation_report(fixed))
    assert check_state({"version": 1})["carrier_phase"] == "auto"
    with pytest.raises(ValueError):
        check_state(dict(defaults(), carrier_phase="III"))
    with pytest.raises(ValueError):
        correlate(rows, NAMES, carrier_phase="III")


def test_fixed_phase_undefined_coordinates():
    rows = [
        ("zero carrier", 298, 100, [0, 0.2, 0.8], [0.9, 0.08, 0.02]),
        ("zero solvent", 298, 100, [0.8, 0.15, 0.05], [0.9, 0.1, 0]),
    ]
    result = correlate(rows, NAMES, carrier_phase="I")
    assert [f.n for f in result.fits] == [1, 0, 0]
    assert result.fits[0].points[1].x == result.fits[0].points[1].y == 0


def test_trace_fractions_survive_othmer_transform():
    rows = [("trace", 298, 100, [1, 1e-17, 2e-17], [3e-17, 1e-17, 1])]
    result = correlate(rows, NAMES)
    point = result.fits[1].points[0]
    assert point.x == pytest.approx(math.log(3e-17))
    assert point.y == pytest.approx(math.log(4e-17))
    assert not point.warning


def test_input_warnings_survive_conversion_role_mapping_and_exclusion():
    rows = [("12", 298, 100, [0, 0.95, 0.0499], [0.1, 0.03, 0.87])]
    result = correlate(rows, NAMES, roles=(1, 0, 2), molar_masses=[18, 58, 92])
    summary, _, points = correlation_report(result)
    assert summary.count("Normalized phase I from input sum 0.9999") == 1
    assert summary.count("One-sided zero for Water in phase I") == 1
    assert "experimental accuracy" in summary
    exported = list(csv.DictReader(StringIO(points), delimiter="\t"))
    assert all("detection limit" in row["Warnings"] for row in exported)
    assert [bool(row["Excluded because"]) for row in exported] == [False, False, True]


def test_hand_basis_change_translates_axes():
    rows = example()
    masses = [18, 58, 92]
    mole = correlate(rows, NAMES).fits[2]
    mass = correlate(rows, NAMES, molar_masses=masses).fits[2]
    assert mole.n == mass.n == 10
    assert mass.slope == pytest.approx(mole.slope)
    assert mass.r_squared == pytest.approx(mole.r_squared)
    assert mass.rmse == pytest.approx(mole.rmse)
    dx, dy = math.log(58 / 92), math.log(58 / 18)
    assert mass.intercept == pytest.approx(mole.intercept + dy - mole.slope * dx)
    for p, q in zip(mole.points, mass.points):
        if not p.excluded:
            assert q.x == pytest.approx(p.x + dx)
            assert q.y == pytest.approx(p.y + dy)
            assert q.residual == pytest.approx(p.residual)


def test_three_observations_warning():
    summary, table, _ = correlation_report(correlate(example()[1:4], NAMES))
    assert "reference equations use mass" in summary
    assert summary.count("Only three observations") == table.count("Only three observations") == 3
