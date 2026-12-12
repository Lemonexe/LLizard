"""Regression cases for the numerical and reporting issues found in the review."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import brentq

from lle_consistency.binary import assess_binary_rows
from lle_consistency.model import R, model_from_dict
from lle_consistency.phase_stability import Surface, assess_stability_rows
from llizard.results import binary_report, stability_report


def nrtl(n=3):
    return dict(
        model_type="NRTL",
        components=list("ABC"[:n]),
        tau_convention="a+b/T",
        a=np.zeros((n, n)),
        b=np.zeros((n, n)),
        alpha=np.zeros((n, n)),
        uncertainty=dict(
            xI_expanded=1e-6, xII_expanded=1e-6, T_expanded=0.05, input_coverage_factor=1
        ),
    )


def binary_row(x, y, T=300.0):
    return str(T), T, 101.325, np.array([x, 1 - x]), np.array([y, 1 - y])


def test_strictly_convex_model_near_critical_point():
    # In the Margules limit g'' >= 4 - 2*1.999999 > 0.
    c = nrtl(2)
    c["b"][0, 1] = c["b"][1, 0] = 299.99985
    r = assess_binary_rows([binary_row(0.5001, 0.4999)], c)
    assert r["verdict"] == "incomplete"
    assert r["kappa_min_integer_scan_2_to_10"] is None


@pytest.mark.parametrize(
    "x,y",
    [
        ([0.5001, 0.4999, 0], [0.4999, 0.5001, 0]),
        ([0.25005, 0.4999, 0.25005], [0.24995, 0.5001, 0.24995]),
    ],
)
@pytest.mark.parametrize("mode", ["measured", "calculated"])
def test_flat_single_phase_interior_and_boundary(x, y, mode):
    c = nrtl()
    c["b"][0, 1] = c["b"][1, 0] = c["b"][1, 2] = c["b"][2, 1] = 299.99985
    r, _ = assess_stability_rows(
        [("1", 300.0, 100.0, np.array(x), np.array(y))], c, input_mode=mode
    )
    assert r["points"][0]["status"] == "unresolved"


def test_resolvable_narrow_gap():
    c = nrtl(2)
    c["b"][0, 1] = c["b"][1, 0] = 300.03
    x = brentq(lambda z: np.log(z / (1 - z)) + 2.0002 * (1 - 2 * z), 0.501, 0.6)
    assert assess_binary_rows([binary_row(x, 1 - x)], c)["verdict"] == "conditionally_accepted"


def test_negative_minimum_between_grid_nodes():
    c = nrtl(2)
    c["alpha"][0, 1] = c["alpha"][1, 0] = 0.34
    c["b"][0, 1], c["b"][1, 0] = 1965.31, 1583.17
    r = assess_binary_rows([binary_row(0.9993834523624059, 0.00295353708401528, 298.15)], c)
    assert r["verdict"] == "model_stability_failed"
    assert r["paper_criteria"]["passed"]
    assert r["points"][0]["min_TPD_RT"] == pytest.approx(-9.95075e-5, abs=1e-9)
    assert r["points"][0]["min_location"][0] == pytest.approx(0.516874, abs=1e-6)


def shifted(d):
    rows = np.loadtxt("examples/synthetic-binary.tsv")
    c = nrtl(2)
    c["alpha"][0, 1] = c["alpha"][1, 0] = 0.3
    c["b"][0, 1], c["b"][1, 0] = 800, 680
    c["uncertainty"].update(xI_expanded=0.001, xII_expanded=0.001)
    return [binary_row(x - d, y, t) for x, y, t in rows], c


@pytest.mark.parametrize("sigma", [0.001, 0.0005])
def test_phase_order(sigma):
    rows, c = shifted(0.0029)
    c["uncertainty"]["xII_expanded"] = sigma
    reverse = [(i, t, p, y, x) for i, t, p, x, y in rows]
    other = deepcopy(c)
    other["uncertainty"].update(xI_expanded=sigma, xII_expanded=0.001)
    r = assess_binary_rows(rows, c)
    swapped = assess_binary_rows(reverse, other)
    assert swapped["phases_swapped"]
    assert r["paper_criteria"] == swapped["paper_criteria"]
    assert r["paper_criteria"]["differential"]["VPN_percent"] == 0
    assert swapped["kappa_min_integer_scan_2_to_10"] == 4
    assert reverse[0][3][0] < 0.1
    assert other["uncertainty"]["xI_expanded"] == sigma
    with pytest.raises(ValueError, match="order"):
        assess_binary_rows(rows[:1] + reverse[1:], c)


def test_relaxed_kappa_never_overrides_reference():
    rows, c = shifted(0.004)
    r = assess_binary_rows(rows, c, 5)
    assert r["verdict"] == "rejected_data_model_pair"
    assert r["kappa_min_integer_scan_2_to_10"] == 5
    assert r["sensitivity"]["passed"]
    summary, _ = binary_report(r)
    assert "unsuitable" in summary.lower() and "κ = 3" in summary


def test_measured_versus_supplied():
    c = nrtl()
    c["a"][0, 1] = c["a"][1, 0] = 3.0
    x = np.array([0.875, 0.075, 0.05])
    rows = [("1", 300.0, 100.0, x, x[[1, 0, 2]])]
    r, _ = assess_stability_rows(rows, c)
    p = r["points"][0]
    assert p["status"] == "no_lower_energy_found"
    assert p["max_input_mismatch"] == pytest.approx(2.343264, abs=1e-6)
    assert p["max_endpoint_shift"] == pytest.approx(0.071704585)
    assert "2.34326" in stability_report(r)[1]
    direct, _ = assess_stability_rows(rows, c, input_mode="calculated")
    bad = direct["points"][0]
    assert bad["status"] == "isoactivity_failed"
    assert bad["Tb"] == "failed" and "min_TPD_RT" not in bad
    a, b = np.array(p["calculated_I"]), np.array(p["calculated_II"])
    direct, _ = assess_stability_rows([("1", 300.0, 100.0, a, b)], c, input_mode="calculated")
    assert direct["points"][0]["status"] == "no_lower_energy_found"
    assert direct["points"][0]["max_endpoint_shift"] == 0


# Marcilla, Reyes-Labarta & Olaya, corrected Tables 2 and 3, FPE 476 (2018) 202.
# https://doi.org/10.1016/j.fluid.2018.05.022 . Pair order 12,13,23. Energies J/mol.
@pytest.mark.parametrize(
    "pairs,counts",
    [
        (
            [(12763.4, 24786.4, 0.4248), (9587.29, -168.807, 0.3458), (24220.8, 11347.3, 0.375)],
            [2, 1, 2],
        ),
        ([(-674.127, 727.532, 0.2), (1050.97, 697.021, 0.2), (13545.2, 4016.58, 0.2)], [0, 0, 1]),
        (
            [(22761.7, 8478.03, 0.44505), (19822.8, 13937.4, 0.42441), (8194.48, 1774.24, 0.49549)],
            [2, 2, 1],
        ),
        (
            [(-166.878, 531.517, 0.73115), (6495.5, 7615.4, 0.10680), (860.391, 492.417, 0.99993)],
            [0, 1, 0],
        ),
    ],
    ids=["2a", "2b", "3a", "3b"],
)
def test_corrected_marcilla_edges(pairs, counts):
    c = nrtl()
    for (i, j), (a, b, d) in zip(combinations(range(3), 2), pairs):
        c["b"][i, j], c["b"][j, i] = a / R, b / R
        c["alpha"][i, j] = c["alpha"][j, i] = d
    surface = Surface(model_from_dict(c), 298.15, 48)
    assert [len(surface.edge_gaps(i, j)) for i, j in surface.edges] == counts


def test_type_b_temperature_overrides_and_rounding():
    c = nrtl()
    c["a"][0, 1] = c["a"][1, 0] = 3.0
    x = np.array([0.9467, 0.0033, 0.05])
    rows = [(str(t), t, 100.0, x, x[[1, 0, 2]]) for t in (298.0, 310.0)]
    result, _ = assess_stability_rows(
        rows,
        c,
        24,
        input_mode="calculated",
        rounding=0.002,
        expectations=["partial", "unknown", "miscible"],
        expectations_by_T={"310": ["miscible", "miscible", "partial"]},
    )
    assert [edge["B"] for edge in result["edges"]] == [
        "matched",
        "unknown",
        "matched",
        "failed",
        "matched",
        "failed",
    ]
    for p in result["points"]:
        assert p["status"] == "unresolved"
        assert "rounding" in p["reason"]
        assert "min_TPD_RT" not in p


def test_direct_ta_failure():
    c = nrtl()
    c["a"] = 3 * (1 - np.eye(3))
    u = brentq(lambda z: np.log(z / (0.95 - z)) + 6 * (0.95 - 2 * z), 0.6, 0.95 - 1e-8)
    x = np.array([u, 0.95 - u, 0.05])
    r, _ = assess_stability_rows([("1", 300.0, 100.0, x, x[[1, 0, 2]])], c, input_mode="calculated")
    p = r["points"][0]
    assert p["status"] == "lower_energy_found"
    assert p["Ta"] == "failed" and p["Tb"] == "passed"
    assert p["max_endpoint_shift"] == 0
    assert p["competing_split"]["support_search"] == "no_lower_energy_found"


@pytest.mark.parametrize(
    "kmin,meaning",
    [
        (2, "high quality"),
        (3, "sufficient"),
        (4, "precision"),
        (5, "unsuitable"),
        (None, "through"),
    ],
)
def test_quality_interpretation(kmin, meaning):
    from lle_consistency.binary import quality_message

    verdict = "conditionally_accepted" if kmin in (2, 3) else "rejected_data_model_pair"
    assert meaning in quality_message(kmin, verdict).lower()


def test_session_compatibility_and_stability_settings():
    from llizard.data import check_state, defaults

    old = check_state({"version": 1})
    assert old["endpoint_mode"] == "measured" and old["expected"] == ["unknown"] * 3
    new = dict(
        defaults(),
        endpoint_mode="calculated",
        rounding="0.002",
        expected_by_T={"300.0": ["unknown", "partial", "miscible"]},
    )
    assert check_state(new) == new
    with pytest.raises(ValueError):
        check_state(dict(new, expected_by_T={"bad": []}))


def test_refinement_failure_is_unresolved(monkeypatch):
    from types import SimpleNamespace

    import lle_consistency.phase_stability as stability

    c = nrtl()
    c["a"][0, 1] = c["a"][1, 0] = 3.0
    x = np.array([0.875, 0.075, 0.05])
    monkeypatch.setattr(stability, "minimize", lambda *a, **kw: SimpleNamespace(success=False))
    result, _ = assess_stability_rows([("1", 300.0, 100.0, x, x[[1, 0, 2]])], c)
    assert result["points"][0]["status"] == "unresolved"
    assert result["points"][0]["refinement_failures"] > 0


def test_no_direct_projection_on_rounded_closure():
    c = nrtl()
    x = np.array([0.88, 0.0701, 0.05])
    r, _ = assess_stability_rows([("1", 300.0, 100.0, x, x[[1, 0, 2]])], c, input_mode="calculated")
    p = r["points"][0]
    assert p["status"] == "unresolved"
    np.testing.assert_array_equal(p["observed_I"], x)
    assert "calculated_I" not in p


def test_missing_and_beyond_scan_distinguished():
    rows, c = shifted(0.012)
    result = assess_binary_rows(rows[:1], c)
    assert result["verdict"] == "rejected_data_model_pair"
    assert result["kappa_min_integer_scan_2_to_10"] is None
    assert "through κ = 10" in binary_report(result)[0]
    c["b"][:] = 0
    result = assess_binary_rows(rows[:1], c)
    assert result["verdict"] == "incomplete"
    assert "unavailable" in binary_report(result)[0]


def test_tiny_solubility_contacts():
    c = nrtl()
    c["a"][0, 1] = c["a"][1, 0] = 8.0
    surface = Surface(model_from_dict(c), 300.0, 12)
    ((lo, hi),) = surface.edge_gaps(0, 1)
    exact = brentq(lambda z: np.log(z / (1 - z)) + 16 * (1 - 2 * z), 1e-10, 0.1, xtol=1.0e-16)
    assert lo == pytest.approx(exact, rel=1e-6)
    assert 1 - hi == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize(
    "third,expected", [(0, "no_lower_energy_found"), (-2, "lower_energy_found")]
)
def test_direct_uniquac(third, expected):
    # Independent symmetric UNIQUAC controls at fixed x3=.05 from scalar g/RT.
    c = dict(
        model_type="UNIQUAC",
        components=list("ABC"),
        tau_convention="exp(a+b/T)",
        q=[3.0, 3.0, 3.0],
        r=[3.0, 3.0, 3.0],
        b=np.zeros((3, 3)),
        a=np.array([[0, -2, third], [-2, 0, third], [third, third, 0.0]]),
    )

    def energy(z):
        w = np.array([z, 0.95 - z, 0.05])
        return w @ np.log(w) - 3 * w @ np.log(w @ np.exp(c["a"]))

    u = brentq(lambda z: energy(z + 1e-22j).imag / 1e-22, 0.475001, 0.95 - 1e-13, xtol=1e-14)
    x = np.array([u, 0.95 - u, 0.05])
    r, _ = assess_stability_rows([("1", 300.0, 100.0, x, x[[1, 0, 2]])], c, input_mode="calculated")
    assert r["points"][0]["status"] == expected
    summary, table = stability_report(r)
    assert "B unknown" in summary
    assert len({len(line.split("\t")) for line in table.splitlines()}) == 1
