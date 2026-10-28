import numpy as np
import pytest
from scipy.optimize import brentq

from lle_consistency.model import model_from_dict
from lle_consistency.numerics import activities
from lle_consistency.phase_stability import assess_stability_rows
from llizard.results import stability_report


def symmetric_ternary(interaction_with_c):
    c = interaction_with_c
    return dict(
        model_type="NRTL",
        components=["A", "B", "C"],
        tau_convention="a+b/T",
        a=[[0, 3, c], [3, 0, c], [c, c, 0]],
        b=np.zeros((3, 3)).tolist(),
        alpha=np.zeros((3, 3)).tolist(),
    )


@pytest.mark.parametrize(
    "strength, status", [(0, "no_lower_energy_found"), (3, "lower_energy_found")]
)
def test_synthetic_ternary_tangent_plane(strength, status):
    config = symmetric_ternary(strength)
    model = model_from_dict(config)

    def phase(x):
        return np.array([x, 0.95 - x, 0.05])

    def residual(x):
        mu = activities(model, 300, phase(x))
        return mu[0] - mu[1]

    x = phase(brentq(residual, 0.65, 0.95 - 1e-10))
    y = x[[1, 0, 2]]
    result, _ = assess_stability_rows([("1", 300, 100, x, y)], config, resolution=18)
    point = result["points"][0]
    assert point["status"] == status
    summary, table = stability_report(result)
    assert "Ternary tie-lines (1)" in summary
    assert "Minimum TPD/RT" in table
    if strength:
        assert point["min_TPD_RT"] < -2
        split = point["competing_split"]
        assert split["energy_change_RT"] < -0.08
        weights, phases = (
            np.array(split["mole_fractions"]),
            np.array(split["compositions"]),
        )
        assert len(phases) == 3 and np.all(weights > 0)
        np.testing.assert_allclose(weights @ phases, (x + y) / 2, atol=1e-10)


def test_single_phase_model_has_no_distinct_two_liquid_solution():
    config = symmetric_ternary(0)
    config["a"] = np.zeros((3, 3)).tolist()
    x, y = np.array([0.8, 0.1, 0.1]), np.array([0.1, 0.8, 0.1])
    result, _ = assess_stability_rows([("1", 300, 100, x, y)], config, resolution=12)
    assert result["points"][0]["status"] == "unresolved"
