from copy import deepcopy

import numpy as np
import pytest

from lle_consistency.fitting import fit_parameters
from lle_consistency.model import model_from_dict
from lle_consistency.numerics import equilibrium
from lle_consistency.phase_stability import assess_stability_rows

FREE_B = [("b", 0, 1), ("b", 1, 0)]


def test_fitting_recovers_both_directed_parameters(binary_system):
    rows, config = binary_system
    initial = deepcopy(config)
    initial["b"] = (np.array(config["b"]) * 0.9).tolist()
    fit = fit_parameters(rows, initial, FREE_B)
    np.testing.assert_allclose(fit["config"]["b"], config["b"], atol=1e-5)
    assert fit["final_rms"] < 1e-8 < fit["initial_rms"]
    assert fit["rank"] == 2
    assert fit["config"]["a"] == initial["a"]
    assert initial["b"] != config["b"]


def test_isothermal_fit_rejects_redundant_coefficients(binary_system):
    rows, config = binary_system
    with pytest.raises(ValueError, match="only one temperature"):
        fit_parameters(rows[:1], config, [("a", 0, 1), ("b", 0, 1)])


def test_single_free_parameter_leaves_other_parameters_fixed(binary_system):
    rows, config = binary_system
    initial = deepcopy(config)
    initial["b"][0][1] *= 0.9
    fit = fit_parameters(rows, initial, [("b", 0, 1)])
    assert fit["config"]["b"][0][1] == pytest.approx(config["b"][0][1])
    assert fit["config"]["b"][1][0] == config["b"][1][0]


def test_ternary_fitting_and_stability(binary_system):
    _, binary = binary_system
    _, b12 = binary["b"][0]
    b21, _ = binary["b"][1]
    b = [[0, b12, 30], [b21, 0, 50], [25, 70, 0]]
    config = dict(binary, components=["A", "B", "C"], a=np.zeros((3, 3)).tolist(), b=b)
    if "alpha" in config:
        config["alpha"] = [[0, 0.3, 0.3], [0.3, 0, 0.3], [0.3, 0.3, 0]]
    else:
        config["r"] = [*config["r"], 1.8]
        config["q"] = [*config["q"], 1.6]
    model = model_from_dict(config)
    rows = []
    for T in (298.15, 308.15):
        for third in (0.03, 0.08, 0.15):
            x = np.array([0.97 - third, 0.03, third])
            y = np.array([0.03, 0.97 - third, third])
            a, b_phase = equilibrium(model, T, x, y)
            rows.append((str(len(rows) + 1), T, 100, a, b_phase))
    free = [("b", i, j) for i in range(3) for j in range(3) if i != j]
    fit = fit_parameters(rows, dict(config, b=(np.array(b) * 0.9).tolist()), free)
    np.testing.assert_allclose(fit["config"]["b"], b, atol=1e-5)
    report, _ = assess_stability_rows(rows[:1], fit["config"], resolution=12)
    assert report["points"][0]["status"] == "no_lower_energy_found"
