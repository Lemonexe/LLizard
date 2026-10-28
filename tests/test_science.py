import numpy as np
import pytest

from lle_consistency.integration import binary_rhs, integrate_binary_branch
from lle_consistency.model import UNIQUAC, R, model_from_dict
from lle_consistency.numerics import NumericalFailure, equilibrium, zeta


def test_gibbs_duhem_and_enthalpy(binary_system):
    _, config = binary_system
    model = model_from_dict(config)
    x = np.array([0.4, 0.6])
    T = 310
    np.testing.assert_allclose(x @ model.dln_dx(T, x), 0, atol=1e-12)
    dt = 1e-3
    he = -R * T * T * (model.ge_rt(T + dt, x) - model.ge_rt(T - dt, x)) / (2 * dt)
    assert model.he(T, x) == pytest.approx(he, abs=1e-5)

    def extensive(v):
        return v.sum() * model.ge_rt(T, v / v.sum())

    for i, step in enumerate(np.eye(2) * 1e-6):
        assert (extensive(x + step) - extensive(x - step)) / 2e-6 == pytest.approx(
            model.ln_gamma(T, x)[i]
        )
        assert model.ln_gamma(T, np.eye(2)[i])[i] == pytest.approx(0, abs=1e-13)


def test_integral_and_differential(binary_system):
    rows, config = binary_system
    model = model_from_dict(config)
    _, T, _, x, y = rows[0]
    _, target_T, _, target_x, target_y = rows[1]
    result = integrate_binary_branch(model, T, x[0], y[0], [target_x[0]], max_step=2e-5)[0]
    np.testing.assert_allclose(result, [target_T, target_y[0]], atol=2e-7)
    np.testing.assert_allclose(zeta(model, T, x, y), y[1] / x[1] - y[0] / x[0], atol=1e-8)
    derivative = binary_rhs(model, x[0], np.array([T, y[0]]))[0]
    A = y[0] / x[0] - y[1] / x[1] + y @ model.dln_dx(T, x)[:, 0]
    B = model.he(T, y) / (R * T**2) + y @ model.dln_dT(T, x)
    assert A + B * derivative == pytest.approx(0, abs=1e-9)


def test_ideal_uniquac_has_only_trivial_root():
    model = UNIQUAC(["A", "B"], [1, 1], [1, 1], np.zeros((2, 2)), np.zeros((2, 2)))
    np.testing.assert_allclose(model.ln_gamma(300, [0.2, 0.8]), 0, atol=1e-14)
    with pytest.raises(NumericalFailure):
        equilibrium(model, 300, np.array([0.2, 0.8]), np.array([0.8, 0.2]))
