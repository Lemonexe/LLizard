import numpy as np
import pytest

from lle_consistency.model import model_from_dict
from lle_consistency.numerics import equilibrium


@pytest.fixture(params=["NRTL", "UNIQUAC"])
def binary_system(request):
    common = dict(
        model_type=request.param,
        components=["A", "B"],
        a=[[0, 0], [0, 0]],
        uncertainty=dict(
            T_expanded=0.05,
            xI_expanded=0.001,
            xII_expanded=0.001,
            input_coverage_factor=1,
        ),
    )
    if request.param == "NRTL":
        config = dict(
            common,
            b=[[0, 800], [680, 0]],
            alpha=[[0, 0.3], [0.3, 0]],
            tau_convention="a+b/T",
        )
    else:
        config = dict(
            common,
            b=[[0, -700], [-650, 0]],
            r=[1.6, 2.1],
            q=[1.45, 1.9],
            tau_convention="exp(a+b/T)",
        )
    model = model_from_dict(config)
    x, y = np.array([0.99, 0.01]), np.array([0.01, 0.99])
    rows = []
    for T in (298.15, 308.15, 318.15):
        x, y = equilibrium(model, T, x, y)
        rows.append((str(len(rows) + 1), T, 101.325, x, y))
    return rows, config
