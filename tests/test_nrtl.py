import numpy as np

from lle_consistency.model import NRTL


def test_binary_closed_form_and_directed_parameters():
    model = NRTL(
        ["A", "B", "C"],
        [[0, 1.1, 0.3], [0.4, 0, 0.7], [1, 1.6, 0]],
        [[0, 100, -90], [-40, 0, 150], [200, 80, 0]],
        [[0, 0.3, 0.2], [0.3, 0, 0.4], [0.2, 0.4, 0]],
    )
    for i, j in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]:
        pair = model.subset(np.array([i, j]))
        T = 310
        t12 = pair.a[0, 1] + pair.b[0, 1] / T
        t21 = pair.a[1, 0] + pair.b[1, 0] / T
        G12 = np.exp(-pair.alpha[0, 1] * t12)
        G21 = np.exp(-pair.alpha[0, 1] * t21)
        for x in [0, 1e-5, 0.2, 0.7, 1]:
            y = 1 - x
            expected = np.array(
                [
                    y * y * (t21 * (G21 / (x + y * G21)) ** 2 + t12 * G12 / (y + x * G12) ** 2),
                    x * x * (t12 * (G12 / (y + x * G12)) ** 2 + t21 * G21 / (x + y * G21) ** 2),
                ]
            )
            np.testing.assert_allclose(pair.ln_gamma(T, [x, y]), expected, atol=1e-13)
            full = np.zeros(3)
            full[[i, j]] = [x, y]
            np.testing.assert_allclose(model.ln_gamma(T, full)[[i, j]], expected, atol=1e-13)


def test_zero_alpha_margules_limit():
    model = NRTL(["A", "B"], [[0, 1], [2, 0]], np.zeros((2, 2)), np.zeros((2, 2)))
    np.testing.assert_allclose(model.ln_gamma(300, [0.3, 0.7]), [3 * 0.7**2, 3 * 0.3**2])
