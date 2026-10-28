import numpy as np
import pytest

from lle_consistency import assess
from lle_consistency.assessment import read_rows, score
from lle_consistency.binary import assess_binary_rows, binary_decision
from llizard.results import binary_report


def test_section_4_1_uses_pointwise_or():
    points = []
    for i in range(4):
        point = {"zeta_I": score(0, 1, 3)}
        for p in ("I", "II"):
            point[f"x{p}_score"] = score(0 if i < 2 else 4, 1, 3)
            point[f"T{p}_score"] = score(4 if i < 2 else 0, 1, 3)
        points.append(point)
    assert binary_decision(points, 3)["passed"]
    for p in points:
        p["TI_score"] = p["xI_score"]
        p["TII_score"] = p["xII_score"]
    assert not binary_decision(points, 3)["passed"]
    del points[0]["zeta_I"]
    assert not binary_decision(points, 3)["complete"]


def test_zero_score_fails():
    p = {
        "xI_score": score(3, 1, 3),
        "xII_score": score(3, 1, 3),
        "zeta_I": score(3, 1, 3),
    }
    assert not binary_decision([p], 3)["passed"]


def test_synthetic_binary_roundtrip_and_perturbation(binary_system):
    rows, config = binary_system
    result = assess_binary_rows(rows[::-1], config)
    assert result["verdict"] == "conditionally_accepted"
    assert result["anchor"]["T_K"] == rows[0][1]
    assert result["kappa_min_integer_scan_2_to_10"] == 2
    summary, table = binary_report(result)
    assert "Conditionally accepted" in summary
    assert len(table.splitlines()) == len(rows) + 1
    shifted = [(key, T, p, x - np.array([0.01, -0.01]), y) for key, T, p, x, y in rows]
    assert assess_binary_rows(shifted, config)["verdict"] != "conditionally_accepted"


def test_file_api_matches_memory_api(binary_system, tmp_path):
    rows, config = binary_system
    path = tmp_path / "binary.csv"
    data = ["id,T_K,p_kPa,xI_1,xII_1"]
    data.extend(f"{key},{T},{p},{x[0]},{y[0]}" for key, T, p, x, y in rows)
    path.write_text("\n".join(data))
    assert assess(path, config)["verdict"] == assess_binary_rows(rows, config)["verdict"]


def test_invalid_file_input(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("T_K,p_kPa,xI_1,xI_2,xII_1,xII_2\n300,100,0.2,0.9,0.8,0.2\n")
    with pytest.raises(ValueError, match="closure"):
        read_rows(path, 2)
