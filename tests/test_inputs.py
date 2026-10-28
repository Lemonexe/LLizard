from pathlib import Path

import numpy as np
import pytest

from llizard import storage
from llizard.data import InputError, config_cells, defaults, model_config, tie_lines

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_lle_plotter_example_ternary_tie_lines():
    file = EXAMPLES / "water-acetone-toluene.tsv"
    cells = [line.split("\t") for line in file.read_text().splitlines()[2:13]]
    rows = tie_lines([row + [""] for row in cells], 3, "101.325", "298.15")
    assert len(rows) == 11
    assert rows[0][3][1] == rows[0][4][1] == 0
    assert rows[1][3][1] > 0 and rows[1][4][1] > 0


def test_decimal_comma_percent_and_explicit_temperature():
    row = tie_lines([["95,5", "1.5e0", "304.5"]], 2, "100", "", percent=True)[0]
    assert row[:3] == ("1", 304.5, 100)
    np.testing.assert_allclose(row[3], [0.955, 0.045])
    np.testing.assert_allclose(row[4], [0.015, 0.985])


def test_one_sided_zero_is_flagged_with_row_location():
    cells = [["", "", "", "", "", "", ""], ["0.9", "0.1", "0", "0.1", "0.8", "0.1", ""]]
    with pytest.raises(InputError, match="one-sided zero") as error:
        tie_lines(cells, 3, "100", "300")
    assert (1, 2) in error.value.cells


def test_model_config_roundtrip():
    rows = [["1.2", "-0.2", "299", "412", "0.45"]]
    config = model_config(["A", "B"], "NRTL", rows, [])
    assert config["a"][1][0] == -0.2
    assert config["b"][1][0] == 412
    assert config["alpha"] == [[0, 0.45], [0.45, 0]]
    assert config_cells(config) == rows


def test_session_roundtrip_and_corrupt_file_recovery(tmp_path):
    session = tmp_path / "session.json"
    initial = defaults()
    initial["rows"] = [["incomplete", "", ""]]
    storage.save(session, initial)
    assert storage.load(session) == (initial, "")
    session.write_text("not JSON")
    restored, warning = storage.load(session)
    assert restored == defaults()
    assert "Could not restore" in warning
    assert len(list(tmp_path.glob("session-damaged-*.json"))) == 1
