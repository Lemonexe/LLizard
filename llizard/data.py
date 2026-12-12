"""Validation and conversion of spreadsheet cells into scientific inputs."""

import re
from itertools import combinations

import numpy as np

from lle_consistency.correlations import PHASE_MODES
from lle_consistency.model import model_from_dict

NUMBER = re.compile(r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?")
CLOSURE_TOL = 0.0002


class InputError(ValueError):
    def __init__(self, message, cells=()):
        super().__init__(message)
        self.cells = {cell: message for cell in cells}


def number(text):
    if not NUMBER.fullmatch(text.strip()):
        raise ValueError("Enter a number.")
    value = float(text.replace(",", "."))
    if not np.isfinite(value):
        raise ValueError("Enter a finite number.")
    return value


def positive(text, name):
    try:
        value = number(text)
    except ValueError as exc:
        raise InputError(f"{name} must be a positive number.") from exc
    if value <= 0:
        raise InputError(f"{name} must be positive.")
    return value


def data_headers(components):
    independent = components if len(components) == 3 else components[:1]
    return [f"{phase} · {name}" for phase in ("I", "II") for name in independent] + ["T (K)"]


def tie_lines(cells, n, pressure, default_temperature, percent=False, *, empirical=False):
    """Return original row numbers, conditions and two composition vectors."""
    p = positive(pressure, "Pressure (kPa)")
    width = 1 if n == 2 else n
    result = []
    for index, row in enumerate(cells):
        if not any(cell.strip() for cell in row):
            continue
        label = f"Row {index + 1}"
        fractions = []
        for column, cell in enumerate(row[:-1]):
            try:
                value = number(cell) / (100 if percent else 1)
                if not 0 <= value <= 1:
                    raise ValueError
            except ValueError as exc:
                raise InputError(
                    f"{label} needs a composition within range.", [(index, column)]
                ) from exc
            fractions.append(value)
        try:
            T = positive(row[-1] if row[-1].strip() else default_temperature, "Temperature (K)")
        except InputError as exc:
            raise InputError(
                f"{label} requires a positive temperature in K.", [(index, 2 * width)]
            ) from exc
        x, y = np.split(np.array(fractions), 2)
        row_cells = [(index, col) for col in range(2 * width)]
        if n == 2:
            x, y = np.r_[x, 1 - x[0]], np.r_[y, 1 - y[0]]
            if min(x.min(), y.min()) <= 0:
                raise InputError(
                    f"{label} requires both binary components in both phases.",
                    row_cells,
                )
        elif max(abs(x.sum() - 1), abs(y.sum() - 1)) > CLOSURE_TOL + 1e-12:
            raise InputError(
                f"{label} phase totals must close within {CLOSURE_TOL:g} in fraction units.",
                row_cells,
            )
        if not empirical and np.any((x == 0) != (y == 0)):
            raise InputError(
                f"{label} contains a one-sided zero. Check the detection limit.",
                row_cells,
            )
        if (not empirical and np.count_nonzero(x) < 2) or np.max(np.abs(x - y)) <= 1e-10:
            raise InputError(f"{label} requires two distinct liquid compositions.", row_cells)
        result.append((str(index + 1), T, p, x, y))
    if not result:
        raise InputError("Paste at least one complete tie-line.")
    return result


def parameter_layout(n, model):
    """One row per unordered pair, with directed columns and one symmetric alpha."""
    pairs = list(combinations(range(n), 2))
    keys = [[("a", i, j), ("a", j, i), ("b", i, j), ("b", j, i)] for i, j in pairs]
    headers = ["aᵢⱼ", "aⱼᵢ", "bᵢⱼ (K)", "bⱼᵢ (K)"]
    if model == "NRTL":
        headers.append("αᵢⱼ")
        for (i, j), row in zip(pairs, keys):
            row.append(("alpha", i, j))
    return pairs, keys, headers


def parameter_defaults(n, model):
    initial_b = "300" if model == "NRTL" else "-300"
    row = ["0", "0", initial_b, initial_b]
    if model == "NRTL":
        row.append("0.3")
    return [row.copy() for _ in parameter_layout(n, model)[0]]


def model_config(components, model, cells, molecular):
    n = len(components)
    if any(not name for name in components) or len(set(components)) != n:
        raise InputError("Enter a different name for each component.")
    keys = parameter_layout(n, model)[1]
    config = dict(model_type=model, components=components, a=np.zeros((n, n)), b=np.zeros((n, n)))
    if model == "NRTL":
        config.update(tau_convention="a+b/T", alpha=np.zeros((n, n)))
    else:
        config["tau_convention"] = "exp(a+b/T)"
        for column, key in enumerate(("r", "q")):
            config[key] = [
                positive(row[column], f"{key} for {name}")
                for name, row in zip(components, molecular)
            ]
    for i, row in enumerate(keys):
        for j, (key, first, second) in enumerate(row):
            try:
                value = number(cells[i][j])
                if key == "alpha" and value < 0:
                    raise ValueError("α must be nonnegative.")
            except ValueError as exc:
                raise InputError(f"Parameter row {i + 1}, column {j + 1}. {exc}", [(i, j)]) from exc
            config[key][first, second] = value
            if key == "alpha":
                config[key][second, first] = value
    config = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in config.items()}
    model_from_dict(config)
    return config


def config_cells(config):
    keys = parameter_layout(len(config["components"]), config["model_type"])[1]
    return [[format(config[key][i][j], ".16g") for key, i, j in row] for row in keys]


def defaults():
    return {
        "version": 1,
        "n": 2,
        "model": "NRTL",
        "names": ["A", "B", "C"],
        "temperature": "",
        "pressure": "101.325",
        "percent": False,
        "mass_input": False,
        "correlation_roles": [0, 1, 2],
        "carrier_phase": "auto",
        "convert_to_mass": False,
        "molar_masses": [""] * 3,
        "rows": [],
        "parameters": parameter_defaults(2, "NRTL"),
        "molecular": [["", ""]] * 3,
        "uncertainty": ["", "", "", "1"],
        "kappa": "3",
        "resolution": 48,
        "endpoint_mode": "measured",
        "rounding": "0",
        "expected": ["unknown"] * 3,
        "expected_by_T": {},
        "fit": None,
    }


def check_state(state):
    initial = defaults()
    if not isinstance(state, dict) or state.get("version") != 1:
        raise ValueError("Unknown session version")
    state = {**initial, **state}
    n, model = state["n"], state["model"]
    if type(n) is not int or n not in (2, 3) or model not in ("NRTL", "UNIQUAC"):
        raise ValueError("Invalid system size or model")

    def valid_rows(rows, width, height=None):
        return (
            isinstance(rows, list)
            and (height is None or height == len(rows))
            and all(
                isinstance(row, list) and len(row) == width and all(isinstance(v, str) for v in row)
                for row in rows
            )
        )

    def valid_expected(v):
        return (
            isinstance(v, list)
            and len(v) == 3
            and all(s in ("unknown", "miscible", "partial") for s in v)
        )

    if not (
        state["endpoint_mode"] in ("measured", "calculated")
        and isinstance(state["rounding"], str)
        and valid_expected(state["expected"])
        and isinstance(state["expected_by_T"], dict)
        and all(
            isinstance(t, str) and number(t) > 0 and valid_expected(v)
            for t, v in state["expected_by_T"].items()
        )
        and valid_rows(state["rows"], 3 if n == 2 else 7)
        and valid_rows(state["parameters"], 5 if model == "NRTL" else 4, n * (n - 1) // 2)
        and valid_rows(state["molecular"], 2, 3)
        and valid_rows([state["names"]], 3, 1)
        and valid_rows([state["uncertainty"]], 4, 1)
        and all(isinstance(state[k], str) for k in ("temperature", "pressure", "kappa"))
        and type(state["mass_input"]) is bool
        and (n == 3 or not state["mass_input"])
        and type(state["convert_to_mass"]) is bool
        and valid_rows([state["molar_masses"]], 3, 1)
        and isinstance(state["correlation_roles"], list)
        and all(type(i) is int for i in state["correlation_roles"])
        and sorted(state["correlation_roles"]) == [0, 1, 2]
        and state["carrier_phase"] in PHASE_MODES
        and type(state["percent"]) is bool
        and type(state["resolution"]) is int
        and 12 <= state["resolution"] <= 120
    ):
        raise ValueError("Invalid session contents")
    fit = state["fit"]
    if fit is not None:
        result = fit.get("result") if isinstance(fit, dict) else None
        if not (
            isinstance(result, dict)
            and isinstance(fit.get("data_digest"), str)
            and isinstance(fit.get("model"), dict)
            and isinstance(result.get("config"), dict)
            and isinstance(result.get("free"), list)
            and all(isinstance(result.get(k), (int, float)) for k in ("initial_rms", "final_rms"))
            and all(type(result.get(k)) is int for k in ("rank", "rows"))
            and isinstance(result.get("warnings"), list)
            and all(isinstance(warning, str) for warning in result["warnings"])
        ):
            state["fit"] = None
    return state
