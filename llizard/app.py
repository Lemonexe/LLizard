"""LLizard desktop workspace."""

import hashlib
import json
from copy import deepcopy
from functools import partial
from itertools import permutations

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut, QUndoStack
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lle_consistency.binary import assess_binary_rows
from lle_consistency.correlations import PHASE_MODES, correlate
from lle_consistency.fitting import fit_parameters
from lle_consistency.phase_stability import EXPECTATIONS, INPUT_MODES, assess_stability_rows

from . import storage
from .correlation_plots import CorrelationPlots
from .data import (
    InputError,
    config_cells,
    data_headers,
    defaults,
    model_config,
    number,
    parameter_defaults,
    parameter_layout,
    positive,
    tie_lines,
)
from .results import binary_report, correlation_report, stability_report, tsv
from .table import CompositionModel, CompositionTable

DOCS_URL = "https://lemonexe.github.io/LLizard/"


def miscibility_choice(expected):
    combo = QComboBox()
    for key, label in zip(EXPECTATIONS, ("Unknown", "Completely miscible", "Partially miscible")):
        combo.addItem(label, key)
    combo.setCurrentIndex(combo.findData(expected))
    return combo


def button(text, handler):
    result = QPushButton(text)
    result.clicked.connect(handler)
    return result


class Calculation(QThread):
    completed = Signal(object)
    problem = Signal(str)

    def __init__(self, work, parent):
        super().__init__(parent)
        self.work = work

    def run(self):
        try:
            self.completed.emit(self.work())
        except Exception as exc:
            self.problem.emit(str(exc) or type(exc).__name__)


class AnalysisTab(QWidget):
    def __init__(self, title, settings, run, *, with_points=False):
        super().__init__()
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(button(title, run))
        for label, field in settings:
            controls.addWidget(QLabel(label))
            controls.addWidget(field)
        controls.addStretch()
        self.copy_summary = button("Copy summary", lambda: self.copy(self.summary))
        self.copy_table = button("Copy table", lambda: self.copy(self.table))
        controls.addWidget(self.copy_summary)
        controls.addWidget(self.copy_table)
        self.copy_points = None
        if with_points:
            self.plots = button("View plots…", self.show_plots)
            controls.insertWidget(1, self.plots)
            self.copy_table.setText("Copy coefficients")
            self.copy_points = button("Copy points", lambda: self.copy(self.points))
            controls.addWidget(self.copy_points)
        layout.addLayout(controls)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(155)
        layout.addWidget(self.output)
        self.show_report("", "")

    def copy(self, text):
        QApplication.clipboard().setText(text)

    def show_plots(self):
        dialog = CorrelationPlots(self.plot_data, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def show_report(self, summary, table, points="", *, plot_data=None):
        self.summary, self.table, self.points = summary, table, points
        if self.copy_points is not None:
            self.copy_points.setEnabled(bool(points))
            self.plot_data = plot_data
            self.plots.setEnabled(plot_data is not None)
        self.output.setPlainText("\n\n".join(part for part in (summary, points or table) if part))
        self.copy_summary.setEnabled(bool(summary))
        self.copy_table.setEnabled(bool(table))

    def invalidate(self):
        if self.summary:
            self.show_report("", "")
            self.output.setPlainText("Inputs changed. Run the test again to update the results.")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLizard · a LLE wizard")
        self.resize(1160, 900)
        self.session_path = storage.state_path()
        self.job = None
        self.fit = None
        self.model_drafts = {}
        self.stack = QUndoStack(self)
        self.shortcuts = [
            QShortcut(QKeySequence(key), self, activated=handler)
            for keys, handler in (
                (("Ctrl+Z",), self.stack.undo),
                (("Ctrl+Shift+Z", "Ctrl+Y"), self.stack.redo),
            )
            for key in keys
        ]
        self.cache_timer = QTimer(self, singleShot=True, interval=350)
        self.cache_timer.timeout.connect(self.save)
        state, message = storage.load(self.session_path)
        self.setup(state)
        if message:
            self.set_status(message)

    def setup(self, state):
        self.n = state["n"]
        self.model_name = state["model"]
        self.fit = state["fit"]
        workspace = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(workspace)
        self.setCentralWidget(scroll)
        self.workspace = workspace
        layout = QVBoxLayout(workspace)

        heading = QHBoxLayout()
        title = QLabel("<h1>LLizard</h1><p>a LLE wizard</p>")
        heading.addWidget(title)
        heading.addStretch()
        heading.addWidget(
            button("Documentation ↗", lambda: QDesktopServices.openUrl(QUrl(DOCS_URL)))
        )
        heading.addWidget(button("Reset session", self.reset))
        layout.addLayout(heading)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.set_status("")

        inputs = QHBoxLayout()
        inputs.addWidget(self.data_group(state), 3)
        self.model_panel = self.model_group(state)
        inputs.addWidget(self.model_panel, 2)
        layout.addLayout(inputs)
        layout.addWidget(self.test_tabs(state), 1)
        self.refresh_fit()

    def data_group(self, state):
        group = QGroupBox("Tie-lines")
        layout = QVBoxLayout(group)
        conditions = QGridLayout()
        self.size = QComboBox()
        self.size.addItems(["Binary", "Ternary"])
        self.size.setCurrentIndex(self.n - 2)
        self.size.currentIndexChanged.connect(self.change_size)
        self.names = [QLineEdit(text) for text in state["names"]]
        conditions.addWidget(self.size, 0, 0)
        for i, name in enumerate(self.names):
            name.setPlaceholderText(f"Component {i + 1}")
            name.textChanged.connect(self.refresh_names)
            name.setVisible(i < self.n)
            conditions.addWidget(name, 0, i + 1)
        self.mass_input = QCheckBox("Mass basis")
        self.mass_input.setToolTip(
            "Use mass fractions for correlations only. Thermodynamic models require mole fractions."
        )
        self.mass_input.setChecked(state["mass_input"])
        self.mass_input.toggled.connect(self.change_basis)
        self.percent = QCheckBox("Mole %")
        self.percent.setChecked(state["percent"])
        self.percent.toggled.connect(self.inputs_changed)
        self.temperature = QLineEdit(state["temperature"], placeholderText="Default T (K)")
        self.pressure = QLineEdit(state["pressure"], placeholderText="Pressure (kPa)")
        for index, (label, field) in enumerate(
            (("Default T (K)", self.temperature), ("Pressure (kPa)", self.pressure))
        ):
            conditions.addWidget(QLabel(label), 1, 2 * index)
            conditions.addWidget(field, 1, 2 * index + 1)
            field.textChanged.connect(self.inputs_changed)
        conditions.addWidget(self.percent, 2, 0)
        self.data_hint = QLabel()
        self.data_hint.setWordWrap(True)
        conditions.addWidget(self.mass_input, 2, 1)
        conditions.addWidget(self.data_hint, 2, 2, 1, 2)
        layout.addLayout(conditions)
        self.tie_layout = layout
        self.tie_table = None
        self.replace_ties(state["rows"])
        commands = QHBoxLayout()
        commands.addWidget(button("Add rows", lambda: self.tie_table.add_rows()))
        commands.addWidget(button("Remove selected rows", lambda: self.tie_table.remove_rows()))
        commands.addStretch()
        layout.addLayout(commands)
        return group

    def model_group(self, state):
        group = QGroupBox("Activity model")
        layout = QVBoxLayout(group)
        self.models = QComboBox()
        self.models.addItems(["NRTL", "UNIQUAC"])
        self.models.setCurrentText(self.model_name)
        self.models.currentTextChanged.connect(self.change_model)
        layout.addWidget(self.models)
        self.convention = QLabel()
        self.convention.setWordWrap(True)
        layout.addWidget(self.convention)
        self.molecular_rows = deepcopy(state["molecular"])
        self.model_tables = QVBoxLayout()
        layout.addLayout(self.model_tables)
        self.param_table = self.molecular_table = None
        self.replace_parameters(state["parameters"])
        self.fit_label = QLabel()
        self.fit_label.setWordWrap(True)
        self.fit_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        commands = QHBoxLayout()
        commands.addWidget(button("Fit parameters…", self.choose_fit))
        commands.addWidget(button("Copy interactions", self.copy_parameters))
        layout.addLayout(commands)
        layout.addWidget(self.fit_label)
        layout.addStretch()
        return group

    def test_tabs(self, state):
        tabs = QTabWidget()
        self.settings = [QLineEdit(text) for text in state["uncertainty"]]
        settings_group = QGroupBox("Uncertainties")
        form = QGridLayout(settings_group)
        labels = ("T (K)", "Input I x₁", "Input II x₁", "Input coverage factor")
        for i, (label, field) in enumerate(zip(labels, self.settings)):
            field.textChanged.connect(self.inputs_changed)
            row, column = divmod(i, 2)
            form.addWidget(QLabel(label), row, 2 * column)
            form.addWidget(field, row, 2 * column + 1)
        self.kappa = QLineEdit(state["kappa"])
        self.kappa.setMaximumWidth(70)
        self.kappa.textChanged.connect(self.inputs_changed)
        self.binary = AnalysisTab(
            "Run test", [("Reference κ = 3     Sensitivity κ", self.kappa)], self.run_binary
        )
        self.phase_note = QLabel()
        self.phase_note.setWordWrap(True)
        self.phase_note.setTextFormat(Qt.TextFormat.PlainText)
        form.addWidget(self.phase_note, 2, 0, 1, 4)
        self.binary.layout().insertWidget(0, settings_group)
        self.resolution = QSpinBox()
        self.resolution.setRange(12, 120)
        self.resolution.setValue(state["resolution"])
        self.resolution.valueChanged.connect(self.inputs_changed)
        self.stability = AnalysisTab(
            "Run test", [("Mesh subdivisions", self.resolution)], self.run_stability
        )
        options = QGroupBox("Tie-line source and expected binary miscibility")
        fields = QGridLayout(options)
        self.endpoint_mode = QComboBox()
        self.endpoint_mode.addItem("Measured · reconstruct at midpoint", INPUT_MODES[0])
        self.endpoint_mode.addItem("Calculated · check supplied endpoints", INPUT_MODES[1])
        self.endpoint_mode.setCurrentIndex(self.endpoint_mode.findData(state["endpoint_mode"]))
        self.rounding = QLineEdit(state["rounding"])
        self.rounding.setEnabled(self.endpoint_mode.currentIndex() == 1)
        self.rounding.setToolTip(
            "Maximum |Δ ln activity| attributed to rounding. Use 0 for full precision. Ambiguous pairs remain unresolved."
        )
        self.endpoint_mode.currentIndexChanged.connect(
            lambda index: self.rounding.setEnabled(index == 1)
        )
        self.endpoint_mode.currentIndexChanged.connect(self.inputs_changed)
        self.rounding.textChanged.connect(self.inputs_changed)
        fields.addWidget(self.endpoint_mode, 0, 0, 1, 2)
        fields.addWidget(QLabel("Rounding allowance |Δ ln a|"), 0, 2, 1, 2)
        fields.addWidget(self.rounding, 0, 4)
        self.edge_labels = []
        self.expectations = []
        self.expected_by_T = deepcopy(state["expected_by_T"])
        for i, expected in enumerate(state["expected"]):
            label = QLabel()
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            self.edge_labels.append(label)
            combo = miscibility_choice(expected)
            combo.currentIndexChanged.connect(self.inputs_changed)
            self.expectations.append(combo)
            fields.addWidget(label, 1, 2 * i)
            fields.addWidget(combo, 1, 2 * i + 1)
        self.by_temperature = button("By temperature…", self.edit_expectations)
        fields.addWidget(self.by_temperature, 0, 5)
        self.stability.layout().insertWidget(0, options)
        tabs.addTab(self.binary, "Gibbs–Duhem consistency")
        tabs.addTab(self.stability, "Phase stability")
        self.correlations = AnalysisTab(
            "Fit correlations", [], self.run_correlations, with_points=True
        )
        options = QGroupBox("Bachman, Othmer–Tobias and Hand")
        fields = QGridLayout(options)
        self.role_order = QComboBox()
        self.role_order.currentIndexChanged.connect(self.correlation_settings_changed)
        fields.addWidget(QLabel("Carrier / solute / solvent"), 0, 0)
        fields.addWidget(self.role_order, 0, 1, 1, 3)
        self.convert_to_mass = QCheckBox("Convert mole to mass fractions")
        self.convert_to_mass.setChecked(state["convert_to_mass"])
        self.convert_to_mass.toggled.connect(self.correlation_settings_changed)
        fields.addWidget(self.convert_to_mass, 0, 4, 1, 2)
        self.mass_fields = []
        self.mass_labels = []
        for i, text in enumerate(state["molar_masses"]):
            label = QLabel()
            label.setTextFormat(Qt.TextFormat.PlainText)
            self.mass_labels.append(label)
            field = QLineEdit(text, placeholderText="g/mol")
            field.textChanged.connect(self.correlation_settings_changed)
            self.mass_fields.append(field)
            fields.addWidget(label, 1, 2 * i)
            fields.addWidget(field, 1, 2 * i + 1)
        self.correlation_hint = QLabel()
        self.correlation_hint.setWordWrap(True)
        self.carrier_phase = QComboBox()
        for key, label in zip(PHASE_MODES, ("Auto by enrichment", "Fixed I", "Fixed II")):
            self.carrier_phase.addItem(label, key)
        self.carrier_phase.setCurrentIndex(PHASE_MODES.index(state["carrier_phase"]))
        self.carrier_phase.currentIndexChanged.connect(self.correlation_settings_changed)
        fields.addWidget(QLabel("Carrier phase"), 2, 0)
        fields.addWidget(self.carrier_phase, 2, 1)
        fields.addWidget(self.correlation_hint, 2, 2, 1, 4)
        self.correlations.layout().insertWidget(0, options)
        tabs.addTab(self.correlations, "Tie-line correlations")
        self.update_correlation_labels(tuple(state["correlation_roles"]))
        self.tabs = tabs
        self.update_test_tabs()
        return tabs

    def update_correlation_labels(self, order=None):
        order = order or self.role_order.currentData()
        names = [f.text().strip() or f"Component {i + 1}" for i, f in enumerate(self.names)]
        self.role_order.blockSignals(True)
        self.role_order.clear()
        for indices in permutations(range(3)):
            self.role_order.addItem(" / ".join(names[i] for i in indices), indices)
            if indices == order:
                self.role_order.setCurrentIndex(self.role_order.count() - 1)
        self.role_order.blockSignals(False)
        for label, name in zip(self.mass_labels, names):
            label.setText(f"M · {name}")

    def update_correlation_options(self):
        mass = self.mass_input.isChecked()
        self.convert_to_mass.setVisible(not mass)
        convert = not mass and self.convert_to_mass.isChecked()
        for widget in self.mass_labels + self.mass_fields:
            widget.setVisible(convert)
        self.correlation_hint.setText(
            "Using mass fractions as in the reference equations."
            if mass or convert
            else "Using mole fractions. Convert to mass fractions to compare with the reference equations."
        )

    def correlation_settings_changed(self):
        self.update_correlation_options()
        self.correlations.invalidate()
        self.set_status("")
        self.cache_timer.start()

    def change_basis(self):
        self.update_test_tabs()
        self.inputs_changed()

    def update_phase_labels(self):
        names = self.components()
        self.phase_note.setText(
            f"Phase I is richer in {names[0]}. LLizard swaps consistently reversed phases and their uncertainties for the test. Keep input order consistent."
        )
        if self.n == 3:
            for label, (i, j) in zip(self.edge_labels, [(0, 1), (0, 2), (1, 2)]):
                label.setText(f"{names[i]} / {names[j]}")
        count = len(self.expected_by_T)
        self.by_temperature.setText(f"By temperature ({count})…" if count else "By temperature…")

    def edit_expectations(self):
        try:
            rows = tie_lines(
                self.tie_table.model().rows,
                self.n,
                self.pressure.text(),
                self.temperature.text(),
                self.percent.isChecked(),
            )
        except InputError as exc:
            self.set_status(str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Expected miscibility by temperature")
        layout = QVBoxLayout(dialog)
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.addWidget(QLabel("Override defaults"), 0, 0)
        for col, label in enumerate(self.edge_labels, 1):
            grid.addWidget(QLabel(label.text()), 0, col)
        controls = {}
        for i, T in enumerate(sorted({row[1] for row in rows}), 1):
            selector = QCheckBox(f"{T:g} K")
            selector.setChecked(str(T) in self.expected_by_T)
            grid.addWidget(selector, i, 0)
            choices = []
            default = [box.currentData() for box in self.expectations]
            for j, expected in enumerate(self.expected_by_T.get(str(T), default), 1):
                choice = miscibility_choice(expected)
                choice.setEnabled(selector.isChecked())
                selector.toggled.connect(choice.setEnabled)
                grid.addWidget(choice, i, j)
                choices.append(choice)
            controls[str(T)] = selector, choices
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(780, 330)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.expected_by_T = {
                t: [choice.currentData() for choice in choices]
                for t, (selector, choices) in controls.items()
                if selector.isChecked()
            }
            self.update_phase_labels()
            self.inputs_changed()

    def update_test_tabs(self):
        self.update_phase_labels()
        self.tabs.setTabEnabled(0, self.n == 2)
        self.mass_input.setVisible(self.n == 3)
        mass = self.mass_input.isChecked()
        self.percent.setText("Mass %" if mass else "Mole %")
        self.model_panel.setEnabled(not mass)
        self.tabs.setTabEnabled(1, self.n == 3 and not mass)
        self.tabs.setTabEnabled(2, self.n == 3)
        if self.n == 3:
            self.data_hint.setText(
                "Mass input is for correlations only."
                if mass
                else "Paste three mole fractions per phase."
            )
        self.update_correlation_options()
        if mass or not self.tabs.isTabEnabled(self.tabs.currentIndex()):
            self.tabs.setCurrentIndex(2 if mass else self.n - 2)

    def components(self):
        return [field.text().strip() for field in self.names[: self.n]]

    def table(self, rows, headers, *, fixed=False, labels=None):
        model = CompositionModel(rows, headers, self.stack, fixed_rows=fixed, labels=labels)
        model.edited.connect(self.inputs_changed)
        table = CompositionTable(model)
        table.problem.connect(self.set_status)
        table.horizontalHeader().setDefaultSectionSize(82 if not fixed else 67)
        if fixed:
            table.setMinimumHeight(64)
            table.setMaximumHeight(42 + 29 * len(rows))
        return table

    def replace_ties(self, rows):
        if self.tie_table is not None:
            self.tie_layout.removeWidget(self.tie_table)
            self.tie_table.hide()
            self.tie_table.deleteLater()
        self.tie_table = self.table(rows, data_headers(self.components()))
        self.tie_layout.insertWidget(1, self.tie_table)
        self.data_hint.setText(
            "Paste x₁ for phases I and II."
            if self.n == 2
            else "Paste three fractions per phase. T is optional when a default is set."
        )

    def replace_parameters(self, rows):
        for table in (self.param_table, self.molecular_table):
            if table is not None:
                self.model_tables.removeWidget(table)
                table.hide()
                table.deleteLater()
        self.molecular_table = None
        pairs, _, headers = parameter_layout(self.n, self.model_name)
        names = self.components()
        labels = [f"{names[i]} / {names[j]}" for i, j in pairs]
        self.param_table = self.table(rows, headers, fixed=True, labels=labels)
        self.model_tables.addWidget(self.param_table)
        if self.model_name == "UNIQUAC":
            self.molecular_table = self.table(
                self.molecular_rows[: self.n], ["r", "q"], fixed=True, labels=names
            )
            self.model_tables.addWidget(self.molecular_table)
        self.convention.setText(
            "NRTL τᵢⱼ = aᵢⱼ + bᵢⱼ/T. α is symmetric."
            if self.model_name == "NRTL"
            else "UNIQUAC τᵢⱼ = exp(aᵢⱼ + bᵢⱼ/T). Supply fixed molecular r and q."
        )

    def refresh_names(self):
        self.update_phase_labels()
        self.update_correlation_labels()
        names = self.components()
        model = self.tie_table.model()
        model.headers = data_headers(names)
        model.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, model.columns - 1)
        pairs, _, _ = parameter_layout(self.n, self.model_name)
        for table, labels in (
            (self.param_table, [f"{names[i]} / {names[j]}" for i, j in pairs]),
            (self.molecular_table, names),
        ):
            if table is not None:
                model = table.model()
                model.labels = labels
                model.headerDataChanged.emit(Qt.Orientation.Vertical, 0, len(labels) - 1)
        self.inputs_changed()

    def change_size(self, index):
        n = index + 2
        if n == self.n:
            return
        if any(any(row) for row in self.tie_table.model().rows):
            prompt = QMessageBox.question(
                self,
                "Change system size",
                "Changing system size clears the current tie-line table. Continue?",
            )
            if prompt != QMessageBox.StandardButton.Yes:
                self.size.blockSignals(True)
                self.size.setCurrentIndex(self.n - 2)
                self.size.blockSignals(False)
                return
        self.remember_model()
        self.stack.clear()
        self.n = n
        self.mass_input.setChecked(False)
        self.expected_by_T = {}
        for combo in self.expectations:
            combo.setCurrentIndex(0)
        self.endpoint_mode.setCurrentIndex(0)
        self.names[2].setVisible(n == 3)
        self.replace_ties([])
        self.replace_parameters(
            self.model_drafts.get((n, self.model_name), parameter_defaults(n, self.model_name))
        )
        self.update_test_tabs()
        self.inputs_changed()

    def remember_model(self):
        self.model_drafts[(self.n, self.model_name)] = deepcopy(self.param_table.model().rows)
        if self.molecular_table is not None:
            self.molecular_rows[: self.n] = deepcopy(self.molecular_table.model().rows)

    def change_model(self, model):
        self.remember_model()
        self.stack.clear()
        self.model_name = model
        self.replace_parameters(
            self.model_drafts.get((self.n, model), parameter_defaults(self.n, model))
        )
        self.inputs_changed()

    def state(self):
        self.remember_model()
        return dict(
            version=1,
            n=self.n,
            model=self.model_name,
            names=[f.text() for f in self.names],
            rows=self.tie_table.model().rows,
            parameters=self.param_table.model().rows,
            molecular=self.molecular_rows,
            temperature=self.temperature.text(),
            pressure=self.pressure.text(),
            percent=self.percent.isChecked(),
            mass_input=self.mass_input.isChecked(),
            correlation_roles=list(self.role_order.currentData()),
            carrier_phase=self.carrier_phase.currentData(),
            convert_to_mass=self.convert_to_mass.isChecked(),
            molar_masses=[field.text() for field in self.mass_fields],
            uncertainty=[f.text() for f in self.settings],
            kappa=self.kappa.text(),
            resolution=self.resolution.value(),
            endpoint_mode=self.endpoint_mode.currentData(),
            rounding=self.rounding.text(),
            expected=[box.currentData() for box in self.expectations],
            expected_by_T=self.expected_by_T,
            fit=self.fit,
        )

    @Slot(str)
    def set_status(self, message):
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def save(self):
        try:
            storage.save(self.session_path, self.state())
        except OSError as exc:
            self.set_status(f"Session could not be cached. {exc}")

    def reset(self):
        if (
            QMessageBox.question(
                self, "Reset session", "Clear the current data and model settings?"
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.stack.clear()
        self.model_drafts.clear()
        self.setup(defaults())
        self.save()

    def closeEvent(self, event):
        if self.job is not None:
            self.set_status("Wait for the current calculation to finish before closing.")
            event.ignore()
            return
        self.save()
        super().closeEvent(event)

    def data_signature(self):
        inputs = [
            self.components(),
            self.temperature.text(),
            self.pressure.text(),
            self.percent.isChecked(),
            self.tie_table.model().rows,
        ]
        return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode("utf-8")).hexdigest()

    def fit_matches(self):
        return bool(
            self.fit
            and not self.mass_input.isChecked()
            and self.fit.get("data_digest") == self.data_signature()
            and self.fit.get("model") == self.model_signature()
        )

    def model_signature(self):
        self.remember_model()
        return dict(
            name=self.model_name,
            parameters=deepcopy(self.param_table.model().rows),
            molecular=deepcopy(self.molecular_rows[: self.n])
            if self.model_name == "UNIQUAC"
            else [],
        )

    def refresh_fit(self):
        if not self.fit_matches():
            self.fit_label.setText("Inputs changed since the last fit." if self.fit else "")
            return
        result = self.fit["result"]
        self.fit_label.setText(
            f"Log-activity RMS: {result['initial_rms']:.4g} → {result['final_rms']:.4g}"
            f" over {result['rows']} tie-lines. Rank {result['rank']}/{len(result['free'])}.\n"
            + "\n".join(result["warnings"])
        )

    def inputs_changed(self):
        self.binary.invalidate()
        self.stability.invalidate()
        self.correlations.invalidate()
        self.refresh_fit()
        self.set_status("")
        self.cache_timer.start()

    def read_ties(self, *, empirical=False):
        self.set_status("")
        try:
            rows = tie_lines(
                self.tie_table.model().rows,
                self.n,
                self.pressure.text(),
                self.temperature.text(),
                self.percent.isChecked(),
                empirical=empirical,
            )
        except InputError as exc:
            self.tie_table.model().mark_errors(exc.cells)
            self.set_status(str(exc))
            return None
        self.tie_table.model().mark_errors({})
        return rows

    def inputs(self):
        if self.mass_input.isChecked():
            self.set_status("The activity model requires mole fractions.")
            return None
        rows = self.read_ties()
        if rows is None:
            return None
        config = self.checked_config()
        return (rows, config) if config is not None else None

    def checked_config(self):
        self.remember_model()
        try:
            config = model_config(
                self.components(),
                self.model_name,
                self.param_table.model().rows,
                self.molecular_rows,
            )
        except InputError as exc:
            self.param_table.model().mark_errors(exc.cells)
            self.set_status(str(exc))
            return None
        self.param_table.model().mark_errors({})
        return config

    def copy_parameters(self):
        config = self.checked_config()
        if config is not None:
            QApplication.clipboard().setText(tsv(config_cells(config)))

    def start_job(self, message, work, complete):
        self.workspace.setEnabled(False)
        for shortcut in self.shortcuts:
            shortcut.setEnabled(False)
        self.set_status(message)
        self.job = Calculation(work, self)
        self.on_job_result = complete
        self.job.completed.connect(self.handle_job_result)
        self.job.problem.connect(self.set_status)
        self.job.finished.connect(self.finish_job)
        self.job.start()

    @Slot(object)
    def handle_job_result(self, result):
        self.on_job_result(result)

    @Slot()
    def finish_job(self):
        self.job.deleteLater()
        self.job = None
        self.on_job_result = None
        self.workspace.setEnabled(True)
        for shortcut in self.shortcuts:
            shortcut.setEnabled(True)

    def choose_fit(self):
        inputs = self.inputs()
        if inputs is None:
            return
        rows, config = inputs
        dialog = QDialog(self)
        dialog.setWindowTitle("Choose parameters to fit")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Checked parameters are fitted. Other values are held fixed."))
        grid = QGridLayout()
        names = self.components()
        pairs, keys, headers = parameter_layout(self.n, self.model_name)
        options = {}
        previous = self.fit["result"] if self.fit else None
        same_parameters = (
            previous
            and previous["config"].get("components") == names
            and previous["config"].get("model_type") == self.model_name
        )
        for j, header in enumerate(headers, 1):
            grid.addWidget(QLabel(header), 0, j)
        for i, ((first, second), row) in enumerate(zip(pairs, keys), 1):
            grid.addWidget(QLabel(f"{names[first]} / {names[second]}"), i, 0)
            for j, key in enumerate(row, 1):
                check = QCheckBox()
                check.setChecked(
                    list(key) in previous["free"] if same_parameters else key[0] == "b"
                )
                grid.addWidget(check, i, j)
                options[key] = check
        layout.addLayout(grid)
        actions = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        actions.button(QDialogButtonBox.StandardButton.Ok).setText("Fit")
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        layout.addWidget(actions)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            free = [key for key, check in options.items() if check.isChecked()]
            self.start_job(
                "Fitting model…",
                partial(fit_parameters, rows, config, free),
                self.apply_fit,
            )

    def apply_fit(self, result):
        self.param_table.model().commit(config_cells(result["config"]), "Apply fitted parameters")
        self.fit = dict(
            data_digest=self.data_signature(), model=self.model_signature(), result=result
        )
        self.refresh_fit()
        self.set_status("Fit completed. The parameter table now contains the fitted values.")
        self.cache_timer.start()

    def show_report(self, tab, report):
        summary, table = report
        if self.fit_matches():
            summary += "\nModel parameters were fitted to these tie-lines."
        tab.show_report(summary, table)
        self.set_status("Calculation complete.")

    def run_binary(self):
        inputs = self.inputs()
        if inputs is None:
            return
        rows, config = inputs
        try:
            keys = (
                "T_expanded",
                "xI_expanded",
                "xII_expanded",
                "input_coverage_factor",
            )
            labels = (
                "Temperature uncertainty",
                "Phase I uncertainty",
                "Phase II uncertainty",
                "Input coverage factor",
            )
            config["uncertainty"] = {
                key: positive(field.text(), label)
                for key, label, field in zip(keys, labels, self.settings)
            }
            if self.percent.isChecked():
                for key in ("xI_expanded", "xII_expanded"):
                    config["uncertainty"][key] /= 100
            kappa = positive(self.kappa.text(), "κ")
        except InputError as exc:
            self.set_status(str(exc))
            return
        self.start_job(
            "Evaluating Gibbs–Duhem consistency…",
            lambda: binary_report(assess_binary_rows(rows, config, kappa)),
            partial(self.show_report, self.binary),
        )

    def run_correlations(self):
        rows = self.read_ties(empirical=True)
        if rows is None:
            return
        names = self.components()
        mass = self.mass_input.isChecked()
        try:
            masses = None
            if not mass and self.convert_to_mass.isChecked():
                masses = [
                    positive(field.text(), f"Molar mass of {name}")
                    for name, field in zip(names, self.mass_fields)
                ]
            result = correlate(
                rows,
                names,
                self.role_order.currentData(),
                basis="mass" if mass else "mole",
                molar_masses=masses,
                carrier_phase=self.carrier_phase.currentData(),
            )
        except ValueError as exc:
            self.set_status(str(exc))
            return
        self.correlations.show_report(*correlation_report(result), plot_data=result)
        self.set_status("Correlation fits complete.")

    def run_stability(self):
        inputs = self.inputs()
        if inputs is None:
            return
        rows, config = inputs
        resolution = self.resolution.value()
        mode = self.endpoint_mode.currentData()
        try:
            allowance = number(self.rounding.text()) if mode == "calculated" else 0.0
            if allowance < 0:
                raise ValueError
        except ValueError:
            self.set_status("Use a nonnegative log-activity rounding allowance.")
            return
        temperatures = {row[1] for row in rows}
        overrides = {float(t): v for t, v in self.expected_by_T.items() if float(t) in temperatures}
        expected = [box.currentData() for box in self.expectations]
        self.start_job(
            "Evaluating phase stability…",
            lambda: stability_report(
                assess_stability_rows(
                    rows,
                    config,
                    resolution,
                    input_mode=mode,
                    rounding=allowance,
                    expectations=expected,
                    expectations_by_T=overrides,
                )[0]
            ),
            partial(self.show_report, self.stability),
        )


def main():
    app = QApplication([])
    app.setApplicationName("LLizard")
    app.setOrganizationName("LLizard")
    window = MainWindow()
    window.show()
    return app.exec()
