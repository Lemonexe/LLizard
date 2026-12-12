"""Desktop tests run without a display and isolate the user's session."""

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from llizard import storage
from llizard.app import MainWindow
from llizard.correlation_plots import CorrelationPlots


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(storage, "state_path", lambda: tmp_path / "session.json")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.size.setCurrentIndex(1)
    window.temperature.setText("298")
    window.tabs.setCurrentWidget(window.correlations)
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()


def test_plots_selection_hover_and_invalidation(desktop):
    tab = desktop.correlations
    assert not tab.plots.isEnabled()
    desktop.mass_input.setChecked(True)
    desktop.tie_table.paste(
        ".8\t.15\t.05\t.02\t.08\t.9\n"
        ".7\t.20\t.10\t.08\t.12\t.8\n"
        ".65\t.23\t.12\t.10\t.21\t.69\n"
        ".95\t0\t.05\t.02\t0\t.98\t310"
    )
    desktop.run_correlations()
    assert tab.plots.isEnabled()
    tab.plots.click()
    QApplication.processEvents()
    dialog = tab.findChild(CorrelationPlots)
    assert dialog.selector.count() == 6
    canvas = dialog.canvas
    for i in range(3):
        dialog.selector.setCurrentIndex(i)
        assert not canvas.grab().isNull()
        assert len(canvas.targets) == 6
        for (upper, p), (lower, q) in zip(canvas.targets[:3], canvas.targets[3:]):
            assert p is q and upper.x() == lower.x() and upper.y() < lower.y()
    pos, point = canvas.targets[-1]
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        pos,
        canvas.mapToGlobal(pos),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(canvas, event)
    assert canvas.selected is point
    dialog.selector.setCurrentIndex(3)
    canvas.grab()
    assert len(canvas.targets) == 1
    assert "Need at least two" in dialog.details.text()
    dialog.selector.setCurrentIndex(5)
    canvas.grab()
    assert not canvas.targets and "0/1" in dialog.details.text()
    dialog.close()
    desktop.carrier_phase.setCurrentIndex(2)
    assert not tab.plots.isEnabled() and tab.plot_data is None
    assert not tab.copy_points.isEnabled()
    desktop.run_correlations()
    assert "Fixed carrier phase II" in tab.summary
    desktop.save()
    assert storage.load(desktop.session_path)[0]["carrier_phase"] == "II"
    restored = MainWindow()
    assert restored.carrier_phase.currentData() == "II"
    restored.close()
