"""Linked transformed-coordinate and residual plots for one isothermal fit."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

AXES = {
    "Bachman": ("v / u", "v"),
    "Othmer–Tobias": ("ln[(1 − u) / u]", "ln[(1 − v) / v]"),
    "Hand": ("ln(t / v)", "ln(s / u)"),
}
INK = QColor("#243a52")
BLUE = QColor("#225bb5")
TEAL = QColor("#007468")
GRID = QColor("#dae2e9")


def limits(values):
    lo, hi = min(values), max(values)
    if lo == hi:
        pad = max(abs(lo) * 0.05, 0.01)
        return lo - pad, hi + pad
    return lo, hi


class FitCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(570, 360)
        self.targets = []
        self.selected = None

    def set_fit(self, fit):
        self.points = sorted((p for p in fit.points if not p.excluded), key=lambda p: p.x)
        self.x_label, self.y_label = AXES[fit.equation]
        self.targets.clear()
        self.selected = None
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        point = next((p for xy, p in self.targets if (xy - pos).manhattanLength() <= 10), None)
        if point is self.selected:
            return
        self.selected = point
        if point:
            text = f"Row {point.row}    X = {point.x:.8g}    Y = {point.y:.8g}"
            if point.fitted is not None:
                text += f"\nFitted Y = {point.fitted:.8g}    Residual = {point.residual:.8g}"
            QToolTip.showText(event.globalPosition().toPoint(), text, self)
        else:
            QToolTip.hideText()
        self.update()

    def leaveEvent(self, event):
        self.selected = None
        self.update()

    def paintEvent(self, event):
        self.targets.clear()
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), Qt.GlobalColor.white)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(INK)
            if not self.points:
                painter.drawText(
                    self.rect(), Qt.AlignmentFlag.AlignCenter, "No usable observations"
                )
                return
            xmin, xmax = limits([p.x for p in self.points])
            metrics = painter.fontMetrics()
            h = metrics.height()
            label_width = metrics.horizontalAdvance("−0.0000e−00")
            left, right = label_width + 14, self.width() - label_width / 2 - 8
            split = self.height() * 0.54

            def x(value):
                return left + (value - xmin) / (xmax - xmin) * (right - left)

            def panel(title, top, bottom, low, high, ticks):
                def y(value):
                    return bottom - (value - low) / (high - low) * (bottom - top)

                painter.setPen(INK)
                painter.drawText(QPointF(left, top - h), title)
                for i in range(ticks + 1):
                    v = low + (high - low) * (i / ticks)
                    level = y(v)
                    painter.setPen(GRID)
                    painter.drawLine(QPointF(left, level), QPointF(right, level))
                    painter.setPen(INK)
                    painter.drawText(
                        QRectF(0, level - h, left - 10, 2 * h),
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                        f"{v:.4g}",
                    )
                for i in range(5):
                    col = left + (right - left) * i / 4
                    painter.setPen(GRID)
                    painter.drawLine(QPointF(col, top), QPointF(col, bottom))
                return y

            def dot(point, level):
                xy = QPointF(x(point.x), level)
                self.targets.append((xy, point))
                active = self.selected is point
                painter.setBrush(INK if active else TEAL)
                painter.setPen(QPen(Qt.GlobalColor.white, 1))
                radius = 6 if active else 4.5
                painter.drawEllipse(xy, radius, radius)

            first, last = self.points[0], self.points[-1]
            fitted = first.fitted is not None
            values = [p.y for p in self.points]
            if fitted:
                values.extend([first.fitted, last.fitted])
            title = f"Y = {self.y_label}     ·     Observations" + (
                " and fitted line" if fitted else ""
            )
            y = panel(title, 2.5 * h, split - h, *limits(values), 4)
            if fitted:
                painter.setPen(QPen(BLUE, 2))
                painter.drawLine(QPointF(left, y(first.fitted)), QPointF(right, y(last.fitted)))
            for p in self.points:
                dot(p, y(p.y))

            bottom = self.height() - 3.5 * h
            if fitted:
                bound = max(abs(p.residual) for p in self.points) or 0.01
                residual = panel(
                    "Residual   ·   Y − fitted Y", split + 2.5 * h, bottom, -bound, bound, 2
                )
                painter.setPen(QPen(INK, 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(left, residual(0)), QPointF(right, residual(0)))
                for p in self.points:
                    dot(p, residual(p.residual))
            else:
                painter.setPen(INK)
                painter.drawText(
                    QPointF(left, split + 3 * h), "Residuals unavailable without a fit."
                )

            painter.setPen(INK)
            for i in range(5):
                v = xmin + (xmax - xmin) * (i / 4)
                painter.drawText(
                    QRectF(x(v) - label_width / 2, bottom + 4, label_width, 1.5 * h),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{v:.4g}",
                )
            painter.drawText(
                QRectF(left, bottom + 1.6 * h, right - left, 1.6 * h),
                Qt.AlignmentFlag.AlignCenter,
                f"X = {self.x_label}",
            )


class CorrelationPlots(QDialog):
    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tie-line plots")
        self.resize(800, 670)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.selector = QComboBox()
        for fit in result.fits:
            self.selector.addItem(
                f"{fit.equation}   ·   {fit.temperature:g} K   ·   {fit.pressure:g} kPa"
            )
        controls.addWidget(self.selector)
        controls.addStretch()
        controls.addWidget(
            QLabel(f"{result.basis.capitalize()} fractions   ·   Hover over a point for its row")
        )
        roles = QLabel(
            f"u and v are the fractions of {result.carrier} and {result.solvent} in their assigned phases. "
            f"s and t are the respective {result.solute} fractions."
        )
        roles.setTextFormat(Qt.TextFormat.PlainText)
        roles.setWordWrap(True)
        layout.addWidget(roles)
        self.canvas = FitCanvas()
        layout.addWidget(self.canvas, 1)
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        def select(index):
            fit = result.fits[index]
            self.canvas.set_fit(fit)
            line = f"{fit.n}/{len(fit.points)} rows"
            if fit.slope is not None:
                r2 = "undefined" if fit.r_squared is None else f"{fit.r_squared:.6g}"
                line += f"    A = {fit.intercept:.6g}    B = {fit.slope:.6g}    R² = {r2}    RMSE = {fit.rmse:.6g}"
            self.details.setText(line + "    " + fit.note)

        self.selector.currentIndexChanged.connect(select)
        select(0)
