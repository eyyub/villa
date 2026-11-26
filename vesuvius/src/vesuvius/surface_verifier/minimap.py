"""A small map of the whole segment with the current view marked on it (Qt widget).

The map is a coarse picture of the flattened segment; a rectangle shows the area
on screen (2D) or the box being rendered (3D), and a cross the view's centre.
Clicking or dragging on the map
picks a place: the widget emits ``picked(row, col)`` in full-resolution surface
pixels and the viewer moves there.
"""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QPointF, QRectF, QSize, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen
from qtpy.QtWidgets import QSizePolicy, QWidget

from .data import Region

MIN_MARK = 8.0  # widget pixels: the view's rectangle is never drawn smaller
MARK_COLOR = "#ffd400"


class MiniMap(QWidget):
    """The segment's overview with the current view's rectangle."""

    picked = Signal(float, float)  # row, col in full-resolution surface pixels

    def __init__(self, extent: Region, parent=None) -> None:
        super().__init__(parent)
        self.extent = extent  # what the map covers: the whole segment
        self.view: Region | None = None
        self.focus: tuple[float, float] | None = None
        self.message = "loading the map ..."
        self._image: QImage | None = None
        self._pixels: np.ndarray | None = None  # keeps the image's memory alive
        self._image_region = extent
        self.setMinimumSize(140, 140)
        self.setMaximumHeight(340)  # the controls below need the rest of the dock
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # a click here leaves the keyboard with the canvas
        self.setToolTip("where the view is in the segment; click or drag to go there")

    def sizeHint(self) -> QSize:
        return QSize(260, 260)

    # -- content ----------------------------------------------------------------------

    def set_image(self, gray: np.ndarray, region: Region) -> None:
        """Show ``gray`` ((rows, cols) uint8), which pictures ``region`` of the segment."""
        self._pixels = np.ascontiguousarray(gray, dtype=np.uint8)
        rows, cols = self._pixels.shape
        self._image = QImage(self._pixels.data, cols, rows, cols, QImage.Format.Format_Grayscale8)
        self._image_region = region
        self.message = ""
        self.update()

    def set_message(self, text: str) -> None:
        self.message = text
        self.update()

    def set_view(self, region: Region | None, focus: tuple[float, float] | None = None) -> None:
        """Mark ``region`` (full-resolution surface pixels) as the current view.

        The cross is drawn at ``focus`` (row, col), or at the region's centre without one.
        """
        if region != self.view or focus != self.focus:
            self.view, self.focus = region, focus
            self.update()

    # -- geometry ---------------------------------------------------------------------

    def map_rect(self) -> QRectF:
        """Where the segment is drawn in the widget: as large as fits, in proportion, centred."""
        width, height = float(self.width()), float(self.height())
        scale = min(width / self.extent.width, height / self.extent.height)
        w, h = self.extent.width * scale, self.extent.height * scale
        return QRectF((width - w) / 2.0, (height - h) / 2.0, w, h)

    def to_widget(self, row: float, col: float) -> tuple[float, float]:
        """Widget (x, y) of a surface pixel."""
        rect = self.map_rect()
        x = rect.x() + (col - self.extent.col) / self.extent.width * rect.width()
        y = rect.y() + (row - self.extent.row) / self.extent.height * rect.height()
        return x, y

    def to_surface(self, x: float, y: float) -> tuple[float, float]:
        """Surface (row, col) under a widget position, clamped to the segment."""
        rect = self.map_rect()
        col = self.extent.col + (x - rect.x()) / rect.width() * self.extent.width
        row = self.extent.row + (y - rect.y()) / rect.height() * self.extent.height
        r0, c0, r1, c1 = self.extent.bounds
        return float(min(max(row, r0), r1)), float(min(max(col, c0), c1))

    def mark_rect(self) -> QRectF | None:
        """The view's rectangle in the widget, at least ``MIN_MARK`` a side so it stays visible."""
        if self.view is None:
            return None
        r0, c0, r1, c1 = self.view.bounds
        x0, y0 = self.to_widget(r0, c0)
        x1, y1 = self.to_widget(r1, c1)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        w, h = max(x1 - x0, MIN_MARK), max(y1 - y0, MIN_MARK)
        return QRectF(cx - w / 2.0, cy - h / 2.0, w, h)

    def cross_point(self) -> QPointF | None:
        """Where the cross is drawn: the focus (kept on the map), or the rectangle's centre."""
        mark = self.mark_rect()
        if mark is None:
            return None
        if self.focus is None:
            return mark.center()
        r0, c0, r1, c1 = self.extent.bounds
        x, y = self.to_widget(min(max(self.focus[0], r0), r1), min(max(self.focus[1], c0), c1))
        return QPointF(x, y)

    # -- Qt ---------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101010"))
        rect = self.map_rect()
        if self._image is not None:
            r0, c0 = self._image_region.row, self._image_region.col
            x0, y0 = self.to_widget(r0, c0)
            x1, y1 = self.to_widget(r0 + self._image_region.height, c0 + self._image_region.width)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setClipRect(rect)
            painter.drawImage(QRectF(x0, y0, x1 - x0, y1 - y0), self._image)
            painter.setClipping(False)
        painter.setPen(QPen(QColor("#505050"), 1))
        painter.drawRect(rect)
        if self.message:
            painter.setPen(QColor("#c0c0c0"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
        mark = self.mark_rect()
        if mark is not None:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(QPen(QColor("#000000"), 4))  # a dark edge keeps it readable on bright papyrus
            painter.drawRect(mark)
            painter.setPen(QPen(QColor(MARK_COLOR), 2))
            painter.drawRect(mark)
            center = self.cross_point()
            painter.drawLine(QPointF(center.x() - 3, center.y()), QPointF(center.x() + 3, center.y()))
            painter.drawLine(QPointF(center.x(), center.y() - 3), QPointF(center.x(), center.y() + 3))
        painter.end()

    def _pick(self, event) -> None:
        position = event.position() if hasattr(event, "position") else event.pos()
        row, col = self.to_surface(position.x(), position.y())
        self.picked.emit(row, col)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pick(event)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._pick(event)
