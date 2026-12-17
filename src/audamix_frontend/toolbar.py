"""Icon toolbar (Audacity-style groups). Its icons are drawn in code; effect icons are SVG files."""

from __future__ import annotations

from importlib.resources import files
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QWidget

from .theme import color

# (icon, plain-language tooltip) per action name; None draws a gap between groups.
GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("skip_start", "Go to the start"), ("play", "Play"), ("pause", "Pause"), ("stop", "Stop"),
     ("record", "Record from the microphone"),
     ("skip_end", "Go to the end"), ("loop", "Repeat")),
    (("cut", "Cut the selection"), ("copy", "Copy the selection"), ("paste", "Paste at the cursor"),
     ("delete", "Delete the selection"), ("trim", "Keep only the selection"),
     ("silence", "Make the selection silent"), ("fade_in", "Fade in"), ("fade_out", "Fade out")),
    (("undo", "Undo"), ("redo", "Redo"), ("compare", "Compare: before or after the last change")),
    (("zoom_out", "Zoom out"), ("zoom_in", "Zoom in"), ("fit_project", "Show the whole track")),
)


# Primitives on a 24x24 grid: ("p", points) polygon, ("l", points) polyline, ("r", x, y, w, h, radius),
# ("e", x, y, w, h) ellipse, ("a", x, y, w, h, start, span) arc, ("s", x1, y1, x2, y2) line.
Prim = tuple[Any, ...]
FILLED = {"record", "play", "pause", "stop", "skip_start", "skip_end"}
MIRRORED = {"fade_out": "fade_in", "redo": "undo"}
SHAPES: dict[str, list[Prim]] = {
    "play": [("p", [(7, 4), (20, 12), (7, 20)])],
    "pause": [("r", 6, 4, 4, 16, 1), ("r", 14, 4, 4, 16, 1)],
    "stop": [("r", 5, 5, 14, 14, 2)],
    "record": [("e", 5, 5, 14, 14)],
    "skip_start": [("r", 4, 5, 3, 14, 0), ("p", [(20, 5), (20, 19), (9, 12)])],
    "skip_end": [("r", 17, 5, 3, 14, 0), ("p", [(4, 5), (4, 19), (15, 12)])],
    "loop": [("a", 4, 4, 16, 16, 40, 280), ("p", [(21, 3), (21, 9), (15, 8)])],
    "cut": [("e", 3, 14, 6, 6), ("e", 15, 14, 6, 6), ("s", 7, 14, 17, 3), ("s", 17, 14, 7, 3)],
    "copy": [("r", 9, 9, 11, 11, 2), ("l", [(5, 15), (4, 15), (4, 4), (15, 4), (15, 5)])],
    "paste": [("r", 5, 5, 14, 16, 2), ("r", 9, 3, 6, 4, 1), ("s", 8, 12, 16, 12), ("s", 8, 16, 13, 16)],
    "delete": [("s", 4, 7, 20, 7), ("l", [(9, 7), (9, 4), (15, 4), (15, 7)]),
               ("p", [(6, 7), (7, 20), (17, 20), (18, 7)]), ("s", 10, 11, 10, 16), ("s", 14, 11, 14, 16)],
    "trim": [("l", [(8, 4), (4, 4), (4, 20), (8, 20)]), ("l", [(16, 4), (20, 4), (20, 20), (16, 20)]),
             ("s", 9, 9, 9, 15), ("s", 12, 6, 12, 18), ("s", 15, 9, 15, 15)],
    "silence": [("p", [(3, 9), (7, 9), (12, 5), (12, 19), (7, 15), (3, 15)]),
                ("s", 16, 9, 21, 15), ("s", 21, 9, 16, 15)],
    "fade_in": [("s", 3, 19, 21, 19), ("s", 6, 19, 6, 16), ("s", 10, 19, 10, 13),
                ("s", 14, 19, 14, 10), ("s", 18, 19, 18, 6)],
    "undo": [("l", [(9, 5), (4, 10), (9, 15)]), ("a", 4, 8, 16, 12, 90, -180), ("s", 4, 10, 12, 10)],
    "compare": [("s", 12, 3, 12, 21), ("s", 4, 10, 4, 14), ("s", 8, 8, 8, 16),
                ("s", 16, 5, 16, 19), ("s", 20, 8, 20, 16)],
    "zoom_in": [("e", 4, 4, 12, 12), ("s", 14, 14, 20, 20), ("s", 7, 10, 13, 10), ("s", 10, 7, 10, 13)],
    "zoom_out": [("e", 4, 4, 12, 12), ("s", 14, 14, 20, 20), ("s", 7, 10, 13, 10)],
    "fit_project": [("l", [(4, 9), (4, 4), (9, 4)]), ("l", [(15, 4), (20, 4), (20, 9)]),
                    ("l", [(20, 15), (20, 20), (15, 20)]), ("l", [(9, 20), (4, 20), (4, 15)]),
                    ("r", 9, 9, 6, 6, 1)],
}


def _draw(p: QPainter, prims: list[Prim]) -> None:
    for kind, *a in prims:
        if kind in ("p", "l"):
            points = QPolygonF([QPointF(x, y) for x, y in a[0]])
            p.drawPolygon(points) if kind == "p" else p.drawPolyline(points)
        elif kind == "r":
            p.drawRoundedRect(QRectF(*a[:4]), a[4], a[4])
        elif kind == "e":
            p.drawEllipse(QRectF(*a))
        elif kind == "a":
            p.drawArc(QRectF(*a[:4]), a[4] * 16, a[5] * 16)
        else:
            p.drawLine(QPointF(a[0], a[1]), QPointF(a[2], a[3]))


def _render(name: str, tint: QColor, size: int = 22) -> QPixmap:
    scale = 2  # drawn at 2x so it stays sharp on high-DPI screens
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size * scale / 24, size * scale / 24)
    if name not in SHAPES and name not in MIRRORED:
        svg = files("audamix_frontend").joinpath(f"resources/effects/{name}.svg").read_text(encoding="utf-8")
        QSvgRenderer(svg.replace("currentColor", tint.name()).encode()).render(painter, QRectF(0, 0, 24, 24))
        painter.end()
        pixmap.setDevicePixelRatio(scale)
        return pixmap
    pen = QPen(tint, 2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(tint if name in FILLED else Qt.BrushStyle.NoBrush)
    if name in MIRRORED:
        painter.translate(24, 0)
        painter.scale(-1, 1)
    _draw(painter, SHAPES[MIRRORED.get(name, name)])
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def make_icon(name: str, theme: str, size: int = 22) -> QIcon:
    icon = QIcon()
    white = QColor("#ffffff")
    solid = name == "play"  # sits on the gradient button, so it is white in every theme
    normal = white if solid else color(theme, "track_end" if name == "record" else "text")
    icon.addPixmap(_render(name, normal, size), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_render(name, white, size), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(_render(name, color(theme, "muted"), size), QIcon.Mode.Disabled)
    return icon


class IconButton(QPushButton):
    def __init__(self, action: QAction, name: str, tip: str, theme: str) -> None:
        super().__init__()
        self.name = name
        self.setObjectName("iconPlay" if name == "play" else "icon")
        self.setCheckable(action.isCheckable())
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(22, 22))
        shortcut = action.shortcut().toString()
        self.setToolTip(f"{tip}  ({shortcut})" if shortcut else tip)
        self.setAccessibleName(tip)
        self.clicked.connect(action.trigger)
        action.changed.connect(lambda: self._sync(action))
        self._sync(action)
        self.set_theme(theme)

    def _sync(self, action: QAction) -> None:
        self.setEnabled(action.isEnabled())
        if self.isCheckable():
            self.setChecked(action.isChecked())

    def set_theme(self, theme: str) -> None:
        self.setIcon(make_icon(self.name, theme))


def build_toolbar(commands: dict[str, QAction], meter: QWidget,
                  theme: str) -> tuple[QWidget, list[IconButton]]:
    bar = QWidget()
    bar.setObjectName("toolbar")
    row = QHBoxLayout(bar)
    row.setContentsMargins(20, 8, 20, 8)
    row.setSpacing(12)
    buttons: list[IconButton] = []
    for group in GROUPS:
        frame = QFrame()
        frame.setObjectName("group")
        inner = QHBoxLayout(frame)
        inner.setContentsMargins(6, 4, 6, 4)
        inner.setSpacing(2)
        for name, tip in group:
            button = IconButton(commands[name], name, tip, theme)
            buttons.append(button)
            inner.addWidget(button)
        row.addWidget(frame)
    row.addStretch()
    row.addWidget(meter)
    return bar, buttons
