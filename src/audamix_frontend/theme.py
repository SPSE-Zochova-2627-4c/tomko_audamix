"""All frontend colors and palette construction live here."""

from __future__ import annotations

from importlib.resources import files

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

COLORS: dict[str, dict[str, str]] = {
    "dark": {
        "background": "#02040a", "panel": "#070b16", "control": "#0d1424",
        "border": "#1f2c4a", "text": "#f2f6ff", "muted": "#93a1bf",
        "accent": "#2f6bff", "accent2": "#1b9ae0", "accent_soft": "#10285a",
        "wave": "#4a82f0", "rms": "#7cb8f0", "selection": "#17387a",
        "playhead": "#ffffff", "center": "#2a3a5c", "ruler": "#050810",
        "track_end": "#ff6b6b",
    },
    "light": {
        "background": "#f0f2f5", "panel": "#dce1e7", "control": "#ffffff",
        "border": "#a7b0bd", "text": "#182432", "muted": "#5f6b78",
        "accent": "#2c70bd", "accent2": "#1a9bdc", "accent_soft": "#bdd7f4", "wave": "#266bb6",
        "rms": "#74a4d5", "selection": "#c2d8f0", "playhead": "#1f9d3a",
        "center": "#8794a3", "ruler": "#e4e8ed", "track_end": "#bd5a2b",
    },
}


def color(theme: str, role: str) -> QColor:
    return QColor(COLORS[theme][role])


def apply_theme(app: QApplication, theme: str) -> None:
    values = COLORS[theme]
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, color(theme, "background"))
    palette.setColor(QPalette.ColorRole.WindowText, color(theme, "text"))
    palette.setColor(QPalette.ColorRole.Base, color(theme, "control"))
    palette.setColor(QPalette.ColorRole.Text, color(theme, "text"))
    palette.setColor(QPalette.ColorRole.Button, color(theme, "panel"))
    palette.setColor(QPalette.ColorRole.ButtonText, color(theme, "text"))
    palette.setColor(QPalette.ColorRole.Highlight, color(theme, "accent"))
    palette.setColor(QPalette.ColorRole.HighlightedText, color(theme, "text"))
    app.setPalette(palette)
    template = files("audamix_frontend").joinpath("resources/dark.qss").read_text(encoding="utf-8")
    for role, value in values.items():
        template = template.replace(f"@{role}@", value)
    app.setStyleSheet(template)
