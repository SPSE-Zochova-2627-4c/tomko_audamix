"""Plain-language task cards. Every card just mirrors one QAction of the main window."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from audamix.dsp.effects import AI_GROUP, SPECS

# action name -> (everyday title, one-line hint)
PLAIN: dict[str, tuple[str, str]] = {
    "add_label": ("Add a note", "Mark the selected part with text"),
    "remove_labels": ("Remove notes", "In the selected part"),
    "export_labels": ("Save notes to a file", "A text file with start, end and text"),
    "gain": ("Louder or quieter", "Change the volume"),
    "classical_denoise": ("Remove clicks", "Smooths clicks and crackle"),
    "highpass": ("Cut low rumble", "Removes deep humming"),
    "lowpass": ("Cut harsh highs", "Makes the sound softer"),
    "bandpass": ("Keep only a range", "Keeps one band of pitches"),
    "ai_declip": ("Repair distorted sound", "Fixes sound that was too loud"),
    "generate_tone": ("Tone", "A beep at a pitch you choose"),
    "generate_silence": ("Silence", "An empty gap"),
    "generate_noise": ("Noise", "Static, for testing"),
    "statistics": ("Sound report", "Loudness, peaks and clipping"),
    "spectrogram": ("Show pitch picture", "Switch between wave and spectrogram"),
}
AI_HINT = "Runs on your computer, can be slow"


class Card(QPushButton):
    def __init__(self, action: QAction, title: str, hint: str = "") -> None:
        super().__init__()
        self.action = action
        self.setObjectName("card")
        self.setCheckable(action.isCheckable())
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        shortcut = action.shortcut().toString()
        self.setToolTip(action.text().rstrip("…") + (f"  ({shortcut})" if shortcut else ""))
        self.setMinimumHeight(56 if hint else 42)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(0)
        for text, name in ((title, "cardTitle"), (hint, "cardHint")):
            if text:
                label = QLabel(text)
                label.setObjectName(name)
                label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                layout.addWidget(label)
        self.clicked.connect(action.trigger)
        action.changed.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        self.setEnabled(self.action.isEnabled())
        if self.isCheckable():
            self.setChecked(self.action.isChecked())


class MenuCard(QPushButton):
    """A card that opens a small menu of related actions instead of triggering one."""

    def __init__(self, title: str, hint: str, steps: list[tuple[str, QAction]]) -> None:
        super().__init__()
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(56)
        self.steps = steps
        self._menu = QMenu(self)
        self._entries = []
        for text, action in steps:
            entry = self._menu.addAction(text)
            entry.triggered.connect(action.trigger)
            action.changed.connect(self._sync)
            self._entries.append(entry)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(0)
        head = QHBoxLayout()
        for text, name in ((title, "cardTitle"), ("›", "cardTitle")):
            label = QLabel(text)
            label.setObjectName(name)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            head.addWidget(label)
            if name == "cardTitle" and text == title:
                head.addStretch()
        layout.addLayout(head)
        sub = QLabel(hint)
        sub.setObjectName("cardHint")
        sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(sub)
        self.clicked.connect(lambda: self._menu.exec(self.mapToGlobal(self.rect().bottomLeft())))
        self._sync()

    def _sync(self) -> None:
        for entry, (_, action) in zip(self._entries, self.steps, strict=True):
            entry.setEnabled(action.isEnabled())
        self.setEnabled(any(action.isEnabled() for _, action in self.steps))


def bind(action: QAction, text: str, object_name: str = "") -> QPushButton:
    """A plain button that mirrors one action (click, enabled, checked)."""
    button = QPushButton(text)
    button.setObjectName(object_name)
    button.setCheckable(action.isCheckable())
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    shortcut = action.shortcut().toString()
    button.setToolTip(action.text().rstrip("…") + (f"  ({shortcut})" if shortcut else ""))
    button.clicked.connect(action.trigger)

    def sync() -> None:
        button.setEnabled(action.isEnabled())
        if button.isCheckable():
            button.setChecked(action.isChecked())

    action.changed.connect(sync)
    sync()
    return button


def _section(layout: QVBoxLayout, title: str) -> None:
    label = QLabel(title.upper())
    label.setObjectName("section")
    layout.addSpacing(10)
    layout.addWidget(label)


def _card(layout: QVBoxLayout, commands: dict[str, QAction], name: str,
          title: str = "", hint: str = "") -> None:
    plain = PLAIN.get(name, ("", ""))
    layout.addWidget(Card(commands[name], title or plain[0] or commands[name].text().rstrip("…"),
                          hint or plain[1]))


def _page(build: object) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    body = QWidget()
    layout = QVBoxLayout(body)
    layout.setContentsMargins(12, 0, 12, 12)
    layout.setSpacing(6)
    build(layout)  # type: ignore[operator]
    layout.addStretch()
    area.setWidget(body)
    return area


def build_sidebar(commands: dict[str, QAction]) -> QWidget:
    def effects(layout: QVBoxLayout) -> None:
        _section(layout, "Quick fixes")
        for name in ("gain", "classical_denoise"):
            _card(layout, commands, name)
        layout.addWidget(MenuCard("Remove hiss", "Two steps: learn it, then remove it",
                                  [("Step 1: Learn the hiss (select only hiss)", commands["noise_profile"]),
                                   ("Step 2: Remove the hiss (select the sound)", commands["noise_reduce"])]))
        for name in ("highpass", "lowpass", "bandpass"):
            _card(layout, commands, name)
        groups: dict[str, list[str]] = {}
        for name, spec in SPECS.items():
            groups.setdefault(spec.group, []).append(name)
        groups[AI_GROUP].append("ai_declip")  # own backend path, not in SPECS
        for group, names in groups.items():
            _section(layout, "AI repair" if group == AI_GROUP else group)
            for name in names:
                if name == "loudness_normalize":
                    continue  # shares the Normalize card
                if name == "normalize":
                    layout.addWidget(MenuCard(
                        "Normalize", "Match a peak or a loudness level",
                        [("Peak level (dBFS)…", commands["normalize"]),
                         ("Loudness (LUFS)…", commands["loudness_normalize"])]))
                    continue
                title = "" if name == "ai_declip" else SPECS[name].title
                _card(layout, commands, name, title, AI_HINT if group == AI_GROUP else "")

    def add(layout: QVBoxLayout) -> None:
        _section(layout, "Insert at the cursor")
        for name in ("generate_tone", "generate_silence", "generate_noise"):
            _card(layout, commands, name)
        _section(layout, "Notes")
        for name in ("add_label", "remove_labels", "export_labels"):
            _card(layout, commands, name)
        _section(layout, "Look at your sound")
        for name in ("statistics", "spectrogram"):
            _card(layout, commands, name)

    root = QWidget()
    root.setObjectName("sidebar")
    root.setFixedWidth(300)
    outer = QVBoxLayout(root)
    outer.setContentsMargins(0, 12, 0, 0)
    tabs = QHBoxLayout()
    tabs.setContentsMargins(12, 0, 12, 4)
    tabs.setSpacing(6)
    stack = QStackedWidget()
    group = QButtonGroup(root)
    for index, (title, builder) in enumerate((("Effects", effects), ("Add", add))):
        button = QPushButton(title)
        button.setObjectName("tab")
        button.setCheckable(True)
        button.setChecked(index == 0)
        group.addButton(button, index)
        tabs.addWidget(button)
        stack.addWidget(_page(builder))
    group.idClicked.connect(stack.setCurrentIndex)
    outer.addLayout(tabs)
    outer.addWidget(stack, 1)
    return root
