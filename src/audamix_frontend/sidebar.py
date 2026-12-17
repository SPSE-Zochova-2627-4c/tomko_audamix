"""Effect icons and plain-language task cards. Each one just mirrors QActions of the main window."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup,
    QGridLayout,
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

from .toolbar import make_icon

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
    "ai_declip": ("AI Declip (speech only)", "Regenerates the voice, ruins music"),
    "generate_tone": ("Tone", "A beep at a pitch you choose"),
    "generate_silence": ("Silence", "An empty gap"),
    "generate_noise": ("Noise", "Static, for testing"),
    "statistics": ("Sound report", "Loudness, peaks and clipping"),
    "spectrogram": ("Show pitch picture", "Switch between wave and spectrogram"),
}
AI_HINT = "Runs on your computer, can be slow"
COLUMNS = 4  # effect icons per row


class EffectButton(QPushButton):
    """Shows only an icon; its words are in the tooltip and the accessible name."""

    def __init__(self, icon: str, theme: str, title: str, hint: str, extra: str = "") -> None:
        super().__init__()
        self.icon_name = icon
        self.setObjectName("effect")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(30, 30))
        self.setFixedSize(60, 54)
        self.setToolTip("\n".join(dict.fromkeys(line for line in (title, hint, extra) if line)))
        self.setAccessibleName(title)
        self.setAccessibleDescription(hint)
        self.set_theme(theme)

    def set_theme(self, theme: str) -> None:
        self.setIcon(make_icon(self.icon_name, theme, 30))


class Card(EffectButton):
    """One effect."""

    def __init__(self, action: QAction, theme: str, title: str, hint: str) -> None:
        super().__init__(action.objectName(), theme, title, hint, action.text().rstrip("…"))
        self.action = action
        self.clicked.connect(action.trigger)
        action.changed.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        self.setEnabled(self.action.isEnabled())


class TextCard(QPushButton):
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


class MenuCard(EffectButton):
    """Opens a small menu of related actions instead of triggering one."""

    def __init__(self, icon: str, theme: str, title: str, hint: str,
                 steps: list[tuple[str, QAction]]) -> None:
        super().__init__(icon, theme, title, hint)
        self.steps = steps
        menu = QMenu(self)
        self._entries = []
        for text, action in steps:
            entry = menu.addAction(text)
            entry.triggered.connect(action.trigger)
            action.changed.connect(self._sync)
            self._entries.append(entry)
        self.setMenu(menu)
        arrow = QLabel("▾", self)
        arrow.setObjectName("cardHint")
        arrow.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        arrow.move(46, 34)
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


def _card(layout: QVBoxLayout, commands: dict[str, QAction], name: str) -> None:
    title, hint = PLAIN[name]
    layout.addWidget(TextCard(commands[name], title, hint))


class SectionToggle(QPushButton):
    """A section heading that shows or hides the body under it."""

    def __init__(self, title: str, body: QWidget, is_open: bool) -> None:
        super().__init__()
        self.title = title
        self.body = body
        self.setObjectName("sectionToggle")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(title)
        self.toggled.connect(self._show_body)
        self.setChecked(is_open)
        self._show_body(is_open)

    def _show_body(self, is_open: bool) -> None:
        self.setText(f"{'▾' if is_open else '▸'}  {self.title.upper()}")
        self.body.setVisible(is_open)


def _effect_section(layout: QVBoxLayout, title: str, buttons: list[EffectButton],
                    is_open: bool = False) -> None:
    body = QWidget(layout.parentWidget())  # with a parent, showing it never opens a separate window
    grid = QGridLayout(body)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(6)
    grid.setColumnStretch(COLUMNS, 1)  # spare width goes to the right, so all rows line up
    for index, button in enumerate(buttons):
        grid.addWidget(button, index // COLUMNS, index % COLUMNS)
    layout.addWidget(SectionToggle(title, body, is_open))
    layout.addWidget(body)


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


def build_sidebar(commands: dict[str, QAction], theme: str) -> tuple[QWidget, list[EffectButton]]:
    def effect(name: str, ai: bool = False) -> EffectButton:
        if name == "normalize":
            return MenuCard(name, theme, "Normalize", "Match a peak or a loudness level",
                            [("Peak level (dBFS)…", commands["normalize"]),
                             ("Loudness (LUFS)…", commands["loudness_normalize"])])
        title, hint = PLAIN[name] if name in PLAIN else (SPECS[name].title, "")
        return Card(commands[name], theme, title, AI_HINT if ai else hint)

    def effects(layout: QVBoxLayout) -> None:
        hiss = MenuCard("noise_reduce", theme, "Remove hiss", "Two steps: learn it, then remove it",
                        [("Step 1: Learn the hiss (select only hiss)", commands["noise_profile"]),
                         ("Step 2: Remove the hiss (select the sound)", commands["noise_reduce"])])
        _effect_section(layout, "Quick fixes",
                        [effect("gain"), effect("classical_denoise"), hiss,
                         effect("highpass"), effect("lowpass"), effect("bandpass")], is_open=True)
        groups: dict[str, list[str]] = {}
        for name, spec in SPECS.items():
            groups.setdefault(spec.group, []).append(name)
        groups[AI_GROUP].append("ai_declip")  # own backend path, not in SPECS
        groups["Volume and Compression"].remove("loudness_normalize")  # shares the Normalize button
        for group, names in groups.items():
            _effect_section(layout, "AI repair" if group == AI_GROUP else group,
                            [effect(name, group == AI_GROUP) for name in names])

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
    return root, root.findChildren(EffectButton)
