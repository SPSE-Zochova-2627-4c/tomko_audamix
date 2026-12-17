"""Audamix's Qt Widgets main window."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QSlider,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from audamix.data.audio_data import SUPPORTED_AUDIO_EXTENSIONS
from audamix.dsp.effects import SPECS as EFFECT_SPECS
from audamix.dsp.effects import EffectSpec

from .dialogs import (
    AI_SPEEDS,
    TOOL_CHECKS,
    TOOL_SPECS,
    EffectDialog,
    GenerateDialog,
    PreferencesDialog,
    format_statistics,
)
from .export_dialog import ExportDialog
from .model import SUPPORTED_AUDIO_FILTER, ProjectModel, TrackSnapshot, Transport
from .real_backend import AudioProject, AudioTransport
from .recorder import Recorder
from .sidebar import bind, build_sidebar
from .theme import apply_theme
from .toolbar import build_toolbar
from .widgets import (
    AXIS_WIDTH,
    LabelTrack,
    LevelMeter,
    SelectionBar,
    TimelineRuler,
    ViewState,
    WaveformView,
)

# Actions that need a non-empty selection / that change the audio structure.
SELECTION_EDITS = ("cut", "copy", "delete", "trim", "silence", "fade_in", "fade_out")
EFFECT_NAMES = ("gain", "lowpass", "highpass", "bandpass", "classical_denoise", "noise_profile",
                "noise_reduce", *EFFECT_SPECS)
LIVE_SECONDS = 10.0  # how much of a running recording is visible
GENERATORS = ("tone", "silence", "noise")


class EffectThread(QThread):
    result = Signal(bool, str)

    def __init__(self, project: ProjectModel, name: str, parameters: dict[str, float],
                 clip_mode: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._project = project
        self._name = name
        self._parameters = parameters
        self._clip_mode = clip_mode

    def run(self) -> None:
        self.result.emit(*self._project.apply_effect(self._name, self._parameters, self._clip_mode))


class MainWindow(QMainWindow):
    def __init__(self, project: ProjectModel | None = None, transport: Transport | None = None,
                 settings: QSettings | None = None) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.project: ProjectModel = project if project is not None else AudioProject()
        self.transport: Transport = transport if transport is not None else AudioTransport(self)
        self.settings = settings if settings is not None else QSettings("Audamix", "Frontend")
        self.theme = str(self.settings.value("theme", "dark"))
        if self.theme not in {"dark", "light"}:
            self.theme = "dark"
        app = cast(QApplication, QApplication.instance())
        apply_theme(app, self.theme)
        self.view = ViewState()
        self.selection = (0.0, 0.0)
        self.commands: dict[str, QAction] = {}
        self._effect_thread: EffectThread | None = None
        self._view_before_compare: tuple[float, tuple[float, float], float, float] | None = None
        self._was_playing = False
        self._loop_once = False
        self._user_stopped = True
        self.recorder = Recorder(self)
        self._record_at = 0.0
        self._recorded_peak = 0.0
        self.microphone = str(self.settings.value("microphone", ""))
        self.output_device = str(self.settings.value("output_device", ""))
        self.export_format = str(self.settings.value("export_format", "WAV"))
        self.ai_speed = str(self.settings.value("ai_speed", "Fast"))
        if self.ai_speed not in AI_SPEEDS:
            self.ai_speed = "Fast"
        try:
            self.undo_steps = int(str(self.settings.value("undo_steps", 20)))
        except ValueError:
            self.undo_steps = 20
        self.project.set_undo_limit(self.undo_steps)
        self.last_folder = str(self.settings.value("last_folder", ""))
        self.setWindowTitle("Audamix")
        self.setMinimumSize(1100, 660)
        self.resize(1160, 720)
        self._create_actions()
        self._create_layout()
        if self.output_device:
            self.transport.set_output_device(self.output_device)
        self.statusBar().showMessage("Open an audio file to begin")
        self.rate_label = QLabel("No project", self)
        self.statusBar().addPermanentWidget(self.rate_label)
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(70)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setObjectName("cancel")
        self.cancel_button.clicked.connect(self._cancel_effect)
        self.cancel_button.hide()
        self.statusBar().addPermanentWidget(self.cancel_button)
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        geometry = self.settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        saved_size = self.settings.value("size")
        if saved_size is not None:
            self.resize(saved_size)
        self._refresh()

    def _action(self, name: str, label: str, shortcut: str | None = None,
                checkable: bool = False) -> QAction:
        action = QAction(label, self)
        action.setObjectName(name)
        action.setCheckable(checkable)
        if shortcut is not None:
            action.setShortcut(shortcut)
        self.addAction(action)
        self.commands[name] = action
        return action

    def _create_actions(self) -> None:
        self._action("open", "Open…", "Ctrl+O").triggered.connect(self._open)
        self._action("export", "Export…", "Ctrl+Shift+E").triggered.connect(self._export)
        self._action("exit", "Exit", "Ctrl+Q").triggered.connect(self.close)
        self._action("undo", "Undo", "Ctrl+Z").triggered.connect(self._undo)
        self._action("redo", "Redo", "Ctrl+Y").triggered.connect(self._redo)
        self._action("compare", "Compare with Before", "B", checkable=True).triggered.connect(self._compare)
        for name, label, shortcut in (
            ("cut", "Cut", "Ctrl+X"), ("copy", "Copy", "Ctrl+C"), ("paste", "Paste", "Ctrl+V"),
            ("delete", "Delete", "Delete"), ("trim", "Trim to Selection", "Ctrl+T"),
            ("silence", "Silence Selection", "Ctrl+L"), ("fade_in", "Fade In", None),
            ("fade_out", "Fade Out", None),
        ):
            self._action(name, label, shortcut).triggered.connect(self._edit)
        self._action("add_label", "Add Label at Selection…", "Ctrl+B").triggered.connect(self._add_label)
        self._action("remove_labels", "Remove Labels in Selection").triggered.connect(self._remove_labels)
        self._action("export_labels", "Export Labels…").triggered.connect(self._export_labels)
        for kind in GENERATORS:
            self._action(f"generate_{kind}", f"{kind.capitalize()}…").triggered.connect(self._generate)
        self._action("statistics", "Statistics…", "Ctrl+I").triggered.connect(self._statistics)
        self._action("spectrogram", "Show Spectrogram", "Ctrl+Shift+S", checkable=True).triggered.connect(
            self._refresh_checked)
        self._action("loop", "Loop Playback", "Shift+L", checkable=True)
        self._action("preferences", "Preferences…", "Ctrl+,").triggered.connect(self._preferences)
        self._action("select_all", "Select All", "Ctrl+A").triggered.connect(self._select_all)
        self._action("clear_selection", "Clear Selection", "Escape").triggered.connect(self._clear_selection)
        self._action("zoom_in", "Zoom In", "Ctrl+1").triggered.connect(self._zoom_in)
        self._action("zoom_out", "Zoom Out", "Ctrl+3").triggered.connect(self._zoom_out)
        self._action("fit_selection", "Fit Selection", "Ctrl+E").triggered.connect(self._fit_selection)
        self._action("fit_project", "Fit Project", "Ctrl+F").triggered.connect(self._fit_project)
        self._action("light_theme", "Light Theme", checkable=True).triggered.connect(self._toggle_theme)
        self.commands["light_theme"].setChecked(self.theme == "light")
        self._action("play", "Play", "Space").triggered.connect(self._play_toggle)
        self._action("loop_play", "Loop Play", "Shift+Space").triggered.connect(self._loop_play)
        for name, label, shortcut in (
            ("cursor_left", "Cursor Left", "Left"), ("cursor_right", "Cursor Right", "Right"),
            ("extend_left", "Extend Selection Left", "Shift+Left"),
            ("extend_right", "Extend Selection Right", "Shift+Right"),
            ("contract_left", "Contract Selection from Right", "Ctrl+Shift+Left"),
            ("contract_right", "Contract Selection from Left", "Ctrl+Shift+Right"),
        ):
            self._action(name, label, shortcut).triggered.connect(self._nudge)
        self._action("select_to_start", "Selection to Start", "Shift+Home").triggered.connect(
            self._select_to_start)
        self._action("select_to_end", "Selection to End", "Shift+End").triggered.connect(self._select_to_end)
        self._action("pause", "Pause", "P").triggered.connect(self._pause)
        self._action("stop", "Stop").triggered.connect(self._stop)
        self._action("record", "Record", "R", checkable=True).triggered.connect(self._record)
        self._action("skip_start", "Skip to Start", "Home").triggered.connect(self._skip_start)
        self._action("skip_end", "Skip to End", "End").triggered.connect(self._skip_end)
        self._action("close_track", "Close Track").triggered.connect(self._close_track)
        for name, label in (("gain", "Change Gain…"), ("lowpass", "Low-Pass Filter…"),
                            ("highpass", "High-Pass Filter…"), ("bandpass", "Band-Pass Filter…"),
                            ("classical_denoise", "Median filter (clicks and crackle)"),
                            ("noise_reduce", "Reduce Noise…")):
            self._action(name, label).triggered.connect(self._effect)
        self._action("noise_profile", "Get Noise Profile").triggered.connect(self._noise_profile)
        for name, spec in EFFECT_SPECS.items():
            self._action(name, spec.title + ("…" if spec.params else "")).triggered.connect(self._effect)

    def _create_layout(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        top = QWidget(central)
        top.setObjectName("topbar")
        bar = QHBoxLayout(top)
        bar.setContentsMargins(20, 10, 20, 10)
        bar.setSpacing(8)
        brand = QLabel("Audamix", top)
        brand.setObjectName("brand")
        bar.addWidget(brand)
        bar.addSpacing(16)
        self.open_button = bind(self.commands["open"], "Open a file", "primary")
        self.save_button = bind(self.commands["export"], "Save as new file")
        bar.addWidget(self.open_button)
        bar.addWidget(self.save_button)
        bar.addStretch()
        bar.addWidget(bind(self.commands["preferences"], "Settings"))
        root.addWidget(top)
        self.meter = LevelMeter(central)
        toolbar, self._icon_buttons = build_toolbar(self.commands, self.meter, self.theme)
        root.addWidget(toolbar)
        body = QHBoxLayout()
        body.setSpacing(0)
        sidebar, self._effect_buttons = build_sidebar(self.commands, self.theme)
        body.addWidget(sidebar)
        body.addLayout(self._create_main_column(central), 1)
        root.addLayout(body, 1)
        self.setCentralWidget(central)

    def _create_main_column(self, parent: QWidget) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setContentsMargins(20, 14, 20, 14)
        column.setSpacing(8)
        column.addLayout(self._create_track_strip(parent))
        self.ruler = TimelineRuler(self.view, parent)
        self.ruler.seek_requested.connect(self._ruler_seek)
        column.addWidget(self.ruler)
        self.label_track = LabelTrack(self.view, parent)
        self.label_track.label_clicked.connect(self._set_selection)
        column.addWidget(self.label_track)
        column.addWidget(self._create_stage(parent), 1)
        self.scrollbar = QScrollBar(Qt.Orientation.Horizontal, parent)
        self.scrollbar.setRange(0, 0)
        self.scrollbar.valueChanged.connect(self._scroll_changed)
        column.addWidget(self.scrollbar)
        self.selection_bar = SelectionBar(parent)
        self.selection_bar.selection_edited.connect(self._set_selection)
        column.addWidget(self.selection_bar)
        return column

    def _create_track_strip(self, parent: QWidget) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(10)
        self.track_name = QLabel("No track", parent)
        self.track_name.setObjectName("trackName")
        self.track_info = QLabel("", parent)
        self.track_info.setObjectName("muted")
        strip.addWidget(self.track_name)
        strip.addWidget(self.track_info)
        strip.addStretch()
        self.gain_slider = QSlider(Qt.Orientation.Horizontal, parent)
        self.gain_slider.setRange(0, 200)
        self.gain_slider.setValue(100)
        self.gain_slider.setFixedWidth(70)
        self.pan_slider = QSlider(Qt.Orientation.Horizontal, parent)
        self.pan_slider.setRange(-100, 100)
        self.pan_slider.setFixedWidth(70)
        self.gain_slider.valueChanged.connect(self._controls_changed)
        self.pan_slider.valueChanged.connect(self._controls_changed)
        for text, slider in (("Volume", self.gain_slider), ("Balance", self.pan_slider)):
            caption = QLabel(text, parent)
            caption.setObjectName("muted")
            strip.addSpacing(8)
            strip.addWidget(caption)
            strip.addWidget(slider)
        self.close_button = bind(self.commands["close_track"], "Close")
        strip.addWidget(self.close_button)
        return strip

    def _create_stage(self, parent: QWidget) -> QWidget:
        stage = QWidget(parent)
        stack = QStackedLayout(stage)
        stack.setStackingMode(QStackedLayout.StackingMode.StackAll)
        self.waveform = WaveformView(self.view, stage)
        self.waveform.selection_changed.connect(self._set_selection)
        self.waveform.zoom_requested.connect(self._zoom_requested)
        self.waveform.scroll_requested.connect(self._scroll_wheel)
        self.waveform.resized.connect(self._sync_view)
        stack.addWidget(self.waveform)
        self.empty_state = QWidget(stage)
        self.empty_state.setObjectName("empty")
        empty = QVBoxLayout(self.empty_state)
        empty.addStretch()
        for text, name in (("Drop an audio file here", "emptyTitle"),
                           ("or press the button to choose one, or press R to record", "muted")):
            line = QLabel(text, self.empty_state)
            line.setObjectName(name)
            line.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.addWidget(line)
        pick = bind(self.commands["open"], "Open a file", "primary")
        empty.addWidget(pick, 0, Qt.AlignmentFlag.AlignCenter)
        empty.addStretch()
        stack.addWidget(self.empty_state)
        stack.setCurrentWidget(self.empty_state)
        return stage

    def _refresh(self) -> None:
        track = self.project.snapshot()
        loaded = track is not None
        comparing = self.project.comparing()
        recording = self.recorder.is_recording()
        # The next step is the bright one: open a file first, then save the result.
        for button, bright in ((self.open_button, not loaded), (self.save_button, loaded)):
            button.setObjectName("primary" if bright else "")
            button.style().unpolish(button)
            button.style().polish(button)
        spectrogram_on = loaded and not recording and self.commands["spectrogram"].isChecked()
        self.waveform.set_spectrogram(self.project.spectrogram() if spectrogram_on else None)
        if not recording:  # otherwise _show_recording draws what the microphone hears
            self.waveform.set_track(track)
        self.label_track.set_labels(track.labels if track and not recording else ())
        self.track_name.setText("New recording" if recording else track.name if track else "No track")
        self.track_info.setText(
            f"{track.duration:.1f} s" + (" · before the last change" if comparing else
                                         " · not saved" if self.project.unsaved() else "") if track else ""
        )
        self.setWindowTitle(f"{track.name}[*] - Audamix" if track else "Audamix")
        self.setWindowModified(bool(self.project.unsaved()))
        self.rate_label.setText(f"{track.sample_rate:,} Hz · {track.channels} ch" if track else "No project")
        self.empty_state.setVisible(not loaded and not recording)
        for name in ("export", "select_all", "clear_selection", "play", "loop_play", "pause", "stop",
                     "cursor_left", "cursor_right", "extend_left", "extend_right", "contract_left",
                     "contract_right", "select_to_start", "select_to_end",
                     "skip_start", "skip_end", "close_track",
                     *EFFECT_NAMES, "zoom_in", "zoom_out", "fit_project"):
            self.commands[name].setEnabled(loaded)
        self.gain_slider.setEnabled(loaded and self._effect_thread is None and not recording)
        self.pan_slider.setEnabled(loaded and self._effect_thread is None and not recording)
        self.commands["fit_selection"].setEnabled(loaded and self.selection[1] > self.selection[0])
        self.commands["undo"].setEnabled(self.project.can_undo())
        self.commands["redo"].setEnabled(self.project.can_redo())
        self.commands["compare"].setEnabled(self.project.can_compare() and self._effect_thread is None)
        self.commands["compare"].setChecked(comparing)
        self._update_edit_actions()
        if comparing:  # the picture is not the audio that these would change or save
            for name in ("export", "undo", "redo", *EFFECT_NAMES):
                self.commands[name].setEnabled(False)
        if self._effect_thread is not None:
            for name in ("open", "export", "undo", "redo", "play", "loop_play", "pause", "stop",
                         "close_track", *EFFECT_NAMES):
                self.commands[name].setEnabled(False)
        self.commands["record"].setEnabled(self._effect_thread is None and not comparing)
        self.commands["record"].setChecked(recording)
        if recording:
            for name in ("open", "export", "undo", "redo", "compare", "play", "loop_play", "pause",
                         "skip_start", "skip_end", "close_track", *EFFECT_NAMES):
                self.commands[name].setEnabled(False)
            self.commands["stop"].setEnabled(True)
            self._show_recording()

    def _update_edit_actions(self) -> None:
        loaded = self.project.snapshot() is not None
        running = self._effect_thread is not None or self.recorder.is_recording()
        busy = running or self.project.comparing()
        has_selection = self.selection[1] > self.selection[0]
        for name in SELECTION_EDITS:
            self.commands[name].setEnabled(loaded and has_selection and not busy)
        self.commands["paste"].setEnabled(loaded and self.project.can_paste() and not busy)
        for name in ("add_label", "remove_labels", "export_labels"):
            self.commands[name].setEnabled(loaded and not busy)
        for name in ("statistics", "spectrogram"):
            self.commands[name].setEnabled(loaded and not running)
        for kind in GENERATORS:
            self.commands[f"generate_{kind}"].setEnabled(not busy)
        self.commands["preferences"].setEnabled(not busy)

    @Slot(bool)
    def _refresh_checked(self, checked: bool = False) -> None:
        del checked
        self._refresh()

    @Slot(bool)
    def _open(self, checked: bool = False) -> None:
        del checked
        path, _ = QFileDialog.getOpenFileName(
            self, "Open audio", self._start_folder(), SUPPORTED_AUDIO_FILTER)
        if path:
            self.open_path(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if any(url.isLocalFile() and Path(url.toLocalFile()).suffix.lower()
               in SUPPORTED_AUDIO_EXTENSIONS for url in event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        paths = [url.toLocalFile() for url in event.mimeData().urls()
                 if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower()
                 in SUPPORTED_AUDIO_EXTENSIONS]
        if not paths:
            event.ignore()
            return
        self.open_path(paths[0])
        if len(paths) > 1:
            self.statusBar().showMessage(
                f"Opened {Path(paths[0]).name}; ignored {len(paths) - 1} additional files"
            )
        event.acceptProposedAction()

    def open_path(self, path: str) -> None:
        if self.recorder.is_recording():
            self.statusBar().showMessage("Stop the recording before opening a file")
            return
        if self._effect_thread is not None or not self._may_discard():
            return
        self.transport.load("")
        ok, message = self.project.open_file(path)
        self.statusBar().showMessage(message)
        if not ok:
            QMessageBox.warning(self, "Open failed", message)
            return
        self._remember_folder(path)
        track = self.project.snapshot()
        if track is not None:
            self.view.duration = track.duration
            self.gain_slider.setValue(100)
            self.pan_slider.setValue(0)
            self._controls_changed()
            self.transport.stop()
            self.selection = (0.0, 0.0)
            self.selection_bar.set_selection(0.0, 0.0)
            self.waveform.reset_vertical()
            self._fit_project()
            self._refresh()

    def _ask_unsaved(self, unsaved: tuple[str, ...]) -> str:
        """Ask what to do with unsaved work; returns ``"save"``, ``"discard"`` or ``"cancel"``."""
        track = self.project.snapshot()
        name = track.name if track is not None else "this track"
        what = " and ".join({"audio": "changes", "notes": "notes"}[part] for part in unsaved)
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, "Unsaved work",
            f"Do you want to save your {what} in {name}?\n\nOtherwise they will be lost.",
            buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save)
        return {buttons.Save: "save", buttons.Discard: "discard"}.get(answer, "cancel")

    def _may_discard(self) -> bool:
        """True when the track can go: nothing is unsaved, the user saved it, or does not want it."""
        unsaved = self.project.unsaved()
        if not unsaved:
            return True
        if self.project.comparing():
            self._compare(False)  # show what would be saved
        answer = self._ask_unsaved(unsaved)
        if answer != "save":
            return answer == "discard"
        if "audio" in unsaved:
            self._export()
        if "notes" in unsaved and "audio" not in self.project.unsaved():
            self._export_labels()
        return not self.project.unsaved()  # closing a save dialog without saving keeps the track open

    @Slot(bool)
    def _export(self, checked: bool = False) -> None:
        del checked
        track = self.project.snapshot()
        if track is None:
            return
        dialog = ExportDialog(Path(track.name).stem, self._start_folder(), self.export_format,
                              track.sample_rate, track.channels, self.project.tags(), self)
        if dialog.exec() != ExportDialog.DialogCode.Accepted:
            return
        path = dialog.path()
        ok, message = self.project.export_file(path, dialog.options())
        self._remember_folder(path)
        self.statusBar().showMessage(message)
        if not ok:
            QMessageBox.warning(self, "Export unavailable", message)
        self._refresh()

    @Slot(bool)
    def _undo(self, checked: bool = False) -> None:
        del checked
        if self.project.undo():
            self.transport.load("")
            self.statusBar().showMessage("Last change undone")
        self._after_structure_change()  # undoing a cut makes the track longer again

    @Slot(bool)
    def _redo(self, checked: bool = False) -> None:
        del checked
        if self.project.redo():
            self.transport.load("")
            self.statusBar().showMessage("Change redone")
        self._after_structure_change()

    @Slot(bool)
    def _compare(self, checked: bool = False) -> None:
        """Switch sound and picture between the audio and how it was before its last change."""
        playing, position = self.transport.is_playing(), self.transport.position()
        if checked:
            self._view_before_compare = (self.view.duration, self.selection, self.view.offset,
                                         self.view.seconds_per_pixel)
        self.project.set_compare(checked)
        length = self.view.duration
        self._after_structure_change()
        saved = self._view_before_compare
        if not checked and saved is not None and length != self.view.duration == saved[0]:
            # The length changed, so the view was refitted: go back to where the user was.
            self._set_selection(*saved[1])
            self.view.offset, self.view.seconds_per_pixel = saved[2:]
            self._sync_view()
        if playing:
            self.transport.load(self.project.preview_path())
            self.transport.seek(min(position, self.view.duration))
            self.transport.play()
        else:
            self._stop()
            self.transport.load("")
        self.statusBar().showMessage(
            "Before the last change. Press B again to go back." if self.project.comparing()
            else "After the last change")

    def _after_structure_change(self) -> None:
        """Resync duration, selection and view after the audio length may have changed."""
        track = self.project.snapshot()
        if track is not None and abs(track.duration - self.view.duration) > 1e-9:
            self.view.duration = track.duration
            self._set_selection(*self.selection)
            self._fit_project()
        self._refresh()

    @Slot(bool)
    def _edit(self, checked: bool = False) -> None:
        del checked
        sender = self.sender()
        if not isinstance(sender, QAction) or self._effect_thread is not None:
            return
        name = sender.objectName()
        start, end = self.selection
        self.transport.stop()
        ok, message = self.project.edit(
            name, {"start": start, "end": end, "at": start},
        )
        self.statusBar().showMessage(message)
        if not ok:
            QMessageBox.warning(self, "Edit failed", message)
            return
        if name != "copy":
            self.transport.load("")
        if name in {"cut", "delete", "trim", "paste"}:
            self._set_selection(start, start)
        self._after_structure_change()

    @Slot(bool)
    def _generate(self, checked: bool = False) -> None:
        del checked
        sender = self.sender()
        if not isinstance(sender, QAction):
            return
        kind = sender.objectName().removeprefix("generate_")
        dialog = GenerateDialog(kind, self)
        if dialog.exec() != GenerateDialog.DialogCode.Accepted:
            return
        start, end = self.selection
        parameters = {**dialog.parameters(), "start": start, "end": end, "at": start}
        self.transport.stop()
        ok, message = self.project.edit(f"generate_{kind}", parameters)
        self.statusBar().showMessage(message)
        if not ok:
            QMessageBox.warning(self, "Generate failed", message)
            return
        self.transport.load("")
        self._set_selection(start, start)
        self.view.duration = 0.0  # force a refit; the first generated track has a new length
        self._after_structure_change()

    @Slot(bool)
    def _add_label(self, checked: bool = False) -> None:
        del checked
        text, accepted = QInputDialog.getText(self, "Label", "Label text")
        if accepted and text.strip():
            start, end = self.selection
            if end <= start:
                start = end = self.transport.position()
            self.project.add_label(start, end, text.strip())
            self._refresh()

    @Slot(bool)
    def _remove_labels(self, checked: bool = False) -> None:
        del checked
        start, end = self.selection
        if end <= start:
            start = end = self.transport.position()
        removed = self.project.remove_labels(start, end)
        self.statusBar().showMessage(f"Removed {removed} label(s)")
        self._refresh()

    @Slot(bool)
    def _export_labels(self, checked: bool = False) -> None:
        del checked
        path, _ = QFileDialog.getSaveFileName(self, "Export notes", self._start_folder(),
                                              "Text (*.txt)")
        if path:
            if not Path(path).suffix:
                path += ".txt"
            ok, message = self.project.export_labels(path)
            self._remember_folder(path)
            self.statusBar().showMessage(message)
            if not ok:
                QMessageBox.warning(self, "Export unavailable", message)
            self._refresh()

    @Slot(bool)
    def _statistics(self, checked: bool = False) -> None:
        del checked
        start, end = self.selection
        ok, result = self.project.analyze(start, end)
        if not ok or isinstance(result, str):
            QMessageBox.warning(self, "Statistics", str(result))
            return
        scope = "selection" if end > start else "whole track"
        QMessageBox.information(self, f"Statistics ({scope})", format_statistics(result))

    @Slot()
    def _set_output_device(self, device_id: str) -> None:
        self.output_device = device_id
        self.settings.setValue("output_device", device_id)
        self.transport.set_output_device(device_id)

    @Slot(bool)
    def _preferences(self, checked: bool = False) -> None:
        del checked
        dialog = PreferencesDialog(self.theme, self.output_device, self.export_format, self.ai_speed,
                                   self.undo_steps, self, self.microphone)
        if dialog.exec() != PreferencesDialog.DialogCode.Accepted:
            return
        self.export_format = dialog.export_format.currentText()
        self.settings.setValue("export_format", self.export_format)
        self.ai_speed = dialog.ai_speed.currentText()
        self.settings.setValue("ai_speed", self.ai_speed)
        self.undo_steps = int(dialog.undo_steps.currentData())
        self.settings.setValue("undo_steps", self.undo_steps)
        self.project.set_undo_limit(self.undo_steps)
        self._set_output_device(str(dialog.device.currentData()))
        self.microphone = str(dialog.microphone.currentData())
        self.settings.setValue("microphone", self.microphone)
        if dialog.theme.currentText() != self.theme:
            self.commands["light_theme"].setChecked(dialog.theme.currentText() == "light")
            self._toggle_theme(self.commands["light_theme"].isChecked())

    @Slot(bool)
    def _select_all(self, checked: bool = False) -> None:
        del checked
        self._set_selection(0.0, self.view.duration)

    @Slot(bool)
    def _clear_selection(self, checked: bool = False) -> None:
        del checked
        self._set_selection(self.selection[0], self.selection[0])

    @Slot(float, float)
    def _set_selection(self, start: float, end: float) -> None:
        start = min(self.view.duration, max(0.0, start))
        end = min(self.view.duration, max(start, end))
        self.selection = (start, end)
        self.waveform.set_selection(start, end)
        self.ruler.set_selection(start, end)
        self.selection_bar.set_selection(start, end)
        self.commands["fit_selection"].setEnabled(end > start and self.project.snapshot() is not None)
        self._update_edit_actions()

    def _set_playhead(self, seconds: float | None) -> None:
        """Show (or with ``None`` hide) the green playback needle on the waveform and ruler."""
        self.waveform.set_playhead(seconds)
        self.ruler.set_playhead(seconds)

    @Slot(float)
    def _ruler_seek(self, at: float) -> None:
        """Ruler click/drag: move the edit cursor, and the playhead too if audio is playing."""
        if self.project.snapshot() is None:
            return
        self._set_selection(at, at)
        if self.transport.is_playing() or self.transport.is_paused():
            self._seek(at)

    def _cursor_time(self) -> float:
        """The edit cursor: the start of the selection (a click is an empty selection)."""
        return self.selection[0]

    def _nudge_step(self) -> float:
        return max(0.00001, self.view.seconds_per_pixel * 10)

    @Slot(bool)
    def _nudge(self, checked: bool = False) -> None:
        """Arrow keys: move the cursor, extend (Shift) or contract (Ctrl+Shift) the selection."""
        del checked
        sender = self.sender()
        if not isinstance(sender, QAction) or self.project.snapshot() is None:
            return
        kind = sender.objectName()
        step = self._nudge_step()
        start, end = self.selection
        has_selection = end > start
        cursor = self._cursor_time()
        if kind in {"cursor_left", "cursor_right"}:
            left = kind == "cursor_left"
            # With a selection the cursor collapses to the edge in that direction.
            target = (start if left else end) if has_selection else cursor + (-step if left else step)
            self._move_cursor(target)
            return
        if not has_selection:
            start = end = cursor
        if kind == "extend_left":
            start -= step
        elif kind == "extend_right":
            end += step
        elif kind == "contract_left":  # pull the right edge in
            end = max(start, end - step)
        elif kind == "contract_right":  # push the left edge in
            start = min(end, start + step)
        self._set_selection(start, end)

    def _move_cursor(self, at: float) -> None:
        at = min(self.view.duration, max(0.0, at))
        self._set_selection(at, at)

    def _skip(self, at: float) -> None:
        """Skip to Start/End: move the cursor and, during playback, the playhead as well."""
        self._move_cursor(at)
        if self.transport.is_playing() or self.transport.is_paused():
            self._seek(self.selection[0])

    @Slot(bool)
    def _select_to_start(self, checked: bool = False) -> None:
        del checked
        start, end = self.selection
        self._set_selection(0.0, end if end > start else self._cursor_time())

    @Slot(bool)
    def _select_to_end(self, checked: bool = False) -> None:
        del checked
        start, end = self.selection
        self._set_selection(start if end > start else self._cursor_time(), self.view.duration)

    @Slot(float)
    def _seek(self, at: float) -> None:
        self.transport.seek(at)
        self._follow_playhead(self.transport.position())
        self._set_playhead(self.transport.position())

    def _follow_playhead(self, position: float) -> None:
        """Keep the moving playhead visible while the timeline is zoomed in."""
        width = self._time_width()
        if width <= 0 or self.view.seconds_per_pixel <= 0:
            return
        viewport_seconds = width * self.view.seconds_per_pixel
        left = self.view.offset
        right = left + viewport_seconds
        # Keep a 15% margin so the view does not jump on every pixel.
        margin = viewport_seconds * 0.15
        if left + margin <= position <= right - margin:
            return
        max_offset = max(0.0, self.view.duration - viewport_seconds)
        self.view.offset = max(0.0, min(max_offset, position - viewport_seconds * 0.5))
        self._sync_view()

    def _time_width(self) -> int:
        """Width of the part of the waveform that shows time, without the scale on the left."""
        return max(1, self.waveform.width() - AXIS_WIDTH)

    def _scroll_scale(self) -> float:
        """Scrollbar steps per second: microseconds, or coarser when a long track would not fit 32 bits."""
        return min(1e6, 2e9 / max(1.0, self.view.duration))

    @Slot()
    def _sync_view(self) -> None:
        max_offset = max(0.0, self.view.duration - self._time_width() * self.view.seconds_per_pixel)
        self.view.offset = min(max_offset, self.view.offset)
        self.scrollbar.blockSignals(True)
        scale = self._scroll_scale()
        self.scrollbar.setRange(0, round(max_offset * scale))
        self.scrollbar.setPageStep(max(1, round(self._time_width() * self.view.seconds_per_pixel * scale)))
        self.scrollbar.setValue(round(self.view.offset * scale))
        self.scrollbar.blockSignals(False)
        self.ruler.rebuild()
        self.waveform.rebuild()

    @Slot(float, float)
    def _zoom_requested(self, factor: float, x: float) -> None:
        self.view.zoom(factor, max(0.0, x), self._time_width())
        self._sync_view()

    @Slot(bool)
    def _zoom_in(self, checked: bool = False) -> None:
        del checked
        self._zoom_requested(2.0, self._time_width() / 2)

    @Slot(bool)
    def _zoom_out(self, checked: bool = False) -> None:
        del checked
        self._zoom_requested(0.5, self._time_width() / 2)

    @Slot(bool)
    def _fit_selection(self, checked: bool = False) -> None:
        del checked
        self.view.fit(*self.selection, self._time_width())
        self._sync_view()

    @Slot(bool)
    def _fit_project(self, checked: bool = False) -> None:
        del checked
        self.view.fit(0.0, self.view.duration, self._time_width())
        self._sync_view()

    @Slot(int)
    def _scroll_changed(self, value: int) -> None:
        self.view.offset = value / self._scroll_scale()
        self.ruler.rebuild()
        self.waveform.rebuild()

    @Slot(int)
    def _scroll_wheel(self, direction: int) -> None:
        self.scrollbar.setValue(self.scrollbar.value() + direction * max(1, self.scrollbar.pageStep() // 8))

    @Slot(bool)
    def _toggle_theme(self, checked: bool = False) -> None:
        self.theme = "light" if checked else "dark"
        apply_theme(cast(QApplication, QApplication.instance()), self.theme)
        self.waveform.set_theme(self.theme)
        self.ruler.set_theme(self.theme)
        self.label_track.set_theme(self.theme)
        self.meter.set_theme(self.theme)
        for button in self._icon_buttons:
            button.set_theme(self.theme)
        for effect_button in self._effect_buttons:
            effect_button.set_theme(self.theme)
        self.settings.setValue("theme", self.theme)

    @Slot(bool)
    def _play(self, checked: bool = False) -> None:
        del checked
        if self.transport.is_playing():
            self.statusBar().showMessage("Already playing")
            return
        try:
            selection_start, selection_end = self.selection
            has_selection = selection_end > selection_start
            # A paused transport resumes where it paused. A fresh Play starts at the edit
            # cursor / selection start and, without a selection, runs to the end of the track.
            position = self.transport.position() if self.transport.is_paused() else selection_start
            self.transport.load(self.project.preview_path())
            self.transport.seek(position)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Playback failed", str(exc))
            return
        self.transport.play()
        self._user_stopped = False
        self.statusBar().showMessage(
            "Playing selection" if has_selection else "Playback requested"
        )
        self._follow_playhead(self.transport.position())
        self._set_playhead(self.transport.position())

    @Slot(bool)
    def _play_toggle(self, checked: bool = False) -> None:
        """Space: stop if playing, otherwise play (Audacity behaviour)."""
        del checked
        if self.transport.is_playing():
            self._stop()
        else:
            self._loop_once = False
            self._play()

    @Slot(bool)
    def _loop_play(self, checked: bool = False) -> None:
        """Shift+Space: play looped for this playback only."""
        del checked
        if self.transport.is_playing():
            self._stop()
            return
        self._loop_once = True
        self._play()

    @Slot(bool)
    def _pause(self, checked: bool = False) -> None:
        del checked
        if self.transport.is_paused():
            self.transport.play()
            self.statusBar().showMessage("Playback resumed")
        elif self.transport.is_playing():
            self.transport.pause()
            self.statusBar().showMessage("Paused")

    @Slot(bool)
    def _stop(self, checked: bool = False) -> None:
        del checked
        if self.recorder.is_recording():
            self._finish_recording()
            return
        self._user_stopped = True
        self._loop_once = False
        self.transport.stop()
        self._set_playhead(None)  # the edit cursor stays exactly where it was

    @Slot(bool)
    def _skip_start(self, checked: bool = False) -> None:
        del checked
        self._skip(0.0)

    @Slot(bool)
    def _skip_end(self, checked: bool = False) -> None:
        del checked
        self._skip(self.view.duration)

    @Slot(bool)
    def _record(self, checked: bool = False) -> None:
        """Start recording, or stop it and put the sound into the track."""
        del checked
        if self.recorder.is_recording():
            self._finish_recording()
            return
        self._stop()
        # After the selection, not over it: the last take stays selected, so the next one follows it.
        self._record_at = self.selection[1]
        self._recorded_peak = 0.0
        ok, message = self.recorder.start(self.microphone)
        if ok:
            self.view.duration = LIVE_SECONDS
            self.view.offset = 0.0
            # Whole samples per pixel: the picture then scrolls without changing its shape.
            samples = max(1, round(LIVE_SECONDS * self.recorder.rate / max(1, self._time_width())))
            self.view.seconds_per_pixel = samples / self.recorder.rate
            self._set_selection(0.0, 0.0)
            self.waveform.reset_vertical()
        self._refresh()
        self.statusBar().showMessage(message + ". Press R or Stop to finish." if ok else message)
        if not ok:
            QMessageBox.warning(self, "Recording failed", message)

    def _show_recording(self) -> None:
        """Draw the recording so far in place of the track, with its newest part always visible."""
        wave, rate = self.recorder.wave, self.recorder.rate
        seconds = wave.frames / rate
        self.track_info.setText(f"Recording {int(seconds) // 60}:{int(seconds) % 60:02d}")
        self.waveform.track = TrackSnapshot("New recording", seconds, rate, wave.samples.shape[1],
                                            wave.frames, (), wave=wave) if wave.frames else None
        width, pixel = self._time_width(), self.view.seconds_per_pixel
        self.view.duration = max(LIVE_SECONDS, seconds + pixel)
        if seconds > self.view.offset + width * pixel:
            self.view.offset = (math.ceil(seconds / pixel) - width) * pixel
        self._sync_view()
        self._set_playhead(seconds)

    @Slot()
    def _finish_recording(self) -> None:
        if not self.recorder.is_recording():
            return
        self._recorded_peak = max(self._recorded_peak, *self.recorder.level(), 0.0)
        rate = self.recorder.rate
        samples = self.recorder.stop()
        self._set_playhead(None)
        self.view.duration = 0.0  # show the whole track again, with its new length
        if not samples.size:
            self._after_structure_change()
            self._set_selection(self._record_at, self._record_at)
            self.statusBar().showMessage("Nothing was recorded")
            QMessageBox.warning(self, "Recording failed", "The microphone sent no sound. "
                                "Choose another one in Settings, or check the system permissions.")
            return
        first = self.project.snapshot() is None
        ok, message = self.project.add_recording(samples, rate, self._record_at)
        if not ok:
            self._after_structure_change()
            QMessageBox.warning(self, "Recording failed", message)
            return
        if first:
            self.gain_slider.setValue(100)
            self.pan_slider.setValue(0)
        self.transport.load("")
        self._after_structure_change()
        self._set_selection(self._record_at, self._record_at + samples.shape[0] / rate)
        if self._recorded_peak == 0.0:
            message += ", but it is silent. Check the microphone in Settings."
        elif self._recorded_peak >= 0.999:
            message += ". It was too loud and may crackle; move away or lower the microphone level."
        else:
            message += ". Press Space to listen."
        self.statusBar().showMessage(message)

    @Slot()
    def _tick(self) -> None:
        if self.recorder.is_recording():
            level = self.recorder.level()
            self._recorded_peak = max(self._recorded_peak, *level, 0.0)
            self.meter.set_levels(level)
            self._show_recording()
            if self.recorder.has_stopped():
                self._finish_recording()  # keep what was recorded until then
            return
        self.transport.tick(0.05, self.view.duration)
        position = self.transport.position()
        selection_start, selection_end = self.selection
        playing = self.transport.is_playing()
        looping = self.commands["loop"].isChecked() or self._loop_once
        if playing and selection_end > selection_start and position >= selection_end:
            if looping:
                self.transport.seek(selection_start)
                position = selection_start
                self._follow_playhead(position)
                self._set_playhead(position)
            else:
                self.transport.stop()
                self.statusBar().showMessage("Selection playback finished")
                playing = False
        elif playing:
            self._follow_playhead(position)
            self._set_playhead(position)
        elif (self._was_playing and looping and not self._user_stopped
              and not self.transport.is_paused() and self.view.duration > 0):
            # Playback ran off the end of the track: restart from the edit cursor.
            self.transport.seek(selection_start)
            self.transport.play()
            self._set_playhead(selection_start)
            playing = True
        self._was_playing = playing
        if not playing and not self.transport.is_paused():
            self._set_playhead(None)
        self.meter.set_levels(self.project.level_at(position) if playing else ())

    @Slot()
    @Slot(bool)
    @Slot(int)
    def _controls_changed(self, value: bool | int = False) -> None:
        del value
        self.project.set_controls(self.gain_slider.value() / 100, self.pan_slider.value() / 100)
        if self.transport.is_playing():
            position = self.transport.position()
            self.transport.load(self.project.preview_path())
            self.transport.seek(position)
            self.transport.play()

    @Slot(bool)
    def _close_track(self, checked: bool = False) -> None:
        del checked
        if not self._may_discard():
            return
        self.transport.load("")
        self.project.close()
        self.selection = (0.0, 0.0)
        self._refresh()

    def _confirm(self, title: str, warning: str) -> bool:
        buttons = QMessageBox.StandardButton
        return QMessageBox.warning(self, title, warning, buttons.Ok | buttons.Cancel,
                                   buttons.Cancel) == buttons.Ok

    @Slot(bool)
    def _effect(self, checked: bool = False) -> None:
        del checked
        if self._effect_thread is not None:
            return
        sender = self.sender()
        if not isinstance(sender, QAction):
            return
        name = sender.objectName()
        parameters: dict[str, float] = {}
        clip_mode = "limit"
        spec = TOOL_SPECS.get(name) or EFFECT_SPECS.get(name)
        if spec is not None and spec.params:
            track = self.project.snapshot()
            dialog = EffectDialog(spec, self, sample_rate=track.sample_rate if track else None,
                                  values=self._saved_values(name, spec), check=TOOL_CHECKS.get(name))
            if dialog.exec() != EffectDialog.DialogCode.Accepted:
                return
            parameters.update(dialog.parameters())
            clip_mode = dialog.clip_mode()
            self._remember_values(name, spec, parameters)
        if spec is not None and spec.warning and not self._confirm(spec.title, spec.warning):
            return
        start, end = self.selection
        if end > start:
            parameters["start"] = start
            parameters["end"] = end
        self._user_stopped = True
        self.transport.stop()
        self.progress.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.statusBar().showMessage(
            f"Applying {name} to selection…" if "start" in parameters else f"Applying {name}…"
        )
        thread = EffectThread(self.project, name, parameters, clip_mode, self)
        self._effect_thread = thread
        thread.result.connect(self._finish_effect)
        thread.finished.connect(self._effect_finished)
        self._refresh()
        thread.start()

    @Slot(bool)
    def _noise_profile(self, checked: bool = False) -> None:
        del checked
        if self._effect_thread is not None:
            return
        start, end = self.selection
        if end <= start:
            self.statusBar().showMessage("Select noise-only audio first.")
            return
        ok, message = self.project.capture_noise_profile({"start": start, "end": end})
        self.statusBar().showMessage(message)
        if not ok:
            QMessageBox.warning(self, "Noise profile", message)

    def _saved_values(self, name: str, spec: EffectSpec) -> dict[str, float]:
        """Values the user accepted last time for this effect, from the settings file."""
        values: dict[str, float] = {}
        for param in spec.params:
            try:
                values[param.key] = float(self.settings.value(f"effects/{name}/{param.key}"))
            except (TypeError, ValueError):
                continue
        if name in AI_SPEEDS[self.ai_speed]:  # the Settings choice decides the quality steps
            values["steps"] = AI_SPEEDS[self.ai_speed][name]
        return values

    def _start_folder(self) -> str:
        return self.last_folder if Path(self.last_folder).is_dir() else ""

    def _remember_folder(self, path: str) -> None:
        self.last_folder = str(Path(path).resolve().parent)
        self.settings.setValue("last_folder", self.last_folder)

    def _remember_values(self, name: str, spec: EffectSpec, parameters: dict[str, float]) -> None:
        for param in spec.params:
            if param.key in parameters and not (param.key == "steps" and name in AI_SPEEDS[self.ai_speed]):
                self.settings.setValue(f"effects/{name}/{param.key}", parameters[param.key])

    def _cancel_effect(self) -> None:
        self.cancel_button.setEnabled(False)
        self.statusBar().showMessage("Cancelling…")
        self.project.cancel_effect()

    @Slot(bool, str)
    def _finish_effect(self, ok: bool, message: str) -> None:
        self.progress.hide()
        self.cancel_button.hide()
        self.statusBar().showMessage(message)
        if not ok and message != "Cancelled.":
            QMessageBox.warning(self, "Effect failed", message)
        else:
            self.transport.load("")
            self._after_structure_change()  # Change Speed and Tempo alter the length
        self._refresh()

    @Slot()
    def _effect_finished(self) -> None:
        if self._effect_thread is not None:
            self._effect_thread.deleteLater()
            self._effect_thread = None
        self._refresh()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._effect_thread is not None:
            event.ignore()
            self.statusBar().showMessage("Wait for the effect to finish, or press Cancel, before closing")
            return
        self._finish_recording()  # keeps it, so the question below covers it too
        if not self._may_discard():
            event.ignore()
            return
        self.transport.load("")
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("size", self.size())
        self.settings.setValue("theme", self.theme)
        self.settings.sync()
        super().closeEvent(event)
