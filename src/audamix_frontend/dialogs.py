"""Small modal dialogs: effects, generators, statistics and preferences."""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtMultimedia import QAudioDevice, QMediaDevices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from audamix.dsp.editing import NOISE_TYPES
from audamix.dsp.effects import EffectSpec, Param

from .numbers import DecimalSpinBox


def device_key(device: QAudioDevice) -> str:
    """Stable string identifying an audio device, suitable for QSettings."""
    return str(device.id().toHex().data(), "ascii")


def _no_effect(*_args: object, **_kwargs: object) -> None:
    raise NotImplementedError("Dialog-only specs are handled by the backend, not run directly")


def _tool(title: str, params: tuple[Param, ...]) -> EffectSpec:
    return EffectSpec(title, "Tools", params, _no_effect)


_ORDER = Param("order", "Order", 2.0, 1.0, 8.0, 0, kind="int", step=1.0)
_FREQUENCY = Param("Hz", "Cutoff", 2000.0, 1.0, 22050.0, 0, " Hz", max_nyquist=True)

# Dialogs for the built-in tools that are not part of effects.SPECS (so they are not added to the
# effect menus twice). Keys match what AudioProject.apply_effect reads.
TOOL_SPECS: dict[str, EffectSpec] = {
    "gain": _tool("Change Gain", (Param("dB", "Gain", 0.0, -60.0, 24.0, 1, " dB", step=0.5),)),
    "lowpass": _tool("Low-Pass Filter", (_FREQUENCY, _ORDER)),
    "highpass": _tool("High-Pass Filter", (_FREQUENCY, _ORDER)),
    "bandpass": _tool("Band-Pass Filter", (
        Param("Hz", "Centre frequency", 2000.0, 1.0, 22050.0, 0, " Hz", max_nyquist=True),
        Param("q", "Q", 1.0, 0.1, 20.0, 2, step=0.1),
        _ORDER,
    )),
    "noise_reduce": _tool("Reduce Noise", (
        Param("reduction_db", "Reduction", 12.0, 0.0, 60.0, 1, " dB", step=1.0),
    )),
}


def bandpass_error(values: dict[str, float], sample_rate: int) -> str:
    """Why a band-pass setting cannot be applied, or ``""`` when it can.

    The passband is ``Hz ± Hz / (2 Q)``; it must lie strictly between 0 Hz and half the sample rate.
    """
    centre, half = values["Hz"], values["Hz"] / (2 * values["q"])
    if centre - half <= 0 or centre + half >= sample_rate / 2:
        return (f"The band must lie between 0 and {sample_rate / 2:g} Hz. "
                "Lower the centre frequency or raise Q.")
    return ""


# Extra checks for dialogs, keyed by the name the window uses for the effect.
TOOL_CHECKS: dict[str, Callable[[dict[str, float], int], str]] = {"bandpass": bandpass_error}

CLIP_CHOICES = (
    ("Limit peaks (recommended)", "limit"),
    ("Lower whole track", "scale"),
    ("Cancel the effect", "cancel"),
)


class EffectDialog(QDialog):
    """Parameter dialog generated from an :class:`audamix.dsp.effects.EffectSpec`.

    ``sample_rate`` caps frequency parameters below Nyquist. ``values`` (for example the last
    accepted ones) replace the defaults, clamped to the allowed range. ``check`` returns an error
    text for a combination of values; while it is not empty, OK is disabled.
    """

    def __init__(self, spec: EffectSpec, parent: QWidget | None = None, *,
                 sample_rate: int | None = None, values: dict[str, float] | None = None,
                 check: Callable[[dict[str, float], int], str] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(spec.title)
        self._spec = spec
        self._sample_rate = sample_rate
        self._check = check
        self._widgets: dict[str, DecimalSpinBox | QCheckBox | QComboBox] = {}
        self._message = QLabel(self)
        self._clip = QComboBox(self)
        for label, mode in CLIP_CHOICES:
            self._clip.addItem(label, mode)
        self._buttons = QDialogButtonBox(_OK_CANCEL | QDialogButtonBox.StandardButton.RestoreDefaults, self)
        self._ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self._restore)

        form = QFormLayout(self)
        for param in spec.params:
            current = (values or {}).get(param.key, param.default)
            widget: DecimalSpinBox | QCheckBox | QComboBox
            if param.kind == "bool":
                widget = QCheckBox(self)
                widget.setChecked(bool(current))
            elif param.kind == "choice":
                widget = QComboBox(self)
                widget.addItems(list(param.labels))
                widget.setCurrentIndex(self._choice_index(param, current))
                widget.currentIndexChanged.connect(self._refresh)
            else:
                widget = DecimalSpinBox(self)
                decimals = 0 if param.kind == "int" else param.decimals
                widget.setDecimals(decimals)
                widget.setRange(param.minimum, self._maximum(param))
                widget.setSuffix(param.suffix)
                widget.setSingleStep(param.step if param.step is not None else 10.0 ** -decimals)
                widget.setValue(self._clamp(param, current))
                widget.valueChanged.connect(self._refresh)
            self._widgets[param.key] = widget
            form.addRow(param.label, widget)
        if spec.note:
            form.addRow(QLabel(spec.note, self))
        form.addRow("If the result clips", self._clip)
        form.addRow(QLabel("Applies to the selection, or the whole track if nothing is selected.", self))
        form.addRow(self._message)
        form.addRow(self._buttons)
        self._refresh()

    def _maximum(self, param: Param) -> float:
        if param.max_nyquist and self._sample_rate:
            return float(min(param.maximum, self._sample_rate / 2 - 1))
        return float(param.maximum)

    def _clamp(self, param: Param, value: float) -> float:
        return float(min(max(float(value), float(param.minimum)), self._maximum(param)))

    def _restore(self) -> None:
        for param in self._spec.params:
            widget = self._widgets[param.key]
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(param.default))
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(self._choice_index(param, param.default))
            else:
                widget.setValue(self._clamp(param, param.default))

    def _refresh(self, *_args: object) -> None:
        error = self._check(self.parameters(), self._sample_rate or 44100) if self._check else ""
        self._message.setText(error)
        self._ok.setEnabled(not error)

    def parameters(self) -> dict[str, float]:
        return {key: self._value_of(widget) for key, widget in self._widgets.items()}

    @staticmethod
    def _value_of(widget: DecimalSpinBox | QCheckBox | QComboBox) -> float:
        if isinstance(widget, QCheckBox):
            return float(widget.isChecked())
        if isinstance(widget, QComboBox):
            return float(widget.currentIndex())
        return widget.value()

    @staticmethod
    def _choice_index(param: Param, value: float) -> int:
        return int(min(max(round(float(value)), 0), len(param.labels) - 1))

    def clip_mode(self) -> str:
        """What to do if the result would go above full scale: ``limit``, ``scale`` or ``cancel``."""
        return str(self._clip.currentData())


EXPORT_FORMATS = ("WAV", "FLAC", "OGG/Opus", "AIFF", "AU", "CAF", "MP3")


_OK_CANCEL = QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel


class GenerateDialog(QDialog):
    """Parameters for Generate → Tone / Silence / Noise."""

    def __init__(self, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(f"Generate {kind}")
        form = QFormLayout(self)
        self.frequency = DecimalSpinBox(self)
        self.frequency.setRange(1, 96000)
        self.frequency.setValue(440)
        self.frequency.setSuffix(" Hz")
        self.duration = DecimalSpinBox(self)
        self.duration.setRange(0.01, 3600)
        self.duration.setValue(1.0)
        self.duration.setDecimals(2)
        self.duration.setSuffix(" s")
        self.amplitude = DecimalSpinBox(self)
        self.amplitude.setRange(-60, 0)
        self.amplitude.setValue(-6)
        self.amplitude.setSuffix(" dBFS")
        self.setMinimumWidth(280)
        self.noise = QComboBox(self)
        self.noise.addItems([name.capitalize() for name in NOISE_TYPES])
        self.noise.setToolTip("White: equal at all pitches. Pink: softer highs, like rain. "
                              "Brown: deep rumble. Blue and violet: hissy highs.")
        if kind == "noise":
            form.addRow("Type", self.noise)
        if kind == "tone":
            form.addRow("Frequency", self.frequency)
        form.addRow("Duration", self.duration)
        if kind != "silence":
            form.addRow("Amplitude", self.amplitude)
        for unused in (self.frequency, self.amplitude, self.noise):
            unused.setVisible(form.indexOf(unused) >= 0)  # a spin box outside the form would float over it
        buttons = QDialogButtonBox(_OK_CANCEL)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def parameters(self) -> dict[str, float]:
        return {"frequency": self.frequency.value(), "duration": self.duration.value(),
                "amplitude": 10 ** (self.amplitude.value() / 20), "noise_type": self.noise.currentIndex()}


def format_statistics(stats: dict[str, float]) -> str:
    def db(value: float) -> str:
        return "−∞ dBFS" if math.isinf(value) else f"{value:.1f} dBFS"

    return (
        f"Duration: {stats['duration']:.3f} s\n"
        f"Peak: {stats['peak']:.4f} ({db(stats['peak_db'])})\n"
        f"RMS: {stats['rms']:.4f} ({db(stats['rms_db'])})\n"
        f"Crest factor: {stats['crest_db']:.1f} dB\n"
        f"DC offset: {stats['dc_offset']:+.5f}\n"
        f"Clipped samples (|x| ≥ 0.999): {int(stats['clipped_samples']):,}\n"
        f"Dominant frequency: {stats['dominant_hz']:.1f} Hz"
    )


# Quality steps per AI effect for each speed choice (more steps = better but slower, see VERIFICATION.md).
AI_SPEEDS: dict[str, dict[str, float]] = {
    "Fast": {"ai_dereverb": 5.0, "ai_bandwidth": 20.0},
    "Balanced": {"ai_dereverb": 10.0, "ai_bandwidth": 50.0},
    "Best": {"ai_dereverb": 30.0, "ai_bandwidth": 100.0},
}
UNDO_CHOICES = (10, 20, 50, 100)


class PreferencesDialog(QDialog):
    """Theme, output device, microphone, default export format and the About box."""

    def __init__(self, theme: str, device_id: str, export_format: str, ai_speed: str = "Fast",
                 undo_steps: int = 20, parent: QWidget | None = None, input_id: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.theme = QComboBox(self)
        self.theme.addItems(["dark", "light"])
        self.theme.setCurrentText(theme)
        form.addRow("Theme", self.theme)
        self.device = QComboBox(self)
        self.device.addItem("System default", "")
        for item in QMediaDevices.audioOutputs():
            self.device.addItem(item.description(), device_key(item))
        index = self.device.findData(device_id)
        self.device.setCurrentIndex(max(0, index))
        form.addRow("Output device", self.device)
        self.microphone = QComboBox(self)
        self.microphone.addItem("System default", "")
        for item in QMediaDevices.audioInputs():
            self.microphone.addItem(item.description(), device_key(item))
        if input_id and self.microphone.findData(input_id) < 0:  # keep the choice while it is unplugged
            self.microphone.addItem("Chosen microphone (not connected)", input_id)
        self.microphone.setCurrentIndex(max(0, self.microphone.findData(input_id)))
        form.addRow("Microphone", self.microphone)
        self.export_format = QComboBox(self)
        self.export_format.addItems(EXPORT_FORMATS)
        self.export_format.setCurrentText(export_format if export_format in EXPORT_FORMATS else "WAV")
        form.addRow("Default export format", self.export_format)
        self.ai_speed = QComboBox(self)
        self.ai_speed.addItems(list(AI_SPEEDS))
        self.ai_speed.setCurrentText(ai_speed if ai_speed in AI_SPEEDS else "Fast")
        self.ai_speed.setToolTip("Fast is much quicker on a computer without a graphics card.")
        form.addRow("AI effects speed", self.ai_speed)
        self.undo_steps = QComboBox(self)
        for count in UNDO_CHOICES:
            self.undo_steps.addItem(str(count), count)
        self.undo_steps.setCurrentIndex(max(0, self.undo_steps.findData(undo_steps)))
        self.undo_steps.setToolTip("Each undo step keeps a copy of the audio, so long files use more memory.")
        form.addRow("Undo steps", self.undo_steps)
        layout.addWidget(QLabel("Changes apply when you press OK.", self))
        buttons = QDialogButtonBox(_OK_CANCEL)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        about = buttons.addButton("About Audamix", QDialogButtonBox.ButtonRole.HelpRole)
        about.setObjectName("about")
        about.clicked.connect(self._about)
        layout.addWidget(buttons)

    def _about(self) -> None:
        QMessageBox.about(
            self, "About Audamix",
            "<h3>Audamix</h3><p>A simple desktop audio editor.</p>"
            "<p>Opens and saves WAV, FLAC, OGG/Opus, AIFF, AU, CAF and MP3.<br>"
            "Everything runs on your computer. The optional AI effects use local models "
            "and never upload your audio.</p>")
