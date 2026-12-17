"""Recording: data conversion, where the sound goes, and what the window allows meanwhile."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QSettings
from PySide6.QtGui import QCloseEvent
from PySide6.QtMultimedia import QAudioDevice, QAudioFormat
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot

from audamix_frontend import recorder as recorder_module
from audamix_frontend.dialogs import PreferencesDialog
from audamix_frontend.real_backend import AudioProject
from audamix_frontend.recorder import Recorder, to_samples
from audamix_frontend.wave_data import BLOCK, GrowingWave, WaveData
from audamix_frontend.window import LIVE_SECONDS, MainWindow

RATE = 8000
FORMATS = QAudioFormat.SampleFormat


class FakeRecorder:
    """Stands in for the microphone: one second of sound at 16 kHz."""

    def __init__(self, samples: np.ndarray, rate: int = 16000) -> None:
        self.samples, self.rate = np.asarray(samples, dtype=np.float32), rate
        self.wave = GrowingWave(1)
        self.recording = False
        self.device = ""
        self.unplugged = False

    def has_stopped(self) -> bool:
        return self.unplugged

    def start(self, device_id: str = "") -> tuple[bool, str]:
        self.recording, self.device = True, device_id
        self.wave = GrowingWave(1)
        self.wave.append(self.samples[:, None])
        return True, "Recording from Fake"

    def is_recording(self) -> bool:
        return self.recording

    def level(self) -> tuple[float, ...]:
        return (float(np.max(np.abs(self.samples), initial=0.0)),)

    def stop(self) -> np.ndarray:
        self.recording = False
        return self.samples


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    window = MainWindow(settings=QSettings(str(tmp_path / "r.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.recorder = FakeRecorder(np.full(16000, 0.25))  # type: ignore[assignment]
    return window


def open_track(window: MainWindow, tmp_path: Path) -> None:
    sf.write(tmp_path / "a.wav", np.full((RATE * 4, 2), 0.1), RATE, subtype="FLOAT")
    window.open_path(str(tmp_path / "a.wav"))


@pytest.mark.parametrize(("kind", "dtype", "values"), [
    (FORMATS.Float, "<f4", [0.0, 0.5, -1.0, 0.25]), (FORMATS.Int16, "<i2", [0, 16384, -32768, 8192]),
    (FORMATS.Int32, "<i4", [0, 2 ** 30, -2 ** 31, 2 ** 29]), (FORMATS.UInt8, "u1", [128, 192, 0, 160])])
def test_device_formats(kind: QAudioFormat.SampleFormat, dtype: str, values: list[float]) -> None:
    data = np.array(values, dtype=dtype).tobytes()
    np.testing.assert_array_equal(to_samples(data, kind, 1)[:, 0], [0.0, 0.5, -1.0, 0.25])
    assert to_samples(data, kind, 2).shape == (2, 2)


def test_no_microphone(qapp: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recorder_module, "find_microphone", lambda device_id: QAudioDevice())
    recorder = Recorder()
    ok, message = recorder.start()
    assert not ok and "No microphone" in message
    assert not recorder.is_recording()


def test_recording_starts_a_new_track(window: MainWindow) -> None:
    window.commands["record"].trigger()
    assert "Recording" in window.track_info.text()
    assert window.empty_state.isHidden()  # not an invitation to drop a file
    window._tick()
    assert window.meter.levels[0] == pytest.approx(0.25)
    window.commands["record"].trigger()
    track = window.project.snapshot()
    assert track is not None and (track.sample_rate, track.channels) == (16000, 1)
    assert track.duration == pytest.approx(1.0)
    assert window.project.unsaved() == ("audio",)
    assert not window.commands["record"].isChecked()


def test_takes_follow_each_other_and_undo_removes_one(window: MainWindow, tmp_path: Path) -> None:
    open_track(window, tmp_path)
    window._set_selection(1.0, 1.0)
    for _ in range(2):
        window.commands["record"].trigger()
        window.commands["stop"].trigger()
    assert window.selection == pytest.approx((2.0, 3.0))  # the second take follows the first
    track = window.project.snapshot()
    assert track is not None and (track.sample_rate, track.channels) == (RATE, 2)
    assert track.duration == pytest.approx(6.0)
    assert window.project.level_at(2.5) == pytest.approx((0.25, 0.25), abs=1e-3)
    assert window.project.level_at(3.5) == pytest.approx((0.1, 0.1), abs=1e-3)
    window.commands["undo"].trigger()
    window.commands["undo"].trigger()
    assert window.view.duration == pytest.approx(4.0)
    assert window.project.unsaved() == ()


def test_unplugging_keeps_what_was_recorded(window: MainWindow) -> None:
    window.commands["record"].trigger()
    window.recorder.unplugged = True  # type: ignore[attr-defined]
    window._tick()
    track = window.project.snapshot()
    assert not window.recorder.is_recording()
    assert track is not None and track.duration == pytest.approx(1.0)


def test_notes_after_the_recording_move(window: MainWindow, tmp_path: Path) -> None:
    open_track(window, tmp_path)
    window.project.add_label(2.0, 3.0, "note")
    assert window.project.add_recording(np.zeros(RATE, dtype=np.float32), RATE, 1.0)[0]
    track = window.project.snapshot()
    assert track is not None and track.labels[0].start == pytest.approx(3.0)


def test_everything_else_is_locked_while_recording(window: MainWindow, tmp_path: Path) -> None:
    open_track(window, tmp_path)
    window.commands["record"].trigger()
    window._set_selection(0.5, 1.0)  # moving the selection must not unlock anything
    for name in ("open", "export", "play", "cut", "generate_tone", "normalize", "preferences", "undo"):
        assert not window.commands[name].isEnabled(), name
    window.open_path(str(tmp_path / "a.wav"))
    assert window.recorder.is_recording()
    assert window.commands["stop"].isEnabled() and window.commands["record"].isEnabled()


def test_closing_keeps_the_recording_and_asks(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, ...]] = []
    monkeypatch.setattr(MainWindow, "_ask_unsaved", lambda self, unsaved: asked.append(unsaved) or "cancel")
    window.commands["record"].trigger()
    event = QCloseEvent()
    window.closeEvent(event)
    assert asked == [("audio",)] and not event.isAccepted()
    assert window.project.snapshot() is not None
    monkeypatch.setattr(MainWindow, "_ask_unsaved", lambda self, unsaved: "discard")


@pytest.mark.parametrize(("value", "text"), [(0.0, "silent"), (1.0, "too loud"), (0.3, "Space")])
def test_the_message_tells_about_the_level(window: MainWindow, value: float, text: str) -> None:
    window.recorder = FakeRecorder(np.full(1600, value))  # type: ignore[assignment]
    window.commands["record"].trigger()
    window.commands["record"].trigger()
    assert text in window.statusBar().currentMessage()


def test_a_microphone_without_data_changes_nothing(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    window.recorder = FakeRecorder(np.zeros(0))  # type: ignore[assignment]
    window.commands["record"].trigger()
    window.commands["record"].trigger()
    assert shown and window.project.snapshot() is None


def test_chosen_microphone_is_used_and_kept(window: MainWindow) -> None:
    window.microphone = "abc"
    window.commands["record"].trigger()
    assert window.recorder.device == "abc"  # type: ignore[attr-defined]
    window.commands["record"].trigger()
    dialog = PreferencesDialog("dark", "", "WAV", input_id="abc")
    assert dialog.microphone.currentData() == "abc"  # also while it is not connected


def test_project_rejects_nothing_it_can_convert() -> None:
    project = AudioProject()
    assert project.add_recording(np.zeros((RATE, 2), dtype=np.float32), RATE, 0.0)[0]
    track = project.snapshot()
    assert track is not None and track.channels == 2


def test_growing_waveform_equals_the_finished_one() -> None:
    rng = np.random.default_rng(0)
    audio = rng.uniform(-1, 1, (BLOCK * 2500 + 77, 2)).astype(np.float32)  # has to grow on the way
    wave, at = GrowingWave(2), 0
    while at < audio.shape[0]:
        size = int(rng.integers(0, 9000))
        wave.append(audio[at:at + size])
        at += size
    np.testing.assert_array_equal(wave.samples, audio)
    whole = WaveData(audio)
    for start, stop in ((0, audio.shape[0]), (audio.shape[0] - 5000, audio.shape[0])):  # overview, samples
        edges = np.linspace(start, stop, 300).astype(np.int64)
        for ours, expected in zip(wave.columns(1, edges), whole.columns(1, edges), strict=True):
            np.testing.assert_allclose(ours, expected, rtol=1e-5)


def test_live_waveform_grows_scrolls_and_gives_the_track_back(window: MainWindow, tmp_path: Path) -> None:
    open_track(window, tmp_path)
    window.commands["spectrogram"].trigger()
    window._set_selection(1.0, 2.0)
    window.commands["record"].trigger()
    live = window.waveform.track
    assert live is not None and live.duration == pytest.approx(1.0)
    assert window.waveform._spectrogram is None
    assert window.view.duration == LIVE_SECONDS and window.view.offset == 0.0
    window.recorder.wave.append(np.full((16000 * 20, 1), 0.1, dtype=np.float32))
    window._tick()
    assert window.waveform.track is not None and window.waveform.track.duration == pytest.approx(21.0)
    right = window.view.offset + window._time_width() * window.view.seconds_per_pixel
    assert right == pytest.approx(21.0, abs=window.view.seconds_per_pixel * 1.01)
    assert window.waveform.playhead == pytest.approx(21.0)
    window.commands["record"].trigger()
    assert window.waveform.track is window.project.snapshot()
    assert window.view.duration == pytest.approx(5.0) and window.view.offset == 0.0
    assert window.selection == pytest.approx((2.0, 3.0))
    assert window.waveform.playhead is None and window.waveform._spectrogram is not None


def test_nothing_recorded_gives_the_track_back(
        window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    open_track(window, tmp_path)
    window._set_selection(1.0, 1.0)
    window.recorder = FakeRecorder(np.zeros(0))  # type: ignore[assignment]
    window.commands["record"].trigger()
    window.commands["record"].trigger()
    assert window.waveform.track is window.project.snapshot()
    assert window.view.duration == pytest.approx(4.0) and window.selection == (1.0, 1.0)
    assert window.project.unsaved() == ()
