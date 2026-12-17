"""Compare: see and hear the audio from before the last change, without undoing it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot

from audamix.dsp import effects
from audamix_frontend.real_backend import AudioProject
from audamix_frontend.window import MainWindow

RATE = 8000


def tone_file(path: Path) -> str:
    sf.write(path, 0.2 * np.sin(np.arange(RATE * 4) / 5), RATE, subtype="FLOAT")
    return str(path)


@pytest.fixture
def project(tmp_path: Path) -> AudioProject:
    project = AudioProject()
    assert project.open_file(tone_file(tmp_path / "a.wav"))[0]
    return project


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    window = MainWindow(settings=QSettings(str(tmp_path / "c.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.open_path(tone_file(tmp_path / "a.wav"))
    return window


def peak(path: str) -> float:
    return float(np.max(np.abs(sf.read(path)[0])))


def test_preview_waveform_and_meter_switch_but_the_project_does_not(
        project: AudioProject, tmp_path: Path) -> None:
    assert not project.can_compare()
    project.apply_effect("gain", {"dB": -20.0})
    assert project.can_compare()
    after = project.preview_path()
    project.set_compare(True)
    before = project.preview_path()
    assert peak(before) == pytest.approx(0.2, abs=1e-3)
    assert peak(after) == pytest.approx(0.02, abs=1e-3)
    snapshot = project.snapshot()
    assert snapshot is not None and max(p for p, _ in snapshot.channel_peaks[0]) == pytest.approx(0.2, abs=1e-3)
    assert project.level_at(1.0)[0] == pytest.approx(0.2, abs=1e-3)
    assert project.export_file(str(tmp_path / "out.wav"))[0]  # always saves the changed audio
    assert peak(str(tmp_path / "out.wav")) == pytest.approx(0.02, abs=1e-3)
    project.set_compare(False)
    assert project.preview_path() == after  # not rendered again
    assert project.unsaved() == ()
    assert project.can_undo() and not project.can_redo()


def test_notes_are_skipped_and_undo_ends_the_comparison(project: AudioProject) -> None:
    project.add_label(0.5, 1.0, "note")
    assert not project.can_compare()  # the audio is still the original
    project.apply_effect("gain", {"dB": -20.0})
    project.add_label(1.5, 2.0, "second")
    project.set_compare(True)
    assert project.level_at(1.0)[0] == pytest.approx(0.2, abs=1e-3)
    project.undo()
    assert not project.comparing()
    assert project.level_at(1.0)[0] == pytest.approx(0.02, abs=1e-3)


def test_old_previews_are_deleted(project: AudioProject) -> None:
    for gain in (1.0, 0.9, 0.8, 0.7):
        project.set_controls(gain, 0.0)
        path = Path(project.preview_path())
    assert len(list(path.parent.iterdir())) == 2


def test_button_locks_editing_and_restores_the_view(window: MainWindow) -> None:
    compare = window.commands["compare"]
    assert not compare.isEnabled()
    window._set_selection(1.0, 2.0)
    window.commands["delete"].trigger()
    window._set_selection(0.5, 1.0)
    window.commands["fit_selection"].trigger()
    view = (window.view.offset, window.view.seconds_per_pixel)
    compare.trigger()
    assert window.project.comparing() and compare.isChecked()
    assert window.view.duration == pytest.approx(4.0)
    assert "before the last change" in window.track_info.text()
    for name in ("export", "undo", "cut", "paste", "normalize", "generate_tone", "add_label"):
        assert not window.commands[name].isEnabled(), name
    assert window.commands["play"].isEnabled()
    compare.trigger()
    assert not window.project.comparing() and not compare.isChecked()
    assert window.view.duration == pytest.approx(3.0)
    assert window.selection == pytest.approx((0.5, 1.0))
    assert (window.view.offset, window.view.seconds_per_pixel) == pytest.approx(view)
    assert window.commands["undo"].isEnabled()


def test_playback_continues_at_the_same_place(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window.project.apply_effect("gain", {"dB": -20.0})
    window._refresh()
    calls: list[tuple[str, object]] = []
    transport = window.transport
    monkeypatch.setattr(transport, "is_playing", lambda: True)
    monkeypatch.setattr(transport, "position", lambda: 1.25)
    for name in ("load", "seek", "play"):
        monkeypatch.setattr(transport, name, lambda *a, name=name: calls.append((name, a)))
    window.commands["compare"].trigger()
    assert [name for name, _ in calls] == ["load", "seek", "play"]
    assert calls[1][1] == (1.25,)


def test_ai_declip_is_a_normal_effect_that_asks_first(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    assert effects.is_ai_effect("ai_declip") and effects.SPECS["ai_declip"].warning
    asked: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: asked.append(args[2])
                        or QMessageBox.StandardButton.Cancel)
    window.commands["ai_declip"].trigger()
    assert "music" in asked[0]
    assert window._effect_thread is None and not window.project.can_undo()


def test_ai_declip_refusal_is_shown_as_is(project: AudioProject, monkeypatch: pytest.MonkeyPatch) -> None:
    class Model:
        def declip(self, audio: object) -> tuple[object, str]:
            return audio, "No clipping found."

    monkeypatch.setattr(effects, "_audio_ai", lambda title: Model())
    assert project.apply_effect("ai_declip", {}) == (False, "No clipping found.")
    assert not project.can_undo()
