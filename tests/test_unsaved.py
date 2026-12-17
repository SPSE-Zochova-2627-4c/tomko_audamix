"""Unsaved work: when it counts as unsaved, and what the window does before throwing it away."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from audamix_frontend.real_backend import AudioProject
from audamix_frontend.window import MainWindow


def tone_file(path: Path) -> str:
    sf.write(path, 0.2 * np.sin(np.arange(16000) / 5), 8000)
    return str(path)


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    window = MainWindow(settings=QSettings(str(tmp_path / "u.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.open_path(tone_file(tmp_path / "a.wav"))
    return window


def answer(monkeypatch: pytest.MonkeyPatch, reply: str) -> list[tuple[str, ...]]:
    asked: list[tuple[str, ...]] = []
    monkeypatch.setattr(MainWindow, "_ask_unsaved", lambda self, unsaved: asked.append(unsaved) or reply)
    return asked


def test_undo_back_to_the_saved_audio_is_not_unsaved(tmp_path: Path) -> None:
    project = AudioProject()
    assert project.unsaved() == ()
    project.open_file(tone_file(tmp_path / "a.wav"))
    assert project.unsaved() == ()
    project.apply_effect("gain", {"dB": -3.0})
    assert project.unsaved() == ("audio",)
    project.undo()
    assert project.unsaved() == ()
    project.redo()
    assert project.export_file(str(tmp_path / "b.wav"))[0]
    assert project.unsaved() == ()
    project.undo()
    assert project.unsaved() == ("audio",)


def test_notes_and_generated_audio_count_too(tmp_path: Path) -> None:
    project = AudioProject()
    project.edit("generate_silence", {"duration": 1.0, "at": 0.0})
    assert project.unsaved() == ("audio",)
    project.open_file(tone_file(tmp_path / "a.wav"))
    project.add_label(0.1, 0.2, "note")
    assert project.unsaved() == ("notes",)
    assert project.export_labels(str(tmp_path / "n.txt"))[0]
    assert project.unsaved() == ()


def test_nothing_is_asked_without_changes(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = answer(monkeypatch, "cancel")
    assert "not saved" not in window.track_info.text() and not window.isWindowModified()
    window.commands["close_track"].trigger()
    assert asked == [] and window.project.snapshot() is None


def test_cancel_keeps_the_track(window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked = answer(monkeypatch, "cancel")
    window.project.apply_effect("gain", {"dB": -3.0})
    window._refresh()
    assert "not saved" in window.track_info.text() and window.isWindowModified()
    window.show()
    window.commands["close_track"].trigger()
    window.open_path(tone_file(tmp_path / "other.wav"))
    assert not window.close() and window.isVisible()
    track = window.project.snapshot()
    assert track is not None and track.name == "a.wav" and len(asked) == 3


def test_discard_lets_the_track_go(window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answer(monkeypatch, "discard")
    window.project.apply_effect("gain", {"dB": -3.0})
    window.open_path(tone_file(tmp_path / "other.wav"))
    track = window.project.snapshot()
    assert track is not None and track.name == "other.wav"


@pytest.mark.parametrize("finished", [True, False])
def test_save_closes_only_when_it_was_finished(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                               tmp_path: Path, finished: bool) -> None:
    answer(monkeypatch, "save")

    def export(self: MainWindow) -> None:
        if finished:  # otherwise the user closed the save dialog
            self.project.export_file(str(tmp_path / "out.wav"))

    monkeypatch.setattr(MainWindow, "_export", export)
    window.project.apply_effect("gain", {"dB": -3.0})
    window.commands["close_track"].trigger()
    assert (window.project.snapshot() is None) == finished


def test_undoing_a_cut_restores_the_visible_length(window: MainWindow) -> None:
    window._set_selection(0.5, 1.0)
    window.commands["delete"].trigger()
    assert window.view.duration == pytest.approx(1.5)
    window.commands["undo"].trigger()
    assert window.view.duration == pytest.approx(2.0)
