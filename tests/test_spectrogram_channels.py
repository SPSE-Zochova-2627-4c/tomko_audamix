"""One spectrogram per channel: editing helper, backend and the waveform widget."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from audamix.dsp import editing
from audamix_frontend.real_backend import AudioProject
from audamix_frontend.window import MainWindow

RATE = 8000


def stereo_file(path: Path) -> None:
    """Left: 1 kHz tone. Right: 3 kHz tone. Different on purpose, so the channels can be told apart."""
    times = np.arange(RATE * 2) / RATE
    left = 0.5 * np.sin(2 * np.pi * 1000 * times)
    right = 0.5 * np.sin(2 * np.pi * 3000 * times)
    sf.write(path, np.stack((left, right), axis=1), RATE)


def brightest_frequency(image: np.ndarray) -> float:
    row = int(np.argmax(image[:, image.shape[1] // 2]))
    return (image.shape[0] - 1 - row) * RATE / 1024  # row 0 is Nyquist


def test_each_channel_gets_its_own_spectrogram() -> None:
    times = np.arange(RATE * 2) / RATE
    samples = np.stack((np.sin(2 * np.pi * 1000 * times), np.sin(2 * np.pi * 3000 * times)), axis=1)
    images = editing.spectrogram_channels(samples, RATE, columns=100)
    assert len(images) == 2
    assert abs(brightest_frequency(images[0]) - 1000) < 20
    assert abs(brightest_frequency(images[1]) - 3000) < 20


def test_mono_audio_gives_one_spectrogram() -> None:
    samples = np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)
    assert len(editing.spectrogram_channels(samples, RATE, columns=50)) == 1


def test_backend_returns_one_image_per_channel(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    stereo_file(path)
    project = AudioProject()
    assert project.open_file(str(path))[0]
    images = project.spectrogram()
    assert images is not None and len(images) == 2
    assert project.spectrogram() is images  # cached until the audio changes


def test_window_draws_a_lane_per_channel(qtbot: QtBot, tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    stereo_file(path)
    window = MainWindow(settings=QSettings(str(tmp_path / "w.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.open_path(str(path))
    window.commands["spectrogram"].trigger()
    assert window.waveform._spectrogram is not None
    assert len(window.waveform._spectrogram) == 2
    assert window.waveform._lane_name(0, 2) == "Left"
    assert window.waveform._lane_name(1, 2) == "Right"
    window.commands["spectrogram"].trigger()
    assert window.waveform._spectrogram is None
