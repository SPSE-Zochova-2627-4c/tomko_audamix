"""Zooming in on time: real samples instead of a fixed number of points per track."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from audamix.dsp import editing
from audamix_frontend.wave_data import BLOCK, WaveData
from audamix_frontend.widgets import AXIS_WIDTH, ViewState
from audamix_frontend.window import MainWindow

RATE = 44100


@pytest.mark.parametrize("step", [1, 7, 4 * BLOCK])
def test_columns_match_the_samples(step: int) -> None:
    samples = np.random.default_rng(0).normal(0, 0.3, (40_000, 2))
    edges = np.arange(0, 40_000, step)
    low, high, rms = WaveData(samples).columns(1, edges)
    for index in (0, 5, len(edges) - 2):
        part = samples[edges[index]:edges[index + 1], 1]
        assert (low[index], high[index]) == (part.min(), part.max())
        assert rms[index] == pytest.approx(np.sqrt(np.mean(part ** 2)))


def test_overview_never_misses_a_click() -> None:
    samples = np.zeros(1_000_003)
    samples[-1], samples[500_000] = 0.9, -0.8
    low, high, _ = WaveData(samples).columns(0, np.linspace(0, samples.size, 301).astype(np.int64))
    assert low.min() == -0.8 and high[-1] == 0.9


def test_very_short_audio() -> None:
    low, high, rms = WaveData(np.array([0.5])).columns(0, np.array([0, 1, 1]))
    assert low.tolist() == high.tolist() == rms.tolist() == [0.5, 0.5]


def test_spectrogram_part_is_placed_in_time() -> None:
    samples = np.zeros(RATE)
    samples[RATE // 2:] = np.sin(2 * np.pi * 5000 * np.arange(RATE - RATE // 2) / RATE)
    part = editing.spectrogram_part(samples, RATE * 0.4, RATE * 0.6, 200)
    assert part.shape == (513, 200)
    row = 512 - round(5000 / (RATE / 1024))
    assert part[row, 85] < part[row, 115] and part[row, 150] > 200 and part[row, 50] < 50
    assert editing.spectrogram_part(samples, 0, RATE, 10).shape == (513, 10)  # reaches past both ends


def test_view_zooms_to_single_samples() -> None:
    view = ViewState()
    for _ in range(60):
        view.zoom(2.0, 100, 1000)
    assert view.seconds_per_pixel * RATE < 0.1


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    window = MainWindow(settings=QSettings(str(tmp_path / "d.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.show()
    times = np.arange(RATE * 60) / RATE
    sf.write(tmp_path / "a.wav", 0.5 * np.sin(2 * np.pi * 440 * times), RATE)
    window.open_path(str(tmp_path / "a.wav"))
    return window


@pytest.mark.parametrize("seconds", [60.0, 5.0, 0.05, 0.002])
def test_every_zoom_draws_and_scrolls(window: MainWindow, seconds: float) -> None:
    window._set_selection(1.0, 59.0)  # far outside the view when zoomed in
    window.project.add_label(1.0, 59.0, "long note")
    window._refresh()
    window.view.fit(30.0, 30.0 + seconds, window._time_width())
    window._sync_view()
    image = window.grab().toImage()
    assert not image.isNull()
    before = window.view.offset
    window._scroll_wheel(1)
    if seconds < 60:
        moved = window.view.offset - before
        assert moved == pytest.approx(window._time_width() * window.view.seconds_per_pixel / 8, rel=0.02)
    lane = window.waveform._cache.toImage()
    lit = [x for x in range(AXIS_WIDTH + 5, lane.width() - 5, 7)
           if any(lane.pixelColor(x, y).blue() > 200 for y in range(lane.height()))]
    assert len(lit) > 50  # the wave has no gaps


def test_sharp_spectrogram_arrives_after_a_pause(window: MainWindow, qtbot: QtBot) -> None:
    window.commands["spectrogram"].trigger()
    window.view.fit(30.0, 30.5, window._time_width())
    window._sync_view()
    wave = window.waveform
    qtbot.waitUntil(lambda: wave._detail is not None and wave._detail[0] == wave._detail_key(), timeout=3000)
    assert wave._detail is not None and wave._detail[1][0].width() == window._time_width()
    window._scroll_wheel(1)
    assert wave._current_detail() is None  # another part: the overview is shown until it is computed
