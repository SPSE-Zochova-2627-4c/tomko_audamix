"""The bar on the left: click, drag, wheel and menu zoom of the amplitude or frequency scale."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from audamix_frontend.widgets import AXIS_WIDTH, FULL_AMPLITUDE, WaveformView, scale_ticks, zoom_span
from audamix_frontend.window import MainWindow

RATE = 8000
LEFT = Qt.MouseButton.LeftButton
FULL = (-FULL_AMPLITUDE, FULL_AMPLITUDE)


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    times = np.arange(RATE * 2) / RATE
    tone = 0.1 * np.sin(2 * np.pi * 1000 * times)
    sf.write(tmp_path / "a.wav", np.stack((tone, tone), axis=1), RATE)
    window = MainWindow(settings=QSettings(str(tmp_path / "z.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.show()
    window.open_path(str(tmp_path / "a.wav"))
    return window


def wheel(wave: WaveformView, y: int, turn: int, modifiers: Qt.KeyboardModifier) -> None:
    at = QPointF(10, y)
    wave.wheelEvent(QWheelEvent(at, wave.mapToGlobal(at), QPoint(), QPoint(0, turn), Qt.MouseButton.NoButton,
                                modifiers, Qt.ScrollPhase.NoScrollPhase, False))


def test_zoom_keeps_the_anchor_and_the_limits() -> None:
    assert zoom_span(0, 100, 2, 25, 0, 100, 1) == (12.5, 62.5)  # 25 stays a quarter of the way up
    assert zoom_span(12.5, 62.5, 0.5, 25, 0, 100, 1) == (0, 100)
    assert zoom_span(0, 100, 1000, 100, 0, 100, 10) == (90, 100)
    assert zoom_span(0, 100, 2, 0, 0, 100, 500) == (0, 100)  # the whole scale is below the smallest span


def test_ticks_are_round_and_spaced() -> None:
    assert scale_ticks(-1.16, 1.16, 200) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    for low, high in ((0, 22050), (4000, 4500), (-0.01, 0.01)):
        ticks = scale_ticks(low, high, 300)
        assert len(ticks) >= 3 and low <= ticks[0] and ticks[-1] <= high + 1e-9
        assert (ticks[1] - ticks[0]) / (high - low) * 300 >= 29.9


def test_click_zooms_in_and_shift_click_zooms_out(window: MainWindow) -> None:
    wave = window.waveform
    zero = QPoint(10, wave.height() // 4)  # the zero line of the first of two channels
    QTest.mouseClick(wave, LEFT, pos=zero)
    low, high = wave.amplitude_range
    assert high - low == pytest.approx(FULL_AMPLITUDE) and abs(low + high) < 0.05
    assert window.selection == (0.0, 0.0)  # the bar never touches the selection
    QTest.mouseClick(wave, LEFT, Qt.KeyboardModifier.ShiftModifier, zero)
    assert wave.amplitude_range == pytest.approx(FULL)
    QTest.mouseDClick(wave, LEFT, pos=zero)
    assert window.selection == (0.0, 0.0)


def test_drag_zooms_to_a_range_inside_one_channel(window: MainWindow) -> None:
    wave = window.waveform
    window.commands["spectrogram"].trigger()
    lane = wave.height() / 2
    QTest.mousePress(wave, LEFT, pos=QPoint(10, round(lane * 0.5)))
    QTest.mouseMove(wave, QPoint(10, wave.height()))  # into the second channel: stops at the edge
    QTest.mouseRelease(wave, LEFT, pos=QPoint(10, wave.height()))
    assert wave.frequency_range == pytest.approx((0, 2000), abs=40)
    assert wave.amplitude_range == FULL  # each view has its own zoom


def test_wheel_zooms_with_ctrl_and_scrolls_without(window: MainWindow) -> None:
    wave = window.waveform
    window.commands["spectrogram"].trigger()
    seconds = window.view.seconds_per_pixel
    for _ in range(4):
        wheel(wave, wave.height() // 2 - 1, 120, Qt.KeyboardModifier.ControlModifier)
    low, high = wave.vertical_range()
    assert low < 50 and high < 2000
    wheel(wave, 20, 120, Qt.KeyboardModifier.NoModifier)
    assert wave.vertical_range()[0] > low
    for _ in range(50):
        wheel(wave, 20, 120, Qt.KeyboardModifier.NoModifier)
    assert wave.vertical_range()[1] == pytest.approx(RATE / 2)
    assert window.view.seconds_per_pixel == seconds


def test_menu_fits_and_resets(window: MainWindow) -> None:
    wave = window.waveform
    actions = {action.text(): action for action in wave.axis_menu().actions()}
    assert not actions["Zoom Out"].isEnabled()
    actions["Fit to Loudest Peak"].trigger()
    assert wave.amplitude_range == pytest.approx((-0.105, 0.105), abs=0.001)
    actions = {action.text(): action for action in wave.axis_menu().actions()}
    actions["Reset to Full Scale"].trigger()
    assert wave.amplitude_range == FULL
    window.commands["spectrogram"].trigger()
    wave.zoom_vertical(4.0)
    assert wave.frequency_range is not None
    actions = {action.text(): action for action in wave.axis_menu().actions()}
    actions["Fit All Frequencies"].trigger()
    assert wave.frequency_range is None


def test_opening_a_file_shows_the_whole_scale(window: MainWindow, tmp_path: Path) -> None:
    window.waveform.zoom_vertical(4.0)
    window.open_path(str(tmp_path / "a.wav"))
    assert window.waveform.amplitude_range == FULL


def test_fit_project_shows_the_end_of_the_track(window: MainWindow) -> None:
    window.commands["fit_project"].trigger()
    assert window.view.x_at(window.view.duration) + AXIS_WIDTH == pytest.approx(window.waveform.width())
