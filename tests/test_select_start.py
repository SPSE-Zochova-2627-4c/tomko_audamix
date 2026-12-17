"""The beginning and the end of the track are easy to hit with the mouse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from audamix_frontend.widgets import AXIS_WIDTH
from audamix_frontend.window import MainWindow

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    window = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.show()
    sf.write(tmp_path / "a.wav", np.full(8000 * 10, 0.1), 8000)
    window.open_path(str(tmp_path / "a.wav"))
    return window


def drag(window: MainWindow, start: int, end: int) -> None:
    QTest.mousePress(window.waveform, LEFT, pos=QPoint(start, 50))
    QTest.mouseMove(window.waveform, QPoint(end, 50))
    QTest.mouseRelease(window.waveform, LEFT, pos=QPoint(end, 50))


@pytest.mark.parametrize("offset", [-14, -1, 0, 5])
def test_dragging_from_around_the_start_selects_from_zero(window: MainWindow, offset: int) -> None:
    scale = window.waveform.amplitude_range
    drag(window, AXIS_WIDTH + offset, AXIS_WIDTH + 200)
    assert window.selection == pytest.approx((0.0, 200 * window.view.seconds_per_pixel))
    assert window.selection[0] == 0.0
    assert window.waveform.amplitude_range == scale  # did not zoom
    if offset < 0:  # works again when a selection already begins there
        drag(window, AXIS_WIDTH + offset, AXIS_WIDTH + 300)
        assert window.selection == pytest.approx((0.0, 300 * window.view.seconds_per_pixel))


def test_dragging_back_to_the_start_and_to_the_end(window: MainWindow) -> None:
    drag(window, AXIS_WIDTH + 200, AXIS_WIDTH + 4)
    assert window.selection[0] == 0.0
    drag(window, AXIS_WIDTH + 400, window.waveform.width() - 4)
    assert window.selection[1] == window.view.duration


def test_the_rest_of_the_bar_still_zooms(window: MainWindow) -> None:
    QTest.mouseClick(window.waveform, LEFT, pos=QPoint(10, 50))
    assert window.waveform.amplitude_range != (-1.0, 1.0)
    low, high = window.waveform.amplitude_range
    window.view.seconds_per_pixel /= 10
    window._sync_view()
    window.scrollbar.setValue(window.scrollbar.maximum())  # the beginning is not visible now
    QTest.mouseClick(window.waveform, LEFT, pos=QPoint(AXIS_WIDTH - 5, 50))
    assert window.waveform.amplitude_range[1] - window.waveform.amplitude_range[0] < high - low
    assert window.selection == (0.0, 0.0)
