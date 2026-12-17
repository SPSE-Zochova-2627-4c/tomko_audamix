"""Custom timeline and waveform widgets plus selection controls."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPoint, QRectF, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QCursor,
    QFont,
    QHelpEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QToolTip, QWidget

from .model import Label, TrackSnapshot
from .numbers import DecimalSpinBox
from .theme import color


def _heat_table() -> list[int]:
    """256-entry color table running black → blue → magenta → yellow → white."""
    stops = ((0.0, (8, 8, 24)), (0.35, (40, 60, 170)), (0.65, (200, 60, 120)),
             (0.85, (250, 190, 60)), (1.0, (255, 255, 235)))
    table = []
    for index in range(256):
        position = index / 255
        for (a, ca), (b, cb) in zip(stops, stops[1:], strict=False):
            if position <= b:
                f = (position - a) / (b - a)
                r, g, bl = (round(x + (y - x) * f) for x, y in zip(ca, cb, strict=True))
                table.append(0xFF000000 | (r << 16) | (g << 8) | bl)
                break
    return table


_HEAT = _heat_table()


class ViewState:
    """Shared time-to-pixel mapping for ruler and waveform."""

    def __init__(self) -> None:
        self.offset = 0.0
        self.seconds_per_pixel = 0.15
        self.duration = 90.0

    def time_at(self, x: float) -> float:
        return min(self.duration, max(0.0, self.offset + x * self.seconds_per_pixel))

    def x_at(self, seconds: float) -> float:
        return (seconds - self.offset) / self.seconds_per_pixel

    def zoom(self, factor: float, anchor_x: float, width: int) -> None:
        anchor_time = self.time_at(anchor_x)
        self.seconds_per_pixel = max(0.001, min(10.0, self.seconds_per_pixel / factor))
        self.offset = max(0.0, min(self.duration - width * self.seconds_per_pixel,
                                   anchor_time - anchor_x * self.seconds_per_pixel))

    def fit(self, start: float, end: float, width: int) -> None:
        span = max(0.1, end - start)
        self.seconds_per_pixel = span / max(1, width)
        self.offset = max(0.0, start)


def _sharp_pixmap(widget: QWidget, background: QColor) -> QPixmap:
    """A pixmap with the size of *widget* in real screen pixels.

    Without the pixel ratio, Qt stretches the picture on a scaled display and the text gets blurry.
    """
    ratio = widget.devicePixelRatioF()
    pixmap = QPixmap(math.ceil(widget.width() * ratio), math.ceil(widget.height() * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(background)
    return pixmap


AXIS_WIDTH = 44  # the bar on the left with the amplitude or frequency scale; click it to zoom
EDGE_GRAB_PIXELS = 6
DRAG_PIXELS = 4  # a shorter vertical drag on the bar counts as a click

FULL_AMPLITUDE = 1.16  # the whole amplitude scale, with a little air above full scale
MIN_AMPLITUDE_SPAN = 0.02
MIN_FREQUENCY_SPAN = 500.0  # about ten rows of the spectrogram at 44.1 kHz
AXIS_HELP = ("Click to zoom in, Shift+click to zoom out, drag to zoom to a range.\n"
             "Ctrl+wheel zooms, the wheel scrolls. Right-click for Fit and Reset.")


def zoom_span(low: float, high: float, factor: float, anchor: float, bottom: float, top: float,
              smallest: float) -> tuple[float, float]:
    """Zoom the range *low..high* around *anchor*, which keeps its place; stay inside *bottom..top*."""
    span = min(top - bottom, max(min(smallest, top - bottom), (high - low) / factor))
    start = anchor - (anchor - low) / (high - low) * span
    start = max(bottom, min(top - span, start))
    return start, start + span


def scale_ticks(low: float, high: float, height: float, min_gap: float = 30.0) -> list[float]:
    """Round values between *low* and *high* that stay at least *min_gap* pixels apart."""
    rough = (high - low) * min_gap / max(1.0, height)
    power = 10.0 ** math.floor(math.log10(rough))
    step = next(power * m for m in (1, 2, 2.5, 5, 10) if power * m >= rough * (1 - 1e-9))
    return [i * step for i in range(math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9) + 1)]


def _zoom_cursor() -> QCursor:
    """A magnifier, so the bar on the left shows that it can be zoomed."""
    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for shade, width in (("#000000", 5), ("#ffffff", 2)):  # the dark outline keeps it visible on any theme
        painter.setPen(QPen(QColor(shade), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawEllipse(4, 4, 11, 11)
        painter.drawLine(14, 14, 20, 20)
        painter.drawLine(7, 10, 12, 10)
        painter.drawLine(10, 7, 10, 12)
    painter.end()
    return QCursor(pixmap, 9, 9)


class TimelineRuler(QWidget):
    seek_requested = Signal(float)

    def __init__(self, view: ViewState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view = view
        self.theme = "dark"
        self._cache = QPixmap()
        self.playhead: float | None = None
        self.selection = (0.0, 0.0)
        self.setFixedHeight(31)

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.rebuild()

    def set_playhead(self, seconds: float | None) -> None:
        self.playhead = seconds
        self.update()

    def set_selection(self, start: float, end: float) -> None:
        self.selection = (start, end)
        self.update()

    def rebuild(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        self._cache = _sharp_pixmap(self, color(self.theme, "ruler"))
        painter = QPainter(self._cache)
        font = painter.font()
        font.setFeature(QFont.Tag("tnum"), 1)  # digits of equal width, so all labels line up
        painter.setFont(font)
        tick_pen, text_pen = QPen(color(self.theme, "muted")), QPen(color(self.theme, "text"))
        target_pixels = 85
        rough = self.view.seconds_per_pixel * target_pixels
        power = 10 ** math.floor(math.log10(max(rough, 0.001)))
        step = min((power, 2 * power, 5 * power, 10 * power), key=lambda value: abs(value - rough))
        first = math.ceil(self.view.offset / step) * step
        tick = first
        while tick <= self.view.time_at(self.width() - AXIS_WIDTH):
            x = round(self.view.x_at(tick)) + AXIS_WIDTH
            painter.setPen(tick_pen)
            painter.drawLine(x, 20, x, 30)
            painter.setPen(text_pen)
            label = f"{tick:.1f}s" if step < 1 else f"{int(tick // 60):02d}:{int(tick % 60):02d}"
            painter.drawText(x + 3, 15, label)
            tick += step
        painter.end()
        self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.rebuild()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        if self._cache.devicePixelRatio() != self.devicePixelRatioF():  # moved to another screen
            self.rebuild()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
        start, end = self.selection
        if end > start:
            band = color(self.theme, "selection")
            band.setAlpha(80)
            x0 = round(self.view.x_at(start)) + AXIS_WIDTH
            x1 = round(self.view.x_at(end)) + AXIS_WIDTH
            painter.fillRect(x0, 0, max(1, x1 - x0), self.height(), band)
        # Playback marker: a small downward triangle, shown only while audio plays or is paused.
        if self.playhead is None:
            return
        x = round(self.view.x_at(self.playhead)) + AXIS_WIDTH
        if AXIS_WIDTH <= x <= self.width():
            marker = color(self.theme, "playhead")
            painter.setPen(marker)
            painter.setBrush(marker)
            painter.drawPolygon([QPoint(x - 5, self.height() - 12), QPoint(x + 5, self.height() - 12),
                                 QPoint(x, self.height() - 2)])
            painter.drawLine(x, self.height() - 2, x, self.height())

    def _seek_to(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.seek_requested.emit(self.view.time_at(max(0.0, event.position().x() - AXIS_WIDTH)))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._seek_to(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._seek_to(event)


class WaveformView(QWidget):
    selection_changed = Signal(float, float)
    zoom_requested = Signal(float, float)
    scroll_requested = Signal(int)
    resized = Signal()

    def __init__(self, view: ViewState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view = view
        self.theme = "dark"
        self.track: TrackSnapshot | None = None
        self.selection = (0.0, 0.0)
        self.playhead: float | None = None  # playback position; ``None`` while stopped
        self._anchor: float | None = None  # fixed end of the selection being dragged
        self._spectrogram: list[QImage] | None = None  # one image per channel
        # The visible part of the vertical scale, shared by all channels.
        self.amplitude_range = (-FULL_AMPLITUDE, FULL_AMPLITUDE)
        self.frequency_range: tuple[float, float] | None = None  # Hz; None shows everything
        self._axis_drag: tuple[float, float] | None = None  # y where a drag on the left bar began, y now
        self._zoom_cursor = _zoom_cursor()
        self._spectrogram_data: tuple[NDArray[np.uint8], ...] | None = None
        self._cache = QPixmap()
        self._selection_color = color(self.theme, "selection")
        self._selection_color.setAlpha(95)
        self._playhead_pen = QPen(color(self.theme, "playhead"), 2)
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # so arrow keys leave the sliders

    def set_track(self, track: TrackSnapshot | None) -> None:
        if track is None or (self.track is not None and track.sample_rate != self.track.sample_rate):
            self.frequency_range = None  # the scale ends at another frequency now
        self.track = track
        self.rebuild()

    def set_spectrogram(self, data: tuple[NDArray[np.uint8], ...] | None) -> None:
        """Show one spectrogram per channel, or the waveform when ``None``.

        Rebuilds on next set_track.
        """
        if data is self._spectrogram_data:
            return
        self._spectrogram_data = data
        if data is None:
            self._spectrogram = None
        else:
            self._spectrogram = [self._heat_image(channel) for channel in data]

    # --- vertical scale ---

    def _lanes(self) -> int:
        if self._spectrogram is not None:
            return len(self._spectrogram)
        return self.track.channels if self.track is not None else 1

    def _limits(self) -> tuple[float, float, float]:
        """Lowest value, highest value and smallest span of the current vertical scale."""
        if self._spectrogram is not None:
            assert self.track is not None
            return 0.0, self.track.sample_rate / 2, MIN_FREQUENCY_SPAN
        return -FULL_AMPLITUDE, FULL_AMPLITUDE, MIN_AMPLITUDE_SPAN

    def vertical_range(self) -> tuple[float, float]:
        """The visible amplitudes, or the visible frequencies when the spectrogram is shown."""
        if self._spectrogram is None:
            return self.amplitude_range
        return self.frequency_range or self._limits()[:2]

    def set_vertical_range(self, low: float, high: float) -> None:
        if self._spectrogram is None:
            self.amplitude_range = (low, high)
        else:
            self.frequency_range = None if (low, high) == self._limits()[:2] else (low, high)
        self.rebuild()

    def reset_vertical(self) -> None:
        """Show the whole scale again, for the waveform and for the spectrogram."""
        self.amplitude_range = (-FULL_AMPLITUDE, FULL_AMPLITUDE)
        self.frequency_range = None
        self.rebuild()

    def zoom_vertical(self, factor: float, anchor: float | None = None) -> None:
        """Zoom around *anchor* (a value on the scale), or around the middle."""
        low, high = self.vertical_range()
        bottom, top, smallest = self._limits()
        middle = (low + high) / 2 if anchor is None else anchor
        self.set_vertical_range(*zoom_span(low, high, factor, middle, bottom, top, smallest))

    def fit_vertical(self) -> None:
        """Waveform: make the loudest peak fill the height. Spectrogram: show all frequencies."""
        bottom, top, smallest = self._limits()
        if self._spectrogram is None and self.track is not None:
            channels = self.track.channel_peaks or (self.track.peaks,)
            loudest = max((peak for channel in channels for peak, _ in channel), default=0.0)
            if loudest > 0:
                top = min(top, max(smallest / 2, loudest * 1.05))
                bottom = -top
        self.set_vertical_range(bottom, top)

    def _value_at(self, y: float, lane: int) -> float:
        low, high = self.vertical_range()
        height = self.height() / self._lanes()
        return high - min(1.0, max(0.0, (y - lane * height) / height)) * (high - low)

    def _lane_at(self, y: float) -> int:
        return min(self._lanes() - 1, max(0, int(y * self._lanes() / max(1, self.height()))))

    def _on_axis(self, x: float) -> bool:
        return self.track is not None and x < AXIS_WIDTH

    def _finish_axis_drag(self, zoom_out: bool) -> None:
        assert self._axis_drag is not None
        start, end = self._axis_drag
        self._axis_drag = None
        lane = self._lane_at(start)
        if abs(end - start) < DRAG_PIXELS:
            self.zoom_vertical(0.5 if zoom_out else 2.0, self._value_at(start, lane))
            return
        low, high = sorted((self._value_at(start, lane), self._value_at(end, lane)))
        bottom, top, smallest = self._limits()
        middle = (low + high) / 2
        span = min(top - bottom, max(smallest, high - low))
        low = max(bottom, min(top - span, middle - span / 2))
        self.set_vertical_range(low, low + span)

    def axis_menu(self, anchor: float | None = None) -> QMenu:
        menu = QMenu(self)
        low, high = self.vertical_range()
        bottom, top, smallest = self._limits()
        zoomed = high - low < (top - bottom) * 0.999
        menu.addAction("Zoom In", lambda: self.zoom_vertical(2.0, anchor)).setEnabled(
            high - low > min(smallest, top - bottom) * 1.001)
        menu.addAction("Zoom Out", lambda: self.zoom_vertical(0.5, anchor)).setEnabled(zoomed)
        menu.addSeparator()
        if self._spectrogram is None:
            menu.addAction("Fit to Loudest Peak", self.fit_vertical)
            reset = menu.addAction("Reset to Full Scale", lambda: self.set_vertical_range(bottom, top))
            reset.setEnabled(zoomed)
        else:
            menu.addAction("Fit All Frequencies", self.fit_vertical).setEnabled(zoomed)
        return menu

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        if not self._on_axis(event.pos().x()):
            event.ignore()
            return
        y = event.pos().y()
        menu = self.axis_menu(self._value_at(y, self._lane_at(y)))
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(event.globalPos())

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and isinstance(event, QHelpEvent):
            if self._on_axis(event.pos().x()):
                QToolTip.showText(event.globalPos(), AXIS_HELP, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    @staticmethod
    def _heat_image(data: NDArray[np.uint8]) -> QImage:
        stride = (data.shape[1] + 3) & ~3  # QImage scanlines are 32-bit aligned
        padded = np.zeros((data.shape[0], stride), dtype=np.uint8)
        padded[:, :data.shape[1]] = data
        image = QImage(padded.data, data.shape[1], data.shape[0], stride,
                       QImage.Format.Format_Indexed8)
        image.setColorTable(_HEAT)
        return image.copy()  # detach from the NumPy buffer

    @staticmethod
    def _lane_name(lane: int, lanes: int) -> str:
        if lanes == 2:
            return ("Left", "Right")[lane]
        return f"Channel {lane + 1}"

    def _draw_axis(self, painter: QPainter, top: float, height: float, right: int) -> None:
        """Scale labels in the left bar plus faint gridlines. Both scales are linear."""
        low, high = self.vertical_range()
        painter.save()
        painter.setClipRect(QRectF(0, top, max(right, AXIS_WIDTH), height))
        font = painter.font()
        font.setPointSizeF(8)
        painter.setFont(font)
        grid = color(self.theme, "text")
        grid.setAlpha(40 if self._spectrogram is not None else 18)
        for value in scale_ticks(low, high, height):
            y = top + height * (high - value) / (high - low)
            painter.setPen(QPen(grid))
            painter.drawLine(AXIS_WIDTH, round(y), right, round(y))
            painter.setPen(QPen(color(self.theme, "muted")))
            painter.drawLine(AXIS_WIDTH - 5, round(y), AXIS_WIDTH - 1, round(y))
            if self._spectrogram is not None:
                label = f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"
            else:
                label = f"{value:.4g}".replace("-", "−")
            # Clamp so the top and bottom labels stay inside the lane instead of being clipped.
            middle = max(top + 8, min(y, top + height - 8))
            painter.drawText(QRectF(0, middle - 8, AXIS_WIDTH - 8, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
        painter.restore()

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self._selection_color = color(theme, "selection")
        self._selection_color.setAlpha(95)
        self._playhead_pen = QPen(color(theme, "playhead"), 2)
        self.rebuild()

    def set_selection(self, start: float, end: float) -> None:
        self.selection = (start, end)
        self.update()

    def set_playhead(self, seconds: float | None) -> None:
        if seconds != self.playhead:
            self.playhead = seconds
            self.update()

    def rebuild(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        self._cache = _sharp_pixmap(self, color(self.theme, "background"))
        painter = QPainter(self._cache)
        painter.setPen(QPen(color(self.theme, "border")))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self.track is not None:
            ruler_width = AXIS_WIDTH
            painter.fillRect(1, 1, ruler_width - 1, self.height() - 2, color(self.theme, "ruler"))
            painter.drawLine(ruler_width - 1, 0, ruler_width - 1, self.height())
            track_end_x = ruler_width + round(
                (self.track.duration - self.view.offset) / self.view.seconds_per_pixel
            )
            visible_end_x = min(self.width(), max(ruler_width, track_end_x))
            # Do not render the final peak repeatedly across the empty area
            # after the actual audio. This area is deliberately distinct so
            # the end of the track remains obvious while zoomed out.
            if visible_end_x < self.width():
                empty_area = color(self.theme, "panel")
                empty_area.setAlpha(95)
                painter.fillRect(visible_end_x, 0, self.width() - visible_end_x,
                                 self.height(), empty_area)
            if self._spectrogram is not None and visible_end_x > ruler_width:
                lane_height = self.height() / len(self._spectrogram)
                low, high = self.vertical_range()
                nyquist = self.track.sample_rate / 2
                painter.setPen(QPen(color(self.theme, "border")))
                for lane, image in enumerate(self._spectrogram):
                    top = lane_height * lane
                    per_second = image.width() / max(self.track.duration, 1e-9)
                    source_left = self.view.offset * per_second
                    source_width = (visible_end_x - ruler_width) * self.view.seconds_per_pixel * per_second
                    painter.drawImage(
                        QRectF(ruler_width, top, visible_end_x - ruler_width, lane_height),
                        image,
                        QRectF(source_left, image.height() * (1 - high / nyquist), source_width,
                               image.height() * (high - low) / nyquist),
                    )
                    if lane:
                        painter.drawLine(0, round(top), self.width(), round(top))
                    self._draw_axis(painter, top, lane_height, visible_end_x)
                    painter.setPen(QPen(color(self.theme, "text")))
                    painter.drawText(ruler_width + 6, round(top) + 14,
                                     self._lane_name(lane, len(self._spectrogram)))
                    painter.setPen(QPen(color(self.theme, "border")))
                painter.end()
                self.update()
                return
            channel_height = self.height() / self.track.channels
            low, high = self.vertical_range()
            scale = channel_height / (high - low)
            wave_pen, rms_pen = QPen(color(self.theme, "wave")), QPen(color(self.theme, "rms"))
            for channel in range(self.track.channels):
                top = channel_height * channel
                zero_y = top + high * scale  # outside the lane when zoomed in on the peaks
                self._draw_axis(painter, top, channel_height, self.width())
                painter.save()
                painter.setClipRect(QRectF(0, top, self.width(), channel_height))
                painter.setPen(QPen(color(self.theme, "center")))
                painter.drawLine(ruler_width, round(zero_y), self.width(), round(zero_y))
                # Peaks are precomputed once by the backend. This loop runs only
                # when the cache changes, never on playhead/selection repaints.
                peaks_for_channel = (self.track.channel_peaks[channel]
                                     if self.track.channel_peaks else self.track.peaks)
                count = len(peaks_for_channel)
                for x in range(ruler_width, visible_end_x):
                    at = self.view.time_at(x - ruler_width)
                    index = min(count - 1, int(at / self.track.duration * count))
                    peak, rms = peaks_for_channel[index]
                    painter.setPen(wave_pen)
                    painter.drawLine(x, round(zero_y - peak * scale), x, round(zero_y + peak * scale))
                    painter.setPen(rms_pen)
                    painter.drawLine(x, round(zero_y - rms * scale), x, round(zero_y + rms * scale))
                painter.restore()
                if channel:
                    painter.setPen(QPen(color(self.theme, "center")))
                    painter.drawLine(0, round(top), self.width(), round(top))
            if ruler_width <= track_end_x < self.width():
                end_pen = QPen(color(self.theme, "track_end"), 2)
                end_pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(end_pen)
                painter.drawLine(track_end_x, 0, track_end_x, self.height())
                painter.setPen(color(self.theme, "track_end"))
                painter.drawText(track_end_x + 5, 16, "END")
        painter.end()
        self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.rebuild()
        self.resized.emit()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        if self._cache.devicePixelRatio() != self.devicePixelRatioF():  # moved to another screen
            self.rebuild()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
        if self.track is None:
            return
        if self._axis_drag is not None:
            first, last = sorted(self._axis_drag)
            band = color(self.theme, "accent")
            band.setAlpha(60)
            painter.fillRect(QRectF(0, first, self.width(), last - first), band)
            painter.setPen(QPen(color(self.theme, "accent"), 1, Qt.PenStyle.DashLine))
            for y in (first, last):
                painter.drawLine(0, round(y), self.width(), round(y))
        start, end = self.selection
        if end > start:
            painter.fillRect(round(self.view.x_at(start)) + AXIS_WIDTH, 0,
                             round((end - start) / self.view.seconds_per_pixel), self.height(),
                             self._selection_color)
        # Two independent needles, as in Audacity: the edit cursor (thin line at the click point,
        # visible when nothing is selected) and the green playhead that only exists during playback.
        if end <= start:
            x = round(self.view.x_at(start)) + AXIS_WIDTH
            painter.setPen(QPen(color(self.theme, "text"), 1))
            painter.drawLine(x, 0, x, self.height())
        if self.playhead is not None:
            x = round(self.view.x_at(self.playhead)) + AXIS_WIDTH
            painter.setPen(self._playhead_pen)
            painter.drawLine(x, 0, x, self.height())

    def _time_at_event(self, event: QMouseEvent) -> float:
        return self.view.time_at(max(0.0, event.position().x() - AXIS_WIDTH))

    def _edge_at(self, x: float) -> str | None:
        """Return ``"start"``/``"end"`` when *x* is within grabbing distance of a selection edge."""
        start, end = self.selection
        if end <= start:
            return None
        near = {name: abs(self.view.x_at(value) + AXIS_WIDTH - x)
                for name, value in (("start", start), ("end", end))}
        name = min(near, key=lambda key: near[key])
        return name if near[name] <= EDGE_GRAB_PIXELS else None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.track is None:
            return
        at = self._time_at_event(event)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._on_axis(event.position().x()):
            self._axis_drag = (event.position().y(), event.position().y())
            return
        start, end = self.selection
        edge = self._edge_at(event.position().x())
        if edge is not None:
            # Grab an edge: the opposite edge stays put.
            self._anchor = end if edge == "start" else start
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            # Extend: keep whichever end of the selection (or the needle) is farther away.
            if end > start:
                self._anchor = end if abs(at - start) < abs(at - end) else start
            else:
                self._anchor = start  # extend from the edit cursor
            self.selection_changed.emit(min(self._anchor, at), max(self._anchor, at))
        else:
            self._anchor = at
            self.selection_changed.emit(at, at)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._axis_drag is not None:
            # A range stays inside the channel where the drag began.
            height = self.height() / self._lanes()
            top = self._lane_at(self._axis_drag[0]) * height
            self._axis_drag = (self._axis_drag[0], max(top, min(top + height, event.position().y())))
            self.update()
            return
        if self._anchor is None and self._on_axis(event.position().x()):
            self.setCursor(self._zoom_cursor)
            return
        if self._anchor is None:
            near_edge = self._edge_at(event.position().x()) is not None
            self.setCursor(Qt.CursorShape.SizeHorCursor if near_edge else Qt.CursorShape.IBeamCursor
                           if self.track is not None else Qt.CursorShape.ArrowCursor)
            return
        x = event.position().x() - AXIS_WIDTH
        # Dragging past either side scrolls the view so the selection can keep growing.
        if x < 0:
            self.scroll_requested.emit(-1)
        elif x > self.width() - AXIS_WIDTH:
            self.scroll_requested.emit(1)
        at = self._time_at_event(event)
        self.selection_changed.emit(min(at, self._anchor), max(at, self._anchor))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._axis_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._finish_axis_drag(bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        self._anchor = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Double-click selects the whole track, as double-clicking a clip does in Audacity."""
        if self._on_axis(event.position().x()):
            self.mousePressEvent(event)  # two quick clicks on the bar zoom twice
        elif self.track is not None and event.button() == Qt.MouseButton.LeftButton:
            self.selection_changed.emit(0.0, self.track.duration)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._on_axis(event.position().x()):
            turn = event.angleDelta().y()
            y = event.position().y()
            if turn and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.zoom_vertical(1.25 if turn > 0 else 0.8, self._value_at(y, self._lane_at(y)))
            elif turn:
                low, high = self.vertical_range()
                bottom, top, _ = self._limits()
                move = math.copysign((high - low) / 8, turn)
                move = max(bottom - low, min(top - high, move))
                self.set_vertical_range(low + move, high + move)
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(1.25 if event.angleDelta().y() > 0 else 0.8,
                                     event.position().x() - AXIS_WIDTH)
        else:
            self.scroll_requested.emit(-1 if event.angleDelta().y() > 0 else 1)
        event.accept()


class LabelTrack(QWidget):
    """Strip showing text labels (points or regions) aligned with the waveform."""

    label_clicked = Signal(float, float)

    def __init__(self, view: ViewState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view = view
        self.theme = "dark"
        self.labels: tuple[Label, ...] = ()
        self.setFixedHeight(24)

    def set_labels(self, labels: tuple[Label, ...]) -> None:
        self.labels = labels
        self.update()

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), color(self.theme, "ruler"))
        accent = color(self.theme, "accent")
        region = QColor(accent)
        region.setAlpha(70)
        for label in self.labels:
            x0 = round(self.view.x_at(label.start)) + AXIS_WIDTH
            x1 = round(self.view.x_at(label.end)) + AXIS_WIDTH
            if x1 < 0 or x0 > self.width():
                continue
            painter.setPen(QPen(accent, 1))
            if x1 > x0:
                painter.fillRect(x0, 0, x1 - x0, self.height(), region)
                painter.drawLine(x1, 0, x1, self.height())
            painter.drawLine(x0, 0, x0, self.height())
            painter.setPen(color(self.theme, "text"))
            painter.drawText(x0 + 4, 16, label.text)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        at = self.view.time_at(max(0.0, event.position().x() - AXIS_WIDTH))
        for label in self.labels:
            if label.start - 2 * self.view.seconds_per_pixel <= at <= max(label.end, label.start) \
                    + 2 * self.view.seconds_per_pixel:
                self.label_clicked.emit(label.start, label.end)
                return


class LevelMeter(QWidget):
    """Peak meter (dBFS) with fast attack, slow release and a short peak hold."""

    FLOOR_DB = -60.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.theme = "dark"
        self.levels: list[float] = [0.0, 0.0]
        self.held: list[float] = [0.0, 0.0]
        self.setFixedSize(130, 28)
        self.setToolTip("Playback level (dBFS)")

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    def set_levels(self, peaks: tuple[float, ...]) -> None:
        values = list(peaks[:2]) if peaks else [0.0]
        if len(values) == 1:
            values = values * 2
        for index, value in enumerate(values):
            self.levels[index] = value if value >= self.levels[index] else self.levels[index] * 0.82
            self.held[index] = value if value >= self.held[index] else self.held[index] * 0.97
        self.update()

    @classmethod
    def fraction(cls, level: float) -> float:
        """Map a linear amplitude to 0‥1 along a -60…0 dBFS scale."""
        if level <= 0:
            return 0.0
        return max(0.0, min(1.0, (20 * math.log10(level) - cls.FLOOR_DB) / -cls.FLOOR_DB))

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), color(self.theme, "ruler"))
        for row, (level, hold) in enumerate(zip(self.levels, self.held, strict=True)):
            y = 4 + row * 10
            width = self.width() - 8
            fraction = self.fraction(level)
            bar = color(self.theme, "track_end" if fraction > 0.98 else "accent")
            painter.fillRect(4, y, round(width * fraction), 8, bar)
            painter.setPen(QPen(color(self.theme, "playhead"), 1))
            hold_x = 4 + round(width * self.fraction(hold))
            painter.drawLine(hold_x, y, hold_x, y + 8)
            painter.setPen(QPen(color(self.theme, "border"), 1))
            painter.drawRect(4, y, width, 8)


class SelectionBar(QWidget):
    selection_edited = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        self.start = DecimalSpinBox(self)
        self.end = DecimalSpinBox(self)
        self.length = DecimalSpinBox(self)
        for label, box in (("Start", self.start), ("End", self.end), ("Length", self.length)):
            box.setRange(0, 999999)
            box.setDecimals(3)
            box.setSuffix(" s")
            layout.addWidget(QLabel(label, self))
            layout.addWidget(box)
        self.start.valueChanged.connect(self._changed)
        self.end.valueChanged.connect(self._changed)
        self.length.valueChanged.connect(self._length_changed)

    def set_selection(self, start: float, end: float) -> None:
        blockers = (QSignalBlocker(self.start), QSignalBlocker(self.end), QSignalBlocker(self.length))
        self.start.setValue(start)
        self.end.setValue(end)
        self.length.setValue(max(0.0, end - start))
        del blockers

    @Slot(float)
    def _changed(self, value: float) -> None:
        del value
        self.selection_edited.emit(self.start.value(), self.end.value())

    @Slot(float)
    def _length_changed(self, value: float) -> None:
        self.selection_edited.emit(self.start.value(), self.start.value() + value)
