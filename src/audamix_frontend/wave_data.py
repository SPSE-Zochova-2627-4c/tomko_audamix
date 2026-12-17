"""What the waveform needs to draw any part of a track quickly, down to single samples."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

BLOCK = 256  # samples summarised in one entry of the overview

Floats = NDArray[np.floating[Any]]


def _summary(channel: Floats, starts: NDArray[np.int64]) -> tuple[Floats, Floats, Floats]:
    """Lowest value, highest value and sum of squares of the blocks that begin at *starts*."""
    return (np.minimum.reduceat(channel, starts), np.maximum.reduceat(channel, starts),
            np.add.reduceat(np.square(channel), starts))


class WaveData:
    """Lowest value, highest value and RMS of the audio for every column of the picture.

    Zoomed out, the columns are built from an overview with one entry per :data:`BLOCK` samples, so
    a long track does not have to be read whole for every repaint. Zoomed in, they come from the samples.
    """

    def __init__(self, samples: Floats) -> None:
        self.samples = samples[:, None] if samples.ndim == 1 else samples
        self.frames = self.samples.shape[0]
        starts = np.arange(0, self.frames, BLOCK)
        self._overview = [_summary(channel, starts) for channel in self.samples.T] if self.frames else []

    def columns(self, channel: int, edges: NDArray[np.int64]) -> tuple[Floats, Floats, Floats]:
        """Summary of the samples between neighbouring *edges* (sample numbers that never decrease).

        A column without samples of its own shows the sample at its left edge.
        """
        starts = np.minimum(edges[:-1], self.frames - 1)
        if (edges[-1] - edges[0]) / starts.size >= 4 * BLOCK:
            lows, highs, squares = self._overview[channel]
            first = starts // BLOCK
            last = min(int(edges[-1] - 1) // BLOCK + 1, lows.size)
        else:
            first, last = starts, int(min(edges[-1], self.frames))
            lows = highs = self.samples[:, channel]
            squares = None
        begin = int(first[0])
        last = max(last, int(first[-1]) + 1)
        at = first - begin
        low = np.minimum.reduceat(lows[begin:last], at)
        high = np.maximum.reduceat(highs[begin:last], at)
        power = np.square(lows[begin:last]) if squares is None else squares[begin:last]
        counts = np.maximum(1, np.diff(np.append(first, last)))
        if squares is not None:
            stops = np.minimum(np.append(first[1:], last) * BLOCK, self.frames)
            counts = np.maximum(1, stops - first * BLOCK)
        return low, high, np.sqrt(np.add.reduceat(power, at) / counts)


class GrowingWave(WaveData):
    """The waveform of a recording that is still running; new samples cost no work on the older ones."""

    def __init__(self, channels: int) -> None:
        super().__init__(np.zeros((0, channels), dtype=np.float32))
        self._space = np.zeros((BLOCK * 1024, channels), dtype=np.float32)
        self._blocks = np.zeros((channels, 3, 1024), dtype=np.float32)

    def append(self, samples: Floats) -> None:
        """Add ``(frames, channels)`` samples to the end."""
        if not samples.shape[0]:
            return
        begin, end = self.frames, self.frames + samples.shape[0]
        if end > self._space.shape[0]:  # grow by half, so this copying stays rare
            blocks = -(-(end + end // 2) // BLOCK)
            space = np.zeros((blocks * BLOCK, samples.shape[1]), dtype=np.float32)
            space[:begin] = self._space[:begin]
            summaries = np.zeros((samples.shape[1], 3, blocks), dtype=np.float32)
            summaries[:, :, :self._blocks.shape[2]] = self._blocks
            self._space, self._blocks = space, summaries
        self._space[begin:end] = samples
        first, last = begin // BLOCK, -(-end // BLOCK)  # the last old block may not have been full
        part = self._space[first * BLOCK:end]
        starts = np.arange(0, part.shape[0], BLOCK)
        for channel in range(samples.shape[1]):
            for row, values in enumerate(_summary(part[:, channel], starts)):
                self._blocks[channel, row, first:last] = values
        self.samples, self.frames = self._space[:end], end
        self._overview = [(rows[0, :last], rows[1, :last], rows[2, :last]) for rows in self._blocks]
