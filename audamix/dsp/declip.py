"""Rebuild clipped peaks and leave every other sample exactly as it was.

Music and speech are sparse in the time-frequency plane: a few strong partials carry most of the
energy. Clipping adds weak components everywhere. The repair repeats two steps: keep only the strong
short-time Fourier coefficients (with a threshold that falls slowly), then put back what is known,
that is the undamaged samples and the fact that a clipped sample was at least as loud as the clip
level. The method follows the idea of iterative thresholding for declipping (Siedenburg, Kowalski
and Dörfler, "Audio declipping with social sparsity", ICASSP 2014), without the social grouping.
"""

from __future__ import annotations

import numpy as np
from scipy import fft

FRAME = 2048
HOP = FRAME // 4
ITERATIONS = 60    # 200 gains only about 1 dB and takes three times as long
RANGE_DB = 90.0    # the threshold falls this far below the strongest coefficient
MOMENTUM = 0.8     # over-relaxation of the clipped samples; speeds up convergence
_WINDOW = np.sin(np.pi * (np.arange(FRAME) + 0.5) / FRAME)  # squared, it adds up to 2 at this hop


def _analyse(x: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    return fft.rfft(frames * _WINDOW, axis=1, workers=-1)


def _synthesise(spectrum: np.ndarray, length: int) -> np.ndarray:
    frames = fft.irfft(spectrum, FRAME, axis=1, workers=-1) * (_WINDOW / 2)
    out = np.zeros(length)
    for phase in range(FRAME // HOP):  # frames four hops apart do not overlap, so add them in one go
        part = frames[phase::FRAME // HOP]
        start = phase * HOP
        out[start:start + part.size] += part.reshape(-1)
    return out


def rebuild_peaks(x: np.ndarray, level: float) -> np.ndarray:
    """Return 1-D ``x`` with the samples at or above ``level`` (absolute) replaced by an estimate."""
    high, low = x >= level, x <= -level
    if not (high.any() or low.any()):
        return x.copy()
    # Pad so that every real sample is covered by four frames.
    count = int(np.ceil((x.size + FRAME) / HOP)) + 1
    length = (count - 1) * HOP + FRAME
    pad = (FRAME, length - FRAME - x.size)
    known = np.pad(x, pad)
    high, low = np.pad(high, pad), np.pad(low, pad)
    clipped = high | low
    current = known.copy()
    point = known.copy()
    strongest = float(np.max(np.abs(_analyse(known))))
    for step in range(1, ITERATIONS + 1):
        threshold = strongest * 10 ** (-RANGE_DB / 20 * step / ITERATIONS)
        spectrum = _analyse(point)
        power = spectrum.real ** 2 + spectrum.imag ** 2
        spectrum *= np.maximum(0.0, 1.0 - threshold ** 2 / np.maximum(power, 1e-30))
        estimate = _synthesise(spectrum, length)
        update = known.copy()
        update[high] = np.maximum(estimate[high], known[high])
        update[low] = np.minimum(estimate[low], known[low])
        point = update + MOMENTUM * (update - current) * clipped
        current = update
    return current[FRAME:FRAME + x.size]
