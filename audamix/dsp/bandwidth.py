"""Band-limit (cutoff) detection for AI Bandwidth Extension. NumPy and SciPy only.

A recording is "band-limited" when its spectrum above some frequency is far below the rest,
as with an MP3 encoder or a low-sample-rate recording. The detector finds that frequency so the
bandwidth model only has to rebuild what is missing above it.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

DROP_DB = 50.0           # a band counts as "missing" when it is this far below the reference level
MIN_QUIET_BANDS = 3      # at least this many missing 1 kHz bands, so one quiet band is not a cutoff
BAND_HZ = 1000.0         # decision resolution (spec §3.5: about 1 kHz)
REFERENCE_HZ = (200.0, 2000.0)
NYQUIST_MARGIN = 1000.0  # no cutoff within 1 kHz of Nyquist counts as band-limited
WINDOW = 4096            # long window: a short one smears a steep cutoff over ~1.5 kHz


def detect_cutoff(samples: np.ndarray, rate: int) -> float | None:
    """Frequency (Hz) above which the spectrum is missing, or ``None`` if there is no band limit.

    The spectrum is averaged (Welch) and then grouped into 1 kHz bands. The reference level is the
    median level of the bands in 200 Hz–2 kHz. The cutoff is the top edge of the highest band that
    is within ``DROP_DB`` of the reference. It is reported only when at least ``MIN_QUIET_BANDS``
    bands lie above it and it is at least 1 kHz below Nyquist.
    """
    data = np.asarray(samples, dtype=np.float64)
    mono = data if data.ndim == 1 else data.mean(axis=1)
    if mono.size < WINDOW:
        return None
    freqs, power = signal.welch(mono, fs=rate, nperseg=WINDOW)
    if not np.any(power > 1e-20):
        return None  # silence: nothing to say about the band
    band = np.floor(freqs / BAND_HZ).astype(np.int64)
    counts = np.bincount(band)
    sums = np.bincount(band, weights=power, minlength=counts.size)
    present_bands = np.flatnonzero(counts)
    mean_power = sums[present_bands] / counts[present_bands]
    level_db = 10.0 * np.log10(mean_power + 1e-20)
    centres = (present_bands + 0.5) * BAND_HZ
    in_reference = (centres >= REFERENCE_HZ[0]) & (centres <= REFERENCE_HZ[1])
    reference = float(np.median(level_db[in_reference] if in_reference.any() else level_db))
    loud = np.flatnonzero(level_db >= reference - DROP_DB)
    if loud.size == 0:
        return None
    last = int(loud[-1])
    bands_above = int(np.count_nonzero(present_bands > present_bands[last]))
    if bands_above < MIN_QUIET_BANDS:
        return None
    # The last loud band straddles the cutoff, so refine inside it with the fine spectrum: the cutoff
    # is the highest fine bin of that band that is still within DROP_DB of the reference.
    fine_db = 10.0 * np.log10(power + 1e-20)
    in_band = (band == present_bands[last]) & (fine_db >= reference - DROP_DB)
    half_bin = (freqs[1] - freqs[0]) / 2.0
    if np.any(in_band):
        cutoff = float(freqs[in_band].max() + half_bin)
    else:
        cutoff = float(present_bands[last] * BAND_HZ)
    if cutoff > rate / 2.0 - NYQUIST_MARGIN:
        return None
    return cutoff


def replace_above(dry: np.ndarray, wet: np.ndarray, rate: int, cutoff: float,
                  width: float = 1000.0) -> np.ndarray:
    """Keep ``dry`` below the cutoff and take ``wet`` above it, cross-fading over ``width`` Hz.

    The two signals must have the same length and shape. The join is made in the frequency domain
    (zero-phase), so the result has exactly the input length and no time shift.
    """
    dry_data = np.asarray(dry, dtype=np.float64)
    wet_data = np.asarray(wet, dtype=np.float64)
    if dry_data.shape != wet_data.shape:
        raise ValueError("Dry and wet audio must have the same shape")
    if dry_data.ndim == 2:
        return np.stack([replace_above(dry_data[:, ch], wet_data[:, ch], rate, cutoff, width)
                         for ch in range(dry_data.shape[1])], axis=1)
    frames = dry_data.shape[0]
    freqs = np.fft.rfftfreq(frames, d=1.0 / rate)
    keep = np.clip((cutoff + width / 2.0 - freqs) / width, 0.0, 1.0)  # 1 below the band, 0 above it
    spectrum = np.fft.rfft(dry_data) * keep + np.fft.rfft(wet_data) * (1.0 - keep)
    return np.fft.irfft(spectrum, n=frames)
