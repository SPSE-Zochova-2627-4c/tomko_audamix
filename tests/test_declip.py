"""Repair Clipping: rebuild flattened peaks, leave everything else alone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audamix.dsp import effects
from audamix_frontend.real_backend import AudioProject

RATE = 44100


def chord(seconds: float = 2.0) -> np.ndarray:
    t = np.arange(round(RATE * seconds)) / RATE
    return sum(0.5 * np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6))


def error(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(np.sum((reference - estimate) ** 2))


@pytest.mark.parametrize("level", [1.0, 0.6])  # 0.6: clipped first, made quieter later
def test_peaks_come_back_and_other_samples_stay(level: float) -> None:
    reference = chord() * level
    clipped = np.clip(reference, -level, level)
    with pytest.warns(effects.EffectNotice, match="clipped samples rebuilt"):
        out = effects.apply_effect("declip", clipped, RATE, {})
    good = np.abs(clipped) < level * 0.998
    np.testing.assert_array_equal(out[good], clipped[good])
    assert error(reference, out) < 0.05 * error(reference, clipped)


def test_channels_are_repaired_on_their_own() -> None:
    clean = 0.3 * np.random.default_rng(0).standard_normal(2 * RATE).clip(-3, 3)
    clean[100] = 0.95  # one clear peak, so this channel is not clipped
    both = np.stack((np.clip(chord(), -1, 1), clean), axis=1)
    with pytest.warns(effects.EffectNotice):
        out = effects.apply_effect("declip", both, RATE, {})
    assert out.shape == both.shape and np.abs(out[:, 0]).max() > 1.1
    np.testing.assert_array_equal(out[:, 1], clean)


@pytest.mark.parametrize("samples", [np.zeros(0), np.zeros(5000), np.zeros((5000, 2)), np.linspace(-0.5, 0.4, 5000)])
def test_audio_without_clipping_is_unchanged(samples: np.ndarray) -> None:
    with pytest.warns(effects.EffectNotice, match="No clipping found"):
        out = effects.apply_effect("declip", samples, RATE, {})
    np.testing.assert_array_equal(out, samples)


def test_backend_lowers_the_track_instead_of_limiting(tmp_path: Path) -> None:
    path = tmp_path / "clipped.wav"
    sf.write(path, np.clip(chord(), -1, 1), RATE, subtype="FLOAT")
    project = AudioProject()
    assert project.open_file(str(path))[0]
    ok, message = project.apply_effect("declip", {})
    assert ok and "whole track lowered" in message and "limited" not in message
