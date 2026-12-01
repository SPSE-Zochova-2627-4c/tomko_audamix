"""Cutoff detection for AI Bandwidth Extension (pure NumPy/SciPy, no model)."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import signal

from audamix.dsp.bandwidth import detect_cutoff

RATE = 44100


def white_noise(seconds: float = 4.0, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(RATE * seconds))


def low_passed(cutoff: float, seconds: float = 4.0) -> np.ndarray:
    # A steep FIR low-pass, so the spectrum really drops by more than 50 dB above the cutoff.
    taps = signal.firwin(511, cutoff, fs=RATE, window="blackman")
    return signal.lfilter(taps, [1.0], white_noise(seconds))


def test_low_passed_noise_gives_its_cutoff() -> None:
    cutoff = detect_cutoff(low_passed(8000.0), RATE)
    assert cutoff is not None and abs(cutoff - 8000.0) < 1000.0


def test_lower_cutoff_is_found_too() -> None:
    cutoff = detect_cutoff(low_passed(5000.0), RATE)
    assert cutoff is not None and abs(cutoff - 5000.0) < 1000.0


def test_full_band_noise_has_no_cutoff() -> None:
    assert detect_cutoff(white_noise(), RATE) is None


def test_silence_has_no_cutoff() -> None:
    assert detect_cutoff(np.zeros(RATE * 2), RATE) is None


def test_very_short_input_has_no_cutoff() -> None:
    assert detect_cutoff(white_noise(0.001), RATE) is None


def test_stereo_is_analysed_by_its_mean() -> None:
    mono = low_passed(8000.0)
    cutoff = detect_cutoff(np.stack((mono, mono), axis=1), RATE)
    assert cutoff is not None and abs(cutoff - 8000.0) < 1000.0


def test_replace_above_takes_wet_only_above_the_cutoff() -> None:
    from audamix.dsp.bandwidth import replace_above

    t = np.arange(RATE * 2) / RATE
    dry = 0.3 * np.sin(2 * np.pi * 440 * t)            # below the cutoff
    wet = dry + 0.2 * np.sin(2 * np.pi * 12000 * t)     # adds a tone far above it
    out = replace_above(dry, wet, RATE, cutoff=8000.0)
    spectrum = np.abs(np.fft.rfft(out)) / out.size * 2
    freqs = np.fft.rfftfreq(out.size, 1.0 / RATE)
    assert abs(spectrum[np.argmin(np.abs(freqs - 12000))] - 0.2) < 0.01  # the wet tone is there
    assert abs(spectrum[np.argmin(np.abs(freqs - 440))] - 0.3) < 0.01    # the dry tone is kept
    assert out.shape == dry.shape


def test_replace_above_keeps_stereo_channels_apart() -> None:
    from audamix.dsp.bandwidth import replace_above

    dry = np.stack((np.zeros(1000), np.ones(1000)), axis=1)
    wet = dry * 2.0
    out = replace_above(dry, wet, RATE, cutoff=8000.0)
    assert out.shape == (1000, 2)
    assert np.allclose(out[:, 0], 0.0, atol=1e-9)
    assert np.allclose(out[:, 1], 1.0, atol=1e-9)  # DC is below the cutoff, so the dry value stays


# --- ai_bandwidth with a fake AudioSR -------------------------------------------------------------

import sys  # noqa: E402

import pytest  # noqa: E402

from audamix.ai import model_cache  # noqa: E402
from audamix.dsp import effects  # noqa: E402


class FakeAudioSR:
    """Adds a 12 kHz tone, which a band-limited input does not have; counts calls."""

    def __init__(self) -> None:
        self.calls = 0

    def extend_bandwidth_samples(self, samples: np.ndarray, sample_rate: int, steps: int) -> np.ndarray:
        del steps
        self.calls += 1
        tone = 0.1 * np.sin(2 * np.pi * 12000 * np.arange(samples.shape[0]) / sample_rate)
        return samples + (tone if samples.ndim == 1 else tone[:, None])


@pytest.fixture
def fake_audiosr():
    fake = FakeAudioSR()
    model_cache.put("audio_ai", fake)
    yield fake
    model_cache.clear()


def energy_fraction_below(signal_in: np.ndarray, freq: float) -> float:
    spectrum = np.abs(np.fft.rfft(signal_in)) ** 2
    freqs = np.fft.rfftfreq(signal_in.size, 1.0 / RATE)
    return float(spectrum[freqs < freq].sum() / max(spectrum.sum(), 1e-30))


def test_full_band_input_is_returned_unchanged_with_the_notice(fake_audiosr: FakeAudioSR) -> None:
    x = white_noise(2.0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = effects.apply_effect("ai_bandwidth", x, RATE, {"strength": 100.0})
    assert np.array_equal(out, x)
    assert fake_audiosr.calls == 0
    assert any("No band limit detected; nothing changed." in str(item.message) for item in seen)


def test_only_the_content_above_the_cutoff_is_replaced(fake_audiosr: FakeAudioSR) -> None:
    x = low_passed(8000.0, 3.0)
    out = effects.apply_effect("ai_bandwidth", x, RATE, {"strength": 100.0})
    assert fake_audiosr.calls == 1
    difference = out - x
    assert energy_fraction_below(difference, 7000.0) < 0.01  # the change lies above the cutoff
    spectrum = np.abs(np.fft.rfft(out)) / out.size * 2
    freqs = np.fft.rfftfreq(out.size, 1.0 / RATE)
    assert abs(spectrum[np.argmin(np.abs(freqs - 12000))] - 0.1) < 0.01


def test_strength_zero_is_identity_and_skips_the_model(fake_audiosr: FakeAudioSR) -> None:
    x = low_passed(8000.0, 2.0)
    out = effects.apply_effect("ai_bandwidth", x, RATE, {"strength": 0.0})
    assert np.array_equal(out, x) and fake_audiosr.calls == 0


def test_stereo_keeps_its_shape(fake_audiosr: FakeAudioSR) -> None:
    mono = low_passed(8000.0, 2.0)
    stereo = np.stack((mono, 0.5 * mono), axis=1)
    out = effects.apply_effect("ai_bandwidth", stereo, RATE, {})
    assert out.shape == stereo.shape and np.all(np.isfinite(out))


def test_missing_package_raises_only_when_a_model_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "audamix.ai.audio_ai", None)
    with pytest.raises(RuntimeError, match="requirements-ai.txt"):
        effects.apply_effect("ai_bandwidth", low_passed(8000.0, 2.0), RATE, {})
    # Full-band audio needs no model, so it still works.
    out = effects.apply_effect("ai_bandwidth", white_noise(1.0), RATE, {})
    assert out.shape == (RATE,)


def test_bandwidth_is_registered_in_the_ai_group() -> None:
    spec = effects.SPECS["ai_bandwidth"]
    assert spec.group == effects.AI_GROUP
    assert [p.key for p in spec.params] == ["strength", "steps"]
    with pytest.raises(ValueError):
        effects.apply_effect("ai_bandwidth", np.zeros(100), RATE, {"steps": 5.0})


def _audiosr_ready() -> bool:
    try:
        import audiosr  # noqa: F401  (needs the AI environment)
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache("haoheliu/audiosr_basic", "pytorch_model.bin"), str)


@pytest.mark.skipif(not _audiosr_ready(), reason="AudioSR is not installed or its weights are not downloaded")
def test_real_audiosr_extends_a_band_limited_clip() -> None:
    model_cache.clear()
    x = low_passed(8000.0, 4.0)
    out = effects.apply_effect("ai_bandwidth", x, RATE, {"steps": 10.0})
    assert out.shape == x.shape and np.all(np.isfinite(out))
    assert energy_fraction_below(out - x, 7000.0) < 0.05  # the change lies above the cutoff
    model_cache.clear()
