"""Speech Gate (VAD): envelope timing, the effect with a fake speech model, and the real model.

The envelope and the effect tests use a fake speech-probability function, so they need no Torch.
The last test needs silero-vad (.venv-ai) and is skipped elsewhere.
"""

from __future__ import annotations

import sys
import types
from importlib import util

import numpy as np
import pytest

from audamix.ai import model_cache
from audamix.dsp import effects

RATE = 16000
FRAME_SECONDS = 512 / 16000  # 32 ms


def frames_of(pattern: list[int]) -> np.ndarray:
    return np.asarray(pattern, dtype=np.float64)


def gain_for(pattern: list[int], hold_ms: float = 0.0, release_ms: float = 50.0,
             threshold: float = 0.5) -> np.ndarray:
    samples = len(pattern) * 512
    return effects._gate_envelope(frames_of(pattern), samples, RATE, threshold, hold_ms, release_ms, -60.0)


def at_frame(gain: np.ndarray, frame: float) -> float:
    return float(gain[int(frame * 512)])


# --- envelope -----------------------------------------------------------------------------------

def test_open_frames_pass_and_closed_frames_reach_the_floor() -> None:
    pattern = [1] * 10 + [0] * 30
    gain = gain_for(pattern, release_ms=50.0)
    assert at_frame(gain, 3) > 0.99
    assert at_frame(gain, 25) < 0.002  # about -60 dB after the 50 ms release


def test_gate_opens_within_a_few_milliseconds() -> None:
    gain = gain_for([0] * 10 + [1] * 10)
    start = 10 * 512
    assert gain[start + int(0.03 * RATE)] > 0.95  # 30 ms after the frame boundary
    assert gain[start - 1] < 0.01


def test_hold_keeps_short_pauses_open() -> None:
    gap = [1] * 10 + [0] * 3 + [1] * 10  # a 96 ms pause
    gain = gain_for(gap, hold_ms=200.0)
    assert at_frame(gain, 11) > 0.99


def test_hold_does_not_keep_long_pauses_open() -> None:
    gap = [1] * 10 + [0] * 20 + [1] * 10  # 20 closed frames; hold leaves 6 of them closed (192 ms)
    gain = gain_for(gap, hold_ms=200.0, release_ms=50.0)
    assert at_frame(gain, 21.5) < 0.1  # the gate has closed by the end of the closed run


def test_envelope_length_matches_the_audio() -> None:
    gain = effects._gate_envelope(frames_of([1, 0, 1]), 1234, RATE, 0.5, 0.0, 50.0, -60.0)
    assert gain.shape == (1234,)
    assert effects._gate_envelope(np.zeros(0), 0, RATE, 0.5, 0.0, 50.0, -60.0).shape == (0,)


# --- effect with a fake speech model ------------------------------------------------------------

@pytest.fixture
def fake_vad(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replaces audamix.ai.vad: 'speech' in the first half of the signal only."""
    calls: list[int] = []
    module = types.ModuleType("audamix.ai.vad")

    def speech_probability(mono_16k: np.ndarray) -> np.ndarray:
        frames = -(-mono_16k.shape[0] // 512)
        calls.append(mono_16k.shape[0])
        return np.where(np.arange(frames) < frames // 2, 0.9, 0.05)

    module.speech_probability = speech_probability  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audamix.ai.vad", module)
    return calls


def test_gate_mutes_the_non_speech_half(fake_vad: list[int]) -> None:
    x = np.full(RATE * 2, 0.5)
    out = effects.apply_effect("vad_gate", x, RATE, {"release_ms": 20.0, "hold_ms": 0.0})
    assert abs(out[RATE // 4] - 0.5) < 0.01  # speech half: unchanged
    assert abs(out[-1]) < 0.001  # silent half: at the floor
    assert fake_vad == [RATE * 2]


def test_gate_is_linked_across_channels(fake_vad: list[int]) -> None:
    mono = np.sin(np.arange(RATE * 2) / 7.0) * 0.4
    stereo = np.stack((mono, 0.5 * mono), axis=1)
    out = effects.apply_effect("vad_gate", stereo, RATE, {"hold_ms": 0.0})
    assert out.shape == stereo.shape
    assert np.allclose(out[:, 1], 0.5 * out[:, 0], atol=1e-12)


def test_gate_resamples_for_the_vad_and_keeps_the_length(fake_vad: list[int]) -> None:
    x = np.full(48000, 0.3)
    out = effects.apply_effect("vad_gate", x, 48000, {})
    assert out.shape == x.shape
    assert fake_vad == [16000]  # the VAD saw 1 s at 16 kHz


def test_gate_parameters_are_validated(fake_vad: list[int]) -> None:
    with pytest.raises(ValueError):
        effects.apply_effect("vad_gate", np.zeros(100), RATE, {"threshold": 0.99})


def test_gate_without_the_package_raises_with_the_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "audamix.ai.vad", None)
    with pytest.raises(RuntimeError, match="requirements-ai.txt"):
        effects.apply_effect("vad_gate", np.zeros(100), RATE, {})


def test_gate_is_in_the_ai_group() -> None:
    assert effects.SPECS["vad_gate"].group == effects.AI_GROUP


# --- real model (silero-vad in .venv-ai) --------------------------------------------------------

@pytest.mark.skipif(util.find_spec("silero_vad") is None, reason="silero-vad is not installed (.venv-ai)")
def test_real_vad_gives_low_probabilities_for_silence_and_noise() -> None:
    from audamix.ai.vad import speech_probability

    model_cache.clear()
    silence = speech_probability(np.zeros(RATE))
    assert silence.shape == (-(-RATE // 512),)
    assert np.all((silence >= 0) & (silence <= 1))
    assert silence.max() < 0.3
    noise = 0.3 * np.random.default_rng(0).standard_normal(RATE)
    assert speech_probability(noise).max() < 0.5
    model_cache.clear()
