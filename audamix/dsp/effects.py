"""Audacity-style effects. Most keep the length of the audio; Change Speed and Tempo do not.

Every effect is a pure function ``f(samples, sample_rate, **parameters) -> samples`` on arrays
shaped ``(frames,)`` or ``(frames, channels)``. :data:`SPECS` describes each effect (title,
menu group, parameters with ranges/defaults) so a UI can build its menus and dialogs from it,
and :func:`apply_effect` validates parameters and runs one effect by name.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

from audamix.dsp.bandwidth import detect_cutoff, replace_above

AI_GROUP = "AI Restoration"
AI_INSTALL_HINT = "pip install -r audamix/requirements.txt"


class EffectNotice(UserWarning):
    """Status text from an effect; the frontend shows it in the status line."""


class EffectRefused(Exception):
    """The effect cannot or should not run on this audio; the message is shown to the user as is."""


def is_ai_effect(name: str) -> bool:
    """True for effects in the AI group. Reads SPECS at call time so tests can add fakes."""
    spec = SPECS.get(name)
    return spec is not None and spec.group == AI_GROUP


def _audio_ai(title: str) -> Any:
    """The shared AudioAI instance from the model cache. Torch is imported only here."""
    from audamix.ai import model_cache

    def load() -> Any:
        try:
            from audamix.ai.audio_ai import AudioAI
        except ImportError as exc:
            raise RuntimeError(f"{title} needs the optional AI packages: {AI_INSTALL_HINT}") from exc
        return AudioAI()

    return model_cache.get("audio_ai", load)


def _blend(dry: np.ndarray, wet: np.ndarray, strength: float) -> np.ndarray:
    """Dry/wet mix of section 2.5 of AI_EFFECTS_SPEC.md: strength is a percentage."""
    s = strength / 100.0
    if s >= 1.0:
        return np.asarray(wet, dtype=np.float64)
    return (1.0 - s) * np.asarray(dry, dtype=np.float64) + s * np.asarray(wet, dtype=np.float64)


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    default: float
    minimum: float
    maximum: float
    decimals: int = 1
    suffix: str = ""
    kind: str = "float"  # "float", "int" (whole number) or "bool" (stored as 0.0 / 1.0)
    step: float | None = None  # arrow-key / wheel step; None means 10 ** -decimals
    max_nyquist: bool = False  # maximum is also capped just below half the sample rate
    labels: tuple[str, ...] = ()  # names of the options for kind="choice" (index = value)


@dataclass(frozen=True)
class EffectSpec:
    title: str
    group: str
    params: tuple[Param, ...]
    func: Callable[..., np.ndarray]
    note: str = ""  # shown in the dialog under the parameters
    changes_length: bool = False  # the result is shorter or longer than the input
    warning: str = ""  # the user has to confirm this before the effect runs


def _as2d(samples: np.ndarray) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        return data[:, None], lambda out: out[:, 0]
    return data, lambda out: out


def _check_frequency(frequency: float, rate: int) -> None:
    if not 0 < frequency < rate / 2:
        raise ValueError(f"Frequency must be between 0 and {rate / 2:g} Hz")


def _db(value: float) -> float:
    return 10 ** (value / 20)


def _level(data: np.ndarray) -> np.ndarray:
    """Linked (loudest-channel) absolute level of every frame."""
    return np.max(np.abs(data), axis=1)


def _smooth(values: np.ndarray, rate: int, milliseconds: float) -> np.ndarray:
    """One-pole low-pass of a control signal, starting from its first value."""
    if milliseconds <= 0 or not values.size:
        return values
    pole = float(np.exp(-1.0 / (milliseconds / 1000 * rate)))
    b, a = [1 - pole], [1.0, -pole]
    out, _ = signal.lfilter(b, a, values, zi=signal.lfilter_zi(b, a) * values[0])
    return out


def _samples(rate: int, milliseconds: float) -> int:
    return max(1, round(rate * milliseconds / 1000))


# --- repair ----------------------------------------------------------------------------------

MIN_CLIPPED = 10  # any recording has a few samples at its peak; that alone is not clipping


def declip(samples: np.ndarray, rate: int, margin_db: float = 0.01) -> np.ndarray:
    """Rebuild flattened peaks; samples below the clip level stay exactly as they were.

    The clip level is found per channel from its own peak, because a recording that was made quieter
    after clipping is flat below full scale. The rebuilt peaks rise above that level.
    """
    from audamix.ai.chunking import chunked
    from audamix.dsp.declip import rebuild_peaks

    data, restore = _as2d(samples)
    out = data.copy()
    repaired = 0
    for index in range(data.shape[1]):
        channel = data[:, index]
        level = float(np.max(np.abs(channel), initial=0.0)) * _db(-margin_db)
        clipped = np.abs(channel) >= level
        count = int(np.count_nonzero(clipped))
        if level <= 0 or count < MIN_CLIPPED:
            continue
        rebuilt = chunked(channel, 10 * rate, rate // 2, lambda part: rebuild_peaks(part, level))
        out[clipped, index] = rebuilt[clipped]
        repaired += count
    if repaired:
        warnings.warn(f"{repaired} clipped samples rebuilt; result is an estimate", EffectNotice)
    else:
        warnings.warn("No clipping found; nothing changed.", EffectNotice)
    return restore(out)


# --- level -----------------------------------------------------------------------------------

def normalize(samples: np.ndarray, rate: int, target_db: float = -1.0,
              remove_dc: float = 1.0) -> np.ndarray:
    del rate
    data, restore = _as2d(samples)
    if remove_dc:
        data = data - np.mean(data, axis=0, keepdims=True)
    peak = float(np.max(np.abs(data), initial=0.0))
    if peak <= 1e-12:
        return restore(data)
    return restore(data * (_db(target_db) / peak))  # one gain for all channels keeps the balance


def _k_weighted(data: np.ndarray, rate: int) -> np.ndarray:
    """The two filters of ITU-R BS.1770: a high shelf for the head, then a 38 Hz high-pass."""
    k = math.tan(math.pi * 1681.9744509555319 / rate)
    q, vh = 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    vb, a0 = vh ** 0.4996667741545416, 1 + k / q + k * k
    shelf = ([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
             [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    k, q = math.tan(math.pi * 38.13547087602444 / rate), 0.5003270373238773
    a0 = 1 + k / q + k * k
    high_pass = ([1.0, -2.0, 1.0], [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return signal.lfilter(*high_pass, signal.lfilter(*shelf, data, axis=0), axis=0)


def integrated_loudness(samples: np.ndarray, rate: int) -> float:
    """Integrated loudness in LUFS (BS.1770 with the two gates); ``-inf`` for silence."""
    data, _ = _as2d(samples)
    block, hop = round(0.4 * rate), round(0.1 * rate)
    weighted = _k_weighted(data, rate)
    starts = range(0, max(1, weighted.shape[0] - block + 1), hop)  # a clip under 400 ms is one block
    energy = np.array([np.mean(weighted[i:i + block] ** 2, axis=0).sum() for i in starts])
    loud = lambda e: -0.691 + 10 * np.log10(np.maximum(e, 1e-12))  # noqa: E731
    energy = energy[loud(energy) > -70]
    if not energy.size:
        return float("-inf")
    energy = energy[loud(energy) > loud(energy.mean()) - 10]
    return float(loud(energy.mean())) if energy.size else float("-inf")


def loudness_normalize(samples: np.ndarray, rate: int, target_lufs: float = -16.0) -> np.ndarray:
    """One gain that brings the integrated loudness to ``target_lufs`` (silence stays silent)."""
    measured = integrated_loudness(samples, rate)
    if not np.isfinite(measured):
        return np.asarray(samples, dtype=np.float64).copy()
    return np.asarray(samples, dtype=np.float64) * 10 ** ((target_lufs - measured) / 20)


def compressor(samples: np.ndarray, rate: int, threshold_db: float = -18.0, ratio: float = 2.0,
               attack_ms: float = 10.0, release_ms: float = 100.0, makeup_db: float = 0.0) -> np.ndarray:
    data, restore = _as2d(samples)
    level_db = 20 * np.log10(np.maximum(_level(data), 1e-9))
    reduction = -np.maximum(level_db - threshold_db, 0.0) * (1 - 1 / ratio)  # dB, never positive
    # Look ahead by the attack time (running minimum), then ease the gain back up over the release.
    reduction = _smooth(minimum_filter1d(reduction, _samples(rate, attack_ms)), rate, release_ms / 4)
    return restore(data * (10 ** ((reduction + makeup_db) / 20))[:, None])


def limiter(samples: np.ndarray, rate: int, limit_db: float = -1.0, release_ms: float = 50.0) -> np.ndarray:
    data, restore = _as2d(samples)
    limit = _db(limit_db)
    needed = np.minimum(1.0, limit / np.maximum(_level(data), 1e-9))
    anticipated = minimum_filter1d(needed, _samples(rate, 5.0))  # 5 ms look-ahead
    gain = np.minimum(anticipated, _smooth(anticipated, rate, release_ms / 4))
    return restore(np.clip(data * gain[:, None], -limit, limit))


def noise_gate(samples: np.ndarray, rate: int, threshold_db: float = -40.0, release_ms: float = 100.0,
               floor_db: float = -60.0) -> np.ndarray:
    data, restore = _as2d(samples)
    envelope = uniform_filter1d(_level(data), _samples(rate, 10.0))
    is_open = (envelope >= _db(threshold_db)).astype(np.float64)
    held = maximum_filter1d(is_open, _samples(rate, release_ms))  # stays open through short dips
    target = np.where(held > 0, 1.0, _db(floor_db))
    return restore(data * _smooth(target, rate, 5.0)[:, None])


# --- EQ and filters --------------------------------------------------------------------------

def _biquad(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> np.ndarray:
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _shelf(rate: int, frequency: float, gain_db: float, high: bool) -> np.ndarray:
    """RBJ cookbook shelving filter with slope S = 1."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * frequency / rate
    cw, sw = np.cos(w0), np.sin(w0)
    two_root_a_alpha = 2 * np.sqrt(a) * (sw / 2 * np.sqrt(2))
    if high:
        return _biquad(a * ((a + 1) + (a - 1) * cw + two_root_a_alpha),
                       -2 * a * ((a - 1) + (a + 1) * cw),
                       a * ((a + 1) + (a - 1) * cw - two_root_a_alpha),
                       (a + 1) - (a - 1) * cw + two_root_a_alpha,
                       2 * ((a - 1) - (a + 1) * cw),
                       (a + 1) - (a - 1) * cw - two_root_a_alpha)
    return _biquad(a * ((a + 1) - (a - 1) * cw + two_root_a_alpha),
                   2 * a * ((a - 1) - (a + 1) * cw),
                   a * ((a + 1) - (a - 1) * cw - two_root_a_alpha),
                   (a + 1) + (a - 1) * cw + two_root_a_alpha,
                   -2 * ((a - 1) + (a + 1) * cw),
                   (a + 1) + (a - 1) * cw - two_root_a_alpha)


def bass_treble(samples: np.ndarray, rate: int, bass_db: float = 6.0, treble_db: float = 0.0) -> np.ndarray:
    data, restore = _as2d(samples)
    sections = np.vstack((_shelf(rate, min(250.0, rate * 0.1), bass_db, high=False),
                          _shelf(rate, min(4000.0, rate * 0.4), treble_db, high=True)))
    return restore(signal.sosfilt(sections, data, axis=0))


def parametric_eq(samples: np.ndarray, rate: int, frequency: float = 1000.0, gain_db: float = 6.0,
                  q: float = 1.0) -> np.ndarray:
    _check_frequency(frequency, rate)
    data, restore = _as2d(samples)
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * frequency / rate
    alpha = np.sin(w0) / (2 * q)
    sos = _biquad(1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a, 1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a)
    return restore(signal.sosfilt(sos, data, axis=0))


def notch(samples: np.ndarray, rate: int, frequency: float = 60.0, q: float = 10.0) -> np.ndarray:
    _check_frequency(frequency, rate)
    data, restore = _as2d(samples)
    sos = signal.tf2sos(*signal.iirnotch(frequency, q, fs=rate))
    return restore(signal.sosfilt(sos, data, axis=0))


# --- time based and modulation ---------------------------------------------------------------

def echo(samples: np.ndarray, rate: int, delay: float = 0.5, decay: float = 0.5) -> np.ndarray:
    """Repeating echoes. The tail is cut at the end of the audio (the length is preserved)."""
    data, restore = _as2d(samples)
    step = max(1, round(delay * rate))
    out = data.copy()
    repeat = 1
    while repeat * step < data.shape[0] and decay**repeat > 1e-3 and repeat <= 80:
        out[repeat * step:] += decay**repeat * data[:-repeat * step]
        repeat += 1
    return restore(out)


def reverb(samples: np.ndarray, rate: int, room: float = 0.5, mix: float = 0.3) -> np.ndarray:
    """Schroeder reverb: four parallel combs and two all-pass stages. The tail is cut at the end."""
    data, restore = _as2d(samples)
    scale = rate / 44100 * (0.6 + 0.8 * room)
    feedback = 0.70 + 0.25 * room
    wet = np.zeros_like(data, dtype=float)
    for delay in (1116, 1188, 1277, 1356):
        size = max(1, round(delay * scale))
        a = np.zeros(size + 1)
        a[0], a[-1] = 1.0, -feedback
        wet += signal.lfilter([1.0], a, data, axis=0) / 4
    for delay in (556, 441):
        size = max(1, round(delay * rate / 44100))
        b, a = np.zeros(size + 1), np.zeros(size + 1)
        b[0], b[-1], a[0], a[-1] = -0.5, 1.0, 1.0, -0.5
        wet = signal.lfilter(b, a, wet, axis=0)
    return restore((1 - mix) * data + mix * wet)


# --- speed and pitch --------------------------------------------------------------------------

def _stretch(x: np.ndarray, factor: float) -> np.ndarray:
    """Waveform-similarity time stretch (WSOLA) of a 1-D signal: ``factor`` 2 is twice as fast.

    Short Hann grains are overlap-added at a fixed output hop; each grain is read from where the
    audio best continues the previous one, so the pitch is kept and the amplitude stays level."""
    size, hop, reach = 1024, 512, 256
    length = round(len(x) / factor)
    padded = np.pad(np.asarray(x, dtype=np.float64), (reach, size + reach))
    window = signal.windows.hann(size, sym=False)
    out = np.zeros(length + size)
    previous = reach  # grain start in ``padded``
    for number in range(-(-length // hop)):
        target = reach + round(number * hop * factor)
        if number:
            ahead = padded[previous + hop:previous + hop + size]
            wanted = padded[target - reach:target + reach + size]
            scores = np.lib.stride_tricks.sliding_window_view(wanted, size) @ ahead
            previous = target - reach + int(np.argmax(scores))
        else:
            previous = target
        grain = padded[previous:previous + size]
        out[number * hop:number * hop + size] += grain * window
    return out[:length]


def speed(samples: np.ndarray, rate: int, factor: float = 1.5) -> np.ndarray:
    """Play faster or slower; the pitch moves with the speed, like a tape."""
    data, restore = _as2d(samples)
    ratio = Fraction(1 / factor).limit_denominator(1000)
    return restore(signal.resample_poly(data, ratio.numerator, ratio.denominator, axis=0))


def tempo(samples: np.ndarray, rate: int, factor: float = 1.25) -> np.ndarray:
    """Make the audio faster or slower without changing its pitch."""
    data, restore = _as2d(samples)
    return restore(np.stack([_stretch(data[:, c], factor) for c in range(data.shape[1])], axis=1))


def pitch(samples: np.ndarray, rate: int, semitones: float = 2.0) -> np.ndarray:
    """Raise or lower the pitch by ``semitones``; the length is preserved."""
    ratio = 2 ** (semitones / 12)
    out = speed(tempo(samples, rate, 1 / ratio), rate, ratio)
    frames = len(samples)
    return out[:frames] if len(out) >= frames else np.pad(out, [(0, frames - len(out))] + [(0, 0)] * (out.ndim - 1))


def _sweep(count: int, rate: int, rate_hz: float, depth: float) -> np.ndarray:
    """LFO position in [0, 1] for every frame, centred on 0.5 and swinging ± depth/2."""
    return 0.5 + 0.5 * depth * np.sin(2 * np.pi * rate_hz * np.arange(count) / rate)


def _mix_bank(data: np.ndarray, outputs: Callable[[int], np.ndarray], size: int,
              position: np.ndarray) -> np.ndarray:
    """Cross-fade between ``size`` fixed filters according to ``position`` (0‥1).

    Filtering through a bank of *fixed* filters and fading between their outputs avoids the
    clicks that changing filter coefficients mid-stream would cause.
    """
    scaled = position * (size - 1)
    result = np.zeros_like(data)
    for index in range(size):
        weight = np.clip(1.0 - np.abs(scaled - index), 0.0, 1.0)
        if weight.any():
            result += outputs(index) * weight[:, None]
    return result


def phaser(samples: np.ndarray, rate: int, stages: float = 4.0, rate_hz: float = 0.4, depth: float = 0.8,
           mix: float = 0.5) -> np.ndarray:
    data, restore = _as2d(samples)
    count = max(2, int(stages))
    size = 12
    breaks = np.geomspace(200.0, min(4000.0, rate * 0.4), size)

    def chain(index: int) -> np.ndarray:
        tangent = np.tan(np.pi * breaks[index] / rate)
        coefficient = (tangent - 1) / (tangent + 1)
        sos = np.tile([coefficient, 1.0, 0.0, 1.0, coefficient, 0.0], (count, 1))
        return signal.sosfilt(sos, data, axis=0)

    swept = _mix_bank(data, chain, size, _sweep(data.shape[0], rate, rate_hz, depth))
    return restore((1 - mix) * data + mix * swept)


def wahwah(samples: np.ndarray, rate: int, rate_hz: float = 1.5, depth: float = 0.8,
           resonance: float = 2.5, mix: float = 0.8) -> np.ndarray:
    data, restore = _as2d(samples)
    size = 20
    centres = np.geomspace(350.0, min(2500.0, rate * 0.35), size)

    def band(index: int) -> np.ndarray:
        w0 = 2 * np.pi * centres[index] / rate
        alpha = np.sin(w0) / (2 * resonance)
        sos = _biquad(alpha, 0.0, -alpha, 1 + alpha, -2 * np.cos(w0), 1 - alpha)
        return signal.sosfilt(sos, data, axis=0)

    swept = _mix_bank(data, band, size, _sweep(data.shape[0], rate, rate_hz, depth))
    return restore((1 - mix) * data + mix * swept * 2.0)


def tremolo(samples: np.ndarray, rate: int, frequency: float = 4.0, depth: float = 0.5) -> np.ndarray:
    data, restore = _as2d(samples)
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * frequency * np.arange(data.shape[0]) / rate)
    return restore(data * (1.0 - depth * lfo)[:, None])


def distortion(samples: np.ndarray, rate: int, drive: float = 4.0) -> np.ndarray:
    del rate
    data, restore = _as2d(samples)
    return restore(np.tanh(drive * data) / np.tanh(drive))  # soft clipping, full scale stays full scale


# --- simple utilities ------------------------------------------------------------------------

def invert(samples: np.ndarray, rate: int) -> np.ndarray:
    del rate
    return -np.asarray(samples, dtype=np.float64)


def reverse(samples: np.ndarray, rate: int) -> np.ndarray:
    del rate
    return np.asarray(samples, dtype=np.float64)[::-1].copy()


# --- AI restoration (needs the optional packages; imports are inside the functions) ------------

def ai_denoise(samples: np.ndarray, rate: int, strength: float = 100.0) -> np.ndarray:
    """Pretrained DeepFilterNet3 denoising, mixed with the input by ``strength`` percent."""
    dry = np.asarray(samples, dtype=np.float64)
    if strength <= 0:
        return dry.copy()  # the model is not loaded at all
    wet = _audio_ai("AI Denoise").denoise_samples(dry, rate)
    warnings.warn("Denoising completed with pretrained DeepFilterNet3", EffectNotice)
    return _blend(dry, wet, strength)


def ai_declip(samples: np.ndarray, rate: int) -> np.ndarray:
    """Clipped speech generated again by VoiceFixer. Refuses audio without clipping."""
    from audamix.data.audio_data import AudioData

    audio = AudioData()
    audio.samples = samples
    audio.metadata = {"sample_rate": rate}
    output, message = _audio_ai("AI Declip").declip(audio)
    if not output.metadata.get("declipped", False):
        raise EffectRefused(message)
    warnings.warn(message, EffectNotice)
    return np.asarray(output.samples, dtype=np.float64)


def _dereverb_model() -> Any:
    """The shared SGMSE+ model, loaded on first use (imports Torch only here)."""
    from audamix.ai import model_cache

    def load() -> Any:
        try:
            from audamix.ai.dereverb import SgmseDereverb, checkpoint_path
        except ImportError as exc:
            raise RuntimeError(f"AI Dereverb needs the optional AI packages: {AI_INSTALL_HINT}") from exc
        return SgmseDereverb(checkpoint_path())

    return model_cache.get("sgmse_dereverb", load)


def ai_dereverb(samples: np.ndarray, rate: int, strength: float = 100.0, steps: float = 5.0) -> np.ndarray:
    """Pretrained SGMSE+ dereverberation. ``steps`` is the number of sampler steps (quality vs. time)."""
    dry = np.asarray(samples, dtype=np.float64)
    if strength <= 0:
        return dry.copy()  # the model is not loaded at all
    model = _dereverb_model()
    wet = model.enhance(dry, rate, int(steps))
    where = "GPU" if model.device == "cuda" else "CPU"
    warnings.warn(f"Dereverb completed with pretrained SGMSE+ on the {where}; result is an estimate",
                  EffectNotice)
    if model.device != "cuda":
        warnings.warn("Running on the CPU is very slow; a CUDA GPU is several times faster", EffectNotice)
    return _blend(dry, wet, strength)


VAD_RATE = 16000  # Silero VAD works at 16 kHz
VAD_FRAME = 512   # ... on 512-sample frames (32 ms)


def _gate_envelope(probability: np.ndarray, frames: int, rate: int, threshold: float, hold_ms: float,
                   release_ms: float, floor_db: float) -> np.ndarray:
    """Gain per sample from per-frame speech probabilities (no model needed).

    Frames at or above ``threshold`` are open. Each open region is extended by ``hold_ms`` on both
    sides, so short pauses between words are kept. The gain jumps to 1 within about 5 ms when the gate
    opens and falls back to the floor over ``release_ms`` when it closes.
    """
    if frames <= 0:
        return np.zeros(0)
    open_frames = np.asarray(probability, dtype=np.float64) >= threshold
    if open_frames.size == 0:
        return np.full(frames, _db(floor_db))
    hold = math.ceil(hold_ms * VAD_RATE / (1000.0 * VAD_FRAME))
    if hold:
        open_frames = maximum_filter1d(open_frames.astype(np.float64), size=2 * hold + 1) > 0
    target_frames = np.where(open_frames, 1.0, _db(floor_db))
    # Sample-and-hold from the 32 ms frame grid to the audio sample rate.
    index = np.floor(np.arange(frames) * VAD_RATE / (rate * VAD_FRAME)).astype(np.int64)
    stepped = target_frames[np.minimum(index, target_frames.size - 1)]
    fast = _smooth(stepped, rate, 5.0)           # attack: follows opening quickly
    slow = _smooth(stepped, rate, release_ms)    # release: lags behind when closing
    return np.maximum(fast, slow)


def vad_gate(samples: np.ndarray, rate: int, threshold: float = 0.5, hold_ms: float = 200.0,
             release_ms: float = 150.0, floor_db: float = -60.0) -> np.ndarray:
    """Mute everything the Silero VAD does not hear as speech. The gate is linked across channels."""
    data, restore = _as2d(samples)
    if data.shape[0] == 0:
        return restore(data.copy())
    try:
        from audamix.ai.vad import speech_probability
    except ImportError as exc:
        raise RuntimeError(f"Speech Gate needs the optional AI packages: {AI_INSTALL_HINT}") from exc
    mono = data.mean(axis=1)  # the mean, not max-abs: the VAD needs audio, not an envelope
    if rate != VAD_RATE:
        divisor = math.gcd(int(rate), VAD_RATE)
        mono = signal.resample_poly(mono, VAD_RATE // divisor, rate // divisor)
    probability = speech_probability(mono)
    gain = _gate_envelope(probability, data.shape[0], rate, threshold, hold_ms, release_ms, floor_db)
    return restore(data * gain[:, None])


def ai_bandwidth(samples: np.ndarray, rate: int, strength: float = 100.0, steps: float = 50.0) -> np.ndarray:
    """Rebuild the missing high frequencies of a band-limited recording (AudioSR, an estimate).

    Only the content above the detected cutoff is replaced; the rest is the original audio.
    """
    dry = np.asarray(samples, dtype=np.float64)
    if strength <= 0:
        return dry.copy()
    cutoff = detect_cutoff(dry, rate)
    if cutoff is None:
        warnings.warn("No band limit detected; nothing changed.", EffectNotice)
        return dry.copy()  # the model is not loaded at all
    wet = _audio_ai("AI Bandwidth").extend_bandwidth_samples(dry, rate, int(steps))
    merged = replace_above(dry, wet, rate, cutoff)
    warnings.warn("Bandwidth extension completed with pretrained AudioSR; result is an estimate", EffectNotice)
    return _blend(dry, merged, strength)




ISOLATION_LABELS = ("Vocals", "Drums", "Bass", "Other")  # choice index order, spec §3.4


def ai_isolate(samples: np.ndarray, rate: int, source: float = 0.0) -> np.ndarray:
    """Keep one stem (HTDemucs); the other stems are discarded. The result is an estimate."""
    dry = np.asarray(samples, dtype=np.float64)
    label = ISOLATION_LABELS[int(source)]
    wet = _audio_ai("AI Isolate").isolate_samples(dry, rate, int(source))
    warnings.warn(f"Isolation ({label}) completed with pretrained HTDemucs; result is an estimate",
                  EffectNotice)
    return np.asarray(wet, dtype=np.float64)


SPECS: dict[str, EffectSpec] = {
    "declip": EffectSpec("Repair Clipping", "Repair", (
        Param("margin_db", "Clipped within", 0.01, 0.0, 6.0, 2, " dB of the peak", step=0.01),
    ), declip, note="Rebuilds only the flattened peaks, for music and speech. If the new peaks go above "
                    "full scale, the whole track is lowered, because limiting would flatten them again."),
    "normalize": EffectSpec("Normalize", "Volume and Compression", (
        Param("target_db", "Peak level", -1.0, -60.0, 0.0, 1, " dBFS", step=0.5),
        Param("remove_dc", "Remove DC offset", 1.0, 0.0, 1.0, kind="bool"),
    ), normalize),
    "loudness_normalize": EffectSpec("Normalize Loudness", "Volume and Compression", (
        Param("target_lufs", "Target loudness", -16.0, -40.0, -5.0, 1, " LUFS", step=0.5),
    ), loudness_normalize, note="Measured over the whole selection (BS.1770). Common targets: -23 "
                                "(broadcast), -16 (podcasts), -14 (streaming). Peaks above full scale "
                                "follow your clipping choice."),
    "compressor": EffectSpec("Compressor", "Volume and Compression", (
        Param("threshold_db", "Threshold", -18.0, -60.0, 0.0, 1, " dB", step=0.5),
        Param("ratio", "Ratio", 2.0, 1.0, 20.0, 1, ":1"),
        Param("attack_ms", "Attack", 10.0, 1.0, 200.0, 0, " ms", step=5.0),
        Param("release_ms", "Release", 100.0, 10.0, 2000.0, 0, " ms", step=5.0),
        Param("makeup_db", "Make-up gain", 0.0, 0.0, 24.0, 1, " dB", step=0.5),
    ), compressor),
    "limiter": EffectSpec("Limiter", "Volume and Compression", (
        Param("limit_db", "Limit", -1.0, -24.0, 0.0, 1, " dBFS", step=0.5),
        Param("release_ms", "Release", 50.0, 5.0, 1000.0, 0, " ms", step=5.0),
    ), limiter),
    "noise_gate": EffectSpec("Noise Gate", "Volume and Compression", (
        Param("threshold_db", "Threshold", -40.0, -96.0, 0.0, 1, " dB", step=0.5),
        Param("release_ms", "Hold / release", 100.0, 5.0, 2000.0, 0, " ms", step=5.0),
        Param("floor_db", "Level when closed", -60.0, -96.0, 0.0, 1, " dB", step=0.5),
    ), noise_gate),
    "bass_treble": EffectSpec("Bass and Treble", "EQ and Filters", (
        Param("bass_db", "Bass", 6.0, -24.0, 24.0, 1, " dB", step=0.5),
        Param("treble_db", "Treble", 0.0, -24.0, 24.0, 1, " dB", step=0.5),
    ), bass_treble),
    "parametric_eq": EffectSpec("Parametric EQ", "EQ and Filters", (
        Param("frequency", "Centre frequency", 1000.0, 20.0, 20000.0, 0, " Hz", step=10.0,
              max_nyquist=True),
        Param("gain_db", "Gain", 6.0, -24.0, 24.0, 1, " dB", step=0.5),
        Param("q", "Q", 1.0, 0.1, 20.0, 2, step=0.1),
    ), parametric_eq),
    "notch": EffectSpec("Notch Filter", "EQ and Filters", (
        Param("frequency", "Frequency", 60.0, 20.0, 20000.0, 0, " Hz", step=10.0, max_nyquist=True),
        Param("q", "Q", 10.0, 0.5, 100.0, 1, step=0.1),
    ), notch),
    "echo": EffectSpec("Echo", "Delay and Modulation", (
        Param("delay", "Delay", 0.5, 0.01, 5.0, 2, " s", step=0.05),
        Param("decay", "Decay", 0.5, 0.0, 0.95, 2, step=0.05),
    ), echo, note="Echo tails are cut at the end of the selection."),
    "reverb": EffectSpec("Reverb", "Delay and Modulation", (
        Param("room", "Room size", 0.5, 0.0, 1.0, 2, step=0.05),
        Param("mix", "Wet amount", 0.3, 0.0, 1.0, 2, step=0.05),
    ), reverb, note="The reverb tail is cut at the end of the selection."),
    "speed": EffectSpec("Change Speed", "Speed and Pitch", (
        Param("factor", "Speed", 1.5, 0.25, 4.0, 2, " ×", step=0.05),
    ), speed, note="Pitch changes with the speed. The audio becomes shorter or longer.",
        changes_length=True),
    "tempo": EffectSpec("Change Tempo", "Speed and Pitch", (
        Param("factor", "Tempo", 1.25, 0.5, 2.0, 2, " ×", step=0.05),
    ), tempo, note="Pitch stays the same. The audio becomes shorter or longer; "
                   "quality drops for large changes.", changes_length=True),
    "pitch": EffectSpec("Change Pitch", "Speed and Pitch", (
        Param("semitones", "Semitones", 2.0, -12.0, 12.0, 1, step=0.5),
    ), pitch, note="Length stays the same; quality drops for large changes."),
    "phaser": EffectSpec("Phaser", "Delay and Modulation", (
        Param("stages", "Stages", 4.0, 2.0, 12.0, 0, kind="int", step=1.0),
        Param("rate_hz", "LFO rate", 0.4, 0.05, 10.0, 2, " Hz", step=0.1),
        Param("depth", "Depth", 0.8, 0.0, 1.0, 2, step=0.05),
        Param("mix", "Wet amount", 0.5, 0.0, 1.0, 2, step=0.05),
    ), phaser),
    "wahwah": EffectSpec("Wahwah", "Delay and Modulation", (
        Param("rate_hz", "LFO rate", 1.5, 0.05, 10.0, 2, " Hz", step=0.1),
        Param("depth", "Depth", 0.8, 0.0, 1.0, 2, step=0.05),
        Param("resonance", "Resonance", 2.5, 0.5, 10.0, 1, step=0.1),
        Param("mix", "Wet amount", 0.8, 0.0, 1.0, 2, step=0.05),
    ), wahwah),
    "tremolo": EffectSpec("Tremolo", "Delay and Modulation", (
        Param("frequency", "Rate", 4.0, 0.1, 40.0, 1, " Hz", step=0.1),
        Param("depth", "Depth", 0.5, 0.0, 1.0, 2, step=0.05),
    ), tremolo),
    "distortion": EffectSpec("Distortion", "Distortion", (
        Param("drive", "Drive", 4.0, 1.0, 50.0, 1),
    ), distortion),
    "invert": EffectSpec("Invert", "Special", (), invert),
    "reverse": EffectSpec("Reverse", "Special", (), reverse),
    "ai_dereverb": EffectSpec("AI Dereverb", AI_GROUP, (
        Param("strength", "Strength", 100.0, 0.0, 100.0, 0, " %", step=5.0),
        Param("steps", "Quality steps", 5.0, 3.0, 30.0, 0, kind="int", step=1.0),
    ), ai_dereverb, note=("Designed for speech; the result is an estimate. More steps are slower "
                          "and may sound cleaner.")),
    "ai_isolate": EffectSpec("AI Source Isolation", AI_GROUP, (
        Param("source", "Keep", 0.0, 0.0, 3.0, 0, kind="choice", labels=ISOLATION_LABELS),
    ), ai_isolate, note=("Keeps one stem and removes the rest; overlapping sources leave artifacts, "
                         "so the result is an estimate.")),
    "ai_bandwidth": EffectSpec("AI Bandwidth Extension", AI_GROUP, (
        Param("strength", "Strength", 100.0, 0.0, 100.0, 0, " %", step=5.0),
        Param("steps", "Quality steps", 50.0, 10.0, 200.0, 0, kind="int", step=10.0),
    ), ai_bandwidth, note=("Generates plausible high frequencies; it does not recover the original "
                           "recording. Does nothing if no band limit is found.")),
    "vad_gate": EffectSpec("Speech Gate (VAD)", AI_GROUP, (
        Param("threshold", "Speech probability", 0.5, 0.05, 0.95, 2, step=0.05),
        Param("hold_ms", "Hold", 200.0, 0.0, 2000.0, 0, " ms", step=10.0),
        Param("release_ms", "Release", 150.0, 0.0, 1000.0, 0, " ms", step=10.0),
        Param("floor_db", "Floor", -60.0, -90.0, 0.0, 0, " dB", step=1.0),
    ), vad_gate, note="Mutes what the speech model does not hear as speech. Runs on the CPU."),
    "ai_denoise": EffectSpec("AI Denoise", AI_GROUP, (
        Param("strength", "Strength", 100.0, 0.0, 100.0, 0, " %", step=5.0),
    ), ai_denoise, note="Runs a pretrained model on this computer; the first run loads it."),
    "ai_declip": EffectSpec("AI Declip", AI_GROUP, (), ai_declip, warning=(
        "VoiceFixer is made for speech. It generates the whole recording again, so music will be "
        "ruined. For music use Repair Clipping.")),
}


def apply_effect(name: str, samples: np.ndarray, rate: int, parameters: dict[str, float]) -> np.ndarray:
    """Validate ``parameters`` against the spec of ``name`` and run it. Extra keys are ignored."""
    spec = SPECS[name]
    values: dict[str, float] = {}
    for param in spec.params:
        value = float(parameters.get(param.key, param.default))
        if not np.isfinite(value) or not param.minimum <= value <= param.maximum:
            raise ValueError(f"{param.label} must be between {param.minimum:g} and {param.maximum:g}")
        if param.kind == "choice":
            if value != round(value) or not 0 <= value < len(param.labels):
                raise ValueError(f"{param.label} must be one of: {', '.join(param.labels)}")
        elif param.kind == "int" and value != round(value):
            raise ValueError(f"{param.label} must be a whole number")
        values[param.key] = value
    result = spec.func(np.asarray(samples, dtype=np.float64), int(rate), **values)
    if not spec.changes_length and result.shape != np.asarray(samples).shape:
        raise ValueError(f"{spec.title} changed the length of the audio")
    return result
