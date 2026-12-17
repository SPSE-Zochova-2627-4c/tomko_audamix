"""Adapters between the Qt frontend and the existing audio-processing code."""

from __future__ import annotations

import tempfile
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QUrl, Slot
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer

from audamix.ai.chunking import Cancelled, cancel, interruptible
from audamix.data import ffmpeg_export
from audamix.data.audio_data import OUTPUT_FORMATS, TAG_SUPPORT, AudioData
from audamix.dsp import editing, effects
from audamix.dsp.signal_processor import STFT_SIZE, SignalProcessor

from .dialogs import device_key
from .history import History, State
from .model import ExportOptions, Label, TrackSnapshot
from .wave_data import WaveData


class _Refused(Exception):
    """An effect that cannot or should not run; the message is shown to the user as is."""

# Every undo step keeps a full copy of the audio, so the history must be bounded.
MAX_UNDO_STEPS = 20  # default; the Settings dialog can change it

# What to do when an effect would go above full scale: limit the peaks of the processed part,
# lower the whole track, or refuse.
CLIP_MODES = ("limit", "scale", "cancel")
CLIP_CEILING_DB = -0.1
# Filters and EQ start a little before the selection so their state has settled when it begins.
CONTEXT_SECONDS = 0.5
CONTEXT_EFFECTS = frozenset({"lowpass", "highpass", "bandpass", "bass_treble", "parametric_eq", "notch"})
# Reversing or inverting does not fade into the original audio: the blend would mix moments.
EDGE_BLEND_SKIP = frozenset({"reverse", "invert"})


def _default(name: str, key: str) -> float:
    return float(next(param.default for param in effects.SPECS[name].params if param.key == key))


def _remap_after_delete(labels: tuple[Label, ...], start: float, end: float) -> tuple[Label, ...]:
    """Move labels so they follow the audio after ``[start, end)`` is removed."""
    removed = end - start

    def move(value: float) -> float:
        return value if value <= start else start if value < end else value - removed

    kept = []
    for label in labels:
        point = label.end == label.start
        inside = label.start >= start and label.end <= end and (not point or label.start > start)
        if not inside:
            kept.append(Label(move(label.start), move(label.end), label.text))
    return tuple(kept)


def _remap_after_resize(labels: tuple[Label, ...], start: float, end: float,
                        new_end: float) -> tuple[Label, ...]:
    """Move labels when ``[start, end)`` becomes ``[start, new_end)``: inside ones scale, later ones shift."""
    ratio, shift = (new_end - start) / (end - start), new_end - end

    def move(value: float) -> float:
        return value if value <= start else start + (value - start) * ratio if value < end else value + shift

    return tuple(Label(move(item.start), move(item.end), item.text) for item in labels)


def _remap_after_insert(labels: tuple[Label, ...], at: float, length: float) -> tuple[Label, ...]:
    return tuple(Label(item.start + length if item.start >= at else item.start,
                       item.end + length if item.end >= at else item.end, item.text) for item in labels)


class AudioProject:
    """One editable track, with a non-destructive in-memory undo stack."""

    def __init__(self) -> None:
        self._audio: AudioData | None = None
        self._source: Path | None = None
        self._history = History(MAX_UNDO_STEPS)
        self._labels: tuple[Label, ...] = ()
        self._clipboard: tuple[NDArray[np.float64], int] | None = None
        self._spectrogram: tuple[int, tuple[NDArray[np.uint8], ...]] | None = None
        self._revision = 0
        self._snapshot: TrackSnapshot | None = None
        self._wave_of: AudioData | None = None  # the audio that the snapshot's waveform describes
        self._version = object()  # marks one state of the audio; undo brings the old mark back
        self._saved_version: object | None = None  # the state that is on disk
        self._saved_labels: tuple[Label, ...] = ()
        self._controls = (1.0, 0.0)
        self._preview_dir: tempfile.TemporaryDirectory[str] | None = None
        self._preview_key: tuple[int, tuple[float, float]] | None = None
        self._preview_file = ""
        self._noise: tuple[NDArray[np.float64], int] | None = None  # (samples, sample rate)

    def snapshot(self) -> TrackSnapshot | None:
        return self._snapshot

    def open_file(self, path: str) -> tuple[bool, str]:
        try:
            audio = AudioData.load(path)
            if audio.samples is None or not audio.samples.size:
                return False, "The audio file is empty."
            if audio.samples.ndim > 2 or (audio.samples.ndim == 2 and audio.samples.shape[1] > 2):
                return False, "Only mono and stereo audio are supported."
        except Exception as exc:
            return False, f"Could not open audio: {exc}"
        previous_audio = self._audio
        previous_snapshot = self._snapshot
        previous_key = self._preview_key
        previous_labels = self._labels
        self._audio = audio
        self._labels = ()
        self._revision += 1
        try:
            self._rebuild_snapshot()
        except Exception as exc:
            self._labels = previous_labels
            self._audio = previous_audio
            self._snapshot = previous_snapshot
            self._preview_key = previous_key
            self._revision -= 1
            return False, f"Could not prepare waveform: {exc}"
        self._source = Path(path).resolve()
        self._version = self._saved_version = object()
        self._saved_labels = ()
        self._history.clear()
        self._noise = None  # a noise profile belongs to the file it was taken from
        self._controls = (1.0, 0.0)
        return True, f"Opened {Path(path).name}"

    def _rebuild_snapshot(self) -> None:
        audio = self._audio
        if audio is None or audio.samples is None:
            self._snapshot = None
            return
        # Adding a note keeps the audio, so its summary can stay too.
        known = audio is self._wave_of
        previous = self._snapshot.wave if known and self._snapshot is not None else None
        samples = audio.samples[:, None] if audio.samples.ndim == 1 else audio.samples
        wave = previous if previous is not None else WaveData(samples)
        self._wave_of = audio
        channels: list[tuple[tuple[float, float], ...]] = []
        count = min(2048, samples.shape[0])
        edges = np.linspace(0, samples.shape[0], count + 1, dtype=np.int64)
        for channel in range(samples.shape[1]):
            low, high, rms = wave.columns(channel, edges)
            peaks = np.maximum(np.abs(low), np.abs(high))
            channels.append(tuple(zip(peaks.tolist(), rms.tolist(), strict=True)))
        self._snapshot = TrackSnapshot(
            str(audio.metadata.get("filename", "Untitled")), audio.get_duration(),
            int(audio.metadata["sample_rate"]), samples.shape[1], samples.shape[0],
            channels[0], self._revision, tuple(channels), self._labels, wave,
        )
        self._preview_key = None

    def _range(self, parameters: dict[str, float]) -> tuple[int, int] | None:
        """Sample range of the selection in ``parameters``, or ``None`` for the whole track."""
        assert self._audio is not None and self._audio.samples is not None
        frames = self._audio.samples.shape[0]
        rate = int(self._audio.metadata["sample_rate"])
        if "start" not in parameters or "end" not in parameters:
            return None
        start = editing.to_index(parameters["start"], rate, frames)
        end = editing.to_index(parameters["end"], rate, frames)
        return (start, end) if end > start and (start, end) != (0, frames) else None

    def _with_samples(self, samples: NDArray[np.float64]) -> AudioData:
        assert self._audio is not None
        result = AudioData()
        result.samples = np.asarray(samples, dtype=np.float32)  # effects compute in 64 bits
        result.metadata = self._audio.metadata.copy()
        result.metadata["duration"] = result.samples.shape[0] / int(result.metadata["sample_rate"])
        return result

    def _state(self) -> State:
        assert self._audio is not None and self._audio.samples is not None
        return State(self._audio.samples, self._audio.metadata, self._labels, self._version)

    def _restore(self, state: State) -> None:
        assert self._audio is not None
        if state.version is not self._version:  # otherwise only the notes changed
            self._audio = AudioData()
            self._audio.samples = state.samples
            self._audio.metadata = state.metadata
            self._version = state.version
            self._revision += 1
        self._labels = state.labels
        self._rebuild_snapshot()

    def _commit(self, audio: AudioData, labels: tuple[Label, ...] | None = None) -> None:
        before = self._state()
        self._audio = audio
        self._version = object()
        if labels is not None:
            self._labels = labels
        self._history.record(before, self._state())
        self._revision += 1
        self._rebuild_snapshot()

    def _set_labels(self, labels: tuple[Label, ...]) -> None:
        before = self._state()
        self._labels = labels
        self._history.record(before, self._state())
        self._rebuild_snapshot()

    def apply_effect(self, name: str, parameters: dict[str, float],
                     clip_mode: str = "limit") -> tuple[bool, str]:
        if self._audio is None or self._audio.samples is None:
            return False, "Open an audio file first."
        if clip_mode not in CLIP_MODES:
            return False, f"Unknown clip mode: {clip_mode}"
        if name == "declip" and clip_mode == "limit":
            clip_mode = "scale"  # a limiter would flatten the rebuilt peaks again
        audio = self._audio
        assert audio.samples is not None
        rate = int(audio.metadata["sample_rate"])
        frames = audio.samples.shape[0]
        cancel.clear()
        region = self._range(parameters)
        start, end = region if region is not None else (0, frames)
        resize = name in effects.SPECS and effects.SPECS[name].changes_length
        labels = None
        delay = float(parameters.get("delay", _default("echo", "delay")))
        if name == "echo" and round(delay * rate) >= end - start:
            return False, "Delay is longer than the selection; nothing to echo."
        # AI models look ahead, so they get context on both sides; filters only need the part before.
        both_sides = region is not None and (effects.is_ai_effect(name) or name == "ai_declip")
        context = round(CONTEXT_SECONDS * rate)
        before = context if region is not None and (name in CONTEXT_EFFECTS or both_sides) else 0
        after = context if both_sides else 0
        first, last = max(0, start - before), min(frames, end + after)
        source = self._with_samples(audio.samples[first:last])
        notice = ""
        try:
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter("always")
                ai = effects.is_ai_effect(name) or name == "ai_declip"
                with interruptible() if ai else nullcontext():
                    output = self._run_effect(name, parameters, source, rate)
                assert output.samples is not None
                if resize:
                    result, region, labels = self._place_resized(output.samples, start, end, rate)
                    wet = result[region[0]:region[1]] if region is not None else result
                else:
                    result, wet = self._place(name, audio.samples, output.samples, region, first, rate)
                result, notice = self._handle_clipping(name, result, wet, region, rate, clip_mode)
                final = self._with_samples(result)
                if cancel.is_set():
                    raise Cancelled
        except Cancelled:
            return False, "Cancelled."
        except _Refused as refusal:
            return False, str(refusal)
        except Exception as exc:
            return False, f"{name} failed: {exc}"
        self._commit(final, labels)
        message = f"Applied {name.replace('_', ' ')}" + (" to selection" if region is not None else "")
        if notice:
            message += "; " + notice
        # Only our own notices are for the user; libraries such as PyTorch also warn (deprecations).
        texts = [str(item.message) for item in notices if issubclass(item.category, effects.EffectNotice)]
        if texts:
            message += "; " + "; ".join(texts)
        return True, message

    def _run_effect(self, name: str, parameters: dict[str, float], source: AudioData,
                    rate: int) -> AudioData:
        """Run one effect on *source*; raises :class:`_Refused` when it cannot or should not run."""
        processor = SignalProcessor(source, protect="keep")
        if name == "gain":
            return processor.adjust_volume(10 ** (parameters["dB"] / 20))
        if name in {"lowpass", "highpass", "bandpass"}:
            return processor.apply_filter(
                name, parameters["Hz"], q_factor=float(parameters.get("q", 1.0)),
                order=int(parameters.get("order", 2)))
        if name == "classical_denoise":
            return processor.classical_denoise()
        if name == "noise_reduce":
            if self._noise is None:
                raise _Refused("Take a noise profile first: select noise-only audio and "
                               "choose Effects → Get Noise Profile.")
            noise, noise_rate = self._noise
            if noise_rate != rate:
                raise _Refused("The noise profile has another sample rate; take a new one.")
            assert source.samples is not None
            if noise.shape[1:] != source.samples.shape[1:]:
                raise _Refused("The noise profile has another channel count; take a new one.")
            return processor.classical_denoise(
                noise, reduction_db=float(parameters.get("reduction_db", 12.0)))
        if name in effects.SPECS:
            assert source.samples is not None
            result = effects.apply_effect(name, source.samples, rate, parameters)
            if result.shape != source.samples.shape:  # Change Speed and Tempo: check the new length as is
                processor = SignalProcessor(self._with_samples(result), protect="keep")
            return processor.from_samples(result)
        if name == "ai_declip":
            from audamix.ai.audio_ai import shared

            output, message = shared().declip(source)
            if not output.metadata.get("declipped", False):
                raise _Refused(message)
            return output
        raise _Refused(f"Unknown effect: {name}")

    def _place_resized(self, wet: NDArray[np.float64], start: int, end: int,
                       rate: int) -> tuple[NDArray[np.float64], tuple[int, int] | None, tuple[Label, ...]]:
        """Put a longer or shorter result in place of ``[start, end)`` and move the labels with it."""
        assert self._audio is not None and self._audio.samples is not None
        original = self._audio.samples
        whole = (start, end) == (0, original.shape[0])
        new_end = start + wet.shape[0]
        result = wet.copy() if whole else np.concatenate((original[:start], wet, original[end:]), axis=0)
        labels = _remap_after_resize(self._labels, start / rate, end / rate, new_end / rate)
        if whole:
            return result, None, labels
        for seam in (start, new_end):
            result = editing.smooth_join(result, seam, rate)
        return result, (start, new_end), labels

    def cancel_effect(self) -> None:
        """Ask the running AI effect to stop; it is dropped and the audio stays as it was."""
        cancel.set()

    @staticmethod
    def _place(name: str, original: NDArray[np.float64], processed: NDArray[np.float64],
               region: tuple[int, int] | None, first: int,
               rate: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Put the processed audio back: the whole track, or only the selection blended into the original.

        Returns the new track and the processed part that went into it."""
        if region is None:
            return np.array(processed, dtype=np.float64, copy=True), processed
        start, end = region
        # Keep only the selection: drop the context before it and after it.
        wet = processed[start - first : start - first + (end - start)]
        if wet.shape[0] != end - start:
            raise _Refused(f"{name} changed the length of the selection; nothing was applied.")
        if name not in EDGE_BLEND_SKIP:
            wet = editing.blend_edges(original[start:end], wet, rate,
                                      fade_in=start > 0, fade_out=end < original.shape[0])
        result = original.copy()
        result[start:end] = wet
        return result, wet

    @staticmethod
    def _handle_clipping(name: str, result: NDArray[np.float64], wet: NDArray[np.float64],
                         region: tuple[int, int] | None, rate: int,
                         clip_mode: str) -> tuple[NDArray[np.float64], str]:
        """Apply the user's clip rule when the result goes above full scale."""
        peak = float(np.max(np.abs(result), initial=0.0))
        if peak <= 1.0:
            return result, ""
        if clip_mode == "cancel":
            raise _Refused(f"{name} would go above full scale; nothing was applied.")
        if clip_mode == "scale":
            return result / peak, f"whole track lowered by {20 * np.log10(peak):.1f} dB"
        if region is None:
            return effects.limiter(result, rate, limit_db=CLIP_CEILING_DB), "peaks limited"
        start, end = region
        result[start:end] = effects.limiter(wet, rate, limit_db=CLIP_CEILING_DB)
        return result, "peaks limited"

    def capture_noise_profile(self, parameters: dict[str, float]) -> tuple[bool, str]:
        """Remember the selected audio as the noise profile for Reduce Noise."""
        if self._audio is None or self._audio.samples is None:
            return False, "Open an audio file first."
        rate = int(self._audio.metadata["sample_rate"])
        frames = self._audio.samples.shape[0]
        start = editing.to_index(float(parameters.get("start", 0.0)), rate, frames)
        end = editing.to_index(float(parameters.get("end", 0.0)), rate, frames)
        if end - start < STFT_SIZE:
            return False, f"Select at least {STFT_SIZE} samples of noise-only audio first."
        self._noise = (np.array(self._audio.samples[start:end], dtype=np.float64, copy=True), rate)
        return True, f"Noise profile taken from {(end - start) / rate:.2f} s"

    def edit(self, name: str, parameters: dict[str, float]) -> tuple[bool, str]:
        """Structural edits: cut/copy/paste/delete/trim/silence/fades and generators."""
        generator = name.startswith("generate_")
        if self._audio is None or self._audio.samples is None:
            if not generator:
                return False, "Open an audio file first."
            empty = AudioData()
            empty.samples = np.zeros(0)
            empty.metadata = {"filename": "Generated", "sample_rate": 44100, "channels": 1}
            self._audio = empty
            self._source = None
            self._saved_version = None
            self._saved_labels = ()
            self._history.clear()
            self._labels = ()
            created = True
        else:
            created = False
        samples = self._audio.samples
        assert samples is not None
        rate = int(self._audio.metadata["sample_rate"])
        frames = samples.shape[0]
        start = editing.to_index(parameters.get("start", 0.0), rate, frames)
        end = editing.to_index(parameters.get("end", 0.0), rate, frames)
        has_selection = end > start
        labels = self._labels
        try:
            if name == "copy":
                if not has_selection:
                    return False, "Select a region to copy."
                self._clipboard = (samples[start:end].copy(), rate)
                return True, f"Copied {(end - start) / rate:.2f} s"
            if name in {"cut", "delete"}:
                if not has_selection:
                    return False, f"Select a region to {name}."
                if end - start >= frames:
                    return False, "Cannot remove the whole track; close it instead."
                if name == "cut":
                    self._clipboard = (samples[start:end].copy(), rate)
                result = editing.smooth_join(editing.delete_range(samples, start, end), start, rate)
                labels = _remap_after_delete(labels, start / rate, end / rate)
                message = f"{name.capitalize()} {(end - start) / rate:.2f} s"
            elif name == "trim":
                if not has_selection:
                    return False, "Select the region to keep."
                result = editing.keep_range(samples, start, end)
                labels = _remap_after_delete(labels, end / rate, frames / rate)
                labels = _remap_after_delete(labels, 0.0, start / rate)
                message = "Trimmed to selection"
            elif name == "silence":
                if not has_selection:
                    return False, "Select a region to silence."
                result = editing.silence_range(samples, start, end)
                for edge in (start, end):  # the edges of the silenced region would click otherwise
                    result = editing.smooth_join(result, edge, rate)
                message = "Silenced selection"
            elif name in {"fade_in", "fade_out"}:
                if not has_selection:
                    return False, "Select a region to fade."
                result = editing.fade_range(samples, start, end, name.removeprefix("fade_"))
                message = f"Applied {name.replace('_', ' ')}"
            elif name == "paste" or generator:
                result, labels, message = self._insert(name, parameters, samples, labels, (start, end), rate)
            else:
                return False, f"Unknown edit: {name}"
        except _Refused as refusal:
            return False, str(refusal)
        except Exception as exc:
            if created:
                self._audio = None
            return False, f"{name} failed: {exc}"
        output = self._with_samples(result)
        if created:
            # A generated track starts a new project; the empty placeholder is not an undo step.
            self._audio = output
            self._version = object()
            self._revision += 1
            self._controls = (1.0, 0.0)
            self._rebuild_snapshot()
        else:
            self._commit(output, labels)
        return True, message

    def _insert(self, name: str, parameters: dict[str, float], samples: NDArray[np.float64],
                labels: tuple[Label, ...], selection: tuple[int, int],
                rate: int) -> tuple[NDArray[np.float64], tuple[Label, ...], str]:
        """Paste the clipboard or insert a generated clip, replacing the selection if there is one."""
        start, end = selection
        frames = samples.shape[0]
        channels = 1 if samples.ndim == 1 else samples.shape[1]
        has_selection = end > start
        if name.startswith("generate_"):
            clip = editing.generate(
                name.removeprefix("generate_"), rate, channels, parameters["duration"],
                parameters.get("frequency", 440.0), parameters.get("amplitude", 0.5),
                tuple(editing.NOISE_TYPES)[int(parameters.get("noise_type", 0))],
            )
            message = f"Generated {name.removeprefix('generate_')}"
        else:
            if self._clipboard is None:
                raise _Refused("Clipboard is empty.")
            clip = editing.match_clip(self._clipboard[0], self._clipboard[1], rate, channels)
            message = f"Pasted {clip.shape[0] / rate:.2f} s"
        at = start if has_selection else editing.to_index(parameters.get("at", 0.0), rate, frames)
        base = samples
        if has_selection and end - start < frames:
            base = editing.delete_range(samples, start, end)
            labels = _remap_after_delete(labels, start / rate, end / rate)
        elif has_selection:
            base, at = samples[:0], 0
            labels = ()
        result = editing.insert_clip(base, at, clip)
        for seam in (at, at + clip.shape[0]):  # both ends of the inserted clip
            result = editing.smooth_join(result, seam, rate)
        return result, _remap_after_insert(labels, at / rate, clip.shape[0] / rate), message

    def add_label(self, start: float, end: float, text: str) -> None:
        if self._audio is None:
            return
        duration = self._audio.get_duration()
        start = max(0.0, min(duration, start))
        end = max(start, min(duration, end))
        self._set_labels(tuple(sorted((*self._labels, Label(start, end, text)), key=lambda item: item.start)))

    def remove_labels(self, start: float, end: float) -> int:
        if self._audio is None:
            return 0
        kept = tuple(item for item in self._labels if not (item.end >= start and item.start <= end))
        removed = len(self._labels) - len(kept)
        if removed:
            self._set_labels(kept)
        return removed

    def export_labels(self, path: str) -> tuple[bool, str]:
        """Write the notes as tab-separated ``start end text`` lines, the format Audacity reads."""
        if not self._labels:
            return False, "There are no notes to export."
        lines = [f"{item.start:.6f}\t{item.end:.6f}\t{item.text.replace(chr(9), ' ').replace(chr(10), ' ')}"
                 for item in self._labels]
        try:
            Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as exc:
            return False, f"Export failed: {exc}"
        self._saved_labels = self._labels
        return True, f"Exported {len(lines)} note(s) to {Path(path).name}"

    def analyze(self, start: float, end: float) -> tuple[bool, dict[str, float] | str]:
        if self._audio is None or self._audio.samples is None:
            return False, "Open an audio file first."
        rate = int(self._audio.metadata["sample_rate"])
        frames = self._audio.samples.shape[0]
        a = editing.to_index(start, rate, frames)
        b = editing.to_index(end, rate, frames)
        data = self._audio.samples[a:b] if b > a else self._audio.samples
        try:
            return True, editing.analyze(data, rate)
        except ValueError as exc:
            return False, str(exc)

    def spectrogram(self) -> tuple[NDArray[np.uint8], ...] | None:
        """One spectrogram image per channel, top to bottom in channel order."""
        if self._audio is None or self._audio.samples is None:
            return None
        if self._spectrogram is None or self._spectrogram[0] != self._revision:
            images = editing.spectrogram_channels(self._audio.samples,
                                                  int(self._audio.metadata["sample_rate"]))
            self._spectrogram = (self._revision, tuple(images))
        return self._spectrogram[1]

    def level_at(self, seconds: float) -> tuple[float, ...]:
        """Peak level per channel (after Gain/Pan) in a 50 ms window starting at *seconds*."""
        if self._audio is None or self._audio.samples is None:
            return ()
        samples = self._audio.samples
        rate = int(self._audio.metadata["sample_rate"])
        a = editing.to_index(seconds, rate, samples.shape[0])
        window = samples[a:a + max(1, rate // 20)]
        if not window.size:
            return (0.0,) * (1 if samples.ndim == 1 else samples.shape[1])
        gain, pan = self._controls
        peaks = np.max(np.abs(window.reshape(window.shape[0], -1)), axis=0) * gain
        if peaks.size == 2:
            peaks = peaks * (min(1.0, 1.0 - pan), min(1.0, 1.0 + pan))
        return tuple(float(min(1.0, value)) for value in peaks)

    def undo(self) -> bool:
        state = self._history.undo(self._state()) if self._audio is not None else None
        if state is not None:
            self._restore(state)
        return state is not None

    def redo(self) -> bool:
        state = self._history.redo(self._state()) if self._audio is not None else None
        if state is not None:
            self._restore(state)
        return state is not None

    def can_undo(self) -> bool:
        return self._history.can_undo()

    def can_redo(self) -> bool:
        return self._history.can_redo()

    def can_paste(self) -> bool:
        return self._clipboard is not None

    def _render(self) -> AudioData:
        if self._audio is None or self._audio.samples is None:
            raise ValueError("No audio loaded")
        gain, pan = self._controls
        samples = np.asarray(self._audio.samples, dtype=np.float64).copy()
        samples *= gain
        if samples.ndim == 2 and samples.shape[1] == 2:
            samples[:, 0] *= min(1.0, 1.0 - pan)
            samples[:, 1] *= min(1.0, 1.0 + pan)
        samples = np.clip(samples, -1.0, 1.0)
        result = AudioData()
        result.samples = samples
        result.metadata = self._audio.metadata.copy()
        return result

    def tags(self) -> dict[str, str]:
        return dict(self._audio.metadata.get("tags", {})) if self._audio is not None else {}

    def export_file(self, path: str, options: ExportOptions | None = None) -> tuple[bool, str]:
        if self._audio is None:
            return False, "Open an audio file first."
        if self._source is not None and Path(path).resolve() == self._source:
            return False, "Choose an output path different from the source file."
        options = options or ExportOptions()
        message = f"Exported {Path(path).name}"
        try:
            audio = self._render()
            assert audio.samples is not None
            rate = int(audio.metadata["sample_rate"])
            audio.samples = editing.convert_format(audio.samples, rate, options.sample_rate, options.channels)
            audio.metadata["sample_rate"] = options.sample_rate or rate
            audio.metadata["channels"] = 1 if audio.samples.ndim == 1 else audio.samples.shape[1]
            tags = self.tags() if options.tags is None else {k: v for k, v in options.tags.items() if v}
            if options.ffmpeg is not None:
                ffmpeg_export.export(audio, path, options.ffmpeg, tags)
            else:
                audio.save(path, subtype=options.subtype, tags=tags)
            self._audio.metadata["tags"] = tags  # the next export starts from what was entered
            self._saved_version = self._version
        except Exception as exc:
            return False, f"Export failed: {exc}"
        format_name = OUTPUT_FORMATS.get(Path(path).suffix.lower(), ("",))[0]
        lost = [key for key in tags if key not in TAG_SUPPORT.get(format_name, TAG_SUPPORT["FLAC"])]
        if lost:
            message += f"; this format does not store: {', '.join(lost)}"
        return True, message

    def set_undo_limit(self, steps: int) -> None:
        self._history.set_limit(steps)

    def set_controls(self, gain: float, pan: float) -> None:
        controls = (gain, pan)
        if controls != self._controls:
            self._controls = controls
            self._preview_key = None

    def preview_path(self) -> str:
        if self._audio is None:
            return ""
        if self._preview_dir is None:
            self._preview_dir = tempfile.TemporaryDirectory(prefix="audamix-preview-")
        key = (self._revision, self._controls)
        if key != self._preview_key:
            number = len(list(Path(self._preview_dir.name).iterdir()))
            path = Path(self._preview_dir.name) / f"preview-{self._revision}-{number}.wav"
            self._render().save(str(path), format="WAV")
            self._preview_file = str(path)
            self._preview_key = key
        return self._preview_file

    def unsaved(self) -> tuple[str, ...]:
        """What would be lost now: ``"audio"``, ``"notes"``, both or nothing. Undoing everything clears it."""
        if self._audio is None:
            return ()
        lost = []
        if self._saved_version is not self._version:
            lost.append("audio")
        if self._labels and self._labels != self._saved_labels:
            lost.append("notes")
        return tuple(lost)

    def close(self) -> None:
        self._audio = None
        self._wave_of = None
        self._saved_version = None
        self._saved_labels = ()
        self._source = None
        self._history.clear()
        self._labels = ()
        self._spectrogram = None
        self._snapshot = None
        self._preview_key = None
        self._preview_file = ""
        if self._preview_dir is not None:
            self._preview_dir.cleanup()
            self._preview_dir = None


class AudioTransport(QObject):
    """Qt Multimedia playback adapter, owned by the main window."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.player: QMediaPlayer | None = None
        self.output: QAudioOutput | None = None
        self._source = ""
        self._position = 0.0
        self._play_pending = False  # Play was requested while the media was still loading
        self._device_id = ""

    def set_output_device(self, device_id: str) -> None:
        self._device_id = device_id
        self._apply_device()

    def _apply_device(self) -> None:
        if self.output is None or not self._device_id:
            return
        for device in QMediaDevices.audioOutputs():
            if device_key(device) == self._device_id:
                self.output.setDevice(device)
                return

    def _ensure_player(self) -> QMediaPlayer:
        if self.player is None:
            self.player = QMediaPlayer(self)
            self.output = QAudioOutput(self)
            self.player.setAudioOutput(self.output)
            self._apply_device()
            self.player.mediaStatusChanged.connect(self._status_changed)
        return self.player

    @staticmethod
    def _is_ready(player: QMediaPlayer) -> bool:
        return player.mediaStatus() in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
            QMediaPlayer.MediaStatus.EndOfMedia,
        )

    @Slot(QMediaPlayer.MediaStatus)
    def _status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        """Once a freshly loaded file is ready, apply the requested position and then play.

        Seeking before the media has loaded is silently lost (playback then starts at 0), so
        the first Play after loading a new source has to wait for this signal.
        """
        player = self.player
        if player is None or status not in (QMediaPlayer.MediaStatus.LoadedMedia,
                                            QMediaPlayer.MediaStatus.BufferedMedia):
            return
        if self._play_pending:
            self._play_pending = False
            player.setPosition(round(self._position * 1000))
            player.play()

    def load(self, path: str) -> None:
        if path != self._source:
            if path:
                player = self._ensure_player()
                player.stop()
                player.setSource(QUrl.fromLocalFile(path))
            elif self.player is not None:
                self.player.stop()
                self.player.setSource(QUrl())
            self._source = path
            self._position = 0.0
            self._play_pending = False

    def play(self) -> None:
        if not self._source:
            return
        player = self._ensure_player()
        if self._is_ready(player):
            player.play()
        else:
            self._play_pending = True  # started by _status_changed with the right position

    def pause(self) -> None:
        self._play_pending = False
        if self.player is not None:
            self.player.pause()

    def stop(self) -> None:
        self._play_pending = False
        if self.player is not None:
            self.player.stop()
        self._position = 0.0

    def seek(self, seconds: float) -> None:
        self._position = max(0.0, seconds)
        if self.player is not None and self.player.isSeekable():
            self.player.setPosition(round(seconds * 1000))

    def tick(self, seconds: float, duration: float) -> None:
        del seconds, duration

    def position(self) -> float:
        if self.player is not None and self.player.isSeekable():
            return self.player.position() / 1000
        return self._position

    def is_playing(self) -> bool:
        if self._play_pending:
            return True
        return self.player.isPlaying() if self.player is not None else False

    def is_paused(self) -> bool:
        return (self.player is not None
                and self.player.playbackState() == QMediaPlayer.PlaybackState.PausedState)
