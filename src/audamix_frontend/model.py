"""Backend boundary and deterministic demonstration implementations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from audamix.data.audio_data import SUPPORTED_AUDIO_EXTENSIONS

from .wave_data import WaveData

SUPPORTED_AUDIO_FILTER = "Audio (" + " ".join(f"*{suffix}" for suffix in SUPPORTED_AUDIO_EXTENSIONS) + ")"


@dataclass(frozen=True)
class ExportOptions:
    """What the export dialog asked for. ``None`` keeps the project's own value."""

    subtype: str | None = None  # encoding, e.g. PCM_24 or VORBIS
    sample_rate: int | None = None
    channels: int | None = None
    tags: dict[str, str] | None = None  # None keeps the tags the file was opened with
    ffmpeg: tuple[str, ...] | None = None  # Custom export: FFmpeg output options instead of libsndfile


@dataclass(frozen=True)
class Label:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TrackSnapshot:
    name: str
    duration: float
    sample_rate: int
    channels: int
    sample_count: int
    peaks: tuple[tuple[float, float], ...]
    revision: int = 0
    channel_peaks: tuple[tuple[tuple[float, float], ...], ...] = ()
    labels: tuple[Label, ...] = ()
    wave: WaveData | None = field(default=None, compare=False, repr=False)  # detail for zooming in


class ProjectModel(Protocol):
    def snapshot(self) -> TrackSnapshot | None: ...

    def open_file(self, path: str) -> tuple[bool, str]: ...

    def apply_effect(self, name: str, parameters: dict[str, float],
                     clip_mode: str = "limit") -> tuple[bool, str]: ...

    def cancel_effect(self) -> None: ...

    def capture_noise_profile(self, parameters: dict[str, float]) -> tuple[bool, str]: ...

    def undo(self) -> bool: ...

    def can_undo(self) -> bool: ...

    def redo(self) -> bool: ...

    def can_redo(self) -> bool: ...

    def can_compare(self) -> bool: ...

    def comparing(self) -> bool: ...

    def set_compare(self, on: bool) -> None: ...

    def can_paste(self) -> bool: ...

    def edit(self, name: str, parameters: dict[str, float]) -> tuple[bool, str]: ...

    def add_recording(self, samples: NDArray[np.floating[Any]], rate: int, at: float) -> tuple[bool, str]: ...

    def add_label(self, start: float, end: float, text: str) -> None: ...

    def remove_labels(self, start: float, end: float) -> int: ...

    def export_labels(self, path: str) -> tuple[bool, str]: ...

    def analyze(self, start: float, end: float) -> tuple[bool, dict[str, float] | str]: ...

    def spectrogram(self) -> tuple[NDArray[np.uint8], ...] | None: ...

    def level_at(self, seconds: float) -> tuple[float, ...]: ...

    def export_file(self, path: str, options: ExportOptions | None = None) -> tuple[bool, str]: ...

    def tags(self) -> dict[str, str]: ...

    def unsaved(self) -> tuple[str, ...]: ...

    def close(self) -> None: ...

    def set_controls(self, gain: float, pan: float) -> None: ...

    def set_undo_limit(self, steps: int) -> None: ...

    def preview_path(self) -> str: ...


class Transport(Protocol):
    def load(self, path: str) -> None: ...
    def play(self) -> None: ...

    def pause(self) -> None: ...

    def stop(self) -> None: ...

    def seek(self, seconds: float) -> None: ...

    def tick(self, seconds: float, duration: float) -> None: ...

    def position(self) -> float: ...

    def is_playing(self) -> bool: ...

    def is_paused(self) -> bool: ...

    def set_output_device(self, device_id: str) -> None: ...


class StubProject:
    def __init__(self) -> None:
        self._track: TrackSnapshot | None = None
        self._history: list[TrackSnapshot] = []
        self.controls = (1.0, 0.0)

    def snapshot(self) -> TrackSnapshot | None:
        return self._track

    def open_file(self, path: str) -> tuple[bool, str]:
        if Path(path).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            return False, "Demo backend accepts the supported Audamix audio extensions only."
        if not Path(path).is_file():
            return False, "The selected file does not exist."
        # This is deliberately generated data, not a decoded version of the file.
        peaks = tuple(
            (0.06 + 0.54 * abs(math.sin(i * 0.089) * math.sin(i * 0.013)),
             0.03 + 0.32 * abs(math.sin(i * 0.089) * math.sin(i * 0.013)))
            for i in range(2000)
        )
        self._track = TrackSnapshot(Path(path).name, 90.0, 44100, 2, 3_969_000, peaks)
        self._history.clear()
        return True, "Demo waveform loaded; file audio was not decoded."

    def capture_noise_profile(self, parameters: dict[str, float]) -> tuple[bool, str]:
        del parameters
        return True, "Demo only: noise profile recorded; audio was not analysed."

    def cancel_effect(self) -> None:
        """The demo applies effects instantly, so there is nothing to cancel."""

    def apply_effect(self, name: str, parameters: dict[str, float],
                     clip_mode: str = "limit") -> tuple[bool, str]:
        del clip_mode
        if self._track is None:
            return False, "Open a file first."
        self._history.append(self._track)
        old = self._track
        self._track = TrackSnapshot(old.name, old.duration, old.sample_rate, old.channels,
                                    old.sample_count, old.peaks, old.revision + 1)
        detail = ", ".join(f"{key}={value:g}" for key, value in parameters.items())
        return True, f"Demo only: {name} ({detail}) recorded; audio is unchanged."

    def undo(self) -> bool:
        if not self._history:
            return False
        self._track = self._history.pop()
        return True

    def can_undo(self) -> bool:
        return bool(self._history)

    def redo(self) -> bool:
        return False

    def can_redo(self) -> bool:
        return False

    def can_compare(self) -> bool:
        return False

    def comparing(self) -> bool:
        return False

    def set_compare(self, on: bool) -> None:
        del on  # the demo never changes any audio, so there is nothing to compare

    def can_paste(self) -> bool:
        return False

    def edit(self, name: str, parameters: dict[str, float]) -> tuple[bool, str]:
        del parameters
        return False, f"Demo backend cannot perform {name}."

    def add_recording(self, samples: NDArray[np.floating[Any]], rate: int, at: float) -> tuple[bool, str]:
        del samples, rate, at
        return False, "Demo backend cannot record."

    def add_label(self, start: float, end: float, text: str) -> None:
        del start, end, text

    def remove_labels(self, start: float, end: float) -> int:
        del start, end
        return 0

    def export_labels(self, path: str) -> tuple[bool, str]:
        del path
        return False, "Demo backend has no notes to export."

    def analyze(self, start: float, end: float) -> tuple[bool, dict[str, float] | str]:
        del start, end
        return False, "Demo backend has no audio to analyze."

    def spectrogram(self) -> tuple[NDArray[np.uint8], ...] | None:
        return None

    def level_at(self, seconds: float) -> tuple[float, ...]:
        del seconds
        return ()

    def tags(self) -> dict[str, str]:
        return {}

    def export_file(self, path: str, options: ExportOptions | None = None) -> tuple[bool, str]:
        del path, options
        return False, "Export unavailable: connect an audio backend first. No file was written."

    def unsaved(self) -> tuple[str, ...]:
        return ()  # the demo never changes any audio

    def close(self) -> None:
        self._track = None
        self._history.clear()

    def set_controls(self, gain: float, pan: float) -> None:
        self.controls = (gain, pan)

    def set_undo_limit(self, steps: int) -> None:
        del steps  # the demo model keeps no undo history

    def preview_path(self) -> str:
        return ""


class StubTransport:
    def __init__(self) -> None:
        self._position = 0.0
        self._playing = False
        self._paused = False

    def load(self, path: str) -> None:
        del path
        self.stop()

    def play(self) -> None:
        self._playing = True
        self._paused = False

    def pause(self) -> None:
        self._playing = False
        self._paused = True

    def stop(self) -> None:
        self._playing = False
        self._paused = False
        self._position = 0.0

    def seek(self, seconds: float) -> None:
        self._position = max(0.0, seconds)

    def tick(self, seconds: float, duration: float) -> None:
        if self._playing:
            self._position = min(duration, self._position + seconds)
            if self._position >= duration:
                self._playing = False

    def position(self) -> float:
        return self._position

    def is_playing(self) -> bool:
        return self._playing

    def is_paused(self) -> bool:
        return self._paused

    def set_output_device(self, device_id: str) -> None:
        del device_id
