"""Undo and redo that remember only the part of the audio that changed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .model import Label

Audio = NDArray[np.float32]
MAX_BYTES = 2 * 1024 ** 3  # very long tracks: fewer steps instead of running out of memory
_CHUNK = 1 << 16  # frames compared at once


@dataclass(frozen=True)
class State:
    """Everything that one undo step brings back."""

    samples: Audio
    metadata: dict[str, Any]
    labels: tuple[Label, ...]
    version: object  # the same object for the same audio, so "is this what was saved?" is one comparison


@dataclass(frozen=True)
class _Step:
    """How to get back to a state from its neighbour: put *part* in place of ``[start, end)``."""

    start: int
    end: int
    part: Audio
    metadata: dict[str, Any]
    labels: tuple[Label, ...]
    version: object


def _equal_frames(a: Audio, b: Audio) -> int:
    """Number of equal frames at the beginning of two arrays of the same length."""
    for begin in range(0, a.shape[0], _CHUNK):
        different = a[begin:begin + _CHUNK] != b[begin:begin + _CHUNK]
        if different.any():
            rows = different if different.ndim == 1 else different.any(axis=1)
            return begin + int(np.argmax(rows))
    return int(a.shape[0])


def _step_back(target: State, current: State) -> _Step:
    """The step that turns *current* into *target*."""
    old, new = target.samples, current.samples
    if old is new:
        start = end = stop = 0
    elif old.shape[1:] != new.shape[1:]:
        start, end, stop = 0, new.shape[0], old.shape[0]
    else:
        shared = min(old.shape[0], new.shape[0])
        start = _equal_frames(old[:shared], new[:shared])
        rest = shared - start
        tail = _equal_frames(old[old.shape[0] - rest:][::-1], new[new.shape[0] - rest:][::-1])
        end, stop = new.shape[0] - tail, old.shape[0] - tail
    # A copy, so the step does not keep the whole old array alive. The whole array needs no copy.
    part = old if stop - start == old.shape[0] else old[start:stop].copy()
    return _Step(start, end, part, target.metadata, target.labels, target.version)


def _apply(step: _Step, current: State) -> State:
    samples = current.samples
    if step.version is not current.version:
        if step.start == 0 and step.end == samples.shape[0]:
            samples = step.part
        else:
            samples = np.concatenate((samples[:step.start], step.part, samples[step.end:]), axis=0)
    return State(samples, step.metadata, step.labels, step.version)


class History:
    def __init__(self, limit: int, max_bytes: int = MAX_BYTES) -> None:
        self._limit = limit
        self._max_bytes = max_bytes
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []

    def record(self, before: State, after: State) -> None:
        """A new change; what could be redone is gone."""
        self._redo.clear()
        self._undo.append(_step_back(before, after))
        self._trim()

    def undo(self, current: State) -> State | None:
        if not self._undo:
            return None
        state = _apply(self._undo.pop(), current)
        self._redo.append(_step_back(current, state))
        return state

    def redo(self, current: State) -> State | None:
        if not self._redo:
            return None
        state = _apply(self._redo.pop(), current)
        self._undo.append(_step_back(current, state))
        self._trim()
        return state

    def before_last_change(self, current: State) -> State | None:
        """The audio before its last change, without undoing it. Steps that only changed notes are skipped."""
        state = current
        for step in reversed(self._undo):
            state = _apply(step, state)
            if state.version is not current.version:
                return state
        return None

    def has_earlier_audio(self, version: object) -> bool:
        return any(step.version is not version for step in self._undo)

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def set_limit(self, steps: int) -> None:
        self._limit = max(1, steps)
        self._trim()

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def size(self) -> int:
        """Bytes of audio kept for undo."""
        return sum(step.part.nbytes for step in self._undo)

    def _trim(self) -> None:
        del self._undo[:-self._limit]
        size = self.size()
        while size > self._max_bytes and len(self._undo) > 1:  # the last change can always be undone
            size -= self._undo.pop(0).part.nbytes
