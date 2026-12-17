"""Undo keeps only what changed, and still brings back exactly the same audio."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from audamix.data.audio_data import AudioData
from audamix_frontend.history import History, State
from audamix_frontend.real_backend import AudioProject

RATE = 8000
FRAMES = RATE * 20


def state(samples: np.ndarray) -> State:
    return State(np.asarray(samples, dtype=np.float32), {}, (), object())


@pytest.fixture
def project(tmp_path: Path) -> AudioProject:
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, (FRAMES, 2))
    sf.write(tmp_path / "a.wav", noise, RATE, subtype="PCM_24")
    project = AudioProject()
    assert project.open_file(str(tmp_path / "a.wav"))[0]
    return project


def samples(project: AudioProject) -> np.ndarray:
    assert project._audio is not None and project._audio.samples is not None
    return project._audio.samples


def test_every_kind_of_edit_can_be_undone_and_redone_exactly(project: AudioProject) -> None:
    part = {"start": 5.0, "end": 6.0}
    seen = [samples(project).copy()]
    for edit in (lambda: project.apply_effect("gain", {"dB": -3.0, **part}),
                 lambda: project.edit("cut", part),
                 lambda: project.edit("paste", {"at": 12.0}),
                 lambda: project.apply_effect("gain", {"dB": -1.0}),
                 lambda: project.apply_effect("speed", {"factor": 2.0, **part}),
                 lambda: project.edit("trim", {"start": 2.0, "end": 15.0}),
                 lambda: project.edit("silence", {"start": 0.0, "end": 1.0})):
        ok, message = edit()
        assert ok, message
        seen.append(samples(project).copy())
    for _ in range(2):
        for expected in reversed(seen[:-1]):
            assert project.undo()
            np.testing.assert_array_equal(samples(project), expected)
        assert not project.can_undo()
        for expected in seen[1:]:
            assert project.redo()
            np.testing.assert_array_equal(samples(project), expected)
        assert not project.can_redo()


def test_a_small_edit_costs_little_memory(project: AudioProject) -> None:
    whole = samples(project).nbytes
    assert whole == FRAMES * 2 * 4  # 32-bit samples
    project.edit("silence", {"start": 5.0, "end": 6.0})
    assert project._history.size() < whole * 0.06  # one second of twenty
    project.add_label(1.0, 2.0, "note")
    assert project._history.size() < whole * 0.06
    project.undo()
    project.undo()
    assert project.unsaved() == ()


def test_24_bit_audio_survives_exactly(tmp_path: Path) -> None:
    values = np.random.default_rng(1).integers(-2 ** 23, 2 ** 23, 5000, dtype=np.int32) << 8
    sf.write(tmp_path / "in.wav", values, RATE, subtype="PCM_24")
    AudioData.load(str(tmp_path / "in.wav")).save(str(tmp_path / "out.wav"), subtype="PCM_24")
    np.testing.assert_array_equal(sf.read(tmp_path / "out.wav", dtype="int32")[0], values)


def test_repeating_audio_and_empty_tracks() -> None:
    history = History(10)
    for old, new in ((np.ones(10), np.ones(7)), (np.ones(7), np.ones(10)), (np.zeros(0), np.ones(3)),
                     (np.ones(5), np.zeros(0)), (np.ones(5), np.ones((5, 2)))):
        before, after = state(old), state(new)
        history.record(before, after)
        back = history.undo(after)
        assert back is not None and back.version is before.version
        np.testing.assert_array_equal(back.samples, old)
        forward = history.redo(back)
        assert forward is not None
        np.testing.assert_array_equal(forward.samples, new)


def test_memory_limit_drops_the_oldest_steps_but_keeps_one() -> None:
    history = History(100, max_bytes=1000)
    states = [state(np.full(100, value)) for value in range(6)]  # 400 bytes each
    for before, after in zip(states, states[1:], strict=False):
        history.record(before, after)
    assert history.size() == 800
    tiny = History(100, max_bytes=1)
    tiny.record(states[0], states[1])
    assert tiny.can_undo()


def test_ai_declip_result_can_be_undone(project: AudioProject, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from audamix.ai import audio_ai

    def declip(audio: AudioData) -> tuple[AudioData, str]:
        restored = AudioData()
        restored.samples = audio.samples * 0.5
        restored.metadata = {**audio.metadata, "declipped": True}
        return restored, "Restored estimate"

    monkeypatch.setattr(audio_ai, "shared", lambda: SimpleNamespace(declip=declip))
    original = samples(project).copy()
    assert project.apply_effect("ai_declip", {})[0]
    np.testing.assert_allclose(samples(project), original * 0.5, atol=1e-7)
    assert project.undo()
    np.testing.assert_array_equal(samples(project), original)
