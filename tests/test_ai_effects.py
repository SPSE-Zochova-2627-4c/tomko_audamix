"""Phase 1A tests: AI group, notices, model cache, and selection context for AI effects.

These tests use a fake AI effect and never load a model, so they run without Torch.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audamix.ai import model_cache
from audamix.dsp import effects
from audamix_frontend.real_backend import AudioProject

RATE = 8000
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_ai(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Register an AI-group effect that halves its input and records how many frames it got."""
    calls: list[int] = []

    def func(samples: np.ndarray, rate: int, strength: float = 100.0) -> np.ndarray:
        del rate, strength
        calls.append(samples.shape[0])
        return samples * 0.5

    spec = effects.EffectSpec(
        "Fake AI", effects.AI_GROUP,
        (effects.Param("strength", "Strength", 100.0, 0.0, 100.0, 0, " %"),), func,
    )
    monkeypatch.setitem(effects.SPECS, "fake_ai", spec)
    return calls


@pytest.fixture(autouse=True)
def empty_cache():
    model_cache.clear()
    yield
    model_cache.clear()


def write_tone(path: Path, amplitude: float = 0.25, seconds: float = 10.0, frequency: float = 100.0) -> None:
    times = np.arange(int(RATE * seconds)) / RATE
    sf.write(path, amplitude * np.sin(2 * np.pi * frequency * times), RATE)


def open_project(tmp_path: Path, **kwargs: float) -> tuple[AudioProject, Path]:
    path = tmp_path / "tone.wav"
    write_tone(path, **kwargs)
    project = AudioProject()
    assert project.open_file(str(path))[0]
    return project, path


def exported(project: AudioProject, tmp_path: Path) -> np.ndarray:
    out = tmp_path / "out.wav"
    assert project.export_file(str(out))[0]
    data, _ = sf.read(out)
    return data


# --- registry and notices -----------------------------------------------------------------------

def test_ai_group_and_helpers(fake_ai: list[int]) -> None:
    assert effects.is_ai_effect("fake_ai")
    assert not effects.is_ai_effect("gain") and not effects.is_ai_effect("no_such_effect")
    assert effects.AI_GROUP == "AI Restoration"


def test_notice_is_a_user_warning() -> None:
    assert issubclass(effects.EffectNotice, UserWarning)


# --- selection context --------------------------------------------------------------------------

def test_ai_effect_gets_context_on_both_sides(tmp_path: Path, fake_ai: list[int]) -> None:
    project, _ = open_project(tmp_path)
    assert project.apply_effect("fake_ai", {"start": 2.0, "end": 3.0})[0]
    assert fake_ai == [2 * RATE]  # 1 s selection + 0.5 s before + 0.5 s after


def test_context_is_clamped_at_the_start_of_the_track(tmp_path: Path, fake_ai: list[int]) -> None:
    project, _ = open_project(tmp_path)
    assert project.apply_effect("fake_ai", {"start": 0.2, "end": 1.0})[0]
    assert fake_ai == [int(1.5 * RATE)]  # 0.2 s before (clamped) + 0.8 s selection + 0.5 s after


def test_context_is_clamped_at_the_end_of_the_track(tmp_path: Path, fake_ai: list[int]) -> None:
    project, _ = open_project(tmp_path)
    assert project.apply_effect("fake_ai", {"start": 9.0, "end": 9.8})[0]
    assert fake_ai == [int(1.5 * RATE)]  # 0.5 s before + 0.8 s selection + 0.2 s after (clamped)


def test_samples_outside_the_selection_are_bit_identical(tmp_path: Path, fake_ai: list[int]) -> None:
    project, path = open_project(tmp_path)
    original, _ = sf.read(path)
    assert project.apply_effect("fake_ai", {"start": 2.0, "end": 3.0})[0]
    out = exported(project, tmp_path)
    assert np.array_equal(out[: 2 * RATE], original[: 2 * RATE])
    assert np.array_equal(out[3 * RATE:], original[3 * RATE:])


def test_selection_is_processed_and_seams_are_smooth(tmp_path: Path, fake_ai: list[int]) -> None:
    project, path = open_project(tmp_path)
    original, _ = sf.read(path)
    assert project.apply_effect("fake_ai", {"start": 2.0, "end": 3.0})[0]
    out = exported(project, tmp_path)
    middle = slice(2 * RATE + 80, 3 * RATE - 80)  # away from the 10 ms fades
    assert np.allclose(out[middle], 0.5 * original[middle], atol=1e-3)
    assert abs(out[2 * RATE] - original[2 * RATE]) < 0.05  # the seam is not a jump
    assert abs(out[3 * RATE] - original[3 * RATE]) < 0.05


def test_a_short_selection_still_works(tmp_path: Path, fake_ai: list[int]) -> None:
    project, _ = open_project(tmp_path)
    ok, _ = project.apply_effect("fake_ai", {"start": 5.0, "end": 5.02})
    assert ok and fake_ai == [int(0.5 * RATE) + int(0.02 * RATE) + int(0.5 * RATE)]


# --- clipping and status ------------------------------------------------------------------------

def test_output_above_full_scale_is_limited_by_the_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = effects.EffectSpec(
        "Loud AI", effects.AI_GROUP, (), lambda samples, rate: samples * 3.0,
    )
    monkeypatch.setitem(effects.SPECS, "loud_ai", spec)
    project, _ = open_project(tmp_path, amplitude=0.9, seconds=4.0)
    ok, message = project.apply_effect("loud_ai", {"start": 1.0, "end": 2.0})
    assert ok and "peaks limited" in message
    out = exported(project, tmp_path)
    assert np.max(np.abs(out)) <= 10 ** (-0.1 / 20) + 1e-3


def test_notice_from_the_effect_reaches_the_status_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def func(samples: np.ndarray, rate: int) -> np.ndarray:
        del rate
        warnings.warn("Fake done; result is an estimate", effects.EffectNotice)
        return samples.copy()

    monkeypatch.setitem(effects.SPECS, "noticing_ai",
                        effects.EffectSpec("Noticing AI", effects.AI_GROUP, (), func))
    project, _ = open_project(tmp_path)
    ok, message = project.apply_effect("noticing_ai", {"start": 1.0, "end": 2.0})
    assert ok
    assert "Fake done; result is an estimate" in message
    assert "EffectNotice" not in message


def test_library_warnings_stay_out_of_the_status_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def func(samples: np.ndarray, rate: int) -> np.ndarray:
        del rate
        warnings.warn("`torch.jit.script` is deprecated.", DeprecationWarning)
        warnings.warn("some library detail", UserWarning)
        warnings.warn("Fake done", effects.EffectNotice)
        return samples.copy()

    monkeypatch.setitem(effects.SPECS, "noisy_ai",
                        effects.EffectSpec("Noisy AI", effects.AI_GROUP, (), func))
    project, _ = open_project(tmp_path)
    ok, message = project.apply_effect("noisy_ai", {})
    assert ok
    assert message == "Applied noisy ai; Fake done"


def test_median_denoise_notice_still_reaches_the_status_line(tmp_path: Path) -> None:
    project, _ = open_project(tmp_path)
    ok, message = project.apply_effect("classical_denoise", {})
    assert ok and "median filter" in message


# --- model cache --------------------------------------------------------------------------------

def test_cache_calls_the_loader_once():
    calls = []

    def loader():
        calls.append(1)
        return object()

    first = model_cache.get("m", loader)
    assert model_cache.get("m", loader) is first
    assert len(calls) == 1


def test_clear_makes_the_next_use_load_again():
    calls = []

    def loader():
        calls.append(1)
        return object()

    model_cache.get("m", loader)
    model_cache.clear()
    model_cache.get("m", loader)
    assert len(calls) == 2


def test_failed_loader_leaves_nothing_cached():
    def broken():
        raise RuntimeError("no weights")

    with pytest.raises(RuntimeError):
        model_cache.get("m", broken)
    assert model_cache.get("m", lambda: "ok") == "ok"


def test_put_installs_a_fake():
    model_cache.put("m", "fake")
    assert model_cache.get("m", lambda: pytest.fail("loader must not run")) == "fake"


# --- import without Torch -----------------------------------------------------------------------

def test_effects_and_cache_import_without_torch():
    code = ("import sys; import audamix.dsp.effects, audamix.ai.model_cache; "
            "print('torch' in sys.modules, len(audamix.dsp.effects.SPECS))")
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                            capture_output=True, text=True, check=True)
    loaded_torch, count = result.stdout.split()
    assert loaded_torch == "False"
    assert int(count) >= 14


# --- Phase 1B: ai_denoise with strength ----------------------------------------------------------

class FakeDenoiser:
    """Stands in for AudioAI: 'denoises' by scaling, and counts how often the model runs."""

    def __init__(self) -> None:
        self.calls = 0

    def denoise_samples(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        del sample_rate
        self.calls += 1
        return samples * 0.1


@pytest.fixture
def fake_denoiser() -> FakeDenoiser:
    fake = FakeDenoiser()
    model_cache.put("audio_ai", fake)
    return fake


def test_ai_denoise_is_registered_in_the_ai_group() -> None:
    spec = effects.SPECS["ai_denoise"]
    assert spec.group == effects.AI_GROUP
    assert [p.key for p in spec.params] == ["strength"]
    assert spec.params[0].default == 100.0 and spec.params[0].maximum == 100.0


def test_denoise_strength_zero_is_identity_and_never_runs_the_model(fake_denoiser: FakeDenoiser) -> None:
    x = np.linspace(-0.5, 0.5, 1000)
    out = effects.apply_effect("ai_denoise", x, RATE, {"strength": 0.0})
    assert np.array_equal(out, x)
    assert fake_denoiser.calls == 0


def test_denoise_strength_100_is_the_model_output(fake_denoiser: FakeDenoiser) -> None:
    x = np.linspace(-0.5, 0.5, 1000)
    out = effects.apply_effect("ai_denoise", x, RATE, {"strength": 100.0})
    assert np.allclose(out, 0.1 * x, atol=1e-9)


def test_denoise_strength_50_mixes_dry_and_wet(fake_denoiser: FakeDenoiser) -> None:
    x = np.linspace(-0.5, 0.5, 1000)
    out = effects.apply_effect("ai_denoise", x, RATE, {"strength": 50.0})
    assert np.allclose(out, 0.55 * x, atol=1e-9)


def test_denoise_keeps_shape_mono_and_stereo(fake_denoiser: FakeDenoiser) -> None:
    mono = np.sin(np.arange(2000) / 10.0) * 0.5
    stereo = np.stack((mono, 0.5 * mono), axis=1)
    for data in (mono, stereo):
        out = effects.apply_effect("ai_denoise", data, RATE, {})
        assert out.shape == data.shape and np.all(np.isfinite(out))


def test_denoise_without_the_package_raises_with_the_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "audamix.ai.audio_ai", None)  # makes the import fail
    with pytest.raises(RuntimeError, match="requirements.txt"):
        effects.apply_effect("ai_denoise", np.zeros(100), RATE, {"strength": 100.0})


def test_denoise_failure_is_reported_and_the_track_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "audamix.ai.audio_ai", None)
    project, _ = open_project(tmp_path)
    ok, message = project.apply_effect("ai_denoise", {"start": 2.0, "end": 3.0})
    assert not ok and message.startswith("ai_denoise failed:")
    assert not project.can_undo()


def test_ai_denoise_is_one_card(qtbot, tmp_path: Path) -> None:
    from PySide6.QtCore import QSettings

    from audamix_frontend.window import MainWindow

    window = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    from audamix_frontend.sidebar import Card

    assert [c.action.objectName() for c in window.findChildren(Card)].count("ai_denoise") == 1


# --- Real model (runs only where the AI packages are installed) -----------------------------------

def _deepfilternet_installed() -> bool:
    from importlib import metadata

    try:
        metadata.version("deepfilternet")
    except metadata.PackageNotFoundError:
        return False
    return True


@pytest.mark.skipif(not _deepfilternet_installed(), reason="deepfilternet is not installed (.venv-ai)")
def test_real_denoise_keeps_shape_and_lowers_noise_only_audio() -> None:
    rate = 48000
    noise = 0.02 * np.random.default_rng(0).standard_normal(rate)
    out = effects.apply_effect("ai_denoise", noise, rate, {"strength": 100.0})
    assert out.shape == noise.shape and np.all(np.isfinite(out))
    assert np.std(out) < 0.5 * np.std(noise)


# --- Phase 1C: ai_dereverb (SGMSE+) -------------------------------------------------------------

from audamix.ai.chunking import chunked  # noqa: E402  (pure NumPy, no Torch)


def test_chunked_constant_signal_is_unchanged() -> None:
    x = np.full(10_000, 0.25)
    out = chunked(x, chunk=3000, overlap=500, process=lambda part: part.copy())
    assert np.allclose(out, 0.25)


def test_chunked_processes_every_sample_once_in_overlapping_pieces() -> None:
    calls: list[int] = []

    def process(part: np.ndarray) -> np.ndarray:
        calls.append(part.shape[0])
        return part

    x = np.arange(10_000, dtype=np.float64)
    out = chunked(x, chunk=3000, overlap=500, process=process)
    assert np.allclose(out, x)  # identity processing gives the input back
    assert calls[0] == 3000 and len(calls) == 4 and calls[-1] < 3000 + 1


def test_chunked_rejects_a_process_that_changes_the_length() -> None:
    with pytest.raises(ValueError):
        chunked(np.zeros(10_000), chunk=3000, overlap=500, process=lambda part: part[:-1])


class FakeDereverb:
    device = "cpu"

    def __init__(self) -> None:
        self.steps_seen: list[int] = []

    def enhance(self, samples: np.ndarray, rate: int, steps: int) -> np.ndarray:
        del rate
        self.steps_seen.append(steps)
        return samples * 0.2


@pytest.fixture
def fake_dereverb() -> FakeDereverb:
    fake = FakeDereverb()
    model_cache.put("sgmse_dereverb", fake)
    return fake


def test_dereverb_strength_zero_is_identity_and_never_loads_the_model(fake_dereverb: FakeDereverb) -> None:
    x = np.linspace(-0.5, 0.5, 1000)
    out = effects.apply_effect("ai_dereverb", x, RATE, {"strength": 0.0})
    assert np.array_equal(out, x) and fake_dereverb.steps_seen == []


def test_dereverb_full_strength_is_the_model_output_and_steps_are_passed(fake_dereverb: FakeDereverb) -> None:
    x = np.linspace(-0.5, 0.5, 1000)
    out = effects.apply_effect("ai_dereverb", x, RATE, {"strength": 100.0, "steps": 7.0})
    assert np.allclose(out, 0.2 * x, atol=1e-9)
    assert fake_dereverb.steps_seen == [7]


def test_dereverb_keeps_shape_mono_and_stereo(fake_dereverb: FakeDereverb) -> None:
    mono = np.sin(np.arange(2000) / 10.0) * 0.5
    stereo = np.stack((mono, 0.5 * mono), axis=1)
    for data in (mono, stereo):
        out = effects.apply_effect("ai_dereverb", data, RATE, {})
        assert out.shape == data.shape and np.all(np.isfinite(out))


def test_dereverb_warns_when_it_runs_on_the_cpu(fake_dereverb: FakeDereverb) -> None:
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        effects.apply_effect("ai_dereverb", np.zeros(100), RATE, {})
    text = " ".join(str(item.message) for item in seen)
    assert "Dereverb completed" in text and "CPU is very slow" in text


def test_dereverb_steps_must_be_a_whole_number(fake_dereverb: FakeDereverb) -> None:
    with pytest.raises(ValueError, match="whole number"):
        effects.apply_effect("ai_dereverb", np.zeros(100), RATE, {"steps": 5.5})


def test_dereverb_without_the_packages_raises_with_the_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "audamix.ai.dereverb", None)
    with pytest.raises(RuntimeError, match="requirements.txt"):
        effects.apply_effect("ai_dereverb", np.zeros(100), RATE, {"strength": 100.0})


def test_checkpoint_location_can_be_set_by_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("torch")  # the dereverb module imports Torch; needs the AI environment
    from audamix.ai import dereverb

    target = tmp_path / "model.ckpt"
    monkeypatch.setenv(dereverb.CHECKPOINT_ENV, str(target))
    assert dereverb.checkpoint_path() == target


def _dereverb_installed() -> bool:
    import importlib.util

    from audamix.dsp import effects as _effects  # noqa: F401  (module already imported)
    return importlib.util.find_spec("sgmse") is not None


@pytest.mark.skipif(not _dereverb_installed(), reason="sgmse is not installed (.venv-ai)")
def test_real_dereverb_keeps_shape_and_is_finite() -> None:
    from audamix.ai.dereverb import checkpoint_path

    if not checkpoint_path().is_file():
        pytest.skip("SGMSE+ checkpoint not downloaded (see OMISSIONS.md)")
    rate = 16000
    x = 0.1 * np.random.default_rng(1).standard_normal(rate)
    out = effects.apply_effect("ai_dereverb", x, rate, {"strength": 100.0, "steps": 3.0})
    assert out.shape == x.shape and np.all(np.isfinite(out))


def test_ai_declip_is_one_card(qtbot, tmp_path: Path) -> None:
    from PySide6.QtCore import QSettings

    from audamix_frontend.window import MainWindow

    window = MainWindow(settings=QSettings(str(tmp_path / "d.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    from audamix_frontend.sidebar import Card

    assert [c.action.objectName() for c in window.findChildren(Card)].count("ai_declip") == 1


# --- AI Declip: VoiceFixer returns (1, frames) per channel ---------------------------------------

class FakeFixer:
    def restore_inmem(self, wav: np.ndarray, cuda: bool = False) -> np.ndarray:
        del cuda
        return (wav * 0.5)[None, :-3]  # (1, frames), a few frames short like the real model


@pytest.mark.parametrize("shape", [(4410,), (4410, 2)])
def test_declip_keeps_the_input_shape(shape: tuple[int, ...]) -> None:
    pytest.importorskip("torch")
    from audamix.ai.audio_ai import AudioAI
    from audamix.data.audio_data import AudioData

    ai = AudioAI()
    ai._voicefixer = FakeFixer()
    audio = AudioData()
    audio.samples = np.clip(np.random.default_rng(0).normal(0, 1, shape), -1, 1)
    audio.metadata = {"sample_rate": 44100}
    result, _ = ai.declip(audio)
    assert result.samples is not None and result.samples.shape == shape
    assert result.metadata["declipped"] is True
    np.testing.assert_allclose(result.samples[:-3], audio.samples[:-3] * 0.5, atol=1e-6)
