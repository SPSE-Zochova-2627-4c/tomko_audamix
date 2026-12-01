"""Phase 2: the choice parameter and AI Source Isolation (HTDemucs).

Most tests use a fake separator, so they run without Torch. The real-model test needs demucs
(.venv-ai) and downloads the HTDemucs weights on first use.
"""

from __future__ import annotations

import sys
from importlib import metadata

import numpy as np
import pytest
from PySide6.QtWidgets import QComboBox

from audamix.ai import model_cache
from audamix.dsp import effects
from audamix_frontend.dialogs import EffectDialog

RATE = 16000


class FakeSeparator:
    """Stands in for AudioAI: each stem is the input scaled by a different factor."""

    def __init__(self) -> None:
        self.sources_seen: list[int] = []

    def isolate_samples(self, samples: np.ndarray, sample_rate: int, source: int) -> np.ndarray:
        del sample_rate
        self.sources_seen.append(source)
        return samples * (0.1 * (source + 1))


@pytest.fixture
def fake_separator() -> FakeSeparator:
    fake = FakeSeparator()
    model_cache.put("audio_ai", fake)
    yield fake
    model_cache.clear()


def test_choice_parameter_is_registered_with_labels() -> None:
    param = effects.SPECS["ai_isolate"].params[0]
    assert param.kind == "choice"
    assert param.labels == ("Vocals", "Drums", "Bass", "Other")
    assert (param.minimum, param.maximum) == (0.0, 3.0)
    assert effects.SPECS["ai_isolate"].group == effects.AI_GROUP


@pytest.mark.parametrize("bad", [4.0, -1.0, 1.5])
def test_choice_values_outside_the_options_are_rejected(bad: float, fake_separator: FakeSeparator) -> None:
    with pytest.raises(ValueError, match="must be"):
        effects.apply_effect("ai_isolate", np.zeros(100), RATE, {"source": bad})
    assert fake_separator.sources_seen == []


def test_each_stem_gives_a_different_output(fake_separator: FakeSeparator) -> None:
    x = np.linspace(-0.5, 0.5, 1000)
    outputs = [effects.apply_effect("ai_isolate", x, RATE, {"source": float(index)}) for index in range(4)]
    assert fake_separator.sources_seen == [0, 1, 2, 3]
    for first in range(4):
        for second in range(first + 1, 4):
            assert not np.allclose(outputs[first], outputs[second])


def test_isolation_keeps_shape_for_mono_and_stereo(fake_separator: FakeSeparator) -> None:
    mono = np.sin(np.arange(2000) / 9.0) * 0.5
    stereo = np.stack((mono, 0.5 * mono), axis=1)
    for data in (mono, stereo):
        out = effects.apply_effect("ai_isolate", data, RATE, {"source": 2.0})
        assert out.shape == data.shape and np.all(np.isfinite(out))


def test_isolation_without_the_package_raises_with_the_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "audamix.ai.audio_ai", None)
    with pytest.raises(RuntimeError, match="requirements-ai.txt"):
        effects.apply_effect("ai_isolate", np.zeros(100), RATE, {"source": 0.0})


# --- dialog -------------------------------------------------------------------------------------

def test_dialog_shows_a_combo_box_with_the_stem_names(qtbot) -> None:
    dialog = EffectDialog(effects.SPECS["ai_isolate"])
    qtbot.addWidget(dialog)
    combo = dialog._widgets["source"]
    assert isinstance(combo, QComboBox)
    assert [combo.itemText(i) for i in range(combo.count())] == ["Vocals", "Drums", "Bass", "Other"]
    assert dialog.parameters() == {"source": 0.0}


def test_dialog_returns_the_chosen_index_and_restores_the_default(qtbot) -> None:
    dialog = EffectDialog(effects.SPECS["ai_isolate"])
    qtbot.addWidget(dialog)
    dialog._widgets["source"].setCurrentIndex(3)
    assert dialog.parameters() == {"source": 3.0}
    dialog._restore()
    assert dialog.parameters() == {"source": 0.0}


def test_dialog_restores_a_remembered_choice(qtbot) -> None:
    dialog = EffectDialog(effects.SPECS["ai_isolate"], values={"source": 2.0})
    qtbot.addWidget(dialog)
    assert dialog.parameters() == {"source": 2.0}


def test_dialog_clamps_a_remembered_choice_that_no_longer_exists(qtbot) -> None:
    dialog = EffectDialog(effects.SPECS["ai_isolate"], values={"source": 9.0})
    qtbot.addWidget(dialog)
    assert dialog.parameters() == {"source": 3.0}


# --- real model (demucs in .venv-ai) ------------------------------------------------------------

def _demucs_installed() -> bool:
    try:
        metadata.version("demucs")
    except metadata.PackageNotFoundError:
        return False
    return True


@pytest.mark.skipif(not _demucs_installed(), reason="demucs is not installed (.venv-ai)")
def test_real_htdemucs_separates_different_stems() -> None:
    model_cache.clear()
    rate = 44100
    t = np.arange(rate * 3) / rate
    # A 220 Hz tone stands in for "bass" and a 2 kHz tone for "vocals": both are in one mix.
    mix = np.stack((0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 2000 * t),) * 2, axis=1)
    vocals = effects.apply_effect("ai_isolate", mix, rate, {"source": 0.0})
    drums = effects.apply_effect("ai_isolate", mix, rate, {"source": 1.0})
    assert vocals.shape == mix.shape and np.all(np.isfinite(vocals))
    assert not np.allclose(vocals, drums, atol=1e-3)
    model_cache.clear()
