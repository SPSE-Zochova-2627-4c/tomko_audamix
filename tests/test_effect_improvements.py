"""Tests for docs/EFFECTS_IMPROVEMENTS_SPEC.md: decimal point, tool dialogs, clipping, edges,
frequency limits, whole-number parameters, echo, remembered values and noise reduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QLocale, QSettings
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from audamix.dsp import editing, effects
from audamix_frontend.dialogs import TOOL_CHECKS, TOOL_SPECS, EffectDialog
from audamix_frontend.numbers import DecimalSpinBox
from audamix_frontend.real_backend import AudioProject
from audamix_frontend.widgets import SelectionBar
from audamix_frontend.window import MainWindow

RATE = 8000


def write_tone(path: Path, amplitude: float = 0.25, seconds: float = 20.0) -> None:
    times = np.arange(int(RATE * seconds)) / RATE
    sf.write(path, amplitude * np.sin(2 * np.pi * 440 * times), RATE)


@pytest.fixture
def slovak_locale():
    """System locale with a decimal comma, as on the development machine."""
    old = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.Slovak, QLocale.Country.Slovakia))
    yield
    QLocale.setDefault(old)


# --- E1: decimal point ------------------------------------------------------------------------

def test_spin_boxes_show_a_point_under_a_comma_locale(qtbot: QtBot, slovak_locale: None) -> None:
    box = DecimalSpinBox()
    qtbot.addWidget(box)
    box.setRange(0, 100)
    box.setDecimals(2)
    box.setValue(1.5)
    assert "," not in box.text()
    assert box.text().startswith("1.5")


def test_typed_decimal_comma_is_read_as_a_point(qtbot: QtBot, slovak_locale: None) -> None:
    box = DecimalSpinBox()
    qtbot.addWidget(box)
    box.setRange(0, 100)
    box.setDecimals(2)
    assert box.valueFromText("1,5") == pytest.approx(1.5)
    assert box.valueFromText("1.5") == pytest.approx(1.5)
    box.show()
    box.lineEdit().selectAll()
    QTest.keyClicks(box.lineEdit(), "1,5")  # typed by the user, as on a comma-locale keyboard
    box.interpretText()
    assert box.value() == pytest.approx(1.5)
    assert "," not in box.text()


def test_every_numeric_field_in_the_effect_dialogs_uses_a_point(qtbot: QtBot, slovak_locale: None) -> None:
    for spec in list(effects.SPECS.values()) + list(TOOL_SPECS.values()):
        if not spec.params:
            continue
        dialog = EffectDialog(spec, sample_rate=44100)
        qtbot.addWidget(dialog)
        for widget in dialog._widgets.values():
            if isinstance(widget, DecimalSpinBox):
                assert "," not in widget.text(), spec.title


def test_selection_bar_uses_a_point(qtbot: QtBot, slovak_locale: None) -> None:
    bar = SelectionBar()
    qtbot.addWidget(bar)
    bar.set_selection(1.5, 2.25)
    for box in (bar.start, bar.end, bar.length):
        assert "," not in box.text()
    assert bar.start.text().startswith("1.5")


# --- E2: gain and filters in the effect dialog ------------------------------------------------

def test_gain_and_filters_have_dialog_specs_with_their_parameters() -> None:
    assert [p.key for p in TOOL_SPECS["gain"].params] == ["dB"]
    assert [p.key for p in TOOL_SPECS["lowpass"].params] == ["Hz", "order"]
    assert [p.key for p in TOOL_SPECS["bandpass"].params] == ["Hz", "q", "order"]
    assert not set(TOOL_SPECS) & set(effects.SPECS)  # not listed twice in the menus


def test_bandpass_check_rejects_bands_outside_nyquist() -> None:
    check = TOOL_CHECKS["bandpass"]
    assert check({"Hz": 2000.0, "q": 1.0}, 44100) == ""
    assert check({"Hz": 20000.0, "q": 0.5}, 44100) != ""  # 20000 ± 20000 passes Nyquist
    assert check({"Hz": 100.0, "q": 0.5}, 44100) != ""  # 100 ± 100 reaches 0 Hz


def test_bandpass_dialog_disables_ok_for_an_impossible_band(qtbot: QtBot) -> None:
    dialog = EffectDialog(TOOL_SPECS["bandpass"], sample_rate=44100, check=TOOL_CHECKS["bandpass"])
    qtbot.addWidget(dialog)
    assert dialog._ok.isEnabled()
    dialog._widgets["q"].setValue(0.1)
    dialog._widgets["Hz"].setValue(20000)
    assert not dialog._ok.isEnabled()
    dialog._widgets["q"].setValue(1.0)
    dialog._widgets["Hz"].setValue(1000)
    assert dialog._ok.isEnabled()


# --- E3: clipping ------------------------------------------------------------------------------

def _loud_project(tmp_path: Path) -> AudioProject:
    path = tmp_path / "loud.wav"
    write_tone(path, amplitude=0.9, seconds=6.0)
    project = AudioProject()
    assert project.open_file(str(path))[0]
    return project


def test_clipping_gain_is_refused_when_asked(tmp_path: Path) -> None:
    project = _loud_project(tmp_path)
    ok, message = project.apply_effect("gain", {"dB": 3.0, "start": 2.0, "end": 4.0}, "cancel")
    assert not ok and "nothing was applied" in message
    assert not project.can_undo()


def test_clipping_gain_limits_only_the_peaks_by_default(tmp_path: Path) -> None:
    project = _loud_project(tmp_path)
    ok, message = project.apply_effect("gain", {"dB": 3.0, "start": 2.0, "end": 4.0})
    assert ok and "peaks limited" in message
    out = tmp_path / "limited.wav"
    assert project.export_file(str(out))[0]
    data, _ = sf.read(out)
    assert np.max(np.abs(data)) <= 10 ** (-0.1 / 20) + 1e-3
    assert abs(np.max(np.abs(data[: 2 * RATE])) - 0.9) < 0.01  # outside the selection: untouched


def test_clipping_gain_can_lower_the_whole_track_instead(tmp_path: Path) -> None:
    project = _loud_project(tmp_path)
    ok, message = project.apply_effect("gain", {"dB": 3.0, "start": 2.0, "end": 4.0}, "scale")
    assert ok and "whole track lowered" in message
    out = tmp_path / "scaled.wav"
    assert project.export_file(str(out))[0]
    data, _ = sf.read(out)
    assert abs(np.max(np.abs(data)) - 1.0) < 1e-3
    # The loudest point of the selection (1.271) sets the scale, so the untouched audio is lowered
    # by the same factor: 0.9 / 1.271 = 0.708.
    assert abs(np.max(np.abs(data[: 2 * RATE])) - 0.9 / (0.9 * 10 ** (3 / 20))) < 0.01


def test_unknown_clip_mode_is_rejected(tmp_path: Path) -> None:
    project = _loud_project(tmp_path)
    ok, message = project.apply_effect("gain", {"dB": 0.0}, "explode")
    assert not ok and "clip mode" in message


# --- E4: edges ---------------------------------------------------------------------------------

def test_blend_edges_fades_only_the_requested_edges() -> None:
    dry, wet = np.ones(1000), np.zeros(1000)
    out = editing.blend_edges(dry, wet, 1000, milliseconds=10.0, fade_in=True, fade_out=False)
    assert out[0] == pytest.approx(1.0)  # starts as the original
    assert out[9] == pytest.approx(0.0)  # reaches the processed audio after 10 ms
    assert not out[10:].any()  # the middle is the processed audio
    assert out[-1] == pytest.approx(0.0)  # no fade at this end


def test_gain_on_selection_fades_in_and_out_then_holds_the_level(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    write_tone(path, amplitude=0.5, seconds=4.0)
    project = AudioProject()
    project.open_file(str(path))
    assert project.apply_effect("gain", {"dB": -20.0, "start": 1.0, "end": 3.0})[0]
    out = tmp_path / "gain.wav"
    project.export_file(str(out))
    data, _ = sf.read(out)
    middle = data[RATE + 80: 3 * RATE - 80]
    assert abs(np.max(np.abs(middle)) - 0.05) < 0.003  # -20 dB applied to the middle
    assert abs(np.max(np.abs(data[: RATE])) - 0.5) < 0.01  # before the selection: untouched


def test_filter_on_a_selection_keeps_the_passband_level(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    write_tone(path, amplitude=0.5, seconds=4.0)
    project = AudioProject()
    project.open_file(str(path))
    ok, _ = project.apply_effect("lowpass", {"Hz": 2000.0, "order": 2, "start": 2.0, "end": 3.0})
    assert ok
    out = tmp_path / "lp.wav"
    project.export_file(str(out))
    data, _ = sf.read(out)
    middle = data[2 * RATE + 80: 3 * RATE - 80]
    assert abs(np.max(np.abs(middle)) - 0.5) < 0.01  # 440 Hz is well inside a 2 kHz low-pass


# --- E5: frequency limits ----------------------------------------------------------------------

def test_frequency_fields_stop_below_nyquist_for_the_file_rate(qtbot: QtBot) -> None:
    dialog = EffectDialog(effects.SPECS["parametric_eq"], sample_rate=16000)
    qtbot.addWidget(dialog)
    widget = dialog._widgets["frequency"]
    assert widget.maximum() == pytest.approx(7999)
    wide = EffectDialog(effects.SPECS["parametric_eq"], sample_rate=48000)
    qtbot.addWidget(wide)
    assert wide._widgets["frequency"].maximum() == pytest.approx(20000)


def test_default_above_nyquist_is_clamped(qtbot: QtBot) -> None:
    dialog = EffectDialog(TOOL_SPECS["lowpass"], sample_rate=2000)
    qtbot.addWidget(dialog)
    assert dialog.parameters()["Hz"] == pytest.approx(999)


# --- E6: whole numbers and steps ---------------------------------------------------------------

def test_stages_is_a_whole_number_in_the_dialog_and_the_backend(qtbot: QtBot) -> None:
    dialog = EffectDialog(effects.SPECS["phaser"])
    qtbot.addWidget(dialog)
    assert dialog._widgets["stages"].decimals() == 0
    assert dialog._widgets["stages"].singleStep() == 1
    x = np.zeros(RATE)
    with pytest.raises(ValueError, match="whole number"):
        effects.apply_effect("phaser", x, RATE, {"stages": 4.5})
    assert effects.apply_effect("phaser", x, RATE, {"stages": 4.0}).shape == x.shape


def test_arrow_steps_follow_the_table(qtbot: QtBot) -> None:
    dialog = EffectDialog(effects.SPECS["echo"])
    qtbot.addWidget(dialog)
    assert dialog._widgets["delay"].singleStep() == pytest.approx(0.05)
    dialog = EffectDialog(effects.SPECS["parametric_eq"])
    qtbot.addWidget(dialog)
    assert dialog._widgets["frequency"].singleStep() == pytest.approx(10)
    assert dialog._widgets["q"].singleStep() == pytest.approx(0.1)


# --- E7: echo ----------------------------------------------------------------------------------

def test_echo_longer_than_the_selection_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    write_tone(path, seconds=4.0)
    project = AudioProject()
    project.open_file(str(path))
    ok, message = project.apply_effect("echo", {"delay": 2.0, "decay": 0.5, "start": 1.0, "end": 2.0})
    assert not ok and "nothing to echo" in message
    assert not project.can_undo()


def test_echo_note_is_shown_in_the_dialog(qtbot: QtBot) -> None:
    assert "cut" in effects.SPECS["echo"].note


# --- E8: remembered values ---------------------------------------------------------------------

def test_values_are_remembered_and_clamped(qtbot: QtBot, tmp_path: Path) -> None:
    window = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window._remember_values("gain", TOOL_SPECS["gain"], {"dB": -3.5})
    assert window._saved_values("gain", TOOL_SPECS["gain"]) == {"dB": -3.5}
    dialog = EffectDialog(TOOL_SPECS["gain"], values={"dB": -3.5})
    qtbot.addWidget(dialog)
    assert dialog.parameters()["dB"] == pytest.approx(-3.5)
    clamped = EffectDialog(TOOL_SPECS["gain"], values={"dB": 99.0})
    qtbot.addWidget(clamped)
    assert clamped.parameters()["dB"] == pytest.approx(24.0)


def test_reset_to_defaults_restores_the_spec(qtbot: QtBot) -> None:
    dialog = EffectDialog(TOOL_SPECS["lowpass"], values={"Hz": 500.0, "order": 5.0})
    qtbot.addWidget(dialog)
    dialog._restore()
    assert dialog.parameters() == {"Hz": 2000.0, "order": 2.0}


def test_clip_choice_defaults_to_limit(qtbot: QtBot) -> None:
    dialog = EffectDialog(TOOL_SPECS["gain"])
    qtbot.addWidget(dialog)
    assert dialog.clip_mode() == "limit"


# --- E9: noise reduction -----------------------------------------------------------------------

def _noisy_file(path: Path) -> None:
    rng = np.random.default_rng(3)
    noise = 0.05 * rng.standard_normal(RATE * 8)
    tone = np.sin(2 * np.pi * 440 * np.arange(RATE * 8) / RATE) * 0.3
    sf.write(path, noise + np.where(np.arange(RATE * 8) >= RATE * 4, tone, 0.0), RATE)


def test_reduce_noise_needs_a_profile(tmp_path: Path) -> None:
    path = tmp_path / "noisy.wav"
    _noisy_file(path)
    project = AudioProject()
    project.open_file(str(path))
    ok, message = project.apply_effect("noise_reduce", {"start": 4.0, "end": 6.0})
    assert not ok and "noise profile" in message.lower()


def test_profile_must_be_long_enough(tmp_path: Path) -> None:
    path = tmp_path / "noisy.wav"
    _noisy_file(path)
    project = AudioProject()
    project.open_file(str(path))
    ok, message = project.capture_noise_profile({"start": 0.0, "end": 0.01})
    assert not ok and "at least" in message


def test_reduce_noise_lowers_noise_only_audio(tmp_path: Path) -> None:
    path = tmp_path / "noisy.wav"
    _noisy_file(path)
    project = AudioProject()
    project.open_file(str(path))
    assert project.capture_noise_profile({"start": 0.0, "end": 3.0})[0]  # noise only
    ok, _ = project.apply_effect("noise_reduce", {"start": 0.0, "end": 3.0, "reduction_db": 12.0})
    assert ok
    out = tmp_path / "clean.wav"
    project.export_file(str(out))
    before, _ = sf.read(path)
    after, _ = sf.read(out)
    assert np.std(after[: 3 * RATE]) < 0.9 * np.std(before[: 3 * RATE])


def test_opening_another_file_clears_the_profile(tmp_path: Path) -> None:
    path = tmp_path / "noisy.wav"
    _noisy_file(path)
    project = AudioProject()
    project.open_file(str(path))
    project.capture_noise_profile({"start": 0.0, "end": 3.0})
    project.open_file(str(path))
    ok, message = project.apply_effect("noise_reduce", {"start": 0.0, "end": 3.0})
    assert not ok and "noise profile" in message.lower()


def test_noise_actions_share_one_remove_hiss_card(qtbot: QtBot, tmp_path: Path) -> None:
    window = MainWindow(settings=QSettings(str(tmp_path / "m.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    from audamix_frontend.sidebar import Card, MenuCard

    card = window.findChild(MenuCard)
    assert card is not None
    assert [action.objectName() for _, action in card.steps] == ["noise_profile", "noise_reduce"]
    on_cards = {c.action.objectName() for c in window.findChildren(Card)}
    assert not on_cards & {"noise_profile", "noise_reduce"}


def test_undo_history_is_capped(tmp_path: Path) -> None:
    from audamix_frontend.real_backend import MAX_UNDO_STEPS

    path = tmp_path / "a.wav"
    sf.write(path, np.full(8000, 0.1), 8000)
    project = AudioProject()
    assert project.open_file(str(path))[0]
    for _ in range(MAX_UNDO_STEPS + 5):
        assert project.apply_effect("gain", {"dB": 1.0})[0]
    undone = 0
    while project.undo():
        undone += 1
    assert undone == MAX_UNDO_STEPS
    assert project.redo() and project.can_undo()


# --- speed, tempo, pitch and cancel ------------------------------------------------------------

def _project_with_label(tmp_path: Path, seconds: float = 4.0):
    path = tmp_path / "tone.wav"
    rate = 8000
    t = np.arange(round(rate * seconds)) / rate
    sf.write(path, 0.5 * np.sin(2 * np.pi * 440 * t), rate)
    project = AudioProject()
    assert project.open_file(str(path))[0]
    project.add_label(3.0, 3.5, "late")
    return project


def test_change_speed_shortens_the_track_and_moves_labels(tmp_path: Path) -> None:
    project = _project_with_label(tmp_path)
    assert project.apply_effect("speed", {"factor": 2.0})[0]
    track = project.snapshot()
    assert track is not None and abs(track.duration - 2.0) < 0.01
    assert (track.labels[0].start, track.labels[0].end) == (1.5, 1.75)
    assert project.undo() and abs(project.snapshot().duration - 4.0) < 0.01  # type: ignore[union-attr]


def test_change_tempo_on_a_selection_moves_only_later_labels(tmp_path: Path) -> None:
    project = _project_with_label(tmp_path)
    ok, _ = project.apply_effect("tempo", {"factor": 2.0, "start": 0.0, "end": 2.0})
    track = project.snapshot()
    assert ok and track is not None and abs(track.duration - 3.0) < 0.01
    assert abs(track.labels[0].start - 2.0) < 1e-6  # 3.0 s moved 1 s earlier


def test_change_pitch_keeps_the_length(tmp_path: Path) -> None:
    project = _project_with_label(tmp_path)
    assert project.apply_effect("pitch", {"semitones": 12.0})[0]
    assert project.snapshot().sample_count == 32000  # type: ignore[union-attr]


def test_cancelled_effect_leaves_the_audio_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project_with_label(tmp_path)
    before = project.snapshot()
    original = effects.apply_effect

    def cancel_while_running(*args, **kwargs):  # type: ignore[no-untyped-def]
        project.cancel_effect()
        return original(*args, **kwargs)

    monkeypatch.setattr(effects, "apply_effect", cancel_while_running)
    assert project.apply_effect("tempo", {"factor": 2.0}) == (False, "Cancelled.")
    assert project.snapshot() == before


def test_chunked_stops_when_cancelled() -> None:
    from audamix.ai import chunking

    chunking.cancel.set()
    try:
        with pytest.raises(chunking.Cancelled):
            chunking.chunked(np.zeros(100), 10, 2, lambda part: part)
    finally:
        chunking.cancel.clear()


def test_labels_export_as_audacity_text(tmp_path: Path) -> None:
    project = _project_with_label(tmp_path)
    assert project.export_labels(str(tmp_path / "notes.txt"))[0]
    assert (tmp_path / "notes.txt").read_text() == "3.000000\t3.500000\tlate\n"
    project.remove_labels(0.0, 4.0)
    assert not project.export_labels(str(tmp_path / "empty.txt"))[0]
    assert not (tmp_path / "empty.txt").exists()


def test_both_normalize_effects_share_one_card(qtbot: QtBot, tmp_path: Path) -> None:
    from audamix_frontend.sidebar import MenuCard

    window = MainWindow(settings=QSettings(str(tmp_path / "n.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    cards = [card for card in window.findChildren(MenuCard)
             if {action for _, action in card.steps} == {window.commands["normalize"],
                                                          window.commands["loudness_normalize"]}]
    assert len(cards) == 1


def test_cancel_stops_a_torch_model_between_layers() -> None:
    torch = pytest.importorskip("torch")
    from audamix.ai import chunking

    ran: list[int] = []

    class Step(torch.nn.Module):  # type: ignore[misc, name-defined]
        def forward(self, x):  # type: ignore[no-untyped-def]
            ran.append(1)
            chunking.cancel.set()  # the user presses Cancel while the first layer runs
            return x

    model = torch.nn.Sequential(Step(), Step(), Step())
    try:
        with pytest.raises(chunking.Cancelled), chunking.interruptible():
            try:
                model(torch.zeros(1))
            except Exception:  # what a model library might do
                pytest.fail("Cancelled was swallowed")
        assert len(ran) == 1
    finally:
        chunking.cancel.clear()
    model(torch.zeros(1))  # the hook is gone again
    chunking.cancel.clear()
