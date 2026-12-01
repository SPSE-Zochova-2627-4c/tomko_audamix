# Audamix – improvements to the current effects

Date: 2026-12-01. Covers the 14 effects in `effects.SPECS` and the built-in Gain, Low-Pass,
High-Pass, Band-Pass and Classical Denoise. AI effects are in `AI_EFFECTS_SPEC.md`.

Based on reading the code. The behaviour was not reproduced by running it, so confirm each
problem with its test before fixing it. Line numbers refer to commit `a634e16`.

## Overview

| ID | Change | Priority |
|----|--------|----------|
| E1 | Decimal point instead of decimal comma | must |
| E2 | Gain and filters use the same dialog as other effects | must (E1 depends on it) |
| E3 | Clipping protection must not create level jumps | must |
| E4 | No clicks at selection edges | should |
| E5 | Frequency limits follow the file's sample rate | should |
| E6 | Integer parameters and sensible arrow steps | should |
| E7 | Echo: report a delay that does nothing | should |
| E8 | Remember values, add "Reset to defaults" | could |
| E9 | Classical Denoise gets parameters | could |

---

## E1 – Decimal point

**Now:** numeric fields show `0,50`. They are `QDoubleSpinBox` widgets that follow the system
locale, and the development machine has `LC_NUMERIC=sk_SK.UTF-8`. Text built with f-strings
(for example Statistics) already uses a point, so the app is inconsistent.

**Required:** every numeric field shows a point on any system locale. Typing or pasting `1,5`
gives 1.5. No thousands separators in input fields.

**Where:**

| Field | Location |
|-------|----------|
| Effect parameters | `src/audamix_frontend/dialogs.py:42` |
| Generate: frequency, duration, amplitude | `dialogs.py:75`, `:79`, `:84` |
| Selection bar: start, end, length | `src/audamix_frontend/widgets.py:497-499` |
| Gain and filter pop-ups | `src/audamix_frontend/window.py:922`, `:929` (removed by E2) |

**How:**

1. Add `src/audamix_frontend/numbers.py`:

```python
from PySide6.QtCore import QLocale
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QWidget


class DecimalSpinBox(QDoubleSpinBox):
    """Always shows a decimal point; also accepts a typed comma."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator
                                | QLocale.NumberOption.RejectGroupSeparator)
        self.setLocale(locale)

    def validate(self, text: str, pos: int):
        return super().validate(text.replace(",", "."), pos)

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(text.replace(",", "."))
```

2. Replace `QDoubleSpinBox(self)` with `DecimalSpinBox(self)` at every location above.
3. Set the locale on the widget, not only in `app.py`. Tests build `MainWindow` and the
   dialogs without calling `app.main()`.
4. Check the return value of the `validate` override in the installed PySide6 version. If the
   typed comma stays visible or is rejected, return `(state, replaced_text, pos)` explicitly.

**Acceptance** (`tests/test_frontend.py`): call `QLocale.setDefault(QLocale("sk_SK"))`, and
restore the old default afterwards. Then:

- for every spec in `effects.SPECS`, no spin box text in `EffectDialog` contains a comma;
- the same holds for `GenerateDialog` and `SelectionBar`;
- typing `1,5` and `1.5` with `QTest.keyClicks` both give `value() == 1.5`.

**Related, optional:** `window.py:355` and `format_statistics` (`dialogs.py:103`) use `:,`, so
a sample count shows as `480,000`. That comma is a thousands separator. To avoid reading it as
a decimal, use `f"{n:,}".replace(",", " ")`.

---

## E2 – One dialog for Gain and the filters

**Now:** `window.py:920-934` uses `QInputDialog.getDouble`. It cannot use `DecimalSpinBox`,
looks different from `EffectDialog`, and the filters expose only one frequency.
`apply_filter` (`signal_processor.py:44`) already supports `q_factor` and `order`, but the UI
never sends them.

**Change:**

1. In `dialogs.py`, let `EffectDialog.__init__` use only `spec.title` and `spec.params`
   (it already does).
2. In a new frontend module or in `window.py`, define dialog-only `EffectSpec` objects:

| Effect | Parameters (key: default, range) |
|--------|----------------------------------|
| Gain | `dB`: 0.0, -60 to 24 |
| Low-Pass, High-Pass | `Hz`: 2000; `order`: 2, 1 to 8 (int) |
| Band-Pass | `Hz`: 2000 (centre); `q`: 1.0, 0.1 to 20; `order`: 2, 1 to 8 (int) |

3. Do not add these to `effects.SPECS`. That would duplicate the menu entries and break the
   "every effect" test.
4. Replace both `getDouble` branches in `window.py` with `EffectDialog`.
5. In `real_backend.py` (`apply_effect`, the filter branch) pass the new values:

```python
output = processor.apply_filter(name, parameters["Hz"],
                                q_factor=parameters.get("q", 1.0),
                                order=int(parameters.get("order", 2)))
```

6. Band-Pass: the passband is `Hz ± Hz/(2q)` and must lie below half the sample rate. With
   q = 1 this fails for a centre above one third of the sample rate. Validate before OK
   (disable the button and show the allowed range).

**Acceptance:** calls without `q` or `order` give the same output as now; order 4 attenuates
more than order 2 one octave beyond the cutoff.

---

## E3 – Clipping protection

**Now:** `SignalProcessor._result` (`signal_processor.py:22`) divides the whole processed
array by its peak when the peak exceeds 1.0. With a selection, only the selection is processed
(`real_backend.py:150`), so only that part is turned down. A bass boost on a loud selection can
make it **quieter** than its surroundings, with a level jump at both edges. The only notice is
a short status bar message.

**Change:**

1. Do not rescale effect output silently. Add `protect: str = "keep"` to `from_samples` and
   `_result`, with the values `keep`, `scale` and `limit`.
2. In `real_backend.apply_effect`, process with `keep` and merge the selection first. If the
   peak of the result exceeds 1.0, return it to the UI as information.
3. In the UI, ask with three choices:
   - **Limit peaks** (default): run `effects.limiter` at -0.1 dBFS on the processed region;
   - **Lower whole track**: apply one gain to the whole track, so there is no jump;
   - **Cancel**: nothing is committed.
4. The effect runs in `EffectThread`, so the question must be asked on the UI thread. Either
   take a `clip_mode` parameter before starting, as a combo box "If the result clips" in
   `EffectDialog`, or return the status and run again. The combo box is simpler.
5. Check export separately: no path may write samples above 1.0 to an integer format.

**Acceptance:** after any `clip_mode`, samples outside the selection keep their relative
levels (unchanged for `limit`, one common gain for `scale`), and the peak is at most 1.0.
Update any existing test that expects the old automatic scaling.

---

## E4 – Selection edges

**Now:** a selection is cut out, processed alone and pasted back
(`real_backend.py:150-190`). IIR filters start from zero state at the first selected sample,
and gain, distortion or invert switch on instantly. This can cause clicks.

**Change:** after processing, cross-fade between the dry and processed audio over 10 ms
**inside** each selection edge. Add to `audamix/dsp/editing.py`:

```python
def blend_edges(dry, wet, sample_rate, milliseconds=10.0, fade_in=True, fade_out=True):
    n = min(round(sample_rate * milliseconds / 1000), len(dry) // 2)
    out = wet.copy()
    if n:
        ramp = np.linspace(0.0, 1.0, n).reshape((n,) + (1,) * (dry.ndim - 1))
        if fade_in:
            out[:n] = dry[:n] + (wet[:n] - dry[:n]) * ramp
        if fade_out:
            out[-n:] = wet[-n:] + (dry[-n:] - wet[-n:]) * ramp
    return out
```

Call it before the merge. Fade only edges that are not the start or end of the file. Skip
`reverse`: it moves samples, so a dry/wet blend would mix different moments. Skip `invert`
too, because the blend passes through silence.

For filters and EQ, also give the filter context: process from 500 ms before the selection
and keep only the selected part. This is the same context helper planned in
`AI_EFFECTS_PHASES.md`, so write it once.

**Acceptance:** a 440 Hz tone with a low-pass or +12 dB gain on a middle selection has no
sample-to-sample step at the edges larger than the largest step inside the processed tone.
Samples outside the selection stay identical.

---

## E5 – Frequency limits

**Now:** Parametric EQ and Notch allow 20 to 20000 Hz for every file (`effects.py:287`,
`:292`). At 16 kHz, values of 8000 Hz or more are accepted by the dialog and fail only after
OK, in `_check_frequency` (`effects.py:46`).

**Change:** add `max_nyquist: bool = False` to `Param` and set it on those two parameters.
Give `EffectDialog.__init__` an optional `sample_rate`. When both are present, use
`min(param.maximum, sample_rate / 2 - 1)` as the maximum and clamp the default. Pass the rate
in `window.py:936` from `self.project.snapshot()`. Keep the backend check.

**Acceptance:** at 16 kHz the maximum is 7999 Hz; at 48 kHz it stays 20000 Hz.

---

## E6 – Integer parameters and arrow steps

**Now:** Phaser `stages` is a float with 0 decimals (`effects.py:300`), and `phaser()`
truncates it, so a direct call with 4.9 uses 4 stages. The arrow step is
`10 ** -decimals` (`dialogs.py`, `EffectDialog`), so Q moves by 0.01 and Delay by 0.01 s,
while frequency moves by 1 Hz.

**Change:**

1. Add `step: float | None = None` to `Param` and the kind `"int"`.
2. In `apply_effect` (`effects.py:323`), reject non-integer values for `int`.
3. In `EffectDialog`, use `param.step` when set, otherwise keep the current rule.

| Parameters | Step |
|------------|------|
| dB values | 0.5 |
| EQ and notch frequency | 10 Hz |
| Q, resonance | 0.1 |
| Delay, decay, depth, mix | 0.05 |
| LFO rate | 0.1 Hz |
| Attack, release | 5 ms |
| Stages, order | 1 |

A step changes only the arrows and mouse wheel. Typed values keep full precision.

---

## E7 – Echo

**Now:** the effect keeps the length. If the delay is at least as long as the processed audio,
the loop in `echo()` (`effects.py:171`) never runs. The audio is unchanged, but the status
says the effect was applied. Tails are also cut at the selection end.

**Change:** in `real_backend.apply_effect`, if the delay is at least the region length, return
`False` with "Delay is longer than the selection; nothing to echo." Add the note "Echo tails
are cut at the end of the selection." to the dialog. Letting the tail continue past the
selection is a separate decision, not part of this change.

---

## E8 – Remember values and reset

Store the last accepted values with the existing `QSettings` object, using keys
`effects/<name>/<param>`. Read them with `type=float`, so the stored text does not depend on
the locale. Clamp them to the current range. Add a "Reset to defaults" button to
`EffectDialog` using `QDialogButtonBox.StandardButton.RestoreDefaults`.

---

## E9 – Classical Denoise

**Now:** the UI always runs `classical_denoise()` without a noise estimate
(`signal_processor.py:76`): a 7-sample median filter, three times. It has no controls and
also removes high-frequency detail. The STFT branch cannot be reached from the UI, and it
requires a noise estimate with the same shape as the audio.

**Change:** add "Get noise profile" (store the selected noise-only audio) and then
"Reduce noise" with a reduction amount in dB. The STFT branch must accept a noise clip of any
length with the same channel count, because it only uses the median spectrum. Clear the
profile when another file is opened or the sample rate differs. Keep the median filter,
renamed to "Median filter (clicks and crackle)".

---

## Order of work

1. E2 and E1
2. E3
3. E4
4. E5, E6, E7
5. E8, E9

After each step:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_effects.py tests/test_editing.py tests/test_frontend.py -q
```

Then check by ear and in the running app under the Slovak locale.

## Decisions for you

1. **E3:** should "Limit peaks" be the default? It changes the sound slightly. "Lower whole
   track" is transparent but changes the overall loudness.
2. **E1:** should the thousands separator in sample counts change too?
3. **E9:** is the noise profile worth it, given that AI Denoise exists?
