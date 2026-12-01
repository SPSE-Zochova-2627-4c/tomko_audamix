# AI Effects: Implementation Procedure

Companion to [AI_EFFECTS_SPEC.md](AI_EFFECTS_SPEC.md). The spec says *what* each effect does;
this file says *in which order*, *in which files*, and *how to check each step*. "§2.4" means
section 2.4 of the spec. Revised 2026-12-01 against the working tree after
`EFFECTS_IMPROVEMENTS_SPEC.md` was implemented. Functions are named instead of line numbers,
because line numbers drift.

Overview:

| Phase | Content | Needs Torch? |
|---|---|---|
| 0 | Licenses, AI environment, benchmark clips | yes (separate venv) |
| 1A | Shared groundwork: AI group, notices, model cache, two-sided context | no |
| 1B | `ai_denoise` into the registry, with strength | tests: no; listening: yes |
| 1C | `ai_dereverb` | tests: no; listening: yes |
| 1D | `vad_gate` | envelope tests: no; real check: yes |
| 1E | Menu, `ai_declip` in the submenu, documentation | no |
| 2 | `choice` parameter and `ai_isolate` | tests: no; listening: yes |
| 3 | Cutoff detection and `ai_bandwidth` | tests: no; listening: yes |

Work one phase at a time. Do not start a phase before the previous exit checklist passes.

## Conventions for every step

- **Two environments.**
  - `.venv` (exists, **no Torch**): the normal test run. This proves the app still works
    without the AI packages.
  - `.venv-ai` (created in step 0.2): runs the real models for listening checks and the
    tests that use `pytest.importorskip`.
- **Tests after each step** (no Torch):

  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/ -q
  ```

  Use `.venv/bin/python`, not plain `python`: the system Python has no `soundfile`.
- **Tests with the models** (after phase 0):

  ```bash
  QT_QPA_PLATFORM=offscreen .venv-ai/bin/python -m pytest tests/test_ai_effects.py -q
  ```

- **Lint and types:** `.venv/bin/python -m ruff check src audamix tests` and
  `.venv/bin/python -m mypy --strict src/audamix_frontend`.
- **Torch-free import check:**
  `.venv/bin/python -c "import audamix.dsp.effects, audamix.ai.model_cache"`.
- Record every decision the spec leaves open in `OMISSIONS.md`.
- Commit once per phase, after its exit checklist passes, unless told otherwise.
- Never add model weights, benchmark audio or personal audio files to the repository.

---

## Phase 0: Preparation

### 0.1 Verify the model candidates

For DeepFilterNet3, the dereverb candidate (SGMSE+ or a DNS-challenge checkpoint), Silero VAD,
HTDemucs and AudioSR, record in `OMISSIONS.md`:

- license of the code **and** of the weights (they can differ),
- package name and the version you will pin,
- input sample rate, channel count and frame or length constraints,
- whether the weights download automatically (and to where) or must be placed by hand,
- approximate download size and memory use.

Stop and report to the user if a license does not allow the planned use. A model for phase 2
or 3 can be checked later, but before that phase starts.

### 0.2 Create the AI environment

```bash
python -m venv .venv-ai
.venv-ai/bin/pip install -r audamix/requirements-ai.txt pytest pytest-qt
```

- Add `.venv-ai/` to `.gitignore` (only `.venv/` and `.venv-frontend/` are listed now).
- Baseline: run the existing AI denoise on a short file before changing any code, and keep
  the output for comparison:

  ```bash
  .venv-ai/bin/python -m audamix.main process <clip.wav> --denoise --output ~/audamix-benchmarks/baseline_denoise.wav
  ```

  (The options are defined in `audamix/main.py`; check with `--help` if they have changed.)

### 0.3 Benchmark clips

Prepare clips of 10–20 s each, recorded by you or from sources you have rights to:

1. speech with room echo (dereverb),
2. noisy speech (denoise, gate),
3. speech with clear silent gaps (gate hold),
4. a music mix with vocals, drums and bass (isolation, phase 2),
5. a muffled or 8–16 kHz recording (bandwidth, phase 3).

Keep them outside the repository, for example in `~/audamix-benchmarks/`. Tests that use them
read the folder from the environment variable `AUDAMIX_AI_FIXTURES` and skip when it is not
set. Describe the clips (content and length, not the files) in `VERIFICATION.md`.

**Exit checklist**
- [ ] Every phase-1 model is recorded with its license and constraints.
- [ ] `.venv-ai` exists, is git-ignored, and the baseline denoise runs.
- [ ] Benchmark clips exist outside the repo; `AUDAMIX_AI_FIXTURES` points to them.

---

## Phase 1A: Shared groundwork

Everything in 1A works and is tested without Torch. Each AI effect after this only adds its
model call.

### 1A.1 AI group, notices and the classical test loop

In `audamix/dsp/effects.py`, next to `Param` and `EffectSpec`:

```python
AI_GROUP = "AI Restoration"


class EffectNotice(UserWarning):
    """Status text from an effect; the frontend appends it to the status line."""


def is_ai_effect(name: str) -> bool:
    spec = SPECS.get(name)
    return spec is not None and spec.group == AI_GROUP
```

`is_ai_effect` reads `SPECS` at call time (not a frozen set built at import), so tests can
register fake AI effects.

In `tests/test_effects.py`, `test_every_effect_keeps_shape_and_is_finite_on_mono_and_stereo`
loops over every name in `effects.SPECS`. Skip the AI group, because those effects need
Torch and are tested in `tests/test_ai_effects.py`:

```python
for name, spec in effects.SPECS.items():
    if spec.group == effects.AI_GROUP:
        continue
```

`real_backend.apply_effect` already turns recorded warnings into status text, so an
`EffectNotice` needs no frontend change. Check that the message is shown once, without the
warning category name.

### 1A.2 Model cache

Create `audamix/ai/model_cache.py` (must not import Torch or `audio_ai`):

```python
"""One loaded instance per model name, shared by every effect run."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

_models: dict[str, Any] = {}
_lock = threading.Lock()


def get(name: str, loader: Callable[[], Any]) -> Any:
    """Return the cached model, loading it with ``loader`` the first time."""
    with _lock:
        if name not in _models:
            _models[name] = loader()
        return _models[name]


def put(name: str, model: Any) -> None:
    """Insert a model directly (used by tests to install fakes)."""
    with _lock:
        _models[name] = model


def clear() -> None:
    with _lock:
        _models.clear()
```

The lock matters: effects run in `EffectThread`, a background thread. A loader that raises
leaves nothing in the cache, so the next run tries again.

### 1A.3 Shared `AudioAI` and the lazy loader

1. In `audamix/ai/audio_ai.py`:
   - `AudioAI.unload_models()` also calls `model_cache.clear()`.
   - Add a module function:

     ```python
     def shared() -> "AudioAI":
         from . import model_cache
         return model_cache.get("audio_ai", AudioAI)
     ```

2. In `audamix/dsp/effects.py`, one lazy loader that turns a missing install into the spec's
   error (§2.6):

   ```python
   AI_INSTALL_HINT = "pip install -r audamix/requirements-ai.txt"


   def _audio_ai(title: str) -> Any:
       from audamix.ai import model_cache

       def load() -> Any:
           try:
               from audamix.ai.audio_ai import AudioAI
           except ImportError as exc:
               raise RuntimeError(f"{title} needs the optional AI packages: {AI_INSTALL_HINT}") from exc
           return AudioAI()

       return model_cache.get("audio_ai", load)
   ```

   Tests install a fake with `model_cache.put("audio_ai", FakeAI())`.
3. In `src/audamix_frontend/real_backend.py`, the `ai_declip` branch builds `AudioAI()` on each
   run. Replace it with `audio_ai.shared()`. In `audamix/processor.py`, `_create_audio_ai()`
   returns `shared()` too.
4. Add the shared blend helper for §2.5 to `effects.py`:

   ```python
   def _blend(dry: np.ndarray, wet: np.ndarray, strength: float) -> np.ndarray:
       s = strength / 100.0
       return np.asarray(wet, dtype=np.float64) if s >= 1.0 else (1.0 - s) * dry + s * wet
   ```

### 1A.4 Context on both sides for AI effects

In `real_backend.apply_effect`:

1. Replace the single `pad` with a `before` and an `after` pad:

   ```python
   both_sides = region is not None and (effects.is_ai_effect(name) or name == "ai_declip")
   before = round(CONTEXT_SECONDS * rate) if region is not None and (
       name in CONTEXT_EFFECTS or both_sides) else 0
   after = round(CONTEXT_SECONDS * rate) if both_sides else 0
   first, last = max(0, start - before), min(frames, end + after)
   source = self._with_samples(audio.samples[first:last])
   ```

2. Change the crop. The current `wet[start - first:]` keeps everything to the end, which would
   include the context after the selection:

   ```python
   wet = wet[start - first : start - first + (end - start)]
   ```

   The existing length check (`wet.shape[0] != end - start`) then still protects against
   models that return the wrong length.
3. Leave `blend_edges`, the merge and the clip handling as they are.

### 1A.5 Tests for the groundwork

Create `tests/test_ai_effects.py`. It uses a fake AI effect registered in the test, so no model
is needed:

```python
@pytest.fixture
def fake_ai(monkeypatch):
    calls = []
    def func(samples, rate, strength=100.0):
        calls.append(samples.shape[0])
        return samples * 0.5
    spec = effects.EffectSpec("Fake AI", effects.AI_GROUP,
                              (effects.Param("strength", "Strength", 100, 0, 100, 0, " %"),), func)
    monkeypatch.setitem(effects.SPECS, "fake_ai", spec)
    return calls
```

Tests:
- Selection 2–3 s in a 10 s file at 8 kHz: the fake receives `1 s + 2 × 0.5 s` = 16000 samples.
  A selection 0.2–1 s receives `0.2 s + 0.8 s + 0.5 s` (clamped at the start).
- Samples outside the selection are bit-identical; the middle of the selection is halved.
- No sample jump above 0.05 at the selection edges.
- A fake that returns `samples * 3` on a loud file ends up limited (the default clip mode).
- A fake that calls `warnings.warn("Fake done", effects.EffectNotice)` shows "Fake done" in the
  returned status message.
- `model_cache`: `get` calls the loader once over two calls; after `clear()` it loads again; a
  loader that raises leaves the cache empty.
- `python -c "import audamix.dsp.effects, audamix.ai.model_cache"` works in `.venv`
  (run it from the test with `subprocess` and `sys.executable`, and assert `"torch" not in
  sys.modules` inside the child).

**Done when:** all tests pass in `.venv`, and the classical effects behave exactly as before
(their tests are unchanged except for the skip in 1A.1).

---

## Phase 1B: `ai_denoise` with strength

Spec §3.1.

1. **`audamix/ai/audio_ai.py`**
   - Split the model call out of `denoise`:

     ```python
     def denoise_samples(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
         """DeepFilterNet3 output, same shape as ``samples``, not clipped."""
     ```

     This is `_denoise_deepfilter` without the final `np.clip` (§2.7). Return `float64`.
   - `denoise(self, audio, strength: float = 100.0)`: remove `threshold` and the
     `del threshold, strength`. At `strength == 0` return a copy of the input without loading
     the model; otherwise blend `denoise_samples` with the input. Keep the metadata it sets
     today, because the CLI uses this method.
   - Module function: `denoise(audio, strength=100.0)`.
2. **`audamix/processor.py`**, `denoise_ai`: remove `threshold`, set the default
   `strength=100.0`, and pass only `strength`. Search for other callers:
   `grep -rn "denoise(" audamix src tests`.
3. **`audamix/dsp/effects.py`**: add the registry function and spec.

   ```python
   def ai_denoise(samples: np.ndarray, rate: int, strength: float = 100.0) -> np.ndarray:
       dry = np.asarray(samples, dtype=np.float64)
       if strength <= 0:
           return dry.copy()
       wet = _audio_ai("AI Denoise").denoise_samples(dry, rate)
       warnings.warn("Denoising completed with pretrained DeepFilterNet3", EffectNotice)
       return _blend(dry, wet, strength)
   ```

   ```python
   "ai_denoise": EffectSpec("AI Denoise", AI_GROUP, (
       Param("strength", "Strength", 100.0, 0.0, 100.0, 0, " %", step=5.0),
   ), ai_denoise, note="Runs a pretrained model on this computer; the first run loads it."),
   ```

4. **`src/audamix_frontend/real_backend.py`**: the `elif name in {"ai_denoise", "ai_declip"}`
   branch becomes `elif name == "ai_declip"`. The `ai_denoise` request now reaches the
   `elif name in effects.SPECS` branch. Order matters: the `SPECS` branch must come before any
   AI special case.
5. **`src/audamix_frontend/window.py`**: remove `"ai_denoise"` from
   - the explicit part of `EFFECT_NAMES` (`*EFFECT_SPECS` adds it),
   - the `(name, label)` loop in `_create_actions`,
   - the flat `"Effects"` tuple in `_create_menus`.

   Otherwise `_action` would create a second action with the same object name.

**Tests** (fake `AudioAI` with a `denoise_samples` that returns `samples * 0.1`, installed with
`model_cache.put`):
- `strength=0`: output equals input exactly; the fake is never called.
- `strength=100`: output equals the fake output within 1e-9. `strength=50` is the average.
- Mono and stereo shapes, finiteness.
- Without the fake and without Torch: `RuntimeError` containing `requirements-ai.txt`, and
  `AudioProject.apply_effect("ai_denoise", ...)` returns `False` with "ai_denoise failed:".
- Menu: exactly one `ai_denoise` action, located in the "AI Restoration" submenu.
- With `.venv-ai` and `pytest.importorskip("df")`: real model on a 1 s noise clip keeps the
  shape and lowers the RMS.

**Done when:** tests pass in both environments, the Strength dialog works from the menu, and
the denoised benchmark clip at strength 100 sounds the same as the phase-0 baseline.

---

## Phase 1C: `ai_dereverb`

Spec §3.2.

1. **`audamix/ai/audio_ai.py`**: add `dereverb_samples(samples, sample_rate)` following
   `denoise_samples`:
   - `_channels_first`, `_resample` to the model rate, run under `torch.inference_mode()`,
     resample back, trim or pad to the original length, `_restore_shape`;
   - load the model lazily in `_load_dereverb()`, store the error like `_load_deepfilter`
     does, and include the install hint in the `RuntimeError`;
   - reset its fields in `unload_models()`.
2. **`effects.py`**: `ai_dereverb(samples, rate, strength=100.0)`, same shape as `ai_denoise`.
   Notice: "Dereverb completed with pretrained <model>; result is an estimate". Spec entry with
   `note="Designed for speech; the result is an estimate."`.
3. **`audamix/requirements-ai.txt`**: add the package, pinned to the version from step 0.1.

**Tests:** the same set as 1B with a fake `dereverb_samples`, plus a real-model test under
`importorskip` that checks shape and length on 2 s of audio.

**Done when:** tests pass; the benchmark echo clip is processed from the menu; the listening
result and the real-time factor (measured with a stopwatch or `time.perf_counter` around
`apply_effect`, second run, so the load time is not included) are in `VERIFICATION.md`.

---

## Phase 1D: `vad_gate`

Spec §3.3. Split the effect into a model part and a pure envelope part, so the logic can be
tested without the model.

1. **`audamix/ai/vad.py`** (imports Torch only inside functions):

   ```python
   FRAME = 512          # samples at 16 kHz = 32 ms
   VAD_RATE = 16000

   def speech_probability(mono_16k: np.ndarray) -> np.ndarray:
       """One speech probability (0..1) per 512-sample frame."""
   ```

   Load Silero through `model_cache.get("silero_vad", loader)`. Reset the model state between
   calls if the chosen release keeps state.
2. **`effects.py`**, the pure envelope:

   ```python
   def _gate_envelope(probability, frames, rate, threshold, hold_ms, release_ms, floor_db):
       open_ = probability >= threshold
       hold = math.ceil(hold_ms / 32)
       if hold:
           open_ = maximum_filter1d(open_.astype(np.float64), size=2 * hold + 1) > 0
       target_frames = np.where(open_, 1.0, _db(floor_db))
       # sample-and-hold from the 32 ms grid to the audio rate
       index = np.minimum((np.arange(frames) * VAD_RATE / rate / FRAME).astype(int),
                          len(target_frames) - 1)
       target = target_frames[index]
       fast = _smooth(target, rate, 5.0)           # attack
       slow = _smooth(target, rate, release_ms)    # release
       return np.maximum(fast, slow)
   ```

   `np.maximum(fast, slow)` follows the fast curve when the gate opens and the slow curve when
   it closes, with no per-sample Python loop. Define `VAD_RATE` and `FRAME` in `effects.py`
   too (or import them lazily), so `effects.py` does not import `vad.py` at module level if
   `vad.py` imports Torch at the top.
3. **`effects.py`**, the effect:

   ```python
   def vad_gate(samples, rate, threshold=0.5, hold_ms=200.0, release_ms=150.0, floor_db=-60.0):
       data, restore = _as2d(samples)
       mono = data.mean(axis=1)                     # mean, not max-abs (§3.3)
       from math import gcd
       g = gcd(rate, VAD_RATE)
       mono_16k = signal.resample_poly(mono, VAD_RATE // g, rate // g)
       from audamix.ai.vad import speech_probability
       probability = speech_probability(mono_16k)   # raises RuntimeError with the hint
       gain = _gate_envelope(probability, data.shape[0], rate, threshold, hold_ms, release_ms, floor_db)
       return restore(data * gain[:, None])
   ```

   Register it with the four parameters from §3.3, group `AI_GROUP`, and
   `note="Mutes everything the model does not recognise as speech."`.

**Tests:**
- `_gate_envelope` with a hand-made probability (open, closed, open): the closed middle reaches
  the floor within `release_ms`, the open parts are 1.0, and the gate opens within 5 ms.
- Hold: a closed run shorter than `hold_ms` stays open.
- `vad_gate` with `speech_probability` monkeypatched to a fixed pattern: shape, finiteness,
  and the same gain on both channels.
- Real model (`importorskip` and `AUDAMIX_AI_FIXTURES`): speech fixture plus pink noise at
  −30 dB; pauses drop by at least 20 dB, and speech RMS changes by less than 0.5 dB.

**Done when:** the envelope tests pass without Torch, and the real check passes in `.venv-ai`.

---

## Phase 1E: Menu and documentation

1. **`window.py`**, `_create_menus`: after the group submenus are created in the `"Effects"`
   branch, add `ai_declip` to the "AI Restoration" submenu, and remove `"ai_declip"` from the
   flat `"Effects"` tuple. The `QMessageBox` warning in `_effect` stays.
2. **`tests/test_frontend.py`**, `test_new_effects_are_menu_items_gated_on_a_loaded_track`:
   `in_menu == set(effects.SPECS)` will now also see `ai_declip`. Compare with
   `set(effects.SPECS) | {"ai_declip"}`.
3. **Docs:** `README.md` (AI Restoration submenu, `.venv-ai`, the optional packages),
   `docs/ARCHITECTURE.md` (`model_cache.py`, `vad.py`, two-sided context in `real_backend`),
   `OMISSIONS.md` (decisions), `VERIFICATION.md` (results and real-time factors).

**Phase 1 exit checklist**
- [ ] `ai_denoise` strength works from the menu; `strength=0` is identity without a model load.
- [ ] `ai_dereverb` runs on the echo clip; listening result recorded.
- [ ] `vad_gate` passes the envelope tests (no Torch) and the real check (`.venv-ai`).
- [ ] All AI effects get context on both sides; samples outside the selection are bit-identical.
- [ ] Each model loads once per session; `unload_models()` releases it.
- [ ] In `.venv` (no Torch) the app starts, classical effects run, and AI effects show the
      install hint instead of crashing.
- [ ] Ruff and mypy pass; the full suite passes in `.venv`; `test_ai_effects.py` passes in `.venv-ai`.
- [ ] README, requirements, ARCHITECTURE, OMISSIONS and VERIFICATION are updated.

---

## Phase 2: `choice` parameter and `ai_isolate`

Spec §2.2, §3.4. Check the HTDemucs license (step 0.1) before starting.

### 2.1 The `choice` kind

1. **`effects.py`**, `Param`: add `labels: tuple[str, ...] = ()`. In `apply_effect`, treat
   `"choice"` like `"int"` (reject non-integers), and also check `0 <= value < len(labels)`.
   Add a check that runs once per spec at import, or a test, that every choice parameter has
   `minimum == 0` and `maximum == len(labels) - 1`.
2. **`dialogs.py`**, `EffectDialog.__init__`: for `kind == "choice"`, create a `QComboBox`,
   add the labels, and select the index from `values` or the default (clamped to the range).
   Connect `currentIndexChanged` to `_refresh`. In `parameters()`, return
   `float(widget.currentIndex())`; in `_restore()`, set the default index. Widen the
   `self._widgets` type to include `QComboBox`.
3. **Remembered values** need no change; the index is stored as a number.

**Tests:** `apply_effect` rejects 4 and 1.5 for a four-label choice; the dialog shows a combo
box, returns the index, restores the default, and accepts a remembered index;
`test_effect_dialog_defaults_match_the_spec` still passes.

### 2.2 Source isolation

1. **`audio_ai.py`**: `isolate_samples(samples, sample_rate, source: int)`:
   - duplicate mono to two channels (the model expects stereo); stereo stays as is,
   - resample to the model rate, run the separator, take stem `source` (0 vocals, 1 drums,
     2 bass, 3 other; map these to the model's own stem order explicitly, never by position),
   - resample back, restore length, average to mono if the input was mono.

   Load HTDemucs through `model_cache.get("htdemucs", loader)`; it is large, so it must load
   once only.
2. **`effects.py`**: `ai_isolate(samples, rate, source=0.0)` calls it with `int(source)`. The
   notice is "Isolation (<label>) completed with pretrained <model>; result is an estimate".
   Register it with the `choice` parameter, group `AI_GROUP`, and the note from §3.4.
3. **`audamix/requirements-ai.txt`**: add the package, pinned.

**Tests:** a fake separator returning four different stems: the output differs for each
`source`; mono in gives mono out; the shape and length are kept; without Torch, the
`RuntimeError` contains the hint. Real model under `importorskip`: 3 s of the music fixture,
shape and length only.

**Performance:** measure the real-time factor on the benchmark mix. If it is above 3×, record
it in `VERIFICATION.md`, add "(processing can take a while)" to the note, and tell the user
before the phase is closed.

**Phase 2 exit checklist**
- [ ] The choice parameter works in the dialog, in `apply_effect` and with remembered values.
- [ ] `ai_isolate` runs on the benchmark mix; each stem sounds different (listening recorded).
- [ ] Tests pass in both environments; the real-time factor is recorded.
- [ ] Docs and requirements updated.

---

## Phase 3: Cutoff detection and `ai_bandwidth`

Spec §3.5. Check the AudioSR license and input rates (step 0.1) before starting.

### 3.1 `audamix/dsp/bandwidth.py`

`detect_cutoff(samples, rate) -> float | None`, NumPy and SciPy only:

1. Mix to mono (mean). Compute a Welch spectrum with
   `nperseg = next power of two >= rate / 1000` (about 1 kHz bins).
2. Convert to dB relative to the median level of the band 200 Hz–2 kHz.
3. Find the lowest frequency above which every bin up to Nyquist is more than 50 dB below that
   reference. If several bins in a row are needed to avoid noise, use at least 3 bins.
4. Return that frequency, or `None` if it is above `rate / 2 - 1000`.

Tests: white noise low-passed at 8 kHz (`signal.butter(8, 8000, fs=44100)`) gives 8 ± 1 kHz;
full-band white noise gives `None`; silence gives `None`.

### 3.2 Bandwidth extension

1. **`audio_ai.py`**: `extend_bandwidth_samples(samples, sample_rate)` runs AudioSR and returns
   the model output at the original rate and length.
2. **`effects.py`**: `ai_bandwidth(samples, rate, strength=100.0)`:
   - `strength <= 0`: return a copy;
   - `cutoff = detect_cutoff(...)`; if `None`, warn "No band limit detected; nothing changed."
     with `EffectNotice` and return a copy, without loading the model;
   - otherwise run the model, then combine in the frequency domain (STFT): below
     `cutoff - 500 Hz` keep the input, above `cutoff + 500 Hz` take the model, and cross-fade
     linearly between;
   - blend with `strength`, warn the status text from §3.5.
3. Register it with `strength`, group `AI_GROUP`, and
   `note="Generates plausible high frequencies; it does not recover the original recording."`.

**Tests:** full-band input is returned unchanged with the notice, and the fake model is never
called; `strength=0` is identity; a fake model that adds a 12 kHz tone changes only content
above the cutoff (8 kHz low-passed input); shape and length are kept; without Torch the hint
is raised.

**Phase 3 exit checklist**
- [ ] Cutoff detection tests pass.
- [ ] `ai_bandwidth` leaves full-band audio unchanged and extends the muffled benchmark clip.
- [ ] The listening result is recorded; no UI text calls the result a recovery of lost content.
- [ ] Docs and requirements updated.

---

## Final checks (after all phases)

- [ ] Full suite in `.venv` and `test_ai_effects.py` in `.venv-ai` pass.
- [ ] Manual smoke test: `QT_QPA_PLATFORM=offscreen .venv/bin/python tests/manual_frontend_smoke.py`.
- [ ] Start the app in `.venv` (no AI packages): classical effects work; each AI menu entry
      shows the install hint in the "Effect failed" box and leaves the track unchanged.
- [ ] Start the app in `.venv-ai`: each AI effect runs once from the menu on a selection, and
      Undo restores the audio.
- [ ] `git status` shows no model weights, benchmark clips or personal audio.
- [ ] Update §6 of `AI_EFFECTS_SPEC.md` with the decisions taken, so the spec matches the code.
