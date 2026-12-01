# AI Effects: Implementation Instructions by Phase

This is the step-by-step companion to [AI_EFFECTS_SPEC.md](AI_EFFECTS_SPEC.md). The spec defines
what each effect does; this file defines the order of work, the files to touch, and how to know a
step is done. Section numbers like "§2.4" refer to the spec.

Work one phase at a time. Do not start a phase until the previous one passes its exit checklist.

## Conventions for every step

- Run the existing tests after each step: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_effects.py tests/test_editing.py tests/test_frontend.py -q`
- Lint and type-check the touched files: `ruff check src tests/test_effects.py tests/test_editing.py` and `mypy --strict src/audamix_frontend`
- Keep `audamix/dsp/effects.py` importable without Torch. Check with `python -c "import audamix.dsp.effects"` in a venv that has no Torch installed.
- Do not commit until the phase exit checklist passes. Commit once per phase, unless told otherwise.
- Record any decision you make that the spec leaves open in `OMISSIONS.md`.

---

## Phase 0: Preparation (one-time, before Phase 1)

Goal: remove blockers and confirm the models you will use.

0.1. **Verify model candidates.** For each candidate in the spec (DeepFilterNet3, a speech dereverb model such as SGMSE+, Silero VAD), record in `OMISSIONS.md`:
   - license,
   - package name and pinned version,
   - input sample rate and frame constraints,
   - whether weights download automatically or must be placed by hand.

   Stop and report to the user if any license does not allow the planned use.

0.2. **Install the optional stack in a separate venv.** Use `audamix/requirements-ai.txt` as the starting point. Confirm that `ai_denoise` runs on a short file before changing any code. This gives you a baseline.

0.3. **Create a benchmark set.** Pick 3 short clips (10–20 s each), created by you or from sources you have rights to:
   - a speech clip with room echo (for dereverb),
   - a noisy speech clip (for denoise and gate),
   - a clip with a pause structure, such as speech with silent gaps (for the gate).

   Store them outside the repo, for example in `tests/fixtures/` if they are small and licensed for the repo, otherwise in a local folder listed in `.gitignore`.

**Exit checklist**
- [ ] Each candidate model is recorded with its license and constraints.
- [ ] `ai_denoise` runs on the baseline clip in the AI venv.
- [ ] Benchmark clips exist and are documented.

---

## Phase 1: Strength control, Dereverb, and VAD Gate

### 1.1 Move `ai_denoise` into the effect registry and add `strength`

Spec: §2.5, §3.1.

1. In `audamix/ai/audio_ai.py`:
   - Change `AudioAI.denoise(self, audio, threshold=..., strength=...)` to `AudioAI.denoise(self, audio, strength: float = 100.0)`.
   - Remove the `del threshold, strength` line.
   - Implement the blend from §2.5: `output = (1 - s) * input + s * model_output`, where `s = strength / 100`. Use the dry signal after the length and channel alignment, not the raw input.
   - At `strength == 0`, return the input samples exactly (do not run the model at all).
   - Update the module-level helper `denoise(audio, threshold)` to match.
2. Update the call sites:
   - `audamix/main.py:37` — no change needed if it calls `denoise(audio)` with defaults; confirm.
   - `audamix/processor.py:318` — check the arguments passed and remove `threshold` if present.
   - `src/audamix_frontend/real_backend.py:177` — keep `ai.denoise(source)`; the strength will come from the effect spec in step 1.1.4.
3. In `audamix/dsp/effects.py`:
   - Add `ai_denoise` to `SPECS` with the parameter from §3.1 and group `"AI Restoration"`.
   - The function imports the AI module lazily inside its body.
   - It delegates to `AudioAI.denoise` and returns the samples. The selection context from §2.4 is added in step 1.4.
4. In `real_backend.py`, remove the `ai_denoise` branch from `apply_effect` (lines ~172–179) so that the generic `effects.SPECS` branch handles it. Keep the `ai_declip` branch unchanged.
5. In `window.py`, `EFFECT_NAMES` already includes `ai_denoise`. Confirm that the menu entry shows a dialog with a Strength field: `apply_effect` builds the dialog from the spec, so no extra code should be needed. If the menu is built from a fixed list, move it under the "AI Restoration" submenu as described in §2.2.

**Tests** (`tests/test_ai_effects.py`, create it):
- `strength=0` returns input exactly (no model load; mock the loader and assert it is not called).
- `strength=100` equals the raw model output within 1e-6.
- Shape and finiteness on mono and stereo.
- Use `pytest.importorskip("df")` for any test that loads the model.

**Done when**: the strength dialog works from the menu, the tests pass, and `real_backend.py` has no `ai_denoise` special case.

### 1.2 AI Dereverb

Spec: §3.2.

1. Pick the model from step 0.1. Put the loader in `audamix/ai/audio_ai.py` as a new method `AudioAI.dereverb(audio, strength)`, following the pattern of `denoise`:
   - resample to the model rate with the existing `_resample` helper,
   - run the model under `torch.inference_mode()`,
   - resample back,
   - restore length and channel layout,
   - clip to `[-1, 1]`.
2. Add a model cache per §2.3. Put it in `audamix/ai/model_cache.py`:
   - a dict keyed by model name, with `get(name, loader)` and `clear()`,
   - `AudioAI.unload_models()` calls `clear()`.
3. Add `ai_dereverb` to `SPECS` in `effects.py` with a `strength` param (default 100). The function imports `audamix.ai.audio_ai` lazily.
4. Metadata: set `dereverbed=True` and `ai_model` as in §3.2. The status message "Dereverb completed with pretrained <model>; result is an estimate" comes from the AI method, and `real_backend` displays it.
5. The dialog note "Designed for speech." goes in the `Param` label or in a spec field. Add a `note: str = ""` field to `EffectSpec` if it does not exist, and render it in the dialog.

**Tests**:
- Strength zero is identity; strength 100 matches the model output.
- Shape and finiteness.
- Loader called once across two calls (cache test).
- Missing package raises `RuntimeError` with the install hint.

**Done when**: the effect runs from the menu on the benchmark speech clip, the tests pass, and listening is recorded in `VERIFICATION.md`.

### 1.3 Speech Gate (VAD)

Spec: §3.3.

This effect is classical in use, so it needs no weights in the repo, only the VAD model.

1. Create `audamix/ai/vad.py`:
   - Load Silero VAD lazily through the model cache.
   - Function `speech_probability(mono_16k: np.ndarray) -> np.ndarray` returns one probability per 32 ms frame.
2. Create the gain envelope in `audamix/dsp/effects.py` as `vad_gate(samples, rate, threshold, hold_ms, release_ms, floor_db)`:
   - mono mix by max over channels, resampled to 16 kHz,
   - probabilities per frame,
   - open mask, `hold_ms` extension both directions (use `maximum_filter1d`, as `noise_gate` does),
   - envelope in linear gain, smoothed with `_smooth` over `release_ms` on closing,
   - map the envelope back to the input rate by interpolation and apply to all channels.
3. Register `vad_gate` in `SPECS` with the four params from §3.3. The VAD import is lazy, so `effects.py` still imports without Torch.

**Tests**:
- Gate attenuation: pink noise at −30 dB added to a speech clip; noise in pauses drops at least 20 dB; speech RMS changes by less than 0.5 dB (§4).
- Hold: a pause shorter than `hold_ms` is not gated.
- Shape, finiteness, length.
- Parameter validation through `apply_effect`.

**Done when**: the attenuation and hold tests pass on synthetic data, and the gate runs on the benchmark noisy clip.

### 1.4 Selection context and seams (applies to all AI effects in Phase 1)

Spec: §2.4.

1. Create `audamix/ai/segments.py` with:
   - `process_with_context(samples, rate, start, end, process, context_ms=500, fade_ms=10)`.
   - It extracts `[start - ctx, end + ctx)` clamped to the track, runs `process`, crops to `[start, end)`, and crossfades `fade_ms` at both seams.
2. Decide where it is called (spec §6.1). Recommended: in `real_backend.apply_effect`, which already knows the region, and pass the full track to the helper. Record the choice in `OMISSIONS.md`.
3. Make the existing `real_backend` region code (lines ~153–158 and ~185–191) use the helper for AI effects only. Classical effects keep their current path.
4. Keep the samples outside the selection bit-identical. The merge code already does this; do not change it.

**Tests**:
- Samples outside the selection are bit-identical.
- Seam jump is no more than 0.05 at each boundary (§4).
- Selection shorter than the context still works.

**Done when**: all AI effects in Phase 1 use the helper, and the tests pass.

### 1.5 UI and documentation

1. In `window.py`, add an "AI Restoration" submenu containing `ai_denoise`, `ai_dereverb`, and `vad_gate`. Keep `ai_declip` in the existing AI menu position unless you decide otherwise in `OMISSIONS.md`.
2. Update `README.md` (Effects section) and `requirements-ai.txt` (new packages, pinned).
3. Update `docs/ARCHITECTURE.md` with the new modules: `ai/model_cache.py`, `ai/vad.py`, `ai/segments.py`.
4. Add the listening results from the benchmark clips to `VERIFICATION.md`.

**Phase 1 exit checklist**
- [ ] `ai_denoise` has a working strength control, and `strength=0` is identity.
- [ ] `ai_dereverb` runs on the speech benchmark clip and its output is recorded in `VERIFICATION.md`.
- [ ] `vad_gate` meets the attenuation and hold tests on synthetic data.
- [ ] Every AI effect uses the selection helper and keeps samples outside the selection bit-identical.
- [ ] Models load once per session.
- [ ] Without Torch installed, the app still starts and the classical effects still run.
- [ ] Ruff and mypy pass; the test suite passes.
- [ ] README, requirements, ARCHITECTURE, OMISSIONS, and VERIFICATION are updated.

---

## Phase 2: AI Source Isolation

Spec: §3.4. Model: HTDemucs (verify license in step 0.1). Training is not needed; use the pretrained model.

### 2.1 Add the `choice` parameter kind

1. In `effects.py`, extend `Param`:
   - add `labels: tuple[str, ...] = ()`,
   - allow `kind="choice"`; the valid range is `[0, len(labels) - 1]` and `decimals=0`.
2. Update `apply_effect` so that choice values are rounded to an integer before the function runs.
3. Update the dialog code in `window.py` (or `dialogs.py`) to render a `QComboBox` when `kind == "choice"`, using `labels`.
4. Tests: a choice param out of range raises `ValueError`; the dialog returns the index.

### 2.2 Source isolation method

1. In `audamix/ai/audio_ai.py`, add `AudioAI.isolate(audio, source: int)`:
   - convert mono to stereo for the model input,
   - resample to the model rate,
   - run the separator, which returns four stems,
   - select the stem by index (0 Vocals, 1 Drums, 2 Bass, 3 Other),
   - mix down to the original channel count,
   - resample back, restore length, clip.
2. Set metadata `isolated_source` and `ai_model` as in §3.4.
3. Register `ai_isolate` in `SPECS` with the `choice` parameter, group `"AI Restoration"`.
4. Add the isolation method to the model cache. HTDemucs is large: load it once, and provide a way to unload it (`unload_models`).

**Tests**:
- Output differs for each `source` value on a test clip.
- Choice index 4 raises `ValueError`.
- Shape, finiteness, and length.
- Missing package raises `RuntimeError` with the install hint.

**Performance check**: measure real-time factor on the CPU. If it exceeds the target in §2.7 (3× real time), record it in `VERIFICATION.md` and tell the user before shipping.

**Phase 2 exit checklist**
- [ ] Choice parameter works in the dialog and in `apply_effect`.
- [ ] `ai_isolate` runs on a benchmark mix and each stem is audibly different.
- [ ] Tests pass; real-time factor is recorded.
- [ ] Docs and requirements updated.

---

## Phase 3: AI Bandwidth Extension

Spec: §3.5. Model: AudioSR (verify license and input rates in step 0.1).

### 3.1 Cutoff detection

1. Create `audamix/dsp/bandwidth.py` with `detect_cutoff(samples, rate) -> float | None`:
   - compute the average spectrum with a 1 kHz resolution (window length set from the rate),
   - find the frequency above which the average level stays below a threshold for several consecutive bins,
   - return the cutoff in Hz, or `None` when no cutoff is found below Nyquist minus 1 kHz.
2. Tests: a low-passed synthetic signal at 8 kHz returns about 8 kHz; a full-band signal returns `None`.

### 3.2 Bandwidth extension method

1. Add `AudioAI.extend_bandwidth(audio, strength)` in `audio_ai.py`:
   - detect the cutoff; if `None`, return the input and the status "No band limit detected; nothing changed.",
   - run the model,
   - replace only content above the cutoff, using a crossfade at the cutoff to avoid a seam,
   - apply the strength blend from §2.5.
2. Register `ai_bandwidth` in `SPECS` with the `strength` param, group `"AI Restoration"`.
3. Metadata: `bandwidth_extended=True` and `ai_model`.
4. Status message from §3.5.

**Tests**:
- Full-band input returns unchanged with the status message.
- Strength zero is identity.
- Shape, finiteness, length.
- Missing package raises `RuntimeError`.

**Phase 3 exit checklist**
- [ ] Cutoff detector tests pass on synthetic signals.
- [ ] `ai_bandwidth` leaves full-band audio unchanged and extends a muffled benchmark clip.
- [ ] Listening result is recorded in `VERIFICATION.md`, and the UI text does not call the result "restoration" of lost content.
- [ ] Docs updated.

---

## Final checks (after all phases)

- [ ] Run the full test suite and the manual smoke test: `QT_QPA_PLATFORM=offscreen python tests/manual_frontend_smoke.py`.
- [ ] Start the app with `requirements-ai.txt` not installed. Classical effects and the AI menu entries should show a clear install message, not crash.
- [ ] Confirm that no model weights, benchmark clips, or personal audio files were added to the repository (`git status`).
- [ ] Update `docs/AI_EFFECTS_SPEC.md` §6 (open decisions) with the choices you made, so the spec matches the code.
