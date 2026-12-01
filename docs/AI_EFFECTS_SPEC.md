# AI Effects Specification

Status: draft, revised 2026-12-01 to match the code after `EFFECTS_IMPROVEMENTS_SPEC.md` was
implemented. Nothing in this document is implemented yet, except where marked **existing**.
Model names and licenses must be verified before implementation (procedure step 0.1). This spec
defines behavior, parameters, and acceptance tests. The order of work is in
[AI_EFFECTS_PHASES.md](AI_EFFECTS_PHASES.md).

## 1. Scope

| ID | Title | Phase | Replaces or extends |
|---|---|---|---|
| `ai_denoise` | AI Denoise (with strength) | 1 | **Existing** `ai_denoise` (DeepFilterNet3); adds `strength` and moves into `SPECS` |
| `ai_dereverb` | AI Dereverb | 1 | Inverse of `echo` |
| `vad_gate` | Speech Gate (VAD) | 1 | Alternative to `noise_gate` for speech |
| `ai_isolate` | AI Source Isolation | 2 | Source-based alternative to `bandpass` |
| `ai_bandwidth` | AI Bandwidth Extension | 3 | Inverse of `lowpass` for muffled audio |
| `ai_declip` | AI Declip | — | **Existing** (VoiceFixer). Behavior unchanged; only moves into the AI submenu and the model cache |

Out of scope: text-to-audio generation (changes length, belongs in Generate), AI EQ matching,
AI loudness/mastering, and any AI version of Gain, Notch, Invert, Reverse, Pan, Phaser, Wahwah,
or Tremolo. These stay classical. The classical Reduce Noise (noise profile) stays as it is; it
is not replaced by `ai_denoise`.

## 2. Cross-cutting requirements

### 2.1 Interface

Every AI effect except `ai_declip` is a function registered in `effects.SPECS` with the
existing signature:

```python
def ai_dereverb(samples: np.ndarray, rate: int, strength: float = 100.0) -> np.ndarray
```

- Input and output: `float64`, shape `(frames,)` or `(frames, channels)`.
- Output shape equals input shape. `effects.apply_effect` already enforces this.
- Output is finite. The function does **not** clip to `[-1, 1]`; clipping is handled by the
  backend (§2.7).
- The input array is not modified.
- The function returns only samples. It cannot return metadata or a status message. Status text
  goes through warnings (§2.6). Metadata flags such as `ai_model` are **not** set for registry
  effects; the model name appears in the status text instead.
- Group name: `effects.AI_GROUP = "AI Restoration"` for every AI effect in `SPECS`.

`ai_declip` keeps its current path in `real_backend.apply_effect`, because it must refuse
audio without clipping (it checks the `declipped` metadata of the `AudioData` it gets back).

### 2.2 Registration and UI

- **`Param` kinds.** `Param` already has `kind` (`"float"`, `"int"`, `"bool"`), `step`,
  `max_nyquist`, and `EffectSpec.note`. Add `kind="choice"` and a field
  `labels: tuple[str, ...] = ()`:
  - `default`, `minimum = 0` and `maximum = len(labels) - 1` are indices; `decimals = 0`.
  - `apply_effect` **rejects** a non-integer value with `ValueError`, the same rule as `int`.
    It does not round.
  - `EffectDialog` (`src/audamix_frontend/dialogs.py`) shows a `QComboBox` with `labels`.
    `parameters()` returns the index as a float. Remembered values (`QSettings`) and "Restore
    defaults" work the same as for other kinds.
- **Menus.** `MainWindow._create_menus` already builds one submenu per `spec.group`, so
  registering effects with `AI_GROUP` creates the "AI Restoration" submenu with no menu code.
- **Moving `ai_denoise` into `SPECS`** requires removing it from three places in
  `src/audamix_frontend/window.py`, or it appears twice:
  - the explicit names in `EFFECT_NAMES` (`*EFFECT_SPECS` already adds it),
  - the action loop in `_create_actions` (the loop over `EFFECT_SPECS` creates the action),
  - the flat `"Effects"` tuple in `_create_menus`.
- **`ai_declip`** stays a hard-coded action, but is added to the "AI Restoration" submenu
  after the group submenus are built, so all AI effects are in one place. The confirmation
  message ("A reconstructed waveform would be an estimate.") stays.
- **Notes.** Dialog notes use `EffectSpec.note` (exists).

### 2.3 Import rules

- `audamix/dsp/effects.py` must import without Torch. Each AI function imports its backend
  inside the function body.
- `audamix/ai/__init__.py` stays empty. `audamix/ai/audio_ai.py` imports Torch at module
  level, so no module that must load without Torch may import it at module level. This covers
  `effects.py` and the new `audamix/ai/model_cache.py`.
- Models are loaded through one cache, `audamix/ai/model_cache.py`, keyed by name, with
  `get(name, loader)`, `put(name, model)` (lets tests install fakes) and `clear()`. It is
  thread-safe, because effects run in a background thread. Today `real_backend.apply_effect` builds a new `AudioAI()`
  on every run, so DeepFilterNet and VoiceFixer are reloaded every time. The cache holds one
  shared `AudioAI` instance (which already keeps its models) plus any other models (Silero,
  HTDemucs, AudioSR). `AudioAI.unload_models()` also calls `model_cache.clear()`.

### 2.4 Selection handling (**existing** mechanism, extended)

`real_backend.apply_effect` already does the selection work for all effects:

- it processes the selection, plus `CONTEXT_SECONDS = 0.5` s **before** it for the effects in
  `CONTEXT_EFFECTS` (classical filters are causal, so they need no context after);
- it crops the context off, then cross-fades 10 ms at each selection edge that is not the
  start or end of the file, with `editing.blend_edges` (dry to processed);
- samples outside the selection are never written.

Decision (former open decision 1): the AI effects use this same mechanism in
`real_backend`. There is no separate `audamix/ai/segments.py`. AI models look ahead, so AI
effects get context on **both** sides:

1. Add the set `AI_CONTEXT_EFFECTS` (all `SPECS` entries with `group == AI_GROUP`).
2. For those, the processed region is `[max(0, start - pad), min(frames, end + pad))`.
3. The crop is `wet[start - first : start - first + (end - start)]` (the current
   `wet[start - first:]` only works when there is no context after the selection).
4. Edge blending stays as is. A selection shorter than the context still works, because the
   padding is clamped to the track.

`ai_declip` also gets both-sided context.

### 2.5 Strength (dry/wet)

`ai_denoise`, `ai_dereverb` and `ai_bandwidth` have `strength`, 0–100 %, step 5:

```
output = (1 - s) * input + s * model_output,   s = strength / 100
```

- `strength = 0` returns the input unchanged (bit-exact) and does not load or run the model.
- `strength = 100` returns the model output.
- The blend happens after the model output is cropped and aligned to the input length.
- `AudioAI.denoise` currently takes `strength` on a 0–1 scale and ignores it (default 0.5).
  The new scale is 0–100. Every caller that passes the old scale must be changed (§3.1).

### 2.6 Errors, status and honesty

- A missing model or dependency raises `RuntimeError` with an installation hint, for example
  "AI Dereverb needs the optional AI packages: pip install -r audamix/requirements-ai.txt".
  The effect never returns the audio unchanged in that case. `real_backend.apply_effect`
  shows the error as `"<name> failed: <reason>"` and the track is not changed.
- Status text from an AI function is sent with
  `warnings.warn(text, effects.EffectNotice)`, where `EffectNotice(UserWarning)` is a new
  class in `effects.py`. `real_backend.apply_effect` already records warnings and appends them
  to the status line. Examples: "Dereverb completed with pretrained <model>; result is an
  estimate", "No band limit detected; nothing changed."
- Results that are estimates (dereverb, isolation, bandwidth extension) say so in that text.

### 2.7 Clipping (**existing** mechanism)

AI functions do not clip. If the result goes above full scale, the backend applies the clip
mode the user chose in the dialog ("Limit peaks", "Lower whole track", or "Cancel"). The
existing `np.clip` in `AudioAI._denoise_deepfilter` is removed. `ai_declip` keeps its clip,
because a declipper's output must stay within full scale by design.

### 2.8 Performance targets

Targets for a 4-core CPU without GPU, used as acceptance guidance, not hard limits:

| Effect | Target |
|---|---|
| `ai_denoise` | ≤ 1× real time |
| `ai_dereverb` | ≤ 2× real time |
| `vad_gate` | ≤ 0.2× real time |
| `ai_isolate` | ≤ 3× real time |
| `ai_bandwidth` | ≤ 2× real time |

The first run of an effect also loads its model; measure that separately. Effects run in the
existing `EffectThread` with the progress bar. If a target is missed, record it in
`VERIFICATION.md` and add "(processing can take a while)" to the dialog note.

## 3. Effect specifications

### 3.1 `ai_denoise` (existing, updated)

- **Purpose:** remove background noise from speech and general recordings.
- **Model:** DeepFilterNet3, via the shared `AudioAI` instance from the cache.
- **Parameters:**

| key | label | default | min | max | decimals | step | suffix |
|---|---|---|---|---|---|---|---|
| `strength` | Strength | 100 | 0 | 100 | 0 | 5 | " %" |

- **Behavior:** run the model on the selection with context (§2.4), then blend (§2.5).
- **Status:** "Denoising completed with pretrained DeepFilterNet3".
- **Changes to existing code:**
  - `AudioAI.denoise(audio, strength=100.0)`: `threshold` is removed, `strength` is used.
  - The module-level `denoise(audio, threshold)` in `audio_ai.py` becomes
    `denoise(audio, strength=100.0)`.
  - `audamix/processor.py`, `denoise_ai(threshold=0.01, strength=0.5)` passes both keywords to
    `AudioAI.denoise`. Remove `threshold` and change the default to `strength=100.0`. Leaving
    0.5 would mean 0.5 %, which is almost no denoising.
  - `audamix/main.py` calls `AudioAI().denoise(audio)` with defaults: no change.

### 3.2 `ai_dereverb` (new)

- **Purpose:** remove room reverberation and echo tails. The AI counterpart of `echo`.
- **Model:** a pretrained speech dereverberation model (candidates: SGMSE+ or a DNS-challenge
  dereverb checkpoint). Final choice after the license check and a listening test (step 0.1).
- **Parameters:** `strength`, as in §3.1.
- **Behavior:** resample to the model rate, run, resample back, restore length and channels,
  blend (§2.5). Tails cut at the selection end are not restored.
- **Note:** "Designed for speech; the result is an estimate."
- **Status:** "Dereverb completed with pretrained <model>; result is an estimate".

### 3.3 `vad_gate` (new)

- **Purpose:** mute non-speech parts (hiss, room tone, breaths between words) using voice
  activity detection instead of a level threshold.
- **Model:** Silero VAD. Input 16 kHz, 512-sample frames (32 ms). Verify the input constraints
  of the chosen release in step 0.1.
- **Parameters:**

| key | label | default | min | max | decimals | step | suffix |
|---|---|---|---|---|---|---|---|
| `threshold` | Speech probability | 0.5 | 0.05 | 0.95 | 2 | 0.05 | |
| `hold_ms` | Hold | 200 | 0 | 2000 | 0 | 10 | " ms" |
| `release_ms` | Release | 150 | 0 | 1000 | 0 | 10 | " ms" |
| `floor_db` | Floor | -60 | -90 | 0 | 0 | 1 | " dB" |

- **Algorithm:**
  1. Mix to mono by the **mean** over channels. (Not the max of absolute values that
     `noise_gate` uses: that is a level envelope, not audio, and a VAD needs audio.)
  2. Resample to 16 kHz.
  3. Get one speech probability per 32 ms frame from `audamix/ai/vad.py`,
     `speech_probability(mono_16k) -> np.ndarray`.
  4. Frame `i` is open when `p[i] >= threshold`.
  5. Extend every open region by `hold_ms` forward and backward:
     `maximum_filter1d(open, size=2 * hold_frames + 1)`, with `hold_frames = ceil(hold_ms / 32)`.
  6. Gain is 1.0 where open and `10 ** (floor_db / 20)` where closed.
  7. Map the gain from the frame grid to the input sample rate (sample-and-hold per frame).
  8. Smooth with a fixed 5 ms attack (as `noise_gate`) when opening and `release_ms` when
     closing. Use two one-pole passes: rising parts with the attack constant, falling parts
     with the release constant.
  9. Apply the gain to every channel (linked).
- **Behavior:** length preserved. No strength parameter (the floor sets the depth).
- **Acceptance (§4):** with the speech clip plus pink noise at −30 dB, noise in pauses drops
  by at least 20 dB and the speech RMS changes by less than 0.5 dB.

### 3.4 `ai_isolate` (new, phase 2)

- **Purpose:** keep one source (vocals, drums, bass, or other) and remove the rest.
- **Model:** HTDemucs (candidate; verify license and weight distribution).
- **Parameters:**

| key | label | default | min | max | kind | labels |
|---|---|---|---|---|---|---|
| `source` | Keep | 0 | 0 | 3 | choice | Vocals, Drums, Bass, Other |

- **Behavior:** separate the selection (with context) into four stems and return the chosen
  one. Mono input is duplicated to stereo for the model and the result is averaged back to
  mono. More than two channels: not supported (the app only opens mono and stereo).
- **Note:** "Separation is an estimate; overlapping sources leave artifacts."
- **Status:** "Isolation (<label>) completed with pretrained <model>; result is an estimate".

### 3.5 `ai_bandwidth` (new, phase 3)

- **Purpose:** rebuild missing high frequencies in muffled or low-sample-rate recordings.
- **Model:** AudioSR (candidate; verify license and supported input rates).
- **Parameters:** `strength`, as in §3.1.
- **Behavior:** detect the cutoff with `audamix/dsp/bandwidth.py`,
  `detect_cutoff(samples, rate) -> float | None` (1 kHz resolution). If it returns `None`
  (no cutoff below Nyquist − 1 kHz), return the input unchanged with the notice "No band limit
  detected; nothing changed." Otherwise run the model and replace only the content above the
  cutoff, with a crossfade band of 1 kHz around the cutoff, then blend (§2.5).
- **Status:** "Bandwidth extension completed with pretrained <model>; result is an estimate".
- **Known limit:** the model generates plausible detail; it does not recover the original
  content. The UI must not describe the result as restored lost information.

## 4. Acceptance tests

Tests go in `tests/test_ai_effects.py`. Tests that need a real model use
`pytest.importorskip` for Torch and the model package, so the suite passes without the AI
packages. Everything else replaces the model with a fake loaded through `model_cache`.

| Test | Applies to | Requirement |
|---|---|---|
| Classical suite without Torch | `tests/test_effects.py` | The loop over `effects.SPECS` skips `AI_GROUP`; the suite passes with no Torch |
| Import without Torch | `effects.py`, `model_cache.py` | Both import and `SPECS` builds with Torch absent |
| Shape and finiteness | all | Mono and stereo output match the input shape; no NaN or Inf |
| Strength zero is identity | `ai_denoise`, `ai_dereverb`, `ai_bandwidth` | Output equals input exactly; the fake loader is never called |
| Strength 100 equals model output | same | Equal to the fake model output within 1e-9 |
| Context on both sides | all AI | The fake model receives `pad` samples before and after the selection (clamped) |
| Selection seams | all AI | No sample jump above 0.05 at the selection edges |
| Outside selection untouched | all AI | Samples outside the selection are bit-identical |
| Missing model raises | all AI | `RuntimeError` with the install hint; the track is unchanged |
| Model cache | all AI | Two runs call the loader once; `unload_models()` makes the next run load again |
| No clipping in the function | all AI | A fake model that outputs 1.5 reaches the backend clip mode (peaks limited by default) |
| Status notice | all AI | The status line contains the effect's notice text |
| Gate envelope | `vad_gate` | With a mocked `speech_probability`: closed frames reach the floor, open frames gain 1.0 |
| Gate hold | `vad_gate` | With a mocked probability: a pause shorter than `hold_ms` is not gated |
| Gate attenuation (real model) | `vad_gate` | On the speech fixture: pauses −20 dB or more, speech RMS change < 0.5 dB |
| Choice validation | `ai_isolate` | Index 4 and 1.5 raise `ValueError`; the dialog shows a combo box and returns the index |
| Isolation stems | `ai_isolate` | Output differs for each `source` value (fake separator with four distinct stems) |
| Cutoff detection | `bandwidth.py` | Low-passed noise at 8 kHz gives 8 ± 1 kHz; full-band noise gives `None` |
| No band limit | `ai_bandwidth` | Full-band input is returned unchanged with the notice |
| Parameter validation | all | Out-of-range values raise `ValueError` through `apply_effect` |

Synthetic signals cannot test a real VAD (it does not detect speech in tones or noise), so
the gate logic is tested with a mocked probability, and the real-model check uses a recorded
speech clip from step 0.3.

Listening checks (manual): one speech clip with room echo (dereverb), one noisy speech clip
(denoise, gate), one muffled recording (bandwidth), one music mix (isolation). Record the
results in `VERIFICATION.md`.

## 5. Documentation updates with the implementation

- `README.md`: the AI Restoration submenu and the optional packages.
- `audamix/requirements-ai.txt`: each new model's package, pinned after verification.
- `OMISSIONS.md`: model licenses, decisions taken during implementation, and models left out.
- `VERIFICATION.md`: acceptance results, real-time factors, and listening checks.
- `docs/ARCHITECTURE.md`: `audamix/ai/model_cache.py`, `audamix/ai/vad.py`,
  `audamix/dsp/bandwidth.py`, and the both-sided context for AI effects in `real_backend`.

## 6. Decisions

Settled:

1. Selection context is applied in `real_backend.apply_effect` (§2.4), not in a separate
   helper or in `effects.apply_effect`.
2. Status text uses `EffectNotice` warnings; registry effects set no metadata (§2.1, §2.6).
3. Clipping is handled by the backend clip mode (§2.7).
4. `strength` is a percentage spin box with step 5 (§2.5).
5. `ai_declip` keeps its own backend path and joins the AI submenu (§2.2).

Still open:

1. Whether `vad_gate` should also run before `ai_denoise` (ignore non-speech). Default: no.
2. Final models for dereverb, isolation and bandwidth extension, after the license review.
