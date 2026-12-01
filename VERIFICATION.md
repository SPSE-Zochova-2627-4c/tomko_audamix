# Overenie

Aktuálne GUI sa spúšťa priamo príkazom `python audamix.py` a používa skutočné audio adaptéry. `ProjectModel` a `Transport` zostávajú protokolmi; demo implementácie zostali pre izolované použitie.

Overené lokálne na Linuxe s Python 3.14, PySide6 6.12, NumPy 2.5.4, SciPy 1.18.1 a SoundFile 0.14:

- `QT_QPA_PLATFORM=offscreen timeout 2s .venv/bin/python audamix.py`: okno sa inicializovalo bez chýb a bez runtime výpisu; proces skončil iba kvôli testovaciemu timeoutu.
- `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_frontend.py tests/test_editing.py -q`: tests/test_effects.py 12 testov (každý efekt overený na známych signáloch) a spolu 55 testov, vrátane načítania WAV, efektov na výbere, strihu, schránky, undo/redo, labelov, spektrogramu, loopu, metra, exportu WAV a MP3, zoomu a nastavení.
- `.venv/bin/python -m unittest discover -s tests -p test_audio_workflow.py -q`: 5 testov jadra a CLI.
- `QT_QPA_PLATFORM=offscreen .venv/bin/python tests/manual_frontend_smoke.py`: prešiel bez výpisu varovaní; upozornenie DSP sa zobrazí v stavovom riadku GUI.
- `.venv/bin/mypy --strict src/audamix_frontend`: bez nálezov. Staršie audio jadro je v tejto kontrole externé cez `follow_imports = skip`.
- `.venv/bin/ruff check src tests/test_frontend.py`: bez nálezov.

Skutočný zvukový výstup a voliteľné AI modely nie sú v offscreen prostredí overené.

## AI efekty (fázy 0–1E, 2. 12. 2026)

Prostredia: `.venv` (bez Torche) a `.venv-ai` (Python 3.14, torch 2.15, torchaudio 2.11, deepfilternet 0.5.6, silero-vad 6.3, sgmse zo zdrojov).

- `.venv`: `pytest tests/` → 131 prešlo, 4 preskočené (reálne modely bez balíkov). Bez Torche sa aplikácia spustí a klasické efekty fungujú; AI efekty ukážu hlášku o inštalácii.
- `.venv-ai` (s `AUDAMIX_DEREVERB_CKPT`): `pytest tests/` → 135 prešlo, 0 zlyhaní.
- `ruff check src audamix tests` → bez nálezov.
- Reálny DeepFilterNet: načítanie 0,7 s; signál 2 s prejde s rovnakým tvarom a konečnými hodnotami; pomer reálny čas ≈ 0,5 (vrátane prvého behu).
- Reálny SGMSE+ (EARS-Reverb, GPU RTX 4060 Ti): 4 s zvuku pri 5 krokoch → 1,1× reálny čas; pri 10 krokoch → 2,2×; pri 30 krokoch → 6,5× (1 s). Na CPU 121× reálny čas pri 30 krokoch. Pamäť GPU 2,8 GB.
- Reálny Silero VAD: ticho ≈ 0,01, šum ≤ 0,05 pravdepodobnosti reči.

Neoverené (čaká na nahrávky od používateľa, krok 0.3):
- počúvacie testy: denoise, dereverb (5 vs 10 krokov), gate na reči;
- útlm pauz gate-u (≥ 20 dB) a zmena úrovne reči (< 0,5 dB);
- švy pri segmentoch dereverbu na reálnom zvuku;
- AI Isolation a AI Bandwidth (fázy 2 a 3) ešte neboli implementované.

## Fáza 2: Výber a AI Source Isolation (2. 12. 2026)

- `.venv`: `pytest tests/` → 142 prešlo, 5 preskočených (reálne modely bez balíkov); `ruff` bez nálezov; `mypy --strict src/audamix_frontend` bez nálezov.
- `.venv-ai` (s `AUDAMIX_DEREVERB_CKPT`): `pytest tests/` → 147 prešlo.
- Reálny HTDemucs: 3 s stereo zmes (tón 220 Hz + tón 2 kHz). Výstupy pre „Vocals“ a „Drums“ sa líšia; tvar je zachovaný. Prvé spustenie stiahlo váhy (~160 MB safetensors) z Hugging Face.
- Výkon (GPU RTX 4060 Ti): 20 s stereo → 0,5 s (reálny čas ≈ 0,02).

Neoverené: počúvací test stôp na reálnej hudbe (krok 0.3, čaká na výber skladby); výkon na CPU.

## Fáza 3: AI Bandwidth Extension (2. 12. 2026) — čiastočne

- `.venv`: `pytest tests/` → 156 prešlo, 6 preskočených; `ruff` a `mypy --strict` bez nálezov.
- `.venv-ai`: `pytest tests/` → 161 prešlo, 1 preskočený (reálny AudioSR čaká na stiahnutie váh).
- Detektor horného pásma: syntetický šum s rezom 5, 8 a 12 kHz → nájdené 5,2 / 8,2 / 12,2 kHz; plný pás → žiadny rez; ticho → žiadny rez.
- Nahradenie nad rezom (`replace_above`): tón 12 kHz sa pridá, tón 440 Hz pod rezom zostane nezmenený.

Neoverené: reálny model AudioSR (váhy 6,18 GB ešte nie sú stiahnuté), jeho čas pri 50 krokoch, kompatibilita s transformers 5.x, počúvací test.
