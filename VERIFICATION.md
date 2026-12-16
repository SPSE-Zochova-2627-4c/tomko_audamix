# Overenie

Aktuálne GUI sa spúšťa priamo príkazom `python audamix.py` a používa skutočné audio adaptéry. `ProjectModel` a `Transport` zostávajú protokoly; demo implementácie zostali pre izolované použitie.

## Stav k 15. 12. 2026

Prostredie: Linux, 7,4 GB RAM, iba integrovaná grafika Intel (AI efekty bežia na CPU). Jediné prostredie `.venv` je Python 3.11 s torch 2.15 (CPU), numpy 1.26.4, PySide6 6.12, všetkými AI balíkmi vrátane VoiceFixer a AudioSR (inštalovaných bez závislostí) a nástrojmi pytest, ruff, mypy. Predtým existovali dve prostredia (`.venv` s Pythonom 3.13 bez Torchu a `.venv-ai`); zlúčené 15. 12. 2026, lebo numpy 1.26.4 nemá zostavenie pre Python 3.13.

- `QT_QPA_PLATFORM=offscreen PYTHONPATH=src:. .venv/bin/python -m pytest tests -q`: v jedinom prostredí sa celá sada po zlúčení **nespúšťala** (reálne AI modely sú na CPU pomalé a pri nedostatku pamäte proces zabil systém). Pred zlúčením: 179 prešlo a 8 preskočených v prostredí bez Torchu.
- V novom `.venv` po zlúčení: `test_ai_effects.py` **38 prešlo** (reálne modely), `test_frontend.py`, `test_effect_improvements.py`, `test_effects.py`, `test_editing.py` a `test_audio_workflow.py` **113 prešlo**; ostatné súbory a reálny AudioSR sa po zlúčení nespúšťali.
- `QT_QPA_PLATFORM=offscreen PYTHONPATH=src:. .venv/bin/python tests/manual_frontend_smoke.py`: prešiel.
- `.venv/bin/ruff check src tests audamix` a `.venv/bin/mypy` (13 súborov): bez nálezov. Pod numpy 1.26 mypy žiadal presné typy `NDArray` v `real_backend.py`; opravené.
- Spustenie bez PYTHONPATH: päť testovacích súborov sa nenaimportuje, projekt nie je nainštalovaný ako balík. Nastavenie je v README.

Zmeny od posledného záznamu a ich overenie:

- **Nové rozhranie** (tmavá čierno-modrá téma, panel s ikonami, postranný panel s kartami, žiadne menu): overené testami a obrázkami offscreen okna. Skutočné okno s reálnym prehrávaním, dialógy a ukazovateľ priebehu AI efektu som neprezeral.
- **Frekvenčná os a frekvenčný zoom spektrogramu:** test výberu rozsahu a test okrúhlych značiek; os overená obrázkom (tón 220 Hz leží pri 0,22 kHz, súbor s 8 kHz ukazuje najvyššiu značku 4k).
- **Nastavenia** (rýchlosť AI efektov, počet krokov undo, posledný priečinok, About): testy ukladania a použitia hodnôt vrátane dialógu cez OK.
- **Obmedzená história undo:** test, že po 25 úpravách sa dá vrátiť presne nastavený počet krokov a redo funguje.
- **Odstránené:** Mute, Solo, zbalenie stopy, nástroje Zoom a Výber, menu, About ako samostatná akcia (je v Settings) a nepoužívané časti jadra (`ProcessingStep`, `denoise_classical`, `undo_last_operation` a ďalšie bez volajúceho). Testy, ktoré kontrolovali menu, kontrolujú teraz karty v postrannom paneli.
- **Oprava AI Declip:** VoiceFixer vracia každý kanál ako `(1, vzorky)`. Test s falošným VoiceFixerom (mono aj stereo, o pár vzoriek kratší výstup) pred opravou zlyhával, po oprave prechádza. Reálny VoiceFixer na CPU: 2 s syntetického orezaného mono signálu, tvar zachovaný, hodnoty konečné, 7,6 s. Výstup mal opačnú fázu voči vstupu (korelácia −0,88); to je vlastnosť vokodéra, nie tvaru, a zvuk na reálnej reči nebol vypočúvaný.
- **Reverb, Change Speed/Tempo/Pitch, Cancel a export labelov** (15. 12. 2026): testy na posun labelov a dĺžku (speed 2× → polovica, tempo na výbere, pitch zachová dĺžku), na zrušenie efektu (audio ostane nezmenené) a na textový export labelov. Kvalita time-stretchu bola overená len na sínusovom tóne (výška 440 Hz zachovaná, amplitúda stála) a nepočúvaná na reči či hudbe. Zrušenie reálneho AI efektu opravuje záznam zo 16. 12. 2026.
- **Metadáta a nový export** (15. 12. 2026): testy prenosu tagov cez efekt a export, exportu s vlastným kódovaním (24-bit, 4 kHz, mono), hlásenia stratených tagov (WAV bez license) a správania dialógu (prípona podľa formátu, frekvencie Opus, vypnuté polia pri AU). Podpora tagov podľa formátu bola zistená zápisom a čítaním cez libsndfile 1.2.2 (nie z dokumentácie). Cover art, MP3 bitrate a formáty mimo siedmich v zozname nie sú podporované; dialóg som videl len na obrázku z offscreen okna.
- **Custom export cez FFmpeg a editor tagov v podriadenom dialógu** (15. 12. 2026): všetkých 9 predvolieb (M4A AAC/ALAC, AAC, AC-3, WMA, MP2, MP3, WebM Opus, MKA FLAC) som zapísal s FFmpeg 7.1.6 a tagy overil čítaním cez ffprobe (M4A: title, track). Test zápisu M4A a chybnej voľby (súbor sa nevytvorí) sa preskočí, ak `ffmpeg` chýba. Kvalita výstupu nebola počúvaná; iné verzie FFmpeg a Windows/macOS neskúšané.
- **Normalize Loudness (LUFS)** (15. 12. 2026): vlastná implementácia ITU-R BS.1770 (K-váženie, bloky 400 ms, absolútna a relatívna brána). Test: plný sínus 997 Hz na oboch kanáloch dáva 0,0 LUFS a na jednom kanáli −3,01 LUFS (hodnoty z normy), po normalizácii na −23 LUFS meria −23,0 ±0,05. Porovnanie s nezávislým meračom: na 8 s stereo signáli s tichým úsekom vyšlo −19,69 LUFS u mňa a −19,7 LUFS vo filtri `ebur128` programu FFmpeg. True peak sa nemeria.
- **Oprava Cancel pri AI efektoch** (16. 12. 2026): predtým sa tlačidlo prejavilo až po dopočítaní (HTDemucs na 40 s zvuku: 47 s po stlačení). Po oprave s reálnymi modelmi na CPU: počas výpočtu HTDemucs 0,0 s, SGMSE+ (8 s zvuku) 3,0 s, DeepFilterNet (120 s zvuku) 0,2 s; počas prvého načítavania HTDemucs 18,5 s. VoiceFixer a AudioSR neskúšané.
- **Refaktor** `apply_effect`, `edit` a rozloženia okna bez zmeny správania; existujúce testy prešli.

Neoverené alebo nehotové:

- Počúvacie testy AI efektov čakajú na nahrávky od používateľa (krok 0.3).
- AudioSR (AI Bandwidth Extension) sa na tomto počítači nedokončil: zostavenie modelu spolu s checkpointom 6,18 GB potrebuje viac pamäte, než je voľná, a uviazne v swape. Reálny test sa preskakuje.
- AI Dereverb na CPU: podľa merania na inom počítači (nižšie) je to rádovo 121× reálny čas pri 30 krokoch; na tomto počítači nemerané. Efekt sa dá zrušiť tlačidlom Cancel.
- Skutočný zvukový výstup a vzhľad aplikácie v reálnom okne.

## Starší záznam (21. 10. – 2. 12. 2026)

Overené lokálne na Linuxe s Python 3.14, PySide6 6.12, NumPy 2.5.4, SciPy 1.18.1 a SoundFile 0.14. Počty testov sú z vtedajšieho stavu a sú prekonané záznamom vyššie.

- `QT_QPA_PLATFORM=offscreen timeout 2s .venv/bin/python audamix.py`: okno sa inicializovalo bez chýb a bez runtime výpisu.
- `.venv/bin/python -m unittest discover -s tests -p test_audio_workflow.py -q`: 5 testov jadra a CLI.
- Skutočný zvukový výstup a voliteľné AI modely vtedy neboli v offscreen prostredí overené.

## AI efekty (fázy 0–1E, 2. 12. 2026)

Záznamy nižšie pochádzajú z iného počítača (Python 3.14, GPU RTX 4060 Ti), preto sa časy a počty testov nevzťahujú na dnešné prostredie.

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
- AI Isolation a AI Bandwidth boli v tomto bode ešte pred implementáciou (fázy 2 a 3 nižšie).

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
