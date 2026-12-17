# Opis projektu: Audamix

| Typ dokumentu | Rozsah / stav |
|---|---|
| Priebežná technická dokumentácia | Stav k 29. 11. 2026 |
| Autor | Alexander Tomko |
| Zameranie | Aktuálne implementovaná verzia |

## 1. Úvod a charakteristika projektu

Audamix je jednoduchý desktopový editor lokálnych audio súborov. Používateľ otvorí zvukový súbor, upraví ho a uloží výsledok do nového súboru. Aplikácia sa spúšťa príkazom `python audamix.py` a poskytuje grafické rozhranie s priebehom signálu, výberom úseku, prehrávaním, panelom s ikonami pre prehrávanie a úpravy a postranným panelom s efektmi v jednoduchých slovách. Súčasťou je aj príkazový riadok `python -m audamix.main` pre načítanie údajov, dávkové spracovanie a export bez grafického rozhrania.

Projekt sa zameriava na tri veci: spoľahlivé načítanie a zápis bežných audio formátov, klasické úpravy zvuku, ktoré zachovávajú dĺžku nahrávky, a voliteľné neurónové úpravy s pretrénovanými modelmi. Audamix nie je profesionálna DAW ani náhrada za Audacity; ide o overiteľný prototyp editora s jasne vymedzenou funkčnosťou.

### 1.1 Cieľ aplikácie

Cieľom je umožniť jednoduchú úpravu jednej stopy: označiť úsek, aplikovať na ňom efekt, vrátiť zmenu späť a uložiť výsledok. Každá operácia má mať predvídateľný výsledok a jasné hlásenie, ak zlyhá. Pri chybe sa zvuk nesmie potichu zmeniť.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 2. Architektúra a technológie

Projekt je rozdelený na dve časti:

- **`audamix/`** — dátová a výpočtová vrstva bez grafiky:
  - `data/audio_data.py` načíta a uloží audio cez SoundFile a drží vzorky ako NumPy pole,
  - `dsp/` obsahuje klasické spracovanie (`signal_processor.py`), strihové operácie (`editing.py`) a 15 efektov v registri `SPECS` (`effects.py`),
  - `ai/audio_ai.py` obsahuje voliteľné neurónové operácie,
  - `main.py` tvorí príkazové rozhranie (CLI).
- **`src/audamix_frontend/`** — Qt rozhranie:
  - `window.py`, `toolbar.py`, `sidebar.py`, `widgets.py`, `dialogs.py` a `theme.py` tvoria okno, panel s ikonami, postranný panel s kartami efektov, priebeh, dialógy a tému,
  - `model.py` definuje protokoly a `real_backend.py` pripája reálne adaptéry na audio jadro a prehrávanie.

| Technológia | Použitie |
|---|---|
| Python 3.11+ | Celá logika aplikácie |
| PySide6 (Qt Widgets, Qt Multimedia) | Okno, interakcia, prehrávanie náhľadu |
| SoundFile (libsndfile) | Čítanie a zápis WAV, FLAC, OGG/Opus, AIFF, AU, CAF a MP3 |
| NumPy, SciPy | Výpočty nad vzorkami, filtre, FFT, STFT |
| PyTorch, DeepFilterNet, VoiceFixer | Voliteľné AI operácie (iba so `requirements.txt`) |
| pytest, pytest-qt, ruff, mypy | Testovanie, kontrola štýlu a typov |

Dôležitým návrhovým rozhodnutím je, že DSP a AI funkcie sú čisté: prijmú vzorky a vrátia nové, vstup nemenia. Aplikácia tak môže každú zmenu bezpečne vrátiť späť a náhľad zodpovedá exportu.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 3. Funkcie

**Načítanie a export.** Súbor sa otvára cez *File → Open* alebo pretiahnutím do okna. Zobrazia sa skutočné metadáta a priebeh. Export zohľadní stlmenie, hlasitosť a panoramu stopy a nedovolí prepísať pôvodný vstupný súbor.

**Výber a strih.** Úsek sa označí ťahaním po priebehu. Podporované sú Cut, Copy, Paste, Delete, Trim to Selection a Silence (ikony v paneli nad priebehom) a Fade in/out. Zoom, posúvanie a kurzor pracujú nad priebehom, nie nad textovými hodnotami.

**Klasické efekty.** Efekty sa aplikujú na označený úsek alebo na celú stopu a zachovávajú dĺžku audia:
- základné: Gain, Low-Pass, High-Pass, Band-Pass, klasické odšumenie (mediánový filter alebo STFT s profilom šumu),
- podľa Audacity: Normalize, Normalize Loudness (LUFS), Compressor, Limiter, Noise Gate, Bass and Treble, Parametric EQ, Notch Filter, Echo, Reverb, Change Speed, Change Tempo, Change Pitch, Phaser, Wahwah, Tremolo, Distortion, Invert, Reverse.

Parametre sa zadávajú v dialógu a každý efekt je overený testom na známom signáli.

**Generovanie a analýza.** Záložka Add v postrannom paneli vloží tón, ticho alebo biely šum. „Sound report“ zobrazí špičku, RMS, DC offset, počet orezaných vzoriek a dominantnú frekvenciu. „Show pitch picture“ prepne priebeh na spektrogram s frekvenčnou osou a výberom rozsahu (All až 1 kHz).

**Undo, Redo a labely.** Ctrl+Z a Ctrl+Y vrátia alebo zopakujú zmenu. Labely sa dajú pridávať a upravovať, ale nie sú súčasťou exportu.

**Prehrávanie.** Play prehrá výber alebo celú stopu cez systémový výstup. Loop opakuje výber. Výstupné zariadenie, rýchlosť AI efektov, počet krokov undo, tému a formát exportu nastavuje dialóg Settings, kde je aj About.

**Voliteľné AI operácie.**
- *AI Denoise* používa predtrénovaný model DeepFilterNet3 na odšumenie hlavne reči.
- *AI Declip* používa VoiceFixer; výsledok je odhad a aplikácia to aj oznamuje.
- Bez nainštalovaných závislostí sa operácia odmietne s hlásením a audio sa nezmení.

**Príkazový riadok.** `info`, `edit`, `process` (reťazí AI odšumenie, declip, filter a hlasitosť), `batch` (spracuje adresár) a `generate-silence`.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 4. Implementácia, testovanie a overenie

### 4.1 Postup implementácie

Projekt vznikal iteratívne v Pythone. Každý krok pridal jednu vrstvu a dal sa overiť pred ďalším. Prehľad podľa histórie repozitára:

| Obdobie (git) | Krok | Výsledok |
|---|---|---|
| 2. 10. 2026 | Počiatočný commit | Začiatok repozitára s prvotnou dátovou vrstvou |
| 9. 10. 2026 | Predtrénované odšumenie | Voliteľný AI modul `AudioAI` s DeepFilterNet3 a klasické odšumenie v `SignalProcessor` |
| 21. 10. 2026 | Qt prototyp rozhrania | Hlavné okno, priebeh, výber, dialógy a téma; rozhranie definované cez protokoly `ProjectModel` a `Transport` |
| 21. 10. 2026 | Napojenie GUI na audio jadro | Adaptéry `real_backend.py` pripájajú okno na `AudioData`, `SignalProcessor` a Qt Multimedia; priame spustenie cez `audamix.py` |
| 21. 10. 2026 | Voliteľné AI závislosti | Torch, DeepFilterNet a VoiceFixer sú v `requirements.txt`, základná aplikácia ich nevyžaduje |
| 13. 11. 2026 | Bezpečnosť súborov a čistenie | Zlepšenie práce so súbormi a čistenie projektu; export nesmie prepísať vstupný súbor |
| 23. 11. 2026 | Efekty a strih | Modul `dsp/editing.py` (strih, Fade, Silence, generátory, štatistiky) a `dsp/effects.py` (14 efektov podľa Audacity s registrom `SPECS`) |
| 2. 12. 2026 | AI efekty | Denoise, Dereverb, Speech Gate, Source Isolation a Bandwidth Extension (posledný nie je plne overený) |
| 15. 12. 2026 | Nové rozhranie a nastavenia | Čierno-modrá téma, panel s ikonami, postranný panel bez menu, frekvenčná os spektrogramu, nastavenia, obmedzená história undo, oprava AI Declip, odstránenie Mute/Solo a nepoužívaného kódu |

Architektúra vznikla rozdelením na vrstvy:

- **Dátová a výpočtová vrstva** (`audamix/`) nemá závislosť na grafike. Každá operácia je čistá funkcia: prijme pole vzoriek a vráti nové pole, vstup nemení. Vďaka tomu si história undo môže pamätať iba úseky, ktoré sa zmenili.
- **Register efektov** (`SPECS` v `effects.py`) popisuje každý efekt názvom, skupinou a parametrami s rozsahom a predvolenou hodnotou. Dialógy a karty v postrannom paneli sa z neho generujú a `apply_effect` pred spustením overí všetky hodnoty. Pridanie nového efektu tak nevyžaduje zmenu v rozhraní.
- **Ochrana dĺžky a výberu:** efekt na výbere sa spustí na úseku a výsledok sa vloží späť do pôvodnej stopy. Ak by efekt zmenil dĺžku, operácia sa zruší a audio ostane nezmenené.
- **Qt rozhranie** beží na hlavnom vlákne. Dlhšie efekty sa spúšťajú vo vlákne `QThread` s indikátorom priebehu; počas nich sú konfliktné akcie zablokované.
- **Voliteľné AI** sa načítava až pri použití. Bez Torchu aplikácia štartuje a klasické efekty fungujú normálne; AI operácia vráti hlásenie namiesto potichu zmeneného audia.
- **Príkazový riadok** (`audamix/main.py`) používa tie isté funkcie ako GUI, takže obe rozhrania dávajú rovnaký výsledok.

Kód má približne 4 200 riadkov Pythonu v `audamix/` a `src/audamix_frontend/`.

### 4.2 Testy

Aktuálne testy pre GUI, strih a efekty prešli v projektovom virtuálnom prostredí (Python 3.14, PySide6, NumPy, SciPy, SoundFile) v offscreen režime:

```text
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_effects.py tests/test_editing.py tests/test_frontend.py -q
→ 49 passed
```

Test obsahuje overenie efektov na známych signáloch, výber a strih, schránku, undo a redo, labely, spektrogram, loop, meter, export WAV a MP3, zoom a nastavenia. Samostatné testy jadra a CLI (`test_audio_workflow.py`) sú spúšťané cez `unittest` a neboli v tejto kontrole znovu spustené.

Podľa `VERIFICATION.md` boli okrem testov kontrolované aj spustenie aplikácie v offscreen režime a `ruff` a `mypy --strict` nad `src/audamix_frontend`.

### 4.3 Čo nie je overené

- Voliteľné AI modely: DeepFilterNet a VoiceFixer nie sú v aktuálnom prostredí nainštalované a ich výsledky sa neoverovali počúvaním.
- Dlhé nahrávky a veľké súbory: nie je zmeraný čas ani pamäťová náročnosť.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 5. Zhodnotenie aktuálnej verzie

### 5.1 Dosiahnuté výsledky

Audamix dokáže načítať a uložiť bežné audio formáty, upraviť označený úsek viacerými klasickými efektmi a vrátiť každú zmenu späť. Výsledky sa dajú overiť testami a každá operácia vracia správu o úspechu alebo o chybe.

### 5.2 Obmedzenia

- Pracuje iba s jednou stopou; viacstopová úprava a MIDI nie sú implementované.
- Pri nahrávaní z mikrofónu sa existujúca stopa neprehráva, nahrávka sa vloží na kurzor.
- Efekty, ktoré menia dĺžku (zmena tempa alebo výšky tónu, časový strih), nie sú implementované.
- Peaking filter je rezonančný, nejde o plnohodnotný parametrický EQ s nastaviteľným ziskom.
- Klasické odšumenie bez profilu šumu je jednoduché a nie je náhradou za produkčný odšumovač.
- História undo je v pamäti, je obmedzená počtom krokov (predvolene 20) a veľkosťou 2 GB.
- Labely sa neexportujú do audio súboru; „Save notes to a file“ ich uloží ako text.
- Generátor šumu ponúka farby white, pink, brown, blue a violet (tvarovanie spektra cez FFT, špička sa nastaví na zvolenú amplitúdu).
- Textové tagy (title, artist, album …) sa prenášajú zo vstupu na výstup a dajú sa upraviť v dialógu exportu; cover art nie.

### 5.3 Rozpracované AI efekty

Pre rozšírenie AI časti je pripravená špecifikácia (`docs/AI_EFFECTS_SPEC.md`) a postup implementácie po fázach (`docs/AI_EFFECTS_PHASES.md`). Plánované sú: nastaviteľná sila odšumenia, potlačenie ozveny (dereverb), brána riadená detektorom reči (VAD), izolácia zdroja (napr. vokál alebo bicie) a rozšírenie šírky pásma. Tieto funkcie zatiaľ nie sú implementované a nie sú súčasťou overenia v tomto dokumente.

### 5.4 Záver

Audamix je funkčný prototyp editora jednej audio stopy s overenými klasickými úpravami a bezpečným undo. Jeho hodnota je v jasne vymedzenej funkčnosti a v tom, že každá zmena je overiteľná testom. Neobsahuje viacstopovú prácu a voliteľné AI modely zatiaľ nie sú počúvaním overené.
