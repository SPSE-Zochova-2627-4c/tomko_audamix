# Audamix

Audamix je jednoduchý desktopový editor lokálnych audio súborov. Hlavné okno sa spúšťa **priamo cez `python audamix.py`** z koreňa repozitára. Rozhranie používa PySide6, audio načítava a zapisuje cez SoundFile, klasické úpravy vykonáva pomocou NumPy/SciPy a prehráva cez Qt Multimedia.

## Spustenie

Linux (Python 3.11; `requirements.txt` obsahuje aj AI balíky a Torch, inštalácia je preto veľká; bez grafickej karty najprv nainštalujte menší CPU Torch podľa komentára v súbore):

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r audamix/requirements.txt
python audamix.py
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r audamix\requirements.txt
python audamix.py
```

Na macOS použite linuxové príkazy; Python môžete spustiť ako `python3`. Príkazy spúšťajte v priečinku, kde leží `audamix.py`. Pre AI odšumenie nainštalujte navyše `python -m pip install -r audamix/requirements.txt`. DeepFilterNet na Windows s Pythonom 3.14 môže vyžadovať Rust/Cargo, preto je pre túto voliteľnú funkciu odporúčaný Python 3.11. AI declip potrebuje zvlášť nainštalovaný VoiceFixer a jeho model; ak chýba, rozhranie zobrazí chybu bez zmeny audia.

## Použitie

Okno má tmavú tému (čierna s modrými prechodmi; svetlú tému možno zapnúť v nastaveniach) a skladá sa z týchto častí:

1. **Horný panel:** **Open a file** (Ctrl+O) otvorí WAV, FLAC, OGG/Opus, AIFF, AU, CAF alebo MP3; priebeh a metadáta pochádzajú zo skutočného súboru. Súbor možno do okna aj pretiahnuť (drag-and-drop); pri viacerých súboroch sa otvorí prvý podporovaný. **Save as new file** (Ctrl+Shift+E) uloží výsledok do nového súboru; pôvodný vstupný súbor sa cez export prepísať nedá. **Settings** otvorí nastavenia. Bez otvoreného súboru okno ukazuje výzvu „Drop an audio file here“.
2. **Panel s ikonami** (každá ikona má v tooltipe názov a skratku): *prehrávanie* (na začiatok, Play, Pause, Stop, na koniec, Repeat), *úpravy výberu* (Cut, Copy, Paste, Delete, Trim, Silence, Fade in, Fade out), *Undo/Redo* a *zoom* (oddialiť, priblížiť, zobraziť celú stopu). Vpravo je ukazovateľ úrovne. Akcie sa vypnú, keď bez otvoreného súboru alebo výberu nedávajú zmysel.
3. **Postranný panel** má dve záložky s kartami v jednoduchých slovách:
   - **Effects:** *Quick fixes* (Louder or quieter, Remove clicks, **Remove hiss** s dvoma krokmi v podmenu: najprv označiť len šum a „Learn the hiss“, potom označiť zvuk a „Remove the hiss“, Cut low rumble, Cut harsh highs, Keep only a range), potom efekty ako v Audacity podľa skupín (Normalize je jedna karta s podmenu: špička v dBFS alebo hlasitosť v LUFS (cieľ v LUFS podľa ITU-R BS.1770, napr. −16 pre podcasty, −23 pre vysielanie), Compressor, Limiter, Noise Gate, Bass and Treble, Parametric EQ, Notch Filter, Echo, Reverb, Change Speed, Change Tempo, Change Pitch, Phaser, Wahwah, Tremolo, Distortion, Invert, Reverse) a skupina **AI repair** (AI Denoise, AI Dereverb, Speech Gate (VAD), AI Source Isolation, AI Bandwidth Extension, AI Declip; vyžadujú voliteľné balíky, pozri nižšie). Efekty sa aplikujú na označený úsek, alebo na celú stopu, ak nie je nič označené; parametre sa zadávajú v dialógu.
   - **Add:** vloženie tónu, ticha alebo šumu (biely, ružový, hnedý, modrý, fialový) na kurzor (v prázdnom projekte vznikne nová stopa), poznámky (labely; **Save notes to a file** ich uloží do textového súboru `začiatok<TAB>koniec<TAB>text`, ktorý číta aj Audacity), **Sound report** (peak, RMS, DC offset, počet orezaných vzoriek, dominantná frekvencia) a **Show pitch picture** (spektrogram).
4. **Priebeh:** Kliknutím umiestnite kurzor, ťahaním označíte úsek (okraje výberu možno chytiť, dvojklik vyberie celú stopu). Ak je úsek označený, **Play** (Space) prehrá iba výber a po jeho konci sa zastaví; bez výberu prehrávanie pokračuje cez celú stopu. Ctrl + koliesko alebo tlačidlá zoomu menia mierku, koliesko posúva čas. Nad priebehom je meno stopy, posuvníky **Volume** a **Balance** (ovplyvňujú prehrávanie aj export) a **Close**.
5. **Spektrogram** má zvislú os s frekvenciami (0, 500, 1k, 2,5k … Hz/kHz). Zoznam **Up to** nad priebehom priblíži frekvenčný rozsah (All, 16, 8, 4, 2, 1 kHz). Os je lineárna.
6. **Settings:** téma (dark/light), výstupné zariadenie, predvolený formát exportu, **AI effects speed** (Fast / Balanced / Best, určuje počet krokov AI Dereverb a Bandwidth Extension), **Undo steps** (10, 20, 50, 100; história sa drží v pamäti) a **About Audamix**. Aplikácia si pamätá aj posledný použitý priečinok pre Open a Export.

Skratky: Undo/Redo Ctrl+Z / Ctrl+Y, Cut/Copy/Paste Ctrl+X/C/V, Delete, Trim Ctrl+T, Silence Ctrl+L, Add Label Ctrl+B, Statistics Ctrl+I, Spectrogram Ctrl+Shift+S, Loop Shift+L, Settings Ctrl+, , Select All Ctrl+A, Space / P / Home / End pre prehrávanie a šípky na posun kurzora a výberu.

Podporované formáty čítania a zápisu sú WAV, FLAC, OGG/Opus, AIFF, AU, CAF a
MP3; konkrétne kodeky závisia od nainštalovaný `libsndfile`. Dialóg exportu (Save as new file)
má tri časti: **Save as** (cesta s tlačidlom Browse), **Format** (typ súboru, kódovanie napr. 16/24-bit, Vorbis alebo Opus, vzorkovacia frekvencia, mono/stereo) a **Metadata** (tlačidlo „Edit metadata…“ otvorí editor: title, artist, album, genre, year, track number, comment, copyright, license). Typ súboru **Custom (FFmpeg)** funguje ako Custom export v Audacity: vyberiete kodek (M4A AAC/ALAC, AAC, AC-3, WMA, MP2, MP3 LAME, WebM Opus, Matroska FLAC), bit rate a prípadne vlastné voľby FFmpeg (napr. `-q:a 2`). Vyžaduje nainštalovaný program `ffmpeg` v PATH; bez neho je voľba vypnutá. Tagy zo vstupného súboru sa prenesú cez úpravy aj export; polia, ktoré typ súboru neukladá (AU nič, AIFF len štyri, WAV bez license, MP3 bez copyright a license), sú vypnuté. Cover art sa neprenáša. Náhľadové WAV súbory vznikajú v dočasnom
adresári. Aplikácia pracuje s jednou stopou; viacstopové úpravy (vrátane Mute a Solo) nepodporuje.

## Voliteľné AI efekty

Efekty v skupine **AI repair** (postranný panel, záložka Effects) používajú predtrénované modely spustené lokálne. Základná aplikácia funguje aj bez nich; bez balíkov AI efekt zlyhá s hláškou o inštalácii a audio sa nezmení.

1. Používa sa **jedno prostredie `.venv`**, ale pre AI musí bežať na **Pythone 3.11**: balíky VoiceFixer a AudioSR vyžadujú numpy 1.26.4, ktorý nemá zostavenie pre Python 3.13 (pip by ho skúšal kompilovať a zlyhal by). Vytvorte ho a nainštalujte všetko z jedného súboru (základ, AI balíky aj vývojárske nástroje):

   ```bash
   python3.11 -m venv .venv
   .venv/bin/pip install -r audamix/requirements.txt
   .venv/bin/pip install voicefixer==0.1.3 audiosr==0.0.7 --no-deps   # declip a bandwidth; ich závislosti treba doinštalovať, pozri OMISSIONS.md
   ```

2. **AI Dereverb** potrebuje balík `sgmse`. Ten nie je úplný na PyPI, inštaluje sa z upstream zdrojov: `git clone https://github.com/sp-uhh/sgmse` a potom `.venv/bin/pip install --no-deps <cesta>`.
3. Checkpoint SGMSE+ (EARS-Reverb) stiahnite podľa `OMISSIONS.md` a nastavte `AUDAMIX_DEREVERB_CKPT` na jeho cestu.
4. Testy (príkazy v časti Testy nižšie): reálne testy modelov bežia, ak sú nainštalované balíky a checkpoint, inak sa preskočia; na CPU sú pomalé.
5. AI efekty bežia na CPU, ak nie je GPU (CUDA), a sú vtedy pomalé (najmä AI Dereverb). V Settings nastavte **AI effects speed** na Fast. Bežiaci efekt zruší tlačidlo **Cancel** v stavovom riadku; zastaví sa po dokončení aktuálneho úseku (dlhé AI efekty sa spracúvajú po častiach), zvuk zostane nezmenený.

Licencie modelov a ich zdroje sú v `OMISSIONS.md`. Váhy modelov sa nepridávajú do repozitára.

## Projekt

- `audamix.py` — priamy štart desktopovej aplikácie.
- `src/audamix_frontend/` — Qt rozhranie: `window.py` (hlavné okno a akcie), `toolbar.py` (panel s ikonami, ikony sa kreslia v kóde), `sidebar.py` (karty efektov), `widgets.py` (priebeh, pravítko, spektrogram), `dialogs.py` (dialógy efektov a nastavení), `theme.py` s `resources/dark.qss` (farby a štýl) a `real_backend.py` (adaptéry na audio jadro).
- `audamix/data/`, `audamix/dsp/`, `audamix/ai/` — načítanie, klasické DSP (`signal_processor.py`, strihové operácie v `editing.py`, efekty v `effects.py`) a voliteľné AI.
- `audamix/main.py` — samostatné príkazové rozhranie, napr. `python -m audamix.main info vstup.wav`.
- `tests/` — testy GUI, efektov a audio toku.

Rozhodnutia a hranice implementácie sú v [ASSUMPTIONS.md](ASSUMPTIONS.md), [OMISSIONS.md](OMISSIONS.md) a [VERIFICATION.md](VERIFICATION.md); stav kódu opisuje [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Testy

Projekt nie je nainštalovaný ako balík, preto treba pri testoch nastaviť `PYTHONPATH=src:.` (bez toho zlyhá import piatich testovacích súborov).

```bash
python -m pip install pytest pytest-qt ruff mypy
QT_QPA_PLATFORM=offscreen PYTHONPATH=src:. python -m pytest tests -q
QT_QPA_PLATFORM=offscreen PYTHONPATH=src:. python tests/manual_frontend_smoke.py
ruff check .
mypy
```

Bez zobrazovača použite `QT_QPA_PLATFORM=offscreen`; skutočné prehrávanie potom neoveríte, pretože chýba audio zariadenie. Pri `classical_denoise` stavový riadok upozorní, že bez profilu šumu jadro používa jednoduchý mediánový filter.
