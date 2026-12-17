# Audamix

Audamix je jednoduchý desktopový editor lokálnych audio súborov. Hlavné okno sa spúšťa **priamo cez `python audamix.py`** z koreňa repozitára. Rozhranie používa PySide6, audio načítava a zapisuje cez SoundFile, klasické úpravy vykonáva pomocou NumPy/SciPy a prehráva cez Qt Multimedia.

## Spustenie

Linux a macOS: jeden skript vytvorí prostredie `.venv` (Python 3.11), nainštaluje všetky balíky vrátane AI, zdroje `sgmse` a checkpoint pre AI Dereverb (spolu niekoľko GB, tak chvíľu trvá). Dá sa spustiť opakovane, hotové kroky preskočí. Vyžaduje `python3.11` a `git`; bez grafickej karty NVIDIA sám nainštaluje menší CPU Torch. Voľba `--skip-checkpoint` vynechá stiahnutie 1,3 GB súboru.

```bash
./install.sh
.venv/bin/python audamix.py
```

Windows (PowerShell) skript nemá; postup je ručný a bez AI efektov (základ aplikácie funguje aj tak):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install PySide6 soundfile numpy scipy
python audamix.py
```

Na macOS použite linuxové príkazy; Python môžete spustiť ako `python3`. Príkazy spúšťajte v priečinku, kde leží `audamix.py`. Pre AI odšumenie nainštalujte navyše `python -m pip install -r audamix/requirements.txt`. DeepFilterNet na Windows s Pythonom 3.14 môže vyžadovať Rust/Cargo, preto je pre túto voliteľnú funkciu odporúčaný Python 3.11. AI declip potrebuje zvlášť nainštalovaný VoiceFixer a jeho model; ak chýba, rozhranie zobrazí chybu bez zmeny audia.

## Použitie

Okno má tmavú tému (čierna s modrými prechodmi; svetlú tému možno zapnúť v nastaveniach) a skladá sa z týchto častí:

1. **Horný panel:** **Open a file** (Ctrl+O) otvorí WAV, FLAC, OGG/Opus, AIFF, AU, CAF alebo MP3; priebeh a metadáta pochádzajú zo skutočného súboru. Súbor možno do okna aj pretiahnuť (drag-and-drop); pri viacerých súboroch sa otvorí prvý podporovaný. **Save as new file** (Ctrl+Shift+E) uloží výsledok do nového súboru; pôvodný vstupný súbor sa cez export prepísať nedá. **Settings** otvorí nastavenia. Bez otvoreného súboru okno ukazuje výzvu „Drop an audio file here“.
2. **Panel s ikonami** (každá ikona má v tooltipe názov a skratku): *prehrávanie* (na začiatok, Play, Pause, Stop, **Record**, na koniec, Repeat), *úpravy výberu* (Cut, Copy, Paste, Delete, Trim, Silence, Fade in, Fade out), *Undo/Redo*, **Compare** a *zoom* (oddialiť, priblížiť, zobraziť celú stopu). Vpravo je ukazovateľ úrovne. Akcie sa vypnú, keď bez otvoreného súboru alebo výberu nedávajú zmysel.
3. **Postranný panel** má dve záložky s kartami v jednoduchých slovách:
   - **Effects:** *Quick fixes* (Louder or quieter, Remove clicks, **Remove hiss** s dvoma krokmi v podmenu: najprv označiť len šum a „Learn the hiss“, potom označiť zvuk a „Remove the hiss“, Cut low rumble, Cut harsh highs, Keep only a range), potom efekty ako v Audacity podľa skupín (Normalize je jedna karta s podmenu: špička v dBFS alebo hlasitosť v LUFS (cieľ v LUFS podľa ITU-R BS.1770, napr. −16 pre podcasty, −23 pre vysielanie), Compressor, Limiter, Noise Gate, Bass and Treble, Parametric EQ, Notch Filter, Echo, Reverb, Change Speed, Change Tempo, Change Pitch, Phaser, Wahwah, Tremolo, Distortion, Invert, Reverse), skupina **Repair** (Repair Clipping obnoví orezané špičky v hudbe aj reči a ostatné vzorky nemení) a skupina **AI repair** (AI Denoise, AI Dereverb, Speech Gate (VAD), AI Source Isolation, AI Bandwidth Extension, AI Declip len pre reč; vyžadujú voliteľné balíky, pozri nižšie). Efekty sa aplikujú na označený úsek, alebo na celú stopu, ak nie je nič označené; parametre sa zadávajú v dialógu.
   - **Add:** vloženie tónu, ticha alebo šumu (biely, ružový, hnedý, modrý, fialový) na kurzor (v prázdnom projekte vznikne nová stopa), poznámky (labely; **Save notes to a file** ich uloží do textového súboru `začiatok<TAB>koniec<TAB>text`, ktorý číta aj Audacity), **Sound report** (peak, RMS, DC offset, počet orezaných vzoriek, dominantná frekvencia) a **Show pitch picture** (spektrogram).
4. **Priebeh:** Kliknutím umiestnite kurzor, ťahaním označíte úsek (výber od začiatku stopy možno začať aj kúsok naľavo od nej, pri začiatku a konci sa prichytí presne, okraje výberu možno chytiť, dvojklik vyberie celú stopu). Ak je úsek označený, **Play** (Space) prehrá iba výber a po jeho konci sa zastaví; bez výberu prehrávanie pokračuje cez celú stopu. Ctrl + koliesko alebo tlačidlá zoomu menia mierku, koliesko posúva čas. Nad priebehom je meno stopy, posuvníky **Volume** a **Balance** (ovplyvňujú prehrávanie aj export) a **Close**.
5. **Spektrogram** má zvislú os s frekvenciami (0, 500, 1k, 2,5k … Hz/kHz). Os je lineárna.
   - **Zvislý zoom (ľavá lišta):** funguje ako v Audacity, pri priebehu mení rozsah amplitúdy a pri spektrograme rozsah frekvencií. Kliknutie na lištu priblíži, Shift + kliknutie oddiali, ťahanie priblíži na označený rozsah. Ctrl + koliesko nad lištou mení zoom, samotné koliesko posúva rozsah. Pravé tlačidlo otvorí ponuku Zoom In, Zoom Out, Fit a Reset (Fit pri priebehu prispôsobí výšku najhlasnejšej špičke).
   - **Detail pri priblížení:** priebeh sa kreslí zo skutočných vzoriek, pri najväčšom priblížení vidno jednotlivé vzorky ako body. Spektrogram sa po krátkej chvíli doostrí pre viditeľný úsek.
   - **Nahrávanie:** tlačidlo **Record** (R) nahráva z mikrofónu, druhé stlačenie alebo Stop nahrávanie ukončí. Zvuk sa vloží na kurzor (pri označenom úseku za jeho koniec), bez otvoreného súboru vznikne nová stopa. Nahrávka ostane označená, takže ju Space hneď prehrá a ďalšia nahrávka nadviaže za ňou. Undo odstráni celú nahrávku. Počas nahrávania vidno priebeh nahrávky naživo (posledných 10 s, zoom funguje), existujúca stopa sa neprehráva a po skončení sa zobrazí znova.
   - **Porovnanie pred a po:** tlačidlo **Compare** (B) prepne zvuk aj obrázok na stav pred poslednou zmenou a späť, prehrávanie pokračuje na tom istom mieste. Nič sa tým nevráti späť. Počas porovnania sa nedá upravovať ani ukladať.
   - **Neuložené zmeny:** pri názve stopy sa zobrazí „not saved“. Pred zatvorením okna alebo stopy a pred otvorením iného súboru sa Audamix opýta, či zmeny a poznámky uložiť. Posuvníky Volume a Balance sa za zmenu nepočítajú.
6. **Settings:** téma (dark/light), výstupné zariadenie, **mikrofón**, predvolený formát exportu, **AI effects speed** (Fast / Balanced / Best, určuje počet krokov AI Dereverb a Bandwidth Extension), **Undo steps** (10, 20, 50, 100; história sa drží v pamäti) a **About Audamix**. Aplikácia si pamätá aj posledný použitý priečinok pre Open a Export.

Skratky: Undo/Redo Ctrl+Z / Ctrl+Y, Compare B, Record R, Cut/Copy/Paste Ctrl+X/C/V, Delete, Trim Ctrl+T, Silence Ctrl+L, Add Label Ctrl+B, Statistics Ctrl+I, Spectrogram Ctrl+Shift+S, Loop Shift+L, Settings Ctrl+, , Select All Ctrl+A, Space / P / Home / End pre prehrávanie a šípky na posun kurzora a výberu.

Podporované formáty čítania a zápisu sú WAV, FLAC, OGG/Opus, AIFF, AU, CAF a
MP3; konkrétne kodeky závisia od nainštalovaný `libsndfile`. Dialóg exportu (Save as new file)
má tri časti: **Save as** (cesta s tlačidlom Browse), **Format** (typ súboru, kódovanie napr. 16/24-bit, Vorbis alebo Opus, vzorkovacia frekvencia, mono/stereo) a **Metadata** (tlačidlo „Edit metadata…“ otvorí editor: title, artist, album, genre, year, track number, comment, copyright, license). Typ súboru **Custom (FFmpeg)** funguje ako Custom export v Audacity: vyberiete kodek (M4A AAC/ALAC, AAC, AC-3, WMA, MP2, MP3 LAME, WebM Opus, Matroska FLAC), bit rate a prípadne vlastné voľby FFmpeg (napr. `-q:a 2`). Vyžaduje nainštalovaný program `ffmpeg` v PATH; bez neho je voľba vypnutá. Tagy zo vstupného súboru sa prenesú cez úpravy aj export; polia, ktoré typ súboru neukladá (AU nič, AIFF len štyri, WAV bez license, MP3 bez copyright a license), sú vypnuté. Cover art sa neprenáša. Náhľadové WAV súbory vznikajú v dočasnom
adresári. Aplikácia pracuje s jednou stopou; viacstopové úpravy (vrátane Mute a Solo) nepodporuje.

## Voliteľné AI efekty

Efekty v skupine **AI repair** (postranný panel, záložka Effects) používajú predtrénované modely spustené lokálne. Základná aplikácia funguje aj bez nich; bez balíkov AI efekt zlyhá s hláškou o inštalácii a audio sa nezmení.

1. Všetko potrebné nainštaluje `./install.sh` (pozri Spustenie). Používa sa **jedno prostredie `.venv` na Pythone 3.11**: balíky VoiceFixer a AudioSR vyžadujú numpy 1.26, ktorý nemá zostavenie pre Python 3.13. Skript robí tieto kroky, ak by ste ich chceli urobiť ručne: `pip install -r audamix/requirements.txt`, potom `pip install --no-deps voicefixer==0.1.3 audiosr==0.0.7` a ich závislosti (zoznam je v skripte), `git clone https://github.com/sp-uhh/sgmse` a `pip install --no-deps <cesta>`, nakoniec `gdown 1PunXuLbuyGkknQCn_y-RCV2dTZBhyE3V` do `~/.cache/audamix/models/sgmse_ears_reverb.ckpt` (alebo iná cesta v premennej `AUDAMIX_DEREVERB_CKPT`).
2. Ostatné modely (denoise, speech gate, isolation, declip) sa stiahnu samy pri prvom použití, na čo treba internet. AudioSR (AI Bandwidth) sťahuje model s 6 GB a na tomto počítači sa ho nepodarilo dokončiť.
3. Voliteľný program `ffmpeg` v PATH odomkne Custom export.
4. Testy (príkazy v časti Testy nižšie): reálne testy modelov bežia, ak sú nainštalované balíky a checkpoint, inak sa preskočia; na CPU sú pomalé.
5. AI efekty bežia na CPU, ak nie je GPU (CUDA), a sú vtedy pomalé (najmä AI Dereverb). V Settings nastavte **AI effects speed** na Fast. Bežiaci efekt zruší tlačidlo **Cancel** v stavovom riadku, zvuk zostane nezmenený. AI model sa zastaví medzi dvoma vrstvami, zvyčajne do pár sekúnd; kým sa model ešte len načítava do pamäte, zrušenie sa prejaví až po načítaní.

Licencie modelov a ich zdroje sú v `OMISSIONS.md`. Váhy modelov sa nepridávajú do repozitára.

## Projekt

- `audamix.py` — priamy štart desktopovej aplikácie.
- `src/audamix_frontend/` — Qt rozhranie: `window.py` (hlavné okno a akcie), `toolbar.py` (panel s ikonami, ikony sa kreslia v kóde), `sidebar.py` (ikony efektov, súbory SVG v `resources/effects/`), `widgets.py` (priebeh, pravítko, spektrogram), `dialogs.py` (dialógy efektov a nastavení), `theme.py` s `resources/dark.qss` (farby a štýl) a `real_backend.py` (adaptéry na audio jadro).
- `audamix/data/`, `audamix/dsp/`, `audamix/ai/` — načítanie, klasické DSP (`signal_processor.py`, strihové operácie v `editing.py`, efekty v `effects.py`) a voliteľné AI.
- `audamix/main.py` — samostatné príkazové rozhranie, napr. `python -m audamix.main info vstup.wav`.
- `tests/` — testy GUI, efektov a audio toku.

Rozhodnutia a hranice implementácie sú v [ASSUMPTIONS.md](ASSUMPTIONS.md), [OMISSIONS.md](OMISSIONS.md) a [VERIFICATION.md](VERIFICATION.md); stav kódu opisuje [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Testy

Pri každom pushi na `main` a pri pull requeste ich spustí GitHub Actions (`.github/workflows/tests.yml`), bez AI balíkov.

Projekt nie je nainštalovaný ako balík, preto treba pri testoch nastaviť `PYTHONPATH=src:.` (bez toho zlyhá import piatich testovacích súborov).

```bash
python -m pip install pytest pytest-qt ruff mypy
QT_QPA_PLATFORM=offscreen PYTHONPATH=src:. python -m pytest tests -q
QT_QPA_PLATFORM=offscreen PYTHONPATH=src:. python tests/manual_frontend_smoke.py
ruff check .
mypy
```

Bez zobrazovača použite `QT_QPA_PLATFORM=offscreen`; skutočné prehrávanie potom neoveríte, pretože chýba audio zariadenie. Pri `classical_denoise` stavový riadok upozorní, že bez profilu šumu jadro používa jednoduchý mediánový filter.
