# Architektúra a implementovaný stav

Tento dokument opisuje aktuálny kód v repozitári, nie cieľový stav zo `SPEC.md`. Qt rozhranie používa existujúcu dátovú a DSP vrstvu cez adaptéry; AI zostáva voliteľné.

## Tok skutočného audia

```text
lokálny súbor
  → AudioData.load (SoundFile + NumPy pole)
  → SignalProcessor alebo AudioAI
  → nový AudioData s metadátami
  → AudioData.save (SoundFile)
```

`audamix/data/audio_data.py` načíta mono ako 1D pole a viackanálové audio ako pole `(frames, channels)`. Uchová názov, frekvenciu, počet kanálov, formát, subtype, dostupnú bitovú hĺbku a trvanie. Bez požiadavky na normalizáciu ponechá pôvodnú úroveň. `get_peak`, `get_rms` a `get_dr` poskytujú základné metriky. `save` zapíše aktuálne vzorky; predvolený formát určuje prípona výstupu, voliteľne aj `subtype` (kódovanie) a `tags`. Textové tagy (`TAG_KEYS`) sa pri načítaní uložia do `metadata["tags"]`, prežijú úpravy aj undo a pri zápise sa vynechajú tie, ktoré formát neukladá (`TAG_SUPPORT`, zistené zápisom a spätným čítaním).

`audamix/dsp/signal_processor.py` berie `AudioData` a vracia nový objekt bez zmeny vstupu. Gain je násobok amplitúdy. Low-pass a high-pass používajú Hz; band-pass vytvorí interval okolo stredu podľa Q. Vetva `peaking` používa rezonančný `iirpeak`, teda nejde o plnohodnotný parametrický EQ s nastaviteľným gainom. Filtre pracujú po kanáloch. Pri prekročení peaku 1.0 sa výsledok zníži a Python vydá varovanie. Klasické odšumenie bez dodaného profilu šumu používa opakovaný mediánový filter; s profilom používa STFT a frekvenčné potlačenie. Je to jednoduchá implementácia, nie produkčný odšumovač.

`audamix/ai/audio_ai.py` poskytuje `AudioAI.denoise` cez lokálne predtrénovaný DeepFilterNet3 a `AudioAI.declip` cez voliteľný VoiceFixer. Konvertuje rozloženie kanálov, podľa potreby prevzorkuje a po spracovaní obnoví pôvodný počet vzoriek a metadáta. AI denoise je určený najmä na reč. Parametre `threshold`, `strength` a `confidence` zostali v API, ale model ich v súčasnosti nepoužíva. VoiceFixer nie je povinnou závislosťou; bez neho sa declip odmietne. Kvalita výsledku nie je vypočúvaním overená. `declip` ohlási tvar výstupu VoiceFixeru `(1, vzorky)` na kanál a zarovná ho na pôvodnú dĺžku (oprava z 15. 12. 2026). Základné CLI načítava AI modul až pri AI operácii, takže `requirements.txt` nevyžaduje Torch ani Rust; voliteľné závislosti sú v `requirements.txt`.

`audamix/main.py` je CLI pre `info`, `edit`, `process`, `batch`, `generate-silence` a `demo`. `edit` vypisuje údaje, nemá interaktívne ovládanie. `process` reťazí AI denoise, declip, filter a hlasitosť v tomto poradí. `--cutoff` je frekvencia v Hz. `batch` prejde podporované prípony v adresári. Chyby sa vypíšu a vrátia nenulový kód. Vstup sa nesmie zapísať na tú istú cestu ako výstup.

## Tok desktopovej aplikácie

```text
python audamix.py → QApplication → MainWindow
QAction / myš / klávesnica → ProjectModel / Transport (protokoly)
→ AudioProject (AudioData + SignalProcessor) / AudioTransport (Qt Multimedia)
→ TrackSnapshot / QPainter alebo dočasný WAV / QMediaPlayer
```

`src/audamix_frontend/model.py` definuje protokoly a izolované stuby. Predvolená aplikácia používa `real_backend.py`: `AudioProject` dekóduje lokálny súbor, uchováva históriu pre undo, vytvára peak/RMS dáta pre každý kanál, volá DSP alebo voliteľný AI model a exportuje výsledok. `AudioTransport` vytvára Qt Multimedia prehrávač až pri prvom prehratí a hrá náhľadový WAV. `set_controls(gain, pan)` mení hlasitosť a vyváženie náhľadu aj exportu. História undo je obmedzená na `set_undo_limit` krokov (predvolene 20, `MAX_UNDO_STEPS`), a jej pamäť na 2 GB (posledný krok ostáva vždy). `apply_effect` je rozdelená na `_run_effect` (spustí efekt, odmietnutie je výnimka `effects.EffectRefused` s hláškou pre používateľa), `_place` (vloží výsledok do výberu s prelínaním okrajov) a `_handle_clipping` (režim orezania: limit, zníženie, zrušenie). Porovnanie (`set_compare`) ukáže a prehrá stav spred poslednej zmeny audia (`History.before_last_change`): `_shown()` vráti buď ten, alebo aktuálny stav, a číta z neho priebeh, spektrogram, náhľad aj merač. História ani export sa tým nemenia. Priebeh, spektrogram a dva posledné náhľadové súbory ostávajú uložené pre obe verzie, takže prepínanie nič nepočíta znova.

`export_dialog.py` obsahuje `ExportDialog` (cesta, typ súboru, kódovanie, vzorkovacia frekvencia, kanály, tagy); `AudioProject.export_file(path, ExportOptions)` prevedie kanály a frekvenciu (`editing.convert_format`) a zapíše tagy. Opus ponúka len frekvencie, ktoré kodér prijíma (8, 12, 16, 24, 48 kHz). Tagy sa upravujú v podriadenom dialógu `MetadataDialog` (tlačidlo Edit metadata). Typ „Custom (FFmpeg)“ používa `audamix/data/ffmpeg_export.py`: zvuk sa zapíše do dočasného WAV a spustí sa `ffmpeg` (zoznam argumentov, nie shell) s predvoľbou kodeku, bit rate a voľbami používateľa; tagy idú cez `-metadata`. FFmpeg je voliteľný a bez neho je voľba v dialógu vypnutá.

`window.py` vytvára `QMainWindow`, zdieľané `QAction` objekty (majú klávesové skratky, takže fungujú aj bez menu), dialógy a stavový riadok. Okno nemá menu. Rozloženie tvorí horný panel (Open, Save as new file, Settings), panel s ikonami a postranný panel s priebehom. Efekty spúšťa v `QThread` s indikátorom priebehu. Počas efektu blokuje konfliktné akcie a zatvorenie okna. `QSettings` ukladá geometriu a veľkosť okna, tému, výstupné zariadenie, formát exportu, rýchlosť AI efektov (`AI_SPEEDS` v `dialogs.py` určuje kroky AI Dereverb a Bandwidth), počet krokov undo, posledný priečinok a naposledy použité parametre efektov.

`recorder.py` (`Recorder`) nahráva z mikrofónu cez `QAudioSource` vo formáte, ktorý zariadenie uprednostňuje (najviac dva kanály), a drží dáta v pamäti v triede `GrowingWave` (`wave_data.py`), ktorá pri každom prírastku dopočíta iba nové bloky prehľadu, takže priebeh sa dá kresliť naživo aj pri dlhej nahrávke (`MainWindow._show_recording`). Časovač okna z neho číta úroveň, čas a to, či sa mikrofón sám neodpojil (signál `stateChanged` sa v PySide nedá doručiť do Pythonu). `AudioProject.add_recording` nahrávku prevedie na frekvenciu a kanály stopy a vloží ju ako jeden krok histórie, bez otvorenej stopy vytvorí novú. Počas nahrávania sú ostatné akcie vypnuté.

`toolbar.py` skladá panel s ikonami zo skupín (prehrávanie, úpravy výberu, Undo/Redo/Compare, zoom). Ikony sa kreslia v kóde z jednoduchých tvarov v mriežke 24×24 (bez obrázkov), prefarbujú sa podľa témy a každé tlačidlo zrkadlí jeden `QAction`. `sidebar.py` vytvára záložky Effects a Add. Efekty sú tlačidlá iba s ikonou (`Card`, a `MenuCard` s ponukou pre „Remove hiss“ a „Normalize“); text sa zobrazí po prejdení myšou. Sekcie sa dajú zbaliť (`SectionToggle`); po spustení je otvorená iba „Quick fixes“. Ikony sú súbory SVG v `resources/effects/` pomenované podľa akcie, takže nový efekt v `SPECS` potrebuje aj svoj súbor. Záložka Add má textové karty (`TextCard`). Texty sú v slovníku `PLAIN`.

`widgets.py` obsahuje `ViewState` na prevod času a pixelov, `TimelineRuler`, `WaveformView` a `SelectionBar`. Časová os prispôsobí hustotu značiek zoomu. Waveform a časová os vytvoria `QPixmap` pri zmene veľkosti, dát, témy či zoomu; bežný `paintEvent` kreslí cache, výber a playhead. Výber vzniká kliknutím/ťahaním. Koliesko posúva, Ctrl + koliesko približuje okolo kurzora. Stereo kanály sú zobrazené oddelene. Pri spektrograme je zvislá os lineárna. Ľavá lišta (`AXIS_WIDTH`) kreslí zvislú os v oboch zobrazeniach (`scale_ticks` vyberie okrúhle hodnoty s odstupom aspoň 30 px) a ovláda zvislý zoom: `amplitude_range` pre priebeh a `frequency_range` pre spektrogram, spoločné pre všetky kanály. Výpočet rozsahu okolo kurzora robí `zoom_span`.

Vzorky sú uložené ako 32-bitové desatinné čísla (16 a 24-bitové súbory sa tým zachovajú presne), efekty počítajú v 64 bitoch. `history.py` (`History`) si pri každom kroku pamätá iba zmenený úsek: porovná začiatok a koniec starého a nového audia a uloží to, čo sa líši. Krátky efekt alebo strih tak zaberie len toľko, koľko má upravený úsek, efekt na celej stope jednu 32-bitovú kópiu.

`wave_data.py` (`WaveData`) dáva pre každý stĺpec obrázka najnižšiu a najvyššiu hodnotu a RMS. Pri oddialení číta prehľad po 256 vzorkách, pri priblížení priamo vzorky. Pri menej ako jednej vzorke na pixel kreslí `WaveformView` lomenú čiaru. Spektrogram má prehľad celej stopy a po 80 ms bez pohybu sa pre viditeľný úsek dopočíta presný obrázok (`editing.spectrogram_part`).

`AudioProject.unsaved()` porovnáva aktuálne audio a poznámky s posledným uloženým stavom, takže po vrátení všetkých krokov sa projekt nepovažuje za zmenený. `MainWindow._may_discard()` sa volá pred každou akciou, ktorá by stopu zahodila.

`theme.py` drží farby tmavej aj svetlej témy, nastavuje `QPalette` a dopĺňa hodnoty do `resources/dark.qss`. Súbor QSS slúži ako spoločná šablóna aj pre svetlú tému; názov súboru je historický. Používané farby widgetov pochádzajú z `theme.py`.

## Efekty ako v Audacity

`audamix/dsp/effects.py` obsahuje čisté funkcie `f(samples, rate, **parametre)` a tabuľku `SPECS` (názov, skupina v menu, parametre s rozsahom a predvolenou hodnotou). Karty v postrannom paneli a dialóg `EffectDialog` sa generujú z tejto tabuľky, takže nový efekt stačí pridať na jedno miesto. `apply_effect` overí rozsahy parametrov, a `AudioProject.apply_effect` výsledok prevedie cez `SignalProcessor.from_samples` (kontrola konečných hodnôt a zníženie úrovne pri preorezaní). Kompresor a limiter používajú obálku s krátkym predstihom (kĺzavé minimum) a vyhladenie zisku, noise gate drží otvorenie po dobu release. Phaser a Wahwah prechádzajú bankou pevných filtrov a plynulo prelievajú ich výstupy podľa LFO, čím sa vyhnú klikaniu pri zmene koeficientov. Echo skracuje dozvuk na pôvodnú dĺžku zvuku.

## Úpravy, labely a analýza

`audamix/dsp/editing.py` obsahuje čisté NumPy funkcie (mazanie, vkladanie, ticho, fade, prevod schránky na rate/kanály, generátory, štatistiky, spektrogram). `AudioProject.edit` pripraví vstup (`_Edit`: vzorky, labely, výber), `_run_edit` vyberie metódu pre danú úpravu (`_remove`, `_trim`, `_silence`, `_fade`, `_paste`, `_generate`) a výsledok sa uloží ako jeden krok histórie. Pri mazaní a vkladaní sa časy labelov posúvajú. História undo aj redo ukladá dvojice (audio, labely). Švy po mazaní, vkladaní a zhodení na ticho sa vyhladzujú 3 ms prechodom cez nulu (`smooth_join`), inak by skok vo vlne bol počuteľný ako kliknutie. `apply_effect` pri zadanom `start`/`end` spracuje iba výrez a vráti ho späť; ak efekt zmení dĺžku výrezu, nič sa neaplikuje. `level_at` počíta peak pre `LevelMeter`, `spectrogram` vracia obrázok `uint8` cachovaný podľa revízie. `AudioTransport.set_output_device` prepína `QAudioOutput` podľa ID zariadenia z `QMediaDevices`.

## Výber a ihla (správanie ako v Audacity)

Klik umiestni kurzor a zruší výber, ťahanie vyberá v oboch smeroch, okraje výberu možno chytiť a posúvať, Shift+klik rozšíri výber od vzdialenejšieho okraja, dvojklik vyberie celú stopu a ťahanie za okraj widgetu posúva zobrazenie. Ako v Audacity existujú dve nezávislé „ihly“: **editačný kurzor** (tenká čiara na mieste kliknutia, resp. okraje výberu; zostáva na mieste, odkiaľ sa začína prehrávať a kde sa vykonávajú úpravy) a **zelený playhead**, ktorý existuje len počas prehrávania alebo pauzy a pohybuje sa sám. Klik do priebehu počas prehrávania posunie iba kurzor; klik alebo ťahanie po pravítku posunie kurzor a pri prehrávaní aj playhead (v pravítku je trojuholníková značka playheadu a pás výberu). Space prepína Play/Stop; Play začína na kurzore (alebo na začiatku výberu) a Stop playhead skryje bez zmeny kurzora. Šípky posúvajú kurzor, Shift+šípky rozširujú, Ctrl+Shift+šípky zužujú výber, Shift+Home/End vyberie po začiatok/koniec, Home/End presunie kurzor (počas prehrávania aj playhead), Shift+Space spustí jednorazové opakované prehrávanie.

## Ovládanie a klávesy

| Akcia | Skratka |
|---|---|
| Otvoriť / exportovať | Ctrl+O / Ctrl+Shift+E |
| Undo | Ctrl+Z |
| Porovnať so stavom pred poslednou zmenou | B |
| Vybrať všetko / zrušiť výber | Ctrl+A / Esc |
| Priblížiť / oddialiť | Ctrl+1 / Ctrl+3 |
| Prispôsobiť výber / projekt | Ctrl+E / Ctrl+F |
| Play/stop / pause | Space / P |
| Začiatok / koniec | Home / End |

Ďalšie skratky: Redo Ctrl+Y, Cut/Copy/Paste Ctrl+X/C/V, Delete, Trim Ctrl+T, Silence Ctrl+L, Add Label Ctrl+B, Statistics Ctrl+I, Spectrogram Ctrl+Shift+S, Loop Shift+L, Settings Ctrl+,. Nahrávanie z mikrofónu R. Akcie sa vypnú, keď bez načítanej stopy alebo výberu nedávajú zmysel. Volume a Balance ovplyvňujú náhľad aj export.

## Testy a známe hranice

`tests/test_audio_workflow.py` overuje jadro a CLI. `tests/test_frontend.py` testuje GUI, zoom, QSettings, reálny gain, undo, export a nastavenia. Ostatné súbory pokrývajú efekty, strih, spektrogram, AI efekty (s falošnými modelmi aj s reálnymi, ak sú nainštalované). `tests/manual_frontend_smoke.py` spúšťa offscreen GUI s platným WAV. Aktuálne príkazy a výsledky sú v `VERIFICATION.md`.

Skutočné prehrávanie cez systémové zariadenie nie je v headless prostredí overené. GUI spracúva iba jednu stopu. Spustený AI efekt zruší tlačidlo Cancel (`cancel_effect`, udalosť `audamix.ai.chunking.cancel`), počas behu modelu ho zastaví hák pred každou vrstvou (`chunking.interruptible`), `Cancelled` je `BaseException`, aby ho knižnice nezachytili.

## AI efekty (skupina AI repair)

- `audamix/dsp/effects.py`: skupina `AI_GROUP`, výnimka `EffectNotice` (hlásenia do stavového riadku), `is_ai_effect()`. Registrované AI efekty: `ai_denoise`, `ai_dereverb`, `vad_gate`, `ai_isolate`, `ai_bandwidth`, `ai_declip`. Pole `EffectSpec.warning` je upozornenie, ktoré musí používateľ pred spustením potvrdiť (AI Declip ničí hudbu). Importy Torche sú len vo vnútri funkcií, takže modul funguje bez Torche.
- `audamix/ai/model_cache.py`: jedna načítaná inštancia na názov modelu (`get`, `put`, `clear`), chránená zámkom, lebo efekty bežia vo vlákne. Neúspešné načítanie sa neukladá.
- `audamix/ai/audio_ai.py`: `shared()` vracia jednu zdieľanú inštanciu `AudioAI` (DeepFilterNet, VoiceFixer). `denoise_samples()` vracia výstup modelu bez orezania.
- `audamix/ai/dereverb.py`: SGMSE+ (`SgmseDereverb`), checkpoint z `AUDAMIX_DEREVERB_CKPT`, zariadenie GPU ak je dostupné, dlhé vstupy po segmentoch.
- `audamix/ai/chunking.py`: `chunked()` spracúva signál po prekrývajúcich sa segmentoch s lineárnym prelínaním (bez Torche).
- `audamix/ai/vad.py`: pravdepodobnosť reči na 512-vzorkových rámcoch pri 16 kHz (Silero VAD).
- `real_backend.apply_effect`: AI efekty dostanú kontext pred aj za výberom (0,5 s), výstup sa orežie na výber, na hrany sa aplikuje 10 ms prelínanie a výstup sa spracuje podľa režimu orezania (limit / zníženie / zrušiť).

Pozri `docs/AI_EFFECTS_SPEC.md` (správanie) a `docs/AI_EFFECTS_PHASES.md` (postup a stav fáz).

- **Fáza 2:** `ai_isolate` (AI Source Isolation) používa HTDemucs cez `AudioAI.isolate_samples()` a model z cache `htdemucs`; stopa sa vyberá podľa názvu v modeli. Parameter `Param(kind="choice", labels=...)` je v registri a v `EffectDialog` ako rozbaľovací zoznam.
