# Vedome vynechané funkcie

Implementované z pôvodného zoznamu: strih (Cut/Delete/Trim), Copy/Paste, Silence, Redo, loop, efekty iba na označenom úseku, Fade In/Out, Generate (tón, ticho, šum), Analyze (štatistiky), spektrogram, label track, playback meter, export MP3 a výber výstupného zariadenia, Settings (téma, výstupné zariadenie, formát exportu, rýchlosť AI efektov, počet krokov undo, About) a 15 efektov ako v Audacity (Normalize, Compressor, Limiter, Noise Gate, Bass and Treble, Parametric EQ, Notch, Echo, Phaser, Wahwah, Tremolo, Distortion, Invert, Reverse).

| Funkcia | Dôvod |
|---|---|
| Viac stôp, MIDI | Dátový model GUI uchováva jednu audio stopu; MIDI nie je v `SPEC.md`. |
| Nahrávanie počas prehrávania (overdub) | Nahrávanie z mikrofónu existuje, ale nová nahrávka sa vkladá do jedinej stopy, nie popri nej. |
| Envelope/draw nástroj | Nahradený Fade In/Out; voľné kreslenie obálky ani vzoriek nie je implementované. |
| Paulstretch, Truncate Silence, Repeat | Zatiaľ nepridané; Change Speed, Tempo a Pitch už existujú (15. 12. 2026). |
| Plugin manager, macros, scripting | Špecifikácia neobsahuje pluginový ani automatizačný systém. |
| Cloud/sync, audio.com, rozsiahle nastavenia | Projekt spracúva lokálne súbory; Settings obsahujú iba tému, výstupné zariadenie, formát exportu, rýchlosť AI efektov, počet krokov undo a About. |
| Mute, Solo, zbalenie stopy, nástroj Zoom a nástroj Výber, menu | Odstránené 15. 12. 2026: pri jednej stope nemali zmysel alebo boli po novom rozhraní nedostupné. Zoom ostáva cez ikony a Ctrl + koliesko. |

Ďalšie hranice: labely sa neexportujú do audio súboru (exportovať ich možno samostatne ako text); zrušenie AI efektu sa počas načítavania modelu prejaví až po načítaní; stereo schránka sa pri vložení do mono stopy zmieša na mono; história undo/redo je v pamäti a drží zmenené úseky audia; je obmedzená na nastavený počet krokov (predvolene 20) a 2 GB, starší krok sa zahodí.

Custom export (M4A, WMA, AC-3 …) vyžaduje voliteľný program FFmpeg; bez neho je voľba vypnutá. AI denoise vyžaduje voliteľný DeepFilterNet; declip vyžaduje voliteľný VoiceFixer a jeho model. Bez nich príslušné akcie zlyhajú so správou a nenechajú zmenené audio.

## Licencie AI modelov (kontrola 1. 12. 2026)

Krok 0.1 z `docs/AI_EFFECTS_PHASES.md`. Zdrojom sú licenčné súbory, README, stránky na PyPI a karty modelov na Hugging Face, prečítané 1. 12. 2026 (odkazy nižšie). Kód a váhy (natrénovaný model) môžu mať rôzne licencie, preto sú uvedené zvlášť. „Neuvedená“ znamená, že licenciu váh žiadna z prečítaných stránok neuvádza; nie je to potvrdenie, že je voľná.

Plánované použitie: súkromný, nekomerčný školský projekt. Váhy sa sťahujú pri prvom spustení alebo ručne a **nepridávajú sa do repozitára**.

### Výsledok

| Model (efekt) | Licencia kódu | Licencia váh | Verdikt pre plánované použitie |
|---|---|---|---|
| DeepFilterNet3 (`ai_denoise`, už sa používa) | MIT alebo Apache-2.0 | MIT alebo Apache-2.0 (README: „All code and model weights in this repository are dual-licensed“) | Áno |
| Silero VAD (`vad_gate`) | MIT | Neuvedená zvlášť; váhy sú súčasťou balíka pod MIT | Áno |
| HTDemucs (`ai_isolate`) | MIT | Neuvedená | Áno pre súkromné použitie; pri komerčnom alebo verejnom šírení znova overiť |
| SGMSE+ (`ai_dereverb`) | MIT | Neuvedená | Podmienečne: licenčne áno, technicky problematické (pozri nižšie) |
| AudioSR (`ai_bandwidth`) | MIT | `audiosr_basic`: Apache-2.0; `audiosr_speech`: neuvedená | Áno pre `audiosr_basic`; technicky problematické (pozri nižšie) |
| VoiceFixer (`ai_declip`, už sa používa) | MIT | Neuvedená | Áno pre súkromné použitie |

Žiadna z licencií nezakazuje plánované použitie. Žiadny model nemá licenciu „non-commercial“ ani „research only“ uvedenú v prečítaných zdrojoch. Pozor: iné modely firmy Silero (repozitár `silero-models`, napr. TTS) sú pod CC BY-NC; netýka sa to Silero VAD.

### Pravidlá, ktoré z toho vyplývajú

- Váhy ani testovacie nahrávky sa nedávajú do repozitára; pri modeloch s neuvedenou licenciou váh (HTDemucs, SGMSE+, VoiceFixer, AudioSR speech) by sa nesmeli ani ďalej šíriť.
- V `README.md` a v dokumentácii práce sa uvedú autori a citácie použitých modelov (zoznam nižšie). Licencie to vyžadujú (MIT a Apache-2.0 požadujú zachovať upozornenie o autorských právach) a autori o citáciu žiadajú.
- Ak by sa Audamix mal niekedy predávať alebo verejne šíriť s modelmi, licencie s neuvedenými váhami treba overiť znova (napr. otázkou autorom).

### Podrobnosti po modeloch

**DeepFilterNet3**
- Kód aj váhy: MIT alebo Apache-2.0 podľa výberu. PyPI uvádza len MIT.
- Váhy: archívy v priečinku `models/` repozitára; balík na PyPI ich neobsahuje a sťahuje ich za behu (kam presne, stránky neuvádzajú).
- Tréningové dáta: nepomenované. Vstup: 48 kHz (Audamix prevzorkuje).
- Verzia: 0.5.6 (31. 8. 2023), už pripnutá v `audamix/requirements.txt`. Odvtedy žiadne nové vydanie.
- Citácia: Schröter a kol., „DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement“, INTERSPEECH 2023.
- Zdroje: https://github.com/Rikorose/DeepFilterNet, https://pypi.org/project/deepfilternet/

**Silero VAD**
- Kód: MIT („Published under permissive license (MIT)“). Odznak v README má alternatívny text „CC BY-NC 4.0“, ale zobrazená licencia, súbor LICENSE aj PyPI uvádzajú MIT; ide o chybu v značkovaní.
- Váhy: súčasť balíka (`silero_vad.jit`, približne 2 MB), nič sa nesťahuje. Samostatná licencia váh nie je uvedená.
- Tréningové dáta: nezverejnené („over 6000 languages“).
- Verzia na pripnutie: 6.3 (23. 11. 2026), projekt sa udržiava. Vyžaduje `torch>=1.12.0`.
- Vstup: mono, 8 kHz alebo 16 kHz, model si pamätá stav medzi blokmi (`reset_states()`). **Veľkosť bloku 512 vzoriek pri 16 kHz, ktorú predpokladá špecifikácia (§3.3), zdroje nepotvrdili**; overí sa pri implementácii.
- Citácia: Silero Team, „Silero VAD“ (BibTeX v README).
- Zdroje: https://github.com/snakers4/silero-vad, https://pypi.org/project/silero-vad/

**HTDemucs**
- Kód: MIT (Meta Platforms). Licencia váh nie je nikde uvedená.
- Váhy: sťahujú sa automaticky z `https://dl.fbaipublicfiles.com/demucs/`. Model `htdemucs` je natrénovaný na MUSDB18-HQ a ďalších 800 skladbách, ktoré nie sú pomenované; ich práva nie sú uvedené.
- Pôvodný repozitár je od 1. 1. 2025 archivovaný, pokračuje fork https://github.com/adefossez/demucs (tiež už nie je aktívne vyvíjaný). Verzia na PyPI: 4.1.0 (11. 7. 2026), vyžaduje Python 3.10+.
- Vstup a výstup: ľubovoľný formát a vzorkovacia frekvencia (prevzorkuje sa), výstup sú štyri stereo stopy pri 44,1 kHz. Segment modelu je najviac 7,8 s; dlhšie nahrávky delí knižnica sama.
- Citácia: Rouard, Massa, Défossez, „Hybrid Transformers for Music Source Separation“, ICASSP 2023.
- Zdroje: https://github.com/facebookresearch/demucs, https://pypi.org/project/demucs/

**SGMSE+ (dereverb)**
- Kód: MIT (Universität Hamburg). Licencia checkpointov nie je uvedená.
- Váhy: ručné stiahnutie z Google Drive alebo zo servera univerzity, cesta sa zadáva ručne.
- Checkpointy na dereverb: WSJ0-REVERB (16 kHz) a EARS-Reverb (48 kHz). WSJ0 je korpus distribuovaný cez LDC pod vlastnou licenciou; licencie datasetov sa v tejto kontrole neoverovali. Odporúčanie: použiť checkpoint EARS-Reverb (48 kHz, bližšie k bežným nahrávkam).
- Balík `sgmse` na PyPI: 0.1.2 (25. 10. 2024). Autori testovali iba Python 3.11 a pripínajú `torch==2.2.0`, `numpy<2.0`, `pytorch-lightning==2.1.4`.
- **Technické riziko:** je to difúzny model (desiatky krokov na nahrávku), takže na CPU pravdepodobne nesplní cieľ ≤ 2× reálny čas (§2.8). Treba to zmerať vo fáze 1C; ak bude príliš pomalý, treba hľadať iný model na dereverb.
- Citácia: Richter a kol., „Speech Enhancement and Dereverberation with Diffusion-based Generative Models“, IEEE/ACM TASLP 31, 2023.
- Zdroj: https://github.com/sp-uhh/sgmse

**AudioSR**
- Kód: MIT. Váhy `haoheliu/audiosr_basic` na Hugging Face: Apache-2.0. Váhy `audiosr_speech` licenciu ani kartu modelu nemajú, preto sa nepoužijú.
- Váhy: sťahujú sa automaticky do medzipamäte Hugging Face, `audiosr_basic` má **6,18 GB**.
- Tréningové dáta: neuvedené.
- Verzia na PyPI: 0.0.7 (5. 2. 2024). Repozitár pripína `torch==2.0.1+cu118`, `transformers==4.30.2` a `diffusers` z gitu.
- **Technické riziko:** spracuje iba prvý kanál (stereo by sa muselo spracovať po kanáloch), odporúča úseky do 5,12 s (pri viac ako 10,24 s varuje), volá externý `ffmpeg` a je to tiež difúzny model. Jeho závislosti sa nezhodujú so SGMSE+ (iná verzia Torch), takže obidva v jednom prostredí pravdepodobne nepôjdu.
- Citácia: Liu a kol., „AudioSR: Versatile Audio Super-Resolution at Scale“, ICASSP 2024.
- Zdroje: https://github.com/haoheliu/versatile_audio_super_resolution, https://huggingface.co/haoheliu/audiosr_basic

**VoiceFixer**
- Kód: MIT. Licencia váh nie je uvedená.
- Váhy: sťahujú sa automaticky do `~/.cache/voicefixer/` (dva checkpointy), alternatívne ručne.
- Verzia na PyPI: 0.1.3 (12. 11. 2023), projekt je neaktívny.
- Citácia: Liu a kol., „VoiceFixer: Toward General Speech Restoration With Neural Vocoder“, arXiv:2109.13731, 2021.
- Zdroj: https://github.com/haoheliu/voicefixer

### Čo táto kontrola neoverila

- Licencie tréningových datasetov (WSJ0, EARS, MUSDB18-HQ, 800 skladieb Demucsu, dáta AudioSR).
- Veľkosť bloku Silero VAD a miesto, kam DeepFilterNet a Demucs ukladajú stiahnuté váhy.
- Či sa balíky dajú nainštalovať spolu do `.venv-ai`; to sa ukáže v kroku 0.2.

## Prostredie `.venv-ai` (1. 12. 2026)

*Aktualizácia 15. 12. 2026: dnes existuje iba jedno prostredie `.venv` (Python 3.11, vrátane AI balíkov); názov `.venv-ai` v zázname nižšie je historický a pochádza z iného počítača.*

Vytvorené podľa kroku 0.2 z `docs/AI_EFFECTS_PHASES.md`. Interpreter: Python 3.14.10 (jediný dostupný). Nainštalované verzie: torch 2.15.0, torchaudio 2.11.1, deepfilternet 0.5.6 (pripnutá), numpy 1.26.4, PySide6 6.12.1.

- `torchaudio` 2.11 už neobsahuje modul `torchaudio.backend`, ktorý DeepFilterNet 0.5.6 importuje. Projekt to rieši kompatibilnou vrstvou `AudioAI._install_torchaudio_metadata_compat()`; DeepFilterNet sa tým načíta a funguje (overené: načítanie 0,7 s, 2-sekundový testovací signál prejde s rovnakým tvarom a konečnými hodnotami, pomer reálny čas ≈ 0,5 vrátane prvého behu).
- Riziko: `requirements.txt` nepinuje torch, takže pri novej inštalácii sa môže nainštalovať verzia, ktorá s DeepFilterNet nebude fungovať. Odporúčanie: po ďalšej kontrole pripnúť torch a torchaudio na kombináciu, s ktorou sa DeepFilterNet 0.5.6 oficiálne testoval.
- `.venv-ai` je nainštalovaný v editovateľnom režime (`pip install -e .`), rovnako ako `.venv`, aby balík `audamix_frontend` bol importovateľný.
- Testy: v `.venv-ai` prejde celá sada (110 testov vrátane reálneho testu DeepFilterNet); v `.venv` 110 prejde a reálny test sa preskočí.

## Fáza 1C: AI Dereverb (SGMSE+), 2. 12. 2026

- **Model a váhy:** SGMSE+ s checkpointom `sgmse_ears_reverb.ckpt` (48 kHz, EARS-Reverb), stiahnutý z odkazu v README projektu `sp-uhh/sgmse` do `~/audamix-benchmarks/models/` (mimo repozitára). Súbor má 1,3 GB. Licencia váh nie je uvedená (pozri licenčný prehľad vyššie).
- **Inštalácia balíka `sgmse`:** balík 0.1.2 na PyPI je neúplný (chýba zdrojový súbor `upfirdn2d.cpp`), preto sa inštaluje z upstream zdrojov: `git clone https://github.com/sp-uhh/sgmse` a potom `pip install --no-deps <cesta>` v `.venv-ai`. Závislosti sa berú z `.venv-ai` (torch, numpy 1.26 a scipy už sú nainštalované).
- **Bezpečné načítanie checkpointu:** checkpoint je Python pickle. Pred načítaním sa obsah prehľadal bez spustenia (pickletools): obsahuje len tenzory, `OrderedDict` a triedu `sgmse.data_module.SpecsDataModule`. Načítanie prebieha s `torch.serialization.add_safe_globals([SpecsDataModule])`, takže zostáva zapnutá bezpečná štandardná kontrola PyTorch pre všetko ostatné.
- **Umiestnenie checkpointu:** premenná prostredia `AUDAMIX_DEREVERB_CKPT`; ak nie je nastavená, použije sa `~/.cache/audamix/models/sgmse_ears_reverb.ckpt`.
- **Zariadenie:** GPU (CUDA), ak je dostupné; inak CPU s upozornením v stavovom riadku. Meranie na RTX 4060 Ti (8 GB, zdieľaná s iným procesom): 1 s zvuku pri 30 krokoch 6,5× reálny čas, pri 10 krokoch 2,2×, pri 5 krokoch 1,1× (4 s zvuku). Pamäť GPU: 2,8 GB pri 4 s segmentoch. Na CPU bolo 121× reálny čas pri 30 krokoch.
- **Predvolené kroky: 5.** Parameter „Quality steps“ (3–30) je odchýlka od špecifikácie §3.2, ktorá má iba `strength`. Dôvod: pri 10 krokoch je prekročený cieľ ≤ 2× reálny čas. Kvalita pri 5 krokoch ešte nebola vypočúvaná; rozhodnutie je otvorené do vypočutia.
- **Dlhé vstupy:** spracúvajú sa v segmentoch po 4 s s prekrytím 0,5 s a lineárnym prelínaním (`audamix/ai/chunking.py`), lebo pamäť modelu rastie s dĺžkou segmentu.
- **Stav:** kód a testy sú hotové (reálny test prebehol na GPU). Poslucháčske overenie na nahrávke s ozvenou ešte nie je urobené; čaká na nahrávku od používateľa (krok 0.3).

## Fáza 1D: Speech Gate (VAD), 2. 12. 2026

- **Model:** Silero VAD 6.3 (PyPI, MIT; váhy sú v balíku, pozri licenčný prehľad). Nainštalované v `.venv-ai` cez `pip install silero-vad`. Model vyžaduje presne 512 vzoriek pri 16 kHz (32 ms); vracia pravdepodobnosť reči pre každý rámec.
- **Rozhodnutia:** mono signál pre VAD sa berie ako priemer kanálov (nie max absolútnych hodnôt ako pri `noise_gate`). Nábeh brány je pevných 5 ms, uvoľnenie je nastaviteľné (`release_ms`). Pauzy kratšie ako `hold_ms` sa nevypínajú; `hold_ms` sa rozšíri na celé rámce (ceil(hold_ms / 32)).
- **Testy:** časovanie obálky a pridržanie sa testujú s falošnou pravdepodobnosťou reči (bez modelu), vrátane prepojenia kanálov a prevzorkovania na 16 kHz. Reálny model sa overuje len na tichu a šume (nízka pravdepodobnosť).
- **Čaká na:** test útlmu pauz a zachovania reči (≥ 20 dB, zmena RMS reči < 0,5 dB) na nahrávke s rečou. Ten bude možný až s nahrávkou od používateľa (krok 0.3).

## Fáza 2: Výber zdroja a AI Source Isolation (HTDemucs), 2. 12. 2026

- **Balík:** `demucs` 4.1.0 (PyPI, MIT). Inštalovaný v `.venv-ai`; PyTorch zostal 2.15.
- **Váhy – zmena oproti licenčnej kontrole:** pri prvom použití ich `demucs` stiahne z Hugging Face repozitára `adefossez/HTDemucs` (súbor `955717e8.safetensors`, 4,0K), nie z dl.fbaipublicfiles.com, ako uvádzal predchádzajúci záznam. Karta modelu na Hugging Face **nemá licenčnú značku ani text licencie**. Licencia váh tým zostáva **neuvedená**: súkromné použitie v škole je v poriadku, váhy sa nešíria.
- **Mapovanie stop:** voľba (0 Vocals, 1 Drums, 2 Bass, 3 Other) sa mapuje podľa názvu v zozname stop modelu (`model.sources`), nie podľa pozície.
- **Zariadenie:** GPU, ak je dostupné (CUDA); inak CPU.
- **Výber (choice):** nový druh parametra `choice` s menami možností; dialóg ho zobrazí ako rozbaľovací zoznam, zapamätané hodnoty sa orezávajú na platný rozsah.
- **Výkon:** 20 s stereo na RTX 4060 Ti: 0,5 s (reálny čas ≈ 0,02; cieľ ≤ 3×). Na CPU nemerané.
- **Obmedzenia:** stereo a mono sa spracujú; modely pre viac ako dva kanály nie sú podporované (aplikácia otvára len mono a stereo).
- **Čaká na:** počúvací test (stopy sú od seba odlišné; výstup pri prekrývajúcich sa zdrojoch má artefakty) na hudobnej vzorke z kroku 0.3.

## Fáza 3: Detekcia horného pásma a AI Bandwidth Extension (AudioSR), 2. 12. 2026

- **Licencie:** kód AudioSR je MIT; váhy `haoheliu/audiosr_basic` sú na Hugging Face označené **Apache-2.0**; váhy `audiosr_speech` nemajú licenciu ani kartu modelu, preto sa **nepoužijú**.
- **Inštalácia:** balík `audiosr` 0.0.7 sa do `.venv-ai` inštaluje bez závislostí (`--no-deps`) a závislosti sa doplnili ručne (progressbar2, timm, einops, torchlibrosa, librosa, pandas, pyyaml, unidecode, phonemizer, ftfy, transformers). **Konflikt verzií:** repozitár pripína `transformers==4.30.2` a `numpy<=1.23.5`; v `.venv-ai` je nainštalovaný transformers 5.25 a numpy 1.26. Import balíka funguje, ale pri skutočnom behu modelu sa to musí overiť; ak to zlyhá, treba samostatné prostredie.
- **Váhy:** `build_model` stiahne `pytorch_model.bin` (6,18 GB) z Hugging Face pri prvom použití. **Ešte nestiahnuté** (čaká na súhlas používateľa).
- **Detekcia horného pásma (`audamix/dsp/bandwidth.py`):** Welch s oknom 4096 vzoriek (dlhšie okno, lebo krátke okno rozmaže strmý rez o ~1,5 kHz), zoskupenie do pásiem po 1 kHz, referenčná úroveň = medián pásiem 200 Hz–2 kHz, horný pás = posledné pásmo do −50 dB; rez sa spresní vo vnútri posledného pásma. Pri šume s rezom 5/8/12 kHz nájde rez s odchýlkou do ~200 Hz. Pod 3 nasledujúce pásma alebo pri rezoch bližšie ako 1 kHz od Nyquistu sa rez nehlási.
- **Nahradenie:** obsah nad rezom sa nahrádza modelom, pod rezom zostáva originál; spojenie je vo frekvenčnej doméne (nulová fáza, presná dĺžka) s prelínaním 1 kHz (`replace_above`).
- **Segmenty:** model sa volá po 5,12 s s prekrytím 0,5 s, každý kanál zvlášť.
- **Počet krokov:** predvolene 50 (AudioSR štandardne 200). Čas a kvalita pri 50 krokoch ešte **neboli zmerané**; rozhodnutie sa urobí po meraní.
- **Správanie bez pásma:** ak sa horné pásmo nenájde, efekt nič nezmení a hlási „No band limit detected; nothing changed.“ bez načítania modelu.
- **Čaká na:** stiahnutie váh, reálny test (`tests/test_bandwidth.py`, preskočený dovtedy), meranie času a počúvací test na nahrávke s obmedzeným pásmom.
