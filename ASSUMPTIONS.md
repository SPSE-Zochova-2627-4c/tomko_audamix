# Predpoklady

Pôvodné zadanie frontendu obsahovalo prázdne sekcie pre kontext, špecifikáciu a zoznam funkcií. Pri rozsahu som vychádzal zo súboru `SPEC.md`, existujúceho audio jadra a následnej požiadavky na priamy štart zo súboru.

- Aplikácia má jednu lokálnu mono alebo stereo stopu. Viacstopový model neexistuje.
- `python audamix.py` z koreňa repozitára je hlavný vstupný bod. Závislosti sa inštalujú z `audamix/requirements.txt`; nie je potrebné inštalovať projekt ako balík.
- GUI ponúka Open, Save as new file, Play/Pause/Stop, nahrávanie z mikrofónu, presun na začiatok/koniec, výber kurzorom a myšou, zoom (aj frekvenčný pri spektrograme), Volume a Balance, efekty, AI efekty, Undo/Redo, labely, tmavú a svetlú tému a nastavenia. Okno nemá menu: akcie sú v paneli s ikonami a v postrannom paneli s kartami v jednoduchom jazyku (rozhodnutie z 15. 12. 2026, rozhranie pre začiatočníkov).
- Efekty sa aplikujú na označený úsek, alebo na celú stopu, ak nie je nič označené. Efekt, ktorý by zmenil dĺžku výberu, sa neaplikuje.
- Priebeh počíta najviac 2048 peak/RMS blokov na kanál pri načítaní alebo úprave. Je to kompromis medzi detailom a rýchlosťou kreslenia.
- Náhľad sa pri prehrávaní renderuje ako dočasný WAV. Volume (násobok 0 až 2) a Balance ovplyvňujú náhľad aj export. Mute a Solo boli odstránené, pretože pri jednej stope nedávajú zmysel (Solo nič nemenilo a Mute je to isté ako hlasitosť 0).
- Gain efekt používa dB, posuvník Volume násobok 0 až 2. Balance pri stereu tlmí protiľahlý kanál; pri mono nemá účinok.
- Efekty bežia v `QThread`, aby okno zostalo responzívne. Počas operácie sú konfliktné akcie vypnuté a okno sa dá zavrieť po dokončení.
- AI závislosti sú voliteľné; chýbajúci model sa oznámi chybou. `declip` je presný názov operácie a rekonštrukcia je odhad.
- Tmavá téma je predvolená. `QSettings` ukladá geometriu a veľkosť okna, tému, výstupné zariadenie, formát exportu, rýchlosť AI efektov, počet krokov undo, posledný priečinok a naposledy použité parametre efektov (kroky AI efektov určuje nastavenie rýchlosti, nie uložená hodnota).
- Change Speed a Change Tempo menia dĺžku: na výbere nahradia úsek kratším alebo dlhším, švy sa vyhladia a labely sa posunú (labely vo výbere sa úmerne preškálujú). Change Tempo používa vlastný time-stretch WSOLA bez nových závislostí; pri veľkých zmenách (mimo 0,5–2×) kvalita klesá. Change Pitch zachová dĺžku.
- História undo je obmedzená (predvolene 20 krokov, nastaviteľné), každý krok drží iba zmenený úsek audia a spolu najviac 2 GB.
- AI efekty bežia na CPU, ak nie je GPU; sú vtedy pomalé a po spustení sa dajú zrušiť tlačidlom Cancel (hák pred každou vrstvou PyTorch modelu); načítavanie modelu sa prerušiť nedá. Predvolená rýchlosť je preto Fast.
