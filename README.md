# person-changer: twarz i głos na żywo (Python)

Program śledzi Twoją twarz z kamery (478 punktów, MediaPipe) i:

- podmienia ją na **inną twarz, która porusza się razem z Twoją**: uśmiecha się,
  otwiera usta, mruga i obraca głowę. Do wyboru są dwa silniki: sieć neuronowa
  (inswapper, najbardziej realistyczna) albo deformowanie zdjęcia siatką (lżejsze),
- nakłada filtry (wielkie oczy, wygładzanie skóry, szminka, pikselizacja, komiks),
- **zmienia Twój głos na żywo** na głos z nagranej próbki (kNN-VC, minuta–kilka minut nagrania).

## Instalacja: Windows + karta AMD (krok po kroku)

1. Zainstaluj **Python 3.12 (64-bit)** z python.org i zaznacz „Add python.exe to PATH”.
   Nowszy Python nie zadziała z `torch-directml`.
2. Zainstaluj [Git](https://git-scm.com) i sklonuj repo (w PowerShellu):

   ```powershell
   git clone https://github.com/ceinydO/person-changer
   cd person-changer
   py -3.12 -m venv venv
   venv\Scripts\activate
   pip install -r requirements-windows-amd.txt
   ```

   Ten plik instaluje wersje liczące na karcie przez **DirectML**:
   `onnxruntime-directml` (twarz AI) i `torch-directml` (głos).
   Nie instaluj do tego samego środowiska zwykłego `requirements.txt`, bo zwykły
   `onnxruntime` gryzie się z `onnxruntime-directml`.
3. Zaktualizuj sterownik karty (AMD Software: Adrenalin Edition).
4. Sprawdź, czy wszystko działa:

   ```powershell
   python check_gpu.py
   ```

   Pierwsze uruchomienie pobierze modele (ok. 2 GB). Powinieneś zobaczyć `DmlExecutionProvider`
   i `DirectML` oraz `[OK]` przy czasach. Przy `[!!]` skrypt podpowiada, co poprawić.
5. Do zmiany głosu w Discordzie, grach i OBS zainstaluj
   [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (rozdział niżej).

Dźwięk idzie przez sterownik **WASAPI**, wybierany automatycznie, bo domyślny MME
dokłada często 100+ ms opóźnienia.

Jeśli zmiana głosu na DirectML zgłosi błąd albo `check_gpu.py` pokaże „nie nadąża”,
masz dwie drogi:
- na nowszych Radeonach (RX 7000/9000) AMD udostępnia PyTorch z **ROCm dla Windows**
  (instrukcja na stronie AMD: „PyTorch on Windows”). Z nim program sam użyje karty
  jako `cuda` i zadziała też `--voice-half`,
- albo zwiększ blok: `--voice-block-ms 160`.

Sprawdzone na Windows 11 z kartą AMD przez DirectML (`check_gpu.py`): podmiana twarzy AI
ok. 10 ms na twarz (ok. 30 klatek/s z kamerą), zmiana głosu ok. 30 ms na blok 100 ms.

## Instalacja: inne systemy

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

- **NVIDIA:** zainstaluj PyTorch z CUDA (polecenie z pytorch.org) i `onnxruntime-gpu`.
- **Linux + AMD:** PyTorch w wersji ROCm (pytorch.org → ROCm). Program wybierze kartę sam.
- Bez karty graficznej filtry i silnik siatkowy działają, ale AI i głos na żywo będą za wolne.

## Uruchomienie

1. Wrzuć zdjęcia twarzy do `faces\` (jpg/png).
2. Opcjonalnie wrzuć próbkę głosu do `voices\` (wav, mp3, flac, ogg; nie m4a ani mp4).
3. W **każdym nowym oknie** PowerShell najpierw:

   ```powershell
   cd C:\person-changer\person-changer
   venv\Scripts\activate
   ```

   (na początku linii pojawi się `(venv)`)
4. Uruchom:

   ```powershell
   python app.py                                                  # sama twarz
   python app.py --voice voices\probka.mp3 --mic "C920"           # twarz + głos
   python voice.py --target voices\probka.mp3 --input "C920"      # sam głos, bez kamery
   ```

Mikrofon najlepiej podawać wprost (`--mic` w `app.py`, `--input` w `voice.py`): bez tego
program bierze domyślny mikrofon Windowsa, a ten potrafi się sam zmienić, gdy podłączysz
kamerę albo rozłączą się słuchawki. Wystarczy fragment nazwy; listę pokaże:

```powershell
python voice.py --list-devices
```

Nie uruchamiaj jednocześnie `voice.py` i `app.py --voice`, bo głos byłby przetwarzany dwa razy.

Inne opcje:

```powershell
python app.py --engine mesh       # silnik siatkowy zamiast AI (lżejszy)
python app.py --camera 1          # druga kamera
python app.py --width 640         # mniejsza rozdzielczość = więcej FPS
python app.py --image ja.jpg --mode swap --out wynik.jpg   # pojedyncze zdjęcie
python voice.py --target voices\probka.mp3 --file ja.wav --out test.wav  # test głosu na nagraniu
```

### Aktualizacja

W folderze projektu (`C:\person-changer\person-changer`, nie piętro wyżej):

```powershell
git pull
```

Pobrane modele, `venv`, zdjęcia i próbki zostają.

## Klawisze

| Klawisz | Działanie |
|---|---|
| `1` | bez filtra |
| `2` | siatka twarzy (podgląd śledzenia) |
| `3` | **podmiana twarzy** ze zdjęcia z `faces/` |
| `4` | zamiana twarzy dwóch osób w kadrze |
| `5` | wielkie oczy |
| `6` | wygładzanie skóry |
| `7` | szminka |
| `8` | pikselizacja twarzy |
| `9` | komiks |
| `a` | silnik podmiany: AI / siatka |
| `v` | głos: nowy / Twój |
| `n` / `p` | następna / poprzednia twarz z `faces/` |
| `m` | wnętrze ust: Twoje / wygenerowane |
| `e` | oczy: Twoje / wygenerowane |
| `c` | dopasowanie koloru i światła (silnik siatkowy) |
| `f` | ile czoła podmieniać: 0% / 25% / 50% / 100% |
| `b` | wtapianie (silnik siatkowy): miękkie / Poisson |
| `+` / `-` | siła efektu |
| `h` | ukryj/pokaż napisy |
| `s` | zapisz zrzut do `screenshots/` |
| `q` / `Esc` | wyjście |

## Podmiana twarzy

### Silnik AI (domyślny): inswapper_128

1. **ArcFace** zamienia zdjęcie źródłowe na „odcisk tożsamości”: 512 liczb opisujących,
   kim jest osoba (bez miny, pozy i światła).
2. Twoja twarz w każdej klatce jest wyrównywana do kwadratu 128×128 po 5 punktach
   z wygładzonej siatki MediaPipe.
3. **inswapper** rysuje od nowa twarz tamtej osoby z Twoją miną, pozą, kierunkiem
   wzroku i oświetleniem. Dlatego radzi sobie z obrotem głowy i z grzywką na zdjęciu
   dużo lepiej niż silnik siatkowy, a zdjęcie źródłowe nie musi być idealnie na wprost.
4. Wynik wraca na klatkę z miękką maską w kształcie twarzy i lekkim wyostrzeniem.

Ograniczenie: sieć generuje twarz 128×128 pikseli, więc przy twarzy na pół ekranu
wynik jest nieco miękki. Facefusion i podobne projekty dokładają tu osobny model
wyostrzający (GFPGAN/CodeFormer).

**Licencja:** model `inswapper_128` (InsightFace) jest tylko do użytku niekomercyjnego.

### Silnik siatkowy (`--engine mesh` albo klawisz `a`)

1. Zdjęcie źródłowe dzielimy na ~900 trójkątów (triangulacja Delaunaya z punktów MediaPipe).
2. Każdy trójkąt jest osobno dopasowany do tego samego trójkąta na Twojej twarzy
   (`facefx/swap.py`), więc nowa twarz zmienia kształt razem z Twoją mimiką.
   Trójkąty odwrócone tyłem są pomijane, jak w grafice 3D.
3. Wnętrze ust zostaje Twoje. Światło jest przenoszone z Twojej twarzy (`match_lighting`).
4. Krawędź jest wtapiana miękko albo metodą Poissona. Czoło jest przycięte, żeby włosy nie przeciekały.

Silnik siatkowy nie wymyśla niczego, czego nie ma na zdjęciu. Dlatego wymaga twarzy
na wprost, dużej (300+ px), z odsłoniętym czołem.

## Zmiana głosu (kNN-VC)

1. **WavLM** zamienia mowę na wektory, po jednym na każde 20 ms.
2. Z próbki docelowego głosu powstaje baza wektorów (minuta to ok. 3000 wektorów).
   Jest liczona raz i zapamiętywana w `models/voice/cache/`.
3. Każdy wektor Twojej mowy jest zastępowany średnią z 4 najbardziej podobnych wektorów
   z bazy: ta sama treść, złożona z kawałków docelowego głosu.
4. **HiFi-GAN** zamienia wektory z powrotem na dźwięk.

Nic nie trzeba trenować. Kod modeli pochodzi z [kNN-VC](https://github.com/bshall/knn-vc)
(licencja MIT, `voicefx/knnvc/`).

### Próbka głosu

- **Im więcej, tym lepiej:** minuta działa, ale 3–8 minut daje wyraźnie bardziej podobny
  i mniej „metaliczny” głos. Kilka plików możesz po prostu skleić w jeden.
- **Czysta mowa:** bez muzyki, echa, szumu i innych osób. Cisze są wycinane automatycznie.
- **Różnorodna mowa** (różne głoski, intonacje) jest lepsza niż jedno zdanie powtarzane.

### Opcje głosu

W `voice.py` i w `app.py` opcje są te same, ale w `app.py` mają przedrostek `voice-`:

| `voice.py` | `app.py` | Co robi | Domyślnie |
|---|---|---|---|
| `--target` | `--voice` | próbka docelowego głosu | – |
| `--input` | `--mic` | mikrofon (fragment nazwy albo numer) | domyślny Windowsa |
| `--output` | `--speaker` | wyjście, np. `"CABLE Input"` | domyślne słuchawki |
| `--block-ms` | `--voice-block-ms` | wielkość bloku: mniej = mniejsze opóźnienie | 100 |
| `--lookahead-ms` | `--voice-lookahead-ms` | podgląd w przód: więcej = lepsza jakość | 40 |
| `--k` | `--voice-k` | ilu fragmentów próbki uśredniać: więcej = gładziej | 4 |
| `--max-ref-min` | `--voice-max-ref-min` | ile minut próbki używać (0 = całość) | 8 |
| `--gate-db` | `--voice-gate-db` | bramka szumów: podnieś (np. -40) przy szumie w tle | -48 |
| `--device` | `--voice-device` | `auto`, `dml` (DirectML), `cuda`, `cpu` | auto |
| `--half` | `--voice-half` | połowiczna precyzja (tylko ROCm/CUDA) | wył. |

**Długie próbki:** z próbki dłuższej niż 8 minut program bierze równomiernie rozłożone
fragmenty odpowiadające 8 minutom. Każdy blok mowy porównywany jest z całą bazą, więc przy
24-minutowej próbce liczenie rosło z ~30 do ~80 ms na blok i dźwięk się rwał, a jakość
powyżej kilku minut prawie nie rośnie.

### Na żywo: opóźnienie

Mowa jest liczona w blokach (`voicefx/stream.py`):

```
opóźnienie ≈ blok (100 ms) + podgląd w przód (40 ms) + przenikanie (20 ms)
           + liczenie na karcie + bufor (30 ms) + karta dźwiękowa
```

Domyślnie wychodzi ok. 230–300 ms (pokazuje to linia statusu). Mniej da się uzyskać
kosztem jakości i obciążenia:

```powershell
python voice.py --target voices\probka.mp3 --block-ms 60 --lookahead-ms 20
```

Jeśli status pokazuje **„NIE NADĄŻA”** albo rośnie licznik „przerwy w dźwięku”, karta nie
zdąża policzyć bloku przed następnym. Wtedy zwiększ blok (np. `--block-ms 160`) albo skróć
próbkę (`--max-ref-min 5`).

## Discord: nowy głos i nowa twarz

### Głos: VB-CABLE

1. Pobierz **VB-CABLE Driver** z https://vb-audio.com/Cable/, rozpakuj, uruchom
   `VBCABLE_Setup_x64.exe` jako administrator → „Install Driver” → restart komputera.
2. Wyślij nowy głos do kabla:

   ```powershell
   python app.py --voice voices\probka.mp3 --mic "C920" --speaker "CABLE Input"
   ```

3. W Discordzie: **Ustawienia → Głos i wideo**
   - urządzenie wejściowe: **CABLE Output (VB-Audio Virtual Cable)**,
   - urządzenie wyjściowe: Twoje słuchawki,
   - **wyłącz** redukcję szumów (Krisp), redukcję echa i automatyczną regulację głośności
     (potrafią zniekształcić przerobiony głos),
   - czułość wejścia ustaw ręcznie albo użyj „Naciśnij, aby mówić”.

Zakładaj słuchawki, żeby mikrofon nie łapał dźwięku z głośników.

### Obraz: OBS + wirtualna kamera

1. Zainstaluj **OBS Studio** (https://obsproject.com) i uruchom `app.py`.
2. W oknie programu naciśnij `h`, żeby schować napisy.
3. W OBS: **Źródła → + → Przechwytywanie okna** → nazwa (np. `Kamera`) → OK.
   - **Okno:** `[python.exe]: Filtry twarzy`
   - **Metoda przechwytywania:** „Windows 10 (1903 i nowszy)”; gdy obraz jest czarny, „BitBlt”
   - odznacz **Przechwytuj kursor**
4. Prawy przycisk na źródle → **Przekształć → Dopasuj do ekranu** (Ctrl+F).
5. **Synchronizacja ust:** głos jest opóźniony bardziej niż obraz. Prawy przycisk na źródle
   → **Filtry → + → Opóźnienie renderowania** → ok. **200 ms** (dopasuj do opóźnienia
   z linii statusu programu).
6. Po prawej na dole: **Uruchom wirtualną kamerę**.
7. W Discordzie: **Ustawienia → Głos i wideo → Kamera: OBS Virtual Camera**.

Nie minimalizuj okna programu (zminimalizowane okno przestaje się odświeżać w OBS),
wystarczy zasłonić je innym.

### Jak usłyszeć siebie

Gdy głos idzie do kabla, sam go nie słyszysz. Odsłuch w Windowsie:

1. Win+R → `mmsys.cpl` → zakładka **Nagrywanie**.
2. Dwuklik na **CABLE Output** → zakładka **Nasłuchiwanie**.
3. Zaznacz **„Nasłuchuj tego urządzenia”**, wybierz słuchawki → OK.

Własny głos opóźniony o ~250 ms (plus Bluetooth) bardzo przeszkadza w mówieniu, więc
włączaj to tylko na chwilę, żeby sprawdzić brzmienie.

### Słuchawki Bluetooth

- **Mikrofon słuchawek BT** przełącza je w tryb rozmowy („Zestaw słuchawkowy”): dźwięk
  mono, 16 kHz, a model gorzej rozpoznaje głoski. Program sam gra wtedy na
  „Zestaw słuchawkowy (…)”, jeśli Windows pokazuje takie wyjście.
- **Lepiej: mikrofon kamery albo laptopa + słuchawki BT tylko do słuchania** (`--mic "C920"`).
  Słuchawki zostają w trybie stereo, a głos brzmi lepiej.
- Bluetooth sam dokłada ok. 100–200 ms w tym, co słyszysz. Rozmówcy na Discordzie tego
  nie dostają, bo słyszą dźwięk z kabla.

## Gdy coś nie działa

**Głos brzmi robotycznie / metalicznie**

1. **Próbka:** najczęstsza przyczyna. Muzyka, szum, pogłos, inne osoby albo mocna
   kompresja (nagrania z Discorda, TikToka, YouTube) dają metaliczny dźwięk. Najlepiej
   3–8 minut czystej mowy: telefon blisko ust, cichy pokój, czytanie na głos.
2. **Mikrofon:** zamiast mikrofonu słuchawek BT użyj mikrofonu kamery (`--mic "C920"`).
3. **Gładsze ustawienia** (kosztem ok. 100 ms opóźnienia):

   ```powershell
   python app.py --voice voices\probka.mp3 --mic "C920" --speaker "CABLE Input" --voice-k 8 --voice-max-ref-min 0 --voice-block-ms 160 --voice-lookahead-ms 80
   ```

4. **Gdzie leży problem:** nagraj siebie (np. Dyktafonem Windows) i przerób plik:

   ```powershell
   python voice.py --target voices\probka.mp3 --file ja.wav --out test.wav --k 8
   ```

   Jeśli `test.wav` też brzmi robotycznie, winna jest próbka albo granica możliwości
   kNN-VC. Jeśli plik brzmi dobrze, a na żywo nie, problem leży w mikrofonie lub ustawieniach.

kNN-VC nie wymaga trenowania, ale ma swój sufit jakości. Najbardziej realistyczny głos
na żywo dają modele trenowane na głosie konkretnej osoby (np. RVC: ok. 10 minut nagrania
i ok. godziny trenowania na karcie).

**„Nie mogę otworzyć kamery”**

Kamery używa inny program: Discord, przeglądarka, Teams albo poprzednie uruchomienie.
Zamknij je albo w Menedżerze zadań (Ctrl+Shift+Esc) zakończ `python.exe`. Druga kamera:
`--camera 1`. Okno programu zamykaj klawiszem `q`, Esc albo krzyżykiem (to kończy program
i zwalnia kamerę).

**Mikrofon sam się zmienił**

Windows zmienia domyślny mikrofon np. po podłączeniu kamery. Podawaj go wprost:
`--mic "C920"` albo `--mic "REDMI"` (`--input` w `voice.py`).

**Przerwy w dźwięku / „NIE NADĄŻA”**

Zwiększ blok (`--voice-block-ms 160`), skróć próbkę (`--voice-max-ref-min 5`) albo zamknij
inne programy obciążające kartę. `python check_gpu.py` pokaże, czy liczy karta.

**Napisy u góry obrazu nachodzą na siebie**

Linia statusu jest dłuższa niż okno. Na kamerze i tak chowasz napisy klawiszem `h`.

## Struktura

```
app.py               główny program: kamera, klawisze, głos
voice.py             sama zmiana głosu (mikrofon albo plik)
check_gpu.py         czy karta jest używana i czy wszystko nadąża
facefx/tracker.py    punkty twarzy + wygładzanie
facefx/aiswap.py     podmiana twarzy AI (inswapper + ArcFace, onnxruntime)
facefx/swap.py       podmiana twarzy siatką
facefx/filters.py    pozostałe filtry
voicefx/model.py     WavLM + HiFi-GAN + dopasowanie kNN, wybór karty
voicefx/stream.py    zmiana głosu w blokach (na żywo)
voicefx/live.py      mikrofon i wyjście dźwięku
faces/  voices/      tu wrzucasz zdjęcia i próbki głosu
```

## Odpowiedzialne używanie

Do podmiany twarzy i głosu używaj siebie albo osób, które się na to zgodziły.
Podszywanie się pod kogoś, zwłaszcza twarzą i głosem naraz, może być oszustwem
albo naruszeniem dóbr osobistych.
