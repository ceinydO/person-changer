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

> Konfiguracji AMD/Windows nie dało się sprawdzić na prawdziwym sprzęcie podczas tworzenia
> programu. Wszystko było testowane na procesorze. Wynik `check_gpu.py` szybko pokaże, jak jest.

## Instalacja: inne systemy

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

- **NVIDIA:** zainstaluj PyTorch z CUDA (polecenie z pytorch.org) i `onnxruntime-gpu`.
- **Linux + AMD:** PyTorch w wersji ROCm (pytorch.org → ROCm). Program wybierze kartę sam.
- Bez karty graficznej filtry i silnik siatkowy działają, ale AI i głos na żywo będą za wolne.

## Uruchomienie

1. Wrzuć zdjęcia twarzy do `faces/` (jpg/png).
2. Opcjonalnie wrzuć próbkę głosu do `voices/` (wav/mp3/flac).
3. Uruchom:

```bash
python app.py                                   # sama twarz
python app.py --voice voices/probka.wav         # twarz + głos
python voice.py --target voices/probka.wav      # sam głos, bez kamery
```

Inne opcje:

```bash
python app.py --engine mesh       # silnik siatkowy zamiast AI (lżejszy)
python app.py --camera 1          # druga kamera
python app.py --width 640         # mniejsza rozdzielczość = więcej FPS
python app.py --image ja.jpg --mode swap --out wynik.jpg   # pojedyncze zdjęcie
python voice.py --list-devices    # lista mikrofonów i wyjść
python voice.py --target voices/probka.wav --file ja.wav --out test.wav  # test głosu na nagraniu
```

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

### Na żywo: opóźnienie

Mowa jest liczona w blokach (`voicefx/stream.py`):

```
opóźnienie ≈ blok (100 ms) + podgląd w przód (40 ms) + przenikanie (20 ms)
           + liczenie na karcie + bufor (30 ms) + karta dźwiękowa
```

Domyślnie wychodzi ok. 200–250 ms. Mniej da się uzyskać kosztem jakości i obciążenia:

```bash
python voice.py --target voices/probka.wav --block-ms 60 --lookahead-ms 20   # ok. 130-160 ms
python voice.py --target voices/probka.wav --half                           # szybciej (tylko ROCm/CUDA, nie DirectML)
```

Jeśli status pokazuje **„NIE NADĄŻA”**, karta nie zdąża policzyć bloku przed następnym.
Wtedy zwiększ `--block-ms` (np. 160).

### Nowy głos na Discordzie, w grach, OBS

Zainstaluj wirtualny kabel audio, np. **VB-Audio Virtual Cable** (Windows), i wyślij
do niego wynik:

```bash
python app.py --voice voices/probka.wav --speaker "CABLE Input"
```

W Discordzie jako mikrofon wybierz „CABLE Output”. Obraz z okna programu złapiesz w OBS
(przechwytywanie okna → Wirtualna kamera).

Zakładaj słuchawki, żeby mikrofon nie łapał przerobionego głosu z głośników.

### Słuchawki Bluetooth

Działają, ale warto wiedzieć, jak zachowuje się Windows:

- **Mikrofon słuchawek BT** przełącza je w tryb rozmowy („Zestaw słuchawkowy”). Zwykłe
  wyjście „Słuchawki (…)” wtedy milknie, a dźwięk ma gorszą jakość (mono, 16 kHz).
  Program sam to wykrywa i gra na „Zestaw słuchawkowy (…)”.
- **Lepsza jakość: mikrofon laptopa/kamery + słuchawki BT tylko do słuchania.** Słuchawki
  zostają wtedy w trybie stereo:

  ```powershell
  python app.py --voice voices\probka.wav --mic "Mikrofon"
  ```

  (nazwę mikrofonu sprawdzisz przez `python voice.py --list-devices`)
- Bluetooth sam dokłada ok. 100–200 ms opóźnienia w tym, co słyszysz. Rozmówcy na Discordzie
  (przez VB-Cable) tego opóźnienia nie dostają, bo słyszą dźwięk z kabla, a nie ze słuchawek.

Przy szumie w tle podnieś bramkę: `--gate-db -40`.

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
