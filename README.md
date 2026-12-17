# person-changer: twarz i głos na żywo (Python)

Program śledzi Twoją twarz z kamery (478 punktów, MediaPipe) i:

- podmienia ją na **inną twarz, która porusza się razem z Twoją**: uśmiecha się,
  otwiera usta, mruga i obraca głowę. Do wyboru są dwa silniki: sieć neuronowa
  (inswapper, najbardziej realistyczna) albo deformowanie zdjęcia siatką (lżejsze),
- nakłada filtry (wielkie oczy, wygładzanie skóry, szminka, pikselizacja, komiks),
- **zmienia Twój głos na żywo** na głos z nagranej próbki (kNN-VC, minuta–kilka minut nagrania).

## Instalacja

Potrzebny Python 3.10+, kamera i mikrofon. Do pracy na żywo karta graficzna.

```bash
cd person-changer
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

Potem ustaw kartę graficzną (rozdział niżej). Duże modele (ok. 2 GB) pobierają się
same przy pierwszym uruchomieniu do `models/`.

### Karta graficzna AMD

Domyślne pakiety liczą na procesorze, co wystarcza do filtrów, ale nie do AI na żywo.

**Windows (AMD, a także Intel i NVIDIA): DirectML**

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-directml
pip install torch-directml
```

- `onnxruntime-directml` przyspiesza podmianę twarzy AI. Program sam wybierze
  `DmlExecutionProvider`. To najpewniejsza droga dla AMD na Windows.
- `torch-directml` przyspiesza zmianę głosu. Pakiet instaluje własną, nieco starszą
  wersję PyTorch. Program wykryje go sam (`--voice-device auto`), a wymusić go możesz
  przez `--voice-device dml`.
- Jeśli DirectML zgłosi błąd przy głosie, AMD udostępnia też PyTorch z ROCm dla Windows
  (nowsze karty Radeon RX 7000/9000). Instrukcje są na stronie AMD (ROCm for Windows / PyTorch).

**Linux (AMD): ROCm**

```bash
# polecenie z https://pytorch.org (wybierz ROCm), np.:
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4
```

PyTorch z ROCm udaje CUDA, więc program wybierze go sam. Dla `onnxruntime` na Linuksie
z AMD potrzebny jest pakiet ROCm/MIGraphX od AMD. Bez niego podmiana AI liczy na procesorze.

Co jest używane, widać w konsoli po starcie (`Silnik AI gotowy: ...`,
`Zmiana głosu liczy na: ...`).

> Uwaga: konfiguracji AMD nie dało się sprawdzić na prawdziwej karcie podczas tworzenia
> programu. Wszystko było testowane na procesorze.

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
python voice.py --target voices/probka.wav --half                           # szybciej na karcie (ROCm/CUDA)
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
Przy szumie w tle podnieś bramkę: `--gate-db -40`.

## Struktura

```
app.py               główny program: kamera, klawisze, głos
voice.py             sama zmiana głosu (mikrofon albo plik)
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
