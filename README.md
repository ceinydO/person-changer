# Filtry i podmiana twarzy na żywo (Python)

Program śledzi Twoją twarz z kamery (478 punktów, MediaPipe) i nakłada na nią filtry
albo **inną twarz, która porusza się razem z Twoją**: uśmiecha się, otwiera usta,
mruga i obraca głowę. To nie jest sztywna naklejka.

## Instalacja

Potrzebny Python 3.10+ i kamera internetowa.

```bash
cd person-changer
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

Model twarzy jest w `models/face_landmarker.task` (pobierze się sam, jeśli go zabraknie).

## Uruchomienie

1. Wrzuć zdjęcia twarzy do folderu `faces/` (jpg/png).
2. `python app.py`

Inne opcje:

```bash
python app.py --camera 1          # druga kamera
python app.py --width 640         # mniejsza rozdzielczość = więcej FPS
python app.py --keep-eyes         # przy podmianie zostaw swoje oczy
python app.py --image ja.jpg --mode swap --out wynik.jpg   # pojedyncze zdjęcie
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
| `n` / `p` | następna / poprzednia twarz z `faces/` |
| `m` | wnętrze ust: Twoje / ze zdjęcia |
| `e` | oczy: Twoje / ze zdjęcia |
| `c` | dopasowanie koloru i światła wł./wył. |
| `f` | ile czoła podmieniać: 0% / 25% / 50% / 100% |
| `b` | wtapianie: miękkie (`feather`) / Poisson (`seamless`) |
| `+` / `-` | siła efektu |
| `h` | ukryj/pokaż napisy |
| `s` | zapisz zrzut do `screenshots/` |
| `q` / `Esc` | wyjście |

## Jakie zdjęcie do podmiany daje najlepszy efekt

Najwięcej zależy od zdjęcia źródłowego:

- **Twarz na wprost.** Program nie zgadnie wyglądu strony twarzy, której nie widać,
  więc schowana strona zostanie rozciągnięta. Przy wczytywaniu program ostrzega,
  jeśli twarz jest obrócona.
- **Duża i ostra**, najlepiej 300+ pikseli szerokości. Mała twarz po powiększeniu jest rozmyta.
- **Odsłonięte czoło i brwi**, bez grzywki, okularów i dłoni na twarzy. To, co zasłania
  twarz na zdjęciu, zostanie przeniesione na Twoją twarz.
- **Równe światło**, bez mocnych cieni. Światło i tak jest dopasowywane do Twojego.
- Neutralna mina albo lekki uśmiech, z zamkniętymi ustami.

## Jak to działa (dlaczego twarz nie jest sztywna)

1. **Siatka.** MediaPipe daje 478 punktów twarzy w każdej klatce. Na zdjęciu źródłowym
   robimy z nich ~900 trójkątów (triangulacja Delaunaya).
2. **Deformacja trójkąt po trójkącie** (`facefx/swap.py`, `warp_face`). Każdy trójkąt
   nowej twarzy jest osobno dopasowany do tego samego trójkąta na Twojej twarzy, więc
   gdy unosisz brwi albo się uśmiechasz, nowa twarz zmienia kształt tak samo.
   Wszystko liczone jednym `cv2.remap`, więc nie ma szwów między trójkątami.
   Trójkąty odwrócone tyłem (przy obróconej głowie) są pomijane, jak w grafice 3D.
3. **Twoje usta i oczy.** Wnętrze ust (zęby, język) zostaje Twoje, bo zdjęcie go nie ma.
   Opcjonalnie oczy też, wtedy wzrok i mruganie są w 100% prawdziwe (`e`).
4. **Światło** (`match_lighting`). Porównujemy rozmyte wersje obu twarzy i mnożymy
   nową twarz przez ich stosunek. Przejmuje Twój odcień skóry i kierunek światła,
   a zachowuje własne szczegóły.
5. **Wtapianie.** Miękka, rozmyta krawędź albo metoda Poissona (`cv2.seamlessClone`).
   Czoło jest przycięte, żeby włosy nie przeciekały do twarzy.
6. **Bez drgań.** Punkty wygładza filtr One Euro (`facefx/tracker.py`): mocno, gdy stoisz,
   słabo, gdy się szybko ruszasz, więc nałożona twarz nie „pływa” i się nie spóźnia.

## Struktura

```
app.py              główny program: kamera, klawisze, tryb zdjęcia
facefx/tracker.py   wykrywanie punktów twarzy + wygładzanie
facefx/swap.py      podmiana twarzy
facefx/filters.py   pozostałe filtry
facefx/indices.py   numery punktów (oczy, usta, owal)
faces/              tu wrzucasz zdjęcia twarzy
```

## Pomysły na rozwój

- **Jeszcze większy realizm:** modele głębokie typu InsightFace `inswapper_128`
  (onnxruntime) generują całą twarz siecią neuronową i radzą sobie z obrotem głowy.
  Uwaga: ten model jest tylko do użytku niekomercyjnego.
- Nagrywanie wideo (`cv2.VideoWriter`), własne filtry 3D (okulary, maski) zaczepione
  w punktach siatki, wirtualna kamera do Zooma/Discorda (`pyvirtualcam`).

Do podmiany używaj swoich zdjęć albo zdjęć osób, które się na to zgodziły,
i nie podszywaj się pod nikogo.
