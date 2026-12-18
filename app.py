"""Filtry i podmiana twarzy na żywo z kamery.

Uruchomienie:
    python app.py                       # kamera 0
    python app.py --camera 1            # inna kamera
    python app.py --image ja.jpg --mode swap --out wynik.jpg   # pojedyncze zdjęcie

Twarze do podmiany wrzuć do folderu faces/ (jpg/png, wyraźna twarz na wprost).
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

from facefx import filters
from facefx.swap import SwapSettings, swap_face, triangulate
from facefx.tracker import FaceTracker, ImageFaceDetector

HERE = os.path.dirname(os.path.abspath(__file__))

MODES = {
    "1": ("none", "Bez filtra"),
    "2": ("mesh", "Siatka twarzy"),
    "3": ("swap", "Podmiana twarzy (zdjęcie)"),
    "4": ("swap2", "Zamiana twarzy 2 osób w kadrze"),
    "5": ("big_eyes", "Wielkie oczy"),
    "6": ("beauty", "Wygładzanie skóry"),
    "7": ("lipstick", "Szminka"),
    "8": ("pixelate", "Pikselizacja twarzy"),
    "9": ("cartoon", "Komiks"),
}
MODE_NAMES = {k: v for k, v in MODES.values()}

HELP = ("1-9 tryb | a AI/siatka | v głos | n/p twarz | m usta | e oczy | c kolory | f czoło | "
        "b wtapianie | +/- siła | h pomoc | s zdjęcie | q wyjście")


def check_source(pts):
    """Zwraca listę ostrzeżeń o jakości zdjęcia źródłowego."""
    warn = []
    width = np.ptp(pts[:, 0])
    if width < 150:
        warn.append(f"twarz jest mała ({width:.0f} px), wynik będzie rozmyty; najlepiej 300+ px")
    # obrót głowy: odległość nosa od lewego i prawego brzegu twarzy
    left = np.linalg.norm(pts[1] - pts[234])
    right = np.linalg.norm(pts[1] - pts[454])
    if min(left, right) / max(left, right) < 0.55:
        warn.append("twarz nie jest na wprost; w silniku siatkowym schowana strona "
                    "będzie rozciągnięta (silnik AI radzi sobie z tym dużo lepiej)")
    return warn


class SourceFace:
    def __init__(self, path, img, pts):
        self.name = os.path.basename(path)
        self.img, self.pts = img, pts
        self.tris = triangulate(pts)
        self.latent = None  # odcisk tożsamości dla silnika AI (liczony przy pierwszym użyciu)


def load_sources(folder):
    paths = sorted(p for ext in ("jpg", "jpeg", "png", "webp")
                   for p in glob.glob(os.path.join(folder, f"*.{ext}")))
    det = ImageFaceDetector(max_faces=1)
    sources = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        # duże zdjęcia zmniejszamy: szybciej, a jakości i tak nie zabraknie
        scale = 1000 / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        faces = det.detect(img)
        if not faces:
            print(f"  pominięto {os.path.basename(p)}: nie znaleziono twarzy")
            continue
        sources.append(SourceFace(p, img, faces[0]))
        print(f"  wczytano twarz: {os.path.basename(p)}")
        for w in check_source(faces[0]):
            print(f"    uwaga: {w}")
    det.close()
    return sources


def load_ai(provider="auto"):
    """Silnik AI (inswapper). Zwraca None, jeśli się nie da (wtedy działa siatka)."""
    try:
        from facefx.aiswap import AISwapper
        ai = AISwapper(provider)
        print(f"Silnik AI gotowy: {ai.provider}")
        if not ai.on_gpu:
            print("  uwaga: AI liczy na procesorze, będzie wolno. Zobacz README: karta graficzna.")
        return ai
    except Exception as e:  # brak onnxruntime, brak modelu, brak sieci...
        print(f"Silnik AI niedostępny ({e}), używam silnika siatkowego.")
        return None


class App:
    def __init__(self, sources, mode="swap", ai=None):
        self.sources = sources
        self.src_i = 0
        self.mode = mode
        self.settings = SwapSettings()
        self.live_tris = sources[0].tris if sources else None
        self.show_help = True
        self.ai = ai
        self.engine = "ai" if ai else "mesh"
        self.frame_no = 0
        self.live_latents = None  # tryb 4 + AI: odciski obu osób w kadrze
        self.voice = None          # zmiana głosu (opcjonalnie)

    def _src_latent(self, src):
        if src.latent is None:
            src.latent = self.ai.identity(src.img, src.pts)
        return src.latent

    def apply(self, frame, faces):
        mode, s = self.mode, self.settings
        if mode == "cartoon":
            return filters.cartoon(frame)
        if not faces:
            return frame
        self.frame_no += 1
        use_ai = self.engine == "ai" and self.ai is not None
        if mode == "swap2" and use_ai:
            if len(faces) < 2:
                self.live_latents = None
                return frame
            # odciski tożsamości odświeżamy co 15 klatek (to te same osoby)
            if self.live_latents is None or self.frame_no % 15 == 0:
                self.live_latents = [self.ai.identity(frame, faces[0]),
                                     self.ai.identity(frame, faces[1])]
            la, lb = self.live_latents
            out = self.ai.swap(frame, faces[0], lb, s)
            return self.ai.swap(out, faces[1], la, s)
        if mode == "swap2":
            if len(faces) < 2:
                return frame
            if self.live_tris is None:
                self.live_tris = triangulate(faces[0])
            a, b = faces[0], faces[1]
            src = frame.copy()  # obie twarze pobieramy z niezmienionej klatki
            out = swap_face(frame, a, src, b, self.live_tris, s)
            return swap_face(out, b, src, a, self.live_tris, s)

        out = frame
        for pts in faces:
            if mode == "mesh":
                out = filters.mesh(out, pts)
            elif mode == "swap" and self.sources:
                src = self.sources[self.src_i]
                if use_ai:
                    out = self.ai.swap(out, pts, self._src_latent(src), s)
                else:
                    out = swap_face(out, pts, src.img, src.pts, src.tris, s)
            elif mode == "big_eyes":
                out = filters.big_eyes(out, pts)
            elif mode == "beauty":
                out = filters.beauty(out, pts)
            elif mode == "lipstick":
                out = filters.lipstick(out, pts)
            elif mode == "pixelate":
                out = filters.pixelate(out, pts)
        return out

    def status(self):
        s = self.settings
        parts = [MODE_NAMES[self.mode]]
        if self.mode == "swap":
            parts.append(self.sources[self.src_i].name if self.sources
                         else "brak zdjęć w faces/")
        if self.mode in ("swap", "swap2"):
            parts.append("silnik:AI" if self.engine == "ai" else "silnik:siatka")
            parts.append(f"usta:{'Twoje' if s.keep_mouth else 'zdjęcie'}")
            parts.append(f"oczy:{'Twoje' if s.keep_eyes else 'zdjęcie'}")
            parts.append(f"kolory:{'tak' if s.color_match else 'nie'}")
            parts.append(f"czoło:{int(s.forehead * 100)}%")
            parts.append(f"wtapianie:{s.blend}")
            parts.append(f"siła:{s.strength:.1f}")
        return " | ".join(parts)

    def key(self, k):
        s = self.settings
        ch = chr(k) if 0 <= k < 256 else ""
        if ch in MODES:
            self.mode = MODES[ch][0]
        elif ch == "n" and self.sources:
            self.src_i = (self.src_i + 1) % len(self.sources)
        elif ch == "p" and self.sources:
            self.src_i = (self.src_i - 1) % len(self.sources)
        elif ch == "m":
            s.keep_mouth = not s.keep_mouth
        elif ch == "e":
            s.keep_eyes = not s.keep_eyes
        elif ch == "c":
            s.color_match = not s.color_match
        elif ch == "v" and self.voice is not None:
            self.voice.toggle()
        elif ch == "a" and self.ai is not None:
            self.engine = "mesh" if self.engine == "ai" else "ai"
        elif ch == "f":
            steps = [0.0, 0.25, 0.5, 1.0]
            s.forehead = steps[(steps.index(s.forehead) + 1) % len(steps)] if s.forehead in steps else 0.25
        elif ch == "b":
            s.blend = "feather" if s.blend == "seamless" else "seamless"
        elif ch in "+=":
            s.strength = min(1.0, s.strength + 0.1)
        elif ch in "-_":
            s.strength = max(0.0, s.strength - 0.1)
        elif ch == "h":
            self.show_help = not self.show_help


def draw_text(img, text, y):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def ascii_pl(text):
    # cv2.putText nie umie polskich znaków
    return text.translate(str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ"))


WINDOW = "Filtry twarzy"


def open_camera(index, width):
    """Otwiera kamerę. Na Windowsie najpierw przez DirectShow: domyślny sterownik
    (Media Foundation) potrafi otwierać kamerę bardzo długo albo zawisnąć."""
    print(f"Otwieram kamerę {index}...", flush=True)
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, width * 9 // 16)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    raise SystemExit(
        f"Nie mogę otworzyć kamery {index}. Sprawdź, czy nie używa jej inny program "
        "(Discord, przeglądarka, Teams, poprzednie uruchomienie: Menedżer zadań -> python.exe), "
        "albo spróbuj --camera 1.")


def run_camera(args, app):
    cap = open_camera(args.camera, args.width)
    tracker = FaceTracker(max_faces=2)
    t0, fps = time.time(), 0.0
    os.makedirs(os.path.join(HERE, "screenshots"), exist_ok=True)
    print(HELP)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # lustro, jak w selfie
            tick = time.time()
            faces = tracker.process(frame, (tick - t0) * 1000)
            out = app.apply(frame, faces)
            fps = 0.9 * fps + 0.1 / max(time.time() - tick + 1e-3, 1e-3) if fps else 10
            clean = out.copy()
            if app.show_help:
                draw_text(out, ascii_pl(f"{app.status()} | {fps:.0f} FPS | twarze: {len(faces)}"), 20)
                if app.voice is not None:
                    draw_text(out, ascii_pl(app.voice.status()), 40)
                draw_text(out, ascii_pl(HELP), out.shape[0] - 12)
            cv2.imshow(WINDOW, out)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            # zamknięcie okna krzyżykiem kończy program (inaczej działałby dalej w tle)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("s"):
                path = os.path.join(HERE, "screenshots", time.strftime("%Y%m%d_%H%M%S.png"))
                cv2.imwrite(path, clean)
                print("zapisano", path)
            elif k != 255:
                app.key(k)
    except KeyboardInterrupt:
        pass
    finally:  # zawsze zwalniamy kamerę i mikrofon, nawet po błędzie
        tracker.close()
        if app.voice is not None:
            app.voice.stop()
        cap.release()
        cv2.destroyAllWindows()


def run_image(args, app):
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Nie mogę wczytać {args.image}")
    det = ImageFaceDetector(max_faces=4)
    faces = det.detect(img)
    det.close()
    print(f"Twarze na zdjęciu: {len(faces)}")
    out = app.apply(img, faces)
    cv2.imwrite(args.out, out)
    print("zapisano", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--faces", default=os.path.join(HERE, "faces"), help="folder ze zdjęciami twarzy")
    ap.add_argument("--mode", default="swap", choices=list(MODE_NAMES))
    ap.add_argument("--image", help="przetwórz jedno zdjęcie zamiast kamery")
    ap.add_argument("--out", default="wynik.jpg")
    ap.add_argument("--keep-eyes", action="store_true", help="zostaw swoje oczy przy podmianie")
    ap.add_argument("--no-keep-mouth", action="store_true")
    ap.add_argument("--engine", default="ai", choices=["ai", "mesh"],
                    help="podmiana twarzy: ai (inswapper, realistyczniej) albo mesh (siatka, lżejsza)")
    ap.add_argument("--provider", default="auto",
                    help="onnxruntime: auto, DmlExecutionProvider (Windows), ROCMExecutionProvider...")
    ap.add_argument("--voice", help="próbka docelowego głosu: włącza zmianę głosu na żywo")
    ap.add_argument("--mic", help="mikrofon (numer lub fragment nazwy, lista: python voice.py --list-devices)")
    ap.add_argument("--speaker", help="wyjście dźwięku, np. słuchawki albo \"CABLE Input\"")
    from voice import add_voice_args
    add_voice_args(ap, prefix="voice-")
    args = ap.parse_args()

    ai = load_ai(args.provider) if args.engine == "ai" else None
    print("Wczytuję twarze z", args.faces)
    app = App(load_sources(args.faces), mode=args.mode, ai=ai)
    app.settings.keep_eyes = args.keep_eyes
    app.settings.keep_mouth = not args.no_keep_mouth
    if args.mode == "swap" and not app.sources:
        print("Uwaga: folder faces/ jest pusty, wrzuć tam zdjęcie twarzy i wciśnij 3.")
    if args.image:
        run_image(args, app)
        return
    if args.voice:
        from voicefx.live import LiveVoice
        app.voice = LiveVoice(args.voice, args.mic, args.speaker, block_ms=args.voice_block_ms,
                              lookahead_ms=args.voice_lookahead_ms, device=args.voice_device,
                              half=args.voice_half, k=args.voice_k, gate_db=args.voice_gate_db,
                              max_ref_min=args.voice_max_ref_min, monitor=args.voice_monitor,
                              monitor_volume=args.voice_monitor_volume)
        app.voice.start()
    run_camera(args, app)


if __name__ == "__main__":
    main()
