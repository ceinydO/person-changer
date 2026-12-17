"""Podmiana twarzy siecią neuronową (InsightFace inswapper_128, ONNX).

Jak to działa:
1. ArcFace zamienia zdjęcie źródłowe na „odcisk tożsamości”: 512 liczb opisujących,
   KIM jest osoba (nie jej minę, pozę ani światło).
2. Twoja twarz w każdej klatce jest wyrównywana do kwadratu 128x128 po 5 punktach
   (oczy, nos, kąciki ust), które bierzemy z wygładzonej siatki MediaPipe.
3. inswapper dostaje Twoją twarz + odcisk tożsamości i rysuje od nowa twarz tamtej
   osoby z TWOJĄ miną, pozą, kierunkiem wzroku i oświetleniem. Dlatego radzi sobie
   z obrotem głowy dużo lepiej niż deformowanie zdjęcia.
4. Wynik wraca na klatkę z miękką maską w kształcie twarzy.

Licencja modelu inswapper_128: tylko do użytku niekomercyjnego (badania, nauka, zabawa).
"""
import os
import urllib.request

import cv2
import numpy as np

from .indices import LEFT_EYE, LIPS_INNER, RIGHT_EYE
from .swap import N_MESH, face_outline

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "faceswap")
BASE_URL = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"

# wzorcowe położenie 5 punktów w twarzy 112x112 (ArcFace)
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
SWAP_DST = ARCFACE_DST + np.float32([8.0, 0.0])  # to samo dla wejścia 128x128 inswappera

PROVIDER_ORDER = ["CUDAExecutionProvider", "ROCMExecutionProvider", "MIGraphXExecutionProvider",
                  "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]


def _model(name):
    path = os.path.abspath(os.path.join(MODEL_DIR, name))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Pobieram {name} (jednorazowo)...")
        urllib.request.urlretrieve(BASE_URL + name, path + ".part")
        os.replace(path + ".part", path)
    return path


def five_points(pts):
    """Oczy (środki tęczówek), czubek nosa, kąciki ust: w kolejności od lewej strony obrazu."""
    if len(pts) >= 478:
        eyes = pts[[468, 473]]
    else:
        eyes = np.array([pts[LEFT_EYE].mean(0), pts[RIGHT_EYE].mean(0)])
    mouth = pts[[61, 291]]
    side = pts[454] - pts[234]
    if side[0] < 0:
        side = -side
    eyes = eyes[np.argsort(eyes @ side)]
    mouth = mouth[np.argsort(mouth @ side)]
    return np.array([eyes[0], eyes[1], pts[1], mouth[0], mouth[1]], np.float32)


def similarity(src, dst):
    """Przekształcenie (obrót + skala + przesunięcie) najlepiej nakładające src na dst."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = (S * np.diag(D)).sum() / s.var(0).sum()
    t = mu_d - scale * R @ mu_s
    return np.hstack([scale * R, t[:, None]]).astype(np.float32)


class AISwapper:
    def __init__(self, provider="auto"):
        import onnxruntime as ort
        available = ort.get_available_providers()
        if provider == "auto":
            providers = [p for p in PROVIDER_ORDER if p in available]
        else:
            providers = [provider, "CPUExecutionProvider"]
        self.on_gpu = providers[0] != "CPUExecutionProvider"
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if "DmlExecutionProvider" in providers[:1]:
            opts.enable_mem_pattern = False  # wymagane przez DirectML
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # na karcie wersja fp16 (2x mniejsza i szybsza), na procesorze fp32
        swap_name = "inswapper_128_fp16.onnx" if self.on_gpu else "inswapper_128.onnx"
        self.swapper = ort.InferenceSession(_model(swap_name), opts, providers=providers)
        self.arcface = ort.InferenceSession(_model("arcface_w600k_r50.onnx"), opts,
                                            providers=providers)
        self.provider = self.swapper.get_providers()[0]
        self.emap = self._load_emap(swap_name)

    @staticmethod
    def _load_emap(swap_name):
        """Macierz 512x512 zapisana w modelu: przelicza odcisk ArcFace na wejście inswappera."""
        cache = os.path.abspath(os.path.join(MODEL_DIR, "inswapper_emap.npy"))
        if not os.path.exists(cache):
            import onnx
            from onnx import numpy_helper
            graph = onnx.load(_model(swap_name)).graph
            np.save(cache, numpy_helper.to_array(graph.initializer[-1]).astype(np.float32))
        return np.load(cache)

    def identity(self, img, pts):
        """Odcisk tożsamości twarzy (512 liczb) ze zdjęcia i jej punktów."""
        M = similarity(five_points(pts), ARCFACE_DST)
        face = cv2.warpAffine(img, M, (112, 112), borderValue=0)
        blob = (cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        emb = self.arcface.run(None, {self.arcface.get_inputs()[0].name:
                                      blob.transpose(2, 0, 1)[None]})[0][0]
        emb /= np.linalg.norm(emb) + 1e-9
        latent = emb @ self.emap
        return (latent / (np.linalg.norm(latent) + 1e-9)).astype(np.float32)

    def swap(self, frame, pts, latent, settings):
        """Rysuje twarz o tożsamości `latent` w miejscu twarzy o punktach `pts`."""
        h, w = frame.shape[:2]
        M = similarity(five_points(pts), SWAP_DST)
        crop = cv2.warpAffine(frame, M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
        blob = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255
        fake = self.swapper.run(None, {"target": blob[None], "source": latent[None]})[0][0]
        fake = cv2.cvtColor((fake.transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8),
                            cv2.COLOR_RGB2BGR)

        # obszar twarzy w klatce (liczymy tylko tam)
        (fx0, fy0), (fx1, fy1) = pts[:N_MESH].min(0), pts[:N_MESH].max(0)
        size = max(fx1 - fx0, fy1 - fy0)
        pad = int(size * 0.15) + 4
        x0, y0 = max(int(fx0) - pad, 0), max(int(fy0) - pad, 0)
        x1, y1 = min(int(fx1) + pad, w), min(int(fy1) + pad, h)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return frame
        IM = cv2.invertAffineTransform(M)
        IM[:, 2] -= (x0, y0)
        rw, rh = x1 - x0, y1 - y0
        back = cv2.warpAffine(fake, IM, (rw, rh), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
        if getattr(settings, "sharpen", True) and size > 160:
            # 128 px powiększone do rozmiaru twarzy jest miękkie: lekkie wyostrzenie
            blur = cv2.GaussianBlur(back, (0, 0), max(1.0, size / 200))
            back = cv2.addWeighted(back, 1.6, blur, -0.6, 0)

        # maska: kwadrat 128 z marginesem  ∩  kształt twarzy
        square = cv2.warpAffine(np.full((128, 128), 255, np.uint8), IM, (rw, rh))
        e = max(1, int(size / 30))
        square = cv2.erode(square, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
        local = pts - np.float32([x0, y0])
        face = np.zeros((rh, rw), np.uint8)
        outline = np.round(face_outline(local, settings.forehead)).astype(np.int32)
        cv2.fillConvexPoly(face, cv2.convexHull(outline), 255)
        mask = cv2.bitwise_and(square, face)
        if settings.keep_mouth:
            hole = np.zeros_like(mask)
            cv2.fillPoly(hole, [np.round(local[LIPS_INNER]).astype(np.int32)], 255)
            mask[cv2.dilate(hole, np.ones((3, 3), np.uint8)) > 0] = 0
        if settings.keep_eyes:
            for eye in (LEFT_EYE, RIGHT_EYE):
                hole = np.zeros_like(mask)
                cv2.fillPoly(hole, [np.round(local[eye]).astype(np.int32)], 255)
                mask[hole > 0] = 0
        k = max(3, int(size / 12) | 1)
        alpha = cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32)[..., None] / 255
        alpha *= settings.strength

        out = frame.copy()
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (back * alpha + roi * (1 - alpha)).astype(np.uint8)
        return out
