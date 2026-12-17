"""Śledzenie punktów twarzy (MediaPipe FaceLandmarker) z wygładzaniem drgań."""
import math
import os as _os

_os.environ.setdefault("GLOG_minloglevel", "2")  # mniej logów MediaPipe
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .indices import NOSE_TIP

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task")


def ensure_model(path=MODEL_PATH):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Pobieram model twarzy...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class OneEuroFilter:
    """Filtr One Euro: mocno wygładza, gdy twarz stoi, i prawie nie opóźnia,
    gdy się szybko rusza. Dzięki temu nałożona twarz nie „pływa” i nie drga."""

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def _to_pixels(face_landmarks, w, h):
    return np.array([(p.x * w, p.y * h) for p in face_landmarks], dtype=np.float32)


class FaceTracker:
    """Punkty twarzy z kamery (tryb VIDEO), wygładzane w czasie."""

    def __init__(self, max_faces=2, smooth=True):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.smooth = smooth
        self.filters = []
        self.last_ts = -1

    def process(self, frame_bgr, timestamp_ms):
        """Zwraca listę tablic (478, 2) w pikselach, posortowaną od lewej."""
        timestamp_ms = max(int(timestamp_ms), self.last_ts + 1)
        self.last_ts = timestamp_ms
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        faces = [_to_pixels(f, w, h) for f in result.face_landmarks]
        faces.sort(key=lambda p: p[NOSE_TIP, 0])

        if len(faces) != len(self.filters):  # twarz pojawiła się / zniknęła
            self.filters = [OneEuroFilter() for _ in faces]
        if self.smooth:
            t = timestamp_ms / 1000.0
            faces = [f(pts, t) for f, pts in zip(self.filters, faces)]
        return faces

    def close(self):
        self.landmarker.close()


class ImageFaceDetector:
    """Punkty twarzy na pojedynczym zdjęciu (tryb IMAGE)."""

    def __init__(self, max_faces=1):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, img_bgr):
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        faces = [_to_pixels(f, w, h) for f in result.face_landmarks]
        faces.sort(key=lambda p: p[NOSE_TIP, 0])
        return faces

    def close(self):
        self.landmarker.close()
