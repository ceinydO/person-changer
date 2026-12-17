"""Filtry, które też idą za siatką twarzy (a nie są naklejką)."""
import cv2
import numpy as np
from mediapipe.tasks.python import vision

from .indices import (FACE_OVAL, LEFT_EYE, LEFT_IRIS_CENTER, LIPS_INNER, LIPS_OUTER,
                      RIGHT_EYE, RIGHT_IRIS_CENTER)

try:
    _TESS = [(c.start, c.end) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION]
except AttributeError:  # starsze MediaPipe: pokażemy same punkty
    _TESS = []


def _mask(shape, pts, idx, convex=False):
    m = np.zeros(shape[:2], np.uint8)
    poly = np.round(pts[idx]).astype(np.int32)
    if convex:
        cv2.fillConvexPoly(m, cv2.convexHull(poly), 255)
    else:
        cv2.fillPoly(m, [poly], 255)
    return m


def _roi(frame, pts, idx, pad_ratio=0.3):
    """Wycinek wokół części twarzy: (x0, y0, x1, y1)."""
    h, w = frame.shape[:2]
    p = pts[idx]
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    pad = int(max(x1 - x0, y1 - y0) * pad_ratio) + 4
    return max(int(x0) - pad, 0), max(int(y0) - pad, 0), min(int(x1) + pad, w), min(int(y1) + pad, h)


def _face_size(pts):
    return float(np.ptp(pts[FACE_OVAL, 0]))


def mesh(frame, pts):
    """Podgląd siatki 468 punktów: widać, co śledzi program."""
    out = frame.copy()
    p = np.round(pts).astype(np.int32)
    for a, b in _TESS:
        cv2.line(out, tuple(p[a]), tuple(p[b]), (80, 220, 80), 1, cv2.LINE_AA)
    if not _TESS:
        for q in p[:468]:
            cv2.circle(out, tuple(q), 1, (80, 220, 80), -1)
    for c in (LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER):
        cv2.circle(out, tuple(p[c]), 2, (0, 200, 255), -1, cv2.LINE_AA)
    return cv2.addWeighted(out, 0.7, frame, 0.3, 0)


def big_eyes(frame, pts, strength=0.35):
    """Powiększa oczy płynnym, lokalnym zniekształceniem."""
    h, w = frame.shape[:2]
    out = frame
    for center_idx, eye in ((LEFT_IRIS_CENTER, LEFT_EYE), (RIGHT_IRIS_CENTER, RIGHT_EYE)):
        c = pts[center_idx]
        r = float(np.ptp(pts[eye, 0])) * 1.0
        if r < 4:
            continue
        x0, y0 = int(max(c[0] - r, 0)), int(max(c[1] - r, 0))
        x1, y1 = int(min(c[0] + r + 1, w)), int(min(c[1] + r + 1, h))
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xs - c[0], ys - c[1]
        d = np.sqrt(dx * dx + dy * dy) / r
        ratio = np.where(d < 1, 1 - strength * (1 - d * d) ** 2, 1).astype(np.float32)
        map_x, map_y = c[0] + dx * ratio, c[1] + dy * ratio
        patch = cv2.remap(out, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = out.copy()
        out[y0:y1, x0:x1] = patch
    return out


def beauty(frame, pts, amount=0.75):
    """Wygładzenie skóry, bez rozmywania oczu i ust."""
    x0, y0, x1, y1 = _roi(frame, pts, FACE_OVAL)
    out = frame.copy()
    out[y0:y1, x0:x1] = _beauty(np.ascontiguousarray(frame[y0:y1, x0:x1]),
                                pts - np.float32([x0, y0]), amount)
    return out


def _beauty(frame, pts, amount):
    m = _mask(frame.shape, pts, FACE_OVAL, convex=True)
    for part in (LEFT_EYE, RIGHT_EYE, LIPS_OUTER):
        m[cv2.dilate(_mask(frame.shape, pts, part), np.ones((7, 7), np.uint8)) > 0] = 0
    k = max(3, int(_face_size(pts) / 12) | 1)
    alpha = cv2.GaussianBlur(m, (k, k), 0).astype(np.float32)[..., None] / 255 * amount
    smooth = cv2.bilateralFilter(frame, 9, 40, 9)
    return (smooth * alpha + frame * (1 - alpha)).astype(np.uint8)


def lipstick(frame, pts, color_bgr=(40, 20, 170), amount=0.55):
    """Szminka: zmienia odcień ust, zachowując jasność i fakturę (realistycznie)."""
    x0, y0, x1, y1 = _roi(frame, pts, LIPS_OUTER)
    out = frame.copy()
    out[y0:y1, x0:x1] = _lipstick(np.ascontiguousarray(frame[y0:y1, x0:x1]),
                                  pts - np.float32([x0, y0]), color_bgr, amount, _face_size(pts))
    return out


def _lipstick(frame, pts, color_bgr, amount, face_size):
    m = _mask(frame.shape, pts, LIPS_OUTER)
    m[_mask(frame.shape, pts, LIPS_INNER) > 0] = 0
    k = max(3, int(face_size / 60) | 1)
    alpha = cv2.GaussianBlur(m, (k, k), 0).astype(np.float32)[..., None] / 255 * amount
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = cv2.cvtColor(np.uint8([[color_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    tinted = lab.copy()
    tinted[..., 1:] = target[1:]
    tinted[..., 0] = lab[..., 0] * 0.9 + target[0] * 0.1
    tinted = cv2.cvtColor(np.clip(tinted, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return (tinted * alpha + frame * (1 - alpha)).astype(np.uint8)


def pixelate(frame, pts, blocks=12):
    """Anonimizacja: piksele w kształcie twarzy."""
    m = _mask(frame.shape, pts, FACE_OVAL, convex=True)
    x, y, w, h = cv2.boundingRect(m)
    if w < 2 or h < 2:
        return frame
    roi = frame[y:y + h, x:x + w]
    small = cv2.resize(roi, (blocks, max(1, blocks * h // w)), interpolation=cv2.INTER_LINEAR)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    out = frame.copy()
    sel = m[y:y + h, x:x + w] > 0
    out[y:y + h, x:x + w][sel] = pix[sel]
    return out


def cartoon(frame, pts=None):
    """Efekt komiksu na całym obrazie."""
    color = frame
    for _ in range(2):
        color = cv2.bilateralFilter(color, 9, 75, 75)
    color = (color // 24) * 24 + 12
    gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 7)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)
    return cv2.bitwise_and(color, color, mask=edges)
