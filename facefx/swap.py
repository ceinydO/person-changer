"""Realistyczna podmiana twarzy na podstawie siatki 468 punktów.

Jak to działa:
1. Obie twarze (źródłowa i Twoja) dzielimy na tę samą siatkę ~900 trójkątów.
2. Każdy trójkąt nowej twarzy jest osobno dopasowany do odpowiadającego trójkąta
   Twojej twarzy, więc nowa twarz uśmiecha się, otwiera usta, mruga i obraca
   się razem z Tobą. Nie jest sztywną naklejką.
3. Kolor skóry i oświetlenie (także kierunek światła) przejmujemy z Twojej twarzy.
4. Krawędź jest wtapiana metodą Poissona (cv2.seamlessClone), więc nie widać szwu.
5. Wnętrze Twoich ust (zęby, język) i opcjonalnie Twoje oczy zostają prawdziwe,
   bo zdjęcie źródłowe ich nie ma w tej pozycji. To bardzo podnosi realizm.
"""
import cv2
import numpy as np

from .indices import FACE_OVAL, LEFT_EYE, LIPS_INNER, RIGHT_EYE

CHIN, FOREHEAD_TOP = 152, 10
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]

N_MESH = 468  # bez punktów tęczówek (468-477): robią brzydkie, cienkie trójkąty


def triangulate(points):
    """Triangulacja Delaunaya punktów twarzy -> tablica (T, 3) indeksów punktów."""
    pts = points[:N_MESH].astype(np.float32)
    x0, y0 = pts.min(axis=0) - 10
    x1, y1 = pts.max(axis=0) + 10
    subdiv = cv2.Subdiv2D((int(x0), int(y0), int(x1 - x0) + 1, int(y1 - y0) + 1))
    for p in pts:
        subdiv.insert((float(p[0]), float(p[1])))
    tris = subdiv.getTriangleList().reshape(-1, 3, 2)
    # zamiana współrzędnych wierzchołków z powrotem na numery punktów
    d = np.linalg.norm(tris[:, :, None, :] - pts[None, None, :, :], axis=-1)
    idx = d.argmin(axis=-1)
    ok = (d.min(axis=-1) < 1.0).all(axis=1)
    idx = idx[ok]
    idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
    return np.unique(np.sort(idx, axis=1), axis=0).astype(np.int32)


def _signed_area(tris):
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    return 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])


def _inverse_affines(src_tris, dst_tris):
    """Dla każdego trójkąta macierz 2x3: punkt w obrazie docelowym -> punkt w źródle."""
    T = len(dst_tris)
    D = np.ones((T, 3, 3), np.float64)
    D[:, 0, :] = dst_tris[:, :, 0]
    D[:, 1, :] = dst_tris[:, :, 1]
    S = np.transpose(src_tris, (0, 2, 1)).astype(np.float64)  # (T, 2, 3)
    det = np.linalg.det(D)
    good = np.abs(det) > 1e-6
    D[~good] = np.eye(3)
    M = S @ np.linalg.inv(D)
    return M.astype(np.float32), good


def warp_face(src_img, src_pts, dst_pts, tris, dst_shape):
    """Przenosi twarz ze src_img na układ punktów dst_pts, trójkąt po trójkącie.

    Zwraca (obraz_wynikowy, maska_pokrycia, prostokąt) albo None.
    Liczone tylko w prostokącie twarzy, jednym wywołaniem cv2.remap.
    """
    h, w = dst_shape[:2]
    x0, y0 = np.floor(dst_pts[:N_MESH].min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(dst_pts[:N_MESH].max(axis=0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    bw, bh = x1 - x0, y1 - y0

    dst_tris = dst_pts[tris] - np.array([x0, y0], np.float32)
    src_tris = src_pts[tris]
    M, good = _inverse_affines(src_tris, dst_tris)
    # Trójkąty „odwrócone tyłem” (np. druga strona nosa przy obróconej głowie)
    # są w rzeczywistości zasłonięte, więc ich nie rysujemy (jak w grafice 3D).
    good &= _signed_area(src_tris) * _signed_area(dst_tris) > 0

    # mapa: który trójkąt pokrywa dany piksel
    tri_id = np.full((bh, bw), -1, np.int32)
    order = np.argsort(dst_tris[:, :, 1].mean(axis=1))  # stała kolejność rysowania
    for i in order:
        if good[i]:
            cv2.fillConvexPoly(tri_id, np.round(dst_tris[i]).astype(np.int32), int(i))

    # Szczeliny po pominiętych trójkątach wypełniamy sąsiednimi trójkątami
    hull = np.zeros((bh, bw), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.round(dst_tris.reshape(-1, 2)).astype(np.int32)), 1)
    for _ in range(4):
        holes = (tri_id < 0) & (hull > 0)
        if not holes.any():
            break
        grown = cv2.dilate(tri_id.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        tri_id[holes] = grown[holes]

    covered = tri_id >= 0
    ys, xs = np.nonzero(covered)
    ids = tri_id[ys, xs]
    m = M[ids]
    fx, fy = xs.astype(np.float32), ys.astype(np.float32)
    sx = m[:, 0, 0] * fx + m[:, 0, 1] * fy + m[:, 0, 2]
    sy = m[:, 1, 0] * fx + m[:, 1, 1] * fy + m[:, 1, 2]
    # Piksel bierze kolor tylko z okolicy swojego trójkąta w źródle. Bez tego
    # malutkie (poniżej 1 px) trójkąty przy małej twarzy potrafią „strzelić”
    # pikselami z drugiego końca zdjęcia.
    lo = src_tris.min(axis=1) - 1.0
    hi = src_tris.max(axis=1) + 1.0
    map_x = np.full((bh, bw), -1, np.float32)
    map_y = np.full((bh, bw), -1, np.float32)
    map_x[ys, xs] = np.clip(sx, lo[ids, 0], hi[ids, 0])
    map_y[ys, xs] = np.clip(sy, lo[ids, 1], hi[ids, 1])

    warped = cv2.remap(src_img, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
    return warped, covered.astype(np.uint8) * 255, (x0, y0, x1, y1)


def _poly_mask(shape, pts, idx, dilate=0):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(pts[idx]).astype(np.int32)], 255)
    if dilate:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        mask = cv2.dilate(mask, k)
    return mask


def face_outline(pts, forehead=0.25):
    """Owal twarzy z obniżonym czołem.

    Górną część czoła często zasłaniają włosy lub grzywka; gdyby weszła do maski,
    kolor włosów przeciekałby do środka twarzy. forehead=0.25 bierze 25% czoła
    (licząc od brwi w górę), forehead=1.0 = całe czoło.
    """
    oval = pts[FACE_OVAL].copy()
    up = pts[FOREHEAD_TOP] - pts[CHIN]
    up /= np.linalg.norm(up) + 1e-6
    brow = (pts[BROWS] @ up).max()        # najwyższy punkt brwi na osi „w górę”
    h = oval @ up - brow
    above = h > 0
    oval[above] -= (h[above] * (1 - forehead))[:, None] * up
    return oval


def match_lighting(src, ref, mask, sigma):
    """Przenosi oświetlenie i kolor skóry z ref na src.

    Porównujemy mocno rozmyte (niskie częstotliwości) wersje obu twarzy
    i mnożymy src przez ich stosunek, piksel po pikselu. Szczegóły (pory, zmarszczki,
    kształt oczu) zostają z src, a jasność, odcień i kierunek światła (np. cień
    z jednej strony twarzy) przychodzą z ref. Rozmycie liczone tylko w masce,
    żeby tło i włosy nie zaburzały wyniku.
    """
    if np.count_nonzero(mask) < 50:
        return src
    h, w = src.shape[:2]
    # Liczymy na obrazie zmniejszonym tak, by rozmycie miało ~4 px: wynik ten sam
    # (to i tak tylko niskie częstotliwości), a działa kilkanaście razy szybciej.
    f = max(1.0, sigma / 4)
    sw, sh = max(2, int(w / f)), max(2, int(h / f))
    small = lambda img: cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    m = small((mask > 0).astype(np.float32))
    s_sigma = sigma / f
    k = int(s_sigma * 3) | 1
    m_blur = cv2.GaussianBlur(m, (k, k), s_sigma)[..., None] + 1e-4

    def masked_blur(img):
        img = small(img.astype(np.float32)) * m[..., None]
        return cv2.GaussianBlur(img, (k, k), s_sigma) / m_blur

    ratio = (masked_blur(ref) + 4) / (masked_blur(src) + 4)
    ratio = cv2.resize(np.clip(ratio, 0.4, 2.5), (w, h), interpolation=cv2.INTER_LINEAR)
    out = src.astype(np.float32) * ratio
    return np.clip(out, 0, 255).astype(np.uint8)


class SwapSettings:
    def __init__(self):
        self.keep_mouth = True      # Twoje prawdziwe wnętrze ust
        self.keep_eyes = False      # Twoje prawdziwe oczy (wzrok, mrugnięcia)
        self.color_match = True
        self.blend = "feather"      # "feather" (miękkie) albo "seamless" (Poisson)
        self.forehead = 0.25        # ile czoła podmieniać (0..1), klawisz f
        self.strength = 1.0         # 0..1, siła nałożenia


def swap_face(frame, dst_pts, src_img, src_pts, tris, settings):
    """Nakłada twarz (src_img, src_pts) na twarz w kadrze o punktach dst_pts.

    Wszystko liczymy tylko w wycinku wokół twarzy, więc działa szybko
    także przy obrazie Full HD.
    """
    h, w = frame.shape[:2]
    (fx0, fy0), (fx1, fy1) = dst_pts[:N_MESH].min(0), dst_pts[:N_MESH].max(0)
    pad = int(max(fx1 - fx0, fy1 - fy0) / 4) + 4
    rx0, ry0 = max(int(fx0) - pad, 0), max(int(fy0) - pad, 0)
    rx1, ry1 = min(int(fx1) + pad, w), min(int(fy1) + pad, h)
    if rx1 - rx0 < 10 or ry1 - ry0 < 10:
        return frame
    roi = np.ascontiguousarray(frame[ry0:ry1, rx0:rx1])
    shifted = dst_pts - np.array([rx0, ry0], np.float32)
    result = _swap_roi(roi, shifted, src_img, src_pts, tris, settings)
    out = frame.copy()
    out[ry0:ry1, rx0:rx1] = result
    return out


def _swap_roi(frame, dst_pts, src_img, src_pts, tris, settings):
    res = warp_face(src_img, src_pts, dst_pts, tris, frame.shape)
    if res is None:
        return frame
    warped_crop, covered_crop, (x0, y0, x1, y1) = res
    h, w = frame.shape[:2]

    warped = frame.copy()
    warped[y0:y1, x0:x1] = np.where(covered_crop[..., None] > 0, warped_crop,
                                    frame[y0:y1, x0:x1])

    # Maska: owal twarzy lekko zwężony, żeby nie łapać włosów i tła
    mask = np.zeros((h, w), np.uint8)
    outline = np.round(face_outline(dst_pts, settings.forehead)).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(outline), 255)
    face_size = max(x1 - x0, y1 - y0)
    erode = max(1, face_size // 40)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1,) * 2))
    cov_full = np.zeros((h, w), np.uint8)
    cov_full[y0:y1, x0:x1] = covered_crop
    mask &= cov_full

    # Dziury na prawdziwe usta / oczy
    hole_d = max(1, face_size // 120)
    if settings.keep_mouth:
        mask[_poly_mask(mask.shape, dst_pts, LIPS_INNER, hole_d) > 0] = 0
    if settings.keep_eyes:
        for eye in (LEFT_EYE, RIGHT_EYE):
            mask[_poly_mask(mask.shape, dst_pts, eye, hole_d) > 0] = 0

    if mask.sum() == 0:
        return frame

    if settings.color_match:
        # liczymy tylko w okolicy twarzy (szybciej)
        pad = face_size // 4
        cx0, cy0 = max(x0 - pad, 0), max(y0 - pad, 0)
        cx1, cy1 = min(x1 + pad, w), min(y1 + pad, h)
        sigma = max(2.0, face_size / 12)
        warped[cy0:cy1, cx0:cx1] = match_lighting(
            warped[cy0:cy1, cx0:cx1], frame[cy0:cy1, cx0:cx1], mask[cy0:cy1, cx0:cx1], sigma)

    out = None
    if settings.blend == "seamless":
        ys, xs = np.nonzero(mask)
        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        # seamlessClone nie lubi masek dotykających krawędzi obrazu
        if bx0 > 2 and by0 > 2 and bx1 < w - 3 and by1 < h - 3:
            center = (int((bx0 + bx1 + 1) // 2), int((by0 + by1 + 1) // 2))
            try:
                out = cv2.seamlessClone(warped, frame, mask, center, cv2.NORMAL_CLONE)
            except cv2.error:
                out = None
    if out is None:  # miękkie przejście krawędzi
        k = max(3, (face_size // 15) | 1)
        alpha = cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32)[..., None] / 255.0
        out = (warped * alpha + frame * (1 - alpha)).astype(np.uint8)

    if settings.strength < 1.0:
        out = cv2.addWeighted(out, settings.strength, frame, 1 - settings.strength, 0)
    return out
