"""Model zmiany głosu kNN-VC: WavLM (rozumienie mowy) + HiFi-GAN (synteza dźwięku).

Jak to działa:
1. WavLM zamienia mowę na ciąg wektorów, po jednym na każde 20 ms. Wektory opisują
   CO i JAK zostało powiedziane, ale też barwę głosu.
2. Z próbki docelowego głosu robimy „bazę” takich wektorów (minuta = 3000 wektorów).
3. Każdy wektor Twojej mowy zastępujemy średnią z k najbardziej podobnych wektorów
   z bazy. Wychodzi ta sama treść, ale złożona z kawałków docelowego głosu.
4. HiFi-GAN zamienia wektory z powrotem na dźwięk.
Nie trzeba niczego trenować: wystarczy próbka głosu.
"""
import hashlib
import os
import urllib.request

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .knnvc.hifigan.models import Generator as HiFiGAN
from .knnvc.hifigan.utils import AttrDict
from .knnvc.wavlm.WavLM import WavLM, WavLMConfig

SR = 16000        # model pracuje na 16 kHz
HOP = 320         # 1 wektor = 320 próbek = 20 ms
LAYER = 6         # warstwa WavLM, która najlepiej oddziela treść od barwy głosu

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "models", "voice")
WEIGHTS = {
    "WavLM-Large.pt": "https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt",
    "prematch_g_02500000.pt":
        "https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt",
}


def _weights(name):
    path = os.path.abspath(os.path.join(MODEL_DIR, name))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        size = "ok. 1,2 GB" if name.startswith("WavLM") else "ok. 65 MB"
        print(f"Pobieram {name} (jednorazowo, {size})...")
        tmp = path + ".part"
        urllib.request.urlretrieve(WEIGHTS[name], tmp)
        os.replace(tmp, path)
    return path


def pick_device(pref="auto"):
    """Wybiera kartę graficzną, jeśli się da.

    cuda = NVIDIA, a także AMD z PyTorch w wersji ROCm (Linux, nowsze wersje też Windows).
    dml  = DirectML: dowolna karta na Windows (AMD, Intel, NVIDIA), pakiet torch-directml.
    """
    if pref == "dml" or pref == "auto":
        if pref == "dml" or not torch.cuda.is_available():
            try:
                import torch_directml
                return torch_directml.device()
            except ImportError:
                if pref == "dml":
                    raise SystemExit("Brak pakietu torch-directml (pip install torch-directml)")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def device_name(dev):
    if dev.type == "cuda":
        name = torch.cuda.get_device_name(dev)
        return f"{name} ({'ROCm' if torch.version.hip else 'CUDA'})"
    if dev.type == "privateuseone":
        return "DirectML"
    return dev.type.upper()


def load_audio(path, sr=SR):
    """Wczytuje plik audio jako mono float32 w zadanej częstotliwości."""
    try:
        wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        raise SystemExit(f"Nie mogę wczytać {path} ({e}). Użyj pliku wav, mp3, flac albo ogg.")
    wav = wav.mean(axis=1)
    if file_sr != sr:
        import soxr
        wav = soxr.resample(wav, file_sr, sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


class VoiceModel:
    def __init__(self, device="auto", half=False):
        import warnings
        warnings.filterwarnings("ignore", message=".*weight_norm.*")  # ostrzeżenie z kodu modeli
        self.device = pick_device(device)
        self.half = half and self.device.type == "cuda"
        self.dtype = torch.float16 if self.half else torch.float32

        ckpt = torch.load(_weights("WavLM-Large.pt"), map_location="cpu", weights_only=False)
        self.wavlm = WavLM(WavLMConfig(ckpt["cfg"]))
        self.wavlm.load_state_dict(ckpt["model"])
        self.wavlm.eval().to(self.device, self.dtype)
        del ckpt

        import json
        with open(os.path.join(HERE, "knnvc", "hifigan", "config_v1_wavlm.json")) as f:
            self.hifigan = HiFiGAN(AttrDict(json.load(f)))
        state = torch.load(_weights("prematch_g_02500000.pt"), map_location="cpu",
                           weights_only=False)
        self.hifigan.load_state_dict(state["generator"])
        self.hifigan.eval()
        self.hifigan.remove_weight_norm()
        self.hifigan.to(self.device, self.dtype)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True  # stały rozmiar bloków = szybciej

    @torch.no_grad()  # nie inference_mode: DirectML go nie obsługuje
    def features(self, wav):
        """Dźwięk 16 kHz (n,) -> wektory (n // 320 - 1, 1024) na karcie."""
        x = torch.as_tensor(wav, dtype=self.dtype, device=self.device)[None]
        return self.wavlm.extract_features(x, output_layer=LAYER, ret_layer_results=False)[0][0]

    @torch.no_grad()  # nie inference_mode: DirectML go nie obsługuje
    def vocode(self, feats):
        """Wektory (n, 1024) -> dźwięk 16 kHz (n * 320,) jako numpy."""
        y = self.hifigan(feats[None].to(self.dtype))
        return y.squeeze().float().cpu().numpy()

    @torch.no_grad()  # nie inference_mode: DirectML go nie obsługuje
    def match(self, query, pool, k=4):
        """Zastępuje każdy wektor query średnią z k najbliższych (kosinusowo) z pool."""
        q = F.normalize(query.float(), dim=-1)
        sims = q @ pool.normed.T
        idx = sims.topk(k, dim=-1).indices
        return pool.feats[idx].mean(dim=1)

    @torch.no_grad()  # nie inference_mode: DirectML go nie obsługuje
    def build_pool(self, wav, chunk_s=20):
        """Baza wektorów docelowego głosu. Długie nagranie liczymy kawałkami."""
        n = int(chunk_s * SR)
        parts = [self.features(wav[i:i + n]) for i in range(0, len(wav), n)
                 if len(wav[i:i + n]) > 2 * HOP]
        return VoicePool(torch.cat(parts).float())

    def load_target(self, path, use_cache=True, max_minutes=8.0):
        """Wczytuje próbkę docelowego głosu (z pamięcią podręczną na dysku).

        Z bardzo długich próbek bierzemy równomiernie rozłożone fragmenty, odpowiadające
        `max_minutes` minutom. Powyżej kilku minut jakość prawie nie rośnie, a każdy blok
        mowy liczyłby się coraz dłużej (porównanie z każdym fragmentem próbki).
        """
        with open(path, "rb") as f:
            key = hashlib.sha1(f.read()).hexdigest()[:16]
        cache = os.path.abspath(os.path.join(MODEL_DIR, "cache", f"{key}.pt"))
        if use_cache and os.path.exists(cache):
            feats = torch.load(cache, map_location="cpu")
            pool = VoicePool(feats.to(self.device))
        else:
            wav = trim_silence(load_audio(path))
            seconds = len(wav) / SR
            print(f"Próbka głosu: {seconds:.0f} s mowy")
            if seconds < 30:
                print("  uwaga: mniej niż 30 s mowy, głos będzie mniej podobny i bardziej „metaliczny”")
            pool = self.build_pool(wav)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            torch.save(pool.feats.cpu(), cache)
        max_frames = int(max_minutes * 60 * SR / HOP) if max_minutes else 0
        if max_frames and len(pool) > max_frames:
            idx = torch.linspace(0, len(pool) - 1, max_frames, device=pool.feats.device).long()
            print(f"Próbka ma {len(pool) * HOP / SR / 60:.0f} min mowy; używam równomiernie "
                  f"wybranych fragmentów odpowiadających {max_minutes:g} min (szybciej na żywo, "
                  "--max-ref-min zmienia limit)")
            pool = VoicePool(pool.feats[idx])
        return pool


class VoicePool:
    def __init__(self, feats):
        self.feats = feats
        self.normed = F.normalize(feats, dim=-1)

    def __len__(self):
        return len(self.feats)


def trim_silence(wav, frame=HOP, thresh_db=-45, keep=10):
    """Usuwa długie cisze z próbki, zostawiając krótkie przerwy (potrzebne do ciszy w wyniku)."""
    n = len(wav) // frame
    if n == 0:
        return wav
    frames = wav[:n * frame].reshape(n, frame)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    loud = db > max(thresh_db, db.max() - 50)
    keep_mask = np.zeros(n, bool)
    for i in np.flatnonzero(loud):
        keep_mask[max(0, i - keep):i + keep + 1] = True
    return frames[keep_mask].reshape(-1)
