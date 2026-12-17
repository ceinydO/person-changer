"""Zmiana głosu w kawałkach (na żywo).

Dźwięk przychodzi z mikrofonu małymi blokami (domyślnie 100 ms). Dla każdego bloku:

  [ kontekst z przeszłości (1 s) | nowy blok | podgląd w przód ]
                                             ^ te 40 ms jeszcze nie wychodzi

1. WavLM liczy wektory dla całego okna. Kontekst z przeszłości daje modelowi pewność,
   jak brzmią sąsiednie głoski; „podgląd w przód” sprawia, że końcówka bloku też jest
   policzona dobrze (WavLM patrzy w obie strony).
2. kNN podmienia wektory nowego bloku na wektory docelowego głosu.
3. HiFi-GAN syntetyzuje dźwięk z kilkoma poprzednimi wektorami jako kontekstem.
   Ostatnie 20 ms bez kontekstu z przodu zostawiamy i płynnie przenikamy z następnym
   blokiem, więc nie ma trzasków na łączeniach.

Opóźnienie algorytmu = blok + podgląd + przenikanie (domyślnie 100 + 40 + 20 = 160 ms),
do tego czas liczenia na karcie i bufory karty dźwiękowej.
"""
import time

import numpy as np
import torch

from .model import HOP, SR


class StreamingConverter:
    def __init__(self, model, pool, block_ms=100, lookahead_ms=40, context_ms=1000,
                 vocoder_context=16, xfade=HOP, k=4, gate_db=-48.0):
        self.model, self.pool, self.k = model, pool, k
        self.B = max(1, round(block_ms / 20))          # wektory na blok
        self.L = max(0, round(lookahead_ms / 20))       # wektory podglądu
        self.C = max(4, round(context_ms / 20))         # wektory kontekstu
        self.Cv = vocoder_context
        self.X = xfade
        self.win_len = (self.C + self.B + self.L + 1) * HOP
        self.gate_db = gate_db
        self.reset()

    # -- informacje ------------------------------------------------------------------
    @property
    def block_samples(self):
        return self.B * HOP

    @property
    def algorithmic_latency_ms(self):
        return (self.B + self.L) * 20 + self.X / SR * 1000

    # -- stan ------------------------------------------------------------------------
    def reset(self):
        self.pending = np.zeros(0, np.float32)
        self.window = np.zeros(self.win_len, np.float32)
        self.voc_hist = None
        self.prev_tail = np.zeros(self.X, np.float32)
        self.gain = 1.0
        self.gate = 0.0
        self.step_times = []

    def push(self, x):
        """Dokłada próbki 16 kHz, zwraca gotowy przetworzony dźwięk (może być pusty)."""
        self.pending = np.concatenate([self.pending, np.asarray(x, np.float32)])
        out = []
        n = self.block_samples
        while len(self.pending) >= n:
            block, self.pending = self.pending[:n], self.pending[n:]
            t = time.perf_counter()
            out.append(self._step(block))
            self.step_times.append(time.perf_counter() - t)
            del self.step_times[:-50]
        return np.concatenate(out).astype(np.float32, copy=False) if out else np.zeros(0, np.float32)

    def mean_step_ms(self):
        return 1000 * float(np.mean(self.step_times)) if self.step_times else 0.0

    # -- jeden krok --------------------------------------------------------------------
    def _step(self, block):
        m, B, L, X = self.model, self.B, self.L, self.X
        self.window = np.concatenate([self.window[len(block):], block])

        feats = m.features(self.window)                 # (C+B+L, 1024)
        n = feats.shape[0]
        new = feats[n - L - B:n - L] if L else feats[n - B:]
        conv = m.match(new, self.pool, self.k)          # (B, 1024)

        if self.voc_hist is None:
            # pierwszy blok: kontekst syntezatora = cisza z bazy
            quiet = self.pool.feats[self.pool.feats.norm(dim=-1).argmin()]
            self.voc_hist = quiet.expand(self.Cv, -1).clone()
        voc_in = torch.cat([self.voc_hist, conv.to(self.voc_hist.dtype)])
        audio = m.vocode(voc_in)
        self.voc_hist = voc_in[-self.Cv:]

        start = self.Cv * HOP - X
        out = audio[start:start + B * HOP].copy()
        if X:
            ramp = np.linspace(0, 1, X, dtype=np.float32)
            out[:X] = self.prev_tail * (1 - ramp) + out[:X] * ramp
            self.prev_tail = audio[-X:].copy()

        # wejście odpowiadające czasowo temu blokowi (bramka szumów i głośność)
        end = len(self.window) - L * HOP - HOP
        src = self.window[max(0, end - B * HOP):end]
        return self._level(out, src)

    def _level(self, out, src):
        """Bramka szumów (cisza, gdy nie mówisz) i głośność zbliżona do Twojej."""
        rms_in = float(np.sqrt(np.mean(src ** 2)) + 1e-9)
        rms_out = float(np.sqrt(np.mean(out ** 2)) + 1e-9)
        db_in = 20 * np.log10(rms_in)

        target_gate = 1.0 if db_in > self.gate_db else 0.0
        # szybkie otwarcie, wolniejsze zamknięcie, płynnie w obrębie bloku
        g0 = self.gate
        g1 = target_gate if target_gate > g0 else max(target_gate, g0 - 0.35)
        self.gate = g1
        gate = np.linspace(g0, g1, len(out), dtype=np.float32)

        if db_in > self.gate_db:
            want = np.clip(rms_in / rms_out, 0.3, 4.0)
            self.gain = 0.8 * self.gain + 0.2 * want
        gain = np.float32(self.gain * 1.4)  # mowa po konwersji brzmi nieco ciszej
        y = out * gain * gate
        if np.abs(y).max() > 0.8:  # miękkie ograniczenie zamiast przesteru
            y = np.tanh(y * 1.2) / 1.2
        return y.astype(np.float32, copy=False)


def convert_file(model, pool, wav, **kwargs):
    """Przepuszcza całe nagranie przez tę samą ścieżkę co na żywo (do testów i podglądu)."""
    conv = StreamingConverter(model, pool, **kwargs)
    chunk = 160  # 10 ms, jak z mikrofonu
    out = [conv.push(wav[i:i + chunk]) for i in range(0, len(wav), chunk)]
    out.append(conv.push(np.zeros(conv.block_samples * 3, np.float32)))  # dopchnięcie końcówki
    return np.concatenate(out), conv
