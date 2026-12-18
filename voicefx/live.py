"""Zmiana głosu na żywo: mikrofon -> model -> słuchawki / wirtualny mikrofon.

Trzy wątki, żeby dźwięk nigdy nie czekał na model:
- wątek mikrofonu (sounddevice) tylko wrzuca próbki do kolejki,
- wątek roboczy przelicza je (StreamingConverter na karcie graficznej),
- wątek wyjścia (sounddevice) tylko odtwarza gotowe próbki z bufora.
"""
import collections
import queue
import re
import threading

import numpy as np
import soxr

from .model import SR, VoiceModel, device_name
from .stream import StreamingConverter


# Sterowniki dźwięku od najszybszego. Na Windowsie to samo urządzenie występuje kilka razy
# (MME, DirectSound, WASAPI...), a domyślny MME potrafi dołożyć 100+ ms opóźnienia.
PREFERRED_APIS = ["Windows WASAPI", "Core Audio", "ALSA", "JACK Audio Connection Kit",
                  "Windows DirectSound", "MME"]


def _api_name(sd, dev):
    return sd.query_hostapis(dev["hostapi"])["name"]


def _api_rank(sd, dev):
    name = _api_name(sd, dev)
    return PREFERRED_APIS.index(name) if name in PREFERRED_APIS else len(PREFERRED_APIS)


def find_device(spec, kind):
    """Urządzenie po numerze albo fragmencie nazwy (None = domyślne, przez najszybszy sterownik)."""
    import sounddevice as sd
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    if spec is None or spec == "":
        # domyślne urządzenie systemu, ale przez WASAPI zamiast MME
        for api in sd.query_hostapis():
            if api["name"] == "Windows WASAPI":
                idx = api["default_input_device" if kind == "input" else "default_output_device"]
                if idx is not None and idx >= 0:
                    return idx
        return None
    if str(spec).isdigit():
        return int(spec)
    devs = sd.query_devices()
    matches = [i for i, d in enumerate(devs)
               if d[key] > 0 and str(spec).lower() in d["name"].lower()]
    if not matches:
        raise SystemExit(f"Nie znalazłem urządzenia „{spec}” ({kind}). "
                         "Lista: python voice.py --list-devices")
    return min(matches, key=lambda i: _api_rank(sd, devs[i]))


def _model_name(name):
    """„Zestaw słuchawkowy (REDMI Buds 8 Lite)” -> „redmi buds 8 lite”."""
    m = re.search(r"\((.+)\)", name)
    return m.group(1).strip().lower() if m else None


def headset_output_for(input_idx, output_idx):
    """Słuchawki Bluetooth: gdy ich mikrofon jest w użyciu, Windows przełącza je w tryb
    rozmowy (HFP) i zwykłe wyjście „Słuchawki (X)” milknie; grać trzeba na „Zestaw
    słuchawkowy (X)”, czyli wyjściu o tej samej nazwie co mikrofon. Zwraca poprawione wyjście."""
    import sounddevice as sd
    i_dev = sd.query_devices(input_idx, "input")
    o_dev = sd.query_devices(output_idx, "output")
    same = _model_name(i_dev["name"])
    if not same or same != _model_name(o_dev["name"]) or i_dev["name"] == o_dev["name"]:
        return output_idx
    for j, d in enumerate(sd.query_devices()):
        if (d["max_output_channels"] > 0 and d["name"] == i_dev["name"]
                and d["hostapi"] == i_dev["hostapi"]):
            return j
    return output_idx


def list_devices():
    import sounddevice as sd
    print(sd.query_devices())
    print("\nPodawaj fragment nazwy (np. --output \"CABLE Input\"); program sam wybierze "
          "najszybszy sterownik (na Windows: WASAPI).")


class OutputBuffer:
    """Bufor wyjściowy z małym zapasem (jitter) i limitem, żeby opóźnienie nie rosło."""

    def __init__(self, sr, jitter_ms=30, max_ms=250):
        self.jitter = int(sr * jitter_ms / 1000)
        self.max = int(sr * max_ms / 1000)
        self.chunks = collections.deque()
        self.size = 0
        self.lock = threading.Lock()
        self.playing = False
        self.underruns = 0

    def write(self, x):
        if len(x) == 0:
            return
        with self.lock:
            self.chunks.append(x)
            self.size += len(x)
            while self.size > self.max and self.chunks:  # za dużo zaległości: wyrzucamy najstarsze
                self.size -= len(self.chunks.popleft())

    def read(self, n):
        out = np.zeros(n, np.float32)
        with self.lock:
            if not self.playing:
                if self.size < self.jitter:
                    return out
                self.playing = True
            filled = 0
            while filled < n and self.chunks:
                c = self.chunks[0]
                take = min(n - filled, len(c))
                out[filled:filled + take] = c[:take]
                filled += take
                if take == len(c):
                    self.chunks.popleft()
                else:
                    self.chunks[0] = c[take:]
                self.size -= take
            if filled < n:
                self.playing = False  # zabrakło: odczekaj na zapas, zamiast trzeszczeć
                self.underruns += 1
        return out


class LiveVoice:
    def __init__(self, target, input_device=None, output_device=None, block_ms=100,
                 lookahead_ms=40, device="auto", half=False, k=4, gate_db=-48.0,
                 jitter_ms=30, model=None, max_ref_min=8.0):
        self.model = model or VoiceModel(device, half=half)
        print(f"Zmiana głosu liczy na: {device_name(self.model.device)}")
        self.pool = self.model.load_target(target, max_minutes=max_ref_min)
        self.conv = StreamingConverter(self.model, self.pool, block_ms=block_ms,
                                       lookahead_ms=lookahead_ms, k=k, gate_db=gate_db)
        self.input_device = find_device(input_device, "input")
        self.output_device = find_device(output_device, "output")
        if not output_device:  # wyjście domyślne: dopasuj do słuchawek BT z mikrofonem
            try:
                fixed = headset_output_for(self.input_device, self.output_device)
                if fixed != self.output_device:
                    import sounddevice as sd
                    print("Mikrofon słuchawek Bluetooth przełącza je w tryb rozmowy, więc dźwięk "
                          f"idzie na: {sd.query_devices(fixed)['name']}")
                    self.output_device = fixed
            except Exception:
                pass
        self.jitter_ms = jitter_ms
        self.enabled = True
        self.running = False
        self.q = queue.Queue()
        self._warmup()

    def _warmup(self):
        """Kilka pustych bloków na start: karta ładuje i stroi swoje funkcje."""
        silence = np.zeros(self.conv.block_samples * 4, np.float32)
        self.conv.push(silence)
        self.conv.reset()

    # ---------------------------------------------------------------------------------
    def start(self):
        import sounddevice as sd
        in_info = sd.query_devices(self.input_device, "input")
        out_info = sd.query_devices(self.output_device, "output")
        self.in_sr = int(in_info["default_samplerate"])
        self.out_sr = int(out_info["default_samplerate"])
        self.out_ch = min(2, int(out_info["max_output_channels"]))
        self.rs_in = soxr.ResampleStream(self.in_sr, SR, 1, dtype="float32", quality="LQ")
        self.rs_out = soxr.ResampleStream(SR, self.out_sr, 1, dtype="float32", quality="LQ")
        self.rs_bypass = soxr.ResampleStream(SR, self.out_sr, 1, dtype="float32", quality="LQ")
        self.out = OutputBuffer(self.out_sr, self.jitter_ms)
        self.dev_latency_ms = 0.0

        def on_input(indata, frames, t, status):
            self.q.put(indata[:, 0].copy())

        def on_output(outdata, frames, t, status):
            outdata[:] = self.out.read(frames)[:, None]

        self.running = True
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.in_stream = sd.InputStream(device=self.input_device, channels=1,
                                        samplerate=self.in_sr, blocksize=int(self.in_sr / 100),
                                        dtype="float32", latency="low", callback=on_input)
        self.out_stream = sd.OutputStream(device=self.output_device, channels=self.out_ch,
                                          samplerate=self.out_sr,
                                          blocksize=int(self.out_sr / 100),
                                          dtype="float32", latency="low", callback=on_output)
        self.in_stream.start()
        self.out_stream.start()
        self.dev_latency_ms = 1000 * (self.in_stream.latency + self.out_stream.latency)
        print(f"Mikrofon: {in_info['name']} ({self.in_sr} Hz) -> wyjście: {out_info['name']} "
              f"({self.out_sr} Hz)")
        print(f"Szacowane opóźnienie: {self.latency_ms():.0f} ms")

    def _work(self):
        while self.running:
            try:
                x = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            self.process(x)

    def process(self, x):
        """Jeden kawałek z mikrofonu (w częstotliwości mikrofonu) -> bufor wyjściowy."""
        x16 = self.rs_in.resample_chunk(x)
        y16 = self.conv.push(x16)  # liczymy zawsze, żeby przełączenie było płynne
        if self.enabled:
            y = self.rs_out.resample_chunk(y16)
        else:
            y = self.rs_bypass.resample_chunk(x16)
            self.rs_out.resample_chunk(y16)
        self.out.write(y.astype(np.float32))

    def latency_ms(self):
        """Opóźnienie: algorytm + liczenie + bufor + karta dźwiękowa."""
        return (self.conv.algorithmic_latency_ms + self.conv.mean_step_ms() + self.jitter_ms
                + getattr(self, "dev_latency_ms", 0.0))

    def realtime_ok(self):
        """Czy karta nadąża (liczenie bloku krótsze niż sam blok)."""
        return self.conv.mean_step_ms() < self.conv.B * 20 * 0.9

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled

    def stop(self):
        self.running = False
        for s in ("in_stream", "out_stream"):
            if hasattr(self, s):
                getattr(self, s).stop()
                getattr(self, s).close()

    def status(self):
        if not self.running:
            return "glos: wyl."
        warn = "" if self.realtime_ok() else " NIE NADAZA"
        state = "nowy" if self.enabled else "Twoj"
        return f"glos: {state} ~{self.latency_ms():.0f} ms{warn}"
