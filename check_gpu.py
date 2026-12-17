"""Sprawdza, czy karta graficzna jest używana i czy wszystko nadąża na żywo.

    python check_gpu.py
"""
import platform
import sys
import time

import numpy as np

OK, BAD = "[OK]  ", "[!!]  "


def check_face():
    print("\n== Podmiana twarzy AI (onnxruntime) ==")
    try:
        import onnxruntime as ort
    except ImportError:
        print(BAD + "brak onnxruntime. Windows + AMD: pip install onnxruntime-directml")
        return
    prov = ort.get_available_providers()
    print(f"onnxruntime {ort.__version__}, dostępne: {', '.join(prov)}")
    if prov == ["CPUExecutionProvider"] or set(prov) <= {"CPUExecutionProvider", "AzureExecutionProvider"}:
        print(BAD + "tylko procesor. Windows + AMD: pip uninstall onnxruntime && "
                    "pip install onnxruntime-directml")
    from facefx.aiswap import AISwapper
    ai = AISwapper()
    print(f"używany: {ai.provider}")
    target = np.random.rand(1, 3, 128, 128).astype(np.float32)
    latent = np.random.rand(1, 512).astype(np.float32)
    latent /= np.linalg.norm(latent)
    run = lambda: ai.swapper.run(None, {"target": target, "source": latent})
    for _ in range(3):
        run()  # rozgrzewka
    n = 20 if ai.on_gpu else 3
    t = time.perf_counter()
    for _ in range(n):
        run()
    ms = (time.perf_counter() - t) / n * 1000
    fps = 1000 / (ms + 25)  # + śledzenie twarzy i reszta klatki (orientacyjnie)
    print((OK if ms < 30 else BAD) + f"jedna twarz: {ms:.0f} ms -> ok. {fps:.0f} klatek/s z kamerą")


def check_voice():
    print("\n== Zmiana głosu (PyTorch) ==")
    try:
        import torch
    except ImportError:
        print(BAD + "brak torch. Windows + AMD: pip install torch-directml")
        return
    from voicefx.model import VoiceModel, VoicePool, device_name
    from voicefx.stream import StreamingConverter
    print(f"torch {torch.__version__}")
    model = VoiceModel("auto")
    print(f"używany: {device_name(model.device)}")
    if model.device.type == "cpu":
        print(BAD + "tylko procesor. Windows + AMD: pip install torch-directml")
    pool = VoicePool(torch.randn(3000, 1024, device=model.device))  # jak minuta próbki
    noise = (np.random.randn(16000 * 3) * 0.05).astype(np.float32)
    for block in (100, 60):
        conv = StreamingConverter(model, pool, block_ms=block)
        conv.push(noise[:16000])           # rozgrzewka
        conv.step_times.clear()
        conv.push(noise)
        ms = conv.mean_step_ms()
        ok = ms < block * 0.8
        print((OK if ok else BAD) + f"blok {block} ms liczy się {ms:.0f} ms -> "
              f"{'nadąża' if ok else 'nie nadąża'}"
              f" (opóźnienie algorytmu {conv.algorithmic_latency_ms:.0f} ms + liczenie)")


def check_audio():
    print("\n== Dźwięk ==")
    try:
        import sounddevice as sd
        from voicefx.live import _api_name, find_device, headset_output_for
    except Exception as e:
        print(BAD + f"sounddevice nie działa: {e}")
        return
    found = {}
    for kind in ("input", "output"):
        try:
            i = find_device(None, kind)
            if kind == "output" and found.get("input") is not None:
                fixed = headset_output_for(found["input"], i)
                if fixed != i:
                    print("        (słuchawki Bluetooth w trybie rozmowy: wyjście zmienione na ich "
                          "zestaw słuchawkowy)")
                    i = fixed
            found[kind] = i
            d = sd.query_devices(i, kind)
            print(f"{'mikrofon' if kind == 'input' else 'wyjście  '}: {d['name']} "
                  f"[{_api_name(sd, d)}], {int(d['default_samplerate'])} Hz")
        except Exception as e:
            print(BAD + f"brak urządzenia ({kind}): {e}")


if __name__ == "__main__":
    print(f"Python {platform.python_version()} ({platform.architecture()[0]}), "
          f"{platform.system()} {platform.release()}")
    for fn in (check_face, check_voice, check_audio):
        try:
            fn()
        except Exception as e:
            import traceback
            print(BAD + f"błąd: {type(e).__name__}: {e}")
            for line in traceback.format_exc().strip().splitlines()[-7:-1]:
                print("      " + line)
    print()
