"""Zmiana głosu na żywo (bez kamery).

    python voice.py --list-devices
    python voice.py --target probka.wav                        # mikrofon -> słuchawki
    python voice.py --target probka.wav --output "CABLE Input"  # wirtualny mikrofon (Discord itp.)
    python voice.py --target probka.wav --file ja.wav --out wynik.wav   # test na nagraniu
"""
import argparse
import time

import numpy as np
import soundfile as sf


def add_voice_args(ap, prefix=""):
    ap.add_argument(f"--{prefix}block-ms", type=int, default=100,
                    help="wielkość bloku w ms (mniej = mniejsze opóźnienie, większe obciążenie)")
    ap.add_argument(f"--{prefix}lookahead-ms", type=int, default=40,
                    help="podgląd w przód w ms (0 = najszybciej, odrobinę gorsza jakość)")
    ap.add_argument(f"--{prefix}device", default="auto",
                    help="auto, cuda (NVIDIA/AMD ROCm), dml (DirectML, Windows), cpu")
    ap.add_argument(f"--{prefix}half", action="store_true", help="połowiczna precyzja (szybciej na karcie)")
    ap.add_argument(f"--{prefix}k", type=int, default=4, help="ilu sąsiadów uśredniać (więcej = gładziej)")
    ap.add_argument(f"--{prefix}monitor", nargs="?", const="", default=None, metavar="URZĄDZENIE",
                    help="odsłuch: słyszysz nowy głos w słuchawkach, gdy wyjście idzie do kabla "
                         "(bez nazwy = domyślne słuchawki)")
    ap.add_argument(f"--{prefix}monitor-volume", type=float, default=0.7,
                    help="głośność odsłuchu 0..1")
    ap.add_argument(f"--{prefix}max-ref-min", type=float, default=8.0,
                    help="ile minut z próbki używać (dłuższa = wolniej, a niewiele lepiej); 0 = całość")
    ap.add_argument(f"--{prefix}gate-db", type=float, default=-48.0,
                    help="bramka szumów: poniżej tej głośności cisza (podnieś przy szumie w tle)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--list-devices", action="store_true", help="pokaż mikrofony i głośniki")
    ap.add_argument("--target", help="próbka docelowego głosu (wav/mp3/flac), najlepiej 1-5 min")
    ap.add_argument("--input", help="mikrofon: numer albo fragment nazwy")
    ap.add_argument("--output", help="wyjście: numer albo fragment nazwy")
    ap.add_argument("--file", help="zamiast mikrofonu przerób ten plik (podgląd jakości)")
    ap.add_argument("--out", default="wynik_glos.wav")
    add_voice_args(ap)
    args = ap.parse_args()

    if args.list_devices:
        from voicefx.live import list_devices
        list_devices()
        return
    if not args.target:
        ap.error("podaj --target probka.wav")

    from voicefx.model import SR, VoiceModel, device_name, load_audio
    model = VoiceModel(args.device, half=args.half)
    print(f"Liczę na: {device_name(model.device)}")

    if args.file:
        from voicefx.stream import convert_file
        pool = model.load_target(args.target, max_minutes=args.max_ref_min)
        wav = load_audio(args.file)
        t = time.time()
        out, conv = convert_file(model, pool, wav, block_ms=args.block_ms,
                                 lookahead_ms=args.lookahead_ms, k=args.k, gate_db=args.gate_db)
        took = time.time() - t
        sf.write(args.out, out, SR)
        print(f"Zapisano {args.out}. Blok {conv.B * 20} ms liczy się średnio "
              f"{conv.mean_step_ms():.0f} ms -> {'nadąża na żywo' if conv.mean_step_ms() < conv.B * 18 else 'NIE nadąża na żywo, zwiększ --block-ms'}"
              f" ({len(wav) / SR:.1f} s nagrania w {took:.1f} s)")
        return

    from voicefx.live import LiveVoice
    live = LiveVoice(args.target, args.input, args.output, block_ms=args.block_ms,
                     lookahead_ms=args.lookahead_ms, k=args.k, gate_db=args.gate_db, model=model,
                     max_ref_min=args.max_ref_min, monitor=args.monitor,
                     monitor_volume=args.monitor_volume)
    live.start()
    print("Mów! Enter = przełącz głos nowy/Twój, q + Enter = wyjście")
    try:
        import threading
        stop = threading.Event()

        def keys():
            while not stop.is_set():
                cmd = input().strip().lower()
                if cmd == "q":
                    stop.set()
                else:
                    print("Głos:", "nowy" if live.toggle() else "Twój")
        threading.Thread(target=keys, daemon=True).start()
        while not stop.is_set():
            time.sleep(2)
            print(f"\r{live.status()} | liczenie bloku {live.conv.mean_step_ms():.0f} ms "
                  f"| przerwy w dźwięku: {live.out.underruns}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        live.stop()


if __name__ == "__main__":
    main()
