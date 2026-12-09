# /// script
# requires-python = ">=3.10"
# dependencies = ["sounddevice>=0.4", "soundfile>=0.12", "numpy", "requests"]
# ///
"""Push-to-talk microphone tester: record on this machine, transcribe with one or more systems on a
bench.serve server (the GPU node through an SSH tunnel, or a local server), print results side by side.

  uv run mic/mic.py                                   # server at http://127.0.0.1:8765
  uv run mic/mic.py --systems nordlyd-1.7b-ro,nb-whisper-large,whisper-large-v3
  uv run mic/mic.py --file some.wav other.m4a         # send files instead of recording
  uv run mic/mic.py --list-devices                    # which microphones exist
  uv run mic/mic.py --input-device "MacBook Pro"      # pick one by (part of) its name or index
  scripts/mic.sh <ssh-host>                           # also starts the server on the node + tunnel

At the prompt:  Enter = start/stop recording   :again = resend last take   :lang nno|nob|eng
                :sys a,b,c   :kw some keywords   :kw (clear)   :list   :play   :q
macOS: the first run asks for microphone access for your terminal app
(System Settings > Privacy & Security > Microphone).
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import textwrap
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf

DEFAULT_SYSTEMS = "nordlyd-1.7b-ro,nordlyd-0.6b-ro,nb-whisper-large,whisper-large-v3-turbo"
BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


def record(samplerate: int, device=None) -> np.ndarray:
    """Record until Enter is pressed, showing elapsed time and a level meter."""
    chunks, stop = [], threading.Event()

    def cb(indata, frames, t, status):
        chunks.append(indata.copy())

    def meter():
        t0 = time.time()
        while not stop.is_set():
            rms = float(np.sqrt(np.mean(chunks[-1] ** 2))) if chunks else 0.0
            db = 20 * np.log10(max(rms, 1e-6))          # dBFS; speech is roughly -40..-10
            bar = "#" * int(np.clip((db + 60) / 50 * 30, 0, 30))  # -60 dB = empty, -10 dB = full
            sys.stdout.write(f"\r  ● REC {time.time() - t0:5.1f}s  [{bar:<30}]  Enter to stop ")
            sys.stdout.flush()
            stop.wait(0.1)

    with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32", device=device, callback=cb):
        th = threading.Thread(target=meter, daemon=True)
        th.start()
        input()
        stop.set()
        th.join()
    sys.stdout.write("\r" + " " * 70 + "\r")
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, dtype=np.float32)


def to_wav(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def send(server, wav: bytes, systems, lang, keywords):
    print(f"{DIM}… transcribing with {', '.join(systems)} (a model's first use downloads/loads it; "
          f"progress shows in the server output){RESET}", flush=True)
    params = dict(systems=",".join(systems), lang=lang)
    if keywords:
        params["keywords"] = keywords
    r = requests.post(f"{server}/transcribe", params=params, data=wav,
                      headers={"Content-Type": "application/octet-stream"}, timeout=1800)
    if r.status_code != 200:
        raise RuntimeError(r.text)
    return r.json()


def show(resp):
    width = min(shutil.get_terminal_size().columns, 110) - 4
    print(f"{DIM}{resp['duration']:.1f} s audio, lang={resp['lang']}{RESET}")
    for res in resp["results"]:
        if "error" in res:
            print(f"  {BOLD}{res['system']}{RESET}  ERROR {res['error']}")
            continue
        meta = f"{res['latency_s'] * 1000:.0f} ms, RTF {res['rtf']:.3f}"
        if "load_s" in res:
            meta += f", first load {res['load_s']:.0f} s"
        if res.get("truncated"):
            meta += ", TRUNCATED"
        if res.get("note"):
            meta += f", {res['note']}"
        print(f"  {BOLD}{res['system']}{RESET}  {DIM}({meta}){RESET}")
        for line in textwrap.wrap(res["text"] or "(empty)", width) or [""]:
            print(f"    {line}")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://127.0.0.1:8765")
    p.add_argument("--systems", default=DEFAULT_SYSTEMS, help="comma-separated; see :list")
    p.add_argument("--lang", default="nob", choices=["nob", "nno", "eng"])
    p.add_argument("--keywords", default="", help="names/terms hint (Nordlyd: keywords; Whisper: initial prompt)")
    p.add_argument("--file", nargs="+", help="transcribe these files and exit")
    p.add_argument("--save", default=str(Path(__file__).parent / "recordings"),
                   help="directory to keep takes in ('' to disable). Not committed to git.")
    p.add_argument("--input-device", default=None,
                   help="microphone: index or part of its name (see --list-devices); default = system input device")
    p.add_argument("--list-devices", action="store_true")
    a = p.parse_args()

    if a.list_devices:
        print(sd.query_devices())
        return
    server, systems, lang, keywords = a.server.rstrip("/"), a.systems.split(","), a.lang, a.keywords
    try:
        info = requests.get(f"{server}/systems", timeout=5).json()
    except Exception as e:
        sys.exit(f"cannot reach {server} ({e}).\nStart one: scripts/mic.sh <ssh-host>  or  scripts/mic.sh --local")
    bad = [s for s in systems if s not in info["systems"]]
    if bad:
        sys.exit(f"unknown systems {bad}; available: {', '.join(info['systems'])}")
    print(f"server {server}: device={info['device']} dtype={info['dtype']} loaded={info['loaded'] or 'none yet'}")

    if a.file:
        for f in a.file:
            audio, sr = sf.read(f, dtype="float32", always_2d=True)
            print(f"{BOLD}{f}{RESET}")
            show(send(server, to_wav(audio.mean(1), sr), systems, lang, keywords))
        return

    dev = sd.query_devices(a.input_device, "input")
    sr = int(dev["default_samplerate"])
    print(f"microphone: {BOLD}{dev['name']}{RESET} ({sr} Hz)"
          + ("" if a.input_device else "  [system default input; pick another with --input-device, see --list-devices]"))
    save = Path(a.save) if a.save else None
    print(__doc__.split("At the prompt:")[1].split("macOS:")[0].strip())
    print(f"systems: {', '.join(systems)}   (first use of a model loads it; that take is slow)\n")
    last = None
    while True:
        try:
            cmd = input(f"[{lang}{' kw' if keywords else ''}] Enter to record > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if cmd in (":q", ":quit", "q"):
            break
        if cmd.startswith(":lang"):
            arg = cmd.split()[1] if len(cmd.split()) > 1 else ""
            if arg in ("nob", "nno", "eng"):
                lang = arg
            else:
                print(f"lang: {lang}  (use :lang nob | nno | eng)")
            continue
        if cmd.startswith(":sys"):
            systems = cmd.split(maxsplit=1)[1].split(",") if len(cmd.split()) > 1 else systems
            print("systems:", ", ".join(systems))
            continue
        if cmd.startswith(":kw"):
            keywords = cmd[3:].strip()
            print("keywords:", keywords or "(none)")
            continue
        if cmd == ":list":
            print(", ".join(requests.get(f"{server}/systems", timeout=5).json()["systems"]))
            continue
        if cmd == ":play":
            if last is not None:
                sd.play(last, sr); sd.wait()
            continue
        if cmd == ":again":
            if last is None:
                print("nothing recorded yet")
                continue
            audio = last
        elif cmd:
            print("unknown command")
            continue
        else:
            audio = record(sr, a.input_device)
            if len(audio) < sr * 0.3:
                print("too short, try again")
                continue
            last = audio
            if save:
                save.mkdir(parents=True, exist_ok=True)
                path = save / f"{datetime.now():%Y%m%d-%H%M%S}.wav"
                sf.write(path, audio, sr, subtype="PCM_16")
                print(f"{DIM}saved {path}{RESET}")
        try:
            show(send(server, to_wav(audio, sr), systems, lang, keywords))
        except Exception as e:
            print(f"request failed: {e}")


if __name__ == "__main__":
    main()
