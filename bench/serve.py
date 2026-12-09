"""Small HTTP transcription server for interactive testing (used by mic/mic.py and scripts/mic.sh).

Models load on first use and stay in memory (LRU, --max-loaded). Binds to 127.0.0.1 by default:
reach it from a laptop through an SSH tunnel rather than exposing it on the network.

  uv run python -m bench.serve                          # GPU node (CUDA)
  uv run python -m bench.serve --device mps             # Apple Silicon Mac
  uv run python -m bench.serve --preload nordlyd-1.7b-ro nb-whisper-large

API
  GET  /systems                         -> available + loaded systems, device
  POST /transcribe?systems=a,b&lang=nob[&keywords=...]
       body: an audio file (wav/flac/ogg/mp3...), any sample rate/channels
       -> {"duration": s, "results": [{"system", "text", "latency_s", "rtf", "truncated", "load_s"?, "note"?}]}
  lang: nob | nno | eng (eng = translate to English; Whisper uses task=translate)
"""
from __future__ import annotations

import argparse
import gc
import io
import os
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
import soundfile as sf

from bench.common import SYSTEMS
from bench.data import _to_16k_mono
from bench.models import load_system

LANGS = {"nob", "nno", "eng"}


class ModelCache:
    def __init__(self, device, dtype, max_loaded):
        self.device, self.dtype, self.max_loaded = device, dtype, max_loaded
        self.models: OrderedDict[str, object] = OrderedDict()
        self.lock = threading.Lock()  # one inference at a time; keeps latency numbers honest

    def get(self, name):
        if name in self.models:
            self.models.move_to_end(name)
            return self.models[name], None
        while len(self.models) >= self.max_loaded:
            old, _ = self.models.popitem(last=False)
            print(f"evicting {old}", flush=True)
            gc.collect()
            _empty_cache(self.device)
        t = time.perf_counter()
        print(f"loading {name} on {self.device} ({self.dtype or 'default dtype'}) ...", flush=True)
        model = load_system(name, device=self.device, dtype=self.dtype)
        load_s = time.perf_counter() - t
        # warm-up: the first call compiles/caches GPU kernels; keep that out of the first take's latency
        t = time.perf_counter()
        model.transcribe([np.zeros(16000, dtype=np.float32)], "nob")
        self.models[name] = model
        print(f"loaded {name} in {load_s:.1f} s, warm-up {time.perf_counter() - t:.1f} s", flush=True)
        return self.models[name], load_s


def _sync(device):
    import torch
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _empty_cache(device):
    import torch
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def default_device():
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def create_app(cache: ModelCache):
    from flask import Flask, jsonify, request

    app = Flask(__name__)

    @app.get("/systems")
    def systems():
        return jsonify(systems=[s for s in SYSTEMS], loaded=list(cache.models), device=cache.device,
                       dtype=cache.dtype or "per family")

    @app.post("/transcribe")
    def transcribe():
        names = [s for s in request.args.get("systems", "nordlyd-1.7b-ro").split(",") if s]
        lang = request.args.get("lang", "nob")
        keywords = request.args.get("keywords", "")
        bad = [s for s in names if s not in SYSTEMS]
        if bad:
            return jsonify(error=f"unknown systems: {', '.join(bad)}", systems=list(SYSTEMS)), 400
        if lang not in LANGS:
            return jsonify(error=f"unknown lang {lang!r}; use one of {sorted(LANGS)}"), 400
        try:
            audio, sr = sf.read(io.BytesIO(request.get_data()), dtype="float32", always_2d=True)
        except Exception as e:
            return jsonify(error=f"could not decode audio: {e}"), 400
        audio = _to_16k_mono(audio, sr)
        duration = len(audio) / 16000
        results = []
        for name in names:
            spec = SYSTEMS[name]
            res = dict(system=name)
            print(f"[{name}] transcribing {duration:.1f} s of audio (lang={lang}{', keywords' if keywords else ''})",
                  flush=True)
            with cache.lock:
                try:
                    model, load_s = cache.get(name)
                    if load_s is not None:
                        res["load_s"] = round(load_s, 2)
                    # Nordlyd: keywords as system text; Whisper (transformers): as its previous-text prompt
                    kw = keywords if spec["kind"] in ("nordlyd", "whisper") else ""
                    notes = []
                    if keywords and not kw:
                        notes.append("keywords ignored for this system")
                    if lang == "eng" and spec["kind"] == "whisper":
                        notes.append("Whisper task=translate; NB-Whisper and turbo models may answer in Norwegian")
                    if notes:
                        res["note"] = "; ".join(notes)
                    _sync(cache.device)
                    t = time.perf_counter()
                    out = model.transcribe([audio], lang, keywords=kw)[0]
                    _sync(cache.device)
                    dt = time.perf_counter() - t
                    res.update(text=out["text"], truncated=out["truncated"], latency_s=round(dt, 3),
                               rtf=round(dt / max(duration, 1e-6), 4))
                except Exception as e:  # report per system, keep serving
                    res["error"] = f"{type(e).__name__}: {e}"
            results.append(res)
            print(f"[{name}] {duration:.1f}s audio -> {res.get('latency_s', '-')}s: {res.get('text', res.get('error'))}",
                  flush=True)
        return jsonify(duration=round(duration, 2), lang=lang, results=results)

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("NB_PORT", 8765)))
    p.add_argument("--device", default=None, help="cuda:0 | mps | cpu (default: best available)")
    p.add_argument("--dtype", default=None,
                   help="default: per family on GPU/MPS (Nordlyd/Qwen bfloat16, Whisper float16); float32 on CPU")
    p.add_argument("--max-loaded", type=int, default=4, help="models kept in memory at once")
    p.add_argument("--preload", nargs="*", default=[], choices=list(SYSTEMS))
    p.add_argument("--exit-on-stdin-eof", action="store_true",
                   help="exit when stdin closes (lets scripts/mic.sh stop a server it started over ssh)")
    a = p.parse_args()
    device = a.device or default_device()
    dtype = a.dtype  # None = each family's standard (Nordlyd/Qwen bf16, Whisper fp16, CPU fp32)
    if a.exit_on_stdin_eof:
        def watch():
            sys.stdin.read()
            print("stdin closed, exiting", flush=True)
            os._exit(0)
        threading.Thread(target=watch, daemon=True).start()
    cache = ModelCache(device, dtype, max(a.max_loaded, len(a.preload), 1))
    for name in a.preload:
        cache.get(name)
    print(f"serving on http://{a.host}:{a.port}  device={device} dtype={dtype or 'per family'}", flush=True)
    create_app(cache).run(host=a.host, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
