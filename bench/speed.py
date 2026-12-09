"""Latency, real-time factor and peak VRAM vs. audio length, batch size 1.

Builds long clips by concatenating FLEURS test clips (0.3 s silence between them), so each long clip
also has a reference transcript: we report long-form WER too (Nordlyd decodes up to 20 min in one pass,
NB-Whisper goes through the HF pipeline's 30 s chunking).

  uv run python -m bench.speed
  uv run python -m bench.speed --systems nordlyd-1.7b-ro --lengths 5 30 --reps 1
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import traceback

import numpy as np
import soundfile as sf

from bench.common import DATA_DIR, RESULTS_DIR, SYSTEMS, VramSampler, env_info, load_manifest
from bench.models import load_system
from bench.normalize import basic

SR = 16000
DEFAULT_LENGTHS = [5, 15, 30, 60, 120, 300, 600]
DEFAULT_SYSTEMS = ["nordlyd-1.7b-ro", "nordlyd-0.6b-ro", "nb-whisper-large", "nb-whisper-large-distil-turbo-beta",
                   "nb-whisper-medium", "nb-whisper-small", "whisper-large-v3-turbo"]


def build_clips(lengths):
    """Greedy concatenation of FLEURS clips until >= target length; deterministic."""
    rows = load_manifest("fleurs_nb")
    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    out_dir = DATA_DIR / "speed"
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for L in lengths:
        parts, refs, total = [], [], 0.0
        # start each length at a different offset so short clips are not prefixes of long ones;
        # only take clips that keep us within target + 10 %, so 5 s really is ~5 s
        start = (L * 7) % len(rows)
        order = [rows[(start + i) % len(rows)] for i in range(len(rows))]
        for r in order:
            d = r["duration"] + 0.3
            if total + d > L * 1.1 + 0.5:
                continue
            a, _ = sf.read(r["audio_path"], dtype="float32")
            parts += [a, gap]; refs.append(r["ref"]); total += d
            if total >= L * 0.9:
                break
        if not parts:  # nothing short enough: fall back to the shortest clip
            r = min(rows, key=lambda r: r["duration"])
            parts, refs = [sf.read(r["audio_path"], dtype="float32")[0], gap], [r["ref"]]
        audio = np.concatenate(parts)
        path = out_dir / f"concat_{L}s.wav"
        sf.write(path, audio, SR, subtype="PCM_16")
        clips.append(dict(target_s=L, duration=len(audio) / SR, ref=" ".join(refs), audio=audio, path=str(path)))
    return clips


def wer(ref, hyp):
    import jiwer
    r, h = basic(ref), basic(hyp)
    return 100 * jiwer.wer(r, h) if h else 100.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS, choices=list(SYSTEMS))
    p.add_argument("--lengths", nargs="+", type=int, default=DEFAULT_LENGTHS)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", default=str(RESULTS_DIR / "speed.jsonl"))
    a = p.parse_args()

    import torch
    clips = build_clips(a.lengths)
    print("clips:", ", ".join(f"{c['duration']:.0f}s" for c in clips))
    out = open(a.out, "a", encoding="utf-8")
    env = env_info()
    for system in a.systems:
        print(f"== {system}", flush=True)
        model = None
        try:
            t0 = time.perf_counter()
            model = load_system(system, device=a.device, dtype=a.dtype)
            load_s = time.perf_counter() - t0
            base_alloc = torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else None
            model.transcribe([clips[0]["audio"]], "nob")  # warm-up
            for c in clips:
                lats, res = [], None
                if torch.cuda.is_available():
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                try:
                    with VramSampler() as v:
                        for _ in range(a.reps):
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            t = time.perf_counter()
                            res = model.transcribe([c["audio"]], "nob")[0]
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            lats.append(time.perf_counter() - t)
                    rec = dict(system=system, target_s=c["target_s"], duration=c["duration"], reps=a.reps,
                               lat_med_s=statistics.median(lats), lat_all_s=lats,
                               rtf=statistics.median(lats) / c["duration"],
                               n_tokens=res["n_tokens"], truncated=res["truncated"], wer=wer(c["ref"], res["text"]),
                               hyp=res["text"], weights_mb=base_alloc,
                               torch_peak_alloc_mb=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
                               nvml_peak_used_mb=v.peak_mb or None, load_s=load_s, env=env)
                    print(f"  {c['duration']:6.0f}s  lat {rec['lat_med_s']:7.2f}s  RTF {rec['rtf']:.4f}  "
                          f"WER {rec['wer']:5.1f}  peak {rec['torch_peak_alloc_mb'] or 0:7.0f} MB"
                          f"{'  TRUNCATED' if rec['truncated'] else ''}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    rec = dict(system=system, target_s=c["target_s"], duration=c["duration"], error="OOM", env=env)
                    print(f"  {c['duration']:6.0f}s  OOM", flush=True)
                    torch.cuda.empty_cache()
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        except Exception:
            traceback.print_exc()
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    out.close()


if __name__ == "__main__":
    main()
