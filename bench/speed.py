"""Latency, real-time factor, peak VRAM and long-form WER vs. audio length, batch size 1.

Long clips are concatenations of consecutive NB Samtale turns from one recording (no overlapping speech; 0.3 s gaps),
falling back to the next recording when one runs out; --source fleurs uses FLEURS clips instead (reader switches
every ~10 s). Every clip has a reference.
Every target length gets several different concatenations (--variants) and each clip never exceeds its target
(so the "30 s" clip fits in one Whisper window). Points are labelled by actual duration.
Long-form strategies differ by family and are each the authors' recommended one: Nordlyd decodes up to
20 min in one pass (NB's helper; same on vLLM); base Qwen3-ASR decodes in one pass below 1200 s; Whisper in
transformers uses chunk_length_s=28 with timestamps, chunks batched by 8 (NB-Whisper card); Whisper in
CTranslate2 uses faster-whisper's sequential long-form decoding.
Memory: clips run shortest first after a warm-up on the shortest clip, so caching allocators reflect the current
length. nvml_peak_used_mb (whole device, all engines) is the comparable number; torch_peak_alloc_mb only
covers PyTorch (transformers).

  uv run python -m bench.speed                                   # defaults below, resumable
  uv run python -m bench.speed --systems nordlyd-1.7b-ro --lengths 5 30 --reps 1 --variants 1
  uv run python -m bench.speed --backend ct2 --systems nb-whisper-large whisper-large-v3-turbo
  uv run python -m bench.speed --backend vllm --systems nordlyd-1.7b-ro      # one process per vLLM model
Exit code is non-zero if any system/length failed (OOM is recorded, not a failure).
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.common import BACKENDS, DATA_DIR, RESULTS_DIR, SYSTEMS, VramSampler, env_info, load_manifest
from bench.models import load_system
from bench.normalize import lenient

SR = 16000
DEFAULT_LENGTHS = [5, 15, 30, 60, 120, 300, 540]   # FLEURS nb test is 75 min, so 540 s still has distinct variants
DEFAULT_SYSTEMS = ["nordlyd-1.7b-ro", "nordlyd-0.6b-ro", "nb-whisper-large", "nb-whisper-large-beam5",
                   "nb-whisper-large-distil-turbo-beta", "nb-whisper-medium", "whisper-large-v3-turbo"]


def build_clips(lengths, variants, source="samtale_nb"):
    """Deterministic concatenations: duration in [0.85·L, L], different starting offsets per variant."""
    rows = load_manifest(source)
    if source.startswith("samtale"):   # conversation order: recording, then segment start time; no overlap
        rows = sorted((r for r in rows if not r["meta"].get("overlap")),
                      key=lambda r: (r["meta"]["source_file"], r["id"]))
    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    out_dir = DATA_DIR / "speed"
    out_dir.mkdir(parents=True, exist_ok=True)
    clips, seen = [], set()
    for L in lengths:
        for v in range(variants):
            parts, refs, ids, total = [], [], [], 0.0
            start = (L * 7 + v * 101) % len(rows)
            for i in range(len(rows)):
                r = rows[(start + i) % len(rows)]
                d = r["duration"] + 0.3
                if total + d > L:
                    continue
                parts += [sf.read(r["audio_path"], dtype="float32")[0], gap]
                refs.append(r["ref"])
                ids.append(r["id"])
                total += d
                if total >= 0.85 * L:
                    break
            if not parts or tuple(ids) in seen:   # few short clips exist: variants can coincide
                continue
            seen.add(tuple(ids))
            audio = np.concatenate(parts)
            path = out_dir / f"{source}_{L}s_v{v}.wav"
            sf.write(path, audio, SR, subtype="PCM_16")
            clips.append(dict(target_s=L, variant=v, duration=len(audio) / SR, ref=" ".join(refs), audio=audio))
    return clips


def wer(ref, hyp):
    import jiwer
    r, h = lenient(ref), lenient(hyp)
    return 100 * jiwer.wer(r, h) if h else 100.0


def done_keys(path):
    keys = set()
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                keys.add((r["system"], r.get("backend", "transformers"), r.get("source", "fleurs_nb"), r["target_s"],
                          r.get("variant", 0)))
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS, choices=list(SYSTEMS))
    p.add_argument("--backend", choices=["transformers", "ct2", "vllm"], default="transformers")
    p.add_argument("--lengths", nargs="+", type=int, default=DEFAULT_LENGTHS)
    p.add_argument("--variants", type=int, default=3, help="different concatenations per length")
    p.add_argument("--reps", type=int, default=3, help="timed repetitions per clip (median reported)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default=None)
    p.add_argument("--source", choices=["samtale_nb", "fleurs_nb"], default="samtale_nb")
    p.add_argument("--out", default=str(RESULTS_DIR / "speed.jsonl"))
    a = p.parse_args()

    import torch
    clips = build_clips(a.lengths, a.variants, a.source)
    print("clips:", ", ".join(f"{c['duration']:.0f}s" for c in clips))
    done = done_keys(a.out)
    out = open(a.out, "a", encoding="utf-8")
    env = env_info()
    failures = []
    for system in a.systems:
        if a.backend not in BACKENDS[SYSTEMS[system]["kind"]]:
            print(f"skip {system}: backend {a.backend} not available")
            continue
        todo = sorted((c for c in clips if (system, a.backend, a.source, c["target_s"], c["variant"]) not in done),
                      key=lambda c: c["duration"])
        if not todo:
            print(f"skip {system} ({a.backend}): all clips done")
            continue
        print(f"== {system} ({a.backend})", flush=True)
        model = None
        try:
            t0 = time.perf_counter()
            model = load_system(system, backend=a.backend, device=a.device, dtype=a.dtype)
            load_s = time.perf_counter() - t0
            base_alloc = torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else None
            model.transcribe([min(clips, key=lambda c: c["duration"])["audio"]], "nob")  # warm-up (shortest only)
            for c in todo:
                lats, res = [], None
                if torch.cuda.is_available():
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                base = dict(system=system, backend=a.backend, target_s=c["target_s"], variant=c["variant"],
                            duration=c["duration"], source=a.source, env=env)
                try:
                    model.transcribe([c["audio"]], "nob")   # untimed pass: compile kernels for this length
                    with VramSampler() as v:
                        for _ in range(a.reps):
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            t = time.perf_counter()
                            res = model.transcribe([c["audio"]], "nob")[0]
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            lats.append(time.perf_counter() - t)
                    rec = dict(base, reps=a.reps, lat_med_s=statistics.median(lats), lat_all_s=lats,
                               rtf=statistics.median(lats) / c["duration"], n_tokens=res["n_tokens"],
                               truncated=res["truncated"], wer=wer(c["ref"], res["text"]), hyp=res["text"],
                               weights_mb=base_alloc,
                               torch_peak_alloc_mb=(torch.cuda.max_memory_allocated() / 2**20
                                                    if torch.cuda.is_available() and a.backend == "transformers" else None),
                               nvml_peak_used_mb=v.peak_mb or None, load_s=load_s)
                    print(f"  {c['duration']:6.1f}s v{c['variant']}  lat {rec['lat_med_s']:7.2f}s  RTF {rec['rtf']:.4f}  "
                          f"WER {rec['wer']:5.1f}  peak {rec['torch_peak_alloc_mb'] or rec['nvml_peak_used_mb'] or 0:7.0f} MB"
                          f"{'  TRUNCATED' if rec['truncated'] else ''}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    rec = dict(base, error="OOM")
                    print(f"  {c['duration']:6.1f}s  OOM", flush=True)
                    torch.cuda.empty_cache()
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        except Exception:
            traceback.print_exc()
            failures.append(system)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    out.close()
    if failures:
        raise SystemExit(f"FAILED: {', '.join(failures)}")


if __name__ == "__main__":
    main()
