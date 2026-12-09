"""Run systems over datasets; write one JSONL of hypotheses (+ timings) per (system, dataset, backend).

  uv run python -m bench.run_eval                                   # every system on its default sets
  uv run python -m bench.run_eval --systems nordlyd-1.7b-ro --datasets fleurs_nb --limit 20
  uv run python -m bench.run_eval --systems nordlyd-1.7b-ro --backend vllm   # whole set in one call
  uv run python -m bench.run_eval --systems nb-whisper-large --backend ct2    # CTranslate2 engine
  uv run python -m bench.run_eval --systems nordlyd-1.7b-ro --datasets npsc_nb --keywords-field keywords
      # keyword/context prompting from the manifest (NPSC: the meeting's speaker names; or keywords_distractor)

Each system runs on the sets listed in its spec (bench/common.py); --datasets narrows that.
Batch size 1 (default) gives per-utterance latency (`latency_s`). With --batch-size N, rows carry the
amortised time per clip (`amortized_latency_s`) instead. vLLM submits the whole set at once (wall time only).
Existing outputs are skipped unless --overwrite. Exit code is non-zero if anything failed.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback

import soundfile as sf

from bench.common import BACKENDS, DATASETS, DEFAULT_EVAL_SYSTEMS, MODELS, RAW_DIR, SYSTEMS, VramSampler, \
    env_info, load_manifest, system_datasets, write_jsonl
from bench.models import load_system


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _read(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return audio


KW_SUFFIX = {"keywords": "kw", "keywords_distractor": "kwdistractor"}


def out_name(system, dataset, backend, batch_size, tag, keywords_field=None):
    return (f"{system}__{dataset}__{backend}" + (f"_bs{batch_size}" if batch_size != 1 else "")
            + (f"_{KW_SUFFIX[keywords_field]}" if keywords_field else "")
            + (f"__{tag}" if tag else "") + ".jsonl")


def run_one(model, system, dataset, backend, batch_size, limit, out_path, load_s, vram_load_mb, keywords_field=None):
    import torch

    rows = load_manifest(dataset, limit)
    if batch_size > 1:  # standard throughput practice: length-sorted batches, longest first (OOM early)
        rows.sort(key=lambda r: -r["duration"])
    audios = [_read(r["audio_path"]) for r in rows]
    lang = rows[0]["lang"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # warm-up (CUDA kernels, graph capture, allocator); not recorded. A long and a short clip, so both
    # shapes are compiled before timing.
    longest = max(range(len(audios)), key=lambda i: len(audios[i]))
    model.transcribe([audios[longest]], lang)
    model.transcribe([audios[0]], lang)
    results = []
    t_total = time.perf_counter()
    with VramSampler() as vram:
        if backend == "vllm":
            _sync()
            outs = model.transcribe(audios, lang)   # whole set in one call; only wall time is meaningful
            _sync()
            for r, o in zip(rows, outs):
                results.append(dict(r, **o, latency_s=None, amortized_latency_s=None, batch_size=len(rows)))
        else:
            for i in range(0, len(rows), batch_size):
                chunk_rows, chunk_audio = rows[i:i + batch_size], audios[i:i + batch_size]
                kw = chunk_rows[0].get(keywords_field, "") if keywords_field else ""
                _sync(); t0 = time.perf_counter()
                outs = model.transcribe(chunk_audio, lang, keywords=kw) if kw else model.transcribe(chunk_audio, lang)
                _sync(); dt = time.perf_counter() - t0
                for r, o in zip(chunk_rows, outs):
                    timing = (dict(latency_s=dt, amortized_latency_s=None) if batch_size == 1
                              else dict(latency_s=None, amortized_latency_s=dt / len(chunk_rows)))
                    results.append(dict(r, **o, **timing, batch_size=len(chunk_rows)))
                if (i // batch_size) % 50 == 0:
                    print(f"  {system} {dataset}: {i + len(chunk_rows)}/{len(rows)}", flush=True)
    wall = time.perf_counter() - t_total
    if len(results) != len(rows):
        raise RuntimeError(f"{system}/{dataset}: {len(results)} outputs for {len(rows)} inputs")
    for r in results:
        r.pop("audio_path", None)
        r["hyp"] = r.pop("text")
    write_jsonl(out_path, results)
    audio_s = sum(r["duration"] for r in rows)
    torch_peak = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    meta = dict(system=system, spec=SYSTEMS[system], model_repo=MODELS[SYSTEMS[system]["model"]],
                dataset=dataset, backend=backend, batch_size=batch_size, keywords_field=keywords_field, n=len(rows), audio_s=audio_s,
                wall_s=wall, rtfx=audio_s / wall, load_s=load_s,
                # vLLM runs its engine in a separate process: torch's counter in this process means nothing,
                # and NVML shows the pre-allocated pool (gpu_memory_utilization), i.e. reserved, not used.
                torch_peak_alloc_mb=None if backend == "vllm" else torch_peak,
                nvml_peak_used_mb=vram.peak_mb or None, nvml_after_load_mb=vram_load_mb,
                memory_note="vLLM: NVML = reserved pool" if backend == "vllm" else "",
                env=env_info(), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"  -> {out_path.name}: {len(rows)} clips, {audio_s / 60:.1f} min audio in {wall:.1f} s "
          f"(RTFx {audio_s / wall:.1f}), peak alloc {torch_peak or 0:.0f} MB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=DEFAULT_EVAL_SYSTEMS, choices=list(SYSTEMS))
    p.add_argument("--datasets", nargs="+", default=None, choices=DATASETS,
                   help="narrow each system's default sets to these")
    p.add_argument("--force-datasets", nargs="+", default=None, choices=DATASETS,
                   help="run exactly these sets, ignoring the systems' defaults (ad-hoc runs, tests)")
    p.add_argument("--backend", choices=["transformers", "vllm", "ct2"], default="transformers")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default=None, help="default: per family (Nordlyd/Qwen bf16, Whisper fp16; CPU fp32)")
    p.add_argument("--keywords-field", choices=list(KW_SUFFIX), default=None,
                   help="prompt each clip with this manifest field (batch size 1 only)")
    p.add_argument("--tag", default="", help="suffix for output names, e.g. 'smoke'")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    import torch
    if a.keywords_field and (a.batch_size != 1 or a.backend == "vllm"):
        raise SystemExit("--keywords-field needs --batch-size 1 and a non-vLLM backend (keywords differ per clip)")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    for system in a.systems:
        if a.backend not in BACKENDS[SYSTEMS[system]["kind"]]:
            print(f"skip {system}: backend {a.backend} not available for it")
            continue
        sets = a.force_datasets or [d for d in system_datasets(system) if a.datasets is None or d in a.datasets]
        from bench.common import DATA_DIR
        missing = [d for d in sets if not (DATA_DIR / d / "manifest.jsonl").exists()]
        if missing:
            print(f"  {system}: no data for {', '.join(missing)} (run `python -m bench.data`); skipping those")
            sets = [d for d in sets if d not in missing]
        todo = [d for d in sets if a.overwrite or not (RAW_DIR / out_name(system, d, a.backend, a.batch_size, a.tag, a.keywords_field)).exists()]
        if not todo:
            print(f"skip {system}: nothing to do ({'outputs exist' if sets else 'no matching datasets'})")
            continue
        print(f"== {system} ({a.backend}) on {', '.join(todo)}", flush=True)
        model = None
        try:
            t0 = time.perf_counter()
            with VramSampler() as v:
                model = load_system(system, backend=a.backend, device=a.device, dtype=a.dtype)
            load_s = time.perf_counter() - t0
            for d in todo:
                try:
                    run_one(model, system, d, a.backend, a.batch_size, a.limit,
                            RAW_DIR / out_name(system, d, a.backend, a.batch_size, a.tag, a.keywords_field),
                            load_s, v.peak_mb or None, a.keywords_field)
                except Exception:
                    traceback.print_exc()
                    failures.append(f"{system}/{d}")
        except Exception:
            traceback.print_exc()
            failures.append(f"{system} (load)")
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"FAILED: {', '.join(failures)}")


if __name__ == "__main__":
    main()
