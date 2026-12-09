"""Run systems over datasets; write one JSONL of hypotheses (+ timings) per (system, dataset, backend).

  uv run python -m bench.run_eval                                   # full default matrix
  uv run python -m bench.run_eval --systems nordlyd-1.7b-ro --datasets fleurs_nb --limit 20
  uv run python -m bench.run_eval --systems nordlyd-1.7b-ro --backend vllm   # whole set in one call

Batch size 1 (default) gives clean per-utterance latency. Existing outputs are skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback

import soundfile as sf

from bench.common import DATASETS, DEFAULT_EVAL_SYSTEMS, MODELS, RAW_DIR, SYSTEMS, VramSampler, env_info, \
    load_manifest, write_jsonl
from bench.models import load_system


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _read(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return audio


def run_one(model, system, dataset, backend, batch_size, limit, out_path, load_s, vram_load_mb):
    import torch

    rows = load_manifest(dataset, limit)
    if batch_size > 1:  # standard throughput practice: length-sorted batches, longest first (OOM early)
        rows.sort(key=lambda r: -r["duration"])
    audios = [_read(r["audio_path"]) for r in rows]
    lang = rows[0]["lang"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model.transcribe(audios[:1], lang)  # warm-up (CUDA kernels, graph capture); not recorded
    results = []
    t_total = time.perf_counter()
    with VramSampler() as vram:
        if backend == "vllm":
            _sync(); t0 = time.perf_counter()
            outs = model.transcribe(audios, lang)
            _sync(); dt = time.perf_counter() - t0
            for r, o in zip(rows, outs):
                results.append(dict(r, **o, latency_s=None, batch_size=len(rows)))
        else:
            for i in range(0, len(rows), batch_size):
                chunk_rows, chunk_audio = rows[i:i + batch_size], audios[i:i + batch_size]
                _sync(); t0 = time.perf_counter()
                outs = model.transcribe(chunk_audio, lang)
                _sync(); dt = time.perf_counter() - t0
                for r, o in zip(chunk_rows, outs):
                    results.append(dict(r, **o, latency_s=dt / len(chunk_rows), batch_size=len(chunk_rows)))
                if (i // batch_size) % 50 == 0:
                    print(f"  {system} {dataset}: {i + len(chunk_rows)}/{len(rows)}", flush=True)
    wall = time.perf_counter() - t_total
    for r in results:
        r.pop("audio_path", None)
        r["hyp"] = r.pop("text")
    write_jsonl(out_path, results)
    audio_s = sum(r["duration"] for r in rows)
    meta = dict(system=system, spec=SYSTEMS[system], model_repo=MODELS[SYSTEMS[system]["model"]],
                dataset=dataset, backend=backend, batch_size=batch_size, n=len(rows), audio_s=audio_s,
                wall_s=wall, rtfx=audio_s / wall, load_s=load_s,
                torch_peak_alloc_mb=(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                nvml_peak_used_mb=vram.peak_mb or None, nvml_after_load_mb=vram_load_mb,
                env=env_info(), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"  -> {out_path.name}: {len(rows)} clips, {audio_s / 60:.1f} min audio in {wall:.1f} s "
          f"(RTFx {audio_s / wall:.1f}), peak alloc {meta['torch_peak_alloc_mb'] or 0:.0f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=DEFAULT_EVAL_SYSTEMS, choices=list(SYSTEMS))
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", help="float32 for CPU smoke tests")
    p.add_argument("--tag", default="", help="suffix for output names, e.g. 'smoke'")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    import torch
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    for system in a.systems:
        if a.backend == "vllm" and SYSTEMS[system]["kind"] != "nordlyd":
            print(f"skip {system}: vLLM backend only wired up for Nordlyd")
            continue
        suffix = f"__{a.backend}" + (f"_bs{a.batch_size}" if a.batch_size != 1 else "") + (f"__{a.tag}" if a.tag else "")
        todo = [d for d in a.datasets if d not in SYSTEMS[system].get("skip", [])]
        todo = [d for d in todo if a.overwrite or not (RAW_DIR / f"{system}__{d}{suffix}.jsonl").exists()]
        if not todo:
            print(f"skip {system}: all outputs exist")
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
                            RAW_DIR / f"{system}__{d}{suffix}.jsonl", load_s, v.peak_mb or None)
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
