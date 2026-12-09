"""Download and prepare the evaluation sets as 16 kHz mono WAV + manifest.jsonl.

Sets (all public, no Hugging Face login needed):
  fleurs_nb  Google FLEURS nb_no test split (read Wikipedia sentences, CC-BY-4.0).
             Independent of both NB-Whisper and Nordlyd training data.
  npsc_nb    Norwegian Parliamentary Speech Corpus, test split, Bokmål sentences (CC0).
             Spontaneous-ish parliament speech, verbatim references.
  npsc_nn    Same corpus, test split, Nynorsk sentences.

Usage:
  uv run python -m bench.data                    # all sets, default sizes
  uv run python -m bench.data --sets fleurs_nb --limit 20
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

from bench.common import DATA_DIR, write_jsonl

FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
NPSC_REV = "e906435cc445e38961d86f3ebf53a7b38603b903"
NPSC_TEST_MEETINGS = ["20170207", "20171122", "20171219", "20180530"]
SR = 16000


def _to_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g)
    return audio.astype(np.float32)


def prepare_fleurs(limit: int | None) -> list[dict]:
    import pyarrow.parquet as pq

    out_dir = DATA_DIR / "fleurs_nb"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    path = hf_hub_download("google/fleurs", "nb_no/test/0000.parquet", repo_type="dataset",
                           revision="refs/convert/parquet")
    table = pq.read_table(path, columns=["id", "audio", "raw_transcription", "gender"])
    rows = []
    for i, r in enumerate(table.to_pylist()):
        if limit and len(rows) >= limit:
            break
        audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        audio = _to_16k_mono(audio, sr)
        uid = f"fleurs_{r['id']}_{i:03d}"  # FLEURS reuses ids across speakers
        wav = out_dir / "audio" / f"{uid}.wav"
        sf.write(wav, audio, SR, subtype="PCM_16")
        rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                         ref=r["raw_transcription"], lang="nob", source="fleurs_nb",
                         meta=dict(gender=r["gender"])))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    return rows


def _npsc_sentences() -> tuple[list[dict], dict[str, Path]]:
    sents, tars = [], {}
    for m in NPSC_TEST_MEETINGS:
        js = hf_hub_download("NbAiLab/NPSC", f"data/test/{m}.json", repo_type="dataset", revision=NPSC_REV)
        tars[m] = Path(hf_hub_download("NbAiLab/NPSC", f"data/test/{m}_16K_mp3.tar.gz",
                                       repo_type="dataset", revision=NPSC_REV))
        with open(js, encoding="utf-8") as f:
            sents += [json.loads(line) for line in f if line.strip()]
    return sents, tars


def _npsc_usable(s: dict) -> bool:
    text = s["sentence_text"]
    dur = (s["end_time"] - s["start_time"]) / 1000
    if "<qq>" in text:               # <qq> = unintelligible; reference is incomplete
        return False
    if not re.sub(r"<[^>]+>", "", text).strip():
        return False
    return 1.0 <= dur <= 30.0


def prepare_npsc(limit_nb: int, limit_nn: int) -> dict[str, list[dict]]:
    sents, tars = _npsc_sentences()
    usable = [s for s in sents if _npsc_usable(s)]
    by_lang = {"npsc_nb": [s for s in usable if s["sentence_language_code"] == "nb-NO"],
               "npsc_nn": [s for s in usable if s["sentence_language_code"] == "nn-NO"]}
    rng = random.Random(0)
    picked = {}
    for name, limit in (("npsc_nb", limit_nb), ("npsc_nn", limit_nn)):
        pool = sorted(by_lang[name], key=lambda s: s["sentence_id"])
        picked[name] = sorted(rng.sample(pool, min(limit, len(pool))), key=lambda s: s["sentence_id"])
        print(f"{name}: {len(pool)} usable test sentences, using {len(picked[name])}")

    wanted = {s["path"].split("/")[-1]: (name, s) for name, ss in picked.items() for s in ss}
    results = {name: [] for name in picked}
    for name in picked:
        (DATA_DIR / name / "audio").mkdir(parents=True, exist_ok=True)
    for m, tar_path in tars.items():
        with tarfile.open(tar_path) as tf:
            for member in tf:
                stem = Path(member.name).stem
                if not member.isfile() or stem not in wanted:
                    continue
                name, s = wanted[stem]
                audio, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
                audio = _to_16k_mono(audio, sr)
                uid = f"npsc_{s['sentence_id']}"
                wav = DATA_DIR / name / "audio" / f"{uid}.wav"
                sf.write(wav, audio, SR, subtype="PCM_16")
                results[name].append(dict(
                    id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                    ref=s["sentence_text"], lang="nob" if name == "npsc_nb" else "nno", source=name,
                    meta=dict(meeting=s["meeting_date"], speaker_id=s["speaker_id"])))
    for name, rows in results.items():
        missing = len(picked[name]) - len(rows)
        if missing:
            print(f"warning: {missing} {name} sentences had no audio in the tarballs")
        rows.sort(key=lambda r: int(r["id"].split("_")[1]))
        write_jsonl(DATA_DIR / name / "manifest.jsonl", rows)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=["fleurs_nb", "npsc_nb", "npsc_nn"])
    p.add_argument("--limit", type=int, default=None, help="cap every set (for smoke tests)")
    p.add_argument("--npsc-nb", type=int, default=600, help="Bokmål NPSC sentences to sample")
    p.add_argument("--npsc-nn", type=int, default=600, help="max Nynorsk NPSC sentences")
    a = p.parse_args()
    if "fleurs_nb" in a.sets:
        rows = prepare_fleurs(a.limit)
        print(f"fleurs_nb: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min")
    if {"npsc_nb", "npsc_nn"} & set(a.sets):
        res = prepare_npsc(a.limit or a.npsc_nb, a.limit or a.npsc_nn)
        for name, rows in res.items():
            print(f"{name}: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min")


if __name__ == "__main__":
    main()
