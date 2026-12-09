"""Download and prepare the evaluation sets as 16 kHz mono WAV + manifest.jsonl.

Sets (all public, no Hugging Face login needed):
  fleurs_nb     Google FLEURS nb_no test split: read Wikipedia sentences (CC BY 4.0). 357 clips of 247 unique
                sentences. Not known to be in NB's training data, but neither model card rules it out.
  fleurs_nb2en  Same audio, English reference = the FLEURS en_us transcription of the same sentence id
                (FLEURS is n-way parallel). For speech translation (chrF/BLEU).
  npsc_nb       Norwegian Parliamentary Speech Corpus (NPSC), test split, Bokmål sentences (CC0).
                Two references per sentence: `sentence_text` (verbatim: numbers spelled out, radical forms)
                and `normsentence_text` (normalised: digits, abbreviations); scoring uses both.
  npsc_nn       Same, Nynorsk sentences (all usable ones).
  noise_probe   Synthetic non-speech clips (silence, noise, hum, clicks, beeps): any output is a hallucination.

Each row: id, audio, duration, ref, refs_alt (other valid references), lang, source, cluster (unit for the
bootstrap: FLEURS sentence id / NPSC speaker), meta.

Usage:
  uv run python -m bench.data                    # all sets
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

# Commit of the dataset's auto-converted parquet branch (refs/convert/parquet), resolved 2026-12-09.
FLEURS_PARQUET_REV = "168de341b3db6859a9bac1c50a2ef5e3b47647e0"
NPSC_REV = "e906435cc445e38961d86f3ebf53a7b38603b903"
NPSC_TEST_MEETINGS = ["20170207", "20171122", "20171219", "20180530"]
NOISE_PROBE_VERSION = "synthetic-v1-seed0"
SR = 16000
# NPSC tags whose presence means the reference is incomplete
_INCOMPLETE = re.compile(r"<(qq|inaudible)>", re.IGNORECASE)


def _to_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g)
    return audio.astype(np.float32)


def _fleurs_table(lang: str, columns):
    import pyarrow.parquet as pq

    path = hf_hub_download("google/fleurs", f"{lang}/test/0000.parquet", repo_type="dataset",
                           revision=FLEURS_PARQUET_REV)
    return pq.read_table(path, columns=columns)


def prepare_fleurs(limit: int | None) -> list[dict]:
    out_dir = DATA_DIR / "fleurs_nb"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    table = _fleurs_table("nb_no", ["id", "audio", "raw_transcription", "gender"])
    rows = []
    for i, r in enumerate(table.to_pylist()):
        if limit and len(rows) >= limit:
            break
        audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        audio = _to_16k_mono(audio, sr)
        uid = f"fleurs_{r['id']}_{i:03d}"  # FLEURS reuses ids (sentences) across speakers
        wav = out_dir / "audio" / f"{uid}.wav"
        sf.write(wav, audio, SR, subtype="PCM_16")
        rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                         ref=r["raw_transcription"], refs_alt=[], lang="nob", source="fleurs_nb",
                         cluster=f"sent{r['id']}", meta=dict(sentence_id=r["id"], gender=r["gender"])))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    return rows


def prepare_fleurs_translation(nb_rows: list[dict]) -> list[dict]:
    """English references for the Norwegian FLEURS audio, joined on the FLEURS sentence id."""
    en = _fleurs_table("en_us", ["id", "raw_transcription"]).to_pylist()
    by_id = {}
    for r in en:  # several speakers per sentence: same text, keep the first
        by_id.setdefault(r["id"], r["raw_transcription"])
    rows = []
    for r in nb_rows:
        sid = r["meta"]["sentence_id"]
        if sid in by_id:
            rows.append(dict(r, ref=by_id[sid], refs_alt=[], lang="eng", source="fleurs_nb2en",
                             meta=dict(r["meta"], ref_nob=r["ref"])))
    print(f"fleurs_nb2en: {len(rows)}/{len(nb_rows)} Norwegian clips have an English reference")
    write_jsonl(DATA_DIR / "fleurs_nb2en" / "manifest.jsonl", rows)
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
    if _INCOMPLETE.search(text):     # <qq>/<INAUDIBLE>: unintelligible, reference is incomplete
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
        speakers = len({s["speaker_id"] for s in picked[name]})
        print(f"{name}: {len(pool)} usable test sentences, using {len(picked[name])} from {speakers} speakers")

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
                alt = s.get("normsentence_text") or ""
                results[name].append(dict(
                    id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                    ref=s["sentence_text"], refs_alt=[alt] if alt and alt != s["sentence_text"] else [],
                    lang="nob" if name == "npsc_nb" else "nno", source=name, cluster=f"spk{s['speaker_id']}",
                    meta=dict(meeting=s["meeting_date"], speaker_id=s["speaker_id"],
                              speaker_name=s.get("speaker_name"))))
    for name, rows in results.items():
        missing = len(picked[name]) - len(rows)
        if missing:
            print(f"warning: {missing} {name} sentences had no audio in the tarballs")
        rows.sort(key=lambda r: int(r["id"].split("_")[1]))
        write_jsonl(DATA_DIR / name / "manifest.jsonl", rows)
    return results


def _pink(n, rng):
    """1/f noise via FFT shaping."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec)); f[0] = 1
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return x / (np.abs(x).max() + 1e-9)


def _at_dbfs(x, dbfs):
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    return (x / rms * 10 ** (dbfs / 20)).astype(np.float32)


def prepare_noise_probe() -> list[dict]:
    """Non-speech clips. Covers silence and common recording noises; not music (no small CC0 music set used)."""
    rng = np.random.default_rng(0)
    out_dir = DATA_DIR / "noise_probe"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)

    def make(kind, n):
        t = np.arange(n) / SR
        if kind == "silence":
            return np.zeros(n, np.float32)
        if kind == "white_-50dB":
            return _at_dbfs(rng.standard_normal(n), -50)
        if kind == "white_-30dB":
            return _at_dbfs(rng.standard_normal(n), -30)
        if kind == "pink_-35dB":
            return _at_dbfs(_pink(n, rng), -35)
        if kind == "brown_-30dB":
            x = np.cumsum(rng.standard_normal(n)); x -= np.convolve(x, np.ones(1600) / 1600, "same")
            return _at_dbfs(x, -30)
        if kind == "hum50_-30dB":
            x = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in (1, 2, 3, 5))
            return _at_dbfs(x + 0.05 * rng.standard_normal(n), -30)
        if kind == "clicks":
            x = 0.002 * rng.standard_normal(n)
            for pos in rng.integers(0, n - 200, size=max(1, n // SR * 3)):
                x[pos:pos + 200] += rng.standard_normal(200) * np.exp(-np.arange(200) / 30) * 0.3
            return x.astype(np.float32)
        if kind == "beeps":
            x = 0.002 * rng.standard_normal(n)
            for start in range(0, n - SR // 4, SR):
                x[start:start + SR // 4] += 0.1 * np.sin(2 * np.pi * rng.choice([440, 697, 1209]) * t[:SR // 4])
            return x.astype(np.float32)
        raise ValueError(kind)

    kinds = ["silence", "white_-50dB", "white_-30dB", "pink_-35dB", "brown_-30dB", "hum50_-30dB", "clicks", "beeps"]
    rows = []
    for rep in range(3):
        for kind in kinds:
            for secs in (5, 10, 20, 30):
                uid = f"probe_{kind}_{secs}s_{rep}"
                audio = np.clip(make(kind, secs * SR), -1, 1)
                wav = out_dir / "audio" / f"{uid}.wav"
                sf.write(wav, audio, SR, subtype="PCM_16")
                rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=float(secs), ref="",
                                 refs_alt=[], lang="nob", source="noise_probe", cluster=kind,
                                 meta=dict(kind=kind)))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=["fleurs_nb", "fleurs_nb2en", "npsc_nb", "npsc_nn", "noise_probe"])
    p.add_argument("--limit", type=int, default=None, help="cap every set (for smoke tests)")
    p.add_argument("--npsc-nb", type=int, default=1000, help="Bokmål NPSC sentences to sample")
    p.add_argument("--npsc-nn", type=int, default=100000, help="max Nynorsk NPSC sentences (default: all)")
    a = p.parse_args()
    if {"fleurs_nb", "fleurs_nb2en"} & set(a.sets):
        rows = prepare_fleurs(a.limit)
        print(f"fleurs_nb: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min, "
              f"{len({r['cluster'] for r in rows})} unique sentences")
        if "fleurs_nb2en" in a.sets:
            prepare_fleurs_translation(rows)
    if {"npsc_nb", "npsc_nn"} & set(a.sets):
        res = prepare_npsc(a.limit or a.npsc_nb, a.limit or a.npsc_nn)
        for name, rows in res.items():
            print(f"{name}: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min")
    if "noise_probe" in a.sets:
        rows = prepare_noise_probe()
        print(f"noise_probe: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "REVISIONS.json").write_text(json.dumps(dict(
        fleurs_parquet=FLEURS_PARQUET_REV, npsc=NPSC_REV, noise_probe=NOISE_PROBE_VERSION), indent=2))


if __name__ == "__main__":
    main()
