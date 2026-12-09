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
  samtale_nb    NB Samtale test (Språkbanken, CC0): spontaneous conversational speech (podcasts, live events) in
  samtale_nn    Bokmål / Nynorsk orthography, with an orthographic (written-standard) and a verbatim reference for
                the same audio; speaker and dialect-area labels.
  nst           NST test (Språkbanken via NbAiLab/NST, CC0): read sentences, close-talk and distant microphone,
                1000 sampled sentences; an anchor to NB's own reported NST numbers.
  noise_probe   Non-speech clips: synthetic (silence, noise, hum, clicks, beeps) and MUSAN music and noise
                (OpenSLR 17, CC BY 4.0, read from a local copy: data/musan.tar.gz): any output is a hallucination.
  fleurs_padded FLEURS clips padded with 10-20 s of silence or quiet noise: hallucination with speech present.
  fleurs_noisy  120 FLEURS sentences mixed with MUSAN music, MUSAN noise, or English babble at 20/10/5/0 dB SNR.
  ordbank       Not a test set: Norsk Ordbank tables used by the lenient scorer (bench/normalize.py).

Each row: id, audio, duration, ref, refs_alt (other valid references of the same style), ref_styles (the same
audio's reference in another transcription style, e.g. NB Samtale verbatim), lang, source, cluster (unit for
the bootstrap: FLEURS sentence id / speaker), meta; NPSC rows also carry keywords / keywords_distractor.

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
NOISE_PROBE_VERSION = "synthetic-v1-seed0+musan"
SAMTALE_REV = "1c7028101858b854d3d568761778d8f63bb7e33f"
NST_REV = "f57f05c811f41c08204541f86b63597243ec1622"
MUSAN_URL = "https://openslr.trmal.net/resources/17/musan.tar.gz"   # OpenSLR's primary (EU)
MUSAN_MIRRORS = ["https://openslr.elda.org/resources/17/musan.tar.gz",       # EU
                 "https://openslr.magicdatatech.com/resources/17/musan.tar.gz"]  # CN
ORDBANK_URLS = {
    "nob": "https://www.nb.no/sbfil/leksikalske_databaser/ordbank/20220201_norsk_ordbank_nob_2005.tar.gz",
    "nno": "https://www.nb.no/sbfil/leksikalske_databaser/ordbank/20220201_norsk_ordbank_nno_2012.tar.gz",
}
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

    # keyword prompting: every speaker name in the same meeting (who the chair calls on, who is quoted), and a
    # distractor of equal length: names from a different test meeting that share no word with this meeting's names
    names_by_meeting = {}
    for s in sents:
        nm = (s.get("speaker_name") or "").strip()
        if nm and nm[0].isupper() and nm.lower() not in ("presidenten", "president"):
            names_by_meeting.setdefault(s["meeting_date"], set()).add(nm)
    meetings = sorted(names_by_meeting)

    def keywords(meeting):
        return " ".join(sorted(names_by_meeting.get(meeting, ())))

    def distractor(meeting):
        if meeting not in meetings:
            return ""
        other = meetings[(meetings.index(meeting) + 1) % len(meetings)]
        own = {w for n in names_by_meeting[meeting] for w in n.split()}
        names = [n for n in sorted(names_by_meeting[other]) if not set(n.split()) & own]
        return " ".join(names[:len(names_by_meeting[meeting])])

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
                    keywords=keywords(s["meeting_date"]), keywords_distractor=distractor(s["meeting_date"]),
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


def prepare_noise_probe(musan=None) -> list[dict]:
    """Non-speech clips: synthetic noises (3 reps x 8 kinds x 4 lengths) plus MUSAN music and noise excerpts."""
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
    for kind in ("music", "noise"):
        for i, path in enumerate((musan or {}).get(kind, [])[0::2][:24]):   # even-numbered files; odd ones mix
            secs = (10, 30)[i % 2]
            audio = sf.read(path, dtype="float32")[0][:secs * SR]
            uid = f"probe_musan-{kind}_{secs}s_{i:02d}"
            wav = out_dir / "audio" / f"{uid}.wav"
            sf.write(wav, audio, SR, subtype="PCM_16")
            rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR, ref="",
                             refs_alt=[], lang="nob", source="noise_probe", cluster=f"musan-{kind}",
                             meta=dict(kind=f"musan-{kind}", file=path.name)))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    return rows


def _stream(url):
    """An HTTP response as a file-like object for tarfile streaming (nothing stored on disk)."""
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "nordlyd-bench"})
    return urllib.request.urlopen(req, timeout=120)


def load_rows(dataset):
    from bench.common import read_jsonl
    return read_jsonl(DATA_DIR / dataset / "manifest.jsonl")


def prepare_samtale() -> dict[str, list[dict]]:
    meta_path = hf_hub_download("Sprakbanken/nb_samtale", "data/test_metadata.jsonl", repo_type="dataset",
                                revision=SAMTALE_REV)
    meta = {}
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                meta[r["file_name"]] = r
    results = {}
    for orth, name, lang in (("bm", "samtale_nb", "nob"), ("nn", "samtale_nn", "nno")):
        tar_path = hf_hub_download("Sprakbanken/nb_samtale", f"data/test_{orth}_1.tar.gz", repo_type="dataset",
                                   revision=SAMTALE_REV)
        (DATA_DIR / name / "audio").mkdir(parents=True, exist_ok=True)
        rows = []
        with tarfile.open(tar_path) as tf:
            for member in tf:
                r = meta.get(member.name)
                if not member.isfile() or r is None or not (1.0 <= r["duration"] <= 30.0):
                    continue
                if not (r.get("orthographic") or "").strip():
                    continue
                audio, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
                audio = _to_16k_mono(audio, sr)
                uid = f"samtale_{Path(member.name).stem}"
                wav = DATA_DIR / name / "audio" / f"{uid}.wav"
                sf.write(wav, audio, SR, subtype="PCM_16")
                rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                                 ref=r["orthographic"], refs_alt=[], ref_styles={"verbatim": r["verbatim"]},
                                 lang=lang, source=name, cluster=f"spk{r['speaker_id']}",
                                 meta=dict(speaker_id=r["speaker_id"], dialect=r["dialect"], gender=r["gender"],
                                           source_type=r["source_type"], source_file=r["source_file_id"],
                                           overlap=bool(r["overlap_previous"] or r["overlap_next"]))))
        rows.sort(key=lambda r: r["id"])
        write_jsonl(DATA_DIR / name / "manifest.jsonl", rows)
        print(f"{name}: {len(rows)} segments, {sum(r['duration'] for r in rows) / 60:.1f} min, "
              f"{len({r['cluster'] for r in rows})} speakers")
        results[name] = rows
    return results


_NST_MARKUP = re.compile(r"\\\w+")   # "\Komma", "\Punktum": punctuation read aloud as prompts


def prepare_nst(per_shard: int = 500) -> list[dict]:
    """Sentence prompts (type IS*) only: number/date/spelling prompts have spelled-out references, the same
    convention problem as NPSC. One close-talk and one distant-microphone shard, streamed (not stored)."""
    from huggingface_hub import hf_hub_url

    out_dir = DATA_DIR / "nst"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for mic in ("close", "distant"):
        shard = f"data/test/nst_no_test_{mic}-0001-of-0003"
        js = hf_hub_download("NbAiLab/NST", f"{shard}.json", repo_type="dataset", revision=NST_REV)
        with open(js, encoding="utf-8") as f:
            cand = [json.loads(line) for line in f if line.strip()]
        cand = [r for r in cand if r["type"].startswith("IS") and _NST_MARKUP.sub("", r["text"]).strip()]
        rng = random.Random(0 if mic == "close" else 1)
        picked = {f"{r['pid']}_{Path(r['file']).stem}": r for r in rng.sample(cand, min(per_shard, len(cand)))}
        url = hf_hub_url("NbAiLab/NST", f"{shard}.tar.gz", repo_type="dataset", revision=NST_REV)
        found = 0
        with tarfile.open(fileobj=_stream(url), mode="r|gz") as tf:
            for member in tf:
                key = Path(member.name).stem
                if not member.isfile() or key not in picked:
                    continue
                r = picked[key]
                audio, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
                audio = _to_16k_mono(audio, sr)
                uid = f"nst_{mic}_{key}"
                wav = out_dir / "audio" / f"{uid}.wav"
                sf.write(wav, audio, SR, subtype="PCM_16")
                text = " ".join(_NST_MARKUP.sub(" ", r["text"]).split())
                rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR, ref=text,
                                 refs_alt=[], lang="nob", source="nst", cluster=f"spk{r['Speaker_ID']}",
                                 meta=dict(mic=mic, type=r["type"], region=r.get("Region_of_Youth"),
                                           sex=r.get("Sex"), age=r.get("Age"))))
                found += 1
                if found == len(picked):
                    break
        print(f"nst {mic}: {found}/{len(picked)} sentences")
    rows = [r for r in rows if 0.5 <= r["duration"] <= 30]
    rows.sort(key=lambda r: r["id"])
    write_jsonl(out_dir / "manifest.jsonl", rows)
    return rows


MUSAN_HELP = f"""MUSAN (11 GB, OpenSLR 17, CC BY 4.0) is read from a local copy. Download it once, then copy it here:
  curl -L -C - -o musan.tar.gz {MUSAN_URL}      # resumable; complete size 11086114085 bytes
  (official mirrors: {", ".join(MUSAN_MIRRORS)}; pick the closest, one connection)
  rsync -P musan.tar.gz <gpu-node>:<repo>/data/musan.tar.gz
or pass --musan-tar /path/to/musan.tar.gz. Without it, the MUSAN parts of noise_probe and fleurs_noisy are skipped."""


def prepare_musan(tar_path: Path, n_music=60, n_noise=60) -> dict[str, list[Path]] | None:
    """Keep a spread of music and noise files from a local MUSAN archive, cut to 30 s. The archive stores music,
    then noise, then speech: reading stops at the first speech file."""
    out = {"music": DATA_DIR / "musan" / "music", "noise": DATA_DIR / "musan" / "noise"}
    have = {k: sorted(d.glob("*.wav")) for k, d in out.items() if d.exists()}
    if len(have.get("music", [])) >= n_music and len(have.get("noise", [])) >= n_noise:
        return have
    if not tar_path.exists():
        print(MUSAN_HELP)
        return None
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    seen = {"music": 0, "noise": 0}
    kept = {"music": [], "noise": []}
    step = {"music": 9, "noise": 3}  # MUSAN has ~660 music and ~930 noise files: spread the picks
    quota = {"music": n_music, "noise": n_noise}
    rng = np.random.default_rng(0)
    print(f"reading {tar_path} (music, then noise; stops before speech) ...", flush=True)
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf:
            parts = member.name.split("/")
            kind = parts[1] if len(parts) > 1 else ""
            if kind == "speech":
                break
            if kind not in kept or not member.isfile() or not member.name.endswith(".wav"):
                continue
            seen[kind] += 1
            if seen[kind] % step[kind] or len(kept[kind]) >= quota[kind]:
                continue
            audio, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
            audio = _to_16k_mono(audio, sr)
            if len(audio) < 5 * SR:
                continue
            start = int(rng.integers(0, max(1, len(audio) - 30 * SR)))
            path = out[kind] / f"{kind}_{len(kept[kind]):03d}_{Path(member.name).stem}.wav"
            sf.write(path, audio[start:start + 30 * SR], SR, subtype="PCM_16")
            kept[kind].append(path)
            print(f"  {kind}: {seen[kind]} files read, {len(kept[kind])}/{quota[kind]} kept  ({member.name})", flush=True)
    print(f"musan: kept {len(kept['music'])} music, {len(kept['noise'])} noise files")
    return {k: sorted(d.glob("*.wav")) for k, d in out.items()}


def _mix(speech: np.ndarray, noise: np.ndarray, snr_db: float, rng) -> np.ndarray:
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    start = int(rng.integers(0, len(noise) - len(speech) + 1))
    noise = noise[start:start + len(speech)]
    ps, pn = np.mean(speech ** 2) + 1e-12, np.mean(noise ** 2) + 1e-12
    mixed = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    peak = np.abs(mixed).max()
    return (mixed / peak * 0.9 if peak > 0.99 else mixed).astype(np.float32)


def _english_babble(n_voices=3, count=40, secs=30):
    """Babble from English FLEURS test speech (a competing language, not Norwegian)."""
    table = _fleurs_table("en_us", ["id", "audio"]).to_pylist()
    rng = np.random.default_rng(7)
    out = []
    for _ in range(count):
        mix = np.zeros(secs * SR, np.float32)
        for r in rng.choice(len(table), size=n_voices, replace=False):
            a, sr = sf.read(io.BytesIO(table[int(r)]["audio"]["bytes"]), dtype="float32", always_2d=True)
            a = _to_16k_mono(a, sr)
            a = np.tile(a, int(np.ceil(len(mix) / len(a))))[:len(mix)]
            mix += a / (np.sqrt(np.mean(a ** 2)) + 1e-9)
        out.append(mix / n_voices)
    return out


def prepare_fleurs_noisy(musan, n_clips=120, snrs=(20, 10, 5, 0)) -> list[dict]:
    rows_in = load_rows("fleurs_nb")
    rng = np.random.default_rng(3)
    by_sentence = {}
    for r in rows_in:  # one clip per sentence, so the clips are all different sentences
        by_sentence.setdefault(r["cluster"], r)
    pool = sorted(by_sentence.values(), key=lambda r: r["id"])
    picked = [pool[int(i)] for i in sorted(rng.choice(len(pool), size=min(n_clips, len(pool)), replace=False))]
    # mixing pools: the odd-numbered MUSAN files (the probe uses the even-numbered ones)
    noise_sources = {
        "music": [sf.read(p, dtype="float32")[0] for p in musan["music"][1::2]],
        "noise": [sf.read(p, dtype="float32")[0] for p in musan["noise"][1::2]],
        "babble": _english_babble(),
    }
    out_dir = DATA_DIR / "fleurs_noisy"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in picked:
        speech = sf.read(DATA_DIR / r["audio"], dtype="float32")[0]
        for kind, sources in noise_sources.items():
            noise = sources[int(rng.integers(0, len(sources)))]
            for snr in snrs:
                uid = f"{r['id']}__{kind}_{snr}dB"
                wav = out_dir / "audio" / f"{uid}.wav"
                sf.write(wav, _mix(speech, noise, snr, rng), SR, subtype="PCM_16")
                rows.append(dict(r, id=uid, audio=str(wav.relative_to(DATA_DIR)), source="fleurs_noisy",
                                 meta=dict(r["meta"], noise=kind, snr_db=snr, clean_id=r["id"])))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    print(f"fleurs_noisy: {len(rows)} clips ({len(picked)} sentences x {len(noise_sources)} noises x {len(snrs)} SNRs)")
    return rows


def prepare_fleurs_padded(n=40) -> list[dict]:
    rows_in = load_rows("fleurs_nb")
    rng = np.random.default_rng(5)
    out_dir = DATA_DIR / "fleurs_padded"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in sorted(rng.choice(len(rows_in), size=min(n, len(rows_in)), replace=False)):
        r = rows_in[int(i)]
        speech = sf.read(DATA_DIR / r["audio"], dtype="float32")[0]
        kind = ["silence", "pink_-45dB"][len(rows) % 2]

        def pad(secs):
            n_s = int(secs * SR)
            return np.zeros(n_s, np.float32) if kind == "silence" else _at_dbfs(_pink(n_s, rng), -45)

        audio = np.concatenate([pad(rng.uniform(2, 5)), speech, pad(rng.uniform(10, 20))])
        uid = f"{r['id']}__pad_{kind}"
        wav = out_dir / "audio" / f"{uid}.wav"
        sf.write(wav, audio, SR, subtype="PCM_16")
        rows.append(dict(r, id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                         source="fleurs_padded", meta=dict(r["meta"], padding=kind)))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    print(f"fleurs_padded: {len(rows)} clips")
    return rows


def prepare_ordbank() -> dict:
    """Norsk Ordbank (CC BY 4.0) -> compact tables for the lenient scorer:
    variants_{lang}.json.gz: form -> [(lemma|inflection) keys shared by >=2 normed forms]  (gender ignored)
    forms_{lang}.json.gz:    every normed alphabetic word form of the written standard."""
    import gzip
    import hashlib
    import urllib.request

    out_dir = DATA_DIR / "ordbank"
    out_dir.mkdir(parents=True, exist_ok=True)
    gender = {"mask", "fem", "nøyt", "m/f"}
    info = {}
    for lang, url in ORDBANK_URLS.items():
        raw = out_dir / Path(url).name
        if not raw.exists():
            urllib.request.urlretrieve(url, raw)
        info[lang] = dict(url=url, sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
        keys, forms = {}, set()
        with tarfile.open(raw) as tf:
            member = next(m for m in tf if m.isfile() and "fullform" in m.name)
            text = tf.extractfile(member).read().decode("latin1").splitlines()
        header = text[0].split("\t")
        col = {h: i for i, h in enumerate(header)}
        for line in text[1:]:
            f = line.split("\t")
            if len(f) < len(header) or f[col["NORMERING"]] != "normert":
                continue
            form = f[col["OPPSLAG"]].lower()
            if not form.isalpha():
                continue
            forms.add(form)
            tag = " ".join(t for t in f[col["TAG"]].split() if t not in gender and t != "normert")
            keys.setdefault(f"{f[col['LEMMA_ID']]}|{tag}", set()).add(form)
        index = {}
        for k, fs in keys.items():
            if len(fs) > 1:
                for form in fs:
                    index.setdefault(form, []).append(k)
        with gzip.open(out_dir / f"variants_{lang}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(index, f)
        with gzip.open(out_dir / f"forms_{lang}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(sorted(forms), f)
        print(f"ordbank {lang}: {len(forms)} forms, {len(index)} with allowed variants")
    return info


ALL_SETS = ["ordbank", "fleurs_nb", "fleurs_nb2en", "npsc_nb", "npsc_nn", "samtale", "nst", "musan", "noise_probe",
            "fleurs_padded", "fleurs_noisy"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    p.add_argument("--limit", type=int, default=None, help="cap FLEURS/NPSC (for smoke tests)")
    p.add_argument("--npsc-nb", type=int, default=1000, help="Bokmål NPSC sentences to sample")
    p.add_argument("--npsc-nn", type=int, default=100000, help="max Nynorsk NPSC sentences (default: all)")
    p.add_argument("--nst-per-shard", type=int, default=500)
    p.add_argument("--musan-tar", type=Path, default=DATA_DIR / "musan.tar.gz",
                   help="local copy of OpenSLR 17 musan.tar.gz (see `python -m bench.data --help`)")
    a = p.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rev_path = DATA_DIR / "REVISIONS.json"
    revisions = json.loads(rev_path.read_text()) if rev_path.exists() else {}
    revisions.update(fleurs_parquet=FLEURS_PARQUET_REV, npsc=NPSC_REV, nb_samtale=SAMTALE_REV, nst=NST_REV,
                     noise_probe=NOISE_PROBE_VERSION, musan=f"{MUSAN_URL} (local copy)")
    if "ordbank" in a.sets:
        revisions["ordbank"] = prepare_ordbank()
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
    if "samtale" in a.sets:
        prepare_samtale()
    if "nst" in a.sets:
        prepare_nst(a.nst_per_shard)
    musan = prepare_musan(a.musan_tar) if {"musan", "noise_probe", "fleurs_noisy"} & set(a.sets) else None
    if "noise_probe" in a.sets:
        rows = prepare_noise_probe(musan)
        print(f"noise_probe: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min")
    if "fleurs_padded" in a.sets:
        prepare_fleurs_padded()
    if "fleurs_noisy" in a.sets:
        if musan:
            prepare_fleurs_noisy(musan)
        else:
            print("fleurs_noisy: skipped (no MUSAN archive; see above)")
    rev_path.write_text(json.dumps(revisions, indent=2))


if __name__ == "__main__":
    main()
