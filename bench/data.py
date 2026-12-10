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
                the same audio; speaker and dialect-area labels. NB-anchored: every test speaker and recording also
                occurs in its train split, and the references were corrected from drafts made by NB's own ASR.
  nst           NST test (Språkbanken via NbAiLab/NST, CC0): read sentences, close-talk and distant microphone,
                1000 sampled sentences; an anchor to NB's own reported NST numbers.
  noise_probe   Non-speech clips: synthetic (silence, noise, hum, clicks, beeps) and MUSAN music and noise
                (OpenSLR 17, CC BY 4.0, read from a local copy: data/musan.tar.gz): any output is a hallucination.
  fleurs_padded FLEURS clips padded with 10-20 s of silence or quiet noise: hallucination with speech present.
  fleurs_noisy  120 FLEURS sentences mixed with instrumental MUSAN music, MUSAN noise, or 3 competing English
                talkers at 10/5/0 dB SNR (relative to active speech level).
  channel       60 FLEURS + 60 NB Samtale (no-overlap) clips through telephone (8 kHz G.711 mu-law), Opus 12 kbit/s,
                MP3 16 kbit/s and synthetic reverberation (RT60 0.6 s).
  fleurs_trunc  120 FLEURS / NB Samtale clips cut at 50-70 % of their length, scored against the *full* reference:
  samtale_trunc words produced beyond the audio that match the reference continuation reveal a language-model
                prior or memorised text (FLEURS sentences are public FLoRes text; Samtale is the control).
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
ORDBANK_SHA256 = {"nob": "57d91cb3f17b85befa50a3b56fcaed9800ca665b39486fe97b668add914d5f60",
                  "nno": "32987494b77c54b5c3890e891b99e35d5a45a16643a5c1820cd5e02fd55b1b8d"}
MUSAN_BYTES = 11086114085
MUSAN_SHA256 = "86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1"
KEYWORD_LIST_SIZE = 8   # names per keyword list (true names in the utterance + same-source fillers)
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

    # keyword prompting: per-utterance lists (see keyword_lists()); the name universe = speaker names per meeting
    names_by_meeting = {}
    for s in sents:
        nm = (s.get("speaker_name") or "").strip()
        if nm and nm[0].isupper() and nm.lower() not in ("presidenten", "president"):
            names_by_meeting.setdefault(s["meeting_date"], set()).add(nm)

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
        keyword_lists(rows, {m: sorted(v) for m, v in names_by_meeting.items()}, lambda r: r["meta"]["meeting"],
                      seed=11 if name == "npsc_nb" else 12)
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
                             refs_alt=[], lang="nob", source="noise_probe", cluster=f"musan:{path.name}",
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


def _capitalised(text: str) -> list[str]:
    """Capitalised words that do not start a sentence (proper nouns, mostly)."""
    toks = re.sub(r"<[^>]+>", " ", text).split()
    out = []
    for i, t in enumerate(toks):
        w = re.sub(r"[^\wÆØÅæøå-]", "", t)
        if i > 0 and w[:1].isupper() and not toks[i - 1].endswith((".", "!", "?", ":")) and len(w) > 1:
            out.append(w)
    return out


def keyword_lists(rows, universe: dict, group_of, seed: int, size: int = KEYWORD_LIST_SIZE):
    """Per utterance: `keywords` = the names that occur in it + fillers from the same meeting/recording, up to
    `size` entries; `keywords_distractor` = equally many entries from other groups that share no word with the
    utterance's names. `keyword_targets` = the normalised name words in the reference (what keywords should fix).
    Lists are short (<= ~30 words) so they fit Whisper's 223-token prompt window."""
    from bench.normalize import lenient

    rng = random.Random(seed)
    groups = sorted(universe)
    for r in rows:
        g = group_of(r)
        ref_caps = set(_capitalised(r["ref"]))
        pool = universe.get(g, [])
        # a name (possibly multi-word) is "in" the utterance if any of its words appears capitalised in the reference
        present = [n for n in pool if set(n.split()) & ref_caps]
        fill = [n for n in pool if n not in present]
        rng.shuffle(fill)
        chosen = (present + fill)[:size]
        rng.shuffle(chosen)
        others = sorted({n for h in groups if h != g for n in universe[h]
                         if not set(n.split()) & {w for p in present for w in p.split()} and n not in pool})
        rng.shuffle(others)
        r["keywords"] = " ".join(chosen)
        r["keywords_distractor"] = " ".join(others[:len(chosen)])
        # normalised like the lenient scorer (hyphens joined: Sem-Jacobsen -> semjacobsen)
        name_words = {t for p in present for w in p.split() for t in lenient(w).split()}
        ref_words = {t for w in ref_caps for t in lenient(w).split()}
        r["keyword_targets"] = sorted(name_words & ref_words)


def _active_power(x: np.ndarray, frame: int = 320) -> float:
    """Mean power over active frames (energy within 40 dB of the loudest frame), a simple ITU-T P.56 stand-in."""
    n = len(x) // frame
    if n == 0:
        return float(np.mean(x ** 2) + 1e-12)
    e = (x[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12
    active = e[e >= e.max() * 1e-4]
    return float(active.mean())


def _codec_roundtrip(audio: np.ndarray, codec: str, rate: int, bit_rate: int | None) -> np.ndarray:
    """Encode + decode with PyAV (bundled FFmpeg), back to 16 kHz float32."""
    import av

    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    src = _resample(pcm.astype(np.float32) / 32767, SR, rate)
    buf = io.BytesIO()
    fmt = {"pcm_mulaw": "wav", "libopus": "ogg", "libmp3lame": "mp3"}[codec]
    with av.open(buf, "w", format=fmt) as out:
        st = out.add_stream(codec, rate=rate)
        st.layout = "mono"
        if bit_rate:
            st.bit_rate = bit_rate
        frame_len = 960 if codec == "libopus" else 1152 if codec == "libmp3lame" else 1024
        data = (np.clip(src, -1, 1) * 32767).astype(np.int16)
        for k in range(0, len(data), frame_len):
            fr = av.AudioFrame.from_ndarray(data[None, k:k + frame_len], format="s16", layout="mono")
            fr.sample_rate = rate
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)
    buf.seek(0)
    dec = []
    with av.open(buf) as inp:
        for fr in inp.decode(audio=0):
            a = fr.to_ndarray().astype(np.float32)
            if a.dtype != np.float32 or np.abs(a).max() > 2:
                a = a / 32768.0
            dec.append(a.mean(0) if a.ndim == 2 else a)
            sr_dec = fr.sample_rate
    y = _resample(np.concatenate(dec), sr_dec, SR)
    return y[:len(audio)].astype(np.float32)


def _resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _telephone(audio: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    sos = butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")
    band = sosfilt(sos, audio).astype(np.float32)
    return _codec_roundtrip(band, "pcm_mulaw", 8000, None)


def _reverb(audio: np.ndarray, rng, rt60=0.6) -> np.ndarray:
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir ** 2))
    y = np.convolve(audio, rir)[:len(audio)]
    return (y / (np.abs(y).max() + 1e-9) * min(0.9, np.abs(audio).max() + 1e-9)).astype(np.float32)


def prepare_channel(n_each=60) -> list[dict]:
    rng = np.random.default_rng(21)
    sources = []
    fl = load_rows("fleurs_nb")
    by_sent = {}
    for r in fl:
        by_sent.setdefault(r["cluster"], r)
    pool = sorted(by_sent.values(), key=lambda r: r["id"])
    sources += [pool[int(i)] for i in sorted(rng.choice(len(pool), size=min(n_each, len(pool)), replace=False))]
    sm = [r for r in load_rows("samtale_nb") if not r["meta"].get("overlap") and r["duration"] >= 3]
    sources += [sm[int(i)] for i in sorted(rng.choice(len(sm), size=min(n_each, len(sm)), replace=False))]
    conditions = {
        "telephone": _telephone,
        "opus12k": lambda a: _codec_roundtrip(a, "libopus", 16000, 12000),
        "mp3_16k": lambda a: _codec_roundtrip(a, "libmp3lame", 16000, 16000),
        "reverb": lambda a: _reverb(a, rng),
    }
    out_dir = DATA_DIR / "channel"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in sources:
        clean = sf.read(DATA_DIR / r["audio"], dtype="float32")[0]
        for cond, fn in conditions.items():
            uid = f"{r['id']}__{cond}"
            wav = out_dir / "audio" / f"{uid}.wav"
            sf.write(wav, fn(clean), SR, subtype="PCM_16")
            rows.append(dict(r, id=uid, audio=str(wav.relative_to(DATA_DIR)), source="channel",
                             meta=dict(r["meta"], condition=cond, clean_id=r["id"], clean_set=r["source"])))
    write_jsonl(out_dir / "manifest.jsonl", rows)
    print(f"channel: {len(rows)} clips ({len(sources)} clips x {len(conditions)} conditions)")
    return rows


def prepare_truncated(n=120) -> dict[str, list[dict]]:
    """Clips cut at 50-70 % of their length; reference = the full transcript, plus the cut fraction."""
    out = {}
    for src, name, min_words in (("fleurs_nb", "fleurs_trunc", 12), ("samtale_nb", "samtale_trunc", 12)):
        rng = np.random.default_rng(31)
        rows_in = [r for r in load_rows(src) if len(r["ref"].split()) >= min_words
                   and not r["meta"].get("overlap")]
        by_cluster = {}
        for r in rows_in:   # FLEURS: one clip per sentence
            by_cluster.setdefault(r["cluster"] if src == "fleurs_nb" else r["id"], r)
        pool = sorted(by_cluster.values(), key=lambda r: r["id"])
        picked = [pool[int(i)] for i in sorted(rng.choice(len(pool), size=min(n, len(pool)), replace=False))]
        out_dir = DATA_DIR / name
        (out_dir / "audio").mkdir(parents=True, exist_ok=True)
        rows = []
        for r in picked:
            a = sf.read(DATA_DIR / r["audio"], dtype="float32")[0]
            frac = float(rng.uniform(0.5, 0.7))
            uid = f"{r['id']}__cut{int(frac * 100)}"
            wav = out_dir / "audio" / f"{uid}.wav"
            sf.write(wav, a[:int(len(a) * frac)], SR, subtype="PCM_16")
            rows.append(dict(r, id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(a) * frac / SR,
                             source=name, meta=dict(r["meta"], cut_fraction=frac, full_duration=r["duration"])))
        write_jsonl(out_dir / "manifest.jsonl", rows)
        print(f"{name}: {len(rows)} truncated clips")
        out[name] = rows
    return out


def write_fingerprint():
    """ids + audio sha256 per set -> DATA_DIR/FINGERPRINT.json (copied into results/ by bench.score)."""
    import hashlib

    fp = {}
    for man in sorted(DATA_DIR.glob("*/manifest.jsonl")):
        rows = load_rows(man.parent.name)
        h = hashlib.sha256()
        for r in sorted(rows, key=lambda r: r["id"]):
            h.update(r["id"].encode())
            h.update(hashlib.sha256((DATA_DIR / r["audio"]).read_bytes()).digest())
        fp[man.parent.name] = dict(n=len(rows), sha256=h.hexdigest())
    (DATA_DIR / "FINGERPRINT.json").write_text(json.dumps(fp, indent=2))
    return fp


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
                if re.search(r"<(unint|unk)>|%qqq", (r.get("orthographic") or "") + (r.get("verbatim") or "")
                             + (r.get("transcription") or "")):
                    continue   # unintelligible part: the reference is incomplete (as NPSC <qq>/<INAUDIBLE>)
                audio, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
                audio = _to_16k_mono(audio, sr)
                uid = f"samtale_{Path(member.name).stem}"
                wav = DATA_DIR / name / "audio" / f"{uid}.wav"
                sf.write(wav, audio, SR, subtype="PCM_16")
                rows.append(dict(id=uid, audio=str(wav.relative_to(DATA_DIR)), duration=len(audio) / SR,
                                 ref=r["orthographic"], refs_alt=[], ref_styles={"verbatim": r["verbatim"]},
                                 lang=lang, source=name, cluster=f"spk{r['speaker_id']}",   # replaced by speaker/recording groups below
                                 meta=dict(speaker_id=r["speaker_id"], dialect=r["dialect"], gender=r["gender"],
                                           source_type=r["source_type"], source_file=r["source_file_id"],
                                           overlap=bool(r["overlap_previous"] or r["overlap_next"]))))
        rows.sort(key=lambda r: r["id"])
        # bootstrap/permutation unit: speakers recur across recordings and recordings share speakers, so the
        # independent unit is a connected group of speakers and recordings (union-find over both)
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for r in rows:
            a, b = find("s:" + r["meta"]["speaker_id"]), find("r:" + r["meta"]["source_file"])
            if a != b:
                parent[max(a, b)] = min(a, b)
        roots = {}
        for r in rows:
            g = roots.setdefault(find("s:" + r["meta"]["speaker_id"]), f"grp{len(roots):02d}")
            r["cluster"] = g
        # keyword universe per recording: capitalised words that are not sentence-initial (names, places, brands)
        universe = {}
        for r in rows:
            universe.setdefault(r["meta"]["source_file"], set()).update(_capitalised(r["ref"]))
        keyword_lists(rows, {k: sorted(v) for k, v in universe.items()}, lambda r: r["meta"]["source_file"],
                      seed=13 if name == "samtale_nb" else 14)
        write_jsonl(DATA_DIR / name / "manifest.jsonl", rows)
        print(f"{name}: {len(rows)} segments, {sum(r['duration'] for r in rows) / 60:.1f} min, "
              f"{len({r['meta']['speaker_id'] for r in rows})} speakers in {len({r['cluster'] for r in rows})} "
              f"connected speaker/recording groups")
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
  rsync -P musan.tar.gz <gpu-node>:<repo>/data/musan.tar.gz      (the repo root works too)
or pass --musan-tar /path/to/musan.tar.gz. Without it, the MUSAN parts of noise_probe and fleurs_noisy are skipped."""


def _musan_vocals(tar_path: Path) -> tuple[dict[str, str], int]:
    """Pass 1: read the music ANNOTATIONS files (id genre vocals artist, as in Kaldi's make_musan.py) and count
    the noise files, so pass 2 can spread its picks over the whole collection."""
    vocals, n_noise = {}, 0
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf:
            if member.isfile() and member.name.startswith("musan/noise/") and member.name.endswith(".wav"):
                n_noise += 1
            if member.isfile() and member.name.startswith("musan/music/") and member.name.endswith("ANNOTATIONS"):
                for line in tf.extractfile(member).read().decode("utf-8", "replace").splitlines():
                    f = line.split()
                    if len(f) >= 3 and f[2] in ("Y", "N"):
                        vocals[f[0]] = f[2]
    return vocals, n_noise


def prepare_musan(tar_path: Path, n_music=60, n_noise=60) -> dict[str, list[Path]] | None:
    """Keep a spread of instrumental music and noise files from a local MUSAN archive, cut to 30 s. Music with
    vocals is excluded (lyrics would count as hallucinations). Reads the whole archive twice (local, a few minutes)."""
    out = {"music": DATA_DIR / "musan" / "music", "noise": DATA_DIR / "musan" / "noise"}
    have = {k: sorted(d.glob("*.wav")) for k, d in out.items() if d.exists()}
    if len(have.get("music", [])) >= n_music and len(have.get("noise", [])) >= n_noise:
        return have
    if not tar_path.exists():
        print(MUSAN_HELP)
        return None
    size = tar_path.stat().st_size
    if size != MUSAN_BYTES:
        print(f"{tar_path}: {size} bytes, expected {MUSAN_BYTES} (incomplete download?); MUSAN parts skipped")
        print(MUSAN_HELP)
        return None
    import hashlib
    print(f"checking sha256 of {tar_path} ...", flush=True)
    h = hashlib.sha256()
    with open(tar_path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != MUSAN_SHA256:
        print(f"{tar_path}: sha256 {h.hexdigest()} != expected {MUSAN_SHA256}; MUSAN parts skipped")
        return None
    print(f"reading {tar_path}: pass 1 (music annotations) ...", flush=True)
    vocals, n_noise_files = _musan_vocals(tar_path)
    n_instr = sum(v == "N" for v in vocals.values())
    print(f"  {len(vocals)} music tracks annotated, {n_instr} instrumental; {n_noise_files} noise files", flush=True)
    if not vocals:
        raise SystemExit("MUSAN: no music ANNOTATIONS found; cannot exclude music with vocals")
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    seen = {"music": 0, "noise": 0}
    kept = {"music": [], "noise": []}
    # evenly spaced picks over the whole collection (sources differ by subfolder: fma, jamendo, free-sound, ...)
    step = {"music": max(1, n_instr // n_music), "noise": max(1, n_noise_files // n_noise)}
    quota = {"music": n_music, "noise": n_noise}
    next_pick = {"music": 0, "noise": 0}   # pick the first long-enough file at or after each evenly spaced position
    rng = np.random.default_rng(0)
    print(f"reading {tar_path}: pass 2 (audio) ...", flush=True)
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf:
            parts = member.name.split("/")
            kind = parts[1] if len(parts) > 1 else ""
            if kind not in kept or not member.isfile() or not member.name.endswith(".wav"):
                continue
            if kind == "music" and vocals.get(Path(member.name).stem) != "N":
                continue
            seen[kind] += 1
            if seen[kind] - 1 < next_pick[kind] or len(kept[kind]) >= quota[kind]:
                continue
            audio, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
            audio = _to_16k_mono(audio, sr)
            if len(audio) < 5 * SR:
                continue   # too short: try the next file, keep the position
            next_pick[kind] = seen[kind] - 1 + step[kind]
            start = int(rng.integers(0, max(1, len(audio) - 30 * SR)))
            path = out[kind] / f"{kind}_{len(kept[kind]):03d}_{Path(member.name).stem}.wav"
            sf.write(path, audio[start:start + 30 * SR], SR, subtype="PCM_16")
            kept[kind].append(path)
            print(f"  {kind}: {seen[kind]} files read, {len(kept[kind])}/{quota[kind]} kept  ({member.name})", flush=True)
    print(f"musan: kept {len(kept['music'])} instrumental music, {len(kept['noise'])} noise files")
    if len(kept["music"]) < quota["music"] // 2 or len(kept["noise"]) < quota["noise"] // 2:
        raise SystemExit(f"MUSAN: too few files kept ({ {k: len(v) for k, v in kept.items()} }); archive layout changed?")
    return {k: sorted(d.glob("*.wav")) for k, d in out.items()}


def _mix(speech: np.ndarray, noise: np.ndarray, snr_db: float, rng) -> np.ndarray:
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    start = int(rng.integers(0, len(noise) - len(speech) + 1))
    noise = noise[start:start + len(speech)]
    ps, pn = _active_power(speech), np.mean(noise ** 2) + 1e-12   # SNR relative to active speech level
    mixed = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    peak = np.abs(mixed).max()
    return (mixed / peak * 0.9 if peak > 0.99 else mixed).astype(np.float32)


def _english_babble(n_voices=3, count=40, secs=30):
    """Competing talkers: 3 English FLEURS voices summed (intelligible at 0 dB; not diffuse babble)."""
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


def prepare_fleurs_noisy(musan, n_clips=120, snrs=(10, 5, 0)) -> list[dict]:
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
    """FLEURS clips (<= 14 s) with 2-3 s before and 10-20 s after of silence or quiet noise, at most 29.5 s total."""
    rows_in = load_rows("fleurs_nb")
    rng = np.random.default_rng(5)
    out_dir = DATA_DIR / "fleurs_padded"
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    short = [r for r in rows_in if r["duration"] <= 14]
    for i in sorted(rng.choice(len(short), size=min(n, len(short)), replace=False)):
        r = short[int(i)]
        speech = sf.read(DATA_DIR / r["audio"], dtype="float32")[0]
        kind = ["silence", "pink_-45dB"][len(rows) % 2]

        def pad(secs):
            n_s = int(secs * SR)
            return np.zeros(n_s, np.float32) if kind == "silence" else _at_dbfs(_pink(n_s, rng), -45)

        pre = rng.uniform(2, 3)
        post = min(rng.uniform(10, 20), 29.5 - pre - len(speech) / SR)   # stay in one 30 s window for every model
        if post < 5:
            continue
        audio = np.concatenate([pad(pre), speech, pad(post)])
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
    variants_{lang}.json.gz: form -> {lemma_id: [all its tags in that lemma]}, for every form that shares a
        (lemma, tag) with another form (i.e. has an allowed parallel form). Tags merge masculine/feminine only;
        imperatives are left out (they collide with nouns and adjectives and rarely occur in transcripts).
    forms_{lang}.json.gz: every normed alphabetic word form of the written standard."""
    import gzip
    import hashlib
    import urllib.request

    out_dir = DATA_DIR / "ordbank"
    out_dir.mkdir(parents=True, exist_ok=True)
    merge = {"mask": "mf", "fem": "mf"}
    info = {}
    for lang, url in ORDBANK_URLS.items():
        raw = out_dir / Path(url).name
        if not raw.exists():
            urllib.request.urlretrieve(url, raw)
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        if digest != ORDBANK_SHA256[lang]:
            raise SystemExit(f"{raw}: sha256 {digest} != pinned {ORDBANK_SHA256[lang]} (file changed upstream?)")
        info[lang] = dict(url=url, sha256=digest)
        with tarfile.open(raw) as tf:
            member = next(m for m in tf if m.isfile() and "fullform" in m.name)
            text = tf.extractfile(member).read().decode("latin1").splitlines()
        header = text[0].split("\t")
        col = {h: i for i, h in enumerate(header)}
        readings, key_forms, forms = {}, {}, set()
        for line in text[1:]:
            f = line.split("\t")
            if len(f) < len(header) or f[col["NORMERING"]] != "normert":
                continue
            form = f[col["OPPSLAG"]].lower()
            if not form.isalpha():
                continue
            forms.add(form)
            tags = f[col["TAG"]].split()
            if "imp" in tags:
                continue
            # keep part of speech + inflection; drop syntax/valency annotations like <trans1> (not <perf-part>)
            tag = " ".join(merge.get(t, t) for t in tags
                           if t != "normert" and (not t.startswith("<") or t == "<perf-part>"))
            lemma = f[col["LEMMA_ID"]]
            readings.setdefault(form, {}).setdefault(lemma, set()).add(tag)
            key_forms.setdefault((lemma, tag), set()).add(form)
        variant_forms = {w for fs in key_forms.values() if len(fs) > 1 for w in fs}
        table = {w: {lem: sorted(t) for lem, t in readings[w].items()} for w in sorted(variant_forms)}
        with gzip.open(out_dir / f"variants_{lang}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(table, f)
        with gzip.open(out_dir / f"forms_{lang}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(sorted(forms), f)
        print(f"ordbank {lang}: {len(forms)} forms, {len(table)} with allowed parallel forms")
    return info


ALL_SETS = ["ordbank", "fleurs_nb", "fleurs_nb2en", "npsc_nb", "npsc_nn", "samtale", "nst", "musan", "noise_probe",
            "fleurs_padded", "fleurs_noisy", "channel", "truncated"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    p.add_argument("--limit", type=int, default=None, help="cap FLEURS/NPSC (for smoke tests)")
    p.add_argument("--npsc-nb", type=int, default=1000, help="Bokmål NPSC sentences to sample")
    p.add_argument("--npsc-nn", type=int, default=100000, help="max Nynorsk NPSC sentences (default: all)")
    p.add_argument("--nst-per-shard", type=int, default=500)
    p.add_argument("--musan-tar", type=Path, default=None,
                   help="local copy of OpenSLR 17 musan.tar.gz (default: data/musan.tar.gz, else ./musan.tar.gz)")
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
    if a.musan_tar is None:
        from bench.common import ROOT
        a.musan_tar = next((p for p in (DATA_DIR / "musan.tar.gz", ROOT / "musan.tar.gz") if p.exists()),
                           DATA_DIR / "musan.tar.gz")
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
    if "channel" in a.sets:
        prepare_channel()
    if "truncated" in a.sets:
        prepare_truncated()
    rev_path.write_text(json.dumps(revisions, indent=2))
    print("fingerprint:", {k: v["n"] for k, v in write_fingerprint().items()})


if __name__ == "__main__":
    main()
