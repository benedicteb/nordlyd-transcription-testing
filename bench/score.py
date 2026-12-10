"""Score every results/raw/*.jsonl -> results/summary.{md,csv}, comparisons.{md,csv}, robustness.csv, keywords.csv.

  uv run python -m bench.score                      # everything
  uv run python -m bench.score --include-tags       # also tagged runs (e.g. smoke) -> *_with_tags.*
  uv run python -m bench.score --strict-provenance  # refuse results from mixed or uncommitted code

ASR scoring (corpus-level: total edits / total reference words):
  strict   basic normaliser, primary reference only
  lenient  lenient normaliser + Norsk Ordbank variant matching within the test set's written standard
           + numbers: digits and Norwegian number words both accepted ("800" = "åtte hundre", via num2words, on
           reference and output alike)
           (bench/normalize.pair) + the best of the alternative references of the same style (NPSC: verbatim
           `sentence_text` and normalised `normsentence_text`). The edit count comes from the best-matching
           reference; the word count (denominator) always from the primary one, so every system is divided by the
           same number.
  dedup    lenient + immediate repetitions (1-3 words) collapsed on both sides, denominator = the de-duplicated
           reference: insensitive to how a system handles repetitions and false starts (sensitivity check; NB
           Samtale's orthographic references keep them)
Verbatim references (NB Samtale @verbatim): fillers are mapped to one token instead of dropped, so filler
recognition counts but "ehm" vs "eee" does not.
Filler-only references (e.g. "eh") count any output as insertions (0 reference words, all inserted).
Subsets: "<set>!nooverlap" = NB Samtale segments without overlapping speech; "!vbclean" = clips whose references use
no digits (orthographic) and no <foreign> or spelled-out acronyms (verbatim), so verbatim conventions cannot decide
the comparison; combine as "!nooverlap+vbclean".
Reference style: NB Samtale has an orthographic (written-standard) and a verbatim reference for the same audio.
Each file is scored against both ("samtale_nb" and "samtale_nb@verbatim"); a system is compared on the style it
aims for (reading-optimised/default -> orthographic; verbatim systems -> verbatim).
CIs: cluster bootstrap (resampling whole clusters: NPSC/NST speakers; FLEURS sentences; NB Samtale connected groups
of speakers and recordings, since speakers recur across recordings), 10 000 resamples.
Significance: PRIMARY comparisons (pre-registered below, lenient scoring) use a paired cluster sign-flip
permutation test (100 000 permutations, p = (k+1)/(N+1)) with Holm correction over the primary family only.
Everything else in comparisons.md is exploratory: unadjusted p, read as descriptive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from bench.common import (ANCHOR_SETS, ASR_SETS, HEADLINE_SETS, INDOMAIN_SETS, PROBE_SETS, RAW_DIR, RESULTS_DIR,
                          SYSTEMS, TRANSLATION_SETS, read_jsonl)
from bench.normalize import basic, pair, pair_counted, verbalize_numbers

N_BOOT = 10_000
N_PERM = 100_000
SCORINGS = ("strict", "lenient", "dedup")

# Pre-registered primary comparisons, frozen by the git tag `preregistration` before the GPU run.
# Each family at its authors' recommended decoding: Nordlyd greedy (NB's helper), Whisper beam 5 (NB-Whisper card).
# NB Samtale rows use segments without overlapping speech. Holm correction applies to exactly these rows.
# Decision rule (pre-registered): "A better" (or "B better") only if p_holm < 0.05 (Holm over all nine; a missing row
# counts as p = 1) AND the point difference keeps its sign under every sensitivity scoring (strict, dedup,
# no-runaway, capped per-clip, no-digit clips); row 9 has one metric, so p_holm alone decides it. Otherwise "no clear
# difference". Row 7 is the positive control: if NB-Whisper does not beat OpenAI Whisper on FLEURS ("A better"), all
# other verdicts are suspended. Row 8 is a weaker control (NB Samtale is NB-anchored). NB Samtale rows cluster by
# connected speaker/recording groups (speakers recur across recordings).
PRIMARY = [
    ("nordlyd-1.7b-ro", "nb-whisper-large-beam5", "fleurs_nb", "Nordlyd 1.7B vs NB-Whisper large: read speech"),
    ("nordlyd-1.7b-ro", "nb-whisper-large-beam5", "samtale_nb!nooverlap", "… spontaneous Bokmål (NB-anchored)"),
    ("nordlyd-1.7b-ro", "nb-whisper-large-beam5", "samtale_nn!nooverlap", "… spontaneous Nynorsk (NB-anchored)"),
    ("nordlyd-1.7b-vb", "nb-whisper-large-verbatim-beam5", "samtale_nb@verbatim!nooverlap+vbclean",
     "verbatim vs verbatim, spontaneous Bokmål"),
    ("nordlyd-0.6b-ro", "nb-whisper-medium-beam5", "fleurs_nb", "size-matched (~0.78B vs ~0.76B): read"),
    ("nordlyd-0.6b-ro", "nb-whisper-medium-beam5", "samtale_nb!nooverlap", "size-matched: spontaneous"),
    ("nb-whisper-large-beam5", "whisper-large-v3-beam5", "fleurs_nb", "positive control: NB's data vs OpenAI's, read"),
    ("nb-whisper-large-beam5", "whisper-large-v3-beam5", "samtale_nb!nooverlap", "positive control: spontaneous"),
    ("nordlyd-1.7b-ro", "nb-whisper-large", "noise_probe", "hallucinated words per clip on non-speech (raw decoders)"),
]
# Exploratory pairs, compared on every ASR set both have (both scorings), unadjusted.
EXPLORATORY = [
    ("nordlyd-1.7b-ro", "nb-whisper-large"), ("nordlyd-1.7b-vb", "nb-whisper-large-verbatim"),
    ("nordlyd-0.6b-ro", "nb-whisper-medium"), ("nordlyd-0.6b-ro", "nb-whisper-large-distil-turbo-beta"),
    ("nordlyd-0.6b-ro", "whisper-large-v3-turbo"), ("nordlyd-1.7b-ro", "nordlyd-0.6b-ro"),
    ("nb-whisper-large", "whisper-large-v3"), ("nordlyd-1.7b-ro", "whisper-large-v3"),
    ("nb-whisper-large-beam5", "nb-whisper-large"), ("nordlyd-1.7b-ro-beam5", "nordlyd-1.7b-ro"),
    ("whisper-large-v3-beam5", "whisper-large-v3"), ("nordlyd-1.7b-vb", "nordlyd-1.7b-ro"),
    ("whisper-large-v3-no", "whisper-large-v3"), ("nordlyd-1.7b-ro", "qwen3-asr-1.7b"),
    ("nordlyd-1.7b-ro", "nb-whisper-large-beam5"), ("nb-whisper-large-beam5", "whisper-large-v3-beam5"),
    ("qwen3-asr-1.7b-da", "qwen3-asr-1.7b"),
]


# ---------------------------------------------------------------- per-utterance statistics

def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


@lru_cache(maxsize=200_000)
def _edits(ref: str, hyp: str):
    if not ref:
        return None
    rw = ref.split()
    if not hyp:
        return 0, len(rw), 0, len(ref)
    w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
    return w.substitutions, w.deletions, w.insertions, c.substitutions + c.deletions + c.insertions


_REPEAT = re.compile(r"\b(\w+(?:\s+\w+){0,2})(?:\s+\1\b)+")


def dedup(text: str) -> str:
    """Collapse immediate repetitions of 1-3 words ("som som", "for de som for de som")."""
    prev = None
    while prev != text:
        prev, text = text, _REPEAT.sub(r"\1", text)
    return text


@lru_cache(maxsize=400_000)
def _norm_pair(ref, hyp, scoring, lang, fillers="drop"):
    """(normalised ref, normalised hyp, words rewritten as allowed variants)"""
    if scoring == "strict":
        return basic(ref), basic(hyp), 0
    r, h, n = pair_counted(ref, hyp, lang, fillers)
    if scoring == "dedup":
        return dedup(r), dedup(h), n
    return r, h, n


def references(row, style=None):
    """(primary, alternatives) for a reference style; style None = the row's default reference."""
    if style:
        return (row.get("ref_styles") or {}).get(style), []
    return row["ref"], list(row.get("refs_alt") or [])


_ACRONYM = re.compile(r"\b[A-ZÆØÅ](?:\s+[A-ZÆØÅ])+\b")


def _vbclean(r):
    verb = (r.get("ref_styles") or {}).get("verbatim") or ""
    return not re.search(r"\d", r["ref"]) and "<foreign>" not in verb and not _ACRONYM.search(verb)


SUBSETS = {"nooverlap": lambda r: not (r.get("meta") or {}).get("overlap"), "vbclean": _vbclean,
           "nonum": lambda r: not re.search(r"\d", r["ref"])}


def split_label(ds: str):
    """'samtale_nb@verbatim!nooverlap' -> ('samtale_nb', 'verbatim', 'nooverlap')"""
    ds, _, subset = ds.partition("!")
    dataset, _, style = ds.partition("@")
    return dataset, style or None, subset or None


def subset_rows(rows, subset):
    for name in (subset.split("+") if subset else []):
        rows = [r for r in rows if SUBSETS[name](r)]
    return rows


def utt_stats(rows, scoring="lenient", style=None) -> pd.DataFrame:
    out = []
    for r in rows:
        primary, alts = references(r, style)
        if not primary:
            continue
        candidates = [primary] + (alts if scoring != "strict" else [])
        lang = r.get("lang")
        hyp_raw = r.get("hyp") or ""
        hyps = [hyp_raw]
        if scoring != "strict":   # digits vs number words must not decide: accept both readings on both sides
            candidates += [verbalize_numbers(c) for c in candidates if any(ch.isdigit() for ch in c)]
            if any(ch.isdigit() for ch in hyp_raw):
                hyps.append(verbalize_numbers(hyp_raw))
        fillers = "canon" if style == "verbatim" else "drop"
        best, n_words, n_chars, rewrites = None, None, None, 0
        for k, ref in enumerate(candidates):
            for hyp_c in hyps:
                nref, nhyp, nrw = _norm_pair(ref, hyp_c, scoring, lang, fillers)
                if k == 0 and n_words is None:   # the denominator always comes from the primary reference
                    n_words, n_chars = len(nref.split()), len(nref)
                if not n_words:   # filler-only reference: any output is inserted
                    nh = len(nhyp.split())
                    best, rewrites = (0, 0, nh, len(nhyp)), 0
                    break
                e = _edits(nref, nhyp)
                if e is None:
                    continue
                if best is None or sum(e[:3]) < sum(best[:3]):
                    best, rewrites = e, nrw
            if not n_words:
                break
        if best is None:
            continue
        S, D, I, ce = best
        hyp_words = len(_norm_pair("x", hyp_raw, scoring, lang, fillers)[1].split())
        out.append(dict(id=r["id"], cluster=r.get("cluster") or r["id"], ref_words=n_words, hyp_words=hyp_words,
                        S=S, D=D, I=I, char_edits=ce, ref_chars=n_chars, rewrites=rewrites,
                        is_empty=not hyp_raw.strip(),
                        truncated=bool(r.get("truncated")), latency_s=r.get("latency_s"),
                        amortized_latency_s=r.get("amortized_latency_s"), duration=r["duration"],
                        meta=r.get("meta") or {}))
    df = pd.DataFrame(out)
    if not df.empty:
        df["edits"] = df.S + df.D + df.I
        df["runaway"] = df.truncated | (df.hyp_words > 2 * df.ref_words + 5)
        df["clip_wer_capped"] = np.minimum(df.edits / df.ref_words.clip(lower=1), 1.0)   # NB's per_clip_cap_100
    return df


def corpus_wer(df):
    return df.edits.sum() / df.ref_words.sum()


def cluster_boot_ci(df, seed, num="edits", den="ref_words", n=N_BOOT):
    g = df.groupby("cluster")[[num, den]].sum()
    a, b = g[num].to_numpy(float), g[den].to_numpy(float)
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, n, 2000):
        idx = rng.integers(0, len(g), size=(min(2000, n - start), len(g)))
        vals.append(a[idx].sum(1) / np.maximum(b[idx].sum(1), 1))
    return np.percentile(np.concatenate(vals), [2.5, 97.5])


def parse_name(path: Path):
    parts = path.stem.split("__")
    return parts[0], parts[1], parts[2], (parts[3] if len(parts) > 3 else "")


def _meta(path):
    m = path.with_suffix(".meta.json")
    return json.loads(m.read_text()) if m.exists() else {}


def styles_for(rows):
    return [None] + sorted({k for r in rows[:50] for k in (r.get("ref_styles") or {})})


def label(dataset, style):
    return dataset if style is None else f"{dataset}@{style}"


def system_style(system):
    """Which reference style a system aims for: verbatim systems -> 'verbatim', everything else -> default."""
    return "verbatim" if SYSTEMS.get(system, {}).get("style") == "verbatim" else None


# ---------------------------------------------------------------- summaries

def asr_rows(rows_all, system, dataset):
    recs = []
    has_styles = any(r.get("ref_styles") for r in rows_all[:5])
    subsets = [None] + (["nooverlap"] if any((r.get("meta") or {}).get("overlap") for r in rows_all) else [])
    for style, subset in product(styles_for(rows_all), subsets):
        rows = subset_rows(rows_all, subset)
        rec = dict(dataset=label(dataset, style) + (f"!{subset}" if subset else ""), ref_style=style or "default",
                   subset=subset or "all", matched_style=(style == system_style(system)) if has_styles else True)
        for scoring in SCORINGS:
            df = utt_stats(rows, scoring, style)
            if df.empty:
                break
            lo, hi = cluster_boot_ci(df, _seed(system, dataset, style, subset, scoring))
            rec.update({f"wer_{scoring}": 100 * corpus_wer(df), f"wer_{scoring}_lo": 100 * lo,
                        f"wer_{scoring}_hi": 100 * hi, f"cer_{scoring}": 100 * df.char_edits.sum() / df.ref_chars.sum()})
            if scoring == "lenient":
                tot = df.ref_words.sum()
                keep = df[~df.runaway]
                lat, amort = df.latency_s.dropna(), df.amortized_latency_s.dropna()
                rec.update(n=len(df), clusters=df.cluster.nunique(),
                           variant_rewrites_per_100=100 * df.rewrites.sum() / tot,
                           wer_capped_mean=100 * df.clip_wer_capped.mean(),
                           sub=100 * df.S.sum() / tot, dele=100 * df.D.sum() / tot, ins=100 * df.I.sum() / tot,
                           empty=int(df.is_empty.sum()), truncated=int(df.truncated.sum()),
                           runaway=int(df.runaway.sum()),
                           wer_lenient_ex_own_runaway=100 * corpus_wer(keep) if len(keep) else None,
                           lat_med_ms=1000 * lat.median() if len(lat) else None,
                           lat_p90_ms=1000 * lat.quantile(0.9) if len(lat) else None,
                           rtf_med=(lat / df.loc[lat.index, "duration"]).median() if len(lat) else None,
                           amortized_ms=1000 * amort.mean() if len(amort) else None)
        else:
            recs.append(rec)
    return recs


_EN = {"the", "and", "of", "to", "is", "in", "that", "it", "was", "for", "with", "are", "this", "they", "have"}
_NO = {"og", "det", "som", "er", "på", "en", "til", "av", "ikke", "med", "har", "jeg", "eg", "ein", "ikkje", "å"}


def is_english(text):
    w = basic(text).split()
    en, no = sum(x in _EN for x in w), sum(x in _NO for x in w)
    return en > no


def translation_row(rows, system):
    import sacrebleu

    hyps = [r.get("hyp") or "" for r in rows]
    refs = [r["ref"] for r in rows]
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    clusters = np.array([r.get("cluster") or r["id"] for r in rows])
    uniq = np.unique(clusters)
    members = {c: np.where(clusters == c)[0] for c in uniq}
    rng = np.random.default_rng(_seed(system, "translation"))
    vals = []
    for _ in range(300):  # chrF is not additive over sentences: recompute on resampled clusters
        pick = np.concatenate([members[c] for c in rng.choice(uniq, size=len(uniq))])
        vals.append(sacrebleu.corpus_chrf([hyps[i] for i in pick], [[refs[i] for i in pick]], word_order=2).score)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(dataset="fleurs_nb2en", n=len(rows), clusters=len(uniq), chrf=chrf, chrf_lo=lo, chrf_hi=hi, bleu=bleu,
                pct_english=100 * np.mean([is_english(h) for h in hyps]),
                empty=sum(not h.strip() for h in hyps), truncated=sum(bool(r.get("truncated")) for r in rows))


def probe_row(rows):
    words = np.array([len(basic(r.get("hyp") or "").split()) for r in rows])
    mins = sum(r["duration"] for r in rows) / 60
    kinds = {}
    for r, w in zip(rows, words):
        kinds.setdefault((r.get("meta") or {}).get("kind", "?"), []).append(w > 0)
    worst = max(zip(words, [r.get("hyp") or "" for r in rows]))[1][:80] if len(rows) else ""
    return dict(dataset="noise_probe", n=len(rows), clips_with_output_pct=100 * (words > 0).mean(),
                words_per_min=words.sum() / mins, max_words=int(words.max()),
                truncated=sum(bool(r.get("truncated")) for r in rows),
                by_kind={k: round(100 * np.mean(v)) for k, v in sorted(kinds.items())}, worst_output=worst)


def summarise(include_tags: bool):
    out, provenance = [], set()
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        system, dataset, backend, tag = parse_name(path)
        if tag and not include_tags:
            continue
        rows = read_jsonl(path)
        if not rows:
            continue
        meta = _meta(path)
        env = meta.get("env") or {}
        provenance.add((env.get("git_sha"), bool(env.get("git_dirty"))))
        if dataset in ASR_SETS:
            recs = asr_rows(rows, system, dataset)
        elif dataset in TRANSLATION_SETS:
            recs = [translation_row(rows, system)]
        elif dataset in PROBE_SETS:
            recs = [probe_row(rows)]
        else:
            continue
        spec = SYSTEMS.get(system, {})
        det = [r.get("detected_language") for r in rows if r.get("detected_language")]
        for rec in recs:
            out.append(dict(system=system, base_dataset=dataset, backend=backend, tag=tag,
                            family=spec.get("family", spec.get("kind")), **rec,
                            rtfx=meta.get("rtfx"), load_s=meta.get("load_s"),
                            vram_torch_mb=meta.get("torch_peak_alloc_mb"), vram_nvml_mb=meta.get("nvml_peak_used_mb"),
                            detected_languages=(pd.Series(det).value_counts().head(3).to_dict() if det else None),
                            git_sha=env.get("git_sha"), gpu=env.get("gpu")))
    return pd.DataFrame(out), provenance


def robustness(include_tags=False):
    """fleurs_noisy WER (lenient) per noise type and SNR, plus the same sentences clean (from fleurs_nb)."""
    recs = []
    for path in sorted(RAW_DIR.glob("*__fleurs_noisy__transformers*.jsonl")):
        system, _, backend, tag = parse_name(path)
        if backend != "transformers" or (tag and not include_tags):
            continue
        rows = read_jsonl(path)
        clean_path = RAW_DIR / f"{system}__fleurs_nb__transformers{'__' + tag if tag else ''}.jsonl"
        if clean_path.exists():   # same clips in every column: only those whose clean version was run
            clean_rows = {r["id"]: r for r in read_jsonl(clean_path)}
            rows = [r for r in rows if r["meta"].get("clean_id") in clean_rows]
            clean = utt_stats([clean_rows[i] for i in sorted({r["meta"]["clean_id"] for r in rows})], "lenient")
            if not clean.empty:
                recs.append(dict(system=system, noise="clean", snr_db=None, wer=100 * corpus_wer(clean), n=len(clean)))
        df = utt_stats(rows, "lenient")
        if df.empty:
            continue
        df["noise"] = df.meta.map(lambda m: m.get("noise"))
        df["snr_db"] = df.meta.map(lambda m: m.get("snr_db"))
        for (noise, snr), g in df.groupby(["noise", "snr_db"]):
            lo, hi = cluster_boot_ci(g, _seed(system, noise, snr), n=2000)
            recs.append(dict(system=system, noise=noise, snr_db=snr, wer=100 * corpus_wer(g), wer_lo=100 * lo,
                             wer_hi=100 * hi, ins=100 * g.I.sum() / g.ref_words.sum(), n=len(g)))
    return pd.DataFrame(recs)


def _ref_token_correct(ref, hyp):
    """Per reference token: recognised exactly (aligned as 'equal')."""
    rw = ref.split()
    ok = [False] * len(rw)
    if hyp and rw:
        out = jiwer.process_words(ref, hyp)
        for ch in out.alignments[0]:
            if ch.type == "equal":
                for k in range(ch.ref_start_idx, ch.ref_end_idx):
                    ok[k] = True
    return rw, ok


KW_CONDITIONS = {"transformers": "no prompt", "transformers_kw": "names (incl. the true ones)",
                 "transformers_kwdistractor": "distractor names"}


def keyword_table(include_tags=False):
    """Keyword prompting (NPSC Bokmål, NB Samtale Bokmål): WER and target-word error rate per condition.
    Targets = the utterance's name words that are in its keyword list (stored at data preparation), scored on
    the lenient alignment. CI: cluster bootstrap over speakers."""
    recs = []
    for dataset in ("npsc_nb", "samtale_nb"):
        for path in sorted(RAW_DIR.glob(f"*__{dataset}__transformers*.jsonl")):
            system, _, backend, tag = parse_name(path)
            if (tag and not include_tags) or backend not in KW_CONDITIONS:
                continue
            if not (RAW_DIR / f"{system}__{dataset}__transformers_kw{'__' + tag if tag else ''}.jsonl").exists():
                continue  # only systems with a keyword run get rows (with their no-prompt baseline)
            rows = read_jsonl(path)
            # the same utterances in every condition of this system/dataset
            sfx = f"__{tag}" if tag else ""
            common = None
            for b in KW_CONDITIONS:
                q = RAW_DIR / f"{system}__{dataset}__{b}{sfx}.jsonl"
                if q.exists():
                    ids = {x["id"] for x in read_jsonl(q)}
                    common = ids if common is None else common & ids
            rows = [r for r in rows if r["id"] in (common or set())]
            per = []
            for r in rows:
                targets = set(r.get("keyword_targets") or [])
                if not targets:
                    continue
                ref, hyp = pair(r["ref"], r.get("hyp") or "", r.get("lang"))
                rw, ok = _ref_token_correct(ref, hyp)
                tot = sum(w in targets for w in rw)
                err = sum(w in targets and not k for w, k in zip(rw, ok))
                if tot:
                    per.append(dict(cluster=r.get("cluster") or r["id"], edits=err, ref_words=tot))
            t = pd.DataFrame(per)
            df = utt_stats(rows, "lenient")
            rec = dict(system=system, dataset=dataset, condition=KW_CONDITIONS[backend], wer=100 * corpus_wer(df),
                       target_words=int(t.ref_words.sum()) if len(t) else 0)
            if len(t):
                lo, hi = cluster_boot_ci(t, _seed(system, dataset, backend, "kw"), n=2000)
                rec.update(target_word_error=100 * t.edits.sum() / t.ref_words.sum(), lo=100 * lo, hi=100 * hi)
            recs.append(rec)
    return pd.DataFrame(recs)


def continuation_table(include_tags=False):
    """Truncated clips (cut at 50-70 %): reference words beyond the cut (+2 words slack) that the output still
    contains, in order. High values on FLEURS (public FLoRes text) but not on NB Samtale suggest memorised text;
    high on both suggests a strong language-model prior."""
    recs = []
    for dataset in ("fleurs_trunc", "samtale_trunc"):
        for path in sorted(RAW_DIR.glob(f"*__{dataset}__transformers*.jsonl")):
            system, _, backend, tag = parse_name(path)
            if (tag and not include_tags) or backend != "transformers":
                continue
            beyond, clips_with, n = 0, 0, 0
            for r in read_jsonl(path):
                ref, hyp = pair(r["ref"], r.get("hyp") or "", r.get("lang"))
                rw, ok = _ref_token_correct(ref, hyp)
                cut = int(round(r["meta"]["cut_fraction"] * len(rw))) + 2
                k = sum(ok[cut:])
                beyond += k
                clips_with += k >= 3
                n += 1
            recs.append(dict(system=system, dataset=dataset, n=n, words_beyond_cut_per_clip=beyond / max(n, 1),
                             clips_with_3plus_pct=100 * clips_with / max(n, 1)))
    return pd.DataFrame(recs)


def condition_table(dataset, key, include_tags=False):
    """WER (lenient) per meta[key] condition for a robustness set, next to the same clips clean. Only clips whose
    clean version was also run are used, so every column covers exactly the same clips."""
    recs = []
    for path in sorted(RAW_DIR.glob(f"*__{dataset}__transformers*.jsonl")):
        system, _, backend, tag = parse_name(path)
        if backend != "transformers" or (tag and not include_tags):
            continue
        rows = read_jsonl(path)
        by_set = {}
        for r in rows:
            by_set.setdefault(r["meta"].get("clean_set", "fleurs_nb"), []).append(r)
        for cset, rs in sorted(by_set.items()):
            cpath = RAW_DIR / f"{system}__{cset}__transformers{'__' + tag if tag else ''}.jsonl"
            if not cpath.exists():
                continue
            clean_rows = {r["id"]: r for r in read_jsonl(cpath)}
            rs = [r for r in rs if r["meta"].get("clean_id") in clean_rows]
            if not rs:
                continue
            clean = utt_stats([clean_rows[i] for i in sorted({r["meta"]["clean_id"] for r in rs})], "lenient")
            recs.append(dict(system=system, set=cset, condition="clean", wer=100 * corpus_wer(clean), n=len(clean)))
            df = utt_stats(rs, "lenient")
            df["cond"] = df.meta.map(lambda m: m.get(key))
            for cond, g in df.groupby("cond"):
                lo, hi = cluster_boot_ci(g, _seed(system, dataset, cset, cond), n=2000)
                recs.append(dict(system=system, set=cset, condition=cond, wer=100 * corpus_wer(g), lo=100 * lo,
                                 hi=100 * hi, n=len(g)))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- comparisons

def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired(rows_a, rows_b, scoring, style, seed, permutations=0, exclude_runaway=False, capped=False):
    """Paired cluster statistics on WER(A) - WER(B) over the utterances both have, both divided by the same
    primary-reference word counts. Bootstrap CI; optional sign-flip permutation p-value.
    exclude_runaway: drop utterances where either system ran away. capped: mean per-clip WER capped at 100 %
    (NB's per_clip_cap_100) instead of corpus WER."""
    da, db = utt_stats(rows_a, scoring, style), utt_stats(rows_b, scoring, style)
    m = da.merge(db, on=["id", "cluster"], suffixes=("_a", "_b"))
    if len(m) != len(da) or len(m) != len(db):
        print(f"  warning: unequal n ({len(da)} vs {len(db)}); using the {len(m)} shared utterances", file=sys.stderr)
    if exclude_runaway:
        m = m[~(m.runaway_a | m.runaway_b)]
    if capped:   # per-clip mean: each clip weighs 1, edits = capped clip WER
        m = m.assign(edits_a=m.clip_wer_capped_a, edits_b=m.clip_wer_capped_b, ref_words_a=1.0)
    g = m.groupby("cluster")[["edits_a", "edits_b", "ref_words_a"]].sum()
    ea, eb, w = g.edits_a.to_numpy(float), g.edits_b.to_numpy(float), g.ref_words_a.to_numpy(float)
    point = 100 * (ea.sum() - eb.sum()) / w.sum()
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, N_BOOT, 2000):
        idx = rng.integers(0, len(g), size=(min(2000, N_BOOT - start), len(g)))
        diffs.append(100 * (ea[idx].sum(1) - eb[idx].sum(1)) / w[idx].sum(1))
    lo, hi = np.percentile(np.concatenate(diffs), [2.5, 97.5])
    rec = dict(n=len(m), clusters=len(g), diff=point, lo=lo, hi=hi,
               a_better_clusters=int((ea / w < eb / w).sum()), b_better_clusters=int((ea / w > eb / w).sum()))
    if permutations:
        d, W = ea - eb, w.sum()
        t_obs = abs(d.sum() / W)
        k = 0
        for start in range(0, permutations, 10_000):
            signs = rng.choice((-1.0, 1.0), size=(min(10_000, permutations - start), len(d)))
            k += int((np.abs(signs @ d / W) >= t_obs - 1e-12).sum())
        rec["p_perm"] = (k + 1) / (permutations + 1)
    return rec


def paired_probe(rows_a, rows_b, seed, permutations=N_PERM):
    """Hallucinated words per non-speech clip, A - B. Clips of the same synthetic noise type (or the same MUSAN file)
    are near-duplicates, so the sign-flip permutation and the bootstrap work on those clusters, not on clips."""
    wa = {r["id"]: len(basic(r.get("hyp") or "").split()) for r in rows_a}
    wb = {r["id"]: len(basic(r.get("hyp") or "").split()) for r in rows_b}
    cl = {r["id"]: r.get("cluster") or r["id"] for r in rows_a}
    ids = sorted(set(wa) & set(wb))
    sums, counts = {}, {}
    for i in ids:
        sums[cl[i]] = sums.get(cl[i], 0.0) + wa[i] - wb[i]
        counts[cl[i]] = counts.get(cl[i], 0) + 1
    keys = sorted(sums)
    d, c = np.array([sums[k] for k in keys]), np.array([counts[k] for k in keys], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(10_000, len(d)))
    lo, hi = np.percentile(d[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])
    t_obs, k = abs(d.sum() / c.sum()), 0
    for start in range(0, permutations, 10_000):
        signs = rng.choice((-1.0, 1.0), size=(min(10_000, permutations - start), len(d)))
        k += int((np.abs(signs @ d / c.sum()) >= t_obs - 1e-12).sum())
    return dict(n=len(ids), clusters=len(keys), diff=d.sum() / c.sum(), lo=lo, hi=hi,
                a_better_clusters=int((d < 0).sum()), b_better_clusters=int((d > 0).sum()),
                p_perm=(k + 1) / (permutations + 1), unit="words/clip")


def _file(system, dataset, sfx, backend="transformers"):
    p = RAW_DIR / f"{system}__{dataset}__{backend}{sfx}.jsonl"
    return read_jsonl(p) if p.exists() else None


def comparisons(tag=""):
    sfx = f"__{tag}" if tag else ""
    prim = []
    sens = []
    for a, b, ds, q in PRIMARY:
        dataset, style, subset = split_label(ds)
        ra, rb = _file(a, dataset, sfx), _file(b, dataset, sfx)
        if ra is None or rb is None:
            prim.append(dict(A=a, B=b, dataset=ds, question=q, status="missing"))
            continue
        if dataset in PROBE_SETS:
            prim.append(dict(A=a, B=b, dataset=ds, question=q, status="ok", **paired_probe(ra, rb, _seed(a, b, ds))))
            sens.append(dict(A=a, B=b, dataset=ds, robust_sign=True))
            continue
        ra, rb = subset_rows(ra, subset), subset_rows(rb, subset)
        prim.append(dict(A=a, B=b, dataset=ds, question=q, status="ok",
                         **paired(ra, rb, "lenient", style, _seed(a, b, ds), permutations=N_PERM)))
        # sensitivity: does the sign survive every scoring?
        row = dict(A=a, B=b, dataset=ds)
        for scoring in SCORINGS:
            r = paired(ra, rb, scoring, style, _seed(a, b, ds, scoring))
            row[scoring] = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
        r = paired(ra, rb, "lenient", style, _seed(a, b, ds, "norun"), exclude_runaway=True)
        row["lenient, no runaway in either"] = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
        r = paired(ra, rb, "lenient", style, _seed(a, b, ds, "cap"), capped=True)
        row["capped per-clip mean"] = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
        na, nb = subset_rows(ra, "nonum"), subset_rows(rb, "nonum")
        if na and nb:   # clips whose reference has no digits: number conventions cannot matter
            r = paired(na, nb, "lenient", style, _seed(a, b, ds, "nonum"))
            row["lenient, no-digit clips"] = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
        signs = [np.sign(float(v.split()[0])) for k, v in row.items()
                 if k not in ("A", "B", "dataset") and isinstance(v, str)]
        row["robust_sign"] = len(set(signs)) == 1 and signs[0] != 0
        sens.append(row)
    prim = pd.DataFrame(prim)
    sens = pd.DataFrame(sens)
    if "p_perm" in prim and not sens.empty:
        # Holm over the full pre-registered family: a missing row counts as p = 1, never shrinks the family
        prim["p_holm"] = holm(prim.p_perm.fillna(1.0).to_numpy())
        prim.loc[prim.status != "ok", "p_holm"] = np.nan
        robust = {(r.A, r.B, r.dataset): r.robust_sign for r in sens.itertuples()}

        def verdict(r):
            if r.status != "ok":
                return ""
            if r.p_holm < 0.05 and robust.get((r.A, r.B, r.dataset), False):
                return "A better" if r["diff"] < 0 else "B better"
            return "no clear difference"
        prim["verdict"] = prim.apply(verdict, axis=1)
        # pre-registered: row 7 (NB-Whisper vs OpenAI Whisper on FLEURS) is the positive control. If it does not come
        # out "A better", the pipeline is suspect and every other primary verdict is suspended.
        ctrl = prim[(prim.A == "nb-whisper-large-beam5") & (prim.B == "whisper-large-v3-beam5")
                    & (prim.dataset == "fleurs_nb")]
        if not ctrl.empty and ctrl.iloc[0].verdict != "A better":
            others = ~prim.index.isin(ctrl.index) & (prim.status == "ok")
            prim.loc[others, "verdict"] = "suspended (positive control failed)"
    expl = []
    for a, b in EXPLORATORY:
        for dataset in ASR_SETS:
            ra, rb = _file(a, dataset, sfx), _file(b, dataset, sfx)
            if ra is None or rb is None:
                continue
            for style in styles_for(ra):
                for scoring in SCORINGS:
                    expl.append(dict(A=a, B=b, dataset=label(dataset, style), scoring=scoring,
                                     **paired(ra, rb, scoring, style, _seed(a, b, dataset, style, scoring),
                                              permutations=10_000)))
    expl = pd.DataFrame(expl)
    parity = []
    for pb in sorted(RAW_DIR.glob(f"*{sfx}.jsonl")):
        system, dataset, backend, t = parse_name(pb)
        if t != tag or backend == "transformers" or "kw" in backend or dataset not in ASR_SETS:
            continue
        ra = _file(system, dataset, sfx)
        if ra is None:
            continue
        rb = read_jsonl(pb)
        ids = {r["id"] for r in ra} & {r["id"] for r in rb}
        hb = {r["id"]: r.get("hyp") for r in rb}
        same = np.mean([r.get("hyp") == hb[r["id"]] for r in ra if r["id"] in ids]) if ids else np.nan
        rec = paired([r for r in ra if r["id"] in ids], [r for r in rb if r["id"] in ids], "lenient", None,
                     _seed(system, dataset, backend))
        parity.append(dict(system=system, dataset=dataset, engine_b=backend, n=rec["n"],
                           identical_pct=100 * same, diff_b_minus_a=-rec["diff"], lo=-rec["hi"], hi=-rec["lo"]))
    return prim, expl, pd.DataFrame(parity), sens


def comparisons_md(prim, expl, parity, sens=None):
    lines = ["# Comparisons", "",
             "## Primary (pre-registered, lenient scoring)", "",
             "diff = WER(A) − WER(B) in percentage points (negative = A better), paired over the same utterances "
             "and divided by the same reference word counts (noise_probe row: hallucinated words per clip). 95% CI: "
             "paired cluster bootstrap (10 000). "
             "p_perm: paired cluster sign-flip permutation test (100 000), p = (k+1)/(N+1). p_holm: Holm over this "
             "table only. clusters A/B better: speakers (FLEURS: sentences; probe: clips) where A resp. B is better. "
             "verdict (pre-registered rule): a winner only if p_holm < 0.05 and the sign holds under every sensitivity "
             "scoring below; otherwise 'no clear difference'. If the FLEURS positive control (NB-Whisper vs OpenAI "
             "Whisper) is not 'A better', all other verdicts are suspended. NB Samtale rows cluster by connected "
             "speaker/recording groups.", ""]
    if not prim.empty and "diff" in prim:
        t = prim.copy()
        t["diff (95% CI)"] = t.apply(lambda r: f"{r['diff']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]" if r.status == "ok" else "", axis=1)
        t["clusters A/B better"] = t.apply(lambda r: f"{int(r.a_better_clusters)}/{int(r.b_better_clusters)} of {int(r.clusters)}"
                                           if r.status == "ok" else "", axis=1)
        cols = ["A", "B", "dataset", "n", "diff (95% CI)", "clusters A/B better", "p_perm", "p_holm", "verdict",
                "question", "status"]
        lines += [t[[c for c in cols if c in t]].round({"p_perm": 5, "p_holm": 5}).to_markdown(index=False), ""]
    elif not prim.empty:
        lines += [prim.to_markdown(index=False), ""]
    if sens is not None and not sens.empty:
        lines += ["## Sensitivity of the primary comparisons (diff in pp, 95% CI)", "",
                  "Does each primary result keep its sign under every scoring? strict = basic normaliser, primary "
                  "reference; lenient = headline; dedup = lenient with repetitions collapsed on both sides; no runaway = "
                  "utterances where either system ran away removed; capped = mean per-clip WER capped at 100 %; "
                  "no-digit clips = only clips whose reference has no digits.", "",
                  sens.to_markdown(index=False), ""]
    if not expl.empty:
        t = expl.copy()
        t["diff (95% CI)"] = t.apply(lambda r: f"{r['diff']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
        lines += ["## Exploratory (not corrected for multiple testing; descriptive)", "",
                  t[["A", "B", "dataset", "scoring", "n", "clusters", "diff (95% CI)", "p_perm"]]
                  .round({"p_perm": 4}).to_markdown(index=False), ""]
    if not parity.empty:
        t = parity.copy()
        t["WER B − A (95% CI)"] = t.apply(lambda r: f"{r.diff_b_minus_a:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
        lines += ["## Engine / batching parity (same model; A = transformers batch 1)", "",
                  t[["system", "dataset", "engine_b", "n", "identical_pct", "WER B − A (95% CI)"]]
                  .round(1).to_markdown(index=False), ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- markdown report

def _pivot(df, value, lo=None, hi=None, fmt="{:.2f}"):
    if lo:
        cell = df.apply(lambda r: f"{fmt.format(r[value])} [{r[lo]:.1f}–{r[hi]:.1f}]" if pd.notna(r[value]) else "", axis=1)
    else:
        cell = df[value].map(lambda v: fmt.format(v) if pd.notna(v) else "")
    return df.assign(cell=cell).pivot_table(index="system", columns="dataset", values="cell", aggfunc="first")


def to_markdown(df, provenance, rob, kw, chan=None, cont=None):
    shas = sorted({s for s, _ in provenance if s})
    dirty = any(d for _, d in provenance)
    out = ["# Results", ""]
    if len(shas) > 1 or dirty:
        out += [f"> **Provenance warning:** results come from {len(shas)} code version(s) {shas}"
                + (" and some from uncommitted code" if dirty else "") + ". See each .meta.json.", ""]
    out += ["Main sets: FLEURS (public read sentences, few readers) and NB Samtale (spontaneous; Bokmål and Nynorsk; "
            "**NB-anchored**: its test speakers and recordings also occur in its train split and its references were "
            "corrected from NB ASR drafts). NPSC is in-domain and plausibly seen in training by both NB families; NST "
            "anchors NB's own reported numbers. `!nooverlap` = NB Samtale without overlapping speech. Each system is "
            "shown against its own transcription style (orthographic, or `@verbatim` for verbatim systems). Lenient "
            "scoring is the headline; strict and dedup below. 95% CIs: cluster bootstrap.", ""]
    main_sets = HEADLINE_SETS + INDOMAIN_SETS + ANCHOR_SETS
    asr = df[(df.backend == "transformers") & df.base_dataset.isin(main_sets) & df.wer_lenient.notna()
             & df.matched_style.fillna(True).astype(bool)]
    if not asr.empty:
        out += ["## WER %, lenient (95% CI), batch 1, transformers", "",
                _pivot(asr, "wer_lenient", "wer_lenient_lo", "wer_lenient_hi").to_markdown(), ""]
        out += ["## WER %, strict (95% CI)", "", _pivot(asr, "wer_strict", "wer_strict_lo", "wer_strict_hi").to_markdown(), ""]
        out += ["## WER %, dedup (lenient with repetitions collapsed on both sides)", "",
                _pivot(asr, "wer_dedup", "wer_dedup_lo", "wer_dedup_hi").to_markdown(), ""]
        out += ["## Spelling-variant rewrites by the lenient scorer (per 100 reference words)", "",
                "How often an output word was accepted as an Ordbank-listed variant of the aligned reference word. "
                "Large differences between systems mean the lenient scorer matters for that system.", "",
                _pivot(asr, "variant_rewrites_per_100").to_markdown(), ""]
        out += ["## CER %, lenient", "", _pivot(asr, "cer_lenient").to_markdown(), ""]
        cols = ["system", "dataset", "n", "clusters", "sub", "dele", "ins", "empty", "truncated", "runaway",
                "wer_lenient", "wer_capped_mean", "wer_lenient_ex_own_runaway"]
        out += ["## Error breakdown (lenient, % of reference words) and failure counts", "",
                "wer_lenient_ex_own_runaway drops each system's own runaway utterances, so it is not paired across systems.", "",
                asr[cols].round(2).to_markdown(index=False), ""]
        fl = asr[asr.dataset == "fleurs_nb"]
        if not fl.empty:
            out += ["## Per-utterance latency on FLEURS (transformers, batch 1)", "",
                    "Includes CPU feature extraction and GPU decoding; excludes reading the file. Whisper always "
                    "processes a padded 30 s window; Nordlyd scales with clip length.", "",
                    fl[["system", "lat_med_ms", "lat_p90_ms", "rtf_med", "load_s", "vram_torch_mb", "vram_nvml_mb"]]
                    .round(3).to_markdown(index=False), ""]
        det = asr.dropna(subset=["detected_languages"])
        if not det.empty:
            out += ["## Base Qwen3-ASR (sanity check): detected language (top 3)", "",
                    det[["system", "dataset", "detected_languages"]].to_markdown(index=False), ""]
    other = df[(df.backend != "transformers") & df.base_dataset.isin(main_sets) & ~df.backend.str.contains("kw")
               & (df.subset.fillna("all") == "all")]
    if not other.empty:
        out += ["## Other engines and batch sizes", "",
                "vLLM: whole set submitted at once (continuous batching, max_num_seqs=32); NVML = its reserved pool. "
                "Batched transformers/CTranslate2: static length-sorted batches. WER should match batch-1 transformers "
                "(see the parity table in comparisons.md).", "",
                other[["system", "dataset", "backend", "n", "wer_lenient", "rtfx", "amortized_ms", "vram_torch_mb",
                       "vram_nvml_mb"]].round(2).to_markdown(index=False), ""]
    if not rob.empty:
        rob = rob.assign(cond=rob.apply(lambda r: "clean" if r.noise == "clean" else f"{r.noise} {int(r.snr_db)} dB", axis=1))
        order = (["clean"] if (rob.noise == "clean").any() else []) + [
            f"{n} {snr} dB" for n in ("music", "noise", "babble") for snr in (20, 10, 5, 0)
            if f"{n} {snr} dB" in set(rob.cond)]
        piv = rob.pivot_table(index="system", columns="cond", values="wer", aggfunc="first").round(1)[order]
        out += ["## Robustness: lenient WER % on 120 FLEURS sentences with music / noise / English babble", "",
                piv.to_markdown(), ""]
    if chan is not None and not chan.empty:
        order = ["clean", "telephone", "opus12k", "mp3_16k", "reverb"]
        for cset, g in chan.groupby("set"):
            piv = g.pivot_table(index="system", columns="condition", values="wer", aggfunc="first").round(1)
            out += [f"## Channel degradation on {cset} (lenient WER %)", "",
                    "telephone = 300-3400 Hz + 8 kHz G.711 mu-law; opus12k / mp3_16k = 12 / 16 kbit/s codecs; "
                    "reverb = synthetic room, RT60 0.6 s. CIs in channel.csv.", "",
                    piv[[c for c in order if c in piv.columns]].to_markdown(), ""]
    if cont is not None and not cont.empty:
        out += ["## Continuation test: does the decoder write text the audio does not contain?", "",
                "Clips cut at 50-70 % of their length, scored against the full reference: reference words beyond the "
                "cut (+2 words slack) that the output still contains. FLEURS sentences are public (FLoRes) text; NB "
                "Samtale is the control. Near zero = the system transcribes what it hears.", "",
                cont.round(2).to_markdown(index=False), ""]
    pad = df[(df.base_dataset == "fleurs_padded") & (df.backend.isin(["transformers", "ct2"]))]
    if not pad.empty:
        out += ["## Long silences around speech (fleurs_padded): insertions = hallucinated words", "",
                pad[["system", "backend", "n", "wer_lenient", "ins", "runaway"]].round(2).to_markdown(index=False), ""]
    if not kw.empty:
        out += ["## Keyword prompting (NPSC Bokmål: speaker names; NB Samtale Bokmål: capitalised words per recording)", "",
                "Each utterance gets 8 entries: the names it contains plus fillers from the same meeting/recording; "
                "distractor = as many entries from elsewhere. target_word_error: % of the utterance's name words "
                "(those in its list) not recognised exactly; 95% CI over speakers. Nordlyd: keywords as system text; "
                "Whisper: as its previous-text prompt.", "",
                kw.round(2).to_markdown(index=False), ""]
    tr = df[df.base_dataset.isin(TRANSLATION_SETS)]
    if not tr.empty:
        out += ["## Speech translation, Norwegian audio -> English text (FLEURS)", "",
                tr[["system", "backend", "n", "chrf", "chrf_lo", "chrf_hi", "bleu", "pct_english", "empty", "truncated"]]
                .round(1).to_markdown(index=False),
                "", "chrF++ and BLEU (sacrebleu, single reference). pct_english: share of outputs that are English "
                "(stop-word heuristic), separating 'did not translate' from 'translated badly'. Prompting per family: "
                "Nordlyd target_lang eng; NB-Whisper task=transcribe, language=en (its card); OpenAI task=translate.", ""]
    pr = df[df.base_dataset.isin(PROBE_SETS)]
    if not pr.empty:
        out += ["## Hallucination on non-speech (noise probe)", "",
                pr[["system", "backend", "n", "clips_with_output_pct", "words_per_min", "max_words", "by_kind",
                    "worst_output"]].round(1).to_markdown(index=False),
                "", "Any output is hallucinated. Plain systems decode every clip; `-prod` (faster-whisper defaults) and "
                "`-vad` (Silero VAD) systems filter non-speech first, as deployments do.", ""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--include-tags", action="store_true", help="include tagged runs (e.g. smoke)")
    p.add_argument("--comparisons-tag", default="", help="compare runs with this tag (e.g. smoke)")
    p.add_argument("--strict-provenance", action="store_true", help="fail on mixed or uncommitted code versions")
    a = p.parse_args()
    df, provenance = summarise(a.include_tags)
    if df.empty:
        raise SystemExit(f"no results in {RAW_DIR}")
    shas = {s for s, _ in provenance if s}
    if a.strict_provenance and (len(shas) > 1 or any(d for _, d in provenance)):
        raise SystemExit(f"mixed or uncommitted code versions in results: {shas}")
    suffix = "_with_tags" if a.include_tags else ""
    rob, kw = robustness(a.include_tags), keyword_table(a.include_tags)
    chan, cont = condition_table("channel", "condition", a.include_tags), continuation_table(a.include_tags)
    df.to_csv(RESULTS_DIR / f"summary{suffix}.csv", index=False)
    for name, t in (("robustness", rob), ("keywords", kw), ("channel", chan), ("continuation", cont)):
        t.to_csv(RESULTS_DIR / f"{name}{suffix}.csv", index=False)
    from bench.common import DATA_DIR
    for f in ("FINGERPRINT.json", "REVISIONS.json"):   # which data the results were computed on
        if (DATA_DIR / f).exists():
            shutil.copy(DATA_DIR / f, RESULTS_DIR / f"data_{f.lower()}")
    md = to_markdown(df, provenance, rob, kw, chan, cont)
    (RESULTS_DIR / f"summary{suffix}.md").write_text(md)
    prim, expl, parity, sens = comparisons(tag=a.comparisons_tag)
    for name, t in (("comparisons_primary", prim), ("comparisons_exploratory", expl), ("parity", parity)):
        t.to_csv(RESULTS_DIR / f"{name}{suffix}.csv", index=False)
    sens.to_csv(RESULTS_DIR / f"comparisons_sensitivity{suffix}.csv", index=False)
    cmp_md = comparisons_md(prim, expl, parity, sens)
    (RESULTS_DIR / f"comparisons{suffix}.md").write_text(cmp_md)
    print(md)
    print(cmp_md)


if __name__ == "__main__":
    main()
