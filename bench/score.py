"""Score every results/raw/*.jsonl -> results/summary.{md,csv}, comparisons.{md,csv}, robustness.csv, keywords.csv.

  uv run python -m bench.score                      # everything
  uv run python -m bench.score --include-tags       # also tagged runs (e.g. smoke) -> *_with_tags.*
  uv run python -m bench.score --strict-provenance  # refuse results from mixed or uncommitted code

ASR scoring (corpus-level: total edits / total reference words):
  strict   basic normaliser, primary reference only
  lenient  lenient normaliser + Norsk Ordbank variant matching within the test set's written standard
           (bench/normalize.pair) + the best of the alternative references of the same style (NPSC: verbatim
           `sentence_text` and normalised `normsentence_text`). The edit count comes from the best-matching
           reference; the word count (denominator) always from the primary one, so every system is divided by the
           same number.
Reference style: NB Samtale has an orthographic (written-standard) and a verbatim reference for the same audio.
Each file is scored against both ("samtale_nb" and "samtale_nb@verbatim"); a system is compared on the style it
aims for (reading-optimised/default -> orthographic; verbatim systems -> verbatim).
CIs: cluster bootstrap (resampling whole speakers; FLEURS: whole sentences), 10 000 resamples.
Significance: PRIMARY comparisons (pre-registered below, lenient scoring) use a paired cluster sign-flip
permutation test (100 000 permutations, p = (k+1)/(N+1)) with Holm correction over the primary family only.
Everything else in comparisons.md is exploratory: unadjusted p, read as descriptive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from bench.common import ASR_SETS, PROBE_SETS, RAW_DIR, RESULTS_DIR, SYSTEMS, TRANSLATION_SETS, read_jsonl
from bench.normalize import basic, lenient, pair

N_BOOT = 10_000
N_PERM = 100_000
SCORINGS = ("strict", "lenient")

# Pre-registered primary comparisons (lenient scoring). Holm correction applies to exactly these.
PRIMARY = [
    ("nordlyd-1.7b-ro", "nb-whisper-large", "fleurs_nb", "Nordlyd 1.7B vs NB-Whisper large: read speech"),
    ("nordlyd-1.7b-ro", "nb-whisper-large", "samtale_nb", "… spontaneous Bokmål"),
    ("nordlyd-1.7b-ro", "nb-whisper-large", "samtale_nn", "… spontaneous Nynorsk"),
    ("nordlyd-1.7b-vb", "nb-whisper-large-verbatim", "samtale_nb@verbatim", "verbatim vs verbatim, spontaneous"),
    ("nordlyd-1.7b-ro", "nb-whisper-large-beam5", "samtale_nb", "Nordlyd greedy vs NB-Whisper at beam 5"),
    ("nordlyd-0.6b-ro", "nb-whisper-medium", "fleurs_nb", "size-matched (~0.78B vs ~0.76B): read"),
    ("nordlyd-0.6b-ro", "nb-whisper-medium", "samtale_nb", "size-matched: spontaneous"),
    ("nb-whisper-large", "whisper-large-v3", "fleurs_nb", "NB's data vs OpenAI's, same architecture: read"),
    ("nb-whisper-large", "whisper-large-v3", "samtale_nb", "… spontaneous"),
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


def _norm_pair(ref, hyp, scoring, lang):
    if scoring == "strict":
        return basic(ref), basic(hyp)
    return pair(ref, hyp, lang)


def references(row, style=None):
    """(primary, alternatives) for a reference style; style None = the row's default reference."""
    if style:
        return (row.get("ref_styles") or {}).get(style), []
    return row["ref"], list(row.get("refs_alt") or [])


def utt_stats(rows, scoring="lenient", style=None) -> pd.DataFrame:
    out = []
    for r in rows:
        primary, alts = references(r, style)
        if not primary:
            continue
        candidates = [primary] + (alts if scoring == "lenient" else [])
        lang = r.get("lang")
        best, n_words, n_chars = None, None, None
        for k, ref in enumerate(candidates):
            nref, nhyp = _norm_pair(ref, r.get("hyp") or "", scoring, lang)
            e = _edits(nref, nhyp)
            if e is None:
                continue
            if k == 0:
                n_words, n_chars = len(nref.split()), len(nref)
            if best is None or sum(e[:3]) < sum(best[:3]):
                best = e
        if best is None or not n_words:
            continue
        S, D, I, ce = best
        hyp_words = len(_norm_pair("x", r.get("hyp") or "", scoring, lang)[1].split())
        out.append(dict(id=r["id"], cluster=r.get("cluster") or r["id"], ref_words=n_words, hyp_words=hyp_words,
                        S=S, D=D, I=I, char_edits=ce, ref_chars=n_chars, is_empty=not (r.get("hyp") or "").strip(),
                        truncated=bool(r.get("truncated")), latency_s=r.get("latency_s"),
                        amortized_latency_s=r.get("amortized_latency_s"), duration=r["duration"],
                        meta=r.get("meta") or {}))
    df = pd.DataFrame(out)
    if not df.empty:
        df["edits"] = df.S + df.D + df.I
        df["runaway"] = df.truncated | (df.hyp_words > 2 * df.ref_words + 5)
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

def asr_rows(rows, system, dataset):
    recs = []
    has_styles = any(r.get("ref_styles") for r in rows[:5])
    for style in styles_for(rows):
        rec = dict(dataset=label(dataset, style), ref_style=style or "default",
                   matched_style=(style == system_style(system)) if has_styles else True)
        for scoring in SCORINGS:
            df = utt_stats(rows, scoring, style)
            if df.empty:
                break
            lo, hi = cluster_boot_ci(df, _seed(system, dataset, style, scoring))
            rec.update({f"wer_{scoring}": 100 * corpus_wer(df), f"wer_{scoring}_lo": 100 * lo,
                        f"wer_{scoring}_hi": 100 * hi, f"cer_{scoring}": 100 * df.char_edits.sum() / df.ref_chars.sum()})
            if scoring == "lenient":
                tot = df.ref_words.sum()
                keep = df[~df.runaway]
                lat, amort = df.latency_s.dropna(), df.amortized_latency_s.dropna()
                rec.update(n=len(df), clusters=df.cluster.nunique(),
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
        df = utt_stats(rows, "lenient")
        if df.empty:
            continue
        df["noise"] = df.meta.map(lambda m: m.get("noise"))
        df["snr_db"] = df.meta.map(lambda m: m.get("snr_db"))
        clean_ids = {r["meta"].get("clean_id") for r in rows}
        clean_path = RAW_DIR / f"{system}__fleurs_nb__transformers{'__' + tag if tag else ''}.jsonl"
        if clean_path.exists():
            clean = utt_stats([r for r in read_jsonl(clean_path) if r["id"] in clean_ids], "lenient")
            if not clean.empty:
                recs.append(dict(system=system, noise="clean", snr_db=None, wer=100 * corpus_wer(clean), n=len(clean)))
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


def keyword_table(include_tags=False):
    """NPSC keyword prompting: WER and name-word accuracy, no prompt vs the meeting's names vs a distractor list."""
    recs = []
    for path in sorted(RAW_DIR.glob("*__npsc_nb__transformers*.jsonl")):
        system, dataset, backend, tag = parse_name(path)
        if (tag and not include_tags) or backend not in ("transformers", "transformers_kw", "transformers_kwdistractor"):
            continue
        if not (RAW_DIR / f"{system}__npsc_nb__transformers_kw{'__' + tag if tag else ''}.jsonl").exists():
            continue  # only systems that have a keyword run get a row (with their no-prompt baseline)
        rows = read_jsonl(path)
        tot = cor = 0
        for r in rows:
            names = set(lenient(r.get("keywords") or "").split())
            ref, hyp = pair(r["ref"], r.get("hyp") or "", "nob")
            rw, ok = _ref_token_correct(ref, hyp)
            for w, k in zip(rw, ok):
                if w in names:
                    tot += 1
                    cor += k
        df = utt_stats(rows, "lenient")
        recs.append(dict(system=system, condition={"transformers": "no prompt", "transformers_kw": "meeting names",
                                                   "transformers_kwdistractor": "distractor names"}[backend],
                         wer=100 * corpus_wer(df), name_words=tot, name_word_error=100 * (1 - cor / tot) if tot else None))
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


def paired(rows_a, rows_b, scoring, style, seed, permutations=0):
    """Paired cluster statistics on WER(A) - WER(B) over the utterances both have, both divided by the same
    primary-reference word counts. Bootstrap CI; optional sign-flip permutation p-value."""
    da, db = utt_stats(rows_a, scoring, style), utt_stats(rows_b, scoring, style)
    m = da.merge(db, on=["id", "cluster"], suffixes=("_a", "_b"))
    if len(m) != len(da) or len(m) != len(db):
        print(f"  warning: unequal n ({len(da)} vs {len(db)}); using the {len(m)} shared utterances", file=sys.stderr)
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


def _file(system, dataset, sfx, backend="transformers"):
    p = RAW_DIR / f"{system}__{dataset}__{backend}{sfx}.jsonl"
    return read_jsonl(p) if p.exists() else None


def comparisons(tag=""):
    sfx = f"__{tag}" if tag else ""
    prim = []
    for a, b, ds, q in PRIMARY:
        dataset, _, style = ds.partition("@")
        ra, rb = _file(a, dataset, sfx), _file(b, dataset, sfx)
        if ra is None or rb is None:
            prim.append(dict(A=a, B=b, dataset=ds, question=q, status="missing"))
            continue
        prim.append(dict(A=a, B=b, dataset=ds, question=q, status="ok",
                         **paired(ra, rb, "lenient", style or None, _seed(a, b, ds), permutations=N_PERM)))
    prim = pd.DataFrame(prim)
    if "p_perm" in prim:
        ok = prim.p_perm.notna()
        prim.loc[ok, "p_holm"] = holm(prim.loc[ok, "p_perm"].to_numpy())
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
    return prim, expl, pd.DataFrame(parity)


def comparisons_md(prim, expl, parity):
    lines = ["# Comparisons", "",
             "## Primary (pre-registered, lenient scoring)", "",
             "diff = WER(A) − WER(B) in percentage points (negative = A better), paired over the same utterances "
             "and divided by the same reference word counts. 95% CI: paired cluster bootstrap (10 000). "
             "p_perm: paired cluster sign-flip permutation test (100 000), p = (k+1)/(N+1). p_holm: Holm over this "
             "table only. clusters A/B better: speakers (FLEURS: sentences) where A resp. B has the lower WER.", ""]
    if not prim.empty and "diff" in prim:
        t = prim.copy()
        t["diff (95% CI)"] = t.apply(lambda r: f"{r['diff']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]" if r.status == "ok" else "", axis=1)
        t["clusters A/B better"] = t.apply(lambda r: f"{int(r.a_better_clusters)}/{int(r.b_better_clusters)} of {int(r.clusters)}"
                                           if r.status == "ok" else "", axis=1)
        cols = ["A", "B", "dataset", "n", "diff (95% CI)", "clusters A/B better", "p_perm", "p_holm", "question", "status"]
        lines += [t[[c for c in cols if c in t]].round({"p_perm": 5, "p_holm": 5}).to_markdown(index=False), ""]
    elif not prim.empty:
        lines += [prim.to_markdown(index=False), ""]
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


def to_markdown(df, provenance, rob, kw):
    shas = sorted({s for s, _ in provenance if s})
    dirty = any(d for _, d in provenance)
    out = ["# Results", ""]
    if len(shas) > 1 or dirty:
        out += [f"> **Provenance warning:** results come from {len(shas)} code version(s) {shas}"
                + (" and some from uncommitted code" if dirty else "") + ". See each .meta.json.", ""]
    out += ["Headline sets: FLEURS (read) and NB Samtale (spontaneous; Bokmål and Nynorsk). NPSC is in-domain and "
            "plausibly seen in training by both NB families; NST anchors NB's own reported numbers. "
            "`@verbatim` = scored against NB Samtale's verbatim reference (for verbatim systems). "
            "Lenient scoring is the headline (see score.py); strict below. 95% CIs: cluster bootstrap.", ""]
    asr = df[(df.backend == "transformers") & df.base_dataset.isin(ASR_SETS) & df.wer_lenient.notna()]
    if not asr.empty:
        out += ["## WER %, lenient (95% CI), batch 1, transformers", "",
                _pivot(asr, "wer_lenient", "wer_lenient_lo", "wer_lenient_hi").to_markdown(), ""]
        out += ["## WER %, strict (95% CI)", "", _pivot(asr, "wer_strict", "wer_strict_lo", "wer_strict_hi").to_markdown(), ""]
        out += ["## CER %, lenient", "", _pivot(asr, "cer_lenient").to_markdown(), ""]
        cols = ["system", "dataset", "n", "clusters", "sub", "dele", "ins", "empty", "truncated", "runaway",
                "wer_lenient", "wer_lenient_ex_own_runaway"]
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
    other = df[(df.backend != "transformers") & df.base_dataset.isin(ASR_SETS) & ~df.backend.str.contains("kw")]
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
    pad = df[(df.base_dataset == "fleurs_padded") & (df.backend.isin(["transformers", "ct2"]))]
    if not pad.empty:
        out += ["## Long silences around speech (fleurs_padded): insertions = hallucinated words", "",
                pad[["system", "backend", "n", "wer_lenient", "ins", "runaway"]].round(2).to_markdown(index=False), ""]
    if not kw.empty:
        out += ["## Keyword prompting on NPSC Bokmål (names of the meeting's speakers)", "",
                "name_word_error: % of reference words that belong to the meeting's speaker names and are not "
                "recognised exactly. Distractor = equally many names from another meeting.", "",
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
    df.to_csv(RESULTS_DIR / f"summary{suffix}.csv", index=False)
    rob.to_csv(RESULTS_DIR / f"robustness{suffix}.csv", index=False)
    kw.to_csv(RESULTS_DIR / f"keywords{suffix}.csv", index=False)
    md = to_markdown(df, provenance, rob, kw)
    (RESULTS_DIR / f"summary{suffix}.md").write_text(md)
    prim, expl, parity = comparisons(tag=a.comparisons_tag)
    for name, t in (("comparisons_primary", prim), ("comparisons_exploratory", expl), ("parity", parity)):
        t.to_csv(RESULTS_DIR / f"{name}{suffix}.csv", index=False)
    cmp_md = comparisons_md(prim, expl, parity)
    (RESULTS_DIR / f"comparisons{suffix}.md").write_text(cmp_md)
    print(md)
    print(cmp_md)


if __name__ == "__main__":
    main()
