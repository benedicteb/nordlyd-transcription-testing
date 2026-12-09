"""Score every results/raw/*.jsonl -> results/summary.{csv,md} and results/comparisons.md.

  uv run python -m bench.score                    # summary + comparisons
  uv run python -m bench.score --include-tags     # also tagged runs (e.g. smoke) -> summary_with_tags.*

ASR sets are scored three ways (all corpus-level: total edits / total reference words):
  strict   basic normaliser, the primary reference only
  multi    basic normaliser, best of the reference and its alternatives per utterance (NPSC: verbatim
           `sentence_text` and normalised `normsentence_text`; FLEURS has one reference so multi == strict)
  lenient  lenient normaliser (fillers, hyphens, abbreviations, allowed spelling variants) + multi-reference
95% CIs are cluster bootstraps: whole clusters are resampled (NPSC: speakers; FLEURS: sentences, each read by
1-3 speakers), so CIs reflect that utterances from one speaker/sentence are not independent.
Comparisons (COMPARISONS below) use a paired cluster bootstrap; p-values are Holm-adjusted across the set.
Translation (fleurs_nb2en): sacrebleu chrF++ and BLEU. Noise probe: hallucinated words per clip.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from bench.common import ASR_SETS, PROBE_SETS, RAW_DIR, RESULTS_DIR, SYSTEMS, TRANSLATION_SETS, read_jsonl
from bench.normalize import basic, lenient

N_BOOT = 1000
SCORINGS = {"strict": (basic, False), "multi": (basic, True), "lenient": (lenient, True)}

# (A, B, question). Paired on identical utterances; diff = WER(A) - WER(B), negative = A better.
COMPARISONS = [
    ("nordlyd-1.7b-ro", "nb-whisper-large", "Nordlyd 1.7B vs NB's previous best (reading style)"),
    ("nordlyd-1.7b-vb", "nb-whisper-large-verbatim", "same, verbatim style"),
    ("nordlyd-0.6b-ro", "nb-whisper-medium", "size-matched: ~0.78B vs ~0.76B"),
    ("nordlyd-0.6b-ro", "nb-whisper-large-distil-turbo-beta", "size-matched: NB's fast Whisper"),
    ("nordlyd-0.6b-ro", "whisper-large-v3-turbo", "size-matched: OpenAI's fast Whisper"),
    ("nordlyd-1.7b-ro", "nordlyd-0.6b-ro", "does 1.7B pay off over 0.6B?"),
    ("nordlyd-1.7b-ro", "qwen3-asr-1.7b", "Nordlyd vs its own base model: NB's data and recipe"),
    ("nordlyd-0.6b-ro", "qwen3-asr-0.6b", "same at 0.6B"),
    ("nb-whisper-large", "whisper-large-v3", "Whisper: NB's data vs OpenAI's (same architecture)"),
    ("nordlyd-1.7b-ro", "whisper-large-v3", "Nordlyd vs generic large Whisper"),
    ("nb-whisper-large-beam5", "nb-whisper-large", "does beam 5 help NB-Whisper?"),
    ("nordlyd-1.7b-ro-beam5", "nordlyd-1.7b-ro", "does beam 5 help Nordlyd?"),
    ("nordlyd-1.7b-ro", "nb-whisper-large-beam5", "Nordlyd greedy vs NB-Whisper at its recommended beam 5"),
    ("nordlyd-1.7b-vb", "nordlyd-1.7b-ro", "verbatim vs reading-optimised (Nordlyd)"),
]
# Engine/batching parity is computed automatically for every system that has batch-1 transformers outputs and
# outputs from another engine or batch size on the same set (see comparisons_md).


# ---------------------------------------------------------------- per-utterance statistics

def _edits(ref: str, hyp: str):
    rw = ref.split()
    if not hyp:
        return 0, len(rw), 0, len(ref)
    w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
    return w.substitutions, w.deletions, w.insertions, c.substitutions + c.deletions + c.insertions


def utt_stats(rows, norm=basic, multi=False) -> pd.DataFrame:
    """One row per utterance with edit counts against the best-matching reference."""
    out = []
    for r in rows:
        hyp = norm(r.get("hyp") or "")
        refs = [r["ref"]] + (list(r.get("refs_alt") or []) if multi else [])
        best = None
        for ref in refs:
            ref = norm(ref)
            if not ref.split():
                continue
            S, D, I, ce = _edits(ref, hyp)
            cand = (S + D + I, len(ref.split()), S, D, I, ce, len(ref))
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            continue
        _, nw, S, D, I, ce, nc = best
        out.append(dict(id=r["id"], cluster=r.get("cluster") or r["id"], ref_words=nw, hyp_words=len(hyp.split()),
                        S=S, D=D, I=I, char_edits=ce, ref_chars=nc, is_empty=not hyp,
                        truncated=bool(r.get("truncated")), latency_s=r.get("latency_s"),
                        amortized_latency_s=r.get("amortized_latency_s"), duration=r["duration"]))
    df = pd.DataFrame(out)
    if not df.empty:
        df["edits"] = df.S + df.D + df.I
        # crude repetition/hallucination flag: hypothesis much longer than the reference
        df["runaway"] = df.truncated | (df.hyp_words > 2 * df.ref_words + 5)
    return df


def corpus_wer(df):
    return df.edits.sum() / df.ref_words.sum()


def cluster_boot_ci(df, rng, num="edits", den="ref_words"):
    g = df.groupby("cluster")[[num, den]].sum()
    a, b = g[num].to_numpy(), g[den].to_numpy()
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    vals = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1)
    return np.percentile(vals, [2.5, 97.5])


def parse_name(path: Path):
    parts = path.stem.split("__")
    return parts[0], parts[1], parts[2], (parts[3] if len(parts) > 3 else "")


def _meta(path):
    m = path.with_suffix(".meta.json")
    return json.loads(m.read_text()) if m.exists() else {}


# ---------------------------------------------------------------- summaries

def asr_row(rows, rng):
    rec = {}
    for name, (norm, multi) in SCORINGS.items():
        df = utt_stats(rows, norm, multi)
        if df.empty:
            return None
        lo, hi = cluster_boot_ci(df, rng)
        rec.update({f"wer_{name}": 100 * corpus_wer(df), f"wer_{name}_lo": 100 * lo, f"wer_{name}_hi": 100 * hi,
                    f"cer_{name}": 100 * df.char_edits.sum() / df.ref_chars.sum()})
        if name == "lenient":
            tot = df.ref_words.sum()
            keep = df[~df.runaway]
            lat, amort = df.latency_s.dropna(), df.amortized_latency_s.dropna()
            rec.update(n=len(df), clusters=df.cluster.nunique(),
                       sub=100 * df.S.sum() / tot, dele=100 * df.D.sum() / tot, ins=100 * df.I.sum() / tot,
                       empty=int(df.is_empty.sum()), truncated=int(df.truncated.sum()), runaway=int(df.runaway.sum()),
                       wer_lenient_ex_runaway=100 * corpus_wer(keep) if len(keep) else None,
                       lat_med_ms=1000 * lat.median() if len(lat) else None,
                       lat_p90_ms=1000 * lat.quantile(0.9) if len(lat) else None,
                       rtf_med=(lat / df.loc[lat.index, "duration"]).median() if len(lat) else None,
                       amortized_ms=1000 * amort.mean() if len(amort) else None)
    return rec


def translation_row(rows, rng):
    import sacrebleu

    hyps = [r.get("hyp") or "" for r in rows]
    refs = [r["ref"] for r in rows]
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    clusters = np.array([r.get("cluster") or r["id"] for r in rows])
    uniq = np.unique(clusters)
    members = {c: np.where(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(200):  # chrF is not additive over sentences: recompute on resampled clusters
        pick = np.concatenate([members[c] for c in rng.choice(uniq, size=len(uniq))])
        vals.append(sacrebleu.corpus_chrf([hyps[i] for i in pick], [[refs[i] for i in pick]], word_order=2).score)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(n=len(rows), clusters=len(uniq), chrf=chrf, chrf_lo=lo, chrf_hi=hi, bleu=bleu,
                empty=sum(not h.strip() for h in hyps), truncated=sum(bool(r.get("truncated")) for r in rows))


def probe_row(rows, rng):
    words = np.array([len(basic(r.get("hyp") or "").split()) for r in rows])
    mins = sum(r["duration"] for r in rows) / 60
    kinds = {}
    for r, w in zip(rows, words):
        kinds.setdefault(r.get("meta", {}).get("kind", "?"), []).append(w > 0)
    return dict(n=len(rows), clips_with_output_pct=100 * (words > 0).mean(), words_per_min=words.sum() / mins,
                max_words=int(words.max()), truncated=sum(bool(r.get("truncated")) for r in rows),
                by_kind={k: round(100 * np.mean(v)) for k, v in kinds.items()})


def summarise(include_tags: bool) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    out = []
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        system, dataset, backend, tag = parse_name(path)
        if tag and not include_tags:
            continue
        rows = read_jsonl(path)
        if not rows:
            continue
        meta = _meta(path)
        if dataset in ASR_SETS:
            rec = asr_row(rows, rng)
        elif dataset in TRANSLATION_SETS:
            rec = translation_row(rows, rng)
        elif dataset in PROBE_SETS:
            rec = probe_row(rows, rng)
        else:
            continue
        if rec is None:
            continue
        spec = SYSTEMS.get(system, {})
        det = [r.get("detected_language") for r in rows if r.get("detected_language")]
        out.append(dict(system=system, dataset=dataset, backend=backend, tag=tag,
                        family=spec.get("family", spec.get("kind")),
                        **rec, rtfx=meta.get("rtfx"), load_s=meta.get("load_s"),
                        vram_torch_mb=meta.get("torch_peak_alloc_mb"), vram_nvml_mb=meta.get("nvml_peak_used_mb"),
                        detected_languages=(pd.Series(det).value_counts().head(3).to_dict() if det else None),
                        gpu=(meta.get("env") or {}).get("gpu")))
    return pd.DataFrame(out)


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


def paired(rows_a, rows_b, norm, multi, rng):
    """Paired cluster bootstrap of WER(A) - WER(B) on the utterances both have."""
    da, db = utt_stats(rows_a, norm, multi), utt_stats(rows_b, norm, multi)
    if len(da) != len(db):
        print(f"  warning: unequal n ({len(da)} vs {len(db)}); using the intersection")
    m = da.merge(db, on=["id", "cluster"], suffixes=("_a", "_b"))
    g = m.groupby("cluster")[["edits_a", "edits_b", "ref_words_a"]].sum()
    ea, eb, w = g.edits_a.to_numpy(), g.edits_b.to_numpy(), g.ref_words_a.to_numpy()
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    diff = 100 * (ea[idx].sum(1) - eb[idx].sum(1)) / w[idx].sum(1)
    point = 100 * (ea.sum() - eb.sum()) / w.sum()
    lo, hi = np.percentile(diff, [2.5, 97.5])
    # two-sided bootstrap p; floor at 1/N_BOOT so a "0" is read as "< 0.001", not as certainty
    p = max(1 / N_BOOT, min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
    return dict(n=len(m), clusters=len(g), diff=point, lo=lo, hi=hi, p=p)


def comparisons_md(tag=""):
    rng = np.random.default_rng(1)
    sfx = f"__{tag}" if tag else ""
    recs = []
    for a, b, q in COMPARISONS:
        for d in ASR_SETS:
            pa, pb = RAW_DIR / f"{a}__{d}__transformers{sfx}.jsonl", RAW_DIR / f"{b}__{d}__transformers{sfx}.jsonl"
            if not (pa.exists() and pb.exists()):
                continue
            ra, rb = read_jsonl(pa), read_jsonl(pb)
            for scoring in ("lenient", "strict"):
                norm, multi = SCORINGS[scoring]
                recs.append(dict(A=a, B=b, question=q, dataset=d, scoring=scoring, **paired(ra, rb, norm, multi, rng)))
    lines = ["# Comparisons", "",
             "Paired cluster bootstrap (resampling NPSC speakers / FLEURS sentences), "
             f"{N_BOOT} resamples. diff = WER(A) − WER(B) in percentage points; negative = A better. "
             "p = two-sided bootstrap p-value (floored at 0.001); p_holm = Holm-adjusted across every row of "
             "this table (both scorings).", ""]
    if recs:
        df = pd.DataFrame(recs)
        df["p_holm"] = holm(df.p.to_numpy())
        for scoring in ("lenient", "strict"):
            sub = df[df.scoring == scoring].copy()
            sub["diff (95% CI)"] = sub.apply(lambda r: f"{r['diff']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
            lines += [f"## {scoring} scoring", "",
                      sub[["A", "B", "dataset", "n", "clusters", "diff (95% CI)", "p", "p_holm", "question"]]
                      .round({"p": 4, "p_holm": 4}).to_markdown(index=False), ""]
        df.to_csv(RESULTS_DIR / f"comparisons{'_' + tag if tag else ''}.csv", index=False)
    lines += ["## Engine / batching parity (same model; transcripts should match)", "",
              "| system | A | B | dataset | n | identical transcripts | WER A (lenient) | WER B (lenient) |",
              "|---|---|---|---|---|---|---|---|"]
    pairs = []
    for pb in sorted(RAW_DIR.glob(f"*{sfx}.jsonl")):
        system, d, bb, t = parse_name(pb)
        if t != tag or bb == "transformers" or d not in ASR_SETS:
            continue
        pa = RAW_DIR / f"{system}__{d}__transformers{sfx}.jsonl"
        if pa.exists():
            pairs.append((system, d, "transformers", bb, pa, pb))
    for system, d, ba, bb, pa, pb in pairs:
        if True:
            ra, rb = read_jsonl(pa), read_jsonl(pb)
            ids = {r["id"] for r in ra} & {r["id"] for r in rb}
            ra, rb = [r for r in ra if r["id"] in ids], [r for r in rb if r["id"] in ids]
            hb = {r["id"]: r.get("hyp") for r in rb}
            same = np.mean([r.get("hyp") == hb[r["id"]] for r in ra]) if ra else float("nan")
            wa, wb = (100 * corpus_wer(utt_stats(x, lenient, True)) for x in (ra, rb))
            lines.append(f"| {system} | {ba} | {bb} | {d} | {len(ra)} | {100 * same:.0f}% | {wa:.2f} | {wb:.2f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- markdown report

def _pivot(df, value, lo=None, hi=None, fmt="{:.2f}"):
    if lo:
        cell = df.apply(lambda r: f"{fmt.format(r[value])} [{r[lo]:.1f}–{r[hi]:.1f}]", axis=1)
    else:
        cell = df[value].map(lambda v: fmt.format(v) if pd.notna(v) else "")
    return df.assign(cell=cell).pivot_table(index="system", columns="dataset", values="cell", aggfunc="first")


def to_markdown(df: pd.DataFrame) -> str:
    out = ["# Results", "",
           "Scorings: **lenient** (multi-reference + lenient normaliser) is the headline; **strict** uses the primary "
           "reference and the basic normaliser. 95% CIs: cluster bootstrap (speakers / sentences). See score.py.", ""]
    base = df[(df.backend == "transformers") & df.dataset.isin(ASR_SETS)]
    if not base.empty:
        out += ["## WER %, lenient (95% CI), greedy unless named -beam5, batch 1", "",
                _pivot(base, "wer_lenient", "wer_lenient_lo", "wer_lenient_hi").to_markdown(), ""]
        out += ["## WER %, strict (95% CI)", "",
                _pivot(base, "wer_strict", "wer_strict_lo", "wer_strict_hi").to_markdown(), ""]
        out += ["## WER %, multi-reference, basic normaliser", "", _pivot(base, "wer_multi").to_markdown(), ""]
        out += ["## CER %, lenient", "", _pivot(base, "cer_lenient").to_markdown(), ""]
        cols = ["system", "dataset", "n", "clusters", "sub", "dele", "ins", "empty", "truncated", "runaway",
                "wer_lenient", "wer_lenient_ex_runaway"]
        out += ["## Error breakdown (lenient, % of reference words) and failure counts", "",
                base[cols].round(2).to_markdown(index=False), ""]
        sp = base.groupby("system").agg(lat_med_ms=("lat_med_ms", "median"), lat_p90_ms=("lat_p90_ms", "median"),
                                        rtf_med=("rtf_med", "median"), load_s=("load_s", "first"),
                                        vram_torch_mb=("vram_torch_mb", "max"), vram_nvml_mb=("vram_nvml_mb", "max"))
        out += ["## Per-utterance latency, transformers, batch 1 (median over sets)", "",
                "Includes feature extraction on CPU and decoding on GPU; excludes reading the file.", "",
                sp.round(3).to_markdown(), ""]
        det = base.dropna(subset=["detected_languages"])
        if not det.empty:
            out += ["## Base Qwen3-ASR: detected language (top 3)", "",
                    det[["system", "dataset", "detected_languages"]].to_markdown(index=False), ""]
    other = df[(df.backend != "transformers") & df.dataset.isin(ASR_SETS)]
    if not other.empty:
        out += ["## Other engines and batch sizes (throughput; WER should match batch-1 transformers)", "",
                other[["system", "dataset", "backend", "n", "wer_lenient", "rtfx", "amortized_ms", "vram_torch_mb",
                       "vram_nvml_mb"]].round(2).to_markdown(index=False),
                "", "vLLM memory: NVML shows the reserved pool (gpu_memory_utilization), not what is used.", ""]
    tr = df[df.dataset.isin(TRANSLATION_SETS)]
    if not tr.empty:
        out += ["## Speech translation, Norwegian audio -> English text (FLEURS)", "",
                tr[["system", "backend", "n", "chrf", "chrf_lo", "chrf_hi", "bleu", "empty", "truncated"]]
                .round(1).to_markdown(index=False),
                "", "chrF++ (word_order=2) and BLEU from sacrebleu; CI = cluster bootstrap over sentences (200).", ""]
    pr = df[df.dataset.isin(PROBE_SETS)]
    if not pr.empty:
        out += ["## Hallucination on non-speech (noise probe)", "",
                pr[["system", "backend", "n", "clips_with_output_pct", "words_per_min", "max_words", "truncated",
                    "by_kind"]].round(1).to_markdown(index=False),
                "", "Any output on these clips is hallucinated. by_kind = % of clips with output, per noise type.", ""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--include-tags", action="store_true", help="include tagged runs (e.g. smoke)")
    p.add_argument("--comparisons-tag", default="", help="compare runs with this tag (e.g. smoke)")
    a = p.parse_args()
    df = summarise(a.include_tags)
    if df.empty:
        raise SystemExit(f"no results in {RAW_DIR}")
    suffix = "_with_tags" if a.include_tags else ""
    df.to_csv(RESULTS_DIR / f"summary{suffix}.csv", index=False)
    md = to_markdown(df)
    (RESULTS_DIR / f"summary{suffix}.md").write_text(md)
    cmp_md = comparisons_md(tag=a.comparisons_tag)
    (RESULTS_DIR / f"comparisons{suffix}.md").write_text(cmp_md)
    print(md)
    print(cmp_md)


if __name__ == "__main__":
    main()
