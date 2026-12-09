"""Where and why the families differ: error types, Nynorsk adherence, slices, examples, annotation sample.

  uv run python -m bench.analyze               # -> results/analysis.md, results/annotation/to_annotate.csv
  uv run python -m bench.analyze --tag smoke

Uses batch-1 transformers outputs. Alignments use the multi-reference basic scoring (best reference per
utterance, see score.py), so formatting choices covered by NPSC's normalised reference don't count as errors.
"""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter

import jiwer
import pandas as pd

from bench.common import ASR_SETS, RAW_DIR, RESULTS_DIR, SYSTEMS, read_jsonl
from bench.normalize import FILLERS, basic, lenient
from bench.score import utt_stats

# Systems shown side by side in examples and sampled for annotation (one per family, where available)
KEY_SYSTEMS = ["nordlyd-1.7b-ro", "nb-whisper-large", "whisper-large-v3", "qwen3-asr-1.7b"]
ANNOTATE = ["nordlyd-1.7b-ro", "nb-whisper-large", "whisper-large-v3"]

_NUMWORD = re.compile(r"^(?:\d+|(?:(?:en|ett|to|tre|fire|fem|seks|sju|syv|åtte|ni|ti|elleve|tolv|tretten|fjorten|"
                      r"femten|seksten|sytten|atten|nitten|tjue|tretti|førti|femti|seksti|sytti|åtti|nitti|hundre|"
                      r"tusen|million|millioner|milliard|milliarder|og)){2,})$")
# High-precision Bokmål-only words: their presence in Nynorsk output means the system wrote Bokmål.
BOKMAAL_MARKERS = {"ikke", "jeg", "hva", "hvordan", "hvorfor", "hvem", "hvilken", "hvilket", "hvilke", "disse",
                   "noen", "noe", "mye", "hvis", "uten", "selv", "bare", "være", "gjøre", "sier", "kommer", "hennes"}


def load(system, dataset, tag=""):
    p = RAW_DIR / f"{system}__{dataset}__transformers{'__' + tag if tag else ''}.jsonl"
    return read_jsonl(p) if p.exists() else None


def best_ref(row, norm=basic):
    """The reference (primary or alternative) with the fewest edits for this hypothesis."""
    hyp = norm(row.get("hyp") or "")
    best, best_e = None, None
    for ref in [row["ref"]] + list(row.get("refs_alt") or []):
        r = norm(ref)
        if not r:
            continue
        e = len(r.split()) if not hyp else jiwer.process_words(r, hyp).wer * len(r.split())
        if best is None or e < best_e:
            best, best_e = ref, e
    return best


def categories(ref_original: str) -> list[set]:
    """Per basic-normalised reference token: {'number','name','filler'} (may be empty)."""
    orig_tokens = re.sub(r"<[A-Za-zÆØÅæøå_]+>", " ", ref_original).split()
    names = set()
    for i, t in enumerate(orig_tokens):
        clean = re.sub(r"\W", "", t)
        if i > 0 and clean[:1].isupper() and not orig_tokens[i - 1].endswith((".", "!", "?", ":")):
            names.add(basic(clean))
    cats = []
    for w in basic(ref_original).split():
        c = set()
        if _NUMWORD.match(w) and (w.isdigit() or len(w) >= 4):
            c.add("number")
        if w in names:
            c.add("name")
        if w in FILLERS:
            c.add("filler")
        cats.append(c)
    return cats


def error_typology(rows):
    tot, err = Counter(), Counter()
    subs = Counter()
    for r in rows:
        ref_o = best_ref(r)
        if ref_o is None:
            continue
        ref, hyp = basic(ref_o), basic(r.get("hyp") or "")
        cats = categories(ref_o)
        if len(cats) != len(ref.split()):
            continue
        correct = [False] * len(cats)
        if hyp:
            out = jiwer.process_words(ref, hyp)
            rw, hw = out.references[0], out.hypotheses[0]
            for ch in out.alignments[0]:
                if ch.type == "equal":
                    for k in range(ch.ref_start_idx, ch.ref_end_idx):
                        correct[k] = True
                elif ch.type == "substitute":
                    for k, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                        subs[(rw[k], hw[j])] += 1
        for c, ok in zip(cats, correct):
            for cat in (c or {"other"}):
                tot[cat] += 1
                err[cat] += not ok
            tot["all"] += 1
            err["all"] += not ok
    rates = {k: (100 * err[k] / tot[k], tot[k]) for k in tot}
    return rates, subs


def nn_leakage(rows):
    hyp_words = [w for r in rows for w in basic(r.get("hyp") or "").split()]
    ref_words = [w for r in rows for w in basic(r["ref"]).split()]
    hl = sum(w in BOKMAAL_MARKERS for w in hyp_words)
    rl = sum(w in BOKMAAL_MARKERS for w in ref_words)
    top = Counter(w for w in hyp_words if w in BOKMAAL_MARKERS).most_common(5)
    return dict(hyp_per_1000=1000 * hl / max(len(hyp_words), 1), ref_per_1000=1000 * rl / max(len(ref_words), 1),
                top=", ".join(f"{w} ({n})" for w, n in top))


def slices(rows):
    df = utt_stats(rows, lenient, True)
    if df.empty:
        return {}
    out = {}
    bins = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 999)]
    for lo, hi in bins:
        s = df[(df.duration >= lo) & (df.duration < hi)]
        if len(s) >= 10:
            out[f"{lo}-{hi if hi < 999 else '∞'} s"] = 100 * s.edits.sum() / s.ref_words.sum()
    short = df[df.ref_words <= 2]
    if len(short) >= 10:
        out["≤2-word refs"] = 100 * short.edits.sum() / short.ref_words.sum()
        rest = df[df.ref_words > 2]
        out[">2-word refs"] = 100 * rest.edits.sum() / rest.ref_words.sum()
    per = df.groupby("cluster").agg(e=("edits", "sum"), w=("ref_words", "sum"))
    per = per[per.w >= 30]
    if len(per) >= 3 and rows[0]["source"].startswith("npsc"):
        v = 100 * per.e / per.w
        out["speakers (≥30 words)"] = len(per)
        out["per-speaker WER median [IQR]"] = f"{v.median():.1f} [{v.quantile(.25):.1f}–{v.quantile(.75):.1f}]"
        out["per-speaker WER min–max"] = f"{v.min():.1f}–{v.max():.1f}"
    return out


def examples(dataset, tag, k=20, seed=0):
    data = {s: load(s, dataset, tag) for s in KEY_SYSTEMS}
    data = {s: {r["id"]: r for r in v} for s, v in data.items() if v}
    if len(data) < 2:
        return None
    ids = sorted(set.intersection(*[set(v) for v in data.values()]))
    disagree = [i for i in ids if len({lenient(data[s][i].get("hyp") or "") for s in data}) > 1]
    random.Random(seed).shuffle(disagree)
    rows = []
    for i in sorted(disagree[:k]):
        any_row = next(iter(data.values()))[i]
        rows.append({"id": i, "reference": any_row["ref"], **{s: data[s][i].get("hyp") or "" for s in data}})
    return pd.DataFrame(rows), len(disagree), len(ids)


def annotation_sample(tag, n=100, seed=0):
    out = []
    for s in ANNOTATE:
        pool = []
        for d in ASR_SETS:
            rows = load(s, d, tag)
            if not rows:
                continue
            for r in rows:
                if lenient(r.get("hyp") or "") != lenient(best_ref(r) or ""):
                    pool.append(dict(system=s, dataset=d, id=r["id"], audio=r["audio"], reference=r["ref"],
                                     reference_alt=" | ".join(r.get("refs_alt") or []), hypothesis=r.get("hyp") or ""))
        random.Random(seed).shuffle(pool)
        out += pool[:n]
    df = pd.DataFrame(out)
    if not df.empty:
        df["category"] = ""   # recognition_error | valid_variant | number_or_abbreviation_format | disfluency | reference_error | other
        df["notes"] = ""
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    systems = [s for s in SYSTEMS if any(load(s, d, a.tag) for d in ASR_SETS)]
    md = ["# Analysis", "", "Batch-1 transformers outputs. See bench/analyze.py for definitions.", ""]

    md += ["## Error rate by word type (% of reference words of that type not recognised exactly)", "",
           "number = digits or numeral words; name = capitalised mid-sentence in the reference; filler = eh/øh/mm…; "
           "multi-reference basic scoring.", ""]
    subs_md = []
    for d in ASR_SETS:
        rows_out = []
        for s in systems:
            rows = load(s, d, a.tag)
            if not rows:
                continue
            rates, subs = error_typology(rows)
            rows_out.append({"system": s, **{k: f"{v[0]:.1f} (n={v[1]})" for k, v in sorted(rates.items())}})
            top = ", ".join(f"{r}→{h} ({c})" for (r, h), c in subs.most_common(12))
            subs_md.append(f"- **{s} / {d}**: {top}")
        if rows_out:
            md += [f"### {d}", "", pd.DataFrame(rows_out).fillna("").to_markdown(index=False), ""]
    md += ["## Most frequent substitutions (reference→hypothesis)", ""] + subs_md + [""]

    leak = []
    for s in systems:
        rows = load(s, "npsc_nn", a.tag)
        if rows:
            leak.append({"system": s, **nn_leakage(rows)})
    if leak:
        md += ["## Nynorsk adherence: Bokmål-only words in Nynorsk output (per 1000 words)", "",
               f"Marker words: {', '.join(sorted(BOKMAAL_MARKERS))}. ref_per_1000 is the same rate in NPSC's "
               "references (the baseline: what the speakers actually used).", "",
               pd.DataFrame(leak).round(1).to_markdown(index=False), ""]

    md += ["## Slices (lenient WER %)", ""]
    for d in ASR_SETS:
        rows_out = []
        for s in systems:
            rows = load(s, d, a.tag)
            if rows:
                rows_out.append({"system": s, **slices(rows)})
        if rows_out:
            md += [f"### {d}", "", pd.DataFrame(rows_out).round(1).fillna("").to_markdown(index=False), ""]

    md += ["## Examples where the families disagree (seeded random sample)", ""]
    for d in ASR_SETS:
        ex = examples(d, a.tag)
        if ex is not None:
            df, n_dis, n_all = ex
            md += [f"### {d}: {n_dis} of {n_all} utterances differ after lenient normalisation; 20 shown", "",
                   df.to_markdown(index=False), ""]

    (RESULTS_DIR / f"analysis{'_' + a.tag if a.tag else ''}.md").write_text("\n".join(md))
    ann = annotation_sample(a.tag)
    if not ann.empty:
        (RESULTS_DIR / "annotation").mkdir(parents=True, exist_ok=True)
        ann.to_csv(RESULTS_DIR / "annotation" / f"to_annotate{'_' + a.tag if a.tag else ''}.csv", index=False)
    print("\n".join(md))
    print(f"\nannotation sample: {len(ann)} rows")


if __name__ == "__main__":
    main()
