"""Where and why the families differ. -> results/analysis.md, results/annotation/

  uv run python -m bench.analyze               # analysis + blinded annotation sheet
  uv run python -m bench.analyze --tag smoke
  uv run python -m bench.analyze --kappa results/annotation/annotator_A.csv results/annotation/annotator_B.csv

Uses batch-1 transformers outputs and the lenient scoring of score.py (Ordbank variants, multi-reference).
  - error rate by word type: numbers (numeral lexicon), names (capitalised mid-sentence in the reference),
    fillers, other
  - written-standard adherence on Nynorsk sets: share of output words that exist only in Bokmål (Norsk Ordbank
    word lists), against the same rate in the references
  - head-to-head: utterance-level win/tie/loss, per-speaker wins, error overlap and oracle WER
  - slices: clip length, ≤2-word references, overlap (NB Samtale), dialect area, NST microphone
  - seeded examples where the families disagree
  - a blinded annotation sheet: the same utterances for every system, hypotheses shuffled and coded; the key is
    written separately. Two annotators label each row; --kappa reports Cohen's kappa and categories per system.
"""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter

import jiwer
import numpy as np
import pandas as pd

from bench.common import ASR_SETS, HEADLINE_SETS, RAW_DIR, RESULTS_DIR, SYSTEMS, read_jsonl
from bench.normalize import FILLERS, basic, lenient, pair, pair_details, wordforms
from bench.score import _seed, cluster_boot_ci, corpus_wer, references, system_style, utt_stats

# Each family at its recommended decoding, as in the primary comparisons (beam-5 runs exist on the main sets)
KEY_SYSTEMS = ["nordlyd-1.7b-ro", "nb-whisper-large-beam5", "whisper-large-v3-beam5"]
PAIRS = [("nordlyd-1.7b-ro", "nb-whisper-large-beam5"), ("nordlyd-0.6b-ro", "nb-whisper-medium-beam5"),
         ("nb-whisper-large-beam5", "whisper-large-v3-beam5"), ("nordlyd-1.7b-ro", "nb-whisper-large")]
NEGATIONS = {"ikke", "ikkje", "aldri", "ingen", "ingenting", "inga", "ingi", "inkje", "intet", "ingensteds"}
FUNCTION = set("""og i på å er det som en et ei ein eit til av for med at har ikke ikkje de dei den han hun ho vi me
jeg eg du dere dykk seg sin si sitt sine så om men eller fra frå når da då der her hva kva hvor kor ble blei vart var
vil skal kan må kunne skulle ville være vere bli verte hadde have ha også òg bare berre jo nå no ut opp inn over
under etter før mot mellom ved hos uten utan""".split())
CATEGORIES = ["recognition_error", "valid_variant", "number_or_abbreviation_format", "disfluency",
              "reference_error", "other"]

_UNITS = ("null|en|ei|ett|eitt|to|tre|fire|fem|seks|sju|syv|åtte|ni|ti|elleve|tolv|tretten|fjorten|femten|seksten|"
          "sytten|atten|nitten|tjue|tjuge|tretti|tredve|førti|femti|seksti|sytti|åtti|nitti|hundre|tusen|million|"
          "millioner|milliard|milliarder|og")
_NUMERAL = re.compile(rf"^(?:{_UNITS})+$")
_AMBIGUOUS = {"en", "ei", "ett", "eitt", "to", "tre", "ni", "ti", "og", "null"}  # also ordinary words


def is_number(w: str) -> bool:
    return w.isdigit() or any(ch.isdigit() for ch in w) or (_NUMERAL.match(w) is not None and w not in _AMBIGUOUS)


def load(system, dataset, tag=""):
    p = RAW_DIR / f"{system}__{dataset}__transformers{'__' + tag if tag else ''}.jsonl"
    return read_jsonl(p) if p.exists() else None


def categories(ref_original: str) -> list[set]:
    tokens = re.sub(r"<[A-Za-zÆØÅæøå_]+>", " ", ref_original).split()
    names = set()
    for i, t in enumerate(tokens):
        clean = re.sub(r"\W", "", t)
        if i > 0 and clean[:1].isupper() and not tokens[i - 1].endswith((".", "!", "?", ":")):
            names.add(basic(clean))
    out = []
    for w in basic(ref_original).split():
        c = set()
        if is_number(w):
            c.add("number")
        if w in names:
            c.add("name")
        if w in FILLERS:
            c.add("filler")
        if w in NEGATIONS:
            c.add("negation")
        if not c:
            c.add("function" if w in FUNCTION else "content")
        out.append(c)
    return out


def error_typology(rows, style=None):
    """Per word type: % of reference words not recognised exactly (strict alignment on the basic normaliser, so
    filler words are still present), plus the most frequent substitutions."""
    tot, err, subs = Counter(), Counter(), Counter()
    for r in rows:
        ref_o, _ = references(r, style)
        if not ref_o:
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
    return {k: (100 * err[k] / tot[k], tot[k]) for k in tot}, subs


def rewrites(rows):
    """Which word pairs the lenient scorer accepted as allowed variants (hyp -> ref)."""
    c = Counter()
    for r in rows:
        _, _, done = pair_details(r["ref"], r.get("hyp") or "", r.get("lang"))
        c.update(done)
    return c


def negation_and_compounds(rows):
    """Negation kept (reference negations recognised), negation inserted (output negations absent from the
    reference), and compound splitting: a reference word written as two output words (særskriving), or two
    reference words joined."""
    neg_ref = neg_ok = neg_ins = 0
    split = joined = n_long = 0
    for r in rows:
        ref, hyp = pair(r["ref"], r.get("hyp") or "", r.get("lang"))
        rw, hw = ref.split(), hyp.split()
        if hw:
            out = jiwer.process_words(ref, hyp)
            ok = [False] * len(rw)
            for ch in out.alignments[0]:
                if ch.type == "equal":
                    for k in range(ch.ref_start_idx, ch.ref_end_idx):
                        ok[k] = True
                if ch.type == "insert":
                    neg_ins += sum(w in NEGATIONS for w in hw[ch.hyp_start_idx:ch.hyp_end_idx])
        else:
            ok = [False] * len(rw)
        for w, k in zip(rw, ok):
            if w in NEGATIONS:
                neg_ref += 1
                neg_ok += k
        pairs_h = {a + b for a, b in zip(hw, hw[1:])}
        pairs_r = {a + b for a, b in zip(rw, rw[1:])}
        for w in rw:
            if len(w) >= 7:
                n_long += 1
                split += w in pairs_h and w not in hw
        joined += sum(1 for w in hw if len(w) >= 7 and w in pairs_r and w not in rw)
    return dict(negations=neg_ref, negation_kept_pct=100 * neg_ok / max(neg_ref, 1), negations_inserted=neg_ins,
                long_words=n_long, split_compounds_per_1000=1000 * split / max(n_long, 1), joined_words=joined)


def adherence(rows):
    """Nynorsk sets: % of output words that are valid Bokmål but not valid Nynorsk (Norsk Ordbank word lists)."""
    nno, nob = wordforms("nno"), wordforms("nob")
    if not nno or not nob:
        return None

    def rate(texts):
        words = [w for t in texts for w in basic(t).split() if w.isalpha()]
        bm_only = [w for w in words if w in nob and w not in nno]
        return 100 * len(bm_only) / max(len(words), 1), Counter(bm_only).most_common(6)

    h, top = rate(r.get("hyp") or "" for r in rows)
    ref, _ = rate(r["ref"] for r in rows)
    return dict(bokmaal_only_pct=h, in_references_pct=ref, top=", ".join(f"{w} ({n})" for w, n in top))


def head_to_head(ra, rb, style=None):
    da, db = utt_stats(ra, "lenient", style), utt_stats(rb, "lenient", style)
    m = da.merge(db, on=["id", "cluster"], suffixes=("_a", "_b"))
    if m.empty:
        return None
    wins, ties, losses = (m.edits_a < m.edits_b).sum(), (m.edits_a == m.edits_b).sum(), (m.edits_a > m.edits_b).sum()
    g = m.groupby("cluster")[["edits_a", "edits_b"]].sum()
    err_a, err_b = m.edits_a > 0, m.edits_b > 0
    oracle = np.minimum(m.edits_a, m.edits_b).sum() / m.ref_words_a.sum()
    return dict(n=len(m), a_wins=int(wins), ties=int(ties), b_wins=int(losses),
                speakers_a_better=int((g.edits_a < g.edits_b).sum()), speakers_b_better=int((g.edits_a > g.edits_b).sum()),
                speakers=len(g), wer_a=100 * m.edits_a.sum() / m.ref_words_a.sum(),
                wer_b=100 * m.edits_b.sum() / m.ref_words_a.sum(), oracle_wer=100 * oracle,
                a_errors_also_b_pct=100 * (err_a & err_b).sum() / max(err_a.sum(), 1))


def slices(rows, style=None):
    df = utt_stats(rows, "lenient", style)
    if df.empty:
        return {}
    out = {}

    def add(name, sub, min_n=10):
        if len(sub) >= min_n:
            lo, hi = cluster_boot_ci(sub, _seed(name, len(sub), sub.edits.sum()), n=1000)
            out[name] = f"{100 * corpus_wer(sub):.1f} [{100 * lo:.0f}–{100 * hi:.0f}]"

    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 999)]:
        add(f"{lo}-{hi if hi < 999 else '∞'} s", df[(df.duration >= lo) & (df.duration < hi)])
    add("≤2-word refs", df[df.ref_words <= 2])
    add(">2-word refs", df[df.ref_words > 2])
    rate = df.ref_words / df.duration.clip(lower=0.5)
    for lo, hi, name in ((0, 2, "<2 w/s"), (2, 3, "2-3 w/s"), (3, 99, "≥3 w/s")):
        add(f"rate {name}", df[(rate >= lo) & (rate < hi)])
    gender = df.meta.map(lambda m: {0: "m", 1: "f"}.get(m.get("gender"), m.get("gender")))
    if gender.notna().any() and gender.nunique() > 1:
        for g in sorted(gender.dropna().unique(), key=str):
            add(f"gender={g}", df[gender == g])
    for key, prefix in (("overlap", "overlap="), ("dialect", "dialect="), ("mic", "mic="), ("source_type", "")):
        vals = df.meta.map(lambda m: m.get(key))
        if vals.notna().any() and vals.nunique() > 1:
            for v in sorted(vals.dropna().unique(), key=str):
                add(f"{prefix}{v}", df[vals == v])
    per = df.groupby("cluster").agg(e=("edits", "sum"), w=("ref_words", "sum"))
    per = per[per.w >= 30]
    if len(per) >= 3 and not rows[0]["source"].startswith("fleurs"):
        v = 100 * per.e / per.w
        out["speakers (≥30 words)"] = len(per)
        out["per-speaker WER median [IQR]"] = f"{v.median():.1f} [{v.quantile(.25):.1f}–{v.quantile(.75):.1f}]"
    return out


_MARKS = (".", ",", "?")


def _tokens(text: str):
    """[(word, mark after it, capitalised)] on the basic-normalised word sequence."""
    out = []
    for tok in re.sub(r"<[^>]+>", " ", text).split():
        words = basic(tok).split()
        if not words:
            continue
        mark = next((m for m in _MARKS if tok.rstrip("»”\"')").endswith(m)), "")
        for k, w in enumerate(words):
            out.append((w, mark if k == len(words) - 1 else "", k == 0 and tok.lstrip("«“\"(")[:1].isupper()))
    return out


def punctuation_casing(rows):
    """On words aligned as correct: F1 per punctuation mark after the word, and casing accuracy."""
    tp, fp, fn = Counter(), Counter(), Counter()
    case_ok = case_n = 0
    for r in rows:
        rt, ht = _tokens(r["ref"]), _tokens(r.get("hyp") or "")
        if not rt or not ht:
            continue
        out = jiwer.process_words(" ".join(w for w, _, _ in rt), " ".join(w for w, _, _ in ht))
        for ch in out.alignments[0]:
            if ch.type != "equal":
                continue
            for k, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                rm, hm = rt[k][1], ht[j][1]
                if rm and rm == hm:
                    tp[rm] += 1
                else:
                    if hm:
                        fp[hm] += 1
                    if rm:
                        fn[rm] += 1
                if k > 0:   # sentence-initial capitals are trivial; score mid-sentence casing (names)
                    case_n += 1
                    case_ok += rt[k][2] == ht[j][2]
    res = {}
    for m in _MARKS:
        p = tp[m] / max(tp[m] + fp[m], 1)
        rec = tp[m] / max(tp[m] + fn[m], 1)
        res[f"F1 '{m}'"] = 100 * 2 * p * rec / max(p + rec, 1e-9)
    res["casing acc. (mid-sentence)"] = 100 * case_ok / max(case_n, 1)
    return res


def examples(dataset, tag, k=15, seed=0):
    data = {s: load(s, dataset, tag) for s in KEY_SYSTEMS + ["nordlyd-0.6b-ro"]}
    data = {s: {r["id"]: r for r in v} for s, v in data.items() if v}
    if len(data) < 2:
        return None
    ids = sorted(set.intersection(*[set(v) for v in data.values()]))
    lang = next(iter(data.values()))[ids[0]]["lang"] if ids else None
    disagree = [i for i in ids if len({pair("", data[s][i].get("hyp") or "", lang)[1] for s in data}) > 1]
    random.Random(seed).shuffle(disagree)
    rows = []
    for i in sorted(disagree[:k]):
        rows.append({"id": i, "reference": next(iter(data.values()))[i]["ref"], **{s: data[s][i].get("hyp") or "" for s in data}})
    return pd.DataFrame(rows), len(disagree), len(ids)


def annotation_sheet(tag, n_utts=100, seed=0):
    """Same utterances for every KEY system, sampled from headline sets where at least one system errs.
    Hypotheses are shuffled and identified by a code; the key goes to a separate file."""
    pool = []
    for d in HEADLINE_SETS:
        data = {s: load(s, d, tag) for s in KEY_SYSTEMS}
        data = {s: {r["id"]: r for r in v} for s, v in data.items() if v}
        if len(data) < 2:
            continue
        for i in sorted(set.intersection(*[set(v) for v in data.values()])):
            r0 = next(iter(data.values()))[i]
            hyps = {s: data[s][i].get("hyp") or "" for s in data}
            if any(pair(r0["ref"], h, r0["lang"])[0] != pair(r0["ref"], h, r0["lang"])[1] for h in hyps.values()):
                pool.append((d, r0, hyps))
    rng = random.Random(seed)
    rng.shuffle(pool)
    sheet, key = [], []
    for n, (d, r0, hyps) in enumerate(pool[:n_utts]):
        systems = list(hyps)
        rng.shuffle(systems)
        for j, s in enumerate(systems):
            code = f"U{n:03d}-{'ABC'[j]}"
            # hypotheses normalised (lowercase, no punctuation) so formatting does not reveal the system
            sheet.append(dict(code=code, dataset=d, id=r0["id"], audio=r0["audio"], reference=r0["ref"],
                              reference_normalised=lenient(r0["ref"]), hypothesis=lenient(hyps[s]),
                              category="", notes=""))
            key.append(dict(code=code, system=s))
    return pd.DataFrame(sheet), pd.DataFrame(key)


def cohen_kappa(x, y):
    x, y = list(x), list(y)
    labels = sorted(set(x) | set(y))
    po = np.mean([a == b for a, b in zip(x, y)])
    pe = sum((x.count(lab) / len(x)) * (y.count(lab) / len(y)) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def kappa(path_a, path_b):
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    m = a.merge(b, on="code", suffixes=("_a", "_b"))
    m = m[(m.category_a.fillna("") != "") & (m.category_b.fillna("") != "")]
    m = m.assign(category_a=m.category_a.str.split(";").str[0].str.strip(),
                 category_b=m.category_b.str.split(";").str[0].str.strip())
    print(f"{len(m)} rows labelled by both; Cohen's kappa (first label) = {cohen_kappa(m.category_a, m.category_b):.3f}")
    key = pd.read_csv(RESULTS_DIR / "annotation" / "key.csv")
    m = m.merge(key, on="code")
    agreed = m[m.category_a == m.category_b]
    print(pd.crosstab(agreed.system, agreed.category_a, normalize="index").round(2).to_markdown())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="")
    p.add_argument("--kappa", nargs=2, metavar=("A_CSV", "B_CSV"))
    a = p.parse_args()
    if a.kappa:
        kappa(*a.kappa)
        return
    systems = [s for s in SYSTEMS if any(load(s, d, a.tag) for d in ASR_SETS)]
    md = ["# Analysis", "", "Batch-1 transformers outputs; lenient scoring unless stated. See bench/analyze.py.", ""]

    md += ["## Error rate by word type (% of reference words of that type not recognised exactly)", "",
           "number = digits or numeral words (lexicon); name = capitalised mid-sentence in the reference; "
           "filler = eh/øh/ehm…; strict alignment so fillers are visible.", ""]
    subs_md = []
    for d in ASR_SETS:
        out = []
        for s in systems:
            rows = load(s, d, a.tag)
            if not rows:
                continue
            rates, subs = error_typology(rows, system_style(s) if any(r.get("ref_styles") for r in rows[:5]) else None)
            out.append({"system": s, **{k: f"{v[0]:.1f} (n={v[1]})" for k, v in sorted(rates.items())}})
            subs_md.append(f"- **{s} / {d}**: " + ", ".join(f"{r}→{h} ({c})" for (r, h), c in subs.most_common(10)))
        if out:
            md += [f"### {d}", "", pd.DataFrame(out).fillna("").to_markdown(index=False), ""]
    md += ["## Most frequent substitutions (reference→hypothesis)", ""] + subs_md + [""]

    rw_md, nc = [], []
    for d in ("fleurs_nb", "samtale_nb", "samtale_nn"):
        for s in systems:
            rows = load(s, d, a.tag)
            if not rows:
                continue
            c = rewrites(rows)
            rw_md.append(f"- **{s} / {d}** ({sum(c.values())}): " + ", ".join(f"{h}→{r} ({n})" for (h, r), n in c.most_common(12)))
            nc.append({"system": s, "dataset": d, **negation_and_compounds(rows)})
    if rw_md:
        md += ["## Spelling variants accepted by the lenient scorer (output→reference, count)", "",
               "Rewritten only when Norsk Ordbank lists both words with identical readings of one lemma. Check that "
               "these are genuine parallel forms; this list is what the lenient scoring forgives.", ""] + rw_md + [""]
    if nc:
        md += ["## Negation and compounds", "",
               "negation_kept: reference negations (ikke/ikkje/aldri/ingen/…) recognised exactly; negations_inserted: "
               "negations in the output with no counterpart (a meaning flip). split_compounds: reference words of "
               "≥7 letters written as two words (særskriving), per 1000 such words; joined_words: two reference "
               "words written as one.", "", pd.DataFrame(nc).round(1).to_markdown(index=False), ""]

    for d in ("npsc_nn", "samtale_nn"):
        rows_out = []
        for s in systems:
            rows = load(s, d, a.tag)
            res = adherence(rows) if rows else None
            if res:
                rows_out.append({"system": s, **res})
        if rows_out:
            md += [f"## Written-standard adherence on {d}: % of output words that are Bokmål-only", "",
                   "Bokmål-only = in Norsk Ordbank's Bokmål word list but not in the Nynorsk one. in_references_pct "
                   "is the same rate in the references (what the transcribers wrote).", "",
                   pd.DataFrame(rows_out).round(2).to_markdown(index=False), ""]

    pc = []
    for d in ("fleurs_nb", "samtale_nb"):
        for s in systems:
            if system_style(s) == "verbatim" or SYSTEMS[s]["kind"] == "qwen":
                continue
            rows = load(s, d, a.tag)
            if rows:
                pc.append({"system": s, "dataset": d, **punctuation_casing(rows)})
    if pc:
        md += ["## Punctuation and casing against the written references (reading-optimised/default systems)", "",
               "On words both transcripts share (aligned as correct): F1 for the mark after the word, and accuracy of "
               "mid-sentence capitalisation (mostly names). FLEURS and NB Samtale orthographic references are "
               "punctuated and cased.", "", pd.DataFrame(pc).round(1).to_markdown(index=False), ""]

    md += ["## Head to head (lenient)", "",
           "Utterance wins/ties/losses, speakers where each system has the lower WER, how many of A's erroneous "
           "utterances B also gets wrong, and the oracle WER (the better of the two per utterance).", ""]
    h2h = []
    for x, y in PAIRS:
        for d in ASR_SETS:
            ra, rb = load(x, d, a.tag), load(y, d, a.tag)
            if ra and rb:
                st = system_style(x) if any(r.get("ref_styles") for r in ra[:5]) else None
                res = head_to_head(ra, rb, st)
                if res:
                    h2h.append({"A": x, "B": y, "dataset": d, **res})
    if h2h:
        md += [pd.DataFrame(h2h).round(2).to_markdown(index=False), ""]

    md += ["## Slices (lenient WER %)", ""]
    for d in ASR_SETS:
        out = []
        for s in systems:
            rows = load(s, d, a.tag)
            if rows:
                out.append({"system": s, **slices(rows, system_style(s) if any(r.get("ref_styles") for r in rows[:5]) else None)})
        if out:
            md += [f"### {d}", "", pd.DataFrame(out).round(1).fillna("").to_markdown(index=False), ""]

    md += ["## Examples where the families disagree (seeded random sample)", ""]
    for d in HEADLINE_SETS + ["npsc_nb", "npsc_nn"]:
        ex = examples(d, a.tag)
        if ex is not None:
            df, n_dis, n_all = ex
            md += [f"### {d}: {n_dis} of {n_all} utterances differ after lenient normalisation; 15 shown", "",
                   df.to_markdown(index=False), ""]

    sfx = f"_{a.tag}" if a.tag else ""
    (RESULTS_DIR / f"analysis{sfx}.md").write_text("\n".join(md))
    sheet, key = annotation_sheet(a.tag)
    if not sheet.empty:
        ann = RESULTS_DIR / "annotation"
        ann.mkdir(parents=True, exist_ok=True)
        sheet.to_csv(ann / f"to_annotate{sfx}.csv", index=False)
        key.to_csv(ann / f"key{sfx}.csv", index=False)
        (ann / "README.md").write_text(
            "# Blinded error annotation\n\nCopy `to_annotate.csv` to `annotator_A.csv` and `annotator_B.csv`; two people "
            "label each row independently without looking at `key.csv` (which maps codes to systems). Listen to the "
            "audio (data/<audio>) when in doubt. A row can have several errors: list every category that applies, "
            "separated by ';' (the first one counts for kappa).\n\ncategory: " + " | ".join(CATEGORIES) +
            "\n\nThen: `uv run python -m bench.analyze --kappa results/annotation/annotator_A.csv "
            "results/annotation/annotator_B.csv` (Cohen's kappa + categories per system, on agreed rows).\n")
    print("\n".join(md[:60]))
    print(f"\nannotation sheet: {len(sheet)} rows")


if __name__ == "__main__":
    main()
