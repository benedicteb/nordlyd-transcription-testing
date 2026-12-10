"""Text normalisation for WER. References and hypotheses go through the same functions.

basic(text)  (strict scoring):
  - drop NPSC/NB Samtale annotation tags (<ee>, <mm>, ...) and '*' markers
  - Unicode NFC, lowercase; fold é/è/ê/ó/ô (Norwegian 'én' = 'en'); 'ò' is kept ('òg' ≠ 'og' in Nynorsk)
  - '%' -> 'prosent'; digit groups joined only when they really are groups ("10 000", "10.000" -> "10000";
    "2017 200" stays two numbers)
  - every other non-letter/digit character becomes a space; collapse whitespace

lenient(text, lang)  (lenient scoring, applied before the variant step in pair()):
  - basic, plus: drop filled pauses (eh, øh, ehm, ...), join hyphenated compounds ("e-post" == "epost"),
    expand common abbreviations (bl.a., f.eks., ca., kl., %, mill., ...)

pair(ref, hyp, lang)  (lenient scoring): lenient() on both, align them, and for every *aligned substitution pair*
  accept the hypothesis word if Norsk Ordbank lists both words with the same lemma and the same full tag (part of
  speech and inflection), where only masculine and feminine are merged (Bokmål allows both for most feminine
  nouns: boka/boken). Neuter stays distinct, so stort≠stor, et≠en, mitt≠min, nn var≠vart. This accepts officially
  allowed parallel forms (styrka/styrket, blei/ble, boka/boken, trekkja/trekkje), only within the written standard
  of the test set (Bokmål table for nob, Nynorsk for nno): Bokmål in a Nynorsk transcript stays an error.
  Deterministic (no set iteration) and position-bound (a word is only compared with the reference word it is aligned
  to). Two narrow extra rules cover valid spellings Ordbank files under separate lemmas: Bokmål fram-/frem-
  (framtida/fremtiden) and Nynorsk me/vi. pair_counted() also returns how many words were rewritten.
  Ordbank tables: data/ordbank/, built by
  `python -m bench.data --sets ordbank` (Norsk Ordbank, Språkbanken / UiB and Språkrådet, CC BY 4.0).
  Without the tables, pair() falls back to lenient() alone and says so once.

Numbers are not verbalised. For NPSC, scoring uses both the verbatim reference (numbers spelled out) and NPSC's own
normalised reference (digits), see score.py.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

_TAG = re.compile(r"<[A-Za-zÆØÅæøå_]+>")   # only real tags; a stray "a < b > c" is left alone
# a digit group: 1-3 digits not preceded by a digit, then one or more (separator + exactly 3 digits)
_DIGIT_GROUPS = re.compile(r"(?<!\d)(\d{1,3})((?:[ .  ]\d{3})+)(?![\d])")
_HYPHEN_JOIN = re.compile(r"(?<=\w)-(?=\w)")
_ACCENTS = str.maketrans({"é": "e", "è": "e", "ê": "e", "ó": "o", "ô": "o"})

FILLERS = {"eh", "ehm", "eeh", "eee", "ee", "øh", "øhm", "øøh", "hm", "hmm", "mhm", "ehh", "æh", "æhm",
           "emm", "emmm", "em", "mmm", "mmmm", "eeeh", "ehe"}

# Abbreviations as they look after basic() (punctuation -> space), expanded on both sides.
ABBREVIATIONS = {"bl a": "blant annet", "f eks": "for eksempel", "ca": "cirka", "osv": "og så videre",
                 "dvs": "det vil si", "pga": "på grunn av", "mht": "med hensyn til", "nr": "nummer",
                 "kr": "kroner", "pst": "prosent", "mrd": "milliarder", "mill": "millioner", "kl": "klokka"}
_ABBR = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")\b")


def _join_groups(m):
    return m.group(1) + re.sub(r"[ .  ]", "", m.group(2))


def basic(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _TAG.sub(" ", text).replace("*", " ").replace("%", " prosent ").lower().translate(_ACCENTS)
    text = _DIGIT_GROUPS.sub(_join_groups, text)
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return " ".join(text.split())


def lenient(text: str, lang: str | None = None) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _HYPHEN_JOIN.sub("", _TAG.sub(" ", text))
    text = _ABBR.sub(lambda m: ABBREVIATIONS[m.group(1)], basic(text))
    return " ".join(w for w in text.split() if w not in FILLERS)


def no_fillers(text: str) -> str:
    return " ".join(w for w in basic(text).split() if w not in FILLERS)


# ------------------------------------------------------------------ Norsk Ordbank variant matching

def _ordbank_dir() -> Path:
    from bench.common import DATA_DIR
    return Path(os.environ.get("NB_ORDBANK_DIR", DATA_DIR / "ordbank"))


_warned = set()


@lru_cache(maxsize=None)
def variant_index(lang: str) -> dict | None:
    """form -> set of (lemma, inflection) keys shared with at least one other form; None if tables missing."""
    path = _ordbank_dir() / f"variants_{lang}.json.gz"
    if not path.exists():
        if lang not in _warned:
            print(f"note: {path} missing; lenient scoring runs without Norsk Ordbank variants "
                  f"(build it with `python -m bench.data --sets ordbank`)", file=sys.stderr)
            _warned.add(lang)
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {k: set(v) for k, v in json.load(f).items()}


@lru_cache(maxsize=None)
def wordforms(lang: str) -> frozenset | None:
    """All normed word forms of one written standard (for adherence statistics in analyze.py)."""
    path = _ordbank_dir() / f"forms_{lang}.json.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return frozenset(json.load(f))


def _variant(h: str, r: str, index: dict, lang: str, forms) -> bool:
    if index.get(h, set()) & index.get(r, set()):
        return True
    for a, b in _WORD_VARIANTS.get(lang, []):
        if {h, r} == {a, b}:
            return True
    for a, b in _PREFIX_VARIANTS.get(lang, []):
        for x, y in ((a, b), (b, a)):
            if h.startswith(x) and h in forms:
                alt = y + h[len(x):]
                if alt in forms and (alt == r or index.get(alt, set()) & index.get(r, set())):
                    return True
    return False


def pair_counted(ref: str, hyp: str, lang: str | None) -> tuple[str, str, int]:
    """(normalised ref, normalised hyp with accepted variants rewritten, number of rewritten words)."""
    import jiwer

    r, h = lenient(ref, lang), lenient(hyp, lang)
    index = variant_index(lang) if lang in ("nob", "nno") else None
    if not index or not h or not r:
        return r, h, 0
    forms = wordforms(lang) or frozenset()
    out = jiwer.process_words(r, h)
    rw, hw = out.references[0], list(out.hypotheses[0])
    n = 0
    for ch in out.alignments[0]:
        if ch.type != "substitute":
            continue
        for k, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
            if _variant(hw[j], rw[k], index, lang, forms):
                hw[j] = rw[k]
                n += 1
    return r, " ".join(hw), n


def pair(ref: str, hyp: str, lang: str | None) -> tuple[str, str]:
    r, h, _ = pair_counted(ref, hyp, lang)
    return r, h


# Spellings Ordbank files under separate lemmas although both are valid in the same written standard.
_PREFIX_VARIANTS = {"nob": [("frem", "fram")], "nno": []}
_WORD_VARIANTS = {"nob": [], "nno": [("vi", "me")]}


NORMALIZERS = {"basic": basic, "no_fillers": no_fillers, "lenient": lenient}
