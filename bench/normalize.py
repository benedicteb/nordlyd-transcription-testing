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

pair(ref, hyp, lang)  (lenient scoring): lenient() on both, then *reference-guided variant matching*: a hypothesis
  word that Norsk Ordbank lists with the same lemma and the same inflection (ignoring grammatical gender) as a
  word in this utterance's reference is rewritten to that reference word. This accepts officially allowed parallel
  forms (styrka/styrket, blei/ble, boka/boken, trekkja/trekkje), only within the written standard of the test set
  (Bokmål table for nob, Nynorsk table for nno): Bokmål in a Nynorsk transcript stays an error. It never chains
  (no transitive closure), so homographs cannot merge unrelated words. Two narrow extra rules cover valid
  spellings that Ordbank files under separate lemmas: Bokmål fram-/frem- (framtida/fremtiden) and Nynorsk me/vi.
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

FILLERS = {"eh", "ehm", "eeh", "eee", "ee", "øh", "øhm", "øøh", "hm", "hmm", "mhm", "ehh", "æh", "æhm"}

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


def pair(ref: str, hyp: str, lang: str | None) -> tuple[str, str]:
    """Lenient-normalise both and rewrite hypothesis words that are allowed variants of a reference word."""
    r, h = lenient(ref, lang), lenient(hyp, lang)
    index = variant_index(lang) if lang in ("nob", "nno") else None
    if not index or not h:
        return r, h
    ref_words = set(r.split())
    by_key = {}
    for w in ref_words:
        for k in index.get(w, ()):
            by_key.setdefault(k, w)
    forms = wordforms(lang) or frozenset()
    out = []
    for w in h.split():
        if w in ref_words:
            out.append(w)
            continue
        match = next((by_key[k] for k in index.get(w, ()) if k in by_key), None)
        if match is None:
            match = _cross_lemma(w, ref_words, by_key, index, lang, forms)
        out.append(match or w)
    return r, " ".join(out)


# Spellings Ordbank files under separate lemmas although both are valid in the same written standard.
_PREFIX_VARIANTS = {"nob": [("frem", "fram")], "nno": []}
_WORD_VARIANTS = {"nob": [], "nno": [("vi", "me")]}


def _cross_lemma(w, ref_words, by_key, index, lang, forms):
    for a, b in _WORD_VARIANTS.get(lang, []):
        for x, y in ((a, b), (b, a)):
            if w == x and y in ref_words:
                return y
    for a, b in _PREFIX_VARIANTS.get(lang, []):
        for x, y in ((a, b), (b, a)):
            if w.startswith(x):
                alt = y + w[len(x):]
                if alt in ref_words and alt in forms and w in forms:
                    return alt
                # the prefix-swapped form may itself be an inflectional variant of a reference word
                hit = next((by_key[k] for k in index.get(alt, ()) if k in by_key), None)
                if hit and alt in forms and w in forms:
                    return hit
    return None


NORMALIZERS = {"basic": basic, "no_fillers": no_fillers, "lenient": lenient}
