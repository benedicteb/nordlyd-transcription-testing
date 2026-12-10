"""Text normalisation for WER. References and hypotheses go through the same functions.

basic(text)  (strict scoring):
  - drop NPSC/NB Samtale annotation tags (<ee>, <mm>, ...) and '*' markers
  - Unicode NFC, lowercase; fold é/è/ê/ó/ô (Norwegian 'én' = 'en'); 'ò' is kept ('òg' ≠ 'og' in Nynorsk)
  - NB Samtale event markers (%eee, %heh, %overlapping, ...) removed; '%' after a number -> 'prosent';
    digit groups joined only when they really are groups ("10 000", "10.000" -> "10000";
    "2017 200" stays two numbers)
  - every other non-letter/digit character becomes a space; collapse whitespace

lenient(text, lang, fillers)  (lenient scoring, applied before the variant step in pair()):
  - basic, plus: filled pauses (eh, øh, ehm, emm, ...) dropped (fillers="drop") or all mapped to one token "eh"
    (fillers="canon", used for verbatim references, where fillers are part of what is transcribed),
    join hyphenated compounds ("e-post" == "epost"),
    expand common abbreviations (bl.a., f.eks., ca., kl., %, mill., ...)

pair(ref, hyp, lang)  (lenient scoring): lenient() on both, align them, and for every *aligned substitution pair*
  accept the hypothesis word as an allowed parallel form if Norsk Ordbank lists both words under a common lemma with
  *identical sets of readings* in that lemma (all tags, masculine/feminine merged, imperatives ignored). So:
  blei/ble (both only "past tense of bli"; the noun "ble" is another lemma), styrka/styrket, boka/boken,
  trekkja/trekkje are accepted; a different inflection of the same word is not (eksempel can be singular or plural,
  eksempler only plural; god/gode, ny/nye, år/åra, stort/stor, et/en), and homographs cannot sneak in (men/mener).
  Only within the written standard of the test set (Bokmål table for nob, Nynorsk for nno): Bokmål in a Nynorsk
  transcript stays an error. Deterministic and position-bound. It errs on the strict side: some valid pairs are not
  accepted (e.g. sju/syv, hjem/heim, lagt/lagd, frå/ifrå). Two narrow extra rules cover valid spellings Ordbank
  files under separate lemmas: Bokmål fram-/frem- (framtida/fremtiden) and Nynorsk me/vi.
  pair_details() also returns the rewritten (hyp -> ref) word pairs.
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
_EVENT = re.compile(r"(?<![\w])%[A-Za-zÆØÅæøå]+")   # NB Samtale markers: %eee, %heh, %overlapping, %qqq
_PERCENT = re.compile(r"(?<=\d)\s*%")
# a digit group: 1-3 digits not preceded by a digit, then one or more (separator + exactly 3 digits)
_DIGIT_GROUPS = re.compile(r"(?<!\d)(\d{1,3})((?:[ .  ]\d{3})+)(?![\d])")
_HYPHEN_JOIN = re.compile(r"(?<=\w)-(?=\w)")
_ACCENTS = str.maketrans({"é": "e", "è": "e", "ê": "e", "ó": "o", "ô": "o"})

FILLERS = {"eh", "ehm", "eeh", "eee", "ee", "øh", "øhm", "øøh", "hm", "hmm", "mhm", "ehh", "æh", "æhm",
           "emm", "emmm", "em", "mmm", "mmmm", "eeeh", "ehe"}

# Abbreviations as they look after basic() (punctuation -> space), expanded on both sides.
ABBREVIATIONS = {"bl a": "blant annet", "f eks": "for eksempel", "ca": "cirka", "osv": "og så videre",
                 "dvs": "det vil si", "pga": "på grunn av", "mht": "med hensyn til", "nr": "nummer",
                 "kr": "kroner", "pst": "prosent", "mrd": "milliarder", "mill": "millioner", "kl": "klokka",
                 "e kr": "etter kristus", "f kr": "før kristus"}
_ABBR = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")\b")


def _join_groups(m):
    return m.group(1) + re.sub(r"[ .  ]", "", m.group(2))


def basic(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _EVENT.sub(" ", _TAG.sub(" ", text))
    text = _PERCENT.sub(" prosent ", text).replace("%", " ").replace("*", " ").lower().translate(_ACCENTS)
    text = _DIGIT_GROUPS.sub(_join_groups, text)
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return " ".join(text.split())


def lenient(text: str, lang: str | None = None, fillers: str = "drop") -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _HYPHEN_JOIN.sub("", _EVENT.sub(" ", _TAG.sub(" ", text)))
    text = _ABBR.sub(lambda m: ABBREVIATIONS[m.group(1)], basic(text))
    if fillers == "canon":
        return " ".join("eh" if w in FILLERS else w for w in text.split())
    return " ".join(w for w in text.split() if w not in FILLERS)


_INT = re.compile(r"(?<![\d,.])\d{1,9}(?![\d,.]\d)")


def verbalize_numbers(text: str) -> str:
    """Integers written out as Norwegian (Bokmål) number words: '800' -> 'åtte hundre'. Used only as an extra
    allowed reading of reference and output (score.py), so digits vs words cannot decide a comparison."""
    from num2words import num2words

    return _INT.sub(lambda m: f" {num2words(int(m.group(0)), lang='no')} ", text)


def no_fillers(text: str) -> str:
    return " ".join(w for w in basic(text).split() if w not in FILLERS)


# ------------------------------------------------------------------ Norsk Ordbank variant matching

def _ordbank_dir() -> Path:
    from bench.common import DATA_DIR
    return Path(os.environ.get("NB_ORDBANK_DIR", DATA_DIR / "ordbank"))


_warned = set()


@lru_cache(maxsize=None)
def variant_index(lang: str) -> dict | None:
    """form -> {lemma: frozenset(tags)} for forms with allowed parallel forms; None if tables are missing."""
    path = _ordbank_dir() / f"variants_{lang}.json.gz"
    if not path.exists():
        if lang not in _warned:
            print(f"note: {path} missing; lenient scoring runs without Norsk Ordbank variants "
                  f"(build it with `python -m bench.data --sets ordbank`)", file=sys.stderr)
            _warned.add(lang)
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {w: {lem: frozenset(t) for lem, t in d.items()} for w, d in json.load(f).items()}


@lru_cache(maxsize=None)
def wordforms(lang: str) -> frozenset | None:
    """All normed word forms of one written standard (for adherence statistics in analyze.py)."""
    path = _ordbank_dir() / f"forms_{lang}.json.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return frozenset(json.load(f))


def _core(tags: frozenset) -> frozenset:
    """Readings without the derived participle-adjective forms (radical 'styrka' is also listed as the definite/
    plural participle adjective, conservative 'styrket' is not): compare verbs, nouns, ... on their own forms."""
    core = frozenset(t for t in tags if not t.startswith("adj <perf-part>"))
    return core or tags


def _same_readings(h: str, r: str, index: dict) -> bool:
    a, b = index.get(h), index.get(r)
    if not a or not b:
        return False
    return any(lem in b and _core(a[lem]) == _core(b[lem]) for lem in a)


def _variant(h: str, r: str, index: dict, lang: str, forms) -> bool:
    if _same_readings(h, r, index):
        return True
    for a, b in _WORD_VARIANTS.get(lang, []):
        if {h, r} == {a, b}:
            return True
    for a, b in _PREFIX_VARIANTS.get(lang, []):
        for x, y in ((a, b), (b, a)):
            if h.startswith(x) and h in forms:
                alt = y + h[len(x):]
                if alt in forms and (alt == r or _same_readings(alt, r, index)):
                    return True
    return False


def pair_details(ref: str, hyp: str, lang: str | None, fillers: str = "drop"):
    """(normalised ref, normalised hyp with accepted variants rewritten, [(hyp word, ref word) rewritten])."""
    import jiwer

    r, h = lenient(ref, lang, fillers), lenient(hyp, lang, fillers)
    index = variant_index(lang) if lang in ("nob", "nno") else None
    if not index or not h or not r:
        return r, h, []
    forms = wordforms(lang) or frozenset()
    out = jiwer.process_words(r, h)
    rw, hw = out.references[0], list(out.hypotheses[0])
    done = []
    for ch in out.alignments[0]:
        if ch.type != "substitute":
            continue
        for k, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
            if _variant(hw[j], rw[k], index, lang, forms):
                done.append((hw[j], rw[k]))
                hw[j] = rw[k]
    return r, " ".join(hw), done


def pair_counted(ref: str, hyp: str, lang: str | None, fillers: str = "drop") -> tuple[str, str, int]:
    r, h, done = pair_details(ref, hyp, lang, fillers)
    return r, h, len(done)


def pair(ref: str, hyp: str, lang: str | None) -> tuple[str, str]:
    r, h, _ = pair_details(ref, hyp, lang)
    return r, h


# Spellings Ordbank files under separate lemmas although both are valid in the same written standard.
_PREFIX_VARIANTS = {"nob": [("frem", "fram")], "nno": []}
_WORD_VARIANTS = {"nob": [], "nno": [("vi", "me")]}


NORMALIZERS = {"basic": basic, "no_fillers": no_fillers, "lenient": lenient}
