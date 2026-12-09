"""Text normalisation for WER, applied identically to references and hypotheses.

basic (strict):
  - drop NPSC annotation tags (<ee>, <mm>, ...: a '<', letters, '>') and '*' markers
  - Unicode NFC, lowercase, accent fold é/è/ê -> e (Norwegian 'én' = 'en' in most writing)
  - join digit groups ("10 000" -> "10000")
  - every other non-letter/digit character becomes a space (punctuation, hyphens, quotes)
  - collapse whitespace

lenient (= basic plus):
  - drop filled pauses (eh, øh, mm, ...): verbatim systems write them, most references don't
  - join hyphenated compounds ("e-post" == "epost"; trailing "ulve-" stays "ulve")
  - expand common abbreviations (bl.a., f.eks., ca., osv., nr., kr., %, mill., ...)
  - map officially allowed spelling variants to one form, in both written standards (VARIANTS below):
    Bokmål radical/moderate forms (blei/ble, framtida/framtiden, sjøl/selv), Nynorsk parallel forms
    (ynskje/ønskje/ønske, eit/ett, ...). The list is short and conservative; extend it with care.

Numbers are not verbalised. For NPSC, scoring uses both the verbatim reference (numbers spelled out) and
NPSC's own normalised reference (digits), taking the better match per utterance (see score.py).
"""
from __future__ import annotations

import re
import unicodedata

_TAG = re.compile(r"<[A-Za-zÆØÅæøå_]+>")   # only real tags; a stray "a < b > c" is left alone
_DIGIT_GROUPS = re.compile(r"(?<=\d)[   ](?=\d{3}\b)")
_HYPHEN_JOIN = re.compile(r"(?<=\w)-(?=\w)")
_ACCENTS = str.maketrans({"é": "e", "è": "e", "ê": "e", "ó": "o", "ò": "o", "ô": "o"})

FILLERS = {"eh", "ehm", "eeh", "øh", "øhm", "øøh", "eee", "ee", "hm", "hmm", "mm", "mhm", "ehh", "æh", "æhm"}

# Spelling variants that are officially allowed *within* one written standard. First form = canonical; every
# form in a group is mapped to it, on both reference and hypothesis. Cross-standard pairs (Bokmål "hun" vs
# Nynorsk "ho", "bare"/"berre", "mye"/"mykje") are deliberately absent: writing Bokmål in a Nynorsk transcript
# is an error. Short, conservative, explicit; extend with care and say so when reporting.
_VARIANT_GROUPS = [
    # Bokmål: conservative vs moderate/radical forms
    ("ble", "blei"), ("selv", "sjøl"), ("framtiden", "framtida", "fremtiden", "fremtida"), ("frem", "fram"),
    ("hjem", "heim"), ("sju", "syv"), ("tjue", "tyve"), ("veien", "vegen"), ("vei", "veg"),
    ("boken", "boka"), ("saken", "saka"), ("regjeringen", "regjeringa"), ("årene", "åra"), ("barnene", "barna"),
    # Nynorsk: parallel forms (e/a-infinitive, j-forms, ø/y)
    ("ønskjer", "ønsker", "ynskjer"), ("ønskje", "ønske", "ynskje"), ("trekkje", "trekkja", "trekke", "trekka"),
    ("kome", "koma", "komme"), ("vere", "vera"), ("seie", "seia"), ("gjere", "gjera"), ("høyre", "høyra"),
]
VARIANTS = {v: group[0] for group in _VARIANT_GROUPS for v in group[1:]}


def basic(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _TAG.sub(" ", text).replace("*", " ").lower().translate(_ACCENTS)
    text = _DIGIT_GROUPS.sub("", text)
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return " ".join(text.split())


# Abbreviations as they look after basic() (punctuation -> space), expanded on both sides.
ABBREVIATIONS = {"bl a": "blant annet", "f eks": "for eksempel", "ca": "cirka", "osv": "og så videre",
                 "dvs": "det vil si", "pga": "på grunn av", "mht": "med hensyn til", "nr": "nummer",
                 "kr": "kroner", "pst": "prosent", "mrd": "milliarder", "mill": "millioner"}
_ABBR = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")\b")


def lenient(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").replace("%", " prosent ")
    text = _HYPHEN_JOIN.sub("", _TAG.sub(" ", text))
    text = _ABBR.sub(lambda m: ABBREVIATIONS[m.group(1)], basic(text))
    return " ".join(VARIANTS.get(w, w) for w in text.split() if w not in FILLERS)


def no_fillers(text: str) -> str:
    return " ".join(w for w in basic(text).split() if w not in FILLERS)


NORMALIZERS = {"basic": basic, "no_fillers": no_fillers, "lenient": lenient}
