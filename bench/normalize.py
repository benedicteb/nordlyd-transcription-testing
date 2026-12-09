"""Text normalisation for WER. Deliberately simple and symmetric (applied to ref and hyp alike).

  - drop NPSC annotation tags (<ee>, <mm>, <qq>, ...) and '*' markers
  - lowercase
  - every character that is not a letter or digit becomes a space (punctuation, hyphens, quotes)
  - collapse whitespace

Numbers are NOT verbalised: "2017" vs "totusenogsytten" counts as an error. Raw outputs are kept,
so you can rescore with a different normaliser (see score.py --normalizer).
"""
from __future__ import annotations

import re
import unicodedata

_TAG = re.compile(r"<[^>]*>")


def basic(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _TAG.sub(" ", text).replace("*", " ").lower()
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return " ".join(text.split())


# Common filled pauses that verbatim models may emit but that are not in every reference.
_FILLERS = {"eh", "ehm", "øh", "øhm", "eee", "ee", "hm", "hmm", "mm", "mhm"}


def no_fillers(text: str) -> str:
    return " ".join(w for w in basic(text).split() if w not in _FILLERS)


NORMALIZERS = {"basic": basic, "no_fillers": no_fillers}
