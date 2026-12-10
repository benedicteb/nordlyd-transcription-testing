"""Self-tests for the scoring rules (run in `run_all.sh smoke`; needs the Norsk Ordbank tables from bench.data).

  uv run python -m bench.selftest
"""
from __future__ import annotations

import sys

from bench.normalize import basic, lenient, pair, variant_index

# (lang, reference, hypothesis): must MATCH after lenient scoring (officially allowed parallel forms)
ACCEPT = [
    ("nob", "ellers så styrka det oss", "ellers så styrket det oss"),
    ("nob", "han blei syk", "han ble syk"),
    ("nob", "boka ligger der", "boken ligger der"),
    ("nob", "i framtida", "i fremtiden"),
    ("nno", "eg vil trekkja fram", "eg vil trekkje fram"),
    ("nno", "me gjorde det", "vi gjorde det"),
    ("nob", "10.000 kroner og 1 % av dem", "10 000 kr og 1 prosent av dem"),
]
# must stay ERRORS (different inflection, homograph, or the other written standard)
REJECT = [
    ("nob", "huset er stort", "huset er stor"), ("nob", "et hus", "en hus"), ("nob", "det er mitt", "det er min"),
    ("nob", "noe annet", "noen annet"), ("nob", "men det", "mener det"), ("nob", "like godt", "liker godt"),
    ("nob", "ett eksempel", "ett eksempler"), ("nno", "han var heime", "han vart heime"),
    ("nno", "kom for seint", "kom fort seint"), ("nno", "ein god dag", "ein gode dag"),
    ("nno", "ny bil", "nye bil"), ("nno", "eit år", "eit åra"), ("nno", "ei sak", "ei saka"),
    ("nno", "han kom heim", "han kom hjem"), ("nno", "det gjekk bra", "det gikk bra"),
    ("nno", "eg og òg", "eg og og"),
]


def main():
    fails = []
    if variant_index("nob") is None or variant_index("nno") is None:
        sys.exit("selftest: Norsk Ordbank tables missing (run `python -m bench.data --sets ordbank`)")
    for lang, ref, hyp in ACCEPT:
        r, h = pair(ref, hyp, lang)
        if r != h:
            fails.append(f"should match [{lang}] {ref!r} ~ {hyp!r}: {r!r} vs {h!r}")
    for lang, ref, hyp in REJECT:
        r, h = pair(ref, hyp, lang)
        if r == h:
            fails.append(f"should stay an error [{lang}] {ref!r} vs {hyp!r}")
    checks = [
        (basic("%eee så velkommen %heh."), "så velkommen"),
        (basic("i 2017 200 personar"), "i 2017 200 personar"),
        (basic("a < b > c"), "a b c"),
        (lenient("ehm det var emm bra"), "det var bra"),
        (lenient("ehm det var emm bra", fillers="canon"), "eh det var eh bra"),
    ]
    from bench.score import dedup
    checks.append((dedup("for de som for de som ja de som"), "for de som ja de som"))
    for got, want in checks:
        if got != want:
            fails.append(f"normaliser: got {got!r}, want {want!r}")
    for f in fails:
        print("FAIL", f)
    n = len(ACCEPT) + len(REJECT) + len(checks)
    print(f"selftest: {n - len(fails)}/{n} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
