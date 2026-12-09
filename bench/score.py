"""Score every results/raw/*.jsonl -> results/summary.csv + results/summary.md.

  uv run python -m bench.score
  uv run python -m bench.score --normalizer no_fillers
  uv run python -m bench.score --compare nordlyd-1.7b-ro nb-whisper-large   # paired bootstrap

WER/CER are corpus-level (total edits / total reference words), with 95% bootstrap CIs over utterances.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from bench.common import RAW_DIR, RESULTS_DIR, read_jsonl
from bench.normalize import NORMALIZERS

N_BOOT = 1000


def utt_stats(rows, norm):
    """Per-utterance edit counts so corpus WER and bootstraps are cheap."""
    out = []
    for r in rows:
        ref, hyp = norm(r["ref"]), norm(r.get("hyp") or "")
        rw = ref.split()
        if not rw:
            continue
        if hyp:
            w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
            S, D, I = w.substitutions, w.deletions, w.insertions
            char_edits = c.substitutions + c.deletions + c.insertions
        else:  # empty hypothesis: everything deleted
            S, D, I, char_edits = 0, len(rw), 0, len(ref)
        out.append(dict(id=r["id"], ref_words=len(rw), hyp_words=len(hyp.split()), S=S, D=D, I=I,
                        char_edits=char_edits, ref_chars=len(ref),
                        is_empty=not hyp, truncated=bool(r.get("truncated")),
                        latency_s=r.get("latency_s"), duration=r["duration"]))
    return pd.DataFrame(out)


def corpus_wer(df):
    return (df.S + df.D + df.I).sum() / df.ref_words.sum()


def boot_ci(df, rng, fn=corpus_wer):
    idx = rng.integers(0, len(df), size=(N_BOOT, len(df)))
    edits = (df.S + df.D + df.I).to_numpy()
    words = df.ref_words.to_numpy()
    vals = edits[idx].sum(1) / words[idx].sum(1)
    return np.percentile(vals, [2.5, 97.5])


def parse_name(path: Path):
    parts = path.stem.split("__")
    system, dataset, backend = parts[0], parts[1], parts[2]
    tag = parts[3] if len(parts) > 3 else ""
    return system, dataset, backend, tag


def summarise(norm_name: str, include_tags: bool):
    norm = NORMALIZERS[norm_name]
    rng = np.random.default_rng(0)
    rows = []
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        system, dataset, backend, tag = parse_name(path)
        if tag and not include_tags:
            continue
        df = utt_stats(read_jsonl(path), norm)
        if df.empty:
            continue
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        lo, hi = boot_ci(df, rng)
        lat = df.latency_s.dropna()
        tot_words = df.ref_words.sum()
        rows.append(dict(
            system=system, dataset=dataset, backend=backend, tag=tag, n=len(df),
            wer=100 * corpus_wer(df), wer_lo=100 * lo, wer_hi=100 * hi,
            cer=100 * df.char_edits.sum() / df.ref_chars.sum(),
            sub=100 * df.S.sum() / tot_words, dele=100 * df.D.sum() / tot_words, ins=100 * df.I.sum() / tot_words,
            empty=int(df.is_empty.sum()), truncated=int(df.truncated.sum()),
            # crude "hallucination" flag: hypothesis much longer than reference
            runaway=int(((df.hyp_words > 2 * df.ref_words + 5)).sum()),
            lat_med_ms=1000 * lat.median() if len(lat) else None,
            lat_p90_ms=1000 * lat.quantile(0.9) if len(lat) else None,
            rtf_med=(df.latency_s / df.duration).median() if len(lat) else None,
            rtfx=meta.get("rtfx"), load_s=meta.get("load_s"),
            vram_torch_mb=meta.get("torch_peak_alloc_mb"), vram_nvml_mb=meta.get("nvml_peak_used_mb"),
            gpu=(meta.get("env") or {}).get("gpu"),
        ))
    return pd.DataFrame(rows)


def paired(a: str, b: str, norm_name: str, backend: str, tag: str = "", backend_b: str | None = None):
    norm = NORMALIZERS[norm_name]
    rng = np.random.default_rng(0)
    backend_b = backend_b or backend
    la, lb = (f"{a}/{backend}", f"{b}/{backend_b}") if backend_b != backend else (a, b)
    lines = [f"Paired bootstrap ({N_BOOT}x), WER({la}) - WER({lb}), normalizer={norm_name}"]
    suffix = f"__{backend}" + (f"__{tag}" if tag else "")
    for pa in sorted(RAW_DIR.glob(f"{a}__*{suffix}.jsonl")):
        _, dataset, _, t = parse_name(pa)
        if t != tag:
            continue
        pb = RAW_DIR / pa.name.replace(f"{a}__", f"{b}__", 1).replace(f"__{backend}", f"__{backend_b}", 1)
        if not pb.exists():
            continue
        ra, rb = read_jsonl(pa), read_jsonl(pb)
        hb = {r["id"]: r.get("hyp") for r in rb}
        same = np.mean([r.get("hyp") == hb.get(r["id"]) for r in ra if r["id"] in hb])
        da, db = utt_stats(ra, norm), utt_stats(rb, norm)
        m = da.merge(db, on="id", suffixes=("_a", "_b"))
        ea, eb = (m.S_a + m.D_a + m.I_a).to_numpy(), (m.S_b + m.D_b + m.I_b).to_numpy()
        w = m.ref_words_a.to_numpy()
        idx = rng.integers(0, len(m), size=(N_BOOT, len(m)))
        diff = 100 * (ea[idx].sum(1) - eb[idx].sum(1)) / w[idx].sum(1)
        point = 100 * (ea.sum() - eb.sum()) / w.sum()
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p_better = (diff < 0).mean()
        lines.append(f"  {dataset:10s} n={len(m):4d}  diff={point:+.2f} pp  95% CI [{lo:+.2f}, {hi:+.2f}]  "
                     f"P(A better)={p_better:.3f}  identical hyps={100 * same:.0f}%")
    return "\n".join(lines)


def to_markdown(df: pd.DataFrame, norm_name: str) -> str:
    out = [f"# Results (normalizer: `{norm_name}`)\n"]
    tf = df[df.backend == "transformers"]
    if not tf.empty:
        piv = tf.assign(cell=tf.apply(lambda r: f"{r.wer:.2f} [{r.wer_lo:.1f}–{r.wer_hi:.1f}]", axis=1)) \
            .pivot_table(index="system", columns="dataset", values="cell", aggfunc="first")
        out += ["## WER % (95% CI), batch size 1, transformers\n", piv.to_markdown(), ""]
        piv = tf.pivot_table(index="system", columns="dataset", values="cer").round(2)
        out += ["## CER %\n", piv.to_markdown(), ""]
        cols = ["system", "dataset", "n", "sub", "dele", "ins", "empty", "truncated", "runaway"]
        out += ["## Error breakdown (% of ref words) and failure counts\n",
                tf[cols].round(2).to_markdown(index=False), ""]
        sp = tf.groupby("system").agg(lat_med_ms=("lat_med_ms", "median"), lat_p90_ms=("lat_p90_ms", "median"),
                                      rtf_med=("rtf_med", "median"), load_s=("load_s", "first"),
                                      vram_torch_mb=("vram_torch_mb", "max"), vram_nvml_mb=("vram_nvml_mb", "max"))
        out += ["## Speed at batch size 1 (median over datasets)\n", sp.round(3).to_markdown(), ""]
    other = df[df.backend != "transformers"]
    if not other.empty:
        out += ["## Other backends / batch sizes\n",
                other[["system", "dataset", "backend", "n", "wer", "rtfx", "vram_nvml_mb"]].round(2).to_markdown(index=False), ""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--normalizer", choices=list(NORMALIZERS), default="basic")
    p.add_argument("--include-tags", action="store_true", help="include tagged runs (e.g. smoke)")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    p.add_argument("--backend", default="transformers", help="backend for --compare")
    p.add_argument("--backend-b", default=None, help="backend for B in --compare (default: same as --backend)")
    p.add_argument("--tag", default="", help="run tag for --compare")
    a = p.parse_args()
    if a.compare:
        print(paired(*a.compare, a.normalizer, a.backend, a.tag, a.backend_b))
        return
    df = summarise(a.normalizer, a.include_tags)
    if df.empty:
        raise SystemExit(f"no results in {RAW_DIR}")
    suffix = "" if a.normalizer == "basic" else f"_{a.normalizer}"
    df.to_csv(RESULTS_DIR / f"summary{suffix}.csv", index=False)
    md = to_markdown(df, a.normalizer)
    (RESULTS_DIR / f"summary{suffix}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
