"""Figures from results/summary.csv and results/speed.jsonl -> results/figures/*.png (+ .svg).

  uv run python -m bench.plots
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from bench.common import PARAMS_M, RESULTS_DIR, SYSTEMS  # noqa: E402

FIG = RESULTS_DIR / "figures"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
# Reference categorical palette, slots 1-3. With up to 15 systems, colour encodes the *family*
# (identity stays readable because every bar/line/point is labelled by name); hatching = verbatim mode.
FAMILY_COLOR = {"nordlyd": "#257de0", "whisper": "#f47230", "openai": "#00b894", "qwen": "#f2a600"}
FAMILY_LABEL = {"nordlyd": "Nordlyd (Dec 2026 preview)", "whisper": "NB-Whisper", "openai": "OpenAI Whisper",
                "qwen": "Qwen3-ASR (base)"}
ORDER = ["nordlyd-1.7b-ro", "nordlyd-1.7b-ro-beam5", "nordlyd-1.7b-vb", "nordlyd-0.6b-ro", "nordlyd-0.6b-vb",
         "qwen3-asr-1.7b", "qwen3-asr-0.6b", "nb-whisper-large-beam5", "whisper-large-v3-beam5",
         "nb-whisper-large", "nb-whisper-large-verbatim", "nb-whisper-large-distil-turbo-beta",
         "nb-whisper-medium", "nb-whisper-small", "nb-whisper-base", "nb-whisper-tiny",
         "whisper-large-v3", "whisper-large-v3-turbo"]
# within a family, line style separates sizes on line charts (largest = solid)
DASHES = ["-", (0, (5, 2)), (0, (2, 2)), (0, (6, 2, 1, 2)), (0, (1, 1)), (0, (8, 3))]
SHORT = {"nb-whisper-large-distil-turbo-beta": "nb-whisper-turbo", "nb-whisper-large-verbatim": "nb-whisper-large-vb"}
DATASET_LABEL = {"fleurs_nb": "FLEURS (Bokmål, read)", "samtale_nb": "NB Samtale (Bokmål, spont., no overlap)",
                 "samtale_nn": "NB Samtale (Nynorsk, spont., no overlap)", "npsc_nb": "NPSC (Bokmål, parliament)",
                 "npsc_nn": "NPSC (Nynorsk, parliament)", "nst": "NST (Bokmål, read, close/distant mic)"}
HEADLINE = ["fleurs_nb", "samtale_nb", "samtale_nn"]
SECONDARY = ["npsc_nb", "npsc_nn", "nst"]


def ordered(present) -> list[str]:
    present = list(dict.fromkeys(present))
    return [s for s in ORDER if s in present] + sorted(s for s in present if s not in ORDER)


def family(system: str) -> str:
    spec = SYSTEMS.get(system.split(" (")[0], {})
    return spec.get("family", spec.get("kind", "whisper"))


def color(system):
    return FAMILY_COLOR.get(family(system), "#999999")


def short(system):
    return SHORT.get(system, system)


def is_verbatim(system):
    return system.endswith("-vb") or system.endswith("-verbatim")


def dash(system, systems):
    same = [s for s in systems if family(s) == family(system)]
    return DASHES[same.index(system) % len(DASHES)]


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_labels(ax, items, min_gap_px=13):
    """Direct labels at line ends, pushed apart vertically so they never overlap. items = [(x, y, text)]."""
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    pts = sorted(((ax.transData.transform((x, y))[1], x, y, t) for x, y, t in items), key=lambda p: p[0])
    placed = []
    for py, x, y, t in pts:
        target = py if not placed else max(py, placed[-1] + min_gap_px)
        placed.append(target)
        dy_pt = (target - py) * 72 / fig.dpi
        ax.annotate(t, (x, y), xytext=(6, dy_pt), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def wer_panels(df, sets=HEADLINE, name="wer_headline", subtitle="headline sets"):
    tf = df[(df.backend == "transformers") & (df.tag.fillna("") == "")]
    datasets = [d for d in sets if d in set(tf.dataset)]
    tf = tf[tf.dataset.isin(datasets)]
    systems = ordered(tf.system)
    if not datasets or not systems:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 0.45 * len(systems) + 1.4),
                             sharey=True, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        sub = tf[tf.dataset == d].set_index("system")
        for i, s in enumerate(systems):
            if s not in sub.index:
                continue
            r = sub.loc[s]
            hatch = "////" if is_verbatim(s) else None
            ax.barh(i, r.wer, height=0.62, color=color(s), hatch=hatch, edgecolor=SURFACE, linewidth=2)
            ax.errorbar(r.wer, i, xerr=[[r.wer - r.wer_lo], [r.wer_hi - r.wer]], fmt="none",
                        ecolor=TEXT2, elinewidth=1, capsize=2)
            ax.text(r.wer_hi + 0.3, i, f"{r.wer:.1f}", va="center", fontsize=8.5, color=TEXT)
        ax.set_title(DATASET_LABEL[d], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("WER % (lower is better)", fontsize=9, color=TEXT2)
        ax.set_xlim(0, tf[tf.dataset.isin(datasets)].wer_hi.max() * 1.15)
    axes[0][0].set_yticks(range(len(systems)), [short(s) for s in systems], fontsize=9, color=TEXT)
    axes[0][0].invert_yaxis()
    from matplotlib.patches import Patch
    present = {family(x) for x in systems}
    handles = [Patch(color=c, label=FAMILY_LABEL[f]) for f, c in FAMILY_COLOR.items() if f in present] + \
        [Patch(facecolor="white", edgecolor=TEXT2, hatch="////", label="verbatim mode")]
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT,
               bbox_to_anchor=(0.01, -0.16))
    fig.suptitle(f"Word error rate, {subtitle} (lenient scoring, each system vs its own transcription style, "
                 "95% cluster-bootstrap CI)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, name)


def line_chart(sp, y, ylabel, title, name, logy=False):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    style_axes(ax)
    systems = ordered(sp.system)
    labels = []
    for s in systems:
        g = sp[sp.system == s].sort_values("duration")
        ax.plot(g.duration, g[y], color=color(s), linewidth=2, linestyle=dash(s, systems), marker="o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=short(s))
        last = g.iloc[-1]
        labels.append((last.duration, last[y], short(s)))
    from matplotlib.ticker import FuncFormatter, NullFormatter

    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.set_xscale("log")
    ticks = sorted({round(d) for d in sp.duration})
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="minor", colors=GRID)
    ax.set_xlabel("audio length (s, log scale)", fontsize=9, color=TEXT2)
    end_labels(ax, labels)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    save(fig, name)


def speed_charts():
    path = RESULTS_DIR / "speed.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    sp = pd.DataFrame([r for r in rows if "error" not in r])
    if sp.empty:
        return
    if "backend" not in sp:
        sp["backend"] = "transformers"
    sp["backend"] = sp.backend.fillna("transformers")
    sp["peak_gb"] = sp.nvml_peak_used_mb / 1024   # same metric for every engine (whole-device usage)
    # one point per (system, engine, target length): mean over the concatenation variants
    sp = (sp.groupby(["system", "backend", "target_s"], as_index=False)
          .agg(duration=("duration", "mean"), lat_med_s=("lat_med_s", "median"), wer=("wer", "mean"),
               peak_gb=("peak_gb", "max")))
    sp["system"] = sp.system + sp.backend.map(lambda b: "" if b == "transformers" else f" ({b})")
    sp["lat_ms"] = sp.lat_med_s * 1000
    line_chart(sp, "lat_ms", "latency, ms (log scale)", "Transcription latency vs audio length (RTX 4090, batch 1)",
               "latency_vs_length", logy=True)
    line_chart(sp, "wer", "WER % (lenient, mean of 3 concatenations)",
               "Long-form accuracy: concatenated FLEURS clips", "longform_wer")
    line_chart(sp, "peak_gb", "peak GPU memory in use, GiB (NVML, whole device)",
               "Peak GPU memory vs audio length (batch 1; vLLM = its reserved pool)", "vram_vs_length")


def throughput_charts(df):
    fl = df[(df.dataset == "fleurs_nb") & (df.tag.fillna("") == "")].copy()
    if fl.empty or fl.rtfx.isna().all():
        return
    fl = fl[~fl.backend.str.contains("kw")]
    fl["bs"] = fl.backend.str.extract(r"_bs(\d+)").astype(float).fillna(1)
    fl.loc[fl.backend == "vllm", "bs"] = 32.0   # vLLM: continuous batching with max_num_seqs=32
    fl["engine"] = fl.backend.str.replace(r"_bs\d+", "", regex=True)
    lines = fl[fl.engine.isin(["transformers", "ct2"])].copy()
    lines["label"] = lines.system + lines.engine.map(lambda e: "" if e == "transformers" else " (ct2)")
    sweeps = [s for s in ordered(lines.label) if (lines.label == s).sum() >= 2]
    if not sweeps and (fl.engine == "vllm").sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    style_axes(ax)
    tp_labels = []
    for s in sweeps:
        g = lines[lines.label == s].sort_values("bs")
        ax.plot(g.bs, g.rtfx, color=color(s), linewidth=2, linestyle=":" if "(ct2)" in s else dash(s, sweeps),
                marker="s" if "(ct2)" in s else "o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=short(s))
        tp_labels.append((g.bs.iloc[-1], g.rtfx.iloc[-1], short(s)))
    for _, r in fl[fl.engine == "vllm"].iterrows():
        ax.scatter([r.bs], [r.rtfx], marker="D", s=70, color=color(r.system), edgecolor=TEXT, linewidth=1,
                   zorder=3, label=f"{short(r.system)} (vLLM, all requests at once)")
        ax.annotate(f"{short(r.system)} vLLM", (r.bs, r.rtfx), xytext=(6, 6), textcoords="offset points",
                    fontsize=8.5, color=TEXT)
    ax.set_xscale("log", base=2)
    end_labels(ax, tp_labels)
    ax.set_xlabel("batch size (log2). Dotted = CTranslate2. Diamonds = vLLM (continuous batching, max 32 in flight)",
                  fontsize=9, color=TEXT2)
    ax.set_ylabel("throughput, seconds of audio per second (RTFx)", fontsize=9, color=TEXT2)
    ax.set_title("Throughput on FLEURS test (74.8 min audio), RTX 4090", fontsize=11, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    save(fig, "throughput")


def tradeoff(df, x, xlabel, title, name):
    """WER vs model size or latency, one panel per test set. Reading-optimised/default systems only
    (verbatim variants answer a different question). Whisper ladder is connected in size order."""
    tf = df[(df.backend == "transformers") & (df.tag.fillna("") == "")].copy()
    # greedy size curve + the beam-5 Whisper points (the recommended decoding) as separate markers; Nordlyd greedy
    tf = tf[~tf.system.map(is_verbatim) & ~tf.system.str.startswith("nordlyd-1.7b-ro-")
            & ~tf.system.str.contains("-da$|-no$", regex=True)]
    tf["params_m"] = tf.system.map(lambda s: PARAMS_M.get(SYSTEMS.get(s, {}).get("model")))
    tf = tf.dropna(subset=[x])
    datasets = [d for d in HEADLINE if d in set(tf.dataset)]
    if not datasets or tf.empty:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.4 * len(datasets), 4), squeeze=False)
    for ax, d in zip(axes[0], datasets):
        style_axes(ax)
        sub = tf[tf.dataset == d]
        for fam, c in FAMILY_COLOR.items():
            g = sub[sub.system.map(family) == fam].sort_values("params_m")
            if g.empty:
                continue
            if fam in ("whisper", "openai"):  # the greedy size ladder as a line (turbo, beam 5: unconnected)
                lad = g[~g.system.str.contains("turbo|beam")]
                ax.plot(lad[x], lad.wer, color=c, linewidth=2, zorder=2)
            ax.errorbar(g[x], g.wer, yerr=[g.wer - g.wer_lo, g.wer_hi - g.wer], fmt="none", ecolor=c,
                        elinewidth=1, alpha=0.6, zorder=2)
            beam = g.system.str.contains("beam5")
            ax.scatter(g[x][~beam], g.wer[~beam], s=64, color=c, edgecolor=SURFACE, linewidth=2, zorder=3,
                       marker="D" if fam == "nordlyd" else "o", label=FAMILY_LABEL[fam])
            if beam.any():
                ax.scatter(g[x][beam], g.wer[beam], s=70, facecolor=SURFACE, edgecolor=c, linewidth=2, zorder=3,
                           marker="o", label=f"{FAMILY_LABEL[fam]}, beam 5")
            for _, r in g.iterrows():
                lbl = short(r.system).replace("nb-whisper-", "").replace("whisper-", "").replace("-ro", "")
                ax.annotate(lbl, (r[x], r.wer), xytext=(5, 4), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_xscale("log")
        from matplotlib.ticker import FuncFormatter, NullFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, sub.wer_hi.max() * 1.15 if sub.wer_hi.notna().any() else None)
        ax.set_title(DATASET_LABEL[d], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    axes[0][0].set_ylabel("WER % (lower is better)", fontsize=9, color=TEXT2)
    axes[0][0].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, name)


def bar_chart(df, value, lo, hi, xlabel, title, name, note=""):
    systems = ordered(df.system)
    if not systems:
        return
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(systems) + 1.3))
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    sub = df.set_index("system")
    for i, s in enumerate(systems):
        r = sub.loc[s]
        ax.barh(i, r[value], height=0.62, color=color(s), edgecolor=SURFACE, linewidth=2)
        if lo:
            ax.errorbar(r[value], i, xerr=[[r[value] - r[lo]], [r[hi] - r[value]]], fmt="none", ecolor=TEXT2,
                        elinewidth=1, capsize=2)
        ax.text((r[hi] if lo else r[value]) + 0.01 * max(df[value].max(), 1), i, f"{r[value]:.1f}", va="center",
                fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(systems)), [short(s) for s in systems], fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    if note:
        fig.text(0.01, -0.02, note, fontsize=8, color=TEXT2, ha="left", va="top")
    fig.tight_layout()
    save(fig, name)


def robustness_chart():
    path = RESULTS_DIR / "robustness.csv"
    if not path.exists() or path.stat().st_size < 10:
        return
    rob = pd.read_csv(path)
    if rob.empty or "noise" not in rob:
        return
    noises = [n for n in ("music", "noise", "babble") if n in set(rob.noise)]
    fig, axes = plt.subplots(1, len(noises), figsize=(4.4 * len(noises), 4), sharey=True, squeeze=False)
    systems = ordered(rob.system)
    for ax, noise in zip(axes[0], noises):
        style_axes(ax)
        labels = []
        for s in systems:
            g = rob[(rob.system == s) & (rob.noise == noise)].sort_values("snr_db", ascending=False)
            clean = rob[(rob.system == s) & (rob.noise == "clean")]
            if g.empty:
                continue
            xs = ([30] if not clean.empty else []) + list(g.snr_db)
            ys = (list(clean.wer) if not clean.empty else []) + list(g.wer)
            ax.plot(xs, ys, color=color(s), linewidth=2, linestyle=dash(s, systems), marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=short(s))
            labels.append((xs[-1], ys[-1], short(s)))
        ax.set_xticks([30, 20, 10, 5, 0], ["clean", "20", "10", "5", "0"])
        ax.invert_xaxis()
        ax.set_xlabel("SNR, dB (lower = louder interference)", fontsize=9, color=TEXT2)
        ax.set_title({"music": "MUSAN music", "noise": "MUSAN noise", "babble": "English babble (3 voices)"}[noise],
                     fontsize=10, color=TEXT, loc="left")
        end_labels(ax, labels)
    axes[0][0].set_ylabel("WER % (lenient)", fontsize=9, color=TEXT2)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.suptitle("Robustness: 120 FLEURS sentences with interference", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, "robustness_snr")


def main():
    csv = RESULTS_DIR / "summary.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        df = df[df.tag.fillna("") == ""]
        tr = df[(df.dataset == "fleurs_nb2en") & (df.backend == "transformers")]
        if not tr.empty:
            bar_chart(tr, "chrf", "chrf_lo", "chrf_hi", "chrF++ vs English reference (higher is better)",
                      "Speech translation: Norwegian audio → English text (FLEURS)", "translation_chrf",
                      "Nordlyd: target_lang eng. Whisper: task=translate (NB-Whisper and turbo may answer in Norwegian).")
        pr = df[(df.dataset == "noise_probe") & (df.backend == "transformers")]
        if not pr.empty:
            bar_chart(pr, "clips_with_output_pct", None, None, "% of non-speech clips with any output (lower is better)",
                      "Hallucination on silence and noise (96 synthetic clips)", "hallucination_noise_probe")
        df = df[df.base_dataset.isin(HEADLINE + SECONDARY) & df.matched_style.fillna(True).astype(bool)].copy()
        # NB Samtale without overlapping speech (as in the primary comparisons); other sets: all utterances
        is_samtale = df.base_dataset.str.startswith("samtale")
        df = df[(is_samtale & (df.subset == "nooverlap")) | (~is_samtale & (df.subset.fillna("all") == "all"))]
        df["dataset"] = df.base_dataset   # each system against its own style (orthographic / verbatim)
        # headline accuracy = lenient scoring (see score.py)
        df["wer"], df["wer_lo"], df["wer_hi"] = df.wer_lenient, df.wer_lenient_lo, df.wer_lenient_hi
        wer_panels(df)
        wer_panels(df, SECONDARY, "wer_secondary", "in-domain (NPSC, plausibly seen in training) and NST anchor")
        tradeoff(df, "params_m", "parameters, millions (log scale)",
                 "Accuracy vs model size (reading-optimised / default modes)", "wer_vs_size")
        tradeoff(df, "lat_med_ms", "median latency per clip, ms (log scale, RTX 4090, batch 1)",
                 "Accuracy vs speed", "wer_vs_latency")
        throughput_charts(df)
    robustness_chart()
    speed_charts()


if __name__ == "__main__":
    main()
