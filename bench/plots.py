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
FAMILY_COLOR = {"nordlyd": "#257de0", "whisper": "#f47230", "openai": "#00b894"}
FAMILY_LABEL = {"nordlyd": "Nordlyd (Dec 2026 preview)", "whisper": "NB-Whisper", "openai": "OpenAI Whisper"}
ORDER = ["nordlyd-1.7b-ro", "nordlyd-1.7b-vb", "nordlyd-0.6b-ro", "nordlyd-0.6b-vb",
         "nb-whisper-large", "nb-whisper-large-verbatim", "nb-whisper-large-distil-turbo-beta",
         "nb-whisper-medium", "nb-whisper-small", "nb-whisper-base", "nb-whisper-tiny",
         "whisper-large-v3", "whisper-large-v3-turbo"]
# within a family, line style separates sizes on line charts (largest = solid)
DASHES = ["-", (0, (5, 2)), (0, (2, 2)), (0, (6, 2, 1, 2)), (0, (1, 1)), (0, (8, 3))]
SHORT = {"nb-whisper-large-distil-turbo-beta": "nb-whisper-turbo", "nb-whisper-large-verbatim": "nb-whisper-large-vb"}
DATASET_LABEL = {"fleurs_nb": "FLEURS (Bokmål, read)", "npsc_nb": "NPSC (Bokmål, parliament)",
                 "npsc_nn": "NPSC (Nynorsk, parliament)"}


def ordered(present) -> list[str]:
    present = list(dict.fromkeys(present))
    return [s for s in ORDER if s in present] + sorted(s for s in present if s not in ORDER)


def family(system: str) -> str:
    spec = SYSTEMS.get(system, {})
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


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def wer_panels(df):
    tf = df[(df.backend == "transformers") & (df.tag.fillna("") == "")]
    datasets = [d for d in DATASET_LABEL if d in set(tf.dataset)]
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
    handles = [Patch(color=c, label=FAMILY_LABEL[f]) for f, c in FAMILY_COLOR.items()] + \
        [Patch(facecolor="white", edgecolor=TEXT2, hatch="////", label="verbatim mode")]
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT,
               bbox_to_anchor=(0.01, -0.06))
    fig.suptitle("Word error rate by test set (greedy, batch 1, 95% bootstrap CI)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, "wer_by_dataset")


def line_chart(sp, y, ylabel, title, name, logy=False):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    style_axes(ax)
    systems = ordered(sp.system)
    for s in systems:
        g = sp[sp.system == s].sort_values("duration")
        ax.plot(g.duration, g[y], color=color(s), linewidth=2, linestyle=dash(s, systems), marker="o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=short(s))
        last = g.iloc[-1]
        ax.annotate(short(s), (last.duration, last[y]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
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
    # keep the latest measurement per (system, target)
    sp = sp.drop_duplicates(["system", "target_s"], keep="last")
    sp["lat_ms"] = sp.lat_med_s * 1000
    sp["peak_gb"] = sp.torch_peak_alloc_mb / 1024
    line_chart(sp, "lat_ms", "latency, ms (log scale)", "Transcription latency vs audio length (RTX 4090, batch 1)",
               "latency_vs_length", logy=True)
    line_chart(sp, "wer", "WER %", "Long-form accuracy: concatenated FLEURS clips", "longform_wer")
    line_chart(sp, "peak_gb", "peak allocated VRAM, GiB", "Peak GPU memory vs audio length (bf16, batch 1)",
               "vram_vs_length")


def throughput_charts(df):
    fl = df[(df.dataset == "fleurs_nb") & (df.tag.fillna("") == "")].copy()
    if fl.empty or fl.rtfx.isna().all():
        return
    fl["bs"] = fl.backend.str.extract(r"_bs(\d+)").astype(float).fillna(1)
    fl["engine"] = fl.backend.str.replace(r"_bs\d+", "", regex=True)
    tf = fl[fl.engine == "transformers"]
    sweeps = [s for s in ordered(tf.system) if (tf.system == s).sum() >= 2]
    if not sweeps and (fl.engine == "vllm").sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    style_axes(ax)
    for s in sweeps:
        g = tf[tf.system == s].sort_values("bs")
        ax.plot(g.bs, g.rtfx, color=color(s), linewidth=2, linestyle=dash(s, sweeps), marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{short(s)} (transformers)")
        ax.annotate(short(s), (g.bs.iloc[-1], g.rtfx.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    for _, r in fl[fl.engine == "vllm"].iterrows():
        ax.scatter([r.bs], [r.rtfx], marker="D", s=70, color=color(r.system), edgecolor=TEXT, linewidth=1,
                   zorder=3, label=f"{short(r.system)} (vLLM, all requests at once)")
        ax.annotate(f"{short(r.system)} vLLM", (r.bs, r.rtfx), xytext=(6, 6), textcoords="offset points",
                    fontsize=8.5, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size (log2); vLLM plotted at its request count", fontsize=9, color=TEXT2)
    ax.set_ylabel("throughput, seconds of audio per second (RTFx)", fontsize=9, color=TEXT2)
    ax.set_title("Throughput on FLEURS test (74.8 min audio), RTX 4090", fontsize=11, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    save(fig, "throughput")


def tradeoff(df, x, xlabel, title, name):
    """WER vs model size or latency, one panel per test set. Reading-optimised/default systems only
    (verbatim variants answer a different question). Whisper ladder is connected in size order."""
    tf = df[(df.backend == "transformers") & (df.tag.fillna("") == "")].copy()
    tf = tf[~tf.system.map(is_verbatim)]
    tf["params_m"] = tf.system.map(lambda s: PARAMS_M.get(SYSTEMS.get(s, {}).get("model")))
    tf = tf.dropna(subset=[x])
    datasets = [d for d in DATASET_LABEL if d in set(tf.dataset)]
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
            if fam == "whisper":  # the size ladder as a line (turbo is a branch, plotted unconnected)
                lad = g[~g.system.str.contains("turbo")]
                ax.plot(lad[x], lad.wer, color=c, linewidth=2, zorder=2)
            ax.errorbar(g[x], g.wer, yerr=[g.wer - g.wer_lo, g.wer_hi - g.wer], fmt="none", ecolor=c,
                        elinewidth=1, alpha=0.6, zorder=2)
            ax.scatter(g[x], g.wer, s=64, color=c, edgecolor=SURFACE, linewidth=2, zorder=3,
                       marker="D" if fam == "nordlyd" else "o", label=FAMILY_LABEL[fam])
            for _, r in g.iterrows():
                lbl = short(r.system).replace("nb-whisper-", "").replace("whisper-", "").replace("-ro", "")
                ax.annotate(lbl, (r[x], r.wer), xytext=(5, 4), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_xscale("log")
        from matplotlib.ticker import FuncFormatter, NullFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(bottom=0)
        ax.set_title(DATASET_LABEL[d], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    axes[0][0].set_ylabel("WER % (lower is better)", fontsize=9, color=TEXT2)
    axes[0][0].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, name)


def main():
    csv = RESULTS_DIR / "summary.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        wer_panels(df)
        tradeoff(df, "params_m", "parameters, millions (log scale)",
                 "Accuracy vs model size (reading-optimised / default modes)", "wer_vs_size")
        tradeoff(df, "lat_med_ms", "median latency per clip, ms (log scale, RTX 4090, batch 1)",
                 "Accuracy vs speed", "wer_vs_latency")
        throughput_charts(df)
    speed_charts()


if __name__ == "__main__":
    main()
