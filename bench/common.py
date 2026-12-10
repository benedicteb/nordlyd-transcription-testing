"""Shared paths, system registry and helpers."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("NB_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("NB_RESULTS_DIR", ROOT / "results"))
RAW_DIR = RESULTS_DIR / "raw"

# Speech recognition sets, scored with WER/CER (score.py). Roles:
# Main sets. FLEURS: public read sentences (FLoRes text; few readers). NB Samtale: spontaneous, but NB-anchored
# (its test speakers and recordings also occur in its train split; references corrected from NB ASR drafts).
HEADLINE_SETS = ["fleurs_nb", "samtale_nb", "samtale_nn"]
INDOMAIN_SETS = ["npsc_nb", "npsc_nn"]                      # parliament; plausibly seen by both NB families
ANCHOR_SETS = ["nst"]                                       # NB reports NST numbers on its cards
ROBUSTNESS_SETS = ["fleurs_noisy", "fleurs_padded", "channel"]  # interference; long silences; codecs/reverb
CONTINUATION_SETS = ["fleurs_trunc", "samtale_trunc"]       # cut clips: does the decoder continue the text?
ASR_SETS = HEADLINE_SETS + INDOMAIN_SETS + ANCHOR_SETS + ROBUSTNESS_SETS + CONTINUATION_SETS
TRANSLATION_SETS = ["fleurs_nb2en"]                          # Norwegian speech -> English text (chrF/BLEU)
PROBE_SETS = ["noise_probe"]                                 # no speech: every output word is a hallucination
DATASETS = ASR_SETS + TRANSLATION_SETS + PROBE_SETS

# Pinned model revisions (as of 2026-12-09) so results are reproducible.
MODELS = {
    "nordlyd-1.7b": ("NbAiLab/nordlyd-asr-qwen17B-dec26preview", "118c1229cbb46bb94ea4dc9e7eac3bbddf1f257f"),
    "nordlyd-0.6b": ("NbAiLab/nordlyd-asr-qwen06B-dec26preview", "7d7ee1c93a052b4e4edfb3e0b4f54601e9711d06"),
    # The base checkpoints Nordlyd starts from (control: architecture vs NB's data/recipe).
    "qwen3-asr-1.7b": ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5"),
    "qwen3-asr-0.6b": ("Qwen/Qwen3-ASR-0.6B", "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"),
    "nb-whisper-large": ("NbAiLab/nb-whisper-large", "8c6249fdeeb4dcd05e5735a4c39640607eb6e4ac"),
    "nb-whisper-large-verbatim": ("NbAiLab/nb-whisper-large-verbatim", "9e28cb1f991aa065040a25017c37ba25be47746a"),
    "nb-whisper-large-distil-turbo-beta": ("NbAiLab/nb-whisper-large-distil-turbo-beta",
                                           "5f3a904a7ff82fbf3de5c48d59edf9c59b820773"),
    "nb-whisper-medium": ("NbAiLab/nb-whisper-medium", "0ed074d5985bd56ca4140159a9dbffbc3fb5117e"),
    "nb-whisper-small": ("NbAiLab/nb-whisper-small", "e9bb5cb83cb74c96239fd506163aa97cff2fce4c"),
    "nb-whisper-base": ("NbAiLab/nb-whisper-base", "2ab372b6baa181a22f54f18030cae3703402c59e"),
    "nb-whisper-tiny": ("NbAiLab/nb-whisper-tiny", "8b38492d0e4111d5d6ad825e979cb082a2da013a"),
    # Original multilingual OpenAI Whisper, as the not-Norwegian-specialised baseline.
    "whisper-large-v3": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
    "whisper-large-v3-turbo": ("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"),
}

# Parameter counts (safetensors metadata on the Hub; Qwen3-ASR/Nordlyd include their audio encoder).
PARAMS_M = {
    "nordlyd-1.7b": 2038, "nordlyd-0.6b": 782, "qwen3-asr-1.7b": 2349, "qwen3-asr-0.6b": 938,
    "nb-whisper-large": 1543, "nb-whisper-large-verbatim": 1543, "nb-whisper-large-distil-turbo-beta": 756,
    "nb-whisper-medium": 764, "nb-whisper-small": 242, "nb-whisper-base": 73, "nb-whisper-tiny": 38,
    "whisper-large-v3": 1543, "whisper-large-v3-turbo": 809,
}

# A "system" = model + decoding settings. Name format is what appears in tables/plots.
#   kind:     nordlyd | whisper | whisper_prod | qwen  (which loader)
#   family:   for plots and grouping (default = kind; OpenAI Whisper = "openai")
#   style:    Nordlyd only: reading_optimised | verbatim. Decides which reference style it is compared against.
#   beams:    beam width (default 1 = greedy, used everywhere unless stated)
#   vad:      Nordlyd only: run Silero VAD first and decode only the detected speech (as faster-whisper does)
#   lang_map: override the language token, e.g. {"nno": "nob"} = ask Whisper for "no" on Nynorsk sets
#   force_language: base Qwen3-ASR only: force this (supported) language instead of auto-detection
#   datasets: which sets the system is run on by default
_CORE = HEADLINE_SETS + INDOMAIN_SETS + ANCHOR_SETS
_CORE_VB = HEADLINE_SETS + INDOMAIN_SETS          # verbatim mode means nothing on NST's read prompts
_BEHAVIOUR = PROBE_SETS + ["fleurs_padded"]
_ALL_RO = _CORE + _BEHAVIOUR + TRANSLATION_SETS + ["fleurs_noisy", "channel"] + CONTINUATION_SETS
SYSTEMS = {
    "nordlyd-1.7b-ro": dict(kind="nordlyd", model="nordlyd-1.7b", style="reading_optimised", datasets=_ALL_RO),
    "nordlyd-1.7b-vb": dict(kind="nordlyd", model="nordlyd-1.7b", style="verbatim", datasets=_CORE_VB),
    "nordlyd-0.6b-ro": dict(kind="nordlyd", model="nordlyd-0.6b", style="reading_optimised", datasets=_ALL_RO),
    "nordlyd-0.6b-vb": dict(kind="nordlyd", model="nordlyd-0.6b", style="verbatim", datasets=_CORE_VB),
    "nordlyd-1.7b-ro-beam5": dict(kind="nordlyd", model="nordlyd-1.7b", style="reading_optimised", beams=5,
                                  datasets=HEADLINE_SETS),
    "nordlyd-1.7b-ro-vad": dict(kind="nordlyd", model="nordlyd-1.7b", style="reading_optimised", vad=True,
                                datasets=_BEHAVIOUR + ["fleurs_nb", "samtale_nb", "samtale_nn"]),
    # Sanity check, not a control: base Qwen3-ASR cannot do Norwegian (not in its language list; it is called
    # the way its authors intend, language auto-detected). Nordlyd starts from NB's custom-tokenizer copy of it.
    "qwen3-asr-1.7b": dict(kind="qwen", family="qwen", model="qwen3-asr-1.7b", datasets=["fleurs_nb", "samtale_nb"]),
    # Danish is in Qwen3-ASR's list and is the closest written language to Bokmål: how much transfers?
    "qwen3-asr-1.7b-da": dict(kind="qwen", family="qwen", model="qwen3-asr-1.7b", force_language="Danish",
                              datasets=["fleurs_nb", "samtale_nb"]),
    "nb-whisper-large": dict(kind="whisper", model="nb-whisper-large", datasets=_ALL_RO),
    "nb-whisper-large-beam5": dict(kind="whisper", model="nb-whisper-large", beams=5, datasets=HEADLINE_SETS),
    "nb-whisper-large-verbatim": dict(kind="whisper", model="nb-whisper-large-verbatim", style="verbatim",
                                      datasets=_CORE_VB),
    "nb-whisper-large-verbatim-beam5": dict(kind="whisper", model="nb-whisper-large-verbatim", style="verbatim",
                                            beams=5, datasets=HEADLINE_SETS),
    # Bokmål-only model per its card, so not run on Nynorsk.
    "nb-whisper-large-distil-turbo-beta": dict(kind="whisper", model="nb-whisper-large-distil-turbo-beta",
                                               datasets=["fleurs_nb", "samtale_nb", "npsc_nb", "nst"] + PROBE_SETS),
    "nb-whisper-medium": dict(kind="whisper", model="nb-whisper-medium", datasets=_CORE + PROBE_SETS),
    "nb-whisper-medium-beam5": dict(kind="whisper", model="nb-whisper-medium", beams=5, datasets=HEADLINE_SETS),
    # Smaller sizes: one FLEURS point each is enough for the size curve.
    "nb-whisper-small": dict(kind="whisper", model="nb-whisper-small", datasets=["fleurs_nb"]),
    "nb-whisper-base": dict(kind="whisper", model="nb-whisper-base", datasets=["fleurs_nb"]),
    "nb-whisper-tiny": dict(kind="whisper", model="nb-whisper-tiny", datasets=["fleurs_nb"]),
    # greedy large-v3: the beam-5 variant is the reference; interference/channel only for the NB pair and Nordlyd
    "whisper-large-v3": dict(kind="whisper", family="openai", model="whisper-large-v3",
                             datasets=_CORE + _BEHAVIOUR + TRANSLATION_SETS + CONTINUATION_SETS),
    "whisper-large-v3-beam5": dict(kind="whisper", family="openai", model="whisper-large-v3", beams=5,
                                   datasets=HEADLINE_SETS),
    "whisper-large-v3-no": dict(kind="whisper", family="openai", model="whisper-large-v3", lang_map={"nno": "nob"},
                                datasets=["samtale_nn", "npsc_nn"]),
    "whisper-large-v3-turbo": dict(kind="whisper", family="openai", model="whisper-large-v3-turbo",
                                   datasets=_CORE + PROBE_SETS),
    # "Production" Whisper: faster-whisper's transcribe() with its defaults (Silero VAD, no-speech and log-prob
    # thresholds, temperature fallback, conditioning on previous text), i.e. how people actually deploy it.
    "nb-whisper-large-prod": dict(kind="whisper_prod", model="nb-whisper-large",
                                  datasets=_BEHAVIOUR + ["fleurs_nb", "samtale_nb", "samtale_nn"]),
    "whisper-large-v3-prod": dict(kind="whisper_prod", family="openai", model="whisper-large-v3",
                                  datasets=_BEHAVIOUR + ["fleurs_nb", "samtale_nb", "samtale_nn"]),
}
BACKENDS = {"nordlyd": ["transformers", "vllm"], "whisper": ["transformers", "ct2"], "whisper_prod": ["ct2"],
            "qwen": ["transformers"]}
DEFAULT_EVAL_SYSTEMS = [s for s, spec in SYSTEMS.items() if "transformers" in BACKENDS[spec["kind"]]]


def system_datasets(system: str) -> list[str]:
    return SYSTEMS[system].get("datasets", ASR_SETS)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_manifest(dataset: str, limit: int | None = None) -> list[dict]:
    path = DATA_DIR / dataset / "manifest.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `uv run python -m bench.data` first")
    rows = read_jsonl(path)
    for r in rows:
        r["audio_path"] = str(DATA_DIR / r["audio"])
    return rows[:limit] if limit else rows


def _git_state() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return dict(git_sha=sha or None, git_dirty=dirty)
    except Exception:
        return {}


def env_info() -> dict:
    """Everything needed to reproduce or explain a number: code, library, data and GPU state."""
    import importlib.metadata as md

    import torch

    info = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                host=platform.node(), kernel=platform.release(), **_git_state())
    for pkg in ("transformers", "qwen-asr", "vllm", "ctranslate2", "faster-whisper", "jiwer", "sacrebleu"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    rev = DATA_DIR / "REVISIONS.json"
    if rev.exists():
        info["data_revisions"] = json.loads(rev.read_text())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
        q = ("driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,power.draw,power.limit,"
             "temperature.gpu,persistence_mode,display_active,memory.used")
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
            info["nvidia_smi"] = dict(zip(q.split(","), [v.strip() for v in out.split(",")]))
        except Exception:
            pass
    return info


class VramSampler:
    """Polls NVML in a thread for whole-device used memory (catches vLLM/cuBLAS, not just torch)."""

    def __init__(self, interval=0.05):
        self.interval, self.peak_mb, self._stop = interval, 0.0, None

    def __enter__(self):
        import threading
        try:
            import pynvml
            pynvml.nvmlInit()
            self._h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("NB_NVML_INDEX", 0)))
        except Exception:
            self._h = None
            return self
        self._stop = threading.Event()

        def run():
            import pynvml
            while not self._stop.is_set():
                used = pynvml.nvmlDeviceGetMemoryInfo(self._h).used / 2**20
                self.peak_mb = max(self.peak_mb, used)
                self._stop.wait(self.interval)

        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        if self._stop:
            self._stop.set()
            self._t.join()
