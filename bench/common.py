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

DATASETS = ["fleurs_nb", "npsc_nb", "npsc_nn"]

# Pinned model revisions (as of 2026-12-09) so results are reproducible.
MODELS = {
    "nordlyd-1.7b": ("NbAiLab/nordlyd-asr-qwen17B-dec26preview", "118c1229cbb46bb94ea4dc9e7eac3bbddf1f257f"),
    "nordlyd-0.6b": ("NbAiLab/nordlyd-asr-qwen06B-dec26preview", "7d7ee1c93a052b4e4edfb3e0b4f54601e9711d06"),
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

# Parameter counts (safetensors metadata on the Hub; Nordlyd includes its audio encoder).
PARAMS_M = {
    "nordlyd-1.7b": 2038, "nordlyd-0.6b": 782,
    "nb-whisper-large": 1543, "nb-whisper-large-verbatim": 1543, "nb-whisper-large-distil-turbo-beta": 756,
    "nb-whisper-medium": 764, "nb-whisper-small": 242, "nb-whisper-base": 73, "nb-whisper-tiny": 38,
    "whisper-large-v3": 1543, "whisper-large-v3-turbo": 809,
}

# A "system" = model + decoding settings. Name format is what appears in tables/plots.
#   kind: nordlyd | whisper (which loader); family: for plots (default = kind); style only applies to Nordlyd.
SYSTEMS = {
    "nordlyd-1.7b-ro": dict(kind="nordlyd", model="nordlyd-1.7b", style="reading_optimised"),
    "nordlyd-1.7b-vb": dict(kind="nordlyd", model="nordlyd-1.7b", style="verbatim"),
    "nordlyd-0.6b-ro": dict(kind="nordlyd", model="nordlyd-0.6b", style="reading_optimised"),
    "nordlyd-0.6b-vb": dict(kind="nordlyd", model="nordlyd-0.6b", style="verbatim"),
    "nb-whisper-large": dict(kind="whisper", model="nb-whisper-large"),
    "nb-whisper-large-verbatim": dict(kind="whisper", model="nb-whisper-large-verbatim"),
    # Bokmål-only model per its card, so not scored on Nynorsk.
    "nb-whisper-large-distil-turbo-beta": dict(kind="whisper", model="nb-whisper-large-distil-turbo-beta",
                                               skip=["npsc_nn"]),
    "nb-whisper-medium": dict(kind="whisper", model="nb-whisper-medium"),
    "nb-whisper-small": dict(kind="whisper", model="nb-whisper-small"),
    "nb-whisper-base": dict(kind="whisper", model="nb-whisper-base"),
    "nb-whisper-tiny": dict(kind="whisper", model="nb-whisper-tiny"),
    "whisper-large-v3": dict(kind="whisper", family="openai", model="whisper-large-v3"),
    "whisper-large-v3-turbo": dict(kind="whisper", family="openai", model="whisper-large-v3-turbo"),
}
DEFAULT_EVAL_SYSTEMS = list(SYSTEMS)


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


def env_info() -> dict:
    import torch

    info = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                host=platform.node(), kernel=platform.release())
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import vllm
        info["vllm"] = vllm.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
        try:
            q = "driver_version,power.limit,clocks.max.sm"
            out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            info["nvidia_smi"] = out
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
