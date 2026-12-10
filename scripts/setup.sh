#!/usr/bin/env bash
# One-time setup on the GPU node (written for Arch Linux + RTX 4090, works on any x86_64 Linux + NVIDIA).
#   ./scripts/setup.sh            # env incl. vLLM, data, model downloads
#   NO_VLLM=1 ./scripts/setup.sh  # skip vLLM (smaller env, transformers backend only)
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "GPU / driver"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found. On Arch: sudo pacman -S nvidia-open nvidia-utils (or nvidia), then reboot." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$drv" -lt 570 ]; then
  echo "WARNING: driver $drv < 570; the torch 2.9 CUDA 12.8 wheels want a newer driver (pacman -Syu)." >&2
fi
echo "No system CUDA toolkit is needed: the PyTorch wheels bundle the CUDA runtime."

say "Tools"
if ! command -v uv >/dev/null; then
  echo "uv not found. On Arch: sudo pacman -S uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2
  exit 1
fi
uv --version
if [ -z "${NO_VLLM:-}" ] && ! command -v gcc >/dev/null; then
  echo "WARNING: no gcc; vLLM/Triton JIT-compiles small kernels at runtime. On Arch: sudo pacman -S base-devel" >&2
fi

say "Python environment (uv sync; Python 3.12 is fetched by uv if missing)"
if [ -n "${NO_VLLM:-}" ]; then uv sync --frozen; else uv sync --frozen --extra vllm; fi
uv run python - <<'PY'
import torch
assert torch.cuda.is_available(), "torch cannot see the GPU - check driver / nvidia_uvm module"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) -> {p.name}, {p.total_memory/2**30:.1f} GiB, "
      f"bf16={torch.cuda.is_bf16_supported()}")
PY

say "Datasets -> data/ (FLEURS, NPSC, NB Samtale, NST, Norsk Ordbank; MUSAN from data/musan.tar.gz if present, see README)"
uv run python -m bench.data

say "Model snapshots (~37 GB into \${HF_HOME:-~/.cache/huggingface}) + CTranslate2 conversions (~11 GB)"
uv run python -m bench.fetch

say "Done. Next: ./scripts/run_all.sh"
