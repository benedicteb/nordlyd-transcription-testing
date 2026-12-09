"""Pre-download all pinned model snapshots (~37 GB) and convert the Whisper models used with CTranslate2
(~11 GB), so load times in results exclude downloads and conversion.

  uv run python -m bench.fetch
"""
from bench.common import MODELS
from bench.models import ct2_path, resolve

# Whisper models that run on the CTranslate2 engine in scripts/run_all.sh
CT2_MODELS = ["nb-whisper-large", "nb-whisper-large-distil-turbo-beta", "nb-whisper-medium", "whisper-large-v3",
              "whisper-large-v3-turbo"]

for key in MODELS:
    print(f"{key}: {resolve(key)}", flush=True)
for key in CT2_MODELS:
    print(f"{key} (CTranslate2): {ct2_path(key)}", flush=True)
