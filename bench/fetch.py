"""Pre-download all pinned model snapshots (~30 GB) so load times in results exclude downloads.

  uv run python -m bench.fetch
"""
from bench.common import MODELS
from bench.models import resolve

for key in MODELS:
    print(f"{key}: {resolve(key)}", flush=True)
