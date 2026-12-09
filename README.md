# Nordlyd on an RTX 4090

A reproducible benchmark of the National Library of Norway's **Nordlyd** speech-recognition preview
(December 2026: [collection](https://huggingface.co/collections/NbAiLab/nordlyd-preview-6afecc1e6e70faaa65b7dfe1))
against **NB-Whisper** (every size) and the original multilingual **OpenAI Whisper**, on one consumer GPU.
Two questions:

1. **Accuracy:** how do Nordlyd 1.7B / 0.6B compare with NB-Whisper and OpenAI Whisper on public
   Norwegian test sets, and how does that hold up against model size?
2. **Speed & VRAM:** what does it cost to run on a 4090: latency, real-time factor, throughput with batching
   and vLLM, and memory, from 5-second clips to 9-minute recordings?

## Quick start (on the GPU node)

```bash
git clone <this repo> nordlyd-bench && cd nordlyd-bench
./scripts/setup.sh              # checks driver, uv sync (+vLLM), downloads data + ~30 GB of models
./scripts/run_all.sh smoke      # ~10 min: every code path (batching, vLLM, speed) on a few clips
./scripts/run_all.sh            # everything (est. 3-4 h): eval throughput vllm speed report
git add results && git commit -m "4090 results" && git push
```

Requirements: x86_64 Linux, NVIDIA driver ≥ 570, [`uv`](https://docs.astral.sh/uv/) (`sudo pacman -S uv` on Arch),
`gcc` for vLLM (`base-devel`), ~45 GB disk (models ~30 GB, env ~10 GB with vLLM, data 0.5 GB).
No system CUDA toolkit and no Hugging Face login are needed: every model and dataset is public.
Phases are resumable: existing outputs are skipped, so re-run after a crash. Run one phase with
`./scripts/run_all.sh eval`, or call the modules directly (all take `--help`).

## Try the models with your microphone

Speak into your laptop and see each model's transcript side by side, with latency. Two pieces work together:

- **`bench/serve.py`**: a small HTTP server that loads models and transcribes audio sent to it. It runs either on
  the GPU node or on the laptop itself, and binds to `127.0.0.1` only.
- **`mic/mic.py`**: a push-to-talk client that records from the microphone, sends each take to the server and prints
  the results. It is a standalone uv script with light dependencies (`sounddevice`, `soundfile`, `numpy`, `requests`).

`scripts/mic.sh` starts both: it launches the server (locally, or on the GPU node over ssh with a tunnel), waits until
it is ready, runs the client, and stops the server when you quit.

### What you need

- [`uv`](https://docs.astral.sh/uv/) on the laptop: `brew install uv` (macOS) or `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- This repository on the laptop.
- **For remote mode:** `ssh <host>` must work without a password prompt (key or agent), and `./scripts/setup.sh`
  must already have run on the node, with the repo at `~/nordlyd-transcription-testing` (or set `NB_REMOTE_DIR`).
- **macOS:** your terminal app needs microphone access. The first recording triggers the permission prompt; if you
  missed it, enable it under System Settings → Privacy & Security → Microphone and restart the terminal.

### Option A: run the models on your Mac

```bash
scripts/mic.sh --local --systems nordlyd-0.6b-ro,nordlyd-1.7b-ro
```

The first run installs the project environment into `.venv/` (PyTorch etc., a few minutes) and downloads the models
you name (0.6B ≈ 1.6 GB, 1.7B ≈ 4.1 GB, cached in `~/.cache/huggingface`). Everything prints in the terminal: uv's
install, download progress bars, model loading. The prompt appears once the models are loaded. On Apple Silicon the
server uses the GPU (MPS) in bfloat16.

MPS support for Nordlyd is not established upstream. If the output is garbled or the server errors, try:

```bash
NB_SERVE_ARGS="--dtype float16" scripts/mic.sh --local --systems nordlyd-0.6b-ro
NB_SERVE_ARGS="--device cpu"    scripts/mic.sh --local --systems nordlyd-0.6b-ro   # slower, reference path
```

### Option B: record on the laptop, transcribe on the GPU node

```bash
scripts/mic.sh <ssh-host> --systems nordlyd-1.7b-ro,nb-whisper-large,whisper-large-v3
```

This runs `./scripts/serve.sh` on the node over ssh, forwards port 8765 to your laptop, and records locally. The
server's output (model loading on the 4090, each request) streams into your terminal. Closing the client also stops
the server on the node.

Prefer to manage the server yourself? Start it on the node (`./scripts/serve.sh`), open a tunnel
(`ssh -N -L 8765:127.0.0.1:8765 <ssh-host>`), and run just the client: `scripts/mic.sh` (no host argument).

### Using the client

```
microphone: MacBook Pro Microphone (48000 Hz)  [system default input; ...]
[nob] Enter to record >                      ← press Enter, speak, press Enter again
  ● REC   4.2s  [##########          ]  Enter to stop
… transcribing with nordlyd-0.6b-ro, nordlyd-1.7b-ro
4.2 s audio, lang=nob
  nordlyd-0.6b-ro  (180 ms, RTF 0.043)
    Hei, dette er en test av Nordlyd.
  nordlyd-1.7b-ro  (240 ms, RTF 0.057)
    Hei, dette er en test av Nordlyd.
```

(Illustrative; your numbers will differ.) Commands at the prompt:

| Command | What it does |
|---|---|
| Enter | start recording; Enter again stops it and sends the take |
| `:again` | send the last take again, e.g. after changing language, keywords or systems |
| `:lang nob` / `nno` / `eng` | Bokmål, Nynorsk, or English (Nordlyd translates; Whisper uses its `translate` task, which NB-Whisper and turbo models may ignore) |
| `:kw Jonas Prangerød` | keyword hints for names and terms (Nordlyd only); `:kw` alone clears them |
| `:sys nordlyd-1.7b-vb,nb-whisper-large` | switch systems; a new model loads on its first take (its load time is shown) |
| `:list` | list all systems the server knows |
| `:play` | play back the last take |
| `:q` | quit (also stops a server that `mic.sh` started) |

A good way to compare: record once, then `:again` with `:lang nno`, with `:kw …`, or with `:sys nordlyd-1.7b-vb`
(verbatim, keeps fillers and repetitions).

### Options

| Option | Default | |
|---|---|---|
| `--systems a,b,c` | `nordlyd-1.7b-ro,nordlyd-0.6b-ro,nb-whisper-large,whisper-large-v3-turbo` | which systems to run; with `mic.sh` they are pre-loaded. Names as in [Systems](#what-is-measured) |
| `--lang` | `nob` | starting language |
| `--keywords "..."` | none | starting keyword hints |
| `--input-device "AirPods"` | system default input | microphone by index or part of its name; `--list-devices` lists them |
| `--file a.wav b.m4a` | | transcribe files instead of recording, then exit |
| `--save DIR` | `mic/recordings/` | where takes are saved as WAV (git-ignored); `--save ''` to disable |

Environment variables for `scripts/mic.sh`: `NB_REMOTE_DIR` (repo path on the node), `NB_PORT` (default 8765),
`NB_SERVE_ARGS` (extra server options, e.g. `--device cpu`, `--max-loaded 6`). The server keeps up to 4 models in
memory (`--max-loaded`) and evicts the least recently used.

### Troubleshooting

- **`cannot reach http://127.0.0.1:8765`**: no server is running. Use `scripts/mic.sh --local` or `scripts/mic.sh <host>`.
- **Silence, or the level meter stays empty:** check microphone permission for your terminal, and which device the
  `microphone:` line names; pick another with `--input-device`.
- **`port 8765 already has a server`**: an earlier server is still running and will be reused. Set `NB_PORT=8766` to start a new one.
- **Remote mode hangs before "server ready":** read the server output above it. Common causes: the repo is not at
  `NB_REMOTE_DIR` on the node, `setup.sh` has not run there, or `uv` is not on the PATH for non-interactive ssh.
- **The first take with a model is slow:** that includes loading it; with `mic.sh --systems` it is pre-loaded instead.

## What is measured

| Phase | Command | Output |
|---|---|---|
| `eval` | `python -m bench.run_eval` | 13 systems × 3 test sets, greedy, batch 1: hypotheses + per-clip latency in `results/raw/` |
| `throughput` | `run_eval --batch-size {4,8,16,32} --datasets fleurs_nb` | RTFx and VRAM vs batch size (length-sorted batches) |
| `vllm` | `run_eval --backend vllm` | Nordlyd through vLLM offline engine, all clips in one call; also a parity check against transformers |
| `speed` | `python -m bench.speed` | latency, RTF, peak VRAM and long-form WER at 5 s … 9 min (concatenated FLEURS) → `results/speed.jsonl` |
| `report` | `bench.score`, `bench.plots` | `results/summary.md/.csv`, `results/comparisons.txt`, `results/figures/*.png` |

**Systems** (`bench/common.py`, revisions pinned):

| name | model | mode |
|---|---|---|
| `nordlyd-1.7b-ro` / `-vb` | `NbAiLab/nordlyd-asr-qwen17B-dec26preview` | reading-optimised (default) / `<verbatim>` |
| `nordlyd-0.6b-ro` / `-vb` | `NbAiLab/nordlyd-asr-qwen06B-dec26preview` | same |
| `nb-whisper-large` | `NbAiLab/nb-whisper-large` | default |
| `nb-whisper-large-verbatim` | `NbAiLab/nb-whisper-large-verbatim` | verbatim fine-tune |
| `nb-whisper-large-distil-turbo-beta` | `NbAiLab/nb-whisper-large-distil-turbo-beta` | default; Bokmål-only, so not run on `npsc_nn` |
| `nb-whisper-{medium,small,base,tiny}` | `NbAiLab/nb-whisper-*` | default |
| `whisper-large-v3` | `openai/whisper-large-v3` | original multilingual Whisper |
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | same, 4-layer decoder |

Parameter counts used for the size plots are in `PARAMS_M` (`bench/common.py`).

**Test sets** (`bench/data.py`):

| set | what | n | why |
|---|---|---|---|
| `fleurs_nb` | Google FLEURS `nb_no` test, read Wikipedia sentences | 357 (75 min) | independent of NB; clean read speech; punctuated references |
| `npsc_nb` | NPSC test split, Bokmål sentences (seeded sample) | 600 | parliament speech, verbatim references with disfluencies |
| `npsc_nn` | NPSC test split, Nynorsk sentences | 600 of 795 | Nynorsk parliament speech |

NPSC sentences containing `<qq>` (unintelligible) or shorter than 1 s / longer than 30 s are dropped.

## Method notes (read these before quoting a number)

- **Decoding:** greedy everywhere (`num_beams=1`), bf16, each library's default attention implementation (no flash-attn install). Nordlyd via
  `qwen-asr` with the prompt format from NB's own `inference.py` (vendored, unmodified, in `third_party/`);
  Whisper models (NB and OpenAI) via the 🤗 ASR pipeline with `language=no|nn`, `task=transcribe`, `chunk_length_s=30`.
- **Language:** Nordlyd gets `nob` for Bokmål sets and `nno` for Nynorsk; Whisper models `no` / `nn`.
- **WER normalisation** (`bench/normalize.py`): lowercase, strip punctuation and NPSC tags, collapse spaces,
  applied identically to reference and hypothesis. Numbers are *not* verbalised. `--normalizer no_fillers`
  additionally drops filled pauses (`eh`, `øh`, `mm`, …). Raw outputs are kept for rescoring.
- **Confidence:** corpus WER with 95% bootstrap CIs; head-to-head claims use a *paired* bootstrap
  (`results/comparisons.txt`).
- **Timing:** wall clock around the model call with `cuda.synchronize()`, after a warm-up; audio decode excluded.
  `load_s` is disk → GPU (models are pre-fetched in setup). VRAM: `torch_peak_alloc` is PyTorch's own peak;
  `nvml_peak_used` is whole-device usage (includes CUDA context, vLLM's pre-allocation, **and your desktop** if
  the node drives a display).
- **Data contamination:** NPSC *train* is very likely in the NB models' training data (NB built both and NPSC);
  we use only the *test* split. FLEURS may be in OpenAI Whisper's training data. FLEURS is the cleanest outside check. The NB model cards report their own
  numbers on an internal Språkrådet set; ours are not comparable 1:1.
- **Reading-optimised vs verbatim references:** FLEURS references are written text (fits `-ro`); NPSC references
  are verbatim (fits `-vb` / `nb-whisper-large-verbatim`). Compare like with like.

## Layout

```
bench/          data.py  models.py  run_eval.py  speed.py  score.py  normalize.py  plots.py  fetch.py  common.py  serve.py
scripts/        setup.sh  run_all.sh  serve.sh  mic.sh
mic/            mic.py (push-to-talk client, standalone uv script)
third_party/    nordlyd_inference.py (NB helper, Apache-2.0)  NORDLYD_LICENSE
results/        summary*.md|csv  comparisons.txt  speed.jsonl  figures/  raw/  logs/
```

## Findings from setting up

- **VRAM is not a constraint on a 24 GB card:** Nordlyd 1.7B is 4.1 GB of bf16 weights, 0.6B about 1.6 GB.
- **One environment:** `qwen-asr==0.0.6` pins `transformers==4.57.6`, which also runs every Whisper model here;
  `vllm==0.14.0` and `torch==2.9.1` resolve alongside it (`uv.lock`).
- **Download size:** NB-Whisper repos are ~42 GB each when fetched whole (GGML, Flax, PyTorch `.bin` and other
  duplicates); `openai/whisper-large-v3` also ships an fp32 copy. `bench/models.py` fetches safetensors only.
- **Model card vs reality (as of 2026-12-09):** the Nordlyd cards still mention a private repo and `hf auth login`,
  but the repos are public and ungated; the helper's default model id (`…-dec26preview-v2`) works only via a redirect.
- **Nynorsk spelling variants:** Nynorsk allows many parallel forms, and models tend to write standard/conservative
  ones the speaker didn't use (e.g. spoken *ønsker … trekka*, Nordlyd 0.6B *ynskjer … trekkja*). Part of any
  Nynorsk WER is valid-but-different spelling; inspect `results/raw/*npsc_nn*` before reading too much into it.
- **llama.cpp / `llama-server` (checked 2026-12-09, not used here):** llama.cpp supports the Qwen3-ASR
  architecture through `mtmd` (PR #19441, release b8769; ggml-org publishes base-model GGUFs that need a build
  with PR #32571). There is no llama.cpp-format GGUF of Nordlyd: `icebit-app/nordlyd-asr-qwen17b-dec26preview-gguf`
  (unofficial, made for Skald by Icebit) targets transcribe.cpp, has no separate `mmproj` file, and was converted
  from an earlier revision (`14bf918`, before the public release) than the one pinned here (`118c122`). Running Nordlyd
  in `llama-server` would mean converting it yourself (`convert_hf_to_gguf.py`, once for the model and once with
  `--mmproj`). Nordlyd selects Bokmål/Nynorsk/English with a forced assistant prefix (`language Norwegian
  Nynorsk<asr_text>`) and verbatim mode with a control token; whether those can be sent through `llama-server`'s
  API is untested. The Whisper models need whisper.cpp (`whisper-server`) instead; the NB-Whisper repos include
  whisper.cpp files.
- **Reading-optimised mode removes disfluencies** (*som som* → *som*), which counts as deletions against NPSC's
  verbatim references, by design. Compare `-vb` systems against NPSC.

## License

[Apache License 2.0](LICENSE), the same licence as Nordlyd and NB-Whisper; see also [NOTICE](NOTICE).
`third_party/nordlyd_inference.py` is the National Library of Norway's helper, also Apache-2.0. Models are not redistributed here; each keeps its own licence. Files in
`results/raw/` include reference transcripts from FLEURS (CC BY 4.0, Google) and NPSC (CC0, National Library of
Norway / Språkbanken); audio is not committed, and `bench/data.py` downloads it from the original sources.

## Troubleshooting

- `torch cannot see the GPU`: `nvidia-smi` works but CUDA fails → `sudo modprobe nvidia_uvm`, or reboot after a driver update.
- vLLM OOM at start-up: it pre-allocates `gpu_memory_utilization` (0.6 = 14 GB) of the card. Close other GPU users.
- For stable timings: keep the node otherwise idle; `nvidia-smi -q -d CLOCK,POWER` is recorded in each result's metadata.
