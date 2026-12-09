# Nordlyd on an RTX 4090

A reproducible benchmark of the National Library of Norway's **Nordlyd** speech-recognition preview
(December 2026: [collection](https://huggingface.co/collections/NbAiLab/nordlyd-preview-6afecc1e6e70faaa65b7dfe1))
against **NB-Whisper** (every size), the original multilingual **OpenAI Whisper**, and **Qwen3-ASR**, the base
model Nordlyd is fine-tuned from, on one consumer GPU. Questions:

1. **Accuracy:** how do Nordlyd 1.7B / 0.6B compare with NB-Whisper and OpenAI Whisper on public Norwegian test
   sets (Bokmål and Nynorsk), at matched model size, and how much of the difference is NB's data and training
   recipe rather than the architecture (base Qwen3-ASR control)?
2. **Behaviour:** where do the families differ (numbers, names, fillers, Nynorsk written-standard adherence,
   hallucination on silence and noise, translation of Norwegian speech to English)?
3. **Cost:** latency, throughput and memory on a 4090, each family on a plain engine (🤗 transformers) and on an
   optimised one (vLLM for Nordlyd, CTranslate2/faster-whisper for Whisper), from 5-second clips to 9 minutes.

## Quick start (on the GPU node)

```bash
git clone <this repo> nordlyd-bench && cd nordlyd-bench
./scripts/setup.sh              # checks driver, uv sync (+vLLM), downloads data + ~37 GB of models
./scripts/run_all.sh smoke      # ~15 min: every code path (engines, batching, beams, speed) on a few clips
./scripts/run_all.sh            # everything (est. 5-6 h): eval ct2 throughput vllm speed report
git add results && git commit -m "4090 results" && git push
```

Requirements: x86_64 Linux, NVIDIA driver ≥ 570, [`uv`](https://docs.astral.sh/uv/) (`sudo pacman -S uv` on Arch),
`gcc` for vLLM (`base-devel`), ~60 GB disk (models ~37 GB, CTranslate2 conversions ~11 GB in
`~/.cache/nordlyd-bench/ct2`, env ~10 GB, data ~1 GB). No system CUDA toolkit and no Hugging Face login are needed:
every model and dataset is public. Phases are resumable: existing outputs are skipped, so re-run after a crash.
Run one phase with `./scripts/run_all.sh eval`, or call the modules directly (all take `--help`).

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
| `eval` | `python -m bench.run_eval` | every system on its sets (below), batch 1, transformers: hypotheses + per-clip latency in `results/raw/` |
| `ct2` | `run_eval --backend ct2` | Whisper models on CTranslate2 (faster-whisper's engine): parity with transformers + latency |
| `throughput` | `run_eval --batch-size {4,8,16,32} --datasets fleurs_nb` | throughput (RTFx) and memory vs batch size, transformers and CTranslate2 (length-sorted batches) |
| `vllm` | `run_eval --backend vllm` | Nordlyd on vLLM, all clips in one call (continuous batching) |
| `speed` | `python -m bench.speed` | latency, RTF, peak memory and long-form WER, 5 s … 9 min, 3 concatenations per length → `results/speed.jsonl` |
| `report` | `bench.score`, `bench.analyze`, `bench.plots` | `results/summary.md`, `comparisons.md`, `analysis.md`, `annotation/to_annotate.csv`, `figures/` |

**Systems** (`bench/common.py`; revisions pinned; greedy unless named `-beam5`):

| name | model | mode | sets |
|---|---|---|---|
| `nordlyd-1.7b-ro` / `-vb` | `NbAiLab/nordlyd-asr-qwen17B-dec26preview` | reading-optimised (default) / `<verbatim>` | ASR, probe¹, translation¹ |
| `nordlyd-0.6b-ro` / `-vb` | `NbAiLab/nordlyd-asr-qwen06B-dec26preview` | same | same |
| `nordlyd-1.7b-ro-beam5` | same as 1.7B | beam 5 | ASR |
| `qwen3-asr-1.7b`, `-0.6b` | `Qwen/Qwen3-ASR-1.7B`, `-0.6B` (Nordlyd's base) | `qwen_asr.transcribe`, language auto-detected² | ASR, probe |
| `nb-whisper-large` | `NbAiLab/nb-whisper-large` | default | ASR, probe, translation |
| `nb-whisper-large-beam5` | same | beam 5 (the NB card's recommendation) | ASR |
| `nb-whisper-large-verbatim` | `NbAiLab/nb-whisper-large-verbatim` | verbatim fine-tune | ASR |
| `nb-whisper-large-distil-turbo-beta` | `NbAiLab/nb-whisper-large-distil-turbo-beta` | Bokmål-only, so no Nynorsk | FLEURS, NPSC nb, probe |
| `nb-whisper-medium` | `NbAiLab/nb-whisper-medium` | default | ASR, probe |
| `nb-whisper-{small,base,tiny}` | `NbAiLab/nb-whisper-*` | default | FLEURS only (size curve) |
| `whisper-large-v3` / `-beam5` | `openai/whisper-large-v3` | original multilingual Whisper | ASR, probe, translation / ASR |
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | 4-layer decoder | ASR, probe, translation |

¹ `-ro` only. ² Norwegian is not in Qwen3-ASR's supported-language list, so it cannot be forced; the detected
language is recorded. Parameter counts for the size plots are in `PARAMS_M` (`bench/common.py`).

**Test sets** (`bench/data.py`; revisions in `data/REVISIONS.json` and every result's metadata):

| set | what | n | notes |
|---|---|---|---|
| `fleurs_nb` | Google FLEURS `nb_no` test: read Wikipedia sentences, punctuated references | 357 clips of 247 sentences (75 min) | CC BY 4.0. Each sentence read by 1–3 speakers; 329/357 clips are female voices |
| `fleurs_nb2en` | same audio, English reference = FLEURS `en_us` text of the same sentence id | 357 | speech translation |
| `npsc_nb` | NPSC test split, Bokmål sentences, seeded sample | 1000 from 78 speakers (120 min) | CC0. Verbatim references, plus NPSC's normalised reference (digits, abbreviations) |
| `npsc_nn` | NPSC test split, Nynorsk sentences, all usable | 791 from 13 speakers (76 min) | two speakers give over half the sentences; ~20% are ≤2 words, mostly names |
| `noise_probe` | synthetic non-speech: silence, white/pink/brown noise, mains hum, clicks, beeps; 5–30 s | 96 (26 min) | any output is a hallucination. No music (no small open music set used) |

NPSC sentences containing `<qq>` or `<INAUDIBLE>` (reference incomplete) or shorter than 1 s / longer than 30 s
are dropped.

## Method notes (read these before quoting a number)

- **Scoring (`bench/score.py`, `bench/normalize.py`):** every ASR result is scored three ways.
  *strict* = basic normaliser (lowercase, punctuation and NPSC tags removed, é→e, digit groups joined) against the
  primary reference. *multi* = the same, taking the better of NPSC's verbatim (`sentence_text`, numbers spelled out,
  radical Bokmål) and normalised (`normsentence_text`, digits, abbreviations) references per utterance.
  *lenient* (the headline) = multi-reference plus a lenient normaliser: filled pauses dropped, hyphenated compounds
  joined, common abbreviations expanded (bl.a., f.eks., ca., %, mill.), and a short explicit list of spelling variants
  that are officially allowed **within** one written standard (blei/ble, framtida/framtiden, ønsker/ønskjer/ynskjer, …).
  Writing Bokmål in a Nynorsk transcript still counts as an error. Numbers are not verbalised.
- **Confidence:** corpus WER with 95% *cluster* bootstrap CIs: whole NPSC speakers / FLEURS sentences are
  resampled, because utterances from one speaker or of one sentence are not independent. Head-to-head claims use a
  paired cluster bootstrap with Holm-adjusted p-values across all comparisons (`results/comparisons.md`).
- **Decoding and prompting:** greedy (`num_beams=1`) except the `-beam5` systems; no temperature fallback.
  Nordlyd uses NB's own `make_prompt()` (vendored unmodified in `third_party/`); base Qwen3-ASR uses
  `qwen_asr.transcribe()`; Whisper uses `language=no|nn` and `task=transcribe` (or `translate` for English).
  Precision per family: Nordlyd/Qwen3-ASR bf16 (NB's card requires it), Whisper fp16 (its standard; CTranslate2 fp16).
- **Equal token budget:** every system may generate at most `64 + 20 × seconds` new tokens per clip (Whisper also
  ≤ 440 per 30 s window, its context limit). Hitting it is flagged `truncated`; WER without runaway/truncated
  utterances is reported alongside. Tokenisers differ, so the budget is equal in tokens, not exactly in words.
- **Long audio:** each family uses its authors' recommended method: Nordlyd decodes up to 20 min in one pass (NB's
  helper); base Qwen3-ASR uses `qwen_asr`'s own chunking; Whisper in transformers uses `chunk_length_s=28` with
  timestamps (NB-Whisper card); Whisper in CTranslate2 uses faster-whisper's sequential decoding, windows decoded
  independently. No FLEURS/NPSC clip exceeds 30 s; long audio only appears in `speed`.
- **Engines:** each family is measured on a plain engine (transformers) and an optimised one (Nordlyd: vLLM;
  Whisper: CTranslate2). Speed claims should compare like with like (same engine class, same batch size); the parity
  table in `comparisons.md` shows whether transcripts change between engines.
- **Timing:** wall clock around the model call with `cuda.synchronize()`, after warm-up on the longest and a short
  clip. Includes CPU feature extraction and GPU decoding; excludes reading the file. Batched runs report amortised
  time per clip (`amortized_latency_s`), not latency. `load_s` is disk → GPU.
- **Memory:** `torch_peak_alloc` is PyTorch's own peak (not meaningful for vLLM and CTranslate2, which allocate
  outside it); `nvml_peak_used` is whole-device usage sampled every 50 ms (includes CUDA context, vLLM's reserved pool
  and **your desktop** if the node drives a display; can miss sub-50 ms peaks).
- **Data contamination:** NB-Whisper's card lists NPSC and Storting transcripts as training data, and Nordlyd's
  training configs include Storting audio. The NPSC *test* meetings (2017–18) may well be inside those corpora, so
  NPSC results can favour both NB families over OpenAI Whisper and base Qwen3-ASR. FLEURS is not known to be in NB's
  training data, but neither card rules it out, and it may be in OpenAI's. The NB cards report numbers on an
  internal Språkrådet set; ours are not comparable 1:1.
- **Reading-optimised vs verbatim:** FLEURS references are written text (fits `-ro`); NPSC primary references are
  verbatim (fits `-vb` / `nb-whisper-large-verbatim`). The lenient multi-reference scoring narrows this gap but
  does not remove it; compare like with like.

## Layout

```
bench/          data.py  models.py  run_eval.py  speed.py  score.py  analyze.py  normalize.py  plots.py  fetch.py  common.py  serve.py
scripts/        setup.sh  run_all.sh  serve.sh  mic.sh
mic/            mic.py (push-to-talk client, standalone uv script)
third_party/    nordlyd_inference.py (NB helper, Apache-2.0)  NORDLYD_LICENSE
results/        summary.md|csv  comparisons.md|csv  analysis.md  annotation/  speed.jsonl  figures/  raw/  logs/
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
- **faster-whisper's default suppressed tokens hurt NB-Whisper:** its default (`suppress_tokens=[-1]`, "non-speech
  tokens") suppresses tokens NB-Whisper uses: in a CPU test, NB-Whisper tiny on CTranslate2 wrote "mye *i* felles med
  oppførselen *i* løver" instead of "*til* felles … *til* løver". Passing the model's own `generation_config.json`
  `suppress_tokens` (what transformers uses) restores it; `bench/models.py` does that.
- **Base Qwen3-ASR does not do Norwegian:** in CPU smoke tests, `Qwen/Qwen3-ASR-0.6B` (language auto-detected) labelled
  Norwegian speech as Swedish and transcribed it in Swedish ("En lövflug uppförer…"). GPU results with 1.7B pending.
- **Whisper sequential long-form can repeat a sentence at window boundaries** (seen with NB-Whisper tiny on
  CTranslate2 at ~55 s); the long-form WER in `speed` captures this.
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
- CTranslate2 cannot find `libcublas.so.12` / `libcudnn*.so.9`: the CUDA libraries come with the PyTorch wheels;
  `bench/models.py` imports torch first so they are loaded. If it still fails, add the venv's
  `site-packages/nvidia/{cublas,cudnn}/lib` to `LD_LIBRARY_PATH`.
- For stable timings: keep the node otherwise idle. Each result's metadata records the git commit, library versions,
  dataset revisions, and the GPU's clocks, power, temperature and persistence mode at the time of the run.
