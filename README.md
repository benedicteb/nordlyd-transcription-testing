# Nordlyd on an RTX 4090

A reproducible benchmark of the National Library of Norway's **Nordlyd** speech-recognition preview
(December 2026: [collection](https://huggingface.co/collections/NbAiLab/nordlyd-preview-6afecc1e6e70faaa65b7dfe1))
against **NB-Whisper** (every size) and the original multilingual **OpenAI Whisper**, on one consumer GPU, with
base **Qwen3-ASR** as a sanity check. Questions:

1. **Accuracy:** how do Nordlyd 1.7B / 0.6B compare with NB-Whisper and OpenAI Whisper on public Norwegian speech,
   read (FLEURS) and spontaneous conversational speech with dialects (NB Samtale, which is NB-anchored: see
   "Data contamination"), in Bokmål and Nynorsk, at matched model size, transcription style and each family's
   recommended decoding?
2. **Behaviour:** where and why do the families differ: numbers, names, fillers, punctuation and casing, Nynorsk
   written-standard adherence, hallucination on silence, noise and music, robustness to interference and to
   telephone/codec/reverberant audio, keyword prompting for names, whether the decoder writes text the audio does
   not contain, and translation of Norwegian speech to English?
3. **Cost:** latency, throughput and memory on a 4090, each family on a plain engine (🤗 transformers) and an
   optimised one (vLLM for Nordlyd, CTranslate2/faster-whisper for Whisper), from 5-second clips to 9 minutes.

## Quick start (on the GPU node)

```bash
git clone <this repo> nordlyd-bench && cd nordlyd-bench
./scripts/setup.sh              # checks driver, uv sync (+vLLM), downloads data + ~37 GB of models
./scripts/run_all.sh smoke      # ~20 min: every code path (engines, batching, beams, VAD, keywords, speed)
./scripts/run_all.sh            # everything (est. 8-10 h): eval keywords prod ct2 throughput vllm speed report
git add results && git commit -m "4090 results" && git push
```

Requirements: x86_64 Linux, NVIDIA driver ≥ 570, [`uv`](https://docs.astral.sh/uv/) (`sudo pacman -S uv` on Arch),
`gcc` for vLLM (`base-devel`), ~65 GB disk (models ~37 GB, CTranslate2 conversions ~11 GB in
`~/.cache/nordlyd-bench/ct2`, env ~10 GB, data ~4 GB, plus the 11 GB MUSAN archive). **MUSAN is fetched by hand**
once (OpenSLR is slow and has no torrent) and copied to `data/musan.tar.gz`:

```bash
curl -L -C - -o musan.tar.gz https://openslr.elda.org/resources/17/musan.tar.gz   # EU mirror; -C - resumes
#   other official mirrors: https://openslr.trmal.net/... (EU, primary), https://openslr.magicdatatech.com/... (CN)
stat -c %s musan.tar.gz   # Linux (macOS: stat -f %z): complete = 11086114085 bytes
rsync -P musan.tar.gz <gpu-node>:<repo>/data/musan.tar.gz
```

The repo root (`./musan.tar.gz`) works too; `*.tar.gz` is git-ignored. Data prep checks the byte count and the
sha256 (`86d1061c…955ee1`), reads the music `ANNOTATIONS` to use instrumental tracks only, and spreads its picks over
the whole collection. Without the
archive, setup still works and only the MUSAN parts (music/noise probe clips, `fleurs_noisy`) are skipped.
NST is streamed from Hugging Face (~1 GB read, not stored). No system CUDA toolkit
and no Hugging Face login are needed: every model and dataset is public. Phases are resumable: existing outputs are
skipped, so re-run after a crash. Commit code changes before a run: every result records the git commit, and the
scorer warns about mixed or uncommitted versions (`--strict-provenance` refuses them).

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
| `:kw Jonas Prangerød` | keyword hints for names and terms (Nordlyd: keywords; Whisper: initial prompt); `:kw` alone clears them |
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
| `keywords` | `run_eval --force-datasets samtale_nb --keywords-field keywords[_distractor]` | per-utterance name lists (true names + fillers) vs equally long distractor lists; Nordlyd keywords, Whisper prompt |
| `prod` | `run_eval --backend ct2 --systems *-prod` | Whisper as deployed: faster-whisper defaults with Silero VAD (Nordlyd + VAD runs in `eval`) |
| `ct2` | `run_eval --backend ct2` | Whisper on CTranslate2 (faster-whisper's engine): parity with transformers + latency |
| `throughput` | `run_eval --batch-size {4,8,16,32} --datasets fleurs_nb` | throughput (RTFx) and memory vs batch size, transformers and CTranslate2 |
| `vllm` | `run_eval --backend vllm` | Nordlyd on vLLM, whole set in one call (continuous batching, ≤32 in flight) |
| `speed` | `python -m bench.speed` | latency, RTF, memory and long-form WER, 5 s … 9 min, NB Samtale conversations (3 per length); transformers, CTranslate2 and vLLM |
| `report` | `bench.score`, `bench.analyze`, `bench.plots` | `results/summary.md`, `comparisons.md`, `analysis.md`, `annotation/`, `figures/`, CSVs |

**Systems** (`bench/common.py`; revisions pinned; greedy unless named `-beam5`):

| name | model | mode | sets |
|---|---|---|---|
| `nordlyd-1.7b-ro`, `nordlyd-0.6b-ro` | `NbAiLab/nordlyd-asr-qwen{17B,06B}-dec26preview` | reading-optimised (default), greedy as in NB's helper | all sets |
| `nordlyd-1.7b-vb`, `nordlyd-0.6b-vb` | same | `<verbatim>` | main sets + NPSC |
| `nordlyd-1.7b-ro-beam5` / `-vad` | 1.7B | beam 5 / Silero VAD first (as faster-whisper does) | main sets / probes + FLEURS, Samtale nb/nn |
| `nb-whisper-large` / `-beam5` | `NbAiLab/nb-whisper-large` | greedy / beam 5 (the card's recommendation) | as Nordlyd `-ro` / main sets |
| `nb-whisper-large-verbatim` / `-beam5` | `NbAiLab/nb-whisper-large-verbatim` | verbatim fine-tune, greedy / beam 5 | main sets + NPSC / main sets |
| `nb-whisper-large-distil-turbo-beta` | `NbAiLab/nb-whisper-large-distil-turbo-beta` | Bokmål-only, so no Nynorsk | FLEURS, Samtale nb, NPSC nb, NST, probe |
| `nb-whisper-medium` / `-beam5` | `NbAiLab/nb-whisper-medium` | greedy / beam 5 | core ASR sets, probe / main sets |
| `nb-whisper-{small,base,tiny}` | `NbAiLab/nb-whisper-*` | default | FLEURS (size curve) |
| `whisper-large-v3` / `-beam5` / `-no` | `openai/whisper-large-v3` | greedy / beam 5 / language `no` on Nynorsk sets | core ASR sets, probes, translation, continuation / main / Nynorsk sets |
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | 4-layer decoder | core ASR sets, probe |
| `nb-whisper-large-prod`, `whisper-large-v3-prod` | same weights on faster-whisper | faster-whisper defaults: VAD, no-speech/log-prob thresholds, fallback, beam 5 | probes, FLEURS, Samtale nb/nn |
| `qwen3-asr-1.7b` / `-da` | `Qwen/Qwen3-ASR-1.7B` | language auto-detected / forced Danish | **sanity check**: FLEURS, Samtale nb |

Main sets = FLEURS and NB Samtale nb/nn; core ASR sets = main + NPSC nb/nn + NST. Base Qwen3-ASR is not a control:
Norwegian is not in its language list, and Nordlyd starts from NB's custom-tokenizer copy of it. Auto-detection and
forced Danish (in its list, and the written language closest to Bokmål) only show how much Norwegian it has without
NB's training. Parameter counts for the size plots: `PARAMS_M` in `bench/common.py`.

**Test sets** (`bench/data.py`; revisions, sources and a sha256 fingerprint of every set's audio in
`data/REVISIONS.json` and `data/FINGERPRINT.json`, copied to `results/` by the scorer):

| set | role | what | n |
|---|---|---|---|
| `fleurs_nb` | main | Google FLEURS `nb_no` test: read Wikipedia (FLoRes) sentences, CC BY 4.0. **Few readers** (329 of 357 clips female) and no speaker ids: CIs resample sentences only, so they understate reader variability | 357 clips of 247 sentences, 75 min |
| `samtale_nb`, `samtale_nn` | main, **NB-anchored** | NB Samtale test (Språkbanken, CC0): spontaneous podcasts and live events, 5 dialect areas, orthographic **and** verbatim references. A third of segments overlap other speakers (`!nooverlap` subsets). Speakers recur across recordings, so the statistical unit is a connected speaker/recording group | nb: 766 segments, 52 speakers, 13 groups, 102 min; nn: 258, 19 speakers, 10 groups, 32 min |
| `npsc_nb`, `npsc_nn` | in-domain, plausibly seen | NPSC test split, parliament (CC0); verbatim + NPSC's normalised references | nb: 1000 from 78 speakers; nn: 791 from 13 speakers (≈4 effective) |
| `nst` | anchor | NST test (Språkbanken, CC0): read sentences, one close-talk and one distant-microphone shard; NST *train* is in both NB families' data | 991 |
| `fleurs_nb2en` | translation | FLEURS nb audio with the `en_us` text of the same sentence | 357 |
| `noise_probe` | hallucination | silence, white/pink/brown noise, hum, clicks, beeps (96 clips of 8 noise types) + instrumental MUSAN music and MUSAN noise (48 files); clips of one noise type are near-duplicates, so the statistical unit is the noise type or MUSAN file (56) | 144 |
| `fleurs_padded` | hallucination with speech | FLEURS clips (≤ 14 s) with 2–3 s before and 10–20 s of silence or quiet noise after, ≤ 29.5 s in total | 40 |
| `fleurs_noisy` | robustness | 120 FLEURS sentences × {instrumental MUSAN music, MUSAN noise, 3 competing English talkers} × {10, 5, 0} dB SNR (relative to active speech level) | 1080 |
| `channel` | robustness | 60 FLEURS + 60 NB Samtale (no overlap) clips × {telephone: 300–3400 Hz + 8 kHz G.711 μ-law, Opus 12 kbit/s, MP3 16 kbit/s, synthetic reverberation RT60 0.6 s} | 480 |
| `fleurs_trunc`, `samtale_trunc` | continuation test | clips cut at 50–70 % of their length, scored against the full reference: words beyond the audio reveal a language-model prior or memorised text (FLEURS = public text, Samtale = control) | 120 each |

Dropped: NPSC sentences with `<qq>`/`<INAUDIBLE>`, NB Samtale segments with `<unint>`/`<unk>`/`%qqq` (incomplete
references), NPSC/Samtale segments shorter than 1 s or longer than 30 s. NST uses sentence prompts only (number/date
prompts have spelled-out references). MUSAN (OpenSLR 17, CC BY 4.0): even-numbered kept files go to the probe,
odd-numbered ones to the mixtures. **Keyword lists** (NB Samtale: capitalised words of the recording; NPSC:
speaker names of the meeting, built but not run by default, too few name words): each utterance gets 8 entries, the
names it contains plus fillers from the same recording, and an equally long distractor list from elsewhere; the
target name words are stored per utterance. Note: Nordlyd was trained with keyword lists, distractors included
(its training configs); Whisper's previous-text prompt was not made for this. The comparison is a trained feature
against generic prompting.

## Method notes (read these before quoting a number)

- **Scoring (`bench/score.py`, `bench/normalize.py`; rules checked by `python -m bench.selftest`):** *strict* =
  basic normaliser (lowercase, punctuation, tags and NB Samtale's `%eee`/`%heh` markers removed, é→e, `%` after a
  number → prosent, real digit groups joined) against the primary reference. *lenient* (the headline) adds: filled
  pauses dropped (incl. NB Samtale's *emm*, *mmm*), hyphens joined, common abbreviations expanded, the best of the
  same-style alternative references (NPSC: verbatim and normalised), **numbers in either form** (digits and
  Norwegian number words both accepted, on reference and output alike: "ca. 800" = "cirka åtte hundre"; via
  num2words, so spoken year forms like "nittennittisju" are not covered), and **Norsk Ordbank parallel forms on aligned
  word pairs**: an output word counts as correct if Ordbank lists it and the reference word it is aligned to under a
  common lemma with *identical readings* (part of speech and inflection; masculine/feminine merged; participle-
  adjective readings and imperatives ignored). So *blei/ble*, *styrka/styrket*, *boka/boken*, *trekkja/trekkje*
  match, while other inflections of the same word (*god/gode*, *ny/nye*, *eksempel/eksempler*, *stort/stor*, *et/en*)
  and homographs (*men/mener*, Nynorsk *var/vart*) stay errors. Within the test set's written standard only: Bokmål
  in a Nynorsk transcript stays an error. It errs on the strict side (*sju/syv*, *hjem/heim*, *lagt/lagd* are not
  accepted). Two narrow extra rules: Bokmål fram-/frem-, Nynorsk me/vi. `analysis.md` lists every rewritten word pair
  per system. *dedup* = lenient with immediate repetitions (1–3 words) collapsed on both sides (the denominator is
  the de-duplicated reference), a sensitivity check for disfluency handling. For **verbatim references** fillers are
  mapped to one token instead of dropped, so filler recognition counts. Otherwise the **denominator** is always the
  primary reference's word count; filler-only references count any output as insertions. Numbers are not verbalised.
- **Transcription style:** reading-optimised and default systems are scored against orthographic references; verbatim
  systems (`-vb`, `nb-whisper-large-verbatim*`) against NB Samtale's verbatim reference (`samtale_*@verbatim`).
  NB Samtale's orthographic references still keep repetitions and false starts, so a reading-optimised system that
  removes them is penalised; the *dedup* scoring and the blinded annotation show how much of a gap that explains.
  NPSC's primary references are verbatim and favour verbatim systems; NPSC is not a main set.
- **Primary comparisons, decision rule and statistics (pre-registered):** nine comparisons are fixed in `PRIMARY`
  (`bench/score.py`), together with this scorer, the data preparation and the Ordbank/MUSAN hashes, by the git tag
  `preregistration`, pushed before any GPU result exists. Each family runs at its authors' recommended decoding
  (Nordlyd greedy as in NB's helper; NB-Whisper and OpenAI Whisper beam 5 as on the NB-Whisper card). Rows: Nordlyd
  1.7B vs NB-Whisper large on FLEURS and NB Samtale nb/nn (no overlapping speech); verbatim vs verbatim on NB Samtale
  restricted to clips where verbatim conventions (spelled-out numbers, acronyms, `<foreign>`) cannot decide it;
  Nordlyd 0.6B vs NB-Whisper medium (size-matched) on FLEURS and NB Samtale; NB-Whisper vs OpenAI Whisper as
  positive controls; and hallucinated words per clip on non-speech (Nordlyd 1.7B vs NB-Whisper large, both greedy
  raw decoders). Each is tested with a paired cluster sign-flip permutation test (100 000 permutations,
  p = (k+1)/(N+1)) and Holm-corrected over all nine (a missing row counts as p = 1). Clusters: FLEURS sentences;
  NB Samtale connected speaker/recording groups (13 Bokmål, 10 Nynorsk, so the smallest possible p is ~0.0001 and
  ~0.002); probe noise types and MUSAN files. **Decision rule:** a winner is declared only if p_holm < 0.05 *and* the
  difference keeps its sign under every sensitivity scoring (strict, dedup, no-runaway, capped per-clip, no-digit
  clips; the hallucination row has a single metric, so p_holm alone decides it); otherwise "no clear difference".
  **Positive control:** if NB-Whisper does not beat OpenAI Whisper on FLEURS (row 7), every other verdict is
  suspended; row 8 (NB Samtale) is a weaker control because NB Samtale is NB-anchored. Everything else is
  exploratory and uncorrected. Changes after the tag are reported as deviations, next to the frozen result.
- **Deviations from the pre-registration** (all made before the full run; `git diff preregistration` shows them):
  1. *CTranslate2 Whisper input features.* The CTranslate2 path padded the log-mel spectrogram of clips under 30 s
     with zeros, where transformers pads the audio, so the padded part looked like sound rather than silence. The GPU
     smoke test showed it: NB-Whisper medium wrote "t." on 2 of 4 silent clips under CTranslate2 and nothing under
     transformers. The audio is now padded first, which gives exactly transformers' features (on CPU with
     NB-Whisper tiny, identical transcripts went from 10 to 16 of 16 clips). This affects only CTranslate2 runs
     (engine parity, latency, throughput, speed); no primary comparison uses CTranslate2. The `-prod` systems run
     faster-whisper's own decoding and keep its behaviour, as deployed.
- **Decoding and prompting:** Nordlyd uses NB's own `make_prompt()` (vendored unmodified in `third_party/`); base
  Qwen3-ASR uses `qwen_asr`; Whisper uses `language=no|nn`, `task=transcribe`. English output follows each family's
  documentation: Nordlyd `target_lang=eng`; NB-Whisper `task=transcribe, language=en` (its card); OpenAI
  `task=translate`. Precision: Nordlyd/Qwen bf16 (NB's card requires it), Whisper fp16 (its standard; CTranslate2 too).
  Keywords: Nordlyd as system text (NB's format), Whisper as its previous-text prompt (capped at 223 tokens).
  A prompt also shifts Whisper's output style (e.g. less punctuation), which shows up in the keyword WER.
- **Equal token budget:** `min(64 + 20·s, 224 per started 30 s window)` new tokens for every system and engine. 224 is
  Whisper's own per-window sample length (OpenAI's decoder; CTranslate2 enforces it). Normal speech needs ~150 per
  30 s. Hitting it is flagged `truncated` (exactly for Nordlyd, base Qwen, short-form Whisper and CTranslate2 per
  window; approximately for transformers long-form Whisper, where the pipeline hides per-window counts).
- **Hallucination and robustness:** plain systems decode every clip (no no-speech gating, no VAD): that measures the
  decoder. The `-prod` (faster-whisper defaults) and `-vad` (Silero VAD before Nordlyd) systems measure what a
  deployment sees. MUSAN music in the probe is instrumental only (lyrics would be speech). Nordlyd's training recipe
  includes no-speech and noise-only data and codec/telephone/radio/Teams augmentation (its training configs), so its
  hallucination and channel results are partly in-distribution by design: they show what that training buys.
- **Long audio:** each family uses its authors' recommended method: Nordlyd in one pass up to 20 min (NB's helper;
  also on vLLM); Whisper in transformers with `chunk_length_s=28`, timestamps and chunks batched by 8 (NB-Whisper
  card); Whisper in CTranslate2 with faster-whisper's sequential decoding, windows independent (not batched, so
  long-form speed differs between Whisper engines by design). Base Qwen3-ASR only chunks above 1200 s. Long clips in
  `speed` are consecutive NB Samtale turns from one recording (no overlapping speech).
- **Engines and speed:** compare like with like (plain vs plain, optimised vs optimised, same batch size). vLLM runs a
  whole set with continuous batching; transformers/CTranslate2 batches are static and length-sorted. The parity table
  (`comparisons.md`) gives each engine's WER difference with a CI and the share of identical transcripts.
- **Timing and memory:** wall clock with `cuda.synchronize()` after a warm-up and an untimed pass at each clip length;
  includes CPU feature extraction, excludes reading the file. Batched runs report amortised time per clip. Memory:
  NVML whole-device usage (sampled every 50 ms; includes CUDA context, allocator caches, vLLM's reserved pool and
  **your desktop** if the node drives a display) is the number comparable across engines; `torch_peak_alloc` only
  covers PyTorch. Systems run in a fixed order and GPU clocks are recorded, not locked; for tighter timings lock
  them (`sudo nvidia-smi -lgc <clock>`) and keep the node idle.
- **Data contamination:**
  - *NB Samtale is NB-anchored:* all 66 test speakers and all 35 test recordings also occur in its public train split
    (the split is not by speaker), its references were hand-corrected from drafts made by an NB ASR system (around
    2022–23, plausibly in the NB-Whisper lineage), and NB built the dataset, so it may be among Nordlyd's training
    sources. The bias can favour either NB family (post-editing anchoring towards the drafting system; training on
    the overlapping train split towards whichever family used it), and nobody outside NB can say which. Read it as
    "spontaneous Norwegian, possibly seen by NB's models and anchored to their transcription style", not as an
    independent test.
  - *NPSC* is "in-domain, possibly seen": NB-Whisper's card lists `NbAiLab/NPSC` (the repository that holds the test
    split) and Storting transcripts; Nordlyd's configs list Storting audio and pseudo-labelled sets.
  - *FLEURS* is not known to be in NB's training data, but its sentences are public FLoRes text that a language-model
    decoder may have seen; the continuation test checks for that. It may be in OpenAI's training data.
  - *NST train* is in both NB families' data; the NST *test* split is an anchor to NB's own numbers.
  - No set here is confirmed unseen by NB's models. A post-cut-off set (e.g. 2026 Storting sessions with their
    official edited transcripts) would be.

## Layout

```
bench/          data.py  models.py  run_eval.py  speed.py  score.py  analyze.py  normalize.py  selftest.py  plots.py  fetch.py
                common.py  serve.py
scripts/        setup.sh  run_all.sh  serve.sh  mic.sh
mic/            mic.py (push-to-talk client, standalone uv script)
third_party/    nordlyd_inference.py (NB helper, Apache-2.0)  NORDLYD_LICENSE
results/        summary.md|csv  comparisons.md  comparisons_*.csv  parity.csv  robustness.csv  keywords.csv
                analysis.md  annotation/  speed.jsonl  figures/  raw/  logs/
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
- **Norsk Ordbank and homographs:** matching parallel forms by "shares a lemma and tag" accepts real errors through
  homographs and other inflections (*god/gode*, *men/mener*, *eksempel/eksempler*). Requiring identical sets of
  readings within a lemma fixes it while keeping *blei/ble* and *styrka/styrket* (once participle-adjective readings
  are set aside).
- **A Whisper prompt changes more than names:** in a CPU test, NB-Whisper tiny prompted with a meeting's speaker
  names fixed "Ketjenseth" → "Ketil Kjenseth" but also dropped punctuation and the following "vær så god". Keyword
  WER therefore mixes recognition and style effects; the target-word error rate isolates the names.
- **MUSAN's music annotations** (`musan/music/*/ANNOTATIONS`: id, genre, vocals Y/N, artist) mark 419 of 645 tracks
  as instrumental; only those are used.
- **NB-Whisper's English output needs its own prompt:** with Whisper's usual `task=translate` it answers in
  Norwegian; its card uses `task=transcribe, language=en`. On a CPU test with NB-Whisper tiny that moved chrF++ on
  FLEURS from 18 to 52 (6 clips).
- **CTranslate2 generates `max_length / 2` tokens for Whisper** (OpenAI's half-context sample length), so a token
  cap passed as `max_length` silently halves. The benchmark uses one 224-per-window budget for everyone.
- **faster-whisper's default suppressed tokens hurt NB-Whisper:** its default (`suppress_tokens=[-1]`, "non-speech
  tokens") suppresses tokens NB-Whisper uses: in a CPU test, NB-Whisper tiny on CTranslate2 wrote "mye *i* felles med
  oppførselen *i* løver" instead of "*til* felles … *til* løver". Passing the model's own `generation_config.json`
  `suppress_tokens` (what transformers uses) restores it; `bench/models.py` does that.
- **Base Qwen3-ASR does not do Norwegian:** in CPU tests, `Qwen/Qwen3-ASR-0.6B` (language auto-detected) labelled
  Norwegian speech as Swedish and transcribed it in Swedish ("En lövflug uppförer…"), 75–88% WER on a few clips.
- **Whisper sequential long-form can repeat a sentence at window boundaries** (seen with NB-Whisper tiny on
  CTranslate2 at ~55 s); the long-form WER in `speed` captures this.
- **Reading-optimised mode removes disfluencies** (*som som* → *som*), which counts as deletions against NPSC's
  verbatim references, by design. Compare `-vb` systems against NPSC.

## License

[Apache License 2.0](LICENSE), the same licence as Nordlyd and NB-Whisper; see also [NOTICE](NOTICE).
`third_party/nordlyd_inference.py` is the National Library of Norway's helper, also Apache-2.0. Models are not redistributed here; each keeps its own licence. Files in
`results/raw/` include reference transcripts from FLEURS (CC BY 4.0, Google) and NPSC (CC0, National Library of
Norway / Språkbanken), NB Samtale and NST (CC0, Språkbanken); audio is not committed, and `bench/data.py` downloads
it from the original sources. MUSAN (OpenSLR 17) is CC BY 4.0. Norsk Ordbank (Språkbanken; owned by the University of
Bergen and Språkrådet) is used under CC BY 4.0 for the lenient scorer and is downloaded, not redistributed.

## Troubleshooting

- `torch cannot see the GPU`: `nvidia-smi` works but CUDA fails → `sudo modprobe nvidia_uvm`, or reboot after a driver update.
- vLLM OOM at start-up: it pre-allocates `gpu_memory_utilization` (0.6 = 14 GB) of the card. Close other GPU users.
- CTranslate2 cannot find `libcublas.so.12` / `libcudnn*.so.9`: the CUDA libraries come with the PyTorch wheels;
  `bench/models.py` imports torch first so they are loaded. If it still fails, add the venv's
  `site-packages/nvidia/{cublas,cudnn}/lib` to `LD_LIBRARY_PATH`.
- For stable timings: keep the node otherwise idle. Each result's metadata records the git commit, library versions,
  dataset revisions, and the GPU's clocks, power, temperature and persistence mode at the time of the run.
