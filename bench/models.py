"""Thin, uniform wrappers around every system under test.

Every backend exposes  transcribe(audios: list[np.ndarray], lang: "nob"|"nno"|"eng", keywords="") -> list[dict]
with keys text, truncated, n_tokens (+ detected_language for base Qwen3-ASR). Audio is 16 kHz mono float32.

Fairness rules applied here (see README "Method"):
  - One token budget for every family and engine: token_budget(seconds) = min(64 + 20·s, 224 per started 30 s).
    224 is Whisper's own per-window sample length (half its 448-token context; CTranslate2 enforces it), so every
    system gets the same cap. Normal Norwegian speech needs ~150 tokens per 30 s. Hitting it = `truncated`.
  - Greedy unless the system spec asks for beams. No temperature fallback anywhere.
  - Each model is prompted the way its authors document: Nordlyd via NB's make_prompt(); base Qwen3-ASR via
    qwen_asr.transcribe(); Whisper with language/task tokens, and for >30 s audio the NB-Whisper card's
    recommendation (chunk_length_s=28, return_timestamps=True).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from bench.common import MODELS, SYSTEMS

SR = 16000
WHISPER_MAX_NEW = 224          # Whisper's sample length per 30 s window (n_text_ctx // 2), as in OpenAI's decoder
CT2_CACHE = Path(os.environ.get("NB_CT2_CACHE", Path.home() / ".cache" / "nordlyd-bench" / "ct2"))


def token_budget(seconds: float) -> int:
    """Same cap for every system: ~20 tokens/s, at most 224 per started 30 s window. Hitting it == runaway."""
    import math
    return int(min(64 + 20 * seconds, WHISPER_MAX_NEW * max(1, math.ceil(seconds / 30))))


def resolve(model_key: str) -> str:
    """Download a pinned snapshot and return its local path."""
    from huggingface_hub import snapshot_download

    repo, rev = MODELS[model_key]
    # NB-Whisper repos also carry ~35 GB of GGML/Flax/.bin duplicates, openai/whisper-large-v3 an fp32 copy;
    # fetch only what transformers needs.
    return snapshot_download(repo, revision=rev, allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"], ignore_patterns=["*fp32*"])


class NordlydTransformers:
    def __init__(self, model_key: str, style: str, device="cuda:0", dtype="bfloat16", beams=1):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.style, self.device, self.beams = style, device, beams
        self.wrapper = Qwen3ASRModel.from_pretrained(resolve(model_key), dtype=getattr(torch, dtype),
                                                     device_map=device)
        self.model = self.wrapper.model.eval()
        self.processor = self.wrapper.processor
        self.processor.tokenizer.padding_side = "left"
        self.tok = self.processor.tokenizer

    def transcribe(self, audios, lang, keywords=""):
        import torch
        from third_party.nordlyd_inference import make_prompt

        prompt = make_prompt(self.processor, lang, self.style, keywords)
        max_new = token_budget(max(len(a) for a in audios) / SR)
        batch = self.processor(text=[prompt] * len(audios), audio=list(audios), sampling_rate=SR,
                               return_tensors="pt", padding=True, truncation=False)
        prefix = batch["input_ids"].shape[1]
        inputs = {}
        for k in ("input_ids", "attention_mask", "input_features", "feature_attention_mask"):
            if k in batch:
                v = batch[k].to(self.model.device)
                inputs[k] = v.to(self.model.dtype) if v.is_floating_point() else v
        with torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=False, num_beams=self.beams, max_new_tokens=max_new,
                                      eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id,
                                      use_cache=True)
        seqs = out.sequences if hasattr(out, "sequences") else out
        res = []
        for row in seqs[:, prefix:].cpu():
            ids = row.tolist()
            eos_at = [i for i, t in enumerate(ids) if t in (self.tok.eos_token_id, self.tok.pad_token_id)]
            n = eos_at[0] if eos_at else len(ids)
            text = self.tok.decode(ids[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            res.append(dict(text=text.strip(), truncated=not eos_at, n_tokens=n))
        return res


class NordlydVLLM:
    """Offline vLLM engine. One generate() call with all requests -> continuous batching."""

    def __init__(self, model_key: str, style: str, gpu_memory_utilization=0.6, max_model_len=16384,
                 max_num_seqs=32):
        from qwen_asr import Qwen3ASRModel

        self.style = style
        self.wrapper = Qwen3ASRModel.LLM(model=resolve(model_key), dtype="bfloat16",
                                         gpu_memory_utilization=gpu_memory_utilization,
                                         max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                                         max_new_tokens=token_budget(600))
        self.processor = self.wrapper.processor
        self.eos = self.processor.tokenizer.eos_token_id

    def transcribe(self, audios, lang, keywords=""):
        from vllm import SamplingParams
        from third_party.nordlyd_inference import make_prompt

        prompt = make_prompt(self.processor, lang, self.style, keywords)
        params = [SamplingParams(temperature=0, max_tokens=token_budget(len(a) / SR),
                                 stop_token_ids=[self.eos], skip_special_tokens=True) for a in audios]
        reqs = [{"prompt": prompt, "multi_modal_data": {"audio": [a]}} for a in audios]
        outs = self.wrapper.model.generate(reqs, sampling_params=params, use_tqdm=False)
        return [dict(text=o.outputs[0].text.strip(), truncated=o.outputs[0].finish_reason == "length",
                     n_tokens=len(o.outputs[0].token_ids)) for o in outs]


def speech_only(audio, pad_s=0.2):
    """Silero VAD (faster-whisper's bundled model): concatenate detected speech with short gaps; None if none."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions())
    if not ts:
        return None
    gap = np.zeros(int(pad_s * SR), np.float32)
    parts = []
    for t in ts:
        parts += [audio[max(0, t["start"] - int(pad_s * SR)):t["end"] + int(pad_s * SR)], gap]
    return np.concatenate(parts)


class VadGate:
    """Wraps any backend: decode only what Silero VAD calls speech; no speech -> empty transcript."""

    def __init__(self, inner):
        self.inner = inner

    def transcribe(self, audios, lang, keywords=""):
        trimmed = [speech_only(a) for a in audios]
        keep = [i for i, t in enumerate(trimmed) if t is not None]
        res = [dict(text="", truncated=False, n_tokens=0, vad="no speech") for _ in audios]
        if keep:
            for i, r in zip(keep, self.inner.transcribe([trimmed[i] for i in keep], lang, keywords)):
                res[i] = dict(r, vad=f"{len(trimmed[i]) / SR:.1f}s speech")
        return res


class QwenBase:
    """Base Qwen3-ASR through its own qwen_asr.transcribe(); language auto-detected (Norwegian is not in
    Qwen3-ASR's supported list, so it cannot be forced). Greedy per the model's generation_config."""

    def __init__(self, model_key: str, device="cuda:0", dtype="bfloat16", force_language=None):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.force_language = force_language
        self.wrapper = Qwen3ASRModel.from_pretrained(resolve(model_key), dtype=getattr(torch, dtype),
                                                     device_map=device, max_inference_batch_size=-1)
        self.tok = self.wrapper.processor.tokenizer

    def transcribe(self, audios, lang, keywords=""):
        from qwen_asr.inference.utils import parse_asr_output

        cap = token_budget(max(len(a) for a in audios) / SR)
        self.wrapper.max_new_tokens = cap
        # qwen_asr.transcribe() = _infer_asr() + parse_asr_output() (which also collapses repetitions). Call the
        # two steps ourselves so truncation is measured on the raw output, before the repetition clean-up.
        langs = [self.force_language] * len(audios)
        raws = self.wrapper._infer_asr([keywords or ""] * len(audios), list(audios), langs)
        res = []
        for raw in raws:
            detected, text = parse_asr_output(raw, user_language=self.force_language)
            n = len(self.tok(raw, add_special_tokens=False).input_ids)
            res.append(dict(text=text.strip(), truncated=n >= cap - 1, n_tokens=n, detected_language=detected))
        return res


class Whisper:
    """Whisper (NB or OpenAI) in transformers. <=30 s: model.generate() on padded 30 s windows (exact token
    counts and EOS check). >30 s: the HF pipeline with chunk_length_s=28 and return_timestamps=True, as the
    NB-Whisper model card recommends (without timestamps the chunk merge can duplicate text)."""

    LANG = {"nob": "no", "nno": "nn"}

    def __init__(self, model_key: str, device="cuda:0", dtype="bfloat16", beams=1, family="whisper", lang_map=None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

        path = resolve(model_key)
        self.device, self.dtype, self.beams = device, getattr(torch, dtype), beams
        self.family, self.lang_map = family, lang_map or {}
        self.processor = WhisperProcessor.from_pretrained(path)
        self.model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=self.dtype).to(device).eval()
        self.tok = self.processor.tokenizer
        self.special = set(self.tok.all_special_ids)
        self.pipe = pipeline("automatic-speech-recognition", model=self.model, tokenizer=self.tok,
                             feature_extractor=self.processor.feature_extractor, torch_dtype=self.dtype,
                             device=device)

    def task_language(self, lang):
        """English output per each family's own documentation: NB-Whisper's card uses task=transcribe with
        language=en; OpenAI Whisper uses task=translate (turbo was not trained for translation)."""
        if lang == "eng":
            return ("transcribe", "en") if self.family == "whisper" else ("translate", "no")
        return "transcribe", self.LANG[self.lang_map.get(lang, lang)]

    def _gen_kwargs(self, lang, max_new, keywords=""):
        task, language = self.task_language(lang)
        kw = dict(task=task, language=language, num_beams=self.beams, do_sample=False, max_new_tokens=max_new)
        if keywords:  # Whisper's context mechanism: previous-text prompt (the analogue of Nordlyd's keywords)
            import torch
            ids = self.processor.get_prompt_ids(keywords)
            # Whisper's context is 448 tokens: prompt (<= 223, as in training) + 4 control + budget (<= 224)
            limit = min(223, 448 - 4 - max_new - 1)
            if len(ids) > limit:
                ids = ids[:1].tolist() + ids[-(limit - 1):].tolist()   # keep <|startofprev|>, drop the oldest words
            kw["prompt_ids"] = torch.tensor(ids, device=self.device)
        return kw

    def transcribe(self, audios, lang, keywords=""):
        self._keywords = keywords
        short = [i for i, a in enumerate(audios) if len(a) <= 30 * SR]
        long_ = [i for i, a in enumerate(audios) if len(a) > 30 * SR]
        res = [None] * len(audios)
        if short:
            for i, r in zip(short, self._short([audios[i] for i in short], lang)):
                res[i] = r
        for i in long_:
            res[i] = self._long(audios[i], lang)
        return res

    def _short(self, audios, lang):
        import torch

        max_new = min(token_budget(max(len(a) for a in audios) / SR), WHISPER_MAX_NEW)
        feats = self.processor.feature_extractor(list(audios), sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            seqs = self.model.generate(input_features=feats.input_features.to(self.device, self.dtype),
                                       **self._gen_kwargs(lang, max_new, self._keywords))
        sot = self.tok.convert_tokens_to_ids("<|startoftranscript|>")
        out = []
        for row in seqs.cpu().tolist():
            if sot in row:   # with prompt_ids, some versions return <|startofprev|> prompt <|startoftranscript|> ...
                row = row[row.index(sot) + 1:]
            content = [t for t in row if t not in self.special]
            text = self.tok.decode(content, skip_special_tokens=True).strip()
            # transformers strips the end token from Whisper output, so detect the cap by length
            out.append(dict(text=text, truncated=len(content) >= max_new, n_tokens=len(content)))
        return out

    def _long(self, audio, lang):
        # chunks of one recording are decoded in batches of 8, as is standard for long-form pipelines
        o = self.pipe({"raw": audio, "sampling_rate": SR}, chunk_length_s=28, return_timestamps=True, batch_size=8,
                      generate_kwargs=self._gen_kwargs(lang, token_budget(28)))
        text = o["text"].strip()
        n = len(self.tok(text, add_special_tokens=False).input_ids)
        windows = max(1, int(np.ceil(len(audio) / SR / 28)))
        # approximate for chunked long-form (the pipeline hides per-window counts; timestamp tokens also count):
        # flags only when the total reaches every window's cap, so single-window runaways can be missed
        return dict(text=text, truncated=n >= windows * token_budget(28), n_tokens=n)


def ct2_path(model_key: str) -> Path:
    """CTranslate2 conversion (float16) of the pinned transformers snapshot; converted once, then cached."""
    import ctranslate2

    _, rev = MODELS[model_key]
    out = CT2_CACHE / f"{model_key}-{rev[:12]}-float16"
    if not (out / "model.bin").exists():
        print(f"converting {model_key} to CTranslate2 -> {out}", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        ctranslate2.converters.TransformersConverter(
            resolve(model_key), copy_files=["tokenizer.json", "preprocessor_config.json"],
        ).convert(str(out), quantization="float16", force=True)
    return out


class WhisperCT2:
    """Whisper through CTranslate2 (the faster-whisper engine): the optimised-engine counterpart to
    Nordlyd-on-vLLM. Weights are converted once from the same pinned transformers snapshot (float16).
    <=30 s: batched ctranslate2 generate() with the same prompt and token cap as Whisper above.
    >30 s: faster-whisper's sequential long-form decoding (greedy, no temperature fallback, no VAD, windows
    decoded independently)."""

    LANG = Whisper.LANG

    def __init__(self, model_key: str, device="cuda:0", dtype="float16", beams=1, family="whisper", lang_map=None):
        if device.startswith("cuda"):
            import torch  # noqa: F401  (loads the cuBLAS/cuDNN libraries from the torch wheels for ctranslate2)
        from faster_whisper import WhisperModel

        out = ct2_path(model_key)
        dev = "cuda" if device.startswith("cuda") else "cpu"
        index = int(device.split(":")[1]) if ":" in device else 0
        compute = "float16" if dev == "cuda" else "float32"
        self.fw = WhisperModel(str(out), device=dev, device_index=index, compute_type=compute)
        self.beams = beams
        # Use the model's own suppress list (generation_config.json), as transformers does. faster-whisper's default
        # (-1 = its "non-speech tokens") suppresses tokens NB-Whisper uses: e.g. "til felles" became "i felles".
        import json
        gen = json.loads((Path(resolve(model_key)) / "generation_config.json").read_text())
        self.suppress = sorted(set(gen.get("suppress_tokens") or []))
        self.family, self.lang_map = family, lang_map or {}

    task_language = Whisper.task_language

    def _tokenizer(self, lang):
        from faster_whisper.tokenizer import Tokenizer

        task, language = self.task_language(lang)
        return Tokenizer(self.fw.hf_tokenizer, multilingual=True, task=task, language=language)

    def transcribe(self, audios, lang, keywords=""):
        if keywords:
            raise ValueError("keywords not supported for Whisper here")
        res = [None] * len(audios)
        short = [i for i, a in enumerate(audios) if len(a) <= 30 * SR]
        if short:
            for i, r in zip(short, self._short([audios[i] for i in short], lang)):
                res[i] = r
        for i, a in enumerate(audios):
            if res[i] is None:
                res[i] = self._long(a, lang)
        return res

    def _short(self, audios, lang):
        import ctranslate2
        from faster_whisper.audio import pad_or_trim

        tok = self._tokenizer(lang)
        # Pad the audio (not the spectrogram) to 30 s, as transformers and OpenAI's whisper do: padding the log-mel
        # with zeros makes the padded region look like sound (0) instead of silence (about -1.5), and Whisper then
        # writes e.g. "t." on silent clips. Padding first gives the same features as transformers.
        feats = np.stack([pad_or_trim(self.fw.feature_extractor(np.pad(a, (0, 30 * SR - len(a)))))
                          for a in audios]).astype(np.float32)
        prompt = list(tok.sot_sequence) + [tok.no_timestamps]
        cap = token_budget(max(len(a) for a in audios) / SR)
        # CTranslate2's Whisper generates at most max_length // 2 tokens (OpenAI's sample_len = n_text_ctx // 2)
        out = self.fw.model.generate(
            ctranslate2.StorageView.from_array(feats), [prompt] * len(audios), beam_size=self.beams,
            max_length=2 * cap, suppress_blank=True, suppress_tokens=self.suppress)
        res = []
        for r in out:
            ids = [t for t in r.sequences_ids[0] if t < tok.eot]
            res.append(dict(text=tok.decode(ids).strip(), truncated=len(r.sequences_ids[0]) >= cap, n_tokens=len(ids)))
        return res

    def _long(self, audio, lang):
        # condition_on_previous_text=False: like the transformers chunked path, each window is decoded on its
        # own (conditioning also leaves no room for a token cap within the 448-token context)
        task, language = self.task_language(lang)
        segments, _ = self.fw.transcribe(audio, language=language, task=task,
                                         beam_size=self.beams, temperature=0.0, vad_filter=False,
                                         condition_on_previous_text=False, suppress_tokens=self.suppress)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        # CTranslate2 caps each 30 s window at 224 tokens (max_length 448 // 2) = the shared budget per window
        hit = any(len(s.tokens) >= WHISPER_MAX_NEW - 1 for s in segments)
        return dict(text=text, truncated=hit, n_tokens=sum(len(s.tokens) for s in segments))


class WhisperProd(WhisperCT2):
    """Whisper as typically deployed: faster-whisper transcribe() with its defaults (Silero VAD filter, no-speech
    threshold 0.6, log-prob threshold -1, compression-ratio check, temperature fallback, condition on previous
    text, beam 5). Same CTranslate2 weights and suppress list as WhisperCT2."""

    def transcribe(self, audios, lang, keywords=""):
        task, language = self.task_language(lang)
        res = []
        for a in audios:
            segments, _ = self.fw.transcribe(a, language=language, task=task, vad_filter=True,
                                             suppress_tokens=self.suppress)
            segments = list(segments)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            hit = any(len(seg.tokens) >= WHISPER_MAX_NEW - 1 for seg in segments)
            res.append(dict(text=text, truncated=hit, n_tokens=sum(len(seg.tokens) for seg in segments)))
        return res


def default_dtype(kind: str, device: str) -> str:
    """Each family's standard precision: Nordlyd/Qwen3-ASR bf16 (NB's card requires it), Whisper fp16."""
    if device == "cpu":
        return "float32"
    return "float16" if kind.startswith("whisper") else "bfloat16"


def load_system(name: str, backend="transformers", device="cuda:0", dtype=None, **kw):
    spec = SYSTEMS[name]
    beams = spec.get("beams", 1)
    dtype = dtype or default_dtype(spec["kind"], device)
    fam = dict(family=spec.get("family", "whisper"), lang_map=spec.get("lang_map"))
    if spec["kind"] == "nordlyd":
        if backend == "vllm":
            if beams != 1:
                raise ValueError(f"{name}: beam search is only wired up for the transformers backend")
            model = NordlydVLLM(spec["model"], spec["style"], **kw)
        else:
            model = NordlydTransformers(spec["model"], spec["style"], device=device, dtype=dtype, beams=beams)
        return VadGate(model) if spec.get("vad") else model
    if spec["kind"] == "qwen":
        if backend != "transformers":
            raise ValueError(f"{name}: only the transformers backend is supported")
        return QwenBase(spec["model"], device=device, dtype=dtype, force_language=spec.get("force_language"))
    if spec["kind"] == "whisper_prod":
        if backend != "ct2":
            raise ValueError(f"{name}: production Whisper runs on faster-whisper (--backend ct2)")
        return WhisperProd(spec["model"], device=device, **fam)
    if backend == "ct2":
        return WhisperCT2(spec["model"], device=device, beams=beams, **fam)
    if backend != "transformers":
        raise ValueError(f"{name}: backend {backend} not supported (transformers, ct2)")
    return Whisper(spec["model"], device=device, dtype=dtype, beams=beams, **fam)
