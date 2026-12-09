"""Thin, uniform wrappers around Nordlyd (qwen-asr) and NB-Whisper (transformers).

Every backend exposes  transcribe(audios: list[np.ndarray], lang: "nob"|"nno") -> list[dict]
with keys text, truncated, n_tokens. Audio is 16 kHz mono float32. Decoding is greedy everywhere.
"""
from __future__ import annotations

import numpy as np

from bench.common import MODELS, SYSTEMS

SR = 16000


def token_budget(seconds: float) -> int:
    """Generous cap: ~20 tokens/s of audio (Norwegian speech is ~5-8). Hitting it == runaway."""
    return int(64 + 20 * seconds)


def resolve(model_key: str) -> str:
    """Download a pinned snapshot and return its local path."""
    from huggingface_hub import snapshot_download

    repo, rev = MODELS[model_key]
    # NB-Whisper repos also carry ~35 GB of GGML/Flax/.bin duplicates, openai/whisper-large-v3 an fp32 copy;
    # fetch only what transformers needs.
    return snapshot_download(repo, revision=rev, allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"], ignore_patterns=["*fp32*"])


class NordlydTransformers:
    def __init__(self, model_key: str, style: str, device="cuda:0", dtype="bfloat16"):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.style, self.device = style, device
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
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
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

    def __init__(self, model_key: str, style: str, gpu_memory_utilization=0.6, max_model_len=8192,
                 max_num_seqs=32):
        from qwen_asr import Qwen3ASRModel

        self.style = style
        self.wrapper = Qwen3ASRModel.LLM(model=resolve(model_key), dtype="bfloat16",
                                         gpu_memory_utilization=gpu_memory_utilization,
                                         max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                                         max_new_tokens=token_budget(300))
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


class Whisper:
    """NB-Whisper / OpenAI Whisper via the HF ASR pipeline. Clips >30 s are chunked (chunk_length_s=30, stride default)."""

    LANG = {"nob": "no", "nno": "nn", "eng": "no"}  # eng = Norwegian speech -> English text (task=translate)

    def __init__(self, model_key: str, device="cuda:0", dtype="bfloat16"):
        import torch
        from transformers import pipeline

        self.pipe = pipeline("automatic-speech-recognition", model=resolve(model_key),
                             torch_dtype=getattr(torch, dtype), device=device, chunk_length_s=30)
        self.tok = self.pipe.tokenizer

    def transcribe(self, audios, lang, keywords=""):
        if keywords:
            raise ValueError("keywords not supported for Whisper here")
        gen = dict(task="translate" if lang == "eng" else "transcribe", language=self.LANG[lang],
                   num_beams=1, do_sample=False)
        outs = self.pipe([{"raw": a, "sampling_rate": SR} for a in audios], batch_size=len(audios),
                         generate_kwargs=gen)
        res = []
        for a, o in zip(audios, outs):
            text = o["text"].strip()
            n = len(self.tok(text, add_special_tokens=False).input_ids)
            # Whisper caps at 448 tokens per 30 s window; near that cap almost always means a repetition loop.
            windows = max(1, int(np.ceil(len(a) / SR / 30)))
            res.append(dict(text=text, truncated=n >= 440 * windows, n_tokens=n))
        return res


def load_system(name: str, backend="transformers", device="cuda:0", dtype="bfloat16", **kw):
    spec = SYSTEMS[name]
    if spec["kind"] == "nordlyd":
        if backend == "vllm":
            return NordlydVLLM(spec["model"], spec["style"], **kw)
        return NordlydTransformers(spec["model"], spec["style"], device=device, dtype=dtype)
    if backend != "transformers":
        raise ValueError(f"{name}: only the transformers backend is supported")
    return Whisper(spec["model"], device=device, dtype=dtype)
