# Vendored from https://huggingface.co/NbAiLab/nordlyd-asr-qwen17B-dec26preview/blob/118c1229cbb46bb94ea4dc9e7eac3bbddf1f257f/inference.py
# Apache-2.0, (c) National Library of Norway. Unmodified apart from this header.
"""Explicit Nordlyd prompt handling for Transformers and offline vLLM.

This is an optional local helper, not remote model code. No monkey-patching of
Qwen's language validator, chat template, or model implementation is required.
"""
from __future__ import annotations

import argparse
import json
import warnings
import re

MARKERS = {"no": "<lang_no>", "en": "<lang_en>"}
LANGUAGE_TAG = re.compile(r"<lang_([a-z]+)>")

def parse_tagged(text, *, strict=True):
    """Return raw tagged text, marker-free text and exact plain-text char offsets.

    Tolerant mode retains malformed/unsupported output as diagnostics for evaluation.
    It must not silently discard a language marker produced by the model.
    """
    if '<asr_text>' in text:
        prefix, text = text.split('<asr_text>', 1)
        if not prefix.startswith('language '):
            raise ValueError('Malformed assistant prefix')
    raw = text.strip()
    matches = list(LANGUAGE_TAG.finditer(raw))
    errors = []
    if not matches or matches[0].start() != 0:
        errors.append('missing_initial_marker')
    spans, plain, previous = [], '', None
    leading = raw[:matches[0].start()].strip() if matches else raw
    if leading:
        plain = leading
    for index, match in enumerate(matches):
        lang = match.group(1)
        end = matches[index+1].start() if index+1 < len(matches) else len(raw)
        segment = raw[match.end():end].strip()
        if lang not in MARKERS: errors.append('unsupported_marker:'+lang)
        if lang == previous: errors.append('duplicate_marker')
        if not segment: errors.append('empty_span')
        if segment:
            if plain: plain += ' '
            start = len(plain); plain += segment
            spans.append(dict(language=lang,text=segment,start_char=start,end_char=len(plain)))
        previous = lang
    if strict and errors:
        raise ValueError('Invalid tagged transcript: '+', '.join(errors))
    return dict(raw_tagged_text=raw,text=plain,language_spans=spans,errors=errors)


def alignment_input(text):
    """Keep ordered spans beside clean text; do not choose an aligner language."""
    parsed = parse_tagged(text)
    return dict(text=parsed['text'], language_spans=parsed['language_spans'])


def label_aligned_words(aligned_words, parsed):
    """Map aligner words only when their concatenated whitespace tokens agree.

    Fail rather than assign wrong languages after aligner tokenization changes.
    Callers can provide an explicit character alignment for other tokenizations.
    """
    expected = [(word, span['language']) for span in parsed['language_spans'] for word in span['text'].split()]
    if [x['text'] for x in aligned_words] != [word for word,_ in expected]:
        raise ValueError('Aligner word segmentation differs; explicit text alignment is required')
    return [dict(row, language=lang) for row,(_,lang) in zip(aligned_words,expected)]


MODEL_ID = "NbAiLab/nordlyd-asr-qwen17B-dec26preview-v2"
ALIGNER_ID = "NbAiLab/nordlyd-forcedaligner-qwen06B-nov26preview"
ALIGNER_REVISION = "d5a3eee43e9b92223ba7bd386ad91443d58ecf8f"
LANGUAGES = {"nob": "Norwegian", "nno": "Norwegian Nynorsk", "eng": "English"}
STYLES = {"reading_optimised": "", "verbatim": "<verbatim>"}


def make_prompt(processor, target_lang="nob", style="reading_optimised", keywords=""):
    """Keywords are SYSTEM text; style is USER text; language is an assistant prefix."""
    if target_lang not in LANGUAGES or style not in STYLES:
        raise ValueError("Use target_lang nob/nno/eng and style reading_optimised/verbatim")
    user = [{"type": "audio", "audio": None}]
    if STYLES[style]:
        user.append({"type": "text", "text": "\n" + STYLES[style]})
    messages = [{"role": "system", "content": keywords}, {"role": "user", "content": user}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(rendered, str):
        raise TypeError("Expected one rendered prompt string")
    return rendered + "language " + LANGUAGES[target_lang] + "<asr_text>"


def read_audio(path):
    """Read a local file, downmix and resample without trimming speech or silence."""
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        factor = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // factor, int(sr) // factor)
    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Audio must contain finite samples")
    return audio


def check_alignment(duration, target_lang):
    if target_lang == "eng":
        raise ValueError("Do not force-align English translations to Norwegian speech")
    if duration > 180:
        raise ValueError("Alignment example is limited to 180 s; split audio and transcribe each segment first")


class NordlydASR:
    def __init__(self, model=MODEL_ID, backend="transformers", device="cuda:0",
                 max_new_tokens=4096, gpu_memory_utilization=.6, max_model_len=32768):
        import torch
        from qwen_asr import Qwen3ASRModel

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.backend, self.max_new_tokens = backend, max_new_tokens
        if backend == "transformers":
            self.wrapper = Qwen3ASRModel.from_pretrained(model, dtype=torch.bfloat16, device_map=device)
            self.wrapper.model.eval()
        elif backend == "vllm":
            self.wrapper = Qwen3ASRModel.LLM(
                model=model, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len, max_num_seqs=1, max_new_tokens=max_new_tokens,
            )
        else:
            raise ValueError("backend must be transformers or vllm")
        self.processor = self.wrapper.processor
        self.processor.tokenizer.padding_side = "left"
        self.aligner = None

    def load_aligner(self, model=ALIGNER_ID, device="cuda:0", revision=ALIGNER_REVISION):
        import torch
        from qwen_asr import Qwen3ForcedAligner

        kwargs = {"dtype": torch.bfloat16, "device_map": device}
        if revision:
            kwargs["revision"] = revision
        self.aligner = Qwen3ForcedAligner.from_pretrained(model, **kwargs)
        return self

    def transcribe(self, path, target_lang="nob", style="reading_optimised", keywords="",
                   timestamps=False, preserve_language=False):
        if preserve_language and timestamps:
            raise ValueError("Align marker-free spans separately")
        if preserve_language:
            keywords = "<notranslate>" + (" " + keywords if keywords else "")
        audio = read_audio(path)
        duration = len(audio) / 16000
        if duration > 1200:
            raise ValueError("This example accepts at most 1200 s; split longer recordings explicitly")
        if timestamps:
            check_alignment(duration, target_lang)
            if self.aligner is None:
                raise ValueError("Call load_aligner() before requesting timestamps")
        prompt = make_prompt(self.processor, target_lang, style, keywords)
        eos = self.processor.tokenizer.eos_token_id
        if self.backend == "vllm":
            from vllm import SamplingParams

            params = SamplingParams(temperature=0, max_tokens=self.max_new_tokens,
                                    stop_token_ids=[eos], skip_special_tokens=True)
            request = {"prompt": prompt, "multi_modal_data": {"audio": [audio]}}
            generated = self.wrapper.model.generate([request], sampling_params=params, use_tqdm=False)
            output = generated[0].outputs[0]
            text, truncated = output.text.strip(), output.finish_reason == "length"
        else:
            import torch

            model = self.wrapper.model
            batch = self.processor(text=[prompt], audio=[audio], sampling_rate=16000,
                                   return_tensors="pt", padding=True, truncation=False)
            prefix_length = batch["input_ids"].shape[1]
            inputs = {}
            for key in ("input_ids", "attention_mask", "input_features", "feature_attention_mask"):
                if key in batch:
                    item = batch[key].to(model.device)
                    inputs[key] = item.to(model.dtype) if item.is_floating_point() else item
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
                                        eos_token_id=eos, pad_token_id=self.processor.tokenizer.pad_token_id,
                                        use_cache=True)
            sequences = output.sequences if hasattr(output, "sequences") else output
            tokens = sequences[0, prefix_length:]
            truncated = len(tokens) >= self.max_new_tokens and (not len(tokens) or int(tokens[-1]) != eos)
            text = self.processor.tokenizer.decode(tokens.cpu(), skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False).strip()
        if truncated:
            warnings.warn("Generation reached its token limit; output may be incomplete or repetitive")
        result = {"text": text, "target_lang": target_lang, "style": style,
                  "duration_seconds": duration, "truncated": truncated, "timestamps": None}
        if timestamps:
            result["timestamps"] = []
            if text:
                spans = self.aligner.align(audio=(audio, 16000), text=text, language="Norwegian")[0]
                result["timestamps"] = [{"text": s.text, "start": s.start_time, "end": s.end_time}
                                        for s in spans]
        if preserve_language:
            result.update(parse_tagged(text, strict=False))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--target-lang", choices=LANGUAGES, default="nob")
    parser.add_argument("--style", choices=STYLES, default="reading_optimised")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.6)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--notranslate", action="store_true")
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--aligner-device", default="cuda:0")
    args = parser.parse_args()
    if args.timestamps:
        check_alignment(len(read_audio(args.audio)) / 16000, args.target_lang)
    model = NordlydASR(model=args.model, backend=args.backend, device=args.device,
                      max_new_tokens=args.max_new_tokens, gpu_memory_utilization=args.gpu_memory_utilization,
                      max_model_len=args.max_model_len)
    if args.timestamps:
        model.load_aligner(device=args.aligner_device)
    print(json.dumps(model.transcribe(args.audio, target_lang=args.target_lang, style=args.style,
                                     keywords=args.keywords, timestamps=args.timestamps,
                                     preserve_language=args.notranslate), ensure_ascii=False))


if __name__ == "__main__":
    main()
