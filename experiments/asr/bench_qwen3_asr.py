#!/usr/bin/env python3
"""Benchmark Qwen/Qwen3-ASR-0.6B (Apache-2.0) on the frozen public eval suite
and inspect exact parameter + ZH/EN vocabulary pruning math for KVoice-ASR-Nano.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from kvoice_asr.data import load_jsonl  # noqa: E402


# Check if a decoded token string is pure ZH/EN/ASCII/punct/digits/whitespace/special
_ALLOWED_ZHEN_RE = re.compile(
    r"^[\x00-\x7f\u2000-\u206f\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef\u2581]+$"
)


def inspect_model_and_vocab(model: torch.nn.Module, processor: Any) -> dict[str, Any]:
    enc_params = 0
    embed_params = 0
    dec_layer_params = 0
    other_params = 0

    for name, p in model.named_parameters():
        n = p.numel()
        if "audio_tower" in name or "audio_encoder" in name:
            enc_params += n
        elif "embed_tokens" in name or "lm_head" in name:
            embed_params += n
        elif ".layers." in name:
            dec_layer_params += n
        else:
            other_params += n

    total_params = enc_params + embed_params + dec_layer_params + other_params
    tok = processor.tokenizer
    vocab = tok.get_vocab()
    special_ids = set(tok.all_special_ids)
    kept_zhen = 0
    for token_str, tid in vocab.items():
        if tid in special_ids or tid < 256:
            kept_zhen += 1
            continue
        try:
            decoded = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            decoded = token_str
        if decoded and _ALLOWED_ZHEN_RE.match(decoded):
            kept_zhen += 1

    return {
        "total_params_m": round(total_params / 1e6, 2),
        "audio_encoder_params_m": round(enc_params / 1e6, 2),
        "embed_lm_head_params_m": round(embed_params / 1e6, 2),
        "decoder_layers_params_m": round(dec_layer_params / 1e6, 2),
        "other_params_m": round(other_params / 1e6, 2),
        "vocab_total": len(vocab),
        "vocab_zhen_ascii_and_special": kept_zhen,
        "vocab_prunable_non_zhen": len(vocab) - kept_zhen,
    }


def extract_transcript_text(raw_output: str) -> str:
    """Strip Qwen3-ASR structured prefix (e.g. 'language Chinese<asr_text>...') cleanly."""
    s = (raw_output or "").strip()
    if "<asr_text>" in s:
        s = s.split("<asr_text>", 1)[1]
    for marker in ("<|im_end|>", "<|endoftext|>"):
        if marker in s:
            s = s.split(marker, 1)[0]
    return s.strip()


@torch.no_grad()
def run_qwen3_asr_eval(
    model_id: str,
    eval_dir: Path,
    out_dir: Path,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_records = load_jsonl(eval_dir / "eval.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"[qwen3-asr] Loading {model_id} on {device} ({dtype})...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    anatomy = inspect_model_and_vocab(model, processor)
    print(f"[anatomy] {json.dumps(anatomy, ensure_ascii=False)}", flush=True)

    preds_map: dict[str, dict[str, Any]] = {}
    pred_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(eval_records, start=1):
        wav_path = eval_dir / rec["audio_path"]
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)

        messages = [
            {
                "role": "user",
                "content": [{"type": "audio", "audio": wav}],
            }
        ]
        t0 = time.perf_counter()
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Ensure input_features time dim is a multiple of 100 (n_window * 2) if processor didn't pad
        if "input_features" in inputs and inputs["input_features"].shape[-1] % 100 != 0:
            rem = 100 - (inputs["input_features"].shape[-1] % 100)
            inputs["input_features"] = torch.nn.functional.pad(inputs["input_features"], (0, rem))
            if "input_features_mask" in inputs:
                inputs["input_features_mask"] = torch.nn.functional.pad(inputs["input_features_mask"], (0, rem))
        inputs = {
            k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()
        }
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        new_ids = gen_ids[0, prompt_len:]
        raw_out = processor.decode(new_ids, skip_special_tokens=False)
        hyp = extract_transcript_text(raw_out)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        row = {
            "id": rec["id"],
            "category": rec["category"],
            "ref": rec["text"],
            "hyp": hyp,
            "raw_out": raw_out,
            "audio_sec": rec["duration_sec"],
            "infer_ms": round(infer_ms, 2),
        }
        pred_rows.append(row)
        preds_map[rec["id"]] = row

        if idx % 50 == 0 or idx == len(eval_records):
            print(f"[qwen3-asr] {idx}/{len(eval_records)} sample: ref={rec['text'][:24]!r} -> hyp={hyp[:24]!r}", flush=True)

    preds_path = out_dir / "qwen3_asr_0.6b_preds.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for r in pred_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = score_asr.score_predictions(eval_records, preds_map)
    full_report = {
        "model_id": model_id,
        "device": str(device),
        "anatomy": anatomy,
        "metrics": report,
    }
    report_path = out_dir / "qwen3_asr_0.6b_report.json"
    report_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qwen3-asr] OVERALL: {json.dumps(report['overall'], ensure_ascii=False)}", flush=True)
    for cat, st in report["per_category"].items():
        print(f"  [{cat}] {st}", flush=True)
    return full_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "artifacts" / "step2_1_baselines")
    args = parser.parse_args(argv)
    run_qwen3_asr_eval(args.model_id, args.eval_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
