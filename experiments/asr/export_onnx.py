#!/usr/bin/env python3
"""Export trained Route A or Route B ASR checkpoint to FP32 + Selective INT8 ONNX bundle.

Outputs a self-contained pure-ONNX release directory with:
- `asr_fp32.onnx` (and `asr_int8.onnx`, keeping `ctc_head` in FP32 for crisp token probabilities)
- `vocab.json` (zero-dependency bilingual CTC tokenizer)
- `whisper_mel_filters.bin` (201x80 float32 Slaney mel filterbank)
- `policy.json` (SHA-256 digests, tensor contract, CPU RTF benchmarks)
- `test_vectors.json` (deterministic cross-language golden vectors for `@kvoice/runtime`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ASR_DIR = Path(__file__).resolve().parent
if str(ASR_DIR) not in sys.path:
    sys.path.insert(0, str(ASR_DIR))

from kvoice_asr.features import SR, load_mel_filters, save_mel_filters  # noqa: E402
from kvoice_asr.model_a import ConformerCtcModel, RouteAConfig  # noqa: E402
from kvoice_asr.model_b import RouteBConfig, WhisperEncoderCtcModel  # noqa: E402
from kvoice_asr.runtime import KVoiceOnnxAsr, sha256_file  # noqa: E402
from kvoice_asr.tokenizer import BilingualCtcTokenizer  # noqa: E402


class _ExportWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, mel_features: torch.Tensor) -> torch.Tensor:
        return self.model(mel_features, None)


def load_model_from_checkpoint(ckpt_path: Path) -> tuple[torch.nn.Module, dict[str, Any], BilingualCtcTokenizer]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    route = meta["route"]
    cfg_dict = meta["config"]

    if route == "a":
        model = ConformerCtcModel(RouteAConfig(**cfg_dict))
    elif route == "b":
        model = WhisperEncoderCtcModel(RouteBConfig(**cfg_dict))
    else:
        raise ValueError(f"Unsupported route in checkpoint: {route}")

    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    merges = [tuple(p) for p in ckpt.get("vocab_en_merges", [])]
    tok = BilingualCtcTokenizer(tokens=ckpt["vocab_tokens"], en_merges=merges)
    return model, ckpt, tok


def export_bundle(
    ckpt_path: Path,
    out_dir: Path,
    *,
    quantize_int8: bool = True,
    bench_threads: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ckpt, tokenizer = load_model_from_checkpoint(ckpt_path)
    route = ckpt["meta"]["route"]

    # 1. Save tokenizer + mel filterbank
    vocab_path = out_dir / "vocab.json"
    tokenizer.save(vocab_path)
    mel_path = out_dir / "whisper_mel_filters.bin"
    save_mel_filters(mel_path, load_mel_filters())

    # 2. Export variable-length FP32 ONNX (dynamic batch & time axes)
    fp32_path = out_dir / "asr_fp32.onnx"
    wrapper = _ExportWrapper(model).eval()
    dummy = torch.randn(1, 80, 200, dtype=torch.float32)  # 2.0s sample
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(fp32_path),
        input_names=["mel_features"],
        output_names=["logits"],
        dynamic_axes={
            "mel_features": {0: "batch", 2: "n_frames"},
            "logits": {0: "batch", 1: "out_frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))

    # 3. Selective Dynamic INT8 Quantization (exclude final ctc_head MatMul/Gemm nodes)
    files_meta: dict[str, Any] = {
        "asr_fp32": {
            "filename": fp32_path.name,
            "size_bytes": fp32_path.stat().st_size,
            "size_mb": round(fp32_path.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(fp32_path),
        },
        "vocab": {
            "filename": vocab_path.name,
            "size_bytes": vocab_path.stat().st_size,
            "sha256": sha256_file(vocab_path),
        },
        "whisper_mel_filters": {
            "filename": mel_path.name,
            "size_bytes": mel_path.stat().st_size,
            "sha256": sha256_file(mel_path),
        },
    }

    int8_path = out_dir / "asr_int8.onnx"
    if quantize_int8:
        model_proto = onnx.load(str(fp32_path))
        exclude_nodes = [
            node.name
            for node in model_proto.graph.node
            if node.name and ("ctc_head" in node.name.lower())
        ]
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=exclude_nodes,
        )
        files_meta["asr_int8"] = {
            "filename": int8_path.name,
            "size_bytes": int8_path.stat().st_size,
            "size_mb": round(int8_path.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(int8_path),
            "excluded_fp32_nodes": exclude_nodes,
        }

    # 4. Benchmark CPU speed (5.0s deterministic synthetic tone) + produce golden test vectors
    rt_fp32 = KVoiceOnnxAsr(fp32_path, vocab_path, mel_path, threads=bench_threads)
    rt_active = (
        KVoiceOnnxAsr(int8_path, vocab_path, mel_path, threads=bench_threads)
        if quantize_int8
        else rt_fp32
    )

    sil_1s = np.zeros(SR, dtype=np.float32)
    t5 = np.arange(5 * SR, dtype=np.float32) / SR
    tone_5s = (0.2 * np.sin(2.0 * np.pi * 440.0 * t5)).astype(np.float32)

    # Warmup + measure 5s CPU latency
    _ = rt_active.transcribe(tone_5s)
    runs_ms = []
    for _ in range(5):
        res_5s = rt_active.transcribe(tone_5s)
        runs_ms.append(res_5s["latency_ms"])
    med_5s_ms = float(np.median(runs_ms))

    res_sil = rt_active.transcribe(sil_1s)
    res_fp32_5s = rt_fp32.transcribe(tone_5s)

    # Check FP32 PyTorch vs ONNX numerical parity on 1s silence
    with torch.no_grad():
        mel_sil = torch.from_numpy(rt_fp32.mel(sil_1s)[None, :, :])
        pt_logits = wrapper(mel_sil).numpy()
    ort_logits = rt_fp32._sess.run(None, {rt_fp32._input_name: rt_fp32.mel(sil_1s)[None, :, :]})[0]
    max_onnx_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    policy_doc = {
        "bundle_id": f"kvoice-asr-route-{route}",
        "route": route,
        "architecture": ckpt["meta"]["config"],
        "sample_rate_hz": SR,
        "n_mels": 80,
        "hop_length": 160,
        "subsample_factor": 4,
        "vocab_size": tokenizer.vocab_size,
        "files": files_meta,
        "benchmarks_cpu": {
            "threads": bench_threads,
            "utterance_5s_median_ms": round(med_5s_ms, 2),
            "utterance_5s_rtf": round((med_5s_ms / 1000.0) / 5.0, 4),
            "pt_vs_onnx_fp32_max_diff": round(max_onnx_diff, 7),
        },
    }
    (out_dir / "policy.json").write_text(
        json.dumps(policy_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    test_vectors = {
        "bundle_id": policy_doc["bundle_id"],
        "tolerance": 1e-3,
        "vectors": [
            {
                "name": "pure_silence_1s",
                "generator": "zeros(16000)",
                "expected_text": res_sil["text"],
                "expected_logits_shape": res_sil["logits_shape"],
            },
            {
                "name": "sine_440hz_5s",
                "generator": "0.2*sin(2*pi*440*t[:80000])",
                "expected_text_int8": res_5s["text"],
                "expected_text_fp32": res_fp32_5s["text"],
                "expected_logits_shape": res_5s["logits_shape"],
            },
        ],
    }
    (out_dir / "test_vectors.json").write_text(
        json.dumps(test_vectors, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[export] Route {route.upper()} -> {out_dir}\n"
        f"  FP32={files_meta['asr_fp32']['size_mb']:.2f} MB  "
        f"INT8={files_meta.get('asr_int8', {}).get('size_mb', 0):.2f} MB\n"
        f"  5s CPU ({bench_threads}T) median={med_5s_ms:.1f} ms (RTF={(med_5s_ms/5000.0):.4f})  "
        f"PT-vs-ONNX max_diff={max_onnx_diff:.2e}"
    )
    return policy_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export KVoice ASR checkpoint to ONNX bundle")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-int8", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    export_bundle(args.ckpt, args.out_dir, quantize_int8=not args.no_int8, bench_threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
