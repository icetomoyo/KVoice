#!/usr/bin/env python3
"""Export `KVoice-ASR-Transducer` (`18L AuT` + `Stateless RNN-T`) to `onnxruntime-node 1.31.1` ONNX + 4T CPU Bench.

Exports TWO ready-to-ship flavors from the EXACT SAME checkpoint (both clamped to `ir_version=10`):
  1. **Ultra-Compact (`~95 MB`)**: `enc_int4_b32.onnx` (`~89 MB`, INT4 b32 FP16s + INT8 conv2d)
                                   + `predictor_int8.onnx` (`~3.4 MB`) + `joiner_int8.onnx` (`~2.8 MB`)
  2. **Ultra-Fast Pure INT8 (`~174 MB`)**: `enc_int8.onnx` (`~168 MB`, Dynamic INT8 for ~50 ms 4T CPU!)
                                          + same `predictor_int8.onnx` + `joiner_int8.onnx`

Zero Python dependencies required at inference time!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import onnx
import soundfile as sf
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import WhisperFeatureExtractor

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_pro_step0_compress import compress_fp32_initializers_to_fp16_cast, make_ort_session  # noqa: E402
from export_aut_ctc_onnx import build_onnx_inputs  # noqa: E402
from export_qwen3_pro_onnx import CleanAuTEncoderProjWrapper  # noqa: E402
from rnnt_model import AuTRNNTModel  # noqa: E402
from rnnt_tokenizer import BilingualRNNTTokenizer  # noqa: E402


class CleanAuTRNNTEncoderWrapper(nn.Module):
    """Wraps `CleanAuTEncoderWrapper` + `enc_norm` + `enc_proj` -> outputs `(1, T, joiner_dim)`."""

    def __init__(self, model: AuTRNNTModel) -> None:
        super().__init__()
        self.aut_clean = CleanAuTEncoderProjWrapper(model.audio_tower, projector=None)
        self.enc_norm = model.enc_norm
        self.enc_proj = model.enc_proj

    def forward(
        self,
        chunked_mel: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_enc_indices: torch.Tensor,
    ) -> torch.Tensor:
        enc_raw = self.aut_clean(chunked_mel, attn_mask, valid_enc_indices)  # (1, T, 896)
        return self.enc_proj(self.enc_norm(enc_raw))  # (1, T, joiner_dim)


class CleanPredictorWrapper(nn.Module):
    """Takes `context_tokens (1, context_size)` -> outputs `(1, joiner_dim)`."""

    def __init__(self, predictor: nn.Module) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(self, context_tokens: torch.Tensor) -> torch.Tensor:
        return self.predictor(context_tokens)[:, 0, :]


class CleanJoinerWrapper(nn.Module):
    """Takes `enc_frame (1, joiner_dim)`, `dec_ctx (1, joiner_dim)` -> outputs `logits (1, V)`."""

    def __init__(self, joiner: nn.Module) -> None:
        super().__init__()
        self.joiner = joiner

    def forward(self, enc_frame: torch.Tensor, dec_ctx: torch.Tensor) -> torch.Tensor:
        return self.joiner(enc_frame, dec_ctx)


def _clamp_ir(onnx_path: Path, max_ir: int = 10) -> None:
    m = onnx.load(str(onnx_path))
    if m.ir_version > max_ir:
        m.ir_version = max_ir
        onnx.save(m, str(onnx_path))


def export_rnnt_bundle(
    ckpt_path: Path,
    tokenizer_path: Path,
    out_dir: Path,
    *,
    source_model_id: str = "Qwen/Qwen3-ASR-0.6B-hf",
    export_int8_enc: bool = True,
    block_size: int = 32,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = BilingualRNNTTokenizer.load(tokenizer_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    keep_enc = cfg.get("keep_encoder_layers")
    joiner_dim = int(cfg.get("joiner_dim", 512))
    ctx_size = int(cfg.get("context_size", 2))

    model = AuTRNNTModel.from_pretrained_aut(
        source_model_id,
        vocab_size=tok.vocab_size,
        joiner_dim=joiner_dim,
        context_size=ctx_size,
        keep_encoder_layers=keep_enc,
    )
    sd = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    model.load_state_dict(sd, strict=False)
    model.eval()

    # 1. Export Encoder FP32 -> INT4 b32 FP16s + INT8 conv2d (and optional Pure INT8)
    enc_wrap = CleanAuTRNNTEncoderWrapper(model).eval()
    enc_fp32 = out_dir / "_tmp_enc_fp32.onnx"
    cmel = torch.randn(3, 1, 128, 100)
    amask = torch.zeros(1, 1, 39, 39)
    vidx = torch.arange(39, dtype=torch.long)
    torch.onnx.export(
        enc_wrap,
        (cmel, amask, vidx),
        str(enc_fp32),
        input_names=["chunked_mel", "attn_mask", "valid_enc_indices"],
        output_names=["enc_proj"],
        dynamic_axes={
            "chunked_mel": {0: "num_chunks"},
            "attn_mask": {2: "enc_len", 3: "enc_len"},
            "valid_enc_indices": {0: "valid_len"},
            "enc_proj": {1: "valid_len"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Flavor A: INT4 b32 FP16s al0 + INT8 conv2d (~89 MB!)
    enc_int4 = out_dir / f"kvoice_asr_rnnt_enc_int4_b{block_size}.onnx"
    m_enc = onnx.load(str(enc_fp32))
    q_enc = MatMulNBitsQuantizer(m_enc, bits=4, block_size=block_size, is_symmetric=True, accuracy_level=0)
    q_enc.process()
    compress_fp32_initializers_to_fp16_cast(q_enc.model.model, min_elems=1024, quantize_conv_int8=True)
    q_enc.model.save_model_to_file(str(enc_int4), use_external_data_format=False)
    enc_int4_mb = round(enc_int4.stat().st_size / (1024 * 1024), 2)
    print(f"[export] Encoder INT4 -> {enc_int4.name} ({enc_int4_mb:.2f} MB)", flush=True)

    # Flavor B: Pure Dynamic INT8 (~168 MB, fastest CPU AVX2/VNNI!)
    enc_int8_mb = 0.0
    enc_int8 = out_dir / "kvoice_asr_rnnt_enc_int8.onnx"
    if export_int8_enc:
        quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QUInt8)
        _clamp_ir(enc_int8, 10)
        enc_int8_mb = round(enc_int8.stat().st_size / (1024 * 1024), 2)
        print(f"[export] Encoder INT8 -> {enc_int8.name} ({enc_int8_mb:.2f} MB)", flush=True)

    enc_fp32.unlink(missing_ok=True)

    # 2. Export Stateless Predictor -> INT8 (~3.4 MB)
    pred_wrap = CleanPredictorWrapper(model.predictor).eval()
    pred_fp32 = out_dir / "_tmp_pred_fp32.onnx"
    pred_int8 = out_dir / "kvoice_asr_rnnt_predictor_int8.onnx"
    torch.onnx.export(
        pred_wrap,
        (torch.zeros(1, ctx_size, dtype=torch.long),),
        str(pred_fp32),
        input_names=["context_tokens"],
        output_names=["dec_ctx"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(pred_fp32), str(pred_int8), weight_type=QuantType.QUInt8)
    _clamp_ir(pred_int8, 10)
    pred_fp32.unlink(missing_ok=True)
    pred_mb = round(pred_int8.stat().st_size / (1024 * 1024), 2)
    print(f"[export] Predictor INT8 -> {pred_int8.name} ({pred_mb:.2f} MB)", flush=True)

    # 3. Export Joiner -> INT8 (~2.8 MB)
    join_wrap = CleanJoinerWrapper(model.joiner).eval()
    join_fp32 = out_dir / "_tmp_join_fp32.onnx"
    join_int8 = out_dir / "kvoice_asr_rnnt_joiner_int8.onnx"
    torch.onnx.export(
        join_wrap,
        (torch.randn(1, joiner_dim), torch.randn(1, joiner_dim)),
        str(join_fp32),
        input_names=["enc_frame", "dec_ctx"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(join_fp32), str(join_int8), weight_type=QuantType.QUInt8)
    _clamp_ir(join_int8, 10)
    join_fp32.unlink(missing_ok=True)
    join_mb = round(join_int8.stat().st_size / (1024 * 1024), 2)
    print(f"[export] Joiner INT8 -> {join_int8.name} ({join_mb:.2f} MB)", flush=True)

    tok.save(out_dir / "rnnt_tokenizer.json")
    meta = {
        "name": "KVoice-ASR-Transducer",
        "license": "Apache-2.0",
        "vocab_size": tok.vocab_size,
        "joiner_dim": joiner_dim,
        "context_size": ctx_size,
        "enc_int4_onnx": enc_int4.name,
        "enc_int8_onnx": enc_int8.name if export_int8_enc else None,
        "predictor_onnx": pred_int8.name,
        "joiner_onnx": join_int8.name,
        "enc_int4_mb": enc_int4_mb,
        "enc_int8_mb": enc_int8_mb,
        "predictor_mb": pred_mb,
        "joiner_mb": join_mb,
        "total_int4_mb": round(enc_int4_mb + pred_mb + join_mb, 2),
        "total_int8_mb": round(enc_int8_mb + pred_mb + join_mb, 2) if export_int8_enc else None,
    }
    (out_dir / "rnnt_runtime_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== KVoice-ASR-Transducer Bundle Sizes ===\n"
        f"  INT4 Flavor: {meta['total_int4_mb']:.2f} MB ({enc_int4_mb} + {pred_mb} + {join_mb})\n"
        f"  INT8 Flavor: {meta['total_int8_mb']} MB ({enc_int8_mb} + {pred_mb} + {join_mb})",
        flush=True,
    )
    return meta


def bench_rnnt_onnx(
    onnx_dir: Path,
    eval_dir: Path,
    *,
    flavor: str = "int8",
    threads: int = 4,
    max_sym_per_frame: int = 4,
) -> dict[str, Any]:
    meta = json.loads((onnx_dir / "rnnt_runtime_meta.json").read_text(encoding="utf-8"))
    tok = BilingualRNNTTokenizer.load(onnx_dir / "rnnt_tokenizer.json")
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400, padding_value=0.0)

    enc_name = meta["enc_int8_onnx"] if (flavor == "int8" and meta.get("enc_int8_onnx")) else meta["enc_int4_onnx"]
    ctx_size = int(meta["context_size"])

    t_l0 = time.perf_counter()
    enc_s = make_ort_session(onnx_dir / enc_name, threads=threads)
    pred_s = make_ort_session(onnx_dir / meta["predictor_onnx"], threads=threads)
    join_s = make_ort_session(onnx_dir / meta["joiner_onnx"], threads=threads)
    load_ms = (time.perf_counter() - t_l0) * 1000.0

    rows = [json.loads(ln) for ln in (eval_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds: dict[str, dict[str, Any]] = {}
    enc_ms_l, dec_ms_l, tot_ms_l = [], [], []

    for idx, r in enumerate(rows, start=1):
        wav, _ = sf.read(str(eval_dir / r["audio_path"]), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav[:, 0]
        feat = fe(wav, sampling_rate=16000, return_tensors="np", padding=False)["input_features"][0]
        vf = feat.shape[-1]
        cmel, amask, vidx = build_onnx_inputs(feat, vf)

        t0 = time.perf_counter()
        enc_out = enc_s.run(None, {"chunked_mel": cmel, "attn_mask": amask, "valid_enc_indices": vidx})[0]  # (1, T, D)
        te = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ctx = [0] * ctx_size
        dec_ctx = pred_s.run(None, {"context_tokens": np.asarray([ctx], dtype=np.int64)})[0]
        hyps: list[int] = []
        for t in range(enc_out.shape[1]):
            ef = enc_out[:, t, :]
            for _ in range(max_sym_per_frame):
                logits = join_s.run(None, {"enc_frame": ef, "dec_ctx": dec_ctx})[0]
                tid = int(np.argmax(logits[0]))
                if tid == 0:
                    break
                hyps.append(tid)
                ctx = (ctx + [tid])[-ctx_size:]
                dec_ctx = pred_s.run(None, {"context_tokens": np.asarray([ctx], dtype=np.int64)})[0]
        td = (time.perf_counter() - t1) * 1000.0

        hyp = tok.decode(hyps)
        preds[r["id"]] = {"id": r["id"], "hyp": hyp}
        enc_ms_l.append(te)
        dec_ms_l.append(td)
        tot_ms_l.append(te + td)
        if idx % 100 == 0 or idx == len(rows):
            print(f"  [{flavor} {idx}/{len(rows)}] enc={te:.0f}ms dec={td:.0f}ms | hyp={hyp[:36]!r}", flush=True)

    rep = score_asr.score_predictions(rows, preds)
    pc = rep["per_category"]
    p = lambda a, q: round(sorted(a)[min(len(a) - 1, int(len(a) * q))], 1)
    summary = {
        "flavor": flavor,
        "total_mb": meta["total_int8_mb"] if flavor == "int8" else meta["total_int4_mb"],
        "load_ms": round(load_ms, 1),
        "enc_p50_ms": p(enc_ms_l, 0.50),
        "dec_p50_ms": p(dec_ms_l, 0.50),
        "tot_p50_ms": p(tot_ms_l, 0.50),
        "tot_p95_ms": p(tot_ms_l, 0.95),
        "overall_mer": round(rep["overall"]["mer"], 4),
        "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
        "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
        "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
        "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    (onnx_dir / f"onnx_bench_{flavor}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export & Benchmark KVoice-ASR-Transducer ONNX")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    export_rnnt_bundle(args.ckpt, args.tokenizer, args.out_dir)
    if args.eval_dir and (args.eval_dir / "eval.jsonl").is_file():
        bench_rnnt_onnx(args.out_dir, args.eval_dir, flavor="int8", threads=args.threads)
        bench_rnnt_onnx(args.out_dir, args.eval_dir, flavor="int4", threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
