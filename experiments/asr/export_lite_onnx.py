#!/usr/bin/env python3
"""ONNX Export, INT4 `MatMulNBits` Quantization (<= 150 MB Total!), and 4T Pure-CPU Benchmark for `KVoice-ASR-Lite-143M`.

Exports two compact, zero-Python ONNX Runtime models:
  1. `kvoice_asr_lite_enc_int4_b32.onnx` (~129 MB):
     - Stage-1 58L Pruned SANM-CTC (`b32 al0` INT4) outputting BOTH `(logits, audio_hidden_2x)` in one pass!
  2. `kvoice_asr_lite_refiner_int4_b32.onnx` (~12–16 MB):
     - Stage-2 Audio-Conditioned 4L Refiner (`b32 al4` INT4) with **SharedLmHeadEmbedTable** (`embed_tokens`
       reads directly from quantized `lm_head` MatMulNBits weights -> 0.00 MB duplicate embedding storage!).

Total package strictly <= 150.0 MB (smaller than `X-ASR-zh-en` 151.15 MB!) and runnable directly from
Node ESM `@kvoice/runtime` (`onnxruntime-node`) with zero Python dependencies!
"""

from __future__ import annotations

import argparse
import base64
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
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_funasr_fp32_direct import apply_bilingual_itn  # noqa: E402
from compress_funasr_ctc_lite import decode_ctc_ids, extract_kaldi_lfr  # noqa: E402
from export_kvoice_pro_speculative import SharedLmHeadEmbedTable  # noqa: E402
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from kvoice_asr.lite_model import (  # noqa: E402
    AudioRefinerConfig,
    KVoiceAudioRefiner,
    KVoiceLiteConfig,
    KVoiceLiteCtcModel,
    KVoiceLiteOnnxWrapper,
    set_fake_qat,
)


class RefinerOnnxKvWrapper(nn.Module):
    """ONNX wrapper taking pre-looked-up `inputs_embeds` (from SharedLmHeadEmbedTable) so `embed_tokens` is NOT duplicated!"""

    def __init__(self, refiner: KVoiceAudioRefiner) -> None:
        super().__init__()
        self.refiner = refiner

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        audio_hidden: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        pos_offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = inputs_embeds.shape
        pos = pos_offset.view(1, 1) + torch.arange(T, device=inputs_embeds.device).unsqueeze(0)
        x = inputs_embeds
        if self.refiner.pos_embed is not None:
            x = x + self.refiner.pos_embed(pos)
        rope_cos, rope_sin = self.refiner._get_rope(pos)
        audio_mem = self.refiner.audio_proj(audio_hidden)

        past_len = past_k.size(3)
        total_len = past_len + T
        q_idx = torch.arange(T, device=x.device).unsqueeze(1) + past_len
        k_idx = torch.arange(total_len, device=x.device).unsqueeze(0)
        causal_mask = torch.where(
            k_idx <= q_idx,
            torch.zeros(1, device=x.device, dtype=x.dtype),
            torch.full((1,), -1e4, device=x.device, dtype=x.dtype),
        ).unsqueeze(0).unsqueeze(0)

        new_ks = []
        new_vs = []
        for idx, layer in enumerate(self.refiner.layers):
            x, (nk, nv) = layer(
                x,
                audio_kv=None,
                audio_mem=audio_mem,
                audio_mask=None,
                past_kv=(past_k[idx], past_v[idx]),
                causal_mask=causal_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            new_ks.append(nk)
            new_vs.append(nv)

        logits = self.refiner.lm_head(self.refiner.norm_out(x))
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


def quantize_nbits_single_file(fp32_path: Path, out_path: Path, block_size: int = 32, accuracy_level: int = 0) -> float:
    m = onnx.load(str(fp32_path))
    q = MatMulNBitsQuantizer(
        m,
        bits=4,
        block_size=block_size,
        is_symmetric=True,
        accuracy_level=accuracy_level,
    )
    q.process()
    q.model.save_model_to_file(str(out_path), use_external_data_format=False)
    return out_path.stat().st_size / (1024 * 1024)


def export_stage1_onnx(
    stage1: KVoiceLiteCtcModel,
    out_dir: Path,
    block_size: int = 32,
    accuracy_level: int = 0,
    keep_fp32: bool = False,
) -> tuple[Path, float]:
    stage1.eval().cpu()
    set_fake_qat(stage1, bits=0)
    wrapper = KVoiceLiteOnnxWrapper(stage1, emit_hidden=True, hidden_pool_stride=2).eval()
    dummy_x = torch.randn(1, 40, 560, dtype=torch.float32)

    fp32_path = out_dir / "_tmp_stage1_fp32.onnx"
    q4_path = out_dir / f"kvoice_asr_lite_enc_int4_b{block_size}.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_x,),
        str(fp32_path),
        input_names=["x"],
        output_names=["logits", "audio_hidden"],
        dynamic_axes={
            "x": {1: "T"},
            "logits": {1: "T"},
            "audio_hidden": {1: "Ta"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    mb = quantize_nbits_single_file(fp32_path, q4_path, block_size=block_size, accuracy_level=accuracy_level)
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)
    print(f"[export] Stage-1 Encoder -> {q4_path.name} ({mb:.2f} MB, b{block_size} al{accuracy_level})", flush=True)
    return q4_path, mb


def export_stage2_onnx(
    refiner: KVoiceAudioRefiner,
    out_dir: Path,
    block_size: int = 32,
    accuracy_level: int = 4,
    keep_fp32: bool = False,
) -> tuple[Path, float]:
    refiner.eval().cpu()
    set_fake_qat(refiner, bits=0)
    cfg = refiner.cfg
    wrapper = RefinerOnnxKvWrapper(refiner).eval()

    d_k = cfg.d_model // cfg.n_heads
    dummy_emb = torch.randn(1, 8, cfg.d_model, dtype=torch.float32)
    dummy_aud = torch.randn(1, 20, cfg.audio_dim, dtype=torch.float32)
    dummy_pk = torch.zeros(cfg.n_layers, 1, cfg.n_heads, 4, d_k, dtype=torch.float32)
    dummy_pv = torch.zeros(cfg.n_layers, 1, cfg.n_heads, 4, d_k, dtype=torch.float32)
    dummy_pos = torch.tensor(4, dtype=torch.int64)

    fp32_path = out_dir / "_tmp_stage2_fp32.onnx"
    q4_path = out_dir / f"kvoice_asr_lite_refiner_int4_b{block_size}.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_emb, dummy_aud, dummy_pk, dummy_pv, dummy_pos),
        str(fp32_path),
        input_names=["inputs_embeds", "audio_hidden", "past_k", "past_v", "pos_offset"],
        output_names=["logits", "present_k", "present_v"],
        dynamic_axes={
            "inputs_embeds": {1: "S"},
            "audio_hidden": {1: "Ta"},
            "past_k": {3: "past_len"},
            "past_v": {3: "past_len"},
            "logits": {1: "S"},
            "present_k": {3: "total_len"},
            "present_v": {3: "total_len"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    mb = quantize_nbits_single_file(fp32_path, q4_path, block_size=block_size, accuracy_level=accuracy_level)
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)
    print(f"[export] Stage-2 Audio-Refiner -> {q4_path.name} ({mb:.2f} MB, b{block_size} al{accuracy_level}, shared embed=0.00 MB!)", flush=True)
    return q4_path, mb


def bench_onnx_400(
    enc_path: Path,
    refiner_path: Path | None,
    eval_manifest: Path,
    ctc_toks: list[bytes],
    ctc_blank: int,
    ref_tok_path: Path | None,
    ref_meta: dict[str, int] | None,
    ref_cfg: dict[str, Any] | None,
    threads: int = 4,
    limit: int = 0,
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t0 = time.perf_counter()
    enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
    enc_load_ms = (time.perf_counter() - t0) * 1000.0

    ref_sess = None
    embed_tbl = None
    ref_tok = None
    ref_load_ms = 0.0
    if refiner_path is not None and refiner_path.is_file() and ref_tok_path is not None and ref_meta is not None and ref_cfg is not None:
        from tokenizers import Tokenizer as HFTokenizer

        t1 = time.perf_counter()
        embed_tbl = SharedLmHeadEmbedTable.from_onnx(refiner_path)
        ref_sess = ort.InferenceSession(str(refiner_path), sess_options=opts, providers=["CPUExecutionProvider"])
        ref_load_ms = (time.perf_counter() - t1) * 1000.0
        ref_tok = HFTokenizer.from_file(str(ref_tok_path))

    rows = load_jsonl(eval_manifest)
    if limit > 0:
        rows = rows[:limit]
    eval_base = eval_manifest.parent

    preds_s1: dict[str, dict[str, str]] = {}
    preds_s2: dict[str, dict[str, str]] = {}
    enc_ms_list: list[float] = []
    ref_ms_list: list[float] = []
    tot_ms_list: list[float] = []

    for r in rows:
        ap = Path(r["audio_path"])
        if not ap.is_absolute():
            ap = eval_base / ap
        wav = read_audio_16k_mono(ap)
        lfr = extract_kaldi_lfr(wav)

        te = time.perf_counter()
        logits, audio_h = enc_sess.run(None, {"x": lfr})
        enc_ms = (time.perf_counter() - te) * 1000.0
        enc_ms_list.append(enc_ms)

        draft_raw = decode_ctc_ids(np.argmax(logits[0], axis=-1).tolist(), ctc_toks, ctc_blank)
        preds_s1[r["id"]] = {"id": r["id"], "hyp": apply_bilingual_itn(draft_raw)}

        ref_ms = 0.0
        if ref_sess is not None and embed_tbl is not None and ref_tok is not None and ref_meta is not None and ref_cfg is not None:
            tr = time.perf_counter()
            bos_id, eos_id, sep_id = ref_meta["bos_id"], ref_meta["eos_id"], ref_meta["sep_id"]
            draft_ids = ref_tok.encode(draft_raw).ids[:192]
            prompt_ids = [bos_id, sep_id] + draft_ids + [sep_id]

            n_layers = int(ref_cfg["n_layers"])
            n_heads = int(ref_cfg["n_heads"])
            d_k = int(ref_cfg["d_model"]) // n_heads
            pk = np.zeros((n_layers, 1, n_heads, 0, d_k), dtype=np.float32)
            pv = np.zeros_like(pk)

            embs = embed_tbl.lookup(np.asarray(prompt_ids, dtype=np.int64))
            out_logits, pk, pv = ref_sess.run(
                None,
                {
                    "inputs_embeds": embs,
                    "audio_hidden": audio_h,
                    "past_k": pk,
                    "past_v": pv,
                    "pos_offset": np.array(0, dtype=np.int64),
                },
            )
            pos = len(prompt_ids)
            gen: list[int] = []
            max_new = min(160, max(24, int(len(draft_ids) * 1.6) + 20))
            for _ in range(max_new):
                nl = out_logits[0, -1, :].copy()
                for tid in set(gen[-16:]):
                    nl[tid] = nl[tid] / 1.06 if nl[tid] > 0 else nl[tid] * 1.06
                nid = int(np.argmax(nl))
                if nid == eos_id:
                    break
                gen.append(nid)
                if pos >= int(ref_cfg.get("max_seq_len", 512)) - 1:
                    break
                step_emb = embed_tbl.lookup(np.asarray([nid], dtype=np.int64))
                out_logits, pk, pv = ref_sess.run(
                    None,
                    {
                        "inputs_embeds": step_emb,
                        "audio_hidden": audio_h,
                        "past_k": pk,
                        "past_v": pv,
                        "pos_offset": np.array(pos, dtype=np.int64),
                    },
                )
                pos += 1
            ref_ms = (time.perf_counter() - tr) * 1000.0
            preds_s2[r["id"]] = {"id": r["id"], "hyp": ref_tok.decode(gen, skip_special_tokens=True).strip()}
        ref_ms_list.append(ref_ms)
        tot_ms_list.append(enc_ms + ref_ms)

    def _p(arr: list[float], q: float) -> float:
        s = sorted(arr)
        return round(s[min(len(s) - 1, int(len(s) * q))], 1) if s else 0.0

    rep_s1 = score_asr.score_predictions(rows, preds_s1)
    out: dict[str, Any] = {
        "n_clips": len(rows),
        "enc_mb": round(enc_path.stat().st_size / (1024 * 1024), 2),
        "refiner_mb": round(refiner_path.stat().st_size / (1024 * 1024), 2) if (refiner_path and refiner_path.is_file()) else 0.0,
        "total_mb": round((enc_path.stat().st_size + (refiner_path.stat().st_size if (refiner_path and refiner_path.is_file()) else 0)) / (1024 * 1024), 2),
        "load_ms": round(enc_load_ms + ref_load_ms, 1),
        "enc_p50_ms": _p(enc_ms_list, 0.50),
        "refiner_p50_ms": _p(ref_ms_list, 0.50),
        "total_p50_ms": _p(tot_ms_list, 0.50),
        "total_p95_ms": _p(tot_ms_list, 0.95),
        "stage1_itn": {
            "overall_mer": round(rep_s1["overall"]["mer"], 4),
            **{k: round(v["mer"], 4) for k, v in rep_s1["per_category"].items()},
        },
    }
    if preds_s2:
        rep_s2 = score_asr.score_predictions(rows, preds_s2)
        out["stage2_e2e"] = {
            "overall_mer": round(rep_s2["overall"]["mer"], 4),
            **{k: round(v["mer"], 4) for k, v in rep_s2["per_category"].items()},
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export & Benchmark KVoice-ASR-Lite-143M ONNX Bundle (<= 150 MB)")
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--stage2-ckpt", type=Path, default=None)
    parser.add_argument("--refiner-tokenizer", type=Path, default=None)
    parser.add_argument("--eval-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=64, help="Encoder INT4 MatMulNBits block_size (64 for 70L=138MB, 32 for 58L=129MB)")
    parser.add_argument("--refiner-block-size", type=int, default=32, help="Stage-2 Refiner INT4 block_size (32 -> 11.73 MB)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=0)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck1 = torch.load(str(args.stage1_ckpt), map_location="cpu", weights_only=False)
    vmeta = ck1["vocab_meta"]
    s1_cfg = KVoiceLiteConfig(tp_blocks=int(vmeta["keep_tp_layers"]), vocab_size=int(vmeta["vocab_size"]), dropout_rate=0.0)
    stage1 = KVoiceLiteCtcModel(s1_cfg)
    stage1.load_state_dict(ck1["model"], strict=True)
    enc_path, enc_mb = export_stage1_onnx(stage1, args.out_dir, block_size=args.block_size, accuracy_level=0)

    # Write clean runtime manifest for Node `@kvoice/runtime`
    (args.out_dir / "ctc_vocab.json").write_text(json.dumps(vmeta, ensure_ascii=False), encoding="utf-8")

    ref_path = None
    ref_mb = 0.0
    ref_meta = None
    ref_cfg_dict = None
    if args.stage2_ckpt and args.stage2_ckpt.is_file():
        ck2 = torch.load(str(args.stage2_ckpt), map_location="cpu", weights_only=False)
        ref_cfg_dict = ck2["config"]
        ref_meta = ck2["ref_meta"]
        refiner = KVoiceAudioRefiner(AudioRefinerConfig(**ref_cfg_dict))
        refiner.load_state_dict(ck2["model"], strict=True)
        ref_path, ref_mb = export_stage2_onnx(refiner, args.out_dir, block_size=args.refiner_block_size, accuracy_level=4)
        (args.out_dir / "refiner_meta.json").write_text(
            json.dumps({"config": ref_cfg_dict, "ref_meta": ref_meta}, indent=2), encoding="utf-8"
        )

    total_mb = enc_mb + ref_mb
    print(f"\n=== KVoice-ASR-Lite Bundle Size: enc={enc_mb:.2f} MB + refiner={ref_mb:.2f} MB = {total_mb:.2f} MB ===", flush=True)
    if total_mb > 150.0:
        print(f"WARNING: Total size {total_mb:.2f} MB exceeds 150.0 MB target!", flush=True)

    if args.eval_manifest and args.eval_manifest.is_file():
        ctc_toks = [base64.b64decode(s) for s in vmeta["tokens_b64"]]
        rep = bench_onnx_400(
            enc_path=enc_path,
            refiner_path=ref_path,
            eval_manifest=args.eval_manifest,
            ctc_toks=ctc_toks,
            ctc_blank=int(vmeta["blank_id"]),
            ref_tok_path=args.refiner_tokenizer,
            ref_meta=ref_meta,
            ref_cfg=ref_cfg_dict,
            threads=args.threads,
            limit=args.eval_limit,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        (args.out_dir / "onnx_benchmark_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
