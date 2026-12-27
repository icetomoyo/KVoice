#!/usr/bin/env python3
"""Exporter & 4T Pure-CPU Benchmark for `KVoice-ASR-Compact-149M` (Pruned `Qwen3-ASR` -> `<= 150 MB` ONNX).

Uses all verified Step-0 zero-loss optimizations:
  - Encoder: INT8 `conv2d1/2/3` + INT4 `b32 FP16s al0` (`~66 MB`, fastest `M=64` AVX2/VNNI path)
  - Decoder: INT4 `b32 FP16s al4` (`~83 MB`, 9.6x faster `M=1` `SQNBIT_CompInt8`, zero-duplication `SharedLmHeadEmbedTableV2`)
  - `ir_version = 10` clamp for 100% `onnxruntime-node 1.31.1` compatibility!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_pro_step0_compress import (  # noqa: E402
    SharedLmHeadEmbedTableV2,
    compress_fp32_initializers_to_fp16_cast,
    make_ort_session,
)
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from export_aut_ctc_onnx import build_onnx_inputs  # noqa: E402
from export_qwen3_pro_onnx import (  # noqa: E402
    CleanAuTEncoderProjWrapper,
    CleanQwen3DecoderKVWrapper,
    make_causal_mask,
)
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from train_aut_poc import extract_aut_mel_batch  # noqa: E402


def export_compact_bundle(
    model_dir: Path,
    out_dir: Path,
    *,
    block_size: int = 32,
    mlp_bits: int = 4,
    mlp_block_size: int = 64,
    enc_acc_level: int = 0,
    dec_acc_level: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(model_dir)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32, use_kernels=False).eval()

    dec_layers = len(model.model.language_model.layers)
    enc_layers = len(model.model.audio_tower.layers)
    kv_heads = int(model.model.language_model.config.num_key_value_heads)
    head_dim = int(getattr(model.model.language_model.config, "head_dim", 128))
    vocab_size = int(model.lm_head.weight.shape[0])

    # 1. Export Encoder + Projector (INT8 conv2d + INT4 b32 FP16s al0)
    enc_wrap = CleanAuTEncoderProjWrapper(
        model.model.audio_tower, getattr(model.model, "multi_modal_projector", None)
    ).eval()
    cmel0 = torch.randn(2, 1, 128, 100, dtype=torch.float32)
    amask0 = torch.zeros(1, 1, 26, 26, dtype=torch.float32)
    vidx0 = torch.arange(20, dtype=torch.long)

    enc_fp32 = out_dir / "_tmp_enc_fp32.onnx"
    enc_path = out_dir / f"kvoice_asr_compact_enc_int4_b{block_size}.onnx"
    torch.onnx.export(
        enc_wrap,
        (cmel0, amask0, vidx0),
        str(enc_fp32),
        input_names=["chunked_mel", "attn_mask", "valid_enc_indices"],
        output_names=["audio_embeds"],
        dynamic_axes={
            "chunked_mel": {0: "num_chunks"},
            "attn_mask": {2: "l_pad", 3: "l_pad"},
            "valid_enc_indices": {0: "l_valid"},
            "audio_embeds": {1: "l_valid"},
        },
        opset_version=17,
        dynamo=False,
    )
    m_enc = onnx.load(str(enc_fp32))
    q_enc = MatMulNBitsQuantizer(m_enc, bits=4, block_size=block_size, is_symmetric=True, accuracy_level=enc_acc_level)
    q_enc.process()
    compress_fp32_initializers_to_fp16_cast(q_enc.model.model, min_elems=1024, quantize_conv_int8=True)
    q_enc.model.save_model_to_file(str(enc_path), use_external_data_format=False)
    enc_fp32.unlink(missing_ok=True)
    enc_mb = enc_path.stat().st_size / (1024 * 1024)
    print(f"[export] Encoder ({enc_layers}L) -> {enc_path.name} ({enc_mb:.2f} MB, INT8 conv + INT4 b{block_size} FP16s al{enc_acc_level})", flush=True)

    # 2. Export Decoder KV + tied lm_head (INT4 b32 FP16s al4)
    dec_wrap = CleanQwen3DecoderKVWrapper(model.model.language_model, model.lm_head.weight.detach().clone()).eval()
    dec_fp32_dir = out_dir / "_tmp_dec_fp32"
    dec_fp32_dir.mkdir(exist_ok=True)
    dec_fp32 = dec_fp32_dir / "dec_fp32.onnx"
    dec_path = out_dir / f"kvoice_asr_compact_dec_int4_b{block_size}.onnx"

    tr_emb = torch.randn(1, 3, int(model.model.language_model.config.hidden_size), dtype=torch.float32)
    tr_pos = torch.tensor([4, 5, 6], dtype=torch.long)
    tr_mask = torch.from_numpy(make_causal_mask(3, 4))
    tr_pk = torch.randn(dec_layers, 1, kv_heads, 4, head_dim, dtype=torch.float32)
    tr_pv = torch.randn(dec_layers, 1, kv_heads, 4, head_dim, dtype=torch.float32)
    torch.onnx.export(
        dec_wrap,
        (tr_emb, tr_pos, tr_mask, tr_pk, tr_pv),
        str(dec_fp32),
        input_names=["inputs_embeds", "position_ids", "causal_mask", "past_k", "past_v"],
        output_names=["logits", "present_k", "present_v"],
        dynamic_axes={
            "inputs_embeds": {1: "seq_len"},
            "position_ids": {0: "seq_len"},
            "causal_mask": {2: "seq_len", 3: "total_len"},
            "past_k": {3: "past_len"},
            "past_v": {3: "past_len"},
            "present_k": {3: "total_len"},
            "present_v": {3: "total_len"},
        },
        opset_version=17,
        dynamo=False,
    )
    m_dec = onnx.load(str(dec_fp32), load_external_data=True)
    if mlp_bits == 2:
        # Mixed precision: 2-bit b64/b128 on Decoder MLP (gate/up/down_proj) + 4-bit b32 on Attn & lm_head!
        # Note: ORT MatMulNBitsQuantizer reliably honors `nodes_to_exclude` (not `nodes_to_include`)!
        all_mm = [n.name for n in m_dec.graph.node if n.op_type == "MatMul"]
        mlp_nodes = [n for n in all_mm if any(k in n for k in ("gate_proj", "up_proj", "down_proj"))]
        mlp_set = set(mlp_nodes)
        non_mlp_nodes = [n for n in all_mm if n not in mlp_set]
        q_mlp = MatMulNBitsQuantizer(
            m_dec,
            bits=2,
            block_size=mlp_block_size,
            is_symmetric=True,
            accuracy_level=dec_acc_level,
            nodes_to_exclude=non_mlp_nodes,
        )
        q_mlp.process()
        q_dec = MatMulNBitsQuantizer(
            q_mlp.model.model,
            bits=4,
            block_size=block_size,
            is_symmetric=True,
            accuracy_level=dec_acc_level,
            nodes_to_exclude=mlp_nodes,
        )
        q_dec.process()
        dec_tag = f"Attn4b-b{block_size} + MLP2b-b{mlp_block_size} ({len(mlp_nodes)} 2b / {len(non_mlp_nodes)} 4b) FP16s al{dec_acc_level}"
    else:
        q_dec = MatMulNBitsQuantizer(m_dec, bits=4, block_size=block_size, is_symmetric=True, accuracy_level=dec_acc_level)
        q_dec.process()
        dec_tag = f"INT4 b{block_size} FP16s al{dec_acc_level}"
    compress_fp32_initializers_to_fp16_cast(q_dec.model.model, min_elems=1024, quantize_conv_int8=False)
    q_dec.model.save_model_to_file(str(dec_path), use_external_data_format=False)
    shutil.rmtree(dec_fp32_dir, ignore_errors=True)
    dec_mb = dec_path.stat().st_size / (1024 * 1024)
    print(f"[export] Decoder ({dec_layers}L, V={vocab_size}) -> {dec_path.name} ({dec_mb:.2f} MB, {dec_tag}, shared embed=0.00 MB!)", flush=True)

    # 3. Copy tokenizer & save runtime metadata for zero-Python `@kvoice/runtime`
    for fname in ("tokenizer.json", "tokenizer_config.json", "nano_surgery_meta.json"):
        src = model_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    tok = processor.tokenizer
    prompt_str = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "audio", "audio": "dummy.wav"}]}],
        add_generation_prompt=True,
        tokenize=False,
    )
    parts = prompt_str.split("<|audio_pad|>")
    prefix_ids = tok.encode(parts[0], add_special_tokens=False)
    suffix_ids = tok.encode(parts[1], add_special_tokens=False)
    eos_ids = model.config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    elif eos_ids is None:
        eos_ids = [int(tok.eos_token_id)]

    rt_meta = {
        "enc_onnx": enc_path.name,
        "dec_onnx": dec_path.name,
        "enc_layers": enc_layers,
        "dec_layers": dec_layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "enc_mb": round(enc_mb, 2),
        "dec_mb": round(dec_mb, 2),
        "total_mb": round(enc_mb + dec_mb, 2),
        "prefix_ids": prefix_ids,
        "suffix_ids": suffix_ids,
        "eos_ids": list(eos_ids),
    }
    (out_dir / "compact_runtime_meta.json").write_text(json.dumps(rt_meta, indent=2), encoding="utf-8")
    print(f"\n=== KVoice-ASR-Compact Total Bundle: {enc_mb:.2f} + {dec_mb:.2f} = {enc_mb+dec_mb:.2f} MB ===", flush=True)
    return rt_meta


def bench_compact_onnx(
    model_dir: Path,
    onnx_dir: Path,
    eval_dir: Path,
    *,
    threads: int = 4,
    limit: int = 0,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    rt_meta = json.loads((onnx_dir / "compact_runtime_meta.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    fe = processor.feature_extractor

    enc_path = onnx_dir / rt_meta["enc_onnx"]
    dec_path = onnx_dir / rt_meta["dec_onnx"]
    t_load = time.perf_counter()
    embed_tbl = SharedLmHeadEmbedTableV2.from_onnx(dec_path)
    enc_sess = make_ort_session(enc_path, threads=threads)
    dec_sess = make_ort_session(dec_path, threads=threads)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    pref_emb = embed_tbl.lookup(np.asarray(rt_meta["prefix_ids"], dtype=np.int64))
    suff_emb = embed_tbl.lookup(np.asarray(rt_meta["suffix_ids"], dtype=np.int64))
    eos_set = set(int(x) for x in rt_meta["eos_ids"])
    empty_kv = np.zeros((rt_meta["dec_layers"], 1, rt_meta["kv_heads"], 0, rt_meta["head_dim"]), dtype=np.float32)

    all_records = load_jsonl(eval_dir / "eval.jsonl")
    if limit > 0 and limit < len(all_records):
        per_cat = max(1, limit // 4)
        rows, cnt = [], {}
        for r in all_records:
            if cnt.get(r["category"], 0) < per_cat:
                rows.append(r)
                cnt[r["category"]] = cnt.get(r["category"], 0) + 1
    else:
        rows = all_records

    preds: dict[str, dict[str, Any]] = {}
    enc_ms_l, dec_ms_l, tot_ms_l, tok_cnts = [], [], [], []
    for idx, rec in enumerate(rows, start=1):
        wav = read_audio_16k_mono(eval_dir / rec["audio_path"])
        feats, fmask = extract_aut_mel_batch(fe, [wav])
        vf = int(fmask[0].sum().item())
        cmel, amask, vidx = build_onnx_inputs(feats[0].numpy(), vf)

        t0 = time.perf_counter()
        audio_emb = enc_sess.run(None, {"chunked_mel": cmel, "attn_mask": amask, "valid_enc_indices": vidx})[0]
        te = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        full_emb = np.concatenate([pref_emb, audio_emb, suff_emb], axis=1)
        S0 = full_emb.shape[1]
        logits, pk, pv = dec_sess.run(
            None,
            {
                "inputs_embeds": full_emb,
                "position_ids": np.arange(S0, dtype=np.int64),
                "causal_mask": make_causal_mask(S0, 0),
                "past_k": empty_kv,
                "past_v": empty_kv,
            },
        )
        gen: list[int] = []
        cur_pos = S0
        nxt = int(np.argmax(logits[0, 0]))
        for _ in range(max_new_tokens):
            if nxt in eos_set:
                break
            gen.append(nxt)
            step_emb = embed_tbl.lookup(np.asarray([nxt], dtype=np.int64))
            logits, pk, pv = dec_sess.run(
                None,
                {
                    "inputs_embeds": step_emb,
                    "position_ids": np.asarray([cur_pos], dtype=np.int64),
                    "causal_mask": make_causal_mask(1, cur_pos),
                    "past_k": pk,
                    "past_v": pv,
                },
            )
            cur_pos += 1
            nxt = int(np.argmax(logits[0, 0]))
        td = (time.perf_counter() - t1) * 1000.0
        hyp = extract_transcript_text(tok.decode(gen, skip_special_tokens=False))
        preds[rec["id"]] = {"id": rec["id"], "hyp": hyp}
        enc_ms_l.append(te)
        dec_ms_l.append(td)
        tot_ms_l.append(te + td)
        tok_cnts.append(len(gen))
        if idx % 50 == 0 or idx == len(rows):
            print(f"  [bench {idx}/{len(rows)}] enc={te:.0f}ms dec={td:.0f}ms ({len(gen)}tok) | hyp={hyp[:32]!r}", flush=True)

    rep = score_asr.score_predictions(rows, preds)
    pc = rep["per_category"]
    p = lambda a, q: round(sorted(a)[min(len(a) - 1, int(len(a) * q))], 1)
    summary = {
        "n_clips": len(rows),
        "enc_mb": rt_meta["enc_mb"],
        "dec_mb": rt_meta["dec_mb"],
        "total_mb": rt_meta["total_mb"],
        "load_ms": round(load_ms, 1),
        "enc_p50_ms": p(enc_ms_l, 0.50),
        "dec_p50_ms": p(dec_ms_l, 0.50),
        "tot_p50_ms": p(tot_ms_l, 0.50),
        "tot_p95_ms": p(tot_ms_l, 0.95),
        "ms_per_tok": round(sum(dec_ms_l) / max(1, sum(tok_cnts)), 2),
        "overall_mer": round(rep["overall"]["mer"], 4),
        "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
        "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
        "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
        "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    (onnx_dir / "onnx_benchmark_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export & Benchmark KVoice-ASR-Compact-149M ONNX Bundle")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--mlp-bits", type=int, default=4, help="2 = mixed 2-bit Decoder MLP + 4-bit Attn/lm_head")
    parser.add_argument("--mlp-block-size", type=int, default=64, help="Block size for 2-bit Decoder MLP (64 or 128)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=0)
    args = parser.parse_args(argv)

    export_compact_bundle(
        args.model_dir,
        args.out_dir,
        block_size=args.block_size,
        mlp_bits=args.mlp_bits,
        mlp_block_size=args.mlp_block_size,
    )
    if args.eval_dir and (args.eval_dir / "eval.jsonl").is_file():
        bench_compact_onnx(args.model_dir, args.out_dir, args.eval_dir, threads=args.threads, limit=args.eval_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
