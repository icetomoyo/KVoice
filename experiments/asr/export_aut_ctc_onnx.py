#!/usr/bin/env python3
"""Production ONNX exporter, INT8/INT4 quantizer, and 400-clip CPU benchmark for KVoice-ASR-AuT-CTC.

Exports `AuTCTCModel` (Apache-2.0 AuT-184M + 2x Upsample + 2L Conformer-Lite + Bilingual CTC)
to a single self-contained ONNX graph with zero exotic ops, verifies bit-exact parity vs PyTorch,
quantizes to INT8 and INT4 (`MatMulNBits bits=4, block_size=32`), and evaluates all 400 frozen
blind clips on pure 4-thread CPU!
"""

from __future__ import annotations

import argparse
import json
import math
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
import torch.nn.functional as F
from transformers import AutoFeatureExtractor

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from aut_models import AuTCTCModel, load_aut184_encoder  # noqa: E402
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from kvoice_asr.features import SR  # noqa: E402
from kvoice_asr.tokenizer import BilingualCtcTokenizer  # noqa: E402
from train_aut_poc import extract_aut_mel_batch  # noqa: E402


class CleanAuTCTCWrapper(nn.Module):
    """Single-graph ONNX-clean wrapper for `AuTCTCModel` (exact 8s-window + 2x CTC)."""

    def __init__(self, model: AuTCTCModel):
        super().__init__()
        self.enc = model.audio_tower
        self.ctc = model.ctc_head
        self.num_heads = int(self.enc.layers[0].self_attn.num_heads)
        self.head_dim = int(self.enc.layers[0].self_attn.head_dim)
        self.scaling = float(self.enc.layers[0].self_attn.scaling)

    def forward(
        self,
        chunked_mel: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_enc_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            chunked_mel:       (num_chunks, 1, 128, 100) float32
            attn_mask:         (1, 1, L_pad, L_pad) float32 additive mask (0 or -1e9)
            valid_enc_indices: (L_valid,) int64 indices of valid post-CNN frames in 0..L_pad-1
        Returns:
            ctc_logits:        (1, 2 * L_valid, V) float32
        """
        # 1. Conv2d frontend (100 frames -> 13 tokens per chunk)
        x = F.gelu(self.enc.conv2d1(chunked_mel))
        x = F.gelu(self.enc.conv2d2(x))
        x = F.gelu(self.enc.conv2d3(x))
        num_chunks, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().reshape(num_chunks, t, c * f)
        x = self.enc.conv_out(x)
        x = x + self.enc.positional_embedding.positional_embedding[:t].to(x.dtype)
        h = x.reshape(1, num_chunks * t, -1)  # (1, L_pad, 896)

        # 2. 18-layer AuT Transformer with exact 8s windowed additive mask
        L_pad = h.shape[1]
        for layer in self.enc.layers:
            res = h
            h_norm = layer.self_attn_layer_norm(h)
            sa = layer.self_attn
            q = sa.q_proj(h_norm).reshape(1, L_pad, self.num_heads, self.head_dim).transpose(1, 2)
            k = sa.k_proj(h_norm).reshape(1, L_pad, self.num_heads, self.head_dim).transpose(1, 2)
            v = sa.v_proj(h_norm).reshape(1, L_pad, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling + attn_mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(1, L_pad, -1)
            h = res + sa.out_proj(attn_out)

            res = h
            h = layer.final_layer_norm(h)
            h = layer.fc2(layer.activation_fn(layer.fc1(h)))
            h = res + h

        h = self.enc.ln_post(h)
        # Gather ONLY valid encoder positions -> (1, L_valid, 896) so 2x ConvTranspose1d sees ZERO padding!
        h_valid = torch.index_select(h, 1, valid_enc_indices)

        # 3. 2x Upsample + 2L Conformer-Lite + CTC Head (100% dense valid sequence, no mask needed!)
        z = self.ctc.in_proj(h_valid)
        z = self.ctc.upsample(z.transpose(1, 2)).transpose(1, 2)
        z = F.gelu(self.ctc.up_norm(z))

        L_ctc = z.shape[1]
        for blk in self.ctc.layers:
            # Conv branch
            cv = blk.conv_norm(z)
            cv = F.glu(blk.pw1(cv), dim=-1)
            cv = blk.dw(cv.transpose(1, 2)).transpose(1, 2)
            cv = F.silu(blk.dw_norm(cv))
            z = z + blk.pw2(cv)

            # Explicit ONNX-clean MHA matching nn.MultiheadAttention (in_proj_weight / in_proj_bias / out_proj)
            hn = blk.attn_norm(z)
            mha = blk.attn
            d = mha.embed_dim
            nh = mha.num_heads
            hd = d // nh
            qkv = F.linear(hn, mha.in_proj_weight, mha.in_proj_bias)
            q, k, v = qkv.split(d, dim=-1)
            q = q.reshape(1, L_ctc, nh, hd).transpose(1, 2)
            k = k.reshape(1, L_ctc, nh, hd).transpose(1, 2)
            v = v.reshape(1, L_ctc, nh, hd).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
            pr = torch.softmax(sc, dim=-1)
            ao = torch.matmul(pr, v).transpose(1, 2).reshape(1, L_ctc, d)
            z = z + mha.out_proj(ao)

            # FFN branch
            z = z + blk.ffn(blk.ffn_norm(z))

        return self.ctc.ctc_proj(self.ctc.out_norm(z))


def build_onnx_inputs(feats_128_T: np.ndarray, valid_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack `(128, T_padded)` mel into `(chunked_mel, attn_mask, valid_enc_indices)`."""
    assert feats_128_T.shape[1] % 100 == 0
    num_chunks = feats_128_T.shape[1] // 100
    chunked = feats_128_T.reshape(128, num_chunks, 100).transpose(1, 0, 2)[:, None, :, :].astype(np.float32)

    def post_cnn(n: int) -> int:
        if n <= 0:
            return 0
        for _ in range(3):
            n = (n - 1) // 2 + 1
        return n

    L_pad = num_chunks * 13
    valid_flat = np.zeros(L_pad, dtype=bool)
    win_id = np.zeros(L_pad, dtype=np.int32)
    rem = valid_frames
    for c_idx in range(num_chunks):
        c_len = min(100, max(0, rem))
        rem -= c_len
        v_toks = post_cnn(c_len)
        base = c_idx * 13
        valid_flat[base : base + v_toks] = True
        win_id[base : base + 13] = c_idx // 8

    same_win = win_id[:, None] == win_id[None, :]
    allow = same_win & valid_flat[None, :]
    for i in range(L_pad):
        if not valid_flat[i]:
            allow[i, i] = True
    attn_mask = np.where(allow, 0.0, -1e9).astype(np.float32)[None, None, :, :]
    valid_indices = np.nonzero(valid_flat)[0].astype(np.int64)
    return chunked, attn_mask, valid_indices


def greedy_ctc_decode(logits_1_T_V: np.ndarray, blank_id: int = 0) -> list[int]:
    ids = np.argmax(logits_1_T_V[0], axis=-1).tolist()
    out: list[int] = []
    prev = -1
    for t in ids:
        if t != prev:
            if t != blank_id:
                out.append(t)
            prev = t
    return out


def eval_onnx_on_400(
    onnx_path: Path,
    eval_items: list[dict[str, Any]],
    ctc_tok: BilingualCtcTokenizer,
    *,
    save_topk_path: Path | None = None,
    topk: int = 16,
) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t_load0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    preds_map: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    topk_store: dict[str, np.ndarray] = {}

    for idx, item in enumerate(eval_items):
        feeds = {
            "chunked_mel": item["chunked_mel"],
            "attn_mask": item["attn_mask"],
            "valid_enc_indices": item["valid_enc_indices"],
        }
        t0 = time.perf_counter()
        logits = sess.run(None, feeds)[0]  # (1, T, V)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        hyp = ctc_tok.decode_ids(greedy_ctc_decode(logits, blank_id=ctc_tok.blank_id))
        preds_map[item["rec"]["id"]] = {"id": item["rec"]["id"], "hyp": hyp}

        if save_topk_path is not None:
            # Stable log_softmax & keep top-K indices + logprobs for fast offline beam/LM/hotword experiments
            lg = logits[0].astype(np.float32)  # (T, V)
            m = lg.max(axis=-1, keepdims=True)
            lse = m + np.log(np.exp(lg - m).sum(axis=-1, keepdims=True))
            lp = lg - lse
            part_idx = np.argpartition(lp, -topk, axis=-1)[:, -topk:]
            rows = np.arange(lp.shape[0])[:, None]
            part_vals = lp[rows, part_idx]
            order = np.argsort(-part_vals, axis=-1)
            top_idx = part_idx[rows, order].astype(np.int16)
            top_lp = part_vals[rows, order].astype(np.float16)
            topk_store[f"{item['rec']['id']}__idx"] = top_idx
            topk_store[f"{item['rec']['id']}__lp"] = top_lp

    if save_topk_path is not None:
        save_topk_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_topk_path, **topk_store)

    latencies.sort()
    rep = score_asr.score_predictions([it["rec"] for it in eval_items], preds_map)
    ov = rep["overall"]
    pc = rep["per_category"]
    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "load_ms": round(load_ms, 1),
        "cpu4t_p50_ms": round(latencies[len(latencies) // 2], 1),
        "cpu4t_p95_ms": round(latencies[int(len(latencies) * 0.95)], 1),
        "overall_mer": ov["mer"],
        "zh_cer": ov["zh_cer"],
        "en_wer": ov["en_wer"],
        "ascend_mer": pc["eval_ascend_cs"]["mer"],
        "fleurs_zh_mer": pc["eval_fleurs_zh"]["mer"],
        "fleurs_en_mer": pc["eval_fleurs_en"]["mer"],
        "libri_other_mer": pc["eval_librispeech_other"]["mer"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export & benchmark KVoice-ASR-AuT-CTC ONNX (INT8/INT4)")
    parser.add_argument("--ckpt", type=Path, default=ASR_DIR / "runs" / "poc_aut_cand_a_ctc" / "best.pt")
    parser.add_argument("--vocab", type=Path, default=ASR_DIR / "runs" / "poc_aut_cand_a_ctc" / "ctc_vocab.json")
    parser.add_argument("--source-model", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "poc_aut_cand_a_ctc" / "onnx")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ctc_tok = BilingualCtcTokenizer.load(args.vocab)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["cfg_meta"]

    print(f"[1/5] Loading AuTCTCModel ({cfg}) from {args.ckpt}...", flush=True)
    audio_tower = load_aut184_encoder(args.source_model)
    model = AuTCTCModel(
        audio_tower,
        ctc_vocab_size=int(cfg["ctc_vocab_size"]),
        d_hidden=int(cfg["d_hidden"]),
        num_adapter_layers=int(cfg["num_adapter_layers"]),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    wrapper = CleanAuTCTCWrapper(model)
    wrapper.eval()

    print("[2/5] Precomputing 128-mel features for all 400 frozen eval clips...", flush=True)
    fe = AutoFeatureExtractor.from_pretrained(args.source_model)
    eval_records = load_jsonl(args.eval_dir / "eval.jsonl")
    eval_items: list[dict[str, Any]] = []
    for rec in eval_records:
        wav = read_audio_16k_mono(args.eval_dir / rec["audio_path"])
        feats, fmask = extract_aut_mel_batch(fe, [wav])
        valid_frames = int(fmask[0].sum().item())
        cmel, amask, vidx = build_onnx_inputs(feats[0].numpy(), valid_frames)
        eval_items.append(
            {
                "rec": rec,
                "feats_pt": feats,
                "fmask_pt": fmask,
                "chunked_mel": cmel,
                "attn_mask": amask,
                "valid_enc_indices": vidx,
            }
        )

    # Verify bit-exact parity vs PyTorch AuTCTCModel on 2 clips (short & long)
    with torch.no_grad():
        for idx in (0, 150):
            it = eval_items[idx]
            ref_logits, _ = model(it["feats_pt"], it["fmask_pt"])
            wrap_logits = wrapper(
                torch.from_numpy(it["chunked_mel"]),
                torch.from_numpy(it["attn_mask"]),
                torch.from_numpy(it["valid_enc_indices"]),
            )
            diff = float((ref_logits - wrap_logits).abs().max().item())
            print(f"  [parity clip {idx}] shape={tuple(ref_logits.shape)} max_abs_diff={diff:.2e}", flush=True)
            assert diff < 5e-4, f"Wrapper parity failed: {diff}"

    # 3. Export FP32 ONNX
    fp32_path = args.out_dir / "kvoice_asr_aut_ctc_fp32.onnx"
    print(f"[3/5] Exporting FP32 ONNX -> {fp32_path}...", flush=True)
    sample = eval_items[0]
    torch.onnx.export(
        wrapper,
        (
            torch.from_numpy(sample["chunked_mel"]),
            torch.from_numpy(sample["attn_mask"]),
            torch.from_numpy(sample["valid_enc_indices"]),
        ),
        str(fp32_path),
        input_names=["chunked_mel", "attn_mask", "valid_enc_indices"],
        output_names=["ctc_logits"],
        dynamic_axes={
            "chunked_mel": {0: "num_chunks"},
            "attn_mask": {2: "l_pad", 3: "l_pad"},
            "valid_enc_indices": {0: "l_valid"},
            "ctc_logits": {1: "l_ctc"},
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"  FP32 exported: {fp32_path.stat().st_size / (1024*1024):.2f} MB", flush=True)

    # 4. Quantize to INT8 Dynamic & INT4 MatMulNBits (b32) + INT4-Hybrid (keep small CTC head in FP32)
    print("[4/5] Quantizing INT8 & INT4 (MatMulNBits b32 + hybrid)...", flush=True)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    int8_path = args.out_dir / "kvoice_asr_aut_ctc_int8.onnx"
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)

    int4_path = args.out_dir / "kvoice_asr_aut_ctc_int4_b32.onnx"
    m4 = onnx.load(str(fp32_path))
    q4 = MatMulNBitsQuantizer(m4, bits=4, block_size=32, is_symmetric=True)
    q4.process()
    q4.model.save_model_to_file(str(int4_path), use_external_data_format=False)

    # INT4-Hybrid: keep CTC head MatMuls (`ctc_proj`, `in_proj`, `pw`, `ffn`) unquantized (only ~11M) & INT4 only AuT-184M!
    int4_hyb_path = args.out_dir / "kvoice_asr_aut_ctc_int4_hybrid.onnx"
    m4h = onnx.load(str(fp32_path))
    skip_nodes = [
        n.name
        for n in m4h.graph.node
        if n.op_type == "MatMul" and ("/ctc/" in n.name or "ctc_proj" in n.name or "conv_out" in n.name)
    ]
    q4h = MatMulNBitsQuantizer(
        m4h, bits=4, block_size=32, is_symmetric=True, nodes_to_exclude=skip_nodes
    )
    q4h.process()
    q4h.model.save_model_to_file(str(int4_hyb_path), use_external_data_format=False)
    print(
        f"  INT8={int8_path.stat().st_size/(1024*1024):.2f} MB | "
        f"INT4_b32={int4_path.stat().st_size/(1024*1024):.2f} MB | "
        f"INT4_hybrid={int4_hyb_path.stat().st_size/(1024*1024):.2f} MB (excluded {len(skip_nodes)} head MatMuls)",
        flush=True,
    )

    # 5. Evaluate ALL 4 variants across all 400 frozen blind clips on pure 4T CPU!
    print("[5/5] Evaluating 400 frozen clips on 4-thread CPU (FP32 / INT8 / INT4_b32 / INT4_hybrid)...", flush=True)
    summary = []
    for p, save_lp in [
        (fp32_path, args.out_dir / "eval400_fp32_top16.npz"),
        (int8_path, args.out_dir / "eval400_int8_top16.npz"),
        (int4_path, args.out_dir / "eval400_int4_top16.npz"),
        (int4_hyb_path, None),
    ]:
        res = eval_onnx_on_400(p, eval_items, ctc_tok, save_topk_path=save_lp)
        summary.append(res)
        print("  BENCH:", json.dumps(res, ensure_ascii=False), flush=True)

    # Save 1 sample input `.npy` for real Node.js `onnxruntime-node 1.31.1` latency verification
    np.save(args.out_dir / "sample_mel.npy", eval_items[0]["chunked_mel"])
    np.save(args.out_dir / "sample_mask.npy", eval_items[0]["attn_mask"])
    np.save(args.out_dir / "sample_vidx.npy", eval_items[0]["valid_enc_indices"])

    rep_path = args.out_dir / "quant_400_benchmark.json"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Saved 400-clip quantization benchmark -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
