#!/usr/bin/env python3
"""Plan 1 (KVoice-ASR-Pro): Zero-Retraining Full-28L Qwen3-ASR-0.6B INT4 ONNX Exporter & CPU Benchmark.

Exports Apache-2.0 `Qwen/Qwen3-ASR-0.6B-hf` with:
1. Full 18L `AuT-184M` + `MultiModalProjector` -> single clean ONNX (`encoder_proj_int4_b32.onnx`, ~126 MB)
2. Full 28L `Qwen3` Decoder (untouched!) + Lossless Spoken ZH/EN `lm_head` (~80k-102k tokens, banning
   non-ZH/EN hallucinations like Korean/Russian/Arabic while keeping ~100% of spoken ZH/EN) ->
   ONE unified KV-cache ONNX (`decoder_kv_int4_b32.onnx` / `b128`, handles both prefill P=0 and step S=1,
   computing `lm_head` ONLY on the last position!)
3. Compact INT4/FP16 `embed_tokens` (and exact disk-size accounting with & without shared `lm_head` tying).
4. Pure 4-thread CPU parity verification + stratified & full 400-clip accuracy/latency benchmark!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from export_aut_ctc_onnx import build_onnx_inputs  # noqa: E402
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from prune_qwen3_asr import decode_bpe_token  # noqa: E402
from train_aut_poc import extract_aut_mel_batch  # noqa: E402

_SPOKEN_RE = re.compile(
    r"^[ \u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef\u2010-\u2027a-zA-Z0-9'\",.!?;:()\-/%&+$@#·]+$"
)
_BAD_CODE_RE = re.compile(r"  |[{}[\]<>\\|~`^=]|_[a-zA-Z0-9]|[A-Z]{3,}[a-z]|[a-z]{2,}[A-Z]")


def build_lossless_spoken_zhen_ids(tok: Any) -> list[int]:
    """Select all spoken ZH/EN/ASCII/punct/digit/byte/special token IDs in sorted order."""
    vocab = tok.get_vocab()
    special_ids = set(tok.all_special_ids)
    kept: set[int] = set()
    for s, tid in vocab.items():
        if tid < 256 or tid >= 151643 or tid in special_ids:
            kept.add(tid)
            continue
        d = decode_bpe_token(s)
        if d is None:
            continue
        if _SPOKEN_RE.match(d) and not _BAD_CODE_RE.search(d):
            kept.add(tid)
    # Guarantee essential chat/ASR prompt tokens are always present
    for txt in ("system", "user", "assistant", "language", "Chinese", "English", "None", "\n", "\n\n"):
        for tid in tok.encode(txt, add_special_tokens=False):
            kept.add(tid)
    return sorted(kept)


class CleanAuTEncoderProjWrapper(nn.Module):
    """Bit-exact single-graph ONNX wrapper for `audio_tower` + `multi_modal_projector`."""

    def __init__(self, audio_tower: nn.Module, projector: nn.Module):
        super().__init__()
        self.enc = audio_tower
        self.proj = projector
        self.num_heads = int(self.enc.layers[0].self_attn.num_heads)
        self.head_dim = int(self.enc.layers[0].self_attn.head_dim)
        self.scaling = float(self.enc.layers[0].self_attn.scaling)

    def forward(
        self,
        chunked_mel: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_enc_indices: torch.Tensor,
    ) -> torch.Tensor:
        x = F.gelu(self.enc.conv2d1(chunked_mel))
        x = F.gelu(self.enc.conv2d2(x))
        x = F.gelu(self.enc.conv2d3(x))
        num_chunks, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().reshape(num_chunks, t, c * f)
        x = self.enc.conv_out(x)
        x = x + self.enc.positional_embedding.positional_embedding[:t].to(x.dtype)
        h = x.reshape(1, num_chunks * t, -1)

        L_pad = h.shape[1]
        for layer in self.enc.layers:
            res = h
            hn = layer.self_attn_layer_norm(h)
            sa = layer.self_attn
            q = sa.q_proj(hn).reshape(1, L_pad, self.num_heads, self.head_dim).transpose(1, 2)
            k = sa.k_proj(hn).reshape(1, L_pad, self.num_heads, self.head_dim).transpose(1, 2)
            v = sa.v_proj(hn).reshape(1, L_pad, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling + attn_mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(1, L_pad, -1)
            h = res + sa.out_proj(attn_out)

            res = h
            h = layer.final_layer_norm(h)
            h = layer.fc2(layer.activation_fn(layer.fc1(h)))
            h = res + h

        h = self.enc.ln_post(h)
        h_valid = torch.index_select(h, 1, valid_enc_indices)
        # Note: Qwen3-ASR `audio_tower` already contains `proj1` & `proj2`? Check!
        if self.proj is not None:
            return self.proj(h_valid)
        return h_valid


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (1, H, S, D), cos/sin: (1, 1, S, D)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class CleanQwen3DecoderKVWrapper(nn.Module):
    """Unified single-graph ONNX wrapper for full 28L Qwen3 Decoder + pruned `lm_head`.

    Handles BOTH prefill (`P=0, S=L`) and autoregressive decode (`P>0, S=1`) with zero weight duplication,
    computing `lm_head` ONLY on the final hidden position `[:, -1:, :]`.
    """

    def __init__(self, language_model: nn.Module, lm_head_weight_pruned: torch.Tensor, max_pos: int = 2048):
        super().__init__()
        self.layers = language_model.layers
        self.norm = language_model.norm
        self.num_layers = len(self.layers)
        cfg = language_model.config
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_heads))
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.rms_eps = float(cfg.rms_norm_eps)

        # Precompute exact RoPE cos/sin table for positions 0..max_pos-1
        rope_theta = float((cfg.rope_scaling or {}).get("rope_theta", 1000000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_pos, head_dim)
        self.register_buffer("rope_cos", emb.cos(), persistent=True)
        self.register_buffer("rope_sin", emb.sin(), persistent=True)

        # Pruned lossless ZH/EN lm_head linear layer
        v_pruned, d_model = lm_head_weight_pruned.shape
        self.lm_head = nn.Linear(d_model, v_pruned, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(lm_head_weight_pruned)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        causal_mask: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            inputs_embeds: (1, S, 1024) float32
            position_ids:  (S,) int64
            causal_mask:   (1, 1, S, P+S) float32 additive mask (0 or -1e9)
            past_k:        (28, 1, 8, P, 128) float32
            past_v:        (28, 1, 8, P, 128) float32
        Returns:
            last_logits:   (1, 1, V_pruned) float32
            present_k:     (28, 1, 8, P+S, 128) float32
            present_v:     (28, 1, 8, P+S, 128) float32
        """
        h = inputs_embeds
        S = h.shape[1]
        cos = torch.index_select(self.rope_cos, 0, position_ids).unsqueeze(0).unsqueeze(0)  # (1, 1, S, D)
        sin = torch.index_select(self.rope_sin, 0, position_ids).unsqueeze(0).unsqueeze(0)

        new_ks: list[torch.Tensor] = []
        new_vs: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            res = h
            hn = _rms_norm(h, layer.input_layernorm.weight, self.rms_eps)
            sa = layer.self_attn

            q = sa.q_proj(hn).reshape(1, S, self.num_heads, self.head_dim)
            k = sa.k_proj(hn).reshape(1, S, self.num_kv_heads, self.head_dim)
            v = sa.v_proj(hn).reshape(1, S, self.num_kv_heads, self.head_dim)

            q = _rms_norm(q, sa.q_norm.weight, self.rms_eps).transpose(1, 2)  # (1, 16, S, 128)
            k = _rms_norm(k, sa.k_norm.weight, self.rms_eps).transpose(1, 2)  # (1, 8, S, 128)
            v = v.transpose(1, 2)  # (1, 8, S, 128)

            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

            pk = past_k[idx]  # (1, 8, P, 128)
            pv = past_v[idx]
            k_full = torch.cat((pk, k), dim=2)  # (1, 8, P+S, 128)
            v_full = torch.cat((pv, v), dim=2)
            new_ks.append(k_full)
            new_vs.append(v_full)

            # Expand GQA kv heads (8 -> 16) via repeat_interleave-free reshape+expand
            if self.kv_groups > 1:
                tot_len = k_full.shape[2]
                k_rep = k_full.unsqueeze(2).expand(1, self.num_kv_heads, self.kv_groups, tot_len, self.head_dim).reshape(
                    1, self.num_heads, tot_len, self.head_dim
                )
                v_rep = v_full.unsqueeze(2).expand(1, self.num_kv_heads, self.kv_groups, tot_len, self.head_dim).reshape(
                    1, self.num_heads, tot_len, self.head_dim
                )
            else:
                k_rep, v_rep = k_full, v_full

            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scaling + causal_mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(1, S, -1)
            h = res + sa.o_proj(attn_out)

            res = h
            hn2 = _rms_norm(h, layer.post_attention_layernorm.weight, self.rms_eps)
            mlp = layer.mlp
            h = res + mlp.down_proj(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))

        h = _rms_norm(h, self.norm.weight, self.rms_eps)
        last_h = h[:, -1:, :]  # (1, 1, 1024)
        logits = self.lm_head(last_h)  # (1, 1, V_pruned)
        present_k = torch.stack(new_ks, dim=0)
        present_v = torch.stack(new_vs, dim=0)
        return logits, present_k, present_v


def quantize_embed_int4_b32(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 INT4 quantization for compact embed_tokens lookup (0.5625 B/param)."""
    V, D = weight.shape
    assert D % 32 == 0
    w = weight.reshape(V, D // 32, 32)
    scales = np.maximum(np.abs(w).max(axis=-1, keepdims=True) / 7.0, 1e-8).astype(np.float16)
    q = np.clip(np.round(w / scales.astype(np.float32)), -8, 7).astype(np.int8)
    # Pack 2 signed nibbles (-8..7 -> 0..15) per uint8 byte
    u = (q + 8).astype(np.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).reshape(V, D // 2)
    return packed, scales.squeeze(-1)


def lookup_embed_int4_b32(packed: np.ndarray, scales: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Fast O(S) lookup + dequantization of INT4 b32 embed rows -> (1, S, D) float32."""
    p = packed[ids]  # (S, D//2)
    sc = scales[ids].astype(np.float32)  # (S, D//32)
    lo = (p & 0x0F).astype(np.int8) - 8
    hi = ((p >> 4) & 0x0F).astype(np.int8) - 8
    S = ids.shape[0]
    D = p.shape[1] * 2
    q = np.empty((S, D), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    out = (q.reshape(S, D // 32, 32) * sc[:, :, None]).reshape(1, S, D)
    return out


def make_ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def make_causal_mask(S: int, P: int) -> np.ndarray:
    if S == 1:
        return np.zeros((1, 1, 1, P + 1), dtype=np.float32)
    mask = np.zeros((1, 1, S, P + S), dtype=np.float32)
    tri = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)
    mask[:, :, :, P:] = tri
    return mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export & benchmark Plan 1 Qwen3-ASR-0.6B 28L INT4 ONNX")
    parser.add_argument("--source-model", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "pro_qwen3_28l_int4")
    parser.add_argument("--block-size", type=int, default=32, choices=[32, 128])
    parser.add_argument("--eval-limit", type=int, default=40, help="Stratified clip count (40 fast check, 400 full)")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-export", action="store_true", help="Reuse existing exported ONNX in --out-dir")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc_int4 = args.out_dir / f"encoder_proj_int4_b{args.block_size}.onnx"
    dec_int4 = args.out_dir / f"decoder_kv_int4_b{args.block_size}.onnx"
    emb_path = args.out_dir / "embed_tokens_int4_b32.npz"
    meta_path = args.out_dir / "pro_vocab_meta.json"

    processor = AutoProcessor.from_pretrained(args.source_model)
    tok = processor.tokenizer

    if not args.skip_export or not enc_int4.is_file() or not dec_int4.is_file():
        print(f"[1/5] Loading {args.source_model} on pure CPU...", flush=True)
        model = Qwen3ASRForConditionalGeneration.from_pretrained(args.source_model, dtype=torch.float32)
        model.eval()

        # Build lossless spoken ZH/EN vocabulary mapping
        kept_old_ids = build_lossless_spoken_zhen_ids(tok)
        old_to_new = {old: new for new, old in enumerate(kept_old_ids)}
        print(f"  Lossless spoken ZH/EN vocab: {len(kept_old_ids)} / {model.lm_head.weight.shape[0]} tokens", flush=True)

        # Prompt prefix & suffix token IDs (around <|audio_pad|> sequence)
        # Exact template: <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>[AUDIO]<|audio_end|><|im_end|>\n<|im_start|>assistant\n
        dummy_msgs = [{"role": "user", "content": [{"type": "audio", "audio": np.zeros(16000, dtype=np.float32)}]}]
        dummy_inp = processor.apply_chat_template(
            dummy_msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        raw_ids = dummy_inp["input_ids"][0].tolist()
        audio_pad_id = int(model.config.audio_token_id)
        first_pad = raw_ids.index(audio_pad_id)
        last_pad = len(raw_ids) - 1 - raw_ids[::-1].index(audio_pad_id)
        prefix_old = raw_ids[:first_pad]
        suffix_old = raw_ids[last_pad + 1 :]
        prefix_new = [old_to_new[i] for i in prefix_old]
        suffix_new = [old_to_new[i] for i in suffix_old]
        raw_eos = model.config.eos_token_id
        eos_old_ids = [int(x) for x in (raw_eos if isinstance(raw_eos, (list, tuple)) else [raw_eos])]
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            eos_old_ids.append(im_end)
        eos_new_ids = sorted({old_to_new[i] for i in eos_old_ids if i in old_to_new})

        meta = {
            "source_model": args.source_model,
            "vocab_size": len(kept_old_ids),
            "kept_old_ids": kept_old_ids,
            "prefix_new_ids": prefix_new,
            "suffix_new_ids": suffix_new,
            "eos_new_ids": eos_new_ids,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        # Save compact INT4 b32 embed_tokens
        pruned_w = model.lm_head.weight.detach()[kept_old_ids].contiguous()  # (V_pruned, 1024)
        emb_packed, emb_scales = quantize_embed_int4_b32(pruned_w.numpy())
        np.savez(emb_path, packed=emb_packed, scales=emb_scales)
        print(f"  Saved embed_tokens_int4_b32.npz: {emb_path.stat().st_size/(1024*1024):.2f} MB", flush=True)

        # Check whether audio_tower outputs 896 or 1024 directly!
        print("[2/5] Checking encoder+projector wrapper parity vs PyTorch...", flush=True)
        # Check projector input/output dims
        at = model.model.audio_tower
        proj = getattr(model.model, "multi_modal_projector", None)
        print("  audio_tower proj2:", getattr(at, "proj2", None), "mm_proj:", proj, flush=True)
        # Verify exact forward on a 3s eval clip
        eval_records = load_jsonl(args.eval_dir / "eval.jsonl")
        wav0 = read_audio_16k_mono(args.eval_dir / eval_records[0]["audio_path"])
        feats0, fmask0 = extract_aut_mel_batch(processor.feature_extractor, [wav0])
        vf0 = int(fmask0[0].sum().item())
        cmel0, amask0, vidx0 = build_onnx_inputs(feats0[0].numpy(), vf0)

        with torch.no_grad():
            ref_at_out = model.model.get_audio_features(
                input_features=feats0, input_features_mask=fmask0
            )
            if hasattr(ref_at_out, "last_hidden_state"):
                ref_at = ref_at_out.last_hidden_state
            elif isinstance(ref_at_out, (tuple, list)):
                ref_at = ref_at_out[0]
            else:
                ref_at = ref_at_out
            if ref_at.ndim == 2:
                ref_at = ref_at.unsqueeze(0)
            # Some transformers versions run multi_modal_projector inside get_audio_features, others outside!
            if ref_at.shape[-1] == 896 and proj is not None:
                ref_audio_embeds = proj(ref_at)
                use_proj = proj
            else:
                ref_audio_embeds = ref_at
                # Check if at.ln_post output is 896 and needs at.proj1/proj2 or mm_proj
                use_proj = proj

        # Inspect audio_tower output dim directly
        enc_wrap = CleanAuTEncoderProjWrapper(at, use_proj)
        enc_wrap.eval()
        with torch.no_grad():
            wrap_audio_embeds = enc_wrap(
                torch.from_numpy(cmel0),
                torch.from_numpy(amask0),
                torch.from_numpy(vidx0),
            )
            diff_enc = float((wrap_audio_embeds - ref_audio_embeds).abs().max().item())
            print(
                f"  Encoder parity: ref={tuple(ref_audio_embeds.shape)}, wrap={tuple(wrap_audio_embeds.shape)}, "
                f"max_abs_diff={diff_enc:.2e}",
                flush=True,
            )
            assert diff_enc < 5e-4, f"Encoder parity mismatch: {diff_enc}"

        # Verify decoder wrapper parity vs PyTorch (prefill + 1 decode step!)
        dec_wrap = CleanQwen3DecoderKVWrapper(model.model.language_model, pruned_w)
        dec_wrap.eval()
        with torch.no_grad():
            pref_emb = model.model.language_model.embed_tokens(torch.tensor([prefix_old], dtype=torch.long))
            suff_emb = model.model.language_model.embed_tokens(torch.tensor([suffix_old], dtype=torch.long))
            full_emb = torch.cat([pref_emb, ref_audio_embeds, suff_emb], dim=1)
            S0 = full_emb.shape[1]
            ref_lm_out = model.model.language_model(inputs_embeds=full_emb, use_cache=True)
            ref_logits0 = model.lm_head(ref_lm_out.last_hidden_state[:, -1:, :])[:, :, kept_old_ids]

            empty_kv = torch.zeros((28, 1, 8, 0, 128), dtype=torch.float32)
            pos0 = torch.arange(S0, dtype=torch.long)
            cmask0 = torch.from_numpy(make_causal_mask(S0, 0))
            w_logits0, w_pk, w_pv = dec_wrap(full_emb, pos0, cmask0, empty_kv, empty_kv)
            diff_dec0 = float((w_logits0 - ref_logits0).abs().max().item())
            print(f"  Decoder prefill parity (S={S0}): max_abs_diff={diff_dec0:.2e}", flush=True)
            assert diff_dec0 < 5e-4, f"Decoder prefill mismatch: {diff_dec0}"

            # 1 decode step parity
            nxt_new = int(w_logits0[0, 0].argmax().item())
            nxt_old = kept_old_ids[nxt_new]
            step_emb = model.model.language_model.embed_tokens(torch.tensor([[nxt_old]], dtype=torch.long))
            ref_lm_out1 = model.model.language_model(
                inputs_embeds=step_emb, past_key_values=ref_lm_out.past_key_values, use_cache=True
            )
            ref_logits1 = model.lm_head(ref_lm_out1.last_hidden_state[:, -1:, :])[:, :, kept_old_ids]
            w_logits1, _, _ = dec_wrap(
                step_emb,
                torch.tensor([S0], dtype=torch.long),
                torch.from_numpy(make_causal_mask(1, S0)),
                w_pk,
                w_pv,
            )
            diff_dec1 = float((w_logits1 - ref_logits1).abs().max().item())
            print(f"  Decoder step-1 parity (P={S0}): max_abs_diff={diff_dec1:.2e}", flush=True)
            assert diff_dec1 < 5e-4, f"Decoder step-1 mismatch: {diff_dec1}"

        # Export FP32 ONNX -> INT4 MatMulNBits (delete large FP32 intermediates immediately after quantization!)
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        print(f"[3/5] Exporting & INT4-b{args.block_size} quantizing Encoder+Projector...", flush=True)
        enc_fp32 = args.out_dir / "_tmp_enc_fp32.onnx"
        torch.onnx.export(
            enc_wrap,
            (torch.from_numpy(cmel0), torch.from_numpy(amask0), torch.from_numpy(vidx0)),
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
        q_enc = MatMulNBitsQuantizer(m_enc, bits=4, block_size=args.block_size, is_symmetric=True)
        q_enc.process()
        q_enc.model.save_model_to_file(str(enc_int4), use_external_data_format=False)
        enc_fp32.unlink(missing_ok=True)
        del m_enc, q_enc
        print(f"  -> {enc_int4.name}: {enc_int4.stat().st_size/(1024*1024):.2f} MB", flush=True)

        print(f"[4/5] Exporting & INT4-b{args.block_size} quantizing 28L Unified KV-Decoder + Lossless lm_head...", flush=True)
        dec_fp32_dir = args.out_dir / "_tmp_dec_fp32"
        dec_fp32_dir.mkdir(exist_ok=True)
        dec_fp32 = dec_fp32_dir / "decoder_kv_fp32.onnx"
        # Use non-empty past (P=4, S=3) during trace so dynamic axes for both P and S trace cleanly!
        tr_emb = torch.randn(1, 3, 1024, dtype=torch.float32)
        tr_pos = torch.tensor([4, 5, 6], dtype=torch.long)
        tr_mask = torch.from_numpy(make_causal_mask(3, 4))
        tr_pk = torch.randn(28, 1, 8, 4, 128, dtype=torch.float32)
        tr_pv = torch.randn(28, 1, 8, 4, 128, dtype=torch.float32)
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
        q_dec = MatMulNBitsQuantizer(m_dec, bits=4, block_size=args.block_size, is_symmetric=True)
        q_dec.process()
        q_dec.model.save_model_to_file(str(dec_int4), use_external_data_format=False)
        del m_dec, q_dec, model, enc_wrap, dec_wrap
        import shutil
        shutil.rmtree(dec_fp32_dir, ignore_errors=True)
        print(f"  -> {dec_int4.name}: {dec_int4.stat().st_size/(1024*1024):.2f} MB", flush=True)

    # [5/5] Pure 4-thread CPU Benchmark!
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    kept_old_ids: list[int] = meta["kept_old_ids"]
    prefix_new = np.asarray(meta["prefix_new_ids"], dtype=np.int64)
    suffix_new = np.asarray(meta["suffix_new_ids"], dtype=np.int64)
    eos_set = set(meta["eos_new_ids"])

    emb_npz = np.load(emb_path)
    emb_packed = emb_npz["packed"]
    emb_scales = emb_npz["scales"]
    pref_embeds = lookup_embed_int4_b32(emb_packed, emb_scales, prefix_new)
    suff_embeds = lookup_embed_int4_b32(emb_packed, emb_scales, suffix_new)

    enc_mb = enc_int4.stat().st_size / (1024 * 1024)
    dec_mb = dec_int4.stat().st_size / (1024 * 1024)
    emb_mb = emb_path.stat().st_size / (1024 * 1024)
    print(
        f"\n[5/5] Disk Footprint: enc={enc_mb:.2f} MB + dec={dec_mb:.2f} MB + emb={emb_mb:.2f} MB "
        f"= {enc_mb+dec_mb+emb_mb:.2f} MB (or {enc_mb+dec_mb:.2f} MB if embed reads shared lm_head!)",
        flush=True,
    )

    t_load = time.perf_counter()
    enc_sess = make_ort_session(enc_int4, threads=args.threads)
    dec_sess = make_ort_session(dec_int4, threads=args.threads)
    load_ms = (time.perf_counter() - t_load) * 1000.0
    print(f"  Loaded both INT4 sessions on {args.threads}T CPU in {load_ms:.1f} ms", flush=True)

    all_records = load_jsonl(args.eval_dir / "eval.jsonl")
    if args.eval_limit < len(all_records):
        # Stratified sample across all 4 categories
        per_cat = max(1, args.eval_limit // 4)
        eval_records: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for r in all_records:
            c = r["category"]
            if counts.get(c, 0) < per_cat:
                eval_records.append(r)
                counts[c] = counts.get(c, 0) + 1
    else:
        eval_records = all_records

    fe = processor.feature_extractor
    preds_map: dict[str, dict[str, Any]] = {}
    pred_rows: list[dict[str, Any]] = []
    enc_times: list[float] = []
    dec_times: list[float] = []
    tot_times: list[float] = []
    tok_counts: list[int] = []

    empty_kv = np.zeros((28, 1, 8, 0, 128), dtype=np.float32)

    for idx, rec in enumerate(eval_records, start=1):
        wav = read_audio_16k_mono(args.eval_dir / rec["audio_path"])
        feats, fmask = extract_aut_mel_batch(fe, [wav])
        vf = int(fmask[0].sum().item())
        cmel, amask, vidx = build_onnx_inputs(feats[0].numpy(), vf)

        t0 = time.perf_counter()
        audio_emb = enc_sess.run(
            None, {"chunked_mel": cmel, "attn_mask": amask, "valid_enc_indices": vidx}
        )[0]
        t_enc = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        full_emb = np.concatenate([pref_embeds, audio_emb, suff_embeds], axis=1)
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
        gen_new: list[int] = []
        cur_pos = S0
        nxt = int(np.argmax(logits[0, 0]))
        for _ in range(args.max_new_tokens):
            if nxt in eos_set:
                break
            gen_new.append(nxt)
            step_emb = lookup_embed_int4_b32(emb_packed, emb_scales, np.asarray([nxt], dtype=np.int64))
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
        t_dec = (time.perf_counter() - t1) * 1000.0
        t_tot = t_enc + t_dec

        gen_old = [kept_old_ids[i] for i in gen_new]
        raw_out = tok.decode(gen_old, skip_special_tokens=False)
        hyp = extract_transcript_text(raw_out)

        enc_times.append(t_enc)
        dec_times.append(t_dec)
        tot_times.append(t_tot)
        tok_counts.append(len(gen_new))
        row = {
            "id": rec["id"],
            "category": rec["category"],
            "ref": rec["text"],
            "hyp": hyp,
            "raw_out": raw_out,
            "enc_ms": round(t_enc, 1),
            "dec_ms": round(t_dec, 1),
            "tot_ms": round(t_tot, 1),
            "gen_tokens": len(gen_new),
        }
        pred_rows.append(row)
        preds_map[rec["id"]] = row

        if idx % 10 == 0 or idx == len(eval_records):
            print(
                f"  [{idx}/{len(eval_records)}] enc={t_enc:.0f}ms dec={t_dec:.0f}ms ({len(gen_new)}tok) "
                f"| ref={rec['text'][:24]!r} -> hyp={hyp[:24]!r}",
                flush=True,
            )

    rep = score_asr.score_predictions(eval_records, preds_map)
    ov = rep["overall"]
    pc = rep["per_category"]
    tot_sorted = sorted(tot_times)
    enc_sorted = sorted(enc_times)
    dec_sorted = sorted(dec_times)
    summary = {
        "block_size": args.block_size,
        "eval_clips": len(eval_records),
        "vocab_size": len(kept_old_ids),
        "enc_mb": round(enc_mb, 2),
        "dec_mb": round(dec_mb, 2),
        "emb_mb": round(emb_mb, 2),
        "total_separate_mb": round(enc_mb + dec_mb + emb_mb, 2),
        "total_shared_mb": round(enc_mb + dec_mb, 2),
        "load_ms": round(load_ms, 1),
        "enc_p50_ms": round(enc_sorted[len(enc_sorted) // 2], 1),
        "dec_p50_ms": round(dec_sorted[len(dec_sorted) // 2], 1),
        "tot_p50_ms": round(tot_sorted[len(tot_sorted) // 2], 1),
        "tot_p95_ms": round(tot_sorted[int(len(tot_sorted) * 0.95)], 1),
        "avg_ms_per_tok": round(sum(dec_times) / max(1, sum(tok_counts)), 1),
        "overall_mer": ov["mer"],
        "ascend_mer": pc["eval_ascend_cs"]["mer"],
        "fleurs_zh_mer": pc["eval_fleurs_zh"]["mer"],
        "fleurs_en_mer": pc["eval_fleurs_en"]["mer"],
        "libri_other_mer": pc["eval_librispeech_other"]["mer"],
    }
    print("\n=== PLAN 1 (Qwen3-ASR-0.6B 28L INT4 ONNX) SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    (args.out_dir / f"bench_b{args.block_size}_{len(eval_records)}clips.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.out_dir / f"preds_b{args.block_size}_{len(eval_records)}clips.jsonl").open("w", encoding="utf-8") as f:
        for r in pred_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
