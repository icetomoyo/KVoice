"""KVoice-ASR-Lite-143M Clean-Room Architecture (Stage 1 Pruned SANM-CTC + Fake-QAT & Stage 2 Audio-Conditioned Refiner).

Design goals (Apache-2.0 clean-room, <= 150 MB total on disk, ~145 ms 4T CPU):
1. Stage 1 (`KVoiceLiteCtcModel`):
   - Loads exact unquantized weights from Apache-2.0 `Fun-ASR-Nano-CTC` (`model.pt`, 1 + 49 core SANM + K `tp_encoders`
     + 5L Transformer CTC decoder + pruned ZH/EN `ctc_lo`).
   - Preserves ALL 50 core acoustic `encoders` intact while pruning only redundant top `tp_encoders` layers
     (e.g., 20 -> 6 layers = 56L total, saving ~28 MB & ~20% CPU latency).
   - Supports per-group symmetric 4-bit Fake-QAT (`block_size=32/64/128`) aligned with ONNX Runtime `MatMulNBits`
     so quantization degradation is eliminated during Stage-1 distillation.
   - Returns BOTH `ctc_logits` and `audio_hidden` (512-dim acoustic memory) in a single encoder pass!
2. Stage 2 (`KVoiceAudioRefiner`):
   - Lightweight 4-layer Audio-Conditioned Deliberation Transformer Decoder (~24-26M params -> ~15-16 MB INT4 b32).
   - Cross-attends directly to Stage-1 `audio_hidden` while conditioning on Stage-1 CTC draft (+ optional hotwords),
     simultaneously fixing homophones, code-switching, English words, punctuation, casing, and ITN (arXiv:2509.16622).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Fake-QAT for ONNX Runtime MatMulNBits (4-bit block-wise quantization)
# ---------------------------------------------------------------------------


def fake_quant_weight_nbits(
    weight: torch.Tensor,
    bits: int = 4,
    block_size: int = 32,
    symmetric: bool = True,
) -> torch.Tensor:
    """STE fake quantization matching ONNX Runtime MatMulNBits block quantization along input dim (dim=-1)."""
    if bits <= 0 or block_size <= 0:
        return weight
    orig_shape = weight.shape
    in_features = orig_shape[-1]
    pad = (block_size - (in_features % block_size)) % block_size
    w = F.pad(weight, (0, pad)) if pad > 0 else weight
    w_blocks = w.reshape(-1, block_size)

    if symmetric:
        qmax = (1 << (bits - 1)) - 1  # 7 for 4-bit
        qmin = -(1 << (bits - 1))     # -8 for 4-bit
        scale = w_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
        w_q = torch.clamp(torch.round(w_blocks / scale), qmin, qmax) * scale
    else:
        qmax = (1 << bits) - 1  # 15 for 4-bit
        w_min = w_blocks.amin(dim=-1, keepdim=True)
        w_max = w_blocks.amax(dim=-1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / float(qmax)
        zp = torch.clamp(torch.round(-w_min / scale), 0, qmax)
        w_q = (torch.clamp(torch.round(w_blocks / scale + zp), 0, qmax) - zp) * scale

    w_q = w_q.reshape(w.shape)
    if pad > 0:
        w_q = w_q[..., :in_features]
    # Straight-Through Estimator (STE)
    return weight + (w_q - weight).detach()


class QatLinear(nn.Linear):
    """Drop-in nn.Linear with toggleable block-wise 4-bit Fake-QAT."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_bits: int = 0
        self.qat_block_size: int = 32
        self.qat_symmetric: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.qat_bits > 0:
            w = fake_quant_weight_nbits(w, self.qat_bits, self.qat_block_size, self.qat_symmetric)
        return F.linear(x, w, self.bias)


def set_fake_qat(
    module: nn.Module,
    bits: int = 4,
    block_size: int = 32,
    symmetric: bool = True,
    skip_names: tuple[str, ...] = (),
) -> int:
    """Enable (bits=4) or disable (bits=0) Fake-QAT on all QatLinear modules."""
    count = 0
    for name, m in module.named_modules():
        if isinstance(m, QatLinear):
            if any(s in name for s in skip_names):
                m.qat_bits = 0
            else:
                m.qat_bits = bits
                m.qat_block_size = block_size
                m.qat_symmetric = symmetric
                count += 1
    return count


# ---------------------------------------------------------------------------
# Stage 1: Clean-Room SenseVoice/Fun-ASR SANM Encoder + 5L Transformer CTC
# ---------------------------------------------------------------------------


# Runtime kernel dispatch (autotuned once at GPU training startup; always uses standard ops on ONNX export!)
_FSMN_MODE: str = "conv1d"  # "unfold" | "conv1d_fp32" | "conv2d" | "conv1d"
_ATTN_MODE: str = "sdpa"    # "sdpa" | "matmul"


def _run_fsmn_conv(v_pad: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    """Execute depthwise FSMN conv using fastest verified kernel (avoids PyTorch BF16 cuDNN Conv1d 150x bug!)."""
    if torch.onnx.is_in_onnx_export() or _FSMN_MODE == "conv1d":
        return conv(v_pad)
    w = conv.weight  # (C, 1, K)
    if _FSMN_MODE == "unfold":
        k = w.size(-1)
        return (v_pad.unfold(2, k, 1) * w.to(v_pad.dtype).squeeze(1).unsqueeze(0).unsqueeze(2)).sum(dim=-1)
    if _FSMN_MODE == "conv1d_fp32":
        with torch.amp.autocast(device_type=v_pad.device.type, enabled=False):
            return F.conv1d(v_pad.float(), w.float(), bias=None, stride=1, padding=0, groups=conv.groups).to(v_pad.dtype)
    if _FSMN_MODE == "conv2d":
        return F.conv2d(
            v_pad.unsqueeze(2),
            w.to(v_pad.dtype).unsqueeze(2),
            bias=None,
            stride=(1, 1),
            padding=(0, 0),
            groups=conv.groups,
        ).squeeze(2)
    return conv(v_pad)


def autotune_sanm_kernels(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """Benchmark all 4 FSMN depthwise kernels + 2 attention kernels on target GPU (~0.5s) and pick fastest!"""
    global _FSMN_MODE, _ATTN_MODE
    if device.type != "cuda":
        return {"fsmn_mode": _FSMN_MODE, "attn_mode": _ATTN_MODE}

    import time

    C, K, B, T = 512, 11, 12, 160
    conv = nn.Conv1d(C, C, K, stride=1, padding=0, groups=C, bias=False).to(device)
    fsmn_timings: dict[str, float] = {}
    for mode in ("unfold", "conv1d_fp32", "conv2d", "conv1d"):
        _FSMN_MODE = mode
        # Warmup
        for _ in range(3):
            vp = torch.randn(B, C, T + K - 1, device=device, dtype=dtype, requires_grad=True)
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                y = _run_fsmn_conv(vp, conv)
            y.sum().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            vp = torch.randn(B, C, T + K - 1, device=device, dtype=dtype, requires_grad=True)
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                y = _run_fsmn_conv(vp, conv)
            y.sum().backward()
        torch.cuda.synchronize()
        fsmn_timings[mode] = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)
    best_fsmn = min(fsmn_timings, key=lambda k: fsmn_timings[k])
    _FSMN_MODE = best_fsmn

    # Benchmark SDPA (additive mask) vs explicit matmul
    attn_timings: dict[str, float] = {}
    q = torch.randn(B, 4, T, 128, device=device, dtype=dtype, requires_grad=True)
    k_t = torch.randn(B, 4, T, 128, device=device, dtype=dtype, requires_grad=True)
    v_t = torch.randn(B, 4, T, 128, device=device, dtype=dtype, requires_grad=True)
    m_add = torch.zeros(B, 1, 1, T, device=device, dtype=dtype)
    for amode in ("sdpa", "matmul"):
        for _ in range(3):
            if amode == "sdpa":
                out = F.scaled_dot_product_attention(q, k_t, v_t, attn_mask=m_add)
            else:
                sc = torch.matmul(q * (128 ** -0.5), k_t.transpose(-2, -1)) + m_add
                out = torch.matmul(torch.softmax(sc, dim=-1), v_t)
            out.sum().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            if amode == "sdpa":
                out = F.scaled_dot_product_attention(q, k_t, v_t, attn_mask=m_add)
            else:
                sc = torch.matmul(q * (128 ** -0.5), k_t.transpose(-2, -1)) + m_add
                out = torch.matmul(torch.softmax(sc, dim=-1), v_t)
            out.sum().backward()
        torch.cuda.synchronize()
        attn_timings[amode] = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)
    best_attn = min(attn_timings, key=lambda k: attn_timings[k])
    _ATTN_MODE = best_attn
    print(f"[autotune] FSMN (fwd+bwd ms/layer): {fsmn_timings} -> PICKED '{best_fsmn}'", flush=True)
    print(f"[autotune] ATTN (fwd+bwd ms/layer): {attn_timings} -> PICKED '{best_attn}'", flush=True)
    return {"fsmn_mode": best_fsmn, "fsmn_ms": fsmn_timings, "attn_mode": best_attn, "attn_ms": attn_timings}


class SinusoidalPositionEncoder(nn.Module):
    """Exact 1-indexed sinusoidal positional encoder matching FunASR / SenseVoice."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        T = x.size(1)
        D = x.size(2)
        half = D // 2
        positions = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).unsqueeze(1)  # (T, 1)
        log_inc = math.log(10000.0) / float(half - 1)
        inv_timescales = torch.exp(torch.arange(0, half, device=x.device, dtype=torch.float32) * (-log_inc))
        scaled = positions * inv_timescales.unsqueeze(0)  # (T, D/2)
        pe = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).unsqueeze(0)  # (1, T, D)
        return x + pe.to(x.dtype)


class MultiHeadedAttentionSANM(nn.Module):
    def __init__(
        self,
        n_head: int,
        in_feat: int,
        n_feat: int,
        kernel_size: int = 11,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_k = n_feat // n_head
        self.h = n_head
        self.n_feat = n_feat
        self.kernel_size = kernel_size
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = kernel_size - 1 - self.pad_left

        self.linear_out = QatLinear(n_feat, n_feat)
        self.linear_q_k_v = QatLinear(in_feat, n_feat * 3)
        self.fsmn_block = nn.Conv1d(n_feat, n_feat, kernel_size, stride=1, padding=0, groups=n_feat, bias=False)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.linear_q_k_v(x)
        q, k, v = torch.split(qkv, self.n_feat, dim=-1)

        # FSMN local memory branch on raw v: (B, T, D)
        v_conv = v.transpose(1, 2)  # (B, D, T)
        if mask is not None:
            # mask: (B, 1, T) boolean or float (1=valid, 0=pad)
            v_conv = v_conv * mask.to(v_conv.dtype)
        v_pad = F.pad(v_conv, (self.pad_left, self.pad_right))
        fsmn_memory = _run_fsmn_conv(v_pad, self.fsmn_block).transpose(1, 2) + v
        if mask is not None:
            fsmn_memory = fsmn_memory * mask.transpose(1, 2).to(fsmn_memory.dtype)

        # Standard multi-head attention (autotuned SDPA/matmul during training; explicit MatMul for ONNX export)
        q_h = q.view(B, T, self.h, self.d_k).transpose(1, 2)  # (B, H, T, d_k)
        k_h = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v_h = v.view(B, T, self.h, self.d_k).transpose(1, 2)

        if not torch.onnx.is_in_onnx_export() and _ATTN_MODE == "sdpa":
            attn_mask = None
            if mask is not None:
                # Additive float mask in q_h.dtype avoids bool-mask SDPA slow fallbacks
                attn_mask = torch.where(
                    mask.unsqueeze(1).bool(),
                    torch.zeros(1, device=q_h.device, dtype=q_h.dtype),
                    torch.full((1,), -1e4, device=q_h.device, dtype=q_h.dtype),
                )
            dp = self.dropout.p if self.training else 0.0
            att_out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask, dropout_p=dp)
            att_out = att_out.transpose(1, 2).contiguous().view(B, T, self.n_feat)
        else:
            scores = torch.matmul(q_h * (self.d_k ** -0.5), k_h.transpose(-2, -1))
            if mask is not None:
                key_mask = mask.unsqueeze(1) == 0  # (B, 1, 1, T)
                scores = scores.masked_fill(key_mask, -1e4)
                attn = torch.softmax(scores, dim=-1).masked_fill(key_mask, 0.0)
            else:
                attn = torch.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            att_out = torch.matmul(attn, v_h).transpose(1, 2).contiguous().view(B, T, self.n_feat)

        att_out = self.linear_out(att_out)
        return att_out + fsmn_memory


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.w_1 = QatLinear(d_model, d_ff)
        self.w_2 = QatLinear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class EncoderLayerSANM(nn.Module):
    def __init__(
        self,
        in_size: int,
        size: int,
        n_head: int = 4,
        d_ff: int = 2048,
        kernel_size: int = 11,
        dropout_rate: float = 0.0,
        stochastic_depth_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_size = in_size
        self.size = size
        self.self_attn = MultiHeadedAttentionSANM(n_head, in_size, size, kernel_size, dropout_rate)
        self.feed_forward = PositionwiseFeedForward(size, d_ff, dropout_rate)
        self.norm1 = nn.LayerNorm(in_size, eps=1e-5)
        self.norm2 = nn.LayerNorm(size, eps=1e-5)
        self.dropout = nn.Dropout(dropout_rate)
        self.stochastic_depth_rate = stochastic_depth_rate

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x_norm = self.norm1(x)
        att = self.dropout(self.self_attn(x_norm, mask))
        if self.in_size == self.size:
            x = residual + att
        else:
            x = att

        residual = x
        x_norm = self.norm2(x)
        ff = self.dropout(self.feed_forward(x_norm))
        x = residual + ff
        return x


class SenseVoiceAudioEncoder(nn.Module):
    """Exact Fun-ASR-Nano / SenseVoice SANM encoder with configurable `tp_encoders` depth."""

    def __init__(
        self,
        input_size: int = 560,
        output_size: int = 512,
        attention_heads: int = 4,
        linear_units: int = 2048,
        num_blocks: int = 50,
        tp_blocks: int = 20,
        kernel_size: int = 11,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.output_size = output_size
        self.embed = SinusoidalPositionEncoder()
        self.encoders0 = nn.ModuleList(
            [EncoderLayerSANM(input_size, output_size, attention_heads, linear_units, kernel_size, dropout_rate)]
        )
        self.encoders = nn.ModuleList(
            [
                EncoderLayerSANM(output_size, output_size, attention_heads, linear_units, kernel_size, dropout_rate)
                for _ in range(num_blocks - 1)
            ]
        )
        self.after_norm = nn.LayerNorm(output_size, eps=1e-5)
        self.tp_encoders = nn.ModuleList(
            [
                EncoderLayerSANM(output_size, output_size, attention_heads, linear_units, kernel_size, dropout_rate)
                for _ in range(tp_blocks)
            ]
        )
        self.tp_norm = nn.LayerNorm(output_size, eps=1e-5)

    def forward_core(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run frozen 50-layer core acoustic backbone (`encoders0` + `encoders` + `after_norm`)."""
        x = x * math.sqrt(float(self.output_size))
        x = self.embed(x)
        for layer in self.encoders0:
            x = layer(x, mask)
        for layer in self.encoders:
            x = layer(x, mask)
        return self.after_norm(x)

    def forward_tp(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run top `tp_encoders` + `tp_norm`."""
        if len(self.tp_encoders) > 0:
            for layer in self.tp_encoders:
                x = layer(x, mask)
            x = self.tp_norm(x)
        return x

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.forward_core(x, mask)
        return self.forward_tp(x, mask)


class CtcDecoderAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_head: int = 8, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.h = n_head
        self.d_k = d_model // n_head
        self.d_model = d_model
        self.linear_q = QatLinear(d_model, d_model)
        self.linear_k = QatLinear(d_model, d_model)
        self.linear_v = QatLinear(d_model, d_model)
        self.linear_out = QatLinear(d_model, d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.linear_q(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        if not torch.onnx.is_in_onnx_export() and _ATTN_MODE == "sdpa":
            attn_mask = None
            if mask is not None:
                attn_mask = torch.where(
                    mask.unsqueeze(1).bool(),
                    torch.zeros(1, device=q.device, dtype=q.dtype),
                    torch.full((1,), -1e4, device=q.device, dtype=q.dtype),
                )
            dp = self.dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
            out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_k ** -0.5)
            if mask is not None:
                key_mask = mask.unsqueeze(1) == 0
                scores = scores.masked_fill(key_mask, -1e4)
                attn = torch.softmax(scores, dim=-1).masked_fill(key_mask, 0.0)
            else:
                attn = torch.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.linear_out(out)


class CtcDecoderBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_head: int = 8, d_ff: int = 128, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.self_attn = CtcDecoderAttention(d_model, n_head, dropout_rate)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout_rate)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dropout(self.self_attn(self.norm1(x), mask))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x


class FunAsrCtcDecoder(nn.Module):
    def __init__(self, d_model: int = 512, proj_dim: int = 2048, n_layers: int = 5, n_head: int = 8, d_ff: int = 128, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.linear1 = QatLinear(d_model, proj_dim)
        self.linear2 = QatLinear(proj_dim, d_model)
        self.blocks = nn.ModuleList([CtcDecoderBlock(d_model, n_head, d_ff, dropout_rate) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.linear2(F.relu(self.linear1(x)))
        for blk in self.blocks:
            x = blk(x, mask)
        return x


class CtcHeadWrapper(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.ctc_lo = QatLinear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ctc_lo(x)


@dataclass
class KVoiceLiteConfig:
    input_size: int = 560
    d_model: int = 512
    num_blocks: int = 50
    tp_blocks: int = 6
    ctc_decoder_layers: int = 5
    vocab_size: int = 24576
    dropout_rate: float = 0.0


class KVoiceLiteCtcModel(nn.Module):
    """Stage-1 KVoice-ASR-Lite model: Pruned SANM Encoder + 5L Transformer CTC + Dual Output (logits, audio_hidden)."""

    def __init__(self, cfg: KVoiceLiteConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.audio_encoder = SenseVoiceAudioEncoder(
            input_size=cfg.input_size,
            output_size=cfg.d_model,
            num_blocks=cfg.num_blocks,
            tp_blocks=cfg.tp_blocks,
            dropout_rate=cfg.dropout_rate,
        )
        self.ctc_decoder = FunAsrCtcDecoder(
            d_model=cfg.d_model,
            n_layers=cfg.ctc_decoder_layers,
            dropout_rate=cfg.dropout_rate,
        )
        self.ctc = CtcHeadWrapper(cfg.d_model, cfg.vocab_size)

    def forward_from_core(
        self,
        h_core: torch.Tensor,
        lengths: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mask: torch.Tensor | None = None
        if lengths is not None:
            T = h_core.size(1)
            mask = (torch.arange(T, device=h_core.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(1)
        enc_h = self.audio_encoder.forward_tp(h_core, mask)
        dec_h = self.ctc_decoder(enc_h, mask)
        logits = self.ctc(dec_h)
        if return_hidden:
            return logits, enc_h
        return logits

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mask: torch.Tensor | None = None
        if lengths is not None:
            T = x.size(1)
            mask = (torch.arange(T, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(1)  # (B, 1, T)
        enc_h = self.audio_encoder(x, mask)
        dec_h = self.ctc_decoder(enc_h, mask)
        logits = self.ctc(dec_h)
        if return_hidden:
            return logits, enc_h
        return logits

    @classmethod
    def from_funasr_pt(
        cls,
        pt_path: str | Path,
        tp_layer_indices: Iterable[int] | None = None,
        keep_ctc_ids: list[int] | None = None,
        dropout_rate: float = 0.0,
        use_tp_norm_when_empty: bool = False,
    ) -> "KVoiceLiteCtcModel":
        """Load exact weights from `funasr-nano-with-ctc/model.pt` with optional `tp_encoders` & CTC vocab pruning."""
        sd = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]

        if tp_layer_indices is None:
            tp_indices = list(range(20))
        else:
            tp_indices = list(tp_layer_indices)

        vocab_size = len(keep_ctc_ids) if keep_ctc_ids is not None else int(sd["ctc.ctc_lo.weight"].shape[0])
        cfg = KVoiceLiteConfig(
            tp_blocks=len(tp_indices),
            vocab_size=vocab_size,
            dropout_rate=dropout_rate,
        )
        model = cls(cfg)

        new_sd: dict[str, torch.Tensor] = {}
        tp_map = {orig_idx: new_idx for new_idx, orig_idx in enumerate(tp_indices)}
        for k, v in sd.items():
            t = v.detach().float()
            if k.startswith("audio_encoder.tp_encoders."):
                parts = k.split(".")
                orig_idx = int(parts[2])
                if orig_idx not in tp_map:
                    continue
                parts[2] = str(tp_map[orig_idx])
                new_sd[".".join(parts)] = t
            elif k == "ctc.ctc_lo.weight" and keep_ctc_ids is not None:
                idx_t = torch.tensor(keep_ctc_ids, dtype=torch.long)
                new_sd[k] = t.index_select(0, idx_t)
            elif k == "ctc.ctc_lo.bias" and keep_ctc_ids is not None:
                idx_t = torch.tensor(keep_ctc_ids, dtype=torch.long)
                new_sd[k] = t.index_select(0, idx_t)
            elif k in ("audio_encoder.tp_norm.weight", "audio_encoder.tp_norm.bias") and len(tp_indices) == 0 and not use_tp_norm_when_empty:
                # Keep initialized weight in state_dict (unused when tp_blocks==0)
                new_sd[k] = t
            else:
                new_sd[k] = t

        missing, unexpected = model.load_state_dict(new_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch! missing={missing}, unexpected={unexpected}")
        return model


class KVoiceLiteOnnxWrapper(nn.Module):
    """ONNX export wrapper emitting `(logits, audio_hidden)` for Stage-1 + Stage-2 zero-overhead handoff."""

    def __init__(self, model: KVoiceLiteCtcModel, emit_hidden: bool = True, hidden_pool_stride: int = 2) -> None:
        super().__init__()
        self.model = model
        self.emit_hidden = emit_hidden
        self.hidden_pool_stride = hidden_pool_stride

    def forward(self, x: torch.Tensor):
        logits, enc_h = self.model(x, lengths=None, return_hidden=True)
        if not self.emit_hidden:
            return logits
        if self.hidden_pool_stride > 1:
            # 2x average pooling along time (16.7 Hz -> 8.3 Hz) with ceil_mode=True (zero dynamic trace branches!)
            h_t = enc_h.transpose(1, 2)  # (B, 512, T)
            enc_h = F.avg_pool1d(
                h_t,
                kernel_size=self.hidden_pool_stride,
                stride=self.hidden_pool_stride,
                ceil_mode=True,
            ).transpose(1, 2)
        return logits, enc_h


# ---------------------------------------------------------------------------
# Stage 2: Audio-Conditioned Deliberation / ITN / Punctuation / Hotword Refiner
# (~25M params -> ~15.5 MB INT4 b32 with tied lm_head/embed!)
# ---------------------------------------------------------------------------


@dataclass
class AudioRefinerConfig:
    vocab_size: int = 16384
    audio_dim: int = 512
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 1536
    max_seq_len: int = 512
    dropout: float = 0.0
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    sep_id: int = 3
    use_rope: bool = True
    rope_theta: float = 10000.0


def _build_rope_tables(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute ONNX-friendly real-valued RoPE cos/sin tables of shape (max_seq_len, head_dim // 2)."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding using pure opset-17 real ops (zero complex tensors).

    x: (B, H, T, D), cos/sin: (1, 1, T, D // 2)
    """
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos_t = cos.to(dtype=x.dtype)
    sin_t = sin.to(dtype=x.dtype)
    return torch.cat([x1 * cos_t - x2 * sin_t, x2 * cos_t + x1 * sin_t], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = QatLinear(d_model, d_ff, bias=False)
        self.w_up = QatLinear(d_model, d_ff, bias=False)
        self.w_down = QatLinear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class RefinerDecoderLayer(nn.Module):
    """Causal Self-Attention (with RoPE) + Audio Cross-Attention + SwiGLU FFN with explicit KV-cache support."""

    def __init__(self, cfg: AudioRefinerConfig) -> None:
        super().__init__()
        self.h = cfg.n_heads
        self.d_k = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model

        self.norm_self = RMSNorm(cfg.d_model)
        self.self_q = QatLinear(cfg.d_model, cfg.d_model, bias=False)
        self.self_k = QatLinear(cfg.d_model, cfg.d_model, bias=False)
        self.self_v = QatLinear(cfg.d_model, cfg.d_model, bias=False)
        self.self_o = QatLinear(cfg.d_model, cfg.d_model, bias=False)

        self.norm_cross = RMSNorm(cfg.d_model)
        self.cross_q = QatLinear(cfg.d_model, cfg.d_model, bias=False)
        self.cross_k = QatLinear(cfg.d_model, cfg.d_model, bias=False)
        self.cross_v = QatLinear(cfg.d_model, cfg.d_model, bias=False)
        self.cross_o = QatLinear(cfg.d_model, cfg.d_model, bias=False)

        self.norm_ffn = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        audio_kv: tuple[torch.Tensor, torch.Tensor] | None,
        audio_mem: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_mask: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        # 1. Causal Self-Attention (with RoPE applied before KV cache concat!)
        h = self.norm_self(x)
        q = self.self_q(h).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.self_k(h).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.self_v(h).view(B, T, self.h, self.d_k).transpose(1, 2)
        if rope_cos is not None and rope_sin is not None:
            q = _apply_rope(q, rope_cos, rope_sin)
            k = _apply_rope(k, rope_cos, rope_sin)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_k ** -0.5)
        if causal_mask is not None:
            scores = scores + causal_mask
        attn = self.dropout(torch.softmax(scores, dim=-1))
        self_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.d_model)
        x = x + self.dropout(self.self_o(self_out))

        # 2. Cross-Attention to Stage-1 acoustic memory (audio_hidden)
        hc = self.norm_cross(x)
        cq = self.cross_q(hc).view(B, T, self.h, self.d_k).transpose(1, 2)
        if audio_kv is not None:
            ck, cv = audio_kv
        else:
            assert audio_mem is not None
            Ta = audio_mem.size(1)
            ck = self.cross_k(audio_mem).view(B, Ta, self.h, self.d_k).transpose(1, 2)
            cv = self.cross_v(audio_mem).view(B, Ta, self.h, self.d_k).transpose(1, 2)
        c_scores = torch.matmul(cq, ck.transpose(-2, -1)) * (self.d_k ** -0.5)
        if audio_mask is not None:
            # audio_mask: (B, 1, 1, Ta) bool/float (1=valid)
            c_scores = c_scores.masked_fill(audio_mask == 0, -1e4)
        c_attn = self.dropout(torch.softmax(c_scores, dim=-1))
        cross_out = torch.matmul(c_attn, cv).transpose(1, 2).contiguous().view(B, T, self.d_model)
        x = x + self.dropout(self.cross_o(cross_out))

        # 3. SwiGLU FFN
        x = x + self.dropout(self.ffn(self.norm_ffn(x)))
        return x, present_kv


class KVoiceAudioRefiner(nn.Module):
    """Stage-2 Audio-Conditioned Deliberation Refiner (~10.9 MB INT4 b32 with RoPE + tied lm_head/embed).

    Input sequence during training & inference:
      [BOS] <optional hotwords> [SEP] <CTC draft tokens> [SEP] <target clean ITN/punctuated tokens> [EOS]
    Loss is computed ONLY on `<target clean tokens> [EOS]`!
    """

    def __init__(self, cfg: AudioRefinerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.use_rope:
            self.pos_embed = None
            cos_t, sin_t = _build_rope_tables(cfg.max_seq_len, cfg.d_model // cfg.n_heads, theta=cfg.rope_theta)
            self.register_buffer("rope_cos", cos_t, persistent=False)
            self.register_buffer("rope_sin", sin_t, persistent=False)
        else:
            self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.audio_proj = nn.Sequential(
            QatLinear(cfg.audio_dim, cfg.d_model),
            RMSNorm(cfg.d_model),
        )
        self.layers = nn.ModuleList([RefinerDecoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.norm_out = RMSNorm(cfg.d_model)
        # Weight-tied output head (saves 6.3M params / ~4 MB on disk!)
        self.lm_head = QatLinear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self._init_weights()

    def _init_weights(self) -> None:
        """GPT-2/Qwen-style std=0.02 init (prevents tied lm_head std=1.0 self-echo logit explosion!)."""
        std = 0.02
        resid_std = std / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
        if self.pos_embed is not None:
            nn.init.normal_(self.pos_embed.weight, mean=0.0, std=std)
        for name, m in self.named_modules():
            if isinstance(m, (nn.Linear, QatLinear)):
                if m is self.lm_head:
                    continue  # tied to embed_tokens.weight
                is_resid = name.endswith(("self_o", "cross_o", "w_down"))
                nn.init.normal_(m.weight, mean=0.0, std=resid_std if is_resid else std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _get_rope(self, pos: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.cfg.use_rope:
            return None, None
        cos = self.rope_cos[pos].unsqueeze(1)  # (1, 1, T, d_k//2)
        sin = self.rope_sin[pos].unsqueeze(1)
        return cos, sin

    def forward(
        self,
        input_ids: torch.Tensor,
        audio_hidden: torch.Tensor,
        audio_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.embed_tokens(input_ids)
        if self.pos_embed is not None:
            x = x + self.pos_embed(pos)
        rope_cos, rope_sin = self._get_rope(pos)
        audio_mem = self.audio_proj(audio_hidden)

        audio_mask: torch.Tensor | None = None
        if audio_lengths is not None:
            Ta = audio_mem.size(1)
            audio_mask = (torch.arange(Ta, device=x.device).unsqueeze(0) < audio_lengths.unsqueeze(1)).unsqueeze(1).unsqueeze(1)

        causal_mask = torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype)
        causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0).unsqueeze(0)

        for layer in self.layers:
            x, _ = layer(
                x,
                audio_kv=None,
                audio_mem=audio_mem,
                audio_mask=audio_mask,
                past_kv=None,
                causal_mask=causal_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
        x = self.norm_out(x)
        return self.lm_head(x)

    def forward_kv(
        self,
        input_ids: torch.Tensor,
        audio_hidden: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        pos_offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ONNX-friendly KV-cache step (supports both prefill T>1 and decode T=1)."""
        B, T = input_ids.shape
        pos = pos_offset.view(1, 1) + torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.embed_tokens(input_ids)
        if self.pos_embed is not None:
            x = x + self.pos_embed(pos)
        rope_cos, rope_sin = self._get_rope(pos)
        audio_mem = self.audio_proj(audio_hidden)

        past_len = past_k.size(3)
        total_len = past_len + T
        # Build causal mask for (T, past_len + T)
        q_idx = torch.arange(T, device=x.device).unsqueeze(1) + past_len
        k_idx = torch.arange(total_len, device=x.device).unsqueeze(0)
        causal_mask = torch.where(k_idx <= q_idx, torch.zeros(1, device=x.device, dtype=x.dtype), torch.full((1,), -1e4, device=x.device, dtype=x.dtype))
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        new_ks = []
        new_vs = []
        for idx, layer in enumerate(self.layers):
            pk = past_k[idx]
            pv = past_v[idx]
            x, (nk, nv) = layer(
                x,
                audio_kv=None,
                audio_mem=audio_mem,
                audio_mask=None,
                past_kv=(pk, pv),
                causal_mask=causal_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            new_ks.append(nk)
            new_vs.append(nv)

        logits = self.lm_head(self.norm_out(x))
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)
