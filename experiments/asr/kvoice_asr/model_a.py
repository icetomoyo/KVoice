"""Route A: 100% from-scratch lightweight Subsampled Conformer-CTC (~42M params, ~44 MB INT8).

Uses strictly standard ONNX operators (Conv, LayerNorm, MatMul, Softmax, SiLU) for zero-dependency
CPU `onnxruntime-node` inference (no sherpa-onnx, no custom k2 ops).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouteAConfig:
    vocab_size: int
    n_mels: int = 80
    d_model: int = 384
    num_layers: int = 12
    num_heads: int = 6
    ffn_mult: int = 4
    conv_kernel: int = 15
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


class Conv2dSubsampling4(nn.Module):
    """4x temporal + 4x frequency Conv2d subsampling: (B, 80, T) -> (B, T//4, d_model)."""

    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        mid = d_model // 2
        self.conv1 = nn.Conv2d(1, mid, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(mid, d_model, kernel_size=3, stride=2, padding=1)
        freq_out = ((n_mels + 1) // 2 + 1) // 2  # 80 -> 40 -> 20
        self.proj = nn.Linear(d_model * freq_out, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, 80, T) -> (B, 1, T, 80)
        x = mel.transpose(1, 2).unsqueeze(1)
        x = F.silu(self.conv1(x))
        x = F.silu(self.conv2(x))
        b, c, t_out, f_out = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t_out, c * f_out)
        return self.norm(self.proj(x))


class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, mult: int, dropout: float):
        super().__init__()
        hidden = d_model * mult
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop(F.silu(self.fc1(h)))
        return self.drop(self.fc2(h))


class MultiHeadAttentionModule(nn.Module):
    """Explicit standard-op Multi-Head Self-Attention for clean ONNX export."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            # key_padding_mask: (B, T) True where padded
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        return self.drop(self.out_proj(ctx))


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.post_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.pw1(h).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.post_norm(h))
        return self.drop(self.pw2(h))


class ConformerBlock(nn.Module):
    def __init__(self, cfg: RouteAConfig):
        super().__init__()
        self.ffn1 = FeedForwardModule(cfg.d_model, cfg.ffn_mult, cfg.dropout)
        self.attn = MultiHeadAttentionModule(cfg.d_model, cfg.num_heads, cfg.dropout)
        self.conv = ConformerConvModule(cfg.d_model, cfg.conv_kernel, cfg.dropout)
        self.ffn2 = FeedForwardModule(cfg.d_model, cfg.ffn_mult, cfg.dropout)
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn(x, key_padding_mask=key_padding_mask)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class ConformerCtcModel(nn.Module):
    """Variable-length non-autoregressive Conformer-CTC student (Route A)."""

    def __init__(self, cfg: RouteAConfig):
        super().__init__()
        self.cfg = cfg
        self.subsample_factor = 4
        self.subsampling = Conv2dSubsampling4(cfg.n_mels, cfg.d_model)
        self.blocks = nn.ModuleList([ConformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.ctc_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def output_lengths(self, mel_lens: torch.Tensor) -> torch.Tensor:
        l1 = (mel_lens + 1) // 2
        return (l1 + 1) // 2

    def forward(
        self,
        mel_features: torch.Tensor,
        mel_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: `(B, 80, T)` -> CTC logits `(B, T_out, V)`."""
        x = self.subsampling(mel_features)
        key_padding_mask = None
        if mel_lens is not None:
            out_lens = self.output_lengths(mel_lens)
            t_max = x.shape[1]
            arange = torch.arange(t_max, device=x.device).unsqueeze(0)
            key_padding_mask = arange >= out_lens.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
        return self.ctc_head(x)
