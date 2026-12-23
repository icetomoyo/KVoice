"""Route B: MIT `openai/whisper-small` Encoder Pruned (12->8L) + Variable-Length CTC Head (~62M, ~64 MB INT8).

Key innovations over stock Whisper:
1. Drops the entire autoregressive Decoder (eliminates slow sequential decoding & silence hallucinations).
2. Prunes the MIT Whisper-Small Encoder from 12 -> 8 layers (~33% smaller & faster).
3. Slices `embed_positions.weight[:T_half]` dynamically so short 2-8s utterances run natively
   without 30-second zero-padding waste!
4. Adds a lightweight 2x temporal conv + CTC head -> identical `(B, 80, T) -> (B, T//4, V)` contract
   as Route A, dropping cleanly into pure `onnxruntime-node` `@kvoice/runtime`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouteBConfig:
    vocab_size: int
    base_model_id: str = "openai/whisper-small"
    keep_layers: int = 8
    d_model: int = 768
    num_heads: int = 12
    ffn_dim: int = 3072
    max_source_positions: int = 1500
    n_mels: int = 80
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def select_pruned_layer_indices(total_layers: int, keep_layers: int) -> list[int]:
    """Uniformly select `keep_layers` indices preserving first and last acoustic layers."""
    if keep_layers >= total_layers:
        return list(range(total_layers))
    if keep_layers <= 1:
        return [0]
    indices = [
        round(i * (total_layers - 1) / (keep_layers - 1))
        for i in range(keep_layers)
    ]
    # Deduplicate while preserving order
    seen: set[int] = set()
    unique: list[int] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            unique.append(idx)
    return unique


class PureOnnxWhisperEncoderLayer(nn.Module):
    """Exact WhisperEncoderLayer weight layout with explicit standard-op attention for ONNX."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def load_from_hf_layer(self, hf_layer: nn.Module) -> None:
        self.self_attn_layer_norm.load_state_dict(hf_layer.self_attn_layer_norm.state_dict())
        self.q_proj.load_state_dict(hf_layer.self_attn.q_proj.state_dict())
        self.k_proj.load_state_dict(hf_layer.self_attn.k_proj.state_dict())
        self.v_proj.load_state_dict(hf_layer.self_attn.v_proj.state_dict())
        self.out_proj.load_state_dict(hf_layer.self_attn.out_proj.state_dict())
        self.final_layer_norm.load_state_dict(hf_layer.final_layer_norm.state_dict())
        self.fc1.load_state_dict(hf_layer.fc1.state_dict())
        self.fc2.load_state_dict(hf_layer.fc2.state_dict())

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        residual = x
        h = self.self_attn_layer_norm(x)
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        x = residual + self.drop(self.out_proj(ctx))

        residual = x
        h = self.final_layer_norm(x)
        h = self.drop(F.gelu(self.fc1(h)))
        x = residual + self.drop(self.fc2(h))
        return x


class WhisperEncoderCtcModel(nn.Module):
    """Variable-length pruned MIT Whisper Encoder + 2x Subsampling CTC Head (Route B)."""

    def __init__(self, cfg: RouteBConfig):
        super().__init__()
        self.cfg = cfg
        self.subsample_factor = 4
        self.conv1 = nn.Conv1d(cfg.n_mels, cfg.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(cfg.max_source_positions, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                PureOnnxWhisperEncoderLayer(cfg.d_model, cfg.num_heads, cfg.ffn_dim, cfg.dropout)
                for _ in range(cfg.keep_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(cfg.d_model)

        # Lightweight 2x temporal downsampling adapter (20 ms -> 40 ms frame rate) + CTC head
        self.adapter_conv = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=2, padding=1)
        self.adapter_norm = nn.LayerNorm(cfg.d_model)
        self.adapter_drop = nn.Dropout(cfg.dropout)
        self.ctc_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    @classmethod
    def from_pretrained_whisper(
        cls,
        vocab_size: int,
        base_model_id: str = "openai/whisper-small",
        keep_layers: int = 8,
        dropout: float = 0.1,
    ) -> "WhisperEncoderCtcModel":
        from transformers import WhisperModel

        hf = WhisperModel.from_pretrained(base_model_id)
        enc = hf.encoder
        cfg = RouteBConfig(
            vocab_size=vocab_size,
            base_model_id=base_model_id,
            keep_layers=keep_layers,
            d_model=int(hf.config.d_model),
            num_heads=int(hf.config.encoder_attention_heads),
            ffn_dim=int(hf.config.encoder_ffn_dim),
            max_source_positions=int(hf.config.max_source_positions),
            n_mels=int(hf.config.num_mel_bins),
            dropout=dropout,
        )
        model = cls(cfg)
        model.conv1.load_state_dict(enc.conv1.state_dict())
        model.conv2.load_state_dict(enc.conv2.state_dict())
        model.embed_positions.load_state_dict(enc.embed_positions.state_dict())
        model.layer_norm.load_state_dict(enc.layer_norm.state_dict())

        kept_indices = select_pruned_layer_indices(len(enc.layers), keep_layers)
        for dst_i, src_i in enumerate(kept_indices):
            model.layers[dst_i].load_from_hf_layer(enc.layers[src_i])

        del hf
        return model

    def output_lengths(self, mel_lens: torch.Tensor) -> torch.Tensor:
        l1 = (mel_lens + 1) // 2
        return (l1 + 1) // 2

    def forward(
        self,
        mel_features: torch.Tensor,
        mel_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: `(B, 80, T)` -> CTC logits `(B, T_out, V)` with zero 30s padding."""
        h = F.gelu(self.conv1(mel_features))
        h = F.gelu(self.conv2(h))  # (B, D, T_half)
        h = h.transpose(1, 2)      # (B, T_half, D)

        t_half = h.shape[1]
        pos_ids = torch.arange(t_half, device=h.device)
        h = h + self.embed_positions(pos_ids).unsqueeze(0)

        key_padding_mask = None
        if mel_lens is not None:
            half_lens = (mel_lens + 1) // 2
            key_padding_mask = pos_ids.unsqueeze(0) >= half_lens.unsqueeze(1)

        for layer in self.layers:
            h = layer(h, key_padding_mask=key_padding_mask)
        h = self.layer_norm(h)

        # 2x downsampling adapter -> (B, T_out, D)
        h = F.gelu(self.adapter_conv(h.transpose(1, 2))).transpose(1, 2)
        h = self.adapter_drop(self.adapter_norm(h))
        return self.ctc_head(h)
