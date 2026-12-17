"""Route B: Ultra-small strictly causal streaming turn detector (~0.65M params).

Architecture per `docs/research/turn-detection-training.md` Section 4.1:
- Consumes 320 samples (20 ms at 16 kHz) per step.
- Strictly causal 25 ms window / 10 ms hop / 40-dim log-mel; 2 consecutive frames stacked -> 80-dim.
- Fixed train-set normalization buffers (feat_mean, feat_std) — NO full-clip/future normalization.
- Linear(80, 64) + LayerNorm + GELU -> 2-layer unidirectional GRU (hidden=256) -> LayerNorm -> Linear(256, 1) -> Sigmoid.
- Parameter count: ~648K (~0.65M).
- Exact equivalence between `forward_features()` (training on full sequences) and `step_features()` /
  `StreamingRouteBOnnxWrapper` (single-step streaming ONNX inference).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvoice_td.features import CausalLogMelFrontend, ROUTE_B_FRAME


def _gru_cell_from_layer(
    x: torch.Tensor,
    h: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor,
) -> torch.Tensor:
    """Exact single-step PyTorch GRU equations in plain MatMul ops (clean ONNX & INT8 export)."""
    gi = torch.matmul(x, w_ih.t()) + b_ih
    gh = torch.matmul(h, w_hh.t()) + b_hh
    i_r, i_z, i_n = torch.chunk(gi, 3, dim=-1)
    h_r, h_z, h_n = torch.chunk(gh, 3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    return (1.0 - z) * n + z * h


class CausalGRUTurnModel(nn.Module):
    """Strictly causal bilingual streaming turn detector (~0.65M params)."""

    def __init__(
        self,
        in_dim: int = 80,
        proj_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        dual_head: bool = False,
    ):
        super().__init__()
        if num_layers != 2:
            raise ValueError("Route B specification uses exactly 2 unidirectional GRU layers.")
        self.in_dim = in_dim
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dual_head = dual_head

        self.frontend = CausalLogMelFrontend()
        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

        self.proj = nn.Linear(in_dim, proj_dim)
        self.proj_norm = nn.LayerNorm(proj_dim)
        self.gru = nn.GRU(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout,
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.speech_head = nn.Linear(hidden_dim, 1) if dual_head else None

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.float().view(self.in_dim))
        self.feat_std.copy_(std.float().clamp(min=1e-4).view(self.in_dim))

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (fe_state [B, 240], h0 [B, 256], h1 [B, 256])."""
        dev = device or self.feat_mean.device
        fe_state = self.frontend.init_state(batch_size, dev)
        h0 = torch.zeros(batch_size, self.hidden_dim, device=dev, dtype=torch.float32)
        h1 = torch.zeros(batch_size, self.hidden_dim, device=dev, dtype=torch.float32)
        return fe_state, h0, h1

    def _normalize(self, feat: torch.Tensor) -> torch.Tensor:
        return (feat - self.feat_mean) / self.feat_std

    def forward_features_dual(
        self,
        feats: torch.Tensor,
        h_init: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Sequence forward returning (end_logits, optional speech_logits, h_final)."""
        x = F.gelu(self.proj_norm(self.proj(self._normalize(feats))))
        y, h_final = self.gru(x, h_init)
        yn = self.out_norm(y)
        end_logits = self.head(yn).squeeze(-1) / self.temperature.clamp(min=0.05)
        speech_logits = self.speech_head(yn).squeeze(-1) if self.speech_head is not None else None
        return end_logits, speech_logits, h_final

    def forward_features(
        self,
        feats: torch.Tensor,
        h_init: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequence forward on stacked causal features.

        Args:
            feats: (B, T, 80)
            h_init: optional (2, B, 256)
        Returns:
            logits: (B, T)
            h_final: (2, B, 256)
        """
        logits, _, h_final = self.forward_features_dual(feats, h_init)
        return logits, h_final

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Full-clip causal forward from raw 16 kHz waveform (B, T_samples) -> logits (B, T_steps)."""
        feats = self.frontend(wav)
        logits, _ = self.forward_features(feats)
        return logits

    def step(
        self,
        audio_chunk: torch.Tensor,
        fe_state: torch.Tensor,
        h0: torch.Tensor,
        h1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single 20 ms streaming step from raw PCM chunk (B, 320).

        Returns:
            p_end: (B, 1) end-of-turn probability in [0, 1]
            new_fe_state: (B, 240)
            new_h0: (B, 256)
            new_h1: (B, 256)
        """
        feat, new_fe_state = self.frontend.step(audio_chunk, fe_state)
        x = F.gelu(self.proj_norm(self.proj(self._normalize(feat))))
        new_h0 = _gru_cell_from_layer(
            x,
            h0,
            self.gru.weight_ih_l0,
            self.gru.weight_hh_l0,
            self.gru.bias_ih_l0,
            self.gru.bias_hh_l0,
        )
        new_h1 = _gru_cell_from_layer(
            new_h0,
            h1,
            self.gru.weight_ih_l1,
            self.gru.weight_hh_l1,
            self.gru.bias_ih_l1,
            self.gru.bias_hh_l1,
        )
        logit = self.head(self.out_norm(new_h1)) / self.temperature.clamp(min=0.05)
        p_end = torch.sigmoid(logit)
        return p_end, new_fe_state, new_h0, new_h1


class RouteBStepOnnxWrapper(nn.Module):
    """Thin wrapper for clean single-step ONNX export with fixed named I/O."""

    def __init__(self, model: CausalGRUTurnModel):
        super().__init__()
        self.model = model

    def forward(
        self,
        audio_chunk: torch.Tensor,
        fe_state: torch.Tensor,
        h0: torch.Tensor,
        h1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.step(audio_chunk, fe_state, h0, h1)


def compute_route_b_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    pause_weights: torch.Tensor,
    false_cut_weight: float = 1.5,
    teacher_probs: torch.Tensor | None = None,
    teacher_mask: torch.Tensor | None = None,
    alpha_hard: float = 0.8,
    alpha_soft: float = 0.2,
    speech_logits: torch.Tensor | None = None,
    speech_labels: torch.Tensor | None = None,
    speech_mask: torch.Tensor | None = None,
    speech_loss_weight: float = 0.3,
) -> torch.Tensor:
    """Per-pause normalized masked BCE loss (+ optional auxiliary frame p_speech head + optional causal distillation)."""
    raw_bce = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    asym = torch.where(labels < 0.5, torch.full_like(labels, false_cut_weight), torch.ones_like(labels))
    eff_w = mask * pause_weights * asym
    denom = eff_w.sum().clamp(min=1e-6)
    hard_loss = (raw_bce * eff_w).sum() / denom

    total_loss = hard_loss
    if teacher_probs is not None and teacher_mask is not None:
        t_w = mask * teacher_mask * pause_weights
        t_denom = t_w.sum()
        if float(t_denom.item()) >= 1e-6:
            soft_bce = F.binary_cross_entropy_with_logits(logits, teacher_probs.float().clamp(1e-4, 1.0 - 1e-4), reduction="none")
            soft_loss = (soft_bce * t_w).sum() / t_denom
            total_loss = alpha_hard * hard_loss + alpha_soft * soft_loss

    if speech_logits is not None and speech_labels is not None and speech_mask is not None:
        sp_denom = speech_mask.sum()
        if float(sp_denom.item()) >= 1.0:
            sp_bce = F.binary_cross_entropy_with_logits(speech_logits, speech_labels.float(), reduction="none")
            sp_loss = (sp_bce * speech_mask).sum() / sp_denom
            total_loss = total_loss + speech_loss_weight * sp_loss

    return total_loss
