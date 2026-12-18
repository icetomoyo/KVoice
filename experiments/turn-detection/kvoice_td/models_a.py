"""Route A: Whisper-Tiny encoder + attention pooling + classification head.

Faithfully matches `pipecat-ai/smart-turn` (`train.py` commit 4e12f2bb):
- Backbone: `openai/whisper-tiny` multilingual encoder only (`max_source_positions=400` for 8s = 800 mel frames).
- Attention pooling: Linear(d_model, 256) -> Tanh -> Linear(256, 1) -> Softmax over time.
- Classifier head: Linear(d_model, 256) -> LayerNorm(256) -> GELU -> Dropout(0.1) -> Linear(256, 64) -> GELU -> Linear(64, 1).
- Supports explicit load diagnostics (loaded/missing/unexpected keys + encoder weight stats),
  stage-wise freezing/unfreezing, asymmetric false-cut weighting, and post-hoc temperature calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder


@dataclass
class LoadDiagnostics:
    base_model: str
    loaded_encoder_keys: int
    missing_keys: list[str]
    unexpected_keys: list[str]
    pos_embed_truncated_from: int | None
    encoder_weight_sample_mean: float
    encoder_weight_sample_std: float
    total_params: int
    trainable_params: int


class WhisperTinyTurnModel(nn.Module):
    """Route A model mirroring SmartTurnV3Model with clean PyTorch / ONNX interface."""

    def __init__(self, config: WhisperConfig):
        super().__init__()
        self.config = config
        self.config.max_source_positions = 400
        self.encoder = WhisperEncoder(self.config)
        hidden_size = self.config.d_model

        self.pool_attention = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Temperature buffer for post-hoc probability calibration (1.0 = uncalibrated)
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))
        self._init_head_weights()

    def _init_head_weights(self) -> None:
        for seq in (self.pool_attention, self.classifier):
            for m in seq:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    @classmethod
    def from_whisper_pretrained(
        cls,
        base_model_name: str = "openai/whisper-tiny",
    ) -> tuple["WhisperTinyTurnModel", LoadDiagnostics]:
        """Initialize encoder from HuggingFace/ModelScope Whisper checkpoint and report full diagnostics."""
        from transformers import WhisperModel

        src_config = WhisperConfig.from_pretrained(base_model_name)
        src_whisper = WhisperModel.from_pretrained(base_model_name)
        src_enc_sd = src_whisper.encoder.state_dict()

        model = cls(src_config)
        pos_truncated_from: int | None = None
        if "embed_positions.weight" in src_enc_sd:
            orig_pos = src_enc_sd["embed_positions.weight"]
            if orig_pos.shape[0] > 400:
                pos_truncated_from = int(orig_pos.shape[0])
                src_enc_sd["embed_positions.weight"] = orig_pos[:400].clone()

        incompatible = model.encoder.load_state_dict(src_enc_sd, strict=False)
        del src_whisper

        sample_w = model.encoder.layers[0].self_attn.q_proj.weight.detach().float()
        diag = LoadDiagnostics(
            base_model=base_model_name,
            loaded_encoder_keys=len(src_enc_sd) - len(incompatible.unexpected_keys),
            missing_keys=list(incompatible.missing_keys),
            unexpected_keys=list(incompatible.unexpected_keys),
            pos_embed_truncated_from=pos_truncated_from,
            encoder_weight_sample_mean=float(sample_w.mean().item()),
            encoder_weight_sample_std=float(sample_w.std().item()),
            total_params=sum(p.numel() for p in model.parameters()),
            trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        return model, diag

    def set_trainable_stage(self, stage: str, unfreeze_last_n_layers: int = 2) -> dict[str, int]:
        """Configure trainable parameters for Stage 1 (head_only) or Stage 2 (partial_unfreeze)."""
        for p in self.parameters():
            p.requires_grad = False
        for p in self.pool_attention.parameters():
            p.requires_grad = True
        for p in self.classifier.parameters():
            p.requires_grad = True

        if stage == "head_only":
            pass
        elif stage == "partial_unfreeze":
            n_layers = len(self.encoder.layers)
            start = max(0, n_layers - unfreeze_last_n_layers)
            for idx in range(start, n_layers):
                for p in self.encoder.layers[idx].parameters():
                    p.requires_grad = True
            for p in self.encoder.layer_norm.parameters():
                p.requires_grad = True
        elif stage == "full":
            for p in self.encoder.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown stage: {stage}")

        return {
            "total_params": sum(p.numel() for p in self.parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "encoder_trainable_params": sum(p.numel() for p in self.encoder.parameters() if p.requires_grad),
            "head_trainable_params": sum(
                p.numel() for p in list(self.pool_attention.parameters()) + list(self.classifier.parameters()) if p.requires_grad
            ),
        }

    def forward_logits(self, input_features: torch.Tensor) -> torch.Tensor:
        """input_features: (B, 80, 800) -> raw logits (B, 1)."""
        enc_out = self.encoder(input_features=input_features).last_hidden_state  # (B, 400, 384)
        attn_w = F.softmax(self.pool_attention(enc_out), dim=1)  # (B, 400, 1)
        pooled = torch.sum(enc_out * attn_w, dim=1)  # (B, 384)
        logits = self.classifier(pooled)  # (B, 1)
        return logits / self.temperature.clamp(min=0.05)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """Returns calibrated end-of-turn probability (B, 1) matching Smart Turn ONNX contract."""
        return torch.sigmoid(self.forward_logits(input_features))


def compute_route_a_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    false_cut_weight: float = 1.5,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted BCE loss that can penalize false cuts (label=0 predicted high) and balance per-source class skew."""
    logits_flat = logits.view(-1)
    labels_flat = labels.float().view(-1)
    per_sample = F.binary_cross_entropy_with_logits(logits_flat, labels_flat, reduction="none")
    weights = torch.where(labels_flat < 0.5, torch.full_like(labels_flat, false_cut_weight), torch.ones_like(labels_flat))
    if sample_weights is not None:
        weights = weights * sample_weights.float().view(-1)
    return (per_sample * weights).sum() / weights.sum().clamp(min=1e-6)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> float:
    """Post-hoc temperature scaling on dev set logits to calibrate output probabilities."""
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
    logits_d = logits.detach().float().view(-1)
    labels_d = labels.detach().float().view(-1)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.1, max=10.0)
        loss = F.binary_cross_entropy_with_logits(logits_d / temp, labels_d)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.1, max=10.0).item())
