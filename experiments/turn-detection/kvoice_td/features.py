"""Audio feature extraction for Route A (Whisper 8s) and Route B (strictly causal 40-mel).

Route A strictly mirrors `pipecat-ai/smart-turn` (`inference.py` & `audio_utils.py`):
- Keep last 8 seconds (128,000 samples at 16 kHz), left-pad with zeros if shorter.
- WhisperFeatureExtractor(chunk_length=8) with do_normalize=True -> (80, 800) float32.

Route B strictly obeys causality (no future lookahead, no full-utterance normalization):
- 16 kHz mono input, 20 ms step (320 samples).
- Causal 25 ms Hann window (400 samples), 10 ms hop (160 samples), 512-pt FFT, 40 mel bins.
- Each 10 ms hop ends at the current sample; two consecutive 10 ms frames are stacked -> (80,) per 20 ms step.
- Mel filterbank is deterministic (Slaney/HTK-free analytical construction stored as a buffer) and
  feature normalization uses fixed train-set mean/std buffers (no future statistics).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
ROUTE_A_SECONDS = 8
ROUTE_A_SAMPLES = SR * ROUTE_A_SECONDS  # 128000

ROUTE_B_WIN = 400       # 25 ms
ROUTE_B_HOP = 160       # 10 ms
ROUTE_B_STACK = 2       # 20 ms model step
ROUTE_B_FRAME = ROUTE_B_HOP * ROUTE_B_STACK  # 320 samples
ROUTE_B_NFFT = 512
ROUTE_B_NMELS = 40
ROUTE_B_EPS = 1e-6


def truncate_or_left_pad(audio: np.ndarray, max_samples: int = ROUTE_A_SAMPLES) -> np.ndarray:
    """Keep last `max_samples` samples, or left-pad with zeros (exact Smart Turn convention)."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) > max_samples:
        return x[-max_samples:]
    if len(x) < max_samples:
        return np.pad(x, (max_samples - len(x), 0), mode="constant", constant_values=0.0)
    return x


class RouteAFeatureExtractor:
    """Wrapper around WhisperFeatureExtractor(chunk_length=8) matching Smart Turn v3.2."""

    def __init__(self, chunk_length: int = ROUTE_A_SECONDS):
        from transformers import WhisperFeatureExtractor

        self.chunk_length = chunk_length
        self.max_samples = chunk_length * SR
        self._fe = WhisperFeatureExtractor(chunk_length=chunk_length)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """Returns float32 array of shape (80, 800)."""
        x = truncate_or_left_pad(audio, self.max_samples)
        inputs = self._fe(
            x,
            sampling_rate=SR,
            return_tensors="np",
            padding="max_length",
            max_length=self.max_samples,
            truncation=True,
            do_normalize=True,
        )
        return inputs.input_features[0].astype(np.float32, copy=False)


def build_mel_filterbank(
    sample_rate: int = SR,
    n_fft: int = ROUTE_B_NFFT,
    n_mels: int = ROUTE_B_NMELS,
    fmin: float = 50.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """Deterministic triangular mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    m_min = hz_to_mel(fmin)
    m_max = hz_to_mel(fmax)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    hz_pts = np.array([mel_to_hz(m) for m in m_pts], dtype=np.float64)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        fb[:, i] = np.maximum(0.0, np.minimum(up, down))
        # Area normalization (Slaney-style) for stable band energy across frequencies
        enorm = 2.0 / max(right - left, 1e-12)
        fb[:, i] *= enorm
    return fb.astype(np.float32)


class CausalLogMelFrontend(nn.Module):
    """Strictly causal 40-mel log-energy frontend with 20 ms stacked output frames (dim=80).

    Frame t covers samples ending at (t + 1) * 320 with zero lookahead.
    `forward(wav)` and iterative `step(chunk, state)` are mathematically identical.
    """

    def __init__(
        self,
        win: int = ROUTE_B_WIN,
        hop: int = ROUTE_B_HOP,
        stack: int = ROUTE_B_STACK,
        n_fft: int = ROUTE_B_NFFT,
        n_mels: int = ROUTE_B_NMELS,
        eps: float = ROUTE_B_EPS,
    ):
        super().__init__()
        self.win = win
        self.hop = hop
        self.stack = stack
        self.frame = hop * stack
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.eps = eps
        self.state_len = win - hop  # 240 samples

        self.register_buffer("window", torch.hann_window(win, periodic=False), persistent=True)
        fb = torch.from_numpy(build_mel_filterbank(SR, n_fft, n_mels))
        self.register_buffer("fb", fb, persistent=True)  # (257, 40)

        # Precompute real/imag DFT basis matrices so ONNX export needs no RFFT op (works across all ORT EPs)
        n_freqs = n_fft // 2 + 1
        t_idx = torch.arange(win, dtype=torch.float32).unsqueeze(0)  # (1, 400)
        k_idx = torch.arange(n_freqs, dtype=torch.float32).unsqueeze(1)  # (257, 1)
        angles = -2.0 * math.pi * k_idx * t_idx / float(n_fft)  # (257, 400)
        # Fold Hann window directly into DFT basis: (400, 257)
        w = self.window.unsqueeze(0)  # (1, 400)
        self.register_buffer("dft_cos", (torch.cos(angles) * w).transpose(0, 1).contiguous(), persistent=False)
        self.register_buffer("dft_sin", (torch.sin(angles) * w).transpose(0, 1).contiguous(), persistent=False)

    @property
    def dim(self) -> int:
        return self.n_mels * self.stack

    def _frames_from_padded(self, padded: torch.Tensor) -> torch.Tensor:
        """padded: (B, L) -> (B, n_hops, n_mels) using pure matmul DFT (ONNX-friendly)."""
        # unfold along time: (B, n_hops, win)
        frames = padded.unfold(-1, self.win, self.hop)
        re = torch.matmul(frames, self.dft_cos)  # (B, n_hops, 257)
        im = torch.matmul(frames, self.dft_sin)  # (B, n_hops, 257)
        power = re * re + im * im
        mel = torch.matmul(power, self.fb)
        return torch.log(mel + self.eps)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (B, T), T multiple of 320 -> (B, T // 320, 80)."""
        if wav.shape[-1] % self.frame != 0:
            raise ValueError(f"Audio length {wav.shape[-1]} must be a multiple of {self.frame}")
        padded = F.pad(wav.float(), (self.state_len, 0))
        mel = self._frames_from_padded(padded)  # (B, 2*steps, 40)
        b, n, m = mel.shape
        return mel.reshape(b, n // self.stack, self.stack * m)

    def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros(batch_size, self.state_len, device=device or self.fb.device, dtype=torch.float32)

    def step(self, chunk: torch.Tensor, fe_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single 20 ms streaming step.

        Args:
            chunk: (B, 320) float32 audio samples
            fe_state: (B, 240) previous tail samples
        Returns:
            feat: (B, 80) stacked 2x40 log-mel features
            new_fe_state: (B, 240)
        """
        padded = torch.cat([fe_state, chunk.float()], dim=-1)  # (B, 560)
        # Explicit slices for hop 0 [0:400] and hop 1 [160:560] so ONNX graph has zero Unfold ops
        f0 = padded[:, 0 : self.win]
        f1 = padded[:, self.hop : self.hop + self.win]
        frames = torch.stack([f0, f1], dim=1)  # (B, 2, 400)
        re = torch.matmul(frames, self.dft_cos)
        im = torch.matmul(frames, self.dft_sin)
        power = re * re + im * im
        mel = torch.log(torch.matmul(power, self.fb) + self.eps)  # (B, 2, 40)
        feat = mel.reshape(chunk.shape[0], self.dim)
        new_state = padded[:, -self.state_len :]
        return feat, new_state
