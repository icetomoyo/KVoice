"""Single-source variable-length Whisper 80-Mel frontend (NumPy + PyTorch) and SpecAugment.

Shares the exact Slaney 80-mel filterbank (`whisper_mel_filters.bin`, shape [201, 80] float32),
n_fft=400, hop=160 (10 ms frame rate), periodic Hann window, and reflect padding with KVoice Turn
Detection and `@kvoice/runtime`, WITHOUT forcing 30-second zero-padding for short utterances.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

SR = 16000
N_FFT = 400
N_BINS = N_FFT // 2 + 1  # 201
HOP_LENGTH = 160         # 10 ms @ 16 kHz
N_MELS = 80
MAX_AUDIO_SECONDS = 30
MAX_AUDIO_SAMPLES = SR * MAX_AUDIO_SECONDS

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MEL_FILTERS_BIN = (
    REPO_ROOT
    / "experiments"
    / "turn-detection"
    / "models"
    / "release"
    / "kvoice-turn-hybrid-v2-clean"
    / "whisper_mel_filters.bin"
)


def compute_slaney_mel_filters_201x80(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Fallback exact Slaney 80-mel filterbank matching Whisper/librosa when .bin is not present."""
    f_min = 0.0
    f_max = sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: float) -> float:
        if f >= min_log_hz:
            return min_log_mel + math.log(f / min_log_hz) / logstep
        return f / f_sp

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        out = m * f_sp
        mask = m >= min_log_mel
        out[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
        return out

    mels = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)

    weights = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float64)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[None, :] - fft_freqs[:, None]  # (201, 82)
    for m in range(n_mels):
        lower = -ramps[:, m] / fdiff[m]
        upper = ramps[:, m + 2] / fdiff[m + 1]
        weights[:, m] = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / (hz_pts[m + 2] - hz_pts[m])
        weights[:, m] *= enorm
    return weights.astype(np.float32)


def load_mel_filters(mel_filters_path: str | Path | None = None) -> np.ndarray:
    """Load [201, 80] float32 Slaney mel filterbank from binary file (or compute exact fallback)."""
    p = Path(mel_filters_path) if mel_filters_path is not None else DEFAULT_MEL_FILTERS_BIN
    if p.is_file():
        arr = np.fromfile(str(p), dtype=np.float32)
        if arr.size != N_BINS * N_MELS:
            raise ValueError(f"Expected {N_BINS * N_MELS} float32 values in {p}, got {arr.size}")
        return arr.reshape(N_BINS, N_MELS)
    return compute_slaney_mel_filters_201x80()


def save_mel_filters(path: str | Path, filters_201x80: np.ndarray) -> None:
    arr = np.asarray(filters_201x80, dtype="<f4")
    if arr.shape != (N_BINS, N_MELS):
        raise ValueError(f"Expected shape {(N_BINS, N_MELS)}, got {arr.shape}")
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(str(out_p))


class VariableLengthWhisperMel:
    """Pure-NumPy variable-length Whisper 80-Mel extractor for zero-PyTorch ONNX inference.

    - Preserves Whisper exact STFT + Slaney 80-Mel + log10 + dynamic-range clamp [max - 8.0] + (v+4)/4.
    - Does NOT pad short clips to 30 seconds; returns `(80, T)` where `T = max(1, len(x) // 160)`.
    - Optionally enforces `pad_to_multiple` (e.g. 4) for clean 4x conv subsampling alignment.
    """

    def __init__(
        self,
        mel_filters_path: str | Path | None = None,
        pad_to_multiple: int = 4,
    ):
        self.mel_filters = load_mel_filters(mel_filters_path).astype(np.float64)
        self.pad_to_multiple = int(pad_to_multiple)
        self.window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT, dtype=np.float64) / N_FFT))

    def __call__(self, audio_16k: np.ndarray) -> np.ndarray:
        x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if x.size == 0:
            x = np.zeros(N_FFT, dtype=np.float32)
        elif x.size > MAX_AUDIO_SAMPLES:
            x = x[:MAX_AUDIO_SAMPLES]

        # Ensure enough samples for reflect padding (pad = 200)
        if x.size < N_FFT:
            x = np.pad(x, (0, N_FFT - x.size), mode="constant")

        n_frames = max(1, x.size // HOP_LENGTH)
        if self.pad_to_multiple > 1 and (n_frames % self.pad_to_multiple) != 0:
            target_frames = ((n_frames + self.pad_to_multiple - 1) // self.pad_to_multiple) * self.pad_to_multiple
            target_samples = target_frames * HOP_LENGTH
            if x.size < target_samples:
                x = np.pad(x, (0, target_samples - x.size), mode="constant")
            n_frames = target_frames

        x64 = x.astype(np.float64)
        pad = N_FFT // 2  # 200
        x_pad = np.pad(x64, (pad, pad), mode="reflect")
        # Vectorized frame extraction: (n_frames, 400)
        starts = np.arange(n_frames, dtype=np.int64) * HOP_LENGTH
        idx = starts[:, None] + np.arange(N_FFT, dtype=np.int64)[None, :]
        frames = x_pad[idx] * self.window[None, :]
        spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
        power = spec.real * spec.real + spec.imag * spec.imag  # (T, 201)
        mel = power @ self.mel_filters  # (T, 80)
        log_mel = np.log10(np.maximum(mel, 1e-10)).T  # (80, T)
        log_mel = np.maximum(log_mel, log_mel.max() - 8.0)
        return ((log_mel + 4.0) / 4.0).astype(np.float32)


def apply_spec_augment(
    mel: np.ndarray,
    rng: np.random.Generator,
    freq_mask_param: int = 12,
    num_freq_masks: int = 2,
    time_mask_param: int = 25,
    num_time_masks: int = 2,
    max_time_mask_ratio: float = 0.15,
) -> np.ndarray:
    """In-memory SpecAugment on `(80, T)` log-mel spectrogram."""
    out = mel.copy()
    n_mels, n_frames = out.shape
    fill_val = float(out.min())

    for _ in range(num_freq_masks):
        f = int(rng.integers(0, min(freq_mask_param, n_mels) + 1))
        if f > 0:
            f0 = int(rng.integers(0, n_mels - f + 1))
            out[f0 : f0 + f, :] = fill_val

    max_t = min(time_mask_param, int(n_frames * max_time_mask_ratio))
    if max_t > 0:
        for _ in range(num_time_masks):
            t = int(rng.integers(0, max_t + 1))
            if t > 0:
                t0 = int(rng.integers(0, n_frames - t + 1))
                out[:, t0 : t0 + t] = fill_val
    return out
