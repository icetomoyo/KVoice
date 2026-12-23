"""Compliant ASR dataset loader, dynamic padding collate, and online noise/SpecAugment."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from .features import SR, VariableLengthWhisperMel, apply_spec_augment
from .tokenizer import BilingualCtcTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import compliance_gate  # noqa: E402


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    return [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def assert_train_manifest_compliant(
    records: list[dict[str, Any]],
    *,
    require_snapshots: bool = False,
    max_synthetic_ratio: float = 0.25,
) -> compliance_gate.GateResult:
    """Hard DATA_POLICY compliance gate executed before any ASR training starts."""
    registry = compliance_gate.load_registry()
    res = compliance_gate.validate_records(
        records,
        registry,
        require_snapshots=require_snapshots,
        max_synthetic_ratio=max_synthetic_ratio,
        allow_eval_split=False,
    )
    if not res.ok:
        raise RuntimeError(
            "DATA_POLICY compliance gate FAILED:\n  - " + "\n  - ".join(res.errors)
        )
    return res


def read_audio_16k_mono(audio_path: str | Path) -> np.ndarray:
    wav, sr = sf.read(str(audio_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SR:
        # Linear/polyphase resample via scipy to keep zero torchaudio backend surprises on Windows
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
    return np.clip(wav, -1.0, 1.0)


class AsrManifestDataset(Dataset):
    """Manifest-backed ASR dataset with optional online MUSAN noise mixing and SpecAugment."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: BilingualCtcTokenizer,
        *,
        data_root: Path | None = None,
        mel_filters_path: str | Path | None = None,
        augment: bool = False,
        noise_paths: list[Path] | None = None,
        noise_prob: float = 0.35,
        snr_db_range: tuple[float, float] = (8.0, 22.0),
        max_duration_sec: float = 15.0,
        seed: int = 42,
    ):
        self.records = [
            r for r in records if float(r.get("duration_sec", 0.0)) <= max_duration_sec
        ]
        self.tokenizer = tokenizer
        self.data_root = data_root
        self.mel_extractor = VariableLengthWhisperMel(mel_filters_path, pad_to_multiple=4)
        self.augment = augment
        self.noise_paths = list(noise_paths or [])
        self.noise_prob = noise_prob
        self.snr_db_range = snr_db_range
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_audio_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() or self.data_root is None:
            return p
        return self.data_root / p

    def _mix_noise(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.noise_paths or rng.random() > self.noise_prob:
            return wav
        n_path = self.noise_paths[int(rng.integers(0, len(self.noise_paths)))]
        try:
            noise = read_audio_16k_mono(n_path)
        except Exception:
            return wav
        if noise.size == 0:
            return wav
        if noise.size < wav.size:
            reps = (wav.size // noise.size) + 1
            noise = np.tile(noise, reps)
        start = int(rng.integers(0, max(1, noise.size - wav.size + 1)))
        seg = noise[start : start + wav.size]
        sig_pow = float(np.mean(wav * wav)) + 1e-9
        noise_pow = float(np.mean(seg * seg)) + 1e-9
        snr_db = float(rng.uniform(*self.snr_db_range))
        scale = np.sqrt(sig_pow / (noise_pow * (10.0 ** (snr_db / 10.0))))
        return np.clip(wav + seg * scale, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        rng = np.random.default_rng(self.seed + idx)
        wav = read_audio_16k_mono(self._resolve_audio_path(rec["audio_path"]))

        if self.augment:
            # Mild random gain perturbation (-4 dB .. +4 dB)
            gain = 10.0 ** (float(rng.uniform(-4.0, 4.0)) / 20.0)
            wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
            wav = self._mix_noise(wav, rng)

        mel = self.mel_extractor(wav)  # (80, T)
        if self.augment:
            mel = apply_spec_augment(mel, rng)

        token_ids = self.tokenizer.encode(rec.get("text", ""))
        return {
            "id": rec["id"],
            "mel": torch.from_numpy(mel),  # (80, T)
            "mel_len": mel.shape[1],
            "tokens": torch.tensor(token_ids, dtype=torch.long),
            "token_len": len(token_ids),
            "text": rec.get("text", ""),
            "category": rec.get("category", rec.get("source_id", "unknown")),
            "duration_sec": float(len(wav) / SR),
        }


def collate_asr_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Dynamic padding collate for variable-length `(B, 80, T_max)` mel batches."""
    bsz = len(batch)
    max_t = max(item["mel_len"] for item in batch)
    # Keep max_t divisible by 4 for 4x subsampling consistency
    if max_t % 4 != 0:
        max_t = ((max_t + 3) // 4) * 4

    mels = torch.zeros((bsz, 80, max_t), dtype=torch.float32)
    mel_lens = torch.zeros((bsz,), dtype=torch.long)
    flat_tokens: list[torch.Tensor] = []
    token_lens = torch.zeros((bsz,), dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["mel_len"]
        mels[i, :, :t] = item["mel"]
        mel_lens[i] = t
        flat_tokens.append(item["tokens"])
        token_lens[i] = item["token_len"]

    return {
        "ids": [item["id"] for item in batch],
        "mels": mels,
        "mel_lens": mel_lens,
        "targets": torch.cat(flat_tokens, dim=0) if flat_tokens else torch.zeros((0,), dtype=torch.long),
        "target_lens": token_lens,
        "texts": [item["text"] for item in batch],
        "categories": [item["category"] for item in batch],
        "durations": [item["duration_sec"] for item in batch],
    }
