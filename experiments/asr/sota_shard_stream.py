#!/usr/bin/env python3
"""Cross-dataset interleaved balanced streaming reader for `/sota_shards/` (2,259h Zero-SA/Zero-NC lake).

Fixes the single-shard drift bug of naive WebDataset streaming:
  - Instead of exhausting 2,000 clips of ONE dataset per worker for 100+ consecutive steps,
    each worker maintains lightweight compressed-byte queues across all datasets and draws
    every single clip according to stratified weights (`core 28%`, `imda_p4 18%`, `cv22_zh 15%`,
    `cv22_en 12%`, `peoples_speech_clean 10%`, `imda_p3 7%`, `aishell3 7%`, `thchs30 3%`).
  - Stores raw compressed `.mp3`/`.flac` bytes in memory (~25 MB per active shard) and decodes
    on demand, keeping worker RAM tiny (~250 MB) and local SSD near 0 GB.
  - Provides unified clean bilingual text normalization (`normalize_clean_text`) that eliminates
    cross-corpus punctuation/casing conflicts and the Stateless RNN-T `。 -> <blk>` swallow trap.
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import shutil
import tarfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import IterableDataset

SR = 16000

DEFAULT_DATASET_WEIGHTS: dict[str, float] = {
    "core": 0.28,                 # Clean AISHELL-1 + LibriSpeech + AMI + FLEURS
    "imda_p4": 0.18,              # Real EN+ZH code-switching (upsampled ~4x vs naive!)
    "cv22_zh": 0.15,              # Diverse Mandarin
    "cv22_en": 0.12,              # Diverse English
    "peoples_speech_clean": 0.10, # Conversational English (CC-BY-4.0 clean/)
    "imda_p3": 0.07,              # Conversational Singapore English
    "aishell3": 0.07,             # Clean studio Mandarin
    "thchs30": 0.03,              # Clean Mandarin
}

_CLEAN_KEEP_RE = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbfa-z0-9'\- ]+")
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf])\s+(?=[\u4e00-\u9fff\u3400-\u4dbf])")


def normalize_clean_text(text: str) -> str:
    """Unified clean bilingual text: lowercase EN + single-char Simplified ZH, zero punctuation."""
    s = str(text or "").lower().strip()
    if not s:
        return ""
    s = s.replace("’", "'").replace("‘", "'")
    s = _CLEAN_KEEP_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _CJK_SPACE_RE.sub("", s)
    return s


def decode_audio_to_16k(data: bytes) -> np.ndarray | None:
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size == 0 or not np.isfinite(wav).all():
        return None
    if sr != SR:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), SR)
        wav = resample_poly(wav, SR // g, int(sr) // g).astype(np.float32)
    return wav


def iter_shard_raw_clips(tar_p: Path) -> list[tuple[bytes, dict[str, Any]]]:
    """Read `(compressed_audio_bytes, meta)` pairs in streaming `r|` mode (low RAM, ~25 MB/shard)."""
    pending_audio: dict[str, bytes] = {}
    pending_meta: dict[str, dict[str, Any]] = {}
    audio_exts = (".flac", ".mp3", ".ogg", ".wav")
    out: list[tuple[bytes, dict[str, Any]]] = []
    try:
        with tarfile.open(tar_p, "r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                data = fobj.read()
                if m.name.endswith(".json"):
                    key = m.name[:-5]
                    meta = json.loads(data.decode("utf-8"))
                    if key in pending_audio:
                        out.append((pending_audio.pop(key), meta))
                    else:
                        pending_meta[key] = meta
                else:
                    for ext in audio_exts:
                        if m.name.endswith(ext):
                            key = m.name[: -len(ext)]
                            if key in pending_meta:
                                out.append((data, pending_meta.pop(key)))
                            else:
                                pending_audio[key] = data
                            break
    except Exception as e:
        print(f"  [warn] Corrupted shard {tar_p.name}: {e}", flush=True)
    return out


def discover_dataset_shards(shards_dir: Path) -> dict[str, list[Path]]:
    """Group `shard_*.tar` files by top-level dataset folder under `shards_dir`."""
    grouped: dict[str, list[Path]] = {}
    for p in sorted(shards_dir.rglob("shard_*.tar")):
        ds_name = p.parent.name if p.parent != shards_dir else "default"
        grouped.setdefault(ds_name, []).append(p)
    return grouped


class BalancedShardClipIterator:
    """Infinite/bounded cross-dataset weighted interleaved clip generator for one DataLoader worker."""

    def __init__(
        self,
        grouped_shards: dict[str, list[Path]],
        *,
        local_cache_dir: Path,
        weights: dict[str, float] | None = None,
        seed: int = 42,
        wid: int = 0,
        n_workers: int = 1,
        concat_cs_prob: float = 0.12,
        max_dur_sec: float = 16.0,
        clean_text: bool = True,
        volume_jitter: bool = True,
    ) -> None:
        self.local_cache_dir = local_cache_dir
        self.wid = wid
        self.rng = random.Random(seed + wid * 1009)
        self.concat_cs_prob = concat_cs_prob
        self.max_dur_sec = max_dur_sec
        self.clean_text = clean_text
        self.volume_jitter = volume_jitter

        w_map = weights or DEFAULT_DATASET_WEIGHTS
        self.ds_names: list[str] = []
        self.ds_weights: list[float] = []
        self.ds_shards: dict[str, list[Path]] = {}
        self.ds_shard_cursor: dict[str, int] = {}
        self.ds_queues: dict[str, list[tuple[bytes, dict[str, Any]]]] = {}

        for name, paths in sorted(grouped_shards.items()):
            if not paths:
                continue
            # Partition shards across workers; if a dataset has fewer shards than workers, share & offset
            if len(paths) >= n_workers:
                my_paths = list(paths[wid::n_workers])
            else:
                my_paths = list(paths)
            self.rng.shuffle(my_paths)
            self.ds_names.append(name)
            self.ds_weights.append(float(w_map.get(name, 0.05)))
            self.ds_shards[name] = my_paths
            self.ds_shard_cursor[name] = 0
            self.ds_queues[name] = []

        if not self.ds_names:
            raise RuntimeError("No shard_*.tar datasets discovered!")

        self.zh_buf: list[tuple[np.ndarray, str]] = []
        self.en_buf: list[tuple[np.ndarray, str]] = []

    def _refill_dataset(self, ds_name: str) -> None:
        paths = self.ds_shards[ds_name]
        cur = self.ds_shard_cursor[ds_name]
        if cur >= len(paths):
            self.rng.shuffle(paths)
            cur = 0
        shard_p = paths[cur]
        self.ds_shard_cursor[ds_name] = cur + 1

        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        local_p = self.local_cache_dir / f"w{self.wid}_{ds_name}_{shard_p.name}"
        try:
            tmp_p = local_p.with_suffix(".tmp")
            shutil.copy2(shard_p, tmp_p)
            tmp_p.replace(local_p)
            clips = iter_shard_raw_clips(local_p)
        finally:
            local_p.unlink(missing_ok=True)
        self.rng.shuffle(clips)
        self.ds_queues[ds_name] = clips

    def __iter__(self) -> Iterator[tuple[np.ndarray, str, str, str]]:
        """Yields `(wav_16k, text, lang, ds_name)` indefinitely with exact cross-dataset balance."""
        while True:
            ds_name = self.rng.choices(self.ds_names, weights=self.ds_weights, k=1)[0]
            q = self.ds_queues[ds_name]
            if not q:
                self._refill_dataset(ds_name)
                q = self.ds_queues[ds_name]
                if not q:
                    continue
            raw_bytes, meta = q.pop()
            wav = decode_audio_to_16k(raw_bytes)
            if wav is None:
                continue
            dur = float(wav.size) / float(SR)
            if dur < 0.7 or dur > self.max_dur_sec:
                continue
            raw_text = str(meta.get("text", "")).strip()
            text = normalize_clean_text(raw_text) if self.clean_text else raw_text
            if not text:
                continue
            lang = str(meta.get("lang", "zh"))

            # Rolling short-clip buffers for zero-I/O ZH<->EN Concat-CS synthesis
            if lang == "zh" and dur <= 6.5:
                if len(self.zh_buf) < 64:
                    self.zh_buf.append((wav, text))
                elif self.rng.random() < 0.15:
                    self.zh_buf[self.rng.randrange(len(self.zh_buf))] = (wav, text)
            elif lang == "en" and dur <= 6.5:
                if len(self.en_buf) < 64:
                    self.en_buf.append((wav, text))
                elif self.rng.random() < 0.15:
                    self.en_buf[self.rng.randrange(len(self.en_buf))] = (wav, text)

            if self.concat_cs_prob > 0 and dur <= 7.0 and self.rng.random() < self.concat_cs_prob:
                partner_pool = self.en_buf if lang == "zh" else (self.zh_buf if lang == "en" else None)
                if partner_pool:
                    p_wav, p_txt = self.rng.choice(partner_pool)
                    if (wav.size + p_wav.size) / float(SR) <= self.max_dur_sec:
                        pause = np.zeros(int(SR * self.rng.uniform(0.08, 0.22)), dtype=np.float32)
                        if self.rng.random() < 0.5:
                            wav = np.concatenate([wav, pause, p_wav])
                            text = f"{text} {p_txt}"
                        else:
                            wav = np.concatenate([p_wav, pause, wav])
                            text = f"{p_txt} {text}"
                        lang = "cs"

            if self.volume_jitter:
                gain = 10.0 ** (self.rng.uniform(-6.0, 4.0) / 20.0)
                wav = np.clip(wav * gain, -1.0, 1.0)

            yield wav, text, lang, ds_name
