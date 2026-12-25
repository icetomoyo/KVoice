#!/usr/bin/env python3
"""Automated compliant public dataset & multi-environment eval builder for KVoice ASR.

Zero manual recording required. Supports:
1. Archiving verbatim upstream LICENSE snapshots into `docs/compliance/licenses/`
2. Downloading & normalizing public compliant training corpora (AISHELL-1 Apache-2.0,
   Google FLEURS CC-BY-4.0, LibriSpeech CC-BY-4.0, Common Voice CC0-1.0)
3. Building frozen multi-environment public eval suites:
   - `eval_fleurs_zh.jsonl` (Google FLEURS Mandarin, CC-BY-4.0)
   - `eval_fleurs_en.jsonl` (Google FLEURS English, CC-BY-4.0)
   - `eval_librispeech_other.jsonl` (LibriSpeech test-other noisy/accented English, CC-BY-4.0)
   - `eval_ascend_cs.jsonl` (CAiRE/ASCEND Mandarin-English code-switching, EVAL-ONLY!)
4. Enforcing `eval/kbot-nearfield-bench/compliance_gate.py --require-snapshots` on train.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
LICENSES_DIR = REPO_ROOT / "docs" / "compliance" / "licenses"
if str(ASR_DIR) not in sys.path:
    sys.path.insert(0, str(ASR_DIR))

from kvoice_asr.data import assert_train_manifest_compliant  # noqa: E402
from kvoice_asr.features import SR  # noqa: E402
from kvoice_asr.tokenizer import BilingualCtcTokenizer, normalize_transcript  # noqa: E402

# Official upstream LICENSE URLs for verbatim snapshot archival
LICENSE_SOURCES: dict[str, tuple[str, str]] = {
    "aishell1_slr33": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "AISHELL-1 (OpenSLR 33) - Apache License 2.0 (https://www.openslr.org/33/)",
    ),
    "aishell3_slr93": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "AISHELL-3 (OpenSLR 93) - Apache License 2.0 (https://www.openslr.org/93/)",
    ),
    "thchs30_slr18": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "THCHS-30 (OpenSLR 18) - Apache License 2.0 (https://www.openslr.org/18/)",
    ),
    "libriheavy": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "LibriHeavy - Apache License 2.0 (https://huggingface.co/datasets/pkufool/libriheavy)",
    ),
    "rirs_noises_slr28": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "RIRS_NOISES (OpenSLR 28) - Apache License 2.0 (https://www.openslr.org/28/)",
    ),
    "qwen3_asr": (
        "https://raw.githubusercontent.com/QwenLM/Qwen3-ASR/main/LICENSE",
        "Qwen3-ASR - Apache License 2.0 (https://github.com/QwenLM/Qwen3-ASR)",
    ),
    "fun_asr_nano": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "Fun-ASR-Nano-CTC - Apache License 2.0 (https://github.com/modelscope/FunASR)",
    ),
    "ami_ihm": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "AMI Meeting Corpus (IHM) - CC-BY-4.0 (https://groups.inf.ed.ac.uk/ami/corpus/)",
    ),
    "firered_asr2": (
        "https://raw.githubusercontent.com/FireRedTeam/FireRedASR/main/LICENSE",
        "FireRedASR / FireRedASR2 - Apache License 2.0 (https://github.com/FireRedTeam/FireRedASR)",
    ),
    "whisper_family": (
        "https://raw.githubusercontent.com/openai/whisper/main/LICENSE",
        "OpenAI Whisper - MIT License (https://github.com/openai/whisper)",
    ),
    "silero_vad_v5": (
        "https://raw.githubusercontent.com/snakers4/silero-vad/master/LICENSE",
        "Silero VAD v5 - MIT License (https://github.com/snakers4/silero-vad)",
    ),
    "librispeech_slr12": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "LibriSpeech (OpenSLR 12) - CC-BY-4.0 (https://www.openslr.org/12/)",
    ),
    "musan_slr17": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "MUSAN (OpenSLR 17) - CC-BY-4.0 (https://www.openslr.org/17/)",
    ),
    "google_fleurs": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "Google FLEURS - CC-BY-4.0 (https://huggingface.co/datasets/google/fleurs)",
    ),
    "google_speech_commands_v2": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "Google Speech Commands v0.02 - CC-BY-4.0 (https://huggingface.co/datasets/google/speech_commands)",
    ),
    "common_voice_zh": (
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt",
        "Mozilla Common Voice zh - CC0-1.0 (https://commonvoice.mozilla.org/)",
    ),
    "common_voice_en": (
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt",
        "Mozilla Common Voice en - CC0-1.0 (https://commonvoice.mozilla.org/)",
    ),
}


def archive_license_snapshots(source_ids: list[str] | None = None) -> list[Path]:
    """Fetch and archive verbatim upstream LICENSE texts into docs/compliance/licenses/."""
    LICENSES_DIR.mkdir(parents=True, exist_ok=True)
    targets = source_ids or list(LICENSE_SOURCES.keys())
    archived: list[Path] = []
    cache: dict[str, str] = {}
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for sid in targets:
        if sid not in LICENSE_SOURCES:
            print(f"[license] Skipping unknown snapshot target: {sid}")
            continue
        url, desc = LICENSE_SOURCES[sid]
        out_path = LICENSES_DIR / f"{sid}.LICENSE.txt"
        if out_path.is_file() and out_path.stat().st_size > 100:
            archived.append(out_path)
            continue
        if url not in cache:
            req = urllib.request.Request(url, headers={"User-Agent": "KVoice-Compliance-Archiver/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                cache[url] = resp.read().decode("utf-8", errors="replace")
        header = (
            f"# Source-ID: {sid}\n"
            f"# Description: {desc}\n"
            f"# License-URL: {url}\n"
            f"# Archived-UTC: {now}\n"
            f"{'=' * 72}\n\n"
        )
        out_path.write_text(header + cache[url], encoding="utf-8")
        print(f"[license] Archived {out_path.name} ({out_path.stat().st_size} bytes)")
        archived.append(out_path)
    return archived


def _resample_if_needed(arr: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.clip(x, -1.0, 1.0)


def _export_hf_split(
    dataset_name: str,
    config_name: str | None,
    hf_split: str,
    *,
    source_id: str,
    out_split: str,
    category: str,
    wav_dir: Path,
    text_field: str = "transcription",
    max_samples: int = 1000,
    min_sec: float = 0.4,
    max_sec: float = 15.0,
    streaming: bool = False,
) -> list[dict[str, Any]]:
    from datasets import Audio, load_dataset

    wav_dir.mkdir(parents=True, exist_ok=True)
    ds_kwargs: dict[str, Any] = {"split": hf_split, "streaming": streaming}
    ds = (
        load_dataset(dataset_name, config_name, **ds_kwargs)
        if config_name
        else load_dataset(dataset_name, **ds_kwargs)
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(records) >= max_samples:
            break
        raw_text = str(row.get(text_field) or row.get("text") or row.get("raw_transcription") or "").strip()
        norm_text = normalize_transcript(raw_text)
        if not norm_text:
            continue
        audio_obj = row["audio"]
        raw_bytes = audio_obj.get("bytes")
        if raw_bytes is not None:
            arr, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        elif audio_obj.get("path"):
            arr, orig_sr = sf.read(audio_obj["path"], dtype="float32")
        else:
            continue
        wav = _resample_if_needed(arr, int(orig_sr))
        dur = float(wav.size / SR)
        if dur < min_sec or dur > max_sec:
            continue

        rec_id = f"{category}_{idx:06d}"
        wav_path = wav_dir / f"{rec_id}.wav"
        if not wav_path.is_file():
            sf.write(str(wav_path), wav, SR, subtype="PCM_16")

        records.append(
            {
                "id": rec_id,
                "audio_path": str(wav_path.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                "text": norm_text,
                "raw_text": raw_text,
                "duration_sec": round(dur, 3),
                "source_id": source_id,
                "split": out_split,
                "category": category,
                "terms": [],
            }
        )
    print(f"[prepare] Exported {len(records)} clips for {source_id}/{hf_split} -> {wav_dir}")
    return records


def _hf_download_retry(repo: str, filename: str, *, repo_type: str = "dataset", retries: int = 4) -> Path:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return Path(hf_hub_download(repo, filename, repo_type=repo_type))
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                wait = min(30, 3 * attempt)
                print(f"[prepare] WARN: download {filename} failed (attempt {attempt}/{retries}: {exc}); retrying in {wait}s...", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"Failed to download {repo}/{filename} after {retries} attempts: {last_exc}") from last_exc


def _export_aishell1_speakers(
    wav_dir: Path,
    *,
    num_speakers: int = 15,
    max_samples: int = 6000,
    min_sec: float = 0.5,
    max_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Download resumable speaker tarballs from Apache-2.0 `AISHELL/AISHELL-1` on HuggingFace."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    repo = "AISHELL/AISHELL-1"
    transcript_p = _hf_download_retry(repo, "data_aishell/transcript/aishell_transcript_v0.8.txt")
    transcripts: dict[str, str] = {}
    for line in transcript_p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            transcripts[parts[0]] = parts[1].replace(" ", "")

    all_files = HfApi().list_repo_files(repo, repo_type="dataset")
    tar_files = sorted(f for f in all_files if f.startswith("data_aishell/wav/S") and f.endswith(".tar.gz"))
    selected_tars = tar_files[:num_speakers]

    records: list[dict[str, Any]] = []
    for spk_idx, tar_rel in enumerate(selected_tars, start=1):
        if len(records) >= max_samples:
            break
        local_tar = _hf_download_retry(repo, tar_rel)
        with tarfile.open(local_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if len(records) >= max_samples:
                    break
                if not member.isfile() or not member.name.lower().endswith(".wav"):
                    continue
                utt_id = Path(member.name).stem
                raw_text = transcripts.get(utt_id, "").strip()
                norm_text = normalize_transcript(raw_text)
                if not norm_text:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                wav_bytes = fobj.read()
                arr, orig_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
                wav = _resample_if_needed(arr, int(orig_sr))
                dur = float(wav.size / SR)
                if dur < min_sec or dur > max_sec:
                    continue

                rec_id = f"zh_aishell1_{utt_id}"
                wav_path = wav_dir / f"{rec_id}.wav"
                if not wav_path.is_file():
                    sf.write(str(wav_path), wav, SR, subtype="PCM_16")
                records.append(
                    {
                        "id": rec_id,
                        "audio_path": str(wav_path.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                        "text": norm_text,
                        "raw_text": raw_text,
                        "duration_sec": round(dur, 3),
                        "source_id": "aishell1_slr33",
                        "split": "train",
                        "category": "zh_aishell1",
                        "terms": [],
                    }
                )
        if spk_idx == 1 or spk_idx % 5 == 0 or spk_idx == len(selected_tars):
            print(f"[prepare] AISHELL-1 progress: {spk_idx}/{len(selected_tars)} speakers ({len(records)} clips)", flush=True)
    print(f"[prepare] Exported {len(records)} clips from AISHELL-1 ({len(selected_tars)} speakers) -> {wav_dir}", flush=True)
    return records


def _download_url_with_retry(url: str, dest: Path, *, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[prepare] Downloading {url} -> {dest.name} (attempt {attempt}/{retries})...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "KVoice-Data-Prep/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fout:
                shutil.copyfileobj(resp, fout, length=1024 * 1024)
            return dest
        except Exception as exc:
            last_exc = exc
            if dest.is_file():
                dest.unlink()
            if attempt < retries:
                time.sleep(min(30, 5 * attempt))
    raise RuntimeError(f"Failed downloading {url}: {last_exc}") from last_exc


def _write_audio_compact(path: Path, wav: np.ndarray, use_flac: bool = True) -> Path:
    if use_flac:
        out_p = path.with_suffix(".flac")
        if not out_p.is_file():
            sf.write(str(out_p), wav, SR, format="FLAC", subtype="PCM_16")
        return out_p
    out_p = path.with_suffix(".wav")
    if not out_p.is_file():
        sf.write(str(out_p), wav, SR, subtype="PCM_16")
    return out_p


def _export_aishell1_full_tgz(
    wav_dir: Path,
    tmp_dir: Path,
    *,
    use_flac: bool = True,
    min_sec: float = 0.5,
    max_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Download & stream-extract full Apache-2.0 AISHELL-1 train split (~150h, 120k clips)."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    try:
        tgz_path = _hf_download_retry("JazerJu/aishell1-full-slr33", "data_aishell.tgz")
        cleanup_tgz = True
    except Exception:
        tgz_path = _download_url_with_retry(
            "https://us.openslr.org/resources/33/data_aishell.tgz", tmp_dir / "data_aishell.tgz"
        )
        cleanup_tgz = True

    records: list[dict[str, Any]] = []
    transcripts: dict[str, str] = {}
    with tarfile.open(tgz_path, "r:gz") as outer:
        # First pass: locate transcript file
        for m in outer.getmembers():
            if m.isfile() and m.name.endswith("aishell_transcript_v0.8.txt"):
                fobj = outer.extractfile(m)
                if fobj is not None:
                    for line in fobj.read().decode("utf-8", errors="ignore").splitlines():
                        parts = line.strip().split(maxsplit=1)
                        if len(parts) == 2:
                            transcripts[parts[0]] = parts[1].replace(" ", "")
                break
        print(f"[prepare] AISHELL-1 full loaded {len(transcripts)} transcripts", flush=True)

        # Second pass: extract ONLY train speaker tarballs (S0002..S0723, never dev/test!)
        train_tars = [
            m for m in outer.getmembers()
            if m.isfile() and "/wav/S" in m.name and m.name.endswith(".tar.gz")
        ]
        # AISHELL-1 official train split has speakers S0002..S0723 (dev=S0724..S0763, test=S0764..S0916)
        train_tars = [m for m in train_tars if Path(m.name).name[:5] <= "S0723"]
        for idx_spk, m in enumerate(train_tars, start=1):
            fobj = outer.extractfile(m)
            if fobj is None:
                continue
            inner_bytes = fobj.read()
            with tarfile.open(fileobj=io.BytesIO(inner_bytes), mode="r:gz") as inner:
                for wm in inner.getmembers():
                    if not wm.isfile() or not wm.name.lower().endswith(".wav"):
                        continue
                    # Enforce official train/ subfolder if present inside inner tar
                    if "/dev/" in wm.name or "/test/" in wm.name:
                        continue
                    utt_id = Path(wm.name).stem
                    raw_text = transcripts.get(utt_id, "").strip()
                    norm_text = normalize_transcript(raw_text)
                    if not norm_text:
                        continue
                    wf = inner.extractfile(wm)
                    if wf is None:
                        continue
                    try:
                        arr, orig_sr = sf.read(io.BytesIO(wf.read()), dtype="float32")
                    except Exception:
                        continue
                    wav = _resample_if_needed(arr, int(orig_sr))
                    dur = float(wav.size / SR)
                    if dur < min_sec or dur > max_sec:
                        continue
                    rec_id = f"zh_aishell1_{utt_id}"
                    out_p = _write_audio_compact(wav_dir / rec_id, wav, use_flac=use_flac)
                    records.append(
                        {
                            "id": rec_id,
                            "audio_path": str(out_p.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                            "text": norm_text,
                            "raw_text": raw_text,
                            "duration_sec": round(dur, 3),
                            "source_id": "aishell1_slr33",
                            "split": "train",
                            "category": "zh_aishell1",
                            "terms": [],
                        }
                    )
            if idx_spk == 1 or idx_spk % 40 == 0 or idx_spk == len(train_tars):
                hrs = sum(r["duration_sec"] for r in records) / 3600.0
                print(f"[prepare] AISHELL-1 full: {idx_spk}/{len(train_tars)} speakers ({len(records)} clips, {hrs:.1f}h)", flush=True)

    if cleanup_tgz and tgz_path.is_file():
        try:
            tgz_path.unlink()
        except OSError:
            pass
    return records


def _export_aishell3_tgz(
    wav_dir: Path,
    tmp_dir: Path,
    *,
    use_flac: bool = True,
    min_sec: float = 0.5,
    max_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Download & stream-extract Apache-2.0 AISHELL-3 train split (~65h, 63k clips)."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    tgz_target = tmp_dir / "data_aishell3.tgz"
    mirrors = [
        "https://openslr.elda.org/resources/93/data_aishell3.tgz",
        "https://openslr.magicdatatech.com/resources/93/data_aishell3.tgz",
    ]
    tgz_path: Path | None = None
    last_exc: Exception | None = None
    for url in mirrors:
        try:
            tgz_path = _download_url_with_retry(url, tgz_target, retries=2)
            break
        except Exception as exc:
            last_exc = exc
            print(f"[prepare] AISHELL-3 mirror failed ({url}): {exc}", flush=True)
    if tgz_path is None:
        raise RuntimeError(f"All AISHELL-3 mirrors failed: {last_exc}")
    records: list[dict[str, Any]] = []
    transcripts: dict[str, str] = {}
    with tarfile.open(tgz_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith("train/content.txt"):
                fobj = tf.extractfile(m)
                if fobj is not None:
                    for line in fobj.read().decode("utf-8", errors="ignore").splitlines():
                        parts = line.strip().split("\t")
                        if len(parts) < 2:
                            continue
                        utt_id = Path(parts[0]).stem
                        # Format: "汉 han4 字 zi4 ..." -> keep even tokens (Chinese characters)
                        toks = parts[1].strip().split()
                        chars = "".join(toks[0::2])
                        transcripts[utt_id] = chars
                break
        print(f"[prepare] AISHELL-3 loaded {len(transcripts)} train transcripts", flush=True)

        for m in tf.getmembers():
            if not m.isfile() or "train/wav/" not in m.name or not m.name.lower().endswith(".wav"):
                continue
            utt_id = Path(m.name).stem
            raw_text = transcripts.get(utt_id, "").strip()
            norm_text = normalize_transcript(raw_text)
            if not norm_text:
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            try:
                arr, orig_sr = sf.read(io.BytesIO(fobj.read()), dtype="float32")
            except Exception:
                continue
            wav = _resample_if_needed(arr, int(orig_sr))
            dur = float(wav.size / SR)
            if dur < min_sec or dur > max_sec:
                continue
            rec_id = f"zh_aishell3_{utt_id}"
            out_p = _write_audio_compact(wav_dir / rec_id, wav, use_flac=use_flac)
            records.append(
                {
                    "id": rec_id,
                    "audio_path": str(out_p.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                    "text": norm_text,
                    "raw_text": raw_text,
                    "duration_sec": round(dur, 3),
                    "source_id": "aishell3_slr93",
                    "split": "train",
                    "category": "zh_aishell3",
                    "terms": [],
                }
            )
            if len(records) % 10000 == 0:
                hrs = sum(r["duration_sec"] for r in records) / 3600.0
                print(f"[prepare] AISHELL-3 progress: {len(records)} clips ({hrs:.1f}h)", flush=True)
    try:
        tgz_path.unlink()
    except OSError:
        pass
    print(f"[prepare] Exported {len(records)} clips from AISHELL-3 ({sum(r['duration_sec'] for r in records)/3600:.1f}h)", flush=True)
    return records


def _export_librispeech_parquet_shards(
    wav_dir: Path,
    *,
    num_shards: int = 2,
    split_substr: str = "train.100",
    max_samples: int = 4000,
    min_sec: float = 0.5,
    max_sec: float = 15.0,
    use_flac: bool = False,
    cleanup_cache: bool = False,
    id_prefix: str = "en_librispeech",
) -> list[dict[str, Any]]:
    """Download resumable parquet shards of `openslr/librispeech_asr` (CC-BY-4.0)."""
    import pyarrow.parquet as pq

    wav_dir.mkdir(parents=True, exist_ok=True)
    repo = "openslr/librispeech_asr"
    all_files = HfApi().list_repo_files(repo, repo_type="dataset")
    shards = sorted(f for f in all_files if split_substr in f and f.endswith(".parquet"))[:num_shards]

    records: list[dict[str, Any]] = []
    idx = 0
    for s_idx, rel in enumerate(shards, start=1):
        if len(records) >= max_samples:
            break
        local_pq = _hf_download_retry(repo, rel)
        table = pq.read_table(local_pq, columns=["audio", "text"])
        audios = table["audio"].to_pylist()
        texts = table["text"].to_pylist()
        for audio_obj, raw_text in zip(audios, texts):
            if len(records) >= max_samples:
                break
            idx += 1
            raw_text = str(raw_text or "").strip()
            norm_text = normalize_transcript(raw_text)
            if not norm_text or not isinstance(audio_obj, dict) or not audio_obj.get("bytes"):
                continue
            arr, orig_sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            wav = _resample_if_needed(arr, int(orig_sr))
            dur = float(wav.size / SR)
            if dur < min_sec or dur > max_sec:
                continue

            rec_id = f"{id_prefix}_{idx:06d}"
            out_p = _write_audio_compact(wav_dir / rec_id, wav, use_flac=use_flac)
            records.append(
                {
                    "id": rec_id,
                    "audio_path": str(out_p.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                    "text": norm_text,
                    "raw_text": raw_text.lower(),
                    "duration_sec": round(dur, 3),
                    "source_id": "librispeech_slr12",
                    "split": "train",
                    "category": "en_librispeech",
                    "terms": [],
                }
            )
        if cleanup_cache:
            try:
                real_p = local_pq.resolve()
                if real_p.is_file():
                    real_p.unlink()
            except OSError:
                pass
        if s_idx == 1 or s_idx % 8 == 0 or s_idx == len(shards):
            hrs = sum(r["duration_sec"] for r in records) / 3600.0
            print(f"[prepare] LibriSpeech ({split_substr}): {s_idx}/{len(shards)} shards ({len(records)} clips, {hrs:.1f}h)", flush=True)
    print(f"[prepare] Exported {len(records)} clips from LibriSpeech {split_substr} ({len(shards)} shards) -> {wav_dir}", flush=True)
    return records


def _export_ami_ihm_parquet_shards(
    wav_dir: Path,
    *,
    num_shards: int = 42,
    max_samples: int = 80000,
    min_sec: float = 0.8,
    max_sec: float = 15.0,
    use_flac: bool = True,
    cleanup_cache: bool = True,
) -> list[dict[str, Any]]:
    """Download resumable parquet shards of `edinburghcstr/ami` (IHM, CC-BY-4.0, real multi-accent conversational EN)."""
    import pyarrow.parquet as pq

    wav_dir.mkdir(parents=True, exist_ok=True)
    repo = "edinburghcstr/ami"
    all_files = HfApi().list_repo_files(repo, repo_type="dataset")
    shards = sorted(f for f in all_files if f.startswith("ihm/train-") and f.endswith(".parquet"))[:num_shards]

    records: list[dict[str, Any]] = []
    idx = 0
    for s_idx, rel in enumerate(shards, start=1):
        if len(records) >= max_samples:
            break
        local_pq = _hf_download_retry(repo, rel)
        table = pq.read_table(local_pq, columns=["audio", "text"])
        audios = table["audio"].to_pylist()
        texts = table["text"].to_pylist()
        for audio_obj, raw_text in zip(audios, texts):
            if len(records) >= max_samples:
                break
            idx += 1
            raw_text = str(raw_text or "").strip()
            norm_text = normalize_transcript(raw_text)
            if not norm_text or len(norm_text.split()) < 2 or not isinstance(audio_obj, dict) or not audio_obj.get("bytes"):
                continue
            try:
                arr, orig_sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            except Exception:
                continue
            wav = _resample_if_needed(arr, int(orig_sr))
            dur = float(wav.size / SR)
            if dur < min_sec or dur > max_sec:
                continue
            rec_id = f"en_ami_{idx:06d}"
            out_p = _write_audio_compact(wav_dir / rec_id, wav, use_flac=use_flac)
            records.append(
                {
                    "id": rec_id,
                    "audio_path": str(out_p.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                    "text": norm_text,
                    "raw_text": raw_text.lower(),
                    "duration_sec": round(dur, 3),
                    "source_id": "ami_ihm",
                    "split": "train",
                    "category": "en_ami_conv",
                    "terms": [],
                }
            )
        if cleanup_cache:
            try:
                real_p = local_pq.resolve()
                if real_p.is_file():
                    real_p.unlink()
            except OSError:
                pass
        if s_idx == 1 or s_idx % 10 == 0 or s_idx == len(shards):
            hrs = sum(r["duration_sec"] for r in records) / 3600.0
            print(f"[prepare] AMI IHM (conv EN): {s_idx}/{len(shards)} shards ({len(records)} clips, {hrs:.1f}h)", flush=True)
    print(f"[prepare] Exported {len(records)} clips from AMI IHM ({len(shards)} shards) -> {wav_dir}", flush=True)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare compliant public ASR train & eval manifests")
    parser.add_argument(
        "--preset",
        choices=["licenses_only", "eval_only", "poc_fast", "nano_stage1", "nano_scale_700h", "lite_sota", "poc_medium"],
        default="poc_fast",
        help="Dataset size preset (all Zero-SA / Zero-NC public multi-environment corpora)",
    )
    parser.add_argument("--ami-shards", type=int, default=42, help="AMI IHM conversational EN shards (42=full ~77h)")
    parser.add_argument("--skip-aishell3", action="store_true", help="Skip AISHELL-3 in nano_scale_700h")
    parser.add_argument("--ls360-shards", type=int, default=24, help="LibriSpeech train.360 shards (48=full 360h)")
    parser.add_argument("--ls500-shards", type=int, default=24, help="LibriSpeech train.500 noisy shards (64=full 500h)")
    parser.add_argument(
        "--aishell1-speakers",
        type=int,
        default=15,
        help="Number of AISHELL-1 Apache-2.0 speaker tarballs to include in nano_stage1",
    )
    parser.add_argument(
        "--eval-per-split",
        type=int,
        default=150,
        help="Max samples per eval split when using --preset eval_only",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output data directory (defaults to experiments/asr/data/<preset>)",
    )
    parser.add_argument(
        "--archive-licenses",
        action="store_true",
        help="Download and archive verbatim upstream LICENSE snapshots into docs/compliance/licenses/",
    )
    parser.add_argument(
        "--skip-ascend-eval",
        action="store_true",
        help="Skip CAiRE/ASCEND zero-shot code-switching eval split",
    )
    args = parser.parse_args(argv)

    if args.archive_licenses or args.preset == "licenses_only":
        archive_license_snapshots()
        if args.preset == "licenses_only":
            return 0

    out_dir = args.out_dir or (ASR_DIR / "data" / ("eval_frozen" if args.preset == "eval_only" else args.preset))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records: list[dict[str, Any]] = []
    if args.preset == "eval_only":
        n_eval = args.eval_per_split
    elif args.preset == "lite_sota":
        tmp_dir = out_dir / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        # 1. Mandarin real speech (~225h, Apache-2.0 + CC-BY-4.0): AISHELL-1 + AISHELL-3 + FLEURS zh
        train_records.extend(_export_aishell1_full_tgz(out_dir / "wavs" / "zh_aishell1", tmp_dir, use_flac=True))
        if not args.skip_aishell3:
            try:
                train_records.extend(_export_aishell3_tgz(out_dir / "wavs" / "zh_aishell3", tmp_dir, use_flac=True))
            except Exception as exc:
                print(f"[prepare] WARN: AISHELL-3 download failed ({exc}); continuing without AISHELL-3", flush=True)
        train_records.extend(
            _export_hf_split(
                "google/fleurs", "cmn_hans_cn", "train",
                source_id="google_fleurs", out_split="train", category="zh_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_zh_train", text_field="transcription",
                max_samples=3500, streaming=False,
            )
        )
        # 2. Conversational + multi-accent + noisy English (~270h, CC-BY-4.0): AMI IHM + FLEURS en + LS100 + LS500
        if args.ami_shards > 0:
            try:
                train_records.extend(
                    _export_ami_ihm_parquet_shards(
                        out_dir / "wavs" / "en_ami_ihm",
                        num_shards=args.ami_shards,
                        max_samples=80000,
                        use_flac=True,
                        cleanup_cache=True,
                    )
                )
            except Exception as exc:
                print(f"[prepare] WARN: AMI IHM download failed ({exc}); continuing", flush=True)
        train_records.extend(
            _export_hf_split(
                "google/fleurs", "en_us", "train",
                source_id="google_fleurs", out_split="train", category="en_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_en_train", text_field="transcription",
                max_samples=3500, streaming=False,
            )
        )
        train_records.extend(
            _export_librispeech_parquet_shards(
                out_dir / "wavs" / "librispeech_100",
                num_shards=14, split_substr="train.100", max_samples=50000,
                use_flac=True, cleanup_cache=True, id_prefix="en_ls100",
            )
        )
        if args.ls360_shards > 0:
            train_records.extend(
                _export_librispeech_parquet_shards(
                    out_dir / "wavs" / "librispeech_360",
                    num_shards=args.ls360_shards, split_substr="train.360", max_samples=60000,
                    use_flac=True, cleanup_cache=True, id_prefix="en_ls360",
                )
            )
        if args.ls500_shards > 0:
            train_records.extend(
                _export_librispeech_parquet_shards(
                    out_dir / "wavs" / "librispeech_500",
                    num_shards=args.ls500_shards, split_substr="train.500", max_samples=80000,
                    use_flac=True, cleanup_cache=True, id_prefix="en_ls500",
                )
            )

        gate_res = assert_train_manifest_compliant(
            train_records, require_snapshots=args.archive_licenses, max_synthetic_ratio=0.25
        )
        print(f"[compliance] PASS: {gate_res.checked_records} train records, sources={gate_res.sources_seen}", flush=True)
        write_jsonl(out_dir / "train.jsonl", train_records)
        total_tr_h = sum(r["duration_sec"] for r in train_records) / 3600.0
        print(f"[done] Prepared {out_dir}: train={len(train_records)} ({total_tr_h:.2f}h)", flush=True)
        return 0
    elif args.preset == "nano_scale_700h":
        tmp_dir = out_dir / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        # 1. Full AISHELL-1 train split (~150h, Apache-2.0)
        train_records.extend(_export_aishell1_full_tgz(out_dir / "wavs" / "zh_aishell1", tmp_dir, use_flac=True))
        # 2. AISHELL-3 train split (~65h, Apache-2.0)
        if not args.skip_aishell3:
            try:
                train_records.extend(_export_aishell3_tgz(out_dir / "wavs" / "zh_aishell3", tmp_dir, use_flac=True))
            except Exception as exc:
                print(f"[prepare] WARN: AISHELL-3 download failed ({exc}); continuing without AISHELL-3", flush=True)
        # 3. Google FLEURS zh + en (~20h, CC-BY-4.0)
        train_records.extend(
            _export_hf_split(
                "google/fleurs", "cmn_hans_cn", "train",
                source_id="google_fleurs", out_split="train", category="zh_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_zh_train", text_field="transcription",
                max_samples=3500, streaming=False,
            )
        )
        train_records.extend(
            _export_hf_split(
                "google/fleurs", "en_us", "train",
                source_id="google_fleurs", out_split="train", category="en_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_en_train", text_field="transcription",
                max_samples=3500, streaming=False,
            )
        )
        # 4. LibriSpeech train.100 (100h clean) + train.360 (clean) + train.500 (noisy/accented!), CC-BY-4.0
        train_records.extend(
            _export_librispeech_parquet_shards(
                out_dir / "wavs" / "librispeech_100",
                num_shards=14, split_substr="train.100", max_samples=50000,
                use_flac=True, cleanup_cache=True, id_prefix="en_ls100",
            )
        )
        if args.ls360_shards > 0:
            train_records.extend(
                _export_librispeech_parquet_shards(
                    out_dir / "wavs" / "librispeech_360",
                    num_shards=args.ls360_shards, split_substr="train.360", max_samples=120000,
                    use_flac=True, cleanup_cache=True, id_prefix="en_ls360",
                )
            )
        if args.ls500_shards > 0:
            train_records.extend(
                _export_librispeech_parquet_shards(
                    out_dir / "wavs" / "librispeech_500",
                    num_shards=args.ls500_shards, split_substr="train.500", max_samples=120000,
                    use_flac=True, cleanup_cache=True, id_prefix="en_ls500",
                )
            )

        gate_res = assert_train_manifest_compliant(
            train_records, require_snapshots=args.archive_licenses, max_synthetic_ratio=0.25
        )
        print(f"[compliance] PASS: {gate_res.checked_records} train records, sources={gate_res.sources_seen}", flush=True)
        write_jsonl(out_dir / "train.jsonl", train_records)
        total_tr_h = sum(r["duration_sec"] for r in train_records) / 3600.0
        print(f"[done] Prepared {out_dir}: train={len(train_records)} ({total_tr_h:.2f}h)", flush=True)
        return 0
    elif args.preset == "nano_stage1":
        n_eval = 100
        # 1. AISHELL-1 (Apache-2.0, Mandarin real speech)
        train_records.extend(
            _export_aishell1_speakers(
                out_dir / "wavs" / "zh_aishell1",
                num_speakers=args.aishell1_speakers,
                max_samples=args.aishell1_speakers * 450,
            )
        )
        # 2. Google FLEURS cmn_hans_cn + en_us (CC-BY-4.0, resumable non-streaming)
        train_records.extend(
            _export_hf_split(
                "google/fleurs",
                "cmn_hans_cn",
                "train",
                source_id="google_fleurs",
                out_split="train",
                category="zh_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_zh_train",
                text_field="transcription",
                max_samples=2600,
                streaming=False,
            )
        )
        train_records.extend(
            _export_hf_split(
                "google/fleurs",
                "en_us",
                "train",
                source_id="google_fleurs",
                out_split="train",
                category="en_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_en_train",
                text_field="transcription",
                max_samples=2600,
                streaming=False,
            )
        )
        # 3. LibriSpeech train.100 parquet shards (CC-BY-4.0, resumable)
        train_records.extend(
            _export_librispeech_parquet_shards(
                out_dir / "wavs" / "librispeech_train100",
                num_shards=3,
                max_samples=5000,
            )
        )

        gate_res = assert_train_manifest_compliant(
            train_records,
            require_snapshots=args.archive_licenses,
            max_synthetic_ratio=0.25,
        )
        print(f"[compliance] PASS: {gate_res.checked_records} train records, sources={gate_res.sources_seen}", flush=True)
        write_jsonl(out_dir / "train.jsonl", train_records)
        total_tr_h = sum(r["duration_sec"] for r in train_records) / 3600.0
        print(f"[done] Prepared {out_dir}: train={len(train_records)} ({total_tr_h:.2f}h)", flush=True)
        return 0
    else:
        if args.preset == "poc_fast":
            n_fleurs_zh_tr, n_fleurs_en_tr, n_ls_tr = 2500, 2000, 4000
            n_eval = 300
        else:
            n_fleurs_zh_tr, n_fleurs_en_tr, n_ls_tr = 3500, 3000, 15000
            n_eval = 500

        # 1. Compliant Mandarin train (Google FLEURS cmn_hans_cn, CC-BY-4.0)
        train_records.extend(
            _export_hf_split(
                "google/fleurs",
                "cmn_hans_cn",
                "train",
                source_id="google_fleurs",
                out_split="train",
                category="zh_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_zh_train",
                text_field="transcription",
                max_samples=n_fleurs_zh_tr,
            )
        )
        # 2. Compliant English train (Google FLEURS en_us + LibriSpeech train.clean.100, CC-BY-4.0)
        train_records.extend(
            _export_hf_split(
                "google/fleurs",
                "en_us",
                "train",
                source_id="google_fleurs",
                out_split="train",
                category="en_fleurs",
                wav_dir=out_dir / "wavs" / "fleurs_en_train",
                text_field="transcription",
                max_samples=n_fleurs_en_tr,
            )
        )
        train_records.extend(
            _export_hf_split(
                "openslr/librispeech_asr",
                "clean",
                "train.100",
                source_id="librispeech_slr12",
                out_split="train",
                category="en_librispeech",
                wav_dir=out_dir / "wavs" / "librispeech_train100",
                text_field="text",
                max_samples=n_ls_tr,
            )
        )

        # Hard DATA_POLICY compliance gate BEFORE saving train.jsonl!
        gate_res = assert_train_manifest_compliant(
            train_records,
            require_snapshots=args.archive_licenses,
            max_synthetic_ratio=0.25,
        )
        print(f"[compliance] PASS: {gate_res.checked_records} train records, sources={gate_res.sources_seen}")
        write_jsonl(out_dir / "train.jsonl", train_records)

        # Build deterministic bilingual CTC tokenizer strictly from compliant training transcripts
        tok = BilingualCtcTokenizer.train_from_texts(
            [r["text"] for r in train_records],
            max_zh_chars=4200,
            en_bpe_vocab_size=1200,
        )
        tok.save(out_dir / "vocab.json")
        print(f"[tokenizer] Built bilingual CTC vocab ({tok.vocab_size} tokens) -> {out_dir / 'vocab.json'}")

    # Build frozen multi-environment public eval suites (never in train.jsonl!)
    eval_fleurs_zh = _export_hf_split(
        "google/fleurs",
        "cmn_hans_cn",
        "test",
        source_id="google_fleurs",
        out_split="eval",
        category="eval_fleurs_zh",
        wav_dir=out_dir / "wavs" / "eval_fleurs_zh",
        text_field="transcription",
        max_samples=n_eval,
    )
    eval_fleurs_en = _export_hf_split(
        "google/fleurs",
        "en_us",
        "test",
        source_id="google_fleurs",
        out_split="eval",
        category="eval_fleurs_en",
        wav_dir=out_dir / "wavs" / "eval_fleurs_en",
        text_field="transcription",
        max_samples=n_eval,
    )
    eval_ls_other = _export_hf_split(
        "openslr/librispeech_asr",
        "other",
        "test",
        source_id="librispeech_slr12",
        out_split="eval",
        category="eval_librispeech_other",
        wav_dir=out_dir / "wavs" / "eval_librispeech_other",
        text_field="text",
        max_samples=n_eval,
    )
    all_eval = [*eval_fleurs_zh, *eval_fleurs_en, *eval_ls_other]

    if not args.skip_ascend_eval:
        try:
            eval_ascend = _export_hf_split(
                "CAiRE/ASCEND",
                None,
                "test",
                source_id="ascend_sa",  # EVAL ONLY - blocked from training by compliance_gate!
                out_split="eval",
                category="eval_ascend_cs",
                wav_dir=out_dir / "wavs" / "eval_ascend_cs",
                text_field="transcription",
                max_samples=n_eval,
            )
            all_eval.extend(eval_ascend)
        except Exception as exc:
            print(f"[prepare] WARN: skipped optional CAiRE/ASCEND eval ({exc})")

    write_jsonl(out_dir / "eval.jsonl", all_eval)
    total_tr_h = sum(r["duration_sec"] for r in train_records) / 3600.0
    total_ev_h = sum(r["duration_sec"] for r in all_eval) / 3600.0
    print(f"[done] Prepared {out_dir}: train={len(train_records)} ({total_tr_h:.2f}h), eval={len(all_eval)} ({total_ev_h:.2f}h)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
