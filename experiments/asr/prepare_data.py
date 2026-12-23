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


def _export_librispeech_parquet_shards(
    wav_dir: Path,
    *,
    num_shards: int = 2,
    max_samples: int = 4000,
    min_sec: float = 0.5,
    max_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Download resumable parquet shards of `openslr/librispeech_asr` (CC-BY-4.0) without full 100h download."""
    import pyarrow.parquet as pq

    wav_dir.mkdir(parents=True, exist_ok=True)
    repo = "openslr/librispeech_asr"
    all_files = HfApi().list_repo_files(repo, repo_type="dataset")
    shards = sorted(f for f in all_files if "train.100" in f and f.endswith(".parquet"))[:num_shards]

    records: list[dict[str, Any]] = []
    idx = 0
    for rel in shards:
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

            rec_id = f"en_librispeech_{idx:06d}"
            wav_path = wav_dir / f"{rec_id}.wav"
            if not wav_path.is_file():
                sf.write(str(wav_path), wav, SR, subtype="PCM_16")
            records.append(
                {
                    "id": rec_id,
                    "audio_path": str(wav_path.relative_to(wav_dir.parent.parent)).replace("\\", "/"),
                    "text": norm_text,
                    "raw_text": raw_text.lower(),
                    "duration_sec": round(dur, 3),
                    "source_id": "librispeech_slr12",
                    "split": "train",
                    "category": "en_librispeech",
                    "terms": [],
                }
            )
    print(f"[prepare] Exported {len(records)} clips from LibriSpeech train.100 ({len(shards)} shards) -> {wav_dir}", flush=True)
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
        choices=["licenses_only", "eval_only", "poc_fast", "nano_stage1", "poc_medium"],
        default="poc_fast",
        help="Dataset size preset (all Zero-SA / Zero-NC public multi-environment corpora)",
    )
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
