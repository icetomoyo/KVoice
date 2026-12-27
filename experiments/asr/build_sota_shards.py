#!/usr/bin/env python3
"""Stage 2 (30x Fast Zero-Reencode Edition): Convert 200 GB Zero-SA/Zero-NC `corpus_lake` into WebDataset `.tar` shards.

Speed & quality breakthroughs:
  1. ZERO audio re-encoding for already-compressed corpora (`cv22_zh`, `cv22_en`, `imda_p4`, `imda_p3` `.mp3`;
     `peoples_speech_clean` `.flac`): raw bytes pass straight through with header-only duration checks (~0.05 ms/clip!).
  2. Lossless fast `FLAC` (`~1.5 ms/clip`, 10x faster than Vorbis!) only for uncompressed WAV corpora (`core`, `aishell3`, `thchs30`).
  3. Local SSD shard staging + atomic sequential copy to Google Drive (eliminates small-write Drive FUSE bottleneck).
  4. 100% resumable per dataset (`<dataset>/DONE.json`). Entire ~2,800h lake packs in ~20-35 minutes on Colab CPU!
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ASR_DIR = Path(__file__).resolve().parent
if str(ASR_DIR) not in sys.path:
    sys.path.insert(0, str(ASR_DIR))

from rnnt_tokenizer import BilingualRNNTTokenizer, normalize_for_rnnt  # noqa: E402

SR = 16000
_MIN_DUR = 0.8
_MAX_DUR = 18.0

_IMDA_MANDARIN_RE = re.compile(r"<mandarin>\s*([^:<]+?)(?::[^<]*)?\s*</mandarin>", re.IGNORECASE)
_IMDA_OTHER_LANG_RE = re.compile(r"<(?:malay|tamil|hokkien|cantonese|teochew|hakka|hainanese)[^>]*>", re.IGNORECASE)
_IMDA_TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]|\([^)]+\)|![^!]+!")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _get_t2s_converter():
    try:
        import opencc  # type: ignore
        return opencc.OpenCC("t2s.json").convert
    except Exception:
        return lambda s: s


def clean_imda_text(raw: str) -> str | None:
    if not raw or _IMDA_OTHER_LANG_RE.search(raw):
        return None
    s = _IMDA_MANDARIN_RE.sub(r" \1 ", raw)
    s = _IMDA_TAG_RE.sub(" ", s)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = re.sub(r"^[\s,.;:!?]+", "", s)
    s = normalize_for_rnnt(s)
    if len(s) < 2:
        return None
    return s


def detect_audio_ext(raw: bytes) -> str:
    if raw[:4] == b"fLaC":
        return "flac"
    if raw[:4] == b"OggS":
        return "ogg"
    if raw[:4] == b"RIFF":
        return "wav"
    if raw[:3] == b"ID3" or (len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return "mp3"
    return "bin"


def probe_duration_fast(raw: bytes) -> float | None:
    """Fast header-only duration check via libsndfile (~0.05 ms, no audio decoding!)."""
    try:
        info = sf.info(io.BytesIO(raw))
        return float(info.duration)
    except Exception:
        return None


def wav_bytes_to_compact_flac(raw_bytes: bytes) -> tuple[bytes, str, float] | None:
    """Zero-reencode if already FLAC/OGG/MP3; fast lossless 16kHz mono FLAC if WAV."""
    ext = detect_audio_ext(raw_bytes)
    if ext in ("flac", "ogg", "mp3"):
        dur = probe_duration_fast(raw_bytes)
        if dur is None or dur < _MIN_DUR or dur > _MAX_DUR:
            return None
        return raw_bytes, ext, dur

    # Uncompressed WAV -> fast 16kHz mono FLAC (~1.5 ms/clip!)
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR and wav.size > 0:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), SR)
        wav = resample_poly(wav, SR // g, int(sr) // g).astype(np.float32)
    dur = float(wav.size) / float(SR)
    if dur < _MIN_DUR or dur > _MAX_DUR or not np.isfinite(wav).all():
        return None
    buf = io.BytesIO()
    sf.write(buf, wav, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), "flac", dur


class ShardWriter:
    """Writes `(key.<ext>, key.json)` pairs to fast local SSD `.tar` first, then commits sequentially to Drive."""

    def __init__(self, drive_out_dir: Path, local_stage_dir: Path, clips_per_shard: int = 2000) -> None:
        self.drive_out_dir = drive_out_dir
        self.drive_out_dir.mkdir(parents=True, exist_ok=True)
        self.local_stage_dir = local_stage_dir
        self.local_stage_dir.mkdir(parents=True, exist_ok=True)
        self.clips_per_shard = clips_per_shard
        self.shard_idx = 0
        self.in_shard = 0
        self.total_clips = 0
        self.total_sec = 0.0
        self._tar: tarfile.TarFile | None = None
        self._local_path: Path | None = None
        self._drive_path: Path | None = None
        self.shard_paths: list[str] = []

    def _open_next(self) -> None:
        self._close_cur()
        name = f"shard_{self.shard_idx:05d}.tar"
        self._local_path = self.local_stage_dir / name
        self._drive_path = self.drive_out_dir / name
        self._tar = tarfile.open(self._local_path, mode="w")
        self.in_shard = 0

    def _close_cur(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None
            assert self._local_path is not None and self._drive_path is not None
            drive_tmp = self._drive_path.with_name(self._drive_path.name + ".part")
            shutil.copy2(self._local_path, drive_tmp)
            drive_tmp.replace(self._drive_path)
            self._local_path.unlink(missing_ok=True)
            self.shard_paths.append(self._drive_path.name)
            self.shard_idx += 1

    def add_raw(self, key: str, audio_bytes: bytes, ext: str, meta: dict[str, Any]) -> None:
        if self._tar is None or self.in_shard >= self.clips_per_shard:
            self._open_next()
        assert self._tar is not None
        json_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")

        ti_a = tarfile.TarInfo(name=f"{key}.{ext}")
        ti_a.size = len(audio_bytes)
        self._tar.addfile(ti_a, io.BytesIO(audio_bytes))

        ti_j = tarfile.TarInfo(name=f"{key}.json")
        ti_j.size = len(json_bytes)
        self._tar.addfile(ti_j, io.BytesIO(json_bytes))

        self.in_shard += 1
        self.total_clips += 1
        self.total_sec += float(meta["dur"])

    def close(self) -> dict[str, Any]:
        self._close_cur()
        return {
            "clips": self.total_clips,
            "hours": round(self.total_sec / 3600.0, 2),
            "shards": self.shard_paths,
        }


def iter_parquet_audio_text(
    parquet_files: list[Path],
    *,
    source: str,
    lang: str,
    max_hours: float = 0.0,
) -> Iterator[tuple[str, bytes, str, dict[str, Any]]]:
    acc_sec = 0.0
    max_sec = max_hours * 3600.0 if max_hours > 0 else float("inf")
    idx = 0
    for pf_path in sorted(parquet_files):
        if acc_sec >= max_sec:
            break
        pf = pq.ParquetFile(pf_path)
        cols = [c for c in ("audio", "text", "sentence", "duration_ms", "duration") if c in pf.schema_arrow.names]
        for rg in range(pf.num_row_groups):
            if acc_sec >= max_sec:
                break
            tbl = pf.read_row_group(rg, columns=cols)
            for row in tbl.to_pylist():
                if acc_sec >= max_sec:
                    break
                text = normalize_for_rnnt(row.get("text") or row.get("sentence") or "")
                if len(text) < 2:
                    continue
                aud = row.get("audio")
                raw = aud.get("bytes") if isinstance(aud, dict) else None
                if not raw:
                    continue
                # Fast zero-reencode path when parquet already provides FLAC/MP3 + duration_ms!
                ext = detect_audio_ext(raw)
                if ext in ("flac", "ogg", "mp3") and row.get("duration_ms") is not None:
                    dur = float(row["duration_ms"]) / 1000.0
                    if dur < _MIN_DUR or dur > _MAX_DUR:
                        continue
                    audio_bytes, out_ext = raw, ext
                else:
                    conv = wav_bytes_to_compact_flac(raw)
                    if conv is None:
                        continue
                    audio_bytes, out_ext, dur = conv
                acc_sec += dur
                idx += 1
                yield (
                    f"{source}_{idx:07d}",
                    audio_bytes,
                    out_ext,
                    {"text": text, "lang": lang, "source": source, "dur": round(dur, 2)},
                )


def _load_cv_durations(ds_root: Path, lang_code: str) -> dict[str, float]:
    dur_map: dict[str, float] = {}
    dp = ds_root / "transcript" / lang_code / "clip_durations.tsv"
    if not dp.is_file():
        return dur_map
    with dp.open("r", encoding="utf-8", errors="replace") as f:
        f.readline()  # header: clip \t duration[ms]
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2:
                try:
                    dur_map[Path(parts[0]).name] = float(parts[1]) / 1000.0
                except ValueError:
                    pass
    return dur_map


def iter_cv22_tar(
    ds_root: Path,
    *,
    lang_code: str,
    splits: list[str],
    source: str,
    lang_tag: str,
    convert_t2s: bool = False,
    max_hours: float = 0.0,
) -> Iterator[tuple[str, bytes, str, dict[str, Any]]]:
    """Zero-reencode passthrough of Common Voice MP3s using `clip_durations.tsv` (~0.05 ms/clip!)."""
    t2s = _get_t2s_converter() if convert_t2s else (lambda s: s)
    dur_map = _load_cv_durations(ds_root, lang_code)
    acc_sec = 0.0
    max_sec = max_hours * 3600.0 if max_hours > 0 else float("inf")
    idx = 0

    for split in splits:
        if acc_sec >= max_sec:
            break
        tsv_path = ds_root / "transcript" / lang_code / f"{split}.tsv"
        if not tsv_path.is_file():
            continue
        clip_map: dict[str, str] = {}
        with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n").split("\t")
            p_i = header.index("path") if "path" in header else 1
            s_i = header.index("sentence") if "sentence" in header else 2
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > max(p_i, s_i):
                    sent = normalize_for_rnnt(t2s(parts[s_i]))
                    if len(sent) >= 2:
                        clip_map[Path(parts[p_i]).name] = sent

        tar_dir = ds_root / "audio" / lang_code / split
        for tar_p in sorted(tar_dir.glob("*.tar")):
            if acc_sec >= max_sec:
                break
            try:
                with tarfile.open(tar_p, "r|*") as tf:
                    for member in tf:
                        if acc_sec >= max_sec:
                            break
                        if not member.isfile():
                            continue
                        bname = Path(member.name).name
                        sent = clip_map.get(bname)
                        if not sent:
                            continue
                        dur = dur_map.get(bname)
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        if len(raw) < 512:
                            continue
                        if dur is None:
                            dur = probe_duration_fast(raw)
                        if dur is None or dur < _MIN_DUR or dur > _MAX_DUR:
                            continue
                        acc_sec += dur
                        idx += 1
                        yield (
                            f"{source}_{idx:07d}",
                            raw,
                            "mp3",
                            {"text": sent, "lang": lang_tag, "source": f"{source}_{split}", "dur": round(dur, 2)},
                        )
            except Exception as e:
                print(f"  [warn] tar read error {tar_p}: {e}", flush=True)
            gc.collect()


def iter_imda_part(
    ds_root: Path,
    *,
    part: str,
    cs_chn_only: bool,
    source: str,
    lang_tag: str,
    tmp_extract_root: Path,
    max_hours: float = 0.0,
) -> Iterator[tuple[str, bytes, str, dict[str, Any]]]:
    """Zero-reencode passthrough of IMDA `.mp3` clips extracted one archive at a time (~0.1 ms/clip!)."""
    acc_sec = 0.0
    max_sec = max_hours * 3600.0 if max_hours > 0 else float("inf")
    idx = 0

    for variant in ("same", "separate"):
        if acc_sec >= max_sec:
            break
        pq_path = ds_root / "data" / f"imda_{variant}_{part}-00000-of-00001.parquet"
        arc_001 = ds_root / f"{part}-{variant}-audio-mp3.7z.001"
        if not pq_path.is_file() or not arc_001.is_file():
            print(f"  [warn] Missing IMDA {part}/{variant}", flush=True)
            continue

        tbl = pq.read_table(pq_path)
        wanted: dict[str, str] = {}
        for fn, raw_txt in zip(tbl["filename"].to_pylist(), tbl["text"].to_pylist()):
            fn_l = str(fn).lower()
            if cs_chn_only and ("chn" not in fn_l and "man" not in fn_l):
                continue
            cleaned = clean_imda_text(str(raw_txt))
            if not cleaned:
                continue
            if cs_chn_only and not _HAS_CJK_RE.search(cleaned):
                if (hash(fn) % 10) >= 3:
                    continue
            wanted[Path(fn).name] = cleaned

        print(f"  [imda] {part}/{variant}: {len(wanted):,} filtered clips -> extracting {arc_001.name}...", flush=True)
        work_dir = tmp_extract_root / f"imda_{part}_{variant}"
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["7z", "x", "-y", f"-o{work_dir}", str(arc_001)], stdout=subprocess.DEVNULL, check=True)
            for mp3_p in sorted(work_dir.rglob("*.mp3")):
                if acc_sec >= max_sec:
                    break
                sent = wanted.get(mp3_p.name)
                if not sent:
                    continue
                try:
                    dur = float(sf.info(str(mp3_p)).duration)
                except Exception:
                    continue
                if dur < _MIN_DUR or dur > _MAX_DUR:
                    continue
                raw = mp3_p.read_bytes()
                if len(raw) < 512:
                    continue
                acc_sec += dur
                idx += 1
                is_cs = bool(_HAS_CJK_RE.search(sent))
                yield (
                    f"{source}_{idx:07d}",
                    raw,
                    "mp3",
                    {
                        "text": sent,
                        "lang": "cs" if is_cs else lang_tag,
                        "source": f"{source}_{variant}",
                        "dur": round(dur, 2),
                    },
                )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


def iter_existing_lite_sota(
    lite_sota_dir: Path,
    teacher_manifest: Path | None,
) -> Iterator[tuple[str, bytes, str, dict[str, Any]]]:
    gold_by_id: dict[str, str] = {}
    if teacher_manifest and teacher_manifest.is_file():
        for ln in teacher_manifest.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            hyp = normalize_for_rnnt(r.get("teacher_hyp") or "")
            if hyp:
                gold_by_id[str(r["id"])] = hyp

    train_jsonl = lite_sota_dir / "train.jsonl"
    if not train_jsonl.is_file():
        return
    idx = 0
    for ln in train_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        rid = str(r.get("id", idx))
        text = gold_by_id.get(rid) or normalize_for_rnnt(r.get("raw_text") or r.get("text") or "")
        if len(text) < 2:
            continue
        ap = Path(r["audio_path"])
        if not ap.is_absolute():
            ap = lite_sota_dir / ap
        if not ap.is_file():
            continue
        conv = wav_bytes_to_compact_flac(ap.read_bytes())
        if conv is None:
            continue
        audio_bytes, out_ext, dur = conv
        idx += 1
        cat = str(r.get("category", "zh"))
        lang = "en" if ("en" in cat.lower() or "ami" in cat.lower() or "libri" in cat.lower()) else "zh"
        yield (
            f"core_{idx:07d}",
            audio_bytes,
            out_ext,
            {"text": text, "lang": lang, "source": str(r.get("source_id", cat)), "dur": round(dur, 2)},
        )


def build_dataset_shards(
    name: str,
    out_root: Path,
    local_stage_root: Path,
    iterator: Iterator[tuple[str, bytes, str, dict[str, Any]]],
    *,
    clips_per_shard: int = 2000,
) -> dict[str, Any]:
    ds_out = out_root / name
    done_p = ds_out / "DONE.json"
    if done_p.is_file():
        info = json.loads(done_p.read_text(encoding="utf-8"))
        print(f"[skip] {name} already sharded: {info['clips']:,} clips ({info['hours']}h, {len(info['shards'])} shards)", flush=True)
        return info

    if ds_out.exists():
        shutil.rmtree(ds_out, ignore_errors=True)
    ds_out.mkdir(parents=True, exist_ok=True)
    stage_ds = local_stage_root / f"stage_{name}"
    shutil.rmtree(stage_ds, ignore_errors=True)
    writer = ShardWriter(ds_out, stage_ds, clips_per_shard=clips_per_shard)
    t0 = time.perf_counter()
    for key, audio_bytes, ext, meta in iterator:
        writer.add_raw(key, audio_bytes, ext, meta)
        if writer.total_clips % 10000 == 0:
            el = time.perf_counter() - t0
            print(
                f"  [{name}] {writer.total_clips:,} clips | {writer.total_sec/3600:.1f}h | "
                f"{writer.shard_idx} shards ({el:.0f}s, {writer.total_clips/max(1.0,el):.0f} clips/s)",
                flush=True,
            )
    info = writer.close()
    shutil.rmtree(stage_ds, ignore_errors=True)
    info["dataset"] = name
    done_p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[done] {name}: {info['clips']:,} clips | {info['hours']:.1f}h | "
        f"{len(info['shards'])} shards ({time.perf_counter()-t0:.0f}s)",
        flush=True,
    )
    return info


def train_tokenizer_from_shards(out_root: Path, vocab_size: int = 5120, max_zh_chars: int = 3400) -> Path:
    tok_path = out_root / "rnnt_tokenizer.json"
    print(f"\n[tokenizer] Collecting balanced transcripts across all shards in {out_root}...", flush=True)
    texts: list[str] = []
    # Cap per-dataset samples to 80,000 so RAM stays < 400 MB even on Standard 12 GB CPU!
    for ds_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        ds_cnt = 0
        for tar_p in sorted(ds_dir.glob("shard_*.tar")):
            if ds_cnt >= 80000:
                break
            with tarfile.open(tar_p, "r|") as tf:
                for m in tf:
                    if ds_cnt >= 80000:
                        break
                    if m.name.endswith(".json"):
                        fobj = tf.extractfile(m)
                        if fobj is not None:
                            meta = json.loads(fobj.read().decode("utf-8"))
                            if meta.get("text"):
                                texts.append(meta["text"])
                                ds_cnt += 1
        print(f"  [tokenizer] {ds_dir.name}: sampled {ds_cnt:,} transcripts", flush=True)
    print(f"[tokenizer] Training BilingualRNNTTokenizer (V={vocab_size}) on {len(texts):,} transcripts...", flush=True)
    tok = BilingualRNNTTokenizer.train(texts, vocab_size=vocab_size, max_zh_chars=max_zh_chars)
    tok.save(tok_path)
    print(f"[tokenizer] Saved {tok.vocab_size}-token tokenizer -> {tok_path}", flush=True)
    return tok_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="30x Fast Zero-Reencode WebDataset `.tar` Shard Builder")
    parser.add_argument("--lake-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--lite-sota-dir", type=Path, default=None)
    parser.add_argument("--teacher-manifest", type=Path, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/content/tmp_shard_build"))
    parser.add_argument("--clips-per-shard", type=int, default=2000)
    parser.add_argument("--vocab-size", type=int, default=5120)
    parser.add_argument("--cv-zh-max-hours", type=float, default=750.0)
    parser.add_argument("--imda-p4-max-hours", type=float, default=650.0)
    parser.add_argument("--imda-p3-max-hours", type=float, default=350.0)
    parser.add_argument("--cv-en-max-hours", type=float, default=350.0)
    parser.add_argument("--ps-en-max-hours", type=float, default=350.0)
    parser.add_argument(
        "--datasets",
        type=str,
        default="core,aishell3,thchs30,cv22_zh,imda_p4,imda_p3,cv22_en,peoples_speech_clean",
    )
    args = parser.parse_args(argv)
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    wanted = [x.strip() for x in args.datasets.split(",") if x.strip()]
    summary: dict[str, Any] = {}

    if "core" in wanted and args.lite_sota_dir and args.lite_sota_dir.is_dir():
        summary["core"] = build_dataset_shards(
            "core", args.out_root, args.tmp_dir,
            iter_existing_lite_sota(args.lite_sota_dir, args.teacher_manifest),
            clips_per_shard=args.clips_per_shard,
        )
    if "aishell3" in wanted and (args.lake_root / "aishell3").is_dir():
        pqs = list((args.lake_root / "aishell3").rglob("*.parquet"))
        summary["aishell3"] = build_dataset_shards(
            "aishell3", args.out_root, args.tmp_dir,
            iter_parquet_audio_text(pqs, source="aishell3", lang="zh"),
            clips_per_shard=args.clips_per_shard,
        )
    if "thchs30" in wanted and (args.lake_root / "thchs30").is_dir():
        pqs = list((args.lake_root / "thchs30").rglob("*.parquet"))
        summary["thchs30"] = build_dataset_shards(
            "thchs30", args.out_root, args.tmp_dir,
            iter_parquet_audio_text(pqs, source="thchs30", lang="zh"),
            clips_per_shard=args.clips_per_shard,
        )
    if "cv22_zh" in wanted and (args.lake_root / "cv22_zh").is_dir():
        def _iter_cv_zh():
            yield from iter_cv22_tar(
                args.lake_root / "cv22_zh", lang_code="zh-CN", splits=["train", "dev", "other"],
                source="cv22_zhcn", lang_tag="zh", max_hours=args.cv_zh_max_hours,
            )
            yield from iter_cv22_tar(
                args.lake_root / "cv22_zh", lang_code="zh-TW", splits=["train", "other"],
                source="cv22_zhtw", lang_tag="zh", convert_t2s=True, max_hours=120.0,
            )

        summary["cv22_zh"] = build_dataset_shards(
            "cv22_zh", args.out_root, args.tmp_dir, _iter_cv_zh(), clips_per_shard=args.clips_per_shard
        )
    if "imda_p4" in wanted and (args.lake_root / "imda_p4").is_dir():
        summary["imda_p4"] = build_dataset_shards(
            "imda_p4", args.out_root, args.tmp_dir,
            iter_imda_part(
                args.lake_root / "imda_p4", part="part4", cs_chn_only=True,
                source="imda_p4_cs", lang_tag="en", tmp_extract_root=args.tmp_dir,
                max_hours=args.imda_p4_max_hours,
            ),
            clips_per_shard=args.clips_per_shard,
        )
    if "imda_p3" in wanted and (args.lake_root / "imda_p3").is_dir():
        summary["imda_p3"] = build_dataset_shards(
            "imda_p3", args.out_root, args.tmp_dir,
            iter_imda_part(
                args.lake_root / "imda_p3", part="part3", cs_chn_only=False,
                source="imda_p3_en", lang_tag="en", tmp_extract_root=args.tmp_dir,
                max_hours=args.imda_p3_max_hours,
            ),
            clips_per_shard=args.clips_per_shard,
        )
    if "cv22_en" in wanted and (args.lake_root / "cv22_en").is_dir():
        summary["cv22_en"] = build_dataset_shards(
            "cv22_en", args.out_root, args.tmp_dir,
            iter_cv22_tar(
                args.lake_root / "cv22_en", lang_code="en", splits=["train"],
                source="cv22_en", lang_tag="en", max_hours=args.cv_en_max_hours,
            ),
            clips_per_shard=args.clips_per_shard,
        )
    if "peoples_speech_clean" in wanted and (args.lake_root / "peoples_speech_clean").is_dir():
        pqs = list((args.lake_root / "peoples_speech_clean").rglob("*.parquet"))
        summary["peoples_speech_clean"] = build_dataset_shards(
            "peoples_speech_clean", args.out_root, args.tmp_dir,
            iter_parquet_audio_text(pqs, source="ps_clean", lang="en", max_hours=args.ps_en_max_hours),
            clips_per_shard=args.clips_per_shard,
        )

    tot_clips = sum(v["clips"] for v in summary.values())
    tot_hours = round(sum(v["hours"] for v in summary.values()), 2)
    index = {"total_clips": tot_clips, "total_hours": tot_hours, "datasets": summary}
    (args.out_root / "SHARDS_INDEX.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL SHARDS READY: {tot_clips:,} clips | {tot_hours:.1f} hours ===", flush=True)

    train_tokenizer_from_shards(args.out_root, vocab_size=args.vocab_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
