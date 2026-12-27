#!/usr/bin/env python3
"""Cloud-to-cloud resumable downloader for KVoice 100% Zero-SA / Zero-NC Speech Corpus Lake.

Designed to run on a FREE / low-cost Google Colab **CPU** runtime (zero home bandwidth, ~0.07 CU/hr),
downloading directly from HuggingFace CDN (via `hf_transfer` / Xet) into a fast local scratch folder
and atomically committing each verified file to Google Drive (`/content/drive/MyDrive/KVoice-ASR-Nano/corpus_lake/`).

All datasets strictly satisfy Zero-SA / Zero-NC / Zero-YouTube commercial compliance:
  - aishell3              : MatrixStudio/AISHELL-3 (Apache-2.0, ~85h ZH, ~23 GB)
  - thchs30               : changelinglab/thchs30-segment (Apache-2.0, ~30h ZH, ~3.6 GB)
  - cv22_zh               : fsicoli/common_voice_22_0 zh-CN + zh-TW (CC0-1.0, ~900h ZH, ~18.9 GB; skips test/invalidated)
  - imda_p4               : mesolitica/IMDA-STT Part 4 (Singapore Open Data Licence, ~2,133h EN+ZH CS, ~28.5 GB)
  - imda_p3               : mesolitica/IMDA-STT Part 3 (Singapore Open Data Licence, ~2,162h conv EN, ~29.4 GB)
  - cv22_en               : fsicoli/common_voice_22_0 en/train (CC0-1.0, ~1,700h accented EN, ~46.9 GB)
  - peoples_speech_clean  : MLCommons/peoples_speech clean/train ONLY (CC-BY-4.0, ZERO _sa!, ~900h EN, ~54.5 GB)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

LICENSE_SNAPSHOTS: dict[str, tuple[str, str]] = {
    "apache_2.0_aishell3_thchs30.txt": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "AISHELL-3 & THCHS-30 — Apache License 2.0",
    ),
    "cc0_1.0_common_voice_22.txt": (
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt",
        "Mozilla Common Voice 22.0 (zh-CN, zh-TW, en) — CC0-1.0 Public Domain",
    ),
    "cc_by_4.0_peoples_speech_clean.txt": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "MLCommons People's Speech (clean/ CC-BY-only subset, ZERO _sa) — CC-BY-4.0",
    ),
    "singapore_open_data_licence_imda_nsc.txt": (
        "https://data.gov.sg/open-data-licence",
        "IMDA National Speech Corpus (Part 3 & Part 4) — Singapore Open Data Licence (commercial OK, 0-SA, 0-NC)",
    ),
}


@dataclass(frozen=True)
class RemoteFile:
    dataset_key: str
    repo_id: str
    rfilename: str
    size_bytes: int


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_status(status_path: Path, payload: dict[str, Any]) -> None:
    payload = dict(payload)
    payload["updated_utc"] = _utc_now()
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(status_path)


def archive_licenses(out_root: Path) -> None:
    lic_dir = out_root / "LICENSES"
    lic_dir.mkdir(parents=True, exist_ok=True)
    for fname, (url, desc) in LICENSE_SNAPSHOTS.items():
        dst = lic_dir / fname
        if dst.is_file() and dst.stat().st_size > 100:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KVoice-CorpusLake/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            header = f"# {desc}\n# Source: {url}\n# Archived UTC: {_utc_now()}\n\n"
            dst.write_text(header + body, encoding="utf-8")
        except Exception as e:
            dst.write_text(f"# {desc}\n# Source: {url}\n# Fetch warning: {e}\n", encoding="utf-8")


def resolve_dataset_files(api: HfApi, datasets: list[str], ps_shards: int = 120) -> list[RemoteFile]:
    plan: list[RemoteFile] = []

    def add_repo(dataset_key: str, repo_id: str, pred) -> None:
        info = api.dataset_info(repo_id, files_metadata=True)
        matched = sorted(
            [s for s in (info.siblings or []) if pred(s.rfilename)],
            key=lambda s: s.rfilename,
        )
        tot_gb = sum((s.size or 0) for s in matched) / (1024**3)
        print(f"[plan] {dataset_key:22s} ({repo_id:32s}): {len(matched):4d} files | {tot_gb:6.2f} GB", flush=True)
        for s in matched:
            plan.append(RemoteFile(dataset_key, repo_id, s.rfilename, int(s.size or 0)))

    for ds in datasets:
        if ds == "aishell3":
            add_repo("aishell3", "MatrixStudio/AISHELL-3", lambda f: f.endswith(".parquet"))
        elif ds == "thchs30":
            add_repo("thchs30", "changelinglab/thchs30-segment", lambda f: f.endswith(".parquet"))
        elif ds == "cv22_zh":
            add_repo(
                "cv22_zh",
                "fsicoli/common_voice_22_0",
                lambda f: (
                    (
                        f.startswith("audio/zh-CN/train/")
                        or f.startswith("audio/zh-CN/other/")
                        or f.startswith("audio/zh-CN/dev/")
                        or f.startswith("audio/zh-TW/train/")
                        or f.startswith("audio/zh-TW/other/")
                        or f.startswith("transcript/zh-CN/")
                        or f.startswith("transcript/zh-TW/")
                    )
                    and "invalidated" not in f
                    and "/test/" not in f
                    and not f.endswith("/test.tsv")
                ),
            )
        elif ds == "imda_p4":
            add_repo(
                "imda_p4",
                "mesolitica/IMDA-STT",
                lambda f: (
                    "part4" in f.lower()
                    and (f.endswith(".parquet") or ".7z." in f or f.endswith(".7z"))
                ),
            )
        elif ds == "imda_p3":
            add_repo(
                "imda_p3",
                "mesolitica/IMDA-STT",
                lambda f: (
                    "part3" in f.lower()
                    and (f.endswith(".parquet") or ".7z." in f or f.endswith(".7z"))
                ),
            )
        elif ds == "cv22_en":
            add_repo(
                "cv22_en",
                "fsicoli/common_voice_22_0",
                lambda f: (
                    f.startswith("audio/en/train/")
                    or f in ("transcript/en/train.tsv", "transcript/en/validated.tsv", "transcript/en/clip_durations.tsv")
                ),
            )
        elif ds == "peoples_speech_clean":
            # STRICTLY `clean/train-*` (CC-BY-4.0 ONLY — NEVER `clean_sa` or `dirty_sa`!)
            def _is_clean_ccby(f: str) -> bool:
                if not f.startswith("clean/train-") or not f.endswith(".parquet"):
                    return False
                try:
                    idx = int(f.split("clean/train-")[1].split("-of-")[0])
                    return idx < ps_shards
                except Exception:
                    return False

            add_repo("peoples_speech_clean", "MLCommons/peoples_speech", _is_clean_ccby)
        else:
            raise ValueError(f"Unknown dataset key: {ds}")

    return plan


def sync_corpus_lake(
    out_root: Path,
    stage_dir: Path,
    datasets: list[str],
    *,
    ps_shards: int = 120,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "status.json"

    archive_licenses(out_root)
    api = HfApi()
    plan = resolve_dataset_files(api, datasets, ps_shards=ps_shards)
    total_files = len(plan)
    total_bytes = sum(x.size_bytes for x in plan)
    print(f"\n[plan] TOTAL: {total_files} files | {total_bytes / (1024**3):.2f} GB -> {out_root}", flush=True)

    if dry_run:
        return {"total_files": total_files, "total_gb": round(total_bytes / (1024**3), 2)}

    t0 = time.perf_counter()
    done_files = 0
    skipped_files = 0
    done_bytes = 0
    downloaded_bytes_session = 0
    per_ds_stats: dict[str, dict[str, Any]] = {}

    write_status(
        status_path,
        {
            "step": "sync_corpus_lake",
            "state": "running",
            "datasets": datasets,
            "total_files": total_files,
            "total_gb": round(total_bytes / (1024**3), 2),
            "done_files": 0,
            "done_gb": 0.0,
        },
    )

    for idx, item in enumerate(plan, start=1):
        dst = out_root / item.dataset_key / item.rfilename
        dst.parent.mkdir(parents=True, exist_ok=True)
        ds_st = per_ds_stats.setdefault(item.dataset_key, {"files": 0, "done": 0, "gb": 0.0})
        ds_st["files"] += 1

        # Exact-size idempotent skip
        if dst.is_file() and (item.size_bytes == 0 or dst.stat().st_size == item.size_bytes):
            done_files += 1
            skipped_files += 1
            sz = dst.stat().st_size
            done_bytes += sz
            ds_st["done"] += 1
            ds_st["gb"] = round(ds_st["gb"] + sz / (1024**3), 3)
            if idx % 20 == 0 or idx == total_files:
                print(
                    f"  [skip {idx}/{total_files}] {item.dataset_key}/{item.rfilename} "
                    f"({done_bytes/(1024**3):.2f}/{total_bytes/(1024**3):.2f} GB)",
                    flush=True,
                )
            continue

        # Download to fast local SSD stage first, then atomically copy/move to Drive FUSE
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                t_f0 = time.perf_counter()
                local_tmp_dir = stage_dir / item.dataset_key
                local_tmp_dir.mkdir(parents=True, exist_ok=True)
                staged_path = Path(
                    hf_hub_download(
                        repo_id=item.repo_id,
                        filename=item.rfilename,
                        repo_type="dataset",
                        local_dir=str(local_tmp_dir),
                        force_download=False,
                    )
                )
                sz = staged_path.stat().st_size
                if item.size_bytes > 0 and sz != item.size_bytes:
                    staged_path.unlink(missing_ok=True)
                    raise IOError(f"Size mismatch for {item.rfilename}: got {sz}, expected {item.size_bytes}")

                # Atomic commit to Drive via `.part` then rename
                dst_tmp = dst.with_name(dst.name + ".part")
                shutil.copy2(staged_path, dst_tmp)
                dst_tmp.replace(dst)
                # Immediately delete local staged copy so Colab SSD never fills up!
                staged_path.unlink(missing_ok=True)
                # Also remove HF cache blobs if any
                cache_dir = local_tmp_dir / ".cache"
                if cache_dir.exists():
                    shutil.rmtree(cache_dir, ignore_errors=True)

                dt_f = max(0.05, time.perf_counter() - t_f0)
                mbps = (sz / (1024 * 1024)) / dt_f
                done_files += 1
                done_bytes += sz
                downloaded_bytes_session += sz
                ds_st["done"] += 1
                ds_st["gb"] = round(ds_st["gb"] + sz / (1024**3), 3)

                el = max(1.0, time.perf_counter() - t0)
                avg_mbps = (downloaded_bytes_session / (1024 * 1024)) / el
                pct = (done_bytes / max(1, total_bytes)) * 100.0
                print(
                    f"  [ok {idx}/{total_files} | {pct:5.1f}%] {item.dataset_key}/{item.rfilename} "
                    f"({sz/(1024**2):.1f} MB @ {mbps:.1f} MB/s | total {done_bytes/(1024**3):.2f}/{total_bytes/(1024**3):.2f} GB, avg {avg_mbps:.1f} MB/s)",
                    flush=True,
                )
                write_status(
                    status_path,
                    {
                        "step": "sync_corpus_lake",
                        "state": "running",
                        "current_dataset": item.dataset_key,
                        "current_file": item.rfilename,
                        "done_files": done_files,
                        "skipped_files": skipped_files,
                        "total_files": total_files,
                        "done_gb": round(done_bytes / (1024**3), 2),
                        "total_gb": round(total_bytes / (1024**3), 2),
                        "percent": round(pct, 1),
                        "avg_mbps": round(avg_mbps, 1),
                        "elapsed_sec": round(el, 1),
                        "per_dataset": per_ds_stats,
                    },
                )
                last_err = None
                break
            except Exception as e:
                last_err = e
                print(f"  [warn attempt {attempt}/4] {item.dataset_key}/{item.rfilename}: {e}", flush=True)
                time.sleep(min(30, 5 * attempt))
        if last_err is not None:
            write_status(
                status_path,
                {
                    "step": "sync_corpus_lake",
                    "state": "failed",
                    "failed_file": f"{item.dataset_key}/{item.rfilename}",
                    "error": str(last_err),
                    "done_files": done_files,
                    "total_files": total_files,
                    "done_gb": round(done_bytes / (1024**3), 2),
                    "total_gb": round(total_bytes / (1024**3), 2),
                },
            )
            raise last_err

    el = round(time.perf_counter() - t0, 1)
    summary = {
        "step": "sync_corpus_lake",
        "state": "done",
        "done_files": done_files,
        "skipped_files": skipped_files,
        "total_files": total_files,
        "done_gb": round(done_bytes / (1024**3), 2),
        "total_gb": round(total_bytes / (1024**3), 2),
        "percent": 100.0,
        "elapsed_sec": el,
        "per_dataset": per_ds_stats,
    }
    write_status(status_path, summary)
    (out_root / "SYNC_DONE.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== CORPUS LAKE SYNC COMPLETE: {done_files}/{total_files} files ({summary['done_gb']} GB) in {el}s ===", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cloud-to-cloud Zero-SA/Zero-NC Speech Corpus Lake Syncer")
    parser.add_argument("--out-root", type=Path, required=True, help="Target Google Drive corpus_lake directory")
    parser.add_argument("--stage-dir", type=Path, default=Path("/content/hf_stage"))
    parser.add_argument(
        "--datasets",
        type=str,
        default="aishell3,thchs30,cv22_zh,imda_p4,imda_p3,cv22_en,peoples_speech_clean",
        help="Comma-separated dataset keys to sync",
    )
    parser.add_argument("--ps-shards", type=int, default=120, help="Number of People's Speech clean (CC-BY) train shards (~0.45 GB each)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    sync_corpus_lake(args.out_root, args.stage_dir, ds_list, ps_shards=args.ps_shards, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
