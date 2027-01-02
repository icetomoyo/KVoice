#!/usr/bin/env python3
"""Fast Shard-Atomic Apache-2.0 Qwen3-ASR Teacher Pseudo-Labeler for `/sota_shards/`.

Generates lightweight sidecar `.jsonl` files (`<out_dir>/<dataset>/<shard_stem>.jsonl`) on Drive
WITHOUT copying or re-encoding the 24 GB audio shards:
  - Interleaves shards round-robin across all 8 Zero-SA/Zero-NC datasets (`imda_p4`, `core`,
    `cv22_zh`, `cv22_en`, `peoples_speech_clean`, `imda_p3`, `aishell3`, `thchs30`) so even a
    partial run is immediately balanced across ZH, EN, and real code-switching!
  - Sorts clips inside each shard by duration before BF16 batched `.generate()` (~2x faster!).
  - Filters teacher outputs with Evaluator v2 (`score_asr.pair_norm_mer` + `has_repeated_ngram`):
    keeps clean teacher-formatted targets (`language X<asr_text>...<|im_end|>`) without unfairly
    dropping valid TN/ITN or contraction differences!
  - Atomic shard-level checkpointing + Drive FUSE retry: 100% resumable across Colab disconnects.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from sota_shard_stream import SR, decode_audio_to_16k, discover_dataset_shards, iter_shard_raw_clips  # noqa: E402

# Balanced shard budgets (~214 shards ≈ 650-800h high-purity distilled pool; ~396 shards ≈ 1,200h+)
PRESET_SHARD_CAPS: dict[str, dict[str, int]] = {
    "balanced_fast": {
        "imda_p4": 32,              # 100% real EN+ZH code-switching
        "core": 70,                 # ~140k clean AISHELL-1 / LibriSpeech / AMI / FLEURS
        "cv22_zh": 25,              # Diverse Mandarin
        "cv22_en": 25,              # Diverse English
        "aishell3": 25,             # Clean studio Mandarin
        "peoples_speech_clean": 15, # Conversational English
        "imda_p3": 15,              # Conversational Singapore English
        "thchs30": 7,               # 100% THCHS-30
    },
    "balanced_full": {
        "imda_p4": 32,
        "core": 137,
        "cv22_zh": 60,
        "cv22_en": 60,
        "aishell3": 45,
        "peoples_speech_clean": 30,
        "imda_p3": 25,
        "thchs30": 7,
    },
    "all": {},
}

# Round-robin priority order (guarantees early balance across CS, ZH, EN)
DS_PRIORITY = [
    "imda_p4",
    "core",
    "cv22_zh",
    "cv22_en",
    "peoples_speech_clean",
    "aishell3",
    "imda_p3",
    "thchs30",
]

# Conversational Singlish/code-switching datasets have heavier discourse-particle / annotation
# divergence against Qwen3 teacher transcripts; allow a gentler MER ceiling so we don't starve CS.
DATASET_MAX_MER_FLOOR: dict[str, float] = {
    "imda_p4": 0.30,
    "imda_p3": 0.30,
}


def _count_jsonl_lines(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except OSError:
        return 0


def _pad_feat_100(t: torch.Tensor) -> torch.Tensor:
    rem = t.shape[-1] % 100
    if rem != 0:
        t = F.pad(t, (0, 100 - rem))
    return t


def build_interleaved_shard_plan(
    grouped_shards: dict[str, list[Path]],
    preset: str = "balanced_fast",
) -> list[tuple[str, Path]]:
    """Build deterministic round-robin shard plan across datasets."""
    caps = PRESET_SHARD_CAPS.get(preset, {})
    ordered_ds = [d for d in DS_PRIORITY if d in grouped_shards] + [
        d for d in sorted(grouped_shards) if d not in DS_PRIORITY
    ]

    selected_by_ds: dict[str, list[Path]] = {}
    for ds in ordered_ds:
        paths = sorted(grouped_shards[ds])
        cap = caps.get(ds)
        if cap is not None and cap > 0 and len(paths) > cap:
            # Uniformly stride across shards so we span all sub-datasets inside `core`!
            idxs = [int(round(i * (len(paths) - 1) / max(1, cap - 1))) for i in range(cap)]
            seen: set[int] = set()
            chosen = []
            for idx in idxs:
                if idx not in seen:
                    seen.add(idx)
                    chosen.append(paths[idx])
            selected_by_ds[ds] = chosen
        else:
            selected_by_ds[ds] = paths

    plan: list[tuple[str, Path]] = []
    max_len = max((len(v) for v in selected_by_ds.values()), default=0)
    for round_i in range(max_len):
        for ds in ordered_ds:
            lst = selected_by_ds[ds]
            if round_i < len(lst):
                plan.append((ds, lst[round_i]))
    return plan


def safe_copy_to_drive(src: Path, dst: Path, retries: int = 3) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
            return
        except OSError as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed syncing {src} -> {dst} after {retries} retries: {last_err}")


@torch.no_grad()
def label_single_shard(
    shard_path: Path,
    ds_name: str,
    *,
    model: Any,
    processor: Any,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    max_mer: float,
    max_new_tokens: int,
    max_dur_sec: float,
    local_tmp_dir: Path,
    mock_teacher: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Decode & teacher-label one shard locally, returning `(kept_rows, stats)`."""
    local_tmp_dir.mkdir(parents=True, exist_ok=True)
    local_tar = local_tmp_dir / f"tmp_{ds_name}_{shard_path.name}"
    try:
        shutil.copy2(shard_path, local_tar)
        raw_clips = iter_shard_raw_clips(local_tar)
    finally:
        local_tar.unlink(missing_ok=True)

    # Decode audio & filter duration, then sort by duration for fast zero-waste GPU batching
    items: list[tuple[float, str, np.ndarray, dict[str, Any]]] = []
    stats = {"total": len(raw_clips), "skipped_dur": 0, "kept": 0, "dropped_mer": 0, "dropped_loop": 0, "dropped_trunc": 0}
    for idx, (audio_bytes, meta) in enumerate(raw_clips):
        wav = decode_audio_to_16k(audio_bytes)
        if wav is None:
            stats["skipped_dur"] += 1
            continue
        dur = float(wav.size) / float(SR)
        if dur < 0.7 or dur > max_dur_sec:
            stats["skipped_dur"] += 1
            continue
        gt_text = str(meta.get("text", "")).strip()
        if not gt_text:
            stats["skipped_dur"] += 1
            continue
        key = str(meta.get("id") or meta.get("key") or f"{idx:06d}")
        items.append((dur, key, wav, meta))

    items.sort(key=lambda x: x[0])
    kept_rows: list[dict[str, Any]] = []

    if mock_teacher:
        for dur, key, _wav, meta in items:
            gt = str(meta.get("text", "")).strip()
            lang = str(meta.get("lang", "zh"))
            lang_tag = "English" if lang == "en" else "Chinese"
            kept_rows.append(
                {
                    "key": key,
                    "id": str(meta.get("id", key)),
                    "ds": ds_name,
                    "lang": lang,
                    "gt_text": gt,
                    "teacher_text": gt,
                    "teacher_raw_target": f"language {lang_tag}<asr_text>{gt}<|im_end|>",
                    "norm_mer": 0.0,
                    "dur_sec": round(dur, 2),
                }
            )
            stats["kept"] += 1
        return kept_rows, stats

    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        messages_batch = [
            [{"role": "user", "content": [{"type": "audio", "audio": w}]}] for (_, _, w, _) in chunk
        ]
        inputs = processor.apply_chat_template(
            messages_batch,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        if "input_features" in inputs:
            inputs["input_features"] = _pad_feat_100(inputs["input_features"])
        if "input_features_mask" in inputs:
            inputs["input_features_mask"] = _pad_feat_100(inputs["input_features_mask"])
        inputs = {
            k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()
        }
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]

        for i, (dur, key, _wav, meta) in enumerate(chunk):
            new_ids = gen_ids[i, prompt_len:]
            raw_out = processor.decode(new_ids, skip_special_tokens=False).strip()
            if "<|im_end|>" not in raw_out:
                stats["dropped_trunc"] += 1
                continue
            raw_target = raw_out.split("<|im_end|>", 1)[0].strip() + "<|im_end|>"
            teacher_text = extract_transcript_text(raw_target).strip()
            if not teacher_text:
                stats["dropped_mer"] += 1
                continue
            t_toks = score_asr.tokenize_standard(teacher_text)
            if score_asr.has_repeated_ngram(t_toks, 5):
                stats["dropped_loop"] += 1
                continue
            gt_text = str(meta.get("text", "")).strip()
            n_mer = score_asr.pair_norm_mer(gt_text, teacher_text)
            if n_mer > max_mer:
                stats["dropped_mer"] += 1
                continue
            kept_rows.append(
                {
                    "key": key,
                    "id": str(meta.get("id", key)),
                    "ds": ds_name,
                    "lang": str(meta.get("lang", "zh")),
                    "gt_text": gt_text,
                    "teacher_text": teacher_text,
                    "teacher_raw_target": raw_target,
                    "norm_mer": round(n_mer, 4),
                    "dur_sec": round(dur, 2),
                }
            )
            stats["kept"] += 1

    return kept_rows, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shard-atomic Qwen3-ASR Teacher Pseudo-Labeler for sota_shards")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-tmp-dir", type=Path, default=Path("/content/label_tmp"))
    parser.add_argument("--teacher-id", type=str, default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--preset", choices=("balanced_fast", "balanced_full", "all"), default="balanced_fast")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (64 on >=38GB A100, 32 on L4)")
    parser.add_argument("--max-mer", type=float, default=0.18, help="Evaluator-v2 standard normalized MER filter")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-dur-sec", type=float, default=18.5)
    parser.add_argument(
        "--min-existing-lines",
        type=int,
        default=50,
        help="Re-label existing shard jsonl if it has fewer than this many kept clips (auto-heals starved shards)",
    )
    parser.add_argument("--max-shards", type=int, default=0, help="Optional cap on total shards processed (0=all in preset)")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--mock-teacher", action="store_true", help="CPU smoke test mode without loading HF weights")
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(f"--require-cuda set but CUDA unavailable! CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    grouped = discover_dataset_shards(args.shards_dir)
    plan = build_interleaved_shard_plan(grouped, preset=args.preset)
    if args.max_shards > 0:
        plan = plan[: args.max_shards]

    pending: list[tuple[str, Path, Path]] = []
    done_count = 0
    relabel_short = 0
    for ds_name, shard_p in plan:
        out_p = args.out_dir / ds_name / f"{shard_p.stem}.jsonl"
        if out_p.is_file() and out_p.stat().st_size > 0:
            n_lines = _count_jsonl_lines(out_p)
            if n_lines >= args.min_existing_lines:
                done_count += 1
                continue
            relabel_short += 1
            print(
                f"  [relabel-short] {ds_name}/{shard_p.stem}.jsonl has only {n_lines} lines "
                f"(< {args.min_existing_lines}) -> queued for relabel",
                flush=True,
            )
        pending.append((ds_name, shard_p, out_p))

    print(
        f"[label-shards] preset={args.preset} | plan={len(plan)} shards | already_done={done_count} "
        f"| relabel_short={relabel_short} | pending={len(pending)} "
        f"| max_dur={args.max_dur_sec}s | max_new_tokens={args.max_new_tokens}",
        flush=True,
    )
    if not pending:
        print("[label-shards] All planned shards already labeled!", flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    batch_size = args.batch_size
    if batch_size <= 0:
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            batch_size = 64 if vram_gb >= 38 else 32
        else:
            batch_size = 4

    model = None
    processor = None
    if not args.mock_teacher:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print(f"[label-shards] Loading teacher {args.teacher_id} on {device} ({dtype}, batch_size={batch_size})...", flush=True)
        processor = AutoProcessor.from_pretrained(args.teacher_id)
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"
        model = Qwen3ASRForConditionalGeneration.from_pretrained(
            args.teacher_id, dtype=dtype, use_kernels=False
        ).to(device)
        model.eval()

    t0 = time.perf_counter()
    total_kept = 0
    total_processed = 0
    total_hours = 0.0

    for idx, (ds_name, shard_p, out_p) in enumerate(pending, 1):
        ts = time.perf_counter()
        eff_max_mer = max(float(args.max_mer), float(DATASET_MAX_MER_FLOOR.get(ds_name, 0.0)))
        rows, st = label_single_shard(
            shard_p,
            ds_name,
            model=model,
            processor=processor,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            max_mer=eff_max_mer,
            max_new_tokens=args.max_new_tokens,
            max_dur_sec=args.max_dur_sec,
            local_tmp_dir=args.local_tmp_dir,
            mock_teacher=args.mock_teacher,
        )
        local_jsonl = args.local_tmp_dir / f"{ds_name}_{shard_p.stem}.jsonl"
        with local_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        safe_copy_to_drive(local_jsonl, out_p)
        local_jsonl.unlink(missing_ok=True)

        shard_s = time.perf_counter() - ts
        shard_h = sum(float(r["dur_sec"]) for r in rows) / 3600.0
        total_kept += st["kept"]
        total_processed += max(1, st["total"] - st["skipped_dur"])
        total_hours += shard_h
        el = time.perf_counter() - t0
        rate = total_processed / max(1e-6, el)
        keep_pct = 100.0 * st["kept"] / max(1, st["total"] - st["skipped_dur"])
        print(
            f"  [{idx}/{len(pending)}] {ds_name}/{shard_p.stem}: kept={st['kept']}/{st['total']} "
            f"({keep_pct:.1f}%, {shard_h:.2f}h, skip_dur={st['skipped_dur']}, drop_mer={st['dropped_mer']}@{eff_max_mer:.2f}, "
            f"loop={st['dropped_loop']}, trunc={st['dropped_trunc']}) in {shard_s:.1f}s | "
            f"cum={total_kept:,} clips ({total_hours:.1f}h, {rate:.1f} clips/s)",
            flush=True,
        )

    summary = {
        "teacher_id": args.teacher_id,
        "preset": args.preset,
        "max_mer": args.max_mer,
        "shards_planned": len(plan),
        "newly_labeled_shards": len(pending),
        "newly_kept_clips": total_kept,
        "newly_kept_hours": round(total_hours, 2),
    }
    local_sum = args.local_tmp_dir / "label_summary.json"
    local_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    safe_copy_to_drive(local_sum, args.out_dir / "label_summary.json")
    local_sum.unlink(missing_ok=True)
    print(f"[label-shards DONE] {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
