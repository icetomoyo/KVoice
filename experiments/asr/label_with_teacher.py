#!/usr/bin/env python3
"""Batched Apache-2.0 Teacher pseudo-labeling for 100% CE/KL-aligned distillation.

Solves the punctuation/EOS tug-of-war discovered in KVoice-ASR-Nano Stage 1:
- Raw AISHELL-1 / LibriSpeech / FLEURS `transcription` labels have NO punctuation,
  whereas `Qwen/Qwen3-ASR-0.6B-hf` (or `1.7B-hf`) teacher logits ALWAYS predict
  punctuation before `<|im_end|>`.
- This script runs the Apache-2.0 teacher on the compliant training pool, filters out
  any clip where teacher output disagrees with ground truth (`MER > max_mer`), and
  stores exact `teacher_raw_target` (`language X<asr_text>...<|im_end|>`) so hard CE
  and soft KL losses align 100% on punctuation, casing, and EOS stopping!
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from kvoice_asr.data import (  # noqa: E402
    assert_train_manifest_compliant,
    load_jsonl,
    read_audio_16k_mono,
)


def pair_mer(ref: str, hyp: str) -> float:
    r_toks = score_asr.tokenize_mixed(ref)
    h_toks = score_asr.tokenize_mixed(hyp)
    if not r_toks:
        return 0.0 if not h_toks else 1.0
    dist, *_ = score_asr.edit_distance(r_toks, h_toks)
    return dist / len(r_toks)


def _pad_feat_100(t: torch.Tensor) -> torch.Tensor:
    rem = t.shape[-1] % 100
    if rem != 0:
        t = F.pad(t, (0, 100 - rem))
    return t


@torch.no_grad()
def label_manifest(
    train_dir: Path,
    out_manifest: Path,
    *,
    teacher_id: str = "Qwen/Qwen3-ASR-0.6B-hf",
    batch_size: int = 8,
    max_mer: float = 0.12,
    max_new_tokens: int = 128,
    max_clips: int = 0,
    resume: bool = True,
    require_snapshots: bool = False,
    sync_to: Path | None = None,
    sync_every: int = 250,
) -> dict[str, Any]:
    records = load_jsonl(train_dir / "train.jsonl")
    assert_train_manifest_compliant(records, require_snapshots=require_snapshots, max_synthetic_ratio=0.25)

    if max_clips > 0 and len(records) > max_clips:
        # Stratified balanced selection across all categories (keeps all FLEURS, balances AISHELL/AMI/LibriSpeech)
        import random
        from collections import defaultdict

        rng = random.Random(42)
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_cat[str(r.get("category", "other"))].append(r)
        for lst in by_cat.values():
            rng.shuffle(lst)
        selected: list[dict[str, Any]] = []
        cats = sorted(by_cat.keys())
        idx_map = {c: 0 for c in cats}
        while len(selected) < max_clips:
            added_any = False
            for c in cats:
                if idx_map[c] < len(by_cat[c]) and len(selected) < max_clips:
                    selected.append(by_cat[c][idx_map[c]])
                    idx_map[c] += 1
                    added_any = True
            if not added_any:
                break
        print(
            f"[label] Stratified cap max_clips={max_clips} from {len(records)} total: "
            + ", ".join(f"{c}={idx_map[c]}" for c in cats),
            flush=True,
        )
        records = selected

    done_ids: set[str] = set()
    kept_count = 0
    if resume and out_manifest.is_file():
        for row in load_jsonl(out_manifest):
            done_ids.add(str(row["id"]))
            kept_count += 1
        print(f"[label] Resuming from {out_manifest}: already kept {kept_count} records", flush=True)

    pending = [r for r in records if str(r["id"]) not in done_ids]
    if not pending:
        print("[label] All records already processed!", flush=True)
        if sync_to is not None and out_manifest.is_file():
            sync_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_manifest, sync_to)
        return {"total": len(records), "kept": kept_count}

    # Sort pending by duration to minimize padding waste (~1.8-2.5x faster GPU batching)
    pending.sort(key=lambda r: float(r.get("duration_sec", 0.0)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[label] Loading teacher {teacher_id} on {device} ({dtype}) for {len(pending)} pending clips...", flush=True)
    processor = AutoProcessor.from_pretrained(teacher_id)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        teacher_id, dtype=dtype, use_kernels=False
    ).to(device)
    model.eval()

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and out_manifest.is_file()) else "w"
    t0 = time.perf_counter()
    processed = 0
    newly_kept = 0
    dropped = 0

    with out_manifest.open(mode, encoding="utf-8") as fout:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            wavs = []
            valid_recs = []
            for rec in chunk:
                try:
                    w = read_audio_16k_mono(train_dir / rec["audio_path"])
                    if w.size >= 3200:
                        wavs.append(w)
                        valid_recs.append(rec)
                except Exception:
                    dropped += 1
            if not valid_recs:
                continue

            # Process per-batch with left padding for fast GPU batched generation
            messages_batch = [
                [{"role": "user", "content": [{"type": "audio", "audio": w}]}] for w in wavs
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

            for i, rec in enumerate(valid_recs):
                processed += 1
                new_ids = gen_ids[i, prompt_len:]
                raw_out = processor.decode(new_ids, skip_special_tokens=False).strip()
                # Ensure exact clean `<|im_end|>` termination without trailing pad spam
                if "<|im_end|>" in raw_out:
                    raw_target = raw_out.split("<|im_end|>", 1)[0].strip() + "<|im_end|>"
                else:
                    # Drop truncated/non-terminating teacher generations
                    dropped += 1
                    continue

                hyp = extract_transcript_text(raw_target)
                mer = pair_mer(rec.get("text", ""), hyp)
                if mer > max_mer or not hyp:
                    dropped += 1
                    continue

                row = dict(rec)
                row["teacher_id"] = "qwen3_asr"
                row["teacher_model"] = teacher_id
                row["teacher_hyp"] = hyp
                row["teacher_raw_target"] = raw_target
                row["teacher_gt_mer"] = round(mer, 4)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                newly_kept += 1
                kept_count += 1

            fout.flush()
            if sync_to is not None and (processed % sync_every < batch_size or start + batch_size >= len(pending)):
                sync_to.parent.mkdir(parents=True, exist_ok=True)
                tmp_sync = sync_to.with_suffix(sync_to.suffix + ".tmp")
                shutil.copy2(out_manifest, tmp_sync)
                tmp_sync.replace(sync_to)
            if processed % 200 < batch_size or start + batch_size >= len(pending):
                elapsed = time.perf_counter() - t0
                rate = processed / max(1e-6, elapsed)
                print(
                    f"[label] {processed}/{len(pending)} ({rate:.1f} clips/s) | "
                    f"kept={newly_kept} dropped={dropped} keep_rate={newly_kept/max(1,processed):.1%}",
                    flush=True,
                )

    return {"total": len(records), "kept": kept_count, "newly_kept": newly_kept, "dropped": dropped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate teacher-aligned punctuated targets for KVoice-ASR-Nano")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--teacher-id", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-mer", type=float, default=0.12)
    parser.add_argument("--max-clips", type=int, default=0, help="Optional stratified cap across categories (0=all)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--require-snapshots", action="store_true")
    parser.add_argument("--sync-to", type=Path, default=None, help="Periodically mirror manifest to Google Drive")
    parser.add_argument("--sync-every", type=int, default=250, help="Mirror interval in processed clips")
    args = parser.parse_args(argv)

    out_p = args.out_manifest or (args.train_dir / "train_teacher_aligned.jsonl")
    label_manifest(
        args.train_dir,
        out_p,
        teacher_id=args.teacher_id,
        batch_size=args.batch_size,
        max_mer=args.max_mer,
        max_clips=args.max_clips,
        resume=not args.no_resume,
        require_snapshots=args.require_snapshots,
        sync_to=args.sync_to,
        sync_every=args.sync_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
