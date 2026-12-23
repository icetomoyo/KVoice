#!/usr/bin/env python3
"""Isolated `.venv-teacher` pseudo-label cleaner using Apache-2.0 ASR teachers.

Designed to clean weakly-labeled Zero-SA/Zero-NC public real speech (e.g. Mozilla
Common Voice zh-CN CC0-1.0 ~1,075h) by running one or two Apache-2.0 teacher models
(`Qwen/Qwen3-ASR-0.6B`/`1.7B` and/or `FireRedTeam/FireRedASR2-AED`), computing
agreement MER, and emitting a strictly compliant JSONL training manifest with full
provenance (`source_id`, `teacher_id`, `agreement_mer`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from kvoice_asr.data import assert_train_manifest_compliant, load_jsonl  # noqa: E402
from kvoice_asr.tokenizer import normalize_transcript  # noqa: E402


def compute_pair_mer(text_a: str, text_b: str) -> float:
    toks_a = score_asr.tokenize_mixed(text_a)
    toks_b = score_asr.tokenize_mixed(text_b)
    if not toks_a and not toks_b:
        return 0.0
    denom = max(len(toks_a), len(toks_b), 1)
    dist, *_ = score_asr.edit_distance(toks_a, toks_b)
    return dist / denom


def filter_teacher_outputs(
    teacher_a_records: list[dict[str, Any]],
    teacher_b_records: dict[str, dict[str, Any]] | None = None,
    *,
    teacher_a_id: str = "qwen3_asr",
    teacher_b_id: str | None = "firered_asr2",
    max_agreement_mer: float = 0.08,
    min_chars: int = 2,
) -> list[dict[str, Any]]:
    """Keep only high-confidence samples where dual Apache-2.0 teachers agree within MER threshold."""
    cleaned: list[dict[str, Any]] = []
    for rec in teacher_a_records:
        hyp_a = normalize_transcript(str(rec.get("teacher_hyp", rec.get("text", ""))))
        if len(hyp_a.replace(" ", "")) < min_chars:
            continue

        teachers = [teacher_a_id]
        mer = 0.0
        if teacher_b_records is not None and teacher_b_id is not None:
            other = teacher_b_records.get(str(rec["id"]))
            if not other:
                continue
            hyp_b = normalize_transcript(str(other.get("teacher_hyp", other.get("text", ""))))
            mer = compute_pair_mer(hyp_a, hyp_b)
            if mer > max_agreement_mer:
                continue
            teachers.append(teacher_b_id)

        out = dict(rec)
        out["text"] = hyp_a
        out["teacher_id"] = teachers
        out["agreement_mer"] = round(mer, 4)
        out["split"] = "train"
        cleaned.append(out)

    assert_train_manifest_compliant(cleaned, require_snapshots=False, max_synthetic_ratio=0.25)
    return cleaned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Filter dual Apache-2.0 teacher pseudo-labels")
    parser.add_argument("--teacher-a", type=Path, required=True, help="JSONL predictions from Teacher A")
    parser.add_argument("--teacher-b", type=Path, default=None, help="Optional JSONL predictions from Teacher B")
    parser.add_argument("--teacher-a-id", default="qwen3_asr")
    parser.add_argument("--teacher-b-id", default="firered_asr2")
    parser.add_argument("--max-mer", type=float, default=0.08)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    recs_a = load_jsonl(args.teacher_a)
    recs_b = {str(r["id"]): r for r in load_jsonl(args.teacher_b)} if args.teacher_b else None
    cleaned = filter_teacher_outputs(
        recs_a,
        recs_b,
        teacher_a_id=args.teacher_a_id,
        teacher_b_id=args.teacher_b_id if args.teacher_b else None,
        max_agreement_mer=args.max_mer,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[teacher_clean] Kept {len(cleaned)}/{len(recs_a)} clips (max_mer={args.max_mer}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
