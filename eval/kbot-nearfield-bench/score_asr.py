#!/usr/bin/env python3
"""Standardized ZH/EN code-switching ASR & nearfield benchmark scorer.

Computes:
- Overall Mixed Error Rate (MER): CJK chars counted per-character, Latin/numeric words per-word
- Chinese-only CER & English-only WER
- Technical term recall (case-insensitive match on prompt `terms`)
- Silence/noise hallucination rate (non-empty hypothesis on `noise_silence` category)
- Per-category breakdown & latency/RTF P50/P95
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

# Match either a single CJK ideograph OR a contiguous Latin/digit/tech token (e.g. git, v0.2.1, c++)
_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf]|"
    r"[A-Za-z0-9]+(?:[._+\-/:#@'][A-Za-z0-9]+)*"
)
_CJK_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf]$")
_ASCII_WORD_RE = re.compile(r"^[a-z0-9]")


def normalize_text(text: str) -> str:
    """NFKC-normalize and lowercase text for fair ZH/EN scoring."""
    return unicodedata.normalize("NFKC", text or "").strip().lower()


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize Chinese by character and English/numbers by word."""
    norm = normalize_text(text)
    if not norm:
        return []
    return _TOKEN_RE.findall(norm)


def edit_distance(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions) via DP."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return (m, 0, 0, m)
    if m == 0:
        return (n, 0, n, 0)

    # dp[i][j] = (cost, sub, del, ins)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                c_sub = prev[j - 1]
                c_del = prev[j]
                c_ins = curr[j - 1]
                best = min(
                    (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3]),
                    (c_del[0] + 1, c_del[1], c_del[2] + 1, c_del[3]),
                    (c_ins[0] + 1, c_ins[1], c_ins[2], c_ins[3] + 1),
                    key=lambda x: x[0],
                )
                curr[j] = best
        prev = curr
    return prev[m]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def check_term_hit(term: str, hyp_norm: str, hyp_tokens: list[str]) -> bool:
    """Case-insensitive match supporting multi-word or symbol terms like 'git branch' or 'CI/CD'."""
    t_norm = normalize_text(term)
    if not t_norm:
        return True
    if t_norm in hyp_norm:
        return True
    t_toks = tokenize_mixed(t_norm)
    if not t_toks:
        return True
    # Also check collapsed alphanumeric form (e.g. 'onnx runtime' vs 'onnxruntime')
    t_compact = "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]", t_norm))
    h_compact = "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]", hyp_norm))
    if t_compact and t_compact in h_compact:
        return True
    if len(t_toks) == 1:
        return t_toks[0] in hyp_tokens
    return False


def score_predictions(
    prompts: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    total_ref = 0
    total_err = 0
    total_sub = 0
    total_del = 0
    total_ins = 0

    zh_ref = 0
    zh_err = 0
    en_ref = 0
    en_err = 0

    terms_total = 0
    terms_hit = 0
    missed_terms: list[dict[str, str]] = []

    silence_total = 0
    silence_hallucinations = 0

    per_category: dict[str, dict[str, Any]] = {}
    latencies_ms: list[float] = []
    rtfs: list[float] = []
    missing_ids: list[str] = []
    worst_items: list[dict[str, Any]] = []

    for item in prompts:
        pid = item["id"]
        cat = item.get("category", "unknown")
        if pid not in predictions:
            missing_ids.append(pid)
            continue

        pred = predictions[pid]
        ref_text = str(item.get("text", ""))
        hyp_text = str(pred.get("hyp", ""))

        if pred.get("infer_ms") is not None:
            infer_ms = float(pred["infer_ms"])
            latencies_ms.append(infer_ms)
            if pred.get("audio_sec") is not None and float(pred["audio_sec"]) > 0:
                rtfs.append((infer_ms / 1000.0) / float(pred["audio_sec"]))

        cat_stat = per_category.setdefault(
            cat,
            {"count": 0, "ref_tokens": 0, "errors": 0, "terms_total": 0, "terms_hit": 0},
        )
        cat_stat["count"] += 1

        ref_toks = tokenize_mixed(ref_text)
        hyp_toks = tokenize_mixed(hyp_text)

        if cat == "noise_silence" or len(ref_toks) == 0:
            silence_total += 1
            if len(hyp_toks) > 0:
                silence_hallucinations += 1
                cat_stat["errors"] += len(hyp_toks)
                worst_items.append(
                    {"id": pid, "category": cat, "mer": 1.0, "ref": ref_text, "hyp": hyp_text}
                )
            continue

        dist, sub, dele, ins = edit_distance(ref_toks, hyp_toks)
        total_ref += len(ref_toks)
        total_err += dist
        total_sub += sub
        total_del += dele
        total_ins += ins

        cat_stat["ref_tokens"] += len(ref_toks)
        cat_stat["errors"] += dist

        # Split ZH-only and EN-only token streams for diagnostic breakdown
        ref_zh = [t for t in ref_toks if _CJK_RE.match(t)]
        hyp_zh = [t for t in hyp_toks if _CJK_RE.match(t)]
        if ref_zh:
            d_zh, *_ = edit_distance(ref_zh, hyp_zh)
            zh_ref += len(ref_zh)
            zh_err += d_zh

        ref_en = [t for t in ref_toks if _ASCII_WORD_RE.match(t)]
        hyp_en = [t for t in hyp_toks if _ASCII_WORD_RE.match(t)]
        if ref_en:
            d_en, *_ = edit_distance(ref_en, hyp_en)
            en_ref += len(ref_en)
            en_err += d_en

        hyp_norm = normalize_text(hyp_text)
        for term in item.get("terms", []):
            terms_total += 1
            cat_stat["terms_total"] += 1
            if check_term_hit(term, hyp_norm, hyp_toks):
                terms_hit += 1
                cat_stat["terms_hit"] += 1
            else:
                missed_terms.append({"id": pid, "term": term, "hyp": hyp_text})

        item_mer = dist / len(ref_toks)
        if dist > 0:
            worst_items.append(
                {
                    "id": pid,
                    "category": cat,
                    "mer": round(item_mer, 4),
                    "ref": ref_text,
                    "hyp": hyp_text,
                }
            )

    cat_summary: dict[str, Any] = {}
    for cat, st in sorted(per_category.items()):
        entry: dict[str, Any] = {"count": st["count"]}
        if st["ref_tokens"] > 0:
            entry["mer"] = round(st["errors"] / st["ref_tokens"], 4)
            entry["ref_tokens"] = st["ref_tokens"]
            entry["errors"] = st["errors"]
        if st["terms_total"] > 0:
            entry["term_recall"] = round(st["terms_hit"] / st["terms_total"], 4)
        if cat == "noise_silence" and silence_total > 0:
            entry["hallucination_rate"] = round(silence_hallucinations / silence_total, 4)
        cat_summary[cat] = entry

    worst_items.sort(key=lambda x: x["mer"], reverse=True)

    return {
        "scored_items": len(prompts) - len(missing_ids),
        "missing_items": len(missing_ids),
        "overall": {
            "mer": round(total_err / total_ref, 4) if total_ref else None,
            "zh_cer": round(zh_err / zh_ref, 4) if zh_ref else None,
            "en_wer": round(en_err / en_ref, 4) if en_ref else None,
            "ref_tokens": total_ref,
            "errors": total_err,
            "substitutions": total_sub,
            "deletions": total_del,
            "insertions": total_ins,
            "term_recall": round(terms_hit / terms_total, 4) if terms_total else None,
            "terms_hit": terms_hit,
            "terms_total": terms_total,
            "silence_hallucination_rate": (
                round(silence_hallucinations / silence_total, 4) if silence_total else None
            ),
            "silence_hallucinations": silence_hallucinations,
            "silence_total": silence_total,
        },
        "performance": {
            "infer_ms_p50": round(percentile(latencies_ms, 50), 2) if latencies_ms else None,
            "infer_ms_p95": round(percentile(latencies_ms, 95), 2) if latencies_ms else None,
            "rtf_p50": round(percentile(rtfs, 50), 4) if rtfs else None,
            "rtf_p95": round(percentile(rtfs, 95), 4) if rtfs else None,
        },
        "per_category": cat_summary,
        "top_errors": worst_items[:15],
        "missed_terms_sample": missed_terms[:20],
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score ASR predictions on KBot nearfield bench")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path(__file__).resolve().parent / "prompts_v1.jsonl",
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    prompts = load_jsonl(args.prompts)
    preds_list = load_jsonl(args.predictions)
    preds_map = {str(p["id"]): p for p in preds_list}

    report = score_predictions(prompts, preds_map)

    ov = report["overall"]
    perf = report["performance"]
    print(f"Scored {report['scored_items']} items (missing={report['missing_items']})")
    print(
        f"  MER={ov['mer']}  ZH_CER={ov['zh_cer']}  EN_WER={ov['en_wer']}  "
        f"TermRecall={ov['term_recall']} ({ov['terms_hit']}/{ov['terms_total']})  "
        f"SilenceHallucination={ov['silence_hallucination_rate']}"
    )
    if perf["infer_ms_p50"] is not None:
        print(
            f"  Latency P50={perf['infer_ms_p50']}ms P95={perf['infer_ms_p95']}ms  "
            f"RTF P50={perf['rtf_p50']} P95={perf['rtf_p95']}"
        )
    for cat, st in report["per_category"].items():
        print(f"  [{cat}] {st}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed report to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
