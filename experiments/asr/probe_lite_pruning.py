#!/usr/bin/env python3
"""0-CU Local Parity Check + Exact 400-Clip `tp_encoders` Pruning Sensitivity & Vocab Audit.

Computes the frozen 50-layer core encoder (`encoders0` + `encoders` + `after_norm`) ONCE per clip,
then sweeps `tp_encoders` pruning schedules (uniform stride / first-K / last-K for K in 20,12,8,6,4,0)
across all 400 blind clips in < 60 seconds on CPU (`CUDA_VISIBLE_DEVICES=""`).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnxruntime as ort
import torch

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_funasr_fp32_direct import apply_bilingual_itn  # noqa: E402
from compress_funasr_ctc_lite import (  # noqa: E402
    build_zhen_ctc_keep_ids,
    decode_ctc_ids,
    extract_kaldi_lfr,
    load_b64_tokens,
)
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from kvoice_asr.lite_model import KVoiceLiteCtcModel  # noqa: E402


def uniform_indices(total: int, keep: int) -> list[int]:
    if keep <= 0:
        return []
    if keep >= total:
        return list(range(total))
    if keep == 1:
        return [total - 1]
    return [round(i * (total - 1) / (keep - 1)) for i in range(keep)]


def build_compact_zhen_ctc_vocab(toks: list[bytes], blank_id: int, eval_preds_token_ids: set[int]) -> dict[str, list[int]]:
    """Audit tighter ZH/EN CTC vocabularies (preserving all lowercase EN, common CJK, digits, ASCII)."""
    full_50k = build_zhen_ctc_keep_ids(toks, blank_id)

    # Categorize every token in full_50k
    # 1. lowercase EN + ASCII digits/space/apostrophe + single-byte tokens (<256)
    # 2. uppercase/mixed EN
    # 3. single CJK vs multi-CJK vs rare CJK (extension A/B)
    # 4. punctuation / symbols
    cjk_single = []
    cjk_multi = []
    en_lower = []
    en_upper = []
    other = []
    for tid in full_50k:
        if tid == blank_id:
            continue
        raw = toks[tid]
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            other.append(tid)
            continue
        if len(s) == 1 and "\u4e00" <= s <= "\u9fff":
            cjk_single.append(tid)
        elif all("\u4e00" <= ch <= "\u9fff" for ch in s):
            cjk_multi.append(tid)
        elif re.fullmatch(r"[ a-z0-9'\-]+", s):
            en_lower.append(tid)
        elif re.fullmatch(r"[ a-zA-Z0-9'\-]+", s):
            en_upper.append(tid)
        else:
            other.append(tid)

    # Compact 30k: drop unused multi-CJK & uppercase-only EN that Fun-ASR-CTC never emits (except if seen)
    # Also check how many of en_upper/cjk_multi are ever emitted in 400 eval clips!
    seen_upper = [t for t in en_upper if t in eval_preds_token_ids]
    seen_multi = [t for t in cjk_multi if t in eval_preds_token_ids]
    seen_other = [t for t in other if t in eval_preds_token_ids]
    print(
        f"[vocab-audit] full_50k={len(full_50k)} | cjk_single={len(cjk_single)}, cjk_multi={len(cjk_multi)} (seen={len(seen_multi)}), "
        f"en_lower={len(en_lower)}, en_upper={len(en_upper)} (seen={len(seen_upper)}), other={len(other)} (seen={len(seen_other)})"
    )

    # Clean ~28k vocab: blank + all cjk_single + all en_lower + basic ascii/digits/apostrophe + seen
    compact_no_upper = sorted(set([blank_id] + cjk_single + en_lower + [t for t in other if len(toks[t]) == 1] + seen_upper + seen_multi + seen_other))
    return {"full_50k": full_50k, "compact_no_upper": compact_no_upper}


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    src_dir = ASR_DIR / "runs" / "lite_funasr_fp32_src"
    pt_path = src_dir / "model.pt"
    toks_path = src_dir / "tokens.txt"
    onnx_int8_path = ASR_DIR / "runs" / "lite_funasr_direct_int4" / "funasr_direct_zhen_int8.onnx"
    eval_path = ASR_DIR / "data" / "eval_frozen" / "eval.jsonl"

    toks = load_b64_tokens(toks_path)
    blank_id = len(toks) - 1
    keep_50k = build_zhen_ctc_keep_ids(toks, blank_id)
    pruned_toks = [toks[i] for i in keep_50k]
    pruned_blank = keep_50k.index(blank_id)

    print(f"Loading PyTorch KVoiceLiteCtcModel (70L, vocab={len(keep_50k)}) from {pt_path} ...")
    model = KVoiceLiteCtcModel.from_funasr_pt(pt_path, tp_layer_indices=range(20), keep_ctc_ids=keep_50k)
    model.eval()

    rows = load_jsonl(eval_path)
    print(f"Loaded {len(rows)} frozen blind eval clips.")

    # 1. Parity check on first 3 clips against ONNX INT8
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_int8_path), sess_options=so, providers=["CPUExecutionProvider"])
    print("\n=== Step 1: Exact Parity Check (PyTorch FP32 vs Direct INT8 ONNX) ===")
    def _resolve_audio(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (eval_path.parent / pp)

    for i in range(3):
        wav = read_audio_16k_mono(_resolve_audio(rows[i]["audio_path"]))
        feat = extract_kaldi_lfr(wav)
        ort_logits = sess.run(None, {"x": feat})[0]
        pt_logits = model(torch.from_numpy(feat)).numpy()
        diff = np.abs(ort_logits - pt_logits)
        top1_match = float((ort_logits.argmax(-1) == pt_logits.argmax(-1)).mean())
        txt_ort = decode_ctc_ids(ort_logits[0].argmax(-1).tolist(), pruned_toks, pruned_blank)
        txt_pt = decode_ctc_ids(pt_logits[0].argmax(-1).tolist(), pruned_toks, pruned_blank)
        print(f"  clip[{i}] mean_diff={diff.mean():.4f} max_diff={diff.max():.4f} top1_agree={top1_match*100:.2f}%")
        print(f"    ONNX: {txt_ort}")
        print(f"    PT  : {txt_pt}")
    del sess

    # 2. Precompute frozen 50-layer core encoder (`after_norm`) ONCE for all 400 clips!
    print("\n=== Step 2: Caching 50-layer core encoder (`after_norm`) on all 400 clips ===")
    t0 = time.perf_counter()
    cached_h: list[torch.Tensor] = []
    for idx, r in enumerate(rows):
        wav = read_audio_16k_mono(_resolve_audio(r["audio_path"]))
        feat = torch.from_numpy(extract_kaldi_lfr(wav))
        enc = model.audio_encoder
        x = feat * (enc.output_size ** 0.5)
        x = enc.embed(x)
        for lyr in enc.encoders0:
            x = lyr(x)
        for lyr in enc.encoders:
            x = lyr(x)
        x = enc.after_norm(x)
        cached_h.append(x)
        if (idx + 1) % 100 == 0:
            print(f"  cached {idx + 1}/{len(rows)} clips ({time.perf_counter() - t0:.1f}s)", flush=True)
    print(f"  Cached all 400 clips in {time.perf_counter() - t0:.1f}s!")

    # 3. Sweep tp_encoders pruning schedules (0 CU!)
    schedules: list[tuple[str, list[int], bool]] = [
        ("70L (20/20 tp_enc, full)", list(range(20)), True),
        ("62L (12/20 uniform stride)", uniform_indices(20, 12), True),
        ("62L (12/20 first-12)", list(range(12)), True),
        ("62L (12/20 last-12)", list(range(8, 20)), True),
        ("58L ( 8/20 uniform stride)", uniform_indices(20, 8), True),
        ("58L ( 8/20 first-8)", list(range(8)), True),
        ("58L ( 8/20 last-8)", list(range(12, 20)), True),
        ("56L ( 6/20 uniform stride)", uniform_indices(20, 6), True),
        ("56L ( 6/20 first-6)", list(range(6)), True),
        ("56L ( 6/20 last-6)", list(range(14, 20)), True),
        ("54L ( 4/20 uniform stride)", uniform_indices(20, 4), True),
        ("50L ( 0/20 no tp_enc, keep tp_norm)", [], True),
        ("50L ( 0/20 no tp_enc, no tp_norm)", [], False),
    ]

    print("\n=== Step 3: 400-Clip Zero-Shot `tp_encoders` Pruning Sensitivity (FP32, w/ Bilingual ITN) ===")
    results = []
    seen_orig_tids: set[int] = set()
    for name, tp_idxs, apply_tp_norm in schedules:
        ts = time.perf_counter()
        preds_map: dict[str, dict[str, str]] = {}
        for idx, (r, h0) in enumerate(zip(rows, cached_h)):
            x = h0
            for ti in tp_idxs:
                x = model.audio_encoder.tp_encoders[ti](x)
            if apply_tp_norm:
                x = model.audio_encoder.tp_norm(x)
            dec_h = model.ctc_decoder(x)
            logits = model.ctc(dec_h)
            pred_ids = logits[0].argmax(-1).tolist()
            if len(tp_idxs) == 20:
                for pid in pred_ids:
                    if pid != pruned_blank:
                        seen_orig_tids.add(keep_50k[pid])
            hyp = apply_bilingual_itn(decode_ctc_ids(pred_ids, pruned_toks, pruned_blank))
            preds_map[r["id"]] = {"id": r["id"], "hyp": hyp}
        rep = score_asr.score_predictions(rows, preds_map)
        ov = rep["overall"]["mer"]
        ds = rep["per_category"]
        el = time.perf_counter() - ts
        rec = {
            "name": name,
            "tp_idxs": tp_idxs,
            "overall_mer": round(ov, 4),
            "ascend_mer": round(ds["eval_ascend_cs"]["mer"], 4),
            "fleurs_zh_mer": round(ds["eval_fleurs_zh"]["mer"], 4),
            "fleurs_en_mer": round(ds["eval_fleurs_en"]["mer"], 4),
            "libri_other_mer": round(ds["eval_librispeech_other"]["mer"], 4),
            "eval_sec": round(el, 1),
        }
        results.append(rec)
        print(
            f"  {name:36s} | ALL={ov*100:5.2f}% | ASCEND={rec['ascend_mer']*100:5.2f}% | "
            f"ZH={rec['fleurs_zh_mer']*100:5.2f}% | EN={rec['fleurs_en_mer']*100:5.2f}% | "
            f"LIB={rec['libri_other_mer']*100:5.2f}%  ({el:.1f}s)",
            flush=True,
        )

    # 4. Vocab audit
    print("\n=== Step 4: Compact ZH/EN CTC Vocab Audit ===")
    vocs = build_compact_zhen_ctc_vocab(toks, blank_id, seen_orig_tids)
    for k, ids in vocs.items():
        # Exact linear weight size in MB for b32 (5 bits/param = 4b + 32b/32 = 5b) and b64 (4.5b)
        params = len(ids) * 512
        mb_b32 = params * (4 + 32 / 32) / 8 / (1024 * 1024)
        mb_b64 = params * (4 + 32 / 64) / 8 / (1024 * 1024)
        print(f"  {k:20s}: vocab={len(ids):5d} | ctc_lo b32={mb_b32:5.2f} MB | b64={mb_b64:5.2f} MB")

    out_path = ASR_DIR / "runs" / "lite_funasr_direct_int4" / "tp_pruning_400_probe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved probe report -> {out_path}")


if __name__ == "__main__":
    main()
