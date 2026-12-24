#!/usr/bin/env python3
"""Measure Beam Search, Modern Bilingual LM Shallow Fusion, and Beam Oracle on Plan 2 (Fun-ASR-Nano-CTC INT8/INT4)."""

from __future__ import annotations

import argparse
import base64
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from compress_funasr_ctc_lite import load_b64_tokens  # noqa: E402
from diagnose_v3_lm_ceiling import load_qwen3_bilingual_priors  # noqa: E402
from kvoice_asr.data import load_jsonl  # noqa: E402

_NEG_INF = -1e30
_EN_WORD_RE = re.compile(r"[a-z]{2,}(?:'[a-z]+)?")


def _logaddexp(a: float, b: float) -> float:
    if a <= _NEG_INF * 0.5:
        return b
    if b <= _NEG_INF * 0.5:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def decode_prefix(prefix: tuple[int, ...], toks: list[bytes]) -> str:
    out = bytearray()
    for i in prefix:
        b = toks[i]
        if b.startswith(b"<|") and b.endswith(b"|>"):
            continue
        out.extend(b)
    return out.decode("utf-8", errors="ignore").strip()


def ctc_beam_bpe(
    top_idx: np.ndarray,
    top_lp: np.ndarray,
    toks: list[bytes],
    blank_id: int,
    *,
    beam_width: int = 16,
    en_prior: dict[str, float] | None = None,
    zh_prior: dict[str, float] | None = None,
    en_w: float = 0.0,
    zh_w: float = 0.0,
) -> list[tuple[tuple[int, ...], float]]:
    beams: dict[tuple[int, ...], list[float]] = {(): [0.0, _NEG_INF]}
    T, K = top_idx.shape
    for t in range(T):
        idxs = top_idx[t]
        lps = top_lp[t]
        if int(idxs[0]) == blank_id and float(lps[0]) > -0.005:
            lp_b = float(lps[0])
            for st in beams.values():
                st[0] = _logaddexp(st[0] + lp_b, st[1] + lp_b)
                st[1] = _NEG_INF
            continue
        nxt: dict[tuple[int, ...], list[float]] = {}
        for pref, (pb, pnb) in beams.items():
            ptot = _logaddexp(pb, pnb)
            last_id = pref[-1] if pref else -1
            for k in range(K):
                tid = int(idxs[k])
                lp = float(lps[k])
                if lp < -14.0:
                    break
                if tid == blank_id:
                    cur = nxt.get(pref)
                    if cur is None:
                        nxt[pref] = [ptot + lp, _NEG_INF]
                    else:
                        cur[0] = _logaddexp(cur[0], ptot + lp)
                    continue
                if tid == last_id:
                    cur = nxt.get(pref)
                    if cur is None:
                        nxt[pref] = [_NEG_INF, pnb + lp]
                    else:
                        cur[1] = _logaddexp(cur[1], pnb + lp)
                    if pb > _NEG_INF * 0.5:
                        npref = pref + (tid,)
                        c2 = nxt.get(npref)
                        if c2 is None:
                            nxt[npref] = [_NEG_INF, pb + lp]
                        else:
                            c2[1] = _logaddexp(c2[1], pb + lp)
                else:
                    npref = pref + (tid,)
                    cur = nxt.get(npref)
                    if cur is None:
                        nxt[npref] = [_NEG_INF, ptot + lp]
                    else:
                        cur[1] = _logaddexp(cur[1], ptot + lp)
        scored = sorted(nxt.items(), key=lambda kv: _logaddexp(kv[1][0], kv[1][1]), reverse=True)[:beam_width]
        beams = {k: v for k, v in scored}

    ranked: list[tuple[tuple[int, ...], float]] = []
    for pref, (pb, pnb) in beams.items():
        sc = _logaddexp(pb, pnb)
        if (en_prior and en_w > 0.0) or (zh_prior and zh_w > 0.0):
            txt = decode_prefix(pref, toks)
            if en_prior and en_w > 0.0:
                words = _EN_WORD_RE.findall(txt.lower())
                for w in words:
                    pr = en_prior.get(w)
                    sc += en_w * (pr if pr is not None else -0.8)
            if zh_prior and zh_w > 0.0:
                # Reward known 2-3 char Chinese words
                for i in range(len(txt) - 1):
                    w2 = txt[i : i + 2]
                    if w2 in zh_prior:
                        sc += zh_w * zh_prior[w2]
        ranked.append((pref, sc))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark LM & Oracle on Plan 2 Fun-ASR-Nano-CTC")
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--blank-id", type=int, required=True)
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--beam", type=int, default=16)
    args = parser.parse_args(argv)

    toks = load_b64_tokens(args.tokens)
    eval_records = load_jsonl(args.eval_dir / "eval.jsonl")
    data = np.load(args.npz)
    en_prior, zh_prior = load_qwen3_bilingual_priors()

    def run_mode(label: str, en_w: float, zh_w: float, calc_oracle: bool = False):
        preds: dict[str, dict[str, Any]] = {}
        oracle: dict[str, dict[str, Any]] = {}
        t0 = time.perf_counter()
        for rec in eval_records:
            rid = rec["id"]
            ranked = ctc_beam_bpe(
                data[f"{rid}__idx"],
                data[f"{rid}__lp"],
                toks,
                args.blank_id,
                beam_width=args.beam,
                en_prior=en_prior,
                zh_prior=zh_prior,
                en_w=en_w,
                zh_w=zh_w,
            )
            top_h = decode_prefix(ranked[0][0], toks) if ranked else ""
            preds[rid] = {"id": rid, "hyp": top_h}
            if calc_oracle:
                rt = score_asr.tokenize_mixed(score_asr.normalize_text(rec["text"]))
                best_e, best_h = 10**9, top_h
                for pref, _ in ranked:
                    h = decode_prefix(pref, toks)
                    ht = score_asr.tokenize_mixed(score_asr.normalize_text(h))
                    e, _, _, _ = score_asr.edit_distance(rt, ht)
                    if e < best_e:
                        best_e, best_h = e, h
                oracle[rid] = {"id": rid, "hyp": best_h}
        dt = (time.perf_counter() - t0) * 1000.0 / len(eval_records)
        rep = score_asr.score_predictions(eval_records, preds)
        ov, pc = rep["overall"], rep["per_category"]
        print(
            f"[{label:34s}] OVERALL={ov['mer']*100:5.2f}% | ASCEND={pc['eval_ascend_cs']['mer']*100:5.2f}% | "
            f"FLEURS-zh={pc['eval_fleurs_zh']['mer']*100:5.2f}% | FLEURS-en={pc['eval_fleurs_en']['mer']*100:5.2f}% | "
            f"Libri-other={pc['eval_librispeech_other']['mer']*100:5.2f}% | {dt:4.1f} ms/clip",
            flush=True,
        )
        if calc_oracle:
            rep_o = score_asr.score_predictions(eval_records, oracle)
            ovo, pco = rep_o["overall"], rep_o["per_category"]
            print(
                f"[  -> Beam-{args.beam} ORACLE              ] OVERALL={ovo['mer']*100:5.2f}% | ASCEND={pco['eval_ascend_cs']['mer']*100:5.2f}% | "
                f"FLEURS-zh={pco['eval_fleurs_zh']['mer']*100:5.2f}% | FLEURS-en={pco['eval_fleurs_en']['mer']*100:5.2f}% | "
                f"Libri-other={pco['eval_librispeech_other']['mer']*100:5.2f}%",
                flush=True,
            )

    run_mode(f"Beam-{args.beam} (no LM)", 0.0, 0.0, calc_oracle=True)
    run_mode(f"Beam-{args.beam} + ModernLex (0.6/0.2)", 0.6, 0.2)
    run_mode(f"Beam-{args.beam} + ModernLex (1.0/0.35)", 1.0, 0.35)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
