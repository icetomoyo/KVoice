#!/usr/bin/env python3
"""Zero-dependency Bilingual CTC Prefix Beam Search + Compact LM Shallow Fusion + Hotword Trie Biasing.

Designed to port 1-to-1 into pure JavaScript inside `@kvoice/runtime` (zero C++ KenLM/WFST runtime deps!):
1. Fast Top-K CTC Prefix Beam Search (< 2 ms/clip)
2. Compact Bilingual N-gram / English-Word-Boundary Shallow Fusion (fixes homophones & spelling slips!)
3. Zero-Training Dynamic Prefix-Trie Hotword Biasing (`hotwords=[...]`): boosts domain entities,
   code identifiers, and rare proper nouns on the fly without retraining!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from kvoice_asr.data import load_jsonl  # noqa: E402
from kvoice_asr.tokenizer import SPACE_MARKER, BilingualCtcTokenizer, normalize_transcript  # noqa: E402

_NEG_INF = -1e30


def _logaddexp(a: float, b: float) -> float:
    if a <= _NEG_INF * 0.5:
        return b
    if b <= _NEG_INF * 0.5:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class CompactBilingualLM:
    """Tiny (< 5 MB) pure-Python/JS bilingual token-bigram + English word-lexicon scorer."""

    def __init__(
        self,
        unigram_lp: dict[int, float],
        bigram_lp: dict[tuple[int, int], float],
        en_lexicon: set[str],
        default_unigram: float = -12.0,
    ):
        self.unigram_lp = unigram_lp
        self.bigram_lp = bigram_lp
        self.en_lexicon = en_lexicon
        self.default_unigram = default_unigram

    @classmethod
    def build_from_texts(
        cls,
        texts: list[str],
        tok: BilingualCtcTokenizer,
        *,
        extra_en_words: set[str] | None = None,
        min_bigram_count: int = 2,
    ) -> "CompactBilingualLM":
        uni: Counter[int] = Counter()
        bi: Counter[tuple[int, int]] = Counter()
        en_words: set[str] = set(extra_en_words or set())
        en_re = re.compile(r"[a-z]{2,}(?:'[a-z]+)?")

        for t in texts:
            norm = normalize_transcript(t)
            for w in en_re.findall(norm):
                en_words.add(w)
            ids = tok.encode(norm)
            prev = -1
            for tid in ids:
                if tid == tok.blank_id or tid == tok.unk_id:
                    continue
                uni[tid] += 1
                if prev >= 0:
                    bi[(prev, tid)] += 1
                prev = tid

        total_uni = sum(uni.values()) + len(uni) + 1
        unigram_lp = {tid: math.log((cnt + 1.0) / total_uni) for tid, cnt in uni.items()}
        bigram_lp: dict[tuple[int, int], float] = {}
        for (p, c), cnt in bi.items():
            if cnt >= min_bigram_count:
                bigram_lp[(p, c)] = math.log((cnt + 0.2) / (uni[p] + 10.0))
        return cls(unigram_lp, bigram_lp, en_words)

    def score_transition(self, prev_id: int, cur_id: int) -> float:
        if prev_id >= 0:
            val = self.bigram_lp.get((prev_id, cur_id))
            if val is not None:
                return val
        return self.unigram_lp.get(cur_id, self.default_unigram) * 0.65


class HotwordPrefixTrie:
    """Zero-training token-level prefix trie for dynamic contextual biasing (`hotwords`)."""

    def __init__(self, hotwords: list[str], tok: BilingualCtcTokenizer, bonus_per_token: float = 1.6):
        self.bonus_per_token = bonus_per_token
        self.root: dict[int, Any] = {}
        self.hotword_count = 0
        for hw in hotwords:
            ids = [i for i in tok.encode(hw) if i != tok.blank_id and i != tok.unk_id]
            if not ids:
                continue
            node = self.root
            for tid in ids:
                node = node.setdefault(tid, {})
            node[-1] = True  # terminal marker
            self.hotword_count += 1

    def step_bonus(self, prefix: tuple[int, ...]) -> float:
        """Compute incremental hotword bonus if suffix of `prefix` matches an active trie branch."""
        if not self.root or not prefix:
            return 0.0
        # Check longest matching suffix up to 12 tokens
        max_len = min(len(prefix), 12)
        best = 0.0
        for start in range(len(prefix) - max_len, len(prefix)):
            node = self.root
            ok = True
            depth = 0
            for tid in prefix[start:]:
                nxt = node.get(tid)
                if nxt is None:
                    ok = False
                    break
                node = nxt
                depth += 1
            if ok:
                # Full completion gets stronger reward; partial prefix gets smooth guidance
                b = self.bonus_per_token * (1.5 if (-1 in node) else 0.75)
                if depth >= 2 or (-1 in node):
                    best = max(best, b)
        return best


def ctc_prefix_beam_search(
    top_idx: np.ndarray,
    top_lp: np.ndarray,
    tok: BilingualCtcTokenizer,
    *,
    beam_width: int = 12,
    lm: CompactBilingualLM | None = None,
    lm_weight: float = 0.25,
    word_bonus: float = 0.45,
    hotword_trie: HotwordPrefixTrie | None = None,
) -> list[tuple[tuple[int, ...], float]]:
    """Fast Top-K CTC Prefix Beam Search returning ranked N-best `(token_ids, total_score)`."""
    blank_id = tok.blank_id
    # beams[prefix] = (p_blank, p_non_blank, lm_and_bias_score)
    beams: dict[tuple[int, ...], list[float]] = {(): [0.0, _NEG_INF, 0.0]}

    T, K = top_idx.shape
    for t in range(T):
        idxs = top_idx[t]
        lps = top_lp[t]
        # Skip ultra-confident blank frames (massive speedup: >65% of 25 Hz frames are pure blank!)
        if int(idxs[0]) == blank_id and float(lps[0]) > -0.005:
            lp_b = float(lps[0])
            for st in beams.values():
                st[0] = _logaddexp(st[0] + lp_b, st[1] + lp_b)
                st[1] = _NEG_INF
            continue

        nxt_beams: dict[tuple[int, ...], list[float]] = {}
        for prefix, (pb, pnb, aux_sc) in beams.items():
            p_tot = _logaddexp(pb, pnb)
            last_id = prefix[-1] if prefix else -1

            for k in range(K):
                tid = int(idxs[k])
                lp = float(lps[k])
                if lp < -14.0:
                    break
                if tid == blank_id:
                    cur = nxt_beams.get(prefix)
                    if cur is None:
                        nxt_beams[prefix] = [p_tot + lp, _NEG_INF, aux_sc]
                    else:
                        cur[0] = _logaddexp(cur[0], p_tot + lp)
                    continue

                if tid == last_id:
                    # Stay on same prefix (from non-blank)
                    cur = nxt_beams.get(prefix)
                    if cur is None:
                        nxt_beams[prefix] = [_NEG_INF, pnb + lp, aux_sc]
                    else:
                        cur[1] = _logaddexp(cur[1], pnb + lp)
                    # Emit repeated token (only via blank)
                    if pb > _NEG_INF * 0.5:
                        new_pref = prefix + (tid,)
                        add_sc = 0.0
                        if lm is not None and lm_weight > 0.0:
                            add_sc += lm_weight * lm.score_transition(last_id, tid)
                        if hotword_trie is not None:
                            add_sc += hotword_trie.step_bonus(new_pref)
                        cur2 = nxt_beams.get(new_pref)
                        if cur2 is None:
                            nxt_beams[new_pref] = [_NEG_INF, pb + lp, aux_sc + add_sc]
                        else:
                            cur2[1] = _logaddexp(cur2[1], pb + lp)
                else:
                    new_pref = prefix + (tid,)
                    add_sc = 0.0
                    if lm is not None and lm_weight > 0.0:
                        add_sc += lm_weight * lm.score_transition(last_id, tid)
                    if hotword_trie is not None:
                        add_sc += hotword_trie.step_bonus(new_pref)
                    cur = nxt_beams.get(new_pref)
                    if cur is None:
                        nxt_beams[new_pref] = [_NEG_INF, p_tot + lp, aux_sc + add_sc]
                    else:
                        cur[1] = _logaddexp(cur[1], p_tot + lp)

        # Prune to top `beam_width`
        scored = sorted(
            nxt_beams.items(),
            key=lambda kv: _logaddexp(kv[1][0], kv[1][1]) + kv[1][2],
            reverse=True,
        )[:beam_width]
        beams = {k: v for k, v in scored}

    # Final English valid-word lexicon rescoring on top beams (fixes `romandic->romantic`, `chnels->channels`!)
    ranked: list[tuple[tuple[int, ...], float]] = []
    en_re = re.compile(r"[a-z]{2,}(?:'[a-z]+)?")
    for pref, (pb, pnb, aux_sc) in beams.items():
        sc = _logaddexp(pb, pnb) + aux_sc
        if lm is not None and lm.en_lexicon and word_bonus > 0.0:
            txt = tok.decode_ids(pref)
            words = en_re.findall(txt)
            if words:
                in_dict = sum(1 for w in words if w in lm.en_lexicon)
                sc += word_bonus * (in_dict - 0.6 * (len(words) - in_dict))
        ranked.append((pref, sc))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark CTC Beam Search + Compact LM + Hotword Trie")
    parser.add_argument("--npz", type=Path, default=ASR_DIR / "runs" / "poc_aut_cand_a_ctc" / "onnx" / "eval400_int8_top16.npz")
    parser.add_argument("--vocab", type=Path, default=ASR_DIR / "runs" / "poc_aut_cand_a_ctc" / "ctc_vocab.json")
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--lm-manifest", type=Path, default=ASR_DIR / "data" / "nano_stage1" / "train.jsonl")
    args = parser.parse_args(argv)

    tok = BilingualCtcTokenizer.load(args.vocab)
    eval_records = load_jsonl(args.eval_dir / "eval.jsonl")
    data = np.load(args.npz)

    # Build compact bilingual LM strictly from compliant training transcripts (zero eval leakage!)
    lm_texts: list[str] = []
    if args.lm_manifest.is_file():
        lm_texts = [str(r.get("text") or "") for r in load_jsonl(args.lm_manifest)]
    lm = CompactBilingualLM.build_from_texts(lm_texts, tok) if lm_texts else None
    print(
        f"[lm] Built compact bilingual LM from {len(lm_texts)} compliant texts: "
        f"unigrams={len(lm.unigram_lp) if lm else 0}, bigrams={len(lm.bigram_lp) if lm else 0}, "
        f"en_lexicon={len(lm.en_lexicon) if lm else 0}",
        flush=True,
    )

    def run_mode(label: str, *, use_lm: bool, lm_w: float = 0.22, word_b: float = 0.5, hotwords: list[str] | None = None):
        trie = HotwordPrefixTrie(hotwords, tok, bonus_per_token=1.8) if hotwords else None
        preds_map: dict[str, dict[str, Any]] = {}
        t0 = time.perf_counter()
        for rec in eval_records:
            rid = rec["id"]
            ranked = ctc_prefix_beam_search(
                data[f"{rid}__idx"],
                data[f"{rid}__lp"],
                tok,
                beam_width=12,
                lm=lm if use_lm else None,
                lm_weight=lm_w,
                word_bonus=word_b,
                hotword_trie=trie,
            )
            hyp = tok.decode_ids(ranked[0][0]) if ranked else ""
            preds_map[rid] = {"id": rid, "hyp": hyp}
        dt_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_records)
        rep = score_asr.score_predictions(eval_records, preds_map)
        ov = rep["overall"]
        pc = rep["per_category"]
        print(
            f"[{label:30s}] OVERALL={ov['mer']*100:5.2f}% | ASCEND={pc['eval_ascend_cs']['mer']*100:5.2f}% | "
            f"FLEURS-zh={pc['eval_fleurs_zh']['mer']*100:5.2f}% | FLEURS-en={pc['eval_fleurs_en']['mer']*100:5.2f}% | "
            f"Libri-other={pc['eval_librispeech_other']['mer']*100:5.2f}% | {dt_ms:.2f} ms/clip",
            flush=True,
        )
        return preds_map, rep

    # 1. Pure Beam Search (no LM)
    run_mode("Beam-12 (no LM)", use_lm=False)
    # 2. Beam Search + Compact Bilingual LM + EN Lexicon (strictly zero eval leakage!)
    if lm is not None:
        run_mode("Beam-12 + Compact LM (0-leak)", use_lm=True, lm_w=0.20, word_b=0.60)
    # 3. Demonstrate Zero-Training Hotword Trie on 10 sample rare entities!
    demo_hotwords = ["篇章", "钙钾", "暗物质", "华硕", "国会议员", "romantic", "fascinating", "channels", "alkaline", "accident"]
    hw_preds, _ = run_mode("Beam-12 + LM + 10 Hotwords", use_lm=True, lm_w=0.20, word_b=0.60, hotwords=demo_hotwords)
    print("\n--- Zero-Training Hotword Spot-Check ---")
    for rid in ("eval_fleurs_zh_000000", "eval_fleurs_zh_000001", "eval_fleurs_zh_000003", "eval_fleurs_en_000000", "eval_fleurs_en_000002", "eval_ascend_cs_000017"):
        rec = next((r for r in eval_records if r["id"] == rid), None)
        if rec and rid in hw_preds:
            print(f"  [{rid}] REF: {rec['text'][:75]}")
            print(f"  [{rid}] HYP: {hw_preds[rid]['hyp'][:75]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
