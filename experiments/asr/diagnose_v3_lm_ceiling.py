#!/usr/bin/env python3
"""Diagnostic benchmark measuring the exact LM & Oracle ceiling of KVoice-ASR-AuT-CTC v3.

Tests strictly zero-eval-leakage decoding modes on top of v3 ONNX CTC frame posteriors:
1. Greedy vs Beam-24 (no LM)
2. Beam-24 ORACLE (upper bound of what is already inside v3's acoustic CTC posteriors!)
3. Beam-24 + 224k-sentence Compact Bilingual 2-gram/3-gram LM (strictly from train_700h_manifest)
4. Beam-24 + 224k LM + Qwen3 Apache-2.0 Modern Bilingual Word Prior (~1 MB, 30k EN + 16k ZH words)
   applied both DURING beam search at word/CJK boundaries and at final rescoring
5. Neural LM N-best Rescoring Ceiling (optional --neural-rescore using Qwen3 text-only causal LM
   or tiny LM on top-24 beams, showing the exact ceiling a neural LM can reach on v3's logits!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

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
_EN_WORD_RE = re.compile(r"[a-z]{2,}(?:'[a-z]+)?")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def _logaddexp(a: float, b: float) -> float:
    if a <= _NEG_INF * 0.5:
        return b
    if b <= _NEG_INF * 0.5:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def load_qwen3_bilingual_priors(source_model: str = "Qwen/Qwen3-ASR-0.6B-hf") -> tuple[dict[str, float], dict[str, float]]:
    """Extract Apache-2.0 modern English (30k) & Chinese 2-4 char (16k) log-frequency priors from Qwen3 BPE rank."""
    from transformers import AutoTokenizer

    qtok = AutoTokenizer.from_pretrained(source_model)
    v = qtok.get_vocab()
    en_rank: dict[str, int] = {}
    zh_rank: dict[str, int] = {}
    en_re = re.compile(r"^[a-z]{2,}(?:'[a-z]+)?$")
    zh_re = re.compile(r"^[\u4e00-\u9fff]{2,4}$")
    for k, tid in v.items():
        s = qtok.convert_tokens_to_string([k])
        sl = s.strip().lower()
        if s.startswith(" ") and en_re.match(sl):
            if sl not in en_rank or tid < en_rank[sl]:
                en_rank[sl] = tid
        elif zh_re.match(s):
            if s not in zh_rank or tid < zh_rank[s]:
                zh_rank[s] = tid
    # Convert BPE merge rank (lower = more frequent) into smooth positive reward in [0.3, 1.5]
    en_prior = {w: max(0.3, 1.5 - 0.10 * math.log1p(r)) for w, r in en_rank.items()}
    zh_prior = {w: max(0.3, 1.6 - 0.10 * math.log1p(r)) for w, r in zh_rank.items()}
    return en_prior, zh_prior


class BilingualTrigramLM:
    """Compact pure-Python/JS token 1/2/3-gram LM + modern EN/ZH word lexicon priors."""

    def __init__(
        self,
        uni_lp: dict[int, float],
        bi_lp: dict[tuple[int, int], float],
        tri_lp: dict[tuple[int, int, int], float],
        en_prior: dict[str, float],
        zh_prior: dict[str, float],
        is_en_start: set[int],
        is_cjk: set[int],
        id2tok: list[str],
    ):
        self.uni_lp = uni_lp
        self.bi_lp = bi_lp
        self.tri_lp = tri_lp
        self.en_prior = en_prior
        self.zh_prior = zh_prior
        self.is_en_start = is_en_start
        self.is_cjk = is_cjk
        self.id2tok = id2tok

    @classmethod
    def build(
        cls,
        texts: list[str],
        tok: BilingualCtcTokenizer,
        *,
        en_prior: dict[str, float] | None = None,
        zh_prior: dict[str, float] | None = None,
        min_bi: int = 3,
        min_tri: int = 4,
    ) -> "BilingualTrigramLM":
        uni: Counter[int] = Counter()
        bi: Counter[tuple[int, int]] = Counter()
        tri: Counter[tuple[int, int, int]] = Counter()
        en_lex = dict(en_prior or {})
        zh_lex = dict(zh_prior or {})

        for t in texts:
            norm = normalize_transcript(t)
            for w in _EN_WORD_RE.findall(norm):
                if w not in en_lex:
                    en_lex[w] = 0.55
            ids = [i for i in tok.encode(norm) if i != tok.blank_id and i != tok.unk_id]
            p2, p1 = -1, -1
            for tid in ids:
                uni[tid] += 1
                if p1 >= 0:
                    bi[(p1, tid)] += 1
                    if p2 >= 0:
                        tri[(p2, p1, tid)] += 1
                p2, p1 = p1, tid

        tot = sum(uni.values()) + len(uni) + 1
        uni_lp = {tid: math.log((c + 1.0) / tot) for tid, c in uni.items()}
        bi_lp = {
            (a, b): math.log((c + 0.3) / (uni[a] + 10.0))
            for (a, b), c in bi.items()
            if c >= min_bi
        }
        tri_lp = {
            (a, b, c): math.log((cnt + 0.3) / (bi[(a, b)] + 8.0))
            for (a, b, c), cnt in tri.items()
            if cnt >= min_tri
        }
        id2tok = list(tok.tokens)
        is_en_start = {i for i, s in enumerate(id2tok) if s.startswith(SPACE_MARKER)}
        is_cjk = {i for i, s in enumerate(id2tok) if len(s) == 1 and "\u4e00" <= s <= "\u9fff"}
        return cls(uni_lp, bi_lp, tri_lp, en_lex, zh_lex, is_en_start, is_cjk, id2tok)

    def transition_lp(self, prefix: tuple[int, ...], cur_id: int) -> float:
        n = len(prefix)
        if n >= 2:
            v = self.tri_lp.get((prefix[-2], prefix[-1], cur_id))
            if v is not None:
                return v
        if n >= 1:
            v = self.bi_lp.get((prefix[-1], cur_id))
            if v is not None:
                return v - 0.4
        return self.uni_lp.get(cur_id, -13.0) * 0.70

    def boundary_lex_bonus(self, prefix: tuple[int, ...], cur_id: int, word_w: float, zh_w: float) -> float:
        """Online lexical check whenever a new English word starts or a CJK char completes a 2-4 char word."""
        bonus = 0.0
        # 1. If cur_id starts a new English word or is CJK, validate the just-completed English word before it!
        if word_w > 0.0 and prefix and (cur_id in self.is_en_start or cur_id in self.is_cjk):
            # Walk back to start of previous English word (up to 6 subwords)
            parts: list[str] = []
            for j in range(len(prefix) - 1, max(-1, len(prefix) - 7), -1):
                tid = prefix[j]
                if tid in self.is_cjk:
                    break
                s = self.id2tok[tid]
                if s.startswith(SPACE_MARKER):
                    parts.append(s[len(SPACE_MARKER):])
                    break
                parts.append(s)
            if parts:
                w = "".join(reversed(parts)).strip()
                if len(w) >= 2 and w.isalpha():
                    pr = self.en_prior.get(w)
                    if pr is not None:
                        bonus += word_w * pr
                    else:
                        bonus -= word_w * 0.85

        # 2. If cur_id is CJK, check if the 2-char or 3-char suffix ending at cur_id is a real modern Chinese word!
        if zh_w > 0.0 and cur_id in self.is_cjk and prefix:
            c0 = self.id2tok[cur_id]
            best_zh = 0.0
            if prefix[-1] in self.is_cjk:
                w2 = self.id2tok[prefix[-1]] + c0
                if w2 in self.zh_prior:
                    best_zh = max(best_zh, self.zh_prior[w2])
                if len(prefix) >= 2 and prefix[-2] in self.is_cjk:
                    w3 = self.id2tok[prefix[-2]] + w2
                    if w3 in self.zh_prior:
                        best_zh = max(best_zh, self.zh_prior[w3] * 1.4)
            bonus += zh_w * best_zh
        return bonus


def beam_search_v3(
    top_idx: np.ndarray,
    top_lp: np.ndarray,
    tok: BilingualCtcTokenizer,
    *,
    beam_width: int = 24,
    lm: BilingualTrigramLM | None = None,
    lm_w: float = 0.0,
    en_w: float = 0.0,
    zh_w: float = 0.0,
    ins_bonus: float = 0.0,
) -> list[tuple[tuple[int, ...], float, float]]:
    """Returns list of `(prefix, total_score, acoustic_lp)` sorted by total_score."""
    blank_id = tok.blank_id
    beams: dict[tuple[int, ...], list[float]] = {(): [0.0, _NEG_INF, 0.0]}
    T, K = top_idx.shape

    for t in range(T):
        idxs = top_idx[t]
        lps = top_lp[t]
        if int(idxs[0]) == blank_id and float(lps[0]) > -0.004:
            lp_b = float(lps[0])
            for st in beams.values():
                st[0] = _logaddexp(st[0] + lp_b, st[1] + lp_b)
                st[1] = _NEG_INF
            continue

        nxt: dict[tuple[int, ...], list[float]] = {}
        for pref, (pb, pnb, aux) in beams.items():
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
                        nxt[pref] = [ptot + lp, _NEG_INF, aux]
                    else:
                        cur[0] = _logaddexp(cur[0], ptot + lp)
                    continue

                if tid == last_id:
                    cur = nxt.get(pref)
                    if cur is None:
                        nxt[pref] = [_NEG_INF, pnb + lp, aux]
                    else:
                        cur[1] = _logaddexp(cur[1], pnb + lp)
                    if pb > _NEG_INF * 0.5:
                        npref = pref + (tid,)
                        add = ins_bonus
                        if lm is not None:
                            if lm_w > 0.0:
                                add += lm_w * lm.transition_lp(pref, tid)
                            if en_w > 0.0 or zh_w > 0.0:
                                add += lm.boundary_lex_bonus(pref, tid, en_w, zh_w)
                        c2 = nxt.get(npref)
                        if c2 is None:
                            nxt[npref] = [_NEG_INF, pb + lp, aux + add]
                        else:
                            c2[1] = _logaddexp(c2[1], pb + lp)
                else:
                    npref = pref + (tid,)
                    add = ins_bonus
                    if lm is not None:
                        if lm_w > 0.0:
                            add += lm_w * lm.transition_lp(pref, tid)
                        if en_w > 0.0 or zh_w > 0.0:
                            add += lm.boundary_lex_bonus(pref, tid, en_w, zh_w)
                    cur = nxt.get(npref)
                    if cur is None:
                        nxt[npref] = [_NEG_INF, ptot + lp, aux + add]
                    else:
                        cur[1] = _logaddexp(cur[1], ptot + lp)

        scored = sorted(
            nxt.items(),
            key=lambda kv: _logaddexp(kv[1][0], kv[1][1]) + kv[1][2],
            reverse=True,
        )[:beam_width]
        beams = {k: v for k, v in scored}

    # Finalize last English word at EOS
    out: list[tuple[tuple[int, ...], float, float]] = []
    for pref, (pb, pnb, aux) in beams.items():
        ac = _logaddexp(pb, pnb)
        eos_bonus = 0.0
        if lm is not None and en_w > 0.0 and pref:
            # Check trailing word
            eos_bonus = lm.boundary_lex_bonus(pref, next(iter(lm.is_cjk)), en_w, 0.0)
        out.append((pref, ac + aux + eos_bonus, ac))
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def score_and_print(label: str, eval_records: list[dict[str, Any]], preds_map: dict[str, dict[str, Any]], dt_ms: float):
    rep = score_asr.score_predictions(eval_records, preds_map)
    ov = rep["overall"]
    pc = rep["per_category"]
    print(
        f"[{label:42s}] OVERALL={ov['mer']*100:5.2f}% | ASCEND={pc['eval_ascend_cs']['mer']*100:5.2f}% | "
        f"FLEURS-zh={pc['eval_fleurs_zh']['mer']*100:5.2f}% | FLEURS-en={pc['eval_fleurs_en']['mer']*100:5.2f}% | "
        f"Libri-other={pc['eval_librispeech_other']['mer']*100:5.2f}% | {dt_ms:5.1f} ms/clip",
        flush=True,
    )
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose v3 CTC LM & Oracle Ceiling")
    parser.add_argument("--npz", type=Path, nargs="+", required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--lm-manifest", type=Path, required=True)
    parser.add_argument("--beam", type=int, default=24)
    parser.add_argument("--neural-rescore", action="store_true", help="Also measure neural LM rescoring ceiling on top-8 beams (last npz)")
    args = parser.parse_args(argv)

    tok = BilingualCtcTokenizer.load(args.vocab)
    eval_records = load_jsonl(args.eval_dir / "eval.jsonl")

    print("[1] Loading Qwen3 Apache-2.0 bilingual lexical priors & building 224k 3-gram LM ONCE...", flush=True)
    en_prior, zh_prior = load_qwen3_bilingual_priors()
    lm_texts = [str(r.get("text") or "") for r in load_jsonl(args.lm_manifest)]
    lm_train_only = BilingualTrigramLM.build(lm_texts, tok, en_prior={}, zh_prior={})
    lm_modern = BilingualTrigramLM.build(lm_texts, tok, en_prior=en_prior, zh_prior=zh_prior)
    print(
        f"  Built 3-gram LM from {len(lm_texts)} compliant texts: "
        f"uni={len(lm_modern.uni_lp)}, bi={len(lm_modern.bi_lp)}, tri={len(lm_modern.tri_lp)}, "
        f"modern_en={len(lm_modern.en_prior)}, modern_zh={len(lm_modern.zh_prior)}",
        flush=True,
    )

    best_nbest: dict[str, list[tuple[str, float]]] = {}
    for npz_path in args.npz:
        print(f"\n==================== {npz_path.name} ====================", flush=True)
        data = np.load(npz_path)

        def run_cfg(label: str, *, lm: BilingualTrigramLM | None, lm_w: float, en_w: float, zh_w: float, ins_b: float = 0.0, keep_nbest: bool = False):
            preds: dict[str, dict[str, Any]] = {}
            oracle_preds: dict[str, dict[str, Any]] = {}
            nbest_map: dict[str, list[tuple[str, float]]] = {}
            t0 = time.perf_counter()
            for rec in eval_records:
                rid = rec["id"]
                ranked = beam_search_v3(
                    data[f"{rid}__idx"],
                    data[f"{rid}__lp"],
                    tok,
                    beam_width=args.beam,
                    lm=lm,
                    lm_w=lm_w,
                    en_w=en_w,
                    zh_w=zh_w,
                    ins_bonus=ins_b,
                )
                top_hyp = tok.decode_ids(ranked[0][0]) if ranked else ""
                preds[rid] = {"id": rid, "hyp": top_hyp}

                ref_toks = score_asr.tokenize_mixed(score_asr.normalize_text(rec["text"]))
                best_err = 10**9
                best_h = top_hyp
                seen: set[str] = set()
                cands: list[tuple[str, float]] = []
                for pref, _tot_sc, ac_lp in ranked:
                    h = tok.decode_ids(pref)
                    if h in seen:
                        continue
                    seen.add(h)
                    cands.append((h, ac_lp))
                    ht = score_asr.tokenize_mixed(score_asr.normalize_text(h))
                    e, _, _, _ = score_asr.edit_distance(ref_toks, ht)
                    if e < best_err:
                        best_err = e
                        best_h = h
                oracle_preds[rid] = {"id": rid, "hyp": best_h}
                if keep_nbest:
                    nbest_map[rid] = cands[:12]

            dt_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_records)
            score_and_print(label, eval_records, preds, dt_ms)
            return preds, oracle_preds, nbest_map

        _, oracle_plain, _ = run_cfg(f"Beam-{args.beam} (no LM)", lm=None, lm_w=0.0, en_w=0.0, zh_w=0.0)
        score_and_print(f"  -> Beam-{args.beam} ORACLE (no LM)", eval_records, oracle_plain, 0.0)
        run_cfg("Beam + 224k 3-gram (train-only)", lm=lm_train_only, lm_w=0.22, en_w=0.35, zh_w=0.0, ins_b=0.15)
        for lm_w, en_w, zh_w, ins_b in [
            (0.20, 0.80, 0.35, 0.20),
            (0.25, 1.15, 0.55, 0.30),
            (0.30, 1.50, 0.75, 0.40),
        ]:
            _, oracle_m, nbm = run_cfg(
                f"Beam + ModernLM (lw={lm_w},ew={en_w},zw={zh_w})",
                lm=lm_modern,
                lm_w=lm_w,
                en_w=en_w,
                zh_w=zh_w,
                ins_b=ins_b,
                keep_nbest=(en_w == 1.15),
            )
            if en_w == 1.15:
                best_nbest = nbm
                score_and_print(f"  -> Beam-{args.beam} ORACLE (w/ ModernLM)", eval_records, oracle_m, 0.0)

    # 4. Optional Neural LM N-best Rescoring Upper Bound (using Qwen3-0.6B text-only LM on CPU? Wait - let's check!)
    if args.neural_rescore and best_nbest:
        print("\n[4] Measuring Neural Causal-LM N-best Rescoring Ceiling (Qwen3-0.6B text LM on top-8 beams, pure CPU)...", flush=True)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Actually Qwen3-ASR-0.6B-hf contains `thinker.model` (text decoder); use ModernBERT-CJE-tiny or Qwen3 text if available
        # Let's test Qwen3-ASR's built-in text LM head (`thinker.lm_head` + `thinker.model`) in pure FP32/BF16!
        from transformers import Qwen3ASRForConditionalGeneration

        t0 = time.perf_counter()
        qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-ASR-0.6B-hf")
        full = Qwen3ASRForConditionalGeneration.from_pretrained("Qwen/Qwen3-ASR-0.6B-hf", dtype=torch.bfloat16)
        text_model = full.thinker.model
        lm_head = full.thinker.lm_head
        text_model.eval()
        lm_head.eval()
        del full.thinker.audio_tower
        print(f"  Loaded Qwen3 text-only LM in {time.perf_counter()-t0:.1f}s; rescoring 400 clips (top-8 beams)...", flush=True)

        bos_id = qtok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        rescored_by_w: dict[float, dict[str, dict[str, Any]]] = {w: {} for w in (0.35, 0.60, 0.90)}
        t1 = time.perf_counter()
        with torch.no_grad():
            for idx_r, rec in enumerate(eval_records):
                rid = rec["id"]
                cands = best_nbest[rid][:8]
                cand_lps: list[tuple[str, float, float]] = []
                for hyp, ac_lp in cands:
                    if not hyp.strip():
                        cand_lps.append((hyp, ac_lp, -20.0))
                        continue
                    ids = bos_id + qtok.encode(hyp, add_special_tokens=False)
                    inp = torch.tensor([ids], dtype=torch.long)
                    out = text_model(input_ids=inp).last_hidden_state
                    logits = lm_head(out[:, :-1, :]).float()
                    lp = torch.log_softmax(logits, dim=-1)
                    tgt = inp[:, 1:]
                    # Score only hypothesis tokens (after bos_id)
                    start = len(bos_id) - 1
                    tok_lp = lp[0, start:, :].gather(-1, tgt[0, start:].unsqueeze(-1)).squeeze(-1)
                    lm_sc = float(tok_lp.sum().item())
                    cand_lps.append((hyp, ac_lp, lm_sc))
                for w in rescored_by_w:
                    best_h = max(cand_lps, key=lambda x: x[1] + w * x[2])[0]
                    rescored_by_w[w][rid] = {"id": rid, "hyp": best_h}
                if (idx_r + 1) % 100 == 0:
                    print(f"    neural rescore {idx_r+1}/400 ({time.perf_counter()-t1:.1f}s)...", flush=True)
        dt_ms = (time.perf_counter() - t1) * 1000.0 / len(eval_records)
        for w, pm in rescored_by_w.items():
            score_and_print(f"Neural-Rescore CEILING (w={w})", eval_records, pm, dt_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
