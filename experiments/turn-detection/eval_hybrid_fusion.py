"""Leak-free empirical benchmark of A1 (SelINT8, 10.06 MB) + B1 (h256 FP32, 3.31 MB) Hybrid Fusion.

Evaluates 3 strictly causal fusion architectures (ALL hyperparameters locked strictly on DEV only!):
  - F1 (Weighted Fusion):      p_fused = w * p_A1 + (1 - w) * p_B1 at probe timestamps
  - F2 (Fast-Slow Cascade):    B1 streams continuously; skips A1 when p_B1 <= t_low (continue)
                               or p_B1 >= t_high (fast-path end); calls A1 ONLY in gray zone!
  - F3 (Dual-Confirm Gate):    Triggers early endpoint ONLY when BOTH p_A1 >= thr_a AND p_B1 >= thr_b.

Compares standalone A0, A1-Assistant SelINT8, B1-3.0 h256 FP32, and Hybrid F1/F2/F3 across:
  1. 463 strict same-speaker hard pairs (zh / en / zh-en + AISHELL-4 / ASCEND / AMI)
  2. External human-AI dialogue (`ext_smart_turn_test`: overall / zh / en)
  3. Scorecard 1: KBot 1-on-1 Close-Talk (`ASCEND`) + `KBot-rhythm-replay` (complete/incomplete/correction/dual-cmd)
  4. Scorecard 2: 26-session Conference-Room `SAFE` (barge-in, model-only BR, mean wait, early end, A1 skip rate)
  5. Behavioral Counterfactual Robustness (`CF_EVAL`: Gaussian pos/neg shift + zero-speech pause_only)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from evaluate import (
    align_waveform_for_route_b_exact_cutoff,
    eval_true_dual_command_replay,
    load_bundle_audio,
    precompute_clip_features,
    precompute_hard_features,
    precompute_route_a_features,
    replace_segment_per_chunk_gaussian,
)
from kvoice_td.baselines import RouteBOnnxScorer, SileroFrameVad, SmartTurnOnnxScorer
from kvoice_td.common import (
    ARTIFACTS_DIR,
    CACHE_DIR,
    DATA_DIR,
    MODELS_DIR,
    ensure_dirs,
    load_config,
    read_jsonl,
    set_seed,
    write_json,
)
from kvoice_td.features import ROUTE_B_FRAME, RouteAFeatureExtractor, SR
from kvoice_td.metrics import (
    PauseEvalItem,
    aggregate_metrics,
    binary_diagnostics,
    bootstrap_ci_by_session,
    select_joint_early_endpoint_policy,
    simulate_policy_on_item,
    val_or,
)


def _b1_prob_at_delay(b_item: PauseEvalItem, delay_ms: float) -> float:
    if not b_item.stream_delays_ms or not b_item.stream_probs:
        return 0.0
    # Latest causal streaming frame whose delay <= delay_ms (or first frame if all > delay_ms)
    chosen = b_item.stream_probs[0]
    for d, p in zip(b_item.stream_delays_ms, b_item.stream_probs):
        if d <= delay_ms + 10.0:
            chosen = p
        else:
            break
    return float(chosen)


def _run_a1_feat(scorer: SmartTurnOnnxScorer, feat: np.ndarray, audio_through_ms: float) -> tuple[float, float]:
    t0 = time.perf_counter()
    inp = feat.astype(np.float32) if feat.ndim == 3 else np.expand_dims(feat, axis=0).astype(np.float32)
    out = scorer.session.run(None, {scorer.input_name: inp})[0]
    p_end = float(np.asarray(out).reshape(-1)[0])
    return p_end, (time.perf_counter() - t0) * 1000.0


def _score_route_a_cached(
    scorer: SmartTurnOnnxScorer,
    rows: list[dict[str, Any]],
    feat_cache: dict[tuple[str, int], np.ndarray],
    probe_delays: list[int],
    mean_fe_ms: float,
) -> list[PauseEvalItem]:
    items: list[PauseEvalItem] = []
    for r in rows:
        sid = r["sample_id"]
        p_map, l_map = {}, {}
        for d in probe_delays:
            k = (sid, d)
            if k in feat_cache:
                p_end, lat_ms = _run_a1_feat(scorer, feat_cache[k], float(r["speech_end_ms"]) + d)
                p_map[d] = p_end
                l_map[d] = lat_ms + mean_fe_ms
        items.append(PauseEvalItem(
            sid, r.get("turn_id", sid), r.get("raw_session_id", r["session_id"]),
            r.get("raw_speaker_id", r["speaker_group"]), r["language"], r["scenario"],
            bool(r["is_turn_end"]), float(r["speech_end_ms"]), float(r["pause_duration_ms"]),
            p_map, l_map, vad_lag_ms=32.0,
        ))
    return items


def _score_route_b_rows(scorer: RouteBOnnxScorer, rows: list[dict[str, Any]]) -> list[PauseEvalItem]:
    items: list[PauseEvalItem] = []
    for r in rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        sp_ms = float(r["speech_end_ms"])
        p_dur = float(r["pause_duration_ms"])
        max_ms = min(len(wav) / SR * 1000.0, sp_ms + min(p_dur, 1500.0) + 40.0)
        n_steps = max(1, int(max_ms / 20.0))
        w_cut = wav[: n_steps * ROUTE_B_FRAME]
        if len(w_cut) < n_steps * ROUTE_B_FRAME:
            w_cut = np.pad(w_cut, (0, n_steps * ROUTE_B_FRAME - len(w_cut)))
        t_ms, probs, lats = scorer.run_stream(w_cut)
        ds, ps = [], []
        for tm, pr in zip(t_ms, probs):
            d = float(tm - sp_ms)
            if d >= 0.0:
                ds.append(d)
                ps.append(float(pr))
        items.append(PauseEvalItem(
            r["sample_id"], r.get("turn_id", r["sample_id"]), r.get("raw_session_id", r["session_id"]),
            r.get("raw_speaker_id", r["speaker_group"]), r["language"], r["scenario"],
            bool(r["is_turn_end"]), sp_ms, p_dur, {}, {}, ds, ps,
            float(np.median(lats)) if lats else 0.0, vad_lag_ms=32.0,
        ))
    return items


def build_weighted_items(a_items: list[PauseEvalItem], b_items: list[PauseEvalItem], w_a: float) -> list[PauseEvalItem]:
    out: list[PauseEvalItem] = []
    for ai, bi in zip(a_items, b_items):
        p_map, l_map = {}, {}
        for d, pa in ai.probe_probs.items():
            pb = _b1_prob_at_delay(bi, float(d))
            p_map[d] = w_a * pa + (1.0 - w_a) * pb
            l_map[d] = ai.probe_latencies_ms[d]
        out.append(PauseEvalItem(
            ai.sample_id, ai.turn_id, ai.session_id, ai.speaker_group, ai.language, ai.scenario,
            ai.is_turn_end, ai.speech_end_ms, ai.pause_duration_ms, p_map, l_map, vad_lag_ms=32.0,
        ))
    return out


def simulate_cascade_item(
    ai: PauseEvalItem,
    bi: PauseEvalItem,
    min_silence_ms: float,
    max_wait_ms: float,
    t_low: float,
    t_high: float,
    w_a: float,
    thr_fused: float,
) -> dict[str, Any]:
    """Strictly causal Fast-Slow Cascade: B1 streams continuously; wakes A1 ONLY when t_low < p_B1 < t_high."""
    user_resume_ms = float("inf") if ai.is_turn_end else float(ai.pause_duration_ms)
    fallback_ms = float(max_wait_ms) + float(ai.vad_lag_ms)
    decision_ms: float | None = None
    triggered_by = "none"
    a1_calls = 0
    probes = sorted(d for d in ai.probe_probs.keys() if d >= min_silence_ms)
    for d in probes:
        if d >= user_resume_ms:
            break
        pb = _b1_prob_at_delay(bi, float(d))
        b_avail = float(d) + float(ai.vad_lag_ms) + float(bi.stream_step_overhead_ms)
        if b_avail >= fallback_ms:
            break
        if pb >= t_high:
            # Fast-path B1 high-confidence endpoint (0 A1 call!)
            if b_avail < user_resume_ms:
                decision_ms = b_avail
                triggered_by = "model"
            break
        if pb <= t_low:
            # Fast-path B1 high-confidence mid-turn veto (0 A1 call!)
            continue
        # Gray zone -> wake A1 judge!
        a1_calls += 1
        pa = ai.probe_probs[d]
        a_avail = float(d) + float(ai.vad_lag_ms) + float(ai.probe_latencies_ms.get(d, 0.0))
        if a_avail >= fallback_ms:
            break
        if (w_a * pa + (1.0 - w_a) * pb) >= thr_fused:
            if a_avail < user_resume_ms:
                decision_ms = a_avail
                triggered_by = "model"
            break

    if decision_ms is None and fallback_ms < user_resume_ms:
        decision_ms = fallback_ms
        triggered_by = "timer_fallback"

    fired = decision_ms is not None
    return {
        "sample_id": ai.sample_id, "turn_id": ai.turn_id, "session_id": ai.session_id,
        "language": ai.language, "scenario": ai.scenario, "is_turn_end": ai.is_turn_end,
        "fired": fired, "barge_in": (not ai.is_turn_end) and fired,
        "early_endpoint": ai.is_turn_end and (triggered_by == "model"),
        "stale_discarded": 0, "missed_end": ai.is_turn_end and (triggered_by != "model"),
        "timed_out": triggered_by == "timer_fallback", "triggered_by": triggered_by,
        "latency_ms": decision_ms if (ai.is_turn_end and decision_ms is not None) else None,
        "false_merged": None, "model_calls": a1_calls,
    }


def simulate_and_gate_item(
    ai: PauseEvalItem,
    bi: PauseEvalItem,
    min_silence_ms: float,
    max_wait_ms: float,
    thr_a: float,
    thr_b: float,
) -> dict[str, Any]:
    """Dual-Confirmation Gate: requires BOTH p_A1 >= thr_a AND p_B1 >= thr_b (skips A1 if p_B1 < thr_b!)."""
    user_resume_ms = float("inf") if ai.is_turn_end else float(ai.pause_duration_ms)
    fallback_ms = float(max_wait_ms) + float(ai.vad_lag_ms)
    decision_ms: float | None = None
    triggered_by = "none"
    a1_calls = 0
    probes = sorted(d for d in ai.probe_probs.keys() if d >= min_silence_ms)
    for d in probes:
        if d >= user_resume_ms:
            break
        pb = _b1_prob_at_delay(bi, float(d))
        if pb < thr_b:
            continue  # B1 veto -> skip waking A1!
        a1_calls += 1
        pa = ai.probe_probs[d]
        a_avail = float(d) + float(ai.vad_lag_ms) + float(ai.probe_latencies_ms.get(d, 0.0))
        if a_avail >= fallback_ms:
            break
        if pa >= thr_a:
            if a_avail < user_resume_ms:
                decision_ms = a_avail
                triggered_by = "model"
            break
    if decision_ms is None and fallback_ms < user_resume_ms:
        decision_ms = fallback_ms
        triggered_by = "timer_fallback"
    fired = decision_ms is not None
    return {
        "sample_id": ai.sample_id, "turn_id": ai.turn_id, "session_id": ai.session_id,
        "language": ai.language, "scenario": ai.scenario, "is_turn_end": ai.is_turn_end,
        "fired": fired, "barge_in": (not ai.is_turn_end) and fired,
        "early_endpoint": ai.is_turn_end and (triggered_by == "model"),
        "stale_discarded": 0, "missed_end": ai.is_turn_end and (triggered_by != "model"),
        "timed_out": triggered_by == "timer_fallback", "triggered_by": triggered_by,
        "latency_ms": decision_ms if (ai.is_turn_end and decision_ms is not None) else None,
        "false_merged": None, "model_calls": a1_calls,
    }


class HybridDualCommandScorer:
    """Thin adapter so `eval_true_dual_command_replay` can run Hybrid F1/F2/F3 causally on real dual-command WAVs!"""

    def __init__(self, a_sc: SmartTurnOnnxScorer, b_sc: RouteBOnnxScorer, mode: str, params: dict[str, Any]):
        self.a_sc = a_sc
        self.b_sc = b_sc
        self.mode = mode
        self.params = params

    def score_prefix(self, wav_prefix: np.ndarray, audio_through_ms: float) -> Any:
        from kvoice_td.baselines import TurnScore
        t0 = time.perf_counter()
        w_al, _ = align_waveform_for_route_b_exact_cutoff(wav_prefix)
        _, bps, _ = self.b_sc.run_stream(w_al)
        pb = float(bps[-1]) if len(bps) else 0.0
        if self.mode == "weighted":
            pa = self.a_sc.score_prefix(wav_prefix, audio_through_ms).p_end
            w = float(self.params["w_a"])
            p = w * pa + (1.0 - w) * pb
        elif self.mode == "cascade":
            if pb >= float(self.params["t_high"]):
                p = 1.0
            elif pb <= float(self.params["t_low"]):
                p = 0.0
            else:
                pa = self.a_sc.score_prefix(wav_prefix, audio_through_ms).p_end
                w = float(self.params["w_a"])
                p = w * pa + (1.0 - w) * pb
        else:  # and_gate
            if pb < float(self.params["thr_b"]):
                p = 0.0
            else:
                pa = self.a_sc.score_prefix(wav_prefix, audio_through_ms).p_end
                p = pa if pa >= float(self.params["thr_a"]) else 0.0
        return TurnScore(f"hybrid_{self.mode}", audio_through_ms, float(p), (time.perf_counter() - t0) * 1000.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free empirical benchmark of A1 + B1 Hybrid Fusion")
    parser.add_argument("--a1-onnx", type=str, default=None, help="Path to Route A ONNX (defaults to Phase 3.5 SelINT8)")
    parser.add_argument("--b1-onnx", type=str, default=None, help="Path to Route B ONNX (defaults to Phase 3.0 h256 FP32)")
    parser.add_argument("--out-name", type=str, default="hybrid_fusion_report.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ensure_dirs()
    cfg = load_config()
    set_seed(cfg["experiment"]["seed"])

    d_dir = DATA_DIR / "phase3_0"
    dev_rows = read_jsonl(d_dir / "dev_real_pauses.jsonl")
    eval_rows = read_jsonl(d_dir / "eval_real_pauses.jsonl")
    strict_hard = read_jsonl(d_dir / "eval_hard_strict_same_speaker.jsonl")
    ext_rows = read_jsonl(d_dir / "ext_smart_turn_test.jsonl")
    cmds, parts, _, _ = load_bundle_audio(CACHE_DIR / "replay_bundle")
    probe_delays = cfg["route_a"]["pause_eval_points_ms"]
    vad = SileroFrameVad(MODELS_DIR / "baselines/silero-vad.onnx", threads=1)

    a1_path = Path(args.a1_onnx) if args.a1_onnx else (MODELS_DIR / "exports/phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst-int8-dyn.onnx")
    b1_path = Path(args.b1_onnx) if args.b1_onnx else (MODELS_DIR / "exports/phase3_0/kvoice-b1-30-h256-phase3_0/kvoice-b1-30-h256-phase3_0-step-fp32.onnx")
    a0_path = MODELS_DIR / "baselines/smart-turn-v3.2-cpu.onnx"

    a1_sc = SmartTurnOnnxScorer(a1_path, "a1_asst_sel_int8", threads=1)
    b1_sc = RouteBOnnxScorer(b1_path, "b1_30_h256_fp32", threads=1)
    a0_sc = SmartTurnOnnxScorer(a0_path, "a0_smart_turn", threads=1)

    t0 = time.perf_counter()
    print("[hybrid] Precomputing Whisper features once...", flush=True)
    fe = RouteAFeatureExtractor(chunk_length=cfg["route_a"]["window_seconds"])
    dev_a_cache, mean_fe_ms, _ = precompute_route_a_features(dev_rows, probe_delays, fe)
    eval_a_cache, _, _ = precompute_route_a_features(eval_rows, probe_delays, fe)
    hard_a_cache = precompute_hard_features(strict_hard, fe)
    ext_a_cache = precompute_clip_features(ext_rows, fe)

    print("[hybrid] Scoring DEV & EVAL once with A1 SelINT8 (10.06 MB) and B1 h256 FP32 (3.31 MB)...", flush=True)
    dev_a1 = _score_route_a_cached(a1_sc, dev_rows, dev_a_cache, probe_delays, mean_fe_ms)
    eval_a1 = _score_route_a_cached(a1_sc, eval_rows, eval_a_cache, probe_delays, mean_fe_ms)
    dev_b1 = _score_route_b_rows(b1_sc, dev_rows)
    eval_b1 = _score_route_b_rows(b1_sc, eval_rows)
    print(f"[hybrid] Base DEV/EVAL scoring finished in {time.perf_counter() - t0:.1f}s!", flush=True)

    # 1. Strict Same-Speaker Hard Set (463 pairs) & External Smart-Turn Test: score ONCE with A1 & B1!
    print("[hybrid] Scoring 463 strict hard pairs & ext_smart_turn_test...", flush=True)
    hard_a1_p, hard_b1_p = [], []
    for r in strict_hard:
        sid = r["hard_sample_id"]
        pa, _ = _run_a1_feat(a1_sc, hard_a_cache[sid], 0.0)
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        cut = min(len(wav), int(round((float(r["speech_end_ms"]) + float(r["matched_probe_ms"])) * SR / 1000.0)))
        w_al, _ = align_waveform_for_route_b_exact_cutoff(wav[:cut])
        _, bps, _ = b1_sc.run_stream(w_al)
        pb = float(bps[-1]) if len(bps) else 0.0
        hard_a1_p.append(pa)
        hard_b1_p.append(pb)

    ext_a1_p, ext_b1_p = [], []
    for r in ext_rows:
        sid = r["sample_id"]
        pa, _ = _run_a1_feat(a1_sc, ext_a_cache[sid], 0.0)
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        w_al, _ = align_waveform_for_route_b_exact_cutoff(wav)
        _, bps, _ = b1_sc.run_stream(w_al)
        pb = float(bps[-1]) if len(bps) else 0.0
        ext_a1_p.append(pa)
        ext_b1_p.append(pb)

    def _hard_metrics(probs: list[float]) -> dict[str, Any]:
        y = np.asarray([1 if r["is_turn_end"] else 0 for r in strict_hard], dtype=np.int64)
        p = np.asarray(probs, dtype=np.float64)
        def _sl(idxs: list[int]) -> dict[str, Any]:
            d = binary_diagnostics(p[idxs], y[idxs], 0.5)
            by_pair: dict[str, dict[int, float]] = {}
            for i in idxs:
                by_pair.setdefault(strict_hard[i]["matched_pair_id"], {})[int(y[i])] = float(p[i])
            vp = [(v[1], v[0]) for v in by_pair.values() if 0 in v and 1 in v]
            pacc = sum(1.0 if p1 > p0 else (0.5 if p1 == p0 else 0.0) for p1, p0 in vp) / max(len(vp), 1)
            return {"roc_auc": d["roc_auc"], "pair_acc": round(pacc, 4)}
        all_idx = list(range(len(strict_hard)))
        return {
            "overall": _sl(all_idx),
            "by_language": {lg: _sl([i for i in all_idx if strict_hard[i]["language"] == lg]) for lg in ("zh", "en", "zh-en")},
            "by_source": {s: _sl([i for i in all_idx if strict_hard[i]["source"] == s]) for s in sorted({r["source"] for r in strict_hard})},
        }

    def _ext_metrics(probs: list[float]) -> dict[str, Any]:
        y = np.asarray([1 if r["is_turn_end"] else 0 for r in ext_rows], dtype=np.int64)
        p = np.asarray(probs, dtype=np.float64)
        out = {"overall": binary_diagnostics(p, y, 0.5)["roc_auc"]}
        for lg in ("zh", "en"):
            ix = [i for i, r in enumerate(ext_rows) if r["language"] == lg]
            if ix:
                out[lg] = binary_diagnostics(p[ix], y[ix], 0.5)["roc_auc"]
        return out

    # Sweep fusion weights ONLY on DEV to pick optimal `w_a` (NEVER tune on EVAL!)
    # Check DEV clip AUC / DEV SAFE policy across w_a in [0.3, 0.4, 0.5, 0.6, 0.7]
    dev_src_map = {r["sample_id"]: r["source"] for r in dev_rows}
    eval_src_map = {r["sample_id"]: r["source"] for r in eval_rows}

    def _lock_f1_on_dev(
        da: list[PauseEvalItem], db: list[PauseEvalItem],
        target_br: float, max_per_lang_br: float | None, max_model_br: float, max_per_lang_mbr: float | None,
        min_sils: list[float], max_waits: list[float],
    ) -> dict[str, Any]:
        best = None
        for w_a in (0.35, 0.50, 0.60, 0.70):
            df = build_weighted_items(da, db, w_a)
            pol = select_joint_early_endpoint_policy(
                df, target_barge_in=target_br, min_silence_candidates_ms=min_sils,
                max_wait_candidates_ms=max_waits, objective="p95_first",
                max_per_lang_barge_in=max_per_lang_br, max_model_barge_in=max_model_br,
                max_per_lang_model_barge_in=max_per_lang_mbr,
            )
            pol["w_a"] = w_a
            key = (pol["dev_metrics"]["latency_p95_ms"], pol["dev_metrics"]["mean_wait_ms"], pol["dev_metrics"]["latency_p50_ms"])
            if pol.get("reachable") and (best is None or key < best[0]):
                best = (key, pol)
        return best[1] if best else {"reachable": False}

    # --- Lock F1 (Weighted Fusion) on 26-session DEV (SAFE) AND Close-Talk DEV ---
    f1_safe_lock = _lock_f1_on_dev(dev_a1, dev_b1, 0.04, 0.055, 0.015, 0.025, [350.0, 550.0], [800.0, 900.0, 1000.0, 1100.0])
    f1_eval_items = build_weighted_items(eval_a1, eval_b1, f1_safe_lock["w_a"])
    f1_safe_sim = [simulate_policy_on_item(it, f1_safe_lock["threshold"], f1_safe_lock["min_silence_ms"], f1_safe_lock["max_wait_ms"]) for it in f1_eval_items]

    ct_dev_idx = [i for i, r in enumerate(dev_rows) if r["source"] == "CAiRE/ASCEND"]
    ct_eval_idx = [i for i, r in enumerate(eval_rows) if r["source"] == "CAiRE/ASCEND"]
    f1_ct_lock = _lock_f1_on_dev(
        [dev_a1[i] for i in ct_dev_idx], [dev_b1[i] for i in ct_dev_idx],
        0.04, None, 0.02, None, [350.0, 550.0], [700.0, 800.0, 900.0, 1000.0],
    )
    f1_ct_items = build_weighted_items([eval_a1[i] for i in ct_eval_idx], [eval_b1[i] for i in ct_eval_idx], f1_ct_lock["w_a"])
    f1_ct_sim = [simulate_policy_on_item(it, f1_ct_lock["threshold"], f1_ct_lock["min_silence_ms"], f1_ct_lock["max_wait_ms"]) for it in f1_ct_items]

    # --- Lock F2 (Fast-Slow Cascade: B1 Sentinel -> A1 Judge) strictly on DEV! ---
    def _lock_f2_on_dev(da, db, target_br, max_per_lang_br, max_mbr, min_sils, max_waits):
        best = None
        for mw in max_waits:
            for ms in min_sils:
                for t_low, t_high in ((0.20, 0.92), (0.25, 0.90), (0.30, 0.92), (0.20, 0.96)):
                    for w_a in (0.50, 0.65):
                        for thr in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
                            res = [simulate_cascade_item(a, b, ms, mw, t_low, t_high, w_a, thr) for a, b in zip(da, db)]
                            m = aggregate_metrics(res, timeout_ms=mw)
                            if val_or(m["turn_barge_in_rate"], 1.0) > target_br + 1e-9:
                                continue
                            if val_or(m.get("model_turn_barge_in_rate"), 1.0) > max_mbr + 1e-9:
                                continue
                            if max_per_lang_br is not None:
                                ok_lg = True
                                for lg in ("zh", "en", "zh-en"):
                                    sub = [r for r in res if r["language"] == lg]
                                    if sub and val_or(aggregate_metrics(sub, timeout_ms=mw)["turn_barge_in_rate"], 1.0) > max_per_lang_br + 1e-9:
                                        ok_lg = False; break
                                if not ok_lg:
                                    continue
                            key = (m["latency_p95_ms"], m["mean_wait_ms"], m["avg_model_calls_per_pause"])
                            if best is None or key < best[0]:
                                best = (key, {"min_silence_ms": ms, "max_wait_ms": mw, "t_low": t_low, "t_high": t_high, "w_a": w_a, "thr_fused": thr, "dev_metrics": m})
        return best[1] if best else None

    f2_safe_lock = _lock_f2_on_dev(dev_a1, dev_b1, 0.04, 0.055, 0.015, [350.0, 550.0], [900.0, 1000.0, 1100.0])
    f2_safe_sim = [simulate_cascade_item(a, b, f2_safe_lock["min_silence_ms"], f2_safe_lock["max_wait_ms"], f2_safe_lock["t_low"], f2_safe_lock["t_high"], f2_safe_lock["w_a"], f2_safe_lock["thr_fused"]) for a, b in zip(eval_a1, eval_b1)]

    f2_ct_lock = _lock_f2_on_dev([dev_a1[i] for i in ct_dev_idx], [dev_b1[i] for i in ct_dev_idx], 0.04, None, 0.02, [350.0, 550.0], [800.0, 900.0, 1000.0])
    f2_ct_sim = [simulate_cascade_item(eval_a1[i], eval_b1[i], f2_ct_lock["min_silence_ms"], f2_ct_lock["max_wait_ms"], f2_ct_lock["t_low"], f2_ct_lock["t_high"], f2_ct_lock["w_a"], f2_ct_lock["thr_fused"]) for i in ct_eval_idx]

    # --- Lock F3 (Dual-Confirm AND Gate: A1 AND B1) strictly on DEV! ---
    def _lock_f3_on_dev(da, db, target_br, max_per_lang_br, max_mbr, min_sils, max_waits):
        best = None
        for mw in max_waits:
            for ms in min_sils:
                for thr_b in (0.45, 0.55, 0.65, 0.75):
                    for thr_a in (0.45, 0.55, 0.65, 0.75):
                        res = [simulate_and_gate_item(a, b, ms, mw, thr_a, thr_b) for a, b in zip(da, db)]
                        m = aggregate_metrics(res, timeout_ms=mw)
                        if val_or(m["turn_barge_in_rate"], 1.0) > target_br + 1e-9:
                            continue
                        if val_or(m.get("model_turn_barge_in_rate"), 1.0) > max_mbr + 1e-9:
                            continue
                        if max_per_lang_br is not None:
                            ok_lg = True
                            for lg in ("zh", "en", "zh-en"):
                                sub = [r for r in res if r["language"] == lg]
                                if sub and val_or(aggregate_metrics(sub, timeout_ms=mw)["turn_barge_in_rate"], 1.0) > max_per_lang_br + 1e-9:
                                    ok_lg = False; break
                            if not ok_lg:
                                continue
                        key = (m["latency_p95_ms"], m["mean_wait_ms"], m["avg_model_calls_per_pause"])
                        if best is None or key < best[0]:
                            best = (key, {"min_silence_ms": ms, "max_wait_ms": mw, "thr_a": thr_a, "thr_b": thr_b, "dev_metrics": m})
        return best[1] if best else None

    f3_safe_lock = _lock_f3_on_dev(dev_a1, dev_b1, 0.04, 0.055, 0.015, [350.0, 550.0], [900.0, 1000.0, 1100.0])
    f3_safe_sim = [simulate_and_gate_item(a, b, f3_safe_lock["min_silence_ms"], f3_safe_lock["max_wait_ms"], f3_safe_lock["thr_a"], f3_safe_lock["thr_b"]) for a, b in zip(eval_a1, eval_b1)]

    f3_ct_lock = _lock_f3_on_dev([dev_a1[i] for i in ct_dev_idx], [dev_b1[i] for i in ct_dev_idx], 0.04, None, 0.02, [350.0, 550.0], [800.0, 900.0, 1000.0])
    f3_ct_sim = [simulate_and_gate_item(eval_a1[i], eval_b1[i], f3_ct_lock["min_silence_ms"], f3_ct_lock["max_wait_ms"], f3_ct_lock["thr_a"], f3_ct_lock["thr_b"]) for i in ct_eval_idx]

    # --- Evaluate KBot-rhythm-replay (complete_24, incomplete_4, correction_4, dual_command) for F1, F2, F3 ---
    print("[hybrid] Running KBot-rhythm-replay dual-command & behavioral counterfactuals for Hybrid F1/F2/F3...", flush=True)
    def _kbot_replay_check(mode: str, params: dict[str, Any], ms: float, thr: float, mw: float) -> dict[str, Any]:
        hyb = HybridDualCommandScorer(a1_sc, b1_sc, mode, params)
        def _sc200(w):
            ww = np.concatenate([w, np.zeros(3200, dtype=np.float32)])
            return hyb.score_prefix(ww, len(ww)/16.0).p_end
        c24 = [_sc200(w) for w in cmds]
        inc4 = [_sc200(w) for w in parts[:4]]
        cor4 = [_sc200(w) for w in parts[4:8]]
        dual = eval_true_dual_command_replay(hyb, False, vad, cmds, thr, ms, mw, probe_delays, gaps_ms=(500, 800, 1000, 1500))
        return {
            "complete_24_mean": round(float(np.mean(c24)), 4),
            "incomplete_4_mean": round(float(np.mean(inc4)), 4),
            "correction_4_mean": round(float(np.mean(cor4)), 4),
            "correction_4_ge_thr": sum(1 for p in cor4 if p >= thr),
            "dual_command": {k: {kk: v[kk] for kk in ("false_merge_rate", "premature_split_rate", "clean_split_rate")} for k, v in dual.items()},
        }

    f1_kbot = _kbot_replay_check("weighted", {"w_a": f1_ct_lock["w_a"]}, f1_ct_lock["min_silence_ms"], f1_ct_lock["threshold"], f1_ct_lock["max_wait_ms"])
    f2_kbot = _kbot_replay_check("cascade", f2_ct_lock, f2_ct_lock["min_silence_ms"], f2_ct_lock["thr_fused"], f2_ct_lock["max_wait_ms"])
    f3_kbot = _kbot_replay_check("and_gate", f3_ct_lock, f3_ct_lock["min_silence_ms"], f3_ct_lock["thr_a"], f3_ct_lock["max_wait_ms"])

    # --- Behavioral Counterfactual Check on EVAL for Hybrid F1 (SAFE) & F3 (SAFE) ---
    rng = np.random.default_rng(2026)
    pos_cf = [r for lg in ("zh", "en", "zh-en") for r in eval_rows if r["is_turn_end"] and r["language"] == lg][:60]
    neg_cf = [r for lg in ("zh", "en", "zh-en") for r in eval_rows if (not r["is_turn_end"]) and r["language"] == lg][:60]
    po_cf = [r for lg in ("zh", "en", "zh-en") for r in eval_rows if r["is_turn_end"] and r["language"] == lg][:30]

    def _run_cf_for_hybrid(mode: str, lock: dict[str, Any]) -> dict[str, Any]:
        def _sim_one(r: dict[str, Any], wav_m: np.ndarray) -> dict[str, Any]:
            sp_ms = float(r["speech_end_ms"])
            p_dur = float(r["pause_duration_ms"])
            # Score A1 at probes
            p_map, l_map = {}, {}
            for d in probe_delays:
                if not r["is_turn_end"] and d >= p_dur:
                    continue
                cut = min(len(wav_m), int((sp_ms + d) * SR / 1000.0))
                if cut >= int(0.15 * SR):
                    sc = a1_sc.score_prefix(wav_m[:cut], sp_ms + d)
                    p_map[d] = sc.p_end; l_map[d] = sc.latency_ms
            ai = PauseEvalItem(r["sample_id"], r["turn_id"], r["raw_session_id"], r["raw_speaker_id"], r["language"], r["scenario"], bool(r["is_turn_end"]), sp_ms, p_dur, p_map, l_map, vad_lag_ms=32.0)
            # Score B1 streaming
            max_ms = min(len(wav_m)/SR*1000.0, sp_ms + min(p_dur, 1500.0) + 40.0)
            ns = max(1, int(max_ms / 20.0))
            wc = wav_m[: ns * ROUTE_B_FRAME]
            if len(wc) < ns * ROUTE_B_FRAME:
                wc = np.pad(wc, (0, ns * ROUTE_B_FRAME - len(wc)))
            tms, bps, lts = b1_sc.run_stream(wc)
            ds, ps = [float(t - sp_ms) for t in tms if t >= sp_ms], [float(p) for t, p in zip(tms, bps) if t >= sp_ms]
            bi = PauseEvalItem(r["sample_id"], r["turn_id"], r["raw_session_id"], r["raw_speaker_id"], r["language"], r["scenario"], bool(r["is_turn_end"]), sp_ms, p_dur, {}, {}, ds, ps, float(np.median(lts)) if lts else 0.0, vad_lag_ms=32.0)
            if mode == "weighted":
                wi = build_weighted_items([ai], [bi], lock["w_a"])[0]
                return simulate_policy_on_item(wi, lock["threshold"], lock["min_silence_ms"], lock["max_wait_ms"])
            elif mode == "cascade":
                return simulate_cascade_item(ai, bi, lock["min_silence_ms"], lock["max_wait_ms"], lock["t_low"], lock["t_high"], lock["w_a"], lock["thr_fused"])
            return simulate_and_gate_item(ai, bi, lock["min_silence_ms"], lock["max_wait_ms"], lock["thr_a"], lock["thr_b"])

        p_o, p_g, n_o, n_g = [], [], [], []
        for r in pos_cf:
            w, _ = sf.read(r["audio_path"], dtype="float32")
            if w.ndim > 1: w = w.mean(axis=-1)
            s0, s1 = max(0, int(r["speech_end_ms"]*SR/1000.0)), min(len(w), int((r["speech_end_ms"]+r["pause_duration_ms"])*SR/1000.0))
            if s1 - s0 < 320: continue
            p_o.append(_sim_one(r, w)); p_g.append(_sim_one(r, replace_segment_per_chunk_gaussian(w, s0, s1, rng)))
        for r in neg_cf:
            w, _ = sf.read(r["audio_path"], dtype="float32")
            if w.ndim > 1: w = w.mean(axis=-1)
            s0, s1 = max(0, int(r["speech_end_ms"]*SR/1000.0)), min(len(w), int((r["speech_end_ms"]+r["pause_duration_ms"])*SR/1000.0))
            if s1 - s0 < 320: continue
            n_o.append(_sim_one(r, w)); n_g.append(_sim_one(r, replace_segment_per_chunk_gaussian(w, s0, s1, rng)))
        po_hits = 0
        for r in po_cf:
            w, _ = sf.read(r["audio_path"], dtype="float32")
            if w.ndim > 1: w = w.mean(axis=-1)
            s0 = max(0, int(r["speech_end_ms"]*SR/1000.0)); s1 = min(len(w), s0 + int(1.5*SR))
            wp = np.zeros_like(w); wp[s0:s1] = w[s0:s1]
            if _sim_one(r, wp)["triggered_by"] == "model":
                po_hits += 1
        mo_p, mg_p = aggregate_metrics(p_o, lock["max_wait_ms"]), aggregate_metrics(p_g, lock["max_wait_ms"])
        mo_n, mg_n = aggregate_metrics(n_o, lock["max_wait_ms"]), aggregate_metrics(n_g, lock["max_wait_ms"])
        pos_d = round((1.0 - val_or(mg_p["missed_end_rate"], 0.0)) - (1.0 - val_or(mo_p["missed_end_rate"], 0.0)), 4)
        neg_d = round(val_or(mg_n["turn_barge_in_rate"], 0.0) - val_or(mo_n["turn_barge_in_rate"], 0.0), 4)
        po_r = round(po_hits / max(len(po_cf), 1), 4)
        passed = (abs(pos_d) <= 0.05 + 1e-9) and (abs(neg_d) <= 0.05 + 1e-9) and (po_r <= 0.10 + 1e-9)
        return {"passed": passed, "pos_trigger_rate_delta": pos_d, "neg_turn_barge_in_delta": neg_d, "pause_only_false_trigger_rate": po_r}

    cf_f1 = _run_cf_for_hybrid("weighted", f1_safe_lock)
    cf_f2 = _run_cf_for_hybrid("cascade", f2_safe_lock)
    cf_f3 = _run_cf_for_hybrid("and_gate", f3_safe_lock)

    # Summarize everything cleanly
    w_best = f1_safe_lock["w_a"]
    hard_f1 = _hard_metrics([w_best * pa + (1.0 - w_best) * pb for pa, pb in zip(hard_a1_p, hard_b1_p)])
    hard_a1 = _hard_metrics(hard_a1_p)
    hard_b1 = _hard_metrics(hard_b1_p)
    ext_f1 = _ext_metrics([w_best * pa + (1.0 - w_best) * pb for pa, pb in zip(ext_a1_p, ext_b1_p)])
    ext_a1 = _ext_metrics(ext_a1_p)
    ext_b1 = _ext_metrics(ext_b1_p)

    # Compute A1 call-skip rate (how often A1 is NOT woken up!)
    def _skip_rate(sims: list[dict[str, Any]]) -> float:
        return round(sum(1 for r in sims if r["model_calls"] == 0) / max(len(sims), 1), 4)

    def _safe_bundle(lock, sims):
        return {
            "dev_lock": lock,
            "eval_overall": aggregate_metrics(sims, lock["max_wait_ms"]),
            "eval_ci95": bootstrap_ci_by_session(sims, n_resamples=1000, timeout_ms=lock["max_wait_ms"]),
            "eval_by_lang": {lg: aggregate_metrics([r for r in sims if r["language"] == lg], lock["max_wait_ms"]) for lg in ("zh", "en", "zh-en")},
            "eval_by_source": {s: aggregate_metrics([r for r in sims if eval_src_map.get(r["sample_id"]) == s], lock["max_wait_ms"]) for s in sorted(set(eval_src_map.values()))},
            "a1_skip_rate_pauses": _skip_rate(sims),
        }

    report = {
        "models_combined": {"route_a": str(a1_path.name), "route_b": str(b1_path.name), "total_size_mb": round((a1_path.stat().st_size + b1_path.stat().st_size) / (1024**2), 2)},
        "strict_hard_463": {"A1_SelINT8": hard_a1, "B1_h256": hard_b1, f"Hybrid_F1_w{w_best}": hard_f1},
        "ext_smart_turn_test": {"A1_SelINT8": ext_a1, "B1_h256": ext_b1, f"Hybrid_F1_w{w_best}": ext_f1},
        "F1_weighted_fusion": {
            "scorecard2_26sess_safe": _safe_bundle(f1_safe_lock, f1_safe_sim),
            "scorecard1_close_talk": {"dev_lock": f1_ct_lock, "eval_overall": aggregate_metrics(f1_ct_sim, f1_ct_lock["max_wait_ms"]), "kbot_replay": f1_kbot},
            "behavioral_cf_eval": cf_f1,
        },
        "F2_fast_slow_cascade": {
            "scorecard2_26sess_safe": _safe_bundle(f2_safe_lock, f2_safe_sim),
            "scorecard1_close_talk": {"dev_lock": f2_ct_lock, "eval_overall": aggregate_metrics(f2_ct_sim, f2_ct_lock["max_wait_ms"]), "a1_skip_rate_pauses": _skip_rate(f2_ct_sim), "kbot_replay": f2_kbot},
            "behavioral_cf_eval": cf_f2,
        },
        "F3_dual_confirm_and_gate": {
            "scorecard2_26sess_safe": _safe_bundle(f3_safe_lock, f3_safe_sim),
            "scorecard1_close_talk": {"dev_lock": f3_ct_lock, "eval_overall": aggregate_metrics(f3_ct_sim, f3_ct_lock["max_wait_ms"]), "a1_skip_rate_pauses": _skip_rate(f3_ct_sim), "kbot_replay": f3_kbot},
            "behavioral_cf_eval": cf_f3,
        },
    }
    out_p = ARTIFACTS_DIR / args.out_name
    write_json(out_p, report)
    print(f"\n[hybrid] DONE in {time.perf_counter() - t0:.1f}s! Report written to {out_p}", flush=True)
    print("\n=== STRICT_HARD 463 PAIRS ===")
    for k, v in report["strict_hard_463"].items():
        print(f"  {k:18s}: ov={v['overall']} | zh={v['by_language']['zh']['roc_auc']} en={v['by_language']['en']['roc_auc']} zhen={v['by_language']['zh-en']['roc_auc']}")
    print("\n=== EXT_SMART_TURN_TEST ===")
    for k, v in report["ext_smart_turn_test"].items():
        print(f"  {k:18s}: {v}")
    for name in ("F1_weighted_fusion", "F2_fast_slow_cascade", "F3_dual_confirm_and_gate"):
        r = report[name]
        s2 = r["scorecard2_26sess_safe"]["eval_overall"]
        s1 = r["scorecard1_close_talk"]["eval_overall"]
        kb = r["scorecard1_close_talk"]["kbot_replay"]
        cf = r["behavioral_cf_eval"]
        print(f"\n=== {name} ===")
        print(f"  26-sess SAFE: br={s2['turn_barge_in_rate']} (m={s2.get('model_turn_barge_in_rate')}) mean={s2['mean_wait_ms']} P95={s2['latency_p95_ms']} early={s2['early_endpoint_rate']} | A1_skip={r['scorecard2_26sess_safe']['a1_skip_rate_pauses']} | avg_A1_calls={s2['avg_model_calls_per_pause']}")
        print(f"  Close-Talk  : br={s1['turn_barge_in_rate']} (m={s1.get('model_turn_barge_in_rate')}) mean={s1['mean_wait_ms']} P50={s1['latency_p50_ms']} early={s1['early_endpoint_rate']}")
        print(f"  KBot Replay : comp24={kb['complete_24_mean']} inc4={kb['incomplete_4_mean']} cor4={kb['correction_4_mean']} (ge_thr={kb['correction_4_ge_thr']}/4) | dual800={kb['dual_command']['800ms']}")
        print(f"  Behav CF    : {cf}")


if __name__ == "__main__":
    main()
