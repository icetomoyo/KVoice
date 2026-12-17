"""Evaluation metrics for turn detection (Phase 1.5 hardened).

Fixes implemented per Phase 1.5 review:
1. Unified causal decision timing across Route A (on-demand) and Route B (streaming):
   - `score_available_ms = trigger_probe_ms + vad_lag_ms + infer_latency_ms`
   - If `not is_turn_end` and `score_available_ms >= pause_duration_ms`, the user has ALREADY resumed
     speaking before the model score arrived -> host discards stale score (cancelled, NOT a barge-in).
2. Primary barge-in metric strictly follows `docs/research/turn-detection-training.md` Section 5:
   - `turn_barge_in_rate`: turns with mid-turn pause(s) that were cut early at least once / total turns with mid-turn pause(s).
   - `pause_barge_in_rate`: reported alongside as secondary diagnostic (per-pause early cut rate).
   - Dev-set 5% operating point locks strictly on `turn_barge_in_rate`.
3. Session-clustered bootstrap 95% CIs over `turn_barge_in_rate`, `latency_p50_ms`, and `latency_p95_ms`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PauseEvalItem:
    sample_id: str
    turn_id: str            # Unique utterance / intent ID (multiple mid-turn pauses share the same turn_id)
    session_id: str         # Raw unprefixed recording/meeting session ID (used for bootstrap clustering!)
    speaker_group: str
    language: str           # "zh" | "en" | "zh-en"
    scenario: str
    is_turn_end: bool       # True = true turn end (positive); False = mid-turn pause (negative)
    speech_end_ms: float
    pause_duration_ms: float
    probe_probs: dict[int, float]
    probe_latencies_ms: dict[int, float]
    stream_delays_ms: list[float] | None = None
    stream_probs: list[float] | None = None
    stream_step_overhead_ms: float = 0.0
    vad_lag_ms: float = 0.0


def evaluate_pure_silence_timer(
    dev_items: list[PauseEvalItem],
    eval_items: list[PauseEvalItem],
    target_barge_in: float = 0.05,
    vad_lag_ms: float = 32.0,
    timeout_ms: float = 2000.0,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Pure Silence Timer baseline (no neural model): fire after fixed `wait_ms + vad_lag_ms` of silence."""
    candidates_ms = list(range(200, 2001, 50))
    best_wait: int | None = None
    best_dev: dict[str, Any] | None = None

    def sim_timer(items: list[PauseEvalItem], wait_ms: float) -> list[dict[str, Any]]:
        out = []
        trig_ms = wait_ms + vad_lag_ms
        to_ms = timeout_ms + vad_lag_ms
        for it in items:
            user_resume = float("inf") if it.is_turn_end else float(it.pause_duration_ms)
            fired = trig_ms < user_resume
            if not fired and to_ms < user_resume:
                fired = True
                lat = to_ms
                by = "timeout"
            elif fired:
                lat = trig_ms
                by = "timer"
            else:
                lat = None
                by = "none"
            out.append({
                "sample_id": it.sample_id,
                "turn_id": it.turn_id,
                "session_id": it.session_id,
                "language": it.language,
                "scenario": it.scenario,
                "is_turn_end": it.is_turn_end,
                "fired": fired,
                "barge_in": (not it.is_turn_end) and fired,
                "stale_discarded": 0,
                "missed_end": it.is_turn_end and (by == "timeout"),
                "timed_out": by == "timeout",
                "triggered_by": by,
                "latency_ms": lat if (it.is_turn_end and lat is not None) else None,
                "model_calls": 0,
            })
        return out

    for w in candidates_ms:
        m = aggregate_metrics(sim_timer(dev_items, float(w)), timeout_ms=timeout_ms)
        br = m["turn_barge_in_rate"]
        if br is not None and br <= target_barge_in:
            best_wait = w
            best_dev = m
            break

    reachable = best_wait is not None
    if best_wait is None:
        best_wait = int(timeout_ms)
        best_dev = aggregate_metrics(sim_timer(dev_items, float(best_wait)), timeout_ms=timeout_ms)

    eval_sim = sim_timer(eval_items, float(best_wait))
    eval_overall = aggregate_metrics(eval_sim, timeout_ms=timeout_ms)
    eval_ci = bootstrap_ci_by_session(eval_sim, n_resamples=bootstrap_resamples, timeout_ms=timeout_ms)

    by_lang: dict[str, Any] = {}
    for lg in ("zh", "en", "zh-en"):
        sub = [r for r in eval_sim if r["language"] == lg]
        if sub:
            by_lang[lg] = {
                "metrics": aggregate_metrics(sub, timeout_ms=timeout_ms),
                "ci95": bootstrap_ci_by_session(sub, n_resamples=bootstrap_resamples, timeout_ms=timeout_ms),
            }

    return {
        "name": "Baseline_pure_silence_timer",
        "mode": "timer_only",
        "model_size_mb": 0.0,
        "dev_locked_policy": {
            "reachable": reachable,
            "metric_locked": "turn_barge_in_rate",
            "wait_ms": best_wait,
            "vad_lag_ms": vad_lag_ms,
            "dev_metrics": best_dev,
        },
        "eval_overall": eval_overall,
        "eval_overall_ci95": eval_ci,
        "eval_by_language": by_lang,
    }


def simulate_policy_on_item(
    item: PauseEvalItem,
    threshold: float,
    min_silence_ms: float = 200.0,
    timeout_ms: float = 2000.0,
    max_probes: int | None = None,
) -> dict[str, Any]:
    """Strictly causal decision simulation comparing score availability time, user resume time, and timeout.

    For a mid-turn pause (`is_turn_end=False`), the user resumes speaking at `pause_duration_ms` after
    `speech_end_ms`. Any trigger whose `score_available_ms >= pause_duration_ms` arrives AFTER the user
    has already resumed speaking, so the host discards the stale score (no barge-in).
    """
    decision_delay_ms: float | None = None
    triggered_by = "none"
    model_calls = 0
    stale_discarded = 0

    user_resume_ms = float("inf") if item.is_turn_end else float(item.pause_duration_ms)
    timeout_available_ms = float(timeout_ms) + float(item.vad_lag_ms)

    if item.stream_delays_ms is not None and item.stream_probs is not None:
        for d_ms, p in zip(item.stream_delays_ms, item.stream_probs):
            # Stop feeding once user resumes speaking
            if d_ms >= user_resume_ms:
                break
            if d_ms < min_silence_ms:
                continue
            model_calls += 1
            score_available_ms = float(d_ms) + float(item.vad_lag_ms) + float(item.stream_step_overhead_ms)
            if score_available_ms >= timeout_available_ms:
                break
            if p >= threshold:
                if score_available_ms < user_resume_ms:
                    decision_delay_ms = score_available_ms
                    triggered_by = "model"
                else:
                    stale_discarded += 1
                break
    else:
        probes = sorted(d for d in item.probe_probs.keys() if d >= min_silence_ms)
        if max_probes is not None:
            probes = probes[:max_probes]
        for d_ms in probes:
            # Probe is not even dispatched if user already resumed speaking before d_ms
            if d_ms >= user_resume_ms:
                break
            model_calls += 1
            infer_ms = float(item.probe_latencies_ms.get(d_ms, 0.0))
            score_available_ms = float(d_ms) + float(item.vad_lag_ms) + infer_ms
            if score_available_ms >= timeout_available_ms:
                break
            if item.probe_probs[d_ms] >= threshold:
                if score_available_ms < user_resume_ms:
                    decision_delay_ms = score_available_ms
                    triggered_by = "model"
                else:
                    # User resumed speaking while inference was in flight -> host discards stale score!
                    stale_discarded += 1
                break

    # Silence timeout fallback: fires only if no earlier model trigger AND user did not resume before timeout
    if decision_delay_ms is None and timeout_available_ms < user_resume_ms:
        decision_delay_ms = timeout_available_ms
        triggered_by = "timeout"

    fired = decision_delay_ms is not None
    barge_in = (not item.is_turn_end) and fired
    missed_end = item.is_turn_end and (triggered_by != "model")
    timed_out = triggered_by == "timeout"

    return {
        "sample_id": item.sample_id,
        "turn_id": item.turn_id,
        "session_id": item.session_id,
        "language": item.language,
        "scenario": item.scenario,
        "is_turn_end": item.is_turn_end,
        "fired": fired,
        "barge_in": barge_in,
        "stale_discarded": stale_discarded,
        "missed_end": missed_end,
        "timed_out": timed_out,
        "triggered_by": triggered_by,
        "latency_ms": decision_delay_ms if (item.is_turn_end and decision_delay_ms is not None) else None,
        "model_calls": model_calls,
    }


def aggregate_metrics(results: list[dict[str, Any]], timeout_ms: float = 2000.0) -> dict[str, Any]:
    neg = [r for r in results if not r["is_turn_end"]]
    pos = [r for r in results if r["is_turn_end"]]

    # Primary metric per spec Section 5: turn-level barge-in rate
    neg_by_turn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in neg:
        neg_by_turn[r["turn_id"]].append(r)

    n_neg_turns = len(neg_by_turn)
    barge_in_turns = sum(1 for rs in neg_by_turn.values() if any(r["barge_in"] for r in rs))
    turn_barge_in_rate = (barge_in_turns / n_neg_turns) if n_neg_turns > 0 else float("nan")

    # Secondary metric: per-pause false-cut rate
    n_neg_pauses = len(neg)
    barge_in_pauses = sum(1 for r in neg if r["barge_in"])
    pause_barge_in_rate = (barge_in_pauses / n_neg_pauses) if n_neg_pauses > 0 else float("nan")

    n_pos = len(pos)
    pos_lats = [r["latency_ms"] if r["latency_ms"] is not None else timeout_ms for r in pos]
    missed_ends = sum(1 for r in pos if r["missed_end"])
    timeouts = sum(1 for r in results if r["timed_out"])
    stale_total = sum(int(r.get("stale_discarded", 0)) for r in results)

    if pos_lats:
        arr = np.asarray(pos_lats, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        within_320 = float(np.mean(arr <= 320.0))
        within_550 = float(np.mean(arr <= 550.0))
    else:
        p50 = p95 = within_320 = within_550 = float("nan")

    return {
        "n_total_pauses": len(results),
        "n_pos_turns": n_pos,
        "n_neg_turns": n_neg_turns,
        "n_neg_pauses": n_neg_pauses,
        "turn_barge_in_count": barge_in_turns,
        "turn_barge_in_rate": round(turn_barge_in_rate, 4) if np.isfinite(turn_barge_in_rate) else None,
        "pause_barge_in_count": barge_in_pauses,
        "pause_barge_in_rate": round(pause_barge_in_rate, 4) if np.isfinite(pause_barge_in_rate) else None,
        "stale_scores_discarded": stale_total,
        "missed_end_rate": round(missed_ends / n_pos, 4) if n_pos > 0 else None,
        "timeout_count": timeouts,
        "latency_p50_ms": round(p50, 1) if np.isfinite(p50) else None,
        "latency_p95_ms": round(p95, 1) if np.isfinite(p95) else None,
        "within_320ms_rate": round(within_320, 4) if np.isfinite(within_320) else None,
        "within_550ms_rate": round(within_550, 4) if np.isfinite(within_550) else None,
        "avg_model_calls_per_pause": round(float(np.mean([r["model_calls"] for r in results])), 2) if results else 0.0,
    }


def sweep_barge_in_latency_curve(
    items: list[PauseEvalItem],
    thresholds: list[float] | None = None,
    min_silence_ms: float = 200.0,
    timeout_ms: float = 2000.0,
    max_probes: int | None = None,
) -> list[dict[str, Any]]:
    if thresholds is None:
        thresholds = [round(x, 3) for x in np.linspace(0.1, 0.99, 37)]
    curve: list[dict[str, Any]] = []
    for thr in thresholds:
        res = [simulate_policy_on_item(it, thr, min_silence_ms, timeout_ms, max_probes) for it in items]
        m = aggregate_metrics(res, timeout_ms=timeout_ms)
        m["threshold"] = thr
        m["min_silence_ms"] = min_silence_ms
        curve.append(m)
    return curve


def select_threshold_for_barge_in(
    dev_items: list[PauseEvalItem],
    target_barge_in: float = 0.05,
    min_silence_candidates_ms: list[float] | None = None,
    timeout_ms: float = 2000.0,
    max_probes: int | None = None,
) -> dict[str, Any]:
    """Select (min_silence_ms, threshold) on dev set meeting turn_barge_in_rate <= target_barge_in with lowest P95."""
    if min_silence_candidates_ms is None:
        min_silence_candidates_ms = [200.0, 350.0, 550.0]
    best: dict[str, Any] | None = None
    thresholds = [round(x, 3) for x in np.linspace(0.05, 0.995, 95)]

    for ms in min_silence_candidates_ms:
        for thr in thresholds:
            res = [simulate_policy_on_item(it, thr, ms, timeout_ms, max_probes) for it in dev_items]
            m = aggregate_metrics(res, timeout_ms=timeout_ms)
            br = m["turn_barge_in_rate"]
            p95 = m["latency_p95_ms"]
            p50 = m["latency_p50_ms"]
            if br is None or p95 is None:
                continue
            if br <= target_barge_in:
                cand = {
                    "reachable": True,
                    "metric_locked": "turn_barge_in_rate",
                    "threshold": thr,
                    "min_silence_ms": ms,
                    "dev_metrics": m,
                }
                if best is None or (p95, p50) < (best["dev_metrics"]["latency_p95_ms"], best["dev_metrics"]["latency_p50_ms"]):
                    best = cand

    if best is not None:
        return best

    fallback: dict[str, Any] | None = None
    for ms in min_silence_candidates_ms:
        for thr in [0.9, 0.95, 0.99, 0.999]:
            res = [simulate_policy_on_item(it, thr, ms, timeout_ms, max_probes) for it in dev_items]
            m = aggregate_metrics(res, timeout_ms=timeout_ms)
            if fallback is None or (m["turn_barge_in_rate"] or 1.0) < (fallback["dev_metrics"]["turn_barge_in_rate"] or 1.0):
                fallback = {
                    "reachable": False,
                    "metric_locked": "turn_barge_in_rate",
                    "threshold": thr,
                    "min_silence_ms": ms,
                    "dev_metrics": m,
                }
    assert fallback is not None
    return fallback


def bootstrap_ci_by_session(
    results: list[dict[str, Any]],
    n_resamples: int = 1000,
    seed: int = 42,
    timeout_ms: float = 2000.0,
) -> dict[str, Any]:
    """Session-clustered bootstrap 95% CIs for turn_barge_in_rate, latency_p50_ms, and latency_p95_ms."""
    by_sess: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_sess.setdefault(r["session_id"], []).append(r)
    sess_ids = sorted(by_sess.keys())
    if len(sess_ids) < 2:
        return {"n_sessions": len(sess_ids), "note": "insufficient sessions for bootstrap CI"}

    rng = np.random.default_rng(seed)
    tbrs, p50s, p95s = [], [], []
    for _ in range(n_resamples):
        picked = rng.choice(sess_ids, size=len(sess_ids), replace=True)
        # Ensure resampled session turns get distinct turn IDs per draw
        sample_res = []
        for draw_i, sid in enumerate(picked):
            for r in by_sess[sid]:
                sample_res.append({**r, "turn_id": f"{draw_i}_{r['turn_id']}"})
        m = aggregate_metrics(sample_res, timeout_ms=timeout_ms)
        if m["turn_barge_in_rate"] is not None:
            tbrs.append(m["turn_barge_in_rate"])
        if m["latency_p50_ms"] is not None:
            p50s.append(m["latency_p50_ms"])
        if m["latency_p95_ms"] is not None:
            p95s.append(m["latency_p95_ms"])

    def ci(vals: list[float]) -> list[float] | None:
        if len(vals) < 10:
            return None
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {
        "n_sessions": len(sess_ids),
        "turn_barge_in_rate_ci95": ci(tbrs),
        "latency_p50_ms_ci95": ci(p50s),
        "latency_p95_ms_ci95": ci(p95s),
    }


def binary_diagnostics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    preds = (p >= threshold).astype(np.int64)
    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))

    out: dict[str, Any] = {
        "n": int(len(y)),
        "pos": int(np.sum(y == 1)),
        "neg": int(np.sum(y == 0)),
        "accuracy": round(float(np.mean(preds == y)), 4) if len(y) else None,
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4) if len(y) else None,
        "fp_rate_barge_in": round(fp / max(fp + tn, 1), 4) if (fp + tn) > 0 else None,
        "fn_rate_miss": round(fn / max(fn + tp, 1), 4) if (fn + tp) > 0 else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y, p)), 4)
        out["pr_auc"] = round(float(average_precision_score(y, p)), 4)
    ece = 0.0
    if len(y) > 0:
        bins = np.linspace(0.0, 1.0, 11)
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
            if np.any(m):
                ece += (np.sum(m) / len(y)) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
        out["ece_10bin"] = round(float(ece), 4)
    return out
