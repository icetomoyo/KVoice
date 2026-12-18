"""Evaluation metrics for turn detection (Phase 2.0 hardened).

Phase 2.0 additions:
1. Safe `None` handling everywhere (eliminates Python `0.0 or default` zero-value falsy bugs!).
2. Joint Early-Endpoint + Pure-Timer Fallback policy search `(min_silence_ms, threshold, max_wait_ms)`
   strictly locked on DEV to meet `turn_barge_in_rate <= 5%` with minimum `(P95, mean_wait, P50)`.
3. Full Stage 2 metrics:
   - `turn_barge_in_rate` (primary) & `pause_barge_in_rate`
   - `latency_p50_ms`, `latency_p95_ms`, `mean_wait_ms`
   - `early_endpoint_rate` (fraction of turn_ends closed by model BEFORE `max_wait_ms`)
   - `false_merge_rate` (fraction of independent adjacent command pairs separated by a gap that fail
     to split before the next command starts!)
4. Matched-duration hard-eval AUC/barge-in scoring (where positive & negative share identical pause length).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


def val_or(x: float | None, default: float) -> float:
    return default if x is None else float(x)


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
    # Optional gap (ms) until an independent subsequent command starts (for false_merge_rate)
    next_independent_cmd_gap_ms: float | None = None


def simulate_policy_on_item(
    item: PauseEvalItem,
    threshold: float,
    min_silence_ms: float = 200.0,
    timeout_ms: float = 2000.0,
    max_probes: int | None = None,
) -> dict[str, Any]:
    """Strictly causal decision simulation comparing score availability time, user resume time, and max_wait fallback.

    `timeout_ms` acts as the pure-timer fallback (`max_wait_ms`):
    - If model triggers before `timeout_ms + vad_lag_ms` AND before `user_resume_ms`, `triggered_by = "model"` (early endpoint!).
    - Otherwise, if `timeout_ms + vad_lag_ms < user_resume_ms`, `triggered_by = "timer_fallback"`!
    """
    decision_delay_ms: float | None = None
    triggered_by = "none"
    model_calls = 0
    stale_discarded = 0

    user_resume_ms = float("inf") if item.is_turn_end else float(item.pause_duration_ms)
    fallback_available_ms = float(timeout_ms) + float(item.vad_lag_ms)

    if item.stream_delays_ms is not None and item.stream_probs is not None:
        for d_ms, p in zip(item.stream_delays_ms, item.stream_probs):
            if d_ms >= user_resume_ms:
                break
            if d_ms < min_silence_ms:
                continue
            model_calls += 1
            score_available_ms = float(d_ms) + float(item.vad_lag_ms) + float(item.stream_step_overhead_ms)
            if score_available_ms >= fallback_available_ms:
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
            if d_ms >= user_resume_ms:
                break
            model_calls += 1
            infer_ms = float(item.probe_latencies_ms.get(d_ms, 0.0))
            score_available_ms = float(d_ms) + float(item.vad_lag_ms) + infer_ms
            if score_available_ms >= fallback_available_ms:
                break
            if item.probe_probs[d_ms] >= threshold:
                if score_available_ms < user_resume_ms:
                    decision_delay_ms = score_available_ms
                    triggered_by = "model"
                else:
                    stale_discarded += 1
                break

    if decision_delay_ms is None and fallback_available_ms < user_resume_ms:
        decision_delay_ms = fallback_available_ms
        triggered_by = "timer_fallback"

    fired = decision_delay_ms is not None
    barge_in = (not item.is_turn_end) and fired
    early_end = item.is_turn_end and (triggered_by == "model")
    missed_end = item.is_turn_end and (triggered_by != "model")
    timed_out = triggered_by == "timer_fallback"

    # False merge check: if this turn_end is followed by an independent command after `next_independent_cmd_gap_ms`
    # (e.g. 800ms pair gap), failing to endpoint before the next command starts merges two independent commands!
    false_merged: bool | None = None
    if item.is_turn_end and item.next_independent_cmd_gap_ms is not None:
        false_merged = (decision_delay_ms is None) or (decision_delay_ms >= float(item.next_independent_cmd_gap_ms))

    return {
        "sample_id": item.sample_id,
        "turn_id": item.turn_id,
        "session_id": item.session_id,
        "language": item.language,
        "scenario": item.scenario,
        "is_turn_end": item.is_turn_end,
        "fired": fired,
        "barge_in": barge_in,
        "early_endpoint": early_end,
        "stale_discarded": stale_discarded,
        "missed_end": missed_end,
        "timed_out": timed_out,
        "triggered_by": triggered_by,
        "latency_ms": decision_delay_ms if (item.is_turn_end and decision_delay_ms is not None) else None,
        "false_merged": false_merged,
        "model_calls": model_calls,
    }


def aggregate_metrics(results: list[dict[str, Any]], timeout_ms: float = 2000.0) -> dict[str, Any]:
    neg = [r for r in results if not r["is_turn_end"]]
    pos = [r for r in results if r["is_turn_end"]]

    neg_by_turn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in neg:
        neg_by_turn[r["turn_id"]].append(r)

    n_neg_turns = len(neg_by_turn)
    barge_in_turns = sum(1 for rs in neg_by_turn.values() if any(r["barge_in"] for r in rs))
    model_barge_in_turns = sum(
        1 for rs in neg_by_turn.values() if any(r["barge_in"] and r.get("triggered_by") == "model" for r in rs)
    )
    timer_barge_in_turns = sum(
        1 for rs in neg_by_turn.values() if any(r["barge_in"] and r.get("triggered_by") == "timer_fallback" for r in rs)
    )
    turn_barge_in_rate = (barge_in_turns / n_neg_turns) if n_neg_turns > 0 else float("nan")
    model_turn_barge_in_rate = (model_barge_in_turns / n_neg_turns) if n_neg_turns > 0 else float("nan")
    timer_turn_barge_in_rate = (timer_barge_in_turns / n_neg_turns) if n_neg_turns > 0 else float("nan")

    n_neg_pauses = len(neg)
    barge_in_pauses = sum(1 for r in neg if r["barge_in"])
    pause_barge_in_rate = (barge_in_pauses / n_neg_pauses) if n_neg_pauses > 0 else float("nan")

    n_pos = len(pos)
    pos_lats = [r["latency_ms"] if r["latency_ms"] is not None else timeout_ms for r in pos]
    early_ends = sum(1 for r in pos if r.get("early_endpoint"))
    missed_ends = sum(1 for r in pos if r["missed_end"])
    timeouts = sum(1 for r in results if r["timed_out"])
    stale_total = sum(int(r.get("stale_discarded", 0)) for r in results)

    # False-merge rate at standard 800ms independent-command gap (or item-provided gap)
    fm_eval_items = [r for r in pos if r.get("false_merged") is not None]
    if fm_eval_items:
        fm_count = sum(1 for r in fm_eval_items if r["false_merged"])
        false_merge_rate = fm_count / len(fm_eval_items)
    elif pos_lats:
        # Proxy on 800ms independent command gap (matching KBot-rhythm-replay pair gap = 800ms)
        fm_count = sum(1 for lat in pos_lats if lat >= 800.0)
        false_merge_rate = fm_count / len(pos_lats)
    else:
        false_merge_rate = float("nan")

    if pos_lats:
        arr = np.asarray(pos_lats, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        mean_wait = float(np.mean(arr))
        within_320 = float(np.mean(arr <= 320.0))
        within_550 = float(np.mean(arr <= 550.0))
    else:
        p50 = p95 = mean_wait = within_320 = within_550 = float("nan")

    return {
        "n_total_pauses": len(results),
        "n_pos_turns": n_pos,
        "n_neg_turns": n_neg_turns,
        "n_neg_pauses": n_neg_pauses,
        "turn_barge_in_count": barge_in_turns,
        "turn_barge_in_rate": round(turn_barge_in_rate, 4) if np.isfinite(turn_barge_in_rate) else None,
        "model_turn_barge_in_count": model_barge_in_turns,
        "model_turn_barge_in_rate": round(model_turn_barge_in_rate, 4) if np.isfinite(model_turn_barge_in_rate) else None,
        "timer_turn_barge_in_count": timer_barge_in_turns,
        "timer_turn_barge_in_rate": round(timer_turn_barge_in_rate, 4) if np.isfinite(timer_turn_barge_in_rate) else None,
        "pause_barge_in_count": barge_in_pauses,
        "pause_barge_in_rate": round(pause_barge_in_rate, 4) if np.isfinite(pause_barge_in_rate) else None,
        "stale_scores_discarded": stale_total,
        "early_endpoint_rate": round(early_ends / n_pos, 4) if n_pos > 0 else None,
        "missed_end_rate": round(missed_ends / n_pos, 4) if n_pos > 0 else None,
        "timeout_count": timeouts,
        "latency_p50_ms": round(p50, 1) if np.isfinite(p50) else None,
        "latency_p95_ms": round(p95, 1) if np.isfinite(p95) else None,
        "mean_wait_ms": round(mean_wait, 1) if np.isfinite(mean_wait) else None,
        "false_merge_rate_at_800ms_gap": round(false_merge_rate, 4) if np.isfinite(false_merge_rate) else None,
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
        m["max_wait_ms"] = timeout_ms
        curve.append(m)
    return curve


def select_threshold_for_barge_in(
    dev_items: list[PauseEvalItem],
    target_barge_in: float = 0.05,
    min_silence_candidates_ms: list[float] | None = None,
    timeout_ms: float = 2000.0,
    max_probes: int | None = None,
) -> dict[str, Any]:
    """Fixed-timeout policy lock: select (min_silence_ms, threshold) on dev meeting turn_barge_in <= target."""
    return select_joint_early_endpoint_policy(
        dev_items,
        target_barge_in=target_barge_in,
        min_silence_candidates_ms=min_silence_candidates_ms,
        max_wait_candidates_ms=[timeout_ms],
        max_probes=max_probes,
    )


def select_joint_early_endpoint_policy(
    dev_items: list[PauseEvalItem],
    target_barge_in: float = 0.05,
    min_silence_candidates_ms: list[float] | None = None,
    max_wait_candidates_ms: list[float] | None = None,
    max_probes: int | None = None,
    objective: str = "p95_first",
    max_per_lang_barge_in: float | None = None,
    max_model_barge_in: float | None = None,
    max_per_lang_model_barge_in: float | None = None,
) -> dict[str, Any]:
    """Jointly lock (min_silence_ms, threshold, max_wait_ms) on DEV for early-endpoint + timer-fallback strategy.

    `objective`:
    - `"p95_first"`: minimizes `(latency_p95_ms, mean_wait_ms, latency_p50_ms)` subject to `turn_barge_in <= target`.
    - `"mean_wait_first"`: minimizes `(mean_wait_ms, latency_p50_ms, latency_p95_ms)` subject to `turn_barge_in <= target`.
    Optional `max_per_lang_barge_in` caps total per-language barge-in; `max_model_barge_in` and
    `max_per_lang_model_barge_in` decouple neural-model error budget from timer timeout budget so
    widening `max_wait_ms` can NEVER be hijacked to pick overly aggressive `min_silence_ms` / loose `threshold`!
    """
    if min_silence_candidates_ms is None:
        min_silence_candidates_ms = [200.0, 350.0, 550.0]
    if max_wait_candidates_ms is None:
        max_wait_candidates_ms = [700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0, 1500.0, 2000.0]

    def _obj_key(m: dict[str, Any]) -> tuple[float, float, float]:
        if objective == "mean_wait_first":
            return (m["mean_wait_ms"], m["latency_p50_ms"], m["latency_p95_ms"])
        return (m["latency_p95_ms"], m["mean_wait_ms"], m["latency_p50_ms"])

    best: dict[str, Any] | None = None
    thresholds = [round(x, 3) for x in np.linspace(0.05, 0.995, 95)]

    for mw in max_wait_candidates_ms:
        for ms in min_silence_candidates_ms:
            if ms >= mw:
                continue
            for thr in thresholds:
                res = [simulate_policy_on_item(it, thr, ms, mw, max_probes) for it in dev_items]
                m = aggregate_metrics(res, timeout_ms=mw)
                br = m["turn_barge_in_rate"]
                p95 = m["latency_p95_ms"]
                mw_avg = m["mean_wait_ms"]
                p50 = m["latency_p50_ms"]
                if br is None or p95 is None or mw_avg is None or p50 is None:
                    continue
                if br <= target_barge_in + 1e-9:
                    mbr = m.get("model_turn_barge_in_rate")
                    if max_model_barge_in is not None and mbr is not None and mbr > max_model_barge_in + 1e-9:
                        continue
                    if max_per_lang_barge_in is not None or max_per_lang_model_barge_in is not None:
                        lang_ok = True
                        for lg in ("zh", "en", "zh-en"):
                            sub = [r for r in res if r["language"] == lg]
                            if sub:
                                lm = aggregate_metrics(sub, timeout_ms=mw)
                                lbr = lm["turn_barge_in_rate"]
                                lmbr = lm.get("model_turn_barge_in_rate")
                                if max_per_lang_barge_in is not None and lbr is not None and lbr > max_per_lang_barge_in + 1e-9:
                                    lang_ok = False
                                    break
                                if max_per_lang_model_barge_in is not None and lmbr is not None and lmbr > max_per_lang_model_barge_in + 1e-9:
                                    lang_ok = False
                                    break
                        if not lang_ok:
                            continue
                    cand = {
                        "reachable": True,
                        "objective": objective,
                        "metric_locked": "turn_barge_in_rate",
                        "target_barge_in_dev": target_barge_in,
                        "max_per_lang_barge_in_dev": max_per_lang_barge_in,
                        "max_model_barge_in_dev": max_model_barge_in,
                        "max_per_lang_model_barge_in_dev": max_per_lang_model_barge_in,
                        "threshold": thr,
                        "min_silence_ms": ms,
                        "max_wait_ms": mw,
                        "dev_metrics": m,
                    }
                    if best is None or _obj_key(m) < _obj_key(best["dev_metrics"]):
                        best = cand

    if best is not None:
        return best

    fallback: dict[str, Any] | None = None
    mw_fb = max(max_wait_candidates_ms)
    for ms in min_silence_candidates_ms:
        for thr in [0.9, 0.95, 0.99, 0.999]:
            res = [simulate_policy_on_item(it, thr, ms, mw_fb, max_probes) for it in dev_items]
            m = aggregate_metrics(res, timeout_ms=mw_fb)
            if fallback is None or val_or(m["turn_barge_in_rate"], 1.0) < val_or(fallback["dev_metrics"]["turn_barge_in_rate"], 1.0):
                fallback = {
                    "reachable": False,
                    "metric_locked": "turn_barge_in_rate",
                    "threshold": thr,
                    "min_silence_ms": ms,
                    "max_wait_ms": mw_fb,
                    "dev_metrics": m,
                }
    assert fallback is not None
    return fallback


def evaluate_pure_silence_timer(
    dev_items: list[PauseEvalItem],
    eval_items: list[PauseEvalItem],
    target_barge_in: float = 0.05,
    vad_lag_ms: float = 32.0,
    timeout_ms: float = 2000.0,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Pure Silence Timer baseline (zero neural compute): fires after `wait_ms + vad_lag_ms`."""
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
                by = "timer_fallback"
            elif fired:
                lat = trig_ms
                by = "timer"
            else:
                lat = None
                by = "none"
            fm: bool | None = None
            if it.is_turn_end and it.next_independent_cmd_gap_ms is not None:
                fm = (lat is None) or (lat >= float(it.next_independent_cmd_gap_ms))
            out.append({
                "sample_id": it.sample_id,
                "turn_id": it.turn_id,
                "session_id": it.session_id,
                "language": it.language,
                "scenario": it.scenario,
                "is_turn_end": it.is_turn_end,
                "fired": fired,
                "barge_in": (not it.is_turn_end) and fired,
                "early_endpoint": False,
                "stale_discarded": 0,
                "missed_end": it.is_turn_end and (by == "timer_fallback"),
                "timed_out": by == "timer_fallback",
                "triggered_by": by,
                "latency_ms": lat if (it.is_turn_end and lat is not None) else None,
                "false_merged": fm,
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
            "max_wait_ms": best_wait,
            "vad_lag_ms": vad_lag_ms,
            "dev_metrics": best_dev,
        },
        "eval_overall": eval_overall,
        "eval_overall_ci95": eval_ci,
        "eval_by_language": by_lang,
    }


def bootstrap_ci_by_session(
    results: list[dict[str, Any]],
    n_resamples: int = 1000,
    seed: int = 42,
    timeout_ms: float = 2000.0,
) -> dict[str, Any]:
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
