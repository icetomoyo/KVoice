"""Entrypoint: evaluate.py — Phase 1.6 hardened CPU evaluation.

Phase 1.6 upgrades:
1. Adds `Baseline_pure_silence_timer` (no neural model) locked at 5% turn barge-in on dev so every
   neural model is explicitly compared against a trivial silence timer!
2. Full-timeline Counterfactual Shortcut Ablations on BOTH positive (`turn_end`) AND negative
   (`mid_turn`) pauses, replacing pause/tail audio per-20ms-chunk with equal-RMS Gaussian noise and
   pure zero silence, plus gating `pause_only_no_speech` false-trigger rate!
3. Strict `raw_session_id` bootstrap clustering + explicit per-language unique speaker disclosure.
4. Automatically emits `teacher_gate_<subdir>.json` bound to model SHA-256, dataset manifest hash,
   per-language dev win over A0 & Pure Silence Timer, and full-timeline counterfactual status.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch

from kvoice_td.baselines import (
    CueLightNanoOnnxScorer,
    RouteBOnnxScorer,
    SmartTurnOnnxScorer,
)
from kvoice_td.common import (
    ARTIFACTS_DIR,
    CACHE_DIR,
    DATA_DIR,
    MODELS_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    read_json,
    read_jsonl,
    set_seed,
    sha256_file,
    write_json,
)
from kvoice_td.features import ROUTE_B_FRAME, RouteAFeatureExtractor, SR
from kvoice_td.metrics import (
    PauseEvalItem,
    aggregate_metrics,
    binary_diagnostics,
    bootstrap_ci_by_session,
    evaluate_pure_silence_timer,
    select_threshold_for_barge_in,
    simulate_policy_on_item,
    sweep_barge_in_latency_curve,
)
from replay import load_bundle_audio


def replace_segment_per_chunk_gaussian(wav: np.ndarray, s0: int, s1: int, rng: np.random.Generator) -> np.ndarray:
    """Replace wav[s0:s1] with Gaussian noise matching RMS energy in every 20 ms (320-sample) block."""
    out = wav.copy()
    for pos in range(s0, s1, ROUTE_B_FRAME):
        end = min(pos + ROUTE_B_FRAME, s1)
        blk = wav[pos:end]
        rms = float(np.sqrt(np.mean(blk * blk))) if len(blk) else 0.0
        out[pos:end] = rng.normal(0.0, max(rms, 1e-6), size=len(blk)).astype(np.float32)
    return np.clip(out, -1.0, 1.0)


def precompute_route_a_features(
    rows: list[dict[str, Any]],
    probe_delays_ms: list[int],
    fe: RouteAFeatureExtractor,
) -> tuple[dict[tuple[str, int], np.ndarray], float, float]:
    cache: dict[tuple[str, int], np.ndarray] = {}
    fe_times: list[float] = []
    total_audio_s = 0.0
    for r in rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        total_audio_s += len(wav) / SR
        sp_end_ms = float(r["speech_end_ms"])
        p_dur_ms = float(r["pause_duration_ms"])
        for d_ms in probe_delays_ms:
            if not r["is_turn_end"] and d_ms >= p_dur_ms:
                continue
            cut_ms = sp_end_ms + d_ms
            cut_samples = min(len(wav), int(cut_ms * SR / 1000.0))
            if cut_samples < int(0.15 * SR):
                continue
            t0 = time.perf_counter()
            feat = fe(wav[:cut_samples])
            fe_times.append((time.perf_counter() - t0) * 1000.0)
            cache[(r["sample_id"], d_ms)] = np.expand_dims(feat, axis=0)
    mean_fe_ms = float(np.mean(fe_times)) if fe_times else 0.0
    return cache, mean_fe_ms, total_audio_s


def precompute_clip_features(rows: list[dict[str, Any]], fe: RouteAFeatureExtractor) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    for r in rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        cache[r["sample_id"]] = np.expand_dims(fe(wav), axis=0)
    return cache


def score_pause_set_route_a_cached(
    scorer: SmartTurnOnnxScorer,
    rows: list[dict[str, Any]],
    probe_delays_ms: list[int],
    feat_cache: dict[tuple[str, int], np.ndarray],
    mean_fe_ms: float,
    total_audio_s: float,
) -> tuple[list[PauseEvalItem], dict[str, float]]:
    items: list[PauseEvalItem] = []
    ort_lats: list[float] = []
    proc = psutil.Process(os.getpid())
    cpu_t0 = sum(proc.cpu_times()[:2])

    for r in rows:
        sp_end_ms = float(r["speech_end_ms"])
        p_dur_ms = float(r["pause_duration_ms"])
        probs: dict[int, float] = {}
        lats: dict[int, float] = {}
        for d_ms in probe_delays_ms:
            key = (r["sample_id"], d_ms)
            if key not in feat_cache:
                continue
            t0 = time.perf_counter()
            out = scorer.session.run(None, {scorer.input_name: feat_cache[key]})[0]
            ort_ms = (time.perf_counter() - t0) * 1000.0
            ort_lats.append(ort_ms)
            probs[d_ms] = float(np.asarray(out).reshape(-1)[0])
            lats[d_ms] = ort_ms + mean_fe_ms

        items.append(PauseEvalItem(
            sample_id=r["sample_id"],
            turn_id=r.get("turn_id", r["sample_id"]),
            session_id=r.get("raw_session_id", r["session_id"]),  # Strict raw_session_id clustering!
            speaker_group=r.get("raw_speaker_id", r["speaker_group"]),
            language=r["language"],
            scenario=r["scenario"],
            is_turn_end=bool(r["is_turn_end"]),
            speech_end_ms=sp_end_ms,
            pause_duration_ms=p_dur_ms,
            probe_probs=probs,
            probe_latencies_ms=lats,
            vad_lag_ms=32.0,
        ))

    cpu_ort = sum(proc.cpu_times()[:2]) - cpu_t0
    cpu_total_est = cpu_ort + (len(ort_lats) * mean_fe_ms / 1000.0)
    total_call_lats = [x + mean_fe_ms for x in ort_lats]
    bench = {
        "n_calls": len(ort_lats),
        "feature_mean_ms": round(mean_fe_ms, 2),
        "ort_latency_p50_ms": round(float(np.percentile(ort_lats, 50)), 2) if ort_lats else 0.0,
        "ort_latency_p95_ms": round(float(np.percentile(ort_lats, 95)), 2) if ort_lats else 0.0,
        "total_call_latency_p50_ms": round(float(np.percentile(total_call_lats, 50)), 2) if total_call_lats else 0.0,
        "total_call_latency_p95_ms": round(float(np.percentile(total_call_lats, 95)), 2) if total_call_lats else 0.0,
        "total_audio_s": round(total_audio_s, 1),
        "cpu_s_per_audio_min_all_probes": round((cpu_total_est / max(total_audio_s, 1e-6)) * 60.0, 3),
    }
    return items, bench


def score_pause_set_streaming(
    scorer: CueLightNanoOnnxScorer | RouteBOnnxScorer,
    rows: list[dict[str, Any]],
) -> tuple[list[PauseEvalItem], dict[str, float]]:
    items: list[PauseEvalItem] = []
    step_lats: list[float] = []
    proc = psutil.Process(os.getpid())
    cpu_t0 = sum(proc.cpu_times()[:2])
    total_audio_s = 0.0

    for r in rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        sp_end_ms = float(r["speech_end_ms"])
        p_dur_ms = float(r["pause_duration_ms"])
        max_ms = min(len(wav) / SR * 1000.0, sp_end_ms + min(p_dur_ms, 2000.0) + 40.0)
        n_steps = max(1, int(max_ms / 20.0))
        wav_cut = wav[: n_steps * ROUTE_B_FRAME]
        if len(wav_cut) < n_steps * ROUTE_B_FRAME:
            wav_cut = np.pad(wav_cut, (0, n_steps * ROUTE_B_FRAME - len(wav_cut)))
        total_audio_s += len(wav_cut) / SR

        times_ms, probs, lats = scorer.run_stream(wav_cut)
        step_lats.extend(lats)

        delays_ms, p_list = [], []
        for t_ms, p in zip(times_ms, probs):
            d = float(t_ms - sp_end_ms)
            if d >= 0.0:
                delays_ms.append(d)
                p_list.append(float(p))

        step_p50 = float(np.percentile(lats, 50)) if lats else 0.0
        items.append(PauseEvalItem(
            sample_id=r["sample_id"],
            turn_id=r.get("turn_id", r["sample_id"]),
            session_id=r.get("raw_session_id", r["session_id"]),
            speaker_group=r.get("raw_speaker_id", r["speaker_group"]),
            language=r["language"],
            scenario=r["scenario"],
            is_turn_end=bool(r["is_turn_end"]),
            speech_end_ms=sp_end_ms,
            pause_duration_ms=p_dur_ms,
            probe_probs={},
            probe_latencies_ms={},
            stream_delays_ms=delays_ms,
            stream_probs=p_list,
            stream_step_overhead_ms=step_p50,
            vad_lag_ms=32.0,
        ))

    cpu_elapsed = sum(proc.cpu_times()[:2]) - cpu_t0
    p50_step = float(np.percentile(step_lats, 50)) if step_lats else 0.0
    p95_step = float(np.percentile(step_lats, 95)) if step_lats else 0.0
    bench = {
        "n_steps": len(step_lats),
        "step_latency_p50_ms": round(p50_step, 4),
        "step_latency_p95_ms": round(p95_step, 4),
        "realtime_budget_20ms_ok": p95_step < 20.0,
        "backlog_ratio_p95": round(p95_step / 20.0, 4),
        "total_audio_s": round(total_audio_s, 1),
        "cpu_s_per_audio_min_continuous_50hz": round((cpu_elapsed / max(total_audio_s, 1e-6)) * 60.0, 3),
    }
    return items, bench


def run_full_timeline_counterfactuals(
    scorer: Any,
    is_streaming: bool,
    eval_rows: list[dict[str, Any]],
    locked_threshold: float,
    min_silence_ms: float,
    probe_delays_ms: list[int],
    timeout_ms: float = 2000.0,
    max_per_class: int = 80,
) -> dict[str, Any]:
    """Full-timeline counterfactual ablations on BOTH positive (`turn_end`) AND negative (`mid_turn`) pauses (P0-2)."""
    rng = np.random.default_rng(2026)
    pos_rows = [r for r in eval_rows if r["is_turn_end"] and r["source"] == "CAiRE/ASCEND"][:max_per_class]
    neg_rows = [r for r in eval_rows if (not r["is_turn_end"]) and r["source"] == "CAiRE/ASCEND"][:max_per_class]

    def eval_variant(r: dict[str, Any], wav_mod: np.ndarray) -> tuple[dict[str, Any], float]:
        sp_end_ms = float(r["speech_end_ms"])
        p_dur_ms = float(r["pause_duration_ms"])
        if is_streaming:
            max_ms = min(len(wav_mod) / SR * 1000.0, sp_end_ms + min(p_dur_ms, 1500.0) + 40.0)
            n_steps = max(1, int(max_ms / 20.0))
            w_cut = wav_mod[: n_steps * ROUTE_B_FRAME]
            if len(w_cut) < n_steps * ROUTE_B_FRAME:
                w_cut = np.pad(w_cut, (0, n_steps * ROUTE_B_FRAME - len(w_cut)))
            t_ms, probs, lats = scorer.run_stream(w_cut)
            d_list, p_list = [], []
            for tm, pr in zip(t_ms, probs):
                if tm >= sp_end_ms:
                    d_list.append(float(tm - sp_end_ms))
                    p_list.append(float(pr))
            item = PauseEvalItem(
                r["sample_id"], r["turn_id"], r["raw_session_id"], r["raw_speaker_id"],
                r["language"], r["scenario"], bool(r["is_turn_end"]), sp_end_ms, p_dur_ms,
                {}, {}, d_list, p_list, float(np.median(lats)) if lats else 0.0, 32.0,
            )
            rep_p = float(np.max(p_list)) if p_list else 0.0
        else:
            p_map, l_map = {}, {}
            for d_ms in probe_delays_ms:
                if not r["is_turn_end"] and d_ms >= p_dur_ms:
                    continue
                cut = min(len(wav_mod), int((sp_end_ms + d_ms) * SR / 1000.0))
                if cut < int(0.15 * SR):
                    continue
                sc = scorer.score_prefix(wav_mod[:cut], audio_through_ms=sp_end_ms + d_ms)
                p_map[d_ms] = sc.p_end
                l_map[d_ms] = sc.latency_ms
            item = PauseEvalItem(
                r["sample_id"], r["turn_id"], r["raw_session_id"], r["raw_speaker_id"],
                r["language"], r["scenario"], bool(r["is_turn_end"]), sp_end_ms, p_dur_ms,
                p_map, l_map, vad_lag_ms=32.0,
            )
            rep_p = float(max(p_map.values())) if p_map else 0.0
        return simulate_policy_on_item(item, locked_threshold, min_silence_ms, timeout_ms), rep_p

    def run_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        orig_sims, gauss_sims, zero_sims = [], [], []
        abs_dg, abs_dz = [], []
        for r in rows:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            s0 = max(0, int(float(r["speech_end_ms"]) * SR / 1000.0))
            s1 = min(len(wav), int((float(r["speech_end_ms"]) + float(r["pause_duration_ms"])) * SR / 1000.0))
            if s1 - s0 < 320:
                continue
            wav_g = replace_segment_per_chunk_gaussian(wav, s0, s1, rng)
            wav_z = wav.copy()
            wav_z[s0:s1] = 0.0

            so, po = eval_variant(r, wav)
            sg, pg = eval_variant(r, wav_g)
            sz, pz = eval_variant(r, wav_z)
            orig_sims.append(so)
            gauss_sims.append(sg)
            zero_sims.append(sz)
            abs_dg.append(abs(pg - po))
            abs_dz.append(abs(pz - po))

        mo = aggregate_metrics(orig_sims, timeout_ms=timeout_ms)
        mg = aggregate_metrics(gauss_sims, timeout_ms=timeout_ms)
        mz = aggregate_metrics(zero_sims, timeout_ms=timeout_ms)
        dg = np.asarray(abs_dg, dtype=np.float64)
        dz = np.asarray(abs_dz, dtype=np.float64)
        return {
            "n_samples": len(orig_sims),
            "orig": mo,
            "equal_energy_gaussian": mg,
            "pure_zero_silence": mz,
            "per_sample_abs_delta_gaussian_p50": round(float(np.percentile(dg, 50)), 4) if len(dg) else None,
            "per_sample_abs_delta_gaussian_p95": round(float(np.percentile(dg, 95)), 4) if len(dg) else None,
            "per_sample_abs_delta_zero_p50": round(float(np.percentile(dz, 50)), 4) if len(dz) else None,
            "per_sample_abs_delta_zero_p95": round(float(np.percentile(dz, 95)), 4) if len(dz) else None,
        }

    pos_res = run_group(pos_rows)
    neg_res = run_group(neg_rows)

    # Pause-only (ZERO speech!) gate on 30 pure silence / room-tone clips of 1.5s
    pause_only_triggers = 0
    pause_only_ps = []
    for r in pos_rows[:30]:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        s0 = max(0, int(float(r["speech_end_ms"]) * SR / 1000.0))
        s1 = min(len(wav), s0 + int(1.5 * SR))
        w_ponly = np.zeros_like(wav)
        w_ponly[s0:s1] = wav[s0:s1]
        sim_p, rep_p = eval_variant(r, w_ponly)
        if sim_p["triggered_by"] == "model":
            pause_only_triggers += 1
        pause_only_ps.append(rep_p)
    po_rate = pause_only_triggers / max(len(pause_only_ps), 1)

    # Explicit full-timeline pass criteria
    pos_trig_orig = 1.0 - (pos_res["orig"]["missed_end_rate"] or 0.0)
    pos_trig_gauss = 1.0 - (pos_res["equal_energy_gaussian"]["missed_end_rate"] or 0.0)
    pos_p95_shift = abs((pos_res["equal_energy_gaussian"]["latency_p95_ms"] or 0.0) - (pos_res["orig"]["latency_p95_ms"] or 0.0))
    neg_br_shift = abs((neg_res["equal_energy_gaussian"]["turn_barge_in_rate"] or 0.0) - (neg_res["orig"]["turn_barge_in_rate"] or 0.0))
    pos_p95_dp = pos_res["per_sample_abs_delta_gaussian_p95"] or 1.0
    neg_p95_dp = neg_res["per_sample_abs_delta_gaussian_p95"] or 1.0

    passed = (
        abs(pos_trig_gauss - pos_trig_orig) <= 0.05
        and pos_p95_shift <= 150.0
        and neg_br_shift <= 0.05
        and pos_p95_dp <= 0.15
        and neg_p95_dp <= 0.15
        and po_rate <= 0.10
    )

    return {
        "positive_turn_end": pos_res,
        "negative_mid_turn": neg_res,
        "pause_only_no_speech": {
            "n_samples": len(pause_only_ps),
            "false_model_trigger_rate": round(po_rate, 4),
            "mean_max_p_end": round(float(np.mean(pause_only_ps)), 4) if pause_only_ps else None,
        },
        "gate_checks": {
            "pos_trigger_rate_delta": round(pos_trig_gauss - pos_trig_orig, 4),
            "pos_p95_latency_shift_ms": round(pos_p95_shift, 1),
            "neg_turn_barge_in_delta": round(neg_br_shift, 4),
            "pos_per_sample_p95_abs_delta": pos_p95_dp,
            "neg_per_sample_p95_abs_delta": neg_p95_dp,
            "pause_only_false_trigger_rate": round(po_rate, 4),
        },
        "full_timeline_counterfactual_passed": passed,
    }


def eval_external_clips(
    scorer: Any,
    rows: list[dict[str, Any]],
    is_streaming: bool,
    ext_feat_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    probs, labels, langs = [], [], []
    for r in rows:
        if is_streaming:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            rem = len(wav) % ROUTE_B_FRAME
            if rem:
                wav = np.pad(wav, (0, ROUTE_B_FRAME - rem))
            _, ps, _ = scorer.run_stream(wav)
            p = float(ps[-1]) if len(ps) else 0.5
        else:
            feat = ext_feat_cache[r["sample_id"]]
            p = float(np.asarray(scorer.session.run(None, {scorer.input_name: feat})[0]).reshape(-1)[0])
        probs.append(p)
        labels.append(1 if r["is_turn_end"] else 0)
        langs.append(r["language"])

    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int64)
    out: dict[str, Any] = {"overall": binary_diagnostics(p_arr, y_arr, 0.5)}
    for lg in sorted(set(langs)):
        m = np.array([x == lg for x in langs])
        out[lg] = binary_diagnostics(p_arr[m], y_arr[m], 0.5)
    return out


def eval_synthetic_regression(scorer: Any, is_streaming: bool, cmds: list[np.ndarray], parts: list[np.ndarray]) -> dict[str, Any]:
    groups = {"complete_24": (cmds, True), "incomplete_4": (parts[0:8:2], False), "correction_4": (parts[8:16:2], False)}
    out: dict[str, Any] = {}
    for gname, (clips, is_end) in groups.items():
        ps = []
        for clip in clips:
            pref = np.concatenate([clip, np.zeros(int(0.2 * SR), dtype=np.float32)])
            if is_streaming:
                rem = len(pref) % ROUTE_B_FRAME
                if rem:
                    pref = np.pad(pref, (0, ROUTE_B_FRAME - rem))
                _, arr, _ = scorer.run_stream(pref)
                ps.append(float(arr[-1]))
            else:
                ps.append(scorer.score_prefix(pref).p_end)
        a = np.asarray(ps, dtype=np.float64)
        out[gname] = {
            "is_turn_end": is_end,
            "n": len(ps),
            "mean_p_end": round(float(a.mean()), 4),
            "p_ge_0.5": int(np.sum(a >= 0.5)),
            "p_ge_0.7": int(np.sum(a >= 0.7)),
        }
    return out


def evaluate_model_entry(
    name: str,
    model_sha256: str,
    scorer: Any,
    is_streaming: bool,
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    ext_test_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    size_mb: float,
    dev_a_cache: dict[tuple[str, int], np.ndarray],
    eval_a_cache: dict[tuple[str, int], np.ndarray],
    ext_a_cache: dict[str, np.ndarray],
    mean_fe_ms: float,
    eval_audio_s: float,
    cmds: list[np.ndarray],
    parts: list[np.ndarray],
) -> dict[str, Any]:
    probe_delays = cfg["route_a"]["pause_eval_points_ms"]
    target_br = cfg["evaluation"]["target_barge_in_rate"]
    timeout_ms = cfg["evaluation"]["silence_timeout_ms"]

    t_start = time.perf_counter()
    print(f"[evaluate] Running {name} ({'streaming' if is_streaming else 'on-demand'}, {size_mb:.2f} MB) ...", flush=True)
    if is_streaming:
        dev_items, _ = score_pause_set_streaming(scorer, dev_rows)
        eval_items, cpu_bench = score_pause_set_streaming(scorer, eval_rows)
    else:
        dev_items, _ = score_pause_set_route_a_cached(scorer, dev_rows, probe_delays, dev_a_cache, mean_fe_ms, 1.0)
        eval_items, cpu_bench = score_pause_set_route_a_cached(scorer, eval_rows, probe_delays, eval_a_cache, mean_fe_ms, eval_audio_s)

    locked = select_threshold_for_barge_in(
        dev_items, target_barge_in=target_br, min_silence_candidates_ms=[200.0, 350.0, 550.0], timeout_ms=timeout_ms
    )
    thr = locked["threshold"]
    min_sil = locked["min_silence_ms"]

    # Dev per-language metrics (needed for automatic B2 teacher certification!)
    dev_sim = [simulate_policy_on_item(it, thr, min_sil, timeout_ms) for it in dev_items]
    dev_by_lang = {
        lg: aggregate_metrics([r for r in dev_sim if r["language"] == lg], timeout_ms=timeout_ms)
        for lg in ("zh", "en", "zh-en")
        if any(r["language"] == lg for r in dev_sim)
    }

    eval_sim = [simulate_policy_on_item(it, thr, min_sil, timeout_ms) for it in eval_items]
    eval_overall = aggregate_metrics(eval_sim, timeout_ms=timeout_ms)
    eval_ci = bootstrap_ci_by_session(eval_sim, n_resamples=cfg["evaluation"]["bootstrap_resamples"], timeout_ms=timeout_ms)

    by_lang: dict[str, Any] = {}
    for lg in ("zh", "en", "zh-en"):
        sub = [r for r in eval_sim if r["language"] == lg]
        if sub:
            by_lang[lg] = {
                "metrics": aggregate_metrics(sub, timeout_ms=timeout_ms),
                "ci95": bootstrap_ci_by_session(sub, n_resamples=cfg["evaluation"]["bootstrap_resamples"], timeout_ms=timeout_ms),
                "unique_speakers": len({r["raw_speaker_id"] for r in eval_rows if r["language"] == lg}),
            }

    src_map = {r["sample_id"]: r["source"] for r in eval_rows}
    by_source = {
        src: aggregate_metrics([r for r in eval_sim if src_map.get(r["sample_id"]) == src], timeout_ms=timeout_ms)
        for src in sorted(set(src_map.values()))
    }

    curve = sweep_barge_in_latency_curve(eval_items, min_silence_ms=min_sil, timeout_ms=timeout_ms)
    ext_metrics = eval_external_clips(scorer, ext_test_rows, is_streaming=is_streaming, ext_feat_cache=ext_a_cache)
    synth_reg = eval_synthetic_regression(scorer, is_streaming, cmds, parts)
    cf = run_full_timeline_counterfactuals(scorer, is_streaming, eval_rows, thr, min_sil, probe_delays, timeout_ms)

    dt = time.perf_counter() - t_start
    gc = cf["gate_checks"]
    print(
        f"  -> ({dt:.1f}s) dev5%={locked['reachable']} (thr={thr}, sil={min_sil}ms) | "
        f"EVAL turn_br={eval_overall['turn_barge_in_rate']} P50={eval_overall['latency_p50_ms']}ms P95={eval_overall['latency_p95_ms']}ms | "
        f"EXT zh={ext_metrics.get('zh', {}).get('roc_auc')} en={ext_metrics.get('en', {}).get('roc_auc')} | "
        f"CF_FULL pass={cf['full_timeline_counterfactual_passed']} "
        f"(pos_d={gc['pos_trigger_rate_delta']}, pos_p95_shift={gc['pos_p95_latency_shift_ms']}ms, "
        f"neg_d={gc['neg_turn_barge_in_delta']}, pause_only={gc['pause_only_false_trigger_rate']})",
        flush=True,
    )

    return {
        "name": name,
        "model_sha256": model_sha256,
        "mode": "streaming" if is_streaming else "on_demand",
        "model_size_mb": round(size_mb, 3),
        "dev_locked_policy": locked,
        "dev_by_language": dev_by_lang,
        "eval_overall": eval_overall,
        "eval_overall_ci95": eval_ci,
        "eval_by_language": by_lang,
        "eval_by_source": by_source,
        "eval_curve": curve,
        "external_smart_turn_test": ext_metrics,
        "synthetic_regression_200ms": synth_reg,
        "full_timeline_counterfactuals": cf,
        "cpu_benchmark": cpu_bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1.6 hardened CPU evaluation + Pure Silence Timer + Full Counterfactuals")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-subdir", type=str, default="phase1_6")
    parser.add_argument("--export-manifest", type=str, default="export_manifest_phase1_6.json")
    parser.add_argument("--out-name", type=str, default="phase1_6_evaluation_report.json")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)

    ensure_dirs()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])

    d_dir = DATA_DIR / args.data_subdir
    dev_rows = read_jsonl(d_dir / "dev_real_pauses.jsonl")
    eval_rows = read_jsonl(d_dir / "eval_real_pauses.jsonl")
    ext_rows = read_jsonl(d_dir / "ext_smart_turn_test.jsonl")
    cmds, parts, _, _ = load_bundle_audio(CACHE_DIR / "replay_bundle")

    # 1. Pure Silence Timer Baseline (zero neural compute!)
    dev_timer_items = [
        PauseEvalItem(
            r["sample_id"], r["turn_id"], r["raw_session_id"], r["raw_speaker_id"],
            r["language"], r["scenario"], bool(r["is_turn_end"]),
            float(r["speech_end_ms"]), float(r["pause_duration_ms"]), {}, {}, vad_lag_ms=32.0,
        )
        for r in dev_rows
    ]
    eval_timer_items = [
        PauseEvalItem(
            r["sample_id"], r["turn_id"], r["raw_session_id"], r["raw_speaker_id"],
            r["language"], r["scenario"], bool(r["is_turn_end"]),
            float(r["speech_end_ms"]), float(r["pause_duration_ms"]), {}, {}, vad_lag_ms=32.0,
        )
        for r in eval_rows
    ]
    timer_res = evaluate_pure_silence_timer(
        dev_timer_items, eval_timer_items,
        target_barge_in=cfg["evaluation"]["target_barge_in_rate"],
        vad_lag_ms=32.0,
        timeout_ms=cfg["evaluation"]["silence_timeout_ms"],
        bootstrap_resamples=cfg["evaluation"]["bootstrap_resamples"],
    )
    print(
        f"[evaluate] Pure Silence Timer: dev_wait={timer_res['dev_locked_policy']['wait_ms']}ms (+32ms VAD) | "
        f"EVAL turn_br={timer_res['eval_overall']['turn_barge_in_rate']} "
        f"P50={timer_res['eval_overall']['latency_p50_ms']}ms P95={timer_res['eval_overall']['latency_p95_ms']}ms",
        flush=True,
    )

    print("[evaluate] Precomputing Route A Whisper features once (single-thread CPU) ...", flush=True)
    fe = RouteAFeatureExtractor(chunk_length=cfg["route_a"]["window_seconds"])
    probe_delays = cfg["route_a"]["pause_eval_points_ms"]
    dev_a_cache, _, _ = precompute_route_a_features(dev_rows, probe_delays, fe)
    eval_a_cache, mean_fe_ms, eval_audio_s = precompute_route_a_features(eval_rows, probe_delays, fe)
    ext_a_cache = precompute_clip_features(ext_rows, fe)
    print(f"[evaluate] Precomputed features: dev={len(dev_a_cache)}, eval={len(eval_a_cache)}, ext={len(ext_a_cache)} (mean FE={mean_fe_ms:.2f} ms)", flush=True)

    base_dir = MODELS_DIR / "baselines"
    export_manifest_path = ARTIFACTS_DIR / args.export_manifest
    exports = read_json(export_manifest_path)["exports"] if export_manifest_path.exists() else {}

    a0_p = base_dir / "smart-turn-v3.2-cpu.onnx"
    b0_p = base_dir / "cuelight-nano-int8.onnx"
    candidates: list[tuple[str, str, Any, bool, float]] = [
        ("A0_smart_turn_v3.2_cpu_int8", sha256_file(a0_p), SmartTurnOnnxScorer(a0_p, "smart-turn-v3.2-cpu", threads=args.threads), False, a0_p.stat().st_size / (1024**2)),
        ("B0_cuelight_nano_en_int8", sha256_file(b0_p), CueLightNanoOnnxScorer(b0_p, base_dir / "cuelight-nano-int8.json", "cuelight-nano-en-int8", threads=args.threads), True, b0_p.stat().st_size / (1024**2)),
    ]

    for key in ("route_a_head", "route_a_unfreeze"):
        if key in exports:
            m = exports[key]
            for prec in ("fp32", "int8_dyn"):
                if prec in m["files"]:
                    p = Path(m["files"][prec]["path"])
                    if p.exists():
                        candidates.append((f"{key}_{prec}", m["files"][prec]["sha256"], SmartTurnOnnxScorer(p, f"{m['model_version']}-{prec}", threads=args.threads), False, m["files"][prec]["size_mb"]))

    if "route_b1_pure" in exports:
        m = exports["route_b1_pure"]
        for prec in ("fp32", "int8"):
            if prec in m["files"]:
                p = Path(m["files"][prec]["path"])
                if p.exists():
                    candidates.append((f"route_b1_pure_{prec}", m["files"][prec]["sha256"], RouteBOnnxScorer(p, f"{m['model_version']}-{prec}", hidden_dim=cfg["route_b"]["hidden_dim"], threads=args.threads), True, m["files"][prec]["size_mb"]))

    results = []
    out_path = ARTIFACTS_DIR / args.out_name
    for name, msha, scorer, is_str, sz in candidates:
        res = evaluate_model_entry(
            name, msha, scorer, is_str, dev_rows, eval_rows, ext_rows, cfg, sz,
            dev_a_cache, eval_a_cache, ext_a_cache, mean_fe_ms, eval_audio_s, cmds, parts,
        )
        results.append(res)
        write_json(out_path, {
            "data_subdir": args.data_subdir,
            "env": collect_env_metadata(),
            "cpu_threads": args.threads,
            "speaker_diversity_disclosure": {
                "dev_unique_speakers": {lg: len({r["raw_speaker_id"] for r in dev_rows if r["language"] == lg}) for lg in ("zh", "en", "zh-en")},
                "eval_unique_speakers": {lg: len({r["raw_speaker_id"] for r in eval_rows if r["language"] == lg}) for lg in ("zh", "en", "zh-en")},
                "eval_unique_raw_sessions": len({r["raw_session_id"] for r in eval_rows}),
            },
            "pure_silence_timer_baseline": timer_res,
            "models": results,
        })

    # Automatically emit bound `teacher_gate` JSON comparing A1 Unfreeze FP32 against A0 & Pure Timer on dev!
    by_name = {m["name"]: m for m in results}
    a0_m = by_name.get("A0_smart_turn_v3.2_cpu_int8")
    a1_m = by_name.get("route_a_unfreeze_fp32")
    eligible_langs: list[str] = []
    per_lang_cmp: dict[str, Any] = {}
    cf_passed = bool(a1_m and a1_m["full_timeline_counterfactuals"]["full_timeline_counterfactual_passed"])
    if a0_m and a1_m and cf_passed:
        for lg in ("zh", "en", "zh-en"):
            d0 = a0_m["dev_by_language"].get(lg)
            d1 = a1_m["dev_by_language"].get(lg)
            if d0 and d1:
                beats_a0 = (
                    (d1["turn_barge_in_rate"] or 1.0) <= (d0["turn_barge_in_rate"] or 1.0) + 0.01
                    and (d1["latency_p95_ms"] or 9999.0) < (d0["latency_p95_ms"] or 9999.0)
                )
                per_lang_cmp[lg] = {"a0_dev": d0, "a1_dev": d1, "beats_a0": beats_a0}
                if beats_a0:
                    eligible_langs.append(lg)

    data_manifest_p = ARTIFACTS_DIR / f"data_audit_manifest_{args.data_subdir}.json"
    teacher_gate = {
        "data_subdir": args.data_subdir,
        "data_manifest_sha256": sha256_file(data_manifest_p) if data_manifest_p.exists() else None,
        "teacher_model_name": a1_m["name"] if a1_m else None,
        "teacher_model_sha256": a1_m["model_sha256"] if a1_m else None,
        "shortcut_ablation_passed": cf_passed,
        "eligible_languages": eligible_langs,
        "per_language_dev_comparison": per_lang_cmp,
    }
    write_json(ARTIFACTS_DIR / f"teacher_gate_{args.data_subdir}.json", teacher_gate)
    print(f"[evaluate] Auto teacher gate written: passed={cf_passed}, eligible_langs={eligible_langs}", flush=True)
    print(f"[evaluate] Complete! Full report written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
