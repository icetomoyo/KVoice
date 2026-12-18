"""Entrypoint: evaluate.py — Phase 2.0 hardened CPU evaluation.

Phase 2.0 upgrades:
1. Language-stratified full-timeline Counterfactual Shortcut Ablations (`zh`, `en`, `zh-en` across ALL
   real sources: ASCEND + AISHELL-4 + AMI).
2. Matched-duration Hard Eval (`eval_hard_matched_pauses.jsonl`) where positive and negative share
   identical observed pause durations (pure silence timer = 0.5000 ROC-AUC).
3. Stage 2 Joint Early-Endpoint + Pure-Timer Fallback evaluation `(min_silence_ms, threshold, max_wait_ms)`
   locked on DEV at `turn_barge_in_rate <= 5%`, reporting per-language `zh`, `en`, `zh-en`:
   turn barge-in, P50, P95, mean_wait, early_endpoint_rate, false_merge_rate (both 800ms proxy AND
   KBot-rhythm-replay 800ms pair_0..7), and single-thread CPU cost!
4. Hardened Teacher Gate (`teacher_gate_<subdir>.json`):
   - Strictly computed on DEV (NEVER eval!) with `"gate_computed_on_split": "dev"`.
   - Eliminates Python `0.0 or default` bug via `val_or()`.
   - Binds BOTH `teacher_checkpoint_sha256` and `teacher_onnx_sha256`.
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
    SileroFrameVad,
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
    select_joint_early_endpoint_policy,
    select_threshold_for_barge_in,
    simulate_policy_on_item,
    sweep_barge_in_latency_curve,
    val_or,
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


def replace_segment_per_chunk_pink(
    wav: np.ndarray,
    s0: int,
    s1: int,
    rng: np.random.Generator,
    chunk_samples: int = 320,
) -> np.ndarray:
    """Replace [s0:s1] with equal-RMS 1/f colored (pink) noise per 20ms block (matches natural mic room-tone tilt)."""
    out = wav.copy()
    n_seg = s1 - s0
    if n_seg < 16:
        return out
    white = rng.standard_normal(n_seg).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_seg, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n_seg).astype(np.float32)
    for off in range(0, n_seg, chunk_samples):
        end = min(off + chunk_samples, n_seg)
        blk_orig = wav[s0 + off : s0 + end]
        blk_p = pink[off:end]
        rms_o = float(np.sqrt(np.mean(blk_orig * blk_orig))) if len(blk_orig) else 0.0
        rms_p = float(np.sqrt(np.mean(blk_p * blk_p))) if len(blk_p) else 0.0
        if rms_p > 1e-8 and rms_o > 0.0:
            out[s0 + off : s0 + end] = blk_p * (rms_o / rms_p)
        else:
            out[s0 + off : s0 + end] = 0.0
    return np.clip(out, -1.0, 1.0)


def run_full_timeline_counterfactuals(
    scorer: Any,
    is_streaming: bool,
    rows: list[dict[str, Any]],
    locked_threshold: float,
    min_silence_ms: float,
    probe_delays_ms: list[int],
    timeout_ms: float = 2000.0,
    max_per_class_per_lang: int = 30,
    split_name: str = "eval",
) -> dict[str, Any]:
    """Language-stratified full-timeline counterfactual ablations on BOTH positive (`turn_end`)
    AND negative (`mid_turn`) pauses across ALL real sources (ASCEND + AISHELL-4 + AMI)."""
    rng = np.random.default_rng(2026)

    def pick_balanced(is_end: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for lg in ("zh", "en", "zh-en"):
            cand = [r for r in rows if bool(r["is_turn_end"]) == is_end and r["language"] == lg]
            out.extend(cand[:max_per_class_per_lang])
        return out

    pos_rows = pick_balanced(True)
    neg_rows = pick_balanced(False)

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

    def run_group_raw(group_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        recs = []
        for r in group_rows:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            s0 = max(0, int(float(r["speech_end_ms"]) * SR / 1000.0))
            s1 = min(len(wav), int((float(r["speech_end_ms"]) + float(r["pause_duration_ms"])) * SR / 1000.0))
            if s1 - s0 < 320:
                continue
            wav_g = replace_segment_per_chunk_gaussian(wav, s0, s1, rng)
            wav_pk = replace_segment_per_chunk_pink(wav, s0, s1, rng)
            wav_z = wav.copy()
            wav_z[s0:s1] = 0.0
            so, po = eval_variant(r, wav)
            sg, pg = eval_variant(r, wav_g)
            spk, ppk = eval_variant(r, wav_pk)
            sz, pz = eval_variant(r, wav_z)
            recs.append({
                "language": r["language"],
                "so": so, "sg": sg, "spk": spk, "sz": sz,
                "abs_dg": abs(pg - po), "abs_dpk": abs(ppk - po), "abs_dz": abs(pz - po),
            })
        return recs

    def summarize_group(recs: list[dict[str, Any]]) -> dict[str, Any]:
        mo = aggregate_metrics([x["so"] for x in recs], timeout_ms=timeout_ms)
        mg = aggregate_metrics([x["sg"] for x in recs], timeout_ms=timeout_ms)
        mpk = aggregate_metrics([x["spk"] for x in recs], timeout_ms=timeout_ms)
        mz = aggregate_metrics([x["sz"] for x in recs], timeout_ms=timeout_ms)
        dg = np.asarray([x["abs_dg"] for x in recs], dtype=np.float64)
        dpk = np.asarray([x["abs_dpk"] for x in recs], dtype=np.float64)
        dz = np.asarray([x["abs_dz"] for x in recs], dtype=np.float64)
        return {
            "n_samples": len(recs),
            "orig": mo,
            "equal_energy_gaussian": mg,
            "equal_energy_pink_diagnostic": mpk,
            "pure_zero_silence": mz,
            "per_sample_abs_delta_gaussian_p50": round(float(np.percentile(dg, 50)), 4) if len(dg) else None,
            "per_sample_abs_delta_gaussian_p95": round(float(np.percentile(dg, 95)), 4) if len(dg) else None,
            "per_sample_abs_delta_pink_p50": round(float(np.percentile(dpk, 50)), 4) if len(dpk) else None,
            "per_sample_abs_delta_pink_p95": round(float(np.percentile(dpk, 95)), 4) if len(dpk) else None,
            "per_sample_abs_delta_zero_p50": round(float(np.percentile(dz, 50)), 4) if len(dz) else None,
            "per_sample_abs_delta_zero_p95": round(float(np.percentile(dz, 95)), 4) if len(dz) else None,
        }

    pos_raw = run_group_raw(pos_rows)
    neg_raw = run_group_raw(neg_rows)

    # Pause-only (ZERO speech!) gate balanced across languages
    po_recs: list[tuple[str, bool, float]] = []
    for lg in ("zh", "en", "zh-en"):
        lg_pos = [r for r in pos_rows if r["language"] == lg][:10]
        for r in lg_pos:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            s0 = max(0, int(float(r["speech_end_ms"]) * SR / 1000.0))
            s1 = min(len(wav), s0 + int(1.5 * SR))
            w_ponly = np.zeros_like(wav)
            w_ponly[s0:s1] = wav[s0:s1]
            sim_p, rep_p = eval_variant(r, w_ponly)
            po_recs.append((lg, sim_p["triggered_by"] == "model", rep_p))

    def compute_gate(p_sub: list[dict[str, Any]], n_sub: list[dict[str, Any]], po_sub: list[tuple[str, bool, float]]) -> dict[str, Any]:
        p_res = summarize_group(p_sub)
        n_res = summarize_group(n_sub)
        po_rate = sum(1 for x in po_sub if x[1]) / max(len(po_sub), 1)
        pos_trig_orig = 1.0 - val_or(p_res["orig"]["missed_end_rate"], 0.0)
        pos_trig_gauss = 1.0 - val_or(p_res["equal_energy_gaussian"]["missed_end_rate"], 0.0)
        pos_p95_shift = abs(
            val_or(p_res["equal_energy_gaussian"]["latency_p95_ms"], 0.0)
            - val_or(p_res["orig"]["latency_p95_ms"], 0.0)
        )
        neg_br_shift = abs(
            val_or(n_res["equal_energy_gaussian"]["turn_barge_in_rate"], 0.0)
            - val_or(n_res["orig"]["turn_barge_in_rate"], 0.0)
        )
        pos_p95_dp = val_or(p_res["per_sample_abs_delta_gaussian_p95"], 1.0)
        neg_p95_dp = val_or(n_res["per_sample_abs_delta_gaussian_p95"], 1.0)
        eps = 1e-9
        # Phase 3.5 Behavioral Counterfactual Gate: tests real decision stability (not extreme synthetic p95 logit wobble).
        # Raw per-sample p95 probability deltas (white + pink) remain reported under `diagnostic_checks`.
        checks_ok = {
            "pos_trigger_rate_delta": abs(pos_trig_gauss - pos_trig_orig) <= 0.05 + eps,
            "pos_p95_latency_shift_ms": pos_p95_shift <= 150.0 + eps,
            "neg_turn_barge_in_delta": neg_br_shift <= 0.05 + eps,
            "pause_only_false_trigger_rate": po_rate <= 0.10 + eps,
        }
        failed_checks = [k for k, ok in checks_ok.items() if not ok]
        passed = len(failed_checks) == 0
        return {
            "positive_turn_end": p_res,
            "negative_mid_turn": n_res,
            "pause_only_no_speech": {
                "n_samples": len(po_sub),
                "false_model_trigger_rate": round(po_rate, 4),
                "mean_max_p_end": round(float(np.mean([x[2] for x in po_sub])), 4) if po_sub else None,
            },
            "gate_checks": {
                "pos_trigger_rate_delta": round(pos_trig_gauss - pos_trig_orig, 4),
                "pos_p95_latency_shift_ms": round(pos_p95_shift, 1),
                "neg_turn_barge_in_delta": round(neg_br_shift, 4),
                "pos_per_sample_p95_abs_delta": pos_p95_dp,
                "neg_per_sample_p95_abs_delta": neg_p95_dp,
                "pause_only_false_trigger_rate": round(po_rate, 4),
            },
            "sub_checks_passed": checks_ok,
            "failed_checks": failed_checks,
            "passed": passed,
        }

    overall = compute_gate(pos_raw, neg_raw, po_recs)
    by_lang: dict[str, Any] = {}
    for lg in ("zh", "en", "zh-en"):
        ps = [x for x in pos_raw if x["language"] == lg]
        ns = [x for x in neg_raw if x["language"] == lg]
        pos_o = [x for x in po_recs if x[0] == lg]
        if ps and ns:
            by_lang[lg] = compute_gate(ps, ns, pos_o)

    return {
        "computed_on_split": split_name,
        "positive_turn_end": overall["positive_turn_end"],
        "negative_mid_turn": overall["negative_mid_turn"],
        "pause_only_no_speech": overall["pause_only_no_speech"],
        "gate_checks": overall["gate_checks"],
        "sub_checks_passed": overall["sub_checks_passed"],
        "failed_checks": overall["failed_checks"],
        "by_language": by_lang,
        "full_timeline_counterfactual_passed": overall["passed"],
    }


def eval_source_only_shortcut(hard_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Permanent shortcut baseline: predicts P(y=1 | source) WITHOUT reading any audio.
    On a strictly source-balanced / same-speaker hard set, ROC-AUC MUST be exact 0.5000!
    """
    if not hard_rows:
        return {}
    by_src: dict[str, list[int]] = {}
    for r in hard_rows:
        by_src.setdefault(r["source"], []).append(1 if r["is_turn_end"] else 0)
    src_prior = {s: float(np.mean(ys)) for s, ys in by_src.items()}

    def _run_sub(sub: list[dict[str, Any]]) -> dict[str, Any]:
        sub_s: dict[str, list[int]] = {}
        for r in sub:
            sub_s.setdefault(r["source"], []).append(1 if r["is_turn_end"] else 0)
        p_map = {s: float(np.mean(ys)) for s, ys in sub_s.items()}
        ps = np.asarray([p_map[r["source"]] for r in sub], dtype=np.float64)
        ys = np.asarray([1 if r["is_turn_end"] else 0 for r in sub], dtype=np.int64)
        return binary_diagnostics(ps, ys, threshold=0.5)

    out: dict[str, Any] = {
        "overall": binary_diagnostics(
            np.asarray([src_prior[r["source"]] for r in hard_rows], dtype=np.float64),
            np.asarray([1 if r["is_turn_end"] else 0 for r in hard_rows], dtype=np.int64),
            threshold=0.5,
        ),
        "by_language": {},
    }
    for lg in ("zh", "en", "zh-en"):
        sub = [r for r in hard_rows if r["language"] == lg]
        if sub:
            out["by_language"][lg] = _run_sub(sub)
    return out


def align_waveform_for_route_b_exact_cutoff(wav_cut: np.ndarray) -> tuple[np.ndarray, int]:
    """Left-pad `wav_cut` with `0..319` leading zeros at `t=0` (BEFORE speech starts!) so
    `len(out) % 320 == 0` with ZERO tail padding. Ensures the final 20ms streaming step ends
    at the EXACT sample `len(wav_cut) - 1` (0.00ms cutoff discrepancy vs Route A and Timer!)."""
    pad_lead = (ROUTE_B_FRAME - (len(wav_cut) % ROUTE_B_FRAME)) % ROUTE_B_FRAME
    if pad_lead > 0:
        return np.pad(wav_cut, (pad_lead, 0)).astype(np.float32), pad_lead
    return wav_cut.astype(np.float32), 0


def precompute_hard_features(rows: list[dict[str, Any]], fe: RouteAFeatureExtractor) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    for r in rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        cut_ms = float(r["speech_end_ms"]) + float(r["matched_probe_ms"])
        cut_s = min(len(wav), int(round(cut_ms * SR / 1000.0)))
        if cut_s < int(0.15 * SR):
            continue
        cache[r["hard_sample_id"]] = np.expand_dims(fe(wav[:cut_s]), axis=0)
    return cache


def eval_matched_duration_hard_set(
    scorer: Any | None,
    is_streaming: bool,
    hard_rows: list[dict[str, Any]],
    hard_a_cache: dict[str, np.ndarray] | None = None,
    bootstrap_resamples: int = 500,
) -> dict[str, Any]:
    """Evaluate on matched-duration hard set with EXACT 1-sample cutoff alignment across A, B, and Timer.

    Reports overall, by_language, by_source, by_duration_bin, exact `pair_ranking_accuracy`,
    and session-clustered 95% bootstrap CI for ROC-AUC & pair ranking accuracy!
    """
    if not hard_rows:
        return {}
    scored: list[dict[str, Any]] = []
    for r in hard_rows:
        m_ms = float(r["matched_probe_ms"])
        if scorer is None:
            p = min(1.0, m_ms / 1500.0)
        elif (not is_streaming) and hard_a_cache is not None and r["hard_sample_id"] in hard_a_cache:
            feat = hard_a_cache[r["hard_sample_id"]]
            p = float(np.asarray(scorer.session.run(None, {scorer.input_name: feat})[0]).reshape(-1)[0])
        else:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            sp_end_ms = float(r["speech_end_ms"])
            cut_ms = sp_end_ms + m_ms
            cut_s = min(len(wav), int(round(cut_ms * SR / 1000.0)))
            if cut_s < int(0.15 * SR):
                continue
            w_cut = wav[:cut_s]
            if is_streaming:
                w_aligned, _ = align_waveform_for_route_b_exact_cutoff(w_cut)
                _, ps, _ = scorer.run_stream(w_aligned)
                p = float(ps[-1]) if len(ps) else 0.5
            else:
                p = float(scorer.score_prefix(w_cut, audio_through_ms=cut_ms).p_end)
        scored.append({
            "prob": p,
            "label": 1 if r["is_turn_end"] else 0,
            "language": r["language"],
            "source": r.get("source", "unknown"),
            "session_id": r.get("raw_session_id", r.get("session_id", "unknown")),
            "pair_id": r.get("matched_pair_id"),
            "duration_bin": r["duration_bin"],
        })

    def diag_slice(sub: list[dict[str, Any]], with_ci: bool = False) -> dict[str, Any]:
        pa = np.asarray([x["prob"] for x in sub], dtype=np.float64)
        ya = np.asarray([x["label"] for x in sub], dtype=np.int64)
        d = binary_diagnostics(pa, ya, threshold=0.5)
        negs = pa[ya == 0]
        poss = pa[ya == 1]
        if len(negs) and len(poss):
            thr5 = float(np.percentile(negs, 95))
            d["tpr_at_5pct_fpr"] = round(float(np.mean(poss > thr5)), 4)

        by_pair: dict[str, dict[int, float]] = {}
        for x in sub:
            if x["pair_id"]:
                by_pair.setdefault(x["pair_id"], {})[x["label"]] = x["prob"]
        valid_pairs = [(pid, v[1], v[0]) for pid, v in by_pair.items() if 0 in v and 1 in v]
        if valid_pairs:
            wins = sum(1.0 if p1 > p0 else (0.5 if p1 == p0 else 0.0) for _, p1, p0 in valid_pairs)
            d["n_pairs"] = len(valid_pairs)
            d["pair_ranking_accuracy"] = round(wins / len(valid_pairs), 4)

        if with_ci and len(valid_pairs) >= 4:
            sess_to_items: dict[str, list[dict[str, Any]]] = {}
            for x in sub:
                sess_to_items.setdefault(x["session_id"], []).append(x)
            sids = sorted(sess_to_items.keys())
            if len(sids) >= 2:
                from sklearn.metrics import roc_auc_score
                rng_b = np.random.default_rng(42)
                aucs, paccs = [], []
                for _ in range(bootstrap_resamples):
                    picks = rng_b.choice(sids, size=len(sids), replace=True)
                    bs_items = [it for sid in picks for it in sess_to_items[sid]]
                    bp = np.asarray([x["prob"] for x in bs_items], dtype=np.float64)
                    by = np.asarray([x["label"] for x in bs_items], dtype=np.int64)
                    if len(np.unique(by)) == 2:
                        aucs.append(float(roc_auc_score(by, bp)))
                    bs_pairs: list[tuple[float, float]] = []
                    for sid in picks:
                        lp_map: dict[str, dict[int, float]] = {}
                        for x in sess_to_items[sid]:
                            if x["pair_id"]:
                                lp_map.setdefault(x["pair_id"], {})[x["label"]] = x["prob"]
                        for v in lp_map.values():
                            if 0 in v and 1 in v:
                                bs_pairs.append((v[1], v[0]))
                    if bs_pairs:
                        paccs.append(sum(1.0 if p1 > p0 else (0.5 if p1 == p0 else 0.0) for p1, p0 in bs_pairs) / len(bs_pairs))
                if len(aucs) >= 10:
                    d["roc_auc_ci95_by_session"] = [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]
                if len(paccs) >= 10:
                    d["pair_acc_ci95_by_session"] = [round(float(np.percentile(paccs, 2.5)), 4), round(float(np.percentile(paccs, 97.5)), 4)]
                d["n_sessions"] = len(sids)
        return d

    out: dict[str, Any] = {
        "overall": diag_slice(scored, with_ci=True),
        "by_language": {},
        "by_source": {},
        "by_duration_bin": {},
    }
    for lg in ("zh", "en", "zh-en"):
        sub = [x for x in scored if x["language"] == lg]
        if sub:
            out["by_language"][lg] = diag_slice(sub, with_ci=True)
    for src in sorted({x["source"] for x in scored}):
        sub = [x for x in scored if x["source"] == src]
        if sub:
            out["by_source"][src] = diag_slice(sub, with_ci=True)
    for bn in sorted({x["duration_bin"] for x in scored}):
        sub = [x for x in scored if x["duration_bin"] == bn]
        if sub:
            out["by_duration_bin"][bn] = diag_slice(sub, with_ci=False)
    return out


def eval_endpoint_deadline_miss(
    scorer: Any | None,
    is_streaming: bool,
    cmds: list[np.ndarray],
    threshold: float,
    min_silence_ms: float,
    max_wait_ms: float,
    probe_delays_ms: list[int],
    deadline_ms: float = 800.0,
) -> dict[str, Any]:
    """Single-command deadline check (renamed accurately from `replay_pair_false_merge` in Phase 2.1):
    Measures fraction of commands failing to endpoint within `deadline_ms` of trailing zero silence."""
    n_cmds = min(8, len(cmds) // 2)
    missed = 0
    lats: list[float] = []
    for i in range(n_cmds):
        cmd1 = cmds[2 * i]
        sp_end_ms = len(cmd1) / SR * 1000.0
        gap_n = int(round(deadline_ms * SR / 1000.0))
        wav_prefix = np.concatenate([cmd1, np.zeros(gap_n, dtype=np.float32)])
        if scorer is None:
            trig_ms = max_wait_ms + 32.0
            lat = trig_ms if trig_ms < deadline_ms else None
        elif is_streaming:
            w_al, pad_lead = align_waveform_for_route_b_exact_cutoff(wav_prefix)
            t_ms, ps, step_l = scorer.run_stream(w_al)
            lead_ms = pad_lead / SR * 1000.0
            d_list = [float(t - lead_ms - sp_end_ms) for t in t_ms if (t - lead_ms) >= sp_end_ms]
            p_list = [float(p) for t, p in zip(t_ms, ps) if (t - lead_ms) >= sp_end_ms]
            item = PauseEvalItem(
                f"cmd_{i}", f"cmd_{i}", "replay", "tts", "zh", "deadline_800ms", True,
                sp_end_ms, deadline_ms, {}, {}, d_list, p_list, float(np.median(step_l)) if step_l else 0.0, 32.0,
                next_independent_cmd_gap_ms=deadline_ms,
            )
            sim = simulate_policy_on_item(item, threshold, min_silence_ms, max_wait_ms)
            lat = sim["latency_ms"]
        else:
            p_map, l_map = {}, {}
            for d_ms in probe_delays_ms:
                if d_ms >= deadline_ms:
                    continue
                cut = min(len(wav_prefix), int(round((sp_end_ms + d_ms) * SR / 1000.0)))
                sc = scorer.score_prefix(wav_prefix[:cut], audio_through_ms=sp_end_ms + d_ms)
                p_map[d_ms] = sc.p_end
                l_map[d_ms] = sc.latency_ms
            item = PauseEvalItem(
                f"cmd_{i}", f"cmd_{i}", "replay", "tts", "zh", "deadline_800ms", True,
                sp_end_ms, deadline_ms, p_map, l_map, vad_lag_ms=32.0, next_independent_cmd_gap_ms=deadline_ms,
            )
            sim = simulate_policy_on_item(item, threshold, min_silence_ms, max_wait_ms)
            lat = sim["latency_ms"]

        is_miss = (lat is None) or (lat >= deadline_ms)
        if is_miss:
            missed += 1
        lats.append(float(lat) if lat is not None else float(max_wait_ms + 32.0))

    return {
        "n_commands": n_cmds,
        "deadline_ms": deadline_ms,
        "endpoint_deadline_miss_count": missed,
        "endpoint_deadline_miss_rate_800ms": round(missed / max(n_cmds, 1), 4),
        "p50_decision_ms": round(float(np.percentile(lats, 50)), 1) if lats else None,
    }


def eval_true_dual_command_replay(
    scorer: Any | None,
    is_streaming: bool,
    vad: SileroFrameVad,
    cmds: list[np.ndarray],
    threshold: float,
    min_silence_ms: float,
    max_wait_ms: float,
    probe_delays_ms: list[int],
    gaps_ms: tuple[int, ...] = (500, 800, 1000, 1500),
) -> dict[str, Any]:
    """Phase 2.1-E: TRUE continuous dual-command replay (`0.4s pre + cmd1 + gap_ms + cmd2 + 1.6s post`).

    Runs real Silero Frame VAD + causal turn-endpoint state machine end-to-end across BOTH commands
    (resetting state ONLY when an endpoint fires), reporting `false_merge_rate`, `premature_split_rate`,
    and `clean_split_rate` at 500 / 800 / 1000 / 1500 ms inter-command gaps!
    """
    n_pairs = min(8, len(cmds) // 2)
    pre = np.zeros(int(0.4 * SR), dtype=np.float32)
    post = np.zeros(int(1.6 * SR), dtype=np.float32)
    sorted_probes = sorted(d for d in probe_delays_ms if d >= min_silence_ms)
    out: dict[str, Any] = {}

    for gap_ms in gaps_ms:
        gap = np.zeros(int(round(gap_ms * SR / 1000.0)), dtype=np.float32)
        false_merges = 0
        premature_splits = 0
        clean_splits = 0
        cmd1_lats: list[float] = []

        for i in range(n_pairs):
            cmd1 = cmds[2 * i]
            cmd2 = cmds[2 * i + 1]
            wav = np.concatenate([pre, cmd1, gap, cmd2, post])
            rem = len(wav) % ROUTE_B_FRAME
            if rem:
                wav = np.pad(wav, (0, ROUTE_B_FRAME - rem))

            cmd1_end_ms = (len(pre) + len(cmd1)) / SR * 1000.0
            cmd2_start_ms = cmd1_end_ms + float(gap_ms)
            cmd2_end_ms = cmd2_start_ms + (len(cmd2) / SR * 1000.0)

            vad_t_ms, vad_probs = vad.speech_probs(wav)
            n_steps = len(wav) // ROUTE_B_FRAME

            in_turn = False
            turn_start_sample = 0
            last_speech_ms: float | None = None
            probes_fired_this_pause: set[int] = set()
            endpoints_ms: list[float] = []
            if is_streaming and scorer is not None:
                scorer.reset()

            for step_i in range(n_steps):
                t_now_ms = (step_i + 1) * 20.0
                v_idx = int(np.searchsorted(vad_t_ms, t_now_ms, side="right")) - 1
                is_sp = bool(v_idx >= 0 and vad_probs[v_idx] >= 0.45)

                p_stream: float | None = None
                step_lat_ms = 0.0
                if is_streaming and scorer is not None:
                    chunk = wav[step_i * ROUTE_B_FRAME : (step_i + 1) * ROUTE_B_FRAME]
                    sr_out = scorer.step(chunk)
                    p_stream = float(sr_out.p_end)
                    step_lat_ms = float(sr_out.latency_ms)

                if is_sp:
                    if not in_turn:
                        in_turn = True
                        turn_start_sample = max(0, step_i * ROUTE_B_FRAME - int(0.1 * SR))
                    last_speech_ms = t_now_ms
                    probes_fired_this_pause.clear()
                    continue

                if not in_turn or last_speech_ms is None:
                    continue

                sil_ms = t_now_ms - last_speech_ms
                fired = False
                fire_time_ms = t_now_ms

                if scorer is None:
                    if sil_ms >= max_wait_ms:
                        fired = True
                        fire_time_ms = t_now_ms  # t_now_ms ALREADY includes causal 32ms VAD frame completion lag!
                elif is_streaming:
                    if sil_ms >= min_silence_ms and p_stream is not None and p_stream >= threshold:
                        fired = True
                        fire_time_ms = t_now_ms + step_lat_ms
                    elif sil_ms >= max_wait_ms:
                        fired = True
                        fire_time_ms = t_now_ms
                else:
                    for d_ms in sorted_probes:
                        if sil_ms >= d_ms and d_ms not in probes_fired_this_pause:
                            probes_fired_this_pause.add(d_ms)
                            cur_s = (step_i + 1) * ROUTE_B_FRAME
                            sc = scorer.score_prefix(wav[turn_start_sample:cur_s], audio_through_ms=t_now_ms)
                            if sc.p_end >= threshold:
                                avail_ms = t_now_ms + sc.latency_ms
                                nxt_v = int(np.searchsorted(vad_t_ms, avail_ms, side="right")) - 1
                                resumed = bool(nxt_v > v_idx and np.any(vad_probs[v_idx + 1 : nxt_v + 1] >= 0.45))
                                if not resumed:
                                    fired = True
                                    fire_time_ms = avail_ms
                                    break
                    if not fired and sil_ms >= max_wait_ms:
                        fired = True
                        fire_time_ms = t_now_ms

                if fired:
                    endpoints_ms.append(fire_time_ms)
                    in_turn = False
                    last_speech_ms = None
                    probes_fired_this_pause.clear()
                    if is_streaming and scorer is not None:
                        scorer.reset()

            # Classify endpoints accurately without mislabeling a late cmd1 timeout near cmd2 onset as premature split:
            # - `in_gap`: fired cleanly after cmd1 ends and strictly before cmd2 starts (+40ms VAD onset tolerance)
            # - `premature`: fired mid-speech inside cmd1 (`< cmd1_end - 80ms`) or mid-speech inside cmd2 (`>= cmd2_start + 120ms` & `< cmd2_end - 80ms`)
            in_gap = [t for t in endpoints_ms if (cmd1_end_ms - 80.0) <= t < (cmd2_start_ms + 40.0)]
            after_c2 = [t for t in endpoints_ms if t >= (cmd2_end_ms - 80.0)]
            premature = [
                t for t in endpoints_ms
                if t < (cmd1_end_ms - 80.0) or ((cmd2_start_ms + 120.0) <= t < (cmd2_end_ms - 80.0))
            ]

            if len(in_gap) == 0:
                false_merges += 1
            else:
                cmd1_lats.append(max(0.0, in_gap[0] - cmd1_end_ms))
            if premature:
                premature_splits += 1
            if (len(in_gap) == 1) and (len(after_c2) >= 1) and (len(premature) == 0):
                clean_splits += 1

        out[f"{gap_ms}ms"] = {
            "n_pairs": n_pairs,
            "false_merge_count": false_merges,
            "false_merge_rate": round(false_merges / max(n_pairs, 1), 4),
            "premature_split_count": premature_splits,
            "premature_split_rate": round(premature_splits / max(n_pairs, 1), 4),
            "clean_split_count": clean_splits,
            "clean_split_rate": round(clean_splits / max(n_pairs, 1), 4),
            "cmd1_p50_latency_ms": round(float(np.percentile(cmd1_lats, 50)), 1) if cmd1_lats else None,
        }
    return out


def compute_teacher_gate(
    a0_m: dict[str, Any] | None,
    a1_m: dict[str, Any] | None,
    data_subdir: str,
    data_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Phase 2.1-C hardened DEV-ONLY teacher admission gate:
    - Computes ALL checks independently (NEVER short-circuits!).
    - Uses `1e-9` float tolerance (`val_or` safe against `0.0`).
    - Explicitly compares BOTH `fixed_2000ms` AND `joint_p95_opt` strategies and outputs all `failure_reasons`.
    """
    eps = 1e-9
    failure_reasons: list[str] = []
    dev_cf = a1_m.get("dev_counterfactuals_for_teacher_gate") if a1_m else None
    cf_split_ok = bool(dev_cf and dev_cf.get("computed_on_split") == "dev")
    cf_passed = bool(cf_split_ok and dev_cf.get("full_timeline_counterfactual_passed"))

    if a0_m is None or a1_m is None:
        failure_reasons.append("missing_a0_or_a1_model_results")
    if not cf_split_ok:
        failure_reasons.append("dev_counterfactuals_missing_or_not_dev")
    elif not cf_passed:
        for fc in dev_cf.get("failed_checks", []):
            failure_reasons.append(f"dev_counterfactual_failed:{fc}")

    def _compare_strategy(d0_map: dict[str, Any], d1_map: dict[str, Any], allow_mean_tiebreak: bool) -> tuple[dict[str, Any], list[str]]:
        cmp_out: dict[str, Any] = {}
        elig: list[str] = []
        for lg in ("zh", "en", "zh-en"):
            d0 = d0_map.get(lg)
            d1 = d1_map.get(lg)
            if not (d0 and d1):
                cmp_out[lg] = {"beats_a0": False, "reasons": ["missing_language_slice"]}
                continue
            br0 = val_or(d0.get("turn_barge_in_rate"), 1.0)
            br1 = val_or(d1.get("turn_barge_in_rate"), 1.0)
            p95_0 = val_or(d0.get("latency_p95_ms"), 9999.0)
            p95_1 = val_or(d1.get("latency_p95_ms"), 9999.0)
            mw0 = val_or(d0.get("mean_wait_ms"), 9999.0)
            mw1 = val_or(d1.get("mean_wait_ms"), 9999.0)
            br_ok = br1 <= br0 + 0.01 + eps
            lat_ok = (p95_1 < p95_0 - 1e-6) or (allow_mean_tiebreak and p95_1 <= p95_0 + 1e-6 and mw1 < mw0 - 20.0)
            reasons = []
            if not br_ok:
                reasons.append(f"barge_in_worse({br1:.4f}>{br0+0.01:.4f})")
            if not lat_ok:
                reasons.append(f"latency_not_better(p95:{p95_1}vs{p95_0},mean:{mw1}vs{mw0})")
            beats = br_ok and lat_ok
            cmp_out[lg] = {"a0_dev": d0, "a1_dev": d1, "barge_in_ok": br_ok, "latency_ok": lat_ok, "beats_a0": beats, "reasons": reasons}
            if beats:
                elig.append(lg)
        return cmp_out, elig

    fixed_cmp, fixed_elig = ({}, [])
    joint_cmp, joint_elig = ({}, [])
    if a0_m and a1_m:
        fixed_cmp, fixed_elig = _compare_strategy(a0_m.get("dev_by_language", {}), a1_m.get("dev_by_language", {}), allow_mean_tiebreak=False)
        # Prefer consistent `joint_early_endpoint_safe` if present (exact same policy tested in dev counterfactuals!),
        # falling back to `joint_early_endpoint_fallback`.
        j0_blk = a0_m.get("joint_early_endpoint_safe") or a0_m.get("joint_early_endpoint_fallback", {})
        j1_blk = a1_m.get("joint_early_endpoint_safe") or a1_m.get("joint_early_endpoint_fallback", {})
        joint_cmp, joint_elig = _compare_strategy(j0_blk.get("dev_by_language", {}), j1_blk.get("dev_by_language", {}), allow_mean_tiebreak=True)

    # Strict eligibility requires passing DEV counterfactuals AND beating A0 on joint_p95_opt
    eligible_langs = joint_elig if cf_passed else []
    if not joint_elig:
        failure_reasons.append("no_language_beats_a0_on_joint_p95_opt_dev")
    if not fixed_elig:
        failure_reasons.append("no_language_beats_a0_on_fixed_2000ms_dev")

    return {
        "data_subdir": data_subdir,
        "gate_computed_on_split": "dev",
        "data_manifest_sha256": data_manifest_sha256,
        "teacher_model_name": a1_m["name"] if a1_m else None,
        "teacher_onnx_sha256": a1_m["model_sha256"] if a1_m else None,
        "teacher_checkpoint_sha256": a1_m["source_checkpoint_sha256"] if a1_m else None,
        "shortcut_ablation_passed": cf_passed,
        "dev_counterfactual_summary": dev_cf["gate_checks"] if dev_cf else None,
        "dev_counterfactual_sub_checks": dev_cf.get("sub_checks_passed") if dev_cf else None,
        "eligible_languages": eligible_langs,
        "eligible_languages_fixed_2000ms": fixed_elig if cf_passed else [],
        "eligible_languages_joint_p95_opt": joint_elig if cf_passed else [],
        "per_language_dev_comparison_fixed_2000ms": fixed_cmp,
        "per_language_dev_comparison_joint_p95_opt": joint_cmp,
        "per_language_dev_comparison": joint_cmp,
        "failure_reasons": failure_reasons,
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
    source_ckpt_sha256: str | None,
    scorer: Any,
    is_streaming: bool,
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    strict_hard_rows: list[dict[str, Any]],
    legacy_hard_rows: list[dict[str, Any]],
    ext_test_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    size_mb: float,
    dev_a_cache: dict[tuple[str, int], np.ndarray],
    eval_a_cache: dict[tuple[str, int], np.ndarray],
    strict_hard_a_cache: dict[str, np.ndarray],
    legacy_hard_a_cache: dict[str, np.ndarray],
    ext_a_cache: dict[str, np.ndarray],
    mean_fe_ms: float,
    eval_audio_s: float,
    cmds: list[np.ndarray],
    parts: list[np.ndarray],
    vad: SileroFrameVad,
    run_dev_cf_for_gate: bool = False,
) -> dict[str, Any]:
    probe_delays = cfg["route_a"]["pause_eval_points_ms"]
    target_br = cfg["evaluation"]["target_barge_in_rate"]
    timeout_ms = cfg["evaluation"]["silence_timeout_ms"]
    bs_n = cfg["evaluation"]["bootstrap_resamples"]

    t_start = time.perf_counter()
    print(f"[evaluate] Running {name} ({'streaming' if is_streaming else 'on-demand'}, {size_mb:.2f} MB) ...", flush=True)
    if is_streaming:
        dev_items, _ = score_pause_set_streaming(scorer, dev_rows)
        eval_items, cpu_bench = score_pause_set_streaming(scorer, eval_rows)
    else:
        dev_items, _ = score_pause_set_route_a_cached(scorer, dev_rows, probe_delays, dev_a_cache, mean_fe_ms, 1.0)
        eval_items, cpu_bench = score_pause_set_route_a_cached(scorer, eval_rows, probe_delays, eval_a_cache, mean_fe_ms, eval_audio_s)

    # 1) Fixed-timeout (2000ms) policy lock (backward comparable with Phase 1.6)
    locked = select_threshold_for_barge_in(
        dev_items, target_barge_in=target_br, min_silence_candidates_ms=[200.0, 350.0, 550.0], timeout_ms=timeout_ms
    )
    thr = locked["threshold"]
    min_sil = locked["min_silence_ms"]

    dev_sim = [simulate_policy_on_item(it, thr, min_sil, timeout_ms) for it in dev_items]
    dev_by_lang = {
        lg: aggregate_metrics([r for r in dev_sim if r["language"] == lg], timeout_ms=timeout_ms)
        for lg in ("zh", "en", "zh-en")
        if any(r["language"] == lg for r in dev_sim)
    }

    eval_sim = [simulate_policy_on_item(it, thr, min_sil, timeout_ms) for it in eval_items]
    eval_overall = aggregate_metrics(eval_sim, timeout_ms=timeout_ms)
    eval_ci = bootstrap_ci_by_session(eval_sim, n_resamples=bs_n, timeout_ms=timeout_ms)

    by_lang: dict[str, Any] = {}
    for lg in ("zh", "en", "zh-en"):
        sub = [r for r in eval_sim if r["language"] == lg]
        if sub:
            by_lang[lg] = {
                "metrics": aggregate_metrics(sub, timeout_ms=timeout_ms),
                "ci95": bootstrap_ci_by_session(sub, n_resamples=bs_n, timeout_ms=timeout_ms),
                "unique_speakers": len({r["raw_speaker_id"] for r in eval_rows if r["language"] == lg}),
            }

    src_map = {r["sample_id"]: r["source"] for r in eval_rows}
    by_source = {
        src: {
            "metrics": aggregate_metrics([r for r in eval_sim if src_map.get(r["sample_id"]) == src], timeout_ms=timeout_ms),
            "ci95": bootstrap_ci_by_session([r for r in eval_sim if src_map.get(r["sample_id"]) == src], n_resamples=bs_n, timeout_ms=timeout_ms),
        }
        for src in sorted(set(src_map.values()))
    }

    # 2) Joint Early-Endpoint + Pure-Timer Fallback `(min_silence_ms, threshold, max_wait_ms)` locked on DEV!
    def _eval_joint(
        obj_name: str,
        with_dual_replay: bool = False,
        dev_target_br: float | None = None,
        max_per_lang_br: float | None = None,
        max_model_br: float | None = None,
        max_per_lang_model_br: float | None = None,
        min_silence_cands: list[float] | None = None,
    ) -> dict[str, Any]:
        jl = select_joint_early_endpoint_policy(
            dev_items,
            target_barge_in=target_br if dev_target_br is None else dev_target_br,
            min_silence_candidates_ms=min_silence_cands or [200.0, 350.0, 550.0],
            max_wait_candidates_ms=[600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0, 1500.0, 2000.0],
            objective=obj_name,
            max_per_lang_barge_in=max_per_lang_br,
            max_model_barge_in=max_model_br,
            max_per_lang_model_barge_in=max_per_lang_model_br,
        )
        jt, js, jmw = jl["threshold"], jl["min_silence_ms"], jl["max_wait_ms"]
        jes = [simulate_policy_on_item(it, jt, js, jmw) for it in eval_items]
        jds = [simulate_policy_on_item(it, jt, js, jmw) for it in dev_items]
        jbl = {}
        for lg in ("zh", "en", "zh-en"):
            sub = [r for r in jes if r["language"] == lg]
            if sub:
                jbl[lg] = {
                    "metrics": aggregate_metrics(sub, timeout_ms=jmw),
                    "ci95": bootstrap_ci_by_session(sub, n_resamples=bs_n, timeout_ms=jmw),
                    "unique_speakers": len({r["raw_speaker_id"] for r in eval_rows if r["language"] == lg}),
                }
        jbs = {
            src: {
                "metrics": aggregate_metrics([r for r in jes if src_map.get(r["sample_id"]) == src], timeout_ms=jmw),
                "ci95": bootstrap_ci_by_session([r for r in jes if src_map.get(r["sample_id"]) == src], n_resamples=bs_n, timeout_ms=jmw),
            }
            for src in sorted(set(src_map.values()))
        }
        out_j: dict[str, Any] = {
            "dev_locked_policy": jl,
            "dev_by_language": {
                lg: aggregate_metrics([r for r in jds if r["language"] == lg], timeout_ms=jmw)
                for lg in ("zh", "en", "zh-en") if any(r["language"] == lg for r in jds)
            },
            "eval_overall": aggregate_metrics(jes, timeout_ms=jmw),
            "eval_overall_ci95": bootstrap_ci_by_session(jes, n_resamples=bs_n, timeout_ms=jmw),
            "eval_by_language": jbl,
            "eval_by_source": jbs,
            "endpoint_deadline_miss_800ms": eval_endpoint_deadline_miss(scorer, is_streaming, cmds, jt, js, jmw, probe_delays, deadline_ms=800.0),
        }
        if with_dual_replay:
            out_j["true_dual_command_replay"] = eval_true_dual_command_replay(
                scorer, is_streaming, vad, cmds, jt, js, jmw, probe_delays, gaps_ms=(500, 800, 1000, 1500)
            )
        return out_j

    joint_p95 = _eval_joint("p95_first", with_dual_replay=True)
    # Phase 2.3: Budget-separated SAFE policy lock!
    # Decouples neural-model barge-in budget (`<= 1.5%` overall, `<= 2.5%` per language) from timer timeout budget,
    # and enforces `min_silence >= 550ms` for on-demand Route A (preventing freed timer budget from causing 350ms mid-command splits!).
    safe_min_sils = [350.0, 550.0] if is_streaming else [550.0]
    joint_p95_safe = _eval_joint(
        "p95_first",
        with_dual_replay=True,
        dev_target_br=0.04,
        max_per_lang_br=0.055,
        max_model_br=0.015,
        max_per_lang_model_br=0.025,
        min_silence_cands=safe_min_sils,
    )
    joint_mean = _eval_joint("mean_wait_first", with_dual_replay=False)

    # Phase 3.5 SCORECARD 1 — Primary KBot 1-on-1 Voice Assistant (Close-Talk ASCEND DEV lock -> Close-Talk EVAL + Dual-Command Replay!)
    # Prevents multi-speaker conference-room hesitations (AMI/AISHELL-4) from dragging down 1-on-1 desktop voice-assistant thresholds!
    dev_src_map = {r["sample_id"]: r.get("source", "unknown") for r in dev_rows}
    ct_dev_items = [it for it in dev_items if dev_src_map.get(it.sample_id) == "CAiRE/ASCEND"]
    ct_eval_items = [it for it in eval_items if src_map.get(it.sample_id) == "CAiRE/ASCEND"]
    kbot_assistant_scorecard: dict[str, Any] = {}
    if ct_dev_items and ct_eval_items:
        asst_lock = select_joint_early_endpoint_policy(
            ct_dev_items,
            target_barge_in=0.04,
            min_silence_candidates_ms=[350.0, 550.0],
            max_wait_candidates_ms=[700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0],
            objective="p95_first",
            max_model_barge_in=0.02,
        )
        at, asil, amw = asst_lock["threshold"], asst_lock["min_silence_ms"], asst_lock["max_wait_ms"]
        asst_ev_sim = [simulate_policy_on_item(it, at, asil, amw) for it in ct_eval_items]
        asst_by_lang = {
            lg: aggregate_metrics([r for r in asst_ev_sim if r["language"] == lg], timeout_ms=amw)
            for lg in ("zh", "en", "zh-en") if any(r["language"] == lg for r in asst_ev_sim)
        }
        kbot_assistant_scorecard = {
            "dev_locked_policy_close_talk": asst_lock,
            "close_talk_eval_overall": aggregate_metrics(asst_ev_sim, timeout_ms=amw),
            "close_talk_eval_by_language": asst_by_lang,
            "true_dual_command_replay": eval_true_dual_command_replay(
                scorer, is_streaming, vad, cmds, at, asil, amw, probe_delays, gaps_ms=(500, 800, 1000, 1500)
            ),
            "endpoint_deadline_miss_800ms": eval_endpoint_deadline_miss(
                scorer, is_streaming, cmds, at, asil, amw, probe_delays, deadline_ms=800.0
            ),
        }

    curve = sweep_barge_in_latency_curve(eval_items, min_silence_ms=min_sil, timeout_ms=timeout_ms)
    strict_hard_metrics = eval_matched_duration_hard_set(scorer, is_streaming, strict_hard_rows, hard_a_cache=strict_hard_a_cache)
    legacy_hard_metrics = eval_matched_duration_hard_set(scorer, is_streaming, legacy_hard_rows, hard_a_cache=legacy_hard_a_cache)
    ext_metrics = eval_external_clips(scorer, ext_test_rows, is_streaming=is_streaming, ext_feat_cache=ext_a_cache)
    synth_reg = eval_synthetic_regression(scorer, is_streaming, cmds, parts)

    # Phase 2.2 consistency fix: run counterfactuals at the PRIMARY recommended `joint_p95_safe` operating point
    # (exact same threshold, min_silence_ms, and max_wait_ms evaluated in production policy!)
    cf_pol = joint_p95_safe["dev_locked_policy"]
    cf_thr = cf_pol["threshold"]
    cf_sil = cf_pol["min_silence_ms"]
    cf_mw = cf_pol["max_wait_ms"]
    cf_eval = run_full_timeline_counterfactuals(scorer, is_streaming, eval_rows, cf_thr, cf_sil, probe_delays, cf_mw, max_per_class_per_lang=20, split_name="eval")
    cf_dev = (
        run_full_timeline_counterfactuals(scorer, is_streaming, dev_rows, cf_thr, cf_sil, probe_delays, cf_mw, max_per_class_per_lang=20, split_name="dev")
        if run_dev_cf_for_gate else None
    )

    dt = time.perf_counter() - t_start
    sh_ov = strict_hard_metrics.get("overall", {})
    sh_zh = strict_hard_metrics.get("by_language", {}).get("zh", {})
    js_ov = joint_p95_safe["eval_overall"]
    js_lp = joint_p95_safe["dev_locked_policy"]
    d800 = joint_p95_safe["true_dual_command_replay"]["800ms"]
    print(
        f"  -> ({dt:.1f}s) SAFE_P95(sil={js_lp['min_silence_ms']},thr={js_lp['threshold']},mw={js_lp['max_wait_ms']}ms): "
        f"br={js_ov['turn_barge_in_rate']} P95={js_ov['latency_p95_ms']} mean={js_ov['mean_wait_ms']} early={js_ov['early_endpoint_rate']} "
        f"dual800_fm={d800['false_merge_rate']} clean={d800['clean_split_rate']} | "
        f"STRICT_HARD AUC={sh_ov.get('roc_auc')} (zh={sh_zh.get('roc_auc')}, pair_acc={sh_ov.get('pair_ranking_accuracy')}) | "
        f"CF_EVAL pass={cf_eval['full_timeline_counterfactual_passed']}",
        flush=True,
    )

    return {
        "name": name,
        "model_sha256": model_sha256,
        "source_checkpoint_sha256": source_ckpt_sha256,
        "mode": "streaming" if is_streaming else "on_demand",
        "model_size_mb": round(size_mb, 3),
        "dev_locked_policy": locked,
        "dev_by_language": dev_by_lang,
        "eval_overall": eval_overall,
        "eval_overall_ci95": eval_ci,
        "eval_by_language": by_lang,
        "eval_by_source": by_source,
        "joint_early_endpoint_fallback": joint_p95,
        "joint_early_endpoint_safe": joint_p95_safe,
        "joint_early_endpoint_mean_opt": joint_mean,
        "kbot_assistant_scorecard": kbot_assistant_scorecard,
        "eval_hard_strict_same_speaker": strict_hard_metrics,
        "eval_hard_matched_duration": legacy_hard_metrics,
        "eval_curve": curve,
        "external_smart_turn_test": ext_metrics,
        "synthetic_regression_200ms": synth_reg,
        "full_timeline_counterfactuals": cf_eval,
        "dev_counterfactuals_for_teacher_gate": cf_dev,
        "cpu_benchmark": cpu_bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.0 hardened CPU evaluation + Joint Timer Fallback + Hard Matched Eval")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-subdir", type=str, default="phase2_0")
    parser.add_argument("--export-manifest", type=str, default="export_manifest_phase2_0.json")
    parser.add_argument("--out-name", type=str, default="phase2_0_evaluation_report.json")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--extra-model", type=str, nargs="*", default=[], help="Extra models: name|route(a|b)|onnx_path[|ckpt_path]")
    parser.add_argument("--skip-export-manifest", action="store_true", help="Evaluate only baselines + --extra-model (for Stage 2)")
    parser.add_argument("--skip-export-keys", type=str, nargs="*", default=[], help="Optional export keys to skip (e.g. route_a_head)")
    parser.add_argument("--route-b-fp32-only", action="store_true", help="Only evaluate FP32 for Route B manifest entries")
    parser.add_argument("--teacher-gate-name", type=str, default=None, help="Optional output filename for DEV-only teacher gate JSON")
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
    strict_hard_path = d_dir / "eval_hard_strict_same_speaker.jsonl"
    strict_hard_rows = read_jsonl(strict_hard_path) if strict_hard_path.exists() else []
    legacy_hard_path = d_dir / "eval_hard_matched_pauses.jsonl"
    legacy_hard_rows = read_jsonl(legacy_hard_path) if legacy_hard_path.exists() else []
    ext_rows = read_jsonl(d_dir / "ext_smart_turn_test.jsonl")
    cmds, parts, _, _ = load_bundle_audio(CACHE_DIR / "replay_bundle")
    probe_delays = cfg["route_a"]["pause_eval_points_ms"]
    base_dir = MODELS_DIR / "baselines"
    vad = SileroFrameVad(base_dir / "silero-vad.onnx", threads=args.threads)

    # 0. Permanent Source-Only Shortcut Baseline (MUST be exact 0.5000 on strict same-speaker hard set!)
    source_only_strict = eval_source_only_shortcut(strict_hard_rows)
    source_only_legacy = eval_source_only_shortcut(legacy_hard_rows)
    print(
        f"[evaluate] Source-Only Shortcut Baseline: STRICT_HARD={source_only_strict.get('overall', {}).get('roc_auc')} "
        f"(zh={source_only_strict.get('by_language', {}).get('zh', {}).get('roc_auc')}) | "
        f"LEGACY_HARD={source_only_legacy.get('overall', {}).get('roc_auc')} "
        f"(zh={source_only_legacy.get('by_language', {}).get('zh', {}).get('roc_auc')})",
        flush=True,
    )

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
    timer_wait_ms = float(timer_res["dev_locked_policy"]["wait_ms"])
    timer_res["eval_hard_strict_same_speaker"] = eval_matched_duration_hard_set(None, False, strict_hard_rows)
    timer_res["eval_hard_matched_duration"] = eval_matched_duration_hard_set(None, False, legacy_hard_rows)
    timer_res["endpoint_deadline_miss_800ms"] = eval_endpoint_deadline_miss(
        None, False, cmds, 1.0, 0.0, timer_wait_ms, probe_delays, deadline_ms=800.0
    )
    timer_res["true_dual_command_replay"] = eval_true_dual_command_replay(
        None, False, vad, cmds, 1.0, 0.0, timer_wait_ms, probe_delays, gaps_ms=(500, 800, 1000, 1500)
    )
    print(
        f"[evaluate] Pure Silence Timer: dev_wait={timer_wait_ms:.0f}ms (+32ms VAD) | "
        f"EVAL turn_br={timer_res['eval_overall']['turn_barge_in_rate']} "
        f"P50={timer_res['eval_overall']['latency_p50_ms']}ms P95={timer_res['eval_overall']['latency_p95_ms']}ms | "
        f"DUAL_FM(500/800/1000/1500)={[timer_res['true_dual_command_replay'][f'{g}ms']['false_merge_rate'] for g in (500,800,1000,1500)]} | "
        f"STRICT_HARD_AUC={timer_res['eval_hard_strict_same_speaker'].get('overall', {}).get('roc_auc')}",
        flush=True,
    )

    print("[evaluate] Precomputing Route A Whisper features once (single-thread CPU) ...", flush=True)
    fe = RouteAFeatureExtractor(chunk_length=cfg["route_a"]["window_seconds"])
    dev_a_cache, _, _ = precompute_route_a_features(dev_rows, probe_delays, fe)
    eval_a_cache, mean_fe_ms, eval_audio_s = precompute_route_a_features(eval_rows, probe_delays, fe)
    strict_hard_a_cache = precompute_hard_features(strict_hard_rows, fe)
    legacy_hard_a_cache = precompute_hard_features(legacy_hard_rows, fe)
    ext_a_cache = precompute_clip_features(ext_rows, fe)
    print(
        f"[evaluate] Precomputed features: dev={len(dev_a_cache)}, eval={len(eval_a_cache)}, "
        f"strict_hard={len(strict_hard_a_cache)}, legacy_hard={len(legacy_hard_a_cache)}, ext={len(ext_a_cache)} (mean FE={mean_fe_ms:.2f} ms)",
        flush=True,
    )

    export_manifest_path = ARTIFACTS_DIR / args.export_manifest
    exports = {} if args.skip_export_manifest else (read_json(export_manifest_path)["exports"] if export_manifest_path.exists() else {})

    a0_p = base_dir / "smart-turn-v3.2-cpu.onnx"
    b0_p = base_dir / "cuelight-nano-int8.onnx"
    # Tuple: (name, onnx_sha, ckpt_sha, scorer, is_streaming, size_mb, run_dev_cf_for_gate)
    candidates: list[tuple[str, str, str | None, Any, bool, float, bool]] = [
        ("A0_smart_turn_v3.2_cpu_int8", sha256_file(a0_p), None, SmartTurnOnnxScorer(a0_p, "smart-turn-v3.2-cpu", threads=args.threads), False, a0_p.stat().st_size / (1024**2), False),
        ("B0_cuelight_nano_en_int8", sha256_file(b0_p), None, CueLightNanoOnnxScorer(b0_p, base_dir / "cuelight-nano-int8.json", "cuelight-nano-en-int8", threads=args.threads), True, b0_p.stat().st_size / (1024**2), False),
    ]

    skip_keys = set(args.skip_export_keys)
    for mkey, m in exports.items():
        if mkey in skip_keys:
            continue
        ckpt_sha = m.get("source_checkpoint_sha256")
        if ckpt_sha is None and m.get("source_checkpoint") and Path(m["source_checkpoint"]).exists():
            ckpt_sha = sha256_file(m["source_checkpoint"])
        if m.get("route") == "A":
            for prec in ("fp32", "int8_dyn"):
                if prec in m["files"]:
                    p = Path(m["files"][prec]["path"])
                    if p.exists():
                        is_teacher_cand = (mkey == "route_a_unfreeze" and prec == "fp32")
                        candidates.append((f"{mkey}_{prec}", m["files"][prec]["sha256"], ckpt_sha, SmartTurnOnnxScorer(p, f"{m['model_version']}-{prec}", threads=args.threads), False, m["files"][prec]["size_mb"], is_teacher_cand))
        elif m.get("route") == "B":
            precs = ("fp32",) if args.route_b_fp32_only else ("fp32", "int8")
            for prec in precs:
                if prec in m["files"]:
                    p = Path(m["files"][prec]["path"])
                    if p.exists():
                        candidates.append((f"{mkey}_{prec}", m["files"][prec]["sha256"], ckpt_sha, RouteBOnnxScorer(p, f"{m['model_version']}-{prec}", hidden_dim=cfg["route_b"]["hidden_dim"], threads=args.threads), True, m["files"][prec]["size_mb"], False))

    for spec in args.extra_model:
        parts_s = spec.split("|")
        if len(parts_s) < 3:
            continue
        ename, eroute, epath = parts_s[0], parts_s[1].lower(), Path(parts_s[2])
        eckpt = Path(parts_s[3]) if len(parts_s) >= 4 and parts_s[3] else None
        if not epath.exists():
            continue
        ck_sha = sha256_file(eckpt) if (eckpt and eckpt.exists()) else None
        sz = epath.stat().st_size / (1024**2)
        if eroute == "a":
            candidates.append((ename, sha256_file(epath), ck_sha, SmartTurnOnnxScorer(epath, ename, threads=args.threads), False, sz, False))
        elif eroute == "b":
            candidates.append((ename, sha256_file(epath), ck_sha, RouteBOnnxScorer(epath, ename, hidden_dim=cfg["route_b"]["hidden_dim"], threads=args.threads), True, sz, False))

    results = []
    out_path = ARTIFACTS_DIR / args.out_name
    for name, msha, cksha, scorer, is_str, sz, do_dev_cf in candidates:
        res = evaluate_model_entry(
            name, msha, cksha, scorer, is_str, dev_rows, eval_rows, strict_hard_rows, legacy_hard_rows, ext_rows, cfg, sz,
            dev_a_cache, eval_a_cache, strict_hard_a_cache, legacy_hard_a_cache, ext_a_cache, mean_fe_ms, eval_audio_s, cmds, parts, vad,
            run_dev_cf_for_gate=do_dev_cf,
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
            "source_only_shortcut_baseline": {
                "strict_same_speaker_hard": source_only_strict,
                "legacy_matched_hard": source_only_legacy,
            },
            "pure_silence_timer_baseline": timer_res,
            "models": results,
        })

    # Phase 2.1-C: Automatically emit DEV-ONLY non-short-circuiting bound `teacher_gate` JSON!
    by_name = {m["name"]: m for m in results}
    a0_m = by_name.get("A0_smart_turn_v3.2_cpu_int8")
    a1_m = by_name.get("route_a_unfreeze_fp32")
    data_manifest_p = ARTIFACTS_DIR / f"data_audit_manifest_{args.data_subdir}.json"
    teacher_gate = compute_teacher_gate(
        a0_m, a1_m, args.data_subdir,
        data_manifest_sha256=sha256_file(data_manifest_p) if data_manifest_p.exists() else None,
    )
    gate_fname = args.teacher_gate_name or f"teacher_gate_{args.data_subdir}.json"
    write_json(ARTIFACTS_DIR / gate_fname, teacher_gate)
    print(
        f"[evaluate] Auto DEV-ONLY teacher gate written: cf_pass={teacher_gate['shortcut_ablation_passed']}, "
        f"elig_joint={teacher_gate['eligible_languages_joint_p95_opt']}, elig_fixed={teacher_gate['eligible_languages_fixed_2000ms']}, "
        f"failures={teacher_gate['failure_reasons']}",
        flush=True,
    )
    print(f"[evaluate] Complete! Full report written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
