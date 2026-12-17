"""Unit tests for Phase 2.0 Stage 1/2/3 invariants:
1. Raw timeline adjacency preservation when short/long utterances are filtered out (NO fabricated >=1.5s gaps!).
2. Multi-speaker crosstalk_after exclusion & Praat TextGrid parsing.
3. Matched-duration hard evaluation set (identical pos/neg durations -> Pure Silence Timer ROC-AUC == 0.50).
4. Teacher gate hardening: zero-safe `val_or(0.0, 1.0) == 0.0`, rejects `eval`-computed gate, rejects bad SHA-256.
5. Joint early-endpoint + pure-timer fallback policy search (`early_endpoint_rate`, `false_merge_rate_at_800ms_gap`).
6. Route B `dual_head=True` exact seq-vs-step streaming parity.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluate import eval_matched_duration_hard_set
from kvoice_td.common import sha256_file
from kvoice_td.metrics import (
    PauseEvalItem,
    select_joint_early_endpoint_policy,
    simulate_policy_on_item,
    val_or,
)
from kvoice_td.models_b import CausalGRUTurnModel
from kvoice_td.timeline import (
    RawUtterance,
    build_matched_duration_hard_eval,
    build_unified_timelines,
    parse_praat_textgrid,
)
from train_b import check_teacher_admission, verify_streaming_equivalence


class _EnergyStubVad:
    def speech_probs(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(wav) // 512
        times = np.array([((i + 1) * 512 / 16000.0) * 1000.0 for i in range(n)], dtype=np.float64)
        probs = np.zeros(n, dtype=np.float32)
        for i in range(n):
            blk = wav[i * 512 : (i + 1) * 512]
            probs[i] = 0.9 if float(np.sqrt(np.mean(blk * blk))) > 0.05 else 0.01
        return times, probs


def _tone(dur_s: float) -> np.ndarray:
    t = np.arange(int(dur_s * 16000), dtype=np.float32) / 16000.0
    return 0.3 * np.sin(2.0 * np.pi * 440.0 * t)


def test_raw_adjacency_preserved_when_middle_short_utterance_filtered() -> None:
    """CRITICAL Phase 2.0 fix: dropping a 0.25s utterance sitting 0.3s after U0 MUST NOT turn U0 into `turn_end`!"""
    vad = _EnergyStubVad()
    # Original timeline:
    #   U0: [0.0, 1.0] (kept)
    #   U1_short: [1.3, 1.55] (filtered out: < 0.5s, wav=None, keep=False!) -> raw_next_gap after U0 is 0.3s!
    #   U2: [4.0, 5.0] (kept, session end -> genuine turn_end!)
    # Without the Phase 2.0 fix, dropping U1_short would make U2 - U0 = 3.0s >= 1.5s and falsely label U0 as turn_end!
    utts = [
        RawUtterance("u0", "s1:u0", "test", "apache-2.0", "eval", "sesA", "spk1", "zh", 0.0, 1.0, "我先说一下这个情况", _tone(1.0), keep=True),
        RawUtterance("u1_short", "s1:u1", "test", "apache-2.0", "eval", "sesA", "spk1", "zh", 1.3, 1.55, "对", None, keep=False),
        RawUtterance("u2", "s1:u2", "test", "apache-2.0", "eval", "sesA", "spk1", "zh", 4.0, 5.0, "最后我们确认这个方案", _tone(1.0), keep=True),
        # U3 has crosstalk_after=True -> MUST also be excluded as unknown even at session end!
        RawUtterance("u3_xtalk", "s2:u3", "test", "apache-2.0", "eval", "sesB", "spk2", "zh", 0.0, 1.0, "这个方案我觉得可行", _tone(1.0), keep=True, crosstalk_after=True),
    ]

    with tempfile.TemporaryDirectory() as td:
        res = build_unified_timelines(utts, vad, Path(td), seed=42, max_stream_s=20.0)
        ends = [p for p in res["pauses"] if p["is_turn_end"]]
        end_tids = {p["turn_id"] for p in ends}
        assert "s1:u0" not in end_tids, f"BUG: U0 falsely labeled turn_end despite 0.3s filtered neighbor! {ends}"
        assert "s2:u3" not in end_tids, f"BUG: U3 falsely labeled turn_end despite crosstalk_after! {ends}"
        assert end_tids == {"s1:u2"}, f"Expected ONLY s1:u2 as turn_end, got {end_tids}"
        # Stream should also split between u0 and u2 rather than stitching across filtered u1_short!
        eval_streams = res["sessions_by_split"].get("eval", [])
        for st in eval_streams:
            assert not ("s1:u0" in st["turn_ids"] and "s1:u2" in st["turn_ids"]), "Stream spliced across filtered utterance!"


def test_praat_textgrid_parser() -> None:
    sample_tg = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 10.0
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "001-M"
        xmin = 0
        xmax = 10.0
        intervals: size = 2
        intervals [1]:
            xmin = 0.0
            xmax = 1.5
            text = ""
        intervals [2]:
            xmin = 1.5
            xmax = 4.2
            text = "大家好今天开会"
    item [2]:
        class = "IntervalTier"
        name = "002-F"
        xmin = 0
        xmax = 10.0
        intervals: size = 1
        intervals [1]:
            xmin = 5.0
            xmax = 7.0
            text = "好的没问题"
'''
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sample.TextGrid"
        p.write_text(sample_tg, encoding="utf-8")
        ivs = parse_praat_textgrid(p)
        non_empty = [x for x in ivs if x["text"]]
        assert len(non_empty) == 2
        assert non_empty[0]["speaker"] == "001-M" and abs(non_empty[0]["xmin"] - 1.5) < 1e-6
        assert non_empty[1]["speaker"] == "002-F" and non_empty[1]["text"] == "好的没问题"


def test_matched_duration_hard_eval_gives_timer_chance_auc() -> None:
    eval_pauses = []
    for i in range(20):
        dur = 250.0 + i * 35.0
        eval_pauses.append({
            "sample_id": f"neg_{i}", "turn_id": f"tn_{i}", "language": "zh", "is_turn_end": False,
            "speech_end_ms": 1000.0, "pause_duration_ms": dur, "audio_path": "dummy.wav",
        })
        eval_pauses.append({
            "sample_id": f"pos_{i}", "turn_id": f"tp_{i}", "language": "zh", "is_turn_end": True,
            "speech_end_ms": 1000.0, "pause_duration_ms": 1500.0, "audio_path": "dummy.wav",
        })

    hard_rows, summary = build_matched_duration_hard_eval(eval_pauses, seed=42)
    assert summary["total_pairs"] == 20
    assert summary["by_language"]["zh"]["pos_mean_matched_ms"] == summary["by_language"]["zh"]["neg_mean_matched_ms"]
    assert summary["by_language"]["zh"]["max_pair_duration_diff_ms"] == 0.0

    # Pure silence timer (scorer=None) MUST get exact 0.5000 ROC-AUC!
    timer_hard = eval_matched_duration_hard_set(None, False, hard_rows)
    assert abs(timer_hard["overall"]["roc_auc"] - 0.5) < 1e-6, f"Expected 0.50 AUC for timer, got {timer_hard}"


def test_teacher_gate_zero_safe_dev_only_and_hash_verified() -> None:
    # 1) Zero-value bug fix
    assert val_or(0.0, 1.0) == 0.0
    assert val_or(None, 1.0) == 1.0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ckpt_p = td_p / "teacher.pt"
        ckpt_p.write_bytes(b"fake-teacher-checkpoint-weights-v2")
        real_sha = sha256_file(ckpt_p)

        # 2) Reject gate computed on eval
        g_eval = td_p / "gate_eval.json"
        g_eval.write_text(json.dumps({
            "gate_computed_on_split": "eval",
            "shortcut_ablation_passed": True,
            "eligible_languages": ["zh"],
            "teacher_checkpoint_sha256": real_sha,
        }), encoding="utf-8")
        ok, _, _ = check_teacher_admission(g_eval, ckpt_p)
        assert not ok, "Teacher gate MUST reject gate computed on eval!"

        # 3) Reject gate with mismatched checkpoint SHA-256
        g_bad_sha = td_p / "gate_bad_sha.json"
        g_bad_sha.write_text(json.dumps({
            "gate_computed_on_split": "dev",
            "shortcut_ablation_passed": True,
            "eligible_languages": ["zh"],
            "teacher_checkpoint_sha256": "0" * 64,
        }), encoding="utf-8")
        ok, _, _ = check_teacher_admission(g_bad_sha, ckpt_p)
        assert not ok, "Teacher gate MUST reject mismatched checkpoint SHA-256!"

        # 4) Accept valid dev gate with exact matching SHA-256
        g_ok = td_p / "gate_ok.json"
        g_ok.write_text(json.dumps({
            "gate_computed_on_split": "dev",
            "shortcut_ablation_passed": True,
            "eligible_languages": ["zh", "en"],
            "teacher_checkpoint_sha256": real_sha,
        }), encoding="utf-8")
        ok, langs, _ = check_teacher_admission(g_ok, ckpt_p)
        assert ok and langs == {"zh", "en"}


def test_joint_early_endpoint_plus_timer_fallback() -> None:
    # Construct items where model confidently endpoints 80% of positives at 350ms,
    # misses 20% of positives (caught by max_wait=900ms timer fallback!), and has 0% barge-in on 500ms mid-turn pauses.
    items = []
    for i in range(10):
        items.append(PauseEvalItem(
            f"neg_{i}", f"tn_{i}", "m1", "s1", "zh", "mid", False, 1000.0, 500.0,
            {200: 0.1, 350: 0.15}, {200: 25.0, 350: 25.0}, vad_lag_ms=32.0,
        ))
    for i in range(8):
        items.append(PauseEvalItem(
            f"pos_fast_{i}", f"tpf_{i}", "m1", "s1", "zh", "end", True, 1000.0, 1500.0,
            {200: 0.4, 350: 0.92, 550: 0.95}, {200: 25.0, 350: 25.0, 550: 25.0}, vad_lag_ms=32.0,
        ))
    for i in range(2):
        items.append(PauseEvalItem(
            f"pos_slow_{i}", f"tps_{i}", "m1", "s1", "zh", "end", True, 1000.0, 1500.0,
            {200: 0.05, 350: 0.08, 550: 0.10}, {200: 25.0, 350: 25.0, 550: 25.0}, vad_lag_ms=32.0,
        ))

    pol = select_joint_early_endpoint_policy(
        items, target_barge_in=0.05, min_silence_candidates_ms=[200.0, 350.0], max_wait_candidates_ms=[600.0, 800.0, 900.0, 2000.0]
    )
    assert pol["reachable"] is True
    assert pol["max_wait_ms"] == 600.0  # 600+32=632 > 500ms neg pause -> 0% barge-in, P95=632ms!
    dm = pol["dev_metrics"]
    assert dm["turn_barge_in_rate"] == 0.0
    assert dm["early_endpoint_rate"] == 0.8
    assert dm["latency_p50_ms"] < 420.0
    assert dm["latency_p95_ms"] == 632.0
    assert dm["false_merge_rate_at_800ms_gap"] == 0.0


def test_route_b_dual_head_streaming_parity() -> None:
    model = CausalGRUTurnModel(dual_head=True).eval()
    eq = verify_streaming_equivalence(model)
    assert eq["equivalence_ok"] is True, f"Dual-head Route B broke streaming parity: {eq}"


if __name__ == "__main__":
    test_raw_adjacency_preserved_when_middle_short_utterance_filtered()
    test_praat_textgrid_parser()
    test_matched_duration_hard_eval_gives_timer_chance_auc()
    test_teacher_gate_zero_safe_dev_only_and_hash_verified()
    test_joint_early_endpoint_plus_timer_fallback()
    test_route_b_dual_head_streaming_parity()
    print("ALL PHASE 2.0 INVARIANT TESTS PASSED!")
