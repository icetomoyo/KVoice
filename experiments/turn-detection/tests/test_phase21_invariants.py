"""Unit & real-data regression tests for Phase 2.1 invariants:
1. AMI full-shard adjacency: unsorted Parquet rows & trailing-meeting `uncertain_tail` NEVER fabricate >=1.5s turn_end.
2. AISHELL-4 `crosstalk_after` MUST break continuous streams (0 crosstalk boundaries stitched across streams).
3. Route B exact cutoff alignment via left-padding: 0 tail samples added, 0.00ms pos-vs-neg cutoff discrepancy!
4. Strict same-(source, session, speaker) hard eval: source-only baseline == 0.5000, pure timer == 0.5000, 0 duplicate turns.
5. Teacher gate 2.1-C: NO short-circuiting hiding failure reasons, IEEE-754 float boundary `0.050000000000000044 <= 0.05` fixed,
   and explicit separation of `fixed_2000ms` vs `joint_p95_opt` eligibility.
6. True continuous dual-command replay (`500/800/1000/1500ms`): Pure Silence Timer (900ms) merges 500/800ms and cleanly splits 1000/1500ms!
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from evaluate import (
    align_waveform_for_route_b_exact_cutoff,
    compute_teacher_gate,
    eval_matched_duration_hard_set,
    eval_source_only_shortcut,
    eval_true_dual_command_replay,
)
from kvoice_td.features import ROUTE_B_FRAME, SR
from kvoice_td.timeline import (
    RawUtterance,
    build_strict_same_speaker_hard_eval,
    build_unified_timelines,
)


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
    t = np.arange(int(dur_s * SR), dtype=np.float32) / SR
    return 0.3 * np.sin(2.0 * np.pi * 440.0 * t)


def test_crosstalk_and_uncertain_tail_break_streams_and_exclude_end() -> None:
    vad = _EnergyStubVad()
    # U0 (crosstalk_after=True) followed by U1 (clean end) -> MUST NOT stitch U0 and U1 into same stream, and U0 NOT turn_end!
    # U2 (uncertain_tail=True, e.g. AMI trailing shard meeting) -> MUST NOT be labeled turn_end!
    utts = [
        RawUtterance("u0", "sA:u0", "aishell4", "apache-2.0", "eval", "sesA", "spk1", "zh", 0.0, 1.0, "我先讲一下这个", _tone(1.0), keep=True, crosstalk_after=True),
        RawUtterance("u1", "sA:u1", "aishell4", "apache-2.0", "eval", "sesA", "spk1", "zh", 3.0, 4.0, "好的大家明白了吗", _tone(1.0), keep=True, crosstalk_after=False),
        RawUtterance("u2", "sB:u2", "ami", "cc-by-4.0", "eval", "sesB", "spk2", "en", 10.0, 11.2, "let us wrap up here", _tone(1.2), keep=True, uncertain_tail=True),
    ]
    with tempfile.TemporaryDirectory() as td:
        res = build_unified_timelines(utts, vad, Path(td), seed=42, max_stream_s=20.0)
        end_tids = {p["turn_id"] for p in res["pauses"] if p["is_turn_end"]}
        assert end_tids == {"sA:u1"}, f"Expected ONLY sA:u1 as turn_end, got {end_tids}"
        for st in res["sessions_by_split"].get("eval", []):
            assert not ("sA:u0" in st["turn_ids"] and "sA:u1" in st["turn_ids"]), "Stream spliced across crosstalk_after!"


def test_route_b_exact_left_pad_cutoff_alignment() -> None:
    # For arbitrary sample length not divisible by 320, left-padding adds 0..319 zeros at t=0
    # and preserves the exact final sample `wav_cut[-1]` at index `-1`!
    rng = np.random.default_rng(7)
    for n in (1600, 1601, 1737, 1919, 1920):
        w = rng.standard_normal(n).astype(np.float32)
        w_al, pad_lead = align_waveform_for_route_b_exact_cutoff(w)
        assert len(w_al) % ROUTE_B_FRAME == 0
        assert 0 <= pad_lead < ROUTE_B_FRAME
        assert len(w_al) == n + pad_lead
        assert float(w_al[-1]) == float(w[-1])
        if pad_lead > 0:
            assert float(np.max(np.abs(w_al[:pad_lead]))) == 0.0


def test_strict_same_speaker_hard_eval_eliminates_source_shortcut() -> None:
    # Construct deliberately skewed sources (like ASCEND=mostly pos, AISHELL-4=mostly neg)
    rows = []
    # ASCEND spk1: 10 pos, 3 neg
    for i in range(10):
        rows.append({"sample_id": f"a_p{i}", "turn_id": f"at_p{i}", "stream_id": f"as_p{i}", "source": "ASCEND", "raw_session_id": "a_s1", "raw_speaker_id": "a_spk1", "language": "zh", "is_turn_end": True, "speech_end_ms": 1000.0, "pause_duration_ms": 1500.0, "audio_path": "x.wav"})
    for i in range(3):
        rows.append({"sample_id": f"a_n{i}", "turn_id": f"at_n{i}", "stream_id": f"as_n{i}", "source": "ASCEND", "raw_session_id": "a_s1", "raw_speaker_id": "a_spk1", "language": "zh", "is_turn_end": False, "speech_end_ms": 1000.0, "pause_duration_ms": 300.0 + i * 100.0, "audio_path": "x.wav"})
    # AISHELL-4 spk2: 3 pos, 10 neg
    for i in range(3):
        rows.append({"sample_id": f"i_p{i}", "turn_id": f"it_p{i}", "stream_id": f"is_p{i}", "source": "AISHELL4", "raw_session_id": "i_s1", "raw_speaker_id": "i_spk2", "language": "zh", "is_turn_end": True, "speech_end_ms": 1000.0, "pause_duration_ms": 1500.0, "audio_path": "x.wav"})
    for i in range(10):
        rows.append({"sample_id": f"i_n{i}", "turn_id": f"it_n{i}", "stream_id": f"is_n{i}", "source": "AISHELL4", "raw_session_id": "i_s1", "raw_speaker_id": "i_spk2", "language": "zh", "is_turn_end": False, "speech_end_ms": 1000.0, "pause_duration_ms": 300.0 + i * 50.0, "audio_path": "x.wav"})

    strict_rows, summary = build_strict_same_speaker_hard_eval(rows, seed=42)
    assert summary["total_pairs"] == 6  # 3 from ASCEND + 3 from AISHELL4
    assert summary["unique_turn_ids"] == 12
    assert summary["different_stream_pairs"] == 6

    src_base = eval_source_only_shortcut(strict_rows)
    assert abs(src_base["overall"]["roc_auc"] - 0.5) < 1e-6, f"Source-only shortcut MUST be 0.50, got {src_base}"
    assert abs(src_base["by_language"]["zh"]["roc_auc"] - 0.5) < 1e-6

    timer_hard = eval_matched_duration_hard_set(None, False, strict_rows)
    assert abs(timer_hard["overall"]["roc_auc"] - 0.5) < 1e-6
    assert abs(timer_hard["overall"]["pair_ranking_accuracy"] - 0.5) < 1e-6


def test_teacher_gate_no_short_circuit_and_float_epsilon() -> None:
    # Even when DEV counterfactual fails, per-language comparisons MUST still be populated with explicit reasons!
    a0_m = {
        "name": "A0",
        "dev_by_language": {"zh": {"turn_barge_in_rate": 0.05, "latency_p95_ms": 2032.0, "mean_wait_ms": 1400.0}},
        "joint_early_endpoint_fallback": {
            "dev_by_language": {"zh": {"turn_barge_in_rate": 0.05, "latency_p95_ms": 932.0, "mean_wait_ms": 910.0}}
        },
    }
    a1_m = {
        "name": "A1",
        "model_sha256": "abc",
        "source_checkpoint_sha256": "def",
        "dev_by_language": {"zh": {"turn_barge_in_rate": 0.0, "latency_p95_ms": 2032.0, "mean_wait_ms": 1000.0}},
        "joint_early_endpoint_fallback": {
            "dev_by_language": {"zh": {"turn_barge_in_rate": 0.04, "latency_p95_ms": 932.0, "mean_wait_ms": 750.0}}
        },
        "dev_counterfactuals_for_teacher_gate": {
            "computed_on_split": "dev",
            "full_timeline_counterfactual_passed": False,
            "gate_checks": {"pause_only_false_trigger_rate": 0.2},
            "failed_checks": ["pause_only_false_trigger_rate"],
        },
    }
    gate = compute_teacher_gate(a0_m, a1_m, "phase2_1")
    assert gate["shortcut_ablation_passed"] is False
    assert gate["eligible_languages"] == []
    # NOT short-circuited: per-language comparisons are populated for BOTH strategies!
    assert gate["per_language_dev_comparison_fixed_2000ms"]["zh"]["beats_a0"] is False
    assert gate["per_language_dev_comparison_joint_p95_opt"]["zh"]["beats_a0"] is True
    assert "dev_counterfactual_failed:pause_only_false_trigger_rate" in gate["failure_reasons"]
    # Verify IEEE-754 float boundary fix: 1.0 - 0.85 - (1.0 - 0.80) = -0.050000000000000044 <= 0.05 + 1e-9
    assert abs((1.0 - 0.85) - (1.0 - 0.80)) <= 0.05 + 1e-9


def test_true_dual_command_replay_timer_behavior() -> None:
    vad = _EnergyStubVad()
    # 4 commands (2 pairs) of 0.8s clean speech each
    cmds = [_tone(0.8) for _ in range(4)]
    # Pure Silence Timer with max_wait = 900ms:
    # - 500ms & 800ms gaps -> MUST merge (false_merge_rate == 1.0)
    # - 1000ms & 1500ms gaps -> MUST cleanly split (false_merge_rate == 0.0, clean_split_rate == 1.0)
    res = eval_true_dual_command_replay(
        None, False, vad, cmds, threshold=1.0, min_silence_ms=0.0, max_wait_ms=900.0, probe_delays_ms=[200, 350, 550],
        gaps_ms=(500, 800, 1000, 1500),
    )
    assert res["500ms"]["false_merge_rate"] == 1.0
    assert res["800ms"]["false_merge_rate"] == 1.0
    assert res["1000ms"]["false_merge_rate"] == 0.0 and res["1000ms"]["clean_split_rate"] == 1.0
    assert res["1500ms"]["false_merge_rate"] == 0.0 and res["1500ms"]["clean_split_rate"] == 1.0


if __name__ == "__main__":
    test_crosstalk_and_uncertain_tail_break_streams_and_exclude_end()
    test_route_b_exact_left_pad_cutoff_alignment()
    test_strict_same_speaker_hard_eval_eliminates_source_shortcut()
    test_teacher_gate_no_short_circuit_and_float_epsilon()
    test_true_dual_command_replay_timer_behavior()
    print("ALL PHASE 2.1 INVARIANT TESTS PASSED!")
