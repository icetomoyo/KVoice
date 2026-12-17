"""Unit tests verifying Phase 1.5 scientific & engineering invariants.

Covers:
1. Causal timing: 220ms pause + 200ms probe + 50ms inference latency -> stale score discarded (NOT barge-in).
2. Turn-level barge-in rate vs per-pause barge-in rate aggregation & dev 5% locking.
3. Route B 24s truncation boundary: out-of-window and straddling pauses are skipped (NEVER clamped onto last frame).
4. Teacher admission gate blocks uncertified distillation.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from kvoice_td.metrics import PauseEvalItem, aggregate_metrics, select_threshold_for_barge_in, simulate_policy_on_item
from kvoice_td.timeline import verify_three_axis_isolation as verify_split_isolation
from train_b import build_pause_supervision_tensors, check_teacher_admission


def test_isolation_checker_actually_catches_speaker_and_session_leaks() -> None:
    """Verify raw_speaker_id / raw_session_id overlap raises RuntimeError (not tautological)."""
    tr = [{"raw_speaker_id": "ascend:spk1", "raw_session_id": "ascend:ses1", "script_family": "abc123"}]
    dv = [{"raw_speaker_id": "ascend:spk2", "raw_session_id": "ascend:ses2", "script_family": "def456"}]
    ev = [{"raw_speaker_id": "ascend:spk3", "raw_session_id": "ascend:ses3", "script_family": "ghi789"}]
    rep = verify_split_isolation(tr, dv, ev, strict_all_three=True)
    assert rep["raw_speaker_id"]["passed"] and rep["raw_session_id"]["passed"]

    # Inject speaker leak across train and eval -> MUST raise!
    ev_leak = [{"raw_speaker_id": "ascend:spk1", "raw_session_id": "ascend:ses9", "script_family": "xyz"}]
    caught = False
    try:
        verify_split_isolation(tr, dv, ev_leak, strict_all_three=True)
    except RuntimeError:
        caught = True
    assert caught, "Isolation checker FAILED to catch an injected cross-split speaker leak!"


def test_causal_timing_discards_stale_score_after_user_resumes() -> None:
    """User pauses 220ms; probe starts at 200ms and takes 50ms -> arrives at 250ms > 220ms -> NOT barge-in."""
    item = PauseEvalItem(
        sample_id="p_220",
        turn_id="turn_1",
        session_id="s1",
        speaker_group="spk1",
        language="zh",
        scenario="mid_pause",
        is_turn_end=False,
        speech_end_ms=1000.0,
        pause_duration_ms=220.0,
        probe_probs={200: 0.99},
        probe_latencies_ms={200: 50.0},
        vad_lag_ms=0.0,
    )
    res = simulate_policy_on_item(item, threshold=0.5, min_silence_ms=200.0, timeout_ms=2000.0)
    assert res["barge_in"] is False, f"Stale score at 250ms must not barge-in on 220ms pause: {res}"
    assert res["stale_discarded"] == 1

    # Now if latency is only 15ms -> arrives at 215ms < 220ms -> genuine barge-in!
    item_fast = PauseEvalItem(
        sample_id="p_220_fast",
        turn_id="turn_2",
        session_id="s1",
        speaker_group="spk1",
        language="zh",
        scenario="mid_pause",
        is_turn_end=False,
        speech_end_ms=1000.0,
        pause_duration_ms=220.0,
        probe_probs={200: 0.99},
        probe_latencies_ms={200: 15.0},
        vad_lag_ms=0.0,
    )
    res_fast = simulate_policy_on_item(item_fast, threshold=0.5, min_silence_ms=200.0, timeout_ms=2000.0)
    assert res_fast["barge_in"] is True
    assert res_fast["stale_discarded"] == 0


def test_turn_level_barge_in_differs_from_per_pause() -> None:
    """Two mid-turn pauses in the same turn where only 1 triggers -> 100% turn barge-in, 50% pause barge-in."""
    p1 = PauseEvalItem("s1_p1", "turn_A", "s1", "spk1", "zh", "mid", False, 1000.0, 500.0, {200: 0.9}, {200: 20.0})
    p2 = PauseEvalItem("s1_p2", "turn_A", "s1", "spk1", "zh", "mid", False, 2000.0, 500.0, {200: 0.1}, {200: 20.0})
    p3 = PauseEvalItem("s1_p3", "turn_B", "s1", "spk1", "zh", "mid", False, 3000.0, 500.0, {200: 0.1}, {200: 20.0})
    pos = PauseEvalItem("s1_end", "turn_C", "s1", "spk1", "zh", "end", True, 4000.0, 1500.0, {200: 0.9}, {200: 20.0})

    sims = [simulate_policy_on_item(x, threshold=0.5, min_silence_ms=200.0) for x in (p1, p2, p3, pos)]
    m = aggregate_metrics(sims)
    assert m["n_neg_turns"] == 2
    assert m["n_neg_pauses"] == 3
    assert m["turn_barge_in_rate"] == 0.5      # 1 of 2 turns cut early
    assert abs(m["pause_barge_in_rate"] - (1 / 3)) < 1e-3  # 1 of 3 pauses cut early

    # Dev lock must optimize turn_barge_in_rate, not pause_barge_in_rate
    locked = select_threshold_for_barge_in([p1, p2, p3, pos], target_barge_in=0.05)
    assert locked["metric_locked"] == "turn_barge_in_rate"


def test_route_b_truncation_never_clamps_out_of_window_pauses() -> None:
    """Pauses beyond 24s (1200 steps) or straddling the window end must NOT be clamped onto frame 1199."""
    pauses = [
        # Valid pause inside window: 2000ms..2600ms -> frames 108..129
        {"sample_id": "ok", "pause_start_ms": 2000.0, "pause_end_ms": 2600.0, "is_turn_end": True, "language": "zh"},
        # Straddling window end (24000ms): 23700ms..24500ms -> must be skipped
        {"sample_id": "straddle", "pause_start_ms": 23700.0, "pause_end_ms": 24500.0, "is_turn_end": False, "language": "zh"},
        # Completely past 24s: 26000ms..27000ms -> must be skipped (NEVER clamped to frame 1199!)
        {"sample_id": "beyond", "pause_start_ms": 26000.0, "pause_end_ms": 27000.0, "is_turn_end": True, "language": "zh"},
    ]
    labels, mask, pweights, _, _, eval_pts, stats = build_pause_supervision_tensors(pauses, n_steps=1200)
    assert stats["supervised_pauses"] == 1
    assert stats["skipped_out_of_window"] == 2
    assert float(mask[-1].item()) == 0.0, "Last frame must NEVER receive clamped out-of-window labels!"
    assert float(mask[:100].sum().item()) == 0.0, "Speech frames must receive zero loss mask!"
    assert abs(float((mask * pweights).sum().item()) - 1.0) < 1e-5
    assert len(eval_pts) == 1 and eval_pts[0]["turn_id"] == "ok"


def test_teacher_gate_blocks_uncertified_distillation() -> None:
    ok, langs, _ = check_teacher_admission(None)
    assert ok is False and len(langs) == 0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gate.json"
        p.write_text(json.dumps({"shortcut_ablation_passed": False, "eligible_languages": ["zh"]}), encoding="utf-8")
        ok2, langs2, _ = check_teacher_admission(p)
        assert ok2 is False and len(langs2) == 0

        p.write_text(json.dumps({"gate_computed_on_split": "dev", "shortcut_ablation_passed": True, "eligible_languages": ["zh", "zh-en"]}), encoding="utf-8")
        ok3, langs3, _ = check_teacher_admission(p)
        assert ok3 is True and langs3 == {"zh", "zh-en"}


if __name__ == "__main__":
    test_isolation_checker_actually_catches_speaker_and_session_leaks()
    test_causal_timing_discards_stale_score_after_user_resumes()
    test_turn_level_barge_in_differs_from_per_pause()
    test_route_b_truncation_never_clamps_out_of_window_pauses()
    test_teacher_gate_blocks_uncertified_distillation()
    print("ALL PHASE 1.5 INVARIANT TESTS PASSED!")
