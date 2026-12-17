"""Unit tests for Phase 1.6 invariants: single-timeline stitching, VAD onset timing,
unknown intent exclusion, 3-axis script-family isolation, pure silence timer, and frame alignment."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from kvoice_td.metrics import PauseEvalItem, bootstrap_ci_by_session, evaluate_pure_silence_timer
from kvoice_td.timeline import (
    RawUtterance,
    build_unified_timelines,
    remove_cross_split_script_overlaps,
    sample_deduplicated_turns,
    verify_three_axis_isolation,
)
from train_b import ms_to_consumed_frame


class _EnergyStubVad:
    """Deterministic frame VAD (32 ms blocks) for unit testing timeline stitching & onset measurement."""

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


def test_single_timeline_no_duplicates_and_strict_intent_exclusion() -> None:
    """Verify: (1) 0 duplicate turns across streams, (2) <180ms & 180-1499ms gaps are UNKNOWN (excluded),
    (3) internal pause duration is measured accurately on the final stitched waveform."""
    vad = _EnergyStubVad()
    # U0: has a genuine 400ms internal pause + 100ms trailing silence; followed 100ms later by U1 (<180ms -> unknown end!)
    u0_wav = np.concatenate([_tone(0.6), np.zeros(int(0.4 * 16000), dtype=np.float32), _tone(0.5), np.zeros(int(0.1 * 16000), dtype=np.float32)])
    # U1: clean speech followed 500ms later by U2 (180-1499ms ambiguous -> unknown!)
    u1_wav = _tone(0.8)
    # U2: clean speech at session end (gap >= 1.5s -> clean turn_end!)
    u2_wav = _tone(0.9)

    utts = [
        RawUtterance("u0", "ses1:spk1:u0", "test", "cc-by-4.0", "train", "ses1", "spk1", "zh", 0.0, 1.6, "帮我查一下这个订单", u0_wav),
        RawUtterance("u1", "ses1:spk1:u1", "test", "cc-by-4.0", "train", "ses1", "spk1", "zh", 1.7, 2.5, "然后发给我", u1_wav),
        RawUtterance("u2", "ses1:spk1:u2", "test", "cc-by-4.0", "train", "ses1", "spk1", "zh", 3.0, 3.9, "好的没问题谢谢", u2_wav),
    ]

    with tempfile.TemporaryDirectory() as td:
        res = build_unified_timelines(utts, vad, Path(td), seed=42, max_stream_s=20.0)
        assert res["stream_stats"]["train"]["duplicate_turns_across_streams"] == 0
        assert res["stream_stats"]["train"]["multi_speaker_streams"] == 0
        assert res["stream_stats"]["train"]["n_streams"] == 1

        pauses = res["pauses"]
        # U0 internal pause -> mid_turn (is_turn_end=False)
        mids = [p for p in pauses if not p["is_turn_end"]]
        ends = [p for p in pauses if p["is_turn_end"]]
        assert len(mids) == 1, f"Expected 1 internal mid_turn pause, got {mids}"
        assert 350.0 <= mids[0]["pause_duration_ms"] <= 460.0
        assert abs((mids[0]["next_onset_ms"] - mids[0]["speech_end_ms"]) - mids[0]["pause_duration_ms"]) < 0.2

        # U0 (<180ms gap) and U1 (500ms ambiguous gap) MUST NOT be labeled turn_end! Only U2 is turn_end!
        assert len(ends) == 1 and ends[0]["turn_id"] == "ses1:spk1:u2", f"Unexpected turn_ends: {ends}"


def test_script_family_overlap_removal_and_3axis_strict_pass() -> None:
    tr = [{"raw_speaker_id": "s1", "raw_session_id": "m1", "script_family": "shared_template"}]
    dv = [{"raw_speaker_id": "s2", "raw_session_id": "m2", "script_family": "shared_template"},
          {"raw_speaker_id": "s2", "raw_session_id": "m2", "script_family": "unique_dev"}]
    ev = [{"raw_speaker_id": "s3", "raw_session_id": "m3", "script_family": "unique_eval"}]

    tr2, dv2, ev2, rem = remove_cross_split_script_overlaps(tr, dv, ev)
    assert rem["dev_removed_script_overlap"] == 1
    rep = verify_three_axis_isolation(tr2, dv2, ev2, strict_all_three=True)
    assert all(rep[k]["passed"] for k in ("raw_speaker_id", "raw_session_id", "script_family"))


def test_deduplicated_turn_accounting_and_pure_silence_timer() -> None:
    rows = [
        {"sample_id": "p1", "turn_id": "t1", "raw_session_id": "m1", "raw_speaker_id": "s1", "language": "zh", "is_turn_end": False},
        {"sample_id": "p2", "turn_id": "t1", "raw_session_id": "m1", "raw_speaker_id": "s1", "language": "zh", "is_turn_end": True},
        {"sample_id": "p3", "turn_id": "t2", "raw_session_id": "m2", "raw_speaker_id": "s2", "language": "zh", "is_turn_end": True},
    ]
    sel, acct = sample_deduplicated_turns(rows, {"zh": 4}, seed=42)
    assert acct["n_unique_turns"] == 2
    assert acct["n_turns_with_both_end_and_mid"] == 1

    # Pure silence timer: mid pause is 400ms, end is 1500ms -> wait=400ms (+32ms VAD=432ms > 400ms) gets 0% barge-in!
    dev = [
        PauseEvalItem("a", "t1", "m1", "s1", "zh", "mid", False, 1000.0, 400.0, {}, {}, vad_lag_ms=32.0),
        PauseEvalItem("b", "t2", "m2", "s2", "zh", "end", True, 1000.0, 1500.0, {}, {}, vad_lag_ms=32.0),
    ]
    res = evaluate_pure_silence_timer(dev, dev, target_barge_in=0.05, vad_lag_ms=32.0, bootstrap_resamples=50)
    assert res["dev_locked_policy"]["wait_ms"] == 400
    assert res["eval_overall"]["turn_barge_in_rate"] == 0.0
    assert res["eval_overall"]["latency_p95_ms"] == 432.0


def test_frame_index_alignment_matches_consumed_time() -> None:
    # Frame 0 consumes through 20ms, frame 7 consumes through 160ms
    assert ms_to_consumed_frame(20.0) == 0
    assert ms_to_consumed_frame(160.0) == 7
    assert ms_to_consumed_frame(240.0) == 11


if __name__ == "__main__":
    test_single_timeline_no_duplicates_and_strict_intent_exclusion()
    test_script_family_overlap_removal_and_3axis_strict_pass()
    test_deduplicated_turn_accounting_and_pure_silence_timer()
    test_frame_index_alignment_matches_consumed_time()
    print("ALL PHASE 1.6 INVARIANT TESTS PASSED!")
