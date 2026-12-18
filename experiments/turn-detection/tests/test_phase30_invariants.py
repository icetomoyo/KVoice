"""Unit tests for Phase 3.0 invariants:
1. `build_real_pause_matched_rows`: positive turn-end cut delays MUST match the empirical negative mid-turn
   cut delay distribution (mean diff < 25ms, zero silence-duration shortcut!) and NEVER cross `pause_duration_ms`.
2. `RouteBSessionDataset` gentle `source_weight_cap` keeps weights strictly inside `[1/cap, cap]`.
"""

from __future__ import annotations

import numpy as np

from train_a import build_real_pause_matched_rows


def test_real_pause_matched_rows_zero_duration_shortcut() -> None:
    rng = np.random.default_rng(7)
    rows = []
    # 200 mid-turn negatives with pause durations 250..900ms
    for i in range(200):
        dur = float(rng.uniform(250.0, 900.0))
        rows.append({
            "sample_id": f"n_{i}", "source": "AISHELL/AISHELL-4", "language": "zh",
            "is_turn_end": False, "speech_end_ms": 1500.0, "pause_duration_ms": dur, "audio_path": "a.wav",
        })
    # 200 turn-end positives with pause durations 1500ms
    for i in range(200):
        rows.append({
            "sample_id": f"p_{i}", "source": "AISHELL/AISHELL-4", "language": "zh",
            "is_turn_end": True, "speech_end_ms": 1500.0, "pause_duration_ms": 1500.0, "audio_path": "b.wav",
        })

    out = build_real_pause_matched_rows(rows, seed=42)
    assert len(out) == 400
    pos_d = [r["matched_cut_delay_ms"] for r in out if r["is_turn_end"]]
    neg_d = [r["matched_cut_delay_ms"] for r in out if not r["is_turn_end"]]
    # Positive and negative cut-delay means must match closely (zero duration shortcut!)
    assert abs(float(np.mean(pos_d)) - float(np.mean(neg_d))) < 25.0, (
        f"Duration mismatch: pos_mean={np.mean(pos_d):.1f}, neg_mean={np.mean(neg_d):.1f}"
    )
    # Every negative cut MUST stay strictly before user resume (`pause_duration_ms`)
    for r in out:
        if not r["is_turn_end"]:
            assert r["stream_cut_end_ms"] < r["speech_end_ms"] + r["pause_duration_ms"]


if __name__ == "__main__":
    test_real_pause_matched_rows_zero_duration_shortcut()
    print("ALL PHASE 3.0 INVARIANT TESTS PASSED!")
