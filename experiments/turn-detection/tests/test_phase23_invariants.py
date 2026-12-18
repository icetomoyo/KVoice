"""Unit tests for Phase 2.3 fixes & invariants:
1. Clean floor-transfer (`floor_transfer_after=True`) vs immediate crosstalk (`crosstalk_after=True`):
   - Clean floor transfer (`other_start >= xmax + 250ms` and same speaker silent `>= 1.5s`) produces valid `clean_floor_transfer_end`
     AND breaks continuous streams (never splices across another speaker's turn!).
   - Immediate cut-in (`crosstalk_after=True`) NEVER produces `turn_end` AND breaks continuous streams.
2. Budget-separated SAFE policy locking (`max_model_barge_in=0.015`):
   - Widening `max_wait_ms` from 1000ms to 1100ms NEVER lets the model spend freed timer budget on high-barge-in loose triggers!
3. Probe-matched symmetric tail augmentation (`probe_matched=True`, Gaussian + Pink + Zero):
   - Extends tails up to 850ms using identical label-independent distribution; head speech untouched; finite & clipped in [-1, 1].
4. Route B per-`(source, language, is_turn_end)` supervision weighting (`build_pause_supervision_tensors`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from evaluate import replace_segment_per_chunk_pink
from kvoice_td.features import SR
from kvoice_td.metrics import PauseEvalItem, select_joint_early_endpoint_policy
from kvoice_td.timeline import RawUtterance, build_unified_timelines
from train_a import _replace_clip_tail_symmetrically
from train_b import build_pause_supervision_tensors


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


def test_clean_floor_transfer_vs_immediate_crosstalk() -> None:
    vad = _EnergyStubVad()
    utts = [
        # u0: immediate crosstalk (<250ms) -> MUST NOT be turn_end, MUST break stream
        RawUtterance("u0", "sA:u0", "aishell4", "apache-2.0", "eval", "sesA", "spk1", "zh", 0.0, 1.0, "我觉得这个方案可以", _tone(1.0), keep=True, crosstalk_after=True),
        # u1: clean floor transfer (>=250ms before other replies, same speaker silent >=1.5s) -> VALID clean_floor_transfer_end AND MUST break stream!
        RawUtterance("u1", "sA:u1", "aishell4", "apache-2.0", "eval", "sesA", "spk1", "zh", 4.0, 5.0, "好的大家还有问题吗", _tone(1.0), keep=True, floor_transfer_after=True),
        # u2: clean monologue end
        RawUtterance("u2", "sA:u2", "aishell4", "apache-2.0", "eval", "sesA", "spk1", "zh", 9.0, 10.0, "那今天就到这里", _tone(1.0), keep=True),
    ]
    with tempfile.TemporaryDirectory() as td:
        res = build_unified_timelines(utts, vad, Path(td), seed=42, max_stream_s=20.0)
        ends = {p["turn_id"]: p["scenario"] for p in res["pauses"] if p["is_turn_end"]}
        assert "sA:u0" not in ends, "Immediate crosstalk MUST NOT be turn_end!"
        assert ends.get("sA:u1") == "clean_floor_transfer_end", f"Expected clean_floor_transfer_end for u1, got {ends}"
        assert ends.get("sA:u2") == "clean_turn_end"
        # Stream breaks: u0, u1, u2 must be in SEPARATE streams (never spliced across crosstalk or floor transfer!)
        for st in res["sessions_by_split"].get("eval", []):
            assert len(st["turn_ids"]) == 1, f"Stream spliced across crosstalk/floor_transfer: {st['turn_ids']}"


def test_budget_separated_model_barge_in_cap() -> None:
    # 100 negative turns: 3 have long pause >=1020ms (timer fires at 1000ms, NOT at 1100ms),
    # 97 have 500ms pauses where 3 of them have p_end=0.70 at 350ms (3% model barge-in if thr <= 0.70!).
    # Without `max_model_barge_in`, widening mw=1100 frees timer budget (3%->0%) and allows thr=0.65 (3% model br <= 4% total!).
    # WITH `max_model_barge_in=0.015`, the selector MUST reject thr=0.65 and pick thr > 0.70 (model_br <= 1.5%)!
    items: list[PauseEvalItem] = []
    for i in range(100):
        if i < 3:
            # Long pause triggers timer at 1000ms (1032 < 1050), NOT at 1100ms (1132 >= 1050)
            items.append(PauseEvalItem(f"nl_{i}", f"tnl_{i}", "s1", "spk1", "zh", "mid", False, 1000.0, 1050.0, {350: 0.10, 550: 0.10}, {350: 25.0, 550: 25.0}, vad_lag_ms=32.0))
        elif i < 6:
            # 3 risky short pauses with p=0.70
            items.append(PauseEvalItem(f"nr_{i}", f"tnr_{i}", "s1", "spk1", "zh", "mid", False, 1000.0, 650.0, {350: 0.70, 550: 0.70}, {350: 25.0, 550: 25.0}, vad_lag_ms=32.0))
        else:
            items.append(PauseEvalItem(f"ns_{i}", f"tns_{i}", "s1", "spk1", "zh", "mid", False, 1000.0, 650.0, {350: 0.10, 550: 0.10}, {350: 25.0, 550: 25.0}, vad_lag_ms=32.0))
        # Positives: half have p=0.75, half p=0.90
        p_pos = 0.75 if (i % 2 == 0) else 0.90
        items.append(PauseEvalItem(f"p_{i}", f"tp_{i}", "s1", "spk1", "zh", "end", True, 1000.0, 1500.0, {350: p_pos, 550: p_pos}, {350: 25.0, 550: 25.0}, vad_lag_ms=32.0))

    hijacked = select_joint_early_endpoint_policy(
        items, target_barge_in=0.04, min_silence_candidates_ms=[350.0, 550.0],
        max_wait_candidates_ms=[1000.0, 1100.0], max_model_barge_in=None,
    )
    budgeted = select_joint_early_endpoint_policy(
        items, target_barge_in=0.04, min_silence_candidates_ms=[350.0, 550.0],
        max_wait_candidates_ms=[1000.0, 1100.0], max_model_barge_in=0.015,
    )
    assert budgeted["dev_metrics"]["model_turn_barge_in_rate"] <= 0.015 + 1e-9
    assert budgeted["threshold"] > 0.70, f"Expected thr > 0.70 to enforce model_br <= 1.5%, got {budgeted}"
    assert hijacked["dev_metrics"]["model_turn_barge_in_rate"] >= budgeted["dev_metrics"]["model_turn_barge_in_rate"]


def test_probe_matched_pink_and_gaussian_tail_aug() -> None:
    wav = _tone(1.2)
    rng = np.random.default_rng(123)
    for mode in ("gaussian", "pink", "zero"):
        w_aug = _replace_clip_tail_symmetrically(wav, rng, mode=mode, probe_matched=True)
        assert len(w_aug) >= len(wav)
        assert len(w_aug) <= len(wav) + int(0.60 * SR)
        assert np.all(np.isfinite(w_aug))
        assert float(np.max(np.abs(w_aug))) <= 1.0 + 1e-6
        assert np.allclose(w_aug[: int(0.6 * SR)], wav[: int(0.6 * SR)])
    # Also test equal-RMS pink noise replacement used in counterfactual diagnostic
    w_pk = replace_segment_per_chunk_pink(wav, int(0.6 * SR), int(1.0 * SR), rng)
    rms_orig = float(np.sqrt(np.mean(wav[int(0.6 * SR) : int(1.0 * SR)] ** 2)))
    rms_pink = float(np.sqrt(np.mean(w_pk[int(0.6 * SR) : int(1.0 * SR)] ** 2)))
    assert abs(rms_pink - rms_orig) < 0.02


def test_route_b_source_weight_map_scales_pweights() -> None:
    pauses = [
        {"sample_id": "p1", "turn_id": "t1", "pause_start_ms": 1000.0, "pause_end_ms": 1600.0, "is_turn_end": True, "language": "zh", "source": "AISHELL/AISHELL-4"},
        {"sample_id": "p2", "turn_id": "t2", "pause_start_ms": 2000.0, "pause_end_ms": 2600.0, "is_turn_end": False, "language": "zh", "source": "AISHELL/AISHELL-4"},
    ]
    w_map = {("AISHELL/AISHELL-4", "zh", True): 3.0, ("AISHELL/AISHELL-4", "zh", False): 0.75}
    _, mask, pw, _, _, _, _ = build_pause_supervision_tensors(pauses, n_steps=200, max_pause_sup_ms=750.0, source_weight_map=w_map)
    # Pause 1 sum of weights should equal ~3.0, Pause 2 should equal ~0.75
    w_p1 = float(pw[50:90].sum().item())
    w_p2 = float(pw[100:140].sum().item())
    assert abs(w_p1 - 3.0) < 1e-4, f"Expected p1 weight sum 3.0, got {w_p1}"
    assert abs(w_p2 - 0.75) < 1e-4, f"Expected p2 weight sum 0.75, got {w_p2}"


if __name__ == "__main__":
    test_clean_floor_transfer_vs_immediate_crosstalk()
    test_budget_separated_model_barge_in_cap()
    test_probe_matched_pink_and_gaussian_tail_aug()
    test_route_b_source_weight_map_scales_pweights()
    print("ALL PHASE 2.3 INVARIANT TESTS PASSED!")
