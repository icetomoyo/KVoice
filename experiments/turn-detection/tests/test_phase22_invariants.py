"""Unit tests for Phase 2.2 fixes & invariants:
1. Per-language safety cap in `select_joint_early_endpoint_policy(..., max_per_lang_barge_in=0.055)`:
   prevents overall DEV 4% / 5% lock from hiding a 15%+ single-language barge-in spike.
2. `eval_true_dual_command_replay` at `max_wait_ms=950.0` & `gap=1000ms`:
   must NOT double-count +32ms VAD lag and must NOT misclassify a near-boundary timeout as `premature_split`.
3. `compute_source_balance_weights()` balances skewed `(source, language)` ratios (e.g. AISHELL-4 21:1)
   within safe `[0.5, 4.0]` bounds.
4. `compute_teacher_gate()` evaluates `joint_early_endpoint_safe` when present without short-circuiting.
"""

from __future__ import annotations

import numpy as np

from evaluate import compute_teacher_gate, eval_true_dual_command_replay
from kvoice_td.features import RouteAFeatureExtractor, SR
from kvoice_td.metrics import PauseEvalItem, select_joint_early_endpoint_policy
from train_a import RouteAClipDataset, _replace_clip_tail_symmetrically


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


def test_per_language_barge_in_safety_cap() -> None:
    # Build 60 negative turns (20 zh, 20 en, 20 zh-en) + 60 positive turns.
    # At thr=0.60: en has 2/20 = 10% barge-in, zh=0%, zh-en=0% -> overall = 2/60 = 3.33% <= 4%,
    # BUT en=10% > max_per_lang_barge_in=5.5%!
    # At thr=0.80: en=1/20 = 5% <= 5.5%, zh=0%, zh-en=0% -> overall = 1.67% <= 4% -> MUST pick thr >= 0.80!
    items: list[PauseEvalItem] = []
    for lg in ("zh", "en", "zh-en"):
        for i in range(20):
            # Negatives
            if lg == "en" and i == 0:
                p_neg = 0.85
            elif lg == "en" and i == 1:
                p_neg = 0.65
            else:
                p_neg = 0.10
            items.append(PauseEvalItem(
                f"n_{lg}_{i}", f"tn_{lg}_{i}", f"s_{lg}", f"spk_{lg}", lg, "mid", False,
                1000.0, 500.0, {350: p_neg}, {350: 25.0}, vad_lag_ms=32.0,
            ))
            # Positives
            items.append(PauseEvalItem(
                f"p_{lg}_{i}", f"tp_{lg}_{i}", f"s_{lg}", f"spk_{lg}", lg, "end", True,
                1000.0, 1500.0, {350: 0.90}, {350: 25.0}, vad_lag_ms=32.0,
            ))

    unconstrained = select_joint_early_endpoint_policy(
        items, min_silence_candidates_ms=[350.0], max_wait_candidates_ms=[950.0],
        target_barge_in=0.04, max_per_lang_barge_in=None,
    )
    constrained = select_joint_early_endpoint_policy(
        items, min_silence_candidates_ms=[350.0], max_wait_candidates_ms=[950.0],
        target_barge_in=0.04, max_per_lang_barge_in=0.055,
    )
    assert unconstrained["dev_metrics"]["turn_barge_in_rate"] <= 0.04
    assert constrained["dev_metrics"]["turn_barge_in_rate"] <= 0.04
    assert constrained["max_per_lang_barge_in_dev"] == 0.055
    assert constrained["threshold"] > 0.65, f"Expected thr > 0.65 to cap en barge-in <= 5.5%, got {constrained}"


def test_dual_command_1000ms_no_vad_double_count_or_fake_premature_split() -> None:
    vad = _EnergyStubVad()
    cmds = [_tone(0.8) for _ in range(4)]
    # With max_wait_ms = 950ms and gap = 1000ms:
    # Causal Silero frame completion at cmd1_end + 960ms already includes VAD latency;
    # MUST cleanly split (0.0 premature_split, 0.0 false_merge, 1.0 clean_split)!
    res = eval_true_dual_command_replay(
        None, False, vad, cmds, threshold=1.0, min_silence_ms=0.0, max_wait_ms=950.0,
        probe_delays_ms=[200, 350, 550], gaps_ms=(500, 800, 1000, 1500),
    )
    assert res["1000ms"]["premature_split_rate"] == 0.0, f"Unexpected premature_split at 1000ms: {res['1000ms']}"
    assert res["1000ms"]["false_merge_rate"] == 0.0
    assert res["1000ms"]["clean_split_rate"] == 1.0
    assert res["1500ms"]["clean_split_rate"] == 1.0


def test_source_balance_weights_and_symmetric_tail_aug() -> None:
    # Simulate AISHELL-4 20:1 negative skew vs balanced smart-turn
    rows = []
    for _ in range(200):
        rows.append({"source": "AISHELL/AISHELL-4", "language": "zh", "is_turn_end": False})
    for _ in range(10):
        rows.append({"source": "AISHELL/AISHELL-4", "language": "zh", "is_turn_end": True})
    for _ in range(100):
        rows.append({"source": "smart-turn", "language": "en", "is_turn_end": False})
    for _ in range(100):
        rows.append({"source": "smart-turn", "language": "en", "is_turn_end": True})

    fe = RouteAFeatureExtractor(chunk_length=8)
    ds = RouteAClipDataset(rows, fe, n_pure_silence=0, sym_tail_noise_aug=False, source_balance_weights=True, is_train=True)
    w = ds.sample_weights
    assert len(w) == len(rows)
    assert float(np.min(w)) >= 0.5 - 1e-6
    assert float(np.max(w)) <= 4.0 + 1e-6
    aishell_neg_w = w[0]
    aishell_pos_w = w[200]
    assert aishell_pos_w > aishell_neg_w * 3.0, f"Expected minority AISHELL pos upweighted strongly: pos={aishell_pos_w}, neg={aishell_neg_w}"

    # Verify symmetric tail replacement preserves head waveform and only modifies trailing 200-350ms (when probe_matched=False)
    wav = _tone(1.2)
    rng = np.random.default_rng(42)
    w_g = _replace_clip_tail_symmetrically(wav, rng, mode="gaussian", probe_matched=False)
    w_z = _replace_clip_tail_symmetrically(wav, rng, mode="zero", probe_matched=False)
    assert len(w_g) == len(wav) and len(w_z) == len(wav)
    # First 0.6s untouched
    assert np.allclose(w_g[: int(0.6 * SR)], wav[: int(0.6 * SR)])
    assert np.allclose(w_z[: int(0.6 * SR)], wav[: int(0.6 * SR)])
    # Trailing 150ms modified (zeroed in zero mode)
    assert float(np.max(np.abs(w_z[-int(0.15 * SR):]))) == 0.0
    assert not np.allclose(w_g[-int(0.15 * SR):], wav[-int(0.15 * SR):])


def test_teacher_gate_uses_safe_joint_policy() -> None:
    a0_m = {
        "name": "A0",
        "dev_by_language": {"zh": {"turn_barge_in_rate": 0.05, "latency_p95_ms": 2032.0, "mean_wait_ms": 1400.0}},
        "joint_early_endpoint_safe": {
            "dev_by_language": {"zh": {"turn_barge_in_rate": 0.04, "latency_p95_ms": 982.0, "mean_wait_ms": 970.0}}
        },
    }
    a1_m = {
        "name": "A1",
        "model_sha256": "abc",
        "source_checkpoint_sha256": "def",
        "dev_by_language": {"zh": {"turn_barge_in_rate": 0.03, "latency_p95_ms": 2032.0, "mean_wait_ms": 1000.0}},
        "joint_early_endpoint_safe": {
            "dev_by_language": {"zh": {"turn_barge_in_rate": 0.04, "latency_p95_ms": 982.0, "mean_wait_ms": 740.0}}
        },
        "dev_counterfactuals_for_teacher_gate": {
            "computed_on_split": "dev",
            "full_timeline_counterfactual_passed": True,
            "gate_checks": {"pause_only_false_trigger_rate": 0.05},
            "failed_checks": [],
        },
    }
    gate = compute_teacher_gate(a0_m, a1_m, "phase2_1")
    assert gate["shortcut_ablation_passed"] is True
    assert gate["eligible_languages"] == ["zh"]
    assert gate["eligible_languages_joint_p95_opt"] == ["zh"]
    assert gate["eligible_languages_fixed_2000ms"] == []


if __name__ == "__main__":
    test_per_language_barge_in_safety_cap()
    test_dual_command_1000ms_no_vad_double_count_or_fake_premature_split()
    test_source_balance_weights_and_symmetric_tail_aug()
    test_teacher_gate_uses_safe_joint_policy()
    print("ALL PHASE 2.2 INVARIANT TESTS PASSED!")
