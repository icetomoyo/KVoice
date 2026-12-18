"""End-to-end verification tests for the standalone Zero-SA KBot release bundle (`kvoice-turn-hybrid-v2-clean`):
1. Zero PyTorch / zero Transformers dependency verified in an isolated subprocess!
2. Pure-NumPy Whisper Mel frontend matches HF `WhisperFeatureExtractor` to `< 1e-5` (including pure zero silence).
3. Release bundle loads with SHA-256 verification and reproduces golden `test_vectors.json` within `1e-4`.
4. `reset()` restores exact zero-state reproducibility (`diff == 0.0`).
5. Causal guardrails: `min_silence_wait`, `b1_veto` (judge_called=False), `timeout` (judge_called=False),
   and `stale_discarded` when speech resumes or turn generation advances.
6. Zero-SA / Zero-NC license provenance & bundled `silero-vad.onnx` SHA-256 verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from kvoice_td.common import MODELS_DIR, sha256_file
from kvoice_td.hybrid import KVoiceHybridTurnDetector, PureNumpyWhisperMel, SR

BUNDLE_DIR = MODELS_DIR / "release" / "kvoice-turn-hybrid-v2-clean"
BUNDLE_V2_CLEAN = BUNDLE_DIR


def test_zero_torch_and_transformers_import_in_subprocess() -> None:
    code = (
        "import sys; "
        "from kvoice_td.hybrid import KVoiceHybridTurnDetector; "
        "det = KVoiceHybridTurnDetector.from_bundle(sys.argv[1], profile='balanced', threads=1, verify_sha256=True); "
        "assert 'torch' not in sys.modules, 'torch MUST NOT be imported by standalone hybrid runtime!'; "
        "assert 'transformers' not in sys.modules, 'transformers MUST NOT be imported by standalone hybrid runtime!'; "
        "print('ZERO_TORCH_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code, str(BUNDLE_DIR)], capture_output=True, text=True, check=True, timeout=60)
    assert "ZERO_TORCH_OK" in res.stdout


def test_pure_numpy_whisper_mel_parity_and_silence_safety() -> None:
    from transformers import WhisperFeatureExtractor

    hf = WhisperFeatureExtractor(chunk_length=8)
    np_fe = PureNumpyWhisperMel(BUNDLE_DIR / "whisper_mel_filters.bin")

    # Random speech-like signal (3.1s -> left-padded to 8s)
    rng = np.random.default_rng(2026)
    wav = (0.15 * rng.standard_normal(int(3.1 * SR))).astype(np.float32)
    x_pad = np.pad(wav, (8 * SR - len(wav), 0)).astype(np.float32)
    ref = hf(x_pad, sampling_rate=SR, return_tensors="np", padding="max_length", max_length=8 * SR, truncation=True, do_normalize=True).input_features
    got = np_fe(wav)
    assert got.shape == (1, 80, 800) and got.dtype == np.float32
    max_diff = float(np.max(np.abs(ref - got)))
    assert max_diff < 1e-5, f"PureNumpyWhisperMel parity error {max_diff} >= 1e-5"

    # All-zero digital silence -> MUST remain finite (no NaN/Inf!)
    sil = np_fe(np.zeros(SR, dtype=np.float32))
    assert np.all(np.isfinite(sil)), "Pure silence produced non-finite mel features!"


def test_bundle_golden_vectors_reset_and_causal_guardrails() -> None:
    assert (BUNDLE_DIR / "policy.json").exists(), f"Run package_hybrid_release.py first: {BUNDLE_DIR}"
    det = KVoiceHybridTurnDetector.from_bundle(BUNDLE_DIR, profile="balanced", threads=1, verify_sha256=True)
    tv = json.loads((BUNDLE_DIR / "test_vectors.json").read_text(encoding="utf-8"))
    tol = float(tv["tolerance"])

    # Vector 1: pure_silence_1s
    v_sil = [v for v in tv["vectors"] if v["name"] == "pure_silence_1s"][0]
    det.reset()
    p_b1 = det.feed_audio(np.zeros(SR, dtype=np.float32))
    dec = det.check_pause(vad_silence_ms=600.0)
    assert abs(p_b1 - v_sil["expected_p_b1"]) <= tol
    assert dec.should_end is False and dec.reason == "b1_veto" and dec.judge_called is False

    # Vector 2: sine_440hz + reset parity check
    v_tone = [v for v in tv["vectors"] if v["name"] == "sine_440hz_0.8s_plus_0.6s_silence"][0]
    t = np.arange(int(0.8 * SR), dtype=np.float32) / SR
    tone_wav = np.concatenate([0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32), np.zeros(int(0.6 * SR), dtype=np.float32)])
    det.reset()
    p1 = det.feed_audio(tone_wav)
    assert abs(p1 - v_tone["expected_p_b1"]) <= tol
    # Dirty state with loud noise, reset(), and verify bit-exact parity!
    det.feed_audio(0.5 * np.ones(SR, dtype=np.float32))
    det.reset()
    p2 = det.feed_audio(tone_wav)
    assert p1 == p2, f"State reset leaked! p1={p1} vs p2={p2}"

    # Causal guardrails: min_silence_wait, timeout, and stale_discarded
    dec_early = det.check_pause(vad_silence_ms=200.0)
    assert dec_early.should_end is False and dec_early.reason == "min_silence_wait" and dec_early.judge_called is False

    dec_to = det.check_pause(vad_silence_ms=1000.0)
    assert dec_to.should_end is True and dec_to.reason == "timeout" and dec_to.judge_called is False

    old_gen = det.turn_generation
    det.reset()
    dec_stale_gen = det.check_pause(vad_silence_ms=600.0, expected_generation=old_gen)
    assert dec_stale_gen.should_end is False and dec_stale_gen.reason == "stale_discarded"

    dec_resumed = det.check_pause(vad_silence_ms=600.0, speech_resumed_during_eval=True)
    assert dec_resumed.should_end is False and dec_resumed.reason == "stale_discarded"


def test_v2_clean_zero_sa_bundle_and_silero_vad() -> None:
    if not (BUNDLE_V2_CLEAN / "policy.json").exists():
        return
    pol = json.loads((BUNDLE_V2_CLEAN / "policy.json").read_text(encoding="utf-8"))
    lic = pol["licenses_and_provenance"]
    assert lic["zero_sharealike_verified"] is True
    assert lic["zero_noncommercial_verified"] is True
    for c in lic["training_corpora"]:
        low = c.lower()
        assert "sa" not in low and "nc" not in low and "ascend" not in low, f"Disallowed SA/NC corpus in v2-clean: {c}"

    # Verify bundled silero-vad.onnx integrity
    vad_info = pol["files"]["vad_silero"]
    vad_p = BUNDLE_V2_CLEAN / vad_info["filename"]
    assert vad_p.exists() and sha256_file(vad_p) == vad_info["sha256"]

    # Verify zero-torch load + golden vectors on v2-clean
    det = KVoiceHybridTurnDetector.from_bundle(BUNDLE_V2_CLEAN, profile="balanced", threads=1, verify_sha256=True)
    tv = json.loads((BUNDLE_V2_CLEAN / "test_vectors.json").read_text(encoding="utf-8"))
    tol = float(tv["tolerance"])
    v_sil = [v for v in tv["vectors"] if v["name"] == "pure_silence_1s"][0]
    det.reset()
    p_b1 = det.feed_audio(np.zeros(SR, dtype=np.float32))
    dec = det.check_pause(vad_silence_ms=600.0)
    assert abs(p_b1 - v_sil["expected_p_b1"]) <= tol
    assert dec.should_end is False and dec.reason == "b1_veto" and dec.judge_called is False


if __name__ == "__main__":
    test_zero_torch_and_transformers_import_in_subprocess()
    test_pure_numpy_whisper_mel_parity_and_silence_safety()
    test_bundle_golden_vectors_reset_and_causal_guardrails()
    test_v2_clean_zero_sa_bundle_and_silero_vad()
    print("ALL HYBRID RELEASE TESTS PASSED!")
