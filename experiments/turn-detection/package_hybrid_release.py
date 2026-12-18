"""Build the self-contained offline KBot release bundle: `models/release/kvoice-turn-hybrid-v1/`.

Bundle contents (total 13.43 MB, zero PyTorch / Transformers / KVoice HTTP dependency):
  - `sentinel_b1_fp32.onnx`    (3.31 MB): Always-on 20 ms causal streaming GRU (`B1-3.0 h256`)
  - `judge_a1_sel_int8.onnx`   (10.06 MB): On-demand 8 s Whisper-Tiny bilingual judge (`A1-Assistant SelINT8`)
  - `whisper_mel_filters.bin`  (64 KB): Exact `(201, 80)` float32 Slaney mel filterbank
  - `policy.json`              : Verified F3-Plus profiles, exact tensor contracts, SHA-256 checksums, metrics
  - `test_vectors.json`        : Deterministic golden I/O vectors for cross-language runtime parity checks
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from transformers import WhisperFeatureExtractor

from kvoice_td.common import CACHE_DIR, MODELS_DIR, ensure_dirs, sha256_file, write_json
from kvoice_td.hybrid import FRAME_SAMPLES, KVoiceHybridTurnDetector, SR


def main() -> None:
    ensure_dirs()
    out_dir = MODELS_DIR / "release" / "kvoice-turn-hybrid-v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    b1_src = MODELS_DIR / "exports/phase3_0/kvoice-b1-30-h256-phase3_0/kvoice-b1-30-h256-phase3_0-step-fp32.onnx"
    a1_src = MODELS_DIR / "exports/phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst-int8-dyn.onnx"
    if not b1_src.exists() or not a1_src.exists():
        raise FileNotFoundError(f"Missing exported ONNX artifacts: b1={b1_src.exists()}, a1={a1_src.exists()}")

    b1_dst = out_dir / "sentinel_b1_fp32.onnx"
    a1_dst = out_dir / "judge_a1_sel_int8.onnx"
    mel_dst = out_dir / "whisper_mel_filters.bin"

    shutil.copy2(b1_src, b1_dst)
    shutil.copy2(a1_src, a1_dst)

    # Save exact (201, 80) float32 little-endian Whisper Slaney mel filterbank
    hf_fe = WhisperFeatureExtractor(chunk_length=8)
    mel_filters = np.ascontiguousarray(hf_fe.mel_filters, dtype="<f4")
    assert mel_filters.shape == (201, 80)
    mel_filters.tofile(str(mel_dst))

    files_meta = {
        "sentinel_b1": {
            "filename": b1_dst.name,
            "size_bytes": b1_dst.stat().st_size,
            "size_mb": round(b1_dst.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(b1_dst),
            "source_model": "kvoice-b1-30-h256-phase3_0-step-fp32",
            "inputs": {
                "audio_chunk": {"dtype": "float32", "shape": [1, 320], "desc": "20ms mono 16kHz PCM in [-1, 1]"},
                "fe_state": {"dtype": "float32", "shape": [1, 240], "desc": "Initialize to zeros; pass new_fe_state next step"},
                "h0": {"dtype": "float32", "shape": [1, 256], "desc": "GRU layer 0 hidden state; zero on reset()"},
                "h1": {"dtype": "float32", "shape": [1, 256], "desc": "GRU layer 1 hidden state; zero on reset()"},
            },
            "outputs": {
                "p_end": {"dtype": "float32", "shape": [1, 1], "desc": "End-of-turn probability in [0, 1]"},
                "new_fe_state": {"dtype": "float32", "shape": [1, 240]},
                "new_h0": {"dtype": "float32", "shape": [1, 256]},
                "new_h1": {"dtype": "float32", "shape": [1, 256]},
            },
        },
        "judge_a1": {
            "filename": a1_dst.name,
            "size_bytes": a1_dst.stat().st_size,
            "size_mb": round(a1_dst.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(a1_dst),
            "source_model": "kvoice-a1-unfreeze-phase3_5_asst-int8-dyn (selective INT8, FP32 attn+head)",
            "inputs": {
                "input_features": {
                    "dtype": "float32",
                    "shape": [1, 80, 800],
                    "desc": "8s 16kHz left-padded Whisper log-mel spectrogram (do_normalize=True, n_fft=400, hop=160, periodic Hann)",
                }
            },
            "outputs": {
                "p_end": {"dtype": "float32", "shape": [1, 1], "desc": "Semantic end-of-turn probability in [0, 1]"}
            },
        },
        "whisper_mel_filters": {
            "filename": mel_dst.name,
            "size_bytes": mel_dst.stat().st_size,
            "size_mb": round(mel_dst.stat().st_size / (1024**2), 4),
            "sha256": sha256_file(mel_dst),
            "format": "raw little-endian float32 row-major matrix of shape [201, 80]",
        },
    }

    total_mb = round(sum(f["size_bytes"] for f in files_meta.values()) / (1024**2), 3)

    policy_doc = {
        "bundle_id": "kvoice-turn-hybrid-v1",
        "architecture": "F3-Plus (B1 Causal 50Hz Sentinel Veto + A1 Selective-INT8 Semantic Judge Weighted Confirmation)",
        "languages": ["zh", "en", "zh-en"],
        "sample_rate_hz": SR,
        "chunk_samples_20ms": FRAME_SAMPLES,
        "ring_buffer_seconds": 8,
        "total_bundle_size_mb": total_mb,
        "default_profile": "balanced",
        "profiles": {
            "balanced": {
                "description": "Default recommended profile for KBot desktop + noisy room safety (DEV-locked SAFE on 26 sessions).",
                "min_silence_ms": 550.0,
                "max_wait_ms": 1000.0,
                "b1_gate": 0.65,
                "w_a": 0.60,
                "w_b": 0.40,
                "thr_fused": 0.60,
            },
            "snappy_assistant": {
                "description": "Faster 1-on-1 close-talk command profile (DEV-locked on close-talk bilingual speech; slightly higher barge-in in long monologues).",
                "min_silence_ms": 350.0,
                "max_wait_ms": 850.0,
                "b1_gate": 0.55,
                "w_a": 0.60,
                "w_b": 0.40,
                "thr_fused": 0.55,
            },
        },
        "files": files_meta,
        "verified_benchmarks_single_thread_cpu": {
            "strict_same_speaker_463_pairs_auc": {"overall": 0.7945, "zh": 0.7478, "en": 0.8134, "zh_en": 0.8494, "pair_accuracy": 0.8056},
            "ext_smart_turn_dialogue_auc": {"overall": 0.9312, "zh": 0.9442, "en": 0.9342},
            "balanced_profile_26_sessions": {
                "turn_barge_in_rate": 0.0644,
                "model_only_barge_in_rate": 0.0222,
                "mean_wait_ms": 815.6,
                "p95_wait_ms": 1032.0,
                "early_endpoint_rate": 0.6193,
                "a1_skip_rate_pauses": 0.7290,
                "behavioral_counterfactual_passed": True,
                "pause_only_false_trigger_rate": 0.0,
            },
            "kbot_replay_checks": {
                "chinese_self_correction_barge_in": "0/4 (vs Smart Turn v3.2 3/4)",
                "dual_command_800ms_premature_split_rate": 0.0,
                "dual_command_1000ms_clean_split_rate": 1.0,
            },
            "cpu_and_memory": {
                "b1_step_latency_p95_ms": 0.094,
                "a1_call_latency_p95_ms": 27.4,
                "combined_cpu_s_per_audio_min": 0.31,
                "b1_concurrent_4t_asr_missed_20ms_deadlines": "0/3000",
                "total_delta_rss_mb_approx": 60,
            },
        },
        "licenses_and_provenance": {
            "route_a_base": "openai/whisper-tiny (MIT)",
            "training_corpora": [
                "pipecat-ai/smart-turn-data-v3.2-train (CC-BY-4.0)",
                "CAiRE/ASCEND (CC-BY-SA-4.0)",
                "edinburghcstr/ami (CC-BY-4.0)",
                "AISHELL/AISHELL-4 (Apache-2.0)",
            ],
            "note": "No user private recordings were used. Check CC-BY-SA-4.0 / CC-BY-4.0 attribution terms for commercial redistribution.",
        },
    }
    write_json(out_dir / "policy.json", policy_doc)

    # Generate deterministic golden test vectors for cross-language runtime verification in KBot!
    det = KVoiceHybridTurnDetector.from_bundle(out_dir, profile="balanced", threads=1, verify_sha256=True)
    vectors = []

    # Vector 1: 1.0s pure silence (MUST veto via B1, never wake A1!)
    det.reset()
    sil_wav = np.zeros(SR, dtype=np.float32)
    p_b1_sil = det.feed_audio(sil_wav)
    dec_sil = det.check_pause(vad_silence_ms=600.0)
    p_a1_sil, _ = det.score_judge_now()
    vectors.append({
        "name": "pure_silence_1s",
        "generator": "zeros(16000)",
        "vad_silence_ms": 600.0,
        "expected_p_b1": round(p_b1_sil, 6),
        "expected_p_a1": round(p_a1_sil, 6),
        "expected_decision": dec_sil.to_dict(),
    })

    # Vector 2: 0.8s deterministic 440Hz sine (amp=0.2) + 0.6s silence
    det.reset()
    t = np.arange(int(0.8 * SR), dtype=np.float32) / SR
    tone_wav = np.concatenate([0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32), np.zeros(int(0.6 * SR), dtype=np.float32)])
    p_b1_tone = det.feed_audio(tone_wav)
    dec_tone = det.check_pause(vad_silence_ms=600.0)
    p_a1_tone, _ = det.score_judge_now()
    vectors.append({
        "name": "sine_440hz_0.8s_plus_0.6s_silence",
        "generator": "concat(0.2*sin(2*pi*440*t[:12800]), zeros(9600))",
        "vad_silence_ms": 600.0,
        "expected_p_b1": round(p_b1_tone, 6),
        "expected_p_a1": round(p_a1_tone, 6),
        "expected_decision": dec_tone.to_dict(),
    })

    # Vector 3: Real KBot replay command (if present in cache) + 0.6s silence
    cmd_wav_p = CACHE_DIR / "replay_bundle" / "cmd14.wav"
    if cmd_wav_p.exists():
        w_cmd, _ = sf.read(cmd_wav_p, dtype="float32")
        if w_cmd.ndim > 1:
            w_cmd = w_cmd.mean(axis=-1)
        w_cmd = np.concatenate([w_cmd, np.zeros(int(0.6 * SR), dtype=np.float32)])
        det.reset()
        p_b1_cmd = det.feed_audio(w_cmd)
        dec_cmd = det.check_pause(vad_silence_ms=600.0)
        p_a1_cmd, _ = det.score_judge_now()
        vectors.append({
            "name": "replay_cmd14_plus_0.6s_silence",
            "source_file": "cmd14.wav + 600ms zeros",
            "vad_silence_ms": 600.0,
            "expected_p_b1": round(p_b1_cmd, 6),
            "expected_p_a1": round(p_a1_cmd, 6),
            "expected_decision": dec_cmd.to_dict(),
        })

    write_json(out_dir / "test_vectors.json", {"bundle_id": "kvoice-turn-hybrid-v1", "tolerance": 1e-4, "vectors": vectors})
    print(f"[package] Built standalone KBot bundle at {out_dir} ({total_mb:.3f} MB total)!", flush=True)
    for k, f in files_meta.items():
        print(f"  - {f['filename']:28s} {f['size_mb']:6.3f} MB  sha256={f['sha256'][:16]}...", flush=True)
    for v in vectors:
        print(f"  [vec:{v['name']}] p_b1={v['expected_p_b1']:.4f}, p_a1={v['expected_p_a1']:.4f}, should_end={v['expected_decision']['should_end']} ({v['expected_decision']['reason']})", flush=True)


if __name__ == "__main__":
    main()
