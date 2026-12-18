"""Build self-contained offline KBot release bundles:
  - `--variant v2-clean` (default): `models/release/kvoice-turn-hybrid-v2-clean/` (100% ZERO-SA Commercial Clean: MIT + Apache-2.0 + CC-BY-4.0, includes `silero-vad.onnx`, 15.58 MB total)
  - `--variant v1`                : `models/release/kvoice-turn-hybrid-v1/` (Research edition including ASCEND CC-BY-SA-4.0, 13.44 MB)

Zero PyTorch / Transformers / KVoice HTTP dependency at runtime.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from transformers import WhisperFeatureExtractor

from kvoice_td.common import CACHE_DIR, MODELS_DIR, ensure_dirs, sha256_file, write_json
from kvoice_td.hybrid import FRAME_SAMPLES, KVoiceHybridTurnDetector, SR


def main() -> None:
    parser = argparse.ArgumentParser(description="Package self-contained offline KBot turn-detection bundle")
    parser.add_argument("--variant", choices=("v2-clean", "v1"), default="v2-clean")
    args = parser.parse_args()

    ensure_dirs()
    is_clean = args.variant == "v2-clean"
    bundle_id = "kvoice-turn-hybrid-v2-clean" if is_clean else "kvoice-turn-hybrid-v1"
    out_dir = MODELS_DIR / "release" / bundle_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_clean:
        b1_src = MODELS_DIR / "exports/phase4_clean_full/kvoice-b1-pure-phase4_clean_full/kvoice-b1-pure-phase4_clean_full-step-fp32.onnx"
        a1_src = MODELS_DIR / "exports/phase4_clean_full/kvoice-a1-unfreeze-phase4_clean_full/kvoice-a1-unfreeze-phase4_clean_full-int8-dyn.onnx"
        b1_model_name = "kvoice-b2-distill-phase4_clean_full-h256-fp32 (100% zero-SA, distilled from A1-Clean-Full)"
        a1_model_name = "kvoice-a1-unfreeze-phase4_clean_full-int8-l2fc2 (100% zero-SA, full 4-layer unfreeze, selective INT8 FP32 attn+head+L2_fc2)"
    else:
        b1_src = MODELS_DIR / "exports/phase3_0/kvoice-b1-30-h256-phase3_0/kvoice-b1-30-h256-phase3_0-step-fp32.onnx"
        a1_src = MODELS_DIR / "exports/phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst-int8-dyn.onnx"
        b1_model_name = "kvoice-b1-30-h256-phase3_0-step-fp32"
        a1_model_name = "kvoice-a1-unfreeze-phase3_5_asst-int8-dyn (selective INT8, FP32 attn+head)"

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
            "source_model": b1_model_name,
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
            "source_model": a1_model_name,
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

    if is_clean:
        sil_src = MODELS_DIR / "baselines" / "silero-vad.onnx"
        if not sil_src.exists():
            raise FileNotFoundError(f"Missing silero-vad.onnx at {sil_src}")
        sil_dst = out_dir / "silero-vad.onnx"
        shutil.copy2(sil_src, sil_dst)
        files_meta["vad_silero"] = {
            "filename": sil_dst.name,
            "size_bytes": sil_dst.stat().st_size,
            "size_mb": round(sil_dst.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(sil_dst),
            "license": "MIT",
            "recommended_hysteresis": {"frame_samples": 512, "context_samples": 64, "start_threshold": 0.50, "start_min_frames": 2, "end_threshold": 0.35},
            "desc": "Silero VAD v5 ONNX (0.082ms/32ms frame); replaces energy VAD to prevent ambient noise timer resets.",
        }

    total_mb = round(sum(f["size_bytes"] for f in files_meta.values()) / (1024**2), 3)

    if is_clean:
        profiles_doc = {
            "balanced": {
                "description": "Default recommended 100% zero-SA balanced commercial profile (full 64-shard Smart Turn + 70 AISHELL-4 + 28 AMI, A1->B2 distilled, CF gate PASS, 0/4 Mandarin self-correction barge-in).",
                "min_silence_ms": 550.0,
                "max_wait_ms": 1000.0,
                "b1_gate": 0.35,
                "w_a": 0.65,
                "w_b": 0.35,
                "thr_fused": 0.57,
            },
            "snappy_assistant": {
                "description": "Fast 1-on-1 close-talk command profile (4.13% BR / 1.65% model-only BR, 631.5ms mean / 434ms median on zero-shot bilingual close-talk; never set min_silence_ms < 350ms).",
                "min_silence_ms": 350.0,
                "max_wait_ms": 850.0,
                "b1_gate": 0.20,
                "w_a": 0.75,
                "w_b": 0.25,
                "thr_fused": 0.55,
            },
        }
        benchmarks_doc = {
            "strict_same_speaker_463_pairs_auc": {"overall": 0.7862, "a1_standalone": 0.7856, "b2_distill_standalone": 0.6641, "zh": 0.7489, "en": 0.8070, "zh_en": 0.7906, "pair_accuracy": 0.8164, "note": "100% zero-shot on ASCEND (beats v1 80.56% pair acc & 0.7478 zh!)"},
            "ext_smart_turn_dialogue_auc": {"overall": 0.9712, "zh": 0.9587, "en": 0.9793, "note": "Beats Smart Turn v3.2 on Mandarin (0.9587 vs 0.9485) and beats v1 (+0.040 overall)"},
            "balanced_profile_26_sessions": {
                "turn_barge_in_rate": 0.0711,
                "model_only_barge_in_rate": 0.0311,
                "mean_wait_ms": 860.6,
                "p95_wait_ms": 1032.0,
                "early_endpoint_rate": 0.4630,
                "a1_skip_rate_pauses": 0.6420,
                "behavioral_counterfactual_passed": True,
                "pos_trigger_rate_delta": 0.017,
                "neg_turn_barge_in_delta": 0.037,
                "pause_only_false_trigger_rate": 0.0,
            },
            "snappy_assistant_zero_shot_close_talk": {
                "turn_barge_in_rate": 0.0413,
                "model_only_barge_in_rate": 0.0165,
                "mean_wait_ms": 631.5,
                "median_wait_ms": 434.0,
                "early_endpoint_rate": 0.6000,
            },
            "kbot_replay_checks": {
                "chinese_self_correction_barge_in": "0/4 (vs Smart Turn v3.2 3/4)",
                "dual_command_premature_split_rate_all_gaps": 0.0,
                "dual_command_1500ms_clean_split_rate": 1.0,
            },
            "cpu_and_memory": {
                "silero_vad_step_avg_ms": 0.082,
                "b2_step_latency_p95_ms": 0.094,
                "a1_call_latency_med_ms": 35.1,
                "combined_cpu_s_per_audio_min_with_silero": 0.50,
                "b1_concurrent_4t_asr_missed_20ms_deadlines": "0/3000",
                "total_delta_rss_mb_approx": 68,
            },
        }
        licenses_doc = {
            "zero_sharealike_verified": True,
            "zero_noncommercial_verified": True,
            "vad_base": "snakers4/silero-vad v5 (MIT)",
            "route_a_base": "openai/whisper-tiny (MIT)",
            "training_corpora": [
                "pipecat-ai/smart-turn-data-v3.2-train (64 shards, CC-BY-4.0)",
                "edinburghcstr/ami (28 IHM train shards, CC-BY-4.0)",
                "AISHELL/AISHELL-4 (70 train meetings, Apache-2.0)",
            ],
            "note": "100% ShareAlike-free (zero CC-BY-SA) and NonCommercial-free. Only standard MIT / Apache-2.0 / CC-BY-4.0 attribution notices required for commercial redistribution. No user private recordings were used.",
        }
    else:
        profiles_doc = {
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
        }
        benchmarks_doc = {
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
        }
        licenses_doc = {
            "zero_sharealike_verified": False,
            "route_a_base": "openai/whisper-tiny (MIT)",
            "training_corpora": [
                "pipecat-ai/smart-turn-data-v3.2-train (CC-BY-4.0)",
                "CAiRE/ASCEND (CC-BY-SA-4.0)",
                "edinburghcstr/ami (CC-BY-4.0)",
                "AISHELL/AISHELL-4 (Apache-2.0)",
            ],
            "note": "No user private recordings were used. Check CC-BY-SA-4.0 / CC-BY-4.0 attribution terms for commercial redistribution.",
        }

    policy_doc = {
        "bundle_id": bundle_id,
        "architecture": "F3-Plus (Silero VAD + B1 Causal 50Hz Sentinel Veto + A1 Selective-INT8 Semantic Judge Weighted Confirmation)" if is_clean else "F3-Plus (B1 Causal 50Hz Sentinel Veto + A1 Selective-INT8 Semantic Judge Weighted Confirmation)",
        "languages": ["zh", "en", "zh-en"],
        "sample_rate_hz": SR,
        "chunk_samples_20ms": FRAME_SAMPLES,
        "ring_buffer_seconds": 8,
        "total_bundle_size_mb": total_mb,
        "default_profile": "balanced",
        "profiles": profiles_doc,
        "files": files_meta,
        "verified_benchmarks_single_thread_cpu": benchmarks_doc,
        "licenses_and_provenance": licenses_doc,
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

    write_json(out_dir / "test_vectors.json", {"bundle_id": bundle_id, "tolerance": 1e-4, "vectors": vectors})
    print(f"[package] Built standalone KBot bundle at {out_dir} ({total_mb:.3f} MB total)!", flush=True)
    for k, f in files_meta.items():
        print(f"  - {f['filename']:28s} {f['size_mb']:6.3f} MB  sha256={f['sha256'][:16]}...", flush=True)
    for v in vectors:
        print(f"  [vec:{v['name']}] p_b1={v['expected_p_b1']:.4f}, p_a1={v['expected_p_a1']:.4f}, should_end={v['expected_decision']['should_end']} ({v['expected_decision']['reason']})", flush=True)


if __name__ == "__main__":
    main()
