"""Zero-PyTorch standalone runtime for KVoice Hybrid Turn Detection (F3-Plus: B1 Sentinel + A1 Semantic Judge).

Dependencies: ONLY `numpy` and `onnxruntime` (no `torch`, no `transformers`, no `librosa`, no KVoice HTTP service).

Architecture (`kvoice-turn-hybrid-v1`, total 13.43 MB):
  1. Sentinel (`sentinel_b1_fp32.onnx`, 3.31 MB):
     - Always-on causal 50 Hz (20 ms / 320 samples) streaming GRU (~0.08 ms/step, ~0.24 CPU-s/min).
     - Vetoes ~72.9% of mid-turn pauses immediately at 0 ms extra latency (`0.0%` pure-silence false trigger).
  2. Judge (`judge_a1_sel_int8.onnx`, 10.06 MB):
     - Whisper-Tiny bilingual (`zh / en / zh-en`) semantic turn detector (Selective INT8, ~26 ms/call).
     - Woken ONLY when `vad_silence_ms >= min_silence_ms` AND `p_b1 >= b1_gate` (~27% of pauses).
  3. Final Decision (`F3-Plus`):
     - `p_fused = w_a * p_a1 + w_b * p_b1` (`0.60 * p_a1 + 0.40 * p_b1 >= 0.60`), with hard `max_wait_ms` timeout
       and stale-score discard if speech resumes before inference finishes.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

SR = 16000
FRAME_SAMPLES = 320        # 20 ms @ 16 kHz
RING_SECONDS = 8
RING_SAMPLES = SR * RING_SECONDS  # 128,000 samples


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class PureNumpyWhisperMel:
    """Exact pure-NumPy replica of `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`.

    Matches HuggingFace `transformers.WhisperFeatureExtractor` to `< 1e-6` max abs diff with zero PyTorch/HF deps.
    """

    def __init__(self, mel_filters_path: str | Path):
        p = Path(mel_filters_path)
        arr = np.fromfile(str(p), dtype=np.float32)
        if arr.size != 201 * 80:
            raise ValueError(f"Expected 201*80 float32 mel filterbank in {p}, got {arr.size} floats")
        self.mel_filters = arr.reshape(201, 80).astype(np.float64)
        self.n_fft = 400
        self.hop = 160
        self.n_frames = 800
        # Periodic Hann window of length 400
        self.window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(self.n_fft, dtype=np.float64) / self.n_fft))
        self._frame_idx = np.arange(self.n_fft)[None, :] + (np.arange(self.n_frames) * self.hop)[:, None]

    def __call__(self, audio_16k: np.ndarray) -> np.ndarray:
        """Convert mono 16 kHz float32 audio (any length) -> `(1, 80, 800)` float32 Whisper features."""
        x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if len(x) > RING_SAMPLES:
            x = x[-RING_SAMPLES:]
        elif len(x) < RING_SAMPLES:
            x = np.pad(x, (RING_SAMPLES - len(x), 0), mode="constant", constant_values=0.0)

        # WhisperFeatureExtractor `do_normalize=True` zero-mean unit-variance waveform normalization
        x64 = x.astype(np.float64)
        mean = float(np.mean(x64))
        var = float(np.var(x64))
        x_norm = (x64 - mean) / np.sqrt(var + 1e-7)

        pad = self.n_fft // 2  # 200
        x_pad = np.pad(x_norm, (pad, pad), mode="reflect")
        frames = x_pad[self._frame_idx] * self.window[None, :]
        spec = np.fft.rfft(frames, n=self.n_fft, axis=-1)
        power = spec.real * spec.real + spec.imag * spec.imag  # (800, 201)
        mel = power @ self.mel_filters  # (800, 80)
        log_mel = np.log10(np.maximum(mel, 1e-10)).T  # (80, 800)
        log_mel = np.maximum(log_mel, log_mel.max() - 8.0)
        out = ((log_mel + 4.0) / 4.0).astype(np.float32)
        return np.expand_dims(out, axis=0)


@dataclass
class HybridDecision:
    should_end: bool
    reason: str               # "timeout" | "min_silence_wait" | "b1_veto" | "hybrid_confirm" | "judge_wait" | "stale_discarded"
    p_b1: float
    p_a1: float | None
    p_fused: float | None
    judge_called: bool
    judge_latency_ms: float
    turn_generation: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KVoiceHybridTurnDetector:
    """Unified single-component offline turn detector for KBot (`kvoice-turn-hybrid-v1`).

    Usage:
        det = KVoiceHybridTurnDetector.from_bundle("models/release/kvoice-turn-hybrid-v1", profile="balanced")
        # For every 20 ms (320 samples) mic frame:
        p_b1 = det.feed_pcm_20ms(chunk_320)
        # When Silero VAD reports trailing silence >= min_silence_ms:
        dec = det.check_pause(vad_silence_ms)
        if dec.should_end:
            det.reset()  # commit turn and reset state!
    """

    def __init__(
        self,
        sentinel_onnx: str | Path,
        judge_onnx: str | Path,
        mel_filters_bin: str | Path,
        policy: dict[str, Any],
        threads: int = 1,
    ):
        self.policy = dict(policy)
        self.min_silence_ms = float(policy["min_silence_ms"])
        self.max_wait_ms = float(policy["max_wait_ms"])
        self.b1_gate = float(policy["b1_gate"])
        self.w_a = float(policy["w_a"])
        self.w_b = float(policy["w_b"])
        self.thr_fused = float(policy["thr_fused"])

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._b1_sess = ort.InferenceSession(str(sentinel_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self._a1_sess = ort.InferenceSession(str(judge_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self._a1_input_name = self._a1_sess.get_inputs()[0].name
        self._mel = PureNumpyWhisperMel(mel_filters_bin)

        # Auto-detect B1 hidden_dim from ONNX input `h0`
        self._hidden_dim = 256
        for inp in self._b1_sess.get_inputs():
            if inp.name == "h0" and len(inp.shape) == 2 and isinstance(inp.shape[1], int):
                self._hidden_dim = int(inp.shape[1])

        self._turn_generation = 0
        self.reset()

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        profile: str = "balanced",
        threads: int = 1,
        verify_sha256: bool = True,
    ) -> "KVoiceHybridTurnDetector":
        bdir = Path(bundle_dir)
        cfg = json.loads((bdir / "policy.json").read_text(encoding="utf-8"))
        files = cfg["files"]
        b1_p = bdir / files["sentinel_b1"]["filename"]
        a1_p = bdir / files["judge_a1"]["filename"]
        mel_p = bdir / files["whisper_mel_filters"]["filename"]

        if verify_sha256:
            for key, p in (("sentinel_b1", b1_p), ("judge_a1", a1_p), ("whisper_mel_filters", mel_p)):
                expected = files[key]["sha256"]
                actual = _sha256_file(p)
                if actual != expected:
                    raise ValueError(f"SHA-256 mismatch for {p.name}: expected {expected}, got {actual}")

        profiles = cfg["profiles"]
        if profile not in profiles:
            raise KeyError(f"Unknown profile '{profile}'. Available: {sorted(profiles.keys())}")
        return cls(b1_p, a1_p, mel_p, profiles[profile], threads=threads)

    @property
    def turn_generation(self) -> int:
        return self._turn_generation

    def reset(self) -> None:
        """Reset streaming GRU hidden state and 8-second audio ring buffer on turn commit / barge-in / mute."""
        self._fe_state = np.zeros((1, 240), dtype=np.float32)
        self._h0 = np.zeros((1, self._hidden_dim), dtype=np.float32)
        self._h1 = np.zeros((1, self._hidden_dim), dtype=np.float32)
        self._ring = np.zeros(RING_SAMPLES, dtype=np.float32)
        self._samples_seen = 0
        self._last_p_b1 = 0.0
        self._turn_generation += 1

    def feed_pcm_20ms(self, chunk_320: np.ndarray) -> float:
        """Feed one causal 20 ms mono 16 kHz PCM chunk in `[-1.0, 1.0]`. Returns updated `p_b1`."""
        x = np.asarray(chunk_320, dtype=np.float32).reshape(-1)
        if x.size != FRAME_SAMPLES:
            raise ValueError(f"Expected {FRAME_SAMPLES} samples (20ms @ 16kHz), got {x.size}")

        # Update 8s rolling ring buffer (shift left by 320 samples)
        self._ring[:-FRAME_SAMPLES] = self._ring[FRAME_SAMPLES:]
        self._ring[-FRAME_SAMPLES:] = x
        self._samples_seen += FRAME_SAMPLES

        p_arr, self._fe_state, self._h0, self._h1 = self._b1_sess.run(
            None,
            {
                "audio_chunk": x.reshape(1, FRAME_SAMPLES),
                "fe_state": self._fe_state,
                "h0": self._h0,
                "h1": self._h1,
            },
        )
        self._last_p_b1 = float(np.asarray(p_arr).reshape(-1)[0])
        return self._last_p_b1

    def feed_audio(self, pcm_16k: np.ndarray) -> float:
        """Convenience helper: feeds an arbitrary-length mono 16 kHz array in 20 ms chunks."""
        x = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        n_full = len(x) // FRAME_SAMPLES
        p = self._last_p_b1
        for i in range(n_full):
            p = self.feed_pcm_20ms(x[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES])
        return p

    def get_audio_window_8s(self) -> np.ndarray:
        """Returns a copy of the exact left-padded 8-second causal audio window currently buffered."""
        return self._ring.copy()

    def score_judge_now(self) -> tuple[float, float]:
        """Run on-demand A1 semantic judge on the current 8s ring buffer. Returns `(p_a1, latency_ms)`."""
        t0 = time.perf_counter()
        feats = self._mel(self._ring)
        out = self._a1_sess.run(None, {self._a1_input_name: feats})[0]
        p_a1 = float(np.asarray(out).reshape(-1)[0])
        return p_a1, (time.perf_counter() - t0) * 1000.0

    def check_pause(
        self,
        vad_silence_ms: float,
        speech_resumed_during_eval: bool = False,
        expected_generation: int | None = None,
    ) -> HybridDecision:
        """Evaluate whether the current VAD silence represents a completed turn (F3-Plus policy).

        Args:
            vad_silence_ms: Elapsed silence duration reported by KBot's Silero VAD (ms).
            speech_resumed_during_eval: Set True if new speech onset arrived while awaiting this decision.
            expected_generation: Optional `turn_generation` snapshot; if reset() occurred meanwhile, discards decision.
        """
        gen = self._turn_generation
        if speech_resumed_during_eval or (expected_generation is not None and expected_generation != gen):
            return HybridDecision(False, "stale_discarded", self._last_p_b1, None, None, False, 0.0, gen)

        if vad_silence_ms >= self.max_wait_ms:
            return HybridDecision(True, "timeout", self._last_p_b1, None, None, False, 0.0, gen)

        if vad_silence_ms < self.min_silence_ms:
            return HybridDecision(False, "min_silence_wait", self._last_p_b1, None, None, False, 0.0, gen)

        # Stage 1: B1 Sentinel Veto (~72.9% of pauses return immediately here at 0 ms extra cost!)
        if self._last_p_b1 < self.b1_gate:
            return HybridDecision(False, "b1_veto", self._last_p_b1, None, None, False, 0.0, gen)

        # Stage 2: A1 Semantic Judge (~27% of pauses) + Weighted F3-Plus Confirmation
        p_a1, lat_ms = self.score_judge_now()
        p_fused = self.w_a * p_a1 + self.w_b * self._last_p_b1
        if p_fused >= self.thr_fused:
            return HybridDecision(True, "hybrid_confirm", self._last_p_b1, p_a1, p_fused, True, round(lat_ms, 2), gen)
        return HybridDecision(False, "judge_wait", self._last_p_b1, p_a1, p_fused, True, round(lat_ms, 2), gen)
