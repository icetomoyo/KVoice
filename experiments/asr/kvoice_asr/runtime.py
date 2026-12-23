"""Zero-PyTorch standalone Python ONNX runtime for KVoice Offline ASR bundles."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from .decode import greedy_decode_logits
from .features import SR, VariableLengthWhisperMel
from .tokenizer import BilingualCtcTokenizer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class KVoiceOnnxAsr:
    """Standalone pure-ONNX offline ASR (only `numpy` + `onnxruntime`, zero PyTorch)."""

    def __init__(
        self,
        onnx_path: str | Path,
        vocab_path: str | Path,
        mel_filters_path: str | Path,
        *,
        threads: int = 4,
    ):
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._sess = ort.InferenceSession(
            str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._sess.get_inputs()[0].name
        self.tokenizer = BilingualCtcTokenizer.load(vocab_path)
        self.mel = VariableLengthWhisperMel(mel_filters_path, pad_to_multiple=4)

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        *,
        variant: str = "int8",
        threads: int = 4,
        verify_sha256: bool = True,
    ) -> "KVoiceOnnxAsr":
        bdir = Path(bundle_dir)
        policy = json.loads((bdir / "policy.json").read_text(encoding="utf-8"))
        files = policy["files"]
        model_key = "asr_int8" if variant == "int8" and "asr_int8" in files else "asr_fp32"
        onnx_p = bdir / files[model_key]["filename"]
        vocab_p = bdir / files["vocab"]["filename"]
        mel_p = bdir / files["whisper_mel_filters"]["filename"]

        if verify_sha256:
            for k, p in ((model_key, onnx_p), ("vocab", vocab_p), ("whisper_mel_filters", mel_p)):
                expected = files[k]["sha256"]
                actual = sha256_file(p)
                if actual != expected:
                    raise ValueError(f"SHA-256 mismatch for {p.name}: expected {expected}, got {actual}")

        return cls(onnx_p, vocab_p, mel_p, threads=threads)

    def transcribe(self, audio_16k: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        feats = self.mel(audio_16k)[None, :, :]  # (1, 80, T)
        logits = self._sess.run(None, {self._input_name: feats})[0]
        text = greedy_decode_logits(logits, self.tokenizer)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        audio_sec = max(1e-6, len(audio_16k) / float(SR))
        return {
            "text": text,
            "latency_ms": round(latency_ms, 2),
            "audio_sec": round(audio_sec, 3),
            "rtf": round((latency_ms / 1000.0) / audio_sec, 4),
            "logits_shape": list(logits.shape),
        }
