"""Baseline detectors and unified causal scorer interfaces.

Includes:
- SmartTurnOnnxScorer (A0: Smart Turn v3.2 CPU INT8, or any exported Route A ONNX)
- CueLightNanoOnnxScorer (B0: original English CueLight Nano streaming ONNX)
- RouteBOnnxScorer (B1/B2 exported single-step stateful ONNX)
- SileroVadWrapper (via sherpa-onnx, exact match to KBot replay bundle)
- KBotLightEndpointRunner (read-only invocation of KBot's actual `createChineseEndpointDetector` via Node)

All streaming scorers expose the KBot integration contract output:
    {"modelVersion": str, "audioThroughMs": float, "pEnd": float}
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from kvoice_td.features import ROUTE_B_FRAME, RouteAFeatureExtractor, SR


@dataclass
class TurnScore:
    model_version: str
    audio_through_ms: float
    p_end: float
    latency_ms: float = 0.0

    def to_contract_dict(self) -> dict[str, Any]:
        return {
            "modelVersion": self.model_version,
            "audioThroughMs": round(self.audio_through_ms, 2),
            "pEnd": float(self.p_end),
        }


def make_cpu_session(onnx_path: str | Path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


class SmartTurnOnnxScorer:
    """On-demand Route A scorer (A0 Smart Turn v3.2 CPU or trained Route A FP32/INT8 ONNX)."""

    def __init__(self, onnx_path: str | Path, model_version: str = "smart-turn-v3.2-cpu", threads: int = 1):
        self.onnx_path = Path(onnx_path)
        self.model_version = model_version
        self.session = make_cpu_session(self.onnx_path, threads=threads)
        self.input_name = self.session.get_inputs()[0].name
        self.fe = RouteAFeatureExtractor(chunk_length=8)

    def score_prefix(self, audio_prefix: np.ndarray, audio_through_ms: float | None = None) -> TurnScore:
        """Strictly causal: receives only audio up to current time."""
        t0 = time.perf_counter()
        feats = self.fe(audio_prefix)  # (80, 800)
        inp = np.expand_dims(feats, axis=0)
        out = self.session.run(None, {self.input_name: inp})[0]
        p_end = float(np.asarray(out).reshape(-1)[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms = audio_through_ms if audio_through_ms is not None else (len(audio_prefix) / SR) * 1000.0
        return TurnScore(self.model_version, ms, p_end, elapsed_ms)


class CueLightNanoOnnxScorer:
    """B0 baseline: original English CueLight Nano single-step ONNX scorer."""

    def __init__(
        self,
        onnx_path: str | Path,
        config_json_path: str | Path,
        model_version: str = "cuelight-nano-en-v1",
        threads: int = 1,
    ):
        self.onnx_path = Path(onnx_path)
        self.model_version = model_version
        self.cfg = json.loads(Path(config_json_path).read_text(encoding="utf-8"))
        self.session = make_cpu_session(self.onnx_path, threads=threads)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.audio_input_name = [n for n in self.input_names if n not in self.cfg["states"]][0]
        self.state_names = list(self.cfg["states"].keys())
        self.reset()

    def reset(self) -> None:
        self.states = {k: np.zeros(shape, dtype=np.float32) for k, shape in self.cfg["states"].items()}
        self.samples_consumed = 0
        self.p_speech = 0.0

    def step(self, chunk_320: np.ndarray) -> TurnScore:
        t0 = time.perf_counter()
        x = np.asarray(chunk_320, dtype=np.float32).reshape(1, ROUTE_B_FRAME)
        feeds = {self.audio_input_name: x}
        feeds.update(self.states)
        outs = self.session.run(None, feeds)
        out_map = dict(zip(self.output_names, outs))

        # Find logits/prob outputs and updated states
        # CueLight ONNX outputs: logits (1, 2) or (p_speech, p_end) followed by new states
        first = np.asarray(outs[0]).reshape(-1)
        if first.size >= 2:
            # Raw logits [speech, complete] -> sigmoid
            if first.min() < 0.0 or first.max() > 1.0:
                p_speech = float(1.0 / (1.0 + np.exp(-np.clip(first[0], -30.0, 30.0))))
                p_end = float(1.0 / (1.0 + np.exp(-np.clip(first[1], -30.0, 30.0))))
            else:
                p_speech = float(first[0])
                p_end = float(first[1])
            state_outs = outs[1:]
        else:
            p_speech = float(outs[0].reshape(-1)[0])
            p_end = float(outs[1].reshape(-1)[0])
            state_outs = outs[2:]

        for name, val in zip(self.state_names, state_outs):
            self.states[name] = np.asarray(val, dtype=np.float32)

        self.p_speech = p_speech
        self.samples_consumed += ROUTE_B_FRAME
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TurnScore(self.model_version, (self.samples_consumed / SR) * 1000.0, p_end, elapsed_ms)

    def run_stream(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Process full audio strictly causally in 20 ms chunks -> (times_ms, p_ends, step_latencies_ms)."""
        self.reset()
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        n_steps = len(x) // ROUTE_B_FRAME
        times_ms = np.zeros(n_steps, dtype=np.float64)
        p_ends = np.zeros(n_steps, dtype=np.float32)
        lats: list[float] = []
        for i in range(n_steps):
            s = self.step(x[i * ROUTE_B_FRAME : (i + 1) * ROUTE_B_FRAME])
            times_ms[i] = s.audio_through_ms
            p_ends[i] = s.p_end
            lats.append(s.latency_ms)
        return times_ms, p_ends, lats


class RouteBOnnxScorer:
    """Exported Route B single-step stateful ONNX scorer."""

    def __init__(self, onnx_path: str | Path, model_version: str = "kvoice-route-b", hidden_dim: int = 256, threads: int = 1):
        self.onnx_path = Path(onnx_path)
        self.model_version = model_version
        self.session = make_cpu_session(self.onnx_path, threads=threads)
        for inp in self.session.get_inputs():
            if inp.name == "h0" and len(inp.shape) == 2 and isinstance(inp.shape[1], int):
                hidden_dim = int(inp.shape[1])
        self.hidden_dim = hidden_dim
        self.reset()

    def reset(self) -> None:
        self.fe_state = np.zeros((1, 240), dtype=np.float32)
        self.h0 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.h1 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.samples_consumed = 0

    def step(self, chunk_320: np.ndarray) -> TurnScore:
        t0 = time.perf_counter()
        x = np.asarray(chunk_320, dtype=np.float32).reshape(1, ROUTE_B_FRAME)
        p_end_arr, self.fe_state, self.h0, self.h1 = self.session.run(
            None,
            {
                "audio_chunk": x,
                "fe_state": self.fe_state,
                "h0": self.h0,
                "h1": self.h1,
            },
        )
        self.samples_consumed += ROUTE_B_FRAME
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TurnScore(
            self.model_version,
            (self.samples_consumed / SR) * 1000.0,
            float(np.asarray(p_end_arr).reshape(-1)[0]),
            elapsed_ms,
        )

    def run_stream(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
        self.reset()
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        n_steps = len(x) // ROUTE_B_FRAME
        times_ms = np.zeros(n_steps, dtype=np.float64)
        p_ends = np.zeros(n_steps, dtype=np.float32)
        lats: list[float] = []
        for i in range(n_steps):
            s = self.step(x[i * ROUTE_B_FRAME : (i + 1) * ROUTE_B_FRAME])
            times_ms[i] = s.audio_through_ms
            p_ends[i] = s.p_end
            lats.append(s.latency_ms)
        return times_ms, p_ends, lats


class SileroVadDetector:
    """Causal Silero VAD wrapper via sherpa-onnx (512-sample chunks = 32 ms)."""

    def __init__(self, model_path: str | Path, min_silence_s: float = 0.55, min_speech_s: float = 0.10):
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(model_path)
        cfg.silero_vad.min_silence_duration = min_silence_s
        cfg.silero_vad.min_speech_duration = min_speech_s
        self.min_silence_s = min_silence_s
        self.min_speech_s = min_speech_s
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

    def detect_speech_ends_ms(self, audio: np.ndarray) -> tuple[list[float], float]:
        """Feed audio in 512-sample blocks strictly causally -> (end_times_ms, wall_ms)."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.vad.reset()
        ends: list[float] = []
        t0 = time.perf_counter()
        for i in range(0, len(x) - 511, 512):
            self.vad.accept_waveform(x[i : i + 512])
            while not self.vad.empty():
                ends.append((i + 512) / (SR / 1000.0))
                self.vad.pop()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return ends, wall_ms


class SileroFrameVad:
    """Direct frame-level Silero VAD (512 samples = 32 ms) via ONNX Runtime for unified-timeline pause tracking."""

    def __init__(self, model_path: str | Path, threshold: float = 0.5, threads: int = 1):
        self.session = make_cpu_session(model_path, threads=threads)
        self.threshold = threshold
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.reset()

    def reset(self) -> None:
        if "state" in self.input_names:
            self._v5 = True
            self.state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, 64), dtype=np.float32)
        else:
            self._v5 = False
            self.h = np.zeros((2, 1, 64), dtype=np.float32)
            self.c = np.zeros((2, 1, 64), dtype=np.float32)

    def step_512(self, chunk_512: np.ndarray) -> float:
        x = np.asarray(chunk_512, dtype=np.float32).reshape(1, 512)
        sr = np.array(SR, dtype=np.int64)
        if self._v5:
            x_ctx = np.concatenate([self._context, x], axis=1)
            out, self.state = self.session.run(None, {"input": x_ctx, "state": self.state, "sr": sr})
            self._context = x_ctx[:, -64:]
            return float(out.reshape(-1)[0])
        out, self.h, self.c = self.session.run(None, {"input": x, "h": self.h, "c": self.c, "sr": sr})
        return float(out.reshape(-1)[0])

    def speech_probs(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (frame_end_ms, speech_prob) at 32 ms resolution."""
        self.reset()
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        n = len(x) // 512
        times = np.zeros(n, dtype=np.float64)
        probs = np.zeros(n, dtype=np.float32)
        for i in range(n):
            probs[i] = self.step_512(x[i * 512 : (i + 1) * 512])
            times[i] = ((i + 1) * 512 / SR) * 1000.0
        return times, probs


def run_kbot_light_detector(
    pcm_files: list[dict[str, Any]],
    kbot_workbench_dir: str | Path,
) -> dict[str, list[list[Any]]]:
    """Read-only Node invocation of KBot's actual `createChineseEndpointDetector` on 16kHz PCM16 files."""
    wb = Path(kbot_workbench_dir)
    pipeline_mjs = wb / "core" / "voice-pipeline.mjs"
    if not pipeline_mjs.exists():
        raise FileNotFoundError(f"KBot voice-pipeline.mjs not found at {pipeline_mjs}")

    script = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
const pipelinePath = process.argv[1];
const { createChineseEndpointDetector } = await import(pathToFileURL(pipelinePath).href);
const items = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {};
for (const item of items) {
  const buf = fs.readFileSync(item.pcm_path);
  const det = createChineseEndpointDetector();
  const evs = det.feedPcm(buf);
  out[item.id] = evs.map(e => [e.kind, e.tMs]);
}
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(pipeline_mjs)],
        input=json.dumps(pcm_files),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout)
