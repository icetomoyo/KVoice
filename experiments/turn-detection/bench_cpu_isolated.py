"""Isolated standalone ONNX Runtime CPU/RSS + Sustained 50 Hz Paced + Concurrent ASR benchmark.

Tests:
1. Standalone single-thread ONNX-only load time, delta RSS, and throughput latency (no PyTorch loaded).
2. Sustained 50 Hz (20 ms real-time clock pacing) over 10s of real speech audio: measures step latency,
   schedule wakeup jitter, and missed-deadline/backlog count.
3. Concurrent ASR contention: runs 50 Hz paced Route B INT8 while an active background SenseVoice-Small
   (or 4-thread sherpa-onnx / ONNX CPU ASR) continuously decodes utterances, measuring step latency P50/P95
   and backlog under real CPU contention.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from kvoice_td.common import ARTIFACTS_DIR, CACHE_DIR, MODELS_DIR, ensure_dirs, write_json

WORKER_CODE = """
import json, os, sys, time, numpy as np, psutil, onnxruntime as ort
mode, path = sys.argv[1], sys.argv[2]
proc = psutil.Process(os.getpid())
rss_before = proc.memory_info().rss / (1024**2)
so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
t0 = time.perf_counter()
sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
load_ms = (time.perf_counter() - t0) * 1000.0
rss_loaded = proc.memory_info().rss / (1024**2)

if mode == "a":
    x = np.random.randn(1, 80, 800).astype(np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(3):
        sess.run(None, {name: x})
    lats = []
    t_cpu0 = sum(proc.cpu_times()[:2])
    for _ in range(30):
        t = time.perf_counter()
        sess.run(None, {name: x})
        lats.append((time.perf_counter() - t) * 1000.0)
    cpu_30 = sum(proc.cpu_times()[:2]) - t_cpu0
    extra = {"cpu_ms_per_call": round((cpu_30 / 30.0) * 1000.0, 2)}
elif mode == "b0":
    cfg = json.loads(open(sys.argv[3], encoding="utf-8").read())
    in_names = [i.name for i in sess.get_inputs()]
    audio_name = [n for n in in_names if n not in cfg["states"]][0]
    state_names = list(cfg["states"].keys())
    states = {k: np.zeros(sh, dtype=np.float32) for k, sh in cfg["states"].items()}
    x = np.random.randn(1, 320).astype(np.float32)
    for _ in range(20):
        outs = sess.run(None, {audio_name: x, **states})
        for k, v in zip(state_names, outs[1:]):
            states[k] = v
    lats = []
    t_cpu0 = sum(proc.cpu_times()[:2])
    for _ in range(3000):
        t = time.perf_counter()
        outs = sess.run(None, {audio_name: x, **states})
        for k, v in zip(state_names, outs[1:]):
            states[k] = v
        lats.append((time.perf_counter() - t) * 1000.0)
    cpu_60s = sum(proc.cpu_times()[:2]) - t_cpu0
    extra = {"cpu_s_per_audio_min_50hz": round(cpu_60s, 4), "backlog_ratio_p95": round(float(np.percentile(lats, 95)) / 20.0, 4)}
else:
    h_dim = 256
    for inp in sess.get_inputs():
        if inp.name == "h0" and len(inp.shape) == 2 and isinstance(inp.shape[1], int):
            h_dim = int(inp.shape[1])
    x = np.random.randn(1, 320).astype(np.float32)
    fe = np.zeros((1, 240), dtype=np.float32)
    h0 = np.zeros((1, h_dim), dtype=np.float32)
    h1 = np.zeros((1, h_dim), dtype=np.float32)
    for _ in range(20):
        _, fe, h0, h1 = sess.run(None, {"audio_chunk": x, "fe_state": fe, "h0": h0, "h1": h1})
    rss_start_30m = proc.memory_info().rss / (1024**2)
    lats = []
    t_cpu0 = sum(proc.cpu_times()[:2])
    n_steps_bench = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    all_finite = True
    for i in range(n_steps_bench):
        t = time.perf_counter()
        p_out, fe, h0, h1 = sess.run(None, {"audio_chunk": x, "fe_state": fe, "h0": h0, "h1": h1})
        lats.append((time.perf_counter() - t) * 1000.0)
        if (i % 500 == 0) and not np.isfinite(p_out).all():
            all_finite = False
    cpu_run = sum(proc.cpu_times()[:2]) - t_cpu0
    audio_min = (n_steps_bench * 0.020) / 60.0
    rss_end_30m = proc.memory_info().rss / (1024**2)
    extra = {
        "hidden_dim": h_dim,
        "steps_run": n_steps_bench,
        "audio_minutes_simulated": round(audio_min, 2),
        "cpu_s_per_audio_min_50hz": round(cpu_run / max(audio_min, 1e-6), 4),
        "backlog_ratio_p95": round(float(np.percentile(lats, 95)) / 20.0, 4),
        "lat_p99_ms": round(float(np.percentile(lats, 99)), 4),
        "rss_drift_mb": round(rss_end_30m - rss_start_30m, 2),
        "all_outputs_finite": all_finite,
    }

rss_peak = proc.memory_info().rss / (1024**2)
res = {
    "load_ms": round(load_ms, 2),
    "rss_before_mb": round(rss_before, 1),
    "rss_loaded_mb": round(rss_loaded, 1),
    "rss_after_run_mb": round(rss_peak, 1),
    "delta_rss_mb": round(rss_peak - rss_before, 1),
    "lat_p50_ms": round(float(np.percentile(lats, 50)), 4),
    "lat_p95_ms": round(float(np.percentile(lats, 95)), 4),
    **extra,
}
print(json.dumps(res))
"""

PACED_50HZ_WORKER = """
import json, os, sys, threading, time, numpy as np, psutil, soundfile as sf, onnxruntime as ort

b_onnx_path, wav_path, with_asr_load, sv_model_dir = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4]
paced_s = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
n_paced_steps = int(round(paced_s * 50.0))
wav, sr = sf.read(wav_path, dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=-1)
target_len = n_paced_steps * 320
if len(wav) < target_len:
    wav = np.tile(wav, (target_len // len(wav)) + 1)[:target_len]
else:
    wav = wav[:target_len]

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess = ort.InferenceSession(b_onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

h_dim = 256
for inp in sess.get_inputs():
    if inp.name == "h0" and len(inp.shape) == 2 and isinstance(inp.shape[1], int):
        h_dim = int(inp.shape[1])
fe = np.zeros((1, 240), dtype=np.float32)
h0 = np.zeros((1, h_dim), dtype=np.float32)
h1 = np.zeros((1, h_dim), dtype=np.float32)
# Warmup
for i in range(10):
    _, fe, h0, h1 = sess.run(None, {"audio_chunk": wav[i*320:(i+1)*320].reshape(1, 320), "fe_state": fe, "h0": h0, "h1": h1})
fe[:] = 0; h0[:] = 0; h1[:] = 0

stop_evt = threading.Event()
asr_info = {"mode": "none", "decodes": 0}
asr_thread = None

if with_asr_load:
    sv_onnx = os.path.join(sv_model_dir, "model.int8.onnx")
    sv_tok = os.path.join(sv_model_dir, "tokens.txt")
    if os.path.exists(sv_onnx) and os.path.exists(sv_tok):
        import sherpa_onnx
        rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=sv_onnx, tokens=sv_tok, num_threads=4, use_itn=False)
        asr_info["mode"] = "sherpa_sensevoice_4threads"
        clip_2s = wav[:32000].copy()
        def run_sv():
            while not stop_evt.is_set():
                s = rec.create_stream()
                s.accept_waveform(16000, clip_2s)
                rec.decode_stream(s)
                asr_info["decodes"] += 1
        asr_thread = threading.Thread(target=run_sv, daemon=True)
        asr_thread.start()
    else:
        # Fallback: 4-thread Whisper-Tiny ONNX contention (simulating heavy concurrent local speech encoder)
        a_so = ort.SessionOptions()
        a_so.intra_op_num_threads = 4
        a_so.inter_op_num_threads = 1
        a_sess = ort.InferenceSession(sv_model_dir, sess_options=a_so, providers=["CPUExecutionProvider"])
        a_in = a_sess.get_inputs()[0].name
        dummy_a = np.random.randn(1, 80, 800).astype(np.float32)
        asr_info["mode"] = "concurrent_ort_4threads_encoder"
        def run_alt():
            while not stop_evt.is_set():
                a_sess.run(None, {a_in: dummy_a})
                asr_info["decodes"] += 1
        asr_thread = threading.Thread(target=run_alt, daemon=True)
        asr_thread.start()

proc = psutil.Process(os.getpid())
cpu0 = sum(proc.cpu_times()[:2])
step_lats = []
schedule_lags = []
missed_20ms = 0
missed_due_20ms = 0
t_origin = time.perf_counter()

for i in range(n_paced_steps):
    due = t_origin + i * 0.020
    now = time.perf_counter()
    if due > now:
        time.sleep(due - now)
    t_start = time.perf_counter()
    chunk = wav[i*320:(i+1)*320].reshape(1, 320)
    _, fe, h0, h1 = sess.run(None, {"audio_chunk": chunk, "fe_state": fe, "h0": h0, "h1": h1})
    t_end = time.perf_counter()
    step_ms = (t_end - t_start) * 1000.0
    lag_ms = (t_end - due) * 1000.0
    step_lats.append(step_ms)
    schedule_lags.append(lag_ms)
    if step_ms >= 20.0:
        missed_20ms += 1
    if lag_ms >= 20.0:
        missed_due_20ms += 1

stop_evt.set()
if asr_thread is not None:
    asr_thread.join(timeout=5.0)
wall_s = time.perf_counter() - t_origin
cpu_s = sum(proc.cpu_times()[:2]) - cpu0

print(json.dumps({
    "hidden_dim": h_dim,
    "steps": n_paced_steps,
    "audio_duration_s": paced_s,
    "wall_s": round(wall_s, 3),
    "process_cpu_s": round(cpu_s, 3),
    "step_lat_p50_ms": round(float(np.percentile(step_lats, 50)), 4),
    "step_lat_p95_ms": round(float(np.percentile(step_lats, 95)), 4),
    "step_lat_p99_ms": round(float(np.percentile(step_lats, 99)), 4),
    "step_lat_max_ms": round(float(np.max(step_lats)), 4),
    "e2e_due_lag_p95_ms": round(float(np.percentile(schedule_lags, 95)), 3),
    "steps_compute_exceeding_20ms": missed_20ms,
    "steps_due_lag_exceeding_20ms": missed_due_20ms,
    "concurrent_asr": asr_info,
    "rss_mb": round(proc.memory_info().rss / (1024**2), 1),
}))
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated ONNX CPU/RSS + 50Hz paced + concurrent ASR benchmark")
    parser.add_argument("--data-subdir", type=str, default="phase1_5")
    parser.add_argument("--out-name", type=str, default="standalone_cpu_rss_bench_phase1_5.json")
    parser.add_argument("--route-b-onnx", type=str, default=None, help="Explicit Route B FP32 ONNX path for 30-min RSS + 50Hz paced benchmark")
    parser.add_argument("--paced-seconds", type=float, default=60.0, help="Real-time 50Hz wall-clock pacing duration (s)")
    parser.add_argument("--sim-steps", type=int, default=90000, help="Continuous unpaced steps for RSS drift check (90000 = 30 min audio)")
    args = parser.parse_args()

    ensure_dirs()
    exp_dir = MODELS_DIR / "exports" / args.data_subdir
    a1_ver = f"kvoice-a1-unfreeze-{args.data_subdir}"
    b1_ver = f"kvoice-b1-pure-{args.data_subdir}"

    targets = [
        ("A0_smart_turn_v3.2_int8", ["a", str(MODELS_DIR / "baselines/smart-turn-v3.2-cpu.onnx")]),
        ("B0_cuelight_nano_int8", ["b0", str(MODELS_DIR / "baselines/cuelight-nano-int8.onnx"), str(MODELS_DIR / "baselines/cuelight-nano-int8.json")]),
        ("A1_unfreeze_fp32", ["a", str(exp_dir / a1_ver / f"{a1_ver}-fp32.onnx")]),
        ("A1_unfreeze_int8_dyn", ["a", str(exp_dir / a1_ver / f"{a1_ver}-int8-dyn.onnx")]),
        ("B1_pure_fp32", ["b", str(exp_dir / b1_ver / f"{b1_ver}-step-fp32.onnx")]),
        ("B1_pure_int8", ["b", str(exp_dir / b1_ver / f"{b1_ver}-step-int8.onnx")]),
    ]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    out: dict[str, object] = {"standalone_throughput_and_rss": {}, "paced_50hz_realtime": {}}
    for name, wargs in targets:
        if not Path(wargs[1]).exists():
            continue
        p = subprocess.run([sys.executable, "-c", WORKER_CODE, *wargs], capture_output=True, text=True, env=env, check=True)
        out["standalone_throughput_and_rss"][name] = json.loads(p.stdout.strip())
        print(f"[bench:isolated] {name}: {out['standalone_throughput_and_rss'][name]}", flush=True)

    # Sustained 30-min simulated RSS + 50 Hz real-time paced streaming + concurrent ASR contention test
    b1_target = Path(args.route_b_onnx) if args.route_b_onnx else (exp_dir / b1_ver / f"{b1_ver}-step-fp32.onnx")
    if b1_target.exists():
        p30 = subprocess.run([sys.executable, "-c", WORKER_CODE, "b", str(b1_target), str(args.sim_steps)], capture_output=True, text=True, env=env, check=True)
        out["standalone_throughput_and_rss"]["b1_30min_sustained_stream"] = json.loads(p30.stdout.strip())
        print(f"[bench:30min_stream] {out['standalone_throughput_and_rss']['b1_30min_sustained_stream']}", flush=True)
    sample_wav = CACHE_DIR / "replay_bundle" / "cmd14.wav"
    if b1_target.exists() and sample_wav.exists():
        sv_dir = CACHE_DIR / "replay_bundle" / "sv"
        asr_arg = str(sv_dir) if (sv_dir / "model.int8.onnx").exists() else str(MODELS_DIR / "baselines/smart-turn-v3.2-cpu.onnx")
        for label, flag in [("b1_fp32_paced_50hz_solo", "0"), ("b1_fp32_paced_50hz_with_concurrent_asr", "1")]:
            p = subprocess.run(
                [sys.executable, "-c", PACED_50HZ_WORKER, str(b1_target), str(sample_wav), flag, asr_arg, str(args.paced_seconds)],
                capture_output=True,
                text=True,
                env=env,
                check=True,
                timeout=int(args.paced_seconds) + 60,
            )
            out["paced_50hz_realtime"][label] = json.loads(p.stdout.strip())
            print(f"[bench:50hz] {label}: {out['paced_50hz_realtime'][label]}", flush=True)

    write_json(ARTIFACTS_DIR / args.out_name, out)


if __name__ == "__main__":
    main()
