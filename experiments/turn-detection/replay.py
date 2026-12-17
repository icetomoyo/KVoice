"""Entrypoint: replay.py — Reproducible causal baseline replay & preprocessing parity verification.

Reproduces baselines on `KBot-rhythm-replay.zip` (synthetic regression set):
1. KBot lightweight endpoint detector (`createChineseEndpointDetector`, read-only Node call)
2. Silero VAD standalone (550 ms / 320 ms via sherpa-onnx)
3. Smart Turn v3.2 CPU INT8 (A0) — with upstream preprocessing parity check
4. CueLight Nano English original (B0) — strictly causal 20 ms streaming ONNX

Also runs unified-timeline causal comparison (same VAD, same timeline, no future lookahead)
and logs exact hardware, commits, and SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from kvoice_td.baselines import (
    CueLightNanoOnnxScorer,
    SileroVadDetector,
    SmartTurnOnnxScorer,
    run_kbot_light_detector,
)
from kvoice_td.common import (
    ARTIFACTS_DIR,
    CACHE_DIR,
    MODELS_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    set_seed,
    sha256_file,
    write_json,
)
from kvoice_td.features import ROUTE_B_FRAME, SR


def ensure_replay_bundle(cfg: dict[str, Any]) -> Path:
    zip_path = Path(cfg["experiment"]["replay_bundle_zip"])
    expected_sha = cfg["experiment"]["replay_bundle_sha256"]
    if not zip_path.exists():
        raise FileNotFoundError(f"Replay bundle zip not found: {zip_path}")

    actual_sha = sha256_file(zip_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"Replay zip SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    out_dir = CACHE_DIR / "replay_bundle"
    marker = out_dir / ".extracted_ok"
    if not marker.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        marker.write_text(actual_sha, encoding="utf-8")
    return out_dir


def ensure_baseline_models(cfg: dict[str, Any], bundle_dir: Path) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    base_dir = MODELS_DIR / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Smart Turn v3.2 CPU INT8 (A0) & Silero VAD from bundle models.json
    models_spec = json.loads((bundle_dir / "models.json").read_text(encoding="utf-8"))
    by_file = {m["file"]: m for m in models_spec}

    def fetch_checked(url_repo: str, filename: str, dest: Path, expected_sha: str, revision: str | None = None) -> Path:
        if dest.exists() and sha256_file(dest).lower() == expected_sha.lower():
            return dest
        dl = hf_hub_download(repo_id=url_repo, filename=filename, revision=revision)
        shutil.copy2(dl, dest)
        got = sha256_file(dest)
        if got.lower() != expected_sha.lower():
            raise ValueError(f"SHA-256 mismatch for {dest}: expected {expected_sha}, got {got}")
        return dest

    smart_onnx = fetch_checked(
        cfg["pinned_upstream"]["smart_turn_model_repo"],
        cfg["pinned_upstream"]["smart_turn_cpu_onnx"],
        base_dir / "smart-turn-v3.2-cpu.onnx",
        cfg["pinned_upstream"]["smart_turn_cpu_onnx_sha256"],
        revision=cfg["pinned_upstream"]["smart_turn_model_sha"],
    )
    silero_onnx = fetch_checked(
        "onnx-community/silero-vad",
        "onnx/model.onnx",
        base_dir / "silero-vad.onnx",
        by_file["vad/onnx/model.onnx"]["sha256"],
    )

    # 2. CueLight Nano (B0) from pinned upstream CueLight repo or HF
    cuelight_src = CACHE_DIR / "upstream" / "CueLight" / "docs" / "models"
    cuelight_onnx = base_dir / "cuelight-nano.onnx"
    cuelight_int8 = base_dir / "cuelight-nano-int8.onnx"
    cuelight_json = base_dir / "cuelight-nano.json"
    cuelight_int8_json = base_dir / "cuelight-nano-int8.json"
    for src_name, dst in [
        ("cuelight-nano.onnx", cuelight_onnx),
        ("cuelight-nano-int8.onnx", cuelight_int8),
        ("cuelight-nano.json", cuelight_json),
        ("cuelight-nano-int8.json", cuelight_int8_json),
    ]:
        if not dst.exists():
            src_f = cuelight_src / src_name
            if not src_f.exists():
                raise FileNotFoundError(f"Expected CueLight model at {src_f}")
            shutil.copy2(src_f, dst)

    return {
        "smart_turn_a0": smart_onnx,
        "silero_vad": silero_onnx,
        "cuelight_b0_fp32": cuelight_onnx,
        "cuelight_b0_int8": cuelight_int8,
        "cuelight_b0_json": cuelight_json,
        "cuelight_b0_int8_json": cuelight_int8_json,
    }


def _trim_peak_1pct(wav: np.ndarray) -> np.ndarray:
    """Exact trimming used in KBot-rhythm-replay wavegen.py (peak 1% threshold)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak <= 0.0:
        return x
    idx = np.flatnonzero(np.abs(x) > peak * 0.01)
    if len(idx) == 0:
        return x
    return x[idx[0] : idx[-1] + 1]


def load_bundle_audio(bundle_dir: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[str], list[str]]:
    cmds_txt = (bundle_dir / "commands.txt").read_text(encoding="utf-8").strip().splitlines()
    parts_txt = (bundle_dir / "parts.txt").read_text(encoding="utf-8").strip().splitlines()
    cmds = [_trim_peak_1pct(sf.read(bundle_dir / f"cmd{i}.wav", dtype="float32")[0]) for i in range(len(cmds_txt))]
    parts = [_trim_peak_1pct(sf.read(bundle_dir / f"part{i}.wav", dtype="float32")[0]) for i in range(len(parts_txt))]
    return cmds, parts, cmds_txt, parts_txt


def build_regression_cases(cmds: list[np.ndarray], parts: list[np.ndarray], pcm_dir: Path) -> list[dict[str, Any]]:
    """Reproduce exact scenarios from KBot-rhythm-replay wavegen.py (clean, noise, pair, pause)."""
    pcm_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    cases: list[dict[str, Any]] = []

    def add_noise(x: np.ndarray) -> np.ndarray:
        t = np.arange(len(x), dtype=np.float32) / SR
        hum = 0.014 * np.sin(2.0 * np.pi * 145.0 * t)
        wn = rng.normal(0.0, 0.008, size=len(x)).astype(np.float32)
        return np.clip(x + hum + wn, -1.0, 1.0)

    def save_case(cid: str, group: str, wav: np.ndarray, expected_ends: int, speech_end_ms: float, is_turn_end: bool) -> None:
        pcm_path = pcm_dir / f"{cid}.pcm"
        (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tofile(pcm_path)
        cases.append({
            "id": cid,
            "group": group,
            "pcm_path": str(pcm_path),
            "expected_ends": expected_ends,
            "speech_end_ms": round(speech_end_ms, 1),
            "is_turn_end": is_turn_end,
            "duration_ms": round(len(wav) / SR * 1000.0, 1),
        })

    pre = np.zeros(int(0.4 * SR), dtype=np.float32)
    post = np.zeros(int(1.6 * SR), dtype=np.float32)
    gap800 = np.zeros(int(0.8 * SR), dtype=np.float32)

    for i, c in enumerate(cmds):
        w = np.concatenate([pre, c, post])
        end_ms = (len(pre) + len(c)) / SR * 1000.0
        save_case(f"clean_{i}", "clean", w, 1, end_ms, True)
        save_case(f"noise_{i}", "noise", add_noise(w), 1, end_ms, True)

    # 8 pairs of two independent commands separated by 800 ms (expect 2 turns)
    for i in range(8):
        a, b = cmds[i], cmds[(i + 8) % len(cmds)]
        w = np.concatenate([pre, a, gap800, b, post])
        end_ms = (len(pre) + len(a) + len(gap800) + len(b)) / SR * 1000.0
        save_case(f"pair_{i}", "pair", w, 2, end_ms, True)

    # 8 incomplete-then-continue / correction pairs separated by 800 ms (expect 1 intent; mid-pause is NOT turn end)
    for i in range(8):
        p0, p1 = parts[2 * i], parts[2 * i + 1]
        w = np.concatenate([pre, p0, gap800, p1, post])
        first_end_ms = (len(pre) + len(p0)) / SR * 1000.0
        save_case(f"pause_{i}", "pause", w, 1, first_end_ms, False)

    return cases


def verify_a0_preprocessing_parity(a0: SmartTurnOnnxScorer, cmds: list[np.ndarray], bundle_dir: Path) -> dict[str, Any]:
    """Compare our A0 probabilities at 200ms/500ms against recorded/smartout.json from KBot-rhythm-replay."""
    rec = json.loads((bundle_dir / "recorded" / "smartout.json").read_text(encoding="utf-8"))
    rec_200 = np.array([row[0] for row in rec["200command"]], dtype=np.float64)
    got_200 = []
    lats = []
    for c in cmds:
        padded = np.concatenate([c, np.zeros(int(0.2 * SR), dtype=np.float32)])
        sc = a0.score_prefix(padded)
        got_200.append(sc.p_end)
        lats.append(sc.latency_ms)
    got_200_arr = np.array(got_200, dtype=np.float64)
    max_diff = float(np.max(np.abs(got_200_arr - rec_200)))
    mean_diff = float(np.mean(np.abs(got_200_arr - rec_200)))
    return {
        "n_commands": len(cmds),
        "max_abs_diff_vs_recorded": round(max_diff, 7),
        "mean_abs_diff_vs_recorded": round(mean_diff, 7),
        "parity_ok": max_diff < 1e-4,
        "a0_end_count_at_0_7_gap200ms": int(np.sum(got_200_arr >= 0.7)),
        "a0_cpu_latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "a0_cpu_latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce baselines and causal replay on KBot-rhythm-replay.zip")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])

    bundle_dir = ensure_replay_bundle(cfg)
    model_paths = ensure_baseline_models(cfg, bundle_dir)
    cmds, parts, cmds_txt, parts_txt = load_bundle_audio(bundle_dir)

    pcm_dir = CACHE_DIR / "replay_pcm"
    cases = build_regression_cases(cmds, parts, pcm_dir)

    print(f"[replay] Loaded {len(cmds)} commands, {len(parts)} parts, {len(cases)} synthetic regression cases.")
    print("[replay] Checking A0 (Smart Turn v3.2 CPU) preprocessing parity...")
    a0 = SmartTurnOnnxScorer(model_paths["smart_turn_a0"], threads=args.threads)
    # Warmup
    _ = a0.score_prefix(np.zeros(SR, dtype=np.float32))
    parity = verify_a0_preprocessing_parity(a0, cmds, bundle_dir)
    print(f"[replay] A0 parity vs recorded smartout.json: max_abs_diff={parity['max_abs_diff_vs_recorded']}, "
          f"end>=0.7: {parity['a0_end_count_at_0_7_gap200ms']}/24, "
          f"CPU P50/P95={parity['a0_cpu_latency_p50_ms']}/{parity['a0_cpu_latency_p95_ms']} ms")

    # KBot lightweight detector (read-only Node invocation)
    kbot_wb = Path(cfg["experiment"]["kbot_workbench_dir"])
    kbot_res: dict[str, Any] = {}
    if kbot_wb.exists():
        kbot_events = run_kbot_light_detector(
            [{"id": c["id"], "pcm_path": c["pcm_path"]} for c in cases],
            kbot_wb,
        )
        for grp in ("clean", "noise", "pair", "pause"):
            sub = [c for c in cases if c["group"] == grp]
            ok = 0
            lags = []
            for c in sub:
                ends = [t for typ, t in kbot_events[c["id"]] if typ == "speech_end"]
                if len(ends) == c["expected_ends"]:
                    ok += 1
                    lags.append(ends[-1] - c["speech_end_ms"])
            kbot_res[grp] = {
                "matched": ok,
                "total": len(sub),
                "lag_p50_ms": round(float(np.percentile(lags, 50)), 1) if lags else None,
                "lag_p95_ms": round(float(np.percentile(lags, 95)), 1) if lags else None,
            }
    print(f"[replay] KBot light detector summary: {kbot_res}")

    # Silero VAD standalone (550ms and 320ms)
    silero_res: dict[str, Any] = {}
    for sil_s in (0.55, 0.32):
        det = SileroVadDetector(model_paths["silero_vad"], min_silence_s=sil_s, min_speech_s=0.10)
        key = f"silero_{int(sil_s * 1000)}ms"
        silero_res[key] = {}
        total_wall_ms = 0.0
        for grp in ("clean", "noise", "pair", "pause"):
            sub = [c for c in cases if c["group"] == grp]
            ok = 0
            lags = []
            for c in sub:
                wav = np.fromfile(c["pcm_path"], "<i2").astype(np.float32) / 32768.0
                ends, wms = det.detect_speech_ends_ms(wav)
                total_wall_ms += wms
                if len(ends) == c["expected_ends"]:
                    ok += 1
                    lags.append(ends[-1] - c["speech_end_ms"])
            silero_res[key][grp] = {
                "matched": ok,
                "total": len(sub),
                "lag_p50_ms": round(float(np.percentile(lags, 50)), 1) if lags else None,
                "lag_p95_ms": round(float(np.percentile(lags, 95)), 1) if lags else None,
            }
        silero_res[key]["total_wall_ms"] = round(total_wall_ms, 2)
    print(f"[replay] Silero VAD summary: {silero_res}")

    # A0 & B0 (CueLight Nano FP32 & INT8) probe comparison on identical causal pause points (200/350/550/800 ms)
    b0_fp32 = CueLightNanoOnnxScorer(model_paths["cuelight_b0_fp32"], model_paths["cuelight_b0_json"], "cuelight-nano-fp32", threads=args.threads)
    b0_int8 = CueLightNanoOnnxScorer(model_paths["cuelight_b0_int8"], model_paths["cuelight_b0_int8_json"], "cuelight-nano-int8", threads=args.threads)

    probe_gaps = cfg["route_a"]["pause_eval_points_ms"]
    groups = {
        "complete_commands": (cmds, True),
        "incomplete_prefix": (parts[0:8:2], False),
        "correction_prefix": (parts[8:16:2], False),
    }

    # Natural internal pauses inside cmds[11, 14, 15, 17, 19] (reproducing natural.py)
    natural_prefixes: list[np.ndarray] = []
    for idx in (11, 14, 15, 17, 19):
        x = cmds[idx]
        n_10ms = len(x) // 160
        energy = (x[: n_10ms * 160].reshape(-1, 160) ** 2).mean(axis=1)
        active = np.flatnonzero(energy > 10 ** (-4.6))
        if len(active) >= 2:
            gap_tuple = max((int(b - a - 1), int(a + 1), int(b)) for a, b in zip(active, active[1:]))
            natural_prefixes.append(x[: gap_tuple[1] * 160])
    groups["internal_natural_pause"] = (natural_prefixes, False)

    model_probe_summary: dict[str, Any] = {"A0_smart_turn_v3.2_cpu": {}, "B0_cuelight_nano_fp32": {}, "B0_cuelight_nano_int8": {}}
    b0_step_lats: dict[str, list[float]] = {"fp32": [], "int8": []}

    for gname, (clips, is_end) in groups.items():
        for gap_ms in probe_gaps:
            a0_probs, b0_f_probs, b0_i_probs = [], [], []
            for clip in clips:
                # Strictly causal prefix: clip + trailing silence of exactly gap_ms
                prefix = np.concatenate([clip, np.zeros(int(gap_ms * SR / 1000), dtype=np.float32)])
                # Pad to multiple of 320 for streaming models
                rem = len(prefix) % ROUTE_B_FRAME
                if rem:
                    prefix_s = np.concatenate([prefix, np.zeros(ROUTE_B_FRAME - rem, dtype=np.float32)])
                else:
                    prefix_s = prefix

                a0_probs.append(a0.score_prefix(prefix).p_end)

                _, pf, lf = b0_fp32.run_stream(prefix_s)
                b0_f_probs.append(float(pf[-1]))
                b0_step_lats["fp32"].extend(lf)

                _, pi, li = b0_int8.run_stream(prefix_s)
                b0_i_probs.append(float(pi[-1]))
                b0_step_lats["int8"].extend(li)

            for mkey, arr in [
                ("A0_smart_turn_v3.2_cpu", a0_probs),
                ("B0_cuelight_nano_fp32", b0_f_probs),
                ("B0_cuelight_nano_int8", b0_i_probs),
            ]:
                a = np.asarray(arr, dtype=np.float64)
                model_probe_summary[mkey].setdefault(gname, {})[f"{gap_ms}ms"] = {
                    "is_turn_end": is_end,
                    "n": len(arr),
                    "mean_p_end": round(float(a.mean()), 4),
                    "p_ge_0.5": int(np.sum(a >= 0.5)),
                    "p_ge_0.7": int(np.sum(a >= 0.7)),
                }

    report = {
        "note": "Synthetic Windows Huihui Chinese regression replay ONLY (not real-human acceptance).",
        "env": collect_env_metadata(),
        "replay_bundle_sha256": cfg["experiment"]["replay_bundle_sha256"],
        "model_files": {
            k: {
                "path": str(v),
                "size_mb": round(v.stat().st_size / (1024 * 1024), 3),
                "sha256": sha256_file(v),
            }
            for k, v in model_paths.items()
        },
        "a0_preprocessing_parity": parity,
        "kbot_light_detector": kbot_res,
        "silero_vad": silero_res,
        "causal_probe_comparison": model_probe_summary,
        "b0_streaming_step_latency_ms": {
            "fp32_p50": round(float(np.percentile(b0_step_lats["fp32"], 50)), 4),
            "fp32_p95": round(float(np.percentile(b0_step_lats["fp32"], 95)), 4),
            "int8_p50": round(float(np.percentile(b0_step_lats["int8"], 50)), 4),
            "int8_p95": round(float(np.percentile(b0_step_lats["int8"], 95)), 4),
        },
    }
    out_path = ARTIFACTS_DIR / "baseline_replay_report.json"
    write_json(out_path, report)
    print(f"[replay] Done! Full baseline report written to {out_path}")


if __name__ == "__main__":
    main()
