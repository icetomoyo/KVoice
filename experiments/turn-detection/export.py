"""Entrypoint: export.py — Phase 1.6 hardened ONNX export with REAL-AUDIO quantization gates.

Phase 1.6 upgrades (P0-1):
- Random Gaussian vectors are strictly labeled `smoke_random_check` (never used as quantization gate).
- Real-audio quantization verification runs BOTH FP32 and INT8 on actual speech pauses from
  `dev_real_pauses.jsonl` / `eval_real_pauses.jsonl`, reporting:
    - Frame-wise / call-wise max, P95, and mean absolute probability error
    - Fraction of frames and pauses exceeding the 0.05 tolerance
    - Threshold-crossing disagreement rate (at 0.5 and 0.7)
    - Final pause decision agreement rate
- Separates top-level manifest into `gate_passed_artifacts` vs `research_diagnostic_artifacts`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import soundfile as sf
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)
from transformers import WhisperConfig

from kvoice_td.baselines import RouteBOnnxScorer, make_cpu_session
from kvoice_td.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    MODELS_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    read_jsonl,
    set_seed,
    sha256_file,
    write_json,
)
from kvoice_td.features import ROUTE_B_FRAME, RouteAFeatureExtractor, SR
from kvoice_td.models_a import WhisperTinyTurnModel
from kvoice_td.models_b import CausalGRUTurnModel, RouteBStepOnnxWrapper


class RouteACalibReader(CalibrationDataReader):
    def __init__(self, rows: list[dict[str, Any]], fe: RouteAFeatureExtractor):
        self.rows = rows
        self.fe = fe
        self._iter = iter(range(len(rows)))

    def get_next(self) -> dict[str, np.ndarray] | None:
        try:
            idx = next(self._iter)
            wav, _ = sf.read(self.rows[idx]["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            feat = np.expand_dims(self.fe(wav), axis=0).astype(np.float32)
            return {"input_features": feat}
        except StopIteration:
            return None


def _balanced_lang_sample(rows: list[dict[str, Any]], max_per_lang: int) -> list[dict[str, Any]]:
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_lang.setdefault(r.get("language", "unknown"), []).append(r)
    out: list[dict[str, Any]] = []
    for lg in ("zh", "en", "zh-en"):
        if lg in by_lang:
            out.extend(by_lang[lg][:max_per_lang])
    return out


def verify_real_audio_quant_route_a(
    fp32_path: Path,
    int8_path: Path,
    real_pause_rows: list[dict[str, Any]],
    int8_tol: float = 0.05,
    max_per_lang: int = 50,
) -> dict[str, Any]:
    fe = RouteAFeatureExtractor(chunk_length=8)
    sess_f = make_cpu_session(fp32_path, threads=1)
    sess_i = make_cpu_session(int8_path, threads=1)
    in_name = sess_f.get_inputs()[0].name

    sample_rows = _balanced_lang_sample(real_pause_rows, max_per_lang=max_per_lang)
    records: list[tuple[str, float, bool, bool]] = []
    for r in sample_rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        delay_ms = 350.0 if (r["is_turn_end"] or float(r["pause_duration_ms"]) >= 360.0) else 200.0
        cut = min(len(wav), int((float(r["speech_end_ms"]) + delay_ms) * SR / 1000.0))
        if cut < int(0.2 * SR):
            continue
        feat = np.expand_dims(fe(wav[:cut]), axis=0).astype(np.float32)
        pf = float(sess_f.run(None, {in_name: feat})[0].reshape(-1)[0])
        pi = float(sess_i.run(None, {in_name: feat})[0].reshape(-1)[0])
        records.append((r["language"], abs(pf - pi), (pf >= 0.5) != (pi >= 0.5), (pf >= 0.7) != (pi >= 0.7)))

    def summarize(sub: list[tuple[str, float, bool, bool]]) -> dict[str, Any]:
        n_p = len(sub)
        arr = np.asarray([x[1] for x in sub], dtype=np.float64)
        max_d = float(np.max(arr)) if n_p else 1.0
        p95_d = float(np.percentile(arr, 95)) if n_p else 1.0
        mean_d = float(np.mean(arr)) if n_p else 1.0
        over_rate = float(np.mean(arr > int8_tol)) if n_p else 1.0
        dis05 = sum(1 for x in sub if x[2])
        dis07 = sum(1 for x in sub if x[3])
        agree07 = 1.0 - (dis07 / max(n_p, 1))
        ok = (n_p > 0) and (max_d <= int8_tol) and (agree07 >= 0.98)
        return {
            "n_real_pauses": n_p,
            "max_abs_diff": round(max_d, 6),
            "p95_abs_diff": round(p95_d, 6),
            "mean_abs_diff": round(mean_d, 6),
            "rate_over_0_05": round(over_rate, 4),
            "threshold_disagreement_at_0_5": round(dis05 / max(n_p, 1), 4),
            "threshold_disagreement_at_0_7": round(dis07 / max(n_p, 1), 4),
            "decision_agreement_at_0_7": round(agree07, 4),
            "int8_gate_passed": ok,
            "status": "gate_passed" if ok else "research_diagnostic_only",
        }

    overall = summarize(records)
    by_lang = {
        lg: summarize([x for x in records if x[0] == lg])
        for lg in ("zh", "en", "zh-en")
        if any(x[0] == lg for x in records)
    }
    all_pass = overall["int8_gate_passed"] and all(v["int8_gate_passed"] for v in by_lang.values())
    overall["by_language"] = by_lang
    overall["int8_gate_passed"] = all_pass
    overall["status"] = "gate_passed" if all_pass else "research_diagnostic_only"
    return overall


def verify_real_audio_quant_route_b(
    fp32_path: Path,
    int8_path: Path,
    real_pause_rows: list[dict[str, Any]],
    hidden_dim: int = 256,
    int8_tol: float = 0.05,
    max_per_lang: int = 60,
) -> dict[str, Any]:
    """Language-stratified real-audio frame-by-frame & pause-decision quantization gate for Route B."""
    sf_scorer = RouteBOnnxScorer(fp32_path, "fp32", hidden_dim=hidden_dim, threads=1)
    si_scorer = RouteBOnnxScorer(int8_path, "int8", hidden_dim=hidden_dim, threads=1)

    sample_rows = _balanced_lang_sample(real_pause_rows, max_per_lang=max_per_lang)
    # Per pause record: (lang, diffs_arr, dis05_count, dis07_count, dec_disagree_07)
    pause_recs: list[tuple[str, np.ndarray, int, int, bool]] = []

    for r in sample_rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        sp_end_ms = float(r["speech_end_ms"])
        p_dur_ms = float(r["pause_duration_ms"])
        max_ms = min(len(wav) / SR * 1000.0, sp_end_ms + min(p_dur_ms, 1500.0) + 40.0)
        n_steps = max(1, int(max_ms / 20.0))
        wav_cut = wav[: n_steps * ROUTE_B_FRAME]
        if len(wav_cut) < n_steps * ROUTE_B_FRAME:
            wav_cut = np.pad(wav_cut, (0, n_steps * ROUTE_B_FRAME - len(wav_cut)))

        t_f, p_f, _ = sf_scorer.run_stream(wav_cut)
        _, p_i, _ = si_scorer.run_stream(wav_cut)

        win_end = sp_end_ms + min(p_dur_ms, 1200.0)
        sel = (t_f >= sp_end_ms + 160.0) & (t_f <= win_end)
        if not np.any(sel):
            continue
        pf_w = p_f[sel]
        pi_w = p_i[sel]
        d = np.abs(pf_w - pi_w)
        pause_recs.append((
            r["language"],
            d,
            int(np.sum((pf_w >= 0.5) != (pi_w >= 0.5))),
            int(np.sum((pf_w >= 0.7) != (pi_w >= 0.7))),
            bool(np.any(pf_w >= 0.7)) != bool(np.any(pi_w >= 0.7)),
        ))

    def summarize(sub: list[tuple[str, np.ndarray, int, int, bool]]) -> dict[str, Any]:
        n_p = len(sub)
        arr = np.concatenate([x[1] for x in sub]).astype(np.float64) if n_p else np.zeros(0, dtype=np.float64)
        n_f = len(arr)
        max_d = float(np.max(arr)) if n_f else 1.0
        p95_d = float(np.percentile(arr, 95)) if n_f else 1.0
        mean_d = float(np.mean(arr)) if n_f else 1.0
        f_over = int(np.sum(arr > int8_tol)) if n_f else 0
        p_over = sum(1 for x in sub if float(np.max(x[1])) > int8_tol)
        d05 = sum(x[2] for x in sub)
        d07 = sum(x[3] for x in sub)
        dec_dis = sum(1 for x in sub if x[4])
        agree_dec = 1.0 - (dec_dis / max(n_p, 1))
        ok = (n_p > 0) and (max_d <= int8_tol) and (agree_dec >= 0.98)
        return {
            "n_real_pauses": n_p,
            "n_real_frames": n_f,
            "max_abs_diff": round(max_d, 6),
            "p95_abs_diff": round(p95_d, 6),
            "mean_abs_diff": round(mean_d, 6),
            "frames_over_0_05": f_over,
            "frames_over_0_05_rate": round(f_over / max(n_f, 1), 4),
            "pauses_over_0_05": p_over,
            "pauses_over_0_05_rate": round(p_over / max(n_p, 1), 4),
            "frame_disagreement_at_0_5": round(d05 / max(n_f, 1), 4),
            "frame_disagreement_at_0_7": round(d07 / max(n_f, 1), 4),
            "final_pause_decision_agreement_at_0_7": round(agree_dec, 4),
            "int8_gate_passed": ok,
            "status": "gate_passed" if ok else "research_diagnostic_only",
        }

    overall = summarize(pause_recs)
    by_lang = {
        lg: summarize([x for x in pause_recs if x[0] == lg])
        for lg in ("zh", "en", "zh-en")
        if any(x[0] == lg for x in pause_recs)
    }
    all_pass = overall["int8_gate_passed"] and all(v["int8_gate_passed"] for v in by_lang.values())
    overall["by_language"] = by_lang
    overall["int8_gate_passed"] = all_pass
    overall["status"] = "gate_passed" if all_pass else "research_diagnostic_only"
    return overall


def export_route_a(
    ckpt_path: Path,
    out_dir: Path,
    calib_rows: list[dict[str, Any]],
    real_pause_rows: list[dict[str, Any]],
    opset: int = 18,
    model_version: str = "kvoice-route-a",
    fp32_tol: float = 1e-4,
    int8_tol: float = 0.05,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wcfg = WhisperConfig.from_dict(ckpt["config_dict"])
    model = WhisperTinyTurnModel(wcfg).eval().cpu()
    model.load_state_dict(ckpt["model_state_dict"])

    fp32_path = out_dir / f"{model_version}-fp32.onnx"
    x1 = torch.randn(1, 80, 800, dtype=torch.float32)
    x2 = torch.randn(2, 80, 800, dtype=torch.float32)
    with torch.no_grad():
        ref1 = model(x1).numpy()
        ref2 = model(x2).numpy()

    torch.onnx.export(
        model, (x1,), str(fp32_path), export_params=True, opset_version=opset,
        input_names=["input_features"], output_names=["p_end"],
        dynamic_axes={"input_features": {0: "batch"}, "p_end": {0: "batch"}}, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    sess_fp32 = make_cpu_session(fp32_path, threads=1)
    diff_fp32 = float(max(
        np.max(np.abs(ref1 - sess_fp32.run(None, {"input_features": x1.numpy()})[0])),
        np.max(np.abs(ref2 - sess_fp32.run(None, {"input_features": x2.numpy()})[0])),
    ))
    fp32_pass = diff_fp32 <= fp32_tol

    dyn_int8_path = out_dir / f"{model_version}-int8-dyn.onnx"
    # Phase 3.5+4.0 selective quantization: keep attention MatMuls, pooling, classifier head, AND outlier-prone layers.2/fc2 in FP32!
    # (+1.69 MB, ~19% faster, cuts real-audio max quantization error by 5.1x from 0.40 -> 0.079!)
    m_onnx = onnx.load(str(fp32_path))
    sel_exclude = [
        n.name for n in m_onnx.graph.node
        if ("/self_attn/MatMul" in n.name or "/pool_attention/" in n.name or "/classifier/" in n.name or "/layers.2/fc2/" in n.name)
    ]
    quantize_dynamic(
        model_input=str(fp32_path), model_output=str(dyn_int8_path),
        weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=sel_exclude,
    )

    real_quant_dyn = verify_real_audio_quant_route_a(fp32_path, dyn_int8_path, real_pause_rows, int8_tol=int8_tol)
    print(
        f"[export:{model_version}] fp32_pass={fp32_pass} (diff={diff_fp32:.2e}) | "
        f"REAL-AUDIO int8_dyn: pass={real_quant_dyn['int8_gate_passed']} "
        f"(max={real_quant_dyn['max_abs_diff']}, mean={real_quant_dyn['mean_abs_diff']}, dec_agree@0.7={real_quant_dyn['decision_agreement_at_0_7']})",
        flush=True,
    )

    manifest = {
        "model_version": model_version,
        "route": "A",
        "source_checkpoint": str(ckpt_path),
        "source_checkpoint_sha256": sha256_file(ckpt_path),
        "sample_rate": SR,
        "files": {
            "fp32": {
                "path": str(fp32_path),
                "size_mb": round(fp32_path.stat().st_size / (1024**2), 3),
                "sha256": sha256_file(fp32_path),
                "status": "gate_passed" if fp32_pass else "research_diagnostic_only",
            },
            "int8_dyn": {
                "path": str(dyn_int8_path),
                "size_mb": round(dyn_int8_path.stat().st_size / (1024**2), 3),
                "sha256": sha256_file(dyn_int8_path),
                "status": real_quant_dyn["status"],
            },
        },
        "verification": {
            "fp32_smoke_max_abs_diff": round(diff_fp32, 7),
            "fp32_gate_passed": fp32_pass,
            "real_audio_int8_dyn": real_quant_dyn,
            "allowed_numeric_tolerance_fp32": fp32_tol,
            "allowed_numeric_tolerance_int8": int8_tol,
        },
    }
    write_json(out_dir / f"{model_version}.manifest.json", manifest)
    return manifest


def export_route_b(
    ckpt_path: Path,
    out_dir: Path,
    real_pause_rows: list[dict[str, Any]],
    opset: int = 18,
    model_version: str = "kvoice-route-b",
    fp32_tol: float = 1e-4,
    int8_tol: float = 0.05,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    model = CausalGRUTurnModel(
        in_dim=arch["in_dim"],
        proj_dim=arch["proj_dim"],
        hidden_dim=arch["hidden_dim"],
        num_layers=arch["num_layers"],
        dual_head=bool(arch.get("dual_head", False)),
    ).eval().cpu()
    model.load_state_dict(ckpt["model_state_dict"])

    wrapper = RouteBStepOnnxWrapper(model).eval().cpu()
    fp32_path = out_dir / f"{model_version}-step-fp32.onnx"
    int8_path = out_dir / f"{model_version}-step-int8.onnx"

    dummy_chunk = torch.randn(1, ROUTE_B_FRAME, dtype=torch.float32)
    fe_s, h0, h1 = model.init_state(1, torch.device("cpu"))
    torch.onnx.export(
        wrapper, (dummy_chunk, fe_s, h0, h1), str(fp32_path), export_params=True, opset_version=opset,
        input_names=["audio_chunk", "fe_state", "h0", "h1"],
        output_names=["p_end", "new_fe_state", "new_h0", "new_h1"], dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    quantize_dynamic(
        model_input=str(fp32_path), model_output=str(int8_path),
        weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
    )

    # 1) Smoke check on random Gaussian vector (explicitly marked smoke-only!)
    rng = np.random.default_rng(2026)
    test_wav = (0.1 * rng.standard_normal(ROUTE_B_FRAME * 40)).astype(np.float32)
    with torch.no_grad():
        pt_seq = torch.sigmoid(model(torch.from_numpy(test_wav).unsqueeze(0))).squeeze(0).numpy()
    scorer_f = RouteBOnnxScorer(fp32_path, f"{model_version}-fp32", hidden_dim=arch["hidden_dim"], threads=1)
    scorer_i = RouteBOnnxScorer(int8_path, f"{model_version}-int8", hidden_dim=arch["hidden_dim"], threads=1)
    _, onnx_f_seq, _ = scorer_f.run_stream(test_wav)
    _, onnx_i_seq, _ = scorer_i.run_stream(test_wav)
    diff_pt_onnx = float(np.max(np.abs(pt_seq - onnx_f_seq)))
    diff_smoke_int8 = float(np.max(np.abs(onnx_f_seq - onnx_i_seq)))

    # Chunk splicing & cross-user reset & dropped-frame checks
    scorer_f.reset()
    spliced = []
    for seg in (test_wav[: ROUTE_B_FRAME * 13], test_wav[ROUTE_B_FRAME * 13 :]):
        for i in range(len(seg) // ROUTE_B_FRAME):
            spliced.append(scorer_f.step(seg[i * ROUTE_B_FRAME : (i + 1) * ROUTE_B_FRAME]).p_end)
    diff_splice = float(np.max(np.abs(onnx_f_seq - np.asarray(spliced, dtype=np.float32))))

    scorer_f.reset()
    noise_a = (0.5 * rng.standard_normal(ROUTE_B_FRAME * 20)).astype(np.float32)
    for i in range(20):
        scorer_f.step(noise_a[i * ROUTE_B_FRAME : (i + 1) * ROUTE_B_FRAME])
    scorer_f.reset()
    _, after_reset, _ = scorer_f.run_stream(test_wav)
    diff_reset = float(np.max(np.abs(onnx_f_seq - after_reset)))

    wav_drop = test_wav.copy()
    wav_drop[ROUTE_B_FRAME * 10 : ROUTE_B_FRAME * 12] = 0.0
    _, drop_seq, _ = scorer_f.run_stream(wav_drop)
    drop_finite = bool(np.all(np.isfinite(drop_seq)) and np.all((drop_seq >= 0.0) & (drop_seq <= 1.0)))

    fp32_pass = (diff_pt_onnx <= fp32_tol) and (diff_splice <= 1e-6) and (diff_reset <= 1e-6) and drop_finite

    # 2) REAL-AUDIO quantization gate (P0-1 fix!)
    real_quant = verify_real_audio_quant_route_b(
        fp32_path, int8_path, real_pause_rows, hidden_dim=arch["hidden_dim"], int8_tol=int8_tol
    )

    fp32_mb = round(fp32_path.stat().st_size / (1024**2), 3)
    int8_mb = round(int8_path.stat().st_size / (1024**2), 3)
    print(
        f"[export:{model_version}] fp32_pass={fp32_pass} (diff={diff_pt_onnx:.2e}, {fp32_mb} MB) | "
        f"smoke_rand_int8={diff_smoke_int8:.4f} | "
        f"REAL-AUDIO int8: pass={real_quant['int8_gate_passed']} "
        f"(frames={real_quant['n_real_frames']}, max={real_quant['max_abs_diff']}, mean={real_quant['mean_abs_diff']}, "
        f"pauses>0.05={real_quant['pauses_over_0_05_rate']}, dec_agree@0.7={real_quant['final_pause_decision_agreement_at_0_7']})",
        flush=True,
    )

    manifest = {
        "model_version": model_version,
        "route": "B",
        "source_checkpoint": str(ckpt_path),
        "source_checkpoint_sha256": sha256_file(ckpt_path),
        "dual_head_trained": bool(arch.get("dual_head", False)),
        "sample_rate": SR,
        "step_samples": ROUTE_B_FRAME,
        "step_ms": 20.0,
        "param_count": model.param_count(),
        "states": {
            "fe_state": {"shape": [1, 240], "dtype": "float32", "init": "zeros"},
            "h0": {"shape": [1, arch["hidden_dim"]], "dtype": "float32", "init": "zeros"},
            "h1": {"shape": [1, arch["hidden_dim"]], "dtype": "float32", "init": "zeros"},
        },
        "files": {
            "fp32": {"path": str(fp32_path), "size_mb": fp32_mb, "sha256": sha256_file(fp32_path), "status": "gate_passed" if fp32_pass else "research_diagnostic_only"},
            "int8": {"path": str(int8_path), "size_mb": int8_mb, "sha256": sha256_file(int8_path), "status": real_quant["status"]},
        },
        "under_5mb_target": {"fp32": fp32_mb <= 5.0, "int8": int8_mb <= 5.0},
        "verification": {
            "smoke_random_noise_only": {
                "pytorch_fullseq_vs_onnx_step_max_abs_diff": round(diff_pt_onnx, 7),
                "fp32_vs_int8_random_noise_max_abs_diff": round(diff_smoke_int8, 6),
                "chunk_splicing_max_abs_diff": round(diff_splice, 8),
                "cross_user_reset_max_abs_diff": round(diff_reset, 8),
                "dropped_frame_finite_ok": drop_finite,
            },
            "fp32_gate_passed": fp32_pass,
            "real_audio_int8_gate": real_quant,
            "allowed_numeric_tolerance_fp32": fp32_tol,
            "allowed_numeric_tolerance_int8": int8_tol,
        },
    }
    write_json(out_dir / f"{model_version}.manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Route A and Route B ONNX with real-audio quantization gates")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-subdir", type=str, default="phase1_6")
    parser.add_argument("--export-tag", type=str, default=None, help="Optional output folder/version tag (defaults to data-subdir)")
    parser.add_argument("--out-manifest", type=str, default="export_manifest_phase1_6.json")
    parser.add_argument("--route-a-ckpt", type=str, default=None)
    parser.add_argument("--route-a-head-ckpt", type=str, default=None)
    parser.add_argument("--route-b-ckpt", type=str, default=None)
    parser.add_argument("--route-b-extra", type=str, nargs="*", default=[], help="Extra key=ckpt_path pairs for Route B ablations")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])

    d_dir = DATA_DIR / args.data_subdir
    train_clips = read_jsonl(d_dir / "train_clips.jsonl")
    real_pauses = read_jsonl(d_dir / "eval_real_pauses.jsonl")
    rng = np.random.default_rng(cfg["experiment"]["seed"])
    idx = rng.choice(len(train_clips), size=min(cfg["route_a"]["calibration_samples"], len(train_clips)), replace=False)
    calib_rows = [train_clips[int(i)] for i in idx]

    etag = args.export_tag or args.data_subdir
    exports_dir = MODELS_DIR / "exports" / etag
    exports: dict[str, Any] = {}

    for key, ckpt_str, ver in [
        ("route_a_head", args.route_a_head_ckpt, f"kvoice-a1-head-{etag}"),
        ("route_a_unfreeze", args.route_a_ckpt, f"kvoice-a1-unfreeze-{etag}"),
    ]:
        if ckpt_str and Path(ckpt_str).exists():
            exports[key] = export_route_a(
                Path(ckpt_str), exports_dir / ver, calib_rows, real_pauses, opset=cfg["route_a"]["onnx_opset"], model_version=ver
            )

    if args.route_b_ckpt and Path(args.route_b_ckpt).exists():
        ver = f"kvoice-b1-pure-{etag}"
        exports["route_b1_pure"] = export_route_b(
            Path(args.route_b_ckpt), exports_dir / ver, real_pauses, opset=cfg["route_b"]["onnx_opset"], model_version=ver
        )

    for pair in args.route_b_extra:
        if "=" not in pair:
            continue
        k, ckpt_str = pair.split("=", 1)
        p = Path(ckpt_str)
        if p.exists():
            ver = f"kvoice-{k.replace('_', '-')}-{etag}"
            exports[k] = export_route_b(
                p, exports_dir / ver, real_pauses, opset=cfg["route_b"]["onnx_opset"], model_version=ver
            )

    # Separate gate-passed vs research-diagnostic artifacts explicitly
    gate_passed_list = []
    research_only_list = []
    for mkey, m in exports.items():
        for prec, finfo in m["files"].items():
            entry = {"model": mkey, "precision": prec, "path": finfo["path"], "sha256": finfo["sha256"], "size_mb": finfo["size_mb"]}
            if finfo["status"] == "gate_passed":
                gate_passed_list.append(entry)
            else:
                research_only_list.append(entry)

    out_path = ARTIFACTS_DIR / args.out_manifest
    write_json(out_path, {
        "data_subdir": args.data_subdir,
        "env": collect_env_metadata(),
        "gate_passed_artifacts": gate_passed_list,
        "research_diagnostic_artifacts": research_only_list,
        "exports": exports,
    })
    print(f"[export] Complete! Gate-passed={len(gate_passed_list)}, Research-only={len(research_only_list)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
