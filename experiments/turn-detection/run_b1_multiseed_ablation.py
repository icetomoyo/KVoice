"""Phase 2.1-D: Decoupled single-variable Route B ablations across 3 random seeds (42, 43, 44).

Arms (fixed data budget, 8 epochs each on RTX 5080):
- arm0_ctrl     : 160-1000ms, single head, continuous sessions only
- arm1_short    : 160-450ms, single head, continuous sessions only
- arm2_dual     : 160-450ms + dual_head (p_speech)
- arm3_clipmix  : 160-450ms + dual_head + balanced smart-turn short clips (1200) ONLY
- arm4_puresil  : 160-450ms + dual_head + pure-silence negative clips (200) ONLY
- arm5_symnoise : 160-450ms + dual_head + short clips (1200) + pure-silence (200) + symmetric Gaussian/zero-silence pause aug

Evaluates every (arm, seed) on:
1. 315-pair STRICT same-speaker hard set (exact left-pad alignment, overall + zh AUC & pair ranking accuracy)
2. Quick pause-only (zero-speech) false-trigger rate & Gaussian noise delta on real eval pauses
Reports exact `mean +/- std` across all 3 seeds in `artifacts/b1_phase2_1_multiseed_ablation.json`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from evaluate import align_waveform_for_route_b_exact_cutoff, replace_segment_per_chunk_gaussian
from kvoice_td.baselines import SileroFrameVad
from kvoice_td.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    MODELS_DIR,
    RUNS_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    read_jsonl,
    set_seed,
    write_json,
)
from kvoice_td.features import CausalLogMelFrontend, ROUTE_B_FRAME, SR
from kvoice_td.metrics import binary_diagnostics
from kvoice_td.models_b import CausalGRUTurnModel
from train_b import RouteBSessionDataset, compute_train_feature_stats, run_route_b_training


@torch.no_grad()
def score_model_strict_hard_and_cf(
    model: CausalGRUTurnModel,
    strict_hard_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Fast GPU full-sequence causal evaluation of a Route B checkpoint on the 315-pair strict hard set
    (exact left-pad alignment, 100% mathematically equivalent to 20ms streaming step!) + quick Gaussian/zero-speech check."""
    model.eval().to(device)
    scored: list[dict[str, Any]] = []
    for r in strict_hard_rows:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        cut_s = min(len(wav), int(round((float(r["speech_end_ms"]) + float(r["matched_probe_ms"])) * SR / 1000.0)))
        if cut_s < int(0.15 * SR):
            continue
        w_al, _ = align_waveform_for_route_b_exact_cutoff(wav[:cut_s])
        wt = torch.from_numpy(w_al).unsqueeze(0).to(device)
        p = float(torch.sigmoid(model(wt)[0, -1]).item())
        scored.append({
            "prob": p,
            "label": 1 if r["is_turn_end"] else 0,
            "language": r["language"],
            "pair_id": r["matched_pair_id"],
        })

    def _slice_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        pa = np.asarray([x["prob"] for x in sub], dtype=np.float64)
        ya = np.asarray([x["label"] for x in sub], dtype=np.int64)
        d = binary_diagnostics(pa, ya, threshold=0.5)
        by_p: dict[str, dict[int, float]] = {}
        for x in sub:
            by_p.setdefault(x["pair_id"], {})[x["label"]] = x["prob"]
        vp = [(v[1], v[0]) for v in by_p.values() if 0 in v and 1 in v]
        pacc = sum(1.0 if p1 > p0 else (0.5 if p1 == p0 else 0.0) for p1, p0 in vp) / max(len(vp), 1)
        return {"roc_auc": d.get("roc_auc"), "pair_acc": round(pacc, 4), "n_pairs": len(vp)}

    # Quick equal-RMS Gaussian & zero-silence robustness probe on 30 real positive turn_ends (10/lang)
    rng = np.random.default_rng(2026)
    pos_sample: list[dict[str, Any]] = []
    for lg in ("zh", "en", "zh-en"):
        pos_sample.extend([r for r in eval_rows if r["is_turn_end"] and r["language"] == lg][:10])

    orig_hits, gauss_hits, zero_hits, po_hits = 0, 0, 0, 0
    abs_dg: list[float] = []
    thr_probe = 0.70
    for r in pos_sample:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        sp_ms = float(r["speech_end_ms"])
        s0 = max(0, int(sp_ms * SR / 1000.0))
        s1 = min(len(wav), int((sp_ms + min(float(r["pause_duration_ms"]), 1200.0)) * SR / 1000.0))
        if s1 - s0 < ROUTE_B_FRAME:
            continue
        w_base = wav[: (s1 // ROUTE_B_FRAME) * ROUTE_B_FRAME]
        if len(w_base) < ROUTE_B_FRAME * 10:
            continue
        w_g = replace_segment_per_chunk_gaussian(w_base, s0, min(s1, len(w_base)), rng)
        w_z = w_base.copy()
        w_z[s0 : min(s1, len(w_base))] = 0.0
        w_po = np.zeros_like(w_base)
        w_po[s0 : min(s1, len(w_base))] = w_base[s0 : min(s1, len(w_base))]

        f_st = min(len(w_base) // ROUTE_B_FRAME - 1, max(0, int((sp_ms + 200.0) / 20.0) - 1))
        def _max_p(w_arr: np.ndarray) -> float:
            ps = torch.sigmoid(model(torch.from_numpy(w_arr).unsqueeze(0).to(device))[0, f_st:]).cpu().numpy()
            return float(np.max(ps)) if len(ps) else 0.0

        po_val = _max_p(w_base)
        pg_val = _max_p(w_g)
        pz_val = _max_p(w_z)
        pno_val = _max_p(w_po)
        orig_hits += int(po_val >= thr_probe)
        gauss_hits += int(pg_val >= thr_probe)
        zero_hits += int(pz_val >= thr_probe)
        po_hits += int(pno_val >= thr_probe)
        abs_dg.append(abs(pg_val - po_val))

    n_p = max(len(abs_dg), 1)
    return {
        "strict_hard_overall": _slice_stats(scored),
        "strict_hard_by_lang": {lg: _slice_stats([x for x in scored if x["language"] == lg]) for lg in ("zh", "en", "zh-en")},
        "robustness_at_0.7": {
            "n_pos": len(abs_dg),
            "orig_trigger_rate": round(orig_hits / n_p, 4),
            "gauss_trigger_rate": round(gauss_hits / n_p, 4),
            "gauss_trigger_delta": round((gauss_hits - orig_hits) / n_p, 4),
            "zero_trigger_rate": round(zero_hits / n_p, 4),
            "zero_trigger_delta": round((zero_hits - orig_hits) / n_p, 4),
            "pause_only_false_trigger_rate": round(po_hits / n_p, 4),
            "gauss_p95_abs_delta": round(float(np.percentile(abs_dg, 95)), 4) if abs_dg else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run decoupled 3-seed Route B ablations (Phase 2.1-D)")
    parser.add_argument("--data-subdir", type=str, default="phase2_1")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    cfg_b = dict(cfg["route_b"])
    cfg_b["epochs"] = args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d_dir = DATA_DIR / args.data_subdir
    sess_train = read_jsonl(d_dir / "sessions_train.jsonl")
    sess_dev = read_jsonl(d_dir / "sessions_dev.jsonl")
    strict_hard = read_jsonl(d_dir / "eval_hard_strict_same_speaker.jsonl")
    eval_rows = read_jsonl(d_dir / "eval_real_pauses.jsonl")
    all_tr_clips = read_jsonl(d_dir / "train_clips.jsonl")
    st_clips_all = [r for r in all_tr_clips if r.get("source") == "pipecat-ai/smart-turn-data-v3.2-train"]

    vad = SileroFrameVad(MODELS_DIR / "baselines" / "silero-vad.onnx", threads=1)
    fe = CausalLogMelFrontend()
    run_dir = RUNS_DIR / f"route_b_{args.data_subdir}_ablation"
    run_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        ("arm0_ctrl",     {"max_pause_sup_ms": 1000.0, "dual_head": False, "mix_short": 0,    "mix_sil": 0,   "sym_noise": False}),
        ("arm1_short",    {"max_pause_sup_ms": 450.0,  "dual_head": False, "mix_short": 0,    "mix_sil": 0,   "sym_noise": False}),
        ("arm2_dual",     {"max_pause_sup_ms": 450.0,  "dual_head": True,  "mix_short": 0,    "mix_sil": 0,   "sym_noise": False}),
        ("arm3_clipmix",  {"max_pause_sup_ms": 450.0,  "dual_head": True,  "mix_short": 1200, "mix_sil": 0,   "sym_noise": False}),
        ("arm4_puresil",  {"max_pause_sup_ms": 450.0,  "dual_head": True,  "mix_short": 0,    "mix_sil": 200, "sym_noise": False}),
        ("arm5_symnoise", {"max_pause_sup_ms": 450.0,  "dual_head": True,  "mix_short": 1200, "mix_sil": 200, "sym_noise": True}),
    ]

    # Pre-build dev datasets once for 1000ms and 450ms
    dev_ds_map = {
        1000.0: RouteBSessionDataset(sess_dev, fe, max_pause_sup_ms=1000.0),
        450.0: RouteBSessionDataset(sess_dev, fe, max_pause_sup_ms=450.0),
    }

    out_path = ARTIFACTS_DIR / f"b1_{args.data_subdir}_multiseed_ablation.json"
    all_runs: dict[str, list[dict[str, Any]]] = {}
    agg_summary: dict[str, Any] = {}

    for arm_name, a_cfg in arms:
        all_runs[arm_name] = []
        # Build dataset ONCE per arm (using seed 42 for data construction so only training RNG varies across seeds,
        # OR vary seed per run cleanly? Better: build once with fixed seed 42 for identical data across seeds!)
        short_clips = None
        if a_cfg["mix_short"] > 0:
            rng_m = np.random.default_rng(42)
            per_b = max(1, a_cfg["mix_short"] // 4)
            short_clips = []
            for lg in ("zh", "en"):
                for lbl in (False, True):
                    cand = [r for r in st_clips_all if r["language"] == lg and bool(r["is_turn_end"]) == lbl]
                    rng_m.shuffle(cand)
                    short_clips.extend(cand[:per_b])

        print(f"\n=== BUILDING DATASET FOR {arm_name}: {a_cfg} ===", flush=True)
        train_ds = RouteBSessionDataset(
            sess_train, fe,
            max_pause_sup_ms=a_cfg["max_pause_sup_ms"],
            vad=vad if a_cfg["dual_head"] else None,
            short_clip_rows=short_clips,
            n_pure_silence=a_cfg["mix_sil"],
            sym_pause_noise_aug=a_cfg["sym_noise"],
            seed=42,
        )
        mean, std = compute_train_feature_stats(train_ds)
        dev_ds = dev_ds_map[a_cfg["max_pause_sup_ms"]]

        for sd in args.seeds:
            t0 = time.perf_counter()
            set_seed(sd)
            model = CausalGRUTurnModel(
                in_dim=cfg_b["n_mels"] * cfg_b["stack_frames"],
                proj_dim=cfg_b["proj_dim"],
                hidden_dim=cfg_b["hidden_dim"],
                num_layers=cfg_b["num_layers"],
                dual_head=a_cfg["dual_head"],
            ).to(device)
            model.set_feature_stats(mean.to(device), std.to(device))
            ckpt_p = run_dir / f"{arm_name}_seed{sd}_best.pt"
            tr_res = run_route_b_training(
                model=model, train_ds=train_ds, dev_ds=dev_ds, device=device,
                cfg_b=cfg_b, save_path=ckpt_p, run_tag=f"{arm_name}_s{sd}", use_distill=False,
            )
            ev_res = score_model_strict_hard_and_cf(model, strict_hard, eval_rows, device)
            dt = time.perf_counter() - t0
            rec = {
                "arm": arm_name,
                "seed": sd,
                "elapsed_s": round(dt, 1),
                "checkpoint": str(ckpt_p),
                "dev_auc_cal": tr_res["dev_metrics_calibrated"]["overall"].get("roc_auc"),
                **ev_res,
            }
            all_runs[arm_name].append(rec)
            sh = ev_res["strict_hard_overall"]
            sh_zh = ev_res["strict_hard_by_lang"]["zh"]
            rb = ev_res["robustness_at_0.7"]
            print(
                f"  [{arm_name} seed={sd}] ({dt:.1f}s) STRICT_HARD AUC={sh['roc_auc']} (zh={sh_zh['roc_auc']}, pair_acc={sh['pair_acc']}) | "
                f"gauss_d={rb['gauss_trigger_delta']} zero_d={rb['zero_trigger_delta']} pause_only={rb['pause_only_false_trigger_rate']}",
                flush=True,
            )

        def _ms(vals: list[float]) -> dict[str, float]:
            a = np.asarray(vals, dtype=np.float64)
            return {"mean": round(float(np.mean(a)), 4), "std": round(float(np.std(a)), 4)}

        runs_a = all_runs[arm_name]
        agg_summary[arm_name] = {
            "config": a_cfg,
            "n_seeds": len(runs_a),
            "strict_hard_auc": _ms([r["strict_hard_overall"]["roc_auc"] for r in runs_a]),
            "strict_hard_pair_acc": _ms([r["strict_hard_overall"]["pair_acc"] for r in runs_a]),
            "strict_hard_zh_auc": _ms([r["strict_hard_by_lang"]["zh"]["roc_auc"] for r in runs_a]),
            "strict_hard_en_auc": _ms([r["strict_hard_by_lang"]["en"]["roc_auc"] for r in runs_a]),
            "strict_hard_zhen_auc": _ms([r["strict_hard_by_lang"]["zh-en"]["roc_auc"] for r in runs_a]),
            "gauss_trigger_delta": _ms([r["robustness_at_0.7"]["gauss_trigger_delta"] for r in runs_a]),
            "zero_trigger_delta": _ms([r["robustness_at_0.7"]["zero_trigger_delta"] for r in runs_a]),
            "pause_only_false_trigger_rate": _ms([r["robustness_at_0.7"]["pause_only_false_trigger_rate"] for r in runs_a]),
        }
        write_json(out_path, {
            "data_subdir": args.data_subdir,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "env": collect_env_metadata(),
            "summary_mean_std": agg_summary,
            "runs": all_runs,
        })
        print(f"=== SUMMARY {arm_name} (3 seeds): {agg_summary[arm_name]} ===", flush=True)

    print(f"\n[multiseed] ALL 6 DECOUPLED ARMS x {len(args.seeds)} SEEDS COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
