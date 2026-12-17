"""Entrypoint: train_b.py — Route B (ultra-small strictly causal streaming GRU, ~0.65M params).

Phase 1.5 hardened fixes:
1. Strict truncation-safe frame supervision (`build_pause_supervision_tensors`):
   - NEVER clamps out-of-window pauses onto `n_steps - 1`!
   - Any pause starting at or beyond `n_steps` is skipped (`skipped_out_of_window` counted & logged).
   - Any pause truncated across the window boundary is excluded from end-loss unless its full pause
     supervision window fits inside `[0, n_steps - 1]`.
   - Speech frames and unknown frames ALWAYS receive `mask = 0`.
2. Strict teacher admission gate for B2 distillation (Spec Section 4.3):
   - Distillation is ONLY enabled on language groups explicitly certified in `--teacher-gate-json`
     as beating A0 on dev AND passing counterfactual shortcut ablations.
   - Without a passing gate report, B2 refuses to distill rather than propagating teacher shortcuts.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from kvoice_td.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    RUNS_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    read_json,
    read_jsonl,
    set_seed,
    write_json,
)
from kvoice_td.features import CausalLogMelFrontend, ROUTE_B_FRAME, RouteAFeatureExtractor, SR
from kvoice_td.metrics import binary_diagnostics
from kvoice_td.models_a import WhisperTinyTurnModel, fit_temperature
from kvoice_td.models_b import CausalGRUTurnModel, compute_route_b_loss

STEP_MS = ROUTE_B_FRAME / SR * 1000.0  # 20.0 ms


def ms_to_consumed_frame(t_ms: float) -> int:
    """Align timestamp to causal frame index: frame `i` consumes audio through `(i + 1) * 20 ms`."""
    return math.ceil(t_ms / STEP_MS) - 1


def build_pause_supervision_tensors(
    pauses: list[dict[str, Any]],
    n_steps: int,
    teacher_soft_map: dict[str, dict[int, float]] | None = None,
    allowed_teacher_langs: set[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]], dict[str, int]]:
    """Build strictly truncation-safe, frame-aligned per-frame supervision tensors for a single session.

    Invariants enforced:
    - Frame `i` covers `[i*20ms, (i+1)*20ms]` (`audioThroughMs = (i + 1) * 20 ms`).
    - Pauses whose supervision window starts outside `[0, n_steps - 1]` or extends past `n_steps - 1`
      are SKIPPED (never clamped onto the final frame).
    - Every supervised pause has total `pause_weights` summing to 1.0 across its valid frames.
    """
    labels = torch.zeros(n_steps, dtype=torch.float32)
    mask = torch.zeros(n_steps, dtype=torch.float32)
    pweights = torch.zeros(n_steps, dtype=torch.float32)
    t_probs = torch.zeros(n_steps, dtype=torch.float32)
    t_mask = torch.zeros(n_steps, dtype=torch.float32)
    eval_points: list[dict[str, Any]] = []
    stats = {"supervised_pauses": 0, "skipped_out_of_window": 0, "skipped_too_short": 0}
    soft_map = teacher_soft_map or {}

    for p in pauses:
        # First frame whose audioThroughMs >= pause_start_ms + 160ms
        raw_st_f = ms_to_consumed_frame(float(p["pause_start_ms"]) + 160.0)
        # Last frame whose audioThroughMs <= min(pause_end_ms - 20ms, pause_start_ms + 1000ms)
        end_ms_cap = min(float(p["pause_end_ms"]) - 20.0, float(p["pause_start_ms"]) + 1000.0)
        raw_en_f = int(math.floor(end_ms_cap / STEP_MS)) - 1

        if raw_st_f < 0 or raw_st_f >= n_steps:
            stats["skipped_out_of_window"] += 1
            continue
        if raw_en_f < raw_st_f:
            stats["skipped_too_short"] += 1
            continue
        if raw_en_f >= n_steps:
            stats["skipped_out_of_window"] += 1
            continue

        span = raw_en_f - raw_st_f + 1
        lbl = 1.0 if p["is_turn_end"] else 0.0
        labels[raw_st_f : raw_en_f + 1] = lbl
        mask[raw_st_f : raw_en_f + 1] = 1.0
        pweights[raw_st_f : raw_en_f + 1] = 1.0 / float(span)
        stats["supervised_pauses"] += 1

        sid = p["sample_id"]
        lang_ok = (allowed_teacher_langs is None) or (p["language"] in allowed_teacher_langs)
        if lang_ok and sid in soft_map:
            for delay_ms, prob in soft_map[sid].items():
                f_idx = ms_to_consumed_frame(float(p["pause_start_ms"]) + delay_ms)
                if raw_st_f <= f_idx <= raw_en_f:
                    t_probs[f_idx] = float(prob)
                    t_mask[f_idx] = 1.0

        rep_f = min(raw_en_f, max(raw_st_f, ms_to_consumed_frame(float(p["pause_start_ms"]) + 240.0)))
        eval_points.append({
            "frame": rep_f,
            "is_turn_end": bool(p["is_turn_end"]),
            "language": p["language"],
            "turn_id": p.get("turn_id", sid),
        })

    return labels, mask, pweights, t_probs, t_mask, eval_points, stats


class RouteBSessionDataset(Dataset):
    """Continuous-session dataset with strictly causal features and truncation-safe pause masks."""

    def __init__(
        self,
        sessions: list[dict[str, Any]],
        frontend: CausalLogMelFrontend,
        max_steps: int = 1200,  # 24 seconds
        teacher_soft_map: dict[str, dict[int, float]] | None = None,
        allowed_teacher_langs: set[str] | None = None,
    ):
        self.sessions = sessions
        self.max_steps = max_steps
        self._items: list[dict[str, Any]] = []
        self.supervision_stats = {"supervised_pauses": 0, "skipped_out_of_window": 0, "skipped_too_short": 0}

        frontend.eval()
        with torch.no_grad():
            for s in sessions:
                wav, _ = sf.read(s["audio_path"], dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
                n_steps = min(len(wav) // ROUTE_B_FRAME, max_steps)
                if n_steps < 10:
                    continue
                wav_trim = wav[: n_steps * ROUTE_B_FRAME]
                feats = frontend(torch.from_numpy(wav_trim).unsqueeze(0)).squeeze(0)

                labels, mask, pweights, t_probs, t_mask, eval_points, st = build_pause_supervision_tensors(
                    s["pauses"], n_steps, teacher_soft_map, allowed_teacher_langs
                )
                for k, v in st.items():
                    self.supervision_stats[k] += v

                if float(mask.sum().item()) > 0.0:
                    self._items.append({
                        "stream_id": s["stream_id"],
                        "feats": feats,
                        "labels": labels,
                        "mask": mask,
                        "pweights": pweights,
                        "t_probs": t_probs,
                        "t_mask": t_mask,
                        "length": n_steps,
                        "eval_points": eval_points,
                    })

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def collate_sessions(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_t = max(b["length"] for b in batch)
    bsz = len(batch)
    feat_dim = batch[0]["feats"].shape[-1]

    feats = torch.zeros(bsz, max_t, feat_dim, dtype=torch.float32)
    labels = torch.zeros(bsz, max_t, dtype=torch.float32)
    mask = torch.zeros(bsz, max_t, dtype=torch.float32)
    pweights = torch.zeros(bsz, max_t, dtype=torch.float32)
    t_probs = torch.zeros(bsz, max_t, dtype=torch.float32)
    t_mask = torch.zeros(bsz, max_t, dtype=torch.float32)
    eval_points = []

    for i, b in enumerate(batch):
        t = b["length"]
        feats[i, :t] = b["feats"]
        labels[i, :t] = b["labels"]
        mask[i, :t] = b["mask"]
        pweights[i, :t] = b["pweights"]
        t_probs[i, :t] = b["t_probs"]
        t_mask[i, :t] = b["t_mask"]
        eval_points.append(b["eval_points"])

    return {
        "feats": feats,
        "labels": labels,
        "mask": mask,
        "pweights": pweights,
        "t_probs": t_probs,
        "t_mask": t_mask,
        "eval_points": eval_points,
    }


def compute_train_feature_stats(train_ds: RouteBSessionDataset) -> tuple[torch.Tensor, torch.Tensor]:
    s1 = torch.zeros(80, dtype=torch.float64)
    s2 = torch.zeros(80, dtype=torch.float64)
    n = 0
    for item in train_ds._items:
        f = item["feats"].double()
        s1 += f.sum(dim=0)
        s2 += (f * f).sum(dim=0)
        n += f.shape[0]
    mean = s1 / max(n, 1)
    var = (s2 / max(n, 1) - mean * mean).clamp(min=1e-6)
    return mean.float(), torch.sqrt(var).float()


def verify_streaming_equivalence(model: CausalGRUTurnModel) -> dict[str, Any]:
    model_cpu = model.eval().cpu()
    rng = torch.Generator().manual_seed(123)
    wav = torch.randn(1, ROUTE_B_FRAME * 25, generator=rng)
    with torch.no_grad():
        seq_probs = torch.sigmoid(model_cpu(wav)).squeeze(0).numpy()
        fe_s, h0, h1 = model_cpu.init_state(1, torch.device("cpu"))
        step_probs = []
        for i in range(25):
            chunk = wav[:, i * ROUTE_B_FRAME : (i + 1) * ROUTE_B_FRAME]
            p, fe_s, h0, h1 = model_cpu.step(chunk, fe_s, h0, h1)
            step_probs.append(float(p.item()))
    step_arr = np.asarray(step_probs, dtype=np.float32)
    max_diff = float(np.max(np.abs(seq_probs - step_arr)))
    return {
        "steps_tested": 25,
        "max_abs_diff_seq_vs_step": round(max_diff, 8),
        "equivalence_ok": max_diff < 1e-4,
    }


@torch.no_grad()
def evaluate_sessions(
    model: CausalGRUTurnModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    model.eval()
    rep_logits, rep_labels, rep_langs = [], [], []
    for batch in loader:
        feats = batch["feats"].to(device)
        logits, _ = model.forward_features(feats)
        logits_cpu = logits.cpu()
        for i, pts in enumerate(batch["eval_points"]):
            for pt in pts:
                rep_logits.append(float(logits_cpu[i, pt["frame"]].item()))
                rep_labels.append(1.0 if pt["is_turn_end"] else 0.0)
                rep_langs.append(pt["language"])

    lt = torch.tensor(rep_logits, dtype=torch.float32)
    yt = torch.tensor(rep_labels, dtype=torch.float32)
    probs = torch.sigmoid(lt).numpy()
    y_np = yt.numpy()
    metrics: dict[str, Any] = {"overall": binary_diagnostics(probs, y_np, threshold=0.5)}
    for lg in sorted(set(rep_langs)):
        m = np.array([x == lg for x in rep_langs])
        if np.any(m):
            metrics[lg] = binary_diagnostics(probs[m], y_np[m], threshold=0.5)
    return lt, yt, metrics


def check_teacher_admission(gate_json_path: Path | None) -> tuple[bool, set[str], str]:
    """Enforce Spec Section 4.3: teacher allowed ONLY for language groups beating A0 AND passing shortcut checks."""
    if gate_json_path is None or not gate_json_path.exists():
        return False, set(), "No certified teacher_gate JSON provided; B2 distillation blocked by spec gate."
    gate = read_json(gate_json_path)
    if not gate.get("shortcut_ablation_passed", False):
        return False, set(), "Teacher failed counterfactual shortcut ablation check; B2 distillation blocked."
    eligible = set(gate.get("eligible_languages", []))
    if not eligible:
        return False, set(), "Teacher did not beat A0 on any language group on dev; B2 distillation blocked."
    return True, eligible, f"Teacher certified for languages: {sorted(eligible)}"


@torch.no_grad()
def precompute_causal_teacher_targets(
    teacher_ckpt_path: Path,
    sessions: list[dict[str, Any]],
    device: torch.device,
    allowed_langs: set[str],
    probe_delays_ms: list[int] = [200, 350, 550],
) -> dict[str, dict[int, float]]:
    from transformers import WhisperConfig

    ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    cfg_w = WhisperConfig.from_dict(ckpt["config_dict"])
    teacher = WhisperTinyTurnModel(cfg_w).to(device)
    teacher.load_state_dict(ckpt["model_state_dict"])
    teacher.eval()
    fe = RouteAFeatureExtractor(chunk_length=8)

    soft_map: dict[str, dict[int, float]] = {}
    for s in sessions:
        wav, _ = sf.read(s["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        for p in s["pauses"]:
            if p["language"] not in allowed_langs:
                continue
            sid = p["sample_id"]
            soft_map[sid] = {}
            for d_ms in probe_delays_ms:
                t_ms = p["pause_start_ms"] + d_ms
                if t_ms > p["pause_end_ms"] - 20.0:
                    continue
                end_sample = min(len(wav), int(t_ms * SR / 1000.0))
                if end_sample < int(0.2 * SR):
                    continue
                prefix = wav[:end_sample]
                feat = torch.from_numpy(fe(prefix)).unsqueeze(0).to(device)
                soft_map[sid][d_ms] = float(teacher(feat).item())
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return soft_map


def run_route_b_training(
    model: CausalGRUTurnModel,
    train_ds: RouteBSessionDataset,
    dev_ds: RouteBSessionDataset,
    device: torch.device,
    cfg_b: dict[str, Any],
    save_path: Path,
    run_tag: str,
    use_distill: bool = False,
) -> dict[str, Any]:
    micro_bs = min(16, cfg_b["effective_batch_size"])
    grad_accum = max(1, cfg_b["effective_batch_size"] // micro_bs)
    train_loader = DataLoader(train_ds, batch_size=micro_bs, shuffle=True, collate_fn=collate_sessions)
    dev_loader = DataLoader(dev_ds, batch_size=micro_bs, shuffle=False, collate_fn=collate_sessions)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg_b["lr"], weight_decay=cfg_b["weight_decay"])
    epochs = cfg_b["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * max(1, len(train_loader) // grad_accum)), eta_min=1e-5)

    best_score = -1.0
    best_epoch = -1
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_b = 0

        for step, batch in enumerate(train_loader, start=1):
            feats = batch["feats"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            pweights = batch["pweights"].to(device)
            t_probs = batch["t_probs"].to(device) if use_distill else None
            t_mask = batch["t_mask"].to(device) if use_distill else None

            logits, _ = model.forward_features(feats)
            loss = compute_route_b_loss(
                logits,
                labels,
                mask,
                pweights,
                false_cut_weight=1.5,
                teacher_probs=t_probs,
                teacher_mask=t_mask,
                alpha_hard=cfg_b["distill_alpha_hard"],
                alpha_soft=cfg_b["distill_alpha_soft"],
            ) / grad_accum
            loss.backward()
            run_loss += float(loss.item()) * grad_accum
            n_b += 1

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_b["grad_clip"])
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        _, _, dev_metrics = evaluate_sessions(model, dev_loader, device)
        elapsed_s = time.perf_counter() - t0
        ov = dev_metrics["overall"]
        auc = ov.get("roc_auc") or ov.get("f1") or 0.0
        fp = ov.get("fp_rate_barge_in") or 0.0
        score = float(auc) - 0.15 * float(fp)

        rec = {
            "epoch": ep,
            "train_loss": round(run_loss / max(n_b, 1), 4),
            "elapsed_s": round(elapsed_s, 2),
            "selection_score": round(score, 4),
            "dev_metrics": dev_metrics,
        }
        history.append(rec)
        print(
            f"[train_b:{run_tag}] ep={ep}/{epochs} loss={rec['train_loss']:.4f} "
            f"dev_auc={ov.get('roc_auc')} dev_fp={ov.get('fp_rate_barge_in')} "
            f"zh_auc={dev_metrics.get('zh', {}).get('roc_auc')} "
            f"en_auc={dev_metrics.get('en', {}).get('roc_auc')} "
            f"zh-en_auc={dev_metrics.get('zh-en', {}).get('roc_auc')} ({elapsed_s:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = ep
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "tag": run_tag,
                    "epoch": ep,
                    "selection_score": score,
                    "arch": {
                        "in_dim": model.in_dim,
                        "proj_dim": model.proj_dim,
                        "hidden_dim": model.hidden_dim,
                        "num_layers": model.num_layers,
                    },
                    "model_state_dict": model.state_dict(),
                    "dev_metrics": dev_metrics,
                },
                save_path,
            )

    ckpt = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.temperature.fill_(1.0)
    dev_logits, dev_labels, _ = evaluate_sessions(model, dev_loader, device)
    temp = fit_temperature(dev_logits, dev_labels)
    model.temperature.fill_(temp)
    _, _, cal_metrics = evaluate_sessions(model, dev_loader, device)

    ckpt["temperature"] = temp
    ckpt["model_state_dict"] = model.state_dict()
    ckpt["dev_metrics_calibrated"] = cal_metrics
    torch.save(ckpt, save_path)

    return {
        "tag": run_tag,
        "best_epoch": best_epoch,
        "best_score": round(best_score, 4),
        "calibrated_temperature": round(temp, 4),
        "checkpoint_path": str(save_path),
        "dev_metrics_calibrated": cal_metrics,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route B (ultra-small causal streaming GRU)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-subdir", type=str, default="phase1_5")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", type=str, default="route_b_phase1_5")
    parser.add_argument("--teacher-ckpt", type=str, default=None)
    parser.add_argument("--teacher-gate-json", type=str, default=None, help="Required certified gate JSON to enable B2")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)

    cfg_b = dict(cfg["route_b"])
    if args.epochs is not None:
        cfg_b["epochs"] = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_b] Device={device}, data={args.data_subdir}", flush=True)

    d_dir = DATA_DIR / args.data_subdir
    sess_train = read_jsonl(d_dir / "sessions_train.jsonl")
    sess_dev = read_jsonl(d_dir / "sessions_dev.jsonl")
    print(f"[train_b] Loaded sessions_train={len(sess_train)}, sessions_dev={len(sess_dev)}", flush=True)

    fe = CausalLogMelFrontend()
    train_ds = RouteBSessionDataset(sess_train, fe)
    dev_ds = RouteBSessionDataset(sess_dev, fe)
    print(f"[train_b] Train supervision stats: {train_ds.supervision_stats}", flush=True)
    print(f"[train_b] Dev supervision stats: {dev_ds.supervision_stats}", flush=True)

    mean, std = compute_train_feature_stats(train_ds)

    model_b1 = CausalGRUTurnModel(
        in_dim=cfg_b["n_mels"] * cfg_b["stack_frames"],
        proj_dim=cfg_b["proj_dim"],
        hidden_dim=cfg_b["hidden_dim"],
        num_layers=cfg_b["num_layers"],
    )
    model_b1.set_feature_stats(mean, std)
    param_count = model_b1.param_count()
    eq_check = verify_streaming_equivalence(model_b1)
    print(f"[train_b] Route B params: {param_count:,} ({param_count/1e6:.3f}M) | streaming parity: {eq_check}", flush=True)

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Small-batch overfit sanity check
    smoke_model = CausalGRUTurnModel(
        in_dim=cfg_b["n_mels"] * cfg_b["stack_frames"],
        proj_dim=cfg_b["proj_dim"],
        hidden_dim=cfg_b["hidden_dim"],
        num_layers=cfg_b["num_layers"],
    ).to(device)
    smoke_model.set_feature_stats(mean.to(device), std.to(device))
    sub_b = collate_sessions([train_ds[i] for i in range(min(8, len(train_ds)))])
    s_opt = torch.optim.AdamW(smoke_model.parameters(), lr=3e-3)
    s_losses = []
    for _ in range(40):
        s_opt.zero_grad(set_to_none=True)
        lg, _ = smoke_model.forward_features(sub_b["feats"].to(device))
        ls = compute_route_b_loss(lg, sub_b["labels"].to(device), sub_b["mask"].to(device), sub_b["pweights"].to(device), 1.0)
        ls.backward()
        s_opt.step()
        s_losses.append(float(ls.item()))
    smoke_res = {
        "n_sessions": min(8, len(train_ds)),
        "initial_loss": round(s_losses[0], 4),
        "final_loss": round(s_losses[-1], 4),
        "overfit_ok": s_losses[-1] < s_losses[0] * 0.5,
    }
    print(f"[train_b] Smoke overfit check: {smoke_res}", flush=True)
    del smoke_model

    model_b1.to(device)
    b1_res = run_route_b_training(
        model=model_b1,
        train_ds=train_ds,
        dev_ds=dev_ds,
        device=device,
        cfg_b=cfg_b,
        save_path=run_dir / "b1_pure_best.pt",
        run_tag="b1_pure",
        use_distill=False,
    )

    b2_res: dict[str, Any] | None = None
    gate_ok, allowed_langs, gate_msg = check_teacher_admission(Path(args.teacher_gate_json) if args.teacher_gate_json else None)
    print(f"[train_b] B2 teacher gate: ok={gate_ok} | {gate_msg}", flush=True)

    if args.teacher_ckpt and gate_ok:
        t_path = Path(args.teacher_ckpt)
        if t_path.exists():
            print(f"[train_b] Precomputing offline strictly-causal teacher soft targets ({sorted(allowed_langs)}) ...", flush=True)
            soft_map = precompute_causal_teacher_targets(t_path, sess_train, device, allowed_langs)
            train_ds_distill = RouteBSessionDataset(sess_train, fe, teacher_soft_map=soft_map, allowed_teacher_langs=allowed_langs)
            set_seed(seed)
            model_b2 = CausalGRUTurnModel(
                in_dim=cfg_b["n_mels"] * cfg_b["stack_frames"],
                proj_dim=cfg_b["proj_dim"],
                hidden_dim=cfg_b["hidden_dim"],
                num_layers=cfg_b["num_layers"],
            ).to(device)
            model_b2.set_feature_stats(mean.to(device), std.to(device))
            b2_res = run_route_b_training(
                model=model_b2,
                train_ds=train_ds_distill,
                dev_ds=dev_ds,
                device=device,
                cfg_b=cfg_b,
                save_path=run_dir / "b2_distill_best.pt",
                run_tag="b2_distill",
                use_distill=True,
            )

    summary = {
        "run_name": args.run_name,
        "data_subdir": args.data_subdir,
        "env": collect_env_metadata(),
        "seed": seed,
        "param_count": param_count,
        "streaming_equivalence": eq_check,
        "smoke_check": smoke_res,
        "train_supervision_stats": train_ds.supervision_stats,
        "dev_supervision_stats": dev_ds.supervision_stats,
        "b1_pure": b1_res,
        "b2_teacher_gate": {"passed": gate_ok, "allowed_languages": sorted(allowed_langs), "reason": gate_msg},
        "b2_distill": b2_res,
    }
    write_json(ARTIFACTS_DIR / f"{args.run_name}_report.json", summary)
    print(f"[train_b] Finished! Report written to {ARTIFACTS_DIR / f'{args.run_name}_report.json'}", flush=True)


if __name__ == "__main__":
    main()
