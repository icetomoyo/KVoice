"""Entrypoint: train_a.py — Route A (Whisper-Tiny encoder + attention pooling + classifier) training.

Implements `docs/research/turn-detection-training.md` Section 3:
1. Initialize from `openai/whisper-tiny`, record loaded/missing/unexpected keys and encoder weight stats.
2. Small-batch overfit + checkpoint save/resume sanity check (before full training).
3. Stage 1 (head_only): freeze encoder, AdamW lr=1e-3, effective batch 64, 1-2 epochs.
4. Stage 2 (partial_unfreeze): unfreeze last 2 encoder blocks, enc lr=1e-5 / head lr=1e-4, up to 3 epochs, early stop.
5. Dev-set post-hoc temperature calibration & separate reporting for Head-Only vs Partial-Unfreeze.
"""

from __future__ import annotations

import argparse
import dataclasses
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
    read_jsonl,
    set_seed,
    write_json,
)
from kvoice_td.features import RouteAFeatureExtractor, SR
from kvoice_td.metrics import binary_diagnostics, val_or
from kvoice_td.models_a import WhisperTinyTurnModel, compute_route_a_loss, fit_temperature


class RouteAClipDataset(Dataset):
    """Caches 80x800 Whisper features in RAM/disk for fast multi-epoch RTX 5080 training."""

    def __init__(self, rows: list[dict[str, Any]], fe: RouteAFeatureExtractor):
        self.rows = rows
        self.fe = fe
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx not in self._cache:
            r = self.rows[idx]
            wav, sr = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            self._cache[idx] = self.fe(wav)
        r = self.rows[idx]
        return {
            "input_features": torch.from_numpy(self._cache[idx]),
            "label": torch.tensor(1.0 if r["is_turn_end"] else 0.0, dtype=torch.float32),
            "language": r["language"],
            "synthetic": bool(r.get("synthetic", False)),
        }


@torch.no_grad()
def evaluate_loader(
    model: WhisperTinyTurnModel,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, list[str], dict[str, Any]]:
    model.eval()
    all_logits, all_labels, all_langs = [], [], []
    for batch in loader:
        x = batch["input_features"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_logits(x)
        all_logits.append(logits.float().cpu().view(-1))
        all_labels.append(batch["label"].float().cpu().view(-1))
        all_langs.extend(batch["language"])

    logits_t = torch.cat(all_logits)
    labels_t = torch.cat(all_labels)
    probs = torch.sigmoid(logits_t).numpy()
    labels_np = labels_t.numpy()

    metrics: dict[str, Any] = {"overall": binary_diagnostics(probs, labels_np, threshold=0.5)}
    for lg in sorted(set(all_langs)):
        m = np.array([x == lg for x in all_langs])
        if np.any(m):
            metrics[lg] = binary_diagnostics(probs[m], labels_np[m], threshold=0.5)
    return logits_t, labels_t, all_langs, metrics


def run_overfit_and_resume_smoke(
    model: WhisperTinyTurnModel,
    train_ds: RouteAClipDataset,
    device: torch.device,
    use_bf16: bool,
    tmp_ckpt: Path,
) -> dict[str, Any]:
    """Verify Route A can overfit a small batch and save/restore checkpoints cleanly."""
    sub_n = min(16, len(train_ds))
    xs = torch.stack([train_ds[i]["input_features"] for i in range(sub_n)]).to(device)
    ys = torch.stack([train_ds[i]["label"] for i in range(sub_n)]).to(device)

    model.set_trainable_stage("head_only")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    losses = []
    model.train()
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_logits(xs)
            loss = compute_route_a_loss(logits, ys, false_cut_weight=1.0)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    # Save & restore verification
    model.eval()
    with torch.no_grad():
        before = model(xs).cpu().numpy()
    tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, tmp_ckpt)
    ckpt = torch.load(tmp_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    with torch.no_grad():
        after = model(xs).cpu().numpy()
    restore_diff = float(np.max(np.abs(before - after)))
    tmp_ckpt.unlink(missing_ok=True)

    return {
        "n_samples": sub_n,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "overfit_ok": losses[-1] < losses[0] * 0.6,
        "checkpoint_restore_max_diff": round(restore_diff, 8),
        "restore_ok": restore_diff < 1e-6,
    }


def train_stage(
    model: WhisperTinyTurnModel,
    stage_name: str,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    epochs: int,
    param_groups: list[dict[str, Any]],
    grad_accum: int,
    false_cut_weight: float,
    save_path: Path,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(param_groups)
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_score = -1.0
    best_epoch = -1
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader, start=1):
            x = batch["input_features"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model.forward_logits(x)
                loss = compute_route_a_loss(logits, y, false_cut_weight=false_cut_weight) / grad_accum
            loss.backward()
            running_loss += float(loss.item()) * grad_accum
            n_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        dev_logits, dev_labels, _, dev_metrics = evaluate_loader(model, dev_loader, device, use_bf16)
        elapsed_s = time.perf_counter() - t0
        # Early-stop criterion: ROC-AUC penalized slightly by barge-in (FP) rate
        ov = dev_metrics["overall"]
        auc = val_or(ov.get("roc_auc"), val_or(ov.get("f1"), 0.0))
        fp_rate = val_or(ov.get("fp_rate_barge_in"), 0.0)
        score = float(auc) - 0.15 * float(fp_rate)

        ep_rec = {
            "epoch": ep,
            "train_loss": round(running_loss / max(n_batches, 1), 4),
            "elapsed_s": round(elapsed_s, 2),
            "selection_score": round(score, 4),
            "dev_metrics": dev_metrics,
        }
        history.append(ep_rec)
        print(f"[train_a:{stage_name}] ep={ep}/{epochs} loss={ep_rec['train_loss']:.4f} "
              f"dev_auc={ov.get('roc_auc')} dev_fp={ov.get('fp_rate_barge_in')} "
              f"zh_auc={dev_metrics.get('zh', {}).get('roc_auc')} "
              f"zh-en_auc={dev_metrics.get('zh-en', {}).get('roc_auc')} ({elapsed_s:.1f}s)")

        if score > best_score:
            best_score = score
            best_epoch = ep
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": stage_name,
                    "epoch": ep,
                    "selection_score": score,
                    "config_dict": model.config.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "dev_metrics": dev_metrics,
                },
                save_path,
            )

    # Reload best checkpoint and fit temperature calibration on dev set
    best_ckpt = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.temperature.fill_(1.0)
    dev_logits, dev_labels, _, _ = evaluate_loader(model, dev_loader, device, use_bf16)
    temp = fit_temperature(dev_logits, dev_labels)
    model.temperature.fill_(temp)
    _, _, _, cal_metrics = evaluate_loader(model, dev_loader, device, use_bf16)

    best_ckpt["temperature"] = temp
    best_ckpt["model_state_dict"] = model.state_dict()
    best_ckpt["dev_metrics_calibrated"] = cal_metrics
    torch.save(best_ckpt, save_path)

    return {
        "stage": stage_name,
        "best_epoch": best_epoch,
        "best_score": round(best_score, 4),
        "calibrated_temperature": round(temp, 4),
        "checkpoint_path": str(save_path),
        "dev_metrics_calibrated": cal_metrics,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route A (Whisper-Tiny bilingual turn detector)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-subdir", type=str, default="phase1_5")
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--run-name", type=str, default="route_a_phase1_5")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[train_a] Device={device}, bf16={use_bf16}")

    p1_dir = DATA_DIR / args.data_subdir
    train_rows = read_jsonl(p1_dir / "train_clips.jsonl")
    dev_rows = read_jsonl(p1_dir / "dev_clips.jsonl")
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    print(f"[train_a] Data={args.data_subdir} | train_clips={len(train_rows)}, dev_clips={len(dev_rows)}", flush=True)

    fe = RouteAFeatureExtractor(chunk_length=cfg["route_a"]["window_seconds"])
    train_ds = RouteAClipDataset(train_rows, fe)
    dev_ds = RouteAClipDataset(dev_rows, fe)

    ra = cfg["route_a"]
    s1_cfg = ra["stage1_head"]
    s2_cfg = ra["stage2_unfreeze_last2"]
    s1_epochs = args.stage1_epochs if args.stage1_epochs is not None else s1_cfg["epochs"]
    s2_epochs = args.stage2_epochs if args.stage2_epochs is not None else s2_cfg["epochs"]

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Smoke overfit & restore test on fresh init
    print("[train_a] Running small-batch overfit + checkpoint restore smoke check...")
    smoke_model, load_diag = WhisperTinyTurnModel.from_whisper_pretrained(ra["base_model"])
    smoke_model.to(device)
    print(f"[train_a] Load diagnostics: {dataclasses.asdict(load_diag)}")
    smoke_res = run_overfit_and_resume_smoke(smoke_model, train_ds, device, use_bf16, run_dir / "_smoke.pt")
    print(f"[train_a] Smoke check: {smoke_res}")
    del smoke_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Fresh init for real Stage 1 -> Stage 2 training
    set_seed(seed)
    model, load_diag = WhisperTinyTurnModel.from_whisper_pretrained(ra["base_model"])
    model.to(device)

    train_loader = DataLoader(train_ds, batch_size=s1_cfg["micro_batch_size"], shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    dev_loader = DataLoader(dev_ds, batch_size=s1_cfg["micro_batch_size"], shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    # Stage 1: Frozen encoder, train attention pool + classifier head
    s1_params = model.set_trainable_stage("head_only")
    grad_accum_s1 = max(1, s1_cfg["effective_batch_size"] // s1_cfg["micro_batch_size"])
    head_params = [p for p in model.parameters() if p.requires_grad]
    s1_res = train_stage(
        model=model,
        stage_name="head_only",
        train_loader=train_loader,
        dev_loader=dev_loader,
        device=device,
        use_bf16=use_bf16,
        epochs=s1_epochs,
        param_groups=[{"params": head_params, "lr": s1_cfg["lr"], "weight_decay": s1_cfg["weight_decay"]}],
        grad_accum=grad_accum_s1,
        false_cut_weight=ra["false_cut_weight"],
        save_path=run_dir / "a1_head_only_best.pt",
    )

    # Stage 2: Unfreeze last 2 encoder blocks + differential LR
    s2_params = model.set_trainable_stage("partial_unfreeze", unfreeze_last_n_layers=s2_cfg["unfreeze_layers"])
    grad_accum_s2 = max(1, s2_cfg["effective_batch_size"] // s2_cfg["micro_batch_size"])
    enc_trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    head_trainable = [
        p for p in list(model.pool_attention.parameters()) + list(model.classifier.parameters()) if p.requires_grad
    ]
    # Reset temperature to 1.0 before Stage 2 fine-tuning
    model.temperature.fill_(1.0)
    s2_res = train_stage(
        model=model,
        stage_name="partial_unfreeze",
        train_loader=train_loader,
        dev_loader=dev_loader,
        device=device,
        use_bf16=use_bf16,
        epochs=s2_epochs,
        param_groups=[
            {"params": enc_trainable, "lr": s2_cfg["encoder_lr"], "weight_decay": s2_cfg["weight_decay"]},
            {"params": head_trainable, "lr": s2_cfg["head_lr"], "weight_decay": s2_cfg["weight_decay"]},
        ],
        grad_accum=grad_accum_s2,
        false_cut_weight=ra["false_cut_weight"],
        save_path=run_dir / "a1_partial_unfreeze_best.pt",
    )

    summary = {
        "run_name": args.run_name,
        "env": collect_env_metadata(),
        "seed": seed,
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "load_diagnostics": dataclasses.asdict(load_diag),
        "smoke_check": smoke_res,
        "stage1_param_counts": s1_params,
        "stage1_head_only": s1_res,
        "stage2_param_counts": s2_params,
        "stage2_partial_unfreeze": s2_res,
    }
    write_json(ARTIFACTS_DIR / f"{args.run_name}_report.json", summary)
    print(f"[train_a] Finished! Report written to {ARTIFACTS_DIR / f'{args.run_name}_report.json'}")


if __name__ == "__main__":
    main()
