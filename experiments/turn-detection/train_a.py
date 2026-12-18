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


def _generate_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 16:
        return rng.standard_normal(n).astype(np.float32)
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink * pink)))
    return (pink / max(rms, 1e-8)).astype(np.float32)


def _replace_clip_tail_symmetrically(
    wav: np.ndarray,
    rng: np.random.Generator,
    mode: str = "gaussian",
    probe_matched: bool = True,
) -> np.ndarray:
    """Phase 2.3 probe-matched symmetric tail augmentation for BOTH `turn_end=True` and `False` clips!

    1. Replaces the trailing 200-350ms tail with equal-RMS white Gaussian, 1/f pink noise, or digital zero.
    2. When `probe_matched=True`, ALSO appends a label-independent variable extension (0..550ms -> total tail 200..850ms)
       using the SAME noise mode & tail RMS, matching actual inference probe delays (`350 / 550 / 800ms`) with ZERO
       silence-duration shortcut between positive and negative classes!
    """
    out = wav.copy()
    rep_ms = float(rng.uniform(200.0, 350.0))
    rep_n = min(len(out) // 3, int(round(rep_ms * SR / 1000.0)))
    if rep_n < 320:
        return out
    s0 = len(out) - rep_n
    tail_ref = wav[s0:]
    tail_rms = float(np.sqrt(np.mean(tail_ref * tail_ref))) if len(tail_ref) else 1e-4
    # Cap extension RMS to realistic quiet pause floor so we never append loud speech-level bursts
    ext_rms = min(max(tail_rms, 1e-5), 0.025)

    ext_n = int(round(float(rng.uniform(0.0, 550.0)) * SR / 1000.0)) if probe_matched else 0
    if mode == "zero":
        out[s0:] = 0.0
        ext = np.zeros(ext_n, dtype=np.float32)
    elif mode == "pink":
        pink_rep = _generate_pink_noise(rep_n, rng)
        for pos in range(0, rep_n, 320):
            end = min(pos + 320, rep_n)
            blk = wav[s0 + pos : s0 + end]
            rms = float(np.sqrt(np.mean(blk * blk))) if len(blk) else 0.0
            out[s0 + pos : s0 + end] = pink_rep[pos:end] * max(rms, 1e-6)
        ext = _generate_pink_noise(ext_n, rng) * ext_rms if ext_n > 0 else np.zeros(0, dtype=np.float32)
    else:
        for pos in range(s0, len(out), 320):
            end = min(pos + 320, len(out))
            blk = wav[pos:end]
            rms = float(np.sqrt(np.mean(blk * blk))) if len(blk) else 0.0
            out[pos:end] = rng.normal(0.0, max(rms, 1e-6), size=len(blk)).astype(np.float32)
        ext = rng.normal(0.0, ext_rms, size=ext_n).astype(np.float32) if ext_n > 0 else np.zeros(0, dtype=np.float32)

    if len(ext) > 0:
        out = np.concatenate([out, ext])
    return np.clip(out, -1.0, 1.0)


def build_real_pause_matched_rows(
    real_pause_rows: list[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Phase 3.0 zero-duration-shortcut real-pause prefix builder for Route A!

    Instead of artificially extending clips with synthetic noise, cuts REAL `200-750ms` pause prefixes
    directly from continuous stream WAVs in `train_real_pauses.jsonl`:
    1. For every `mid_turn` negative pause, samples a real feasible cut delay `d_neg` from `[200, 350, 550, 750]` ms
       (plus jitter, strictly <= `pause_duration_ms - 30ms`).
    2. Records the EXACT empirical distribution of `d_neg` per source, and draws EVERY `turn_end` positive
       cut delay `d_pos` from that EXACT SAME empirical distribution!
    Result: `pos` and `neg` see identical trailing pause lengths across `200-750ms` (0 duration shortcut!)
    using 100% genuine microphone breath/room-tone audio!
    """
    rng = np.random.default_rng(seed + 3030)
    probe_grid = (200.0, 350.0, 550.0, 750.0)
    neg_delays_by_src: dict[str, list[float]] = {}
    neg_all_delays: list[float] = []
    out: list[dict[str, Any]] = []

    # Pass 1: negative mid-turn pauses
    for r in real_pause_rows:
        if r["is_turn_end"]:
            continue
        p_dur = float(r["pause_duration_ms"])
        feas = [p for p in probe_grid if p <= p_dur - 30.0]
        if not feas:
            cut_ms = max(160.0, p_dur - 30.0)
        else:
            # Slightly prefer longer feasible probes so 550/750ms are well-represented!
            w = np.asarray([1.0 + 0.5 * i for i in range(len(feas))], dtype=np.float64)
            w /= w.sum()
            base = float(rng.choice(feas, p=w))
            cut_ms = min(p_dur - 25.0, max(180.0, base + float(rng.uniform(-25.0, 25.0))))
        src = str(r.get("source", "unk"))
        neg_delays_by_src.setdefault(src, []).append(cut_ms)
        neg_all_delays.append(cut_ms)
        sp_end = float(r["speech_end_ms"])
        out.append({
            **r,
            "stream_cut_end_ms": sp_end + cut_ms,
            "matched_cut_delay_ms": round(cut_ms, 1),
        })

    # Pass 2: positive turn-end pauses sampled from EXACT empirical negative distribution!
    if not neg_all_delays:
        neg_all_delays = [250.0, 350.0, 550.0]
    for r in real_pause_rows:
        if not r["is_turn_end"]:
            continue
        src = str(r.get("source", "unk"))
        pool = neg_delays_by_src.get(src) or neg_all_delays
        cut_ms = float(pool[int(rng.integers(0, len(pool)))])
        p_dur = float(r["pause_duration_ms"])
        cut_ms = min(cut_ms, max(200.0, p_dur - 25.0))
        sp_end = float(r["speech_end_ms"])
        out.append({
            **r,
            "stream_cut_end_ms": sp_end + cut_ms,
            "matched_cut_delay_ms": round(cut_ms, 1),
        })
    return out


class RouteAClipDataset(Dataset):
    """Caches 80x800 Whisper features in RAM for fast multi-epoch RTX 5080 training.

    Phase 2.2 upgrades:
    1. Symmetric tail noise augmentation (`sym_tail_noise_aug=True`): caches both clean AND symmetrically
       Gaussian/zero-tail augmented feature views for EVERY real clip (both `turn_end=True` and `False`),
       so adding pure-silence negative clips NEVER creates an asymmetric Gaussian-noise negative bias!
    2. Optional per-(source, language) capped class balancing (`source_balance_weights=True`, max 4.0x)
       to neutralize AISHELL-4's 21:1 negative prior skew.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        fe: RouteAFeatureExtractor,
        n_pure_silence: int = 0,
        sym_tail_noise_aug: bool = False,
        probe_matched_tail_ext: bool = True,
        aug_prob: float = 0.60,
        source_balance_weights: bool = False,
        spec_aug: bool = False,
        is_train: bool = False,
        seed: int = 42,
    ):
        self.rows = list(rows)
        self.fe = fe
        self._cache: dict[int, np.ndarray] = {}
        self._cache_aug: dict[int, np.ndarray] = {}
        self._cache_zero: dict[int, np.ndarray] = {}
        self.n_pure_silence = n_pure_silence
        self.sym_tail_noise_aug = sym_tail_noise_aug and is_train
        self.probe_matched_tail_ext = probe_matched_tail_ext
        self.aug_prob = float(np.clip(aug_prob, 0.0, 1.0))
        self.spec_aug = spec_aug and is_train
        self.is_train = is_train
        self._rng = np.random.default_rng(seed + 1337)

        # Compute optional capped per-(source, language) class balancing weights
        self.sample_weights: list[float] = [1.0] * len(self.rows)
        if source_balance_weights and is_train and self.rows:
            from collections import Counter
            bucket_counts = Counter((r.get("source", "unk"), r.get("language", "unk"), bool(r["is_turn_end"])) for r in self.rows)
            for i, r in enumerate(self.rows):
                src = r.get("source", "unk")
                lg = r.get("language", "unk")
                y = bool(r["is_turn_end"])
                n_same = bucket_counts[(src, lg, y)]
                n_other = bucket_counts[(src, lg, not y)]
                if n_same > 0 and n_other > 0:
                    # Gentle sqrt-balanced weight capped in [0.5, 4.0] so tiny buckets don't explode gradients
                    ratio = float(np.sqrt((n_same + n_other) / (2.0 * n_same)))
                    self.sample_weights[i] = float(np.clip(ratio, 0.5, 4.0))

        # Collect a few real low-energy silent tails from real training clips for realistic pure-silence negatives
        real_rt_segs: list[np.ndarray] = []
        if n_pure_silence > 0:
            rng_s = np.random.default_rng(seed + 777)
            for r in self.rows[:400]:
                p_a = r.get("audio_path")
                if p_a and r.get("source") in ("CAiRE/ASCEND", "AISHELL/AISHELL-4", "edinburghcstr/ami"):
                    try:
                        w_r, _ = sf.read(p_a, dtype="float32")
                        if w_r.ndim > 1:
                            w_r = w_r.mean(axis=-1)
                        tail = w_r[-int(0.25 * SR) :]
                        if len(tail) >= int(0.2 * SR) and 1e-5 < float(np.sqrt(np.mean(tail * tail))) < 0.015:
                            real_rt_segs.append(tail.copy())
                    except Exception:
                        pass
                if len(real_rt_segs) >= 60:
                    break

            base_idx = len(self.rows)
            for k in range(n_pure_silence):
                dur_s = float(rng_s.uniform(0.8, 4.0))
                n_s = int(dur_s * SR)
                mode = k % 3
                if mode == 0:
                    w = np.zeros(n_s, dtype=np.float32)
                elif mode == 1 and real_rt_segs:
                    # Tiled real room-tone from actual microphones
                    seg = real_rt_segs[int(rng_s.integers(0, len(real_rt_segs)))]
                    reps = (n_s // len(seg)) + 2
                    w = np.tile(seg, reps)[:n_s].astype(np.float32)
                else:
                    rms = float(10.0 ** rng_s.uniform(-4.5, -2.5))
                    w = np.clip(rng_s.normal(0.0, rms, size=n_s), -1.0, 1.0).astype(np.float32)
                self._cache[base_idx + k] = self.fe(w)
                self.rows.append({
                    "sample_id": f"route_a_pure_sil_{k}",
                    "audio_path": "",
                    "is_turn_end": False,
                    "language": ("zh", "en", "zh-en")[k % 3],
                    "source": "synthetic_pure_silence",
                    "synthetic": True,
                })
                self.sample_weights.append(1.0)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx not in self._cache:
            r = self.rows[idx]
            wav, sr = sf.read(r["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            # If this row is a continuous-stream real-pause prefix, cut causal 8s window ending at `stream_cut_end_ms`!
            if "stream_cut_end_ms" in r and r["stream_cut_end_ms"] is not None:
                en_s = min(len(wav), int(round(float(r["stream_cut_end_ms"]) * SR / 1000.0)))
                st_s = max(0, en_s - int(8.0 * SR))
                wav = wav[st_s:en_s]
            self._cache[idx] = self.fe(wav)
            if self.sym_tail_noise_aug:
                # 3-view dynamic caching (clean + Gaussian/pink + zero)
                noise_mode = "gaussian" if (idx % 3 != 0) else "pink"
                self._cache_aug[idx] = self.fe(
                    _replace_clip_tail_symmetrically(wav, self._rng, mode=noise_mode, probe_matched=self.probe_matched_tail_ext)
                )
                self._cache_zero[idx] = self.fe(
                    _replace_clip_tail_symmetrically(wav, self._rng, mode="zero", probe_matched=self.probe_matched_tail_ext)
                )
        r = self.rows[idx]
        if self.sym_tail_noise_aug and idx in self._cache_aug:
            u = float(self._rng.random())
            if u < (1.0 - self.aug_prob):
                feat = self._cache[idx]
            elif u < (1.0 - self.aug_prob / 3.0):
                feat = self._cache_aug[idx]
            else:
                feat = self._cache_zero[idx]
        else:
            feat = self._cache[idx]
        if self.spec_aug and r.get("source") != "synthetic_pure_silence" and float(self._rng.random()) < 0.35:
            feat = feat.copy()
            # Gentle SpecAugment: 1 freq mask (<=8 bins) + 1 time mask (<=35 frames, strictly outside final 120 frames!)
            f_w = int(self._rng.integers(2, 9))
            f0 = int(self._rng.integers(0, max(1, feat.shape[0] - f_w)))
            fill_v = float(np.mean(feat))
            feat[f0 : f0 + f_w, :] = fill_v
            t_w = int(self._rng.integers(8, 36))
            t_max = max(1, feat.shape[1] - 120 - t_w)
            t0 = int(self._rng.integers(0, t_max))
            feat[:, t0 : t0 + t_w] = fill_v
        return {
            "input_features": torch.from_numpy(feat),
            "label": torch.tensor(1.0 if r["is_turn_end"] else 0.0, dtype=torch.float32),
            "sample_weight": torch.tensor(self.sample_weights[idx], dtype=torch.float32),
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
            sw = batch["sample_weight"].to(device, non_blocking=True) if "sample_weight" in batch else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model.forward_logits(x)
                loss = compute_route_a_loss(logits, y, false_cut_weight=false_cut_weight, sample_weights=sw) / grad_accum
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
    parser.add_argument("--mix-pure-silence", type=int, default=0, help="Number of pure-silence/room-noise negative clips (is_turn_end=False)")
    parser.add_argument("--sym-tail-noise-aug", action="store_true", help="Symmetric Gaussian+zero tail augmentation on BOTH pos & neg clips")
    parser.add_argument("--no-synthetic-tail-ext", action="store_true", help="Replace existing tail ONLY (no 0-550ms synthetic tail extension)")
    parser.add_argument("--aug-prob", type=float, default=0.60, help="Probability of sampling noise-augmented view per epoch (e.g. 0.30 for light aug)")
    parser.add_argument("--real-pause-matched-prefixes", action="store_true", help="Replace real-corpus short clips with duration-matched 200-750ms real stream prefixes")
    parser.add_argument("--assistant-mix", action="store_true", help="KBot 1-on-1 assistant-first balanced mix (~77% dialogue/close-talk, ~23% meeting-room stress, ~1:1.1 pos/neg)")
    parser.add_argument("--false-cut-weight", type=float, default=None, help="Override false-cut BCE weight (default from config; e.g. 1.2 for assistant mix)")
    parser.add_argument("--source-balance-weights", action="store_true", help="Cap-balanced per-(source,lang) class weighting")
    parser.add_argument("--full-unfreeze", action="store_true", help="Stage 2 unfreezes ALL 4 Whisper-Tiny encoder blocks with layer-wise differential LR")
    parser.add_argument("--spec-aug", action="store_true", help="Apply gentle SpecAugment (preserving trailing 1.2s pause window) during training")
    parser.add_argument("--run-name", type=str, default="route_a_phase2_2")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"[train_a] Device={device}, bf16={use_bf16}, mix_pure_silence={args.mix_pure_silence}, "
        f"sym_tail_aug={args.sym_tail_noise_aug}, src_balance={args.source_balance_weights}"
    )

    p1_dir = DATA_DIR / args.data_subdir
    train_rows = read_jsonl(p1_dir / "train_clips.jsonl")
    dev_rows = read_jsonl(p1_dir / "dev_clips.jsonl")
    if args.real_pause_matched_prefixes:
        # Replace conversational clips (ASCEND/AISHELL-4/AMI) with real 200-750ms duration-matched stream prefixes
        # while retaining smart-turn-train clips!
        st_only = [r for r in train_rows if r.get("source") == "pipecat-ai/smart-turn-data-v3.2-train"]
        rp_rows = read_jsonl(p1_dir / "train_real_pauses.jsonl")
        matched_rp = build_real_pause_matched_rows(rp_rows, seed=seed)
        pos_d = [r["matched_cut_delay_ms"] for r in matched_rp if r["is_turn_end"]]
        neg_d = [r["matched_cut_delay_ms"] for r in matched_rp if not r["is_turn_end"]]
        print(
            f"[train_a] Real-pause matched prefixes: st_clips={len(st_only)}, matched_real={len(matched_rp)} "
            f"(pos_delay_mean={np.mean(pos_d):.1f}ms vs neg_delay_mean={np.mean(neg_d):.1f}ms)",
            flush=True,
        )
        train_rows = st_only + matched_rp

    if args.assistant_mix:
        # KBot 1-on-1 Voice Assistant-First Distribution:
        # - 100% smart-turn human-AI dialogue (1:1 balanced zh/en)
        # - Close-talk bilingual ASCEND balanced (~1:1.15)
        # - Meeting-room stress (AISHELL-4 + AMI) capped as anti-barge-in supplement (~23% of total, ~1:1.3)
        # Prevents conference-room 3.5:1 negative skew from suppressing clean short voice commands!
        rng_mix = np.random.default_rng(seed + 4040)
        has_ascend = any(r.get("source") == "CAiRE/ASCEND" for r in train_rows)
        if has_ascend:
            caps = {
                ("pipecat-ai/smart-turn-data-v3.2-train", True): 99999,
                ("pipecat-ai/smart-turn-data-v3.2-train", False): 99999,
                ("CAiRE/ASCEND", True): 2200,
                ("CAiRE/ASCEND", False): 2500,
                ("AISHELL/AISHELL-4", True): 600,
                ("AISHELL/AISHELL-4", False): 750,
                ("edinburghcstr/ami", True): 700,
                ("edinburghcstr/ami", False): 850,
            }
        else:
            # Zero-SA Commercial Clean Balanced Assistant-First Distribution:
            # Keep every real corpus ~1:1.35 balanced (strong anti-barge-in hard negatives + full positive recall!)
            n_a4_pos = sum(1 for r in train_rows if r.get("source") == "AISHELL/AISHELL-4" and r["is_turn_end"])
            n_ami_pos = sum(1 for r in train_rows if r.get("source") == "edinburghcstr/ami" and r["is_turn_end"])
            caps = {
                ("pipecat-ai/smart-turn-data-v3.2-train", True): 99999,
                ("pipecat-ai/smart-turn-data-v3.2-train", False): 99999,
                ("AISHELL/AISHELL-4", True): 2600,
                ("AISHELL/AISHELL-4", False): int(round(max(n_a4_pos, 800) * 1.40)),
                ("edinburghcstr/ami", True): 2600,
                ("edinburghcstr/ami", False): int(round(max(n_ami_pos, 800) * 1.40)),
            }
        buckets: dict[tuple[str, bool], list[dict[str, Any]]] = {}
        for r in train_rows:
            k = (str(r.get("source", "unk")), bool(r["is_turn_end"]))
            buckets.setdefault(k, []).append(r)
        mixed: list[dict[str, Any]] = []
        mix_summary = {}
        for (src, lbl), items in sorted(buckets.items()):
            cap = caps.get((src, lbl), 1000)
            if len(items) > cap:
                idx_p = rng_mix.choice(len(items), size=cap, replace=False)
                chosen = [items[int(i)] for i in sorted(idx_p)]
            else:
                chosen = items
            mixed.extend(chosen)
            mix_summary[f"{src}|{'pos' if lbl else 'neg'}"] = len(chosen)
        n_p = sum(1 for r in mixed if r["is_turn_end"])
        n_n = len(mixed) - n_p
        print(f"[train_a] Assistant-First mix: total={len(mixed)} (pos={n_p}, neg={n_n}, ratio={n_n/max(n_p,1):.2f}:1) | {mix_summary}", flush=True)
        train_rows = mixed
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    print(f"[train_a] Data={args.data_subdir} | train_clips={len(train_rows)} (+{args.mix_pure_silence} pure_sil), dev_clips={len(dev_rows)}", flush=True)

    fe = RouteAFeatureExtractor(chunk_length=cfg["route_a"]["window_seconds"])
    train_ds = RouteAClipDataset(
        train_rows, fe, n_pure_silence=args.mix_pure_silence,
        sym_tail_noise_aug=args.sym_tail_noise_aug,
        probe_matched_tail_ext=not args.no_synthetic_tail_ext,
        aug_prob=args.aug_prob,
        source_balance_weights=args.source_balance_weights,
        spec_aug=args.spec_aug,
        is_train=True, seed=seed,
    )
    dev_ds = RouteAClipDataset(dev_rows, fe, is_train=False)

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
    fcw = args.false_cut_weight if args.false_cut_weight is not None else ra["false_cut_weight"]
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
        false_cut_weight=fcw,
        save_path=run_dir / "a1_head_only_best.pt",
    )

    # Stage 2: Unfreeze last 2 encoder blocks OR all 4 blocks with layer-wise differential LR
    if args.full_unfreeze:
        s2_params = model.set_trainable_stage("full")
        grad_accum_s2 = max(1, s2_cfg["effective_batch_size"] // s2_cfg["micro_batch_size"])
        upper_ids = {id(p) for p in list(model.encoder.layers[-2:].parameters()) + list(model.encoder.layer_norm.parameters())}
        enc_lower = [p for p in model.encoder.parameters() if p.requires_grad and id(p) not in upper_ids]
        enc_upper = [p for p in model.encoder.parameters() if p.requires_grad and id(p) in upper_ids]
        head_trainable = [
            p for p in list(model.pool_attention.parameters()) + list(model.classifier.parameters()) if p.requires_grad
        ]
        s2_param_groups = [
            {"params": enc_lower, "lr": s2_cfg["encoder_lr"] * 0.5, "weight_decay": s2_cfg["weight_decay"]},
            {"params": enc_upper, "lr": s2_cfg["encoder_lr"] * 1.5, "weight_decay": s2_cfg["weight_decay"]},
            {"params": head_trainable, "lr": s2_cfg["head_lr"], "weight_decay": s2_cfg["weight_decay"]},
        ]
    else:
        s2_params = model.set_trainable_stage("partial_unfreeze", unfreeze_last_n_layers=s2_cfg["unfreeze_layers"])
        grad_accum_s2 = max(1, s2_cfg["effective_batch_size"] // s2_cfg["micro_batch_size"])
        enc_trainable = [p for p in model.encoder.parameters() if p.requires_grad]
        head_trainable = [
            p for p in list(model.pool_attention.parameters()) + list(model.classifier.parameters()) if p.requires_grad
        ]
        s2_param_groups = [
            {"params": enc_trainable, "lr": s2_cfg["encoder_lr"], "weight_decay": s2_cfg["weight_decay"]},
            {"params": head_trainable, "lr": s2_cfg["head_lr"], "weight_decay": s2_cfg["weight_decay"]},
        ]
    # Reset temperature to 1.0 before Stage 2 fine-tuning
    model.temperature.fill_(1.0)
    s2_res = train_stage(
        model=model,
        stage_name="full_unfreeze" if args.full_unfreeze else "partial_unfreeze",
        train_loader=train_loader,
        dev_loader=dev_loader,
        device=device,
        use_bf16=use_bf16,
        epochs=s2_epochs,
        param_groups=s2_param_groups,
        grad_accum=grad_accum_s2,
        false_cut_weight=fcw,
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
