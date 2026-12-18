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

from kvoice_td.baselines import SileroFrameVad
from kvoice_td.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    MODELS_DIR,
    RUNS_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    read_json,
    read_jsonl,
    set_seed,
    sha256_file,
    write_json,
)
from kvoice_td.features import CausalLogMelFrontend, ROUTE_B_FRAME, RouteAFeatureExtractor, SR
from kvoice_td.metrics import binary_diagnostics, val_or
from kvoice_td.models_a import WhisperTinyTurnModel, fit_temperature
from kvoice_td.models_b import CausalGRUTurnModel, compute_route_b_loss
from kvoice_td.timeline import collect_room_tone_frames, sample_room_tone

STEP_MS = ROUTE_B_FRAME / SR * 1000.0  # 20.0 ms


def ms_to_consumed_frame(t_ms: float) -> int:
    """Align timestamp to causal frame index: frame `i` consumes audio through `(i + 1) * 20 ms`."""
    return math.ceil(t_ms / STEP_MS) - 1


def build_pause_supervision_tensors(
    pauses: list[dict[str, Any]],
    n_steps: int,
    teacher_soft_map: dict[str, dict[int, float]] | None = None,
    allowed_teacher_langs: set[str] | None = None,
    max_pause_sup_ms: float = 1000.0,
    source_weight_map: dict[tuple[str, str, bool], float] | None = None,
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
        # Last frame whose audioThroughMs <= min(pause_end_ms - 20ms, pause_start_ms + max_pause_sup_ms)
        end_ms_cap = min(float(p["pause_end_ms"]) - 20.0, float(p["pause_start_ms"]) + float(max_pause_sup_ms))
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
        w_src = 1.0
        if source_weight_map is not None:
            w_src = float(source_weight_map.get((str(p.get("source", "unk")), str(p.get("language", "unk")), bool(p["is_turn_end"])), 1.0))
        labels[raw_st_f : raw_en_f + 1] = lbl
        mask[raw_st_f : raw_en_f + 1] = 1.0
        pweights[raw_st_f : raw_en_f + 1] = w_src / float(span)
        stats["supervised_pauses"] += 1

        sid = p["sample_id"]
        lang_ok = (allowed_teacher_langs is None) or (p["language"] in allowed_teacher_langs)
        if lang_ok and sid in soft_map and soft_map[sid]:
            # Strictly causal step-fill: frame f receives the latest teacher probe with f_probe <= f!
            probe_pts = sorted(
                (ms_to_consumed_frame(float(p["pause_start_ms"]) + float(d_ms)), float(prob))
                for d_ms, prob in soft_map[sid].items()
            )
            for f_cur in range(raw_st_f, raw_en_f + 1):
                chosen_p = None
                for f_pr, prob in probe_pts:
                    if f_pr <= f_cur:
                        chosen_p = prob
                    else:
                        break
                if chosen_p is not None:
                    t_probs[f_cur] = chosen_p
                    t_mask[f_cur] = 1.0

        rep_f = min(raw_en_f, max(raw_st_f, ms_to_consumed_frame(float(p["pause_start_ms"]) + 240.0)))
        eval_points.append({
            "frame": rep_f,
            "is_turn_end": bool(p["is_turn_end"]),
            "language": p["language"],
            "turn_id": p.get("turn_id", sid),
        })

    return labels, mask, pweights, t_probs, t_mask, eval_points, stats


def _compute_speech_frame_labels(wav: np.ndarray, n_steps: int, vad: SileroFrameVad | None) -> tuple[torch.Tensor, torch.Tensor]:
    if vad is None:
        return torch.zeros(n_steps, dtype=torch.float32), torch.zeros(n_steps, dtype=torch.float32)
    t_ms, probs = vad.speech_probs(wav)
    if len(probs) == 0:
        return torch.zeros(n_steps, dtype=torch.float32), torch.ones(n_steps, dtype=torch.float32)
    step_ms = (np.arange(n_steps, dtype=np.float64) + 1.0) * STEP_MS
    idx = np.clip(np.searchsorted(t_ms, step_ms, side="left"), 0, len(probs) - 1)
    sp = (probs[idx] >= 0.45).astype(np.float32)
    return torch.from_numpy(sp), torch.ones(n_steps, dtype=torch.float32)


def _augment_pauses_symmetrically(
    wav: np.ndarray,
    pauses: list[dict[str, Any]],
    rng: np.random.Generator,
    mode: str = "random",
    prob_gauss: float = 0.40,
    prob_zero: float = 0.25,
) -> np.ndarray:
    """Phase 2.2 multi-view symmetric pause noise augmentation applied IDENTICALLY to BOTH `turn_end` tails
    AND `mid_turn` internal pauses! Supports deterministic `gaussian` / `zero` views so EVERY training pause
    is seen under clean room-tone, equal-RMS Gaussian noise, AND pure digital zero silence across epochs!"""
    out = wav.copy()
    for p in pauses:
        if mode == "gaussian":
            chosen = "gaussian"
        elif mode == "zero":
            chosen = "zero"
        else:
            r = rng.random()
            if r < prob_gauss:
                chosen = "gaussian"
            elif r < (prob_gauss + prob_zero):
                chosen = "zero"
            else:
                continue
        s0 = max(0, int(round(float(p["pause_start_ms"]) * SR / 1000.0)))
        s1 = min(len(out), int(round(float(p["pause_end_ms"]) * SR / 1000.0)))
        if s1 - s0 < ROUTE_B_FRAME:
            continue
        if chosen == "gaussian":
            for pos in range(s0, s1, ROUTE_B_FRAME):
                end = min(pos + ROUTE_B_FRAME, s1)
                blk = wav[pos:end]
                rms = float(np.sqrt(np.mean(blk * blk))) if len(blk) else 0.0
                out[pos:end] = rng.normal(0.0, max(rms, 1e-6), size=len(blk)).astype(np.float32)
        else:
            out[s0:s1] = 0.0
    return np.clip(out, -1.0, 1.0)


class RouteBSessionDataset(Dataset):
    """Continuous-session dataset with strictly causal features, truncation-safe pause masks,
    optional Silero frame `p_speech` labels, symmetric pause noise aug, and optional short-clip / pure-silence mixing."""

    def __init__(
        self,
        sessions: list[dict[str, Any]],
        frontend: CausalLogMelFrontend,
        max_steps: int = 1200,  # 24 seconds
        teacher_soft_map: dict[str, dict[int, float]] | None = None,
        allowed_teacher_langs: set[str] | None = None,
        max_pause_sup_ms: float = 1000.0,
        vad: SileroFrameVad | None = None,
        short_clip_rows: list[dict[str, Any]] | None = None,
        n_pure_silence: int = 0,
        sym_pause_noise_aug: bool = False,
        source_balance_weights: bool = False,
        source_weight_cap: float = 4.0,
        seed: int = 42,
    ):
        self.sessions = sessions
        self.max_steps = max_steps
        self._items: list[dict[str, Any]] = []
        self.supervision_stats = {
            "supervised_pauses": 0,
            "skipped_out_of_window": 0,
            "skipped_too_short": 0,
            "mixed_short_clips": 0,
            "mixed_pure_silence": 0,
            "sym_pause_noise_aug_enabled": int(sym_pause_noise_aug),
            "source_balance_weights_enabled": int(source_balance_weights),
        }
        rng = np.random.default_rng(seed)
        rt_pool: list[np.ndarray] = []

        # Optional Phase 2.3 per-(source, language, is_turn_end) capped sqrt-balanced pause weights [0.5, 4.0]
        source_weight_map: dict[tuple[str, str, bool], float] | None = None
        if source_balance_weights and sessions:
            from collections import Counter
            b_counts: Counter[tuple[str, str, bool]] = Counter()
            for s in sessions:
                for p in s.get("pauses", []):
                    b_counts[(str(p.get("source", "unk")), str(p.get("language", "unk")), bool(p["is_turn_end"]))] += 1
            source_weight_map = {}
            for (src, lg, y), n_same in b_counts.items():
                n_other = b_counts[(src, lg, not y)]
                if n_same > 0 and n_other > 0:
                    ratio = float(np.sqrt((n_same + n_other) / (2.0 * n_same)))
                    source_weight_map[(src, lg, y)] = float(np.clip(ratio, 1.0 / max(source_weight_cap, 1.0), source_weight_cap))
                else:
                    source_weight_map[(src, lg, y)] = 1.0
            self.source_weight_map = source_weight_map
        else:
            self.source_weight_map = {}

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
                # Compute VAD labels on original clean waveform before any pause noise aug!
                sp_labels, sp_mask = _compute_speech_frame_labels(wav_trim, n_steps, vad)
                if vad is not None and len(rt_pool) < 400 and (short_clip_rows or n_pure_silence > 0):
                    t_v, p_v = vad.speech_probs(wav_trim)
                    rt_pool.extend(collect_room_tone_frames(wav_trim, p_v)[:10])

                feats_clean = frontend(torch.from_numpy(wav_trim).unsqueeze(0)).squeeze(0)
                feats_gauss = None
                feats_zero = None
                if sym_pause_noise_aug:
                    # Precompute BOTH symmetric equal-RMS Gaussian AND pure digital zero views for EVERY stream!
                    # During training `__getitem__` samples dynamically across clean (40%) / Gaussian (35%) / zero (25%)
                    # every epoch so the GRU becomes strictly invariant to pause noise spectrum!
                    w_g = _augment_pauses_symmetrically(wav_trim, s["pauses"], rng, mode="gaussian")
                    w_z = _augment_pauses_symmetrically(wav_trim, s["pauses"], rng, mode="zero")
                    feats_gauss = frontend(torch.from_numpy(w_g).unsqueeze(0)).squeeze(0)
                    feats_zero = frontend(torch.from_numpy(w_z).unsqueeze(0)).squeeze(0)

                labels, mask, pweights, t_probs, t_mask, eval_points, st = build_pause_supervision_tensors(
                    s["pauses"], n_steps, teacher_soft_map, allowed_teacher_langs,
                    max_pause_sup_ms=max_pause_sup_ms, source_weight_map=source_weight_map,
                )
                for k, v in st.items():
                    self.supervision_stats[k] += v

                if float(mask.sum().item()) > 0.0:
                    self._items.append({
                        "stream_id": s["stream_id"],
                        "feats": feats_clean,
                        "feats_gauss": feats_gauss,
                        "feats_zero": feats_zero,
                        "labels": labels,
                        "mask": mask,
                        "pweights": pweights,
                        "t_probs": t_probs,
                        "t_mask": t_mask,
                        "sp_labels": sp_labels,
                        "sp_mask": sp_mask,
                        "length": n_steps,
                        "eval_points": eval_points,
                    })

            # Optional decoupled ablation: mix balanced short clips (`smart-turn-train`) with symmetric tail
            if short_clip_rows:
                for idx_c, r in enumerate(short_clip_rows):
                    wav, _ = sf.read(r["audio_path"], dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=-1)
                    if len(wav) < int(0.3 * SR) or len(wav) > int(12.0 * SR):
                        continue
                    sp_end_ms = len(wav) / SR * 1000.0
                    tail_ms = float(rng.uniform(460.0, 620.0))
                    tail_n = int(round(tail_ms * SR / 1000.0))
                    mode_t = idx_c % 3 if sym_pause_noise_aug else (idx_c % 2)
                    if mode_t == 0 and rt_pool:
                        tail = sample_room_tone(rt_pool, tail_n, rng)
                    elif mode_t == 2:
                        tail = np.zeros(tail_n, dtype=np.float32)
                    else:
                        rms = float(np.sqrt(np.mean(wav * wav))) * float(rng.uniform(0.005, 0.03))
                        tail = rng.normal(0.0, max(rms, 1e-4), size=tail_n).astype(np.float32)
                    full_wav = np.concatenate([wav, tail])
                    n_steps = min(len(full_wav) // ROUTE_B_FRAME, max_steps)
                    if n_steps < 15:
                        continue
                    full_wav = full_wav[: n_steps * ROUTE_B_FRAME]
                    feats = frontend(torch.from_numpy(full_wav).unsqueeze(0)).squeeze(0)
                    pauses = [{
                        "sample_id": f"mix_clip_{idx_c}",
                        "turn_id": r.get("turn_id", f"mix_clip_{idx_c}"),
                        "pause_start_ms": sp_end_ms,
                        "pause_end_ms": sp_end_ms + tail_ms,
                        "is_turn_end": bool(r["is_turn_end"]),
                        "language": r["language"],
                    }]
                    labels, mask, pweights, t_probs, t_mask, eval_points, st = build_pause_supervision_tensors(
                        pauses, n_steps, None, None, max_pause_sup_ms=max_pause_sup_ms
                    )
                    if float(mask.sum().item()) > 0.0:
                        sp_labels, sp_mask = _compute_speech_frame_labels(full_wav, n_steps, vad)
                        self._items.append({
                            "stream_id": f"mix_clip_{idx_c}",
                            "feats": feats,
                            "labels": labels,
                            "mask": mask,
                            "pweights": pweights,
                            "t_probs": t_probs,
                            "t_mask": t_mask,
                            "sp_labels": sp_labels,
                            "sp_mask": sp_mask,
                            "length": n_steps,
                            "eval_points": eval_points,
                        })
                        self.supervision_stats["mixed_short_clips"] += 1

            # Optional decoupled ablation (Standards #2 fix): pure-silence / room-tone / Gaussian negative clips
            # REUSING `build_pause_supervision_tensors` cleanly (capped by `max_pause_sup_ms` + explicit no-speech slices)!
            for k_sil in range(n_pure_silence):
                dur_s = float(rng.uniform(1.6, 3.0))
                n_steps = int(dur_s * 1000.0 // STEP_MS)
                n_s = n_steps * ROUTE_B_FRAME
                mode = k_sil % 3
                if mode == 0:
                    w_sil = np.zeros(n_s, dtype=np.float32)
                elif mode == 1 and rt_pool:
                    w_sil = sample_room_tone(rt_pool, n_s, rng)
                else:
                    rms = float(10.0 ** rng.uniform(-4.5, -2.2))
                    w_sil = np.clip(rng.normal(0.0, rms, size=n_s), -1.0, 1.0).astype(np.float32)
                feats = frontend(torch.from_numpy(w_sil).unsqueeze(0)).squeeze(0)
                # Place non-overlapping negative pseudo-pauses along the silent clip using the SAME supervision helper!
                sil_pauses = []
                cur_ms = 0.0
                while cur_ms + max_pause_sup_ms + 40.0 < dur_s * 1000.0:
                    sil_pauses.append({
                        "sample_id": f"pure_sil_{k_sil}_{int(cur_ms)}",
                        "turn_id": f"pure_sil_{k_sil}",
                        "pause_start_ms": cur_ms,
                        "pause_end_ms": cur_ms + max_pause_sup_ms + 20.0,
                        "is_turn_end": False,
                        "language": "zh",
                    })
                    cur_ms += max_pause_sup_ms
                labels, mask, pweights, t_probs, t_mask, _, _ = build_pause_supervision_tensors(
                    sil_pauses, n_steps, None, None, max_pause_sup_ms=max_pause_sup_ms
                )
                if float(mask.sum().item()) > 0.0:
                    sp_labels = torch.zeros(n_steps, dtype=torch.float32)
                    sp_mask = torch.ones(n_steps, dtype=torch.float32) if vad is not None else torch.zeros(n_steps, dtype=torch.float32)
                    self._items.append({
                        "stream_id": f"pure_sil_{k_sil}",
                        "feats": feats,
                        "labels": labels,
                        "mask": mask,
                        "pweights": pweights,
                        "t_probs": t_probs,
                        "t_mask": t_mask,
                        "sp_labels": sp_labels,
                        "sp_mask": sp_mask,
                        "length": n_steps,
                        "eval_points": [],
                    })
                    self.supervision_stats["mixed_pure_silence"] += 1

        self._item_rng = np.random.default_rng(seed + 999)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        it = self._items[idx]
        fg = it.get("feats_gauss")
        fz = it.get("feats_zero")
        if fg is not None and fz is not None:
            r = self._item_rng.random()
            if r < 0.35:
                return {**it, "feats": fg}
            if r < 0.60:
                return {**it, "feats": fz}
        return it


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
    sp_labels = torch.zeros(bsz, max_t, dtype=torch.float32)
    sp_mask = torch.zeros(bsz, max_t, dtype=torch.float32)
    eval_points = []

    for i, b in enumerate(batch):
        t = b["length"]
        feats[i, :t] = b["feats"]
        labels[i, :t] = b["labels"]
        mask[i, :t] = b["mask"]
        pweights[i, :t] = b["pweights"]
        t_probs[i, :t] = b["t_probs"]
        t_mask[i, :t] = b["t_mask"]
        sp_labels[i, :t] = b["sp_labels"]
        sp_mask[i, :t] = b["sp_mask"]
        eval_points.append(b["eval_points"])

    return {
        "feats": feats,
        "labels": labels,
        "mask": mask,
        "pweights": pweights,
        "t_probs": t_probs,
        "t_mask": t_mask,
        "sp_labels": sp_labels,
        "sp_mask": sp_mask,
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


def check_teacher_admission(
    gate_json_path: Path | None,
    teacher_ckpt_path: Path | None = None,
) -> tuple[bool, set[str], str]:
    """Enforce Spec Section 4.3 + Phase 2.0 integrity checks:
    1. Gate MUST have been computed strictly on `dev` (NEVER `eval`).
    2. Teacher checkpoint SHA-256 MUST match `gate["teacher_checkpoint_sha256"]`.
    3. Teacher MUST pass dev counterfactual shortcut checks and beat A0 on >= 1 language group.
    """
    if gate_json_path is None or not gate_json_path.exists():
        return False, set(), "No certified teacher_gate JSON provided; B2 distillation blocked by spec gate."
    gate = read_json(gate_json_path)
    if gate.get("gate_computed_on_split") != "dev":
        return False, set(), f"Teacher gate was not computed strictly on 'dev' (got {gate.get('gate_computed_on_split')!r}); blocked."
    if not gate.get("shortcut_ablation_passed", False):
        return False, set(), "Teacher failed dev counterfactual shortcut ablation check; B2 distillation blocked."
    eligible = set(gate.get("eligible_languages", []))
    if not eligible:
        return False, set(), "Teacher did not beat A0 on any language group on dev; B2 distillation blocked."
    expected_sha = gate.get("teacher_checkpoint_sha256")
    if teacher_ckpt_path is not None:
        if not teacher_ckpt_path.exists():
            return False, set(), f"Teacher checkpoint missing: {teacher_ckpt_path}"
        if not expected_sha:
            return False, set(), "Teacher gate JSON missing teacher_checkpoint_sha256 binding; blocked."
        actual_sha = sha256_file(teacher_ckpt_path)
        if actual_sha != expected_sha:
            return False, set(), f"Teacher checkpoint SHA-256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...); blocked."
    return True, eligible, f"Teacher certified on dev (hash verified) for languages: {sorted(eligible)}"


@torch.no_grad()
def precompute_causal_teacher_targets(
    teacher_ckpt_path: Path,
    sessions: list[dict[str, Any]],
    device: torch.device,
    allowed_langs: set[str],
    probe_delays_ms: list[int] = [180, 320, 480],
    batch_size: int = 64,
) -> dict[str, dict[int, float]]:
    from transformers import WhisperConfig

    t0 = time.perf_counter()
    ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    cfg_w = WhisperConfig.from_dict(ckpt["config_dict"])
    teacher = WhisperTinyTurnModel(cfg_w).to(device)
    teacher.load_state_dict(ckpt["model_state_dict"])
    teacher.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    fe = RouteAFeatureExtractor(chunk_length=8)

    soft_map: dict[str, dict[int, float]] = {}
    batch_keys: list[tuple[str, int]] = []
    batch_feats: list[np.ndarray] = []
    n_scored = 0

    def _flush() -> None:
        nonlocal n_scored
        if not batch_feats:
            return
        x = torch.from_numpy(np.stack(batch_feats, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            probs = teacher(x).float().cpu().view(-1).numpy()
        for (sid_k, d_k), pr in zip(batch_keys, probs):
            soft_map.setdefault(sid_k, {})[d_k] = float(pr)
        n_scored += len(batch_feats)
        batch_keys.clear()
        batch_feats.clear()

    for s in sessions:
        wav, _ = sf.read(s["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        for p in s["pauses"]:
            if p["language"] not in allowed_langs:
                continue
            sid = p["sample_id"]
            for d_ms in probe_delays_ms:
                t_ms = p["pause_start_ms"] + d_ms
                if t_ms > p["pause_end_ms"] - 20.0:
                    continue
                end_sample = min(len(wav), int(t_ms * SR / 1000.0))
                if end_sample < int(0.2 * SR):
                    continue
                st_sample = max(0, end_sample - int(8.0 * SR))
                batch_keys.append((sid, d_ms))
                batch_feats.append(fe(wav[st_sample:end_sample]))
                if len(batch_feats) >= batch_size:
                    _flush()
    _flush()
    print(f"[train_b] Precomputed {n_scored} causal teacher soft probes across {len(soft_map)} pauses in {time.perf_counter() - t0:.1f}s!", flush=True)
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
    micro_bs = min(32 if device.type == "cuda" else 16, cfg_b["effective_batch_size"])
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
            sp_labels = batch["sp_labels"].to(device) if model.dual_head else None
            sp_mask = batch["sp_mask"].to(device) if model.dual_head else None

            logits, sp_logits, _ = model.forward_features_dual(feats)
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
                speech_logits=sp_logits,
                speech_labels=sp_labels,
                speech_mask=sp_mask,
                speech_loss_weight=0.3,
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
        auc = val_or(ov.get("roc_auc"), val_or(ov.get("f1"), 0.0))
        fp = val_or(ov.get("fp_rate_barge_in"), 0.0)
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
                        "dual_head": model.dual_head,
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
    parser = argparse.ArgumentParser(description="Train Route B (ultra-small causal streaming GRU + Stage 3 ablations)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-subdir", type=str, default="phase2_0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Override random seed for multi-seed ablations")
    parser.add_argument("--run-name", type=str, default="route_b_phase2_1")
    parser.add_argument("--run-tag", type=str, default="b1_pure")
    parser.add_argument("--ckpt-name", type=str, default="b1_pure_best.pt")
    parser.add_argument("--max-pause-sup-ms", type=float, default=1000.0)
    parser.add_argument("--dual-head", action="store_true", help="Enable auxiliary frame p_speech head using Silero VAD")
    parser.add_argument("--mix-short-clips", type=int, default=0, help="Number of balanced smart-turn short clips to mix")
    parser.add_argument("--mix-pure-silence", type=int, default=0, help="Number of pure-silence/room-tone negative streams")
    parser.add_argument("--sym-pause-noise-aug", action="store_true", help="Apply symmetric Gaussian/zero-silence aug to BOTH turn_end and mid_turn pauses")
    parser.add_argument("--source-balance-weights", action="store_true", help="Apply capped per-(source,language) class balancing weights")
    parser.add_argument("--source-weight-cap", type=float, default=4.0, help="Max per-source class balance weight cap (e.g. 1.3 for gentle balancing)")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Override GRU hidden dim (e.g. 320 for ~1.0M params <= 5MB FP32)")
    parser.add_argument("--teacher-ckpt", type=str, default=None)
    parser.add_argument("--teacher-gate-json", type=str, default=None, help="Required certified gate JSON to enable B2")
    parser.add_argument("--distill-alpha-soft", type=float, default=None, help="Override soft distillation loss weight (default from config; e.g. 0.35)")
    parser.add_argument("--skip-b1", action="store_true", help="Skip pure B1 training when running certified B2 distillation directly")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    set_seed(seed)

    cfg_b = dict(cfg["route_b"])
    if args.epochs is not None:
        cfg_b["epochs"] = args.epochs
    if args.hidden_dim is not None:
        cfg_b["hidden_dim"] = args.hidden_dim
    if args.distill_alpha_soft is not None:
        cfg_b["distill_alpha_soft"] = float(args.distill_alpha_soft)
        cfg_b["distill_alpha_hard"] = round(1.0 - float(args.distill_alpha_soft), 4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[train_b:{args.run_tag}] Device={device}, seed={seed}, data={args.data_subdir}, max_pause_sup_ms={args.max_pause_sup_ms}, "
        f"dual_head={args.dual_head}, mix_short={args.mix_short_clips}, mix_sil={args.mix_pure_silence}, sym_noise={args.sym_pause_noise_aug}",
        flush=True,
    )

    d_dir = DATA_DIR / args.data_subdir
    sess_train = read_jsonl(d_dir / "sessions_train.jsonl")
    sess_dev = read_jsonl(d_dir / "sessions_dev.jsonl")
    print(f"[train_b] Loaded sessions_train={len(sess_train)}, sessions_dev={len(sess_dev)}", flush=True)

    vad: SileroFrameVad | None = None
    if args.dual_head or args.mix_short_clips > 0 or args.mix_pure_silence > 0:
        sil_p = MODELS_DIR / "baselines" / "silero-vad.onnx"
        vad = SileroFrameVad(sil_p, threads=1)

    short_clips: list[dict[str, Any]] | None = None
    if args.mix_short_clips > 0:
        all_tr_clips = read_jsonl(d_dir / "train_clips.jsonl")
        st_clips = [r for r in all_tr_clips if r.get("source") == "pipecat-ai/smart-turn-data-v3.2-train"]
        rng_m = np.random.default_rng(seed)
        per_bucket = max(1, args.mix_short_clips // 4)
        short_clips = []
        for lg in ("zh", "en"):
            for lbl in (False, True):
                cand = [r for r in st_clips if r["language"] == lg and bool(r["is_turn_end"]) == lbl]
                rng_m.shuffle(cand)
                short_clips.extend(cand[:per_bucket])
        print(f"[train_b] Prepared {len(short_clips)} balanced smart-turn short clips for mixing.", flush=True)

    train_ds_kwargs: dict[str, Any] = {
        "max_pause_sup_ms": args.max_pause_sup_ms,
        "vad": vad if args.dual_head else None,
        "short_clip_rows": short_clips,
        "n_pure_silence": args.mix_pure_silence,
        "sym_pause_noise_aug": args.sym_pause_noise_aug,
        "source_balance_weights": args.source_balance_weights,
        "source_weight_cap": args.source_weight_cap,
        "seed": seed,
    }
    fe = CausalLogMelFrontend()
    train_ds = RouteBSessionDataset(sess_train, fe, **train_ds_kwargs)
    dev_ds = RouteBSessionDataset(sess_dev, fe, max_pause_sup_ms=args.max_pause_sup_ms)
    print(f"[train_b] Train supervision stats: {train_ds.supervision_stats}", flush=True)
    print(f"[train_b] Dev supervision stats: {dev_ds.supervision_stats}", flush=True)

    mean, std = compute_train_feature_stats(train_ds)

    model_b1 = CausalGRUTurnModel(
        in_dim=cfg_b["n_mels"] * cfg_b["stack_frames"],
        proj_dim=cfg_b["proj_dim"],
        hidden_dim=cfg_b["hidden_dim"],
        num_layers=cfg_b["num_layers"],
        dual_head=args.dual_head,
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
        dual_head=args.dual_head,
    ).to(device)
    smoke_model.set_feature_stats(mean.to(device), std.to(device))
    sub_b = collate_sessions([train_ds[i] for i in range(min(8, len(train_ds)))])
    s_opt = torch.optim.AdamW(smoke_model.parameters(), lr=3e-3)
    s_losses = []
    for _ in range(40):
        s_opt.zero_grad(set_to_none=True)
        lg, sp_lg, _ = smoke_model.forward_features_dual(sub_b["feats"].to(device))
        ls = compute_route_b_loss(
            lg, sub_b["labels"].to(device), sub_b["mask"].to(device), sub_b["pweights"].to(device), 1.0,
            speech_logits=sp_lg,
            speech_labels=sub_b["sp_labels"].to(device) if args.dual_head else None,
            speech_mask=sub_b["sp_mask"].to(device) if args.dual_head else None,
        )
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

    b1_res: dict[str, Any] | None = None
    if not args.skip_b1:
        model_b1.to(device)
        b1_res = run_route_b_training(
            model=model_b1,
            train_ds=train_ds,
            dev_ds=dev_ds,
            device=device,
            cfg_b=cfg_b,
            save_path=run_dir / args.ckpt_name,
            run_tag=args.run_tag,
            use_distill=False,
        )

    b2_res: dict[str, Any] | None = None
    t_ckpt_path = Path(args.teacher_ckpt) if args.teacher_ckpt else None
    gate_ok, allowed_langs, gate_msg = check_teacher_admission(
        Path(args.teacher_gate_json) if args.teacher_gate_json else None,
        teacher_ckpt_path=t_ckpt_path,
    )
    print(f"[train_b] B2 teacher gate: ok={gate_ok} | {gate_msg}", flush=True)

    if t_ckpt_path and gate_ok:
        if t_ckpt_path.exists():
            print(f"[train_b] Precomputing offline strictly-causal teacher soft targets ({sorted(allowed_langs)}) ...", flush=True)
            soft_map = precompute_causal_teacher_targets(t_ckpt_path, sess_train, device, allowed_langs)
            # Phase 2.1 Standards #3 fix: share IDENTICAL dataset kwargs between B1 and B2 distillation!
            train_ds_distill = RouteBSessionDataset(
                sess_train, fe, teacher_soft_map=soft_map, allowed_teacher_langs=allowed_langs, **train_ds_kwargs
            )
            set_seed(seed)
            model_b2 = CausalGRUTurnModel(
                in_dim=cfg_b["n_mels"] * cfg_b["stack_frames"],
                proj_dim=cfg_b["proj_dim"],
                hidden_dim=cfg_b["hidden_dim"],
                num_layers=cfg_b["num_layers"],
                dual_head=args.dual_head,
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
        "run_tag": args.run_tag,
        "data_subdir": args.data_subdir,
        "ablation_config": {
            "max_pause_sup_ms": args.max_pause_sup_ms,
            "dual_head": args.dual_head,
            "mix_short_clips": args.mix_short_clips,
            "mix_pure_silence": args.mix_pure_silence,
            "sym_pause_noise_aug": args.sym_pause_noise_aug,
            "seed": seed,
        },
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
    write_json(ARTIFACTS_DIR / f"{args.run_name}_{args.run_tag}_report.json", summary)
    print(f"[train_b] Finished! Report written to {ARTIFACTS_DIR / f'{args.run_name}_{args.run_tag}_report.json'}", flush=True)


if __name__ == "__main__":
    main()
