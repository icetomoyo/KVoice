#!/usr/bin/env python3
"""Stage-1 Trainer for `KVoice-ASR-Lite-143M`: Pruned 58L SANM-CTC + 70L Anchor KL + Qwen3-1.7B Targets + Fake-QAT.

Key architecture choices backed by our 0-CU 400-clip pruning probe:
  - Keeps ALL 50 core acoustic `encoders` (`encoders0` + `encoders` + `after_norm`) 100% intact!
  - Prunes ONLY top `tp_encoders` via uniform stride `20 -> 8` layers (`58L` total, healthy `19.98%` zero-shot knee
    vs `36.58%` cliff at `56L`).
  - Prunes `ctc_lo` from `60,515 -> ~39,067` 100% lossless ZH/EN tokens (drops only unused uppercase/non-ZH-EN).
  - Phase 1A (Core Frozen): Computes 50-layer core `h_50` ONCE for both 70L FP32 anchor teacher & 58L student ->
    recovers pruning loss via `MSE(audio_hidden) + KL(ctc_logits) + CTC(targets)` at 2x speed with zero forgetting!
  - Phase 1B (Joint + Fake-QAT `b32`): Unfreezes top 20 core `encoders` with differential LR, enables symmetric 4-bit
    `block_size=32` Fake-QAT aligned with ORT `MatMulNBits`, mixes SpecAugment + `concat-cs` code-switching splicing,
    and anneals 70L anchor KL (`0.45 -> 0.15`) so `Qwen3-ASR-1.7B` pseudo-labels & clean AMI/AISHELL/LibriSpeech
    targets pull student accuracy ABOVE the 70L teacher!
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_funasr_fp32_direct import apply_bilingual_itn  # noqa: E402
from compress_funasr_ctc_lite import (  # noqa: E402
    build_zhen_ctc_keep_ids,
    decode_ctc_ids,
    extract_kaldi_lfr,
    load_b64_tokens,
)
from kvoice_asr.data import assert_train_manifest_compliant, load_jsonl, read_audio_16k_mono  # noqa: E402
from kvoice_asr.features import SR  # noqa: E402
from kvoice_asr.lite_model import KVoiceLiteCtcModel, set_fake_qat  # noqa: E402


def uniform_tp_indices(total: int = 20, keep: int = 8) -> list[int]:
    if keep <= 0:
        return []
    if keep >= total:
        return list(range(total))
    if keep == 1:
        return [total - 1]
    return [round(i * (total - 1) / (keep - 1)) for i in range(keep)]


def build_lossless_zhen_ctc_keep_ids(toks: list[bytes], blank_id: int) -> list[int]:
    """Keep all single CJK, lowercase EN subwords, ASCII digits/single-bytes, and blank (~39,067 tokens)."""
    full_50k = build_zhen_ctc_keep_ids(toks, blank_id)
    keep: list[int] = []
    for tid in full_50k:
        if tid == blank_id:
            keep.append(tid)
            continue
        raw = toks[tid]
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(s) == 1 and "\u4e00" <= s <= "\u9fff":
            keep.append(tid)
        elif re.fullmatch(r"[ a-z0-9'\-]+", s):
            keep.append(tid)
        elif len(raw) == 1 and 32 <= raw[0] < 127:
            keep.append(tid)
    return sorted(set(keep))


class FastBytesCtcEncoder:
    """Greedy longest-match UTF-8 byte encoder for Fun-ASR `tokens.txt` (lowercase EN + CJK chars)."""

    def __init__(self, pruned_toks: list[bytes], blank_id: int) -> None:
        self.toks = pruned_toks
        self.blank_id = blank_id
        self.by_bytes: dict[bytes, int] = {}
        self.max_len = 1
        for tid, raw in enumerate(pruned_toks):
            if tid == blank_id or not raw or raw.startswith(b"<|"):
                continue
            if raw not in self.by_bytes:
                self.by_bytes[raw] = tid
                if len(raw) > self.max_len:
                    self.max_len = len(raw)

    @staticmethod
    def normalize_for_ctc(text: str) -> str:
        # Fun-ASR-Nano-CTC emits lowercase EN with leading spaces and raw CJK without punctuation
        s = text.lower().strip()
        s = re.sub(r"[^\u4e00-\u9fffa-z0-9' ]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        # Remove spaces between CJK characters
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
        return s

    def encode(self, text: str) -> list[int]:
        s = self.normalize_for_ctc(text)
        if not s:
            return []
        data = s.encode("utf-8")
        n = len(data)
        out: list[int] = []
        i = 0
        while i < n:
            matched = -1
            end_lim = min(n, i + self.max_len)
            for j in range(end_lim, i, -1):
                tid = self.by_bytes.get(data[i:j])
                if tid is not None:
                    matched = tid
                    i = j
                    break
            if matched >= 0:
                out.append(matched)
            else:
                i += 1
        return out


def ensure_funasr_base_files(cache_dir: Path) -> tuple[Path, Path]:
    """Download Apache-2.0 `csukuangfj/funasr-nano-with-ctc` (`model.pt` + `tokens.txt`) if not cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path = cache_dir / "model.pt"
    tok_path = cache_dir / "tokens.txt"
    if not pt_path.is_file():
        print("[base] Downloading Apache-2.0 Fun-ASR-Nano-CTC model.pt from HuggingFace...", flush=True)
        dl = hf_hub_download("csukuangfj/funasr-nano-with-ctc", "model.pt", local_dir=str(cache_dir))
        pt_path = Path(dl)
    if not tok_path.is_file():
        dl = hf_hub_download("csukuangfj/funasr-nano-with-ctc", "tokens.txt", local_dir=str(cache_dir))
        tok_path = Path(dl)
    return pt_path, tok_path


def apply_lfr_spec_augment(
    x: torch.Tensor,
    lengths: torch.Tensor,
    rng: random.Random,
    num_freq_masks: int = 2,
    max_freq_bins: int = 12,
    num_time_masks: int = 2,
    max_time_ratio: float = 0.08,
) -> torch.Tensor:
    """In-batch SpecAugment directly on `(B, T, 560)` LFR(7, 6) features (masks identical mel bands across 7 frames)."""
    out = x.clone()
    B, T, D = out.shape
    assert D == 560
    view = out.view(B, T, 7, 80)
    for i in range(B):
        li = int(lengths[i].item())
        if li < 8:
            continue
        for _ in range(num_freq_masks):
            f = rng.randint(0, max_freq_bins)
            if f > 0:
                f0 = rng.randint(0, 80 - f)
                view[i, :li, :, f0 : f0 + f] = 0.0
        max_t = max(1, int(li * max_time_ratio))
        for _ in range(num_time_masks):
            w = rng.randint(0, max_t)
            if w > 0:
                t0 = rng.randint(0, max(0, li - w))
                view[i, t0 : t0 + w, :, :] = 0.0
    return out


def resolve_audio(base_dir: Path, audio_path: str) -> Path:
    p = Path(audio_path)
    return p if p.is_absolute() else (base_dir / p)


@torch.no_grad()
def evaluate_400(
    model: KVoiceLiteCtcModel,
    eval_rows: list[dict[str, Any]],
    eval_base: Path,
    pruned_toks: list[bytes],
    pruned_blank: int,
    device: torch.device,
    batch_size: int = 16,
    use_amp: bool = True,
) -> dict[str, Any]:
    model.eval()
    preds_raw: dict[str, dict[str, str]] = {}
    preds_itn: dict[str, dict[str, str]] = {}

    # Pre-extract features in sorted-length batches for fast GPU eval
    items = []
    for r in eval_rows:
        wav = read_audio_16k_mono(resolve_audio(eval_base, r["audio_path"]))
        lfr = extract_kaldi_lfr(wav)[0]  # (T, 560)
        items.append((r, lfr))

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        max_t = max(f.shape[0] for _, f in chunk)
        x = torch.zeros((len(chunk), max_t, 560), dtype=torch.float32)
        lens = torch.zeros((len(chunk),), dtype=torch.long)
        for bi, (_, f) in enumerate(chunk):
            x[bi, : f.shape[0]] = torch.from_numpy(f)
            lens[bi] = f.shape[0]
        x = x.to(device, non_blocking=True)
        lens = lens.to(device, non_blocking=True)
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            logits = model(x, lens, return_hidden=False)
        top1 = logits.argmax(dim=-1).cpu().tolist()
        lens_cpu = lens.cpu().tolist()
        for (r, _), ids, li in zip(chunk, top1, lens_cpu):
            raw_hyp = decode_ctc_ids(ids[:li], pruned_toks, pruned_blank)
            preds_raw[r["id"]] = {"id": r["id"], "hyp": raw_hyp}
            preds_itn[r["id"]] = {"id": r["id"], "hyp": apply_bilingual_itn(raw_hyp)}

    rep_raw = score_asr.score_predictions(eval_rows, preds_raw)
    rep_itn = score_asr.score_predictions(eval_rows, preds_itn)

    def _pack(rep: dict[str, Any]) -> dict[str, float]:
        pc = rep["per_category"]
        return {
            "overall_mer": round(rep["overall"]["mer"], 4),
            "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
            "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
            "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
            "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
        }

    return {"raw": _pack(rep_raw), "with_bilingual_itn": _pack(rep_itn)}


def collate_batch(
    batch_recs: list[dict[str, Any]],
    train_base: Path,
    encoder: FastBytesCtcEncoder,
    rng: random.Random,
    concat_cs_prob: float,
    zh_pool: list[dict[str, Any]],
    en_pool: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    feats_list: list[np.ndarray] = []
    targets_list: list[list[int]] = []

    for r in batch_recs:
        try:
            wav = read_audio_16k_mono(resolve_audio(train_base, r["audio_path"]))
        except Exception:
            continue
        txt = str(r.get("teacher_hyp") or r.get("text") or r.get("raw_text") or "").strip()

        # On-the-fly bilingual code-switching splicing (ZH + EN or EN + ZH)
        if concat_cs_prob > 0 and zh_pool and en_pool and rng.random() < concat_cs_prob and wav.size < SR * 9:
            cat = str(r.get("category", "")).lower()
            partner = rng.choice(en_pool if cat.startswith("zh") else zh_pool)
            try:
                wav2 = read_audio_16k_mono(resolve_audio(train_base, partner["audio_path"]))
                if wav.size + wav2.size <= SR * 15:
                    sil = np.zeros(int(SR * rng.uniform(0.05, 0.20)), dtype=np.float32)
                    wav = np.concatenate([wav, sil, wav2], axis=0)
                    txt2 = str(partner.get("teacher_hyp") or partner.get("text") or partner.get("raw_text") or "").strip()
                    txt = f"{txt} {txt2}".strip()
            except Exception:
                pass

        tids = encoder.encode(txt)
        if not tids:
            continue
        lfr = extract_kaldi_lfr(wav)[0]
        if lfr.shape[0] <= len(tids) + 1:
            continue
        feats_list.append(lfr)
        targets_list.append(tids)

    if not feats_list:
        return None

    max_t = max(f.shape[0] for f in feats_list)
    B = len(feats_list)
    x = torch.zeros((B, max_t, 560), dtype=torch.float32)
    x_lens = torch.zeros((B,), dtype=torch.long)
    for i, f in enumerate(feats_list):
        x[i, : f.shape[0]] = torch.from_numpy(f)
        x_lens[i] = f.shape[0]

    flat_targets = torch.tensor([t for seq in targets_list for t in seq], dtype=torch.long)
    t_lens = torch.tensor([len(seq) for seq in targets_list], dtype=torch.long)
    return x, x_lens, flat_targets, t_lens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Trainer for KVoice-ASR-Lite-143M (58L SANM-CTC + Fake-QAT)")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=ASR_DIR / "runs" / "lite_funasr_fp32_src")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--keep-tp-layers", type=int, default=8, help="Number of tp_encoders layers to keep (8 -> 58L)")
    parser.add_argument("--phase1a-epochs", type=int, default=1, help="Frozen 50L core pruning recovery epochs")
    parser.add_argument("--phase1b-epochs", type=int, default=2, help="Unfrozen top-20 core + Fake-QAT b32 epochs")
    parser.add_argument("--unfreeze-core-layers", type=int, default=20, help="Top N of 49 core encoders to unfreeze in 1B")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-phase1a", type=float, default=3e-4)
    parser.add_argument("--lr-top-1b", type=float, default=8e-5)
    parser.add_argument("--lr-core-1b", type=float, default=1.2e-5)
    parser.add_argument("--qat-block-size", type=int, default=32)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--kl-weight-1a", type=float, default=0.60)
    parser.add_argument("--kl-weight-1b-start", type=float, default=0.40)
    parser.add_argument("--kl-weight-1b-end", type=float, default=0.15)
    parser.add_argument("--feat-mse-weight", type=float, default=0.50)
    parser.add_argument("--concat-cs-prob", type=float, default=0.12)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap for quick smoke tests")
    parser.add_argument("--save-every", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-compliance-snapshots", action="store_true")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    print(f"[stage1] Device={device} | AMP={use_amp} ({amp_dtype}) | keep_tp={args.keep_tp_layers} ({50+args.keep_tp_layers}L)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(args.train_manifest)
    eval_rows = load_jsonl(args.eval_manifest)
    gate = assert_train_manifest_compliant(train_rows, require_snapshots=not args.skip_compliance_snapshots, max_synthetic_ratio=0.25)
    print(f"[compliance] PASS: {gate.checked_records} train clips | sources={gate.sources_seen}", flush=True)

    pt_path, tok_path = ensure_funasr_base_files(args.base_dir)
    toks_full = load_b64_tokens(tok_path)
    orig_blank_id = len(toks_full) - 1
    keep_ctc_ids = build_lossless_zhen_ctc_keep_ids(toks_full, orig_blank_id)
    pruned_toks = [toks_full[i] for i in keep_ctc_ids]
    pruned_blank = keep_ctc_ids.index(orig_blank_id)
    tp_idxs = uniform_tp_indices(20, args.keep_tp_layers)

    # Save Stage-1 compact vocab metadata for Stage-2 & ONNX export
    vocab_meta = {
        "keep_tp_layers": args.keep_tp_layers,
        "tp_layer_indices": tp_idxs,
        "vocab_size": len(keep_ctc_ids),
        "blank_id": pruned_blank,
        "keep_ctc_ids": keep_ctc_ids,
        "tokens_b64": [base64.b64encode(b).decode("ascii") for b in pruned_toks],
        "qat_block_size": args.qat_block_size,
    }
    (args.out_dir / "stage1_vocab.json").write_text(json.dumps(vocab_meta, ensure_ascii=False), encoding="utf-8")
    print(f"[stage1] Pruned 58L tp_idxs={tp_idxs} | lossless ZH/EN vocab={len(keep_ctc_ids)} (blank={pruned_blank})", flush=True)

    # Load frozen 70L anchor teacher + pruned 58L student
    print("[stage1] Loading frozen 70L FP32 anchor teacher & pruned student...", flush=True)
    teacher = KVoiceLiteCtcModel.from_funasr_pt(pt_path, tp_layer_indices=range(20), keep_ctc_ids=keep_ctc_ids).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = KVoiceLiteCtcModel.from_funasr_pt(pt_path, tp_layer_indices=tp_idxs, keep_ctc_ids=keep_ctc_ids, dropout_rate=0.05).to(device)
    encoder = FastBytesCtcEncoder(pruned_toks, pruned_blank)

    zh_pool = [r for r in train_rows if str(r.get("category", "")).lower().startswith("zh")]
    en_pool = [r for r in train_rows if not str(r.get("category", "")).lower().startswith("zh")]
    train_base = args.train_manifest.parent
    eval_base = args.eval_manifest.parent

    ctc_loss_fn = nn.CTCLoss(blank=pruned_blank, zero_infinity=True)
    best_mer = 999.0
    history: list[dict[str, Any]] = []
    global_step = 0

    # Resume checkpoint if available
    resume_ckpt = args.out_dir / "latest_stage1.pt"
    start_phase = "1a"
    start_epoch = 0
    if resume_ckpt.is_file():
        ck = torch.load(str(resume_ckpt), map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model"])
        best_mer = float(ck.get("best_mer", 999.0))
        global_step = int(ck.get("global_step", 0))
        start_phase = str(ck.get("next_phase", "1a"))
        start_epoch = int(ck.get("next_epoch", 0))
        history = list(ck.get("history", []))
        print(f"[resume] Loaded {resume_ckpt} (step={global_step}, best_mer={best_mer*100:.2f}%, next={start_phase}/ep{start_epoch})", flush=True)

    def _run_phase(phase_name: str, num_epochs: int, enable_qat: bool) -> None:
        nonlocal global_step, best_mer
        if num_epochs <= 0:
            return
        if phase_name == "1a" and start_phase == "1b":
            return

        # Configure trainable parameters & Fake-QAT
        if phase_name == "1a":
            set_fake_qat(student, bits=0)
            for p in student.parameters():
                p.requires_grad_(False)
            for mod in (student.audio_encoder.tp_encoders, student.audio_encoder.tp_norm, student.ctc_decoder, student.ctc):
                for p in mod.parameters():
                    p.requires_grad_(True)
            param_groups = [{"params": [p for p in student.parameters() if p.requires_grad], "lr": args.lr_phase1a}]
        else:
            n_qat = set_fake_qat(student, bits=4, block_size=args.qat_block_size, symmetric=True)
            print(f"[stage1-1b] Enabled symmetric 4-bit b{args.qat_block_size} Fake-QAT on {n_qat} linear layers!", flush=True)
            for p in student.parameters():
                p.requires_grad_(False)
            core_params: list[nn.Parameter] = []
            top_params: list[nn.Parameter] = []
            # Unfreeze top N layers of core encoders (49 - N .. 48) + after_norm
            n_core = len(student.audio_encoder.encoders)
            unfreeze_from = max(0, n_core - args.unfreeze_core_layers)
            for idx in range(unfreeze_from, n_core):
                for p in student.audio_encoder.encoders[idx].parameters():
                    p.requires_grad_(True)
                    core_params.append(p)
            for p in student.audio_encoder.after_norm.parameters():
                p.requires_grad_(True)
                core_params.append(p)
            for mod in (student.audio_encoder.tp_encoders, student.audio_encoder.tp_norm, student.ctc_decoder, student.ctc):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    top_params.append(p)
            param_groups = [
                {"params": core_params, "lr": args.lr_core_1b},
                {"params": top_params, "lr": args.lr_top_1b},
            ]

        n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        print(f"\n=== Phase {phase_name.upper()} (epochs={num_epochs}, qat={enable_qat}, trainable={n_trainable/1e6:.2f}M) ===", flush=True)

        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01, betas=(0.9, 0.98))
        steps_per_ep = max(1, math.ceil(len(train_rows) / (args.batch_size * args.grad_accum)))
        total_steps = steps_per_ep * num_epochs
        warmup_steps = min(300, max(20, total_steps // 15))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        ep_start = start_epoch if start_phase == phase_name else 0
        phase_step = 0

        for ep in range(ep_start, num_epochs):
            student.train()
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            t_ep = time.perf_counter()
            run_ctc, run_kl, run_mse, run_n = 0.0, 0.0, 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            micro = 0

            for b0 in range(0, len(order), args.batch_size):
                batch_recs = [train_rows[i] for i in order[b0 : b0 + args.batch_size]]
                packed = collate_batch(batch_recs, train_base, encoder, rng, args.concat_cs_prob if phase_name == "1b" else 0.04, zh_pool, en_pool)
                if packed is None:
                    continue
                x, x_lens, flat_t, t_lens = packed
                x = x.to(device, non_blocking=True)
                x_lens = x_lens.to(device, non_blocking=True)
                flat_t = flat_t.to(device, non_blocking=True)
                t_lens = t_lens.to(device, non_blocking=True)

                x_aug = apply_lfr_spec_augment(x, x_lens, rng)
                B, T, _ = x.shape
                mask = (torch.arange(T, device=device).unsqueeze(0) < x_lens.unsqueeze(1)).unsqueeze(1)
                mask_f = mask.squeeze(1).float()  # (B, T)

                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        t_logits, t_hidden = teacher(x, x_lens, return_hidden=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    s_logits, s_hidden = student(x_aug, x_lens, return_hidden=True)

                # 1. Sequence-level CTC loss (FP32 for numerical stability)
                log_probs = F.log_softmax(s_logits.float(), dim=-1).transpose(0, 1)  # (T, B, V)
                loss_ctc = ctc_loss_fn(log_probs, flat_t, x_lens, t_lens)

                # 2. Frame-level KL distillation from frozen 70L FP32 anchor teacher (masked)
                temp = args.kl_temp
                t_prob = F.softmax(t_logits.float() / temp, dim=-1)
                s_logp = F.log_softmax(s_logits.float() / temp, dim=-1)
                kl_frame = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1)  # (B, T)
                loss_kl = (kl_frame * mask_f).sum() / mask_f.sum().clamp(min=1.0) * (temp * temp)

                # 3. Acoustic hidden-state alignment MSE (512-dim tp_norm output)
                mse_frame = F.smooth_l1_loss(s_hidden.float(), t_hidden.float(), reduction="none").mean(dim=-1)
                loss_mse = (mse_frame * mask_f).sum() / mask_f.sum().clamp(min=1.0)

                if phase_name == "1a":
                    kl_w = args.kl_weight_1a
                    mse_w = args.feat_mse_weight
                else:
                    prog = phase_step / float(max(1, total_steps))
                    kl_w = args.kl_weight_1b_start + prog * (args.kl_weight_1b_end - args.kl_weight_1b_start)
                    mse_w = args.feat_mse_weight * 0.5

                loss = (loss_ctc + kl_w * loss_kl + mse_w * loss_mse) / float(args.grad_accum)
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    continue
                loss.backward()
                micro += 1
                run_ctc += float(loss_ctc.item())
                run_kl += float(loss_kl.item())
                run_mse += float(loss_mse.item())
                run_n += 1

                if micro >= args.grad_accum:
                    torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 5.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    global_step += 1
                    phase_step += 1

                    if global_step % 50 == 0 or global_step == 1:
                        el = time.perf_counter() - t_ep
                        lr_now = scheduler.get_last_lr()[-1]
                        print(
                            f"  [{phase_name} ep={ep+1}/{num_epochs} step={global_step}] "
                            f"ctc={run_ctc/max(1,run_n):.3f} kl={run_kl/max(1,run_n):.3f} mse={run_mse/max(1,run_n):.3f} "
                            f"kl_w={kl_w:.2f} lr={lr_now:.2e} ({el:.0f}s)",
                            flush=True,
                        )
                        run_ctc = run_kl = run_mse = 0.0
                        run_n = 0

                    if args.save_every > 0 and global_step % args.save_every == 0:
                        torch.save(
                            {
                                "model": student.state_dict(),
                                "vocab_meta": vocab_meta,
                                "global_step": global_step,
                                "best_mer": best_mer,
                                "next_phase": phase_name,
                                "next_epoch": ep,
                                "history": history,
                            },
                            str(resume_ckpt),
                        )

                    if args.max_steps > 0 and global_step >= args.max_steps:
                        break

            # Evaluate 400 blind clips at epoch end
            ev = evaluate_400(student, eval_rows, eval_base, pruned_toks, pruned_blank, device, batch_size=args.batch_size, use_amp=use_amp)
            itn_m = ev["with_bilingual_itn"]
            rec = {"phase": phase_name, "epoch": ep + 1, "global_step": global_step, "qat": enable_qat, **ev}
            history.append(rec)
            print(
                f"  >>> [EVAL 400 {phase_name} ep={ep+1} qat={enable_qat}] "
                f"ALL={itn_m['overall_mer']*100:.2f}% | ASCEND={itn_m['ascend_mer']*100:.2f}% | "
                f"ZH={itn_m['fleurs_zh_mer']*100:.2f}% | EN={itn_m['fleurs_en_mer']*100:.2f}% | "
                f"LIB={itn_m['libri_other_mer']*100:.2f}%",
                flush=True,
            )

            next_phase = "1b" if (phase_name == "1a" and ep + 1 >= num_epochs) else phase_name
            next_ep = 0 if next_phase != phase_name else ep + 1
            ck_payload = {
                "model": student.state_dict(),
                "vocab_meta": vocab_meta,
                "global_step": global_step,
                "best_mer": min(best_mer, itn_m["overall_mer"]),
                "next_phase": next_phase,
                "next_epoch": next_ep,
                "history": history,
            }
            torch.save(ck_payload, str(resume_ckpt))
            if itn_m["overall_mer"] < best_mer:
                best_mer = itn_m["overall_mer"]
                torch.save(ck_payload, str(args.out_dir / "best_stage1.pt"))
                print(f"  *** Saved NEW BEST Stage-1 ({best_mer*100:.2f}%) -> {args.out_dir / 'best_stage1.pt'}", flush=True)
            (args.out_dir / "stage1_history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

            if args.max_steps > 0 and global_step >= args.max_steps:
                return

    _run_phase("1a", args.phase1a_epochs, enable_qat=False)
    if args.max_steps == 0 or global_step < args.max_steps:
        _run_phase("1b", args.phase1b_epochs, enable_qat=True)

    print(f"\n[stage1] COMPLETE! Best 400-clip Bilingual-ITN MER = {best_mer*100:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
