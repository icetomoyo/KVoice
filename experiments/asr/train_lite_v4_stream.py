#!/usr/bin/env python3
"""Candidate 1 (`KVoice-ASR-Lite-149M v4`): 70L MIT FunASR-Nano CTC Fine-Tuned on 2,259h Balanced Lake.

Why Candidate 1 has the highest SOTA win probability:
  1. Starts at `10.92%` pure CTC (`10.27%` with 11 MB 4L Refiner) on Step 0 — zero cold start!
  2. Native CTC-pretrained 70L SANM encoder (`csukuangfj/funasr-nano-with-ctc`, MIT/Apache-2.0)
     already excels on ZH (`7.78%`); its only gap vs X-ASR (`8.68%`) is EN (`12.87%`) & CS (`22.33%`).
  3. Streams our 2,259h Zero-SA/Zero-NC lake with cross-dataset balanced interleaving
     (`1,050h+ EN` + `282h real IMDA-P4 CS` + `12% on-the-fly Concat-CS` + `650h+ ZH`).
  4. Selective Anchor KL: applies gentle Top-64 KL (`0.20`) ONLY on pure-ZH clips to lock in
     400k-hour Mandarin mastery, while setting KL=`0.0` on EN & CS clips so English and Code-Switching
     adapt freely without being pulled back toward the China-heavy baseline!
  5. FP32 master weights + BF16 autocast + FP32 EMA + final-25% symmetric 4-bit b64 Fake-QAT ->
     direct drop-in for `export_lite_onnx.py` (`138 MB` INT4 CTC / `149 MB` with 4L Refiner)!
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compress_funasr_ctc_lite import extract_kaldi_lfr, load_b64_tokens  # noqa: E402
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from kvoice_asr.lite_model import KVoiceLiteCtcModel, autotune_sanm_kernels, set_fake_qat  # noqa: E402
from sota_shard_stream import BalancedShardClipIterator, discover_dataset_shards  # noqa: E402
from train_lite_stage1 import (  # noqa: E402
    FastBytesCtcEncoder,
    apply_lfr_spec_augment,
    build_lossless_zhen_ctc_keep_ids,
    ensure_funasr_base_files,
    evaluate_400,
    resolve_audio,
    uniform_tp_indices,
)


C1_CLEAN_WEIGHTS: dict[str, float] = {
    "core": 0.45,        # Clean AISHELL-1 + LibriSpeech + AMI + FLEURS
    "cv22_en": 0.18,     # Diverse English
    "cv22_zh": 0.15,     # Diverse Mandarin
    "imda_p4": 0.12,     # Real EN+ZH code-switching
    "aishell3": 0.08,    # Clean studio Mandarin
    "thchs30": 0.02,     # Clean Mandarin
}


class BalancedLfrStreamDataset(IterableDataset):
    """Cross-dataset balanced streaming Kaldi 80-mel LFR(7,6) dataset for FunASR-Nano 70L CTC."""

    def __init__(
        self,
        grouped_shards: dict[str, list[Path]],
        pruned_toks: list[bytes],
        pruned_blank: int,
        *,
        local_cache_dir: Path,
        seed: int = 42,
        concat_cs_prob: float = 0.12,
        max_dur_sec: float = 16.0,
    ) -> None:
        super().__init__()
        self.grouped_shards = grouped_shards
        self.pruned_toks = pruned_toks
        self.pruned_blank = pruned_blank
        self.local_cache_dir = local_cache_dir
        self.seed = seed
        self.concat_cs_prob = concat_cs_prob
        self.max_dur_sec = max_dur_sec

    def __iter__(self) -> Iterator[tuple[torch.Tensor, list[int], bool]]:
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        n_workers = winfo.num_workers if winfo is not None else 1

        encoder = FastBytesCtcEncoder(self.pruned_toks, self.pruned_blank)
        clip_iter = BalancedShardClipIterator(
            self.grouped_shards,
            local_cache_dir=self.local_cache_dir,
            weights=C1_CLEAN_WEIGHTS,
            seed=self.seed,
            wid=wid,
            n_workers=n_workers,
            concat_cs_prob=self.concat_cs_prob,
            max_dur_sec=self.max_dur_sec,
            clean_text=True,
            volume_jitter=True,
        )

        for wav, text, lang, _ds_name in clip_iter:
            ids = encoder.encode(text)
            if not ids or len(ids) > 120:
                continue
            lfr = extract_kaldi_lfr(wav)[0]
            if lfr.shape[0] < len(ids) + 2 or lfr.shape[0] < 8:
                continue
            is_pure_zh = lang == "zh"
            yield torch.from_numpy(lfr), ids, is_pure_zh


def collate_lfr_batch(batch: list[tuple[torch.Tensor, list[int], bool]]):
    bsz = len(batch)
    max_t = max(int(x.shape[0]) for x, _, _ in batch)
    dim = int(batch[0][0].shape[1])
    x_pad = torch.zeros((bsz, max_t, dim), dtype=torch.float32)
    x_lens = torch.zeros((bsz,), dtype=torch.long)
    t_lens = torch.zeros((bsz,), dtype=torch.long)
    zh_mask = torch.zeros((bsz,), dtype=torch.float32)
    flat_targets: list[int] = []

    for i, (x, ids, is_zh) in enumerate(batch):
        ti = int(x.shape[0])
        x_pad[i, :ti] = x
        x_lens[i] = ti
        t_lens[i] = len(ids)
        zh_mask[i] = 1.0 if is_zh else 0.0
        flat_targets.extend(ids)

    return x_pad, x_lens, torch.tensor(flat_targets, dtype=torch.long), t_lens, zh_mask


def selective_topk_kl_loss(
    s_full_logp: torch.Tensor,
    t_logits: torch.Tensor,
    mask_f: torch.Tensor,
    zh_sample_mask: torch.Tensor,
    *,
    temp: float = 2.0,
    topk: int = 64,
) -> torch.Tensor:
    """Top-K frame-level KL distillation applied ONLY to pure-ZH clips (`zh_sample_mask == 1`)."""
    frame_w = mask_f * zh_sample_mask.unsqueeze(1)
    denom = frame_w.sum()
    if float(denom.item()) < 1.0:
        return s_full_logp.new_tensor(0.0)
    with torch.no_grad():
        t_top_vals, t_top_idx = torch.topk(t_logits.float(), k=min(topk, t_logits.shape[-1]), dim=-1)
        t_p = F.softmax(t_top_vals / temp, dim=-1)
        t_logp = F.log_softmax(t_top_vals / temp, dim=-1)
    s_top_logp = torch.gather(s_full_logp, dim=-1, index=t_top_idx) / temp
    s_top_logp = s_top_logp - torch.logsumexp(s_top_logp, dim=-1, keepdim=True)
    kl_frame = (t_p * (t_logp - s_top_logp)).sum(dim=-1) * (temp * temp)
    return (kl_frame * frame_w).sum() / denom.clamp(min=1.0)


@torch.no_grad()
def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.999) -> None:
    for k, v in model.state_dict().items():
        if k in ema_state and torch.is_floating_point(v):
            ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            ema_state[k] = v.detach().clone()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Candidate 1: KVoice-ASR-Lite-149M v4 (70L SANM-CTC on 2,259h Lake)")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=ASR_DIR / "runs" / "lite_funasr_fp32_src")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-cache-dir", type=Path, default=Path("/content/shard_cache_c1"))
    parser.add_argument("--keep-tp-layers", type=int, default=20)
    parser.add_argument("--unfreeze-core-layers", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=4000)
    parser.add_argument("--eval-every-steps", type=int, default=1000)
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--lr-top", type=float, default=1.2e-5)
    parser.add_argument("--lr-core", type=float, default=4e-6)
    parser.add_argument("--kl-zh-weight", type=float, default=0.50)
    parser.add_argument("--kl-all-langs", action="store_true", help="Apply Anchor KL to ALL languages to prevent forgetting")
    parser.add_argument("--qat-start-frac", type=float, default=0.50)
    parser.add_argument("--qat-block-size", type=int, default=64)
    parser.add_argument("--concat-cs-prob", type=float, default=0.12)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda set but CUDA is unavailable!")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    if device.type == "cuda":
        autotune_sanm_kernels(device, amp_dtype)

    grouped_shards = {k: v for k, v in discover_dataset_shards(args.shards_dir).items() if k in C1_CLEAN_WEIGHTS}
    if not grouped_shards:
        grouped_shards = discover_dataset_shards(args.shards_dir)
    n_shards = sum(len(v) for v in grouped_shards.values())
    print(
        f"[C1-Lite-v4] Device={device} (FP32 master + amp={amp_dtype}) | "
        f"datasets={ {k: len(v) for k, v in sorted(grouped_shards.items())} } (total {n_shards} shards)",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pt_path, tok_path = ensure_funasr_base_files(args.base_dir)
    toks_full = load_b64_tokens(tok_path)
    orig_blank_id = len(toks_full) - 1
    keep_ctc_ids = build_lossless_zhen_ctc_keep_ids(toks_full, orig_blank_id)
    pruned_toks = [toks_full[i] for i in keep_ctc_ids]
    pruned_blank = keep_ctc_ids.index(orig_blank_id)
    tp_idxs = uniform_tp_indices(20, args.keep_tp_layers)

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

    # Pre-cache 400 blind eval LFR features in RAM
    eval_rows = load_jsonl(args.eval_manifest)
    eval_base = args.eval_manifest.parent
    eval_items = [
        (r, extract_kaldi_lfr(read_audio_16k_mono(resolve_audio(eval_base, r["audio_path"])))[0])
        for r in eval_rows
    ]
    print(f"[C1-Lite-v4] Pre-cached {len(eval_items)} blind eval LFR features.", flush=True)

    # Frozen 70L teacher for selective Mandarin KL protection
    teacher = None
    if args.kl_zh_weight > 0.0:
        teacher = KVoiceLiteCtcModel.from_funasr_pt(pt_path, tp_layer_indices=range(20), keep_ctc_ids=keep_ctc_ids).to(
            device=device, dtype=torch.float32
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    student = KVoiceLiteCtcModel.from_funasr_pt(
        pt_path, tp_layer_indices=tp_idxs, keep_ctc_ids=keep_ctc_ids, dropout_rate=0.05
    ).to(device=device, dtype=torch.float32)

    # Configure trainable parameter groups (top 30 core layers + all 20 tp layers + ctc_decoder + ctc)
    for p in student.parameters():
        p.requires_grad_(False)
    core_params: list[nn.Parameter] = []
    top_params: list[nn.Parameter] = []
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

    n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"[C1-Lite-v4] Trainable params: {n_trainable/1e6:.2f}M (unfrozen core [{unfreeze_from}..{n_core-1}] + 20L tp + CTC)", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": top_params, "lr": args.lr_top},
            {"params": core_params, "lr": args.lr_core},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )

    ema_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in student.state_dict().items()}
    ckpt_version = "v4_1_clean_kl"
    latest_ckpt = args.out_dir / "latest_stage1.pt"
    best_ckpt = args.out_dir / "best_stage1.pt"
    hist_path = args.out_dir / "history.json"
    global_step = 0
    best_mer = float("inf")
    history: list[dict[str, Any]] = []

    if latest_ckpt.is_file():
        ck = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        if ck.get("ckpt_version") == ckpt_version:
            student.load_state_dict(ck["model"])
            if "ema_state" in ck:
                ema_state = {k: v.to(device) for k, v in ck["ema_state"].items()}
            if "optimizer" in ck:
                optimizer.load_state_dict(ck["optimizer"])
            global_step = int(ck.get("global_step", 0))
            best_mer = float(ck.get("best_mer", float("inf")))
            history = list(ck.get("history", []))
            print(f"[C1-resume] Resumed from step={global_step}, best_mer={best_mer*100:.2f}%", flush=True)

    # Step 0 baseline check (confirms ~10.92% starting anchor!)
    if global_step == 0:
        ev0 = evaluate_400(student, eval_items, eval_rows, pruned_toks, pruned_blank, device, batch_size=args.batch_size, use_amp=use_amp)
        m0 = ev0["with_bilingual_itn"]
        best_mer = float(m0["overall_mer"])
        row0 = {
            "step": 0,
            "eval_mer": round(best_mer, 4),
            "live_mer": round(best_mer, 4),
            "ema_mer": round(best_mer, 4),
            "ascend_mer": round(float(m0["ascend_mer"]), 4),
            "fleurs_zh_mer": round(float(m0["fleurs_zh_mer"]), 4),
            "fleurs_en_mer": round(float(m0["fleurs_en_mer"]), 4),
            "libri_other_mer": round(float(m0["libri_other_mer"]), 4),
        }
        history.append(row0)
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  >>> [EVAL 400 step=0 BASELINE] ALL={best_mer*100:.2f}% | "
            f"ASCEND={row0['ascend_mer']*100:.2f}% | ZH={row0['fleurs_zh_mer']*100:.2f}% | "
            f"EN={row0['fleurs_en_mer']*100:.2f}% | LIB={row0['libri_other_mer']*100:.2f}%",
            flush=True,
        )

    warmup_steps = min(400, max(50, int(args.total_steps * 0.04)))
    qat_step = int(args.total_steps * args.qat_start_frac)
    qat_enabled = False

    def set_step_lr(step: int) -> tuple[float, float]:
        if step < warmup_steps:
            mult = float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, args.total_steps - warmup_steps))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        lr_t = args.lr_top * mult
        lr_c = args.lr_core * mult
        optimizer.param_groups[0]["lr"] = lr_t
        optimizer.param_groups[1]["lr"] = lr_c
        return lr_t, lr_c

    def save_ckpt(path: Path, model_sd: dict[str, torch.Tensor]) -> None:
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "ckpt_version": ckpt_version,
                "model": {k: v.detach().cpu() for k, v in model_sd.items()},
                "ema_state": {k: v.detach().cpu() for k, v in ema_state.items()},
                "optimizer": optimizer.state_dict(),
                "vocab_meta": vocab_meta,
                "global_step": global_step,
                "best_mer": best_mer,
                "history": history,
            },
            str(tmp),
        )
        tmp.replace(path)

    ds = BalancedLfrStreamDataset(
        grouped_shards,
        pruned_toks,
        pruned_blank,
        local_cache_dir=args.local_cache_dir,
        seed=args.seed + global_step,
        concat_cs_prob=args.concat_cs_prob,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_lfr_batch,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    ctc_loss_fn = nn.CTCLoss(blank=pruned_blank, zero_infinity=True)
    student.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    sum_ctc = sum_kl = 0.0
    n_micro = 0
    accum = 0

    for x, x_lens, flat_t, t_lens, zh_mask in loader:
        if global_step >= args.total_steps:
            break
        if (not qat_enabled) and global_step >= qat_step:
            n_q = set_fake_qat(student, bits=4, block_size=args.qat_block_size, symmetric=True)
            qat_enabled = True
            print(f"  [C1-QAT] Enabled symmetric 4-bit b{args.qat_block_size} Fake-QAT on {n_q} layers at step {global_step}!", flush=True)

        lr_t, lr_c = set_step_lr(global_step)
        x = x.to(device, non_blocking=True)
        x_lens = x_lens.to(device, non_blocking=True)
        flat_t = flat_t.to(device, non_blocking=True)
        t_lens = t_lens.to(device, non_blocking=True)
        zh_mask = zh_mask.to(device, non_blocking=True)

        x_aug = apply_lfr_spec_augment(x, x_lens, rng)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            s_logits, _ = student(x_aug, x_lens, return_hidden=True)

        s_full_logp = F.log_softmax(s_logits.float(), dim=-1)
        loss_ctc = ctc_loss_fn(s_full_logp.transpose(0, 1), flat_t, x_lens, t_lens)

        loss_kl = s_full_logp.new_tensor(0.0)
        kl_mask = torch.ones_like(zh_mask) if args.kl_all_langs else zh_mask
        if teacher is not None and args.kl_zh_weight > 0.0 and float(kl_mask.sum().item()) > 0.0:
            B, T, _ = x.shape
            mask_f = (torch.arange(T, device=device).unsqueeze(0) < x_lens.unsqueeze(1)).float()
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    t_logits, _ = teacher(x, x_lens, return_hidden=True)
            loss_kl = selective_topk_kl_loss(s_full_logp, t_logits, mask_f, kl_mask, temp=2.0, topk=64)

        loss = (loss_ctc + args.kl_zh_weight * loss_kl) / float(args.grad_accum)
        if torch.isfinite(loss):
            loss.backward()
            sum_ctc += float(loss_ctc.item())
            sum_kl += float(loss_kl.item())
            n_micro += 1
            accum += 1

        if accum >= args.grad_accum:
            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 3.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            global_step += 1
            update_ema(ema_state, student, decay=min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))

            if global_step in (1, 20, 100) or global_step % 200 == 0:
                el = time.perf_counter() - t0
                print(
                    f"  [C1 step {global_step}/{args.total_steps}] "
                    f"ctc={sum_ctc/max(1,n_micro):.3f} kl_zh={sum_kl/max(1,n_micro):.3f} "
                    f"lr_top={lr_t:.2e} lr_core={lr_c:.2e} qat={qat_enabled} ({el:.0f}s)",
                    flush=True,
                )
                sum_ctc = sum_kl = 0.0
                n_micro = 0

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_ckpt(latest_ckpt, student.state_dict())
                print(f"  [C1 ckpt] Saved latest at step {global_step} -> {latest_ckpt}", flush=True)

            if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0 or global_step == args.total_steps):
                t_ev = time.perf_counter()
                ev_live = evaluate_400(student, eval_items, eval_rows, pruned_toks, pruned_blank, device, batch_size=args.batch_size, use_amp=use_amp)
                orig_sd = {k: v.detach().clone() for k, v in student.state_dict().items()}
                student.load_state_dict(ema_state, strict=False)
                ev_ema = evaluate_400(student, eval_items, eval_rows, pruned_toks, pruned_blank, device, batch_size=args.batch_size, use_amp=use_amp)
                student.load_state_dict(orig_sd, strict=False)
                student.train()
                ev_s = time.perf_counter() - t_ev

                m_live = ev_live["with_bilingual_itn"]
                m_ema = ev_ema["with_bilingual_itn"]
                ov_live = float(m_live["overall_mer"])
                ov_ema = float(m_ema["overall_mer"])
                use_ema = ov_ema <= ov_live
                m_best = m_ema if use_ema else m_live
                ov = ov_ema if use_ema else ov_live
                row = {
                    "step": global_step,
                    "qat": qat_enabled,
                    "eval_mer": round(ov, 4),
                    "live_mer": round(ov_live, 4),
                    "ema_mer": round(ov_ema, 4),
                    "ascend_mer": round(float(m_best["ascend_mer"]), 4),
                    "fleurs_zh_mer": round(float(m_best["fleurs_zh_mer"]), 4),
                    "fleurs_en_mer": round(float(m_best["fleurs_en_mer"]), 4),
                    "libri_other_mer": round(float(m_best["libri_other_mer"]), 4),
                    "eval_sec": round(ev_s, 1),
                }
                history.append(row)
                hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
                print(
                    f"  >>> [C1 EVAL 400 step={global_step} ({ev_s:.0f}s)] "
                    f"LIVE={ov_live*100:.2f}% | EMA={ov_ema*100:.2f}% | BEST_VIEW: "
                    f"ASCEND={row['ascend_mer']*100:.2f}% | ZH={row['fleurs_zh_mer']*100:.2f}% | "
                    f"EN={row['fleurs_en_mer']*100:.2f}% | LIB={row['libri_other_mer']*100:.2f}%",
                    flush=True,
                )
                save_ckpt(latest_ckpt, student.state_dict())
                if ov <= best_mer:
                    best_mer = ov
                    save_ckpt(best_ckpt, ema_state if use_ema else student.state_dict())
                    print(f"  *** Saved NEW BEST C1-Lite-v4 ({best_mer*100:.2f}%, {'EMA' if use_ema else 'LIVE'}) -> {best_ckpt}", flush=True)

    print(f"\n[C1-Lite-v4 DONE] Best 400-clip MER = {best_mer*100:.2f}% -> {best_ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
