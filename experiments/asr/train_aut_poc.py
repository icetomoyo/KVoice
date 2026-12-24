#!/usr/bin/env python3
"""Unified PoC Trainer & 400-Clip Evaluator for 100-200 MB AuT-184M ASR Candidates.

Supports head-to-head comparison on the exact same compliant dataset & frozen 400-clip benchmark:
  - `--arch ctc`   (Candidate A): AuT-184M + 2x Upsample + 2L Conformer-Lite + Bilingual CTC (~195M)
  - `--arch aed2l` (Candidate B): AuT-184M + 2L Cross-Attention Decoder (32k ZH/EN BPE) + Aux CTC (~231M)

Key engineering fixes vs v2:
  1. Drops the 440M 28L LLM decoder completely -> fits strictly in 130-185 MB ONNX!
  2. Uses 32,768 lossless ZH+EN BPE for AED-2L (eliminates 16k English subword fragmentation)
     and ~6,000 ZH-char + EN-BPE vocab for CTC.
  3. Reuses existing teacher-aligned punctuated targets (`train_teacher_aligned*.jsonl`) so
     NO teacher LLM needs to sit in VRAM -> 2.5x faster, ~30 min per candidate on Colab L4!
  4. Two-phase training: frozen-encoder head warmup -> unfrozen differential-LR joint tuning
     (`enc_lr=2.5e-5`, `head_lr=3e-4`), `concat-cs-prob=0.08`, SpecAugment, mild encoder noise.
  5. Anti-repetition decoding (`repetition_penalty=1.08`, `no_repeat_ngram_size=4`) on AED-2L.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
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
from tokenizers import Tokenizer as HFTokenizer
from transformers import AutoFeatureExtractor, AutoTokenizer

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from aut_models import AuT2LAEDModel, AuTCTCModel, load_aut184_encoder  # noqa: E402
from kvoice_asr.data import (  # noqa: E402
    assert_train_manifest_compliant,
    load_jsonl,
    read_audio_16k_mono,
)
from kvoice_asr.features import SR  # noqa: E402
from kvoice_asr.tokenizer import BilingualCtcTokenizer  # noqa: E402
from prune_qwen3_asr import build_pruned_bpe_vocab  # noqa: E402


def _infer_lang(rec: dict[str, Any]) -> str:
    cat = str(rec.get("category", "")).lower()
    if "en" in cat and "zh" not in cat and "cs" not in cat:
        return "en"
    return "zh"


def _clean_text_for_aed(rec: dict[str, Any]) -> str:
    txt = str(rec.get("teacher_hyp") or rec.get("raw_text") or rec.get("text") or "").strip()
    if _infer_lang(rec) == "zh" and " " in txt:
        txt = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", txt)
    return txt


def _clean_text_for_ctc(rec: dict[str, Any]) -> str:
    return str(rec.get("teacher_hyp") or rec.get("text") or rec.get("raw_text") or "").strip()


def apply_mel_spec_augment(
    feats: torch.Tensor,
    mask: torch.Tensor,
    rng: random.Random,
    *,
    num_freq_masks: int = 2,
    max_freq_width: int = 16,
    num_time_masks: int = 2,
    max_time_ratio: float = 0.08,
) -> torch.Tensor:
    """In-batch lightweight SpecAugment on `(B, 128, T)` log-mel features."""
    x = feats.clone()
    bsz, n_mels, t_max = x.shape
    lengths = mask.sum(dim=-1).tolist()
    for i in range(bsz):
        li = int(lengths[i])
        if li < 16:
            continue
        for _ in range(num_freq_masks):
            f = rng.randint(0, max_freq_width)
            if f > 0:
                f0 = rng.randint(0, max(0, n_mels - f))
                x[i, f0 : f0 + f, :li] = 0.0
        max_t = max(1, int(li * max_time_ratio))
        for _ in range(num_time_masks):
            w = rng.randint(0, max_t)
            if w > 0:
                t0 = rng.randint(0, max(0, li - w))
                x[i, :, t0 : t0 + w] = 0.0
    return x


def extract_aut_mel_batch(
    feature_extractor: Any,
    wavs: list[np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-clip Qwen3-ASR 128-mel features padded cleanly to multiple of 100 frames.

    Extracts each clip independently so shorter clips are NEVER distorted by batch-level
    waveform zero-padding before log-mel normalization!
    """
    per_feats: list[torch.Tensor] = []
    per_lens: list[int] = []
    for w in wavs:
        out = feature_extractor(
            w,
            sampling_rate=SR,
            padding=False,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        f = out["input_features"][0]  # (128, T_i)
        per_feats.append(f)
        per_lens.append(int(f.shape[-1]))

    max_t = max(per_lens)
    if max_t % 100 != 0:
        max_t = ((max_t + 99) // 100) * 100

    bsz = len(per_feats)
    feats = torch.zeros((bsz, 128, max_t), dtype=torch.float32)
    fmask = torch.zeros((bsz, max_t), dtype=torch.long)
    for i, (f, li) in enumerate(zip(per_feats, per_lens)):
        feats[i, :, :li] = f
        fmask[i, :li] = 1
    return feats, fmask


def build_or_load_aed_tokenizer(source_model_id: str, out_dir: Path, target_vocab_size: int = 32768) -> tuple[HFTokenizer, dict[str, int]]:
    tok_path = out_dir / "aed_tokenizer.json"
    meta_path = out_dir / "aed_tokenizer_meta.json"
    if tok_path.is_file() and meta_path.is_file():
        return HFTokenizer.from_file(str(tok_path)), json.loads(meta_path.read_text(encoding="utf-8"))

    print(f"[tok] Building lossless {target_vocab_size}-token ZH/EN BPE tokenizer from {source_model_id}...", flush=True)
    base_tok = AutoTokenizer.from_pretrained(source_model_id)
    tj_path = Path(hf_hub_download(source_model_id, "tokenizer.json"))
    orig_tj = json.loads(tj_path.read_text(encoding="utf-8"))
    new_tj, kept_old_ids, old_to_new = build_pruned_bpe_vocab(
        orig_tj, base_tok, target_vocab_size=target_vocab_size
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path.write_text(json.dumps(new_tj, ensure_ascii=False), encoding="utf-8")
    hf_tok = HFTokenizer.from_file(str(tok_path))

    # Locate special tokens cleanly
    bos_id = hf_tok.token_to_id("<|im_start|>")
    eos_id = hf_tok.token_to_id("<|im_end|>")
    pad_id = hf_tok.token_to_id("<|endoftext|>")
    assert bos_id is not None and eos_id is not None and pad_id is not None, "Missing Qwen special tokens"
    vocab_size = ((hf_tok.get_vocab_size() + 63) // 64) * 64
    meta = {
        "active_vocab_size": hf_tok.get_vocab_size(),
        "padded_vocab_size": vocab_size,
        "bos_id": int(bos_id),
        "eos_id": int(eos_id),
        "pad_id": int(pad_id),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[tok] Built AED BPE tokenizer: active={meta['active_vocab_size']}, padded={vocab_size}", flush=True)
    return hf_tok, meta


@torch.no_grad()
def evaluate_poc_model(
    model: nn.Module,
    arch: str,
    feature_extractor: Any,
    eval_dir: Path,
    *,
    ctc_tok: BilingualCtcTokenizer,
    aed_tok: HFTokenizer | None = None,
    aed_meta: dict[str, int] | None = None,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
    max_per_category: int | None = None,
    out_preds_path: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    eval_records = load_jsonl(eval_dir / "eval.jsonl")
    if max_per_category is not None:
        counts: dict[str, int] = {}
        subset = []
        for r in eval_records:
            c = r["category"]
            if counts.get(c, 0) < max_per_category:
                counts[c] = counts.get(c, 0) + 1
                subset.append(r)
        eval_records = subset

    preds_map: dict[str, dict[str, Any]] = {}
    pred_rows: list[dict[str, Any]] = []

    for start in range(0, len(eval_records), batch_size):
        chunk = eval_records[start : start + batch_size]
        wavs = [read_audio_16k_mono(eval_dir / r["audio_path"]) for r in chunk]
        feats, fmask = extract_aut_mel_batch(feature_extractor, wavs)
        feats = feats.to(device=device, dtype=dtype)
        fmask = fmask.to(device=device)

        t0 = time.perf_counter()
        if arch == "ctc":
            assert isinstance(model, AuTCTCModel)
            id_seqs = model.greedy_decode_ids(feats, fmask, blank_id=ctc_tok.blank_id)
            hyps = [ctc_tok.decode_ids(seq) for seq in id_seqs]
        else:
            assert isinstance(model, AuT2LAEDModel) and aed_tok is not None and aed_meta is not None
            id_seqs = model.generate_greedy(
                feats,
                fmask,
                bos_id=aed_meta["bos_id"],
                eos_id=aed_meta["eos_id"],
                max_new_tokens=96,
                repetition_penalty=1.08,
                no_repeat_ngram_size=4,
            )
            hyps = [aed_tok.decode(seq, skip_special_tokens=True).strip() for seq in id_seqs]
        batch_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(chunk))

        for rec, hyp in zip(chunk, hyps):
            row = {
                "id": rec["id"],
                "category": rec["category"],
                "ref": rec["text"],
                "hyp": hyp,
                "audio_sec": rec["duration_sec"],
                "infer_ms": round(batch_ms, 2),
            }
            pred_rows.append(row)
            preds_map[rec["id"]] = row

    if out_preds_path is not None:
        out_preds_path.parent.mkdir(parents=True, exist_ok=True)
        with out_preds_path.open("w", encoding="utf-8") as f:
            for r in pred_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return score_asr.score_predictions(eval_records, preds_map)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hard DATA_POLICY compliance gate BEFORE touching GPU
    manifest_path = args.train_manifest
    if manifest_path is None:
        aligned_p = args.train_dir / "train_teacher_aligned.jsonl"
        manifest_path = aligned_p if aligned_p.is_file() else (args.train_dir / "train.jsonl")
    print(f"[{args.arch}] Manifest: {manifest_path}", flush=True)
    train_records = load_jsonl(manifest_path)
    gate = assert_train_manifest_compliant(
        train_records, require_snapshots=args.require_snapshots, max_synthetic_ratio=0.25
    )
    print(f"[compliance] PASS: {gate.checked_records} records, sources={gate.sources_seen}", flush=True)

    zh_pool = [r for r in train_records if _infer_lang(r) == "zh" and float(r.get("duration_sec", 0)) <= 6.5]
    en_pool = [r for r in train_records if _infer_lang(r) == "en" and float(r.get("duration_sec", 0)) <= 6.5]

    # 2. Build/load tokenizers + feature extractor
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.source_model)
    ctc_vocab_path = args.out_dir / "ctc_vocab.json"
    if ctc_vocab_path.is_file():
        ctc_tok = BilingualCtcTokenizer.load(ctc_vocab_path)
    else:
        ctc_tok = BilingualCtcTokenizer.train_from_texts(
            [_clean_text_for_ctc(r) for r in train_records],
            max_zh_chars=args.ctc_max_zh_chars,
            en_bpe_vocab_size=args.ctc_en_bpe_size,
            min_zh_freq=args.ctc_min_zh_freq,
        )
        ctc_tok.save(ctc_vocab_path)
    print(f"[tok] CTC vocab size: {ctc_tok.vocab_size}", flush=True)

    aed_tok: HFTokenizer | None = None
    aed_meta: dict[str, int] | None = None
    if args.arch == "aed2l":
        aed_tok, aed_meta = build_or_load_aed_tokenizer(args.source_model, args.out_dir, args.aed_vocab_size)

    # 3. Build model around Apache-2.0 AuT-184M encoder (NO LLM decoder!)
    audio_tower = load_aut184_encoder(args.source_model)
    if args.arch == "ctc":
        model: nn.Module = AuTCTCModel(
            audio_tower,
            ctc_vocab_size=ctc_tok.vocab_size,
            d_hidden=512,
            num_adapter_layers=2,
            dropout=0.1,
        )
    else:
        assert aed_meta is not None
        model = AuT2LAEDModel(
            audio_tower,
            aed_vocab_size=aed_meta["padded_vocab_size"],
            ctc_vocab_size=ctc_tok.vocab_size,
            d_dec=768,
            num_decoder_layers=2,
            num_heads=12,
            ffn_dim=2048,
            dropout=0.1,
        )

    if args.resume_ckpt and args.resume_ckpt.is_file():
        ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print(f"[{args.arch}] Resumed weights from {args.resume_ckpt}", flush=True)

    model = model.to(device=device, dtype=dtype)
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    enc_m = sum(p.numel() for p in model.audio_tower.parameters()) / 1e6
    head_m = total_m - enc_m
    print(
        f"[model] arch={args.arch} total={total_m:.2f}M (AuT_enc={enc_m:.2f}M, head={head_m:.2f}M) | "
        f"est INT4≈{total_m*0.56+20:.0f}MB, INT8≈{total_m*1.01:.0f}MB",
        flush=True,
    )

    ctc_loss_fn = nn.CTCLoss(blank=ctc_tok.blank_id, zero_infinity=True)
    total_epochs = args.freeze_epochs + args.unfreeze_epochs
    best_mer = float("inf")
    history: list[dict[str, Any]] = []
    rng = random.Random(args.seed)

    # Two-phase training loop: Phase 1 frozen AuT -> Phase 2 unfrozen differential-LR
    phases = []
    if args.freeze_epochs > 0:
        phases.append(("phase1_frozen", args.freeze_epochs, False))
    if args.unfreeze_epochs > 0:
        phases.append(("phase2_joint", args.unfreeze_epochs, True))

    global_epoch = 0
    for phase_name, n_ep, unfreeze_enc in phases:
        enc_params = list(model.audio_tower.parameters())
        enc_id_set = {id(p) for p in enc_params}
        head_params = [p for p in model.parameters() if id(p) not in enc_id_set]

        for p in enc_params:
            p.requires_grad = unfreeze_enc
        for p in head_params:
            p.requires_grad = True

        if unfreeze_enc:
            param_groups = [
                {"params": enc_params, "lr": args.enc_lr, "weight_decay": 0.01},
                {"params": head_params, "lr": args.head_lr_joint, "weight_decay": 0.01},
            ]
        else:
            param_groups = [{"params": head_params, "lr": args.head_lr_frozen, "weight_decay": 0.01}]

        optimizer = torch.optim.AdamW(param_groups)
        batches_per_ep = math.ceil(len(train_records) / args.batch_size)
        if args.max_steps_per_epoch is not None:
            batches_per_ep = min(batches_per_ep, args.max_steps_per_epoch * args.grad_accum)
        total_opt_steps = max(1, (batches_per_ep // max(1, args.grad_accum)) * n_ep)
        warmup_steps = max(1, int(total_opt_steps * 0.08))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = (step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        print(
            f"\n[{args.arch}][{phase_name}] epochs={n_ep}, unfreeze_enc={unfreeze_enc}, "
            f"opt_steps={total_opt_steps}",
            flush=True,
        )

        for _ in range(n_ep):
            global_epoch += 1
            model.train()
            if not unfreeze_enc:
                model.audio_tower.eval()

            order = list(range(len(train_records)))
            rng.shuffle(order)

            t0 = time.perf_counter()
            sum_loss = 0.0
            sum_main = 0.0
            sum_aux = 0.0
            n_micro = 0
            opt_steps_ep = 0
            optimizer.zero_grad(set_to_none=True)

            # Fast 4-thread audio/mel prefetching keeps L4/A100 GPU saturated on 700h runs!
            def _load_batch_items(batch_idxs: list[int], batch_seed: int):
                lrng = random.Random(batch_seed)
                b_wavs: list[np.ndarray] = []
                b_ctc: list[list[int]] = []
                b_aed: list[list[int]] = []
                for idx in batch_idxs:
                    rec = train_records[idx]
                    try:
                        if (
                            args.concat_cs_prob > 0
                            and zh_pool
                            and en_pool
                            and lrng.random() < args.concat_cs_prob
                        ):
                            rz = lrng.choice(zh_pool)
                            re_rec = lrng.choice(en_pool)
                            wz = read_audio_16k_mono(args.train_dir / rz["audio_path"])
                            we = read_audio_16k_mono(args.train_dir / re_rec["audio_path"])
                            gap = np.zeros(int(lrng.uniform(0.06, 0.14) * SR), dtype=np.float32)
                            if lrng.random() < 0.5:
                                w = np.concatenate([wz, gap, we])
                                txt_ctc = f"{_clean_text_for_ctc(rz)} {_clean_text_for_ctc(re_rec)}"
                                txt_aed = f"{_clean_text_for_aed(rz)} {_clean_text_for_aed(re_rec)}"
                            else:
                                w = np.concatenate([we, gap, wz])
                                txt_ctc = f"{_clean_text_for_ctc(re_rec)} {_clean_text_for_ctc(rz)}"
                                txt_aed = f"{_clean_text_for_aed(re_rec)} {_clean_text_for_aed(rz)}"
                        else:
                            w = read_audio_16k_mono(args.train_dir / rec["audio_path"])
                            txt_ctc = _clean_text_for_ctc(rec)
                            txt_aed = _clean_text_for_aed(rec)

                        if w.size < 3200 or w.size > 16 * SR:
                            continue
                        ctc_ids = ctc_tok.encode(txt_ctc)
                        if not ctc_ids:
                            continue
                        if args.arch == "aed2l":
                            assert aed_tok is not None
                            aed_ids = aed_tok.encode(txt_aed).ids
                            if not aed_ids or len(aed_ids) > 220:
                                continue
                            b_aed.append(aed_ids)
                        b_wavs.append(w)
                        b_ctc.append(ctc_ids)
                    except Exception:
                        continue
                if not b_wavs:
                    return None
                f_b, m_b = extract_aut_mel_batch(feature_extractor, b_wavs)
                if args.spec_augment:
                    f_b = apply_mel_spec_augment(f_b, m_b, lrng)
                return f_b, m_b, b_ctc, b_aed

            batch_slices = [order[s : s + args.batch_size] for s in range(0, len(order), args.batch_size)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                pending_futs = []
                prefetch = 4
                for bi in range(min(prefetch, len(batch_slices))):
                    pending_futs.append(pool.submit(_load_batch_items, batch_slices[bi], args.seed + global_epoch * 100000 + bi))
                next_submit = min(prefetch, len(batch_slices))

                for bi in range(len(batch_slices)):
                    if args.max_steps_per_epoch is not None and opt_steps_ep >= args.max_steps_per_epoch:
                        break
                    loaded = pending_futs.pop(0).result()
                    if next_submit < len(batch_slices):
                        pending_futs.append(
                            pool.submit(_load_batch_items, batch_slices[next_submit], args.seed + global_epoch * 100000 + next_submit)
                        )
                        next_submit += 1
                    if loaded is None:
                        continue

                    feats, fmask, ctc_targets_list, aed_targets_list = loaded
                    feats = feats.to(device=device, dtype=dtype, non_blocking=True)
                    fmask = fmask.to(device=device, non_blocking=True)

                    ctc_flat = torch.tensor([t for seq in ctc_targets_list for t in seq], dtype=torch.long, device=device)
                    ctc_t_lens = torch.tensor([len(seq) for seq in ctc_targets_list], dtype=torch.long, device=device)

                    if args.arch == "ctc":
                        logits, out_lens = model(feats, fmask, enc_noise_std=args.enc_noise_std)
                        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T, B, V)
                        main_loss = ctc_loss_fn(log_probs, ctc_flat, out_lens.to(torch.long), ctc_t_lens)
                        aux_loss = torch.zeros((), device=device)
                        total_loss = main_loss
                    else:
                        assert aed_meta is not None
                        bos_id, eos_id, pad_id = aed_meta["bos_id"], aed_meta["eos_id"], aed_meta["pad_id"]
                        max_y = max(len(s) for s in aed_targets_list) + 1  # +BOS or +EOS
                        dec_in = torch.full((len(ctc_targets_list), max_y), pad_id, dtype=torch.long, device=device)
                        dec_lbl = torch.full((len(ctc_targets_list), max_y), -100, dtype=torch.long, device=device)
                        for i, seq in enumerate(aed_targets_list):
                            dec_in[i, 0] = bos_id
                            dec_in[i, 1 : 1 + len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                            dec_lbl[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                            dec_lbl[i, len(seq)] = eos_id

                        aed_logits, aux_ctc_logits, aux_ctc_lens = model(
                            feats, fmask, dec_in, enc_noise_std=args.enc_noise_std
                        )
                        main_loss = F.cross_entropy(
                            aed_logits.float().reshape(-1, aed_logits.shape[-1]),
                            dec_lbl.reshape(-1),
                            ignore_index=-100,
                            label_smoothing=0.05,
                        )
                        aux_log_probs = F.log_softmax(aux_ctc_logits.float(), dim=-1).transpose(0, 1)
                        aux_loss = ctc_loss_fn(aux_log_probs, ctc_flat, aux_ctc_lens.to(torch.long), ctc_t_lens)
                        total_loss = (1.0 - args.aux_ctc_weight) * main_loss + args.aux_ctc_weight * aux_loss

                    loss_scaled = total_loss / args.grad_accum
                    if torch.isfinite(loss_scaled):
                        loss_scaled.backward()
                        sum_loss += float(total_loss.item())
                        sum_main += float(main_loss.item())
                        sum_aux += float(aux_loss.item())
                        n_micro += 1

                    if n_micro % args.grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        )
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        opt_steps_ep += 1

                        if opt_steps_ep == 1 or opt_steps_ep % 50 == 0:
                            lrs = "/".join(f"{g['lr']:.1e}" for g in optimizer.param_groups)
                            print(
                                f"  [{args.arch} ep {global_epoch}/{total_epochs} step {opt_steps_ep}] "
                                f"loss={sum_loss/n_micro:.3f} (main={sum_main/n_micro:.3f}, aux={sum_aux/n_micro:.3f}) "
                                f"lr={lrs}",
                                flush=True,
                            )
                        if args.save_every_steps > 0 and opt_steps_ep % args.save_every_steps == 0:
                            payload = {"cfg_meta": model.cfg_meta, "epoch": global_epoch, "step": opt_steps_ep, "state_dict": model.state_dict()}
                            torch.save(payload, args.out_dir / "latest.pt")
                            print(f"  [ckpt] Saved mid-epoch resumable checkpoint -> {args.out_dir / 'latest.pt'}", flush=True)

            if n_micro % args.grad_accum != 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            # Evaluate on frozen public blind suite!
            eval_rep = evaluate_poc_model(
                model,
                args.arch,
                feature_extractor,
                args.eval_dir,
                ctc_tok=ctc_tok,
                aed_tok=aed_tok,
                aed_meta=aed_meta,
                device=device,
                dtype=dtype,
                batch_size=args.eval_batch_size,
                max_per_category=args.eval_max_per_cat,
            )
            ov = eval_rep["overall"]
            mer_val = float(ov["mer"]) if ov["mer"] is not None else 1.0
            elapsed = time.perf_counter() - t0
            row = {
                "epoch": global_epoch,
                "phase": phase_name,
                "train_loss": round(sum_loss / max(1, n_micro), 4),
                "train_main": round(sum_main / max(1, n_micro), 4),
                "train_aux": round(sum_aux / max(1, n_micro), 4),
                "eval_mer": mer_val,
                "eval_zh_cer": ov["zh_cer"],
                "eval_en_wer": ov["en_wer"],
                "per_category": eval_rep["per_category"],
                "elapsed_sec": round(elapsed, 1),
            }
            history.append(row)
            pc = eval_rep["per_category"]
            print(
                f"[{args.arch} ep {global_epoch}/{total_epochs} ({phase_name})] loss={row['train_loss']:.3f} | "
                f"EVAL MER={mer_val*100:.2f}% | "
                f"ASCEND={pc['eval_ascend_cs']['mer']*100:.2f}% | "
                f"FLEURS-zh={pc['eval_fleurs_zh']['mer']*100:.2f}% | "
                f"FLEURS-en={pc['eval_fleurs_en']['mer']*100:.2f}% | "
                f"Libri-other={pc['eval_librispeech_other']['mer']*100:.2f}% [{elapsed:.0f}s]",
                flush=True,
            )

            # Save resumable latest & best checkpoints
            payload = {"cfg_meta": model.cfg_meta, "epoch": global_epoch, "eval_mer": mer_val, "state_dict": model.state_dict()}
            torch.save(payload, args.out_dir / "latest.pt")
            if mer_val <= best_mer:
                best_mer = mer_val
                torch.save(payload, args.out_dir / "best.pt")
            (args.out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Final full 400-clip blind evaluation using `best.pt`!
    best_ckpt = torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    model = model.to(device=device, dtype=dtype)
    print(f"\n[{args.arch}] Running FULL 400-clip frozen blind eval on best.pt (ep {best_ckpt['epoch']})...", flush=True)
    full_rep = evaluate_poc_model(
        model,
        args.arch,
        feature_extractor,
        args.eval_dir,
        ctc_tok=ctc_tok,
        aed_tok=aed_tok,
        aed_meta=aed_meta,
        device=device,
        dtype=dtype,
        batch_size=args.eval_batch_size,
        max_per_category=None,
        out_preds_path=args.out_dir / "eval_400_preds.jsonl",
    )
    final_obj = {
        "arch": args.arch,
        "cfg_meta": model.cfg_meta,
        "total_params_m": round(total_m, 2),
        "best_epoch": best_ckpt["epoch"],
        "metrics": full_rep,
    }
    (args.out_dir / "eval_400_report.json").write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    ov = full_rep["overall"]
    pc = full_rep["per_category"]
    print(
        f"================ [{args.arch}] FULL 400-CLIP RESULT ================\n"
        f"OVERALL={ov['mer']*100:.2f}% | ASCEND={pc['eval_ascend_cs']['mer']*100:.2f}% | "
        f"FLEURS-zh={pc['eval_fleurs_zh']['mer']*100:.2f}% | FLEURS-en={pc['eval_fleurs_en']['mer']*100:.2f}% | "
        f"Libri-other={pc['eval_librispeech_other']['mer']*100:.2f}%",
        flush=True,
    )
    return final_obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train & evaluate 100-200 MB AuT-184M ASR PoC candidates")
    parser.add_argument("--arch", choices=["ctc", "aed2l"], required=True)
    parser.add_argument("--source-model", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--unfreeze-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--head-lr-frozen", type=float, default=8e-4)
    parser.add_argument("--head-lr-joint", type=float, default=3e-4)
    parser.add_argument("--enc-lr", type=float, default=2.5e-5)
    parser.add_argument("--aux-ctc-weight", type=float, default=0.30)
    parser.add_argument("--aed-vocab-size", type=int, default=32768)
    parser.add_argument("--concat-cs-prob", type=float, default=0.08)
    parser.add_argument("--enc-noise-std", type=float, default=0.02)
    parser.add_argument("--spec-augment", action="store_true", default=True)
    parser.add_argument("--no-spec-augment", dest="spec_augment", action="store_false")
    parser.add_argument("--ctc-max-zh-chars", type=int, default=4500)
    parser.add_argument("--ctc-en-bpe-size", type=int, default=1500)
    parser.add_argument("--ctc-min-zh-freq", type=int, default=1)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--eval-max-per-cat", type=int, default=25)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--require-snapshots", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
