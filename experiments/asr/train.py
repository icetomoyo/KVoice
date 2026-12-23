#!/usr/bin/env python3
"""Unified RTX 5080 BF16 trainer for Route A (From-Scratch Conformer-CTC) and Route B (Pruned Whisper-CTC)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from kvoice_asr.data import (  # noqa: E402
    AsrManifestDataset,
    assert_train_manifest_compliant,
    collate_asr_batch,
    load_jsonl,
)
from kvoice_asr.decode import greedy_decode_logits  # noqa: E402
from kvoice_asr.model_a import ConformerCtcModel, RouteAConfig  # noqa: E402
from kvoice_asr.model_b import RouteBConfig, WhisperEncoderCtcModel  # noqa: E402
from kvoice_asr.tokenizer import BilingualCtcTokenizer  # noqa: E402


def build_model(route: str, vocab_size: int, args: argparse.Namespace) -> tuple[nn.Module, dict[str, Any]]:
    if route == "a":
        cfg = RouteAConfig(
            vocab_size=vocab_size,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
        )
        return ConformerCtcModel(cfg), {"route": "a", "config": cfg.to_dict()}
    if route == "b":
        if args.no_pretrained:
            cfg = RouteBConfig(
                vocab_size=vocab_size,
                keep_layers=args.keep_layers,
                d_model=args.d_model if args.d_model != 384 else 768,
                num_heads=args.num_heads if args.num_heads != 6 else 12,
                ffn_dim=(args.d_model if args.d_model != 384 else 768) * 4,
                dropout=args.dropout,
            )
            return WhisperEncoderCtcModel(cfg), {"route": "b", "config": cfg.to_dict()}
        model = WhisperEncoderCtcModel.from_pretrained_whisper(
            vocab_size=vocab_size,
            base_model_id=args.base_model,
            keep_layers=args.keep_layers,
            dropout=args.dropout,
        )
        return model, {"route": "b", "config": model.cfg.to_dict()}
    raise ValueError(f"Unknown route: {route}")


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    tokenizer: BilingualCtcTokenizer,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    prompts: list[dict[str, Any]] = []
    preds: dict[str, dict[str, Any]] = {}

    for batch in loader:
        mels = batch["mels"].to(device, non_blocking=True)
        mel_lens = batch["mel_lens"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(mels, mel_lens)
        out_lens = model.output_lengths(mel_lens).cpu().numpy()
        hyps = greedy_decode_logits(logits.float().cpu().numpy(), tokenizer, lengths=out_lens)
        for pid, text, cat, hyp in zip(batch["ids"], batch["texts"], batch["categories"], hyps):
            prompts.append({"id": pid, "category": cat, "text": text, "terms": []})
            preds[pid] = {"id": pid, "hyp": hyp}

    return score_asr.score_predictions(prompts, preds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Route A or Route B KVoice ASR PoC")
    parser.add_argument("--route", choices=["a", "b"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-snapshots", action="store_true")
    parser.add_argument("--max-synthetic-ratio", type=float, default=0.25)

    # Route A overrides
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Route B overrides
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--keep-layers", type=int, default=8)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=1)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_records = load_jsonl(args.data_dir / "train.jsonl")
    eval_records = load_jsonl(args.data_dir / "eval.jsonl")

    # Mandatory DATA_POLICY compliance gate before training!
    gate = assert_train_manifest_compliant(
        train_records,
        require_snapshots=args.require_snapshots,
        max_synthetic_ratio=args.max_synthetic_ratio,
    )
    print(f"[compliance] PASS ({gate.checked_records} records, synth={gate.synthetic_ratio:.1%})")

    tokenizer = BilingualCtcTokenizer.load(args.data_dir / "vocab.json")
    train_ds = AsrManifestDataset(
        train_records, tokenizer, data_root=args.data_dir, augment=True, seed=args.seed
    )
    eval_ds = AsrManifestDataset(
        eval_records, tokenizer, data_root=args.data_dir, augment=False, seed=args.seed
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_asr_batch,
        pin_memory=(device.type == "cuda"),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_asr_batch,
    )

    model, meta = build_model(args.route, tokenizer.vocab_size, args)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] route={args.route} params={n_params / 1e6:.2f}M device={device}")

    lr = args.lr if args.lr is not None else (5e-4 if args.route == "a" else 2e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    total_steps = max(1, (len(train_loader) // max(1, args.grad_accum)) * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)

    run_dir = ASR_DIR / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_mer = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        # Optional warmup freeze for Route B encoder during epoch 1 so CTC head stabilizes first
        if args.route == "b" and not args.no_pretrained:
            freeze = epoch <= args.freeze_encoder_epochs
            for name, p in model.named_parameters():
                if not name.startswith(("adapter_", "ctc_head")):
                    p.requires_grad = not freeze

        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            mels = batch["mels"].to(device, non_blocking=True)
            mel_lens = batch["mel_lens"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lens"].to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits = model(mels, mel_lens)  # (B, T_out, V)
                log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T_out, B, V)
                out_lens = model.output_lengths(mel_lens)
                loss = ctc_loss_fn(log_probs, targets, out_lens, target_lens) / args.grad_accum

            if torch.isfinite(loss):
                loss.backward()
                running_loss += float(loss.item() * args.grad_accum)
                n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(1, n_batches)
        eval_report = evaluate_model(model, eval_loader, tokenizer, device)
        mer = eval_report["overall"]["mer"]
        mer_val = float(mer) if mer is not None else 1.0
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "eval_mer": mer_val,
            "eval_zh_cer": eval_report["overall"]["zh_cer"],
            "eval_en_wer": eval_report["overall"]["en_wer"],
            "per_category": eval_report["per_category"],
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(row)
        print(
            f"[epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} "
            f"MER={mer_val:.4f} ZH_CER={row['eval_zh_cer']} EN_WER={row['eval_en_wer']} "
            f"({elapsed:.1f}s)",
            flush=True,
        )

        if mer_val <= best_mer:
            best_mer = mer_val
            torch.save(
                {
                    "meta": meta,
                    "vocab_path": str(args.data_dir / "vocab.json"),
                    "vocab_tokens": tokenizer.tokens,
                    "vocab_en_merges": [list(p) for p in tokenizer.en_merges],
                    "epoch": epoch,
                    "best_mer": best_mer,
                    "eval_report": eval_report,
                    "state_dict": model.state_dict(),
                },
                run_dir / "best.pt",
            )

        (run_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"[done] Best MER={best_mer:.4f} saved to {run_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
