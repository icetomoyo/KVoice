#!/usr/bin/env python3
"""BF16 Token-Aligned Knowledge Distillation Trainer for KVoice-ASR-Nano (RTX 5080).

Stage 1 (`--freeze-encoder`, default):
- Shares a single frozen 18L Audio Encoder pass between the 28L Apache-2.0 Teacher
  (`Qwen/Qwen3-ASR-0.6B-hf`) and the 6L Student (`KVoice-ASR-Nano`, 16,384 ZH/EN vocab).
- Computes EXACT token-aligned KL-divergence soft-target distillation loss on supervised
  assistant transcript tokens by slicing `teacher_logits[:, kept_old_ids]`, combined with
  hard Cross-Entropy loss:
      L = (1 - alpha_kl) * CE(student, y) + alpha_kl * T^2 * KL(softmax(z_t/T) || log_softmax(z_s/T))
- Dynamically creates FREE Zero-SA real-speech code-switching utterances (Concat-CS:
  real Mandarin + short pause + real English) so the 6L decoder masters ZH-EN switching!
- Evaluates periodically on the frozen 400-clip public benchmark (`FLEURS-zh`, `FLEURS-en`,
  `LibriSpeech test-other`, `CAiRE/ASCEND` code-switching) and tracks exact gap vs Cohere 2.0 Nano (8.24%).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from kvoice_asr.data import (  # noqa: E402
    assert_train_manifest_compliant,
    load_jsonl,
    read_audio_16k_mono,
)
from kvoice_asr.features import SR  # noqa: E402


def _pad_features_to_100(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if "input_features" in inputs and inputs["input_features"].shape[-1] % 100 != 0:
        rem = 100 - (inputs["input_features"].shape[-1] % 100)
        inputs["input_features"] = F.pad(inputs["input_features"], (0, rem))
        if "input_features_mask" in inputs:
            inputs["input_features_mask"] = F.pad(inputs["input_features_mask"], (0, rem))
    return inputs


def infer_language_tag(rec: dict[str, Any]) -> str:
    cat = str(rec.get("category", "")).lower()
    if "en" in cat and "zh" not in cat and "cs" not in cat:
        return "English"
    return "Chinese"


def format_target_text(rec: dict[str, Any], override_text: str | None = None, lang: str | None = None) -> str:
    # Prefer teacher-aligned punctuated target when available (eliminates CE/KL punctuation & EOS conflict!)
    if override_text is None and rec.get("teacher_raw_target"):
        return str(rec["teacher_raw_target"]).strip()
    lang_tag = lang or infer_language_tag(rec)
    # Prefer teacher_hyp or raw_text when available to retain natural punctuation and capitalization
    text = (
        override_text
        if override_text is not None
        else (rec.get("teacher_hyp") or rec.get("raw_text") or rec.get("text") or "")
    ).strip()
    # Remove FLEURS Mandarin inter-character spaces cleanly
    if lang_tag == "Chinese" and " " in text:
        import re
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return f"language {lang_tag}<asr_text>{text}<|im_end|>"


def prepare_single_training_example(
    processor: Any,
    wav: np.ndarray,
    target_str: str,
) -> dict[str, torch.Tensor]:
    """Build exact `(input_ids, labels, input_features, input_features_mask)` for one utterance."""
    messages = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
    prompt_inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_inputs = _pad_features_to_100(prompt_inputs)

    prompt_ids = prompt_inputs["input_ids"][0]  # (Lp,)
    target_ids = torch.tensor(
        processor.tokenizer.encode(target_str, add_special_tokens=False),
        dtype=torch.long,
    )
    if target_ids.numel() == 0:
        raise ValueError("Empty target_ids")

    full_ids = torch.cat([prompt_ids, target_ids], dim=0)
    labels = torch.full_like(full_ids, -100)
    labels[prompt_ids.numel() :] = target_ids

    return {
        "input_ids": full_ids,
        "labels": labels,
        "input_features": prompt_inputs["input_features"][0],        # (128, T_feat)
        "input_features_mask": prompt_inputs["input_features_mask"][0],  # (T_feat,)
    }


def collate_nano_batch(examples: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    bsz = len(examples)
    max_seq = max(ex["input_ids"].shape[0] for ex in examples)
    max_feat = max(ex["input_features"].shape[-1] for ex in examples)
    if max_feat % 100 != 0:
        max_feat = ((max_feat + 99) // 100) * 100

    input_ids = torch.full((bsz, max_seq), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long)
    labels = torch.full((bsz, max_seq), -100, dtype=torch.long)
    input_features = torch.zeros((bsz, 128, max_feat), dtype=torch.float32)
    input_features_mask = torch.zeros((bsz, max_feat), dtype=torch.long)

    for i, ex in enumerate(examples):
        L = ex["input_ids"].shape[0]
        Tf = ex["input_features"].shape[-1]
        input_ids[i, :L] = ex["input_ids"]
        attention_mask[i, :L] = 1
        labels[i, :L] = ex["labels"]
        input_features[i, :, :Tf] = ex["input_features"]
        input_features_mask[i, :Tf] = ex["input_features_mask"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "input_features": input_features,
        "input_features_mask": input_features_mask,
    }


def forward_decoder_with_shared_audio(
    asr_model: Qwen3ASRForConditionalGeneration,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    audio_embeds: torch.Tensor,
) -> torch.Tensor:
    """Run Qwen3ASR decoder using precomputed `audio_embeds` (exact mirror of Qwen3ASRModel.forward)."""
    inputs_embeds = asr_model.model.get_input_embeddings()(input_ids)
    special_audio_mask = asr_model.model.get_placeholder_mask(
        input_ids, inputs_embeds=inputs_embeds, audio_features=audio_embeds
    )
    inputs_embeds = inputs_embeds.masked_scatter(
        special_audio_mask, audio_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
    )
    dec_out = asr_model.model.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=False,
    )
    return asr_model.lm_head(dec_out.last_hidden_state)


@torch.no_grad()
def evaluate_nano_on_frozen(
    model: Qwen3ASRForConditionalGeneration,
    processor: Any,
    eval_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_per_category: int | None = None,
    max_new_tokens: int = 128,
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
    for rec in eval_records:
        wav = read_audio_16k_mono(eval_dir / rec["audio_path"])
        messages = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = _pad_features_to_100(inputs)
        inputs = {
            k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()
        }
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_ids = gen_ids[0, inputs["input_ids"].shape[1] :]
        raw_out = processor.decode(new_ids, skip_special_tokens=False)
        hyp = extract_transcript_text(raw_out)
        preds_map[rec["id"]] = {"id": rec["id"], "hyp": hyp}

    return score_asr.score_predictions(eval_records, preds_map)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill KVoice-ASR-Nano from Apache-2.0 Qwen3-ASR-0.6B-hf")
    parser.add_argument("--init-dir", type=Path, default=ASR_DIR / "runs" / "kvoice_asr_nano_init")
    parser.add_argument("--teacher-id", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--train-dir", type=Path, required=True, help="Directory with compliant train manifest & wavs")
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=None,
        help="Optional explicit manifest path (defaults to train_teacher_aligned.jsonl if present, else train.jsonl)",
    )
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "kvoice_asr_nano_s1")
    parser.add_argument("--save-every-steps", type=int, default=0, help="Optional mid-epoch checkpointing (ideal for Colab)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha-kl", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--concat-cs-prob", type=float, default=0.20, help="Prob of real ZH+EN concat code-switching")
    parser.add_argument("--unfreeze-encoder", action="store_true", help="Stage 2: unfreeze audio encoder too")
    parser.add_argument("--eval-max-per-cat", type=int, default=None, help="Cap eval clips/cat during intermediate epochs")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="Optional cap for fast smoke runs")
    parser.add_argument("--require-snapshots", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # 1. Hard DATA_POLICY compliance check before touching GPU!
    manifest_path = args.train_manifest
    if manifest_path is None:
        aligned_p = args.train_dir / "train_teacher_aligned.jsonl"
        manifest_path = aligned_p if aligned_p.is_file() else (args.train_dir / "train.jsonl")
    print(f"[data] Using training manifest: {manifest_path}", flush=True)
    train_records = load_jsonl(manifest_path)
    gate = assert_train_manifest_compliant(
        train_records,
        require_snapshots=args.require_snapshots,
        max_synthetic_ratio=0.25,
    )
    print(f"[compliance] PASS: {gate.checked_records} train records, sources={gate.sources_seen}", flush=True)

    zh_pool = [r for r in train_records if infer_language_tag(r) == "Chinese" and float(r.get("duration_sec", 0)) <= 7.0]
    en_pool = [r for r in train_records if infer_language_tag(r) == "English" and float(r.get("duration_sec", 0)) <= 7.0]
    print(f"[data] total={len(train_records)}  zh_concat_pool={len(zh_pool)}  en_concat_pool={len(en_pool)}", flush=True)

    # 2. Load KVoice-ASR-Nano student + surgery ID map + Apache-2.0 Teacher
    meta = json.loads((args.init_dir / "nano_surgery_meta.json").read_text(encoding="utf-8"))
    kept_old_ids = torch.tensor(meta["kept_old_ids"], dtype=torch.long, device=device)
    active_vocab = len(meta["kept_old_ids"])
    padded_vocab = int(meta["padded_vocab_size"])

    # Pad ID map for any padding rows beyond active_vocab (never supervised, safe index 0)
    full_old_id_map = torch.zeros((padded_vocab,), dtype=torch.long, device=device)
    full_old_id_map[:active_vocab] = kept_old_ids

    processor = AutoProcessor.from_pretrained(args.init_dir)
    student = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.init_dir, dtype=dtype, use_kernels=False
    ).to(device)

    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.teacher_id, dtype=dtype, use_kernels=False
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    dec_layers = len(student.model.language_model.layers)
    if not args.unfreeze_encoder:
        for p in student.model.audio_tower.parameters():
            p.requires_grad = False
        print(f"[stage1] Audio Encoder FROZEN (shared forward with teacher); training {dec_layers}L Decoder + {padded_vocab} Vocab!", flush=True)
    else:
        print(f"[stage2] Audio Encoder UNFROZEN (end-to-end joint distillation, {dec_layers}L Decoder)!", flush=True)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    print(
        f"[params] student_total={sum(p.numel() for p in student.parameters())/1e6:.2f}M  "
        f"trainable={sum(p.numel() for p in trainable_params)/1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(train_records) / args.batch_size)
    if args.max_steps_per_epoch is not None:
        batches_per_epoch = min(batches_per_epoch, args.max_steps_per_epoch * args.grad_accum)
    total_opt_steps = max(1, (batches_per_epoch // max(1, args.grad_accum)) * args.epochs)
    warmup_steps = max(1, int(total_opt_steps * 0.06))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    pad_id = int(student.config.pad_token_id)
    T = float(args.temperature)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_mer = float("inf")
    history: list[dict[str, Any]] = []
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        student.train()
        if not args.unfreeze_encoder:
            student.model.audio_tower.eval()

        order = list(range(len(train_records)))
        rng.shuffle(order)

        t0 = time.perf_counter()
        sum_loss = 0.0
        sum_ce = 0.0
        sum_kl = 0.0
        n_steps = 0
        opt_steps_epoch = 0
        optimizer.zero_grad(set_to_none=True)

        for b_start in range(0, len(order), args.batch_size):
            if args.max_steps_per_epoch is not None and opt_steps_epoch >= args.max_steps_per_epoch:
                break

            batch_indices = order[b_start : b_start + args.batch_size]
            examples = []
            for idx in batch_indices:
                rec = train_records[idx]
                try:
                    # Optional real-speech ZH+EN concatenation code-switching augmentation!
                    if (
                        args.concat_cs_prob > 0
                        and zh_pool
                        and en_pool
                        and rng.random() < args.concat_cs_prob
                    ):
                        r_zh = rng.choice(zh_pool)
                        r_en = rng.choice(en_pool)
                        w_zh = read_audio_16k_mono(args.train_dir / r_zh["audio_path"])
                        w_en = read_audio_16k_mono(args.train_dir / r_en["audio_path"])
                        gap = np.zeros(int(rng.uniform(0.06, 0.16) * SR), dtype=np.float32)
                        t_zh = (r_zh.get("teacher_hyp") or r_zh.get("raw_text") or r_zh.get("text") or "").strip()
                        t_en = (r_en.get("teacher_hyp") or r_en.get("raw_text") or r_en.get("text") or "").strip()
                        if rng.random() < 0.5:
                            wav = np.concatenate([w_zh, gap, w_en])
                            target_str = format_target_text(r_zh, override_text=f"{t_zh} {t_en}", lang="Chinese")
                        else:
                            wav = np.concatenate([w_en, gap, w_zh])
                            target_str = format_target_text(r_zh, override_text=f"{t_en} {t_zh}", lang="Chinese")
                    else:
                        wav = read_audio_16k_mono(args.train_dir / rec["audio_path"])
                        target_str = format_target_text(rec)

                    if wav.size < 3200 or wav.size > 16 * SR:
                        continue
                    examples.append(prepare_single_training_example(processor, wav, target_str))
                except Exception:
                    continue

            if not examples:
                continue

            batch = collate_nano_batch(examples, pad_id=pad_id)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            input_features = batch["input_features"].to(device=device, dtype=dtype, non_blocking=True)
            input_features_mask = batch["input_features_mask"].to(device, non_blocking=True)

            # Shift for causal LM next-token prediction and check supervised positions early
            shift_labels = labels[:, 1:].contiguous()
            sup_mask = shift_labels != -100
            if not sup_mask.any():
                continue

            # Teacher forward (no_grad): compute shared audio_embeds + exact aligned target logits,
            # then immediately drop full (B, L, 151936) teacher logits tensor to save ~1-1.5 GB VRAM!
            with torch.no_grad():
                teacher_audio = teacher.model.get_audio_features(
                    input_features, input_features_mask, return_dict=True
                ).pooler_output
                teacher_input_ids = full_old_id_map[input_ids]
                teacher_logits_full = forward_decoder_with_shared_audio(
                    teacher, teacher_input_ids, attention_mask, teacher_audio
                )
                t_sup = teacher_logits_full[:, :-1, :][sup_mask][:, kept_old_ids].float()
                del teacher_logits_full

            # Student forward
            if not args.unfreeze_encoder:
                student_logits_full = forward_decoder_with_shared_audio(
                    student, input_ids, attention_mask, teacher_audio
                )
            else:
                student_audio = student.model.get_audio_features(
                    input_features, input_features_mask, return_dict=True
                ).pooler_output
                student_logits_full = forward_decoder_with_shared_audio(
                    student, input_ids, attention_mask, student_audio
                )

            s_sup = student_logits_full[:, :-1, :][sup_mask][:, :active_vocab].float()  # (N_sup, active_vocab)
            y_sup = shift_labels[sup_mask]                                              # (N_sup,)

            ce_loss = F.cross_entropy(s_sup, y_sup)
            kl_loss = F.kl_div(
                F.log_softmax(s_sup / T, dim=-1),
                F.softmax(t_sup / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)

            loss = ((1.0 - args.alpha_kl) * ce_loss + args.alpha_kl * kl_loss) / args.grad_accum
            if torch.isfinite(loss):
                loss.backward()
                sum_loss += float(loss.item() * args.grad_accum)
                sum_ce += float(ce_loss.item())
                sum_kl += float(kl_loss.item())
                n_steps += 1

            if n_steps % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps_epoch += 1

                if opt_steps_epoch == 1 or opt_steps_epoch % 25 == 0:
                    print(
                        f"  [ep {epoch} step {opt_steps_epoch}] loss={sum_loss/n_steps:.3f} "
                        f"(ce={sum_ce/n_steps:.3f}, kl={sum_kl/n_steps:.3f}) "
                        f"lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                if args.save_every_steps > 0 and opt_steps_epoch % args.save_every_steps == 0:
                    ckpt_dir = args.out_dir / "latest"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    student.save_pretrained(ckpt_dir, safe_serialization=True)
                    processor.save_pretrained(ckpt_dir)
                    for fname in ("tokenizer.json", "tokenizer_config.json", "nano_surgery_meta.json"):
                        src = args.init_dir / fname
                        if src.is_file():
                            (ckpt_dir / fname).write_bytes(src.read_bytes())
                    print(f"  [ckpt] Saved resumable checkpoint -> {ckpt_dir}", flush=True)

        # Flush remaining accumulated grads
        if n_steps % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        # Evaluate on frozen public multi-env benchmark!
        eval_report = evaluate_nano_on_frozen(
            student,
            processor,
            args.eval_dir,
            device=device,
            dtype=dtype,
            max_per_category=args.eval_max_per_cat,
            max_new_tokens=80,
        )
        ov = eval_report["overall"]
        mer_val = float(ov["mer"]) if ov["mer"] is not None else 1.0
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(sum_loss / max(1, n_steps), 4),
            "train_ce": round(sum_ce / max(1, n_steps), 4),
            "train_kl": round(sum_kl / max(1, n_steps), 4),
            "eval_mer": mer_val,
            "eval_zh_cer": ov["zh_cer"],
            "eval_en_wer": ov["en_wer"],
            "per_category": eval_report["per_category"],
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(row)
        print(
            f"[epoch {epoch}/{args.epochs}] loss={row['train_loss']:.3f} "
            f"(ce={row['train_ce']:.3f}, kl={row['train_kl']:.3f}) | "
            f"EVAL MER={mer_val:.4f} (ZH={ov['zh_cer']}, EN={ov['en_wer']}) "
            f"[{elapsed:.1f}s]",
            flush=True,
        )
        for cat, st in eval_report["per_category"].items():
            print(f"    [{cat}] MER={st.get('mer')}", flush=True)

        if mer_val <= best_mer:
            best_mer = mer_val
            best_dir = args.out_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(best_dir, safe_serialization=True)
            processor.save_pretrained(best_dir)
            # Copy pruned tokenizer.json & surgery meta cleanly
            for fname in ("tokenizer.json", "tokenizer_config.json", "nano_surgery_meta.json"):
                src = args.init_dir / fname
                if src.is_file():
                    (best_dir / fname).write_bytes(src.read_bytes())

        (args.out_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"[done] KVoice-ASR-Nano best MER={best_mer:.4f} saved to {args.out_dir / 'best'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
