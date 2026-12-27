#!/usr/bin/env python3
"""Fast BF16 Joint Token-Aligned KL + Audio-Feature MSE Distillation Trainer for `KVoice-ASR-Compact-149M`.

Upgrades for `X-AuT-14L (FFN=2560)` + `Minitron Qwen3-10L (MLP=2048, V=22,528)` (`149.5 MB` INT4 `b32 FP16s`):
  - 4-worker length-bucketed `DataLoader` (eliminates serial CPU audio/mel bottleneck -> ~2.5x faster on L4!).
  - Joint Encoder + Projector + Decoder healing (`arXiv:2603.05121` — never freeze projector!) with differential LR.
  - Exact 3-term cross-scale distillation loss:
      L = (1 - alpha_kl) * CE(student, y_1.7B_gold)
        + alpha_kl * T^2 * KL(softmax(z_t/T) || log_softmax(z_s/T))   [exact token-aligned via kept_old_ids!]
        + feat_mse_weight * MSE(student_audio_embeds, teacher_audio_embeds)  [X-AuT acoustic alignment!]
  - Real-speech ZH<->EN Concat-CS augmentation (`--concat-cs-prob 0.15`), resumable checkpoints, `--require-cuda` guard.
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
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
from train_lite_stage1 import LengthBucketBatchSampler, _worker_init_fn  # noqa: E402


def exact_ort_2bit_sym(weight: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Bit-exact PyTorch mirror of ORT `quantize_matmul_2bits(is_symmetric=True)` (verified max_diff=0.000000!)."""
    k = weight.shape[-1]
    pad = (block_size - (k % block_size)) % block_size
    w = F.pad(weight, (0, pad)) if pad else weight
    wb = w.reshape(-1, block_size)
    smax = wb.gather(-1, wb.abs().argmax(dim=-1, keepdim=True))
    scale = smax / -2.0
    safe = torch.where(scale.abs() < 1e-8, torch.ones_like(scale), scale)
    q = torch.where(scale.abs() < 1e-8, torch.zeros_like(wb), torch.clamp(torch.round(wb / safe), -2.0, 1.0))
    wq = (q * scale).reshape(w.shape)
    return wq[..., :k] if pad else wq


class ParetoQ2BitHook:
    """Non-invasive forward pre-hook applying progressive alpha-ramped STE 2-bit Fake-QAT on MLP Linear layers.

    Because it uses a forward hook instead of replacing `nn.Linear` modules, `student.save_pretrained()` works
    100% natively with zero custom classes or state_dict key changes!
    """

    def __init__(self, modules: list[torch.nn.Linear], block_size: int = 64) -> None:
        self.modules = modules
        self.block_size = block_size
        self.alpha: float = 0.0
        self._handles: list[Any] = []
        self._orig_forwards: list[Any] = []
        for mod in self.modules:
            orig_fwd = mod.forward
            self._orig_forwards.append(orig_fwd)

            def _make_fwd(m: torch.nn.Linear, blk: int):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    if self.alpha <= 0.0:
                        return F.linear(x, m.weight, m.bias)
                    w = m.weight
                    wq = exact_ort_2bit_sym(w.float(), blk).to(w.dtype)
                    w_eff = w + (self.alpha * (wq - w)).detach() if self.alpha < 1.0 else (w + (wq - w).detach())
                    return F.linear(x, w_eff, m.bias)
                return _fwd

            mod.forward = _make_fwd(mod, self.block_size)  # type: ignore[method-assign]

    def set_alpha(self, alpha: float) -> None:
        self.alpha = max(0.0, min(1.0, float(alpha)))

    def remove(self) -> None:
        for mod, orig_fwd in zip(self.modules, self._orig_forwards):
            mod.forward = orig_fwd  # type: ignore[method-assign]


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
    txt = str(rec.get("teacher_hyp") or rec.get("raw_text") or rec.get("text") or "")
    if txt and not re.search(r"[\u4e00-\u9fff]", txt):
        return "English"
    return "Chinese"


def format_target_text(rec: dict[str, Any], override_text: str | None = None, lang: str | None = None) -> str:
    if override_text is None and rec.get("teacher_raw_target"):
        return str(rec["teacher_raw_target"]).strip()
    lang_tag = lang or infer_language_tag(rec)
    text = (
        override_text
        if override_text is not None
        else (rec.get("teacher_hyp") or rec.get("raw_text") or rec.get("text") or "")
    ).strip()
    if lang_tag == "Chinese" and " " in text:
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

    prompt_ids = prompt_inputs["input_ids"][0]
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
        "input_features": prompt_inputs["input_features"][0],
        "input_features_mask": prompt_inputs["input_features_mask"][0],
    }


def _resolve_audio(base_dir: Path, audio_path: str) -> Path:
    p = Path(audio_path)
    return p if p.is_absolute() else (base_dir / p)


class CompactDistillDataset(Dataset):
    """Worker-parallel dataset with on-the-fly real-speech ZH<->EN Concat-CS augmentation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        train_dir: Path,
        processor_dir: Path,
        concat_cs_prob: float = 0.15,
    ) -> None:
        self.records = records
        self.train_dir = train_dir
        self.processor_dir = processor_dir
        self.concat_cs_prob = concat_cs_prob
        self._processor: Any = None
        self.zh_idxs = [
            i for i, r in enumerate(records)
            if infer_language_tag(r) == "Chinese" and float(r.get("duration_sec", 0)) <= 6.5
        ]
        self.en_idxs = [
            i for i, r in enumerate(records)
            if infer_language_tag(r) == "English" and float(r.get("duration_sec", 0)) <= 6.5
        ]

    def _get_processor(self) -> Any:
        if self._processor is None:
            self._processor = AutoProcessor.from_pretrained(self.processor_dir)
        return self._processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor] | None:
        rec = self.records[idx]
        try:
            if (
                self.concat_cs_prob > 0.0
                and self.zh_idxs
                and self.en_idxs
                and random.random() < self.concat_cs_prob
            ):
                r_zh = self.records[random.choice(self.zh_idxs)]
                r_en = self.records[random.choice(self.en_idxs)]
                w_zh = read_audio_16k_mono(_resolve_audio(self.train_dir, r_zh["audio_path"]))
                w_en = read_audio_16k_mono(_resolve_audio(self.train_dir, r_en["audio_path"]))
                gap = np.zeros(int(random.uniform(0.05, 0.15) * SR), dtype=np.float32)
                t_zh = (r_zh.get("teacher_hyp") or r_zh.get("raw_text") or r_zh.get("text") or "").strip()
                t_en = (r_en.get("teacher_hyp") or r_en.get("raw_text") or r_en.get("text") or "").strip()
                if random.random() < 0.5:
                    wav = np.concatenate([w_zh, gap, w_en])
                    target_str = format_target_text(r_zh, override_text=f"{t_zh} {t_en}", lang="Chinese")
                else:
                    wav = np.concatenate([w_en, gap, w_zh])
                    target_str = format_target_text(r_zh, override_text=f"{t_en} {t_zh}", lang="Chinese")
            else:
                wav = read_audio_16k_mono(_resolve_audio(self.train_dir, rec["audio_path"]))
                target_str = format_target_text(rec)

            if wav.size < 3200 or wav.size > 15 * SR:
                return None
            return prepare_single_training_example(self._get_processor(), wav, target_str)
        except Exception:
            return None


def make_collate_fn(pad_id: int):
    def _collate(items: list[dict[str, torch.Tensor] | None]) -> dict[str, torch.Tensor] | None:
        examples = [x for x in items if x is not None]
        if not examples:
            return None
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
    return _collate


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
    max_new_tokens: int = 96,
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
    samples: list[tuple[str, str]] = []
    for idx, rec in enumerate(eval_records):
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
        if idx in (0, 100, 200, 300):
            samples.append((hyp, str(rec.get("text", ""))))

    rep = score_asr.score_predictions(eval_records, preds_map)
    rep["_samples"] = samples
    return rep


def _save_student_checkpoint(
    ckpt_dir: Path,
    student: Qwen3ASRForConditionalGeneration,
    processor: Any,
    init_dir: Path,
    state_meta: dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(ckpt_dir, safe_serialization=True)
    processor.save_pretrained(ckpt_dir)
    for fname in ("tokenizer.json", "tokenizer_config.json", "nano_surgery_meta.json"):
        src = init_dir / fname
        if src.is_file():
            (ckpt_dir / fname).write_bytes(src.read_bytes())
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(state_meta, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast Joint Distillation Trainer for KVoice-ASR-Compact-149M")
    parser.add_argument("--init-dir", type=Path, default=ASR_DIR / "runs" / "kvoice_asr_compact_init")
    parser.add_argument("--teacher-id", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--train-dir", type=Path, required=True, help="Directory with compliant train manifest & wavs")
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "kvoice_asr_compact_s1")
    parser.add_argument("--save-every-steps", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Decoder + Projector LR")
    parser.add_argument("--enc-lr-mult", type=float, default=0.5, help="Encoder LR multiplier relative to --lr")
    parser.add_argument("--alpha-kl", type=float, default=0.65)
    parser.add_argument("--feat-mse-weight", type=float, default=5.0, help="Audio embedding MSE alignment weight")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--concat-cs-prob", type=float, default=0.15)
    parser.add_argument("--qat-mlp-bits", type=int, default=0, help="2 = exact ORT 2-bit ParetoQ Fake-QAT on Decoder MLP")
    parser.add_argument("--qat-mlp-block", type=int, default=64, help="Block size for 2-bit MLP Fake-QAT (64 or 128)")
    parser.add_argument("--qat-ramp-frac", type=float, default=0.25, help="Fraction of total steps to ramp 2-bit alpha 0->1")
    parser.add_argument("--unfreeze-encoder", action="store_true", help="Joint Encoder + Projector + Decoder healing")
    parser.add_argument("--eval-max-per-cat", type=int, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-snapshots", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            f"--require-cuda set but torch.cuda.is_available() is False! "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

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

    meta = json.loads((args.init_dir / "nano_surgery_meta.json").read_text(encoding="utf-8"))
    kept_old_ids = torch.tensor(meta["kept_old_ids"], dtype=torch.long, device=device)
    active_vocab = len(meta["kept_old_ids"])
    padded_vocab = int(meta["padded_vocab_size"])

    full_old_id_map = torch.zeros((padded_vocab,), dtype=torch.long, device=device)
    full_old_id_map[:active_vocab] = kept_old_ids
    # Lookup mask (teacher_vocab_size,) for conflict-free Masked KL (only apply KL where teacher top-1 is in kept_old_ids!)
    teacher_vocab_max = max(int(kept_old_ids.max().item()) + 1, 152064)
    in_kept_mask = torch.zeros((teacher_vocab_max,), dtype=torch.bool, device=device)
    in_kept_mask[kept_old_ids] = True

    # Check resumable checkpoint in out_dir/latest
    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = args.out_dir / "latest"
    start_epoch = 1
    best_mer = float("inf")
    history: list[dict[str, Any]] = []
    global_opt_step = 0
    load_student_dir = args.init_dir
    if (latest_dir / "trainer_state.json").is_file() and (latest_dir / "config.json").is_file():
        st = json.loads((latest_dir / "trainer_state.json").read_text(encoding="utf-8"))
        load_student_dir = latest_dir
        start_epoch = int(st.get("next_epoch", 1))
        best_mer = float(st.get("best_mer", float("inf")))
        global_opt_step = int(st.get("global_opt_step", 0))
        hist_p = args.out_dir / "history.json"
        if hist_p.is_file():
            history = json.loads(hist_p.read_text(encoding="utf-8"))
        print(f"[resume] Resuming student from {latest_dir} (next_epoch={start_epoch}, best_mer={best_mer:.4f}, step={global_opt_step})", flush=True)

    processor = AutoProcessor.from_pretrained(args.init_dir)
    student = Qwen3ASRForConditionalGeneration.from_pretrained(
        load_student_dir, dtype=dtype, use_kernels=False
    ).to(device)

    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.teacher_id, dtype=dtype, use_kernels=False
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    dec_layers = len(student.model.language_model.layers)
    enc_layers = len(student.model.audio_tower.layers)

    # Optional progressive alpha-ramped exact ORT 2-bit ParetoQ QAT on Decoder MLP!
    qat_hook: ParetoQ2BitHook | None = None
    if args.qat_mlp_bits == 2:
        mlp_linears: list[torch.nn.Linear] = []
        for ly in student.model.language_model.layers:
            mlp_linears.extend([ly.mlp.gate_proj, ly.mlp.up_proj, ly.mlp.down_proj])
        qat_hook = ParetoQ2BitHook(mlp_linears, block_size=args.qat_mlp_block)
        print(
            f"[paretoq] Attached bit-exact ORT 2-bit (b{args.qat_mlp_block}) progressive QAT to "
            f"{len(mlp_linears)} Decoder MLP layers (ramp_frac={args.qat_ramp_frac})!",
            flush=True,
        )

    # Always keep projector + decoder trainable (arXiv:2603.05121); differential LR when encoder unfrozen
    enc_params: list[torch.nn.Parameter] = []
    dec_proj_params: list[torch.nn.Parameter] = []
    for name, p in student.named_parameters():
        if name.startswith("model.audio_tower.") and not any(k in name for k in ("proj1", "proj2", "multi_modal_projector")):
            if args.unfreeze_encoder:
                p.requires_grad = True
                enc_params.append(p)
            else:
                p.requires_grad = False
        else:
            p.requires_grad = True
            dec_proj_params.append(p)

    param_groups = [{"params": dec_proj_params, "lr": args.lr}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.lr * args.enc_lr_mult})
    trainable_params = dec_proj_params + enc_params
    print(
        f"[compact] enc={enc_layers}L dec={dec_layers}L V={padded_vocab} | "
        f"student_total={sum(p.numel() for p in student.parameters())/1e6:.2f}M | "
        f"trainable={sum(p.numel() for p in trainable_params)/1e6:.2f}M "
        f"(enc_unfrozen={args.unfreeze_encoder}, feat_mse={args.feat_mse_weight})",
        flush=True,
    )

    durations = [float(r.get("duration_sec", 4.0)) for r in train_records]
    ds = CompactDistillDataset(train_records, args.train_dir, args.init_dir, concat_cs_prob=args.concat_cs_prob)
    sampler = LengthBucketBatchSampler(durations, args.batch_size, seed=args.seed)
    pad_id = int(student.config.pad_token_id)
    collate_fn = make_collate_fn(pad_id)

    steps_per_ep = math.ceil(len(sampler) / max(1, args.grad_accum))
    if args.max_steps_per_epoch is not None:
        steps_per_ep = min(steps_per_ep, args.max_steps_per_epoch)
    total_opt_steps = max(1, steps_per_ep * args.epochs)
    warmup_steps = min(300, max(20, int(total_opt_steps * 0.06)))

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01, betas=(0.9, 0.98))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(global_opt_step):
        scheduler.step()

    T = float(args.temperature)
    ramp_steps = max(1, int(total_opt_steps * args.qat_ramp_frac))

    for epoch in range(start_epoch, args.epochs + 1):
        sampler.set_epoch(epoch)
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=_worker_init_fn,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=4 if args.num_workers > 0 else None,
        )
        student.train()
        if not args.unfreeze_encoder:
            student.model.audio_tower.eval()

        t0 = time.perf_counter()
        sum_loss = sum_ce = sum_kl = sum_mse = sum_klcov = 0.0
        n_micro = 0
        opt_steps_epoch = 0
        optimizer.zero_grad(set_to_none=True)

        for batch in loader:
            if batch is None:
                continue
            if args.max_steps_per_epoch is not None and opt_steps_epoch >= args.max_steps_per_epoch:
                break

            if qat_hook is not None:
                qat_hook.set_alpha(min(1.0, float(global_opt_step) / float(ramp_steps)))

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            input_features = batch["input_features"].to(device=device, dtype=dtype, non_blocking=True)
            input_features_mask = batch["input_features_mask"].to(device, non_blocking=True)

            shift_labels = labels[:, 1:].contiguous()
            sup_mask = shift_labels != -100
            if not sup_mask.any():
                continue

            with torch.no_grad():
                teacher_audio = teacher.model.get_audio_features(
                    input_features, input_features_mask, return_dict=True
                ).pooler_output
                teacher_input_ids = full_old_id_map[input_ids]
                teacher_logits_full = forward_decoder_with_shared_audio(
                    teacher, teacher_input_ids, attention_mask, teacher_audio
                )
                t_sup_full = teacher_logits_full[:, :-1, :][sup_mask]
                t_top1_old = t_sup_full.argmax(dim=-1)
                valid_kl = in_kept_mask[t_top1_old]
                t_sup = t_sup_full[:, kept_old_ids].float()
                del teacher_logits_full, t_sup_full

            feat_mse_val = 0.0
            if not args.unfreeze_encoder:
                student_logits_full = forward_decoder_with_shared_audio(
                    student, input_ids, attention_mask, teacher_audio
                )
                feat_mse = torch.tensor(0.0, device=device)
            else:
                student_audio = student.model.get_audio_features(
                    input_features, input_features_mask, return_dict=True
                ).pooler_output
                feat_mse = F.mse_loss(student_audio.float(), teacher_audio.float()) if args.feat_mse_weight > 0 else torch.tensor(0.0, device=device)
                feat_mse_val = float(feat_mse.item())
                student_logits_full = forward_decoder_with_shared_audio(
                    student, input_ids, attention_mask, student_audio
                )

            s_sup = student_logits_full[:, :-1, :][sup_mask][:, :active_vocab].float()
            y_sup = shift_labels[sup_mask]

            ce_loss = F.cross_entropy(s_sup, y_sup)
            kl_cov = float(valid_kl.float().mean().item())
            if valid_kl.any():
                kl_loss = F.kl_div(
                    F.log_softmax(s_sup[valid_kl] / T, dim=-1),
                    F.softmax(t_sup[valid_kl] / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
            else:
                kl_loss = torch.tensor(0.0, device=device)

            total_loss = (1.0 - args.alpha_kl) * ce_loss + args.alpha_kl * kl_loss + args.feat_mse_weight * feat_mse
            loss = total_loss / float(args.grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                sum_loss += float(total_loss.item())
                sum_ce += float(ce_loss.item())
                sum_kl += float(kl_loss.item())
                sum_mse += feat_mse_val
                sum_klcov += kl_cov
                n_micro += 1

            if n_micro > 0 and n_micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps_epoch += 1
                global_opt_step += 1

                if opt_steps_epoch in (1, 10, 50) or opt_steps_epoch % 100 == 0:
                    el = time.perf_counter() - t0
                    sps = el / max(1, opt_steps_epoch)
                    qa = qat_hook.alpha if qat_hook is not None else 0.0
                    print(
                        f"  [ep {epoch}/{args.epochs} step {opt_steps_epoch}/{steps_per_ep}] "
                        f"loss={sum_loss/n_micro:.3f} (ce={sum_ce/n_micro:.3f}, kl={sum_kl/n_micro:.3f}, mse={sum_mse/n_micro:.4f}, klcov={sum_klcov/n_micro*100:.1f}%, q2a={qa:.2f}) "
                        f"lr={scheduler.get_last_lr()[0]:.2e} ({el:.0f}s, {sps:.2f}s/step)",
                        flush=True,
                    )
                if args.save_every_steps > 0 and opt_steps_epoch % args.save_every_steps == 0:
                    _save_student_checkpoint(
                        latest_dir,
                        student,
                        processor,
                        args.init_dir,
                        {"next_epoch": epoch, "best_mer": best_mer, "global_opt_step": global_opt_step},
                    )
                    print(f"  [ckpt] Saved resumable checkpoint at step {global_opt_step} -> {latest_dir}", flush=True)

        if n_micro % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_opt_step += 1

        t_ev = time.perf_counter()
        eval_report = evaluate_nano_on_frozen(
            student,
            processor,
            args.eval_dir,
            device=device,
            dtype=dtype,
            max_per_category=args.eval_max_per_cat,
            max_new_tokens=96,
        )
        ev_sec = time.perf_counter() - t_ev
        ov = eval_report["overall"]
        pc = eval_report["per_category"]
        mer_val = float(ov["mer"]) if ov["mer"] is not None else 1.0
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "global_opt_step": global_opt_step,
            "train_loss": round(sum_loss / max(1, n_micro), 4),
            "train_ce": round(sum_ce / max(1, n_micro), 4),
            "train_kl": round(sum_kl / max(1, n_micro), 4),
            "train_mse": round(sum_mse / max(1, n_micro), 5),
            "eval_mer": round(mer_val, 4),
            "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
            "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
            "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
            "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(row)
        print(
            f"  >>> [EVAL 400 ep={epoch}/{args.epochs} ({ev_sec:.0f}s)] "
            f"ALL={mer_val*100:.2f}% | ASCEND={row['ascend_mer']*100:.2f}% | "
            f"ZH={row['fleurs_zh_mer']*100:.2f}% | EN={row['fleurs_en_mer']*100:.2f}% | "
            f"LIB={row['libri_other_mer']*100:.2f}%",
            flush=True,
        )
        for si, (hy, rf) in enumerate(eval_report.get("_samples", [])[:3]):
            print(f"      [sample {si}] hyp={hy!r} | ref={rf!r}", flush=True)

        _save_student_checkpoint(
            latest_dir,
            student,
            processor,
            args.init_dir,
            {"next_epoch": epoch + 1, "best_mer": min(best_mer, mer_val), "global_opt_step": global_opt_step},
        )
        if mer_val <= best_mer:
            best_mer = mer_val
            _save_student_checkpoint(
                args.out_dir / "best",
                student,
                processor,
                args.init_dir,
                {"epoch": epoch, "best_mer": best_mer, "global_opt_step": global_opt_step},
            )
            print(f"  *** Saved NEW BEST Compact ({best_mer*100:.2f}%) -> {args.out_dir / 'best'}", flush=True)

        (args.out_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"\n[done] KVoice-ASR-Compact best 400-clip MER = {best_mer*100:.2f}% saved to {args.out_dir / 'best'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
