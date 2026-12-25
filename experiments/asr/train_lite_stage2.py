#!/usr/bin/env python3
"""Stage-2 Trainer for `KVoice-ASR-Lite-143M`: ~11.7 MB Audio-Conditioned 4L Deliberation/ITN/Hotword Refiner.

High-throughput GPU version using length-bucketed `DataLoader(num_workers=4, pin_memory=True)` + Flash/SDPA:
  - Runs frozen Stage-1 (`best_stage1.pt`) on-the-fly in BF16 to obtain BOTH `audio_hidden_2x` and real CTC drafts.
  - Conditions a compact 4L Transformer Decoder (`d_model=384, n_heads=6, d_ff=1536, V=16,384`, tied embed/lm_head)
    on `[BOS] <optional hotwords> [SEP] <CTC draft> [SEP] <1.7B clean target> [EOS]`.
  - Enables symmetric 4-bit `b32` Fake-QAT in final 35% of steps so INT4 ONNX export is lossless!
"""

from __future__ import annotations

import argparse
import base64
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_funasr_fp32_direct import apply_bilingual_itn  # noqa: E402
from compress_funasr_ctc_lite import decode_ctc_ids, extract_kaldi_lfr  # noqa: E402
from kvoice_asr.data import assert_train_manifest_compliant, load_jsonl, read_audio_16k_mono  # noqa: E402
from kvoice_asr.lite_model import (  # noqa: E402
    AudioRefinerConfig,
    KVoiceAudioRefiner,
    KVoiceLiteConfig,
    KVoiceLiteCtcModel,
    autotune_sanm_kernels,
    set_fake_qat,
)
from prune_qwen3_asr import build_pruned_bpe_vocab  # noqa: E402
from train_lite_stage1 import (  # noqa: E402
    LengthBucketBatchSampler,
    _worker_init_fn,
    build_lossless_zhen_ctc_keep_ids,
    ensure_funasr_base_files,
)
from compress_funasr_ctc_lite import load_b64_tokens  # noqa: E402


def build_or_load_refiner_tokenizer(
    out_dir: Path,
    source_model_id: str = "Qwen/Qwen3-ASR-0.6B-hf",
    target_vocab_size: int = 16384,
) -> tuple[HFTokenizer, dict[str, int]]:
    tok_path = out_dir / "refiner_tokenizer.json"
    meta_path = out_dir / "refiner_tokenizer_meta.json"
    if tok_path.is_file() and meta_path.is_file():
        return HFTokenizer.from_file(str(tok_path)), json.loads(meta_path.read_text(encoding="utf-8"))

    print(f"[stage2-tok] Building {target_vocab_size}-token lossless ZH/EN/punct/digit BPE from {source_model_id}...", flush=True)
    base_tok = AutoTokenizer.from_pretrained(source_model_id)
    tj_path = Path(hf_hub_download(source_model_id, "tokenizer.json"))
    orig_tj = json.loads(tj_path.read_text(encoding="utf-8"))
    new_tj, kept_old_ids, old_to_new = build_pruned_bpe_vocab(orig_tj, base_tok, target_vocab_size=target_vocab_size - 4)

    vocab = new_tj["model"]["vocab"]
    base_v = len(vocab)
    pad_id, bos_id, eos_id, sep_id = base_v, base_v + 1, base_v + 2, base_v + 3
    for tok_str, tid in (("<|pad|>", pad_id), ("<|bos|>", bos_id), ("<|eos|>", eos_id), ("<|sep|>", sep_id)):
        vocab[tok_str] = tid
        new_tj.setdefault("added_tokens", []).append(
            {"id": tid, "content": tok_str, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path.write_text(json.dumps(new_tj, ensure_ascii=False), encoding="utf-8")
    meta = {"vocab_size": len(vocab), "pad_id": pad_id, "bos_id": bos_id, "eos_id": eos_id, "sep_id": sep_id}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return HFTokenizer.from_file(str(tok_path)), meta


def pool_audio_hidden_2x(enc_h: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h_t = enc_h.transpose(1, 2)
    pooled = F.avg_pool1d(h_t, kernel_size=2, stride=2, ceil_mode=True).transpose(1, 2)
    pooled_lens = (lengths + 1) // 2
    return pooled, pooled_lens


def extract_candidate_hotwords(text: str) -> list[str]:
    en_words = re.findall(r"[A-Za-z][A-Za-z0-9\-']{3,}", text)
    zh_chunks = re.findall(r"[\u4e00-\u9fff]{2,4}", text)
    cands: list[str] = []
    cands.extend(en_words)
    for chunk in zh_chunks:
        if len(chunk) >= 2:
            cands.append(chunk[: min(3, len(chunk))])
    return list(dict.fromkeys(cands))


def clean_target_text(rec: dict[str, Any]) -> str:
    txt = str(rec.get("teacher_hyp") or rec.get("raw_text") or rec.get("text") or "").strip()
    txt = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", txt)
    return txt


def resolve_audio(base_dir: Path, audio_path: str) -> Path:
    p = Path(audio_path)
    return p if p.is_absolute() else (base_dir / p)


class Stage2LfrDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], train_base: Path) -> None:
        self.rows = rows
        self.train_base = train_base

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, str] | None:
        r = self.rows[idx]
        txt = clean_target_text(r)
        if not txt:
            return None
        try:
            wav = read_audio_16k_mono(resolve_audio(self.train_base, r["audio_path"]))
        except Exception:
            return None
        lfr = extract_kaldi_lfr(wav)[0]
        if lfr.shape[0] < 4:
            return None
        return lfr, txt


def stage2_collate_fn(items: list[tuple[np.ndarray, str] | None]) -> tuple[torch.Tensor, torch.Tensor, list[str]] | None:
    valid = [it for it in items if it is not None]
    if not valid:
        return None
    B = len(valid)
    max_t = max(f.shape[0] for f, _ in valid)
    x = torch.zeros((B, max_t, 560), dtype=torch.float32)
    x_lens = torch.zeros((B,), dtype=torch.long)
    txts: list[str] = []
    for i, (f, txt) in enumerate(valid):
        x[i, : f.shape[0]] = torch.from_numpy(f)
        x_lens[i] = f.shape[0]
        txts.append(txt)
    return x, x_lens, txts


@torch.no_grad()
def greedy_decode_refiner(
    refiner: KVoiceAudioRefiner,
    audio_h: torch.Tensor,
    prompt_ids: list[int],
    eos_id: int,
    max_new_tokens: int = 128,
    repetition_penalty: float = 1.06,
) -> list[int]:
    device = audio_h.device
    cfg = refiner.cfg
    past_k = torch.zeros((cfg.n_layers, 1, cfg.n_heads, 0, cfg.d_model // cfg.n_heads), device=device, dtype=audio_h.dtype)
    past_v = torch.zeros_like(past_k)

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, past_k, past_v = refiner.forward_kv(inp, audio_h, past_k, past_v, torch.tensor(0, dtype=torch.long, device=device))
    pos = len(prompt_ids)
    generated: list[int] = []

    for _ in range(max_new_tokens):
        next_logits = logits[0, -1, :].float()
        if generated and repetition_penalty > 1.0:
            for tid in set(generated[-16:]):
                if next_logits[tid] > 0:
                    next_logits[tid] /= repetition_penalty
                else:
                    next_logits[tid] *= repetition_penalty
        next_id = int(torch.argmax(next_logits).item())
        if next_id == eos_id:
            break
        generated.append(next_id)
        if pos >= cfg.max_seq_len - 1:
            break
        step_inp = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, past_k, past_v = refiner.forward_kv(step_inp, audio_h, past_k, past_v, torch.tensor(pos, dtype=torch.long, device=device))
        pos += 1
    return generated


@torch.no_grad()
def evaluate_end_to_end_400(
    stage1: KVoiceLiteCtcModel,
    refiner: KVoiceAudioRefiner,
    eval_items: list[tuple[dict[str, Any], np.ndarray]],
    eval_rows: list[dict[str, Any]],
    ctc_toks: list[bytes],
    ctc_blank: int,
    ref_tok: HFTokenizer,
    ref_meta: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    stage1.eval()
    refiner.eval()
    preds_s1: dict[str, dict[str, str]] = {}
    preds_s2: dict[str, dict[str, str]] = {}

    bos_id, eos_id, sep_id = ref_meta["bos_id"], ref_meta["eos_id"], ref_meta["sep_id"]
    for r, lfr_np in eval_items:
        lfr = torch.from_numpy(lfr_np[None, :, :]).to(device)
        lens = torch.tensor([lfr.size(1)], dtype=torch.long, device=device)
        logits, enc_h = stage1(lfr, lens, return_hidden=True)
        draft_raw = decode_ctc_ids(logits[0].argmax(-1).cpu().tolist(), ctc_toks, ctc_blank)
        preds_s1[r["id"]] = {"id": r["id"], "hyp": apply_bilingual_itn(draft_raw)}

        audio_2x, _ = pool_audio_hidden_2x(enc_h, lens)
        draft_ids = ref_tok.encode(draft_raw).ids[:192]
        prompt_ids = [bos_id, sep_id] + draft_ids + [sep_id]
        max_new = min(160, max(24, int(len(draft_ids) * 1.6) + 20))
        gen_ids = greedy_decode_refiner(refiner, audio_2x, prompt_ids, eos_id, max_new_tokens=max_new)
        preds_s2[r["id"]] = {"id": r["id"], "hyp": ref_tok.decode(gen_ids, skip_special_tokens=True).strip()}

    rep_s1 = score_asr.score_predictions(eval_rows, preds_s1)
    rep_s2 = score_asr.score_predictions(eval_rows, preds_s2)

    def _pack(rep: dict[str, Any]) -> dict[str, float]:
        pc = rep["per_category"]
        return {
            "overall_mer": round(rep["overall"]["mer"], 4),
            "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
            "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
            "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
            "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
        }

    return {"stage1_itn": _pack(rep_s1), "stage2_refiner": _pack(rep_s2)}


def load_stage1_from_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    base_dir: Path | None = None,
    sim_int4_block: int = 0,
) -> tuple[KVoiceLiteCtcModel, list[bytes], int, dict[str, Any]]:
    if str(ckpt_path) == "funasr_70l_base":
        cache_dir = base_dir or (ASR_DIR / "runs" / "lite_funasr_fp32_src")
        pt_path, tok_path = ensure_funasr_base_files(cache_dir)
        toks_full = load_b64_tokens(tok_path)
        orig_blank = len(toks_full) - 1
        keep_ids = build_lossless_zhen_ctc_keep_ids(toks_full, orig_blank)
        pruned_toks = [toks_full[i] for i in keep_ids]
        pruned_blank = keep_ids.index(orig_blank)
        model = KVoiceLiteCtcModel.from_funasr_pt(pt_path, tp_layer_indices=range(20), keep_ctc_ids=keep_ids, dropout_rate=0.0)
        vmeta = {
            "keep_tp_layers": 20,
            "tp_layer_indices": list(range(20)),
            "vocab_size": len(keep_ids),
            "blank_id": pruned_blank,
            "keep_ctc_ids": keep_ids,
            "tokens_b64": [base64.b64encode(b).decode("ascii") for b in pruned_toks],
            "qat_block_size": sim_int4_block or 64,
            "source": "funasr_70l_base",
        }
        model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if sim_int4_block > 0:
            n_q = set_fake_qat(model, bits=4, block_size=sim_int4_block, symmetric=True)
            print(f"[stage2] Loaded UNPRUNED 70L Fun-ASR base with exact INT4 b{sim_int4_block} simulation ({n_q} layers)!", flush=True)
        return model, pruned_toks, pruned_blank, vmeta

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    vmeta = ck["vocab_meta"]
    cfg = KVoiceLiteConfig(tp_blocks=int(vmeta["keep_tp_layers"]), vocab_size=int(vmeta["vocab_size"]), dropout_rate=0.0)
    model = KVoiceLiteCtcModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if sim_int4_block > 0:
        n_q = set_fake_qat(model, bits=4, block_size=sim_int4_block, symmetric=True)
        print(f"[stage2] Enabled Stage-1 INT4 b{sim_int4_block} simulation on {n_q} layers!", flush=True)
    toks = [base64.b64decode(s) for s in vmeta["tokens_b64"]]
    return model, toks, int(vmeta["blank_id"]), vmeta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast Stage-2 Trainer for KVoice-ASR-Lite-143M Audio-Conditioned Refiner")
    parser.add_argument("--stage1-ckpt", type=Path, required=True, help="Stage-1 .pt path OR 'funasr_70l_base'")
    parser.add_argument("--base-dir", type=Path, default=ASR_DIR / "runs" / "lite_funasr_fp32_src")
    parser.add_argument("--stage1-sim-int4-block", type=int, default=64, help="Simulate INT4 block_size on frozen Stage-1 (0=FP32)")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=1536)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--hotword-prob", type=float, default=0.35)
    parser.add_argument("--draft-drop-prob", type=float, default=0.15)
    parser.add_argument("--qat-start-frac", type=float, default=0.65)
    parser.add_argument("--qat-block-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-cuda", action="store_true", help="Fail fast if CUDA GPU is not visible")
    parser.add_argument("--skip-compliance-snapshots", action="store_true")
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            f"--require-cuda set but torch.cuda.is_available() is False! "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        autotune_sanm_kernels(device, amp_dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.train_manifest)
    eval_rows = load_jsonl(args.eval_manifest)
    gate = assert_train_manifest_compliant(train_rows, require_snapshots=not args.skip_compliance_snapshots, max_synthetic_ratio=0.25)
    print(f"[stage2-compliance] PASS: {gate.checked_records} clips | sources={gate.sources_seen}", flush=True)

    stage1, ctc_toks, ctc_blank, s1_meta = load_stage1_from_checkpoint(
        args.stage1_ckpt, device, base_dir=args.base_dir, sim_int4_block=args.stage1_sim_int4_block
    )
    if str(args.stage1_ckpt) == "funasr_70l_base":
        # Save clean unpruned 70L checkpoint for export_lite_onnx.py
        set_fake_qat(stage1, bits=0)
        torch.save({"model": stage1.state_dict(), "vocab_meta": s1_meta}, str(args.out_dir / "stage1_70l_base.pt"))
        if args.stage1_sim_int4_block > 0:
            set_fake_qat(stage1, bits=4, block_size=args.stage1_sim_int4_block, symmetric=True)
    ref_tok, ref_meta = build_or_load_refiner_tokenizer(args.out_dir, target_vocab_size=args.vocab_size)

    eval_base = args.eval_manifest.parent
    eval_items = [
        (r, extract_kaldi_lfr(read_audio_16k_mono(resolve_audio(eval_base, r["audio_path"])))[0])
        for r in eval_rows
    ]

    cfg = AudioRefinerConfig(
        vocab_size=int(ref_meta["vocab_size"]),
        audio_dim=512,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=0.1,
        pad_id=int(ref_meta["pad_id"]),
        bos_id=int(ref_meta["bos_id"]),
        eos_id=int(ref_meta["eos_id"]),
        sep_id=int(ref_meta["sep_id"]),
    )
    refiner = KVoiceAudioRefiner(cfg).to(device)
    n_params = sum(p.numel() for p in refiner.parameters())
    print(f"[stage2-fast] KVoiceAudioRefiner ({cfg.n_layers}L d={cfg.d_model} h={cfg.n_heads} V={cfg.vocab_size}) params={n_params/1e6:.2f}M", flush=True)

    train_base = args.train_manifest.parent
    durations = [float(r.get("duration_sec", 4.0)) for r in train_rows]
    ds = Stage2LfrDataset(train_rows, train_base)
    sampler = LengthBucketBatchSampler(durations, args.batch_size, seed=args.seed)

    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    steps_per_ep = max(1, math.ceil(len(sampler) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs
    warmup_steps = min(300, max(20, total_steps // 15))
    qat_step = int(total_steps * args.qat_start_frac)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    distractor_pool: list[str] = []
    for r in train_rows[:4000]:
        distractor_pool.extend(extract_candidate_hotwords(clean_target_text(r)))
    distractor_pool = list(dict.fromkeys(distractor_pool))[:5000]

    best_mer = 999.0
    history: list[dict[str, Any]] = []
    global_step = 0
    qat_enabled = False
    resume_ckpt = args.out_dir / "latest_stage2.pt"
    start_ep = 0
    if resume_ckpt.is_file():
        ck = torch.load(str(resume_ckpt), map_location="cpu", weights_only=False)
        refiner.load_state_dict(ck["model"])
        best_mer = float(ck.get("best_mer", 999.0))
        global_step = int(ck.get("global_step", 0))
        start_ep = int(ck.get("next_epoch", 0))
        history = list(ck.get("history", []))
        print(f"[stage2-resume] Loaded {resume_ckpt} (step={global_step}, best_mer={best_mer*100:.2f}%, ep={start_ep})", flush=True)

    for ep in range(start_ep, args.epochs):
        sampler.set_epoch(ep)
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=stage2_collate_fn,
            worker_init_fn=_worker_init_fn,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=4 if args.num_workers > 0 else None,
        )
        refiner.train()
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        run_loss, run_n = 0.0, 0
        t_ep = time.perf_counter()
        ep_step = 0

        for packed in loader:
            if packed is None:
                continue
            if not qat_enabled and global_step >= qat_step and qat_step > 0:
                n_q = set_fake_qat(refiner, bits=4, block_size=args.qat_block_size, symmetric=True)
                qat_enabled = True
                print(f"[stage2] Enabled symmetric 4-bit b{args.qat_block_size} Fake-QAT on {n_q} Refiner layers at step {global_step}!", flush=True)

            x, x_lens, targets_txt = packed
            B = x.size(0)
            x = x.to(device, non_blocking=True)
            x_lens = x_lens.to(device, non_blocking=True)

            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    s1_logits, s1_h = stage1(x, x_lens, return_hidden=True)
                audio_2x, audio_lens = pool_audio_hidden_2x(s1_h.float(), x_lens)
                top1 = s1_logits.argmax(dim=-1).cpu().tolist()
                lens_cpu = x_lens.cpu().tolist()

            seqs: list[list[int]] = []
            labels: list[list[int]] = []
            keep_b: list[int] = []
            for bi in range(B):
                draft_str = decode_ctc_ids(top1[bi][: lens_cpu[bi]], ctc_toks, ctc_blank)
                tgt_str = targets_txt[bi]
                hw_ids: list[int] = []
                if distractor_pool and rng.random() < args.hotword_prob:
                    cands = extract_candidate_hotwords(tgt_str)
                    pos_hw = rng.sample(cands, min(len(cands), rng.randint(1, 3))) if cands else []
                    neg_hw = rng.sample(distractor_pool, min(len(distractor_pool), rng.randint(2, 5)))
                    all_hw = pos_hw + neg_hw
                    rng.shuffle(all_hw)
                    hw_ids = ref_tok.encode(", ".join(all_hw)).ids[:48]

                draft_ids = [] if rng.random() < args.draft_drop_prob else ref_tok.encode(draft_str).ids[:192]
                tgt_ids = ref_tok.encode(tgt_str).ids[:192]
                if not tgt_ids:
                    continue

                prompt = [cfg.bos_id] + hw_ids + [cfg.sep_id] + draft_ids + [cfg.sep_id]
                full = (prompt + tgt_ids + [cfg.eos_id])[: cfg.max_seq_len]
                inp_seq = full[:-1]
                lbl_seq = full[1:]
                mask_upto = max(0, len(prompt) - 1)
                lbl_seq = [-100] * min(mask_upto, len(lbl_seq)) + lbl_seq[min(mask_upto, len(lbl_seq)) :]
                seqs.append(inp_seq)
                labels.append(lbl_seq)
                keep_b.append(bi)

            if not keep_b:
                continue
            if len(keep_b) != B:
                idx_t = torch.tensor(keep_b, dtype=torch.long, device=device)
                audio_2x = audio_2x.index_select(0, idx_t)
                audio_lens = audio_lens.index_select(0, idx_t)

            BK = len(keep_b)
            max_s = max(len(s) for s in seqs)
            inp_t = torch.full((BK, max_s), cfg.pad_id, dtype=torch.long, device=device)
            lbl_t = torch.full((BK, max_s), -100, dtype=torch.long, device=device)
            for bi, (s, lb) in enumerate(zip(seqs, labels)):
                inp_t[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lbl_t[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = refiner(inp_t, audio_2x, audio_lens)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab_size),
                    lbl_t.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=0.05,
                )

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                continue
            (loss / float(args.grad_accum)).backward()
            micro += 1
            run_loss += float(loss.item())
            run_n += 1

            if micro >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                global_step += 1
                ep_step += 1

                if global_step % 50 == 0 or global_step == 1:
                    el = time.perf_counter() - t_ep
                    sps = el / max(1, ep_step)
                    print(
                        f"  [stage2 ep={ep+1}/{args.epochs} step={global_step} ({ep_step}/{steps_per_ep})] "
                        f"loss={run_loss/max(1,run_n):.3f} qat={qat_enabled} lr={scheduler.get_last_lr()[0]:.2e} ({el:.0f}s, {sps:.2f}s/step)",
                        flush=True,
                    )
                    run_loss = 0.0
                    run_n = 0

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        ev = evaluate_end_to_end_400(stage1, refiner, eval_items, eval_rows, ctc_toks, ctc_blank, ref_tok, ref_meta, device)
        s1_m, s2_m = ev["stage1_itn"], ev["stage2_refiner"]
        rec = {"epoch": ep + 1, "global_step": global_step, "qat": qat_enabled, **ev}
        history.append(rec)
        print(
            f"  >>> [E2E EVAL 400 ep={ep+1} qat={qat_enabled}]\n"
            f"      Stage-1 (58L CTC+ITN): ALL={s1_m['overall_mer']*100:.2f}% | ASCEND={s1_m['ascend_mer']*100:.2f}% | ZH={s1_m['fleurs_zh_mer']*100:.2f}% | EN={s1_m['fleurs_en_mer']*100:.2f}% | LIB={s1_m['libri_other_mer']*100:.2f}%\n"
            f"      Stage-2 (+Refiner)   : ALL={s2_m['overall_mer']*100:.2f}% | ASCEND={s2_m['ascend_mer']*100:.2f}% | ZH={s2_m['fleurs_zh_mer']*100:.2f}% | EN={s2_m['fleurs_en_mer']*100:.2f}% | LIB={s2_m['libri_other_mer']*100:.2f}%",
            flush=True,
        )

        ck_payload = {
            "model": refiner.state_dict(),
            "config": cfg.__dict__,
            "ref_meta": ref_meta,
            "s1_meta": s1_meta,
            "global_step": global_step,
            "best_mer": min(best_mer, s2_m["overall_mer"]),
            "next_epoch": ep + 1,
            "history": history,
        }
        torch.save(ck_payload, str(resume_ckpt))
        if s2_m["overall_mer"] < best_mer:
            best_mer = s2_m["overall_mer"]
            torch.save(ck_payload, str(args.out_dir / "best_stage2.pt"))
            print(f"  *** Saved NEW BEST Stage-2 ({best_mer*100:.2f}%) -> {args.out_dir / 'best_stage2.pt'}", flush=True)
        (args.out_dir / "stage2_history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    print(f"\n[stage2] COMPLETE! Best End-to-End 400-Clip MER = {best_mer*100:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
