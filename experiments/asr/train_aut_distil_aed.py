#!/usr/bin/env python3
"""Flagship Route-A Trainer: `KVoice-ASR-Distil-AED` (18L AuT-184M + 6L Cross-Attn Decoder, ~128 MB).

Combines all three Distil-Whisper (`arXiv:2311.00430`) + Qwen3-ASR pillars into a ~128 MB
100% Apache-2.0 / Zero-SA / Zero-NC bilingual ASR model:
  1. Clean Teacher Pseudo-Labels: streams `/sota_shards/` paired with Evaluator-v2-filtered
     `Qwen/Qwen3-ASR-0.6B-hf` sidecar labels (`sota_shards_qwen3_labels/`) + online ZH<->EN Concat-CS.
  2. Exact 1-to-1 Token-Aligned Online KL Distillation (`V = 16,384` BPE-closure pruned Qwen3 vocab):
     - Pretrained bilingual semantics at Step 0 via SVD of Qwen3 `embed_tokens[kept_old_ids]`.
     - Phase 1 (frozen `AuT-184M`): ZERO duplicate encoder compute — Student and Teacher share the
       exact same `audio_tower` output tensor!
     - Phase 2 (unfrozen `AuT-184M`): gentle differential `enc_lr` + Audio-Feature MSE anchor +
       progressive bit-exact ORT INT4 `block=64` Fake-QAT on encoder Linear layers.
     - Conflict-free Masked KL (`in_kept_mask`) + hard CE + 0.20 * Aux 2x-Upsample CTC.
  3. Evaluator v2 Fast Validation Loop (4-5x faster GPU usage):
     - Pre-cached, duration-sorted 400-clip `eval_frozen` mels in RAM.
     - Every 500 steps: ~2s teacher-forced `val_loss` + `val_tok_acc`.
     - Every 2,000 steps: single length-bucketed `EMA greedy` decode scored on Evaluator v2
       (`NormMER`, `MacroNormMER`, `RawMER`, `IER`, `5Dup`, `RTFx`), selecting `best.pt` by `NormMER`.
     - Post-training offline `beam_size=4` evaluation on `best.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration, WhisperFeatureExtractor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from aut_models import AuT2LAEDModel, encode_aut_padded  # noqa: E402
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from distill_nano import forward_decoder_with_shared_audio  # noqa: E402
from prune_qwen3_asr import build_pruned_bpe_vocab  # noqa: E402
from sota_shard_stream import (  # noqa: E402
    DEFAULT_DATASET_WEIGHTS,
    SR,
    decode_audio_to_16k,
    discover_dataset_shards,
    iter_shard_raw_clips,
)

# Balanced weights tuned for ZH/EN/CS Distil-AED (boosts real code-switching `imda_p4`)
DISTIL_DATASET_WEIGHTS: dict[str, float] = {
    "core": 0.28,
    "imda_p4": 0.20,
    "cv22_zh": 0.14,
    "cv22_en": 0.12,
    "peoples_speech_clean": 0.10,
    "aishell3": 0.07,
    "imda_p3": 0.06,
    "thchs30": 0.03,
}


def exact_ort_4bit_sym(weight: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Bit-exact PyTorch mirror of ORT symmetric 4-bit `MatMulNBitsQuantizer` (`[-8, 7]`)."""
    k = weight.shape[-1]
    pad = (block_size - (k % block_size)) % block_size
    w = F.pad(weight, (0, pad)) if pad else weight
    wb = w.reshape(-1, block_size)
    smax = wb.abs().amax(dim=-1, keepdim=True)
    scale = smax / 7.0
    safe = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    q = torch.where(scale < 1e-8, torch.zeros_like(wb), torch.clamp(torch.round(wb / safe), -8.0, 7.0))
    wq = (q * scale).reshape(w.shape)
    return wq[..., :k] if pad else wq


class FakeINT4Hook:
    """Non-invasive progressive STE 4-bit Fake-QAT hook for `audio_tower` Linear layers."""

    def __init__(self, module: nn.Module, block_size: int = 64) -> None:
        self.block_size = block_size
        self.alpha: float = 0.0
        self.linears: list[nn.Linear] = [m for m in module.modules() if isinstance(m, nn.Linear) and m.weight.numel() >= 4096]
        self._orig_fwds = [m.forward for m in self.linears]
        for m in self.linears:
            def _make_fwd(lin: nn.Linear, blk: int):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    if self.alpha <= 0.0:
                        return F.linear(x, lin.weight, lin.bias)
                    w = lin.weight
                    wq = exact_ort_4bit_sym(w.float(), blk).to(w.dtype)
                    w_eff = w + (self.alpha * (wq - w)).detach() if self.alpha < 1.0 else (w + (wq - w).detach())
                    return F.linear(x, w_eff, lin.bias)
                return _fwd
            m.forward = _make_fwd(m, block_size)  # type: ignore[method-assign]

    def set_alpha(self, alpha: float) -> None:
        self.alpha = max(0.0, min(1.0, float(alpha)))

    def remove(self) -> None:
        for m, orig in zip(self.linears, self._orig_fwds):
            m.forward = orig  # type: ignore[method-assign]


def apply_spec_augment(
    mel: torch.Tensor,
    valid_frames: int,
    *,
    num_freq_masks: int = 2,
    freq_mask_param: int = 20,
    num_time_masks: int = 2,
    time_mask_ratio: float = 0.05,
) -> torch.Tensor:
    x = mel.clone()
    n_mels = x.shape[0]
    for _ in range(num_freq_masks):
        f = random.randint(0, freq_mask_param)
        if f > 0:
            f0 = random.randint(0, max(0, n_mels - f))
            x[f0 : f0 + f, :] = 0.0
    max_t = max(1, int(valid_frames * time_mask_ratio))
    for _ in range(num_time_masks):
        t = random.randint(0, max_t)
        if t > 0 and valid_frames > t:
            t0 = random.randint(0, valid_frames - t)
            x[:, t0 : t0 + t] = 0.0
    return x


def discover_labeled_shard_pairs(
    shards_dir: Path,
    labels_dir: Path,
) -> dict[str, list[tuple[Path, Path]]]:
    """Pair every `shard_*.tar` with its matching teacher sidecar `<ds>/<shard_stem>.jsonl`."""
    grouped_tars = discover_dataset_shards(shards_dir)
    paired: dict[str, list[tuple[Path, Path]]] = {}
    for ds_name, tar_list in sorted(grouped_tars.items()):
        for tar_p in tar_list:
            lbl_p = labels_dir / ds_name / f"{tar_p.stem}.jsonl"
            if lbl_p.is_file() and lbl_p.stat().st_size > 0:
                paired.setdefault(ds_name, []).append((tar_p, lbl_p))
    return paired


class BalancedDistilShardDataset(IterableDataset):
    """Cross-dataset balanced 128-mel stream yielding teacher-verified clips + online ZH<->EN Concat-CS."""

    def __init__(
        self,
        paired_shards: dict[str, list[tuple[Path, Path]]],
        tokenizer_json_path: Path,
        *,
        local_cache_dir: Path,
        weights: dict[str, float] | None = None,
        seed: int = 42,
        concat_cs_prob: float = 0.12,
        spec_augment: bool = True,
        max_dur_sec: float = 18.5,
        max_target_tokens: int = 192,
    ) -> None:
        super().__init__()
        self.paired_shards = paired_shards
        self.tokenizer_json_path = tokenizer_json_path
        self.local_cache_dir = local_cache_dir
        self.weights = weights or DISTIL_DATASET_WEIGHTS
        self.seed = seed
        self.concat_cs_prob = concat_cs_prob
        self.spec_augment = spec_augment
        self.max_dur_sec = max_dur_sec
        self.max_target_tokens = max_target_tokens

    def __iter__(self) -> Iterator[dict[str, Any]]:
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        n_workers = winfo.num_workers if winfo is not None else 1
        rng = random.Random(self.seed + wid * 1009)

        tok = Tokenizer.from_file(str(self.tokenizer_json_path))
        fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=SR, hop_length=160, n_fft=400, padding_value=0.0)

        ds_names: list[str] = []
        ds_weights: list[float] = []
        ds_pairs: dict[str, list[tuple[Path, Path]]] = {}
        ds_cursor: dict[str, int] = {}
        ds_queues: dict[str, list[tuple[bytes, dict[str, Any]]]] = {}

        for name, pairs in sorted(self.paired_shards.items()):
            if not pairs:
                continue
            my_pairs = list(pairs[wid::n_workers]) if len(pairs) >= n_workers else list(pairs)
            rng.shuffle(my_pairs)
            ds_names.append(name)
            ds_weights.append(float(self.weights.get(name, DEFAULT_DATASET_WEIGHTS.get(name, 0.05))))
            ds_pairs[name] = my_pairs
            ds_cursor[name] = 0
            ds_queues[name] = []

        if not ds_names:
            raise RuntimeError("No paired (shard.tar, label.jsonl) files discovered!")

        zh_buf: list[tuple[np.ndarray, str]] = []
        en_buf: list[tuple[np.ndarray, str]] = []

        def refill(ds_name: str) -> None:
            pairs = ds_pairs[ds_name]
            cur = ds_cursor[ds_name]
            if cur >= len(pairs):
                rng.shuffle(pairs)
                cur = 0
            tar_p, lbl_p = pairs[cur]
            ds_cursor[ds_name] = cur + 1

            # Read teacher sidecar JSONL lookup map
            lbl_map: dict[str, dict[str, Any]] = {}
            try:
                for line in lbl_p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    k = str(row.get("key") or row.get("id") or "")
                    if k:
                        lbl_map[k] = row
            except Exception as e:
                print(f"  [warn] Failed reading {lbl_p}: {e}", flush=True)
                ds_queues[ds_name] = []
                return

            self.local_cache_dir.mkdir(parents=True, exist_ok=True)
            local_tar = self.local_cache_dir / f"w{wid}_{ds_name}_{tar_p.name}"
            try:
                tmp_tar = local_tar.with_suffix(".tmp")
                shutil.copy2(tar_p, tmp_tar)
                tmp_tar.replace(local_tar)
                raw_clips = iter_shard_raw_clips(local_tar)
            finally:
                local_tar.unlink(missing_ok=True)

            matched: list[tuple[bytes, dict[str, Any]]] = []
            for idx, (audio_bytes, meta) in enumerate(raw_clips):
                key = str(meta.get("id") or meta.get("key") or f"{idx:06d}")
                lbl = lbl_map.get(key)
                if lbl is not None:
                    matched.append((audio_bytes, lbl))
            rng.shuffle(matched)
            ds_queues[ds_name] = matched

        while True:
            ds_name = rng.choices(ds_names, weights=ds_weights, k=1)[0]
            q = ds_queues[ds_name]
            if not q:
                refill(ds_name)
                q = ds_queues[ds_name]
                if not q:
                    continue
            raw_bytes, lbl = q.pop()
            wav = decode_audio_to_16k(raw_bytes)
            if wav is None:
                continue
            dur = float(wav.size) / float(SR)
            if dur < 0.7 or dur > self.max_dur_sec:
                continue

            teacher_text = str(lbl.get("teacher_text", "")).strip()
            raw_target = str(lbl.get("teacher_raw_target", "")).strip()
            lang = str(lbl.get("lang", "zh"))
            if not teacher_text or not raw_target:
                continue

            # Rolling buffers for clean teacher-aligned Concat-CS synthesis
            if lang == "zh" and dur <= 6.5:
                if len(zh_buf) < 64:
                    zh_buf.append((wav, teacher_text))
                elif rng.random() < 0.15:
                    zh_buf[rng.randrange(len(zh_buf))] = (wav, teacher_text)
            elif lang == "en" and dur <= 6.5:
                if len(en_buf) < 64:
                    en_buf.append((wav, teacher_text))
                elif rng.random() < 0.15:
                    en_buf[rng.randrange(len(en_buf))] = (wav, teacher_text)

            if self.concat_cs_prob > 0 and dur <= 6.5 and rng.random() < self.concat_cs_prob:
                partner_pool = en_buf if lang == "zh" else (zh_buf if lang == "en" else None)
                if partner_pool:
                    p_wav, p_txt = rng.choice(partner_pool)
                    if (wav.size + p_wav.size) / float(SR) <= self.max_dur_sec:
                        pause = np.zeros(int(SR * rng.uniform(0.08, 0.20)), dtype=np.float32)
                        if rng.random() < 0.5:
                            wav = np.concatenate([wav, pause, p_wav])
                            teacher_text = f"{teacher_text} {p_txt}"
                        else:
                            wav = np.concatenate([p_wav, pause, wav])
                            teacher_text = f"{p_txt} {teacher_text}"
                        raw_target = f"language Chinese<asr_text>{teacher_text}<|im_end|>"
                        lang = "cs"

            gain = 10.0 ** (rng.uniform(-6.0, 4.0) / 20.0)
            wav = np.clip(wav * gain, -1.0, 1.0)

            target_ids = tok.encode(raw_target, add_special_tokens=False).ids
            text_ids = tok.encode(teacher_text, add_special_tokens=False).ids
            if not target_ids or not text_ids or len(target_ids) > self.max_target_tokens:
                continue

            mel_np = fe(wav, sampling_rate=SR, return_tensors="np", padding=False)["input_features"][0]
            mel = torch.from_numpy(mel_np)
            t_mel = int(mel.shape[-1])
            if t_mel < 16:
                continue
            if self.spec_augment:
                mel = apply_spec_augment(mel, t_mel)

            yield {
                "mel": mel,
                "mel_len": t_mel,
                "target_ids": target_ids,
                "text_ids": text_ids,
            }


def make_distil_collate(bos_id: int, pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        bsz = len(batch)
        max_t = max(x["mel_len"] for x in batch)
        if max_t % 100 != 0:
            max_t = ((max_t + 99) // 100) * 100
        max_l = max(len(x["target_ids"]) for x in batch)
        max_u = max(len(x["text_ids"]) for x in batch)

        feats = torch.zeros((bsz, 128, max_t), dtype=torch.float32)
        fmask = torch.zeros((bsz, max_t), dtype=torch.long)
        dec_in = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        dec_tgt = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        tgt_lens = torch.zeros((bsz,), dtype=torch.long)
        ctc_tgt = torch.zeros((bsz, max_u), dtype=torch.long)
        ctc_lens = torch.zeros((bsz,), dtype=torch.long)

        for i, item in enumerate(batch):
            tm = item["mel_len"]
            tids = item["target_ids"]
            uids = item["text_ids"]
            tl = len(tids)
            ul = len(uids)
            feats[i, :, :tm] = item["mel"]
            fmask[i, :tm] = 1
            dec_in[i, 0] = bos_id
            if tl > 1:
                dec_in[i, 1:tl] = torch.tensor(tids[:-1], dtype=torch.long)
            dec_tgt[i, :tl] = torch.tensor(tids, dtype=torch.long)
            tgt_lens[i] = tl
            ctc_tgt[i, :ul] = torch.tensor(uids, dtype=torch.long)
            ctc_lens[i] = ul

        return {
            "input_features": feats,
            "input_features_mask": fmask,
            "decoder_input_ids": dec_in,
            "decoder_targets": dec_tgt,
            "target_lens": tgt_lens,
            "ctc_targets": ctc_tgt,
            "ctc_lens": ctc_lens,
        }

    return _collate


def extract_teacher_prompt_template(processor: Any, teacher: Qwen3ASRForConditionalGeneration) -> tuple[list[int], int, list[int]]:
    """Extract exact `(prefix_old_ids, audio_pad_old_id, suffix_old_ids)` once at startup."""
    dummy_wav = np.zeros(SR, dtype=np.float32)
    messages = [{"role": "user", "content": [{"type": "audio", "audio": dummy_wav}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    prompt_ids = inputs["input_ids"][0].tolist()
    audio_pad_id = int(getattr(teacher.config, "audio_token_id", processor.tokenizer.convert_tokens_to_ids("<|audio_pad|>")))
    positions = [i for i, tid in enumerate(prompt_ids) if tid == audio_pad_id]
    if not positions:
        raise RuntimeError(f"Could not locate audio_pad_id={audio_pad_id} in Qwen3-ASR chat template!")
    first_pos, last_pos = positions[0], positions[-1]
    prefix = prompt_ids[:first_pos]
    suffix = prompt_ids[last_pos + 1 :]
    if prompt_ids != prefix + [audio_pad_id] * len(positions) + suffix:
        raise RuntimeError("Non-contiguous <|audio_pad|> positions in Qwen3-ASR chat template!")
    return prefix, audio_pad_id, suffix


@torch.no_grad()
def compute_teacher_aligned_logits(
    teacher: Qwen3ASRForConditionalGeneration,
    packed_audio: torch.Tensor,
    enc_lens: torch.Tensor,
    dec_tgt: torch.Tensor,
    tgt_lens: torch.Tensor,
    *,
    kept_old_ids: torch.Tensor,
    in_kept_mask: torch.Tensor,
    prefix_old_ids: list[int],
    audio_pad_old_id: int,
    suffix_old_ids: list[int],
    teacher_pad_id: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single teacher-forced forward pass returning `(teacher_logits_kept [B, L, V_active], valid_kl_mask [B, L])`."""
    device = dec_tgt.device
    bsz, max_l = dec_tgt.shape
    kept_cpu = kept_old_ids.detach().cpu().tolist()
    enc_lens_list = enc_lens.detach().cpu().tolist()
    tgt_lens_list = tgt_lens.detach().cpu().tolist()
    dec_tgt_cpu = dec_tgt.detach().cpu().tolist()

    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for i in range(bsz):
        t_enc = int(enc_lens_list[i])
        tl = int(tgt_lens_list[i])
        p_ids = prefix_old_ids + [audio_pad_old_id] * t_enc + suffix_old_ids
        old_tgts = [kept_cpu[nid] for nid in dec_tgt_cpu[i][:tl]]
        prompt_lens.append(len(p_ids))
        seqs.append(p_ids + old_tgts)

    max_s = max(len(s) for s in seqs)
    t_input_ids = torch.full((bsz, max_s), teacher_pad_id, dtype=torch.long, device=device)
    t_attn_mask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        t_input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        t_attn_mask[i, : len(s)] = 1

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        audio_embeds = teacher.model.multi_modal_projector(packed_audio)
        t_full_logits = forward_decoder_with_shared_audio(
            teacher, t_input_ids, t_attn_mask, audio_embeds
        )  # (B, max_S, V_teacher)

    # Gather exact aligned next-token logits at positions [prompt_len_i - 1 .. prompt_len_i - 1 + tl - 1]
    v_active = kept_old_ids.shape[0]
    t_logits_kept = t_full_logits.new_zeros((bsz, max_l, v_active), dtype=torch.float32)
    valid_kl_mask = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)

    for i in range(bsz):
        tl = int(tgt_lens_list[i])
        p0 = prompt_lens[i] - 1
        sl = t_full_logits[i, p0 : p0 + tl, :]  # (tl, V_teacher)
        top1_old = sl.argmax(dim=-1)
        valid_kl_mask[i, :tl] = in_kept_mask[top1_old]
        t_logits_kept[i, :tl, :] = sl.index_select(-1, kept_old_ids).float()

    return t_logits_kept, valid_kl_mask


class CachedFrozenEval:
    """Duration-sorted in-RAM 400-clip `eval_frozen` cache for 4-5x faster Evaluator v2 validation."""

    def __init__(self, eval_dir: Path, tokenizer: Tokenizer, *, max_per_category: int = 0) -> None:
        self.eval_dir = eval_dir
        all_rows = [
            json.loads(ln)
            for ln in (eval_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if max_per_category > 0:
            counts: dict[str, int] = {}
            self.rows = []
            for r in all_rows:
                c = str(r.get("category", ""))
                if counts.get(c, 0) < max_per_category:
                    counts[c] = counts.get(c, 0) + 1
                    self.rows.append(r)
        else:
            self.rows = all_rows
        fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=SR, hop_length=160, n_fft=400, padding_value=0.0)
        entries: list[dict[str, Any]] = []
        for idx, r in enumerate(self.rows):
            wav, _ = sf.read(str(eval_dir / r["audio_path"]), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav[:, 0]
            dur_sec = float(wav.size) / float(SR)
            mel = torch.from_numpy(fe(wav, sampling_rate=SR, return_tensors="np", padding=False)["input_features"][0])
            cat = str(r.get("category", ""))
            lang_tag = "English" if ("en" in cat or "libri" in cat) else "Chinese"
            ref_txt = str(r.get("text", "")).strip()
            ref_target = f"language {lang_tag}<asr_text>{ref_txt}<|im_end|>"
            ref_ids = tokenizer.encode(ref_target, add_special_tokens=False).ids
            entries.append(
                {
                    "orig_idx": idx,
                    "row": r,
                    "mel": mel,
                    "mel_len": int(mel.shape[-1]),
                    "dur_sec": dur_sec,
                    "ref_ids": ref_ids,
                }
            )
        # Sort by mel length to cut batch padding waste by ~50%!
        entries.sort(key=lambda e: e["mel_len"])
        self.entries = entries

    @torch.no_grad()
    def compute_val_loss(
        self,
        model: AuT2LAEDModel,
        *,
        bos_id: int,
        pad_id: int,
        device: torch.device,
        use_amp: bool,
        amp_dtype: torch.dtype,
        batch_size: int = 32,
    ) -> tuple[float, float]:
        """~2-second teacher-forced `val_ce` and `val_tok_acc` probe on all 400 clips."""
        model.eval()
        total_loss = 0.0
        total_toks = 0
        total_correct = 0
        vocab_size = model.lm_head.out_features

        for s in range(0, len(self.entries), batch_size):
            chunk = self.entries[s : s + batch_size]
            bsz = len(chunk)
            max_t = ((max(e["mel_len"] for e in chunk) + 99) // 100) * 100
            max_l = max(len(e["ref_ids"]) for e in chunk)
            feats = torch.zeros((bsz, 128, max_t), dtype=torch.float32, device=device)
            fmask = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
            dec_in = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            dec_tgt = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            for i, e in enumerate(chunk):
                tl_m = e["mel_len"]
                tids = e["ref_ids"]
                tl = len(tids)
                feats[i, :, :tl_m] = e["mel"].to(device=device)
                fmask[i, :tl_m] = 1
                dec_in[i, 0] = bos_id
                if tl > 1:
                    dec_in[i, 1:tl] = torch.tensor(tids[:-1], dtype=torch.long, device=device)
                dec_tgt[i, :tl] = torch.tensor(tids, dtype=torch.long, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, _, _ = model(feats, fmask, dec_in, enc_noise_std=0.0)

            flat_logits = logits.float().reshape(-1, vocab_size)
            flat_tgt = dec_tgt.reshape(-1)
            mask = flat_tgt != pad_id
            n_valid = int(mask.sum().item())
            if n_valid > 0:
                loss_sum = F.cross_entropy(flat_logits, flat_tgt, ignore_index=pad_id, reduction="sum")
                total_loss += float(loss_sum.item())
                preds = flat_logits.argmax(dim=-1)
                total_correct += int((preds[mask] == flat_tgt[mask]).sum().item())
                total_toks += n_valid

        return total_loss / max(1, total_toks), total_correct / max(1, total_toks)

    @torch.no_grad()
    def evaluate_decode(
        self,
        model: AuT2LAEDModel,
        tokenizer: Tokenizer,
        *,
        bos_id: int,
        eos_id: int,
        active_vocab: int,
        device: torch.device,
        use_amp: bool,
        amp_dtype: torch.dtype,
        batch_size: int = 32,
        beam_size: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Single length-bucketed decode (greedy or beam) scored on Evaluator v2 (`dual` track)."""
        model.eval()
        preds_map: dict[str, dict[str, Any]] = {}
        preds_list: list[dict[str, Any]] = []
        samples: list[tuple[str, str]] = []

        for s in range(0, len(self.entries), batch_size):
            chunk = self.entries[s : s + batch_size]
            bsz = len(chunk)
            max_t = ((max(e["mel_len"] for e in chunk) + 99) // 100) * 100
            feats = torch.zeros((bsz, 128, max_t), dtype=torch.float32, device=device)
            fmask = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
            for i, e in enumerate(chunk):
                feats[i, :, : e["mel_len"]] = e["mel"].to(device=device)
                fmask[i, : e["mel_len"]] = 1

            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if beam_size > 1:
                    hyps_ids = model.generate_beam(
                        feats,
                        fmask,
                        bos_id=bos_id,
                        eos_id=eos_id,
                        beam_size=beam_size,
                        max_new_tokens=96,
                        no_repeat_ngram_size=4,
                    )
                else:
                    hyps_ids = model.generate_greedy(
                        feats,
                        fmask,
                        bos_id=bos_id,
                        eos_id=eos_id,
                        max_new_tokens=96,
                        repetition_penalty=1.08,
                        no_repeat_ngram_size=4,
                    )
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = batch_ms / float(max(1, bsz))

            for e, hids in zip(chunk, hyps_ids):
                clean_ids = [tid for tid in hids if 0 <= tid < active_vocab]
                raw_out = tokenizer.decode(clean_ids, skip_special_tokens=False)
                hyp = extract_transcript_text(raw_out).strip()
                r = e["row"]
                entry = {
                    "id": r["id"],
                    "category": r.get("category", ""),
                    "hyp": hyp,
                    "raw_out": raw_out,
                    "audio_sec": round(e["dur_sec"], 3),
                    "infer_ms": round(per_item_ms, 2),
                }
                preds_map[r["id"]] = entry
                preds_list.append(entry)
                if e["orig_idx"] in (0, 100, 200, 300):
                    samples.append((hyp, str(r.get("text", ""))))

        rep = score_asr.score_predictions(self.rows, preds_map, norm_mode="dual")
        rep["_samples"] = samples
        return rep, preds_list


@torch.no_grad()
def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.999) -> None:
    for k, v in model.state_dict().items():
        if k in ema_state and torch.is_floating_point(v):
            ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            ema_state[k] = v.detach().clone()


def prepare_pruned_tokenizer(
    teacher_id: str,
    out_dir: Path,
    *,
    target_vocab_size: int = 16384,
) -> tuple[Path, list[int], dict[int, int], int, int]:
    """Create or reload BPE-closure pruned Qwen3 tokenizer + `kept_old_ids` + `eos_id`."""
    tok_dir = out_dir / "pruned_tokenizer"
    tok_json_p = tok_dir / "tokenizer.json"
    meta_p = tok_dir / "vocab_meta.json"

    if tok_json_p.is_file() and meta_p.is_file():
        vm = json.loads(meta_p.read_text(encoding="utf-8"))
        kept_old_ids = [int(x) for x in vm["kept_old_ids"]]
        old_to_new = {int(k): int(v) for k, v in vm["old_to_new"].items()}
        return tok_json_p, kept_old_ids, old_to_new, int(vm["eos_id"]), int(vm["teacher_pad_id"])

    tok_dir.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(teacher_id)
    base_tok = proc.tokenizer
    raw_tj_path = hf_hub_download(repo_id=teacher_id, filename="tokenizer.json")
    tj = json.loads(Path(raw_tj_path).read_text(encoding="utf-8"))

    new_tj, kept_old_ids, old_to_new = build_pruned_bpe_vocab(
        tj, base_tok, target_vocab_size=target_vocab_size
    )
    tok_json_p.write_text(json.dumps(new_tj, ensure_ascii=False), encoding="utf-8")

    im_end_old = int(base_tok.convert_tokens_to_ids("<|im_end|>"))
    if im_end_old not in old_to_new:
        raise RuntimeError("<|im_end|> missing from pruned vocabulary!")
    eos_id = int(old_to_new[im_end_old])
    teacher_pad_id = int(base_tok.pad_token_id if base_tok.pad_token_id is not None else im_end_old)

    meta_p.write_text(
        json.dumps(
            {
                "teacher_id": teacher_id,
                "active_vocab_size": len(kept_old_ids),
                "eos_id": eos_id,
                "im_end_old_id": im_end_old,
                "teacher_pad_id": teacher_pad_id,
                "kept_old_ids": kept_old_ids,
                "old_to_new": {str(k): v for k, v in old_to_new.items()},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return tok_json_p, kept_old_ids, old_to_new, eos_id, teacher_pad_id


def safe_save_torch(obj: dict[str, Any], path: Path, local_tmp: Path) -> None:
    local_tmp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, str(local_tmp))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = path.with_suffix(path.suffix + ".tmp")
    shutil.copy2(local_tmp, tmp_dst)
    tmp_dst.replace(path)
    local_tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Route-A Flagship: KVoice-ASR-Distil-AED (18L AuT + 6L Cross-Attn KL)")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True, help="Directory with sota_shards_qwen3_labels/")
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-cache-dir", type=Path, default=Path("/content/shard_cache_distil"))
    parser.add_argument("--teacher-id", type=str, default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--d-dec", type=int, default=512)
    parser.add_argument("--num-decoder-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=16000)
    parser.add_argument("--freeze-enc-steps", type=int, default=10000, help="Phase 1 shared-encoder KL steps")
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--enc-lr", type=float, default=1.5e-5)
    parser.add_argument("--alpha-kl", type=float, default=0.75, help="Distil-Whisper KL weight (CE weight = 1 - alpha_kl)")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--ctc-weight", type=float, default=0.20)
    parser.add_argument("--feat-mse-weight", type=float, default=0.20, help="Phase 2 audio-feature MSE anchor")
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--qat-start-frac", type=float, default=0.75, help="Ramp INT4 Fake-QAT on audio_tower in final 25%")
    parser.add_argument("--qat-block-size", type=int, default=64)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--val-loss-every", type=int, default=500)
    parser.add_argument("--eval-every-steps", type=int, default=2000)
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--offline-beam-size", type=int, default=4)
    parser.add_argument("--eval-max-per-cat", type=int, default=0, help="0 = full 400-clip eval; >0 for smoke test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(f"--require-cuda set but CUDA unavailable! CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paired_shards = discover_labeled_shard_pairs(args.shards_dir, args.labels_dir)
    n_pairs = sum(len(v) for v in paired_shards.values())
    if n_pairs == 0:
        raise RuntimeError(f"No labeled shard pairs found in shards={args.shards_dir} labels={args.labels_dir}!")

    tok_json_p, kept_old_ids_list, _old_to_new, eos_id, teacher_pad_id = prepare_pruned_tokenizer(
        args.teacher_id, args.out_dir, target_vocab_size=args.vocab_size
    )
    tokenizer = Tokenizer.from_file(str(tok_json_p))
    active_vocab = len(kept_old_ids_list)
    bos_id = active_vocab
    pad_id = active_vocab + 1
    aed_vocab_size = active_vocab + 2
    ctc_blank_id = active_vocab
    ctc_vocab_size = active_vocab + 1

    print(
        f"[Distil-AED-6L] Device={device} (FP32 master + amp={amp_dtype}) | "
        f"active_vocab={active_vocab} (eos={eos_id}, bos={bos_id}, pad={pad_id}) | "
        f"labeled_shards={n_pairs} ({ {k: len(v) for k, v in paired_shards.items()} })",
        flush=True,
    )

    # Load frozen Apache-2.0 Teacher once (only ~1.2 GB VRAM in BF16!)
    processor = AutoProcessor.from_pretrained(args.teacher_id)
    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.teacher_id, dtype=amp_dtype, use_kernels=False
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    prefix_old_ids, audio_pad_old_id, suffix_old_ids = extract_teacher_prompt_template(processor, teacher)

    kept_old_ids = torch.tensor(kept_old_ids_list, dtype=torch.long, device=device)
    teacher_vocab_size = int(teacher.lm_head.out_features)
    in_kept_mask = torch.zeros((max(teacher_vocab_size, int(kept_old_ids.max().item()) + 1),), dtype=torch.bool, device=device)
    in_kept_mask[kept_old_ids] = True

    # Construct Student: fresh FP32 copy of Apache-2.0 18L AuT-184M + 6L Cross-Attn Decoder
    import copy

    student_audio_tower = copy.deepcopy(teacher.model.audio_tower).to(device=device, dtype=torch.float32)
    model = AuT2LAEDModel(
        student_audio_tower,
        aed_vocab_size=aed_vocab_size,
        ctc_vocab_size=ctc_vocab_size,
        d_dec=args.d_dec,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        max_target_len=256,
        dropout=0.1,
    ).to(device=device, dtype=torch.float32)

    # SVD-initialize weight-tied embeddings from Qwen3-ASR-0.6B's own bilingual embeddings!
    with torch.no_grad():
        teacher_emb = teacher.model.get_input_embeddings().weight.index_select(0, kept_old_ids)
        model.init_embeddings_from_svd(teacher_emb)
    print(f"[Distil-AED-6L] SVD-initialized {active_vocab} bilingual embeddings from {args.teacher_id}", flush=True)

    meta = {
        "arch": "kvoice_distil_aed",
        "teacher_id": args.teacher_id,
        "active_vocab_size": active_vocab,
        "aed_vocab_size": aed_vocab_size,
        "ctc_vocab_size": ctc_vocab_size,
        "ctc_blank_id": ctc_blank_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "d_dec": args.d_dec,
        "num_decoder_layers": args.num_decoder_layers,
        "num_heads": args.num_heads,
        "ffn_dim": args.ffn_dim,
    }
    (args.out_dir / "distil_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    enc_params = list(model.audio_tower.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("audio_tower.")]
    n_enc = sum(p.numel() for p in enc_params)
    n_dec = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("audio_tower.") and not n.startswith("aux_ctc_head."))
    n_aux = sum(p.numel() for p in model.aux_ctc_head.parameters())
    print(
        f"[Distil-AED-6L] Params: enc={n_enc/1e6:.2f}M | deployed_6L_dec={n_dec/1e6:.2f}M "
        f"(~{n_enc*0.52/1e6 + n_dec*1.0/1e6:.1f} MB INT4-Enc+INT8-Dec) | train_only_aux_ctc={n_aux/1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.head_lr},
            {"params": enc_params, "lr": args.enc_lr},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )

    ema_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    qat_hook = FakeINT4Hook(model.audio_tower, block_size=args.qat_block_size)

    latest_ckpt = args.out_dir / "latest.pt"
    best_ckpt = args.out_dir / "best.pt"
    hist_path = args.out_dir / "history.json"
    global_step = 0
    best_norm_mer = float("inf")
    history: list[dict[str, Any]] = []

    if latest_ckpt.is_file():
        ck = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        if "ema_state_dict" in ck:
            ema_state = {k: v.to(device) for k, v in ck["ema_state_dict"].items()}
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        global_step = int(ck.get("global_step", 0))
        best_norm_mer = float(ck.get("best_norm_mer", float("inf")))
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        print(f"[Distil-AED resume] step={global_step}, best_norm_mer={best_norm_mer*100:.2f}%", flush=True)

    # Pre-cache sorted 400-clip eval_frozen mels in RAM once!
    t_ec = time.perf_counter()
    eval_cache = CachedFrozenEval(args.eval_dir, tokenizer, max_per_category=args.eval_max_per_cat)
    print(f"[Distil-AED] Pre-cached {len(eval_cache.entries)} duration-sorted eval clips in {time.perf_counter()-t_ec:.1f}s", flush=True)

    warmup_steps = min(500, max(50, int(args.total_steps * 0.03)))
    enc_warmup_steps = 500
    qat_start_step = int(args.total_steps * args.qat_start_frac)

    def set_step_schedule(step: int) -> tuple[float, float, float]:
        if step < warmup_steps:
            mult = float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, args.total_steps - warmup_steps))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        h_lr = args.head_lr * mult
        if step < args.freeze_enc_steps:
            e_lr = 0.0
        else:
            enc_ramp = min(1.0, float(step - args.freeze_enc_steps + 1) / float(enc_warmup_steps))
            e_lr = args.enc_lr * mult * enc_ramp
        optimizer.param_groups[0]["lr"] = h_lr
        optimizer.param_groups[1]["lr"] = e_lr
        enc_req = step >= args.freeze_enc_steps
        for p in enc_params:
            p.requires_grad = enc_req
        if step >= qat_start_step and enc_req:
            qat_alpha = min(1.0, float(step - qat_start_step + 1) / float(max(1, (args.total_steps - qat_start_step) // 2)))
        else:
            qat_alpha = 0.0
        qat_hook.set_alpha(qat_alpha)
        return h_lr, e_lr, qat_alpha

    def save_ckpt(path: Path) -> None:
        safe_save_torch(
            {
                "global_step": global_step,
                "best_norm_mer": best_norm_mer,
                "meta": meta,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema_state_dict": {k: v.detach().cpu() for k, v in ema_state.items()},
                "optimizer": optimizer.state_dict(),
            },
            path,
            args.local_cache_dir / f"save_{path.name}",
        )

    ds = BalancedDistilShardDataset(
        paired_shards,
        tok_json_p,
        local_cache_dir=args.local_cache_dir,
        seed=args.seed + global_step,
        concat_cs_prob=0.12,
        spec_augment=True,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=make_distil_collate(bos_id, pad_id),
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    sum_ce = sum_kl = sum_ctc = sum_mse = 0.0
    n_micro = 0
    accum = 0
    T = float(args.temperature)

    for batch in loader:
        if global_step >= args.total_steps:
            break
        h_lr, e_lr, qat_alpha = set_step_schedule(global_step)
        enc_frozen = global_step < args.freeze_enc_steps
        if enc_frozen:
            model.audio_tower.eval()
        else:
            model.audio_tower.train()

        feats = batch["input_features"].to(device=device, non_blocking=True)
        fmask = batch["input_features_mask"].to(device=device, non_blocking=True)
        dec_in = batch["decoder_input_ids"].to(device=device, non_blocking=True)
        dec_tgt = batch["decoder_targets"].to(device=device, non_blocking=True)
        tgt_lens = batch["target_lens"].to(device=device, non_blocking=True)
        ctc_tgt = batch["ctc_targets"].to(device=device, non_blocking=True)
        ctc_lens = batch["ctc_lens"].to(device=device, non_blocking=True)

        # 1. Encoder forward (ZERO duplicate compute in Phase 1!)
        if enc_frozen:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_enc_out, enc_lens, packed_audio = encode_aut_padded(
                    teacher.model.audio_tower, feats, fmask, return_packed=True
                )
            s_enc_out = t_enc_out.detach()
            loss_mse = torch.zeros((), device=device, dtype=torch.float32)
        else:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_enc_out, enc_lens, packed_audio = encode_aut_padded(
                    teacher.model.audio_tower, feats, fmask, return_packed=True
                )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                s_enc_out, _ = encode_aut_padded(model.audio_tower, feats, fmask)
            # Masked audio-feature MSE anchor protects 40M-hour acoustic representations
            max_te = s_enc_out.shape[1]
            e_valid = (torch.arange(max_te, device=device).unsqueeze(0) < enc_lens.unsqueeze(1)).unsqueeze(-1)
            mse_diff = ((s_enc_out.float() - t_enc_out.float()) ** 2) * e_valid
            loss_mse = mse_diff.sum() / (e_valid.sum().clamp_min(1) * s_enc_out.shape[-1])

        # 2. Online Teacher-Forced Soft Logits (exact 1-to-1 aligned over `kept_old_ids`)
        t_logits_kept, valid_kl_mask = compute_teacher_aligned_logits(
            teacher,
            packed_audio,
            enc_lens,
            dec_tgt,
            tgt_lens,
            kept_old_ids=kept_old_ids,
            in_kept_mask=in_kept_mask,
            prefix_old_ids=prefix_old_ids,
            audio_pad_old_id=audio_pad_old_id,
            suffix_old_ids=suffix_old_ids,
            teacher_pad_id=teacher_pad_id,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )

        # 3. Student 6L Cross-Attn Decoder + Aux CTC forward
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            aed_logits, ctc_logits, ctc_out_lens = model.forward_from_enc(
                s_enc_out, enc_lens, dec_in, enc_noise_std=0.015
            )

        # 4. Distil-Whisper Joint Loss (CE + Masked Soft KL + Aux CTC + Phase-2 Feature MSE)
        s_logits_f32 = aed_logits.float()
        loss_ce = F.cross_entropy(
            s_logits_f32.reshape(-1, aed_vocab_size),
            dec_tgt.reshape(-1),
            ignore_index=pad_id,
            label_smoothing=args.label_smoothing,
        )

        kl_mask = valid_kl_mask & (dec_tgt != pad_id)
        if kl_mask.any():
            s_active = s_logits_f32[..., :active_vocab][kl_mask]  # (N_kl, V_active)
            t_active = t_logits_kept[kl_mask]  # (N_kl, V_active)
            t_logp = F.log_softmax(t_active / T, dim=-1)
            t_prob = t_logp.exp()
            s_logp = F.log_softmax(s_active / T, dim=-1)
            loss_kl = (t_prob * (t_logp - s_logp)).sum(dim=-1).mean() * (T * T)
        else:
            loss_kl = torch.zeros((), device=device, dtype=torch.float32)

        ctc_logp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        loss_ctc = F.ctc_loss(
            ctc_logp, ctc_tgt, ctc_out_lens.long(), ctc_lens,
            blank=ctc_blank_id, reduction="mean", zero_infinity=True,
        )

        total_loss = (
            (1.0 - args.alpha_kl) * loss_ce
            + args.alpha_kl * loss_kl
            + args.ctc_weight * loss_ctc
            + (args.feat_mse_weight * loss_mse if not enc_frozen else 0.0)
        )
        loss = total_loss / float(args.grad_accum)

        if torch.isfinite(loss):
            loss.backward()
            sum_ce += float(loss_ce.item())
            sum_kl += float(loss_kl.item())
            sum_ctc += float(loss_ctc.item())
            sum_mse += float(loss_mse.item())
            n_micro += 1
            accum += 1

        if accum >= args.grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            global_step += 1
            update_ema(ema_state, model, decay=min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))

            if global_step in (1, 20, 100) or global_step % 200 == 0:
                el = time.perf_counter() - t0
                phase = "P1-FrozenEnc" if global_step < args.freeze_enc_steps else f"P2-Joint(qat={qat_alpha:.2f})"
                print(
                    f"  [Distil step {global_step}/{args.total_steps} | {phase}] "
                    f"ce={sum_ce/max(1,n_micro):.3f} kl={sum_kl/max(1,n_micro):.3f} "
                    f"ctc={sum_ctc/max(1,n_micro):.3f} mse={sum_mse/max(1,n_micro):.4f} "
                    f"lr_h={h_lr:.2e} lr_e={e_lr:.2e} ({el:.0f}s)",
                    flush=True,
                )
                sum_ce = sum_kl = sum_ctc = sum_mse = 0.0
                n_micro = 0

            # Fast ~2s teacher-forced val_loss probe every 500 steps
            if args.val_loss_every > 0 and global_step % args.val_loss_every == 0:
                t_vl = time.perf_counter()
                orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=False)
                val_ce, val_acc = eval_cache.compute_val_loss(
                    model, bos_id=bos_id, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
                )
                model.load_state_dict(orig_sd, strict=False)
                model.train()
                print(
                    f"  [VAL PROBE step={global_step} ({time.perf_counter()-t_vl:.1f}s)] "
                    f"ema_val_ce={val_ce:.4f} | ema_tok_acc={val_acc*100:.2f}%",
                    flush=True,
                )

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_ckpt(latest_ckpt)
                print(f"  [Distil ckpt] Saved latest at step {global_step} -> {latest_ckpt}", flush=True)

            # Single length-bucketed EMA greedy decode on Evaluator v2 every 2,000 steps
            if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0 or global_step == args.total_steps):
                t_ev = time.perf_counter()
                orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=False)
                rep, preds_list = eval_cache.evaluate_decode(
                    model,
                    tokenizer,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    active_vocab=active_vocab,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    batch_size=32,
                    beam_size=1,
                )
                model.load_state_dict(orig_sd, strict=False)
                model.train()
                ev_s = time.perf_counter() - t_ev

                ov_raw = rep["overall"]
                ov_norm = rep["overall_norm"]
                pc_norm = rep["per_category_norm"]
                norm_mer = float(ov_norm["mer"])
                macro_norm = float(ov_norm["macro_mer"])
                raw_mer = float(ov_raw["mer"])
                ier = float(ov_norm["ier"])
                dup5 = float(ov_norm["rep_5gram_rate"])
                rtfx = rep["performance"].get("rtfx")

                row = {
                    "step": global_step,
                    "norm_mer": round(norm_mer, 4),
                    "macro_norm_mer": round(macro_norm, 4),
                    "raw_mer": round(raw_mer, 4),
                    "ascend_norm": round(pc_norm["eval_ascend_cs"]["mer"], 4),
                    "zh_norm": round(pc_norm["eval_fleurs_zh"]["mer"], 4),
                    "en_norm": round(pc_norm["eval_fleurs_en"]["mer"], 4),
                    "lib_norm": round(pc_norm["eval_librispeech_other"]["mer"], 4),
                    "ier": round(ier, 4),
                    "rep_5gram_rate": round(dup5, 4),
                    "rtfx": rtfx,
                    "eval_sec": round(ev_s, 1),
                }
                history.append(row)
                hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
                alarm = " [ALERT: HIGH IER/LOOP!]" if (ier > 0.15 or dup5 > 0.03) else ""
                print(
                    f"  >>> [Distil EVAL-v2 step={global_step} ({ev_s:.1f}s)]{alarm}\n"
                    f"      NORM={norm_mer*100:.2f}% (Macro={macro_norm*100:.2f}%) | RAW={raw_mer*100:.2f}% | "
                    f"IER={ier*100:.2f}% | 5Dup={dup5*100:.2f}% | RTFx={rtfx}x\n"
                    f"      [NORM breakdown] ASCEND={row['ascend_norm']*100:.2f}% | ZH={row['zh_norm']*100:.2f}% | "
                    f"EN={row['en_norm']*100:.2f}% | LIB={row['lib_norm']*100:.2f}%",
                    flush=True,
                )
                for si, (hy, rf) in enumerate(rep.get("_samples", [])[:3]):
                    print(f"      [sample {si}] hyp={hy!r} | ref={rf!r}", flush=True)

                save_ckpt(latest_ckpt)
                if norm_mer <= best_norm_mer:
                    best_norm_mer = norm_mer
                    save_ckpt(best_ckpt)
                    preds_path = args.out_dir / "best_eval_preds.jsonl"
                    preds_path.write_text(
                        "\n".join(json.dumps(x, ensure_ascii=False) for x in preds_list) + "\n",
                        encoding="utf-8",
                    )
                    print(f"  *** Saved NEW BEST Distil-AED-6L (NormMER={best_norm_mer*100:.2f}%, Raw={raw_mer*100:.2f}%) -> {best_ckpt}", flush=True)

    # Post-training offline Beam Search evaluation on best.pt EMA weights
    final_summary: dict[str, Any] = {"best_greedy_norm_mer": round(best_norm_mer, 4), "total_steps": global_step}
    if best_ckpt.is_file() and args.offline_beam_size > 1:
        print(f"\n[Offline Beam-{args.offline_beam_size}] Evaluating best.pt EMA weights on 400 clips...", flush=True)
        ck = torch.load(str(best_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ck.get("ema_state_dict", ck["state_dict"]), strict=False)
        qat_hook.set_alpha(0.0)
        t_b = time.perf_counter()
        rep_b, preds_b = eval_cache.evaluate_decode(
            model,
            tokenizer,
            bos_id=bos_id,
            eos_id=eos_id,
            active_vocab=active_vocab,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            batch_size=16,
            beam_size=args.offline_beam_size,
        )
        b_s = time.perf_counter() - t_b
        ovn = rep_b["overall_norm"]
        ovr = rep_b["overall"]
        pcn = rep_b["per_category_norm"]
        final_summary["beam_eval"] = {
            "beam_size": args.offline_beam_size,
            "norm_mer": ovn["mer"],
            "macro_norm_mer": ovn["macro_mer"],
            "raw_mer": ovr["mer"],
            "ascend_norm": pcn["eval_ascend_cs"]["mer"],
            "zh_norm": pcn["eval_fleurs_zh"]["mer"],
            "en_norm": pcn["eval_fleurs_en"]["mer"],
            "lib_norm": pcn["eval_librispeech_other"]["mer"],
            "ier": ovn["ier"],
            "rep_5gram_rate": ovn["rep_5gram_rate"],
            "eval_sec": round(b_s, 1),
        }
        (args.out_dir / f"best_eval_beam{args.offline_beam_size}_preds.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in preds_b) + "\n",
            encoding="utf-8",
        )
        print(
            f"  >>> [OFFLINE BEAM-{args.offline_beam_size} ({b_s:.1f}s)] "
            f"NORM={ovn['mer']*100:.2f}% (Macro={ovn['macro_mer']*100:.2f}%) | RAW={ovr['mer']*100:.2f}% | "
            f"ASCEND={pcn['eval_ascend_cs']['mer']*100:.2f}% | ZH={pcn['eval_fleurs_zh']['mer']*100:.2f}% | "
            f"EN={pcn['eval_fleurs_en']['mer']*100:.2f}% | LIB={pcn['eval_librispeech_other']['mer']*100:.2f}%",
            flush=True,
        )

    (args.out_dir / "DONE.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Distil-AED-6L DONE] {final_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
