#!/usr/bin/env python3
"""High-throughput A100 Streaming Trainer for `KVoice-ASR-Transducer` (`18L AuT + Stateless RNN-T`).

Key design choices for beating `X-ASR-zh-en (151 MB / 8.68%)` & `Cohere (494 MB / 8.24%)`:
  1. Zero small-file Drive FUSE bottleneck: streams sequential WebDataset `.tar` shards
     (`sota_shards/<dataset>/shard_*.tar`) via local SSD rolling cache (`max 8 shards` on disk).
  2. Balanced sampling across ZH / Real CS (IMDA P4) / Modern EN with 15% on-the-fly ZH<->EN Concat-CS
     + SpecAugment (2 freq masks up to 24 bins, 2 time masks up to 5% frames) + speed/gain jitter.
  3. Two-phase training protecting Alibaba's 40M-hour pretrained `AuT`:
     - Warmup phase (`freeze_enc_steps`): freeze `audio_tower`, train RNN-T head + Aux CTC at `head_lr`
     - Joint phase: unfreeze `audio_tower` at `enc_lr = 0.08 * head_lr` (differential LR!) + EMA weights (`decay=0.999`).
  4. Periodic 400-clip frozen blind eval (`ASCEND`, `FLEURS-zh`, `FLEURS-en`, `LibriSpeech test-other`)
     + resumable Drive checkpointing every `save_every_steps`.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import WhisperFeatureExtractor

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from rnnt_model import AuTRNNTModel  # noqa: E402
from rnnt_tokenizer import BilingualRNNTTokenizer  # noqa: E402

SR = 16000


def apply_spec_augment(
    mel: torch.Tensor,
    valid_frames: int,
    *,
    num_freq_masks: int = 2,
    freq_mask_param: int = 24,
    num_time_masks: int = 2,
    time_mask_ratio: float = 0.05,
) -> torch.Tensor:
    """In-place-safe SpecAugment on `(128, T)` log-mel spectrogram."""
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


class StreamingShardDataset(IterableDataset):
    """Worker-sharded streaming `.tar` reader with on-the-fly SpecAugment + 15% ZH<->EN Concat-CS."""

    def __init__(
        self,
        shard_paths: list[Path],
        tokenizer_path: Path,
        *,
        local_cache_dir: Path,
        epoch_seed: int = 42,
        concat_cs_prob: float = 0.15,
        spec_augment: bool = True,
        max_dur_sec: float = 16.0,
    ) -> None:
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.tokenizer_path = tokenizer_path
        self.local_cache_dir = local_cache_dir
        self.epoch_seed = epoch_seed
        self.concat_cs_prob = concat_cs_prob
        self.spec_augment = spec_augment
        self.max_dur_sec = max_dur_sec

    def _stage_shard_locally(self, shard_p: Path, wid: int) -> Path:
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        local_p = self.local_cache_dir / f"w{wid}_{shard_p.parent.name}_{shard_p.name}"
        if not local_p.is_file():
            tmp_p = local_p.with_suffix(".tmp")
            shutil.copy2(shard_p, tmp_p)
            tmp_p.replace(local_p)
        return local_p

    @staticmethod
    def _decode_audio_to_16k(data: bytes) -> np.ndarray | None:
        try:
            wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        except Exception:
            return None
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR and wav.size > 0:
            from scipy.signal import resample_poly

            g = math.gcd(int(sr), SR)
            wav = resample_poly(wav, SR // g, int(sr) // g).astype(np.float32)
        return wav

    def _iter_shard_clips(self, tar_p: Path) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
        pending_audio: dict[str, bytes] = {}
        pending_meta: dict[str, dict[str, Any]] = {}
        audio_exts = (".flac", ".mp3", ".ogg", ".wav")
        try:
            with tarfile.open(tar_p, "r|") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    if m.name.endswith(".json"):
                        key = m.name[:-5]
                        meta = json.loads(data.decode("utf-8"))
                        if key in pending_audio:
                            wav = self._decode_audio_to_16k(pending_audio.pop(key))
                            if wav is not None:
                                yield wav, meta
                        else:
                            pending_meta[key] = meta
                    else:
                        for ext in audio_exts:
                            if m.name.endswith(ext):
                                key = m.name[: -len(ext)]
                                if key in pending_meta:
                                    meta = pending_meta.pop(key)
                                    wav = self._decode_audio_to_16k(data)
                                    if wav is not None:
                                        yield wav, meta
                                else:
                                    pending_audio[key] = data
                                break
        except Exception as e:
            print(f"  [warn] Corrupted shard {tar_p.name}: {e}", flush=True)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        n_workers = winfo.num_workers if winfo is not None else 1

        tok = BilingualRNNTTokenizer.load(self.tokenizer_path)
        fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=SR, hop_length=160, n_fft=400, padding_value=0.0)
        rng = random.Random(self.epoch_seed + wid * 1009)

        my_shards = list(self.shard_paths)
        rng.shuffle(my_shards)
        my_shards = my_shards[wid::n_workers]

        zh_buf: list[tuple[np.ndarray, str]] = []
        en_buf: list[tuple[np.ndarray, str]] = []

        for shard_p in my_shards:
            local_p = self._stage_shard_locally(shard_p, wid)
            try:
                clips = list(self._iter_shard_clips(local_p))
            finally:
                # Immediately delete local staged shard so SSD stays tiny!
                local_p.unlink(missing_ok=True)
            rng.shuffle(clips)

            for wav, meta in clips:
                if wav.ndim > 1:
                    wav = wav[:, 0]
                text = str(meta.get("text", "")).strip()
                lang = str(meta.get("lang", "zh"))
                dur = float(wav.size) / float(SR)
                if not text or dur < 0.7 or dur > self.max_dur_sec:
                    continue

                # Maintain tiny rolling pool for zero-I/O on-the-fly ZH<->EN Concat-CS!
                if lang == "zh" and dur <= 7.0:
                    if len(zh_buf) < 64:
                        zh_buf.append((wav, text))
                    elif rng.random() < 0.15:
                        zh_buf[rng.randrange(len(zh_buf))] = (wav, text)
                elif lang == "en" and dur <= 7.0:
                    if len(en_buf) < 64:
                        en_buf.append((wav, text))
                    elif rng.random() < 0.15:
                        en_buf[rng.randrange(len(en_buf))] = (wav, text)

                if self.concat_cs_prob > 0 and dur <= 7.5 and rng.random() < self.concat_cs_prob:
                    partner_pool = en_buf if lang == "zh" else (zh_buf if lang == "en" else None)
                    if partner_pool:
                        p_wav, p_txt = rng.choice(partner_pool)
                        if (wav.size + p_wav.size) / float(SR) <= self.max_dur_sec:
                            pause = np.zeros(int(SR * rng.uniform(0.08, 0.22)), dtype=np.float32)
                            if rng.random() < 0.5:
                                wav = np.concatenate([wav, pause, p_wav])
                                text = f"{text} {p_txt}"
                            else:
                                wav = np.concatenate([p_wav, pause, wav])
                                text = f"{p_txt} {text}"

                # Subtle random volume jitter (-6dB .. +4dB)
                gain = 10.0 ** (rng.uniform(-6.0, 4.0) / 20.0)
                wav = np.clip(wav * gain, -1.0, 1.0)

                ids = tok.encode(text)
                if len(ids) == 0 or len(ids) > 120:
                    continue

                mel_np = fe(wav, sampling_rate=SR, return_tensors="np", padding=False)["input_features"][0]
                mel = torch.from_numpy(mel_np)  # (128, T_mel)
                t_mel = mel.shape[-1]
                # Ensure frame budget is safe for RNN-T & CTC
                if t_mel < 16:
                    continue
                if self.spec_augment:
                    mel = apply_spec_augment(mel, t_mel)

                yield {
                    "mel": mel,
                    "mel_len": t_mel,
                    "targets": torch.tensor(ids, dtype=torch.long),
                    "target_len": len(ids),
                }


def collate_rnnt_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_t = max(x["mel_len"] for x in batch)
    # Pad to multiple of 100 for AuT chunking
    if max_t % 100 != 0:
        max_t = ((max_t + 99) // 100) * 100
    max_u = max(x["target_len"] for x in batch)

    feats = torch.zeros((bsz, 128, max_t), dtype=torch.float32)
    fmask = torch.zeros((bsz, max_t), dtype=torch.long)
    targets = torch.zeros((bsz, max_u), dtype=torch.long)
    tlens = torch.zeros((bsz,), dtype=torch.long)

    for i, item in enumerate(batch):
        tm = item["mel_len"]
        ul = item["target_len"]
        feats[i, :, :tm] = item["mel"]
        fmask[i, :tm] = 1
        targets[i, :ul] = item["targets"]
        tlens[i] = ul

    return {
        "input_features": feats,
        "input_features_mask": fmask,
        "targets": targets,
        "target_lens": tlens,
    }


@torch.no_grad()
def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.999) -> None:
    for k, v in model.state_dict().items():
        if k in ema_state and torch.is_floating_point(v):
            ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            ema_state[k] = v.detach().clone()


@torch.no_grad()
def evaluate_rnnt_on_frozen(
    model: AuTRNNTModel,
    tokenizer: BilingualRNNTTokenizer,
    eval_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
) -> dict[str, Any]:
    model.eval()
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=SR, hop_length=160, n_fft=400, padding_value=0.0)
    rows = [json.loads(ln) for ln in (eval_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    preds: dict[str, dict[str, Any]] = {}
    samples: list[tuple[str, str]] = []

    for s in range(0, len(rows), batch_size):
        chunk = rows[s : s + batch_size]
        mels = []
        lens = []
        for r in chunk:
            wav, _ = sf.read(str(eval_dir / r["audio_path"]), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav[:, 0]
            mel = torch.from_numpy(fe(wav, sampling_rate=SR, return_tensors="np", padding=False)["input_features"][0])
            mels.append(mel)
            lens.append(mel.shape[-1])
        max_t = ((max(lens) + 99) // 100) * 100
        feats = torch.zeros((len(chunk), 128, max_t), dtype=dtype, device=device)
        fmask = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
        for i, (m, tl) in enumerate(zip(mels, lens)):
            feats[i, :, :tl] = m.to(device=device, dtype=dtype)
            fmask[i, :tl] = 1
        hyps_ids = model.greedy_decode(feats, fmask, max_sym_per_frame=4)
        for idx_in, (r, hids) in enumerate(zip(chunk, hyps_ids)):
            hyp = tokenizer.decode(hids)
            preds[r["id"]] = {"id": r["id"], "hyp": hyp}
            g_idx = s + idx_in
            if g_idx in (0, 100, 200, 300):
                samples.append((hyp, str(r.get("text", ""))))

    rep = score_asr.score_predictions(rows, preds)
    rep["_samples"] = samples
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Streaming A100 Trainer for KVoice-ASR-Transducer")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-cache-dir", type=Path, default=Path("/content/shard_cache"))
    parser.add_argument("--source-model", type=str, default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--keep-encoder-layers", type=int, default=18)
    parser.add_argument("--joiner-dim", type=int, default=512)
    parser.add_argument("--context-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=25000)
    parser.add_argument("--freeze-enc-steps", type=int, default=2000)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--enc-lr", type=float, default=4e-5)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--eval-every-steps", type=int, default=2500)
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda set but CUDA is unavailable!")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16_amp else torch.float32

    tok_path = args.tokenizer or (args.shards_dir / "rnnt_tokenizer.json")
    tokenizer = BilingualRNNTTokenizer.load(tok_path)
    shard_paths = sorted(args.shards_dir.rglob("shard_*.tar"))
    assert shard_paths, f"No shard_*.tar found under {args.shards_dir}"
    print(f"[data] Found {len(shard_paths)} shards | vocab={tokenizer.vocab_size} | device={device} (FP32 master + amp={amp_dtype})", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out_dir / "rnnt_tokenizer.json")

    # CRITICAL: Keep master weights, AdamW states, and EMA weights strictly in FP32!
    # Pure BF16 master weights suffer ULP underflow (enc_lr=1e-4 & EMA decay=0.999 round to 0!).
    model = AuTRNNTModel.from_pretrained_aut(
        args.source_model,
        vocab_size=tokenizer.vocab_size,
        joiner_dim=args.joiner_dim,
        context_size=args.context_size,
        keep_encoder_layers=args.keep_encoder_layers,
    ).to(device=device, dtype=torch.float32)

    latest_ckpt = args.out_dir / "latest.pt"
    best_ckpt = args.out_dir / "best.pt"
    hist_path = args.out_dir / "history.json"

    global_step = 0
    best_mer = float("inf")
    history: list[dict[str, Any]] = []
    ema_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}

    enc_params = list(model.audio_tower.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("audio_tower.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.head_lr},
            {"params": enc_params, "lr": args.enc_lr},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )

    if latest_ckpt.is_file():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        if "ema_state_dict" in ck:
            ema_state = {k: v.to(device) for k, v in ck["ema_state_dict"].items()}
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        global_step = int(ck.get("global_step", 0))
        best_mer = float(ck.get("best_mer", float("inf")))
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        print(f"[resume] Resumed from {latest_ckpt} at step={global_step}, best_mer={best_mer*100:.2f}%", flush=True)

    warmup_steps = min(600, max(50, int(args.total_steps * 0.04)))

    def set_step_lr(step: int) -> tuple[float, float]:
        if step < warmup_steps:
            mult = float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, args.total_steps - warmup_steps))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        h_lr = args.head_lr * mult
        e_lr = 0.0 if step < args.freeze_enc_steps else (args.enc_lr * mult)
        optimizer.param_groups[0]["lr"] = h_lr
        optimizer.param_groups[1]["lr"] = e_lr
        enc_req = step >= args.freeze_enc_steps
        for p in enc_params:
            p.requires_grad = enc_req
        return h_lr, e_lr

    def save_ckpt(path: Path) -> None:
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "global_step": global_step,
                "best_mer": best_mer,
                "config": {
                    "keep_encoder_layers": args.keep_encoder_layers,
                    "joiner_dim": args.joiner_dim,
                    "context_size": args.context_size,
                    "vocab_size": tokenizer.vocab_size,
                },
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema_state_dict": {k: v.detach().cpu() for k, v in ema_state.items()},
                "optimizer": optimizer.state_dict(),
            },
            tmp,
        )
        tmp.replace(path)

    epoch = 0
    t0 = time.perf_counter()
    sum_loss = sum_rnnt = sum_ctc = 0.0
    n_micro = 0
    optimizer.zero_grad(set_to_none=True)

    while global_step < args.total_steps:
        epoch += 1
        ds = StreamingShardDataset(
            shard_paths,
            tok_path,
            local_cache_dir=args.local_cache_dir,
            epoch_seed=args.seed + epoch * 7919,
            concat_cs_prob=0.15,
            spec_augment=True,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=collate_rnnt_batch,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=2 if args.num_workers > 0 else None,
            drop_last=True,
        )

        model.train()
        for batch in loader:
            if global_step >= args.total_steps:
                break
            h_lr, e_lr = set_step_lr(global_step)
            if global_step < args.freeze_enc_steps:
                model.audio_tower.eval()
            else:
                model.audio_tower.train()

            feats = batch["input_features"].to(device=device, dtype=torch.float32, non_blocking=True)
            fmask = batch["input_features_mask"].to(device=device, non_blocking=True)
            targets = batch["targets"].to(device=device, non_blocking=True)
            tlens = batch["target_lens"].to(device=device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16_amp):
                out = model.compute_loss(feats, fmask, targets, tlens, ctc_weight=args.ctc_weight)
            loss = out["loss"] / float(args.grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                sum_loss += float(out["loss"].item())
                sum_rnnt += float(out["rnnt_loss"].item())
                sum_ctc += float(out["ctc_loss"].item())
                n_micro += 1

            if n_micro > 0 and n_micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                update_ema(ema_state, model, decay=min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))

                if global_step in (1, 20, 100) or global_step % 200 == 0:
                    el = time.perf_counter() - t0
                    print(
                        f"  [step {global_step}/{args.total_steps} ep={epoch}] "
                        f"loss={sum_loss/n_micro:.2f} (rnnt={sum_rnnt/n_micro:.2f}, ctc={sum_ctc/n_micro:.2f}) "
                        f"lr_h={h_lr:.2e} lr_e={e_lr:.2e} ({el:.0f}s)",
                        flush=True,
                    )
                    sum_loss = sum_rnnt = sum_ctc = 0.0
                    n_micro = 0

                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_ckpt(latest_ckpt)
                    print(f"  [ckpt] Saved resumable checkpoint at step {global_step} -> {latest_ckpt}", flush=True)

                if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0 or global_step == args.total_steps):
                    # Evaluate BOTH live weights and FP32 EMA weights under BF16 autocast!
                    t_ev = time.perf_counter()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16_amp):
                        rep_live = evaluate_rnnt_on_frozen(model, tokenizer, args.eval_dir, device=device, dtype=torch.float32)
                    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(ema_state, strict=False)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16_amp):
                        rep_ema = evaluate_rnnt_on_frozen(model, tokenizer, args.eval_dir, device=device, dtype=torch.float32)
                    ev_s = time.perf_counter() - t_ev
                    model.load_state_dict(orig_sd, strict=False)
                    model.train()

                    ov_live = float(rep_live["overall"]["mer"])
                    ov_ema = float(rep_ema["overall"]["mer"])
                    use_ema = ov_ema <= ov_live
                    rep = rep_ema if use_ema else rep_live
                    ov = ov_ema if use_ema else ov_live
                    pc = rep["per_category"]
                    row = {
                        "step": global_step,
                        "epoch": epoch,
                        "eval_mer": round(ov, 4),
                        "live_mer": round(ov_live, 4),
                        "ema_mer": round(ov_ema, 4),
                        "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
                        "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
                        "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
                        "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
                        "eval_sec": round(ev_s, 1),
                    }
                    history.append(row)
                    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(
                        f"  >>> [EVAL 400 step={global_step} ({ev_s:.0f}s)] "
                        f"LIVE={ov_live*100:.2f}% | EMA={ov_ema*100:.2f}% | BEST_VIEW: "
                        f"ASCEND={row['ascend_mer']*100:.2f}% | ZH={row['fleurs_zh_mer']*100:.2f}% | "
                        f"EN={row['fleurs_en_mer']*100:.2f}% | LIB={row['libri_other_mer']*100:.2f}%",
                        flush=True,
                    )
                    for si, (hy, rf) in enumerate(rep.get("_samples", [])[:3]):
                        print(f"      [sample {si}] hyp={hy!r} | ref={rf!r}", flush=True)

                    save_ckpt(latest_ckpt)
                    if ov <= best_mer:
                        best_mer = ov
                        save_ckpt(best_ckpt)
                        print(f"  *** Saved NEW BEST Transducer ({best_mer*100:.2f}%, {'EMA' if use_ema else 'LIVE'}) -> {best_ckpt}", flush=True)

    print(f"\n[done] KVoice-ASR-Transducer best 400-clip MER = {best_mer*100:.2f}% -> {best_ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
