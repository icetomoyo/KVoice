#!/usr/bin/env python3
"""Candidate 2 (`KVoice-ASR-AuT-AED-4L`): 18L Apache-2.0 AuT-184M + 4L Cross-Attention Decoder (Distil-Whisper Paradigm).

Why Candidate 2 matches `Qwen3-ASR`'s native architecture:
  1. Alibaba's 40M-hour 18L `AuT-184M` (12.5 Hz) was pretrained end-to-end with an autoregressive
     decoder (scoring `5.75%` in Qwen3-ASR-0.6B), NOT monotonic CTC/RNN-T.
  2. Replaces the 440M 28L Qwen3 LLM with a compact 4-layer Cross-Attention Transformer Decoder
     (`d=512, h=8, ffn=1536`, weight-tied 5,074-token bilingual vocab -> only `~17.7M` params / `~18 MB` INT8!).
  3. Total model size: `~107 MB` INT4 (`89 MB` AuT + `18 MB` Decoder) or `~186 MB` INT8!
  4. Training: FP32 master weights + BF16 autocast + FP32 EMA + Cross-dataset balanced 2,259h lake
     + `0.3 * Aux 2x-Upsample CTC` (alignment anchor, discarded at export) + `label_smoothing=0.05`
     + gentle differential LR (`head_lr=6e-4 -> 4e-4`, `enc_lr=2.5e-5` after 1,000-step warmup).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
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
from aut_models import AuT2LAEDModel, load_aut184_encoder  # noqa: E402
from rnnt_tokenizer import BilingualRNNTTokenizer  # noqa: E402
from sota_shard_stream import BalancedShardClipIterator, SR, discover_dataset_shards  # noqa: E402


def apply_spec_augment(
    mel: torch.Tensor,
    valid_frames: int,
    *,
    num_freq_masks: int = 2,
    freq_mask_param: int = 20,
    num_time_masks: int = 2,
    time_mask_ratio: float = 0.06,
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


class BalancedAEDStreamDataset(IterableDataset):
    """Cross-dataset balanced 128-mel stream for `AuT-AED-4L` using clean unified bilingual tokens."""

    def __init__(
        self,
        grouped_shards: dict[str, list[Path]],
        tokenizer_path: Path,
        *,
        local_cache_dir: Path,
        seed: int = 42,
        concat_cs_prob: float = 0.12,
        spec_augment: bool = True,
        max_dur_sec: float = 16.0,
    ) -> None:
        super().__init__()
        self.grouped_shards = grouped_shards
        self.tokenizer_path = tokenizer_path
        self.local_cache_dir = local_cache_dir
        self.seed = seed
        self.concat_cs_prob = concat_cs_prob
        self.spec_augment = spec_augment
        self.max_dur_sec = max_dur_sec

    def __iter__(self) -> Iterator[dict[str, Any]]:
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        n_workers = winfo.num_workers if winfo is not None else 1

        tok = BilingualRNNTTokenizer.load(self.tokenizer_path)
        fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=SR, hop_length=160, n_fft=400, padding_value=0.0)
        clip_iter = BalancedShardClipIterator(
            self.grouped_shards,
            local_cache_dir=self.local_cache_dir,
            seed=self.seed,
            wid=wid,
            n_workers=n_workers,
            concat_cs_prob=self.concat_cs_prob,
            max_dur_sec=self.max_dur_sec,
            clean_text=True,
            volume_jitter=True,
        )

        for wav, text, _lang, _ds in clip_iter:
            ids = tok.encode(text)
            if not ids or len(ids) > 120:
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
                "tok_ids": ids,
            }


def make_aed_collate(bos_id: int, eos_id: int, pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        max_t = max(x["mel_len"] for x in batch)
        if max_t % 100 != 0:
            max_t = ((max_t + 99) // 100) * 100
        max_u = max(len(x["tok_ids"]) for x in batch)
        seq_len = max_u + 1  # bos + ids  /  ids + eos

        feats = torch.zeros((bsz, 128, max_t), dtype=torch.float32)
        fmask = torch.zeros((bsz, max_t), dtype=torch.long)
        dec_in = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
        dec_tgt = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
        ctc_tgt = torch.zeros((bsz, max_u), dtype=torch.long)
        ctc_lens = torch.zeros((bsz,), dtype=torch.long)

        for i, item in enumerate(batch):
            tm = item["mel_len"]
            ids = item["tok_ids"]
            ul = len(ids)
            feats[i, :, :tm] = item["mel"]
            fmask[i, :tm] = 1
            dec_in[i, 0] = bos_id
            dec_in[i, 1 : 1 + ul] = torch.tensor(ids, dtype=torch.long)
            dec_tgt[i, :ul] = torch.tensor(ids, dtype=torch.long)
            dec_tgt[i, ul] = eos_id
            ctc_tgt[i, :ul] = torch.tensor(ids, dtype=torch.long)
            ctc_lens[i] = ul

        return {
            "input_features": feats,
            "input_features_mask": fmask,
            "decoder_input_ids": dec_in,
            "decoder_targets": dec_tgt,
            "ctc_targets": ctc_tgt,
            "ctc_lens": ctc_lens,
        }

    return _collate


@torch.no_grad()
def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.999) -> None:
    for k, v in model.state_dict().items():
        if k in ema_state and torch.is_floating_point(v):
            ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            ema_state[k] = v.detach().clone()


@torch.no_grad()
def evaluate_aed_on_frozen(
    model: AuT2LAEDModel,
    tokenizer: BilingualRNNTTokenizer,
    eval_dir: Path,
    *,
    bos_id: int,
    eos_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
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
            lens.append(int(mel.shape[-1]))
        max_t = ((max(lens) + 99) // 100) * 100
        feats = torch.zeros((len(chunk), 128, max_t), dtype=torch.float32, device=device)
        fmask = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
        for i, (m, tl) in enumerate(zip(mels, lens)):
            feats[i, :, :tl] = m.to(device=device)
            fmask[i, :tl] = 1
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            hyps_ids = model.generate_greedy(
                feats,
                fmask,
                bos_id=bos_id,
                eos_id=eos_id,
                max_new_tokens=96,
                repetition_penalty=1.08,
                no_repeat_ngram_size=4,
            )
        for idx_in, (r, hids) in enumerate(zip(chunk, hyps_ids)):
            clean_ids = [tid for tid in hids if 0 < tid < tokenizer.vocab_size]
            hyp = tokenizer.decode(clean_ids)
            preds[r["id"]] = {"id": r["id"], "hyp": hyp}
            if (s + idx_in) in (0, 100, 200, 300):
                samples.append((hyp, str(r.get("text", ""))))

    rep = score_asr.score_predictions(rows, preds)
    rep["_samples"] = samples
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Candidate 2: KVoice-ASR-AuT-AED-4L (18L AuT + 4L Cross-Attn Decoder)")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-cache-dir", type=Path, default=Path("/content/shard_cache_c2"))
    parser.add_argument("--source-model", type=str, default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--d-dec", type=int, default=512)
    parser.add_argument("--num-decoder-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=16000)
    parser.add_argument("--freeze-enc-steps", type=int, default=1000)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--enc-lr", type=float, default=2.5e-5)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--eval-every-steps", type=int, default=2000)
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda set but CUDA is unavailable!")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    tok_path = args.tokenizer or (args.shards_dir / "rnnt_tokenizer.json")
    tokenizer = BilingualRNNTTokenizer.load(tok_path)
    base_v = tokenizer.vocab_size
    bos_id, eos_id, pad_id = base_v, base_v + 1, base_v + 2
    aed_vocab_size = base_v + 3

    grouped_shards = discover_dataset_shards(args.shards_dir)
    n_shards = sum(len(v) for v in grouped_shards.values())
    print(
        f"[C2-AuT-AED-4L] Device={device} (FP32 master + amp={amp_dtype}) | "
        f"aed_vocab={aed_vocab_size} (bos={bos_id}, eos={eos_id}, pad={pad_id}) | shards={n_shards}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out_dir / "rnnt_tokenizer.json")
    meta = {
        "base_vocab_size": base_v,
        "aed_vocab_size": aed_vocab_size,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "d_dec": args.d_dec,
        "num_decoder_layers": args.num_decoder_layers,
        "num_heads": args.num_heads,
        "ffn_dim": args.ffn_dim,
    }
    (args.out_dir / "aed_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    audio_tower = load_aut184_encoder(args.source_model)
    model = AuT2LAEDModel(
        audio_tower,
        aed_vocab_size=aed_vocab_size,
        ctc_vocab_size=base_v,
        d_dec=args.d_dec,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        max_target_len=256,
        dropout=0.1,
    ).to(device=device, dtype=torch.float32)

    enc_params = list(model.audio_tower.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("audio_tower.")]
    n_enc = sum(p.numel() for p in enc_params)
    n_head = sum(p.numel() for p in head_params)
    print(f"[C2-AuT-AED-4L] Params: enc={n_enc/1e6:.2f}M, 4L-dec+aux={n_head/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.head_lr},
            {"params": enc_params, "lr": args.enc_lr},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )

    ema_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    latest_ckpt = args.out_dir / "latest.pt"
    best_ckpt = args.out_dir / "best.pt"
    hist_path = args.out_dir / "history.json"
    global_step = 0
    best_mer = float("inf")
    history: list[dict[str, Any]] = []

    if latest_ckpt.is_file():
        ck = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        if "ema_state_dict" in ck:
            ema_state = {k: v.to(device) for k, v in ck["ema_state_dict"].items()}
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        global_step = int(ck.get("global_step", 0))
        best_mer = float(ck.get("best_mer", float("inf")))
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        print(f"[C2-resume] Resumed from step={global_step}, best_mer={best_mer*100:.2f}%", flush=True)

    warmup_steps = min(500, max(50, int(args.total_steps * 0.04)))
    enc_warmup_steps = 500

    def set_step_lr(step: int) -> tuple[float, float]:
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
        return h_lr, e_lr

    def save_ckpt(path: Path) -> None:
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "global_step": global_step,
                "best_mer": best_mer,
                "meta": meta,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema_state_dict": {k: v.detach().cpu() for k, v in ema_state.items()},
                "optimizer": optimizer.state_dict(),
            },
            str(tmp),
        )
        tmp.replace(path)

    ds = BalancedAEDStreamDataset(
        grouped_shards,
        tok_path,
        local_cache_dir=args.local_cache_dir,
        seed=args.seed + global_step,
        concat_cs_prob=0.12,
        spec_augment=True,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=make_aed_collate(bos_id, eos_id, pad_id),
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    sum_ce = sum_ctc = 0.0
    n_micro = 0
    accum = 0

    for batch in loader:
        if global_step >= args.total_steps:
            break
        h_lr, e_lr = set_step_lr(global_step)
        if global_step < args.freeze_enc_steps:
            model.audio_tower.eval()
        else:
            model.audio_tower.train()

        feats = batch["input_features"].to(device=device, non_blocking=True)
        fmask = batch["input_features_mask"].to(device=device, non_blocking=True)
        dec_in = batch["decoder_input_ids"].to(device=device, non_blocking=True)
        dec_tgt = batch["decoder_targets"].to(device=device, non_blocking=True)
        ctc_tgt = batch["ctc_targets"].to(device=device, non_blocking=True)
        ctc_lens = batch["ctc_lens"].to(device=device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            aed_logits, ctc_logits, ctc_out_lens = model(feats, fmask, dec_in, enc_noise_std=0.02)

        loss_ce = F.cross_entropy(
            aed_logits.float().reshape(-1, aed_vocab_size),
            dec_tgt.reshape(-1),
            ignore_index=pad_id,
            label_smoothing=args.label_smoothing,
        )
        ctc_logp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        loss_ctc = F.ctc_loss(ctc_logp, ctc_tgt, ctc_out_lens.long(), ctc_lens, blank=0, reduction="mean", zero_infinity=True)

        loss = (loss_ce + args.ctc_weight * loss_ctc) / float(args.grad_accum)
        if torch.isfinite(loss):
            loss.backward()
            sum_ce += float(loss_ce.item())
            sum_ctc += float(loss_ctc.item())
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
                print(
                    f"  [C2 step {global_step}/{args.total_steps}] "
                    f"ce={sum_ce/max(1,n_micro):.3f} ctc={sum_ctc/max(1,n_micro):.3f} "
                    f"lr_h={h_lr:.2e} lr_e={e_lr:.2e} ({el:.0f}s)",
                    flush=True,
                )
                sum_ce = sum_ctc = 0.0
                n_micro = 0

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_ckpt(latest_ckpt)
                print(f"  [C2 ckpt] Saved latest at step {global_step} -> {latest_ckpt}", flush=True)

            if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0 or global_step == args.total_steps):
                t_ev = time.perf_counter()
                rep_live = evaluate_aed_on_frozen(
                    model, tokenizer, args.eval_dir, bos_id=bos_id, eos_id=eos_id,
                    device=device, use_amp=use_amp, amp_dtype=amp_dtype,
                )
                orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=False)
                rep_ema = evaluate_aed_on_frozen(
                    model, tokenizer, args.eval_dir, bos_id=bos_id, eos_id=eos_id,
                    device=device, use_amp=use_amp, amp_dtype=amp_dtype,
                )
                model.load_state_dict(orig_sd, strict=False)
                model.train()
                ev_s = time.perf_counter() - t_ev

                ov_live = float(rep_live["overall"]["mer"])
                ov_ema = float(rep_ema["overall"]["mer"])
                use_ema = ov_ema <= ov_live
                rep = rep_ema if use_ema else rep_live
                ov = ov_ema if use_ema else ov_live
                pc = rep["per_category"]
                row = {
                    "step": global_step,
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
                hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
                print(
                    f"  >>> [C2 EVAL 400 step={global_step} ({ev_s:.0f}s)] "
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
                    print(f"  *** Saved NEW BEST C2-AuT-AED-4L ({best_mer*100:.2f}%, {'EMA' if use_ema else 'LIVE'}) -> {best_ckpt}", flush=True)

    print(f"\n[C2-AuT-AED-4L DONE] Best 400-clip MER = {best_mer*100:.2f}% -> {best_ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
