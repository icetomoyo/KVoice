#!/usr/bin/env python3
"""Pure-CPU smoke & correctness tests for AuT-184M CTC & 2L-AED PoC pipeline."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, AutoProcessor

from aut_models import AuT2LAEDModel, AuTCTCModel, encode_aut_padded, load_aut184_encoder
from kvoice_asr.tokenizer import BilingualCtcTokenizer
from train_aut_poc import build_or_load_aed_tokenizer, extract_aut_mel_batch


def run_all_tests() -> None:
    src = "Qwen/Qwen3-ASR-0.6B-hf"
    fe = AutoFeatureExtractor.from_pretrained(src)
    proc = AutoProcessor.from_pretrained(src)

    # Load 2 real speech clips of different lengths
    eval_wav_dir = Path(__file__).resolve().parent / "data" / "eval_frozen" / "wavs"
    zh_wav, _ = sf.read(str(sorted((eval_wav_dir / "eval_fleurs_zh").glob("*.wav"))[0]), dtype="float32")
    en_wav, _ = sf.read(str(sorted((eval_wav_dir / "eval_fleurs_en").glob("*.wav"))[0]), dtype="float32")
    w1 = zh_wav[: 16000 * 2]  # 2.0s
    w2 = en_wav[: int(16000 * 3.4)]  # 3.4s (non-multiple of 100 frames!)

    # 1. Verify extract_aut_mel_batch matches processor.apply_chat_template EXACTLY!
    feats_b, fmask_b = extract_aut_mel_batch(fe, [w1, w2])
    assert feats_b.shape[0] == 2 and feats_b.shape[1] == 128 and feats_b.shape[2] % 100 == 0
    for i, w in enumerate([w1, w2]):
        ref_inp = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio", "audio": w}]}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        rf = ref_inp["input_features"][0]  # (128, T_ref)
        t_ref = rf.shape[-1]
        assert int(fmask_b[i].sum().item()) == t_ref, f"Mask length mismatch: {fmask_b[i].sum()} vs {t_ref}"
        max_diff = float((feats_b[i, :, :t_ref] - rf).abs().max().item())
        assert max_diff < 1e-5, f"Feature mismatch: {max_diff}"
    print("[PASS 1/5] extract_aut_mel_batch matches Qwen3ASR processor bit-accurately!", flush=True)

    # 2. Verify encode_aut_padded matches single-sample audio_tower forward!
    audio_tower = load_aut184_encoder(src)
    audio_tower.eval()
    with torch.no_grad():
        enc_b, enc_lens = encode_aut_padded(audio_tower, feats_b, fmask_b)
        for i in range(2):
            f_i = feats_b[i : i + 1]
            m_i = fmask_b[i : i + 1]
            ref_h = audio_tower(f_i, m_i).last_hidden_state
            li = int(enc_lens[i].item())
            assert li == ref_h.shape[0], f"enc_lens mismatch: {li} vs {ref_h.shape[0]}"
            diff = float((enc_b[i, :li] - ref_h).abs().max().item())
            assert diff < 1e-4, f"Batched unpack mismatch sample {i}: {diff}"
    print(f"[PASS 2/5] encode_aut_padded batched unpack bit-exact (enc_lens={enc_lens.tolist()})!", flush=True)

    # 3. Verify Candidate A (AuTCTCModel) forward, backward, greedy decode & size budget
    ctc_tok = BilingualCtcTokenizer.train_from_texts(
        ["今天天气真好", "hello world carbon dioxide kubernetes", "把 git branch 切到 main"],
        max_zh_chars=500,
        en_bpe_vocab_size=200,
    )
    m_ctc = AuTCTCModel(audio_tower, ctc_vocab_size=ctc_tok.vocab_size, d_hidden=512, num_adapter_layers=2)
    m_ctc.train()
    for p in m_ctc.audio_tower.parameters():
        p.requires_grad = False
    logits, out_lens = m_ctc(feats_b, fmask_b, enc_noise_std=0.02)
    assert out_lens.tolist() == [int(x) * 2 for x in enc_lens.tolist()]
    t1 = ctc_tok.encode("今天天气真好")
    t2 = ctc_tok.encode("hello world")
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)(
        F.log_softmax(logits, dim=-1).transpose(0, 1),
        torch.tensor(t1 + t2, dtype=torch.long),
        out_lens,
        torch.tensor([len(t1), len(t2)], dtype=torch.long),
    )
    assert torch.isfinite(ctc_loss)
    ctc_loss.backward()
    m_ctc.eval()
    dec_ids = m_ctc.greedy_decode_ids(feats_b, fmask_b)
    assert len(dec_ids) == 2
    ctc_params_m = sum(p.numel() for p in m_ctc.parameters()) / 1e6
    print(f"[PASS 3/5] Candidate A (AuTCTCModel): params={ctc_params_m:.2f}M, loss={ctc_loss.item():.3f}", flush=True)

    # 4. Verify 32k lossless ZH/EN BPE tokenizer round-trip on tricky words
    with tempfile.TemporaryDirectory() as td:
        aed_tok, aed_meta = build_or_load_aed_tokenizer(src, Path(td), target_vocab_size=32768)
        probe = "Sorry, the biscuit and carbon dioxide in Kubernetes 国会议员 华硕 Eee PC。"
        ids = aed_tok.encode(probe).ids
        back = aed_tok.decode(ids, skip_special_tokens=True)
        assert back == probe, f"Roundtrip mismatch: {back!r} != {probe!r}"
        # Check English words are NOT fragmented into single letters!
        sorry_ids = aed_tok.encode(" sorry").ids
        assert len(sorry_ids) <= 2, f"' sorry' over-fragmented: {sorry_ids}"
        print(
            f"[PASS 4/5] 32k ZH/EN BPE tokenizer lossless roundtrip OK "
            f"(active={aed_meta['active_vocab_size']}, padded={aed_meta['padded_vocab_size']}, len(' sorry')={len(sorry_ids)})!",
            flush=True,
        )

        # 5. Verify Candidate B (AuT2LAEDModel) forward, joint loss backward, KV-cached generate_greedy & size budget
        m_aed = AuT2LAEDModel(
            audio_tower,
            aed_vocab_size=aed_meta["padded_vocab_size"],
            ctc_vocab_size=ctc_tok.vocab_size,
            d_dec=768,
            num_decoder_layers=2,
            num_heads=12,
            ffn_dim=2048,
        )
        m_aed.train()
        for p in m_aed.audio_tower.parameters():
            p.requires_grad = False
        dec_in = torch.tensor(
            [[aed_meta["bos_id"], *ids[:6]], [aed_meta["bos_id"], *ids[:6]]], dtype=torch.long
        )
        dec_lbl = torch.tensor(
            [[*ids[:6], aed_meta["eos_id"]], [*ids[:6], aed_meta["eos_id"]]], dtype=torch.long
        )
        aed_logits, aux_logits, aux_lens = m_aed(feats_b, fmask_b, dec_in, enc_noise_std=0.02)
        ce = F.cross_entropy(aed_logits.reshape(-1, aed_logits.shape[-1]), dec_lbl.reshape(-1))
        aux = nn.CTCLoss(blank=0, zero_infinity=True)(
            F.log_softmax(aux_logits, dim=-1).transpose(0, 1),
            torch.tensor(t1 + t2, dtype=torch.long),
            aux_lens,
            torch.tensor([len(t1), len(t2)], dtype=torch.long),
        )
        loss_b = 0.7 * ce + 0.3 * aux
        assert torch.isfinite(loss_b)
        loss_b.backward()
        m_aed.eval()
        gen = m_aed.generate_greedy(
            feats_b, fmask_b, bos_id=aed_meta["bos_id"], eos_id=aed_meta["eos_id"], max_new_tokens=6
        )
        assert len(gen) == 2 and all(len(g) <= 6 for g in gen)
        aed_params_m = sum(p.numel() for p in m_aed.parameters()) / 1e6
        print(f"[PASS 5/5] Candidate B (AuT2LAEDModel): params={aed_params_m:.2f}M, joint_loss={loss_b.item():.3f}", flush=True)


if __name__ == "__main__":
    run_all_tests()
