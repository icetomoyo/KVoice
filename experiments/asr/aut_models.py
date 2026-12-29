#!/usr/bin/env python3
"""100-200 MB Encoder-Centric ASR architectures built on Apache-2.0 Qwen3-ASR AuT-184M.

Discards the 440M 28L Qwen3 LLM decoder completely and keeps ONLY the 184.65M `audio_tower`
(pretrained on ~40M hours of real ZH/EN/dialect/code-switching speech under Apache-2.0):

- Candidate A (`AuTCTCModel`):
    AuT-184M (12.5 Hz) -> 2x ConvTranspose1d Upsampler (25 Hz) -> 2L Conformer-Lite Adapter
    -> Bilingual CTC Head (~6,000 tokens).
    Total: ~195M params -> INT4 ~131 MB (~65 ms 4T CPU) / INT8 ~188 MB (~34 ms 4T CPU).

- Candidate B (`AuT2LAEDModel`, Distil-Whisper / K2D paradigm):
    AuT-184M (12.5 Hz) -> 2-Layer Cross-Attention Transformer Decoder (d=768, 32k lossless ZH/EN BPE)
    + Auxiliary 2x Upsample CTC Head (joint CTC-Attention training + free CTC-WS hotword spotting).
    Total: ~231M params -> INT4 ~150 MB (~85-115 ms 4T CPU), native punctuation & code-switching.
"""

from __future__ import annotations

import gc
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3ASRForConditionalGeneration


def load_aut184_encoder(source_model_id: str = "Qwen/Qwen3-ASR-0.6B-hf") -> nn.Module:
    """Extract ONLY the Apache-2.0 184.65M `audio_tower` and immediately free the 600M LLM."""
    full = Qwen3ASRForConditionalGeneration.from_pretrained(
        source_model_id, dtype=torch.float32, use_kernels=False
    )
    audio_tower = full.model.audio_tower
    del full
    gc.collect()
    return audio_tower


def encode_aut_padded(
    audio_tower: nn.Module,
    input_features: torch.Tensor,
    input_features_mask: torch.Tensor,
    *,
    return_packed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Qwen3ASREncoder and unpack packed flat output into `(B, T_max, 896)` + `enc_lens (B,)`.

    If `return_packed=True`, also returns the exact flat `packed (sum(enc_lens), 896)` tensor
    for zero-copy sharing with `Qwen3ASRForConditionalGeneration` teacher decoder.
    """
    bsz, _, padded_len = input_features.shape
    chunk_len = int(audio_tower.n_window) * 2  # 100
    if padded_len % chunk_len != 0:
        rem = chunk_len - (padded_len % chunk_len)
        input_features = F.pad(input_features, (0, rem))
        input_features_mask = F.pad(input_features_mask, (0, rem))
        padded_len = input_features.shape[-1]

    num_chunks = padded_len // chunk_len
    chunk_lens_per_sample = input_features_mask.view(bsz, num_chunks, chunk_len).sum(dim=-1)  # (B, C)
    post_cnn_per_chunk = audio_tower._post_cnn_length(chunk_lens_per_sample.reshape(-1)).view(bsz, num_chunks)
    enc_lens = post_cnn_per_chunk.sum(dim=-1).to(torch.long)  # (B,)

    packed = audio_tower(input_features=input_features, input_features_mask=input_features_mask).last_hidden_state
    max_t = int(enc_lens.max().item())
    out = packed.new_zeros((bsz, max_t, packed.shape[-1]))
    offset = 0
    for i in range(bsz):
        li = int(enc_lens[i].item())
        if li > 0:
            out[i, :li] = packed[offset : offset + li]
            offset += li
    if return_packed:
        return out, enc_lens, packed
    return out, enc_lens


class ConformerLiteBlock(nn.Module):
    """Lightweight ONNX-clean Conformer block (Depthwise Conv + Multi-Head Self-Attn + FFN)."""

    def __init__(self, d_model: int = 512, num_heads: int = 8, ffn_dim: int = 1536, conv_kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        # 1. Depthwise separable conv module for local phonetic alignment
        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model
        )
        self.dw_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.conv_drop = nn.Dropout(dropout)

        # 2. Pre-LN Self-Attention
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        # 3. Pre-LN FFN
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Conv branch
        c = self.conv_norm(x)
        c = F.glu(self.pw1(c), dim=-1)
        if key_padding_mask is not None:
            c = c.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        c = self.dw(c.transpose(1, 2)).transpose(1, 2)
        c = F.silu(self.dw_norm(c))
        x = x + self.conv_drop(self.pw2(c))

        # Self-attention branch
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.attn_drop(attn_out)

        # FFN branch
        x = x + self.ffn(self.ffn_norm(x))
        return x


class UpsampleCTCHead(nn.Module):
    """2x temporal upsampler (12.5 Hz -> 25 Hz) + optional Conformer-Lite adapter + CTC linear head."""

    def __init__(
        self,
        d_in: int = 896,
        d_hidden: int = 512,
        vocab_size: int = 6000,
        num_adapter_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.upsample = nn.ConvTranspose1d(d_hidden, d_hidden, kernel_size=4, stride=2, padding=1)
        self.up_norm = nn.LayerNorm(d_hidden)
        self.layers = nn.ModuleList(
            [ConformerLiteBlock(d_hidden, num_heads=8, ffn_dim=d_hidden * 3, dropout=dropout) for _ in range(num_adapter_layers)]
        )
        self.out_norm = nn.LayerNorm(d_hidden)
        self.ctc_proj = nn.Linear(d_hidden, vocab_size)

    def forward(self, enc_out: torch.Tensor, enc_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # enc_out: (B, T, d_in) -> upsampled (B, 2*T, d_hidden)
        h = self.in_proj(enc_out)
        h = self.upsample(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.up_norm(h))
        out_lens = enc_lens * 2
        max_t = h.shape[1]
        pad_mask = torch.arange(max_t, device=h.device).unsqueeze(0) >= out_lens.unsqueeze(1)
        for layer in self.layers:
            h = layer(h, key_padding_mask=pad_mask)
        logits = self.ctc_proj(self.out_norm(h))
        return logits, out_lens


class AuTCTCModel(nn.Module):
    """Candidate A: Apache-2.0 AuT-184M + 2x Upsample + 2L Conformer-Lite + Bilingual CTC (~195M)."""

    def __init__(
        self,
        audio_tower: nn.Module,
        ctc_vocab_size: int,
        d_hidden: int = 512,
        num_adapter_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.audio_tower = audio_tower
        d_enc = int(audio_tower.config.d_model)  # 896
        self.ctc_head = UpsampleCTCHead(
            d_in=d_enc,
            d_hidden=d_hidden,
            vocab_size=ctc_vocab_size,
            num_adapter_layers=num_adapter_layers,
            dropout=dropout,
        )
        self.cfg_meta = {
            "arch": "aut_ctc",
            "d_enc": d_enc,
            "d_hidden": d_hidden,
            "num_adapter_layers": num_adapter_layers,
            "ctc_vocab_size": ctc_vocab_size,
        }

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        *,
        enc_noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc_out, enc_lens = encode_aut_padded(self.audio_tower, input_features, input_features_mask)
        if self.training and enc_noise_std > 0.0:
            enc_out = enc_out + torch.randn_like(enc_out) * enc_noise_std
        return self.ctc_head(enc_out, enc_lens)

    @torch.no_grad()
    def greedy_decode_ids(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        blank_id: int = 0,
    ) -> list[list[int]]:
        logits, out_lens = self.forward(input_features, input_features_mask)
        preds = logits.argmax(dim=-1)  # (B, T)
        results: list[list[int]] = []
        for i in range(preds.shape[0]):
            L = int(out_lens[i].item())
            seq = preds[i, :L].tolist()
            collapsed: list[int] = []
            prev = -1
            for tok in seq:
                if tok != prev:
                    if tok != blank_id:
                        collapsed.append(tok)
                    prev = tok
            results.append(collapsed)
        return results


class CrossAttnDecoderLayer(nn.Module):
    """ONNX-clean Pre-LN Transformer Decoder layer with explicit Self-Attn + Cross-Attn + KV Cache."""

    def __init__(self, d_model: int = 768, num_heads: int = 12, ffn_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Causal Self-Attention
        self.self_norm = nn.LayerNorm(d_model)
        self.self_q = nn.Linear(d_model, d_model)
        self.self_k = nn.Linear(d_model, d_model)
        self.self_v = nn.Linear(d_model, d_model)
        self.self_out = nn.Linear(d_model, d_model)

        # Cross-Attention over AuT-184M audio states
        self.cross_norm = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_k = nn.Linear(d_model, d_model)
        self.cross_v = nn.Linear(d_model, d_model)
        self.cross_out = nn.Linear(d_model, d_model)

        # FFN
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def _mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, lq, _ = q.shape
        lk = k.shape[1]
        qh = q.view(bsz, lq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = k.view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = v.view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        probs = self.drop(probs)
        out = torch.matmul(probs, vh).transpose(1, 2).contiguous().view(bsz, lq, self.d_model)
        return out

    def forward(
        self,
        x: torch.Tensor,
        enc_kv: torch.Tensor,
        *,
        self_attn_bias: torch.Tensor | None = None,
        cross_attn_bias: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # 1. Causal Self-Attention (with optional KV cache for fast O(1) step decoding)
        h = self.self_norm(x)
        q = self.self_q(h)
        k = self.self_k(h)
        v = self.self_v(h)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=1)
            v = torch.cat([past_kv[1], v], dim=1)
        new_kv = (k, v)
        x = x + self.drop(self.self_out(self._mha(q, k, v, attn_bias=self_attn_bias)))

        # 2. Cross-Attention directly onto frozen/jointly-tuned AuT-184M states
        h = self.cross_norm(x)
        cq = self.cross_q(h)
        if precomputed_cross_kv is not None:
            ck, cv = precomputed_cross_kv
        else:
            ck = self.cross_k(enc_kv)
            cv = self.cross_v(enc_kv)
        x = x + self.drop(self.cross_out(self._mha(cq, ck, cv, attn_bias=cross_attn_bias)))

        # 3. FFN
        h = self.ffn_norm(x)
        x = x + self.drop(self.ffn2(self.drop(F.gelu(self.ffn1(h)))))
        return x, new_kv


class AuT2LAEDModel(nn.Module):
    """Candidate B: AuT-184M + 2-Layer Cross-Attention Decoder (32k ZH/EN BPE) + Aux CTC (~231M)."""

    def __init__(
        self,
        audio_tower: nn.Module,
        aed_vocab_size: int = 32768,
        ctc_vocab_size: int = 6000,
        d_dec: int = 768,
        num_decoder_layers: int = 2,
        num_heads: int = 12,
        ffn_dim: int = 2048,
        max_target_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.audio_tower = audio_tower
        d_enc = int(audio_tower.config.d_model)  # 896
        self.d_dec = d_dec
        self.max_target_len = max_target_len

        self.enc_to_dec = nn.Sequential(nn.Linear(d_enc, d_dec), nn.LayerNorm(d_dec))
        self.embed_tokens = nn.Embedding(aed_vocab_size, d_dec)
        self.pos_embed = nn.Embedding(max_target_len, d_dec)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        self.decoder_layers = nn.ModuleList(
            [CrossAttnDecoderLayer(d_dec, num_heads, ffn_dim, dropout=dropout) for _ in range(num_decoder_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_dec)
        self.lm_head = nn.Linear(d_dec, aed_vocab_size, bias=False)
        # Weight tying cuts ~25M duplicate parameters cleanly!
        self.lm_head.weight = self.embed_tokens.weight

        # Auxiliary 2x upsample CTC head (0 adapter layers -> ultra-light ~4.5M, stabilizes alignment!)
        self.aux_ctc_head = UpsampleCTCHead(
            d_in=d_enc, d_hidden=512, vocab_size=ctc_vocab_size, num_adapter_layers=0, dropout=dropout
        )

        self.cfg_meta = {
            "arch": "aut_2l_aed",
            "d_enc": d_enc,
            "d_dec": d_dec,
            "num_decoder_layers": num_decoder_layers,
            "num_heads": num_heads,
            "ffn_dim": ffn_dim,
            "aed_vocab_size": aed_vocab_size,
            "ctc_vocab_size": ctc_vocab_size,
            "max_target_len": max_target_len,
        }

    def init_embeddings_from_svd(self, teacher_embed_weight: torch.Tensor) -> None:
        """Initialize weight-tied `embed_tokens` via truncated SVD of Qwen3 teacher embeddings."""
        with torch.no_grad():
            w = teacher_embed_weight.detach().float()
            n_tok, d_in = w.shape
            if n_tok > self.embed_tokens.weight.shape[0]:
                w = w[: self.embed_tokens.weight.shape[0]]
            if d_in == self.d_dec:
                proj = w
            elif d_in > self.d_dec:
                u, s, _ = torch.linalg.svd(w, full_matrices=False)
                proj = u[:, : self.d_dec] * s[: self.d_dec].unsqueeze(0)
            else:
                proj = F.pad(w, (0, self.d_dec - d_in))
            # Match standard Transformer embedding scale (~0.025) for stable AdamW warmup
            cur_std = float(proj.std().item())
            if cur_std > 1e-6:
                proj = proj * (0.025 / cur_std)
            self.embed_tokens.weight[: n_tok].copy_(proj.to(self.embed_tokens.weight.dtype))

    def forward_from_enc(
        self,
        enc_out: torch.Tensor,
        enc_lens: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        *,
        enc_noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run decoder + aux CTC from precomputed `(enc_out, enc_lens)` (enables zero-duplicate frozen teacher sharing)."""
        if self.training and enc_noise_std > 0.0:
            enc_out = enc_out + torch.randn_like(enc_out) * enc_noise_std

        aux_ctc_logits, aux_ctc_lens = self.aux_ctc_head(enc_out, enc_lens)

        enc_proj = self.enc_to_dec(enc_out)
        bsz, l_dec = decoder_input_ids.shape
        t_enc = enc_proj.shape[1]

        positions = torch.arange(l_dec, device=decoder_input_ids.device).unsqueeze(0)
        x = self.emb_drop(self.embed_tokens(decoder_input_ids) + self.pos_embed(positions))

        causal = torch.triu(torch.full((l_dec, l_dec), -1e9, device=x.device, dtype=x.dtype), diagonal=1)
        self_bias = causal.unsqueeze(0).unsqueeze(0)

        enc_pad = torch.arange(t_enc, device=x.device).unsqueeze(0) >= enc_lens.unsqueeze(1)
        cross_bias = enc_pad.to(x.dtype).masked_fill(enc_pad, -1e9).unsqueeze(1).unsqueeze(2)

        for layer in self.decoder_layers:
            x, _ = layer(x, enc_proj, self_attn_bias=self_bias, cross_attn_bias=cross_bias)

        aed_logits = self.lm_head(self.dec_norm(x))
        return aed_logits, aux_ctc_logits, aux_ctc_lens

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        *,
        enc_noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(aed_logits, aux_ctc_logits, aux_ctc_lens)`."""
        enc_out, enc_lens = encode_aut_padded(self.audio_tower, input_features, input_features_mask)
        return self.forward_from_enc(enc_out, enc_lens, decoder_input_ids, enc_noise_std=enc_noise_std)

    @torch.no_grad()
    def generate_greedy(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        *,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.08,
        no_repeat_ngram_size: int = 4,
    ) -> list[list[int]]:
        """Fast KV-cached greedy decoding with anti-repetition guard."""
        enc_out, enc_lens = encode_aut_padded(self.audio_tower, input_features, input_features_mask)
        enc_proj = self.enc_to_dec(enc_out)
        bsz, t_enc, _ = enc_proj.shape
        enc_pad = torch.arange(t_enc, device=enc_proj.device).unsqueeze(0) >= enc_lens.unsqueeze(1)
        cross_bias = enc_pad.to(enc_proj.dtype).masked_fill(enc_pad, -1e9).unsqueeze(1).unsqueeze(2)

        precomp_cross = [(layer.cross_k(enc_proj), layer.cross_v(enc_proj)) for layer in self.decoder_layers]
        past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.decoder_layers)

        cur_tokens = torch.full((bsz, 1), bos_id, dtype=torch.long, device=enc_proj.device)
        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz

        for step in range(min(max_new_tokens, self.max_target_len - 1)):
            pos = torch.full((bsz, 1), step, dtype=torch.long, device=enc_proj.device)
            x = self.embed_tokens(cur_tokens) + self.pos_embed(pos)
            for li, layer in enumerate(self.decoder_layers):
                x, past_kvs[li] = layer(
                    x,
                    enc_proj,
                    self_attn_bias=None,
                    cross_attn_bias=cross_bias,
                    past_kv=past_kvs[li],
                    precomputed_cross_kv=precomp_cross[li],
                )
            logits = self.lm_head(self.dec_norm(x))[:, 0, :].float()  # (B, V)

            next_ids: list[int] = []
            for i in range(bsz):
                if finished[i]:
                    next_ids.append(eos_id)
                    continue
                row_logits = logits[i]
                hist = generated[i]
                # Apply repetition penalty
                if repetition_penalty > 1.0 and hist:
                    uniq = set(hist[-32:])
                    for tid in uniq:
                        if row_logits[tid] > 0:
                            row_logits[tid] /= repetition_penalty
                        else:
                            row_logits[tid] *= repetition_penalty
                # Block exact repeated n-grams (kills `最最最最...` loops mathematically!)
                if no_repeat_ngram_size >= 2 and len(hist) >= no_repeat_ngram_size - 1:
                    prefix = tuple(hist[-(no_repeat_ngram_size - 1) :])
                    for j in range(len(hist) - no_repeat_ngram_size + 1):
                        if tuple(hist[j : j + no_repeat_ngram_size - 1]) == prefix:
                            row_logits[hist[j + no_repeat_ngram_size - 1]] = -1e9
                nxt = int(torch.argmax(row_logits).item())
                if nxt == eos_id:
                    finished[i] = True
                else:
                    generated[i].append(nxt)
                next_ids.append(nxt)

            if all(finished):
                break
            cur_tokens = torch.tensor(next_ids, dtype=torch.long, device=enc_proj.device).unsqueeze(1)

        return generated

    @torch.no_grad()
    def generate_beam(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        *,
        bos_id: int,
        eos_id: int,
        beam_size: int = 4,
        max_new_tokens: int = 128,
        length_penalty: float = 0.6,
        no_repeat_ngram_size: int = 4,
    ) -> list[list[int]]:
        """Offline KV-cached beam search decoding (runs per-utterance inside batch for simplicity & exactness)."""
        enc_out, enc_lens = encode_aut_padded(self.audio_tower, input_features, input_features_mask)
        enc_proj_all = self.enc_to_dec(enc_out)
        bsz = enc_proj_all.shape[0]
        device = enc_proj_all.device
        results: list[list[int]] = []

        for bi in range(bsz):
            li = int(enc_lens[bi].item())
            enc_i = enc_proj_all[bi : bi + 1, :li, :]  # (1, li, d)
            # Precompute single-utterance cross K/V once and expand to active beams dynamically
            base_cross = [(layer.cross_k(enc_i), layer.cross_v(enc_i)) for layer in self.decoder_layers]

            # Beam state: (score, tokens, finished, past_kvs)
            beams: list[tuple[float, list[int], bool, list[tuple[torch.Tensor, torch.Tensor] | None]]] = [
                (0.0, [], False, [None] * len(self.decoder_layers))
            ]

            for step in range(min(max_new_tokens, self.max_target_len - 1)):
                active_idx = [i for i, b in enumerate(beams) if not b[2]]
                if not active_idx:
                    break
                cur_ids = torch.tensor(
                    [[bos_id if step == 0 else beams[i][1][-1]] for i in active_idx],
                    dtype=torch.long,
                    device=device,
                )
                n_act = len(active_idx)
                pos = torch.full((n_act, 1), step, dtype=torch.long, device=device)
                x = self.embed_tokens(cur_ids) + self.pos_embed(pos)

                next_kvs_per_layer: list[tuple[torch.Tensor, torch.Tensor]] = []
                for layer_i, layer in enumerate(self.decoder_layers):
                    if step == 0:
                        past_kv = None
                    else:
                        pk = torch.cat([beams[i][3][layer_i][0] for i in active_idx], dim=0)  # type: ignore[index]
                        pv = torch.cat([beams[i][3][layer_i][1] for i in active_idx], dim=0)  # type: ignore[index]
                        past_kv = (pk, pv)
                    ck = base_cross[layer_i][0].expand(n_act, -1, -1)
                    cv = base_cross[layer_i][1].expand(n_act, -1, -1)
                    x, new_kv = layer(
                        x,
                        enc_i.expand(n_act, -1, -1),
                        self_attn_bias=None,
                        cross_attn_bias=None,
                        past_kv=past_kv,
                        precomputed_cross_kv=(ck, cv),
                    )
                    next_kvs_per_layer.append(new_kv)

                log_probs = F.log_softmax(self.lm_head(self.dec_norm(x))[:, 0, :].float(), dim=-1)

                candidates: list[tuple[float, list[int], bool, list[tuple[torch.Tensor, torch.Tensor] | None]]] = [
                    b for b in beams if b[2]
                ]
                for local_k, b_idx in enumerate(active_idx):
                    b_score, b_toks, _, _ = beams[b_idx]
                    row_lp = log_probs[local_k]
                    if no_repeat_ngram_size >= 2 and len(b_toks) >= no_repeat_ngram_size - 1:
                        prefix = tuple(b_toks[-(no_repeat_ngram_size - 1) :])
                        for j in range(len(b_toks) - no_repeat_ngram_size + 1):
                            if tuple(b_toks[j : j + no_repeat_ngram_size - 1]) == prefix:
                                row_lp[b_toks[j + no_repeat_ngram_size - 1]] = -1e9
                    topv, topi = torch.topk(row_lp, k=beam_size)
                    kv_slice = [
                        (next_kvs_per_layer[li][0][local_k : local_k + 1], next_kvs_per_layer[li][1][local_k : local_k + 1])
                        for li in range(len(self.decoder_layers))
                    ]
                    for val, tid in zip(topv.tolist(), topi.tolist()):
                        if tid == eos_id:
                            candidates.append((b_score + val, list(b_toks), True, kv_slice))
                        else:
                            candidates.append((b_score + val, b_toks + [tid], False, kv_slice))

                def _norm_score(item: tuple[float, list[int], bool, Any]) -> float:
                    return item[0] / (((5.0 + max(1, len(item[1]))) / 6.0) ** length_penalty)

                candidates.sort(key=_norm_score, reverse=True)
                beams = candidates[:beam_size]

            best = max(beams, key=lambda b: b[0] / (((5.0 + max(1, len(b[1]))) / 6.0) ** length_penalty))
            results.append(best[1])
        return results
