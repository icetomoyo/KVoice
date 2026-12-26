#!/usr/bin/env python3
"""Step-0 (0-CU, Zero-Retraining) Ultra-Compression & Speedup Benchmark for `KVoice-ASR-Pro` (`Qwen3-ASR-0.6B`).

Applies ALL 5 zero-retraining wins verified in `docs/research/asr-2026-ultra-compact-compression.md`:
  1. `accuracy_level=4` (`SQNBIT_CompInt8`) on `MatMulNBits` (up to ~9x M=1 CPU MatMul speedup!)
  2. FP16-stored scales + load-time `Cast` (constant-folded once by ORT at session load -> 0 runtime Cast overhead!)
  3. INT8-stored `conv2d1/2/3` weights + load-time `DequantizeLinear` (`15.84 MB -> 3.96 MB`, -11.9 MB!)
  4. Tightened lossless spoken ZH/EN `lm_head` vocab (`96k -> 48k / 32k / 24k`, keeping all 256 byte tokens + prompt/special tokens)
     with zero-duplication `SharedLmHeadEmbedTable` (0.00 MB extra embedding file!)
  5. `model.ir_version = 10` clamp for 100% `onnxruntime-node 1.31.1` compatibility!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from bench_qwen3_asr import extract_transcript_text  # noqa: E402
from export_aut_ctc_onnx import build_onnx_inputs  # noqa: E402
from export_qwen3_pro_onnx import (  # noqa: E402
    CleanAuTEncoderProjWrapper,
    CleanQwen3DecoderKVWrapper,
    build_lossless_spoken_zhen_ids,
    make_causal_mask,
)
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402
from prune_qwen3_asr import decode_bpe_token  # noqa: E402
from train_aut_poc import extract_aut_mel_batch  # noqa: E402


def build_compact_spoken_zhen_ids(tok: Any, target_vocab: int) -> list[int]:
    """Select `target_vocab` highest-priority spoken ZH/EN tokens (preserving ALL 256 bytes, specials & prompt tokens).

    Lower BPE token IDs in Qwen3's BPE table correspond directly to earlier/higher-frequency merges!
    So taking the lowest-ID spoken ZH/EN tokens preserves the highest-frequency English words & CJK characters/words
    while keeping 100% byte-fallback coverage (0 OOV).
    """
    full_spoken = build_lossless_spoken_zhen_ids(tok)
    if target_vocab <= 0 or target_vocab >= len(full_spoken):
        return full_spoken

    mandatory: set[int] = set(tok.all_special_ids)
    for tid in range(256):
        mandatory.add(tid)
    for tid in full_spoken:
        if tid >= 151643:
            mandatory.add(tid)
    for txt in (
        "system", "user", "assistant", "language", "Chinese", "English", "None", "\n", "\n\n",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ",", ".", "?", "!", "，", "。", "？", "！", "、",
    ):
        for tid in tok.encode(txt, add_special_tokens=False):
            mandatory.add(tid)

    # Always keep single CJK characters (highest frequency first) & ASCII/basic words
    single_cjk: list[int] = []
    other_spoken: list[int] = []
    inv_vocab = {tid: s for s, tid in tok.get_vocab().items()}
    for tid in full_spoken:
        if tid in mandatory:
            continue
        d = decode_bpe_token(inv_vocab[tid]) or ""
        if len(d) == 1 and "\u4e00" <= d <= "\u9fff":
            single_cjk.append(tid)
        else:
            other_spoken.append(tid)

    # Priority order: mandatory -> up to 4500 single CJK chars (by lowest BPE ID) -> remaining spoken tokens (by lowest BPE ID)
    kept = set(mandatory)
    for tid in single_cjk[:4500]:
        if len(kept) >= target_vocab:
            break
        kept.add(tid)
    for tid in other_spoken:
        if len(kept) >= target_vocab:
            break
        kept.add(tid)
    for tid in single_cjk[4500:]:
        if len(kept) >= target_vocab:
            break
        kept.add(tid)
    return sorted(kept)


def compress_fp32_initializers_to_fp16_cast(model: onnx.ModelProto, min_elems: int = 1024, quantize_conv_int8: bool = True) -> dict[str, float]:
    """Compress FP32 scales / large float initializers to FP16 (and 4D conv weights to per-channel INT8) with startup Cast/Dequant.

    ORT `ORT_ENABLE_ALL` constant-folds Cast/DequantizeLinear ONCE during session load -> 0 runtime overhead!
    """
    conv_weight_names: set[str] = set()
    if quantize_conv_int8:
        for nd in model.graph.node:
            if nd.op_type == "Conv" and len(nd.input) >= 2:
                conv_weight_names.add(nd.input[1])

    new_inits = []
    prepend_nodes = []
    saved_bytes = 0
    conv_saved = 0
    fp16_saved = 0

    for init in list(model.graph.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elems and init.name not in conv_weight_names:
            continue

        orig_name = init.name
        if orig_name in conv_weight_names and arr.ndim == 4:
            # Per-output-channel symmetric INT8 quantization for Conv2d weights (4x smaller!)
            max_abs = np.max(np.abs(arr), axis=(1, 2, 3), keepdims=True).clip(min=1e-8)
            scale = (max_abs / 127.0).astype(np.float32).reshape(-1)
            q = np.clip(np.round(arr / scale[:, None, None, None]), -127, 127).astype(np.int8)
            zp = np.zeros_like(scale, dtype=np.int8)

            q_name = orig_name + "__q8"
            s_name = orig_name + "__s"
            z_name = orig_name + "__zp"
            init.CopyFrom(numpy_helper.from_array(q, name=q_name))
            new_inits.append(numpy_helper.from_array(scale, name=s_name))
            new_inits.append(numpy_helper.from_array(zp, name=z_name))
            prepend_nodes.append(
                helper.make_node("DequantizeLinear", [q_name, s_name, z_name], [orig_name], axis=0)
            )
            delta = arr.nbytes - (q.nbytes + scale.nbytes + zp.nbytes)
            conv_saved += delta
            saved_bytes += delta
        else:
            # FP16 storage + startup Cast -> FP32 (2x smaller on disk, constant-folded at load!)
            fp16_arr = arr.astype(np.float16)
            fp16_name = orig_name + "__fp16"
            init.CopyFrom(numpy_helper.from_array(fp16_arr, name=fp16_name))
            prepend_nodes.append(helper.make_node("Cast", [fp16_name], [orig_name], to=TensorProto.FLOAT))
            delta = arr.nbytes - fp16_arr.nbytes
            fp16_saved += delta
            saved_bytes += delta

    model.graph.initializer.extend(new_inits)
    for idx, nd in enumerate(prepend_nodes):
        model.graph.node.insert(idx, nd)
    model.ir_version = 10
    return {
        "total_saved_mb": round(saved_bytes / (1024 * 1024), 2),
        "conv_int8_saved_mb": round(conv_saved / (1024 * 1024), 2),
        "fp16_init_saved_mb": round(fp16_saved / (1024 * 1024), 2),
    }


class SharedLmHeadEmbedTableV2:
    """Zero-duplication `embed_tokens` reading directly from `lm_head` MatMulNBits (supports FP32 or FP16+Cast scales!)."""

    def __init__(self, qweight: np.ndarray, scales: np.ndarray, block_size: int):
        self.qweight = qweight
        self.scales = scales.reshape(qweight.shape[0], qweight.shape[1]).astype(np.float32)
        self.block_size = block_size

    @classmethod
    def from_onnx(cls, onnx_path: Path) -> "SharedLmHeadEmbedTableV2":
        m = onnx.load(str(onnx_path))
        lm_node = None
        for n in m.graph.node:
            if n.op_type == "MatMulNBits" and "lm_head" in n.name:
                lm_node = n
                break
        if lm_node is None:
            raise RuntimeError(f"Could not find /lm_head/ MatMulNBits node in {onnx_path}")
        block_size = 32
        for a in lm_node.attribute:
            if a.name == "block_size":
                block_size = int(a.i)
        inits = {i.name: i for i in m.graph.initializer}
        cast_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Cast"}
        qw = numpy_helper.to_array(inits[lm_node.input[1]])
        sc_name = lm_node.input[2]
        if sc_name not in inits and sc_name in cast_map:
            sc_name = cast_map[sc_name]
        sc = numpy_helper.to_array(inits[sc_name])
        return cls(qw, sc, block_size)

    def lookup(self, ids: np.ndarray) -> np.ndarray:
        p = self.qweight[ids]
        sc = self.scales[ids]
        lo = (p & 0x0F).astype(np.int8) - 8
        hi = ((p >> 4) & 0x0F).astype(np.int8) - 8
        S, n_blk, half = p.shape
        vals = np.empty((S, n_blk, half * 2), dtype=np.float32)
        vals[:, :, 0::2] = lo
        vals[:, :, 1::2] = hi
        vals *= sc[:, :, None]
        return vals.reshape(1, S, n_blk * self.block_size)


def make_ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def export_and_eval_config(
    model: Any,
    processor: Any,
    eval_dir: Path,
    eval_records: list[dict[str, Any]],
    out_dir: Path,
    target_vocab: int,
    enc_block: int,
    dec_block: int,
    acc_level: int,
    fp16_scales: bool,
    conv_int8: bool,
    threads: int = 4,
    reuse_enc_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = processor.tokenizer
    fe = processor.feature_extractor
    kept_old_ids = build_compact_spoken_zhen_ids(tok, target_vocab)
    old_to_new = {old: new for new, old in enumerate(kept_old_ids)}

    enc_path = reuse_enc_path or (out_dir / f"enc_b{enc_block}_al{acc_level}.onnx")
    if not enc_path.is_file():
        wav0 = read_audio_16k_mono(eval_dir / eval_records[0]["audio_path"])
        feats0, fmask0 = extract_aut_mel_batch(fe, [wav0])
        vf0 = int(fmask0[0].sum().item())
        cmel0, amask0, vidx0 = build_onnx_inputs(feats0[0].numpy(), vf0)
        enc_wrap = CleanAuTEncoderProjWrapper(model.model.audio_tower, getattr(model.model, "multi_modal_projector", None)).eval()
        enc_fp32 = out_dir / "_tmp_enc_fp32.onnx"
        torch.onnx.export(
            enc_wrap,
            (torch.from_numpy(cmel0), torch.from_numpy(amask0), torch.from_numpy(vidx0)),
            str(enc_fp32),
            input_names=["chunked_mel", "attn_mask", "valid_enc_indices"],
            output_names=["audio_embeds"],
            dynamic_axes={
                "chunked_mel": {0: "num_chunks"},
                "attn_mask": {2: "l_pad", 3: "l_pad"},
                "valid_enc_indices": {0: "l_valid"},
                "audio_embeds": {1: "l_valid"},
            },
            opset_version=17,
            dynamo=False,
        )
        m_enc = onnx.load(str(enc_fp32))
        q_enc = MatMulNBitsQuantizer(m_enc, bits=4, block_size=enc_block, is_symmetric=True, accuracy_level=acc_level)
        q_enc.process()
        if fp16_scales or conv_int8:
            compress_fp32_initializers_to_fp16_cast(q_enc.model.model, min_elems=1024 if fp16_scales else 10**9, quantize_conv_int8=conv_int8)
        else:
            q_enc.model.model.ir_version = 10
        q_enc.model.save_model_to_file(str(enc_path), use_external_data_format=False)
        enc_fp32.unlink(missing_ok=True)
        del m_enc, q_enc, enc_wrap

    dec_path = out_dir / f"dec_v{len(kept_old_ids)//1000}k_b{dec_block}_al{acc_level}.onnx"
    if not dec_path.is_file():
        with torch.no_grad():
            pruned_w = model.lm_head.weight[kept_old_ids].detach().clone()
        dec_wrap = CleanQwen3DecoderKVWrapper(model.model.language_model, pruned_w).eval()
        dec_fp32_dir = out_dir / "_tmp_dec_fp32"
        dec_fp32_dir.mkdir(exist_ok=True)
        dec_fp32 = dec_fp32_dir / "dec_fp32.onnx"
        tr_emb = torch.randn(1, 3, 1024, dtype=torch.float32)
        tr_pos = torch.tensor([4, 5, 6], dtype=torch.long)
        tr_mask = torch.from_numpy(make_causal_mask(3, 4))
        tr_pk = torch.randn(28, 1, 8, 4, 128, dtype=torch.float32)
        tr_pv = torch.randn(28, 1, 8, 4, 128, dtype=torch.float32)
        torch.onnx.export(
            dec_wrap,
            (tr_emb, tr_pos, tr_mask, tr_pk, tr_pv),
            str(dec_fp32),
            input_names=["inputs_embeds", "position_ids", "causal_mask", "past_k", "past_v"],
            output_names=["logits", "present_k", "present_v"],
            dynamic_axes={
                "inputs_embeds": {1: "seq_len"},
                "position_ids": {0: "seq_len"},
                "causal_mask": {2: "seq_len", 3: "total_len"},
                "past_k": {3: "past_len"},
                "past_v": {3: "past_len"},
                "present_k": {3: "total_len"},
                "present_v": {3: "total_len"},
            },
            opset_version=17,
            dynamo=False,
        )
        m_dec = onnx.load(str(dec_fp32), load_external_data=True)
        q_dec = MatMulNBitsQuantizer(m_dec, bits=4, block_size=dec_block, is_symmetric=True, accuracy_level=acc_level)
        q_dec.process()
        if fp16_scales:
            compress_fp32_initializers_to_fp16_cast(q_dec.model.model, min_elems=1024, quantize_conv_int8=False)
        else:
            q_dec.model.model.ir_version = 10
        q_dec.model.save_model_to_file(str(dec_path), use_external_data_format=False)
        del m_dec, q_dec, dec_wrap
        shutil.rmtree(dec_fp32_dir, ignore_errors=True)

    # Prompt token IDs (mapped to pruned vocab)
    prompt_str = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "audio", "audio": "dummy.wav"}]}],
        add_generation_prompt=True,
        tokenize=False,
    )
    parts = prompt_str.split("<|audio_pad|>")
    prefix_old = tok.encode(parts[0], add_special_tokens=False)
    suffix_old = tok.encode(parts[1], add_special_tokens=False)
    prefix_new = np.asarray([old_to_new[i] for i in prefix_old], dtype=np.int64)
    suffix_new = np.asarray([old_to_new[i] for i in suffix_old], dtype=np.int64)
    eos_set = {old_to_new[i] for i in (151645, 151643) if i in old_to_new}

    t_load = time.perf_counter()
    embed_tbl = SharedLmHeadEmbedTableV2.from_onnx(dec_path)
    enc_sess = make_ort_session(enc_path, threads=threads)
    dec_sess = make_ort_session(dec_path, threads=threads)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    pref_embeds = embed_tbl.lookup(prefix_new)
    suff_embeds = embed_tbl.lookup(suffix_new)
    empty_kv = np.zeros((28, 1, 8, 0, 128), dtype=np.float32)

    preds_map: dict[str, dict[str, Any]] = {}
    enc_ms_l, dec_ms_l, tot_ms_l, tok_cnts = [], [], [], []
    for rec in eval_records:
        wav = read_audio_16k_mono(eval_dir / rec["audio_path"])
        feats, fmask = extract_aut_mel_batch(fe, [wav])
        vf = int(fmask[0].sum().item())
        cmel, amask, vidx = build_onnx_inputs(feats[0].numpy(), vf)

        t0 = time.perf_counter()
        audio_emb = enc_sess.run(None, {"chunked_mel": cmel, "attn_mask": amask, "valid_enc_indices": vidx})[0]
        te = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        full_emb = np.concatenate([pref_embeds, audio_emb, suff_embeds], axis=1)
        S0 = full_emb.shape[1]
        logits, pk, pv = dec_sess.run(
            None,
            {
                "inputs_embeds": full_emb,
                "position_ids": np.arange(S0, dtype=np.int64),
                "causal_mask": make_causal_mask(S0, 0),
                "past_k": empty_kv,
                "past_v": empty_kv,
            },
        )
        gen_new: list[int] = []
        cur_pos = S0
        nxt = int(np.argmax(logits[0, 0]))
        for _ in range(128):
            if nxt in eos_set:
                break
            gen_new.append(nxt)
            step_emb = embed_tbl.lookup(np.asarray([nxt], dtype=np.int64))
            logits, pk, pv = dec_sess.run(
                None,
                {
                    "inputs_embeds": step_emb,
                    "position_ids": np.asarray([cur_pos], dtype=np.int64),
                    "causal_mask": make_causal_mask(1, cur_pos),
                    "past_k": pk,
                    "past_v": pv,
                },
            )
            cur_pos += 1
            nxt = int(np.argmax(logits[0, 0]))
        td = (time.perf_counter() - t1) * 1000.0

        gen_old = [kept_old_ids[i] for i in gen_new]
        hyp = extract_transcript_text(tok.decode(gen_old, skip_special_tokens=False))
        preds_map[rec["id"]] = {"id": rec["id"], "hyp": hyp}
        enc_ms_l.append(te)
        dec_ms_l.append(td)
        tot_ms_l.append(te + td)
        tok_cnts.append(len(gen_new))

    rep = score_asr.score_predictions(eval_records, preds_map)
    pc = rep["per_category"]
    enc_mb = enc_path.stat().st_size / (1024 * 1024)
    dec_mb = dec_path.stat().st_size / (1024 * 1024)
    p50 = lambda arr: round(sorted(arr)[len(arr) // 2], 1)
    res = {
        "name": f"v{len(kept_old_ids)//1000}k_encb{enc_block}_decb{dec_block}_al{acc_level}",
        "vocab": len(kept_old_ids),
        "enc_mb": round(enc_mb, 2),
        "dec_mb": round(dec_mb, 2),
        "total_mb": round(enc_mb + dec_mb, 2),
        "load_ms": round(load_ms, 1),
        "enc_p50_ms": p50(enc_ms_l),
        "dec_p50_ms": p50(dec_ms_l),
        "tot_p50_ms": p50(tot_ms_l),
        "ms_per_tok": round(sum(dec_ms_l) / max(1, sum(tok_cnts)), 2),
        "overall_mer": round(rep["overall"]["mer"], 4),
        "ascend_mer": round(pc["eval_ascend_cs"]["mer"], 4),
        "fleurs_zh_mer": round(pc["eval_fleurs_zh"]["mer"], 4),
        "fleurs_en_mer": round(pc["eval_fleurs_en"]["mer"], 4),
        "libri_other_mer": round(pc["eval_librispeech_other"]["mer"], 4),
        "enc_path": str(enc_path),
        "dec_path": str(dec_path),
    }
    print(
        f"  [{res['name']:24s}] {res['total_mb']:6.2f} MB (enc {res['enc_mb']:.1f} + dec {res['dec_mb']:.1f}) | "
        f"P50={res['tot_p50_ms']:5.1f}ms (enc {res['enc_p50_ms']:.0f} + dec {res['dec_p50_ms']:.0f}, {res['ms_per_tok']}ms/tok) | "
        f"ALL={res['overall_mer']*100:5.2f}% | ASCEND={res['ascend_mer']*100:5.2f}% | ZH={res['fleurs_zh_mer']*100:5.2f}% | "
        f"EN={res['fleurs_en_mer']*100:5.2f}% | LIB={res['libri_other_mer']*100:5.2f}%",
        flush=True,
    )
    return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "pro_step0_compress")
    parser.add_argument("--eval-limit", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--full-winner", action="store_true", help="Run single best config on all 400 clips")
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--enc-block", type=int, default=128)
    parser.add_argument("--dec-block", type=int, default=128)
    parser.add_argument("--acc-level", type=int, default=4)
    args = parser.parse_args()

    print(f"[load] Loading {args.model_id} on CPU...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(args.model_id, dtype=torch.float32).eval()

    all_records = load_jsonl(args.eval_dir / "eval.jsonl")
    if args.eval_limit < len(all_records):
        per_cat = max(1, args.eval_limit // 4)
        eval_records: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for r in all_records:
            c = r["category"]
            if counts.get(c, 0) < per_cat:
                eval_records.append(r)
                counts[c] = counts.get(c, 0) + 1
    else:
        eval_records = all_records

    if args.full_winner:
        res = export_and_eval_config(
            model, processor, args.eval_dir, eval_records, args.out_dir,
            target_vocab=args.vocab, enc_block=args.enc_block, dec_block=args.dec_block,
            acc_level=args.acc_level, fp16_scales=True, conv_int8=True, threads=args.threads,
        )
        (args.out_dir / f"full_{len(eval_records)}clips_{res['name']}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return 0

    results = []
    # Sweep Step-0 configs on 40 stratified blind clips first (~2-3 min total!)
    # 1) b32 FP16s acc=4 + INT8 conv + V=48k (max speed & accuracy reference)
    r1 = export_and_eval_config(
        model, processor, args.eval_dir, eval_records, args.out_dir,
        target_vocab=48000, enc_block=32, dec_block=32, acc_level=4,
        fp16_scales=True, conv_int8=True, threads=args.threads,
    )
    results.append(r1)
    # 2) b128 FP16s acc=4 + INT8 conv + V=32k (~327 MB!)
    r2 = export_and_eval_config(
        model, processor, args.eval_dir, eval_records, args.out_dir,
        target_vocab=32768, enc_block=128, dec_block=128, acc_level=4,
        fp16_scales=True, conv_int8=True, threads=args.threads,
    )
    results.append(r2)
    # 3) b128 FP16s acc=4 + INT8 conv + V=24k (reuse enc_b128!)
    r3 = export_and_eval_config(
        model, processor, args.eval_dir, eval_records, args.out_dir,
        target_vocab=24576, enc_block=128, dec_block=128, acc_level=4,
        fp16_scales=True, conv_int8=True, threads=args.threads,
        reuse_enc_path=Path(r2["enc_path"]),
    )
    results.append(r3)
    # 4) b32 FP16s acc=4 + INT8 conv + V=32k (reuse enc_b32! fastest 4T CPU!)
    r4 = export_and_eval_config(
        model, processor, args.eval_dir, eval_records, args.out_dir,
        target_vocab=32768, enc_block=32, dec_block=32, acc_level=4,
        fp16_scales=True, conv_int8=True, threads=args.threads,
        reuse_enc_path=Path(r1["enc_path"]),
    )
    results.append(r4)

    (args.out_dir / "step0_sweep_40clips.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
