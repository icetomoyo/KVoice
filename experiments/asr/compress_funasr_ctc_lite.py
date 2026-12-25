#!/usr/bin/env python3
"""Plan 2 (KVoice-ASR-Lite): Compress Apache-2.0 Fun-ASR-Nano-CTC (251 MB INT8 -> ~143 MB INT4)
and benchmark Greedy + Modern Bilingual LM + Hotword Trie across all 400 frozen blind clips (0 CU!).

Steps:
1. Verify exact Kaldi 80-mel + LFR(7, 6) frontend parity against `fun-asr-nano-ctc-int8` (`model.int8.onnx`).
2. Cleanly reconstruct FP32 `MatMul` nodes from `DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul`,
   optionally prune non-ZH/EN output classes in `ctc_lo` (60,515 -> lossless ZH/EN + blank), and
   re-quantize all linear layers to `MatMulNBits(bits=4, block_size=32)` (~138–150 MB single-file ONNX!).
3. Benchmark `INT8 (251 MB)` vs `INT4_b32 (~143 MB)` on all 400 frozen eval clips (4T pure CPU),
   saving top-16 frame log-probs for Beam Search + Modern Bilingual LM + Hotword Trie testing!
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# NOTE: Never disable CUDA at module import time (imported by GPU trainers!).
if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchaudio.compliance.kaldi as kaldi
from onnx import TensorProto, helper, numpy_helper

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402

DEFAULT_SRC_DIR = Path(os.environ.get("APPDATA", "")) / "KBot" / "voice-models" / "fun-asr-nano-ctc-int8"


def load_b64_tokens(tokens_path: Path) -> list[bytes]:
    toks: list[bytes] = []
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        b64, tid_s = line.rsplit(" ", 1)
        tid = int(tid_s)
        while len(toks) <= tid:
            toks.append(b"")
        toks[tid] = base64.b64decode(b64)
    return toks


def decode_ctc_ids(ids: list[int], toks: list[bytes], blank_id: int) -> str:
    # Collapse repeats and blanks, concatenate raw UTF-8 bytes
    out = bytearray()
    prev = -1
    for i in ids:
        if i == prev:
            continue
        prev = i
        if i == blank_id or i < 0 or i >= len(toks):
            continue
        b = toks[i]
        # Skip special `<|...|>` tags if any
        if b.startswith(b"<|") and b.endswith(b"|>"):
            continue
        out.extend(b)
    return out.decode("utf-8", errors="ignore").strip()


def extract_kaldi_lfr(wav: np.ndarray, lfr_m: int = 7, lfr_n: int = 6) -> np.ndarray:
    """Exact SenseVoice / Fun-ASR-Nano-CTC 80-mel Kaldi fbank (PCM scale 32768) + LFR(7, 6)."""
    # normalize_samples=0 => multiply float [-1, 1] by 32768.0
    t_wav = torch.from_numpy((wav * 32768.0).astype(np.float32)).unsqueeze(0)
    fb = kaldi.fbank(
        t_wav,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        dither=0.0,
        window_type="hamming",
        snip_edges=True,
        sample_frequency=16000.0,
    ).numpy()  # (T, 80)
    T = fb.shape[0]
    if T == 0:
        return np.zeros((1, 1, 80 * lfr_m), dtype=np.float32)
    # Standard FunASR / sherpa-onnx LFR padding: prepend (lfr_m - 1)//2 copies of first frame
    left_pad = (lfr_m - 1) // 2
    fb_pad = np.concatenate([np.repeat(fb[:1], left_pad, axis=0), fb], axis=0)
    T_pad = fb_pad.shape[0]
    T_lfr = int(np.ceil(T / lfr_n))
    out = np.zeros((T_lfr, 80 * lfr_m), dtype=np.float32)
    for i in range(T_lfr):
        start = i * lfr_n
        chunk = fb_pad[start : start + lfr_m]
        if chunk.shape[0] < lfr_m:
            pad_n = lfr_m - chunk.shape[0]
            chunk = np.concatenate([chunk, np.repeat(fb_pad[-1:], pad_n, axis=0)], axis=0)
        out[i] = chunk.reshape(-1)
    return out[None, :, :]  # (1, T_lfr, 560)


def build_zhen_ctc_keep_ids(toks: list[bytes], blank_id: int) -> list[int]:
    """Keep all ZH, EN, ASCII, byte-level pieces (<256), punctuation, and blank_id; drop other scripts & timestamps."""
    allowed_re = re.compile(r"^[ \u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffefa-zA-Z0-9'\",.!?;:()\-/%&+$@#·]+$")
    keep: list[int] = []
    for tid, raw in enumerate(toks):
        if tid == blank_id:
            keep.append(tid)
            continue
        if raw.startswith(b"<|") and raw.endswith(b"|>"):
            continue
        if len(raw) == 1:
            # Keep single-byte UTF-8 building blocks so multi-byte sequences never break
            keep.append(tid)
            continue
        try:
            s = raw.decode("utf-8")
        except Exception:
            # Partial UTF-8 byte piece (used by byte-level BPE for Chinese chars!) -> keep!
            keep.append(tid)
            continue
        if allowed_re.match(s):
            keep.append(tid)
    return keep


def dequantize_int8_to_fp32_and_prune(
    src_onnx: Path,
    keep_ctc_ids: list[int] | None,
) -> onnx.ModelProto:
    """Reconstruct FP32 `MatMul` graph from ORT dynamic-INT8 `MatMulInteger` graph & optionally prune `ctc_lo`."""
    m = onnx.load(str(src_onnx))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    const_map: dict[str, np.ndarray] = {}
    for n in m.graph.node:
        if n.op_type == "Constant" and n.output:
            for attr in n.attribute:
                if attr.name == "value":
                    const_map[n.output[0]] = numpy_helper.to_array(attr.t)

    def get_arr(name: str) -> np.ndarray | None:
        if name in inits:
            return inits[name]
        return const_map.get(name)

    # Index nodes by output name
    prod_by_out: dict[str, onnx.NodeProto] = {}
    for n in m.graph.node:
        for o in n.output:
            prod_by_out[o] = n

    remove_nodes: set[int] = set()
    node_idx = {id(n): i for i, n in enumerate(m.graph.node)}
    new_nodes: list[onnx.NodeProto] = []
    new_inits: dict[str, np.ndarray] = {}
    used_old_inits: set[str] = set()

    converted = 0
    pruned_ctc = False

    # Pattern:
    #   dql: DynamicQuantizeLinear(X) -> (X_q, X_scale, X_zp)
    #   mul_s: Mul(X_scale, W_scale) -> out_scale
    #   mmi: MatMulInteger(X_q, W_q, X_zp[, W_zp]) -> Y_q
    #   cast: Cast(Y_q) -> Y_f
    #   mul_o: Mul(Y_f, out_scale) -> Y
    for n in m.graph.node:
        if n.op_type != "Mul" or len(n.input) != 2:
            continue
        a, b = n.input
        p_a = prod_by_out.get(a)
        p_b = prod_by_out.get(b)
        cast_n = p_a if (p_a and p_a.op_type == "Cast") else (p_b if (p_b and p_b.op_type == "Cast") else None)
        scale_mul = p_b if cast_n is p_a else p_a
        if cast_n is None or scale_mul is None or scale_mul.op_type != "Mul":
            continue
        mmi = prod_by_out.get(cast_n.input[0])
        if mmi is None or mmi.op_type != "MatMulInteger":
            continue
        dql = prod_by_out.get(mmi.input[0])
        if dql is None or dql.op_type != "DynamicQuantizeLinear":
            continue

        x_in = dql.input[0]
        w_q_name = mmi.input[1]
        w_q = get_arr(w_q_name)
        if w_q is None:
            continue
        w_zp = get_arr(mmi.input[3]) if len(mmi.input) >= 4 else np.array(0, dtype=np.float32)
        if w_zp is None:
            w_zp = np.array(0, dtype=np.float32)

        # Find W_scale from scale_mul inputs (the one that is NOT dql.output[1])
        x_scale_name = dql.output[1]
        w_scale_name = scale_mul.input[1] if scale_mul.input[0] == x_scale_name else scale_mul.input[0]
        w_scale = get_arr(w_scale_name)
        if w_scale is None:
            continue

        w_fp32 = ((w_q.astype(np.float32) - w_zp.astype(np.float32)) * w_scale.astype(np.float32)).astype(np.float32)
        w_fp32_name = w_q_name + "_fp32"

        # Prune final ctc_lo projection if requested!
        if keep_ctc_ids is not None and w_fp32.ndim == 2 and w_fp32.shape[1] == 60515:
            w_fp32 = np.ascontiguousarray(w_fp32[:, keep_ctc_ids])
            pruned_ctc = True

        new_inits[w_fp32_name] = w_fp32
        used_old_inits.add(w_q_name)
        used_old_inits.add(w_scale_name)
        if len(mmi.input) >= 4:
            used_old_inits.add(mmi.input[3])

        mm_node = helper.make_node(
            "MatMul",
            inputs=[x_in, w_fp32_name],
            outputs=[n.output[0]],
            name=mmi.name.replace("_quant", "_fp32"),
        )
        new_nodes.append(mm_node)
        for rn in (mmi, cast_n, n, scale_mul):
            remove_nodes.add(node_idx[id(rn)])
        converted += 1

    # Also prune `ctc.ctc_lo.bias` if ctc_lo was pruned
    final_nodes: list[onnx.NodeProto] = []
    # Keep DynamicQuantizeLinear only if still consumed by a remaining node
    consumed_by_remaining: set[str] = set()
    for i, n in enumerate(m.graph.node):
        if i in remove_nodes:
            continue
        if n.op_type == "DynamicQuantizeLinear":
            continue
        for inp in n.input:
            consumed_by_remaining.add(inp)

    # Insert replacement MatMuls at the position of their output node to preserve topological order!
    repl_by_out = {rn.output[0]: rn for rn in new_nodes}
    for i, n in enumerate(m.graph.node):
        if i in remove_nodes:
            if n.output and n.output[0] in repl_by_out:
                final_nodes.append(repl_by_out[n.output[0]])
            continue
        if n.op_type == "DynamicQuantizeLinear" and not any(o in consumed_by_remaining for o in n.output):
            continue
        final_nodes.append(n)

    # Rebuild initializers cleanly
    kept_inits: list[TensorProto] = []
    for init in m.graph.initializer:
        if init.name in used_old_inits:
            continue
        if pruned_ctc and init.name == "ctc.ctc_lo.bias":
            arr = numpy_helper.to_array(init)[keep_ctc_ids].astype(np.float32)
            kept_inits.append(numpy_helper.from_array(arr, name=init.name))
            continue
        kept_inits.append(init)
    for k, arr in new_inits.items():
        kept_inits.append(numpy_helper.from_array(arr, name=k))

    # Update output shape dim if pruned
    out_tensors = list(m.graph.output)
    if pruned_ctc and out_tensors:
        out_tensors[0].type.tensor_type.shape.dim[-1].dim_value = len(keep_ctc_ids)

    new_graph = helper.make_graph(
        final_nodes,
        m.graph.name,
        list(m.graph.input),
        out_tensors,
        initializer=kept_inits,
    )
    out_model = helper.make_model(new_graph, opset_imports=m.opset_import)
    out_model.ir_version = m.ir_version
    print(f"  Converted {converted} MatMulInteger blocks -> FP32 MatMul (pruned_ctc={pruned_ctc})", flush=True)
    return out_model


def eval_funasr_onnx(
    onnx_path: Path,
    eval_items: list[dict[str, Any]],
    toks: list[bytes],
    blank_id: int,
    *,
    threads: int = 4,
    save_topk_path: Path | None = None,
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    in_name = sess.get_inputs()[0].name

    preds_map: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    topk_store: dict[str, np.ndarray] = {}

    for it in eval_items:
        rec = it["rec"]
        t1 = time.perf_counter()
        logits = sess.run(None, {in_name: it["lfr"]})[0][0]  # (T, V)
        latencies.append((time.perf_counter() - t1) * 1000.0)
        ids = np.argmax(logits, axis=-1).tolist()
        hyp = decode_ctc_ids(ids, toks, blank_id)
        preds_map[rec["id"]] = {"id": rec["id"], "hyp": hyp}

        if save_topk_path is not None:
            m = logits.max(axis=-1, keepdims=True)
            lse = m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))
            lp = logits - lse
            K = min(16, lp.shape[-1])
            part = np.argpartition(lp, -K, axis=-1)[:, -K:]
            row_i = np.arange(lp.shape[0])[:, None]
            vals = lp[row_i, part]
            order = np.argsort(-vals, axis=-1)
            topk_store[f"{rec['id']}__idx"] = part[row_i, order].astype(np.int32)
            topk_store[f"{rec['id']}__lp"] = vals[row_i, order].astype(np.float16)

    if save_topk_path is not None:
        np.savez_compressed(save_topk_path, **topk_store)

    rep = score_asr.score_predictions([it["rec"] for it in eval_items], preds_map)
    ov = rep["overall"]
    pc = rep["per_category"]
    latencies.sort()
    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "load_ms": round(load_ms, 1),
        "cpu4t_p50_ms": round(latencies[len(latencies) // 2], 1),
        "cpu4t_p95_ms": round(latencies[int(len(latencies) * 0.95)], 1),
        "overall_mer": ov["mer"],
        "ascend_mer": pc["eval_ascend_cs"]["mer"],
        "fleurs_zh_mer": pc["eval_fleurs_zh"]["mer"],
        "fleurs_en_mer": pc["eval_fleurs_en"]["mer"],
        "libri_other_mer": pc["eval_librispeech_other"]["mer"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compress & benchmark Plan 2 Fun-ASR-Nano-CTC INT4 (~143 MB)")
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "lite_funasr_ctc_int4")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_onnx = args.src_dir / "model.int8.onnx"
    src_tokens = args.src_dir / "tokens.txt"
    toks_full = load_b64_tokens(src_tokens)
    blank_full = 60514

    print("[1/4] Precomputing Kaldi 80-mel + LFR(7, 6) for all 400 frozen eval clips...", flush=True)
    eval_records = load_jsonl(args.eval_dir / "eval.jsonl")
    eval_items = [
        {"rec": r, "lfr": extract_kaldi_lfr(read_audio_16k_mono(args.eval_dir / r["audio_path"]))}
        for r in eval_records
    ]

    print("[2/4] Benchmarking original INT8 (251 MB, 60515 vocab) to verify frontend parity...", flush=True)
    res_int8 = eval_funasr_onnx(
        src_onnx, eval_items, toks_full, blank_full, threads=args.threads, save_topk_path=args.out_dir / "eval400_int8_top16.npz"
    )
    print("  INT8:", json.dumps(res_int8, ensure_ascii=False), flush=True)

    print("[3/4] Pruning non-ZH/EN CTC outputs & quantizing to INT4 MatMulNBits (b32)...", flush=True)
    keep_ids = build_zhen_ctc_keep_ids(toks_full, blank_full)
    toks_pruned = [toks_full[i] for i in keep_ids]
    blank_pruned = keep_ids.index(blank_full)
    print(f"  Pruned CTC vocab: {len(toks_full)} -> {len(toks_pruned)} (blank_id={blank_pruned})", flush=True)

    # Save pruned tokens list
    with (args.out_dir / "tokens_zhen.txt").open("w", encoding="utf-8") as f:
        for i, raw in enumerate(toks_pruned):
            f.write(f"{base64.b64encode(raw).decode('ascii')} {i}\n")

    fp32_model = dequantize_int8_to_fp32_and_prune(src_onnx, keep_ids)
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    int4_path = args.out_dir / "funasr_nano_ctc_zhen_int4_b32.onnx"
    q4 = MatMulNBitsQuantizer(fp32_model, bits=4, block_size=32, is_symmetric=True)
    q4.process()
    q4.model.save_model_to_file(str(int4_path), use_external_data_format=False)
    print(f"  Saved {int4_path.name}: {int4_path.stat().st_size/(1024*1024):.2f} MB", flush=True)

    # Also test INT4 b128 for ultra-compact size comparison
    int4_b128_path = args.out_dir / "funasr_nano_ctc_zhen_int4_b128.onnx"
    q4_128 = MatMulNBitsQuantizer(fp32_model, bits=4, block_size=128, is_symmetric=True)
    q4_128.process()
    q4_128.model.save_model_to_file(str(int4_b128_path), use_external_data_format=False)
    print(f"  Saved {int4_b128_path.name}: {int4_b128_path.stat().st_size/(1024*1024):.2f} MB", flush=True)

    print("[4/4] Benchmarking INT4 b32 & b128 across all 400 frozen eval clips (4T pure CPU)...", flush=True)
    res_int4_b32 = eval_funasr_onnx(
        int4_path, eval_items, toks_pruned, blank_pruned, threads=args.threads, save_topk_path=args.out_dir / "eval400_int4_b32_top16.npz"
    )
    print("  INT4_b32:", json.dumps(res_int4_b32, ensure_ascii=False), flush=True)

    res_int4_b128 = eval_funasr_onnx(int4_b128_path, eval_items, toks_pruned, blank_pruned, threads=args.threads)
    print("  INT4_b128:", json.dumps(res_int4_b128, ensure_ascii=False), flush=True)

    summary = [res_int8, res_int4_b32, res_int4_b128]
    (args.out_dir / "plan2_lite_400_benchmark.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
