#!/usr/bin/env python3
"""Step 2.1: Direct FP32 -> INT4 (Zero Double-Quantization!) + Bilingual ZH/EN ITN Baseline for Fun-ASR-Nano-CTC.

Injects 100% exact unquantized FP32/BF16 weights (311/311 matched!) from Apache-2.0
`csukuangfj/funasr-nano-with-ctc/model.pt` into the Fun-ASR-Nano-CTC ONNX graph,
prunes non-ZH/EN CTC outputs (60,515 -> 50,202), quantizes DIRECTLY from FP32 to INT4
(`b32 al0` & `b32 al4`), and evaluates FP32 / INT8 / Direct-INT4 across all 400 frozen
blind clips with deterministic Bilingual ZH + EN ITN!
"""

from __future__ import annotations

import argparse
import base64
import copy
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

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

ASR_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASR_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "eval" / "kbot-nearfield-bench"
for p in (ASR_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_asr  # noqa: E402
from compress_funasr_ctc_lite import (  # noqa: E402
    DEFAULT_SRC_DIR,
    build_zhen_ctc_keep_ids,
    decode_ctc_ids,
    extract_kaldi_lfr,
    load_b64_tokens,
)
from export_kvoice_pro_speculative import apply_zh_numeral_itn  # noqa: E402
from kvoice_asr.data import load_jsonl, read_audio_16k_mono  # noqa: E402

# ---------- Lightweight deterministic English Numeral + Unit ITN (100% portable to JS!) ----------
_EN_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_UNITS = {
    "kilometers": "km", "kilometer": "km", "kilometres": "km", "kilometre": "km",
    "miles": "mi", "mile": "mi", "meters": "m", "meter": "m", "metres": "m", "metre": "m",
    "centimeters": "cm", "centimeter": "cm", "millimeters": "mm", "millimeter": "mm",
    "kilograms": "kg", "kilogram": "kg", "grams": "g", "gram": "g", "percent": "%",
}


def apply_en_numeral_itn(text: str) -> str:
    """Convert clear spoken English years, hundreds, compound numbers (>=20), and metric units."""
    if not text or not re.search(r"[a-zA-Z]", text):
        return text
    s = text

    # 1. Spoken years: "nineteen forty" -> "1940", "nineteen sixty s" -> "1960s", "twenty eleven" -> "2011"
    def _rep_year(m: re.Match[str]) -> str:
        hi = _EN_ONES.get(m.group(1).lower()) or _EN_TENS.get(m.group(1).lower())
        lo_t = _EN_TENS.get(m.group(2).lower(), 0)
        lo_o = _EN_ONES.get((m.group(3) or "").lower(), 0)
        if hi is None:
            return m.group(0)
        yr = hi * 100 + lo_t + lo_o
        suf = "s" if m.group(4) else ""
        return f"{yr}{suf}"

    tens_pat = "|".join(_EN_TENS.keys())
    ones_pat = "|".join(k for k, v in _EN_ONES.items() if 1 <= v <= 9)
    s = re.sub(
        rf"\b(nineteen|eighteen|seventeen|sixteen|fifteen|twenty)\s+({tens_pat})(?:\s+({ones_pat}))?(?:\s+(s))?\b",
        _rep_year,
        s,
        flags=re.IGNORECASE,
    )

    # 2. Hundreds: "eight hundred" -> "800", "two hundred" -> "200", "one hundred fifty" -> "150"
    def _rep_hundred(m: re.Match[str]) -> str:
        h = _EN_ONES.get(m.group(1).lower(), 0)
        rem = 0
        if m.group(2):
            w2 = m.group(2).lower()
            rem += _EN_TENS.get(w2, _EN_ONES.get(w2, 0))
        if m.group(3):
            rem += _EN_ONES.get(m.group(3).lower(), 0)
        return str(h * 100 + rem)

    all_small = "|".join(list(_EN_ONES.keys()) + list(_EN_TENS.keys()))
    s = re.sub(
        rf"\b({ones_pat})\s+hundred(?:\s+(?:and\s+)?({all_small})(?:\s+({ones_pat}))?)?\b",
        _rep_hundred,
        s,
        flags=re.IGNORECASE,
    )

    # 3. Spoken three-digit shorthand like "one fifty" -> "150" when preceded by "between/around/about"
    def _rep_short_h(m: re.Match[str]) -> str:
        h = _EN_ONES[m.group(2).lower()]
        t = _EN_TENS[m.group(3).lower()]
        return f"{m.group(1)} {h * 100 + t}"

    s = re.sub(
        rf"\b(between|around|about|over|under)\s+({ones_pat})\s+({tens_pat})\b",
        _rep_short_h,
        s,
        flags=re.IGNORECASE,
    )

    # 4. Compound tens+ones & tens before units: "eighty kilometers" -> "80 km", "fifty miles" -> "50 mi"
    def _rep_tens(m: re.Match[str]) -> str:
        v = _EN_TENS[m.group(1).lower()]
        if m.group(2):
            v += _EN_ONES[m.group(2).lower()]
        return str(v)

    s = re.sub(rf"\b({tens_pat})\s+({ones_pat})\b", _rep_tens, s, flags=re.IGNORECASE)

    unit_pat = "|".join(_EN_UNITS.keys())

    def _rep_num_unit(m: re.Match[str]) -> str:
        raw_n = m.group(1).lower()
        val = int(raw_n) if raw_n.isdigit() else (_EN_TENS.get(raw_n) or _EN_ONES.get(raw_n))
        if val is None:
            return m.group(0)
        return f"{val} {_EN_UNITS[m.group(2).lower()]}"

    s = re.sub(rf"\b(\d+|{tens_pat}|{ones_pat})\s+({unit_pat})\b", _rep_num_unit, s, flags=re.IGNORECASE)
    return s


def apply_bilingual_itn(text: str) -> str:
    return apply_en_numeral_itn(apply_zh_numeral_itn(text))


def build_direct_fp32_onnx_from_pt(
    src_int8_onnx: Path,
    pt_path: Path,
    keep_ctc_ids: list[int] | None,
) -> onnx.ModelProto:
    """Rebuild FP32 ONNX using 100% exact unquantized weights from `model.pt` (ZERO double-quantization!)."""
    m = onnx.load(str(src_int8_onnx))
    sd = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    prod_by_out: dict[str, onnx.NodeProto] = {}
    for n in m.graph.node:
        for o in n.output:
            prod_by_out[o] = n

    remove_nodes: set[int] = set()
    node_idx = {id(n): i for i, n in enumerate(m.graph.node)}
    new_nodes: list[onnx.NodeProto] = []
    new_inits: dict[str, np.ndarray] = {}
    used_old_inits: set[str] = set()
    inits_map = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

    matched = 0
    pruned_ctc = False

    for n in m.graph.node:
        if n.op_type != "Mul" or len(n.input) != 2:
            continue
        a, b = n.input
        p_a, p_b = prod_by_out.get(a), prod_by_out.get(b)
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
        clean = mmi.name.strip("/")
        if clean.endswith("/MatMul_quant"):
            clean = clean[: -len("/MatMul_quant")]
        cand = clean.replace("/", ".") + ".weight"
        pt_key = cand if cand in sd else ("ctc." + cand if ("ctc." + cand) in sd else None)
        if pt_key is None:
            raise RuntimeError(f"Unmatched weight in model.pt for {mmi.name} (tried {cand})")

        # PyTorch nn.Linear weight is (out, in); ONNX MatMul expects (in, out)!
        w_fp32 = np.ascontiguousarray(sd[pt_key].detach().float().numpy().T)
        if keep_ctc_ids is not None and w_fp32.ndim == 2 and w_fp32.shape[1] == 60515:
            w_fp32 = np.ascontiguousarray(w_fp32[:, keep_ctc_ids])
            pruned_ctc = True

        w_q_name = mmi.input[1]
        x_scale_name = dql.output[1]
        w_scale_name = scale_mul.input[1] if scale_mul.input[0] == x_scale_name else scale_mul.input[0]
        w_fp32_name = w_q_name + "_pt_fp32"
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
        matched += 1

    # Rebuild node list preserving topological order
    consumed_by_remaining: set[str] = set()
    for i, n in enumerate(m.graph.node):
        if i in remove_nodes or n.op_type == "DynamicQuantizeLinear":
            continue
        for inp in n.input:
            consumed_by_remaining.add(inp)

    repl_by_out = {rn.output[0]: rn for rn in new_nodes}
    final_nodes: list[onnx.NodeProto] = []
    for i, n in enumerate(m.graph.node):
        if i in remove_nodes:
            if n.output and n.output[0] in repl_by_out:
                final_nodes.append(repl_by_out[n.output[0]])
            continue
        if n.op_type == "DynamicQuantizeLinear" and not any(o in consumed_by_remaining for o in n.output):
            continue
        final_nodes.append(n)

    kept_inits: list[TensorProto] = []
    for init in m.graph.initializer:
        if init.name in used_old_inits:
            continue
        if pruned_ctc and init.name == "ctc.ctc_lo.bias":
            arr = sd["ctc.ctc_lo.bias"].detach().float().numpy()[keep_ctc_ids]
            kept_inits.append(numpy_helper.from_array(arr, name=init.name))
            continue
        kept_inits.append(init)
    for k, arr in new_inits.items():
        kept_inits.append(numpy_helper.from_array(arr, name=k))

    out_tensors = list(m.graph.output)
    if pruned_ctc and out_tensors:
        out_tensors[0].type.tensor_type.shape.dim[-1].dim_value = len(keep_ctc_ids)

    new_graph = helper.make_graph(
        final_nodes, m.graph.name, list(m.graph.input), out_tensors, initializer=kept_inits
    )
    out_model = helper.make_model(new_graph, opset_imports=m.opset_import)
    out_model.ir_version = m.ir_version
    print(f"  Injected {matched} EXACT FP32/BF16 weights from model.pt (pruned_ctc={pruned_ctc})", flush=True)
    return out_model


def eval_variant(
    label: str,
    onnx_path: Path,
    eval_items: list[dict[str, Any]],
    toks: list[bytes],
    blank_id: int,
    threads: int = 4,
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    in_name = sess.get_inputs()[0].name

    preds_raw, preds_itn = {}, {}
    latencies: list[float] = []
    for it in eval_items:
        rec = it["rec"]
        t1 = time.perf_counter()
        logits = sess.run(None, {in_name: it["lfr"]})[0][0]
        latencies.append((time.perf_counter() - t1) * 1000.0)
        hyp_raw = decode_ctc_ids(np.argmax(logits, axis=-1).tolist(), toks, blank_id)
        preds_raw[rec["id"]] = {"id": rec["id"], "hyp": hyp_raw}
        preds_itn[rec["id"]] = {"id": rec["id"], "hyp": apply_bilingual_itn(hyp_raw)}

    rep_raw = score_asr.score_predictions([it["rec"] for it in eval_items], preds_raw)
    rep_itn = score_asr.score_predictions([it["rec"] for it in eval_items], preds_itn)
    latencies.sort()

    def pack(r):
        ov, pc = r["overall"], r["per_category"]
        return {
            "overall_mer": ov["mer"],
            "ascend_mer": pc["eval_ascend_cs"]["mer"],
            "fleurs_zh_mer": pc["eval_fleurs_zh"]["mer"],
            "fleurs_en_mer": pc["eval_fleurs_en"]["mer"],
            "libri_other_mer": pc["eval_librispeech_other"]["mer"],
        }

    res = {
        "label": label,
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "load_ms": round(load_ms, 1),
        "cpu4t_p50_ms": round(latencies[len(latencies) // 2], 1),
        "cpu4t_p95_ms": round(latencies[int(len(latencies) * 0.95)], 1),
        "raw": pack(rep_raw),
        "with_bilingual_itn": pack(rep_itn),
    }
    print(f"  [{label}] {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Direct FP32 -> INT4 + Bilingual ITN baseline for Fun-ASR-Nano-CTC")
    parser.add_argument("--src-int8-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--pt-path", type=Path, default=ASR_DIR / "runs" / "lite_funasr_fp32_src" / "model.pt")
    parser.add_argument("--eval-dir", type=Path, default=ASR_DIR / "data" / "eval_frozen")
    parser.add_argument("--out-dir", type=Path, default=ASR_DIR / "runs" / "lite_funasr_direct_int4")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_onnx = args.src_int8_dir / "model.int8.onnx"
    toks_full = load_b64_tokens(args.src_int8_dir / "tokens.txt")
    blank_full = 60514
    keep_ids = build_zhen_ctc_keep_ids(toks_full, blank_full)
    toks_pruned = [toks_full[i] for i in keep_ids]
    blank_pruned = keep_ids.index(blank_full)

    print("[1/3] Precomputing Kaldi 80-mel + LFR(7,6) for all 400 frozen eval clips...", flush=True)
    eval_records = load_jsonl(args.eval_dir / "eval.jsonl")
    eval_items = [
        {"rec": r, "lfr": extract_kaldi_lfr(read_audio_16k_mono(args.eval_dir / r["audio_path"]))}
        for r in eval_records
    ]

    print("[2/3] Injecting exact FP32 weights from model.pt & direct-quantizing INT4 (b32 al0 & al4) + pruned INT8...", flush=True)
    fp32_model = build_direct_fp32_onnx_from_pt(src_onnx, args.pt_path, keep_ids)
    fp32_path = args.out_dir / "_tmp_funasr_zhen_fp32.onnx"
    onnx.save(fp32_model, str(fp32_path))

    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    i8_pruned = args.out_dir / "funasr_direct_zhen_int8.onnx"
    quantize_dynamic(str(fp32_path), str(i8_pruned), weight_type=QuantType.QUInt8)

    i4_al0 = args.out_dir / "funasr_direct_zhen_int4_b32_al0.onnx"
    q4_0 = MatMulNBitsQuantizer(copy.deepcopy(fp32_model), bits=4, block_size=32, is_symmetric=True)
    q4_0.process()
    q4_0.model.save_model_to_file(str(i4_al0), use_external_data_format=False)

    i4_al4 = args.out_dir / "funasr_direct_zhen_int4_b32_al4.onnx"
    q4_4 = MatMulNBitsQuantizer(copy.deepcopy(fp32_model), bits=4, block_size=32, is_symmetric=True, accuracy_level=4)
    q4_4.process()
    q4_4.model.save_model_to_file(str(i4_al4), use_external_data_format=False)

    print("[3/3] Benchmarking FP32 / Pruned-INT8 / Direct-INT4(al0 & al4) across all 400 clips (4T pure CPU)...", flush=True)
    results = [
        eval_variant("Direct FP32 (pruned 50k)", fp32_path, eval_items, toks_pruned, blank_pruned, args.threads),
        eval_variant("Direct INT8 (pruned 50k)", i8_pruned, eval_items, toks_pruned, blank_pruned, args.threads),
        eval_variant("Direct INT4 b32 al0", i4_al0, eval_items, toks_pruned, blank_pruned, args.threads),
        eval_variant("Direct INT4 b32 al4 (SIMD)", i4_al4, eval_items, toks_pruned, blank_pruned, args.threads),
    ]
    fp32_path.unlink(missing_ok=True)
    (args.out_dir / "direct_fp32_int4_400_benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
