#!/usr/bin/env python3
"""End-to-end invariant tests for KVoice Phase 2 ASR pipeline (Route A & Route B, ONNX, INT8, Compliance)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ASR_DIR = Path(__file__).resolve().parents[1]
if str(ASR_DIR) not in sys.path:
    sys.path.insert(0, str(ASR_DIR))

from export_onnx import export_bundle  # noqa: E402
from kvoice_asr.data import assert_train_manifest_compliant  # noqa: E402
from kvoice_asr.decode import ctc_greedy_collapse, greedy_decode_logits  # noqa: E402
from kvoice_asr.features import SR, VariableLengthWhisperMel  # noqa: E402
from kvoice_asr.model_a import ConformerCtcModel, RouteAConfig  # noqa: E402
from kvoice_asr.model_b import RouteBConfig, WhisperEncoderCtcModel, select_pruned_layer_indices  # noqa: E402
from kvoice_asr.runtime import KVoiceOnnxAsr  # noqa: E402
from kvoice_asr.tokenizer import BilingualCtcTokenizer  # noqa: E402
from teacher_clean import filter_teacher_outputs  # noqa: E402


class TestAsrPipeline(unittest.TestCase):
    def test_tokenizer_bilingual_roundtrip_and_ctc_decode(self) -> None:
        corpus = [
            "把 git branch 切到 main 跑一下 pytest",
            "把 git status 检查一下确认提交 PR",
            "今天下午三点开会讨论 KVoice 架构",
            "hello world testing whisper conformer ctc",
        ]
        tok = BilingualCtcTokenizer.train_from_texts(corpus, max_zh_chars=500, en_bpe_vocab_size=200)
        self.assertEqual(tok.blank_id, 0)
        sample = "把 git branch 切到 main 跑一下 pytest"
        ids = tok.encode(sample)
        self.assertGreater(len(ids), 5)
        decoded = tok.decode_ids(ids)
        self.assertEqual(decoded, "把 git branch 切到 main 跑一下 pytest")

        # CTC duplicate & blank collapse
        raw_seq = [0, ids[0], ids[0], 0, ids[1], 0, 0, ids[2]]
        self.assertEqual(ctc_greedy_collapse(raw_seq), ids[:3])

    def test_variable_length_mel_no_30s_padding(self) -> None:
        mel = VariableLengthWhisperMel(pad_to_multiple=4)
        short_2s = np.zeros(2 * SR, dtype=np.float32)
        feat = mel(short_2s)
        self.assertEqual(feat.shape, (80, 200))
        self.assertEqual(feat.dtype, np.float32)

    def test_compliance_gate_blocks_sa_and_nc_in_asr(self) -> None:
        clean = [
            {"id": "1", "source_id": "aishell1_slr33", "split": "train"},
            {"id": "2", "source_id": "common_voice_zh", "teacher_id": ["qwen3_asr", "firered_asr2"], "split": "train"},
        ]
        res = assert_train_manifest_compliant(clean)
        self.assertTrue(res.ok)

        with self.assertRaises(RuntimeError):
            assert_train_manifest_compliant([{"id": "x", "source_id": "aishell4_slr111", "split": "train"}])

        with self.assertRaises(RuntimeError):
            assert_train_manifest_compliant([{"id": "y", "source_id": "wenetspeech", "split": "train"}])

    def test_dual_teacher_agreement_filter(self) -> None:
        a = [
            {"id": "c1", "source_id": "common_voice_zh", "teacher_hyp": "打开今天的日程表"},
            {"id": "c2", "source_id": "common_voice_zh", "teacher_hyp": "完全胡说八道"},
        ]
        b = {
            "c1": {"id": "c1", "teacher_hyp": "打开今天的日程表"},
            "c2": {"id": "c2", "teacher_hyp": "今天天气很好"},
        }
        kept = filter_teacher_outputs(a, b, max_agreement_mer=0.1)
        self.assertEqual([r["id"] for r in kept], ["c1"])
        self.assertEqual(kept[0]["teacher_id"], ["qwen3_asr", "firered_asr2"])

    def test_route_a_and_b_forward_backward_onnx_int8_roundtrip(self) -> None:
        self.assertEqual(select_pruned_layer_indices(12, 8), [0, 2, 3, 5, 6, 8, 9, 11])

        tok = BilingualCtcTokenizer.train_from_texts(
            ["打开终端跑 pytest", "check git status"], max_zh_chars=100, en_bpe_vocab_size=120
        )

        configs = [
            (
                "a",
                ConformerCtcModel(
                    RouteAConfig(vocab_size=tok.vocab_size, d_model=64, num_layers=2, num_heads=4, conv_kernel=7)
                ),
            ),
            (
                "b",
                WhisperEncoderCtcModel(
                    RouteBConfig(vocab_size=tok.vocab_size, keep_layers=2, d_model=64, num_heads=4, ffn_dim=128)
                ),
            ),
        ]

        for route, model in configs:
            # Verify forward & backward on GPU if available (RTX 5080 smoke check!)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device).train()
            x = torch.randn(2, 80, 120, device=device)  # 1.2s variable length!
            lens = torch.tensor([120, 80], dtype=torch.long, device=device)
            logits = model(x, lens)
            self.assertEqual(logits.shape, (2, 30, tok.vocab_size))
            logits.sum().backward()

            # Verify ONNX FP32 + Selective INT8 export & zero-PyTorch runtime reload
            model.cpu().eval()
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                ckpt_p = tmp_dir / f"route_{route}.pt"
                torch.save(
                    {
                        "meta": {"route": route, "config": model.cfg.to_dict()},
                        "vocab_tokens": tok.tokens,
                        "vocab_en_merges": [list(p) for p in tok.en_merges],
                        "state_dict": model.state_dict(),
                    },
                    ckpt_p,
                )
                bundle_dir = tmp_dir / f"bundle_{route}"
                policy = export_bundle(ckpt_p, bundle_dir, quantize_int8=True, bench_threads=1)
                self.assertLess(policy["benchmarks_cpu"]["pt_vs_onnx_fp32_max_diff"], 1e-4)

                rt = KVoiceOnnxAsr.from_bundle(bundle_dir, variant="int8", threads=1, verify_sha256=True)
                out = rt.transcribe(np.zeros(SR, dtype=np.float32))
                self.assertIn("text", out)
                self.assertEqual(out["logits_shape"], [1, 25, tok.vocab_size])
                del rt


if __name__ == "__main__":
    unittest.main()
