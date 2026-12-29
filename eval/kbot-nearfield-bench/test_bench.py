#!/usr/bin/env python3
"""Unit tests for KBot nearfield benchmark prompts, ASR scorer, and compliance gate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import compliance_gate  # noqa: E402
import score_asr  # noqa: E402


class TestPromptsIntegrity(unittest.TestCase):
    def test_prompts_v1_schema_and_counts(self) -> None:
        prompts_path = BENCH_DIR / "prompts_v1.jsonl"
        self.assertTrue(prompts_path.is_file(), "prompts_v1.jsonl must exist")
        items = score_asr.load_jsonl(prompts_path)
        self.assertEqual(len(items), 240, "prompts_v1.jsonl must contain exactly 240 items")

        ids = [x["id"] for x in items]
        self.assertEqual(len(ids), len(set(ids)), "Prompt IDs must be unique")

        by_cat: dict[str, int] = {}
        kws_pos = 0
        kws_neg = 0
        for item in items:
            cat = item["category"]
            by_cat[cat] = by_cat.get(cat, 0) + 1
            self.assertIn("text", item)
            self.assertIsInstance(item.get("terms", []), list)
            if cat == "code_switch_tech":
                self.assertGreaterEqual(
                    len(item["terms"]), 1, f"{item['id']} must list technical terms"
                )
            if cat == "kws_wake":
                if item.get("kws_label") == "positive":
                    kws_pos += 1
                elif item.get("kws_label") == "hard_negative":
                    kws_neg += 1
            if cat == "noise_silence":
                self.assertEqual(item["text"], "", f"{item['id']} silence item must have empty ref")

        self.assertEqual(
            by_cat,
            {
                "daily_zh": 50,
                "code_switch_tech": 60,
                "numbers_itn": 35,
                "pause_repair": 35,
                "kws_wake": 30,
                "noise_silence": 30,
            },
        )
        self.assertEqual(kws_pos, 15)
        self.assertEqual(kws_neg, 15)


class TestComplianceGate(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = compliance_gate.load_registry()

    def test_approves_clean_zero_sa_manifest(self) -> None:
        records = [
            {"source_id": "aishell1_slr33", "split": "train"},
            {"source_id": "common_voice_zh", "teacher_id": ["qwen3_asr", "firered_asr2"], "split": "train"},
            {"source_id": "librispeech_slr12", "split": "train"},
            {"source_id": "kbertvits_synth", "is_synthetic": True, "split": "train"},
        ]
        res = compliance_gate.validate_records(
            records, self.registry, max_synthetic_ratio=0.25
        )
        self.assertTrue(res.ok, res.errors)
        self.assertAlmostEqual(res.synthetic_ratio, 0.25)

    def test_blocks_aishell4_sa_and_nc_and_non_osi(self) -> None:
        for bad_id in ["aishell4_slr111", "wenetspeech", "sensevoice_weights", "moonshine_zh", "unknown_corp"]:
            res = compliance_gate.validate_records(
                [{"source_id": bad_id, "split": "train"}],
                self.registry,
            )
            self.assertFalse(res.ok, f"Expected {bad_id} to be rejected")

    def test_blocks_eval_leakage_and_excessive_synthetic(self) -> None:
        leak_res = compliance_gate.validate_records(
            [{"source_id": "kbot_self_recorded", "split": "eval"}],
            self.registry,
        )
        self.assertFalse(leak_res.ok)

        path_leak_res = compliance_gate.validate_records(
            [
                {
                    "source_id": "kbot_self_recorded",
                    "split": "train",
                    "audio_path": "eval/kbot-nearfield-bench/recordings/spk01/cs_001.wav",
                }
            ],
            self.registry,
        )
        self.assertFalse(path_leak_res.ok)

        synth_res = compliance_gate.validate_records(
            [
                {"source_id": "aishell1_slr33", "split": "train"},
                {"source_id": "kbertvits_synth", "split": "train"},
            ],
            self.registry,
            max_synthetic_ratio=0.25,
        )
        self.assertFalse(synth_res.ok)

    def test_require_snapshots_enforces_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            res_missing = compliance_gate.validate_records(
                [{"source_id": "aishell1_slr33", "split": "train"}],
                self.registry,
                licenses_dir=tmp_dir,
                require_snapshots=True,
            )
            self.assertFalse(res_missing.ok)

            (tmp_dir / "aishell1_slr33.LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")
            res_present = compliance_gate.validate_records(
                [{"source_id": "aishell1_slr33", "split": "train"}],
                self.registry,
                licenses_dir=tmp_dir,
                require_snapshots=True,
            )
            self.assertTrue(res_present.ok, res_present.errors)


class TestAsrScorer(unittest.TestCase):
    def test_mixed_scoring_terms_and_hallucination(self) -> None:
        prompts = [
            {
                "id": "p1",
                "category": "code_switch_tech",
                "text": "把 git branch 切到 main 跑一下 pytest",
                "terms": ["git branch", "main", "pytest"],
            },
            {
                "id": "p2",
                "category": "daily_zh",
                "text": "明天上午九点提醒我开会",
                "terms": [],
            },
            {
                "id": "s1",
                "category": "noise_silence",
                "text": "",
                "terms": [],
            },
            {
                "id": "s2",
                "category": "noise_silence",
                "text": "",
                "terms": [],
            },
        ]
        preds = {
            "p1": {"id": "p1", "hyp": "把 Git branch 切到 main 跑一下 py test", "audio_sec": 2.0, "infer_ms": 180.0},
            "p2": {"id": "p2", "hyp": "明天上午九点提醒我开慧", "audio_sec": 2.0, "infer_ms": 220.0},
            "s1": {"id": "s1", "hyp": "", "audio_sec": 3.0, "infer_ms": 90.0},
            "s2": {"id": "s2", "hyp": "嗯", "audio_sec": 3.0, "infer_ms": 110.0},
        }
        report = score_asr.score_predictions(prompts, preds)
        ov = report["overall"]
        self.assertEqual(report["scored_items"], 4)
        self.assertEqual(report["missing_items"], 0)
        # All 3 terms hit (including compact match 'py test' -> 'pytest')
        self.assertEqual(ov["terms_hit"], 3)
        self.assertEqual(ov["terms_total"], 3)
        self.assertEqual(ov["term_recall"], 1.0)
        # 1 out of 2 silence clips hallucinated
        self.assertEqual(ov["silence_hallucination_rate"], 0.5)
        self.assertGreater(ov["mer"], 0.0)
        self.assertLess(ov["mer"], 0.25)
        self.assertIsNotNone(report["performance"]["rtf_p50"])
        self.assertIsNotNone(report["performance"]["rtfx"])
        self.assertIn("overall_norm", report)
        self.assertIn("macro_mer", ov)
        self.assertIn("ier", ov)
        self.assertIn("rep_5gram_rate", ov)

    def test_evaluator_v2_standard_normalization_and_metrics(self) -> None:
        # 1. Chinese numbers TN, Traditional->Simplified, fillers, [UNK]
        self.assertEqual(score_asr.pair_norm_mer("2011年8月15日有3万只", "二零一一年八月十五日有三万只"), 0.0)
        self.assertEqual(score_asr.pair_norm_mer("臺灣語言測試", "台湾语言测试"), 0.0)
        self.assertEqual(score_asr.pair_norm_mer("呃 我嗯觉得 [UNK] 没问题", "我觉得没问题"), 0.0)
        # 2. English contractions, UK->US, spoken numbers, spaced acronyms, diacritics
        self.assertEqual(score_asr.pair_norm_mer("I'm sure he won't see the splendours", "I am sure he will not see the splendors"), 0.0)
        self.assertEqual(score_asr.pair_norm_mer("25 to 30 in 1940", "twenty five to thirty in nineteen forty"), 0.0)
        self.assertEqual(score_asr.pair_norm_mer("studying e c e and a i at m s c", "studying ece and ai at msc"), 0.0)
        self.assertEqual(score_asr.pair_norm_mer("bien élevé", "bien eleve"), 0.0)
        # Guard: 'a' and 'i' in normal English should NOT collapse
        self.assertEqual(score_asr.tokenize_standard("i am a big cat"), ["i", "am", "a", "big", "cat"])
        # 3. 5-gram repetition hallucination & IER + Macro-MER + RTFx
        prompts = [
            {"id": "a1", "category": "cat_a", "text": "hello world", "terms": []},
            {"id": "b1", "category": "cat_b", "text": "测试语音识别", "terms": []},
        ]
        preds = {
            "a1": {"id": "a1", "hyp": "hello world", "audio_sec": 4.0, "infer_ms": 200.0},
            "b1": {
                "id": "b1",
                "hyp": "测试语音识别测试语音识别测试语音识别",
                "audio_sec": 6.0,
                "infer_ms": 300.0,
            },
        }
        rep = score_asr.score_predictions(prompts, preds, norm_mode="dual")
        self.assertAlmostEqual(rep["performance"]["rtfx"], 20.0)
        self.assertEqual(rep["overall_norm"]["rep_5gram_rate"], 0.5)
        self.assertGreater(rep["overall_norm"]["ier"], 1.0)
        # cat_a MER=0.0, cat_b MER=2.0 -> macro_mer = 1.0
        self.assertAlmostEqual(rep["overall_norm"]["macro_mer"], 1.0)


if __name__ == "__main__":
    unittest.main()
