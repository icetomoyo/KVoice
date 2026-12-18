# KVoice 中英文轮次检测实验（`experiments/turn-detection`）

> 仓库总览与与开源标杆对比见：[English README](../../README.md) | [简体中文 README](../../README.zh-CN.md)  
> **KBot 一体化离线交付指南**见：[KBOT_INTEGRATION_GUIDE.md](KBOT_INTEGRATION_GUIDE.md)

本目录是 KVoice 中英文（普通话 / 英语 / 中英混说）轮次检测 A/B 路线与 **F3-Plus 一体化融合模型（`kvoice-turn-hybrid-v1`）** 的独立研发、训练、评测与离线打包工程。
完全独立于 KVoice HTTP 网关与 KBot 主程序，不修改 KBot，不采集用户日常语音，不提交原始音频、权重、缓存或检查点到 Git。

设计依据：[docs/research/turn-detection-training.md](../../docs/research/turn-detection-training.md) ｜ 最终阶段评测报告：[PHASE3_5_FINAL_SUMMARY.md](PHASE3_5_FINAL_SUMMARY.md)。

## 固定上游参考

| 上游 | 仓库 / 模型 | 固定版本 | 许可 |
|---|---|---|---|
| Smart Turn 代码 | `pipecat-ai/smart-turn` | `4e12f2bbef04e47c348836f57100885f6973a5ae` | BSD-2-Clause |
| Smart Turn v3.2 CPU (A0) | `pipecat-ai/smart-turn-v3` | `f766f81d3cfdf7737ac64aad813d91bbfd56bf93` (`SHA-256: 2bb02631...e4f`) | BSD-2-Clause |
| CueLight 代码 | `sshah03/CueLight` | `1bec2a261aa01572594e5c87dd858c7af9a1cc8b` | Apache-2.0 |
| CueLight Nano (B0) | `sshah03/cuelight-nano` | `8bc69fe809cd9b6968e65f3bd00439724b5a7c67` | Apache-2.0 |
| Smart Turn 数据 | `pipecat-ai/smart-turn-data-v3.2-train` / `test` | `f8c95d28...` / `dfc17924...` | CC-BY-4.0 |
| ASCEND（中/英/混说真实对话） | `CAiRE/ASCEND` | `737e9800ae31be9932ba8464c80366559bd28424` | CC-BY-SA-4.0 |
| AMI IHM（英语真实多人会议） | `edinburghcstr/ami` | `46f28f2503e2ec48f8867a84eef356c70476beab` | CC-BY-4.0 |

## 环境准备

```powershell
cd C:\Works\GitProj\KodaX-AI\KVoice\experiments\turn-detection
uv sync --python 3.12
```

## 核心可复现入口

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = '.'

# 1. 基线因果回放与预处理一致性校验（合成回归集）
uv run python replay.py --threads 1

# 2. 统一单时间轴数据构建与严格三轴隔离切分（Phase 3.0 冻结 DEV/EVAL）
uv run python prepare.py --out-subdir phase3_0

# 3. 运行全量 8 套不变量与交付回归测试
Get-ChildItem tests\test_*.py | ForEach-Object { uv run python $_.FullName }

# 4. A 路线（Assistant-First）与 B 路线（3-View 增强 h256）训练
uv run python train_a.py --data-subdir phase3_0 --run-name route_a_phase3_5_asst
uv run python train_b.py --data-subdir phase3_0 --run-name route_b_phase3_0_h256

# 5. 导出 FP32 / 选择性 INT8 ONNX 并执行真实语音量化门禁验收
uv run python export.py --data-subdir phase3_0

# 6. 运行 F3-Plus 一体化双模型联合评测（26 场独立会话 + 463 对严格盲测 + KBot 实录）
uv run python eval_hybrid_fusion.py

# 7. 一键打包 KBot 离线交付包（models/release/kvoice-turn-hybrid-v1/，13.44 MB，含 SHA-256 与黄金向量）
uv run python package_hybrid_release.py

# 8. 独立无 PyTorch 进程的 CPU/RSS + 30 分钟长稳 + 60 秒 4 核并发 ASR 50 Hz 压测
uv run python bench_cpu_isolated.py --data-subdir phase3_0
```

## KBot 离线推理契约（`kvoice-turn-hybrid-v1`）

导出模型与零 PyTorch 运行时（[kvoice_td/hybrid.py](kvoice_td/hybrid.py)）仅输出单调音频时标下的收句决策与概率，不具备提交、停播、审批或工具能力。完整架构、两档配置（`balanced` / `snappy_assistant`）、张量规范、20 行跨语言 Whisper 80-Mel 提取公式与黄金向量验收见 [KBOT_INTEGRATION_GUIDE.md](KBOT_INTEGRATION_GUIDE.md)：

- **哨兵 `sentinel_b1_fp32.onnx`（`3.31 MB`）**：每 20 ms 喂入 `audio_chunk: float32[1, 320]` 与显式状态 `fe_state[1, 240]`、`h0[1, 256]`、`h1[1, 256]`，输出 `p_end[1, 1]` 及更新后的状态张量；拦截 `72.9%` 的句中停顿与纯静音。
- **裁判 `judge_a1_sel_int8.onnx`（`10.06 MB`）**：仅在哨兵放行的约 `27%` 停顿上按需唤醒，输入 `input_features: float32[1, 80, 800]`（16 kHz 最近 8s 左补零 Whisper 梅尔特征），输出 `p_end: float32[1, 1]`，按 `0.60 * p_a1 + 0.40 * p_b1 >= 0.60`（`balanced` 档）联合确认收句。
- **状态重置与因果保护**：新会话、提交收句、TTS 打断或静音切换时清零全部状态与 8s 环形缓冲；若 A1 推理（~26 ms）期间用户重新开口，必须丢弃本次迟到结果。
