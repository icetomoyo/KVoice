# KVoice 中英文轮次检测实验（`experiments/turn-detection`）

> 仓库总览与开源标杆对比见：[English README](../../README.md) | [简体中文 README](../../README.zh-CN.md)  
> **预训练离线权重（17.26 MB，100% 零 SA，MPL-2.0）**：[HuggingFace](https://huggingface.co/icetomoyo/kvoice-turn-hybrid-v2-clean) | [ModelScope（国内高速镜像）](https://modelscope.cn/models/icetomoyo/kvoice-turn-hybrid-v2-clean)  
> **KBot 100% 零 SA 一体化离线交付指南**见：[KBOT_INTEGRATION_GUIDE.md](KBOT_INTEGRATION_GUIDE.md)

本目录是 KVoice 中英文（普通话 / 英语 / 中英混说）轮次检测 A/B 路线与 **F3-Plus 100% 零 SA 商用一体化融合模型（`kvoice-turn-hybrid-v2-clean`，`v0.2.1`）** 的独立研发、训练、因果蒸馏、评测与离线打包工程。
完全独立于 KVoice HTTP 网关与 KBot 主程序，不修改 KBot，不采集用户日常语音，不提交原始音频、权重、缓存或检查点到 Git。

设计依据：[docs/research/turn-detection-training.md](../../docs/research/turn-detection-training.md) ｜ 历史 Phase 1–3.5 实验报告归档：[reports/PHASE3_5_FINAL_SUMMARY.md](reports/PHASE3_5_FINAL_SUMMARY.md)。

## 固定上游参考与零 SA 合规矩阵

| 上游 | 仓库 / 模型 | 许可 | 在 `v2-clean` 商用版中的角色 |
|---|---|---|---|
| Silero VAD v5 | `snakers4/silero-vad` | **MIT** | ✅ 随包内置神经 VAD（`silero-vad.onnx`，`2.14 MB`） |
| Whisper Tiny 底座 | `openai/whisper-tiny` | **MIT** | ✅ Route A 语音编码器初始权重 |
| Smart Turn 代码 &amp; 数据 | `pipecat-ai/smart-turn` / `smart-turn-data-v3.2-train`（64 片） | **BSD-2 / CC-BY-4.0** | ✅ 训练语料 + 开源基线对照（A0） |
| AISHELL-4（普通话多人会议） | `AISHELL/AISHELL-4`（70 场训练会议） | **Apache-2.0** | ✅ 中文自然停顿核心训练语料 |
| AMI IHM（英语多人会议） | `edinburghcstr/ami`（28 训练分片） | **CC-BY-4.0** | ✅ 英语自然停顿核心训练语料 |
| CueLight 代码 &amp; Nano (B0) | `sshah03/CueLight` / `cuelight-nano` | **Apache-2.0** | 开源流式基线对照（B0） |
| ASCEND（中/英/混说对话） | `CAiRE/ASCEND` | CC-BY-SA-4.0 | ⛔ **已从全部 `v2-clean` 商用训练彻底移除（0 条样本）**，仅用于离线零样本盲测评估 |

## 环境准备

```powershell
cd C:\Works\GitProj\KodaX-AI\KVoice\experiments\turn-detection
uv sync --python 3.12
```

## 核心可复现入口（`v2-clean` 100% 零 SA 商用全流程）

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = '.'

# 1. 基线因果回放与预处理一致性校验（合成回归集）
uv run python replay.py --threads 1

# 2. 构建 100% 零 SA 全量训练集（64 片 Smart Turn + 70 场 AISHELL-4 + 28 片 AMI，严格三轴零泄漏）
uv run python prepare.py --out-subdir phase4_clean_full --exclude-sa-train --freeze-eval-from phase2_3

# 3. 运行全量 8 套不变量、零 SA 合规与交付回归测试
Get-ChildItem tests\test_*.py | ForEach-Object { uv run python $_.FullName }

# 4. 训练 Route A（全 4 层解冻 + SpecAugment + 纯静音负例）
uv run python train_a.py --data-subdir phase4_clean_full --run-name route_a_phase4_clean_full --full-unfreeze --spec-aug --mix-pure-silence 2200

# 5. A1-Clean-Full -> B2-Clean-Full 因果软标签蒸馏训练（h256 流式哨兵）
uv run python train_b.py --data-subdir phase4_clean_full --run-name route_b_phase4_clean_full --teacher-a-ckpt runs/route_a_phase4_clean_full/unfreeze/best.pt --hidden-size 256

# 6. 导出 FP32 B2 与 L2_fc2 选择性 INT8 A1，执行真实语音量化门禁验收
uv run python export.py --data-subdir phase4_clean_full

# 7. 一键打包 KBot 100% 零 SA 离线交付包（models/release/kvoice-turn-hybrid-v2-clean/，17.26 MB，含 Silero VAD + SHA-256 + 黄金向量）
uv run python package_hybrid_release.py --variant v2-clean

# 8. 独立无 PyTorch 进程的 CPU/RSS + 30 分钟长稳 + 60 秒 4 核并发 ASR 50 Hz 压测
uv run python bench_cpu_isolated.py --data-subdir phase4_clean_full
```

## KBot 离线推理契约（`kvoice-turn-hybrid-v2-clean`）

导出模型与零 PyTorch 运行时（[kvoice_td/hybrid.py](kvoice_td/hybrid.py)）仅输出单调音频时标下的收句决策与概率，不具备提交、停播、审批或工具能力。完整架构、两档配置（`balanced` / `snappy_assistant`）、张量规范、20 行跨语言 Whisper 80-Mel 提取公式与黄金向量验收见 [KBOT_INTEGRATION_GUIDE.md](KBOT_INTEGRATION_GUIDE.md)：

- **内置神经 VAD `silero-vad.onnx`（`2.14 MB`，MIT）**：每 `32 ms`（`512` 采样 + `64` 上下文）运行一次（`0.082 ms`），替代纯能量 VAD 彻底根治房噪下静默计时器卡死问题。
- **因果蒸馏哨兵 `sentinel_b1_fp32.onnx`（`3.31 MB`）**：每 `20 ms` 喂入 `audio_chunk: float32[1, 320]` 与显式状态 `fe_state[1, 240]`、`h0[1, 256]`、`h1[1, 256]`，输出 `p_end[1, 1]` 及更新后的状态张量；拦截 `64.2%` 的句中停顿与 `100%` 纯静音。
- **语义裁判 `judge_a1_sel_int8.onnx`（`11.75 MB`）**：仅在哨兵放行的约 `36%` 停顿上按需唤醒，输入 `input_features: float32[1, 80, 800]`（16 kHz 最近 8s 左补零 Whisper 梅尔特征），输出 `p_end: float32[1, 1]`，按 `0.65 * p_a1 + 0.35 * p_b2 >= 0.57`（`balanced` 档）联合确认收句。
- **状态重置与因果保护**：新会话、提交收句、TTS 打断或静音切换时清零全部状态与 8s 环形缓冲；若 A1 推理（中位 `~35 ms`）期间用户重新开口，必须丢弃本次迟到结果。
