# KVoice 中英文轮次检测实验（`experiments/turn-detection`）

本目录是 KVoice 中英文（普通话 / 英语 / 中英混说）轮次检测 A/B 路线的独立研发与训练实验工程。
完全独立于 KVoice HTTP 网关与 KBot 主程序，不修改 KBot，不采集用户日常语音，不提交原始音频、权重、缓存或检查点到 Git。

设计依据：[docs/research/turn-detection-training.md](../../docs/research/turn-detection-training.md)。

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

## 六个可复现入口

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'

# 1. 基线因果回放与预处理一致性校验（合成回归集）
uv run python replay.py --threads 1

# 2. 统一单时间轴数据构建与严格三轴隔离切分（Phase 1.6）
uv run python prepare.py --out-subdir phase1_6

# 3. 运行不变量单元测试
$env:PYTHONPATH = '.'
uv run python tests/test_phase15_invariants.py
uv run python tests/test_phase16_invariants.py

# 4. A 路线训练（小批过拟合冒烟 -> 冻结编码器训头 -> 解冻末两层微调 + 温度校准）
uv run python train_a.py --data-subdir phase1_6 --run-name route_a_phase1_6

# 5. B 路线训练（因果流式等价校验 -> B1 纯标签；B2 仅在通过自动 teacher_gate 后启用）
uv run python train_b.py --data-subdir phase1_6 --run-name route_b_phase1_6

# 6. 导出 FP32 / INT8 ONNX 并执行真实语音量化门禁验收
uv run python export.py `
  --data-subdir phase1_6 `
  --out-manifest export_manifest_phase1_6.json `
  --route-a-head-ckpt runs/route_a_phase1_5/a1_head_only_best.pt `
  --route-a-ckpt runs/route_a_phase1_5/a1_partial_unfreeze_best.pt `
  --route-b-ckpt runs/route_b_phase1_5/b1_pure_best.pt

# 7. 单线程 CPU 评测（含纯静音计时器基线、全时间轴正负反事实消融与自动教师门禁）
uv run python evaluate.py --data-subdir phase1_6 --export-manifest export_manifest_phase1_6.json --out-name phase1_6_evaluation_report.json --threads 1

# 8. 独立无 PyTorch 进程的 CPU/RSS + 50 Hz 持续节拍 + 并发编码器压测
uv run python bench_cpu_isolated.py --data-subdir phase1_6 --out-name standalone_cpu_rss_bench_phase1_6.json
```

## KBot 离线推理契约

无论 A 路线还是 B 路线，导出模型仅输出单调音频时标下的收句概率，不具备提交、停播、审批或工具能力：

```json
{
  "modelVersion": "kvoice-b1-pure-phase1-int8",
  "audioThroughMs": 1840.0,
  "pEnd": 0.8124
}
```

- **A 路线 ONNX**：输入 `input_features: float32[1, 80, 800]`（16 kHz 最近 8s 左补零 Whisper 梅尔特征），输出 `p_end: float32[1, 1]`。
- **B 路线 ONNX**：每 20 ms 喂入 `audio_chunk: float32[1, 320]` 与显式状态 `fe_state[1, 240]`、`h0[1, 256]`、`h1[1, 256]`，输出 `p_end[1, 1]` 及更新后的三个状态张量；新会话、切换用户、断连重连或宿主重置轮次时清零全部状态张量。
