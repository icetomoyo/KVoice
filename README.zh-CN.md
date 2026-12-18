# KVoice

[English](README.md) | [简体中文](README.zh-CN.md)

**KVoice** 是一个以本地离线推理优先的语音基础设施项目，包含两大独立模块：

1. **统一 OpenAI Audio 协议语音网关**（架构与规范见 [`docs/`](docs/README.md)）：用同一套 HTTP 接口统一访问本机语音模型、局域网服务与显式授权的云端供应商。
2. **中英文独立离线轮次检测模型（`kvoice-turn-hybrid-v1`）**（完整研发、评测、零依赖运行时与打包脚本见 [`experiments/turn-detection/`](experiments/turn-detection/README.md)）：专为实时语音助手（首发 **KBot**）打造的**普通话 / 英语 / 中英混说（`zh-en`）**收句检测一体化方案，**无需启动 KVoice 服务、零 PyTorch、零 Transformers 依赖**，可直接随桌面安装包离线分发。

---

## 为什么 `kvoice-turn-hybrid-v1` 显著强于现有开源标杆

现有开源轮次检测模型长期存在明显短板：

- **纯流式声学小模型**（如 **CueLight Nano**）：体积小、抗静音干扰强，但缺少中文及中英混说语义表征，在真实口语停顿上判断能力弱，且连续双指令容易句内误切。
- **基于 Whisper 的语义分类模型**（如 **Smart Turn v3.2**）：在干净英文单句上表现不错，但在**中文犹豫/改口停顿上极易抢话**、**纯静音/底噪环境下存在高频误触发**，在真实长会话中为了控抢话不得不退回近 1 秒保守等待。

**`kvoice-turn-hybrid-v1`（`F3-Plus` 一体化双模型融合架构）** 将两者合二为一，打包后总计仅 **`13.44 MB`**，在严格盲测、响应延迟、中文改口抗抢话、纯静音鲁棒性与 CPU 开销上全面实现 **`1 + 1 > 2`**：

- **严格同说话人盲测领先 Smart Turn v3.2 `+0.1474` AUC** —— 在 463 对严格控制「同语料来源、同原始会话、同说话人、完全等长停顿」的盲测集上（来源分类器与纯计时器 AUC 均为 `0.5000`），本模型达到 **`0.7945` AUC（配对正确率 `80.6%`）**；其中**中文单科 `0.7478` vs `0.5914`（领先 `+0.1564`）**、**英文 `0.8134` vs `0.679`（`+0.134`）**、**中英混说 `0.8494` vs `0.769`（`+0.080`）**。
- **同等抢话率下响应快 `179 ms`，提前收句率高 `5.8 倍`** —— 在 26 场独立真实会话评测（默认 `balanced` 档）中，平均等待从 **`994.8 ms` 降至 `815.6 ms`**，提前收句率从 **`10.6%` 飙升至 `61.9%`**，抢话率持平（`6.44%` vs `6.22%`，纯模型误切仅 `2.22%`）。在近讲 1 对 1 模式（`snappy_assistant` 档）下，平均等待进一步低至 **`554 ms`（中位 `411 ms`，提前收句 `77%`）**。
- **中文改口与犹豫 `0 / 4` 抢话（Smart Turn 为 `3 / 4` 抢话）** —— 在 KBot 真实中文节奏回放集（句中停顿、改口、续说）中，本模型 **`0 / 4` 抢话**，而 Smart Turn v3.2 在 4 条改口停顿中有 **3 条给出 `>= 0.98` 的极高置信度直接打断用户**；双指令连续回放全间隔（`500/800/1000/1500 ms`）**`0.0%` 句内误切**。
- **行为反事实门禁 100% 通过，纯静音误触 `0.0%`** —— 将停顿底噪替换为等能量高斯噪声，或直接喂入纯静音/仅停顿音频，全部行为门禁通过（**纯静音误触 `0.0%`**，对比 **Smart Turn v3.2 的 `23.3%` 误触发失败**）。
- **单核 CPU 占用 `< 0.5%`，并发压测零超时** —— 50 Hz 流式哨兵（`3.31 MB`，单步 P95 `0.094 ms`）直接否决 **`72.9%`** 的停顿，仅在剩余约 `27%` 的停顿上按需唤醒选择性 INT8 语义裁判（`10.06 MB`，单次 P95 `27.4 ms`）。综合 CPU 仅 **`~0.31 CPU 秒/音频分钟`**，内存增量约 `60 MB`；在 4 核满载并发 ASR 压力下 60 秒 50 Hz 压测 **`0 / 3,000` 超时**，30 分钟连续流式（`90,000` 步）零漂移、零 NaN。

---

## 与开源标杆核心指标对比（单线程 CPU 实测）

所有结果均来自严格冻结、三轴零泄漏（说话人 / 原始会话 / 脚本族完全隔离）的统一评测框架，覆盖 **26 场独立真实会话**、**463 对严格同说话人等长盲测对**、**351 条外部人机对话（`ext_smart_turn_test`）** 以及 **KBot 中文节奏实录回放**：

| 评测维度 | `kvoice-turn-hybrid-v1`（`F3-Plus` 本方案） | `Smart Turn v3.2`（开源语义标杆） | `CueLight Nano`（开源流式标杆） | 纯静音计时器（`900 ms`） |
|---|---:|---:|---:|---:|
| **463 对严格盲测 AUC（总分 / 配对正确率）** | **`0.7945`（`80.6%`）** | `0.6471`（`65.3%`） | `0.6123`（`62.4%`） | `0.5000`（`50.0%`） |
| **严格盲测 — 中文普通话（`zh`）** | **`0.7478`** | `0.5914` | `0.587` | `0.500` |
| **严格盲测 — 英语（`en`）** | **`0.8134`** | `0.679` | `0.609` | `0.500` |
| **严格盲测 — 中英混说（`zh-en`）** | **`0.8494`** | `0.769` | `0.770` | `0.500` |
| **外部人机对话完整度 AUC（中文 / 总体）** | **`0.9442`** / `0.9312` | `0.9485` / `0.9777` | `0.701` / `0.930` | — |
| **26 场真实会话平均等待（`balanced`）** | **`815.6 ms`**（快 **`179 ms`**） | `994.8 ms` | `1010 ms` | `932 ms` |
| **26 场真实会话提前收句率（`balanced`）** | **`61.9%`**（**`5.8 倍`**） | `10.6%` | `6.0%` | `0.0%` |
| **26 场真实会话抢话率（纯模型误切）** | `6.44%`（`2.22%`） | `6.22%`（`1.78%`） | `5.33%`（`0.67%`） | `8.44%`（`0.00%`） |
| **近讲 1 对 1 平均 / 中位等待** | **`554 / 411 ms`**（`77%` 提前） | `776 / 832 ms`（`25.5%`） | `714 / 832 ms`（`30.5%`） | — |
| **KBot 中文改口停顿防抢话** | **`0 / 4` ✅** | `3 / 4`（`>= 0.98`）❌ | `0 / 4` ✅ | — |
| **双指令连续回放句内误切率** | **`0.0%` ✅** | `0.0%` ✅ | `25.0%` ❌ | `0.0%` |
| **纯静音 / 仅停顿误触发（行为反事实门禁）** | **`0.0%`（全部通过 ✅）** | `23.3%`（未通过 ❌） | `0.0%`（全部通过 ✅） | — |
| **离线包总大小 / CPU 开销（单核）** | **`13.44 MB`** / `~0.31 CPU 秒/分` | `8.28 MB` / `0.30 CPU 秒/分` | `1.46 MB` / `~0.27 CPU 秒/分` | `0 MB` |

> **为什么是真正的 `1 + 1 > 2`？** 即使与我们自己的两个单模型相比，融合后的打分在 463 对严格盲测上同样同时超越单独运行的 **A1-Assistant SelINT8**（`0.7828`，中文 `0.7271`）和 **B1-3.0 h256**（`0.6933`，中文 `0.6792`），同时彻底补齐了 Whisper 类单模型在纯静音/底噪反事实门禁上的短板。

---

## 一体化融合架构（`F3-Plus`）

宿主应用（如 KBot）现有的 **Silero VAD** 保持不变，只需在音频采集与 VAD 静默收句之间挂接 `kvoice-turn-hybrid-v1`：

```text
麦克风 16 kHz Mono PCM
  ├─► 每 20 ms (320 samples) ─► 流式哨兵 B1 (3.31 MB FP32 GRU, ~0.08 ms)
  │                               └─► 实时更新 p_b1 + 写入 8 秒环形缓冲
  └─► 现有 Silero VAD 报静默 >= min_silence_ms：
        1) vad_silence_ms >= max_wait_ms (1000 ms)   ─► 立即收句 ("timeout" 硬兜底)
        2) p_b1 < b1_gate (0.65)                     ─► 哨兵否决，跳过 72.9% 的 A1 调用 ("b1_veto")
        3) 否则提取 8s Whisper 80-Mel ─► 语义终审 A1 (10.06 MB 选择性 INT8, ~26 ms) ─► p_a1
           ⚠️ 因果保护：若 26 ms 推理期间用户重新开口说话，必须直接丢弃本次结果！
        4) 0.60 * p_a1 + 0.40 * p_b1 >= 0.60         ─► 立即收句 ("hybrid_confirm")
           否则继续等待下一次检查或硬兜底             ─► 继续等 ("judge_wait")
  └─► 每次提交收句 / TTS 打断 / 麦克风静音切换       ─► 调用 reset() 清零 B1 状态与 8s 缓冲
```

---

## 快速上手（零 PyTorch 离线推理）

### 1. 一键产出离线交付包

本地随时可复现产出 `13.44 MB` 的完整离线包（包含 2 个 ONNX 模型、梅尔滤波器矩阵、锁定策略 `policy.json` 及跨语言黄金测试向量 `test_vectors.json`）：

```bash
cd experiments/turn-detection
python package_hybrid_release.py
# 产出目录：experiments/turn-detection/models/release/kvoice-turn-hybrid-v1/
```

### 2. Python 极简集成示例（仅需 `numpy` + `onnxruntime`）

```python
from kvoice_td.hybrid import KVoiceHybridTurnDetector

detector = KVoiceHybridTurnDetector.from_bundle(
    "experiments/turn-detection/models/release/kvoice-turn-hybrid-v1",
    profile="balanced",   # 桌面默认推荐；单人近讲短指令可切 "snappy_assistant"
    threads=1,
    verify_sha256=True,
)

# 1. 音频采集回调：每 20 ms（320 个 float32 采样 @ 16 kHz，范围 [-1, 1]）
p_b1 = detector.feed_pcm_20ms(pcm_320)

# 2. 当 Silero VAD 检测到静默时：
gen = detector.turn_generation
decision = detector.check_pause(
    vad_silence_ms=current_vad_silence_ms,
    speech_resumed_during_eval=vad_detected_speech,
    expected_generation=gen,
)
if decision.should_end:
    commit_user_turn()
    detector.reset()
```

### 3. 运行交付完整性与回归测试

```powershell
$env:PYTHONPATH = "experiments/turn-detection"
python experiments/turn-detection/tests/test_hybrid_release.py
```

若需在 **TypeScript / Node / Rust / C++** 中直接调用 `onnxruntime` 集成（含完整张量契约、20 行纯数值 Whisper 80-Mel 公式与 `test_vectors.json` 验收步骤），请直接阅读 [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md)。

---

## 诚实的能力边界与许可说明

- **远场高回声多人会议室偏保守**：在 4–8 人远场中文会议录音（`AISHELL-4`）上，模型以不乱抢话为优先（约 `25%` 提前收句，其余稳妥退回 `1000 ms` 兜底）。
- **起评静默底线**：不建议将 `min_silence_ms` 调低至 `< 350 ms`。默认推荐上线 `balanced` 档（`550 ms / 1000 ms`），纯单人近讲短指令场景再按需开放 `snappy_assistant` 档（`350 ms / 850 ms`）。
- **数据来源与开源协议**：全程不采集任何用户日常语音。A 路线底座为 `openai/whisper-tiny`（MIT），微调语料包含 `pipecat-ai/smart-turn-data-v3.2-train`（CC-BY-4.0）、`CAiRE/ASCEND`（CC-BY-SA-4.0）、`edinburghcstr/ami`（CC-BY-4.0）与 `AISHELL-4`（Apache-2.0）；闭源商业软件随包分发权重前，请核对 `CC-BY-SA-4.0` 的署名与相同方式共享条款。

---

## 仓库目录导览

| 路径 | 说明 |
|---|---|
| [`docs/README.md`](docs/README.md) | KVoice 统一 OpenAI Audio 网关设计与协议规范 |
| [`docs/research/turn-detection-training.md`](docs/research/turn-detection-training.md) | 中英文轮次检测 A/B 路线原始研究与训练设计 |
| [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md) | KBot 一体化离线集成完整指南、张量契约与上线 Checklist |
| [`experiments/turn-detection/kvoice_td/hybrid.py`](experiments/turn-detection/kvoice_td/hybrid.py) | 零 PyTorch / 零 Transformers 独立运行时实现（`KVoiceHybridTurnDetector`） |
| [`experiments/turn-detection/PHASE3_5_FINAL_SUMMARY.md`](experiments/turn-detection/PHASE3_5_FINAL_SUMMARY.md) | Phase 3.5 双记分牌完整评测与消融结论 |
| [`experiments/turn-detection/README.md`](experiments/turn-detection/README.md) | 轮次检测训练、数据构建、评测与导出命令手册 |
