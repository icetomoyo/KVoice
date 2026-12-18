<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-zh-light.svg" />
  <img alt="KVoice — 听懂停顿，绝不乱抢话" src="docs/assets/hero-zh-light.svg" width="100%" />
</picture>

<br />

<p>
  <a href="https://huggingface.co/icetomoyo/kvoice-turn-hybrid-v2-clean"><img alt="HuggingFace 权重" src="https://img.shields.io/badge/HuggingFace-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%20(17.26%20MB)-FFD21E?style=flat-square&logo=huggingface&logoColor=14161A" /></a>
  <a href="https://modelscope.cn/models/icetomoyo/kvoice-turn-hybrid-v2-clean"><img alt="ModelScope 国内镜像" src="https://img.shields.io/badge/ModelScope-%E5%9B%BD%E5%86%85%E9%AB%98%E9%80%9F%E9%95%9C%E5%83%8F-624AFF?style=flat-square" /></a>
  <a href="LICENSE"><img alt="协议 MPL-2.0 零 SA" src="https://img.shields.io/badge/%E5%8D%8F%E8%AE%AE-MPL--2.0%20%C2%B7%20%E9%9B%B6%20SA-15803D?style=flat-square" /></a>
  <img alt="运行时 零 PyTorch" src="https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E6%97%B6-%E9%9B%B6%20PyTorch-171717?style=flat-square" />
  <img alt="语言 中 英 混说" src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%20%C2%B7%20%E8%8B%B1%20%C2%B7%20%E6%B7%B7%E8%AF%B4-0369A1?style=flat-square" />
  <img alt="CPU 占用 小于 0.9%" src="https://img.shields.io/badge/CPU%20%E5%8D%A0%E7%94%A8-%3C%200.9%25%20%E5%8D%95%E6%A0%B8-0F766E?style=flat-square" />
</p>

<p>
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#benchmarks">核心基准对比</a> ·
  <a href="#zero-barge-in">防抢话与零误触</a> ·
  <a href="#architecture">融合架构</a> ·
  <a href="#quick-start">60 秒上手</a> ·
  <a href="#project-scope">商用许可与边界</a>
</p>

</div>

---

**KVoice** 是一个本地离线优先的语音基础设施项目，核心交付物为开箱可用的 **`kvoice-turn-hybrid-v2-clean`**（`v0.2.1`）—— 专为实时语音助手（首发 **KBot**）打造的 **100% 零 SA 可商用纯净版****普通话 / 英语 / 中英混说（`zh-en`）**离线轮次检测一体化方案，总计 **`17.26 MB`** ONNX 离线包（**已内置 `silero-vad.onnx`、无需启动 KVoice 服务、零 PyTorch、零 Transformers**），并同步推进统一 OpenAI Audio 协议语音网关设计规范。

| 严格盲测 AUC 与配对率 | 中文人机对话完整度 | 中文改口防抢话 | 纯静音 / 底噪误触发 |
|:---:|:---:|:---:|:---:|
| **`+0.1391` / `81.6%`** | **`0.9587`** | **`0 / 4`** | **`0.0%`** |
| `0.7862` vs `0.6471` Smart Turn（中文 `+0.1575`） | 反超 `Smart Turn v3.2`（`0.9485`） | 零抢话（对比 Smart Turn `3 / 4`） | 反事实门禁全通过（对比 `23.3%` 失败） |

---

<h2 id="benchmarks">与开源标杆核心指标对比</h2>

所有数据均来自严格冻结、**三轴零泄漏**（说话人 / 原始会话 / 脚本族完全隔离）的单线程 CPU 统一评测框架，覆盖 **26 场独立真实会话**、**463 对严格同说话人等长盲测对**（`ASCEND` 部分为 100% 零样本评测）、**351 条外部人机对话（`ext_smart_turn_test`）** 以及 **KBot 中文节奏实录回放**：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-zh-light.svg" />
  <img alt="KVoice 与开源标杆核心指标对比" src="docs/assets/benchmarks-zh-light.svg" width="100%" />
</picture>

<br />

<details>
<summary><strong>展开完整 13 项评测与消融对比表（单线程 CPU 实测，100% 零 SA）</strong></summary>

<br />

| 评测维度 | `kvoice-turn-hybrid-v2-clean`（`F3-Plus` 零 SA 商用版） | `Smart Turn v3.2`（开源语义标杆） | `CueLight Nano`（开源流式标杆） | 纯静音计时器（`900 ms`） |
|---|---:|---:|---:|---:|
| **商业闭源随包合规性** | **100% 零 SA（`MIT + Apache-2.0 + CC-BY-4.0`）✅** | `BSD-2 + CC-BY-4.0` ✅ | `Apache-2.0` ✅ | 无模型 |
| **463 对严格盲测 AUC（总分 / 配对正确率）** | **`0.7862`（`81.6%`）** | `0.6471`（`65.3%`） | `0.6123`（`62.4%`） | `0.5000`（`50.0%`） |
| **严格盲测 — 中文普通话（`zh`）** | **`0.7489`**（`+0.1575`） | `0.5914` | `0.587` | `0.500` |
| **严格盲测 — 英语（`en`）** | **`0.8070`**（`+0.1280`） | `0.679` | `0.609` | `0.500` |
| **严格盲测 — 中英混说（`zh-en`，零样本）** | **`0.7906`**（`+0.0216`） | `0.769` | `0.770` | `0.500` |
| **外部人机对话完整度 AUC（中文 / 总体）** | **`0.9587`** / **`0.9712`** | `0.9485` / `0.9777` | `0.701` / `0.930` | — |
| **26 场真实会话平均等待（`balanced`）** | **`860.6 ms`**（快 **`134 ms`**） | `994.8 ms` | `1010 ms` | `932 ms` |
| **26 场真实会话提前收句率（`balanced`）** | **`46.3%`**（**`4.4 倍`**） | `10.6%` | `6.0%` | `0.0%` |
| **26 场真实会话抢话率（纯模型误切）** | `7.11%`（`3.11%`） | `6.22%`（`1.78%`） | `5.33%`（`0.67%`） | `8.44%`（`0.00%`） |
| **近讲 1 对 1（`snappy_assistant`）等待 / 抢话** | **`631.5 / 434 ms`**（`60%` 提前，**抢话仅 `4.13%`**） | `776 / 832 ms`（`25.5%`，抢话 `8.26%`） | `714 / 832 ms`（`30.5%`） | — |
| **KBot 中文改口停顿防抢话** | **`0 / 4` ✅** | `3 / 4`（`>= 0.98`）❌ | `0 / 4` ✅ | — |
| **双指令连续回放句内误切率** | **`0.0%` ✅** | `0.0%` ✅ | `25.0%` ❌ | `0.0%` |
| **纯静音 / 仅停顿误触发（行为反事实门禁）** | **`0.0%`（全部通过 ✅）** | `23.3%`（未通过 ❌） | `0.0%`（全部通过 ✅） | — |
| **离线包总大小 / CPU 开销（单核，含 Silero VAD）** | **`17.26 MB`** / `~0.50 CPU 秒/分` | `8.28 MB` / `0.30 CPU 秒/分` | `1.46 MB` / `~0.27 CPU 秒/分` | `0 MB` |

</details>

> **为什么是真正的 `1 + 1 > 2`？** 在全程 **100% 零 SA 语料**（64 片 Smart Turn + 70 场 AISHELL-4 + 28 片 AMI，零使用 `ASCEND`）上，经 **A1 → B2 因果蒸馏**的流式哨兵 **B2-Clean-Full**（`0.6641` AUC，中文单科跃升 `+0.070`）与全 4 层解冻的 **A1-Clean-Full（`L2_fc2` 选择性 INT8）**（`0.7856` AUC）融合后，在 463 对严格盲测（来源分类器与纯计时器均为 `0.5000`）上取得 **`0.7862` AUC / `81.64%` 配对正确率**，中文人机对话以 **`0.9587`** 直接反超 `Smart Turn v3.2`（`0.9485`），并彻底补齐了 Whisper 类单模型在纯静音/底噪反事实门禁上的短板。

---

<h2 id="zero-barge-in">不抢改口停顿，纯静音零误触发</h2>

现有开源轮次检测模型长期存在明显短板：纯流式小模型（如 **CueLight Nano**）缺少中文语义理解、双指令连续回放误切高达 `25.0%`；基于 Whisper 的语义模型（如 **Smart Turn v3.2**）在中文改口停顿上极易抢话，且纯静音误触发高达 `23.3%`。**`kvoice-turn-hybrid-v2-clean`** 一次性消除两类硬伤：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/safety-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/safety-zh-light.svg" />
  <img alt="中文改口防抢话实录与行为反事实门禁" src="docs/assets/safety-zh-light.svg" width="100%" />
</picture>

- **中文改口与犹豫 `0 / 4` 抢话**：在 KBot 真实中文节奏回放集（句中停顿、改口、续说）中保持 **`0 / 4`** 零打断，对比 Smart Turn v3.2 在 **`3 / 4`** 改口处以 `>= 0.98` 置信度直接抢话。
- **行为反事实门禁 100% 通过**：将停顿底噪替换为等能量高斯噪声或直接喂入纯静音音频，误触发 **`0.0%`**（对比 Smart Turn v3.2 `23.3%` 失败）；双指令连续回放全间隔（`500/800/1000/1500 ms`）句内误切 **`0.0%`**（`1500 ms` 间隔 `100%` 干净切分）。
- **近讲 1 对 1 抢话减半、响应提速近 400 ms**：在 `snappy_assistant` 档下，零样本双语近讲中位等待仅 **`434 ms`**（平均 `631.5 ms`，提前收句 `60.0%`），总抢话率仅 **`4.13%`（纯模型仅 `1.65%`）** —— 抢话率只有 Smart Turn v3.2（`8.26%`）的一半，中位响应快 **`398 ms`**。

---

<h2 id="architecture">F3-Plus 一体化双通路融合架构（内置 Silero VAD）</h2>

完整离线端侧语音收句链路打包在单一 `17.26 MB` 目录内，**内置 `silero-vad.onnx`**（`2.14 MB` MIT），直接根治纯能量 VAD 在普通室内底噪下卡死静默计时器的问题：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-zh-light.svg" />
  <img alt="KVoice F3-Plus 一体化双通路融合架构" src="docs/assets/architecture-zh-light.svg" width="100%" />
</picture>

- **内置神经 VAD（`silero-vad.onnx`）**：`2.14 MB` MIT，每 32 ms 帧仅 `0.082 ms`，将普通房噪下的有效静默检出率从能量 VAD 的 `39.7%–55.0%` 提升至 **`95.9%–97.4%`**。
- **50 Hz 常驻因果蒸馏哨兵（`B2`）**：每 `20 ms` 仅耗时 `0.094 ms` P95（`3.31 MB` FP32 GRU），在停顿发生瞬间直接否决 **`64.2%`** 的未说完停顿（`p_b2 < 0.35`），零语义模型开销。
- **按需唤醒语义裁判（`A1`）**：仅对剩余约 `36%` 的候选停顿提取 8 秒 Whisper 80-Mel 进行选择性 INT8 终审（`11.75 MB`，保留注意力、分类头与异常敏感层 `L2_fc2` 为 FP32，量化误差直降 `5.1×`，中位 `35.1 ms`），并内置**因果保护门**——若推理期间用户重新开口说话，立即丢弃过期打分。
- **并发压测与长稳验收通过**：含 Silero VAD 综合单核 CPU 仅 **`~0.50 CPU 秒/音频分钟`**（`< 0.9%` 单核占用，内存增量约 `68 MB`）；在 4 核满载并发 ASR 压力下 60 秒 50 Hz 压测 **`0 / 3,000` 超时**，30 分钟连续流式（`90,000` 步）零漂移、零 NaN。

---

<h2 id="quick-start">60 秒快速上手（零 PyTorch 离线推理）</h2>

### 1. 2 秒拉取预训练零 SA 离线权重包（`17.26 MB`，无需训练）

直接从 [ModelScope（国内高速镜像）](https://modelscope.cn/models/icetomoyo/kvoice-turn-hybrid-v2-clean) 或 [HuggingFace（全球节点）](https://huggingface.co/icetomoyo/kvoice-turn-hybrid-v2-clean) 下载完整离线包（含 `silero-vad.onnx`、2 个轮次检测 ONNX 模型、梅尔滤波器、`policy.json`、SHA-256 与 `test_vectors.json`）：

```bash
# 方式 A：ModelScope（国内推荐）
modelscope download --model icetomoyo/kvoice-turn-hybrid-v2-clean --local_dir ./kvoice-turn-hybrid-v2-clean

# 方式 B：HuggingFace（海外推荐）
hf download icetomoyo/kvoice-turn-hybrid-v2-clean --local-dir ./kvoice-turn-hybrid-v2-clean
```

*（如需本地从源码重新打包，运行 `cd experiments/turn-detection && python package_hybrid_release.py --variant v2-clean`。）*

### 2. Python 极简集成示例（仅需 `numpy` + `onnxruntime`）

```python
from kvoice_td.hybrid import KVoiceHybridTurnDetector

detector = KVoiceHybridTurnDetector.from_bundle(
    "./kvoice-turn-hybrid-v2-clean",
    profile="balanced",   # 桌面默认推荐；单人近讲短指令可切 "snappy_assistant"
    threads=1,
    verify_sha256=True,
)

# 1. 音频采集回调：每 20 ms（320 个 float32 采样 @ 16 kHz，范围 [-1, 1]）
p_b2 = detector.feed_pcm_20ms(pcm_320)

# 2. 当内置 silero-vad.onnx 检测到静默时：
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

### 3. 运行交付完整性与零 SA 合规回归测试

```powershell
$env:PYTHONPATH = "experiments/turn-detection"
python experiments/turn-detection/tests/test_hybrid_release.py
```

> **TypeScript / Node / Rust / C++ 跨语言接入**：完整 ONNX 张量契约（含 `silero-vad.onnx` 滞回参数）、20 行纯数值 Whisper 80-Mel 公式（配合 `whisper_mel_filters.bin`）以及黄金测试向量 `test_vectors.json` 验收步骤，请直接阅读 [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md)。

---

<h2 id="project-scope">项目版图、商用许可与诚实的能力边界</h2>

| 模块 | 当前状态 | 说明 |
|---|---|---|
| **`kvoice-turn-hybrid-v2-clean`（`v0.2.1`）** | **商用就绪（100% 零 SA）** | **100% 无 ShareAlike / 无 NonCommercial**（`MIT + Apache-2.0 + CC-BY-4.0`）因果蒸馏离线包（`17.26 MB`，内置 `silero-vad.onnx`）：463 对零样本严格盲测 **`81.6%` 配对率 / `0.786` AUC（中文 `0.749`）**、**外部人机对话 `0.971`（中文 `0.959` 反超 Smart Turn）**、`balanced` 平均等待 `861 ms`（提前收句 `4.4×` Smart Turn）、近讲 `snappy` **`632 ms`（中位 `434 ms`）/ 抢话仅 `4.13%`**、中文改口 **`0/4`**、行为反事实门禁全通过（纯静音 **`0.0%`**）。 |
| **统一 OpenAI Audio 语音网关** | **设计与规范阶段** | 统一 HTTP 协议与本地/局域网/云端语音接入架构规范，见 [`docs/`](docs/README.md)。 |

### 开源协议（`MPL-2.0`）与 100% 零 SA 数据溯源

- **项目开源协议**：采用 **Mozilla Public License 2.0（[`LICENSE`](LICENSE)）** —— 文件级弱传染协议：修改 KVoice 现有源码文件需按 `MPL-2.0` 开源回馈；在闭源商业软件中直接集成/调用 KVoice 代码与 `v2-clean` 权重完全合法，仅需保留 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE) 署名。
- **零 ShareAlike（`zero_sharealike_verified: true`）且零 NonCommercial（`zero_noncommercial_verified: true`）**：`kvoice-turn-hybrid-v2-clean` 全部基座与训练语料均来自宽松/仅需署名协议，**闭源商业软件随包分发仅需在 `NOTICE` / `THIRD_PARTY_NOTICES` 中做常规署名**：
  - `snakers4/silero-vad` v5 —— **MIT**
  - `openai/whisper-tiny` —— **MIT**
  - `AISHELL/AISHELL-4`（`70` 场训练会议）—— **Apache-2.0**
  - `pipecat-ai/smart-turn-data-v3.2-train`（`64` 分片）—— **CC-BY-4.0**
  - `edinburghcstr/ami`（`28` 个 IHM 训练分片）—— **CC-BY-4.0**
- **严格隔离 ShareAlike 语料**：全程不采集任何用户日常语音。`CAiRE/ASCEND`（`CC-BY-SA-4.0`）已从全部商用训练流程中**彻底移除（`0` 条训练样本）**，仅在离线研究中作为未参与训练的零样本盲测对照基准。

### 诚实的能力边界

- **务必配合内置 `silero-vad.onnx`，不要挂在纯能量 VAD 上**：在 415 条真实收句实测中，纯能量 VAD 在 `-47 dBFS` 房噪下有 `33%–44%` 卡死不进静默，切换内置 `silero-vad.onnx`（`2.14 MB` MIT，`0.082 ms/32 ms`）后正常进静默率提升至 `97.4%` 近讲 / `95.9%` 远场。
- **远场高回声多人会议室偏保守**：在 4–8 人远场中文会议录音（`AISHELL-4`）上，模型以不乱抢话为优先，稳妥退回 `1000 ms` 兜底。
- **起评静默底线**：不建议将 `min_silence_ms` 调低至 `< 350 ms`。默认推荐上线 `balanced` 档（`550 ms / 1000 ms`），纯单人近讲短指令场景再按需开放 `snappy_assistant` 档（`350 ms / 850 ms`）。

---

## 仓库目录导览

| 路径 | 说明 |
|---|---|
| [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md) | KBot 一体化离线集成完整指南（`v2-clean`）、张量契约与上线 Checklist |
| [`experiments/turn-detection/kvoice_td/hybrid.py`](experiments/turn-detection/kvoice_td/hybrid.py) | 零 PyTorch / 零 Transformers 独立运行时实现（`KVoiceHybridTurnDetector`） |
| [`experiments/turn-detection/README.md`](experiments/turn-detection/README.md) | 零 SA 数据构建、训练、因果蒸馏、评测与导出命令手册 |
| [`experiments/turn-detection/reports/PHASE3_5_FINAL_SUMMARY.md`](experiments/turn-detection/reports/PHASE3_5_FINAL_SUMMARY.md) | 历史 Phase 1–3.5 研究与消融报告归档 |
| [`docs/README.md`](docs/README.md) | KVoice 统一 OpenAI Audio 网关设计与协议规范 |
| [`docs/research/turn-detection-training.md`](docs/research/turn-detection-training.md) | 中英文轮次检测 A/B 路线原始研究与训练设计 |
