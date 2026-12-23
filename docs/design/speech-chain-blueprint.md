# KVoice 通用轻量离线语音前端架构蓝图（M0–M3）

> 状态：已拍板生效（2026-12-23）｜定位：**通用、离线优先、纯 CPU 高效、整包体量克制**的开源语音前端模型族与嵌入式运行时（**KBot 为首个无缝消费方**）  
> 调研依据：[docs/research/asr-distillation-and-architectures.md](../research/asr-distillation-and-architectures.md) ｜ 合规铁律：[docs/compliance/DATA_POLICY.md](../compliance/DATA_POLICY.md)

## 1. 产品定位与核心原则

KVoice 不绑定任何单一上层应用，也不写死特定产品词汇，目标是提供一套**任何桌面/端侧应用（首发 KBot）都能以极低成本无缝嵌入**的本地语音前端底座：

1. **通用可插拔**：核心链路只保留通用必需件（**VAD + 语义轮次检测 + 通用中英混说离线 ASR**）；唤醒、降噪等均为按需挂载的可选插件。
2. **体量克制、纯 CPU 有效运行**：核心前端总包体控制在 **70–150 MB（INT8）** 级别，零 Python、零 PyTorch，普通笔记本无独显纯 CPU 即可低延迟运行（Offline-on-Turn 整句出字目标 **200–300 ms**）。
3. **不写死唤醒词**：唤醒模式为可选能力；未来落地时仅走 **用户可随时录音自定义（Few-Shot Keyword Embedder，1–3 MB）** 或 **开放词表（Open-Vocabulary）** 路线，绝不为固定产品名硬编码分类头。
4. **合规洁净室（Zero-SA / Zero-NC / 仅标准 OSI 宽松协议）**：仅接受 `MIT`、`Apache-2.0`、`BSD-2/3`、`CC-BY-4.0`、`CC0-1.0`；公开多环境数据集优先，不依赖人工大规模生产数据。
5. **零 Python 统一运行时（`@kvoice/runtime`）**：Node ESM 包，由宿主应用注入 `onnxruntime-node`（`ort`），杜绝原生库冲突，预处理单源化并用 `test_vectors.json` 跨语言验收（`<= 1e-4`）。

---

## 2. 模块分层与端到端音频流

```text
音频输入（16 kHz Mono Float32 PCM，任意分块大小）
  │
  ├─ [宿主侧 AEC]  WebRTC AEC3（BSD-3-Clause，推荐宿主侧处理）
  ├─ [可选插件]    轻量降噪 NS（2–5 MB，按需挂载）
  │
  ▼  进入 @kvoice/runtime（Node ESM，宿主注入 ort，零 Python，模块按需开关）
  ├─ [核心 · 已落地] VAD + 轮次检测  kvoice-turn-hybrid（17.26 MB：内置 MIT Silero VAD + B2 哨兵 + A1 语义裁判）
  ├─ [核心 · 攻坚中] 通用离线 ASR    KVoice-ASR-Nano（Offline-on-Turn，目标 195–295 MB INT8/Q4，中英混说反杀 Cohere 494 MB）
  └─ [可选插件]      自定义唤醒 KWS  kvoice-kws-custom（1–3 MB，用户随时录 2–3 遍或输文本即可定义任意唤醒词）
  │
  ▼  结构化事件 + 转写文本
  [任意宿主应用（如 KBot / 语音笔记 / 本地网关）] ──► [LLM] ──► [独立 TTS（如 KBertViTs）]
```

> **职责边界**：`@kvoice/runtime` 只产出单调音频时标下的语音事件（`speech_start`、`speech_end`、`turn_end`、`transcript`、`wake`），不持有桌面操作权、不直接提交任务；连接代次与打断复位由宿主控制。原有 [OpenAI Audio HTTP 网关规范](architecture.md) 保持兼容，可作为可选外层服务壳复用同一套模型包与运行时。

---

## 3. 仓库目录规范

```text
KVoice/
├─ docs/
│  ├─ design/
│  │  ├─ speech-chain-blueprint.md      # 本蓝图（通用模块化架构与阶段路线）
│  │  ├─ architecture.md                # 可选 OpenAI Audio HTTP 网关规范
│  │  └─ openai-audio.md                # HTTP 契约
│  ├─ compliance/
│  │  ├─ DATA_POLICY.md                 # Zero-SA / Zero-NC / 标准 OSI 铁律
│  │  ├─ registry.json                  # 机器可读白/黑名单注册表
│  │  └─ licenses/                      # 上游原始 LICENSE 快照归档
│  └─ research/
│     ├─ asr-distillation-and-architectures.md
│     └─ turn-detection-training.md
├─ eval/
│  └─ kbot-nearfield-bench/             # 共享 MER/CER/WER/术语打分器与合规门禁工具
├─ packages/
│  └─ kvoice-runtime/                   # 零 Python Node ESM 通用嵌入式运行时（宿主注入 ort）
└─ experiments/                         # 各模型独立 Python 洁净室训练、蒸馏与导出工程
   ├─ turn-detection/                   # ✅ 已落地：kvoice-turn-hybrid v0.2.1
   ├─ asr/                              # Phase 2：通用轻量中英离线 ASR（A vs B PoC）
   └─ kws-custom/                       # Phase 3（可选）：Few-Shot / 开放词表自定义唤醒
```

---

## 4. 推进路线与量化退出门禁（已按选项 A 锁定）

训练算力策略（**Colab 优先**）：所有重 GPU 批量教师打标与蒸馏训练一律优先运行在 **Google Colab（A100 / L4）+ Google Drive 断点持久化**；本地工作站仅负责代码研发、合规/单元测试、轻量纯 ONNX 导出与 **普通桌面 CPU 单/少线程推理验收**，不长时间占用用户本地显卡。

### Phase 0（M0）：合规门禁与评测基建 ✅ 已完成
- 交付 [DATA_POLICY.md](../compliance/DATA_POLICY.md)、[registry.json](../compliance/registry.json)、[`compliance_gate.py`](../../eval/kbot-nearfield-bench/compliance_gate.py) 与 [`score_asr.py`](../../eval/kbot-nearfield-bench/score_asr.py)（单测全过）。
- 评测数据采用**公开多环境数据集优先**策略（`AISHELL-1 test`、`Common Voice zh-CN test`、`Google FLEURS`、`LibriSpeech test-clean/other`、`CAiRE/ASCEND test` 零样本混说、`MUSAN / RIRS_NOISES`），不依赖大规模人工录音。

### Phase 1（当前执行）：`@kvoice/runtime` 通用运行时骨架 + `kvoice-turn-hybrid` 接入
- **目标**：先将已生产就绪的 `kvoice-turn-hybrid`（含内置 `silero-vad.onnx`）封装进 `packages/kvoice-runtime/`，让 KBot 与任意 Node/Electron 应用当下即可低成本无缝集成，并把插件化接口、宿主 `ort` 注入、SHA-256 校验、跨语言 Whisper 80-Mel 提取与 `test_vectors.json` 门禁一次立稳。
- **退出门禁**：
  - 纯 Node ESM（零 Python、运行时零强制第三方依赖，`ort` 由宿主注入）；
  - 针对真实 `kvoice-turn-hybrid-v2-clean` ONNX 包跑通 `test_vectors.json` 全部黄金向量（`p_b1`、`p_a1`、`p_fused` 绝对误差 `<= 1e-4`，决策完全一致）；
  - 跑通内置 `silero-vad.onnx` 滞回状态机、任意分块 `feedPcm`（零未来补零）、`reset()` 状态清零与 `turnGeneration` 过期丢弃测试。

### Phase 2（核心模型攻坚）：`KVoice-ASR-Nano` 中英专精离线 ASR
- **详细规格与 Step 2.1 四家同题基线**：见 [kvoice-asr-nano.md](kvoice-asr-nano.md)。
- **核心路线**：基于 Apache-2.0 `Qwen/Qwen3-ASR-0.6B-hf`（实测 400 条冻结集综合 MER `5.75%`、中英混说 `19.83%`，全线碾压 Cohere 2.0 Nano 的 `8.24%` / `32.83%`），执行 **151k→16k 中英词表裁剪 + 28L→6L 浅解码器剪枝 + 合规零 SA 中英语料蒸馏恢复**，导出纯 `onnxruntime-node` 模型包（**`~195–295 MB`**，彻底告别 `sherpa-onnx-node`），以 `createAsr()` 插件合入 `@kvoice/runtime`。
- **退出门禁**：400 条冻结集综合 MER `<= 7.0%`、中英混说 `ASCEND <= 23.0%`、体积 `<= 300 MB`、4 核 CPU 延迟 P50 `<= 180 ms`。

### Phase 3（按需可选扩展与历史合规收口）
- **自定义唤醒插件（可选）**：采用 Few-Shot 声学嵌入（用户录 2–3 遍自定义任意词）或开放词表方案（1–3 MB），绝不写死词表；
- **轻量降噪 NS 插件（可选）**：2–5 MB 动态加噪/混响训练，按需挂载；
- **历史合规收口 `AUDIT-001`**：规划 `kvoice-turn-hybrid v0.2.2`，剔除 `AISHELL-4 (CC-BY-SA-4.0)` 后按严格 Zero-SA 语料复训并过全套盲测门禁。
